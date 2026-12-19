/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/nn/ops.hpp"
#include "core/nn/activation_arena.hpp"

#include "core/cuda_error.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/tensor_impl.hpp"
#include "nn_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <vector>

namespace geosun::splat::core::nn {
    namespace {

        void require_nn_tensor(const Tensor& tensor, const std::string_view op,
                               const std::string_view role) {
            tensor_contract::require_valid(tensor, op, role, LFS_SOURCE_SITE_CURRENT());
            tensor_contract::require_dtype(tensor, {DataType::Float32, DataType::Float16}, op,
                                           role, LFS_SOURCE_SITE_CURRENT());
            LFS_ASSERT_MSG(tensor.device() == Device::CUDA,
                           std::format("{} requires CUDA {} (device={})", op, role,
                                       device_name(tensor.device())));
        }

        void require_same_dtype_device(const Tensor& a, const Tensor& b, const std::string_view op,
                                       const std::string_view a_role, const std::string_view b_role) {
            tensor_contract::require_same_device(a, b, op, a_role, b_role, LFS_SOURCE_SITE_CURRENT());
            LFS_ASSERT_MSG(a.dtype() == b.dtype(),
                           std::format("{} dtype mismatch ({}={}, {}={})", op, a_role,
                                       dtype_name(a.dtype()), b_role, dtype_name(b.dtype())));
        }

        Tensor empty_like_shape(const Tensor& like, const TensorShape& shape) {
            auto out = Tensor::empty(shape, like.device(), like.dtype());
            out.set_stream(like.stream());
            return out;
        }

        const void* raw(const Tensor& t) {
            return t.dtype() == DataType::Float16
                       ? static_cast<const void*>(t.ptr<__half>())
                       : static_cast<const void*>(t.ptr<float>());
        }

        void* raw_mut(Tensor& t) {
            return t.dtype() == DataType::Float16 ? static_cast<void*>(t.ptr<__half>())
                                                  : static_cast<void*>(t.ptr<float>());
        }

        int conv_out_dim(const int in, const int kernel, const int stride, const int pad,
                         const int dil) {
            return (in + 2 * pad - dil * (kernel - 1) - 1) / stride + 1;
        }

        Tensor ensure_workspace(Tensor* workspace, const std::size_t bytes, const Tensor& like,
                                const std::string_view op) {
            if (workspace != nullptr) {
                require_nn_tensor(*workspace, op, "workspace");
                LFS_ASSERT_MSG(workspace->bytes() >= bytes,
                               std::format("{} workspace is too small (have {}, need {})", op,
                                           workspace->bytes(), bytes));
                workspace->set_stream(like.stream());
                return *workspace;
            }
            const std::size_t elem = dtype_size(like.dtype());
            const std::size_t count = (bytes + elem - 1) / elem;
            return empty_like_shape(like, TensorShape{std::vector<std::size_t>{count}});
        }

        void pack_nhwc_to_nchw(const Tensor& nhwc, Tensor& nchw) {
            auto perm = nhwc.permute({0, 3, 1, 2}).contiguous();
            nchw = std::move(perm);
        }

    } // namespace

    std::pair<int, int> conv2d_output_hw(int height, int width, int kernel_h, int kernel_w,
                                         const Conv2dParams& params) {
        return {conv_out_dim(height, kernel_h, params.stride_h, params.pad_h, params.dilation_h),
                conv_out_dim(width, kernel_w, params.stride_w, params.pad_w, params.dilation_w)};
    }

    std::size_t conv2d_workspace_bytes(const TensorShape& input_shape, const TensorShape& weight_shape,
                                       const Conv2dParams& params, DataType dtype) {
        LFS_ASSERT_MSG(input_shape.rank() == 4 && weight_shape.rank() == 4,
                       "conv2d workspace expects 4D input and weight");
        const int kh = static_cast<int>(weight_shape[2]);
        const int kw = static_cast<int>(weight_shape[3]);
        const bool pointwise = kh == 1 && kw == 1 && params.groups == 1 && params.stride_h == 1 &&
                               params.stride_w == 1 && params.pad_h == 0 && params.pad_w == 0 &&
                               params.dilation_h == 1 && params.dilation_w == 1;
        const bool implicit_3x3 = kh == 3 && kw == 3 && params.groups == 1 && params.stride_h == 1 &&
                                  params.stride_w == 1 && params.dilation_h == 1 &&
                                  params.dilation_w == 1 && params.pad_h == 1 && params.pad_w == 1 &&
                                  (dtype == DataType::Float16 || dtype == DataType::Float32);
        if (pointwise) {
            return 0;
        }
        if (implicit_3x3) {
            return kernels::conv2d_weight_scratch_bytes(static_cast<int>(weight_shape[0]),
                                                        static_cast<int>(weight_shape[1]), dtype);
        }
        const auto hw = conv2d_output_hw(static_cast<int>(input_shape[2]),
                                         static_cast<int>(input_shape[3]), kh, kw, params);
        const std::size_t cin_g = weight_shape[1];
        const std::size_t k = cin_g * weight_shape[2] * weight_shape[3];
        const std::size_t m = input_shape[0] * static_cast<std::size_t>(hw.first) *
                              static_cast<std::size_t>(hw.second);
        return m * k * dtype_size(dtype);
    }

    Tensor conv2d(const Tensor& input, const Tensor& weight, const Tensor* bias,
                  const Conv2dParams& params, Tensor* workspace, const Tensor* weight_taps) {
        require_nn_tensor(input, "conv2d", "input");
        require_nn_tensor(weight, "conv2d", "weight");
        require_same_dtype_device(input, weight, "conv2d", "input", "weight");
        LFS_ASSERT_MSG(input.ndim() == 4 && weight.ndim() == 4, "conv2d expects NCHW and OIHW");
        LFS_ASSERT_MSG(params.groups > 0, "conv2d groups must be positive");
        const int n = static_cast<int>(input.shape()[0]);
        const int cin = static_cast<int>(input.shape()[1]);
        const int h = static_cast<int>(input.shape()[2]);
        const int w = static_cast<int>(input.shape()[3]);
        const int cout = static_cast<int>(weight.shape()[0]);
        const int cin_g = static_cast<int>(weight.shape()[1]);
        const int kh = static_cast<int>(weight.shape()[2]);
        const int kw = static_cast<int>(weight.shape()[3]);
        LFS_ASSERT_MSG(cin == cin_g * params.groups && cout % params.groups == 0,
                       "conv2d channel/groups mismatch");
        const auto hw = conv2d_output_hw(h, w, kh, kw, params);
        LFS_ASSERT_MSG(hw.first > 0 && hw.second > 0, "conv2d produced a non-positive output size");
        const int out_h = hw.first;
        const int out_w = hw.second;
        const int cout_g = cout / params.groups;
        const bool pointwise = kh == 1 && kw == 1 && params.groups == 1 && params.stride_h == 1 &&
                               params.stride_w == 1 && params.pad_h == 0 && params.pad_w == 0 &&
                               params.dilation_h == 1 && params.dilation_w == 1;
        const bool implicit_3x3 = kh == 3 && kw == 3 && params.groups == 1 && params.stride_h == 1 &&
                                  params.stride_w == 1 && params.dilation_h == 1 &&
                                  params.dilation_w == 1 && params.pad_h == 1 && params.pad_w == 1 &&
                                  (input.dtype() == DataType::Float16 || input.dtype() == DataType::Float32);

        Tensor b_s;
        const Tensor in_c = input.contiguous();
        const Tensor w_c = weight.contiguous();
        if (weight_taps != nullptr && weight_taps->is_valid()) {
            require_nn_tensor(*weight_taps, "conv2d", "weight_taps");
            require_same_dtype_device(in_c, *weight_taps, "conv2d", "input", "weight_taps");
            LFS_ASSERT_MSG(implicit_3x3 && weight_taps->shape() ==
                                               TensorShape(std::vector<std::size_t>{9u,
                                                                                    static_cast<std::size_t>(cout),
                                                                                    static_cast<std::size_t>(cin)}),
                           "conv2d weight_taps must be [9,C_out,C_in] for 3x3 convolution");
        }
        const Tensor* b_c = nullptr;
        if (bias != nullptr && bias->is_valid()) {
            require_nn_tensor(*bias, "conv2d", "bias");
            require_same_dtype_device(in_c, *bias, "conv2d", "input", "bias");
            LFS_ASSERT_MSG(bias->numel() == static_cast<std::size_t>(cout),
                           "conv2d bias must have C_out elements");
            b_s = bias->contiguous();
            b_c = &b_s;
        }

        pin_operands({&in_c, &w_c, b_c, weight_taps});

        if (pointwise) {
            auto nchw = empty_like_shape(
                in_c, TensorShape{std::vector<std::size_t>{static_cast<std::size_t>(n),
                                                           static_cast<std::size_t>(cout),
                                                           static_cast<std::size_t>(out_h),
                                                           static_cast<std::size_t>(out_w)}});
            const cudaStream_t stream = prepare_inputs_for_stream({&in_c, &w_c}, nchw.stream());
            nchw.set_stream(stream);
            const int hw_n = out_h * out_w;
            // Y^T = X^T @ W^T, NT GEMM, bias along Cout, store NCHW (trans_c).
            // X is [N, Cin, HW], W is [Cout, Cin]. Same K-loop as im2col+NT.
            kernels::gemm(raw(in_c), raw(w_c), raw_mut(nchw), hw_n, cout, cin,
                          static_cast<long long>(cin) * hw_n, 0,
                          static_cast<long long>(cout) * hw_n, n, true, true,
                          b_c ? raw(*b_c) : nullptr, static_cast<int>(params.activation),
                          in_c.dtype(), stream, true);
            return nchw;
        }

        if (implicit_3x3) {
            auto nchw = empty_like_shape(
                in_c, TensorShape{std::vector<std::size_t>{static_cast<std::size_t>(n),
                                                           static_cast<std::size_t>(cout),
                                                           static_cast<std::size_t>(out_h),
                                                           static_cast<std::size_t>(out_w)}});
            const cudaStream_t stream = prepare_inputs_for_stream({&in_c, &w_c}, nchw.stream());
            if (b_c)
                b_c->sync_to_stream(stream);
            if (weight_taps)
                weight_taps->sync_to_stream(stream);
            nchw.set_stream(stream);
            const std::size_t scratch_bytes =
                weight_taps != nullptr
                    ? 0
                    : kernels::conv2d_weight_scratch_bytes(cout, cin, in_c.dtype());
            Tensor scratch;
            if (scratch_bytes > 0) {
                scratch = ensure_workspace(workspace, scratch_bytes, in_c, "conv2d");
                scratch.set_stream(stream);
            }
            kernels::conv2d_implicit(raw(in_c), raw(w_c),
                                     weight_taps ? raw(*weight_taps) : nullptr,
                                     b_c ? raw(*b_c) : nullptr,
                                     raw_mut(nchw), scratch_bytes > 0 ? raw_mut(scratch) : nullptr,
                                     n, cin, h, w, cout, kh, kw, out_h, out_w, params.stride_h,
                                     params.stride_w,
                                     params.pad_h, params.pad_w, params.dilation_h,
                                     params.dilation_w, static_cast<int>(params.pad_mode),
                                     static_cast<int>(params.activation), in_c.dtype(), stream);
            return nchw;
        }
        LFS_ASSERT_MSG(params.activation == Activation::None,
                       "conv2d fused activation is only supported on the pointwise and 3x3 paths");
        if (params.groups == cin && cout == cin && in_c.dtype() == DataType::Float32) {
            auto nchw = empty_like_shape(
                in_c, TensorShape{std::vector<std::size_t>{static_cast<std::size_t>(n),
                                                           static_cast<std::size_t>(cout),
                                                           static_cast<std::size_t>(out_h),
                                                           static_cast<std::size_t>(out_w)}});
            const cudaStream_t stream = prepare_inputs_for_stream({&in_c, &w_c}, nchw.stream());
            if (b_c)
                b_c->sync_to_stream(stream);
            nchw.set_stream(stream);
            kernels::depthwise_conv2d(in_c.ptr<float>(), w_c.ptr<float>(), b_c ? b_c->ptr<float>() : nullptr,
                                      nchw.ptr<float>(), n, cin, h, w, kh, kw, out_h, out_w, params.stride_h,
                                      params.stride_w, params.pad_h, params.pad_w, params.dilation_h,
                                      params.dilation_w, static_cast<int>(params.pad_mode), stream);
            return nchw;
        }
        const std::size_t bytes = conv2d_workspace_bytes(in_c.shape(), w_c.shape(), params, in_c.dtype());
        Tensor scratch = ensure_workspace(workspace, bytes, in_c, "conv2d");
        auto nhwc = empty_like_shape(
            in_c, TensorShape{std::vector<std::size_t>{static_cast<std::size_t>(n),
                                                       static_cast<std::size_t>(out_h),
                                                       static_cast<std::size_t>(out_w),
                                                       static_cast<std::size_t>(cout)}});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c, &w_c}, nhwc.stream());
        nhwc.set_stream(stream);
        scratch.set_stream(stream);

        const int m = n * out_h * out_w;
        const int kdim = cin_g * kh * kw;
        const std::size_t elem = dtype_size(in_c.dtype());
        for (int g = 0; g < params.groups; ++g) {
            kernels::im2col(raw(in_c), raw_mut(scratch), n, cin, h, w, kh, kw, out_h, out_w,
                            params.stride_h, params.stride_w, params.pad_h, params.pad_w,
                            params.dilation_h, params.dilation_w, g * cin_g, cin_g,
                            static_cast<int>(params.pad_mode), in_c.dtype(), stream);
            const char* w_base = static_cast<const char*>(raw(w_c)) +
                                 static_cast<std::size_t>(g * cout_g) * static_cast<std::size_t>(kdim) *
                                     elem;
            if (params.groups == 1) {
                kernels::gemm(raw(scratch), w_base, raw_mut(nhwc), m, cout, kdim,
                              static_cast<long long>(m) * kdim, static_cast<long long>(cout) * kdim,
                              static_cast<long long>(m) * cout, 1, false, true, nullptr, 0,
                              in_c.dtype(), stream);
            } else {
                auto group_out = empty_like_shape(
                    in_c, TensorShape{std::vector<std::size_t>{static_cast<std::size_t>(m),
                                                               static_cast<std::size_t>(cout_g)}});
                group_out.set_stream(stream);
                kernels::gemm(raw(scratch), w_base, raw_mut(group_out), m, cout_g, kdim,
                              static_cast<long long>(m) * kdim,
                              static_cast<long long>(cout_g) * kdim,
                              static_cast<long long>(m) * cout_g, 1, false, true, nullptr, 0,
                              in_c.dtype(), stream);
                LFS_CUDA_CHECK(cudaMemcpy2DAsync(
                    static_cast<char*>(raw_mut(nhwc)) + static_cast<std::size_t>(g * cout_g) * elem,
                    static_cast<std::size_t>(cout) * elem, raw(group_out),
                    static_cast<std::size_t>(cout_g) * elem, static_cast<std::size_t>(cout_g) * elem,
                    static_cast<std::size_t>(m), cudaMemcpyDeviceToDevice, stream));
            }
        }

        Tensor nchw;
        pack_nhwc_to_nchw(nhwc, nchw);
        if (b_c) {
            kernels::channel_bias(raw_mut(nchw), raw(*b_c), n, cout, out_h * out_w, nchw.dtype(),
                                  stream);
        }
        return nchw;
    }

    Tensor resize2d(const Tensor& input, int out_h, int out_w, ResizeMode mode,
                    CoordTransform coord) {
        require_nn_tensor(input, "resize2d", "input");
        LFS_ASSERT_MSG(input.ndim() == 4, "resize2d expects NCHW");
        LFS_ASSERT_MSG(out_h > 0 && out_w > 0, "resize2d output size must be positive");
        const Tensor in_c = input.contiguous();
        auto out = empty_like_shape(
            in_c, TensorShape{std::vector<std::size_t>{
                      in_c.shape()[0], in_c.shape()[1], static_cast<std::size_t>(out_h),
                      static_cast<std::size_t>(out_w)}});
        pin_operands({&in_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c}, out.stream());
        out.set_stream(stream);
        kernels::resize2d(raw(in_c), raw_mut(out), static_cast<int>(in_c.shape()[0]),
                          static_cast<int>(in_c.shape()[1]), static_cast<int>(in_c.shape()[2]),
                          static_cast<int>(in_c.shape()[3]), out_h, out_w, static_cast<int>(mode),
                          static_cast<int>(coord), in_c.dtype(), stream);
        return out;
    }

    Tensor max_pool2d(const Tensor& input, int kernel_h, int kernel_w, int stride_h, int stride_w,
                      int pad_h, int pad_w) {
        require_nn_tensor(input, "max_pool2d", "input");
        LFS_ASSERT_MSG(input.ndim() == 4, "max_pool2d expects NCHW");
        const Tensor in_c = input.contiguous();
        const int n = static_cast<int>(in_c.shape()[0]);
        const int c = static_cast<int>(in_c.shape()[1]);
        const int h = static_cast<int>(in_c.shape()[2]);
        const int w = static_cast<int>(in_c.shape()[3]);
        const int out_h = conv_out_dim(h, kernel_h, stride_h, pad_h, 1);
        const int out_w = conv_out_dim(w, kernel_w, stride_w, pad_w, 1);
        auto out = empty_like_shape(
            in_c, TensorShape{std::vector<std::size_t>{static_cast<std::size_t>(n),
                                                       static_cast<std::size_t>(c),
                                                       static_cast<std::size_t>(out_h),
                                                       static_cast<std::size_t>(out_w)}});
        pin_operands({&in_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c}, out.stream());
        out.set_stream(stream);
        kernels::max_pool2d(raw(in_c), raw_mut(out), n, c, h, w, out_h, out_w, kernel_h, kernel_w,
                            stride_h, stride_w, pad_h, pad_w, in_c.dtype(), stream);
        return out;
    }

    Tensor avg_pool2d(const Tensor& input, int kernel_h, int kernel_w, int stride_h, int stride_w,
                      int pad_h, int pad_w, bool count_include_pad) {
        require_nn_tensor(input, "avg_pool2d", "input");
        LFS_ASSERT_MSG(input.ndim() == 4, "avg_pool2d expects NCHW");
        const Tensor in_c = input.contiguous();
        const int n = static_cast<int>(in_c.shape()[0]);
        const int c = static_cast<int>(in_c.shape()[1]);
        const int h = static_cast<int>(in_c.shape()[2]);
        const int w = static_cast<int>(in_c.shape()[3]);
        const int out_h = conv_out_dim(h, kernel_h, stride_h, pad_h, 1);
        const int out_w = conv_out_dim(w, kernel_w, stride_w, pad_w, 1);
        auto out = empty_like_shape(
            in_c, TensorShape{std::vector<std::size_t>{static_cast<std::size_t>(n),
                                                       static_cast<std::size_t>(c),
                                                       static_cast<std::size_t>(out_h),
                                                       static_cast<std::size_t>(out_w)}});
        pin_operands({&in_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c}, out.stream());
        out.set_stream(stream);
        kernels::avg_pool2d(raw(in_c), raw_mut(out), n, c, h, w, out_h, out_w, kernel_h, kernel_w,
                            stride_h, stride_w, pad_h, pad_w, count_include_pad, in_c.dtype(),
                            stream);
        return out;
    }

    Tensor relu(const Tensor& input) {
        require_nn_tensor(input, "relu", "input");
        const Tensor in_c = input.contiguous();
        auto out = empty_like_shape(in_c, in_c.shape());
        pin_operands({&in_c});
        const cudaStream_t stream = prepare_inputs_for_stream({&in_c}, out.stream());
        out.set_stream(stream);
        kernels::relu(raw(in_c), raw_mut(out), in_c.numel(), in_c.dtype(), stream);
        return out;
    }

    Tensor cast(const Tensor& input, DataType dtype) {
        tensor_contract::require_valid(input, "cast", "input", LFS_SOURCE_SITE_CURRENT());
        return input.to(dtype);
    }

} // namespace geosun::splat::core::nn
