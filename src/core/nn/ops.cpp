/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/nn/ops.hpp"

#include "core/cuda_error.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/tensor_impl.hpp"
#include "nn_kernels.hpp"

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

        int pool_out_dim(const int in, const int kernel, const int stride, const int pad) {
            return (in + 2 * pad - kernel) / stride + 1;
        }

    } // namespace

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

    Tensor avg_pool2d(const Tensor& input, int kernel_h, int kernel_w, int stride_h, int stride_w,
                      int pad_h, int pad_w, bool count_include_pad) {
        require_nn_tensor(input, "avg_pool2d", "input");
        LFS_ASSERT_MSG(input.ndim() == 4, "avg_pool2d expects NCHW");
        const Tensor in_c = input.contiguous();
        const int n = static_cast<int>(in_c.shape()[0]);
        const int c = static_cast<int>(in_c.shape()[1]);
        const int h = static_cast<int>(in_c.shape()[2]);
        const int w = static_cast<int>(in_c.shape()[3]);
        const int out_h = pool_out_dim(h, kernel_h, stride_h, pad_h);
        const int out_w = pool_out_dim(w, kernel_w, stride_w, pad_w);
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

} // namespace geosun::splat::core::nn
