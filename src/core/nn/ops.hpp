/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/export.hpp"
#include "core/tensor.hpp"

#include <cstddef>
#include <utility>

namespace geosun::splat::core::nn {

    // Epilogue applied to GEMM/conv results after bias (if any).
    enum class Activation : int {
        None = 0,
        Relu = 1,
        GeluTanh = 2,
        GeluErf = 3,
        Silu = 4,
    };

    enum class ResizeMode : int {
        Nearest = 0,
        Bilinear = 1,
        Cubic = 2,
    };

    enum class ConvPadMode : int {
        Zeros = 0,
        Replicate = 1,
    };

    // Matches ONNX Resize coordinate_transformation_mode for the subset we
    // implement: half_pixel, asymmetric, align_corners.
    enum class CoordTransform : int {
        HalfPixel = 0,
        Asymmetric = 1,
        AlignCorners = 2,
    };

    struct Conv2dParams {
        int stride_h = 1;
        int stride_w = 1;
        int pad_h = 0;
        int pad_w = 0;
        int dilation_h = 1;
        int dilation_w = 1;
        int groups = 1;
        int output_pad_h = 0;
        int output_pad_w = 0;
        ConvPadMode pad_mode = ConvPadMode::Zeros;
        Activation activation = Activation::None;
    };

    [[nodiscard]] LFS_CORE_API std::pair<int, int> conv2d_output_hw(
        int height, int width, int kernel_h, int kernel_w, const Conv2dParams& params);

    [[nodiscard]] LFS_CORE_API std::size_t conv2d_workspace_bytes(
        const TensorShape& input_shape, const TensorShape& weight_shape,
        const Conv2dParams& params, DataType dtype);

    // NCHW conv. weight is [C_out, C_in/groups, kH, kW]. workspace, if given, must
    // be a CUDA tensor of at least conv2d_workspace_bytes(); otherwise one is
    // allocated for this call.
    [[nodiscard]] LFS_CORE_API Tensor conv2d(const Tensor& input, const Tensor& weight,
                                             const Tensor* bias, const Conv2dParams& params,
                                             Tensor* workspace = nullptr,
                                             const Tensor* weight_taps = nullptr);

    // NCHW resize. nearest uses floor(x_orig) after the coordinate transform
    // (ONNX nearest_mode=floor). bilinear is the ONNX linear mode. cubic is
    // the ONNX cubic kernel with cubic_coeff_a = -0.75.
    [[nodiscard]] LFS_CORE_API Tensor resize2d(const Tensor& input, int out_h, int out_w,
                                               ResizeMode mode, CoordTransform coord);

    [[nodiscard]] LFS_CORE_API Tensor max_pool2d(const Tensor& input, int kernel_h, int kernel_w,
                                                 int stride_h, int stride_w, int pad_h, int pad_w);

    // count_include_pad matches ONNX AveragePool (true) vs PyTorch (false).
    [[nodiscard]] LFS_CORE_API Tensor avg_pool2d(const Tensor& input, int kernel_h, int kernel_w,
                                                 int stride_h, int stride_w, int pad_h, int pad_w,
                                                 bool count_include_pad = true);

    [[nodiscard]] LFS_CORE_API Tensor relu(const Tensor& input);

    [[nodiscard]] LFS_CORE_API Tensor cast(const Tensor& input, DataType dtype);

} // namespace geosun::splat::core::nn
