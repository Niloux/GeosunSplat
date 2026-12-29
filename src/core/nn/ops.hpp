/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/export.hpp"
#include "core/tensor.hpp"

namespace geosun::splat::core::nn {

    // Epilogue applied to conv results after bias (if any).
    enum class Activation : int {
        None = 0,
        Relu = 1,
    };

    enum class ResizeMode : int {
        Nearest = 0,
        Bilinear = 1,
        Cubic = 2,
    };

    // Matches ONNX Resize coordinate_transformation_mode for the subset we
    // implement: half_pixel, asymmetric, align_corners.
    enum class CoordTransform : int {
        HalfPixel = 0,
        Asymmetric = 1,
        AlignCorners = 2,
    };

    // NCHW resize. nearest uses floor(x_orig) after the coordinate transform
    // (ONNX nearest_mode=floor). bilinear is the ONNX linear mode. cubic is
    // the ONNX cubic kernel with cubic_coeff_a = -0.75.
    [[nodiscard]] LFS_CORE_API Tensor resize2d(const Tensor& input, int out_h, int out_w,
                                               ResizeMode mode, CoordTransform coord);

    // count_include_pad matches ONNX AveragePool (true) vs PyTorch (false).
    [[nodiscard]] LFS_CORE_API Tensor avg_pool2d(const Tensor& input, int kernel_h, int kernel_w,
                                                 int stride_h, int stride_w, int pad_h, int pad_w,
                                                 bool count_include_pad = true);

} // namespace geosun::splat::core::nn
