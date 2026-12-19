/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/tensor.hpp"

namespace geosun::splat::training::kernels {

    inline constexpr int GRADIENT_LOSS_START_STEP = 2000;
    inline constexpr float GRADIENT_LOSS_EPSILON = 0.001f;

    struct LFS_CUDA_API GradientResidualWorkspace {
        geosun::splat::core::Tensor partial;
        geosun::splat::core::Tensor totals;
        geosun::splat::core::Tensor loss;
        void ensure_allocated();
    };

    LFS_CUDA_API geosun::splat::core::Tensor gradient_residual_loss_gradient(
        const geosun::splat::core::Tensor& image,
        const geosun::splat::core::Tensor& target,
        const geosun::splat::core::Tensor& pixel_weight,
        geosun::splat::core::Tensor& gradient,
        float weight,
        GradientResidualWorkspace& workspace);

    // Forward-only: the weighted residual loss without its gradient, for reporting it over
    // part of the image such as the crop box region.
    LFS_CUDA_API geosun::splat::core::Tensor gradient_residual_loss(
        const geosun::splat::core::Tensor& image,
        const geosun::splat::core::Tensor& target,
        const geosun::splat::core::Tensor& pixel_weight,
        float weight,
        GradientResidualWorkspace& workspace);

} // namespace geosun::splat::training::kernels
