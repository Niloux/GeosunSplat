/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/tensor.hpp"
#include <cstddef>
#include <cuda_runtime.h>

namespace geosun::splat::training::kernels {

    struct LFS_CUDA_API PhotometricRobustWorkspace {
        geosun::splat::core::Tensor diffuse_weight; // [H, W] Float32 (with optional online outlier guard)
        geosun::splat::core::Tensor static_weight;  // [H, W] Float32 (base * frame_weight only)
        geosun::splat::core::Tensor low_res_a;      // [gh, gw] Float32
        geosun::splat::core::Tensor low_res_b;      // [gh, gw] Float32
        size_t allocated_h = 0;
        size_t allocated_w = 0;
        int allocated_gh = 0;
        int allocated_gw = 0;

        void ensure_size(size_t H, size_t W, bool need_low_res);
    };

    struct PhotometricRobustWeights {
        geosun::splat::core::Tensor loss_weight;   // [H, W] Float32: base * frame_weight * optional symmetric outlier guard
        geosun::splat::core::Tensor static_weight; // [H, W] Float32: base * frame_weight only (for densification error map)
    };

    /// Computes [H, W] Float32 photometric confidence maps combining:
    /// 1) optional base mask/ROI weight (empty -> 1.0 everywhere),
    /// 2) per-frame scalar blur weight in [0, 1],
    /// 3) optional online low-frequency (8x8 block average + 3x3 Gaussian) symmetric Cauchy
    ///    guard against gross photometric outliers (glare/shadows) without starving densification.
    LFS_CUDA_API PhotometricRobustWeights compute_photometric_robust_weight(
        const geosun::splat::core::Tensor& base_weight,
        float frame_weight,
        const geosun::splat::core::Tensor& corrected_image,
        const geosun::splat::core::Tensor& gt_image,
        bool online_suppress,
        PhotometricRobustWorkspace& workspace,
        cudaStream_t stream = nullptr,
        const geosun::splat::core::Tensor& alpha = {});

} // namespace geosun::splat::training::kernels
