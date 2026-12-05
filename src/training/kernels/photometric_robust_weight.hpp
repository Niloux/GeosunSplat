/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/tensor.hpp"
#include <cstddef>
#include <cuda_runtime.h>

namespace lfs::training::kernels {

    struct LFS_CUDA_API PhotometricRobustWorkspace {
        lfs::core::Tensor diffuse_weight; // [H, W] Float32 (with optional online outlier guard)
        lfs::core::Tensor static_weight;  // [H, W] Float32 (base * frame_weight only)
        lfs::core::Tensor low_res_a;      // [gh, gw] Float32
        lfs::core::Tensor low_res_b;      // [gh, gw] Float32
        size_t allocated_h = 0;
        size_t allocated_w = 0;
        int allocated_gh = 0;
        int allocated_gw = 0;

        void ensure_size(size_t H, size_t W, bool need_low_res);
    };

    struct PhotometricRobustWeights {
        lfs::core::Tensor loss_weight;   // [H, W] Float32: base * frame_weight * optional symmetric outlier guard
        lfs::core::Tensor static_weight; // [H, W] Float32: base * frame_weight only (for densification error map)
    };

    /// Computes [H, W] Float32 photometric confidence maps combining:
    /// 1) optional base mask/ROI weight (empty -> 1.0 everywhere),
    /// 2) per-frame scalar blur weight in [0, 1],
    /// 3) optional online low-frequency (8x8 block average + 3x3 Gaussian) symmetric Cauchy
    ///    guard against gross photometric outliers (glare/shadows) without starving densification.
    LFS_CUDA_API PhotometricRobustWeights compute_photometric_robust_weight(
        const lfs::core::Tensor& base_weight,
        float frame_weight,
        const lfs::core::Tensor& corrected_image,
        const lfs::core::Tensor& gt_image,
        bool online_suppress,
        PhotometricRobustWorkspace& workspace,
        cudaStream_t stream = nullptr,
        const lfs::core::Tensor& alpha = {});

} // namespace lfs::training::kernels
