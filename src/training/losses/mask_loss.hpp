/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"

#include <cstddef>
#include <vector>

namespace geosun::splat::training::losses {

    /// Grow-only workspace for ROI/segment mask preprocess (allocation-free steady state).
    struct MaskPreprocessWorkspace {
        geosun::splat::core::Tensor photometric_weight; // [H,W] Float32
        geosun::splat::core::Tensor grad_alpha;         // [H,W] Float32
        geosun::splat::core::Tensor loss_scalar;        // [1] Float32
        geosun::splat::core::Tensor reduce_temp;        // [1024] Float32
        size_t allocated_h = 0;
        size_t allocated_w = 0;

        void ensure_size(size_t H, size_t W);
    };

    struct MaskOpacityPenalty {
        geosun::splat::core::Tensor loss;
        geosun::splat::core::Tensor grad_alpha;
    };

    // -------------------------------------------------------------------------
    // Fused single-kernel preprocess path.
    // -------------------------------------------------------------------------

    /// Fuse SegmentAndIgnore photometric band remap (or BinaryGt0) + optional ROI
    /// into `ws.photometric_weight`. Returns a view of that buffer.
    /// `require_float` also materializes binary byte masks for normal kernels.
    /// When `user_mask` is invalid, returns `roi_weight` (or empty) without writes.
    [[nodiscard]] geosun::splat::core::Tensor fuse_photometric_mask_weight(
        MaskPreprocessWorkspace& ws,
        const geosun::splat::core::Tensor& user_mask,
        const geosun::splat::core::Tensor& roi_weight,
        bool segment_and_ignore,
        bool require_float = false);

    /// Fuse mask band remap + optional ROI + thin-structure weight boost into a single kernel pass.
    /// Populates `struct_out` ([H,W] Float32) and returns the base photometric weight (`ws.photometric_weight`).
    [[nodiscard]] geosun::splat::core::Tensor fuse_photometric_mask_and_structure_weight(
        MaskPreprocessWorkspace& ws,
        const geosun::splat::core::Tensor& user_mask,
        const geosun::splat::core::Tensor& roi_weight,
        const geosun::splat::core::Tensor& structure_map,
        geosun::splat::core::Tensor& struct_out,
        bool segment_and_ignore,
        float structure_gain);

    /// Fuse Segment / SegmentAndIgnore opacity-penalty band + pow + mean/grad.
    [[nodiscard]] MaskOpacityPenalty fuse_mask_opacity_penalty(
        MaskPreprocessWorkspace& ws,
        const geosun::splat::core::Tensor& alpha,
        const geosun::splat::core::Tensor& mask_raw,
        const geosun::splat::core::Tensor& roi_weight,
        float power,
        float scale,
        bool segment_and_ignore,
        bool log_barrier = false,
        float solid_scale = 0.0f,
        const geosun::splat::core::Tensor& solid_override_mask = {});

    /// Fuse AlphaConsistent abs/sign + mean + grad (weight typically 10.0f).
    [[nodiscard]] MaskOpacityPenalty fuse_alpha_consistent(
        MaskPreprocessWorkspace& ws,
        const geosun::splat::core::Tensor& alpha,
        const geosun::splat::core::Tensor& mask,
        const geosun::splat::core::Tensor& roi_weight,
        float weight);

} // namespace geosun::splat::training::losses
