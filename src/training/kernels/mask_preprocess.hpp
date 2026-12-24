/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace geosun::splat::training::kernels {

    /// SegmentAndIgnore band bounds for Float32 masks in [0,1], as returned by
    /// the pipelined loader and by Camera::load_and_get_mask(binarize=false).
    /// UInt8 masks still carry 0..255 samples and are normalized by the fused kernels.
    ///
    ///   value > 224       → solid keep      (photometric weight 1, solid alpha→1 barrier)
    ///   160 < value ≤ 224 → transition keep (photometric weight 1, no opacity penalty)
    ///   128 ≤ value ≤ 160 → sky / segment   (opacity penalty→0, no photometric weight)
    ///   value < 128       → ignore          (no loss at all)
    ///
    /// Midpoints between adjacent eight-bit levels preserve their classification
    /// despite floating-point error in the normalization by 255.
    inline constexpr uint8_t kMaskSegmentByteMin = 128;
    inline constexpr uint8_t kMaskKeepByteMin = 160;
    inline constexpr uint8_t kMaskSolidByteMin = 224;
    inline constexpr uint8_t kMaskTransitionByte = 192;
    inline constexpr float kMaskKeepMin = 160.5f / 255.0f;
    inline constexpr float kMaskSegmentMin = 127.5f / 255.0f;
    inline constexpr float kMaskSolidMin = 224.5f / 255.0f;
    inline constexpr float kMaskTransitionValue = 192.0f / 255.0f;

    /// Photometric mask weight modes for the fused preprocess kernel.
    /// BinaryGt0: weight = (mask > 0)  — Segment / Ignore after binarize
    /// SegmentAndIgnore: weight = (mask > kMaskKeepMin) — keep only the "keep" band
    enum class MaskPhotoMode : int {
        BinaryGt0 = 0,
        SegmentAndIgnore = 1,
    };

    /// Opacity-penalty band modes.
    /// BinaryGt0: bg = 1 - mask_as_float (UInt8/Bool → 0/1; Float32 pass-through)
    /// SegmentAndIgnore: bg = 1 iff kMaskSegmentMin ≤ mask ≤ kMaskKeepMin
    /// (the Ignore band is FG for the penalty)
    enum class MaskOpacityMode : int {
        BinaryGt0 = 0,
        SegmentAndIgnore = 1,
    };

    /// Fuse SegmentAndIgnore / Segment / Ignore photometric remapping + optional ROI
    /// into a single float32 [H,W] weight map (allocation-free; writes into `out`).
    ///
    /// UInt8 samples are scaled by 1/255 before the band comparison, so both
    /// entry points share one value domain:
    /// BinaryGt0 — UInt8: nonzero → 1; Float32: pass-through.
    /// SegmentAndIgnore — value > kMaskKeepMin → 1.
    void launch_fuse_photometric_mask_weight_u8(
        const uint8_t* mask,
        const float* roi_weight, // nullable
        float* out,
        int H,
        int W,
        MaskPhotoMode mode,
        cudaStream_t stream = nullptr);

    void launch_fuse_photometric_mask_weight_f32(
        const float* mask,
        const float* roi_weight, // nullable
        float* out,
        int H,
        int W,
        MaskPhotoMode mode,
        cudaStream_t stream = nullptr);

    /// Fuse mask band remap + optional ROI + thin-structure weight boost into a single pass.
    /// Writes `base_out` (nullable) = base photometric weight and `struct_out` = base * (1 + gain * s).
    void launch_fuse_photometric_mask_and_structure_weight_u8(
        const uint8_t* mask,
        const float* roi_weight, // nullable
        const void* structure,
        bool structure_is_u8,
        float* base_out,         // nullable
        float* struct_out,
        int H,
        int W,
        MaskPhotoMode mode,
        float gain,
        cudaStream_t stream = nullptr);

    void launch_fuse_photometric_mask_and_structure_weight_f32(
        const float* mask,
        const float* roi_weight, // nullable
        const void* structure,
        bool structure_is_u8,
        float* base_out,         // nullable
        float* struct_out,
        int H,
        int W,
        MaskPhotoMode mode,
        float gain,
        cudaStream_t stream = nullptr);

    /// Zero `values` [H,W] wherever the mask gives no photometric weight, with the
    /// same per-mode reading as launch_fuse_photometric_mask_weight_*.
    void launch_zero_where_photometric_weight_is_zero_u8(
        float* values,
        const uint8_t* mask,
        int H,
        int W,
        MaskPhotoMode mode,
        cudaStream_t stream = nullptr);

    void launch_zero_where_photometric_weight_is_zero_f32(
        float* values,
        const float* mask,
        int H,
        int W,
        MaskPhotoMode mode,
        cudaStream_t stream = nullptr);

    /// Fuse band remap + (1-mask)^power + opacity penalty loss/grad into one pass.
    /// When `log_barrier` is false, penalizes linear `alpha`; when true, applies a
    /// C1 clamped convex barrier `-log(1 - alpha)` (clamped at 1 - 0.05, max slope 20).
    /// When `solid_scale > 0` in SegmentAndIgnore mode, also applies a C1 clamped
    /// deficit-only hinge barrier `-log(alpha) + 5.0 * max(0, 0.98 - alpha)^2`
    /// (linearly clamped at 0.05) on solid keep pixels (`> 224` or `solid_override_mask[i] != 0`).
    /// Writes grad_alpha[i] and loss_out[0] (sum of sky + solid terms over n pixels).
    /// Uses two-stage block reduce via `reduce_temp` (≥ min(num_blocks, 1024) floats).
    void launch_fuse_mask_opacity_penalty_u8(
        const float* alpha,
        const uint8_t* mask,
        const float* roi_weight, // nullable
        float* grad_alpha,
        float* reduce_temp,
        float* loss_out,
        int H,
        int W,
        float power,
        float scale,
        MaskOpacityMode mode,
        cudaStream_t stream = nullptr,
        bool log_barrier = false,
        float solid_scale = 0.0f,
        const uint8_t* solid_override_mask = nullptr);

    void launch_fuse_mask_opacity_penalty_f32(
        const float* alpha,
        const float* mask,
        const float* roi_weight, // nullable
        float* grad_alpha,
        float* reduce_temp,
        float* loss_out,
        int H,
        int W,
        float power,
        float scale,
        MaskOpacityMode mode,
        cudaStream_t stream = nullptr,
        bool log_barrier = false,
        float solid_scale = 0.0f,
        const uint8_t* solid_override_mask = nullptr);

    /// Add `boost * max(1 - alpha, solid 5x5 rim-diffused hole deficit)` onto `error_map` for
    /// solid keep pixels (`> 224` or `solid_override_mask[i] != 0`) so alpha holes trigger MRNF densification.
    void launch_add_solid_alpha_error_u8(
        const float* alpha,
        const uint8_t* mask,
        const uint8_t* solid_override_mask, // nullable
        float* error_map,
        int H,
        int W,
        float boost,
        cudaStream_t stream = nullptr);

    void launch_add_solid_alpha_error_f32(
        const float* alpha,
        const float* mask,
        const uint8_t* solid_override_mask, // nullable
        float* error_map,
        int H,
        int W,
        float boost,
        cudaStream_t stream = nullptr);

    /// Fuse AlphaConsistent path: abs/sign of (alpha - mask_as_float), optional ROI,
    /// mean * weight → loss, grad_alpha = sign * (weight / n) * roi.
    void launch_fuse_alpha_consistent_u8(
        const float* alpha,
        const uint8_t* mask,
        const float* roi_weight, // nullable
        float* grad_alpha,
        float* reduce_temp,
        float* loss_out,
        int H,
        int W,
        float weight,
        cudaStream_t stream = nullptr);

    void launch_fuse_alpha_consistent_f32(
        const float* alpha,
        const float* mask,
        const float* roi_weight, // nullable
        float* grad_alpha,
        float* reduce_temp,
        float* loss_out,
        int H,
        int W,
        float weight,
        cudaStream_t stream = nullptr);

    /// Fused single-pass construction of MRNF densification error map:
    /// ssim_to_error_map -> optional SegmentAndIgnore / Ignore mask -> optional 5x5 solid-alpha hole boost
    /// -> optional ROI weight -> optional thin-structure weight -> optional scalar scale.
    struct DensifyErrorMapParams {
        const float* ssim_map = nullptr;          // [C, H, W] contiguous
        int ssim_channels = 1;                    // 1 or 3
        bool square_error = false;
        const float* mask_f32 = nullptr;          // [H, W] optional
        const uint8_t* mask_u8 = nullptr;         // [H, W] optional
        bool mask_segment_and_ignore = false;
        bool mask_ignore = false;
        const float* alpha = nullptr;             // [H, W] optional (triggers 5x5 solid-alpha boost when solid_boost > 0)
        const uint8_t* solid_override = nullptr;  // [H, W] optional
        float solid_boost = 0.0f;
        const float* photo_weight = nullptr;      // [H, W] optional photometric weight (applied before solid-alpha hole boost)
        const float* obs_weight = nullptr;        // [H, W] optional radiometric observability weight (applied before solid-alpha hole boost)
        const float* roi_weight = nullptr;        // [H, W] optional
        const float* structure_f32 = nullptr;     // [H, W] optional
        const uint8_t* structure_u8 = nullptr;    // [H, W] optional
        float structure_gain = 0.0f;
        float final_scale = 1.0f;
        float* error_out = nullptr;               // [H, W] contiguous (may alias ssim_map when ssim_channels == 1)
        int H = 0;
        int W = 0;
    };

    void launch_build_densification_error_map(
        const DensifyErrorMapParams& params,
        cudaStream_t stream = nullptr);

} // namespace geosun::splat::training::kernels
