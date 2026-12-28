/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace geosun::splat::training::kernels {

    struct GutShapeRegularization {
        const float* blend_peak = nullptr; // [N], zero for splats absent from the view
        float log_scale_weight = 0.0f;
        float* scale_loss_out = nullptr;
        float dc_max_rgb = 1.0f;
        const float* opacity_raw = nullptr;
        float* opacity_grad = nullptr;
        float opacity_reg_weight = 0.0f;
        float* opacity_loss_out = nullptr;
    };

    struct GutSkyEligibilityInputs {
        const float* means = nullptr;  // [N, 3]
        const float* depths = nullptr; // [count] camera-space depth from gsplat_ctx->depths_ptr
        int width = 0;
        int height = 0;
        const float* mask_f32 = nullptr;
        const uint8_t* mask_u8 = nullptr;
        bool mask_segment_and_ignore = false;
        bool mask_solid_band_authored = false;
        const float* depth_prior = nullptr;     // [depth_height, depth_width], optional
        int depth_width = 0;
        int depth_height = 0;
        bool depth_metric_exact = false;
        float depth_scale = 0.0f;
        float depth_shift = 0.0f;
        bool has_cropbox = false; // non-inverse CropBox only
        float model_to_cropbox_rows[12]{};
        float crop_min[3]{};
        float crop_max[3]{};
    };

    struct GutSkyNullspaceRegularization {
        const float* means = nullptr;         // [N, 3]
        const float* sh0 = nullptr;           // [N, sh0_stride], first 3 floats are DC SH coeffs
        int sh0_stride = 3;
        const float* cam_position = nullptr;  // [3] device pointer
        const float* sky_sh_coeffs = nullptr; // [K, 3] device pointer
        int sky_sh_degree = 3;
        const float* sky_cubemap = nullptr; // [6, res, res, 3] device pointer, optional
        int sky_cubemap_res = 0;
        float sky_up_x = 0.0f;
        float sky_up_y = -1.0f;
        float sky_up_z = 0.0f;
        float weight = 0.0f;
        const uint8_t* eligible_mask = nullptr; // [N], optional; 0 skips splat
        const uint8_t* sky_support = nullptr;   // [32 * 64] UInt8, optional
        float sky_e1_x = 1.0f;
        float sky_e1_y = 0.0f;
        float sky_e1_z = 0.0f;
        float sky_e2_x = 0.0f;
        float sky_e2_y = 0.0f;
        float sky_e2_z = 1.0f;
        bool linear_opacity_grad = false;
    };

    // The per-splat regularizers that FastGS folds into its fused Adam, for the GUT path, whose backward leaves
    // plain optimizer gradients: the spike-shape (effective rank) penalty on the log scales and the base-colour
    // range penalty on sh0. Same terms, normalization and loss reporting as the fused kernel; the colour gate is
    // not applied (every channel regularized). Gradients accumulate into the optimizer's; losses add to
    // caller-owned device scalars (either may be null). A zero weight skips its term.
    void launch_gut_param_regularization(
        const float* log_scales, // [N, 3]
        float* scales_grad,      // [N, 3]
        const float* sh0,        // [N, sh0_stride], first three are the DC colour coefficients
        float* sh0_grad,         // [N, sh0_stride]
        int sh0_stride,
        int n,
        float erank_weight,
        float dc_weight,
        float* erank_loss_out,
        float* dc_loss_out,
        cudaStream_t stream = nullptr,
        const GutShapeRegularization& shape = {});

    // Only projected rows have initialized mip compensation. Preserve values from other tiles.
    void capture_gut_mip_compensation(
        const int32_t* radii, const float* compensation, float* view_compensation,
        size_t n, cudaStream_t stream, const int32_t* vis_gids = nullptr, size_t out_limit = 0);

    // Record per-splat sky-nullspace eligibility from 2D projection, masks, depth prior, and CropBox.
    void capture_gut_sky_nullspace_eligibility(
        const int32_t* radii, const float* means2d, const GutSkyEligibilityInputs& inputs,
        uint8_t* eligible_out, size_t count, cudaStream_t stream, const int32_t* vis_gids = nullptr,
        size_t out_limit = 0);

    // One update per camera after all tiles have contributed to the MRNF coverage row.
    // When opacity_grad_stride != 1 (e.g. 32 for compact AoS geometry grads), opacity_grad is
    // indexed by vis index `tid * opacity_grad_stride` instead of global splat index `vis_gids[tid]`.
    void launch_gut_visible_opacity_regularization(
        const float* opacity_raw, const float* coverage, const float* mip_compensation,
        float* opacity_grad, size_t n, float weight, float inverse_image_area, cudaStream_t stream,
        const GutSkyNullspaceRegularization& sky_nullspace = {},
        const int32_t* vis_gids = nullptr, size_t vis_count = 0,
        int opacity_grad_stride = 1);

    // Post-step Spherical Beta constraint kernel: applies visible-only beta-attenuated decoupled color
    // and chroma decay (p_rgb -= (color_decay*exp(-beta_+) + chroma_decay*exp(-0.75*beta_+)*(a_c - mean_a))
    // * d_softplus(p_rgb)), floors raw RGB at -0.75 to prevent permanent float32 gradient death, and
    // clamps sharpness beta into [min_beta, max_beta]. When sr_seed != 0, applies unbiased FP16
    // stochastic rounding so sub-ULP regularization decay does not stall.
    void launch_gut_sb_post_step(
        __half* sb_params, // [N, sb_lobes * 6] float16
        size_t n,
        int sb_lobes,
        float min_beta,
        float max_beta,
        float color_decay,
        float chroma_decay = 0.0f,
        const float* blend_peak = nullptr, // [N], nullable; when non-null, decays visible splats only
        cudaStream_t stream = nullptr,
        const bool* crop_damping_mask = nullptr,
        int crop_damping_mask_size = 0,
        float cropbox_lr_scale = 1.0f,
        uint32_t sr_seed = 0u);

} // namespace geosun::splat::training::kernels
