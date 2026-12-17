/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace geosun::splat::raster {

struct ScratchAllocator {
    void* ctx = nullptr;
    void* (*allocate)(void* ctx, size_t bytes, size_t alignment) = nullptr;
    uint32_t* pinned_u32 = nullptr; // optional 2-element pinned host readback buffer [num_isects, vis_count]
};

struct CameraViewPod {
    uint8_t model_id = 5; // 1 = PINHOLE, 5 = OPENCV_FISHEYE
    int width = 0;
    int height = 0;
    float fx = 0.0f;
    float fy = 0.0f;
    float cx = 0.0f;
    float cy = 0.0f;
    float dist[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float max_theta = 0.0f; // precomputed monotonic fisheye domain (<= 0 => auto-compute on host)
    float R_w2c[9] = {1.0f, 0.0f, 0.0f,
                      0.0f, 1.0f, 0.0f,
                      0.0f, 0.0f, 1.0f};
    float t_w2c[3] = {0.0f, 0.0f, 0.0f};
    bool has_rolling_shutter = false;
    bool rs_readout_rows = true;
    float rs_rot[3] = {0.0f, 0.0f, 0.0f};
    float rs_trans[3] = {0.0f, 0.0f, 0.0f};
    float near_plane = 0.05f;
    float far_plane = 1e4f;
};

struct GaussianViewPod {
    int count = 0;
    const float* means = nullptr;
    const float* quats = nullptr;
    const float* log_scales = nullptr;
    const float* logit_opacities = nullptr;
    const float* sh0 = nullptr;
    const float* sb_lobes = nullptr;
    int num_sb_lobes = 0;
    float sb_min_beta = 0.25f;
    const uint8_t* free_mask = nullptr;
    bool mip_filter = false;
    bool tile_ray_sort = true;
    bool conservative_bounds = true;
};

struct RasterSavedState {
    void* opaque = nullptr;
    size_t opaque_bytes = 0;
    int visible_count = 0;
    int num_intersections = 0;
    const int32_t* vis_gids = nullptr; // [visible_count] compacted visible global splat IDs
    bool mip_filter = false;
};

struct RasterForwardOut {
    float* rgb = nullptr;
    float* alpha = nullptr;
    float* expected_depth = nullptr;
    float* median_depth = nullptr;
    float* depth_m2 = nullptr;
    float* normal_cam = nullptr;
    // Zero-copy background buffer: when saved_for_bwd != nullptr and bg_is_image == true,
    // caller must keep bg_rgb alive and immutable until rasterize_backward completes.
    const float* bg_rgb = nullptr;
    bool bg_is_image = false;
    float bg_solid[3] = {0.0f, 0.0f, 0.0f};
    float* max_screen_share_accum = nullptr;
    float* frame_screen_share = nullptr;
    float* blend_peak_accum = nullptr;
    uint32_t* rendered_count_accum = nullptr;
};

struct RasterBackwardIn {
    const float* v_rgb = nullptr;
    const float* v_alpha = nullptr;
    const float* v_expected_depth_coupled = nullptr;
    const float* v_expected_depth_value_only = nullptr;
    const float* v_median_depth = nullptr;
    const float* v_depth_m2 = nullptr;
    const float* v_normal_cam_value_only = nullptr;
    const float* pixel_error_map = nullptr;
    const float* free_space_limit = nullptr;      // [H * W] >0 max empty air depth along ray
    const float* free_space_weight = nullptr;     // [H * W] per-pixel free-space suppression weight
    const float* behind_surface_limit = nullptr;  // [H * W] >0 behind kill, -2 glass, -1 opaque edge/192
    const float* behind_surface_weight = nullptr; // [H * W] per-pixel behind-surface kill weight
    const float* prior_surface_depth = nullptr;   // [H * W] >0 solid prior depth, <0 Transition 192 (-dc)
    const float* behind_distrust = nullptr;       // [N] per-splat ghost confidence in [0,1] (nullptr => 1.0)
    const uint8_t* in_roi_mask = nullptr;         // [N] optional cropbox ROI mask (nullptr => all in ROI)
    const uint8_t* mask_band = nullptr;           // [H * W] MaskBand (0=Ignore, 1=Sky, 2=Transition, 3=Solid; nullptr => Solid)
    float hole_sens_weight = 1.0f;                // Weight on alpha-hole exposure term (Delta T_final)^2 in marginal sens
    bool value_only_depth_channel = true;
    bool value_only_normal_grad = true;
};

struct GaussianGradOut {
    float* v_means = nullptr;
    float* v_quats = nullptr;
    float* v_log_scales = nullptr;
    float* v_logit_opacities = nullptr;
    float* v_sh0 = nullptr;
    float* v_sb_lobes = nullptr;
    float* v_bg_rgb = nullptr;              // Accumulating (+=): caller must zero before bwd chain
    float* splat_error_accum = nullptr;
    float* splat_weight_accum = nullptr;
    float* frame_blend_weight = nullptr;    // Per-frame total blend weight sum (cleared each step)
    float* frame_splat_error = nullptr;     // Per-frame sum_p (w_i * err_p); overrides splat_error_accum when set
    float* frame_marginal_sens = nullptr;   // Per-frame exact removal marginal sensitivity sum_{p in fg} m_i(p)
    float* frame_transition_weight = nullptr; // Per-frame sum_{p in Transition} w_i
    float* frame_fg_weight = nullptr;       // Per-frame sum_{p in fg} w_i (Solid || Transition)
    float* behind_distrust_accum = nullptr;
    float* front_confirm_accum = nullptr;   // Weight accumulated matching |tau - |d_prior|| <= tol (T_i >= 0.50)
    float* blend_peak_accum = nullptr;      // Max w_i = alpha_i * T_i per splat computed in backward
    uint8_t* splat_touched = nullptr;
    bool skip_dense_zero = false;           // Caller already owns zeroed N-buffers and clears vis_gids sparsely
};

float compute_fisheye_max_theta(const float dist[4]) noexcept;

bool rasterize_forward(
    const CameraViewPod& cam,
    const GaussianViewPod& gaussians,
    ScratchAllocator scratch,
    const RasterForwardOut& out,
    RasterSavedState* saved_for_bwd,
    cudaStream_t stream);

bool rasterize_backward(
    const CameraViewPod& cam,
    const GaussianViewPod& gaussians,
    const RasterSavedState& saved,
    ScratchAllocator scratch,
    const RasterBackwardIn& grad_in,
    const GaussianGradOut& grad_out,
    cudaStream_t stream);

} // namespace geosun::splat::raster
