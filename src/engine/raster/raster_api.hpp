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
};

struct RasterSavedState {
    void* opaque = nullptr;
    size_t opaque_bytes = 0;
    int visible_count = 0;
    int num_intersections = 0;
};

struct RasterForwardOut {
    float* rgb = nullptr;
    float* alpha = nullptr;
    float* expected_depth = nullptr;
    float* median_depth = nullptr;
    float* depth_m2 = nullptr;
    float* normal_cam = nullptr;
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
    const float* behind_surface_limit = nullptr;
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
    float* behind_distrust_accum = nullptr;
    float* front_confirm_accum = nullptr;   // Optional: weight accumulated at tau <= behind_surface_limit (T_i >= 0.02)
    float* blend_peak_accum = nullptr;      // Optional: max w_i = alpha_i * T_i per splat computed in backward
    uint8_t* splat_touched = nullptr;
};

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
