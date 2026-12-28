/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "Common.h"
#include <cuda_fp16.h>

namespace gsplat_lfs {
    // Geometry channels use camera Z for pinhole cameras and radial distance for
    // fisheye/panoramic cameras. Normals are camera-space, facing the camera.
    // Per-splat feature buffers use compact stride `splat_color_stride_for_channels(channels)`:
    //   - channels == 8: stride 6 [R, G, B, Nx, Ny, Nz] (normals at offsets 3..5; RGB 0..2 untouched here)
    //   - channels == 4: stride 3 [R, G, B]
    //   - channels == 3: stride 3 [R, G, B]
    void geometry_features_fwd(const float* means, const float* quats, const float* scales,
                               const float* viewmats, float* features,
                               uint32_t N, uint32_t C, uint32_t channels,
                               CameraModelType model, cudaStream_t stream,
                               const int32_t* radii = nullptr,
                               const int32_t* vis_gids = nullptr);
    void geometry_features_bwd(const float* means, const float* quats, const float* scales,
                               const float* viewmats, const float* grad_features,
                               float* grad_means, float* grad_quats,
                               uint32_t N, uint32_t C, uint32_t channels,
                               CameraModelType model, cudaStream_t stream,
                               const int32_t* vis_gids = nullptr,
                               float* grad_scales = nullptr,
                               const float* splat_normal_prior = nullptr,
                               uint32_t active_trainable_count = 0);
    void flatten_scale_grad(const float* scales, float* grad_scales, uint32_t N,
                            float weight, cudaStream_t stream, const float* blend_peak = nullptr);
    void geometry_camera_rays(float* rays, uint32_t width, uint32_t height,
                              const float* K, CameraModelType model, const float* radial,
                              const float* tangential, const float* thin_prism, cudaStream_t stream);
    void expected_depth_bwd(const float* depth_accum, const float* alpha,
                            float* grad_depth, float* grad_alpha, uint32_t pixels, cudaStream_t stream,
                            bool skip_alpha_grad = false);
    // Fused visible-splat forward evaluation for C == 1, SH degree 0 (+ optional Spherical Beta + CDIM=8 normals).
    // Replaces compute_view_dirs + sh_fwd<0> + sb_add_fwd + geometry_features_fwd in a single pass.
    void eval_visible_splat_features_fwd(
        const float* means,
        const float* quats,
        const float* scales,
        const float* sh0,
        const __half* sb_params,
        uint32_t sb_lobes,
        const float* viewmat,
        const int32_t* radii,
        const int32_t* vis_gids,
        uint32_t active_n,
        uint32_t channels,
        float* dirs_out,
        float* colors_out,
        cudaStream_t stream,
        uint32_t sb_active_count = 0);
} // namespace gsplat_lfs
