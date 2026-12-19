/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "RasterizeToPixelsFromWorld3DGSBwdImpl.cuh"

namespace gsplat_lfs {

    void launch_bwd_splat_extra_cdim4(
        const dim3 grid, const dim3 threads, const bool global_shutter, const bool perfect_pinhole,
        const float* means, const float* quats, const float* scales,
        const float* colors, const float* opacities, const float* backgrounds,
        const float* bg_images, const bool* masks, const float* compensations,
        const float* dilations, const uint32_t C, const uint32_t N,
        const uint32_t image_width, const uint32_t image_height, const uint32_t tile_size,
        const uint32_t tile_width, const uint32_t tile_height,
        const float* viewmats0, const float* viewmats1, const float* Ks,
        const CameraModelType camera_model, const ShutterType rs_type,
        const float* radial_coeffs, const float* tangential_coeffs, const float* thin_prism_coeffs,
        const int32_t* tile_offsets, const int32_t* flatten_ids,
        const float* render_alphas, const int32_t* last_ids,
        const float* v_render_colors, const float* v_render_alphas,
        float* v_means, float* v_quats, float* v_scales, float* v_colors, float* v_opacities,
        float* densification_weight, float* densification_error, const float* densification_error_map,
        const void* edge_weight_map, float* edge_score_out,
        const cudaStream_t stream, const TileRange tiles, const ScreenFootprint& footprint,
        const ColorVarianceRender& color_variance, float* blend_peak_out,
        const RenderGradPlanes& grad_planes, const bool edge_weight_fp16,
        const ExtraDepthBwd& extra_depth, const int32_t* vis_gids,
        const VisibleSplat* visible_splats, const CompactVjpGradBuf& compact_vjp) {
        launch_bwd_splat_for_extra<4, true, false>(
            grid, threads, global_shutter, perfect_pinhole,
            means, quats, scales, colors, opacities, backgrounds, bg_images, masks,
            compensations, dilations, C, N, image_width, image_height, tile_size,
            tile_width, tile_height, viewmats0, viewmats1, Ks, camera_model, rs_type,
            radial_coeffs, tangential_coeffs, thin_prism_coeffs, tile_offsets, flatten_ids,
            render_alphas, last_ids, v_render_colors, v_render_alphas,
            v_means, v_quats, v_scales, v_colors, v_opacities,
            densification_weight, densification_error, densification_error_map,
            edge_weight_map, edge_score_out, stream, tiles, footprint,
            color_variance, blend_peak_out, grad_planes, edge_weight_fp16,
            extra_depth, vis_gids, visible_splats, compact_vjp);
    }

} // namespace gsplat_lfs
