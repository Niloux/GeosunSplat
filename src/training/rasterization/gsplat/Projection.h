/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "Common.h"
#include <cstdint>
#include <cuda_runtime.h>

namespace gsplat_lfs {

    struct VisibleSplat;

    void launch_projection_ut_3dgs_fused_kernel(
        // inputs
        const float* means,     // [N, 3]
        const float* quats,     // [N, 4]
        const float* scales,    // [N, 3]
        const float* opacities, // [N] optional (can be nullptr)
        const float* viewmats0, // [C, 4, 4]
        const float* viewmats1, // [C, 4, 4] optional
        const float* Ks,        // [C, 3, 3]
        uint32_t N,
        uint32_t C,
        uint32_t image_width,
        uint32_t image_height,
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        CameraModelType camera_model,
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,     // optional
        const float* tangential_coeffs, // optional
        const float* thin_prism_coeffs, // optional
        // outputs
        int32_t* radii,       // [C, N, 2] or [count, 2]
        float* means2d,       // [C, N, 2] or [count, 2]
        float* depths,        // [C, N] or [count]
        float* conics,        // [C, N, 3] or [count, 3]
        float* compensations, // [C, N] or [count] optional (can be nullptr)
        float* dilations,     // [C, N] or [count] optional (can be nullptr)
        cudaStream_t stream = nullptr,
        uint32_t count = 0,
        const int32_t* vis_gids = nullptr,
        bool calc_compensations = false);

    size_t query_vis_select_workspace_bytes(uint32_t N, cudaStream_t stream);

    void projection_ut_3dgs_cull_and_select(
        const float* means,
        const float* quats,
        const float* scales,
        const float* opacities,
        const float* viewmats0,
        const float* viewmats1,
        const float* Ks,
        uint32_t N,
        uint32_t image_width,
        uint32_t image_height,
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        bool calc_compensations,
        CameraModelType camera_model,
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        uint8_t* vis_mask,
        int32_t* vis_gids_out,
        uint32_t* d_nnz_out,
        void* cub_ws,
        size_t cub_ws_bytes,
        cudaStream_t stream);

    void launch_build_chunk_aabb(
        const float* means,
        uint32_t N,
        float* chunk_aabb,
        cudaStream_t stream);

    // Single-pass compact UT projection. Optional tile_sub_masks culls splats whose
    // pixel-center footprint [px_min, px_max] x [py_min, py_max] lies strictly inside
    // <= 2x2 zero-mask tiles (matches 3DGUT ray evaluation at pixel centers (j+0.5, i+0.5)).
    void projection_ut_3dgs_compact(
        const float* means,
        const float* quats,
        const float* scales,
        const float* opacities,
        const float* viewmats0,
        const float* viewmats1,
        const float* Ks,
        uint32_t N,
        uint32_t image_width,
        uint32_t image_height,
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        bool calc_compensations,
        CameraModelType camera_model,
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        uint32_t max_vis_cap,
        int32_t* vis_gids_out,
        int32_t* radii_out,
        float* means2d_out,
        float* depths_out,
        float* conics_out,
        float* compensations_out,
        float* dilations_out,
        VisibleSplat* visible_splats_out,
        uint32_t* d_nnz_out,
        cudaStream_t stream,
        const float* chunk_aabb,
        uint32_t* d_culled_blocks_out,
        float precomputed_fisheye_max_angle,
        const uint32_t* tile_sub_masks,
        uint32_t tile_size,
        uint32_t num_tiles_x,
        uint32_t num_tiles_y,
        const float* chunk_max_log_scale,
        const uint32_t* d_active_max_r_px_bits,
        float chunk_log_scale_offset);

    void launch_scatter_gid_to_vis(
        const int32_t* vis_gids,
        uint32_t nnz,
        uint32_t N,
        int32_t* gid_to_vis,
        cudaStream_t stream,
        bool skip_fill);

} // namespace gsplat_lfs
