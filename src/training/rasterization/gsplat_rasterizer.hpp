/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/error.hpp"
#include "core/splat_data.hpp"
#include "gsplat/Common.h"
#include "gsplat/TileBatch.h"
#include "optimizer/adam_optimizer.hpp"
#include "optimizer/render_output.hpp"
#include <cstdint>
#include <cuda_runtime.h>
#include <expected>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace gsplat_lfs {
    struct VisibleSplat;
}

namespace gsplat_lfs {
    struct FusedScatterPostBwd;
}

namespace geosun::splat::training {

    class RasterizerPhaseArena;

    // Render modes for gsplat rasterizer
    enum class GsplatRenderMode {
        RGB = 0,     // RGB only
        D = 1,       // Depth only
        ED = 2,      // Expected depth
        RGB_D = 3,   // RGB + depth
        RGB_ED = 4,  // RGB + expected depth
        RGB_D_N = 5, // RGB + accumulated depth + camera-space normals + accumulated squared depth
        BAND = 6     // Forward-only 3-channel occupancy line (m0, c0, c1) for mesh extraction
    };

    // Forward pass context - holds raw pointers needed for backward (arena allocated)
    struct GsplatRasterizeContext {
        // Raw pointers to arena-allocated intermediate buffers
        geosun::splat::core::Tensor camera_rays;       // [H,W,3], depth-to-camera-position multiplier
        float* render_colors_ptr = nullptr;  // [C, channels, H, W]
        float* render_alphas_ptr = nullptr;  // [C, 1, H, W]
        int32_t* radii_ptr = nullptr;        // [C, N, 2]
        float* means2d_ptr = nullptr;        // [C, N, 2]
        float* depths_ptr = nullptr;         // [C, N]
        float* colors_ptr = nullptr;         // [C, active_n, splat_color_stride_for_channels(channels)]
        float* dirs_ptr = nullptr;           // [C, N, 3]
        int32_t* tile_offsets_ptr = nullptr; // [C, tile_height, tile_width]
        int32_t* last_ids_ptr = nullptr;     // [C, H, W]
        float* compensations_ptr = nullptr;  // [C, N] or nullptr
        float* dilations_ptr = nullptr;      // [C, N] or nullptr
        const gsplat_lfs::VisibleSplat* visible_splats_ptr = nullptr; // [nnz] compacted AoS or nullptr

        // Borrowed from the frame's phase_arena retained prefix (do NOT free).
        // Valid from forward through backward; released when end_frame runs.
        int64_t* isect_ids_ptr = nullptr;
        uint32_t* isect_keys32_ptr = nullptr;
        bool sub_tile_masks = false; // isect_ids/isect_keys32 hold sub-tile masks in place of depths
        bool tile_keys32_exact_4x8 = false; // isect_keys32 bits 24..31 hold exact 4x8 hit masks
        int32_t* flatten_ids_ptr = nullptr;
        int64_t n_isects = 0;
        std::vector<gsplat_lfs::TileBatch> batches;
        int32_t* tiles_per_gauss_ptr = nullptr;
        const float* conics_ptr = nullptr; // arena; tile batches re-cull with it in backward
        int32_t n_sort = 0;
        const int32_t* tile_order_ptr = nullptr;

        // Saved input tensors (references, not copies)
        geosun::splat::core::Tensor means;               // [N, 3]
        geosun::splat::core::Tensor quats;               // [N, 4]
        geosun::splat::core::Tensor scales;              // [N, 3]
        geosun::splat::core::Tensor opacities;           // [N]
        geosun::splat::core::Tensor sh0;                 // [N, 1, 3]
        geosun::splat::core::Tensor shN;                 // Resident FP32 or q16 SH-rest buffer
        geosun::splat::core::Tensor sb_params;           // [N, sb_lobes * 6] optional
        geosun::splat::core::Tensor bg_color;            // [3] or [C, 3]

        // Camera pointers (kept alive by K_tensor)
        const float* viewmat_ptr = nullptr;      // [C, 4, 4]
        const float* cam_position_ptr = nullptr; // [3], world; owned by the camera
        const float* K_ptr = nullptr;            // [C, 3, 3]
        geosun::splat::core::Tensor K_tensor;              // Keeps K_ptr alive

        // Rolling shutter: world-to-camera of the first and last readout line of the
        // render window. viewmat_ptr stays the reference (mid-readout) pose.
        const float* shutter_viewmats_ptr = nullptr; // [2, 4, 4] or nullptr
        ShutterType shutter_type = ShutterType::GLOBAL;
        geosun::splat::core::Tensor shutter_viewmats; // Keeps shutter_viewmats_ptr alive

        // Distortion coefficients
        const float* radial_ptr = nullptr;
        const float* tangential_ptr = nullptr;
        const float* thin_prism_ptr = nullptr;
        geosun::splat::core::Tensor radial_cuda;
        geosun::splat::core::Tensor tangential_cuda;
        geosun::splat::core::Tensor thin_prism_cuda;

        // Dimensions
        uint32_t N = 0;
        uint32_t active_trainable_n = 0; // 0 = all N trainable; >0 freezes [active_trainable_n, N)
        uint32_t nnz = 0;
        int32_t* vis_gids_ptr = nullptr; // [nnz] sorted surviving global Gaussian ids (nullptr when dense)
        geosun::splat::core::Tensor vis_gids; // Keeps vis_gids_ptr alive when written directly into TLS cache
        bool chunk_culling_enabled = false;
        uint32_t K_sh = 0;
        uint32_t channels = 0;
        uint32_t tile_width = 0;
        uint32_t tile_height = 0;

        // Settings
        uint32_t sh_degree = 0;
        uint32_t sb_lobes = 0;
        bool sb_active = false;
        uint32_t image_width = 0;
        uint32_t image_height = 0;
        uint32_t tile_size = 0;
        float eps2d = 0.0f;
        float near_plane = 0.0f;
        float far_plane = 0.0f;
        float radius_clip = 0.0f;
        float scaling_modifier = 1.0f;
        bool calc_compensations = false;
        GsplatRenderMode render_mode = GsplatRenderMode::RGB;
        CameraModelType camera_model = PINHOLE;
        float tan_half_fov_x = 1.0f;
        float tan_half_fov_y = 1.0f;

        // Memory arena frame ID (for releasing arena memory in backward)
        uint64_t frame_id = 0;
        std::shared_ptr<RasterizerPhaseArena> phase_arena;
        // Stream the forward chained the arena frame on; release/backward match.
        cudaStream_t stream = nullptr;

        // Tile-based training (0 = full image)
        int render_tile_x_offset = 0;
        int render_tile_y_offset = 0;
        int render_tile_width = 0;
        int render_tile_height = 0;

        // Background image for per-pixel blending (optional, empty = use bg_color)
        geosun::splat::core::Tensor bg_image;

        geosun::splat::core::Tensor tile_sub_masks; // [tile_height, tile_width] live sub-tiles, or empty for all
        const float* unit_rays_ptr = nullptr;
        int32_t* median_ids_ptr = nullptr;
        geosun::splat::core::Tensor median_ids; // Keeps median_ids_ptr alive when allocated internally
        float* median_deltas_ptr = nullptr;
        geosun::splat::core::Tensor median_deltas; // Keeps median_deltas_ptr (d_m - d_{m-1}) alive when allocated internally
    };

    // Accumulates FP64 removal energy into aligned CUDA UInt8 [N, sizeof(double)] storage.
    // The caller zeros these bytes once; each call adds a view without clearing them.
    geosun::splat::Status gsplat_accumulate_pop_scores(const GsplatRasterizeContext& ctx, geosun::splat::core::Tensor& scores);

    // Controls hierarchical per-256-splat chunk AABB culling during compact UT projection.
    // ReadOnly snapshots an already-valid cache without mutating SplatData (safe under shared locks).
    enum class ChunkCullMode : uint8_t {
        Off = 0,
        ReadOnly = 1,
        BuildIfMissing = 2,
    };

    // Forward pass with optional tiling (tile_width/height=0 = full image)
    // bg_image is optional - if provided, uses per-pixel background blending instead of solid color
    std::expected<std::pair<RenderOutput, GsplatRasterizeContext>, std::string> gsplat_rasterize_forward(
        geosun::splat::core::Camera& viewpoint_camera,
        geosun::splat::core::SplatData& gaussian_model,
        geosun::splat::core::Tensor& bg_color,
        int tile_x_offset = 0,
        int tile_y_offset = 0,
        int tile_width = 0,
        int tile_height = 0,
        float scaling_modifier = 1.0f,
        GsplatRenderMode render_mode = GsplatRenderMode::RGB,
        bool use_gut = false,
        const geosun::splat::core::Tensor& bg_image = {},
        // [H, W] Float32 pixel weights: pixels farther than one 8 px sub-tile from any
        // weight > 0 are not rasterized and stay background with zero alpha.
        const geosun::splat::core::Tensor& pixel_weights = {},
        float* median_depth = nullptr,
        uint32_t cull_margin = 8,
        bool enable_sb = true,
        float ring_width = 0.0f,
        bool allow_speculative = true,
        int64_t spec_cap_override = 0,
        ChunkCullMode chunk_cull_mode = ChunkCullMode::Off);

    // Single source of truth for whether gsplat_rasterize_backward will execute the fused
    // compact AoS scatter path (matching Rasterization.cpp:use_compact_vjp + stage_means).
    [[nodiscard]] bool gsplat_backward_will_use_fused_aos(
        const GsplatRasterizeContext& ctx,
        bool has_extra_depth,
        bool value_only_geometry_grad,
        bool stage_means) noexcept;

    struct GsplatColorVarianceLoss {
        geosun::splat::core::Tensor loss;
        float weight = 0.0f;
        geosun::splat::core::Tensor pixel_weight;
    };

    // Temporary storage for loss work consumed before rasterizer backward.
    std::function<char*(size_t)> begin_gsplat_loss_phase(GsplatRasterizeContext& ctx);
    [[nodiscard]] size_t gsplat_loss_phase_available_bytes(const GsplatRasterizeContext& ctx);

    // Explicit backward pass - computes gradients and accumulates into optimizer
    void gsplat_rasterize_backward(
        const GsplatRasterizeContext& ctx,
        const geosun::splat::core::Tensor& grad_image,
        const geosun::splat::core::Tensor& grad_alpha,
        geosun::splat::core::SplatData& gaussian_model,
        AdamOptimizer& optimizer,
        const geosun::splat::core::Tensor& pixel_error_map = {},
        const geosun::splat::core::Tensor& edge_weight_map = {},
        geosun::splat::core::Tensor edge_score_out = {},
        const geosun::splat::core::Tensor& grad_depth = {},
        const geosun::splat::core::Tensor& grad_normal = {},
        float flatten_weight = 0.f,
        const GsplatColorVarianceLoss& color_variance = {},
        core::Tensor blend_peak_out = {}, // [N], raised to max(alpha * T) across the view's tiles
        const geosun::splat::core::Tensor& grad_depth_sq = {},
        int fuse_shN_iteration = -1,
        const geosun::splat::core::Tensor& grad_median_depth = {},
        const geosun::splat::core::Tensor& free_space_limit = {},
        const geosun::splat::core::Tensor& free_space_weight = {},
        const geosun::splat::core::Tensor& grad_depth_value_only = {},
        bool value_only_geometry_grad = false,
        const gsplat_lfs::FusedScatterPostBwd* mrnf_fused_post_bwd = nullptr,
        bool* out_mrnf_fused_applied = nullptr,
        const geosun::splat::core::Tensor& normal_prior = {},
        bool couple_normal_alpha = false,
        const geosun::splat::core::Tensor& solid_surface_depth = {},
        const geosun::splat::core::Tensor& solid_surface_weight = {});

    // Release per-thread renderer caches before the owning CUDA stream is torn down.
    bool release_gsplat_rasterizer_thread_local_caches() noexcept;

    // Convenience wrapper for inference (no backward needed).
    // Defaults to ChunkCullMode::ReadOnly so shared-lock / const callers never mutate SplatData.
    inline RenderOutput gsplat_rasterize(
        geosun::splat::core::Camera& viewpoint_camera,
        geosun::splat::core::SplatData& gaussian_model,
        geosun::splat::core::Tensor& bg_color,
        float scaling_modifier = 1.0f,
        GsplatRenderMode render_mode = GsplatRenderMode::RGB,
        bool use_gut = false,
        bool enable_sb = true,
        const geosun::splat::core::Tensor& bg_image = {},
        float ring_width = 0.0f,
        ChunkCullMode chunk_cull_mode = ChunkCullMode::ReadOnly) {
        auto result = gsplat_rasterize_forward(
            viewpoint_camera, gaussian_model, bg_color, 0, 0, 0, 0,
            scaling_modifier, render_mode, use_gut,
            bg_image, {}, nullptr, 8, enable_sb, ring_width,
            /*allow_speculative=*/true, /*spec_cap_override=*/0, chunk_cull_mode);
        if (!result) {
            throw std::runtime_error(result.error());
        }
        // Isect/flatten ids live in the frame's phase_arena prefix and are released on end_frame.
        // Stream-ordered arena end_frame keeps the frame chain intact (a
        // streamless end_frame would force a device sync on the calling — often
        // UI — thread every inference render).
        const cudaStream_t stream = result->second.stream;
        auto& arena = core::GlobalArenaManager::instance().get_arena();
        arena.end_frame(result->second.frame_id, stream);
        return result->first;
    }

    // Inference-only rasterization does not mutate the camera; this overload avoids
    // forcing callers with const camera handles to cast away constness at the call site.
    inline RenderOutput gsplat_rasterize(
        const geosun::splat::core::Camera& viewpoint_camera,
        geosun::splat::core::SplatData& gaussian_model,
        geosun::splat::core::Tensor& bg_color,
        float scaling_modifier = 1.0f,
        GsplatRenderMode render_mode = GsplatRenderMode::RGB,
        bool use_gut = false,
        bool enable_sb = true,
        const geosun::splat::core::Tensor& bg_image = {},
        float ring_width = 0.0f,
        ChunkCullMode chunk_cull_mode = ChunkCullMode::ReadOnly) {
        return gsplat_rasterize(
            const_cast<geosun::splat::core::Camera&>(viewpoint_camera),
            gaussian_model,
            bg_color,
            scaling_modifier,
            render_mode,
            use_gut,
            enable_sb,
            bg_image,
            ring_width,
            chunk_cull_mode);
    }

} // namespace geosun::splat::training
