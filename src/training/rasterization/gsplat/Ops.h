/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "Common.h"
#include "TileBatch.h"
#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <functional>
#include <tuple>
#include <vector>

namespace gsplat_lfs {

    //=========================================================================
    // Spherical Harmonics
    //=========================================================================

    // Canonical dense Float32 SH-rest storage: [N, layout_rest, 3] row-major.
    struct ShRestSource {
        const float* f32_canonical = nullptr;
        uint32_t layout_rest = 0; // K_rest coefficients per primitive (3, 8, or 15)
    };

    // One thread per splat; reads canonical Float32 rest coefficients directly (SH0-3 forward viewing/eval).
    void spherical_harmonics_streamed_fwd(
        uint32_t degrees_to_use,
        const float* dirs, // [C, N, 3]
        const float* sh0,  // [N, 3]
        const ShRestSource& sh_rest,
        uint32_t C,
        uint32_t N,
        float* colors, // [C, N, color_stride] or [nnz, color_stride]
        uint32_t color_stride,
        cudaStream_t stream,
        const int32_t* radii = nullptr, // [C, N, 2] optional: skip invisible elements
        const int32_t* vis_gids = nullptr);

    // SH0-only backward: adds dL/d(sh0) straight into v_sh0, summing C cameras.
    // Throws std::invalid_argument if degrees_to_use > 0 and v_shN != nullptr.
    void spherical_harmonics_streamed_bwd(
        uint32_t degrees_to_use,
        const float* dirs,     // [C, N, 3] or [nnz, 3]
        const float* v_colors, // [C, N, color_stride] or [nnz, color_stride]
        uint32_t C,
        uint32_t N,
        uint32_t color_stride,
        float* v_sh0, // [global_N, 3], accumulated
        float* v_shN, // must be null (SH1-3 backward removed)
        cudaStream_t stream,
        const int32_t* vis_gids = nullptr,
        const float* sh0_clamp_ref = nullptr,
        uint32_t active_trainable_count = 0);

    //=========================================================================
    // Tile Intersection
    //=========================================================================

    struct IntersectSpeculativePending {
        cudaEvent_t count_event = nullptr;
        const int64_t* h_n_isects = nullptr;
        int64_t spec_cap = 0;
        size_t rewind_mark = 0;
        size_t retain_mark = 0;
        bool active = false;
    };

    struct IntersectTileResult {
        int32_t* tiles_per_gauss;        // [C, N] - output buffer provided by caller
        int64_t* isect_ids;              // [n_sort] sorted keys (sentinel-padded)
        uint32_t* isect_keys32 = nullptr;// [n_sort] optional 32-bit packed keys
        int32_t* flatten_ids;            // [n_sort] sorted ids (sentinel-padded)
        int64_t n_isects;                // Exact count, including an over-budget count-only result
        int32_t n_sort;                  // Sorted key count (high-water capacity)
        bool sub_tile_masks;             // Keys hold sub-tile masks in place of depths
        const int32_t* tile_order = nullptr; // [n_tiles] optional descending LPT tile order
        IntersectSpeculativePending speculative{};
    };

    // Called with a pair list that is sorted and has tile offsets but whose count the host has
    // not checked yet; work queued here overlaps that check.
    using IntersectQueuedFn = std::function<void(const IntersectTileResult&)>;

    struct IntersectArenaHooks {
        std::function<char*(size_t)> allocate;
        std::function<size_t()> mark;
        std::function<void(size_t)> rewind;
        std::function<void()> retain_current;
        std::function<void(size_t)> reserve;
        std::function<size_t()> available_bytes;
        bool retain_outputs = true;
    };

    // An over-budget result has n_isects > 0 and n_sort == 0: subdivide whole
    // tiles before rendering. No partial list may be accepted.
    // isect_ids / flatten_ids point into a thread-local grow-only cache.
    // Do NOT cudaFree them; release via release_intersect_thread_local_cache()
    // only at thread/training shutdown.
    IntersectTileResult intersect_tile(
        const float* means2d,        // [C, N, 2]
        const int32_t* radii,        // [C, N, 2]
        const float* depths,         // [C, N]
        const int32_t* camera_ids,   // [nnz] optional (nullptr for dense)
        const int32_t* gaussian_ids, // [nnz] optional (nullptr for dense)
        uint32_t C,
        uint32_t N,
        uint32_t tile_size,
        uint32_t tile_width,
        uint32_t tile_height,
        bool sort,
        int32_t* tiles_per_gauss_out, // [C, N] pre-allocated output
        cudaStream_t stream = nullptr,
        int32_t* isect_offsets = nullptr, TileRange tiles = {}, // [C * tile_h * tile_w + 1]
        const float* conics = nullptr,                          // [C, N, 3] optional: cull missed tiles
        const uint32_t* tile_sub_masks = nullptr,               // [C, tile_h, tile_w] optional: live sub-tiles
        const IntersectQueuedFn& before_count_wait = {},
        const IntersectArenaHooks* arena_hooks = nullptr,
        bool allow_speculative = false,
        int64_t spec_cap_override = 0,
        float near_plane = 0.0f,
        float far_plane = 0.0f);

    void launch_gather_band_counts_kernel(
        const int32_t* tiles_per_gauss,
        const int32_t* depth_order,
        int32_t* band_counts_out,
        uint32_t n_elements,
        cudaStream_t stream = nullptr);

    void finalize_speculative_intersect_count(int64_t n_isects);

    struct IntersectCacheStats {
        size_t total_committed_bytes = 0;
        size_t cum_tiles_bytes = 0;
        size_t isect_ids_bytes = 0;
        size_t isect_values_bytes = 0;
        size_t sort_ids_bytes = 0;
        size_t sort_values_bytes = 0;
        size_t depth_order_bytes = 0;
        size_t tile_order_bytes = 0;
    };

    IntersectCacheStats intersect_thread_local_cache_stats() noexcept;

    bool release_intersect_thread_local_cache() noexcept;

    void intersect_offset(
        const int64_t* isect_ids, // [n_isects]
        int32_t n_isects,
        uint32_t C,
        uint32_t tile_width,
        uint32_t tile_height,
        int32_t* isect_offsets, // [C, tile_height, tile_width] output
        cudaStream_t stream = nullptr);

    //=========================================================================
    // Quaternion to Rotation Matrix
    //=========================================================================

    void quats_to_rotmats(
        const float* quats, // [N, 4]
        int64_t N,
        float* rotmats, // [N, 3, 3] output
        cudaStream_t stream = nullptr);

    void add_noise(
        float* raw_opacities, // [N] - modified in-place
        float* raw_scales,    // [N, 3] - modified in-place
        float* raw_quats,     // [N, 4] - modified in-place
        const float* noise,   // [N, 3]
        float* means,         // [N, 3] - modified in-place
        int64_t N,
        float current_lr,
        cudaStream_t stream = nullptr);

    //=========================================================================
    // View Direction Computation for SH
    //=========================================================================

    void compute_view_dirs(
        const float* means,    // [N, 3]
        const float* viewmats, // [C, 4, 4]
        uint32_t C,
        uint32_t N,
        float* dirs, // [C, N, 3] output
        cudaStream_t stream = nullptr,
        const int32_t* vis_gids = nullptr);

    //=========================================================================
    // Projection - Unscented Transform for 3DGS
    //=========================================================================

    void projection_ut_3dgs_fused(
        // inputs
        const float* means,     // [N, 3]
        const float* quats,     // [N, 4]
        const float* scales,    // [N, 3]
        const float* opacities, // [N] optional (can be nullptr)
        const float* viewmats0, // [C, 4, 4]
        const float* viewmats1, // [C, 4, 4] optional for rolling shutter
        const float* Ks,        // [C, 3, 3]
        uint32_t N,
        uint32_t C,
        uint32_t image_width,
        uint32_t image_height,
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        bool calc_compensations,
        ::CameraModelType camera_model,
        const ::UnscentedTransformParameters& ut_params,
        ::ShutterType rs_type,
        const float* radial_coeffs,     // [C, 6/4] optional
        const float* tangential_coeffs, // [C, 2] optional
        const float* thin_prism_coeffs, // [C, 2] optional
        // outputs (pre-allocated)
        int32_t* radii,       // [C, N, 2] or [count, 2]
        float* means2d,       // [C, N, 2] or [count, 2]
        float* depths,        // [C, N] or [count]
        float* conics,        // [C, N, 3] or [count, 3]
        float* compensations, // [C, N] or [count] optional
        float* dilations,     // [C, N] or [count] optional, mip filter
        cudaStream_t stream = nullptr,
        uint32_t count = 0,
        const int32_t* vis_gids = nullptr);

    size_t query_vis_select_workspace_bytes(uint32_t N, cudaStream_t stream = nullptr);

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
        ::CameraModelType camera_model,
        const ::UnscentedTransformParameters& ut_params,
        ::ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        uint8_t* vis_mask,
        int32_t* vis_gids_out,
        uint32_t* d_nnz_out,
        void* cub_ws,
        size_t cub_ws_bytes,
        cudaStream_t stream = nullptr);

    struct alignas(16) VisibleSplat {
        float4 xyz_or_gro_opac; // .xyz = world mean (RS) or Mt*(cam_o-mean) (GS); .w = activated_opac * comp
        float4 mt_c0_pad;       // .xyz = Mt column 0; .w = 0.0f padding
        float4 mt_c1_maxgd;     // .xyz = Mt column 1; .w = max_grayDist (2*__logf(255*opac)+1e-3, or -1.f if opac < 1/255)
        float4 mt_c2_pad;       // .xyz = Mt column 2; .w = 0.0f padding
    };
    static_assert(sizeof(VisibleSplat) == 64);

    // 128-byte aligned per-visible-splat backward accumulator line (1 exact L2 cache line).
    // Sector-aligned 128B AoS gradient line per visible splat (4 x 32B L2 sectors):
    //   Sector 0 [0..7]:   v_Mt[0..7] (column-major mat3 gradient)
    //   Sector 1 [8..12]:  v_Mt[8], v_gro[0..2], v_opac; [13..15] padding
    //   Sector 2 [16..22]: v_rgb[0..2], blend_peak (atomicMax), dens_w, dens_e, edge_score; [23] padding
    //   Sector 3 [24..26]: v_norm[0..2]; [27] padding; [28..31]: normal_prior (T_cam[0..2], W_sum)
    struct alignas(128) CompactVjpLine {
        float f[32];
    };
    static_assert(sizeof(CompactVjpLine) == 128);

    struct CompactVjpGradBuf {
        float* v_mt = nullptr;    // [nnz, 9] column-major mat3 gradient
        float* v_gro = nullptr;   // [nnz, 3]
        float* v_opac = nullptr;  // [nnz] pre-compensation opacity grad
        uint32_t nnz = 0;
        CompactVjpLine* aos = nullptr; // [nnz] 128B-aligned unified AoS line (used by bwd_micro_kernel)
        bool clear_after_scatter = false; // warp-coalesced clear of touched AoS lines in scatter for persistent reuse
        // When true, visible_splat_aos_vjp_scatter_kernel writes compact geometry gradients
        // (f[0..2]=v_means, f[4..7]=v_quats, f[8..10]=v_scales, f[11]=v_opacities) back into
        // aos[vid] and clears f[12..31], instead of scattering into dense [N] gradient buffers.
        bool compact_geom_out = false;
        // 0 = all N splats trainable; > 0 freezes [active_trainable_count, N) so frozen proxy
        // splats participate in exact depth-sorted forward & transmittance-coupled backward
        // while receiving zero parameter/meta writes and zero Adam/MRNF state.
        uint32_t active_trainable_count = 0;
        [[nodiscard]] __host__ __device__ bool enabled() const noexcept {
            return nnz > 0 && v_mt != nullptr && v_gro != nullptr && v_opac != nullptr;
        }
        [[nodiscard]] __host__ __device__ bool aos_enabled() const noexcept {
            return nnz > 0 && aos != nullptr;
        }
    };

    struct PersistentCompactAos {
        CompactVjpLine* aos = nullptr; // [capacity] 128B-aligned, zero-invariant between steps
        uint32_t capacity = 0;
        bool* dirty = nullptr;         // true when full zeroing is required before reuse
        bool compact_geom_out = false; // keep f[0..11] live as compact geometry gradients for optimizer.step()
    };
    // Scale-aware camera-origin residual threshold (meters) for linearizing rolling-shutter
    // camera origins across a sub-tile:
    //   - On meter-scale real scenes (|o0| ~ 5..100 m), 1.5e-6 * L1(o0) stays safely above
    //     FP32 ULP rounding of -(R_inv * t) so real frames keep the fast linear_rs path.
    //   - On tiny synthetic scenes (|o0| < 1 m) or large rotations, falls back to exact
    //     per-scanline camera origins. 4-row sub-tiles cap at 1.8e-5 m (~(3/7)^2 * 1e-4 m)
    //     to match 8-row curvature classification.
    inline constexpr float kLinearRsMaxResidualM = 1e-4f;
    inline constexpr float kLinearRsMaxResidual4M = 1.8e-5f;
    inline constexpr float kLinearRsMinResidualM = 1e-6f;
    inline constexpr float kLinearRsRelResidual = 1.5e-6f;

    __host__ __device__ inline float linear_rs_threshold_sq(
        const float ox, const float oy, const float oz, const bool is_4row = false) {
        const float l1 = (ox >= 0.f ? ox : -ox) + (oy >= 0.f ? oy : -oy) + (oz >= 0.f ? oz : -oz);
        const float cap = is_4row ? kLinearRsMaxResidual4M : kLinearRsMaxResidualM;
        float t = kLinearRsRelResidual * l1;
        if (t < kLinearRsMinResidualM) t = kLinearRsMinResidualM;
        if (t > cap) t = cap;
        return t * t;
    }

    inline bool fwd_micro_dispatches_global_shutter(
        const bool global_shutter,
        const bool perfect_pinhole,
        const ::CameraModelType camera_model,
        const float* unit_rays) {
        const bool cached_rays = !perfect_pinhole && unit_rays != nullptr &&
                                 camera_model != ::CameraModelType::PINHOLE &&
                                 camera_model != ::CameraModelType::ORTHO;
        return global_shutter && (perfect_pinhole || cached_rays);
    }

    inline bool bwd_splat_dispatches_global_shutter(
        const bool global_shutter,
        const bool perfect_pinhole,
        const ::CameraModelType camera_model,
        const float* unit_rays) {
        const bool cached_rays = !perfect_pinhole && unit_rays != nullptr &&
                                 camera_model != ::CameraModelType::PINHOLE &&
                                 camera_model != ::CameraModelType::ORTHO;
        return global_shutter && (perfect_pinhole || cached_rays);
    }

    // Matches GSPLAT_GUT_SPLAT_BWD environment override used by Rasterization.cpp.
    bool use_splat_backward_env() noexcept;

    void launch_visible_splat_vjp_scatter_kernel(
        const VisibleSplat* visible_splats,
        const float* means, const float* quats, const float* scales, const float* opacities,
        const float* compensations, const float* dilations,
        const int32_t* vis_gids,
        const float* viewmats0, bool global_shutter,
        const CompactVjpGradBuf& compact_vjp,
        float* v_means, float* v_quats, float* v_scales, float* v_opacities,
        cudaStream_t stream);

    // Optional post-backward work fused directly into visible_splat_aos_vjp_scatter_kernel
    // so MRNF per-step error/peak folding and angular screen-share updates happen
    // in-register without writing/reading/clearing intermediate [N] buffers or relaunching.
    struct FusedScatterPostBwd {
        float* shares_out = nullptr;
        const float* cam_pos = nullptr;
        bool mrnf_fold = false;
        float* refine_weight = nullptr;
        float* dens_cov_sum = nullptr; // densification_info + 2 * N
        float* dens_err_cnt = nullptr; // densification_info + 3 * N
        __half* coverage_views = nullptr;
        float* coverage_peak_sum = nullptr;
        float* coverage_sq_sum = nullptr;
        __half* blend_peak = nullptr;
        __half* renders = nullptr;
        __half* rendered_count = nullptr;
        float blend_peak_inv_scale = 1.0f;
        // Compact per-vis-splat normalized edge score [nnz], optional weight [nnz], + weight/count accumulator [N].
        float* edge_score_compact = nullptr;
        float* edge_weight_compact = nullptr;
        float* edge_view_counts = nullptr;
        float edge_min_coverage = 0.0f;
        // Per-256-splat-block active blend_peak flag [ceil(N/256)] for fast lazy-Adam early exit.
        uint8_t* active_block_bp = nullptr;
    };

    void launch_visible_splat_aos_vjp_scatter_kernel(
        const VisibleSplat* visible_splats,
        const float* means, const float* quats, const float* scales, const float* opacities,
        const float* compensations, const float* dilations,
        const int32_t* vis_gids,
        const float* viewmats0, bool global_shutter,
        uint32_t channels,
        const CompactVjpGradBuf& compact_vjp,
        float* v_means, float* v_quats, float* v_scales, float* v_colors, float* v_opacities,
        float* densification_weight, float* densification_error,
        float* edge_score_out, float* blend_peak_out,
        bool overwrite_v_colors,
        cudaStream_t stream,
        const float* ref_viewmat = nullptr,
        bool v_colors_rgb_only = false,
        bool skip_untouched_v_colors = false,
        const FusedScatterPostBwd& fused_post_bwd = {});

    // Clear compact geometry gradient slots f[0..11] in aos[0..nnz) and reset gid_to_vis[vis_gids[vid]] = -1
    // in one coalesced pass after AdamOptimizer::step() consumes the compact geometry gradients.
    void launch_clear_compact_geom_and_gid_to_vis(
        CompactVjpLine* aos,
        const int32_t* vis_gids,
        uint32_t nnz,
        int32_t* gid_to_vis,
        uint32_t model_n,
        cudaStream_t stream);

    void launch_build_chunk_aabb(
        const float* means,
        uint32_t N,
        float* chunk_aabb,
        cudaStream_t stream = nullptr);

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
        ::CameraModelType camera_model,
        const ::UnscentedTransformParameters& ut_params,
        ::ShutterType rs_type,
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
        cudaStream_t stream = nullptr,
        const float* chunk_aabb = nullptr,
        uint32_t* d_culled_blocks_out = nullptr,
        float precomputed_fisheye_max_angle = -1.0f,
        const uint32_t* tile_sub_masks = nullptr,
        uint32_t tile_size = 0u,
        uint32_t num_tiles_x = 0u,
        uint32_t num_tiles_y = 0u,
        const float* chunk_max_log_scale = nullptr,
        const uint32_t* d_active_max_r_px_bits = nullptr,
        float chunk_log_scale_offset = 0.0f);

    struct PersistentGidToVis {
        int32_t* buffer = nullptr;
        uint32_t size = 0;
        bool* dirty = nullptr;
        void (*clear_fn)(const int32_t* vis_gids, uint32_t nnz, int32_t* gid_to_vis, cudaStream_t stream) = nullptr;
        bool keep_alive_after_callback = false; // caller (compact geom Adam) clears buffer and dirty flag
    };

    void launch_scatter_gid_to_vis(
        const int32_t* vis_gids,
        uint32_t nnz,
        uint32_t N,
        int32_t* gid_to_vis,
        cudaStream_t stream = nullptr,
        bool skip_fill = false);

    //=========================================================================
    // Rasterization - Forward
    //=========================================================================

    void rasterize_to_pixels_from_world_3dgs_fwd(
        // Gaussian parameters
        const float* means,       // [N, 3]
        const float* quats,       // [N, 4]
        const float* scales,      // [N, 3]
        const float* colors,      // [C, N, channels]
        const float* opacities,   // [C, N]
        const float* backgrounds, // [C, channels] (can be nullptr) - solid color
        const float* bg_images,   // [C, channels, H, W] (can be nullptr) - per-pixel background
        const bool* masks,        // [C, tile_height, tile_width] (can be nullptr)
        // [C, N] mip filter: opacity factor and world variance added to every squared scale (nullptr: off)
        const float* compensations,
        const float* dilations,
        // dimensions
        uint32_t C,
        uint32_t N,
        uint32_t n_isects,
        uint32_t channels,
        uint32_t image_width,
        uint32_t image_height,
        uint32_t tile_size,
        // camera
        const float* viewmats0, // [C, 4, 4]
        const float* viewmats1, // [C, 4, 4] optional
        const float* Ks,        // [C, 3, 3]
        ::CameraModelType camera_model,
        const ::UnscentedTransformParameters& ut_params,
        ::ShutterType rs_type,
        const float* radial_coeffs,     // optional
        const float* tangential_coeffs, // optional
        const float* thin_prism_coeffs, // optional
        // intersections
        const int32_t* tile_offsets, // [C, tile_height, tile_width]
        const int32_t* flatten_ids,  // [n_isects]
        // outputs (pre-allocated)
        float* renders,    // [C, image_height, image_width, channels]
        float* alphas,     // [C, image_height, image_width, 1]
        int32_t* last_ids, // [C, image_height, image_width]
        cudaStream_t stream = nullptr, TileRange tiles = {},
        float* median_depth = nullptr,
        const ScreenFootprint& footprint = {},
        int32_t* median_ids = nullptr, // lets the micro-tile forward cull sub-tiles
        float* median_deltas = nullptr,
        const int32_t* vis_gids = nullptr,
        float ring_width = 0.0f,
        const VisibleSplat* visible_splats = nullptr);

    //=========================================================================
    // Rasterization - Backward
    //=========================================================================

    struct ColorVarianceRender {
        const float* render_colors = nullptr;    // [C, channels, H, W] forward render output
        const float* pixel_weight = nullptr;     // [C, H, W] (or [H, W] when C == 1)
        const float* pixel_weight_sum = nullptr; // [1] device scalar sum(pixel_weight)
        float* loss_out = nullptr;               // [1] optional device scalar loss
        float weight = 0.0f;

#ifdef __CUDACC__
        __host__ __device__
#endif
        [[nodiscard]] bool enabled() const { return weight > 0.0f && render_colors != nullptr; }
    };

    struct RenderGradPlanes {
        const float* v_rgb = nullptr;        // [3, H, W] CHW
        const float* v_depth = nullptr;      // [1, H, W]
        const float* v_normal = nullptr;     // [3, H, W] CHW
        const float* v_depth_sq = nullptr;   // [1, H, W]
        const float* normal_prior = nullptr; // [C, 3, H, W] CHW: w_tilde(p) * t_hat(p) on solid pixels (0 if inactive)
        float* splat_normal_prior = nullptr; // [C * active_n, 4] non-AoS fallback accumulator (T_cam[0..2], W_sum)

#ifdef __CUDACC__
        __host__ __device__
#endif
        [[nodiscard]] bool enabled() const {
            return v_rgb != nullptr || v_depth != nullptr || v_normal != nullptr || v_depth_sq != nullptr;
        }
    };

    struct ExtraDepthBwd {
        const float* v_median_depth = nullptr;     // [C, H, W]
        const int32_t* median_ids = nullptr;       // [C, H, W] isect_idx from forward (-1 if none)
        const float* median_deltas = nullptr;      // [C, H, W] (d_m - d_{m-1}) from forward (0 if first splat)
        const float* free_space_limit = nullptr;   // [C, H, W] >0 empty-ray depth limit (0 = off)
        const float* free_space_weight = nullptr;  // [C, H, W] per-pixel uniform 1x opacity suppression weight
        const float* v_depth_value_only = nullptr; // [C, H, W] depth gradient kept off opacity/transmittance
        bool value_only_depth_channel = false;     // keep kDepthChannel off opacity/transmittance (ED/RGB_ED)
        bool value_only_normal_grad = false;       // keep normal channels (4..6) off opacity/transmittance
        bool value_only_median_alpha = false;      // keep median depth off opacity/transmittance

#ifdef __CUDACC__
        __host__ __device__
#endif
        [[nodiscard]] bool has_median() const { return v_median_depth != nullptr && median_ids != nullptr; }
#ifdef __CUDACC__
        __host__ __device__
#endif
        [[nodiscard]] bool has_free_space() const {
            return free_space_limit != nullptr && free_space_weight != nullptr;
        }
#ifdef __CUDACC__
        __host__ __device__
#endif
        [[nodiscard]] bool has_value_only_depth() const { return v_depth_value_only != nullptr; }
#ifdef __CUDACC__
        __host__ __device__
#endif
        [[nodiscard]] bool enabled() const {
            return has_median() || has_free_space() ||
                   has_value_only_depth() || value_only_depth_channel || value_only_normal_grad ||
                   value_only_median_alpha;
        }
    };

#ifdef __CUDACC__
    __host__ __device__ __forceinline__
#else
    inline
#endif
    float free_space_effective_weight(
        const float depth,
        const float fs_lim,
        const float fs_weight) {
        return (fs_lim > 0.0f && fs_weight > 0.0f && depth > 0.0f && depth < fs_lim)
                   ? fs_weight
                   : 0.0f;
    }

    void rasterize_to_pixels_from_world_3dgs_bwd(
        // Gaussian parameters
        const float* means,       // [N, 3]
        const float* quats,       // [N, 4]
        const float* scales,      // [N, 3]
        const float* colors,      // [C, N, channels]
        const float* opacities,   // [C, N]
        const float* backgrounds, // [C, channels] optional - solid color
        const float* bg_images,   // [C, channels, H, W] optional - per-pixel background
        const bool* masks,        // optional
        // [C, N] mip filter: opacity factor and world variance added to every squared scale (nullptr: off)
        const float* compensations,
        const float* dilations,
        // dimensions
        uint32_t C,
        uint32_t N,
        uint32_t n_isects,
        uint32_t channels,
        uint32_t image_width,
        uint32_t image_height,
        uint32_t tile_size,
        // camera
        const float* viewmats0, // [C, 4, 4]
        const float* viewmats1, // [C, 4, 4] optional
        const float* Ks,        // [C, 3, 3]
        ::CameraModelType camera_model,
        const ::UnscentedTransformParameters& ut_params,
        ::ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        // intersections
        const int32_t* tile_offsets, // [C, tile_height, tile_width]
        const int32_t* flatten_ids,  // [n_isects]
        // forward outputs
        const float* render_alphas, // [C, image_height, image_width, 1]
        const int32_t* last_ids,    // [C, image_height, image_width]
        // gradients of outputs
        const float* v_render_colors, // [C, image_height, image_width, channels]
        const float* v_render_alphas, // [C, image_height, image_width, 1]
        // gradient outputs (pre-allocated, accumulated with atomics)
        float* v_means,                       // [N, 3]
        float* v_quats,                       // [N, 4]
        float* v_scales,                      // [N, 3]
        float* v_colors,                      // [C, active_n, splat_color_stride_for_channels(channels)]
        float* v_opacities,                   // [C, N]
        float* densification_weight,          // [N] or nullptr
        float* densification_error,           // [N] or nullptr
        const float* densification_error_map, // [H, W] or nullptr
        const void* edge_weight_map,          // [H, W] Float32 or Float16 or nullptr
        float* edge_score_out,                // [N] or nullptr
        cudaStream_t stream = nullptr, TileRange tiles = {},
        const ScreenFootprint& footprint = {},
        const ColorVarianceRender& color_variance = {},
        float* blend_peak_out = nullptr,
        const RenderGradPlanes& grad_planes = {},
        bool edge_weight_fp16 = false,
        const ExtraDepthBwd& extra_depth = {},
        const int32_t* vis_gids = nullptr,
        const VisibleSplat* visible_splats = nullptr,
        const CompactVjpGradBuf& compact_vjp = {});

    //=========================================================================
    // High-level API: Fully fused rasterization with SH evaluation
    //=========================================================================

    struct RasterizeWithSHResult {
        // Caller must pre-allocate these buffers:
        float* render_colors;     // [C, H, W, channels]
        float* render_alphas;     // [C, H, W, 1]
        int32_t* radii;           // [C, N, 2]
        float* means2d;           // [C, N, 2]
        float* depths;            // [C, N]
        float* colors;            // [C, N, channels]
        float* dirs;              // [C, N, 3] viewing directions for SH
        float* conics;            // [C, N, 3] covariance matrices
        int32_t* tiles_per_gauss; // [C, N]
        int32_t* tile_offsets;    // [C, tile_height, tile_width]
        int32_t* last_ids;        // [C, H, W]
        float* compensations;     // [C, N] optional (can be nullptr)
        float* dilations;         // [C, N] optional (can be nullptr)
        VisibleSplat* visible_splats = nullptr;
        bool skip_projection = false;
        bool profile_fwd_started = false;
        // Borrowed from TLS high-water isect cache — do NOT cudaFree.
        int64_t* isect_ids;                  // [n_isects]
        uint32_t* isect_keys32 = nullptr;    // [n_sort] optional 32-bit packed keys
        int32_t* flatten_ids;                // [n_sort]
        int64_t n_isects;
        int32_t n_sort = 0;
        bool sub_tile_masks = false;         // isect_ids/isect_keys32 hold sub-tile masks
        bool tile_keys32_exact_4x8 = false;  // isect_keys32 bits 24..31 hold exact 4x8 hit masks
        const int32_t* tile_order = nullptr; // [n_tiles] optional LPT tile order
        std::vector<TileBatch> batches;      // Empty on the ordinary single-batch path
        IntersectSpeculativePending speculative{};
    };

    void rasterize_from_world_with_sh_fwd(
        // Gaussian parameters
        const float* means,     // [N, 3]
        const float* quats,     // [N, 4]
        const float* scales,    // [N, 3]
        const float* opacities, // [N]
        const float* sh0,       // [N, 1, 3]
        const ShRestSource& shN,
        uint32_t sh_degree,
        const float* backgrounds, // [C, channels] optional - solid color
        const float* bg_images,   // [C, channels, H, W] optional - per-pixel background
        const bool* masks,        // optional
        // dimensions
        uint32_t N,
        uint32_t C,
        uint32_t K, // number of SH coefficients
        uint32_t image_width,
        uint32_t image_height,
        uint32_t tile_size,
        // camera
        const float* viewmats0, // [C, 4, 4]
        const float* viewmats1, // [C, 4, 4] optional
        const float* Ks,        // [C, 3, 3]
        ::CameraModelType camera_model,
        // settings
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        float scaling_modifier,
        bool calc_compensations,
        int render_mode, // 0=RGB, 1=D, 2=ED, 3=RGB_D, 4=RGB_ED
        const ::UnscentedTransformParameters& ut_params,
        ::ShutterType rs_type,
        const float* radial_coeffs,     // optional
        const float* tangential_coeffs, // optional
        const float* thin_prism_coeffs, // optional
        // outputs (result struct with pre-allocated buffers)
        RasterizeWithSHResult& result,
        cudaStream_t stream = nullptr,
        // Rolling shutter: the reference camera for view directions and per-splat
        // depth/normal features. nullptr uses viewmats0.
        const float* reference_viewmats = nullptr,
        float* median_depth = nullptr,
        // [C, tile_height, tile_width] live sub-tile bits; pairs only reach those sub-tiles.
        const uint32_t* tile_sub_masks = nullptr,
        const float* cached_unit_rays = nullptr,
        int32_t* median_ids = nullptr,
        const __half* sb_params = nullptr, // [N, sb_lobes * 6] optional float16
        uint32_t sb_lobes = 0,
        float* median_deltas = nullptr,
        const IntersectArenaHooks* arena_hooks = nullptr,
        const int32_t* vis_gids = nullptr,
        uint32_t nnz = 0,
        float ring_width = 0.0f,
        bool allow_speculative = false,
        int64_t spec_cap_override = 0,
        uint32_t sb_active_count = 0);

    void rasterize_from_world_with_sh_bwd(
        // Gaussian parameters
        const float* means,     // [N, 3]
        const float* quats,     // [N, 4]
        const float* scales,    // [N, 3]
        const float* opacities, // [N]
        uint32_t sh_degree,
        const float* backgrounds, // [C, channels] optional - solid color
        const float* bg_images,   // [C, channels, H, W] optional - per-pixel background
        const bool* masks,        // optional
        // dimensions
        uint32_t N,
        uint32_t C,
        uint32_t image_width,
        uint32_t image_height,
        uint32_t tile_size,
        // camera
        const float* viewmats0, // [C, 4, 4]
        const float* viewmats1, // optional
        const float* Ks,        // [C, 3, 3]
        ::CameraModelType camera_model,
        // settings
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        float scaling_modifier,
        bool calc_compensations,
        int render_mode,
        const ::UnscentedTransformParameters& ut_params,
        ::ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        // saved from forward
        const float* render_alphas,  // [C, H, W, 1]
        const int32_t* last_ids,     // [C, H, W]
        const int32_t* tile_offsets, // [C, tile_height, tile_width]
        const int32_t* flatten_ids,  // [n_isects]
        uint32_t n_isects,
        const float* colors,        // [C, N, channels]
        const float* dirs,          // [C, N, 3]
        const int32_t* radii,       // [C, N, 2]
        const float* means2d,       // [C, N, 2]
        const float* depths,        // [C, N]
        const float* compensations, // [C, N]
        const float* dilations,     // [C, N]
        // gradients of outputs
        const float* v_render_colors, // [C, H, W, channels]
        const float* v_render_alphas, // [C, H, W, 1]
        // gradient outputs (pre-allocated, accumulated)
        float* v_means,                       // [N, 3]
        float* v_quats,                       // [N, 4]
        float* v_scales,                      // [N, 3]
        float* v_opacities,                   // [N]
        float* v_sh0,                         // [N, 3], accumulated
        float* v_shN,                         // swizzled SH-rest, accumulated; may be null
        float* densification_weight,          // [N] or nullptr
        float* densification_error,           // [N] or nullptr
        const float* densification_error_map, // [H, W] or nullptr
        const void* edge_weight_map,          // [H, W] Float32 or Float16 or nullptr
        float* edge_score_out,                // [N] or nullptr
        cudaStream_t stream = nullptr,
        const std::vector<TileBatch>& batches = {}, int32_t* tiles_per_gauss = nullptr,
        const float* reference_viewmats = nullptr, // as in the forward
        const float* conics = nullptr,             // [C, N, 3] the forward's, so tile batches re-cull alike
        const int64_t* tile_keys = nullptr,        // the forward's keys when they hold sub-tile masks
        const uint32_t* tile_sub_masks = nullptr,  // the forward's, so tile batches re-cull alike
        const ColorVarianceRender& color_variance = {},
        float* blend_peak_out = nullptr,
        float* color_grad_workspace = nullptr, // [C, active_n, v_color_stride] (stride 3 for RGB-only AoS, else splat_color_stride)
        const float* cached_unit_rays = nullptr,
        const RenderGradPlanes& grad_planes = {},
        const std::function<void(const float*, const float*, uint32_t, const int32_t*, cudaStream_t)>& on_sh_colors_ready = {},
        const uint32_t* tile_keys32 = nullptr,
        bool edge_weight_fp16 = false,
        const int32_t* tile_order = nullptr,
        const ExtraDepthBwd& extra_depth = {},
        const __half* sb_params = nullptr, // [N, sb_lobes * 6] optional float16
        uint32_t sb_lobes = 0,
        float* v_sb_params = nullptr,      // [N, sb_lobes * 6], accumulated
        const IntersectArenaHooks* arena_hooks = nullptr,
        const int32_t* vis_gids = nullptr,
        uint32_t nnz = 0,
        const float* sh0_clamp_ref = nullptr,
        const VisibleSplat* visible_splats = nullptr,
        const PersistentGidToVis* persistent_gid_to_vis = nullptr,
        bool fused_colors_trust_blend_peak = false,
        bool tile_keys32_exact_4x8 = false,
        const FusedScatterPostBwd* fused_post_bwd = nullptr,
        bool* out_fused_applied = nullptr,
        const PersistentCompactAos* persistent_aos = nullptr,
        uint32_t active_trainable_count = 0);

} // namespace gsplat_lfs
