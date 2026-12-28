/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "Rasterization.h"
#include "Common.h"
#include "GeometryFeatures.h"
#include "GutProfile.h"
#include "Intersect.h"
#include "Ops.h"
#include "SphericalBeta.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <stdexcept>
#include <utility>

namespace gsplat_lfs {

    // The micro-tile forward drops the pairs that blend no pixel of a sub-tile from the
    // keys the backward walks; GSPLAT_GUT_PRUNE=0 keeps every pair.
    static bool use_contributor_pruning() {
        static const bool enabled = [] {
            const char* value = std::getenv("GSPLAT_GUT_PRUNE");
            return value == nullptr || value[0] != '0';
        }();
        return enabled;
    }

    static bool use_micro_forward_enabled() {
        static const bool enabled = [] {
            const char* value = std::getenv("GSPLAT_GUT_MICRO_FWD");
            return value == nullptr || value[0] != '0';
        }();
        return enabled;
    }

    // Heavy-tile Split-K forward is opt-in (GSPLAT_GUT_SPLITK=1): during training,
    // speculative chunk mapping weakens tile_keys32 contributor pruning and adds
    // backward work that outweighs the forward savings once UT culling + 32-bit LPT
    // ordering are active.
    static bool use_splitk_forward_enabled() {
        static const bool enabled = [] {
            const char* value = std::getenv("GSPLAT_GUT_SPLITK");
            return value != nullptr && value[0] == '1';
        }();
        return enabled;
    }

    static size_t splitk_scratch_budget_cap_bytes() {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            return 0;
        }
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
            return 0;
        }
        constexpr size_t kGiB = size_t{1} << 30;
        if (prop.totalGlobalMem >= 10ULL * kGiB) {
            return size_t{16} << 20;
        }
        if (prop.totalGlobalMem >= 6ULL * kGiB) {
            return size_t{6} << 20;
        }
        return 0;
    }

    bool use_splat_backward_env() noexcept {
        static const bool enabled = [] {
            const char* value = std::getenv("GSPLAT_GUT_SPLAT_BWD");
            return value == nullptr || value[0] != '0';
        }();
        return enabled;
    }

    static size_t align256_bytes(const size_t n) {
        return (n + size_t{255}) & ~size_t{255};
    }

    //=========================================================================
    // Forward rasterization dispatcher
    //=========================================================================

    void rasterize_to_pixels_from_world_3dgs_fwd(
        const float* means,
        const float* quats,
        const float* scales,
        const float* colors,
        const float* opacities,
        const float* backgrounds,
        const float* bg_images,
        const bool* masks,
        const float* compensations,
        const float* dilations,
        uint32_t C,
        uint32_t N,
        uint32_t n_isects,
        uint32_t channels,
        uint32_t image_width,
        uint32_t image_height,
        uint32_t tile_size,
        const float* viewmats0,
        const float* viewmats1,
        const float* Ks,
        CameraModelType camera_model,
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        const int32_t* tile_offsets,
        const int32_t* flatten_ids,
        float* renders,
        float* alphas,
        int32_t* last_ids,
        cudaStream_t stream, TileRange tiles,
        float* median_depth,
        const ScreenFootprint& footprint,
        int32_t* median_ids,
        float* median_deltas,
        const int32_t* vis_gids,
        const float ring_width,
        const VisibleSplat* visible_splats) {
        gsplat_lfs::debug_validate_cuda_pointer(means, "means");
        gsplat_lfs::debug_validate_cuda_pointer(quats, "quats");
        gsplat_lfs::debug_validate_cuda_pointer(scales, "scales");
        gsplat_lfs::debug_validate_cuda_pointer(colors, "colors");
        gsplat_lfs::debug_validate_cuda_pointer(opacities, "opacities");
        gsplat_lfs::debug_validate_cuda_pointer(renders, "renders");
        gsplat_lfs::debug_validate_cuda_pointer(alphas, "alphas");
        gsplat_lfs::debug_validate_cuda_pointer(last_ids, "last_ids");

#define __LAUNCH_KERNEL__(CDIM)                                      \
    case CDIM:                                                       \
        launch_rasterize_to_pixels_from_world_3dgs_fwd_kernel<CDIM>( \
            means, quats, scales, colors, opacities,                 \
            backgrounds, bg_images, masks, compensations, dilations, \
            C, N, n_isects,                                          \
            image_width, image_height, tile_size,                    \
            viewmats0, viewmats1, Ks, camera_model,                  \
            ut_params, rs_type,                                      \
            radial_coeffs, tangential_coeffs, thin_prism_coeffs,     \
            tile_offsets, flatten_ids,                               \
            renders, alphas, last_ids, stream, tiles, median_depth,  \
            footprint, median_ids, median_deltas, vis_gids, ring_width, visible_splats); \
        break;

        switch (channels) {
            __LAUNCH_KERNEL__(1)
            __LAUNCH_KERNEL__(3)
            __LAUNCH_KERNEL__(4)
            __LAUNCH_KERNEL__(8)
        default:
            fprintf(stderr, "GSPLAT ERROR: Unsupported number of channels: %u\n", channels);
            assert(false && "Unsupported number of channels");
        }
#undef __LAUNCH_KERNEL__
    }

    //=========================================================================
    // Backward rasterization dispatcher
    //=========================================================================

    void rasterize_to_pixels_from_world_3dgs_bwd(
        const float* means,
        const float* quats,
        const float* scales,
        const float* colors,
        const float* opacities,
        const float* backgrounds,
        const float* bg_images,
        const bool* masks,
        const float* compensations,
        const float* dilations,
        uint32_t C,
        uint32_t N,
        uint32_t n_isects,
        uint32_t channels,
        uint32_t image_width,
        uint32_t image_height,
        uint32_t tile_size,
        const float* viewmats0,
        const float* viewmats1,
        const float* Ks,
        CameraModelType camera_model,
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        const int32_t* tile_offsets,
        const int32_t* flatten_ids,
        const float* render_alphas,
        const int32_t* last_ids,
        const float* v_render_colors,
        const float* v_render_alphas,
        float* v_means,
        float* v_quats,
        float* v_scales,
        float* v_colors,
        float* v_opacities,
        float* densification_weight,
        float* densification_error,
        const float* densification_error_map,
        const void* edge_weight_map,
        float* edge_score_out,
        cudaStream_t stream, TileRange tiles,
        const ScreenFootprint& footprint,
        const ColorVarianceRender& color_variance,
        float* blend_peak_out,
        const RenderGradPlanes& grad_planes,
        const bool edge_weight_fp16,
        const ExtraDepthBwd& extra_depth,
        const int32_t* vis_gids,
        const VisibleSplat* visible_splats,
        const CompactVjpGradBuf& compact_vjp) {
        gsplat_lfs::debug_validate_cuda_pointer(means, "means");
        gsplat_lfs::debug_validate_cuda_pointer(quats, "quats");
        gsplat_lfs::debug_validate_cuda_pointer(scales, "scales");
        gsplat_lfs::debug_validate_cuda_pointer(colors, "colors");
        gsplat_lfs::debug_validate_cuda_pointer(opacities, "opacities");
        gsplat_lfs::debug_validate_cuda_pointer(v_means, "v_means");
        gsplat_lfs::debug_validate_cuda_pointer(v_quats, "v_quats");
        gsplat_lfs::debug_validate_cuda_pointer(v_scales, "v_scales");
        gsplat_lfs::debug_validate_cuda_pointer(v_colors, "v_colors");
        gsplat_lfs::debug_validate_cuda_pointer(v_opacities, "v_opacities");

        if (n_isects == 0) {
            // Skip kernel launch if no intersections
            return;
        }

#define __LAUNCH_KERNEL__(CDIM)                                                     \
    case CDIM:                                                                      \
        launch_rasterize_to_pixels_from_world_3dgs_bwd_kernel<CDIM>(                \
            means, quats, scales, colors, opacities,                                \
            backgrounds, bg_images, masks, compensations, dilations,                \
            C, N, n_isects,                                                         \
            image_width, image_height, tile_size,                                   \
            viewmats0, viewmats1, Ks, camera_model,                                 \
            ut_params, rs_type,                                                     \
            radial_coeffs, tangential_coeffs, thin_prism_coeffs,                    \
            tile_offsets, flatten_ids,                                              \
            render_alphas, last_ids,                                                \
            v_render_colors, v_render_alphas,                                       \
            v_means, v_quats, v_scales, v_colors, v_opacities,                      \
            densification_weight, densification_error, densification_error_map,     \
            edge_weight_map, edge_score_out, stream, tiles, footprint,              \
            color_variance, blend_peak_out, grad_planes, edge_weight_fp16,          \
            extra_depth, vis_gids, visible_splats, compact_vjp);                      \
        break;

        switch (channels) {
            __LAUNCH_KERNEL__(1)
            __LAUNCH_KERNEL__(3)
            __LAUNCH_KERNEL__(4)
            __LAUNCH_KERNEL__(8)
        default:
            fprintf(stderr, "GSPLAT ERROR: Unsupported number of channels: %u\n", channels);
            assert(false && "Unsupported number of channels");
        }
#undef __LAUNCH_KERNEL__
    }

    //=========================================================================
    // High-level fused forward with SH evaluation
    //=========================================================================

    void rasterize_from_world_with_sh_fwd(
        const float* means,
        const float* quats,
        const float* scales,
        const float* opacities,
        const float* sh0,
        const ShRestSource& shN,
        uint32_t sh_degree,
        const float* backgrounds,
        const float* bg_images,
        const bool* masks,
        uint32_t N,
        uint32_t C,
        uint32_t K,
        uint32_t image_width,
        uint32_t image_height,
        uint32_t tile_size,
        const float* viewmats0,
        const float* viewmats1,
        const float* Ks,
        CameraModelType camera_model,
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        float scaling_modifier,
        bool calc_compensations,
        int render_mode,
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        RasterizeWithSHResult& result,
        cudaStream_t stream,
        const float* reference_viewmats,
        float* median_depth,
        const uint32_t* tile_sub_masks,
        const float* cached_unit_rays,
        int32_t* median_ids,
        const __half* sb_params,
        uint32_t sb_lobes,
        float* median_deltas,
        const IntersectArenaHooks* arena_hooks,
        const int32_t* vis_gids,
        uint32_t nnz,
        const float ring_width,
        const bool allow_speculative,
        const int64_t spec_cap_override,
        const uint32_t sb_active_count) {
        gsplat_lfs::debug_validate_cuda_pointer(means, "means");
        gsplat_lfs::debug_validate_cuda_pointer(quats, "quats");
        gsplat_lfs::debug_validate_cuda_pointer(scales, "scales");
        gsplat_lfs::debug_validate_cuda_pointer(opacities, "opacities");
        const bool is_band = (render_mode == kRenderModeBand);
        if (!is_band) {
            gsplat_lfs::debug_validate_cuda_pointer(sh0, "sh0");
        }
#ifndef GSPLAT_ENABLE_MESH
        if (is_band) {
            throw std::runtime_error("gsplat BAND render mode requires GSPLAT_ENABLE_MESH=ON");
        }
#endif

        const uint32_t tile_width = (image_width + tile_size - 1) / tile_size;
        const uint32_t tile_height = (image_height + tile_size - 1) / tile_size;

        // Determine output channels based on render mode
        // render_mode: 0=RGB, 1=D, 2=ED, 3=RGB_D, 4=RGB_ED, 5=RGB_D_N, 6=BAND (3-ch: m0, c0, c1)
        uint32_t channels = 3; // Default RGB (also BAND outputs [3, H, W])
        if (render_mode == 1 || render_mode == 2) {
            channels = 1; // Depth only
        } else if (render_mode == 3 || render_mode == 4) {
            channels = 4; // RGB + Depth
        } else if (render_mode == 5) {
            channels = 8;
        }

        // Use scales directly (scaling_modifier should be applied by caller if needed)
        const float* scaled_scales = scales;
        const float* const reference = reference_viewmats ? reference_viewmats : viewmats0;
        const float* render_backgrounds = (render_mode == 1 || render_mode == 2 || is_band) ? nullptr : backgrounds;
        const float* render_bg_images = (render_mode == 1 || render_mode == 2 || is_band) ? nullptr : bg_images;
        const bool compact = (vis_gids != nullptr && C == 1);
        const uint32_t active_n = compact ? nnz : N;
        const int32_t* const active_vis_gids = compact ? vis_gids : nullptr;

        if (!result.profile_fwd_started) {
            GutSubstageProfiler::instance().begin_fwd(N, stream);
        }

        if (compact && nnz == 0) {
            const size_t tile_offsets_bytes =
                (static_cast<size_t>(C) * tile_height * tile_width + 1u) * sizeof(int32_t);
            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(result.tile_offsets, 0, tile_offsets_bytes, stream),
                "gsplat empty-view tile_offsets zero");
            result.isect_ids = nullptr;
            result.isect_keys32 = nullptr;
            result.flatten_ids = nullptr;
            result.n_isects = 0;
            result.n_sort = 0;
            result.sub_tile_masks = false;
            result.tile_order = nullptr;
            result.batches.clear();
#ifdef GSPLAT_ENABLE_MESH
            if (is_band) {
                launch_rasterize_band_from_world_3dgs_fwd_kernel(
                    means, quats, scaled_scales, opacities,
                    masks, result.compensations, result.dilations,
                    C, N, 0u,
                    image_width, image_height, tile_size,
                    viewmats0, viewmats1, Ks, camera_model,
                    ut_params, rs_type,
                    radial_coeffs, tangential_coeffs, thin_prism_coeffs,
                    result.tile_offsets, result.flatten_ids,
                    result.render_colors, result.render_alphas, result.last_ids,
                    stream, {},
                    ScreenFootprint{.means2d = result.means2d, .conics = result.conics, .radii = result.radii,
                                    .tile_sub_masks = tile_sub_masks,
                                    .unit_rays = cached_unit_rays},
                    active_vis_gids,
                    result.visible_splats);
                return;
            }
#endif
            rasterize_to_pixels_from_world_3dgs_fwd(
                means, quats, scaled_scales, result.colors, opacities,
                render_backgrounds, render_bg_images, masks, result.compensations, result.dilations,
                C, N, 0u, channels,
                image_width, image_height, tile_size,
                viewmats0, viewmats1, Ks, camera_model,
                ut_params, rs_type,
                radial_coeffs, tangential_coeffs, thin_prism_coeffs,
                result.tile_offsets, result.flatten_ids,
                result.render_colors, result.render_alphas, result.last_ids,
                stream, {}, median_depth,
                ScreenFootprint{.means2d = result.means2d, .conics = result.conics, .radii = result.radii,
                                .tile_sub_masks = tile_sub_masks,
                                .unit_rays = cached_unit_rays},
                median_ids, median_deltas, active_vis_gids, ring_width);
            return;
        }

        // Step 1: Projection
        if (!result.skip_projection) {
            GutProfScope prof_proj(GutProfStage::ProjUT, stream);
            projection_ut_3dgs_fused(
                means, quats, scaled_scales, opacities,
                viewmats0, viewmats1, Ks,
                N, C, image_width, image_height,
                eps2d, near_plane, far_plane, radius_clip,
                calc_compensations, camera_model,
                ut_params, rs_type,
                radial_coeffs, tangential_coeffs, thin_prism_coeffs,
                result.radii, result.means2d, result.depths, result.conics,
                result.compensations, result.dilations, stream,
                active_n, active_vis_gids);
        }

        // Step 2: Compute viewing directions and evaluate SH. Nothing here needs the tile
        // pairs, so it is queued before the intersection waits on the host for their count.
        // BAND mode reads zero per-splat colors and skips SH/SB/geometry evaluation completely.
        if (!is_band) {
            GutProfScope prof_sh(GutProfStage::ShGeomFwd, stream);
            const uint32_t color_stride = splat_color_stride_for_channels(channels);
            const bool use_sb = (sb_lobes > 0 && sb_params != nullptr);
            const bool can_fuse_fwd =
                compact && sh_degree == 0u && (render_mode == 0 || render_mode >= 3) &&
                (channels == 3u || channels == 4u || channels == 8u);
            if (can_fuse_fwd) {
                eval_visible_splat_features_fwd(
                    means, quats, scales, sh0, use_sb ? sb_params : nullptr,
                    use_sb ? sb_lobes : 0u, reference,
                    result.skip_projection ? nullptr : result.radii, active_vis_gids,
                    active_n, channels, use_sb ? result.dirs : nullptr, result.colors, stream,
                    sb_active_count);
            } else {
                if (render_mode == 0 || render_mode >= 3) {
                    if (sh_degree > 0 || use_sb) {
                        compute_view_dirs(means, reference, C, active_n, result.dirs, stream, active_vis_gids);
                    }
                    spherical_harmonics_streamed_fwd(
                        sh_degree, (sh_degree > 0) ? result.dirs : nullptr,
                        sh0, shN, C, active_n, result.colors, color_stride, stream, result.radii, active_vis_gids);
                    if (use_sb) {
                        launch_spherical_beta_add_fwd_kernel(
                            result.dirs, sb_params, result.radii,
                            sb_lobes, C, active_n, color_stride, result.colors, stream, active_vis_gids,
                            sb_active_count);
                    }
                }
                if (channels == 8) {
                    geometry_features_fwd(means, quats, scales, reference, result.colors,
                                          active_n, C, channels, camera_model, stream, result.radii, active_vis_gids);
                }
            }
        }

        // A tile batch is intersected again for its backward, so pruning its keys would be lost.
        auto render = [&](const IntersectTileResult& batch, TileRange tiles) {
            GutProfScope prof_rfwd(GutProfStage::RasterFwd, stream);
            const bool use_keys32 = batch.isect_keys32 != nullptr;
            const bool prune = !is_band && batch.sub_tile_masks && tiles.end == UINT32_MAX && use_contributor_pruning();
            const bool micro_ok = tiles.end == UINT32_MAX && C == 1 &&
                                  tile_size % kCullSubTile == 0 && channels <= 8 &&
                                  use_micro_forward_enabled();
            result.isect_ids = batch.isect_ids;
            result.isect_keys32 = batch.isect_keys32;
            result.flatten_ids = batch.flatten_ids;
            result.n_sort = batch.n_sort;
            result.sub_tile_masks = batch.sub_tile_masks;
            result.tile_keys32_exact_4x8 = false;
            result.tile_order = batch.tile_order;
            const uint32_t raster_n_isects = static_cast<uint32_t>(batch.n_sort);
#ifdef GSPLAT_ENABLE_MESH
            if (is_band) {
                launch_rasterize_band_from_world_3dgs_fwd_kernel(
                    means, quats, scaled_scales, opacities,
                    masks, result.compensations, result.dilations,
                    C, N, raster_n_isects,
                    image_width, image_height, tile_size,
                    viewmats0, viewmats1, Ks, camera_model,
                    ut_params, rs_type,
                    radial_coeffs, tangential_coeffs, thin_prism_coeffs,
                    result.tile_offsets, result.flatten_ids,
                    result.render_colors, result.render_alphas, result.last_ids,
                    stream, tiles,
                    ScreenFootprint{.means2d = result.means2d, .conics = result.conics, .radii = result.radii,
                                    .tile_keys = (!use_keys32 && batch.sub_tile_masks) ? batch.isect_ids : nullptr,
                                    .tile_keys32 = (use_keys32 && batch.sub_tile_masks) ? batch.isect_keys32 : nullptr,
                                    .tile_sub_masks = tile_sub_masks,
                                    .unit_rays = cached_unit_rays,
                                    .tile_order = micro_ok ? batch.tile_order : nullptr},
                    active_vis_gids,
                    result.visible_splats);
                return;
            }
#endif
            void* splitk_scratch = nullptr;
            size_t splitk_scratch_bytes = 0;
            if (micro_ok && arena_hooks != nullptr && tile_size == 16u &&
                raster_n_isects > 4096u && use_splitk_forward_enabled()) {
                const size_t cap_bytes = splitk_scratch_budget_cap_bytes();
                if (cap_bytes > 0) {
                    const size_t n_tiles = static_cast<size_t>(tile_width) * tile_height;
                    const size_t est_chunks = std::clamp<size_t>(
                        raster_n_isects / 2048u + 16u, size_t{32}, size_t{1536});
                    const size_t per_chunk =
                        4u * 64u * (static_cast<size_t>(channels) + 3u) * sizeof(float) + 128u;
                    const size_t want_bytes = std::min(
                        cap_bytes,
                        n_tiles + est_chunks * per_chunk + size_t{64 << 10});
                    try {
                        splitk_scratch = arena_hooks->allocate(want_bytes);
                        if (splitk_scratch != nullptr) {
                            splitk_scratch_bytes = want_bytes;
                        }
                    } catch (...) {
                        splitk_scratch = nullptr;
                        splitk_scratch_bytes = 0;
                    }
                }
            }
            rasterize_to_pixels_from_world_3dgs_fwd(
                means, quats, scaled_scales, result.colors, opacities,
                render_backgrounds, render_bg_images, masks, result.compensations, result.dilations,
                C, N, raster_n_isects, channels,
                image_width, image_height, tile_size,
                viewmats0, viewmats1, Ks, camera_model,
                ut_params, rs_type,
                radial_coeffs, tangential_coeffs, thin_prism_coeffs,
                result.tile_offsets, result.flatten_ids,
                result.render_colors, result.render_alphas, result.last_ids,
                stream, tiles, median_depth,
                ScreenFootprint{.means2d = result.means2d, .conics = result.conics, .radii = result.radii,
                                .tile_keys = (!use_keys32 && batch.sub_tile_masks) ? batch.isect_ids : nullptr,
                                .tile_keys32 = (use_keys32 && batch.sub_tile_masks) ? batch.isect_keys32 : nullptr,
                                .prune_tile_keys = (!use_keys32 && prune) ? batch.isect_ids : nullptr,
                                .prune_tile_keys32 = (use_keys32 && prune) ? batch.isect_keys32 : nullptr,
                                .tile_sub_masks = tile_sub_masks,
                                .unit_rays = cached_unit_rays,
                                .tile_order = micro_ok ? batch.tile_order : nullptr,
                                .splitk_scratch = splitk_scratch,
                                .splitk_scratch_bytes = splitk_scratch_bytes,
                                .tile_keys32_exact_4x8_out = &result.tile_keys32_exact_4x8},
                median_ids, median_deltas, active_vis_gids, ring_width, result.visible_splats);
        };

        // Step 3: Tile intersection.
        auto intersect = [&](TileRange tiles, const IntersectQueuedFn& before_count_wait = {},
                             const IntersectArenaHooks* hooks = nullptr,
                             const bool use_speculative = false,
                             const int64_t cap_override = 0) {
            return intersect_tile(result.means2d, result.radii, result.depths,
                                  nullptr, nullptr, C, active_n, tile_size, tile_width, tile_height,
                                  true, result.tiles_per_gauss, stream, result.tile_offsets, tiles,
                                  result.conics, tile_sub_masks, before_count_wait, hooks,
                                  use_speculative, cap_override, near_plane, far_plane);
        };
        // When using the phase arena on a single-camera whole-image frame, speculative
        // intersect queues count + async D2H + bounded fill/sort/offsets without stalling,
        // overlapping fwd rasterization with the count readback before caller checks overflow.
        const size_t spec_rewind_mark = arena_hooks != nullptr ? arena_hooks->mark() : 0;
        IntersectTileResult speculative{};
        const auto whole = intersect(
            {},
            [&](const IntersectTileResult& queued) {
                speculative = queued;
                render(queued, {});
            },
            arena_hooks,
            allow_speculative,
            spec_cap_override);
        result.n_isects = whole.n_isects;
        result.speculative = whole.speculative;
        if (result.speculative.active) {
            result.speculative.rewind_mark = spec_rewind_mark;
        }
        result.batches.clear();
        if (whole.speculative.active || whole.n_isects == 0 || whole.n_sort > 0) {
            const bool rendered = (speculative.isect_ids != nullptr || speculative.isect_keys32 != nullptr) &&
                                  speculative.isect_ids == whole.isect_ids &&
                                  speculative.isect_keys32 == whole.isect_keys32 &&
                                  speculative.n_sort == whole.n_sort;
            if (!rendered) {
                if (whole.speculative.active) {
                    try {
                        render(whole, {});
                    } catch (...) {
                        if (whole.speculative.count_event != nullptr) {
                            (void)cudaEventSynchronize(whole.speculative.count_event);
                        }
                        throw;
                    }
                } else {
                    render(whole, {});
                }
            }
            return;
        }
        // Only the exceptional path counts additional ranges. Recursion depth
        // is at most 31; every successful leaf fits the bounded pair budget.
        IntersectArenaHooks batch_hooks{};
        const IntersectArenaHooks* batch_hooks_ptr = nullptr;
        size_t batch_mark = 0;
        if (arena_hooks != nullptr) {
            batch_hooks = *arena_hooks;
            batch_hooks.retain_outputs = false;
            batch_hooks.retain_current = {};
            batch_hooks_ptr = &batch_hooks;
            batch_mark = batch_hooks.mark();
        }
        auto visit = [&](auto&& self, TileRange tiles) -> void {
            if (batch_hooks_ptr != nullptr) {
                batch_hooks.rewind(batch_mark);
            }
            const auto batch = intersect(tiles, {}, batch_hooks_ptr);
            if (batch.n_isects > 0 && batch.n_sort == 0) {
                LFS_ASSERT(tiles.end - tiles.begin > 1);
                const uint32_t mid = tiles.begin + (tiles.end - tiles.begin) / 2;
                self(self, {tiles.begin, mid});
                self(self, {mid, tiles.end});
                return;
            }
            result.batches.push_back({tiles, batch.n_isects});
            render(batch, tiles);
        };
        const uint32_t mid = tile_width * tile_height / 2;
        visit(visit, {0, mid});
        visit(visit, {mid, tile_width * tile_height});
        // All lists have been consumed. Backward replays the saved leaves.
        result.isect_ids = nullptr;
        result.isect_keys32 = nullptr;
        result.flatten_ids = nullptr;
        result.n_sort = 0;
        result.sub_tile_masks = false;
        result.tile_keys32_exact_4x8 = false;
        result.tile_order = nullptr;
    }

    //=========================================================================
    // High-level fused backward with SH evaluation
    //=========================================================================

    void rasterize_from_world_with_sh_bwd(
        const float* means,
        const float* quats,
        const float* scales,
        const float* opacities,
        uint32_t sh_degree,
        const float* backgrounds,
        const float* bg_images,
        const bool* masks,
        uint32_t N,
        uint32_t C,
        uint32_t image_width,
        uint32_t image_height,
        uint32_t tile_size,
        const float* viewmats0,
        const float* viewmats1,
        const float* Ks,
        CameraModelType camera_model,
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        float scaling_modifier,
        bool calc_compensations,
        int render_mode,
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        const float* render_alphas,
        const int32_t* last_ids,
        const int32_t* tile_offsets,
        const int32_t* flatten_ids,
        uint32_t n_isects,
        const float* colors,
        const float* dirs,
        const int32_t* radii,
        const float* means2d,
        const float* depths,
        const float* compensations,
        const float* dilations,
        const float* v_render_colors,
        const float* v_render_alphas,
        float* v_means,
        float* v_quats,
        float* v_scales,
        float* v_opacities,
        float* v_sh0,
        float* v_shN,
        float* densification_weight,
        float* densification_error,
        const float* densification_error_map,
        const void* edge_weight_map,
        float* edge_score_out,
        cudaStream_t stream,
        const std::vector<TileBatch>& batches, int32_t* tiles_per_gauss,
        const float* reference_viewmats,
        const float* conics,
        const int64_t* tile_keys,
        const uint32_t* tile_sub_masks,
        const ColorVarianceRender& color_variance,
        float* blend_peak_out,
        float* color_grad_workspace,
        const float* cached_unit_rays,
        const RenderGradPlanes& grad_planes,
        const std::function<void(const float*, const float*, uint32_t, const int32_t*, cudaStream_t)>& on_sh_colors_ready,
        const uint32_t* tile_keys32,
        const bool edge_weight_fp16,
        const int32_t* tile_order,
        const ExtraDepthBwd& extra_depth,
        const __half* sb_params,
        uint32_t sb_lobes,
        float* v_sb_params,
        const IntersectArenaHooks* arena_hooks,
        const int32_t* vis_gids,
        uint32_t nnz,
        const float* sh0_clamp_ref,
        const VisibleSplat* visible_splats,
        const PersistentGidToVis* persistent_gid_to_vis,
        const bool fused_colors_trust_blend_peak,
        const bool tile_keys32_exact_4x8,
        const FusedScatterPostBwd* fused_post_bwd,
        bool* out_fused_applied,
        const PersistentCompactAos* persistent_aos,
        const uint32_t active_trainable_count) {
        if (out_fused_applied != nullptr) {
            *out_fused_applied = false;
        }
        if (render_mode == kRenderModeBand) {
            throw std::invalid_argument("rasterize_from_world_with_sh_bwd: BAND render mode is forward-only");
        }
        // Determine output channels
        uint32_t channels = 3;
        if (render_mode == 1 || render_mode == 2) {
            channels = 1;
        } else if (render_mode == 3 || render_mode == 4) {
            channels = 4;
        } else if (render_mode == 5) {
            channels = 8;
        }

        const float* render_backgrounds = (render_mode == 1 || render_mode == 2) ? nullptr : backgrounds;
        const float* render_bg_images = (render_mode == 1 || render_mode == 2) ? nullptr : bg_images;
        const float* const reference = reference_viewmats ? reference_viewmats : viewmats0;
        const bool compact = (vis_gids != nullptr && C == 1);
        const uint32_t active_n = compact ? nnz : N;
        const int32_t* const active_vis_gids = compact ? vis_gids : nullptr;
        const uint32_t color_n = compact ? std::max<uint32_t>(nnz, 1u) : N;

        const uint32_t color_stride = splat_color_stride_for_channels(channels);
        const bool global_shutter = (rs_type == ShutterType::GLOBAL && viewmats1 == nullptr);
        const bool perfect_pinhole = (camera_model == CameraModelType::PINHOLE &&
                                      radial_coeffs == nullptr && tangential_coeffs == nullptr &&
                                      thin_prism_coeffs == nullptr);
        const bool gs_dispatched = bwd_splat_dispatches_global_shutter(
            global_shutter, perfect_pinhole, camera_model, cached_unit_rays);
        const bool gs_contract_ok = (gs_dispatched == global_shutter);
        const VisibleSplat* const active_visible_splats = gs_contract_ok ? visible_splats : nullptr;
        const bool bwd_splat_eligible =
            (channels <= 8u) &&
            (tile_size % 8u == 0u) &&
            (camera_model != CameraModelType::ORTHO) &&
            (means2d != nullptr && conics != nullptr && radii != nullptr) &&
            !(channels == 8u && extra_depth.enabled() && !extra_depth.value_only_median_alpha) &&
            gs_contract_ok &&
            use_splat_backward_env();
        const bool has_work = (n_isects > 0u || !batches.empty());
        const bool use_compact_vjp =
            compact && nnz > 0u && active_visible_splats != nullptr && bwd_splat_eligible && has_work;

        CompactVjpGradBuf compact_vjp{};
        compact_vjp.active_trainable_count = active_trainable_count;
        struct CompactVjpGuard {
            const IntersectArenaHooks* hooks = nullptr;
            bool used_arena = false;
            size_t saved_mark = 0;
            char* ptr = nullptr;
            cudaStream_t stream = nullptr;
            void release(const char* free_label) {
                if (used_arena && hooks != nullptr) {
                    hooks->rewind(saved_mark);
                    used_arena = false;
                } else if (ptr != nullptr) {
                    char* const p = std::exchange(ptr, nullptr);
                    LFS_CUDA_CHECK_MSG(cudaFreeAsync(p, stream), "{}", free_label);
                }
            }
            ~CompactVjpGuard() {
                if (used_arena && hooks != nullptr) {
                    hooks->rewind(saved_mark);
                } else if (ptr != nullptr) {
                    (void)cudaFreeAsync(ptr, stream);
                }
            }
        };

        // Decide AoS vs non-AoS compact VJP before linear-arena allocations so that
        // splat_normal_prior (read by geometry_features_bwd AFTER compact_vjp is rewound)
        // sits below compact_vjp in the arena, preserving strict LIFO rewind order.
        const size_t aos_bytes =
            use_compact_vjp ? align256_bytes(static_cast<size_t>(nnz) * sizeof(CompactVjpLine)) : 0u;
        const size_t aos_alloc_bytes = use_compact_vjp ? (aos_bytes + 128u) : 0u;
        bool use_aos = use_compact_vjp;
        if (use_aos && !batches.empty() && arena_hooks != nullptr && arena_hooks->available_bytes) {
            const size_t headroom = 64ULL * 1024u * 1024u;
            if (arena_hooks->available_bytes() < aos_alloc_bytes + headroom) {
                use_aos = false;
            }
        }

        RenderGradPlanes local_grad_planes = grad_planes;
        CompactVjpGuard nprior_guard{};
        float* splat_normal_prior_ptr = local_grad_planes.splat_normal_prior;
        if (channels == 8u && local_grad_planes.normal_prior != nullptr &&
            !use_aos && active_n > 0u && splat_normal_prior_ptr == nullptr) {
            const size_t nprior_bytes = align256_bytes(
                checked_bytes(
                    checked_multiply(static_cast<size_t>(C), static_cast<size_t>(active_n),
                                     "gsplat backward normal prior elements"),
                    4u * sizeof(float), "gsplat backward normal prior buffer"));
            char* nprior_blob = nullptr;
            if (arena_hooks != nullptr) {
                nprior_guard.hooks = arena_hooks;
                nprior_guard.saved_mark = arena_hooks->mark();
                nprior_guard.used_arena = true;
                nprior_blob = arena_hooks->allocate(nprior_bytes);
            } else {
                LFS_CUDA_CHECK_MSG(
                    cudaMallocAsync(&nprior_blob, nprior_bytes, stream),
                    "gsplat backward splat_normal_prior alloc");
                nprior_guard.ptr = nprior_blob;
                nprior_guard.stream = stream;
            }
            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(nprior_blob, 0, nprior_bytes, stream),
                "gsplat backward splat_normal_prior zero");
            splat_normal_prior_ptr = reinterpret_cast<float*>(nprior_blob);
            local_grad_planes.splat_normal_prior = splat_normal_prior_ptr;
        }

        CompactVjpGuard compact_guard{};
        bool used_persistent_aos = false;
        if (use_compact_vjp) {
            if (use_aos) {
                const bool can_use_persistent =
                    persistent_aos != nullptr &&
                    persistent_aos->aos != nullptr &&
                    persistent_aos->dirty != nullptr &&
                    persistent_aos->capacity >= nnz;
                if (can_use_persistent) {
                    if (*persistent_aos->dirty) {
                        LFS_CUDA_CHECK_MSG(
                            cudaMemsetAsync(persistent_aos->aos, 0,
                                            static_cast<size_t>(persistent_aos->capacity) * sizeof(CompactVjpLine),
                                            stream),
                            "gsplat backward persistent compact_vjp aos init zero");
                    }
                    // Leave dirty=true until scatter (or compact-geom Adam cleanup) clears all touched lines.
                    *persistent_aos->dirty = true;
                    compact_vjp.aos = persistent_aos->aos;
                    compact_vjp.clear_after_scatter = true;
                    compact_vjp.compact_geom_out = persistent_aos->compact_geom_out;
                    compact_vjp.nnz = nnz;
                    used_persistent_aos = true;
                } else {
                    char* compact_blob = nullptr;
                    if (arena_hooks != nullptr) {
                        compact_guard.hooks = arena_hooks;
                        compact_guard.saved_mark = arena_hooks->mark();
                        compact_guard.used_arena = true;
                        compact_blob = arena_hooks->allocate(aos_alloc_bytes);
                    } else {
                        LFS_CUDA_CHECK_MSG(
                            cudaMallocAsync(&compact_blob, aos_alloc_bytes, stream),
                            "gsplat backward compact_vjp aos alloc");
                        compact_guard.ptr = compact_blob;
                        compact_guard.stream = stream;
                    }
                    const uintptr_t aligned_addr =
                        (reinterpret_cast<uintptr_t>(compact_blob) + 127u) & ~static_cast<uintptr_t>(127u);
                    auto* const aos_ptr = reinterpret_cast<CompactVjpLine*>(aligned_addr);
                    LFS_CUDA_CHECK_MSG(
                        cudaMemsetAsync(aos_ptr, 0, aos_bytes, stream),
                        "gsplat backward compact_vjp aos zero");
                    compact_vjp.aos = aos_ptr;
                    compact_vjp.nnz = nnz;
                }
            } else {
                const size_t v_mt_bytes = align256_bytes(static_cast<size_t>(nnz) * 9u * sizeof(float));
                const size_t v_gro_bytes = align256_bytes(static_cast<size_t>(nnz) * 3u * sizeof(float));
                const size_t v_opac_bytes = align256_bytes(static_cast<size_t>(nnz) * sizeof(float));
                const size_t total_compact_bytes = v_mt_bytes + v_gro_bytes + v_opac_bytes;
                char* compact_blob = nullptr;
                if (arena_hooks != nullptr) {
                    compact_guard.hooks = arena_hooks;
                    compact_guard.saved_mark = arena_hooks->mark();
                    compact_guard.used_arena = true;
                    compact_blob = arena_hooks->allocate(total_compact_bytes);
                } else {
                    LFS_CUDA_CHECK_MSG(
                        cudaMallocAsync(&compact_blob, total_compact_bytes, stream),
                        "gsplat backward compact_vjp alloc");
                    compact_guard.ptr = compact_blob;
                    compact_guard.stream = stream;
                }
                LFS_CUDA_CHECK_MSG(
                    cudaMemsetAsync(compact_blob, 0, total_compact_bytes, stream),
                    "gsplat backward compact_vjp zero");
                compact_vjp.v_mt = reinterpret_cast<float*>(compact_blob);
                compact_vjp.v_gro = reinterpret_cast<float*>(compact_blob + v_mt_bytes);
                compact_vjp.v_opac = reinterpret_cast<float*>(compact_blob + v_mt_bytes + v_gro_bytes);
                compact_vjp.nnz = nnz;
            }
        }
        const bool fused_geom_bwd = compact_vjp.aos_enabled() && (channels == 8u);
        const bool v_colors_rgb_only =
            fused_geom_bwd && static_cast<bool>(on_sh_colors_ready) &&
            v_sh0 == nullptr && v_shN == nullptr && v_sb_params == nullptr;
        const uint32_t v_color_stride = v_colors_rgb_only ? 3u : color_stride;
        const size_t color_values = checked_multiply(
            checked_multiply(static_cast<size_t>(C), static_cast<size_t>(color_n),
                             "gsplat backward color elements"),
            static_cast<size_t>(v_color_stride), "gsplat backward color elements");
        const size_t color_bytes = checked_bytes(
            color_values, sizeof(float), "gsplat backward color gradients");
        float* const v_colors = color_grad_workspace
                                    ? color_grad_workspace
                                    : static_cast<float*>(ensure_gsplat_color_grad_workspace(color_bytes, stream));

        // When AoS compact VJP is active, visible_splat_aos_vjp_scatter_kernel overwrites
        // every channel of v_colors[0..nnz), so zeroing v_colors beforehand is unnecessary.
        if (!compact_vjp.aos_enabled()) {
            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(v_colors, 0, color_bytes, stream),
                "gsplat backward color-gradient initialization");
        }

        const uint32_t* tile_keys32_ptr = tile_keys32;
        auto render_backward = [&](TileRange tiles) {
            rasterize_to_pixels_from_world_3dgs_bwd(
                means, quats, scales, colors, opacities,
                render_backgrounds, render_bg_images, masks, compensations, dilations,
                C, N, n_isects, channels,
                image_width, image_height, tile_size,
                viewmats0, viewmats1, Ks, camera_model,
                ut_params, rs_type,
                radial_coeffs, tangential_coeffs, thin_prism_coeffs,
                tile_offsets, flatten_ids,
                render_alphas, last_ids,
                v_render_colors, v_render_alphas,
                v_means, v_quats, v_scales, v_colors, v_opacities,
                densification_weight, densification_error, densification_error_map,
                edge_weight_map, edge_score_out,
                stream, tiles,
                ScreenFootprint{.means2d = means2d, .conics = conics, .radii = radii,
                                .tile_keys = tile_keys,
                                .tile_keys32 = tile_keys32_ptr,
                                .tile_sub_masks = tile_sub_masks,
                                .unit_rays = cached_unit_rays,
                                .tile_order = (batches.empty() && C == 1) ? tile_order : nullptr,
                                .tile_keys32_exact_4x8 = (batches.empty() && tile_keys32_ptr != nullptr && tile_keys32_exact_4x8)},
                color_variance, blend_peak_out, local_grad_planes, edge_weight_fp16, extra_depth, active_vis_gids,
                active_visible_splats, compact_vjp);
        };
        GutSubstageProfiler::instance().begin_bwd(stream);
        {
            GutProfScope prof_rbwd(GutProfStage::RasterBwd, stream);
            if (batches.empty()) {
                render_backward({});
            } else {
                const uint32_t tile_width = (image_width + tile_size - 1) / tile_size;
                const uint32_t tile_height = (image_height + tile_size - 1) / tile_size;
                const size_t batch_mark = arena_hooks != nullptr ? arena_hooks->mark() : 0;
                for (const auto& saved : batches) {
                    if (saved.count == 0)
                        continue;
                    if (arena_hooks != nullptr) {
                        arena_hooks->rewind(batch_mark);
                    }
                    const auto batch = intersect_tile(means2d, radii, depths, nullptr, nullptr,
                                                      C, active_n, tile_size, tile_width, tile_height, true,
                                                      tiles_per_gauss, stream, const_cast<int32_t*>(tile_offsets), saved.tiles,
                                                      conics, tile_sub_masks, {}, arena_hooks,
                                                      false, 0, near_plane, far_plane);
                    LFS_ASSERT(batch.n_isects == saved.count && batch.n_sort > 0);
                    flatten_ids = batch.flatten_ids;
                    tile_keys = (!batch.isect_keys32 && batch.sub_tile_masks) ? batch.isect_ids : nullptr;
                    tile_keys32_ptr = batch.sub_tile_masks ? batch.isect_keys32 : nullptr;
                    n_isects = static_cast<uint32_t>(batch.n_sort);
                    render_backward(saved.tiles);
                }
                if (arena_hooks != nullptr) {
                    arena_hooks->rewind(batch_mark);
                }
            }
            const bool skip_untouched_v_colors =
                v_colors_rgb_only && blend_peak_out != nullptr && fused_colors_trust_blend_peak;
            LFS_ASSERT_MSG(
                !(persistent_aos != nullptr && persistent_aos->compact_geom_out &&
                  (!compact_vjp.aos_enabled() || !used_persistent_aos)),
                "rasterize_from_world_with_sh_bwd: compact_geom_out requires persistent AoS scatter path");
            if (compact_vjp.aos_enabled()) {
                launch_visible_splat_aos_vjp_scatter_kernel(
                    active_visible_splats,
                    means, quats, scales, opacities,
                    compensations, dilations,
                    active_vis_gids,
                    viewmats0, gs_dispatched,
                    channels,
                    compact_vjp,
                    v_means, v_quats, v_scales, v_colors, v_opacities,
                    densification_weight, densification_error,
                    edge_score_out, blend_peak_out,
                    /*overwrite_v_colors=*/true,
                    stream,
                    fused_geom_bwd ? reference : nullptr,
                    v_colors_rgb_only,
                    skip_untouched_v_colors,
                    fused_post_bwd ? *fused_post_bwd : FusedScatterPostBwd{});
                if (used_persistent_aos && !compact_vjp.compact_geom_out) {
                    *persistent_aos->dirty = false;
                }
                if (out_fused_applied != nullptr) {
                    *out_fused_applied = true;
                }
            } else if (compact_vjp.enabled()) {
                launch_visible_splat_vjp_scatter_kernel(
                    active_visible_splats,
                    means, quats, scales, opacities,
                    compensations, dilations,
                    active_vis_gids,
                    viewmats0, gs_dispatched,
                    compact_vjp,
                    v_means, v_quats, v_scales, v_opacities,
                    stream);
            }
            if (compact_vjp.aos_enabled() || compact_vjp.enabled()) {
                // Rewind compact_vjp immediately so peak VRAM stays bounded.
                compact_guard.release("gsplat backward compact_vjp free");
            }
        }

        {
            GutProfScope prof_gsh(GutProfStage::GeomShBwd, stream);
            if (channels == 8 && active_n > 0 && !compact_vjp.aos_enabled()) {
                geometry_features_bwd(means, quats, scales, reference, v_colors, v_means, v_quats,
                                      active_n, C, channels, camera_model, stream, active_vis_gids,
                                      v_scales, splat_normal_prior_ptr, active_trainable_count);
            }
            // Rewind splat_normal_prior immediately after geometry_features_bwd, before any
            // subsequent arena allocation (e.g., gid_to_vis in on_sh_colors_ready).
            nprior_guard.release("gsplat backward splat_normal_prior free");

            // Backward through SH, straight into the optimizer's gradients
            if (render_mode == 0 || render_mode >= 3) {
                if (active_n > 0) {
                    spherical_harmonics_streamed_bwd(
                        sh_degree, dirs, v_colors, C, active_n, v_color_stride,
                        v_sh0, v_shN, stream, active_vis_gids,
                        (sh_degree == 0u && sb_lobes > 0u) ? sh0_clamp_ref : nullptr,
                        active_trainable_count);
                    if (sb_lobes > 0 && sb_params != nullptr && v_sb_params != nullptr && dirs != nullptr) {
                        launch_spherical_beta_bwd_kernel(
                            dirs, sb_params, v_colors,
                            sb_lobes, C, active_n, v_color_stride, v_sb_params, v_means, stream, active_vis_gids,
                            active_trainable_count);
                    }
                }
                if (on_sh_colors_ready) {
                    if (compact && N > 0) {
                        const bool use_persistent =
                            persistent_gid_to_vis != nullptr &&
                            persistent_gid_to_vis->buffer != nullptr &&
                            persistent_gid_to_vis->size == N &&
                            persistent_gid_to_vis->dirty != nullptr &&
                            persistent_gid_to_vis->clear_fn != nullptr;
                        if (use_persistent) {
                            int32_t* const gid_to_vis = persistent_gid_to_vis->buffer;
                            if (nnz > 0 && active_vis_gids != nullptr) {
                                // Leave dirty=true if scattering, callback, or sparse restore throws.
                                *persistent_gid_to_vis->dirty = true;
                                launch_scatter_gid_to_vis(
                                    active_vis_gids, nnz, N, gid_to_vis, stream, /*skip_fill=*/true);
                                on_sh_colors_ready(v_colors, dirs, v_color_stride, gid_to_vis, stream);
                                if (!persistent_gid_to_vis->keep_alive_after_callback) {
                                    persistent_gid_to_vis->clear_fn(active_vis_gids, nnz, gid_to_vis, stream);
                                    *persistent_gid_to_vis->dirty = false;
                                }
                            } else {
                                on_sh_colors_ready(v_colors, dirs, v_color_stride, gid_to_vis, stream);
                            }
                        } else {
                            const size_t map_bytes = static_cast<size_t>(N) * sizeof(int32_t);
                            int32_t* gid_to_vis = nullptr;
                            bool used_arena = false;
                            size_t saved_mark = 0;
                            if (arena_hooks != nullptr) {
                                saved_mark = arena_hooks->mark();
                                gid_to_vis = reinterpret_cast<int32_t*>(arena_hooks->allocate(map_bytes));
                                used_arena = true;
                            } else {
                                LFS_CUDA_CHECK_MSG(
                                    cudaMallocAsync(&gid_to_vis, map_bytes, stream),
                                    "gsplat backward gid_to_vis alloc");
                            }
                            struct GidToVisGuard {
                                const IntersectArenaHooks* hooks = nullptr;
                                bool used_arena = false;
                                size_t saved_mark = 0;
                                int32_t* ptr = nullptr;
                                cudaStream_t stream = nullptr;
                                ~GidToVisGuard() {
                                    if (used_arena && hooks != nullptr) {
                                        hooks->rewind(saved_mark);
                                    } else if (ptr != nullptr) {
                                        (void)cudaFreeAsync(ptr, stream);
                                    }
                                }
                            } guard{arena_hooks, used_arena, saved_mark, gid_to_vis, stream};
                            launch_scatter_gid_to_vis(active_vis_gids, nnz, N, gid_to_vis, stream);
                            on_sh_colors_ready(v_colors, dirs, v_color_stride, gid_to_vis, stream);
                        }
                    } else {
                        on_sh_colors_ready(v_colors, dirs, v_color_stride, nullptr, stream);
                    }
                }
            }
        }
        GutSubstageProfiler::instance().end_bwd();

        // Log-scale shift (u_eff = u + log(scaling_modifier)) is applied in gsplat_rasterize_forward
        // and retained in ctx.scales, so dL/du == dL/du_eff with no post-scaling needed here.
        (void)scaling_modifier;
    }

} // namespace gsplat_lfs
