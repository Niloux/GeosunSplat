/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cooperative_groups.h>
#include <cstdlib>
#include <cuda_runtime.h>

#include "Cameras.cuh"
#include "Common.h"
#include "FromWorldRay.cuh"
#include "Rasterization.h"
#include "Utils.cuh"

namespace gsplat_lfs {

    namespace cg = cooperative_groups;

    ////////////////////////////////////////////////////////////////
    // Forward Kernel
    ////////////////////////////////////////////////////////////////

    // kMipFilter is a template parameter so the unfiltered kernel compiles exactly as before.
    template <uint32_t CDIM, typename scalar_t, bool kPerfectPinhole, bool kMipFilter, bool kRingMode = false>
    __global__ void rasterize_to_pixels_from_world_3dgs_fwd_kernel(
        const uint32_t C,
        const uint32_t N,
        const uint32_t n_isects,
        const bool packed,
        const vec3* __restrict__ means,           // [N, 3]
        const vec4* __restrict__ quats,           // [N, 4]
        const vec3* __restrict__ scales,          // [N, 3]
        const scalar_t* __restrict__ colors,      // [C, N, color_stride] or [nnz, color_stride]
        const scalar_t* __restrict__ opacities,   // [C, N] or [nnz]
        const scalar_t* __restrict__ backgrounds, // [C, CDIM] - solid color (mutually exclusive with bg_images)
        const scalar_t* __restrict__ bg_images,   // [C, CDIM, H, W] - per-pixel background (mutually exclusive with backgrounds)
        const bool* __restrict__ masks,           // [C, tile_height, tile_width]
        const scalar_t* __restrict__ compensations,
        const scalar_t* __restrict__ dilations,
        const uint32_t image_width,
        const uint32_t image_height,
        const uint32_t tile_size,
        const uint32_t tile_width,
        const uint32_t tile_height,
        // camera model
        const scalar_t* __restrict__ viewmats0, // [C, 4, 4]
        const scalar_t* __restrict__ viewmats1, // [C, 4, 4] optional for rolling shutter
        const scalar_t* __restrict__ Ks,        // [C, 3, 3]
        const CameraModelType camera_model_type,
        // uncented transform
        const UnscentedTransformParameters ut_params,
        const ShutterType rs_type,
        const scalar_t* __restrict__ radial_coeffs,     // [C, 6] or [C, 4] optional
        const scalar_t* __restrict__ tangential_coeffs, // [C, 2] optional
        const scalar_t* __restrict__ thin_prism_coeffs, // [C, 2] optional
        // intersections
        const int32_t* __restrict__ tile_offsets, // [C, tile_height, tile_width]
        const int32_t* __restrict__ flatten_ids,  // [n_isects]
        scalar_t* __restrict__ render_colors,     // [C, CDIM, image_height, image_width]
        scalar_t* __restrict__ render_alphas,     // [C, image_height, image_width, 1]
        int32_t* __restrict__ last_ids,           // [C, image_height, image_width]
        const TileRange tiles,
        float* __restrict__ median_depth,
        int32_t* __restrict__ median_ids,
        float* __restrict__ median_deltas,
        const int32_t* __restrict__ vis_gids,
        const float ring_width = 0.0f) {
        // each thread draws one pixel, but also timeshares caching gaussians in a
        // shared tile

        auto block = cg::this_thread_block();
        int32_t cid = block.group_index().x;
        int32_t tile_id =
            block.group_index().y * tile_width + block.group_index().z;
        if (tiles.end != UINT32_MAX &&
            (static_cast<uint32_t>(tile_id) < tiles.begin || static_cast<uint32_t>(tile_id) >= tiles.end)) {
            return;
        }
        uint32_t i = block.group_index().y * tile_size + block.thread_index().y;
        uint32_t j = block.group_index().z * tile_size + block.thread_index().x;

        tile_offsets += cid * tile_height * tile_width;
        render_colors += cid * image_height * image_width * CDIM;
        render_alphas += cid * image_height * image_width;
        last_ids += cid * image_height * image_width;
        float* const median_out =
            median_depth != nullptr ? median_depth + cid * image_height * image_width : nullptr;
        int32_t* const median_ids_out =
            median_ids != nullptr ? median_ids + cid * image_height * image_width : nullptr;
        float* const median_deltas_out =
            median_deltas != nullptr ? median_deltas + cid * image_height * image_width : nullptr;
        if (backgrounds != nullptr) {
            backgrounds += cid * CDIM;
        }
        if (bg_images != nullptr) {
            bg_images += cid * 3u * image_height * image_width;
        }
        if (masks != nullptr) {
            masks += cid * tile_height * tile_width;
        }

        float px = (float)j + 0.5f;
        float py = (float)i + 0.5f;
        int32_t pix_id = i * image_width + j;

        const WorldRay ray = from_world_pixel_ray<kPerfectPinhole>(
            camera_model_type, rs_type, image_width, image_height, px, py,
            viewmats0, viewmats1, Ks, cid,
            radial_coeffs, tangential_coeffs, thin_prism_coeffs);
        const vec3 ray_d = ray.ray_dir;
        const vec3 ray_o = ray.ray_org;
        const float depth_scale =
            (camera_model_type == CameraModelType::PINHOLE) ? ray.cam_ray_z : 1.0f;
        constexpr bool kHasRayDepth = (CDIM == 1 || CDIM == 4 || CDIM == 8);
        constexpr uint32_t kDepthChannel = (CDIM == 1) ? 0u : 3u;
        constexpr bool kHasDepthSq = (CDIM == 8);
        constexpr uint32_t kDepthSqChannel = 7u;

        // return if out of bounds
        // keep not rasterizing threads around for reading data
        bool inside = (i < image_height && j < image_width);
        bool done = (!inside) || (!ray.valid_flag);

        // when the mask is provided, render the background color and return
        // if this tile is labeled as False (whole block returns together to avoid barrier deadlock)
        if (masks != nullptr && !masks[tile_id]) {
            if (inside) {
#pragma unroll
                for (uint32_t k = 0; k < CDIM; ++k) {
                    float bg_val = 0.0f;
                    if (bg_images != nullptr && k < 3u) {
                        // bg_images is [CDIM, H, W] for this camera
                        bg_val = bg_images[k * image_height * image_width + pix_id];
                    } else if (backgrounds != nullptr && k < 3u) {
                        bg_val = backgrounds[k];
                    }
                    render_colors[chw_pix(k, pix_id, image_height, image_width)] = bg_val;
                }
                render_alphas[pix_id] = 0.0f;
                last_ids[pix_id] = -1;
                if (median_out != nullptr)
                    median_out[pix_id] = 0.0f;
                if (median_ids_out != nullptr)
                    median_ids_out[pix_id] = -1;
                if (median_deltas_out != nullptr)
                    median_deltas_out[pix_id] = 0.0f;
            }
            return;
        }

        // have all threads in tile process the same gaussians in batches
        // first collect gaussians between range.x and range.y in batches
        // which gaussians to look through in this tile
        int32_t range_start = tile_offsets[tile_id];
        int32_t range_end = tile_offsets[tile_id + 1];
        const uint32_t block_size = block.size();
        const uint32_t stage_n =
            (CDIM == 3 && block_size == 256u) ? 128u : block_size;
        uint32_t num_batches =
            (range_end - range_start + stage_n - 1) / stage_n;

        constexpr uint32_t kSplatColors = (CDIM == 1) ? 0u : ((CDIM == 4) ? 3u : ((CDIM == 8) ? 6u : CDIM));
        constexpr uint32_t kSmemColors = kSplatColors > 0u ? kSplatColors : 1u;
        constexpr uint32_t kColorStride = splat_color_stride_for_channels(CDIM);
        extern __shared__ int s[];
        vec4* xyz_opacity_batch = reinterpret_cast<vec4*>(s); // [stage_n]
        mat3* iscl_rot_batch =
            reinterpret_cast<mat3*>(&xyz_opacity_batch[stage_n]); // [stage_n]
        float* rgbs_batch =
            reinterpret_cast<float*>(&iscl_rot_batch[stage_n]); // [stage_n * kSmemColors]

        // current visibility left to render
        // transmittance is gonna be used in the backward pass which requires a high
        // numerical precision so we use double for it. However double make bwd 1.5x
        // slower so we stick with float for now.
        float T = 1.0f;
        // index of most recent gaussian to write to this thread's pixel
        uint32_t cur_idx = 0;
        float median = 0.0f;
        int32_t median_id = -1;
        float median_delta = 0.0f;
        float prev_depth = 0.0f;
        bool has_prev_splat = false;

        // collect and process batches of gaussians
        // each thread loads one gaussian at a time before rasterizing its
        // designated pixel
        uint32_t tr = block.thread_rank();

        float pix_out[CDIM] = {0.f};
        for (uint32_t b = 0; b < num_batches; ++b) {
            // resync all threads before beginning next batch
            // end early if entire tile is done
            if (__syncthreads_count(done) >= block_size) {
                break;
            }

            // each thread fetch 1 gaussian from front to back
            // index of gaussian to load
            uint32_t batch_start = range_start + stage_n * b;
            uint32_t idx = batch_start + tr;
            if (tr < stage_n && idx < range_end) {
                const int32_t vid = flatten_ids[idx]; // flatten index in [C * N] or [nnz]
                const int32_t g = (vis_gids != nullptr) ? vis_gids[vid] : vid;
                const float3 xyz_f = load_float3(reinterpret_cast<const float*>(&means[g]));
                float opac = activated_opacity(opacities[g]);
                if constexpr (kMipFilter)
                    opac *= compensations[vid];
                xyz_opacity_batch[tr] = {xyz_f.x, xyz_f.y, xyz_f.z, opac};

                const vec4 quat = quats[g];
                vec3 scale = activated_scale(scales[g]);
                mat3 R = quat_to_rotmat(quat);
                iscl_rot_batch[tr] = inverse_scale_matrix(scale) * glm::transpose(R);
                if constexpr (kMipFilter)
                    iscl_rot_batch[tr] = inverse_scale_matrix(dilated_scale(scale, dilations[vid])) * glm::transpose(R);
                if constexpr (CDIM == 3 || CDIM == 4) {
                    const float3 c = load_float3(colors + static_cast<size_t>(vid) * 3u);
                    rgbs_batch[tr * 3u + 0] = c.x;
                    rgbs_batch[tr * 3u + 1] = c.y;
                    rgbs_batch[tr * 3u + 2] = c.z;
                } else if constexpr (kSplatColors > 0u) {
                    const float* const c_src = colors + static_cast<size_t>(vid) * kColorStride;
#pragma unroll
                    for (uint32_t s = 0; s < kSplatColors; ++s) {
                        rgbs_batch[tr * kSmemColors + s] = c_src[s];
                    }
                }
            }

            // wait for other threads to collect the gaussians in batch
            block.sync();

            // process gaussians in the current batch for this pixel
            uint32_t batch_size = min(stage_n, range_end - batch_start);
            for (uint32_t t = 0; (t < batch_size) && !done; ++t) {
                const float4 xyz_opac = load_float4(reinterpret_cast<const float*>(&xyz_opacity_batch[t]));
                const float opac = xyz_opac.w;
                const vec3 xyz = {xyz_opac.x, xyz_opac.y, xyz_opac.z};
                const mat3 iscl_rot = iscl_rot_batch[t];

                const vec3 gro = iscl_rot * (ray_o - xyz);
                vec3 grd_n;
                vec3 gcrod;
                float power;
                float depth = 0.0f;
                if constexpr (kHasRayDepth) {
                    float inv_grd_len = 0.0f;
                    float t_hit = 0.0f;
                    ray_gaussian_eval(gro, iscl_rot * ray_d, depth_scale,
                                      grd_n, gcrod, inv_grd_len, t_hit, depth, power);
                } else {
                    grd_n = safe_normalize(iscl_rot * ray_d);
                    gcrod = glm::cross(grd_n, gro);
                    const float grayDist = glm::dot(gcrod, gcrod);
                    power = -0.5f * grayDist;
                }

                const float raw_alpha = opac * __expf(power);
                if (!(raw_alpha >= 1.f / 255.f) || !isfinite(raw_alpha)) {
                    continue;
                }
                float alpha = fminf(0.999f, raw_alpha);
                if constexpr (kRingMode) {
                    constexpr float kAlphaThreshold = 1.0f / 255.0f;
                    const float ring_outer = kAlphaThreshold * (1.0f + fmaxf(ring_width, 0.0f) * 20.0f);
                    if (alpha < ring_outer) {
                        alpha = 0.8f;
                    }
                } else {
                    (void)ring_width;
                }

                const float next_T = T * (1.0f - alpha);
                if (next_T <= 1e-4f) { // this pixel is done: exclusive
                    done = true;
                    break;
                }

                const float splat_depth = kHasRayDepth ? depth : 0.0f;
                if ((median_out != nullptr || median_ids_out != nullptr) && T >= 0.5f && next_T < 0.5f) {
                    if (kHasRayDepth && has_prev_splat) {
                        const float denom = fmaxf(-__logf(1.0f - alpha), 1e-6f);
                        const float w = fminf(fmaxf((__logf(T) + 0.69314718056f) / denom, 0.0f), 1.0f);
                        median_delta = splat_depth - prev_depth;
                        median = prev_depth + w * median_delta;
                    } else {
                        median = splat_depth;
                        median_delta = 0.0f;
                    }
                    median_id = static_cast<int32_t>(batch_start + t);
                }

                const float vis = alpha * T;
                if constexpr (CDIM == 3) {
                    const float3 c = load_float3(&rgbs_batch[t * 3u]);
                    pix_out[0] += c.x * vis;
                    pix_out[1] += c.y * vis;
                    pix_out[2] += c.z * vis;
                } else if constexpr (CDIM == 4) {
                    const float3 c = load_float3(&rgbs_batch[t * 3u]);
                    pix_out[0] += c.x * vis;
                    pix_out[1] += c.y * vis;
                    pix_out[2] += c.z * vis;
                    pix_out[3] += depth * vis;
                } else if constexpr (CDIM == 1) {
                    pix_out[0] += depth * vis;
                } else {
#pragma unroll
                    for (uint32_t k = 0; k < CDIM; ++k) {
                        const uint32_t slot_k = (CDIM == 8 && k >= 4u) ? (k - 1u) : k;
                        const float c_val = (kHasRayDepth && k == kDepthChannel)
                                                ? depth
                                                : ((kHasDepthSq && k == kDepthSqChannel)
                                                       ? depth * depth
                                                       : rgbs_batch[t * kSmemColors + slot_k]);
                        pix_out[k] += c_val * vis;
                    }
                }
                cur_idx = batch_start + t;
                prev_depth = splat_depth;
                has_prev_splat = true;

                T = next_T;
            }
        }

        if (inside) {
            // Here T is the transmittance AFTER the last gaussian in this pixel.
            // We (should) store double precision as T would be used in backward
            // pass and it can be very small and causing large diff in gradients
            // with float32. However, double precision makes the backward pass 1.5x
            // slower so we stick with float for now.
            render_alphas[pix_id] = 1.0f - T;
#pragma unroll
            for (uint32_t k = 0; k < CDIM; ++k) {
                float bg_val = 0.0f;
                if (bg_images != nullptr && k < 3u) {
                    // bg_images is [CDIM, H, W] for this camera
                    bg_val = bg_images[k * image_height * image_width + pix_id];
                } else if (backgrounds != nullptr && k < 3u) {
                    bg_val = backgrounds[k];
                }
                render_colors[chw_pix(k, pix_id, image_height, image_width)] = pix_out[k] + T * bg_val;
            }
            // index in bin of last gaussian in this pixel
            last_ids[pix_id] = static_cast<int32_t>(cur_idx);
            if (median_out != nullptr)
                median_out[pix_id] = median;
            if (median_ids_out != nullptr)
                median_ids_out[pix_id] = median_id;
            if (median_deltas_out != nullptr)
                median_deltas_out[pix_id] = median_delta;
        }
    }

    // Micro-tile forward. A block of 64 threads takes an 8x8 sub-tile of a tile and
    // walks the tile's list front to back. Each round tests 64 entries against the
    // sub-tile and compacts the survivors into shared memory, loading them on the
    // way, so pixels only evaluate splats whose ellipse can reach them. The test reads
    // the pair's sub-tile mask from its key when the intersector wrote one, else it
    // runs the per-splat backward's cull directly; both give the same answer, and
    // last_ids still index the tile's list, so the backward replays the same splats.
    inline constexpr uint32_t kMicroSub = kCullSubTile;
    inline constexpr uint32_t kMicroThreads = kMicroSub * kMicroSub;
    inline constexpr uint32_t kMicroStage = kMicroThreads + kMicroThreads / 2;

    inline bool use_micro_forward() {
        static const bool enabled = [] {
            const char* value = std::getenv("GSPLAT_GUT_MICRO_FWD");
            return value == nullptr || value[0] != '0';
        }();
        return enabled;
    }

    template <uint32_t CDIM>
    constexpr uint32_t fwd_splat_color_count() {
        if constexpr (CDIM == 1)
            return 0u;
        if constexpr (CDIM == 4)
            return 3u;
        if constexpr (CDIM == 8)
            return 6u;
        return CDIM;
    }

    template <uint32_t CDIM>
    __device__ __forceinline__ constexpr uint32_t fwd_channel_to_slot(const uint32_t k) {
        if constexpr (CDIM == 8)
            return k < 3u ? k : k - 1u;
        return k;
    }

    template <uint32_t CDIM, bool kPerfectPinhole, bool kCachedRays, bool kGlobalShutter>
    __device__ __forceinline__ void resolve_micro_pixel_ray(
        const uint32_t cid,
        const uint32_t tr,
        const uint32_t sub_x,
        const uint32_t sub_y,
        const uint32_t i,
        const uint32_t j,
        const int32_t pix_id,
        const bool inside,
        const uint32_t image_width,
        const uint32_t image_height,
        const float* __restrict__ viewmats0,
        const float* __restrict__ viewmats1,
        const float* __restrict__ Ks,
        const CameraModelType camera_model_type,
        const ShutterType rs_type,
        const float* __restrict__ radial_coeffs,
        const float* __restrict__ tangential_coeffs,
        const float* __restrict__ thin_prism_coeffs,
        const float* __restrict__ unit_rays,
        vec3& ray_o,
        vec3& ray_d,
        float& depth_scale,
        bool& valid_ray) {
        depth_scale = 1.0f;
        valid_ray = false;
        if constexpr (kCachedRays) {
            __shared__ float3 s_ray_o[kMicroSub];
            __shared__ float s_R_inv[kMicroSub][9];
            const bool row_shutter = (rs_type != ShutterType::ROLLING_LEFT_TO_RIGHT &&
                                      rs_type != ShutterType::ROLLING_RIGHT_TO_LEFT);
            if constexpr (kGlobalShutter) {
                if (tr == 0) {
                    const RollingShutterParameters rs_params(viewmats0 + cid * 16, nullptr);
                    const ShutterPose pose = interpolate_shutter_pose(0.f, rs_params);
                    const mat3 R_inv = glm::mat3_cast(glm::inverse(pose.q));
                    const vec3 org = pose.c;
                    s_ray_o[0] = make_float3(org.x, org.y, org.z);
#pragma unroll
                    for (int c = 0; c < 3; ++c) {
#pragma unroll
                        for (int r = 0; r < 3; ++r)
                            s_R_inv[0][c * 3 + r] = R_inv[c][r];
                    }
                }
            } else if (tr < kMicroSub) {
                const uint32_t coord = row_shutter ? (sub_y * kMicroSub + tr) : (sub_x * kMicroSub + tr);
                const uint32_t extent = row_shutter ? image_height : image_width;
                float t_shutter = 0.f;
                if (viewmats1 != nullptr && rs_type != ShutterType::GLOBAL && extent > 1u) {
                    const float clamped = static_cast<float>(min(coord, extent - 1u));
                    const float denom = static_cast<float>(extent - 1u);
                    t_shutter = (rs_type == ShutterType::ROLLING_BOTTOM_TO_TOP ||
                                 rs_type == ShutterType::ROLLING_RIGHT_TO_LEFT)
                                    ? (denom - clamped) / denom
                                    : clamped / denom;
                }
                const RollingShutterParameters rs_params(
                    viewmats0 + cid * 16,
                    viewmats1 == nullptr ? nullptr : viewmats1 + cid * 16);
                const ShutterPose pose = interpolate_shutter_pose(t_shutter, rs_params);
                const mat3 R_inv = glm::mat3_cast(glm::inverse(pose.q));
                const vec3 org = pose.c;
                s_ray_o[tr] = make_float3(org.x, org.y, org.z);
#pragma unroll
                for (int c = 0; c < 3; ++c) {
#pragma unroll
                    for (int r = 0; r < 3; ++r)
                        s_R_inv[tr][c * 3 + r] = R_inv[c][r];
                }
            }
            __syncthreads();
            const uint32_t u = kGlobalShutter ? 0u : (row_shutter ? (tr / kMicroSub) : (tr % kMicroSub));
            const float3 org3 = s_ray_o[u];
            ray_o = {org3.x, org3.y, org3.z};
            if (inside) {
                const float* const ur =
                    unit_rays + (static_cast<size_t>(cid) * image_height * image_width + pix_id) * 3u;
                const float cx = ur[0];
                const float cy = ur[1];
                const float cz = ur[2];
                valid_ray = isfinite(cx) && isfinite(cy) && isfinite(cz);
                if (valid_ray) {
                    const float* const Rm = s_R_inv[u];
                    ray_d = {
                        Rm[0] * cx + Rm[3] * cy + Rm[6] * cz,
                        Rm[1] * cx + Rm[4] * cy + Rm[7] * cz,
                        Rm[2] * cx + Rm[5] * cy + Rm[8] * cz};
                }
            }
        } else {
            const WorldRay ray = from_world_pixel_ray<kPerfectPinhole>(
                camera_model_type, rs_type, image_width, image_height,
                static_cast<float>(j) + 0.5f, static_cast<float>(i) + 0.5f,
                viewmats0, viewmats1, Ks, cid,
                radial_coeffs, tangential_coeffs, thin_prism_coeffs);
            ray_d = ray.ray_dir;
            ray_o = ray.ray_org;
            depth_scale = (camera_model_type == CameraModelType::PINHOLE) ? ray.cam_ray_z : 1.0f;
            valid_ray = ray.valid_flag;
        }
    }

    template <uint32_t CDIM, uint32_t kSplatColors, uint32_t kSmemColors, bool kMipFilter, bool kGlobalShutter,
              bool kHasVisibleSplats = false>
    __device__ __forceinline__ uint32_t stage_micro_splat_batch(
        int32_t& cursor,
        const int32_t range_end,
        const uint32_t tr,
        const uint32_t lane,
        const uint32_t warp,
        const uint32_t sub_bit,
        const float sub_x0,
        const float sub_y0,
        const vec3 ray_o,
        const vec3* __restrict__ means,
        const vec4* __restrict__ quats,
        const vec3* __restrict__ scales,
        const float* __restrict__ colors,
        const float* __restrict__ opacities,
        const float* __restrict__ compensations,
        const float* __restrict__ dilations,
        const int32_t* __restrict__ flatten_ids,
        const int32_t* __restrict__ vis_gids,
        const VisibleSplat* __restrict__ visible_splats,
        const ScreenFootprint& footprint,
        vec4* s_xyz_opacity,
        mat3* s_iscl_rot,
        float* s_max_gd,
        float* s_rgbs,
        int32_t* s_bin,
        uint8_t* s_hit,
        uint32_t* s_warp_count) {
        uint32_t count = 0;
        while (count + kMicroThreads <= kMicroStage && cursor < range_end) {
            const int32_t gi = cursor + static_cast<int32_t>(tr);
            int32_t g = 0;
            bool keep = false;
            if (gi < range_end) {
                if (footprint.tile_keys32 != nullptr) {
                    keep = (footprint.tile_keys32[gi] >> sub_bit) & 1u;
                    if (keep)
                        g = flatten_ids[gi];
                } else if (footprint.tile_keys != nullptr) {
                    keep = (static_cast<uint64_t>(footprint.tile_keys[gi]) >> sub_bit) & 1u;
                    if (keep)
                        g = flatten_ids[gi];
                } else {
                    g = flatten_ids[gi];
                    keep = footprint_overlaps_square(footprint.means2d, footprint.conics,
                                                     footprint.radii, g, sub_x0, sub_y0, kMicroSub);
                }
            }
            const uint32_t ballot = __ballot_sync(0xffffffffu, keep);
            if (lane == 0)
                s_warp_count[warp] = __popc(ballot);
            __syncthreads();
            if (keep) {
                const int32_t vid = g;
                const uint32_t slot = count + (warp != 0 ? s_warp_count[0] : 0u) +
                                      __popc(ballot & ((1u << lane) - 1u));
                s_bin[slot] = gi;
                if (s_hit != nullptr)
                    s_hit[slot] = 0;
                if (visible_splats != nullptr) {
                    const float4* const vs_ptr = reinterpret_cast<const float4*>(visible_splats + vid);
                    const float4 f0 = __ldg(vs_ptr + 0);
                    const float4 f1 = __ldg(vs_ptr + 1);
                    const float4 f2 = __ldg(vs_ptr + 2);
                    const float4 f3 = __ldg(vs_ptr + 3);
                    s_xyz_opacity[slot] = {f0.x, f0.y, f0.z, f0.w};
                    s_iscl_rot[slot] = mat3(
                        f1.x, f1.y, f1.z,
                        f2.x, f2.y, f2.z,
                        f3.x, f3.y, f3.z);
                    s_max_gd[slot] = f2.w;
                } else {
                    const int32_t g_global = (vis_gids != nullptr) ? vis_gids[vid] : vid;
                    const float3 xyz_f = load_float3(reinterpret_cast<const float*>(&means[g_global]));
                    float opacity = activated_opacity(opacities[g_global]);
                    vec3 scale = activated_scale(scales[g_global]);
                    if constexpr (kMipFilter) {
                        opacity *= compensations[vid];
                        scale = dilated_scale(scale, dilations[vid]);
                    }
                    const mat3 iscl_rot = inverse_scale_matrix(scale) * glm::transpose(quat_to_rotmat(quats[g_global]));
                    s_iscl_rot[slot] = iscl_rot;
                    s_max_gd[slot] = (opacity >= (1.f / 255.f)) ? (2.0f * __logf(255.0f * opacity) + 1e-3f) : -1.f;
                    if constexpr (kGlobalShutter) {
                        const vec3 gro = iscl_rot * (ray_o - vec3{xyz_f.x, xyz_f.y, xyz_f.z});
                        s_xyz_opacity[slot] = {gro.x, gro.y, gro.z, opacity};
                    } else {
                        s_xyz_opacity[slot] = {xyz_f.x, xyz_f.y, xyz_f.z, opacity};
                    }
                }
                constexpr uint32_t kColorStride = splat_color_stride_for_channels(CDIM);
                const float* const c_ptr = colors + static_cast<size_t>(vid) * kColorStride;
#pragma unroll
                for (uint32_t s = 0; s < kSplatColors; ++s) {
                    s_rgbs[slot * kSmemColors + s] = __ldg(c_ptr + s);
                }
            }
            count += s_warp_count[0] + s_warp_count[1];
            cursor += static_cast<int32_t>(kMicroThreads);
            __syncthreads();
        }
        return count;
    }

    template <uint32_t CDIM>
    __device__ __forceinline__ void write_sub_culled_pixel(
        const uint32_t image_width,
        const uint32_t image_height,
        const int32_t pix_id,
        const float* __restrict__ backgrounds,
        const float* __restrict__ bg_images,
        float* __restrict__ render_colors,
        float* __restrict__ render_alphas,
        int32_t* __restrict__ last_ids,
        float* __restrict__ median_out,
        int32_t* __restrict__ median_ids_out,
        float* __restrict__ median_deltas_out) {
#pragma unroll
        for (uint32_t k = 0; k < CDIM; ++k) {
            float bg_val = 0.0f;
            if (bg_images != nullptr && k < 3u) {
                bg_val = bg_images[k * image_height * image_width + pix_id];
            } else if (backgrounds != nullptr && k < 3u) {
                bg_val = backgrounds[k];
            }
            render_colors[chw_pix(k, pix_id, image_height, image_width)] = bg_val;
        }
        render_alphas[pix_id] = 0.0f;
        last_ids[pix_id] = 0;
        if (median_out != nullptr)
            median_out[pix_id] = 0.0f;
        if (median_ids_out != nullptr)
            median_ids_out[pix_id] = -1;
        if (median_deltas_out != nullptr)
            median_deltas_out[pix_id] = 0.0f;
    }

    template <uint32_t CDIM, bool kPerfectPinhole, bool kMipFilter, bool kCachedRays = false,
              bool kGlobalShutter = false, bool kHasVisibleSplats = false>
    __global__ void __launch_bounds__(kMicroThreads, 12) rasterize_to_pixels_from_world_3dgs_fwd_micro_kernel(
        const uint32_t C,
        const vec3* __restrict__ means,
        const vec4* __restrict__ quats,
        const vec3* __restrict__ scales,
        const float* __restrict__ colors,
        const float* __restrict__ opacities,
        const float* __restrict__ backgrounds,
        const float* __restrict__ bg_images,
        const bool* __restrict__ masks,
        const float* __restrict__ compensations,
        const float* __restrict__ dilations,
        const uint32_t image_width,
        const uint32_t image_height,
        const uint32_t tile_size,
        const uint32_t tile_width,
        const uint32_t tile_height,
        const float* __restrict__ viewmats0,
        const float* __restrict__ viewmats1,
        const float* __restrict__ Ks,
        const CameraModelType camera_model_type,
        const ShutterType rs_type,
        const float* __restrict__ radial_coeffs,
        const float* __restrict__ tangential_coeffs,
        const float* __restrict__ thin_prism_coeffs,
        const int32_t* __restrict__ tile_offsets,
        const int32_t* __restrict__ flatten_ids,
        float* __restrict__ render_colors,
        float* __restrict__ render_alphas,
        int32_t* __restrict__ last_ids,
        const TileRange tiles,
        float* __restrict__ median_depth,
        const ScreenFootprint footprint,
        int32_t* __restrict__ median_ids,
        float* __restrict__ median_deltas,
        const int32_t* __restrict__ vis_gids,
        const VisibleSplat* __restrict__ visible_splats = nullptr,
        const uint8_t* __restrict__ tile_is_split = nullptr) {
        const uint32_t subs = tile_size / kMicroSub;
        uint32_t cid = 0, tile_id = 0, sub_bit = 0, sub_y = 0, sub_x = 0;
        if (footprint.tile_order != nullptr && C == 1u && tiles.end == UINT32_MAX) {
            cid = blockIdx.y;
            const uint32_t tile_rank = blockIdx.x / (subs * subs);
            sub_bit = blockIdx.x % (subs * subs);
            tile_id = static_cast<uint32_t>(footprint.tile_order[tile_rank]);
            sub_y = (tile_id / tile_width) * subs + (sub_bit / subs);
            sub_x = (tile_id % tile_width) * subs + (sub_bit % subs);
        } else {
            cid = blockIdx.x;
            sub_y = blockIdx.y;
            sub_x = blockIdx.z;
            tile_id = (sub_y / subs) * tile_width + sub_x / subs;
            sub_bit = (sub_y % subs) * subs + sub_x % subs;
        }
        if (tile_is_split != nullptr && tile_is_split[tile_id] != 0u) {
            return;
        }
        if (tiles.end != UINT32_MAX && (tile_id < tiles.begin || tile_id >= tiles.end)) {
            return;
        }
        const uint32_t tr = threadIdx.x;
        const uint32_t lane = tr & 31u;
        const uint32_t warp = tr >> 5;
        const uint32_t i = sub_y * kMicroSub + tr / kMicroSub;
        const uint32_t j = sub_x * kMicroSub + tr % kMicroSub;

        tile_offsets += cid * tile_height * tile_width;
        render_colors += cid * image_height * image_width * CDIM;
        render_alphas += cid * image_height * image_width;
        last_ids += cid * image_height * image_width;
        float* const median_out =
            median_depth != nullptr ? median_depth + cid * image_height * image_width : nullptr;
        int32_t* const median_ids_out =
            median_ids != nullptr ? median_ids + cid * image_height * image_width : nullptr;
        float* const median_deltas_out =
            median_deltas != nullptr ? median_deltas + cid * image_height * image_width : nullptr;
        if (backgrounds != nullptr) {
            backgrounds += cid * CDIM;
        }
        if (bg_images != nullptr) {
            bg_images += cid * 3u * image_height * image_width;
        }
        if (masks != nullptr) {
            masks += cid * tile_height * tile_width;
        }

        const int32_t pix_id = i * image_width + j;
        const bool inside = i < image_height && j < image_width;
        const bool sub_culled =
            (masks != nullptr && !masks[tile_id]) ||
            (footprint.tile_sub_masks != nullptr && !((footprint.tile_sub_masks[tile_id] >> sub_bit) & 1u));
        if (sub_culled) {
            if (!inside)
                return;
            write_sub_culled_pixel<CDIM>(
                image_width, image_height, pix_id, backgrounds, bg_images,
                render_colors, render_alphas, last_ids, median_out, median_ids_out, median_deltas_out);
            return;
        }

        vec3 ray_d{0.f};
        vec3 ray_o{0.f};
        float depth_scale = 1.0f;
        bool valid_ray = false;
        resolve_micro_pixel_ray<CDIM, kPerfectPinhole, kCachedRays, kGlobalShutter>(
            cid, tr, sub_x, sub_y, i, j, pix_id, inside, image_width, image_height,
            viewmats0, viewmats1, Ks, camera_model_type, rs_type,
            radial_coeffs, tangential_coeffs, thin_prism_coeffs, footprint.unit_rays,
            ray_o, ray_d, depth_scale, valid_ray);
        constexpr bool kHasRayDepth = (CDIM == 1 || CDIM == 4 || CDIM == 8);
        constexpr uint32_t kDepthChannel = (CDIM == 1) ? 0u : 3u;
        constexpr bool kHasDepthSq = (CDIM == 8);
        constexpr uint32_t kDepthSqChannel = 7u;
        constexpr uint32_t kSplatColors = fwd_splat_color_count<CDIM>();
        constexpr uint32_t kSmemColors = kSplatColors > 0u ? kSplatColors : 1u;

        bool done = !inside || !valid_ray;

        // When VisibleSplat AoS is active, stage float4x4 (LDS.128) + s_rgbs with kFwdVsStage=80
        // (~7.8 KB SMEM -> 12 blocks/SM = 24 warps/SM, STACK:0, 3x fewer SMEM loads).
        constexpr uint32_t kFwdVsStage = 80u;
        __shared__ alignas(16) float4 s_vs_f0[kHasVisibleSplats ? kFwdVsStage : 1];
        __shared__ alignas(16) float4 s_vs_f1[kHasVisibleSplats ? kFwdVsStage : 1];
        __shared__ alignas(16) float4 s_vs_f2[kHasVisibleSplats ? kFwdVsStage : 1];
        __shared__ alignas(16) float4 s_vs_f3[kHasVisibleSplats ? kFwdVsStage : 1];

        __shared__ alignas(16) vec4 s_xyz_opacity[kHasVisibleSplats ? 1 : kMicroStage];
        __shared__ mat3 s_iscl_rot[kHasVisibleSplats ? 1 : kMicroStage];
        __shared__ float s_max_gd[kHasVisibleSplats ? 1 : kMicroStage];
        __shared__ float s_rgbs[(kHasVisibleSplats ? kFwdVsStage : kMicroStage) * kSmemColors];
        __shared__ int32_t s_bin[kHasVisibleSplats ? kFwdVsStage : kMicroStage]; // the survivor's position in the tile's list
        __shared__ uint8_t s_hit[kHasVisibleSplats ? 1 : kMicroStage];
        __shared__ uint8_t s_hit_w[kHasVisibleSplats ? 2 : 1][kHasVisibleSplats ? kFwdVsStage : 1];
        __shared__ uint32_t s_warp_count[kMicroThreads / 32];
        auto* const prune = reinterpret_cast<unsigned long long*>(footprint.prune_tile_keys);
        uint32_t* const prune32 = footprint.prune_tile_keys32;

        const int32_t range_end = tile_offsets[tile_id + 1];
        int32_t cursor = tile_offsets[tile_id];
        const float sub_x0 = static_cast<float>(sub_x * kMicroSub);
        const float sub_y0 = static_cast<float>(sub_y * kMicroSub);

        float T = 1.0f;
        uint32_t cur_idx = 0;
        float median = 0.0f;
        int32_t median_id = -1;
        float median_delta = 0.0f;
        float prev_depth = 0.0f;
        bool has_prev_splat = false;
        float pix_out[CDIM] = {0.f};

        // The trip counts below depend only on shared values, so the loops are
        // block-uniform and every barrier is reached by all threads.
        while (cursor < range_end) {
            // Also keeps the previous batch alive until every pixel has used it.
            if (__syncthreads_count(done) >= kMicroThreads)
                break;

            uint32_t count = 0;
            if constexpr (kHasVisibleSplats) {
                while (count + kMicroThreads <= kFwdVsStage && cursor < range_end) {
                    const int32_t gi = cursor + static_cast<int32_t>(tr);
                    int32_t g = 0;
                    bool keep = false;
                    if (gi < range_end) {
                        if (footprint.tile_keys32 != nullptr) {
                            keep = (footprint.tile_keys32[gi] >> sub_bit) & 1u;
                            if (keep)
                                g = flatten_ids[gi];
                        } else if (footprint.tile_keys != nullptr) {
                            keep = (static_cast<uint64_t>(footprint.tile_keys[gi]) >> sub_bit) & 1u;
                            if (keep)
                                g = flatten_ids[gi];
                        } else {
                            g = flatten_ids[gi];
                            keep = footprint_overlaps_square(footprint.means2d, footprint.conics,
                                                             footprint.radii, g, sub_x0, sub_y0, kMicroSub);
                        }
                    }
                    const uint32_t ballot = __ballot_sync(0xffffffffu, keep);
                    if (lane == 0)
                        s_warp_count[warp] = __popc(ballot);
                    __syncthreads();
                    if (keep) {
                        const uint32_t slot = count + (warp != 0 ? s_warp_count[0] : 0u) +
                                              __popc(ballot & ((1u << lane) - 1u));
                        s_bin[slot] = gi;
                        s_hit_w[0][slot] = 0;
                        s_hit_w[1][slot] = 0;
                        const float4* const vs_ptr = reinterpret_cast<const float4*>(visible_splats + g);
                        s_vs_f0[slot] = __ldg(vs_ptr + 0);
                        s_vs_f1[slot] = __ldg(vs_ptr + 1);
                        s_vs_f2[slot] = __ldg(vs_ptr + 2);
                        s_vs_f3[slot] = __ldg(vs_ptr + 3);
                        constexpr uint32_t kColorStride = splat_color_stride_for_channels(CDIM);
                        const float* const c_ptr = colors + static_cast<size_t>(g) * kColorStride;
#pragma unroll
                        for (uint32_t s = 0; s < kSplatColors; ++s) {
                            s_rgbs[slot * kSmemColors + s] = __ldg(c_ptr + s);
                        }
                    }
                    count += s_warp_count[0] + s_warp_count[1];
                    cursor += static_cast<int32_t>(kMicroThreads);
                    __syncthreads();
                }
            } else {
                count = stage_micro_splat_batch<CDIM, kSplatColors, kSmemColors, kMipFilter, kGlobalShutter, false>(
                    cursor, range_end, tr, lane, warp, sub_bit, sub_x0, sub_y0, ray_o,
                    means, quats, scales, colors, opacities, compensations, dilations,
                    flatten_ids, vis_gids, visible_splats, footprint, s_xyz_opacity, s_iscl_rot, s_max_gd, s_rgbs,
                    s_bin, s_hit, s_warp_count);
            }

            for (uint32_t t = 0; t < count && !done; ++t) {
                float4 xyz_opac;
                mat3 iscl_rot;
                float max_gd;
                if constexpr (kHasVisibleSplats) {
                    xyz_opac = s_vs_f0[t];
                    const float4 f1 = s_vs_f1[t];
                    const float4 f2 = s_vs_f2[t];
                    const float4 f3 = s_vs_f3[t];
                    iscl_rot = mat3(
                        f1.x, f1.y, f1.z,
                        f2.x, f2.y, f2.z,
                        f3.x, f3.y, f3.z);
                    max_gd = f2.w;
                } else {
                    xyz_opac = load_float4(reinterpret_cast<const float*>(&s_xyz_opacity[t]));
                    iscl_rot = s_iscl_rot[t];
                    max_gd = s_max_gd[t];
                }

                const vec3 gro = kGlobalShutter
                                     ? vec3{xyz_opac.x, xyz_opac.y, xyz_opac.z}
                                     : iscl_rot * (ray_o - vec3{xyz_opac.x, xyz_opac.y, xyz_opac.z});
                vec3 grd_n;
                vec3 gcrod;
                float inv_grd_len = 0.0f;
                float grayDist = 0.0f;
                ray_gaussian_power(gro, iscl_rot * ray_d, grd_n, gcrod, inv_grd_len, grayDist);
                if (!(grayDist <= max_gd)) {
                    continue;
                }

                const float raw_alpha = xyz_opac.w * __expf(-0.5f * grayDist);
                if (!(raw_alpha >= 1.f / 255.f) || !isfinite(raw_alpha)) {
                    continue;
                }
                const float alpha = fminf(0.999f, raw_alpha);
                const float next_T = T * (1.0f - alpha);
                if (next_T <= 1e-4f) { // this pixel is done: exclusive
                    done = true;
                    break;
                }
                float depth = 0.0f;
                if constexpr (kHasRayDepth) {
                    const float t_hit = inv_grd_len > 0.0f ? (-glm::dot(grd_n, gro) * inv_grd_len) : 0.0f;
                    depth = t_hit > 0.0f ? t_hit * depth_scale : 0.0f;
                }
                const float splat_depth = kHasRayDepth ? depth : 0.0f;
                if ((median_out != nullptr || median_ids_out != nullptr) && T >= 0.5f && next_T < 0.5f) {
                    if (kHasRayDepth && has_prev_splat) {
                        const float denom = fmaxf(-__logf(1.0f - alpha), 1e-6f);
                        const float w = fminf(fmaxf((__logf(T) + 0.69314718056f) / denom, 0.0f), 1.0f);
                        median_delta = splat_depth - prev_depth;
                        median = prev_depth + w * median_delta;
                    } else {
                        median = splat_depth;
                        median_delta = 0.0f;
                    }
                    median_id = s_bin[t];
                }
                const float vis = alpha * T;
#pragma unroll
                for (uint32_t k = 0; k < CDIM; ++k) {
                    float c_val;
                    if constexpr (kHasRayDepth) {
                        if (k == kDepthChannel)
                            c_val = depth;
                        else if constexpr (kHasDepthSq) {
                            if (k == kDepthSqChannel)
                                c_val = depth * depth;
                            else
                                c_val = s_rgbs[t * kSmemColors + fwd_channel_to_slot<CDIM>(k)];
                        } else {
                            c_val = s_rgbs[t * kSmemColors + fwd_channel_to_slot<CDIM>(k)];
                        }
                    } else {
                        c_val = s_rgbs[t * kSmemColors + k];
                    }
                    pix_out[k] += c_val * vis;
                }
                cur_idx = static_cast<uint32_t>(s_bin[t]);
                if constexpr (kHasVisibleSplats) {
                    s_hit_w[warp][t] = 1;
                } else {
                    s_hit[t] = 1;
                }
                prev_depth = splat_depth;
                has_prev_splat = true;
                T = next_T;
            }

            // A survivor that blended no pixel of the sub-tile adds nothing to its
            // gradient either, so it loses the sub-tile's bit and the backward skips it.
            // Clearing it cannot change any render: no pixel here blends that pair.
            // When C == 1 and tile_size == 16 with <= 2^20 tiles, bits 24..31 are unused
            // and store an exact 2-bit 4x8 warp-hit hint (1=warp0 only, 2=warp1 only, 0=both).
            if (prune32 != nullptr || prune != nullptr) {
                __syncthreads();
                const bool record_warp_bits =
                    kHasVisibleSplats && prune32 != nullptr && C == 1u && tile_size == 16u &&
                    (tile_height * tile_width) <= (1u << 20);
                for (uint32_t t = tr; t < count; t += kMicroThreads) {
                    if constexpr (kHasVisibleSplats) {
                        const uint32_t wmask = (s_hit_w[0][t] ? 1u : 0u) | (s_hit_w[1][t] ? 2u : 0u);
                        if (wmask == 0u) {
                            if (prune32 != nullptr) {
                                const uint32_t clr = record_warp_bits
                                                         ? ((1u << sub_bit) | (3u << (24u + 2u * sub_bit)))
                                                         : (1u << sub_bit);
                                atomicAnd(&prune32[s_bin[t]], ~clr);
                            } else {
                                atomicAnd(&prune[s_bin[t]], ~(1ull << sub_bit));
                            }
                        } else if (record_warp_bits && wmask != 3u) {
                            const uint32_t shift = 24u + 2u * sub_bit;
                            const uint32_t cur = (prune32[s_bin[t]] >> shift) & 3u;
                            if (cur == 0u) {
                                atomicOr(&prune32[s_bin[t]], wmask << shift);
                            } else {
                                const uint32_t clr = cur & ~wmask;
                                if (clr != 0u) {
                                    atomicAnd(&prune32[s_bin[t]], ~(clr << shift));
                                }
                            }
                        }
                    } else if (!s_hit[t]) {
                        if (prune32 != nullptr) {
                            atomicAnd(&prune32[s_bin[t]], ~(1u << sub_bit));
                        } else {
                            atomicAnd(&prune[s_bin[t]], ~(1ull << sub_bit));
                        }
                    }
                }
            }
        }

        if (inside) {
            render_alphas[pix_id] = 1.0f - T;
#pragma unroll
            for (uint32_t k = 0; k < CDIM; ++k) {
                float bg_val = 0.0f;
                if (bg_images != nullptr && k < 3u) {
                    bg_val = bg_images[k * image_height * image_width + pix_id];
                } else if (backgrounds != nullptr && k < 3u) {
                    bg_val = backgrounds[k];
                }
                render_colors[chw_pix(k, pix_id, image_height, image_width)] = pix_out[k] + T * bg_val;
            }
            last_ids[pix_id] = static_cast<int32_t>(cur_idx);
            if (median_out != nullptr)
                median_out[pix_id] = median;
            if (median_ids_out != nullptr)
                median_ids_out[pix_id] = median_id;
            if (median_deltas_out != nullptr)
                median_deltas_out[pix_id] = median_delta;
        }
    }

    inline constexpr uint32_t kFwdVsThreads = 64u;
    inline constexpr uint32_t kFwdVsStage64 = 64u;

    // Wave 18B: 2-Warp 8x8 VisibleSplat-Specialized Forward Micro-Kernel (64 threads/block).
    // Combines 64-pixel staging reuse with Wave 18A/B inner-loop optimizations:
    //  - Linear rolling-shutter gro = gro0 + rs_u * dgro eliminates per-pixel 3x3 Mt*(o-mu).
    //  - float4/float2 color staging for CDIM=8 (2 LDG.128 instead of 6 scalar LDGs).
    //  - Per-warp independent early exit (__all_sync(done)) inside each 64-splat batch.
    //  - Warp-register hit bitmasks -> exact 8-bit 4x8 pruning into prune_tile_keys32[24..31]
    //    with ZERO s_hit_w SMEM writes and ZERO atomicAnd on misses (only 1 atomicOr per hit).
    template <uint32_t CDIM, bool kPerfectPinhole, bool kCachedRays, bool kGlobalShutter, bool kPruneExact4x8>
    __global__ void __launch_bounds__(kFwdVsThreads, 12)
    rasterize_to_pixels_from_world_3dgs_fwd_micro_vs_kernel(
        const float* __restrict__ colors,
        const float* __restrict__ backgrounds,
        const float* __restrict__ bg_images,
        const bool* __restrict__ masks,
        const uint32_t image_width,
        const uint32_t image_height,
        const uint32_t tile_size,
        const uint32_t tile_width,
        const float* __restrict__ viewmats0,
        const float* __restrict__ viewmats1,
        const float* __restrict__ Ks,
        const CameraModelType camera_model_type,
        const ShutterType rs_type,
        const float* __restrict__ radial_coeffs,
        const float* __restrict__ tangential_coeffs,
        const float* __restrict__ thin_prism_coeffs,
        const int32_t* __restrict__ tile_offsets,
        const int32_t* __restrict__ flatten_ids,
        float* __restrict__ render_colors,
        float* __restrict__ render_alphas,
        int32_t* __restrict__ last_ids,
        float* __restrict__ median_depth,
        const ScreenFootprint footprint,
        int32_t* __restrict__ median_ids,
        float* __restrict__ median_deltas,
        const VisibleSplat* __restrict__ visible_splats) {
        const uint32_t tr = threadIdx.x;  // 0..63
        const uint32_t lane = tr & 31u;   // 0..31
        const uint32_t warp = tr >> 5;    // 0 or 1 (top 4x8 / bottom 4x8)
        const uint32_t subs = tile_size / kMicroSub;
        const uint32_t subs_sq = subs * subs;
        const uint32_t tile_rank = blockIdx.x / subs_sq;
        const uint32_t sub_bit = blockIdx.x % subs_sq;
        const uint32_t tile_id =
            (footprint.tile_order != nullptr)
                ? static_cast<uint32_t>(footprint.tile_order[tile_rank])
                : tile_rank;

        const uint32_t sub_y = (tile_id / tile_width) * subs + (sub_bit / subs);
        const uint32_t sub_x = (tile_id % tile_width) * subs + (sub_bit % subs);
        const uint32_t ly = tr >> 3;      // 0..7
        const uint32_t lx = tr & 7u;      // 0..7
        const uint32_t i = sub_y * kMicroSub + ly;
        const uint32_t j = sub_x * kMicroSub + lx;
        const int32_t pix_id = static_cast<int32_t>(i * image_width + j);
        const bool inside = (i < image_height && j < image_width);

        const int32_t range_start = tile_offsets[tile_id];
        const int32_t range_end = tile_offsets[tile_id + 1];
        const bool sub_culled =
            (range_start >= range_end) ||
            (masks != nullptr && !masks[tile_id]) ||
            (footprint.tile_sub_masks != nullptr && !((footprint.tile_sub_masks[tile_id] >> sub_bit) & 1u));
        if (sub_culled) {
            if (inside) {
                write_sub_culled_pixel<CDIM>(
                    image_width, image_height, pix_id, backgrounds, bg_images,
                    render_colors, render_alphas, last_ids, median_depth, median_ids, median_deltas);
            }
            return;
        }

        constexpr bool kHasRayDepth = (CDIM == 1 || CDIM == 4 || CDIM == 8);
        constexpr uint32_t kSplatColors = fwd_splat_color_count<CDIM>();
        constexpr uint32_t kSmemColors = kSplatColors > 0u ? kSplatColors : 1u;
        constexpr bool kHasCol0 = (CDIM == 3 || CDIM == 4 || CDIM == 8);
        constexpr bool kHasCol1 = (CDIM == 8);
        constexpr bool kHasGenericRgbs = (kSplatColors > 0u && !kHasCol0);

        __shared__ float3 s_ray_o[(kCachedRays && !kGlobalShutter) ? kMicroSub : 1];
        __shared__ uint32_t s_warp_count[2];
        __shared__ uint32_t s_hit_lo[kPruneExact4x8 ? 2 : 1];
        __shared__ uint32_t s_hit_hi[kPruneExact4x8 ? 2 : 1];
        __shared__ int32_t s_surv[128];

        struct alignas(16) FwdVsStageBuf {
            float4 gro0_opac[kFwdVsStage64];
            float4 mt0_pad[kFwdVsStage64];
            float4 mt1_mgd[kFwdVsStage64];
            float4 mt2_pad[kFwdVsStage64];
            float4 col0[kHasCol0 ? kFwdVsStage64 : 1];
            float2 col1[kHasCol1 ? kFwdVsStage64 : 1];
            float rgbs[kHasGenericRgbs ? (kFwdVsStage64 * kSmemColors) : 1];
            float4 dgro_bin[(kCachedRays && !kGlobalShutter) ? kFwdVsStage64 : 1]; // xyz = dgro, w = int_as_float(bin)
            int32_t bin[(kCachedRays && !kGlobalShutter) ? 1 : kFwdVsStage64];
        };
        union alignas(16) FwdVsInitOrStage {
            float R_inv[kCachedRays ? (kGlobalShutter ? 1 : kMicroSub) : 1][kCachedRays ? 9 : 1];
            FwdVsStageBuf st;
        };
        __shared__ alignas(16) FwdVsInitOrStage s_u;

        vec3 ray_d{0.f};
        vec3 ray_o{0.f};
        float depth_scale = 1.0f;
        bool valid_ray = false;
        float3 o0_r = make_float3(0.f, 0.f, 0.f);
        float3 dr_r = make_float3(0.f, 0.f, 0.f);
        bool linear_rs = false;
        uint32_t rs_u = 0u;

        if constexpr (kCachedRays) {
            const bool row_shutter = (rs_type != ShutterType::ROLLING_LEFT_TO_RIGHT &&
                                      rs_type != ShutterType::ROLLING_RIGHT_TO_LEFT);
            if constexpr (kGlobalShutter) {
                if (tr == 0u) {
                    const RollingShutterParameters rs_params(viewmats0, nullptr);
                    const ShutterPose pose = interpolate_shutter_pose(0.f, rs_params);
                    const mat3 R_inv = glm::mat3_cast(glm::inverse(pose.q));
#pragma unroll
                    for (int c = 0; c < 3; ++c) {
#pragma unroll
                        for (int r = 0; r < 3; ++r) {
                            s_u.R_inv[0][c * 3 + r] = R_inv[c][r];
                        }
                    }
                }
                __syncthreads();
            } else {
                if (tr < kMicroSub) {
                    const uint32_t coord = row_shutter ? (sub_y * kMicroSub + tr) : (sub_x * kMicroSub + tr);
                    const uint32_t extent = row_shutter ? image_height : image_width;
                    float t_shutter = 0.f;
                    if (viewmats1 != nullptr && rs_type != ShutterType::GLOBAL && extent > 1u) {
                        const float clamped = static_cast<float>(min(coord, extent - 1u));
                        const float denom = static_cast<float>(extent - 1u);
                        t_shutter = (rs_type == ShutterType::ROLLING_BOTTOM_TO_TOP ||
                                     rs_type == ShutterType::ROLLING_RIGHT_TO_LEFT)
                                        ? (denom - clamped) / denom
                                        : clamped / denom;
                    }
                    const RollingShutterParameters rs_params(viewmats0, viewmats1);
                    const ShutterPose pose = interpolate_shutter_pose(t_shutter, rs_params);
                    const mat3 R_inv = glm::mat3_cast(glm::inverse(pose.q));
                    const vec3 org = pose.c;
                    s_ray_o[tr] = make_float3(org.x, org.y, org.z);
#pragma unroll
                    for (int c = 0; c < 3; ++c) {
#pragma unroll
                        for (int r = 0; r < 3; ++r) {
                            s_u.R_inv[tr][c * 3 + r] = R_inv[c][r];
                        }
                    }
                }
                __syncthreads();
                const float3 o0 = s_ray_o[0];
                const float3 o_last = s_ray_o[kMicroSub - 1u];
                constexpr float kInvSpan = 1.0f / static_cast<float>(kMicroSub - 1u);
                const float dx = (o_last.x - o0.x) * kInvSpan;
                const float dy = (o_last.y - o0.y) * kInvSpan;
                const float dz = (o_last.z - o0.z) * kInvSpan;
                const float kThresh2 = linear_rs_threshold_sq(o0.x, o0.y, o0.z, false);
                bool lin_ok = isfinite(o0.x) && isfinite(o0.y) && isfinite(o0.z) &&
                              isfinite(dx) && isfinite(dy) && isfinite(dz);
                if (lin_ok) {
#pragma unroll
                    for (uint32_t k = 1u; k + 1u < kMicroSub; ++k) {
                        const float kf = static_cast<float>(k);
                        const float3 ok = s_ray_o[k];
                        const float ex = ok.x - (o0.x + kf * dx);
                        const float ey = ok.y - (o0.y + kf * dy);
                        const float ez = ok.z - (o0.z + kf * dz);
                        if (!(ex * ex + ey * ey + ez * ez <= kThresh2)) {
                            lin_ok = false;
                            break;
                        }
                    }
                }
                o0_r = o0;
                dr_r = make_float3(dx, dy, dz);
                linear_rs = lin_ok;
                rs_u = row_shutter ? ly : lx;
                const float3 org3 = s_ray_o[rs_u];
                ray_o = {org3.x, org3.y, org3.z};
            }
            if (inside) {
                const float* const ur = footprint.unit_rays + static_cast<size_t>(pix_id) * 3u;
                const float cx = ur[0];
                const float cy = ur[1];
                const float cz = ur[2];
                valid_ray = isfinite(cx) && isfinite(cy) && isfinite(cz);
                if (valid_ray) {
                    const float* const Rm = s_u.R_inv[rs_u];
                    ray_d = {
                        Rm[0] * cx + Rm[3] * cy + Rm[6] * cz,
                        Rm[1] * cx + Rm[4] * cy + Rm[7] * cz,
                        Rm[2] * cx + Rm[5] * cy + Rm[8] * cz};
                }
            }
            __syncthreads();
        } else {
            const WorldRay ray = from_world_pixel_ray<kPerfectPinhole>(
                camera_model_type, rs_type, image_width, image_height,
                static_cast<float>(j) + 0.5f, static_cast<float>(i) + 0.5f,
                viewmats0, viewmats1, Ks, 0u,
                radial_coeffs, tangential_coeffs, thin_prism_coeffs);
            ray_d = ray.ray_dir;
            ray_o = ray.ray_org;
            depth_scale = (camera_model_type == CameraModelType::PINHOLE) ? ray.cam_ray_z : 1.0f;
            valid_ray = ray.valid_flag;
        }

        const float rs_u_f = static_cast<float>(rs_u);
        bool done = !inside || !valid_ray;
        const float sub_x0 = static_cast<float>(sub_x * kMicroSub);
        const float sub_y0 = static_cast<float>(sub_y * kMicroSub);
        [[maybe_unused]] uint32_t* const prune32 = footprint.prune_tile_keys32;
        [[maybe_unused]] const uint32_t exact_shift = 24u + 2u * sub_bit;
        [[maybe_unused]] const bool colors_aligned8 = ((reinterpret_cast<uintptr_t>(colors) & 7u) == 0u);

        float T = 1.0f;
        uint32_t cur_idx = 0u;
        float median = 0.0f;
        int32_t median_id = -1;
        float median_delta = 0.0f;
        float prev_depth = 0.0f;
        bool has_prev_splat = false;
        float pix_out[CDIM] = {0.f};

        auto run_fwd_loop = [&]<bool kLinRs>() {
            int32_t cursor = range_start;
            uint32_t surv_len = 0u;

            if (__syncthreads_count(done) >= kFwdVsThreads) {
                return;
            }
            while (surv_len > 0u || cursor < range_end) {
                while (surv_len < kFwdVsStage64 && cursor < range_end) {
                    const int32_t gi = cursor + static_cast<int32_t>(tr);
                    bool keep = false;
                    if (gi < range_end) {
                        if (footprint.tile_keys32 != nullptr) {
                            keep = (((footprint.tile_keys32[gi] >> sub_bit) & 1u) != 0u);
                        } else if (footprint.tile_keys != nullptr) {
                            keep = (((static_cast<uint64_t>(footprint.tile_keys[gi]) >> sub_bit) & 1u) != 0u);
                        } else {
                            keep = footprint_overlaps_square(footprint.means2d, footprint.conics,
                                                             footprint.radii, flatten_ids[gi], sub_x0, sub_y0, kMicroSub);
                        }
                    }
                    const uint32_t ballot = __ballot_sync(0xffffffffu, keep);
                    if (lane == 0u) {
                        s_warp_count[warp] = static_cast<uint32_t>(__popc(ballot));
                    }
                    __syncthreads();
                    if (keep) {
                        const uint32_t slot = surv_len + (warp != 0u ? s_warp_count[0] : 0u) +
                                              static_cast<uint32_t>(__popc(ballot & ((1u << lane) - 1u)));
                        s_surv[slot] = gi;
                    }
                    surv_len += s_warp_count[0] + s_warp_count[1];
                    cursor += static_cast<int32_t>(kFwdVsThreads);
                    __syncthreads();
                }
                if (surv_len == 0u) {
                    break;
                }

                const uint32_t count = min(kFwdVsStage64, surv_len);
                const uint32_t rem = surv_len - count;
                const int32_t carry = (tr < rem) ? s_surv[count + tr] : 0;
                if (tr < count) {
                    const int32_t gi = s_surv[tr];
                    const int32_t g = flatten_ids[gi];
                    const float4* const vs_ptr = reinterpret_cast<const float4*>(visible_splats + g);
                    const float4 f0 = __ldg(vs_ptr + 0);
                    const float4 f1 = __ldg(vs_ptr + 1);
                    const float4 f2 = __ldg(vs_ptr + 2);
                    const float4 f3 = __ldg(vs_ptr + 3);
                    s_u.st.mt0_pad[tr] = f1;
                    s_u.st.mt1_mgd[tr] = f2;
                    s_u.st.mt2_pad[tr] = f3;
                    if constexpr (kCachedRays && !kGlobalShutter && kLinRs) {
                        const vec3 om{o0_r.x - f0.x, o0_r.y - f0.y, o0_r.z - f0.z};
                        const mat3 Mt(f1.x, f1.y, f1.z, f2.x, f2.y, f2.z, f3.x, f3.y, f3.z);
                        const vec3 gro0 = Mt * om;
                        const vec3 dgro = Mt * vec3{dr_r.x, dr_r.y, dr_r.z};
                        s_u.st.gro0_opac[tr] = make_float4(gro0.x, gro0.y, gro0.z, f0.w);
                        s_u.st.dgro_bin[tr] = make_float4(dgro.x, dgro.y, dgro.z, __int_as_float(gi));
                    } else {
                        s_u.st.gro0_opac[tr] = f0;
                        if constexpr (kCachedRays && !kGlobalShutter) {
                            s_u.st.dgro_bin[tr] = make_float4(0.f, 0.f, 0.f, __int_as_float(gi));
                        } else {
                            s_u.st.bin[tr] = gi;
                        }
                    }
                    if constexpr (CDIM == 8) {
                        const float* const c_ptr = colors + static_cast<size_t>(g) * 6u;
                        if (colors_aligned8) {
                            const float2* const c2 = reinterpret_cast<const float2*>(c_ptr);
                            const float2 c01 = __ldg(c2 + 0);
                            const float2 c23 = __ldg(c2 + 1);
                            const float2 c45 = __ldg(c2 + 2);
                            s_u.st.col0[tr] = make_float4(c01.x, c01.y, c23.x, c23.y);
                            s_u.st.col1[tr] = c45;
                        } else {
                            s_u.st.col0[tr] = make_float4(__ldg(c_ptr + 0), __ldg(c_ptr + 1), __ldg(c_ptr + 2), __ldg(c_ptr + 3));
                            s_u.st.col1[tr] = make_float2(__ldg(c_ptr + 4), __ldg(c_ptr + 5));
                        }
                    } else if constexpr (CDIM == 3 || CDIM == 4) {
                        const float* const c_ptr = colors + static_cast<size_t>(g) * 3u;
                        s_u.st.col0[tr] = make_float4(__ldg(c_ptr + 0), __ldg(c_ptr + 1), __ldg(c_ptr + 2), 0.f);
                    } else if constexpr (kHasGenericRgbs) {
                        const float* const c_ptr = colors + static_cast<size_t>(g) * splat_color_stride_for_channels(CDIM);
#pragma unroll
                        for (uint32_t s = 0; s < kSplatColors; ++s) {
                            s_u.st.rgbs[tr * kSmemColors + s] = __ldg(c_ptr + s);
                        }
                    }
                }
                __syncthreads();
                if (tr < rem) {
                    s_surv[tr] = carry;
                }
                surv_len = rem;

                [[maybe_unused]] uint32_t hit_lo = 0u;
                [[maybe_unused]] uint32_t hit_hi = 0u;
                for (uint32_t t = 0u; t < count; ++t) {
                    if (__all_sync(0xffffffffu, done)) {
                        break;
                    }
                    bool hit_t = false;
                    if (!done) {
                        const float4 g0_op = s_u.st.gro0_opac[t];
                        const float4 mt0 = s_u.st.mt0_pad[t];
                        const float4 mt1 = s_u.st.mt1_mgd[t];
                        const float4 mt2 = s_u.st.mt2_pad[t];
                        const mat3 iscl_rot(
                            mt0.x, mt0.y, mt0.z,
                            mt1.x, mt1.y, mt1.z,
                            mt2.x, mt2.y, mt2.z);

                        vec3 gro;
                        int32_t bin_lin = 0;
                        if constexpr (kGlobalShutter) {
                            gro = vec3{g0_op.x, g0_op.y, g0_op.z};
                        } else if constexpr (kCachedRays && kLinRs) {
                            const float4 dg_b = s_u.st.dgro_bin[t];
                            gro = vec3{g0_op.x + rs_u_f * dg_b.x, g0_op.y + rs_u_f * dg_b.y, g0_op.z + rs_u_f * dg_b.z};
                            bin_lin = __float_as_int(dg_b.w);
                        } else {
                            gro = iscl_rot * (ray_o - vec3{g0_op.x, g0_op.y, g0_op.z});
                        }

                        vec3 grd_n;
                        vec3 gcrod;
                        float inv_grd_len = 0.0f;
                        float grayDist = 0.0f;
                        ray_gaussian_power(gro, iscl_rot * ray_d, grd_n, gcrod, inv_grd_len, grayDist);
                        if (grayDist <= mt1.w) {
                            const float alpha = min(0.999f, g0_op.w * __expf(-0.5f * grayDist));
                            if (alpha >= 1.f / 255.f) {
                                const float next_T = T * (1.0f - alpha);
                                if (next_T <= 1e-4f) {
                                    done = true;
                                } else {
                                    float depth = 0.0f;
                                    if constexpr (kHasRayDepth) {
                                        const float t_hit = inv_grd_len > 0.0f ? (-glm::dot(grd_n, gro) * inv_grd_len) : 0.0f;
                                        depth = t_hit > 0.0f ? t_hit * depth_scale : 0.0f;
                                    }
                                    const float splat_depth = kHasRayDepth ? depth : 0.0f;
                                    const int32_t bin_t = (kCachedRays && !kGlobalShutter && kLinRs)
                                                              ? bin_lin
                                                              : ((kCachedRays && !kGlobalShutter)
                                                                     ? __float_as_int(s_u.st.dgro_bin[t].w)
                                                                     : s_u.st.bin[t]);
                                    if ((median_depth != nullptr || median_ids != nullptr) && T >= 0.5f && next_T < 0.5f) {
                                        if (kHasRayDepth && has_prev_splat) {
                                            const float denom = fmaxf(-__logf(1.0f - alpha), 1e-6f);
                                            const float w = fminf(fmaxf((__logf(T) + 0.69314718056f) / denom, 0.0f), 1.0f);
                                            median_delta = splat_depth - prev_depth;
                                            median = prev_depth + w * median_delta;
                                        } else {
                                            median = splat_depth;
                                            median_delta = 0.0f;
                                        }
                                        median_id = bin_t;
                                    }
                                    const float vis = alpha * T;
                                    if constexpr (CDIM == 8) {
                                        const float4 c0 = s_u.st.col0[t];
                                        const float2 c1 = s_u.st.col1[t];
                                        pix_out[0] += c0.x * vis;
                                        pix_out[1] += c0.y * vis;
                                        pix_out[2] += c0.z * vis;
                                        pix_out[3] += depth * vis;
                                        pix_out[4] += c0.w * vis;
                                        pix_out[5] += c1.x * vis;
                                        pix_out[6] += c1.y * vis;
                                        pix_out[7] += (depth * depth) * vis;
                                    } else if constexpr (CDIM == 4) {
                                        const float4 c0 = s_u.st.col0[t];
                                        pix_out[0] += c0.x * vis;
                                        pix_out[1] += c0.y * vis;
                                        pix_out[2] += c0.z * vis;
                                        pix_out[3] += depth * vis;
                                    } else if constexpr (CDIM == 3) {
                                        const float4 c0 = s_u.st.col0[t];
                                        pix_out[0] += c0.x * vis;
                                        pix_out[1] += c0.y * vis;
                                        pix_out[2] += c0.z * vis;
                                    } else if constexpr (CDIM == 1) {
                                        pix_out[0] += depth * vis;
                                    } else {
#pragma unroll
                                        for (uint32_t k = 0; k < CDIM; ++k) {
                                            pix_out[k] += s_u.st.rgbs[t * kSmemColors + k] * vis;
                                        }
                                    }
                                    cur_idx = static_cast<uint32_t>(bin_t);
                                    prev_depth = splat_depth;
                                    has_prev_splat = true;
                                    T = next_T;
                                    hit_t = true;
                                }
                            }
                        }
                    }
                    if constexpr (kPruneExact4x8) {
                        if (__any_sync(0xffffffffu, hit_t)) {
                            if (t < 32u) {
                                hit_lo |= (1u << t);
                            } else {
                                hit_hi |= (1u << (t - 32u));
                            }
                        }
                    }
                }

                if constexpr (kPruneExact4x8) {
                    if (lane == 0u) {
                        s_hit_lo[warp] = hit_lo;
                        s_hit_hi[warp] = hit_hi;
                    }
                }
                const bool all_done = (__syncthreads_count(done) >= kFwdVsThreads);
                if constexpr (kPruneExact4x8) {
                    if (tr < count) {
                        const uint32_t bit = 1u << (tr & 31u);
                        const uint32_t m0 = (tr < 32u) ? s_hit_lo[0] : s_hit_hi[0];
                        const uint32_t m1 = (tr < 32u) ? s_hit_lo[1] : s_hit_hi[1];
                        const uint32_t wmask = ((m0 & bit) ? 1u : 0u) | ((m1 & bit) ? 2u : 0u);
                        if (wmask != 0u) {
                            const int32_t bin_tr = (kCachedRays && !kGlobalShutter)
                                                       ? __float_as_int(s_u.st.dgro_bin[tr].w)
                                                       : s_u.st.bin[tr];
                            atomicOr(&prune32[bin_tr], wmask << exact_shift);
                        }
                    }
                }
                if (all_done) {
                    break;
                }
            }
        };
        if constexpr (kCachedRays && !kGlobalShutter) {
            if (linear_rs) {
                run_fwd_loop.template operator()<true>();
            } else {
                run_fwd_loop.template operator()<false>();
            }
        } else {
            run_fwd_loop.template operator()<false>();
        }

        if (inside) {
            render_alphas[pix_id] = 1.0f - T;
#pragma unroll
            for (uint32_t k = 0; k < CDIM; ++k) {
                float bg_val = 0.0f;
                if (bg_images != nullptr && k < 3u) {
                    bg_val = bg_images[k * image_height * image_width + pix_id];
                } else if (backgrounds != nullptr && k < 3u) {
                    bg_val = backgrounds[k];
                }
                render_colors[chw_pix(k, pix_id, image_height, image_width)] = pix_out[k] + T * bg_val;
            }
            last_ids[pix_id] = static_cast<int32_t>(cur_idx);
            if (median_depth != nullptr)
                median_depth[pix_id] = median;
            if (median_ids != nullptr)
                median_ids[pix_id] = median_id;
            if (median_deltas != nullptr)
                median_deltas[pix_id] = median_delta;
        }
    }

    // =========================================================================
    // Heavy-Tile Split-K Forward (CDIM <= 8, C == 1, tile_size == 16)
    // Splits tiles exceeding kSplitKThreshold splats into K depth chunks
    // across all SMs, reduces via exact alpha-over associativity, and replays
    // only the single cutoff/median boundary chunk when needed for bit-exactness.
    // =========================================================================

    inline constexpr uint32_t kSplitKThreshold = 4096u;
    inline constexpr uint32_t kSplitKChunkSize = 2048u;
    inline constexpr uint32_t kSplitKMaxChunksPerTile = 64u;
    inline constexpr uint32_t kSplitKSubs = 4u; // (16 / 8) * (16 / 8)

    struct SplitKHeavyTile {
        int32_t tile_id;
        int32_t range_start;
        int32_t range_end;
        int32_t chunk_base;
        int32_t num_chunks;
        int32_t chunk_stride;
    };

    struct SplitKWorkItem {
        int32_t heavy_idx;
        int32_t chunk_idx;
    };

    struct SplitKLayout {
        uint32_t* d_counts = nullptr;      // [2]: total_chunks, heavy_count
        uint8_t* tile_is_split = nullptr;  // [n_tiles]
        SplitKHeavyTile* heavy_tiles = nullptr;
        SplitKWorkItem* work_items = nullptr;
        float* seg_colors = nullptr;       // [max_chunks * 4 * 64 * CDIM]
        float* seg_T = nullptr;            // [max_chunks * 4 * 64]
        float* seg_last_depth = nullptr;   // [max_chunks * 4 * 64]
        int32_t* seg_last_bin = nullptr;   // [max_chunks * 4 * 64]
        uint64_t* seg_sat_masks = nullptr; // [max_chunks * 4]
        uint32_t max_heavy = 0;
        uint32_t max_chunks = 0;
    };

    inline constexpr size_t splitk_align256(const size_t x) noexcept {
        return (x + 255u) & ~size_t{255u};
    }

    inline bool build_splitk_layout(
        void* scratch,
        const size_t scratch_bytes,
        const uint32_t n_tiles,
        const uint32_t cdim,
        SplitKLayout& out) noexcept {
        if (scratch == nullptr || scratch_bytes == 0 || n_tiles == 0) {
            return false;
        }
        const size_t hdr_bytes = splitk_align256(2u * sizeof(uint32_t)) +
                                 splitk_align256(static_cast<size_t>(n_tiles) * sizeof(uint8_t));
        if (scratch_bytes <= hdr_bytes) {
            return false;
        }
        const size_t per_chunk_data =
            kSplitKSubs * kMicroThreads * (cdim + 2u) * sizeof(float) +
            kSplitKSubs * kMicroThreads * sizeof(int32_t) +
            kSplitKSubs * sizeof(uint64_t) +
            sizeof(SplitKWorkItem);
        const size_t avail = scratch_bytes - hdr_bytes;
        // Reserve ~1 heavy descriptor per 2 chunks (minimum 16 heavy slots when feasible).
        const size_t per_chunk_with_heavy = per_chunk_data + sizeof(SplitKHeavyTile) / 2u + 8u;
        const size_t raw_chunks = avail / per_chunk_with_heavy;
        if (raw_chunks < 16u) {
            return false;
        }
        uint32_t max_chunks = static_cast<uint32_t>(min(raw_chunks, size_t{4096u}));
        uint32_t max_heavy = max(16u, min(n_tiles, max_chunks / 2u + 8u));

        while (max_chunks >= 16u) {
            const size_t total_needed =
                hdr_bytes +
                splitk_align256(static_cast<size_t>(max_heavy) * sizeof(SplitKHeavyTile)) +
                splitk_align256(static_cast<size_t>(max_chunks) * sizeof(SplitKWorkItem)) +
                splitk_align256(static_cast<size_t>(max_chunks) * kSplitKSubs * kMicroThreads * cdim * sizeof(float)) +
                splitk_align256(static_cast<size_t>(max_chunks) * kSplitKSubs * kMicroThreads * sizeof(float)) +
                splitk_align256(static_cast<size_t>(max_chunks) * kSplitKSubs * kMicroThreads * sizeof(float)) +
                splitk_align256(static_cast<size_t>(max_chunks) * kSplitKSubs * kMicroThreads * sizeof(int32_t)) +
                splitk_align256(static_cast<size_t>(max_chunks) * kSplitKSubs * sizeof(uint64_t));
            if (total_needed <= scratch_bytes) {
                auto* base = static_cast<uint8_t*>(scratch);
                size_t off = 0;
                out.d_counts = reinterpret_cast<uint32_t*>(base + off);
                off += splitk_align256(2u * sizeof(uint32_t));
                out.tile_is_split = base + off;
                off += splitk_align256(static_cast<size_t>(n_tiles) * sizeof(uint8_t));
                out.heavy_tiles = reinterpret_cast<SplitKHeavyTile*>(base + off);
                off += splitk_align256(static_cast<size_t>(max_heavy) * sizeof(SplitKHeavyTile));
                out.work_items = reinterpret_cast<SplitKWorkItem*>(base + off);
                off += splitk_align256(static_cast<size_t>(max_chunks) * sizeof(SplitKWorkItem));
                out.seg_colors = reinterpret_cast<float*>(base + off);
                off += splitk_align256(static_cast<size_t>(max_chunks) * kSplitKSubs * kMicroThreads * cdim * sizeof(float));
                out.seg_T = reinterpret_cast<float*>(base + off);
                off += splitk_align256(static_cast<size_t>(max_chunks) * kSplitKSubs * kMicroThreads * sizeof(float));
                out.seg_last_depth = reinterpret_cast<float*>(base + off);
                off += splitk_align256(static_cast<size_t>(max_chunks) * kSplitKSubs * kMicroThreads * sizeof(float));
                out.seg_last_bin = reinterpret_cast<int32_t*>(base + off);
                off += splitk_align256(static_cast<size_t>(max_chunks) * kSplitKSubs * kMicroThreads * sizeof(int32_t));
                out.seg_sat_masks = reinterpret_cast<uint64_t*>(base + off);
                out.max_heavy = max_heavy;
                out.max_chunks = max_chunks;
                return true;
            }
            max_chunks = (max_chunks * 7u) / 8u;
            max_heavy = max(16u, min(n_tiles, max_chunks / 2u + 8u));
        }
        return false;
    }

    // Defined once in RasterizeToPixelsFromWorld3DGSFwdCdim3.cu to avoid duplicate
    // non-template __global__ symbols across per-CDIM translation units.
    void launch_classify_splitk_tiles(
        uint32_t n_tiles,
        const int32_t* tile_offsets,
        const int32_t* tile_order,
        const bool* masks,
        const uint32_t* tile_sub_masks,
        SplitKLayout layout,
        cudaStream_t stream);

    template <uint32_t CDIM, bool kPerfectPinhole, bool kMipFilter, bool kCachedRays, bool kGlobalShutter>
    __global__ void __launch_bounds__(kMicroThreads) rasterize_splitk_map_kernel(
        const vec3* __restrict__ means,
        const vec4* __restrict__ quats,
        const vec3* __restrict__ scales,
        const float* __restrict__ colors,
        const float* __restrict__ opacities,
        const bool* __restrict__ masks,
        const float* __restrict__ compensations,
        const float* __restrict__ dilations,
        const uint32_t image_width,
        const uint32_t image_height,
        const uint32_t tile_size,
        const uint32_t tile_width,
        const float* __restrict__ viewmats0,
        const float* __restrict__ viewmats1,
        const float* __restrict__ Ks,
        const CameraModelType camera_model_type,
        const ShutterType rs_type,
        const float* __restrict__ radial_coeffs,
        const float* __restrict__ tangential_coeffs,
        const float* __restrict__ thin_prism_coeffs,
        const int32_t* __restrict__ flatten_ids,
        const ScreenFootprint footprint,
        const int32_t* __restrict__ vis_gids,
        const VisibleSplat* __restrict__ visible_splats,
        SplitKLayout layout) {
        const uint32_t total_chunks = layout.d_counts[0];
        if (blockIdx.x >= total_chunks)
            return;

        const uint32_t tr = threadIdx.x;
        const uint32_t lane = tr & 31u;
        const uint32_t warp = tr >> 5;
        const uint32_t subs = tile_size / kMicroSub;
        const uint32_t sub_bit = blockIdx.y;

        constexpr bool kHasRayDepth = (CDIM == 1 || CDIM == 4 || CDIM == 8);
        constexpr uint32_t kDepthChannel = (CDIM == 1) ? 0u : 3u;
        constexpr bool kHasDepthSq = (CDIM == 8);
        constexpr uint32_t kDepthSqChannel = 7u;
        constexpr uint32_t kSplatColors = fwd_splat_color_count<CDIM>();
        constexpr uint32_t kSmemColors = kSplatColors > 0u ? kSplatColors : 1u;

        __shared__ alignas(16) vec4 s_xyz_opacity[kMicroStage];
        __shared__ mat3 s_iscl_rot[kMicroStage];
        __shared__ float s_max_gd[kMicroStage];
        __shared__ float s_rgbs[kMicroStage * kSmemColors];
        __shared__ int32_t s_bin[kMicroStage];
        __shared__ uint8_t s_hit[kMicroStage];
        __shared__ uint32_t s_warp_count[kMicroThreads / 32];
        __shared__ uint32_t s_sat_warp[2];
        auto* const prune = reinterpret_cast<unsigned long long*>(footprint.prune_tile_keys);
        uint32_t* const prune32 = footprint.prune_tile_keys32;

        for (uint32_t wi = blockIdx.x; wi < total_chunks; wi += gridDim.x) {
            const SplitKWorkItem item = layout.work_items[wi];
            const SplitKHeavyTile ht = layout.heavy_tiles[item.heavy_idx];
            const uint32_t tile_id = static_cast<uint32_t>(ht.tile_id);
            const bool sub_culled =
                (masks != nullptr && !masks[tile_id]) ||
                (footprint.tile_sub_masks != nullptr && !((footprint.tile_sub_masks[tile_id] >> sub_bit) & 1u));
            if (sub_culled)
                continue;

            const uint32_t sub_y = (tile_id / tile_width) * subs + (sub_bit / subs);
            const uint32_t sub_x = (tile_id % tile_width) * subs + (sub_bit % subs);
            const uint32_t i = sub_y * kMicroSub + tr / kMicroSub;
            const uint32_t j = sub_x * kMicroSub + tr % kMicroSub;
            const int32_t pix_id = static_cast<int32_t>(i * image_width + j);
            const bool inside = i < image_height && j < image_width;

            vec3 ray_d{0.f};
            vec3 ray_o{0.f};
            float depth_scale = 1.0f;
            bool valid_ray = false;
            resolve_micro_pixel_ray<CDIM, kPerfectPinhole, kCachedRays, kGlobalShutter>(
                0u, tr, sub_x, sub_y, i, j, pix_id, inside, image_width, image_height,
                viewmats0, viewmats1, Ks, camera_model_type, rs_type,
                radial_coeffs, tangential_coeffs, thin_prism_coeffs, footprint.unit_rays,
                ray_o, ray_d, depth_scale, valid_ray);

            bool done = !inside || !valid_ray;
            bool hit_sat = false;
            int32_t cursor = ht.range_start + item.chunk_idx * ht.chunk_stride;
            const int32_t seg_end = min(ht.range_end, cursor + ht.chunk_stride);
            const float sub_x0 = static_cast<float>(sub_x * kMicroSub);
            const float sub_y0 = static_cast<float>(sub_y * kMicroSub);

            float T = 1.0f;
            int32_t last_bin = -1;
            float last_depth = 0.0f;
            float pix_out[CDIM] = {0.f};

            while (cursor < seg_end) {
                if (__syncthreads_count(done) >= kMicroThreads)
                    break;

                const uint32_t count = stage_micro_splat_batch<CDIM, kSplatColors, kSmemColors, kMipFilter, kGlobalShutter>(
                    cursor, seg_end, tr, lane, warp, sub_bit, sub_x0, sub_y0, ray_o,
                    means, quats, scales, colors, opacities, compensations, dilations,
                    flatten_ids, vis_gids, visible_splats, footprint, s_xyz_opacity, s_iscl_rot, s_max_gd, s_rgbs,
                    s_bin, s_hit, s_warp_count);

                for (uint32_t t = 0; t < count && !done; ++t) {
                    const float4 xyz_opac = load_float4(reinterpret_cast<const float*>(&s_xyz_opacity[t]));
                    const mat3 iscl_rot = s_iscl_rot[t];
                    const vec3 gro = kGlobalShutter
                                         ? vec3{xyz_opac.x, xyz_opac.y, xyz_opac.z}
                                         : iscl_rot * (ray_o - vec3{xyz_opac.x, xyz_opac.y, xyz_opac.z});
                    vec3 grd_n;
                    vec3 gcrod;
                    float inv_grd_len = 0.0f;
                    float grayDist = 0.0f;
                    ray_gaussian_power(gro, iscl_rot * ray_d, grd_n, gcrod, inv_grd_len, grayDist);
                    if (!(grayDist <= s_max_gd[t]))
                        continue;

                    const float alpha = min(0.999f, xyz_opac.w * __expf(-0.5f * grayDist));
                    if (alpha < 1.f / 255.f)
                        continue;

                    const float next_T = T * (1.0f - alpha);
                    if (next_T <= 1e-4f) {
                        hit_sat = true;
                        done = true;
                        break;
                    }
                    float depth = 0.0f;
                    if constexpr (kHasRayDepth) {
                        const float t_hit = inv_grd_len > 0.0f ? (-glm::dot(grd_n, gro) * inv_grd_len) : 0.0f;
                        depth = t_hit > 0.0f ? t_hit * depth_scale : 0.0f;
                    }
                    const float vis = alpha * T;
#pragma unroll
                    for (uint32_t k = 0; k < CDIM; ++k) {
                        float c_val;
                        if constexpr (kHasRayDepth) {
                            if (k == kDepthChannel)
                                c_val = depth;
                            else if constexpr (kHasDepthSq) {
                                if (k == kDepthSqChannel)
                                    c_val = depth * depth;
                                else
                                    c_val = s_rgbs[t * kSmemColors + fwd_channel_to_slot<CDIM>(k)];
                            } else {
                                c_val = s_rgbs[t * kSmemColors + fwd_channel_to_slot<CDIM>(k)];
                            }
                        } else {
                            c_val = s_rgbs[t * kSmemColors + k];
                        }
                        pix_out[k] += c_val * vis;
                    }
                    last_bin = s_bin[t];
                    last_depth = kHasRayDepth ? depth : 0.0f;
                    s_hit[t] = 1;
                    T = next_T;
                }

                if (prune32 != nullptr || prune != nullptr) {
                    __syncthreads();
                    for (uint32_t t = tr; t < count; t += kMicroThreads) {
                        if (!s_hit[t]) {
                            if (prune32 != nullptr) {
                                atomicAnd(&prune32[s_bin[t]], ~(1u << sub_bit));
                            } else {
                                atomicAnd(&prune[s_bin[t]], ~(1ull << sub_bit));
                            }
                        }
                    }
                }
            }

            const uint32_t slot_sub = wi * kSplitKSubs + sub_bit;
            const uint32_t slot_px = slot_sub * kMicroThreads + tr;
            const uint32_t sat_ballot = __ballot_sync(0xffffffffu, hit_sat);
            if (lane == 0u)
                s_sat_warp[warp] = sat_ballot;
            __syncthreads();
            if (tr == 0u) {
                layout.seg_sat_masks[slot_sub] =
                    static_cast<uint64_t>(s_sat_warp[0]) |
                    (static_cast<uint64_t>(s_sat_warp[1]) << 32);
            }
#pragma unroll
            for (uint32_t k = 0; k < CDIM; ++k) {
                layout.seg_colors[slot_px * CDIM + k] = pix_out[k];
            }
            layout.seg_T[slot_px] = T;
            layout.seg_last_depth[slot_px] = last_depth;
            layout.seg_last_bin[slot_px] = last_bin;
            __syncthreads();
        }
    }

    template <uint32_t CDIM, bool kPerfectPinhole, bool kMipFilter, bool kCachedRays, bool kGlobalShutter>
    __global__ void __launch_bounds__(kMicroThreads) rasterize_splitk_reduce_kernel(
        const vec3* __restrict__ means,
        const vec4* __restrict__ quats,
        const vec3* __restrict__ scales,
        const float* __restrict__ colors,
        const float* __restrict__ opacities,
        const float* __restrict__ backgrounds,
        const float* __restrict__ bg_images,
        const bool* __restrict__ masks,
        const float* __restrict__ compensations,
        const float* __restrict__ dilations,
        const uint32_t image_width,
        const uint32_t image_height,
        const uint32_t tile_size,
        const uint32_t tile_width,
        const float* __restrict__ viewmats0,
        const float* __restrict__ viewmats1,
        const float* __restrict__ Ks,
        const CameraModelType camera_model_type,
        const ShutterType rs_type,
        const float* __restrict__ radial_coeffs,
        const float* __restrict__ tangential_coeffs,
        const float* __restrict__ thin_prism_coeffs,
        const int32_t* __restrict__ flatten_ids,
        float* __restrict__ render_colors,
        float* __restrict__ render_alphas,
        int32_t* __restrict__ last_ids,
        float* __restrict__ median_depth,
        const ScreenFootprint footprint,
        int32_t* __restrict__ median_ids,
        float* __restrict__ median_deltas,
        const int32_t* __restrict__ vis_gids,
        const VisibleSplat* __restrict__ visible_splats,
        SplitKLayout layout) {
        const uint32_t n_heavy = layout.d_counts[1];
        if (blockIdx.x >= n_heavy)
            return;

        const uint32_t tr = threadIdx.x;
        const uint32_t lane = tr & 31u;
        const uint32_t warp = tr >> 5;
        const uint32_t subs = tile_size / kMicroSub;
        const uint32_t sub_bit = blockIdx.y;

        constexpr bool kHasRayDepth = (CDIM == 1 || CDIM == 4 || CDIM == 8);
        constexpr uint32_t kDepthChannel = (CDIM == 1) ? 0u : 3u;
        constexpr bool kHasDepthSq = (CDIM == 8);
        constexpr uint32_t kDepthSqChannel = 7u;
        constexpr uint32_t kSplatColors = fwd_splat_color_count<CDIM>();
        constexpr uint32_t kSmemColors = kSplatColors > 0u ? kSplatColors : 1u;

        __shared__ alignas(16) vec4 s_xyz_opacity[kMicroStage];
        __shared__ mat3 s_iscl_rot[kMicroStage];
        __shared__ float s_max_gd[kMicroStage];
        __shared__ float s_rgbs[kMicroStage * kSmemColors];
        __shared__ int32_t s_bin[kMicroStage];
        __shared__ uint32_t s_warp_count[kMicroThreads / 32];

        for (uint32_t hi = blockIdx.x; hi < n_heavy; hi += gridDim.x) {
            const SplitKHeavyTile ht = layout.heavy_tiles[hi];
            const uint32_t tile_id = static_cast<uint32_t>(ht.tile_id);
            const uint32_t sub_y = (tile_id / tile_width) * subs + (sub_bit / subs);
            const uint32_t sub_x = (tile_id % tile_width) * subs + (sub_bit % subs);
            const uint32_t i = sub_y * kMicroSub + tr / kMicroSub;
            const uint32_t j = sub_x * kMicroSub + tr % kMicroSub;
            const int32_t pix_id = static_cast<int32_t>(i * image_width + j);
            const bool inside = i < image_height && j < image_width;

            const bool sub_culled =
                (masks != nullptr && !masks[tile_id]) ||
                (footprint.tile_sub_masks != nullptr && !((footprint.tile_sub_masks[tile_id] >> sub_bit) & 1u));
            if (sub_culled) {
                if (inside) {
                    write_sub_culled_pixel<CDIM>(
                        image_width, image_height, pix_id, backgrounds, bg_images,
                        render_colors, render_alphas, last_ids, median_depth, median_ids, median_deltas);
                }
                continue;
            }

            // Pass A: exact associative prefix merge across K chunks
            float T = 1.0f;
            uint32_t cur_idx = 0;
            float median = 0.0f;
            int32_t median_id = -1;
            float median_delta = 0.0f;
            float prev_depth = 0.0f;
            bool has_prev_splat = false;
            float pix_out[CDIM] = {0.f};

            const bool want_median = (median_depth != nullptr || median_ids != nullptr);
            int32_t median_chunk = -1;
            float median_T_entry = 1.0f;
            float median_prev_depth = 0.0f;
            bool median_has_prev = false;

            int32_t cutoff_chunk = -1;
            float cutoff_T_entry = 1.0f;
            uint32_t cutoff_cur_idx = 0;
            float cutoff_pix_out[CDIM] = {0.f};

            if (inside) {
                for (int32_t s = 0; s < ht.num_chunks; ++s) {
                    const uint32_t wi = static_cast<uint32_t>(ht.chunk_base + s);
                    const uint32_t slot_sub = wi * kSplitKSubs + sub_bit;
                    const uint32_t slot_px = slot_sub * kMicroThreads + tr;
                    const float T_seg = layout.seg_T[slot_px];
                    const bool sat_seg = ((layout.seg_sat_masks[slot_sub] >> tr) & 1ull) != 0ull;
                    const float next_T_est = T * T_seg;

                    if (want_median && median_chunk < 0 && T >= 0.5f && (sat_seg || next_T_est < 0.50001f)) {
                        median_chunk = s;
                        median_T_entry = T;
                        median_prev_depth = prev_depth;
                        median_has_prev = has_prev_splat;
                    }
                    if (sat_seg || next_T_est <= 1.00001e-4f) {
                        cutoff_chunk = s;
                        cutoff_T_entry = T;
                        cutoff_cur_idx = cur_idx;
#pragma unroll
                        for (uint32_t k = 0; k < CDIM; ++k) {
                            cutoff_pix_out[k] = pix_out[k];
                        }
                        break;
                    }

#pragma unroll
                    for (uint32_t k = 0; k < CDIM; ++k) {
                        pix_out[k] += T * layout.seg_colors[slot_px * CDIM + k];
                    }
                    T = next_T_est;
                    const int32_t lb = layout.seg_last_bin[slot_px];
                    if (lb >= 0) {
                        cur_idx = static_cast<uint32_t>(lb);
                        prev_depth = layout.seg_last_depth[slot_px];
                        has_prev_splat = true;
                    }
                }
            }

            // Pass B: boundary-only exact replay (skipped when no pixel crosses 0.5 or 1e-4f)
            const bool need_replay_any = __syncthreads_or(inside && (median_chunk >= 0 || cutoff_chunk >= 0));
            if (need_replay_any) {
                vec3 ray_d{0.f};
                vec3 ray_o{0.f};
                float depth_scale = 1.0f;
                bool valid_ray = false;
                resolve_micro_pixel_ray<CDIM, kPerfectPinhole, kCachedRays, kGlobalShutter>(
                    0u, tr, sub_x, sub_y, i, j, pix_id, inside, image_width, image_height,
                    viewmats0, viewmats1, Ks, camera_model_type, rs_type,
                    radial_coeffs, tangential_coeffs, thin_prism_coeffs, footprint.unit_rays,
                    ray_o, ray_d, depth_scale, valid_ray);

                bool replay_cutoff = false;
                bool replay_median = false;
                float T_m = 1.0f;
                float prev_d_m = 0.0f;
                bool has_prev_m = false;
                bool median_found = false;
                bool cutoff_done = !inside || !valid_ray;
                const float sub_x0 = static_cast<float>(sub_x * kMicroSub);
                const float sub_y0 = static_cast<float>(sub_y * kMicroSub);

                for (int32_t s = 0; s < ht.num_chunks; ++s) {
                    if (inside && valid_ray) {
                        if (s == median_chunk && !median_found) {
                            replay_median = true;
                            T_m = median_T_entry;
                            prev_d_m = median_prev_depth;
                            has_prev_m = median_has_prev;
                        }
                        if (s == cutoff_chunk) {
                            replay_cutoff = true;
                            T = cutoff_T_entry;
                            cur_idx = cutoff_cur_idx;
#pragma unroll
                            for (uint32_t k = 0; k < CDIM; ++k) {
                                pix_out[k] = cutoff_pix_out[k];
                            }
                        }
                    }

                    if (!__syncthreads_or((replay_cutoff && !cutoff_done) || (replay_median && !median_found && !replay_cutoff))) {
                        continue;
                    }

                    int32_t cursor = ht.range_start + s * ht.chunk_stride;
                    const int32_t seg_end = min(ht.range_end, cursor + ht.chunk_stride);
                    while (cursor < seg_end) {
                        const bool active_c = replay_cutoff && !cutoff_done;
                        const bool active_m = replay_median && !median_found && !replay_cutoff;
                        if (__syncthreads_count(!(active_c || active_m)) >= kMicroThreads)
                            break;

                        const uint32_t count = stage_micro_splat_batch<CDIM, kSplatColors, kSmemColors, kMipFilter, kGlobalShutter>(
                            cursor, seg_end, tr, lane, warp, sub_bit, sub_x0, sub_y0, ray_o,
                            means, quats, scales, colors, opacities, compensations, dilations,
                            flatten_ids, vis_gids, visible_splats, footprint, s_xyz_opacity, s_iscl_rot, s_max_gd, s_rgbs,
                            s_bin, nullptr, s_warp_count);

                        if (active_c || active_m) {
                            float T_cur = active_c ? T : T_m;
                            bool local_done = false;
                            for (uint32_t t = 0; t < count && !local_done; ++t) {
                                const float4 xyz_opac = load_float4(reinterpret_cast<const float*>(&s_xyz_opacity[t]));
                                const mat3 iscl_rot = s_iscl_rot[t];
                                const vec3 gro = kGlobalShutter
                                                     ? vec3{xyz_opac.x, xyz_opac.y, xyz_opac.z}
                                                     : iscl_rot * (ray_o - vec3{xyz_opac.x, xyz_opac.y, xyz_opac.z});
                                vec3 grd_n;
                                vec3 gcrod;
                                float inv_grd_len = 0.0f;
                                float grayDist = 0.0f;
                                ray_gaussian_power(gro, iscl_rot * ray_d, grd_n, gcrod, inv_grd_len, grayDist);
                                if (!(grayDist <= s_max_gd[t]))
                                    continue;

                                const float alpha = min(0.999f, xyz_opac.w * __expf(-0.5f * grayDist));
                                if (alpha < 1.f / 255.f)
                                    continue;

                                const float next_T = T_cur * (1.0f - alpha);
                                if (next_T <= 1e-4f) {
                                    if (active_c)
                                        cutoff_done = true;
                                    if (replay_median)
                                        median_found = true;
                                    local_done = true;
                                    break;
                                }
                                float depth = 0.0f;
                                if constexpr (kHasRayDepth) {
                                    const float t_hit = inv_grd_len > 0.0f ? (-glm::dot(grd_n, gro) * inv_grd_len) : 0.0f;
                                    depth = t_hit > 0.0f ? t_hit * depth_scale : 0.0f;
                                }
                                const float splat_depth = kHasRayDepth ? depth : 0.0f;
                                if (want_median && replay_median && !median_found && T_cur >= 0.5f && next_T < 0.5f) {
                                    const float p_d = active_c ? prev_depth : prev_d_m;
                                    const bool h_p = active_c ? has_prev_splat : has_prev_m;
                                    if (kHasRayDepth && h_p) {
                                        const float denom = fmaxf(-__logf(1.0f - alpha), 1e-6f);
                                        const float w = fminf(fmaxf((__logf(T_cur) + 0.69314718056f) / denom, 0.0f), 1.0f);
                                        median_delta = splat_depth - p_d;
                                        median = p_d + w * median_delta;
                                    } else {
                                        median = splat_depth;
                                        median_delta = 0.0f;
                                    }
                                    median_id = s_bin[t];
                                    median_found = true;
                                    if (!active_c) {
                                        local_done = true;
                                        break;
                                    }
                                }
                                if (active_c) {
                                    const float vis = alpha * T_cur;
#pragma unroll
                                    for (uint32_t k = 0; k < CDIM; ++k) {
                                        float c_val;
                                        if constexpr (kHasRayDepth) {
                                            if (k == kDepthChannel)
                                                c_val = depth;
                                            else if constexpr (kHasDepthSq) {
                                                if (k == kDepthSqChannel)
                                                    c_val = depth * depth;
                                                else
                                                    c_val = s_rgbs[t * kSmemColors + fwd_channel_to_slot<CDIM>(k)];
                                            } else {
                                                c_val = s_rgbs[t * kSmemColors + fwd_channel_to_slot<CDIM>(k)];
                                            }
                                        } else {
                                            c_val = s_rgbs[t * kSmemColors + k];
                                        }
                                        pix_out[k] += c_val * vis;
                                    }
                                    cur_idx = static_cast<uint32_t>(s_bin[t]);
                                    prev_depth = splat_depth;
                                    has_prev_splat = true;
                                } else {
                                    prev_d_m = splat_depth;
                                    has_prev_m = true;
                                }
                                T_cur = next_T;
                            }
                            if (active_c) {
                                T = T_cur;
                            } else {
                                T_m = T_cur;
                            }
                        }
                    }
                    if (replay_median && median_found)
                        replay_median = false;
                    if (replay_cutoff && cutoff_done)
                        replay_cutoff = false;
                }
            }

            if (inside) {
                render_alphas[pix_id] = 1.0f - T;
#pragma unroll
                for (uint32_t k = 0; k < CDIM; ++k) {
                    float bg_val = 0.0f;
                    if (bg_images != nullptr && k < 3u) {
                        bg_val = bg_images[k * image_height * image_width + pix_id];
                    } else if (backgrounds != nullptr && k < 3u) {
                        bg_val = backgrounds[k];
                    }
                    render_colors[chw_pix(k, pix_id, image_height, image_width)] = pix_out[k] + T * bg_val;
                }
                last_ids[pix_id] = static_cast<int32_t>(cur_idx);
                if (median_depth != nullptr)
                    median_depth[pix_id] = median;
                if (median_ids != nullptr)
                    median_ids[pix_id] = median_id;
                if (median_deltas != nullptr)
                    median_deltas[pix_id] = median_delta;
            }
        }
    }

    ////////////////////////////////////////////////////////////////
    // Launch Function
    ////////////////////////////////////////////////////////////////

    template <uint32_t CDIM>
    void launch_rasterize_to_pixels_from_world_3dgs_fwd_kernel(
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
        const bool packed = false; // Only support non-packed for now
        if (footprint.tile_keys32_exact_4x8_out != nullptr) {
            *footprint.tile_keys32_exact_4x8_out = false;
        }
        const uint32_t tile_width = (image_width + tile_size - 1) / tile_size;
        const uint32_t tile_height = (image_height + tile_size - 1) / tile_size;

        // Each block covers a tile on the image. In total there are
        // C * tile_height * tile_width blocks.
        dim3 threads = {tile_size, tile_size, 1};
        dim3 grid = {C, tile_height, tile_width};

        const bool global_shutter = is_global_shutter_launch(rs_type, viewmats1);
        const bool perfect_pinhole = is_perfect_pinhole_launch(
            camera_model, radial_coeffs, tangential_coeffs, thin_prism_coeffs);

        constexpr uint32_t kSplatColors = fwd_splat_color_count<CDIM>();
        constexpr uint32_t kSmemColors = kSplatColors > 0u ? kSplatColors : 1u;
        const uint32_t n_stage =
            (CDIM == 3 && tile_size == 16) ? 128u : (tile_size * tile_size);
        int64_t shmem_size =
            n_stage *
            (sizeof(vec4) + sizeof(mat3) + sizeof(float) * kSmemColors);

        if (n_isects == 0 && tiles.end == UINT32_MAX &&
            backgrounds == nullptr && bg_images == nullptr) {
            // Skip kernel launch if no intersections
            // Still need to clear output buffers
            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(renders, 0,
                                C * image_height * image_width * CDIM * sizeof(float), stream),
                "gsplat empty-forward render clear");
            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(alphas, 0,
                                C * image_height * image_width * sizeof(float), stream),
                "gsplat empty-forward alpha clear");
            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(last_ids, 0,
                                C * image_height * image_width * sizeof(int32_t), stream),
                "gsplat empty-forward last-id clear");
            if (median_depth != nullptr) {
                LFS_CUDA_CHECK_MSG(
                    cudaMemsetAsync(median_depth, 0,
                                    C * image_height * image_width * sizeof(float), stream),
                    "gsplat empty-forward median depth clear");
            }
            if (median_ids != nullptr) {
                LFS_CUDA_CHECK_MSG(
                    cudaMemsetAsync(median_ids, 0xff,
                                    C * image_height * image_width * sizeof(int32_t), stream),
                    "gsplat empty-forward median ids clear");
            }
            if (median_deltas != nullptr) {
                LFS_CUDA_CHECK_MSG(
                    cudaMemsetAsync(median_deltas, 0,
                                    C * image_height * image_width * sizeof(float), stream),
                    "gsplat empty-forward median deltas clear");
            }
            return;
        }

        auto launch = [&](auto kernel) {
            set_kernel_max_dynamic_smem(
                kernel, static_cast<int>(shmem_size), "gsplat forward");
            kernel<<<grid, threads, shmem_size, stream>>>(
                C,
                N,
                n_isects,
                packed,
                reinterpret_cast<const vec3*>(means),
                reinterpret_cast<const vec4*>(quats),
                reinterpret_cast<const vec3*>(scales),
                colors,
                opacities,
                backgrounds,
                bg_images,
                masks,
                compensations,
                dilations,
                image_width,
                image_height,
                tile_size,
                tile_width,
                tile_height,
                viewmats0,
                viewmats1,
                Ks,
                camera_model,
                ut_params,
                rs_type,
                radial_coeffs,
                tangential_coeffs,
                thin_prism_coeffs,
                tile_offsets,
                flatten_ids,
                renders,
                alphas,
                last_ids, tiles, median_depth, median_ids, median_deltas, vis_gids, ring_width);
            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.rasterize_to_pixels_fwd");
        };

        const bool batched = (tiles.end != UINT32_MAX);
        auto dispatch = [&]<bool kMipFilter>() {
            [[maybe_unused]] const bool ring_mode = (CDIM == 3 && ring_width > 0.0f);
            if constexpr (CDIM <= 8) {
                if (!ring_mode && use_micro_forward() && footprint.valid() && tile_size % kMicroSub == 0) {
                    const uint32_t subs = tile_size / kMicroSub;
                    const dim3 micro_grid =
                        (footprint.tile_order != nullptr && C == 1 && !batched)
                            ? dim3{tile_height * tile_width * subs * subs, 1u, 1u}
                            : dim3{C, tile_height * subs, tile_width * subs};
                    [[maybe_unused]] const uint32_t n_tiles = tile_height * tile_width;
                    SplitKLayout splitk_layout{};
                    const bool use_splitk = [&]() {
                        if constexpr (CDIM == 3 || CDIM == 4 || CDIM == 8) {
                            return C == 1 && !batched && tile_size == 16u &&
                                   footprint.splitk_scratch != nullptr &&
                                   build_splitk_layout(footprint.splitk_scratch, footprint.splitk_scratch_bytes,
                                                       n_tiles, CDIM, splitk_layout);
                        } else {
                            return false;
                        }
                    }();
                    if constexpr (CDIM == 3 || CDIM == 4 || CDIM == 8) {
                        if (use_splitk) {
                            LFS_CUDA_CHECK_MSG(
                                cudaMemsetAsync(splitk_layout.d_counts, 0, 2u * sizeof(uint32_t), stream),
                                "gsplat.splitk_zero_counts");
                            LFS_CUDA_CHECK_MSG(
                                cudaMemsetAsync(splitk_layout.tile_is_split, 0, n_tiles * sizeof(uint8_t), stream),
                                "gsplat.splitk_zero_flags");
                            launch_classify_splitk_tiles(
                                n_tiles, tile_offsets, footprint.tile_order, masks,
                                footprint.tile_sub_masks, splitk_layout, stream);
                        }
                    }

                    const bool gs_dispatched = fwd_micro_dispatches_global_shutter(
                        global_shutter, perfect_pinhole, camera_model, footprint.unit_rays);
                    // Consumer contract: VisibleSplat::xyz_or_gro_opac stores gro iff is_global_shutter_launch().
                    const VisibleSplat* const safe_visible_splats =
                        (gs_dispatched == global_shutter) ? visible_splats : nullptr;

                    auto launch_micro = [&](auto kernel) {
                        cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                             cudaSharedmemCarveoutMaxShared);
                        kernel<<<micro_grid, kMicroThreads, 0, stream>>>(
                            C,
                            reinterpret_cast<const vec3*>(means),
                            reinterpret_cast<const vec4*>(quats),
                            reinterpret_cast<const vec3*>(scales),
                            colors, opacities, backgrounds, bg_images, masks, compensations, dilations,
                            image_width, image_height, tile_size, tile_width, tile_height,
                            viewmats0, viewmats1, Ks, camera_model, rs_type,
                            radial_coeffs, tangential_coeffs, thin_prism_coeffs,
                            tile_offsets, flatten_ids, renders, alphas, last_ids,
                            tiles, median_depth, footprint, median_ids, median_deltas, vis_gids,
                            safe_visible_splats,
                            use_splitk ? splitk_layout.tile_is_split : nullptr);
                        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.rasterize_to_pixels_fwd_micro");
                    };
                    auto launch_splitk = [&]<bool kPerfectPin, bool kCached, bool kGlobalS>() {
                        if constexpr (CDIM == 3 || CDIM == 4 || CDIM == 8) {
                            if (!use_splitk)
                                return;
                            auto map_k = rasterize_splitk_map_kernel<CDIM, kPerfectPin, kMipFilter, kCached, kGlobalS>;
                            auto red_k = rasterize_splitk_reduce_kernel<CDIM, kPerfectPin, kMipFilter, kCached, kGlobalS>;
                            cudaFuncSetAttribute(map_k, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                 cudaSharedmemCarveoutMaxShared);
                            cudaFuncSetAttribute(red_k, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                 cudaSharedmemCarveoutMaxShared);
                            const dim3 map_grid(min(512u, splitk_layout.max_chunks), kSplitKSubs, 1u);
                            const dim3 red_grid(min(256u, splitk_layout.max_heavy), kSplitKSubs, 1u);
                            map_k<<<map_grid, kMicroThreads, 0, stream>>>(
                                reinterpret_cast<const vec3*>(means),
                                reinterpret_cast<const vec4*>(quats),
                                reinterpret_cast<const vec3*>(scales),
                                colors, opacities, masks, compensations, dilations,
                                image_width, image_height, tile_size, tile_width,
                                viewmats0, viewmats1, Ks, camera_model, rs_type,
                                radial_coeffs, tangential_coeffs, thin_prism_coeffs,
                                flatten_ids, footprint, vis_gids, safe_visible_splats, splitk_layout);
                            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.rasterize_splitk_map");
                            red_k<<<red_grid, kMicroThreads, 0, stream>>>(
                                reinterpret_cast<const vec3*>(means),
                                reinterpret_cast<const vec4*>(quats),
                                reinterpret_cast<const vec3*>(scales),
                                colors, opacities, backgrounds, bg_images, masks, compensations, dilations,
                                image_width, image_height, tile_size, tile_width,
                                viewmats0, viewmats1, Ks, camera_model, rs_type,
                                radial_coeffs, tangential_coeffs, thin_prism_coeffs,
                                flatten_ids, renders, alphas, last_ids, median_depth,
                                footprint, median_ids, median_deltas, vis_gids, safe_visible_splats, splitk_layout);
                            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.rasterize_splitk_reduce");
                        }
                    };
                    auto dispatch_micro_vs = [&]<bool kPerfectPin, bool kCached, bool kGlobalS>() {
                        const bool want_exact_prune = (footprint.prune_tile_keys32 != nullptr);
                        const bool exact_prune_ok =
                            !want_exact_prune ||
                            (footprint.tile_keys32_exact_4x8_out != nullptr &&
                             static_cast<uint64_t>(tile_height) * static_cast<uint64_t>(tile_width) <=
                                 (uint64_t{1} << 20));
                        const bool use_fwd_vs =
                            (safe_visible_splats != nullptr) &&
                            !use_splitk &&
                            (C == 1u) &&
                            !batched &&
                            (tile_size == 16u) &&
                            (footprint.prune_tile_keys == nullptr) &&
                            exact_prune_ok;
                        if (use_fwd_vs) {
                            const dim3 micro_vs_grid{tile_height * tile_width * subs * subs, 1u, 1u};
                            auto launch_vs = [&](auto kernel) {
                                cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                                     cudaSharedmemCarveoutMaxShared);
                                kernel<<<micro_vs_grid, kFwdVsThreads, 0, stream>>>(
                                    colors, backgrounds, bg_images, masks,
                                    image_width, image_height, tile_size, tile_width,
                                    viewmats0, viewmats1, Ks, camera_model, rs_type,
                                    radial_coeffs, tangential_coeffs, thin_prism_coeffs,
                                    tile_offsets, flatten_ids, renders, alphas, last_ids,
                                    median_depth, footprint, median_ids, median_deltas,
                                    safe_visible_splats);
                                LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.rasterize_to_pixels_fwd_micro_vs");
                            };
                            if (want_exact_prune) {
                                *footprint.tile_keys32_exact_4x8_out = true;
                                launch_vs(rasterize_to_pixels_from_world_3dgs_fwd_micro_vs_kernel<
                                          CDIM, kPerfectPin, kCached, kGlobalS, true>);
                            } else {
                                launch_vs(rasterize_to_pixels_from_world_3dgs_fwd_micro_vs_kernel<
                                          CDIM, kPerfectPin, kCached, kGlobalS, false>);
                            }
                            return;
                        }
                        launch_splitk.template operator()<kPerfectPin, kCached, kGlobalS>();
                        if (safe_visible_splats != nullptr) {
                            launch_micro(rasterize_to_pixels_from_world_3dgs_fwd_micro_kernel<CDIM, kPerfectPin, kMipFilter, kCached, kGlobalS, true>);
                        } else {
                            launch_micro(rasterize_to_pixels_from_world_3dgs_fwd_micro_kernel<CDIM, kPerfectPin, kMipFilter, kCached, kGlobalS, false>);
                        }
                    };
                    if (global_shutter && perfect_pinhole) {
                        dispatch_micro_vs.template operator()<true, false, true>();
                    } else if (!perfect_pinhole && footprint.unit_rays != nullptr &&
                               camera_model != CameraModelType::PINHOLE && camera_model != CameraModelType::ORTHO) {
                        if (global_shutter) {
                            dispatch_micro_vs.template operator()<false, true, true>();
                        } else {
                            dispatch_micro_vs.template operator()<false, true, false>();
                        }
                    } else {
                        dispatch_micro_vs.template operator()<false, false, false>();
                    }
                    return;
                }
            }
            if constexpr (CDIM == 3) {
                if (ring_mode) {
                    if (global_shutter && perfect_pinhole) {
                        launch(rasterize_to_pixels_from_world_3dgs_fwd_kernel<CDIM, float, true, kMipFilter, true>);
                    } else {
                        launch(rasterize_to_pixels_from_world_3dgs_fwd_kernel<CDIM, float, false, kMipFilter, true>);
                    }
                    return;
                }
                if (global_shutter && perfect_pinhole) {
                    launch(rasterize_to_pixels_from_world_3dgs_fwd_kernel<CDIM, float, true, kMipFilter, false>);
                    return;
                }
            }
            launch(rasterize_to_pixels_from_world_3dgs_fwd_kernel<CDIM, float, false, kMipFilter, false>);
        };
        if (dilations != nullptr)
            dispatch.template operator()<true>();
        else
            dispatch.template operator()<false>();
    }

    ////////////////////////////////////////////////////////////////
    // Explicit Instantiation Macro (used by per-CDIM .cu units)
    ////////////////////////////////////////////////////////////////

#define GSPLAT_INSTANTIATE_RASTERIZE_FWD(CDIM)                                 \
    template void launch_rasterize_to_pixels_from_world_3dgs_fwd_kernel<CDIM>( \
        const float* means,                                                    \
        const float* quats,                                                    \
        const float* scales,                                                   \
        const float* colors,                                                   \
        const float* opacities,                                                \
        const float* backgrounds,                                              \
        const float* bg_images,                                                \
        const bool* masks,                                                     \
        const float* compensations,                                            \
        const float* dilations,                                                \
        uint32_t C,                                                            \
        uint32_t N,                                                            \
        uint32_t n_isects,                                                     \
        uint32_t image_width,                                                  \
        uint32_t image_height,                                                 \
        uint32_t tile_size,                                                    \
        const float* viewmats0,                                                \
        const float* viewmats1,                                                \
        const float* Ks,                                                       \
        CameraModelType camera_model,                                          \
        const UnscentedTransformParameters& ut_params,                         \
        ShutterType rs_type,                                                   \
        const float* radial_coeffs,                                            \
        const float* tangential_coeffs,                                        \
        const float* thin_prism_coeffs,                                        \
        const int32_t* tile_offsets,                                           \
        const int32_t* flatten_ids,                                            \
        float* renders,                                                        \
        float* alphas,                                                         \
        int32_t* last_ids,                                                     \
        cudaStream_t stream, TileRange tiles,                                  \
        float* median_depth,                                                   \
        const ScreenFootprint& footprint,                                      \
        int32_t* median_ids,                                                   \
        float* median_deltas,                                                  \
        const int32_t* vis_gids,                                               \
        float ring_width,                                                      \
        const VisibleSplat* visible_splats);

} // namespace gsplat_lfs
