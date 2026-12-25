/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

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

    namespace {

        // Spec §6.2.1 BAND profile constants.
        inline constexpr float kBandHi = 0.75f;
        inline constexpr float kBandLo = 0.25f;
        inline constexpr float kBandSurfaceAlpha = 0.5f;
        inline constexpr float kBandSurfaceGap = 1.02f;
        inline constexpr float kBandAlphaThreshold = ALPHA_THRESHOLD;
        inline constexpr float kBandAlphaMax = 0.999f;
        inline constexpr float kBandTransmittanceStop = 1e-4f;

        inline constexpr uint32_t kBandMicroSub = kCullSubTile;
        inline constexpr uint32_t kBandMicroThreads = kBandMicroSub * kBandMicroSub; // 64
        inline constexpr uint32_t kBandMicroStage = kBandMicroThreads + kBandMicroThreads / 2u;
        inline constexpr uint32_t kBandVsStage64 = 64u;

        inline bool use_band_micro_forward() {
            static const bool enabled = [] {
                const char* value = std::getenv("GSPLAT_GUT_MICRO_FWD");
                return value == nullptr || value[0] != '0';
            }();
            return enabled;
        }

        struct BandPixelState {
            float T = 1.0f;
            float band_Tstop = -1.0f;
            float band_z0 = 0.0f;
            float band_w = 0.0f;
            float band_m1 = 0.0f;
            float band_m2 = 0.0f;
            float band_zmax = 0.0f;
            uint32_t cur_idx = 0u;

            // Returns true when this pixel is done (either band_Tstop latched on a back-layer
            // gap crossing or transmittance dropped below kBandTransmittanceStop).
            __device__ __forceinline__ bool integrate(
                const float raw_alpha,
                const vec3& gro,
                const vec3& grd_n,
                const float inv_grd_len,
                const float depth_scale,
                const uint32_t bin_idx) {
                if (!(raw_alpha >= kBandAlphaThreshold) || !isfinite(raw_alpha)) {
                    return false;
                }
                const float alpha = fminf(kBandAlphaMax, raw_alpha);
                const float t_hit = inv_grd_len > 0.0f ? (-glm::dot(grd_n, gro) * inv_grd_len) : 0.0f;
                const float depth = t_hit > 0.0f ? t_hit * depth_scale : 0.0f;
                const float zb = fmaxf(depth - inv_grd_len * depth_scale, 1e-6f);

                // Track band_zmax across banded entries of the first surface so center-vs-entry
                // depth inversions do not prematurely latch band_Tstop; once latched, exit early.
                if (band_Tstop < 0.0f && band_w > 0.0f &&
                    (1.0f - T) >= kBandSurfaceAlpha && zb > kBandSurfaceGap * band_zmax) {
                    band_Tstop = T;
                    return true;
                }

                const float next_T = T * (1.0f - alpha);
                if (next_T <= kBandTransmittanceStop) {
                    return true;
                }

                const float dw = fmaxf(fminf(T, kBandHi) - fmaxf(next_T, kBandLo), 0.0f);
                if (dw > 0.0f) {
                    if (band_w == 0.0f) {
                        band_z0 = zb;
                    }
                    const float d = zb - band_z0;
                    band_w += dw;
                    band_m1 += dw * d;
                    band_m2 += dw * d * d;
                    band_zmax = fmaxf(band_zmax, zb);
                }
                cur_idx = bin_idx;
                T = next_T;
                return false;
            }

            __device__ __forceinline__ void write(
                const uint32_t image_width,
                const uint32_t image_height,
                const int32_t pix_id,
                float* __restrict__ render_colors,
                float* __restrict__ render_alphas,
                int32_t* __restrict__ last_ids) const {
                const float T_end = (band_Tstop >= 0.0f) ? band_Tstop : T;
                const float m0 = 1.0f - T_end;
                float c0 = 0.0f;
                float c1 = 0.0f;
                if (band_w > 0.0f) {
                    const float mean_d = band_m1 / band_w;
                    const float zs = band_z0 + mean_d;
                    const float var = fmaxf(band_m2 / band_w - mean_d * mean_d, 0.0f);
                    const float r = sqrtf(12.0f * var);
                    const float e = fmaxf(T_end, kBandLo);
                    c1 = fminf(
                        (sqrtf(-logf(e)) - sqrtf(-logf(kBandHi))) / fmaxf(r, 1e-12f),
                        1000.0f / fmaxf(zs, 1e-6f));
                    c0 = sqrtf(-logf(0.5f * (kBandHi + e))) - c1 * zs;
                }
                render_colors[chw_pix(0u, pix_id, image_height, image_width)] = m0;
                render_colors[chw_pix(1u, pix_id, image_height, image_width)] = c0;
                render_colors[chw_pix(2u, pix_id, image_height, image_width)] = c1;
                render_alphas[pix_id] = m0;
                last_ids[pix_id] = static_cast<int32_t>(cur_idx);
            }
        };

        __device__ __forceinline__ void write_band_empty_pixel(
            const uint32_t image_width,
            const uint32_t image_height,
            const int32_t pix_id,
            float* __restrict__ render_colors,
            float* __restrict__ render_alphas,
            int32_t* __restrict__ last_ids) {
            render_colors[chw_pix(0u, pix_id, image_height, image_width)] = 0.0f;
            render_colors[chw_pix(1u, pix_id, image_height, image_width)] = 0.0f;
            render_colors[chw_pix(2u, pix_id, image_height, image_width)] = 0.0f;
            render_alphas[pix_id] = 0.0f;
            last_ids[pix_id] = 0;
        }

        template <bool kPerfectPinhole, bool kCachedRays, bool kGlobalShutter>
        __device__ __forceinline__ void resolve_band_micro_pixel_ray(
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
                __shared__ float3 s_ray_o[kBandMicroSub];
                __shared__ float s_R_inv[kBandMicroSub][9];
                const bool row_shutter = (rs_type != ShutterType::ROLLING_LEFT_TO_RIGHT &&
                                          rs_type != ShutterType::ROLLING_RIGHT_TO_LEFT);
                if constexpr (kGlobalShutter) {
                    if (tr == 0u) {
                        const RollingShutterParameters rs_params(viewmats0 + cid * 16, nullptr);
                        const ShutterPose pose = interpolate_shutter_pose(0.0f, rs_params);
                        const mat3 R_inv = glm::mat3_cast(glm::inverse(pose.q));
                        const vec3 org = pose.c;
                        s_ray_o[0] = make_float3(org.x, org.y, org.z);
#pragma unroll
                        for (int c = 0; c < 3; ++c) {
#pragma unroll
                            for (int r = 0; r < 3; ++r) {
                                s_R_inv[0][c * 3 + r] = R_inv[c][r];
                            }
                        }
                    }
                } else if (tr < kBandMicroSub) {
                    const uint32_t coord = row_shutter ? (sub_y * kBandMicroSub + tr) : (sub_x * kBandMicroSub + tr);
                    const uint32_t extent = row_shutter ? image_height : image_width;
                    float t_shutter = 0.0f;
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
                        for (int r = 0; r < 3; ++r) {
                            s_R_inv[tr][c * 3 + r] = R_inv[c][r];
                        }
                    }
                }
                __syncthreads();
                const uint32_t u = kGlobalShutter ? 0u : (row_shutter ? (tr / kBandMicroSub) : (tr % kBandMicroSub));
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

        //=====================================================================
        // Fallback tile kernel (zero rgbs_batch shared memory)
        //=====================================================================
        template <bool kPerfectPinhole, bool kMipFilter>
        __global__ void rasterize_band_from_world_3dgs_fwd_kernel(
            const uint32_t C,
            const uint32_t N,
            const uint32_t n_isects,
            const vec3* __restrict__ means,
            const vec4* __restrict__ quats,
            const vec3* __restrict__ scales,
            const float* __restrict__ opacities,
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
            const int32_t* __restrict__ vis_gids) {
            (void)N;
            (void)n_isects;
            auto block = cg::this_thread_block();
            const uint32_t cid = block.group_index().x;
            const uint32_t tile_id = block.group_index().y * tile_width + block.group_index().z;
            if (tiles.end != UINT32_MAX && (tile_id < tiles.begin || tile_id >= tiles.end)) {
                return;
            }
            const uint32_t i = block.group_index().y * tile_size + block.thread_index().y;
            const uint32_t j = block.group_index().z * tile_size + block.thread_index().x;

            tile_offsets += static_cast<size_t>(cid) * tile_height * tile_width;
            render_colors += static_cast<size_t>(cid) * image_height * image_width * 3u;
            render_alphas += static_cast<size_t>(cid) * image_height * image_width;
            last_ids += static_cast<size_t>(cid) * image_height * image_width;
            if (masks != nullptr) {
                masks += static_cast<size_t>(cid) * tile_height * tile_width;
            }

            const int32_t pix_id = static_cast<int32_t>(i * image_width + j);
            const bool inside = (i < image_height && j < image_width);
            if (masks != nullptr && !masks[tile_id]) {
                if (inside) {
                    write_band_empty_pixel(image_width, image_height, pix_id,
                                           render_colors, render_alphas, last_ids);
                }
                return;
            }

            const WorldRay ray = from_world_pixel_ray<kPerfectPinhole>(
                camera_model_type, rs_type, image_width, image_height,
                static_cast<float>(j) + 0.5f, static_cast<float>(i) + 0.5f,
                viewmats0, viewmats1, Ks, cid,
                radial_coeffs, tangential_coeffs, thin_prism_coeffs);
            const vec3 ray_d = ray.ray_dir;
            const vec3 ray_o = ray.ray_org;
            const float depth_scale =
                (camera_model_type == CameraModelType::PINHOLE) ? ray.cam_ray_z : 1.0f;

            bool done = (!inside) || (!ray.valid_flag);

            const int32_t range_start = tile_offsets[tile_id];
            const int32_t range_end = tile_offsets[tile_id + 1];
            const uint32_t block_size = block.size();
            const uint32_t num_batches =
                static_cast<uint32_t>((range_end - range_start + static_cast<int32_t>(block_size) - 1) /
                                      static_cast<int32_t>(block_size));

            extern __shared__ int s[];
            vec4* xyz_opacity_batch = reinterpret_cast<vec4*>(s);
            mat3* iscl_rot_batch = reinterpret_cast<mat3*>(&xyz_opacity_batch[block_size]);

            BandPixelState state{};
            const uint32_t tr = block.thread_rank();
            for (uint32_t b = 0u; b < num_batches; ++b) {
                if (__syncthreads_count(done) >= static_cast<int>(block_size)) {
                    break;
                }
                const uint32_t batch_start = static_cast<uint32_t>(range_start) + block_size * b;
                const uint32_t idx = batch_start + tr;
                if (idx < static_cast<uint32_t>(range_end)) {
                    const int32_t vid = flatten_ids[idx];
                    const int32_t g = (vis_gids != nullptr) ? vis_gids[vid] : vid;
                    const float3 xyz_f = load_float3(reinterpret_cast<const float*>(&means[g]));
                    float opac = activated_opacity(opacities[g]);
                    if constexpr (kMipFilter) {
                        opac *= compensations[vid];
                    }
                    xyz_opacity_batch[tr] = {xyz_f.x, xyz_f.y, xyz_f.z, opac};
                    const vec4 quat = quats[g];
                    vec3 scale = activated_scale(scales[g]);
                    if constexpr (kMipFilter) {
                        scale = dilated_scale(scale, dilations[vid]);
                    }
                    iscl_rot_batch[tr] = inverse_scale_matrix(scale) * glm::transpose(quat_to_rotmat(quat));
                }
                block.sync();

                const uint32_t batch_size = min(block_size, static_cast<uint32_t>(range_end) - batch_start);
                for (uint32_t t = 0u; (t < batch_size) && !done; ++t) {
                    const float4 xyz_opac = load_float4(reinterpret_cast<const float*>(&xyz_opacity_batch[t]));
                    const mat3 iscl_rot = iscl_rot_batch[t];
                    const vec3 gro = iscl_rot * (ray_o - vec3{xyz_opac.x, xyz_opac.y, xyz_opac.z});
                    vec3 grd_n;
                    vec3 gcrod;
                    float inv_grd_len = 0.0f;
                    float grayDist = 0.0f;
                    ray_gaussian_power(gro, iscl_rot * ray_d, grd_n, gcrod, inv_grd_len, grayDist);
                    const float raw_alpha = xyz_opac.w * __expf(-0.5f * grayDist);
                    if (state.integrate(raw_alpha, gro, grd_n, inv_grd_len, depth_scale, batch_start + t)) {
                        done = true;
                        break;
                    }
                }
            }

            if (inside) {
                state.write(image_width, image_height, pix_id, render_colors, render_alphas, last_ids);
            }
        }

        //=====================================================================
        // 8x8 Micro-tile fallback (no VisibleSplat AoS, zero rgbs SMEM)
        //=====================================================================
        template <bool kPerfectPinhole, bool kMipFilter, bool kCachedRays, bool kGlobalShutter>
        __global__ void __launch_bounds__(kBandMicroThreads, 12)
        rasterize_band_from_world_3dgs_fwd_micro_kernel(
            const uint32_t C,
            const vec3* __restrict__ means,
            const vec4* __restrict__ quats,
            const vec3* __restrict__ scales,
            const float* __restrict__ opacities,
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
            const ScreenFootprint footprint,
            const int32_t* __restrict__ vis_gids) {
            const uint32_t subs = tile_size / kBandMicroSub;
            uint32_t cid = 0u, tile_id = 0u, sub_bit = 0u, sub_y = 0u, sub_x = 0u;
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
            if (tiles.end != UINT32_MAX && (tile_id < tiles.begin || tile_id >= tiles.end)) {
                return;
            }
            const uint32_t tr = threadIdx.x;
            const uint32_t lane = tr & 31u;
            const uint32_t warp = tr >> 5;
            const uint32_t i = sub_y * kBandMicroSub + tr / kBandMicroSub;
            const uint32_t j = sub_x * kBandMicroSub + tr % kBandMicroSub;

            tile_offsets += static_cast<size_t>(cid) * tile_height * tile_width;
            render_colors += static_cast<size_t>(cid) * image_height * image_width * 3u;
            render_alphas += static_cast<size_t>(cid) * image_height * image_width;
            last_ids += static_cast<size_t>(cid) * image_height * image_width;
            if (masks != nullptr) {
                masks += static_cast<size_t>(cid) * tile_height * tile_width;
            }

            const int32_t pix_id = static_cast<int32_t>(i * image_width + j);
            const bool inside = (i < image_height && j < image_width);
            const bool sub_culled =
                (masks != nullptr && !masks[tile_id]) ||
                (footprint.tile_sub_masks != nullptr && !((footprint.tile_sub_masks[tile_id] >> sub_bit) & 1u));
            if (sub_culled) {
                if (inside) {
                    write_band_empty_pixel(image_width, image_height, pix_id,
                                           render_colors, render_alphas, last_ids);
                }
                return;
            }

            vec3 ray_d{0.0f};
            vec3 ray_o{0.0f};
            float depth_scale = 1.0f;
            bool valid_ray = false;
            resolve_band_micro_pixel_ray<kPerfectPinhole, kCachedRays, kGlobalShutter>(
                cid, tr, sub_x, sub_y, i, j, pix_id, inside, image_width, image_height,
                viewmats0, viewmats1, Ks, camera_model_type, rs_type,
                radial_coeffs, tangential_coeffs, thin_prism_coeffs, footprint.unit_rays,
                ray_o, ray_d, depth_scale, valid_ray);

            bool done = !inside || !valid_ray;

            __shared__ alignas(16) vec4 s_xyz_opacity[kBandMicroStage];
            __shared__ mat3 s_iscl_rot[kBandMicroStage];
            __shared__ float s_max_gd[kBandMicroStage];
            __shared__ int32_t s_bin[kBandMicroStage];
            __shared__ uint32_t s_warp_count[kBandMicroThreads / 32u];

            const int32_t range_end = tile_offsets[tile_id + 1];
            int32_t cursor = tile_offsets[tile_id];
            const float sub_x0 = static_cast<float>(sub_x * kBandMicroSub);
            const float sub_y0 = static_cast<float>(sub_y * kBandMicroSub);

            BandPixelState state{};
            while (cursor < range_end) {
                if (__syncthreads_count(done) >= static_cast<int>(kBandMicroThreads)) {
                    break;
                }
                uint32_t count = 0u;
                while (count + kBandMicroThreads <= kBandMicroStage && cursor < range_end) {
                    const int32_t gi = cursor + static_cast<int32_t>(tr);
                    int32_t vid = 0;
                    bool keep = false;
                    if (gi < range_end) {
                        if (footprint.tile_keys32 != nullptr) {
                            keep = ((footprint.tile_keys32[gi] >> sub_bit) & 1u) != 0u;
                            if (keep) {
                                vid = flatten_ids[gi];
                            }
                        } else if (footprint.tile_keys != nullptr) {
                            keep = ((static_cast<uint64_t>(footprint.tile_keys[gi]) >> sub_bit) & 1u) != 0u;
                            if (keep) {
                                vid = flatten_ids[gi];
                            }
                        } else {
                            vid = flatten_ids[gi];
                            keep = footprint_overlaps_square(footprint.means2d, footprint.conics,
                                                             footprint.radii, vid, sub_x0, sub_y0, kBandMicroSub);
                        }
                    }
                    const uint32_t ballot = __ballot_sync(0xffffffffu, keep);
                    if (lane == 0u) {
                        s_warp_count[warp] = static_cast<uint32_t>(__popc(ballot));
                    }
                    __syncthreads();
                    if (keep) {
                        const uint32_t slot = count + (warp != 0u ? s_warp_count[0] : 0u) +
                                              static_cast<uint32_t>(__popc(ballot & ((1u << lane) - 1u)));
                        s_bin[slot] = gi;
                        const int32_t g_global = (vis_gids != nullptr) ? vis_gids[vid] : vid;
                        const float3 xyz_f = load_float3(reinterpret_cast<const float*>(&means[g_global]));
                        float opacity = activated_opacity(opacities[g_global]);
                        vec3 scale = activated_scale(scales[g_global]);
                        if constexpr (kMipFilter) {
                            opacity *= compensations[vid];
                            scale = dilated_scale(scale, dilations[vid]);
                        }
                        const mat3 iscl_rot =
                            inverse_scale_matrix(scale) * glm::transpose(quat_to_rotmat(quats[g_global]));
                        s_iscl_rot[slot] = iscl_rot;
                        s_max_gd[slot] = (opacity >= kBandAlphaThreshold)
                                             ? (2.0f * __logf(255.0f * opacity) + 1e-3f)
                                             : -1.0f;
                        if constexpr (kGlobalShutter) {
                            const vec3 gro = iscl_rot * (ray_o - vec3{xyz_f.x, xyz_f.y, xyz_f.z});
                            s_xyz_opacity[slot] = {gro.x, gro.y, gro.z, opacity};
                        } else {
                            s_xyz_opacity[slot] = {xyz_f.x, xyz_f.y, xyz_f.z, opacity};
                        }
                    }
                    count += s_warp_count[0] + s_warp_count[1];
                    cursor += static_cast<int32_t>(kBandMicroThreads);
                    __syncthreads();
                }

                for (uint32_t t = 0u; t < count && !done; ++t) {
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
                    if (!(grayDist <= s_max_gd[t])) {
                        continue;
                    }
                    const float raw_alpha = xyz_opac.w * __expf(-0.5f * grayDist);
                    if (state.integrate(raw_alpha, gro, grd_n, inv_grd_len, depth_scale,
                                        static_cast<uint32_t>(s_bin[t]))) {
                        done = true;
                        break;
                    }
                }
            }

            if (inside) {
                state.write(image_width, image_height, pix_id, render_colors, render_alphas, last_ids);
            }
        }

        //=====================================================================
        // Primary 8x8 Micro-tile VisibleSplat AoS BAND kernel (C == 1, tile_size == 16)
        // Zero per-splat colors, zero SH/SB, zero pruning atomics, early warp/block exit.
        //=====================================================================
        template <bool kPerfectPinhole, bool kCachedRays, bool kGlobalShutter>
        __global__ void __launch_bounds__(kBandMicroThreads, 12)
        rasterize_band_from_world_3dgs_fwd_micro_vs_kernel(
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
            const ScreenFootprint footprint,
            const VisibleSplat* __restrict__ visible_splats) {
            const uint32_t tr = threadIdx.x;
            const uint32_t lane = tr & 31u;
            const uint32_t warp = tr >> 5;
            const uint32_t subs = tile_size / kBandMicroSub;
            const uint32_t subs_sq = subs * subs;
            const uint32_t tile_rank = blockIdx.x / subs_sq;
            const uint32_t sub_bit = blockIdx.x % subs_sq;
            const uint32_t tile_id =
                (footprint.tile_order != nullptr)
                    ? static_cast<uint32_t>(footprint.tile_order[tile_rank])
                    : tile_rank;

            const uint32_t sub_y = (tile_id / tile_width) * subs + (sub_bit / subs);
            const uint32_t sub_x = (tile_id % tile_width) * subs + (sub_bit % subs);
            const uint32_t ly = tr >> 3;
            const uint32_t lx = tr & 7u;
            const uint32_t i = sub_y * kBandMicroSub + ly;
            const uint32_t j = sub_x * kBandMicroSub + lx;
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
                    write_band_empty_pixel(image_width, image_height, pix_id,
                                           render_colors, render_alphas, last_ids);
                }
                return;
            }

            __shared__ float3 s_ray_o[(kCachedRays && !kGlobalShutter) ? kBandMicroSub : 1];
            __shared__ uint32_t s_warp_count[2];
            __shared__ int32_t s_surv[128];

            struct alignas(16) BandVsStageBuf {
                float4 gro0_opac[kBandVsStage64];
                float4 mt0_pad[kBandVsStage64];
                float4 mt1_mgd[kBandVsStage64];
                float4 mt2_pad[kBandVsStage64];
                float4 dgro_bin[(kCachedRays && !kGlobalShutter) ? kBandVsStage64 : 1];
                int32_t bin[(kCachedRays && !kGlobalShutter) ? 1 : kBandVsStage64];
            };
            union alignas(16) BandVsInitOrStage {
                float R_inv[kCachedRays ? (kGlobalShutter ? 1 : kBandMicroSub) : 1][kCachedRays ? 9 : 1];
                BandVsStageBuf st;
            };
            __shared__ alignas(16) BandVsInitOrStage s_u;

            vec3 ray_d{0.0f};
            vec3 ray_o{0.0f};
            float depth_scale = 1.0f;
            bool valid_ray = false;
            float3 o0_r = make_float3(0.0f, 0.0f, 0.0f);
            float3 dr_r = make_float3(0.0f, 0.0f, 0.0f);
            bool linear_rs = false;
            uint32_t rs_u = 0u;

            if constexpr (kCachedRays) {
                const bool row_shutter = (rs_type != ShutterType::ROLLING_LEFT_TO_RIGHT &&
                                          rs_type != ShutterType::ROLLING_RIGHT_TO_LEFT);
                if constexpr (kGlobalShutter) {
                    if (tr == 0u) {
                        const RollingShutterParameters rs_params(viewmats0, nullptr);
                        const ShutterPose pose = interpolate_shutter_pose(0.0f, rs_params);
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
                    if (tr < kBandMicroSub) {
                        const uint32_t coord = row_shutter ? (sub_y * kBandMicroSub + tr) : (sub_x * kBandMicroSub + tr);
                        const uint32_t extent = row_shutter ? image_height : image_width;
                        float t_shutter = 0.0f;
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
                    const float3 o_last = s_ray_o[kBandMicroSub - 1u];
                    constexpr float kInvSpan = 1.0f / static_cast<float>(kBandMicroSub - 1u);
                    const float dx = (o_last.x - o0.x) * kInvSpan;
                    const float dy = (o_last.y - o0.y) * kInvSpan;
                    const float dz = (o_last.z - o0.z) * kInvSpan;
                    const float kThresh2 = linear_rs_threshold_sq(o0.x, o0.y, o0.z, false);
                    bool lin_ok = isfinite(o0.x) && isfinite(o0.y) && isfinite(o0.z) &&
                                  isfinite(dx) && isfinite(dy) && isfinite(dz);
                    if (lin_ok) {
#pragma unroll
                        for (uint32_t k = 1u; k + 1u < kBandMicroSub; ++k) {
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
            const float sub_x0 = static_cast<float>(sub_x * kBandMicroSub);
            const float sub_y0 = static_cast<float>(sub_y * kBandMicroSub);
            BandPixelState state{};

            auto run_band_loop = [&]<bool kLinRs>() {
                int32_t cursor = range_start;
                uint32_t surv_len = 0u;

                if (__syncthreads_count(done) >= static_cast<int>(kBandMicroThreads)) {
                    return;
                }
                while (surv_len > 0u || cursor < range_end) {
                    while (surv_len < kBandVsStage64 && cursor < range_end) {
                        const int32_t gi = cursor + static_cast<int32_t>(tr);
                        bool keep = false;
                        if (gi < range_end) {
                            if (footprint.tile_keys32 != nullptr) {
                                keep = (((footprint.tile_keys32[gi] >> sub_bit) & 1u) != 0u);
                            } else if (footprint.tile_keys != nullptr) {
                                keep = (((static_cast<uint64_t>(footprint.tile_keys[gi]) >> sub_bit) & 1u) != 0u);
                            } else {
                                keep = footprint_overlaps_square(footprint.means2d, footprint.conics,
                                                                 footprint.radii, flatten_ids[gi],
                                                                 sub_x0, sub_y0, kBandMicroSub);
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
                        cursor += static_cast<int32_t>(kBandMicroThreads);
                        __syncthreads();
                    }
                    if (surv_len == 0u) {
                        break;
                    }

                    const uint32_t count = min(kBandVsStage64, surv_len);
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
                                s_u.st.dgro_bin[tr] = make_float4(0.0f, 0.0f, 0.0f, __int_as_float(gi));
                            } else {
                                s_u.st.bin[tr] = gi;
                            }
                        }
                    }
                    __syncthreads();
                    if (tr < rem) {
                        s_surv[tr] = carry;
                    }
                    surv_len = rem;

                    for (uint32_t t = 0u; t < count; ++t) {
                        if (__all_sync(0xffffffffu, done)) {
                            break;
                        }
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
                                gro = vec3{g0_op.x + rs_u_f * dg_b.x,
                                           g0_op.y + rs_u_f * dg_b.y,
                                           g0_op.z + rs_u_f * dg_b.z};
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
                                const float raw_alpha = g0_op.w * __expf(-0.5f * grayDist);
                                const int32_t bin_t = (kCachedRays && !kGlobalShutter && kLinRs)
                                                          ? bin_lin
                                                          : ((kCachedRays && !kGlobalShutter)
                                                                 ? __float_as_int(s_u.st.dgro_bin[t].w)
                                                                 : s_u.st.bin[t]);
                                if (state.integrate(raw_alpha, gro, grd_n, inv_grd_len, depth_scale,
                                                    static_cast<uint32_t>(bin_t))) {
                                    done = true;
                                }
                            }
                        }
                    }

                    if (__syncthreads_count(done) >= static_cast<int>(kBandMicroThreads)) {
                        break;
                    }
                }
            };

            if constexpr (kCachedRays && !kGlobalShutter) {
                if (linear_rs) {
                    run_band_loop.template operator()<true>();
                } else {
                    run_band_loop.template operator()<false>();
                }
            } else {
                run_band_loop.template operator()<false>();
            }

            if (inside) {
                state.write(image_width, image_height, pix_id, render_colors, render_alphas, last_ids);
            }
        }

    } // namespace

    void launch_rasterize_band_from_world_3dgs_fwd_kernel(
        const float* means,
        const float* quats,
        const float* scales,
        const float* opacities,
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
        cudaStream_t stream,
        TileRange tiles,
        const ScreenFootprint& footprint,
        const int32_t* vis_gids,
        const VisibleSplat* visible_splats) {
        (void)ut_params;
        const uint32_t tile_width = (image_width + tile_size - 1u) / tile_size;
        const uint32_t tile_height = (image_height + tile_size - 1u) / tile_size;

        if (n_isects == 0u && tiles.end == UINT32_MAX) {
            const size_t pixels = static_cast<size_t>(C) * image_height * image_width;
            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(renders, 0, pixels * 3u * sizeof(float), stream),
                "gsplat band empty-forward render clear");
            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(alphas, 0, pixels * sizeof(float), stream),
                "gsplat band empty-forward alpha clear");
            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(last_ids, 0, pixels * sizeof(int32_t), stream),
                "gsplat band empty-forward last-id clear");
            return;
        }

        const bool global_shutter = is_global_shutter_launch(rs_type, viewmats1);
        const bool perfect_pinhole = is_perfect_pinhole_launch(
            camera_model, radial_coeffs, tangential_coeffs, thin_prism_coeffs);
        const bool batched = (tiles.end != UINT32_MAX);

        auto dispatch = [&]<bool kMipFilter>() {
            if (use_band_micro_forward() && footprint.valid() && (tile_size % kBandMicroSub == 0u)) {
                const uint32_t subs = tile_size / kBandMicroSub;
                const dim3 micro_grid =
                    (footprint.tile_order != nullptr && C == 1u && !batched)
                        ? dim3{tile_height * tile_width * subs * subs, 1u, 1u}
                        : dim3{C, tile_height * subs, tile_width * subs};

                const bool gs_dispatched = fwd_micro_dispatches_global_shutter(
                    global_shutter, perfect_pinhole, camera_model, footprint.unit_rays);
                const VisibleSplat* const safe_visible_splats =
                    (gs_dispatched == global_shutter) ? visible_splats : nullptr;

                auto launch_micro = [&](auto kernel) {
                    cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared);
                    kernel<<<micro_grid, kBandMicroThreads, 0, stream>>>(
                        C,
                        reinterpret_cast<const vec3*>(means),
                        reinterpret_cast<const vec4*>(quats),
                        reinterpret_cast<const vec3*>(scales),
                        opacities, masks, compensations, dilations,
                        image_width, image_height, tile_size, tile_width, tile_height,
                        viewmats0, viewmats1, Ks, camera_model, rs_type,
                        radial_coeffs, tangential_coeffs, thin_prism_coeffs,
                        tile_offsets, flatten_ids, renders, alphas, last_ids,
                        tiles, footprint, vis_gids);
                    LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.rasterize_band_fwd_micro");
                };

                auto dispatch_micro_vs = [&]<bool kPerfectPin, bool kCached, bool kGlobalS>() {
                    const bool use_fwd_vs =
                        (safe_visible_splats != nullptr) &&
                        (C == 1u) &&
                        !batched &&
                        (tile_size == 16u);
                    if (use_fwd_vs) {
                        const dim3 micro_vs_grid{tile_height * tile_width * subs * subs, 1u, 1u};
                        auto kernel = rasterize_band_from_world_3dgs_fwd_micro_vs_kernel<
                            kPerfectPin, kCached, kGlobalS>;
                        cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                             cudaSharedmemCarveoutMaxShared);
                        kernel<<<micro_vs_grid, kBandMicroThreads, 0, stream>>>(
                            masks, image_width, image_height, tile_size, tile_width,
                            viewmats0, viewmats1, Ks, camera_model, rs_type,
                            radial_coeffs, tangential_coeffs, thin_prism_coeffs,
                            tile_offsets, flatten_ids, renders, alphas, last_ids,
                            footprint, safe_visible_splats);
                        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.rasterize_band_fwd_micro_vs");
                        return;
                    }
                    launch_micro(rasterize_band_from_world_3dgs_fwd_micro_kernel<
                                 kPerfectPin, kMipFilter, kCached, kGlobalS>);
                };

                if (global_shutter && perfect_pinhole) {
                    dispatch_micro_vs.template operator()<true, false, true>();
                } else if (!perfect_pinhole && footprint.unit_rays != nullptr &&
                           camera_model != CameraModelType::PINHOLE &&
                           camera_model != CameraModelType::ORTHO) {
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

            const dim3 threads{tile_size, tile_size, 1u};
            const dim3 grid{C, tile_height, tile_width};
            const int64_t shmem_size =
                static_cast<int64_t>(tile_size * tile_size) *
                static_cast<int64_t>(sizeof(vec4) + sizeof(mat3));
            auto launch_tile = [&](auto kernel) {
                set_kernel_max_dynamic_smem(
                    kernel, static_cast<int>(shmem_size), "gsplat band forward");
                kernel<<<grid, threads, static_cast<size_t>(shmem_size), stream>>>(
                    C, N, n_isects,
                    reinterpret_cast<const vec3*>(means),
                    reinterpret_cast<const vec4*>(quats),
                    reinterpret_cast<const vec3*>(scales),
                    opacities, masks, compensations, dilations,
                    image_width, image_height, tile_size, tile_width, tile_height,
                    viewmats0, viewmats1, Ks, camera_model, rs_type,
                    radial_coeffs, tangential_coeffs, thin_prism_coeffs,
                    tile_offsets, flatten_ids, renders, alphas, last_ids,
                    tiles, vis_gids);
                LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.rasterize_band_fwd");
            };
            if (global_shutter && perfect_pinhole) {
                launch_tile(rasterize_band_from_world_3dgs_fwd_kernel<true, kMipFilter>);
            } else {
                launch_tile(rasterize_band_from_world_3dgs_fwd_kernel<false, kMipFilter>);
            }
        };

        if (dilations != nullptr) {
            dispatch.template operator()<true>();
        } else {
            dispatch.template operator()<false>();
        }
    }

} // namespace gsplat_lfs
