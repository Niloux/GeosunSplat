/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "grazing_surfel_kernels.hpp"
#include "core/cuda_error.hpp"
#include "kernel_stream.hpp"
#include "mask_preprocess.hpp"
#include "training/rasterization/gsplat/Cameras.cuh"
#include "training/rasterization/gsplat/Utils.cuh"

#include <cmath>

namespace geosun::splat::training::kernels {
    namespace {

        constexpr int kBlockSize = 256;

        [[nodiscard]] __device__ __forceinline__ int32_t lookup_surfel_slot(
            const uint64_t* __restrict__ table_keys,
            const int32_t* __restrict__ table_vals,
            const uint32_t table_mask,
            const int64_t ix,
            const int64_t iy,
            const int64_t iz) noexcept {
            const uint64_t key = pack_surfel_voxel_key(ix, iy, iz);
            if (key == kEmptySurfelKey || table_keys == nullptr || table_vals == nullptr)
                return -1;
            uint32_t slot = hash_surfel_key(key) & table_mask;
            for (uint32_t probe = 0; probe <= table_mask; ++probe) {
                const uint64_t k = __ldg(table_keys + slot);
                if (k == key)
                    return __ldg(table_vals + slot);
                if (k == kEmptySurfelKey)
                    return -1;
                slot = (slot + 1u) & table_mask;
            }
            return -1;
        }

        __device__ __forceinline__ void atomicMaxNonNegFloat(float* const addr, const float val) noexcept {
            if (!(val > 0.0f) || !isfinite(val))
                return;
            unsigned int* const addr_ui = reinterpret_cast<unsigned int*>(addr);
            const unsigned int val_ui = __float_as_uint(val);
            unsigned int old_ui = *addr_ui;
            while (val_ui > old_ui) {
                const unsigned int prev = atomicCAS(addr_ui, old_ui, val_ui);
                if (prev == old_ui)
                    break;
                old_ui = prev;
            }
        }

        __device__ __forceinline__ bool pixel_keeps_mask(
            const uint8_t* __restrict__ mask_u8,
            const float* __restrict__ mask_f32,
            const bool mask_is_band,
            const size_t pix_idx) noexcept {
            if (mask_f32 != nullptr) {
                const float v = mask_f32[pix_idx];
                return mask_is_band ? (v > kMaskKeepMin) : (v > 0.5f);
            }
            if (mask_u8 != nullptr) {
                const uint8_t v = mask_u8[pix_idx];
                return mask_is_band ? (v > kMaskKeepByteMin) : (v != 0u);
            }
            return true;
        }

        __device__ __forceinline__ bool depth_patch_is_smooth(
            const float* __restrict__ depth_map,
            const int width,
            const int height,
            const int px,
            const int py,
            const float center_depth,
            const float rel_tol,
            const float abs_tol) noexcept {
            if (depth_map == nullptr || px <= 0 || px + 1 >= width || py <= 0 || py + 1 >= height)
                return false;
            const float tol = rel_tol * center_depth + abs_tol;
            for (int dy = -1; dy <= 1; ++dy) {
                const int ny = py + dy;
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0)
                        continue;
                    const float dn = fabsf(depth_map[static_cast<size_t>(ny) * width + (px + dx)]);
                    if (!(dn > 0.0f) || !isfinite(dn) || fabsf(dn - center_depth) > tol)
                        return false;
                }
            }
            return true;
        }

        template <typename Model>
        __device__ __forceinline__ void update_obs_with_model(
            const Model& model,
            const size_t idx,
            const float* __restrict__ viewmat,
            const float* __restrict__ centroids,
            const float* __restrict__ normals,
            const SurfelCameraObsParams& cam,
            int32_t* __restrict__ fov_hits,
            int32_t* __restrict__ free_rejects,
            float* __restrict__ max_cos_inc) noexcept {
            const float wx = centroids[3 * idx + 0];
            const float wy = centroids[3 * idx + 1];
            const float wz = centroids[3 * idx + 2];
            const float nx_w = normals[3 * idx + 0];
            const float ny_w = normals[3 * idx + 1];
            const float nz_w = normals[3 * idx + 2];

            const float cx = viewmat[0] * wx + viewmat[1] * wy + viewmat[2] * wz + viewmat[3];
            const float cy = viewmat[4] * wx + viewmat[5] * wy + viewmat[6] * wz + viewmat[7];
            const float cz = viewmat[8] * wx + viewmat[9] * wy + viewmat[10] * wz + viewmat[11];
            const float r_len = sqrtf(cx * cx + cy * cy + cz * cz);
            if (!(r_len > 0.1f) || !isfinite(r_len))
                return;
            if (cam.camera_model == ::CameraModelType::PINHOLE && !(cz > 0.1f))
                return;

            const auto proj = model.camera_ray_to_image_point(glm::fvec3{cx, cy, cz}, 0.0f);
            if (!proj.valid_flag)
                return;

            const float tx = proj.imagePoint.x - static_cast<float>(cam.tile_x_offset);
            const float ty = proj.imagePoint.y - static_cast<float>(cam.tile_y_offset);
            if (!isfinite(tx) || !isfinite(ty) ||
                tx < 0.0f || tx >= static_cast<float>(cam.width) ||
                ty < 0.0f || ty >= static_cast<float>(cam.height)) {
                return;
            }

            const int px = min(max(static_cast<int>(floorf(tx)), 0), cam.width - 1);
            const int py = min(max(static_cast<int>(floorf(ty)), 0), cam.height - 1);
            const size_t pix_idx = static_cast<size_t>(py) * static_cast<size_t>(cam.width) +
                                   static_cast<size_t>(px);

            if (!pixel_keeps_mask(cam.mask_u8, cam.mask_f32, cam.mask_is_band, pix_idx))
                return;

            const float d_surfel = (cam.camera_model == ::CameraModelType::PINHOLE) ? cz : r_len;
            // Camera-space normal = R * n_w; view vector toward camera = -p_cam / r_len.
            const float ncx = viewmat[0] * nx_w + viewmat[1] * ny_w + viewmat[2] * nz_w;
            const float ncy = viewmat[4] * nx_w + viewmat[5] * ny_w + viewmat[6] * nz_w;
            const float ncz = viewmat[8] * nx_w + viewmat[9] * ny_w + viewmat[10] * nz_w;
            const float cos_inc = fminf(fabsf((-(cx * ncx + cy * ncy + cz * ncz)) / r_len), 1.0f);

            // 1) Unconditional rendered-depth penetration veto FIRST: if converged opaque
            // rendered geometry sees a smooth surface behind this surfel, reject immediately
            // without awarding fov_hits or max_cos_inc (prevents drifted LAS priors from
            // keeping w_trust > 0 forever).
            if (free_rejects != nullptr &&
                cam.rendered_median_depth != nullptr && cos_inc >= 0.15f &&
                (cam.rendered_alpha == nullptr || cam.rendered_alpha[pix_idx] >= 0.85f)) {
                const float d_med = cam.rendered_median_depth[pix_idx];
                if (d_med > d_surfel + fmaxf(0.18f, 0.10f * d_surfel) && isfinite(d_med) &&
                    depth_patch_is_smooth(cam.rendered_median_depth, cam.width, cam.height,
                                          px, py, d_med, 0.10f, 0.08f)) {
                    atomicAdd(free_rejects + idx, 1);
                    return;
                }
            }

            // 2) Metric prior depth observability & free-space check (when available).
            if (cam.prior_surface_depth != nullptr) {
                const float d_prior = fabsf(cam.prior_surface_depth[pix_idx]);
                if (d_prior > 0.0f && isfinite(d_prior)) {
                    const float tol_hit = fmaxf(0.08f, 0.05f * d_prior);
                    const float tol_free = fmaxf(0.12f, 0.06f * d_surfel);
                    if (fabsf(d_surfel - d_prior) <= tol_hit) {
                        atomicAdd(fov_hits + idx, 1);
                        atomicMaxNonNegFloat(max_cos_inc + idx, cos_inc);
                    } else if (d_prior > d_surfel + tol_free) {
                        if (free_rejects != nullptr && cos_inc >= 0.10f &&
                            depth_patch_is_smooth(cam.prior_surface_depth, cam.width, cam.height,
                                                  px, py, d_prior, 0.10f, 0.08f)) {
                            atomicAdd(free_rejects + idx, 1);
                        }
                    }
                }
            } else if (cam.rendered_median_depth != nullptr) {
                // Non-metric_exact frame with rendered median depth: only award visibility
                // when depth matches the rendered surface so occluded back-room surfels
                // never poison fov_hits or max_cos_inc.
                const float d_med = cam.rendered_median_depth[pix_idx];
                if (d_med > 0.0f && isfinite(d_med) &&
                    fabsf(d_surfel - d_med) <= fmaxf(0.08f, 0.05f * d_med)) {
                    atomicAdd(fov_hits + idx, 1);
                    atomicMaxNonNegFloat(max_cos_inc + idx, cos_inc);
                }
            } else {
                atomicAdd(fov_hits + idx, 1);
                atomicMaxNonNegFloat(max_cos_inc + idx, cos_inc);
            }
        }

        __global__ void update_surfel_observability_kernel(
            const size_t num_surfels,
            const float* __restrict__ centroids,
            const float* __restrict__ normals,
            const SurfelCameraObsParams cam,
            int32_t* __restrict__ fov_hits,
            int32_t* __restrict__ free_rejects,
            float* __restrict__ max_cos_inc) {
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= num_surfels || cam.viewmat == nullptr || cam.width <= 0 || cam.height <= 0)
                return;

            const uint32_t res_w = static_cast<uint32_t>(cam.full_width > 0 ? cam.full_width : cam.width);
            const uint32_t res_h = static_cast<uint32_t>(cam.full_height > 0 ? cam.full_height : cam.height);

            switch (cam.camera_model) {
            case ::CameraModelType::EQUIRECTANGULAR: {
                EquirectangularCameraModel::Parameters p{};
                p.resolution = {res_w, res_h};
                p.shutter_type = ShutterType::GLOBAL;
                const EquirectangularCameraModel model(p);
                update_obs_with_model(model, idx, cam.viewmat, centroids, normals, cam, fov_hits, free_rejects, max_cos_inc);
                break;
            }
            case ::CameraModelType::FISHEYE: {
                OpenCVFisheyeCameraModel<>::Parameters p{};
                p.resolution = {res_w, res_h};
                p.shutter_type = ShutterType::GLOBAL;
                p.focal_length = {cam.fx, cam.fy};
                p.principal_point = {cam.cx, cam.cy};
                if (cam.radial_ptr != nullptr) {
                    for (int k = 0; k < 4; ++k)
                        p.radial_coeffs[k] = cam.radial_ptr[k];
                }
                const OpenCVFisheyeCameraModel<> model(p);
                update_obs_with_model(model, idx, cam.viewmat, centroids, normals, cam, fov_hits, free_rejects, max_cos_inc);
                break;
            }
            case ::CameraModelType::THIN_PRISM_FISHEYE: {
                ThinPrismFisheyeCameraModel<>::Parameters p{};
                p.resolution = {res_w, res_h};
                p.shutter_type = ShutterType::GLOBAL;
                p.focal_length = {cam.fx, cam.fy};
                p.principal_point = {cam.cx, cam.cy};
                if (cam.radial_ptr != nullptr) {
                    for (int k = 0; k < 4; ++k)
                        p.radial_coeffs[k] = cam.radial_ptr[k];
                }
                if (cam.thin_prism_ptr != nullptr) {
                    for (int k = 0; k < 4; ++k)
                        p.thin_prism_coeffs[k] = cam.thin_prism_ptr[k];
                }
                const ThinPrismFisheyeCameraModel<> model(p);
                update_obs_with_model(model, idx, cam.viewmat, centroids, normals, cam, fov_hits, free_rejects, max_cos_inc);
                break;
            }
            default: {
                OpenCVPinholeCameraModel<>::Parameters p{};
                p.resolution = {res_w, res_h};
                p.shutter_type = ShutterType::GLOBAL;
                p.focal_length = {cam.fx, cam.fy};
                p.principal_point = {cam.cx, cam.cy};
                if (cam.radial_ptr != nullptr) {
                    for (int k = 0; k < 6; ++k)
                        p.radial_coeffs[k] = cam.radial_ptr[k];
                }
                if (cam.tangential_ptr != nullptr) {
                    for (int k = 0; k < 2; ++k)
                        p.tangential_coeffs[k] = cam.tangential_ptr[k];
                }
                const OpenCVPinholeCameraModel<> model(p);
                update_obs_with_model(model, idx, cam.viewmat, centroids, normals, cam, fov_hits, free_rejects, max_cos_inc);
                break;
            }
            }
        }

        __global__ void count_surfel_splats_kernel(
            const uint64_t* __restrict__ table_keys,
            const int32_t* __restrict__ table_vals,
            const uint32_t table_mask,
            const float voxel_size,
            const float* __restrict__ centroids,
            const float* __restrict__ normals,
            const size_t num_splats,
            const float* __restrict__ means,
            const float* __restrict__ opacity_raw,
            const bool* __restrict__ deleted_mask,
            int32_t* __restrict__ live_counts) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_splats)
                return;
            if (deleted_mask != nullptr && deleted_mask[i])
                return;
            const float op = 1.0f / (1.0f + expf(-opacity_raw[i]));
            if (!(op >= 0.05f))
                return;

            const float inv_v = 1.0f / voxel_size;
            const float mx = means[3 * i + 0];
            const float my = means[3 * i + 1];
            const float mz = means[3 * i + 2];
            const int64_t ix = static_cast<int64_t>(floorf(mx * inv_v));
            const int64_t iy = static_cast<int64_t>(floorf(my * inv_v));
            const int64_t iz = static_cast<int64_t>(floorf(mz * inv_v));
            const int32_t slot = lookup_surfel_slot(table_keys, table_vals, table_mask, ix, iy, iz);
            if (slot < 0)
                return;

            const float dx = mx - centroids[3 * slot + 0];
            const float dy = my - centroids[3 * slot + 1];
            const float dz = mz - centroids[3 * slot + 2];
            const float d_perp = dx * normals[3 * slot + 0] +
                                 dy * normals[3 * slot + 1] +
                                 dz * normals[3 * slot + 2];
            if (fabsf(d_perp) < 0.10f) {
                atomicAdd(live_counts + slot, 1);
            }
        }

        __global__ void __launch_bounds__(kBlockSize, 5) apply_grazing_surfel_reg_kernel(
            const GrazingSurfelRegParams params, const float op_logit_min) {
            const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const size_t count = (params.vis_gids != nullptr) ? params.work_n : params.num_splats;
            if (tid >= count || !(params.ramp > 0.0f) || !(params.inv_pixels > 0.0f))
                return;

            const size_t g = (params.vis_gids != nullptr)
                                 ? static_cast<size_t>(__ldg(params.vis_gids + tid))
                                 : tid;
            if (g >= params.num_splats)
                return;
            if (params.deleted_mask != nullptr && __ldg(reinterpret_cast<const uint8_t*>(params.deleted_mask) + g) != 0u)
                return;
            if (params.blend_peak != nullptr && !(__ldg(params.blend_peak + g) > 0.0f))
                return;

            const float raw_op = __ldg(params.opacity_raw + g);
            if (!(raw_op > op_logit_min))
                return;

            const float V = params.voxel_size;
            const float inv_V = 1.0f / V;
            const float mx = __ldg(params.means + 3 * g + 0);
            const float my = __ldg(params.means + 3 * g + 1);
            const float mz = __ldg(params.means + 3 * g + 2);

            // 2x2x2 dual-grid lookup avoids seams along voxel boundaries.
            const int64_t bx = static_cast<int64_t>(floorf(mx * inv_V - 0.5f));
            const int64_t by = static_cast<int64_t>(floorf(my * inv_V - 0.5f));
            const int64_t bz = static_cast<int64_t>(floorf(mz * inv_V - 0.5f));

            int32_t best_s = -1;
            float best_abs_dp = 0.10f;
            float best_dp = 0.0f;
            float best_nx = 0.0f, best_ny = 0.0f, best_nz = 0.0f;
            const float max_tang = 0.75f * V;
            const float max_tang_sq = max_tang * max_tang;

            for (int dz = 0; dz <= 1; ++dz) {
                for (int dy = 0; dy <= 1; ++dy) {
                    for (int dx = 0; dx <= 1; ++dx) {
                        const int32_t s = lookup_surfel_slot(
                            params.table_keys, params.table_vals, params.table_mask,
                            bx + dx, by + dy, bz + dz);
                        if (s < 0)
                            continue;
                        const float vx = mx - __ldg(params.centroids + 3 * s + 0);
                        const float vy = my - __ldg(params.centroids + 3 * s + 1);
                        const float vz = mz - __ldg(params.centroids + 3 * s + 2);
                        const float nx = __ldg(params.normals + 3 * s + 0);
                        const float ny = __ldg(params.normals + 3 * s + 1);
                        const float nz = __ldg(params.normals + 3 * s + 2);
                        const float dp = vx * nx + vy * ny + vz * nz;
                        const float abs_dp = fabsf(dp);
                        if (!(abs_dp < best_abs_dp))
                            continue;
                        const float tx = vx - dp * nx;
                        const float ty = vy - dp * ny;
                        const float tz = vz - dp * nz;
                        if (tx * tx + ty * ty + tz * tz < max_tang_sq) {
                            best_s = s;
                            best_abs_dp = abs_dp;
                            best_dp = dp;
                            best_nx = nx;
                            best_ny = ny;
                            best_nz = nz;
                        }
                    }
                }
            }
            if (best_s < 0)
                return;
            if (__ldg(params.fov_hits + best_s) <= 0)
                return;

            const float op = 1.0f / (1.0f + expf(-raw_op));

            const float cos_inc = params.max_cos_inc[best_s];
            const float denom_cos = fmaxf(params.cos_hi - params.cos_lo, 1.0e-4f);
            const float t_g = fminf(fmaxf((params.cos_hi - cos_inc) / denom_cos, 0.0f), 1.0f);
            const float w_graze = t_g * t_g * (3.0f - 2.0f * t_g);
            const float w_thick_eff = fmaxf(w_graze, params.front_thick_scale);
            if (!(w_graze > 0.0f) && !(w_thick_eff > 0.0f))
                return;

            float w_trust = 1.0f;
            if (params.free_rejects != nullptr) {
                w_trust = compute_surfel_trust_weight(
                    params.fov_hits[best_s], params.free_rejects[best_s]);
                if (!(w_trust > 0.0f))
                    return;
            }

            const float dp_scaled = best_dp / 0.04f;
            const float w_plane_gate = expf(-0.5f * dp_scaled * dp_scaled);
            const float w_base = params.ramp * w_trust * w_plane_gate * params.inv_pixels;
            const float w_graze_gate = w_base * w_graze;
            const float w_thick_gate = w_base * w_thick_eff;
            if (!(w_graze_gate > 0.0f) && !(w_thick_gate > 0.0f))
                return;

            const float* const q_raw = params.quats + 4 * g;
            const gsplat_lfs::vec4 quat(q_raw[0], q_raw[1], q_raw[2], q_raw[3]);
            const gsplat_lfs::mat3 R = gsplat_lfs::quat_to_rotmat(quat);
            const gsplat_lfs::vec3 n_v(best_nx, best_ny, best_nz);

            float s_arr[3];
            float s2[3];
            float u[3];
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                const float ls = fminf(fmaxf(params.log_scales[3 * g + k], -12.0f), 2.0f);
                s_arr[k] = expf(ls);
                s2[k] = s_arr[k] * s_arr[k];
                u[k] = glm::dot(R[k], n_v);
            }

            float d_log_s[3] = {0.0f, 0.0f, 0.0f};
            gsplat_lfs::mat3 gR(0.0f);
            const float s_max = fmaxf(fmaxf(s_arr[0], s_arr[1]), s_arr[2]);
            const bool allow_cov_op = (s_max <= params.giant_s_max);

            // 1) Normal-axis thickness regularization with C1 floor (prevents Adam from crushing s_min).
            if (params.w_thick > 0.0f && w_thick_gate > 0.0f) {
                const float sigma_n2 = s2[0] * u[0] * u[0] + s2[1] * u[1] * u[1] + s2[2] * u[2] * u[2];
                const float sigma_n = sqrtf(fmaxf(sigma_n2, 0.0f));
                if (sigma_n > params.sigma_n_floor) {
                    const float excess = sigma_n - params.sigma_n_floor;
                    const float denom_n = params.tau_n * params.tau_n + excess * excess;
                    const float g_sn2 = (w_thick_gate * params.w_thick * excess) / (2.0f * sigma_n * denom_n);
#pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        d_log_s[k] += 2.0f * g_sn2 * s2[k] * u[k] * u[k];
                        gR[k] = (2.0f * g_sn2 * s2[k] * u[k]) * n_v;
                    }
                }
            }

            // 2) In-plane minor tangential radius floor: prevents 1D needle collapse without inflating giants.
            if (params.w_cov > 0.0f && w_graze_gate > 0.0f && allow_cov_op) {
                const float max_n = fmaxf(fmaxf(fabsf(best_nx), fabsf(best_ny)), fabsf(best_nz));
                const float area_v = (V * V) / fmaxf(max_n, 0.5f);
                const int cnt = max(params.live_counts != nullptr ? params.live_counts[best_s] : 1, 1);
                const float h_eff = sqrtf(area_v / static_cast<float>(cnt));
                const float r_cov = fminf(fmaxf(0.50f * h_eff, params.r_cov_min), params.r_cov_max);

                const float T_p = s2[0] * (1.0f - u[0] * u[0]) +
                                  s2[1] * (1.0f - u[1] * u[1]) +
                                  s2[2] * (1.0f - u[2] * u[2]);
                const float D_p = s2[1] * s2[2] * u[0] * u[0] +
                                  s2[0] * s2[2] * u[1] * u[1] +
                                  s2[0] * s2[1] * u[2] * u[2];
                const float eps = 1.0e-4f * fmaxf(T_p, 1.0e-8f);
                const float disc = fmaxf(0.0f, T_p * T_p - 4.0f * D_p);
                const float delta = sqrtf(disc + eps * eps);
                const float b_perp2 = (2.0f * D_p) / fmaxf(T_p + delta, 1.0e-12f);

                if (b_perp2 > 1.0e-12f && b_perp2 < r_cov * r_cov) {
                    const float gap = fminf(logf(r_cov) - 0.5f * logf(b_perp2), 2.5f);
                    const float dT[3] = {1.0f - u[0] * u[0], 1.0f - u[1] * u[1], 1.0f - u[2] * u[2]};
                    const float dD[3] = {
                        s2[1] * u[2] * u[2] + s2[2] * u[1] * u[1],
                        s2[0] * u[2] * u[2] + s2[2] * u[0] * u[0],
                        s2[0] * u[1] * u[1] + s2[1] * u[0] * u[0],
                    };
#pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        const float db2_ds2 = 0.5f * dT[k] - (T_p * dT[k] - 2.0f * dD[k]) / (2.0f * delta);
                        const float dlogb_dlogs = fmaxf(0.0f, (s2[k] / b_perp2) * db2_ds2);
                        d_log_s[k] += -(w_graze_gate * params.w_cov) * gap * dlogb_dlogs;
                    }
                }
            }

            if (params.scales_grad != nullptr) {
#pragma unroll
                for (int k = 0; k < 3; ++k) {
                    if (d_log_s[k] != 0.0f) {
                        params.scales_grad[3 * g + k] += d_log_s[k];
                    }
                }
            }

            if (params.quats_grad != nullptr && params.w_thick > 0.0f && w_thick_gate > 0.0f) {
                gsplat_lfs::vec4 gq(0.0f);
                gsplat_lfs::quat_to_rotmat_vjp(quat, gR, gq);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if (gq[k] != 0.0f) {
                        params.quats_grad[4 * g + k] += gq[k];
                    }
                }
            }

            // 3) One-sided opacity floor for live non-giant surface splats starved by grazing view angles.
            if (params.opacity_grad != nullptr && params.w_op > 0.0f && w_graze_gate > 0.0f && allow_cov_op &&
                op < params.op_floor) {
                params.opacity_grad[g] +=
                    -(w_graze_gate * params.w_op) * (params.op_floor - op) * op * (1.0f - op);
            }

            // 4) Deadband plane tether (keeps flattened splats aligned within 15mm of LAS surfel plane).
            if (params.means_grad != nullptr && params.w_plane > 0.0f && w_graze_gate > 0.0f && best_abs_dp > params.plane_deadband) {
                const float err = copysignf(best_abs_dp - params.plane_deadband, best_dp);
                const float coef = (w_graze_gate * params.w_plane) * err;
                params.means_grad[3 * g + 0] += coef * best_nx;
                params.means_grad[3 * g + 1] += coef * best_ny;
                params.means_grad[3 * g + 2] += coef * best_nz;
            }
        }

    } // namespace

    void launch_update_surfel_observability(
        const size_t num_surfels,
        const float* centroids,
        const float* normals,
        const SurfelCameraObsParams& cam,
        int32_t* fov_hits,
        int32_t* free_rejects,
        float* max_cos_inc,
        cudaStream_t stream) {
        if (num_surfels == 0 || centroids == nullptr || normals == nullptr ||
            fov_hits == nullptr || max_cos_inc == nullptr || cam.viewmat == nullptr ||
            cam.width <= 0 || cam.height <= 0) {
            return;
        }
        stream = resolve_stream(stream);
        const int blocks = static_cast<int>((num_surfels + kBlockSize - 1) / kBlockSize);
        update_surfel_observability_kernel<<<blocks, kBlockSize, 0, stream>>>(
            num_surfels, centroids, normals, cam, fov_hits, free_rejects, max_cos_inc);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grazing_surfel.update_observability");
    }

    void launch_count_surfel_splats(
        const size_t num_surfels,
        const uint64_t* table_keys,
        const int32_t* table_vals,
        const uint32_t table_mask,
        const float voxel_size,
        const float* centroids,
        const float* normals,
        const size_t num_splats,
        const float* means,
        const float* opacity_raw,
        const bool* deleted_mask,
        int32_t* live_counts,
        cudaStream_t stream) {
        if (num_surfels == 0 || live_counts == nullptr)
            return;
        stream = resolve_stream(stream);
        LFS_CUDA_CHECK(cudaMemsetAsync(live_counts, 0, num_surfels * sizeof(int32_t), stream));
        if (num_splats == 0 || table_keys == nullptr || table_vals == nullptr ||
            centroids == nullptr || normals == nullptr || means == nullptr || opacity_raw == nullptr) {
            return;
        }
        const int blocks = static_cast<int>((num_splats + kBlockSize - 1) / kBlockSize);
        count_surfel_splats_kernel<<<blocks, kBlockSize, 0, stream>>>(
            table_keys, table_vals, table_mask, voxel_size, centroids, normals,
            num_splats, means, opacity_raw, deleted_mask, live_counts);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grazing_surfel.count_splats");
    }

    void launch_apply_grazing_surfel_regularization(
        const GrazingSurfelRegParams& params,
        cudaStream_t stream) {
        const size_t count = (params.vis_gids != nullptr) ? params.work_n : params.num_splats;
        if (count == 0 || params.num_splats == 0 || !(params.ramp > 0.0f) || !(params.inv_pixels > 0.0f) ||
            params.table_keys == nullptr || params.table_vals == nullptr ||
            params.centroids == nullptr || params.normals == nullptr ||
            params.fov_hits == nullptr || params.max_cos_inc == nullptr ||
            params.means == nullptr || params.quats == nullptr ||
            params.log_scales == nullptr || params.opacity_raw == nullptr) {
            return;
        }
        stream = resolve_stream(stream);
        const float op_logit_min =
            (params.op_min_active <= 0.0f)
                ? -INFINITY
                : ((params.op_min_active >= 1.0f)
                       ? INFINITY
                       : std::log(params.op_min_active / (1.0f - params.op_min_active)));
        const int blocks = static_cast<int>((count + kBlockSize - 1) / kBlockSize);
        apply_grazing_surfel_reg_kernel<<<blocks, kBlockSize, 0, stream>>>(params, op_logit_min);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grazing_surfel.apply_regularization");
    }

} // namespace geosun::splat::training::kernels
