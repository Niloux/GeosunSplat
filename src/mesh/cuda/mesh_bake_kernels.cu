/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/cuda/mesh_bake_kernels.hpp"

#include "core/cuda_error.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace geosun::splat::mesh::cuda {

    namespace {

        constexpr std::uint32_t kBlock1D = 256u;
        constexpr int kMaxFaceSamples = 7;

        inline std::uint32_t div_up_u32(const std::uint64_t n, const std::uint32_t block) noexcept {
            return static_cast<std::uint32_t>((n + block - 1u) / block);
        }

        // Shared depth tolerance between face_score_kernel and mesh_bake_accumulate_kernel.
        __device__ __forceinline__ float bake_depth_tolerance(
            const float range,
            const float nu,
            const float base_tol,
            const float rel_tol) noexcept {
            const float pixel_tol = (nu > 1e-4f && isfinite(nu)) ? (2.0f / nu) : 0.0f;
            return fmaxf(fmaxf(base_tol, rel_tol * range), pixel_tol);
        }

        __device__ __forceinline__ glm::fvec3 camera_center_from_viewmat(
            const std::array<float, 16>& m) noexcept {
            // Row-major world-to-camera matrix: c = -R^T * t.
            const float tx = m[3];
            const float ty = m[7];
            const float tz = m[11];
            return glm::fvec3(
                -(m[0] * tx + m[4] * ty + m[8] * tz),
                -(m[1] * tx + m[5] * ty + m[9] * tz),
                -(m[2] * tx + m[6] * ty + m[10] * tz));
        }

        __device__ __forceinline__ glm::fvec3 extract_view_camera_center(
            const MeshCameraView& view) noexcept {
            const glm::fvec3 c0 = camera_center_from_viewmat(view.viewmat0);
            if (!view.has_rolling_shutter) {
                return c0;
            }
            const glm::fvec3 c1 = camera_center_from_viewmat(view.viewmat1);
            return 0.5f * (c0 + c1);
        }

        __device__ __forceinline__ bool is_keep_pixel(
            const std::uint8_t* __restrict__ mask_hw,
            const std::size_t pix) noexcept {
            return mask_hw == nullptr ||
                   static_cast<MaskPixelClass>(mask_hw[pix]) == MaskPixelClass::Keep;
        }

        __device__ __forceinline__ float edge_vignette_weight(
            const float u,
            const float v,
            const int width,
            const int height,
            const float vignette_px,
            const float min_floor) noexcept {
            if (!(vignette_px > 0.0f)) {
                return 1.0f;
            }
            const float min_edge = fminf(
                fminf(u, static_cast<float>(width) - u),
                fminf(v, static_cast<float>(height) - v));
            return fminf(fmaxf(min_edge / vignette_px, min_floor), 1.0f);
        }

        __device__ __forceinline__ glm::fvec3 read_chw_rgb(
            const float* __restrict__ chw,
            const std::size_t plane,
            const std::size_t pix) noexcept {
            return glm::fvec3(chw[pix], chw[plane + pix], chw[2u * plane + pix]);
        }

        __device__ __forceinline__ void write_chw_rgb(
            float* __restrict__ chw,
            const std::size_t plane,
            const std::size_t pix,
            const glm::fvec3& rgb) noexcept {
            chw[pix] = rgb.x;
            chw[plane + pix] = rgb.y;
            chw[2u * plane + pix] = rgb.z;
        }

        // Joint depth-aware masked bilinear sample for a pair of CHW images sharing identical
        // depth/mask grids (e.g. downsampled photo_low & splat_low). Returns true when at least
        // one depth-consistent Keep tap contributed; otherwise leaves outputs untouched.
        __device__ __forceinline__ bool sample_dual_chw_masked_bilinear_checked(
            const float* __restrict__ chw_a,
            const float* __restrict__ chw_b,
            const float* __restrict__ depth_hw,
            const std::uint8_t* __restrict__ mask_hw,
            const int width,
            const int height,
            const float u,
            const float v,
            const float ref_depth,
            const float depth_tol,
            glm::fvec3& out_a,
            glm::fvec3& out_b) noexcept {
            const std::size_t w = static_cast<std::size_t>(width);
            const std::size_t plane = w * static_cast<std::size_t>(height);

            const float fx_pos = u - 0.5f;
            const float fy_pos = v - 0.5f;
            const int x0 = static_cast<int>(floorf(fx_pos));
            const int y0 = static_cast<int>(floorf(fy_pos));
            const float fx = fx_pos - static_cast<float>(x0);
            const float fy = fy_pos - static_cast<float>(y0);

            const int xs[2] = {x0, x0 + 1};
            const int ys[2] = {y0, y0 + 1};
            const float wx[2] = {1.0f - fx, fx};
            const float wy[2] = {1.0f - fy, fy};

            glm::fvec3 acc_a(0.0f);
            glm::fvec3 acc_b(0.0f);
            float wsum = 0.0f;

#pragma unroll
            for (int dy = 0; dy < 2; ++dy) {
                const int cy = ys[dy];
                if (cy < 0 || cy >= height) {
                    continue;
                }
#pragma unroll
                for (int dx = 0; dx < 2; ++dx) {
                    const int cx = xs[dx];
                    if (cx < 0 || cx >= width) {
                        continue;
                    }
                    const float wt = wx[dx] * wy[dy];
                    if (!(wt > 0.0f)) {
                        continue;
                    }
                    const std::size_t pix = static_cast<std::size_t>(cy) * w + static_cast<std::size_t>(cx);
                    if (!is_keep_pixel(mask_hw, pix)) {
                        continue;
                    }
                    if (depth_hw != nullptr) {
                        const float dq = depth_hw[pix];
                        if (!(dq > 0.0f) || !isfinite(dq) || fabsf(dq - ref_depth) > depth_tol) {
                            continue;
                        }
                    }
                    acc_a += wt * read_chw_rgb(chw_a, plane, pix);
                    acc_b += wt * read_chw_rgb(chw_b, plane, pix);
                    wsum += wt;
                }
            }

            if (wsum > 0.0f) {
                const float inv_w = 1.0f / wsum;
                out_a = acc_a * inv_w;
                out_b = acc_b * inv_w;
                return true;
            }
            return false;
        }

        __global__ void rgb_u8_hwc_srgb_to_linear_chw_kernel(
            const std::uint8_t* __restrict__ src_hwc_u8,
            const std::uint64_t num_pixels,
            const int src_channels,
            float* __restrict__ dst_chw_lin) {
            const std::uint64_t pix =
                static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (pix >= num_pixels) {
                return;
            }
            const std::size_t base = static_cast<std::size_t>(pix) * static_cast<std::size_t>(src_channels);
            constexpr float kInv255 = 1.0f / 255.0f;
            float r = 0.0f;
            float g = 0.0f;
            float b = 0.0f;
            if (src_channels == 1) {
                const float l = srgb_to_linear_channel(static_cast<float>(src_hwc_u8[base]) * kInv255);
                r = g = b = l;
            } else {
                r = srgb_to_linear_channel(static_cast<float>(src_hwc_u8[base + 0u]) * kInv255);
                g = srgb_to_linear_channel(static_cast<float>(src_hwc_u8[base + 1u]) * kInv255);
                b = srgb_to_linear_channel(static_cast<float>(src_hwc_u8[base + 2u]) * kInv255);
            }
            const std::size_t plane = static_cast<std::size_t>(num_pixels);
            dst_chw_lin[pix] = r;
            dst_chw_lin[plane + pix] = g;
            dst_chw_lin[2u * plane + pix] = b;
        }

        __global__ void rgb_f32_chw_srgb_to_linear_chw_kernel(
            const float* __restrict__ src_chw_srgb,
            const std::uint64_t num_pixels,
            float* __restrict__ dst_chw_lin) {
            const std::uint64_t pix =
                static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (pix >= num_pixels) {
                return;
            }
            const std::size_t plane = static_cast<std::size_t>(num_pixels);
            dst_chw_lin[pix] = srgb_to_linear_channel(src_chw_srgb[pix]);
            dst_chw_lin[plane + pix] = srgb_to_linear_channel(src_chw_srgb[plane + pix]);
            dst_chw_lin[2u * plane + pix] = srgb_to_linear_channel(src_chw_srgb[2u * plane + pix]);
        }

        template <bool kHorizontal>
        __global__ void bilateral_low_pass_1d_kernel(
            const float* __restrict__ src_chw,
            const float* __restrict__ median_depth_hw,
            const std::uint8_t* __restrict__ mask_hw,
            const int width,
            const int height,
            const int radius,
            const float inv_2_sigma_s2,
            const float depth_rel_sigma,
            const float min_depth_sigma,
            const float depth_hard_cutoff_sigmas,
            float* __restrict__ dst_chw) {
            const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (x >= width || y >= height) {
                return;
            }
            const std::size_t w = static_cast<std::size_t>(width);
            const std::size_t plane = w * static_cast<std::size_t>(height);
            const std::size_t p = static_cast<std::size_t>(y) * w + static_cast<std::size_t>(x);

            if (!is_keep_pixel(mask_hw, p)) {
                write_chw_rgb(dst_chw, plane, p, glm::fvec3(0.0f));
                return;
            }
            const float d_p = (median_depth_hw != nullptr) ? median_depth_hw[p] : 1.0f;
            if (!(d_p > 0.0f) || !isfinite(d_p)) {
                write_chw_rgb(dst_chw, plane, p, glm::fvec3(0.0f));
                return;
            }

            if (radius <= 0) {
                write_chw_rgb(dst_chw, plane, p, read_chw_rgb(src_chw, plane, p));
                return;
            }

            const float sigma_d = fmaxf(depth_rel_sigma * d_p, min_depth_sigma);
            const float inv_2_sigma_d2 = 0.5f / (sigma_d * sigma_d);
            const float max_dd = depth_hard_cutoff_sigmas * sigma_d;

            glm::fvec3 sum_rgb(0.0f);
            float sum_w = 0.0f;

            for (int offset = -radius; offset <= radius; ++offset) {
                const int qx = kHorizontal ? (x + offset) : x;
                const int qy = kHorizontal ? y : (y + offset);
                if (qx < 0 || qx >= width || qy < 0 || qy >= height) {
                    continue;
                }
                const std::size_t q =
                    static_cast<std::size_t>(qy) * w + static_cast<std::size_t>(qx);
                if (!is_keep_pixel(mask_hw, q)) {
                    continue;
                }
                const float d_q = (median_depth_hw != nullptr) ? median_depth_hw[q] : 1.0f;
                if (!(d_q > 0.0f) || !isfinite(d_q)) {
                    continue;
                }
                const float dd = fabsf(d_q - d_p);
                if (dd > max_dd) {
                    continue;
                }
                const float dist2 = static_cast<float>(offset * offset);
                const float wt = expf(-dist2 * inv_2_sigma_s2 - (dd * dd) * inv_2_sigma_d2);
                sum_rgb += wt * read_chw_rgb(src_chw, plane, q);
                sum_w += wt;
            }

            if (sum_w > 0.0f) {
                write_chw_rgb(dst_chw, plane, p, sum_rgb * (1.0f / sum_w));
            } else {
                write_chw_rgb(dst_chw, plane, p, glm::fvec3(0.0f));
            }
        }

        // Depth-consistent integer block downsample (scale in [2, 4]) producing coarse photo/splat
        // linear RGB, depth, and Keep mask without mixing across foreground/background depth jumps.
        __global__ void downsample_dual_depth_consistent_kernel(
            const float* __restrict__ photo_chw,
            const float* __restrict__ splat_chw,
            const float* __restrict__ depth_hw,
            const std::uint8_t* __restrict__ mask_hw,
            const int width,
            const int height,
            const int low_w,
            const int low_h,
            const int scale,
            const float depth_rel_sigma,
            const float min_depth_sigma,
            const float depth_hard_cutoff_sigmas,
            float* __restrict__ ds_photo_chw,
            float* __restrict__ ds_splat_chw,
            float* __restrict__ ds_depth_hw,
            std::uint8_t* __restrict__ ds_mask_hw) {
            const int lx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int ly = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (lx >= low_w || ly >= low_h) {
                return;
            }
            const std::size_t lw = static_cast<std::size_t>(low_w);
            const std::size_t lplane = lw * static_cast<std::size_t>(low_h);
            const std::size_t lp = static_cast<std::size_t>(ly) * lw + static_cast<std::size_t>(lx);

            const std::size_t w = static_cast<std::size_t>(width);
            const std::size_t plane = w * static_cast<std::size_t>(height);

            const int x0 = lx * scale;
            const int y0 = ly * scale;
            const int x1 = min(x0 + scale, width);
            const int y1 = min(y0 + scale, height);

            float valid_d[16];
            int n_valid = 0;
            for (int y = y0; y < y1; ++y) {
                const std::size_t row = static_cast<std::size_t>(y) * w;
                for (int x = x0; x < x1; ++x) {
                    const std::size_t pix = row + static_cast<std::size_t>(x);
                    if (!is_keep_pixel(mask_hw, pix)) {
                        continue;
                    }
                    const float d = (depth_hw != nullptr) ? depth_hw[pix] : 1.0f;
                    if (!(d > 0.0f) || !isfinite(d)) {
                        continue;
                    }
                    if (n_valid < 16) {
                        valid_d[n_valid++] = d;
                    }
                }
            }

            if (n_valid == 0) {
                write_chw_rgb(ds_photo_chw, lplane, lp, glm::fvec3(0.0f));
                write_chw_rgb(ds_splat_chw, lplane, lp, glm::fvec3(0.0f));
                ds_depth_hw[lp] = 0.0f;
                ds_mask_hw[lp] = static_cast<std::uint8_t>(MaskPixelClass::Ignore);
                return;
            }

            // Tiny in-register insertion sort to find median valid Keep depth.
            for (int i = 1; i < n_valid; ++i) {
                const float key = valid_d[i];
                int j = i - 1;
                while (j >= 0 && valid_d[j] > key) {
                    valid_d[j + 1] = valid_d[j];
                    --j;
                }
                valid_d[j + 1] = key;
            }
            const float d_med = valid_d[n_valid / 2];
            const float sigma_d = fmaxf(depth_rel_sigma * d_med, min_depth_sigma);
            const float max_dd = depth_hard_cutoff_sigmas * sigma_d;

            glm::fvec3 sum_photo(0.0f);
            glm::fvec3 sum_splat(0.0f);
            float sum_d = 0.0f;
            int cnt = 0;
            for (int y = y0; y < y1; ++y) {
                const std::size_t row = static_cast<std::size_t>(y) * w;
                for (int x = x0; x < x1; ++x) {
                    const std::size_t pix = row + static_cast<std::size_t>(x);
                    if (!is_keep_pixel(mask_hw, pix)) {
                        continue;
                    }
                    const float d = (depth_hw != nullptr) ? depth_hw[pix] : 1.0f;
                    if (!(d > 0.0f) || !isfinite(d)) {
                        continue;
                    }
                    if (fabsf(d - d_med) > max_dd) {
                        continue;
                    }
                    sum_photo += read_chw_rgb(photo_chw, plane, pix);
                    sum_splat += read_chw_rgb(splat_chw, plane, pix);
                    sum_d += d;
                    ++cnt;
                }
            }

            if (cnt > 0) {
                const float inv_c = 1.0f / static_cast<float>(cnt);
                write_chw_rgb(ds_photo_chw, lplane, lp, sum_photo * inv_c);
                write_chw_rgb(ds_splat_chw, lplane, lp, sum_splat * inv_c);
                ds_depth_hw[lp] = sum_d * inv_c;
                ds_mask_hw[lp] = static_cast<std::uint8_t>(MaskPixelClass::Keep);
            } else {
                write_chw_rgb(ds_photo_chw, lplane, lp, glm::fvec3(0.0f));
                write_chw_rgb(ds_splat_chw, lplane, lp, glm::fvec3(0.0f));
                ds_depth_hw[lp] = 0.0f;
                ds_mask_hw[lp] = static_cast<std::uint8_t>(MaskPixelClass::Ignore);
            }
        }

        // Fused 1D separable depth-aware bilateral pass computing the spatial+depth weight ONCE
        // and applying it identically to both photo and splat channels.
        template <bool kHorizontal>
        __global__ void bilateral_low_pass_dual_1d_kernel(
            const float* __restrict__ src_photo_chw,
            const float* __restrict__ src_splat_chw,
            const float* __restrict__ depth_hw,
            const std::uint8_t* __restrict__ mask_hw,
            const int width,
            const int height,
            const int radius,
            const float inv_2_sigma_s2,
            const float depth_rel_sigma,
            const float min_depth_sigma,
            const float depth_hard_cutoff_sigmas,
            float* __restrict__ dst_photo_chw,
            float* __restrict__ dst_splat_chw) {
            const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
            if (x >= width || y >= height) {
                return;
            }
            const std::size_t w = static_cast<std::size_t>(width);
            const std::size_t plane = w * static_cast<std::size_t>(height);
            const std::size_t p = static_cast<std::size_t>(y) * w + static_cast<std::size_t>(x);

            if (!is_keep_pixel(mask_hw, p)) {
                write_chw_rgb(dst_photo_chw, plane, p, glm::fvec3(0.0f));
                write_chw_rgb(dst_splat_chw, plane, p, glm::fvec3(0.0f));
                return;
            }
            const float d_p = (depth_hw != nullptr) ? depth_hw[p] : 1.0f;
            if (!(d_p > 0.0f) || !isfinite(d_p)) {
                write_chw_rgb(dst_photo_chw, plane, p, glm::fvec3(0.0f));
                write_chw_rgb(dst_splat_chw, plane, p, glm::fvec3(0.0f));
                return;
            }
            if (radius <= 0) {
                write_chw_rgb(dst_photo_chw, plane, p, read_chw_rgb(src_photo_chw, plane, p));
                write_chw_rgb(dst_splat_chw, plane, p, read_chw_rgb(src_splat_chw, plane, p));
                return;
            }

            const float sigma_d = fmaxf(depth_rel_sigma * d_p, min_depth_sigma);
            const float inv_2_sigma_d2 = 0.5f / (sigma_d * sigma_d);
            const float max_dd = depth_hard_cutoff_sigmas * sigma_d;

            glm::fvec3 sum_photo(0.0f);
            glm::fvec3 sum_splat(0.0f);
            float sum_w = 0.0f;

            for (int offset = -radius; offset <= radius; ++offset) {
                const int qx = kHorizontal ? (x + offset) : x;
                const int qy = kHorizontal ? y : (y + offset);
                if (qx < 0 || qx >= width || qy < 0 || qy >= height) {
                    continue;
                }
                const std::size_t q =
                    static_cast<std::size_t>(qy) * w + static_cast<std::size_t>(qx);
                if (!is_keep_pixel(mask_hw, q)) {
                    continue;
                }
                const float d_q = (depth_hw != nullptr) ? depth_hw[q] : 1.0f;
                if (!(d_q > 0.0f) || !isfinite(d_q)) {
                    continue;
                }
                const float dd = fabsf(d_q - d_p);
                if (dd > max_dd) {
                    continue;
                }
                const float dist2 = static_cast<float>(offset * offset);
                const float wt = expf(-dist2 * inv_2_sigma_s2 - (dd * dd) * inv_2_sigma_d2);
                sum_photo += wt * read_chw_rgb(src_photo_chw, plane, q);
                sum_splat += wt * read_chw_rgb(src_splat_chw, plane, q);
                sum_w += wt;
            }

            if (sum_w > 0.0f) {
                const float inv_w = 1.0f / sum_w;
                write_chw_rgb(dst_photo_chw, plane, p, sum_photo * inv_w);
                write_chw_rgb(dst_splat_chw, plane, p, sum_splat * inv_w);
            } else {
                write_chw_rgb(dst_photo_chw, plane, p, glm::fvec3(0.0f));
                write_chw_rgb(dst_splat_chw, plane, p, glm::fvec3(0.0f));
            }
        }

        __global__ void score_mesh_faces_view_kernel(
            const BakeFaceData* __restrict__ faces,
            const std::uint64_t num_faces,
            const MeshCameraView view,
            const std::int32_t view_index,
            const float* __restrict__ median_depth_hw,
            const std::uint8_t* __restrict__ mask_hw,
            const FaceScoreParams params,
            float* __restrict__ best_score,
            std::int32_t* __restrict__ best_view,
            std::uint32_t* __restrict__ visible_view_count,
            std::uint8_t* __restrict__ out_any_visible) {
            const std::uint64_t f =
                static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (f >= num_faces) {
                return;
            }

            const BakeFaceData fd = faces[f];
            const glm::fvec3 v0(fd.v0x, fd.v0y, fd.v0z);
            const glm::fvec3 v1(fd.v1x, fd.v1y, fd.v1z);
            const glm::fvec3 v2(fd.v2x, fd.v2y, fd.v2z);
            const glm::fvec3 n_raw = glm::cross(v1 - v0, v2 - v0);
            const float n_len2 = glm::dot(n_raw, n_raw);
            if (!(n_len2 > 1e-18f) || !isfinite(n_len2)) {
                return;
            }
            const glm::fvec3 fn = n_raw * rsqrtf(n_len2);
            const glm::fvec3 cam_center = extract_view_camera_center(view);

            // Fixed deterministic interior barycentric pattern (at most 7 samples; no grid==3 overflow).
            constexpr float kBary[kMaxFaceSamples][3] = {
                {1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f},
                {0.80f, 0.10f, 0.10f},
                {0.10f, 0.80f, 0.10f},
                {0.10f, 0.10f, 0.80f},
                {0.45f, 0.45f, 0.10f},
                {0.10f, 0.45f, 0.45f},
                {0.45f, 0.10f, 0.45f},
            };
            const int budget = max(1, min(kMaxFaceSamples, params.sample_budget));
            const std::size_t w = static_cast<std::size_t>(view.width);

            float score_sum = 0.0f;
            int accepted = 0;
            bool any_bake_candidate = false;

            for (int s = 0; s < budget; ++s) {
                const glm::fvec3 p = kBary[s][0] * v0 + kBary[s][1] * v1 + kBary[s][2] * v2;
                const glm::fvec3 to_cam = cam_center - p;
                const float dist2 = glm::dot(to_cam, to_cam);
                if (!(dist2 > 1e-12f) || !isfinite(dist2)) {
                    continue;
                }
                const float cosine = glm::dot(fn, to_cam * rsqrtf(dist2));
                if (!(cosine > params.min_cosine)) {
                    continue;
                }

                const ProjectedPixel proj = project_world_point(view, p);
                if (!proj.valid || !(proj.range > 1e-6f) || !(proj.nu > 0.0f) || !isfinite(proj.nu)) {
                    continue;
                }
                const int ix = static_cast<int>(floorf(proj.u));
                const int iy = static_cast<int>(floorf(proj.v));
                if (ix < 0 || ix >= view.width || iy < 0 || iy >= view.height) {
                    continue;
                }
                const std::size_t pix = static_cast<std::size_t>(iy) * w + static_cast<std::size_t>(ix);
                if (!is_keep_pixel(mask_hw, pix)) {
                    continue;
                }
                if (median_depth_hw != nullptr) {
                    const float measured = median_depth_hw[pix];
                    const float tol = bake_depth_tolerance(
                        proj.range, proj.nu, params.depth_base_tol, params.depth_rel_tol);
                    const bool valid_d = (measured > 0.0f) && isfinite(measured);
                    if (!valid_d || measured >= proj.range - 2.0f * tol) {
                        any_bake_candidate = true;
                    }
                    if (!valid_d) {
                        continue;
                    }
                    if (measured < proj.range - tol ||
                        measured > proj.range + tol * params.back_tol_multiplier) {
                        continue;
                    }
                } else {
                    any_bake_candidate = true;
                }
                const float vignette = edge_vignette_weight(
                    proj.u, proj.v, view.width, view.height, params.edge_vignette_px, 0.0f);
                const float sample_score = cosine * fminf(proj.nu, 1e4f) * vignette;
                if (sample_score > 0.0f && isfinite(sample_score)) {
                    score_sum += sample_score;
                    ++accepted;
                }
            }

            if (any_bake_candidate && out_any_visible != nullptr && *out_any_visible == 0u) {
                *out_any_visible = 1u;
            }
            if (accepted == 0) {
                return;
            }
            const float face_score = score_sum / static_cast<float>(budget);
            if (!(face_score > 0.0f) || !isfinite(face_score)) {
                return;
            }
            if (visible_view_count != nullptr) {
                ++visible_view_count[f];
            }
            if (face_score > best_score[f]) {
                best_score[f] = face_score;
                best_view[f] = view_index;
            }
        }

        __global__ void mesh_bake_accumulate_kernel(
            const BakeTexelSample* __restrict__ samples,
            const std::uint64_t num_samples,
            const MeshCameraView view,
            const std::int32_t view_index,
            const float* __restrict__ photo_lin_chw,
            const float* __restrict__ photo_low_chw,
            const float* __restrict__ splat_lin_chw,
            const float* __restrict__ splat_low_chw,
            const float* __restrict__ median_depth_hw,
            const std::uint8_t* __restrict__ mask_hw,
            const int low_width,
            const int low_height,
            const float low_inv_scale,
            const float* __restrict__ low_depth_hw,
            const std::uint8_t* __restrict__ low_mask_hw,
            const BakeAccumulateParams params,
            float* __restrict__ photo_accum_rgb,
            float* __restrict__ photo_weight,
            float* __restrict__ fallback_accum_rgb,
            float* __restrict__ fallback_weight) {
            const std::uint64_t i =
                static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_samples) {
                return;
            }

            const BakeTexelSample s = samples[i];
            const glm::fvec3 world(s.px, s.py, s.pz);
            const glm::fvec3 n_raw(s.nx, s.ny, s.nz);
            const float n_len2 = glm::dot(n_raw, n_raw);
            if (!(n_len2 > 1e-12f) || !isfinite(n_len2)) {
                return;
            }
            const glm::fvec3 normal = n_raw * rsqrtf(n_len2);

            const glm::fvec3 cam_center = extract_view_camera_center(view);
            const glm::fvec3 to_cam = cam_center - world;
            const float dist2 = glm::dot(to_cam, to_cam);
            if (!(dist2 > 1e-12f) || !isfinite(dist2)) {
                return;
            }
            const float cosine = glm::dot(normal, to_cam * rsqrtf(dist2));
            if (!(cosine > 0.0f)) {
                return;
            }

            const ProjectedPixel proj = project_world_point(view, world);
            if (!proj.valid || !(proj.range > 1e-6f) || !(proj.nu > 0.0f) || !isfinite(proj.nu)) {
                return;
            }
            const int ix = static_cast<int>(floorf(proj.u));
            const int iy = static_cast<int>(floorf(proj.v));
            if (ix < 0 || ix >= view.width || iy < 0 || iy >= view.height) {
                return;
            }

            const std::size_t w = static_cast<std::size_t>(view.width);
            const std::size_t plane = w * static_cast<std::size_t>(view.height);
            const std::size_t pix = static_cast<std::size_t>(iy) * w + static_cast<std::size_t>(ix);

            // Strict 4-band mask enforcement: Sky (128) and Ignore (0) never enter baking.
            if (!is_keep_pixel(mask_hw, pix)) {
                return;
            }

            const float depth_tol = bake_depth_tolerance(
                proj.range, proj.nu, params.depth_base_tol, params.depth_rel_tol);
            const bool has_depth_map = (median_depth_hw != nullptr);
            const float measured = has_depth_map ? median_depth_hw[pix] : 0.0f;
            const bool has_valid_depth = has_depth_map && (measured > 0.0f) && isfinite(measured);

            // ALWAYS reject foreground occluders, even when this camera is the face's chosen view.
            if (has_valid_depth && measured < proj.range - depth_tol) {
                return;
            }
            // Reject extreme background depth mismatch so floating artifacts do not pull far walls.
            if (has_valid_depth && measured > proj.range + depth_tol * params.back_tol_multiplier) {
                return;
            }

            const float vignette = edge_vignette_weight(
                proj.u, proj.v, view.width, view.height, params.edge_vignette_px, 0.05f);
            const float base_w = cosine * fminf(proj.nu, 1e4f) * vignette;
            if (!(base_w > 0.0f) || !isfinite(base_w)) {
                return;
            }

            const std::size_t rgb_base = static_cast<std::size_t>(i) * 3u;

            if (has_valid_depth) {
                glm::fvec3 i_lin;
                glm::fvec3 s_lin;
                if (!sample_dual_chw_masked_bilinear_checked(
                        photo_lin_chw, splat_lin_chw, median_depth_hw, mask_hw,
                        view.width, view.height, proj.u, proj.v, measured, depth_tol,
                        i_lin, s_lin)) {
                    i_lin = read_chw_rgb(photo_lin_chw, plane, pix);
                    s_lin = read_chw_rgb(splat_lin_chw, plane, pix);
                }

                // Accumulate unoccluded diffuse SH0 fallback color (handles grazing crevices cleanly).
                const float fb_r = fminf(fmaxf(s_lin.x, 0.0f), 1.0f);
                const float fb_g = fminf(fmaxf(s_lin.y, 0.0f), 1.0f);
                const float fb_b = fminf(fmaxf(s_lin.z, 0.0f), 1.0f);
                fallback_accum_rgb[rgb_base + 0u] += base_w * fb_r;
                fallback_accum_rgb[rgb_base + 1u] += base_w * fb_g;
                fallback_accum_rgb[rgb_base + 2u] += base_w * fb_b;
                fallback_weight[i] += base_w;

                if (cosine < params.min_cosine) {
                    return;
                }

                glm::fvec3 i_low;
                glm::fvec3 s_low;
                if (low_width == view.width && low_height == view.height) {
                    if (!sample_dual_chw_masked_bilinear_checked(
                            photo_low_chw, splat_low_chw, median_depth_hw, mask_hw,
                            view.width, view.height, proj.u, proj.v, measured, depth_tol,
                            i_low, s_low)) {
                        i_low = read_chw_rgb(photo_low_chw, plane, pix);
                        s_low = read_chw_rgb(splat_low_chw, plane, pix);
                    }
                } else {
                    const float lu = proj.u * low_inv_scale;
                    const float lv = proj.v * low_inv_scale;
                    if (!sample_dual_chw_masked_bilinear_checked(
                            photo_low_chw, splat_low_chw, low_depth_hw, low_mask_hw,
                            low_width, low_height, lu, lv, measured, 2.0f * depth_tol,
                            i_low, s_low)) {
                        // Razor-thin silhouette where all 4 coarse cells sit across a depth jump:
                        // anchor cleanly to diffuse SH0 (ratio = 1.0) without halo bleed.
                        i_low = i_lin;
                        s_low = s_lin;
                    }
                }

                // Scale epsilon proportionally to low-frequency luminance (floored at 0.05 * eps)
                // so multiplicative exposure jumps cancel cleanly while remaining safe at I_low = 0.
                const float i_low_luma = 0.2126f * i_low.x + 0.7152f * i_low.y + 0.0722f * i_low.z;
                const float safe_luma = (isfinite(i_low_luma) && i_low_luma > 0.0f) ? i_low_luma : 0.0f;
                const float eps_base = fmaxf(params.low_freq_epsilon, 1e-6f);
                const float eps_eff = eps_base * fmaxf(safe_luma, 0.05f);

                const float r_ratio = fminf(
                    fmaxf((i_lin.x + eps_eff) / (i_low.x + eps_eff), params.detail_ratio_min),
                    params.detail_ratio_max);
                const float g_ratio = fminf(
                    fmaxf((i_lin.y + eps_eff) / (i_low.y + eps_eff), params.detail_ratio_min),
                    params.detail_ratio_max);
                const float b_ratio = fminf(
                    fmaxf((i_lin.z + eps_eff) / (i_low.z + eps_eff), params.detail_ratio_min),
                    params.detail_ratio_max);

                const float c_r = fminf(fmaxf(s_low.x * r_ratio, 0.0f), 1.0f);
                const float c_g = fminf(fmaxf(s_low.y * g_ratio, 0.0f), 1.0f);
                const float c_b = fminf(fmaxf(s_low.z * b_ratio, 0.0f), 1.0f);

                const bool is_chosen = (s.chosen_view == view_index);
                const float photo_w = base_w * (is_chosen ? params.chosen_weight_multiplier : 1.0f);
                photo_accum_rgb[rgb_base + 0u] += photo_w * c_r;
                photo_accum_rgb[rgb_base + 1u] += photo_w * c_g;
                photo_accum_rgb[rgb_base + 2u] += photo_w * c_b;
                photo_weight[i] += photo_w;
            } else if (cosine >= params.min_cosine) {
                // Sparse Gaussian hole (median_depth <= 0 on a Keep pixel): not an occluder,
                // but S_low is empty. Record unanchored photo color only as a low-weight fallback
                // so any view with valid SH0-anchored color dominates.
                const glm::fvec3 i_raw = read_chw_rgb(photo_lin_chw, plane, pix);
                const float hole_w = 0.1f * base_w;
                fallback_accum_rgb[rgb_base + 0u] += hole_w * fminf(fmaxf(i_raw.x, 0.0f), 1.0f);
                fallback_accum_rgb[rgb_base + 1u] += hole_w * fminf(fmaxf(i_raw.y, 0.0f), 1.0f);
                fallback_accum_rgb[rgb_base + 2u] += hole_w * fminf(fmaxf(i_raw.z, 0.0f), 1.0f);
                fallback_weight[i] += hole_w;
            }
        }

        __device__ __forceinline__ std::uint8_t linear_to_srgb_u8_dev(const float c) noexcept {
            const float s = fminf(fmaxf(linear_to_srgb_channel(c), 0.0f), 1.0f);
            return static_cast<std::uint8_t>(s * 255.0f + 0.5f);
        }

        __global__ void resolve_bake_texels_u8_kernel(
            const float* __restrict__ photo_accum_rgb,
            const float* __restrict__ photo_weight,
            const float* __restrict__ fallback_accum_rgb,
            const float* __restrict__ fallback_weight,
            const std::uint64_t num_samples,
            std::uint8_t* __restrict__ out_rgba_status) {
            const std::uint64_t i =
                static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_samples) {
                return;
            }
            const std::size_t out_base = static_cast<std::size_t>(i) * 4u;
            const std::size_t rgb_base = static_cast<std::size_t>(i) * 3u;
            const float pw = photo_weight[i];
            if (pw > 0.0f) {
                const float inv_w = 1.0f / pw;
                out_rgba_status[out_base + 0u] = linear_to_srgb_u8_dev(photo_accum_rgb[rgb_base + 0u] * inv_w);
                out_rgba_status[out_base + 1u] = linear_to_srgb_u8_dev(photo_accum_rgb[rgb_base + 1u] * inv_w);
                out_rgba_status[out_base + 2u] = linear_to_srgb_u8_dev(photo_accum_rgb[rgb_base + 2u] * inv_w);
                out_rgba_status[out_base + 3u] = 1u;
                return;
            }
            const float fw = fallback_weight[i];
            if (fw > 0.0f) {
                const float inv_w = 1.0f / fw;
                out_rgba_status[out_base + 0u] = linear_to_srgb_u8_dev(fallback_accum_rgb[rgb_base + 0u] * inv_w);
                out_rgba_status[out_base + 1u] = linear_to_srgb_u8_dev(fallback_accum_rgb[rgb_base + 1u] * inv_w);
                out_rgba_status[out_base + 2u] = linear_to_srgb_u8_dev(fallback_accum_rgb[rgb_base + 2u] * inv_w);
                out_rgba_status[out_base + 3u] = 2u;
                return;
            }
            out_rgba_status[out_base + 0u] = 0u;
            out_rgba_status[out_base + 1u] = 0u;
            out_rgba_status[out_base + 2u] = 0u;
            out_rgba_status[out_base + 3u] = 0u;
        }

    } // namespace

    void rgb_u8_hwc_srgb_to_linear_chw_gpu(
        const std::uint8_t* src_hwc_u8,
        const int width,
        const int height,
        const int src_channels,
        float* dst_chw_lin,
        const cudaStream_t stream) {
        if (width <= 0 || height <= 0) {
            return;
        }
        if (src_hwc_u8 == nullptr || dst_chw_lin == nullptr) {
            throw std::invalid_argument("rgb_u8_hwc_srgb_to_linear_chw_gpu received null pointer");
        }
        if (src_channels != 1 && src_channels != 3 && src_channels != 4) {
            throw std::invalid_argument("rgb_u8_hwc_srgb_to_linear_chw_gpu supports 1, 3, or 4 channels");
        }
        const std::uint64_t num_pixels =
            static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height);
        rgb_u8_hwc_srgb_to_linear_chw_kernel<<<div_up_u32(num_pixels, kBlock1D), kBlock1D, 0, stream>>>(
            src_hwc_u8, num_pixels, src_channels, dst_chw_lin);
        LFS_CUDA_LAUNCH_CHECK(stream, "rgb_u8_hwc_srgb_to_linear_chw_kernel");
    }

    void rgb_f32_chw_srgb_to_linear_chw_gpu(
        const float* src_chw_srgb,
        const std::uint64_t num_pixels,
        float* dst_chw_lin,
        const cudaStream_t stream) {
        if (num_pixels == 0u) {
            return;
        }
        if (src_chw_srgb == nullptr || dst_chw_lin == nullptr) {
            throw std::invalid_argument("rgb_f32_chw_srgb_to_linear_chw_gpu received null pointer");
        }
        rgb_f32_chw_srgb_to_linear_chw_kernel<<<div_up_u32(num_pixels, kBlock1D), kBlock1D, 0, stream>>>(
            src_chw_srgb, num_pixels, dst_chw_lin);
        LFS_CUDA_LAUNCH_CHECK(stream, "rgb_f32_chw_srgb_to_linear_chw_kernel");
    }

    void bilateral_low_pass_masked_gpu(
        const float* src_chw_lin,
        const float* median_depth_hw,
        const std::uint8_t* mask_hw,
        const int width,
        const int height,
        const BilateralLowPassParams& params,
        float* tmp_chw,
        float* dst_chw_low,
        const cudaStream_t stream) {
        if (width <= 0 || height <= 0) {
            return;
        }
        if (src_chw_lin == nullptr || tmp_chw == nullptr || dst_chw_low == nullptr) {
            throw std::invalid_argument("bilateral_low_pass_masked_gpu received null buffer pointer");
        }
        const int radius = (params.radius > 0) ? params.radius : 0;
        const float sigma_s = (params.sigma_spatial > 1e-4f) ? params.sigma_spatial : 1.0f;
        const float inv_2_sigma_s2 = 0.5f / (sigma_s * sigma_s);
        const float depth_rel = (params.depth_rel_sigma > 1e-5f) ? params.depth_rel_sigma : 0.05f;
        const float min_depth_s = (params.min_depth_sigma > 1e-5f) ? params.min_depth_sigma : 0.05f;
        const float cutoff = (params.depth_hard_cutoff_sigmas > 0.0f) ? params.depth_hard_cutoff_sigmas : 3.0f;

        const dim3 block(16u, 16u);
        const dim3 grid(
            div_up_u32(static_cast<std::uint64_t>(width), block.x),
            div_up_u32(static_cast<std::uint64_t>(height), block.y));

        bilateral_low_pass_1d_kernel<true><<<grid, block, 0, stream>>>(
            src_chw_lin, median_depth_hw, mask_hw,
            width, height, radius, inv_2_sigma_s2, depth_rel, min_depth_s, cutoff, tmp_chw);
        LFS_CUDA_LAUNCH_CHECK(stream, "bilateral_low_pass_h_kernel");

        bilateral_low_pass_1d_kernel<false><<<grid, block, 0, stream>>>(
            tmp_chw, median_depth_hw, mask_hw,
            width, height, radius, inv_2_sigma_s2, depth_rel, min_depth_s, cutoff, dst_chw_low);
        LFS_CUDA_LAUNCH_CHECK(stream, "bilateral_low_pass_v_kernel");
    }

    void bilateral_low_pass_dual_downsampled_gpu(
        const float* photo_lin_chw,
        const float* splat_lin_chw,
        const float* median_depth_hw,
        const std::uint8_t* mask_hw,
        const int width,
        const int height,
        const int low_scale,
        const BilateralLowPassParams& params,
        float* ds_photo_chw,
        float* ds_splat_chw,
        float* ds_depth_hw,
        std::uint8_t* ds_mask_hw,
        float* tmp_photo_chw,
        float* tmp_splat_chw,
        float* out_photo_low_chw,
        float* out_splat_low_chw,
        const cudaStream_t stream) {
        if (width <= 0 || height <= 0) {
            return;
        }
        if (low_scale < 1 || low_scale > 4) {
            throw std::invalid_argument("bilateral_low_pass_dual_downsampled_gpu requires low_scale in [1, 4]");
        }
        if (photo_lin_chw == nullptr || splat_lin_chw == nullptr ||
            tmp_photo_chw == nullptr || tmp_splat_chw == nullptr ||
            out_photo_low_chw == nullptr || out_splat_low_chw == nullptr) {
            throw std::invalid_argument("bilateral_low_pass_dual_downsampled_gpu received null buffer pointer");
        }
        if (low_scale > 1 && (ds_photo_chw == nullptr || ds_splat_chw == nullptr ||
                              ds_depth_hw == nullptr || ds_mask_hw == nullptr)) {
            throw std::invalid_argument(
                "bilateral_low_pass_dual_downsampled_gpu requires non-null downsample buffers when low_scale > 1");
        }

        const int low_w = (width + low_scale - 1) / low_scale;
        const int low_h = (height + low_scale - 1) / low_scale;
        const float depth_rel = (params.depth_rel_sigma > 1e-5f) ? params.depth_rel_sigma : 0.05f;
        const float min_depth_s = (params.min_depth_sigma > 1e-5f) ? params.min_depth_sigma : 0.05f;
        const float cutoff = (params.depth_hard_cutoff_sigmas > 0.0f) ? params.depth_hard_cutoff_sigmas : 3.0f;

        const dim3 block(16u, 16u);
        const dim3 low_grid(
            div_up_u32(static_cast<std::uint64_t>(low_w), block.x),
            div_up_u32(static_cast<std::uint64_t>(low_h), block.y));

        const float* in_photo = photo_lin_chw;
        const float* in_splat = splat_lin_chw;
        const float* in_depth = median_depth_hw;
        const std::uint8_t* in_mask = mask_hw;
        if (low_scale > 1) {
            downsample_dual_depth_consistent_kernel<<<low_grid, block, 0, stream>>>(
                photo_lin_chw, splat_lin_chw, median_depth_hw, mask_hw,
                width, height, low_w, low_h, low_scale,
                depth_rel, min_depth_s, cutoff,
                ds_photo_chw, ds_splat_chw, ds_depth_hw, ds_mask_hw);
            LFS_CUDA_LAUNCH_CHECK(stream, "downsample_dual_depth_consistent_kernel");
            in_photo = ds_photo_chw;
            in_splat = ds_splat_chw;
            in_depth = ds_depth_hw;
            in_mask = ds_mask_hw;
        }

        const int radius = (params.radius > 0)
                               ? ((low_scale > 1) ? max(1, (params.radius + low_scale / 2) / low_scale) : params.radius)
                               : 0;
        const float sigma_s_raw = (params.sigma_spatial > 1e-4f) ? params.sigma_spatial : 1.0f;
        const float sigma_s = fmaxf(sigma_s_raw / static_cast<float>(low_scale), 0.5f);
        const float inv_2_sigma_s2 = 0.5f / (sigma_s * sigma_s);

        bilateral_low_pass_dual_1d_kernel<true><<<low_grid, block, 0, stream>>>(
            in_photo, in_splat, in_depth, in_mask,
            low_w, low_h, radius, inv_2_sigma_s2, depth_rel, min_depth_s, cutoff,
            tmp_photo_chw, tmp_splat_chw);
        LFS_CUDA_LAUNCH_CHECK(stream, "bilateral_low_pass_dual_h_kernel");

        bilateral_low_pass_dual_1d_kernel<false><<<low_grid, block, 0, stream>>>(
            tmp_photo_chw, tmp_splat_chw, in_depth, in_mask,
            low_w, low_h, radius, inv_2_sigma_s2, depth_rel, min_depth_s, cutoff,
            out_photo_low_chw, out_splat_low_chw);
        LFS_CUDA_LAUNCH_CHECK(stream, "bilateral_low_pass_dual_v_kernel");
    }

    void score_mesh_faces_view_gpu(
        const BakeFaceData* faces,
        const std::uint64_t num_faces,
        const MeshCameraView& view,
        const std::int32_t view_index,
        const float* median_depth_hw,
        const std::uint8_t* mask_hw,
        const FaceScoreParams& params,
        float* best_score,
        std::int32_t* best_view,
        std::uint32_t* visible_view_count,
        const cudaStream_t stream,
        std::uint8_t* out_any_visible) {
        if (num_faces == 0u) {
            return;
        }
        if (faces == nullptr || best_score == nullptr || best_view == nullptr) {
            throw std::invalid_argument("score_mesh_faces_view_gpu received null required pointer");
        }
        score_mesh_faces_view_kernel<<<div_up_u32(num_faces, kBlock1D), kBlock1D, 0, stream>>>(
            faces, num_faces, view, view_index, median_depth_hw, mask_hw,
            params, best_score, best_view, visible_view_count, out_any_visible);
        LFS_CUDA_LAUNCH_CHECK(stream, "score_mesh_faces_view_kernel");
    }

    void mesh_bake_accumulate_gpu(
        const BakeTexelSample* samples,
        const std::uint64_t num_samples,
        const MeshCameraView& view,
        const std::int32_t view_index,
        const float* photo_lin_chw,
        const float* photo_low_chw,
        const float* splat_lin_chw,
        const float* splat_low_chw,
        const float* median_depth_hw,
        const std::uint8_t* mask_hw,
        const BakeAccumulateParams& params,
        float* photo_accum_rgb,
        float* photo_weight,
        float* fallback_accum_rgb,
        float* fallback_weight,
        const cudaStream_t stream,
        const int low_width,
        const int low_height,
        const int low_scale,
        const float* low_depth_hw,
        const std::uint8_t* low_mask_hw) {
        if (num_samples == 0u) {
            return;
        }
        if (samples == nullptr || photo_lin_chw == nullptr || photo_low_chw == nullptr ||
            splat_lin_chw == nullptr || splat_low_chw == nullptr ||
            photo_accum_rgb == nullptr || photo_weight == nullptr ||
            fallback_accum_rgb == nullptr || fallback_weight == nullptr) {
            throw std::invalid_argument("mesh_bake_accumulate_gpu received null required pointer");
        }
        const int eff_low_w = (low_width > 0) ? low_width : view.width;
        const int eff_low_h = (low_height > 0) ? low_height : view.height;
        const int eff_low_scale = (low_scale > 0) ? low_scale : 1;
        const float low_inv_scale = 1.0f / static_cast<float>(eff_low_scale);
        const float* eff_low_depth = (low_depth_hw != nullptr) ? low_depth_hw : median_depth_hw;
        const std::uint8_t* eff_low_mask = (low_mask_hw != nullptr) ? low_mask_hw : mask_hw;
        mesh_bake_accumulate_kernel<<<div_up_u32(num_samples, kBlock1D), kBlock1D, 0, stream>>>(
            samples, num_samples, view, view_index,
            photo_lin_chw, photo_low_chw, splat_lin_chw, splat_low_chw,
            median_depth_hw, mask_hw,
            eff_low_w, eff_low_h, low_inv_scale, eff_low_depth, eff_low_mask,
            params,
            photo_accum_rgb, photo_weight, fallback_accum_rgb, fallback_weight);
        LFS_CUDA_LAUNCH_CHECK(stream, "mesh_bake_accumulate_kernel");
    }

    void resolve_bake_texels_u8_gpu(
        const float* photo_accum_rgb,
        const float* photo_weight,
        const float* fallback_accum_rgb,
        const float* fallback_weight,
        const std::uint64_t num_samples,
        std::uint8_t* out_rgba_status,
        const cudaStream_t stream) {
        if (num_samples == 0u) {
            return;
        }
        if (photo_accum_rgb == nullptr || photo_weight == nullptr ||
            fallback_accum_rgb == nullptr || fallback_weight == nullptr ||
            out_rgba_status == nullptr) {
            throw std::invalid_argument("resolve_bake_texels_u8_gpu received null required pointer");
        }
        resolve_bake_texels_u8_kernel<<<div_up_u32(num_samples, kBlock1D), kBlock1D, 0, stream>>>(
            photo_accum_rgb, photo_weight, fallback_accum_rgb, fallback_weight,
            num_samples, out_rgba_status);
        LFS_CUDA_LAUNCH_CHECK(stream, "resolve_bake_texels_u8_kernel");
    }

} // namespace geosun::splat::mesh::cuda
