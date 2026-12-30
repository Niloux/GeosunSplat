/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "depth_distortion_loss.hpp"
#include "core/cuda_error.hpp"

#include "kernel_stream.hpp"

namespace geosun::splat::training::kernels {
    namespace {
        constexpr int kThreadsPerBlock = 256;

        __device__ __forceinline__ float load_rendered_edge_depth(
            const float* __restrict__ s1_buf,
            const float* __restrict__ alpha_buf,
            const float* __restrict__ median_depth,
            const size_t idx) {
            if (median_depth) {
                const float dm = median_depth[idx];
                if (dm >= kDepthDistortionMinExpectedDepth && isfinite(dm)) {
                    return dm;
                }
            }
            const float a = alpha_buf[idx];
            const float s1 = s1_buf[idx];
            if (a > kDepthDistortionMinAlpha && s1 > 0.0f && isfinite(a) && isfinite(s1)) {
                const float e = s1 / a;
                if (e >= kDepthDistortionMinExpectedDepth && isfinite(e)) {
                    return e;
                }
            }
            return 0.0f;
        }

        __device__ __forceinline__ bool rendered_depth_is_edge(
            const float* __restrict__ s1_buf,
            const float* __restrict__ alpha_buf,
            const float* __restrict__ median_depth,
            const int x,
            const int y,
            const int width,
            const int height) {
            const size_t idx = static_cast<size_t>(y) * width + x;
            const float dc = load_rendered_edge_depth(s1_buf, alpha_buf, median_depth, idx);
            if (!(dc >= kDepthDistortionMinExpectedDepth)) {
                return false;
            }
            constexpr int kDx[4] = {-1, 1, 0, 0};
            constexpr int kDy[4] = {0, 0, -1, 1};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int nx = x + kDx[k];
                const int ny = y + kDy[k];
                if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                    continue;
                }
                const float dn = load_rendered_edge_depth(
                    s1_buf, alpha_buf, median_depth, static_cast<size_t>(ny) * width + nx);
                if (dn >= kDepthDistortionMinExpectedDepth &&
                    fabsf(dn - dc) > kDepthDistortionRenderedEdgeRelJump * fminf(dn, dc)) {
                    return true;
                }
            }
            return false;
        }

        // Only flags an edge when BOTH center and a 4-neighbor carry valid sparse target_depth;
        // never skips LAS holes (target_depth == 0).
        __device__ __forceinline__ bool sparse_target_depth_is_edge(
            const float* __restrict__ target_depth,
            const int x,
            const int y,
            const int width,
            const int height,
            const float anchor_scale,
            const float anchor_shift) {
            if (!target_depth || !(anchor_scale > 0.0f)) {
                return false;
            }
            const size_t idx = static_cast<size_t>(y) * width + x;
            const float tc = target_depth[idx];
            if (!(tc >= kDepthDistortionMinTargetCode) || !isfinite(tc)) {
                return false;
            }
            const float dc = anchor_scale * tc + anchor_shift;
            if (!(dc >= kDepthDistortionMinExpectedDepth) || !isfinite(dc)) {
                return false;
            }
            constexpr int kDx[4] = {-1, 1, 0, 0};
            constexpr int kDy[4] = {0, 0, -1, 1};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int nx = x + kDx[k];
                const int ny = y + kDy[k];
                if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                    continue;
                }
                const float tn = target_depth[static_cast<size_t>(ny) * width + nx];
                if (!(tn >= kDepthDistortionMinTargetCode) || !isfinite(tn)) {
                    continue;
                }
                const float dn = anchor_scale * tn + anchor_shift;
                if (dn >= kDepthDistortionMinExpectedDepth && isfinite(dn) &&
                    fabsf(dn - dc) > kDepthDistortionEdgeRelJump * fminf(dn, dc)) {
                    return true;
                }
            }
            return false;
        }

        constexpr float kDistortionNormalPriorMinNorm = 0.5f;

        __device__ __forceinline__ bool load_distortion_unit_normal_chw(
            const float* __restrict__ normal_chw,
            const size_t idx,
            const size_t num_pixels,
            float3& out) {
            const float nx = normal_chw[idx];
            const float ny = normal_chw[num_pixels + idx];
            const float nz = normal_chw[2 * num_pixels + idx];
            if (!isfinite(nx) || !isfinite(ny) || !isfinite(nz)) {
                return false;
            }
            const float norm = sqrtf(nx * nx + ny * ny + nz * nz);
            if (!(norm >= kDistortionNormalPriorMinNorm) || !isfinite(norm)) {
                return false;
            }
            const float inv = 1.0f / norm;
            out = make_float3(nx * inv, ny * inv, nz * inv);
            return true;
        }

        template <bool HasRayGrid>
        __global__ void depth_distortion_kernel(
            const float* __restrict__ s1_buf,
            const float* __restrict__ s2_buf,
            const float* __restrict__ alpha_buf,
            const float* __restrict__ pixel_weight,
            const float* __restrict__ median_depth,
            const float* __restrict__ target_depth,
            const float* __restrict__ rendered_normal,
            const float* __restrict__ target_normal,
            float* __restrict__ grad_s1,
            float* __restrict__ grad_s2,
            float* __restrict__ grad_alpha,
            float* __restrict__ grad_median_depth,
            const int width,
            const int height,
            const float inv_pixels,
            const float dist_weight,
            const float mm_weight,
            const float anchor_scale,
            const float anchor_shift,
            const DepthRayGrid ray_grid,
            const bool prior_is_ray_distance,
            const bool overwrite_s1,
            const bool overwrite_alpha,
            const bool overwrite_median) {
            const size_t num_pixels = static_cast<size_t>(width) * height;
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= num_pixels) {
                return;
            }
            float ds1 = 0.0f;
            float ds2 = 0.0f;
            float da = 0.0f;
            float dmed = 0.0f;
            const auto write_outputs = [&]() {
                grad_s2[idx] = ds2;
                if (overwrite_s1) {
                    grad_s1[idx] = ds1;
                } else if (ds1 != 0.0f) {
                    grad_s1[idx] += ds1;
                }
                if (overwrite_alpha) {
                    grad_alpha[idx] = da;
                } else if (da != 0.0f) {
                    grad_alpha[idx] += da;
                }
                if (grad_median_depth) {
                    if (overwrite_median) {
                        grad_median_depth[idx] = dmed;
                    } else if (dmed != 0.0f) {
                        grad_median_depth[idx] += dmed;
                    }
                }
            };
            const float a = alpha_buf[idx];
            const float s1 = s1_buf[idx];
            const float s2 = s2_buf[idx];
            const float w = pixel_weight ? pixel_weight[idx] : 1.0f;
            if (!(a > kDepthDistortionMinAlpha) || !(w > 0.0f) || !(s1 > 0.0f) ||
                !isfinite(s1) || !isfinite(s2) || !isfinite(a)) {
                write_outputs();
                return;
            }
            const float e = s1 / a;
            if (!(e > kDepthDistortionMinExpectedDepth)) {
                write_outputs();
                return;
            }
            const int x = static_cast<int>(idx % width);
            const int y = static_cast<int>(idx / width);
            if (rendered_depth_is_edge(s1_buf, alpha_buf, median_depth, x, y, width, height) ||
                sparse_target_depth_is_edge(target_depth, x, y, width, height, anchor_scale, anchor_shift)) {
                write_outputs();
                return;
            }
            if (target_depth != nullptr && anchor_scale > 0.0f) {
#pragma unroll
                for (int dy = -1; dy <= 1; ++dy) {
                    const int ny = y + dy;
                    if (ny < 0 || ny >= height) {
                        continue;
                    }
#pragma unroll
                    for (int dx = -1; dx <= 1; ++dx) {
                        const int nx = x + dx;
                        if (nx < 0 || nx >= width) {
                            continue;
                        }
                        const size_t nidx = static_cast<size_t>(ny) * width + nx;
                        const float tn = target_depth[nidx];
                        if (!(tn >= kDepthDistortionMinTargetCode) || !isfinite(tn)) {
                            continue;
                        }
                        float d_las = anchor_scale * tn + anchor_shift;
                        float dm_cmp = load_rendered_edge_depth(s1_buf, alpha_buf, median_depth, nidx);
                        if (d_las >= kDepthDistortionMinExpectedDepth && isfinite(d_las) &&
                            dm_cmp >= kDepthDistortionMinExpectedDepth && isfinite(dm_cmp)) {
                            if constexpr (HasRayGrid) {
                                const float rl = ray_grid.ray_length(nx, ny);
                                if (rl > 0.0f) {
                                    dm_cmp *= rl;
                                    if (!prior_is_ray_distance) {
                                        d_las *= rl;
                                    }
                                }
                            }
                            const float front_tol = fmaxf(0.06f, 0.015f * d_las);
                            if (dm_cmp < d_las - front_tol) {
                                write_outputs();
                                return;
                            }
                            if (dx == 0 && dy == 0) {
                                float e_cmp = e;
                                if constexpr (HasRayGrid) {
                                    const float rl = ray_grid.ray_length(x, y);
                                    if (rl > 0.0f) {
                                        e_cmp *= rl;
                                    }
                                }
                                const float back_tol = fmaxf(0.25f, 0.15f * d_las);
                                if (e_cmp > d_las + back_tol) {
                                    write_outputs();
                                    return;
                                }
                            }
                        }
                    }
                }
            }
            if (rendered_normal != nullptr && target_normal != nullptr) {
                float3 t_c = make_float3(0.0f, 0.0f, 0.0f);
                if (load_distortion_unit_normal_chw(target_normal, idx, num_pixels, t_c)) {
                    const float inv_a = 1.0f / a;
                    const float rnx = rendered_normal[idx] * inv_a;
                    const float rny = rendered_normal[num_pixels + idx] * inv_a;
                    const float rnz = rendered_normal[2 * num_pixels + idx] * inv_a;
                    const float cos_nt = rnx * t_c.x + rny * t_c.y + rnz * t_c.z;
                    if (!isfinite(cos_nt) || cos_nt < kDepthDistortionMinNormalCos) {
                        write_outputs();
                        return;
                    }
                    constexpr int kDx[4] = {-1, 1, 0, 0};
                    constexpr int kDy[4] = {0, 0, -1, 1};
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int nx = x + kDx[k];
                        const int ny = y + kDy[k];
                        if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                            continue;
                        }
                        const size_t nidx = static_cast<size_t>(ny) * width + nx;
                        float3 t_n = make_float3(0.0f, 0.0f, 0.0f);
                        if (load_distortion_unit_normal_chw(target_normal, nidx, num_pixels, t_n) &&
                            (t_n.x * t_c.x + t_n.y * t_c.y + t_n.z * t_c.z) < kDepthDistortionNormalEdgeCos) {
                            write_outputs();
                            return;
                        }
                    }
                }
            }

            if (dist_weight > 0.0f) {
                const float inv_a = 1.0f / a;
                const float var = s2 * inv_a - e * e;
                const float denom = fmaxf(e, kDepthDistortionDepthFloor);
                const float inv_denom_sq = 1.0f / (denom * denom);
                const float raw = var * inv_denom_sq;
                if (raw > 1.0e-6f) {
                    const float rho = sqrtf(raw + kDepthDistortionRelEpsilon * kDepthDistortionRelEpsilon);
                    const float g = (dist_weight * inv_pixels) * w *
                                    (0.5f / (rho * (1.0f + rho / kDepthDistortionRelSaturation)));
                    const float dr2_ds2 = inv_a * inv_denom_sq;
                    const float dr2_ds1 = -2.0f * e * inv_a * inv_denom_sq;
                    const float dr2_da = (2.0f * e * e - s2 * inv_a) * inv_a * inv_denom_sq;
                    ds1 += g * dr2_ds1;
                    ds2 = g * dr2_ds2;
                    da += g * dr2_da;
                }
            }

            if (median_depth && grad_median_depth && mm_weight > 0.0f) {
                const float d_med = median_depth[idx];
                if (d_med > 1.0e-4f && isfinite(d_med)) {
                    const float u = logf(e) - logf(d_med);
                    const float denom = sqrtf(
                        u * u + kDepthDistortionMeanMedianEpsilon * kDepthDistortionMeanMedianEpsilon);
                    const float g_mm = (mm_weight * inv_pixels) * w * (u / denom);
                    ds1 += g_mm / s1;
                    da += -g_mm / a;
                    dmed += -g_mm / d_med;
                }
            }
            write_outputs();
        }
    } // namespace

    void launch_depth_distortion_loss(
        const float* rendered_depth_accum,
        const float* rendered_depth_sq_accum,
        const float* rendered_alpha,
        float* grad_depth_accum,
        float* grad_depth_sq_accum,
        float* grad_alpha,
        const int width,
        const int height,
        const float weight,
        cudaStream_t stream,
        const float* pixel_weight,
        const float* median_depth,
        float* grad_median_depth,
        const float mean_median_weight,
        const float* target_depth,
        const float anchor_scale,
        const float anchor_shift,
        const float* rendered_normal,
        const float* target_normal,
        const DepthRayGrid* ray_grid,
        const bool prior_is_ray_distance,
        const bool overwrite_s1,
        const bool overwrite_alpha,
        const bool overwrite_median) {
        stream = resolve_stream(stream);
        const size_t num_pixels = static_cast<size_t>(width) * height;
        if (num_pixels == 0) {
            return;
        }
        const int blocks = static_cast<int>((num_pixels + kThreadsPerBlock - 1) / kThreadsPerBlock);
        const DepthRayGrid grid = ray_grid ? *ray_grid : DepthRayGrid{};
        if (ray_grid) {
            depth_distortion_kernel<true><<<blocks, kThreadsPerBlock, 0, stream>>>(
                rendered_depth_accum,
                rendered_depth_sq_accum,
                rendered_alpha,
                pixel_weight,
                median_depth,
                target_depth,
                rendered_normal,
                target_normal,
                grad_depth_accum,
                grad_depth_sq_accum,
                grad_alpha,
                grad_median_depth,
                width,
                height,
                1.0f / static_cast<float>(num_pixels),
                weight,
                mean_median_weight,
                anchor_scale,
                anchor_shift,
                grid,
                prior_is_ray_distance,
                overwrite_s1,
                overwrite_alpha,
                overwrite_median);
        } else {
            depth_distortion_kernel<false><<<blocks, kThreadsPerBlock, 0, stream>>>(
                rendered_depth_accum,
                rendered_depth_sq_accum,
                rendered_alpha,
                pixel_weight,
                median_depth,
                target_depth,
                rendered_normal,
                target_normal,
                grad_depth_accum,
                grad_depth_sq_accum,
                grad_alpha,
                grad_median_depth,
                width,
                height,
                1.0f / static_cast<float>(num_pixels),
                weight,
                mean_median_weight,
                anchor_scale,
                anchor_shift,
                grid,
                prior_is_ray_distance,
                overwrite_s1,
                overwrite_alpha,
                overwrite_median);
        }
        LFS_CUDA_LAUNCH_CHECK(stream, "training.depth_distortion");
    }

} // namespace geosun::splat::training::kernels
