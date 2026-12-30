/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda_error.hpp"
#include "mask_preprocess.hpp"
#include "training/core/warp_reduce.cuh"
#include "normal_loss.hpp"

#include <algorithm>

#include "kernel_stream.hpp"

namespace geosun::splat::training::kernels {
    namespace {
        namespace slots = normal_loss_slots;

        constexpr int kThreadsPerBlock = 256;
        constexpr size_t kMaxBlocks = 1024;

        constexpr int kStatCount = 3;
        constexpr int kLossStatCount = 1;

        [[nodiscard]] size_t normal_loss_block_count(const size_t num_pixels) {
            return std::min((num_pixels + kThreadsPerBlock - 1) / kThreadsPerBlock, kMaxBlocks);
        }

        struct PixelSample {
            bool active;
            bool is_solid;
            float alpha;
            float inv_raw_alpha;
            float cos;
            float3 target_hat;
            float3 render_bar;
            float target_norm;
        };

        template <bool Weighted>
        __device__ __forceinline__ PixelSample load_pixel(
            const float* __restrict__ rendered_normal,
            const float* __restrict__ rendered_alpha,
            const float* __restrict__ target_normal,
            const float* __restrict__ pixel_weight,
            const uint8_t* __restrict__ mask_u8,
            const float* __restrict__ mask_f32,
            const bool mask_is_band,
            const size_t idx,
            const size_t num_pixels) {
            PixelSample s = {};

            const float a = rendered_alpha[idx];
            const float tx = target_normal[idx];
            const float ty = target_normal[num_pixels + idx];
            const float tz = target_normal[2 * num_pixels + idx];
            const float nx = rendered_normal[idx];
            const float ny = rendered_normal[num_pixels + idx];
            const float nz = rendered_normal[2 * num_pixels + idx];

            if (!isfinite(a) || !isfinite(tx) || !isfinite(ty) || !isfinite(tz) ||
                !isfinite(nx) || !isfinite(ny) || !isfinite(nz) ||
                a <= kNormalLossMinAlpha) {
                return s;
            }

            float effective_alpha = a;
            if constexpr (Weighted) {
                const float w = pixel_weight[idx];
                if (!isfinite(w) || w <= 0.0f) {
                    return s;
                }
                effective_alpha *= w;
            }
            bool is_solid = true;
            if (mask_is_band) {
                if (mask_f32 != nullptr) {
                    const float m = mask_f32[idx];
                    if (!isfinite(m) || m <= kMaskInBoxKeepMin) {
                        return s;
                    }
                    if (m <= kMaskSolidMin) {
                        effective_alpha *= kNormalLossTransitionWeightScale;
                        is_solid = false;
                    }
                } else if (mask_u8 != nullptr) {
                    const uint8_t m = mask_u8[idx];
                    if (m <= kMaskInBoxKeepByteMin) {
                        return s;
                    }
                    if (m <= kMaskSolidByteMin) {
                        effective_alpha *= kNormalLossTransitionWeightScale;
                        is_solid = false;
                    }
                }
            }

            const float t_norm = sqrtf(tx * tx + ty * ty + tz * tz);
            if (t_norm < kNormalLossMinPriorNorm) {
                return s;
            }

            const float t_rcp = 1.0f / t_norm;
            const float inv_raw_alpha = 1.0f / a;
            s.target_hat = make_float3(tx * t_rcp, ty * t_rcp, tz * t_rcp);
            s.render_bar = make_float3(nx * inv_raw_alpha, ny * inv_raw_alpha, nz * inv_raw_alpha);
            s.cos = s.render_bar.x * s.target_hat.x +
                    s.render_bar.y * s.target_hat.y +
                    s.render_bar.z * s.target_hat.z;
            s.alpha = effective_alpha;
            s.inv_raw_alpha = inv_raw_alpha;
            s.target_norm = t_norm;
            s.is_solid = is_solid;
            s.active = true;
            return s;
        }

        // Sequential block reductions share warp_reduce's static shared buffer;
        // the leading __syncthreads keeps consecutive reductions from racing.
        template <int N>
        __device__ void reduce_and_store(
            double (&vals)[N],
            double* __restrict__ out,
            const int num_blocks) {
#pragma unroll
            for (int i = 0; i < N; ++i) {
                __syncthreads();
                const double reduced = geosun::splat::core::warp_ops::block_reduce_sum(vals[i]);
                if (threadIdx.x == 0) {
                    out[i * num_blocks + blockIdx.x] = reduced;
                }
            }
        }

        template <int N>
        __device__ void reduce_block_partials(
            const double* __restrict__ block_partials,
            double (&sums)[N],
            const int num_blocks) {
            for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
#pragma unroll
                for (int k = 0; k < N; ++k) {
                    sums[k] += block_partials[k * num_blocks + i];
                }
            }
#pragma unroll
            for (int k = 0; k < N; ++k) {
                __syncthreads();
                sums[k] = geosun::splat::core::warp_ops::block_reduce_sum(sums[k]);
            }
        }

        template <bool Weighted>
        __global__ void normal_loss_stats_kernel(
            const float* __restrict__ rendered_normal,
            const float* __restrict__ rendered_alpha,
            const float* __restrict__ target_normal,
            const float* __restrict__ pixel_weight,
            const uint8_t* __restrict__ mask_u8,
            const float* __restrict__ mask_f32,
            const bool mask_is_band,
            double* __restrict__ block_partials,
            const size_t num_pixels,
            const int num_blocks) {

            double sums[kStatCount] = {};
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < num_pixels;
                 idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
                const PixelSample s = load_pixel<Weighted>(
                    rendered_normal, rendered_alpha, target_normal, pixel_weight,
                    mask_u8, mask_f32, mask_is_band, idx, num_pixels);
                if (!s.active) {
                    continue;
                }
                sums[0] += s.alpha;
                sums[1] += 1.0;
                sums[2] += static_cast<double>(s.alpha) * s.cos;
            }
            reduce_and_store(sums, block_partials, num_blocks);
        }

        __global__ void normal_loss_finalize_kernel(
            const double* __restrict__ block_partials,
            float* __restrict__ finals,
            const int num_blocks,
            const float weight) {

            double sums[kStatCount] = {};
            reduce_block_partials(block_partials, sums, num_blocks);
            if (threadIdx.x != 0) {
                return;
            }

            const double sum_alpha = sums[0];
            const double count = sums[1];
            const bool valid = count >= kNormalLossMinValidCount &&
                               sum_alpha >= kNormalLossMinValidWeight;

            finals[slots::kValid] = valid ? 1.0f : 0.0f;
            finals[slots::kSumAlpha] = static_cast<float>(sum_alpha);
            finals[slots::kCount] = static_cast<float>(count);
            finals[slots::kMeanCos] = sum_alpha > 0.0 ? static_cast<float>(sums[2] / sum_alpha) : 0.0f;
            finals[slots::kInvNorm] = valid ? static_cast<float>(weight / fmax(sum_alpha, 1.0)) : 0.0f;
        }

        template <bool Weighted>
        __global__ void normal_loss_grad_kernel(
            const float* __restrict__ rendered_normal,
            const float* __restrict__ rendered_alpha,
            const float* __restrict__ target_normal,
            const float* __restrict__ pixel_weight,
            const uint8_t* __restrict__ mask_u8,
            const float* __restrict__ mask_f32,
            const bool mask_is_band,
            float* __restrict__ grad_normal,
            float* __restrict__ grad_target_normal,
            float* __restrict__ normal_prior_out,
            float* __restrict__ grad_alpha_out,
            const bool accumulate_grad_alpha,
            const float* __restrict__ finals,
            double* __restrict__ block_partials,
            const size_t num_pixels,
            const int num_blocks) {

            const float inv_norm = finals[slots::kInvNorm];
            constexpr float kSqrtEps = 1.0e-8f;

            double sums[kLossStatCount] = {};
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < num_pixels;
                 idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
                const PixelSample s = load_pixel<Weighted>(
                    rendered_normal, rendered_alpha, target_normal, pixel_weight,
                    mask_u8, mask_f32, mask_is_band, idx, num_pixels);
                if (!s.active || inv_norm == 0.0f) {
                    grad_normal[idx] = 0.0f;
                    grad_normal[num_pixels + idx] = 0.0f;
                    grad_normal[2 * num_pixels + idx] = 0.0f;
                    if (grad_target_normal) {
                        grad_target_normal[idx] = 0.0f;
                        grad_target_normal[num_pixels + idx] = 0.0f;
                        grad_target_normal[2 * num_pixels + idx] = 0.0f;
                    }
                    if (normal_prior_out) {
                        normal_prior_out[idx] = 0.0f;
                        normal_prior_out[num_pixels + idx] = 0.0f;
                        normal_prior_out[2 * num_pixels + idx] = 0.0f;
                    }
                    if (grad_alpha_out && !accumulate_grad_alpha) {
                        grad_alpha_out[idx] = 0.0f;
                    }
                    continue;
                }

                // Alpha-normalized sharpened chord loss:
                //   n_bar = N_sum / alpha, c = 0.25 * ||n_bar - t_hat||^2,
                //   L(c) = c + sqrt(c + eps) - sqrt(eps).
                // On coherent unit-normal surfaces (||n_bar|| == 1), c == 0.5 * (1 - cos)
                // without float32 cancellation near cos == 1, and gradient norm stays bounded
                // (~0.5 at small angles). On cancelling opposing surfels (||n_bar|| < 1),
                // n_bar - t_hat retains a direct restoring gradient along t_hat with no
                // 1/||N_sum|| singularity and no cancellation nullspace.
                constexpr float kSqrtEpsRoot = 1.0e-4f;
                const float dx = s.render_bar.x - s.target_hat.x;
                const float dy = s.render_bar.y - s.target_hat.y;
                const float dz = s.render_bar.z - s.target_hat.z;
                const float c = 0.25f * (dx * dx + dy * dy + dz * dz);
                const float c_safe = c + kSqrtEps;
                const float loss_val = c + (sqrtf(c_safe) - kSqrtEpsRoot);
                sums[0] += static_cast<double>(s.alpha) * static_cast<double>(loss_val);

                const float dL_dc = 1.0f + 0.5f * rsqrtf(c_safe);
                const float w_pixel = (inv_norm * s.alpha) * s.inv_raw_alpha;
                const float scale = 0.5f * dL_dc * w_pixel;
                const float g_nx = scale * dx;
                const float g_ny = scale * dy;
                const float g_nz = scale * dz;
                grad_normal[idx] = g_nx;
                grad_normal[num_pixels + idx] = g_ny;
                grad_normal[2 * num_pixels + idx] = g_nz;
                if (grad_alpha_out) {
                    // Exact quotient-rule counter-term for n_bar = N_sum / alpha at fixed pixel weight:
                    // guarantees v_alpha_i == 0 identically on single-layer or co-oriented surfaces while
                    // preserving exact normal-based layer discrimination on multi-layer overlaps.
                    const float ga =
                        -(g_nx * s.render_bar.x + g_ny * s.render_bar.y + g_nz * s.render_bar.z);
                    if (accumulate_grad_alpha) {
                        grad_alpha_out[idx] += ga;
                    } else {
                        grad_alpha_out[idx] = ga;
                    }
                }
                if (normal_prior_out) {
                    if (s.is_solid) {
                        normal_prior_out[idx] = w_pixel * s.target_hat.x;
                        normal_prior_out[num_pixels + idx] = w_pixel * s.target_hat.y;
                        normal_prior_out[2 * num_pixels + idx] = w_pixel * s.target_hat.z;
                    } else {
                        normal_prior_out[idx] = 0.0f;
                        normal_prior_out[num_pixels + idx] = 0.0f;
                        normal_prior_out[2 * num_pixels + idx] = 0.0f;
                    }
                }
                if (grad_target_normal) {
                    const float t_scale = (-0.5f * dL_dc * inv_norm * s.alpha) / s.target_norm;
                    grad_target_normal[idx] = t_scale * (s.render_bar.x - s.cos * s.target_hat.x);
                    grad_target_normal[num_pixels + idx] = t_scale * (s.render_bar.y - s.cos * s.target_hat.y);
                    grad_target_normal[2 * num_pixels + idx] = t_scale * (s.render_bar.z - s.cos * s.target_hat.z);
                }
            }
            reduce_and_store(sums, block_partials, num_blocks);
        }

        __global__ void normal_loss_finalize_loss_kernel(
            const double* __restrict__ block_partials,
            const float* __restrict__ finals,
            float* __restrict__ loss_out,
            const int num_blocks) {

            double sums[kLossStatCount] = {};
            reduce_block_partials(block_partials, sums, num_blocks);
            if (threadIdx.x != 0) {
                return;
            }
            loss_out[0] = finals[slots::kInvNorm] * static_cast<float>(sums[0]);
        }
    } // namespace

    size_t normal_loss_partial_count(const size_t num_pixels) {
        const size_t num_blocks = normal_loss_block_count(num_pixels);
        return static_cast<size_t>(slots::kSlotCount) +
               2 * static_cast<size_t>(kStatCount) * num_blocks;
    }

    namespace {
        template <bool Weighted>
        void launch_normal_loss_impl(
            const float* rendered_normal,
            const float* rendered_alpha,
            const float* target_normal,
            float* grad_normal,
            float* loss_out,
            float* partial_sums,
            const int width,
            const int height,
            const float weight,
            const float* pixel_weight,
            float* grad_target_normal,
            const uint8_t* mask_u8,
            const float* mask_f32,
            const bool mask_is_band,
            float* normal_prior_out,
            float* grad_alpha_out,
            const bool accumulate_grad_alpha,
            const cudaStream_t stream) {
            const size_t num_pixels = static_cast<size_t>(width) * height;
            const int num_blocks = static_cast<int>(normal_loss_block_count(num_pixels));
            float* finals = partial_sums;
            double* block_partials = reinterpret_cast<double*>(partial_sums + slots::kSlotCount);

            normal_loss_stats_kernel<Weighted><<<num_blocks, kThreadsPerBlock, 0, stream>>>(
                rendered_normal,
                rendered_alpha,
                target_normal,
                pixel_weight,
                mask_u8,
                mask_f32,
                mask_is_band,
                block_partials,
                num_pixels,
                num_blocks);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.normal_loss.stats");
            normal_loss_finalize_kernel<<<1, kThreadsPerBlock, 0, stream>>>(
                block_partials,
                finals,
                num_blocks,
                weight);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.normal_loss.finalize_stats");
            normal_loss_grad_kernel<Weighted><<<num_blocks, kThreadsPerBlock, 0, stream>>>(
                rendered_normal,
                rendered_alpha,
                target_normal,
                pixel_weight,
                mask_u8,
                mask_f32,
                mask_is_band,
                grad_normal,
                grad_target_normal,
                normal_prior_out,
                grad_alpha_out,
                accumulate_grad_alpha,
                finals,
                block_partials,
                num_pixels,
                num_blocks);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.normal_loss.grad");
            normal_loss_finalize_loss_kernel<<<1, kThreadsPerBlock, 0, stream>>>(
                block_partials,
                finals,
                loss_out,
                num_blocks);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.normal_loss.finalize_loss");
        }
    } // namespace

    void launch_normal_loss(
        const float* rendered_normal,
        const float* rendered_alpha,
        const float* target_normal,
        float* grad_normal,
        float* loss_out,
        float* partial_sums,
        const int width,
        const int height,
        const float weight,
        cudaStream_t stream,
        const float* pixel_weight,
        float* grad_target_normal,
        const uint8_t* mask_u8,
        const float* mask_f32,
        const bool mask_is_band,
        float* normal_prior_out,
        float* grad_alpha_out,
        const bool accumulate_grad_alpha) {
        stream = resolve_stream(stream);
        if (pixel_weight) {
            launch_normal_loss_impl<true>(
                rendered_normal,
                rendered_alpha,
                target_normal,
                grad_normal,
                loss_out,
                partial_sums,
                width,
                height,
                weight,
                pixel_weight,
                grad_target_normal,
                mask_u8,
                mask_f32,
                mask_is_band,
                normal_prior_out,
                grad_alpha_out,
                accumulate_grad_alpha,
                stream);
        } else {
            launch_normal_loss_impl<false>(
                rendered_normal,
                rendered_alpha,
                target_normal,
                grad_normal,
                loss_out,
                partial_sums,
                width,
                height,
                weight,
                nullptr,
                grad_target_normal,
                mask_u8,
                mask_f32,
                mask_is_band,
                normal_prior_out,
                grad_alpha_out,
                accumulate_grad_alpha,
                stream);
        }
    }

    namespace {
        __global__ void derotate_rolling_shutter_normals_kernel(
            const float* __restrict__ src_chw,
            float* __restrict__ dst_chw,
            const int width,
            const int height,
            const float rot_x,
            const float rot_y,
            const float rot_z,
            const bool readout_rows,
            const int full_extent,
            const int tile_offset) {
            const size_t num_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= num_pixels) {
                return;
            }
            const int y = static_cast<int>(idx / static_cast<size_t>(width));
            const int x = static_cast<int>(idx - static_cast<size_t>(y) * static_cast<size_t>(width));

            const float nx = src_chw[idx];
            const float ny = src_chw[num_pixels + idx];
            const float nz = src_chw[2u * num_pixels + idx];
            if ((nx == 0.0f && ny == 0.0f && nz == 0.0f) ||
                !isfinite(nx) || !isfinite(ny) || !isfinite(nz)) {
                dst_chw[idx] = nx;
                dst_chw[num_pixels + idx] = ny;
                dst_chw[2u * num_pixels + idx] = nz;
                return;
            }

            const float coord = static_cast<float>((readout_rows ? y : x) + tile_offset) + 0.5f;
            const float inv_ext = 1.0f / static_cast<float>(max(1, full_extent));
            const float s = fminf(0.5f, fmaxf(-0.5f, coord * inv_ext - 0.5f));
            const float ax = -s * rot_x;
            const float ay = -s * rot_y;
            const float az = -s * rot_z;
            const float theta2 = ax * ax + ay * ay + az * az;
            float c1 = 1.0f;
            float c2 = 0.5f;
            if (theta2 < 1.0e-8f) {
                c1 = 1.0f - theta2 * (1.0f / 6.0f);
                c2 = 0.5f - theta2 * (1.0f / 24.0f);
            } else {
                const float theta = sqrtf(theta2);
                float sn = 0.0f;
                float cs = 1.0f;
                sincosf(theta, &sn, &cs);
                c1 = sn / theta;
                c2 = (1.0f - cs) / theta2;
            }
            // k1 = a x n, k2 = a x k1
            const float k1x = ay * nz - az * ny;
            const float k1y = az * nx - ax * nz;
            const float k1z = ax * ny - ay * nx;
            const float k2x = ay * k1z - az * k1y;
            const float k2y = az * k1x - ax * k1z;
            const float k2z = ax * k1y - ay * k1x;

            dst_chw[idx] = nx + c1 * k1x + c2 * k2x;
            dst_chw[num_pixels + idx] = ny + c1 * k1y + c2 * k2y;
            dst_chw[2u * num_pixels + idx] = nz + c1 * k1z + c2 * k2z;
        }
    } // namespace

    void launch_derotate_rolling_shutter_normals(
        const float* src_normal_chw,
        float* dst_normal_chw,
        const int width,
        const int height,
        const float rot_x,
        const float rot_y,
        const float rot_z,
        const bool readout_rows,
        const int full_extent,
        const int tile_offset,
        cudaStream_t stream) {
        if (!src_normal_chw || !dst_normal_chw || width <= 0 || height <= 0) {
            return;
        }
        stream = resolve_stream(stream);
        const size_t num_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
        const int blocks = static_cast<int>((num_pixels + kThreadsPerBlock - 1) / kThreadsPerBlock);
        const int eff_extent = full_extent > 0 ? full_extent : (readout_rows ? height : width);
        derotate_rolling_shutter_normals_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
            src_normal_chw,
            dst_normal_chw,
            width,
            height,
            rot_x,
            rot_y,
            rot_z,
            readout_rows,
            eff_extent,
            tile_offset);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.normal_loss.derotate_rolling_shutter");
    }

} // namespace geosun::splat::training::kernels
