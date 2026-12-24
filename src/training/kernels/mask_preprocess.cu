/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mask_preprocess.hpp"

#include "core/cuda_error.hpp"
#include "kernel_stream.hpp"
#include "training/core/warp_reduce.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace geosun::splat::training::kernels {
    namespace {

        constexpr int kBlock = 256;
        constexpr int kMaxReduceBlocks = 1024;

        [[nodiscard]] inline int num_blocks_1d(const int total) {
            return (total + kBlock - 1) / kBlock;
        }

        [[nodiscard]] inline int reduce_blocks(const int total) {
            return std::min(num_blocks_1d(total), kMaxReduceBlocks);
        }

        /// mask_as_float from trainer: UInt8/Bool → (v>0)?1:0; Float32 pass-through.
        template <typename MaskT>
        __device__ __forceinline__ float mask_as_float(const MaskT* mask, const int idx) {
            if constexpr (std::is_same_v<std::remove_cv_t<MaskT>, uint8_t>) {
                return mask[idx] != 0 ? 1.0f : 0.0f;
            } else {
                return mask[idx];
            }
        }

        template <typename MaskT>
        __device__ __forceinline__ float photo_weight(
            const MaskT* mask,
            const int idx,
            const MaskPhotoMode mode) {
            if (mode == MaskPhotoMode::SegmentAndIgnore) {
                // Comparing authored bytes avoids an unnecessary conversion and
                // exactly matches the normalized domain at the band midpoints.
                if constexpr (std::is_same_v<std::remove_cv_t<MaskT>, uint8_t>)
                    return mask[idx] > kMaskKeepByteMin ? 1.0f : 0.0f;
                else
                    return mask[idx] > kMaskKeepMin ? 1.0f : 0.0f;
            }
            // BinaryGt0 matches the reference weight composition:
            //   UInt8/Bool → (v != 0) as float; Float32 → pass-through.
            if constexpr (std::is_same_v<std::remove_cv_t<MaskT>, uint8_t>) {
                return mask[idx] != 0 ? 1.0f : 0.0f;
            } else {
                return mask[idx];
            }
        }

        /// Background weight for opacity penalty (pre-power).
        template <typename MaskT>
        __device__ __forceinline__ float opacity_bg(
            const MaskT* mask,
            const int idx,
            const MaskOpacityMode mode) {
            if (mode == MaskOpacityMode::SegmentAndIgnore) {
                if constexpr (std::is_same_v<std::remove_cv_t<MaskT>, uint8_t>) {
                    return mask[idx] >= kMaskSegmentByteMin && mask[idx] <= kMaskKeepByteMin ? 1.0f : 0.0f;
                } else {
                    const float v = mask[idx];
                    return (v >= kMaskSegmentMin && v <= kMaskKeepMin) ? 1.0f : 0.0f;
                }
            }
            return 1.0f - mask_as_float(mask, idx);
        }

        template <typename MaskT>
        __device__ __forceinline__ bool is_solid_pixel(const MaskT* mask, const int idx) {
            if constexpr (std::is_same_v<std::remove_cv_t<MaskT>, uint8_t>) {
                return mask[idx] > kMaskSolidByteMin;
            } else {
                return mask[idx] > kMaskSolidMin;
            }
        }

        template <typename MaskT>
        __global__ void fuse_photometric_mask_weight_kernel(
            const MaskT* __restrict__ mask,
            const float* __restrict__ roi_weight,
            float* __restrict__ out,
            const int n,
            const MaskPhotoMode mode) {
            const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= n)
                return;
            float w = photo_weight(mask, idx, mode);
            if (roi_weight != nullptr) {
                w *= roi_weight[idx];
            }
            out[idx] = w;
        }

        template <typename MaskT, typename StructT>
        __global__ void fuse_photometric_mask_and_structure_weight_kernel(
            const MaskT* __restrict__ mask,
            const float* __restrict__ roi_weight,
            const StructT* __restrict__ structure,
            float* __restrict__ base_out,
            float* __restrict__ struct_out,
            const int n,
            const MaskPhotoMode mode,
            const float gain) {
            constexpr float kStructCap = 4.0f;
            constexpr float kStructU8Scale = 4.0f / 255.0f;
            const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= n)
                return;
            float w = photo_weight(mask, idx, mode);
            if (roi_weight != nullptr) {
                w *= roi_weight[idx];
            }
            if (base_out != nullptr) {
                base_out[idx] = w;
            }
            const float s = [&]() {
                if constexpr (std::is_same_v<StructT, uint8_t>) {
                    return static_cast<float>(structure[idx]) * kStructU8Scale;
                } else {
                    return fminf(fmaxf(structure[idx], 0.0f), kStructCap);
                }
            }();
            struct_out[idx] = w * (1.0f + gain * s);
        }

        template <typename MaskT>
        __global__ void zero_where_photometric_weight_is_zero_kernel(
            float* __restrict__ values,
            const MaskT* __restrict__ mask,
            const int n,
            const MaskPhotoMode mode) {
            const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx < n && photo_weight(mask, idx, mode) <= 0.0f)
                values[idx] = 0.0f;
        }

        template <typename MaskT>
        __global__ void fuse_mask_opacity_penalty_kernel(
            const float* __restrict__ alpha,
            const MaskT* __restrict__ mask,
            const float* __restrict__ roi_weight,
            float* __restrict__ grad_alpha,
            float* __restrict__ partial_sums,
            const int n,
            const float power,
            const float sky_scale,
            const float solid_scale,
            const uint8_t* __restrict__ solid_override_mask,
            const float inv_n,
            const MaskOpacityMode mode,
            const bool log_barrier) {
            float local_sum = 0.0f;
            for (int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < n;
                 idx += blockDim.x * gridDim.x) {
                float grad = 0.0f;
                float pixel_loss = 0.0f;
                const float roi = roi_weight != nullptr ? roi_weight[idx] : 1.0f;

                if (sky_scale > 0.0f) {
                    const float bg = opacity_bg(mask, idx, mode);
                    // pow(0, p)=0, pow(1,p)=1; soft masks use powf.
                    float pen = (bg <= 0.0f) ? 0.0f : ((bg >= 1.0f && power > 0.0f) ? 1.0f : powf(bg, power));
                    pen *= roi;
                    float val = alpha[idx];
                    float dval = 1.0f;
                    if (log_barrier) {
                        constexpr float kEps = 0.05f;
                        constexpr float kCut = 1.0f - kEps;
                        constexpr float kMaxSlope = 1.0f / kEps;
                        const float a = fmaxf(val, 0.0f);
                        if (a <= kCut) {
                            const float one_minus_a = 1.0f - a;
                            val = -logf(one_minus_a);
                            dval = 1.0f / one_minus_a;
                        } else {
                            val = -logf(kEps) + (a - kCut) * kMaxSlope;
                            dval = kMaxSlope;
                        }
                    }
                    grad += pen * dval * (sky_scale * inv_n);
                    pixel_loss += sky_scale * val * pen;
                }

                if (mode == MaskOpacityMode::SegmentAndIgnore && solid_scale > 0.0f) {
                    const bool solid = solid_override_mask != nullptr
                                           ? (solid_override_mask[idx] != 0u)
                                           : is_solid_pixel(mask, idx);
                    if (solid) {
                        constexpr float kEps = 0.05f;
                        constexpr float kMaxSlope = 1.0f / kEps;
                        constexpr float kHingeAlpha = 0.98f;
                        constexpr float kHingeWeight = 5.0f;
                        const float a = fminf(fmaxf(alpha[idx], 0.0f), 1.0f);
                        float sval = 0.0f;
                        float sdval = 0.0f;
                        if (a >= kEps) {
                            sval = -logf(a);
                            sdval = -1.0f / a;
                        } else {
                            sval = -logf(kEps) + (kEps - a) * kMaxSlope;
                            sdval = -kMaxSlope;
                        }
                        if (a < kHingeAlpha) {
                            const float def = kHingeAlpha - a;
                            sval += kHingeWeight * def * def;
                            sdval += -2.0f * kHingeWeight * def;
                        }
                        grad += roi * sdval * (solid_scale * inv_n);
                        pixel_loss += solid_scale * sval * roi;
                    }
                }

                grad_alpha[idx] = grad;
                local_sum += pixel_loss;
            }
            local_sum = geosun::splat::core::warp_ops::block_reduce_sum(local_sum);
            if (threadIdx.x == 0) {
                partial_sums[blockIdx.x] = local_sum;
            }
        }

        template <typename MaskT, bool kHasSolidAlpha>
        __global__ void __launch_bounds__(256, 4) build_densification_error_map_kernel(
            const DensifyErrorMapParams p) {
            constexpr int TX = 32;
            constexpr int TY = 16;
            constexpr int BY = 8;
            constexpr float kStructCap = 4.0f;
            constexpr float kStructU8Scale = 4.0f / 255.0f;

            const int x0 = static_cast<int>(blockIdx.x) * TX;
            const int y0 = static_cast<int>(blockIdx.y) * TY;
            const int tx = static_cast<int>(threadIdx.x); // 0..31
            const int ty = static_cast<int>(threadIdx.y); // 0..7
            const int H = p.H;
            const int W = p.W;
            const int HW = H * W;

            const MaskT* mask_ptr = nullptr;
            if constexpr (std::is_same_v<MaskT, float>) {
                mask_ptr = p.mask_f32;
            } else if constexpr (std::is_same_v<MaskT, uint8_t>) {
                mask_ptr = p.mask_u8;
            }

            auto is_solid_at = [&](const int idx) -> bool {
                if (p.solid_override != nullptr)
                    return p.solid_override[idx] != 0u;
                if constexpr (!std::is_same_v<MaskT, void>) {
                    return mask_ptr != nullptr ? is_solid_pixel(mask_ptr, idx) : false;
                } else {
                    return false;
                }
            };

            // SMEM for separable 3x3 / 5x5 solid-alpha hole deficit max (only allocated when kHasSolidAlpha).
            __shared__ float s_ndef[kHasSolidAlpha ? (TY + 4) : 1][kHasSolidAlpha ? (TX + 4) : 1];
            __shared__ float s_h3[kHasSolidAlpha ? (TY + 2) : 1][kHasSolidAlpha ? TX : 1];
            __shared__ float s_h5[kHasSolidAlpha ? (TY + 4) : 1][kHasSolidAlpha ? TX : 1];

            if constexpr (kHasSolidAlpha) {
                // Store raw deficit >= 0.0f for solid pixels, -1.0f for non-solid pixels so the
                // output pass reuses s_ndef directly without re-reading alpha or mask from DRAM.
                for (int sy = ty; sy < TY + 4; sy += BY) {
                    const int y = y0 + sy - 2;
                    const bool y_ok = (y >= 0 && y < H);
                    const int row_base = y * W;
                    {
                        const int x = x0 + tx - 2;
                        float v = -1.0f;
                        if (y_ok && x >= 0 && x < W) {
                            const int idx = row_base + x;
                            if (is_solid_at(idx)) {
                                v = fmaxf(0.0f, 1.0f - p.alpha[idx]);
                            }
                        }
                        s_ndef[sy][tx] = v;
                    }
                    if (tx < 4) {
                        const int sx = TX + tx;
                        const int x = x0 + sx - 2;
                        float v = -1.0f;
                        if (y_ok && x >= 0 && x < W) {
                            const int idx = row_base + x;
                            if (is_solid_at(idx)) {
                                v = fmaxf(0.0f, 1.0f - p.alpha[idx]);
                            }
                        }
                        s_ndef[sy][sx] = v;
                    }
                }
                __syncthreads();
                auto hole_def = [](const float v) -> float { return (v > 0.15f) ? v : 0.0f; };
                for (int sy = ty; sy < TY + 4; sy += BY) {
                    const float a0 = hole_def(s_ndef[sy][tx + 0]);
                    const float a1 = hole_def(s_ndef[sy][tx + 1]);
                    const float a2 = hole_def(s_ndef[sy][tx + 2]);
                    const float a3 = hole_def(s_ndef[sy][tx + 3]);
                    const float a4 = hole_def(s_ndef[sy][tx + 4]);
                    const float m3 = fmaxf(a1, fmaxf(a2, a3));
                    s_h5[sy][tx] = fmaxf(m3, fmaxf(a0, a4));
                    if (sy >= 1 && sy <= TY + 2) {
                        s_h3[sy - 1][tx] = m3;
                    }
                }
                __syncthreads();
            }

            const int x = x0 + tx;
            if (x >= W)
                return;

            const float inv_c = 1.0f / static_cast<float>(p.ssim_channels);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int ly = ty + r * BY;
                const int y = y0 + ly;
                if (y >= H)
                    continue;
                const int idx = y * W + x;

                float err;
                if (p.ssim_channels == 1) {
                    err = fmaxf(1.0f - p.ssim_map[idx], 0.0f);
                } else {
                    float sum = 0.0f;
                    for (int c = 0; c < p.ssim_channels; ++c) {
                        sum += p.ssim_map[c * HW + idx];
                    }
                    err = fmaxf(1.0f - sum * inv_c, 0.0f);
                }
                if (p.square_error) {
                    err = err * err;
                }

                if constexpr (!std::is_same_v<MaskT, void>) {
                    if (mask_ptr != nullptr) {
                        const MaskT mv = mask_ptr[idx];
                        if (p.mask_segment_and_ignore) {
                            const bool keep = std::is_same_v<MaskT, uint8_t>
                                                  ? (static_cast<float>(mv) > static_cast<float>(kMaskKeepByteMin))
                                                  : (static_cast<float>(mv) > kMaskKeepMin);
                            if (!keep)
                                err = 0.0f;
                        } else if (p.mask_ignore && p.photo_weight == nullptr) {
                            err *= static_cast<float>(mv);
                        }
                    }
                }

                if (p.photo_weight != nullptr) {
                    if (p.roi_weight != nullptr) {
                        const float rw = p.roi_weight[idx];
                        err *= (rw > 0.0f) ? (p.photo_weight[idx] / rw) : 0.0f;
                    } else {
                        err *= p.photo_weight[idx];
                    }
                }

                if (p.obs_weight != nullptr) {
                    err *= p.obs_weight[idx];
                }

                if constexpr (kHasSolidAlpha) {
                    const float cdef = s_ndef[ly + 2][tx + 2];
                    if (cdef >= 0.0f) {
                        const float m3 = fmaxf(s_h3[ly][tx], fmaxf(s_h3[ly + 1][tx], s_h3[ly + 2][tx]));
                        const float m5 = fmaxf(
                            fmaxf(s_h5[ly][tx], s_h5[ly + 1][tx]),
                            fmaxf(s_h5[ly + 2][tx], fmaxf(s_h5[ly + 3][tx], s_h5[ly + 4][tx])));
                        const float eff_def = fmaxf(cdef, fmaxf(0.75f * m3, 0.40f * m5));
                        if (eff_def > 0.0f) {
                            err += p.solid_boost * eff_def;
                        }
                    }
                }

                if (p.roi_weight != nullptr) {
                    err *= p.roi_weight[idx];
                }
                if (p.structure_gain > 0.0f) {
                    if (p.structure_u8 != nullptr) {
                        err *= (1.0f + p.structure_gain * (static_cast<float>(p.structure_u8[idx]) * kStructU8Scale));
                    } else if (p.structure_f32 != nullptr) {
                        err *= (1.0f + p.structure_gain * fminf(fmaxf(p.structure_f32[idx], 0.0f), kStructCap));
                    }
                }
                if (p.final_scale != 1.0f) {
                    err *= p.final_scale;
                }
                p.error_out[idx] = err;
            }
        }

        template <typename MaskT>
        __global__ void add_solid_alpha_error_kernel(
            const float* __restrict__ alpha,
            const MaskT* __restrict__ mask,
            const uint8_t* __restrict__ solid_override_mask,
            float* __restrict__ error_map,
            const int H,
            const int W,
            const float boost) {
            const int n = H * W;
            const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= n)
                return;
            const auto is_solid = [&](const int p) -> bool {
                return solid_override_mask != nullptr
                           ? (solid_override_mask[p] != 0u)
                           : is_solid_pixel(mask, p);
            };
            if (!is_solid(idx))
                return;
            float eff_def = fmaxf(0.0f, 1.0f - alpha[idx]);
            const int y = idx / W;
            const int x = idx % W;
            for (int dy = -2; dy <= 2; ++dy) {
                const int ny = y + dy;
                if (ny < 0 || ny >= H)
                    continue;
                for (int dx = -2; dx <= 2; ++dx) {
                    if (dx == 0 && dy == 0)
                        continue;
                    const int nx = x + dx;
                    if (nx < 0 || nx >= W)
                        continue;
                    const int nidx = ny * W + nx;
                    if (!is_solid(nidx))
                        continue;
                    const float ndef = fmaxf(0.0f, 1.0f - alpha[nidx]);
                    if (ndef > 0.15f) {
                        const float w = (abs(dx) <= 1 && abs(dy) <= 1) ? 0.75f : 0.40f;
                        eff_def = fmaxf(eff_def, w * ndef);
                    }
                }
            }
            if (eff_def > 0.0f) {
                error_map[idx] += boost * eff_def;
            }
        }

        __global__ void final_mean_scale_reduce_kernel(
            const float* __restrict__ partial_sums,
            float* __restrict__ loss_out,
            const int num_blocks,
            const float scale,
            const int n) {
            float sum = 0.0f;
            for (int i = static_cast<int>(threadIdx.x); i < num_blocks; i += blockDim.x) {
                sum += partial_sums[i];
            }
            sum = geosun::splat::core::warp_ops::block_reduce_sum(sum);
            if (threadIdx.x == 0) {
                loss_out[0] = scale * (sum / static_cast<float>(n));
            }
        }

        template <typename MaskT>
        __global__ void fuse_alpha_consistent_kernel(
            const float* __restrict__ alpha,
            const MaskT* __restrict__ mask,
            const float* __restrict__ roi_weight,
            float* __restrict__ grad_alpha,
            float* __restrict__ partial_sums,
            const int n,
            const float grad_scale) {
            float local_sum = 0.0f;
            for (int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < n;
                 idx += blockDim.x * gridDim.x) {
                const float mf = mask_as_float(mask, idx);
                const float diff = alpha[idx] - mf;
                // Match Tensor::sign: +1 / -1 / 0
                const float s = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
                const float abs_d = fabsf(diff);
                float roi = 1.0f;
                if (roi_weight != nullptr) {
                    roi = roi_weight[idx];
                }
                grad_alpha[idx] = s * roi * grad_scale;
                local_sum += abs_d * roi;
            }
            local_sum = geosun::splat::core::warp_ops::block_reduce_sum(local_sum);
            if (threadIdx.x == 0) {
                partial_sums[blockIdx.x] = local_sum;
            }
        }

        template <typename MaskT>
        void launch_photo(
            const MaskT* mask,
            const float* roi,
            float* out,
            const int H,
            const int W,
            const MaskPhotoMode mode,
            cudaStream_t stream) {
            stream = resolve_stream(stream);
            const int n = H * W;
            if (n <= 0)
                return;
            const int blocks = num_blocks_1d(n);
            fuse_photometric_mask_weight_kernel<MaskT><<<blocks, kBlock, 0, stream>>>(
                mask, roi, out, n, mode);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.mask_preprocess.photo_weight");
        }

        template <typename MaskT>
        void launch_zero_excluded(
            float* values,
            const MaskT* mask,
            const int H,
            const int W,
            const MaskPhotoMode mode,
            cudaStream_t stream) {
            stream = resolve_stream(stream);
            const int n = H * W;
            if (n <= 0)
                return;
            zero_where_photometric_weight_is_zero_kernel<MaskT><<<num_blocks_1d(n), kBlock, 0, stream>>>(
                values, mask, n, mode);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.mask_preprocess.zero_excluded");
        }

        template <typename MaskT>
        void launch_opacity(
            const float* alpha,
            const MaskT* mask,
            const float* roi,
            float* grad_alpha,
            float* reduce_temp,
            float* loss_out,
            const int H,
            const int W,
            const float power,
            const float scale,
            const MaskOpacityMode mode,
            cudaStream_t stream,
            const bool log_barrier,
            const float solid_scale,
            const uint8_t* solid_override_mask) {
            stream = resolve_stream(stream);
            const int n = H * W;
            if (n <= 0) {
                return;
            }
            const float eff_solid = mode == MaskOpacityMode::SegmentAndIgnore ? solid_scale : 0.0f;
            if (scale == 0.0f && eff_solid == 0.0f) {
                // Still zero grads for a clean steady state.
                cudaMemsetAsync(grad_alpha, 0, static_cast<size_t>(n) * sizeof(float), stream);
                cudaMemsetAsync(loss_out, 0, sizeof(float), stream);
                return;
            }
            const int blocks = reduce_blocks(n);
            const float inv_n = 1.0f / static_cast<float>(n);
            fuse_mask_opacity_penalty_kernel<MaskT><<<blocks, kBlock, 0, stream>>>(
                alpha, mask, roi, grad_alpha, reduce_temp, n, power, scale, eff_solid,
                solid_override_mask, inv_n, mode, log_barrier);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.mask_preprocess.opacity_penalty");
            final_mean_scale_reduce_kernel<<<1, kBlock, 0, stream>>>(
                reduce_temp, loss_out, blocks, 1.0f, n);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.mask_preprocess.opacity_reduce");
        }

        template <typename MaskT>
        void launch_solid_error(
            const float* alpha,
            const MaskT* mask,
            const uint8_t* solid_override_mask,
            float* error_map,
            const int H,
            const int W,
            const float boost,
            cudaStream_t stream) {
            stream = resolve_stream(stream);
            const int n = H * W;
            if (n <= 0 || boost <= 0.0f)
                return;
            add_solid_alpha_error_kernel<MaskT><<<num_blocks_1d(n), kBlock, 0, stream>>>(
                alpha, mask, solid_override_mask, error_map, H, W, boost);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.mask_preprocess.solid_alpha_error");
        }

        template <typename MaskT>
        void launch_alpha_cons(
            const float* alpha,
            const MaskT* mask,
            const float* roi,
            float* grad_alpha,
            float* reduce_temp,
            float* loss_out,
            const int H,
            const int W,
            const float weight,
            cudaStream_t stream) {
            stream = resolve_stream(stream);
            const int n = H * W;
            if (n <= 0)
                return;
            const int blocks = reduce_blocks(n);
            const float grad_scale = weight / static_cast<float>(n);
            fuse_alpha_consistent_kernel<MaskT><<<blocks, kBlock, 0, stream>>>(
                alpha, mask, roi, grad_alpha, reduce_temp, n, grad_scale);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.mask_preprocess.alpha_consistent");
            final_mean_scale_reduce_kernel<<<1, kBlock, 0, stream>>>(
                reduce_temp, loss_out, blocks, weight, n);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.mask_preprocess.alpha_reduce");
        }

    } // namespace

    void launch_zero_where_photometric_weight_is_zero_u8(
        float* values,
        const uint8_t* mask,
        const int H,
        const int W,
        const MaskPhotoMode mode,
        cudaStream_t stream) {
        launch_zero_excluded(values, mask, H, W, mode, stream);
    }

    void launch_zero_where_photometric_weight_is_zero_f32(
        float* values,
        const float* mask,
        const int H,
        const int W,
        const MaskPhotoMode mode,
        cudaStream_t stream) {
        launch_zero_excluded(values, mask, H, W, mode, stream);
    }

    void launch_fuse_photometric_mask_weight_u8(
        const uint8_t* mask,
        const float* roi_weight,
        float* out,
        const int H,
        const int W,
        const MaskPhotoMode mode,
        cudaStream_t stream) {
        launch_photo(mask, roi_weight, out, H, W, mode, stream);
    }

    void launch_fuse_photometric_mask_weight_f32(
        const float* mask,
        const float* roi_weight,
        float* out,
        const int H,
        const int W,
        const MaskPhotoMode mode,
        cudaStream_t stream) {
        launch_photo(mask, roi_weight, out, H, W, mode, stream);
    }

    void launch_fuse_mask_opacity_penalty_u8(
        const float* alpha,
        const uint8_t* mask,
        const float* roi_weight,
        float* grad_alpha,
        float* reduce_temp,
        float* loss_out,
        const int H,
        const int W,
        const float power,
        const float scale,
        const MaskOpacityMode mode,
        cudaStream_t stream,
        const bool log_barrier,
        const float solid_scale,
        const uint8_t* solid_override_mask) {
        launch_opacity(alpha, mask, roi_weight, grad_alpha, reduce_temp, loss_out,
                       H, W, power, scale, mode, stream, log_barrier, solid_scale, solid_override_mask);
    }

    void launch_fuse_mask_opacity_penalty_f32(
        const float* alpha,
        const float* mask,
        const float* roi_weight,
        float* grad_alpha,
        float* reduce_temp,
        float* loss_out,
        const int H,
        const int W,
        const float power,
        const float scale,
        const MaskOpacityMode mode,
        cudaStream_t stream,
        const bool log_barrier,
        const float solid_scale,
        const uint8_t* solid_override_mask) {
        launch_opacity(alpha, mask, roi_weight, grad_alpha, reduce_temp, loss_out,
                       H, W, power, scale, mode, stream, log_barrier, solid_scale, solid_override_mask);
    }

    void launch_add_solid_alpha_error_u8(
        const float* alpha,
        const uint8_t* mask,
        const uint8_t* solid_override_mask,
        float* error_map,
        const int H,
        const int W,
        const float boost,
        cudaStream_t stream) {
        launch_solid_error(alpha, mask, solid_override_mask, error_map, H, W, boost, stream);
    }

    void launch_add_solid_alpha_error_f32(
        const float* alpha,
        const float* mask,
        const uint8_t* solid_override_mask,
        float* error_map,
        const int H,
        const int W,
        const float boost,
        cudaStream_t stream) {
        launch_solid_error(alpha, mask, solid_override_mask, error_map, H, W, boost, stream);
    }

    void launch_fuse_alpha_consistent_u8(
        const float* alpha,
        const uint8_t* mask,
        const float* roi_weight,
        float* grad_alpha,
        float* reduce_temp,
        float* loss_out,
        const int H,
        const int W,
        const float weight,
        cudaStream_t stream) {
        launch_alpha_cons(alpha, mask, roi_weight, grad_alpha, reduce_temp, loss_out,
                          H, W, weight, stream);
    }

    void launch_fuse_alpha_consistent_f32(
        const float* alpha,
        const float* mask,
        const float* roi_weight,
        float* grad_alpha,
        float* reduce_temp,
        float* loss_out,
        const int H,
        const int W,
        const float weight,
        cudaStream_t stream) {
        launch_alpha_cons(alpha, mask, roi_weight, grad_alpha, reduce_temp, loss_out,
                          H, W, weight, stream);
    }

    void launch_build_densification_error_map(
        const DensifyErrorMapParams& params,
        cudaStream_t stream) {
        if (params.H <= 0 || params.W <= 0 || params.ssim_map == nullptr || params.error_out == nullptr)
            return;
        stream = resolve_stream(stream);
        const dim3 block(32, 8);
        const dim3 grid((params.W + 31) / 32, (params.H + 15) / 16);
        const bool has_solid = (params.alpha != nullptr && params.solid_boost > 0.0f);
        if (params.mask_f32 != nullptr) {
            if (has_solid) {
                build_densification_error_map_kernel<float, true><<<grid, block, 0, stream>>>(params);
            } else {
                build_densification_error_map_kernel<float, false><<<grid, block, 0, stream>>>(params);
            }
        } else if (params.mask_u8 != nullptr) {
            if (has_solid) {
                build_densification_error_map_kernel<uint8_t, true><<<grid, block, 0, stream>>>(params);
            } else {
                build_densification_error_map_kernel<uint8_t, false><<<grid, block, 0, stream>>>(params);
            }
        } else {
            if (has_solid) {
                build_densification_error_map_kernel<void, true><<<grid, block, 0, stream>>>(params);
            } else {
                build_densification_error_map_kernel<void, false><<<grid, block, 0, stream>>>(params);
            }
        }
        LFS_CUDA_LAUNCH_CHECK(stream, "training.mask.build_densification_error_map");
    }

    void launch_fuse_photometric_mask_and_structure_weight_u8(
        const uint8_t* mask,
        const float* roi_weight,
        const void* structure,
        const bool structure_is_u8,
        float* base_out,
        float* struct_out,
        const int H,
        const int W,
        const MaskPhotoMode mode,
        const float gain,
        cudaStream_t stream) {
        const int n = H * W;
        if (n <= 0)
            return;
        stream = resolve_stream(stream);
        const int blocks = num_blocks_1d(n);
        if (structure_is_u8) {
            fuse_photometric_mask_and_structure_weight_kernel<uint8_t, uint8_t><<<blocks, kBlock, 0, stream>>>(
                mask, roi_weight, static_cast<const uint8_t*>(structure), base_out, struct_out, n, mode, gain);
        } else {
            fuse_photometric_mask_and_structure_weight_kernel<uint8_t, float><<<blocks, kBlock, 0, stream>>>(
                mask, roi_weight, static_cast<const float*>(structure), base_out, struct_out, n, mode, gain);
        }
        LFS_CUDA_LAUNCH_CHECK(stream, "training.mask.fuse_photometric_and_structure_u8");
    }

    void launch_fuse_photometric_mask_and_structure_weight_f32(
        const float* mask,
        const float* roi_weight,
        const void* structure,
        const bool structure_is_u8,
        float* base_out,
        float* struct_out,
        const int H,
        const int W,
        const MaskPhotoMode mode,
        const float gain,
        cudaStream_t stream) {
        const int n = H * W;
        if (n <= 0)
            return;
        stream = resolve_stream(stream);
        const int blocks = num_blocks_1d(n);
        if (structure_is_u8) {
            fuse_photometric_mask_and_structure_weight_kernel<float, uint8_t><<<blocks, kBlock, 0, stream>>>(
                mask, roi_weight, static_cast<const uint8_t*>(structure), base_out, struct_out, n, mode, gain);
        } else {
            fuse_photometric_mask_and_structure_weight_kernel<float, float><<<blocks, kBlock, 0, stream>>>(
                mask, roi_weight, static_cast<const float*>(structure), base_out, struct_out, n, mode, gain);
        }
        LFS_CUDA_LAUNCH_CHECK(stream, "training.mask.fuse_photometric_and_structure_f32");
    }

} // namespace geosun::splat::training::kernels
