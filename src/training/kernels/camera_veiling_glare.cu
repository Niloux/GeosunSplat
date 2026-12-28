/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "kernel_stream.hpp"
#include "training/core/warp_reduce.cuh"
#include "training/kernels/camera_veiling_glare.cuh"
#include <cassert>
#include <cmath>
#include <cuda_runtime.h>

namespace geosun::splat::training::kernels {

    namespace {

        constexpr int kBlockSize = 256;

        __global__ void extract_foreground_radiance_chw_kernel(
            const float* __restrict__ render_chw,
            const float* __restrict__ bg_chw,
            const float* __restrict__ alpha_hw,
            float* __restrict__ fg_chw,
            const int hw) {
            const int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= hw)
                return;
            const float bg_w = fmaxf(0.0f, 1.0f - alpha_hw[idx]);
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const int off = c * hw + idx;
                fg_chw[off] = fmaxf(0.0f, render_chw[off] - bg_w * bg_chw[off]);
            }
        }

        __global__ void recomposite_background_chw_kernel(
            const float* __restrict__ fg_lit_chw,
            const float* __restrict__ bg_chw,
            const float* __restrict__ alpha_hw,
            float* __restrict__ scene_chw,
            const int hw) {
            const int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= hw)
                return;
            const float bg_w = fmaxf(0.0f, 1.0f - alpha_hw[idx]);
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const int off = c * hw + idx;
                scene_chw[off] = fg_lit_chw[off] + bg_w * bg_chw[off];
            }
        }

        template <bool kScaleGradFg>
        __global__ void accumulate_bg_alpha_grad_correction_kernel(
            const float* grad_fg_chw,
            const float* __restrict__ grad_scene_chw,
            const float* __restrict__ bg_chw,
            const float* __restrict__ obs_weight_hw,
            float* __restrict__ grad_alpha_hw,
            float* grad_fg_scale_out,
            const int hw) {
            const int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= hw)
                return;
            const float weight = (obs_weight_hw != nullptr) ? obs_weight_hw[idx] : 1.0f;
            float corr = 0.0f;
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const int off = c * hw + idx;
                const float gfg = grad_fg_chw[off];
                corr += (gfg - grad_scene_chw[off]) * bg_chw[off];
                if constexpr (kScaleGradFg) {
                    grad_fg_scale_out[off] = gfg * weight;
                }
            }
            grad_alpha_hw[idx] += weight * corr;
        }

        template <bool Subtract>
        __global__ void veiling_glare_forward_chw_kernel(
            const float* __restrict__ grid_cam,
            const float* rgb_in_chw,
            float* rgb_out_chw,
            const int H_g,
            const int W_g,
            const int h,
            const int w) {
            const int idx = blockIdx.x * blockDim.x + threadIdx.x;
            const int hw = h * w;
            if (idx >= hw)
                return;

            const int hi = idx / w;
            const int wi = idx % w;

            const float gx = (w > 1 && W_g > 1) ? (static_cast<float>(wi) * static_cast<float>(W_g - 1) / static_cast<float>(w - 1)) : 0.0f;
            const float gy = (h > 1 && H_g > 1) ? (static_cast<float>(hi) * static_cast<float>(H_g - 1) / static_cast<float>(h - 1)) : 0.0f;

            const int x0 = min(max(static_cast<int>(floorf(gx)), 0), W_g - 1);
            const int y0 = min(max(static_cast<int>(floorf(gy)), 0), H_g - 1);
            const int x1 = min(x0 + 1, W_g - 1);
            const int y1 = min(y0 + 1, H_g - 1);
            const float fx = gx - static_cast<float>(x0);
            const float fy = gy - static_cast<float>(y0);

            const int plane = H_g * W_g;
            const int i00 = y0 * W_g + x0;
            const int i01 = y0 * W_g + x1;
            const int i10 = y1 * W_g + x0;
            const int i11 = y1 * W_g + x1;

#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const float* g = grid_cam + c * plane;
                const float c0 = g[i00] * (1.0f - fx) + g[i01] * fx;
                const float c1 = g[i10] * (1.0f - fx) + g[i11] * fx;
                const float glare = fmaxf(0.0f, c0 * (1.0f - fy) + c1 * fy);
                const int off = c * hw + idx;
                if constexpr (Subtract) {
                    rgb_out_chw[off] = fmaxf(0.0f, rgb_in_chw[off] - glare);
                } else {
                    rgb_out_chw[off] = rgb_in_chw[off] + glare;
                }
            }
        }

        // Deterministic 3-channel-fused gather kernel: one 256-thread block (8 warps x 32 lanes)
        // per spatial grid cell (gy, gx) accumulates R, G, B simultaneously over the align-corners
        // bilinear support footprint in [0, h) x [0, w) with coalesced X scans and zero atomics.
        __global__ void __launch_bounds__(256, 6) veiling_glare_backward_gather_chw_kernel(
            const float* __restrict__ grad_rgb_chw,
            float* __restrict__ grad_grid_cam,
            const int H_g,
            const int W_g,
            const int h,
            const int w) {
            const int cell_xy = static_cast<int>(blockIdx.x);
            const int plane = H_g * W_g;
            if (cell_xy >= plane)
                return;

            const int gy = cell_xy / W_g;
            const int gx = cell_xy - gy * W_g;

            const int px_lo = (W_g <= 1 || w <= 1 || gx == 0)
                                  ? 0
                                  : max(0, static_cast<int>(floorf(static_cast<float>(gx - 1) * static_cast<float>(w - 1) / static_cast<float>(W_g - 1))) - 1);
            const int px_hi = (W_g <= 1 || w <= 1 || gx == W_g - 1)
                                  ? (w - 1)
                                  : min(w - 1, static_cast<int>(ceilf(static_cast<float>(gx + 1) * static_cast<float>(w - 1) / static_cast<float>(W_g - 1))) + 1);
            const int py_lo = (H_g <= 1 || h <= 1 || gy == 0)
                                  ? 0
                                  : max(0, static_cast<int>(floorf(static_cast<float>(gy - 1) * static_cast<float>(h - 1) / static_cast<float>(H_g - 1))) - 1);
            const int py_hi = (H_g <= 1 || h <= 1 || gy == H_g - 1)
                                  ? (h - 1)
                                  : min(h - 1, static_cast<int>(ceilf(static_cast<float>(gy + 1) * static_cast<float>(h - 1) / static_cast<float>(H_g - 1))) + 1);

            const int hw = h * w;
            const float sx = (w > 1 && W_g > 1) ? (static_cast<float>(W_g - 1) / static_cast<float>(w - 1)) : 0.0f;
            const float sy = (h > 1 && H_g > 1) ? (static_cast<float>(H_g - 1) / static_cast<float>(h - 1)) : 0.0f;
            const float fgx = static_cast<float>(gx);
            const float fgy = static_cast<float>(gy);

            const int tid = static_cast<int>(threadIdx.x);
            const int lane = tid & 31;
            const int warp = tid >> 5;

            float sum0 = 0.0f;
            float sum1 = 0.0f;
            float sum2 = 0.0f;
            for (int hi = py_lo + warp; hi <= py_hi; hi += 8) {
                const float wy = (H_g <= 1) ? 1.0f : fmaxf(0.0f, 1.0f - fabsf(static_cast<float>(hi) * sy - fgy));
                if (wy <= 0.0f)
                    continue;
                const int row_base = hi * w;
                float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
                for (int wi = px_lo + lane; wi <= px_hi; wi += 32) {
                    const float wx = (W_g <= 1) ? 1.0f : fmaxf(0.0f, 1.0f - fabsf(static_cast<float>(wi) * sx - fgx));
                    if (wx > 0.0f) {
                        const int off = row_base + wi;
                        r0 += wx * __ldg(grad_rgb_chw + 0 * hw + off);
                        r1 += wx * __ldg(grad_rgb_chw + 1 * hw + off);
                        r2 += wx * __ldg(grad_rgb_chw + 2 * hw + off);
                    }
                }
                sum0 += wy * r0;
                sum1 += wy * r1;
                sum2 += wy * r2;
            }

            auto warp_sum = [](float v) {
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    v += __shfl_down_sync(0xffffffffu, v, off);
                return v;
            };
            sum0 = warp_sum(sum0);
            sum1 = warp_sum(sum1);
            sum2 = warp_sum(sum2);

            __shared__ float s_w[3][8];
            if (lane == 0) {
                s_w[0][warp] = sum0;
                s_w[1][warp] = sum1;
                s_w[2][warp] = sum2;
            }
            __syncthreads();
            if (tid < 3) {
                float total = 0.0f;
#pragma unroll
                for (int wp = 0; wp < 8; ++wp)
                    total += s_w[tid][wp];
                grad_grid_cam[tid * plane + cell_xy] += total;
            }
        }

        __device__ __forceinline__ float charbonnier(const float d, const float eps) {
            return sqrtf(d * d + eps * eps) - eps;
        }

        __device__ __forceinline__ float charbonnier_grad(const float d, const float eps) {
            return d / sqrtf(d * d + eps * eps);
        }

        __global__ void veiling_glare_reg_forward_backward_kernel(
            const float* __restrict__ grid_cam,
            float* __restrict__ grad_grid_cam,
            float* __restrict__ reg_loss_out,
            const int H_g,
            const int W_g,
            const float l1_weight,
            const float sparsity_tau,
            const float tv_weight,
            const float tv_eps) {
            const int plane = H_g * W_g;
            const int total = 3 * plane;
            const float inv_cells = 1.0f / static_cast<float>(total);
            const float inv_x = (W_g > 1) ? (1.0f / static_cast<float>(3 * H_g * (W_g - 1))) : 0.0f;
            const float inv_y = (H_g > 1) ? (1.0f / static_cast<float>(3 * (H_g - 1) * W_g)) : 0.0f;

            const float gl1 = l1_weight * inv_cells;
            const float gx_coef = tv_weight * inv_x;
            const float gy_coef = tv_weight * inv_y;

            float local_loss = 0.0f;
            for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
                const int rem = idx % plane;
                const int yi = rem / W_g;
                const int xi = rem % W_g;
                const float val = grid_cam[idx];

                float g = 0.0f;
                if (l1_weight > 0.0f) {
                    if (sparsity_tau > 0.0f) {
                        const float safe_val = fmaxf(val, 0.0f);
                        local_loss += gl1 * sparsity_tau * log1pf(safe_val / sparsity_tau);
                        g += gl1 / (1.0f + safe_val / sparsity_tau);
                    } else {
                        local_loss += gl1 * val;
                        g += gl1;
                    }
                }
                if (tv_weight > 0.0f) {
                    if (W_g > 1 && xi > 0) {
                        const float d = val - grid_cam[idx - 1];
                        local_loss += charbonnier(d, tv_eps) * gx_coef;
                        g += charbonnier_grad(d, tv_eps) * gx_coef;
                    }
                    if (W_g > 1 && xi < W_g - 1) {
                        const float d = val - grid_cam[idx + 1];
                        g += charbonnier_grad(d, tv_eps) * gx_coef;
                    }
                    if (H_g > 1 && yi > 0) {
                        const float d = val - grid_cam[idx - W_g];
                        local_loss += charbonnier(d, tv_eps) * gy_coef;
                        g += charbonnier_grad(d, tv_eps) * gy_coef;
                    }
                    if (H_g > 1 && yi < H_g - 1) {
                        const float d = val - grid_cam[idx + W_g];
                        g += charbonnier_grad(d, tv_eps) * gy_coef;
                    }
                }
                grad_grid_cam[idx] += g;
            }

            if (reg_loss_out) {
                const float total_loss = geosun::splat::core::warp_ops::block_reduce_sum(local_loss);
                if (threadIdx.x == 0) {
                    *reg_loss_out = total_loss;
                }
            }
        }

        __global__ void veiling_glare_adam_step_kernel(
            float* __restrict__ grid_cam,
            float* __restrict__ grad_cam,
            float* __restrict__ m_cam,
            float* __restrict__ v_cam,
            const int count,
            const float lr,
            const float beta1,
            const float beta2,
            const float eps,
            const float bias_corr1_inv,
            const float bias_corr2_inv,
            const float max_val) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= count)
                return;

            const float g = grad_cam[i];
            if (!isfinite(g)) {
                grad_cam[i] = 0.0f;
                return;
            }
            const float m = beta1 * m_cam[i] + (1.0f - beta1) * g;
            const float v = beta2 * v_cam[i] + (1.0f - beta2) * (g * g);
            const float m_hat = m * bias_corr1_inv;
            const float v_hat = v * bias_corr2_inv;
            const float val_new = grid_cam[i] - lr * m_hat / (sqrtf(fmaxf(v_hat, 0.0f)) + eps);
            if (!isfinite(m) || !isfinite(v) || !isfinite(val_new)) {
                grad_cam[i] = 0.0f;
                return;
            }

            m_cam[i] = m;
            v_cam[i] = v;
            if (val_new <= 0.0f) {
                grid_cam[i] = 0.0f;
            } else if (val_new > max_val) {
                grid_cam[i] = max_val;
            } else {
                grid_cam[i] = val_new;
            }
            grad_cam[i] = 0.0f;
        }

    } // namespace

    void launch_extract_foreground_radiance_chw(
        const float* render_chw,
        const float* bg_chw,
        const float* alpha_hw,
        float* fg_chw,
        const int h,
        const int w,
        cudaStream_t stream) {
        const int hw = h * w;
        if (hw <= 0)
            return;
        stream = resolve_stream(stream);
        const int blocks = (hw + kBlockSize - 1) / kBlockSize;
        extract_foreground_radiance_chw_kernel<<<blocks, kBlockSize, 0, stream>>>(
            render_chw, bg_chw, alpha_hw, fg_chw, hw);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.veiling_glare.extract_fg");
    }

    void launch_recomposite_background_chw(
        const float* fg_lit_chw,
        const float* bg_chw,
        const float* alpha_hw,
        float* scene_chw,
        const int h,
        const int w,
        cudaStream_t stream) {
        const int hw = h * w;
        if (hw <= 0)
            return;
        stream = resolve_stream(stream);
        const int blocks = (hw + kBlockSize - 1) / kBlockSize;
        recomposite_background_chw_kernel<<<blocks, kBlockSize, 0, stream>>>(
            fg_lit_chw, bg_chw, alpha_hw, scene_chw, hw);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.veiling_glare.recomposite_bg");
    }

    void launch_accumulate_bg_alpha_grad_correction(
        const float* grad_fg_chw,
        const float* grad_scene_chw,
        const float* bg_chw,
        float* grad_alpha_hw,
        const int h,
        const int w,
        cudaStream_t stream,
        const float* obs_weight_hw,
        float* grad_fg_scale_out) {
        const int hw = h * w;
        if (hw <= 0)
            return;
        LFS_ASSERT_MSG(grad_fg_scale_out == nullptr || obs_weight_hw != nullptr,
                       "launch_accumulate_bg_alpha_grad_correction: grad_fg_scale_out requires non-null obs_weight_hw");
        stream = resolve_stream(stream);
        const int blocks = (hw + kBlockSize - 1) / kBlockSize;
        if (grad_fg_scale_out != nullptr && obs_weight_hw != nullptr) {
            accumulate_bg_alpha_grad_correction_kernel<true><<<blocks, kBlockSize, 0, stream>>>(
                grad_fg_chw, grad_scene_chw, bg_chw, obs_weight_hw, grad_alpha_hw, grad_fg_scale_out, hw);
        } else {
            accumulate_bg_alpha_grad_correction_kernel<false><<<blocks, kBlockSize, 0, stream>>>(
                grad_fg_chw, grad_scene_chw, bg_chw, obs_weight_hw, grad_alpha_hw, nullptr, hw);
        }
        LFS_CUDA_LAUNCH_CHECK(stream, "training.veiling_glare.bg_alpha_grad_corr");
    }

    void launch_veiling_glare_forward_to_chw(
        const float* grid_cam,
        const float* rgb_in_chw,
        float* rgb_out_chw,
        const int H_g,
        const int W_g,
        const int h,
        const int w,
        cudaStream_t stream) {
        assert(H_g > 0 && W_g > 0 && h > 0 && w > 0);
        stream = resolve_stream(stream);
        const int hw = h * w;
        const int blocks = (hw + kBlockSize - 1) / kBlockSize;
        veiling_glare_forward_chw_kernel<false><<<blocks, kBlockSize, 0, stream>>>(
            grid_cam, rgb_in_chw, rgb_out_chw, H_g, W_g, h, w);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.veiling_glare.forward");
    }

    void launch_veiling_glare_forward_chw(
        const float* grid_cam,
        float* rgb_chw,
        const int H_g,
        const int W_g,
        const int h,
        const int w,
        cudaStream_t stream) {
        launch_veiling_glare_forward_to_chw(grid_cam, rgb_chw, rgb_chw, H_g, W_g, h, w, stream);
    }

    void launch_veiling_glare_subtract_chw(
        const float* grid_cam,
        float* rgb_chw,
        const int H_g,
        const int W_g,
        const int h,
        const int w,
        cudaStream_t stream) {
        assert(H_g > 0 && W_g > 0 && h > 0 && w > 0);
        stream = resolve_stream(stream);
        const int hw = h * w;
        const int blocks = (hw + kBlockSize - 1) / kBlockSize;
        veiling_glare_forward_chw_kernel<true><<<blocks, kBlockSize, 0, stream>>>(
            grid_cam, rgb_chw, rgb_chw, H_g, W_g, h, w);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.veiling_glare.subtract");
    }

    void launch_veiling_glare_backward_chw(
        const float* grad_rgb_chw,
        float* grad_grid_cam,
        const int H_g,
        const int W_g,
        const int h,
        const int w,
        cudaStream_t stream) {
        assert(H_g > 0 && W_g > 0 && h > 0 && w > 0);
        stream = resolve_stream(stream);
        const int num_spatial_cells = H_g * W_g;
        veiling_glare_backward_gather_chw_kernel<<<num_spatial_cells, kBlockSize, 0, stream>>>(
            grad_rgb_chw, grad_grid_cam, H_g, W_g, h, w);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.veiling_glare.backward");
    }

    void launch_veiling_glare_reg_forward_backward(
        const float* grid_cam,
        float* grad_grid_cam,
        float* reg_loss_out,
        const int H_g,
        const int W_g,
        const float l1_weight,
        const float sparsity_tau,
        const float tv_weight,
        const float tv_eps,
        cudaStream_t stream) {
        assert(H_g > 0 && W_g > 0);
        stream = resolve_stream(stream);
        veiling_glare_reg_forward_backward_kernel<<<1, kBlockSize, 0, stream>>>(
            grid_cam, grad_grid_cam, reg_loss_out, H_g, W_g, l1_weight, sparsity_tau, tv_weight, tv_eps);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.veiling_glare.reg");
    }

    void launch_veiling_glare_adam_step(
        float* grid_cam,
        float* grad_cam,
        float* m_cam,
        float* v_cam,
        const int count,
        const float lr,
        const float beta1,
        const float beta2,
        const float eps,
        const float bias_corr1_inv,
        const float bias_corr2_inv,
        const float max_val,
        cudaStream_t stream) {
        if (count <= 0)
            return;
        stream = resolve_stream(stream);
        const int blocks = (count + kBlockSize - 1) / kBlockSize;
        veiling_glare_adam_step_kernel<<<blocks, kBlockSize, 0, stream>>>(
            grid_cam, grad_cam, m_cam, v_cam, count, lr, beta1, beta2, eps,
            bias_corr1_inv, bias_corr2_inv, max_val);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.veiling_glare.adam_step");
    }

} // namespace geosun::splat::training::kernels
