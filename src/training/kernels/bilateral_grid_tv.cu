/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda_error.hpp"
#include "training/core/memory_ops.cuh"
#include "training/core/warp_reduce.cuh"
#include "training/kernels/bilateral_grid.cuh"
#include <cassert>
#include <cuda_runtime.h>

#include "kernel_stream.hpp"

namespace geosun::splat::training::kernels {

    using namespace geosun::splat::core;

    /**
     * @brief Stage 1: Each block reduces its portion to a partial sum
     *
     * Optimizations:
     * - Grid-stride loop for load balancing
     * - Warp-level reduction (no atomics!)
     * - Streaming cache hints for single-use data
     * - Each block writes one partial sum
     */
    __global__ void bilateral_grid_tv_forward_stage1_kernel(
        const float* __restrict__ grids, // [N,C,L,H,W]
        float* __restrict__ partial_sums,
        int N, int C, int L, int H, int W, int norm_n) {

        int tid = blockIdx.x * blockDim.x + threadIdx.x;
        int stride = gridDim.x * blockDim.x;
        int total = N * L * H * W;

        float local_sum = 0.0f;

        // Grid-stride loop: each thread may process multiple elements
        for (int idx = tid; idx < total; idx += stride) {
            // Decode position
            int tmp = idx;
            int wi = tmp % W;
            tmp /= W;
            int hi = tmp % H;
            tmp /= H;
            int li = tmp % L;
            tmp /= L;
            int ni = tmp;

            for (int ci = 0; ci < C; ci++) {
                int base = (ni * C + ci) * L * H * W;
                int cell_idx = base + (li * H + hi) * W + wi;

                // Use streaming cache hint - grid values accessed only once
                float val = load_cs(&grids[cell_idx]);

                // X-direction
                if (wi > 0) {
                    float val0 = load_cs(&grids[cell_idx - 1]);
                    float diff = val - val0;
                    local_sum += diff * diff / (L * H * (W - 1));
                }

                // Y-direction
                if (hi > 0) {
                    float val0 = load_cs(&grids[cell_idx - W]);
                    float diff = val - val0;
                    local_sum += diff * diff / (L * (H - 1) * W);
                }

                // Z-direction
                if (li > 0) {
                    float val0 = load_cs(&grids[cell_idx - W * H]);
                    float diff = val - val0;
                    local_sum += diff * diff / ((L - 1) * H * W);
                }
            }
        }

        local_sum /= (C * norm_n);

        // Block-level reduction using warp shuffles (NO ATOMIC!)
        local_sum = warp_ops::block_reduce_sum(local_sum);

        // Each block writes its partial sum (no contention!)
        if (threadIdx.x == 0) {
            partial_sums[blockIdx.x] = local_sum;
        }
    }

    /**
     * @brief Stage 2: Single block aggregates all partial sums
     *
     * Deterministic and fast - no atomic contention!
     */
    __global__ void bilateral_grid_tv_forward_stage2_kernel(
        const float* __restrict__ partial_sums,
        float* __restrict__ tv_loss,
        int num_partials) {

        // Single block processes all partial sums
        float thread_sum = 0.0f;
        for (int i = threadIdx.x; i < num_partials; i += blockDim.x) {
            thread_sum += partial_sums[i];
        }

        // Final block reduction
        float result = warp_ops::block_reduce_sum(thread_sum);

        if (threadIdx.x == 0) {
            *tv_loss = result; // Direct write, no atomic!
        }
    }

    /**
     * @brief Backward pass - compute gradients of TV loss
     *
     * Optimizations:
     * - 3D grid for better thread organization
     * - Read-only cache hints for grid values
     * - Direct writes (no atomics needed)
     */
    __global__ void bilateral_grid_tv_backward_kernel(
        const float* __restrict__ grids, // [N,C,L,H,W]
        const float grad_output,         // scalar gradient dL/d(tv_loss)
        float* __restrict__ grad_grids,  // [N,C,L,H,W]
        int N, int C, int L, int H, int W, int norm_n) {

        int wi = blockIdx.x * blockDim.x + threadIdx.x;
        int hi = blockIdx.y * blockDim.y + threadIdx.y;
        int idx = blockIdx.z * blockDim.z + threadIdx.z;
        if (wi >= W || hi >= H || idx >= (N * L))
            return;

        int li = idx % L;
        idx /= L;
        int ni = idx;

        float s = 2.0f * grad_output / static_cast<float>(C * norm_n);
        float sx = s / (float)(L * H * (W - 1));
        float sy = s / (float)(L * (H - 1) * W);
        float sz = s / (float)((L - 1) * H * W);

        for (int ci = 0; ci < C; ci++) {
            int cell_idx = (((ni * C + ci) * L + li) * H + hi) * W + wi;

            float half_grad = 0.0f;
            // Use read-only cache for grid (shared across threads)
            float val = load_ro(&grids[cell_idx]);

            if (wi > 0) {
                float val0 = load_ro(&grids[cell_idx - 1]);
                half_grad += (val - val0) * sx;
            }
            if (wi < W - 1) {
                float val0 = load_ro(&grids[cell_idx + 1]);
                half_grad += (val - val0) * sx;
            }
            if (hi > 0) {
                float val0 = load_ro(&grids[cell_idx - W]);
                half_grad += (val - val0) * sy;
            }
            if (hi < H - 1) {
                float val0 = load_ro(&grids[cell_idx + W]);
                half_grad += (val - val0) * sy;
            }
            if (li > 0) {
                float val0 = load_ro(&grids[cell_idx - W * H]);
                half_grad += (val - val0) * sz;
            }
            if (li < L - 1) {
                float val0 = load_ro(&grids[cell_idx + W * H]);
                half_grad += (val - val0) * sz;
            }

            grad_grids[cell_idx] += half_grad;
        }
    }

    void launch_bilateral_grid_tv_forward(
        const float* grids,
        float* tv_loss,
        float* temp_buffer,
        int N, int C, int L, int H, int W, int norm_n,
        cudaStream_t stream) {
        assert(N > 0 && C > 0 && L > 0 && H > 0 && W > 0);
        stream = resolve_stream(stream);
        if (norm_n <= 0)
            norm_n = N;

        const int threads = 256;
        const int total = N * L * H * W;
        const int num_blocks = min((total + threads - 1) / threads, 2048);

        // Stage 1: Each block reduces to a partial sum (NO ATOMICS!)
        bilateral_grid_tv_forward_stage1_kernel<<<num_blocks, threads, 0, stream>>>(
            grids, temp_buffer, N, C, L, H, W, norm_n);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.tv_forward_stage1");

        // Stage 2: Single block aggregates partial sums (DETERMINISTIC!)
        bilateral_grid_tv_forward_stage2_kernel<<<1, threads, 0, stream>>>(
            temp_buffer, tv_loss, num_blocks);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.tv_forward_stage2");
    }

    void launch_bilateral_grid_tv_backward(
        const float* grids,
        float grad_output,
        float* grad_grids,
        int N, int C, int L, int H, int W, int norm_n,
        cudaStream_t stream) {
        assert(N > 0 && C > 0 && L > 0 && H > 0 && W > 0);
        stream = resolve_stream(stream);
        if (norm_n <= 0)
            norm_n = N;

        // 3D grid for better thread organization
        dim3 block(4, 4, 4);
        dim3 grid_dim(
            (W + block.x - 1) / block.x,
            (H + block.y - 1) / block.y,
            (N * L + block.z - 1) / block.z);

        bilateral_grid_tv_backward_kernel<<<grid_dim, block, 0, stream>>>(
            grids, grad_output, grad_grids, N, C, L, H, W, norm_n);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.tv_backward");
    }

    __device__ __forceinline__ float charbonnier(const float d, const float eps) {
        return sqrtf(d * d + eps * eps) - eps;
    }

    __device__ __forceinline__ float charbonnier_grad(const float d, const float eps) {
        return d / sqrtf(d * d + eps * eps);
    }

    constexpr float kLn2 = 0.6931471805599453f;
    // Symmetric bounded gain-space coordinate preserves TV scaling across [-5.5, +3.5] EV so both
    // small dark tunnel openings (ev < 0) and bright sunlit doorway/courtyard openings (ev > 0)
    // can bridge large indoor/outdoor exposure jumps without being choked by linear-EV TV. Beyond
    // [-3.5, +3.5] EV it continues linearly with an exact odd-symmetric positive slope floor so spatial
    // TV never collapses to 1/45x on negative EV cells; outside the symmetric 8-stop residual range
    // [-4, +4] EV, a C1-smooth quadratic range barrier prevents unphysical EV runaway.
    constexpr float kGainEvFloor = -3.5f;
    constexpr float kGainEvCeil = 3.5f;
    constexpr float kEvRangeSoftMin = -4.0f;
    constexpr float kEvRangeSoftMax = 4.0f;
    constexpr float kEvRangeBarrierWeight = 0.25f;
    // Second-order EV curvature weight along depth axis L (ci == 0, L >= 3), applied to both
    // per-frame BilateralGrid and shared CameraLightGrid (both ExposureChroma over log-depth L).
    // Zero on constant or monotonic near-to-far exposure ramps (e.g., tunnel/doorway boundaries),
    // while penalizing non-monotonic mid-depth notches in raw EV space without 2^ev gradient collapse.
    constexpr float kEvDepthCurvatureWeight = 0.75f;

    __device__ __forceinline__ float ev_to_tv_coord(const float ev) {
        if (ev > kGainEvCeil) {
            const float g_ceil = exp2f(-kGainEvCeil);
            return (1.0f - g_ceil) + (ev - kGainEvCeil) * (g_ceil * kLn2);
        }
        if (ev > 0.0f) {
            return 1.0f - exp2f(-ev);
        }
        if (ev >= kGainEvFloor) {
            return exp2f(ev) - 1.0f;
        }
        const float g_floor = exp2f(kGainEvFloor);
        return (g_floor - 1.0f) + (ev - kGainEvFloor) * (g_floor * kLn2);
    }

    __device__ __forceinline__ float ev_to_tv_deriv(const float ev) {
        if (ev > kGainEvCeil) {
            return exp2f(-kGainEvCeil) * kLn2;
        }
        if (ev > 0.0f) {
            return exp2f(-ev) * kLn2;
        }
        if (ev >= kGainEvFloor) {
            return exp2f(ev) * kLn2;
        }
        return exp2f(kGainEvFloor) * kLn2;
    }

    __device__ __forceinline__ float ev_range_excess(const float ev) {
        if (ev < kEvRangeSoftMin)
            return ev - kEvRangeSoftMin;
        if (ev > kEvRangeSoftMax)
            return ev - kEvRangeSoftMax;
        return 0.0f;
    }

    __global__ void bilateral_grid_charbonnier_tv_forward_stage1_kernel(
        const float* __restrict__ grids,
        float* __restrict__ partial_sums,
        int N, int C, int L, int H, int W, int norm_n,
        float scale, float eps, float z_weight, float zero_prior_rel_weight) {

        int tid = blockIdx.x * blockDim.x + threadIdx.x;
        int stride = gridDim.x * blockDim.x;
        int total = N * L * H * W;

        float local_sum = 0.0f;
        const float inv_x = (W > 1) ? (1.0f / static_cast<float>(L * H * (W - 1))) : 0.0f;
        const float inv_y = (H > 1) ? (1.0f / static_cast<float>(L * (H - 1) * W)) : 0.0f;
        const float inv_z = (L > 1) ? (z_weight / static_cast<float>((L - 1) * H * W)) : 0.0f;
        const float inv_zz = (L > 2) ? (kEvDepthCurvatureWeight / static_cast<float>((L - 2) * H * W)) : 0.0f;
        const float inv_cell = 1.0f / static_cast<float>(L * H * W);
        const float inv_0 = (zero_prior_rel_weight > 0.0f)
                                ? (zero_prior_rel_weight * inv_cell)
                                : 0.0f;

        for (int idx = tid; idx < total; idx += stride) {
            int tmp = idx;
            int wi = tmp % W;
            tmp /= W;
            int hi = tmp % H;
            tmp /= H;
            int li = tmp % L;
            tmp /= L;
            int ni = tmp;

            for (int ci = 0; ci < C; ++ci) {
                int base = (ni * C + ci) * L * H * W;
                int cell_idx = base + (li * H + hi) * W + wi;
                const float raw_val = load_cs(&grids[cell_idx]);
                const float val = (ci == 0) ? ev_to_tv_coord(raw_val) : raw_val;

                if (W > 1 && wi > 0) {
                    const float raw0 = load_cs(&grids[cell_idx - 1]);
                    const float val0 = (ci == 0) ? ev_to_tv_coord(raw0) : raw0;
                    local_sum += charbonnier(val - val0, eps) * inv_x;
                }
                if (H > 1 && hi > 0) {
                    const float raw0 = load_cs(&grids[cell_idx - W]);
                    const float val0 = (ci == 0) ? ev_to_tv_coord(raw0) : raw0;
                    local_sum += charbonnier(val - val0, eps) * inv_y;
                }
                if (L > 1 && li > 0) {
                    const float raw0 = load_cs(&grids[cell_idx - W * H]);
                    const float val0 = (ci == 0) ? ev_to_tv_coord(raw0) : raw0;
                    local_sum += charbonnier(val - val0, eps) * inv_z;
                }
                if (ci == 0) {
                    if (inv_0 > 0.0f) {
                        local_sum += charbonnier(raw_val, eps) * inv_0;
                    }
                    if (L > 2 && li > 0 && li < L - 1) {
                        const float prev = load_cs(&grids[cell_idx - W * H]);
                        const float next = load_cs(&grids[cell_idx + W * H]);
                        const float curv = prev - 2.0f * raw_val + next;
                        local_sum += 0.5f * curv * curv * inv_zz;
                    }
                    const float excess = ev_range_excess(raw_val);
                    if (excess != 0.0f) {
                        local_sum += 0.5f * kEvRangeBarrierWeight * excess * excess * inv_cell;
                    }
                } else if (inv_0 > 0.0f) {
                    local_sum += charbonnier(val, eps) * inv_0;
                }
            }
        }

        local_sum = (local_sum * scale) / static_cast<float>(C * norm_n);
        local_sum = warp_ops::block_reduce_sum(local_sum);

        if (threadIdx.x == 0) {
            partial_sums[blockIdx.x] = local_sum;
        }
    }

    __global__ void bilateral_grid_charbonnier_tv_backward_kernel(
        const float* __restrict__ grids,
        const float grad_output,
        float* __restrict__ grad_grids,
        int N, int C, int L, int H, int W, int norm_n,
        float eps, float z_weight, float zero_prior_rel_weight) {

        int wi = blockIdx.x * blockDim.x + threadIdx.x;
        int hi = blockIdx.y * blockDim.y + threadIdx.y;
        int idx = blockIdx.z * blockDim.z + threadIdx.z;
        if (wi >= W || hi >= H || idx >= (N * L))
            return;

        int li = idx % L;
        idx /= L;
        int ni = idx;

        const float s = grad_output / static_cast<float>(C * norm_n);
        const float sx = (W > 1) ? (s / static_cast<float>(L * H * (W - 1))) : 0.0f;
        const float sy = (H > 1) ? (s / static_cast<float>(L * (H - 1) * W)) : 0.0f;
        const float sz = (L > 1) ? (s * z_weight / static_cast<float>((L - 1) * H * W)) : 0.0f;
        const float s_zz = (L > 2) ? (s * kEvDepthCurvatureWeight / static_cast<float>((L - 2) * H * W)) : 0.0f;
        const float s_cell = s / static_cast<float>(L * H * W);
        const float s0 = (zero_prior_rel_weight > 0.0f)
                             ? (s * zero_prior_rel_weight / static_cast<float>(L * H * W))
                             : 0.0f;
        const int plane = W * H;

        for (int ci = 0; ci < C; ++ci) {
            int cell_idx = (((ni * C + ci) * L + li) * H + hi) * W + wi;
            float g_acc = 0.0f;
            const float raw_val = load_ro(&grids[cell_idx]);
            const float val = (ci == 0) ? ev_to_tv_coord(raw_val) : raw_val;

            if (W > 1 && wi > 0) {
                const float raw0 = load_ro(&grids[cell_idx - 1]);
                const float val0 = (ci == 0) ? ev_to_tv_coord(raw0) : raw0;
                g_acc += charbonnier_grad(val - val0, eps) * sx;
            }
            if (W > 1 && wi < W - 1) {
                const float raw0 = load_ro(&grids[cell_idx + 1]);
                const float val0 = (ci == 0) ? ev_to_tv_coord(raw0) : raw0;
                g_acc += charbonnier_grad(val - val0, eps) * sx;
            }
            if (H > 1 && hi > 0) {
                const float raw0 = load_ro(&grids[cell_idx - W]);
                const float val0 = (ci == 0) ? ev_to_tv_coord(raw0) : raw0;
                g_acc += charbonnier_grad(val - val0, eps) * sy;
            }
            if (H > 1 && hi < H - 1) {
                const float raw0 = load_ro(&grids[cell_idx + W]);
                const float val0 = (ci == 0) ? ev_to_tv_coord(raw0) : raw0;
                g_acc += charbonnier_grad(val - val0, eps) * sy;
            }
            float raw_zm1 = 0.0f;
            float raw_zp1 = 0.0f;
            if (L > 1 && li > 0) {
                raw_zm1 = load_ro(&grids[cell_idx - plane]);
                const float val0 = (ci == 0) ? ev_to_tv_coord(raw_zm1) : raw_zm1;
                g_acc += charbonnier_grad(val - val0, eps) * sz;
            }
            if (L > 1 && li < L - 1) {
                raw_zp1 = load_ro(&grids[cell_idx + plane]);
                const float val0 = (ci == 0) ? ev_to_tv_coord(raw_zp1) : raw_zp1;
                g_acc += charbonnier_grad(val - val0, eps) * sz;
            }

            if (ci == 0) {
                float ev_direct_grad = 0.0f;
                if (s0 > 0.0f) {
                    ev_direct_grad += charbonnier_grad(raw_val, eps) * s0;
                }
                if (L > 2) {
                    if (li >= 2) {
                        const float vm2 = load_ro(&grids[cell_idx - 2 * plane]);
                        ev_direct_grad += (vm2 - 2.0f * raw_zm1 + raw_val) * s_zz;
                    }
                    if (li >= 1 && li <= L - 2) {
                        ev_direct_grad += -2.0f * (raw_zm1 - 2.0f * raw_val + raw_zp1) * s_zz;
                    }
                    if (li <= L - 3) {
                        const float vp2 = load_ro(&grids[cell_idx + 2 * plane]);
                        ev_direct_grad += (raw_val - 2.0f * raw_zp1 + vp2) * s_zz;
                    }
                }
                const float excess = ev_range_excess(raw_val);
                if (excess != 0.0f) {
                    ev_direct_grad += kEvRangeBarrierWeight * excess * s_cell;
                }
                grad_grids[cell_idx] += g_acc * ev_to_tv_deriv(raw_val) + ev_direct_grad;
            } else {
                if (s0 > 0.0f) {
                    g_acc += charbonnier_grad(val, eps) * s0;
                }
                grad_grids[cell_idx] += g_acc;
            }
        }
    }

    void launch_bilateral_grid_charbonnier_tv_forward(
        const float* grids,
        float* tv_loss,
        float* temp_buffer,
        int N, int C, int L, int H, int W, int norm_n,
        float scale, float eps, float z_weight, float zero_prior_rel_weight,
        cudaStream_t stream) {
        assert(N > 0 && C > 0 && L > 0 && H > 0 && W > 0);
        stream = resolve_stream(stream);
        if (norm_n <= 0)
            norm_n = N;

        const int threads = 256;
        const int total = N * L * H * W;
        const int num_blocks = min((total + threads - 1) / threads, 2048);

        bilateral_grid_charbonnier_tv_forward_stage1_kernel<<<num_blocks, threads, 0, stream>>>(
            grids, temp_buffer, N, C, L, H, W, norm_n, scale, eps, z_weight, zero_prior_rel_weight);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.charbonnier_tv_forward_stage1");

        bilateral_grid_tv_forward_stage2_kernel<<<1, threads, 0, stream>>>(
            temp_buffer, tv_loss, num_blocks);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.charbonnier_tv_forward_stage2");
    }

    void launch_bilateral_grid_charbonnier_tv_backward(
        const float* grids,
        float grad_output,
        float* grad_grids,
        int N, int C, int L, int H, int W, int norm_n,
        float eps, float z_weight, float zero_prior_rel_weight,
        cudaStream_t stream) {
        assert(N > 0 && C > 0 && L > 0 && H > 0 && W > 0);
        stream = resolve_stream(stream);
        if (norm_n <= 0)
            norm_n = N;

        dim3 block(4, 4, 4);
        dim3 grid_dim(
            (W + block.x - 1) / block.x,
            (H + block.y - 1) / block.y,
            (N * L + block.z - 1) / block.z);

        bilateral_grid_charbonnier_tv_backward_kernel<<<grid_dim, block, 0, stream>>>(
            grids, grad_output, grad_grids, N, C, L, H, W, norm_n,
            eps, z_weight, zero_prior_rel_weight);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.charbonnier_tv_backward");
    }

} // namespace geosun::splat::training::kernels
