/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "core/tensor.hpp"
#include "training/cuda_scratch.hpp"
#include "training/ray_depth_step.cuh"
#include "mrnf_kernels.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <limits>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

#include "kernel_stream.hpp"

namespace geosun::splat::training::mrnf_strategy {

    namespace {

        __device__ __forceinline__ float d_sigmoid(float x) {
            return 1.0f / (1.0f + expf(-x));
        }

        __device__ __forceinline__ float d_logit(float p) {
            if (isnan(p))
                return p;
            // The upper bound must be representable below 1 in float32.
            p = fminf(fmaxf(p, 1e-12f), nextafterf(1.0f, 0.0f));
            return logf(p / (1.0f - p));
        }

        struct positive_weight {
            __host__ __device__ bool operator()(const float w) const {
                return w > 0.0f;
            }
        };

    } // namespace

    // Matches normalizing a copy by the positive median, then mul_(weight)
    // and add_(1) as separate roundings.
    __device__ __forceinline__ float edge_guidance_factor(const EdgeGuidance& edge, const size_t i) {
        const float score = edge.scores[i];
        const float normalized = (edge.median > 0.0f && !isnan(score))
                                     ? score / fmaxf(edge.median, 1e-9f)
                                     : 0.0f;
        return __fadd_rn(__fmul_rn(normalized, edge.weight), 1.0f);
    }

    __global__ void replace_parent_weights_kernel(
        const float* __restrict__ raw_opacities,
        const float* __restrict__ visibility,
        const bool* __restrict__ active_mask,
        const EdgeGuidance edge_guidance,
        float* __restrict__ output,
        size_t N) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= N)
            return;
        const float opacity = 1.0f / (1.0f + expf(-raw_opacities[i]));
        float weight = opacity * static_cast<float>(visibility[i] > 0.0f);
        if (active_mask)
            weight = weight * static_cast<float>(active_mask[i]);
        if (edge_guidance.scores)
            weight = weight * edge_guidance_factor(edge_guidance, i);
        output[i] = weight;
    }

    void launch_replace_parent_weights(
        const float* raw_opacities,
        const float* visibility,
        const bool* active_mask,
        const EdgeGuidance edge_guidance,
        float* output,
        size_t N,
        void* stream) {
        if (N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        replace_parent_weights_kernel<<<blocks, threads, 0, s>>>(
            raw_opacities, visibility, active_mask, edge_guidance, output, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.replace_parent_weights");
    }

    __global__ void apply_edge_guidance_kernel(float* __restrict__ weights,
                                               const EdgeGuidance edge_guidance, const size_t N) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= N)
            return;
        weights[i] = weights[i] * edge_guidance_factor(edge_guidance, i);
    }

    void launch_apply_edge_guidance(float* weights, const EdgeGuidance edge_guidance, const size_t N,
                                    void* stream) {
        if (N == 0 || edge_guidance.scores == nullptr)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        apply_edge_guidance_kernel<<<blocks, threads, 0, s>>>(weights, edge_guidance, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.apply_edge_guidance");
    }

    // Ascending float order as unsigned radix keys, matching sort_less_op:
    // NaN after everything and -0 equal to +0.
    __device__ __forceinline__ uint32_t ascending_float_key(const float value) {
        const uint32_t bits = __float_as_uint(value);
        if ((bits & 0x7fffffffu) > 0x7f800000u)
            return 0xffffffffu;
        if (bits == 0x80000000u)
            return 0x80000000u;
        return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    }

    // Eligible rows by ascending value, a NaN still below every ineligible row,
    // stored bit-inverted so the lowest rows are the largest keys.
    __global__ void lowest_eligible_inverted_keys_kernel(
        const float* __restrict__ values,
        const bool* __restrict__ eligible,
        uint32_t* __restrict__ keys,
        const size_t N) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= N)
            return;
        keys[i] = ~(eligible[i] ? min(ascending_float_key(values[i]), 0xfffffffeu) : 0xffffffffu);
    }

    __global__ void fill_index_mask_kernel(
        const int64_t* __restrict__ indices,
        const size_t count,
        bool* __restrict__ mask) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < count)
            mask[indices[i]] = true;
    }

    void launch_fill_index_mask(
        const int64_t* indices,
        const size_t count,
        bool* mask,
        void* stream) {
        if (count == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((count + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        fill_index_mask_kernel<<<blocks, threads, 0, s>>>(indices, count, mask);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.fill_index_mask");
    }

    __device__ __forceinline__ void mrnf_atomic_min_float_guarded(float* addr, const float val) {
        const float cur = __ldcg(addr);
        if (!(val < cur))
            return;
        unsigned int* const uaddr = reinterpret_cast<unsigned int*>(addr);
        unsigned int old = __float_as_uint(cur);
        while (val < __uint_as_float(old)) {
            const unsigned int assumed = old;
            old = atomicCAS(uaddr, assumed, __float_as_uint(val));
            if (old == assumed)
                break;
        }
    }

    __device__ __forceinline__ void mrnf_atomic_max_float_guarded(float* addr, const float val) {
        const float cur = __ldcg(addr);
        if (!(val > cur))
            return;
        unsigned int* const uaddr = reinterpret_cast<unsigned int*>(addr);
        unsigned int old = __float_as_uint(cur);
        while (val > __uint_as_float(old)) {
            const unsigned int assumed = old;
            old = atomicCAS(uaddr, assumed, __float_as_uint(val));
            if (old == assumed)
                break;
        }
    }

    __device__ __forceinline__ float fast_pow150(const float x) {
        // Exact binary exponentiation for x^150 (150 = 128 + 16 + 4 + 2): 10 FMULs, zero SFU powf calls.
        const float p2 = x * x;
        const float p4 = p2 * p2;
        const float p8 = p4 * p4;
        const float p16 = p8 * p8;
        const float p32 = p16 * p16;
        const float p64 = p32 * p32;
        const float p128 = p64 * p64;
        return (p128 * p16) * (p4 * p2);
    }

    __device__ __forceinline__ void apply_mrnf_noise_one(
        float* __restrict__ means,
        const float raw_opac,
        const float vis_val,
        const float scale_lr_noise,
        const float median_scale,
        const size_t idx,
        const uint64_t seed,
        float* __restrict__ chunk_aabb) {
        if (vis_val <= 0.0f)
            return;

        // 1 - sigmoid(x) == sigmoid(-x) == 1 / (1 + exp(x)), avoiding cancellation at large logits.
        const float inv_opac = 1.0f / (1.0f + expf(raw_opac));
        const float weight = fast_pow150(fmaxf(inv_opac, 0.0f)) * scale_lr_noise;

        if (weight < 1e-12f)
            return;

        curandStatePhilox4_32_10_t rng;
        curand_init(seed, idx, 0, &rng);
        const float4 n = curand_normal4(&rng);
        const float noise_xyz[3] = {n.x, n.y, n.z};

        float updated[3];
#pragma unroll
        for (int d = 0; d < 3; ++d) {
            const float noise = noise_xyz[d] * weight;
            const float clamped_noise = fminf(fmaxf(noise, -median_scale), median_scale);
            const float v = means[idx * 3 + d] + clamped_noise;
            means[idx * 3 + d] = v;
            updated[d] = v;
        }
        if (chunk_aabb != nullptr &&
            isfinite(updated[0]) && isfinite(updated[1]) && isfinite(updated[2])) {
            float* const box = chunk_aabb + (idx >> 8) * 8u;
            mrnf_atomic_min_float_guarded(box + 0, updated[0]);
            mrnf_atomic_min_float_guarded(box + 1, updated[1]);
            mrnf_atomic_min_float_guarded(box + 2, updated[2]);
            mrnf_atomic_max_float_guarded(box + 4, updated[0]);
            mrnf_atomic_max_float_guarded(box + 5, updated[1]);
            mrnf_atomic_max_float_guarded(box + 6, updated[2]);
        }
    }

    __global__ void __launch_bounds__(256, 6) mrnf_noise_injection_kernel(
        float* __restrict__ means,
        const float* __restrict__ raw_opacities,
        const float* __restrict__ vis_count,
        float lr_mean,
        float noise_weight,
        float median_scale,
        float max_logit,
        size_t N,
        uint64_t seed,
        float* __restrict__ chunk_aabb) {

        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;

        // Host-precomputed logit ceiling above which (1 - sigmoid(x))^150 * scale < 1e-12
        // strictly holds; exits after one coalesced float load for high-opacity splats.
        const float raw_opac = raw_opacities[idx];
        if (raw_opac > max_logit)
            return;

        apply_mrnf_noise_one(means, raw_opac, vis_count[idx], lr_mean * noise_weight, median_scale, idx, seed, chunk_aabb);
    }

    __device__ __forceinline__ bool apply_mrnf_noise_one_tracked(
        float* __restrict__ means,
        const float raw_opac,
        const float vis_val,
        const float scale_lr_noise,
        const float median_scale,
        const size_t idx,
        const uint64_t seed,
        const float bmin_x, const float bmin_y, const float bmin_z,
        const float bmax_x, const float bmax_y, const float bmax_z,
        float& tmin_x, float& tmin_y, float& tmin_z,
        float& tmax_x, float& tmax_y, float& tmax_z) {
        if (vis_val <= 0.0f)
            return false;

        const float inv_opac = 1.0f / (1.0f + expf(raw_opac));
        const float weight = fast_pow150(fmaxf(inv_opac, 0.0f)) * scale_lr_noise;

        if (weight < 1e-12f)
            return false;

        curandStatePhilox4_32_10_t rng;
        curand_init(seed, idx, 0, &rng);
        const float4 n = curand_normal4(&rng);

        const float vx = means[idx * 3 + 0] + fminf(fmaxf(n.x * weight, -median_scale), median_scale);
        const float vy = means[idx * 3 + 1] + fminf(fmaxf(n.y * weight, -median_scale), median_scale);
        const float vz = means[idx * 3 + 2] + fminf(fmaxf(n.z * weight, -median_scale), median_scale);
        means[idx * 3 + 0] = vx;
        means[idx * 3 + 1] = vy;
        means[idx * 3 + 2] = vz;

        if (isfinite(vx) && isfinite(vy) && isfinite(vz)) {
            const bool out = (vx < bmin_x || vy < bmin_y || vz < bmin_z ||
                              vx > bmax_x || vy > bmax_y || vz > bmax_z);
            if (out) {
                tmin_x = fminf(tmin_x, vx);
                tmin_y = fminf(tmin_y, vy);
                tmin_z = fminf(tmin_z, vz);
                tmax_x = fmaxf(tmax_x, vx);
                tmax_y = fmaxf(tmax_y, vy);
                tmax_z = fmaxf(tmax_z, vz);
                return true;
            }
        }
        return false;
    }

    // 64 threads x 4 splats/thread = 256 splats/block, matching chunk_aabb's 256-splat
    // chunk 1:1 so per-chunk AABB expansion needs zero per-splat global __ldcg/atomicCAS.
    __global__ void __launch_bounds__(64, 16) mrnf_noise_injection_vec4_kernel(
        float* __restrict__ means,
        const float* __restrict__ raw_opacities,
        const float* __restrict__ vis_count,
        float scale_lr_noise,
        float median_scale,
        float max_logit,
        size_t N,
        uint64_t seed,
        float* __restrict__ chunk_aabb) {

        __shared__ float s_bmin[3];
        __shared__ float s_bmax[3];
        __shared__ float s_wmin[2][3];
        __shared__ float s_wmax[2][3];

        const bool track_aabb = (chunk_aabb != nullptr);
        if (track_aabb && threadIdx.x == 0) {
            const float4* const aabb4 = reinterpret_cast<const float4*>(chunk_aabb);
            const float4 a0 = aabb4[static_cast<size_t>(blockIdx.x) * 2u + 0u];
            const float4 a1 = aabb4[static_cast<size_t>(blockIdx.x) * 2u + 1u];
            s_bmin[0] = a0.x;
            s_bmin[1] = a0.y;
            s_bmin[2] = a0.z;
            s_bmax[0] = a1.x;
            s_bmax[1] = a1.y;
            s_bmax[2] = a1.z;
        }
        if (track_aabb) {
            __syncthreads();
        }

        const float bmin_x = track_aabb ? s_bmin[0] : -INFINITY;
        const float bmin_y = track_aabb ? s_bmin[1] : -INFINITY;
        const float bmin_z = track_aabb ? s_bmin[2] : -INFINITY;
        const float bmax_x = track_aabb ? s_bmax[0] : INFINITY;
        const float bmax_y = track_aabb ? s_bmax[1] : INFINITY;
        const float bmax_z = track_aabb ? s_bmax[2] : INFINITY;

        float tmin_x = INFINITY, tmin_y = INFINITY, tmin_z = INFINITY;
        float tmax_x = -INFINITY, tmax_y = -INFINITY, tmax_z = -INFINITY;
        bool exceeded = false;

        const size_t tid = threadIdx.x + static_cast<size_t>(blockIdx.x) * 64u;
        const size_t base = tid * 4u;
        if (base + 3u < N) {
            const float4 op4 = reinterpret_cast<const float4*>(raw_opacities)[tid];
            if (op4.x <= max_logit || op4.y <= max_logit || op4.z <= max_logit || op4.w <= max_logit) {
                const float4 vis4 = reinterpret_cast<const float4*>(vis_count)[tid];
                if (op4.x <= max_logit && vis4.x > 0.0f)
                    exceeded |= apply_mrnf_noise_one_tracked(
                        means, op4.x, vis4.x, scale_lr_noise, median_scale, base + 0u, seed,
                        bmin_x, bmin_y, bmin_z, bmax_x, bmax_y, bmax_z,
                        tmin_x, tmin_y, tmin_z, tmax_x, tmax_y, tmax_z);
                if (op4.y <= max_logit && vis4.y > 0.0f)
                    exceeded |= apply_mrnf_noise_one_tracked(
                        means, op4.y, vis4.y, scale_lr_noise, median_scale, base + 1u, seed,
                        bmin_x, bmin_y, bmin_z, bmax_x, bmax_y, bmax_z,
                        tmin_x, tmin_y, tmin_z, tmax_x, tmax_y, tmax_z);
                if (op4.z <= max_logit && vis4.z > 0.0f)
                    exceeded |= apply_mrnf_noise_one_tracked(
                        means, op4.z, vis4.z, scale_lr_noise, median_scale, base + 2u, seed,
                        bmin_x, bmin_y, bmin_z, bmax_x, bmax_y, bmax_z,
                        tmin_x, tmin_y, tmin_z, tmax_x, tmax_y, tmax_z);
                if (op4.w <= max_logit && vis4.w > 0.0f)
                    exceeded |= apply_mrnf_noise_one_tracked(
                        means, op4.w, vis4.w, scale_lr_noise, median_scale, base + 3u, seed,
                        bmin_x, bmin_y, bmin_z, bmax_x, bmax_y, bmax_z,
                        tmin_x, tmin_y, tmin_z, tmax_x, tmax_y, tmax_z);
            }
        } else if (base < N) {
            const size_t end = (base + 4u < N) ? (base + 4u) : N;
            for (size_t i = base; i < end; ++i) {
                const float raw_opac = raw_opacities[i];
                if (raw_opac <= max_logit) {
                    exceeded |= apply_mrnf_noise_one_tracked(
                        means, raw_opac, vis_count[i], scale_lr_noise, median_scale, i, seed,
                        bmin_x, bmin_y, bmin_z, bmax_x, bmax_y, bmax_z,
                        tmin_x, tmin_y, tmin_z, tmax_x, tmax_y, tmax_z);
                }
            }
        }

        if (track_aabb && __syncthreads_or(exceeded)) {
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                tmin_x = fminf(tmin_x, __shfl_down_sync(0xffffffffu, tmin_x, offset));
                tmin_y = fminf(tmin_y, __shfl_down_sync(0xffffffffu, tmin_y, offset));
                tmin_z = fminf(tmin_z, __shfl_down_sync(0xffffffffu, tmin_z, offset));
                tmax_x = fmaxf(tmax_x, __shfl_down_sync(0xffffffffu, tmax_x, offset));
                tmax_y = fmaxf(tmax_y, __shfl_down_sync(0xffffffffu, tmax_y, offset));
                tmax_z = fmaxf(tmax_z, __shfl_down_sync(0xffffffffu, tmax_z, offset));
            }
            const int warp_id = static_cast<int>(threadIdx.x >> 5);
            const int lane_id = static_cast<int>(threadIdx.x & 31u);
            if (lane_id == 0) {
                s_wmin[warp_id][0] = tmin_x;
                s_wmin[warp_id][1] = tmin_y;
                s_wmin[warp_id][2] = tmin_z;
                s_wmax[warp_id][0] = tmax_x;
                s_wmax[warp_id][1] = tmax_y;
                s_wmax[warp_id][2] = tmax_z;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                const float nx0 = fminf(bmin_x, fminf(s_wmin[0][0], s_wmin[1][0]));
                const float ny0 = fminf(bmin_y, fminf(s_wmin[0][1], s_wmin[1][1]));
                const float nz0 = fminf(bmin_z, fminf(s_wmin[0][2], s_wmin[1][2]));
                const float nx1 = fmaxf(bmax_x, fmaxf(s_wmax[0][0], s_wmax[1][0]));
                const float ny1 = fmaxf(bmax_y, fmaxf(s_wmax[0][1], s_wmax[1][1]));
                const float nz1 = fmaxf(bmax_z, fmaxf(s_wmax[0][2], s_wmax[1][2]));
                float4* const aabb4 = reinterpret_cast<float4*>(chunk_aabb);
                aabb4[static_cast<size_t>(blockIdx.x) * 2u + 0u] = make_float4(nx0, ny0, nz0, 0.0f);
                aabb4[static_cast<size_t>(blockIdx.x) * 2u + 1u] = make_float4(nx1, ny1, nz1, 0.0f);
            }
        }
    }

    void launch_mrnf_noise_injection(
        float* means,
        const float* raw_opacities,
        const float* vis_count,
        float lr_mean,
        float noise_weight,
        float median_scale,
        size_t N,
        uint64_t seed,
        void* stream,
        float* chunk_aabb) {

        if (N == 0)
            return;
        LFS_ASSERT_MSG(chunk_aabb == nullptr || (reinterpret_cast<uintptr_t>(chunk_aabb) & 15u) == 0u,
                       "launch_mrnf_noise_injection: chunk_aabb must be 16-byte aligned");

        const double scale = static_cast<double>(lr_mean) * static_cast<double>(noise_weight);
        if (std::isfinite(scale) && scale < 1e-12)
            return;

        float max_logit = std::numeric_limits<float>::infinity();
        if (std::isfinite(scale) && scale > 0.0) {
            const double p_min = std::pow(1e-12 / scale, 1.0 / 150.0);
            if (p_min > 0.0 && p_min < 1.0 - 1e-4) {
                max_logit = static_cast<float>(std::log((1.0 - p_min) / p_min)) + 1e-2f;
            }
        }

        cudaStream_t s = resolve_stream(stream);
        const bool aligned16 =
            ((reinterpret_cast<uintptr_t>(raw_opacities) | reinterpret_cast<uintptr_t>(vis_count)) & 15u) == 0u;
        if (aligned16 && N >= 4) {
            constexpr int vec_threads = 64; // 64 * 4 = 256 splats == 1 chunk_aabb block
            const size_t n4 = (N + 3) / 4;
            const int blocks = static_cast<int>((n4 + vec_threads - 1) / vec_threads);
            mrnf_noise_injection_vec4_kernel<<<blocks, vec_threads, 0, s>>>(
                means, raw_opacities, vis_count,
                lr_mean * noise_weight, median_scale, max_logit, N, seed, chunk_aabb);
        } else {
            constexpr int threads = 256;
            const int blocks = static_cast<int>((N + threads - 1) / threads);
            mrnf_noise_injection_kernel<<<blocks, threads, 0, s>>>(
                means, raw_opacities, vis_count,
                lr_mean, noise_weight, median_scale, max_logit, N, seed, chunk_aabb);
        }
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.noise_injection");
    }

    template <bool RenderedOnly>
    __global__ void mrnf_decay_kernel(
        float* __restrict__ raw_opacities,
        float* __restrict__ log_scales,
        float opacity_decay,
        float scale_decay,
        float train_t,
        size_t N,
        const __half* __restrict__ rendered_count,
        const bool* __restrict__ free_mask) {

        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;
        if (free_mask != nullptr && free_mask[idx])
            return;

        const bool rendered = !RenderedOnly || __half2float(rendered_count[idx]) > 0.0f;
        const float t_scale = 1.0f - train_t;
        const float opacity_delta = opacity_decay * t_scale;
        // A sigmoid/logit round trip loses finite saturated logits even when
        // decay is disabled. Still repair infinities from older checkpoints.
        if ((rendered && opacity_delta != 0.0f) || isinf(raw_opacities[idx])) {
            raw_opacities[idx] = d_logit(d_sigmoid(raw_opacities[idx]) - (rendered ? opacity_delta : 0.0f));
        }
        if (rendered && scale_decay != 0.0f && t_scale > 0.0f) {
            constexpr float kSurfelDecayMinRatio = 0.04f;  // 25:1, matches NormalFlatness floor
            constexpr float kSurfelHardMinRatio = 0.025f;  // 40:1, prevents paper-thin side-view evasion
            const float decay_factor = 1.0f - scale_decay * t_scale;
            float s[3];
            for (int d = 0; d < 3; ++d) {
                s[d] = expf(log_scales[idx * 3 + d]);
            }
            const float s_max = fmaxf(s[0], fmaxf(s[1], s[2]));
            const float decay_floor = fmaxf(1e-12f, s_max * kSurfelDecayMinRatio);
            float new_s[3];
            for (int d = 0; d < 3; ++d) {
                new_s[d] = (s[d] > decay_floor) ? fmaxf(s[d] * decay_factor, decay_floor) : s[d];
            }
            const float new_s_max = fmaxf(new_s[0], fmaxf(new_s[1], new_s[2]));
            const float hard_floor = fmaxf(1e-12f, new_s_max * kSurfelHardMinRatio);
            for (int d = 0; d < 3; ++d) {
                log_scales[idx * 3 + d] = logf(fmaxf(new_s[d], hard_floor));
            }
        }
    }

    void launch_mrnf_decay(
        float* raw_opacities,
        float* log_scales,
        float opacity_decay,
        float scale_decay,
        float train_t,
        size_t N,
        void* stream,
        const __half* rendered_count,
        const bool* free_mask) {

        if (N == 0)
            return;

        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);

        if (rendered_count != nullptr) {
            mrnf_decay_kernel<true><<<blocks, threads, 0, s>>>(
                raw_opacities, log_scales,
                opacity_decay, scale_decay, train_t, N, rendered_count, free_mask);
            LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.decay_with_rendered_count");
        } else {
            mrnf_decay_kernel<false><<<blocks, threads, 0, s>>>(
                raw_opacities, log_scales,
                opacity_decay, scale_decay, train_t, N, nullptr, free_mask);
            LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.decay_without_rendered_count");
        }
    }

    __global__ void extract_axis_kernel(
        const float* __restrict__ means,
        float* __restrict__ output,
        int axis,
        size_t N) {
        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx < N)
            output[idx] = means[idx * 3 + axis];
    }

    std::pair<size_t, size_t> percentile_bounds_ranks(const size_t n, const float percentile) {
        LFS_ASSERT(n > 0);
        LFS_ASSERT_MSG(std::isfinite(percentile) && percentile >= 0.0f && percentile <= 1.0f,
                       "MRNF bounds percentile must be finite and within [0, 1]");
        LFS_ASSERT_MSG(n <= static_cast<size_t>(std::numeric_limits<int>::max()),
                       "MRNF percentile input exceeds CUB's int item-count limit");
        const size_t last = n - 1;
        const auto rank = [last](const double fraction) {
            return std::min(last, static_cast<size_t>(fraction * static_cast<double>(last)));
        };
        const double low = (1.0 - static_cast<double>(percentile)) * 0.5;
        return {rank(low), rank(1.0 - low)};
    }

    void launch_percentile_bounds(
        const float* means,
        size_t N,
        float percentile,
        MRNFBounds* bounds,
        void* stream) {

        LFS_ASSERT(bounds != nullptr);
        const auto [low_idx, high_idx] = percentile_bounds_ranks(N, percentile);
        cudaStream_t s = resolve_stream(stream);

        const int n_int = static_cast<int>(N);

        const size_t values_bytes = cuda_scratch::checked_bytes(
            N, sizeof(float), "MRNF percentile values");
        cuda_scratch::DeviceBuffer input_buffer(values_bytes, s, "mrnf.percentile.input");
        cuda_scratch::DeviceBuffer sorted_buffer(values_bytes, s, "mrnf.percentile.sorted");
        auto* d_input = input_buffer.as<float>();
        auto* d_sorted = sorted_buffer.as<float>();

        cuda_scratch::CubWorkspace cub_workspace(
            "cub::DeviceRadixSort::SortKeys", s,
            [&](void* workspace, size_t& workspace_bytes) {
                return cub::DeviceRadixSort::SortKeys(
                    workspace, workspace_bytes, d_input, d_sorted, n_int, 0, 32, s);
            });

        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);

        float h_low, h_high;
        float extents[3], centers[3];

        for (int axis = 0; axis < 3; ++axis) {
            extract_axis_kernel<<<blocks, threads, 0, s>>>(means, d_input, axis, N);
            LFS_CUDA_CHECK_MSG(cudaGetLastError(), "MRNF percentile axis extraction");
            cub_workspace.run([&](void* workspace, size_t& workspace_bytes) {
                return cub::DeviceRadixSort::SortKeys(
                    workspace, workspace_bytes, d_input, d_sorted, n_int, 0, 32, s);
            });
            LFS_CUDA_CHECK_MSG(
                cudaMemcpyAsync(&h_low, d_sorted + low_idx, sizeof(float), cudaMemcpyDeviceToHost, s),
                "MRNF percentile low readback");
            LFS_CUDA_CHECK_MSG(
                cudaMemcpyAsync(&h_high, d_sorted + high_idx, sizeof(float), cudaMemcpyDeviceToHost, s),
                "MRNF percentile high readback");
            LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(s), "MRNF percentile stream sync");

            centers[axis] = (h_low + h_high) * 0.5f;
            extents[axis] = (h_high - h_low) * 0.5f;
        }

        for (int i = 0; i < 3; ++i) {
            bounds->center[i] = centers[i];
            bounds->extent[i] = extents[i];
        }

        float sorted_ext[3] = {extents[0], extents[1], extents[2]};
        std::sort(sorted_ext, sorted_ext + 3);
        bounds->median_size = sorted_ext[1] * 2.0f;
        bounds->max_extent = sorted_ext[2];
    }

    __global__ void geomean_extent_kernel(
        const float* __restrict__ scaling_raw,
        float* __restrict__ extents,
        size_t N) {
        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;
        const float s0 = scaling_raw[idx * 3 + 0];
        const float s1 = scaling_raw[idx * 3 + 1];
        const float s2 = scaling_raw[idx * 3 + 2];
        const float g = expf((s0 + s1 + s2) * (1.0f / 3.0f));
        extents[idx] = (isfinite(g) && g > 0.0f) ? g : 0.0f;
    }

    __global__ void fill_pos_inf_kernel(float* data, size_t n) {
        const size_t i = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (i < n)
            data[i] = INFINITY;
    }

    __global__ void store_positive_median_kernel(
        const float* __restrict__ sorted,
        const int* __restrict__ count,
        float* __restrict__ out) {
        const int c = *count;
        if (c <= 0) {
            *out = 0.0f;
            return;
        }
        const float m = sorted[c / 2];
        *out = (isfinite(m) && m > 0.0f) ? m : 0.0f;
    }

    void launch_median_geomean_extent(
        const float* scaling_raw,
        size_t N,
        float* out_median,
        bool* out_valid,
        void* stream) {

        LFS_ASSERT(out_median != nullptr);
        LFS_ASSERT(out_valid != nullptr);
        *out_median = 0.0f;
        *out_valid = false;
        if (N == 0 || scaling_raw == nullptr)
            return;
        LFS_ASSERT_MSG(N <= static_cast<size_t>(std::numeric_limits<int>::max()),
                       "MRNF median-extent input exceeds CUB's int item-count limit");

        cudaStream_t s = resolve_stream(stream);
        const int n_int = static_cast<int>(N);
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);

        const size_t values_bytes = cuda_scratch::checked_bytes(
            N, sizeof(float), "MRNF median geomean extents");
        cuda_scratch::DeviceBuffer extents_buf(values_bytes, s, "mrnf.median_extent.input");
        cuda_scratch::DeviceBuffer selected_buf(values_bytes, s, "mrnf.median_extent.selected");
        cuda_scratch::DeviceBuffer sorted_buf(values_bytes, s, "mrnf.median_extent.sorted");
        cuda_scratch::DeviceBuffer count_buf(sizeof(int), s, "mrnf.median_extent.count");
        cuda_scratch::DeviceBuffer median_buf(sizeof(float), s, "mrnf.median_extent.scalar");

        auto* d_ext = extents_buf.as<float>();
        auto* d_sel = selected_buf.as<float>();
        auto* d_sorted = sorted_buf.as<float>();
        auto* d_count = count_buf.as<int>();
        auto* d_median = median_buf.as<float>();
        LFS_CUDA_CHECK_MSG(cudaMemsetAsync(d_count, 0, sizeof(int), s),
                           "MRNF median-extent count zero");
        LFS_CUDA_CHECK_MSG(cudaMemsetAsync(d_median, 0, sizeof(float), s),
                           "MRNF median-extent scalar zero");

        geomean_extent_kernel<<<blocks, threads, 0, s>>>(scaling_raw, d_ext, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.geomean_extent");
        fill_pos_inf_kernel<<<blocks, threads, 0, s>>>(d_sel, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.median_extent_fill_inf");

        // Named predicate, kept from the PR #1840 Windows fix: this CUB call sits inside a
        // host lambda, where nvcc+MSVC rejected a braced temporary. Do not inline it back.
        const positive_weight positive_pred;
        auto select_op = [&](void* workspace, size_t& workspace_bytes) {
            return cub::DeviceSelect::If(
                workspace, workspace_bytes, d_ext, d_sel, d_count,
                n_int, positive_pred, s);
        };
        size_t select_bytes = 0;
        LFS_CUDA_CHECK_MSG(select_op(nullptr, select_bytes), "MRNF median-extent select size");
        if (select_bytes > 0) {
            cuda_scratch::CubWorkspace select_ws(
                "cub::DeviceSelect::If", s, select_op);
            select_ws.run(select_op);
        } else {
            LFS_CUDA_CHECK_MSG(select_op(nullptr, select_bytes), "MRNF median-extent select");
        }

        auto sort_op = [&](void* workspace, size_t& workspace_bytes) {
            return cub::DeviceRadixSort::SortKeys(
                workspace, workspace_bytes, d_sel, d_sorted, n_int, 0, 32, s);
        };
        size_t sort_bytes = 0;
        LFS_CUDA_CHECK_MSG(sort_op(nullptr, sort_bytes), "MRNF median-extent sort size");
        if (sort_bytes > 0) {
            cuda_scratch::CubWorkspace sort_ws(
                "cub::DeviceRadixSort::SortKeys", s, sort_op);
            sort_ws.run(sort_op);
        } else {
            LFS_CUDA_CHECK_MSG(sort_op(nullptr, sort_bytes), "MRNF median-extent sort");
        }

        store_positive_median_kernel<<<1, 1, 0, s>>>(d_sorted, d_count, d_median);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.store_positive_median");
        LFS_CUDA_CHECK_MSG(
            cudaMemcpyAsync(out_median, d_median, sizeof(float), cudaMemcpyDeviceToHost, s),
            "MRNF median-extent readback");
        LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(s), "MRNF median-extent stream sync");
        *out_valid = std::isfinite(*out_median) && *out_median > 0.0f;
    }

    namespace {
        // Unsigned bits that order like the float: a larger key has larger bits.
        __host__ __device__ __forceinline__ uint32_t orderable_bits(const uint32_t bits) {
            return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
        }

        // Non-positive and NaN weights get 0, below every real key.
        __global__ void gumbel_key_bits_kernel(
            const float* __restrict__ weights,
            uint32_t* __restrict__ key_bits,
            const size_t N,
            const uint64_t seed) {
            const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
            if (idx >= N)
                return;

            const float w = weights[idx];
            if (!(w > 0.0f)) {
                key_bits[idx] = 0u;
                return;
            }

            curandStatePhilox4_32_10_t rng;
            curand_init(seed, idx, 0, &rng);
            float u = curand_uniform(&rng);
            u = fmaxf(u, 1e-10f);
            u = fminf(u, 1.0f - 1e-7f);

            key_bits[idx] = orderable_bits(__float_as_uint(-logf(-logf(u)) + logf(w)));
        }

        // Radix select state: bits decided so far, how many keys rank above
        // them, and how many of the keys equal to them are still wanted.
        struct RadixSelectState {
            uint32_t prefix;
            uint32_t remaining;
            uint32_t greater;
            uint32_t equal;
        };

        constexpr int RADIX_BITS = 8;
        constexpr int RADIX_BINS = 1 << RADIX_BITS;

        __global__ void radix_histogram_kernel(
            const uint32_t* __restrict__ keys,
            const size_t n,
            const RadixSelectState* __restrict__ state,
            const int shift,
            uint32_t* __restrict__ histogram) {
            __shared__ uint32_t local[RADIX_BINS];
            for (int bin = threadIdx.x; bin < RADIX_BINS; bin += blockDim.x)
                local[bin] = 0;
            __syncthreads();

            const uint32_t prefix = state->prefix;
            const uint32_t decided = shift + RADIX_BITS >= 32 ? 0u : (0xffffffffu << (shift + RADIX_BITS));
            const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
            for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += stride) {
                const uint32_t key = keys[i];
                if (((key ^ prefix) & decided) == 0)
                    atomicAdd(&local[(key >> shift) & (RADIX_BINS - 1)], 1u);
            }
            __syncthreads();
            for (int bin = threadIdx.x; bin < RADIX_BINS; bin += blockDim.x) {
                if (local[bin] != 0)
                    atomicAdd(&histogram[bin], local[bin]);
            }
        }

        __global__ void radix_pick_kernel(
            RadixSelectState* __restrict__ state,
            uint32_t* __restrict__ histogram,
            const int shift) {
            uint32_t above = 0;
            for (int digit = RADIX_BINS - 1; digit >= 0; --digit) {
                const uint32_t count = histogram[digit];
                if (above + count >= state->remaining) {
                    state->prefix |= static_cast<uint32_t>(digit) << shift;
                    state->remaining -= above;
                    state->greater += above;
                    state->equal = count;
                    break;
                }
                above += count;
            }
            for (int digit = 0; digit < RADIX_BINS; ++digit)
                histogram[digit] = 0;
        }

        struct KeyAbove {
            const uint32_t* keys;
            uint32_t threshold;
            __host__ __device__ bool operator()(const uint32_t i) const { return keys[i] > threshold; }
        };

        struct KeyEquals {
            const uint32_t* keys;
            uint32_t threshold;
            __host__ __device__ bool operator()(const uint32_t i) const { return keys[i] == threshold; }
        };

        __global__ void gather_key_bits_kernel(
            const uint32_t* __restrict__ keys,
            const uint32_t* __restrict__ rows,
            uint32_t* __restrict__ out,
            const size_t K) {
            const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
            if (idx < K)
                out[idx] = keys[rows[idx]];
        }

        __global__ void widen_gumbel_indices_kernel(
            const uint32_t* __restrict__ input,
            int64_t* __restrict__ output,
            size_t N) {
            const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
            if (idx < N) {
                output[idx] = static_cast<int64_t>(input[idx]);
            }
        }

        struct RadixThreshold {
            uint32_t bits = 0;
            size_t greater = 0;
            size_t equal = 0;
            size_t remaining = 0;
        };

        // The K-th largest of `keys` by 8-bit radix passes over the data:
        // a 256-bin histogram per pass instead of sorting every key.
        RadixThreshold radix_select_largest(const uint32_t* keys, const size_t n, const size_t K, const cudaStream_t s) {
            cuda_scratch::DeviceBuffer state_buffer(sizeof(RadixSelectState), s, "mrnf.topk.state");
            cuda_scratch::DeviceBuffer histogram_buffer(RADIX_BINS * sizeof(uint32_t), s, "mrnf.topk.histogram");
            auto* state = state_buffer.as<RadixSelectState>();
            auto* histogram = histogram_buffer.as<uint32_t>();
            const RadixSelectState initial{0u, static_cast<uint32_t>(K), 0u, 0u};
            LFS_CUDA_CHECK_MSG(cudaMemcpyAsync(state, &initial, sizeof(initial), cudaMemcpyHostToDevice, s),
                               "MRNF top-k state upload");
            LFS_CUDA_CHECK_MSG(cudaMemsetAsync(histogram, 0, RADIX_BINS * sizeof(uint32_t), s),
                               "MRNF top-k histogram clear");

            constexpr int threads = 256;
            int device = 0;
            int sms = 0;
            LFS_CUDA_CHECK(cudaGetDevice(&device));
            LFS_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
            const int blocks = static_cast<int>(std::min<size_t>((n + threads - 1) / threads,
                                                                 static_cast<size_t>(std::max(sms, 1)) * 8));
            for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
                radix_histogram_kernel<<<blocks, threads, 0, s>>>(keys, n, state, shift, histogram);
                LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.topk_histogram");
                radix_pick_kernel<<<1, 1, 0, s>>>(state, histogram, shift);
                LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.topk_pick");
            }
            RadixSelectState result{};
            LFS_CUDA_CHECK_MSG(cudaMemcpyAsync(&result, state, sizeof(result), cudaMemcpyDeviceToHost, s),
                               "MRNF top-k state readback");
            LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(s), "MRNF top-k state sync");
            return {result.prefix, result.greater, result.equal, result.remaining};
        }

        template <typename Predicate>
        void select_rows(const Predicate predicate, const size_t n, uint32_t* out, const cudaStream_t s) {
            cuda_scratch::DeviceBuffer count_buffer(sizeof(int), s, "mrnf.topk.selected");
            const auto rows = thrust::counting_iterator<uint32_t>(0);
            auto select = [&](void* workspace, size_t& workspace_bytes) {
                return cub::DeviceSelect::If(workspace, workspace_bytes, rows, out, count_buffer.as<int>(),
                                             static_cast<int>(n), predicate, s);
            };
            cuda_scratch::CubWorkspace workspace("cub::DeviceSelect::If", s, select);
            workspace.run(select);
        }

        // Rows of the K largest keys in descending key order, ties by ascending row,
        // as a stable descending sort of all N keys would give. Only the K winners
        // are sorted: radix select finds the threshold, DeviceSelect keeps row order.
        void write_largest_key_rows(const uint32_t* keys, const size_t N, const size_t K,
                                    int64_t* output_indices, const cudaStream_t s) {
            const auto threshold = radix_select_largest(keys, N, K, s);

            const size_t pick_bytes = cuda_scratch::checked_bytes(K, sizeof(uint32_t), "MRNF top-k picks");
            cuda_scratch::DeviceBuffer rows_buffer(pick_bytes, s, "mrnf.topk.rows");
            cuda_scratch::DeviceBuffer rows_sorted_buffer(pick_bytes, s, "mrnf.topk.rows_sorted");
            cuda_scratch::DeviceBuffer pick_keys_buffer(pick_bytes, s, "mrnf.topk.pick_keys");
            cuda_scratch::DeviceBuffer pick_keys_sorted_buffer(pick_bytes, s, "mrnf.topk.pick_keys_sorted");
            auto* rows = rows_buffer.as<uint32_t>();

            select_rows(KeyAbove{keys, threshold.bits}, N, rows, s);
            if (threshold.remaining > 0) {
                // Ties at the threshold go to the lowest rows.
                cuda_scratch::DeviceBuffer equal_buffer(
                    cuda_scratch::checked_bytes(threshold.equal, sizeof(uint32_t), "MRNF top-k ties"), s,
                    "mrnf.topk.ties");
                select_rows(KeyEquals{keys, threshold.bits}, N, equal_buffer.as<uint32_t>(), s);
                LFS_CUDA_CHECK_MSG(cudaMemcpyAsync(rows + threshold.greater, equal_buffer.as<uint32_t>(),
                                                   threshold.remaining * sizeof(uint32_t),
                                                   cudaMemcpyDeviceToDevice, s),
                                   "MRNF top-k tie rows");
            }

            constexpr int threads = 256;
            const int output_blocks = static_cast<int>((K + threads - 1) / threads);
            gather_key_bits_kernel<<<output_blocks, threads, 0, s>>>(keys, rows, pick_keys_buffer.as<uint32_t>(), K);
            LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.topk_pick_keys");

            cub::DoubleBuffer<uint32_t> key_buffers(pick_keys_buffer.as<uint32_t>(),
                                                    pick_keys_sorted_buffer.as<uint32_t>());
            cub::DoubleBuffer<uint32_t> row_buffers(rows, rows_sorted_buffer.as<uint32_t>());
            auto sort_pairs = [&](void* workspace, size_t& workspace_bytes) {
                return cub::DeviceRadixSort::SortPairsDescending(
                    workspace, workspace_bytes, key_buffers, row_buffers, static_cast<int>(K), 0, 32, s);
            };
            cuda_scratch::CubWorkspace sort_workspace("cub::DeviceRadixSort::SortPairsDescending", s, sort_pairs);
            sort_workspace.run(sort_pairs);

            widen_gumbel_indices_kernel<<<output_blocks, threads, 0, s>>>(row_buffers.Current(), output_indices, K);
            LFS_CUDA_LAUNCH_CHECK(s, "MRNF top-k uint32 output widening");
        }
    } // namespace

    void launch_gumbel_topk(
        const float* weights,
        size_t N,
        size_t K,
        uint64_t seed,
        int64_t* output_indices,
        void* stream) {

        LFS_ASSERT(K <= N);
        if (K == 0)
            return;

        LFS_ASSERT_MSG(N <= static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
                       "MRNF Gumbel input exceeds the uint32 payload contract");
        LFS_ASSERT_MSG(N <= static_cast<size_t>(std::numeric_limits<int>::max()),
                       "MRNF Gumbel input exceeds CUB's int item-count limit");

        cudaStream_t s = resolve_stream(stream);

        if (K == N) {
            auto out_ptr = thrust::device_pointer_cast(output_indices);
            // Caller may consume output_indices via a Tensor whose home stream
            // is not `s` (scratch allocated earlier). Keep the host wait.
            thrust::sequence(thrust::cuda::par.on(s), out_ptr, out_ptr + N);
            return;
        }

        // Keys for every row (4 B each); the K winners are found by radix
        // select and only they are sorted, in descending key order with ties
        // by row as a stable sort of all keys would give.
        cuda_scratch::DeviceBuffer key_buffer(
            cuda_scratch::checked_bytes(N, sizeof(uint32_t), "MRNF Gumbel keys"), s, "mrnf.gumbel.keys");
        auto* keys = key_buffer.as<uint32_t>();
        constexpr int threads = 256;
        gumbel_key_bits_kernel<<<static_cast<int>((N + threads - 1) / threads), threads, 0, s>>>(
            weights, keys, N, seed);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.gumbel_keys");

        write_largest_key_rows(keys, N, K, output_indices, s);
    }

    void launch_lowest_eligible_rows(
        const float* values,
        const bool* eligible,
        const size_t N,
        const size_t count,
        int64_t* rows,
        void* stream) {
        if (N == 0 || count == 0)
            return;
        LFS_ASSERT_MSG(N <= static_cast<size_t>(INT_MAX) && count <= N,
                       "MRNF lowest rows exceed int32 row capacity");
        const cudaStream_t s = resolve_stream(stream);
        cuda_scratch::DeviceBuffer key_buffer(
            cuda_scratch::checked_bytes(N, sizeof(uint32_t), "MRNF lowest-row keys"), s, "mrnf.lowest.keys");
        constexpr int threads = 256;
        lowest_eligible_inverted_keys_kernel<<<static_cast<int>((N + threads - 1) / threads), threads, 0, s>>>(
            values, eligible, key_buffer.as<uint32_t>(), N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.lowest_eligible_keys");
        // The largest inverted keys, ties to the lowest rows, in descending
        // inverted order: the first `count` rows of a stable ascending sort.
        write_largest_key_rows(key_buffer.as<uint32_t>(), N, count, rows, s);
    }

    __global__ void far_field_mask_kernel(
        const float* __restrict__ means,
        float centroid_x,
        float centroid_y,
        float centroid_z,
        float far_radius_sq,
        bool* __restrict__ far_out,
        size_t N) {

        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;

        const float dx = means[idx * 3 + 0] - centroid_x;
        const float dy = means[idx * 3 + 1] - centroid_y;
        const float dz = means[idx * 3 + 2] - centroid_z;
        far_out[idx] = (dx * dx + dy * dy + dz * dz) > far_radius_sq;
    }

    void launch_far_field_mask(
        const float* means,
        float centroid_x,
        float centroid_y,
        float centroid_z,
        float far_radius,
        bool* far_out,
        size_t N,
        void* stream) {

        if (N == 0)
            return;
        LFS_ASSERT(means != nullptr);
        LFS_ASSERT(far_out != nullptr);

        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        const float far_radius_sq = far_radius * far_radius;
        far_field_mask_kernel<<<blocks, threads, 0, s>>>(
            means, centroid_x, centroid_y, centroid_z, far_radius_sq, far_out, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.far_field_mask");
    }

    __global__ void ray_depth_inherit_kernel(
        float* __restrict__ state,
        const int64_t* __restrict__ parents,
        const int64_t* __restrict__ children,
        size_t K) {
        namespace rd = geosun::splat::training::ray_depth;
        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= K)
            return;
        float* const parent = state + parents[idx] * rd::kStateStride;
        float* const child = state + children[idx] * rd::kStateStride;
        if (parent[5] < 0.0f) {
            for (int k = 0; k < rd::kStateStride; ++k)
                child[k] = rd::kUnobserved;
            return;
        }
        for (int k = 0; k < 4; ++k)
            child[k] = parent[k];
        child[4] = child[5] = parent[4] = parent[5] = 0.0f;
    }

    void launch_ray_depth_inherit(
        float* state,
        const int64_t* parents,
        const int64_t* children,
        size_t K,
        void* stream) {
        if (K == 0)
            return;
        LFS_ASSERT(state != nullptr && parents != nullptr && children != nullptr);
        constexpr int threads = 256;
        const int blocks = static_cast<int>((K + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        ray_depth_inherit_kernel<<<blocks, threads, 0, s>>>(state, parents, children, K);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.ray_depth_inherit");
    }

    namespace {
        constexpr int kFreeSpaceK = 10;
        constexpr int kFreeSpaceThreads = 256;
    } // namespace

    __global__ void camera_kth_nearest_dist_kernel(
        const float* __restrict__ cam_pos,
        const int num_cams,
        const float* __restrict__ points,
        const size_t num_pts,
        float* __restrict__ out_d10) {
        const int cam_idx = blockIdx.x;
        if (cam_idx >= num_cams)
            return;

        const float cx = cam_pos[cam_idx * 3 + 0];
        const float cy = cam_pos[cam_idx * 3 + 1];
        const float cz = cam_pos[cam_idx * 3 + 2];

        float local_top[kFreeSpaceK];
#pragma unroll
        for (int k = 0; k < kFreeSpaceK; ++k)
            local_top[k] = 1.0e30f;

        for (size_t i = threadIdx.x; i < num_pts; i += blockDim.x) {
            const float px = points[i * 3 + 0];
            const float py = points[i * 3 + 1];
            const float pz = points[i * 3 + 2];
            if (!isfinite(px) || !isfinite(py) || !isfinite(pz))
                continue;
            const float dx = px - cx;
            const float dy = py - cy;
            const float dz = pz - cz;
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 <= 1.0e-6f || d2 >= local_top[kFreeSpaceK - 1])
                continue;

            int pos = kFreeSpaceK - 1;
            while (pos > 0 && d2 < local_top[pos - 1]) {
                local_top[pos] = local_top[pos - 1];
                --pos;
            }
            local_top[pos] = d2;
        }

        __shared__ float s_top[kFreeSpaceThreads][kFreeSpaceK];
#pragma unroll
        for (int k = 0; k < kFreeSpaceK; ++k)
            s_top[threadIdx.x][k] = local_top[k];
        __syncthreads();

        for (int stride = kFreeSpaceThreads >> 1; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                float merged[kFreeSpaceK];
                int a = 0;
                int b = 0;
                const float* __restrict__ lhs = s_top[threadIdx.x];
                const float* __restrict__ rhs = s_top[threadIdx.x + stride];
#pragma unroll
                for (int k = 0; k < kFreeSpaceK; ++k) {
                    if (lhs[a] <= rhs[b]) {
                        merged[k] = lhs[a++];
                    } else {
                        merged[k] = rhs[b++];
                    }
                }
#pragma unroll
                for (int k = 0; k < kFreeSpaceK; ++k)
                    s_top[threadIdx.x][k] = merged[k];
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            const float d2 = s_top[0][kFreeSpaceK - 1];
            out_d10[cam_idx] = (d2 < 1.0e29f) ? sqrtf(d2) : 0.0f;
        }
    }

    __global__ void count_points_in_capsules_kernel(
        const float* __restrict__ capsules,
        const int num_capsules,
        const float* __restrict__ points,
        const size_t num_pts,
        int* __restrict__ out_counts) {
        const int cap_idx = blockIdx.x;
        if (cap_idx >= num_capsules)
            return;

        const float ax = capsules[cap_idx * 8 + 0];
        const float ay = capsules[cap_idx * 8 + 1];
        const float az = capsules[cap_idx * 8 + 2];
        const float r_sq = capsules[cap_idx * 8 + 3];
        const float bx = capsules[cap_idx * 8 + 4];
        const float by = capsules[cap_idx * 8 + 5];
        const float bz = capsules[cap_idx * 8 + 6];
        const float abx = bx - ax;
        const float aby = by - ay;
        const float abz = bz - az;
        const float ab_len_sq = abx * abx + aby * aby + abz * abz;

        int local_cnt = 0;
        for (size_t i = threadIdx.x; i < num_pts; i += blockDim.x) {
            const float px = points[i * 3 + 0];
            const float py = points[i * 3 + 1];
            const float pz = points[i * 3 + 2];
            if (!isfinite(px) || !isfinite(py) || !isfinite(pz))
                continue;
            const float apx = px - ax;
            const float apy = py - ay;
            const float apz = pz - az;
            float t = 0.0f;
            if (ab_len_sq > 1.0e-12f) {
                t = fminf(1.0f, fmaxf(0.0f, (apx * abx + apy * aby + apz * abz) / ab_len_sq));
            }
            const float dx = apx - t * abx;
            const float dy = apy - t * aby;
            const float dz = apz - t * abz;
            if (dx * dx + dy * dy + dz * dz <= r_sq) {
                ++local_cnt;
            }
        }

        __shared__ int s_cnt[kFreeSpaceThreads];
        s_cnt[threadIdx.x] = local_cnt;
        __syncthreads();

        for (int stride = kFreeSpaceThreads >> 1; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride)
                s_cnt[threadIdx.x] += s_cnt[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0)
            out_counts[cap_idx] = s_cnt[0];
    }

    __global__ void build_mrnf_prune_mask_kernel(
        const float* __restrict__ raw_opacities,
        const float* __restrict__ rotation_raw,
        const float* __restrict__ log_scales,
        const bool* __restrict__ free_mask,
        const float raw_opacity_thresh,
        const float log_min_scale_thresh,
        const size_t N,
        bool* __restrict__ prune_mask_out) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= N)
            return;
        if (free_mask != nullptr && free_mask[i]) {
            prune_mask_out[i] = false;
            return;
        }
        const float op = raw_opacities[i];
        bool prune = (op < raw_opacity_thresh);
        if (!prune) {
            const float* const q = rotation_raw + i * 4;
            prune = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] < 1e-8f);
        }
        if (!prune) {
            const float s0 = log_scales[i * 3 + 0];
            const float s1 = log_scales[i * 3 + 1];
            const float s2 = log_scales[i * 3 + 2];
            prune = (fmaxf(s0, fmaxf(s1, s2)) < log_min_scale_thresh);
        }
        prune_mask_out[i] = prune;
    }

    void launch_build_mrnf_prune_mask(
        const float* raw_opacities,
        const float* rotation_raw,
        const float* log_scales,
        const bool* free_mask,
        const float raw_opacity_thresh,
        const float log_min_scale_thresh,
        const size_t N,
        bool* prune_mask_out,
        void* stream) {
        if (N == 0)
            return;
        LFS_ASSERT(raw_opacities != nullptr && rotation_raw != nullptr && log_scales != nullptr &&
                   prune_mask_out != nullptr);
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        build_mrnf_prune_mask_kernel<<<blocks, threads, 0, s>>>(
            raw_opacities, rotation_raw, log_scales,
            free_mask,
            raw_opacity_thresh, log_min_scale_thresh,
            N, prune_mask_out);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.build_prune_mask");
    }

    __global__ void mark_camera_free_space_prune_kernel(
        const float* __restrict__ means,
        const float* __restrict__ capsules,
        const int num_capsules,
        const size_t num_splats,
        bool* __restrict__ prune_mask,
        const bool* __restrict__ free_mask) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const bool active =
            i < num_splats && !prune_mask[i] &&
            !(free_mask != nullptr && free_mask[i]);
        float px = 0.0f, py = 0.0f, pz = 0.0f;
        if (active) {
            px = means[i * 3 + 0];
            py = means[i * 3 + 1];
            pz = means[i * 3 + 2];
        }
        bool hit = false;

        constexpr int kTile = 128;
        __shared__ float4 s_a[kTile];
        __shared__ float4 s_b[kTile];

        for (int base = 0; base < num_capsules; base += kTile) {
            const int count = min(kTile, num_capsules - base);
            if (threadIdx.x < count) {
                const int c = base + threadIdx.x;
                s_a[threadIdx.x] = make_float4(
                    capsules[c * 8 + 0], capsules[c * 8 + 1], capsules[c * 8 + 2], capsules[c * 8 + 3]);
                s_b[threadIdx.x] = make_float4(
                    capsules[c * 8 + 4], capsules[c * 8 + 5], capsules[c * 8 + 6], 0.0f);
            }
            __syncthreads();

            if (active && !hit) {
                for (int k = 0; k < count; ++k) {
                    const float4 a = s_a[k];
                    const float4 b = s_b[k];
                    const float abx = b.x - a.x;
                    const float aby = b.y - a.y;
                    const float abz = b.z - a.z;
                    const float ab_len_sq = abx * abx + aby * aby + abz * abz;
                    const float apx = px - a.x;
                    const float apy = py - a.y;
                    const float apz = pz - a.z;
                    float t = 0.0f;
                    if (ab_len_sq > 1.0e-12f) {
                        t = fminf(1.0f, fmaxf(0.0f, (apx * abx + apy * aby + apz * abz) / ab_len_sq));
                    }
                    const float dx = apx - t * abx;
                    const float dy = apy - t * aby;
                    const float dz = apz - t * abz;
                    if (dx * dx + dy * dy + dz * dz <= a.w) {
                        hit = true;
                        break;
                    }
                }
            }
            __syncthreads();
        }

        if (active && hit)
            prune_mask[i] = true;
    }

    void launch_camera_kth_nearest_dist(
        const float* cam_pos,
        const int num_cams,
        const float* points,
        const size_t num_pts,
        float* out_d10,
        void* stream) {
        if (num_cams <= 0 || num_pts == 0)
            return;
        LFS_ASSERT(cam_pos != nullptr && points != nullptr && out_d10 != nullptr);
        cudaStream_t s = resolve_stream(stream);
        camera_kth_nearest_dist_kernel<<<num_cams, kFreeSpaceThreads, 0, s>>>(
            cam_pos, num_cams, points, num_pts, out_d10);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.camera_kth_nearest_dist");
    }

    void launch_count_points_in_capsules(
        const float* capsules,
        const int num_capsules,
        const float* points,
        const size_t num_pts,
        int* out_counts,
        void* stream) {
        if (num_capsules <= 0 || num_pts == 0)
            return;
        LFS_ASSERT(capsules != nullptr && points != nullptr && out_counts != nullptr);
        cudaStream_t s = resolve_stream(stream);
        count_points_in_capsules_kernel<<<num_capsules, kFreeSpaceThreads, 0, s>>>(
            capsules, num_capsules, points, num_pts, out_counts);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.count_points_in_capsules");
    }

    void launch_mark_camera_free_space_prune(
        const float* means,
        const float* capsules,
        const int num_capsules,
        const size_t num_splats,
        bool* prune_mask,
        void* stream,
        const bool* free_mask) {
        if (num_capsules <= 0 || num_splats == 0)
            return;
        LFS_ASSERT(means != nullptr && capsules != nullptr && prune_mask != nullptr);
        const int blocks = static_cast<int>((num_splats + kFreeSpaceThreads - 1) / kFreeSpaceThreads);
        cudaStream_t s = resolve_stream(stream);
        mark_camera_free_space_prune_kernel<<<blocks, kFreeSpaceThreads, 0, s>>>(
            means, capsules, num_capsules, num_splats, prune_mask, free_mask);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.mark_camera_free_space_prune");
    }

} // namespace geosun::splat::training::mrnf_strategy
