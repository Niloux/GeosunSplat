/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda_error.hpp"
#include "kernel_stream.hpp"
#include "mrnf_kernels.hpp"
#include "training/mrnf_fold.cuh"
#include <cuda_runtime.h>

namespace geosun::splat::training::mrnf_strategy {

    namespace {
        union Half2Bits {
            uint32_t u;
            __half2 h2;
        };

        __device__ __forceinline__ float4 load_half4_aligned(const __half* __restrict__ ptr, const size_t idx4_group) {
            const uint2 raw = reinterpret_cast<const uint2*>(ptr)[idx4_group];
            Half2Bits b0, b1;
            b0.u = raw.x;
            b1.u = raw.y;
            const float2 f01 = __half22float2(b0.h2);
            const float2 f23 = __half22float2(b1.h2);
            return make_float4(f01.x, f01.y, f23.x, f23.y);
        }

        __device__ __forceinline__ void store_half4_aligned(__half* __restrict__ ptr, const size_t idx4_group,
                                                            const float4 v) {
            Half2Bits b0, b1;
            b0.h2 = __float22half2_rn(make_float2(v.x, v.y));
            b1.h2 = __float22half2_rn(make_float2(v.z, v.w));
            reinterpret_cast<uint2*>(ptr)[idx4_group] = make_uint2(b0.u, b1.u);
        }
    } // namespace

    template <bool ClearStepPeak>
    __global__ void blend_peak_update_kernel(float* __restrict__ step_peak, __half* __restrict__ peak,
                                             __half* __restrict__ renders, const float peak_decay, const size_t N,
                                             __half* __restrict__ rendered_count) {
        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;
        const float step = step_peak[idx];
        if constexpr (ClearStepPeak) {
            if (step != 0.0f)
                step_peak[idx] = 0.0f;
        }
        if (step > 0.0f) {
            renders[idx] = __float2half_rn(fminf(__half2float(renders[idx]) + 1.0f, kMrnfCountSatFp16));
            if (rendered_count)
                rendered_count[idx] =
                    __float2half_rn(fminf(__half2float(rendered_count[idx]) + 1.0f, kMrnfCountSatFp16));
        }
        const float next_p = fminf(fmaxf(__half2float(peak[idx]) * peak_decay, step), kMrnfFp16Max);
        peak[idx] = __float2half_rn(next_p);
    }

    template <bool ClearStepPeak>
    __global__ void blend_peak_update_vec4_kernel(float* __restrict__ step_peak, __half* __restrict__ peak,
                                                  __half* __restrict__ renders, const float peak_decay, const size_t N,
                                                  __half* __restrict__ rendered_count) {
        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        const size_t idx4 = idx * 4;
        if (idx4 + 3 < N) {
            const float4 s = reinterpret_cast<const float4*>(step_peak)[idx];
            if (s.x != 0.0f || s.y != 0.0f || s.z != 0.0f || s.w != 0.0f) {
                if constexpr (ClearStepPeak) {
                    reinterpret_cast<float4*>(step_peak)[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
                float4 r = load_half4_aligned(renders, idx);
                if (s.x > 0.0f) r.x = fminf(r.x + 1.0f, kMrnfCountSatFp16);
                if (s.y > 0.0f) r.y = fminf(r.y + 1.0f, kMrnfCountSatFp16);
                if (s.z > 0.0f) r.z = fminf(r.z + 1.0f, kMrnfCountSatFp16);
                if (s.w > 0.0f) r.w = fminf(r.w + 1.0f, kMrnfCountSatFp16);
                store_half4_aligned(renders, idx, r);
                if (rendered_count) {
                    float4 rc = load_half4_aligned(rendered_count, idx);
                    if (s.x > 0.0f) rc.x = fminf(rc.x + 1.0f, kMrnfCountSatFp16);
                    if (s.y > 0.0f) rc.y = fminf(rc.y + 1.0f, kMrnfCountSatFp16);
                    if (s.z > 0.0f) rc.z = fminf(rc.z + 1.0f, kMrnfCountSatFp16);
                    if (s.w > 0.0f) rc.w = fminf(rc.w + 1.0f, kMrnfCountSatFp16);
                    store_half4_aligned(rendered_count, idx, rc);
                }
            }
            float4 p = load_half4_aligned(peak, idx);
            p.x = fminf(fmaxf(p.x * peak_decay, s.x), kMrnfFp16Max);
            p.y = fminf(fmaxf(p.y * peak_decay, s.y), kMrnfFp16Max);
            p.z = fminf(fmaxf(p.z * peak_decay, s.z), kMrnfFp16Max);
            p.w = fminf(fmaxf(p.w * peak_decay, s.w), kMrnfFp16Max);
            store_half4_aligned(peak, idx, p);
            return;
        }
        for (size_t i = idx4; i < N; ++i) {
            const float step = step_peak[i];
            if constexpr (ClearStepPeak) {
                if (step != 0.0f)
                    step_peak[i] = 0.0f;
            }
            if (step > 0.0f) {
                renders[i] = __float2half_rn(fminf(__half2float(renders[i]) + 1.0f, kMrnfCountSatFp16));
                if (rendered_count)
                    rendered_count[i] =
                        __float2half_rn(fminf(__half2float(rendered_count[i]) + 1.0f, kMrnfCountSatFp16));
            }
            peak[i] = __float2half_rn(fminf(fmaxf(__half2float(peak[i]) * peak_decay, step), kMrnfFp16Max));
        }
    }

    void launch_blend_peak_update(float* step_peak, __half* peak, __half* renders, const float peak_decay,
                                  const size_t N, void* stream, __half* rendered_count,
                                  const bool clear_step_peak) {
        if (N == 0)
            return;
        constexpr int threads = 256;
        cudaStream_t s = resolve_stream(stream);
        const bool aligned_vec =
            ((reinterpret_cast<uintptr_t>(step_peak) & 15u) == 0u) &&
            (((reinterpret_cast<uintptr_t>(peak) | reinterpret_cast<uintptr_t>(renders) |
               reinterpret_cast<uintptr_t>(rendered_count)) &
              7u) == 0u);
        if (aligned_vec && N >= 4) {
            const size_t n4 = (N + 3) / 4;
            const int blocks = static_cast<int>((n4 + threads - 1) / threads);
            if (clear_step_peak) {
                blend_peak_update_vec4_kernel<true><<<blocks, threads, 0, s>>>(
                    step_peak, peak, renders, peak_decay, N, rendered_count);
            } else {
                blend_peak_update_vec4_kernel<false><<<blocks, threads, 0, s>>>(
                    step_peak, peak, renders, peak_decay, N, rendered_count);
            }
        } else {
            const int blocks = static_cast<int>((N + threads - 1) / threads);
            if (clear_step_peak) {
                blend_peak_update_kernel<true><<<blocks, threads, 0, s>>>(
                    step_peak, peak, renders, peak_decay, N, rendered_count);
            } else {
                blend_peak_update_kernel<false><<<blocks, threads, 0, s>>>(
                    step_peak, peak, renders, peak_decay, N, rendered_count);
            }
        }
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.blend_peak_update");
    }

    template <bool ClearStepPeak>
    __global__ void blend_peak_update_sparse_kernel(
        float* __restrict__ step_peak,
        __half* __restrict__ peak,
        __half* __restrict__ renders,
        const float inv_scale,
        const size_t N,
        const int32_t* __restrict__ vis_gids,
        const size_t vis_count,
        __half* __restrict__ rendered_count) {
        const size_t tid = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (tid >= vis_count)
            return;
        const size_t idx = static_cast<size_t>(vis_gids[tid]);
        if (idx >= N)
            return;
        const float step = step_peak[idx];
        if constexpr (ClearStepPeak) {
            if (step != 0.0f)
                step_peak[idx] = 0.0f;
        }
        if (step > 0.0f) {
            renders[idx] = __float2half_rn(fminf(__half2float(renders[idx]) + 1.0f, kMrnfCountSatFp16));
            if (rendered_count)
                rendered_count[idx] =
                    __float2half_rn(fminf(__half2float(rendered_count[idx]) + 1.0f, kMrnfCountSatFp16));
            const float scaled = fminf(step * inv_scale, kMrnfFp16Max);
            if (scaled > __half2float(peak[idx]))
                peak[idx] = __float2half_rn(scaled);
        }
    }

    void launch_blend_peak_update_sparse(
        float* step_peak,
        __half* peak,
        __half* renders,
        const float inv_scale,
        const size_t N,
        const int32_t* vis_gids,
        const size_t vis_count,
        void* stream,
        __half* rendered_count,
        const bool clear_step_peak) {
        if (N == 0 || vis_count == 0 || vis_gids == nullptr)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((vis_count + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        if (clear_step_peak) {
            blend_peak_update_sparse_kernel<true><<<blocks, threads, 0, s>>>(
                step_peak, peak, renders, inv_scale, N, vis_gids, vis_count, rendered_count);
        } else {
            blend_peak_update_sparse_kernel<false><<<blocks, threads, 0, s>>>(
                step_peak, peak, renders, inv_scale, N, vis_gids, vis_count, rendered_count);
        }
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.blend_peak_update_sparse");
    }

    __global__ void scale_fp16_inplace_kernel(__half* __restrict__ data, const float scale, const size_t N) {
        const size_t i = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (i >= N)
            return;
        const float v = __half2float(data[i]);
        if (isfinite(v)) {
            const float scaled = fminf(fmaxf(v * scale, -kMrnfFp16Max), kMrnfFp16Max);
            data[i] = __float2half_rn(scaled);
        }
    }

    void launch_scale_fp16_inplace(__half* data, const float scale, const size_t N, void* stream) {
        if (data == nullptr || N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        scale_fp16_inplace_kernel<<<blocks, threads, 0, s>>>(data, scale, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.scale_fp16_inplace");
    }

    __global__ void fp16_ge_mask_kernel(const __half* __restrict__ data, const float threshold,
                                        bool* __restrict__ out, const size_t N) {
        const size_t i = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (i < N) {
            out[i] = (__half2float(data[i]) >= threshold);
        }
    }

    void launch_fp16_ge_mask(const __half* data, const float threshold, bool* out, const size_t N, void* stream) {
        if (data == nullptr || out == nullptr || N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        fp16_ge_mask_kernel<<<blocks, threads, 0, s>>>(data, threshold, out, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.fp16_ge_mask");
    }

    __global__ void fp16_lt_mask_kernel(const __half* __restrict__ data, const float threshold,
                                        bool* __restrict__ out, const size_t N) {
        const size_t i = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (i < N) {
            out[i] = (__half2float(data[i]) < threshold);
        }
    }

    void launch_fp16_lt_mask(const __half* data, const float threshold, bool* out, const size_t N, void* stream) {
        if (data == nullptr || out == nullptr || N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        fp16_lt_mask_kernel<<<blocks, threads, 0, s>>>(data, threshold, out, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.fp16_lt_mask");
    }

    __global__ void zero_float_at_indices_kernel(
        float* __restrict__ data,
        const int32_t* __restrict__ indices,
        const size_t count,
        const size_t N) {
        const size_t tid = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (tid >= count)
            return;
        const size_t idx = static_cast<size_t>(indices[tid]);
        if (idx < N && data[idx] != 0.0f)
            data[idx] = 0.0f;
    }

    void launch_zero_float_at_indices(
        float* data,
        const int32_t* indices,
        const size_t count,
        const size_t N,
        void* stream) {
        if (data == nullptr || indices == nullptr || count == 0 || N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((count + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        zero_float_at_indices_kernel<<<blocks, threads, 0, s>>>(data, indices, count, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.zero_float_at_indices");
    }

    __global__ void mrnf_retire_key_kernel(
        const __half* __restrict__ peak,
        const float* __restrict__ raw_opacities,
        const float dead_peak,
        const size_t N,
        float* __restrict__ key,
        const __half* __restrict__ exchange_peak_sum,
        const __half* __restrict__ exchange_importance_sum,
        const __half* __restrict__ exchange_view_count) {
        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;
        const float peak_raw = __half2float(peak[idx]);
        float p = isfinite(peak_raw) ? peak_raw : 0.0f;
        // Dead rows land in [-1, -1 + dead_peak), below every live key in [0, 1].
        // Checked before exchange lift so dead splats are never resurrected by stale history.
        if (p < dead_peak) {
            key[idx] = p - 1.0f;
            return;
        }
        if (exchange_peak_sum != nullptr && exchange_importance_sum != nullptr && exchange_view_count != nullptr) {
            const float ps = __half2float(exchange_peak_sum[idx]);
            const float imp = __half2float(exchange_importance_sum[idx]);
            const float v = __half2float(exchange_view_count[idx]);
            if (isfinite(ps) && isfinite(imp) && isfinite(v) && ps > 0.0f && imp > 0.0f && v > 0.0f) {
                const float w_peak = fminf(ps / imp, 1.0f);
                const float ex_p = fminf(p / MRNF_EXCHANGE_ACTIVE_DECAY_FLOOR, w_peak);
                p = fmaxf(p, ex_p);
            }
        }
        const float raw_op = raw_opacities[idx];
        const float op = isfinite(raw_op) ? (1.0f / (1.0f + expf(-raw_op))) : 1.0f;
        const float denom = fmaxf(op, MRNF_RETIRE_REACH_OPACITY_FLOOR);
        key[idx] = p >= denom ? 1.0f : fminf(fmaxf(p / denom, 0.0f), 1.0f);
    }

    void launch_mrnf_retire_key(
        const __half* peak,
        const float* raw_opacities,
        const float dead_peak,
        const size_t N,
        float* key,
        void* stream,
        const __half* exchange_peak_sum,
        const __half* exchange_importance_sum,
        const __half* exchange_view_count) {
        if (N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        mrnf_retire_key_kernel<<<blocks, threads, 0, s>>>(
            peak, raw_opacities, dead_peak, N, key,
            exchange_peak_sum, exchange_importance_sum, exchange_view_count);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.retire_key");
    }

    template <bool ClearStepPeak>
    __global__ void mrnf_post_backward_sparse_kernel(const MrnfPostBackwardSparseArgs args) {
        const size_t tid = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (tid >= args.vis_count)
            return;
        const int32_t g_i32 = args.vis_gids[tid];
        if (g_i32 < 0)
            return;
        const size_t idx = static_cast<size_t>(g_i32);
        const size_t N = args.N;
        if (idx >= N)
            return;

        // 2) Blend peak check FIRST: when trust_step_blend_peak is set, step == 0 guarantees
        // no pixel hit this splat so all per-step buffers are zero — skip 5 random DRAM reads!
        float step_bp = 0.0f;
        const bool has_peak_group =
            (args.step_blend_peak != nullptr && args.blend_peak != nullptr && args.renders != nullptr);
        if (args.step_blend_peak != nullptr) {
            step_bp = args.step_blend_peak[idx];
            if (args.trust_step_blend_peak && step_bp == 0.0f)
                return;
        }
        if (has_peak_group) {
            if constexpr (ClearStepPeak) {
                if (step_bp != 0.0f)
                    args.step_blend_peak[idx] = 0.0f;
            }
            if (step_bp > 0.0f) {
                args.renders[idx] =
                    __float2half_rn(fminf(__half2float(args.renders[idx]) + 1.0f, kMrnfCountSatFp16));
                if (args.rendered_count != nullptr) {
                    args.rendered_count[idx] = __float2half_rn(
                        fminf(__half2float(args.rendered_count[idx]) + 1.0f, kMrnfCountSatFp16));
                }
                const float scaled = fminf(step_bp * args.blend_peak_inv_scale, kMrnfFp16Max);
                if (scaled > __half2float(args.blend_peak[idx]))
                    args.blend_peak[idx] = __float2half_rn(scaled);
            }
        }

        // 1) Fold densification error & view coverage
        if (args.refine_weight != nullptr && args.densification_info != nullptr) {
            const float coverage = args.densification_info[idx];
            const float error = args.densification_info[N + idx];
            mrnf_fold_step_stats_at(
                idx, coverage, error, step_bp,
                args.refine_weight,
                args.densification_info + 2 * N,
                args.densification_info + 3 * N,
                args.coverage_views,
                args.coverage_peak_sum,
                args.coverage_sq_sum);
            if (coverage != 0.0f) {
                args.densification_info[idx] = 0.0f;
            }
            if (error != 0.0f) {
                args.densification_info[N + idx] = 0.0f;
            }
        }
    }

    void launch_mrnf_post_backward_sparse(
        const MrnfPostBackwardSparseArgs& args,
        void* stream) {
        if (args.N == 0 || args.vis_count == 0 || args.vis_gids == nullptr)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((args.vis_count + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        if (args.clear_step_peak) {
            mrnf_post_backward_sparse_kernel<true><<<blocks, threads, 0, s>>>(args);
        } else {
            mrnf_post_backward_sparse_kernel<false><<<blocks, threads, 0, s>>>(args);
        }
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.post_backward_sparse");
    }

} // namespace geosun::splat::training::mrnf_strategy
