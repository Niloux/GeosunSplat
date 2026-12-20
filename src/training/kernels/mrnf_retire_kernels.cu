/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda_error.hpp"
#include "kernel_stream.hpp"
#include "mrnf_kernels.hpp"
#include <cuda_runtime.h>

namespace geosun::splat::training::mrnf_strategy {

    // Opacity floor for reach-based retirement and keep-covered protection: splats at or above this
    // opacity are treated as solid surfaces (ranked by pure reach, and eligible for keep-covered
    // when large and occluded); fainter splats rank by peak / floor and are never spared by
    // keep-covered so front-floating haze and large translucent veils cannot persist.
    constexpr float MRNF_RETIRE_REACH_OPACITY_FLOOR = 0.35f;

    // A row's reach: clamp(peak / max(sigmoid(raw opacity), 1e-6), 0, 1).
    __device__ __forceinline__ float row_reach(const float peak, const float raw_opacity) {
        const float opacity = fmaxf(1.0f / (1.0f + expf(-raw_opacity)), 1e-6f);
        // Explicit at and above the opacity: the fast-math division need not give exactly 1 there.
        return peak >= opacity ? 1.0f : fminf(fmaxf(peak / opacity, 0.0f), 1.0f);
    }

    template <bool ClearStepPeak>
    __global__ void blend_peak_update_kernel(float* __restrict__ step_peak, float* __restrict__ peak,
                                             float* __restrict__ renders, const float peak_decay, const size_t N,
                                             float* __restrict__ rendered_count) {
        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;
        const float step = step_peak[idx];
        if constexpr (ClearStepPeak) {
            if (step != 0.0f)
                step_peak[idx] = 0.0f;
        }
        if (step > 0.0f) {
            renders[idx] += 1.0f;
            if (rendered_count)
                rendered_count[idx] += 1.0f;
        }
        peak[idx] = fmaxf(peak[idx] * peak_decay, step);
    }
    template <bool ClearStepPeak>
    __global__ void blend_peak_update_vec4_kernel(float* __restrict__ step_peak, float* __restrict__ peak,
                                                  float* __restrict__ renders, const float peak_decay, const size_t N,
                                                  float* __restrict__ rendered_count) {
        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        const size_t idx4 = idx * 4;
        if (idx4 + 3 < N) {
            const float4 s = reinterpret_cast<const float4*>(step_peak)[idx];
            if (s.x != 0.0f || s.y != 0.0f || s.z != 0.0f || s.w != 0.0f) {
                if constexpr (ClearStepPeak) {
                    reinterpret_cast<float4*>(step_peak)[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
                float4 r = reinterpret_cast<const float4*>(renders)[idx];
                if (s.x > 0.0f) r.x += 1.0f;
                if (s.y > 0.0f) r.y += 1.0f;
                if (s.z > 0.0f) r.z += 1.0f;
                if (s.w > 0.0f) r.w += 1.0f;
                reinterpret_cast<float4*>(renders)[idx] = r;
                if (rendered_count) {
                    float4 rc = reinterpret_cast<const float4*>(rendered_count)[idx];
                    if (s.x > 0.0f) rc.x += 1.0f;
                    if (s.y > 0.0f) rc.y += 1.0f;
                    if (s.z > 0.0f) rc.z += 1.0f;
                    if (s.w > 0.0f) rc.w += 1.0f;
                    reinterpret_cast<float4*>(rendered_count)[idx] = rc;
                }
            }
            float4 p = reinterpret_cast<const float4*>(peak)[idx];
            p.x = fmaxf(p.x * peak_decay, s.x);
            p.y = fmaxf(p.y * peak_decay, s.y);
            p.z = fmaxf(p.z * peak_decay, s.z);
            p.w = fmaxf(p.w * peak_decay, s.w);
            reinterpret_cast<float4*>(peak)[idx] = p;
            return;
        }
        for (size_t i = idx4; i < N; ++i) {
            const float step = step_peak[i];
            if constexpr (ClearStepPeak) {
                if (step != 0.0f)
                    step_peak[i] = 0.0f;
            }
            if (step > 0.0f) {
                renders[i] += 1.0f;
                if (rendered_count)
                    rendered_count[i] += 1.0f;
            }
            peak[i] = fmaxf(peak[i] * peak_decay, step);
        }
    }
    void launch_blend_peak_update(float* step_peak, float* peak, float* renders, const float peak_decay,
                                  const size_t N, void* stream, float* rendered_count,
                                  const bool clear_step_peak) {
        if (N == 0)
            return;
        constexpr int threads = 256;
        cudaStream_t s = resolve_stream(stream);
        const bool aligned16 =
            ((reinterpret_cast<uintptr_t>(step_peak) | reinterpret_cast<uintptr_t>(peak) |
              reinterpret_cast<uintptr_t>(renders) | reinterpret_cast<uintptr_t>(rendered_count)) &
             15u) == 0;
        if (aligned16 && N >= 4) {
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
        float* __restrict__ peak,
        float* __restrict__ renders,
        const float inv_scale,
        const size_t N,
        const int32_t* __restrict__ vis_gids,
        const size_t vis_count,
        float* __restrict__ rendered_count) {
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
            renders[idx] += 1.0f;
            if (rendered_count)
                rendered_count[idx] += 1.0f;
            const float scaled = step * inv_scale;
            if (scaled > peak[idx])
                peak[idx] = scaled;
        }
    }

    void launch_blend_peak_update_sparse(
        float* step_peak,
        float* peak,
        float* renders,
        const float inv_scale,
        const size_t N,
        const int32_t* vis_gids,
        const size_t vis_count,
        void* stream,
        float* rendered_count,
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
    __global__ void mrnf_covered_factor_kernel(
        const float* __restrict__ peak,
        const float* __restrict__ renders,
        const float* __restrict__ raw_opacities,
        const float* __restrict__ log_scales,
        float grace,
        float keep_reach,
        float log_size_floor,
        size_t N,
        float* __restrict__ factor,
        float dead_peak,
        const float* __restrict__ max_screen_share,
        float max_screen_share_limit,
        float max_needle_ratio) {

        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;
        // Within the grace: unknown, treated as visible.
        const float op = 1.0f / (1.0f + expf(-raw_opacities[idx]));
        const float r = renders[idx] >= grace ? row_reach(peak[idx], raw_opacities[idx]) : 1.0f;
        const float sx = log_scales[idx * 3 + 0];
        const float sy = log_scales[idx * 3 + 1];
        const float sz = log_scales[idx * 3 + 2];
        const float largest = fmaxf(fmaxf(sx, sy), sz);
        const float smallest = fminf(fminf(sx, sy), sz);
        const float second = (sx + sy + sz) - largest - smallest;
        const bool is_needle = (max_needle_ratio > 1.0f) && ((largest - second) > logf(max_needle_ratio));
        const bool is_dead = peak[idx] < dead_peak;
        const bool is_oversize = max_screen_share != nullptr &&
                                 max_screen_share_limit > 0.0f && max_screen_share_limit < 1.0f &&
                                 max_screen_share[idx] > max_screen_share_limit;
        factor[idx] = (!is_dead && !is_oversize && !is_needle &&
                       op >= MRNF_RETIRE_REACH_OPACITY_FLOOR && r < keep_reach && largest >= log_size_floor)
                          ? r
                          : 1.0f;
    }
    void launch_mrnf_covered_factor(
        const float* peak,
        const float* renders,
        const float* raw_opacities,
        const float* log_scales,
        float grace,
        float keep_reach,
        float log_size_floor,
        size_t N,
        float* factor,
        void* stream,
        float dead_peak,
        const float* max_screen_share,
        float max_screen_share_limit,
        float max_needle_ratio) {

        if (N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        mrnf_covered_factor_kernel<<<blocks, threads, 0, s>>>(
            peak, renders, raw_opacities, log_scales, grace, keep_reach, log_size_floor, N, factor,
            dead_peak, max_screen_share, max_screen_share_limit, max_needle_ratio);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.covered_factor");
    }

    __global__ void mrnf_retire_key_kernel(const float* __restrict__ peak, const float* __restrict__ raw_opacities,
                                           const float dead_peak, const size_t N, float* __restrict__ key) {
        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;
        const float p = peak[idx];
        // Dead rows land in [-1, -1 + dead_peak), below every live key in [0, 1].
        if (p < dead_peak) {
            key[idx] = p - 1.0f;
            return;
        }
        const float denom = fmaxf(1.0f / (1.0f + expf(-raw_opacities[idx])), MRNF_RETIRE_REACH_OPACITY_FLOOR);
        key[idx] = p >= denom ? 1.0f : fminf(fmaxf(p / denom, 0.0f), 1.0f);
    }
    void launch_mrnf_retire_key(const float* peak, const float* raw_opacities, const float dead_peak, const size_t N,
                                float* key, void* stream) {
        if (N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        mrnf_retire_key_kernel<<<blocks, threads, 0, s>>>(peak, raw_opacities, dead_peak, N, key);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.retire_key");
    }

    __device__ __forceinline__ void apply_behind_evidence_row(
        float* __restrict__ step_front,
        float* __restrict__ step_back,
        float* __restrict__ step_confirm,
        float* __restrict__ front_ema,
        float* __restrict__ back_ema,
        float* __restrict__ obs_ema,
        float* __restrict__ front_confirm,
        float* __restrict__ distrust,
        const float front_decay,
        const float back_decay,
        const float obs_decay,
        const size_t g) {
        const float sf = step_front[g];
        const float sb = step_back[g];
        const float sc = (step_confirm != nullptr) ? step_confirm[g] : 0.0f;
        if (sf == 0.0f && sb == 0.0f && sc == 0.0f)
            return;
        step_front[g] = 0.0f;
        step_back[g] = 0.0f;
        if (step_confirm != nullptr)
            step_confirm[g] = 0.0f;

        float fc = 0.0f;
        if (front_confirm != nullptr) {
            constexpr float kFrontConfirmMinStepMass = 0.08f;
            constexpr float kFrontConfirmMax = 12.0f;
            constexpr float kFrontConfirmBackDecay = 0.015f;
            constexpr float kFrontConfirmMinDecayBackMass = 0.01f;
            fc = front_confirm[g];
            if (sc >= kFrontConfirmMinStepMass && sc >= sb && isfinite(sc)) {
                fc = fminf(fc + 1.0f, kFrontConfirmMax);
            } else if (sb >= kFrontConfirmMinDecayBackMass && isfinite(sb)) {
                const float decay_w = fminf(sb * 10.0f, 1.0f);
                fc = fmaxf(0.0f, fc - kFrontConfirmBackDecay * decay_w);
            }
            front_confirm[g] = fc;
        }

        const float stot = sf + sb;
        float fe = front_ema[g];
        float be = back_ema[g];
        float oe = obs_ema[g];
        if (stot > 1e-4f && isfinite(stot)) {
            const float mf = log1pf(fmaxf(sf, 0.0f));
            const float mb = log1pf(fmaxf(sb, 0.0f));
            fe = front_decay * fe + (1.0f - front_decay) * mf;
            be = back_decay * be + (1.0f - back_decay) * mb;
            const float obs_w = fminf(stot * (1.0f / 0.05f), 1.0f);
            oe = oe + (1.0f - obs_decay) * obs_w * (1.0f - oe);
            front_ema[g] = fe;
            back_ema[g] = be;
            obs_ema[g] = oe;
        }
        const float denom = fe + be;
        const float back_ratio = (denom > 1e-8f) ? (be / denom) : 0.0f;
        const float ratio_gate = fminf(fmaxf((back_ratio - 0.70f) * (1.0f / 0.22f), 0.0f), 1.0f);
        const float mature_gate = fminf(fmaxf((oe - 0.35f) * (1.0f / 0.45f), 0.0f), 1.0f);
        const float confirm_veto =
            (front_confirm != nullptr) ? fminf(fmaxf(2.0f - fc, 0.0f), 1.0f) : 1.0f;
        distrust[g] = ratio_gate * mature_gate * confirm_veto;
    }

    __global__ void behind_evidence_update_kernel(
        float* __restrict__ step_front,
        float* __restrict__ step_back,
        float* __restrict__ step_confirm,
        float* __restrict__ front_ema,
        float* __restrict__ back_ema,
        float* __restrict__ obs_ema,
        float* __restrict__ front_confirm,
        float* __restrict__ distrust,
        const float front_decay,
        const float back_decay,
        const float obs_decay,
        const size_t N) {
        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;
        apply_behind_evidence_row(
            step_front, step_back, step_confirm, front_ema, back_ema, obs_ema, front_confirm, distrust,
            front_decay, back_decay, obs_decay, idx);
    }

    __global__ void behind_evidence_update_sparse_kernel(
        float* __restrict__ step_front,
        float* __restrict__ step_back,
        float* __restrict__ step_confirm,
        float* __restrict__ front_ema,
        float* __restrict__ back_ema,
        float* __restrict__ obs_ema,
        float* __restrict__ front_confirm,
        float* __restrict__ distrust,
        const float front_decay,
        const float back_decay,
        const float obs_decay,
        const size_t N,
        const int32_t* __restrict__ vis_gids,
        const size_t vis_count) {
        const size_t tid = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (tid >= vis_count)
            return;
        const int32_t g = vis_gids[tid];
        if (g >= 0 && static_cast<size_t>(g) < N) {
            apply_behind_evidence_row(
                step_front, step_back, step_confirm, front_ema, back_ema, obs_ema, front_confirm, distrust,
                front_decay, back_decay, obs_decay, static_cast<size_t>(g));
        }
    }

    __global__ void mark_behind_ghost_prune_kernel(
        const float* __restrict__ distrust,
        const float* __restrict__ obs_ema,
        const float min_distrust,
        const float min_obs,
        const size_t N,
        const bool* __restrict__ free_mask,
        bool* __restrict__ prune_mask) {
        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N || prune_mask[idx])
            return;
        if (free_mask && free_mask[idx]) {
            return;
        }
        if (distrust[idx] >= min_distrust && obs_ema[idx] >= min_obs) {
            prune_mask[idx] = true;
        }
    }

    void launch_behind_evidence_update(
        float* step_front,
        float* step_back,
        float* front_ema,
        float* back_ema,
        float* obs_ema,
        float* distrust,
        const float front_decay,
        const float back_decay,
        const float obs_decay,
        const size_t N,
        void* stream,
        float* step_confirm,
        float* front_confirm) {
        if (N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        behind_evidence_update_kernel<<<blocks, threads, 0, s>>>(
            step_front, step_back, step_confirm, front_ema, back_ema, obs_ema, front_confirm, distrust,
            front_decay, back_decay, obs_decay, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.behind_evidence_update");
    }

    void launch_behind_evidence_update_sparse(
        float* step_front,
        float* step_back,
        float* front_ema,
        float* back_ema,
        float* obs_ema,
        float* distrust,
        const float front_decay,
        const float back_decay,
        const float obs_decay,
        const size_t N,
        const int32_t* vis_gids,
        const size_t vis_count,
        void* stream,
        float* step_confirm,
        float* front_confirm) {
        if (N == 0 || vis_count == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((vis_count + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        behind_evidence_update_sparse_kernel<<<blocks, threads, 0, s>>>(
            step_front, step_back, step_confirm, front_ema, back_ema, obs_ema, front_confirm, distrust,
            front_decay, back_decay, obs_decay, N, vis_gids, vis_count);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.behind_evidence_update_sparse");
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
                args.renders[idx] += 1.0f;
                if (args.rendered_count != nullptr)
                    args.rendered_count[idx] += 1.0f;
                const float scaled = step_bp * args.blend_peak_inv_scale;
                if (scaled > args.blend_peak[idx])
                    args.blend_peak[idx] = scaled;
            }
        }

        // 1) Fold densification error & view coverage
        if (args.refine_weight != nullptr && args.densification_info != nullptr) {
            constexpr float kCompressPower = 0.2f;
            const float coverage = args.densification_info[idx];
            if (coverage != 0.0f) {
                if (args.coverage_views != nullptr && coverage > 0.0f)
                    args.coverage_views[idx] += 1.0f;
                args.densification_info[2 * N + idx] += coverage;
                args.densification_info[idx] = 0.0f;
            }
            const float error = args.densification_info[N + idx];
            if (error != 0.0f) {
                if (error > 0.0f) {
                    const float s = powf(error, kCompressPower);
                    args.refine_weight[idx] += s;
                    if (s > 0.0f)
                        args.densification_info[3 * N + idx] += 1.0f;
                }
                args.densification_info[N + idx] = 0.0f;
            }
        }

        // 3) Behind-surface distrust evidence update
        if (args.step_behind_front != nullptr && args.step_behind_back != nullptr &&
            args.behind_front_ema != nullptr && args.behind_back_ema != nullptr &&
            args.behind_obs_ema != nullptr && args.behind_distrust != nullptr) {
            apply_behind_evidence_row(
                args.step_behind_front, args.step_behind_back, args.step_behind_confirm,
                args.behind_front_ema, args.behind_back_ema, args.behind_obs_ema,
                args.behind_front_confirm, args.behind_distrust,
                args.behind_front_decay, args.behind_back_decay, args.behind_obs_decay,
                idx);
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

    void launch_mark_behind_ghost_prune(
        const float* distrust,
        const float* obs_ema,
        const float min_distrust,
        const float min_obs,
        const size_t num_splats,
        bool* prune_mask,
        void* stream,
        const bool* free_mask) {
        if (num_splats == 0 || !distrust || !obs_ema || !prune_mask)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((num_splats + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        mark_behind_ghost_prune_kernel<<<blocks, threads, 0, s>>>(
            distrust, obs_ema, min_distrust, min_obs, num_splats,
            free_mask, prune_mask);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.mark_behind_ghost_prune");
    }

} // namespace geosun::splat::training::mrnf_strategy
