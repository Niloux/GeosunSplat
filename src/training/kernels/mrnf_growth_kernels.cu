/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "kernel_stream.hpp"
#include "mrnf_kernels.hpp"
#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>

namespace geosun::splat::training::mrnf_strategy {

    namespace {

        // Exponent applied to each view's per-splat error sum before it enters the window, so a large
        // footprint cannot outweigh a high error per pixel.
        constexpr float REFINE_ERROR_COMPRESS_VIEW_POWER = 0.2f;

    } // namespace

    __global__ void fold_need_kernel(float* __restrict__ error, const float error_scale, const float error_max,
                                     const float power, const size_t N) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= N)
            return;
        const float e = error[i];
        error[i] = e > 0.0f ? powf(fminf(e / error_scale, error_max), power) : 0.0f;
    }

    void launch_fold_need(float* error_inout, const float error_scale, const float error_max, const float power,
                          const size_t N, void* stream) {
        if (N == 0)
            return;
        LFS_ASSERT_MSG(error_scale > 0.0f, "need error scale must be positive");
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        fold_need_kernel<<<blocks, threads, 0, s>>>(error_inout, error_scale, error_max, power, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.fold_need");
    }

    __global__ void fold_densification_error_view_sum_and_zero_kernel(
        float* __restrict__ refine_weight,
        float* __restrict__ densification_info,
        size_t N,
        float* __restrict__ coverage_views,
        const float* __restrict__ step_blend_peak,
        float* __restrict__ coverage_peak_sum) {

        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;

        const float coverage = densification_info[idx];
        if (coverage > 0.0f) {
            if (coverage_views != nullptr)
                coverage_views[idx] += 1.0f;
            if (coverage_peak_sum != nullptr && step_blend_peak != nullptr && isfinite(coverage)) {
                const float sp = step_blend_peak[idx];
                if (sp > 0.0f && isfinite(sp))
                    coverage_peak_sum[idx] += coverage * sp;
            }
        }
        const float error = densification_info[N + idx];
        const float s = error > 0.0f ? powf(error, REFINE_ERROR_COMPRESS_VIEW_POWER) : 0.0f;
        refine_weight[idx] += s;
        if (s > 0.0f)
            densification_info[3 * N + idx] += 1.0f;
        densification_info[2 * N + idx] += coverage;
        densification_info[idx] = 0.0f;
        densification_info[N + idx] = 0.0f;
    }

    void launch_fold_densification_error_view_sum_and_zero(
        float* refine_weight,
        float* densification_info,
        size_t N,
        float* coverage_views,
        void* stream,
        const float* step_blend_peak,
        float* coverage_peak_sum) {
        if (N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        fold_densification_error_view_sum_and_zero_kernel<<<blocks, threads, 0, s>>>(
            refine_weight, densification_info, N, coverage_views, step_blend_peak, coverage_peak_sum);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.fold_densification_error_view_sum_and_zero");
    }

    __global__ void fold_densification_error_view_sum_and_zero_sparse_kernel(
        float* __restrict__ refine_weight,
        float* __restrict__ densification_info,
        size_t N,
        const int32_t* __restrict__ vis_gids,
        size_t vis_count,
        float* __restrict__ coverage_views,
        const float* __restrict__ step_blend_peak,
        float* __restrict__ coverage_peak_sum) {

        const size_t tid = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (tid >= vis_count)
            return;
        const size_t idx = static_cast<size_t>(vis_gids[tid]);
        if (idx >= N)
            return;

        const float coverage = densification_info[idx];
        if (coverage > 0.0f) {
            if (coverage_views != nullptr)
                coverage_views[idx] += 1.0f;
            if (coverage_peak_sum != nullptr && step_blend_peak != nullptr && isfinite(coverage)) {
                const float sp = step_blend_peak[idx];
                if (sp > 0.0f && isfinite(sp))
                    coverage_peak_sum[idx] += coverage * sp;
            }
        }
        const float error = densification_info[N + idx];
        const float s = error > 0.0f ? powf(error, REFINE_ERROR_COMPRESS_VIEW_POWER) : 0.0f;
        refine_weight[idx] += s;
        if (s > 0.0f)
            densification_info[3 * N + idx] += 1.0f;
        densification_info[2 * N + idx] += coverage;
        densification_info[idx] = 0.0f;
        densification_info[N + idx] = 0.0f;
    }

    void launch_fold_densification_error_view_sum_and_zero_sparse(
        float* refine_weight,
        float* densification_info,
        size_t N,
        const int32_t* vis_gids,
        size_t vis_count,
        float* coverage_views,
        void* stream,
        const float* step_blend_peak,
        float* coverage_peak_sum) {
        if (N == 0 || vis_count == 0 || vis_gids == nullptr)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((vis_count + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        fold_densification_error_view_sum_and_zero_sparse_kernel<<<blocks, threads, 0, s>>>(
            refine_weight, densification_info, N, vis_gids, vis_count, coverage_views,
            step_blend_peak, coverage_peak_sum);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.fold_densification_error_view_sum_and_zero_sparse");
    }

    __global__ void refine_error_view_mean_kernel(
        float* __restrict__ refine_weight,
        const float* __restrict__ densification_info,
        size_t N) {

        const size_t idx = threadIdx.x + blockIdx.x * static_cast<size_t>(blockDim.x);
        if (idx >= N)
            return;
        refine_weight[idx] /= fmaxf(densification_info[3 * N + idx], 1.0f);
    }

    void launch_refine_error_view_mean(
        float* refine_weight,
        const float* densification_info,
        size_t N,
        void* stream) {
        if (N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        refine_error_view_mean_kernel<<<blocks, threads, 0, s>>>(refine_weight, densification_info, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.error_view_mean");
    }

    size_t sort_int64_temp_bytes(const size_t count) {
        if (count <= 1)
            return 0;
        size_t temp_bytes = 0;
        LFS_CUDA_CHECK_MSG(
            cub::DeviceRadixSort::SortKeys(
                nullptr, temp_bytes, static_cast<const int64_t*>(nullptr),
                static_cast<int64_t*>(nullptr), count),
            "training.mrnf.sort_int64 temp query");
        return temp_bytes;
    }

    void launch_sort_int64(
        const int64_t* in,
        int64_t* out,
        const size_t count,
        void* temp_storage,
        size_t temp_bytes,
        void* stream) {
        if (count == 0)
            return;
        cudaStream_t s = resolve_stream(stream);
        if (count == 1) {
            if (in != out) {
                LFS_CUDA_CHECK_MSG(
                    cudaMemcpyAsync(out, in, sizeof(int64_t), cudaMemcpyDeviceToDevice, s),
                    "training.mrnf.sort_int64 single copy");
            }
            return;
        }
        LFS_CUDA_CHECK_MSG(
            cub::DeviceRadixSort::SortKeys(temp_storage, temp_bytes, in, out, count, 0, 64, s),
            "training.mrnf.sort_int64");
    }

    __global__ void exchange_victim_scores_kernel(
        const float* __restrict__ importance_sum,
        const float* __restrict__ views,
        const float* __restrict__ blend_peak,
        const float* __restrict__ refine_need,
        const float view_floor,
        const float area_cap,
        const float need_protect_threshold,
        const size_t N,
        float* __restrict__ out_scores,
        bool* __restrict__ eligible_inout,
        const float* __restrict__ peak_cov_sum,
        const float* __restrict__ raw_opacities) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= N)
            return;

        if (eligible_inout != nullptr && refine_need != nullptr) {
            const float need = refine_need[i];
            if (isfinite(need) && need > need_protect_threshold)
                eligible_inout[i] = false;
        }

        const bool has_views = (views != nullptr);
        if (has_views && !isfinite(views[i])) {
            out_scores[i] = 0.0f;
            return;
        }
        const float raw_v = has_views ? fmaxf(views[i], 0.0f) : view_floor;
        const float v = has_views ? fmaxf(raw_v, view_floor) : view_floor;
        const float imp = isfinite(importance_sum[i]) ? fmaxf(importance_sum[i], 0.0f) : 0.0f;
        const float mean_area = imp / fmaxf(v, 1e-6f);
        if (blend_peak != nullptr || peak_cov_sum != nullptr) {
            if (peak_cov_sum != nullptr && !isfinite(peak_cov_sum[i])) {
                out_scores[i] = 0.0f;
                return;
            }
            float eff_peak = 0.0f;
            if (peak_cov_sum != nullptr && imp > 0.0f) {
                const float ps = peak_cov_sum[i];
                if (ps > 0.0f) {
                    const float w_peak = fminf(ps / imp, 1.0f);
                    if (blend_peak != nullptr) {
                        // Intentionally capped at w_peak (unlike mrnf_retire_key_kernel's max(p, ex_p))
                        // so a single-pixel pinhole spike cannot shield a mostly-occluded splat from exchange.
                        const float bp = isfinite(blend_peak[i]) ? fmaxf(blend_peak[i], 0.0f) : 0.0f;
                        eff_peak = fminf(bp / MRNF_EXCHANGE_ACTIVE_DECAY_FLOOR, w_peak);
                    } else {
                        eff_peak = w_peak * (has_views ? fminf(raw_v, 1.0f) : 1.0f);
                    }
                } else if (blend_peak != nullptr) {
                    // Degenerate case (imp > 0 with unpopulated step_blend_peak): fall back to blend_peak.
                    const float bp = blend_peak[i];
                    if (isfinite(bp) && bp > 0.0f)
                        eff_peak = bp;
                }
            } else if (peak_cov_sum == nullptr && blend_peak != nullptr) {
                const float bp = blend_peak[i];
                if (isfinite(bp) && bp > 0.0f)
                    eff_peak = bp;
            }
            float eff_reach = eff_peak;
            if (raw_opacities != nullptr) {
                const float raw_op = raw_opacities[i];
                const float op = isfinite(raw_op) ? (1.0f / (1.0f + expf(-raw_op))) : 1.0f;
                const float denom = fmaxf(op, MRNF_RETIRE_REACH_OPACITY_FLOOR);
                eff_reach = (eff_peak >= denom) ? 1.0f : fminf(fmaxf(eff_peak / denom, 0.0f), 1.0f);
            }
            const float score = eff_reach * sqrtf(fminf(mean_area, area_cap));
            out_scores[i] = isfinite(score) ? score : 0.0f;
        } else {
            const float vis_factor = has_views ? fminf(raw_v, 1.0f) : 1.0f;
            const float score = vis_factor * mean_area;
            out_scores[i] = isfinite(score) ? score : 0.0f;
        }
    }

    void launch_exchange_victim_scores(
        const float* importance_sum,
        const float* views,
        const float* blend_peak,
        const float* refine_need,
        const float view_floor,
        const float area_cap,
        const float need_protect_threshold,
        const size_t N,
        float* out_scores,
        bool* eligible_inout,
        void* stream,
        const float* peak_cov_sum,
        const float* raw_opacities) {
        if (N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        exchange_victim_scores_kernel<<<blocks, threads, 0, s>>>(
            importance_sum, views, blend_peak, refine_need, view_floor, area_cap, need_protect_threshold, N,
            out_scores, eligible_inout, peak_cov_sum, raw_opacities);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.exchange_victim_scores");
    }

    __global__ void normalize_edge_by_coverage_kernel(
        float* __restrict__ view_scores,
        const float* __restrict__ coverage,
        const float min_coverage,
        const size_t N) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= N)
            return;
        const float s = view_scores[i];
        const float c = coverage[i];
        if (s > 0.0f && isfinite(s) && c > 0.0f && isfinite(c)) {
            view_scores[i] = s / fmaxf(c, min_coverage);
        }
    }

    void launch_normalize_edge_by_coverage(
        float* view_scores,
        const float* coverage,
        const float min_coverage,
        const size_t N,
        void* stream) {
        if (N == 0 || coverage == nullptr)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        normalize_edge_by_coverage_kernel<<<blocks, threads, 0, s>>>(view_scores, coverage, min_coverage, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.normalize_edge_by_coverage");
    }

    __global__ void accumulate_edge_scores_kernel(
        const float* __restrict__ view_scores,
        const float* __restrict__ visibility,
        float* __restrict__ score_sum,
        float* __restrict__ view_counts,
        const size_t N) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= N)
            return;
        const float s = view_scores[i];
        const bool pos = (s > 0.0f && isfinite(s));
        if (pos) {
            score_sum[i] += s;
        }
        const bool vis = pos || (visibility != nullptr && visibility[i] > 0.0f && isfinite(visibility[i]));
        if (vis) {
            view_counts[i] += 1.0f;
        }
    }

    void launch_accumulate_edge_scores(
        const float* view_scores,
        const float* visibility,
        float* score_sum,
        float* view_counts,
        const size_t N,
        void* stream) {
        if (N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        accumulate_edge_scores_kernel<<<blocks, threads, 0, s>>>(
            view_scores, visibility, score_sum, view_counts, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.accumulate_edge_scores");
    }

    __global__ void finalize_edge_scores_kernel(
        float* __restrict__ scores_inout,
        const float* __restrict__ view_counts,
        const size_t N) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= N)
            return;
        const float c = (view_counts != nullptr && isfinite(view_counts[i])) ? fmaxf(view_counts[i], 1.0f) : 1.0f;
        scores_inout[i] /= c;
    }

    void launch_finalize_edge_scores(
        float* scores_inout,
        const float* view_counts,
        const size_t N,
        void* stream) {
        if (N == 0)
            return;
        constexpr int threads = 256;
        const int blocks = static_cast<int>((N + threads - 1) / threads);
        cudaStream_t s = resolve_stream(stream);
        finalize_edge_scores_kernel<<<blocks, threads, 0, s>>>(scores_inout, view_counts, N);
        LFS_CUDA_LAUNCH_CHECK(s, "training.mrnf.finalize_edge_scores");
    }

} // namespace geosun::splat::training::mrnf_strategy
