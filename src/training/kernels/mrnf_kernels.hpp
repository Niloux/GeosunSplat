/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <utility>

namespace geosun::splat::training::mrnf_strategy {

    struct MRNFBounds {
        float center[3];
        float extent[3];
        float median_size;
        float max_extent;
    };

    // Edge guidance of row i is 1 + weight * score_i / median, where median is
    // the scores' positive median (0 when none is positive: factor 1) and NaN
    // scores count as 0. Null scores disable it.
    struct EdgeGuidance {
        const float* scores = nullptr;
        float median = 0.0f;
        float weight = 0.0f;
    };

    // sigmoid(raw_opacities) * (visibility > 0), masked and edge-guided.
    void launch_replace_parent_weights(
        const float* raw_opacities,
        const float* visibility,
        const bool* active_mask,
        EdgeGuidance edge_guidance,
        float* output,
        size_t N,
        void* stream = nullptr);

    // weights *= edge guidance factor.
    void launch_apply_edge_guidance(float* weights, EdgeGuidance edge_guidance, size_t N,
                                    void* stream = nullptr);

    // The `count` eligible rows with the lowest value (exchange victims and retirees): ascending value,
    // NaN last, ties by row; ineligible rows come after every eligible one.
    void launch_lowest_eligible_rows(
        const float* values,
        const bool* eligible,
        size_t N,
        size_t count,
        int64_t* rows,
        void* stream = nullptr);

    void launch_fill_index_mask(
        const int64_t* indices,
        size_t count,
        bool* mask,
        void* stream = nullptr);

    /**
     * Per-iteration exploration noise for low-opacity splats.
     *
     * weight = (1 - sigmoid(raw_opac))^150 * visible * lr_mean * noise_weight
     * means += clamp(N(0,1) * weight, -median_scale, +median_scale)
     *
     * @param means [N, 3] — positions (modified in-place)
     * @param raw_opacities [N] — raw opacity values
     * @param vis_count [N] — visibility counts (> 0 means visible)
     * @param lr_mean — current mean learning rate
     * @param noise_weight — exploration noise multiplier
     * @param median_scale — clamp range for noise
     * @param N — number of splats
     * @param seed — RNG seed
     * @param stream — CUDA stream
     */
    void launch_mrnf_noise_injection(
        float* means,
        const float* raw_opacities,
        const float* vis_count,
        float lr_mean,
        float noise_weight,
        float median_scale,
        size_t N,
        uint64_t seed,
        void* stream = nullptr,
        float* chunk_aabb = nullptr);

    /**
     * Time-dependent opacity and scale decay.
     *
     * opac = sigmoid(raw_opac) - opacity_decay * (1 - train_t)
     * scale = exp(log_scale) * (1 - scale_decay * (1 - train_t))
     *
     * @param raw_opacities [N] — raw opacities (modified in-place)
     * @param log_scales [N, 3] — log scales (modified in-place)
     * @param opacity_decay — opacity decay rate
     * @param scale_decay — scale decay rate
     * @param train_t — current training progress [0, 1]
     * @param N — number of splats
     * @param stream — CUDA stream
     */
    void launch_mrnf_decay(
        float* raw_opacities,
        float* log_scales,
        float opacity_decay,
        float scale_decay,
        float train_t,
        size_t N,
        void* stream = nullptr,
        const __half* rendered_count = nullptr,
        const bool* free_mask = nullptr);

    /**
     * Compute percentile-based bounding box on GPU.
     *
     * Finds the p-th and (1-p)-th percentiles along each axis using partial sort,
     * then computes center, extent, median_size, and max_extent.
     *
     * @param means [N, 3] — splat positions
     * @param N — number of splats
     * @param percentile — fraction for bounds (0.8 = central 80%, i.e. p10/p90)
     * @param bounds — output bounding box
     * @param stream — CUDA stream
     */
    void launch_percentile_bounds(
        const float* means,
        size_t N,
        float percentile,
        MRNFBounds* bounds,
        void* stream = nullptr);

    std::pair<size_t, size_t> percentile_bounds_ranks(size_t n, float percentile);

    // Median of geomean(exp(scaling_raw)); out_valid is false when no usable extent remains.
    void launch_median_geomean_extent(
        const float* scaling_raw,
        size_t N,
        float* out_median,
        bool* out_valid,
        void* stream = nullptr);

    /**
     * Gumbel-top-k sampling — weighted sampling without replacement.
     *
     * key[i] = -log(-log(U)) + log(weight[i])
     * selected = top_k(key, K)
     *
     * Rows with non-positive or NaN weight are picked only when K exceeds
     * the positive rows. Output is in descending key order.
     *
     * @param weights [N] — sampling weights (non-negative)
     * @param N — total number of elements
     * @param K — number of samples to draw
     * @param seed — RNG seed
     * @param output_indices [K] — output: selected indices
     * @param stream — CUDA stream
     */
    void launch_gumbel_topk(
        const float* weights,
        size_t N,
        size_t K,
        uint64_t seed,
        int64_t* output_indices,
        void* stream = nullptr);

    void launch_far_field_mask(
        const float* means,
        float centroid_x,
        float centroid_y,
        float centroid_z,
        float far_radius,
        bool* far_out,
        size_t N,
        void* stream = nullptr);

    // Ray-depth rows (lfs/training/ray_depth_step.cuh) of split children: anchor and baseline spread from the
    // parent, fresh moments for both, as the parent's other optimizer state is reset too.
    void launch_ray_depth_inherit(
        float* state,
        const int64_t* parents,
        const int64_t* children,
        size_t K,
        void* stream = nullptr);

    // Opacity floor for reach-based retirement and exchange scoring:
    // splats at or above this opacity are treated as solid surfaces (ranked by pure reach);
    // fainter splats rank by peak / floor so front-floating haze and large translucent veils
    // cannot outscore solid geometry.
    inline constexpr float MRNF_RETIRE_REACH_OPACITY_FLOOR = 0.35f;
    // Active-epoch peak decay floor derived from peak_half_life_steps = max(800, 0.75 * N_views):
    // under per-epoch shuffled sampling (InfiniteRandomSampler), a 1-view splat's inter-visit gap
    // spans [1, 2 * N_views - 1] (triangular distribution; worst-case decay 2^(-8/3) = 0.1575).
    // Floor 0.20 covers gaps up to 1.74 * N_views (~96.7% of 1-view cross-epoch transitions, and
    // >= 79% reach even at the 2 * N_views tail) while bounding newly-occluded grace to ~1.74 epochs
    // independent of prior view count v_0.
    inline constexpr float MRNF_EXCHANGE_ACTIVE_DECAY_FLOOR = 0.20f;

    // Minimum accumulated pixel coverage floor when normalizing coverage-weighted window error.
    inline constexpr float MRNF_REFINE_MIN_COVERAGE = 0.5f;

    // Growth at the cap (mrnf_growth_kernels.cu).
    // Folds one view of a [4, N] densification_info into the window. Rows 0 and 1 hold this view's
    // coverage W and weighted error sum E, row 2 the window coverage sum, and row 3 the coverage-weight
    // denominator for views with error > 0. Adds E to refine_weight and W (or 1 when W <= 0) to row 3
    // so finalize computes the exact coverage-weighted mean pixel error E_sum / max(W_sum, floor)
    // without far-view dilution, 5th-root floor inflation, or large-footprint outlier amplification.
    // With coverage_views / coverage_peak_sum / coverage_sq_sum, also accumulates view counts,
    // coverage * step_blend_peak, and coverage^2 for contraharmonic exchange.
    void launch_fold_densification_error_view_sum_and_zero(
        float* refine_weight,
        float* densification_info,
        size_t N,
        __half* coverage_views = nullptr,
        void* stream = nullptr,
        const float* step_blend_peak = nullptr,
        float* coverage_peak_sum = nullptr,
        float* coverage_sq_sum = nullptr);

    void launch_fold_densification_error_view_sum_and_zero_sparse(
        float* refine_weight,
        float* densification_info,
        size_t N,
        const int32_t* vis_gids,
        size_t vis_count,
        __half* coverage_views = nullptr,
        void* stream = nullptr,
        const float* step_blend_peak = nullptr,
        float* coverage_peak_sum = nullptr,
        float* coverage_sq_sum = nullptr);

    // Fused per-step sparse MRNF post-backward over a single vis_gids pass:
    // combines fold_densification_error_view_sum_and_zero_sparse + blend_peak_update_sparse
    // in one launch. Any optional group with null pointers is skipped.
    struct MrnfPostBackwardSparseArgs {
        size_t N = 0;
        const int32_t* vis_gids = nullptr;
        size_t vis_count = 0;

        // Group 1: step densification error fold + zero
        float* refine_weight = nullptr;
        float* densification_info = nullptr;
        __half* coverage_views = nullptr;
        float* coverage_peak_sum = nullptr;
        float* coverage_sq_sum = nullptr;

        // Group 2: blend peak update
        float* step_blend_peak = nullptr;
        __half* blend_peak = nullptr;
        __half* renders = nullptr;
        __half* rendered_count = nullptr;
        float blend_peak_inv_scale = 1.0f;
        bool clear_step_peak = false;
        // When true and step_blend_peak != nullptr, step_blend_peak[g] == 0 guarantees
        // no pixel hit splat g so densification_info is also zero.
        bool trust_step_blend_peak = false;
    };

    void launch_mrnf_post_backward_sparse(
        const MrnfPostBackwardSparseArgs& args,
        void* stream = nullptr);

    // refine_weight = refine_weight / max(row 3 coverage weight, MRNF_REFINE_MIN_COVERAGE) when row 3 > 0.
    void launch_refine_error_view_mean(
        float* refine_weight,
        const float* densification_info,
        size_t N,
        void* stream = nullptr);

    size_t sort_int64_temp_bytes(size_t count);

    void launch_sort_int64(
        const int64_t* in,
        int64_t* out,
        size_t count,
        void* temp_storage,
        size_t temp_bytes,
        void* stream = nullptr);

    // Need-guided growth: turns the refine window's error into NEED in place,
    //   need = min(error / error_scale, error_max)^power; non-positive and NaN errors give 0.
    void launch_fold_need(
        float* error_inout,
        float error_scale,
        float error_max,
        float power,
        size_t N,
        void* stream = nullptr);

    // Growth exchange victim score: eff_reach * sqrt(min(eff_area, area_cap)), where
    // eff_area = min(cov_sq_sum / importance_sum, importance_sum / view_floor) when cov_sq_sum is provided
    // (contraharmonic mean: view-frequency invariant and immune to far-view dilution, while still
    // attenuating unseen splats as EMA importance_sum decays), falling back to importance_sum / v.
    // eff_peak = min(blend_peak / MRNF_EXCHANGE_ACTIVE_DECAY_FLOOR, w_peak) (w_peak = min(peak_cov_sum / importance_sum, 1))
    // caps single-pixel pinhole spikes by coverage-weighted peak, then normalizes by solid opacity
    // max(sigmoid(raw_opacities), MRNF_RETIRE_REACH_OPACITY_FLOOR). Also clears eligible_inout[i] when
    // refine_need[i] > need_protect_threshold.
    // Fused FP16 EMA update for exchange importance, view count, and coverage-weighted peak sum.
    // Rescales (importance_sum, peak_sum) jointly when new_imp > 65504 so w_peak = peak_sum / importance_sum
    // stays scale-invariant with zero FP16 overflow and zero transient FP32 allocations.
    void launch_mrnf_exchange_ema_update_fp16(
        __half* importance_sum,
        const float* window_coverage,
        __half* view_count,
        const __half* window_views,
        __half* peak_sum,
        const float* window_peak_sum,
        float keep_imp,
        float keep_views,
        float keep_peak,
        size_t N,
        void* stream = nullptr);

    void launch_exchange_victim_scores(
        const __half* importance_sum,
        const __half* views,
        const __half* blend_peak,
        const float* refine_need,
        float view_floor,
        float area_cap,
        float need_protect_threshold,
        size_t N,
        float* out_scores,
        bool* eligible_inout,
        void* stream = nullptr,
        const __half* peak_cov_sum = nullptr,
        const float* raw_opacities = nullptr,
        const float* cov_sq_sum = nullptr);

    // Edge-map scoring: normalize per-view accumulated edge weight by per-splat pixel coverage.
    void launch_normalize_edge_by_coverage(
        float* view_scores,
        const float* coverage,
        float min_coverage,
        size_t N,
        void* stream = nullptr);

    // Edge-map scoring: add normalized per-view scores into score_sum and accumulate per-splat
    // coverage weights (when weight_by_visibility is true) or visible view counts (when false).
    void launch_accumulate_edge_scores(
        const float* view_scores,
        const float* visibility,
        float* score_sum,
        float* view_counts,
        size_t N,
        void* stream = nullptr,
        bool weight_by_visibility = false);

    // Edge-map scoring: divide accumulated edge scores by each splat's accumulated weight/count.
    void launch_finalize_edge_scores(
        float* scores_inout,
        const float* view_counts,
        size_t N,
        void* stream = nullptr,
        float min_weight = 1.0f);

    // Retire quota (mrnf_retire_kernels.cu).
    // Peak blend weight, one launch per training step after the backward: renders += 1 where step_peak > 0,
    // peak = max(peak x peak_decay, step_peak), and step_peak is cleared for the next step.
    // GUT also records the renders in the current refinement window when requested.
    void launch_blend_peak_update(
        float* step_peak,
        __half* peak,
        __half* renders,
        float peak_decay,
        size_t N,
        void* stream = nullptr,
        __half* rendered_count = nullptr,
        bool clear_step_peak = true);

    void launch_blend_peak_update_sparse(
        float* step_peak,
        __half* peak,
        __half* renders,
        float inv_scale,
        size_t N,
        const int32_t* vis_gids,
        size_t vis_count,
        void* stream = nullptr,
        __half* rendered_count = nullptr,
        bool clear_step_peak = true);

    void launch_scale_fp16_inplace(
        __half* data,
        float scale,
        size_t N,
        void* stream = nullptr);

    void launch_fp16_ge_mask(
        const __half* data,
        float threshold,
        bool* out,
        size_t N,
        void* stream = nullptr);

    void launch_fp16_lt_mask(
        const __half* data,
        float threshold,
        bool* out,
        size_t N,
        void* stream = nullptr);

    void launch_zero_float_at_indices(
        float* data,
        const int32_t* indices,
        size_t count,
        size_t N,
        void* stream = nullptr);

    // Retire rank key, ascending: peak - 1 for a dead row (peak < dead_peak), so dead rows come first, by peak;
    // opacity-normalized reach for every other row. When warm 1-epoch exchange stats
    // (exchange_peak_sum, exchange_importance_sum, exchange_view_count) are provided, effective peak is
    // lifted via max(peak, min(peak / MRNF_EXCHANGE_ACTIVE_DECAY_FLOOR, min(peak_sum / importance_sum, 1)))
    // so few-view active solid surfaces do not lose reach to global step-based half-life decay while
    // newly-occluded splats still decay promptly without multi-epoch freezing.
    void launch_mrnf_retire_key(
        const __half* peak,
        const float* raw_opacities,
        float dead_peak,
        size_t N,
        float* key,
        void* stream = nullptr,
        const __half* exchange_peak_sum = nullptr,
        const __half* exchange_importance_sum = nullptr,
        const __half* exchange_view_count = nullptr);

    // Camera-trajectory free-space envelope kernels.
    void launch_camera_kth_nearest_dist(
        const float* cam_pos,
        int num_cams,
        const float* points,
        size_t num_pts,
        float* out_d10,
        void* stream = nullptr);

    void launch_count_points_in_capsules(
        const float* capsules,
        int num_capsules,
        const float* points,
        size_t num_pts,
        int* out_counts,
        void* stream = nullptr);

    void launch_build_mrnf_prune_mask(
        const float* raw_opacities,
        const float* rotation_raw,
        const float* log_scales,
        const bool* free_mask,
        float raw_opacity_thresh,
        float log_min_scale_thresh,
        size_t N,
        bool* prune_mask_out,
        void* stream = nullptr);

    void launch_mark_camera_free_space_prune(
        const float* means,
        const float* capsules,
        int num_capsules,
        size_t num_splats,
        bool* prune_mask,
        void* stream = nullptr,
        const bool* free_mask = nullptr);
} // namespace geosun::splat::training::mrnf_strategy
