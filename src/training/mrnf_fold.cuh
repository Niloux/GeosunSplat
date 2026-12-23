/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cmath>
#include <cstddef>

namespace geosun::splat::training {

    // Clamp per-view pixel coverage before squaring so cov^2 stays well within FP32 range.
    inline constexpr float kMrnfMaxExchangeCovForSq = 1.0e6f;

    // Single source of truth for folding one view's per-splat coverage W and weighted error sum E
    // into MRNF window accumulators across dense, sparse, post-backward, and fused AoS scatter paths.
    // Finalization divides refine_weight by max(dens_err_weight, MRNF_REFINE_MIN_COVERAGE), yielding
    // the exact coverage-weighted mean pixel error without area-power bias or far-view dilution.
    __device__ __forceinline__ void mrnf_fold_step_stats_at(
        const size_t idx,
        const float coverage,
        const float error,
        const float step_peak,
        float* __restrict__ refine_weight,
        float* __restrict__ dens_cov_sum,
        float* __restrict__ dens_err_weight,
        float* __restrict__ coverage_views,
        float* __restrict__ coverage_peak_sum,
        float* __restrict__ coverage_sq_sum) {
        const bool cov_valid = (coverage > 0.0f && isfinite(coverage));
        if (coverage != 0.0f) {
            if (cov_valid) {
                if (coverage_views != nullptr) {
                    coverage_views[idx] += 1.0f;
                }
                if (coverage_peak_sum != nullptr && step_peak > 0.0f && isfinite(step_peak)) {
                    coverage_peak_sum[idx] += coverage * step_peak;
                }
                if (coverage_sq_sum != nullptr) {
                    const float c = fminf(coverage, kMrnfMaxExchangeCovForSq);
                    coverage_sq_sum[idx] += c * c;
                }
            }
            if (dens_cov_sum != nullptr) {
                dens_cov_sum[idx] += coverage;
            }
        }
        if (error > 0.0f && isfinite(error)) {
            const float err_w = cov_valid ? coverage : 1.0f;
            if (refine_weight != nullptr) {
                refine_weight[idx] += error;
            }
            if (dens_err_weight != nullptr) {
                dens_err_weight[idx] += err_w;
            }
        }
    }

} // namespace geosun::splat::training
