/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "app/training_session.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace geosun::splat::gui::telemetry {

    struct AxisRange {
        double min_val = 0.0;
        double max_val = 1.0;
        bool valid = false;
    };

    inline int formatIterTick(double value, char* buff, int size, void* /*user_data*/) {
        if (!buff || size <= 0)
            return 0;
        if (!std::isfinite(value)) {
            return std::snprintf(buff, static_cast<size_t>(size), "0");
        }
        const double av = std::abs(value);
        if (av >= 1000000.0) {
            const double m = value * 1e-6;
            if (std::abs(m - std::round(m)) < 0.05) {
                return std::snprintf(buff, static_cast<size_t>(size), "%.0fM", m);
            }
            return std::snprintf(buff, static_cast<size_t>(size), "%.1fM", m);
        }
        if (av >= 1000.0) {
            const double k = value * 1e-3;
            if (std::abs(k - std::round(k)) < 0.05) {
                return std::snprintf(buff, static_cast<size_t>(size), "%.0fk", k);
            }
            return std::snprintf(buff, static_cast<size_t>(size), "%.1fk", k);
        }
        return std::snprintf(buff, static_cast<size_t>(size), "%.0f", value);
    }

    inline void computeSeriesEma(std::span<const float> src, float alpha, std::vector<float>& out) {
        out.resize(src.size());
        if (src.empty())
            return;
        const float a = std::clamp(alpha, 0.0f, 1.0f);
        bool initialized = false;
        float cur = 0.0f;
        for (size_t i = 0; i < src.size(); ++i) {
            const float v = src[i];
            if (std::isfinite(v)) {
                cur = initialized ? ((1.0f - a) * cur + a * v) : v;
                initialized = true;
            }
            out[i] = initialized ? cur : std::numeric_limits<float>::quiet_NaN();
        }
    }

    inline bool hasNegativeFinite(std::span<const float> ys) noexcept {
        for (const float v : ys) {
            if (std::isfinite(v) && v < -1e-7f) {
                return true;
            }
        }
        return false;
    }

    inline AxisRange computePaddedRange(
        std::span<const float> ys,
        double pad_frac,
        double min_half_span,
        std::optional<double> clamp_min = std::nullopt) noexcept {
        AxisRange out{};
        double lo = 0.0;
        double hi = 0.0;
        for (const float v : ys) {
            if (!std::isfinite(v))
                continue;
            const double d = static_cast<double>(v);
            if (!out.valid) {
                lo = d;
                hi = d;
                out.valid = true;
            } else {
                lo = std::min(lo, d);
                hi = std::max(hi, d);
            }
        }
        if (!out.valid)
            return out;

        const double safe_half = std::max(1e-6, min_half_span);
        const double span = hi - lo;
        if (span < safe_half * 0.25) {
            const double mid = 0.5 * (lo + hi);
            lo = mid - safe_half;
            hi = mid + safe_half;
        } else {
            const double pad = std::max(span * std::max(0.0, pad_frac), safe_half * 0.2);
            lo -= pad;
            hi += pad;
        }
        if (clamp_min.has_value()) {
            lo = std::max(lo, *clamp_min);
            if (hi <= lo + 1e-6) {
                hi = lo + safe_half * 2.0;
            }
        }
        out.min_val = lo;
        out.max_val = hi;
        return out;
    }

    inline AxisRange mergeRanges(const AxisRange& a, const AxisRange& b) noexcept {
        if (!a.valid)
            return b;
        if (!b.valid)
            return a;
        return AxisRange{
            .min_val = std::min(a.min_val, b.min_val),
            .max_val = std::max(a.max_val, b.max_val),
            .valid = true,
        };
    }

    inline AxisRange computeMrnfRange(
        std::span<const float> splats_m,
        double cap_m,
        bool& out_show_cap_line) noexcept {
        out_show_cap_line = false;
        AxisRange out{};
        double lo = 0.0;
        double hi = 0.0;
        for (const float v : splats_m) {
            if (!std::isfinite(v))
                continue;
            const double d = static_cast<double>(v);
            if (!out.valid) {
                lo = d;
                hi = d;
                out.valid = true;
            } else {
                lo = std::min(lo, d);
                hi = std::max(hi, d);
            }
        }
        if (!out.valid)
            return out;

        if (std::isfinite(cap_m) && cap_m > 1e-6 && hi >= cap_m * 0.65) {
            out_show_cap_line = true;
            hi = std::max(hi, cap_m);
        }
        const double span = hi - lo;
        const double min_half = std::max(0.05, hi * 0.05);
        if (span < min_half * 0.5) {
            const double mid = 0.5 * (lo + hi);
            lo = std::max(0.0, mid - min_half);
            hi = mid + min_half;
        } else {
            const double pad = std::max(span * 0.10, min_half * 0.25);
            lo = std::max(0.0, lo - pad);
            hi += pad;
        }
        out.min_val = lo;
        out.max_val = hi;
        return out;
    }

    inline app::EvalMode evalModeFromUiIndex(int idx) noexcept {
        switch (idx) {
        case 0:
            return app::EvalMode::Off;
        case 1:
            return app::EvalMode::Periodic;
        case 2:
        default:
            return app::EvalMode::FinalOnly;
        }
    }

    inline int evalModeToUiIndex(app::EvalMode mode) noexcept {
        switch (mode) {
        case app::EvalMode::Off:
            return 0;
        case app::EvalMode::Periodic:
            return 1;
        case app::EvalMode::FinalOnly:
            return 2;
        }
        return 2;
    }

    struct VramBreakdownInput {
        size_t device_total_bytes = 0;
        size_t device_used_bytes = 0;
        bool dxgi_valid = false;
        size_t process_used_bytes = 0;
        size_t process_budget_bytes = 0;

        size_t model_bytes = 0;
        size_t optimizer_bytes = 0;
        size_t arena_mapped_bytes = 0;
        size_t arena_peak_bytes = 0;
        size_t prefetcher_viewer_bytes = 0;

        int64_t splat_count = 0;
        bool is_training_model = false;
    };

    struct VramBreakdown {
        bool valid = false;
        bool dxgi_valid = false;
        size_t device_total_bytes = 0;
        size_t device_used_bytes = 0;
        size_t process_used_bytes = 0;
        size_t process_budget_bytes = 0;
        size_t other_process_bytes = 0;

        size_t model_bytes = 0;
        size_t optimizer_bytes = 0;
        size_t arena_mapped_bytes = 0;
        size_t arena_peak_bytes = 0;
        size_t prefetcher_viewer_bytes = 0;
        size_t runtime_overhead_bytes = 0;
        size_t tracked_total_bytes = 0;

        int64_t splat_count = 0;
        double bytes_per_splat = 0.0;
    };

    inline VramBreakdown computeVramBreakdown(const VramBreakdownInput& in) noexcept {
        VramBreakdown out{};
        out.valid = (in.device_total_bytes > 0);
        out.dxgi_valid = in.dxgi_valid;
        out.device_total_bytes = in.device_total_bytes;
        out.device_used_bytes = std::min(in.device_used_bytes, in.device_total_bytes);
        out.process_budget_bytes = in.process_budget_bytes;

        out.model_bytes = in.model_bytes;
        out.optimizer_bytes = in.optimizer_bytes;
        out.arena_mapped_bytes = in.arena_mapped_bytes;
        out.arena_peak_bytes = in.arena_peak_bytes;
        out.prefetcher_viewer_bytes = in.prefetcher_viewer_bytes;
        out.tracked_total_bytes =
            in.model_bytes + in.optimizer_bytes + in.arena_mapped_bytes + in.prefetcher_viewer_bytes;

        if (in.dxgi_valid) {
            out.process_used_bytes = std::max(in.process_used_bytes, out.tracked_total_bytes);
            out.runtime_overhead_bytes = (out.process_used_bytes > out.tracked_total_bytes)
                                             ? (out.process_used_bytes - out.tracked_total_bytes)
                                             : 0u;
        } else {
            out.process_used_bytes = out.tracked_total_bytes;
            out.runtime_overhead_bytes = 0u;
        }

        out.other_process_bytes = (out.device_used_bytes > out.process_used_bytes)
                                      ? (out.device_used_bytes - out.process_used_bytes)
                                      : 0u;

        out.splat_count = std::max<int64_t>(0, in.splat_count);
        if (out.splat_count > 0) {
            const size_t per_splat_pool = in.is_training_model
                                              ? (in.model_bytes + in.optimizer_bytes)
                                              : in.model_bytes;
            out.bytes_per_splat =
                static_cast<double>(per_splat_pool) / static_cast<double>(out.splat_count);
        }
        return out;
    }

    struct StepTimingStage {
        const char* name = "";
        double ms = 0.0;
        double pct = 0.0;
        bool is_bottleneck = false;
    };

    struct StepTimingInput {
        bool gpu_valid = false;
        double raster_fwd_ms = 0.0;
        double loss_ms = 0.0;
        double raster_bwd_ms = 0.0;
        double optim_ms = 0.0;
        double densify_amortized_ms = 0.0;
        double gpu_step_total_ms = 0.0;
        double prefetch_wait_ms = 0.0;
        double wall_step_ms = 0.0;
    };

    struct StepTimingSummary {
        bool valid = false;
        double total_ms = 0.0;
        double gpu_total_ms = 0.0;
        int bottleneck_index = -1;
        std::array<StepTimingStage, 7> stages{};
    };

    inline StepTimingSummary buildStepTimingSummary(const StepTimingInput& in) noexcept {
        auto clean = [](double v) noexcept -> double {
            return (std::isfinite(v) && v > 0.0) ? v : 0.0;
        };

        StepTimingSummary out{};
        out.stages = {{
            StepTimingStage{"光栅前向", clean(in.raster_fwd_ms), 0.0, false},
            StepTimingStage{"光栅反向", clean(in.raster_bwd_ms), 0.0, false},
            StepTimingStage{"损失计算", clean(in.loss_ms), 0.0, false},
            StepTimingStage{"优化与正则", clean(in.optim_ms), 0.0, false},
            StepTimingStage{"致密化均摊", clean(in.densify_amortized_ms), 0.0, false},
            StepTimingStage{"预取等待", clean(in.prefetch_wait_ms), 0.0, false},
            StepTimingStage{"调度与争抢", 0.0, 0.0, false},
        }};

        const double stage_gpu_sum =
            out.stages[0].ms + out.stages[1].ms + out.stages[2].ms + out.stages[3].ms;
        out.gpu_total_ms = std::max(clean(in.gpu_step_total_ms), stage_gpu_sum);

        const double measured_sum = stage_gpu_sum + out.stages[4].ms + out.stages[5].ms;
        const double wall_ms = clean(in.wall_step_ms);
        const double accounted_wall = out.gpu_total_ms + out.stages[4].ms + out.stages[5].ms;
        out.stages[6].ms = (wall_ms > accounted_wall) ? (wall_ms - accounted_wall) : 0.0;

        const double denom = measured_sum + out.stages[6].ms;
        out.total_ms = std::max(wall_ms, denom);
        if ((!in.gpu_valid && wall_ms <= 1e-6) || denom <= 1e-9) {
            out.valid = false;
            out.bottleneck_index = -1;
            return out;
        }

        out.valid = true;
        double max_ms = -1.0;
        int max_idx = -1;
        for (size_t i = 0; i < out.stages.size(); ++i) {
            out.stages[i].pct = std::clamp((out.stages[i].ms / denom) * 100.0, 0.0, 100.0);
            if (out.stages[i].ms > max_ms) {
                max_ms = out.stages[i].ms;
                max_idx = static_cast<int>(i);
            }
        }
        if (max_idx >= 0 && max_ms > 0.0) {
            out.bottleneck_index = max_idx;
            out.stages[static_cast<size_t>(max_idx)].is_bottleneck = true;
        }
        return out;
    }

} // namespace geosun::splat::gui::telemetry
