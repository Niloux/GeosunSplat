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

    enum class LossChannel : size_t {
        Total = 0,
        Photo = 1,
        Grad = 2,
        Depth = 3,
        Mask = 4,
        Normal = 5,
        Tv = 6,
        Count = 7,
    };

    inline constexpr size_t kLossChannelCount = static_cast<size_t>(LossChannel::Count);

    enum class EvalPlotMetric : int {
        Psnr = 0,
        Ssim = 1,
        DepthAbsRel = 2,
        NormalDeg = 3,
        Flip = 4,
        Lpips = 5,
        Count = 6,
    };

    struct AxisRange {
        double min_val = 0.0;
        double max_val = 1.0;
        bool valid = false;
    };

    struct PlotXViewState {
        bool auto_follow = true;
        double x_min = 0.0;
        double x_max = 1.0;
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

    inline int formatCompactValueTick(double value, char* buff, int size, void* /*user_data*/) {
        if (!buff || size <= 0)
            return 0;
        if (!std::isfinite(value))
            return std::snprintf(buff, static_cast<size_t>(size), "0");
        const double av = std::abs(value);
        if (av == 0.0)
            return std::snprintf(buff, static_cast<size_t>(size), "0");
        if (av >= 100.0)
            return std::snprintf(buff, static_cast<size_t>(size), "%.0f", value);
        if (av >= 10.0)
            return std::snprintf(buff, static_cast<size_t>(size), "%.1f", value);
        if (av >= 1.0)
            return std::snprintf(buff, static_cast<size_t>(size), "%.2f", value);
        if (av >= 0.01)
            return std::snprintf(buff, static_cast<size_t>(size), "%.3f", value);
        if (av >= 0.001)
            return std::snprintf(buff, static_cast<size_t>(size), "%.4f", value);
        return std::snprintf(buff, static_cast<size_t>(size), "%.0e", value);
    }

    inline bool hasMeaningfulData(std::span<const float> ys, float eps = 1e-6f) noexcept {
        for (const float v : ys) {
            if (std::isfinite(v) && std::abs(v) > eps) {
                return true;
            }
        }
        return false;
    }

    inline void downsampleChannelMean(
        std::span<const float> src,
        size_t max_pts,
        std::vector<float>& out) {
        const size_t n = src.size();
        if (n == 0) {
            out.clear();
            return;
        }
        if (max_pts < 3 || n <= max_pts) {
            out.assign(src.begin(), src.end());
            return;
        }
        out.resize(max_pts);
        out[0] = src[0];
        out[max_pts - 1] = src[n - 1];
        const size_t inner_bins = max_pts - 2;
        const size_t inner_n = n - 2;
        for (size_t b = 0; b < inner_bins; ++b) {
            const size_t s = 1 + (b * inner_n) / inner_bins;
            const size_t e = std::max(s + 1, 1 + ((b + 1) * inner_n) / inner_bins);
            double sum = 0.0;
            size_t cnt = 0;
            for (size_t i = s; i < e; ++i) {
                if (std::isfinite(src[i])) {
                    sum += static_cast<double>(src[i]);
                    ++cnt;
                }
            }
            out[b + 1] = (cnt > 0)
                             ? static_cast<float>(sum / static_cast<double>(cnt))
                             : std::numeric_limits<float>::quiet_NaN();
        }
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

    inline std::pair<size_t, size_t> visibleIndexWindow(
        std::span<const float> xs,
        double x_min,
        double x_max) noexcept {
        const size_t n = xs.size();
        if (n == 0)
            return {0, 0};
        if (!(std::isfinite(x_min) && std::isfinite(x_max)) || x_max <= x_min)
            return {0, n};

        const auto it_lo = std::lower_bound(xs.begin(), xs.end(), static_cast<float>(x_min));
        const auto it_hi = std::upper_bound(xs.begin(), xs.end(), static_cast<float>(x_max));
        size_t s = static_cast<size_t>(std::distance(xs.begin(), it_lo));
        size_t e = static_cast<size_t>(std::distance(xs.begin(), it_hi));

        // Include immediate bracketing points when the zoomed window spans fewer than 2 samples,
        // so segments crossing the viewport keep accurate vertical bounds.
        if (e <= s || (e - s) < 2) {
            if (s > 0)
                --s;
            if (e < n)
                ++e;
        }
        if (s >= e)
            return {0, n};
        return {s, std::min(e, n)};
    }

    inline AxisRange computeVisiblePaddedRange(
        std::span<const float> xs,
        std::span<const float> ys,
        double x_min,
        double x_max,
        double pad_frac,
        double min_half_span,
        std::optional<double> clamp_min = std::nullopt) noexcept {
        const size_t n = std::min(xs.size(), ys.size());
        if (n == 0)
            return {};
        const auto [s, e] = visibleIndexWindow(xs.subspan(0, n), x_min, x_max);
        auto r = computePaddedRange(ys.subspan(s, e - s), pad_frac, min_half_span, clamp_min);
        if (!r.valid)
            r = computePaddedRange(ys.subspan(0, n), pad_frac, min_half_span, clamp_min);
        return r;
    }

    inline AxisRange computeVisibleLogRange(
        std::span<const float> xs,
        std::span<const float> ys,
        double x_min,
        double x_max,
        double floor_val = 1e-6,
        double pad_decades = 0.14) noexcept {
        const size_t n = std::min(xs.size(), ys.size());
        if (n == 0)
            return {};
        const double safe_floor = std::max(1e-7, floor_val);
        const auto scan = [&](size_t s, size_t e) noexcept -> AxisRange {
            AxisRange out{};
            double lo = 0.0;
            double hi = 0.0;
            for (size_t i = s; i < e; ++i) {
                const float v = ys[i];
                if (!std::isfinite(v) || static_cast<double>(v) < safe_floor)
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
            double log_lo = std::log10(lo);
            double log_hi = std::log10(hi);
            const double span = log_hi - log_lo;
            if (span < 0.35) {
                const double mid = 0.5 * (log_lo + log_hi);
                log_lo = mid - 0.25;
                log_hi = mid + 0.25;
            } else {
                const double pad = std::max(span * std::max(0.0, pad_decades), 0.08);
                log_lo -= pad;
                log_hi += pad;
            }
            out.min_val = std::max(safe_floor * 0.5, std::pow(10.0, log_lo));
            out.max_val = std::max(out.min_val * 2.0, std::pow(10.0, log_hi));
            return out;
        };
        const auto [s, e] = visibleIndexWindow(xs.subspan(0, n), x_min, x_max);
        auto r = scan(s, e);
        if (!r.valid)
            r = scan(0, n);
        return r;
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

    inline AxisRange computeVisibleMrnfRange(
        std::span<const float> xs,
        std::span<const float> splats_m,
        double x_min,
        double x_max,
        double cap_m,
        bool& out_show_cap_line) noexcept {
        const size_t n = std::min(xs.size(), splats_m.size());
        if (n == 0) {
            out_show_cap_line = false;
            return {};
        }
        const auto [s, e] = visibleIndexWindow(xs.subspan(0, n), x_min, x_max);
        auto r = computeMrnfRange(splats_m.subspan(s, e - s), cap_m, out_show_cap_line);
        if (!r.valid)
            r = computeMrnfRange(splats_m.subspan(0, n), cap_m, out_show_cap_line);
        return r;
    }

    inline std::array<float, 3> computeCurveCardWidths(
        float avail_w,
        float gap,
        bool show_eval,
        int expanded_card) noexcept {
        const float w = std::max(120.0f, avail_w);
        const int exp = (expanded_card == 1 && !show_eval) ? -1 : expanded_card;
        if (exp >= 0 && exp <= 2) {
            std::array<float, 3> out{0.0f, 0.0f, 0.0f};
            out[static_cast<size_t>(exp)] = w;
            return out;
        }
        if (show_eval) {
            const float inner = std::max(120.0f, w - gap * 2.0f);
            const float w0 = std::floor(inner * 0.48f);
            const float w1 = std::floor(inner * 0.26f);
            const float w2 = std::max(80.0f, inner - w0 - w1);
            return {w0, w1, w2};
        }
        const float inner = std::max(120.0f, w - gap);
        const float w0 = std::floor(inner * 0.65f);
        const float w2 = std::max(80.0f, inner - w0);
        return {w0, 0.0f, w2};
    }

    inline std::vector<EvalPlotMetric> collectAvailableEvalMetrics(
        std::span<const app::EvalHistoryRecord> history,
        const std::optional<app::EvalSummary>& last_eval) {
        bool has_depth = last_eval.has_value() && last_eval->depth_absrel.has_value() &&
                         std::isfinite(*last_eval->depth_absrel);
        bool has_normal = last_eval.has_value() && last_eval->normal_angle_deg.has_value() &&
                          std::isfinite(*last_eval->normal_angle_deg);
        bool has_flip = last_eval.has_value() && last_eval->flip.has_value() &&
                        std::isfinite(*last_eval->flip);
        bool has_lpips = last_eval.has_value() && last_eval->lpips.has_value() &&
                         std::isfinite(*last_eval->lpips);
        for (const auto& pt : history) {
            if (pt.depth_absrel.has_value() && std::isfinite(*pt.depth_absrel))
                has_depth = true;
            if (pt.normal_angle_deg.has_value() && std::isfinite(*pt.normal_angle_deg))
                has_normal = true;
            if (pt.flip.has_value() && std::isfinite(*pt.flip))
                has_flip = true;
            if (pt.lpips.has_value() && std::isfinite(*pt.lpips))
                has_lpips = true;
        }
        std::vector<EvalPlotMetric> out;
        out.reserve(6);
        out.push_back(EvalPlotMetric::Psnr);
        out.push_back(EvalPlotMetric::Ssim);
        if (has_depth)
            out.push_back(EvalPlotMetric::DepthAbsRel);
        if (has_normal)
            out.push_back(EvalPlotMetric::NormalDeg);
        if (has_flip)
            out.push_back(EvalPlotMetric::Flip);
        if (has_lpips)
            out.push_back(EvalPlotMetric::Lpips);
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
        double effective_ips = 0.0;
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
        out.effective_ips = (out.total_ms > 1e-6) ? (1000.0 / out.total_ms) : 0.0;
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
