/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

// MRNF growth at the splat cap. Growth draws by NEED, the per-view refine error relative to its mean.
// Once the model is full, each refine also frees the splats that contribute least per view (growth exchange) so
// growth keeps working until grow_until_iter, and every split keeps the parent's opacity where its two halves
// overlap.

#include "core/assert.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "kernels/mrnf_kernels.hpp"
#include "mrnf.hpp"
#include "strategy_utils.hpp"
#include "training/dataset.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace geosun::splat::training {

    namespace {

        // Share of max_cap [0, 1] the model must fill before the exchange starts; below it, growth first
        // refills the slots freed earlier.
        constexpr double MRNF_EXCHANGE_MIN_CAP_FILL = 0.98;
        // Exchange victims per refine as a share of the active splats; tapers on a cosine to 0 at grow_until_iter.
        constexpr double MRNF_EXCHANGE_SHARE = 0.05;
        // Exponent of NEED: growth and refill draw in proportion to (error / mean error)^1.5.
        // With linear coverage-weighted pixel error (no 5th-root compression), 1.5 preserves true
        // error dynamic range without extreme outlier monopolization.
        constexpr float MRNF_REFINE_NEED_POWER = 1.5f;
        // Upper clamp of error / mean error before the power, so a few outliers cannot take all growth.
        constexpr float MRNF_NEED_ERROR_MAX = 20.0f;
        // Area cap (in pixels) when combining solid reach with mean area in victim scoring.
        constexpr float MRNF_EXCHANGE_AREA_CAP = 2.0f;
        // High-NEED splats (refine_weight_max > threshold) are actively underfit and spared from exchange.
        constexpr float MRNF_EXCHANGE_NEED_PROTECT = 1.0f;
        // Share of the rows a refine already freed (pruned and retired) that it takes off its exchange quota.
        constexpr double MRNF_EXCHANGE_FREED_CREDIT = 0.5;
        // Split at the cap: factor on the longest and the smallest axis of both halves (the middle axis is kept).
        constexpr float MRNF_CAP_SPLIT_AXIS_SCALE = 0.7f;

    } // namespace

    // Adds this step's per-view error to the window with coverage weighting:
    // accumulates E = sum(w * eps) and denominator W (floored at MRNF_REFINE_MIN_COVERAGE on finalize),
    // yielding the pure coverage-weighted mean pixel error E_sum / max(W_sum, floor) with zero
    // footprint-exponent bias; also accumulates exchange view counts, coverage*peak, and coverage^2.
    void MRNF::fold_step_error(const int iter) {
        using namespace geosun::splat::core;
        const size_t n = _splat_data->active_trainable_count();
        const size_t total_n = static_cast<size_t>(_splat_data->size());
        __half* coverage_views = nullptr;
        __half* coverage_peak_sum = nullptr;
        float* coverage_sq_sum = nullptr;
        const float* step_blend_peak = nullptr;
        if (growth_exchange_active(iter)) {
            if (!_exchange_window_views.is_valid() || _exchange_window_views.numel() != n ||
                _exchange_window_views.dtype() != DataType::Float16)
                _exchange_window_views = Tensor::zeros({n}, _splat_data->means().device(), DataType::Float16);
            if (!_exchange_window_peak_sum.is_valid() || _exchange_window_peak_sum.numel() != n ||
                _exchange_window_peak_sum.dtype() != DataType::Float16)
                _exchange_window_peak_sum = Tensor::zeros({n}, _splat_data->means().device(), DataType::Float16);
            coverage_views = _exchange_window_views.ptr<__half>();
            coverage_peak_sum = _exchange_window_peak_sum.ptr<__half>();
            if (_params->use_error_map) {
                if (!_exchange_window_cov_sq.is_valid() || _exchange_window_cov_sq.numel() != n)
                    _exchange_window_cov_sq = Tensor::zeros({n}, _splat_data->means().device());
                coverage_sq_sum = _exchange_window_cov_sq.ptr<float>();
            }
            if (_step_blend_peak.is_valid() && _step_blend_peak.numel() == n &&
                _step_blend_peak.device() == _splat_data->means().device()) {
                step_blend_peak = _step_blend_peak.ptr<float>();
            }
        }
        if (_has_step_vis_gids && _step_vis_gids_model_size == total_n &&
            _refine_weight_max.device() == Device::CUDA) {
            if (_step_vis_gids.is_valid() && _step_vis_gids.numel() > 0) {
                const cudaStream_t cur_stream = geosun::splat::core::getCurrentCUDAStream();
                _step_vis_gids.sync_to_stream(cur_stream);
                _refine_weight_max.sync_to_stream(cur_stream);
                _splat_data->_densification_info.sync_to_stream(cur_stream);
                if (coverage_views != nullptr)
                    _exchange_window_views.sync_to_stream(cur_stream);
                if (coverage_peak_sum != nullptr)
                    _exchange_window_peak_sum.sync_to_stream(cur_stream);
                if (coverage_sq_sum != nullptr)
                    _exchange_window_cov_sq.sync_to_stream(cur_stream);
                if (step_blend_peak != nullptr)
                    _step_blend_peak.sync_to_stream(cur_stream);
                mrnf_strategy::launch_fold_densification_error_view_sum_and_zero_sparse(
                    _refine_weight_max.ptr<float>(),
                    _splat_data->_densification_info.ptr<float>(),
                    n,
                    _step_vis_gids.ptr<int32_t>(),
                    _step_vis_gids.numel(),
                    coverage_views,
                    cur_stream,
                    step_blend_peak,
                    coverage_peak_sum,
                    coverage_sq_sum);
                _refine_weight_max.set_stream(cur_stream);
                _splat_data->_densification_info.set_stream(cur_stream);
                if (coverage_views != nullptr)
                    _exchange_window_views.set_stream(cur_stream);
                if (coverage_peak_sum != nullptr)
                    _exchange_window_peak_sum.set_stream(cur_stream);
                if (coverage_sq_sum != nullptr)
                    _exchange_window_cov_sq.set_stream(cur_stream);
            }
            return;
        }
        const cudaStream_t cur_stream = geosun::splat::core::getCurrentCUDAStream();
        _refine_weight_max.sync_to_stream(cur_stream);
        _splat_data->_densification_info.sync_to_stream(cur_stream);
        if (coverage_views != nullptr)
            _exchange_window_views.sync_to_stream(cur_stream);
        if (coverage_peak_sum != nullptr)
            _exchange_window_peak_sum.sync_to_stream(cur_stream);
        if (coverage_sq_sum != nullptr)
            _exchange_window_cov_sq.sync_to_stream(cur_stream);
        if (step_blend_peak != nullptr)
            _step_blend_peak.sync_to_stream(cur_stream);
        mrnf_strategy::launch_fold_densification_error_view_sum_and_zero(
            _refine_weight_max.ptr<float>(),
            _splat_data->_densification_info.ptr<float>(),
            n, coverage_views, cur_stream, step_blend_peak, coverage_peak_sum, coverage_sq_sum);
        _refine_weight_max.set_stream(cur_stream);
        _splat_data->_densification_info.set_stream(cur_stream);
        if (coverage_views != nullptr)
            _exchange_window_views.set_stream(cur_stream);
        if (coverage_peak_sum != nullptr)
            _exchange_window_peak_sum.set_stream(cur_stream);
        if (coverage_sq_sum != nullptr)
            _exchange_window_cov_sq.set_stream(cur_stream);
    }

    // Normalizes the window's accumulated error by its coverage-weight denominator (row 3, floored
    // at MRNF_REFINE_MIN_COVERAGE), yielding the coverage-weighted mean pixel error per splat.
    void MRNF::average_refine_error_over_views() {
        const size_t n = static_cast<size_t>(_splat_data->size());
        if (_refine_weight_max.numel() == n) {
            mrnf_strategy::launch_refine_error_view_mean(
                _refine_weight_max.ptr<float>(), _splat_data->_densification_info.ptr<float>(), n);
        }
    }

    bool MRNF::growth_exchange_active(const int iter) const {
        // Without a finite cap growth always has budget, so there is nothing to exchange.
        return _params && _params->growth_exchange && _params->max_cap > 0 && !_topology_frozen &&
               iter < static_cast<int>(_params->grow_until_iter) &&
               iter < static_cast<int>(_params->stop_refine);
    }

    bool MRNF::at_cap(const size_t active) const {
        return _params && _params->max_cap > 0 &&
               static_cast<double>(active) >= MRNF_EXCHANGE_MIN_CAP_FILL * static_cast<double>(_params->max_cap);
    }

    // NEED: the window error over its mean among the active splats, clamped and raised to
    // MRNF_REFINE_NEED_POWER. Growth and refill draw by it, so splats go where the image is most wrong.
    void MRNF::fold_need_into_refine_weights() {
        using namespace geosun::splat::core;
        const size_t n = static_cast<size_t>(_splat_data->size());
        if (n == 0 || !_refine_weight_max.is_valid() || _refine_weight_max.numel() != n) {
            return;
        }
        if ((_refine_weight_max > 0.0f).count_nonzero() == 0) {
            return;
        }
        const size_t active = active_count();
        const float error_scale = std::max(
            (_free_mask.is_valid() ? _refine_weight_max.masked_fill(_free_mask.slice(0, 0, n), 0.0f)
                                   : _refine_weight_max)
                    .sum_scalar() /
                static_cast<float>(std::max<size_t>(active, 1)),
            std::numeric_limits<float>::min());
        mrnf_strategy::launch_fold_need(_refine_weight_max.ptr<float>(), error_scale, MRNF_NEED_ERROR_MAX,
                                        MRNF_REFINE_NEED_POWER, n);
    }

    int MRNF::exchange_warmup_windows() const {
        // Rank only after the memory has seen every training view once.
        constexpr int MIN_WINDOWS = 2;
        const size_t views = _views ? _views->size() : 0;
        const size_t every = std::max<size_t>(1, _params->refine_every);
        return std::max(MIN_WINDOWS, static_cast<int>((views + every - 1) / every));
    }

    // Exchange victims per refine: MRNF_EXCHANGE_SHARE of the active splats, tapering on a cosine to 0 at
    // grow_until_iter so the last children can settle, less MRNF_EXCHANGE_FREED_CREDIT of the rows this
    // refine freed already (pruned and retired), never below 0. Derived from the iteration and this
    // refine alone, so a resume keeps the schedule.
    size_t MRNF::exchange_quota(const int iter, const size_t active, const size_t freed) const {
        constexpr double pi = 3.14159265358979323846;
        const double end = static_cast<double>(_params->grow_until_iter);
        const double u = end > 0.0 ? std::clamp(static_cast<double>(iter) / end, 0.0, 1.0) : 1.0;
        const auto quota = static_cast<size_t>(std::floor(MRNF_EXCHANGE_SHARE * 0.5 * (1.0 + std::cos(pi * u)) *
                                                          static_cast<double>(active)));
        const auto credit = static_cast<size_t>(std::floor(MRNF_EXCHANGE_FREED_CREDIT * static_cast<double>(freed)));
        return quota > credit ? quota - credit : 0;
    }

    // A splat's contribution: its summed blend weight over about one pass over the training views,
    // with the views that saw it counted the same way. Each window adds its sums and older windows
    // fade by 1 - refine_every / views.
    void MRNF::update_exchange_importance() {
        using namespace geosun::splat::core;
        const size_t n = static_cast<size_t>(_splat_data->size());
        const Tensor window_coverage = visibility_accumulator();
        LFS_ASSERT_MSG(window_coverage.is_valid() && window_coverage.numel() == n,
                       "MRNF growth exchange: coverage does not match the splat count");
        const auto dev = _splat_data->means().device();
        // This window's covering view counts, coverage-weighted peak sums, and coverage^2 sums;
        // read before window reset.
        const Tensor window_views =
            (_exchange_window_views.is_valid() && _exchange_window_views.numel() == n &&
             _exchange_window_views.dtype() == DataType::Float16)
                ? _exchange_window_views
                : Tensor();
        const Tensor window_peak_sum =
            (_exchange_window_peak_sum.is_valid() && _exchange_window_peak_sum.numel() == n &&
             _exchange_window_peak_sum.dtype() == DataType::Float16)
                ? _exchange_window_peak_sum
                : Tensor();
        const bool track_cov_sq = _params && _params->use_error_map;
        const Tensor window_cov_sq =
            track_cov_sq
                ? (_exchange_window_cov_sq.is_valid() && _exchange_window_cov_sq.numel() == n
                       ? _exchange_window_cov_sq
                       : Tensor::zeros({n}, dev))
                : Tensor();
        reset_exchange_window_outputs();
        const size_t cap = std::max(static_cast<size_t>(_splat_data->means().capacity()), n);
        const auto make_direct_zero = [&](const DataType dtype) {
            return dev == Device::CUDA ? Tensor::zeros_direct({n}, cap, dev, dtype)
                                       : Tensor::zeros({n}, dev, dtype);
        };
        const auto make_direct_copy_f32 = [&](const Tensor& src) {
            Tensor dst = make_direct_zero(DataType::Float32);
            if (n > 0) {
                dst.copy_from(src);
            }
            return dst;
        };

        const bool first_window = !_exchange_importance_sum.is_valid();
        float keep = 0.0f;
        if (!first_window) {
            LFS_ASSERT_MSG(_exchange_importance_sum.numel() == n && _exchange_birth.numel() == n,
                           "MRNF growth exchange: importance does not match the splat count");
            const size_t views = _views ? _views->size() : 0;
            keep = views == 0 ? 0.0f
                              : std::max(0.0f, 1.0f - static_cast<float>(_params->refine_every) /
                                                          static_cast<float>(views));
        }

        float keep_imp = first_window ? 0.0f : keep;
        float keep_views = first_window ? 0.0f : keep;
        float keep_peak = first_window ? 0.0f : keep;

        if (first_window || _exchange_importance_sum.dtype() != DataType::Float16) {
            _exchange_importance_sum = make_direct_zero(DataType::Float16);
            keep_imp = 0.0f;
        }
        if (first_window || !_exchange_view_count.is_valid() || _exchange_view_count.numel() != n ||
            _exchange_view_count.dtype() != DataType::Float16) {
            _exchange_view_count = make_direct_zero(DataType::Float16);
            keep_views = 0.0f;
        }
        if (first_window || !_exchange_peak_sum.is_valid() || _exchange_peak_sum.numel() != n ||
            _exchange_peak_sum.dtype() != DataType::Float16) {
            _exchange_peak_sum = make_direct_zero(DataType::Float16);
            keep_peak = 0.0f;
        }
        if (first_window || !_exchange_birth.is_valid() || _exchange_birth.numel() != n ||
            _exchange_birth.dtype() != DataType::Float16) {
            _exchange_birth = make_direct_zero(DataType::Float16);
        }

        if (n > 0) {
            if (dev == Device::CUDA) {
                const cudaStream_t cur_stream = getCurrentCUDAStream();
                window_coverage.sync_to_stream(cur_stream);
                if (window_views.is_valid())
                    window_views.sync_to_stream(cur_stream);
                if (window_peak_sum.is_valid())
                    window_peak_sum.sync_to_stream(cur_stream);
                _exchange_importance_sum.sync_to_stream(cur_stream);
                _exchange_view_count.sync_to_stream(cur_stream);
                _exchange_peak_sum.sync_to_stream(cur_stream);
                mrnf_strategy::launch_mrnf_exchange_ema_update_fp16(
                    _exchange_importance_sum.ptr<__half>(),
                    window_coverage.ptr<float>(),
                    _exchange_view_count.ptr<__half>(),
                    window_views.is_valid() ? window_views.ptr<__half>() : nullptr,
                    _exchange_peak_sum.ptr<__half>(),
                    window_peak_sum.is_valid() ? window_peak_sum.ptr<__half>() : nullptr,
                    keep_imp,
                    keep_views,
                    keep_peak,
                    n,
                    cur_stream);
                _exchange_importance_sum.set_stream(cur_stream);
                _exchange_view_count.set_stream(cur_stream);
                _exchange_peak_sum.set_stream(cur_stream);
            } else {
                auto* imp_p = _exchange_importance_sum.ptr<__half>();
                auto* view_p = _exchange_view_count.ptr<__half>();
                auto* peak_p = _exchange_peak_sum.ptr<__half>();
                const float* wc_p = window_coverage.ptr<float>();
                const __half* wv_p = window_views.is_valid() ? window_views.ptr<__half>() : nullptr;
                const __half* wp_p = window_peak_sum.is_valid() ? window_peak_sum.ptr<__half>() : nullptr;
                for (size_t i = 0; i < n; ++i) {
                    float wc = wc_p[i];
                    const float wp = wp_p ? __half2float(wp_p[i]) : 0.0f;
                    if (std::isfinite(wp) && wp >= 65504.0f && std::isfinite(wc) && wc > 65504.0f) {
                        wc = 65504.0f;
                    }
                    float new_imp = (keep_imp > 0.0f ? __half2float(imp_p[i]) * keep_imp : 0.0f) + wc;
                    float new_ps = (keep_peak > 0.0f ? __half2float(peak_p[i]) * keep_peak : 0.0f) + wp;
                    if (std::isfinite(new_imp) && new_imp > 65504.0f) {
                        const float s = 65504.0f / new_imp;
                        new_imp = 65504.0f;
                        if (std::isfinite(new_ps)) {
                            new_ps *= s;
                        }
                    }
                    if (std::isfinite(new_ps)) {
                        new_ps = std::min(new_ps, 65504.0f);
                    }
                    imp_p[i] = __float2half(new_imp);
                    peak_p[i] = __float2half(new_ps);
                    float new_v = (keep_views > 0.0f ? __half2float(view_p[i]) * keep_views : 0.0f) +
                                  (wv_p ? __half2float(wv_p[i]) : 0.0f);
                    if (std::isfinite(new_v)) {
                        new_v = std::min(new_v, 65504.0f);
                    }
                    view_p[i] = __float2half(new_v);
                }
            }
        }

        if (track_cov_sq) {
            if (!first_window && _exchange_cov_sq_sum.is_valid() && _exchange_cov_sq_sum.numel() == n) {
                _exchange_cov_sq_sum.mul_(keep).add_(window_cov_sq);
            } else {
                _exchange_cov_sq_sum = make_direct_copy_f32(window_cov_sq);
            }
        } else {
            _exchange_cov_sq_sum = Tensor();
        }
        _exchange_windows = first_window ? 1 : (_exchange_windows + 1);
    }

    float MRNF::exchange_view_floor() const {
        // Unit floor keeps per-view area invariant to how many cameras observe a surface
        // (1-2 view rooms/alcoves/corners are not penalized vs 40-view corridors), while
        // unseen/newly-occluded splats attenuate via EMA importance decay (over floored 1.0)
        // and global blend_peak decay (bounded by MRNF_EXCHANGE_ACTIVE_DECAY_FLOOR).
        return 1.0f;
    }

    // Exchange victims: eligible splats with the lowest view-frequency-invariant solid-reach score,
    // sparing few-view solid surfaces, small sharp details, and active high-NEED regions.
    geosun::splat::core::Tensor MRNF::select_exchange_victims(
        size_t count,
        const geosun::splat::core::Tensor& excluded) {
        using namespace geosun::splat::core;
        const size_t n = static_cast<size_t>(_splat_data->size());
        LFS_ASSERT_MSG(_exchange_importance_sum.numel() == n && _exchange_birth.numel() == n,
                       "MRNF growth exchange: importance does not match the splat count");
        if (count == 0) {
            return {};
        }
        Tensor eligible = _free_mask.is_valid() ? _free_mask.slice(0, 0, n).logical_not()
                                                : Tensor::ones_bool({n}, Device::CUDA);
        if (excluded.is_valid()) {
            LFS_ASSERT_MSG(excluded.numel() == n && excluded.dtype() == DataType::Bool,
                           "MRNF growth exchange: exclusion mask does not match the splat count");
            eligible = eligible.logical_and(excluded.logical_not());
        }
        // A splat is ranked only after a full pass over the training views since its birth.
        const cudaStream_t cur_stream = getCurrentCUDAStream();
        Tensor matured = Tensor::empty({n}, Device::CUDA, DataType::Bool);
        matured.set_stream(cur_stream);
        _exchange_birth.sync_to_stream(cur_stream);
        mrnf_strategy::launch_fp16_lt_mask(
            _exchange_birth.ptr<__half>(),
            static_cast<float>(_exchange_windows - exchange_warmup_windows()),
            matured.ptr<bool>(),
            n,
            cur_stream);
        eligible = eligible.logical_and(matured);

        flush_blend_peak_scale();
        const bool has_views = _exchange_view_count.is_valid() && _exchange_view_count.numel() == n &&
                               _exchange_view_count.dtype() == DataType::Float16 &&
                               _exchange_view_count.device() == Device::CUDA;
        const bool use_peak = peak_rows_on() && _blend_peak.is_valid() &&
                              _blend_peak.numel() == n && _blend_peak.dtype() == DataType::Float16 &&
                              _blend_peak.device() == Device::CUDA;
        const bool use_exchange_peak = _exchange_peak_sum.is_valid() &&
                                       _exchange_peak_sum.numel() == n &&
                                       _exchange_peak_sum.dtype() == DataType::Float16 &&
                                       _exchange_peak_sum.device() == Device::CUDA;
        const bool use_exchange_cov_sq = _params->use_error_map &&
                                         _exchange_cov_sq_sum.is_valid() &&
                                         _exchange_cov_sq_sum.numel() == n &&
                                         _exchange_cov_sq_sum.device() == Device::CUDA;
        const bool has_opac = _splat_data->opacity_raw().is_valid() &&
                              _splat_data->opacity_raw().numel() == n &&
                              _splat_data->opacity_raw().device() == Device::CUDA;
        const bool use_need = _refine_weight_max.is_valid() &&
                              _refine_weight_max.numel() == n && _refine_weight_max.device() == Device::CUDA;

        _exchange_importance_sum.sync_to_stream(cur_stream);
        eligible.sync_to_stream(cur_stream);
        if (has_views) {
            _exchange_view_count.sync_to_stream(cur_stream);
        }
        if (use_peak) {
            _blend_peak.sync_to_stream(cur_stream);
        }
        if (use_exchange_peak) {
            _exchange_peak_sum.sync_to_stream(cur_stream);
        }
        if (use_exchange_cov_sq) {
            _exchange_cov_sq_sum.sync_to_stream(cur_stream);
        }
        if (has_opac) {
            _splat_data->opacity_raw().sync_to_stream(cur_stream);
        }
        if (use_need) {
            _refine_weight_max.sync_to_stream(cur_stream);
        }

        Tensor ranked = Tensor::empty({n}, Device::CUDA, DataType::Float32);
        ranked.set_stream(cur_stream);
        mrnf_strategy::launch_exchange_victim_scores(
            _exchange_importance_sum.ptr<__half>(),
            has_views ? _exchange_view_count.ptr<__half>() : nullptr,
            use_peak ? _blend_peak.ptr<__half>() : nullptr,
            use_need ? _refine_weight_max.ptr<float>() : nullptr,
            exchange_view_floor(),
            MRNF_EXCHANGE_AREA_CAP,
            MRNF_EXCHANGE_NEED_PROTECT,
            n,
            ranked.ptr<float>(),
            eligible.ptr<bool>(),
            cur_stream,
            use_exchange_peak ? _exchange_peak_sum.ptr<__half>() : nullptr,
            has_opac ? _splat_data->opacity_raw().ptr<float>() : nullptr,
            use_exchange_cov_sq ? _exchange_cov_sq_sum.ptr<float>() : nullptr);
        eligible.set_stream(cur_stream);

        count = std::min(count, static_cast<size_t>(eligible.count_nonzero()));
        if (count == 0) {
            return {};
        }
        Tensor victims = Tensor::empty({count}, Device::CUDA, DataType::Int64);
        victims.set_stream(cur_stream);
        mrnf_strategy::launch_lowest_eligible_rows(
            ranked.ptr<float>(), eligible.ptr<bool>(), n, count, victims.ptr<int64_t>(), cur_stream);
        return victims;
    }

    // Split at the cap: both halves keep the middle axis, so the split does not narrow the surface it
    // refines, shrink the longest and the smallest axis by MRNF_CAP_SPLIT_AXIS_SCALE, and take opacity
    // 1 - sqrt(1 - o) each: where they overlap they composite back to the parent's opacity o, so a faint
    // parent leaves faint halves. Returns the split kernel's conserve_axis_scale: that factor at the cap,
    // 0 (the ordinary split) below it.
    float MRNF::cap_split_axis_scale(const bool at_cap) {
        return at_cap ? MRNF_CAP_SPLIT_AXIS_SCALE : 0.0f;
    }

    void MRNF::record_exchange_births(const geosun::splat::core::Tensor& split_parents) {
        using namespace geosun::splat::core;
        const size_t before = _exchange_free_before_growth.numel();
        const size_t n = static_cast<size_t>(_splat_data->size());
        LFS_ASSERT_MSG(_exchange_free_before_growth.is_valid() && n >= before &&
                           _exchange_importance_sum.numel() == before && _exchange_birth.numel() == before &&
                           (!_exchange_view_count.is_valid() || _exchange_view_count.numel() == before) &&
                           (!_exchange_peak_sum.is_valid() || _exchange_peak_sum.numel() == before) &&
                           (!_exchange_cov_sq_sum.is_valid() || _exchange_cov_sq_sum.numel() == before),
                       "MRNF growth exchange: importance does not match the splat count");
        // Children landed in previously free slots or in appended rows. They start without
        // importance and are ranked once a full pass has scored them.
        Tensor born = _free_mask.is_valid()
                          ? _exchange_free_before_growth.logical_and(_free_mask.slice(0, 0, before).logical_not())
                          : Tensor::zeros_bool({before}, Device::CUDA);
        const size_t cap = std::max(static_cast<size_t>(_splat_data->means().capacity()), n);
        if (n > before) {
            born = Tensor::cat(std::vector<Tensor>{born, Tensor::ones_bool({n - before}, Device::CUDA)}, 0);
        }
        if (split_parents.is_valid() && split_parents.numel() > 0) {
            mrnf_strategy::launch_fill_index_mask(
                split_parents.ptr<int64_t>(), split_parents.numel(), born.ptr<bool>());
        }
        extend_splat_vector_with_zeros(_exchange_importance_sum, n, cap);
        extend_splat_vector_with_zeros(_exchange_view_count, n, cap);
        extend_splat_vector_with_zeros(_exchange_peak_sum, n, cap);
        extend_splat_vector_with_zeros(_exchange_cov_sq_sum, n, cap);
        extend_splat_vector_with_zeros(_exchange_birth, n, cap);
        _exchange_importance_sum.masked_fill_(born, 0.0f);
        if (_exchange_view_count.is_valid()) {
            _exchange_view_count.masked_fill_(born, 0.0f);
        }
        if (_exchange_peak_sum.is_valid()) {
            _exchange_peak_sum.masked_fill_(born, 0.0f);
        }
        if (_exchange_cov_sq_sum.is_valid()) {
            _exchange_cov_sq_sum.masked_fill_(born, 0.0f);
        }
        _exchange_birth.masked_fill_(born, std::min(static_cast<float>(_exchange_windows), 65504.0f));
        _exchange_free_before_growth = Tensor();
    }

    void MRNF::reset_exchange_window_outputs() {
        _exchange_window_views = geosun::splat::core::Tensor();
        _exchange_window_peak_sum = geosun::splat::core::Tensor();
        _exchange_window_cov_sq = geosun::splat::core::Tensor();
    }

    void MRNF::reset_exchange_state() {
        _exchange_importance_sum = geosun::splat::core::Tensor();
        _exchange_view_count = geosun::splat::core::Tensor();
        _exchange_peak_sum = geosun::splat::core::Tensor();
        _exchange_cov_sq_sum = geosun::splat::core::Tensor();
        _exchange_birth = geosun::splat::core::Tensor();
        reset_exchange_window_outputs();
        _exchange_free_before_growth = geosun::splat::core::Tensor();
        _exchange_windows = 0;
    }

} // namespace geosun::splat::training
