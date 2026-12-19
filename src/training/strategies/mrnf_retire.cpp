/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

// MRNF retire quota and keep covered, both read from the peak rows: the largest blend weight each splat
// reached in a recent view and its renders since birth. At the cap, each refine frees the splats that
// never reach a photo or show the least of their opacity, and large splats hidden behind others are
// spared the decay they cannot undo.

#include "core/tensor/internal/cuda_stream_context.hpp"
#include "kernels/mrnf_kernels.hpp"
#include "mrnf.hpp"
#include "strategy_utils.hpp"
#include "training/dataset.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace geosun::splat::training {

    namespace {

        // Retirees per refine as a share of the live splats, from the first refine at the cap,
        // tapering linearly to 0 at grow_until_iter.
        constexpr float MRNF_RETIRE_SHARE = 0.015f;
        // Renders [steps] since birth before a splat can retire or count as covered.
        constexpr float MRNF_RETIRE_GRACE = 30.0f;
        // Half-life [steps] of the running peak blend weight.
        constexpr float MRNF_PEAK_HALF_LIFE_STEPS = 800.0f;
        // Reach [0, 1] below which a splat is covered: its best recent view saw less than this share
        // of its opacity.
        constexpr float MRNF_COVERED_REACH = 0.5f;
        // Keep covered applies to splats whose largest axis is at least this many times the live median.
        constexpr float MRNF_KEEP_COVERED_SIZE_FACTOR = 6.0f;
        // Peak blend weight below which a splat is dead: the retire quota takes dead splats first.
        constexpr float MRNF_RETIRE_DEAD_PEAK = 0.01f;

    } // namespace

    bool MRNF::peak_rows_on() const {
        return _params && !_topology_frozen;
    }

    double MRNF::peak_half_life_steps() const {
        constexpr double kBaseHalfLife = static_cast<double>(MRNF_PEAK_HALF_LIFE_STEPS);
        if (_views && _views->size() > 0) {
            return std::max(kBaseHalfLife, 0.75 * static_cast<double>(_views->size()));
        }
        return kBaseHalfLife;
    }

    int MRNF::min_retire_iter() const {
        if (_params && _views && _views->size() > 1000) {
            const int half_epoch = static_cast<int>(_views->size() / 2);
            const int quarter_grow = static_cast<int>(_params->grow_until_iter) / 4;
            return std::max(0, std::min(half_epoch, quarter_grow));
        }
        return 0;
    }

    void MRNF::flush_blend_peak_scale() {
        if (_blend_peak_scale == 1.0) {
            return;
        }
        if (_blend_peak.is_valid() && _blend_peak.numel() > 0) {
            const cudaStream_t cur_stream = geosun::splat::core::getCurrentCUDAStream();
            _blend_peak.sync_to_stream(cur_stream);
            _blend_peak.mul_(static_cast<float>(_blend_peak_scale));
            _blend_peak.set_stream(cur_stream);
        }
        _blend_peak_scale = 1.0;
    }

    void MRNF::ensure_peak_rows() {
        using namespace geosun::splat::core;
        const size_t n = _splat_data ? static_cast<size_t>(_splat_data->size()) : 0;
        const bool track_history = peak_rows_on();
        if (!track_history) {
            _blend_peak_scale = 1.0;
        } else if (_blend_peak.is_valid() && _blend_peak.numel() != n) {
            flush_blend_peak_scale();
        }
        const auto device = _splat_data->means().device();
        const size_t capacity = std::max(static_cast<size_t>(_splat_data->means().capacity()), n);
        for (auto* row : {&_blend_peak, &_step_blend_peak, &_renders}) {
            // GUT still needs the current view's visibility for shape regularization after refinement.
            const bool track_step = row == &_step_blend_peak && _params != nullptr;
            if (!track_history && !track_step) {
                *row = Tensor();
            } else if (!row->is_valid() || row->ndim() != 1 || row->numel() > n) {
                *row = device == Device::CUDA ? Tensor::zeros_direct({n}, capacity, device)
                                              : zero_splat_vector(n, device);
            } else if (row->numel() < n) {
                extend_splat_vector_with_zeros(*row, n, capacity);
            }
        }
    }

    geosun::splat::core::Tensor MRNF::blend_peak_scratch(const int /*iter*/) {
        if (!_params || !_splat_data || _splat_data->size() == 0) {
            return {};
        }
        ensure_peak_rows();
        return _step_blend_peak;
    }

    void MRNF::ensure_behind_distrust_rows() {
        using namespace geosun::splat::core;
        const size_t n = _splat_data ? static_cast<size_t>(_splat_data->size()) : 0;
        if (n == 0 || !_params ||
            _splat_data->means().device() != Device::CUDA) {
            _behind_distrust = {};
            _behind_front_ema = {};
            _behind_back_ema = {};
            _behind_obs_ema = {};
            _behind_front_confirm = {};
            _step_behind_front = {};
            _step_behind_back = {};
            _step_behind_confirm = {};
            return;
        }
        const size_t capacity = std::max(static_cast<size_t>(_splat_data->means().capacity()), n);
        auto ensure_vec = [&](Tensor& row) {
            if (!row.is_valid() || row.ndim() != 1 || row.dtype() != DataType::Float32 ||
                row.device() != Device::CUDA || row.numel() > n) {
                row = Tensor::zeros_direct({n}, capacity, Device::CUDA, DataType::Float32);
            } else if (row.numel() < n) {
                extend_splat_vector_with_zeros(row, n, capacity);
            }
        };
        ensure_vec(_behind_distrust);
        ensure_vec(_behind_front_ema);
        ensure_vec(_behind_back_ema);
        ensure_vec(_behind_obs_ema);
        ensure_vec(_behind_front_confirm);
        ensure_vec(_step_behind_front);
        ensure_vec(_step_behind_back);
        ensure_vec(_step_behind_confirm);
    }

    IStrategy::BehindDistrustBuffers MRNF::behind_distrust_buffers(const int /*iter*/) {
        if (!_params || !_splat_data || _splat_data->size() == 0) {
            return {};
        }
        ensure_behind_distrust_rows();
        return {_behind_distrust, _step_behind_front, _step_behind_back, _step_behind_confirm};
    }

    void MRNF::fold_behind_distrust() {
        if (!_splat_data)
            return;
        const size_t n = static_cast<size_t>(_splat_data->size());
        if (n == 0 || !_behind_distrust.is_valid() || !_behind_front_ema.is_valid() ||
            !_behind_back_ema.is_valid() || !_behind_obs_ema.is_valid() ||
            !_behind_front_confirm.is_valid() || !_step_behind_front.is_valid() ||
            !_step_behind_back.is_valid() || !_step_behind_confirm.is_valid() ||
            _behind_distrust.numel() != n || _behind_front_ema.numel() != n ||
            _behind_back_ema.numel() != n || _behind_obs_ema.numel() != n ||
            _behind_front_confirm.numel() != n || _step_behind_front.numel() != n ||
            _step_behind_back.numel() != n || _step_behind_confirm.numel() != n) {
            return;
        }
        constexpr float kFrontDecay = 0.92f;
        constexpr float kBackDecay = 0.92f;
        constexpr float kObsDecay = 0.85f;
        const cudaStream_t cur_stream = geosun::splat::core::getCurrentCUDAStream();
        _step_behind_front.sync_to_stream(cur_stream);
        _step_behind_back.sync_to_stream(cur_stream);
        _step_behind_confirm.sync_to_stream(cur_stream);
        _behind_front_ema.sync_to_stream(cur_stream);
        _behind_back_ema.sync_to_stream(cur_stream);
        _behind_obs_ema.sync_to_stream(cur_stream);
        _behind_front_confirm.sync_to_stream(cur_stream);
        _behind_distrust.sync_to_stream(cur_stream);
        if (_has_step_vis_gids && _step_vis_gids_model_size == n) {
            if (_step_vis_gids.is_valid() && _step_vis_gids.numel() > 0) {
                _step_vis_gids.sync_to_stream(cur_stream);
                mrnf_strategy::launch_behind_evidence_update_sparse(
                    _step_behind_front.ptr<float>(),
                    _step_behind_back.ptr<float>(),
                    _behind_front_ema.ptr<float>(),
                    _behind_back_ema.ptr<float>(),
                    _behind_obs_ema.ptr<float>(),
                    _behind_distrust.ptr<float>(),
                    kFrontDecay,
                    kBackDecay,
                    kObsDecay,
                    n,
                    _step_vis_gids.ptr<int32_t>(),
                    _step_vis_gids.numel(),
                    cur_stream,
                    _step_behind_confirm.ptr<float>(),
                    _behind_front_confirm.ptr<float>());
            }
        } else {
            mrnf_strategy::launch_behind_evidence_update(
                _step_behind_front.ptr<float>(),
                _step_behind_back.ptr<float>(),
                _behind_front_ema.ptr<float>(),
                _behind_back_ema.ptr<float>(),
                _behind_obs_ema.ptr<float>(),
                _behind_distrust.ptr<float>(),
                kFrontDecay,
                kBackDecay,
                kObsDecay,
                n,
                cur_stream,
                _step_behind_confirm.ptr<float>(),
                _behind_front_confirm.ptr<float>());
        }
        _behind_distrust.set_stream(cur_stream);
        _behind_front_ema.set_stream(cur_stream);
        _behind_back_ema.set_stream(cur_stream);
        _behind_obs_ema.set_stream(cur_stream);
        _behind_front_confirm.set_stream(cur_stream);
        _step_behind_front.set_stream(cur_stream);
        _step_behind_back.set_stream(cur_stream);
        _step_behind_confirm.set_stream(cur_stream);
    }

    // After the backward: folds the step's peak into the running peak, which halves every
    // peak_half_life_steps(), and counts the step as a render where the splat was seen.
    void MRNF::fold_blend_peak(const bool clear_step_peak) {
        const size_t n = static_cast<size_t>(_splat_data->size());
        if (n == 0 || _blend_peak.numel() != n || _step_blend_peak.numel() != n || _renders.numel() != n) {
            return;
        }
        const double decay_d = std::pow(0.5, 1.0 / peak_half_life_steps());
        if (_has_step_vis_gids && _step_vis_gids_model_size == n &&
            _blend_peak.device() == geosun::splat::core::Device::CUDA) {
            if (_blend_peak_scale * decay_d < 1e-4) {
                flush_blend_peak_scale();
            }
            _blend_peak_scale *= decay_d;
            if (_step_vis_gids.is_valid() && _step_vis_gids.numel() > 0) {
                const cudaStream_t cur_stream = geosun::splat::core::getCurrentCUDAStream();
                _step_vis_gids.sync_to_stream(cur_stream);
                _step_blend_peak.sync_to_stream(cur_stream);
                _blend_peak.sync_to_stream(cur_stream);
                _renders.sync_to_stream(cur_stream);
                float* rendered_count_ptr = nullptr;
                if (_params->opacity_decay_rendered_only &&
                    _rendered_count.is_valid() && _rendered_count.numel() == n) {
                    _rendered_count.sync_to_stream(cur_stream);
                    rendered_count_ptr = _rendered_count.ptr<float>();
                }
                const float inv_scale = static_cast<float>(1.0 / _blend_peak_scale);
                mrnf_strategy::launch_blend_peak_update_sparse(
                    _step_blend_peak.ptr<float>(),
                    _blend_peak.ptr<float>(),
                    _renders.ptr<float>(),
                    inv_scale,
                    n,
                    _step_vis_gids.ptr<int32_t>(),
                    _step_vis_gids.numel(),
                    cur_stream,
                    rendered_count_ptr,
                    clear_step_peak);
                _blend_peak.set_stream(cur_stream);
                _renders.set_stream(cur_stream);
                if (clear_step_peak)
                    _step_blend_peak.set_stream(cur_stream);
                if (rendered_count_ptr != nullptr)
                    _rendered_count.set_stream(cur_stream);
            }
            return;
        }
        flush_blend_peak_scale();
        const float decay = static_cast<float>(decay_d);
        mrnf_strategy::launch_blend_peak_update(_step_blend_peak.ptr<float>(), _blend_peak.ptr<float>(),
                                                _renders.ptr<float>(),
                                                decay, n, nullptr,
                                                _params->opacity_decay_rendered_only
                                                    ? _rendered_count.ptr<float>()
                                                    : nullptr,
                                                clear_step_peak);
    }

    // Retire quota: at the cap, each refine also frees the dead splats (peak blend weight below
    // MRNF_RETIRE_DEAD_PEAK) and then those with the lowest reach. A faint splat that shows all of its
    // opacity stays; one that never reaches a photo, or only a small share of its opacity, goes. Their
    // slots go to growth where the error is. Adds them to prune_mask.
    void MRNF::retire_lowest_reach(const int iter, geosun::splat::core::Tensor& prune_mask) {
        flush_blend_peak_scale();
        _last_retired = 0;
        if (!peak_rows_on()) {
            return;
        }
        update_covered_size_floor(prune_mask);
        _last_retired = mark_retirees(iter, prune_mask);
    }

    size_t MRNF::retire_count(const int iter, const int first_iter, const int stop, const size_t live) {
        if (first_iter < 0 || iter < first_iter || iter >= stop)
            return 0;
        const float taper = static_cast<float>(stop - iter) / static_cast<float>(stop - first_iter);
        return static_cast<size_t>(MRNF_RETIRE_SHARE * taper * static_cast<float>(live));
    }

    size_t MRNF::mark_retirees(const int iter, geosun::splat::core::Tensor& prune_mask) {
        using namespace geosun::splat::core;
        const size_t n = static_cast<size_t>(_splat_data->size());
        const size_t active = active_count();
        if (_retire_first_iter < 0 && at_cap(active) && iter >= min_retire_iter()) {
            _retire_first_iter = iter;
        }
        const size_t natural = prune_mask.count_nonzero();
        const size_t count = retire_count(iter, _retire_first_iter, static_cast<int>(_params->grow_until_iter),
                                          active > natural ? active - natural : 0);
        ensure_peak_rows();
        if (count == 0 || n == 0 || _blend_peak.numel() != n || _renders.numel() != n) {
            return 0;
        }
        // Rows that can retire: rendered past the grace, not pruned, free or frozen.
        Tensor eligible = (_renders >= MRNF_RETIRE_GRACE).logical_and(prune_mask.logical_not());
        if (_free_mask.is_valid()) {
            eligible = eligible.logical_and(_free_mask.slice(0, 0, n).logical_not());
        }
        if (auto trainable = make_trainable_mask(*_splat_data, n, _splat_data->means().device()); trainable.is_valid()) {
            eligible = eligible.logical_and(trainable);
        }
        if (const Tensor factor = covered_factor(); factor.is_valid()) {
            // Kept rows leave the pool before the pick; the quota is taken from the others.
            eligible = eligible.logical_and((factor < MRNF_COVERED_REACH).logical_not());
        }
        eligible = eligible.contiguous();
        const size_t marked = std::min(count, static_cast<size_t>(eligible.count_nonzero()));
        if (marked == 0) {
            return 0;
        }
        Tensor key = Tensor::empty({n}, Device::CUDA, DataType::Float32);
        mrnf_strategy::launch_mrnf_retire_key(_blend_peak.ptr<float>(), _splat_data->opacity_raw().ptr<float>(),
                                              MRNF_RETIRE_DEAD_PEAK, n, key.ptr<float>());
        Tensor rows = Tensor::empty({marked}, Device::CUDA, DataType::Int64);
        mrnf_strategy::launch_lowest_eligible_rows(key.ptr<float>(), eligible.ptr<bool>(), n, marked,
                                                   rows.ptr<int64_t>());
        Tensor retired = Tensor::zeros_bool({n}, Device::CUDA);
        mrnf_strategy::launch_fill_index_mask(rows.ptr<int64_t>(), marked, retired.ptr<bool>());
        prune_mask = prune_mask.logical_or(retired).contiguous();
        return marked;
    }

    // Keep covered, size floor of this refine: MRNF_KEEP_COVERED_SIZE_FACTOR times the median largest
    // axis of the splats that stay live.
    void MRNF::update_covered_size_floor(const geosun::splat::core::Tensor& prune_mask) {
        using namespace geosun::splat::core;
        _covered_log_size_floor = std::numeric_limits<float>::infinity();
        const size_t n = _splat_data ? static_cast<size_t>(_splat_data->size()) : 0;
        if (n == 0) {
            return;
        }
        Tensor live = prune_mask.is_valid() && prune_mask.numel() == n ? prune_mask.logical_not()
                                                                       : Tensor::ones_bool({n}, Device::CUDA);
        if (_free_mask.is_valid()) {
            live = live.logical_and(_free_mask.slice(0, 0, n).logical_not());
        }
        live = live.contiguous();
        const size_t count = live.count_nonzero();
        if (count == 0) {
            return;
        }
        // The median of the largest log-scale is the log of the median largest axis (exp is monotone).
        const Tensor largest = _splat_data->scaling_raw().max(1).contiguous();
        const size_t k = (count + 1) / 2;
        const float median_log = mrnf_strategy::launch_kth_largest(largest.ptr<float>(), live.ptr<bool>(), n, k);
        _covered_log_size_floor = median_log + std::log(MRNF_KEEP_COVERED_SIZE_FACTOR);
    }

    // Keep covered: a large splat whose reach (peak blend weight over opacity) is below
    // MRNF_COVERED_REACH sits behind others, so it cannot earn its opacity back. Its decays scale by
    // its reach and it is never retired. Returns that factor per row, 1 for every other row.
    geosun::splat::core::Tensor MRNF::covered_factor() const {
        using namespace geosun::splat::core;
        const size_t n = _splat_data ? static_cast<size_t>(_splat_data->size()) : 0;
        if (!peak_rows_on() || n == 0 || _blend_peak.numel() != n || _renders.numel() != n) {
            return {};
        }
        const Tensor peak =
            _blend_peak_scale == 1.0 ? _blend_peak : _blend_peak.mul(static_cast<float>(_blend_peak_scale));
        Tensor factor = Tensor::empty({n}, Device::CUDA, DataType::Float32);
        const float* shares = (_splat_data->_max_screen_share.is_valid() &&
                               _splat_data->_max_screen_share.numel() == n)
                                  ? _splat_data->_max_screen_share.ptr<float>()
                                  : nullptr;
        const float share_limit = _params ? _params->max_screen_share : 0.0f;
        mrnf_strategy::launch_mrnf_covered_factor(
            peak.ptr<float>(), _renders.ptr<float>(), _splat_data->opacity_raw().ptr<float>(),
            _splat_data->scaling_raw().ptr<float>(), MRNF_RETIRE_GRACE, MRNF_COVERED_REACH,
            _covered_log_size_floor, n, factor.ptr<float>(), nullptr,
            MRNF_RETIRE_DEAD_PEAK, shares, share_limit, 4.0f);
        return factor;
    }

} // namespace geosun::splat::training
