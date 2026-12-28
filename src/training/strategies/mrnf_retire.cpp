/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

// MRNF retire quota, read from the peak rows: the largest blend weight each splat
// reached in a recent view and its renders since birth. At the cap, each refine frees the splats that
// never reach a photo or show the least of their opacity.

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
        // Renders [steps] since birth before a splat can retire.
        constexpr float MRNF_RETIRE_GRACE = 30.0f;
        // Half-life [steps] of the running peak blend weight.
        constexpr float MRNF_PEAK_HALF_LIFE_STEPS = 800.0f;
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
            const float scale = static_cast<float>(_blend_peak_scale);
            if (_blend_peak.device() == geosun::splat::core::Device::CUDA) {
                const cudaStream_t cur_stream = geosun::splat::core::getCurrentCUDAStream();
                _blend_peak.sync_to_stream(cur_stream);
                mrnf_strategy::launch_scale_fp16_inplace(
                    _blend_peak.ptr<__half>(), scale, _blend_peak.numel(), cur_stream);
                _blend_peak.set_stream(cur_stream);
            } else {
                auto* p = _blend_peak.ptr<__half>();
                for (size_t i = 0; i < _blend_peak.numel(); ++i) {
                    const float v = __half2float(p[i]);
                    if (std::isfinite(v)) {
                        p[i] = __float2half(std::clamp(v * scale, -65504.0f, 65504.0f));
                    }
                }
            }
        }
        _blend_peak_scale = 1.0;
    }

    void MRNF::ensure_peak_rows() {
        using namespace geosun::splat::core;
        const size_t n = _splat_data ? _splat_data->active_trainable_count() : 0;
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
            const bool is_step = (row == &_step_blend_peak);
            const bool track_step = is_step && _params != nullptr;
            const DataType expected_dtype = is_step ? DataType::Float32 : DataType::Float16;
            if (!track_history && !track_step) {
                *row = Tensor();
            } else if (!row->is_valid() || row->ndim() != 1 || row->numel() > n ||
                       row->dtype() != expected_dtype) {
                *row = device == Device::CUDA ? Tensor::zeros_direct({n}, capacity, device, expected_dtype)
                                              : zero_splat_vector(n, device, expected_dtype);
            } else if (row->numel() < n) {
                extend_splat_vector_with_zeros(*row, n, capacity);
            }
        }
    }

    geosun::splat::core::Tensor MRNF::blend_peak_scratch(const int /*iter*/) {
        if (!_params || !_splat_data || _splat_data->active_trainable_count() == 0) {
            return {};
        }
        ensure_peak_rows();
        return _step_blend_peak;
    }

    // After the backward: folds the step's peak into the running peak, which halves every
    // peak_half_life_steps(), and counts the step as a render where the splat was seen.
    void MRNF::fold_blend_peak(const bool clear_step_peak) {
        const size_t n = _splat_data->active_trainable_count();
        const size_t total_n = static_cast<size_t>(_splat_data->size());
        if (n == 0 || _blend_peak.numel() != n || _step_blend_peak.numel() != n || _renders.numel() != n) {
            return;
        }
        const double decay_d = std::pow(0.5, 1.0 / peak_half_life_steps());
        if (_has_step_vis_gids && _step_vis_gids_model_size == total_n &&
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
                __half* rendered_count_ptr = nullptr;
                if (_params->opacity_decay_rendered_only &&
                    _rendered_count.is_valid() && _rendered_count.numel() == n &&
                    _rendered_count.dtype() == geosun::splat::core::DataType::Float16) {
                    _rendered_count.sync_to_stream(cur_stream);
                    rendered_count_ptr = _rendered_count.ptr<__half>();
                }
                const float inv_scale = static_cast<float>(1.0 / _blend_peak_scale);
                mrnf_strategy::launch_blend_peak_update_sparse(
                    _step_blend_peak.ptr<float>(),
                    _blend_peak.ptr<__half>(),
                    _renders.ptr<__half>(),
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
        mrnf_strategy::launch_blend_peak_update(_step_blend_peak.ptr<float>(), _blend_peak.ptr<__half>(),
                                                _renders.ptr<__half>(),
                                                decay, n, nullptr,
                                                _params->opacity_decay_rendered_only
                                                    ? _rendered_count.ptr<__half>()
                                                    : nullptr,
                                                clear_step_peak);
    }

    // Retire quota: frees strictly dead splats (peak blend weight below MRNF_RETIRE_DEAD_PEAK after
    // grace, including below-cap runs and at stop_refine), and at the cap additionally retires those
    // with the lowest reach up to the tapered quota. A faint splat that shows all of its opacity stays;
    // one that never reaches a photo, or only a small share of its opacity, goes. Adds them to prune_mask.
    void MRNF::retire_lowest_reach(const int iter, geosun::splat::core::Tensor& prune_mask,
                                   const bool dead_only) {
        flush_blend_peak_scale();
        _last_retired = 0;
        if (!peak_rows_on()) {
            return;
        }
        _last_retired = mark_retirees(iter, prune_mask, dead_only);
    }

    size_t MRNF::retire_count(const int iter, const int first_iter, const int stop, const size_t live) {
        if (first_iter < 0 || iter < first_iter || iter >= stop)
            return 0;
        const float taper = static_cast<float>(stop - iter) / static_cast<float>(stop - first_iter);
        return static_cast<size_t>(MRNF_RETIRE_SHARE * taper * static_cast<float>(live));
    }

    size_t MRNF::mark_retirees(const int iter, geosun::splat::core::Tensor& prune_mask,
                               const bool dead_only) {
        using namespace geosun::splat::core;
        flush_blend_peak_scale();
        const size_t n = static_cast<size_t>(_splat_data->size());
        size_t count = 0;
        if (!dead_only) {
            const size_t active = active_count();
            if (_retire_first_iter < 0 && at_cap(active) && iter >= min_retire_iter()) {
                _retire_first_iter = iter;
            }
            const size_t natural = prune_mask.count_nonzero();
            count = retire_count(iter, _retire_first_iter, static_cast<int>(_params->grow_until_iter),
                                 active > natural ? active - natural : 0);
        }
        ensure_peak_rows();
        const bool sweep_dead = (iter >= min_retire_iter());
        if ((count == 0 && !sweep_dead) || n == 0 || _blend_peak.numel() != n || _renders.numel() != n) {
            return 0;
        }
        // Rows that can retire: rendered past the grace, not pruned or free.
        const cudaStream_t cur_stream = geosun::splat::core::getCurrentCUDAStream();
        _renders.sync_to_stream(cur_stream);
        Tensor renders_ok = Tensor::empty({n}, Device::CUDA, DataType::Bool);
        renders_ok.set_stream(cur_stream);
        mrnf_strategy::launch_fp16_ge_mask(
            _renders.ptr<__half>(), MRNF_RETIRE_GRACE, renders_ok.ptr<bool>(), n, cur_stream);
        Tensor eligible = renders_ok.logical_and(prune_mask.logical_not());
        if (_free_mask.is_valid()) {
            eligible = eligible.logical_and(_free_mask.slice(0, 0, n).logical_not());
        }
        eligible = eligible.contiguous();

        // Strictly dead rows (peak < dead_peak or NaN, matching mrnf_retire_key_kernel) always
        // rank strictly below every live row in [0, 1] and are swept even below cap or after
        // grow_until_iter (when live-reach quota is 0 and opacity_decay_rendered_only skips occluded rows).
        if (sweep_dead) {
            _blend_peak.sync_to_stream(cur_stream);
            Tensor peak_alive = Tensor::empty({n}, Device::CUDA, DataType::Bool);
            peak_alive.set_stream(cur_stream);
            mrnf_strategy::launch_fp16_ge_mask(
                _blend_peak.ptr<__half>(), MRNF_RETIRE_DEAD_PEAK, peak_alive.ptr<bool>(), n, cur_stream);
            const Tensor dead = eligible.logical_and(peak_alive.logical_not()).contiguous();
            const size_t dead_count = static_cast<size_t>(dead.count_nonzero());
            if (dead_count >= count) {
                if (dead_count == 0) {
                    return 0;
                }
                prune_mask = prune_mask.logical_or(dead).contiguous();
                return dead_count;
            }
        }
        if (count == 0) {
            return 0;
        }

        const size_t marked = std::min(count, static_cast<size_t>(eligible.count_nonzero()));
        if (marked == 0) {
            return 0;
        }
        const bool use_exchange_peak =
            _exchange_windows > exchange_warmup_windows() &&
            _exchange_peak_sum.is_valid() && _exchange_peak_sum.numel() == n &&
            _exchange_peak_sum.dtype() == DataType::Float16 &&
            _exchange_importance_sum.is_valid() && _exchange_importance_sum.numel() == n &&
            _exchange_importance_sum.dtype() == DataType::Float16 &&
            _exchange_view_count.is_valid() && _exchange_view_count.numel() == n &&
            _exchange_view_count.dtype() == DataType::Float16 &&
            _exchange_peak_sum.device() == Device::CUDA &&
            _exchange_importance_sum.device() == Device::CUDA &&
            _exchange_view_count.device() == Device::CUDA;
        _blend_peak.sync_to_stream(cur_stream);
        _splat_data->opacity_raw().sync_to_stream(cur_stream);
        if (use_exchange_peak) {
            _exchange_peak_sum.sync_to_stream(cur_stream);
            _exchange_importance_sum.sync_to_stream(cur_stream);
            _exchange_view_count.sync_to_stream(cur_stream);
        }
        Tensor key = Tensor::empty({n}, Device::CUDA, DataType::Float32);
        key.set_stream(cur_stream);
        mrnf_strategy::launch_mrnf_retire_key(
            _blend_peak.ptr<__half>(), _splat_data->opacity_raw().ptr<float>(),
            MRNF_RETIRE_DEAD_PEAK, n, key.ptr<float>(), cur_stream,
            use_exchange_peak ? _exchange_peak_sum.ptr<__half>() : nullptr,
            use_exchange_peak ? _exchange_importance_sum.ptr<__half>() : nullptr,
            use_exchange_peak ? _exchange_view_count.ptr<__half>() : nullptr);
        Tensor rows = Tensor::empty({marked}, Device::CUDA, DataType::Int64);
        rows.set_stream(cur_stream);
        eligible.sync_to_stream(cur_stream);
        mrnf_strategy::launch_lowest_eligible_rows(key.ptr<float>(), eligible.ptr<bool>(), n, marked,
                                                   rows.ptr<int64_t>(), cur_stream);
        Tensor retired = Tensor::zeros_bool({n}, Device::CUDA);
        retired.set_stream(cur_stream);
        mrnf_strategy::launch_fill_index_mask(rows.ptr<int64_t>(), marked, retired.ptr<bool>(), cur_stream);
        prune_mask = prune_mask.logical_or(retired).contiguous();
        return marked;
    }

} // namespace geosun::splat::training
