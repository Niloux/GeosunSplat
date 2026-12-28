/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "adam_optimizer.hpp"
#include "rasterization/gsplat/GutProfile.h"
#include "adam_api.h"
#include "core/assert.hpp"
#include "core/checkpoint_format.hpp"
#include "core/cuda_error.hpp"
#include "core/environment.hpp"
#include "core/logger.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/tensor_serialization.hpp"
#include "training/kernels/gut_regularization.cuh"
#include "training/joint_adam_codec.hpp"
#include "training/ray_depth_step.cuh"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cuda_runtime.h>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace geosun::splat::training {

    namespace {
        constexpr float DEFAULT_GROWTH_MULTIPLIER = 1.5f;

        std::atomic<uint64_t> g_adam_slow_path_grow_count{0};

        [[nodiscard]] size_t tensor_row_size(const geosun::splat::core::Tensor& tensor) {
            if (!tensor.is_valid() || tensor.ndim() == 0) {
                return 0;
            }
            size_t row_size = 1;
            for (size_t i = 1; i < tensor.shape().rank(); ++i) {
                row_size *= tensor.shape()[i];
            }
            return row_size;
        }

        [[nodiscard]] size_t tensor_allocated_elements(const geosun::splat::core::Tensor& tensor) {
            if (!tensor.is_valid() || tensor.ndim() == 0) {
                return 0;
            }
            const size_t row_size = tensor_row_size(tensor);
            if (row_size == 0) {
                return 0;
            }
            return (tensor.capacity() > 0 ? tensor.capacity() : tensor.shape()[0]) * row_size;
        }

        // Grow a 1D/2D tensor to `cap_rows` along dim0 (or total elems for 1D packed),
        // preserving the live prefix. zeros_direct tensors reject Tensor::reserve, so
        // rebuild via zeros_direct + D2D copy when capacity is insufficient.
        void reserve_tensor_rows(geosun::splat::core::Tensor& t, const size_t cap_rows) {
            if (!t.is_valid() || cap_rows == 0)
                return;
            const auto shape = t.shape();
            const size_t target_rows = std::max(cap_rows, shape[0]);
            if (t.capacity() >= target_rows)
                return;
            auto grown = geosun::splat::core::Tensor::zeros_direct(shape, target_rows, t.device(), t.dtype());
            if (t.numel() > 0 && t.data_ptr() && grown.data_ptr()) {
                const size_t elem_bytes = geosun::splat::core::dtype_size(t.dtype());
                if (elem_bytes > 0) {
                    const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
                    geosun::splat::core::waitForCUDAStream(stream, t.stream());
                    geosun::splat::core::waitForCUDAStream(stream, grown.stream());
                    LFS_CUDA_CHECK(cudaMemcpyAsync(
                        grown.data_ptr(), t.data_ptr(),
                        t.numel() * elem_bytes, cudaMemcpyDeviceToDevice, stream));
                    LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
                    grown.set_stream(stream);
                }
            }
            if (!t.name().empty())
                grown.set_name(t.name());
            t = std::move(grown);
        }

        [[nodiscard]] constexpr bool is_pooled_grad_param(const ParamType type) noexcept {
            return type == ParamType::Sh0 || type == ParamType::SbParams;
        }

        void grow_grad_rows(geosun::splat::core::Tensor& grad, const std::string& name,
                            const size_t old_rows, const size_t new_rows,
                            const size_t capacity_rows, const bool pooled_exact = false) {
            if (!grad.is_valid() || grad.numel() == 0) {
                return;
            }
            const size_t rows = grad.shape()[0];
            LFS_ASSERT_MSG(rows >= old_rows,
                           std::format("AdamOptimizer: {} grad has {} rows but optimizer state "
                                       "already had {} before growing to {}",
                                       name, rows, old_rows, new_rows));
            if (rows >= new_rows) {
                return;
            }
            if (pooled_exact) {
                auto new_shape = grad.shape();
                std::vector<size_t> dims = new_shape.dims();
                dims[0] = new_rows;
                auto grown = geosun::splat::core::Tensor::zeros(
                    geosun::splat::core::TensorShape(dims), grad.device(), grad.dtype());
                const size_t elem_bytes = geosun::splat::core::dtype_size(grad.dtype());
                if (elem_bytes > 0 && grad.data_ptr() && grown.data_ptr()) {
                    const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
                    geosun::splat::core::waitForCUDAStream(stream, grad.stream());
                    geosun::splat::core::waitForCUDAStream(stream, grown.stream());
                    LFS_CUDA_CHECK(cudaMemcpyAsync(
                        grown.data_ptr(), grad.data_ptr(),
                        grad.numel() * elem_bytes, cudaMemcpyDeviceToDevice, stream));
                    LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
                    grown.set_stream(stream);
                }
                if (!grad.name().empty())
                    grown.set_name(grad.name());
                grad = std::move(grown);
                return;
            }
            if (grad.capacity() < new_rows) {
                reserve_tensor_rows(grad, std::max(capacity_rows, new_rows));
            }
            grad.append_zeros(new_rows - rows);
        }

    } // namespace

    void ensure_joint_bounds_capacity(geosun::splat::core::Tensor& joint_bounds,
                                      const size_t n_prims,
                                      const size_t capacity_prims,
                                      const geosun::splat::core::Device device,
                                      const bool zero_all) {
        using namespace joint_adam;
        const size_t nb = n_bounds_for_prims(n_prims);
        const size_t nb_cap = n_bounds_for_prims(std::max(n_prims, capacity_prims));
        if (nb == 0) {
            joint_bounds = {};
            return;
        }
        if (joint_bounds.is_valid() && joint_bounds.ndim() == 2 &&
            joint_bounds.capacity() >= nb) {
            const size_t cur = joint_bounds.shape()[0];
            if (cur < nb) {
                joint_bounds.append_zeros(nb - cur);
            }
            if (zero_all) {
                joint_bounds.zero_();
            }
            return;
        }
        // Fresh allocation with headroom. Preserve prior block bounds when growing
        // (unless compact zero-init).
        geosun::splat::core::Tensor new_bounds;
        const geosun::splat::core::TensorShape shape({nb, size_t{4}});
        if (nb_cap > nb && nb_cap > 0) {
            new_bounds = geosun::splat::core::Tensor::zeros_direct(shape, nb_cap, device);
        } else {
            new_bounds = geosun::splat::core::Tensor::zeros(shape, device);
        }
        if (!zero_all && joint_bounds.is_valid() && joint_bounds.numel() > 0) {
            // Keep the source alive until the D2D copy finishes. Destroying
            // joint_bounds immediately after cudaMemcpyAsync races the async read.
            const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
            geosun::splat::core::waitForCUDAStream(stream, joint_bounds.stream());
            geosun::splat::core::waitForCUDAStream(stream, new_bounds.stream());
            const size_t copy_n = std::min(joint_bounds.numel(), new_bounds.numel());
            auto old_bounds = std::move(joint_bounds);
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                new_bounds.ptr<float>(), old_bounds.ptr<float>(),
                copy_n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
            joint_bounds = std::move(new_bounds);
            // old_bounds destroyed after sync
        } else {
            joint_bounds = std::move(new_bounds);
        }
    }

    void ensure_lazy_step_capacity(geosun::splat::core::Tensor& lazy_step,
                                   const size_t n_prims,
                                   const size_t capacity_prims,
                                   const geosun::splat::core::Device device,
                                   const int32_t init_step,
                                   const bool reset_all) {
        using namespace joint_adam;
        const size_t nb = n_bounds_for_prims(n_prims);
        const size_t nb_cap = n_bounds_for_prims(std::max(n_prims, capacity_prims));
        if (nb == 0) {
            lazy_step = {};
            return;
        }
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        if (lazy_step.is_valid() && lazy_step.ndim() == 1 &&
            lazy_step.dtype() == geosun::splat::core::DataType::Int32 &&
            lazy_step.capacity() >= nb) {
            const size_t cur = lazy_step.shape()[0];
            if (cur < nb) {
                lazy_step.append_zeros(nb - cur);
                if (init_step != 0) {
                    auto tail = lazy_step.slice(0, cur, nb);
                    tail.sync_to_stream(stream);
                    tail.fill_(static_cast<float>(init_step), stream);
                    tail.set_stream(stream);
                }
            } else if (cur > nb) {
                lazy_step.truncate_rows(nb);
            }
            if (reset_all) {
                lazy_step.sync_to_stream(stream);
                lazy_step.fill_(static_cast<float>(init_step), stream);
                lazy_step.set_stream(stream);
            }
            return;
        }
        geosun::splat::core::Tensor fresh =
            (nb_cap > nb && nb_cap > 0)
                ? geosun::splat::core::Tensor::zeros_direct({nb}, nb_cap, device, geosun::splat::core::DataType::Int32)
                : geosun::splat::core::Tensor::zeros({nb}, device, geosun::splat::core::DataType::Int32);
        if (init_step != 0) {
            fresh.sync_to_stream(stream);
            fresh.fill_(static_cast<float>(init_step), stream);
            fresh.set_stream(stream);
        }
        if (!reset_all && lazy_step.is_valid() && lazy_step.numel() > 0) {
            geosun::splat::core::waitForCUDAStream(stream, lazy_step.stream());
            geosun::splat::core::waitForCUDAStream(stream, fresh.stream());
            const size_t copy_n = std::min(lazy_step.numel(), fresh.numel());
            auto old_steps = std::move(lazy_step);
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                fresh.ptr<int32_t>(), old_steps.ptr<int32_t>(),
                copy_n * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
            LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
            lazy_step = std::move(fresh);
        } else {
            lazy_step = std::move(fresh);
        }
    }

    uint64_t AdamOptimizer::slow_path_grow_count() noexcept {
        return g_adam_slow_path_grow_count.load(std::memory_order_relaxed);
    }

    void AdamOptimizer::reset_slow_path_grow_count() noexcept {
        g_adam_slow_path_grow_count.store(0, std::memory_order_relaxed);
    }

    void AdamOptimizer::note_slow_path_grow(const char* site, const std::string& name) {
        const uint64_t n = g_adam_slow_path_grow_count.fetch_add(1, std::memory_order_relaxed) + 1;
        LOG_WARN("AdamOptimizer slow-path grow #{} at {} for '{}' — capacity was insufficient; "
                 "will re-reserve after this grow to restore the capacity invariant",
                 n, site, name);
    }

    void AdamOptimizer::raise_vram_growth_reserve(const size_t bytes) {
        const size_t reserve = vram_growth_reserve_.fetch_add(bytes, std::memory_order_relaxed) + bytes;
        LOG_WARN("Training ran out of VRAM; densification now keeps {} MiB more free", reserve >> 20);
    }

    AdamOptimizer::AdamOptimizer(geosun::splat::core::SplatData& splat_data, const AdamConfig& config)
        : config_(config),
          splat_data_(splat_data) {}

    AdamOptimizer::~AdamOptimizer() {
        // Never enqueue GPU work in the destructor: the bound stream may already be retired or
        // destroyed during shutdown. Leaving TLS persistent_aos_dirty / gid_to_vis_dirty true
        // guarantees any subsequent rasterizer backward on that thread full-clears both buffers.
        compact_geom_grads_ = {};
    }

    void AdamOptimizer::bind_compact_geom_grads(CompactGeomGradBinding binding) {
        clear_compact_geom_grads(binding.stream);
        compact_geom_grads_ = std::move(binding);
    }

    void AdamOptimizer::clear_compact_geom_grads(const cudaStream_t stream) {
        CompactGeomGradBinding binding = std::exchange(compact_geom_grads_, {});
        if (binding.clear_and_release) {
            const cudaStream_t eff_stream = stream ? stream : binding.stream;
            if (eff_stream != nullptr && binding.stream != nullptr && eff_stream != binding.stream) {
                geosun::splat::core::waitForCUDAStream(eff_stream, binding.stream);
            }
            binding.clear_and_release(eff_stream);
        }
    }

    void AdamOptimizer::set_crop_damping_mask(geosun::splat::core::Tensor mask) {
        if (!mask.is_valid() && !crop_damping_mask_.is_valid()) {
            return;
        }
        flush_lazy_steps();
        if (mask.is_valid()) {
            LFS_ASSERT_MSG(
                mask.dtype() == geosun::splat::core::DataType::Bool && mask.ndim() == 1,
                "AdamOptimizer crop damping mask must be a 1D bool tensor");
            LFS_ASSERT_MSG(
                mask.numel() == splat_data_.active_trainable_count(),
                "AdamOptimizer crop damping mask must match the active trainable row count");
            if (mask.device() != geosun::splat::core::Device::CUDA) {
                mask = mask.cuda();
            }
            if (!mask.is_contiguous()) {
                mask = mask.contiguous();
            }
            mask.set_name("adam.crop_damping_mask");
        }
        crop_damping_mask_ = std::move(mask);
    }

    void AdamOptimizer::set_crop_roi_rows(geosun::splat::core::Tensor rows, const float growth_inside) {
        LFS_ASSERT_MSG(
            std::isfinite(growth_inside) && growth_inside >= 0.0f && growth_inside <= 1.0f,
            "AdamOptimizer crop growth share must be finite and within [0, 1]");
        if (rows.is_valid()) {
            LFS_ASSERT_MSG(
                rows.dtype() == geosun::splat::core::DataType::Bool && rows.ndim() == 1,
                "AdamOptimizer crop ROI rows must be a 1D bool tensor");
            if (rows.device() != geosun::splat::core::Device::CUDA)
                rows = rows.cuda();
            if (!rows.is_contiguous())
                rows = rows.contiguous();
        }
        crop_roi_rows_ = std::move(rows);
        cropbox_growth_inside_ = growth_inside;
    }

    void AdamOptimizer::set_crop_score_mask(geosun::splat::core::Tensor mask) {
        if (mask.is_valid()) {
            LFS_ASSERT_MSG(
                mask.dtype() == geosun::splat::core::DataType::Bool && mask.ndim() == 1,
                "AdamOptimizer crop score mask must be a 1D bool tensor");
            LFS_ASSERT_MSG(
                mask.numel() == splat_data_.active_trainable_count(),
                "AdamOptimizer crop score mask must match the active trainable row count");
            if (mask.device() != geosun::splat::core::Device::CUDA)
                mask = mask.cuda();
            if (!mask.is_contiguous())
                mask = mask.contiguous();
        }
        crop_score_mask_ = std::move(mask);
    }

    void AdamOptimizer::set_cropbox_lr_scale(const float scale) {
        LFS_ASSERT_MSG(
            std::isfinite(scale) && scale >= 0.0f && scale <= 1.0f,
            "AdamOptimizer crop box LR scale must be finite and within [0, 1]");
        if (scale == cropbox_lr_scale_) {
            return;
        }
        if (crop_damping_mask_.is_valid()) {
            flush_lazy_steps();
        }
        cropbox_lr_scale_ = scale;
    }

    void AdamOptimizer::set_per_splat_mean_step(const bool enabled, const float median_extent) {
        per_splat_mean_step_ = enabled;
        mean_step_median_extent_ = median_extent;
        if (!enabled) {
            set_mean_step_far_mask({});
        }
    }

    void AdamOptimizer::set_mean_step_far_mask(geosun::splat::core::Tensor mask) {
        if (!mask.is_valid() || mask.numel() == 0) {
            mean_step_far_mask_ = nullptr;
            mean_step_far_mask_n_ = 0;
            mean_step_far_mask_storage_ = {};
            return;
        }
        LFS_ASSERT_MSG(mask.dtype() == geosun::splat::core::DataType::Bool && mask.ndim() == 1,
                       "AdamOptimizer mean-step far mask must be a 1D bool tensor");
        LFS_ASSERT_MSG(mask.numel() <= static_cast<size_t>(std::numeric_limits<int>::max()),
                       "AdamOptimizer mean-step far mask exceeds the supported row count");
        // Retain owned, contiguous device storage for the raw mask pointer.
        auto uploaded = mask.device() == geosun::splat::core::Device::CUDA ? mask : mask.cuda();
        auto storage = uploaded.is_contiguous() && uploaded.owns_memory()
                           ? uploaded
                           : uploaded.clone();
        const auto* pointer = storage.ptr<bool>();
        LFS_VALIDATE_CUDA_DEVICE_POINTER(pointer, "mean_step_far_mask");
        // A raw pointer alone cannot keep a replaced strategy tensor alive.
        mean_step_far_mask_storage_ = std::move(storage);
        mean_step_far_mask_ = pointer;
        mean_step_far_mask_n_ = static_cast<int>(mean_step_far_mask_storage_.numel());
    }

    void AdamOptimizer::validate_mean_step_far_mask() {
        const size_t n = splat_data_.active_trainable_count();
        if (mean_step_far_mask_ != nullptr &&
            (mean_step_far_mask_n_ < 0 || static_cast<size_t>(mean_step_far_mask_n_) != n)) {
            LOG_WARN("AdamOptimizer: mean_step_far_mask row-count mismatch (mask={}, means={}); "
                     "ignoring binding until the strategy republishes it",
                     mean_step_far_mask_n_, n);
            set_mean_step_far_mask({});
        }
    }

    void AdamOptimizer::set_ray_depth(geosun::splat::core::Tensor state, const float lr) {
        if (!state.is_valid() || state.numel() == 0 || !(lr > 0.0f)) {
            ray_depth_state_ = {};
            ray_depth_lr_ = 0.0f;
            return;
        }
        LFS_ASSERT_MSG(state.device() == geosun::splat::core::Device::CUDA &&
                           state.dtype() == geosun::splat::core::DataType::Float32 && state.ndim() == 2 &&
                           state.shape()[1] == static_cast<size_t>(ray_depth::kStateStride) &&
                           state.is_contiguous(),
                       "AdamOptimizer ray-depth state must be contiguous CUDA float32 [N, 6]");
        ray_depth_state_ = std::move(state);
        ray_depth_lr_ = lr;
    }

    void AdamOptimizer::set_ray_depth_view(const float* camera_position, const float far_limit) noexcept {
        ray_depth_camera_ = camera_position;
        ray_depth_far_limit_ = far_limit;
    }

    bool AdamOptimizer::ray_depth_bound() {
        if (!ray_depth_state_.is_valid())
            return false;
        const size_t n = splat_data_.active_trainable_count();
        if (ray_depth_state_.shape()[0] != n) {
            LOG_WARN("AdamOptimizer: ray-depth rows ({}) do not match the splats ({}); "
                     "skipping the coordinate until the strategy republishes them",
                     ray_depth_state_.shape()[0], n);
            set_ray_depth({}, 0.0f);
            return false;
        }
        return n > 0;
    }

    void AdamOptimizer::set_screen_share_cap(float* max_share, const int n,
                                             const float limit, const float penalty) {
        screen_share_max_ = max_share;
        screen_share_n_ = max_share != nullptr ? n : 0;
        screen_share_limit_ = limit;
        screen_share_penalty_ = penalty;
        refresh_screen_share_buffer();
    }

    void AdamOptimizer::refresh_screen_share_buffer() {
        if (!(screen_share_limit_ > 0.0f && screen_share_limit_ < 1.0f) ||
            !splat_data_._max_screen_share.is_valid() ||
            splat_data_._max_screen_share.numel() == 0) {
            screen_share_max_ = nullptr;
            screen_share_n_ = 0;
            return;
        }
        screen_share_max_ = splat_data_._max_screen_share.ptr<float>();
        screen_share_n_ = static_cast<int>(splat_data_._max_screen_share.numel());
    }

    void AdamOptimizer::step(const int iteration) {
        validate_mean_step_far_mask();
        refresh_screen_share_buffer();
        const float* const ray_depth_camera = std::exchange(ray_depth_camera_, nullptr);
        const bool ray_depth_skipped = std::exchange(ray_depth_skip_, false);
        zeroed_in_step_mask_ = 0;
        const auto gut_cfg = std::exchange(gut_reg_, {});

        fast_lfs::optimizer::JointContiguousBatchEntry entries[5];
        ParamType entry_types[5];
        int n_entries = 0;
        cudaStream_t batch_stream = nullptr;
        const float* batch_mean_step_scale_raw = nullptr;
        int batch_mean_step_scale_n = 0;
        int scaling_entry_idx = -1;
        float* batch_screen_share_max = nullptr;
        int batch_screen_share_n = 0;
        const ParamType contiguous[] = {
            ParamType::Means, ParamType::Sh0, ParamType::Scaling,
            ParamType::Rotation, ParamType::Opacity};
        const size_t active_n = splat_data_.active_trainable_count();
        const bool has_frozen_tail = splat_data_.has_frozen_tail();
        const bool use_compact_geom = has_compact_geom_grads(active_n);
        const auto compact_geom_offset = [](const ParamType type) -> int {
            switch (type) {
            case ParamType::Means: return CompactGeomGradBinding::kMeansOffset;
            case ParamType::Rotation: return CompactGeomGradBinding::kRotationOffset;
            case ParamType::Scaling: return CompactGeomGradBinding::kScalingOffset;
            case ParamType::Opacity: return CompactGeomGradBinding::kOpacityOffset;
            default: return -1;
            }
        };

        auto prepare_contiguous = [&](ParamType type) {
            if (type == ParamType::Sh0 && fused_sh0_iteration_ == iteration) {
                zeroed_in_step_mask_ |= static_cast<uint8_t>(1u << static_cast<int>(ParamType::Sh0));
                return;
            }
            auto& param = get_param(type);
            if (!param.is_valid() || param.numel() == 0) {
                return;
            }
            const auto name = param_name(type);
            if (!states_.contains(name)) {
                init_state(type, false);
            }
            auto& state = states_[name];
            const int compact_off = use_compact_geom ? compact_geom_offset(type) : -1;
            const bool param_uses_compact = (compact_off >= 0);
            if ((!param_uses_compact && (!state.grad.is_valid() || state.grad.numel() == 0)) ||
                !state.exp_avg.is_valid() || state.exp_avg.numel() == 0 ||
                !state.is_joint() || !state.joint_bounds.is_valid()) {
                return;
            }
            auto& param_live = get_param(type);
            const size_t param_total_rows = param_live.shape()[0];
            const size_t param_size = has_frozen_tail ? std::min(param_total_rows, active_n) : param_total_rows;
            if (param_size != state.size) {
                throw std::runtime_error("Optimizer state desync: " + name);
            }
            ensure_lazy_step_capacity(state.lazy_step, param_size, state.capacity, param_live.device(),
                                      static_cast<int32_t>(state.step_count), /*reset_all=*/false);
            state.step_count++;
            const double bias_correction1_rcp =
                1.0 / (1.0 - std::pow(config_.beta1, state.step_count));
            const double bias_correction2_sqrt_rcp =
                1.0 / std::sqrt(1.0 - std::pow(config_.beta2, state.step_count));
            const float param_lr = static_cast<float>(get_param_lr(type));
            cudaStream_t execution_stream = param_uses_compact
                                                ? compact_geom_grads_.stream
                                                : state.grad.stream();
            if (execution_stream == nullptr) {
                execution_stream = param_live.stream();
            }
            if (execution_stream == nullptr) {
                execution_stream = state.exp_avg.stream();
            }
            if (batch_stream == nullptr) {
                batch_stream = execution_stream;
            }
            geosun::splat::core::waitForCUDAStream(batch_stream, param_live.stream());
            geosun::splat::core::waitForCUDAStream(batch_stream, state.exp_avg.stream());
            geosun::splat::core::waitForCUDAStream(batch_stream, state.joint_bounds.stream());
            if (param_uses_compact) {
                geosun::splat::core::waitForCUDAStream(batch_stream, compact_geom_grads_.stream);
            } else {
                geosun::splat::core::waitForCUDAStream(batch_stream, state.grad.stream());
            }
            geosun::splat::core::waitForCUDAStream(batch_stream, state.lazy_step.stream());
            const size_t feature_dim = param_live.numel() / param_total_rows;
            entry_types[n_entries] = type;
            auto& e = entries[n_entries++];
            e.param = param_live.ptr<float>();
            e.packed = state.exp_avg.ptr<uint8_t>();
            e.bounds = state.joint_bounds.ptr<float>();
            if (param_uses_compact) {
                e.grad = compact_geom_grads_.aos_base + compact_off;
                e.grad_stride = CompactGeomGradBinding::kStrideFloats;
                e.grad_index_map = compact_geom_grads_.gid_to_vis;
                e.grad_n_prims = static_cast<int>(compact_geom_grads_.nnz);
                // Keep AoS read-only during all 4 Adam passes to avoid 4x scattered L2 writeback
                // over the 640 MB working set; clear once coalesced in clear_compact_geom_grads.
                e.zero_grad = 0;
            } else {
                e.grad = state.grad.ptr<float>();
                e.grad_n_prims = static_cast<int>(state.grad.shape()[0]);
                e.zero_grad = 1;
            }
            e.n_prims = static_cast<int>(state.size);
            e.n_attr = static_cast<int>(feature_dim);
            e.bits = state.joint_bits;
            e.lr = param_lr;
            e.bias_correction1_rcp = static_cast<float>(bias_correction1_rcp);
            e.bias_correction2_sqrt_rcp = static_cast<float>(bias_correction2_sqrt_rcp);
            if (type == ParamType::Means) {
                static_assert(geosun::splat::core::SplatData::kChunkAabbBlockSize % joint_adam::kBlockSize == 0,
                              "SplatData::kChunkAabbBlockSize must be a multiple of joint_adam::kBlockSize");
                if (!has_frozen_tail && splat_data_.has_valid_chunk_aabb(param_size)) {
                    splat_data_.chunk_aabb_tensor().sync_to_stream(batch_stream);
                    e.chunk_aabb = splat_data_.chunk_aabb_ptr_if_valid(param_size);
                    splat_data_.chunk_aabb_tensor().set_stream(batch_stream);
                }
                if (per_splat_mean_step_) {
                    auto& scaling = splat_data_.scaling_raw();
                    if (scaling.is_valid() && scaling.numel() > 0) {
                        geosun::splat::core::waitForCUDAStream(batch_stream, scaling.stream());
                        batch_mean_step_scale_raw = scaling.ptr<float>();
                        batch_mean_step_scale_n = static_cast<int>(param_size * 3u);
                        e.apply_mean_step = 1;
                    }
                }
            }
            if (type == ParamType::Scaling) {
                e.apply_gut_scale_reg = 1;
                if (!has_frozen_tail && splat_data_.has_valid_chunk_max_log_scale(param_size)) {
                    splat_data_.chunk_max_log_scale_tensor().sync_to_stream(batch_stream);
                    e.chunk_max_log_scale = splat_data_.chunk_max_log_scale_ptr_if_valid(param_size);
                    splat_data_.chunk_max_log_scale_tensor().set_stream(batch_stream);
                }
                if (screen_share_max_ != nullptr &&
                    screen_share_n_ == static_cast<int>(param_size) &&
                    splat_data_._max_screen_share.is_valid()) {
                    e.apply_screen_share = 1;
                    scaling_entry_idx = n_entries - 1;
                    batch_screen_share_max = screen_share_max_;
                    batch_screen_share_n = screen_share_n_;
                }
            }
            if (type == ParamType::Sh0) {
                e.apply_gut_dc_reg = 1;
                e.sh0_oob_block = prepare_sh0_oob_block(
                    state, param_size, gut_cfg.dc_weight, gut_cfg.dc_max_rgb, batch_stream);
            }
            if (type == ParamType::Opacity) {
                e.apply_gut_opacity_reg = 1;
            }
            e.sr_seed = joint_adam::stochastic_rounding_enabled()
                            ? static_cast<uint32_t>(state.step_count)
                            : 0u;
            e.lazy_step = state.lazy_step.is_valid() ? state.lazy_step.ptr<int32_t>() : nullptr;
            e.step_count = static_cast<int>(state.step_count);
            zeroed_in_step_mask_ |= static_cast<uint8_t>(1u << static_cast<int>(type));
            param_live.set_stream(batch_stream);
            state.exp_avg.set_stream(batch_stream);
            state.joint_bounds.set_stream(batch_stream);
            if (param_uses_compact) {
                if (state.grad.is_valid()) {
                    throw std::logic_error(
                        "AdamOptimizer::step: dense gradient buffer is allocated for " + name +
                        " while compact AoS geometry gradients are bound (would silently drop dense grad)");
                }
            } else {
                state.grad.set_stream(batch_stream);
            }
            state.lazy_step.set_stream(batch_stream);
        };

        for (const auto type : contiguous) {
            prepare_contiguous(type);
        }
        if (n_entries > 0) {
            if (mean_step_far_mask_storage_.is_valid()) {
                mean_step_far_mask_storage_.sync_to_stream(batch_stream);
            }
            if (crop_damping_mask_.is_valid()) {
                crop_damping_mask_.sync_to_stream(batch_stream);
            }
            if (batch_screen_share_max != nullptr) {
                geosun::splat::core::waitForCUDAStream(batch_stream, splat_data_._max_screen_share.stream());
                if (scaling_entry_idx >= 0 && screen_share_penalty_ > 0.0f &&
                    screen_share_limit_ > 0.0f && screen_share_limit_ < 1.0f) {
                    entries[scaling_entry_idx].ss_active_block = prepare_ss_active_block(
                        static_cast<size_t>(batch_screen_share_n), batch_screen_share_max,
                        screen_share_limit_, batch_stream);
                }
            }
            if (gut_cfg.blend_peak != nullptr ||
                gut_cfg.scale_loss_out != nullptr || gut_cfg.erank_loss_out != nullptr ||
                gut_cfg.dc_loss_out != nullptr || gut_cfg.opacity_loss_out != nullptr) {
                geosun::splat::core::waitForCUDAStream(batch_stream, geosun::splat::core::getCurrentCUDAStream());
            }
            const uint8_t* active_bp =
                active_block_bp_for(gut_cfg.blend_peak, active_n, batch_stream);
            fast_lfs::optimizer::RayDepthStepArgs ray_depth;
            bool ray_depth_proposed = false;
            bool ray_depth_sparse = false;
            const auto* means_state = get_state(ParamType::Means);
            const bool have_means_grad =
                use_compact_geom ||
                (means_state != nullptr && means_state->grad.is_valid() && means_state->grad.numel() > 0);
            if (ray_depth_camera != nullptr && !ray_depth_skipped && ray_depth_bound() && have_means_grad) {
                auto& rotations = splat_data_.rotation_raw();
                const auto n = ray_depth_state_.shape()[0];
                // One float per row between the two halves: the proposed dt.
                if (!ray_depth_scratch_.is_valid() || ray_depth_scratch_.numel() != n)
                    ray_depth_scratch_ = geosun::splat::core::Tensor::empty({n}, geosun::splat::core::Device::CUDA);
                ray_depth_state_.sync_to_stream(batch_stream);
                rotations.sync_to_stream(batch_stream);
                ray_depth_scratch_.sync_to_stream(batch_stream);
                ray_depth_sparse =
                    gut_cfg.trust_blend_peak_for_active && active_bp != nullptr &&
                    active_n == n;
                ray_depth.state = ray_depth_state_.ptr<float>();
                ray_depth.means = splat_data_.means().ptr<float>();
                ray_depth.log_scales = splat_data_.scaling_raw().ptr<float>();
                ray_depth.rotations = rotations.ptr<float>();
                if (use_compact_geom) {
                    ray_depth.means_grad = compact_geom_grads_.aos_base + CompactGeomGradBinding::kMeansOffset;
                    ray_depth.means_grad_stride = CompactGeomGradBinding::kStrideFloats;
                    ray_depth.means_grad_index_map = compact_geom_grads_.gid_to_vis;
                } else {
                    ray_depth.means_grad = means_state->grad.ptr<float>();
                    ray_depth.means_grad_stride = 3;
                    ray_depth.means_grad_index_map = nullptr;
                }
                ray_depth.camera = ray_depth_camera;
                ray_depth.far_limit = ray_depth_far_limit_;
                ray_depth.proposals = ray_depth_scratch_.ptr<float>();
                ray_depth.n = static_cast<int>(n);
                ray_depth.lr = ray_depth_lr_;
                ray_depth.mean_lr = static_cast<float>(get_param_lr(ParamType::Means));
                ray_depth.crop_damping_mask = crop_damping_mask_ptr();
                ray_depth.crop_damping_mask_size = crop_damping_mask_size();
                ray_depth.cropbox_lr_scale = cropbox_lr_scale_;
                if (per_splat_mean_step_) {
                    ray_depth.mean_step_far_mask = mean_step_far_mask_;
                    ray_depth.mean_step_far_mask_n = mean_step_far_mask_n_;
                    ray_depth.mean_step_median_extent = mean_step_median_extent_;
                }
                ray_depth.active_block_bp = ray_depth_sparse ? active_bp : nullptr;
                if (!has_frozen_tail && splat_data_.has_valid_chunk_aabb(n)) {
                    splat_data_.chunk_aabb_tensor().sync_to_stream(batch_stream);
                    ray_depth.chunk_aabb = splat_data_.chunk_aabb_ptr_if_valid(n);
                    splat_data_.chunk_aabb_tensor().set_stream(batch_stream);
                }
                if (!has_frozen_tail && splat_data_.has_valid_chunk_max_log_scale(n)) {
                    splat_data_.chunk_max_log_scale_tensor().sync_to_stream(batch_stream);
                    ray_depth.chunk_max_log_scale = splat_data_.chunk_max_log_scale_ptr_if_valid(n);
                    splat_data_.chunk_max_log_scale_tensor().set_stream(batch_stream);
                }
                {
                    gsplat_lfs::GutProfScope prof_rdp(gsplat_lfs::GutProfStage::OptRayDepthProp, batch_stream);
                    fast_lfs::optimizer::ray_depth_propose(ray_depth, batch_stream);
                }
                ray_depth_proposed = true;
            }
            bool any_lazy = false;
            if (gut_cfg.blend_peak != nullptr) {
                const int check_grad = gut_cfg.trust_blend_peak_for_active ? 0 : 1;
                for (int i = 0; i < n_entries; ++i) {
                    if (entries[i].step_count <= 100 || entries[i].lazy_step == nullptr) {
                        continue;
                    }
                    switch (entry_types[i]) {
                    case ParamType::Means:
                    case ParamType::Scaling:
                        if (!ray_depth_proposed || ray_depth_sparse) {
                            entries[i].allow_lazy = 1;
                            entries[i].check_grad_for_active = check_grad;
                            any_lazy = true;
                        }
                        break;
                    case ParamType::Rotation:
                    case ParamType::Opacity:
                    case ParamType::Sh0:
                        entries[i].allow_lazy = 1;
                        entries[i].check_grad_for_active = check_grad;
                        any_lazy = true;
                        break;
                    default:
                        break;
                    }
                }
            }
            has_lazy_pending_ = has_lazy_pending_ || any_lazy;
            const fast_lfs::optimizer::GutRegularizationArgs gut_reg{
                .blend_peak = gut_cfg.blend_peak,
                .log_scale_weight = gut_cfg.log_scale_weight,
                .erank_weight = gut_cfg.erank_weight,
                .flatten_weight = gut_cfg.flatten_weight,
                .dc_weight = gut_cfg.dc_weight,
                .scale_loss_out = gut_cfg.scale_loss_out,
                .erank_loss_out = gut_cfg.erank_loss_out,
                .dc_loss_out = gut_cfg.dc_loss_out,
                .dc_max_rgb = gut_cfg.dc_max_rgb,
                .opacity_reg_weight = gut_cfg.opacity_reg_weight,
                .active_block_bp = active_bp,
                .min_scale_axis_log_ratio = min_scale_axis_log_ratio_,
                .opacity_loss_out = gut_cfg.opacity_loss_out};
            if (active_bp != nullptr) {
                gsplat_lfs::GutSubstageProfiler::instance().sample_active_blocks(
                    active_bp,
                    static_cast<uint32_t>(joint_adam::n_bounds_for_prims(active_n)),
                    batch_stream);
            }
            {
                gsplat_lfs::GutProfScope prof_adam(gsplat_lfs::GutProfStage::OptAdamBatch, batch_stream);
                fast_lfs::optimizer::adam_step_joint_contiguous_batched(
                    entries, n_entries,
                    crop_damping_mask_ptr(), crop_damping_mask_size(), cropbox_lr_scale_,
                    static_cast<float>(config_.beta1),
                    static_cast<float>(config_.beta2),
                    static_cast<float>(config_.eps),
                    batch_stream,
                    batch_mean_step_scale_raw, batch_mean_step_scale_n,
                    mean_step_median_extent_, mean_step_far_mask_, mean_step_far_mask_n_,
                    batch_screen_share_max, batch_screen_share_n, screen_share_limit_, screen_share_penalty_,
                    gut_reg);
            }
            if (has_frozen_tail) {
                splat_data_.invalidate_chunk_aabb();
                splat_data_.invalidate_chunk_max_log_scale();
            }
            if (batch_screen_share_max != nullptr) {
                splat_data_._max_screen_share.set_stream(batch_stream);
            }
            if (ray_depth_proposed) {
                gsplat_lfs::GutProfScope prof_rdc(gsplat_lfs::GutProfStage::OptRayDepthComm, batch_stream);
                fast_lfs::optimizer::ray_depth_commit(ray_depth, batch_stream);
            }
        }
        clear_compact_geom_grads(batch_stream);
        if (fused_sb_iteration_ == iteration) {
            zeroed_in_step_mask_ |= static_cast<uint8_t>(1u << static_cast<int>(ParamType::SbParams));
        } else if (splat_data_.has_spherical_beta() && iteration >= sb_start_iter_) {
            step_param(ParamType::SbParams, iteration);
            auto& sb = splat_data_.sb_params();
            if (sb.is_valid() && sb.numel() > 0) {
                if (gut_cfg.blend_peak != nullptr) {
                    geosun::splat::core::waitForCUDAStream(sb.stream(), geosun::splat::core::getCurrentCUDAStream());
                }
                if (crop_damping_mask_.is_valid()) {
                    crop_damping_mask_.sync_to_stream(sb.stream());
                }
                const float sb_lr = static_cast<float>(get_param_lr(ParamType::SbParams));
                kernels::launch_gut_sb_post_step(
                    sb.ptr<__half>(),
                    static_cast<size_t>(sb.size(0)),
                    splat_data_.get_sb_lobes(),
                    sb_min_beta_,
                    4.0f,
                    sb_lr * sb_color_reg_,
                    sb_lr * sb_chroma_reg_,
                    gut_cfg.blend_peak,
                    sb.stream(),
                    crop_damping_mask_ptr(),
                    crop_damping_mask_size(),
                    cropbox_lr_scale_,
                    static_cast<uint32_t>(std::max(1, iteration)));
            }
        }
        last_step_stream_ = batch_stream;
        gut_sh0_fusion_enabled_ = false;
        gut_sh0_dc_weight_ = 0.0f;
        gut_sh0_dc_max_rgb_ = 1.0f;
        gut_sh0_dc_loss_out_ = nullptr;
        clear_active_block_bp();
    }

    uint8_t* AdamOptimizer::prepare_active_block_bp(const size_t n_prims, const float* blend_peak_ptr,
                                                    const cudaStream_t stream) {
        clear_active_block_bp();
        if (n_prims == 0 || blend_peak_ptr == nullptr) {
            return nullptr;
        }
        // 1 bit per 32-splat warp (1 byte per 256-splat chunk), padded to a 4-byte multiple
        // so scatter can set bits lock-free with 32-bit atomicOr.
        const size_t n_chunks = (n_prims + 255u) / 256u;
        const size_t n_bytes = (n_chunks + 3u) & ~size_t(3u);
        if (!active_block_bp_buf_.is_valid() ||
            active_block_bp_buf_.device() != geosun::splat::core::Device::CUDA ||
            active_block_bp_buf_.dtype() != geosun::splat::core::DataType::UInt8 ||
            active_block_bp_buf_.numel() < n_bytes) {
            const size_t cap = std::max(n_bytes, active_block_bp_buf_.is_valid() ? active_block_bp_buf_.numel() : size_t(0));
            active_block_bp_buf_ = geosun::splat::core::Tensor::empty(
                {cap}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::UInt8);
        }
        active_block_bp_buf_.sync_to_stream(stream);
        LFS_CUDA_CHECK_MSG(
            cudaMemsetAsync(active_block_bp_buf_.ptr<uint8_t>(), 0, n_bytes * sizeof(uint8_t), stream),
            "AdamOptimizer::prepare_active_block_bp memset");
        active_block_bp_buf_.set_stream(stream);
        active_block_bp_for_blend_peak_ = blend_peak_ptr;
        active_block_bp_n_ = n_prims;
        active_block_bp_valid_ = true;
        return active_block_bp_buf_.ptr<uint8_t>();
    }

    uint8_t* AdamOptimizer::prepare_ss_active_block(const size_t n_prims, const float* shares_ptr,
                                                    const float limit, const cudaStream_t stream) {
        if (n_prims == 0 || shares_ptr == nullptr || !(limit > 0.0f && limit < 1.0f)) {
            return nullptr;
        }
        const size_t n_blocks = joint_adam::n_bounds_for_prims(n_prims);
        const bool need_alloc =
            !ss_active_block_buf_.is_valid() ||
            ss_active_block_buf_.device() != geosun::splat::core::Device::CUDA ||
            ss_active_block_buf_.dtype() != geosun::splat::core::DataType::UInt8 ||
            ss_active_block_buf_.numel() < n_blocks;
        const bool need_dirty =
            need_alloc ||
            ss_active_block_for_ptr_ != shares_ptr ||
            ss_active_block_n_ != n_prims ||
            limit < ss_active_block_limit_ ||
            ss_active_block_limit_ <= 0.0f;
        if (need_alloc) {
            const size_t cap = std::max(n_blocks, ss_active_block_buf_.is_valid() ? ss_active_block_buf_.numel() : size_t(0));
            ss_active_block_buf_ = geosun::splat::core::Tensor::empty(
                {cap}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::UInt8);
        }
        ss_active_block_buf_.sync_to_stream(stream);
        if (need_dirty) {
            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(ss_active_block_buf_.ptr<uint8_t>(), 1, n_blocks * sizeof(uint8_t), stream),
                "AdamOptimizer::prepare_ss_active_block memset");
        }
        ss_active_block_buf_.set_stream(stream);
        ss_active_block_for_ptr_ = shares_ptr;
        ss_active_block_n_ = n_prims;
        ss_active_block_limit_ = limit;
        return ss_active_block_buf_.ptr<uint8_t>();
    }

    const uint8_t* AdamOptimizer::active_block_bp_for(const float* blend_peak, const size_t n_prims,
                                                      const cudaStream_t stream) {
        if (!active_block_bp_valid_ || blend_peak == nullptr ||
            blend_peak != active_block_bp_for_blend_peak_ || n_prims != active_block_bp_n_ ||
            !active_block_bp_buf_.is_valid()) {
            return nullptr;
        }
        active_block_bp_buf_.sync_to_stream(stream);
        return active_block_bp_buf_.ptr<uint8_t>();
    }

    void AdamOptimizer::flush_lazy_steps() {
        clear_compact_geom_grads();
        if (!has_lazy_pending_) {
            return;
        }
        refresh_screen_share_buffer();
        fast_lfs::optimizer::JointContiguousBatchEntry entries[5];
        int n_entries = 0;
        cudaStream_t batch_stream = nullptr;
        const float* batch_mean_step_scale_raw = nullptr;
        int batch_mean_step_scale_n = 0;
        bool need_mean_step_far = false;
        float* flush_screen_share_max = nullptr;
        int flush_screen_share_n = 0;
        const ParamType contiguous[] = {
            ParamType::Means, ParamType::Sh0, ParamType::Scaling,
            ParamType::Rotation, ParamType::Opacity};
        bool flushed_sh0 = false;

        const size_t active_n = splat_data_.active_trainable_count();
        const bool has_frozen_tail = splat_data_.has_frozen_tail();
        for (const auto type : contiguous) {
            auto& param_live = get_param(type);
            if (!param_live.is_valid() || param_live.numel() == 0) {
                continue;
            }
            const auto name = param_name(type);
            const auto it = states_.find(name);
            if (it == states_.end()) {
                continue;
            }
            auto& state = it->second;
            if (!state.is_joint() || !state.exp_avg.is_valid() || !state.joint_bounds.is_valid() ||
                !state.lazy_step.is_valid() || state.step_count <= 0) {
                continue;
            }
            const size_t param_total_rows = param_live.shape()[0];
            const size_t param_size = has_frozen_tail ? std::min(param_total_rows, active_n) : param_total_rows;
            if (param_size != state.size) {
                continue;
            }
            cudaStream_t execution_stream = state.exp_avg.stream();
            if (execution_stream == nullptr) {
                execution_stream = param_live.stream();
            }
            if (batch_stream == nullptr) {
                batch_stream = execution_stream;
            }
            geosun::splat::core::waitForCUDAStream(batch_stream, param_live.stream());
            geosun::splat::core::waitForCUDAStream(batch_stream, state.exp_avg.stream());
            geosun::splat::core::waitForCUDAStream(batch_stream, state.joint_bounds.stream());
            geosun::splat::core::waitForCUDAStream(batch_stream, state.lazy_step.stream());
            const size_t feature_dim = param_live.numel() / param_total_rows;
            const double bias_correction1_rcp =
                1.0 / (1.0 - std::pow(config_.beta1, state.step_count));
            const double bias_correction2_sqrt_rcp =
                1.0 / std::sqrt(1.0 - std::pow(config_.beta2, state.step_count));
            auto& e = entries[n_entries++];
            e.param = param_live.ptr<float>();
            e.packed = state.exp_avg.ptr<uint8_t>();
            e.bounds = state.joint_bounds.ptr<float>();
            e.grad = nullptr;
            e.n_prims = static_cast<int>(state.size);
            e.n_attr = static_cast<int>(feature_dim);
            e.bits = state.joint_bits;
            e.lr = static_cast<float>(get_param_lr(type));
            e.bias_correction1_rcp = static_cast<float>(bias_correction1_rcp);
            e.bias_correction2_sqrt_rcp = static_cast<float>(bias_correction2_sqrt_rcp);
            if (type == ParamType::Means) {
                static_assert(geosun::splat::core::SplatData::kChunkAabbBlockSize % joint_adam::kBlockSize == 0,
                              "SplatData::kChunkAabbBlockSize must be a multiple of joint_adam::kBlockSize");
                if (!has_frozen_tail && splat_data_.has_valid_chunk_aabb(param_size)) {
                    splat_data_.chunk_aabb_tensor().sync_to_stream(batch_stream);
                    e.chunk_aabb = splat_data_.chunk_aabb_ptr_if_valid(param_size);
                    splat_data_.chunk_aabb_tensor().set_stream(batch_stream);
                }
                if (per_splat_mean_step_) {
                    auto& scaling = splat_data_.scaling_raw();
                    if (scaling.is_valid() && scaling.numel() > 0) {
                        geosun::splat::core::waitForCUDAStream(batch_stream, scaling.stream());
                        batch_mean_step_scale_raw = scaling.ptr<float>();
                        batch_mean_step_scale_n = static_cast<int>(param_size * 3u);
                        e.apply_mean_step = 1;
                        need_mean_step_far = true;
                    }
                }
            }
            e.sr_seed = joint_adam::stochastic_rounding_enabled()
                            ? static_cast<uint32_t>(state.step_count)
                            : 0u;
            e.lazy_step = state.lazy_step.ptr<int32_t>();
            e.step_count = static_cast<int>(state.step_count);
            param_live.set_stream(batch_stream);
            state.exp_avg.set_stream(batch_stream);
            state.joint_bounds.set_stream(batch_stream);
            state.lazy_step.set_stream(batch_stream);
            if (type == ParamType::Scaling) {
                e.apply_gut_scale_reg = 1;
                if (!has_frozen_tail && splat_data_.has_valid_chunk_max_log_scale(param_size)) {
                    splat_data_.chunk_max_log_scale_tensor().sync_to_stream(batch_stream);
                    e.chunk_max_log_scale = splat_data_.chunk_max_log_scale_ptr_if_valid(param_size);
                    splat_data_.chunk_max_log_scale_tensor().set_stream(batch_stream);
                }
                if (screen_share_max_ != nullptr &&
                    screen_share_n_ == static_cast<int>(param_size) &&
                    splat_data_._max_screen_share.is_valid()) {
                    e.apply_screen_share = 1;
                    flush_screen_share_max = screen_share_max_;
                    flush_screen_share_n = screen_share_n_;
                }
            }
            if (type == ParamType::Sh0) {
                flushed_sh0 = true;
            }
        }
        if (n_entries > 0) {
            if (need_mean_step_far && mean_step_far_mask_storage_.is_valid()) {
                mean_step_far_mask_storage_.sync_to_stream(batch_stream);
            }
            if (crop_damping_mask_.is_valid()) {
                crop_damping_mask_.sync_to_stream(batch_stream);
            }
            if (has_frozen_tail) {
                splat_data_.invalidate_chunk_aabb();
                splat_data_.invalidate_chunk_max_log_scale();
            }
            if (flush_screen_share_max != nullptr) {
                geosun::splat::core::waitForCUDAStream(batch_stream, splat_data_._max_screen_share.stream());
            }
            fast_lfs::optimizer::GutRegularizationArgs flush_gut_reg{};
            flush_gut_reg.min_scale_axis_log_ratio = min_scale_axis_log_ratio_;
            fast_lfs::optimizer::adam_step_joint_contiguous_batched(
                entries, n_entries,
                crop_damping_mask_ptr(), crop_damping_mask_size(), cropbox_lr_scale_,
                static_cast<float>(config_.beta1),
                static_cast<float>(config_.beta2),
                static_cast<float>(config_.eps),
                batch_stream,
                batch_mean_step_scale_raw, batch_mean_step_scale_n,
                mean_step_median_extent_, mean_step_far_mask_, mean_step_far_mask_n_,
                flush_screen_share_max, flush_screen_share_n, 0.0f, 0.0f,
                flush_gut_reg, /*flush_only=*/true);
            if (has_frozen_tail) {
                splat_data_.invalidate_chunk_aabb();
                splat_data_.invalidate_chunk_max_log_scale();
            }
            if (flush_screen_share_max != nullptr) {
                splat_data_._max_screen_share.set_stream(batch_stream);
            }
            if (flushed_sh0) {
                mark_sh0_oob_dirty();
            }
        }
        if (splat_data_.has_spherical_beta()) {
            const auto sb_name = param_name(ParamType::SbParams);
            if (const auto sb_it = states_.find(sb_name); sb_it != states_.end()) {
                auto& sb_state = sb_it->second;
                auto& sb_live = get_param(ParamType::SbParams);
                const int sb_lobes = splat_data_.get_sb_lobes();
                if (sb_live.is_valid() && sb_live.numel() > 0 && sb_lobes > 0 &&
                    sb_state.is_sb_shrank() && sb_state.exp_avg.is_valid() &&
                    sb_state.lazy_step.is_valid() &&
                    sb_state.step_count > 0 && sb_live.shape()[0] == sb_state.size) {
                    cudaStream_t sb_stream = sb_state.exp_avg.stream();
                    if (sb_stream == nullptr)
                        sb_stream = sb_live.stream();
                    geosun::splat::core::waitForCUDAStream(sb_stream, sb_state.exp_avg.stream());
                    geosun::splat::core::waitForCUDAStream(sb_stream, sb_state.lazy_step.stream());
                    if (crop_damping_mask_.is_valid()) {
                        crop_damping_mask_.sync_to_stream(sb_stream);
                    }
                    const double bias_correction2_sqrt_rcp =
                        1.0 / std::sqrt(1.0 - std::pow(config_.beta2, sb_state.step_count));
                    const uint32_t sr_seed = joint_adam::stochastic_rounding_enabled()
                                                 ? static_cast<uint32_t>(sb_state.step_count)
                                                 : 0u;
                    fast_lfs::optimizer::adam_step_sb_shrank_from_color(
                        sb_live.ptr<__half>(),
                        reinterpret_cast<uint16_t*>(sb_state.exp_avg.ptr<uint8_t>()),
                        sb_state.lazy_step.ptr<int32_t>(),
                        nullptr,
                        nullptr,
                        nullptr,
                        0,
                        crop_damping_mask_ptr(),
                        crop_damping_mask_size(),
                        cropbox_lr_scale_,
                        static_cast<int>(sb_state.size),
                        sb_lobes,
                        static_cast<float>(get_param_lr(ParamType::SbParams)) * sb_shrank::kStepLrScale,
                        static_cast<float>(config_.beta2),
                        static_cast<float>(config_.eps),
                        static_cast<float>(bias_correction2_sqrt_rcp),
                        sb_min_beta_,
                        4.0f,
                        0.0f,
                        0.0f,
                        nullptr,
                        static_cast<int>(sb_state.step_count),
                        /*allow_lazy=*/false,
                        /*flush_only=*/true,
                        sb_stream,
                        sr_seed);
                    sb_state.exp_avg.set_stream(sb_stream);
                    sb_state.lazy_step.set_stream(sb_stream);
                }
            }
        }
        has_lazy_pending_ = false;
    }

    size_t AdamOptimizer::compute_state_growth(ParamType /*type*/, size_t n_new) const {
        return n_new;
    }

    void AdamOptimizer::allocate_gradients() {
        allocate_gradients(config_.initial_capacity);
    }

    void AdamOptimizer::allocate_gradients(const size_t capacity) {
        for (const auto type : all_param_types()) {
            auto& param = get_param(type);
            const auto name = param_name(type);
            auto& state = states_[name];

            if (!param.is_valid() || param.numel() == 0) {
                state = AdamParamState{};
                state.size = 0;
                continue;
            }

            const size_t param_size = std::min(param.shape()[0], splat_data_.active_trainable_count());
            const size_t alloc_cap = std::max(capacity, param_size);
            alloc_quantized_state(type, state, param, alloc_cap, alloc_cap);
            state.exp_avg.set_name("adam." + name + ".exp_avg");
            state.grad = {};
            state.sh0_oob_block = {};
            state.capacity = alloc_cap;
            state.size = param_size;
            state.step_count = 0;
            if (type == ParamType::Sh0) {
                last_dc_max_rgb_ = 0.0f;
            }
            LOG_DEBUG("allocate_gradients({}): cap={}", name, state.capacity);
        }
        LOG_DEBUG("Allocated gradients for {} parameter groups", states_.size());
    }

    void AdamOptimizer::zero_grad(int /*iteration*/) {
        clear_compact_geom_grads();
        const uint8_t already_zeroed = std::exchange(zeroed_in_step_mask_, 0);
        for (const auto type : all_param_types()) {
            if ((already_zeroed & (1u << static_cast<int>(type))) != 0) {
                continue;
            }
            const auto name = param_name(type);
            const auto it = states_.find(name);
            if (it == states_.end()) {
                continue;
            }
            auto& state = it->second;
            if (state.grad.is_valid() && state.grad.numel() > 0) {
                const bool allow_short_pooled =
                    (type == ParamType::SbParams || type == ParamType::Sh0);
                if (!allow_short_pooled) {
                    LFS_ASSERT_MSG(state.size <= state.grad.shape()[0],
                                   std::format("AdamOptimizer::zero_grad: {} optimizer state has {} rows "
                                               "but its grad buffer only {}",
                                               name, state.size, state.grad.shape()[0]));
                }
                const size_t rows_to_zero = std::min(state.size, state.grad.shape()[0]);
                const size_t bytes = rows_to_zero * (state.grad.numel() / state.grad.shape()[0]) * sizeof(float);
                LFS_CUDA_CHECK(cudaMemsetAsync(state.grad.ptr<float>(), 0, bytes, state.grad.stream()));
            }
        }
    }

    geosun::splat::core::Tensor& AdamOptimizer::get_param(ParamType type) {
        switch (type) {
        case ParamType::Means: return splat_data_.means();
        case ParamType::Sh0: return splat_data_.sh0();
        case ParamType::Scaling: return splat_data_.scaling_raw();
        case ParamType::Rotation: return splat_data_.rotation_raw();
        case ParamType::Opacity: return splat_data_.opacity_raw();
        case ParamType::SbParams: return splat_data_.sb_params();
        }
        throw std::runtime_error("Invalid ParamType");
    }

    geosun::splat::core::Tensor& AdamOptimizer::get_grad(ParamType type) {
        const auto name = param_name(type);
        const auto it = states_.find(name);
        if (it == states_.end()) {
            init_state(type, false);
        }
        ensure_grad(type);
        return states_[name].grad;
    }

    void AdamOptimizer::release_grad(ParamType type) {
        const auto it = states_.find(param_name(type));
        if (it != states_.end() && it->second.grad.is_valid()) {
            it->second.grad = {};
        }
    }

    std::string AdamOptimizer::param_name(ParamType type) const {
        switch (type) {
        case ParamType::Means: return "means";
        case ParamType::Sh0: return "sh0";
        case ParamType::Scaling: return "scaling";
        case ParamType::Rotation: return "rotation";
        case ParamType::Opacity: return "opacity";
        case ParamType::SbParams: return "sb_params";
        }
        return "unknown";
    }

    // Every param's quantised scale tensor is per-primitive, length = active trainable count.
    size_t AdamOptimizer::scale_row_count(ParamType /*type*/) const {
        return splat_data_.active_trainable_count();
    }

    const bool* AdamOptimizer::crop_damping_mask_ptr() const {
        return crop_damping_mask_.is_valid() && crop_damping_mask_.numel() > 0
                   ? crop_damping_mask_.ptr<bool>()
                   : nullptr;
    }

    int AdamOptimizer::crop_damping_mask_size() const {
        return crop_damping_mask_.is_valid()
                   ? static_cast<int>(crop_damping_mask_.numel())
                   : 0;
    }

    void AdamOptimizer::alloc_quantized_state(ParamType type, AdamParamState& state,
                                              const geosun::splat::core::Tensor& param,
                                              size_t moment_capacity, size_t prim_capacity) {
        using namespace joint_adam;
        const auto& shape = param.shape();
        const size_t prim_rows = scale_row_count(type);
        prim_capacity = std::max(prim_capacity, prim_rows);

        const size_t moment_rows = std::min(shape[0], prim_rows);
        moment_capacity = std::max(moment_capacity, moment_rows);

        if (type == ParamType::SbParams) {
            // Spherical Beta SHrank: 2 grouped uint16 log2(v) states per lobe (4 B/lobe:
            // v_rgb, v_geom), stored as [N, sb_lobes * 4] uint8 with zero per-block bounds.
            const int sb_lobes = splat_data_.get_sb_lobes();
            if (sb_lobes <= 0) {
                throw std::runtime_error("alloc_quantized_state: sb_params requires positive sb_lobes");
            }
            state.joint_bits = AdamParamState::kJointBitsSbShrank;
            const geosun::splat::core::TensorShape packed_shape(
                {moment_rows, static_cast<size_t>(sb_lobes * sb_shrank::kBytesPerLobe)});
            const size_t packed_cap_rows = moment_capacity;
            const bool moment_direct = packed_cap_rows > packed_shape[0];
            if (moment_direct && packed_cap_rows > 0) {
                state.exp_avg = geosun::splat::core::Tensor::zeros_direct(
                    packed_shape, packed_cap_rows, param.device(), geosun::splat::core::DataType::UInt8);
            } else {
                state.exp_avg = geosun::splat::core::Tensor::zeros(
                    packed_shape, param.device(), geosun::splat::core::DataType::UInt8);
            }
            state.joint_bounds = {};
            return;
        }

        // Means stay 16-bit (4 B/cell) by default to preserve sub-mm metric LAS positioning;
        // Rotation/Scaling/Opacity/Sh0 (11 scalars) use 8-bit zero-reserved joint codec (2 B/cell,
        // saving 22 B/splat = 504 MiB at 24M splats). Optional env overrides support A/B ablation.
        const int bits = [&]() -> int {
            if (type == ParamType::Means) {
                if (const auto env =
                        geosun::splat::core::environment::unsigned_integer<unsigned int>(
                            "GSPLAT_ADAM_BITS_MEANS");
                    env && *env == 8u) {
                    return 8;
                }
                return 16;
            }
            if (const auto env =
                    geosun::splat::core::environment::unsigned_integer<unsigned int>(
                        "GSPLAT_ADAM_BITS_NON_MEANS");
                env && *env == 16u) {
                return 16;
            }
            return 8;
        }();
        const int bpc = bytes_per_cell(bits);
        state.joint_bits = bits;

        // Contiguous [N_active, C] -> [N_active, C * bpc]
        size_t row_elems = 1;
        for (size_t d = 1; d < shape.rank(); ++d)
            row_elems *= shape[d];
        const geosun::splat::core::TensorShape packed_shape({moment_rows, row_elems * static_cast<size_t>(bpc)});
        const size_t packed_cap_rows = moment_capacity;

        const bool moment_direct = packed_cap_rows > packed_shape[0];
        if (moment_direct && packed_cap_rows > 0) {
            state.exp_avg = geosun::splat::core::Tensor::zeros_direct(
                packed_shape, packed_cap_rows, param.device(), geosun::splat::core::DataType::UInt8);
        } else {
            state.exp_avg = geosun::splat::core::Tensor::zeros(
                packed_shape, param.device(), geosun::splat::core::DataType::UInt8);
        }
        // All-zero packed + bounds → free zero moments (no 128 zero-point).

        ensure_joint_bounds_capacity(state.joint_bounds, prim_rows, prim_capacity,
                                     param.device(), /*zero_all=*/false);
    }

    void AdamOptimizer::init_state(ParamType type, bool allocate_grad) {
        auto& param = get_param(type);
        const auto name = param_name(type);

        if (type == ParamType::SbParams && (!param.is_valid() || param.numel() == 0)) {
            auto& state = states_[name];
            state = AdamParamState{};
            state.size = 0;
            return;
        }
        if (!param.is_valid()) {
            throw std::runtime_error("init_state: " + name + " not valid");
        }
        if (param.ndim() == 0) {
            throw std::runtime_error("init_state: " + name + " has rank 0");
        }

        auto& state = states_[name];
        const size_t param_size = splat_data_.has_frozen_tail()
                                      ? std::min(param.shape()[0], splat_data_.active_trainable_count())
                                      : param.shape()[0];
        const size_t initial_cap = compute_new_capacity(0, param_size);
        auto active_grad_shape_dims = param.shape().dims();
        active_grad_shape_dims[0] = param_size;
        const geosun::splat::core::TensorShape active_grad_shape(active_grad_shape_dims);

        if (allocate_grad && (!state.grad.is_valid() || state.grad.numel() == 0)) {
            // Color/SB grads stay pooled & exact-sized so transient reads do not pin max_cap VRAM.
            if (is_pooled_grad_param(type)) {
                state.grad = geosun::splat::core::Tensor::zeros(active_grad_shape, param.device());
            } else {
                state.grad = (initial_cap > param_size)
                                 ? geosun::splat::core::Tensor::zeros_direct(active_grad_shape, initial_cap)
                                 : geosun::splat::core::Tensor::zeros(active_grad_shape, param.device());
            }
        }

        const size_t prim_capacity = std::max(initial_cap, param_size);
        alloc_quantized_state(type, state, param, initial_cap, prim_capacity);
        state.capacity = prim_capacity;
        state.size = param_size;
        state.step_count = 0;
        if (type == ParamType::Sh0) {
            state.sh0_oob_block = {};
            last_dc_max_rgb_ = 0.0f;
        }
        LOG_DEBUG("Initialized optimizer state for {}: size={}, capacity={}", name, param_size, state.capacity);
    }

    void AdamOptimizer::ensure_grad(ParamType type) {
        auto& param = get_param(type);
        const auto name = param_name(type);
        if (!states_.contains(name)) {
            init_state(type, false);
        }

        auto& state = states_[name];
        const size_t active_rows =
            (param.is_valid() && param.ndim() > 0)
                ? (splat_data_.has_frozen_tail()
                       ? std::min(param.shape()[0], splat_data_.active_trainable_count())
                       : param.shape()[0])
                : 0u;
        if (state.grad.is_valid() && state.grad.numel() > 0) {
            if ((type == ParamType::SbParams || type == ParamType::Sh0) &&
                param.is_valid() && param.ndim() > 0 &&
                state.grad.shape()[0] < active_rows) {
                grow_grad_rows(state.grad, name, state.grad.shape()[0],
                               active_rows, active_rows, true);
            }
            return;
        }
        if (type == ParamType::SbParams && (!param.is_valid() || param.numel() == 0)) {
            if (!state.grad.is_valid()) {
                const auto dev = splat_data_.means().is_valid()
                                     ? splat_data_.means().device()
                                     : geosun::splat::core::Device::CUDA;
                state.grad = geosun::splat::core::Tensor::zeros(geosun::splat::core::TensorShape({0}), dev);
            }
            return;
        }
        if (!param.is_valid() || param.ndim() == 0) {
            throw std::runtime_error("ensure_grad: " + name + " param invalid");
        }

        auto grad_dims = param.shape().dims();
        grad_dims[0] = active_rows;
        const geosun::splat::core::TensorShape grad_shape(grad_dims);

        if (is_pooled_grad_param(type)) {
            // Pooled exact allocation: fused GUT color/SB steps avoid materializing max_cap grads.
            state.grad = geosun::splat::core::Tensor::zeros(grad_shape, param.device());
            state.grad.set_name("adam." + name + ".grad");
            if (state.size == 0) {
                state.size = active_rows;
            }
            state.capacity = std::max(state.capacity, active_rows);
            return;
        }

        const size_t param_size = active_rows;
        const size_t alloc_cap = state.capacity > param_size ? state.capacity : param_size;
        state.grad = (alloc_cap > param_size)
                         ? geosun::splat::core::Tensor::zeros_direct(grad_shape, alloc_cap)
                         : geosun::splat::core::Tensor::zeros(grad_shape, param.device());
        state.grad.set_name("adam." + name + ".grad");
        state.size = param_size;
        state.capacity = std::max(state.capacity, alloc_cap);
    }

    void AdamOptimizer::step_param(ParamType type, const int iteration) {
        (void)iteration;
        flush_lazy_steps();
        auto& param = get_param(type);
        if (!param.is_valid() || param.numel() == 0) {
            return;
        }

        const auto name = param_name(type);
        if (!states_.contains(name)) {
            init_state(type, false);
        }

        auto& state = states_[name];
        if (!state.grad.is_valid() || state.grad.numel() == 0 ||
            !state.exp_avg.is_valid() || state.exp_avg.numel() == 0) {
            return;
        }

        state.step_count++;

        auto& param_live = get_param(type);

        const double bias_correction1_rcp = 1.0 / (1.0 - std::pow(config_.beta1, state.step_count));
        const double bias_correction2_sqrt_rcp = 1.0 / std::sqrt(1.0 - std::pow(config_.beta2, state.step_count));
        const float param_lr = static_cast<float>(get_param_lr(type));

        cudaStream_t execution_stream = state.grad.stream();
        if (execution_stream == nullptr) {
            execution_stream = param_live.stream();
        }
        if (execution_stream == nullptr) {
            execution_stream = state.exp_avg.stream();
        }
        geosun::splat::core::waitForCUDAStream(execution_stream, param_live.stream());
        geosun::splat::core::waitForCUDAStream(execution_stream, state.exp_avg.stream());
        if (state.joint_bounds.is_valid())
            geosun::splat::core::waitForCUDAStream(execution_stream, state.joint_bounds.stream());
        geosun::splat::core::waitForCUDAStream(execution_stream, state.grad.stream());
        if (crop_damping_mask_.is_valid()) {
            crop_damping_mask_.sync_to_stream(execution_stream);
        }

        if (state.is_sb_shrank()) {
            const size_t param_size = param_live.shape()[0];
            if (param_size != state.size) {
                throw std::runtime_error("Optimizer state desync: " + name);
            }
            const int sb_lobes = splat_data_.get_sb_lobes();
            if (sb_lobes <= 0 || param_live.dtype() != geosun::splat::core::DataType::Float16) {
                throw std::runtime_error("AdamOptimizer::step_param: invalid sb_params state");
            }
            const uint32_t sr_seed = joint_adam::stochastic_rounding_enabled()
                                         ? static_cast<uint32_t>(state.step_count)
                                         : 0u;
            fast_lfs::optimizer::adam_step_sb_shrank_contiguous_fp16_raw(
                param_live.ptr<__half>(),
                reinterpret_cast<uint16_t*>(state.exp_avg.ptr<uint8_t>()),
                state.grad.ptr<float>(),
                crop_damping_mask_ptr(),
                crop_damping_mask_size(),
                cropbox_lr_scale_,
                static_cast<int>(state.size),
                sb_lobes,
                param_lr * sb_shrank::kStepLrScale,
                static_cast<float>(config_.beta2),
                static_cast<float>(config_.eps),
                static_cast<float>(bias_correction2_sqrt_rcp),
                execution_stream,
                sr_seed,
                static_cast<int>(state.grad.shape()[0]));
            param_live.set_stream(execution_stream);
            state.exp_avg.set_stream(execution_stream);
            state.grad.set_stream(execution_stream);
            if (state.lazy_step.is_valid()) {
                state.lazy_step.sync_to_stream(execution_stream);
                state.lazy_step.fill_(static_cast<float>(state.step_count), execution_stream);
                state.lazy_step.set_stream(execution_stream);
            }
            return;
        }

        // Contiguous params use adam_step_joint_contiguous_raw.
        if (state.is_joint()) {
            if (!state.joint_bounds.is_valid()) {
                throw std::runtime_error("AdamOptimizer::step_param: joint state missing bounds");
            }
            const size_t param_total_rows = param_live.shape()[0];
            const size_t param_size = splat_data_.has_frozen_tail()
                                          ? std::min(param_total_rows, splat_data_.active_trainable_count())
                                          : param_total_rows;
            if (param_size != state.size) {
                throw std::runtime_error("Optimizer state desync: " + name);
            }
            const size_t feature_dim = param_live.numel() / param_total_rows;
            float* share_max = nullptr;
            int share_n = 0;
            float share_limit = 0.0f;
            float share_penalty = 0.0f;
            if (type == ParamType::Scaling) {
                refresh_screen_share_buffer();
                if (screen_share_max_ != nullptr &&
                    screen_share_n_ == static_cast<int>(param_size) &&
                    splat_data_._max_screen_share.is_valid()) {
                    share_max = screen_share_max_;
                    share_n = screen_share_n_;
                    share_limit = screen_share_limit_;
                    share_penalty = screen_share_penalty_;
                    geosun::splat::core::waitForCUDAStream(execution_stream, splat_data_._max_screen_share.stream());
                }
            }
            const uint32_t sr_seed = joint_adam::stochastic_rounding_enabled()
                                         ? static_cast<uint32_t>(state.step_count)
                                         : 0u;
            fast_lfs::optimizer::adam_step_joint_contiguous_raw(
                param_live.ptr<float>(),
                state.exp_avg.ptr<uint8_t>(),
                state.joint_bounds.ptr<float>(),
                state.grad.ptr<float>(),
                crop_damping_mask_ptr(),
                crop_damping_mask_size(),
                cropbox_lr_scale_,
                static_cast<int>(state.size),
                static_cast<int>(feature_dim),
                state.joint_bits,
                param_lr,
                static_cast<float>(config_.beta1),
                static_cast<float>(config_.beta2),
                static_cast<float>(config_.eps),
                static_cast<float>(bias_correction1_rcp),
                static_cast<float>(bias_correction2_sqrt_rcp),
                execution_stream,
                share_max,
                share_n,
                share_limit,
                share_penalty,
                sr_seed,
                static_cast<int>(state.grad.shape()[0]));
            param_live.set_stream(execution_stream);
            state.exp_avg.set_stream(execution_stream);
            state.joint_bounds.set_stream(execution_stream);
            state.grad.set_stream(execution_stream);
            if (share_max != nullptr && splat_data_._max_screen_share.is_valid()) {
                splat_data_._max_screen_share.set_stream(execution_stream);
            }
            if (state.lazy_step.is_valid()) {
                state.lazy_step.sync_to_stream(execution_stream);
                state.lazy_step.fill_(static_cast<float>(state.step_count), execution_stream);
                state.lazy_step.set_stream(execution_stream);
            }
            if (type == ParamType::Means) {
                splat_data_.invalidate_chunk_aabb();
            }
            if (type == ParamType::Scaling) {
                splat_data_.invalidate_chunk_max_log_scale();
            }
            if (type == ParamType::Sh0) {
                mark_sh0_oob_dirty();
            }
            return;
        }

        throw std::runtime_error(
            "AdamOptimizer::step_param: non-joint state is unsupported "
            "(joint (u,log_s) is the only Adam codec)");
    }

    bool AdamOptimizer::can_fuse_gut_sh0(const int /*iteration*/) const {
        if (!gut_sh0_fusion_enabled_ || splat_data_.size() <= 0) {
            return false;
        }
        const auto& param = const_cast<AdamOptimizer*>(this)->get_param(ParamType::Sh0);
        return param.is_valid() && param.numel() > 0;
    }

    bool AdamOptimizer::step_gut_fused_sh0(
        const int iteration,
        const float* v_colors,
        const int color_stride,
        const float* blend_peak,
        const cudaStream_t execution_stream,
        const int32_t* gid_to_vis,
        const bool clamp_sh0_nonneg) {
        if (!can_fuse_gut_sh0(iteration) || v_colors == nullptr || color_stride < 3) {
            return false;
        }
        const auto type = ParamType::Sh0;
        const auto name = param_name(type);
        if (!states_.contains(name) || !states_[name].exp_avg.is_valid() || states_[name].exp_avg.numel() == 0) {
            init_state(type, false);
        }
        auto& state = states_[name];
        if (!state.exp_avg.is_valid() || state.exp_avg.numel() == 0 ||
            !state.is_joint() || !state.joint_bounds.is_valid()) {
            return false;
        }
        auto& param_live = get_param(type);
        const size_t param_total_rows = param_live.shape()[0];
        const size_t param_size = splat_data_.has_frozen_tail()
                                      ? std::min(param_total_rows, splat_data_.active_trainable_count())
                                      : param_total_rows;
        if (param_size != state.size) {
            throw std::runtime_error("Optimizer state desync: " + name + " (step_gut_fused_sh0)");
        }
        ensure_lazy_step_capacity(state.lazy_step, param_size, state.capacity, param_live.device(),
                                  static_cast<int32_t>(state.step_count), /*reset_all=*/false);

        state.step_count++;
        const double bias_correction1_rcp = 1.0 / (1.0 - std::pow(config_.beta1, state.step_count));
        const double bias_correction2_sqrt_rcp = 1.0 / std::sqrt(1.0 - std::pow(config_.beta2, state.step_count));
        const float param_lr = static_cast<float>(get_param_lr(type));
        const uint32_t sr_seed = joint_adam::stochastic_rounding_enabled()
                                     ? static_cast<uint32_t>(state.step_count)
                                     : 0u;

        geosun::splat::core::waitForCUDAStream(execution_stream, param_live.stream());
        geosun::splat::core::waitForCUDAStream(execution_stream, state.exp_avg.stream());
        geosun::splat::core::waitForCUDAStream(execution_stream, state.joint_bounds.stream());
        geosun::splat::core::waitForCUDAStream(execution_stream, state.lazy_step.stream());
        if (crop_damping_mask_.is_valid()) {
            crop_damping_mask_.sync_to_stream(execution_stream);
        }

        fast_lfs::optimizer::JointContiguousBatchEntry entry{};
        entry.param = param_live.ptr<float>();
        entry.packed = state.exp_avg.ptr<uint8_t>();
        entry.bounds = state.joint_bounds.ptr<float>();
        entry.grad = const_cast<float*>(v_colors);
        entry.n_prims = static_cast<int>(state.size);
        entry.n_attr = static_cast<int>(param_live.numel() / param_total_rows);
        entry.bits = state.joint_bits;
        entry.lr = param_lr;
        entry.bias_correction1_rcp = static_cast<float>(bias_correction1_rcp);
        entry.bias_correction2_sqrt_rcp = static_cast<float>(bias_correction2_sqrt_rcp);
        entry.zero_grad = 0;
        entry.apply_gut_dc_reg = 1;
        entry.sh0_oob_block = prepare_sh0_oob_block(
            state, param_size, gut_sh0_dc_weight_, gut_sh0_dc_max_rgb_, execution_stream);
        entry.grad_stride = color_stride;
        entry.grad_scale = 0.28209479177387814f; // SH_C0
        entry.grad_index_map = gid_to_vis;
        entry.clamp_sh0_nonneg = clamp_sh0_nonneg ? 1 : 0;
        entry.sr_seed = sr_seed;
        entry.lazy_step = state.lazy_step.is_valid() ? state.lazy_step.ptr<int32_t>() : nullptr;
        entry.step_count = static_cast<int>(state.step_count);
        if (state.step_count > 100 && entry.lazy_step != nullptr) {
            entry.allow_lazy = 1;
            entry.check_grad_for_active = (blend_peak == nullptr) ? 1 : 0;
            has_lazy_pending_ = true;
        }

        if (gut_sh0_dc_loss_out_ != nullptr) {
            const cudaStream_t caller_stream = geosun::splat::core::getCurrentCUDAStream();
            if (caller_stream != execution_stream) {
                geosun::splat::core::waitForCUDAStream(execution_stream, caller_stream);
            }
        }
        const uint8_t* active_bp = active_block_bp_for(blend_peak, param_size, execution_stream);
        const fast_lfs::optimizer::GutRegularizationArgs gut_reg{
            .blend_peak = blend_peak,
            .dc_weight = gut_sh0_dc_weight_,
            .dc_loss_out = gut_sh0_dc_loss_out_,
            .dc_max_rgb = gut_sh0_dc_max_rgb_,
            .active_block_bp = active_bp};
        fast_lfs::optimizer::adam_step_joint_contiguous_batched(
            &entry, 1,
            crop_damping_mask_ptr(), crop_damping_mask_size(), cropbox_lr_scale_,
            static_cast<float>(config_.beta1),
            static_cast<float>(config_.beta2),
            static_cast<float>(config_.eps),
            execution_stream,
            nullptr, 0, 0.0f, nullptr, 0,
            nullptr, 0, 0.0f, 0.0f,
            gut_reg);

        param_live.set_stream(execution_stream);
        state.exp_avg.set_stream(execution_stream);
        state.joint_bounds.set_stream(execution_stream);
        state.lazy_step.set_stream(execution_stream);
        if (state.grad.is_valid()) {
            state.grad = {};
        }
        gut_sh0_fusion_enabled_ = false;
        gut_sh0_dc_weight_ = 0.0f;
        gut_sh0_dc_max_rgb_ = 1.0f;
        gut_sh0_dc_loss_out_ = nullptr;
        fused_sh0_iteration_ = iteration;
        return true;
    }

    bool AdamOptimizer::can_fuse_gut_sb(const int iteration) const {
        if (!splat_data_.has_spherical_beta() ||
            iteration < sb_start_iter_ || splat_data_.size() <= 0 ||
            splat_data_.get_sb_lobes() <= 0) {
            return false;
        }
        const auto& param = const_cast<AdamOptimizer*>(this)->get_param(ParamType::SbParams);
        return param.is_valid() && param.numel() > 0;
    }

    bool AdamOptimizer::step_gut_fused_sb(
        const int iteration,
        const float* v_colors,
        const float* dirs,
        float* v_means,
        const int color_stride,
        const float* blend_peak,
        const cudaStream_t execution_stream,
        const int32_t* gid_to_vis,
        const bool trust_blend_peak,
        const int v_means_stride) {
        if (!can_fuse_gut_sb(iteration) || v_colors == nullptr || dirs == nullptr || color_stride < 3) {
            return false;
        }
        const auto type = ParamType::SbParams;
        const auto name = param_name(type);
        if (!states_.contains(name) || !states_[name].exp_avg.is_valid() || states_[name].exp_avg.numel() == 0) {
            init_state(type, false);
        }
        auto& state = states_[name];
        if (!state.exp_avg.is_valid() || state.exp_avg.numel() == 0 ||
            !state.is_sb_shrank()) {
            return false;
        }
        auto& param_live = get_param(type);
        const size_t param_size = param_live.shape()[0];
        if (param_size != state.size) {
            throw std::runtime_error("Optimizer state desync: " + name + " (step_gut_fused_sb)");
        }
        ensure_lazy_step_capacity(state.lazy_step, param_size, state.capacity, param_live.device(),
                                  static_cast<int32_t>(state.step_count), /*reset_all=*/false);

        state.step_count++;
        const double bias_correction2_sqrt_rcp = 1.0 / std::sqrt(1.0 - std::pow(config_.beta2, state.step_count));
        const float sb_lr = static_cast<float>(get_param_lr(type));
        const uint32_t sr_seed = joint_adam::stochastic_rounding_enabled()
                                     ? static_cast<uint32_t>(state.step_count)
                                     : 0u;

        geosun::splat::core::waitForCUDAStream(execution_stream, param_live.stream());
        geosun::splat::core::waitForCUDAStream(execution_stream, state.exp_avg.stream());
        geosun::splat::core::waitForCUDAStream(execution_stream, state.lazy_step.stream());
        if (crop_damping_mask_.is_valid()) {
            crop_damping_mask_.sync_to_stream(execution_stream);
        }

        const bool allow_lazy = (state.step_count > 100 && state.lazy_step.is_valid());
        if (allow_lazy) {
            has_lazy_pending_ = true;
        }

        const uint8_t* active_bp = active_block_bp_for(blend_peak, param_size, execution_stream);
        fast_lfs::optimizer::adam_step_sb_shrank_from_color(
            param_live.ptr<__half>(),
            reinterpret_cast<uint16_t*>(state.exp_avg.ptr<uint8_t>()),
            state.lazy_step.is_valid() ? state.lazy_step.ptr<int32_t>() : nullptr,
            v_colors,
            dirs,
            v_means,
            color_stride,
            crop_damping_mask_ptr(),
            crop_damping_mask_size(),
            cropbox_lr_scale_,
            static_cast<int>(state.size),
            splat_data_.get_sb_lobes(),
            sb_lr * sb_shrank::kStepLrScale,
            static_cast<float>(config_.beta2),
            static_cast<float>(config_.eps),
            static_cast<float>(bias_correction2_sqrt_rcp),
            sb_min_beta_,
            4.0f,
            sb_lr * sb_color_reg_,
            sb_lr * sb_chroma_reg_,
            blend_peak,
            static_cast<int>(state.step_count),
            allow_lazy,
            /*flush_only=*/false,
            execution_stream,
            sr_seed,
            gid_to_vis,
            trust_blend_peak,
            active_bp,
            v_means_stride);

        param_live.set_stream(execution_stream);
        state.exp_avg.set_stream(execution_stream);
        state.lazy_step.set_stream(execution_stream);
        if (state.grad.is_valid()) {
            state.grad = {};
        }
        fused_sb_iteration_ = iteration;
        return true;
    }

    void AdamOptimizer::reset_state_at_indices(ParamType type, const std::vector<int64_t>& indices) {
        if (indices.empty())
            return;
        flush_lazy_steps();

        const auto name = param_name(type);
        if (!states_.contains(name))
            return;

        auto& state = states_[name];

        if (state.is_sb_shrank()) {
            if (!state.exp_avg.is_valid()) {
                LOG_WARN("reset_state_at_indices: {} shrank state invalid", name);
                return;
            }
            const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
            const size_t idx_bytes = indices.size() * sizeof(int64_t);
            int64_t* d_indices = nullptr;
            LFS_CUDA_CHECK(cudaMallocAsync(&d_indices, idx_bytes, stream));
            LFS_CUDA_CHECK(cudaMemcpyAsync(d_indices, indices.data(), idx_bytes, cudaMemcpyHostToDevice, stream));
            geosun::splat::core::waitForCUDAStream(stream, state.exp_avg.stream());
            const int n_groups = static_cast<int>(tensor_row_size(state.exp_avg) / sizeof(uint16_t));
            const size_t n_rows = std::min(state.size, splat_data_.active_trainable_count());
            if (n_groups > 0 && n_rows > 0) {
                fast_lfs::optimizer::sb_shrank_zero_rows_at_indices(
                    reinterpret_cast<uint16_t*>(state.exp_avg.ptr<uint8_t>()),
                    d_indices,
                    static_cast<int>(indices.size()),
                    n_groups,
                    static_cast<int>(n_rows),
                    stream);
            }
            state.exp_avg.set_stream(stream);
            LFS_CUDA_CHECK(cudaFreeAsync(d_indices, stream));
            return;
        }

        if (!state.is_joint() || !state.exp_avg.is_valid() || !state.joint_bounds.is_valid()) {
            LOG_WARN("reset_state_at_indices: {} joint packed/bounds invalid", name);
            return;
        }
        // Encode true (m,v)=(0,0) under current block bounds (u=0,log_s=0).
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        const size_t idx_bytes = indices.size() * sizeof(int64_t);
        int64_t* d_indices = nullptr;
        LFS_CUDA_CHECK(cudaMallocAsync(&d_indices, idx_bytes, stream));
        LFS_CUDA_CHECK(cudaMemcpyAsync(d_indices, indices.data(), idx_bytes, cudaMemcpyHostToDevice, stream));
        geosun::splat::core::waitForCUDAStream(stream, state.exp_avg.stream());
        geosun::splat::core::waitForCUDAStream(stream, state.joint_bounds.stream());
        const int bpc = joint_adam::bytes_per_cell(state.joint_bits);
        const int row_bytes = static_cast<int>(tensor_row_size(state.exp_avg));
        const int n_attr = bpc > 0 ? row_bytes / bpc : 0;
        const size_t n_rows = std::min(state.size, splat_data_.active_trainable_count());
        if (n_attr > 0 && n_rows > 0) {
            fast_lfs::optimizer::joint_encode_zero_rows_at_indices(
                state.exp_avg.ptr<uint8_t>(),
                state.joint_bounds.ptr<float>(),
                d_indices,
                static_cast<int>(indices.size()),
                n_attr,
                state.joint_bits,
                static_cast<int>(n_rows),
                stream);
        }
        state.exp_avg.set_stream(stream);
        LFS_CUDA_CHECK(cudaFreeAsync(d_indices, stream));
        if (type == ParamType::Sh0) {
            mark_sh0_oob_dirty();
        }
    }

    void AdamOptimizer::reset_state_at_indices(ParamType type, const geosun::splat::core::Tensor& indices) {
        if (!indices.is_valid() || indices.numel() == 0)
            return;
        if (indices.ndim() != 1)
            throw std::runtime_error("reset_state_at_indices: indices must be one-dimensional");
        if (indices.dtype() != geosun::splat::core::DataType::Int32 &&
            indices.dtype() != geosun::splat::core::DataType::Int64) {
            throw std::runtime_error("reset_state_at_indices: indices must be int32 or int64");
        }

        if (indices.device() == geosun::splat::core::Device::CUDA) {
            auto device_indices = indices.is_contiguous() ? indices : indices.contiguous();
            if (device_indices.dtype() != geosun::splat::core::DataType::Int64) {
                device_indices = device_indices.to(geosun::splat::core::DataType::Int64);
            }
            const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
            geosun::splat::core::waitForCUDAStream(stream, device_indices.stream());
            relocate_params_at_indices_gpu(
                type, device_indices.ptr<int64_t>(), device_indices.numel());
            device_indices.set_stream(stream);
            return;
        }

        const auto cpu_indices = indices.is_contiguous() ? indices : indices.contiguous();
        std::vector<int64_t> host_indices;
        host_indices.reserve(cpu_indices.numel());
        if (cpu_indices.dtype() == geosun::splat::core::DataType::Int64) {
            const auto* ptr = cpu_indices.ptr<int64_t>();
            host_indices.assign(ptr, ptr + cpu_indices.numel());
        } else {
            const auto* ptr = cpu_indices.ptr<int32_t>();
            for (size_t i = 0; i < cpu_indices.numel(); ++i) {
                host_indices.push_back(static_cast<int64_t>(ptr[i]));
            }
        }
        reset_state_at_indices(type, host_indices);
    }

    void AdamOptimizer::extend_state_by_gather(ParamType type, const geosun::splat::core::Tensor& indices) {
        flush_lazy_steps();
        const auto name = param_name(type);
        if (!states_.contains(name))
            return;

        const size_t n_new = indices.numel();
        if (n_new == 0)
            return;

        auto& param = get_param(type);
        auto& state = states_[name];
        const size_t new_size = state.size + n_new;

        if (type == ParamType::SbParams &&
            (!param.is_valid() || param.numel() == 0 || !state.exp_avg.is_valid())) {
            return;
        }

        if (!param.is_valid() || param.shape().rank() == 0) {
            LOG_WARN("extend_state_by_gather: {} param invalid", name);
            return;
        }
        if (!state.exp_avg.is_valid() || state.exp_avg.ndim() == 0) {
            LOG_WARN("extend_state_by_gather: {} state invalid", name);
            return;
        }

        if (state.is_sb_shrank()) {
            const bool fits = state.exp_avg.capacity() > 0 && new_size <= state.exp_avg.capacity();
            if (fits) {
                state.exp_avg.append_gather(indices);
            } else {
                note_slow_path_grow("extend_state_by_gather(sb_shrank)", name);
                state.exp_avg = geosun::splat::core::Tensor::cat(
                    {state.exp_avg, state.exp_avg.index_select(0, indices)}, 0);
                const size_t target_cap = compute_new_capacity(new_size, new_size);
                state.exp_avg.reserve(target_cap);
            }
            state.capacity = std::max(state.exp_avg.capacity(), state.exp_avg.shape()[0]);
            const size_t prim_cap = std::max(new_size, state.capacity);
            if (state.lazy_step.is_valid()) {
                ensure_lazy_step_capacity(state.lazy_step, new_size, prim_cap,
                                          param.device(), static_cast<int32_t>(state.step_count),
                                          /*reset_all=*/false);
            }
            state.size = new_size;
            return;
        }

        if (state.is_joint()) {
            const bool pooled_grad = is_pooled_grad_param(type);
            const bool defer_pooled_grad = (type == ParamType::Sh0);
            // Joint packed [N, C*bpc]: gather rows; grow bounds table for new N.
            const bool grad_has_capacity =
                pooled_grad || !state.grad.is_valid() || state.grad.capacity() > 0;
            const bool fits = grad_has_capacity && state.exp_avg.capacity() > 0 &&
                              new_size <= state.exp_avg.capacity() &&
                              (pooled_grad || !state.grad.is_valid() || new_size <= state.grad.capacity());
            if (fits) {
                state.exp_avg.append_gather(indices);
                if (!defer_pooled_grad) {
                    grow_grad_rows(state.grad, name, state.size, new_size, new_size, pooled_grad);
                }
            } else {
                note_slow_path_grow("extend_state_by_gather(joint)", name);
                state.exp_avg = geosun::splat::core::Tensor::cat(
                    {state.exp_avg, state.exp_avg.index_select(0, indices)}, 0);
                const size_t target_cap = compute_new_capacity(new_size, new_size);
                state.exp_avg.reserve(target_cap);
                if (!defer_pooled_grad) {
                    grow_grad_rows(state.grad, name, state.size, new_size, target_cap, pooled_grad);
                }
            }
            // Bounds: grow-only to cover ceil(new_N/256); zero-init new blocks only.
            const size_t old_N = new_size - n_new;
            const size_t prim_cap =
                state.capacity > 0 ? state.capacity
                                   : compute_new_capacity(new_size, new_size);
            ensure_joint_bounds_capacity(state.joint_bounds, new_size, prim_cap,
                                         param.device(), /*zero_all=*/false);
            if (state.lazy_step.is_valid()) {
                ensure_lazy_step_capacity(state.lazy_step, new_size, prim_cap,
                                          param.device(), static_cast<int32_t>(state.step_count),
                                          /*reset_all=*/false);
            }
            // raw gather copies codes across blocks with different bounds → garbage.
            // Transcode decode(src bounds) → encode(dst bounds) for the new rows.
            if (n_new > 0 && state.joint_bounds.is_valid()) {
                const int bpc = joint_adam::bytes_per_cell(state.joint_bits);
                const int row_bytes = static_cast<int>(tensor_row_size(state.exp_avg));
                const int n_attr = bpc > 0 ? row_bytes / bpc : 0;
                if (n_attr > 0) {
                    const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
                    geosun::splat::core::waitForCUDAStream(stream, state.exp_avg.stream());
                    geosun::splat::core::waitForCUDAStream(stream, state.joint_bounds.stream());
                    geosun::splat::core::waitForCUDAStream(stream, indices.stream());
                    const bool idx_i64 = indices.dtype() == geosun::splat::core::DataType::Int64;
                    geosun::splat::core::Tensor idx64;
                    const int64_t* idx_ptr = nullptr;
                    if (idx_i64) {
                        idx_ptr = indices.ptr<int64_t>();
                    } else {
                        idx64 = indices.to(geosun::splat::core::DataType::Int64);
                        geosun::splat::core::waitForCUDAStream(stream, idx64.stream());
                        idx_ptr = idx64.ptr<int64_t>();
                    }
                    fast_lfs::optimizer::joint_transcode_gathered_rows_at_indices(
                        state.exp_avg.ptr<uint8_t>(),
                        state.joint_bounds.ptr<float>(),
                        idx_ptr,
                        static_cast<int>(n_new),
                        static_cast<int>(old_N),
                        n_attr,
                        state.joint_bits,
                        stream);
                    state.exp_avg.set_stream(stream);
                    state.joint_bounds.set_stream(stream);
                }
            }
            state.size = new_size;
            state.capacity = state.exp_avg.capacity();
            if (type == ParamType::Means) {
                splat_data_.invalidate_chunk_aabb();
            }
            if (type == ParamType::Scaling) {
                splat_data_.invalidate_chunk_max_log_scale();
            }
            if (type == ParamType::Sh0) {
                mark_sh0_oob_dirty();
            }
            return;
        }

        throw std::runtime_error(
            "extend_state_by_gather: non-joint Adam state is unsupported "
            "(joint (u,log_s) is the only codec)");
    }

    void AdamOptimizer::extend_state_for_new_params(ParamType type, const size_t n_new) {
        flush_lazy_steps();
        const auto name = param_name(type);
        if (!states_.contains(name)) {
            LOG_DEBUG("extend_state_for_new_params({}): state not found, skipping", name);
            return;
        }

        auto& param = get_param(type);
        auto& state = states_[name];
        if (type == ParamType::SbParams &&
            (!param.is_valid() || param.numel() == 0 || !state.exp_avg.is_valid())) {
            return;
        }

        const size_t growth = compute_state_growth(type, n_new);
        const size_t new_size = state.size + growth;

        if (!param.is_valid() || param.shape().rank() == 0) {
            throw std::runtime_error("extend_state: " + name + " invalid");
        }
        if (!state.exp_avg.is_valid() || state.exp_avg.ndim() == 0) {
            throw std::runtime_error("extend_state: " + name + " state invalid");
        }

        if (state.is_sb_shrank()) {
            const size_t prim_n = splat_data_.has_frozen_tail()
                                      ? new_size
                                      : splat_data_.active_trainable_count();
            const bool fits = state.exp_avg.capacity() > 0 && new_size <= state.exp_avg.capacity();
            if (fits) {
                state.exp_avg.append_zeros(growth);
            } else {
                note_slow_path_grow("extend_state_for_new_params(sb_shrank)", name);
                auto old_packed = std::move(state.exp_avg);
                const size_t grow_base = std::max(prim_n, new_size);
                const size_t prim_cap = compute_new_capacity(grow_base, grow_base);
                alloc_quantized_state(type, state, param, prim_cap, prim_cap);
                if (state.exp_avg.is_valid() && state.exp_avg.capacity() < prim_cap) {
                    state.exp_avg.reserve(prim_cap);
                }
                if (old_packed.is_valid() && old_packed.numel() > 0 &&
                    state.exp_avg.is_valid() && state.exp_avg.numel() > 0) {
                    const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
                    geosun::splat::core::waitForCUDAStream(stream, old_packed.stream());
                    geosun::splat::core::waitForCUDAStream(stream, state.exp_avg.stream());
                    const size_t copy_bytes = std::min(old_packed.bytes(), state.exp_avg.bytes());
                    LFS_CUDA_CHECK(cudaMemcpyAsync(
                        state.exp_avg.data_ptr(), old_packed.data_ptr(),
                        copy_bytes, cudaMemcpyDeviceToDevice, stream));
                    LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
                }
            }
            const size_t packed_cap = std::max(state.exp_avg.capacity(), state.exp_avg.shape()[0]);
            state.capacity = packed_cap;
            const size_t prim_cap = std::max(prim_n, state.capacity);
            if (state.lazy_step.is_valid()) {
                ensure_lazy_step_capacity(state.lazy_step, prim_n, prim_cap,
                                          param.device(), static_cast<int32_t>(state.step_count),
                                          /*reset_all=*/false);
            }
            state.size = new_size;
            LFS_DEBUG_ASSERT_MSG(state.capacity >= state.size,
                                 "extend_state_for_new_params(sb_shrank): capacity < size");
            return;
        }

        if (state.is_joint()) {
            const size_t prim_n = splat_data_.has_frozen_tail()
                                      ? new_size
                                      : splat_data_.active_trainable_count();
            const bool pooled_grad = is_pooled_grad_param(type);
            const bool defer_pooled_grad = (type == ParamType::Sh0);
            const bool fits = state.exp_avg.capacity() > 0 &&
                              new_size <= state.exp_avg.capacity() &&
                              (!state.grad.is_valid() || pooled_grad || new_size <= state.grad.capacity());
            if (fits) {
                if (!defer_pooled_grad) {
                    grow_grad_rows(state.grad, name, state.size, new_size, new_size, pooled_grad);
                }
                state.exp_avg.append_zeros(growth);
            } else {
                note_slow_path_grow("extend_state_for_new_params(joint)", name);
                auto old_packed = std::move(state.exp_avg);
                const size_t grow_base = std::max(prim_n, new_size);
                const size_t prim_cap = compute_new_capacity(grow_base, grow_base);
                alloc_quantized_state(type, state, param, prim_cap, prim_cap);
                if (state.exp_avg.is_valid() && state.exp_avg.capacity() < prim_cap) {
                    state.exp_avg.reserve(prim_cap);
                }
                if (!defer_pooled_grad) {
                    grow_grad_rows(state.grad, name, state.size, new_size, prim_cap, pooled_grad);
                }
                if (old_packed.is_valid() && old_packed.numel() > 0 &&
                    state.exp_avg.is_valid() && state.exp_avg.numel() > 0) {
                    const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
                    geosun::splat::core::waitForCUDAStream(stream, old_packed.stream());
                    geosun::splat::core::waitForCUDAStream(stream, state.exp_avg.stream());
                    const size_t copy_bytes = std::min(old_packed.bytes(), state.exp_avg.bytes());
                    LFS_CUDA_CHECK(cudaMemcpyAsync(
                        state.exp_avg.data_ptr(), old_packed.data_ptr(),
                        copy_bytes, cudaMemcpyDeviceToDevice, stream));
                    LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
                }
            }
            const size_t packed_cap = std::max(state.exp_avg.capacity(), state.exp_avg.shape()[0]);
            state.capacity = packed_cap;
            const size_t prim_cap = std::max(prim_n, state.capacity);
            ensure_joint_bounds_capacity(state.joint_bounds, prim_n, prim_cap,
                                         param.device(), /*zero_all=*/false);
            if (state.lazy_step.is_valid()) {
                ensure_lazy_step_capacity(state.lazy_step, prim_n, prim_cap,
                                          param.device(), static_cast<int32_t>(state.step_count),
                                          /*reset_all=*/false);
            }
            state.size = new_size;
            LFS_DEBUG_ASSERT_MSG(state.capacity >= state.size,
                                 "extend_state_for_new_params(joint): capacity < size");

            // raw zero codes under a live mid-block's non-zero bounds do NOT
            // decode to (m,v)=(0,0). Zero-encode the newly appended prim rows.
            if (n_new > 0 && prim_n >= n_new && state.exp_avg.is_valid() &&
                state.joint_bounds.is_valid()) {
                const size_t old_prims = prim_n - n_new;
                const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
                geosun::splat::core::waitForCUDAStream(stream, state.exp_avg.stream());
                geosun::splat::core::waitForCUDAStream(stream, state.joint_bounds.stream());
                const int bpc = joint_adam::bytes_per_cell(state.joint_bits);
                const int row_bytes = static_cast<int>(tensor_row_size(state.exp_avg));
                const int n_attr = bpc > 0 ? row_bytes / bpc : 0;
                if (n_attr > 0) {
                    fast_lfs::optimizer::joint_encode_zero_rows_range(
                        state.exp_avg.ptr<uint8_t>(),
                        state.joint_bounds.ptr<float>(),
                        static_cast<int>(old_prims),
                        static_cast<int>(prim_n),
                        n_attr,
                        state.joint_bits,
                        static_cast<int>(prim_n),
                        stream);
                }
                state.exp_avg.set_stream(stream);
                state.joint_bounds.set_stream(stream);
            }
            if (type == ParamType::Means) {
                splat_data_.invalidate_chunk_aabb();
            }
            if (type == ParamType::Scaling) {
                splat_data_.invalidate_chunk_max_log_scale();
            }
            if (type == ParamType::Sh0) {
                mark_sh0_oob_dirty();
            }
            return;
        }

        throw std::runtime_error(
            "extend_state_for_new_params: non-joint Adam state is unsupported "
            "(joint (u,log_s) is the only codec)");
    }

    size_t AdamOptimizer::compute_new_capacity(const size_t current_capacity, const size_t required_size) const {
        if (current_capacity == 0) {
            if (config_.initial_capacity > 0) {
                return std::max(config_.initial_capacity, required_size);
            }
            return static_cast<size_t>(required_size * DEFAULT_GROWTH_MULTIPLIER);
        }
        const size_t grown = static_cast<size_t>(current_capacity * config_.growth_factor);
        return std::max(grown, required_size);
    }

    const AdamParamState* AdamOptimizer::get_state(ParamType type) const {
        const auto name = param_name(type);
        const auto it = states_.find(name);
        return (it != states_.end()) ? &it->second : nullptr;
    }

    AdamParamState* AdamOptimizer::get_state_mutable(ParamType type) {
        const auto name = param_name(type);
        auto it = states_.find(name);
        return (it != states_.end()) ? &it->second : nullptr;
    }

    int64_t AdamOptimizer::get_step_count(ParamType type) const {
        const auto name = param_name(type);
        const auto it = states_.find(name);
        return (it != states_.end()) ? it->second.step_count : 0;
    }

    bool AdamOptimizer::preflight_grow_capacity(const size_t n_new) {
        if (n_new == 0) {
            return true;
        }
        auto& means = get_param(ParamType::Means);
        if (!means.is_valid()) {
            return false;
        }
        const size_t old_size = means.shape()[0];
        const size_t new_size = old_size + n_new;
        if (means.capacity() >= new_size) {
            return true;
        }
        if (!means.is_external_storage()) {
            // Pooled tensors fall back to Tensor::cat in add_new_params;
            // no capacity-ensure gate to fail.
            return true;
        }
        // Grow/rebind externally backed storage once before any densify
        // mutation. Failure must leave row counts untouched.
        bool layout_changed = false;
        const bool ok = splat_data_.ensure_param_capacity(new_size, &layout_changed);
#ifndef NDEBUG
        if (ok && layout_changed) {
            auto& means_after = get_param(ParamType::Means);
            LFS_ASSERT_MSG(means_after.is_valid() && means_after.capacity() >= new_size,
                           "preflight_grow_capacity: layout changed but means not ready");
        }
#else
        (void)layout_changed;
#endif
        return ok;
    }

    void AdamOptimizer::add_new_params(ParamType type, const geosun::splat::core::Tensor& new_values, const bool validate) {
        flush_lazy_steps();
        auto& param = get_param(type);

        if (validate) {
            if (new_values.ndim() != param.ndim()) {
                throw std::runtime_error("add_new_params: rank mismatch");
            }
            for (size_t i = 1; i < param.ndim(); i++) {
                if (new_values.shape()[i] != param.shape()[i]) {
                    throw std::runtime_error("add_new_params: shape mismatch");
                }
            }
            if (new_values.device() != param.device()) {
                throw std::runtime_error("add_new_params: device mismatch");
            }
            if (new_values.dtype() != param.dtype()) {
                throw std::runtime_error("add_new_params: dtype mismatch");
            }
        }

        const size_t n_new = new_values.shape()[0];
        if (n_new == 0) {
            return;
        }

        const size_t old_size = param.shape()[0];
        const size_t new_size = old_size + n_new;
        bool layout_changed = false;
        if (param.capacity() < new_size && param.is_external_storage()) {
            // External storage cannot fall back to Tensor::cat without losing
            // its backing. Prefer preflight_grow_capacity at densify entry so
            // this safety net throws BEFORE mutating this param.
            if (!splat_data_.ensure_param_capacity(new_size, &layout_changed)) {
                throw std::runtime_error(std::format(
                    "add_new_params: external storage capacity {} < needed {} and "
                    "capacity-ensure failed",
                    param.capacity(),
                    new_size));
            }
        }
        // Re-fetch after a possible rebind because the in-flight Tensor& `param` is
        // dangling if layout_changed; never use it past this point.
        auto& param_ref = get_param(type);
#ifndef NDEBUG
        if (layout_changed) {
            // Generation advanced: any pre-ensure Tensor& / data_ptr is stale.
            LFS_ASSERT_MSG(param_ref.is_valid() && param_ref.capacity() >= new_size,
                           "add_new_params: layout changed but re-fetched param is not ready");
        }
#else
        (void)layout_changed;
#endif
        if (param_ref.capacity() >= new_size) {
            param_ref.append_zeros(n_new);
            auto appended = param_ref.slice(0, old_size, new_size);
            appended.copy_from(new_values);
        } else {
            param_ref = geosun::splat::core::Tensor::cat({param_ref, new_values}, 0);
        }
        extend_state_for_new_params(type, n_new);
    }

    void AdamOptimizer::add_new_params_gather(ParamType type, const geosun::splat::core::Tensor& indices) {
        flush_lazy_steps();
        auto& param = get_param(type);

        if (!param.is_valid()) {
            LOG_ERROR("add_new_params_gather: {} not initialized", param_name(type));
            return;
        }

        // Regular case for tensors with data
        if (param.ndim() >= 2 && param.shape()[1] == 0) {
            // This shouldn't happen for non-ShN tensors, but handle gracefully
            return;
        }

        if (indices.device() != param.device()) {
            LOG_ERROR("add_new_params_gather: device mismatch");
            return;
        }

        const size_t n_new = indices.numel();
        param.append_gather(indices);
        extend_state_for_new_params(type, n_new);
    }

    void AdamOptimizer::relocate_params_at_indices_gpu(ParamType type, const int64_t* indices_device, const size_t n_indices) {
        if (n_indices == 0)
            return;
        flush_lazy_steps();

        const auto name = param_name(type);
        if (!states_.contains(name))
            return;

        auto& state = states_[name];

        if (state.is_sb_shrank()) {
            if (!state.exp_avg.is_valid()) {
                LOG_WARN("relocate_params_at_indices_gpu: {} shrank state invalid", name);
                return;
            }
            const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
            geosun::splat::core::waitForCUDAStream(stream, state.exp_avg.stream());
            const int n_groups = static_cast<int>(tensor_row_size(state.exp_avg) / sizeof(uint16_t));
            const size_t n_rows = std::min(state.size, splat_data_.active_trainable_count());
            if (n_groups > 0 && n_rows > 0) {
                fast_lfs::optimizer::sb_shrank_zero_rows_at_indices(
                    reinterpret_cast<uint16_t*>(state.exp_avg.ptr<uint8_t>()),
                    indices_device,
                    static_cast<int>(n_indices),
                    n_groups,
                    static_cast<int>(n_rows),
                    stream);
            }
            state.exp_avg.set_stream(stream);
            return;
        }

        if (state.is_joint()) {
            if (!state.exp_avg.is_valid()) {
                LOG_WARN("relocate_params_at_indices_gpu: {} joint packed invalid", name);
                return;
            }
            if (!state.joint_bounds.is_valid()) {
                LOG_WARN("relocate_params_at_indices_gpu: {} joint bounds invalid", name);
                return;
            }
            const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
            geosun::splat::core::waitForCUDAStream(stream, state.exp_avg.stream());
            geosun::splat::core::waitForCUDAStream(stream, state.joint_bounds.stream());
            const int bpc = joint_adam::bytes_per_cell(state.joint_bits);
            const int row_bytes = static_cast<int>(tensor_row_size(state.exp_avg));
            const int n_attr = bpc > 0 ? row_bytes / bpc : 0;
            const size_t n_rows = std::min(state.size, splat_data_.active_trainable_count());
            if (n_attr > 0 && n_rows > 0) {
                fast_lfs::optimizer::joint_encode_zero_rows_at_indices(
                    state.exp_avg.ptr<uint8_t>(),
                    state.joint_bounds.ptr<float>(),
                    indices_device,
                    static_cast<int>(n_indices),
                    n_attr,
                    state.joint_bits,
                    static_cast<int>(n_rows),
                    stream);
            }
            state.exp_avg.set_stream(stream);
            if (type == ParamType::Means) {
                splat_data_.invalidate_chunk_aabb();
            }
            if (type == ParamType::Scaling) {
                splat_data_.invalidate_chunk_max_log_scale();
            }
            if (type == ParamType::Sh0) {
                mark_sh0_oob_dirty();
            }
            return;
        }
    }

    namespace {
        constexpr uint32_t ADAM_STATE_MAGIC = 0x4C464144; // "LFAD"
        // v1: fp32 moments (no scales).
        // v2: uint8 quantised moments + per-primitive fp32 scales (legacy codec only).
        // v3: per-state joint_bits marker; joint packs (exp_avg + joint_bounds at 256-splat blocks).
        // v4: explicit joint_block_size header field (32-splat warp blocks).
        // v5: SB SHrank codec (joint_bits=2, single uint16-in-uint8 [N, sb_lobes*4] tensor, no joint_bounds).
        // v6: 8-bit joint codec reserves s_q=0 for exact zero (m=0, v=0); s_q in [1..255] spans nonzero [smin, smax].
        constexpr uint32_t ADAM_STATE_VERSION = 6;

        void decode_legacy_linear_8bit_us(
            const uint8_t* packed,
            const size_t idx,
            const float umin,
            const float umax,
            const float smin,
            const float smax,
            float& u,
            float& log_s) noexcept {
            constexpr float kInv255 = 1.0f / 255.0f;
            const float u_q = static_cast<float>(packed[idx * 2u + 0u]);
            const float s_q = static_cast<float>(packed[idx * 2u + 1u]);
            u = umin + (umax - umin) * (u_q * kInv255);
            log_s = smin + (smax - smin) * (s_q * kInv255);
            if (!(log_s > 0.0f)) {
                u = 0.0f;
                log_s = 0.0f;
            }
        }

        void decode_legacy_linear_8bit_g1g2(
            const uint8_t* packed,
            const size_t idx,
            const float umin,
            const float umax,
            const float smin,
            const float smax,
            float& g1,
            float& g2) noexcept {
            float u = 0.0f;
            float log_s = 0.0f;
            decode_legacy_linear_8bit_us(packed, idx, umin, umax, smin, smax, u, log_s);
            joint_adam::Codec8::us_to_g1g2(u, log_s, g1, g2);
        }
    } // namespace

    namespace {
        std::atomic<int64_t> moment_moves_fail_after{-1};
        std::atomic<geosun::splat::core::Device> moment_moves_fail_to{geosun::splat::core::Device::CPU};
    } // namespace

    void AdamOptimizer::fail_moment_moves_for_testing(const geosun::splat::core::Device to,
                                                      const std::optional<size_t> after_moments) {
        moment_moves_fail_to.store(to);
        moment_moves_fail_after.store(after_moments ? static_cast<int64_t>(*after_moments) : -1);
    }

    bool AdamOptimizer::moments_on_host() const noexcept {
        for (const auto& [_, state] : states_)
            for (const auto* moments : {&state.exp_avg, &state.joint_bounds})
                if (moments->is_valid() && moments->device() == geosun::splat::core::Device::CPU)
                    return true;
        return false;
    }

    size_t AdamOptimizer::move_moments_to(const geosun::splat::core::Device device) {
        const int64_t fail_after = device == moment_moves_fail_to.load() ? moment_moves_fail_after.load() : -1;
        size_t bytes = 0;
        int64_t moved = 0;
        for (auto& [_, state] : states_) {
            state.grad = {};
            for (auto* moments : {&state.exp_avg, &state.joint_bounds}) {
                if (!moments->is_valid() || moments->device() == device)
                    continue;
                if (moved == fail_after)
                    throw std::bad_alloc();
                *moments = moments->to(device);
                bytes += moments->bytes();
                ++moved;
            }
        }
        return bytes;
    }

    void AdamOptimizer::serialize(std::ostream& os) const {
        os.write(reinterpret_cast<const char*>(&ADAM_STATE_MAGIC), sizeof(ADAM_STATE_MAGIC));
        os.write(reinterpret_cast<const char*>(&ADAM_STATE_VERSION), sizeof(ADAM_STATE_VERSION));
        const uint32_t joint_block_size = static_cast<uint32_t>(joint_adam::kBlockSize);
        os.write(reinterpret_cast<const char*>(&joint_block_size), sizeof(joint_block_size));

        os.write(reinterpret_cast<const char*>(&config_.lr), sizeof(config_.lr));
        os.write(reinterpret_cast<const char*>(&config_.beta1), sizeof(config_.beta1));
        os.write(reinterpret_cast<const char*>(&config_.beta2), sizeof(config_.beta2));
        os.write(reinterpret_cast<const char*>(&config_.eps), sizeof(config_.eps));
        os.write(reinterpret_cast<const char*>(&config_.growth_factor), sizeof(config_.growth_factor));
        os.write(reinterpret_cast<const char*>(&config_.initial_capacity), sizeof(config_.initial_capacity));

        const auto num_param_lrs = static_cast<uint32_t>(config_.param_lrs.size());
        os.write(reinterpret_cast<const char*>(&num_param_lrs), sizeof(num_param_lrs));
        for (const auto& [name, lr] : config_.param_lrs) {
            const auto name_len = static_cast<uint32_t>(name.size());
            os.write(reinterpret_cast<const char*>(&name_len), sizeof(name_len));
            os.write(name.data(), name_len);
            os.write(reinterpret_cast<const char*>(&lr), sizeof(lr));
        }

        const auto state_complete = [](const AdamParamState& s) {
            if (s.is_sb_shrank()) {
                return s.exp_avg.is_valid();
            }
            return s.is_joint() && s.exp_avg.is_valid() && s.joint_bounds.is_valid();
        };

        uint32_t num_states = 0;
        for (const auto& [_, state] : states_) {
            if (state_complete(state))
                ++num_states;
        }
        os.write(reinterpret_cast<const char*>(&num_states), sizeof(num_states));

        for (const auto& [name, state] : states_) {
            if (!state_complete(state))
                continue;

            const auto name_len = static_cast<uint32_t>(name.size());
            os.write(reinterpret_cast<const char*>(&name_len), sizeof(name_len));
            os.write(name.data(), name_len);
            os.write(reinterpret_cast<const char*>(&state.step_count), sizeof(state.step_count));
            os.write(reinterpret_cast<const char*>(&state.capacity), sizeof(state.capacity));
            os.write(reinterpret_cast<const char*>(&state.size), sizeof(state.size));
            // v3+: joint_bits discriminates packed joint moments (8/16) and SB SHrank (2).
            const int32_t joint_bits = state.joint_bits;
            os.write(reinterpret_cast<const char*>(&joint_bits), sizeof(joint_bits));
            if (state.is_sb_shrank()) {
                os << state.exp_avg;
            } else {
                os << state.exp_avg << state.joint_bounds;
            }
        }
        LOG_DEBUG("Serialized AdamOptimizer: {} states", num_states);
    }

    void AdamOptimizer::deserialize(std::istream& is) {
        const auto deserialize_started = std::chrono::steady_clock::now();
        uint32_t magic = 0, version = 0;
        geosun::splat::core::serialization_detail::read_exact(is, &magic, sizeof(magic), "Adam magic");
        geosun::splat::core::serialization_detail::read_exact(is, &version, sizeof(version), "Adam version");

        if (magic != ADAM_STATE_MAGIC) {
            throw std::runtime_error("Invalid AdamOptimizer checkpoint");
        }
        if (version < 1 || version > ADAM_STATE_VERSION) {
            throw std::runtime_error("Unsupported checkpoint version");
        }
        uint32_t ckpt_joint_block_size = static_cast<uint32_t>(joint_adam::kLegacyBlockSizeV3);
        if (version >= 4) {
            geosun::splat::core::serialization_detail::read_exact(
                is, &ckpt_joint_block_size, sizeof(ckpt_joint_block_size), "Adam joint block size");
            const bool supported_bs =
                (ckpt_joint_block_size == 32u || ckpt_joint_block_size == 64u ||
                 ckpt_joint_block_size == 128u || ckpt_joint_block_size == 256u);
            if (!supported_bs ||
                ckpt_joint_block_size < static_cast<uint32_t>(joint_adam::kBlockSize) ||
                (ckpt_joint_block_size % static_cast<uint32_t>(joint_adam::kBlockSize)) != 0u) {
                throw std::runtime_error(std::format(
                    "Unsupported AdamOptimizer checkpoint joint block size {} (runtime uses {})",
                    ckpt_joint_block_size, joint_adam::kBlockSize));
            }
        }

        AdamConfig loaded_config;
        geosun::splat::core::serialization_detail::read_exact(is, &loaded_config.lr, sizeof(loaded_config.lr), "Adam learning rate");
        geosun::splat::core::serialization_detail::read_exact(is, &loaded_config.beta1, sizeof(loaded_config.beta1), "Adam beta1");
        geosun::splat::core::serialization_detail::read_exact(is, &loaded_config.beta2, sizeof(loaded_config.beta2), "Adam beta2");
        geosun::splat::core::serialization_detail::read_exact(is, &loaded_config.eps, sizeof(loaded_config.eps), "Adam epsilon");
        geosun::splat::core::serialization_detail::read_exact(
            is, &loaded_config.growth_factor, sizeof(loaded_config.growth_factor), "Adam growth factor");
        geosun::splat::core::serialization_detail::read_exact(
            is, &loaded_config.initial_capacity, sizeof(loaded_config.initial_capacity), "Adam initial capacity");
        if (!std::isfinite(loaded_config.lr) || loaded_config.lr < 0.0f ||
            !std::isfinite(loaded_config.beta1) || loaded_config.beta1 < 0.0 || loaded_config.beta1 >= 1.0 ||
            !std::isfinite(loaded_config.beta2) || loaded_config.beta2 < 0.0 || loaded_config.beta2 >= 1.0 ||
            !std::isfinite(loaded_config.eps) || loaded_config.eps <= 0.0 ||
            !std::isfinite(loaded_config.growth_factor) || loaded_config.growth_factor < 1.0f ||
            loaded_config.initial_capacity > geosun::splat::core::MAX_CHECKPOINT_GAUSSIANS) {
            throw std::runtime_error("Invalid AdamOptimizer checkpoint configuration");
        }

        const auto type_from_name = [](const std::string_view name) -> std::optional<ParamType> {
            if (name == "means")
                return ParamType::Means;
            if (name == "sh0")
                return ParamType::Sh0;
            if (name == "scaling")
                return ParamType::Scaling;
            if (name == "rotation")
                return ParamType::Rotation;
            if (name == "opacity")
                return ParamType::Opacity;
            if (name == "sb_params")
                return ParamType::SbParams;
            return std::nullopt;
        };

        uint32_t num_param_lrs = 0;
        geosun::splat::core::serialization_detail::read_exact(
            is, &num_param_lrs, sizeof(num_param_lrs), "Adam parameter learning-rate count");
        if (num_param_lrs > all_param_types().size())
            throw std::runtime_error("Invalid AdamOptimizer checkpoint: too many parameter learning rates");
        for (uint32_t i = 0; i < num_param_lrs; ++i) {
            uint32_t name_len = 0;
            geosun::splat::core::serialization_detail::read_exact(
                is, &name_len, sizeof(name_len), "Adam parameter name length");
            if (name_len == 0 || name_len > 16)
                throw std::runtime_error("Invalid AdamOptimizer checkpoint: parameter name length is out of bounds");
            std::string name(name_len, '\0');
            geosun::splat::core::serialization_detail::read_exact(is, name.data(), name_len, "Adam parameter name");
            double lr = 0.0;
            geosun::splat::core::serialization_detail::read_exact(is, &lr, sizeof(lr), "Adam parameter learning rate");
            if (!type_from_name(name) || !std::isfinite(lr) || lr < 0.0 ||
                !loaded_config.param_lrs.emplace(name, lr).second) {
                throw std::runtime_error("Invalid AdamOptimizer checkpoint: invalid parameter learning rate");
            }
        }

        uint32_t num_states = 0;
        geosun::splat::core::serialization_detail::read_exact(is, &num_states, sizeof(num_states), "Adam state count");
        if (num_states > all_param_types().size())
            throw std::runtime_error("Invalid AdamOptimizer checkpoint: too many states");

        std::unordered_map<std::string, AdamParamState> loaded_states;
        for (uint32_t i = 0; i < num_states; ++i) {
            uint32_t name_len = 0;
            geosun::splat::core::serialization_detail::read_exact(is, &name_len, sizeof(name_len), "Adam state name length");
            if (name_len == 0 || name_len > 16)
                throw std::runtime_error("Invalid AdamOptimizer checkpoint: state name length is out of bounds");
            std::string name(name_len, '\0');
            geosun::splat::core::serialization_detail::read_exact(is, name.data(), name_len, "Adam state name");
            const auto maybe_type = type_from_name(name);
            if (!maybe_type || loaded_states.contains(name))
                throw std::runtime_error("Invalid AdamOptimizer checkpoint: unknown or duplicate state name");

            AdamParamState state;
            geosun::splat::core::serialization_detail::read_exact(is, &state.step_count, sizeof(state.step_count), "Adam step count");
            geosun::splat::core::serialization_detail::read_exact(is, &state.capacity, sizeof(state.capacity), "Adam state capacity");
            geosun::splat::core::serialization_detail::read_exact(is, &state.size, sizeof(state.size), "Adam state size");
            if (state.step_count < 0 || state.size > state.capacity)
                throw std::runtime_error("Invalid AdamOptimizer checkpoint: inconsistent state bounds");

            // v3 introduces per-state joint_bits; v5 adds SB SHrank (joint_bits=2).
            int32_t joint_bits = 0;
            if (version >= 3) {
                geosun::splat::core::serialization_detail::read_exact(
                    is, &joint_bits, sizeof(joint_bits), "Adam joint_bits");
                if (joint_bits != 0 && joint_bits != AdamParamState::kJointBitsSbShrank &&
                    joint_bits != 8 && joint_bits != 16)
                    throw std::runtime_error("Invalid AdamOptimizer checkpoint: unsupported joint_bits");
            }
            state.joint_bits = joint_bits;

            const ParamType ptype = *maybe_type;
            const auto& parameter = get_param(ptype);
            const size_t expected_state_size = parameter.shape()[0];
            if (!parameter.is_valid() || state.size != expected_state_size)
                throw std::runtime_error("Invalid AdamOptimizer checkpoint: state size does not match model");

            if (version == 1 || !state.has_moments()) {
                throw std::runtime_error(
                    "AdamOptimizer checkpoint uses removed legacy moment codec; "
                    "retrain or convert to joint (u,log_s) checkpoints");
            }
            if (state.is_sb_shrank()) {
                if (version < 5 || ptype != ParamType::SbParams) {
                    throw std::runtime_error(
                        "Invalid AdamOptimizer checkpoint: SB SHrank codec is only valid for v5+ sb_params");
                }
                is >> state.exp_avg;
                const int sb_lobes = splat_data_.get_sb_lobes();
                const size_t expected_cols =
                    sb_lobes > 0 ? static_cast<size_t>(sb_lobes * sb_shrank::kBytesPerLobe) : 0u;
                if (sb_lobes <= 0 ||
                    !state.exp_avg.is_valid() ||
                    state.exp_avg.dtype() != geosun::splat::core::DataType::UInt8 ||
                    state.exp_avg.ndim() != 2 ||
                    state.exp_avg.shape()[0] != parameter.shape()[0] ||
                    state.exp_avg.shape()[1] != expected_cols) {
                    throw std::runtime_error("Invalid AdamOptimizer checkpoint: SB SHrank schema mismatch");
                }
                state.joint_bounds = {};
            } else if (state.is_joint()) {
                // v3/v4 joint: packed (u,log_s) bytes + float4 bounds per block.
                is >> state.exp_avg >> state.joint_bounds;
                const size_t primitive_rows = static_cast<size_t>(splat_data_.size());
                const int bpc = joint_adam::bytes_per_cell(state.joint_bits);
                if (bpc <= 0 ||
                    state.exp_avg.dtype() != geosun::splat::core::DataType::UInt8 ||
                    !state.joint_bounds.is_valid() ||
                    state.joint_bounds.dtype() != geosun::splat::core::DataType::Float32 ||
                    state.joint_bounds.ndim() != 2 || state.joint_bounds.shape()[1] != 4) {
                    throw std::runtime_error("Invalid AdamOptimizer checkpoint: joint moment schema mismatch");
                }
                // Accept grow-only bounds tables (shape >= live blocks). Compaction
                // can leave extra zero blocks; never require strict equality.
                const size_t expected_ckpt_bounds =
                    (primitive_rows == 0)
                        ? 0u
                        : ((primitive_rows + static_cast<size_t>(ckpt_joint_block_size) - 1u) /
                           static_cast<size_t>(ckpt_joint_block_size));
                if (!state.joint_bounds.is_valid() ||
                    state.joint_bounds.shape()[0] < expected_ckpt_bounds) {
                    throw std::runtime_error("Invalid AdamOptimizer checkpoint: joint bounds size mismatch");
                }
                // Contiguous [N, C*bpc]; both 8-bit (2 B/cell) and 16-bit (4 B/cell) joint codecs are supported.
                size_t row_elems = 1;
                for (size_t d = 1; d < parameter.shape().rank(); ++d)
                    row_elems *= parameter.shape()[d];
                const bool bits_ok = (state.joint_bits == 8 || state.joint_bits == 16);
                if (!bits_ok ||
                    state.exp_avg.ndim() != 2 ||
                    state.exp_avg.shape()[0] != parameter.shape()[0] ||
                    state.exp_avg.shape()[1] != row_elems * static_cast<size_t>(bpc)) {
                    throw std::runtime_error("Invalid AdamOptimizer checkpoint: joint packed shape mismatch");
                }

                if (ptype == ParamType::SbParams) {
                    // Upgrade legacy v3/v4 joint-Adam SB moments into SHrank uint16 log2(v) state.
                    const int sb_lobes = splat_data_.get_sb_lobes();
                    if (sb_lobes <= 0 ||
                        row_elems != static_cast<size_t>(sb_lobes * geosun::splat::core::SplatData::SB_PARAMS_PER_LOBE)) {
                        throw std::runtime_error("Invalid AdamOptimizer checkpoint: legacy sb_params lobe mismatch");
                    }
                    auto src_packed = (state.exp_avg.device() == geosun::splat::core::Device::CPU)
                                          ? state.exp_avg.contiguous()
                                          : state.exp_avg.cpu().contiguous();
                    auto src_bounds = (state.joint_bounds.device() == geosun::splat::core::Device::CPU)
                                          ? state.joint_bounds.contiguous()
                                          : state.joint_bounds.cpu().contiguous();
                    const float* const bp = src_bounds.ptr<float>();
                    for (size_t b = 0; b < expected_ckpt_bounds; ++b) {
                        const float umin = bp[b * 4u + 0u];
                        const float umax = bp[b * 4u + 1u];
                        const float smin = bp[b * 4u + 2u];
                        const float smax = bp[b * 4u + 3u];
                        if (!std::isfinite(umin) || !std::isfinite(umax) ||
                            !std::isfinite(smin) || !std::isfinite(smax) ||
                            umin > umax || smin < 0.0f || smin > smax || smax > 80.0f) {
                            throw std::runtime_error(
                                "Invalid AdamOptimizer checkpoint: corrupt legacy sb_params joint bounds");
                        }
                    }
                    auto shrank_cpu = geosun::splat::core::Tensor::zeros(
                        {primitive_rows, static_cast<size_t>(sb_lobes * sb_shrank::kBytesPerLobe)},
                        geosun::splat::core::Device::CPU,
                        geosun::splat::core::DataType::UInt8);
                    const uint8_t* const pp = src_packed.ptr<uint8_t>();
                    auto* const dst_v = reinterpret_cast<uint16_t*>(shrank_cpu.ptr<uint8_t>());
                    const size_t n_attr = row_elems;
                    const size_t n_groups = static_cast<size_t>(sb_lobes * sb_shrank::kGroupsPerLobe);
                    const int legacy_bits = state.joint_bits;
                    for (size_t p = 0; p < primitive_rows; ++p) {
                        const size_t b = p / static_cast<size_t>(ckpt_joint_block_size);
                        const float umin = bp[b * 4u + 0u];
                        const float umax = bp[b * 4u + 1u];
                        const float smin = bp[b * 4u + 2u];
                        const float smax = bp[b * 4u + 3u];
                        const size_t base_cell = p * n_attr;
                        const size_t dst_base = p * n_groups;
                        for (int l = 0; l < sb_lobes; ++l) {
                            const size_t loff = base_cell + static_cast<size_t>(l * 6);
                            double v_rgb_sum = 0.0;
                            double v_geom_sum = 0.0;
                            for (int c = 0; c < 6; ++c) {
                                float g1 = 0.0f, g2 = 0.0f;
                                if (legacy_bits == 8) {
                                    if (version < 6) {
                                        decode_legacy_linear_8bit_g1g2(
                                            pp, loff + static_cast<size_t>(c), umin, umax, smin, smax, g1, g2);
                                    } else {
                                        joint_adam::Codec8::decode_g1g2(
                                            pp, loff + static_cast<size_t>(c), umin, umax, smin, smax, g1, g2);
                                    }
                                } else {
                                    joint_adam::Codec16::decode_g1g2(
                                        pp, loff + static_cast<size_t>(c), umin, umax, smin, smax, g1, g2);
                                }
                                if (!std::isfinite(g2)) {
                                    throw std::runtime_error(
                                        "Invalid AdamOptimizer checkpoint: non-finite legacy sb_params moment");
                                }
                                if (g2 > 0.0f) {
                                    if (c < 3) {
                                        v_rgb_sum += static_cast<double>(g2);
                                    } else {
                                        v_geom_sum += static_cast<double>(g2);
                                    }
                                }
                            }
                            dst_v[dst_base + static_cast<size_t>(l * 2 + 0)] =
                                sb_shrank::encode_v(static_cast<float>(v_rgb_sum / 3.0));
                            dst_v[dst_base + static_cast<size_t>(l * 2 + 1)] =
                                sb_shrank::encode_v(static_cast<float>(v_geom_sum / 3.0));
                        }
                    }
                    state.exp_avg = std::move(shrank_cpu);
                    state.joint_bounds = {};
                    state.joint_bits = AdamParamState::kJointBitsSbShrank;
                    LOG_INFO("AdamOptimizer: transcoded legacy v{} {}-bit sb_params moments to SHrank ({} splats)",
                             version, legacy_bits, primitive_rows);
                } else if (state.joint_bits == 8 && version < 6 && primitive_rows > 0) {
                    // Transcode legacy v3/v4/v5 linear 8-bit joint moments (kSQMax = 255, no reserved zero)
                    // into v6 zero-reserved 8-bit joint moments at runtime warp block size.
                    auto src_packed = (state.exp_avg.device() == geosun::splat::core::Device::CPU)
                                          ? state.exp_avg.contiguous()
                                          : state.exp_avg.cpu().contiguous();
                    auto src_bounds = (state.joint_bounds.device() == geosun::splat::core::Device::CPU)
                                          ? state.joint_bounds.contiguous()
                                          : state.joint_bounds.cpu().contiguous();
                    const float* const src_bp = src_bounds.ptr<float>();
                    for (size_t b = 0; b < expected_ckpt_bounds; ++b) {
                        const float umin = src_bp[b * 4u + 0u];
                        const float umax = src_bp[b * 4u + 1u];
                        const float smin = src_bp[b * 4u + 2u];
                        const float smax = src_bp[b * 4u + 3u];
                        if (!std::isfinite(umin) || !std::isfinite(umax) || !(umin <= umax) || !std::isfinite(umax - umin) ||
                            !std::isfinite(smin) || !std::isfinite(smax) || !(smin <= smax) || !std::isfinite(smax - smin)) {
                            throw std::runtime_error(
                                "Invalid AdamOptimizer checkpoint: corrupt legacy 8-bit joint bounds");
                        }
                    }
                    const size_t dst_bounds_n = joint_adam::n_bounds_for_prims(primitive_rows);
                    auto dst_packed = geosun::splat::core::Tensor::zeros(
                        {primitive_rows, row_elems * size_t{2}},
                        geosun::splat::core::Device::CPU,
                        geosun::splat::core::DataType::UInt8);
                    auto dst_bounds = geosun::splat::core::Tensor::zeros(
                        {dst_bounds_n, size_t{4}},
                        geosun::splat::core::Device::CPU,
                        geosun::splat::core::DataType::Float32);
                    const uint8_t* const src_pp = src_packed.ptr<uint8_t>();
                    uint8_t* const dst_pp = dst_packed.ptr<uint8_t>();
                    float* const dst_bp = dst_bounds.ptr<float>();
                    constexpr size_t kBlock = static_cast<size_t>(joint_adam::kBlockSize);
                    std::vector<float> u_buf(kBlock * row_elems, 0.0f);
                    std::vector<float> s_buf(kBlock * row_elems, 0.0f);
                    for (size_t dst_b = 0; dst_b < dst_bounds_n; ++dst_b) {
                        const size_t p_begin = dst_b * kBlock;
                        const size_t p_end = std::min(primitive_rows, p_begin + kBlock);
                        const size_t src_b = p_begin / static_cast<size_t>(ckpt_joint_block_size);
                        const float old_umin = src_bp[src_b * 4u + 0u];
                        const float old_umax = src_bp[src_b * 4u + 1u];
                        const float old_smin = src_bp[src_b * 4u + 2u];
                        const float old_smax = src_bp[src_b * 4u + 3u];
                        float umin = std::numeric_limits<float>::max();
                        float umax = std::numeric_limits<float>::lowest();
                        float smin = std::numeric_limits<float>::max();
                        float smax = std::numeric_limits<float>::lowest();
                        for (size_t p = p_begin; p < p_end; ++p) {
                            const size_t local_row = (p - p_begin) * row_elems;
                            const size_t cell_row = p * row_elems;
                            for (size_t c = 0; c < row_elems; ++c) {
                                float u = 0.0f;
                                float ls = 0.0f;
                                decode_legacy_linear_8bit_us(
                                    src_pp, cell_row + c, old_umin, old_umax, old_smin, old_smax, u, ls);
                                if (!std::isfinite(u) || !std::isfinite(ls)) {
                                    throw std::runtime_error(
                                        "Invalid AdamOptimizer checkpoint: non-finite legacy 8-bit moment");
                                }
                                u_buf[local_row + c] = u;
                                s_buf[local_row + c] = ls;
                                if (ls > 0.0f) {
                                    umin = std::min(umin, u);
                                    umax = std::max(umax, u);
                                    smin = std::min(smin, ls);
                                    smax = std::max(smax, ls);
                                }
                            }
                        }
                        if (!(umin <= umax) || !std::isfinite(umin) || !std::isfinite(umax) ||
                            !std::isfinite(umax - umin)) {
                            umin = 0.0f;
                            umax = 0.0f;
                        }
                        if (!(smin <= smax) || !std::isfinite(smin) || !std::isfinite(smax) ||
                            !std::isfinite(smax - smin)) {
                            smin = 0.0f;
                            smax = 0.0f;
                        }
                        dst_bp[dst_b * 4u + 0u] = umin;
                        dst_bp[dst_b * 4u + 1u] = umax;
                        dst_bp[dst_b * 4u + 2u] = smin;
                        dst_bp[dst_b * 4u + 3u] = smax;
                        for (size_t p = p_begin; p < p_end; ++p) {
                            const size_t local_row = (p - p_begin) * row_elems;
                            const size_t cell_row = p * row_elems;
                            for (size_t c = 0; c < row_elems; ++c) {
                                joint_adam::Codec8::encode_us(
                                    dst_pp, cell_row + c,
                                    u_buf[local_row + c], s_buf[local_row + c],
                                    umin, umax, smin, smax);
                            }
                        }
                    }
                    state.exp_avg = std::move(dst_packed);
                    state.joint_bounds = std::move(dst_bounds);
                    LOG_INFO("AdamOptimizer: transcoded legacy v{} linear 8-bit moments to v6 zero-reserved codec for '{}' ({} splats)",
                             version, name, primitive_rows);
                } else if (ckpt_joint_block_size != static_cast<uint32_t>(joint_adam::kBlockSize) &&
                           primitive_rows > 0) {
                    // Splitting a coarser block's (u_min, u_max, s_min, s_max) into N sub-blocks
                    // preserves every packed cell's decoded (u, log_s) bit-for-bit identically.
                    const size_t ratio =
                        static_cast<size_t>(ckpt_joint_block_size) /
                        static_cast<size_t>(joint_adam::kBlockSize);
                    const size_t dst_bounds = joint_adam::n_bounds_for_prims(primitive_rows);
                    auto src_cpu = (state.joint_bounds.device() == geosun::splat::core::Device::CPU)
                                       ? state.joint_bounds.contiguous()
                                       : state.joint_bounds.cpu().contiguous();
                    auto dst_cpu = geosun::splat::core::Tensor::empty(
                        {dst_bounds, size_t{4}}, geosun::splat::core::Device::CPU,
                        geosun::splat::core::DataType::Float32);
                    const float* const src_p = src_cpu.ptr<float>();
                    float* const dst_p = dst_cpu.ptr<float>();
                    for (size_t b = 0; b < dst_bounds; ++b) {
                        const size_t src_b = b / ratio;
                        std::memcpy(dst_p + b * 4u, src_p + src_b * 4u, 4u * sizeof(float));
                    }
                    state.joint_bounds = std::move(dst_cpu);
                    LOG_DEBUG("AdamOptimizer: expanded v{} joint_bounds ({} -> {} splat blocks) losslessly for '{}'",
                              version, ckpt_joint_block_size, joint_adam::kBlockSize, name);
                }
            }

            // Serialized capacity is advisory and may be attacker-controlled.
            // The validated checkpoint max_cap is reserved by load_checkpoint
            // after all state has parsed successfully.
            // SH size/capacity are float cells; serialized packed tensor sizes are bytes.
            state.capacity = state.size;
            loaded_states.emplace(std::move(name), std::move(state));
        }

        const auto cpu_decode_finished = std::chrono::steady_clock::now();
        // Tensor::to(CUDA, stream) rehomes onto that handle; do not destroy it.
        cudaStream_t upload_stream = geosun::splat::core::getCurrentCUDAStream();
        for (auto& [state_name, state] : loaded_states) {
            (void)state_name;
            auto upload = [&](geosun::splat::core::Tensor& tensor) {
                if (!tensor.is_valid() ||
                    tensor.device() == geosun::splat::core::Device::CUDA) {
                    return;
                }
                if (upload_stream != nullptr) {
                    tensor = tensor.to(geosun::splat::core::Device::CUDA, upload_stream);
                    return;
                }
                tensor = tensor.to(geosun::splat::core::Device::CUDA);
                upload_stream = tensor.stream();
            };
            upload(state.exp_avg);
            upload(state.joint_bounds);
        }
        if (upload_stream != nullptr) {
            LFS_CUDA_CHECK(cudaStreamSynchronize(upload_stream));
        }
        const auto gpu_upload_finished = std::chrono::steady_clock::now();

        clear_compact_geom_grads();
        clear_active_block_bp();
        mark_ss_active_block_dirty();
        config_ = std::move(loaded_config);
        states_ = std::move(loaded_states);
        has_lazy_pending_ = false;
        last_dc_max_rgb_ = 0.0f;

        // Gradient buffers are transient and allocated lazily by get_grad().
        const auto milliseconds = [](const auto begin, const auto end) {
            return std::chrono::duration<double, std::milli>(end - begin).count();
        };
        LOG_DEBUG(
            "Adam deserialize stages: states={} cpu_decode={:.3f} ms gpu_upload={:.3f} ms total={:.3f} ms",
            num_states,
            milliseconds(deserialize_started, cpu_decode_finished),
            milliseconds(cpu_decode_finished, gpu_upload_finished),
            milliseconds(deserialize_started, gpu_upload_finished));
        LOG_DEBUG("Deserialized AdamOptimizer: {} states", num_states);
    }

    void AdamOptimizer::adopt_checkpoint_state(AdamOptimizer& loaded) noexcept {
        static_assert(std::is_nothrow_move_assignable_v<AdamConfig>);
        static_assert(std::is_nothrow_move_assignable_v<decltype(states_)>);
        // Drop any pre-adopt binding without throwing/launching GPU work (TLS dirty flags stay true).
        compact_geom_grads_ = {};
        clear_active_block_bp();
        mark_ss_active_block_dirty();
        config_ = std::move(loaded.config_);
        states_ = std::move(loaded.states_);
        has_lazy_pending_ = loaded.has_lazy_pending_;
        last_dc_max_rgb_ = 0.0f;
        fused_sh0_iteration_ = -1;
        fused_sb_iteration_ = -1;
        last_step_stream_ = nullptr;
        gut_sh0_fusion_enabled_ = false;
        gut_sh0_dc_weight_ = 0.0f;
        gut_sh0_dc_max_rgb_ = 1.0f;
        gut_sh0_dc_loss_out_ = nullptr;
        gut_reg_ = {};
        if (auto it = states_.find(param_name(ParamType::Sh0)); it != states_.end()) {
            it->second.sh0_oob_block = {};
        }
    }

    void AdamOptimizer::reserve_capacity(const size_t capacity) {
        using namespace joint_adam;
        flush_lazy_steps();

        for (auto& [name, state] : states_) {
            if (name == "sb_params" &&
                (!splat_data_.sb_params().is_valid() || splat_data_.sb_params().numel() == 0)) {
                continue;
            }
            const size_t target_capacity = capacity;

            if (target_capacity > 0) {
                if (state.is_joint()) {
                    const int bpc = bytes_per_cell(state.joint_bits);
                    if (state.exp_avg.is_valid() && bpc > 0) {
                        reserve_tensor_rows(state.exp_avg, target_capacity);
                    }
                } else {
                    if (state.exp_avg.is_valid())
                        reserve_tensor_rows(state.exp_avg, target_capacity);
                }
                if (state.grad.is_valid() && name != "sb_params" && name != "sh0")
                    reserve_tensor_rows(state.grad, target_capacity);
                state.capacity = std::max(state.capacity, target_capacity);
            }

            if (state.is_joint() && state.joint_bounds.is_valid()) {
                const size_t bounds_cap = n_bounds_for_prims(capacity);
                if (bounds_cap > state.joint_bounds.capacity())
                    reserve_tensor_rows(state.joint_bounds, bounds_cap);
                if (state.lazy_step.is_valid() && bounds_cap > state.lazy_step.capacity())
                    reserve_tensor_rows(state.lazy_step, bounds_cap);
            } else if (state.is_sb_shrank() && state.lazy_step.is_valid()) {
                const size_t bounds_cap = n_bounds_for_prims(capacity);
                if (bounds_cap > state.lazy_step.capacity())
                    reserve_tensor_rows(state.lazy_step, bounds_cap);
            }
        }
    }

    void AdamOptimizer::reset_state(const ParamType type) {
        flush_lazy_steps();
        auto* state = get_state_mutable(type);
        if (!state || !state->exp_avg.is_valid()) {
            return;
        }

        // All-zero packed + bounds → free zero moments (joint only).
        state->exp_avg.zero_();
        if (state->joint_bounds.is_valid())
            state->joint_bounds.zero_();
        if (state->lazy_step.is_valid())
            state->lazy_step.zero_();
        state->step_count = 0;
        if (type == ParamType::Sh0) {
            mark_sh0_oob_dirty();
        }
    }

    void AdamOptimizer::mark_sh0_oob_dirty() {
        mark_ss_active_block_dirty();
        last_dc_max_rgb_ = 0.0f;
        const auto it = states_.find(param_name(ParamType::Sh0));
        if (it == states_.end()) {
            return;
        }
        auto& buf = it->second.sh0_oob_block;
        if (!buf.is_valid() || buf.numel() == 0) {
            return;
        }
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        buf.sync_to_stream(stream);
        LFS_CUDA_CHECK(cudaMemsetAsync(buf.ptr<uint8_t>(), 1, buf.numel(), stream));
        buf.set_stream(stream);
    }

    uint8_t* AdamOptimizer::prepare_sh0_oob_block(AdamParamState& state,
                                                  const size_t n_prims,
                                                  const float dc_weight,
                                                  const float dc_max_rgb,
                                                  const cudaStream_t stream) {
        if (dc_weight <= 0.0f) {
            last_dc_max_rgb_ = 0.0f;
            return nullptr;
        }
        const size_t nb = joint_adam::n_bounds_for_prims(n_prims);
        if (nb == 0) {
            return nullptr;
        }
        const size_t nb_cap = joint_adam::n_bounds_for_prims(std::max(n_prims, state.capacity));
        const float eff_max = std::max(dc_max_rgb, 1.0f);
        const bool need_full_dirty = (last_dc_max_rgb_ <= 0.0f) || (eff_max < last_dc_max_rgb_);
        auto& buf = state.sh0_oob_block;
        if (!buf.is_valid() || buf.ndim() != 1 ||
            buf.dtype() != geosun::splat::core::DataType::UInt8 ||
            buf.capacity() < nb) {
            buf = (nb_cap > nb && nb_cap > 0)
                      ? geosun::splat::core::Tensor::zeros_direct(
                            {nb}, nb_cap, get_param(ParamType::Sh0).device(),
                            geosun::splat::core::DataType::UInt8)
                      : geosun::splat::core::Tensor::zeros(
                            {nb}, get_param(ParamType::Sh0).device(),
                            geosun::splat::core::DataType::UInt8);
            buf.sync_to_stream(stream);
            LFS_CUDA_CHECK(cudaMemsetAsync(buf.ptr<uint8_t>(), 1, nb, stream));
            buf.set_stream(stream);
        } else {
            const size_t cur = buf.shape()[0];
            buf.sync_to_stream(stream);
            if (cur < nb) {
                buf.append_zeros(nb - cur);
                buf.sync_to_stream(stream);
                if (!need_full_dirty) {
                    LFS_CUDA_CHECK(cudaMemsetAsync(buf.ptr<uint8_t>() + cur, 1, nb - cur, stream));
                }
            } else if (cur > nb) {
                buf.truncate_rows(nb);
            }
            if (need_full_dirty) {
                LFS_CUDA_CHECK(cudaMemsetAsync(buf.ptr<uint8_t>(), 1, nb, stream));
            }
            buf.set_stream(stream);
        }
        last_dc_max_rgb_ = eff_max;
        return buf.ptr<uint8_t>();
    }

} // namespace geosun::splat::training
