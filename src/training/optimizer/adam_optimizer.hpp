/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/splat_data.hpp"
#include "training/joint_adam_codec.hpp"
#include <array>
#include <atomic>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>

/**
 * LibTorch-free Adam Optimizer for Gaussian Splatting
 *
 * Owns all training state: gradients and joint packed Adam moments.
 * SplatData stores only model parameters; gradients are managed here.
 *
 * Usage:
 *   AdamOptimizer optimizer(splat_data, config);
 *   optimizer.allocate_gradients(max_capacity);  // Pre-allocate for MCMC
 *   // ... backward pass writes to optimizer.get_grad(ParamType::*)
 *   optimizer.step(iter);
 *   optimizer.zero_grad(iter);
 *
 * Uses capacity-based growth (like std::vector) to minimize GPU allocations.
 * Set initial_capacity to max Gaussians to avoid reallocations during MCMC.
 */

namespace geosun::splat::training {

    struct AdamConfig {
        float lr = 1e-3f;
        double beta1 = 0.9; // Must be double to match legacy precision
        double beta2 = 0.999;
        double eps = 1e-15; // Tuned for 3DGS (PyTorch default is 1e-8)

        std::unordered_map<std::string, double> param_lrs; // Per-parameter LRs (double for precision)

        float growth_factor = 1.5f;  // Capacity growth factor
        size_t initial_capacity = 0; // Pre-allocation size (0 = auto)
    };

    struct AdamParamState {
        geosun::splat::core::Tensor grad; // Gradient (transient, fp32)
        // Joint codec: exp_avg holds packed (u,log_s) bytes;
        //   joint_bounds holds float4 per 32-splat warp block.
        geosun::splat::core::Tensor exp_avg;
        geosun::splat::core::Tensor joint_bounds; // [n_bounds, 4] fp32; joint codec only
        geosun::splat::core::Tensor lazy_step;    // [n_bounds] int32; last materialized step per 32-splat warp
        geosun::splat::core::Tensor sh0_oob_block; // [n_bounds] uint8; Sh0 dc_reg dirty/OOB warp flag
        int joint_bits = 0; // 0=legacy, 2=SB SHrank (uint16 log2-v), 8=SH, 16=non-SH
        int64_t step_count = 0;
        size_t capacity = 0; // Primitive rows, or float-layout cells for SH-rest (never packed bytes)
        size_t size = 0;     // Used size in the same units as capacity
        static constexpr int kJointBitsSbShrank = sb_shrank::kCodecBits;
        [[nodiscard]] bool is_sb_shrank() const noexcept { return joint_bits == kJointBitsSbShrank; }
        [[nodiscard]] bool is_joint() const noexcept { return joint_bits == 8 || joint_bits == 16; }
        [[nodiscard]] bool has_moments() const noexcept { return is_joint() || is_sb_shrank(); }
    };

    /// grow-only joint (u,log_s) bounds table. Reuses capacity via append_zeros
    /// when possible; only driver-allocates when nb exceeds current capacity.
    /// When @p zero_all is true (compact path), existing storage is zeroed in place.
    void ensure_joint_bounds_capacity(geosun::splat::core::Tensor& joint_bounds,
                                      size_t n_prims,
                                      size_t capacity_prims,
                                      geosun::splat::core::Device device,
                                      bool zero_all = false);

    /// Grow, shrink, or initialize per-256-splat-block lazy step tracking tensor.
    void ensure_lazy_step_capacity(geosun::splat::core::Tensor& lazy_step,
                                   size_t n_prims,
                                   size_t capacity_prims,
                                   geosun::splat::core::Device device,
                                   int32_t init_step,
                                   bool reset_all);

    enum class ParamType {
        Means,
        Sh0,
        Scaling,
        Rotation,
        Opacity,
        SbParams
    };

    struct GutRegularizationConfig {
        const float* blend_peak = nullptr;
        float log_scale_weight = 0.0f;
        float erank_weight = 0.0f;
        float flatten_weight = 0.0f;
        float dc_weight = 0.0f;
        float dc_max_rgb = 1.0f;
        float opacity_reg_weight = 0.0f;
        bool trust_blend_peak_for_active = false;
        float* scale_loss_out = nullptr;
        float* erank_loss_out = nullptr;
        float* dc_loss_out = nullptr;
        float* opacity_loss_out = nullptr;
    };

    // Compact AoS geometry gradient binding reusing the rasterizer's persistent_aos_buf
    // (128B / 32-float stride per visible splat: f[0..2]=means, f[4..7]=rotation,
    // f[8..10]=scaling, f[11]=opacity) so steady-state steps allocate zero [N] FP32
    // geometry gradient buffers.
    struct CompactGeomGradBinding {
        static constexpr int kStrideFloats = 32;
        static constexpr int kMeansOffset = 0;
        static constexpr int kRotationOffset = 4;
        static constexpr int kScalingOffset = 8;
        static constexpr int kOpacityOffset = 11;

        float* aos_base = nullptr;
        const int32_t* gid_to_vis = nullptr;
        const int32_t* vis_gids = nullptr;
        uint32_t nnz = 0;
        uint32_t model_n = 0;
        cudaStream_t stream = nullptr;
        std::function<void(cudaStream_t)> clear_and_release;
    };

    class AdamOptimizer {
    public:
        explicit AdamOptimizer(geosun::splat::core::SplatData& splat_data, const AdamConfig& config);
        ~AdamOptimizer();

        // Extra headroom learned from memory pressure over this optimizer's lifetime.
        void raise_vram_growth_reserve(size_t bytes);
        [[nodiscard]] size_t vram_growth_reserve() const { return vram_growth_reserve_.load(std::memory_order_relaxed); }

        // Run a single optimization step.
        void step(int iteration);
        void flush_lazy_steps();
        [[nodiscard]] bool has_lazy_pending() const noexcept { return has_lazy_pending_; }
        void set_gut_sh0_fusion(const bool enabled, const float dc_weight = 0.0f,
                                const float dc_max_rgb = 1.0f,
                                float* dc_loss_out = nullptr) noexcept {
            gut_sh0_fusion_enabled_ = enabled;
            gut_sh0_dc_weight_ = dc_weight;
            gut_sh0_dc_max_rgb_ = dc_max_rgb;
            gut_sh0_dc_loss_out_ = enabled ? dc_loss_out : nullptr;
        }
        [[nodiscard]] bool fused_sh0_ran_for(const int iteration) const noexcept {
            return fused_sh0_iteration_ == iteration;
        }
        [[nodiscard]] cudaStream_t last_step_stream() const noexcept { return last_step_stream_; }
        [[nodiscard]] bool can_fuse_gut_sh0(int iteration) const;
        bool step_gut_fused_sh0(int iteration, const float* v_colors, int color_stride,
                                const float* blend_peak, cudaStream_t stream,
                                const int32_t* gid_to_vis = nullptr,
                                bool clamp_sh0_nonneg = false);
        [[nodiscard]] bool can_fuse_gut_sb(int iteration) const;
        bool step_gut_fused_sb(int iteration, const float* v_colors, const float* dirs,
                               float* v_means, int color_stride,
                               const float* blend_peak, cudaStream_t stream,
                               const int32_t* gid_to_vis = nullptr,
                               bool trust_blend_peak = false,
                               int v_means_stride = 3);
        void bind_compact_geom_grads(CompactGeomGradBinding binding);
        void clear_compact_geom_grads(cudaStream_t stream = nullptr);
        void note_compact_geom_grad_stream(cudaStream_t stream) noexcept {
            if (stream != nullptr && compact_geom_grads_.aos_base != nullptr) {
                compact_geom_grads_.stream = stream;
            }
        }
        [[nodiscard]] bool has_compact_geom_grads(size_t model_n) const noexcept {
            return compact_geom_grads_.aos_base != nullptr &&
                   compact_geom_grads_.gid_to_vis != nullptr &&
                   compact_geom_grads_.nnz > 0u &&
                   static_cast<size_t>(compact_geom_grads_.model_n) == model_n;
        }
        [[nodiscard]] const CompactGeomGradBinding& compact_geom_grads() const noexcept {
            return compact_geom_grads_;
        }
        void set_gut_regularization(const GutRegularizationConfig& cfg) { gut_reg_ = cfg; }
        void set_min_scale_axis_log_ratio(const float log_ratio) noexcept {
            min_scale_axis_log_ratio_ = (log_ratio < 0.0f) ? log_ratio : 0.0f;
        }
        uint8_t* prepare_active_block_bp(size_t n_prims, const float* blend_peak_ptr, cudaStream_t stream);
        void clear_active_block_bp() noexcept {
            active_block_bp_valid_ = false;
            active_block_bp_for_blend_peak_ = nullptr;
            active_block_bp_n_ = 0;
        }
        uint8_t* prepare_ss_active_block(size_t n_prims, const float* shares_ptr, float limit, cudaStream_t stream);
        void mark_ss_active_block_dirty() noexcept {
            ss_active_block_for_ptr_ = nullptr;
            ss_active_block_n_ = 0;
            ss_active_block_limit_ = 0.0f;
        }
        void set_sb_constraints(int start_iter, float min_beta, float color_reg = 0.0f,
                                float chroma_reg = 0.0f) noexcept {
            sb_start_iter_ = start_iter;
            sb_min_beta_ = min_beta;
            sb_color_reg_ = color_reg;
            sb_chroma_reg_ = chroma_reg;
        }
        [[nodiscard]] int sb_start_iter() const noexcept { return sb_start_iter_; }
        [[nodiscard]] float sb_min_beta() const noexcept { return sb_min_beta_; }
        [[nodiscard]] float sb_color_reg() const noexcept { return sb_color_reg_; }
        [[nodiscard]] float sb_chroma_reg() const noexcept { return sb_chroma_reg_; }
        void set_crop_damping_mask(geosun::splat::core::Tensor mask);
        // Rows whose refine, sampling and keep scores are scaled by cropbox_lr_scale.
        void set_crop_score_mask(geosun::splat::core::Tensor mask);
        // Rows inside the crop box ROI and the share of new splats they receive.
        void set_crop_roi_rows(geosun::splat::core::Tensor rows, float growth_inside);
        void set_cropbox_lr_scale(float scale);
        void set_per_splat_mean_step(bool enabled, float median_extent);
        // Retain the allocation for both explicit and fused Adam; CPU inputs are uploaded.
        void set_mean_step_far_mask(geosun::splat::core::Tensor mask);
        // Ray-depth coordinate (lfs/training/ray_depth_step.cuh): CUDA float32 [N, kStateStride] rows that
        // follow the splats, and the coordinate's step bound; an empty tensor or a zero bound turns it off.
        void set_ray_depth(geosun::splat::core::Tensor state, float lr);
        // Camera centre (CUDA float[3]) and far plane of the view whose gradients the next unfused step applies.
        void set_ray_depth_view(const float* camera_position, float far_limit) noexcept;
        // The next step's loss compares rendered depth with an external depth target, which a move along the
        // coordinate changes: that step leaves the coordinate and its statistics alone.
        void skip_ray_depth_step() noexcept { ray_depth_skip_ = true; }
        [[nodiscard]] bool will_run_ray_depth_step() const noexcept {
            return ray_depth_camera_ != nullptr && !ray_depth_skip_;
        }
        [[nodiscard]] const geosun::splat::core::Tensor& ray_depth_state() const noexcept { return ray_depth_state_; }
        void set_screen_share_cap(float* max_share, int n, float limit, float penalty);
        void refresh_screen_share_buffer();
        // Collection is independent of the hinge: refinement can still consume
        // projected sizes while the strategy defers scale shrinkage.
        void set_collect_projected_screen_share(bool enabled) noexcept { collect_projected_screen_share_ = enabled; }
        [[nodiscard]] bool collect_projected_screen_share() const noexcept { return collect_projected_screen_share_; }
        [[nodiscard]] float screen_share_limit() const noexcept { return screen_share_limit_; }
        [[nodiscard]] bool per_splat_mean_step() const noexcept { return per_splat_mean_step_; }
        [[nodiscard]] const bool* mean_step_far_mask() const noexcept {
            return mean_step_far_mask_;
        }
        [[nodiscard]] int mean_step_far_mask_n() const noexcept { return mean_step_far_mask_n_; }
        [[nodiscard]] const geosun::splat::core::Tensor& crop_damping_mask() const noexcept {
            return crop_damping_mask_;
        }
        [[nodiscard]] const geosun::splat::core::Tensor& crop_score_mask() const noexcept {
            return crop_score_mask_;
        }
        [[nodiscard]] const geosun::splat::core::Tensor& crop_roi_rows() const noexcept {
            return crop_roi_rows_;
        }
        [[nodiscard]] float cropbox_growth_inside() const noexcept { return cropbox_growth_inside_; }
        [[nodiscard]] float cropbox_lr_scale() const noexcept { return cropbox_lr_scale_; }

        // Gradient management
        void allocate_gradients();
        void allocate_gradients(size_t capacity);
        void zero_grad(int iteration);
        void release_grad(ParamType type);
        geosun::splat::core::Tensor& get_grad(ParamType type);

        // Learning rate
        void set_lr(float lr) { config_.lr = lr; }
        float get_lr() const { return config_.lr; }
        void set_param_lr(ParamType type, double lr) { config_.param_lrs[param_name(type)] = lr; }
        bool has_param_lr(ParamType type) const { return config_.param_lrs.contains(param_name(type)); }

        double get_param_lr(ParamType type) const {
            const auto name = param_name(type);
            const auto it = config_.param_lrs.find(name);
            return (it != config_.param_lrs.end()) ? it->second : static_cast<double>(config_.lr);
        }

        static constexpr std::array<ParamType, 6> all_param_types() {
            return {ParamType::Means, ParamType::Sh0,
                    ParamType::Scaling, ParamType::Rotation, ParamType::Opacity,
                    ParamType::SbParams};
        }

        // MCMC operations (atomically update params + optimizer state)
        void add_new_params(ParamType type, const geosun::splat::core::Tensor& new_values, bool validate = false);
        void add_new_params_gather(ParamType type, const geosun::splat::core::Tensor& indices);

        // Preflight external storage capacity for a densify grow of
        /// `n_new` rows BEFORE any free_mask / param mutation. Returns false when
        /// capacity-ensure fails so callers can abort with zero torn state.
        [[nodiscard]] bool preflight_grow_capacity(size_t n_new);
        void relocate_params_at_indices_gpu(ParamType type, const int64_t* indices_device, size_t n_indices);

        // Low-level state manipulation
        void reset_state_at_indices(ParamType type, const std::vector<int64_t>& indices);
        // Keeps CUDA-resident indices on device; accepts int32 or int64 tensors.
        void reset_state_at_indices(ParamType type, const geosun::splat::core::Tensor& indices);
        void extend_state_for_new_params(ParamType type, size_t n_new);
        void extend_state_by_gather(ParamType type, const geosun::splat::core::Tensor& indices);

        // State access
        const AdamParamState* get_state(ParamType type) const;
        AdamParamState* get_state_mutable(ParamType type);
        int64_t get_step_count(ParamType type) const;
        const AdamConfig& get_config() const { return config_; }

        // Serialization
        void serialize(std::ostream& os) const;
        void deserialize(std::istream& is);
        void adopt_checkpoint_state(AdamOptimizer& loaded) noexcept;
        void reserve_capacity(size_t capacity);
        // A finished run keeps its moments for a later project save, but nothing reads them on the device until
        // then: the moments move and come back byte for byte, and the transient gradients are dropped. Returns the
        // bytes moved. A failure part way leaves each moment whole on one device or the other.
        size_t move_moments_to(geosun::splat::core::Device device);
        [[nodiscard]] bool moments_on_host() const noexcept;
        // Makes the next moves to `to` fail after this many moments, as an allocation that fails there would.
        static void fail_moment_moves_for_testing(geosun::splat::core::Device to, std::optional<size_t> after_moments);

        // Control notifications for external mutations
        void reset_state(ParamType type);
        void mark_sh0_oob_dirty();

        /// Telemetry: times the capacity=0 / no-headroom slow grow path has fired
        /// (process-wide). Loud LOG_WARN is emitted at each site; tests assert this counter.
        [[nodiscard]] static uint64_t slow_path_grow_count() noexcept;
        static void reset_slow_path_grow_count() noexcept;

    private:
        static void note_slow_path_grow(const char* site, const std::string& name);
        std::atomic<size_t> vram_growth_reserve_{0};
        AdamConfig config_;
        geosun::splat::core::SplatData& splat_data_;
        std::unordered_map<std::string, AdamParamState> states_;
        geosun::splat::core::Tensor crop_damping_mask_;
        geosun::splat::core::Tensor crop_score_mask_;
        geosun::splat::core::Tensor crop_roi_rows_;
        float cropbox_growth_inside_ = 1.0f;
        float cropbox_lr_scale_ = 1.0f;
        bool per_splat_mean_step_ = false;
        float mean_step_median_extent_ = 0.0f;
        geosun::splat::core::Tensor mean_step_far_mask_storage_;
        const bool* mean_step_far_mask_ = nullptr;
        int mean_step_far_mask_n_ = 0;
        geosun::splat::core::Tensor ray_depth_state_;
        float ray_depth_lr_ = 0.0f;
        const float* ray_depth_camera_ = nullptr;
        float ray_depth_far_limit_ = 0.0f;
        bool ray_depth_skip_ = false;
        // [N] between the halves of an unfused step: the proposed dt.
        geosun::splat::core::Tensor ray_depth_scratch_;
        float* screen_share_max_ = nullptr;
        int screen_share_n_ = 0;
        float screen_share_limit_ = 0.0f;
        float screen_share_penalty_ = 0.0f;
        bool collect_projected_screen_share_ = false;
        int64_t fused_sh0_iteration_ = -1;
        int64_t fused_sb_iteration_ = -1;
        bool gut_sh0_fusion_enabled_ = false;
        float gut_sh0_dc_weight_ = 0.0f;
        float gut_sh0_dc_max_rgb_ = 1.0f;
        float* gut_sh0_dc_loss_out_ = nullptr;
        cudaStream_t last_step_stream_ = nullptr;
        float last_dc_max_rgb_ = 0.0f; // 0 = Sh0 OOB bitset untracked/dirty
        uint8_t zeroed_in_step_mask_ = 0;
        bool has_lazy_pending_ = false;
        GutRegularizationConfig gut_reg_{};
        float min_scale_axis_log_ratio_ = 0.0f;
        geosun::splat::core::Tensor active_block_bp_buf_;
        const float* active_block_bp_for_blend_peak_ = nullptr;
        size_t active_block_bp_n_ = 0;
        bool active_block_bp_valid_ = false;
        const uint8_t* active_block_bp_for(const float* blend_peak, size_t n_prims, cudaStream_t stream);
        geosun::splat::core::Tensor ss_active_block_buf_;
        const float* ss_active_block_for_ptr_ = nullptr;
        size_t ss_active_block_n_ = 0;
        float ss_active_block_limit_ = 0.0f;
        int sb_start_iter_ = 0;
        float sb_min_beta_ = 0.0f;
        float sb_color_reg_ = 0.0f;
        float sb_chroma_reg_ = 0.0f;
        CompactGeomGradBinding compact_geom_grads_{};

        geosun::splat::core::Tensor& get_param(ParamType type);
        std::string param_name(ParamType type) const;
        void init_state(ParamType type, bool allocate_grad = false);
        void ensure_grad(ParamType type);
        uint8_t* prepare_sh0_oob_block(AdamParamState& state, size_t n_prims, float dc_weight,
                                       float dc_max_rgb, cudaStream_t stream);
        void step_param(ParamType type, int iteration);
        void validate_mean_step_far_mask();
        [[nodiscard]] bool ray_depth_bound();
        size_t compute_new_capacity(size_t current_capacity, size_t required_size) const;

        // Quantized-moment helpers. Moments are uint8 (m signed @ zero-point 128, v as
        // quantised sqrt(v)) with per-primitive fp32 scales. shN moments are swizzled, so the
        // byte buffer length is the swizzled float count while the scale count is per-primitive.
        // A zero scale dequantises to a zero moment regardless of the stored byte, so fresh /
        // reset rows only need their scale zeroed.
        void alloc_quantized_state(ParamType type, AdamParamState& state, const geosun::splat::core::Tensor& param,
                                   size_t moment_capacity, size_t prim_capacity);
        size_t scale_row_count(ParamType type) const;
        const bool* crop_damping_mask_ptr() const;
        int crop_damping_mask_size() const;

        // Translate a primitive-row delta into the actual tensor growth along dim 0.
        // shN (1D swizzled): delta = swizzled_float_count(N + n_new) - swizzled_float_count(N).
        // Others: delta = n_new.
        size_t compute_state_growth(ParamType type, size_t n_new) const;
    };

} // namespace geosun::splat::training
