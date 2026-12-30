/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "core/tensor.hpp"
#include "training/kernels/bilateral_grid.cuh"
#include <array>
#include <cmath>
#include <cstdint>
#include <istream>
#include <memory>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <vector>

namespace geosun::splat::training {

    enum class BilateralGridParameterization {
        ExposureChroma = 1,
    };

    [[nodiscard]] constexpr int bilateral_grid_channel_count(
        const BilateralGridParameterization) noexcept {
        return 9;
    }

    [[nodiscard]] constexpr const char* bilateral_grid_parameterization_name(
        const BilateralGridParameterization) noexcept {
        return "ExposureChroma";
    }

    struct BilateralGridConfig {
        double lr = 2e-3;
        double beta1 = 0.9;
        double beta2 = 0.999;
        double eps = 1e-15;
        int warmup_steps = 1000;
        double warmup_start_factor = 0.01;
        double final_lr_factor = 0.01;
        bool per_image_adam = false;
        bool charbonnier_tv = false;
        bool linear_light = false;
        bool zero_dc_per_image = false;
        float zero_prior_weight = 0.0f;
    };

    /// Bilateral grid for per-image appearance modeling with fused Adam optimizer
    class BilateralGrid {
    public:
        using Config = BilateralGridConfig;

        BilateralGrid(int num_images, int grid_W, int grid_H, int grid_L,
                      int total_iterations, Config config = {},
                      BilateralGridParameterization parameterization =
                          BilateralGridParameterization::ExposureChroma);

        /// Constructs a read-only frozen BilateralGrid with zero optimizer moments, zero
        /// gradient/TV buffers, and optional frozen per-frame modulation gates.
        [[nodiscard]] static std::unique_ptr<BilateralGrid> create_frozen(
            geosun::splat::core::Tensor grids_cpu_f32,
            BilateralGridParameterization parameterization =
                BilateralGridParameterization::ExposureChroma,
            const geosun::splat::core::Tensor& frame_gates_cpu = {},
            bool linear_light = false);

        [[nodiscard]] bool is_frozen() const noexcept { return frozen_; }

        /// Forward pass: apply color correction
        geosun::splat::core::Tensor apply(const geosun::splat::core::Tensor& rgb, int image_idx,
                                const geosun::splat::core::Tensor& guidance = {});
        /// Forward pass: apply color correction into a caller-owned reusable output buffer.
        void apply_to(const geosun::splat::core::Tensor& rgb, geosun::splat::core::Tensor& output, int image_idx,
                      const geosun::splat::core::Tensor& guidance = {},
                      int modulation_frame_idx = -1,
                      const float* ppisp_ev_ptr = nullptr,
                      geosun::splat::core::Tensor* obs_weight_out = nullptr,
                      const geosun::splat::core::Tensor* prev_ev_in = nullptr,
                      geosun::splat::core::Tensor* ev_out = nullptr,
                      const geosun::splat::core::Tensor& alpha_hw = {},
                      geosun::splat::core::Tensor* total_ev_out = nullptr);
        /// Forward pass that overwrites the contiguous rgb with its corrected colors.
        void apply_in_place(geosun::splat::core::Tensor& rgb, int image_idx,
                            const geosun::splat::core::Tensor& guidance = {});

        /// Backward pass: accumulate gradients (call optimizer_step after all backward calls)
        geosun::splat::core::Tensor backward(const geosun::splat::core::Tensor& rgb,
                                   const geosun::splat::core::Tensor& grad_output,
                                   int image_idx,
                                   const geosun::splat::core::Tensor& guidance = {},
                                   int modulation_frame_idx = -1);
        /// Backward pass that overwrites the contiguous grad with the gradient with respect to rgb.
        void backward_in_place(const geosun::splat::core::Tensor& rgb, geosun::splat::core::Tensor& grad, int image_idx,
                               const geosun::splat::core::Tensor& guidance = {},
                               int modulation_frame_idx = -1,
                               const geosun::splat::core::Tensor& alpha_hw = {},
                               geosun::splat::core::Tensor* grad_alpha_unpremul_hw = nullptr,
                               const geosun::splat::core::Tensor& obs_weight_hw = {});
        /// Backward pass computing only dL/drgb without accumulating into slice_grad_.
        void backward_rgb_only_in_place(const geosun::splat::core::Tensor& rgb, geosun::splat::core::Tensor& grad, int image_idx,
                                        const geosun::splat::core::Tensor& guidance = {},
                                        int modulation_frame_idx = -1,
                                        const geosun::splat::core::Tensor& alpha_hw = {},
                                        geosun::splat::core::Tensor* grad_alpha_unpremul_hw = nullptr,
                                        const geosun::splat::core::Tensor& obs_weight_hw = {});
        /// Fused dual backward: accumulates slice_grad_ from main_grad, transforms main_grad in-place,
        /// and transforms aux_grad in-place (or adds transformed aux_grad into main_grad when add_aux_to_main is true)
        /// without accumulating aux_grad into slice_grad_.
        void backward_dual_in_place(const geosun::splat::core::Tensor& rgb,
                                    geosun::splat::core::Tensor& main_grad,
                                    geosun::splat::core::Tensor& aux_grad,
                                    int image_idx,
                                    const geosun::splat::core::Tensor& guidance = {},
                                    bool add_aux_to_main = false,
                                    int modulation_frame_idx = -1,
                                    const geosun::splat::core::Tensor& alpha_hw = {},
                                    geosun::splat::core::Tensor* grad_alpha_unpremul_hw = nullptr,
                                    const geosun::splat::core::Tensor& obs_weight_hw = {});

        /// Check whether two distinct grids can execute in a single fused series pass
        /// (same L/H/W grid dims, CHW float32 CUDA image, non-null guidance maps).
        static bool can_fuse_pair(const BilateralGrid& first,
                                  const BilateralGrid& second,
                                  const geosun::splat::core::Tensor& rgb,
                                  const geosun::splat::core::Tensor& first_guidance,
                                  const geosun::splat::core::Tensor& second_guidance);

        /// Fused series-pair forward: output = second(first(rgb, first_guidance), second_guidance)
        /// (+ optional bg_separate fg extraction/recomposite and additive veiling glare slice from [N_cam, 3, H_g, W_g])
        /// without materializing intermediate images in DRAM.
        static void apply_pair_to(BilateralGrid& first, int first_image_idx,
                                  const geosun::splat::core::Tensor& first_guidance,
                                  BilateralGrid& second, int second_image_idx,
                                  const geosun::splat::core::Tensor& second_guidance,
                                  const geosun::splat::core::Tensor& rgb,
                                  geosun::splat::core::Tensor& output,
                                  const geosun::splat::core::Tensor& glare_grid = {},
                                  int glare_cam_slot = -1,
                                  int first_modulation_frame_idx = -1,
                                  const float* ppisp_ev_ptr = nullptr,
                                  geosun::splat::core::Tensor* obs_weight_out = nullptr,
                                  const geosun::splat::core::Tensor& bg_rgb = {},
                                  const geosun::splat::core::Tensor& alpha_hw = {},
                                  geosun::splat::core::Tensor* fg_out = nullptr,
                                  geosun::splat::core::Tensor* total_ev_out = nullptr);

        /// Fused series-pair backward: recomputes intermediate in registers, accumulates both
        /// slice_grad_ buffers, and overwrites main_grad with the chained dL/drgb (merging
        /// transformed aux_grad into main_grad when aux_grad is valid, without accumulating
        /// aux_grad into either slice_grad_). Optionally fuses bg_separate alpha gradient correction
        /// and obs_weight scaling of main_grad in registers.
        static void backward_pair_in_place(BilateralGrid& first, int first_image_idx,
                                           const geosun::splat::core::Tensor& first_guidance,
                                           BilateralGrid& second, int second_image_idx,
                                           const geosun::splat::core::Tensor& second_guidance,
                                           const geosun::splat::core::Tensor& rgb,
                                           geosun::splat::core::Tensor& main_grad,
                                           const geosun::splat::core::Tensor& aux_grad = {},
                                           int first_modulation_frame_idx = -1,
                                           const geosun::splat::core::Tensor& bg_rgb = {},
                                           const geosun::splat::core::Tensor& obs_weight_hw = {},
                                           geosun::splat::core::Tensor* grad_alpha_hw = nullptr,
                                           bool scale_grad_fg_by_obs = false,
                                           const geosun::splat::core::Tensor& alpha_hw = {});

        /// Lightweight fused series-pair RGB-only backward (no grid or gate gradient accumulation).
        static void backward_pair_rgb_only_in_place(BilateralGrid& first, int first_image_idx,
                                                    const geosun::splat::core::Tensor& first_guidance,
                                                    BilateralGrid& second, int second_image_idx,
                                                    const geosun::splat::core::Tensor& second_guidance,
                                                    const geosun::splat::core::Tensor& rgb,
                                                    geosun::splat::core::Tensor& main_grad,
                                                    const geosun::splat::core::Tensor& aux_grad = {},
                                                    int first_modulation_frame_idx = -1,
                                                    const geosun::splat::core::Tensor& bg_rgb = {},
                                                    const geosun::splat::core::Tensor& obs_weight_hw = {},
                                                    geosun::splat::core::Tensor* grad_alpha_hw = nullptr,
                                                    bool scale_grad_fg_by_obs = false,
                                                    const geosun::splat::core::Tensor& alpha_hw = {});

        /// Enable per-frame scalar modulation gate m_i in [0, 1] (used by shared CameraLightGrid).
        void enable_frame_modulation(int num_frames);
        void reset_frame_modulation();
        void step_frame_gate(int frame_idx, float min_lr_floor = 0.0f);
        [[nodiscard]] bool has_frame_modulation() const noexcept { return num_mod_frames_ > 0; }
        [[nodiscard]] int num_modulation_frames() const noexcept { return num_mod_frames_; }
        [[nodiscard]] geosun::splat::core::Tensor frame_gates_cpu() const;
        [[nodiscard]] const geosun::splat::core::Tensor& gate_grad() const noexcept { return gate_grad_dev_; }
        [[nodiscard]] const std::vector<int64_t>& gate_steps() const noexcept { return gate_steps_; }

        /// Visit-1 cold-start closed-form radiometric exposure initialization for ch0 of one slice.
        void initialize_image_exposure_from_luminance(
            int image_idx,
            const geosun::splat::core::Tensor& input_rgb_chw,
            const geosun::splat::core::Tensor& target_rgb_chw,
            const geosun::splat::core::Tensor& guidance_hw,
            const geosun::splat::core::Tensor& alpha_hw = {},
            const geosun::splat::core::Tensor& mask_hw = {},
            bool mask_segment_and_ignore = false,
            bool mask_ignore = false,
            const float* ppisp_ev_ptr = nullptr,
            const geosun::splat::core::Tensor& bg_rgb_chw = {});

        [[nodiscard]] int64_t image_step_count(const int image_idx) const {
            if (image_idx < 0 || static_cast<size_t>(image_idx) >= image_steps_.size())
                return 0;
            return image_steps_[static_cast<size_t>(image_idx)];
        }

        /// Compute TV loss for regularization (returns GPU tensor for async accumulation)
        geosun::splat::core::Tensor tv_loss_gpu();
        geosun::splat::core::Tensor tv_loss_gpu(int image_idx);

        /// Accumulate TV loss gradients into the specified image slice (+=).
        void tv_backward(float tv_weight, int image_idx);

        /// Adam + projection + scheduler for the image trained this iteration.
        void step_image(int image_idx, float tv_weight);

        /// Apply Adam with all accumulated gradients for the specified image slice
        void optimizer_step(int image_idx, bool zero_grad_after = false);

        /// Clear gradients for next iteration
        void zero_grad();

        /// Update learning rate schedule
        void scheduler_step();

        /// Subtract the mean of each channel so the mean equals the identity.
        /// per_image==false: dataset mean over (N, L, H, W) via shared_offset.
        /// per_image==true: mean over (L, H, W) written in place.
        void project_mean(bool per_image);
        void project_image(int image_idx);
        /// Center one image slice's per-channel spatial mean to identity (0) in-place
        /// without updating channel_sum_ or shared_offset_ (for zero-DC fine grids).
        void project_image_zero_dc(int image_idx);
        void anchor_mid_depth_gauge(int image_idx);

        [[nodiscard]] float max_abs_channel_mean_deviation() const;
        void log_eval_diagnostics(const char* label = "BilateralGrid") const;

        // Accessors
        int grid_width() const { return grid_width_; }
        int grid_height() const { return grid_height_; }
        int grid_guidance() const { return grid_guidance_; }
        int num_images() const { return num_images_; }
        int channels() const { return channels_; }
        BilateralGridParameterization parameterization() const { return parameterization_; }
        double get_lr() const { return current_lr_; }
        double initial_lr() const noexcept { return initial_lr_; }
        /// Single-step LR floor clamp; overridden by subsequent scheduler_step() calls
        /// unless re-applied before each optimizer step.
        void clamp_lr_floor(double min_lr) noexcept {
            if (!frozen_ && std::isfinite(min_lr) && min_lr > current_lr_) {
                current_lr_ = min_lr;
            }
        }
        int64_t get_step() const { return step_; }
        const Config& get_config() const { return config_; }
        /// Host-resident grids [N, C, L, H, W]. The mutable overload drops the device
        /// copies so edits through the returned tensor are seen by the next apply.
        geosun::splat::core::Tensor& grids();
        const geosun::splat::core::Tensor& grids() const;
        geosun::splat::core::Tensor& grad_slice() {
            if (frozen_) {
                throw std::logic_error("BilateralGrid::grad_slice: frozen grid has no mutable gradient buffer");
            }
            slice_grad_zeroed_ = false;
            return slice_grad_;
        }
        const geosun::splat::core::Tensor& grad_slice() const { return slice_grad_; }
        const geosun::splat::core::Tensor& shared_offset() const { return shared_offset_; }
        const geosun::splat::core::Tensor& channel_sum() const { return channel_sum_; }

        // Serialization
        void serialize(std::ostream& os) const;
        void deserialize(std::istream& is);
        void adopt_checkpoint_state(BilateralGrid& loaded);

    private:
        struct FrozenTag {};
        explicit BilateralGrid(FrozenTag) noexcept {}

        void apply_into(const geosun::splat::core::Tensor& rgb, geosun::splat::core::Tensor& output, int image_idx,
                        const geosun::splat::core::Tensor& guidance,
                        int modulation_frame_idx = -1,
                        const float* ppisp_ev_ptr = nullptr,
                        geosun::splat::core::Tensor* obs_weight_out = nullptr,
                        const geosun::splat::core::Tensor* prev_ev_in = nullptr,
                        geosun::splat::core::Tensor* ev_out = nullptr,
                        const geosun::splat::core::Tensor& alpha_hw = {},
                        geosun::splat::core::Tensor* total_ev_out = nullptr);
        void backward_into(const geosun::splat::core::Tensor& rgb,
                           const geosun::splat::core::Tensor& grad_output,
                           geosun::splat::core::Tensor& grad_rgb,
                           int image_idx,
                           const geosun::splat::core::Tensor& guidance,
                           bool accumulate_grid_grad = true,
                           int modulation_frame_idx = -1,
                           const geosun::splat::core::Tensor& alpha_hw = {},
                           geosun::splat::core::Tensor* grad_alpha_unpremul_hw = nullptr,
                           const geosun::splat::core::Tensor& obs_weight_hw = {});
        [[nodiscard]] const float* modulation_gate_ptr(int frame_idx, cudaStream_t stream) const;
        [[nodiscard]] float* prepare_modulation_gate_grad(int frame_idx, cudaStream_t stream);
        void compute_bias_corrections(float& bc1_rcp, float& bc2_sqrt_rcp) const {
            const double bc1 = 1.0 - std::pow(config_.beta1, step_ + 1);
            const double bc2 = 1.0 - std::pow(config_.beta2, step_ + 1);
            bc1_rcp = static_cast<float>(1.0 / bc1);
            bc2_sqrt_rcp = static_cast<float>(1.0 / std::sqrt(bc2));
        }

        void rebuild_identity_mean();
        void rebuild_projection_state();
        void set_projection_state(const geosun::splat::core::Tensor& mean);
        [[nodiscard]] size_t slice_elements() const;
        [[nodiscard]] size_t slice_packed_bytes() const;
        [[nodiscard]] size_t slice_bounds_blocks() const;
        void allocate_resident_slots(bool zero_init_all = false);
        static void backward_pair_impl(
            BilateralGrid& first, int first_image_idx,
            const geosun::splat::core::Tensor& first_guidance,
            BilateralGrid& second, int second_image_idx,
            const geosun::splat::core::Tensor& second_guidance,
            const geosun::splat::core::Tensor& rgb,
            geosun::splat::core::Tensor& main_grad,
            const geosun::splat::core::Tensor& aux_grad,
            int first_modulation_frame_idx,
            const geosun::splat::core::Tensor& bg_rgb,
            const geosun::splat::core::Tensor& obs_weight_hw,
            geosun::splat::core::Tensor* grad_alpha_hw,
            bool scale_grad_fg_by_obs,
            bool accumulate_grid_grad,
            const geosun::splat::core::Tensor& alpha_hw = {});
        // Device slot holding image_idx, uploading its grid and quantized Adam moments on a miss.
        [[nodiscard]] int resident_slot(int image_idx);
        [[nodiscard]] float* device_slice(geosun::splat::core::Tensor& resident, int slot) const;
        [[nodiscard]] uint8_t* device_packed_slice(int slot);
        [[nodiscard]] float* device_bounds_slice(int slot);
        void write_back(int slot) const;
        // Makes the host tensors current (waits for pending write-backs).
        void flush_resident() const;
        // Forgets device copies after the host tensors were changed directly.
        void drop_resident();
        geosun::splat::core::Tensor channel_mean_of_image(int image_idx);
        void project_image_with_old_mean(int image_idx, const geosun::splat::core::Tensor& mean_old);
        void accumulate_cell_support(const float* rgb_chw, const float* guidance_hw,
                                     const float* alpha_hw, int h, int w, cudaStream_t stream,
                                     const float* grad_output_chw = nullptr,
                                     const float* mask_f32_hw = nullptr,
                                     const unsigned char* mask_u8_hw = nullptr,
                                     bool mask_segment_and_ignore = false,
                                     bool mask_ignore = false,
                                     const float* prev_grid = nullptr,
                                     const float* prev_shared_offset = nullptr,
                                     const float* prev_guidance_hw = nullptr,
                                     const float* prev_gate_ptr = nullptr,
                                     bool prev_linear_light = false);

        // Per-image grids [N, C, L, H, W] (float32) and 8-bit joint-quantized Adam moments
        // (packed_moments_: [N, slice_elems * 2] uint8, moment_bounds_: [N, ceil(slice_elems/32), 4] float32)
        // live in host memory; a VRAM-budgeted LRU pool caches slices on the device so
        // image counts stay resident without per-step D2H/H2D thrashing.
        static constexpr size_t kMinResidentBytes = 128ull * 1024ull * 1024ull;
        static constexpr size_t kMaxResidentBytes = 1024ull * 1024ull * 1024ull;
        struct ResidentSlot {
            int image = -1;
            bool dirty = false;
            uint64_t last_use = 0;
        };
        geosun::splat::core::Tensor grids_;
        geosun::splat::core::Tensor packed_moments_;
        geosun::splat::core::Tensor moment_bounds_;
        geosun::splat::core::Tensor resident_grids_;          // [resident_slot_count_, C, L, H, W] float32
        geosun::splat::core::Tensor resident_packed_moments_; // [resident_slot_count_, slice_elems * 2] uint8
        geosun::splat::core::Tensor resident_moment_bounds_;  // [resident_slot_count_, bounds_blocks, 4] float32
        int resident_slot_count_ = 0;
        mutable std::vector<ResidentSlot> slots_;
        mutable std::vector<int> image_to_slot_;
        int next_free_slot_ = 0;
        uint64_t slot_clock_ = 0;
        // Stream of the latest slice copy; the legacy default stream is a null handle.
        mutable std::optional<cudaStream_t> copy_stream_;
        geosun::splat::core::Tensor slice_grad_; // [C, L, H, W]
        bool slice_grad_zeroed_ = true;
        geosun::splat::core::Tensor tv_temp_buffer_;
        geosun::splat::core::Tensor tv_loss_scalar_; // persistent [1], reused by tv_loss_gpu
        geosun::splat::core::Tensor identity_mean_;  // [C]
        geosun::splat::core::Tensor shared_offset_;  // [C]
        geosun::splat::core::Tensor channel_sum_;    // [C]
        geosun::splat::core::Tensor init_scratch_;   // Lazy [3, L, H, W] scratch for visit-1 exposure init
        geosun::splat::core::Tensor cell_support_;   // Lazy [L, H, W] active-pixel support for zero-DC gauge projection
        bool cell_support_valid_ = false;

        // Optional per-frame scalar modulation gate m_i in [0, 1] (for shared CameraLightGrid).
        int num_mod_frames_ = 0;
        geosun::splat::core::Tensor frame_gates_dev_;     // [num_mod_frames_] CUDA float32
        geosun::splat::core::Tensor gate_exp_avg_dev_;    // [num_mod_frames_] CUDA float32
        geosun::splat::core::Tensor gate_exp_avg_sq_dev_; // [num_mod_frames_] CUDA float32
        geosun::splat::core::Tensor gate_grad_dev_;       // [1] CUDA float32
        bool gate_grad_zeroed_ = true;
        std::vector<int64_t> gate_steps_;

        Config config_;
        int64_t step_ = 0;
        std::vector<int64_t> last_step_;
        std::vector<int64_t> image_steps_;
        double current_lr_;
        double initial_lr_;
        int total_iterations_;
        int num_images_;
        int grid_width_;
        int grid_height_;
        int grid_guidance_;
        int channels_ = 9;
        BilateralGridParameterization parameterization_ = BilateralGridParameterization::ExposureChroma;
        bool frozen_ = false;
    };

} // namespace geosun::splat::training
