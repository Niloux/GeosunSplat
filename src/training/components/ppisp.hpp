/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "core/tensor.hpp"
#include "training/kernels/ppisp.cuh"
#include <cassert>
#include <cmath>
#include <expected>
#include <istream>
#include <optional>
#include <ostream>
#include <unordered_map>
#include <utility>
#include <vector>

namespace geosun::splat::training {

    /// User-controllable overrides for PPISP rendering (matches paper Section 4 / Supplementary D)
    struct PPISPRenderOverrides {
        // Exposure (Section 4.1)
        float exposure_offset = 0.0f; // EV stops

        // Vignetting (Section 4.2)
        bool vignette_enabled = true;
        float vignette_strength = 1.0f;

        // Color Correction (Section 4.3) - 4 chromaticity control points
        // RGB primary offsets (Δc_R, Δc_G, Δc_B)
        float color_blue_x = 0.0f;
        float color_blue_y = 0.0f;
        float color_red_x = 0.0f;
        float color_red_y = 0.0f;
        float color_green_x = 0.0f;
        float color_green_y = 0.0f;
        // White/neutral point offset (Δc_W) - exposed as temperature/tint
        float wb_temperature = 0.0f;
        float wb_tint = 0.0f;

        // CRF (Section 4.4) - piecewise power curve
        float gamma_multiplier = 1.0f; // Overall gamma
        float gamma_red = 0.0f;        // Per-channel gamma offsets
        float gamma_green = 0.0f;
        float gamma_blue = 0.0f;
        float crf_toe = 0.0f;      // Shadow compression (τ adjustment)
        float crf_shoulder = 0.0f; // Highlight roll-off (η adjustment)
    };

    struct PPISPConfig {
        double lr = 2e-3;
        double beta1 = 0.9;
        double beta2 = 0.999;
        double eps = 1e-15;
        int warmup_steps = 500;
        double warmup_start_factor = 0.01;
        double final_lr_factor = 0.01;

        // Regularization weights (matching Python PPISP)
        float exposure_mean = 1.0f;       // Encourage exposure mean ~ 0 (resolve SH ambiguity)
        float color_mean = 1.0f;          // Encourage color correction mean ~ 0
        float color_l2 = 0.0f;            // Per-frame L2 penalty on ZCA color latents
        float exposure_prior_reg = 0.0f;  // Gentle Charbonnier residual anchor around valid residual_ev priors (0 on no-prior/active-light)
        float exposure_bleach_reg = 0.0f; // Anti-bleaching highlight headroom anchor for negative-EV frames (linear_light)
        bool direct_frame_lr = false;     // When true, per-frame Adam uses current_lr_ directly without the 0.02 cap
        bool linear_light = false;        // When true, exposure/vignetting/homography operate in linear light with C1 0.92 highlight soft knee
    };

    /// Full-width row band of a larger image: vignetting is evaluated in full-image
    /// coordinates so banded application matches a single full-image pass exactly.
    /// full_height == 0 means the input covers the whole image.
    struct PPISPRegion {
        int y_offset = 0;
        int full_height = 0;
    };

    /// Physically-Plausible Image Signal Processing for per-camera/per-frame appearance modeling
    class PPISP {
    public:
        using Config = PPISPConfig;

        explicit PPISP(int total_iterations, Config config = {});

        /// Register a frame with its camera assignment (call before finalize)
        void register_frame(int uid, int camera_id);

        /// Finalize registration and allocate tensors (must call after all register_frame calls)
        void finalize();

        /// Per-frame exposure in EV (same units as the optimiser).
        [[nodiscard]] geosun::splat::core::Tensor& exposure_params() { return exposure_params_; }
        [[nodiscard]] const geosun::splat::core::Tensor& exposure_params() const { return exposure_params_; }
        /// Direct GPU pointer to a single frame's exposure EV parameter (no host sync), or nullptr.
        [[nodiscard]] const float* frame_exposure_ptr(const int uid) const {
            if (!finalized_ || !is_known_frame(uid) || !exposure_params_.is_valid())
                return nullptr;
            return exposure_params_.ptr<float>() + translate_frame(uid);
        }
        [[nodiscard]] geosun::splat::core::Tensor& vignetting_params() { return vignetting_params_; }
        [[nodiscard]] const geosun::splat::core::Tensor& vignetting_params() const { return vignetting_params_; }
        [[nodiscard]] geosun::splat::core::Tensor& color_params() { return color_params_; }
        [[nodiscard]] const geosun::splat::core::Tensor& color_params() const { return color_params_; }
        [[nodiscard]] const geosun::splat::core::Tensor& crf_params() const { return crf_params_; }
        [[nodiscard]] const geosun::splat::core::Tensor& exposure_grad() const { return exposure_grad_; }
        [[nodiscard]] const geosun::splat::core::Tensor& vignetting_grad() const { return vignetting_grad_; }
        [[nodiscard]] const geosun::splat::core::Tensor& color_grad() const { return color_grad_; }

        /// Check if a frame UID is registered
        bool is_known_frame(int uid) const;

        /// Gives frames new uids (old -> new; others keep theirs). False, and nothing changes, if two frames would
        /// share a uid.
        [[nodiscard]] bool rename_frames(const std::unordered_map<int, int>& renamed);

        /// Check if a camera ID is registered
        bool is_known_camera(int camera_id) const;

        /// Get the camera ID for a registered frame
        int camera_for_frame(int uid) const;

        /// Get contiguous camera index (for controller pool integration)
        int camera_index(int camera_id) const;

        /// Forward pass: apply ISP pipeline (exposure, vignetting, color correction, CRF)
        /// @param camera_id Original COLMAP camera_id (translated internally)
        /// @param uid Original frame UID (translated internally)
        geosun::splat::core::Tensor apply(const geosun::splat::core::Tensor& rgb, int camera_id, int uid,
                                const PPISPRegion& region = {}, bool clamp_without_crf = true);
        /// Forward pass into a caller-owned reusable output buffer (zero steady-state allocation).
        void apply_to(const geosun::splat::core::Tensor& rgb, geosun::splat::core::Tensor& output,
                      int camera_id, int uid, const PPISPRegion& region = {}, bool clamp_without_crf = true);

        /// Takes a photo [C,H,W] (Float32 or UInt8) back to what the model renders for that frame. Inverts apply() except
        /// where it clipped; the falloff of vignetting is limited near the rim.
        geosun::splat::core::Tensor invert(const geosun::splat::core::Tensor& photo, int camera_id, int uid, cudaStream_t stream = nullptr) const;
        /// In-place inversion into a caller-owned [3,H,W] Float32 CUDA buffer. When a non-empty CUDA sky_mask
        /// ([H,W] or [1,H,W], UInt8 or Float32) is supplied, only sky-band pixels are inverted and written;
        /// non-sky pixels in `output` are intentionally left untouched (uninitialized or prior values).
        void invert_to(const geosun::splat::core::Tensor& photo, geosun::splat::core::Tensor& output,
                       int camera_id, int uid, cudaStream_t stream = nullptr,
                       const geosun::splat::core::Tensor& sky_mask = {}) const;

        geosun::splat::core::Tensor apply_interpolated_frames(const geosun::splat::core::Tensor& rgb, int camera_id,
                                                    int left_uid, int right_uid, float fraction);

        geosun::splat::core::Tensor apply_interpolated_frames(const geosun::splat::core::Tensor& rgb, int camera_id,
                                                    int left_uid, int right_uid, float fraction, float exposure_delta);
        [[nodiscard]] std::vector<std::pair<int, float>> frame_exposures_by_uid() const;

        /// Same as apply(), but exposure comes from the argument instead of
        /// exposure_params_[frame]. Camera-level vignetting/CRF come from camera_id;
        /// per-frame colour is identity (held-out frames have no colour latent).
        geosun::splat::core::Tensor apply_with_exposure(const geosun::splat::core::Tensor& rgb, int camera_id,
                                              float exposure_ev, const PPISPRegion& region = {});

        /// Identity colour, given EV, camera vig/CRF, then user overrides on top.
        geosun::splat::core::Tensor apply_with_exposure_and_overrides(const geosun::splat::core::Tensor& rgb, int camera_id,
                                                            float exposure_ev,
                                                            const PPISPRenderOverrides& overrides,
                                                            const PPISPRegion& region = {});

        /// Apply ISP with user-controlled overrides (for viewport preview)
        /// Full control over all PPISP parameters as described in paper Section 4 and Supplementary D
        /// @param camera_id Original COLMAP camera_id (translated internally)
        /// @param uid Original frame UID (translated internally)
        geosun::splat::core::Tensor apply_with_overrides(const geosun::splat::core::Tensor& rgb, int camera_id, int uid,
                                               const PPISPRenderOverrides& overrides,
                                               const PPISPRegion& region = {});

        /// Backward pass: accumulate gradients (call optimizer_step after all backward calls)
        /// @param camera_id Original COLMAP camera_id (translated internally)
        /// @param uid Original frame UID (translated internally)
        geosun::splat::core::Tensor backward(const geosun::splat::core::Tensor& rgb, const geosun::splat::core::Tensor& grad_output, int camera_id,
                                   int uid, bool clamp_without_crf = true,
                                   const geosun::splat::core::Tensor& fg_alpha = {},
                                   int full_num_pixels = 0);
        /// Backward pass that overwrites the contiguous grad with the gradient with respect to rgb.
        void backward_in_place(const geosun::splat::core::Tensor& rgb, geosun::splat::core::Tensor& grad, int camera_id, int uid,
                               bool clamp_without_crf = true, bool accum_vignetting = true,
                               const geosun::splat::core::Tensor& fg_alpha = {},
                               int full_num_pixels = 0);
        /// Backward pass w.r.t. rgb only, leaving exposure/color/vignetting/CRF parameter gradients untouched.
        void backward_rgb_only_in_place(const geosun::splat::core::Tensor& rgb, geosun::splat::core::Tensor& grad, int camera_id, int uid,
                                        bool clamp_without_crf = true);
        /// Fused dual backward: accumulates parameter gradients from main_grad, transforms main_grad in-place,
        /// and transforms aux_grad in-place without accumulating aux_grad into parameter gradients.
        void backward_dual_in_place(const geosun::splat::core::Tensor& rgb,
                                    geosun::splat::core::Tensor& main_grad,
                                    geosun::splat::core::Tensor& aux_grad,
                                    int camera_id, int uid,
                                    bool clamp_main = true,
                                    bool clamp_aux = false,
                                    bool accum_vignetting = true,
                                    bool mask_aux_lt_one = false,
                                    const geosun::splat::core::Tensor& fg_alpha = {},
                                    int full_num_pixels = 0);

        /// Sets per-frame exposure priors (from scene.dat v3 residual_ev) on registered frames.
        /// Frames with finite prior values are initialized to prior_ev (clamped to [-16, 16]),
        /// marked exposure-initialized (skipping Visit-1 luminance cold-start), and anchored in
        /// prior-anchored zero-mean gauge projection (`e_i -= mean_valid(e_j - prior_j)`).
        /// Frames with NaN or omitted UIDs remain uninitialized for Visit-1 cold-start and are
        /// excluded from the prior mean anchor.
        void set_exposure_priors(const std::unordered_map<int, float>& uid_to_prior_ev);

        [[nodiscard]] int valid_exposure_prior_count() const noexcept { return valid_exposure_prior_count_; }

        /// Visit-1 closed-form scalar exposure initialization for one frame from midtone luminance
        /// of the pre-PPISP composite render (already including background when bg_separate is active).
        void initialize_frame_exposure_from_luminance(
            int uid,
            const geosun::splat::core::Tensor& input_rgb_chw,
            const geosun::splat::core::Tensor& target_rgb_chw,
            const geosun::splat::core::Tensor& alpha_hw = {},
            const geosun::splat::core::Tensor& mask_hw = {},
            bool mask_segment_and_ignore = false,
            bool mask_ignore = false);

        [[nodiscard]] bool is_frame_exposure_initialized(const int uid) const {
            if (!finalized_)
                return true;
            const auto it = uid_to_frame_idx_.find(uid);
            if (it == uid_to_frame_idx_.end())
                return true;
            const int frame_idx = it->second;
            if (frame_idx < 0 || static_cast<size_t>(frame_idx) >= exposure_initialized_.size())
                return true;
            return exposure_initialized_[static_cast<size_t>(frame_idx)] != 0;
        }

        [[nodiscard]] int64_t frame_step_count(const int uid) const {
            if (!finalized_)
                return 0;
            const auto it = uid_to_frame_idx_.find(uid);
            if (it == uid_to_frame_idx_.end())
                return 0;
            const int frame_idx = it->second;
            if (frame_idx < 0 || static_cast<size_t>(frame_idx) >= frame_steps_.size())
                return 0;
            return frame_steps_[static_cast<size_t>(frame_idx)];
        }

        /// Compute regularization loss (returns GPU tensor for async accumulation)
        geosun::splat::core::Tensor reg_loss_gpu();

        /// Accumulate regularization gradients
        void reg_backward(int active_uid = -1);

        /// Apply Adam with all accumulated gradients.
        /// When zero_grad_after is true, clears every stepped gradient slot inline.
        void optimizer_step(int active_uid = -1, bool zero_grad_after = false);

        /// True when stepping active_uid with zero_grad_after=true (and accum_vignetting=false)
        /// leaves all gradient buffers zero without calling zero_grad().
        [[nodiscard]] bool can_skip_zero_grad_for_active(int active_uid) const noexcept {
            return active_uid >= 0 && is_known_frame(active_uid) &&
                   config_.exposure_mean <= 0.0f && config_.color_mean <= 0.0f;
        }

        /// Clear gradients for next iteration
        void zero_grad();

        /// Update learning rate schedule
        void scheduler_step();

        /// Subtract the global exposure gauge drift (prior-anchored mean_valid(e - prior) when
        /// valid exposure priors exist, otherwise global mean(e)) and per-channel colour mean.
        void project_mean();

        /// Mean per-frame exposure EV (CPU; for eval diagnostics).
        [[nodiscard]] float mean_exposure_ev() const;
        /// Mean drift (e - prior) over frames with valid exposure priors (0 when no priors).
        [[nodiscard]] float mean_exposure_drift_vs_prior() const;
        /// RMS of per-frame ZCA color latents (CPU).
        [[nodiscard]] float color_latent_rms() const;
        /// Max absolute mean of the 8 colour offsets after ZCA (CPU; for eval diagnostics).
        [[nodiscard]] float max_abs_color_offset_mean() const;
        void log_eval_diagnostics() const;

        // Accessors
        int num_cameras() const { return num_cameras_; }
        int num_frames() const { return num_frames_; }
        double get_lr() const { return current_lr_; }
        double initial_lr() const noexcept { return initial_lr_; }
        /// Single-step LR floor clamp; overridden by subsequent scheduler_step() calls
        /// unless re-applied before each optimizer step.
        void clamp_lr_floor(double min_lr) noexcept {
            if (std::isfinite(min_lr) && min_lr > current_lr_) {
                current_lr_ = min_lr;
            }
        }
        int64_t get_step() const { return step_; }
        const Config& get_config() const { return config_; }
        bool isFinalized() const { return finalized_; }

        /// Get any valid camera ID (for fallback rendering)
        int any_camera_id() const {
            assert(!camera_id_to_idx_.empty());
            return camera_id_to_idx_.begin()->first;
        }

        /// Physical camera with the most registered frames (ties: smallest id).
        [[nodiscard]] int majority_camera_id() const;

        /// Get any valid frame UID (for fallback rendering)
        int any_frame_uid() const {
            assert(!uid_to_frame_idx_.empty());
            return uid_to_frame_idx_.begin()->first;
        }

        /// Return camera ids ordered by the contiguous camera index used by internal tensors.
        [[nodiscard]] std::vector<int> ordered_camera_ids() const;

        /// Copy inference weights from another PPISP into this finalized instance using explicit
        /// source indices for each target frame and camera. Optimizer state is reset.
        [[nodiscard]] std::expected<void, std::string> copy_inference_weights_from(
            const PPISP& source,
            const std::vector<int>& source_frame_indices,
            const std::vector<int>& source_camera_indices);

        // Serialization (full state for checkpoints)
        void serialize(std::ostream& os) const;
        void deserialize(std::istream& is);
        void adopt_checkpoint_state(PPISP& loaded) noexcept;

        // Inference-only serialization (weights only, no Adam state)
        void serialize_inference(std::ostream& os) const;
        void deserialize_inference(std::istream& is);

    private:
        void compute_bias_corrections(float& bc1_rcp, float& bc2_sqrt_rcp) const {
            const double bc1 = 1.0 - std::pow(config_.beta1, step_ + 1);
            const double bc2 = 1.0 - std::pow(config_.beta2, step_ + 1);
            bc1_rcp = static_cast<float>(1.0 / bc1);
            bc2_sqrt_rcp = static_cast<float>(1.0 / std::sqrt(bc2));
        }

        int translate_camera(int camera_id) const;
        int translate_frame(int uid) const;

        geosun::splat::core::Tensor apply_forward(const geosun::splat::core::Tensor& rgb, int camera_idx, int frame_idx,
                                        const float* exposure, const float* color, int num_frames,
                                        const PPISPRegion& region, bool clamp_without_crf = true);

        void allocate_tensors();
        void init_color_pinv_block_diag();

        // Parameter tensors (all on GPU)
        // Exposure: [num_frames] - per-frame exposure in log-space
        geosun::splat::core::Tensor exposure_params_;
        geosun::splat::core::Tensor exposure_exp_avg_;
        geosun::splat::core::Tensor exposure_exp_avg_sq_;
        geosun::splat::core::Tensor exposure_grad_;
        // Optional per-frame exposure priors from scene.dat v3 residual_ev ([num_frames], CUDA float32)
        // and validity mask (1.0f for valid prior, 0.0f for missing/NaN).
        geosun::splat::core::Tensor exposure_prior_;
        geosun::splat::core::Tensor exposure_prior_mask_;
        int valid_exposure_prior_count_ = 0;

        // Vignetting: [num_cameras, 3, 5] - per-camera per-channel vignetting
        // 5 params: cx, cy, alpha0, alpha1, alpha2
        geosun::splat::core::Tensor vignetting_params_;
        geosun::splat::core::Tensor vignetting_grad_;

        // Color: [num_frames, 8] - per-frame color latent offsets
        // 8 params: 4 color points x 2D offsets
        geosun::splat::core::Tensor color_params_;
        geosun::splat::core::Tensor color_exp_avg_;
        geosun::splat::core::Tensor color_exp_avg_sq_;
        geosun::splat::core::Tensor color_grad_;

        // CRF: [num_cameras, 3, 4] - per-camera per-channel CRF
        // 4 params: toe, shoulder, gamma, center
        geosun::splat::core::Tensor crf_params_;

        // Persistent GPU scalar for the fused regulariser.
        geosun::splat::core::Tensor vig_reg_loss_;
        // Lazy [2] CUDA float32 scratch for visit-1 scalar exposure initialization.
        geosun::splat::core::Tensor init_scratch_;

        Config config_;
        int64_t step_ = 0;
        double current_lr_;
        double initial_lr_;
        int total_iterations_;
        int num_cameras_ = 0;
        int num_frames_ = 0;

        // ID translation maps
        std::unordered_map<int, int> camera_id_to_idx_;
        std::unordered_map<int, int> uid_to_frame_idx_;
        std::unordered_map<int, int> uid_to_camera_id_;
        bool finalized_ = false;

        // ZCA pinv block-diagonal matrix for color mean regularization [8x8]
        geosun::splat::core::Tensor color_pinv_block_diag_;

        std::vector<int64_t> frame_steps_;
        std::vector<uint8_t> exposure_initialized_;
    };

} // namespace geosun::splat::training
