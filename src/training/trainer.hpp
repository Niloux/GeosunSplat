/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "checkpoint.hpp"
#include "components/background_sh.hpp"
#include "components/bilateral_grid.hpp"
#include "components/camera_veiling_glare.hpp"
#include "components/corner_wedges.hpp"
#include "components/global_appearance.hpp"
#include "components/host_camera_map_cache.hpp"
#include "components/ppisp.hpp"
#include "kernels/densification_kernels.hpp"
#include "core/camera.hpp"
#include "core/error.hpp"
#include "core/nn/weight_file.hpp"
#include "core/parameters.hpp"
#include "core/tensor.hpp"
#include "dataset.hpp"
#include "io/sidecar_discovery.hpp"
#include "kernels/depth_loss.hpp"
#include "kernels/gradient_residual.hpp"
#include "kernels/thin_structure.hpp"
#include "las_prior_sidecar.hpp"
#include "training/kernels/ssim.cuh"
#include "losses/mask_loss.hpp"
#include "losses/photometric_loss.hpp"
#include "metrics/metrics.hpp"
#include "optimizer/scheduler.hpp"
#include "photometric_weights_sidecar.hpp"
#include "progress.hpp"
#include "strategies/istrategy.hpp"
#include "training_cropbox_mask.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <expected>
#include <filesystem>
#include <functional>
#include <future>
#include <istream>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <stop_token>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace geosun::splat::core {
    class Scene;
}

namespace geosun::splat::training {
    class AdamOptimizer;
    struct TrainerBilateralGridTestAccess;
    struct TrainerHoldoutAppearanceTestAccess;
    struct TrainerRetryTestAccess;
    struct TrainerCropboxMaskTestAccess;

    struct LossTelemetrySample {
        int iter = 0;
        float total = 0.0f;
        float photo = 0.0f;
        float grad_res = 0.0f;
        float depth = 0.0f;
        float mask_reg = 0.0f;
        float normal = 0.0f;
        float tv_reg = 0.0f;
        float color_var = 0.0f;
        float other_reg = 0.0f;
        int64_t active_splats = 0;
    };

    // Read-only VRAM breakdown + non-blocking CUDA Event step timing snapshot.
    struct PerfSnapshot {
        bool valid = false;
        bool timing_valid = false;
        bool dxgi_valid = false;
        int sample_iter = 0;
        int sample_count = 0;
        int densify_count = 0;

        // VRAM breakdown (bytes)
        uint64_t dxgi_used_bytes = 0;
        uint64_t dxgi_budget_bytes = 0;
        uint64_t cuda_free_bytes = 0;
        uint64_t cuda_total_bytes = 0;
        uint64_t model_bytes = 0;
        uint64_t optimizer_bytes = 0;
        uint64_t arena_bytes = 0;
        uint64_t arena_peak_bytes = 0;
        uint64_t prefetcher_gpu_bytes = 0;
        uint64_t prefetcher_ram_cache_bytes = 0;
        uint64_t other_bytes = 0;

        // Per-phase step timing (EMA ms from non-blocking CUDA Event ring)
        float raster_fwd_ms = 0.0f;
        float loss_ms = 0.0f;
        float raster_bwd_ms = 0.0f;
        float optim_ms = 0.0f;
        float densify_ms = 0.0f;
        float last_densify_ms = 0.0f;
        float densify_amortized_ms = 0.0f;
        float total_ms = 0.0f;

        // Host-side observer metrics
        double wall_step_ms = 0.0;
        double prefetch_wait_ms = 0.0;
        int64_t splat_count = 0;
        bool is_roi_cropped = false;
    };

    struct PPISPViewportOverrides {
        // Exposure
        float exposure_offset = 0.0f;

        // Vignetting
        bool vignette_enabled = true;
        float vignette_strength = 1.0f;

        // Color correction
        float wb_temperature = 0.0f;
        float wb_tint = 0.0f;
        float color_red_x = 0.0f;
        float color_red_y = 0.0f;
        float color_green_x = 0.0f;
        float color_green_y = 0.0f;
        float color_blue_x = 0.0f;
        float color_blue_y = 0.0f;

        // CRF
        float gamma_multiplier = 1.0f;
        float gamma_red = 0.0f;
        float gamma_green = 0.0f;
        float gamma_blue = 0.0f;
        float crf_toe = 0.0f;
        float crf_shoulder = 0.0f;

        [[nodiscard]] bool isIdentity() const {
            return exposure_offset == 0.0f && vignette_enabled && vignette_strength == 1.0f &&
                   wb_temperature == 0.0f && wb_tint == 0.0f && color_red_x == 0.0f && color_red_y == 0.0f &&
                   color_green_x == 0.0f && color_green_y == 0.0f && color_blue_x == 0.0f && color_blue_y == 0.0f &&
                   gamma_multiplier == 1.0f && gamma_red == 0.0f && gamma_green == 0.0f && gamma_blue == 0.0f &&
                   crf_toe == 0.0f && crf_shoulder == 0.0f;
        }
    };

    // Tracks whether per-step Gaussian row buffers (blend_peak) were
    // written strictly at prev_vis_gids_ on the immediately preceding completed step.
    // Any mutation (first step, model size change, refine, Morton reorder, OOM retry,
    // buffer reallocation, or newly activated buffer) forces a full zero_() fallback.
    struct SparseRowResetPlan {
        bool use_sparse = false;
        uint32_t sparse_mask = 0u;
        uint32_t full_zero_mask = 0u;
    };

    class SparseRowResetState {
    public:
        static constexpr uint32_t kBlendPeak = 1u << 0;

        [[nodiscard]] SparseRowResetPlan plan(
            const size_t model_size,
            const uint32_t active_mask,
            const std::array<const void*, 4>& ptrs) const noexcept {
            if (active_mask == 0u) {
                return {};
            }
            if (!valid_ || model_size == 0u || model_size != model_size_) {
                return {.use_sparse = false, .sparse_mask = 0u, .full_zero_mask = active_mask};
            }
            if ((active_mask & ~prev_active_mask_) != 0u) {
                return {.use_sparse = false, .sparse_mask = 0u, .full_zero_mask = active_mask};
            }
            for (size_t i = 0; i < 4; ++i) {
                if ((active_mask & (1u << i)) != 0u && ptrs[i] != prev_ptrs_[i]) {
                    return {.use_sparse = false, .sparse_mask = 0u, .full_zero_mask = active_mask};
                }
            }
            return {.use_sparse = true, .sparse_mask = active_mask, .full_zero_mask = 0u};
        }

        void record_step(
            const size_t model_size,
            const uint32_t active_mask,
            const std::array<const void*, 4>& ptrs,
            const uint32_t vis_count) noexcept {
            if (model_size == 0u || active_mask == 0u) {
                invalidate();
                return;
            }
            valid_ = true;
            model_size_ = model_size;
            prev_active_mask_ = active_mask;
            prev_ptrs_ = ptrs;
            prev_vis_count_ = vis_count;
        }

        void invalidate() noexcept {
            valid_ = false;
            model_size_ = 0u;
            prev_active_mask_ = 0u;
            prev_ptrs_ = {};
            prev_vis_count_ = 0u;
        }

        [[nodiscard]] bool is_valid() const noexcept { return valid_; }
        [[nodiscard]] uint32_t prev_vis_count() const noexcept { return prev_vis_count_; }

    private:
        bool valid_ = false;
        size_t model_size_ = 0u;
        uint32_t prev_active_mask_ = 0u;
        std::array<const void*, 4> prev_ptrs_{};
        uint32_t prev_vis_count_ = 0u;
    };

    class Trainer {
    public:
        struct GTLoadConfigSnapshot {
            int resize_factor = 1;
            int max_width = 0;
        };

        struct CameraMetricsAppearanceConfig {
            bool enabled = false;
            PPISPViewportOverrides overrides{};
        };

        struct CameraMetricsSnapshot {
            float psnr = 0.0f;
            std::optional<float> ssim;
            bool used_mask = false;
        };

        struct CameraMetricsInputCacheEntry {
            int camera_uid = -1;
            std::filesystem::path image_path;
            std::filesystem::path mask_path;
            GTLoadConfigSnapshot gt_config{};
            int mask_mode = 0;
            bool use_alpha_as_mask = false;
            bool invert_masks = false;
            float mask_threshold = 0.0f;
            std::array<float, 3> bg_color{};
            EvaluationViewInputs inputs;
            std::uint64_t last_used = 0;
        };

        /**
         * @brief Constructor - takes Scene reference (Scene owns all data)
         *
         * Scene provides:
         * - Training model via getTrainingModel() (SplatData)
         * - Cameras via getAllCameras() (from CAMERA nodes)
         */
        Trainer(geosun::splat::core::Scene& scene);

        // Delete copy operations
        Trainer(const Trainer&) = delete;

        Trainer& operator=(const Trainer&) = delete;

        // Allow move operations
        Trainer(Trainer&&) = default;

        Trainer& operator=(Trainer&&) = default;

        ~Trainer();

        // Initialize trainer - must be called before training
        std::expected<void, std::string> initialize(const geosun::splat::core::param::TrainingParameters& params);

        // Check if trainer is initialized
        bool isInitialized() const { return initialized_.load(); }

        // Main training method with stop token support
        [[nodiscard]] geosun::splat::Status train(std::stop_token stop_token = {});

        // Scores the model at the current iteration and writes the report; nothing is trained or saved.
        [[nodiscard]] geosun::splat::Status evaluate_current_model();
        [[nodiscard]] geosun::splat::Status evaluate_current_model(
            std::stop_token stop_token,
            bool save_report = true,
            std::optional<EvalMetrics>* metrics_out = nullptr,
            bool write_summary = true);

        // Control methods for GUI interaction
        void request_pause() { pause_requested_ = true; }
        void request_resume() { pause_requested_ = false; }
        void request_stop() { stop_requested_ = true; }

        bool is_paused() const { return is_paused_.load(); }
        bool is_running() const { return is_running_.load(); }
        bool is_evaluating() const noexcept { return evaluation_active_.load(std::memory_order_acquire); }
        bool is_training_complete() const { return training_complete_.load(); }
        bool has_stopped() const { return stop_requested_.load(); }
        bool is_saving_model() const { return saving_model_.load(std::memory_order_acquire); }
        bool is_roi_cropped() const noexcept { return roi_cropped_.load(std::memory_order_acquire); }
        [[nodiscard]] size_t eval_view_count() const noexcept { return val_dataset_ ? val_dataset_->size() : 0; }
        [[nodiscard]] bool can_manual_eval() const noexcept {
            return evaluator_ && evaluator_->is_enabled() && val_dataset_ && val_dataset_->size() > 0;
        }
        [[nodiscard]] PerfSnapshot perf_snapshot() const noexcept;
        void drain_loss_telemetry(std::vector<LossTelemetrySample>& out);
        [[nodiscard]] double last_wall_step_ms() const noexcept { return wall_step_ms_ema_.load(std::memory_order_relaxed); }
        [[nodiscard]] double last_prefetch_wait_ms() const noexcept { return prefetch_wait_ms_ema_.load(std::memory_order_relaxed); }

        // The scores of the run's latest completed evaluation, each held-out view's among them.
        [[nodiscard]] std::optional<EvalMetrics> latest_evaluation() const {
            std::lock_guard<std::mutex> lock(latest_evaluation_mutex_);
            return latest_evaluation_;
        }

        // Stage-1 -> Stage-2 partitioned training appearance & boundary hooks.
        // Set before initialize() to load a frozen GlobalAppearanceBundle (.gsb v2) remapped
        // to this run's cameras by image_name. Frozen PPISP / BackgroundSH / BilateralGrid /
        // CameraLightGrid / CameraVeilingGlare all apply from iter 1 in forward and propagate
        // dL/drgb in backward, while skipping optimizer updates.
        void set_global_appearance_frozen_path(std::filesystem::path path) {
            global_appearance_frozen_path_ = std::move(path);
        }
        // Optional Stage-1 end-of-training frozen-Gaussian appearance settlement:
        // ensures every training frame reaches at least `min_visits` bilateral grid visits
        // before Stage-1 exports GlobalAppearanceBundle (.gsb). Default 0 = disabled.
        void set_appearance_settlement_min_visits(const int min_visits) noexcept {
            appearance_settlement_min_visits_ = std::max(0, min_visits);
        }
        // Optional seam-band max-axis log-scale guard forwarded to MRNF after initialize().
        void set_seam_scale_guard(const kernels::SeamScaleGuardConfig& cfg) noexcept {
            seam_scale_guard_ = cfg;
        }
        [[nodiscard]] bool is_ppisp_frozen() const noexcept { return ppisp_frozen_; }
        [[nodiscard]] bool is_skybox_frozen() const noexcept { return skybox_frozen_; }
        [[nodiscard]] bool is_bilateral_grid_frozen() const noexcept { return bilateral_grid_frozen_; }
        [[nodiscard]] bool is_camera_light_grid_frozen() const noexcept { return camera_light_grid_frozen_; }
        [[nodiscard]] bool is_camera_veiling_glare_frozen() const noexcept { return camera_veiling_glare_frozen_; }
        [[nodiscard]] bool is_global_depth_bounds_frozen() const noexcept { return global_depth_bounds_frozen_; }
        [[nodiscard]] std::optional<std::array<float, 3>> global_depth_bounds() const noexcept {
            if (!global_depth_bounds_ready_) {
                return std::nullopt;
            }
            return std::array<float, 3>{global_depth_log_lo_, global_depth_log_hi_, global_depth_max_d_};
        }
        // Captures and atomically saves the full Stage-1 appearance stack (PPISP, BackgroundSH,
        // BilateralGrid, CameraLightGrid + global depth bounds + frame gates, CameraVeilingGlare)
        // to a portable GlobalAppearanceBundle v2 (.gsb) file.
        [[nodiscard]] std::expected<void, std::string> export_global_appearance(
            const std::filesystem::path& path) const;

        // Control whether Trainer itself writes training_config.json / eval_summary.json / metrics_report.txt.
        // Defaults to true for headless/delivery runs; GUI TrainingSession sets these when RunArtifacts owns persistence.
        void set_write_training_config_on_start(const bool enable) noexcept {
            write_training_config_on_start_ = enable;
        }
        void set_write_eval_summary_on_eval(const bool enable) noexcept {
            write_eval_summary_on_eval_ = enable;
        }
        void set_write_eval_report_on_finish(const bool enable) noexcept {
            write_eval_report_on_finish_ = enable;
        }

        // Get current training state
        int get_current_iteration() const { return current_iteration_.load(); }
        // A paused step has not run yet. Report the model's completed step,
        // while retaining the executing iteration for hooks and schedules.
        int get_progress_iteration() const {
            return is_running() ? completed_iteration_for_progress() : get_current_iteration();
        }
        int get_total_iterations() const;
        std::filesystem::path get_output_path() const { return getParams().dataset.output_path; }
        float get_current_loss() const { return current_loss_.load(); }
        bool fillCameraLossColors(const std::vector<std::shared_ptr<const geosun::splat::core::Camera>>& cameras,
                                  std::vector<std::array<float, 3>>& colors) const;
        [[nodiscard]] std::uint64_t cameraLossColorGeneration() const;

        // just for viewer to get model
        const IStrategy& get_strategy() const { return *strategy_; }

        // Mutable access for controlled callbacks (e.g., Python control layer)
        IStrategy& get_strategy_mutable() { return *strategy_; }
        // Materializes pending lazy Adam updates before checkpoint serialization or reads.
        // Must be called from the training thread at a step boundary or while training is paused/stopped.
        void flush_optimizer_lazy_steps();
        // The cameras it trains on, without held-out views.
        [[nodiscard]] const std::shared_ptr<CameraDataset>& train_dataset() const { return train_dataset_; }

        // Allow viewer to lock for rendering
        std::shared_mutex& getRenderMutex() const { return render_mutex_; }
        // Held shared by viewer/metric readers around their model read and
        // exclusive by the trainer around the non-refining in-place optimizer
        // step, so a reader can never observe a half-written model. Distinct from
        // render_mutex_ (taken only on refining/topology steps) and never held
        // across a synchronous readback, so it avoids the startup deadlock that
        // gating render_mutex_ every step would hit. The GPU edges still order the
        // actual reads/writes; this lock just makes their setup mutually
        // exclusive.
        std::shared_mutex& getModelAccessMutex() const { return model_access_mutex_; }

        // GPU-side model-read handshake. Call both under a shared lock on
        // getRenderMutex(), bracketing every GPU read of the live model enqueued
        // on reader_stream: beginModelRead orders the reads after the last
        // consistent parameter state; endModelRead records the reads so the next
        // optimizer step waits for them (GPU-side, no CPU blocking).
        void beginModelRead(cudaStream_t reader_stream);
        void endModelRead(cudaStream_t reader_stream);

        cudaStream_t trainingStream() const { return training_stream_; }

        geosun::splat::core::param::TrainingParameters getParams() const {
            std::lock_guard<std::mutex> lock(params_mutex_);
            return params_;
        }
        void setParams(const geosun::splat::core::param::TrainingParameters& params);

        // The viewer publishes the training crop box from the thread that owns the scene, so the
        // training thread never reads scene nodes while they are being edited. Without a
        // publisher (headless) the trainer reads the scene itself at each step.
        void setCropBoxSnapshot(std::optional<TrainingCropBoxGeometry> geometry);
        // With crop_to_cropbox on, the training crop box that exports of the trained model are cropped to.
        [[nodiscard]] std::optional<TrainingCropBoxGeometry> export_cropbox() const;
        void set_lpips_weights_preparer(std::function<std::optional<core::nn::WeightFile>()> preparer);

        void setOnIterationStart(std::function<void()> cb) { on_iteration_start_ = std::move(cb); }
        void setOnPaused(std::function<void(int)> cb) { on_paused_ = std::move(cb); }
        void set_progress_callback(std::function<void(int, int)> cb) { progress_callback_ = std::move(cb); }
        void set_evaluation_callback(std::function<void(const EvalMetrics&)> cb) { evaluation_callback_ = std::move(cb); }

        geosun::splat::core::Scene* getScene() const { return scene_; }
        std::shared_ptr<geosun::splat::io::PipelinedImageLoader> getActiveImageLoader() const;
        // Builds the GPU image decoders in the background so the first training batch skips their setup.
        void prewarm_image_decoders();
        GTLoadConfigSnapshot getGTLoadConfigSnapshot() const;
        std::expected<CameraMetricsSnapshot, std::string> computeCameraMetrics(
            geosun::splat::core::Camera& camera,
            bool include_ssim,
            CameraMetricsAppearanceConfig appearance);

        /// Apply PPISP correction to a rendered image for viewport display
        /// @param rgb rendered image [C,H,W] or [H,W,C]
        /// @param camera_uid camera UID (-1 for novel view)
        /// @param overrides user-controlled adjustments (exposure, vignette, WB, gamma)
        /// @return corrected image, or input if PPISP not enabled
        geosun::splat::core::Tensor applyPPISPForViewport(const geosun::splat::core::Tensor& rgb, int camera_uid,
                                                const PPISPViewportOverrides& overrides = {}) const;

        /// Check if PPISP is enabled, initialized, and ready for rendering
        bool hasPPISP() const {
            const auto params = getParams();
            return ppisp_ != nullptr && params.optimization.ppisp_active() && ppisp_->isFinalized();
        }

        /// Held-out eval appearance hook is installed iff PPISP was enabled and finalized.
        [[nodiscard]] bool hasEvalAppearance() const {
            return evaluator_ && evaluator_->has_appearance();
        }

        [[nodiscard]] core::Camera::NormalPriorDecode normalPriorDecode() const noexcept {
            return {normal_prior_srgb_, normal_prior_flip_yz_, normal_prior_world_space_, normal_prior_world_rotation_};
        }

        const CalibrationCorrection* getCalibrationCorrection() const { return calibration_correction_.get(); }
        const BilateralGrid* getBilateralGrid() const { return bilateral_grid_.get(); }
        const BilateralGrid* getCameraLightGrid() const { return camera_light_grid_.get(); }
        const CameraVeilingGlare* getCameraVeilingGlare() const { return camera_veiling_glare_.get(); }
        // The learned sky of --bg-mode skybox; null until a run uses that mode.
        const BackgroundSH* getSkybox() const { return skybox_.get(); }
        // Thread-safe host snapshot of the learned skybox coefficients for viewport rendering.
        [[nodiscard]] std::shared_ptr<const geosun::splat::core::SkyboxSHSnapshot> skybox_snapshot() const;
        // Fresh snapshot captured directly from live skybox_ (caller must hold render/model locks and sync training stream).
        [[nodiscard]] std::shared_ptr<const geosun::splat::core::SkyboxSHSnapshot> capture_skybox_snapshot_locked() const;
        PPISP* getPPISP() const { return ppisp_.get(); }
        std::unique_ptr<PPISP> takePPISP() { return std::move(ppisp_); }

        void restore_current_loss(const float loss) {
            current_loss_.store(loss);
        }
        std::expected<int, std::string> load_checkpoint(const std::filesystem::path& checkpoint_path);
        CheckpointLoadResult load_checkpoint(
            std::istream& source,
            std::uint64_t source_bytes,
            std::string_view source_name = "embedded CKPT",
            geosun::splat::core::SplatData* preloaded_model = nullptr);

        // Orderly shutdown - GPU sync, wait for async saves, release resources. Idempotent.
        void shutdown();

    private:
        friend struct TrainerBilateralGridTestAccess;
        friend struct TrainerHoldoutAppearanceTestAccess;
        friend struct TrainerRetryTestAccess;
        friend struct TrainerCameraErrorTestAccess;
        friend struct TrainerCropboxMaskTestAccess;
        friend struct TrainerPausedProgressTestAccess;
        friend struct TrainerCameraLossTestAccess;
        friend struct TrainerDepthAnchorTestAccess;
        friend struct TrainerViewIdTestAccess;

        // Frozen: .codex_tmp/error-architecture-analysis.md Section 7.3.
        enum class StepDisposition : std::uint8_t { Continue,
                                                    Stop };
        enum class StepPhase : std::uint8_t {
            AcquireData,
            Forward,
            Loss,
            Backward,
            OptimizerCommit,
            RefinementCommit,
            Publish,
            TerminalCleanup
        };
        enum class RetryDecision : std::uint8_t { DoNotRetry,
                                                  RetryForwardOnce };
        // What is left of a training step that ran out of memory.
        enum class StepOomRecovery : std::uint8_t { Fail,
                                                    RetryIteration,
                                                    SkipRest };

        // epoch here is a trainer-lifetime persistent-commit counter
        // (mutation_epoch_), NOT a dataset/sampler epoch. The main training
        // loop uses InfiniteRandomSampler, which has no finite epoch concept.
        struct MutationStamp {
            std::uint64_t iteration;
            std::uint64_t epoch;
            StepPhase phase;
            bool persistent_commit;
            // A refine that ran out of VRAM was cut back to the rows it started from.
            bool refine_undone = false;
        };

        // Returns the background color to use at a given iteration
        geosun::splat::core::Tensor& background_for_step(int iter);

        geosun::splat::core::Tensor get_edge_weight_map(int camera_uid,
                                              const geosun::splat::core::Tensor& gt_image,
                                              const geosun::splat::core::Tensor& photometric_mask);
        void clearEdgeWeightCache();
        core::Tensor get_thin_structure_map(int camera_uid, const core::Tensor& image, float weight,
                                            const core::Tensor& photometric_mask = {});
        void clear_thin_structure_cache();
        friend struct TrainerThinStructureTestAccess;
        friend struct TrainerGradientResidualTestAccess;
        friend struct TrainerMaskSupervisionTestAccess;
        friend struct TrainerBlurTolerantSsimTestAccess;
        friend struct TrainerOomPolicyTestAccess;

        // Release GPU state that is only needed while a train step is active.
        // The model, optimizer, and source background image remain resident so
        // a finished/stopped trainer can be resumed without reinitialization.
        void release_training_transient_state_at_boundary();
        void release_step_scratch();

        BackgroundSH& ensure_skybox();
        void publish_skybox_snapshot();
        void clear_skybox_snapshot();
        // The photometric mask for a SegmentAndIgnore view; empty for other modes.
        [[nodiscard]] std::optional<BackgroundSHMask> skybox_segment_mask(
            geosun::splat::core::Camera& camera, const geosun::splat::core::param::OptimizationParameters& opt);
        // The learned sky behind `camera` (SegmentAndIgnore renders a unified physical skybox).
        geosun::splat::core::Tensor get_skybox_background_for_camera(
            const geosun::splat::core::Camera& camera,
            const BackgroundSHMask* mask);

        // Protected method for processing a single training step
        struct TrainStepContext;
        void prefetch_camera_maps_async(const TrainStepContext& ctx);
        [[nodiscard]] geosun::splat::Result<StepDisposition> train_step(
            int iter,
            geosun::splat::core::Camera* cam,
            geosun::splat::core::Tensor gt_image,
            std::stop_token stop_token = {});

        [[nodiscard]] geosun::splat::Result<void> execute_step_prepare_background(TrainStepContext& ctx);
        void execute_step_prepare_regularization(TrainStepContext& ctx);
        [[nodiscard]] geosun::splat::Result<void> execute_step_render_tile(TrainStepContext& ctx);
        void execute_step_roi_and_wedges(TrainStepContext& ctx);
        [[nodiscard]] geosun::splat::core::Tensor prepare_step_target(
            TrainStepContext& ctx,
            const geosun::splat::core::Tensor& rendered,
            geosun::splat::core::Tensor& mask,
            bool use_mask);
        [[nodiscard]] geosun::splat::Result<void> execute_step_normal_tile_loss_and_backward(TrainStepContext& ctx);
        [[nodiscard]] geosun::splat::Result<void> execute_step_regularize_and_commit(TrainStepContext& ctx);

        [[nodiscard]] static RetryDecision classify_forward_retry(
            const geosun::splat::Error& forward_error, MutationStamp stamp, unsigned attempts) noexcept;
        [[nodiscard]] static StepOomRecovery classify_step_oom(
            const geosun::splat::Error& step_error, MutationStamp failed) noexcept;
        [[nodiscard]] geosun::splat::Status recover_from_oom(const geosun::splat::Error& cause);
        void post_backward_or_undo(int iter, RenderOutput& render_output, bool& refine_undone);

        void setActiveImageLoader(std::shared_ptr<geosun::splat::io::PipelinedImageLoader> loader);
        int get_regular_iterations() const;
        geosun::splat::core::param::OptimizationParameters get_runtime_optimization_params() const;
        void sync_strategy_optimization_params();
        std::expected<void, std::string> initialize_camera_loss_heatmap(
            const std::vector<std::shared_ptr<geosun::splat::core::Camera>>& cameras);
        void update_camera_loss_heatmap(const geosun::splat::core::Camera& camera,
                                        const geosun::splat::core::Tensor& image_loss);
        void maybe_publish_camera_loss_heatmap(int iter, bool force = false);
        void publish_camera_loss_heatmap_snapshot();

        // The gradient residual on the raw render. It is added into the render gradient after the appearance
        // backward, so it needs no image-sized gradient of its own.
        struct RawGradientResidual {
            geosun::splat::core::Tensor raw;
            geosun::splat::core::Tensor target;
            geosun::splat::core::Tensor pixel_weight;
            float weight = 0.0f;
        };

        struct PhotometricLossResult {
            geosun::splat::core::Tensor loss;
            geosun::splat::core::Tensor pure_photo_loss;
            geosun::splat::core::Tensor grad_residual_loss;
            geosun::splat::core::Tensor grad_corrected;
            std::optional<geosun::splat::training::kernels::DecoupledRawGradient> raw_gradient;
            std::optional<RawGradientResidual> raw_residual;
        };

        // MRNF trains with blur-tolerant SSIM (kernels::blur_tolerant_loss) at the blur sigma of the photo's size;
        // sets blur_sigma_ for this step, 0 = plain SSIM, and logs each photo size's sigma once.
        void select_blur_tolerant_ssim(const geosun::splat::core::param::OptimizationParameters& params,
                                       const geosun::splat::core::Tensor& gt_image);

        // Compute photometric loss AND gradient manually (no autograd)
        // Returns GPU tensors for loss and gradients (avoid sync!)
        std::expected<PhotometricLossResult, std::string> compute_photometric_loss_with_gradient(
            const geosun::splat::core::Tensor& corrected,
            const geosun::splat::core::Tensor& gt_image,
            const geosun::splat::core::param::OptimizationParameters& opt_params,
            const geosun::splat::core::Tensor& raw_rendered,
            int iteration = 0, CalibrationCorrection* fit = nullptr,
            std::optional<float> frame_weight_sidecar = std::nullopt);

        void add_gradient_residual(
            const core::Tensor& corrected, const core::Tensor& target,
            const core::Tensor& raw, const core::Tensor& pixel_weight,
            const core::param::OptimizationParameters& params, int iteration,
            core::Tensor& loss, core::Tensor& grad_corrected, std::optional<RawGradientResidual>& raw_residual,
            float frame_weight = 1.0f, core::Tensor* grad_residual_loss = nullptr);

        struct MaskLossResult {
            geosun::splat::core::Tensor loss;
            geosun::splat::core::Tensor pure_photo_loss;
            geosun::splat::core::Tensor grad_residual_loss;
            geosun::splat::core::Tensor grad_corrected;
            std::optional<geosun::splat::training::kernels::DecoupledRawGradient> raw_gradient;
            std::optional<RawGradientResidual> raw_residual;
            geosun::splat::core::Tensor grad_alpha;
            geosun::splat::core::Tensor normal_pixel_weight;
            // Already included in loss; retain it when replacing only the image terms for ROI reporting.
            geosun::splat::core::Tensor mask_regularization_loss;
        };

        // Masked photometric loss with optional alpha gradient
        std::expected<MaskLossResult, std::string> compute_photometric_loss_with_mask(
            const geosun::splat::core::Tensor& corrected,
            const geosun::splat::core::Tensor& gt_image,
            const geosun::splat::core::Tensor& mask,
            const geosun::splat::core::Tensor& roi_weight,
            const geosun::splat::core::Tensor& alpha,
            const geosun::splat::core::param::OptimizationParameters& opt_params,
            const geosun::splat::core::Tensor& raw_rendered,
            const geosun::splat::core::Tensor& structure_map = {},
            int iteration = 0, CalibrationCorrection* fit = nullptr,
            std::optional<float> frame_weight_sidecar = std::nullopt,
            const geosun::splat::core::Tensor* opacity_roi_weight = nullptr);

        // Refresh and validate masks exist for all cameras when mask mode is enabled
        geosun::splat::Status refresh_masks_from_dataset();
        std::expected<void, std::string> validate_masks();

        // Returns GPU tensor for loss (avoid sync!)
        std::expected<geosun::splat::core::Tensor, std::string> compute_scale_reg_loss(
            geosun::splat::core::SplatData& splatData,
            AdamOptimizer& optimizer,
            const geosun::splat::core::param::OptimizationParameters& opt_params,
            int iteration = 0);

        // Returns GPU tensor for loss (avoid sync!)
        std::expected<geosun::splat::core::Tensor, std::string> compute_opacity_reg_loss(
            geosun::splat::core::SplatData& splatData,
            AdamOptimizer& optimizer,
            const geosun::splat::core::param::OptimizationParameters& opt_params);

        // The crop box from the published snapshot or the scene.
        [[nodiscard]] std::optional<TrainingCropBoxGeometry> current_cropbox() const;
        // Crop box for this step, from the published snapshot or the scene.
        void refresh_cropbox_snapshot();
        // Adam steps of splats that this view does not see inside, in front of or behind the
        // crop box are scaled by cropbox_lr_scale.
        void install_cropbox_view_damping(
            geosun::splat::core::SplatData& model,
            AdamOptimizer& optimizer,
            const geosun::splat::core::Camera& camera);
        // The photo's corner wedges at its training size, found on its first step at that size; null when it has none
        // or has alpha, which tells the scene itself.
        void prefetch_corner_wedges_async(const geosun::splat::core::Camera& camera,
                                          const geosun::splat::core::Tensor& photo);
        const CornerWedges* corner_wedges_of(const geosun::splat::core::Camera& camera, const geosun::splat::core::Tensor& photo);
        // Refine, sampling and keep scores of splats that no training camera sees inside, in
        // front of or behind the crop box are scaled by cropbox_lr_scale, and new splats are
        // split between the ROI and the rest by cropbox_growth_inside.
        void install_cropbox_score_damping(
            geosun::splat::core::SplatData& model,
            AdamOptimizer& optimizer);
        // Removes the splats outside the training crop box (inside it when inverse).
        [[nodiscard]] geosun::splat::Status crop_to_training_cropbox();
        // Whether the camera stands inside the crop box (host pose, no device read).
        [[nodiscard]] bool cropbox_contains_camera(const geosun::splat::core::Camera& camera) const;
        [[nodiscard]] bool morton_reorder_due(int iter) const;
        void maybe_morton_reorder(int iter, bool after_refine = false);
        [[nodiscard]] bool normal_supervision_active(int iter) const {
            return params_.optimization.normal_supervision_active(iter);
        }

        // Cleanup method for re-initialization
        void cleanup();

        geosun::splat::Result<int> camera_slot_count() const;
        // After a checkpoint load: per-camera state that indexes views by the ids of earlier versions is renamed
        // (PPISP) or restarted with a warning (bilateral grid).
        void adopt_legacy_view_uids();
        geosun::splat::Status initialize_calibration_correction();
        std::expected<void, std::string> initialize_bilateral_grid();
        [[nodiscard]] int bilateral_frame_slot_for(int uid) const;
        [[nodiscard]] int camera_light_slot_for(int camera_id) const;
        [[nodiscard]] int camera_veiling_glare_start_iter() const;
        [[nodiscard]] std::array<float, 3> compute_global_depth_bounds() const;
        void resolve_global_depth_bounds();
        [[nodiscard]] geosun::splat::Status run_appearance_settlement(std::stop_token stop_token);
        std::expected<void, std::string> initialize_ppisp();
        std::expected<void, std::string> initialize_rolling_shutter(
            const std::vector<std::shared_ptr<geosun::splat::core::Camera>>& cameras);
        void refresh_dc_max_rgb();
        struct HoldoutAppearanceCache;
        void reset_evaluation_appearance();
        geosun::splat::core::Tensor applyPPISPForEval(const geosun::splat::core::Tensor& rgb, const geosun::splat::core::Camera& cam,
                                            HoldoutAppearanceCache* cache = nullptr) const;
        // PPISP camera index of a view: its training frame's camera, else its own camera when PPISP knows it, else 0.
        [[nodiscard]] int ppisp_camera_index(int camera_uid, int camera_id) const;
        void log_eval_appearance() const;
        void write_training_diagnostics_reports(int terminal_iteration, bool user_stopped) const;
        void log_and_save_model_health(const std::filesystem::path& out_path, int iteration, const char* stage_label) const;
        void evaluate_at(int iteration, std::stop_token stop_token = {});
        EvalMetrics evaluate_model(int iteration, geosun::splat::io::PipelinedImageLoader* image_loader,
                                   std::function<bool()> on_view_boundary,
                                   bool write_summary = true);
        bool service_evaluation_controls(int iteration, std::stop_token stop_token);
        [[nodiscard]] TrainingProgress::Phase get_progress_phase(int iter) const;

        // Handle control requests
        void handle_control_requests(int iter, std::stop_token stop_token = {});
        [[nodiscard]] int completed_iteration_for_progress() const;
        void apply_pending_params_at_safe_point();
        void apply_param_side_effects(
            const geosun::splat::core::param::TrainingParameters& params);

        void updateGTLoadConfigSnapshot();
        void clearActiveImageLoader();

        struct CameraLossHeatmapState {
            std::vector<int> camera_uids;
            std::unordered_map<int, std::size_t> uid_to_slot;
            // Colours are per photograph: the views of one share its entry, any other camera has its own.
            std::vector<std::size_t> slot_entry;
            std::unordered_map<int, std::size_t> photograph_to_entry;
            geosun::splat::core::Tensor latest_loss_gpu;
            geosun::splat::core::Tensor ema_loss_gpu;
            geosun::splat::core::Tensor ema_loss_stage_cpu;
            std::vector<std::array<float, 3>> published_colors;
            std::vector<uint8_t> published_valid;
            std::uint64_t published_generation = 0;
            mutable std::shared_mutex snapshot_mutex;
            cudaStream_t copy_stream = nullptr;
            cudaEvent_t ready_event = nullptr;
            cudaEvent_t done_event = nullptr;
            cudaStream_t producer_stream = nullptr;
            bool copy_in_flight = false;
            bool dirty = false;

            ~CameraLossHeatmapState();
        };

        std::shared_ptr<CameraLossHeatmapState> getCameraLossHeatmap() const;
        void setCameraLossHeatmap(std::shared_ptr<CameraLossHeatmapState> heatmap);

        geosun::splat::core::Scene* scene_ = nullptr;
        std::shared_ptr<CameraDataset> train_dataset_;
        std::shared_ptr<CameraDataset> val_dataset_;
        std::shared_ptr<geosun::splat::io::PipelinedImageLoader> active_image_loader_;
        // Released once train() has built its loader, which then holds the decoders.
        std::future<std::unique_ptr<geosun::splat::io::ImageDecoderWarmup>> image_decoder_warmup_;
        std::unique_ptr<IStrategy> strategy_;
        // Hot-loop reads use params_ without locking. Active updates therefore
        // coalesce here and are installed only by the worker at safe boundaries.
        mutable std::mutex params_mutex_;
        geosun::splat::core::param::TrainingParameters params_;
        std::optional<geosun::splat::core::param::TrainingParameters> pending_params_;
        geosun::splat::io::MaskDiscoveryCache mask_discovery_cache_;

        geosun::splat::core::Tensor background_{};
        geosun::splat::core::Tensor sat_mask_buffer_{};  // Reusable [H, W] buffer for mutual saturation weight mask
        // --bg-mode skybox: the learned sky and its reusable [3, H, W] renders for training and evaluation.
        std::unique_ptr<BackgroundSH> skybox_;
        geosun::splat::core::Tensor skybox_bg_buffer_{};
        geosun::splat::core::Tensor sky_target_buf_{};
        geosun::splat::core::Tensor legacy_solid_mask_{};
        bool mask_solid_band_authored_ = false;
        geosun::splat::core::Tensor eval_skybox_bg_buffer_{};
        geosun::splat::core::Tensor skybox_black_bg_{};
        mutable std::mutex skybox_snapshot_mutex_;
        std::shared_ptr<const geosun::splat::core::SkyboxSHSnapshot> skybox_snapshot_;
        std::uint64_t skybox_snapshot_revision_ = 0;
        std::unique_ptr<TrainingProgress> progress_;
        size_t train_dataset_size_ = 0;
        std::shared_ptr<CameraLossHeatmapState> camera_loss_heatmap_;

        // Pre-loaded mask from pipelined dataloader (used in train_step)
        // Sidecars are not ring-backed; if that changes, carry their ring lease here too.
        geosun::splat::core::Tensor pipelined_mask_;
        geosun::splat::core::Tensor pipelined_depth_;
        geosun::splat::core::Tensor pipelined_normal_;
        // Whether the pipelined depth and normals travelled at their own size, and the size their
        // request named, which the loss fits them to.
        int pipelined_prior_target_width_ = 0;
        int pipelined_prior_target_height_ = 0;
        bool pipelined_depth_own_size_ = false;
        bool pipelined_normal_own_size_ = false;

        // Bilateral grid for appearance modeling (optional)
        std::unique_ptr<BilateralGrid> bilateral_grid_;
        std::unique_ptr<BilateralGrid> camera_light_grid_;
        std::unique_ptr<CameraVeilingGlare> camera_veiling_glare_;
        std::unordered_map<int, int> camera_light_slot_map_;

        // PPISP for physically-plausible ISP appearance modeling (optional)
        std::unique_ptr<PPISP> ppisp_;
        std::unique_ptr<CalibrationCorrection> calibration_correction_;
        float cached_dc_max_rgb_ = 1.0f;
        mutable std::mutex latest_evaluation_mutex_;
        std::optional<EvalMetrics> latest_evaluation_;
        bool write_training_config_on_start_ = true;
        bool write_eval_summary_on_eval_ = true;
        bool write_eval_report_on_finish_ = true;
        mutable std::atomic<int> eval_ppisp_applied_{0};
        mutable std::atomic<int> eval_ppisp_nearest_{0};

        // Persistent photometric loss (workspace reuse across iterations)
        geosun::splat::training::losses::PhotometricLoss photometric_loss_;
        // Bound between a gsplat forward and its backward: scratch the loss reads only before the
        // backward, taken from the frame's phase slice. Empty otherwise.
        std::function<char*(size_t)> loss_step_scratch_;
        // This step's blur-tolerant SSIM sigma (select_blur_tolerant_ssim), 0 = plain SSIM.
        float blur_sigma_ = 0.0f;
        std::vector<std::pair<int, int>> blur_sigma_logged_sizes_; // width, height

        // Cached GPU scalar to avoid per-iteration allocation
        core::Tensor loss_accumulator_;
        size_t last_morton_size_ = 0;
        int last_morton_iter_ = 0;
        int last_refine_iter_ = 0;
        // Persistent GUT regularization loss scalars
        core::Tensor fused_scale_reg_loss_;
        core::Tensor fused_erank_reg_loss_;
        core::Tensor fused_dc_reg_loss_;
        core::Tensor fused_opacity_reg_loss_;
        core::Tensor color_variance_loss_;
        float train_frame_scale_ = 1.0f;
        // Crop box (ROI) state: the snapshot for this step, the published one, and per-step masks.
        std::optional<TrainingCropBoxGeometry> cropbox_;
        mutable std::mutex cropbox_publish_mutex_;
        std::optional<TrainingCropBoxGeometry> cropbox_published_;
        std::atomic<bool> cropbox_published_mode_{false};
        core::Tensor cropbox_view_reject_;
        core::Tensor cropbox_score_reject_;
        core::Tensor cropbox_roi_rows_;
        core::Tensor cropbox_camera_centres_;
        const CameraDataset* cropbox_centres_dataset_ = nullptr;
        size_t cropbox_centres_cam_count_ = 0;
        glm::mat4 cropbox_centres_w2b_{0.0f};
        bool cropbox_centres_valid_ = false;
        core::Tensor roi_camera_rays_;
        core::Tensor depth_loss_scalar_;
        core::Tensor depth_loss_grad_;
        core::Tensor depth_loss_grad_alpha_;
        core::Tensor depth_loss_partials_;
        core::Tensor normal_loss_scalar_;
        core::Tensor normal_loss_grad_;
        core::Tensor normal_loss_grad_alpha_;
        core::Tensor normal_prior_;
        core::Tensor normal_derotated_buf_;
        core::Tensor normal_loss_partials_;
        core::Tensor depth_distortion_grad_;
        core::Tensor depth_distortion_s1_grad_;
        core::Tensor median_depth_grad_;
        core::Tensor free_space_limit_;
        core::Tensor free_space_weight_;
        core::Tensor bilateral_depth_guide_;
        core::Tensor bilateral_depth_reduce_buf_;
        core::Tensor bilateral_depth_bounds_buf_;
        core::Tensor camera_light_depth_guide_;
        core::Tensor fg_base_buf_;
        core::Tensor cam_light_out_buf_;
        core::Tensor bilat_out_buf_;
        core::Tensor scene_lit_buf_;
        core::Tensor corrected_image_buf_;
        core::Tensor obs_weight_map_;
        core::Tensor grad_scene_total_buf_;
        core::Tensor raw_grad_buf_;
        core::Tensor prev_vis_gids_;
        SparseRowResetState sparse_row_reset_{};
        bool global_depth_bounds_ready_ = false;
        float global_depth_log_lo_ = -1.6f;
        float global_depth_log_hi_ = 2.3f;
        float global_depth_max_d_ = 10.0f;
        core::Tensor roi_weight_map_;
        core::Tensor corner_wedge_weight_map_;
        struct PhotoCornerWedges {
            int height = 0;
            int width = 0;
            std::optional<CornerWedges> wedges;
        };
        std::unordered_map<int, PhotoCornerWedges> corner_wedges_;
        CornerWedgesProbe corner_wedge_probe_;
        // The reported loss measures the image inside the crop box: its weight map (outside 0)
        // and the forward-only L1/D-SSIM over it, on loss readback iterations.
        core::Tensor roi_report_weight_map_;
        geosun::splat::training::kernels::MaskedL1SSIMValueWorkspace roi_report_loss_;
        kernels::GradientResidualWorkspace roi_report_residual_;
        losses::MaskPreprocessWorkspace roi_report_mask_;
        core::Tensor roi_report_structure_weight_;
        // Dataset-level normal-prior convention, resolved once at startup
        bool normal_prior_flip_yz_ = false;
        bool normal_prior_world_space_ = false;
        bool normal_prior_usable_ = true;
        bool normal_prior_srgb_ = false;
        // Prior-world -> reconstruction-world rotation (row-major), identity
        // for camera-space priors.
        std::array<float, 9> normal_prior_world_rotation_{1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f};
        std::unordered_map<int, geosun::splat::training::kernels::DepthAnchor> depth_anchors_;
        std::optional<LasPriorSidecar> las_prior_sidecar_;
        std::optional<std::uint64_t> depth_anchor_seed_;
        // View uid -> the uid earlier versions gave that view, for views whose uid changed.
        std::unordered_map<int, int> legacy_view_uids_;
        bool depth_anchor_fit_attempted_ = false;
        geosun::splat::training::kernels::DepthPriorType resolved_depth_prior_ =
            geosun::splat::training::kernels::DepthPriorType::Auto;

        // Pre-allocated SSIM-map workspace for densification error maps.
        geosun::splat::training::kernels::SSIMMapWorkspace densification_ssim_workspace_;
        // masked / decoupled / fused / pure-SSIM workspaces live in
        // photometric_loss_.arena() (mutually exclusive, single grow-only region).

        // Mask preprocess workspace: photometric weight / opacity penalty / alpha-consistent
        // (fused kernels; grow-only for allocation-free steady state when masks/ROI on).
        geosun::splat::training::losses::MaskPreprocessWorkspace mask_preprocess_workspace_;
        PhotometricWeightsSidecar photometric_weights_;
        bool empty_ignore_mask_warned_ = false;
        // The ignore-mask warning reads a view's loss normalization through this pinned slot
        // on a later step, so the loss never waits for it.
        float* mask_norm_pinned_ = nullptr;
        cudaEvent_t mask_norm_done_ = nullptr;
        bool mask_norm_in_flight_ = false;

        // Pre-allocated error map buffer for densification (avoids per-iteration allocation)
        core::Tensor densification_error_map_;
        core::Tensor gut_view_compensation_;
        core::Tensor gut_sky_nullspace_eligible_;

        // Reusable double-buffered GPU maps for async H2D prefetch overlapped with forward rasterization.
        // `*_backing_` holds grow-only 1D storage so L/R cameras with different resolutions reuse slots
        // without per-step cudaMallocAsync reallocations; `*_buffers_` holds the current 2D [H,W] view.
        std::array<core::Tensor, 2> edge_map_backing_{};
        std::array<core::Tensor, 2> edge_map_buffers_{};
        uint32_t edge_buf_idx_ = 0;
        std::array<cudaEvent_t, 2> edge_buf_free_events_{};
        HostCameraMapCache::PendingUpload edge_upload_pending_{};
        std::array<HostCameraMapCache::PendingUpload, 2> edge_read_pending_{};
        core::Tensor edge_map_f32_scratch_;
        HostCameraMapCache host_camera_map_cache_;
        struct EdgeWeightMapKey {
            int camera_uid = -1;
            size_t height = 0;
            size_t width = 0;
            uint64_t preprocessing_generation = 0;
            const void* image_data = nullptr;
            const void* mask_data = nullptr;
            bool operator==(const EdgeWeightMapKey&) const = default;
        };
        EdgeWeightMapKey edge_weight_last_key_{};
        uint64_t edge_weight_preprocessing_generation_ = 0;
        bool edge_weight_scoring_active_ = false;
        bool composite_target_alpha_ = false;

        struct ThinStructureMapKey {
            int camera_uid = -1;
            size_t height = 0;
            size_t width = 0;
            uint64_t preprocessing_generation = 0;
            bool has_mask = false;
            bool composite_target_alpha = false;
            kernels::MaskPhotoMode mask_mode = kernels::MaskPhotoMode::BinaryGt0;
            float mask_threshold = 0.0f;
            bool invert_masks = false;
            const void* image_data = nullptr;
            const void* mask_data = nullptr;
            bool operator==(const ThinStructureMapKey&) const = default;
        };
        ThinStructureMapKey thin_structure_last_key_{};
        kernels::RidgeWorkspace thin_structure_workspace_;
        kernels::GradientResidualWorkspace gradient_residual_workspace_;
        std::array<core::Tensor, 2> thin_structure_map_backing_{};
        std::array<core::Tensor, 2> thin_structure_map_buffers_{};
        uint32_t thin_buf_idx_ = 0;
        std::array<cudaEvent_t, 2> thin_buf_free_events_{};
        HostCameraMapCache::PendingUpload thin_upload_pending_{};
        std::array<HostCameraMapCache::PendingUpload, 2> thin_read_pending_{};
        core::Tensor thin_structure_weight_buffer_;

        // Metrics evaluator - handles all evaluation logic
        std::unique_ptr<geosun::splat::training::MetricsEvaluator> evaluator_;
        std::function<std::optional<core::nn::WeightFile>()> lpips_weights_preparer_;
        std::optional<geosun::splat::Error> deferred_evaluation_error_;

        // Single mutex that protects the model during training
        mutable std::shared_mutex render_mutex_;
        mutable std::shared_mutex model_access_mutex_;

        // Mutex for initialization to ensure thread safety
        mutable std::mutex init_mutex_;
        mutable std::mutex active_image_loader_mutex_;
        mutable std::mutex camera_loss_heatmap_mutex_;
        mutable std::mutex gt_load_config_mutex_;
        mutable std::mutex camera_metrics_input_cache_mutex_;
        std::list<CameraMetricsInputCacheEntry> camera_metrics_input_cache_;
        std::uint64_t camera_metrics_input_cache_clock_ = 0;

        // Control flags for thread communication
        std::atomic<bool> pause_requested_{false};
        std::atomic<bool> stop_requested_{false};
        std::atomic<bool> is_paused_{false};
        std::atomic<bool> is_running_{false};
        std::atomic<bool> evaluation_active_{false};
        std::atomic<bool> training_complete_{false};
        std::atomic<bool> saving_model_{false};
        std::atomic<bool> roi_cropped_{false};
        std::atomic<bool> ready_to_start_{false};
        std::atomic<bool> initialized_{false};
        std::atomic<bool> shutdown_complete_{false};

        // Current training state
        std::atomic<int> current_iteration_{0};
        std::atomic<float> current_loss_{0.0f};
        std::atomic<double> wall_step_ms_ema_{0.0};
        std::atomic<double> prefetch_wait_ms_ema_{0.0};
        std::atomic<float> densify_amortized_ms_{0.0f};

        // Monotonic, never rolls back. Incremented at the frozen persistent
        // commit boundaries and embedded in terminal MutationStamp context.
        std::uint64_t mutation_epoch_ = 0;
        // Where the last failed train_step stopped.
        MutationStamp failed_step_{};

        // Async callback system
        std::function<void()> callback_;
        std::atomic<bool> callback_busy_{false};
        cudaStream_t callback_stream_ = nullptr;

        // Dedicated stream for all training-thread GPU work, installed as the
        // thread's current stream in train().
        cudaStream_t training_stream_ = nullptr;

        // Non-blocking stream for on-demand GUI metric renders
        // (computeCameraMetrics, called from the UI thread). Lets PSNR/SSIM
        // tensor work overlap training and keeps the metric render's arena
        // frame off a device-sync fallback.
        cudaStream_t metrics_stream_ = nullptr;
        // High-priority non-blocking stream for async corner-wedge probes on first-visit photos.
        cudaStream_t corner_wedge_stream_ = nullptr;

        // Trainer↔viewer GPU handshake. Forward edge: params_ready_event_ marks
        // a consistent end-of-step parameter state; readers wait on it before
        // enqueuing reads (beginModelRead). Reverse edges: reader_done ring
        // events plus the viewer's exported release fence gate the next step's
        // in-place writes behind in-flight reads — GPU-side only, no CPU stall.
        // Lock order: render_mutex_ → stream_sync_mutex_ (leaf; only CUDA
        // record/wait calls under it).
        static constexpr size_t READER_DONE_RING = 4;
        cudaEvent_t params_ready_event_ = nullptr;
        bool params_ready_recorded_ = false;
        std::array<cudaEvent_t, READER_DONE_RING> reader_done_events_{};
        uint32_t reader_done_head_ = 0;
        uint32_t reader_done_pending_ = 0;
        mutable std::mutex stream_sync_mutex_;

        // Sidecar (depth/normal) ready-events whose training-stream wait was
        // rejected: ownership moves here instead of destroying at the failure
        // site, since the stream may not be quiescent at that point. Reaped in
        // destroySyncPrimitives(), after shutdown() has synchronized
        // training_stream_. Only ever touched from the training thread (push)
        // and after it has joined (drain) — no lock needed.
        std::vector<cudaEvent_t> orphaned_sidecar_events_;

        void createCudaResources();
        void createSyncPrimitives();
        void destroySyncPrimitives();
        void recordParamsReady();
        void waitForModelReaders();
        void fitDepthAnchors(size_t cameras_with_depth);

        // Async loss readback: the periodic loss sample is copied D2H into a
        // small pinned ring and polled on later iterations instead of stalling
        // the pipeline with .item(). NaN/Inf detection lags by at most
        // LOSS_RING * LOSS_SYNC_INTERVAL iterations.
        static constexpr size_t LOSS_RING = 4;
        static constexpr int LOSS_SYNC_INTERVAL = 10;
        enum LossSlotIndex : size_t {
            kLossTotal = 0,
            kLossRegionWeight = 1,
            kLossPhoto = 2,
            kLossMaskReg = 3,
            kLossGradRes = 4,
            kLossDepth = 5,
            kLossNormal = 6,
            kLossColorVar = 7,
            kLossScaleReg = 8,
            kLossErankReg = 9,
            kLossDcReg = 10,
            kLossOpacityReg = 11,
            kLossTvReg = 12,
            kLossPpispReg = 13,
            kLossSlotFloats = 14
        };
        struct LossBreakdownTensors {
            geosun::splat::core::Tensor photo;
            geosun::splat::core::Tensor mask_reg;
            geosun::splat::core::Tensor grad_res;
            geosun::splat::core::Tensor depth;
            geosun::splat::core::Tensor normal;
            geosun::splat::core::Tensor color_var;
            geosun::splat::core::Tensor scale_reg;
            geosun::splat::core::Tensor erank_reg;
            geosun::splat::core::Tensor dc_reg;
            geosun::splat::core::Tensor opacity_reg;
            geosun::splat::core::Tensor tv_reg;
            geosun::splat::core::Tensor ppisp_reg;
        };
        struct LossDiagWindow {
            int count = 0;
            int missed_cropbox = 0;
            int last_logged_iter = 0;
            std::array<double, kLossSlotFloats> sums{};
            std::chrono::steady_clock::time_point window_start{};
            std::chrono::steady_clock::time_point train_start{};
            int window_start_iter = 0;
            bool initialized = false;
        };
        LossDiagWindow loss_diag_window_{};
        bool sb_activation_logged_ = false;
        bool cropbox_bounds_logged_ = false;
        [[nodiscard]] static bool is_loss_readback_iteration(const int iter) {
            return iter % LOSS_SYNC_INTERVAL == 0 || iter == 1;
        }
        struct LossReadbackSlot {
            float* pinned = nullptr; // [kLossSlotFloats]
            cudaEvent_t done = nullptr;
            int iter = 0;
            int64_t active_splats = 0;
            bool in_flight = false;
        };
        std::array<LossReadbackSlot, LOSS_RING> loss_slots_{};
        core::Tensor loss_gather_dev_;
        size_t loss_slot_head_ = 0;

        // Read-only, non-blocking CUDA Event timing ring (never calls cudaEventSynchronize on hot path).
        static constexpr size_t TIMING_RING = 8;
        struct StepTimingSlot {
            cudaEvent_t start = nullptr;
            cudaEvent_t fwd_end = nullptr;
            cudaEvent_t bwd_start = nullptr;
            cudaEvent_t bwd_end = nullptr;
            cudaEvent_t densify_start = nullptr;
            cudaEvent_t densify_end = nullptr;
            cudaEvent_t morton_start = nullptr;
            cudaEvent_t morton_end = nullptr;
            cudaEvent_t end = nullptr;
            int iter = 0;
            bool in_flight = false;
            bool has_bwd = false;
            bool has_densify = false;
            bool has_morton = false;
        };
        std::array<StepTimingSlot, TIMING_RING> timing_slots_{};
        size_t timing_slot_head_ = 0;
        int active_timing_slot_ = -1;
        bool timing_events_ready_ = false;
        double densify_wall_total_ms_ = 0.0;
        double steady_wall_ms_ema_ = 0.0;
        uint64_t steady_wall_samples_ = 0;
        uint64_t steady_gpu_samples_ = 0;
        uint64_t timing_run_steps_ = 0;
        std::int64_t last_perf_mem_update_ns_ = 0;
        bool last_step_paused_ = false;
        bool last_step_evaluated_ = false;
        bool last_step_did_densify_ = false;
        bool last_step_skipped_ = false;
        mutable std::mutex perf_mutex_;
        PerfSnapshot perf_cache_{};
        static constexpr size_t kMaxPendingLossSamples = 2048;
        std::deque<LossTelemetrySample> pending_loss_samples_;

        void poll_step_timing_ring();
        void record_timing_event(cudaEvent_t ev) const noexcept;
        void record_timing_bwd_start() noexcept;
        void record_timing_bwd_end() noexcept;
        void record_timing_densify_start() noexcept;
        void record_timing_densify_end() noexcept;
        void record_timing_morton_start() noexcept;
        void record_timing_morton_end(bool applied) noexcept;
        void update_perf_memory_cache(bool force = false);
        void reset_perf_state() noexcept;

        // Always-compiled fault-injection seam used only by the OOM
        // recovery tests. Empty in production, where cudaDeviceSynchronize is
        // called directly.
        std::function<cudaError_t()> recovery_sync_for_testing_;

        // `region_weight` is the pixel weight behind a crop box loss; a sample whose view
        // misses the box is not reported.
        core::Tensor report_region_image_loss(const core::Tensor& corrected, const core::Tensor& raw,
                                              const core::Tensor& target, const core::Tensor& mask,
                                              const core::Tensor& region, const core::Tensor& structure_map,
                                              const core::param::OptimizationParameters& params, int iteration,
                                              const core::Tensor& mask_regularization_loss = {},
                                              core::Tensor* out_pure_photo = nullptr,
                                              core::Tensor* out_grad_res = nullptr);
        void submitLossReadback(const geosun::splat::core::Tensor& total_loss, int iter,
                                const geosun::splat::core::Tensor& region_weight = {},
                                const LossBreakdownTensors& breakdown = {});
        void flushLossDiagWindow(int iter, bool force);
        // Warns once when an ignore mask leaves a view no pixel. A zero host value means the
        // normalization is only on the device; it is then checked a step or more later.
        void check_empty_ignore_mask(float host_value, const geosun::splat::core::Tensor& device_value);
        // Waits for the last normalization copy and checks it, for the end of a run.
        void flush_empty_ignore_mask_check();
        std::expected<void, std::string> harvestLossReadbacks(bool drain);

        int invisible_iteration_streak_ = 0;
        [[nodiscard]] std::optional<geosun::splat::Error> check_invisible_iteration(int iter);

        std::function<void()> on_iteration_start_;
        std::function<void(int)> on_paused_;
        std::function<void(int, int)> progress_callback_;
        std::function<void(const EvalMetrics&)> evaluation_callback_;
        GTLoadConfigSnapshot gt_load_config_snapshot_;

        // Stage-2 frozen full global appearance, Stage-1 settlement & seam guard controls.
        std::filesystem::path global_appearance_frozen_path_;
        bool ppisp_frozen_ = false;
        bool skybox_frozen_ = false;
        bool bilateral_grid_frozen_ = false;
        bool camera_light_grid_frozen_ = false;
        bool camera_veiling_glare_frozen_ = false;
        bool global_depth_bounds_frozen_ = false;
        std::unordered_map<int, int> bilateral_frame_slot_map_;
        int appearance_settlement_min_visits_ = 0;
        bool appearance_settlement_active_ = false;
        kernels::SeamScaleGuardConfig seam_scale_guard_{};
    };

    // Test hooks for the crop box damping masks.
    struct TrainerCropboxMaskTestAccess {
        static void refresh(Trainer& t) { t.refresh_cropbox_snapshot(); }
        static void install_view(Trainer& t, core::SplatData& model, AdamOptimizer& optimizer,
                                 const core::Camera& camera) {
            t.install_cropbox_view_damping(model, optimizer, camera);
        }
        static void install_score(Trainer& t, core::SplatData& model, AdamOptimizer& optimizer) {
            t.install_cropbox_score_damping(model, optimizer);
        }
        static void set_cropbox_lr_scale(Trainer& t, float scale) {
            t.params_.optimization.cropbox_lr_scale = scale;
        }
        [[nodiscard]] static bool contains_camera(const Trainer& t, const core::Camera& camera) {
            return t.cropbox_contains_camera(camera);
        }
        [[nodiscard]] static const std::optional<TrainingCropBoxGeometry>& snapshot(const Trainer& t) {
            return t.cropbox_;
        }
    };
    struct TrainerOomPolicyTestAccess {
        using StepPhase = Trainer::StepPhase;
        using RetryDecision = Trainer::RetryDecision;
        using StepOomRecovery = Trainer::StepOomRecovery;
        using MutationStamp = Trainer::MutationStamp;

        [[nodiscard]] static RetryDecision classify_forward_retry(
            const geosun::splat::Error& forward_error,
            const MutationStamp stamp,
            const unsigned attempts) noexcept {
            return Trainer::classify_forward_retry(forward_error, stamp, attempts);
        }

        [[nodiscard]] static StepOomRecovery classify_step_oom(
            const geosun::splat::Error& step_error,
            const MutationStamp failed) noexcept {
            return Trainer::classify_step_oom(step_error, failed);
        }
    };

    void write_splat_model_health(
        const geosun::splat::core::SplatData& model,
        const std::optional<TrainingCropBoxGeometry>& crop,
        const std::filesystem::path& out_path,
        int iteration,
        const char* stage_label);
} // namespace geosun::splat::training
