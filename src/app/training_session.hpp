/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "app/cli_parser.hpp"
#include "app/run_artifacts.hpp"
#include "base/log.hpp"
#include "engine/trainer.hpp"
#include "io/checkpoint_io.hpp"
#include "io/colmap_reader.hpp"
#include "io/frame_prefetcher.hpp"
#include "model/gaussian_model.hpp"
#include "model/train_config.hpp"
#include "model/types.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

namespace geosun::splat::app {

enum class SessionState : uint8_t {
  Idle = 0,
  Loading = 1,
  DatasetReady = 2,
  StandaloneReady = 3,
  Training = 4,
  Paused = 5,
  Completed = 6,
  Stopped = 7,
  Failed = 8,
};

struct EvalResultSummary {
  float psnr = 0.0f;
  float ssim = 0.0f;
  float l1 = 0.0f;
  int num_views = 0;
  float flip_mean = 0.0f;
  float flip_p95 = 0.0f;
  bool has_flip = false;
  float lpips = 0.0f;
  float dists = 0.0f;
  bool has_perceptual = false;
  float depth_mae_m = 0.0f;
  bool has_depth = false;
  float hole_ratio_95 = 0.0f;
  bool has_alpha = false;
};

struct EvalHistoryPoint {
  float iter = 0.0f;
  float psnr = 0.0f;
  float ssim = 0.0f;
  float l1 = 0.0f;
  float flip_mean = 0.0f;
  float flip_p95 = 0.0f;
  bool has_flip = false;
  float lpips = 0.0f;
  float dists = 0.0f;
  bool has_perceptual = false;
  float depth_mae_m = 0.0f;
  bool has_depth = false;
  float hole_ratio_95 = 0.0f;
  bool has_alpha = false;
};

struct ScenePolicySummary {
  bool has_bundle = false;
  bool has_masks = false;
  bool has_depths = false;
  bool has_normals = false;
  bool has_supervision_pack = false;
  bool has_rolling_shutter = false;
  bool locked_closed_black = false;
  bool cropbox_enabled = false;
  float cropbox_size[3] = {0.0f, 0.0f, 0.0f};
  int64_t initial_points = 0;
};

struct ExportStatus {
  bool active = false;
  float progress = 0.0f;
  std::string label;
  std::string last_message;
  std::filesystem::path last_path;
  bool last_error = false;
};

struct LoadingStatus {
  bool active = false;
  std::string title;
  std::string stage;
};

struct LoadCompletion {
  bool completed = false;
  bool success = false;
  bool is_dataset = false;
  bool has_splats = false;
  bool has_point_cloud = false;
  bool params_updated = false;
  bool config_auto_loaded = false;
  std::filesystem::path path;
  std::string error;
};

struct ModelSummary {
  int64_t splat_count = 0;
  int sh_degree = 0;
  int sb_lobes = 0;
  bool is_point_cloud = false;
  bool has_skybox = false;
  bool has_appearance = false;
  std::string source_name;
};

struct ExportRequest {
  ExportFormat format = ExportFormat::PLY;
  std::filesystem::path path;
  bool strip_sb = true;
  bool include_background = true;
};

struct TrainingLaunchOptions {
  std::filesystem::path output_dir;
  RunPersistenceOptions persistence{};
  std::filesystem::path resume_checkpoint_path;
  bool append_log = false;
  bool clean_existing_before_start = false;
};

struct RunCompletionSummary {
  bool completed = false;
  SessionState end_state = SessionState::Idle;
  int final_iter = 0;
  int total_iters = 0;
  std::filesystem::path output_dir;
  std::filesystem::path checkpoint_path;
  std::filesystem::path eval_summary_path;
  std::vector<std::filesystem::path> exported_files;
  std::vector<std::string> warnings;
};

struct TrainingStats {
  SessionState state = SessionState::Idle;
  int session_start_iter = 0;
  int iteration = 0;
  int total_iterations = 0;
  float loss = 0.0f;
  int64_t splat_count = 0;
  double elapsed_seconds = 0.0;
  double recent_iters_per_sec = 0.0;
  std::string last_error;
  std::string finalizing_stage;
  bool has_skybox = false;
  bool has_appearance = false;
  bool eval_enabled = true;
  int eval_interval = 5000;
  bool is_evaluating = false;
  bool is_roi_cropped = false;
  std::optional<EvalResultSummary> last_eval;
};

struct TrainingPerfSnapshot {
  bool has_trainer = false;
  TrainerMemoryBreakdown trainer_mem{};
  size_t prefetcher_gpu_bytes = 0;
  size_t prefetcher_ram_cache_bytes = 0;
  StepTimingBreakdown gpu_timing{};
  double wall_step_ms = 0.0;
  double prefetch_wait_ms = 0.0;
};

struct ManualEvalCompletion {
  bool completed = false;
  bool cancelled = false;
  bool success = false;
  int iter = 0;
  double elapsed_sec = 0.0;
  std::optional<EvalResultSummary> summary;
  std::string error;
};

bool shouldRunPeriodicEval(bool enable_eval,
                           int eval_interval,
                           int completed_iter,
                           int total_iters,
                           size_t eval_view_count) noexcept;

struct TrainingTimingMetrics {
  double avg_ips = 0.0;
  double effective_ips = 0.0;
  std::optional<double> eta_seconds;
};

TrainingTimingMetrics computeTrainingTiming(const TrainingStats& stats) noexcept;

class TrainingClockTracker {
 public:
  void reset(int start_iter = 0) noexcept;
  void start(double now_sec) noexcept;
  void pause(double now_sec) noexcept;
  double elapsedSeconds(double now_sec) const noexcept;
  int sessionStartIter() const noexcept { return session_start_iter_; }
  double recentItersPerSec() const noexcept { return recent_iters_per_sec_; }
  void sampleProgress(double now_sec, int current_iter, bool actively_stepping);

 private:
  double accum_sec_ = 0.0;
  bool clock_running_ = false;
  double run_start_sec_ = 0.0;
  int session_start_iter_ = 0;
  double recent_iters_per_sec_ = 0.0;
  bool prev_stepping_ = false;
  std::deque<std::pair<double, int>> speed_samples_;
};

class TrainingSession {
 public:
  TrainingSession() = default;
  ~TrainingSession();

  TrainingSession(const TrainingSession&) = delete;
  TrainingSession& operator=(const TrainingSession&) = delete;

  bool initializeRuntime(std::string& error_out);
  void shutdown();

  bool loadConfigJson(const std::filesystem::path& path, std::string& error_out);
  bool saveConfigJson(const std::filesystem::path& path, std::string& error_out) const;
  void setLoadedConfigPath(const std::filesystem::path& path) { loaded_config_path_ = path; }

  bool startLoadDatasetAsync(const std::filesystem::path& dir,
                             std::string& error_out,
                             bool auto_load_config = true);
  bool startLoadStandaloneFileAsync(const std::filesystem::path& file, std::string& error_out);
  LoadCompletion consumeCompletedLoad();
  LoadingStatus loadingStatus() const;
  bool isLoading() const;
  bool isExporting() const;
  bool isTraining() const noexcept;
  bool isEvaluating() const noexcept {
    return eval_in_progress_.load(std::memory_order_acquire);
  }
  bool hasUnexportedResult() const noexcept {
    return has_unexported_result_.load(std::memory_order_acquire);
  }
  bool needsDatasetReload() const noexcept;

  static bool validateResumeIterations(int checkpoint_iter, int target_iterations, std::string& error_out);
  Status restoreConfigFromCheckpointHeader(const CheckpointHeaderInfo& info);

  bool startTraining(std::string& error_out);
  bool startTraining(const TrainingLaunchOptions& launch, std::string& error_out);
  void pauseTraining();
  void stopTraining();
  bool resetTraining(std::string& error_out);
  RunCompletionSummary consumeRunCompletion();

  bool startManualEval(bool save_summary_json, std::string& error_out);
  void cancelManualEval() noexcept;
  int manualEvalViewCount() const noexcept;
  bool manualEvalIsEvalAll() const noexcept;
  bool isModelRoiCropped() const noexcept;
  void applyInitialSkipEvalPreference() noexcept;
  ManualEvalCompletion consumeManualEvalCompletion();
  TrainingPerfSnapshot perfSnapshot() const;

  void pollUpdates(double dt_seconds);

  bool hasRenderableContent() const noexcept;
  bool hasSplats() const noexcept;
  bool hasPointCloud() const noexcept { return !points_xyz_.empty(); }
  bool hasStandaloneFile() const noexcept { return !standalone_path_.empty(); }
  bool hasTrainer() const noexcept { return has_trainer_.load(std::memory_order_acquire); }

  std::shared_mutex& modelMutex() noexcept { return model_mutex_; }
  Trainer* trainerPtr() noexcept { return trainer_.get(); }
  const Trainer* trainerPtr() const noexcept { return trainer_.get(); }
  GaussianModel* standaloneSplatPtr() noexcept { return standalone_model_.get(); }
  const GaussianModel* standaloneSplatPtr() const noexcept { return standalone_model_.get(); }
  const SkyboxSH* standaloneSkyboxPtr() const noexcept { return standalone_skybox_.get(); }

  const std::vector<CameraFrameMeta>& frames() const noexcept { return frames_; }
  const std::vector<float>& initialPointsXyz() const noexcept { return points_xyz_; }
  const std::vector<uint8_t>& initialPointsRgb() const noexcept { return points_rgb_; }
  const std::filesystem::path& supervisionPackPath() const noexcept { return supervision_pack_path_; }

  bool startExport(const ExportRequest& request, std::string& error_out);
  bool saveCheckpoint(const std::filesystem::path& path, std::string& error_out);
  ExportStatus exportStatus() const;

  TrainConfig& config() noexcept { return config_; }
  const TrainConfig& config() const noexcept { return config_; }
  const TrainConfig& policyDefaults() const noexcept { return policy_defaults_; }

  const std::filesystem::path& dataPath() const noexcept { return data_path_; }
  const std::filesystem::path& outputPath() const noexcept { return output_path_; }
  bool outputPathExplicit() const noexcept { return output_path_explicit_; }
  void setInitialCliOutputPath(const std::filesystem::path& p) {
    pending_cli_output_path_ = p;
    output_path_ = p;
    output_path_explicit_ = !p.empty();
  }
  void setOutputPath(const std::filesystem::path& p, bool is_explicit) {
    pending_cli_output_path_.clear();
    output_path_ = p;
    output_path_explicit_ = is_explicit;
  }
  std::filesystem::path lastRunOutputDir() const;
  std::filesystem::path lastSavedCheckpointPath() const;
  const std::string& outputName() const noexcept { return output_name_; }
  void setOutputName(std::string name) { output_name_ = std::move(name); }

  int trainCameraCount() const noexcept { return train_cam_count_; }
  int valCameraCount() const noexcept { return val_cam_count_; }
  void refreshCameraCounts();
  const OrientedCropBox& cropbox() const noexcept { return cropbox_; }
  bool lockedClosedBlack() const noexcept { return locked_closed_black_; }

  TrainingStats stats() const;
  ModelSummary modelSummary() const;
  const ScenePolicySummary& policySummary() const noexcept { return policy_summary_; }
  void clearError();
  std::string consumePerceptualWarning();
  const std::vector<float>& lossIters() const noexcept { return loss_iters_; }
  const std::vector<float>& lossValues() const noexcept { return loss_values_; }
  const std::vector<float>& lossEmaValues() const noexcept { return loss_ema_values_; }
  const std::vector<float>& photoLossValues() const noexcept { return photo_loss_values_; }
  const std::vector<float>& depthLossValues() const noexcept { return depth_loss_values_; }
  const std::vector<float>& normalLossValues() const noexcept { return normal_loss_values_; }
  const std::vector<float>& distortionLossValues() const noexcept { return distortion_loss_values_; }
  const std::vector<float>& regLossValues() const noexcept { return reg_loss_values_; }
  const std::vector<float>& splatCountValues() const noexcept { return splat_count_values_; }
  const std::vector<EvalHistoryPoint>& evalHistory() const noexcept { return eval_history_; }
  const std::deque<log::Entry>& logs() const noexcept { return log_lines_; }
  uint64_t totalLogCount() const noexcept { return total_log_count_; }
  void clearLogs();
  bool consumeTrainingRenderDirty() noexcept { return training_render_dirty_.exchange(false); }

  std::string sourceTitle() const;

 private:
  struct PendingLoadData {
    bool ready = false;
    bool success = false;
    bool is_dataset = false;
    std::filesystem::path source_path;
    std::string error;

    TrainConfig config;
    TrainConfig policy_config;
    OrientedCropBox cropbox{};
    bool locked_closed_black = false;
    bool has_bundle = false;
    bool has_masks = false;
    bool has_depths = false;
    bool has_normals = false;
    bool has_supervision_pack = false;
    bool has_rolling_shutter = false;
    std::filesystem::path supervision_pack_path;
    std::vector<CameraFrameMeta> frames;
    std::vector<float> points_xyz;
    std::vector<uint8_t> points_rgb;
    std::vector<float> sfm_points_xyz;
    std::unique_ptr<GaussianModel> standalone_model;
    std::unique_ptr<SkyboxSH> standalone_skybox;
    int standalone_iter = 0;
    int train_cam_count = 0;
    int val_cam_count = 0;
    bool update_config = false;
  };

  struct DatasetLoadFingerprint {
    std::filesystem::path data_path;
    int resize_factor = 2;
    int max_width = 3840;
    int test_every = 8;
    bool eval_all = false;
    bool operator==(const DatasetLoadFingerprint&) const = default;
  };

  DatasetLoadFingerprint captureFingerprint() const;
  void joinTrainWorker();
  void joinLoadWorker();
  void joinExportWorker();
  void joinEvalWorker();
  void clearLoadedScene();
  static void countCameras(const std::vector<CameraFrameMeta>& frames,
                           const TrainConfig& cfg,
                           int& out_train,
                           int& out_val);
  bool copyModelSnapshot(GaussianModel& out_model,
                         SkyboxSH& out_skybox,
                         bool& out_has_skybox,
                         std::string& error_out) const;

  bool runtime_ready_ = false;
  TrainConfig config_{};
  TrainConfig policy_defaults_{};
  OrientedCropBox cropbox_{};
  bool locked_closed_black_ = false;
  ScenePolicySummary policy_summary_{};

  std::filesystem::path data_path_;
  std::filesystem::path pending_cli_output_path_;
  std::filesystem::path output_path_;
  bool output_path_explicit_ = false;
  std::string output_name_ = "splats";
  std::filesystem::path loaded_config_path_;
  std::filesystem::path standalone_path_;
  std::filesystem::path supervision_pack_path_;

  std::vector<CameraFrameMeta> frames_;
  std::vector<float> points_xyz_;
  std::vector<uint8_t> points_rgb_;
  std::vector<float> sfm_points_xyz_;
  int train_cam_count_ = 0;
  int val_cam_count_ = 0;
  std::optional<DatasetLoadFingerprint> loaded_fingerprint_;

  mutable std::shared_mutex model_mutex_;
  std::unique_ptr<Trainer> trainer_;
  std::unique_ptr<FramePrefetcher> prefetcher_;
  std::unique_ptr<GaussianModel> standalone_model_;
  std::unique_ptr<SkyboxSH> standalone_skybox_;
  std::atomic<bool> has_splats_{false};
  std::atomic<bool> has_trainer_{false};

  std::jthread load_thread_;
  mutable std::mutex load_mutex_;
  LoadingStatus loading_status_;
  std::optional<PendingLoadData> pending_load_;

  std::jthread train_thread_;
  std::atomic<bool> stop_requested_{false};
  std::atomic<bool> pause_requested_{false};

  std::jthread export_thread_;
  mutable std::mutex export_mutex_;
  ExportStatus export_status_;
  std::atomic<bool> has_unexported_result_{false};

  std::jthread eval_thread_;
  std::atomic<bool> eval_in_progress_{false};
  std::atomic<bool> eval_cancel_requested_{false};

  mutable std::mutex state_mutex_;
  std::condition_variable pause_cv_;
  bool train_loop_paused_ = false;
  SessionState state_ = SessionState::Idle;
  int current_iter_ = 0;
  int total_iters_ = 0;
  float last_loss_ = 0.0f;
  float last_photo_loss_ = 0.0f;
  float last_depth_loss_ = 0.0f;
  float last_normal_loss_ = 0.0f;
  float last_distortion_loss_ = 0.0f;
  float last_reg_loss_ = 0.0f;
  int64_t active_splats_ = 0;
  int cached_sb_lobes_ = 0;
  bool cached_has_skybox_ = false;
  bool cached_is_point_cloud_ = false;
  std::string last_error_;
  std::string finalizing_stage_;
  std::string pending_perceptual_warning_;
  std::filesystem::path last_run_output_dir_;
  std::filesystem::path last_saved_checkpoint_path_;
  std::optional<RunCompletionSummary> pending_run_completion_;
  TrainingClockTracker clock_tracker_;
  std::optional<EvalResultSummary> last_eval_;
  std::vector<EvalHistoryPoint> pending_eval_points_;
  std::vector<EvalHistoryRecord> eval_records_;
  std::optional<ManualEvalCompletion> pending_eval_completion_;
  bool last_run_enable_eval_ = true;
  int last_run_eval_interval_ = 5000;
  double wall_step_ms_ema_ = 0.0;
  double prefetch_wait_ms_ema_ = 0.0;

  int last_recorded_iter_ = -1;
  std::vector<float> loss_iters_;
  std::vector<float> loss_values_;
  std::vector<float> loss_ema_values_;
  std::vector<float> photo_loss_values_;
  std::vector<float> depth_loss_values_;
  std::vector<float> normal_loss_values_;
  std::vector<float> distortion_loss_values_;
  std::vector<float> reg_loss_values_;
  std::vector<float> splat_count_values_;
  std::vector<EvalHistoryPoint> eval_history_;
  std::atomic<bool> training_render_dirty_{false};

  uint64_t last_log_gen_ = 0;
  uint64_t total_log_count_ = 0;
  std::deque<log::Entry> log_lines_;
  static constexpr size_t kMaxLogLines = 1500;
};

}  // namespace geosun::splat::app
