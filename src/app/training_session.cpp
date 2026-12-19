/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "app/training_session.hpp"

#include "app/runtime_context.hpp"
#include "base/cuda_check.hpp"
#include "base/platform.hpp"
#include "io/checkpoint_io.hpp"
#include "io/ply_io.hpp"
#include "io/scene_bundle.h"
#include "io/scene_policy.hpp"
#include "io/sog_io.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <format>
#include <numeric>
#include <random>
#include <utility>

namespace geosun::splat::app {
namespace {

double steadyNowSec() noexcept {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string to_lower_ascii(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return s;
}

bool clone_gpu_buffer(const GpuBuffer<float>& src, GpuBuffer<float>& dst, cudaStream_t stream) {
  dst.resize(src.size(), stream);
  if (!src.empty()) {
    if (cudaMemcpyAsync(dst.data(), src.data(), src.bytes(),
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
      return false;
    }
  }
  return true;
}

bool clone_gpu_buffer_u8(const GpuBuffer<uint8_t>& src, GpuBuffer<uint8_t>& dst, cudaStream_t stream) {
  dst.resize(src.size(), stream);
  if (!src.empty()) {
    if (cudaMemcpyAsync(dst.data(), src.data(), src.bytes(),
                        cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
      return false;
    }
  }
  return true;
}

size_t estimate_model_gpu_bytes(const GaussianModel& m) noexcept {
  return m.means.bytes() + m.quats.bytes() + m.log_scales.bytes() +
         m.logit_opacities.bytes() + m.sh0.bytes() + m.sb_lobes.bytes() +
         m.free_mask.bytes();
}

EvalHistoryRecord eval_summary_to_record(int iter, const EvalSummary& ev) {
  return EvalHistoryRecord{
      .iter = iter,
      .mean_psnr = ev.mean_psnr,
      .mean_ssim = ev.mean_ssim,
      .mean_l1 = ev.mean_l1,
      .mean_flip = ev.mean_flip,
      .mean_flip_p95 = ev.mean_flip_p95,
      .has_flip = ev.num_flip_views > 0,
      .mean_lpips = ev.mean_lpips,
      .mean_dists = ev.mean_dists,
      .has_perceptual = ev.num_perceptual_views > 0,
      .mean_depth_mae_m = ev.mean_depth_mae_m,
      .has_depth = ev.num_depth_views > 0,
      .mean_hole_ratio_95 = ev.mean_hole_ratio_95,
      .has_alpha = ev.num_alpha_views > 0,
  };
}

EvalHistoryPoint eval_record_to_point(const EvalHistoryRecord& rec) {
  return EvalHistoryPoint{
      .iter = static_cast<float>(rec.iter),
      .psnr = rec.mean_psnr,
      .ssim = rec.mean_ssim,
      .l1 = rec.mean_l1,
      .flip_mean = rec.mean_flip,
      .flip_p95 = rec.mean_flip_p95,
      .has_flip = rec.has_flip,
      .lpips = rec.mean_lpips,
      .dists = rec.mean_dists,
      .has_perceptual = rec.has_perceptual,
      .depth_mae_m = rec.mean_depth_mae_m,
      .has_depth = rec.has_depth,
      .hole_ratio_95 = rec.mean_hole_ratio_95,
      .has_alpha = rec.has_alpha,
  };
}

struct ScopedRunLogFile {
  bool attached = false;
  ~ScopedRunLogFile() {
    if (attached) {
      log::flush();
      log::close_log_file();
    }
  }
};

}  // namespace

bool shouldRunPeriodicEval(bool enable_eval,
                           int eval_interval,
                           int completed_iter,
                           int total_iters,
                           size_t eval_view_count) noexcept {
  return enable_eval && eval_interval > 0 && completed_iter > 0 &&
         completed_iter < total_iters && eval_view_count > 0 &&
         (completed_iter % eval_interval == 0);
}

TrainingSession::~TrainingSession() {
  shutdown();
}

bool TrainingSession::initializeRuntime(std::string& error_out) {
  if (runtime_ready_) return true;
  int cnt = 0;
  if (cudaGetDeviceCount(&cnt) != cudaSuccess || cnt <= 0) {
    error_out = "No CUDA GPU available";
    return false;
  }
  runtime_ready_ = true;
  return true;
}

void TrainingSession::joinTrainWorker() {
  joinEvalWorker();
  {
    std::lock_guard<std::mutex> st_lk(state_mutex_);
    stop_requested_.store(true, std::memory_order_release);
    pause_requested_.store(false, std::memory_order_release);
  }
  pause_cv_.notify_all();
  if (train_thread_.joinable()) {
    train_thread_.request_stop();
    train_thread_.join();
  }
  {
    std::lock_guard<std::mutex> st_lk(state_mutex_);
    train_loop_paused_ = false;
  }
  pause_cv_.notify_all();
}

void TrainingSession::joinLoadWorker() {
  if (load_thread_.joinable()) {
    load_thread_.request_stop();
    load_thread_.join();
  }
}

void TrainingSession::joinExportWorker() {
  if (export_thread_.joinable()) {
    export_thread_.request_stop();
    export_thread_.join();
  }
}

void TrainingSession::joinEvalWorker() {
  eval_cancel_requested_.store(true, std::memory_order_release);
  if (eval_thread_.joinable()) {
    eval_thread_.request_stop();
    eval_thread_.join();
  }
  eval_in_progress_.store(false, std::memory_order_release);
  eval_cancel_requested_.store(false, std::memory_order_release);
  pause_cv_.notify_all();
}

void TrainingSession::clearLoadedScene() {
  joinEvalWorker();
  joinTrainWorker();
  joinExportWorker();
  {
    std::unique_lock<std::shared_mutex> lk(model_mutex_);
    if (prefetcher_) {
      prefetcher_->close();
      prefetcher_.reset();
    }
    trainer_.reset();
    standalone_model_.reset();
    standalone_skybox_.reset();
  }
  has_trainer_.store(false, std::memory_order_release);
  has_splats_.store(false, std::memory_order_release);
  has_unexported_result_.store(false, std::memory_order_release);
  policy_defaults_ = TrainConfig{};
  data_path_.clear();
  output_path_.clear();
  output_path_explicit_ = false;
  output_name_ = "splats";
  standalone_path_.clear();
  supervision_pack_path_.clear();
  frames_.clear();
  points_xyz_.clear();
  points_rgb_.clear();
  sfm_points_xyz_.clear();
  cropbox_ = OrientedCropBox{};
  locked_closed_black_ = false;
  policy_summary_ = ScenePolicySummary{};
  loaded_fingerprint_.reset();
  train_cam_count_ = 0;
  val_cam_count_ = 0;
  loss_iters_.clear();
  loss_values_.clear();
  loss_ema_values_.clear();
  photo_loss_values_.clear();
  depth_loss_values_.clear();
  normal_loss_values_.clear();
  distortion_loss_values_.clear();
  reg_loss_values_.clear();
  splat_count_values_.clear();
  eval_history_.clear();
  last_recorded_iter_ = -1;
  {
    std::lock_guard<std::mutex> st_lk(state_mutex_);
    current_iter_ = 0;
    total_iters_ = 0;
    last_loss_ = 0.0f;
    last_photo_loss_ = 0.0f;
    last_depth_loss_ = 0.0f;
    last_normal_loss_ = 0.0f;
    last_distortion_loss_ = 0.0f;
    last_reg_loss_ = 0.0f;
    active_splats_ = 0;
    cached_sb_lobes_ = 0;
    cached_has_skybox_ = false;
    cached_is_point_cloud_ = false;
    clock_tracker_.reset(0);
    last_eval_.reset();
    pending_eval_points_.clear();
    eval_records_.clear();
    pending_eval_completion_.reset();
    last_run_enable_eval_ = true;
    last_run_eval_interval_ = 5000;
    wall_step_ms_ema_ = 0.0;
    prefetch_wait_ms_ema_ = 0.0;
    last_error_.clear();
    finalizing_stage_.clear();
    pending_perceptual_warning_.clear();
    last_run_output_dir_.clear();
    last_saved_checkpoint_path_.clear();
    pending_run_completion_.reset();
  }
}

void TrainingSession::shutdown() {
  joinLoadWorker();
  joinEvalWorker();
  joinTrainWorker();
  joinExportWorker();
  clearLoadedScene();
}

void TrainingSession::countCameras(const std::vector<CameraFrameMeta>& frames,
                                   const TrainConfig& cfg,
                                   int& out_train,
                                   int& out_val) {
  out_train = 0;
  out_val = 0;
  const std::vector<uint8_t> is_eval =
      compute_eval_split_mask(frames, cfg.test_every, cfg.eval_all);
  for (uint8_t ev : is_eval) {
    if (ev) ++out_val;
    else ++out_train;
  }
}

void TrainingSession::refreshCameraCounts() {
  if (frames_.empty()) {
    train_cam_count_ = 0;
    val_cam_count_ = 0;
    return;
  }
  countCameras(frames_, config_, train_cam_count_, val_cam_count_);
}

TrainingSession::DatasetLoadFingerprint TrainingSession::captureFingerprint() const {
  return DatasetLoadFingerprint{
      .data_path = data_path_,
      .resize_factor = config_.resize_factor,
      .max_width = config_.max_width,
      .test_every = config_.test_every,
      .eval_all = config_.eval_all,
  };
}

bool TrainingSession::loadConfigJson(const std::filesystem::path& path, std::string& error_out) {
  auto res = load_train_config_file(path, config_);
  if (!res) {
    error_out = res.error();
    log::error("Failed to load config '{}': {}", path_to_utf8(path), error_out);
    return false;
  }
  config_ = *res;
  if (policy_summary_.has_bundle) {
    if (!policy_summary_.has_masks) config_.use_mask = false;
    if (!policy_summary_.has_depths) config_.use_depth_loss = false;
    if (!policy_summary_.has_normals) config_.use_normal_loss = false;
    if (!cropbox_.enabled) config_.crop_to_cropbox = false;
  }
  if (locked_closed_black_) {
    config_.use_skybox = false;
  }
  loaded_config_path_ = path;
  log::info("Loaded training config: {}", path_to_utf8(path));
  return true;
}

bool TrainingSession::saveConfigJson(const std::filesystem::path& path, std::string& error_out) const {
  if (auto st = save_train_config_file(path, config_); !st) {
    error_out = st.error();
    return false;
  }
  log::info("Saved training config: {}", path_to_utf8(path));
  return true;
}

bool TrainingSession::startLoadDatasetAsync(const std::filesystem::path& dir,
                                            std::string& error_out,
                                            bool auto_load_config) {
  if (dir.empty()) {
    error_out = "Dataset path is empty";
    return false;
  }
  if (isLoading()) {
    error_out = "Another load is already in progress";
    return false;
  }
  if (isTraining()) {
    error_out = "Stop active training before loading another dataset";
    return false;
  }
  if (isExporting()) {
    error_out = "Wait for active export to finish before loading another dataset";
    return false;
  }
  if (isEvaluating()) {
    error_out = "Wait for active evaluation to finish or cancel it before loading another dataset";
    return false;
  }

  joinLoadWorker();
  clearLoadedScene();

  const TrainConfig base_cfg = auto_load_config ? TrainConfig{} : config_;
  const std::filesystem::path cfg_override_path = auto_load_config ? std::filesystem::path{} : loaded_config_path_;

  {
    std::lock_guard<std::mutex> lk(load_mutex_);
    loading_status_ = LoadingStatus{true, "正在加载数据集...", path_to_utf8(dir)};
    pending_load_.reset();
  }
  {
    std::lock_guard<std::mutex> st_lk(state_mutex_);
    state_ = SessionState::Loading;
    last_error_.clear();
    pending_perceptual_warning_.clear();
  }

  load_thread_ = std::jthread([this, dir, cfg_override_path, base_cfg, auto_load_config](std::stop_token) {
    PendingLoadData res;
    res.ready = true;
    res.is_dataset = true;
    res.source_path = dir;
    res.update_config = true;

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
      total_b = size_t{16} << 30;
      free_b = total_b;
    }

    CliConfigOverrides ov;
    if (!auto_load_config && cfg_override_path.empty()) {
      ov.iterations = base_cfg.iterations;
      ov.max_cap = base_cfg.max_cap;
      ov.resize_factor = base_cfg.resize_factor;
      ov.eval_all = base_cfg.eval_all;
    }

    auto loaded = load_scene_bundle_and_dataset(
        dir, cfg_override_path, ov, total_b, free_b);
    if (!loaded) {
      res.success = false;
      res.error = loaded.error();
    } else {
      res.success = true;
      res.config = loaded->config;
      res.policy_config = loaded->policy_config;
      res.cropbox = loaded->cropbox;
      res.locked_closed_black = loaded->locked_closed_black;
      res.has_bundle = loaded->has_bundle;
      res.has_masks = loaded->has_masks;
      res.has_depths = loaded->has_depths;
      res.has_normals = loaded->has_normals;
      res.has_supervision_pack = loaded->has_supervision_pack;
      res.has_rolling_shutter = loaded->has_rolling_shutter;
      res.supervision_pack_path = loaded->supervision_pack_path;
      res.frames = std::move(loaded->dataset.frames);
      res.points_xyz = std::move(loaded->dataset.points_xyz);
      res.points_rgb = std::move(loaded->dataset.points_rgb);
      res.sfm_points_xyz = std::move(loaded->dataset.sfm_points_xyz);
      countCameras(res.frames, res.config, res.train_cam_count, res.val_cam_count);
    }

    std::lock_guard<std::mutex> lk(load_mutex_);
    loading_status_.active = false;
    pending_load_ = std::move(res);
  });
  return true;
}

bool TrainingSession::startLoadStandaloneFileAsync(const std::filesystem::path& file,
                                                   std::string& error_out) {
  if (file.empty()) {
    error_out = "File path is empty";
    return false;
  }
  const std::string ext_check = to_lower_ascii(path_to_utf8(file.extension()));
  if (ext_check != ".ply" && ext_check != ".sog" &&
      ext_check != ".gsckpt" && ext_check != ".resume") {
    error_out = "不支持的文件格式（仅支持 .ply / .sog / .gsckpt / .resume）";
    return false;
  }
  if (isLoading()) {
    error_out = "Another load is already in progress";
    return false;
  }
  if (isTraining()) {
    error_out = "Stop active training before opening a file";
    return false;
  }
  if (isExporting()) {
    error_out = "Wait for active export to finish before opening a file";
    return false;
  }
  if (isEvaluating()) {
    error_out = "Wait for active evaluation to finish or cancel it before opening a file";
    return false;
  }

  joinLoadWorker();
  clearLoadedScene();

  {
    std::lock_guard<std::mutex> lk(load_mutex_);
    loading_status_ = LoadingStatus{true, "正在加载模型文件...", path_to_utf8(file)};
    pending_load_.reset();
  }
  {
    std::lock_guard<std::mutex> st_lk(state_mutex_);
    state_ = SessionState::Loading;
    last_error_.clear();
    pending_perceptual_warning_.clear();
  }

  load_thread_ = std::jthread([this, file](std::stop_token) {
    PendingLoadData res;
    res.ready = true;
    res.is_dataset = false;
    res.source_path = file;

    const std::string ext = to_lower_ascii(path_to_utf8(file.extension()));
    if (ext == ".gsckpt" || ext == ".resume") {
      auto ckpt = load_checkpoint(file);
      if (!ckpt) {
        res.error = ckpt.error();
      } else {
        res.success = true;
        res.config = ckpt->config;
        res.cropbox = ckpt->cropbox;
        res.locked_closed_black = ckpt->skybox.locked_closed_black;
        res.standalone_iter = ckpt->iteration;
        res.standalone_model = std::make_unique<GaussianModel>(std::move(ckpt->model));
        res.standalone_skybox = std::make_unique<SkyboxSH>(std::move(ckpt->skybox));
        res.update_config = true;
      }
    } else if (ext == ".sog") {
      auto mdl = std::make_unique<GaussianModel>();
      if (auto st = read_sog(file, *mdl, 0); !st) {
        res.error = st.error();
      } else {
        res.success = true;
        res.standalone_model = std::move(mdl);
      }
    } else {
      auto mdl = std::make_unique<GaussianModel>();
      if (auto st = read_splat_ply(file, *mdl, 0); !st) {
        res.error = st.error();
      } else {
        res.success = true;
        res.standalone_model = std::move(mdl);
      }
    }

    std::lock_guard<std::mutex> lk(load_mutex_);
    loading_status_.active = false;
    pending_load_ = std::move(res);
  });
  return true;
}

LoadCompletion TrainingSession::consumeCompletedLoad() {
  LoadCompletion out;
  std::optional<PendingLoadData> done;
  {
    std::lock_guard<std::mutex> lk(load_mutex_);
    if (!pending_load_ || !pending_load_->ready) return out;
    done = std::move(pending_load_);
    pending_load_.reset();
  }

  out.completed = true;
  out.success = done->success;
  out.is_dataset = done->is_dataset;
  out.path = done->source_path;

  if (!done->success) {
    pending_cli_output_path_.clear();
    out.error = done->error;
    std::lock_guard<std::mutex> st_lk(state_mutex_);
    state_ = SessionState::Failed;
    last_error_ = done->error;
    return out;
  }

  if (done->update_config) {
    config_ = done->config;
    out.params_updated = true;
  }
  cropbox_ = done->cropbox;
  locked_closed_black_ = done->locked_closed_black;

  if (done->is_dataset) {
    data_path_ = done->source_path;
    output_name_ = sanitize_output_stem(path_to_utf8(data_path_.filename()));
    if (!pending_cli_output_path_.empty()) {
      output_path_ = std::exchange(pending_cli_output_path_, {});
      output_path_explicit_ = true;
    } else {
      output_path_ = data_path_ / "output";
      output_path_explicit_ = false;
    }
    policy_defaults_ = done->policy_config;
    supervision_pack_path_ = done->supervision_pack_path;
    frames_ = std::move(done->frames);
    points_xyz_ = std::move(done->points_xyz);
    points_rgb_ = std::move(done->points_rgb);
    sfm_points_xyz_ = std::move(done->sfm_points_xyz);
    train_cam_count_ = done->train_cam_count;
    val_cam_count_ = done->val_cam_count;
    policy_summary_ = ScenePolicySummary{
        .has_bundle = done->has_bundle,
        .has_masks = done->has_masks,
        .has_depths = done->has_depths,
        .has_normals = done->has_normals,
        .has_supervision_pack = done->has_supervision_pack,
        .has_rolling_shutter = done->has_rolling_shutter,
        .locked_closed_black = done->locked_closed_black,
        .cropbox_enabled = cropbox_.enabled,
        .cropbox_size = {
            cropbox_.half_extent[0] * 2.0f,
            cropbox_.half_extent[1] * 2.0f,
            cropbox_.half_extent[2] * 2.0f,
        },
        .initial_points = static_cast<int64_t>(points_xyz_.size() / 3),
    };
    loaded_fingerprint_ = captureFingerprint();

    has_trainer_.store(false, std::memory_order_release);
    has_splats_.store(false, std::memory_order_release);
    {
      std::lock_guard<std::mutex> st_lk(state_mutex_);
      state_ = SessionState::DatasetReady;
      total_iters_ = config_.iterations;
      active_splats_ = static_cast<int64_t>(points_xyz_.size() / 3);
      cached_sb_lobes_ = 0;
      cached_has_skybox_ = false;
      cached_is_point_cloud_ = !points_xyz_.empty();
    }
    out.has_point_cloud = !points_xyz_.empty();
    log::info("Loaded dataset '{}': {} frames ({} train / {} val), {} initial points",
              path_to_utf8(data_path_), frames_.size(), train_cam_count_, val_cam_count_,
              points_xyz_.size() / 3);
  } else {
    standalone_path_ = done->source_path;
    {
      std::unique_lock<std::shared_mutex> mlk(model_mutex_);
      standalone_model_ = std::move(done->standalone_model);
      standalone_skybox_ = std::move(done->standalone_skybox);
    }
    const int64_t splat_cnt = standalone_model_ ? static_cast<int64_t>(standalone_model_->count()) : 0;
    const int sb_lobes = standalone_model_ ? standalone_model_->num_sb_lobes : 0;
    const bool has_sky = standalone_skybox_ && !standalone_skybox_->locked_closed_black;
    has_trainer_.store(false, std::memory_order_release);
    has_splats_.store(splat_cnt > 0, std::memory_order_release);
    {
      std::lock_guard<std::mutex> st_lk(state_mutex_);
      state_ = SessionState::StandaloneReady;
      current_iter_ = done->standalone_iter;
      active_splats_ = splat_cnt;
      cached_sb_lobes_ = sb_lobes;
      cached_has_skybox_ = has_sky;
      cached_is_point_cloud_ = false;
    }
    out.has_splats = (splat_cnt > 0);
    log::info("Loaded standalone model '{}': {} gaussians",
              path_to_utf8(standalone_path_), splat_cnt);
  }

  return out;
}

LoadingStatus TrainingSession::loadingStatus() const {
  std::lock_guard<std::mutex> lk(load_mutex_);
  return loading_status_;
}

bool TrainingSession::isLoading() const {
  std::lock_guard<std::mutex> lk(load_mutex_);
  return loading_status_.active;
}

bool TrainingSession::isExporting() const {
  std::lock_guard<std::mutex> lk(export_mutex_);
  return export_status_.active;
}

bool TrainingSession::isTraining() const noexcept {
  std::lock_guard<std::mutex> lk(state_mutex_);
  return state_ == SessionState::Training || state_ == SessionState::Paused;
}

bool TrainingSession::needsDatasetReload() const noexcept {
  if (!loaded_fingerprint_.has_value()) return false;
  return captureFingerprint() != *loaded_fingerprint_;
}

bool TrainingSession::validateResumeIterations(
    int checkpoint_iter, int target_iterations, std::string& error_out) {
  if (checkpoint_iter < 0) {
    error_out = "检查点迭代步数无效";
    return false;
  }
  if (target_iterations <= checkpoint_iter) {
    error_out = std::format(
        "目标总步数 ({}) 必须大于检查点当前步数 ({}) 才能继续训练",
        target_iterations, checkpoint_iter);
    return false;
  }
  return true;
}

Status TrainingSession::restoreConfigFromCheckpointHeader(const CheckpointHeaderInfo& info) {
  TrainConfig restored = info.config;
  restored.sb_lobes = std::max(0, info.num_sb_lobes);
  if (policy_summary_.has_bundle) {
    if (!policy_summary_.has_masks) restored.use_mask = false;
    if (!policy_summary_.has_depths) restored.use_depth_loss = false;
    if (!policy_summary_.has_normals) restored.use_normal_loss = false;
    if (!info.cropbox.enabled) restored.crop_to_cropbox = false;
  }
  if (locked_closed_black_) {
    restored.use_skybox = false;
  }
  if (auto st = validate_train_config(restored); !st) {
    return make_error("检查点配置校验失败: " + st.error());
  }
  config_ = restored;
  refreshCameraCounts();
  return {};
}

bool TrainingSession::startTraining(std::string& error_out) {
  TrainingLaunchOptions launch{};
  launch.output_dir = !output_path_.empty() ? output_path_ : (data_path_ / "output");
  return startTraining(launch, error_out);
}

bool TrainingSession::startTraining(const TrainingLaunchOptions& launch, std::string& error_out) {
  if (isLoading()) {
    error_out = "Dataset load still in progress";
    return false;
  }
  if (isTraining()) {
    error_out = "Training is already running";
    return false;
  }
  if (isExporting()) {
    error_out = "Wait for active export to finish before starting training";
    return false;
  }
  if (isEvaluating()) {
    error_out = "正在执行手动评估，请等待或取消评估后再开始训练";
    return false;
  }
  if (frames_.empty() || points_xyz_.empty()) {
    error_out = "No dataset loaded";
    return false;
  }
  if (launch.output_dir.empty()) {
    error_out = "输出目录不能为空，请先选择保存路径";
    return false;
  }

  std::optional<CheckpointHeaderInfo> prechecked_ckpt;
  if (!launch.resume_checkpoint_path.empty()) {
    auto info_res = peek_checkpoint_info(launch.resume_checkpoint_path);
    if (!info_res) {
      error_out = "无法读取续训检查点: " + info_res.error();
      return false;
    }
    if (!validateResumeIterations(info_res->iteration, config_.iterations, error_out)) {
      return false;
    }
    config_.sb_lobes = std::max(0, info_res->num_sb_lobes);
    prechecked_ckpt = std::move(*info_res);
  }

  if (auto st = validate_train_config(config_); !st) {
    error_out = st.error();
    return false;
  }

  std::error_code dir_ec;
  std::filesystem::create_directories(launch.output_dir, dir_ec);
  if (dir_ec) {
    error_out = "无法创建输出目录: " + path_to_utf8(launch.output_dir);
    return false;
  }

  if (launch.clean_existing_before_start) {
    if (auto clean_st = clean_run_artifacts_for_overwrite(
            launch.output_dir, output_name_, launch.resume_checkpoint_path);
        !clean_st) {
      error_out = "清理旧产物失败: " + clean_st.error();
      return false;
    }
  }

  joinTrainWorker();

  output_path_ = launch.output_dir;
  output_path_explicit_ = true;
  pending_cli_output_path_.clear();

  const TrainConfig cfg_snap = config_;
  const OrientedCropBox cropbox_snap = cropbox_;
  const std::vector<CameraFrameMeta> frames_snap = frames_;
  const std::vector<float> pts_xyz_snap = points_xyz_;
  const std::vector<uint8_t> pts_rgb_snap = points_rgb_;
  const std::vector<float> sfm_xyz_snap = sfm_points_xyz_;
  const std::filesystem::path pack_path_snap = supervision_pack_path_;
  const bool locked_black_snap = locked_closed_black_;
  const ScenePolicySummary policy_snap = policy_summary_;
  const std::filesystem::path out_dir_snap = launch.output_dir;
  const std::string output_stem_snap = sanitize_output_stem(output_name_);
  const RunPersistenceOptions persist_snap = launch.persistence;
  const std::filesystem::path resume_path_snap = launch.resume_checkpoint_path;
  const bool append_log_snap = launch.append_log;
  const int64_t initial_pts_count = prechecked_ckpt
                                        ? static_cast<int64_t>(prechecked_ckpt->splat_count)
                                        : static_cast<int64_t>(pts_xyz_snap.size() / 3);
  const int initial_iter = prechecked_ckpt ? prechecked_ckpt->iteration : 0;

  countCameras(frames_snap, cfg_snap, train_cam_count_, val_cam_count_);
  loaded_fingerprint_ = captureFingerprint();
  loss_iters_.clear();
  loss_values_.clear();
  loss_ema_values_.clear();
  photo_loss_values_.clear();
  depth_loss_values_.clear();
  normal_loss_values_.clear();
  distortion_loss_values_.clear();
  reg_loss_values_.clear();
  splat_count_values_.clear();
  eval_history_.clear();
  last_recorded_iter_ = initial_iter - 1;
  stop_requested_.store(false, std::memory_order_release);
  pause_requested_.store(false, std::memory_order_release);
  has_trainer_.store(false, std::memory_order_release);
  has_unexported_result_.store(false, std::memory_order_release);

  {
    std::lock_guard<std::mutex> lk(load_mutex_);
    loading_status_ = LoadingStatus{
        true,
        resume_path_snap.empty() ? "正在初始化训练..." : "正在从检查点恢复训练...",
        path_to_utf8(out_dir_snap)};
  }
  {
    std::lock_guard<std::mutex> st_lk(state_mutex_);
    state_ = SessionState::Training;
    current_iter_ = initial_iter;
    total_iters_ = cfg_snap.iterations;
    last_loss_ = 0.0f;
    last_photo_loss_ = 0.0f;
    last_depth_loss_ = 0.0f;
    last_normal_loss_ = 0.0f;
    last_distortion_loss_ = 0.0f;
    last_reg_loss_ = 0.0f;
    active_splats_ = initial_pts_count;
    cached_sb_lobes_ = cfg_snap.sb_lobes;
    cached_has_skybox_ = cfg_snap.use_skybox && !locked_black_snap;
    cached_is_point_cloud_ = (resume_path_snap.empty() && initial_pts_count > 0);
    clock_tracker_.reset(initial_iter);
    last_eval_.reset();
    pending_eval_points_.clear();
    eval_records_.clear();
    pending_eval_completion_.reset();
    last_run_enable_eval_ = persist_snap.enable_eval;
    last_run_eval_interval_ = std::max(0, persist_snap.eval_interval);
    wall_step_ms_ema_ = 0.0;
    prefetch_wait_ms_ema_ = 0.0;
    last_error_.clear();
    finalizing_stage_.clear();
    pending_perceptual_warning_.clear();
    last_run_output_dir_ = out_dir_snap;
    last_saved_checkpoint_path_.clear();
    pending_run_completion_.reset();
  }

  const int val_cam_snap = val_cam_count_;
  {
    std::lock_guard<std::mutex> st_lk(state_mutex_);
    train_loop_paused_ = false;
  }

  train_thread_ = std::jthread(
      [this, cfg_snap, cropbox_snap, frames_snap, pts_xyz_snap, pts_rgb_snap, sfm_xyz_snap,
       pack_path_snap, locked_black_snap, policy_snap, out_dir_snap, output_stem_snap,
       persist_snap, resume_path_snap, append_log_snap, val_cam_snap](std::stop_token st) {
        ScopedRunLogFile run_log_guard{};
        std::vector<std::string> run_warnings;

        auto set_finalizing = [&](std::string stage) {
          std::lock_guard<std::mutex> st_lk(state_mutex_);
          finalizing_stage_ = std::move(stage);
        };

        auto fail_init = [&](const std::string& msg) {
          {
            std::lock_guard<std::mutex> lk(load_mutex_);
            loading_status_.active = false;
          }
          {
            std::lock_guard<std::mutex> st_lk(state_mutex_);
            train_loop_paused_ = false;
            finalizing_stage_.clear();
            state_ = SessionState::Failed;
            last_error_ = msg;
          }
          pause_cv_.notify_all();
          log::error("Training initialization failed: {}", msg);
        };

        try {
          if (persist_snap.save_log_and_config) {
            std::string log_err;
            if (log::set_log_file(out_dir_snap / "train.log", !append_log_snap, &log_err)) {
              run_log_guard.attached = true;
            } else {
              log::warn("Failed to attach run log file: {}", log_err);
              run_warnings.push_back("日志落盘初始化失败: " + log_err);
            }
          }

          TrainConfig run_cfg = cfg_snap;
          OrientedCropBox run_cropbox = cropbox_snap;
          bool run_locked_black = locked_black_snap;

          std::optional<CheckpointData> resume_ckpt;
          GaussianModel init_model;
          if (!resume_path_snap.empty()) {
            auto ckpt_res = load_checkpoint(resume_path_snap);
            if (!ckpt_res) {
              fail_init("加载检查点失败: " + ckpt_res.error());
              return;
            }
            if (ckpt_res->model.empty()) {
              fail_init("检查点不包含有效高斯基元");
              return;
            }
            std::string iter_err;
            if (!validateResumeIterations(ckpt_res->iteration, run_cfg.iterations, iter_err)) {
              fail_init(iter_err);
              return;
            }
            run_cfg.sb_lobes = std::max(0, ckpt_res->model.num_sb_lobes);
            run_cropbox = ckpt_res->cropbox;
            run_locked_black = ckpt_res->skybox.locked_closed_black;
            if (policy_snap.has_bundle) {
              if (!policy_snap.has_masks) run_cfg.use_mask = false;
              if (!policy_snap.has_depths) run_cfg.use_depth_loss = false;
              if (!policy_snap.has_normals) run_cfg.use_normal_loss = false;
            }
            if (!run_cropbox.enabled) {
              run_cfg.crop_to_cropbox = false;
            }
            if (run_locked_black) {
              run_cfg.use_skybox = false;
            }
            if (auto cfg_st = validate_train_config(run_cfg); !cfg_st) {
              fail_init("续训配置校验失败: " + cfg_st.error());
              return;
            }
            init_model = std::move(ckpt_res->model);
            resume_ckpt = std::move(*ckpt_res);
          } else {
            init_model.init_from_points(pts_xyz_snap, pts_rgb_snap, run_cfg.sb_lobes, 0.25f);
          }

          auto pf = std::make_unique<FramePrefetcher>();
          PrefetcherOptions pf_opts{};
          pf_opts.resize_factor = run_cfg.resize_factor;
          pf_opts.max_width = run_cfg.max_width;
          std::string pf_err;
          if (!pf->init(frames_snap, pack_path_snap, pf_opts, pf_err)) {
            fail_init(pf_err);
            return;
          }

          if (stop_requested_.load(std::memory_order_acquire) || st.stop_requested()) {
            pf->close();
            {
              std::lock_guard<std::mutex> lk(load_mutex_);
              loading_status_.active = false;
            }
            {
              std::lock_guard<std::mutex> st_lk(state_mutex_);
              train_loop_paused_ = false;
              state_ = SessionState::Stopped;
            }
            pause_cv_.notify_all();
            return;
          }

          auto tr = std::make_unique<Trainer>();
          const std::vector<float>* ref_las_xyz =
              resume_ckpt.has_value() ? &pts_xyz_snap : nullptr;
          const std::vector<float>* sfm_anchor_xyz =
              !sfm_xyz_snap.empty() ? &sfm_xyz_snap : &pts_xyz_snap;
          if (auto init_st = tr->init(
                  run_cfg, run_cropbox, frames_snap, std::move(init_model),
                  run_locked_black, nullptr, ref_las_xyz, pack_path_snap, sfm_anchor_xyz);
              !init_st) {
            pf->close();
            fail_init(init_st.error());
            return;
          }

          int start_iter = 0;
          if (resume_ckpt.has_value()) {
            if (auto res_st = tr->restore_from_checkpoint(*resume_ckpt); !res_st) {
              pf->close();
              fail_init("恢复检查点状态失败: " + res_st.error());
              return;
            }
            start_iter = tr->start_iteration();
            log::info("Resuming GUI training from '{}': iter {}/{}, {} splats, optimizer={}, appearance={}",
                      path_to_utf8(resume_path_snap), start_iter, run_cfg.iterations,
                      tr->model().active_count(),
                      resume_ckpt->has_optimizer_state ? "restored" : "fresh",
                      resume_ckpt->has_appearance_state ? "restored" : "fresh");
            resume_ckpt.reset();
          }

          if (persist_snap.save_log_and_config) {
            if (auto cfg_save = save_train_config_file(out_dir_snap / "train_config.json", run_cfg);
                !cfg_save) {
              log::warn("Failed writing train_config.json: {}", cfg_save.error());
              run_warnings.push_back("保存参数快照失败: " + cfg_save.error());
            }
          }
          log::info("GUI training started -> output='{}' (views={}, eval_mode={}, eval_every={}, eval_interval={}, iters={}, max_cap={}, resize={}x, skybox={}, cropbox={})",
                    path_to_utf8(out_dir_snap), frames_snap.size(),
                    !persist_snap.enable_eval ? "skip" : (run_cfg.eval_all ? "all" : "holdout"),
                    run_cfg.test_every, persist_snap.eval_interval, run_cfg.iterations, run_cfg.max_cap,
                    run_cfg.resize_factor,
                    (run_cfg.use_skybox && !run_locked_black) ? "active" : "closed",
                    run_cropbox.enabled ? "on" : "off");

          if (persist_snap.enable_eval) {
            std::string eval_warn;
            if (auto pf_w = tr->preflight_eval_weights({}, false, eval_warn); !pf_w) {
              log::error("Perceptual eval weights invalid ({}); skipping LPIPS/DISTS in GUI session",
                         pf_w.error());
              std::lock_guard<std::mutex> st_lk(state_mutex_);
              pending_perceptual_warning_ =
                  "感知评估权重校验失败，本次训练将跳过 LPIPS/DISTS（详情见日志）";
            } else if (!eval_warn.empty()) {
              log::warn("{}", eval_warn);
            }
          }

          std::vector<EvalHistoryRecord> initial_eval_records;
          if (!resume_path_snap.empty() && append_log_snap && persist_snap.save_eval_summary) {
            std::string hist_warn;
            initial_eval_records = read_eval_history_from_json(
                out_dir_snap / "eval_summary.json", start_iter, &hist_warn);
            if (!hist_warn.empty()) {
              log::warn("{}", hist_warn);
            }
          }

          {
            std::unique_lock<std::shared_mutex> mlk(model_mutex_);
            standalone_model_.reset();
            standalone_skybox_.reset();
            trainer_ = std::move(tr);
            prefetcher_ = std::move(pf);
          }

          const int64_t init_splats = static_cast<int64_t>(trainer_->model().active_count());
          const int init_sb = trainer_->model().num_sb_lobes;
          const bool init_sky = run_cfg.use_skybox && !trainer_->skybox().locked_closed_black;
          has_trainer_.store(true, std::memory_order_release);
          has_splats_.store(init_splats > 0, std::memory_order_release);
          training_render_dirty_.store(true, std::memory_order_release);
          {
            std::lock_guard<std::mutex> lk(load_mutex_);
            loading_status_.active = false;
          }
          {
            std::lock_guard<std::mutex> st_lk(state_mutex_);
            current_iter_ = start_iter;
            active_splats_ = init_splats;
            cached_sb_lobes_ = init_sb;
            cached_has_skybox_ = init_sky;
            cached_is_point_cloud_ = false;
            clock_tracker_.reset(start_iter);
            if (state_ == SessionState::Training) {
              clock_tracker_.start(steadyNowSec());
            }
            if (!initial_eval_records.empty()) {
              eval_records_ = initial_eval_records;
              for (const auto& rec : initial_eval_records) {
                pending_eval_points_.push_back(eval_record_to_point(rec));
              }
              const auto& back = initial_eval_records.back();
              const int eval_views_cnt = static_cast<int>(trainer_->eval_indices().size());
              last_eval_ = EvalResultSummary{
                  back.mean_psnr, back.mean_ssim, back.mean_l1,
                  val_cam_snap > 0 ? val_cam_snap : eval_views_cnt,
                  back.mean_flip, back.mean_flip_p95, back.has_flip,
                  back.mean_lpips, back.mean_dists, back.has_perceptual,
                  back.mean_depth_mae_m, back.has_depth,
                  back.mean_hole_ratio_95, back.has_alpha};
            }
          }

          std::mt19937 rng(static_cast<uint32_t>(run_cfg.seed));
          std::vector<uint32_t> epoch = trainer_->train_indices();
          std::vector<uint32_t> schedule;
          schedule.reserve(static_cast<size_t>(run_cfg.iterations));
          for (int it = 0; it < run_cfg.iterations; ++it) {
            const size_t pos = static_cast<size_t>(it) % epoch.size();
            if (pos == 0) std::shuffle(epoch.begin(), epoch.end(), rng);
            schedule.push_back(epoch[pos]);
          }
          if (start_iter < run_cfg.iterations) {
            std::vector<uint32_t> remaining(schedule.begin() + start_iter, schedule.end());
            prefetcher_->enqueue_schedule(remaining);
          }

          bool failed = false;
          std::string fail_msg;
          const auto run_wall_start = std::chrono::steady_clock::now();
          int last_logged_bucket =
              (run_cfg.iterations > 0 && start_iter > 0)
                  ? (std::clamp(static_cast<int>((static_cast<long long>(start_iter) * 100LL) /
                                                 run_cfg.iterations),
                                0, 100) /
                     10)
                  : -1;
          float latest_loss_val = 0.0f;
          int latest_completed_iter = start_iter;
          std::filesystem::path saved_ckpt_path;
          std::filesystem::path saved_eval_path;
          std::vector<std::filesystem::path> exported_paths;

          const cudaStream_t tr_stream = trainer_->stream();
          for (int it = start_iter; it < run_cfg.iterations; ++it) {
            if (pause_requested_.load(std::memory_order_acquire) &&
                !stop_requested_.load(std::memory_order_acquire) &&
                !st.stop_requested()) {
              const cudaError_t sync_err = cudaStreamSynchronize(tr_stream);
              if (sync_err != cudaSuccess) {
                (void)cudaGetLastError();
                failed = true;
                fail_msg = std::string("CUDA stream error before pause: ") + cudaGetErrorString(sync_err);
                break;
              }
              trainer_->release_viewer_snapshot_buffers();
              training_render_dirty_.store(true, std::memory_order_release);
              {
                std::unique_lock<std::mutex> st_lk(state_mutex_);
                train_loop_paused_ = true;
                pause_cv_.notify_all();
                pause_cv_.wait(st_lk, [&]() {
                  return !eval_in_progress_.load(std::memory_order_acquire) &&
                         (!pause_requested_.load(std::memory_order_acquire) ||
                          stop_requested_.load(std::memory_order_acquire) ||
                          st.stop_requested());
                });
                train_loop_paused_ = false;
                pause_cv_.notify_all();
              }
            }
            if (stop_requested_.load(std::memory_order_acquire) || st.stop_requested()) {
              break;
            }

            const auto step_wall_t0 = std::chrono::steady_clock::now();
            FrameBatchGpu batch{};
            std::string ferr;
            if (!prefetcher_->next_frame(batch, ferr, tr_stream)) {
              failed = true;
              fail_msg = "next_frame failed: " + ferr;
              break;
            }
            const double prefetch_ms = std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() - step_wall_t0)
                                           .count();

            auto step_res = trainer_->step_frame(it, schedule[static_cast<size_t>(it)], batch, tr_stream);
            if (!step_res) {
              (void)cudaStreamSynchronize(tr_stream);
              (void)cudaGetLastError();
              failed = true;
              fail_msg = step_res.error();
              break;
            }
            const double step_wall_ms = std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - step_wall_t0)
                                            .count();
            const TrainStepMetrics metrics = *step_res;

            if (!std::isfinite(metrics.total_loss)) {
              failed = true;
              fail_msg = std::format("Non-finite loss at iteration {}", it + 1);
              break;
            }

            const int completed_it = it + 1;
            latest_completed_iter = completed_it;
            latest_loss_val = metrics.total_loss;

            has_splats_.store(metrics.active_splats > 0, std::memory_order_release);
            training_render_dirty_.store(true, std::memory_order_release);
            {
              std::lock_guard<std::mutex> st_lk(state_mutex_);
              current_iter_ = completed_it;
              last_loss_ = metrics.total_loss;
              last_photo_loss_ = metrics.photometric_loss;
              last_depth_loss_ = metrics.depth_loss;
              last_normal_loss_ = metrics.normal_loss;
              last_distortion_loss_ = metrics.distortion_loss;
              last_reg_loss_ = metrics.reg_loss;
              active_splats_ = metrics.active_splats;
              if (std::isfinite(step_wall_ms) && step_wall_ms > 0.0) {
                wall_step_ms_ema_ = (wall_step_ms_ema_ <= 0.0)
                                        ? step_wall_ms
                                        : (0.92 * wall_step_ms_ema_ + 0.08 * step_wall_ms);
              }
              if (std::isfinite(prefetch_ms) && prefetch_ms >= 0.0) {
                prefetch_wait_ms_ema_ = (prefetch_wait_ms_ema_ <= 0.0 && completed_it == start_iter + 1)
                                            ? prefetch_ms
                                            : (0.92 * prefetch_wait_ms_ema_ + 0.08 * prefetch_ms);
              }
            }

            if (run_cfg.iterations > 0) {
              const int pct = std::clamp(
                  static_cast<int>((static_cast<long long>(completed_it) * 100LL) / run_cfg.iterations),
                  0, 100);
              const int bucket = pct / 10;
              if (bucket > last_logged_bucket) {
                last_logged_bucket = bucket;
                log::info("Iter {}/{} ({}%) | loss={:.4f} (photo={:.4f}, depth={:.4f}, norm={:.4f}) | splats={}",
                          completed_it, run_cfg.iterations, bucket * 10,
                          metrics.total_loss, metrics.photometric_loss,
                          metrics.depth_loss, metrics.normal_loss, metrics.active_splats);
              }
            }

            if (shouldRunPeriodicEval(persist_snap.enable_eval, persist_snap.eval_interval,
                                      completed_it, run_cfg.iterations,
                                      trainer_->eval_indices().size())) {
              const int total_ev_views = static_cast<int>(trainer_->eval_indices().size());
              set_finalizing(std::format("正在评估 (Iter {} · 0/{} 帧)...", completed_it, total_ev_views));
              GSPLAT_CUDA_CHECK(cudaStreamSynchronize(tr_stream));
              std::shared_lock<std::shared_mutex> access_lk(trainer_->model_access_mutex());
              bool ev_cancelled = false;
              auto ev_res = trainer_->evaluate(
                  *prefetcher_, tr_stream,
                  [&](int done_v, int tot_v) {
                    set_finalizing(std::format("正在评估 (Iter {} · {}/{} 帧)...",
                                               completed_it, done_v, tot_v));
                  },
                  [&]() {
                    return stop_requested_.load(std::memory_order_acquire) || st.stop_requested();
                  },
                  &ev_cancelled);
              GSPLAT_CUDA_CHECK(cudaStreamSynchronize(tr_stream));
              if (ev_cancelled) {
                set_finalizing({});
                break;
              }
              if (ev_res) {
                log_eval_summary(std::format("Eval @ iter {}", completed_it), *ev_res);
                const auto rec = eval_summary_to_record(completed_it, *ev_res);
                std::vector<EvalHistoryRecord> records_snap;
                {
                  std::lock_guard<std::mutex> st_lk(state_mutex_);
                  eval_records_.push_back(rec);
                  records_snap = eval_records_;
                  last_eval_ = EvalResultSummary{
                      ev_res->mean_psnr, ev_res->mean_ssim, ev_res->mean_l1, ev_res->num_views,
                      ev_res->mean_flip, ev_res->mean_flip_p95, ev_res->num_flip_views > 0,
                      ev_res->mean_lpips, ev_res->mean_dists, ev_res->num_perceptual_views > 0,
                      ev_res->mean_depth_mae_m, ev_res->num_depth_views > 0,
                      ev_res->mean_hole_ratio_95, ev_res->num_alpha_views > 0};
                  pending_eval_points_.push_back(eval_record_to_point(rec));
                }
                if (persist_snap.save_eval_summary) {
                  const double wall_sec = std::chrono::duration<double>(
                                              std::chrono::steady_clock::now() - run_wall_start)
                                              .count();
                  const auto dst = out_dir_snap / "eval_summary.json";
                  if (auto ev_st = write_eval_summary_json(
                          dst, completed_it, wall_sec,
                          static_cast<uint64_t>(metrics.active_splats), init_sky,
                          latest_loss_val, run_cfg.eval_all, *ev_res, "in_progress", &records_snap);
                      !ev_st) {
                    log::warn("Failed updating eval_summary.json @ iter {}: {}", completed_it, ev_st.error());
                    run_warnings.push_back("写入阶段 Eval 报告失败: " + ev_st.error());
                  } else {
                    saved_eval_path = dst;
                  }
                }
              } else {
                log::warn("Periodic eval failed at iter {}: {}", completed_it, ev_res.error());
                run_warnings.push_back(
                    std::format("第 {} 步阶段 Eval 失败: {}", completed_it, ev_res.error()));
              }
              set_finalizing({});
            }

            if (persist_snap.save_checkpoint && persist_snap.checkpoint_every > 0 &&
                completed_it < run_cfg.iterations &&
                (completed_it % persist_snap.checkpoint_every == 0)) {
              set_finalizing(std::format("正在保存检查点 (Iter {})...", completed_it));
              const auto ckpt_dst = out_dir_snap / "checkpoint.gsckpt";
              std::shared_lock<std::shared_mutex> access_lk(trainer_->model_access_mutex());
              if (auto ckpt_st = write_resumable_checkpoint_atomic(
                      ckpt_dst, completed_it, trainer_->config(), trainer_->cropbox(), *trainer_);
                  !ckpt_st) {
                log::warn("Periodic checkpoint save failed at iter {}: {}", completed_it, ckpt_st.error());
                run_warnings.push_back(std::format("第 {} 步定期检查点保存失败: {}", completed_it, ckpt_st.error()));
              } else {
                saved_ckpt_path = ckpt_dst;
                {
                  std::lock_guard<std::mutex> st_lk(state_mutex_);
                  last_saved_checkpoint_path_ = ckpt_dst;
                }
                log::info("Saved checkpoint at iter {} -> {}", completed_it, path_to_utf8(ckpt_dst));
              }
              set_finalizing({});
            }
          }

          const bool stopped_early =
              stop_requested_.load(std::memory_order_acquire) || st.stop_requested();
          bool auto_exported_any = false;

          if (!failed && !stopped_early) {
            GSPLAT_CUDA_CHECK(cudaStreamSynchronize(tr_stream));
            trainer_->flush_pending_profile(tr_stream);
            trainer_->release_viewer_snapshot_buffers();
            const double wall_sec = std::chrono::duration<double>(
                                        std::chrono::steady_clock::now() - run_wall_start)
                                        .count();
            if (persist_snap.enable_eval) {
              const int total_ev_views = static_cast<int>(trainer_->eval_indices().size());
              set_finalizing(std::format("正在运行最终评估 (0/{} 帧)...", total_ev_views));
              std::shared_lock<std::shared_mutex> access_lk(trainer_->model_access_mutex());
              bool final_ev_cancelled = false;
              auto ev_res = trainer_->evaluate(
                  *prefetcher_, tr_stream,
                  [&](int done_v, int tot_v) {
                    set_finalizing(std::format("正在运行最终评估 ({}/{} 帧)...", done_v, tot_v));
                  },
                  [&]() {
                    return stop_requested_.load(std::memory_order_acquire) || st.stop_requested();
                  },
                  &final_ev_cancelled);
              GSPLAT_CUDA_CHECK(cudaStreamSynchronize(tr_stream));
              if (final_ev_cancelled) {
                log::info("Final eval cancelled by user");
              } else if (ev_res) {
                log_eval_summary("Final Eval", *ev_res);
                const auto rec = eval_summary_to_record(run_cfg.iterations, *ev_res);
                std::vector<EvalHistoryRecord> records_snap;
                {
                  std::lock_guard<std::mutex> st_lk(state_mutex_);
                  eval_records_.push_back(rec);
                  records_snap = eval_records_;
                  last_eval_ = EvalResultSummary{
                      ev_res->mean_psnr, ev_res->mean_ssim, ev_res->mean_l1, ev_res->num_views,
                      ev_res->mean_flip, ev_res->mean_flip_p95, ev_res->num_flip_views > 0,
                      ev_res->mean_lpips, ev_res->mean_dists, ev_res->num_perceptual_views > 0,
                      ev_res->mean_depth_mae_m, ev_res->num_depth_views > 0,
                      ev_res->mean_hole_ratio_95, ev_res->num_alpha_views > 0};
                  pending_eval_points_.push_back(eval_record_to_point(rec));
                }
                if (persist_snap.save_eval_summary) {
                  const auto dst = out_dir_snap / "eval_summary.json";
                  if (auto ev_st = write_eval_summary_json(
                          dst, run_cfg.iterations, wall_sec,
                          static_cast<uint64_t>(trainer_->model().active_count()), init_sky,
                          latest_loss_val, run_cfg.eval_all, *ev_res, "completed", &records_snap);
                      !ev_st) {
                    log::warn("Failed writing final eval_summary.json: {}", ev_st.error());
                    run_warnings.push_back("写入最终 Eval 报告失败: " + ev_st.error());
                  } else {
                    saved_eval_path = dst;
                  }
                }
              } else {
                log::warn("Final eval failed: {}", ev_res.error());
                run_warnings.push_back("最终 Eval 失败: " + ev_res.error());
              }
            } else {
              log::info("Skipping final eval (disabled by user)");
            }
            if (trainer_->config().crop_to_cropbox && trainer_->cropbox().enabled) {
              const int cropped_active = trainer_->apply_cropbox_roi(tr_stream);
              GSPLAT_CUDA_CHECK(cudaStreamSynchronize(tr_stream));
              has_splats_.store(cropped_active > 0, std::memory_order_release);
              training_render_dirty_.store(true, std::memory_order_release);
              std::lock_guard<std::mutex> st_lk(state_mutex_);
              active_splats_ = cropped_active;
            }
            if (persist_snap.save_checkpoint) {
              set_finalizing("正在保存最终检查点...");
              const auto ckpt_dst = out_dir_snap / "checkpoint.gsckpt";
              std::shared_lock<std::shared_mutex> access_lk(trainer_->model_access_mutex());
              if (auto ckpt_st = write_resumable_checkpoint_atomic(
                      ckpt_dst, latest_completed_iter, trainer_->config(), trainer_->cropbox(), *trainer_);
                  !ckpt_st) {
                log::warn("Final checkpoint save failed: {}", ckpt_st.error());
                run_warnings.push_back("最终检查点保存失败: " + ckpt_st.error());
              } else {
                saved_ckpt_path = ckpt_dst;
                {
                  std::lock_guard<std::mutex> st_lk(state_mutex_);
                  last_saved_checkpoint_path_ = ckpt_dst;
                }
                log::info("Saved final checkpoint ({} iters) -> {}",
                          latest_completed_iter, path_to_utf8(ckpt_dst));
              }
            }
            std::vector<ExportFormat> auto_formats;
            if (persist_snap.auto_export_sog) auto_formats.push_back(ExportFormat::SOG);
            if (persist_snap.auto_export_ply) auto_formats.push_back(ExportFormat::PLY);
            if (!auto_formats.empty()) {
              set_finalizing("正在自动导出成品模型...");
              std::shared_lock<std::shared_mutex> access_lk(trainer_->model_access_mutex());
              GSPLAT_CUDA_CHECK(cudaStreamSynchronize(tr_stream));
              const bool has_bg =
                  trainer_->config().use_skybox && !trainer_->skybox().locked_closed_black;
              auto exp_res = export_model_artifacts(
                  out_dir_snap, output_stem_snap, auto_formats,
                  persist_snap.export_background_variants,
                  trainer_->config().sb_strip_on_export,
                  trainer_->model(),
                  has_bg ? &trainer_->skybox() : nullptr);
              if (!exp_res) {
                log::error("Auto-export failed: {}", exp_res.error());
                run_warnings.push_back("自动导出失败: " + exp_res.error());
              } else {
                for (const auto& item : *exp_res) {
                  exported_paths.push_back(item.path);
                  log::info("Auto-exported {} -> {} ({} gaussians)",
                            export_format_name(item.format), path_to_utf8(item.path), item.gaussians);
                }
                auto_exported_any = !exported_paths.empty();
              }
            }
            set_finalizing({});
          } else {
            (void)cudaStreamSynchronize(tr_stream);
            (void)cudaGetLastError();
            trainer_->flush_pending_profile(tr_stream);
            trainer_->release_viewer_snapshot_buffers();
            if (!failed && stopped_early && latest_completed_iter > start_iter &&
                persist_snap.save_checkpoint) {
              set_finalizing("正在保存中断检查点...");
              const auto ckpt_dst = out_dir_snap / "checkpoint.gsckpt";
              std::shared_lock<std::shared_mutex> access_lk(trainer_->model_access_mutex());
              if (auto ckpt_st = write_resumable_checkpoint_atomic(
                      ckpt_dst, latest_completed_iter, trainer_->config(), trainer_->cropbox(), *trainer_);
                  !ckpt_st) {
                log::warn("Stop checkpoint save failed: {}", ckpt_st.error());
                run_warnings.push_back("停止时保存检查点失败: " + ckpt_st.error());
              } else {
                saved_ckpt_path = ckpt_dst;
                {
                  std::lock_guard<std::mutex> st_lk(state_mutex_);
                  last_saved_checkpoint_path_ = ckpt_dst;
                }
                log::info("Saved checkpoint on stop (iter {}) -> {}",
                          latest_completed_iter, path_to_utf8(ckpt_dst));
              }
              set_finalizing({});
            }
          }

          {
            std::lock_guard<std::mutex> st_lk(state_mutex_);
            clock_tracker_.pause(steadyNowSec());
            train_loop_paused_ = false;
            finalizing_stage_.clear();
            if (failed) {
              state_ = SessionState::Failed;
              last_error_ = fail_msg;
              log::error("Training error: {}", fail_msg);
            } else if (stopped_early) {
              state_ = SessionState::Stopped;
              if (current_iter_ > 0) {
                has_unexported_result_.store(true, std::memory_order_release);
              }
              log::info("Training stopped at iteration {}", current_iter_);
              pending_run_completion_ = RunCompletionSummary{
                  .completed = true,
                  .end_state = SessionState::Stopped,
                  .final_iter = current_iter_,
                  .total_iters = run_cfg.iterations,
                  .output_dir = out_dir_snap,
                  .checkpoint_path = saved_ckpt_path,
                  .eval_summary_path = saved_eval_path,
                  .exported_files = {},
                  .warnings = std::move(run_warnings),
              };
            } else {
              state_ = SessionState::Completed;
              if (current_iter_ > 0) {
                has_unexported_result_.store(!auto_exported_any, std::memory_order_release);
              }
              log::info("Training completed ({} iterations)", current_iter_);
              pending_run_completion_ = RunCompletionSummary{
                  .completed = true,
                  .end_state = SessionState::Completed,
                  .final_iter = current_iter_,
                  .total_iters = run_cfg.iterations,
                  .output_dir = out_dir_snap,
                  .checkpoint_path = saved_ckpt_path,
                  .eval_summary_path = saved_eval_path,
                  .exported_files = std::move(exported_paths),
                  .warnings = std::move(run_warnings),
              };
            }
            training_render_dirty_.store(true, std::memory_order_release);
          }
          pause_cv_.notify_all();
        } catch (const std::exception& e) {
          {
            std::shared_lock<std::shared_mutex> mlk(model_mutex_);
            if (trainer_) {
              if (trainer_->stream() != nullptr) {
                (void)cudaStreamSynchronize(trainer_->stream());
              }
              (void)cudaGetLastError();
              trainer_->release_viewer_snapshot_buffers();
            }
          }
          {
            std::lock_guard<std::mutex> lk(load_mutex_);
            loading_status_.active = false;
          }
          {
            std::lock_guard<std::mutex> st_lk(state_mutex_);
            clock_tracker_.pause(steadyNowSec());
            train_loop_paused_ = false;
            finalizing_stage_.clear();
            state_ = SessionState::Failed;
            last_error_ = e.what();
            training_render_dirty_.store(true, std::memory_order_release);
          }
          pause_cv_.notify_all();
          log::error("Training worker exception: {}", e.what());
        } catch (...) {
          {
            std::lock_guard<std::mutex> lk(load_mutex_);
            loading_status_.active = false;
          }
          {
            std::lock_guard<std::mutex> st_lk(state_mutex_);
            clock_tracker_.pause(steadyNowSec());
            train_loop_paused_ = false;
            finalizing_stage_.clear();
            state_ = SessionState::Failed;
            last_error_ = "Unknown training worker exception";
            training_render_dirty_.store(true, std::memory_order_release);
          }
          pause_cv_.notify_all();
          log::error("Training worker encountered an unknown exception");
        }
      });

  return true;
}

RunCompletionSummary TrainingSession::consumeRunCompletion() {
  std::lock_guard<std::mutex> st_lk(state_mutex_);
  if (!pending_run_completion_.has_value()) {
    return {};
  }
  RunCompletionSummary out = std::move(*pending_run_completion_);
  pending_run_completion_.reset();
  return out;
}

std::filesystem::path TrainingSession::lastRunOutputDir() const {
  std::lock_guard<std::mutex> st_lk(state_mutex_);
  return last_run_output_dir_;
}

std::filesystem::path TrainingSession::lastSavedCheckpointPath() const {
  std::lock_guard<std::mutex> st_lk(state_mutex_);
  return last_saved_checkpoint_path_;
}

void TrainingSession::pauseTraining() {
  if (isExporting()) {
    std::lock_guard<std::mutex> st_lk(state_mutex_);
    if (state_ == SessionState::Paused) {
      log::warn("Export is in progress; wait for export to finish before resuming training");
      return;
    }
  }
  if (isEvaluating()) {
    std::lock_guard<std::mutex> st_lk(state_mutex_);
    if (state_ == SessionState::Paused) {
      log::warn("Manual eval is in progress; wait or cancel eval before resuming training");
      return;
    }
  }
  {
    std::lock_guard<std::mutex> st_lk(state_mutex_);
    if (state_ == SessionState::Training) {
      pause_requested_.store(true, std::memory_order_release);
      clock_tracker_.pause(steadyNowSec());
      state_ = SessionState::Paused;
    } else if (state_ == SessionState::Paused) {
      pause_requested_.store(false, std::memory_order_release);
      if (!isLoading()) {
        clock_tracker_.start(steadyNowSec());
      }
      state_ = SessionState::Training;
    }
  }
  pause_cv_.notify_all();
}

void TrainingSession::stopTraining() {
  if (isEvaluating()) {
    cancelManualEval();
  }
  {
    std::lock_guard<std::mutex> st_lk(state_mutex_);
    stop_requested_.store(true, std::memory_order_release);
    pause_requested_.store(false, std::memory_order_release);
  }
  pause_cv_.notify_all();
}

bool TrainingSession::resetTraining(std::string& error_out) {
  if (isExporting()) {
    error_out = "Export is in progress; wait for export to finish before resetting";
    return false;
  }
  if (isEvaluating()) {
    error_out = "正在执行手动评估，请等待或取消评估后再重置";
    return false;
  }
  joinEvalWorker();
  joinTrainWorker();
  {
    std::unique_lock<std::shared_mutex> mlk(model_mutex_);
    if (prefetcher_) {
      prefetcher_->close();
      prefetcher_.reset();
    }
    trainer_.reset();
  }
  const bool has_standalone = (standalone_model_ && standalone_model_->count() > 0);
  has_trainer_.store(false, std::memory_order_release);
  has_splats_.store(has_standalone, std::memory_order_release);
  has_unexported_result_.store(false, std::memory_order_release);
  loss_iters_.clear();
  loss_values_.clear();
  loss_ema_values_.clear();
  photo_loss_values_.clear();
  depth_loss_values_.clear();
  normal_loss_values_.clear();
  distortion_loss_values_.clear();
  reg_loss_values_.clear();
  splat_count_values_.clear();
  eval_history_.clear();
  last_recorded_iter_ = -1;
  {
    std::lock_guard<std::mutex> st_lk(state_mutex_);
    current_iter_ = 0;
    total_iters_ = config_.iterations;
    last_loss_ = 0.0f;
    last_photo_loss_ = 0.0f;
    last_depth_loss_ = 0.0f;
    last_normal_loss_ = 0.0f;
    last_distortion_loss_ = 0.0f;
    last_reg_loss_ = 0.0f;
    active_splats_ = has_standalone ? static_cast<int64_t>(standalone_model_->count())
                                    : static_cast<int64_t>(points_xyz_.size() / 3);
    cached_sb_lobes_ = standalone_model_ ? standalone_model_->num_sb_lobes : 0;
    cached_has_skybox_ = standalone_skybox_ && !standalone_skybox_->locked_closed_black;
    cached_is_point_cloud_ = (!standalone_model_ && !points_xyz_.empty());
    clock_tracker_.reset(0);
    last_eval_.reset();
    pending_eval_points_.clear();
    eval_records_.clear();
    pending_eval_completion_.reset();
    wall_step_ms_ema_ = 0.0;
    prefetch_wait_ms_ema_ = 0.0;
    last_error_.clear();
    finalizing_stage_.clear();
    pending_run_completion_.reset();
    state_ = frames_.empty()
                 ? (standalone_model_ ? SessionState::StandaloneReady : SessionState::Idle)
                 : SessionState::DatasetReady;
  }
  return true;
}

void TrainingSession::pollUpdates(double /*dt_seconds*/) {
  // Incrementally drain newly emitted log entries
  bool log_reset = false;
  auto fresh_logs = log::fetch_since(last_log_gen_, log_reset);
  if (log_reset) {
    log_lines_.clear();
  }
  for (auto& entry : fresh_logs) {
    log_lines_.push_back(std::move(entry));
    ++total_log_count_;
    while (log_lines_.size() > kMaxLogLines) {
      log_lines_.pop_front();
    }
  }

  const bool busy_loading = isLoading();
  const double now_sec = steadyNowSec();
  std::lock_guard<std::mutex> st_lk(state_mutex_);
  if (state_ == SessionState::Training && !busy_loading) {
    clock_tracker_.sampleProgress(now_sec, current_iter_, finalizing_stage_.empty());
    if (current_iter_ > 0 && current_iter_ > last_recorded_iter_ && std::isfinite(last_loss_)) {
      last_recorded_iter_ = current_iter_;
      loss_iters_.push_back(static_cast<float>(current_iter_));
      loss_values_.push_back(last_loss_);
      const float prev_ema = loss_ema_values_.empty() ? last_loss_ : loss_ema_values_.back();
      loss_ema_values_.push_back(0.95f * prev_ema + 0.05f * last_loss_);
      photo_loss_values_.push_back(std::isfinite(last_photo_loss_) ? last_photo_loss_ : 0.0f);
      depth_loss_values_.push_back(std::isfinite(last_depth_loss_) ? last_depth_loss_ : 0.0f);
      normal_loss_values_.push_back(std::isfinite(last_normal_loss_) ? last_normal_loss_ : 0.0f);
      distortion_loss_values_.push_back(std::isfinite(last_distortion_loss_) ? last_distortion_loss_ : 0.0f);
      reg_loss_values_.push_back(std::isfinite(last_reg_loss_) ? last_reg_loss_ : 0.0f);
      splat_count_values_.push_back(static_cast<float>(active_splats_) * 1.0e-6f);
    }
  }
  if (!pending_eval_points_.empty()) {
    eval_history_.insert(eval_history_.end(), pending_eval_points_.begin(), pending_eval_points_.end());
    pending_eval_points_.clear();
  }
}

bool TrainingSession::hasRenderableContent() const noexcept {
  return hasSplats() || hasPointCloud();
}

bool TrainingSession::hasSplats() const noexcept {
  return has_splats_.load(std::memory_order_acquire);
}

bool TrainingSession::copyModelSnapshot(GaussianModel& out_model,
                                        SkyboxSH& out_skybox,
                                        bool& out_has_skybox,
                                        std::string& error_out) const {
  std::shared_lock<std::shared_mutex> lk(model_mutex_);
  std::shared_lock<std::shared_mutex> access_lk;
  const GaussianModel* src_m = nullptr;
  const SkyboxSH* src_s = nullptr;
  if (trainer_) {
    access_lk = std::shared_lock<std::shared_mutex>(trainer_->model_access_mutex());
    if (trainer_->model().count() > 0) {
      if (trainer_->stream() != nullptr) {
        cudaStreamSynchronize(trainer_->stream());
      }
      src_m = &trainer_->model();
      src_s = &trainer_->skybox();
      out_has_skybox = trainer_->config().use_skybox && !src_s->locked_closed_black;
    }
  } else if (standalone_model_ && standalone_model_->count() > 0) {
    src_m = standalone_model_.get();
    src_s = standalone_skybox_.get();
    out_has_skybox = (src_s != nullptr && !src_s->locked_closed_black);
  }
  if (src_m == nullptr) {
    error_out = "No splat model available";
    return false;
  }

  out_model.scene_scale = src_m->scene_scale;
  out_model.num_sb_lobes = src_m->num_sb_lobes;
  if (!clone_gpu_buffer(src_m->means, out_model.means, nullptr) ||
      !clone_gpu_buffer(src_m->quats, out_model.quats, nullptr) ||
      !clone_gpu_buffer(src_m->log_scales, out_model.log_scales, nullptr) ||
      !clone_gpu_buffer(src_m->logit_opacities, out_model.logit_opacities, nullptr) ||
      !clone_gpu_buffer(src_m->sh0, out_model.sh0, nullptr) ||
      !clone_gpu_buffer(src_m->sb_lobes, out_model.sb_lobes, nullptr) ||
      !clone_gpu_buffer_u8(src_m->free_mask, out_model.free_mask, nullptr)) {
    error_out = "Failed to snapshot GPU model buffers";
    return false;
  }

  if (src_s != nullptr) {
    out_skybox.adam_step = src_s->adam_step;
    out_skybox.locked_closed_black = src_s->locked_closed_black;
    if (!clone_gpu_buffer(src_s->coeffs, out_skybox.coeffs, nullptr) ||
        !clone_gpu_buffer(src_s->exp_avg, out_skybox.exp_avg, nullptr) ||
        !clone_gpu_buffer(src_s->exp_avg_sq, out_skybox.exp_avg_sq, nullptr)) {
      error_out = "Failed to snapshot GPU skybox buffers";
      return false;
    }
  } else {
    out_skybox.init(true);
  }
  cudaDeviceSynchronize();
  return true;
}

bool TrainingSession::startExport(const ExportRequest& request, std::string& error_out) {
  if (isEvaluating()) {
    error_out = "正在执行手动评估，请等待或取消评估后再导出";
    return false;
  }
  {
    std::lock_guard<std::mutex> lk(export_mutex_);
    if (export_status_.active) {
      error_out = "An export is already in progress";
      return false;
    }
  }
  if (request.path.empty()) {
    error_out = "Export output path is empty";
    return false;
  }

  SessionState cur_state = SessionState::Idle;
  {
    std::unique_lock<std::mutex> st_lk(state_mutex_);
    if (state_ == SessionState::Paused && !train_loop_paused_) {
      pause_cv_.wait(st_lk, [&]() {
        return train_loop_paused_ || state_ != SessionState::Paused;
      });
    }
    cur_state = state_;
  }
  const bool active_stepping = (cur_state == SessionState::Training);

  bool has_model = false;
  bool has_skybox = false;
  size_t needed_vram = 0;
  {
    std::shared_lock<std::shared_mutex> lk(model_mutex_);
    if (trainer_) {
      std::shared_lock<std::shared_mutex> access_lk(trainer_->model_access_mutex());
      if (trainer_->model().count() > 0) {
        has_model = true;
        has_skybox = trainer_->config().use_skybox && !trainer_->skybox().locked_closed_black;
        needed_vram = estimate_model_gpu_bytes(trainer_->model());
      }
    } else if (standalone_model_ && standalone_model_->count() > 0) {
      has_model = true;
      has_skybox = (standalone_skybox_ != nullptr && !standalone_skybox_->locked_closed_black);
      needed_vram = estimate_model_gpu_bytes(*standalone_model_);
    }
  }
  if (!has_model) {
    error_out = "No splat model available";
    return false;
  }

  std::shared_ptr<GaussianModel> snap_model;
  std::shared_ptr<SkyboxSH> snap_skybox;
  if (active_stepping) {
    size_t free_b = 0, total_b = 0;
    constexpr size_t kExportVramHeadroom = size_t{256} << 20;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
        free_b <= needed_vram + kExportVramHeadroom) {
      error_out = "显存不足，请先暂停训练后再导出";
      return false;
    }
    snap_model = std::make_shared<GaussianModel>();
    snap_skybox = std::make_shared<SkyboxSH>();
    if (!copyModelSnapshot(*snap_model, *snap_skybox, has_skybox, error_out)) {
      return false;
    }
  }

  joinExportWorker();

  {
    std::lock_guard<std::mutex> lk(export_mutex_);
    export_status_ = ExportStatus{
        true, 0.1f,
        request.format == ExportFormat::SOG ? "正在导出 SOG..." : "正在导出 PLY...",
        "", request.path, false};
  }

  const bool with_bg = request.include_background && has_skybox;
  export_thread_ = std::jthread([this, request, snap_model, snap_skybox, with_bg](std::stop_token) {
    Status st;
    if (snap_model) {
      if (request.format == ExportFormat::SOG) {
        st = with_bg ? write_sog_with_background(request.path, *snap_model, *snap_skybox)
                     : write_sog(request.path, *snap_model);
      } else {
        st = with_bg ? write_splat_ply_with_background(request.path, *snap_model, *snap_skybox)
                     : write_splat_ply(request.path, *snap_model, request.strip_sb);
      }
    } else {
      std::shared_lock<std::shared_mutex> lk(model_mutex_);
      std::shared_lock<std::shared_mutex> access_lk;
      const GaussianModel* src_m = nullptr;
      const SkyboxSH* src_s = nullptr;
      if (trainer_) {
        access_lk = std::shared_lock<std::shared_mutex>(trainer_->model_access_mutex());
        if (trainer_->model().count() > 0) {
          if (trainer_->stream() != nullptr) {
            cudaStreamSynchronize(trainer_->stream());
          }
          src_m = &trainer_->model();
          src_s = &trainer_->skybox();
        }
      } else if (standalone_model_ && standalone_model_->count() > 0) {
        src_m = standalone_model_.get();
        src_s = standalone_skybox_.get();
      }

      if (src_m == nullptr) {
        st = make_error("No splat model available");
      } else {
        const bool use_bg = with_bg && (src_s != nullptr) && !src_s->locked_closed_black;
        if (request.format == ExportFormat::SOG) {
          st = use_bg ? write_sog_with_background(request.path, *src_m, *src_s)
                      : write_sog(request.path, *src_m);
        } else {
          st = use_bg ? write_splat_ply_with_background(request.path, *src_m, *src_s)
                      : write_splat_ply(request.path, *src_m, request.strip_sb);
        }
      }
    }

    if (st) {
      has_unexported_result_.store(false, std::memory_order_release);
    }
    std::lock_guard<std::mutex> lk(export_mutex_);
    export_status_.active = false;
    export_status_.progress = st ? 1.0f : 0.0f;
    export_status_.last_error = !st;
    export_status_.last_path = st ? request.path : std::filesystem::path{};
    export_status_.last_message =
        st ? ("导出成功: " + path_to_utf8(request.path)) : ("导出失败: " + st.error());
  });
  return true;
}

bool TrainingSession::saveCheckpoint(const std::filesystem::path& path, std::string& error_out) {
  if (isEvaluating()) {
    error_out = "正在执行手动评估，请等待或取消评估后再保存检查点";
    return false;
  }
  {
    std::unique_lock<std::mutex> st_lk(state_mutex_);
    if (state_ == SessionState::Paused && !train_loop_paused_) {
      pause_cv_.wait(st_lk, [&]() {
        return train_loop_paused_ || state_ != SessionState::Paused;
      });
    }
    if (state_ == SessionState::Training) {
      error_out = "请先暂停或停止训练后再保存 Checkpoint";
      return false;
    }
  }
  std::shared_lock<std::shared_mutex> lk(model_mutex_);
  const int cur_it = stats().iteration;
  Status st;
  if (trainer_) {
    std::shared_lock<std::shared_mutex> access_lk(trainer_->model_access_mutex());
    if (trainer_->model().count() == 0) {
      error_out = "No splat model available";
      return false;
    }
    const cudaStream_t tr_stream = trainer_->stream();
    if (tr_stream != nullptr) {
      cudaStreamSynchronize(tr_stream);
    }
    OptimizerStateSnapshot opt_snap;
    AppearanceStateSnapshot app_snap;
    trainer_->export_checkpoint_states(opt_snap, app_snap, tr_stream);
    st = save_checkpoint(path, cur_it, trainer_->config(), trainer_->cropbox(),
                         trainer_->model(), trainer_->skybox(), tr_stream,
                         &opt_snap, &app_snap);
  } else if (standalone_model_ && standalone_model_->count() > 0) {
    SkyboxSH fallback_sky;
    const SkyboxSH* sky_ptr = standalone_skybox_.get();
    if (sky_ptr == nullptr) {
      fallback_sky.init(true);
      sky_ptr = &fallback_sky;
    }
    st = save_checkpoint(path, cur_it, config_, cropbox_, *standalone_model_, *sky_ptr);
  } else {
    error_out = "No splat model available";
    return false;
  }

  if (!st) {
    error_out = st.error();
    return false;
  }
  has_unexported_result_.store(false, std::memory_order_release);
  return true;
}

ExportStatus TrainingSession::exportStatus() const {
  std::lock_guard<std::mutex> lk(export_mutex_);
  return export_status_;
}

TrainingTimingMetrics computeTrainingTiming(const TrainingStats& stats) noexcept {
  TrainingTimingMetrics out{};
  const int run_iters = std::max(0, stats.iteration - stats.session_start_iter);
  if (stats.elapsed_seconds > 0.5 && run_iters > 0) {
    out.avg_ips = static_cast<double>(run_iters) / stats.elapsed_seconds;
  }
  const bool running = (stats.state == SessionState::Training);
  out.effective_ips = (running && stats.recent_iters_per_sec > 0.01) ? stats.recent_iters_per_sec : out.avg_ips;
  if (running && out.effective_ips > 0.01 && stats.total_iterations > stats.iteration) {
    out.eta_seconds = static_cast<double>(stats.total_iterations - stats.iteration) / out.effective_ips;
  }
  return out;
}

void TrainingClockTracker::reset(const int start_iter) noexcept {
  accum_sec_ = 0.0;
  clock_running_ = false;
  run_start_sec_ = 0.0;
  session_start_iter_ = std::max(0, start_iter);
  recent_iters_per_sec_ = 0.0;
  prev_stepping_ = false;
  speed_samples_.clear();
}

void TrainingClockTracker::start(const double now_sec) noexcept {
  if (!clock_running_) {
    run_start_sec_ = now_sec;
    clock_running_ = true;
  }
}

void TrainingClockTracker::pause(const double now_sec) noexcept {
  if (clock_running_) {
    accum_sec_ += std::max(0.0, now_sec - run_start_sec_);
    clock_running_ = false;
  }
  speed_samples_.clear();
  prev_stepping_ = false;
}

double TrainingClockTracker::elapsedSeconds(const double now_sec) const noexcept {
  return accum_sec_ + (clock_running_ ? std::max(0.0, now_sec - run_start_sec_) : 0.0);
}

void TrainingClockTracker::sampleProgress(
    const double now_sec,
    const int current_iter,
    const bool actively_stepping) {
  if (!actively_stepping) {
    prev_stepping_ = false;
    return;
  }
  if (!prev_stepping_) {
    speed_samples_.clear();
    prev_stepping_ = true;
  }
  const double elapsed = elapsedSeconds(now_sec);
  speed_samples_.emplace_back(elapsed, current_iter);
  while (speed_samples_.size() > 2 && (elapsed - speed_samples_.front().first) > 3.0) {
    speed_samples_.pop_front();
  }
  if (speed_samples_.size() >= 2) {
    const double dt = speed_samples_.back().first - speed_samples_.front().first;
    const int di = speed_samples_.back().second - speed_samples_.front().second;
    if (dt >= 0.35 && di > 0) {
      recent_iters_per_sec_ = static_cast<double>(di) / dt;
    }
  }
}

TrainingStats TrainingSession::stats() const {
  bool roi_cropped = false;
  {
    std::shared_lock<std::shared_mutex> mlk(model_mutex_);
    if (trainer_) {
      roi_cropped = trainer_->is_roi_cropped();
    }
  }
  std::lock_guard<std::mutex> lk(state_mutex_);
  const int eff_total = (state_ == SessionState::DatasetReady) ? config_.iterations : total_iters_;
  return TrainingStats{
      .state = state_,
      .session_start_iter = clock_tracker_.sessionStartIter(),
      .iteration = current_iter_,
      .total_iterations = eff_total,
      .loss = last_loss_,
      .splat_count = active_splats_,
      .elapsed_seconds = clock_tracker_.elapsedSeconds(steadyNowSec()),
      .recent_iters_per_sec = clock_tracker_.recentItersPerSec(),
      .last_error = last_error_,
      .finalizing_stage = finalizing_stage_,
      .has_skybox = config_.use_skybox && !locked_closed_black_,
      .has_appearance = config_.use_exposure_correction,
      .eval_enabled = last_run_enable_eval_,
      .eval_interval = last_run_eval_interval_,
      .is_evaluating = eval_in_progress_.load(std::memory_order_acquire),
      .is_roi_cropped = roi_cropped,
      .last_eval = last_eval_,
  };
}

TrainingPerfSnapshot TrainingSession::perfSnapshot() const {
  TrainingPerfSnapshot snap{};
  {
    std::shared_lock<std::shared_mutex> mlk(model_mutex_);
    if (trainer_) {
      snap.has_trainer = true;
      snap.trainer_mem = trainer_->memory_breakdown();
      snap.gpu_timing = trainer_->step_timing();
    }
    if (prefetcher_) {
      snap.prefetcher_gpu_bytes = prefetcher_->gpu_memory_bytes();
      snap.prefetcher_ram_cache_bytes = prefetcher_->cached_jpeg_bytes();
    }
  }
  {
    std::lock_guard<std::mutex> lk(state_mutex_);
    snap.wall_step_ms = wall_step_ms_ema_;
    snap.prefetch_wait_ms = prefetch_wait_ms_ema_;
  }
  return snap;
}

int TrainingSession::manualEvalViewCount() const noexcept {
  std::shared_lock<std::shared_mutex> mlk(model_mutex_);
  if (trainer_) {
    return static_cast<int>(trainer_->eval_indices().size());
  }
  return 0;
}

bool TrainingSession::manualEvalIsEvalAll() const noexcept {
  std::shared_lock<std::shared_mutex> mlk(model_mutex_);
  if (trainer_) {
    return trainer_->config().eval_all;
  }
  return config_.eval_all;
}

bool TrainingSession::isModelRoiCropped() const noexcept {
  std::shared_lock<std::shared_mutex> mlk(model_mutex_);
  return trainer_ ? trainer_->is_roi_cropped() : false;
}

void TrainingSession::applyInitialSkipEvalPreference() noexcept {
  config_.eval_all = true;
  refreshCameraCounts();
  loaded_fingerprint_ = captureFingerprint();
}

void TrainingSession::cancelManualEval() noexcept {
  if (!eval_in_progress_.load(std::memory_order_acquire)) {
    return;
  }
  eval_cancel_requested_.store(true, std::memory_order_release);
  std::lock_guard<std::mutex> lk(state_mutex_);
  finalizing_stage_ = "正在取消评估...";
}

ManualEvalCompletion TrainingSession::consumeManualEvalCompletion() {
  std::lock_guard<std::mutex> lk(state_mutex_);
  if (!pending_eval_completion_.has_value()) {
    return {};
  }
  ManualEvalCompletion out = std::move(*pending_eval_completion_);
  pending_eval_completion_.reset();
  return out;
}

bool TrainingSession::startManualEval(bool save_summary_json, std::string& error_out) {
  if (isLoading()) {
    error_out = "正在加载资源，请稍后再评估";
    return false;
  }
  if (isExporting()) {
    error_out = "正在导出模型，请等待导出完成后再评估";
    return false;
  }
  if (isEvaluating()) {
    error_out = "已有评估任务正在执行";
    return false;
  }
  if (!hasTrainer()) {
    error_out = "当前没有可评估的训练模型";
    return false;
  }

  SessionState cur_state = SessionState::Idle;
  int eval_iter = 0;
  float eval_loss = 0.0f;
  double eval_elapsed = 0.0;
  std::filesystem::path out_dir;
  {
    std::unique_lock<std::mutex> st_lk(state_mutex_);
    if (state_ == SessionState::Paused && !train_loop_paused_) {
      pause_cv_.wait(st_lk, [&]() {
        return train_loop_paused_ || state_ != SessionState::Paused;
      });
    }
    cur_state = state_;
    if (cur_state != SessionState::Paused &&
        cur_state != SessionState::Completed &&
        cur_state != SessionState::Stopped) {
      error_out = "请先暂停或等待训练结束后再手动评估";
      return false;
    }
    eval_iter = current_iter_;
    eval_loss = last_loss_;
    eval_elapsed = clock_tracker_.elapsedSeconds(steadyNowSec());
    out_dir = last_run_output_dir_;
  }

  int total_views = 0;
  bool roi_cropped = false;
  {
    std::shared_lock<std::shared_mutex> mlk(model_mutex_);
    if (!trainer_ || !prefetcher_) {
      error_out = "训练器或数据预取器已释放，无法手动评估";
      return false;
    }
    total_views = static_cast<int>(trainer_->eval_indices().size());
    roi_cropped = trainer_->is_roi_cropped();
  }
  if (total_views <= 0) {
    error_out = "没有可评估的视角";
    return false;
  }

  if (eval_thread_.joinable()) {
    eval_thread_.join();
  }

  eval_cancel_requested_.store(false, std::memory_order_release);
  eval_in_progress_.store(true, std::memory_order_release);
  {
    std::lock_guard<std::mutex> st_lk(state_mutex_);
    finalizing_stage_ = std::format("正在手动评估 (0/{} 帧)...", total_views);
  }

  eval_thread_ = std::jthread(
      [this, save_summary_json, cur_state, eval_iter, eval_loss, eval_elapsed, out_dir,
       total_views, roi_cropped](std::stop_token st) {
        const auto t0 = std::chrono::steady_clock::now();
        struct EvalGuard {
          TrainingSession* self;
          ~EvalGuard() {
            {
              std::lock_guard<std::mutex> lk(self->state_mutex_);
              self->finalizing_stage_.clear();
            }
            self->eval_in_progress_.store(false, std::memory_order_release);
            self->eval_cancel_requested_.store(false, std::memory_order_release);
            self->pause_cv_.notify_all();
          }
        } guard{this};

        auto set_stage = [&](std::string s) {
          std::lock_guard<std::mutex> lk(state_mutex_);
          finalizing_stage_ = std::move(s);
        };

        try {
          std::shared_lock<std::shared_mutex> mlk(model_mutex_);
          if (!trainer_ || !prefetcher_) {
            std::lock_guard<std::mutex> lk(state_mutex_);
            pending_eval_completion_ = ManualEvalCompletion{
                .completed = true,
                .cancelled = false,
                .success = false,
                .iter = eval_iter,
                .elapsed_sec = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - t0)
                                   .count(),
                .summary = std::nullopt,
                .error = "训练器已释放，无法完成评估",
            };
            return;
          }

          std::shared_lock<std::shared_mutex> access_lk(trainer_->model_access_mutex());
          if (!trainer_->has_perceptual_weights()) {
            std::string eval_warn;
            if (auto pf_w = trainer_->preflight_eval_weights({}, false, eval_warn); !pf_w) {
              log::error("Perceptual eval weights invalid ({}); skipping LPIPS/DISTS in manual eval",
                         pf_w.error());
              std::lock_guard<std::mutex> lk(state_mutex_);
              pending_perceptual_warning_ =
                  "感知评估权重校验失败，本次评估将跳过 LPIPS/DISTS（详情见日志）";
            } else if (!eval_warn.empty()) {
              log::warn("{}", eval_warn);
            }
          }

          log::info("Starting manual eval ({} views, iter={}{})",
                    total_views, eval_iter,
                    roi_cropped ? ", 已应用 ROI 裁切，评估当前最终模型" : "");

          const cudaStream_t tr_stream = trainer_->stream();
          if (tr_stream != nullptr) {
            GSPLAT_CUDA_CHECK(cudaStreamSynchronize(tr_stream));
          }

          bool cancelled = false;
          auto ev_res = trainer_->evaluate(
              *prefetcher_, tr_stream,
              [&](int done_v, int tot_v) {
                if (!eval_cancel_requested_.load(std::memory_order_acquire)) {
                  set_stage(std::format("正在手动评估 ({}/{} 帧)...", done_v, tot_v));
                }
              },
              [&]() {
                return eval_cancel_requested_.load(std::memory_order_acquire) || st.stop_requested();
              },
              &cancelled);
          if (tr_stream != nullptr) {
            (void)cudaStreamSynchronize(tr_stream);
          }
          const double elapsed = std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - t0)
                                     .count();

          if (cancelled) {
            log::info("Manual eval cancelled after {:.1f}s", elapsed);
            std::lock_guard<std::mutex> lk(state_mutex_);
            pending_eval_completion_ = ManualEvalCompletion{
                .completed = true,
                .cancelled = true,
                .success = false,
                .iter = eval_iter,
                .elapsed_sec = elapsed,
                .summary = std::nullopt,
                .error = {},
            };
            return;
          }

          if (!ev_res) {
            log::warn("Manual eval failed: {}", ev_res.error());
            std::lock_guard<std::mutex> lk(state_mutex_);
            pending_eval_completion_ = ManualEvalCompletion{
                .completed = true,
                .cancelled = false,
                .success = false,
                .iter = eval_iter,
                .elapsed_sec = elapsed,
                .summary = std::nullopt,
                .error = ev_res.error(),
            };
            return;
          }

          log_eval_summary(std::format("Manual Eval @ iter {}", eval_iter), *ev_res);
          const auto rec = eval_summary_to_record(eval_iter, *ev_res);
          const EvalResultSummary summary_out{
              ev_res->mean_psnr, ev_res->mean_ssim, ev_res->mean_l1, ev_res->num_views,
              ev_res->mean_flip, ev_res->mean_flip_p95, ev_res->num_flip_views > 0,
              ev_res->mean_lpips, ev_res->mean_dists, ev_res->num_perceptual_views > 0,
              ev_res->mean_depth_mae_m, ev_res->num_depth_views > 0,
              ev_res->mean_hole_ratio_95, ev_res->num_alpha_views > 0};

          std::vector<EvalHistoryRecord> records_snap;
          {
            std::lock_guard<std::mutex> lk(state_mutex_);
            eval_records_.push_back(rec);
            records_snap = eval_records_;
            last_eval_ = summary_out;
            pending_eval_points_.push_back(eval_record_to_point(rec));
          }

          if (save_summary_json && !out_dir.empty()) {
            const auto dst = out_dir / "eval_summary.json";
            const bool has_bg =
                trainer_->config().use_skybox && !trainer_->skybox().locked_closed_black;
            const char* status_str =
                (cur_state == SessionState::Completed) ? "completed" : "manual_eval";
            if (auto ev_st = write_eval_summary_json(
                    dst, eval_iter, eval_elapsed,
                    static_cast<uint64_t>(trainer_->model().active_count()), has_bg,
                    eval_loss, trainer_->config().eval_all, *ev_res, status_str, &records_snap);
                !ev_st) {
              log::warn("Failed writing manual eval_summary.json: {}", ev_st.error());
            }
          }

          std::lock_guard<std::mutex> lk(state_mutex_);
          pending_eval_completion_ = ManualEvalCompletion{
              .completed = true,
              .cancelled = false,
              .success = true,
              .iter = eval_iter,
              .elapsed_sec = elapsed,
              .summary = summary_out,
              .error = {},
          };
        } catch (const std::exception& e) {
          log::error("Manual eval worker exception: {}", e.what());
          std::lock_guard<std::mutex> lk(state_mutex_);
          pending_eval_completion_ = ManualEvalCompletion{
              .completed = true,
              .cancelled = false,
              .success = false,
              .iter = eval_iter,
              .elapsed_sec = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count(),
              .summary = std::nullopt,
              .error = e.what(),
          };
        } catch (...) {
          log::error("Manual eval worker encountered an unknown exception");
          std::lock_guard<std::mutex> lk(state_mutex_);
          pending_eval_completion_ = ManualEvalCompletion{
              .completed = true,
              .cancelled = false,
              .success = false,
              .iter = eval_iter,
              .elapsed_sec = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count(),
              .summary = std::nullopt,
              .error = "Unknown manual eval exception",
          };
        }
      });
  return true;
}

ModelSummary TrainingSession::modelSummary() const {
  ModelSummary ms;
  {
    std::lock_guard<std::mutex> st_lk(state_mutex_);
    ms.splat_count = active_splats_;
    ms.sb_lobes = cached_sb_lobes_;
    ms.has_skybox = cached_has_skybox_;
    ms.is_point_cloud = cached_is_point_cloud_;
    ms.has_appearance = has_trainer_.load(std::memory_order_acquire) && config_.use_exposure_correction;
  }
  ms.sh_degree = config_.sh_degree;
  ms.source_name = sourceTitle();
  return ms;
}

void TrainingSession::clearError() {
  std::lock_guard<std::mutex> lk(state_mutex_);
  last_error_.clear();
}

std::string TrainingSession::consumePerceptualWarning() {
  std::lock_guard<std::mutex> lk(state_mutex_);
  return std::exchange(pending_perceptual_warning_, {});
}

void TrainingSession::clearLogs() {
  log::clear_history();
  log_lines_.clear();
  total_log_count_ = 0;
  bool dummy_reset = false;
  (void)log::fetch_since(last_log_gen_, dummy_reset);
}

std::string TrainingSession::sourceTitle() const {
  if (!data_path_.empty()) return path_to_utf8(data_path_.filename());
  if (!standalone_path_.empty()) return path_to_utf8(standalone_path_.filename());
  return {};
}

}  // namespace geosun::splat::app
