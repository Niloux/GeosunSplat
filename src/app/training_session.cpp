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

}  // namespace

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

void TrainingSession::clearLoadedScene() {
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
  if (!output_path_explicit_) {
    output_path_.clear();
  }
  standalone_path_.clear();
  supervision_pack_path_.clear();
  frames_.clear();
  points_xyz_.clear();
  points_rgb_.clear();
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
    train_elapsed_sec_ = 0.0;
    recent_iters_per_sec_ = 0.0;
    speed_samples_.clear();
    last_eval_.reset();
    pending_eval_points_.clear();
    last_error_.clear();
    pending_perceptual_warning_.clear();
  }
}

void TrainingSession::shutdown() {
  joinLoadWorker();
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
    if (!output_path_explicit_ || output_path_.empty()) {
      output_path_ = data_path_ / "output";
      output_path_explicit_ = false;
    }
    policy_defaults_ = done->policy_config;
    supervision_pack_path_ = done->supervision_pack_path;
    frames_ = std::move(done->frames);
    points_xyz_ = std::move(done->points_xyz);
    points_rgb_ = std::move(done->points_rgb);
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

bool TrainingSession::startTraining(std::string& error_out) {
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
  if (frames_.empty() || points_xyz_.empty()) {
    error_out = "No dataset loaded";
    return false;
  }
  if (auto st = validate_train_config(config_); !st) {
    error_out = st.error();
    return false;
  }

  joinTrainWorker();

  const TrainConfig cfg_snap = config_;
  const OrientedCropBox cropbox_snap = cropbox_;
  const std::vector<CameraFrameMeta> frames_snap = frames_;
  const std::vector<float> pts_xyz_snap = points_xyz_;
  const std::vector<uint8_t> pts_rgb_snap = points_rgb_;
  const std::filesystem::path pack_path_snap = supervision_pack_path_;
  const bool locked_black_snap = locked_closed_black_;
  const int64_t initial_pts_count = static_cast<int64_t>(pts_xyz_snap.size() / 3);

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
  last_recorded_iter_ = -1;
  stop_requested_.store(false, std::memory_order_release);
  pause_requested_.store(false, std::memory_order_release);
  has_trainer_.store(false, std::memory_order_release);
  has_unexported_result_.store(false, std::memory_order_release);

  {
    std::lock_guard<std::mutex> lk(load_mutex_);
    loading_status_ = LoadingStatus{true, "正在初始化训练...", path_to_utf8(data_path_)};
  }
  {
    std::lock_guard<std::mutex> st_lk(state_mutex_);
    state_ = SessionState::Training;
    current_iter_ = 0;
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
    cached_is_point_cloud_ = (initial_pts_count > 0);
    train_elapsed_sec_ = 0.0;
    recent_iters_per_sec_ = 0.0;
    speed_samples_.clear();
    last_eval_.reset();
    pending_eval_points_.clear();
    last_error_.clear();
    pending_perceptual_warning_.clear();
  }

  const int val_cam_snap = val_cam_count_;
  {
    std::lock_guard<std::mutex> st_lk(state_mutex_);
    train_loop_paused_ = false;
  }

  train_thread_ = std::jthread(
      [this, cfg_snap, cropbox_snap, frames_snap, pts_xyz_snap, pts_rgb_snap,
       pack_path_snap, locked_black_snap, val_cam_snap](std::stop_token st) {
        auto fail_init = [&](const std::string& msg) {
          {
            std::lock_guard<std::mutex> lk(load_mutex_);
            loading_status_.active = false;
          }
          {
            std::lock_guard<std::mutex> st_lk(state_mutex_);
            train_loop_paused_ = false;
            state_ = SessionState::Failed;
            last_error_ = msg;
          }
          pause_cv_.notify_all();
          log::error("Training initialization failed: {}", msg);
        };

        try {
          auto pf = std::make_unique<FramePrefetcher>();
          PrefetcherOptions pf_opts{};
          pf_opts.resize_factor = cfg_snap.resize_factor;
          pf_opts.max_width = cfg_snap.max_width;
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

          GaussianModel init_model;
          init_model.init_from_points(pts_xyz_snap, pts_rgb_snap, cfg_snap.sb_lobes, 0.50f);

          auto tr = std::make_unique<Trainer>();
          if (auto init_st = tr->init(
                  cfg_snap, cropbox_snap, frames_snap, std::move(init_model), locked_black_snap);
              !init_st) {
            pf->close();
            fail_init(init_st.error());
            return;
          }

          {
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

          {
            std::unique_lock<std::shared_mutex> mlk(model_mutex_);
            standalone_model_.reset();
            standalone_skybox_.reset();
            trainer_ = std::move(tr);
            prefetcher_ = std::move(pf);
          }

          const int64_t init_splats = static_cast<int64_t>(trainer_->model().count());
          const int init_sb = trainer_->model().num_sb_lobes;
          const bool init_sky = cfg_snap.use_skybox && !trainer_->skybox().locked_closed_black;
          has_trainer_.store(true, std::memory_order_release);
          has_splats_.store(init_splats > 0, std::memory_order_release);
          training_render_dirty_.store(true, std::memory_order_release);
          {
            std::lock_guard<std::mutex> lk(load_mutex_);
            loading_status_.active = false;
          }
          {
            std::lock_guard<std::mutex> st_lk(state_mutex_);
            active_splats_ = init_splats;
            cached_sb_lobes_ = init_sb;
            cached_has_skybox_ = init_sky;
            cached_is_point_cloud_ = false;
            train_elapsed_sec_ = 0.0;
            speed_samples_.clear();
          }

          std::mt19937 rng(static_cast<uint32_t>(cfg_snap.seed));
          std::vector<uint32_t> epoch = trainer_->train_indices();
          std::vector<uint32_t> schedule;
          schedule.reserve(static_cast<size_t>(cfg_snap.iterations));
          for (int it = 0; it < cfg_snap.iterations; ++it) {
            const size_t pos = static_cast<size_t>(it) % epoch.size();
            if (pos == 0) std::shuffle(epoch.begin(), epoch.end(), rng);
            schedule.push_back(epoch[pos]);
          }
          prefetcher_->enqueue_schedule(schedule);

          bool failed = false;
          std::string fail_msg;

          const cudaStream_t tr_stream = trainer_->stream();
          for (int it = 0; it < cfg_snap.iterations; ++it) {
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
                  return !pause_requested_.load(std::memory_order_acquire) ||
                         stop_requested_.load(std::memory_order_acquire) ||
                         st.stop_requested();
                });
                train_loop_paused_ = false;
                pause_cv_.notify_all();
              }
            }
            if (stop_requested_.load(std::memory_order_acquire) || st.stop_requested()) {
              break;
            }

            FrameBatchGpu batch{};
            std::string ferr;
            if (!prefetcher_->next_frame(batch, ferr, tr_stream)) {
              failed = true;
              fail_msg = "next_frame failed: " + ferr;
              break;
            }

            auto step_res = trainer_->step_frame(it, schedule[static_cast<size_t>(it)], batch, tr_stream);
            if (!step_res) {
              (void)cudaStreamSynchronize(tr_stream);
              (void)cudaGetLastError();
              failed = true;
              fail_msg = step_res.error();
              break;
            }
            const TrainStepMetrics metrics = *step_res;

            if (!std::isfinite(metrics.total_loss)) {
              failed = true;
              fail_msg = std::format("Non-finite loss at iteration {}", it + 1);
              break;
            }

            has_splats_.store(metrics.active_splats > 0, std::memory_order_release);
            training_render_dirty_.store(true, std::memory_order_release);
            {
              std::lock_guard<std::mutex> st_lk(state_mutex_);
              current_iter_ = it + 1;
              last_loss_ = metrics.total_loss;
              last_photo_loss_ = metrics.photometric_loss;
              last_depth_loss_ = metrics.depth_loss;
              last_normal_loss_ = metrics.normal_loss;
              last_distortion_loss_ = metrics.distortion_loss;
              last_reg_loss_ = metrics.reg_loss;
              active_splats_ = metrics.active_splats;
            }

            const int completed_it = it + 1;
            if (completed_it < cfg_snap.iterations && val_cam_snap > 0 &&
                (completed_it % 5000 == 0)) {
              GSPLAT_CUDA_CHECK(cudaStreamSynchronize(tr_stream));
              std::shared_lock<std::shared_mutex> access_lk(trainer_->model_access_mutex());
              auto ev_res = trainer_->evaluate(*prefetcher_, tr_stream);
              GSPLAT_CUDA_CHECK(cudaStreamSynchronize(tr_stream));
              if (ev_res) {
                std::string ev_msg = std::format(
                    "Eval @ iter {}: views={}, PSNR={:.4f} dB, SSIM={:.4f}, L1={:.4f}",
                    completed_it, ev_res->num_views, ev_res->mean_psnr,
                    ev_res->mean_ssim, ev_res->mean_l1);
                if (ev_res->num_flip_views > 0) {
                  ev_msg += std::format(", FLIP={:.4f}(p95={:.4f})",
                                        ev_res->mean_flip, ev_res->mean_flip_p95);
                }
                if (ev_res->num_perceptual_views > 0) {
                  ev_msg += std::format(", LPIPS={:.4f}, DISTS={:.4f}",
                                        ev_res->mean_lpips, ev_res->mean_dists);
                }
                if (ev_res->num_depth_views > 0) {
                  ev_msg += std::format(", DepthMAE={:.4f}m", ev_res->mean_depth_mae_m);
                }
                if (ev_res->num_alpha_views > 0) {
                  ev_msg += std::format(", Hole<95%={:.2f}%", ev_res->mean_hole_ratio_95 * 100.0f);
                }
                log::info("{}", ev_msg);
                std::lock_guard<std::mutex> st_lk(state_mutex_);
                last_eval_ = EvalResultSummary{
                    ev_res->mean_psnr, ev_res->mean_ssim, ev_res->mean_l1, ev_res->num_views,
                    ev_res->mean_flip, ev_res->mean_flip_p95, ev_res->num_flip_views > 0,
                    ev_res->mean_lpips, ev_res->mean_dists, ev_res->num_perceptual_views > 0,
                    ev_res->mean_depth_mae_m, ev_res->num_depth_views > 0,
                    ev_res->mean_hole_ratio_95, ev_res->num_alpha_views > 0};
                pending_eval_points_.push_back(EvalHistoryPoint{
                    static_cast<float>(completed_it), ev_res->mean_psnr,
                    ev_res->mean_ssim, ev_res->mean_l1,
                    ev_res->mean_flip, ev_res->mean_flip_p95, ev_res->num_flip_views > 0,
                    ev_res->mean_lpips, ev_res->mean_dists, ev_res->num_perceptual_views > 0,
                    ev_res->mean_depth_mae_m, ev_res->num_depth_views > 0,
                    ev_res->mean_hole_ratio_95, ev_res->num_alpha_views > 0});
              }
            }
          }

          if (!failed && !stop_requested_.load(std::memory_order_acquire) && !st.stop_requested()) {
            GSPLAT_CUDA_CHECK(cudaStreamSynchronize(tr_stream));
            trainer_->release_viewer_snapshot_buffers();
            {
              std::shared_lock<std::shared_mutex> access_lk(trainer_->model_access_mutex());
              auto ev_res = trainer_->evaluate(*prefetcher_, tr_stream);
              GSPLAT_CUDA_CHECK(cudaStreamSynchronize(tr_stream));
              if (ev_res) {
                std::string ev_msg = std::format(
                    "Eval @ iter {}: views={}, PSNR={:.4f} dB, SSIM={:.4f}, L1={:.4f}",
                    cfg_snap.iterations, ev_res->num_views, ev_res->mean_psnr,
                    ev_res->mean_ssim, ev_res->mean_l1);
                if (ev_res->num_flip_views > 0) {
                  ev_msg += std::format(", FLIP={:.4f}(p95={:.4f})",
                                        ev_res->mean_flip, ev_res->mean_flip_p95);
                }
                if (ev_res->num_perceptual_views > 0) {
                  ev_msg += std::format(", LPIPS={:.4f}, DISTS={:.4f}",
                                        ev_res->mean_lpips, ev_res->mean_dists);
                }
                if (ev_res->num_depth_views > 0) {
                  ev_msg += std::format(", DepthMAE={:.4f}m", ev_res->mean_depth_mae_m);
                }
                if (ev_res->num_alpha_views > 0) {
                  ev_msg += std::format(", Hole<95%={:.2f}%", ev_res->mean_hole_ratio_95 * 100.0f);
                }
                log::info("{}", ev_msg);
                std::lock_guard<std::mutex> st_lk(state_mutex_);
                last_eval_ = EvalResultSummary{
                    ev_res->mean_psnr, ev_res->mean_ssim, ev_res->mean_l1, ev_res->num_views,
                    ev_res->mean_flip, ev_res->mean_flip_p95, ev_res->num_flip_views > 0,
                    ev_res->mean_lpips, ev_res->mean_dists, ev_res->num_perceptual_views > 0,
                    ev_res->mean_depth_mae_m, ev_res->num_depth_views > 0,
                    ev_res->mean_hole_ratio_95, ev_res->num_alpha_views > 0};
                pending_eval_points_.push_back(EvalHistoryPoint{
                    static_cast<float>(cfg_snap.iterations), ev_res->mean_psnr,
                    ev_res->mean_ssim, ev_res->mean_l1,
                    ev_res->mean_flip, ev_res->mean_flip_p95, ev_res->num_flip_views > 0,
                    ev_res->mean_lpips, ev_res->mean_dists, ev_res->num_perceptual_views > 0,
                    ev_res->mean_depth_mae_m, ev_res->num_depth_views > 0,
                    ev_res->mean_hole_ratio_95, ev_res->num_alpha_views > 0});
              }
            }
            if (trainer_->config().crop_to_cropbox && trainer_->cropbox().enabled) {
              const int cropped_active = trainer_->apply_cropbox_roi(tr_stream);
              GSPLAT_CUDA_CHECK(cudaStreamSynchronize(tr_stream));
              has_splats_.store(cropped_active > 0, std::memory_order_release);
              training_render_dirty_.store(true, std::memory_order_release);
              std::lock_guard<std::mutex> st_lk(state_mutex_);
              active_splats_ = cropped_active;
            }
          } else {
            (void)cudaStreamSynchronize(tr_stream);
            (void)cudaGetLastError();
            trainer_->release_viewer_snapshot_buffers();
          }

          {
            std::lock_guard<std::mutex> st_lk(state_mutex_);
            train_loop_paused_ = false;
            if (failed) {
              state_ = SessionState::Failed;
              last_error_ = fail_msg;
              log::error("Training error: {}", fail_msg);
            } else if (stop_requested_.load(std::memory_order_acquire) || st.stop_requested()) {
              state_ = SessionState::Stopped;
              if (current_iter_ > 0) {
                has_unexported_result_.store(true, std::memory_order_release);
              }
              log::info("Training stopped at iteration {}", current_iter_);
            } else {
              state_ = SessionState::Completed;
              if (current_iter_ > 0) {
                has_unexported_result_.store(true, std::memory_order_release);
              }
              log::info("Training completed ({} iterations)", current_iter_);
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
            train_loop_paused_ = false;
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
            train_loop_paused_ = false;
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

void TrainingSession::pauseTraining() {
  if (isExporting()) {
    std::lock_guard<std::mutex> st_lk(state_mutex_);
    if (state_ == SessionState::Paused) {
      log::warn("Export is in progress; wait for export to finish before resuming training");
      return;
    }
  }
  {
    std::lock_guard<std::mutex> st_lk(state_mutex_);
    if (state_ == SessionState::Training) {
      pause_requested_.store(true, std::memory_order_release);
      state_ = SessionState::Paused;
    } else if (state_ == SessionState::Paused) {
      pause_requested_.store(false, std::memory_order_release);
      state_ = SessionState::Training;
    }
  }
  pause_cv_.notify_all();
}

void TrainingSession::stopTraining() {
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
    train_elapsed_sec_ = 0.0;
    recent_iters_per_sec_ = 0.0;
    speed_samples_.clear();
    last_eval_.reset();
    pending_eval_points_.clear();
    last_error_.clear();
    state_ = frames_.empty()
                 ? (standalone_model_ ? SessionState::StandaloneReady : SessionState::Idle)
                 : SessionState::DatasetReady;
  }
  return true;
}

void TrainingSession::pollUpdates(double dt_seconds) {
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
  std::lock_guard<std::mutex> st_lk(state_mutex_);
  if (state_ == SessionState::Training && !busy_loading) {
    train_elapsed_sec_ += std::max(0.0, dt_seconds);
    speed_samples_.emplace_back(train_elapsed_sec_, current_iter_);
    while (speed_samples_.size() > 2 &&
           (train_elapsed_sec_ - speed_samples_.front().first) > 3.0) {
      speed_samples_.pop_front();
    }
    if (speed_samples_.size() >= 2) {
      const double dt = speed_samples_.back().first - speed_samples_.front().first;
      const int di = speed_samples_.back().second - speed_samples_.front().second;
      if (dt > 0.05 && di >= 0) {
        recent_iters_per_sec_ = static_cast<double>(di) / dt;
      }
    }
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

TrainingStats TrainingSession::stats() const {
  std::lock_guard<std::mutex> lk(state_mutex_);
  const int eff_total = (state_ == SessionState::DatasetReady) ? config_.iterations : total_iters_;
  return TrainingStats{
      .state = state_,
      .iteration = current_iter_,
      .total_iterations = eff_total,
      .loss = last_loss_,
      .splat_count = active_splats_,
      .elapsed_seconds = train_elapsed_sec_,
      .recent_iters_per_sec = recent_iters_per_sec_,
      .last_error = last_error_,
      .has_skybox = config_.use_skybox && !locked_closed_black_,
      .has_appearance = config_.use_exposure_correction,
      .last_eval = last_eval_,
  };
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
