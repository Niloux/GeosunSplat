/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "engine/trainer.hpp"

#include "base/cuda_check.hpp"
#include "base/log.hpp"
#include "io/scene_bundle.h"
#include "io/scene_policy.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <thread>

namespace geosun::splat {
namespace {

void compute_camera_center(const CameraFrameMeta& meta, float out_c[3]) {
  // X_c = R * X_w + t  =>  C_w = -R^T * t
  for (int i = 0; i < 3; ++i) {
    out_c[i] = -(meta.R_w2c[0 * 3 + i] * meta.t_w2c[0] +
                 meta.R_w2c[1 * 3 + i] * meta.t_w2c[1] +
                 meta.R_w2c[2 * 3 + i] * meta.t_w2c[2]);
  }
}

raster::CameraViewPod build_raster_cam(const CameraFrameMeta& meta, int w, int h) {
  raster::CameraViewPod cam{};
  cam.model_id = meta.model_id;
  cam.width = w;
  cam.height = h;
  const float sx = (meta.width > 0) ? (float(w) / float(meta.width)) : 1.0f;
  const float sy = (meta.height > 0) ? (float(h) / float(meta.height)) : 1.0f;
  cam.fx = meta.fx * sx;
  cam.fy = meta.fy * sy;
  cam.cx = meta.cx * sx;
  cam.cy = meta.cy * sy;
  std::memcpy(cam.dist, meta.dist, sizeof(cam.dist));
  cam.max_theta = (cam.model_id == 5)
                      ? raster::compute_fisheye_max_theta(cam.dist)
                      : 3.14159265358979323846f;
  std::memcpy(cam.R_w2c, meta.R_w2c, sizeof(cam.R_w2c));
  std::memcpy(cam.t_w2c, meta.t_w2c, sizeof(cam.t_w2c));
  cam.has_rolling_shutter = meta.has_rolling_shutter;
  cam.rs_readout_rows = meta.rs_readout_rows;
  std::memcpy(cam.rs_rot, meta.rs_rot, sizeof(cam.rs_rot));
  std::memcpy(cam.rs_trans, meta.rs_trans, sizeof(cam.rs_trans));
  return cam;
}

}  // namespace

Status Trainer::init(
    const TrainConfig& cfg,
    const OrientedCropBox& cropbox,
    std::vector<CameraFrameMeta> frames,
    GaussianModel initial_model,
    bool locked_closed_black,
    cudaStream_t stream,
    const std::vector<float>* reference_las_xyz,
    const std::filesystem::path& supervision_pack_path,
    const std::vector<float>* sfm_anchor_xyz) {
  if (auto st = validate_train_config(cfg); !st) {
    return st;
  }
  if (frames.empty()) {
    return make_error("Trainer::init requires at least one camera frame");
  }
  if (initial_model.empty()) {
    return make_error("Trainer::init requires a non-empty initial GaussianModel");
  }

  cfg_ = cfg;
  cropbox_ = cropbox;
  frames_ = std::move(frames);
  model_ = std::move(initial_model);
  const float cam_ext = GaussianModel::compute_camera_extent(frames_);
  if (cam_ext > 1e-3f) {
    model_.scene_scale = std::max(model_.scene_scale, cam_ext);
  }
  {
    std::vector<float> h_init_means;
    model_.means.download(h_init_means, stream);
    median_scene_size_ = GaussianModel::compute_median_scene_size(h_init_means);
  }

  if (train_stream_ == nullptr) {
    int least_pri = 0;
    int greatest_pri = 0;
    if (cudaDeviceGetStreamPriorityRange(&least_pri, &greatest_pri) == cudaSuccess &&
        least_pri != greatest_pri) {
      GSPLAT_CUDA_CHECK(
          cudaStreamCreateWithPriority(&train_stream_, cudaStreamNonBlocking, least_pri));
    } else {
      (void)cudaGetLastError();
      GSPLAT_CUDA_CHECK(cudaStreamCreateWithFlags(&train_stream_, cudaStreamNonBlocking));
    }
  }
  const cudaStream_t active_stream = (stream != nullptr) ? stream : train_stream_;

  if (params_ready_event_ == nullptr) {
    GSPLAT_CUDA_CHECK(cudaEventCreateWithFlags(&params_ready_event_, cudaEventDisableTiming));
  }
  for (auto& ev : reader_done_events_) {
    if (ev == nullptr) {
      GSPLAT_CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    }
  }
  params_ready_recorded_ = false;
  reader_done_head_ = 0;
  reader_done_pending_ = 0;

  release_viewer_snapshot_buffers();
  {
    std::lock_guard<std::mutex> snap_lk(snapshot_mutex_);
    for (auto& slot : snapshot_slots_) {
      if (slot.write_done == nullptr) {
        GSPLAT_CUDA_CHECK(cudaEventCreateWithFlags(&slot.write_done, cudaEventDisableTiming));
      }
      if (slot.read_done == nullptr) {
        GSPLAT_CUDA_CHECK(cudaEventCreateWithFlags(&slot.read_done, cudaEventDisableTiming));
      }
    }
  }

  const int max_cap = std::max(cfg_.max_cap, int(model_.count()));
  model_.reserve(size_t(max_cap), active_stream);

  // Partition train/eval splits deterministically along image_path order (balances interleaved cameras)
  train_indices_.clear();
  eval_indices_.clear();
  camera_to_lens_.clear();
  std::vector<std::vector<uint32_t>> frames_by_lens;
  double up_sum[3] = {0.0, 0.0, 0.0};

  for (uint32_t i = 0; i < uint32_t(frames_.size()); ++i) {
    const auto& f = frames_[i];
    auto [it_lens, inserted] = camera_to_lens_.emplace(f.camera_id, int(camera_to_lens_.size()));
    if (inserted) {
      frames_by_lens.emplace_back();
    }
    frames_by_lens[size_t(it_lens->second)].push_back(i);

    // World-space camera up vector: -R^T * [0, 1, 0]^T = (-R[3], -R[4], -R[5])
    up_sum[0] += -double(f.R_w2c[3]);
    up_sum[1] += -double(f.R_w2c[4]);
    up_sum[2] += -double(f.R_w2c[5]);
  }

  // Build per-lens sorted camera trajectory with NaN breaks between lenses so dual-fisheye
  // cameras never link across lenses when constructing adaptive d10 free-space capsules.
  std::vector<float> cam_centers_xyz;
  cam_centers_xyz.reserve((frames_.size() + frames_by_lens.size()) * 3);
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  for (size_t l = 0; l < frames_by_lens.size(); ++l) {
    auto& grp = frames_by_lens[l];
    std::sort(grp.begin(), grp.end(), [&](uint32_t a, uint32_t b) {
      if (frames_[a].image_path != frames_[b].image_path) {
        return frames_[a].image_path < frames_[b].image_path;
      }
      return frames_[a].uid < frames_[b].uid;
    });
    if (l > 0) {
      cam_centers_xyz.push_back(qnan);
      cam_centers_xyz.push_back(qnan);
      cam_centers_xyz.push_back(qnan);
    }
    for (uint32_t idx : grp) {
      float c[3];
      compute_camera_center(frames_[idx], c);
      cam_centers_xyz.push_back(c[0]);
      cam_centers_xyz.push_back(c[1]);
      cam_centers_xyz.push_back(c[2]);
    }
  }

  const std::vector<uint8_t> is_eval =
      compute_eval_split_mask(frames_, cfg_.test_every, cfg_.eval_all);
  for (uint32_t idx = 0; idx < uint32_t(frames_.size()); ++idx) {
    if (is_eval[idx]) {
      eval_indices_.push_back(idx);
    } else {
      train_indices_.push_back(idx);
    }
  }
  const double up_norm = std::sqrt(up_sum[0] * up_sum[0] + up_sum[1] * up_sum[1] + up_sum[2] * up_sum[2]);
  if (up_norm > 1e-6) {
    sky_up_[0] = float(up_sum[0] / up_norm);
    sky_up_[1] = float(up_sum[1] / up_norm);
    sky_up_[2] = float(up_sum[2] / up_norm);
  } else {
    sky_up_[0] = 0.0f;
    sky_up_[1] = -1.0f;
    sky_up_[2] = 0.0f;
  }
  if (train_indices_.empty()) {
    train_indices_.push_back(0);
  }
  if (eval_indices_.empty()) {
    eval_indices_ = train_indices_;
  }

  std::vector<uint8_t> train_frame_mask(frames_.size(), 0);
  for (uint32_t idx : train_indices_) {
    train_frame_mask[idx] = 1;
  }

  skybox_.init(locked_closed_black || !cfg_.use_skybox, active_stream);

  AppearanceConfig app_cfg{};
  app_cfg.enabled = cfg_.use_exposure_correction;
  app_cfg.clamp_output = true;
  app_cfg.grid_start_iter = cfg_.exposure_grid_start_iter;
  app_cfg.glare_start_iter = std::max(1, cfg_.exposure_grid_start_iter / 4);
  app_cfg.total_iterations = cfg_.iterations;
  app_cfg.auto_lr = true;
  app_cfg.num_train_views = int(train_indices_.size());
  app_cfg.reference_lr = cfg_.exposure_lr;
  // Use robust p5 / p95 quantiles across training frames so single-frame outliers
  // (e.g. 0.05 m near floor or 56 m far leak) never collapse CameraLightGrid depth slices.
  std::vector<float> valid_d_mins;
  std::vector<float> valid_d_maxs;
  valid_d_mins.reserve(train_indices_.size());
  valid_d_maxs.reserve(train_indices_.size());
  for (uint32_t idx : train_indices_) {
    const auto& f = frames_[idx];
    if (f.depth_min_m > 0.0f && f.depth_max_m > f.depth_min_m &&
        std::isfinite(f.depth_min_m) && std::isfinite(f.depth_max_m)) {
      valid_d_mins.push_back(f.depth_min_m);
      valid_d_maxs.push_back(f.depth_max_m);
    }
  }
  if (!valid_d_mins.empty()) {
    auto quantile_of = [](std::vector<float>& v, float q) -> float {
      const size_t k = std::min(v.size() - 1, size_t(std::floor(q * float(v.size() - 1))));
      std::nth_element(v.begin(), v.begin() + ptrdiff_t(k), v.end());
      return v[k];
    };
    const float q05_min = quantile_of(valid_d_mins, 0.05f);
    const float q95_max = quantile_of(valid_d_maxs, 0.95f);
    app_cfg.d_min_light = std::clamp(q05_min, 0.25f, 2.0f);
    app_cfg.d_max_light = std::max(q95_max, std::max(10.0f, app_cfg.d_min_light * 4.0f));
  }
  appearance_.init(int(frames_.size()), int(camera_to_lens_.size()), app_cfg, active_stream, &train_frame_mask);

  if (reference_las_xyz != nullptr && reference_las_xyz->size() >= 3) {
    const int ref_n = int(reference_las_xyz->size() / 3);
    GpuBuffer<float> ref_pts_gpu;
    ref_pts_gpu.upload(*reference_las_xyz, active_stream);
    optimizer_.init(max_cap, model_.num_sb_lobes, active_stream);
    mrnf_.init(max_cap, int(model_.count()), int(train_indices_.size()),
               cam_centers_xyz, ref_pts_gpu.data(), 0.0f, active_stream, nullptr, ref_n);
    GSPLAT_CUDA_CHECK(cudaStreamSynchronize(active_stream));
  } else {
    optimizer_.init(max_cap, model_.num_sb_lobes, active_stream);
    mrnf_.init(max_cap, int(model_.count()), int(train_indices_.size()),
               cam_centers_xyz, model_.means.data(), 0.0f, active_stream, model_.free_mask.data());
  }

  // Startup per-camera inverse-depth affine anchoring against visual SfM points (Identity fallback).
  depth_anchors_.assign(frames_.size(), DepthAnchor{});
  if (cfg_.use_depth_loss && cfg_.depth_loss_weight > 0.0f &&
      !supervision_pack_path.empty() && sfm_anchor_xyz != nullptr &&
      sfm_anchor_xyz->size() >= 3 * 64) {
    std::error_code pack_ec;
    if (std::filesystem::exists(supervision_pack_path, pack_ec)) {
      MappedFile pack_map;
      std::string map_err;
      if (pack_map.open(supervision_pack_path, map_err)) {
        const auto t_anchor_start = std::chrono::steady_clock::now();
        const std::span<const float> anchor_pts(*sfm_anchor_xyz);
        const uint8_t* pack_data = pack_map.data();
        const size_t pack_size = pack_map.size();
        const unsigned hw_threads = std::max(1u, std::thread::hardware_concurrency());
        const size_t n_workers = std::min<size_t>(
            std::min<size_t>(hw_threads, 8u), std::max<size_t>(train_indices_.size(), 1u));
        std::atomic<size_t> next_slot{0};

        auto worker = [&]() {
          geosun::SupervisionChunkData chunk;
          std::string dec_err;
          while (true) {
            const size_t slot = next_slot.fetch_add(1, std::memory_order_relaxed);
            if (slot >= train_indices_.size()) break;
            const uint32_t fidx = train_indices_[slot];
            const auto& f = frames_[fidx];
            if (f.pack_bytes == 0 || f.pack_offset + f.pack_bytes > pack_size ||
                !(f.depth_max_m > f.depth_min_m) || !(f.depth_max_m > 0.0f)) {
              continue;
            }
            if (!geosun::TryDecodeSupervisionChunk(
                    pack_data + f.pack_offset, f.pack_bytes, chunk, dec_err)) {
              continue;
            }
            if ((chunk.channels & geosun::kPackChannelDepth) == 0u ||
                chunk.sup_w == 0u || chunk.sup_h == 0u ||
                chunk.depth_u16.size() < size_t(chunk.sup_w) * size_t(chunk.sup_h)) {
              continue;
            }
            const bool has_mask = (chunk.channels & geosun::kPackChannelMask) != 0u &&
                                  chunk.mask_w > 0u && chunk.mask_h > 0u &&
                                  !chunk.mask_packed.empty();
            depth_anchors_[fidx] = fit_camera_depth_anchor_fisheye(
                f, anchor_pts, int(chunk.sup_w), int(chunk.sup_h),
                chunk.depth_u16.data(), nullptr,
                f.depth_min_m, f.depth_max_m, 64,
                has_mask ? chunk.mask_packed.data() : nullptr,
                has_mask ? int(chunk.mask_w) : 0,
                has_mask ? int(chunk.mask_h) : 0);
          }
        };

        std::vector<std::thread> threads;
        threads.reserve(n_workers);
        for (size_t w = 0; w < n_workers; ++w) threads.emplace_back(worker);
        for (auto& th : threads) th.join();

        std::vector<float> as, bs, corrs;
        for (uint32_t fidx : train_indices_) {
          const auto& da = depth_anchors_[fidx];
          if (da.valid) {
            as.push_back(da.a);
            bs.push_back(da.b);
            corrs.push_back(da.corr);
          }
        }
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t_anchor_start)
                              .count();
        const size_t n_valid = as.size();
        const size_t n_id = train_indices_.size() - n_valid;
        if (n_valid > 0) {
          auto med_of = [](std::vector<float>& v) {
            std::nth_element(v.begin(), v.begin() + ptrdiff_t(v.size() / 2), v.end());
            return v[v.size() / 2];
          };
          geosun::splat::log::info(
              "DepthAnchor startup fit: {}/{} train views anchored (median a={:.3f}, b={:+.4f}, "
              "corr={:.3f}), {} Identity fallback ({:.0f} ms)",
              n_valid, train_indices_.size(),
              med_of(as), med_of(bs), med_of(corrs), n_id, ms);
        } else {
          geosun::splat::log::info(
              "DepthAnchor startup fit: 0/{} views anchored, all Identity fallback ({:.0f} ms)",
              train_indices_.size(), ms);
        }
      }
    }
  }

  ensure_splat_buffers(max_cap, active_stream);

  h_loss_scalars_.resize(10);
  std::memset(h_loss_scalars_.data(), 0, h_loss_scalars_.bytes());
  if (ev_scalars_ready_ == nullptr) {
    GSPLAT_CUDA_CHECK(cudaEventCreateWithFlags(&ev_scalars_ready_, cudaEventDisableTiming));
  }
  scalars_in_flight_ = false;
  cached_photo_loss_ = 0.0f;
  cached_depth_loss_ = 0.0f;
  cached_normal_loss_ = 0.0f;
  cached_distortion_loss_ = 0.0f;
  cached_reg_loss_ = 0.0f;
  cached_dc_max_rgb_ = 1.0f;
  start_iter_ = 0;

  if (!events_ready_) {
    GSPLAT_CUDA_CHECK(cudaEventCreate(&ev_start_));
    GSPLAT_CUDA_CHECK(cudaEventCreate(&ev_raster_fwd_));
    GSPLAT_CUDA_CHECK(cudaEventCreate(&ev_app_fwd_));
    GSPLAT_CUDA_CHECK(cudaEventCreate(&ev_losses_));
    GSPLAT_CUDA_CHECK(cudaEventCreate(&ev_app_bwd_));
    GSPLAT_CUDA_CHECK(cudaEventCreate(&ev_raster_bwd_));
    GSPLAT_CUDA_CHECK(cudaEventCreate(&ev_opt_reg_));
    GSPLAT_CUDA_CHECK(cudaEventCreate(&ev_mrnf_start_));
    GSPLAT_CUDA_CHECK(cudaEventCreate(&ev_mrnf_end_));
    GSPLAT_CUDA_CHECK(cudaEventCreate(&ev_morton_start_));
    GSPLAT_CUDA_CHECK(cudaEventCreate(&ev_morton_end_));
    events_ready_ = true;
  }
  profile_in_flight_ = false;
  profile_iter_ = -1;
  profile_splats_ = 0;
  profile_log_info_ = false;
  mrnf_timing_in_flight_ = false;
  mrnf_timing_iter_ = -1;
  morton_timing_in_flight_ = false;
  roi_cropped_.store(false, std::memory_order_release);
  {
    std::lock_guard<std::mutex> tlk(telemetry_mutex_);
    step_timing_ = StepTimingBreakdown{};
  }
  update_memory_breakdown();
  record_params_ready(active_stream);
  viewer_waiters_.store(0u, std::memory_order_release);
  return {};
}

Trainer::~Trainer() {
  if (train_stream_ != nullptr) {
    (void)cudaStreamSynchronize(train_stream_);
  }
  release_viewer_snapshot_buffers();
  {
    std::lock_guard<std::mutex> snap_lk(snapshot_mutex_);
    for (auto& slot : snapshot_slots_) {
      if (slot.write_done != nullptr) {
        cudaEventDestroy(slot.write_done);
        slot.write_done = nullptr;
      }
      if (slot.read_done != nullptr) {
        cudaEventDestroy(slot.read_done);
        slot.read_done = nullptr;
      }
    }
  }
  wait_for_model_readers_host();
  {
    std::lock_guard<std::mutex> lock(stream_sync_mutex_);
    if (params_ready_event_ != nullptr) {
      cudaEventDestroy(params_ready_event_);
      params_ready_event_ = nullptr;
    }
    params_ready_recorded_ = false;
    for (auto& ev : reader_done_events_) {
      if (ev != nullptr) {
        cudaEventDestroy(ev);
        ev = nullptr;
      }
    }
    reader_done_head_ = 0;
    reader_done_pending_ = 0;
  }
  if (ev_scalars_ready_ != nullptr) {
    cudaEventDestroy(ev_scalars_ready_);
    ev_scalars_ready_ = nullptr;
  }
  scalars_in_flight_ = false;
  if (events_ready_) {
    if (ev_start_) cudaEventDestroy(ev_start_);
    if (ev_raster_fwd_) cudaEventDestroy(ev_raster_fwd_);
    if (ev_app_fwd_) cudaEventDestroy(ev_app_fwd_);
    if (ev_losses_) cudaEventDestroy(ev_losses_);
    if (ev_app_bwd_) cudaEventDestroy(ev_app_bwd_);
    if (ev_raster_bwd_) cudaEventDestroy(ev_raster_bwd_);
    if (ev_opt_reg_) cudaEventDestroy(ev_opt_reg_);
    if (ev_mrnf_start_) cudaEventDestroy(ev_mrnf_start_);
    if (ev_mrnf_end_) cudaEventDestroy(ev_mrnf_end_);
    if (ev_morton_start_) cudaEventDestroy(ev_morton_start_);
    if (ev_morton_end_) cudaEventDestroy(ev_morton_end_);
    events_ready_ = false;
  }
  if (train_stream_ != nullptr) {
    cudaStreamDestroy(train_stream_);
    train_stream_ = nullptr;
  }
}

void Trainer::begin_model_read(cudaStream_t reader_stream) const {
  std::lock_guard<std::mutex> lock(stream_sync_mutex_);
  if (params_ready_event_ != nullptr && params_ready_recorded_) {
    GSPLAT_CUDA_CHECK(cudaStreamWaitEvent(reader_stream, params_ready_event_, 0));
  }
}

void Trainer::end_model_read(cudaStream_t reader_stream) const {
  std::lock_guard<std::mutex> lock(stream_sync_mutex_);
  if (reader_done_pending_ >= uint32_t(kReaderDoneRing)) {
    cudaEvent_t ev_oldest = reader_done_events_[reader_done_head_];
    if (ev_oldest != nullptr) {
      (void)cudaEventSynchronize(ev_oldest);
    }
  } else {
    ++reader_done_pending_;
  }
  cudaEvent_t slot = reader_done_events_[reader_done_head_];
  if (slot == nullptr) {
    return;
  }
  GSPLAT_CUDA_CHECK(cudaEventRecord(slot, reader_stream));
  reader_done_head_ = (reader_done_head_ + 1u) % uint32_t(kReaderDoneRing);
}

void Trainer::wait_for_model_readers(cudaStream_t writer_stream) {
  std::lock_guard<std::mutex> lock(stream_sync_mutex_);
  const uint32_t pending = std::min<uint32_t>(reader_done_pending_, uint32_t(kReaderDoneRing));
  for (uint32_t i = 0; i < pending; ++i) {
    const uint32_t idx =
        (reader_done_head_ + uint32_t(kReaderDoneRing) - 1u - i) % uint32_t(kReaderDoneRing);
    if (reader_done_events_[idx] != nullptr) {
      GSPLAT_CUDA_CHECK(cudaStreamWaitEvent(writer_stream, reader_done_events_[idx], 0));
    }
  }
  reader_done_pending_ = 0;
}

void Trainer::wait_for_model_readers_host() {
  std::lock_guard<std::mutex> lock(stream_sync_mutex_);
  const uint32_t pending = std::min<uint32_t>(reader_done_pending_, uint32_t(kReaderDoneRing));
  for (uint32_t i = 0; i < pending; ++i) {
    const uint32_t idx =
        (reader_done_head_ + uint32_t(kReaderDoneRing) - 1u - i) % uint32_t(kReaderDoneRing);
    if (reader_done_events_[idx] != nullptr) {
      (void)cudaEventSynchronize(reader_done_events_[idx]);
    }
  }
  reader_done_pending_ = 0;
}

void Trainer::record_params_ready(cudaStream_t stream) {
  std::lock_guard<std::mutex> lock(stream_sync_mutex_);
  if (params_ready_event_ != nullptr) {
    GSPLAT_CUDA_CHECK(cudaEventRecord(params_ready_event_, stream));
    params_ready_recorded_ = true;
  }
}

void Trainer::prepare_viewer_read() const {
  viewer_waiters_.fetch_add(1u, std::memory_order_acq_rel);
}

void Trainer::notify_viewer_acquired() const {
  uint32_t cur = viewer_waiters_.load(std::memory_order_acquire);
  while (cur > 0u && !viewer_waiters_.compare_exchange_weak(
                         cur, cur - 1u, std::memory_order_acq_rel, std::memory_order_acquire)) {
  }
}

void Trainer::cancel_viewer_wait() const {
  notify_viewer_acquired();
}

void Trainer::request_viewer_snapshot() const noexcept {
  snapshot_requested_.store(true, std::memory_order_release);
}

void Trainer::poll_snapshot_write_locked() const noexcept {
  if (snapshot_write_idx_ < 0) {
    snapshot_write_in_flight_.store(false, std::memory_order_release);
    return;
  }
  auto& ws = snapshot_slots_[size_t(snapshot_write_idx_)];
  if (!ws.write_in_flight || ws.write_done == nullptr) {
    snapshot_write_idx_ = -1;
    snapshot_write_in_flight_.store(false, std::memory_order_release);
    return;
  }
  const cudaError_t q = cudaEventQuery(ws.write_done);
  if (q == cudaSuccess) {
    ws.write_in_flight = false;
    snapshot_front_idx_ = snapshot_write_idx_;
    snapshot_write_idx_ = -1;
    snapshot_write_in_flight_.store(false, std::memory_order_release);
    snapshot_available_.store(!ws.snap.model.empty(), std::memory_order_release);
    snapshot_front_iter_.store(ws.snap.iter, std::memory_order_release);
  } else if (q != cudaErrorNotReady) {
    (void)cudaGetLastError();
    ws.write_in_flight = false;
    snapshot_write_idx_ = -1;
    snapshot_write_in_flight_.store(false, std::memory_order_release);
  }
}

bool Trainer::has_viewer_snapshot() const noexcept {
  if (snapshot_write_in_flight_.load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> lk(snapshot_mutex_);
    poll_snapshot_write_locked();
  }
  return snapshot_available_.load(std::memory_order_acquire);
}

int Trainer::viewer_snapshot_iter() const noexcept {
  if (snapshot_write_in_flight_.load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> lk(snapshot_mutex_);
    poll_snapshot_write_locked();
  }
  if (!snapshot_available_.load(std::memory_order_acquire)) {
    return -1;
  }
  return snapshot_front_iter_.load(std::memory_order_acquire);
}

const Trainer::ViewerSnapshot* Trainer::acquire_viewer_snapshot(int& out_slot_idx) const {
  out_slot_idx = -1;
  std::lock_guard<std::mutex> lk(snapshot_mutex_);
  poll_snapshot_write_locked();
  if (snapshot_front_idx_ < 0 || snapshot_active_read_idx_ >= 0) {
    return nullptr;
  }
  auto& front = snapshot_slots_[size_t(snapshot_front_idx_)];
  if (front.snap.model.empty()) {
    return nullptr;
  }
  snapshot_active_read_idx_ = snapshot_front_idx_;
  out_slot_idx = snapshot_front_idx_;
  return &front.snap;
}

void Trainer::release_viewer_snapshot(int slot_idx, cudaStream_t reader_stream) const {
  bool notify = false;
  {
    std::lock_guard<std::mutex> lk(snapshot_mutex_);
    if (slot_idx >= 0 && slot_idx < int(snapshot_slots_.size()) &&
        snapshot_active_read_idx_ == slot_idx) {
      auto& rs = snapshot_slots_[size_t(slot_idx)];
      if (rs.read_done != nullptr) {
        if (cudaEventRecord(rs.read_done, reader_stream) == cudaSuccess) {
          rs.read_recorded = true;
        } else {
          (void)cudaGetLastError();
          (void)cudaStreamSynchronize(reader_stream);
          rs.read_recorded = false;
        }
      } else {
        (void)cudaStreamSynchronize(reader_stream);
      }
      snapshot_active_read_idx_ = -1;
      notify = true;
    }
  }
  if (notify) {
    snapshot_read_cv_.notify_all();
  }
}

void Trainer::free_snapshot_slot_buffers(ViewerSnapshotSlot& slot) noexcept {
  slot.snap.model.means.free();
  slot.snap.model.quats.free();
  slot.snap.model.log_scales.free();
  slot.snap.model.logit_opacities.free();
  slot.snap.model.sh0.free();
  slot.snap.model.sb_lobes.free();
  slot.snap.model.free_mask.free();
  slot.snap.model.num_sb_lobes = 0;
  slot.snap.skybox.coeffs.free();
  slot.snap.skybox.locked_closed_black = true;
  slot.snap.iter = -1;
  slot.write_in_flight = false;
  slot.read_recorded = false;
}

void Trainer::release_viewer_snapshot_buffers() {
  {
    std::unique_lock<std::mutex> lk(snapshot_mutex_);
    snapshot_requested_.store(false, std::memory_order_release);
    snapshot_write_in_flight_.store(false, std::memory_order_release);
    snapshot_available_.store(false, std::memory_order_release);
    snapshot_front_iter_.store(-1, std::memory_order_release);
    snapshot_front_idx_ = -1;
    snapshot_write_idx_ = -1;
    snapshot_read_cv_.wait(lk, [&]() { return snapshot_active_read_idx_ < 0; });
    for (auto& slot : snapshot_slots_) {
      if (slot.write_in_flight && slot.write_done != nullptr) {
        (void)cudaEventSynchronize(slot.write_done);
      }
      if (slot.read_recorded && slot.read_done != nullptr) {
        (void)cudaEventSynchronize(slot.read_done);
      }
      free_snapshot_slot_buffers(slot);
    }
    snapshot_gpu_bytes_.store(0, std::memory_order_relaxed);
  }
  update_memory_breakdown();
}

size_t Trainer::compute_snapshot_gpu_bytes_locked() const noexcept {
  size_t total = 0;
  for (const auto& slot : snapshot_slots_) {
    total += slot.snap.model.gpu_memory_bytes() + slot.snap.skybox.gpu_memory_bytes();
  }
  return total;
}

TrainerMemoryBreakdown Trainer::memory_breakdown() const noexcept {
  std::lock_guard<std::mutex> lk(telemetry_mutex_);
  TrainerMemoryBreakdown out = mem_breakdown_;
  out.snapshot_bytes = snapshot_gpu_bytes_.load(std::memory_order_relaxed);
  return out;
}

StepTimingBreakdown Trainer::step_timing() const noexcept {
  std::lock_guard<std::mutex> lk(telemetry_mutex_);
  return step_timing_;
}

void Trainer::update_memory_breakdown() {
  TrainerMemoryBreakdown b{};
  b.model_bytes = model_.gpu_memory_bytes() + skybox_.gpu_memory_bytes();
  b.optimizer_bytes = optimizer_.gpu_memory_bytes();
  b.grad_density_bytes =
      v_means_.capacity_bytes() + v_quats_.capacity_bytes() +
      v_log_scales_.capacity_bytes() + v_logit_opacities_.capacity_bytes() +
      v_sh0_.capacity_bytes() + v_sb_lobes_.capacity_bytes() +
      max_screen_share_accum_.capacity_bytes() + frame_screen_share_.capacity_bytes() +
      blend_peak_accum_.capacity_bytes() + rendered_count_accum_.capacity_bytes() +
      splat_error_accum_.capacity_bytes() + error_view_count_accum_.capacity_bytes() +
      marginal_sens_accum_.capacity_bytes() + sens_view_count_accum_.capacity_bytes() +
      transition_weight_accum_.capacity_bytes() + transition_total_weight_accum_.capacity_bytes() +
      splat_weight_accum_.capacity_bytes() + frame_blend_weight_.capacity_bytes() +
      frame_splat_error_.capacity_bytes() + frame_marginal_sens_.capacity_bytes() +
      frame_transition_weight_.capacity_bytes() + frame_fg_weight_.capacity_bytes() +
      behind_front_ema_.capacity_bytes() + behind_back_ema_.capacity_bytes() +
      behind_obs_ema_.capacity_bytes() + behind_front_confirm_.capacity_bytes() +
      behind_distrust_.capacity_bytes() + behind_step_front_.capacity_bytes() +
      behind_step_back_.capacity_bytes() + behind_step_confirm_.capacity_bytes() +
      splat_in_roi_mask_.capacity_bytes() +
      splat_touched_.capacity_bytes() + mrnf_reset_slots_.capacity_bytes() +
      mrnf_new_to_old_.capacity_bytes() +
      mrnf_.gpu_memory_bytes() + splat_reg_.gpu_memory_bytes();
  b.arena_mapped_bytes = arena_.mapped_bytes();
  b.arena_peak_bytes = arena_.peak_used_bytes();
  b.frame_app_bytes =
      raw_rgb_.capacity_bytes() + corrected_rgb_.capacity_bytes() +
      alpha_.capacity_bytes() + expected_depth_.capacity_bytes() +
      median_depth_.capacity_bytes() + depth_m2_.capacity_bytes() +
      normal_cam_.capacity_bytes() + bg_rgb_.capacity_bytes() +
      v_corrected_rgb_.capacity_bytes() + v_spatially_lit_rgb_.capacity_bytes() +
      v_raw_rgb_.capacity_bytes() + v_alpha_.capacity_bytes() +
      v_expected_depth_coupled_.capacity_bytes() + v_expected_depth_value_only_.capacity_bytes() +
      v_median_depth_.capacity_bytes() + v_depth_m2_.capacity_bytes() +
      v_normal_cam_value_only_.capacity_bytes() + v_bg_rgb_.capacity_bytes() +
      pixel_error_map_.capacity_bytes() +
      free_space_limit_.capacity_bytes() + free_space_weight_.capacity_bytes() +
      behind_surface_limit_.capacity_bytes() + behind_surface_weight_.capacity_bytes() +
      prior_surface_depth_.capacity_bytes() +
      appearance_.gpu_memory_bytes() + photo_loss_.gpu_memory_bytes() +
      geom_loss_.gpu_memory_bytes() + evaluator_.gpu_memory_bytes();
  b.snapshot_bytes = snapshot_gpu_bytes_.load(std::memory_order_relaxed);
  b.splat_count = static_cast<int64_t>(model_.count());
  b.splat_capacity = static_cast<int64_t>(model_.capacity());

  std::lock_guard<std::mutex> lk(telemetry_mutex_);
  mem_breakdown_ = b;
}

void Trainer::poll_pending_profile(bool force_sync, int current_iter) {
  if (!events_ready_) {
    return;
  }

  auto query_ev = [&](cudaEvent_t ev) -> cudaError_t {
    return force_sync ? cudaEventSynchronize(ev) : cudaEventQuery(ev);
  };

  if (profile_in_flight_) {
    const cudaError_t q = query_ev(ev_opt_reg_);
    if (q == cudaSuccess) {
      float ms_total = 0.0f, ms_rf = 0.0f, ms_af = 0.0f, ms_l = 0.0f,
            ms_ab = 0.0f, ms_rb = 0.0f, ms_opt = 0.0f;
      (void)cudaEventElapsedTime(&ms_total, ev_start_, ev_opt_reg_);
      (void)cudaEventElapsedTime(&ms_rf, ev_start_, ev_raster_fwd_);
      (void)cudaEventElapsedTime(&ms_af, ev_raster_fwd_, ev_app_fwd_);
      (void)cudaEventElapsedTime(&ms_l, ev_app_fwd_, ev_losses_);
      (void)cudaEventElapsedTime(&ms_ab, ev_losses_, ev_app_bwd_);
      (void)cudaEventElapsedTime(&ms_rb, ev_app_bwd_, ev_raster_bwd_);
      (void)cudaEventElapsedTime(&ms_opt, ev_raster_bwd_, ev_opt_reg_);
      ms_total = std::max(0.0f, ms_total);
      ms_rf = std::max(0.0f, ms_rf);
      ms_af = std::max(0.0f, ms_af);
      ms_l = std::max(0.0f, ms_l);
      ms_ab = std::max(0.0f, ms_ab);
      ms_rb = std::max(0.0f, ms_rb);
      ms_opt = std::max(0.0f, ms_opt);

      if (profile_log_info_) {
        geosun::splat::log::info(
            "[Perf iter={}] total={:.2f} ms/it (raster_fwd={:.2f}, app_fwd={:.2f}, "
            "losses={:.2f}, app_bwd={:.2f}, raster_bwd={:.2f}, opt_reg={:.2f}, splats={})",
            profile_iter_, ms_total, ms_rf, ms_af, ms_l, ms_ab, ms_rb, ms_opt, profile_splats_);
      }

      {
        std::lock_guard<std::mutex> lk(telemetry_mutex_);
        auto ema = [&](float& dst, float sample) {
          dst = (step_timing_.sample_count == 0) ? sample : (0.75f * dst + 0.25f * sample);
        };
        ema(step_timing_.raster_fwd_ms, ms_rf);
        ema(step_timing_.app_fwd_ms, ms_af);
        ema(step_timing_.losses_ms, ms_l);
        ema(step_timing_.app_bwd_ms, ms_ab);
        ema(step_timing_.raster_bwd_ms, ms_rb);
        ema(step_timing_.opt_reg_ms, ms_opt);
        ema(step_timing_.gpu_step_total_ms, ms_total);
        step_timing_.valid = true;
        step_timing_.sample_iter = profile_iter_;
        ++step_timing_.sample_count;
      }
      profile_in_flight_ = false;
    } else if (q != cudaErrorNotReady) {
      (void)cudaGetLastError();
      profile_in_flight_ = false;
    }
  }

  if (mrnf_timing_in_flight_) {
    const cudaError_t q = query_ev(ev_mrnf_end_);
    if (q == cudaSuccess) {
      float ms_mrnf = 0.0f;
      (void)cudaEventElapsedTime(&ms_mrnf, ev_mrnf_start_, ev_mrnf_end_);
      ms_mrnf = std::max(0.0f, ms_mrnf);
      {
        std::lock_guard<std::mutex> lk(telemetry_mutex_);
        step_timing_.last_mrnf_ms = ms_mrnf;
        ++step_timing_.mrnf_count;
        step_timing_.mrnf_amortized_ms =
            (mrnf_timing_iter_ < cfg_.stop_refine && cfg_.refine_every > 0)
                ? (ms_mrnf / float(cfg_.refine_every))
                : 0.0f;
      }
      mrnf_timing_in_flight_ = false;
    } else if (q != cudaErrorNotReady) {
      (void)cudaGetLastError();
      mrnf_timing_in_flight_ = false;
    }
  }

  if (morton_timing_in_flight_) {
    const cudaError_t q = query_ev(ev_morton_end_);
    if (q == cudaSuccess) {
      float ms_morton = 0.0f;
      (void)cudaEventElapsedTime(&ms_morton, ev_morton_start_, ev_morton_end_);
      ms_morton = std::max(0.0f, ms_morton);
      {
        std::lock_guard<std::mutex> lk(telemetry_mutex_);
        step_timing_.last_morton_ms = ms_morton;
        ++step_timing_.morton_count;
        step_timing_.morton_amortized_ms =
            (cfg_.morton_reorder_interval > 0)
                ? (ms_morton / float(cfg_.morton_reorder_interval))
                : 0.0f;
      }
      morton_timing_in_flight_ = false;
    } else if (q != cudaErrorNotReady) {
      (void)cudaGetLastError();
      morton_timing_in_flight_ = false;
    }
  }

  if (current_iter >= 0 && cfg_.stop_refine > 0 && current_iter >= cfg_.stop_refine) {
    std::lock_guard<std::mutex> lk(telemetry_mutex_);
    step_timing_.mrnf_amortized_ms = 0.0f;
  }
}

void Trainer::flush_pending_profile(cudaStream_t stream) {
  (void)stream;
  poll_pending_profile(/*force_sync=*/true, -1);
  update_memory_breakdown();
}

bool Trainer::ensure_snapshot_slot_capacity(ViewerSnapshotSlot& slot, size_t n) {
  if (n == 0) {
    return false;
  }
  auto& m = slot.snap.model;
  const size_t cur_cap = m.logit_opacities.capacity();
  if (cur_cap < n) {
    size_t target_cap = n + n / 4 + 4096;
    if (cfg_.max_cap > 0 && size_t(cfg_.max_cap) >= n) {
      target_cap = std::min(target_cap, size_t(cfg_.max_cap));
    }
    constexpr size_t kBytesPerSplat = (3 + 4 + 3 + 1 + 3) * sizeof(float) + sizeof(uint8_t);
    const size_t cur_bytes = cur_cap * kBytesPerSplat;
    const size_t new_bytes = target_cap * kBytesPerSplat;
    const size_t extra_bytes = (new_bytes > cur_bytes) ? (new_bytes - cur_bytes) : 0;
    constexpr size_t kVramSafetyMarginBytes = size_t(384) * 1024 * 1024;
    size_t free_b = 0;
    size_t total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    if (free_b < extra_bytes + kVramSafetyMarginBytes) {
      return false;
    }
    if (!m.means.try_reserve_discard(target_cap * 3) ||
        !m.quats.try_reserve_discard(target_cap * 4) ||
        !m.log_scales.try_reserve_discard(target_cap * 3) ||
        !m.logit_opacities.try_reserve_discard(target_cap) ||
        !m.sh0.try_reserve_discard(target_cap * 3) ||
        !m.free_mask.try_reserve_discard(target_cap)) {
      free_snapshot_slot_buffers(slot);
      return false;
    }
  }
  const size_t sky_elems = size_t(SkyboxSH::kBasisCount) * 3;
  if (slot.snap.skybox.coeffs.capacity() < sky_elems) {
    if (!slot.snap.skybox.coeffs.try_reserve_discard(sky_elems)) {
      free_snapshot_slot_buffers(slot);
      return false;
    }
  }
  m.means.resize_discard(n * 3);
  m.quats.resize_discard(n * 4);
  m.log_scales.resize_discard(n * 3);
  m.logit_opacities.resize_discard(n);
  m.sh0.resize_discard(n * 3);
  m.free_mask.resize_discard(n);
  m.sb_lobes.clear();
  m.num_sb_lobes = 0;
  m.scene_scale = model_.scene_scale;
  return true;
}

void Trainer::maybe_publish_viewer_snapshot(int iter, cudaStream_t stream) {
  const bool req = snapshot_requested_.load(std::memory_order_acquire);
  const bool in_flight = snapshot_write_in_flight_.load(std::memory_order_acquire);
  if (!req && !in_flight) {
    return;
  }

  std::unique_lock<std::mutex> lk(snapshot_mutex_, std::try_to_lock);
  if (!lk.owns_lock()) {
    return;
  }

  poll_snapshot_write_locked();
  if (!req || snapshot_write_idx_ >= 0) {
    return;
  }

  auto invalidate_front = [&]() {
    snapshot_front_idx_ = -1;
    snapshot_available_.store(false, std::memory_order_release);
    snapshot_front_iter_.store(-1, std::memory_order_release);
  };

  const size_t n = model_.count();
  if (n == 0) {
    invalidate_front();
    snapshot_requested_.store(false, std::memory_order_release);
    return;
  }

  auto slot_reader_ready = [&](int idx) -> bool {
    if (idx == snapshot_active_read_idx_) {
      return false;
    }
    auto& s = snapshot_slots_[size_t(idx)];
    if (!s.read_recorded || s.read_done == nullptr) {
      return true;
    }
    const cudaError_t rq = cudaEventQuery(s.read_done);
    if (rq == cudaSuccess) {
      s.read_recorded = false;
      return true;
    }
    if (rq != cudaErrorNotReady) {
      (void)cudaGetLastError();
      s.read_recorded = false;
      return true;
    }
    return false;
  };

  int dst_idx = (snapshot_front_idx_ == 0) ? 1 : 0;
  if (!slot_reader_ready(dst_idx)) {
    return;  // Viewer GPU kernels still using target slot; retry next step with zero stall.
  }
  if (!ensure_snapshot_slot_capacity(snapshot_slots_[size_t(dst_idx)], n)) {
    // Reclaim undersized dead buffers in dst_idx before trying low-VRAM single-slot reuse.
    free_snapshot_slot_buffers(snapshot_slots_[size_t(dst_idx)]);
    const int alt_idx = 1 - dst_idx;
    if (snapshot_front_idx_ == alt_idx) {
      if (!slot_reader_ready(alt_idx)) {
        snapshot_gpu_bytes_.store(compute_snapshot_gpu_bytes_locked(), std::memory_order_relaxed);
        return;  // Front slot currently read by viewer; retry single-slot fallback next step.
      }
      invalidate_front();
      if (ensure_snapshot_slot_capacity(snapshot_slots_[size_t(alt_idx)], n)) {
        dst_idx = alt_idx;
      } else {
        free_snapshot_slot_buffers(snapshot_slots_[size_t(alt_idx)]);
        snapshot_gpu_bytes_.store(compute_snapshot_gpu_bytes_locked(), std::memory_order_relaxed);
        snapshot_requested_.store(false, std::memory_order_release);
        return;
      }
    } else {
      snapshot_gpu_bytes_.store(compute_snapshot_gpu_bytes_locked(), std::memory_order_relaxed);
      snapshot_requested_.store(false, std::memory_order_release);
      return;
    }
  }
  snapshot_gpu_bytes_.store(compute_snapshot_gpu_bytes_locked(), std::memory_order_relaxed);

  auto& dst = snapshot_slots_[size_t(dst_idx)];
  auto& dm = dst.snap.model;
  const bool copy_ok =
      cudaMemcpyAsync(dm.means.data(), model_.means.data(), n * 3 * sizeof(float),
                      cudaMemcpyDeviceToDevice, stream) == cudaSuccess &&
      cudaMemcpyAsync(dm.quats.data(), model_.quats.data(), n * 4 * sizeof(float),
                      cudaMemcpyDeviceToDevice, stream) == cudaSuccess &&
      cudaMemcpyAsync(dm.log_scales.data(), model_.log_scales.data(), n * 3 * sizeof(float),
                      cudaMemcpyDeviceToDevice, stream) == cudaSuccess &&
      cudaMemcpyAsync(dm.logit_opacities.data(), model_.logit_opacities.data(), n * sizeof(float),
                      cudaMemcpyDeviceToDevice, stream) == cudaSuccess &&
      cudaMemcpyAsync(dm.sh0.data(), model_.sh0.data(), n * 3 * sizeof(float),
                      cudaMemcpyDeviceToDevice, stream) == cudaSuccess &&
      cudaMemcpyAsync(dm.free_mask.data(), model_.free_mask.data(), n * sizeof(uint8_t),
                      cudaMemcpyDeviceToDevice, stream) == cudaSuccess;

  bool sky_ok = true;
  if (copy_ok) {
    if (!skybox_.locked_closed_black && !skybox_.coeffs.empty()) {
      dst.snap.skybox.coeffs.resize_discard(skybox_.coeffs.size());
      sky_ok = (cudaMemcpyAsync(dst.snap.skybox.coeffs.data(), skybox_.coeffs.data(),
                                skybox_.coeffs.bytes(), cudaMemcpyDeviceToDevice, stream) == cudaSuccess);
      dst.snap.skybox.locked_closed_black = !sky_ok;
    } else {
      dst.snap.skybox.coeffs.clear();
      dst.snap.skybox.locked_closed_black = true;
    }
  }

  if (!copy_ok || !sky_ok || dst.write_done == nullptr ||
      cudaEventRecord(dst.write_done, stream) != cudaSuccess) {
    (void)cudaGetLastError();
    snapshot_requested_.store(false, std::memory_order_release);
    return;
  }

  dst.snap.iter = iter;
  dst.write_in_flight = true;
  snapshot_write_idx_ = dst_idx;
  snapshot_write_in_flight_.store(true, std::memory_order_release);
  snapshot_requested_.store(false, std::memory_order_release);
}

void Trainer::ensure_frame_buffers(int width, int height, cudaStream_t stream) {
  if (width <= buf_w_ && height <= buf_h_) return;
  buf_w_ = std::max(buf_w_, width);
  buf_h_ = std::max(buf_h_, height);
  const size_t hw = size_t(buf_w_) * size_t(buf_h_);

  raw_rgb_.resize(3 * hw, stream);
  corrected_rgb_.resize(3 * hw, stream);
  alpha_.resize(hw, stream);
  expected_depth_.resize(hw, stream);
  median_depth_.resize(hw, stream);
  depth_m2_.resize(hw, stream);
  normal_cam_.resize(3 * hw, stream);
  bg_rgb_.resize(3 * hw, stream);

  v_corrected_rgb_.resize(3 * hw, stream);
  v_spatially_lit_rgb_.resize(3 * hw, stream);
  v_raw_rgb_.resize(3 * hw, stream);
  v_alpha_.resize(hw, stream);
  v_expected_depth_coupled_.resize(hw, stream);
  v_expected_depth_value_only_.resize(hw, stream);
  v_median_depth_.resize(hw, stream);
  v_depth_m2_.resize(hw, stream);
  v_normal_cam_value_only_.resize(3 * hw, stream);
  v_bg_rgb_.resize(3 * hw, stream);
  pixel_error_map_.resize(hw, stream);
  free_space_limit_.resize(hw, stream);
  free_space_weight_.resize(hw, stream);
  behind_surface_limit_.resize(hw, stream);
  behind_surface_weight_.resize(hw, stream);
  prior_surface_depth_.resize(hw, stream);
}

void Trainer::ensure_splat_buffers(int capacity, cudaStream_t stream) {
  if (capacity <= splat_buf_cap_) return;
  splat_buf_cap_ = capacity;
  const int sb_dim = std::max(model_.num_sb_lobes, 0) * 6;

  v_means_.resize(size_t(capacity) * 3, stream);
  v_quats_.resize(size_t(capacity) * 4, stream);
  v_log_scales_.resize(size_t(capacity) * 3, stream);
  v_logit_opacities_.resize(size_t(capacity), stream);
  v_sh0_.resize(size_t(capacity) * 3, stream);
  v_sb_lobes_.resize(size_t(capacity) * std::max(sb_dim, 1), stream);
  v_means_.zero(stream);
  v_quats_.zero(stream);
  v_log_scales_.zero(stream);
  v_logit_opacities_.zero(stream);
  v_sh0_.zero(stream);
  v_sb_lobes_.zero(stream);

  max_screen_share_accum_.resize(capacity, stream);
  frame_screen_share_.resize(capacity, stream);
  blend_peak_accum_.resize(capacity, stream);
  rendered_count_accum_.resize(capacity, stream);
  splat_error_accum_.resize(capacity, stream);
  error_view_count_accum_.resize(capacity, stream);
  marginal_sens_accum_.resize(capacity, stream);
  sens_view_count_accum_.resize(capacity, stream);
  transition_weight_accum_.resize(capacity, stream);
  transition_total_weight_accum_.resize(capacity, stream);
  splat_weight_accum_.resize(capacity, stream);
  frame_blend_weight_.resize(capacity, stream);
  frame_splat_error_.resize(capacity, stream);
  frame_marginal_sens_.resize(capacity, stream);
  frame_transition_weight_.resize(capacity, stream);
  frame_fg_weight_.resize(capacity, stream);
  behind_front_ema_.resize(capacity, stream);
  behind_back_ema_.resize(capacity, stream);
  behind_obs_ema_.resize(capacity, stream);
  behind_front_confirm_.resize(capacity, stream);
  behind_distrust_.resize(capacity, stream);
  behind_step_front_.resize(capacity, stream);
  behind_step_back_.resize(capacity, stream);
  behind_step_confirm_.resize(capacity, stream);
  splat_in_roi_mask_.resize(capacity, stream);
  splat_touched_.resize(capacity, stream);

  max_screen_share_accum_.zero(stream);
  frame_screen_share_.zero(stream);
  blend_peak_accum_.zero(stream);
  rendered_count_accum_.zero(stream);
  splat_error_accum_.zero(stream);
  error_view_count_accum_.zero(stream);
  marginal_sens_accum_.zero(stream);
  sens_view_count_accum_.zero(stream);
  transition_weight_accum_.zero(stream);
  transition_total_weight_accum_.zero(stream);
  splat_weight_accum_.zero(stream);
  frame_blend_weight_.zero(stream);
  frame_splat_error_.zero(stream);
  frame_marginal_sens_.zero(stream);
  frame_transition_weight_.zero(stream);
  frame_fg_weight_.zero(stream);
  behind_front_ema_.zero(stream);
  behind_back_ema_.zero(stream);
  behind_obs_ema_.zero(stream);
  behind_front_confirm_.zero(stream);
  behind_distrust_.zero(stream);
  behind_step_front_.zero(stream);
  behind_step_back_.zero(stream);
  behind_step_confirm_.zero(stream);
  splat_in_roi_mask_.zero(stream);
  splat_touched_.zero(stream);
}

BehindEvidenceBuffers Trainer::build_behind_evidence_buffers() {
  BehindEvidenceBuffers b{};
  b.step_front = behind_step_front_.data();
  b.step_back = behind_step_back_.data();
  b.step_confirm = behind_step_confirm_.data();
  b.front_ema = behind_front_ema_.data();
  b.back_ema = behind_back_ema_.data();
  b.obs_ema = behind_obs_ema_.data();
  b.front_confirm = behind_front_confirm_.data();
  b.distrust = behind_distrust_.data();
  return b;
}

MrnfModelBuffers Trainer::build_mrnf_model_buffers() {
  MrnfModelBuffers mbuf{};
  mbuf.count = int(model_.count());
  mbuf.num_sb_lobes = model_.num_sb_lobes;
  mbuf.scene_scale = model_.scene_scale;
  mbuf.means = model_.means.data();
  mbuf.quats = model_.quats.data();
  mbuf.log_scales = model_.log_scales.data();
  mbuf.logit_opacities = model_.logit_opacities.data();
  mbuf.sh0 = model_.sh0.data();
  mbuf.sb_lobes = model_.sb_lobes.data();
  mbuf.free_mask = model_.free_mask.data();
  mbuf.splat_error_accum = splat_error_accum_.data();
  mbuf.error_view_count_accum = error_view_count_accum_.data();
  mbuf.marginal_sens_accum = marginal_sens_accum_.data();
  mbuf.sens_view_count_accum = sens_view_count_accum_.data();
  mbuf.transition_weight_accum = transition_weight_accum_.data();
  mbuf.transition_total_weight_accum = transition_total_weight_accum_.data();
  mbuf.splat_weight_accum = splat_weight_accum_.data();
  mbuf.rendered_count_accum = rendered_count_accum_.data();
  mbuf.max_screen_share_accum = max_screen_share_accum_.data();
  mbuf.blend_peak_accum = blend_peak_accum_.data();
  return mbuf;
}

Result<TrainStepMetrics> Trainer::step_frame(
    int iter, uint32_t frame_index, const FrameBatchGpu& batch, cudaStream_t stream) {
  if (frame_index >= frames_.size()) {
    return make_error("step_frame: frame_index out of range");
  }
  if (batch.width <= 0 || batch.height <= 0 || !batch.rgb_chw) {
    return make_error("step_frame: invalid FrameBatchGpu dimensions or rgb pointer");
  }

  stream = (stream != nullptr) ? stream : train_stream_;
  if (viewer_waiters_.load(std::memory_order_acquire) > 0u) {
    std::this_thread::yield();
  }

  ensure_frame_buffers(batch.width, batch.height, stream);
  const int cap = std::max(cfg_.max_cap, int(model_.count()));
  ensure_splat_buffers(cap, stream);

  const CameraFrameMeta& meta = frames_[frame_index];
  const int lens_idx = camera_to_lens_.at(meta.camera_id);
  const int W = batch.width;
  const int H = batch.height;
  const size_t hw = size_t(W) * size_t(H);

  raster::CameraViewPod cam = build_raster_cam(meta, W, H);
  const int n_splats = int(model_.count());
  const bool use_sb_now = (model_.num_sb_lobes > 0) && (iter >= cfg_.sb_start_iter);

  raster::GaussianViewPod gpod{};
  gpod.count = n_splats;
  gpod.means = model_.means.data();
  gpod.quats = model_.quats.data();
  gpod.log_scales = model_.log_scales.data();
  gpod.logit_opacities = model_.logit_opacities.data();
  gpod.sh0 = model_.sh0.data();
  gpod.sb_lobes = use_sb_now ? model_.sb_lobes.data() : nullptr;
  gpod.num_sb_lobes = use_sb_now ? model_.num_sb_lobes : 0;
  gpod.sb_min_beta = cfg_.sb_min_beta;
  gpod.free_mask = model_.free_mask.data();
  gpod.mip_filter = cfg_.use_mip_filter;
  gpod.conservative_bounds = cfg_.raster_conservative_bounds;

  // =========================================================================
  // Phase A: Rasterize Forward using PhaseArena scratch
  // =========================================================================
  const bool bg_is_image = cfg_.use_skybox && !skybox_.locked_closed_black;
  if (bg_is_image) {
    CameraFrameMeta scaled_meta = meta;
    scaled_meta.width = W;
    scaled_meta.height = H;
    scaled_meta.fx = cam.fx;
    scaled_meta.fy = cam.fy;
    scaled_meta.cx = cam.cx;
    scaled_meta.cy = cam.cy;
    skybox_.render_camera_bg(scaled_meta, W, H, bg_rgb_.data(), stream);
    GSPLAT_CUDA_CHECK(cudaGetLastError());
  }

  raster::RasterForwardOut fout{};
  fout.rgb = raw_rgb_.data();
  fout.alpha = alpha_.data();
  fout.expected_depth = expected_depth_.data();
  fout.median_depth = median_depth_.data();
  fout.depth_m2 = depth_m2_.data();
  fout.normal_cam = normal_cam_.data();
  fout.bg_is_image = bg_is_image;
  fout.bg_rgb = bg_is_image ? bg_rgb_.data() : nullptr;
  fout.bg_solid[0] = 0.0f;
  fout.bg_solid[1] = 0.0f;
  fout.bg_solid[2] = 0.0f;
  fout.max_screen_share_accum = max_screen_share_accum_.data();
  fout.frame_screen_share = frame_screen_share_.data();
  fout.blend_peak_accum = nullptr;
  fout.rendered_count_accum = nullptr;

  auto harvest_loss_scalars = [&]() {
    const float* s = h_loss_scalars_.data();
    cached_photo_loss_ = s[0] + s[1] + s[2] + s[3];
    cached_depth_loss_ = s[4] + s[5];
    cached_normal_loss_ = s[6];
    cached_distortion_loss_ = s[7];
    cached_reg_loss_ = s[8] + s[9];
  };

  if (scalars_in_flight_) {
    const cudaError_t q = cudaEventQuery(ev_scalars_ready_);
    if (q == cudaSuccess) {
      harvest_loss_scalars();
      scalars_in_flight_ = false;
    } else if (q != cudaErrorNotReady) {
      GSPLAT_CUDA_CHECK(q);
    }
  }

  poll_pending_profile(/*force_sync=*/false, iter);
  const bool want_perf_log = (iter == 100 || iter == 250 || (iter > 0 && iter % 500 == 0));
  const bool want_profile_sample =
      want_perf_log || iter == 10 || iter == 50 || (iter > 0 && iter % 64 == 0);
  const bool do_profile = events_ready_ && !profile_in_flight_ && want_profile_sample;
  if (do_profile) {
    profile_iter_ = iter;
    profile_splats_ = n_splats;
    profile_log_info_ = want_perf_log;
  }
  if (cfg_.use_exposure_correction &&
      (iter == 100 || iter == 500 ||
       (cfg_.refine_every > 0 && iter > 0 && (iter % cfg_.refine_every == 0)))) {
    std::vector<float> h_exp;
    appearance_.download_exposure_ev(h_exp, stream);
    float min_exp = 0.0f;
    for (uint32_t tidx : train_indices_) {
      if (tidx < h_exp.size() && std::isfinite(h_exp[tidx])) {
        min_exp = std::min(min_exp, h_exp[tidx]);
      }
    }
    cached_dc_max_rgb_ = std::clamp(std::exp2(-min_exp) * 1.15f, 1.0f, 8.0f);
  }
  const bool sample_scalars = !scalars_in_flight_ &&
                              ((iter <= 1) || (iter % 20 == 0) || (iter + 1 >= cfg_.iterations));
  if (do_profile) {
    GSPLAT_CUDA_CHECK(cudaEventRecord(ev_start_, stream));
  }

  arena_.reset();
  raster::RasterSavedState saved{};
  if (!raster::rasterize_forward(cam, gpod, arena_.as_scratch_allocator(), fout, &saved, stream)) {
    const cudaError_t err = cudaPeekAtLastError();
    return make_error(std::string("rasterize_forward failed (iter=") + std::to_string(iter) +
                      ", W=" + std::to_string(W) + ", H=" + std::to_string(H) +
                      ", N=" + std::to_string(n_splats) +
                      ", cuda=" + cudaGetErrorName(err) + ")");
  }
  GSPLAT_CUDA_CHECK(cudaGetLastError());
  if (do_profile) {
    GSPLAT_CUDA_CHECK(cudaEventRecord(ev_raster_fwd_, stream));
  }

  // =========================================================================
  // Phase B: Appearance Forward -> Losses -> Appearance Backward -> Raster Bwd
  // =========================================================================
  AppearanceForwardInput app_in{};
  app_in.frame_idx = int(frame_index);
  app_in.lens_idx = lens_idx;
  app_in.iter = iter;
  app_in.width = W;
  app_in.height = H;
  app_in.depth_min_m = batch.depth_min_m;
  app_in.depth_max_m = batch.depth_max_m;
  app_in.raw_rgb = raw_rgb_.data();
  app_in.alpha = alpha_.data();
  app_in.expected_depth = expected_depth_.data();
  app_in.bg_rgb = bg_is_image ? bg_rgb_.data() : nullptr;
  app_in.bg_is_image = bg_is_image;
  // Route B: PhysicalAppearanceChain uniformly uses dense rendered expected_depth/alpha
  // rather than sparse v4 depth_u16 (prevents salt-and-pepper z jumps across LAS holes).
  app_in.depth_u16 = nullptr;
  app_in.sup_width = 0;
  app_in.sup_height = 0;
  app_in.mask_band = cfg_.use_mask ? batch.mask_band : nullptr;

  AppearanceForwardOutput app_out{};
  app_out.corrected_rgb = corrected_rgb_.data();
  app_out.spatially_lit_rgb = nullptr;
  appearance_.forward(app_in, app_out, stream);
  if (do_profile) {
    GSPLAT_CUDA_CHECK(cudaEventRecord(ev_app_fwd_, stream));
  }

  if (bg_is_image) {
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(v_bg_rgb_.data(), 0, 3 * hw * sizeof(float), stream));
  }

  PhotometricLossConfig photo_cfg{};
  photo_cfg.lambda_dssim = cfg_.lambda_dssim;
  photo_cfg.gradient_loss_weight = cfg_.gradient_loss_weight;
  const int grad_start = std::max(100, (2000 * std::max(cfg_.iterations, 1)) / 20000);
  photo_cfg.grad_loss_start_iter = (cfg_.iterations >= 1000) ? grad_start : 0;
  photo_cfg.thin_structure_weight = cfg_.thin_structure_weight;
  photo_cfg.use_mask = cfg_.use_mask;
  photo_cfg.crop_to_cropbox = cfg_.crop_to_cropbox;
  photo_cfg.cropbox_loss_weight = cfg_.cropbox_loss_weight;
  photo_cfg.download_scalars = false;
  photo_cfg.async_scalar_dst = sample_scalars ? (h_loss_scalars_.data() + 0) : nullptr;

  PhotometricLossInput photo_in{};
  photo_in.iter = iter;
  photo_in.width = W;
  photo_in.height = H;
  photo_in.blur_weight = batch.blur_weight;
  photo_in.camera = cam;
  photo_in.cropbox = cropbox_;
  photo_in.corrected_rgb = corrected_rgb_.data();
  photo_in.gt_rgb = batch.rgb_chw;
  photo_in.bg_rgb = bg_is_image ? bg_rgb_.data() : nullptr;
  photo_in.exposure_ev_ptr =
      cfg_.use_exposure_correction ? (appearance_.exposure_ev_data() + frame_index) : nullptr;
  photo_in.color_offset_ptr =
      cfg_.use_exposure_correction ? (appearance_.color_offset_data() + size_t(frame_index) * 3) : nullptr;
  photo_in.alpha = alpha_.data();
  photo_in.expected_depth = expected_depth_.data();
  photo_in.mask_band = batch.mask_band;
  photo_in.bg_is_image = bg_is_image;

  PhotometricLossOutput photo_out{};
  photo_out.v_corrected_rgb = v_corrected_rgb_.data();
  photo_out.v_spatially_lit_rgb = v_spatially_lit_rgb_.data();
  photo_out.v_alpha = v_alpha_.data();
  photo_out.v_bg_rgb = bg_is_image ? v_bg_rgb_.data() : nullptr;
  photo_out.pixel_error_map = pixel_error_map_.data();
  photo_loss_.compute(photo_cfg, photo_in, photo_out, stream);
  GSPLAT_CUDA_CHECK(cudaGetLastError());

  const int geom_ramp_start = int(std::floor(0.08f * float(cfg_.iterations)));

  GeometryLossConfig geom_cfg{};
  geom_cfg.use_depth_loss = cfg_.use_depth_loss;
  geom_cfg.depth_loss_weight = cfg_.depth_loss_weight;
  geom_cfg.use_normal_loss = cfg_.use_normal_loss;
  geom_cfg.normal_loss_weight = cfg_.normal_loss_weight;
  geom_cfg.normal_consistency_weight = cfg_.normal_consistency_weight;
  geom_cfg.depth_distortion_weight = cfg_.depth_distortion_weight;
  geom_cfg.value_only_geometry_grad = cfg_.value_only_geometry_grad;
  geom_cfg.use_mask = cfg_.use_mask;
  geom_cfg.total_iterations = cfg_.iterations;
  geom_cfg.normal_start_iter = geom_ramp_start;
  geom_cfg.geom_ramp_start_iter = geom_ramp_start;
  geom_cfg.geom_ramp_iters = std::max(1, int(std::ceil(0.07f * float(cfg_.iterations))));
  geom_cfg.download_scalars = false;
  geom_cfg.async_scalar_dst = sample_scalars ? (h_loss_scalars_.data() + 4) : nullptr;

  GeometryLossInput geom_in{};
  geom_in.iter = iter;
  geom_in.width = W;
  geom_in.height = H;
  geom_in.sup_width = batch.sup_w;
  geom_in.sup_height = batch.sup_h;
  geom_in.depth_min_m = batch.depth_min_m;
  geom_in.depth_max_m = batch.depth_max_m;
  geom_in.depth_anchor =
      (frame_index < depth_anchors_.size()) ? depth_anchors_[frame_index] : DepthAnchor{};
  geom_in.cam = cam;
  geom_in.gt_rgb = batch.rgb_chw;
  geom_in.alpha = alpha_.data();
  geom_in.expected_depth = expected_depth_.data();
  geom_in.median_depth = median_depth_.data();
  geom_in.depth_m2 = depth_m2_.data();
  geom_in.normal_cam = normal_cam_.data();
  geom_in.roi_weight = photo_loss_.roi_weights_dev();
  geom_in.valid_count_dev = photo_loss_.valid_count_dev();
  geom_in.mask_band = batch.mask_band;
  geom_in.depth_u16 = batch.depth_u16;
  geom_in.normal_oct16 = batch.normal_oct16;

  const bool use_ray_priors =
      cfg_.use_depth_loss && cfg_.depth_loss_weight > 0.0f &&
      batch.depth_u16 != nullptr && batch.sup_w > 0 && batch.sup_h > 0 &&
      batch.depth_max_m > batch.depth_min_m && batch.depth_max_m > 0.0f;
  const float ray_prior_progress =
      (cfg_.iterations > 0)
          ? std::clamp(float(iter) / float(cfg_.iterations), 0.0f, 1.0f)
          : 1.0f;
  const bool free_behind_active =
      use_ray_priors && (iter >= geom_ramp_start) && (ray_prior_progress >= 0.08f);

  GeometryLossOutput geom_out{};
  geom_out.v_alpha = v_alpha_.data();
  geom_out.v_expected_depth_coupled = v_expected_depth_coupled_.data();
  geom_out.v_expected_depth_value_only = v_expected_depth_value_only_.data();
  geom_out.v_median_depth = v_median_depth_.data();
  geom_out.v_depth_m2 = v_depth_m2_.data();
  geom_out.v_normal_cam_value_only = v_normal_cam_value_only_.data();
  geom_out.pixel_error_map = pixel_error_map_.data();
  if (use_ray_priors) {
    geom_out.prior_surface_depth = prior_surface_depth_.data();
    if (free_behind_active) {
      geom_out.free_space_limit = free_space_limit_.data();
      geom_out.free_space_weight = free_space_weight_.data();
      geom_out.behind_surface_limit = behind_surface_limit_.data();
      geom_out.behind_surface_weight = behind_surface_weight_.data();
    }
  }
  geom_loss_.compute(geom_cfg, geom_in, geom_out, stream);
  GSPLAT_CUDA_CHECK(cudaGetLastError());
  if (do_profile) {
    GSPLAT_CUDA_CHECK(cudaEventRecord(ev_losses_, stream));
  }

  appearance_.zero_grads(stream, int(frame_index), lens_idx);
  AppearanceBackwardInput app_bin{};
  app_bin.frame_idx = int(frame_index);
  app_bin.lens_idx = lens_idx;
  app_bin.iter = iter;
  app_bin.width = W;
  app_bin.height = H;
  app_bin.depth_min_m = batch.depth_min_m;
  app_bin.depth_max_m = batch.depth_max_m;
  app_bin.raw_rgb = raw_rgb_.data();
  app_bin.alpha = alpha_.data();
  app_bin.expected_depth = expected_depth_.data();
  app_bin.bg_rgb = bg_is_image ? bg_rgb_.data() : nullptr;
  app_bin.bg_is_image = bg_is_image;
  app_bin.depth_u16 = nullptr;
  app_bin.sup_width = 0;
  app_bin.sup_height = 0;
  app_bin.mask_band = cfg_.use_mask ? batch.mask_band : nullptr;
  app_bin.v_corrected_rgb = v_corrected_rgb_.data();
  app_bin.v_spatially_lit_rgb = v_spatially_lit_rgb_.data();

  AppearanceBackwardOutput app_bout{};
  app_bout.v_raw_rgb = v_raw_rgb_.data();
  app_bout.v_alpha_accum = v_alpha_.data();
  app_bout.v_bg_rgb_accum = bg_is_image ? v_bg_rgb_.data() : nullptr;
  appearance_.backward(app_bin, app_bout, stream);
  if (do_profile) {
    GSPLAT_CUDA_CHECK(cudaEventRecord(ev_app_bwd_, stream));
  }

  const bool has_visible_splats = (saved.visible_count > 0 && saved.vis_gids != nullptr);
  if (free_behind_active && cropbox_.enabled && has_visible_splats && n_splats > 0) {
    launch_fill_splat_in_roi_sparse(
        model_.means.data(), cropbox_, n_splats,
        saved.vis_gids, saved.visible_count, splat_in_roi_mask_.data(), stream);
  }

  raster::RasterBackwardIn rbin{};
  rbin.v_rgb = v_raw_rgb_.data();
  rbin.v_alpha = v_alpha_.data();
  rbin.v_expected_depth_coupled = v_expected_depth_coupled_.data();
  rbin.v_expected_depth_value_only = v_expected_depth_value_only_.data();
  rbin.v_median_depth = v_median_depth_.data();
  rbin.v_depth_m2 = v_depth_m2_.data();
  rbin.v_normal_cam_value_only = v_normal_cam_value_only_.data();
  rbin.pixel_error_map = pixel_error_map_.data();
  rbin.mask_band = cfg_.use_mask ? batch.mask_band : nullptr;
  rbin.hole_sens_weight = 1.0f;
  const float cv_ramp = (cfg_.iterations >= 1500)
                            ? std::clamp(float(iter + 1) / 1500.0f, 0.0f, 1.0f)
                            : 1.0f;
  rbin.render_rgb = raw_rgb_.data();
  rbin.color_variance_weight_map = photo_loss_.roi_weights_dev();
  rbin.color_variance_valid_count = photo_loss_.valid_count_dev();
  rbin.color_variance_weight = cfg_.color_variance_weight * cv_ramp;
  if (use_ray_priors) {
    rbin.prior_surface_depth = prior_surface_depth_.data();
    if (free_behind_active) {
      rbin.free_space_limit = free_space_limit_.data();
      rbin.free_space_weight = free_space_weight_.data();
      rbin.behind_surface_limit = behind_surface_limit_.data();
      rbin.behind_surface_weight = behind_surface_weight_.data();
      rbin.behind_distrust = behind_distrust_.data();
      rbin.splat_in_roi_mask = cropbox_.enabled ? splat_in_roi_mask_.data() : nullptr;
    }
  }

  raster::GaussianGradOut rgout{};
  rgout.v_means = v_means_.data();
  rgout.v_quats = v_quats_.data();
  rgout.v_log_scales = v_log_scales_.data();
  rgout.v_logit_opacities = v_logit_opacities_.data();
  rgout.v_sh0 = v_sh0_.data();
  rgout.v_sb_lobes = use_sb_now ? v_sb_lobes_.data() : nullptr;
  rgout.v_bg_rgb = bg_is_image ? v_bg_rgb_.data() : nullptr;
  rgout.splat_error_accum = nullptr;  // Folded via pow(frame_splat_error, 0.2) in post-step update
  rgout.frame_splat_error = frame_splat_error_.data();
  rgout.frame_marginal_sens = frame_marginal_sens_.data();
  rgout.frame_transition_weight = frame_transition_weight_.data();
  rgout.frame_fg_weight = frame_fg_weight_.data();
  rgout.splat_weight_accum = nullptr;  // Folded from frame_blend_weight in post-step update (eliminates dual bwd atomicAdd)
  rgout.frame_blend_weight = frame_blend_weight_.data();
  rgout.blend_peak_accum = blend_peak_accum_.data();
  if (use_ray_priors) {
    rgout.behind_step_confirm = behind_step_confirm_.data();
    if (free_behind_active) {
      rgout.behind_step_front = behind_step_front_.data();
      rgout.behind_step_back = behind_step_back_.data();
    }
  }
  rgout.splat_touched = splat_touched_.data();
  rgout.skip_dense_zero = true;

  if (!raster::rasterize_backward(cam, gpod, saved, arena_.as_scratch_allocator(), rbin, rgout, stream)) {
    return make_error("rasterize_backward failed");
  }
  GSPLAT_CUDA_CHECK(cudaGetLastError());
  if (use_ray_priors && has_visible_splats && n_splats > 0) {
    launch_update_behind_evidence_sparse(
        build_behind_evidence_buffers(), n_splats, saved.vis_gids, saved.visible_count, stream);
  }
  if (do_profile) {
    GSPLAT_CUDA_CHECK(cudaEventRecord(ev_raster_bwd_, stream));
  }

  float cam_pos[3];
  compute_camera_center(meta, cam_pos);

  float sky_null_weight = 0.0f;
  if (bg_is_image && iter < cfg_.stop_refine) {
    const int seg_start = std::max(1, cfg_.iterations / 20);
    const int seg_end = std::max(seg_start + 1, (cfg_.iterations * 3) / 20);
    const float ramp = std::clamp(float(iter - seg_start) / float(seg_end - seg_start), 0.0f, 1.0f);
    sky_null_weight = 0.025f * ramp;
  }

  if (has_visible_splats && n_splats > 0) {
    SplatRegularizerConfig reg_cfg{};
    reg_cfg.solid_flat_weight = cfg_.solid_flat_weight;
    reg_cfg.solid_flat_start_iter = (cfg_.iterations >= 2000) ? (geom_ramp_start + 500) : 0;
    reg_cfg.solid_flat_ramp_iters = (cfg_.iterations >= 2000) ? 1500 : 0;
    const float post_refine_ent_scale = (iter >= cfg_.stop_refine) ? 0.20f : 1.0f;
    reg_cfg.vis_opacity_entropy_weight = cfg_.vis_opacity_entropy_weight * post_refine_ent_scale;
    reg_cfg.vis_opacity_entropy_start_iter =
        (cfg_.iterations >= 2000) ? int(std::floor(0.10f * float(cfg_.iterations))) : 0;
    reg_cfg.vis_opacity_entropy_ramp_iters =
        (cfg_.iterations >= 2000) ? std::max(1, int(std::ceil(0.15f * float(cfg_.iterations)))) : 0;
    reg_cfg.total_iterations = cfg_.iterations;
    reg_cfg.opacity_reg = cfg_.opacity_reg;
    reg_cfg.scale_reg = cfg_.scale_reg;
    reg_cfg.erank_reg = cfg_.erank_reg;
    reg_cfg.dc_reg = cfg_.dc_reg;
    reg_cfg.dc_max_rgb = cfg_.use_exposure_correction ? cached_dc_max_rgb_ : 1.0f;
    reg_cfg.sky_nullspace_reg = sky_null_weight;
    reg_cfg.max_screen_share = cfg_.max_screen_share;
    reg_cfg.max_screen_share_weight = 0.0f;  // Deduplicated: flat-preserving hinge runs in JointAdamOptimizer
    reg_cfg.sb_lobes = model_.num_sb_lobes;
    reg_cfg.sb_start_iter = cfg_.sb_start_iter;
    reg_cfg.sb_color_reg = 0.0f;   // Handled via post-step decay kernel
    reg_cfg.sb_chroma_reg = 0.0f;  // Handled via post-step decay kernel
    reg_cfg.crop_to_cropbox = cfg_.crop_to_cropbox;
    reg_cfg.cropbox_loss_weight = cfg_.cropbox_loss_weight;
    reg_cfg.download_scalars = false;
    reg_cfg.async_scalar_dst = sample_scalars ? (h_loss_scalars_.data() + 8) : nullptr;

    SplatRegularizerInput reg_in{};
    reg_in.iter = iter;
    reg_in.count = n_splats;
    reg_in.image_pixels = int(hw);
    std::memcpy(reg_in.cam_pos, cam_pos, sizeof(cam_pos));
    std::memcpy(reg_in.sky_up, sky_up_, sizeof(sky_up_));
    reg_in.cropbox = cropbox_;
    reg_in.means = model_.means.data();
    reg_in.quats = model_.quats.data();
    reg_in.log_scales = model_.log_scales.data();
    reg_in.logit_opacities = model_.logit_opacities.data();
    reg_in.sh0 = model_.sh0.data();
    reg_in.sb_lobes = model_.sb_lobes.data();
    reg_in.free_mask = model_.free_mask.data();
    reg_in.max_screen_share_accum = max_screen_share_accum_.data();
    reg_in.frame_screen_share = frame_screen_share_.data();
    reg_in.splat_weight_accum = splat_weight_accum_.data();
    reg_in.frame_blend_weight = frame_blend_weight_.data();
    reg_in.splat_touched = splat_touched_.data();
    reg_in.trans_frac_ema = mrnf_.trans_frac_ema_data();
    reg_in.frame_transition_weight = frame_transition_weight_.data();
    reg_in.frame_fg_weight = frame_fg_weight_.data();
    reg_in.vis_gids = saved.vis_gids;
    reg_in.vis_count = saved.visible_count;
    reg_in.sky_sh_coeffs_dev = bg_is_image ? skybox_.coeffs.data() : nullptr;

    SplatRegularizerGradOut reg_out{};
    reg_out.v_means = v_means_.data();
    reg_out.v_quats = v_quats_.data();
    reg_out.v_log_scales = v_log_scales_.data();
    reg_out.v_logit_opacities = v_logit_opacities_.data();
    reg_out.v_sh0 = v_sh0_.data();
    reg_out.v_sb_lobes = use_sb_now ? v_sb_lobes_.data() : nullptr;
    splat_reg_.accumulate(reg_cfg, reg_in, reg_out, stream);
    GSPLAT_CUDA_CHECK(cudaGetLastError());
  } else if (sample_scalars) {
    h_loss_scalars_.data()[8] = 0.0f;
    h_loss_scalars_.data()[9] = 0.0f;
  }

  TrainStepMetrics metrics{};
  metrics.iter = iter;
  metrics.active_splats = n_splats;
  bool did_morton = false;

  {
    // Lock model_access_mutex_ only during in-place writes and topology updates;
    // GPU-side reader/writer events avoid stalling the UI render thread.
    std::unique_lock<std::shared_mutex> access_lk(model_access_mutex_);
    wait_for_model_readers(stream);

    if (has_visible_splats && n_splats > 0) {
      // Optimizer steps (strictly sparse over vis_gids; skip on empty frames so stale grads are never applied)
      OptimizerConfig opt_cfg{};
      opt_cfg.means_lr = cfg_.means_lr;
      opt_cfg.quats_lr = cfg_.quat_lr;
      opt_cfg.scales_lr = cfg_.scale_lr;
      opt_cfg.opacity_lr = cfg_.opacity_lr;
      opt_cfg.sh0_lr = cfg_.sh0_lr;
      opt_cfg.sb_lr = cfg_.sb_params_lr;
      opt_cfg.sb_start_iter = cfg_.sb_start_iter;
      opt_cfg.sb_min_beta = cfg_.sb_min_beta;
      opt_cfg.sb_color_decay = use_sb_now ? (cfg_.sb_params_lr * cfg_.sb_color_reg) : 0.0f;
      opt_cfg.sb_chroma_decay = use_sb_now ? (cfg_.sb_params_lr * cfg_.sb_chroma_reg) : 0.0f;
      opt_cfg.grow_until_iter = cfg_.grow_until_iter;
      opt_cfg.max_screen_share = cfg_.max_screen_share;
      opt_cfg.cropbox_lr_scale = cfg_.cropbox_lr_scale;

      OptimizerStepInput opt_in{};
      opt_in.iter = iter;
      opt_in.max_iters = cfg_.iterations;
      opt_in.count = n_splats;
      opt_in.num_sb_lobes = model_.num_sb_lobes;
      opt_in.scene_scale = model_.scene_scale;
      opt_in.means_lr_scale = median_scene_size_;
      std::memcpy(opt_in.cam_pos, cam_pos, sizeof(cam_pos));
      opt_in.cropbox = cropbox_;
      opt_in.means = model_.means.data();
      opt_in.quats = model_.quats.data();
      opt_in.log_scales = model_.log_scales.data();
      opt_in.logit_opacities = model_.logit_opacities.data();
      opt_in.sh0 = model_.sh0.data();
      opt_in.sb_lobes = model_.sb_lobes.data();
      opt_in.v_means = v_means_.data();
      opt_in.v_quats = v_quats_.data();
      opt_in.v_log_scales = v_log_scales_.data();
      opt_in.v_logit_opacities = v_logit_opacities_.data();
      opt_in.v_sh0 = v_sh0_.data();
      opt_in.v_sb_lobes = use_sb_now ? v_sb_lobes_.data() : nullptr;
      opt_in.free_mask = model_.free_mask.data();
      opt_in.max_screen_share_accum = max_screen_share_accum_.data();
      opt_in.frame_screen_share = frame_screen_share_.data();
      opt_in.frame_blend_weight = frame_blend_weight_.data();
      opt_in.splat_touched = splat_touched_.data();
      opt_in.vis_gids = saved.vis_gids;
      opt_in.vis_count = saved.visible_count;
      opt_in.rendered_count_accum = rendered_count_accum_.data();
      optimizer_.step(opt_cfg, opt_in, stream);
      GSPLAT_CUDA_CHECK(cudaGetLastError());

      PostStepDensityConfig pcfg{};
      pcfg.iter = iter;
      pcfg.stop_refine = cfg_.stop_refine;
      pcfg.seed = static_cast<uint32_t>(cfg_.seed);
      pcfg.noise_gain = 0.25f;
      pcfg.cropbox = cropbox_;

      PostStepDensityBuffers pbuf{};
      pbuf.count = n_splats;
      pbuf.vis_count = saved.visible_count;
      pbuf.vis_gids = saved.vis_gids;
      pbuf.free_mask = model_.free_mask.data();
      pbuf.splat_touched = splat_touched_.data();
      pbuf.quats = model_.quats.data();
      pbuf.log_scales = model_.log_scales.data();
      pbuf.logit_opacities = model_.logit_opacities.data();
      pbuf.means = model_.means.data();
      pbuf.frame_screen_share = frame_screen_share_.data();
      pbuf.frame_blend_weight = frame_blend_weight_.data();
      pbuf.frame_fg_weight = frame_fg_weight_.data();
      pbuf.frame_splat_error = frame_splat_error_.data();
      pbuf.frame_marginal_sens = frame_marginal_sens_.data();
      pbuf.frame_transition_weight = frame_transition_weight_.data();
      pbuf.splat_weight_accum = splat_weight_accum_.data();
      pbuf.splat_error_accum = splat_error_accum_.data();
      pbuf.error_view_count_accum = error_view_count_accum_.data();
      pbuf.marginal_sens_accum = marginal_sens_accum_.data();
      pbuf.sens_view_count_accum = sens_view_count_accum_.data();
      pbuf.transition_weight_accum = transition_weight_accum_.data();
      pbuf.transition_total_weight_accum = transition_total_weight_accum_.data();
      launch_post_step_density_update(pcfg, pbuf, stream);
      GSPLAT_CUDA_CHECK(cudaGetLastError());
    }

    appearance_.step(iter, cfg_.exposure_lr, stream, int(frame_index), lens_idx);
    GSPLAT_CUDA_CHECK(cudaGetLastError());

    if (bg_is_image) {
      skybox_.zero_grad(stream);
      CameraFrameMeta scaled_meta = meta;
      scaled_meta.width = W;
      scaled_meta.height = H;
      scaled_meta.fx = cam.fx;
      scaled_meta.fy = cam.fy;
      scaled_meta.cx = cam.cx;
      scaled_meta.cy = cam.cy;
      skybox_.accumulate_grad(scaled_meta, W, H, v_bg_rgb_.data(), stream);
      GSPLAT_CUDA_CHECK(cudaGetLastError());
      skybox_.step_adam(cfg_.skybox_lr, 0.9f, 0.999f, 1e-8f, stream);
      GSPLAT_CUDA_CHECK(cudaGetLastError());
    }

    if (do_profile) {
      GSPLAT_CUDA_CHECK(cudaEventRecord(ev_opt_reg_, stream));
      profile_in_flight_ = true;
    }

    if (sample_scalars) {
      GSPLAT_CUDA_CHECK(cudaEventRecord(ev_scalars_ready_, stream));
      scalars_in_flight_ = true;
    }

    // Anchored-MRNF v2 lifecycle triggers:
    //   1) final_iter (iter + 1 == iterations): FinalCleanup + Morton compact
    //   2) stop_refine (0 < stop_refine < iterations && iter == stop_refine): CleanupOnly + Morton compact
    //   3) regular cadence (iter > 0 && iter % refine_every == 0 && iter < stop_refine): Full refine
    //   4) polish cadence (iter > stop_refine && iter % refine_every == 0): PolishClip screen-share backstop
    MrnfRefineMode refine_mode = MrnfRefineMode::Full;
    bool do_refine = false;
    bool force_morton = false;
    if (cfg_.iterations > 0 && (iter + 1 == cfg_.iterations)) {
      do_refine = true;
      refine_mode = MrnfRefineMode::FinalCleanup;
      force_morton = true;
    } else if (cfg_.stop_refine > 0 && cfg_.stop_refine < cfg_.iterations &&
               iter == cfg_.stop_refine) {
      do_refine = true;
      refine_mode = MrnfRefineMode::CleanupOnly;
      force_morton = true;
    } else if (iter > 0 && cfg_.refine_every > 0 &&
               (iter % cfg_.refine_every == 0) && iter < cfg_.stop_refine) {
      do_refine = true;
      refine_mode = MrnfRefineMode::Full;
    } else if (cfg_.stop_refine > 0 && iter > cfg_.stop_refine &&
               cfg_.refine_every > 0 && (iter % cfg_.refine_every == 0)) {
      do_refine = true;
      refine_mode = MrnfRefineMode::PolishClip;
    }

    if (do_refine) {
      const bool time_mrnf = events_ready_ && !mrnf_timing_in_flight_;
      if (time_mrnf) {
        GSPLAT_CUDA_CHECK(cudaEventRecord(ev_mrnf_start_, stream));
      }
      MrnfConfig mcfg{};
      mcfg.total_iterations = cfg_.iterations;
      mcfg.max_cap = cfg_.max_cap;
      mcfg.refine_every = cfg_.refine_every;
      mcfg.stop_refine = cfg_.stop_refine;
      mcfg.grow_until_iter = cfg_.grow_until_iter;
      mcfg.morton_reorder_interval = cfg_.morton_reorder_interval;
      mcfg.cropbox_growth_inside = cfg_.cropbox_growth_inside;
      mcfg.max_screen_share = cfg_.max_screen_share;
      mcfg.camera_capsule_radius_m = 0.0f;

      MrnfModelBuffers mbuf = build_mrnf_model_buffers();
      MrnfRefineStats rstats = mrnf_.refine(
          iter, mcfg, cropbox_, mbuf, mrnf_reset_slots_, stream, refine_mode);
      GSPLAT_CUDA_CHECK(cudaGetLastError());
      if (size_t(mbuf.count) > model_.capacity()) {
        wait_for_model_readers_host();
      }
      model_.resize(size_t(mbuf.count), stream);
      if (!mrnf_reset_slots_.empty()) {
        optimizer_.reset_slots(mrnf_reset_slots_.data(), int(mrnf_reset_slots_.size()), stream);
        launch_reset_behind_evidence_slots(
            build_behind_evidence_buffers(),
            mrnf_reset_slots_.data(), int(mrnf_reset_slots_.size()), int(model_.count()), stream);
      }
      if (time_mrnf) {
        GSPLAT_CUDA_CHECK(cudaEventRecord(ev_mrnf_end_, stream));
        mrnf_timing_in_flight_ = true;
        mrnf_timing_iter_ = iter;
      }
      if (refine_mode != MrnfRefineMode::PolishClip) {
        metrics.refined = true;
        metrics.active_splats = rstats.active_count;

        const int reclaimed = rstats.retired_dead_zone + rstats.exchanged_slots;
        const bool log_at_info = (refine_mode != MrnfRefineMode::Full) ||
                                 (cfg_.refine_every > 0 && ((iter / cfg_.refine_every) % 5 == 0)) ||
                                 (iter <= cfg_.refine_every);
        if (log_at_info) {
          geosun::splat::log::info(
              "[MRNF iter={}] active={} (cap={}, at_cap={}) | pruned: dead={}, cap={}, ghost={}, stale={} | "
              "reclaimed={} (dz={}, exch={}) | split: oversize={}, need={} | needles={}",
              iter, rstats.active_count, cfg_.max_cap, rstats.at_cap ? 1 : 0,
              rstats.pruned_dead, rstats.pruned_capsule, rstats.pruned_ghost,
              rstats.pruned_stale,
              reclaimed, rstats.retired_dead_zone, rstats.exchanged_slots,
              rstats.split_oversize, rstats.split_need, rstats.clamped_needles);
        } else {
          geosun::splat::log::debug(
              "[MRNF iter={}] active={} (cap={}, at_cap={}) | pruned: dead={}, cap={}, ghost={}, stale={} | "
              "reclaimed={} (dz={}, exch={}) | split: oversize={}, need={} | needles={}",
              iter, rstats.active_count, cfg_.max_cap, rstats.at_cap ? 1 : 0,
              rstats.pruned_dead, rstats.pruned_capsule, rstats.pruned_ghost,
              rstats.pruned_stale,
              reclaimed, rstats.retired_dead_zone, rstats.exchanged_slots,
              rstats.split_oversize, rstats.split_need, rstats.clamped_needles);
        }
      }
    }

    // Periodic or lifecycle-triggered Morton Z-order reorder (never duplicated on the same iter)
    const bool do_morton = force_morton ||
        (iter > 0 && cfg_.morton_reorder_interval > 0 && (iter % cfg_.morton_reorder_interval == 0));
    if (do_morton) {
      const bool time_morton = events_ready_ && !morton_timing_in_flight_;
      if (time_morton) {
        GSPLAT_CUDA_CHECK(cudaEventRecord(ev_morton_start_, stream));
      }
      MrnfModelBuffers mbuf = build_mrnf_model_buffers();
      int new_active = mrnf_.morton_reorder(mbuf, mrnf_new_to_old_, stream);
      GSPLAT_CUDA_CHECK(cudaGetLastError());
      if (size_t(new_active) > model_.capacity()) {
        wait_for_model_readers_host();
      }
      model_.resize(size_t(new_active), stream);
      if (new_active > 0 && !mrnf_new_to_old_.empty()) {
        arena_.reset();
        optimizer_.permute_state(
            mrnf_new_to_old_.data(), new_active, stream, arena_.as_scratch_allocator());
        launch_permute_behind_evidence(
            build_behind_evidence_buffers(),
            mrnf_new_to_old_.data(), new_active, arena_.as_scratch_allocator(), stream);
      }
      if (time_morton) {
        GSPLAT_CUDA_CHECK(cudaEventRecord(ev_morton_end_, stream));
        morton_timing_in_flight_ = true;
      }
      did_morton = true;
      metrics.reordered = true;
      metrics.active_splats = new_active;
    }

    record_params_ready(stream);
  }
  maybe_publish_viewer_snapshot(iter, stream);

  if (did_morton ||
      (cfg_.morton_reorder_interval == 0 && iter > 0 && (iter % 1000 == 0) &&
       arena_.mapped_bytes() > size_t(512) * 1024 * 1024)) {
    GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
    arena_.reset();
    arena_.trim_excess(size_t(512) * 1024 * 1024);
    poll_pending_profile(/*force_sync=*/false, iter);
  }

  if (sample_scalars && (iter == 0 || iter + 1 >= cfg_.iterations)) {
    GSPLAT_CUDA_CHECK(cudaEventSynchronize(ev_scalars_ready_));
    harvest_loss_scalars();
    scalars_in_flight_ = false;
  }

  if (iter == 0 || (iter % 32 == 0) || metrics.refined || did_morton ||
      (iter + 1 >= cfg_.iterations)) {
    update_memory_breakdown();
  }

  metrics.photometric_loss = cached_photo_loss_;
  metrics.depth_loss = cached_depth_loss_;
  metrics.normal_loss = cached_normal_loss_;
  metrics.distortion_loss = cached_distortion_loss_;
  metrics.reg_loss = cached_reg_loss_;
  metrics.total_loss = metrics.photometric_loss + metrics.depth_loss + metrics.normal_loss +
                       metrics.distortion_loss + metrics.reg_loss;

  return metrics;
}

Result<EvalSummary> Trainer::evaluate(
    FramePrefetcher& prefetcher,
    cudaStream_t stream,
    const std::function<void(int, int)>& on_progress,
    const std::function<bool()>& should_stop,
    bool* out_cancelled) {
  stream = (stream != nullptr) ? stream : train_stream_;

  std::vector<float> eval_exp_ev, eval_col_off;
  if (cfg_.use_exposure_correction) {
    appearance_.download_exposure_ev(eval_exp_ev, stream);
    appearance_.download_color_offset(eval_col_off, stream);
  }

  const SkyboxSH* eval_sky = (cfg_.use_skybox && !skybox_.locked_closed_black) ? &skybox_ : nullptr;
  EvalOptions opts{};
  opts.mip_filter = cfg_.use_mip_filter;
  opts.conservative_bounds = cfg_.raster_conservative_bounds;
  auto res = evaluate_dataset_views(
      evaluator_, prefetcher, frames_, eval_indices_, train_indices_,
      model_, eval_sky, cfg_.use_mask, cfg_.use_exposure_correction,
      eval_exp_ev, eval_col_off, cfg_.sb_min_beta, opts, arena_, stream,
      on_progress, should_stop, out_cancelled);
  // Release VGG-16 GPU weights and trim transient VMM arena pages immediately after evaluation.
  evaluator_.release_perceptual_gpu();
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  arena_.reset();
  arena_.trim_excess(size_t(512) * 1024 * 1024);
  update_memory_breakdown();
  if (!res) {
    return std::unexpected(res.error());
  }
  EvalSummary summary = std::move(*res);
  summary.used_ppisp_eval = cfg_.use_exposure_correction;
  if (cfg_.use_exposure_correction) {
    std::vector<float> exp_ev, col_off, lgrid, glare, bilat;
    appearance_.download_exposure_ev(exp_ev, stream);
    appearance_.download_color_offset(col_off, stream);
    appearance_.download_light_grids(lgrid, stream);
    appearance_.download_glare_grids(glare, stream);
    appearance_.download_bilateral_grids(bilat, stream);

    double exp_sum = 0.0, exp_sq = 0.0;
    float exp_max = 0.0f;
    for (float v : exp_ev) {
      exp_sum += v;
      exp_sq += double(v) * double(v);
      exp_max = std::max(exp_max, std::abs(v));
    }
    const double exp_n = std::max<double>(double(exp_ev.size()), 1.0);
    const double exp_mean = exp_sum / exp_n;
    const double exp_std = std::sqrt(std::max(0.0, exp_sq / exp_n - exp_mean * exp_mean));

    double lg_mid_sum = 0.0, lg_far_sum = 0.0;
    size_t lg_mid_cnt = 0, lg_far_cnt = 0;
    float lg_min = 0.0f, lg_max = 0.0f;
    const int n_lenses = appearance_.num_lenses();
    constexpr int kPlane = AppearanceConfig::kLightGridX * AppearanceConfig::kLightGridY;
    constexpr int kVol = kPlane * AppearanceConfig::kLightGridZ;
    for (int l = 0; l < n_lenses; ++l) {
      for (int z = 0; z < AppearanceConfig::kLightGridZ; ++z) {
        for (int p = 0; p < kPlane; ++p) {
          const float v = lgrid[size_t(l) * kVol + size_t(z) * kPlane + size_t(p)];
          lg_min = std::min(lg_min, v);
          lg_max = std::max(lg_max, v);
          if (z >= 2 && z < 4) {
            lg_mid_sum += v;
            ++lg_mid_cnt;
          } else if (z >= 5) {
            lg_far_sum += v;
            ++lg_far_cnt;
          }
        }
      }
    }

    double gl_sum = 0.0;
    size_t gl_act = 0;
    float gl_max = 0.0f;
    for (float v : glare) {
      gl_sum += v;
      if (v > 1e-3f) ++gl_act;
      gl_max = std::max(gl_max, v);
    }
    double bilat_sum = 0.0;
    float bilat_max = 0.0f;
    for (float v : bilat) {
      bilat_sum += v;
      bilat_max = std::max(bilat_max, std::abs(v));
    }
    const double bilat_mean = bilat.empty() ? 0.0 : (bilat_sum / double(bilat.size()));
    float col_max = 0.0f;
    for (float v : col_off) col_max = std::max(col_max, std::abs(v));

    geosun::splat::log::info(
        "[Diag Appearance] exp_ev(mean={:+.4f}, std={:.4f}, max={:.4f}) | col_max={:.4f} | "
        "light_ev(mid={:+.4f}, far={:+.4f}, range=[{:+.3f},{:+.3f}]) | "
        "glare(act={:.1f}%, mean={:.4f}, max={:.4f}) | bilat(mean={:+.4f}, max_abs={:.4f})",
        exp_mean, exp_std, exp_max, col_max,
        lg_mid_cnt ? lg_mid_sum / double(lg_mid_cnt) : 0.0,
        lg_far_cnt ? lg_far_sum / double(lg_far_cnt) : 0.0,
        lg_min, lg_max,
        glare.empty() ? 0.0 : (100.0 * double(gl_act) / double(glare.size())),
        glare.empty() ? 0.0 : (gl_sum / double(glare.size())),
        gl_max, bilat_mean, bilat_max);
  }
  {
    const size_t n_slots = model_.count();
    std::vector<uint8_t> h_free;
    std::vector<float> h_lop, h_ls, h_sh0, h_sb;
    if (n_slots > 0) {
      model_.free_mask.download(h_free, stream);
      model_.logit_opacities.download(h_lop, stream);
      model_.log_scales.download(h_ls, stream);
      model_.sh0.download(h_sh0, stream);
      if (model_.num_sb_lobes > 0) {
        model_.sb_lobes.download(h_sb, stream);
      }
      GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    size_t act = 0, op_tiny = 0;
    double op_sum = 0.0, sh0_rgb_sum = 0.0;
    std::vector<float> smax_vals;
    smax_vals.reserve(n_slots);
    constexpr float kC0 = 0.28209479177387814f;
    for (size_t i = 0; i < n_slots; ++i) {
      if (h_free[i] != 0) continue;
      ++act;
      const float op = 1.0f / (1.0f + std::exp(-h_lop[i]));
      op_sum += op;
      if (op < 0.01f) ++op_tiny;
      const float s_max = std::exp(std::min(
          10.0f, std::max({h_ls[i * 3 + 0], h_ls[i * 3 + 1], h_ls[i * 3 + 2]})));
      smax_vals.push_back(s_max);
      const float r = kC0 * h_sh0[i * 3 + 0] + 0.5f;
      const float g = kC0 * h_sh0[i * 3 + 1] + 0.5f;
      const float b = kC0 * h_sh0[i * 3 + 2] + 0.5f;
      sh0_rgb_sum += (r + g + b) / 3.0;
    }
    float smax_p99 = 0.0f, smax_max = 0.0f;
    if (!smax_vals.empty()) {
      const size_t p99_idx = std::min(smax_vals.size() - 1, (smax_vals.size() * 99) / 100);
      std::nth_element(smax_vals.begin(), smax_vals.begin() + ptrdiff_t(p99_idx), smax_vals.end());
      smax_p99 = smax_vals[p99_idx];
      smax_max = *std::max_element(smax_vals.begin(), smax_vals.end());
    }
    double sb_amp_sum = 0.0;
    size_t sb_elem_cnt = 0;
    if (model_.num_sb_lobes > 0 && !h_sb.empty()) {
      const size_t stride = size_t(model_.num_sb_lobes) * 6;
      constexpr float kSbSoftplusBeta = 6.931471805599453f;
      for (size_t i = 0; i < n_slots; ++i) {
        if (h_free[i] != 0) continue;
        for (int l = 0; l < model_.num_sb_lobes; ++l) {
          for (int c = 0; c < 3; ++c) {
            const float x = h_sb[i * stride + size_t(l) * 6 + size_t(c)];
            const float z = x * kSbSoftplusBeta;
            const float amp = (z > 20.0f) ? x : (std::log1p(std::exp(z)) / kSbSoftplusBeta);
            sb_amp_sum += amp;
            ++sb_elem_cnt;
          }
        }
      }
    }
    geosun::splat::log::info(
        "[Diag Model] active={}, op<0.01={:.1f}%, op_mean={:.3f}, sh0_rgb_mean={:.4f}, "
        "smax_p99={:.4f}, smax_max={:.4f}, sb_amp_mean={:.5f}, dc_max_rgb={:.2f}",
        act,
        act ? (100.0 * double(op_tiny) / double(act)) : 0.0,
        act ? (op_sum / double(act)) : 0.0,
        act ? (sh0_rgb_sum / double(act)) : 0.0,
        smax_p99, smax_max,
        sb_elem_cnt ? (sb_amp_sum / double(sb_elem_cnt)) : 0.0,
        cached_dc_max_rgb_);
  }
  return summary;
}

void Trainer::export_checkpoint_states(
    OptimizerStateSnapshot& opt_out,
    AppearanceStateSnapshot& app_out,
    cudaStream_t stream) const {
  const cudaStream_t active_stream = (stream != nullptr) ? stream : train_stream_;
  optimizer_.export_state(int(model_.count()), opt_out, active_stream);
  appearance_.export_state(app_out, active_stream);
}

Status Trainer::restore_from_checkpoint(
    const CheckpointData& ckpt,
    cudaStream_t stream) {
  const cudaStream_t active_stream = (stream != nullptr) ? stream : train_stream_;
  if (ckpt.skybox.coeffs.size() == 48) {
    std::vector<float> h_c, h_m, h_v;
    ckpt.skybox.coeffs.download(h_c, active_stream);
    ckpt.skybox.exp_avg.download(h_m, active_stream);
    ckpt.skybox.exp_avg_sq.download(h_v, active_stream);
    skybox_.adam_step = ckpt.skybox.adam_step;
    skybox_.coeffs.upload(h_c, active_stream);
    skybox_.exp_avg.upload(h_m, active_stream);
    skybox_.exp_avg_sq.upload(h_v, active_stream);
  }
  if (ckpt.has_optimizer_state) {
    if (!optimizer_.import_state(ckpt.optimizer, active_stream)) {
      return make_error("Checkpoint optimizer state does not match model dimensions or sb_lobes");
    }
  }
  if (ckpt.has_appearance_state) {
    if (!appearance_.import_state(ckpt.appearance, active_stream)) {
      return make_error(
          "Checkpoint appearance state (frames=" + std::to_string(ckpt.appearance.num_frames) +
          ", lenses=" + std::to_string(ckpt.appearance.num_lenses) +
          ") does not match dataset (frames=" + std::to_string(appearance_.num_frames()) +
          ", lenses=" + std::to_string(appearance_.num_lenses()) + ")");
    }
    if (cfg_.use_exposure_correction) {
      std::vector<float> h_exp;
      appearance_.download_exposure_ev(h_exp, active_stream);
      float min_exp = 0.0f;
      for (uint32_t tidx : train_indices_) {
        if (tidx < h_exp.size() && std::isfinite(h_exp[tidx])) {
          min_exp = std::min(min_exp, h_exp[tidx]);
        }
      }
      cached_dc_max_rgb_ = std::clamp(std::exp2(-min_exp) * 1.15f, 1.0f, 8.0f);
    }
  }
  start_iter_ = std::max(0, ckpt.iteration);
  // Reset transient MRNF EMAs & grant newborn grace so resumed converged splats are never
  // evicted as zero-sensitivity victims before sensitivity EMAs re-populate.
  mrnf_.on_checkpoint_restore(start_iter_, int(model_.count()), active_stream);
  max_screen_share_accum_.zero(active_stream);
  frame_screen_share_.zero(active_stream);
  blend_peak_accum_.zero(active_stream);
  rendered_count_accum_.zero(active_stream);
  splat_error_accum_.zero(active_stream);
  error_view_count_accum_.zero(active_stream);
  marginal_sens_accum_.zero(active_stream);
  sens_view_count_accum_.zero(active_stream);
  transition_weight_accum_.zero(active_stream);
  transition_total_weight_accum_.zero(active_stream);
  splat_weight_accum_.zero(active_stream);
  frame_blend_weight_.zero(active_stream);
  frame_splat_error_.zero(active_stream);
  frame_marginal_sens_.zero(active_stream);
  frame_transition_weight_.zero(active_stream);
  frame_fg_weight_.zero(active_stream);
  behind_front_ema_.zero(active_stream);
  behind_back_ema_.zero(active_stream);
  behind_obs_ema_.zero(active_stream);
  behind_front_confirm_.zero(active_stream);
  behind_distrust_.zero(active_stream);
  behind_step_front_.zero(active_stream);
  behind_step_back_.zero(active_stream);
  behind_step_confirm_.zero(active_stream);
  splat_in_roi_mask_.zero(active_stream);
  splat_touched_.zero(active_stream);
  record_params_ready(active_stream);
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(active_stream));
  profile_in_flight_ = false;
  mrnf_timing_in_flight_ = false;
  morton_timing_in_flight_ = false;
  roi_cropped_.store(false, std::memory_order_release);
  {
    std::lock_guard<std::mutex> tlk(telemetry_mutex_);
    step_timing_ = StepTimingBreakdown{};
  }
  release_viewer_snapshot_buffers();
  return {};
}

int Trainer::apply_cropbox_roi(cudaStream_t stream) {
  const cudaStream_t active_stream = (stream != nullptr) ? stream : train_stream_;
  if (!cropbox_.enabled || model_.empty()) {
    return int(model_.active_count(active_stream));
  }
  std::unique_lock<std::shared_mutex> access_lk(model_access_mutex_);
  wait_for_model_readers(active_stream);
  const int before_slots = int(model_.count());
  MrnfModelBuffers mbuf = build_mrnf_model_buffers();
  const int new_active = mrnf_.crop_to_roi(cropbox_, mbuf, mrnf_new_to_old_, active_stream);
  GSPLAT_CUDA_CHECK(cudaGetLastError());
  model_.resize(size_t(new_active), active_stream);
  if (new_active > 0 && !mrnf_new_to_old_.empty()) {
    arena_.reset();
    optimizer_.permute_state(
        mrnf_new_to_old_.data(), new_active, active_stream, arena_.as_scratch_allocator());
    launch_permute_behind_evidence(
        build_behind_evidence_buffers(),
        mrnf_new_to_old_.data(), new_active, arena_.as_scratch_allocator(), active_stream);
  }
  record_params_ready(active_stream);
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(active_stream));
  arena_.reset();
  arena_.trim_excess(size_t(512) * 1024 * 1024);
  roi_cropped_.store(true, std::memory_order_release);
  release_viewer_snapshot_buffers();
  geosun::splat::log::info(
      "[MRNF CropROI] active: {} -> {} (removed {} outside cropbox)",
      before_slots, new_active, std::max(0, before_slots - new_active));
  return new_active;
}

Result<EvalSummary> Trainer::run(
    FramePrefetcher& prefetcher,
    const TrainCallbacks& callbacks,
    int eval_interval,
    cudaStream_t stream,
    bool run_final_eval) {
  const cudaStream_t active_stream = (stream != nullptr) ? stream : train_stream_;
  const int begin_iter = std::clamp(start_iter_, 0, cfg_.iterations);
  std::mt19937 rng(uint32_t(cfg_.seed));
  std::vector<uint32_t> epoch = train_indices_;
  std::vector<uint32_t> schedule;
  schedule.reserve(size_t(cfg_.iterations));
  for (int it = 0; it < cfg_.iterations; ++it) {
    size_t pos = size_t(it) % epoch.size();
    if (pos == 0) {
      std::shuffle(epoch.begin(), epoch.end(), rng);
    }
    schedule.push_back(epoch[pos]);
  }
  if (begin_iter < cfg_.iterations) {
    std::vector<uint32_t> remaining(schedule.begin() + begin_iter, schedule.end());
    prefetcher.enqueue_schedule(remaining);
  }

  bool stopped = false;
  for (int it = begin_iter; it < cfg_.iterations; ++it) {
    if (callbacks.should_stop && callbacks.should_stop()) {
      stopped = true;
      break;
    }

    FrameBatchGpu batch{};
    std::string err;
    if (!prefetcher.next_frame(batch, err, active_stream)) {
      return make_error("next_frame failed at iter " + std::to_string(it) + ": " + err);
    }
    uint32_t fidx = schedule[size_t(it)];
    auto step_res = step_frame(it, fidx, batch, active_stream);
    if (!step_res) return std::unexpected(step_res.error());

    if (callbacks.on_step) callbacks.on_step(*step_res);
    if (callbacks.should_stop && callbacks.should_stop()) {
      stopped = true;
      break;
    }

    if (eval_interval > 0 && it > 0 && (it % eval_interval == 0) && callbacks.on_eval) {
      auto eval_res = evaluate(prefetcher, active_stream);
      if (!eval_res) return eval_res;
      callbacks.on_eval(it, *eval_res);
    }
  }

  flush_pending_profile(active_stream);
  EvalSummary summary{};
  if (!stopped && run_final_eval) {
    auto eval_res = evaluate(prefetcher, active_stream);
    if (!eval_res) return eval_res;
    summary = std::move(*eval_res);
  }
  if (!stopped && cfg_.crop_to_cropbox && cropbox_.enabled) {
    apply_cropbox_roi(active_stream);
  }
  return summary;
}

}  // namespace geosun::splat
