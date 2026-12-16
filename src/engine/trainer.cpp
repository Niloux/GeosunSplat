/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "engine/trainer.hpp"

#include "base/cuda_check.hpp"
#include "base/log.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>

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
    cudaStream_t stream) {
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

  if (train_stream_ == nullptr) {
    int least_pri = 0;
    int greatest_pri = 0;
    if (cudaDeviceGetStreamPriorityRange(&least_pri, &greatest_pri) == cudaSuccess) {
      if (cudaStreamCreateWithPriority(&train_stream_, cudaStreamNonBlocking, least_pri) != cudaSuccess) {
        (void)cudaGetLastError();
        GSPLAT_CUDA_CHECK(cudaStreamCreateWithFlags(&train_stream_, cudaStreamNonBlocking));
      }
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

  const int max_cap = std::max(cfg_.max_cap, int(model_.count()));
  model_.reserve(size_t(max_cap), active_stream);

  // Partition train/eval splits deterministically
  train_indices_.clear();
  eval_indices_.clear();
  camera_to_lens_.clear();
  std::vector<float> cam_centers_xyz;
  cam_centers_xyz.reserve(frames_.size() * 3);

  for (uint32_t i = 0; i < uint32_t(frames_.size()); ++i) {
    const auto& f = frames_[i];
    if (camera_to_lens_.find(f.camera_id) == camera_to_lens_.end()) {
      int lens_idx = int(camera_to_lens_.size());
      camera_to_lens_[f.camera_id] = lens_idx;
    }

    float c[3];
    compute_camera_center(f, c);
    cam_centers_xyz.push_back(c[0]);
    cam_centers_xyz.push_back(c[1]);
    cam_centers_xyz.push_back(c[2]);

    bool is_test = (!cfg_.eval_all && cfg_.test_every > 1 && (f.uid % uint32_t(cfg_.test_every) == 0u));
    if (is_test) {
      eval_indices_.push_back(i);
    } else {
      train_indices_.push_back(i);
    }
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
  app_cfg.grid_start_iter = cfg_.exposure_grid_start_iter;
  app_cfg.glare_start_iter = cfg_.exposure_grid_start_iter / 4;
  appearance_.init(int(frames_.size()), int(camera_to_lens_.size()), app_cfg, active_stream, &train_frame_mask);

  surfel_prior_.init_from_points(
      model_.means.data(), int(model_.count()), max_cap, 0.25f, active_stream);
  optimizer_.init(max_cap, model_.num_sb_lobes, active_stream);
  mrnf_.init(max_cap, int(model_.count()), int(train_indices_.size()), cam_centers_xyz, active_stream);

  ensure_splat_buffers(max_cap, active_stream);

  h_loss_scalars_.resize(12);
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

  if (!events_ready_) {
    GSPLAT_CUDA_CHECK(cudaEventCreate(&ev_start_));
    GSPLAT_CUDA_CHECK(cudaEventCreate(&ev_raster_fwd_));
    GSPLAT_CUDA_CHECK(cudaEventCreate(&ev_app_fwd_));
    GSPLAT_CUDA_CHECK(cudaEventCreate(&ev_losses_));
    GSPLAT_CUDA_CHECK(cudaEventCreate(&ev_app_bwd_));
    GSPLAT_CUDA_CHECK(cudaEventCreate(&ev_raster_bwd_));
    GSPLAT_CUDA_CHECK(cudaEventCreate(&ev_opt_reg_));
    events_ready_ = true;
  }
  record_params_ready(active_stream);
  return {};
}

Trainer::~Trainer() {
  wait_for_model_readers_host();
  if (train_stream_ != nullptr) {
    cudaStreamSynchronize(train_stream_);
  }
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
  cudaEvent_t slot = reader_done_events_[reader_done_head_];
  if (slot == nullptr) {
    return;
  }
  GSPLAT_CUDA_CHECK(cudaEventRecord(slot, reader_stream));
  reader_done_head_ = (reader_done_head_ + 1u) % uint32_t(kReaderDoneRing);
  if (reader_done_pending_ < uint32_t(kReaderDoneRing)) {
    ++reader_done_pending_;
  }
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

void Trainer::ensure_frame_buffers(int width, int height, cudaStream_t stream) {
  if (width <= buf_w_ && height <= buf_h_) return;
  buf_w_ = std::max(buf_w_, width);
  buf_h_ = std::max(buf_h_, height);
  const size_t hw = size_t(buf_w_) * size_t(buf_h_);

  raw_rgb_.resize(3 * hw, stream);
  corrected_rgb_.resize(3 * hw, stream);
  spatially_lit_rgb_.resize(3 * hw, stream);
  alpha_.resize(hw, stream);
  expected_depth_.resize(hw, stream);
  median_depth_.resize(hw, stream);
  depth_m2_.resize(hw, stream);
  normal_cam_.resize(3 * hw, stream);
  bg_rgb_.resize(3 * hw, stream);

  v_corrected_rgb_.resize(3 * hw, stream);
  v_raw_rgb_.resize(3 * hw, stream);
  v_alpha_.resize(hw, stream);
  v_expected_depth_coupled_.resize(hw, stream);
  v_expected_depth_value_only_.resize(hw, stream);
  v_depth_m2_.resize(hw, stream);
  v_normal_cam_value_only_.resize(3 * hw, stream);
  v_bg_rgb_.resize(3 * hw, stream);
  pixel_error_map_.resize(hw, stream);
  behind_surface_limit_.resize(hw, stream);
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

  max_screen_share_accum_.resize(capacity, stream);
  frame_screen_share_.resize(capacity, stream);
  blend_peak_accum_.resize(capacity, stream);
  rendered_count_accum_.resize(capacity, stream);
  splat_error_accum_.resize(capacity, stream);
  splat_weight_accum_.resize(capacity, stream);
  behind_distrust_accum_.resize(capacity, stream);
  front_confirm_accum_.resize(capacity, stream);
  splat_touched_.resize(capacity, stream);

  max_screen_share_accum_.zero(stream);
  frame_screen_share_.zero(stream);
  blend_peak_accum_.zero(stream);
  rendered_count_accum_.zero(stream);
  splat_error_accum_.zero(stream);
  splat_weight_accum_.zero(stream);
  behind_distrust_accum_.zero(stream);
  front_confirm_accum_.zero(stream);
  splat_touched_.zero(stream);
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
  gpod.mip_filter = true;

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

  if (n_splats > 0) {
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(
        frame_screen_share_.data(), 0, size_t(n_splats) * sizeof(float), stream));
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(
        splat_touched_.data(), 0, size_t(n_splats) * sizeof(uint8_t), stream));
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
    cached_photo_loss_ = s[0] + s[1] + s[2] + s[3] + s[4];
    cached_depth_loss_ = s[5] + s[6];
    cached_normal_loss_ = s[7];
    cached_distortion_loss_ = s[8];
    cached_reg_loss_ = s[9] + s[10] + s[11];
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

  const bool do_profile = events_ready_ && (iter == 100 || iter == 250 || (iter > 0 && iter % 500 == 0));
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

  AppearanceForwardOutput app_out{};
  app_out.corrected_rgb = corrected_rgb_.data();
  app_out.spatially_lit_rgb = spatially_lit_rgb_.data();
  appearance_.forward(app_in, app_out, stream);
  if (do_profile) {
    GSPLAT_CUDA_CHECK(cudaEventRecord(ev_app_fwd_, stream));
  }

  PhotometricLossConfig photo_cfg{};
  photo_cfg.lambda_dssim = cfg_.lambda_dssim;
  photo_cfg.gradient_loss_weight = cfg_.gradient_loss_weight;
  photo_cfg.thin_structure_weight = cfg_.thin_structure_weight;
  photo_cfg.color_variance_weight = cfg_.color_variance_weight;
  photo_cfg.color_variance_warmup = cfg_.color_variance_warmup;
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
  photo_in.spatially_lit_rgb = spatially_lit_rgb_.data();
  photo_in.gt_rgb = batch.rgb_chw;
  photo_in.alpha = alpha_.data();
  photo_in.expected_depth = expected_depth_.data();
  photo_in.mask_band = batch.mask_band;
  photo_in.bg_is_image = bg_is_image;

  PhotometricLossOutput photo_out{};
  photo_out.v_corrected_rgb = v_corrected_rgb_.data();
  photo_out.v_alpha = v_alpha_.data();
  photo_out.pixel_error_map = pixel_error_map_.data();
  photo_loss_.compute(photo_cfg, photo_in, photo_out, stream);
  GSPLAT_CUDA_CHECK(cudaGetLastError());

  const int behind_start =
      (cfg_.iterations >= 2000) ? std::min(1000, std::max(0, cfg_.stop_refine / 6)) : 0;

  GeometryLossConfig geom_cfg{};
  geom_cfg.use_depth_loss = cfg_.use_depth_loss;
  geom_cfg.depth_loss_weight = cfg_.depth_loss_weight;
  geom_cfg.use_normal_loss = cfg_.use_normal_loss;
  geom_cfg.normal_loss_weight = cfg_.normal_loss_weight;
  geom_cfg.depth_distortion_weight = cfg_.depth_distortion_weight;
  geom_cfg.value_only_geometry_grad = cfg_.value_only_geometry_grad;
  geom_cfg.use_mask = cfg_.use_mask;
  geom_cfg.behind_start_iter = behind_start;
  geom_cfg.download_scalars = false;
  geom_cfg.async_scalar_dst = sample_scalars ? (h_loss_scalars_.data() + 5) : nullptr;

  GeometryLossInput geom_in{};
  geom_in.iter = iter;
  geom_in.width = W;
  geom_in.height = H;
  geom_in.sup_width = batch.sup_w;
  geom_in.sup_height = batch.sup_h;
  geom_in.depth_min_m = batch.depth_min_m;
  geom_in.depth_max_m = batch.depth_max_m;
  geom_in.alpha = alpha_.data();
  geom_in.expected_depth = expected_depth_.data();
  geom_in.depth_m2 = depth_m2_.data();
  geom_in.normal_cam = normal_cam_.data();
  geom_in.mask_band = batch.mask_band;
  geom_in.depth_u16 = batch.depth_u16;
  geom_in.normal_oct16 = batch.normal_oct16;

  GeometryLossOutput geom_out{};
  geom_out.v_alpha = v_alpha_.data();
  geom_out.v_expected_depth_coupled = v_expected_depth_coupled_.data();
  geom_out.v_expected_depth_value_only = v_expected_depth_value_only_.data();
  geom_out.v_depth_m2 = v_depth_m2_.data();
  geom_out.v_normal_cam_value_only = v_normal_cam_value_only_.data();
  geom_out.behind_surface_limit = behind_surface_limit_.data();
  geom_loss_.compute(geom_cfg, geom_in, geom_out, stream);
  GSPLAT_CUDA_CHECK(cudaGetLastError());
  if (do_profile) {
    GSPLAT_CUDA_CHECK(cudaEventRecord(ev_losses_, stream));
  }

  if (bg_is_image) {
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(v_bg_rgb_.data(), 0, 3 * hw * sizeof(float), stream));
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
  app_bin.v_corrected_rgb = v_corrected_rgb_.data();

  AppearanceBackwardOutput app_bout{};
  app_bout.v_raw_rgb = v_raw_rgb_.data();
  app_bout.v_alpha_accum = v_alpha_.data();
  app_bout.v_bg_rgb_accum = bg_is_image ? v_bg_rgb_.data() : nullptr;
  appearance_.backward(app_bin, app_bout, stream);
  if (do_profile) {
    GSPLAT_CUDA_CHECK(cudaEventRecord(ev_app_bwd_, stream));
  }

  raster::RasterBackwardIn rbin{};
  rbin.v_rgb = v_raw_rgb_.data();
  rbin.v_alpha = v_alpha_.data();
  rbin.v_expected_depth_coupled = v_expected_depth_coupled_.data();
  rbin.v_expected_depth_value_only = v_expected_depth_value_only_.data();
  rbin.v_depth_m2 = v_depth_m2_.data();
  rbin.v_normal_cam_value_only = v_normal_cam_value_only_.data();
  rbin.pixel_error_map = pixel_error_map_.data();
  rbin.behind_surface_limit = behind_surface_limit_.data();

  raster::GaussianGradOut rgout{};
  rgout.v_means = v_means_.data();
  rgout.v_quats = v_quats_.data();
  rgout.v_log_scales = v_log_scales_.data();
  rgout.v_logit_opacities = v_logit_opacities_.data();
  rgout.v_sh0 = v_sh0_.data();
  rgout.v_sb_lobes = use_sb_now ? v_sb_lobes_.data() : nullptr;
  rgout.v_bg_rgb = bg_is_image ? v_bg_rgb_.data() : nullptr;
  rgout.splat_error_accum = splat_error_accum_.data();
  rgout.splat_weight_accum = splat_weight_accum_.data();
  rgout.behind_distrust_accum = behind_distrust_accum_.data();
  rgout.front_confirm_accum = front_confirm_accum_.data();
  rgout.blend_peak_accum = blend_peak_accum_.data();
  rgout.splat_touched = splat_touched_.data();

  if (!raster::rasterize_backward(cam, gpod, saved, arena_.as_scratch_allocator(), rbin, rgout, stream)) {
    return make_error("rasterize_backward failed");
  }
  GSPLAT_CUDA_CHECK(cudaGetLastError());
  if (do_profile) {
    GSPLAT_CUDA_CHECK(cudaEventRecord(ev_raster_bwd_, stream));
  }

  float cam_pos[3];
  compute_camera_center(meta, cam_pos);

  SplatRegularizerConfig reg_cfg{};
  reg_cfg.opacity_reg = cfg_.opacity_reg;
  reg_cfg.scale_reg = cfg_.scale_reg;
  reg_cfg.erank_reg = cfg_.erank_reg;
  reg_cfg.dc_reg = cfg_.dc_reg;
  reg_cfg.max_screen_share = cfg_.max_screen_share;
  reg_cfg.sb_lobes = model_.num_sb_lobes;
  reg_cfg.sb_start_iter = cfg_.sb_start_iter;
  reg_cfg.sb_color_reg = cfg_.sb_color_reg;
  reg_cfg.sb_chroma_reg = cfg_.sb_chroma_reg;
  reg_cfg.crop_to_cropbox = cfg_.crop_to_cropbox;
  reg_cfg.cropbox_loss_weight = cfg_.cropbox_loss_weight;
  reg_cfg.download_scalars = false;
  reg_cfg.async_scalar_dst = (sample_scalars && n_splats > 0) ? (h_loss_scalars_.data() + 9) : nullptr;
  if (sample_scalars && n_splats <= 0) {
    h_loss_scalars_.data()[9] = 0.0f;
    h_loss_scalars_.data()[10] = 0.0f;
    h_loss_scalars_.data()[11] = 0.0f;
  }

  SplatRegularizerInput reg_in{};
  reg_in.iter = iter;
  reg_in.count = n_splats;
  std::memcpy(reg_in.cam_pos, cam_pos, sizeof(cam_pos));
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
  reg_in.behind_distrust_accum = behind_distrust_accum_.data();
  reg_in.splat_weight_accum = splat_weight_accum_.data();
  reg_in.splat_touched = splat_touched_.data();

  SplatRegularizerGradOut reg_out{};
  reg_out.v_means = v_means_.data();
  reg_out.v_quats = v_quats_.data();
  reg_out.v_log_scales = v_log_scales_.data();
  reg_out.v_logit_opacities = v_logit_opacities_.data();
  reg_out.v_sh0 = v_sh0_.data();
  reg_out.v_sb_lobes = use_sb_now ? v_sb_lobes_.data() : nullptr;
  surfel_prior_.accumulate(reg_cfg, reg_in, reg_out, stream);
  GSPLAT_CUDA_CHECK(cudaGetLastError());

  TrainStepMetrics metrics{};
  metrics.iter = iter;
  metrics.active_splats = n_splats;

  {
    // Lock model_access_mutex_ only during in-place writes and topology updates;
    // GPU-side reader/writer events avoid stalling the UI render thread.
    std::unique_lock<std::shared_mutex> access_lk(model_access_mutex_);
    wait_for_model_readers(stream);

    // Optimizer steps
    OptimizerConfig opt_cfg{};
    opt_cfg.means_lr = cfg_.means_lr;
    opt_cfg.quats_lr = cfg_.quat_lr;
    opt_cfg.scales_lr = cfg_.scale_lr;
    opt_cfg.opacity_lr = cfg_.opacity_lr;
    opt_cfg.sh0_lr = cfg_.sh0_lr;
    opt_cfg.sb_lr = cfg_.sb_params_lr;
    opt_cfg.sb_start_iter = cfg_.sb_start_iter;
    opt_cfg.sb_min_beta = cfg_.sb_min_beta;
    opt_cfg.max_screen_share = cfg_.max_screen_share;
    opt_cfg.cropbox_lr_scale = cfg_.cropbox_lr_scale;

    OptimizerStepInput opt_in{};
    opt_in.iter = iter;
    opt_in.max_iters = cfg_.iterations;
    opt_in.count = n_splats;
    opt_in.num_sb_lobes = model_.num_sb_lobes;
    opt_in.scene_scale = model_.scene_scale;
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
    opt_in.splat_touched = splat_touched_.data();
    opt_in.rendered_count_accum = rendered_count_accum_.data();
    optimizer_.step(opt_cfg, opt_in, stream);
    GSPLAT_CUDA_CHECK(cudaGetLastError());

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
    }

    if (sample_scalars) {
      GSPLAT_CUDA_CHECK(cudaEventRecord(ev_scalars_ready_, stream));
      scalars_in_flight_ = true;
    }

    // Periodic MRNF densification / pruning / exchange
    if (iter > 0 && cfg_.refine_every > 0 && (iter % cfg_.refine_every == 0) && iter < cfg_.stop_refine) {
      MrnfConfig mcfg{};
      mcfg.max_cap = cfg_.max_cap;
      mcfg.refine_every = cfg_.refine_every;
      mcfg.stop_refine = cfg_.stop_refine;
      mcfg.grow_until_iter = cfg_.grow_until_iter;
      mcfg.morton_reorder_interval = cfg_.morton_reorder_interval;
      mcfg.cropbox_growth_inside = cfg_.cropbox_growth_inside;
      mcfg.behind_start_iter = behind_start;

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
      mbuf.splat_weight_accum = splat_weight_accum_.data();
      mbuf.behind_distrust_accum = behind_distrust_accum_.data();
      mbuf.front_confirm_accum = front_confirm_accum_.data();
      mbuf.rendered_count_accum = rendered_count_accum_.data();
      mbuf.max_screen_share_accum = max_screen_share_accum_.data();
      mbuf.blend_peak_accum = blend_peak_accum_.data();

      MrnfRefineStats rstats = mrnf_.refine(
          iter, mcfg, cropbox_, mbuf, mrnf_reset_slots_, mrnf_surfel_gather_, stream);
      GSPLAT_CUDA_CHECK(cudaGetLastError());
      if (size_t(mbuf.count) > model_.capacity()) {
        wait_for_model_readers_host();
      }
      model_.resize(size_t(mbuf.count), stream);
      if (!mrnf_reset_slots_.empty()) {
        optimizer_.reset_slots(mrnf_reset_slots_.data(), int(mrnf_reset_slots_.size()), stream);
      }
      if (!mrnf_surfel_gather_.empty()) {
        surfel_prior_.gather_from_indices(mrnf_surfel_gather_.data(), int(mrnf_surfel_gather_.size()), stream);
      }
      metrics.refined = true;
      metrics.active_splats = rstats.active_count;
    }

    // Periodic Morton Z-order reorder
    if (iter > 0 && cfg_.morton_reorder_interval > 0 && (iter % cfg_.morton_reorder_interval == 0)) {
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
      mbuf.splat_weight_accum = splat_weight_accum_.data();
      mbuf.behind_distrust_accum = behind_distrust_accum_.data();
      mbuf.front_confirm_accum = front_confirm_accum_.data();
      mbuf.rendered_count_accum = rendered_count_accum_.data();
      mbuf.max_screen_share_accum = max_screen_share_accum_.data();
      mbuf.blend_peak_accum = blend_peak_accum_.data();

      int new_active = mrnf_.morton_reorder(mbuf, mrnf_new_to_old_, stream);
      GSPLAT_CUDA_CHECK(cudaGetLastError());
      if (size_t(new_active) > model_.capacity()) {
        wait_for_model_readers_host();
      }
      model_.resize(size_t(new_active), stream);
      if (new_active > 0 && !mrnf_new_to_old_.empty()) {
        optimizer_.permute_state(mrnf_new_to_old_.data(), new_active, stream);
        surfel_prior_.gather_from_indices(mrnf_new_to_old_.data(), new_active, stream);
      }
      metrics.reordered = true;
      metrics.active_splats = new_active;
    }

    record_params_ready(stream);
  }

  if (do_profile) {
    GSPLAT_CUDA_CHECK(cudaEventSynchronize(ev_opt_reg_));
    float ms_total = 0.0f, ms_rf = 0.0f, ms_af = 0.0f, ms_l = 0.0f, ms_ab = 0.0f, ms_rb = 0.0f, ms_opt = 0.0f;
    cudaEventElapsedTime(&ms_total, ev_start_, ev_opt_reg_);
    cudaEventElapsedTime(&ms_rf, ev_start_, ev_raster_fwd_);
    cudaEventElapsedTime(&ms_af, ev_raster_fwd_, ev_app_fwd_);
    cudaEventElapsedTime(&ms_l, ev_app_fwd_, ev_losses_);
    cudaEventElapsedTime(&ms_ab, ev_losses_, ev_app_bwd_);
    cudaEventElapsedTime(&ms_rb, ev_app_bwd_, ev_raster_bwd_);
    cudaEventElapsedTime(&ms_opt, ev_raster_bwd_, ev_opt_reg_);
    geosun::splat::log::info(
        "[Perf iter={}] total={:.2f} ms/it (raster_fwd={:.2f}, app_fwd={:.2f}, "
        "losses={:.2f}, app_bwd={:.2f}, raster_bwd={:.2f}, opt_reg={:.2f}, splats={})",
        iter, ms_total, ms_rf, ms_af, ms_l, ms_ab, ms_rb, ms_opt, n_splats);
  }

  if (sample_scalars && (iter == 0 || iter + 1 >= cfg_.iterations)) {
    GSPLAT_CUDA_CHECK(cudaEventSynchronize(ev_scalars_ready_));
    harvest_loss_scalars();
    scalars_in_flight_ = false;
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

Result<EvalSummary> Trainer::evaluate(FramePrefetcher& prefetcher, cudaStream_t stream) {
  stream = (stream != nullptr) ? stream : train_stream_;
  EvalSummary summary{};
  double sum_psnr = 0.0, sum_ssim = 0.0, sum_l1 = 0.0;
  for (uint32_t idx : eval_indices_) {
    FrameBatchGpu batch{};
    std::string err;
    if (!prefetcher.fetch_frame(idx, batch, err, stream)) {
      return make_error("evaluate fetch_frame failed: " + err);
    }
    EvalViewMetrics m = evaluator_.evaluate_view(
        frames_[idx], batch, model_,
        (cfg_.use_skybox && !skybox_.locked_closed_black) ? &skybox_ : nullptr,
        cfg_.use_mask, arena_, stream);
    sum_psnr += m.psnr;
    sum_ssim += m.ssim;
    sum_l1 += m.l1;
    summary.per_view.push_back(m);
  }
  summary.num_views = int(summary.per_view.size());
  if (summary.num_views > 0) {
    summary.mean_psnr = float(sum_psnr / summary.num_views);
    summary.mean_ssim = float(sum_ssim / summary.num_views);
    summary.mean_l1 = float(sum_l1 / summary.num_views);
  }
  return summary;
}

Result<EvalSummary> Trainer::run(
    FramePrefetcher& prefetcher,
    const TrainCallbacks& callbacks,
    int eval_interval,
    cudaStream_t stream,
    bool run_final_eval) {
  const cudaStream_t active_stream = (stream != nullptr) ? stream : train_stream_;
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
  prefetcher.enqueue_schedule(schedule);

  bool stopped = false;
  for (int it = 0; it < cfg_.iterations; ++it) {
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

  if (stopped || !run_final_eval) {
    return EvalSummary{};
  }
  return evaluate(prefetcher, active_stream);
}

}  // namespace geosun::splat
