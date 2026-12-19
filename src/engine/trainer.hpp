/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/gpu_buffer.hpp"
#include "base/phase_arena.hpp"
#include "base/result.hpp"
#include "engine/appearance/physical_appearance_chain.hpp"
#include "engine/density/mrnf_controller.hpp"
#include "engine/eval/evaluator.hpp"
#include "engine/losses/geometry_losses.hpp"
#include "engine/losses/photometric_losses.hpp"
#include "engine/losses/splat_regularizer.hpp"
#include "engine/optim/joint_adam_optimizer.hpp"
#include "engine/raster/raster_api.hpp"
#include "io/checkpoint_io.hpp"
#include "io/frame_prefetcher.hpp"
#include "model/gaussian_model.hpp"
#include "model/train_config.hpp"
#include "model/types.hpp"

#include <cuda_runtime.h>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

namespace geosun::splat {

struct TrainStepMetrics {
  int iter = 0;
  int active_splats = 0;
  float total_loss = 0.0f;
  float photometric_loss = 0.0f;
  float depth_loss = 0.0f;
  float normal_loss = 0.0f;
  float distortion_loss = 0.0f;
  float reg_loss = 0.0f;
  bool refined = false;
  bool reordered = false;
};

struct TrainCallbacks {
  std::function<void(const TrainStepMetrics&)> on_step;
  std::function<void(int iter, const EvalSummary&)> on_eval;
  std::function<bool()> should_stop;
};

struct TrainerMemoryBreakdown {
  size_t model_bytes = 0;         // GaussianModel + SkyboxSH
  size_t optimizer_bytes = 0;     // JointAdamOptimizer (m/v + steps)
  size_t grad_density_bytes = 0;  // Trainer splat grads/accum + MrnfController + SplatRegularizer
  size_t arena_mapped_bytes = 0;  // Trainer PhaseArena mapped
  size_t arena_peak_bytes = 0;    // Trainer PhaseArena peak
  size_t frame_app_bytes = 0;     // Trainer frame buffers + Appearance + Loss runners + Evaluator
  size_t snapshot_bytes = 0;      // Double-buffered ViewerSnapshot slots
  int64_t splat_count = 0;
  int64_t splat_capacity = 0;
};

struct StepTimingBreakdown {
  bool valid = false;
  int sample_iter = 0;
  int sample_count = 0;
  // GPU stages (EMA ms, smoothed over non-blocking periodic samples)
  float raster_fwd_ms = 0.0f;
  float app_fwd_ms = 0.0f;
  float losses_ms = 0.0f;
  float app_bwd_ms = 0.0f;
  float raster_bwd_ms = 0.0f;
  float opt_reg_ms = 0.0f;
  float gpu_step_total_ms = 0.0f;
  // Infrequent maintenance ops (last actual ms & amortized ms/iter)
  float last_mrnf_ms = 0.0f;
  float mrnf_amortized_ms = 0.0f;
  int mrnf_count = 0;
  float last_morton_ms = 0.0f;
  float morton_amortized_ms = 0.0f;
  int morton_count = 0;
};

// Clean single-mainline 3DGUT + PhysicalAppearanceChain trainer driving:
//   Phase A (PhaseArena rasterize_forward) -> Phase B (appearance + losses + backward + optim + MRNF).
class Trainer {
 public:
  Trainer() = default;
  ~Trainer();

  Trainer(const Trainer&) = delete;
  Trainer& operator=(const Trainer&) = delete;

  Status init(const TrainConfig& cfg,
              const OrientedCropBox& cropbox,
              std::vector<CameraFrameMeta> frames,
              GaussianModel initial_model,
              bool locked_closed_black = false,
              cudaStream_t stream = nullptr,
              const std::vector<float>* reference_las_xyz = nullptr,
              const std::filesystem::path& supervision_pack_path = {},
              const std::vector<float>* sfm_anchor_xyz = nullptr);

  // Executes a single training iteration on the provided GPU frame batch.
  Result<TrainStepMetrics> step_frame(int iter,
                                      uint32_t frame_index,
                                      const FrameBatchGpu& batch,
                                      cudaStream_t stream = nullptr);

  // Full training loop consuming FramePrefetcher.
  Result<EvalSummary> run(FramePrefetcher& prefetcher,
                          const TrainCallbacks& callbacks = {},
                          int eval_interval = 5000,
                          cudaStream_t stream = nullptr,
                          bool run_final_eval = true);

  // Host-only startup preflight for perceptual VGG-16 eval weights (zero GPU allocation).
  Status preflight_eval_weights(const std::filesystem::path& cli_override,
                                bool delivery_mode,
                                std::string& out_warning) {
    return evaluator_.preflight_perceptual_weights(cli_override, delivery_mode, out_warning);
  }

  // Deterministic diffuse evaluation on held-out test views (strips appearance & SB).
  Result<EvalSummary> evaluate(FramePrefetcher& prefetcher,
                               cudaStream_t stream = nullptr,
                               const std::function<void(int, int)>& on_progress = {},
                               const std::function<bool()>& should_stop = {},
                               bool* out_cancelled = nullptr);

  // Post-eval oriented cropbox ROI pruning & compaction (syncs model & optimizer).
  int apply_cropbox_roi(cudaStream_t stream = nullptr);

  void export_checkpoint_states(OptimizerStateSnapshot& opt_out,
                                AppearanceStateSnapshot& app_out,
                                cudaStream_t stream = nullptr) const;
  Status restore_from_checkpoint(const CheckpointData& ckpt,
                                 cudaStream_t stream = nullptr);
  int start_iteration() const noexcept { return start_iter_; }
  bool is_roi_cropped() const noexcept { return roi_cropped_.load(std::memory_order_acquire); }
  bool has_perceptual_weights() const noexcept { return evaluator_.has_perceptual_weights(); }
  TrainerMemoryBreakdown memory_breakdown() const noexcept;
  StepTimingBreakdown step_timing() const noexcept;
  void flush_pending_profile(cudaStream_t stream = nullptr);

  struct ViewerSnapshot {
    GaussianModel model;  // diffuse-only copy (num_sb_lobes == 0)
    SkyboxSH skybox;      // coeffs only + locked_closed_black
    int iter = -1;
  };

  const TrainConfig& config() const noexcept { return cfg_; }
  const OrientedCropBox& cropbox() const noexcept { return cropbox_; }
  const GaussianModel& model() const noexcept { return model_; }
  GaussianModel& mutable_model() noexcept { return model_; }
  const SkyboxSH& skybox() const noexcept { return skybox_; }
  const PhysicalAppearanceChain& appearance() const noexcept { return appearance_; }
  const std::vector<uint32_t>& train_indices() const noexcept { return train_indices_; }
  const std::vector<uint32_t>& eval_indices() const noexcept { return eval_indices_; }
  cudaStream_t stream() const noexcept { return train_stream_; }
  std::shared_mutex& model_access_mutex() const noexcept { return model_access_mutex_; }
  void begin_model_read(cudaStream_t reader_stream) const;
  void end_model_read(cudaStream_t reader_stream) const;
  void prepare_viewer_read() const;
  void notify_viewer_acquired() const;
  void cancel_viewer_wait() const;

  // Decoupled async GPU snapshot for lock-free interactive viewing during training.
  // Headless training never allocates snapshot memory unless request_viewer_snapshot() is called.
  void request_viewer_snapshot() const noexcept;
  bool has_viewer_snapshot() const noexcept;
  int viewer_snapshot_iter() const noexcept;
  const ViewerSnapshot* acquire_viewer_snapshot(int& out_slot_idx) const;
  void release_viewer_snapshot(int slot_idx, cudaStream_t reader_stream) const;
  void release_viewer_snapshot_buffers();
  int lens_index_for_camera(int32_t camera_id) const noexcept {
    const auto it = camera_to_lens_.find(camera_id);
    return it != camera_to_lens_.end() ? it->second : 0;
  }

 private:
  struct ViewerSnapshotSlot {
    ViewerSnapshot snap;
    cudaEvent_t write_done = nullptr;
    cudaEvent_t read_done = nullptr;
    bool write_in_flight = false;
    bool read_recorded = false;
  };

  void ensure_frame_buffers(int width, int height, cudaStream_t stream);
  void ensure_splat_buffers(int capacity, cudaStream_t stream);
  MrnfModelBuffers build_mrnf_model_buffers();
  BehindEvidenceBuffers build_behind_evidence_buffers();
  void wait_for_model_readers(cudaStream_t writer_stream);
  void wait_for_model_readers_host();
  void record_params_ready(cudaStream_t stream);
  void poll_snapshot_write_locked() const noexcept;
  void maybe_publish_viewer_snapshot(int iter, cudaStream_t stream);
  bool ensure_snapshot_slot_capacity(ViewerSnapshotSlot& slot, size_t n);
  static void free_snapshot_slot_buffers(ViewerSnapshotSlot& slot) noexcept;
  size_t compute_snapshot_gpu_bytes_locked() const noexcept;
  void update_memory_breakdown();
  void poll_pending_profile(bool force_sync, int current_iter);

  TrainConfig cfg_{};
  OrientedCropBox cropbox_{};
  std::vector<CameraFrameMeta> frames_;
  std::vector<uint32_t> train_indices_;
  std::vector<uint32_t> eval_indices_;
  std::vector<DepthAnchor> depth_anchors_;
  std::unordered_map<int32_t, int> camera_to_lens_;
  float sky_up_[3] = {0.0f, -1.0f, 0.0f};

  GaussianModel model_;
  SkyboxSH skybox_;
  PhaseArena arena_;

  PhysicalAppearanceChain appearance_;
  PhotometricLossRunner photo_loss_;
  GeometryLossRunner geom_loss_;
  SplatRegularizer splat_reg_;
  JointAdamOptimizer optimizer_;
  MrnfController mrnf_;
  DiffuseEvaluator evaluator_;

  // Reusable per-frame GPU buffers (sized to max observed W*H)
  int buf_w_ = 0;
  int buf_h_ = 0;
  GpuBuffer<float> raw_rgb_;
  GpuBuffer<float> corrected_rgb_;
  GpuBuffer<float> alpha_;
  GpuBuffer<float> expected_depth_;
  GpuBuffer<float> median_depth_;
  GpuBuffer<float> depth_m2_;
  GpuBuffer<float> normal_cam_;
  GpuBuffer<float> bg_rgb_;

  GpuBuffer<float> v_corrected_rgb_;
  GpuBuffer<float> v_spatially_lit_rgb_;
  GpuBuffer<float> v_raw_rgb_;
  GpuBuffer<float> v_alpha_;
  GpuBuffer<float> v_expected_depth_coupled_;
  GpuBuffer<float> v_expected_depth_value_only_;
  GpuBuffer<float> v_median_depth_;
  GpuBuffer<float> v_depth_m2_;
  GpuBuffer<float> v_normal_cam_value_only_;
  GpuBuffer<float> v_bg_rgb_;
  GpuBuffer<float> pixel_error_map_;
  GpuBuffer<float> free_space_limit_;
  GpuBuffer<float> free_space_weight_;
  GpuBuffer<float> behind_surface_limit_;
  GpuBuffer<float> behind_surface_weight_;
  GpuBuffer<float> prior_surface_depth_;

  // Reusable per-splat gradient & MRNF accumulators (sized to max_cap)
  int splat_buf_cap_ = 0;
  GpuBuffer<float> v_means_;
  GpuBuffer<float> v_quats_;
  GpuBuffer<float> v_log_scales_;
  GpuBuffer<float> v_logit_opacities_;
  GpuBuffer<float> v_sh0_;
  GpuBuffer<float> v_sb_lobes_;

  GpuBuffer<float> max_screen_share_accum_;
  GpuBuffer<float> frame_screen_share_;
  GpuBuffer<float> blend_peak_accum_;
  GpuBuffer<uint32_t> rendered_count_accum_;
  GpuBuffer<float> splat_error_accum_;
  GpuBuffer<uint32_t> error_view_count_accum_;
  GpuBuffer<float> marginal_sens_accum_;
  GpuBuffer<uint32_t> sens_view_count_accum_;
  GpuBuffer<float> transition_weight_accum_;
  GpuBuffer<float> transition_total_weight_accum_;
  GpuBuffer<float> splat_weight_accum_;
  GpuBuffer<float> frame_blend_weight_;
  GpuBuffer<float> frame_splat_error_;
  GpuBuffer<float> frame_marginal_sens_;
  GpuBuffer<float> frame_transition_weight_;
  GpuBuffer<float> frame_fg_weight_;
  GpuBuffer<float> behind_front_ema_;
  GpuBuffer<float> behind_back_ema_;
  GpuBuffer<float> behind_obs_ema_;
  GpuBuffer<float> behind_front_confirm_;
  GpuBuffer<float> behind_distrust_;
  GpuBuffer<float> behind_step_front_;
  GpuBuffer<float> behind_step_back_;
  GpuBuffer<float> behind_step_confirm_;
  GpuBuffer<uint8_t> splat_in_roi_mask_;
  GpuBuffer<uint8_t> splat_touched_;
  GpuBuffer<int> mrnf_reset_slots_;
  GpuBuffer<int> mrnf_new_to_old_;

  // Cached loss scalars (refreshed asynchronously via pinned memory + CUDA event)
  PinnedBuffer<float> h_loss_scalars_;
  cudaEvent_t ev_scalars_ready_ = nullptr;
  bool scalars_in_flight_ = false;
  float cached_photo_loss_ = 0.0f;
  float cached_depth_loss_ = 0.0f;
  float cached_normal_loss_ = 0.0f;
  float cached_distortion_loss_ = 0.0f;
  float cached_reg_loss_ = 0.0f;
  float cached_dc_max_rgb_ = 1.0f;
  float median_scene_size_ = 1.0f;
  int start_iter_ = 0;

  // Periodic CUDA event timing (recorded only every 500 iterations)
  cudaStream_t train_stream_ = nullptr;
  mutable std::shared_mutex model_access_mutex_;
  mutable std::mutex stream_sync_mutex_;
  mutable std::atomic<uint32_t> viewer_waiters_{0};
  cudaEvent_t params_ready_event_ = nullptr;
  bool params_ready_recorded_ = false;
  static constexpr size_t kReaderDoneRing = 8;
  std::array<cudaEvent_t, kReaderDoneRing> reader_done_events_{};
  mutable uint32_t reader_done_head_ = 0;
  mutable uint32_t reader_done_pending_ = 0;

  mutable std::mutex snapshot_mutex_;
  mutable std::condition_variable snapshot_read_cv_;
  mutable std::array<ViewerSnapshotSlot, 2> snapshot_slots_{};
  mutable int snapshot_front_idx_ = -1;
  mutable int snapshot_write_idx_ = -1;
  mutable int snapshot_active_read_idx_ = -1;
  mutable std::atomic<bool> snapshot_requested_{false};
  mutable std::atomic<bool> snapshot_write_in_flight_{false};
  mutable std::atomic<bool> snapshot_available_{false};
  mutable std::atomic<int> snapshot_front_iter_{-1};
  mutable std::atomic<size_t> snapshot_gpu_bytes_{0};
  std::atomic<bool> roi_cropped_{false};

  mutable std::mutex telemetry_mutex_;
  TrainerMemoryBreakdown mem_breakdown_{};
  StepTimingBreakdown step_timing_{};

  bool events_ready_ = false;
  cudaEvent_t ev_start_ = nullptr;
  cudaEvent_t ev_raster_fwd_ = nullptr;
  cudaEvent_t ev_app_fwd_ = nullptr;
  cudaEvent_t ev_losses_ = nullptr;
  cudaEvent_t ev_app_bwd_ = nullptr;
  cudaEvent_t ev_raster_bwd_ = nullptr;
  cudaEvent_t ev_opt_reg_ = nullptr;
  cudaEvent_t ev_mrnf_start_ = nullptr;
  cudaEvent_t ev_mrnf_end_ = nullptr;
  cudaEvent_t ev_morton_start_ = nullptr;
  cudaEvent_t ev_morton_end_ = nullptr;
  bool profile_in_flight_ = false;
  int profile_iter_ = -1;
  int profile_splats_ = 0;
  bool profile_log_info_ = false;
  bool mrnf_timing_in_flight_ = false;
  int mrnf_timing_iter_ = -1;
  bool morton_timing_in_flight_ = false;
};

}  // namespace geosun::splat
