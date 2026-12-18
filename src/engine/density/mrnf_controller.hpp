/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/gpu_buffer.hpp"
#include "model/types.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace geosun::splat {

enum class MrnfRefineMode : uint8_t {
  Full = 0,
  CleanupOnly = 1,   // stop_refine: Phase 1 + Phase 2 + reset accumulators (no split/exchange/decay)
  FinalCleanup = 2,  // final_iter: dead/NaN/ghost/behind/stale cleanup only (no capsule, no split)
};

struct MrnfConfig {
  int total_iterations = 30000;
  int max_cap = 3000000;
  int refine_every = 163;
  int stop_refine = 28500;
  int grow_until_iter = 27500;
  int morton_reorder_interval = 1000;

  int max_grow_per_step = 0;  // 0 => auto ceil(0.05 * target_cap_)
  float min_split_scale = 1e-4f;
  float min_split_opacity = 0.05f;
  float min_opacity = 1.0f / 255.0f;
  float max_world_scale_frac = 0.25f;

  float max_screen_share = 0.08f;
  float oversize_split_fraction = 0.15f;
  float reclaim_max_fraction = 0.025f;
  float reclaim_step_cap = 0.02f;

  float solid_elongation_ratio = 6.0f;
  float transition_elongation_ratio = 18.0f;

  float camera_capsule_radius_m = 0.15f;
  float cropbox_growth_inside = 0.95f;
  int behind_start_iter = 0;

  // Rendered-only post-refine gentle decay
  float opacity_decay = 0.004f;
  float scale_decay = 0.002f;
};

struct MrnfModelBuffers {
  int count = 0;         // Current allocated slot count (<= max_cap)
  int num_sb_lobes = 2;
  float scene_scale = 1.0f;

  float* means = nullptr;
  float* quats = nullptr;
  float* log_scales = nullptr;
  float* logit_opacities = nullptr;
  float* sh0 = nullptr;
  float* sb_lobes = nullptr;
  uint8_t* free_mask = nullptr;  // [max_cap] (1=free/deleted, 0=active)

  // Per-window accumulators (read & reset after refine; permuted on morton_reorder)
  float* splat_error_accum = nullptr;               // sum of per-frame e^0.2
  uint32_t* error_view_count_accum = nullptr;       // views with err > 0 (optional -> fallback rendered_count)
  float* marginal_sens_accum = nullptr;             // sum of per-frame exact removal sensitivity m_i
  uint32_t* sens_view_count_accum = nullptr;        // rendered views contributing sensitivity (optional)
  float* transition_weight_accum = nullptr;         // sum of blend weight in Transition pixels
  float* transition_total_weight_accum = nullptr;   // sum of blend weight in foreground (Solid||Transition) pixels
  float* splat_weight_accum = nullptr;              // total linear blend weight
  float* behind_distrust_accum = nullptr;           // linear behind-surface evidence
  float* front_confirm_accum = nullptr;             // linear front-surface confirmation
  uint32_t* rendered_count_accum = nullptr;         // touched frame count in window
  float* max_screen_share_accum = nullptr;          // peak dimensionless angular screen share in window
  float* blend_peak_accum = nullptr;                // peak w_i = alpha_i * T_i in window
};

struct MrnfRefineStats {
  int pruned_dead = 0;
  int pruned_capsule = 0;
  int pruned_ghost = 0;
  int pruned_behind = 0;
  int pruned_stale = 0;
  int retired_dead_zone = 0;
  int exchanged_slots = 0;
  int split_oversize = 0;
  int split_need = 0;
  int split_created = 0;
  int clamped_needles = 0;
  int active_count = 0;
  int new_count = 0;
  bool at_cap = false;
};

class MrnfController {
 public:
  MrnfController() = default;
  ~MrnfController() = default;

  // Initializes persistent per-splat state and camera free-space capsules.
  // When `init_means_dev` is non-null, per-capsule radii are derived adaptively from local d10 point distance.
  // NaN coordinates in `camera_centers_xyz` act as trajectory breaks (e.g. between camera lenses).
  void init(int max_cap,
            int initial_count,
            int num_views,
            const std::vector<float>& camera_centers_xyz,
            const float* init_means_dev = nullptr,
            float max_capsule_radius_m = 0.15f,
            cudaStream_t stream = nullptr,
            const uint8_t* init_free_mask_dev = nullptr,
            int init_means_count = -1);

  // Executes one Anchored-MRNF v2 cycle according to `mode`.
  MrnfRefineStats refine(int iter,
                         const MrnfConfig& cfg,
                         const OrientedCropBox& cropbox,
                         MrnfModelBuffers& model,
                         GpuBuffer<int>& out_reset_slots,
                         cudaStream_t stream = nullptr,
                         MrnfRefineMode mode = MrnfRefineMode::Full);

  // Periodic 63-bit Morton Z-order reorder: compacts active splats to [0 .. active_count)
  // and permutes all 10 persistent MRNF states + all non-null accumulators in lockstep.
  int morton_reorder(MrnfModelBuffers& model,
                     GpuBuffer<int>& out_new_to_old,
                     cudaStream_t stream = nullptr);

  // Marks splats outside `cropbox` free and immediately compacts via morton_reorder.
  int crop_to_roi(const OrientedCropBox& cropbox,
                  MrnfModelBuffers& model,
                  GpuBuffer<int>& out_new_to_old,
                  cudaStream_t stream = nullptr);

  // Resets transient MRNF EMAs and grants newborn grace on checkpoint resume.
  void on_checkpoint_restore(int restored_iter, int count, cudaStream_t stream = nullptr);

  float view_scaled_half_life() const noexcept;
  int delayed_retirement_iters() const noexcept;
  int num_views() const noexcept { return num_views_; }

  const float* behind_ema_data() const noexcept { return behind_ema_.data(); }
  const float* front_ema_data() const noexcept { return front_ema_.data(); }
  const float* obs_ema_data() const noexcept { return obs_ema_.data(); }
  const float* trans_frac_ema_data() const noexcept { return trans_frac_ema_.data(); }

  void download_peak_importance(std::vector<float>& out, int count, cudaStream_t stream = nullptr) const;
  void download_birth_iters(std::vector<int32_t>& out, int count, cudaStream_t stream = nullptr) const;
  void download_trans_frac(std::vector<float>& out, int count, cudaStream_t stream = nullptr) const;

  // Frees O(N) transient refine/morton scratch (~101 B/splat) after synchronizing stream.
  void release_transient_scratch(cudaStream_t stream = nullptr);

  size_t gpu_memory_bytes() const noexcept {
    return capsule_segs_.capacity_bytes() + capsule_chunk_aabbs_.capacity_bytes() +
           peak_blend_.capacity_bytes() + sens_ema_.capacity_bytes() +
           sens_views_ema_.capacity_bytes() + area_ema_.capacity_bytes() +
           behind_ema_.capacity_bytes() + front_ema_.capacity_bytes() +
           obs_ema_.capacity_bytes() + trans_frac_ema_.capacity_bytes() +
           birth_iter_.capacity_bytes() + visit_state_.capacity_bytes() +
           view_err_.capacity_bytes() + need_scores_.capacity_bytes() +
           keys_in_.capacity_bytes() + keys_out_.capacity_bytes() +
           idx_in_.capacity_bytes() + idx_out_.capacity_bytes() +
           inside_flags_.capacity_bytes() + flag_a_.capacity_bytes() +
           flag_b_.capacity_bytes() + sel_a_.capacity_bytes() +
           sel_b_.capacity_bytes() + free_slots_.capacity_bytes() +
           parents_.capacity_bytes() + targets_.capacity_bytes() +
           is_parent_flag_.capacity_bytes() + counters_.capacity_bytes() +
           float_accum_.capacity_bytes() + cub_tmp_.capacity_bytes() +
           aabb_i_.capacity_bytes() + active_cnt_buf_.capacity_bytes() +
           morton_keys_in_.capacity_bytes() + morton_keys_out_.capacity_bytes() +
           gather_f32_.capacity_bytes() + gather_u8_.capacity_bytes() +
           gather_i32_.capacity_bytes() + gather_u32_.capacity_bytes();
  }

 private:
  int target_cap_ = 0;
  int capacity_ = 0;
  int num_views_ = 1;
  int num_capsules_ = 0;
  int num_capsule_chunks_ = 0;

  // Camera capsules: [num_capsules_ * 7] = (ax, ay, az, bx, by, bz, adaptive_radius_m)
  GpuBuffer<float> capsule_segs_;
  GpuBuffer<float> capsule_chunk_aabbs_;  // [num_capsule_chunks_ * 6] (already padded by chunk max radius)

  // 10 persistent per-splat state buffers (40 B/splat)
  GpuBuffer<float> peak_blend_;       // [capacity_]
  GpuBuffer<float> sens_ema_;         // [capacity_]
  GpuBuffer<float> sens_views_ema_;   // [capacity_]
  GpuBuffer<float> area_ema_;         // [capacity_] linear EMA of splat_weight_accum (effective pixel area)
  GpuBuffer<float> behind_ema_;       // [capacity_]
  GpuBuffer<float> front_ema_;        // [capacity_]
  GpuBuffer<float> obs_ema_;          // [capacity_]
  GpuBuffer<float> trans_frac_ema_;   // [capacity_]
  GpuBuffer<int32_t> birth_iter_;     // [capacity_]
  GpuBuffer<uint32_t> visit_state_;   // [capacity_] (unrendered_streak << 16) | total_renders

  // Persistent scratch buffers for refine() and morton_reorder()
  GpuBuffer<float> view_err_;
  GpuBuffer<float> need_scores_;
  GpuBuffer<float> keys_in_;
  GpuBuffer<float> keys_out_;
  GpuBuffer<int> idx_in_;
  GpuBuffer<int> idx_out_;
  GpuBuffer<uint8_t> inside_flags_;
  GpuBuffer<uint8_t> flag_a_;
  GpuBuffer<uint8_t> flag_b_;
  GpuBuffer<int> sel_a_;
  GpuBuffer<int> sel_b_;
  GpuBuffer<int> free_slots_;
  GpuBuffer<int> parents_;
  GpuBuffer<int> targets_;
  GpuBuffer<uint8_t> is_parent_flag_;
  GpuBuffer<int> counters_;
  GpuBuffer<float> float_accum_;
  GpuBuffer<uint8_t> cub_tmp_;

  GpuBuffer<int> aabb_i_;
  GpuBuffer<int> active_cnt_buf_;
  GpuBuffer<uint64_t> morton_keys_in_;
  GpuBuffer<uint64_t> morton_keys_out_;
  GpuBuffer<float> gather_f32_;
  GpuBuffer<uint8_t> gather_u8_;
  GpuBuffer<int32_t> gather_i32_;
  GpuBuffer<uint32_t> gather_u32_;

  PinnedBuffer<int> h_int_scratch_;
  PinnedBuffer<float> h_f32_scratch_;
};

}  // namespace geosun::splat
