/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/gpu_buffer.hpp"
#include "model/types.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace geosun::splat {

struct MrnfConfig {
  int total_iterations = 30000;
  int max_cap = 3000000;
  int refine_every = 163;
  int stop_refine = 28500;
  int grow_until_iter = 27500;
  int morton_reorder_interval = 1000;

  float split_error_thresh = 0.02f;
  int max_grow_per_step = 50000;
  float min_split_scale = 1e-4f;
  float min_split_weight = 0.02f;
  float min_split_opacity = 0.10f;
  float min_opacity = 1.0f / 255.0f;
  float distrust_ratio_thresh = 0.85f;
  float max_world_scale_frac = 0.25f;
  float min_peak_importance = 1e-4f;
  float max_exchange_importance = 0.015f;
  uint32_t min_rendered_views = 1;

  float camera_capsule_radius_m = 0.15f;
  float cropbox_growth_inside = 0.95f;
  int behind_start_iter = 0;

  // Post-refine decay & exploration noise (restored from master)
  float opacity_decay = 0.004f;
  float scale_decay = 0.002f;
  float means_noise_weight = 50.0f;
  float current_means_lr = 0.0f;  // Trainer passes scheduled means_lr * scene_scale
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

  // Accumulators (read & reset after refine)
  float* splat_error_accum = nullptr;
  float* splat_weight_accum = nullptr;
  float* behind_distrust_accum = nullptr;
  float* front_confirm_accum = nullptr;
  uint32_t* rendered_count_accum = nullptr;
  float* max_screen_share_accum = nullptr;
  float* blend_peak_accum = nullptr;
};

struct MrnfRefineStats {
  int pruned_dead_ghosts = 0;
  int pruned_capsule = 0;
  int retired_low_peak = 0;
  int split_created = 0;
  int exchanged_slots = 0;
  int active_count = 0;
  int new_count = 0;
};

class MrnfController {
 public:
  MrnfController() = default;
  ~MrnfController() = default;

  void init(int max_cap,
            int initial_count,
            int num_views,
            const std::vector<float>& camera_centers_xyz,
            cudaStream_t stream = nullptr);

  // Executes one MRNF densification & pruning cycle:
  //   1. View-count-scaled peak half-life max(800, 0.75 * views) update;
  //   2. Dead-ghost pruning + camera free-space capsule envelope;
  //   3. View-normalized error/edge split with cropbox_growth_inside=0.95 &
  //      max_cap newborn/retiree exchange reusing free slots + delayed retirement;
  //   4. Resets per-window accumulators.
  // Outputs device slot indices whose optimizer state must be reset (`out_reset_slots`)
  // and `out_parent_of_newborn` (or -1) for surfel inheritance.
  MrnfRefineStats refine(int iter,
                         const MrnfConfig& cfg,
                         const OrientedCropBox& cropbox,
                         MrnfModelBuffers& model,
                         GpuBuffer<int>& out_reset_slots,
                         GpuBuffer<int>& out_surfel_gather_map,
                         cudaStream_t stream = nullptr);

  // Periodic 63-bit Morton Z-order reorder: compacts active splats to the front
  // and sorts them spatially. Populates `out_new_to_old` [new_count] so
  // JointAdamOptimizer and GrazingSurfelPrior can permute in lockstep.
  int morton_reorder(MrnfModelBuffers& model,
                     GpuBuffer<int>& out_new_to_old,
                     cudaStream_t stream = nullptr);

  float view_scaled_half_life() const noexcept;
  int delayed_retirement_iters() const noexcept;
  int num_views() const noexcept { return num_views_; }

  void download_peak_importance(std::vector<float>& out, int count, cudaStream_t stream = nullptr) const;
  void download_birth_iters(std::vector<int32_t>& out, int count, cudaStream_t stream = nullptr) const;

 private:
  int target_cap_ = 0;
  int capacity_ = 0;
  int num_views_ = 1;
  int exchange_windows_ = 0;
  int num_capsules_ = 0;
  int num_capsule_chunks_ = 0;

  GpuBuffer<float> capsule_segs_;        // [num_capsules_ * 6] (ax,ay,az,bx,by,bz)
  GpuBuffer<float> capsule_chunk_aabbs_; // [num_capsule_chunks_ * 6] (minx,miny,minz,maxx,maxy,maxz)
  GpuBuffer<float> peak_importance_;     // [capacity_]
  GpuBuffer<int32_t> birth_iter_;        // [capacity_]

  // Persistent scratch buffers for refine() and morton_reorder() (eliminates cudaMalloc/cudaFree spikes).
  GpuBuffer<float> split_scores_;
  GpuBuffer<float> gumbel_scores_;
  GpuBuffer<float> sorted_split_scores_;
  GpuBuffer<int> split_indices_;
  GpuBuffer<int> sorted_split_indices_;
  GpuBuffer<uint8_t> inside_flags_;
  GpuBuffer<float> retiree_keys_;
  GpuBuffer<float> sorted_retiree_keys_;
  GpuBuffer<int> retiree_indices_;
  GpuBuffer<int> sorted_retiree_indices_;
  GpuBuffer<int> free_slots_;
  GpuBuffer<int> counters_;
  GpuBuffer<int> parents_;
  GpuBuffer<int> targets_;
  GpuBuffer<int> split_cnt_buf_;
  GpuBuffer<uint8_t> split_flag_in_;
  GpuBuffer<uint8_t> split_flag_out_;
  GpuBuffer<int> cand_in_;
  GpuBuffer<int> cand_out_;
  GpuBuffer<uint8_t> is_parent_flag_;
  GpuBuffer<uint8_t> retiree_flag_;
  GpuBuffer<int> eligible_retirees_;
  GpuBuffer<int> max_target_buf_;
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
};

}  // namespace geosun::splat
