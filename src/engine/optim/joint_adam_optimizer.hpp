/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/gpu_buffer.hpp"
#include "engine/raster/raster_api.hpp"
#include "io/checkpoint_state.hpp"
#include "model/types.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace geosun::splat {

struct OptimizerConfig {
  float beta1 = 0.9f;
  float beta2 = 0.999f;
  float eps = 1e-15f;

  float means_lr = 2.17871e-5f;
  float Means_lr_final_mult = 0.00917974f;  // 2e-7f / 2.17871e-5f
  float quats_lr = 0.0015f;
  float scales_lr = 0.00828016f;
  float opacity_lr = 0.025f;
  float sh0_lr = 0.0025f;
  float sb_lr = 0.0025f;
  float sb_dir_lr_mult = 5.0f;
  float sb_beta_lr_mult = 2.0f;
  int sb_start_iter = 300;
  float sb_min_beta = 0.25f;
  // Optional fused post-step SB color/chroma decay (0.0f disables for isolated tests)
  float sb_color_decay = 0.0f;
  float sb_chroma_decay = 0.0f;
  int grow_until_iter = 27500;
  float late_lr_anneal = 0.3f;

  // Bounded ray_depth step & max_screen_share hinge & cropbox damping
  float max_ray_step_frac = 0.05f;     // max displacement <= frac * max(dist_to_cam, 0.25*scene_scale)
  float max_screen_share = 0.08f;
  float screen_share_hinge_lr = 0.05f; // direct scale shrinkage pressure when share > 0.08
  float cropbox_lr_scale = 0.1f;
};

struct OptimizerStepInput {
  int iter = 0;
  int max_iters = 30000;
  int count = 0;
  int num_sb_lobes = 2;
  float scene_scale = 1.0f;
  float means_lr_scale = 0.0f;  // When > 0, overrides scene_scale for means_lr (v1.2.4 median_size)
  float cam_pos[3] = {0.0f, 0.0f, 0.0f};
  OrientedCropBox cropbox{};

  // Splat SOA parameters (modified in place)
  float* means = nullptr;
  float* quats = nullptr;
  float* log_scales = nullptr;
  float* logit_opacities = nullptr;
  float* sh0 = nullptr;
  float* sb_lobes = nullptr;

  // Gradients
  const float* v_means = nullptr;
  const float* v_quats = nullptr;
  const float* v_log_scales = nullptr;
  const float* v_logit_opacities = nullptr;
  const float* v_sh0 = nullptr;
  const float* v_sb_lobes = nullptr;

  const uint8_t* free_mask = nullptr;               // [N]
  const float* max_screen_share_accum = nullptr;    // [N], optional
  const float* frame_screen_share = nullptr;        // [N], current frame screen share
  const float* frame_blend_weight = nullptr;        // [N], optional visibility gate for fused SB decay
  const uint8_t* splat_touched = nullptr;           // [N], optional visibility mask for fast early-exit
  const int32_t* vis_gids = nullptr;                // [vis_count], optional compact sparse visible list
  int vis_count = 0;
  uint32_t* rendered_count_accum = nullptr;         // [N], optional per-view hit counter (+= 1 when touched)
};

// Single-kernel sparse FP32 JointAdamOptimizer with:
//   - Full FP32 moments (m, v) & eps=1e-15f (no quantization floor/cross-talk)
//   - Thread-level early-exit on untouched splats & zero-atomic view count accum
//   - Fused SH0 + layered Spherical-Beta (1x/5x/2x) step & raw_rgb [-0.75, 1.25] clamp
//   - Bounded ray_depth displacement step, max_screen_share = 0.08 hinge, cropbox damping
class JointAdamOptimizer {
 public:
  static constexpr int kBlockSize = 256;

  JointAdamOptimizer() = default;
  ~JointAdamOptimizer() = default;

  void init(int capacity, int num_sb_lobes, cudaStream_t stream = nullptr);
  void ensure_capacity(int capacity, cudaStream_t stream = nullptr);

  void step(const OptimizerConfig& cfg, const OptimizerStepInput& in, cudaStream_t stream = nullptr);

  // Resets optimizer moments & lazy step counts for newly created/split slots.
  void reset_slots(const int* slot_indices, int num_slots, cudaStream_t stream = nullptr);

  // Reorders optimizer state to match Morton Z-order permutation new_to_old[new_idx] = old_idx
  // and explicitly zeroes freed tail slots [new_count .. capacity_).
  // When `scratch` is supplied (e.g. PhaseArena after reset), reuses transient arena memory
  // without holding permanent ~100 B/splat scratch buffers.
  void permute_state(const int* new_to_old,
                     int new_count,
                     cudaStream_t stream = nullptr,
                     raster::ScratchAllocator scratch = {});

  int capacity() const noexcept { return capacity_; }
  int num_sb_lobes() const noexcept { return num_sb_lobes_; }
  size_t gpu_memory_bytes() const noexcept {
    return splat_steps_.capacity_bytes() + m_means_.gpu_memory_bytes() +
           m_quats_.gpu_memory_bytes() + m_scales_.gpu_memory_bytes() +
           m_opac_.gpu_memory_bytes() + m_sh0_.gpu_memory_bytes() +
           m_sb_.gpu_memory_bytes();
  }

  void download_steps(std::vector<uint32_t>& out, int count, cudaStream_t stream = nullptr) const;
  void export_state(int count, OptimizerStateSnapshot& out, cudaStream_t stream = nullptr) const;
  bool import_state(const OptimizerStateSnapshot& in, cudaStream_t stream = nullptr);

 private:
  struct MomentPair {
    int dim = 0;
    GpuBuffer<float> m;
    GpuBuffer<float> v;

    size_t gpu_memory_bytes() const noexcept {
      return m.capacity_bytes() + v.capacity_bytes();
    }

    void resize_and_zero_tail(int old_cap, int new_cap, int d, cudaStream_t stream);
    void zero(cudaStream_t stream);
    void zero_tail(int start_slot, int cap, cudaStream_t stream);
  };

  int capacity_ = 0;
  int num_sb_lobes_ = 2;
  GpuBuffer<uint32_t> splat_steps_;  // [cap]

  MomentPair m_means_;
  MomentPair m_quats_;
  MomentPair m_scales_;
  MomentPair m_opac_;
  MomentPair m_sh0_;
  MomentPair m_sb_;
};

}  // namespace geosun::splat
