/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/gpu_buffer.hpp"
#include "model/types.hpp"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace geosun::splat {

struct SplatRegularizerConfig {
  // Universal Solid shortest-axis flattening (replaces GrazingSurfelPrior 0.25 m voxel table):
  // shrinks ONLY s_min toward max(solid_flat_floor_m, solid_flat_max_ratio * s_mid) on opaque
  // foreground Solid splats, leaving tangent scales, fine details (<5 mm), Transition, and Sky untouched.
  float solid_flat_weight = 0.0f;       // Trainer sets cfg_.solid_flat_weight (0.6f); 0 keeps isolated unit tests focused
  int solid_flat_start_iter = 0;        // Trainer sets normal_start_iter + 500
  int solid_flat_ramp_iters = 0;        // Trainer sets 1500
  float solid_flat_floor_m = 0.0015f;   // 1.5 mm C1 safety floor on s_min
  float solid_flat_max_ratio = 0.20f;   // Target s_min <= 0.20 * s_mid
  float solid_flat_tau_m = 0.005f;      // 5 mm Cauchy scale on excess thickness
  float solid_flat_op_lo = 0.25f;
  float solid_flat_op_hi = 0.55f;

  // Bipolar Solid opacity regularization: w * inv_n * o * (1 - o)
  // Pushes active foreground Solid splats (o > 0.5, frame_fg_weight >= 0.05) toward 1 and wispy floaters (o < 0.5) toward 0.
  float solid_opacity_entropy_weight = 0.0f;       // Trainer sets cfg_.solid_opacity_entropy_weight (0.0018f)
  float solid_opacity_upward_fg_floor = 0.05f;     // Min per-frame foreground blend weight to push o > 0.5 upward
  int solid_opacity_entropy_start_iter = 0;        // Trainer sets 20% of total_iterations
  int solid_opacity_entropy_ramp_iters = 0;        // Trainer sets 25% of total_iterations (20% -> 45%)

  // Splat geometry & color regularizers
  int total_iterations = 0;  // 0 = constant weight for unit tests; Trainer sets cfg_.iterations
  float opacity_reg = 0.005f;
  float scale_reg = 0.01f;
  float erank_reg = 0.001f;
  float dc_reg = 0.001f;
  float dc_max_rgb = 1.0f;
  float sky_nullspace_reg = 0.0f;  // Trainer sets 0.025f * ramp when skybox active
  int sky_sh_degree = 3;
  float max_screen_share = 0.08f;
  float max_screen_share_weight = 0.0f;  // Deduplicated: flat-preserving hinge lives in JointAdamOptimizer

  // Spherical Beta (SB) color & full-beta chroma decay
  int sb_lobes = 2;
  int sb_start_iter = 300;
  float sb_color_reg = 0.15f;
  float sb_chroma_reg = 0.6f;

  // OrientedCropBox outside penalty
  bool crop_to_cropbox = true;
  float cropbox_loss_weight = 0.05f;
  bool download_scalars = true;
  float* async_scalar_dst = nullptr;  // Optional pinned [2] host dst (geom_reg, sb_reg); skips sync when set
};

struct SplatRegularizerInput {
  int iter = 0;
  int count = 0;
  int image_pixels = 0;  // W * H (0 = fallback to count for isolated unit tests)
  float cam_pos[3] = {0.0f, 0.0f, 0.0f};
  float sky_up[3] = {0.0f, -1.0f, 0.0f};
  OrientedCropBox cropbox{};

  const float* means = nullptr;                  // [N * 3]
  const float* quats = nullptr;                  // [N * 4] (w, x, y, z)
  const float* log_scales = nullptr;             // [N * 3]
  const float* logit_opacities = nullptr;        // [N]
  const float* sh0 = nullptr;                    // [N * 3]
  const float* sb_lobes = nullptr;               // [N * num_sb_lobes * 6]
  const uint8_t* free_mask = nullptr;            // [N] (1=free, 0=active)
  const float* max_screen_share_accum = nullptr; // [N]
  const float* frame_screen_share = nullptr;     // [N], current frame screen share
  const float* splat_weight_accum = nullptr;     // [N]
  const float* frame_blend_weight = nullptr;     // [N] (single-frame coverage, cleared each step)
  const uint8_t* splat_touched = nullptr;        // [N] (1=touched by current frame)
  const float* trans_frac_ema = nullptr;         // [N] optional MRNF Transition fraction EMA in [0,1]
  const float* frame_transition_weight = nullptr;// [N] optional current-frame Transition blend weight
  const float* frame_fg_weight = nullptr;        // [N] optional current-frame foreground blend weight (Solid||Trans)
  const int32_t* vis_gids = nullptr;             // Optional sparse visible list [vis_count]
  int vis_count = 0;
  const float* sky_sh_coeffs_dev = nullptr;      // Optional [((deg+1)^2)*3] device skybox SH
};

struct SplatRegularizerGradOut {
  float* v_means = nullptr;
  float* v_quats = nullptr;
  float* v_log_scales = nullptr;
  float* v_logit_opacities = nullptr;
  float* v_sh0 = nullptr;
  float* v_sb_lobes = nullptr;

  float geom_reg_loss = 0.0f;
  float sb_reg_loss = 0.0f;
};

class SplatRegularizer {
 public:
  SplatRegularizer() = default;
  ~SplatRegularizer() = default;

  // Accumulates LAS-independent per-splat regularizers:
  //   - Solid-exempted opacity_reg & bipolar Solid opacity entropy (strictly gated by fg_present),
  //   - Universal opaque-Solid s_min flattening (solid_flat),
  //   - Sky nullspace, scale_reg, erank_reg, dc_reg, cropbox containment, and SB regularizers.
  void accumulate(const SplatRegularizerConfig& cfg,
                  const SplatRegularizerInput& in,
                  SplatRegularizerGradOut& grad_out,
                  cudaStream_t stream = nullptr);

  size_t gpu_memory_bytes() const noexcept { return scalar_accum_.capacity_bytes(); }

 private:
  GpuBuffer<float> scalar_accum_;  // [2]: geom_reg, sb_reg
  PinnedBuffer<float> h_scalars_;  // [2]
};

// Post-step multiplicative Spherical Beta color & chroma decay.
void launch_sb_post_step_decay(int count,
                               int num_sb_lobes,
                               int iter,
                               int sb_start_iter,
                               float color_decay,
                               float chroma_decay,
                               const int32_t* vis_gids,
                               int vis_count,
                               const uint8_t* free_mask,
                               const float* splat_weight_accum,
                               float* sb_lobes,
                               cudaStream_t stream = nullptr);

struct PostStepDensityConfig {
  int iter = 0;
  int stop_refine = 28500;
  uint32_t seed = 42u;
  float noise_gain = 0.25f;
  OrientedCropBox cropbox{};
};

struct PostStepDensityBuffers {
  int count = 0;
  int vis_count = 0;
  const int32_t* vis_gids = nullptr;
  const uint8_t* free_mask = nullptr;
  uint8_t* splat_touched = nullptr;
  const float* quats = nullptr;
  const float* log_scales = nullptr;
  const float* logit_opacities = nullptr;
  float* means = nullptr;

  // Per-frame scratch (read, folded, then zeroed sparsely over vis_gids)
  float* frame_screen_share = nullptr;
  float* frame_blend_weight = nullptr;
  float* frame_fg_weight = nullptr;
  float* frame_splat_error = nullptr;
  float* frame_marginal_sens = nullptr;
  float* frame_transition_weight = nullptr;

  // Per-window accumulators (updated sparsely over vis_gids)
  float* splat_weight_accum = nullptr;  // Optional: folds frame_blend_weight once per step
  float* splat_error_accum = nullptr;
  uint32_t* error_view_count_accum = nullptr;
  float* marginal_sens_accum = nullptr;
  uint32_t* sens_view_count_accum = nullptr;
  float* transition_weight_accum = nullptr;
  float* transition_total_weight_accum = nullptr;
};

void launch_post_step_density_update(const PostStepDensityConfig& cfg,
                                     const PostStepDensityBuffers& buf,
                                     cudaStream_t stream = nullptr);

void launch_clear_vis_frame_state(int count,
                                  const int32_t* vis_gids,
                                  int vis_count,
                                  float* frame_screen_share,
                                  uint8_t* splat_touched,
                                  float* frame_blend_weight = nullptr,
                                  cudaStream_t stream = nullptr);

}  // namespace geosun::splat
