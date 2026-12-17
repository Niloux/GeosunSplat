/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/gpu_buffer.hpp"
#include "engine/raster/raster_api.hpp"
#include "model/types.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace geosun::splat {

struct SplatRegularizerConfig {
  // GrazingSurfelPrior (0.25 m planar LAS surfels)
  bool use_surfel_prior = true;
  bool surfel_require_planar = false;
  int surfel_start_iter = 0;
  int surfel_ramp_iters = 0;
  float surfel_radius_m = 0.25f;
  float grazing_cos_thresh = 0.35f;
  float front_thick_scale = 0.35f;
  float thickness_floor_m = 0.004f;  // 4 mm safety floor
  float grazing_weight = 0.02f;
  float grazing_op_floor = 0.78f;    // Pull grazing surfels up toward 0.78 opacity
  float grazing_op_weight = 0.25f;
  float free_space_trust_thresh = 0.25f;

  // Splat geometry & color regularizers
  int total_iterations = 0;  // 0 = constant weight for unit tests; Trainer sets cfg_.total_iterations
  float opacity_reg = 0.005f;
  float scale_reg = 0.01f;
  float erank_reg = 0.001f;
  float dc_reg = 0.001f;
  float dc_max_rgb = 1.0f;
  float visible_opacity_entropy_reg = 0.0f;  // Trainer sets 0.9f when enabled
  float sky_nullspace_reg = 0.0f;            // Trainer sets 0.025f when skybox active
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
  float* async_scalar_dst = nullptr;  // Optional pinned [3] host dst; skips sync when set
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
  const float* behind_distrust_accum = nullptr;  // [N]
  const float* behind_distrust = nullptr;        // [N] precomputed cross-window distrust in [0,1] (optional)
  const float* splat_weight_accum = nullptr;     // [N]
  const float* frame_blend_weight = nullptr;     // [N] (single-frame coverage, cleared each step)
  const uint8_t* splat_touched = nullptr;        // [N] (1=touched by current frame)
  const int32_t* vis_gids = nullptr;             // Optional sparse visible list [vis_count]
  int vis_count = 0;
  bool update_view_memory = false;               // Updates per-splat multi-view max_cos_inc
  const float* sky_sh_coeffs_dev = nullptr;      // Optional [((deg+1)^2)*3] device skybox SH
};

struct SplatRegularizerGradOut {
  float* v_means = nullptr;
  float* v_quats = nullptr;
  float* v_log_scales = nullptr;
  float* v_logit_opacities = nullptr;
  float* v_sh0 = nullptr;
  float* v_sb_lobes = nullptr;

  float surfel_loss = 0.0f;
  float geom_reg_loss = 0.0f;
  float sb_reg_loss = 0.0f;
};

class GrazingSurfelPrior {
 public:
  GrazingSurfelPrior() = default;
  ~GrazingSurfelPrior() = default;

  // Builds 0.25 m planar LAS surfel anchors & normals from initial points on GPU.
  // Optional free_mask (1=dead/free) excludes inactive slots from both queries and neighbor PCA.
  void init_from_points(const float* means,
                        int count,
                        int capacity,
                        float radius_m = 0.25f,
                        cudaStream_t stream = nullptr,
                        const uint8_t* free_mask = nullptr);

  // Builds planar surfel anchors & normals for `query_means[0..query_count)` against an
  // immutable reference point cloud `ref_means[0..ref_count)` (e.g., original LAS on resume).
  void init_from_reference_points(const float* query_means,
                                  int query_count,
                                  int capacity,
                                  const uint8_t* query_free_mask,
                                  const float* ref_means,
                                  int ref_count,
                                  float radius_m = 0.25f,
                                  cudaStream_t stream = nullptr);

  void ensure_capacity(int capacity, cudaStream_t stream = nullptr);

  // Permutes or copies surfel anchors & view memory when MrnfController reorders/splits splats.
  // Reuses optional PhaseArena scratch when supplied (reclaims ~29 B/splat permanent VRAM).
  void gather_from_indices(const int* new_to_old,
                           int new_count,
                           cudaStream_t stream = nullptr,
                           raster::ScratchAllocator scratch = {});

  void reset_view_memory(cudaStream_t stream = nullptr);

  // Accumulates GrazingSurfelPrior (4 grazing terms + front_thick_scale=0.35 full-angle
  // thickness/normal alignment with 4 mm floor & free-space trust guard) AND
  // scale/opacity/entropy/sky_nullspace/erank_reg/dc_reg/max_screen_share/SB decay into grad_out.
  void accumulate(const SplatRegularizerConfig& cfg,
                  const SplatRegularizerInput& in,
                  SplatRegularizerGradOut& grad_out,
                  cudaStream_t stream = nullptr);

  int capacity() const noexcept { return capacity_; }
  const uint8_t* has_surfel_data() const noexcept { return has_surfel_.data(); }
  const float* surfel_normals_data() const noexcept { return surfel_normals_.data(); }
  const float* surfel_anchors_data() const noexcept { return surfel_anchors_.data(); }

 private:
  int capacity_ = 0;
  GpuBuffer<uint8_t> has_surfel_;     // [cap]
  GpuBuffer<float> surfel_anchors_;   // [cap * 3]
  GpuBuffer<float> surfel_normals_;   // [cap * 3]
  GpuBuffer<float> max_cos_inc_;      // [cap]
  GpuBuffer<float> scalar_accum_;     // [3]: surfel, geom_reg, sb_reg
  PinnedBuffer<float> h_scalars_;     // [3]
};

// Post-step multiplicative Spherical Beta color & chroma decay (master:gut_regularization.cu).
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

void launch_prepare_behind_firewall(int count,
                                    const int32_t* vis_gids,
                                    int vis_count,
                                    const float* means,
                                    const float* behind_distrust_accum,
                                    const float* front_confirm_accum,
                                    const float* splat_weight_accum,
                                    const OrientedCropBox& cropbox,
                                    float* out_behind_distrust,
                                    uint8_t* out_in_roi_mask,
                                    const float* behind_ema = nullptr,
                                    const float* front_ema = nullptr,
                                    const float* obs_ema = nullptr,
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
  float* splat_weight_accum = nullptr;          // Optional: folds frame_blend_weight once per step (eliminates dual bwd atomicAdd)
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
