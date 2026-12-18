/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/gpu_buffer.hpp"
#include "engine/raster/raster_api.hpp"
#include "model/types.hpp"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace geosun::splat {

struct SplatRegularizerConfig {
  // GrazingSurfelPrior (0.25 m planar LAS voxel surfels, master physics parity)
  bool use_surfel_prior = true;
  int surfel_start_iter = 0;
  int surfel_ramp_iters = 0;
  float grazing_scale = 1.0f;           // Global scale multiplier on surfel prior terms
  float surfel_w_thick = 4.0f;          // Projected normal-axis thickness & flattening torque
  float surfel_w_cov = 4.0f;            // Grazing in-plane minor tangential radius floor
  float surfel_w_op = 5.0f;             // Grazing one-sided opacity floor
  float surfel_w_plane = 6.0f;          // Grazing deadband plane tether
  float surfel_tau_n = 0.010f;          // 10 mm Cauchy scale on projected sigma_n
  float thickness_floor_m = 0.004f;     // 4 mm C1 safety floor on projected sigma_n
  float grazing_op_floor = 0.78f;       // Pull grazing surfels up toward 0.78 opacity
  float surfel_op_min_active = 0.08f;   // Ignore near-transparent splats
  float surfel_plane_deadband = 0.020f; // 20 mm deadband on planar tether
  float grazing_cos_hi = 0.35f;         // Smoothstep upper cos(inc) threshold
  float grazing_cos_lo = 0.15f;         // Smoothstep lower cos(inc) threshold
  float front_thick_scale = 0.35f;      // Full-angle thickness/alignment weight fraction
  float surfel_r_cov_min = 0.008f;      // 8 mm lower clamp on in-plane minor radius floor
  float surfel_r_cov_max = 0.030f;      // 30 mm upper clamp on in-plane minor radius floor
  float surfel_giant_s_max = 0.30f;     // Exclude giant floaters (> 30 cm) from cov/op floor

  // Uncovered solid spherical-blob flattening (active only when GrazingSurfelPrior does not cover the splat
  // and after normal_loss has oriented k_min; shrinks ONLY s_min toward max(solid_blob_floor_m,
  // solid_blob_max_ratio * s_mid) on opaque Solid splats, leaving tangent scales, fine objects, and Transition untouched).
  float solid_blob_flat_weight = 0.0f;  // Trainer sets 0.6f; default 0.0f keeps isolated unit tests focused
  int solid_blob_start_iter = 0;        // Trainer sets normal_start_iter + 500
  int solid_blob_ramp_iters = 0;        // Trainer sets 1500
  float solid_blob_floor_m = 0.008f;    // 8 mm floor: exempts fine non-planar details, targets bloated spheres
  float solid_blob_max_ratio = 0.45f;
  float solid_blob_op_lo = 0.25f;
  float solid_blob_op_hi = 0.55f;

  // Splat geometry & color regularizers
  int total_iterations = 0;  // 0 = constant weight for unit tests; Trainer sets cfg_.total_iterations
  float opacity_reg = 0.005f;
  float scale_reg = 0.01f;
  float erank_reg = 0.001f;
  float dc_reg = 0.001f;
  float dc_max_rgb = 1.0f;
  float visible_opacity_entropy_reg = 0.0f;  // Trainer sets 0.0f on 3DGUT
  float sky_nullspace_reg = 0.0f;            // Trainer sets 0.025f * ramp when skybox active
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
  const float* trans_frac_ema = nullptr;         // [N] optional MRNF Transition fraction EMA in [0,1]
  const float* frame_transition_weight = nullptr;// [N] optional current-frame Transition blend weight
  const float* frame_fg_weight = nullptr;        // [N] optional current-frame foreground blend weight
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

  float surfel_loss = 0.0f;
  float geom_reg_loss = 0.0f;
  float sb_reg_loss = 0.0f;
};

struct SurfelObservabilityInput {
  raster::CameraViewPod cam{};
  const float* prior_surface_depth = nullptr;    // [H, W] signed (+ Solid, - Transition, 0 invalid), optional
  const float* rendered_median_depth = nullptr;  // [H, W] optional
  const float* rendered_alpha = nullptr;         // [H, W] optional
  const uint8_t* mask_band = nullptr;            // [H, W] MaskBand (0=Ignore, 1=Sky, 2=Trans, 3=Solid), optional
  bool use_median_reject = false;
};

struct GrazingSurfelStats {
  size_t total_surfels = 0;
  size_t observed_surfels = 0;
  size_t grazing_surfels = 0;
  size_t strong_grazing_surfels = 0;
  size_t rejected_surfels = 0;
};

class GrazingSurfelPrior {
 public:
  GrazingSurfelPrior() = default;
  ~GrazingSurfelPrior() = default;

  // Builds an immutable 3D spatial hash table of planar LAS surfels (voxel_size = 0.25 m)
  // from reference points on device. Excludes inactive (free_mask != 0) and non-planar voxels.
  bool build_from_points(const float* ref_means_dev,
                         int ref_count,
                         float voxel_size = 0.25f,
                         cudaStream_t stream = nullptr,
                         const uint8_t* ref_free_mask_dev = nullptr,
                         const OrientedCropBox* cropbox = nullptr);

  // Projects each LAS surfel centroid into the training camera (Pinhole/Fisheye + SO(3) RS)
  // using its TRUE LAS normal to update per-surfel fov_hits, free_rejects, and max_cos_inc.
  void update_observability(const SurfelObservabilityInput& obs,
                            cudaStream_t stream = nullptr);

  // Counts live active splats within +-10 cm of each LAS surfel plane for in-plane coverage r_cov.
  void refresh_live_counts(const float* means_dev,
                           const float* logit_opacities_dev,
                           const uint8_t* free_mask_dev,
                           int count,
                           cudaStream_t stream = nullptr);

  void reset_observability(cudaStream_t stream = nullptr);
  void reset();

  // Accumulates GrazingSurfelPrior (2x2x2 dual-grid lookup: projected sigma_n thickness/rotation
  // alignment with 4 mm floor & front_thick_scale=0.35, grazing in-plane minor tangential radius
  // floor b_perp >= r_cov, grazing opacity floor, grazing 20 mm deadband plane tether) AND
  // scale/opacity/entropy/sky_nullspace/erank_reg/dc_reg/max_screen_share/SB regularizers.
  void accumulate(const SplatRegularizerConfig& cfg,
                  const SplatRegularizerInput& in,
                  SplatRegularizerGradOut& grad_out,
                  cudaStream_t stream = nullptr);

  GrazingSurfelStats query_stats(cudaStream_t stream = nullptr) const;
  bool download_surfels(std::vector<float>& out_centroids,
                        std::vector<float>& out_normals,
                        cudaStream_t stream = nullptr) const;

  bool is_ready() const noexcept { return num_surfels_ > 0; }
  size_t num_surfels() const noexcept { return num_surfels_; }
  float voxel_size() const noexcept { return voxel_size_; }
  bool has_observability() const noexcept { return obs_updates_ > 0; }
  size_t gpu_memory_bytes() const noexcept {
    return table_keys_.capacity_bytes() + table_vals_.capacity_bytes() +
           centroids_.capacity_bytes() + normals_.capacity_bytes() +
           live_counts_.capacity_bytes() + fov_hits_.capacity_bytes() +
           free_rejects_.capacity_bytes() + max_cos_inc_.capacity_bytes() +
           scalar_accum_.capacity_bytes();
  }

 private:
  size_t num_surfels_ = 0;
  uint32_t table_mask_ = 0;
  float voxel_size_ = 0.25f;
  uint64_t obs_updates_ = 0;

  GpuBuffer<uint64_t> table_keys_;   // [T]
  GpuBuffer<int32_t> table_vals_;    // [T] (-1 if empty)
  GpuBuffer<float> centroids_;       // [M * 3]
  GpuBuffer<float> normals_;         // [M * 3]
  GpuBuffer<int32_t> live_counts_;   // [M]
  GpuBuffer<int32_t> fov_hits_;      // [M]
  GpuBuffer<int32_t> free_rejects_;  // [M]
  GpuBuffer<float> max_cos_inc_;     // [M]

  GpuBuffer<float> scalar_accum_;    // [3]: surfel, geom_reg, sb_reg
  PinnedBuffer<float> h_scalars_;    // [3]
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
  float* splat_weight_accum = nullptr;          // Optional: folds frame_blend_weight once per step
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
