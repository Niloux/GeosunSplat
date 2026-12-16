/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/gpu_buffer.hpp"
#include "model/types.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace geosun::splat {

struct SplatRegularizerConfig {
  // GrazingSurfelPrior (0.25 m planar LAS surfels)
  bool use_surfel_prior = true;
  float surfel_radius_m = 0.25f;
  float grazing_cos_thresh = 0.35f;
  float front_thick_scale = 0.35f;
  float thickness_floor_m = 0.004f;  // 4 mm safety floor
  float grazing_weight = 0.02f;
  float free_space_trust_thresh = 0.25f;

  // Splat geometry & color regularizers
  float opacity_reg = 0.005f;
  float scale_reg = 0.01f;
  float erank_reg = 0.001f;
  float dc_reg = 0.001f;
  float max_screen_share = 0.08f;
  float max_screen_share_weight = 0.05f;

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
  float cam_pos[3] = {0.0f, 0.0f, 0.0f};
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
  const float* splat_weight_accum = nullptr;     // [N]
  const uint8_t* splat_touched = nullptr;        // [N] (1=touched by current frame)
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
  void init_from_points(const float* means,
                        int count,
                        int capacity,
                        float radius_m = 0.25f,
                        cudaStream_t stream = nullptr);

  void ensure_capacity(int capacity, cudaStream_t stream = nullptr);

  // Permutes or copies surfel anchors when MrnfController reorders/splits splats.
  void gather_from_indices(const int* new_to_old, int new_count, cudaStream_t stream = nullptr);

  // Accumulates GrazingSurfelPrior (4 grazing terms + front_thick_scale=0.35 full-angle
  // thickness/normal alignment with 4 mm floor & free-space trust guard) AND
  // scale/opacity/erank_reg/dc_reg/max_screen_share/SB L1+chroma decay into grad_out.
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
  GpuBuffer<float> scalar_accum_;     // [3]: surfel, geom_reg, sb_reg
  GpuBuffer<uint8_t> tmp_has_;
  GpuBuffer<float> tmp_anchors_;
  GpuBuffer<float> tmp_normals_;
  PinnedBuffer<float> h_scalars_;     // [3]
};

}  // namespace geosun::splat
