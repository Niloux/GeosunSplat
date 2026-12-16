/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/gpu_buffer.hpp"
#include "model/types.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace geosun::splat {

struct GeometryLossConfig {
  bool use_depth_loss = true;
  float depth_loss_weight = 2.0f;
  float free_space_weight = 0.08f;
  float behind_surface_weight = 0.80f;
  float front_seal_min_scale = 0.50f;
  int behind_start_iter = 0;

  bool use_normal_loss = true;
  float normal_loss_weight = 0.005f;

  float depth_distortion_weight = 0.01f;
  bool value_only_geometry_grad = true;
  bool use_mask = true;
  bool download_scalars = true;
  float* async_scalar_dst = nullptr;  // Optional pinned [4] host dst; skips sync when set
};

struct GeometryLossInput {
  int iter = 0;
  int width = 0;
  int height = 0;
  int sup_width = 0;
  int sup_height = 0;
  float depth_min_m = 0.0f;
  float depth_max_m = 0.0f;

  const float* alpha = nullptr;             // [H, W]
  const float* expected_depth = nullptr;    // [H, W]
  const float* depth_m2 = nullptr;          // [H, W]
  const float* normal_cam = nullptr;        // [3, H, W]
  const uint8_t* mask_band = nullptr;       // [H, W]
  const uint16_t* depth_u16 = nullptr;      // [sup_H, sup_W]
  const uint16_t* normal_oct16 = nullptr;   // [sup_H, sup_W]
};

struct GeometryLossOutput {
  float* v_alpha = nullptr;                    // [H, W] (accumulated +=)
  float* v_expected_depth_coupled = nullptr;   // [H, W] (overwritten)
  float* v_expected_depth_value_only = nullptr;// [H, W] (overwritten)
  float* v_depth_m2 = nullptr;                 // [H, W] (overwritten)
  float* v_normal_cam_value_only = nullptr;    // [3, H, W] (overwritten)
  float* behind_surface_limit = nullptr;       // [H, W] (overwritten)

  float depth_loss = 0.0f;
  float free_space_loss = 0.0f;
  float normal_loss = 0.0f;
  float distortion_loss = 0.0f;
};

class GeometryLossRunner {
 public:
  GeometryLossRunner() = default;
  ~GeometryLossRunner() = default;

  // On-the-fly GPU decoding of uint16 metric depth and uint16 octahedral normal
  // into:
  //   (a) Boundary-deadzone Huber metric ray depth + free_space + tightened
  //       behind_surface firewall (front_seal_min_scale = 0.50);
  //   (c) OpenCV camera-space normal loss;
  //   (d) Lightweight dimensionless depth distortion.
  void compute(const GeometryLossConfig& cfg,
               const GeometryLossInput& in,
               GeometryLossOutput& out,
               cudaStream_t stream = nullptr);

 private:
  GpuBuffer<float> scalar_accum_;  // [4]: depth, free_space, normal, distortion
  PinnedBuffer<float> h_scalars_;  // [4]
};

}  // namespace geosun::splat
