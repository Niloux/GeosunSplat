/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/gpu_buffer.hpp"
#include "engine/raster/raster_api.hpp"
#include "model/types.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace geosun::splat {

struct GeometryLossConfig {
  bool use_depth_loss = true;
  float depth_loss_weight = 2.0f;
  float depth_cauchy_scale = 0.035f;
  float depth_end_fraction = 0.50f;

  float free_space_weight = 0.08f;
  int free_space_start_iter = 0;
  int free_space_ramp_iters = 0;
  float free_space_fade_start_fraction = 0.20f;
  float free_space_end_fraction = 0.35f;

  // Layer 3c: Self-consistent Solid behind-surface sealing (anchored to smooth rendered median_depth,
  // completely independent of external depth_u16; starts at 30% after drift resolution, ramps 30%->45%).
  float behind_surface_weight = 0.60f;
  float behind_surface_start_fraction = 0.30f;
  float behind_surface_ramp_fraction = 0.15f;

  // Schedules (0 = no delay/decay for isolated unit tests).
  int total_iterations = 0;
  int normal_start_iter = 0;

  bool use_normal_loss = true;
  float normal_loss_weight = 0.015f;
  float normal_consistency_weight = 0.005f;
  float normal_fade_start_fraction = 0.60f;
  float normal_late_floor = 0.25f;
  float transition_normal_scale = 0.15f;
  float normal_error_map_weight = 0.06f;
  float normal_error_map_deadband = 0.0603f;  // 1 - cos(20 deg)
  float depth_error_map_weight = 0.25f;

  float depth_distortion_weight = 0.010f;
  float distortion_late_multiplier = 1.5f;
  float transition_distortion_scale = 0.33f;
  float distortion_alpha_floor = 0.80f;
  float distortion_saturation = 0.12f;

  float edge_beta = 4.0f;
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
  raster::CameraViewPod cam{};  // Required for Pass 2 ray-space depth normals (cam.width == width)

  const float* gt_rgb = nullptr;            // [3, H, W] optional RGB for Sobel edge gating
  const float* alpha = nullptr;             // [H, W]
  const float* expected_depth = nullptr;    // [H, W]
  const float* median_depth = nullptr;      // [H, W] optional
  const float* depth_m2 = nullptr;          // [H, W]
  const float* normal_cam = nullptr;        // [3, H, W]
  const float* roi_weight = nullptr;        // [H, W] optional
  const float* valid_count_dev = nullptr;   // [1] optional foreground pixel count (fallback: W * H)
  const uint8_t* mask_band = nullptr;       // [H, W]
  const uint16_t* depth_u16 = nullptr;      // [sup_H, sup_W] sparse observed LAS/SfM depth
  const uint16_t* normal_oct16 = nullptr;   // [sup_H, sup_W] dense decoupled camera-space normal
};

struct GeometryLossOutput {
  float* v_alpha = nullptr;                      // [H, W] (accumulated +=)
  float* v_expected_depth_coupled = nullptr;     // [H, W] (overwritten)
  float* v_expected_depth_value_only = nullptr;  // [H, W] (overwritten by Pass 1, atomicAdd by Pass 2)
  float* v_median_depth = nullptr;               // [H, W] (overwritten)
  float* v_depth_m2 = nullptr;                   // [H, W] (overwritten)
  float* v_normal_cam_value_only = nullptr;      // [3, H, W] (overwritten by Pass 1, += by Pass 2)
  float* free_space_limit = nullptr;             // [H, W] (overwritten)
  float* free_space_weight = nullptr;            // [H, W] (overwritten)
  float* behind_surface_limit = nullptr;         // [H, W] (overwritten; self-consistent rendered d_med cutoff)
  float* behind_surface_weight = nullptr;        // [H, W] (overwritten; self-consistent sealing weight)
  float* pixel_error_map = nullptr;              // [H, W] optional MRNF error map (accumulated +=)

  float depth_loss = 0.0f;
  float free_space_loss = 0.0f;
  float normal_loss = 0.0f;
  float distortion_loss = 0.0f;
  float effective_free_space_weight = 0.0f;
  float effective_behind_surface_weight = 0.0f;
};

class GeometryLossRunner {
 public:
  GeometryLossRunner() = default;
  ~GeometryLossRunner() = default;

  // Two-pass Route B geometry supervision pipeline:
  //   Pass 1: Sparse observed log-Cauchy depth (0%->50% cosine fade) + early ray-only free_space
  //           map (8%->35%) + decoupled camera-space splat normal (n_r, 60%->100% cosine to 0.25x)
  //           + rendered-depth-smooth saturated depth distortion & mean-median consistency
  //           + self-consistent rendered-d_med Solid surface sealing (30%->45%->100%) + MRNF error map.
  //   Pass 2: Native fisheye/SO(3)-RS ray-space intrinsic normal consistency n_r <-> sg(n_d^exp(s=2))
  //           with tight continuity & single-surface coherence gate.
  void compute(const GeometryLossConfig& cfg,
               const GeometryLossInput& in,
               GeometryLossOutput& out,
               cudaStream_t stream = nullptr);

  size_t gpu_memory_bytes() const noexcept { return scalar_accum_.capacity_bytes(); }

 private:
  GpuBuffer<float> scalar_accum_;  // [4]: depth, free_space, normal (2a+2b+2c), distortion
  PinnedBuffer<float> h_scalars_;  // [4]
};

}  // namespace geosun::splat
