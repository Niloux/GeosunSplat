/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/gpu_buffer.hpp"
#include "engine/raster/raster_api.hpp"
#include "model/types.hpp"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace geosun::splat {

// Per-camera inverse-depth affine alignment of anchored monocular depth against visual SfM points:
//   d_target = clamp(a / (z_prior + floor) + b, 0, 1 / floor)
// When valid == false (e.g. blank wall with < 64 SfM anchors), safely falls back to Identity (a=1, b=0).
struct DepthAnchor {
  float a = 1.0f;
  float b = 0.0f;
  float floor = 0.0f;  // Positive floor_f used during fit; <= 0 uses frame 0.05 * mean_z_prior (min 0.05)
  float corr = 0.0f;
  int samples = 0;
  bool valid = false;
};

// Pure host robust affine fit in inverse-depth space over (z_prior, z_anchor) meter pairs.
// Uses LMedS consensus + 2-round trimmed LS refit; requires >= min_samples, corr >= 0.80, a in [0.75, 1.35].
DepthAnchor fit_depth_anchor_from_samples(const std::vector<std::pair<float, float>>& pairs,
                                          size_t min_samples = 64);

// Projects visual SfM points into a native OPENCV_FISHEYE or PINHOLE camera with a coarse 4x4 front z-buffer,
// skips Ignore/Sky pixels and >5% prior depth jumps, and fits a robust per-camera DepthAnchor.
DepthAnchor fit_camera_depth_anchor_fisheye(const CameraFrameMeta& cam,
                                            std::span<const float> sfm_xyz,
                                            int sup_w,
                                            int sup_h,
                                            const uint16_t* depth_u16,
                                            const uint8_t* mask_band_sup,
                                            float d_min,
                                            float d_max,
                                            size_t min_samples = 64,
                                            const uint8_t* mask_packed_2bit = nullptr,
                                            int mask_w = 0,
                                            int mask_h = 0);

struct GeometryLossConfig {
  bool use_depth_loss = true;
  float depth_loss_weight = 1.0f;
  float depth_grad_weight = 0.5f;      // 4-neighbor inverse-depth spatial gradient alignment weight
  float depth_grad_jump_rel = 0.05f;   // Skip gradient pairs across >5% depth discontinuities
  float depth_late_floor = 0.10f;      // Exponential decay 1.0 -> 0.10x across [0, total_iterations]

  // Schedules (0 = no delay/decay for isolated unit tests).
  int total_iterations = 0;
  int geom_ramp_start_iter = 0;
  int geom_ramp_iters = 0;
  int normal_start_iter = 0;

  bool use_normal_loss = true;
  float normal_loss_weight = 0.015f;
  float normal_consistency_weight = 0.005f;
  float normal_fade_start_fraction = 0.60f;
  float normal_late_floor = 0.25f;
  float transition_normal_scale = 0.15f;
  float normal_error_map_weight = 0.06f;
  float normal_error_map_deadband = 0.0603f;  // 1 - cos(20 deg)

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
  DepthAnchor depth_anchor{};  // Per-camera SfM inverse-depth anchor (default: Identity)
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
  const uint16_t* depth_u16 = nullptr;      // [sup_H, sup_W] dense anchored monocular ray depth
  const uint16_t* normal_oct16 = nullptr;   // [sup_H, sup_W] dense decoupled camera-space normal
};

struct GeometryLossOutput {
  float* v_alpha = nullptr;                      // [H, W] (accumulated +=)
  float* v_expected_depth_coupled = nullptr;     // [H, W] (overwritten)
  float* v_expected_depth_value_only = nullptr;  // [H, W] (overwritten by Pass 1)
  float* v_median_depth = nullptr;               // [H, W] (overwritten)
  float* v_depth_m2 = nullptr;                   // [H, W] (overwritten)
  float* v_normal_cam_value_only = nullptr;      // [3, H, W] (overwritten by Pass 1, += by Pass 2)
  float* pixel_error_map = nullptr;              // [H, W] optional MRNF error map (accumulated +=)

  float depth_loss = 0.0f;
  float normal_loss = 0.0f;
  float distortion_loss = 0.0f;
};

class GeometryLossRunner {
 public:
  GeometryLossRunner() = default;
  ~GeometryLossRunner() = default;

  // Two-pass geometry supervision pipeline:
  //   Pass 1: Anchored-SSI inverse-depth Geman-McClure + 4-neighbor gradient alignment (value_only)
  //           + decoupled camera-space splat normal (n_r, 60%->100% cosine to 0.25x)
  //           + rendered-depth-smooth saturated depth distortion & mean-median consistency + MRNF error map.
  //   Pass 2: Native fisheye/SO(3)-RS ray-space intrinsic normal consistency n_r <-> sg(n_d^exp(s=2))
  //           with tight continuity & single-surface coherence gate.
  void compute(const GeometryLossConfig& cfg,
               const GeometryLossInput& in,
               GeometryLossOutput& out,
               cudaStream_t stream = nullptr);

  size_t gpu_memory_bytes() const noexcept {
    return scalar_accum_.capacity_bytes() + depth_stats_accum_.capacity_bytes() +
           depth_finals_.capacity_bytes();
  }

 private:
  GpuBuffer<float> scalar_accum_;        // [4]: depth_data, depth_grad, normal, distortion
  GpuBuffer<double> depth_stats_accum_;  // [6]: pass-1/2 double reduction accumulators
  GpuBuffer<float> depth_finals_;        // [6]: valid, floor_f, mean_d, std_d, sigma_d_frame, reserved
  PinnedBuffer<float> h_scalars_;        // [4]
};

}  // namespace geosun::splat
