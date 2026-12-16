/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/gpu_buffer.hpp"
#include "engine/raster/raster_api.hpp"
#include "model/types.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace geosun::splat {

struct PhotometricLossConfig {
  float lambda_dssim = 0.22f;
  float gradient_loss_weight = 1.8f;
  float thin_structure_weight = 0.5f;
  float color_variance_weight = 0.05f;
  int color_variance_warmup = 1500;
  bool use_mask = true;
  float sky_opacity_weight = 0.10f;
  float solid_alpha_weight = 0.05f;
  float solid_hole_boost = 2.0f;
  bool crop_to_cropbox = true;
  float cropbox_loss_weight = 0.05f;
  bool download_scalars = true;
  float* async_scalar_dst = nullptr;  // Optional pinned [5] host dst; skips sync when set
};

struct PhotometricLossInput {
  int iter = 0;
  int width = 0;
  int height = 0;
  float blur_weight = 1.0f;
  raster::CameraViewPod camera{};
  OrientedCropBox cropbox{};

  const float* corrected_rgb = nullptr;      // [3, H, W]
  const float* spatially_lit_rgb = nullptr;  // [3, H, W], optional stop-grad
  const float* gt_rgb = nullptr;             // [3, H, W]
  const float* alpha = nullptr;              // [H, W]
  const float* expected_depth = nullptr;     // [H, W]
  const uint8_t* mask_band = nullptr;        // [H, W] MaskBand values (0..3), optional
  bool bg_is_image = true;
};

struct PhotometricLossOutput {
  float* v_corrected_rgb = nullptr;  // [3, H, W] (overwritten/initialized)
  float* v_alpha = nullptr;          // [H, W] (accumulated +=)
  float* pixel_error_map = nullptr;  // [H, W] (for MRNF, overwritten)
  float total_loss = 0.0f;
  float l1_loss = 0.0f;
  float ssim_loss = 0.0f;
  float grad_loss = 0.0f;
  float mask_loss = 0.0f;
  float color_var_loss = 0.0f;
};

class PhotometricLossRunner {
 public:
  PhotometricLossRunner() = default;
  ~PhotometricLossRunner() = default;

  // Computes Blur-Tolerant SSIM (with 1-bit/pixel shared-memory mask cache),
  // L1, Sobel gradient residual, ridge thin-structure weight, blur_weight,
  // OrientedCropBox ROI pixel weight, color variance loss, and 4-band MaskBand
  // penalties + 5x5 solid hole boost to MRNF pixel_error_map.
  void compute(const PhotometricLossConfig& cfg,
               const PhotometricLossInput& in,
               PhotometricLossOutput& out,
               cudaStream_t stream = nullptr);

 private:
  GpuBuffer<float> roi_weights_;
  GpuBuffer<float> solid_hole_map_;
  GpuBuffer<float> ssim_scratch_;  // [9, H, W] for d_mux, d_ex2, d_exy
  GpuBuffer<float> scalar_accum_;  // [5]: l1, ssim, grad, mask, cvar
  PinnedBuffer<float> h_scalars_;  // [5]
};

}  // namespace geosun::splat
