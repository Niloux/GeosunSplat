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
  int grad_loss_start_iter = 0;  // Default 0 for unit tests; Trainer sets 200
  float thin_structure_weight = 0.5f;
  bool use_mask = true;
  float sky_opacity_weight = 1.0f;
  float solid_alpha_weight = 0.10f;
  float solid_hole_boost = 0.5f;
  float ssim_cs_error_weight = 0.22f;
  bool crop_to_cropbox = true;
  float cropbox_loss_weight = 0.05f;
  bool download_scalars = true;
  float* async_scalar_dst = nullptr;  // Optional pinned [4] host dst; skips sync when set
};

struct PhotometricLossInput {
  int iter = 0;
  int width = 0;
  int height = 0;
  float blur_weight = 1.0f;
  raster::CameraViewPod camera{};
  OrientedCropBox cropbox{};

  const float* corrected_rgb = nullptr;      // [3, H, W]
  const float* gt_rgb = nullptr;             // [3, H, W]
  const float* bg_rgb = nullptr;             // [3, H, W], optional skybox render for MaskBand::Sky L1
  const float* exposure_ev_ptr = nullptr;    // Optional device [1] for Skybox GT exposure inversion
  const float* color_offset_ptr = nullptr;   // Optional device [3] for Skybox GT color inversion
  const float* alpha = nullptr;              // [H, W]
  const float* expected_depth = nullptr;     // [H, W]
  const uint8_t* mask_band = nullptr;        // [H, W] MaskBand values (0..3), optional
  bool bg_is_image = true;
};

struct PhotometricLossOutput {
  float* v_corrected_rgb = nullptr;      // [3, H, W] (overwritten/initialized)
  float* v_spatially_lit_rgb = nullptr;  // [3, H, W] (optional decoupled SSIM/Sobel grad, overwritten)
  float* v_alpha = nullptr;              // [H, W] (accumulated +=)
  float* v_bg_rgb = nullptr;             // [3, H, W] (optional Sky L1 grad, accumulated +=)
  float* pixel_error_map = nullptr;      // [H, W] (for MRNF, overwritten)
  float total_loss = 0.0f;
  float l1_loss = 0.0f;
  float ssim_loss = 0.0f;
  float grad_loss = 0.0f;
  float mask_loss = 0.0f;
};

class PhotometricLossRunner {
 public:
  PhotometricLossRunner() = default;
  ~PhotometricLossRunner() = default;

  // Computes Blur-Tolerant SSIM (with 1-bit/pixel shared-memory mask cache),
  // L1, luminance Sobel gradient residual, ridge thin-structure weight, blur_weight,
  // OrientedCropBox ROI pixel weight, and 4-band MaskBand
  // penalties + 5x5 solid hole boost to MRNF pixel_error_map.
  void compute(const PhotometricLossConfig& cfg,
               const PhotometricLossInput& in,
               PhotometricLossOutput& out,
               cudaStream_t stream = nullptr);

  const float* roi_weights_dev() const { return roi_weights_.data(); }
  const float* valid_count_dev() const { return valid_count_dev_.data(); }
  size_t gpu_memory_bytes() const noexcept {
    return roi_weights_.capacity_bytes() + solid_hole_map_.capacity_bytes() +
           ssim_scratch_.capacity_bytes() + valid_count_dev_.capacity_bytes() +
           scalar_accum_.capacity_bytes();
  }

 private:
  GpuBuffer<float> roi_weights_;
  GpuBuffer<float> solid_hole_map_;
  GpuBuffer<float> ssim_scratch_;    // [12, H, W] for d_app_mux, d_cs_mux, d_ex2, d_exy
  GpuBuffer<float> valid_count_dev_; // [1]: count of foreground non-Ignore/non-Sky pixels
  GpuBuffer<float> scalar_accum_;    // [4]: l1, ssim, grad, mask
  PinnedBuffer<float> h_scalars_;    // [4]
};

}  // namespace geosun::splat
