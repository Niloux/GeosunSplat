/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/gpu_buffer.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace geosun::splat {

struct GeomAlphaMetrics {
  float alpha_mean = 0.0f;
  float hole_ratio_95 = 0.0f;
  float hole_ratio_50 = 0.0f;
  bool has_alpha = false;

  float depth_mae_m = 0.0f;
  float depth_absrel = 0.0f;
  float depth_rmse_m = 0.0f;
  float depth_floater_gap_m = 0.0f;
  uint64_t depth_valid_pixels = 0;
  bool has_depth = false;
};

GeomAlphaMetrics compute_geom_alpha_metrics(
    int width,
    int height,
    const float* alpha_hw,
    const float* expected_depth_hw,
    const float* median_depth_hw,
    const uint8_t* mask_band,
    bool use_mask,
    int sup_w,
    int sup_h,
    const uint16_t* depth_u16,
    float depth_min_m,
    float depth_max_m,
    GpuBuffer<double>& accum_buf,
    cudaStream_t stream = nullptr);

}  // namespace geosun::splat
