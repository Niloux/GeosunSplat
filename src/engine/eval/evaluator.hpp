/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/gpu_buffer.hpp"
#include "base/phase_arena.hpp"
#include "engine/raster/raster_api.hpp"
#include "io/frame_prefetcher.hpp"
#include "model/gaussian_model.hpp"
#include "model/types.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace geosun::splat {

struct EvalViewMetrics {
  uint32_t uid = 0;
  int width = 0;
  int height = 0;
  float psnr = 0.0f;
  float ssim = 0.0f;
  float l1 = 0.0f;
};

struct EvalSummary {
  int num_views = 0;
  float mean_psnr = 0.0f;
  float mean_ssim = 0.0f;
  float mean_l1 = 0.0f;
  std::vector<EvalViewMetrics> per_view;
};

// Deterministic diffuse evaluator:
//   - Strips PhysicalAppearanceChain (no light grid, bilateral grid, glare, or exposure);
//   - Strips Spherical Beta specular lobes (num_sb_lobes = 0, pure SH0 diffuse + Skybox).
class DiffuseEvaluator {
 public:
  DiffuseEvaluator() = default;
  ~DiffuseEvaluator() = default;

  EvalViewMetrics evaluate_view(const CameraFrameMeta& meta,
                                const FrameBatchGpu& batch,
                                const GaussianModel& model,
                                const SkyboxSH* skybox,
                                bool use_mask,
                                PhaseArena& arena,
                                cudaStream_t stream = nullptr);

  // Computes PSNR, SSIM, and L1 directly on two GPU [3, H, W] buffers (excluding Ignore mask).
  void compute_image_metrics(int width,
                             int height,
                             const float* pred_rgb_chw,
                             const float* gt_rgb_chw,
                             const uint8_t* mask_band,
                             bool use_mask,
                             float& out_psnr,
                             float& out_ssim,
                             float& out_l1,
                             cudaStream_t stream = nullptr);

 private:
  GpuBuffer<float> render_rgb_;
  GpuBuffer<float> render_alpha_;
  GpuBuffer<float> bg_rgb_;
  GpuBuffer<double> metric_accum_;  // [0]=mse_sum, [1]=l1_sum, [2]=ssim_sum, [3]=valid_count
};

}  // namespace geosun::splat
