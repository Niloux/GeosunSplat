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

struct EvalAppearanceOverride {
  bool active = false;
  float exposure_ev = 0.0f;
  float color_offset[3] = {0.0f, 0.0f, 0.0f};
};

struct EvalViewMetrics {
  uint32_t uid = 0;
  int width = 0;
  int height = 0;
  float psnr = 0.0f;
  float ssim = 0.0f;
  float l1 = 0.0f;
  float bias = 0.0f;
  float raw_psnr = 0.0f;
  float raw_ssim = 0.0f;
  float raw_l1 = 0.0f;
  float raw_bias = 0.0f;
  float psnr_photo_aligned = 0.0f;
};

struct EvalSummary {
  int num_views = 0;
  bool used_ppisp_eval = false;
  float mean_psnr = 0.0f;
  float mean_ssim = 0.0f;
  float mean_l1 = 0.0f;
  float mean_bias = 0.0f;
  float mean_raw_psnr = 0.0f;
  float mean_raw_ssim = 0.0f;
  float mean_raw_l1 = 0.0f;
  float mean_raw_bias = 0.0f;
  float mean_psnr_photo_aligned = 0.0f;
  float mean_full_psnr = 0.0f;
  float mean_full_ssim = 0.0f;
  float mean_full_bias = 0.0f;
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
                                cudaStream_t stream = nullptr,
                                const EvalAppearanceOverride* ppisp_override = nullptr,
                                bool strip_sb = true,
                                float sb_min_beta = 0.25f);

  // Computes PSNR, SSIM, L1, and optional bias / photo-aligned PSNR directly on two GPU [3, H, W] buffers.
  void compute_image_metrics(int width,
                             int height,
                             const float* pred_rgb_chw,
                             const float* gt_rgb_chw,
                             const uint8_t* mask_band,
                             bool use_mask,
                             float& out_psnr,
                             float& out_ssim,
                             float& out_l1,
                             cudaStream_t stream = nullptr,
                             float* out_bias = nullptr,
                             float* out_psnr_photo_aligned = nullptr);

 private:
  GpuBuffer<float> render_rgb_;
  GpuBuffer<float> corrected_rgb_;
  GpuBuffer<float> render_alpha_;
  GpuBuffer<float> bg_rgb_;
  GpuBuffer<double> metric_accum_;  // [0]=mse_sum, [1]=l1_sum, [2]=ssim_sum, [3]=valid_count
};

}  // namespace geosun::splat
