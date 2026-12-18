/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/gpu_buffer.hpp"
#include "base/phase_arena.hpp"
#if !defined(__CUDACC__)
#include "base/result.hpp"
#endif
#include "engine/eval/eval_flip.hpp"
#include "engine/eval/eval_geom_alpha.hpp"
#include "engine/eval/eval_vgg_perceptual.hpp"
#include "engine/raster/raster_api.hpp"
#include "io/frame_prefetcher.hpp"
#include "model/gaussian_model.hpp"
#include "model/types.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace geosun::splat {

struct EvalAppearanceOverride {
  bool active = false;
  float exposure_ev = 0.0f;
  float color_offset[3] = {0.0f, 0.0f, 0.0f};
};

struct EvalOptions {
  bool compute_geom_alpha = true;
  bool compute_flip = true;
  bool compute_perceptual = true;
  float flip_ppd = kDefaultFlipPpd;
  int perceptual_max_side = kDefaultPerceptualMaxSide;
  bool mip_filter = false;
  bool tile_ray_sort = true;
  bool conservative_bounds = true;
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

  // Perceptual (computed on PPISP-aligned render when active, else raw)
  float flip_mean = 0.0f;
  float flip_p95 = 0.0f;
  bool has_flip = false;
  float lpips = 0.0f;
  float dists = 0.0f;
  bool has_perceptual = false;

  // Foreground alpha / holes & metric depth geometry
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
  float mean_full_flip = 0.0f;
  float mean_full_lpips = 0.0f;
  float mean_full_dists = 0.0f;

  float mean_flip = 0.0f;
  float mean_flip_p95 = 0.0f;
  int num_flip_views = 0;

  float mean_lpips = 0.0f;
  float mean_dists = 0.0f;
  int num_perceptual_views = 0;

  float mean_alpha = 0.0f;
  float mean_hole_ratio_95 = 0.0f;
  float mean_hole_ratio_50 = 0.0f;
  int num_alpha_views = 0;

  float mean_depth_mae_m = 0.0f;
  float mean_depth_absrel = 0.0f;
  float mean_depth_rmse_m = 0.0f;
  float mean_depth_floater_gap_m = 0.0f;
  int num_depth_views = 0;

  float flip_ppd = kDefaultFlipPpd;
  int perceptual_max_side = kDefaultPerceptualMaxSide;
  bool perceptual_available = false;

  std::vector<EvalViewMetrics> per_view;
};

// Shared PPISP train-neighbor linear interpolation helper used by Trainer::evaluate() and --eval-only.
EvalAppearanceOverride interpolate_eval_appearance_override(
    uint32_t frame_idx,
    const std::vector<CameraFrameMeta>& frames,
    const std::vector<uint32_t>& train_indices,
    const std::vector<float>& exp_ev,
    const std::vector<float>& col_off);

// Deterministic diffuse evaluator:
//   - Strips PhysicalAppearanceChain (no light grid, bilateral grid, glare, or exposure);
//   - Strips Spherical Beta specular lobes (num_sb_lobes = 0, pure SH0 diffuse + Skybox);
//   - Computes photometric (PSNR/SSIM/L1/PhotoAligned), geometry/alpha, LDR-FLIP, and VGG-16 LPIPS/DISTS.
class DiffuseEvaluator {
 public:
  DiffuseEvaluator() = default;
  ~DiffuseEvaluator() = default;

  // Host-only startup preflight for perceptual VGG-16 weights:
  //   - Explicit path (CLI or GSPLAT_EVAL_WEIGHTS) missing or invalid -> returns false (error).
  //   - Default auto-probed file exists but is corrupt (bad magic/version/size/SHA-256) -> returns false (error).
  //   - Default auto-probed file does not exist -> returns true with perceptual disabled (warning set unless delivery_mode).
  bool preflight_perceptual_weights_checked(
      const std::filesystem::path& cli_override,
      bool delivery_mode,
      std::string& out_warning,
      std::string& out_error);

#if !defined(__CUDACC__)
  Status preflight_perceptual_weights(
      const std::filesystem::path& cli_override,
      bool delivery_mode,
      std::string& out_warning) {
    std::string err;
    if (!preflight_perceptual_weights_checked(cli_override, delivery_mode, out_warning, err)) {
      return make_error(std::move(err));
    }
    return {};
  }
#endif

  bool has_perceptual_weights() const noexcept { return perceptual_.is_preflighted(); }
  void release_perceptual_gpu() noexcept { perceptual_.release_gpu(); }
  size_t gpu_memory_bytes() const noexcept {
    return render_rgb_.capacity_bytes() + corrected_rgb_.capacity_bytes() +
           render_alpha_.capacity_bytes() + render_expected_depth_.capacity_bytes() +
           render_median_depth_.capacity_bytes() + bg_rgb_.capacity_bytes() +
           metric_accum_.capacity_bytes() + geom_accum_.capacity_bytes() +
           perceptual_.gpu_weight_bytes();
  }

  bool evaluate_view_checked(const CameraFrameMeta& meta,
                             const FrameBatchGpu& batch,
                             const GaussianModel& model,
                             const SkyboxSH* skybox,
                             bool use_mask,
                             PhaseArena& arena,
                             EvalViewMetrics& out_metrics,
                             std::string& out_error,
                             cudaStream_t stream = nullptr,
                             const EvalAppearanceOverride* ppisp_override = nullptr,
                             bool strip_sb = true,
                             float sb_min_beta = 0.25f,
                             const EvalOptions& opts = EvalOptions{});

  EvalViewMetrics evaluate_view(const CameraFrameMeta& meta,
                                const FrameBatchGpu& batch,
                                const GaussianModel& model,
                                const SkyboxSH* skybox,
                                bool use_mask,
                                PhaseArena& arena,
                                cudaStream_t stream = nullptr,
                                const EvalAppearanceOverride* ppisp_override = nullptr,
                                bool strip_sb = true,
                                float sb_min_beta = 0.25f,
                                const EvalOptions& opts = EvalOptions{});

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
  GpuBuffer<float> render_expected_depth_;
  GpuBuffer<float> render_median_depth_;
  GpuBuffer<float> bg_rgb_;
  GpuBuffer<double> metric_accum_;
  GpuBuffer<double> geom_accum_;
  VggPerceptualEvaluator perceptual_;
};

// Shared dataset evaluation loop unifying Trainer::evaluate() and --eval-only (Diffuse + optional Full SB + PPISP).
bool evaluate_dataset_views_checked(
    DiffuseEvaluator& evaluator,
    FramePrefetcher& prefetcher,
    const std::vector<CameraFrameMeta>& frames,
    const std::vector<uint32_t>& eval_indices,
    const std::vector<uint32_t>& train_indices,
    const GaussianModel& model,
    const SkyboxSH* skybox,
    bool use_mask,
    bool use_exposure_correction,
    const std::vector<float>& exp_ev,
    const std::vector<float>& col_off,
    float sb_min_beta,
    const EvalOptions& opts,
    PhaseArena& arena,
    EvalSummary& out_summary,
    std::string& out_error,
    cudaStream_t stream = nullptr,
    const std::function<void(int, int)>& on_progress = {},
    const std::function<bool()>& should_stop = {},
    bool* out_cancelled = nullptr);

#if !defined(__CUDACC__)
inline Result<EvalSummary> evaluate_dataset_views(
    DiffuseEvaluator& evaluator,
    FramePrefetcher& prefetcher,
    const std::vector<CameraFrameMeta>& frames,
    const std::vector<uint32_t>& eval_indices,
    const std::vector<uint32_t>& train_indices,
    const GaussianModel& model,
    const SkyboxSH* skybox,
    bool use_mask,
    bool use_exposure_correction,
    const std::vector<float>& exp_ev,
    const std::vector<float>& col_off,
    float sb_min_beta,
    const EvalOptions& opts,
    PhaseArena& arena,
    cudaStream_t stream = nullptr,
    const std::function<void(int, int)>& on_progress = {},
    const std::function<bool()>& should_stop = {},
    bool* out_cancelled = nullptr) {
  EvalSummary summary{};
  std::string err;
  if (!evaluate_dataset_views_checked(
          evaluator, prefetcher, frames, eval_indices, train_indices, model, skybox,
          use_mask, use_exposure_correction, exp_ev, col_off, sb_min_beta, opts, arena,
          summary, err, stream, on_progress, should_stop, out_cancelled)) {
    return make_error(std::move(err));
  }
  return summary;
}
#endif

}  // namespace geosun::splat
