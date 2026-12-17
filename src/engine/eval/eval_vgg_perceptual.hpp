/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/phase_arena.hpp"
#if !defined(__CUDACC__)
#include "base/result.hpp"
#endif

#include <cuda_runtime.h>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace geosun::splat {

constexpr int kDefaultPerceptualMaxSide = 1536;

struct PerceptualMetrics {
  float lpips = 0.0f;
  float dists = 0.0f;
  bool has_perceptual = false;
};

struct PerceptualWeightResolution {
  std::filesystem::path path;
  bool explicit_source = false;  // true if from CLI --eval-weights or GSPLAT_EVAL_WEIGHTS
  bool found = false;
};

// Resolves perceptual_vgg16_fp16.bin path in priority order:
//   1. explicit cli_override (non-empty)
//   2. environment variable GSPLAT_EVAL_WEIGHTS (ignored when delivery_mode == true)
//   3. executable_dir() / "assets/weights/perceptual_vgg16_fp16.bin"
//   4. dev fallback executable_dir() / "../resources/weights/perceptual_vgg16_fp16.bin"
//      and executable_dir() / "../../resources/weights/perceptual_vgg16_fp16.bin"
PerceptualWeightResolution resolve_perceptual_weights_path(
    const std::filesystem::path& cli_override = {},
    bool delivery_mode = false);

class VggPerceptualEvaluator {
 public:
  VggPerceptualEvaluator();
  ~VggPerceptualEvaluator();

  VggPerceptualEvaluator(const VggPerceptualEvaluator&) = delete;
  VggPerceptualEvaluator& operator=(const VggPerceptualEvaluator&) = delete;

  static uint64_t expected_payload_bytes() noexcept;

  // CUDA C++20 compatible entry points (return false + error string on failure)
  bool preflight_file(const std::filesystem::path& weights_path, std::string& out_error);
  bool is_preflighted() const noexcept;
  const std::filesystem::path& weights_path() const noexcept;

  bool ensure_loaded_gpu_checked(cudaStream_t stream, std::string& out_error);
  void release_gpu() noexcept;
  size_t gpu_weight_bytes() const noexcept;

  bool evaluate_checked(
      int width,
      int height,
      const float* pred_rgb_chw,
      const float* gt_rgb_chw,
      const uint8_t* mask_band,
      bool use_mask,
      int max_side,
      PhaseArena& arena,
      PerceptualMetrics& out_metrics,
      std::string& out_error,
      cudaStream_t stream = nullptr);

#if !defined(__CUDACC__)
  // Host-only validation: checks magic, version, exact byte length, and full SHA-256 digest.
  // Allocates zero GPU memory.
  Status preflight(const std::filesystem::path& weights_path) {
    std::string err;
    if (!preflight_file(weights_path, err)) return make_error(std::move(err));
    return {};
  }

  // Lazily uploads preflighted weights to GPU; release_gpu() frees all GPU weight buffers.
  Status ensure_loaded_gpu(cudaStream_t stream = nullptr) {
    std::string err;
    if (!ensure_loaded_gpu_checked(stream, err)) return make_error(std::move(err));
    return {};
  }

  Result<PerceptualMetrics> evaluate(
      int width,
      int height,
      const float* pred_rgb_chw,
      const float* gt_rgb_chw,
      const uint8_t* mask_band,
      bool use_mask,
      int max_side,
      PhaseArena& arena,
      cudaStream_t stream = nullptr) {
    PerceptualMetrics m{};
    std::string err;
    if (!evaluate_checked(width, height, pred_rgb_chw, gt_rgb_chw, mask_band, use_mask,
                          max_side, arena, m, err, stream)) {
      return make_error(std::move(err));
    }
    return m;
  }
#endif

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace geosun::splat
