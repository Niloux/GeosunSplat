/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/gpu_buffer.hpp"
#include "io/checkpoint_state.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace geosun::splat {

struct AppearanceConfig {
  static constexpr int kLightGridX = 16;
  static constexpr int kLightGridY = 16;
  static constexpr int kLightGridZ = 8;
  static constexpr int kLightGridSize = kLightGridX * kLightGridY * kLightGridZ;  // 2048

  static constexpr int kBilatGridX = 16;
  static constexpr int kBilatGridY = 16;
  static constexpr int kBilatGridZ = 8;
  static constexpr int kBilatGridSliceSize = 3 * kBilatGridX * kBilatGridY * kBilatGridZ;  // 6144

  static constexpr int kGlareGridW = 32;
  static constexpr int kGlareGridH = 32;
  static constexpr int kGlareGridSize = 3 * kGlareGridW * kGlareGridH;  // 3072

  bool enabled = true;
  bool clamp_output = false;
  int grid_start_iter = 200;
  int glare_start_iter = 50;  // Defaults to grid_start_iter / 4
  int total_iterations = 0;   // 0 = constant lr for unit tests; Trainer sets cfg_.total_iterations
  float glare_lr_scale = 0.5f;  // Glare lr relative to exposure/grid lr (0.002 * 0.5 = 0.001)
  float glare_max_val = 1.5f;
  float light_ev_clamp = 6.0f;

  // Global-log-depth CameraLightGrid depth span & working distance anchor (~1.5 - 2.5 m).
  float d_min_light = 0.25f;
  float d_max_light = 64.0f;
  float d_ref_light = 2.0f;

  // Proximal-L1 sparse non-negative CameraVeilingGlare parameters.
  float glare_l1 = 0.38f;
  float glare_tau = 0.06f;

  // Three orthogonal gauge anchor weights.
  float anchor_near_weight = 0.5f;
  float anchor_monotonic_weight = 2.0f;
  float anchor_far_weight = 0.20f;
  float anchor_far_sigma = 0.35f;
  float light_smooth_weight = 0.05f;
  float light_l2_weight = 0.00005f;
  float light_depth_smooth_weight = 0.0001f;
  float bilateral_smooth_weight = 0.05f;
  float bilateral_zero_prior_weight = 0.01f;
  float bilateral_tv_weight = 10.0f;
  float bilateral_chroma_weight = 0.15f;
  float bilateral_ev_clamp = 1.0f;
  float glare_tv_weight = 0.04f;
  bool auto_lr = false;
  int num_train_views = 1;
  float reference_lr = 0.002f;
};

struct AppearanceForwardInput {
  int frame_idx = 0;
  int lens_idx = 0;
  int iter = 0;
  int width = 0;
  int height = 0;
  float depth_min_m = 0.25f;
  float depth_max_m = 64.0f;

  const float* raw_rgb = nullptr;         // [3, H, W]
  const float* alpha = nullptr;           // [H, W]
  const float* expected_depth = nullptr;  // [H, W]
  const float* bg_rgb = nullptr;          // [3, H, W] if bg_is_image
  bool bg_is_image = false;
  float bg_solid[3] = {0.0f, 0.0f, 0.0f};
  const uint16_t* depth_u16 = nullptr;    // Optional GT supervision depth [sup_H, sup_W]
  int sup_width = 0;
  int sup_height = 0;
  const uint8_t* mask_band = nullptr;     // Optional [H, W]; excludes Ignore/Sky from auto depth bounds
};

struct AppearanceForwardOutput {
  float* corrected_rgb = nullptr;      // [3, H, W]
  float* spatially_lit_rgb = nullptr;  // [3, H, W], optional stop-grad buffer
};

struct AppearanceBackwardInput {
  int frame_idx = 0;
  int lens_idx = 0;
  int iter = 0;
  int width = 0;
  int height = 0;
  float depth_min_m = 0.25f;
  float depth_max_m = 64.0f;

  const float* raw_rgb = nullptr;         // [3, H, W]
  const float* alpha = nullptr;           // [H, W]
  const float* expected_depth = nullptr;  // [H, W]
  const float* bg_rgb = nullptr;          // [3, H, W] if bg_is_image
  bool bg_is_image = false;
  float bg_solid[3] = {0.0f, 0.0f, 0.0f};
  const uint16_t* depth_u16 = nullptr;    // Optional GT supervision depth [sup_H, sup_W]
  int sup_width = 0;
  int sup_height = 0;

  const uint8_t* mask_band = nullptr;          // [H, W] optional; excludes Sky/Ignore from appearance grids
  const float* v_corrected_rgb = nullptr;      // [3, H, W]
  const float* v_spatially_lit_rgb = nullptr;  // [3, H, W] optional decoupled SSIM/Sobel grad
};

struct AppearanceBackwardOutput {
  float* v_raw_rgb = nullptr;       // [3, H, W] (overwritten)
  float* v_alpha_accum = nullptr;   // [H, W] (optional, accumulated +=)
  float* v_bg_rgb_accum = nullptr;  // [3, H, W] (optional if bg_is_image, accumulated +=)
  float* v_bg_solid_dev = nullptr;  // [3] (optional if !bg_is_image, atomicAdd)
};

// Clean-room 4-stage physical appearance chain with three orthogonal gauge anchors:
//   Foreground Extraction
//   -> Per-Physical-Lens Global-Log-Depth CameraLightGrid (16x16x8)
//   -> Per-Frame Local-Log-Depth BilateralGrid (16x16x8, iter >= grid_start_iter)
//   -> Skybox Recomposite (emits stop-grad spatially_lit_rgb)
//   -> Per-Physical-Lens Proximal-L1 Sparse Non-Negative CameraVeilingGlare (32x32)
//   -> Per-Frame Exposure & Chromaticity
// No 2D image warp, zero vignetting, zero CRF,
// zero intermediate [3,H,W] full-frame clones.
class PhysicalAppearanceChain {
 public:
  PhysicalAppearanceChain() = default;
  ~PhysicalAppearanceChain() = default;

  PhysicalAppearanceChain(const PhysicalAppearanceChain&) = delete;
  PhysicalAppearanceChain& operator=(const PhysicalAppearanceChain&) = delete;

  void init(int num_frames,
            int num_lenses,
            const AppearanceConfig& cfg,
            cudaStream_t stream = nullptr,
            const std::vector<uint8_t>* train_frame_mask = nullptr);

  void zero_grads(cudaStream_t stream = nullptr,
                  int active_frame = -1,
                  int active_lens = -1);

  // Single-pass fused forward kernel (no intermediate [3,H,W] allocations).
  void forward(const AppearanceForwardInput& in,
               const AppearanceForwardOutput& out,
               cudaStream_t stream = nullptr) const;

  // Single-pass recompute backward kernel.
  void backward(const AppearanceBackwardInput& in,
                const AppearanceBackwardOutput& out,
                cudaStream_t stream = nullptr);

  // Adds analytical regularizer gradients for CameraLightGrid (near-zone 0 EV anchor +
  // monotonic falloff hinge + spatial smoothness) and BilateralGrid smoothness.
  void accumulate_regularizers(int iter,
                               cudaStream_t stream = nullptr,
                               int active_frame = -1,
                               int active_lens = -1);

  // Adam update + Proximal-L1 sparse glare + all three orthogonal gauge projections:
  //   (a) cross-frame zero-mean projection on exposure_ev and color_offset;
  //   (b) CameraLightGrid near-zone 0 EV soft anchor + depth monotonic hinge;
  //   (c) DC-free mean subtraction on each frame's BilateralGrid slice.
  void step(int iter,
            float lr,
            cudaStream_t stream = nullptr,
            int active_frame = -1,
            int active_lens = -1);

  // Explicit gauge-projection entry point (useful for tests or manual perturbation resets).
  void apply_gauge_projections(cudaStream_t stream = nullptr,
                               int active_frame = -1,
                               int active_lens = -1);

  int num_frames() const noexcept { return num_frames_; }
  int num_lenses() const noexcept { return num_lenses_; }
  const AppearanceConfig& config() const noexcept { return cfg_; }
  size_t gpu_memory_bytes() const noexcept {
    return train_frame_mask_.capacity_bytes() + light_grids_.capacity_bytes() +
           bilateral_grids_.capacity_bytes() + glare_grids_.capacity_bytes() +
           exposure_ev_.capacity_bytes() + color_offset_.capacity_bytes() +
           v_light_grids_.capacity_bytes() + v_bilateral_grids_.capacity_bytes() +
           v_glare_grids_.capacity_bytes() + v_exposure_ev_.capacity_bytes() +
           v_color_offset_.capacity_bytes() + m_light_.capacity_bytes() +
           v_light_.capacity_bytes() + m_bilat_.capacity_bytes() +
           v_bilat_.capacity_bytes() + m_glare_.capacity_bytes() +
           v_glare_.capacity_bytes() + m_exp_.capacity_bytes() +
           v_exp_.capacity_bytes() + m_col_.capacity_bytes() +
           v_col_.capacity_bytes() + bilat_depth_reduce_.capacity_bytes() +
           bilat_depth_bounds_.capacity_bytes();
  }

  // Parameter & gradient accessors (for diagnostics, checkpoints, and tests).
  float* light_grids_data() noexcept { return light_grids_.data(); }
  const float* light_grids_data() const noexcept { return light_grids_.data(); }
  float* v_light_grids_data() noexcept { return v_light_grids_.data(); }

  float* bilateral_grids_data() noexcept { return bilateral_grids_.data(); }
  const float* bilateral_grids_data() const noexcept { return bilateral_grids_.data(); }
  float* v_bilateral_grids_data() noexcept { return v_bilateral_grids_.data(); }

  float* glare_grids_data() noexcept { return glare_grids_.data(); }
  const float* glare_grids_data() const noexcept { return glare_grids_.data(); }
  float* v_glare_grids_data() noexcept { return v_glare_grids_.data(); }

  float* exposure_ev_data() noexcept { return exposure_ev_.data(); }
  const float* exposure_ev_data() const noexcept { return exposure_ev_.data(); }
  float* v_exposure_ev_data() noexcept { return v_exposure_ev_.data(); }

  float* color_offset_data() noexcept { return color_offset_.data(); }
  const float* color_offset_data() const noexcept { return color_offset_.data(); }
  float* v_color_offset_data() noexcept { return v_color_offset_.data(); }

  void download_exposure_ev(std::vector<float>& out, cudaStream_t stream = nullptr) const;
  void download_color_offset(std::vector<float>& out, cudaStream_t stream = nullptr) const;
  void download_light_grids(std::vector<float>& out, cudaStream_t stream = nullptr) const;
  void download_bilateral_grids(std::vector<float>& out, cudaStream_t stream = nullptr) const;
  void download_glare_grids(std::vector<float>& out, cudaStream_t stream = nullptr) const;

  void export_state(AppearanceStateSnapshot& out, cudaStream_t stream = nullptr) const;
  bool import_state(const AppearanceStateSnapshot& in, cudaStream_t stream = nullptr);

 private:
  AppearanceConfig cfg_{};
  int num_frames_ = 0;
  int num_lenses_ = 0;
  int adam_step_ = 0;
  int bilat_global_step_ = 0;
  int glare_global_step_ = 0;
  std::vector<int> frame_steps_;
  std::vector<int> bilat_steps_;
  std::vector<int> lens_steps_;
  std::vector<int> glare_steps_;
  GpuBuffer<uint8_t> train_frame_mask_;

  // Parameters
  GpuBuffer<float> light_grids_;      // [num_lenses, 8, 16, 16] (1-ch EV)
  GpuBuffer<float> bilateral_grids_;  // [num_frames, 3, 8, 16, 16] (3-ch EV)
  GpuBuffer<float> glare_grids_;      // [num_lenses, 3, 32, 32] (non-neg additive)
  GpuBuffer<float> exposure_ev_;      // [num_frames]
  GpuBuffer<float> color_offset_;     // [num_frames, 3]

  // Gradients
  GpuBuffer<float> v_light_grids_;
  GpuBuffer<float> v_bilateral_grids_;
  GpuBuffer<float> v_glare_grids_;
  GpuBuffer<float> v_exposure_ev_;
  GpuBuffer<float> v_color_offset_;

  // Adam 1st & 2nd moments
  GpuBuffer<float> m_light_, v_light_;
  GpuBuffer<float> m_bilat_, v_bilat_;
  GpuBuffer<float> m_glare_, v_glare_;
  GpuBuffer<float> m_exp_, v_exp_;
  GpuBuffer<float> m_col_, v_col_;

  // Scratch for per-frame auto depth bounds [mean-2*std, 1/max(4*std, 0.25)]
  mutable GpuBuffer<float> bilat_depth_reduce_;
  mutable GpuBuffer<float> bilat_depth_bounds_;
};

}  // namespace geosun::splat
