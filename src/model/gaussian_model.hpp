/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/gpu_buffer.hpp"
#include "model/types.hpp"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace geosun::splat {

inline constexpr float kShC0 = 0.28209479177387814f;

class GaussianModel {
 public:
  GpuBuffer<float> means;            // [N * 3]
  GpuBuffer<float> quats;            // [N * 4] (w, x, y, z)
  GpuBuffer<float> log_scales;       // [N * 3]
  GpuBuffer<float> logit_opacities;  // [N]
  GpuBuffer<float> sh0;              // [N * 3]
  GpuBuffer<float> sb_lobes;         // [N * num_sb_lobes * 6] (default N * 12)
  GpuBuffer<uint8_t> free_mask;      // [N] (0 = active, 1 = free/deleted)

  float scene_scale = 1.0f;
  int num_sb_lobes = 2;

  size_t count() const noexcept { return logit_opacities.size(); }
  size_t capacity() const noexcept { return logit_opacities.capacity(); }
  bool empty() const noexcept { return count() == 0; }
  size_t gpu_memory_bytes() const noexcept {
    return means.capacity_bytes() + quats.capacity_bytes() +
           log_scales.capacity_bytes() + logit_opacities.capacity_bytes() +
           sh0.capacity_bytes() + sb_lobes.capacity_bytes() +
           free_mask.capacity_bytes();
  }

  size_t active_count(cudaStream_t stream = nullptr) const;
  void reserve(size_t cap, cudaStream_t stream = nullptr);
  void resize(size_t n, cudaStream_t stream = nullptr);
  void clear() noexcept;
  void compact_deleted(cudaStream_t stream = nullptr);

  void init_from_points(std::span<const float> xyz,
                        std::span<const uint8_t> rgb,
                        int sb_lobes_per_splat = 2,
                        float init_opacity = 0.25f,
                        cudaStream_t stream = nullptr);

  static std::vector<float> compute_initial_log_scales(std::span<const float> xyz,
                                                       float min_scale = 1e-4f,
                                                       float max_scale = 10.0f);
  static float compute_point_cloud_scale(std::span<const float> xyz);
  static float compute_median_scene_size(std::span<const float> xyz);
  static float compute_camera_extent(std::span<const CameraFrameMeta> frames);
};

class SkyboxSH {
 public:
  static constexpr int kDegree = 3;
  static constexpr int kBasisCount = 16;

  GpuBuffer<float> coeffs;      // [3 * 16]
  GpuBuffer<float> grads;       // [3 * 16]
  GpuBuffer<float> exp_avg;     // [3 * 16]
  GpuBuffer<float> exp_avg_sq;  // [3 * 16]
  int adam_step = 0;
  bool locked_closed_black = false;

  size_t gpu_memory_bytes() const noexcept {
    return coeffs.capacity_bytes() + grads.capacity_bytes() +
           exp_avg.capacity_bytes() + exp_avg_sq.capacity_bytes();
  }

  void init(bool closed_black = false, cudaStream_t stream = nullptr);
  void zero_grad(cudaStream_t stream = nullptr);

  void render_camera_bg(const CameraFrameMeta& cam,
                        int width,
                        int height,
                        float* out_bg_rgb_chw,
                        cudaStream_t stream = nullptr) const;

  void render_camera_bg(const CameraFrameMeta& cam,
                        float* out_bg_rgb_chw,
                        cudaStream_t stream = nullptr) const {
    render_camera_bg(cam, cam.width, cam.height, out_bg_rgb_chw, stream);
  }

  void accumulate_grad(const CameraFrameMeta& cam,
                       int width,
                       int height,
                       const float* v_bg_rgb_chw,
                       cudaStream_t stream = nullptr);

  void accumulate_grad(const CameraFrameMeta& cam,
                       const float* v_bg_rgb_chw,
                       cudaStream_t stream = nullptr) {
    accumulate_grad(cam, cam.width, cam.height, v_bg_rgb_chw, stream);
  }

  void step_adam(float lr,
                 float beta1 = 0.9f,
                 float beta2 = 0.999f,
                 float eps = 1e-8f,
                 cudaStream_t stream = nullptr);

  static void compute_shell_bounds(const std::vector<float>& active_means,
                                   float scene_scale,
                                   float out_center[3],
                                   float& out_radius);

  void build_skybox_shell_splats(float radius,
                                 int num_theta,
                                 int num_phi,
                                 std::vector<float>& out_means,
                                 std::vector<float>& out_quats,
                                 std::vector<float>& out_log_scales,
                                 std::vector<float>& out_logit_opacities,
                                 std::vector<float>& out_sh0,
                                 const float center[3] = nullptr) const;
};

}  // namespace geosun::splat
