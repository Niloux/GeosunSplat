/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "gui/d3d11_host.hpp"
#include "base/gpu_buffer.hpp"
#include "base/phase_arena.hpp"
#include "engine/eval/evaluator.hpp"
#include "engine/raster/raster_api.hpp"
#include "io/nvjpeg_decoder.hpp"
#include "model/gaussian_model.hpp"
#include "model/train_config.hpp"
#include "model/types.hpp"

#include <cuda_runtime.h>
#include <d3d11.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>

namespace geosun::splat {
class Trainer;
}

namespace geosun::splat::gui {

class NavCamera;
struct CameraEntry;

enum class ViewportLensMode : int {
  Pinhole = 0,
  MatchCamera = 1,
  Fisheye = 2,
};

enum class DisplayMode : int {
  RGB = 0,
  Depth = 1,
  Normal = 2,
  Alpha = 3,
  PointCloud = 4,
};

enum class PointCloudSource : int {
  Gaussians = 0,
  Initial = 1,
};

struct RenderSettings {
  DisplayMode display_mode = DisplayMode::RGB;
  ViewportLensMode lens_mode = ViewportLensMode::Pinhole;
  std::array<float, 3> bg_rgb{0.043f, 0.047f, 0.059f};
  bool show_skybox = true;
  bool apply_appearance = true;
  bool enable_sb = true;
  bool mip_filter = false;
  bool tile_ray_sort = true;
  bool conservative_bounds = true;
  float vfov_deg = 90.0f;
  float fisheye_fov_deg = 160.0f;
  float depth_near = 0.2f;
  float depth_far = 35.0f;
  PointCloudSource point_cloud_source = PointCloudSource::Gaussians;
  int point_radius = 1;
  bool show_frustums = true;
  bool show_cropbox = true;
};

struct CompareCapture {
  CudaD3D11Texture tex_gt;
  CudaD3D11Texture tex_gt_depth;
  CudaD3D11Texture tex_gt_normal;
  CudaD3D11Texture tex_render;
  CudaD3D11Texture tex_depth;
  CudaD3D11Texture tex_normal;
  CudaD3D11Texture tex_error;

  bool valid = false;
  bool has_render = false;
  bool gt_depth_available = false;
  bool gt_normal_available = false;
  bool has_gt_depth = false;
  bool has_gt_depth_metric = false;
  bool has_gt_normal = false;
  bool gt_depth_loaded = false;
  bool gt_normal_loaded = false;
  bool has_mask = false;
  bool captured_use_mask = false;
  int width = 0;
  int height = 0;
  float psnr = 0.0f;
  float mae_l1 = 0.0f;
  float flip_mean = 0.0f;
  float flip_p95 = 0.0f;
  bool has_flip = false;
  float gt_depth_min_m = 0.0f;
  float gt_depth_max_m = 0.0f;
  float depth_vis_near = 0.2f;
  float depth_vis_far = 35.0f;
  int captured_uid = -1;
  int captured_iter = -1;
  int captured_resize_factor = 0;
  int captured_max_width = 0;

  GpuBuffer<float> gt_chw_cuda;
  GpuBuffer<float> gt_depth_hw_cuda;
  GpuBuffer<float> gt_normal_chw_cuda;
  GpuBuffer<float> render_chw_cuda;
  GpuBuffer<uint8_t> mask_band_hw_cuda;
  GpuBuffer<float> depth_hw_cuda;
  GpuBuffer<float> normal_chw_cuda;
  GpuBuffer<float> alpha_hw_cuda;

  void reset() {
    tex_gt.reset();
    tex_gt_depth.reset();
    tex_gt_normal.reset();
    tex_render.reset();
    tex_depth.reset();
    tex_normal.reset();
    tex_error.reset();
    gt_chw_cuda.free();
    gt_depth_hw_cuda.free();
    gt_normal_chw_cuda.free();
    render_chw_cuda.free();
    mask_band_hw_cuda.free();
    depth_hw_cuda.free();
    normal_chw_cuda.free();
    alpha_hw_cuda.free();
    valid = false;
    has_render = false;
    gt_depth_available = false;
    gt_normal_available = false;
    has_gt_depth = false;
    has_gt_depth_metric = false;
    has_gt_normal = false;
    gt_depth_loaded = false;
    gt_normal_loaded = false;
    has_mask = false;
    captured_use_mask = false;
    width = 0;
    height = 0;
    psnr = 0.0f;
    mae_l1 = 0.0f;
    flip_mean = 0.0f;
    flip_p95 = 0.0f;
    has_flip = false;
    gt_depth_min_m = 0.0f;
    gt_depth_max_m = 0.0f;
    depth_vis_near = 0.2f;
    depth_vis_far = 35.0f;
    captured_uid = -1;
    captured_iter = -1;
    captured_resize_factor = 0;
    captured_max_width = 0;
  }

  size_t gpuMemoryBytes() const noexcept {
    const auto tex_bytes = [](const CudaD3D11Texture& t) noexcept {
      return t.cudaStagingBytes() + t.d3dTextureBytes();
    };
    return gt_chw_cuda.capacity_bytes() + gt_depth_hw_cuda.capacity_bytes() +
           gt_normal_chw_cuda.capacity_bytes() + render_chw_cuda.capacity_bytes() +
           mask_band_hw_cuda.capacity_bytes() + depth_hw_cuda.capacity_bytes() +
           normal_chw_cuda.capacity_bytes() + alpha_hw_cuda.capacity_bytes() +
           tex_bytes(tex_gt) + tex_bytes(tex_gt_depth) + tex_bytes(tex_gt_normal) +
           tex_bytes(tex_render) + tex_bytes(tex_depth) + tex_bytes(tex_normal) +
           tex_bytes(tex_error);
  }
};

struct ViewerGpuMemory {
  size_t frame_buffers_bytes = 0;
  size_t point_cloud_bytes = 0;
  size_t arena_mapped_bytes = 0;
  size_t arena_peak_bytes = 0;
};

class CudaViewportRenderer {
 public:
  CudaViewportRenderer() = default;
  ~CudaViewportRenderer();

  CudaViewportRenderer(const CudaViewportRenderer&) = delete;
  CudaViewportRenderer& operator=(const CudaViewportRenderer&) = delete;

  bool initialize();
  void shutdown();

  // Caller must hold shared lock on TrainingSession::modelMutex().
  bool renderTrainer(
      ID3D11Device* d3d_device,
      CudaD3D11Texture& target,
      const Trainer& trainer,
      const NavCamera& nav,
      const CameraEntry* locked_cam,
      int width,
      int height,
      const RenderSettings& settings,
      std::string& error_out,
      bool prefer_snapshot = false,
      int* out_snapshot_iter = nullptr);

  bool renderStandaloneSplat(
      ID3D11Device* d3d_device,
      CudaD3D11Texture& target,
      const GaussianModel& splat,
      const SkyboxSH* skybox,
      const NavCamera& nav,
      const CameraEntry* locked_cam,
      int width,
      int height,
      const RenderSettings& settings,
      std::string& error_out);

  bool renderPointCloud(
      ID3D11Device* d3d_device,
      CudaD3D11Texture& target,
      std::span<const float> xyz,
      std::span<const uint8_t> rgb,
      const NavCamera& nav,
      int width,
      int height,
      const RenderSettings& settings,
      std::string& error_out,
      const CameraEntry* locked_cam = nullptr);

  // mask_show_mode: 0 = Dim excluded pixels, 1 = Unmarked raw RGB, 2 = Hide excluded pixels.
  bool renderCameraCompare(
      ID3D11Device* d3d_device,
      CompareCapture& out,
      const CameraFrameMeta& gt_cam,
      int frame_idx,
      int current_iter,
      const Trainer* trainer,
      const GaussianModel* standalone_splat,
      const SkyboxSH* standalone_skybox,
      const std::filesystem::path& supervision_pack_path,
      const TrainConfig& cfg,
      const RenderSettings& settings,
      float error_gain,
      int mask_show_mode,
      bool reload_gt,
      bool want_gt_depth,
      bool want_gt_normal,
      std::string& error_out,
      bool use_flip_error = false);

  bool reapplyMaskOverlay(
      ID3D11Device* d3d_device,
      CompareCapture& cap,
      int mask_show_mode,
      float error_gain,
      float depth_near,
      float depth_far,
      std::string& error_out,
      bool use_flip_error = false);

  bool recomputeErrorHeatmap(
      ID3D11Device* d3d_device,
      CompareCapture& cap,
      float error_gain,
      int mask_show_mode,
      std::string& error_out,
      bool use_flip_error = false);

  cudaStream_t stream() const noexcept { return viewer_stream_; }
  double lastGpuRenderMs() const noexcept { return last_gpu_render_ms_; }
  void invalidatePointCloudCache() noexcept;
  ViewerGpuMemory gpuMemoryBreakdown() const noexcept {
    ViewerGpuMemory out{};
    out.frame_buffers_bytes =
        raw_rgb_buf_.capacity_bytes() + corrected_rgb_buf_.capacity_bytes() +
        alpha_buf_.capacity_bytes() + depth_buf_.capacity_bytes() +
        normal_buf_.capacity_bytes() + bg_rgb_buf_.capacity_bytes() +
        evaluator_.gpu_memory_bytes();
    out.point_cloud_bytes =
        (d_pc_zbuffer_ != nullptr ? (pc_zbuffer_pixels_ * sizeof(unsigned long long)) : 0u) +
        cached_pc_means_cuda_.capacity_bytes() +
        cached_pc_colors_cuda_.capacity_bytes();
    out.arena_mapped_bytes = arena_.mapped_bytes();
    out.arena_peak_bytes = arena_.peak_used_bytes();
    return out;
  }

 private:
  bool enqueueSplatModelWork(
      CudaD3D11Texture& target,
      const GaussianModel& model,
      const SkyboxSH* skybox,
      const Trainer* trainer,
      const NavCamera& nav,
      const CameraEntry* locked_cam,
      int width,
      int height,
      const RenderSettings& settings,
      bool& use_corrected_rgb_out,
      std::string& error_out);

  bool finalizeSplatToTarget(
      CudaD3D11Texture& target,
      int width,
      int height,
      const RenderSettings& settings,
      bool use_corrected_rgb,
      std::string& error_out);

  CameraFrameMeta buildFrameMeta(
      const NavCamera& nav,
      const CameraEntry* locked_cam,
      int width,
      int height,
      const RenderSettings& settings) const;

  bool ensureRenderBuffers(int width, int height);
  bool ensurePointCloudZBuffer(size_t hw);
  bool ensurePointCloudCache(std::span<const float> xyz, std::span<const uint8_t> rgb, size_t hw);

  cudaStream_t viewer_stream_ = nullptr;
  cudaEvent_t ev_gpu_start_ = nullptr;
  cudaEvent_t ev_gpu_end_ = nullptr;
  bool gpu_timing_active_ = false;
  double last_gpu_render_ms_ = 0.0;
  PhaseArena arena_;
  NvJpegDecoder jpeg_decoder_;
  DiffuseEvaluator evaluator_;

  int render_w_ = 0;
  int render_h_ = 0;
  int render_cap_w_ = 0;
  int render_cap_h_ = 0;
  GpuBuffer<float> raw_rgb_buf_;
  GpuBuffer<float> corrected_rgb_buf_;
  GpuBuffer<float> alpha_buf_;
  GpuBuffer<float> depth_buf_;
  GpuBuffer<float> normal_buf_;
  GpuBuffer<float> bg_rgb_buf_;

  unsigned long long* d_pc_zbuffer_ = nullptr;
  size_t pc_zbuffer_pixels_ = 0;

  const float* cached_pc_ptr_ = nullptr;
  size_t cached_pc_count_ = 0;
  GpuBuffer<float> cached_pc_means_cuda_;
  GpuBuffer<uint8_t> cached_pc_colors_cuda_;
};

}  // namespace geosun::splat::gui
