/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/cuda_renderer.hpp"

#include "base/cuda_check.hpp"
#include "base/platform.hpp"
#include "engine/appearance/physical_appearance_chain.hpp"
#include "engine/trainer.hpp"
#include "gui/nav_camera.hpp"
#include "io/scene_bundle.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <vector>

namespace geosun::splat::gui {

namespace cuda_kernels {

void launch_rgb_chw_to_rgba8(
    const float* rgb_chw, uchar4* out_rgba, int width, int height, cudaStream_t stream);
void launch_depth_to_turbo_rgba8(
    const float* depth_hw, const float* alpha_hw, const uint8_t* mask_band_hw, uchar4* out_rgba,
    int width, int height, float near_d, float far_d, bool normalize_by_alpha, int mask_show_mode,
    cudaStream_t stream);
void launch_normal_chw_to_rgba8(
    const float* normal_chw, const float* alpha_hw, const uint8_t* mask_band_hw, uchar4* out_rgba,
    int width, int height, int mask_show_mode, cudaStream_t stream);
void launch_alpha_to_rgba8(
    const float* alpha_hw, uchar4* out_rgba, int width, int height, cudaStream_t stream);
void launch_point_cloud_splat(
    const float* means_xyz,
    const uint8_t* colors_rgb_u8,
    int n_points,
    const float* r_w2c,
    const float* t_w2c,
    float fx,
    float fy,
    float cx,
    float cy,
    int width,
    int height,
    int point_radius,
    int proj_mode,
    uint32_t bg_rgba_packed,
    unsigned long long* zbuffer_scratch,
    uchar4* out_rgba,
    cudaStream_t stream);
void launch_gaussian_point_cloud_splat(
    const float* means_xyz,
    const float* sh0,
    const float* logit_opacities,
    const uint8_t* free_mask,
    int n_points,
    const float* r_w2c,
    const float* t_w2c,
    float fx,
    float fy,
    float cx,
    float cy,
    int width,
    int height,
    int point_radius,
    int proj_mode,
    uint32_t bg_rgba_packed,
    unsigned long long* zbuffer_scratch,
    uchar4* out_rgba,
    cudaStream_t stream);
void launch_error_heatmap_rgba8(
    const float* render_chw, const float* gt_chw, const uint8_t* mask_band_hw, uchar4* out_rgba,
    int width, int height, float gain, int mask_show_mode, cudaStream_t stream);
void launch_mask_to_rgba8(
    const uint8_t* mask_band_hw, const float* gt_chw, uchar4* out_rgba,
    int width, int height, cudaStream_t stream);
void launch_rgb_masked_to_rgba8(
    const float* rgb_chw, const uint8_t* mask_band_hw, uchar4* out_rgba,
    int width, int height, int mask_show_mode, cudaStream_t stream);

}  // namespace cuda_kernels

namespace {

uint32_t packBgRgba8(const std::array<float, 3>& rgb) {
  auto to_u8 = [](float v) -> uint32_t {
    const float c = std::clamp(v, 0.0f, 1.0f);
    return static_cast<uint32_t>(std::lround(c * 255.0f));
  };
  return to_u8(rgb[0]) | (to_u8(rgb[1]) << 8) | (to_u8(rgb[2]) << 16) | (255u << 24);
}

struct ModelReadScope {
  const Trainer* trainer = nullptr;
  cudaStream_t stream = nullptr;
  std::shared_lock<std::shared_mutex> access_lock;

  ModelReadScope(const Trainer* tr, cudaStream_t s)
      : trainer(tr), stream(s) {
    if (trainer != nullptr) {
      trainer->prepare_viewer_read();
      try {
        access_lock = std::shared_lock<std::shared_mutex>(trainer->model_access_mutex());
      } catch (...) {
        trainer->cancel_viewer_wait();
        throw;
      }
      trainer->notify_viewer_acquired();
      trainer->begin_model_read(stream);
    }
  }

  ~ModelReadScope() {
    if (trainer != nullptr) {
      trainer->end_model_read(stream);
      if (access_lock.owns_lock()) {
        access_lock.unlock();
      }
    }
  }

  ModelReadScope(const ModelReadScope&) = delete;
  ModelReadScope& operator=(const ModelReadScope&) = delete;
};

struct ViewerSnapshotScope {
  const Trainer* trainer = nullptr;
  cudaStream_t stream = nullptr;
  int slot_idx = -1;
  const Trainer::ViewerSnapshot* snapshot = nullptr;

  ViewerSnapshotScope(const Trainer* tr, cudaStream_t s)
      : trainer(tr), stream(s) {
    if (trainer != nullptr) {
      snapshot = trainer->acquire_viewer_snapshot(slot_idx);
    }
  }

  ~ViewerSnapshotScope() {
    if (trainer != nullptr && slot_idx >= 0) {
      trainer->release_viewer_snapshot(slot_idx, stream);
    }
  }

  ViewerSnapshotScope(const ViewerSnapshotScope&) = delete;
  ViewerSnapshotScope& operator=(const ViewerSnapshotScope&) = delete;
};

raster::CameraViewPod makeCameraViewPod(const CameraFrameMeta& meta, int width, int height) {
  raster::CameraViewPod pod{};
  pod.model_id = (meta.model_id == 1) ? uint8_t{1} : uint8_t{5};
  pod.width = width;
  pod.height = height;
  const float sx = (meta.width > 0) ? (static_cast<float>(width) / static_cast<float>(meta.width)) : 1.0f;
  const float sy = (meta.height > 0) ? (static_cast<float>(height) / static_cast<float>(meta.height)) : 1.0f;
  pod.fx = meta.fx * sx;
  pod.fy = meta.fy * sy;
  pod.cx = meta.cx * sx;
  pod.cy = meta.cy * sy;
  std::memcpy(pod.dist, meta.dist, sizeof(pod.dist));
  std::memcpy(pod.R_w2c, meta.R_w2c, sizeof(pod.R_w2c));
  std::memcpy(pod.t_w2c, meta.t_w2c, sizeof(pod.t_w2c));
  pod.has_rolling_shutter = meta.has_rolling_shutter;
  pod.rs_readout_rows = meta.rs_readout_rows;
  std::memcpy(pod.rs_rot, meta.rs_rot, sizeof(pod.rs_rot));
  std::memcpy(pod.rs_trans, meta.rs_trans, sizeof(pod.rs_trans));
  pod.near_plane = 0.05f;
  pod.far_plane = 1e4f;
  return pod;
}

raster::GaussianViewPod makeGaussianViewPod(
    const GaussianModel& model,
    const RenderSettings& settings) {
  raster::GaussianViewPod g{};
  g.count = static_cast<int>(model.count());
  g.means = model.means.data();
  g.quats = model.quats.data();
  g.log_scales = model.log_scales.data();
  g.logit_opacities = model.logit_opacities.data();
  g.sh0 = model.sh0.data();
  g.sb_lobes = model.sb_lobes.data();
  g.num_sb_lobes = settings.enable_sb ? model.num_sb_lobes : 0;
  g.sb_min_beta = 0.25f;
  g.free_mask = model.free_mask.empty() ? nullptr : model.free_mask.data();
  g.mip_filter = settings.mip_filter;
  g.tile_ray_sort = settings.tile_ray_sort;
  g.conservative_bounds = settings.conservative_bounds;
  return g;
}

std::vector<uint8_t> unpackAndResizeMask(
    const geosun::SupervisionChunkData& chunk,
    int dst_w,
    int dst_h) {
  std::vector<uint8_t> out(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h), 3u);
  if (chunk.mask_w == 0 || chunk.mask_h == 0 || chunk.mask_packed.empty()) {
    return out;
  }
  const int src_w = chunk.mask_w;
  const int src_h = chunk.mask_h;
  for (int y = 0; y < dst_h; ++y) {
    const int sy = std::clamp((y * src_h) / dst_h, 0, src_h - 1);
    for (int x = 0; x < dst_w; ++x) {
      const int sx = std::clamp((x * src_w) / dst_w, 0, src_w - 1);
      const size_t sidx = static_cast<size_t>(sy) * static_cast<size_t>(src_w) + static_cast<size_t>(sx);
      out[static_cast<size_t>(y) * static_cast<size_t>(dst_w) + static_cast<size_t>(x)] =
          geosun::UnpackMaskBand2Bit(chunk.mask_packed.data(), sidx);
    }
  }
  return out;
}

}  // namespace

CudaViewportRenderer::~CudaViewportRenderer() {
  shutdown();
}

bool CudaViewportRenderer::initialize() {
  if (!viewer_stream_) {
    int least_pri = 0;
    int greatest_pri = 0;
    cudaError_t err = cudaSuccess;
    if (cudaDeviceGetStreamPriorityRange(&least_pri, &greatest_pri) == cudaSuccess &&
        least_pri != greatest_pri) {
      err = cudaStreamCreateWithPriority(&viewer_stream_, cudaStreamNonBlocking, greatest_pri);
    } else {
      (void)cudaGetLastError();
      err = cudaStreamCreateWithFlags(&viewer_stream_, cudaStreamNonBlocking);
    }
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      viewer_stream_ = nullptr;
      return false;
    }
  }
  if (!ev_gpu_start_) {
    if (cudaEventCreate(&ev_gpu_start_) != cudaSuccess) {
      (void)cudaGetLastError();
      ev_gpu_start_ = nullptr;
    }
  }
  if (!ev_gpu_end_) {
    if (cudaEventCreate(&ev_gpu_end_) != cudaSuccess) {
      (void)cudaGetLastError();
      ev_gpu_end_ = nullptr;
    }
  }
  return true;
}

void CudaViewportRenderer::shutdown() {
  if (viewer_stream_) {
    cudaStreamSynchronize(viewer_stream_);
  }
  if (ev_gpu_start_) {
    cudaEventDestroy(ev_gpu_start_);
    ev_gpu_start_ = nullptr;
  }
  if (ev_gpu_end_) {
    cudaEventDestroy(ev_gpu_end_);
    ev_gpu_end_ = nullptr;
  }
  gpu_timing_active_ = false;
  last_gpu_render_ms_ = 0.0;
  if (d_pc_zbuffer_) {
    cudaFree(d_pc_zbuffer_);
    d_pc_zbuffer_ = nullptr;
    pc_zbuffer_pixels_ = 0;
  }
  invalidatePointCloudCache();

  raw_rgb_buf_.free();
  corrected_rgb_buf_.free();
  alpha_buf_.free();
  depth_buf_.free();
  normal_buf_.free();
  bg_rgb_buf_.free();
  render_w_ = 0;
  render_h_ = 0;
  render_cap_w_ = 0;
  render_cap_h_ = 0;

  arena_.release();

  if (viewer_stream_) {
    cudaStreamDestroy(viewer_stream_);
    viewer_stream_ = nullptr;
  }
}

void CudaViewportRenderer::invalidatePointCloudCache() noexcept {
  cached_pc_means_cuda_.free();
  cached_pc_colors_cuda_.free();
  cached_pc_ptr_ = nullptr;
  cached_pc_count_ = 0;
}

bool CudaViewportRenderer::ensureRenderBuffers(int width, int height) {
  if (width <= render_cap_w_ && height <= render_cap_h_ && render_cap_w_ > 0 && render_cap_h_ > 0) {
    render_w_ = width;
    render_h_ = height;
    return true;
  }
  auto bucket128 = [](const int v) { return ((v + 127) / 128) * 128; };
  const int alloc_w = std::max(bucket128(width), render_cap_w_);
  const int alloc_h = std::max(bucket128(height), render_cap_h_);
  const size_t cap_hw = static_cast<size_t>(alloc_w) * static_cast<size_t>(alloc_h);
  if (!raw_rgb_buf_.try_reserve_discard(cap_hw * 3) ||
      !corrected_rgb_buf_.try_reserve_discard(cap_hw * 3) ||
      !alpha_buf_.try_reserve_discard(cap_hw) ||
      !depth_buf_.try_reserve_discard(cap_hw) ||
      !normal_buf_.try_reserve_discard(cap_hw * 3) ||
      !bg_rgb_buf_.try_reserve_discard(cap_hw * 3)) {
    raw_rgb_buf_.free();
    corrected_rgb_buf_.free();
    alpha_buf_.free();
    depth_buf_.free();
    normal_buf_.free();
    bg_rgb_buf_.free();
    render_cap_w_ = 0;
    render_cap_h_ = 0;
    render_w_ = 0;
    render_h_ = 0;
    return false;
  }
  raw_rgb_buf_.resize_discard(cap_hw * 3);
  corrected_rgb_buf_.resize_discard(cap_hw * 3);
  alpha_buf_.resize_discard(cap_hw);
  depth_buf_.resize_discard(cap_hw);
  normal_buf_.resize_discard(cap_hw * 3);
  bg_rgb_buf_.resize_discard(cap_hw * 3);
  render_cap_w_ = alloc_w;
  render_cap_h_ = alloc_h;
  render_w_ = width;
  render_h_ = height;
  return true;
}

bool CudaViewportRenderer::ensurePointCloudZBuffer(size_t hw) {
  if (d_pc_zbuffer_ && pc_zbuffer_pixels_ >= hw) {
    return true;
  }
  const size_t alloc_hw = std::max(hw, pc_zbuffer_pixels_ + pc_zbuffer_pixels_ / 4);
  if (d_pc_zbuffer_) {
    cudaFree(d_pc_zbuffer_);
    d_pc_zbuffer_ = nullptr;
    pc_zbuffer_pixels_ = 0;
  }
  const cudaError_t err = cudaMalloc(&d_pc_zbuffer_, alloc_hw * sizeof(unsigned long long));
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    d_pc_zbuffer_ = nullptr;
    return false;
  }
  pc_zbuffer_pixels_ = alloc_hw;
  return true;
}

bool CudaViewportRenderer::ensurePointCloudCache(
    std::span<const float> xyz,
    std::span<const uint8_t> rgb,
    size_t hw) {
  if (!ensurePointCloudZBuffer(hw)) {
    return false;
  }
  const size_t n_pts = xyz.size() / 3;
  if (n_pts == 0) {
    return true;
  }
  if (cached_pc_ptr_ == xyz.data() && cached_pc_count_ == n_pts &&
      cached_pc_means_cuda_.size() == n_pts * 3) {
    return true;
  }
  cached_pc_means_cuda_.upload(xyz.subspan(0, n_pts * 3), viewer_stream_);
  if (rgb.size() >= n_pts * 3) {
    cached_pc_colors_cuda_.upload(rgb.subspan(0, n_pts * 3), viewer_stream_);
  } else {
    cached_pc_colors_cuda_.clear();
  }
  cached_pc_ptr_ = xyz.data();
  cached_pc_count_ = n_pts;
  return true;
}

CameraFrameMeta CudaViewportRenderer::buildFrameMeta(
    const NavCamera& nav,
    const CameraEntry* locked_cam,
    int width,
    int height,
    const RenderSettings& settings) const {
  CameraFrameMeta cam{};
  cam.width = width;
  cam.height = height;

  if (settings.lens_mode == ViewportLensMode::MatchCamera && locked_cam != nullptr &&
      !nav.isGliding() && locked_cam->width > 0 && locked_cam->height > 0) {
    cam.model_id = (locked_cam->model_id == 1) ? uint8_t{1} : uint8_t{5};
    const float sx = static_cast<float>(width) / static_cast<float>(locked_cam->width);
    const float sy = static_cast<float>(height) / static_cast<float>(locked_cam->height);
    const float s = std::min(sx, sy);
    cam.fx = locked_cam->fx * s;
    cam.fy = locked_cam->fy * s;
    cam.cx = 0.5f * static_cast<float>(width) +
             (locked_cam->cx - 0.5f * static_cast<float>(locked_cam->width)) * s;
    cam.cy = 0.5f * static_cast<float>(height) +
             (locked_cam->cy - 0.5f * static_cast<float>(locked_cam->height)) * s;
    std::memcpy(cam.dist, locked_cam->dist, sizeof(cam.dist));
  } else if (settings.lens_mode == ViewportLensMode::Fisheye) {
    cam.model_id = 5;
    const float half_fov_rad =
        std::clamp(settings.fisheye_fov_deg, 60.0f, 220.0f) * 0.5f * 3.14159265f / 180.0f;
    const float half_dim = 0.5f * static_cast<float>(std::min(width, height));
    const float focal = half_dim / std::max(half_fov_rad, 0.25f);
    cam.fx = focal;
    cam.fy = focal;
    cam.cx = 0.5f * static_cast<float>(width);
    cam.cy = 0.5f * static_cast<float>(height);
  } else {
    cam.model_id = 1;
    const auto intr = nav.intrinsicsForSize(width, height);
    cam.fx = intr.fx;
    cam.fy = intr.fy;
    cam.cx = intr.cx;
    cam.cy = intr.cy;
  }

  const auto r = nav.worldToCameraMatrix3x3();
  const auto t = nav.worldToCameraTranslation();
  std::memcpy(cam.R_w2c, r.data(), sizeof(cam.R_w2c));
  std::memcpy(cam.t_w2c, t.data(), sizeof(cam.t_w2c));
  return cam;
}

bool CudaViewportRenderer::renderTrainer(
    ID3D11Device* d3d_device,
    CudaD3D11Texture& target,
    const Trainer& trainer,
    const NavCamera& nav,
    const CameraEntry* locked_cam,
    int width,
    int height,
    const RenderSettings& settings,
    std::string& error_out,
    bool prefer_snapshot,
    int* out_snapshot_iter) {
  if (out_snapshot_iter != nullptr) {
    *out_snapshot_iter = -1;
  }
  if (!viewer_stream_ && !initialize()) {
    error_out = "初始化 CUDA 视口流失败";
    return false;
  }
  if (width <= 0 || height <= 0) {
    return false;
  }
  if (!target.ensureSize(d3d_device, width, height)) {
    error_out = "分配 D3D11 视口纹理失败";
    return false;
  }
  const size_t hw = static_cast<size_t>(width) * static_cast<size_t>(height);
  if (settings.display_mode == DisplayMode::PointCloud) {
    if (!ensurePointCloudZBuffer(hw)) {
      error_out = "分配点云深度缓冲失败";
      return false;
    }
  } else {
    if (!ensureRenderBuffers(width, height)) {
      error_out = "显存不足，分配视口渲染缓冲失败";
      return false;
    }
  }

  bool ok = false;
  bool use_corrected_rgb = false;
  bool used_snapshot = false;
  int used_snap_iter = -1;
  gpu_timing_active_ = false;
  if (prefer_snapshot) {
    ViewerSnapshotScope snap_scope(&trainer, viewer_stream_);
    if (snap_scope.snapshot != nullptr && !snap_scope.snapshot->model.empty()) {
      used_snap_iter = snap_scope.snapshot->iter;
      if (ev_gpu_start_ && ev_gpu_end_) {
        gpu_timing_active_ = (cudaEventRecord(ev_gpu_start_, viewer_stream_) == cudaSuccess);
      }
      ok = enqueueSplatModelWork(
          target, snap_scope.snapshot->model, &snap_scope.snapshot->skybox, nullptr,
          nav, locked_cam, width, height, settings, use_corrected_rgb, error_out);
      used_snapshot = true;
    }
  }
  if (!used_snapshot) {
    ModelReadScope read_scope(&trainer, viewer_stream_);
    const GaussianModel& model = trainer.model();
    if (model.empty()) {
      error_out = "模型当前没有高斯点";
      return false;
    }
    if (ev_gpu_start_ && ev_gpu_end_) {
      gpu_timing_active_ = (cudaEventRecord(ev_gpu_start_, viewer_stream_) == cudaSuccess);
    }
    ok = enqueueSplatModelWork(
        target, model, &trainer.skybox(), &trainer,
        nav, locked_cam, width, height, settings, use_corrected_rgb, error_out);
  }
  if (!ok) {
    gpu_timing_active_ = false;
    return false;
  }
  if (!finalizeSplatToTarget(target, width, height, settings, use_corrected_rgb, error_out)) {
    return false;
  }
  if (out_snapshot_iter != nullptr && used_snapshot) {
    *out_snapshot_iter = used_snap_iter;
  }
  return true;
}

bool CudaViewportRenderer::renderStandaloneSplat(
    ID3D11Device* d3d_device,
    CudaD3D11Texture& target,
    const GaussianModel& splat,
    const SkyboxSH* skybox,
    const NavCamera& nav,
    const CameraEntry* locked_cam,
    int width,
    int height,
    const RenderSettings& settings,
    std::string& error_out) {
  if (!viewer_stream_ && !initialize()) {
    error_out = "初始化 CUDA 视口流失败";
    return false;
  }
  if (splat.empty()) {
    error_out = "Splat 模型为空";
    return false;
  }
  if (width <= 0 || height <= 0) {
    return false;
  }
  if (!target.ensureSize(d3d_device, width, height)) {
    error_out = "分配 D3D11 视口纹理失败";
    return false;
  }
  const size_t hw = static_cast<size_t>(width) * static_cast<size_t>(height);
  if (settings.display_mode == DisplayMode::PointCloud) {
    if (!ensurePointCloudZBuffer(hw)) {
      error_out = "分配点云深度缓冲失败";
      return false;
    }
  } else {
    if (!ensureRenderBuffers(width, height)) {
      error_out = "显存不足，分配视口渲染缓冲失败";
      return false;
    }
  }

  bool use_corrected_rgb = false;
  gpu_timing_active_ = false;
  if (ev_gpu_start_ && ev_gpu_end_) {
    gpu_timing_active_ = (cudaEventRecord(ev_gpu_start_, viewer_stream_) == cudaSuccess);
  }
  if (!enqueueSplatModelWork(
          target, splat, skybox, nullptr,
          nav, locked_cam, width, height, settings, use_corrected_rgb, error_out)) {
    gpu_timing_active_ = false;
    return false;
  }
  return finalizeSplatToTarget(target, width, height, settings, use_corrected_rgb, error_out);
}

bool CudaViewportRenderer::enqueueSplatModelWork(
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
    std::string& error_out) {
  use_corrected_rgb_out = false;
  if (width <= 0 || height <= 0) {
    return false;
  }

  if (settings.display_mode == DisplayMode::PointCloud) {
    const CameraFrameMeta cam = buildFrameMeta(nav, locked_cam, width, height, settings);
    const int proj_mode = (cam.model_id == 5) ? 1 : 0;

    uchar4* mapped = target.deviceStagingPtr();
    if (!mapped) {
      error_out = "D3D11 纹理暂存缓冲无效";
      return false;
    }

    cuda_kernels::launch_gaussian_point_cloud_splat(
        model.means.data(),
        model.sh0.data(),
        model.logit_opacities.data(),
        model.free_mask.empty() ? nullptr : model.free_mask.data(),
        static_cast<int>(model.count()),
        cam.R_w2c,
        cam.t_w2c,
        cam.fx,
        cam.fy,
        cam.cx,
        cam.cy,
        width,
        height,
        settings.point_radius,
        proj_mode,
        packBgRgba8(settings.bg_rgb),
        d_pc_zbuffer_,
        mapped,
        viewer_stream_);
    return true;
  }

  const CameraFrameMeta cam_meta = buildFrameMeta(nav, locked_cam, width, height, settings);
  const raster::CameraViewPod cam_pod = makeCameraViewPod(cam_meta, width, height);
  const raster::GaussianViewPod g_pod = makeGaussianViewPod(model, settings);

  const bool want_rgb = (settings.display_mode == DisplayMode::RGB);
  const bool want_app =
      want_rgb && trainer != nullptr && settings.apply_appearance &&
      trainer->appearance().config().enabled &&
      locked_cam != nullptr && !nav.isGliding() && locked_cam->index >= 0;
  const bool use_skybox =
      want_rgb && settings.show_skybox && skybox != nullptr && !skybox->locked_closed_black;
  if (use_skybox) {
    skybox->render_camera_bg(cam_meta, width, height, bg_rgb_buf_.data(), viewer_stream_);
  }

  raster::RasterForwardOut r_out{};
  switch (settings.display_mode) {
    case DisplayMode::Depth:
      r_out.expected_depth = depth_buf_.data();
      r_out.alpha = alpha_buf_.data();
      break;
    case DisplayMode::Normal:
      r_out.normal_cam = normal_buf_.data();
      r_out.alpha = alpha_buf_.data();
      break;
    case DisplayMode::Alpha:
      r_out.alpha = alpha_buf_.data();
      break;
    case DisplayMode::RGB:
    default:
      r_out.rgb = raw_rgb_buf_.data();
      if (want_app) {
        r_out.alpha = alpha_buf_.data();
        r_out.expected_depth = depth_buf_.data();
      }
      break;
  }
  r_out.bg_is_image = use_skybox;
  r_out.bg_rgb = use_skybox ? bg_rgb_buf_.data() : nullptr;
  r_out.bg_solid[0] = settings.bg_rgb[0];
  r_out.bg_solid[1] = settings.bg_rgb[1];
  r_out.bg_solid[2] = settings.bg_rgb[2];

  arena_.reset();
  if (!raster::rasterize_forward(
          cam_pod, g_pod, arena_.as_scratch_allocator(), r_out, nullptr, viewer_stream_)) {
    error_out = "3DGUT 光栅化失败";
    return false;
  }

  if (want_app) {
    const auto& app_cfg = trainer->appearance().config();
    AppearanceForwardInput app_in{};
    app_in.frame_idx = locked_cam->index;
    app_in.lens_idx = trainer->lens_index_for_camera(locked_cam->camera_id);
    app_in.iter = std::max(app_cfg.grid_start_iter, app_cfg.glare_start_iter);
    app_in.width = width;
    app_in.height = height;
    app_in.depth_min_m = app_cfg.d_min_light;
    app_in.depth_max_m = app_cfg.d_max_light;
    app_in.raw_rgb = raw_rgb_buf_.data();
    app_in.alpha = alpha_buf_.data();
    app_in.expected_depth = depth_buf_.data();
    app_in.bg_rgb = use_skybox ? bg_rgb_buf_.data() : nullptr;
    app_in.bg_is_image = use_skybox;
    app_in.bg_solid[0] = settings.bg_rgb[0];
    app_in.bg_solid[1] = settings.bg_rgb[1];
    app_in.bg_solid[2] = settings.bg_rgb[2];

    AppearanceForwardOutput app_out{};
    app_out.corrected_rgb = corrected_rgb_buf_.data();
    trainer->appearance().forward(app_in, app_out, viewer_stream_);
    use_corrected_rgb_out = true;
  }
  return true;
}

bool CudaViewportRenderer::finalizeSplatToTarget(
    CudaD3D11Texture& target,
    int width,
    int height,
    const RenderSettings& settings,
    bool use_corrected_rgb,
    std::string& error_out) {
  if (settings.display_mode != DisplayMode::PointCloud) {
    uchar4* mapped = target.deviceStagingPtr();
    if (!mapped) {
      error_out = "D3D11 纹理暂存缓冲无效";
      return false;
    }

    switch (settings.display_mode) {
      case DisplayMode::Depth:
        cuda_kernels::launch_depth_to_turbo_rgba8(
            depth_buf_.data(), alpha_buf_.data(), nullptr, mapped, width, height,
            settings.depth_near, settings.depth_far, true, 1, viewer_stream_);
        break;
      case DisplayMode::Normal:
        cuda_kernels::launch_normal_chw_to_rgba8(
            normal_buf_.data(), alpha_buf_.data(), nullptr, mapped, width, height,
            1, viewer_stream_);
        break;
      case DisplayMode::Alpha:
        cuda_kernels::launch_alpha_to_rgba8(
            alpha_buf_.data(), mapped, width, height, viewer_stream_);
        break;
      case DisplayMode::RGB:
      default:
        cuda_kernels::launch_rgb_chw_to_rgba8(
            use_corrected_rgb ? corrected_rgb_buf_.data() : raw_rgb_buf_.data(),
            mapped, width, height, viewer_stream_);
        break;
    }
  }

  if (gpu_timing_active_ && ev_gpu_end_) {
    (void)cudaEventRecord(ev_gpu_end_, viewer_stream_);
  }
  if (!target.uploadFromStaging(viewer_stream_)) {
    gpu_timing_active_ = false;
    error_out = "上传 D3D11 视口纹理失败";
    return false;
  }
  {
    const size_t last_used = arena_.used_bytes();
    arena_.reset();
    constexpr size_t kViewerArenaFloor = size_t{128} << 20;
    const size_t keep = std::max(kViewerArenaFloor, last_used);
    if (arena_.mapped_bytes() > std::max(kViewerArenaFloor, last_used * 2u)) {
      arena_.trim_excess(keep);
    }
  }
  if (gpu_timing_active_ && ev_gpu_start_ && ev_gpu_end_) {
    float elapsed_ms = 0.0f;
    if (cudaEventElapsedTime(&elapsed_ms, ev_gpu_start_, ev_gpu_end_) == cudaSuccess &&
        std::isfinite(elapsed_ms) && elapsed_ms >= 0.0f) {
      last_gpu_render_ms_ = static_cast<double>(elapsed_ms);
    }
  }
  gpu_timing_active_ = false;
  return true;
}

bool CudaViewportRenderer::renderPointCloud(
    ID3D11Device* d3d_device,
    CudaD3D11Texture& target,
    std::span<const float> xyz,
    std::span<const uint8_t> rgb,
    const NavCamera& nav,
    int width,
    int height,
    const RenderSettings& settings,
    std::string& error_out,
    const CameraEntry* locked_cam) {
  if (!viewer_stream_ && !initialize()) {
    error_out = "初始化 CUDA 视口流失败";
    return false;
  }
  if (width <= 0 || height <= 0 || xyz.empty()) {
    return false;
  }
  if (!target.ensureSize(d3d_device, width, height)) {
    error_out = "分配 D3D11 视口纹理失败";
    return false;
  }

  const size_t hw = static_cast<size_t>(width) * static_cast<size_t>(height);
  if (!ensurePointCloudCache(xyz, rgb, hw)) {
    error_out = "上传初始点云到 GPU 失败";
    return false;
  }

  const CameraFrameMeta cam = buildFrameMeta(nav, locked_cam, width, height, settings);
  const int proj_mode = (cam.model_id == 5) ? 1 : 0;

  uchar4* mapped = target.deviceStagingPtr();
  if (!mapped) {
    error_out = "D3D11 纹理暂存缓冲无效";
    return false;
  }

  gpu_timing_active_ = false;
  if (ev_gpu_start_ && ev_gpu_end_) {
    gpu_timing_active_ = (cudaEventRecord(ev_gpu_start_, viewer_stream_) == cudaSuccess);
  }

  cuda_kernels::launch_point_cloud_splat(
      cached_pc_means_cuda_.data(),
      cached_pc_colors_cuda_.empty() ? nullptr : cached_pc_colors_cuda_.data(),
      static_cast<int>(cached_pc_count_),
      cam.R_w2c,
      cam.t_w2c,
      cam.fx,
      cam.fy,
      cam.cx,
      cam.cy,
      width,
      height,
      settings.point_radius,
      proj_mode,
      packBgRgba8(settings.bg_rgb),
      d_pc_zbuffer_,
      mapped,
      viewer_stream_);

  if (gpu_timing_active_ && ev_gpu_end_) {
    (void)cudaEventRecord(ev_gpu_end_, viewer_stream_);
  }
  if (!target.uploadFromStaging(viewer_stream_)) {
    gpu_timing_active_ = false;
    error_out = "上传 D3D11 点云纹理失败";
    return false;
  }
  if (gpu_timing_active_ && ev_gpu_start_ && ev_gpu_end_) {
    float elapsed_ms = 0.0f;
    if (cudaEventElapsedTime(&elapsed_ms, ev_gpu_start_, ev_gpu_end_) == cudaSuccess &&
        std::isfinite(elapsed_ms) && elapsed_ms >= 0.0f) {
      last_gpu_render_ms_ = static_cast<double>(elapsed_ms);
    }
  }
  gpu_timing_active_ = false;
  return true;
}

bool CudaViewportRenderer::renderCameraCompare(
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
    bool use_flip_error) {
  if (!viewer_stream_ && !initialize()) {
    error_out = "初始化 CUDA 视口流失败";
    return false;
  }

  const bool need_gt = reload_gt || !out.valid ||
                       out.captured_uid != static_cast<int>(gt_cam.uid) ||
                       out.captured_resize_factor != cfg.resize_factor ||
                       out.captured_max_width != cfg.max_width;

  geosun::SupervisionChunkData cached_chunk{};
  bool has_cached_chunk = false;

  if (need_gt) {
    out.reset();
    const std::filesystem::path img_path = utf8_to_path(gt_cam.image_path);
    DecodedImageGpu decoded;
    if (!jpeg_decoder_.decode_file(
            img_path, cfg.resize_factor, cfg.max_width, decoded, error_out, viewer_stream_)) {
      return false;
    }
    if (decoded.width <= 0 || decoded.height <= 0) {
      error_out = "GT 图像尺寸无效";
      return false;
    }
    out.width = decoded.width;
    out.height = decoded.height;
    out.gt_chw_cuda = std::move(decoded.rgb_chw);
    out.captured_uid = static_cast<int>(gt_cam.uid);
    out.captured_resize_factor = cfg.resize_factor;
    out.captured_max_width = cfg.max_width;
    out.valid = true;

    if (gt_cam.pack_bytes > 0 && !supervision_pack_path.empty()) {
      std::ifstream pack_in(supervision_pack_path, std::ios::binary);
      std::string sup_err;
      if (pack_in.is_open() &&
          geosun::TryReadSupervisionChunk(
              pack_in, gt_cam.pack_offset, gt_cam.pack_bytes, cached_chunk, sup_err)) {
        has_cached_chunk = true;
        out.gt_depth_available =
            ((cached_chunk.channels & geosun::kPackChannelDepth) != 0) &&
            cached_chunk.sup_w > 0 && cached_chunk.sup_h > 0 && !cached_chunk.depth_u16.empty();
        out.gt_normal_available =
            ((cached_chunk.channels & geosun::kPackChannelNormal) != 0) &&
            cached_chunk.sup_w > 0 && cached_chunk.sup_h > 0 && !cached_chunk.normal_oct16.empty();
        if ((cached_chunk.channels & geosun::kPackChannelMask) != 0 &&
            !cached_chunk.mask_packed.empty()) {
          const auto mask_host = unpackAndResizeMask(cached_chunk, out.width, out.height);
          out.mask_band_hw_cuda.upload(mask_host, viewer_stream_);
          out.has_mask = true;
        }
      }
    }

    if (!out.tex_gt.ensureSize(d3d_device, out.width, out.height)) {
      error_out = "分配对比 GT 纹理失败";
      return false;
    }
    uchar4* gt_mapped = out.tex_gt.deviceStagingPtr();
    if (!gt_mapped) {
      error_out = "对比 GT 纹理暂存缓冲无效";
      return false;
    }
    cuda_kernels::launch_rgb_masked_to_rgba8(
        out.gt_chw_cuda.data(),
        out.has_mask ? out.mask_band_hw_cuda.data() : nullptr,
        gt_mapped,
        out.width,
        out.height,
        mask_show_mode,
        viewer_stream_);
    out.tex_gt.uploadFromStaging(viewer_stream_);
  }

  // Lazy-load GT depth and normal if requested and present in supervision.pack.
  const bool need_depth = want_gt_depth && !out.gt_depth_loaded;
  const bool need_normal = want_gt_normal && !out.gt_normal_loaded;
  if ((need_depth || need_normal) && gt_cam.pack_bytes > 0 && !supervision_pack_path.empty()) {
    if (!has_cached_chunk) {
      std::ifstream pack_in(supervision_pack_path, std::ios::binary);
      std::string sup_err;
      if (pack_in.is_open() &&
          geosun::TryReadSupervisionChunk(
              pack_in, gt_cam.pack_offset, gt_cam.pack_bytes, cached_chunk, sup_err)) {
        has_cached_chunk = true;
      }
    }
    if (has_cached_chunk) {
      const geosun::SupervisionChunkData& chunk = cached_chunk;
      const int src_w = chunk.sup_w;
      const int src_h = chunk.sup_h;
      const size_t hw = static_cast<size_t>(out.width) * static_cast<size_t>(out.height);

      if (need_depth) {
        out.gt_depth_loaded = true;
        if ((chunk.channels & geosun::kPackChannelDepth) != 0 &&
            src_w > 0 && src_h > 0 && !chunk.depth_u16.empty()) {
          std::vector<float> depth_host(hw, 0.0f);
          float d_min_obs = std::numeric_limits<float>::infinity();
          float d_max_obs = 0.0f;
          const float d_min = gt_cam.depth_min_m;
          const float d_span = std::max(0.0f, gt_cam.depth_max_m - gt_cam.depth_min_m);
          for (int y = 0; y < out.height; ++y) {
            const int sy = std::clamp((y * src_h) / out.height, 0, src_h - 1);
            for (int x = 0; x < out.width; ++x) {
              const int sx = std::clamp((x * src_w) / out.width, 0, src_w - 1);
              const uint16_t u16 = chunk.depth_u16[static_cast<size_t>(sy) * src_w + sx];
              if (u16 > 0) {
                const float u = static_cast<float>(u16) / 65535.0f;
                const float t = std::clamp((u - 0.02f) / 0.98f, 0.0f, 1.0f);
                const float d = d_min + t * d_span;
                depth_host[static_cast<size_t>(y) * out.width + x] = d;
                d_min_obs = std::min(d_min_obs, d);
                d_max_obs = std::max(d_max_obs, d);
              }
            }
          }
          if (std::isfinite(d_min_obs) && d_max_obs > d_min_obs) {
            out.gt_depth_min_m = d_min_obs;
            out.gt_depth_max_m = d_max_obs;
            out.depth_vis_near = std::max(0.1f, d_min_obs);
            out.depth_vis_far = std::max(out.depth_vis_near + 0.5f, d_max_obs);
            out.gt_depth_hw_cuda.upload(depth_host, viewer_stream_);
            out.has_gt_depth = true;
            out.has_gt_depth_metric = (d_span > 1e-4f);

            if (out.tex_gt_depth.ensureSize(d3d_device, out.width, out.height)) {
              uchar4* mapped = out.tex_gt_depth.deviceStagingPtr();
              if (mapped) {
                cuda_kernels::launch_depth_to_turbo_rgba8(
                    out.gt_depth_hw_cuda.data(), nullptr,
                    out.has_mask ? out.mask_band_hw_cuda.data() : nullptr,
                    mapped, out.width, out.height,
                    out.depth_vis_near, out.depth_vis_far, false, mask_show_mode, viewer_stream_);
                out.tex_gt_depth.uploadFromStaging(viewer_stream_);
              }
            }
          }
        }
      }

      if (need_normal) {
        out.gt_normal_loaded = true;
        if ((chunk.channels & geosun::kPackChannelNormal) != 0 &&
            src_w > 0 && src_h > 0 && !chunk.normal_oct16.empty()) {
          std::vector<float> normal_host(hw * 3, 0.0f);
          for (int y = 0; y < out.height; ++y) {
            const int sy = std::clamp((y * src_h) / out.height, 0, src_h - 1);
            for (int x = 0; x < out.width; ++x) {
              const int sx = std::clamp((x * src_w) / out.width, 0, src_w - 1);
              float nx = 0.0f, ny = 0.0f, nz = 0.0f;
              geosun::DecodeOct16Normal(
                  chunk.normal_oct16[static_cast<size_t>(sy) * src_w + sx], nx, ny, nz);
              const size_t dst = static_cast<size_t>(y) * out.width + x;
              normal_host[dst] = nx;
              normal_host[hw + dst] = ny;
              normal_host[2 * hw + dst] = nz;
            }
          }
          out.gt_normal_chw_cuda.upload(normal_host, viewer_stream_);
          out.has_gt_normal = true;
          if (out.tex_gt_normal.ensureSize(d3d_device, out.width, out.height)) {
            uchar4* mapped = out.tex_gt_normal.deviceStagingPtr();
            if (mapped) {
              cuda_kernels::launch_normal_chw_to_rgba8(
                  out.gt_normal_chw_cuda.data(), nullptr,
                  out.has_mask ? out.mask_band_hw_cuda.data() : nullptr,
                  mapped, out.width, out.height, mask_show_mode, viewer_stream_);
              out.tex_gt_normal.uploadFromStaging(viewer_stream_);
            }
          }
        }
      }
    } else {
      if (need_depth) out.gt_depth_loaded = true;
      if (need_normal) out.gt_normal_loaded = true;
    }
  }

  const size_t hw = static_cast<size_t>(out.width) * static_cast<size_t>(out.height);
  if (!ensureRenderBuffers(out.width, out.height) ||
      !out.render_chw_cuda.try_reserve_discard(hw * 3) ||
      !out.depth_hw_cuda.try_reserve_discard(hw) ||
      !out.normal_chw_cuda.try_reserve_discard(hw * 3) ||
      !out.alpha_hw_cuda.try_reserve_discard(hw)) {
    error_out = "显存不足，分配对比渲染缓冲失败";
    return false;
  }
  out.render_chw_cuda.resize_discard(hw * 3);
  out.depth_hw_cuda.resize_discard(hw);
  out.normal_chw_cuda.resize_discard(hw * 3);
  out.alpha_hw_cuda.resize_discard(hw);

  const float* final_rgb = raw_rgb_buf_.data();
  bool has_model = false;
  {
    ModelReadScope read_scope(trainer, viewer_stream_);
    const GaussianModel* model_ptr = trainer ? &trainer->model() : standalone_splat;
    const SkyboxSH* skybox_ptr = trainer ? &trainer->skybox() : standalone_skybox;
    if (model_ptr != nullptr && !model_ptr->empty()) {
      has_model = true;
      const bool use_skybox = settings.show_skybox && skybox_ptr != nullptr && !skybox_ptr->locked_closed_black;
      if (use_skybox) {
        skybox_ptr->render_camera_bg(gt_cam, out.width, out.height, bg_rgb_buf_.data(), viewer_stream_);
      }

      const raster::CameraViewPod cam_pod = makeCameraViewPod(gt_cam, out.width, out.height);
      const raster::GaussianViewPod g_pod = makeGaussianViewPod(*model_ptr, settings);

      raster::RasterForwardOut r_out{};
      r_out.rgb = raw_rgb_buf_.data();
      r_out.alpha = out.alpha_hw_cuda.data();
      r_out.expected_depth = out.depth_hw_cuda.data();
      r_out.normal_cam = out.normal_chw_cuda.data();
      r_out.bg_is_image = use_skybox;
      r_out.bg_rgb = use_skybox ? bg_rgb_buf_.data() : nullptr;
      r_out.bg_solid[0] = settings.bg_rgb[0];
      r_out.bg_solid[1] = settings.bg_rgb[1];
      r_out.bg_solid[2] = settings.bg_rgb[2];

      arena_.reset();
      if (!raster::rasterize_forward(
              cam_pod, g_pod, arena_.as_scratch_allocator(), r_out, nullptr, viewer_stream_)) {
        error_out = "对比视图 3DGUT 光栅化失败";
        return false;
      }

      if (trainer && settings.apply_appearance && trainer->appearance().config().enabled && frame_idx >= 0) {
        AppearanceForwardInput app_in{};
        app_in.frame_idx = frame_idx;
        app_in.lens_idx = trainer->lens_index_for_camera(gt_cam.camera_id);
        app_in.iter = current_iter;
        app_in.width = out.width;
        app_in.height = out.height;
        app_in.depth_min_m = trainer->appearance().config().d_min_light;
        app_in.depth_max_m = trainer->appearance().config().d_max_light;
        app_in.raw_rgb = raw_rgb_buf_.data();
        app_in.alpha = out.alpha_hw_cuda.data();
        app_in.expected_depth = out.depth_hw_cuda.data();
        app_in.bg_rgb = use_skybox ? bg_rgb_buf_.data() : nullptr;
        app_in.bg_is_image = use_skybox;
        app_in.bg_solid[0] = settings.bg_rgb[0];
        app_in.bg_solid[1] = settings.bg_rgb[1];
        app_in.bg_solid[2] = settings.bg_rgb[2];

        AppearanceForwardOutput app_out{};
        app_out.corrected_rgb = out.render_chw_cuda.data();
        trainer->appearance().forward(app_in, app_out, viewer_stream_);
        final_rgb = out.render_chw_cuda.data();
      } else {
        GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
            out.render_chw_cuda.data(), raw_rgb_buf_.data(),
            hw * 3 * sizeof(float), cudaMemcpyDeviceToDevice, viewer_stream_));
      }
    }
  }

  if (!has_model) {
    out.has_render = false;
    cudaStreamSynchronize(viewer_stream_);
    return true;
  }

  out.has_render = true;

  out.captured_use_mask = out.has_mask && cfg.use_mask;

  float ssim_unused = 0.0f;
  evaluator_.compute_image_metrics(
      out.width, out.height, final_rgb, out.gt_chw_cuda.data(),
      out.has_mask ? out.mask_band_hw_cuda.data() : nullptr,
      out.captured_use_mask,
      out.psnr, ssim_unused, out.mae_l1, viewer_stream_);

  const float vis_near = out.has_gt_depth ? out.depth_vis_near : settings.depth_near;
  const float vis_far = out.has_gt_depth ? out.depth_vis_far : settings.depth_far;

  if (!reapplyMaskOverlay(d3d_device, out, mask_show_mode, error_gain, vis_near, vis_far, error_out, use_flip_error)) {
    return false;
  }
  return true;
}

bool CudaViewportRenderer::reapplyMaskOverlay(
    ID3D11Device* d3d_device,
    CompareCapture& cap,
    int mask_show_mode,
    float error_gain,
    float depth_near,
    float depth_far,
    std::string& error_out,
    bool use_flip_error) {
  if (!cap.valid || cap.width <= 0 || cap.height <= 0) {
    return false;
  }
  (void)error_out;
  const uint8_t* mask_ptr = cap.has_mask ? cap.mask_band_hw_cuda.data() : nullptr;

  if (!cap.gt_chw_cuda.empty() && cap.tex_gt.ensureSize(d3d_device, cap.width, cap.height)) {
    uchar4* m = cap.tex_gt.deviceStagingPtr();
    if (m) {
      cuda_kernels::launch_rgb_masked_to_rgba8(
          cap.gt_chw_cuda.data(), mask_ptr, m, cap.width, cap.height, mask_show_mode, viewer_stream_);
      cap.tex_gt.uploadFromStaging(viewer_stream_);
    }
  }

  if (cap.has_gt_depth && !cap.gt_depth_hw_cuda.empty() &&
      cap.tex_gt_depth.ensureSize(d3d_device, cap.width, cap.height)) {
    uchar4* m = cap.tex_gt_depth.deviceStagingPtr();
    if (m) {
      cuda_kernels::launch_depth_to_turbo_rgba8(
          cap.gt_depth_hw_cuda.data(), nullptr, mask_ptr, m, cap.width, cap.height,
          depth_near, depth_far, false, mask_show_mode, viewer_stream_);
      cap.tex_gt_depth.uploadFromStaging(viewer_stream_);
    }
  }

  if (cap.has_gt_normal && !cap.gt_normal_chw_cuda.empty() &&
      cap.tex_gt_normal.ensureSize(d3d_device, cap.width, cap.height)) {
    uchar4* m = cap.tex_gt_normal.deviceStagingPtr();
    if (m) {
      cuda_kernels::launch_normal_chw_to_rgba8(
          cap.gt_normal_chw_cuda.data(), nullptr, mask_ptr, m, cap.width, cap.height,
          mask_show_mode, viewer_stream_);
      cap.tex_gt_normal.uploadFromStaging(viewer_stream_);
    }
  }

  if (cap.has_render && !cap.render_chw_cuda.empty()) {
    if (cap.tex_render.ensureSize(d3d_device, cap.width, cap.height)) {
      uchar4* m = cap.tex_render.deviceStagingPtr();
      if (m) {
        cuda_kernels::launch_rgb_masked_to_rgba8(
            cap.render_chw_cuda.data(), mask_ptr, m, cap.width, cap.height,
            mask_show_mode, viewer_stream_);
        cap.tex_render.uploadFromStaging(viewer_stream_);
      }
    }
    if (!cap.depth_hw_cuda.empty() && cap.tex_depth.ensureSize(d3d_device, cap.width, cap.height)) {
      uchar4* m = cap.tex_depth.deviceStagingPtr();
      if (m) {
        cuda_kernels::launch_depth_to_turbo_rgba8(
            cap.depth_hw_cuda.data(), cap.alpha_hw_cuda.data(), mask_ptr, m,
            cap.width, cap.height, depth_near, depth_far, true, mask_show_mode, viewer_stream_);
        cap.tex_depth.uploadFromStaging(viewer_stream_);
      }
    }
    if (!cap.normal_chw_cuda.empty() && cap.tex_normal.ensureSize(d3d_device, cap.width, cap.height)) {
      uchar4* m = cap.tex_normal.deviceStagingPtr();
      if (m) {
        cuda_kernels::launch_normal_chw_to_rgba8(
            cap.normal_chw_cuda.data(), cap.alpha_hw_cuda.data(), mask_ptr, m,
            cap.width, cap.height, mask_show_mode, viewer_stream_);
        cap.tex_normal.uploadFromStaging(viewer_stream_);
      }
    }
    if (cap.tex_error.ensureSize(d3d_device, cap.width, cap.height)) {
      uchar4* m = cap.tex_error.deviceStagingPtr();
      if (m) {
        if (use_flip_error) {
          const FlipMetrics fm = compute_ldr_flip(
              cap.width, cap.height, cap.render_chw_cuda.data(), cap.gt_chw_cuda.data(),
              mask_ptr, cap.captured_use_mask, kDefaultFlipPpd, arena_, viewer_stream_, m, mask_show_mode);
          cap.flip_mean = fm.flip_mean;
          cap.flip_p95 = fm.flip_p95;
          cap.has_flip = fm.has_flip;
        } else {
          cuda_kernels::launch_error_heatmap_rgba8(
              cap.render_chw_cuda.data(), cap.gt_chw_cuda.data(), mask_ptr, m,
              cap.width, cap.height, error_gain, mask_show_mode, viewer_stream_);
        }
        cap.tex_error.uploadFromStaging(viewer_stream_);
      }
    }
  }

  if (const cudaError_t err = cudaStreamSynchronize(viewer_stream_); err != cudaSuccess) {
    error_out = cudaGetErrorString(err);
    return false;
  }
  return true;
}

bool CudaViewportRenderer::recomputeErrorHeatmap(
    ID3D11Device* d3d_device,
    CompareCapture& cap,
    float error_gain,
    int mask_show_mode,
    std::string& error_out,
    bool use_flip_error) {
  if (!cap.valid || !cap.has_render || cap.render_chw_cuda.empty() || cap.gt_chw_cuda.empty()) {
    return false;
  }
  if (!cap.tex_error.ensureSize(d3d_device, cap.width, cap.height)) {
    error_out = "分配误差热图纹理失败";
    return false;
  }
  uchar4* m = cap.tex_error.deviceStagingPtr();
  if (!m) {
    error_out = "误差热图纹理暂存缓冲无效";
    return false;
  }
  const uint8_t* mask_ptr = cap.has_mask ? cap.mask_band_hw_cuda.data() : nullptr;
  if (use_flip_error) {
    const FlipMetrics fm = compute_ldr_flip(
        cap.width, cap.height,
        cap.render_chw_cuda.data(), cap.gt_chw_cuda.data(),
        mask_ptr, cap.captured_use_mask, kDefaultFlipPpd, arena_, viewer_stream_, m, mask_show_mode);
    cap.flip_mean = fm.flip_mean;
    cap.flip_p95 = fm.flip_p95;
    cap.has_flip = fm.has_flip;
  } else {
    cuda_kernels::launch_error_heatmap_rgba8(
        cap.render_chw_cuda.data(),
        cap.gt_chw_cuda.data(),
        mask_ptr,
        m,
        cap.width,
        cap.height,
        error_gain,
        mask_show_mode,
        viewer_stream_);
  }
  if (!cap.tex_error.uploadFromStaging(viewer_stream_)) {
    return false;
  }
  if (const cudaError_t err = cudaStreamSynchronize(viewer_stream_); err != cudaSuccess) {
    error_out = cudaGetErrorString(err);
    return false;
  }
  return true;
}

}  // namespace geosun::splat::gui
