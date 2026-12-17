/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/viewport_bridge.hpp"

#include "base/log.hpp"
#include "base/platform.hpp"
#include "io/scene_policy.hpp"

#include <glm/glm.hpp>

#include <algorithm>
#include <cmath>
#include <shared_mutex>
#include <vector>

namespace geosun::splat::gui {

namespace {

struct SplatSampleDownload {
  std::vector<float> means;
  std::vector<uint8_t> free_mask;
  std::vector<float> opacities;
  size_t count = 0;
};

SplatSampleDownload downloadSplatForFraming(const GaussianModel& splat, cudaStream_t stream = nullptr) {
  SplatSampleDownload out{};
  if (splat.empty() || splat.means.empty()) return out;
  out.count = splat.count();
  splat.means.download(out.means, stream);
  if (!splat.free_mask.empty()) {
    splat.free_mask.download(out.free_mask, stream);
  }
  if (!splat.logit_opacities.empty()) {
    splat.logit_opacities.download(out.opacities, stream);
  }
  return out;
}

void frameDownloadedSplat(const SplatSampleDownload& dl, NavCamera& nav) {
  const size_t n = dl.count;
  if (n == 0 || dl.means.size() < n * 3) return;
  const size_t step = std::max<size_t>(1, n / 4096);
  const bool has_free = (dl.free_mask.size() >= n);
  const bool has_opac = (dl.opacities.size() >= n);

  auto collect_samples = [&](bool filter_low_opacity,
                             std::vector<float>& xs,
                             std::vector<float>& ys,
                             std::vector<float>& zs,
                             glm::vec3& raw_min,
                             glm::vec3& raw_max) {
    xs.clear();
    ys.clear();
    zs.clear();
    raw_min = glm::vec3(1e30f);
    raw_max = glm::vec3(-1e30f);
    for (size_t i = 0; i < n; i += step) {
      if (has_free && dl.free_mask[i] != 0) continue;
      if (filter_low_opacity && has_opac && dl.opacities[i] < -3.5f) continue;
      const float x = dl.means[i * 3 + 0];
      const float y = dl.means[i * 3 + 1];
      const float z = dl.means[i * 3 + 2];
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
      xs.push_back(x);
      ys.push_back(y);
      zs.push_back(z);
      const glm::vec3 p(x, y, z);
      raw_min = glm::min(raw_min, p);
      raw_max = glm::max(raw_max, p);
    }
  };

  std::vector<float> xs, ys, zs;
  const size_t est = (n + step - 1) / step;
  xs.reserve(est);
  ys.reserve(est);
  zs.reserve(est);

  glm::vec3 raw_min(1e30f);
  glm::vec3 raw_max(-1e30f);
  collect_samples(true, xs, ys, zs, raw_min, raw_max);
  if (xs.size() < 32 && has_opac) {
    std::vector<float> fb_xs, fb_ys, fb_zs;
    glm::vec3 fb_min(1e30f), fb_max(-1e30f);
    collect_samples(false, fb_xs, fb_ys, fb_zs, fb_min, fb_max);
    if (fb_xs.size() > xs.size()) {
      xs.swap(fb_xs);
      ys.swap(fb_ys);
      zs.swap(fb_zs);
      raw_min = fb_min;
      raw_max = fb_max;
    }
  }
  if (xs.empty()) return;

  glm::vec3 min_pt = raw_min;
  glm::vec3 max_pt = raw_max;
  if (xs.size() >= 25) {
    const size_t lo_idx = (xs.size() * 2) / 25;
    const size_t hi_idx = xs.size() - 1 - lo_idx;
    auto pct = [&](std::vector<float>& v, size_t k) {
      std::nth_element(v.begin(), v.begin() + k, v.end());
      return v[k];
    };
    const glm::vec3 p_min(pct(xs, lo_idx), pct(ys, lo_idx), pct(zs, lo_idx));
    const glm::vec3 p_max(pct(xs, hi_idx), pct(ys, hi_idx), pct(zs, hi_idx));
    if (glm::length(p_max - p_min) >= 1e-3f) {
      min_pt = p_min;
      max_pt = p_max;
    }
  }
  nav.frameBounds(min_pt, max_pt);
}

void frameSplatModel(const GaussianModel& splat, NavCamera& nav, cudaStream_t stream = nullptr) {
  frameDownloadedSplat(downloadSplatForFraming(splat, stream), nav);
}

struct OwnedCudaStream {
  cudaStream_t handle = nullptr;
  ~OwnedCudaStream() {
    if (handle != nullptr) {
      (void)cudaStreamSynchronize(handle);
      (void)cudaStreamDestroy(handle);
    }
  }
};

}  // namespace

void ViewportBridge::syncFromSession(const app::TrainingSession& session) {
  cameras_.clear();
  const auto& frames = session.frames();
  const auto& cfg = session.config();
  const std::vector<uint8_t> is_eval =
      compute_eval_split_mask(frames, cfg.test_every, cfg.eval_all);
  cameras_.reserve(frames.size());
  for (size_t i = 0; i < frames.size(); ++i) {
    const auto& f = frames[i];
    cameras_.push_back(NavCamera::fromFrameMeta(f, static_cast<int>(i), is_eval[i] != 0u));
  }
}

void ViewportBridge::syncRenderSettingsFromConfig(
    const TrainConfig& cfg,
    bool locked_closed_black,
    RenderSettings& settings) const {
  settings.show_skybox = cfg.use_skybox && !locked_closed_black;
  settings.enable_sb = (cfg.sb_lobes > 0);
  settings.apply_appearance = cfg.use_exposure_correction;
}

bool ViewportBridge::usesStandaloneWorldUp(const app::TrainingSession& session) const noexcept {
  return cameras_.empty() && session.hasStandaloneFile() && session.hasRenderableContent();
}

void ViewportBridge::setStandaloneWorldUp(const glm::vec3& up, NavCamera& nav) {
  if (standalone_world_up_ == up) return;
  standalone_world_up_ = up;
  nav.setWorldUp(up);
}

void ViewportBridge::resetStandaloneWorldUp(NavCamera& nav) {
  setStandaloneWorldUp(kDefaultStandaloneWorldUp, nav);
}

void ViewportBridge::frameLoadedContent(
    app::TrainingSession& session,
    NavCamera& nav,
    RenderSettings& settings) const {
  if (!session.hasSplats() && session.hasPointCloud()) {
    settings.display_mode = DisplayMode::PointCloud;
  } else {
    settings.display_mode = DisplayMode::RGB;
  }
  reframeContent(session, nav);
}

void ViewportBridge::reframeContent(
    app::TrainingSession& session, NavCamera& nav, cudaStream_t read_stream) const {
  if (!cameras_.empty()) {
    nav.setWorldUpFromCameras(cameras_);
  } else if (usesStandaloneWorldUp(session)) {
    nav.setWorldUp(standalone_world_up_);
  } else {
    nav.resetWorldUp();
  }

  std::shared_lock<std::shared_mutex> lock(session.modelMutex());
  if (const auto* splat = session.standaloneSplatPtr(); splat != nullptr && !splat->empty()) {
    frameSplatModel(*splat, nav, read_stream);
  } else if (const auto* trainer = session.trainerPtr()) {
    OwnedCudaStream owned_stream{};
    cudaStream_t dl_stream = read_stream;
    if (dl_stream == nullptr) {
      if (cudaStreamCreateWithFlags(&owned_stream.handle, cudaStreamNonBlocking) == cudaSuccess) {
        dl_stream = owned_stream.handle;
      } else {
        (void)cudaGetLastError();
      }
    }
    SplatSampleDownload dl{};
    bool framed_from_snap = false;
    {
      int snap_slot = -1;
      if (const auto* snap = trainer->acquire_viewer_snapshot(snap_slot);
          snap != nullptr && !snap->model.empty()) {
        try {
          dl = downloadSplatForFraming(snap->model, dl_stream);
          framed_from_snap = (dl.count > 0);
        } catch (...) {
          trainer->release_viewer_snapshot(snap_slot, dl_stream);
          throw;
        }
        trainer->release_viewer_snapshot(snap_slot, dl_stream);
      }
    }
    if (!framed_from_snap) {
      trainer->prepare_viewer_read();
      std::shared_lock<std::shared_mutex> access_lock;
      try {
        access_lock = std::shared_lock<std::shared_mutex>(trainer->model_access_mutex());
      } catch (...) {
        trainer->cancel_viewer_wait();
        throw;
      }
      trainer->notify_viewer_acquired();
      if (!trainer->model().empty()) {
        trainer->begin_model_read(dl_stream);
        try {
          dl = downloadSplatForFraming(trainer->model(), dl_stream);
        } catch (...) {
          trainer->end_model_read(dl_stream);
          throw;
        }
        trainer->end_model_read(dl_stream);
      }
      access_lock.unlock();
    }
    if (dl.count > 0) {
      frameDownloadedSplat(dl, nav);
    } else if (!session.initialPointsXyz().empty()) {
      nav.framePointCloud(session.initialPointsXyz());
    } else {
      nav.frameCameras(cameras_);
    }
  } else if (!session.initialPointsXyz().empty()) {
    nav.framePointCloud(session.initialPointsXyz());
  } else {
    nav.frameCameras(cameras_);
  }

  nav.markDirty();
}

bool ViewportBridge::renderViewport(
    app::TrainingSession& session,
    CudaViewportRenderer& renderer,
    ID3D11Device* d3d_device,
    CudaD3D11Texture& target,
    const NavCamera& nav,
    int width,
    int height,
    const RenderSettings& settings,
    std::string& error_out,
    bool prefer_snapshot,
    int* out_snapshot_iter) const {
  if (out_snapshot_iter != nullptr) {
    *out_snapshot_iter = -1;
  }
  const CameraEntry* locked_cam = nullptr;
  const int cam_idx = nav.lockedCameraIndex();
  if (cam_idx >= 0 && cam_idx < static_cast<int>(cameras_.size())) {
    locked_cam = &cameras_[cam_idx];
  }

  const auto& xyz = session.initialPointsXyz();
  const auto& rgb = session.initialPointsRgb();
  const bool has_initial_pc = !xyz.empty();
  const bool want_initial_pc =
      (settings.display_mode == DisplayMode::PointCloud) &&
      has_initial_pc &&
      (settings.point_cloud_source == PointCloudSource::Initial || !session.hasSplats());
  if (want_initial_pc) {
    return renderer.renderPointCloud(
        d3d_device, target, xyz, rgb, nav, width, height, settings, error_out, locked_cam);
  }

  std::shared_lock<std::shared_mutex> lock(session.modelMutex());
  if (const auto* trainer = session.trainerPtr()) {
    const bool ok = renderer.renderTrainer(
        d3d_device, target, *trainer, nav, locked_cam, width, height, settings, error_out,
        prefer_snapshot, out_snapshot_iter);
    if (!ok && has_initial_pc) {
      if (out_snapshot_iter != nullptr) {
        *out_snapshot_iter = -1;
      }
      return renderer.renderPointCloud(
          d3d_device, target, xyz, rgb, nav, width, height, settings, error_out, locked_cam);
    }
    return ok;
  }

  if (const auto* splat = session.standaloneSplatPtr(); splat != nullptr && !splat->empty()) {
    return renderer.renderStandaloneSplat(
        d3d_device, target, *splat, session.standaloneSkyboxPtr(),
        nav, locked_cam, width, height, settings, error_out);
  }

  if (has_initial_pc) {
    return renderer.renderPointCloud(
        d3d_device, target, xyz, rgb, nav, width, height, settings, error_out, locked_cam);
  }
  return false;
}

bool ViewportBridge::saveScreenshotPng(
    const CudaD3D11Texture& tex,
    const std::filesystem::path& path,
    std::string& error_out) const {
  if (path.empty()) {
    error_out = "截图保存路径为空";
    return false;
  }
  std::vector<uint8_t> rgba;
  int w = 0, h = 0;
  if (!tex.readbackRgba8(rgba, w, h) || w <= 0 || h <= 0) {
    error_out = "当前视口没有可保存的画面";
    return false;
  }
  if (auto st = save_rgba8_png(path, rgba.data(), w, h); !st) {
    error_out = st.error();
    return false;
  }
  log::info("Saved screenshot {}x{} to {}", w, h, path_to_utf8(path));
  return true;
}

}  // namespace geosun::splat::gui
