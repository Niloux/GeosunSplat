/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "app/training_session.hpp"
#include "gui/cuda_renderer.hpp"
#include "gui/nav_camera.hpp"

#include <d3d11.h>

#include <filesystem>
#include <string>
#include <vector>

namespace geosun::splat::gui {

class ViewportBridge {
 public:
  void syncFromSession(const app::TrainingSession& session);
  void clearCameras() noexcept { cameras_.clear(); }
  void syncRenderSettingsFromConfig(
      const TrainConfig& cfg,
      bool locked_closed_black,
      RenderSettings& settings) const;
  void frameLoadedContent(
      app::TrainingSession& session,
      NavCamera& nav,
      RenderSettings& settings) const;
  void reframeContent(app::TrainingSession& session, NavCamera& nav,
                      cudaStream_t read_stream = nullptr) const;
  bool usesStandaloneWorldUp(const app::TrainingSession& session) const noexcept;
  glm::vec3 standaloneWorldUp() const noexcept { return standalone_world_up_; }
  void setStandaloneWorldUp(const glm::vec3& up, NavCamera& nav);
  void resetStandaloneWorldUp(NavCamera& nav);

  bool renderViewport(
      app::TrainingSession& session,
      CudaViewportRenderer& renderer,
      ID3D11Device* d3d_device,
      CudaD3D11Texture& target,
      const NavCamera& nav,
      int width,
      int height,
      const RenderSettings& settings,
      std::string& error_out,
      bool prefer_snapshot = false,
      int* out_snapshot_iter = nullptr) const;

  bool saveScreenshotPng(
      const CudaD3D11Texture& tex,
      const std::filesystem::path& path,
      std::string& error_out) const;

  const std::vector<CameraEntry>& cameras() const noexcept { return cameras_; }

 private:
  static constexpr glm::vec3 kDefaultStandaloneWorldUp{0.0f, 0.0f, 1.0f};
  std::vector<CameraEntry> cameras_;
  glm::vec3 standalone_world_up_ = kDefaultStandaloneWorldUp;
};

}  // namespace geosun::splat::gui
