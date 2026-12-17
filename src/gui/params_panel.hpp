/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "gui/cuda_renderer.hpp"
#include "model/train_config.hpp"

#include <functional>
#include <vector>

namespace geosun::splat::app {
class TrainingSession;
}

namespace geosun::splat::gui {

struct CameraEntry;
class NavCamera;
class ViewportBridge;

struct ParamsPanelCallbacks {
  std::function<void()> on_load_json;
  std::function<void()> on_save_json;
};

class ParamsPanel {
 public:
  void drawTrainingParams(
      TrainConfig& cfg,
      const TrainConfig& defaults,
      RenderSettings& render_settings,
      bool lock_training_params,
      bool needs_dataset_reload,
      bool locked_closed_black,
      float dpi_scale,
      const ParamsPanelCallbacks& callbacks,
      bool& nav_dirty_out);

  bool drawViewportParams(
      RenderSettings& render_settings,
      NavCamera& nav,
      ViewportBridge& viewport_bridge,
      app::TrainingSession& session,
      const std::vector<CameraEntry>& cams,
      bool has_splats,
      bool has_initial_point_cloud,
      bool has_skybox,
      bool has_appearance,
      bool has_cropbox,
      bool& show_gizmo,
      bool& show_hud,
      float dpi_scale,
      bool& nav_dirty_out);

  void requestSearchFocus() noexcept { focus_search_requested_ = true; }

 private:
  char search_buf_[128]{};
  char cam_search_buf_[128]{};
  bool only_modified_ = false;
  bool focus_search_requested_ = false;
  bool link_schedule_to_iterations_ = true;
};

}  // namespace geosun::splat::gui
