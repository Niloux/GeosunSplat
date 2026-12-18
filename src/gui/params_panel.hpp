/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "gui/cuda_renderer.hpp"
#include "model/train_config.hpp"

#include <functional>
#include <vector>

namespace geosun::splat::app {
struct RunPersistenceOptions;
struct ScenePolicySummary;
class TrainingSession;
}

namespace geosun::splat::gui {

struct CameraEntry;
class NavCamera;
class ViewportBridge;

enum class LabParamPage : int {
  RunData = 0,
  Supervision = 1,
  Appearance = 2,
  DensityRoi = 3,
  LossOptim = 4,
  Viewport = 5,
  Count = 6,
};

struct ParamsPanelCallbacks {
  std::function<void()> on_load_json;
  std::function<void()> on_save_json;
  std::function<void()> on_pick_output_dir;
  std::function<void(const std::filesystem::path&)> on_output_dir_edited;
  std::function<void()> on_open_output_dir;
  std::function<void()> on_open_run_settings;
  std::function<void()> on_camera_split_changed;
  std::function<void()> on_reset_defaults;
};

class ParamsPanel {
 public:
  static void rescaleSchedule(TrainConfig& cfg, int old_iters, int new_iters);
  static void rescaleScheduleFrom(TrainConfig& cfg, const TrainConfig& base, int new_iters);
  static void restoreLinkedSchedule(TrainConfig& cfg, const TrainConfig& defaults);

  int countModifiedOnPage(
      LabParamPage page,
      const TrainConfig& cfg,
      const TrainConfig& defaults,
      const app::RunPersistenceOptions* run_persistence = nullptr) const;
  int countTotalModified(
      const TrainConfig& cfg,
      const TrainConfig& defaults,
      const app::RunPersistenceOptions* run_persistence = nullptr) const;
  bool isSearchOrDiffActive() const noexcept { return search_buf_[0] != '\0' || only_modified_; }
  void clearSearchAndDiff() noexcept {
    search_buf_[0] = '\0';
    only_modified_ = false;
  }

  // Draws the active Lab Inspector short page (or cross-page search/diff aggregate)
  bool drawLabInspectorPage(
      LabParamPage page,
      TrainConfig& cfg,
      const TrainConfig& defaults,
      const app::ScenePolicySummary& policy_summary,
      app::RunPersistenceOptions& run_persistence,
      bool has_holdout_resume_ckpt,
      RenderSettings& render_settings,
      NavCamera& nav,
      ViewportBridge& viewport_bridge,
      app::TrainingSession& session,
      const std::vector<CameraEntry>& cams,
      bool lock_training_params,
      bool needs_dataset_reload,
      bool locked_closed_black,
      bool has_splats,
      bool has_initial_point_cloud,
      bool has_skybox,
      bool has_appearance,
      bool has_cropbox,
      bool& show_gizmo,
      bool& show_hud,
      bool& pause_viewport_during_training,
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
      bool& pause_viewport_during_training,
      float dpi_scale,
      bool& nav_dirty_out,
      bool hide_outliner_overlays = false);

  void requestSearchFocus() noexcept { focus_search_requested_ = true; }

 private:
  char search_buf_[128]{};
  bool only_modified_ = false;
  bool focus_search_requested_ = false;
  bool link_schedule_to_iterations_ = true;
  bool iter_drag_active_ = false;
  TrainConfig iter_drag_base_{};
  std::filesystem::path cached_out_dir_path_;
  bool cached_out_dir_exists_ = false;
  double cached_out_dir_check_sec_ = -10.0;
};

}  // namespace geosun::splat::gui
