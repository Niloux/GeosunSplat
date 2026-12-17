/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "app/training_session.hpp"
#include "gui/cuda_renderer.hpp"
#include "gui/d3d11_host.hpp"
#include "gui/image_compare.hpp"
#include "gui/nav_camera.hpp"
#include "gui/params_panel.hpp"
#include "gui/theme.hpp"
#include "gui/ui_state.hpp"
#include "gui/viewport_bridge.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace geosun::splat::gui {

enum class ToastLevel {
  Info,
  Success,
  Warning,
  Error,
};

struct ToastItem {
  uint64_t id = 0;
  std::string message;
  ToastLevel level = ToastLevel::Info;
  double created_sec = 0.0;
  double expire_sec = 0.0;
  std::filesystem::path action_dir;
};

struct GuiAppContext {
  app::TrainingSession& session;
  ViewportBridge& viewport_bridge;
  D3D11Host& host;
  CudaViewportRenderer& renderer;
  CudaD3D11Texture& viewport_tex;
  NavCamera& nav;
  RenderSettings& render_settings;
  UiState& ui_state;
  const theme::Fonts& fonts;
  ParamsPanel& params_panel;
  ImageComparePanel& compare_panel;
  const std::string& gpu_label;

  float frame_dt = 1.0f / 60.0f;
  float dpi_scale = 1.0f;
  float ui_scale_multiplier = 1.0f;
  app::TrainingStats stats{};
  app::ExportStatus export_status{};
  app::LoadingStatus loading_status{};

  // Dual-Mode Progressive & Zen Layout State
  bool lab_mode = false;
  bool zen_mode = false;
  bool inspector_open = true;
  float left_outliner_width = 232.0f;
  float studio_inspector_width = 292.0f;
  float lab_inspector_width = 338.0f;
  float bottom_dock_height = 196.0f;

  float left_anim = 0.0f;
  float right_anim = 0.0f;
  float bottom_anim = 0.0f;
  float viewport_overlay_alpha = 1.0f;

  int bottom_dock_tab = 0;  // 0 = Multi-Curve, 1 = Perf, 2 = Logs
  int lab_param_page = 0;   // 0..5 vertical icon rail

  // Outliner filters
  bool outliner_only_val = false;
  char outliner_cam_search[128]{};

  // Multi-curve sub-loss series toggles
  bool plot_sub_photo = false;
  bool plot_sub_depth = true;
  bool plot_sub_normal = true;
  bool plot_sub_distortion = false;
  bool plot_sub_reg = false;
  int plot_eval_metric = 0;  // 0 = PSNR, 1 = FLIP, 2 = LPIPS, 3 = DISTS

  // Log tab state (merged in bottom telemetry dock)
  int log_filter_level = 0;  // 0 = All, 1 = Warn, 2 = Error
  char log_search[128]{};
  bool log_auto_scroll = true;
  float last_log_scroll_y = 0.0f;
  uint64_t last_seen_log_total = 0;
  bool has_unread_warn = false;
  bool has_unread_err = false;

  // Overlays & Modals
  bool show_gizmo = true;
  bool show_hud = true;
  bool show_shortcuts_modal = false;
  bool show_command_palette = false;
  bool gizmo_click_captured = false;

  struct ExportModalState {
    bool open_requested = false;
    int format_idx = 0;  // 0 = PLY, 1 = SOG
    bool strip_sb = true;
    bool include_background = true;
    char path_buf[1024]{};
    std::string inline_error;
  } export_modal{};

  int main_tab = 0;  // 0 = 3D Viewport, 1 = Image Compare
  int prev_main_tab = 0;
  int last_render_w = 0;
  int last_render_h = 0;
  double last_render_ms = 0.0;
  double last_viewer_gpu_ms = 0.0;
  double last_full_render_ms = 0.0;
  double interact_render_ema_ms = 0.0;
  bool nav_render_pending = false;
  bool training_render_pending = false;
  bool pause_viewport_during_training = false;
  double last_viewport_render_sec = -10.0;
  double last_train_viewport_render_sec = -10.0;
  double last_snapshot_request_sec = -10.0;
  double last_viewport_err_sec = -10.0;
  int last_rendered_snapshot_iter = -1;
  app::SessionState prev_session_state = app::SessionState::Idle;

  // Downsampled plot caches
  size_t plot_src_count = 0;
  float plot_last_iter = 0.0f;
  double plot_last_refresh_sec = -10.0;
  std::vector<float> plot_iters;
  std::vector<float> plot_loss_raw;
  std::vector<float> plot_loss_ema;
  std::vector<float> plot_photo;
  std::vector<float> plot_depth;
  std::vector<float> plot_normal;
  std::vector<float> plot_distortion;
  std::vector<float> plot_reg;
  std::vector<float> plot_splats_m;

  double vram_used_gb = 0.0;
  double vram_total_gb = 0.0;
  double last_vram_poll_sec = -10.0;
  char cam_filter[128]{};

  std::string banner_error;
  std::vector<ToastItem> toasts;
  uint64_t next_toast_id = 1;
  bool prev_export_active = false;
  std::string last_window_title;

  bool hasLoadedScene() const noexcept {
    return !session.dataPath().empty() || session.hasStandaloneFile() ||
           session.hasRenderableContent() || loading_status.active;
  }

  bool isDatasetScene() const noexcept {
    return !session.dataPath().empty() || session.hasTrainer();
  }

  bool confirmReplaceUnexported() const;
  void openDataset(const std::filesystem::path& dir, bool auto_load_config = true, bool skip_confirm = false);
  void openConfig(const std::filesystem::path& file);
  void openFile(const std::filesystem::path& file, bool skip_confirm = false);
  bool startTraining();
  bool resetTraining();
  void clearViewportStateOnSceneReset();
  void syncCameraSplitFromConfig();
  void cycleUiScale();
  void showToast(
      const std::string& message,
      double now_sec,
      ToastLevel level = ToastLevel::Success,
      const std::filesystem::path& action_dir = {});
};

}  // namespace geosun::splat::gui
