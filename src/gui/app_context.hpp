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
  app::TrainingStats stats{};
  app::ExportStatus export_status{};
  app::LoadingStatus loading_status{};

  bool sidebar_open = true;
  float sidebar_width = 340.0f;
  float sidebar_anim = 1.0f;
  int sidebar_tab = 0;  // 0 = Training Params, 1 = Viewport & Scene

  bool log_drawer_open = false;
  float log_drawer_height = 180.0f;
  int log_filter_level = 0;  // 0 = All, 1 = Warn, 2 = Error
  char log_search[128]{};
  bool log_auto_scroll = true;
  float last_log_scroll_y = 0.0f;
  size_t last_seen_log_count = 0;
  bool has_unread_warn = false;
  bool has_unread_err = false;

  bool show_gizmo = true;
  bool show_hud = true;
  bool show_shortcuts_modal = false;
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
  double last_full_render_ms = 0.0;
  bool training_render_pending = false;
  bool pause_viewport_during_training = false;
  double last_train_viewport_render_sec = -10.0;
  app::SessionState prev_session_state = app::SessionState::Idle;
  size_t loss_plot_src_count = 0;
  float loss_plot_last_iter = 0.0f;
  std::vector<float> loss_plot_iters;
  std::vector<float> loss_plot_vals;
  std::vector<float> loss_plot_ema;
  double vram_used_gb = 0.0;
  double vram_total_gb = 0.0;
  double last_vram_poll_sec = -10.0;
  char cam_filter[128]{};

  std::string banner_error;
  std::string export_toast;
  ToastLevel toast_level = ToastLevel::Success;
  double export_toast_expire_sec = 0.0;
  bool prev_export_active = false;
  std::string last_window_title;

  void openDataset(const std::filesystem::path& dir, bool auto_load_config = true);
  void openConfig(const std::filesystem::path& file);
  void openFile(const std::filesystem::path& file);
  bool startTraining();
  bool resetTraining();
  void showToast(const std::string& message, double now_sec, ToastLevel level = ToastLevel::Success);
};

}  // namespace geosun::splat::gui
