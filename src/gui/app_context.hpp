/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "app/run_artifacts.hpp"
#include "app/training_session.hpp"
#include "io/checkpoint_io.hpp"
#include "gui/cuda_renderer.hpp"
#include "gui/d3d11_host.hpp"
#include "gui/image_compare.hpp"
#include "gui/nav_camera.hpp"
#include "gui/params_panel.hpp"
#include "gui/telemetry_math.hpp"
#include "gui/theme.hpp"
#include "gui/ui_state.hpp"
#include "gui/viewport_bridge.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace geosun::splat::gui {

inline constexpr std::array<float, 6> kUiScalePresets = {
    0.85f, 1.00f, 1.15f, 1.25f, 1.40f, 1.50f};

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
  bool bottom_dock_open = false;
  float left_outliner_width = 252.0f;
  float studio_inspector_width = 332.0f;
  float lab_inspector_width = 380.0f;
  float bottom_dock_height = 220.0f;

  float left_anim = 0.0f;
  float right_anim = 0.0f;
  float bottom_anim = 0.0f;
  float viewport_overlay_alpha = 1.0f;

  int bottom_dock_tab = 0;  // 0 = Multi-Curve, 1 = Perf, 2 = Logs
  int lab_param_page = 0;   // 0..5 vertical icon rail

  // Outliner filters
  bool outliner_only_val = false;
  char outliner_cam_search[128]{};

  // Multi-curve sub-loss series toggles (default off for clean Total view)
  bool plot_sub_photo = false;
  bool plot_sub_depth = false;
  bool plot_sub_normal = false;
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
  bool show_reset_confirm_modal = false;
  bool show_close_confirm_modal = false;
  bool show_replace_confirm_modal = false;
  bool closing_after_stop = false;
  bool confirmed_close = false;
  bool gizmo_click_captured = false;

  // Run Persistence & Checkpoint Resume State
  app::RunPersistenceOptions run_persistence{};
  bool last_dataset_had_explicit_config = false;
  bool output_dir_confirmed_for_scene = false;
  std::filesystem::path resume_ckpt_path;
  std::optional<CheckpointHeaderInfo> resume_ckpt_info;
  std::optional<TrainConfig> pre_resume_config_backup;

  struct PendingSceneAction {
    bool active = false;
    std::filesystem::path config_path;
    std::filesystem::path dataset_path;
    std::filesystem::path file_path;
    bool auto_load_config = true;
  } pending_scene_action{};

  struct StartTrainModalState {
    bool open_requested = false;
    bool was_open = false;
    bool settings_only = false;
    bool conflict_attached_resume = false;
    app::RunPersistenceOptions persistence_backup{};
    std::filesystem::path resume_path_backup;
    std::optional<CheckpointHeaderInfo> resume_info_backup;
    std::optional<TrainConfig> pre_resume_config_backup_snap;
    std::optional<TrainConfig> config_backup;
    char output_dir_buf[1024]{};
    std::filesystem::path inspected_dir;
    app::OutputDirInspection inspection{};
    int conflict_action = 0;  // 0 = NewTimestampSubdir, 1 = ResumeExistingCkpt, 2 = Overwrite
    std::filesystem::path preview_timestamp_dir;
    std::string inline_error;
  } start_train_modal{};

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
  std::vector<float> plot_photo_ema;
  std::vector<float> plot_depth_ema;
  std::vector<float> plot_normal_ema;
  std::vector<float> plot_distortion_ema;
  std::vector<float> plot_reg_ema;

  double vram_used_gb = 0.0;
  double vram_total_gb = 0.0;
  telemetry::VramBreakdown vram_breakdown{};
  app::TrainingPerfSnapshot perf_snapshot{};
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

  bool hasHoldoutResumeCheckpoint() const noexcept {
    return !resume_ckpt_path.empty() && resume_ckpt_info.has_value() &&
           !resume_ckpt_info->config.eval_all;
  }

  bool needsReplaceConfirm() const noexcept;
  void queueReplaceAction(PendingSceneAction action);
  void executePendingSceneAction();
  void openDataset(const std::filesystem::path& dir, bool auto_load_config = true, bool skip_confirm = false);
  void openConfig(const std::filesystem::path& file);
  void openFile(const std::filesystem::path& file, bool skip_confirm = false);
  bool setResumeCheckpoint(const std::filesystem::path& ckpt_path, std::string& error_out);
  void clearResumeCheckpoint(bool restore_prior_config = true);
  bool requestStartTraining();
  bool launchTraining(const app::TrainingLaunchOptions& launch, std::string& error_out);
  bool startTraining();
  bool resetTraining();
  void invalidatePlotCache();
  void clearViewportStateOnSceneReset();
  void syncCameraSplitFromConfig();
  void setUiScale(float multiplier);
  void stepUiScale(int delta);
  void resetUiScale();
  void cycleUiScale();
  void showToast(
      const std::string& message,
      double now_sec,
      ToastLevel level = ToastLevel::Success,
      const std::filesystem::path& action_dir = {});
};

}  // namespace geosun::splat::gui
