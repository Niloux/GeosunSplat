/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/app_context.hpp"

#include "app/run_artifacts.hpp"
#include "base/platform.hpp"
#include "gui/start_train_modal.hpp"
#include "io/checkpoint_io.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <format>

namespace geosun::splat::gui {

namespace {

std::string lowerAsciiExt(const std::filesystem::path& p) {
  std::string ext = path_to_utf8(p.extension());
  for (char& c : ext) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return ext;
}

bool isSupportedStandaloneFile(const std::filesystem::path& p) {
  const std::string ext = lowerAsciiExt(p);
  return ext == ".ply" || ext == ".sog" || ext == ".gsckpt" || ext == ".resume";
}

}  // namespace

bool GuiAppContext::needsReplaceConfirm() const noexcept {
  return session.hasUnexportedResult() && !session.isLoading() &&
         !session.isTraining() && !session.isExporting() && !session.isEvaluating();
}

void GuiAppContext::queueReplaceAction(PendingSceneAction action) {
  pending_scene_action = std::move(action);
  pending_scene_action.active = true;
  show_replace_confirm_modal = true;
}

void GuiAppContext::executePendingSceneAction() {
  if (!pending_scene_action.active) return;
  PendingSceneAction act = std::move(pending_scene_action);
  pending_scene_action = {};
  if (!act.config_path.empty()) {
    openConfig(act.config_path);
  }
  if (!act.dataset_path.empty()) {
    openDataset(act.dataset_path, act.auto_load_config, true);
  } else if (!act.file_path.empty()) {
    openFile(act.file_path, true);
  }
}

void GuiAppContext::invalidatePlotCache() {
  plot_src_count = 0;
  plot_last_iter = 0.0f;
  plot_last_refresh_sec = -10.0;
  plot_iters.clear();
  plot_loss_raw.clear();
  plot_loss_ema.clear();
  plot_photo.clear();
  plot_depth.clear();
  plot_normal.clear();
  plot_distortion.clear();
  plot_reg.clear();
  plot_splats_m.clear();
  plot_photo_ema.clear();
  plot_depth_ema.clear();
  plot_normal_ema.clear();
  plot_distortion_ema.clear();
  plot_reg_ema.clear();
}

void GuiAppContext::clearViewportStateOnSceneReset() {
  viewport_bridge.clearCameras();
  viewport_tex.reset();
  compare_panel.resetResources();
  renderer.invalidatePointCloudCache();
  params_panel.clearSearchAndDiff();
  nav.clearLockedCamera();
  last_render_w = 0;
  last_render_h = 0;
  last_render_ms = 0.0;
  last_viewer_gpu_ms = 0.0;
  last_full_render_ms = 0.0;
  interact_render_ema_ms = 0.0;
  last_snapshot_request_sec = -10.0;
  last_viewport_err_sec = -10.0;
  last_rendered_snapshot_iter = -1;
  invalidatePlotCache();
  nav_render_pending = false;
  training_render_pending = false;
  main_tab = 0;
  zen_mode = false;
  output_dir_confirmed_for_scene = false;
  resume_ckpt_path.clear();
  resume_ckpt_info.reset();
  pre_resume_config_backup.reset();
}

void GuiAppContext::syncCameraSplitFromConfig() {
  session.refreshCameraCounts();
  if (session.valCameraCount() == 0) {
    outliner_only_val = false;
  }
  viewport_bridge.syncFromSession(session);
  compare_panel.markDirty();
}

void GuiAppContext::openDataset(const std::filesystem::path& dir, bool auto_load_config, bool skip_confirm) {
  if (dir.empty()) return;
  if (!skip_confirm && needsReplaceConfirm()) {
    queueReplaceAction(PendingSceneAction{
        .active = true,
        .dataset_path = dir,
        .auto_load_config = auto_load_config,
    });
    return;
  }
  std::string err;
  if (!session.startLoadDatasetAsync(dir, err, auto_load_config)) {
    banner_error = err;
  } else {
    banner_error.clear();
    last_dataset_had_explicit_config = !auto_load_config;
    clearViewportStateOnSceneReset();
    viewport_bridge.syncRenderSettingsFromConfig(
        session.config(), session.lockedClosedBlack(), render_settings);
  }
}

void GuiAppContext::openConfig(const std::filesystem::path& file) {
  if (file.empty()) return;
  if (session.isTraining() || session.isLoading() || session.isEvaluating()) {
    banner_error = "请先停止训练、取消评估或等待加载完成后再加载配置文件";
    return;
  }
  std::string err;
  if (session.loadConfigJson(file, err)) {
    banner_error.clear();
    if (!session.config().eval_all) {
      run_persistence.enable_eval = true;
    }
    viewport_bridge.syncRenderSettingsFromConfig(
        session.config(), session.lockedClosedBlack(), render_settings);
    syncCameraSplitFromConfig();
    nav.markDirty();
    showToast("已加载配置: " + path_to_utf8(file.filename()), ImGui::GetTime(), ToastLevel::Info);
  } else {
    banner_error = err;
  }
}

void GuiAppContext::openFile(const std::filesystem::path& file, bool skip_confirm) {
  if (file.empty()) return;
  if (!isSupportedStandaloneFile(file)) {
    banner_error = "不支持的文件格式（仅支持 .ply / .sog / .gsckpt / .resume）";
    return;
  }
  if (!skip_confirm && needsReplaceConfirm()) {
    queueReplaceAction(PendingSceneAction{
        .active = true,
        .file_path = file,
    });
    return;
  }
  std::string err;
  if (!session.startLoadStandaloneFileAsync(file, err)) {
    banner_error = err;
  } else {
    banner_error.clear();
    clearViewportStateOnSceneReset();
  }
}

bool GuiAppContext::setResumeCheckpoint(
    const std::filesystem::path& ckpt_path, std::string& error_out) {
  if (ckpt_path.empty()) {
    error_out = "检查点路径为空";
    return false;
  }
  auto info_res = peek_checkpoint_info(ckpt_path);
  if (!info_res) {
    error_out = "无法读取检查点: " + info_res.error();
    return false;
  }
  const TrainConfig before_cfg = session.config();
  if (auto st = session.restoreConfigFromCheckpointHeader(*info_res); !st) {
    error_out = st.error();
    return false;
  }
  if (!pre_resume_config_backup.has_value()) {
    pre_resume_config_backup = before_cfg;
  }
  resume_ckpt_path = ckpt_path;
  resume_ckpt_info = *info_res;
  viewport_bridge.syncRenderSettingsFromConfig(
      session.config(), session.lockedClosedBlack(), render_settings);
  syncCameraSplitFromConfig();
  nav.markDirty();
  return true;
}

void GuiAppContext::clearResumeCheckpoint(bool restore_prior_config) {
  if (restore_prior_config && pre_resume_config_backup.has_value()) {
    session.config() = *pre_resume_config_backup;
    viewport_bridge.syncRenderSettingsFromConfig(
        session.config(), session.lockedClosedBlack(), render_settings);
    syncCameraSplitFromConfig();
    nav.markDirty();
  }
  resume_ckpt_path.clear();
  resume_ckpt_info.reset();
  pre_resume_config_backup.reset();
}

bool GuiAppContext::requestStartTraining() {
  if (session.isLoading() || session.isTraining() || session.isExporting() || session.isEvaluating()) {
    return false;
  }
  if (!isDatasetScene()) {
    banner_error = "请先打开数据集后再开始训练";
    return false;
  }
  std::filesystem::path target_dir = session.outputPath();
  if (target_dir.empty() && !session.dataPath().empty()) {
    target_dir = session.dataPath() / "output";
  }

  const auto insp = app::inspect_output_dir(target_dir);
  bool resume_valid = true;
  if (!resume_ckpt_path.empty()) {
    if (!resume_ckpt_info.has_value() ||
        session.config().iterations <= resume_ckpt_info->iteration) {
      resume_valid = false;
    }
  }

  if (output_dir_confirmed_for_scene && !target_dir.empty() && !insp.has_any_artifacts && resume_valid) {
    app::TrainingLaunchOptions launch{
        .output_dir = target_dir,
        .persistence = run_persistence,
        .resume_checkpoint_path = resume_ckpt_path,
        .append_log = false,
        .clean_existing_before_start = false,
    };
    std::string err;
    if (!launchTraining(launch, err)) {
      banner_error = err;
      return false;
    }
    return true;
  }

  open_start_train_modal(*this, false, resume_ckpt_path);
  return false;
}

bool GuiAppContext::launchTraining(const app::TrainingLaunchOptions& launch, std::string& error_out) {
  if (!session.startTraining(launch, error_out)) {
    banner_error = error_out;
    return false;
  }
  banner_error.clear();
  output_dir_confirmed_for_scene = true;
  resume_ckpt_path.clear();
  resume_ckpt_info.reset();
  pre_resume_config_backup.reset();
  viewport_bridge.syncFromSession(session);
  viewport_bridge.syncRenderSettingsFromConfig(
      session.config(), session.lockedClosedBlack(), render_settings);
  compare_panel.resetResources();
  last_render_ms = 0.0;
  last_viewer_gpu_ms = 0.0;
  last_full_render_ms = 0.0;
  interact_render_ema_ms = 0.0;
  last_snapshot_request_sec = -10.0;
  last_viewport_err_sec = -10.0;
  last_rendered_snapshot_iter = -1;
  invalidatePlotCache();
  if (render_settings.display_mode == DisplayMode::PointCloud) {
    render_settings.display_mode = DisplayMode::RGB;
  }
  nav.markDirty();
  return true;
}

bool GuiAppContext::startTraining() {
  return requestStartTraining();
}

bool GuiAppContext::resetTraining() {
  std::string err;
  if (!session.resetTraining(err)) {
    banner_error = err;
    return false;
  }
  banner_error.clear();
  resume_ckpt_path.clear();
  resume_ckpt_info.reset();
  pre_resume_config_backup.reset();
  viewport_bridge.syncFromSession(session);
  viewport_bridge.syncRenderSettingsFromConfig(
      session.config(), session.lockedClosedBlack(), render_settings);
  compare_panel.resetResources();
  last_render_ms = 0.0;
  last_viewer_gpu_ms = 0.0;
  last_full_render_ms = 0.0;
  interact_render_ema_ms = 0.0;
  last_snapshot_request_sec = -10.0;
  last_viewport_err_sec = -10.0;
  last_rendered_snapshot_iter = -1;
  invalidatePlotCache();
  if (!session.dataPath().empty()) {
    viewport_bridge.frameLoadedContent(session, nav, render_settings);
  }
  return true;
}

void GuiAppContext::setUiScale(float multiplier) {
  const float clamped = std::clamp(multiplier, kUiScalePresets.front(), kUiScalePresets.back());
  if (std::abs(clamped - ui_scale_multiplier) < 1e-3f) return;
  ui_scale_multiplier = clamped;
  const int pct = static_cast<int>(std::lround(ui_scale_multiplier * 100.0f));
  showToast(std::format("界面缩放已切换至 {}%", pct), ImGui::GetTime(), ToastLevel::Info);
}

void GuiAppContext::stepUiScale(int delta) {
  int nearest = 0;
  float best_dist = 1e9f;
  for (int i = 0; i < static_cast<int>(kUiScalePresets.size()); ++i) {
    const float d = std::abs(kUiScalePresets[static_cast<size_t>(i)] - ui_scale_multiplier);
    if (d < best_dist) {
      best_dist = d;
      nearest = i;
    }
  }
  const int next = std::clamp(nearest + delta, 0, static_cast<int>(kUiScalePresets.size()) - 1);
  setUiScale(kUiScalePresets[static_cast<size_t>(next)]);
}

void GuiAppContext::resetUiScale() {
  setUiScale(1.0f);
}

void GuiAppContext::cycleUiScale() {
  int nearest = 0;
  float best_dist = 1e9f;
  for (int i = 0; i < static_cast<int>(kUiScalePresets.size()); ++i) {
    const float d = std::abs(kUiScalePresets[static_cast<size_t>(i)] - ui_scale_multiplier);
    if (d < best_dist) {
      best_dist = d;
      nearest = i;
    }
  }
  const int next = (nearest + 1) % static_cast<int>(kUiScalePresets.size());
  setUiScale(kUiScalePresets[static_cast<size_t>(next)]);
}

void GuiAppContext::showToast(
    const std::string& message,
    double now_sec,
    ToastLevel level,
    const std::filesystem::path& action_dir) {
  if (message.empty()) return;
  const double duration = (level == ToastLevel::Error) ? 7.5 : (action_dir.empty() ? 4.5 : 6.5);
  toasts.push_back(ToastItem{
      .id = next_toast_id++,
      .message = message,
      .level = level,
      .created_sec = now_sec,
      .expire_sec = now_sec + duration,
      .action_dir = action_dir,
  });
  if (toasts.size() > 4) {
    toasts.erase(toasts.begin());
  }
}

}  // namespace geosun::splat::gui
