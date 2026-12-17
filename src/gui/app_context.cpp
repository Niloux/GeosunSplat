/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/app_context.hpp"

#include "base/platform.hpp"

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

bool confirmReplaceUnexportedIfNeeded(const GuiAppContext& ctx) {
  if (!ctx.session.hasUnexportedResult() || ctx.session.isLoading() ||
      ctx.session.isTraining() || ctx.session.isExporting()) {
    return true;
  }
  const int ans = MessageBoxW(
      ctx.host.hwnd(),
      L"当前训练结果尚未导出，确定要打开新内容并放弃当前结果吗？",
      L"确认替换当前结果",
      MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2);
  return ans == IDYES;
}

}  // namespace

bool GuiAppContext::confirmReplaceUnexported() const {
  return confirmReplaceUnexportedIfNeeded(*this);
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
  plot_last_refresh_sec = -10.0;
  nav_render_pending = false;
  training_render_pending = false;
  main_tab = 0;
  zen_mode = false;
}

void GuiAppContext::syncCameraSplitFromConfig() {
  session.refreshCameraCounts();
  viewport_bridge.syncFromSession(session);
  compare_panel.markDirty();
}

void GuiAppContext::openDataset(const std::filesystem::path& dir, bool auto_load_config, bool skip_confirm) {
  if (dir.empty()) return;
  if (!skip_confirm && !confirmReplaceUnexportedIfNeeded(*this)) return;
  std::string err;
  if (!session.startLoadDatasetAsync(dir, err, auto_load_config)) {
    banner_error = err;
  } else {
    banner_error.clear();
    clearViewportStateOnSceneReset();
    viewport_bridge.syncRenderSettingsFromConfig(
        session.config(), session.lockedClosedBlack(), render_settings);
  }
}

void GuiAppContext::openConfig(const std::filesystem::path& file) {
  if (file.empty()) return;
  if (session.isTraining() || session.isLoading()) {
    banner_error = "请先停止训练或等待加载完成后再加载配置文件";
    return;
  }
  std::string err;
  if (session.loadConfigJson(file, err)) {
    banner_error.clear();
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
  if (!skip_confirm && !confirmReplaceUnexportedIfNeeded(*this)) return;
  std::string err;
  if (!session.startLoadStandaloneFileAsync(file, err)) {
    banner_error = err;
  } else {
    banner_error.clear();
    clearViewportStateOnSceneReset();
  }
}

bool GuiAppContext::startTraining() {
  std::string err;
  if (!session.startTraining(err)) {
    banner_error = err;
    return false;
  }
  banner_error.clear();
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
  plot_last_refresh_sec = -10.0;
  if (render_settings.display_mode == DisplayMode::PointCloud) {
    render_settings.display_mode = DisplayMode::RGB;
  }
  nav.markDirty();
  return true;
}

bool GuiAppContext::resetTraining() {
  std::string err;
  if (!session.resetTraining(err)) {
    banner_error = err;
    return false;
  }
  banner_error.clear();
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
  plot_last_refresh_sec = -10.0;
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
