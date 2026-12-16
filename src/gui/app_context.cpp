/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/app_context.hpp"

namespace geosun::splat::gui {

void GuiAppContext::openDataset(const std::filesystem::path& dir, bool auto_load_config) {
  if (dir.empty()) return;
  std::string err;
  if (!session.startLoadDatasetAsync(dir, err, auto_load_config)) {
    banner_error = err;
  } else {
    banner_error.clear();
    viewport_bridge.syncRenderSettingsFromConfig(
        session.config(), session.lockedClosedBlack(), render_settings);
  }
}

void GuiAppContext::openConfig(const std::filesystem::path& file) {
  if (file.empty()) return;
  std::string err;
  if (session.loadConfigJson(file, err)) {
    banner_error.clear();
    viewport_bridge.syncRenderSettingsFromConfig(
        session.config(), session.lockedClosedBlack(), render_settings);
    nav.markDirty();
  } else {
    banner_error = err;
  }
}

void GuiAppContext::openFile(const std::filesystem::path& file) {
  if (file.empty()) return;
  std::string err;
  if (!session.startLoadStandaloneFileAsync(file, err)) {
    banner_error = err;
  } else {
    banner_error.clear();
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
  if (!session.dataPath().empty()) {
    viewport_bridge.frameLoadedContent(session, nav, render_settings);
  }
  compare_panel.resetResources();
  return true;
}

void GuiAppContext::showToast(const std::string& message, double now_sec, ToastLevel level) {
  export_toast = message;
  toast_level = level;
  export_toast_expire_sec = now_sec + 6.0;
}

}  // namespace geosun::splat::gui
