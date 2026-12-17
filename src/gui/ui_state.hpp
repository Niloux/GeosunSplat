/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace geosun::splat::gui {

struct RecentEntry {
  std::string path;
  bool is_dataset = false;
};

struct UiState {
  int win_width = 1520;
  int win_height = 960;
  bool win_maximized = false;

  float left_outliner_width = 232.0f;
  float studio_inspector_width = 292.0f;
  float lab_inspector_width = 338.0f;
  float bottom_dock_height = 196.0f;
  int bottom_dock_tab = 0;   // 0 = Curves, 1 = Perf, 2 = Logs
  int lab_param_page = 0;    // 0..5 vertical icon rail tab
  float ui_scale_multiplier = 1.0f;  // 0.90f / 1.00f / 1.15f

  bool show_frustums = true;
  bool show_cropbox = true;
  bool show_gizmo = true;
  bool show_hud = true;

  std::vector<RecentEntry> recent;
};

UiState loadUiState();
void saveUiState(const UiState& state);
void pushRecent(UiState& state, const std::filesystem::path& path, bool is_dataset);

}  // namespace geosun::splat::gui
