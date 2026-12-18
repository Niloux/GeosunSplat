/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/ui_state.hpp"

#include "base/log.hpp"
#include "base/platform.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <iterator>
#include <string>
#include <system_error>

namespace geosun::splat::gui {
namespace {

constexpr size_t kMaxRecentEntries = 6;

std::filesystem::path portableUiStatePath() {
  const auto exe_dir = executable_dir();
  if (exe_dir.empty()) return {};
  return exe_dir / "ui_state.json";
}

std::filesystem::path appDataUiStatePath() {
  if (const auto local_app_data = env_value("LOCALAPPDATA");
      local_app_data && !local_app_data->empty()) {
    return utf8_to_path(*local_app_data) / "GeosunSplat" / "ui_state.json";
  }
  return {};
}

std::filesystem::path resolveLoadUiStatePath() {
  std::error_code ec;
  if (const auto portable = portableUiStatePath();
      !portable.empty() && std::filesystem::is_regular_file(portable, ec)) {
    return portable;
  }
  if (const auto fallback = appDataUiStatePath();
      !fallback.empty() && std::filesystem::is_regular_file(fallback, ec)) {
    return fallback;
  }
  return {};
}

bool equalsCaseInsensitive(const std::string& a, const std::string& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(a[i])) !=
        std::tolower(static_cast<unsigned char>(b[i]))) {
      return false;
    }
  }
  return true;
}

}  // namespace

UiState parseUiStateJson(std::string_view json_text) {
  UiState state;
  try {
    if (json_text.empty()) return state;
    const auto j = nlohmann::json::parse(json_text.begin(), json_text.end(), nullptr, false);
    if (j.is_discarded() || !j.is_object()) return state;

    if (j.contains("win_width") && j["win_width"].is_number_integer())
      state.win_width = std::clamp(j["win_width"].get<int>(), 800, 7680);
    if (j.contains("win_height") && j["win_height"].is_number_integer())
      state.win_height = std::clamp(j["win_height"].get<int>(), 540, 4320);
    if (j.contains("win_maximized") && j["win_maximized"].is_boolean())
      state.win_maximized = j["win_maximized"].get<bool>();

    if (j.contains("left_outliner_width") && j["left_outliner_width"].is_number())
      state.left_outliner_width = std::clamp(j["left_outliner_width"].get<float>(), 220.0f, 380.0f);
    if (j.contains("studio_inspector_width") && j["studio_inspector_width"].is_number())
      state.studio_inspector_width = std::clamp(j["studio_inspector_width"].get<float>(), 290.0f, 460.0f);
    if (j.contains("lab_inspector_width") && j["lab_inspector_width"].is_number())
      state.lab_inspector_width = std::clamp(j["lab_inspector_width"].get<float>(), 330.0f, 560.0f);
    if (j.contains("bottom_dock_height") && j["bottom_dock_height"].is_number())
      state.bottom_dock_height = std::clamp(j["bottom_dock_height"].get<float>(), 160.0f, 460.0f);
    if (j.contains("bottom_dock_tab") && j["bottom_dock_tab"].is_number_integer())
      state.bottom_dock_tab = std::clamp(j["bottom_dock_tab"].get<int>(), 0, 2);
    if (j.contains("bottom_dock_open") && j["bottom_dock_open"].is_boolean())
      state.bottom_dock_open = j["bottom_dock_open"].get<bool>();
    if (j.contains("lab_mode") && j["lab_mode"].is_boolean())
      state.lab_mode = j["lab_mode"].get<bool>();
    if (j.contains("inspector_open") && j["inspector_open"].is_boolean())
      state.inspector_open = j["inspector_open"].get<bool>();
    if (j.contains("lab_param_page") && j["lab_param_page"].is_number_integer())
      state.lab_param_page = std::clamp(j["lab_param_page"].get<int>(), 0, 5);
    if (j.contains("ui_scale_multiplier") && j["ui_scale_multiplier"].is_number())
      state.ui_scale_multiplier = std::clamp(j["ui_scale_multiplier"].get<float>(), 0.85f, 1.50f);

    if (j.contains("run_enable_eval") && j["run_enable_eval"].is_boolean())
      state.run_persistence.enable_eval = j["run_enable_eval"].get<bool>();
    if (j.contains("run_eval_interval") && j["run_eval_interval"].is_number_integer())
      state.run_persistence.eval_interval = std::clamp(j["run_eval_interval"].get<int>(), 0, 500000);
    if (j.contains("run_save_log_and_config") && j["run_save_log_and_config"].is_boolean())
      state.run_persistence.save_log_and_config = j["run_save_log_and_config"].get<bool>();
    if (j.contains("run_save_eval_summary") && j["run_save_eval_summary"].is_boolean())
      state.run_persistence.save_eval_summary = j["run_save_eval_summary"].get<bool>();
    if (j.contains("run_save_checkpoint") && j["run_save_checkpoint"].is_boolean())
      state.run_persistence.save_checkpoint = j["run_save_checkpoint"].get<bool>();
    if (j.contains("run_checkpoint_every") && j["run_checkpoint_every"].is_number_integer())
      state.run_persistence.checkpoint_every = std::clamp(j["run_checkpoint_every"].get<int>(), 0, 500000);
    if (j.contains("run_auto_export_sog") && j["run_auto_export_sog"].is_boolean())
      state.run_persistence.auto_export_sog = j["run_auto_export_sog"].get<bool>();
    if (j.contains("run_auto_export_ply") && j["run_auto_export_ply"].is_boolean())
      state.run_persistence.auto_export_ply = j["run_auto_export_ply"].get<bool>();
    if (j.contains("run_export_background_variants") && j["run_export_background_variants"].is_boolean())
      state.run_persistence.export_background_variants = j["run_export_background_variants"].get<bool>();

    if (j.contains("show_frustums") && j["show_frustums"].is_boolean())
      state.show_frustums = j["show_frustums"].get<bool>();
    if (j.contains("show_cropbox") && j["show_cropbox"].is_boolean())
      state.show_cropbox = j["show_cropbox"].get<bool>();
    if (j.contains("show_gizmo") && j["show_gizmo"].is_boolean())
      state.show_gizmo = j["show_gizmo"].get<bool>();
    if (j.contains("show_hud") && j["show_hud"].is_boolean())
      state.show_hud = j["show_hud"].get<bool>();

    if (j.contains("recent") && j["recent"].is_array()) {
      for (const auto& item : j["recent"]) {
        if (!item.is_object()) continue;
        if (!item.contains("path") || !item["path"].is_string()) continue;
        RecentEntry entry;
        entry.path = item["path"].get<std::string>();
        if (entry.path.empty()) continue;
        entry.is_dataset = item.value("is_dataset", false);
        state.recent.push_back(std::move(entry));
        if (state.recent.size() >= kMaxRecentEntries) break;
      }
    }
  } catch (const std::exception& ex) {
    log::warn("Failed to parse UI state: {}", ex.what());
  }
  return state;
}

std::string serializeUiStateJson(const UiState& state) {
  nlohmann::json j;
  j["win_width"] = state.win_width;
  j["win_height"] = state.win_height;
  j["win_maximized"] = state.win_maximized;
  j["left_outliner_width"] = state.left_outliner_width;
  j["studio_inspector_width"] = state.studio_inspector_width;
  j["lab_inspector_width"] = state.lab_inspector_width;
  j["bottom_dock_height"] = state.bottom_dock_height;
  j["bottom_dock_tab"] = state.bottom_dock_tab;
  j["bottom_dock_open"] = state.bottom_dock_open;
  j["lab_mode"] = state.lab_mode;
  j["inspector_open"] = state.inspector_open;
  j["lab_param_page"] = state.lab_param_page;
  j["ui_scale_multiplier"] = state.ui_scale_multiplier;
  j["run_enable_eval"] = state.run_persistence.enable_eval;
  j["run_eval_interval"] = state.run_persistence.eval_interval;
  j["run_save_log_and_config"] = state.run_persistence.save_log_and_config;
  j["run_save_eval_summary"] = state.run_persistence.save_eval_summary;
  j["run_save_checkpoint"] = state.run_persistence.save_checkpoint;
  j["run_checkpoint_every"] = state.run_persistence.checkpoint_every;
  j["run_auto_export_sog"] = state.run_persistence.auto_export_sog;
  j["run_auto_export_ply"] = state.run_persistence.auto_export_ply;
  j["run_export_background_variants"] = state.run_persistence.export_background_variants;
  j["show_frustums"] = state.show_frustums;
  j["show_cropbox"] = state.show_cropbox;
  j["show_gizmo"] = state.show_gizmo;
  j["show_hud"] = state.show_hud;

  nlohmann::json rec = nlohmann::json::array();
  const size_t count = std::min(state.recent.size(), kMaxRecentEntries);
  for (size_t i = 0; i < count; ++i) {
    rec.push_back({{"path", state.recent[i].path}, {"is_dataset", state.recent[i].is_dataset}});
  }
  j["recent"] = std::move(rec);

  return j.dump(2);
}

UiState loadUiState() {
  try {
    const auto p = resolveLoadUiStatePath();
    if (p.empty()) return UiState{};
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs.is_open()) return UiState{};
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    return parseUiStateJson(content);
  } catch (const std::exception& ex) {
    log::warn("Failed to load UI state: {}", ex.what());
  }
  return UiState{};
}

void saveUiState(const UiState& state) {
  try {
    const std::string dumped = serializeUiStateJson(state);
    auto try_write = [&](const std::filesystem::path& target) -> bool {
      if (target.empty()) return false;
      std::error_code ec;
      if (!target.parent_path().empty()) {
        std::filesystem::create_directories(target.parent_path(), ec);
        if (ec) return false;
      }
      std::ofstream ofs(target, std::ios::binary | std::ios::trunc);
      if (!ofs.is_open()) return false;
      ofs.write(dumped.data(), static_cast<std::streamsize>(dumped.size()));
      return static_cast<bool>(ofs);
    };

    if (!try_write(portableUiStatePath())) {
      (void)try_write(appDataUiStatePath());
    }
  } catch (const std::exception& ex) {
    log::warn("Failed to save UI state: {}", ex.what());
  }
}

void pushRecent(UiState& state, const std::filesystem::path& path, bool is_dataset) {
  if (path.empty()) return;
  std::error_code ec;
  const auto norm = std::filesystem::weakly_canonical(path, ec);
  const std::string utf8 = path_to_utf8(ec ? path : norm);
  if (utf8.empty()) return;

  state.recent.erase(
      std::remove_if(state.recent.begin(), state.recent.end(),
                     [&](const RecentEntry& e) { return equalsCaseInsensitive(e.path, utf8); }),
      state.recent.end());
  state.recent.insert(state.recent.begin(), RecentEntry{utf8, is_dataset});
  if (state.recent.size() > kMaxRecentEntries) {
    state.recent.resize(kMaxRecentEntries);
  }
}

}  // namespace geosun::splat::gui
