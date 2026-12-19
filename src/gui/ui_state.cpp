/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/ui_state.hpp"

#include "core/executable_path.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <string>
#include <system_error>

namespace geosun::splat::gui {

    namespace {
        constexpr size_t kMaxRecentEntries = 6;

        std::filesystem::path uiStatePath() {
            const auto exe_dir = geosun::splat::core::getExecutableDir();
            if (exe_dir.empty())
                return {};
            return exe_dir / "ui_state.json";
        }

        bool equalsCaseInsensitive(const std::string& a, const std::string& b) {
            if (a.size() != b.size())
                return false;
            for (size_t i = 0; i < a.size(); ++i) {
                if (std::tolower(static_cast<unsigned char>(a[i])) !=
                    std::tolower(static_cast<unsigned char>(b[i]))) {
                    return false;
                }
            }
            return true;
        }
    } // namespace

    UiState loadUiState() {
        UiState state;
        try {
            const auto p = uiStatePath();
            if (p.empty())
                return state;
            std::error_code ec;
            if (!std::filesystem::exists(p, ec))
                return state;

            std::ifstream ifs(p, std::ios::binary);
            if (!ifs.is_open())
                return state;

            const auto j = nlohmann::json::parse(ifs, nullptr, false);
            if (j.is_discarded() || !j.is_object())
                return state;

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

            if (j.contains("run_eval_mode") && j["run_eval_mode"].is_number_integer()) {
                const int m = std::clamp(j["run_eval_mode"].get<int>(), 0, 2);
                state.run_defaults.eval_mode = static_cast<app::EvalMode>(m);
            }
            if (j.contains("run_eval_interval") && j["run_eval_interval"].is_number_integer())
                state.run_defaults.eval_interval = std::clamp(j["run_eval_interval"].get<int>(), 0, 500000);
            if (j.contains("run_save_log") && j["run_save_log"].is_boolean())
                state.run_defaults.save_log = j["run_save_log"].get<bool>();
            if (j.contains("run_save_config") && j["run_save_config"].is_boolean())
                state.run_defaults.save_config = j["run_save_config"].get<bool>();
            if (j.contains("run_save_eval_summary") && j["run_save_eval_summary"].is_boolean())
                state.run_defaults.save_eval_summary = j["run_save_eval_summary"].get<bool>();
            if (j.contains("run_save_checkpoint") && j["run_save_checkpoint"].is_boolean())
                state.run_defaults.save_checkpoint = j["run_save_checkpoint"].get<bool>();
            if (j.contains("run_checkpoint_every") && j["run_checkpoint_every"].is_number_integer())
                state.run_defaults.checkpoint_every = std::clamp(j["run_checkpoint_every"].get<int>(), 0, 500000);
            if (j.contains("run_auto_export_sog") && j["run_auto_export_sog"].is_boolean())
                state.run_defaults.auto_export_sog = j["run_auto_export_sog"].get<bool>();
            if (j.contains("run_auto_export_ply") && j["run_auto_export_ply"].is_boolean())
                state.run_defaults.auto_export_ply = j["run_auto_export_ply"].get<bool>();
            if (j.contains("run_export_background_variants") && j["run_export_background_variants"].is_boolean())
                state.run_defaults.export_background_variants = j["run_export_background_variants"].get<bool>();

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
                    if (!item.is_object())
                        continue;
                    if (!item.contains("path") || !item["path"].is_string())
                        continue;
                    RecentEntry entry;
                    entry.path = item["path"].get<std::string>();
                    if (entry.path.empty())
                        continue;
                    entry.is_dataset = item.value("is_dataset", false);
                    state.recent.push_back(std::move(entry));
                    if (state.recent.size() >= kMaxRecentEntries)
                        break;
                }
            }
        } catch (const std::exception& ex) {
            LOG_WARN("Failed to parse UI state: {}", ex.what());
        } catch (...) {
            LOG_WARN("Failed to parse UI state: unknown error");
        }
        return state;
    }

    void saveUiState(const UiState& state) {
        try {
            const auto p = uiStatePath();
            if (p.empty())
                return;
            std::error_code ec;
            if (!p.parent_path().empty()) {
                std::filesystem::create_directories(p.parent_path(), ec);
            }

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
            j["run_eval_mode"] = static_cast<int>(state.run_defaults.eval_mode);
            j["run_eval_interval"] = state.run_defaults.eval_interval;
            j["run_save_log"] = state.run_defaults.save_log;
            j["run_save_config"] = state.run_defaults.save_config;
            j["run_save_eval_summary"] = state.run_defaults.save_eval_summary;
            j["run_save_checkpoint"] = state.run_defaults.save_checkpoint;
            j["run_checkpoint_every"] = state.run_defaults.checkpoint_every;
            j["run_auto_export_sog"] = state.run_defaults.auto_export_sog;
            j["run_auto_export_ply"] = state.run_defaults.auto_export_ply;
            j["run_export_background_variants"] = state.run_defaults.export_background_variants;
            j["show_frustums"] = state.show_frustums;
            j["show_cropbox"] = state.show_cropbox;
            j["show_gizmo"] = state.show_gizmo;
            j["show_hud"] = state.show_hud;

            nlohmann::json rec = nlohmann::json::array();
            const size_t count = std::min(state.recent.size(), kMaxRecentEntries);
            for (size_t i = 0; i < count; ++i) {
                rec.push_back({
                    {"path", state.recent[i].path},
                    {"is_dataset", state.recent[i].is_dataset},
                });
            }
            j["recent"] = std::move(rec);

            std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
            if (ofs.is_open()) {
                ofs << j.dump(2);
            }
        } catch (const std::exception& ex) {
            LOG_WARN("Failed to save UI state: {}", ex.what());
        } catch (...) {
            LOG_WARN("Failed to save UI state: unknown error");
        }
    }

    void pushRecent(UiState& state, const std::filesystem::path& path, bool is_dataset) {
        if (path.empty())
            return;
        std::error_code ec;
        const auto norm = std::filesystem::weakly_canonical(path, ec);
        const std::string utf8 = geosun::splat::core::path_to_utf8(ec ? path : norm);
        if (utf8.empty())
            return;

        state.recent.erase(
            std::remove_if(state.recent.begin(), state.recent.end(),
                           [&](const RecentEntry& e) {
                               return equalsCaseInsensitive(e.path, utf8);
                           }),
            state.recent.end());

        state.recent.insert(state.recent.begin(), RecentEntry{utf8, is_dataset});
        if (state.recent.size() > kMaxRecentEntries)
            state.recent.resize(kMaxRecentEntries);
    }

} // namespace geosun::splat::gui
