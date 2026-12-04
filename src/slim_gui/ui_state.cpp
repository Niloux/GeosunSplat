/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "ui_state.hpp"

#include "core/logger.hpp"
#include "core/path_utils.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <string>
#include <system_error>

namespace lfs::slim {

    namespace {
        constexpr size_t kMaxRecentEntries = 6;

        std::filesystem::path uiStatePath() {
            std::filesystem::path base;
            char* raw_local = nullptr;
            size_t len = 0;
            if (_dupenv_s(&raw_local, &len, "LOCALAPPDATA") == 0 && raw_local != nullptr) {
                base = lfs::core::utf8_to_path(raw_local);
                free(raw_local);
            } else {
                std::error_code ec;
                base = std::filesystem::temp_directory_path(ec);
            }
            return base / "LichtFeld-Slim" / "ui_state.json";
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

            if (j.contains("sidebar_open") && j["sidebar_open"].is_boolean())
                state.sidebar_open = j["sidebar_open"].get<bool>();
            if (j.contains("sidebar_width") && j["sidebar_width"].is_number())
                state.sidebar_width = std::clamp(j["sidebar_width"].get<float>(), 280.0f, 500.0f);
            if (j.contains("log_drawer_open") && j["log_drawer_open"].is_boolean())
                state.log_drawer_open = j["log_drawer_open"].get<bool>();
            if (j.contains("log_drawer_height") && j["log_drawer_height"].is_number())
                state.log_drawer_height = std::clamp(j["log_drawer_height"].get<float>(), 110.0f, 420.0f);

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
            LOG_WARN("Failed to load UI state: {}", ex.what());
        } catch (...) {
            LOG_WARN("Failed to load UI state: unknown error");
        }
        return state;
    }

    void saveUiState(const UiState& state) {
        try {
            const auto p = uiStatePath();
            std::error_code ec;
            std::filesystem::create_directories(p.parent_path(), ec);

            nlohmann::json j;
            j["win_width"] = state.win_width;
            j["win_height"] = state.win_height;
            j["win_maximized"] = state.win_maximized;
            j["sidebar_open"] = state.sidebar_open;
            j["sidebar_width"] = state.sidebar_width;
            j["log_drawer_open"] = state.log_drawer_open;
            j["log_drawer_height"] = state.log_drawer_height;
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

    void pushRecent(UiState& state, const std::filesystem::path& path, const bool is_dataset) {
        if (path.empty())
            return;
        std::error_code ec;
        const auto norm = std::filesystem::weakly_canonical(path, ec);
        const std::string utf8 = lfs::core::path_to_utf8(ec ? path : norm);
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

} // namespace lfs::slim
