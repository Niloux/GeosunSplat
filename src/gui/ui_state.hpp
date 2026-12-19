/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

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

        bool sidebar_open = true;
        float sidebar_width = 340.0f;
        bool log_drawer_open = false;
        float log_drawer_height = 180.0f;

        bool show_frustums = true;
        bool show_cropbox = true;
        bool show_gizmo = true;
        bool show_hud = true;

        std::vector<RecentEntry> recent;
    };

    UiState loadUiState();
    void saveUiState(const UiState& state);
    void pushRecent(UiState& state, const std::filesystem::path& path, bool is_dataset);

} // namespace geosun::splat::gui
