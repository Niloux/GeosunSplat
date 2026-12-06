/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "nav_camera.hpp"

#include "app/training_session.hpp"

#include <imgui.h>

#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace lfs::gui {

    const char* stateLabel(lfs::app::SessionState st);
    ImVec4 stateColor(lfs::app::SessionState st);
    std::string formatDuration(double sec);
    bool containsCaseInsensitive(std::string_view haystack, std::string_view needle);
    std::string truncateUtf8ToWidth(const std::string& text, float max_width);
    void drawDashedRoundedRect(
        ImDrawList* dl,
        ImVec2 rmin,
        ImVec2 rmax,
        ImU32 col,
        float rounding,
        float dash_len,
        float gap_len);
    void detachOwnedConsoleIfExplorerLaunch();
    void openDirectoryInExplorer(const std::filesystem::path& dir);
    bool drawCameraPickerPopup(
        const char* list_id,
        const char* filter_id,
        char* filter_buf,
        size_t filter_buf_size,
        const std::vector<CameraEntry>& cams,
        int active_idx,
        bool only_val,
        float min_width,
        float dpi_scale,
        int& out_selected_idx);

} // namespace lfs::gui
