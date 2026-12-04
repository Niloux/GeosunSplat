/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "app/training_session.hpp"

#include <imgui.h>

#include <string>
#include <string_view>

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

} // namespace lfs::gui
