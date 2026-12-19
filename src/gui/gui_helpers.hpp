/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "app/training_session.hpp"
#include "gui/nav_camera.hpp"

#include <imgui.h>

#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace geosun::splat::gui {

const char* stateLabel(app::SessionState st);
ImVec4 stateColor(app::SessionState st);
std::string formatDuration(double sec);
bool containsCaseInsensitive(std::string_view haystack, std::string_view needle);
std::string truncateUtf8ToWidth(const std::string& text, float max_width);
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

}  // namespace geosun::splat::gui
