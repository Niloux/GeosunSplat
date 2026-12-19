/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/logger.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <string>
#include <vector>

namespace geosun::splat::io {

    inline constexpr size_t kMaxInvalidDatasetCameraExamples = 5;

    [[nodiscard]] inline std::string join_invalid_dataset_camera_examples(
        const std::vector<std::string>& names) {
        const size_t shown = std::min(names.size(), kMaxInvalidDatasetCameraExamples);
        std::string result;
        for (size_t i = 0; i < shown; ++i) {
            if (i != 0)
                result += ", ";
            result += names[i];
        }
        if (names.size() > shown)
            result += ", ...";
        return result;
    }

    [[nodiscard]] inline std::string format_invalid_dataset_cameras_warning(
        const std::vector<std::string>& names) {
        if (names.empty())
            return {};
        return std::format("Skipped {} dataset camera(s) with invalid focal lengths ({}).",
                           names.size(), join_invalid_dataset_camera_examples(names));
    }

    [[nodiscard]] inline std::string format_no_valid_dataset_cameras_error() {
        return "No dataset cameras have valid focal lengths.";
    }

    inline void notify_invalid_dataset_cameras(const std::vector<std::string>& names) {
        if (names.empty())
            return;
        LOG_WARN("{}", format_invalid_dataset_cameras_warning(names));
    }

} // namespace geosun::splat::io
