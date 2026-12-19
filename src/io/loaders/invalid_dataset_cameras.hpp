/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/error.hpp"
#include "core/error_bus.hpp"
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
        const std::string message = format_invalid_dataset_cameras_warning(names);
        LOG_WARN("{}", message);
        geosun::splat::ErrorBus::instance().publish(geosun::splat::ErrorNotification{
            .error = geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = geosun::splat::ErrorCode::InvalidArgument,
                .domain = geosun::splat::ErrorDomain::IO,
                .severity = geosun::splat::Severity::Warning,
                .retryability = geosun::splat::Retryability::NotRetryable,
                .user_message = message,
                .detail = message,
                .detection = LFS_SOURCE_SITE_CURRENT(),
                .fields = geosun::splat::SmallFields{}
                              .add("invalid_camera_count", static_cast<std::int64_t>(names.size()))
                              .add("examples", join_invalid_dataset_camera_examples(names)),
            }),
            .surface = geosun::splat::ErrorSurface::Toast,
            .actions = {},
            .operation_id = geosun::splat::OperationId::generate(),
        });
    }

} // namespace geosun::splat::io
