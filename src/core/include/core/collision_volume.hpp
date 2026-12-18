/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

// GeosunSplat does not ship the upstream collision-volume data structure. The
// mesh extractor only uses the error helpers below, so this header keeps just
// those and leaves the tensor-free volume types out.

#include "core/error.hpp"
#include <string>
#include <string_view>

namespace lfs::core {

    inline const char* collisionStage(std::string_view /*key*/, const char* diagnostic) {
        return diagnostic;
    }

    inline Exception collisionError(std::string_view key, std::string diagnostic,
                                    ErrorCode code = ErrorCode::FailedPrecondition, std::string details = {},
                                    SourceSite site = LFS_SOURCE_SITE_CURRENT()) {
        return Exception(make_error({.code = code,
                                     .domain = ErrorDomain::Core,
                                     .user_message = std::move(diagnostic),
                                     .detection = site,
                                     .fields = SmallFields{}.add("message_key", key).add("message_details", std::move(details))}));
    }

    inline std::string_view collisionErrorField(const Error& error, std::string_view name) {
        for (const auto& frame : error.frames())
            for (const auto& field : frame.fields.entries())
                if (field.key == name)
                    if (const auto* value = std::get_if<std::string>(&field.value))
                        return *value;
        return {};
    }

    inline std::string localizedCollisionError(const std::exception& exception) {
        const auto* typed = dynamic_cast<const Exception*>(&exception);
        return typed ? typed->what() : std::string("Operation failed");
    }

} // namespace lfs::core
