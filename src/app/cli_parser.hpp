/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/logger.hpp"
#include "core/parameters.hpp"

#include <expected>
#include <filesystem>
#include <memory>
#include <string>

namespace geosun::splat::app {

    enum class AppMode {
        Help,
        Version,
        HeadlessTrain,
        HeadlessEvalOnly,
        Gui,
    };

    struct ParsedCli {
        AppMode mode = AppMode::Gui;
        bool invoked_as_headless_alias = false;
        std::string help_text;
        std::unique_ptr<geosun::splat::core::param::TrainingParameters> params;
        std::filesystem::path data_path;
        std::filesystem::path config_path;
        std::filesystem::path view_path;
        std::filesystem::path output_path;
        bool output_path_explicit = false;
        geosun::splat::core::LogLevel log_level = geosun::splat::core::LogLevel::Info;
        std::filesystem::path log_file;
        std::string log_filter;
    };

    [[nodiscard]] std::expected<ParsedCli, std::string> parse_cli(
        int argc,
        const char* const* argv,
        bool gui_available);

} // namespace geosun::splat::app
