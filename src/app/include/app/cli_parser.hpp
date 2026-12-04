/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/parameters.hpp"

#include <expected>
#include <filesystem>
#include <memory>
#include <string>

namespace lfs::app {

    enum class AppMode {
        Help,
        Version,
        HeadlessTrain,
        Gui,
    };

    struct ParsedCli {
        AppMode mode = AppMode::Gui;
        bool invoked_as_headless_alias = false;
        std::string help_text;
        std::unique_ptr<lfs::core::param::TrainingParameters> params;
        std::filesystem::path data_path;
        std::filesystem::path config_path;
        std::filesystem::path view_path;
        std::filesystem::path output_path;
        bool output_path_explicit = false;
    };

    [[nodiscard]] std::expected<ParsedCli, std::string> parse_cli(
        int argc,
        const char* const* argv,
        bool gui_available);

} // namespace lfs::app
