/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/parameters.hpp"

#include <filesystem>
#include <memory>

namespace geosun::splat::gui {

    struct GuiLaunchOptions {
        std::filesystem::path data_path;
        std::filesystem::path config_path;
        std::filesystem::path view_path;
        std::filesystem::path output_path;
        bool output_path_explicit = false;
        std::unique_ptr<geosun::splat::core::param::TrainingParameters> initial_params;
        int min_sm = 75;
    };

    int run_gui(GuiLaunchOptions options);

} // namespace geosun::splat::gui
