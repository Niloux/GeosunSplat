/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/logger.hpp"
#include "core/parameters.hpp"
#ifdef GSPLAT_ENABLE_MESH
#include "mesh/mesh_settings.hpp"
#endif

#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

namespace geosun::splat::app {

    enum class AppMode {
        Help,
        Version,
        HeadlessTrain,
        HeadlessEvalOnly,
#ifdef GSPLAT_ENABLE_MESH
        HeadlessMesh,
#endif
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
        std::filesystem::path log_root_output_path;
        bool output_path_explicit = false;
        geosun::splat::core::LogLevel log_level = geosun::splat::core::LogLevel::Info;
        std::filesystem::path log_file;
#ifdef GSPLAT_ENABLE_MESH
        std::optional<geosun::splat::mesh::SplatMeshSettings> mesh_settings;
        std::filesystem::path mesh_model_path;
        std::filesystem::path mesh_from_mesh_path;
        std::optional<int> mesh_gpu_device;
        std::filesystem::path mesh_progress_file;
        std::string mesh_cancel_event;
#endif
    };

    [[nodiscard]] std::expected<ParsedCli, std::string> parse_cli(
        int argc,
        const char* const* argv,
        bool gui_available);

} // namespace geosun::splat::app
