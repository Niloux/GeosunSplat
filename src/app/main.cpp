/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/cli_parser.hpp"
#include "app/headless_runner.hpp"
#ifdef GSPLAT_ENABLE_MESH
#include "app/mesh_runner.hpp"
#endif
#include "app/runtime_context.hpp"
#include "core/crash_handler.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "core/runtime_paths.hpp"
#include "git_version.h"
#include "product_identity.hpp"

#if defined(GSPLAT_ENABLE_GUI) && GSPLAT_ENABLE_GUI
#include "gui/gui_entry.hpp"
#endif

#include <print>
#include <string>
#include <utility>
#include <vector>

#ifndef GSPLAT_MIN_SM
#define GSPLAT_MIN_SM 75
#endif

#ifdef _WIN32
int wmain(int argc, wchar_t* wide_argv[]) {
    std::vector<std::string> utf8_args;
    utf8_args.reserve(argc > 0 ? static_cast<size_t>(argc) : 0);
    for (int i = 0; i < argc; ++i) {
        utf8_args.push_back(geosun::splat::core::wstring_to_utf8(wide_argv[i]));
    }

    std::vector<const char*> utf8_argv;
    utf8_argv.reserve(utf8_args.size() + 1);
    for (const auto& arg : utf8_args) {
        utf8_argv.push_back(arg.c_str());
    }
    utf8_argv.push_back(nullptr);
    const char* const* argv = utf8_argv.data();
#else
int main(int argc, char* argv[]) {
#endif
#if defined(GSPLAT_ENABLE_GUI) && GSPLAT_ENABLE_GUI
    constexpr bool gui_available = true;
#else
    constexpr bool gui_available = false;
#endif

    auto cli_res = geosun::splat::app::parse_cli(argc, argv, gui_available);
    if (!cli_res) {
        std::println(stderr, "Error: {}", cli_res.error());
        return 1;
    }

    auto cli = std::move(*cli_res);
    if (cli.mode == geosun::splat::app::AppMode::Help) {
        std::print("{}", cli.help_text);
        return 0;
    }
    if (cli.mode == geosun::splat::app::AppMode::Version) {
#ifdef GSPLAT_DELIVERY_MODE
        std::println("{}", GSPLAT_PRODUCT_NAME);
#else
        std::println("{} {} ({})", GSPLAT_PRODUCT_NAME, GIT_TAGGED_VERSION, GIT_COMMIT_HASH_SHORT);
#endif
        return 0;
    }

    geosun::splat::core::configure_runtime_log_paths(
        cli.log_file,
        cli.output_path_explicit ? cli.log_root_output_path : std::filesystem::path{});
    geosun::splat::core::Logger::get().init(
        cli.log_level,
        geosun::splat::core::path_to_utf8(cli.log_file),
        {},
        false);
    geosun::splat::app::initialize_process_diagnostics();

    return geosun::splat::core::run_with_exception_firewall([&cli]() -> int {
        switch (cli.mode) {
        case geosun::splat::app::AppMode::HeadlessTrain:
            return geosun::splat::app::run_headless_training(std::move(cli.params), GSPLAT_MIN_SM);
        case geosun::splat::app::AppMode::HeadlessEvalOnly:
#ifndef GSPLAT_DELIVERY_MODE
            return geosun::splat::app::run_headless_eval_only(std::move(cli.params), GSPLAT_MIN_SM);
#else
            return 1;
#endif
#ifdef GSPLAT_ENABLE_MESH
        case geosun::splat::app::AppMode::HeadlessMesh:
            return geosun::splat::app::run_headless_mesh(cli, GSPLAT_MIN_SM);
#endif
        case geosun::splat::app::AppMode::Gui: {
#if defined(GSPLAT_ENABLE_GUI) && GSPLAT_ENABLE_GUI
            geosun::splat::gui::GuiLaunchOptions opts;
            opts.data_path = std::move(cli.data_path);
            opts.config_path = std::move(cli.config_path);
            opts.view_path = std::move(cli.view_path);
            opts.output_path = std::move(cli.output_path);
            opts.output_path_explicit = cli.output_path_explicit;
            opts.initial_params = std::move(cli.params);
            opts.min_sm = GSPLAT_MIN_SM;
            return geosun::splat::gui::run_gui(std::move(opts));
#else
            std::println(stderr, "Error: GUI is not enabled in this build; pass --headless");
            return 1;
#endif
        }
        case geosun::splat::app::AppMode::Help:
        case geosun::splat::app::AppMode::Version:
            return 0;
        }
        return 1;
    });
}
