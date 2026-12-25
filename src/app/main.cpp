/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/cli_parser.hpp"
#include "app/headless_runner.hpp"
#include "app/partition_train_cli.hpp"
#include "app/partition_training.hpp"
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

#include <cstdio>
#include <cstdlib>
#include <print>
#include <string>
#include <string_view>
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
        utf8_args.push_back(lfs::core::wstring_to_utf8(wide_argv[i]));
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

    if (argc > 1 && std::string_view(argv[1]) == "partition-train") {
        return lfs::app::run_partition_training(argc, argv);
    }
    if (argc > 1 && std::string_view(argv[1]) == "mesh") {
        lfs::core::Logger::get().init(lfs::core::LogLevel::Info);
        return lfs::app::run_mesh_command(argc, argv, GSPLAT_MIN_SM);
    }

    auto cli_res = lfs::app::parse_cli(argc, argv, gui_available);
    if (!cli_res) {
        std::println(stderr, "Error: {}", cli_res.error());
        return 1;
    }

    auto cli = std::move(*cli_res);
    if (cli.mode == lfs::app::AppMode::Help) {
        std::print("{}", cli.help_text);
        return 0;
    }
    if (cli.mode == lfs::app::AppMode::Version) {
#ifdef GSPLAT_DELIVERY_MODE
        std::println("{}", GSPLAT_PRODUCT_NAME);
#else
        std::println("{} {} ({})", GSPLAT_PRODUCT_NAME, GIT_TAGGED_VERSION, GIT_COMMIT_HASH_SHORT);
#endif
        return 0;
    }

    lfs::core::configure_runtime_log_paths(
        cli.log_file,
        cli.output_path_explicit ? cli.output_path : std::filesystem::path{});
    lfs::core::Logger::get().init(
        cli.log_level,
        lfs::core::path_to_utf8(cli.log_file),
        cli.log_filter,
        false);
    lfs::app::initialize_process_diagnostics();

    // 相机数超阈值时 headless 训练同样自动改走分块流程；该环境变量可强制单次训练，
    // 分块派生的子进程也用它避免再次分块。
    const bool no_auto_partition = std::getenv(lfs::app::kNoAutoPartitionEnv) != nullptr;

    return lfs::core::run_with_exception_firewall([&cli, no_auto_partition, argc, argv]() -> int {
        switch (cli.mode) {
        case lfs::app::AppMode::HeadlessTrain: {
            if (!no_auto_partition && cli.params) {
                const auto cameras =
                    lfs::app::count_dataset_cameras(cli.params->dataset.data_path);
                if (cameras && *cameras > lfs::app::kAutoPartitionCameraThreshold) {
                    std::println(
                        "[partition] {} cameras > auto-partition threshold {}: switching to "
                        "partitioned training",
                        *cameras, lfs::app::kAutoPartitionCameraThreshold);
                    std::fflush(stdout);
                    return lfs::app::run_partition_training(argc, argv, false);
                }
            }
            return lfs::app::run_headless_training(std::move(cli.params), GSPLAT_MIN_SM);
        }
        case lfs::app::AppMode::HeadlessEvalOnly:
#ifndef GSPLAT_DELIVERY_MODE
            return lfs::app::run_headless_eval_only(std::move(cli.params), GSPLAT_MIN_SM);
#else
            return 1;
#endif
        case lfs::app::AppMode::Gui: {
#if defined(GSPLAT_ENABLE_GUI) && GSPLAT_ENABLE_GUI
            lfs::gui::GuiLaunchOptions opts;
            opts.data_path = std::move(cli.data_path);
            opts.config_path = std::move(cli.config_path);
            opts.view_path = std::move(cli.view_path);
            opts.output_path = std::move(cli.output_path);
            opts.output_path_explicit = cli.output_path_explicit;
            opts.initial_params = std::move(cli.params);
            opts.min_sm = GSPLAT_MIN_SM;
            return lfs::gui::run_gui(std::move(opts));
#else
            std::println(stderr, "Error: GUI is not enabled in this build; pass --headless");
            return 1;
#endif
        }
        case lfs::app::AppMode::Help:
        case lfs::app::AppMode::Version:
            return 0;
        }
        return 1;
    });
}
