/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "app/cli_parser.hpp"
#include "app/headless_runner.hpp"
#include "base/log.hpp"
#include "base/platform.hpp"
#include "git_version.h"
#include "product_identity.hpp"

#if defined(GSPLAT_ENABLE_GUI) && GSPLAT_ENABLE_GUI
#include "gui/gui_entry.hpp"
#endif

#include <exception>
#include <print>
#include <string>
#include <vector>

#ifndef GSPLAT_MIN_SM
#define GSPLAT_MIN_SM 75
#endif

#ifdef _WIN32
int wmain(int argc, wchar_t* wide_argv[]) {
  std::vector<std::string> utf8_args;
  utf8_args.reserve(argc > 0 ? static_cast<size_t>(argc) : 0);
  for (int i = 0; i < argc; ++i) {
    utf8_args.push_back(geosun::splat::wstring_to_utf8(wide_argv[i]));
  }
  std::vector<const char*> utf8_argv;
  utf8_argv.reserve(utf8_args.size() + 1);
  for (const auto& s : utf8_args) utf8_argv.push_back(s.c_str());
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

  const auto log_path = geosun::splat::resolve_log_file_path(
      cli.log_file,
      cli.output_path_explicit ? cli.output_path : std::filesystem::path{},
      GSPLAT_LOG_FILENAME);
#ifdef GSPLAT_DELIVERY_MODE
  constexpr bool delivery_mode = true;
#else
  constexpr bool delivery_mode = false;
#endif
  geosun::splat::log::init(cli.log_level, log_path, delivery_mode);

  int rc = 1;
  try {
    switch (cli.mode) {
      case geosun::splat::app::AppMode::HeadlessTrain:
        rc = geosun::splat::app::run_headless_training(cli, GSPLAT_MIN_SM);
        break;
      case geosun::splat::app::AppMode::HeadlessEvalOnly:
        rc = geosun::splat::app::run_headless_eval_only(cli, GSPLAT_MIN_SM);
        break;
      case geosun::splat::app::AppMode::Gui: {
#if defined(GSPLAT_ENABLE_GUI) && GSPLAT_ENABLE_GUI
        geosun::splat::gui::GuiLaunchOptions opts;
        opts.data_path = cli.data_path;
        opts.config_path = cli.config_path;
        opts.view_path = cli.view_path;
        opts.output_path = cli.output_path;
        opts.output_path_explicit = cli.output_path_explicit;
        opts.gpu_device = cli.gpu_device;
        opts.min_sm = GSPLAT_MIN_SM;
        rc = geosun::splat::gui::run_gui(std::move(opts));
#else
        std::println(stderr, "Error: GUI is not enabled in this build; pass --headless");
        rc = 1;
#endif
        break;
      }
      case geosun::splat::app::AppMode::Help:
      case geosun::splat::app::AppMode::Version:
        rc = 0;
        break;
    }
  } catch (const std::exception& e) {
    geosun::splat::log::critical("Unhandled exception: {}", e.what());
    std::println(stderr, "Fatal error: {}", e.what());
    rc = 1;
  } catch (...) {
    geosun::splat::log::critical("Unhandled unknown exception");
    std::println(stderr, "Fatal error: unknown exception");
    rc = 1;
  }

  geosun::splat::log::shutdown();
  return rc;
}
