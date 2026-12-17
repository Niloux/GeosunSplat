/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/log.hpp"
#include "base/result.hpp"
#include "model/train_config.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace geosun::splat::app {

enum class AppMode : uint8_t {
  Help = 0,
  Version = 1,
  HeadlessTrain = 2,
  HeadlessEvalOnly = 3,
  Gui = 4,
};

enum class ExportFormat : uint8_t {
  PLY = 0,
  SOG = 1,
};

struct CliConfigOverrides {
  std::optional<int> iterations;
  std::optional<int> max_cap;
  std::optional<int> resize_factor;
  std::optional<bool> eval_all;
  std::vector<std::pair<std::string, std::string>> raw_config_args;
};

struct ParsedCli {
  AppMode mode = AppMode::Gui;
  bool headless = false;
  std::string help_text;

  std::filesystem::path data_path;
  std::filesystem::path output_path;
  bool output_path_explicit = false;
  std::string output_name = "splats";
  std::filesystem::path config_path;
  std::filesystem::path view_path;
  std::filesystem::path checkpoint_path;
  std::filesystem::path save_checkpoint_path;
  int checkpoint_every = 0;

  std::vector<ExportFormat> export_formats;
  bool export_background_variants = false;
  bool skip_export_on_cancel = false;
  std::string cancel_event_name;
  std::filesystem::path progress_file;

  std::optional<int> gpu_device;
  bool enable_eval = false;
  bool eval_only = false;
  int eval_interval = 5000;
  std::filesystem::path eval_weights_path;

  log::Level log_level = log::Level::Info;
  std::filesystem::path log_file;

  CliConfigOverrides overrides;
};

Result<ParsedCli> parse_cli(int argc, const char* const* argv, bool gui_available);

}  // namespace geosun::splat::app
