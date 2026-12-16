/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include <filesystem>
#include <optional>

namespace geosun::splat::gui {

struct GuiLaunchOptions {
  std::filesystem::path data_path;
  std::filesystem::path config_path;
  std::filesystem::path view_path;
  std::filesystem::path output_path;
  bool output_path_explicit = false;
  std::optional<int> gpu_device;
  int min_sm = 75;
};

int run_gui(GuiLaunchOptions options);

}  // namespace geosun::splat::gui
