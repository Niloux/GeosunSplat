/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "app/cli_parser.hpp"
#include "base/result.hpp"
#include "io/colmap_reader.hpp"
#include "io/scene_bundle.h"
#include "io/scene_policy.hpp"
#include "model/train_config.hpp"

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>

namespace geosun::splat::app {

struct GpuPreflightResult {
  bool ok = false;
  int device_id = 0;
  std::string device_name;
  size_t total_mem_bytes = 0;
  size_t free_mem_bytes = 0;
  int sm_major = 0;
  int sm_minor = 0;
  std::string error;

  std::string display_label() const;
};

struct LoadedSceneBundle {
  TrainConfig config;
  TrainConfig policy_config;
  OrientedCropBox cropbox;
  bool locked_closed_black = false;
  bool has_bundle = false;
  bool has_masks = false;
  bool has_depths = false;
  bool has_normals = false;
  bool has_rolling_shutter = false;
  bool has_supervision_pack = false;
  std::filesystem::path supervision_pack_path;
  ColmapDataset dataset;
};

void apply_process_tuning();

GpuPreflightResult preflight_gpu(int min_sm,
                                 std::optional<int> requested_device = std::nullopt);

void apply_iteration_schedule_scale(TrainConfig& cfg,
                                    int base_iterations,
                                    int target_iterations);

Result<LoadedSceneBundle> load_scene_bundle_and_dataset(
    const std::filesystem::path& data_dir,
    const std::filesystem::path& config_path,
    const CliConfigOverrides& overrides,
    size_t gpu_total_vram_bytes,
    size_t gpu_free_vram_bytes);

}  // namespace geosun::splat::app
