/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/result.hpp"
#include "io/checkpoint_state.hpp"
#include "model/gaussian_model.hpp"
#include "model/train_config.hpp"
#include "model/types.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace geosun::splat {

struct CheckpointHeaderInfo {
  uint32_t version = 0;
  int iteration = 0;
  uint64_t splat_count = 0;
  int num_sb_lobes = 0;
  float scene_scale = 1.0f;
  OrientedCropBox cropbox{};
  TrainConfig config{};
};

struct CheckpointData {
  int iteration = 0;
  TrainConfig config;
  OrientedCropBox cropbox;
  GaussianModel model;
  SkyboxSH skybox;
  bool has_optimizer_state = false;
  OptimizerStateSnapshot optimizer;
  bool has_appearance_state = false;
  AppearanceStateSnapshot appearance;
};

Status save_checkpoint(const std::filesystem::path& path,
                       int iteration,
                       const TrainConfig& config,
                       const OrientedCropBox& cropbox,
                       const GaussianModel& model,
                       const SkyboxSH& skybox,
                       cudaStream_t stream = nullptr,
                       const OptimizerStateSnapshot* optimizer = nullptr,
                       const AppearanceStateSnapshot* appearance = nullptr);

Result<CheckpointHeaderInfo> peek_checkpoint_info(const std::filesystem::path& path);

Result<CheckpointData> load_checkpoint(const std::filesystem::path& path,
                                       cudaStream_t stream = nullptr);

}  // namespace geosun::splat
