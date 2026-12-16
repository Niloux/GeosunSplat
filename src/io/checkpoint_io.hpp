/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/result.hpp"
#include "model/gaussian_model.hpp"
#include "model/train_config.hpp"
#include "model/types.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <filesystem>

namespace geosun::splat {

struct CheckpointData {
  int iteration = 0;
  TrainConfig config;
  OrientedCropBox cropbox;
  GaussianModel model;
  SkyboxSH skybox;
};

Status save_checkpoint(const std::filesystem::path& path,
                       int iteration,
                       const TrainConfig& config,
                       const OrientedCropBox& cropbox,
                       const GaussianModel& model,
                       const SkyboxSH& skybox,
                       cudaStream_t stream = nullptr);

Result<CheckpointData> load_checkpoint(const std::filesystem::path& path,
                                       cudaStream_t stream = nullptr);

}  // namespace geosun::splat
