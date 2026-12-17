/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/result.hpp"
#include "io/scene_bundle.h"
#include "model/train_config.hpp"
#include "model/types.hpp"

#include <cstdint>
#include <vector>

namespace geosun::splat {

struct ScenePolicyResult {
  TrainConfig config;
  OrientedCropBox cropbox;
  bool locked_closed_black = false;
  bool has_masks = false;
  bool has_depths = false;
  bool has_normals = false;
  bool has_supervision = false;
  bool has_supervision_pack = false;
  bool has_rolling_shutter = false;
  int train_view_count = 0;
  size_t gpu_total_vram_bytes = 0;
  size_t gpu_free_vram_bytes = 0;
};

float compute_policy_sh0_lr(int max_cap) noexcept;

// Deterministic train/eval holdout split matching Trainer::init (sorted by image_path, then uid).
// Returns a byte mask of size frames.size() where 1 indicates a held-out eval view.
std::vector<uint8_t> compute_eval_split_mask(const std::vector<CameraFrameMeta>& frames,
                                             int test_every,
                                             bool eval_all);

ScenePolicyResult derive_scene_policy(const geosun::SceneBundle& bundle,
                                      const TrainConfig& base_config,
                                      size_t gpu_total_vram_bytes,
                                      size_t gpu_free_vram_bytes);

Result<ScenePolicyResult> derive_scene_policy_from_device(
    const geosun::SceneBundle& bundle,
    const TrainConfig& base_config);

}  // namespace geosun::splat
