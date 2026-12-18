/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "io/scene_policy.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <numeric>

namespace geosun::splat {

namespace {

int count_train_views(uint32_t total_views, int test_every, bool eval_all) {
  if (total_views == 0) return 0;
  if (eval_all || test_every <= 1) return static_cast<int>(total_views);
  const int holdout = static_cast<int>((total_views + static_cast<uint32_t>(test_every) - 1u) /
                                       static_cast<uint32_t>(test_every));
  return std::max(1, static_cast<int>(total_views) - holdout);
}

int scale_step(int step, double factor, int min_val = 1) {
  return std::max(min_val, static_cast<int>(std::llround(static_cast<double>(step) * factor)));
}

}  // namespace

float compute_policy_sh0_lr(int max_cap) noexcept {
  return static_cast<float>(
      0.005 * std::sqrt(1000000.0 / std::max(1000000.0, static_cast<double>(max_cap))));
}

std::vector<uint8_t> compute_eval_split_mask(const std::vector<CameraFrameMeta>& frames,
                                             int test_every,
                                             bool eval_all) {
  std::vector<uint8_t> is_eval(frames.size(), 0u);
  if (frames.empty() || eval_all || test_every <= 1) {
    return is_eval;
  }
  std::vector<uint32_t> order(frames.size());
  std::iota(order.begin(), order.end(), 0u);
  std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    if (frames[a].image_path != frames[b].image_path) {
      return frames[a].image_path < frames[b].image_path;
    }
    return frames[a].uid < frames[b].uid;
  });
  for (size_t rank = 0; rank < order.size(); ++rank) {
    if (rank % static_cast<size_t>(test_every) == 0u) {
      is_eval[order[rank]] = 1u;
    }
  }
  return is_eval;
}

ScenePolicyResult derive_scene_policy(const geosun::SceneBundle& bundle,
                                      const TrainConfig& base_config,
                                      size_t gpu_total_vram_bytes,
                                      size_t gpu_free_vram_bytes) {
  ScenePolicyResult res;
  res.config = base_config;
  res.gpu_total_vram_bytes = gpu_total_vram_bytes;
  res.gpu_free_vram_bytes = gpu_free_vram_bytes;

  const uint32_t n_views =
      bundle.registered_images > 0 ? bundle.registered_images
                                   : static_cast<uint32_t>(bundle.images.size());
  res.train_view_count =
      count_train_views(n_views, base_config.test_every, base_config.eval_all);

  // Scale iteration budget sublinearly with training view count relative to 550-view baseline.
  if (res.train_view_count > 0) {
    const double raw_scale = std::pow(static_cast<double>(res.train_view_count) / 550.0, 0.6);
    const double iter_scale = std::clamp(raw_scale, 0.5, 2.0);
    res.config.iterations = scale_step(base_config.iterations, iter_scale, 1000);
    res.config.stop_refine = std::min(
        res.config.iterations - 100,
        scale_step(base_config.stop_refine, iter_scale, 500));
    res.config.grow_until_iter = std::min(
        res.config.stop_refine,
        scale_step(base_config.grow_until_iter, iter_scale, 400));
    res.config.refine_every = std::clamp(
        scale_step(base_config.refine_every, std::sqrt(iter_scale), 50), 50, 500);
    res.config.morton_reorder_interval =
        scale_step(base_config.morton_reorder_interval, iter_scale, 250);
    res.config.sb_start_iter = scale_step(base_config.sb_start_iter, iter_scale, 50);
    res.config.exposure_grid_start_iter =
        scale_step(base_config.exposure_grid_start_iter, iter_scale, 50);
  }

  // Compute max_cap from geometry density, views, and VRAM budget (~572 B/splat steady-state -> 600 B/splat w/ margin).
  constexpr size_t kReserveBytes = size_t{2560} << 20;      // Keep ~2.5 GiB of total VRAM for raster/arena/framebuffers.
  constexpr size_t kFreeReserveBytes = size_t{1024} << 20;  // Keep ~1 GiB free headroom when other apps hold VRAM.
  constexpr size_t kBytesPerSplat = 600;
  size_t vram_cap = static_cast<size_t>(base_config.max_cap);
  const size_t usable_total =
      gpu_total_vram_bytes > (2 * kReserveBytes)
          ? (gpu_total_vram_bytes - kReserveBytes)
          : (gpu_total_vram_bytes / 2);
  size_t usable_vram = usable_total;
  if (gpu_free_vram_bytes > 0) {
    const size_t usable_free =
        gpu_free_vram_bytes > (2 * kFreeReserveBytes)
            ? (gpu_free_vram_bytes - kFreeReserveBytes)
            : (gpu_free_vram_bytes / 2);
    usable_vram = (usable_total > 0) ? std::min(usable_total, usable_free) : usable_free;
  }
  if (usable_vram > 0) {
    vram_cap = std::max<size_t>(100000, usable_vram / kBytesPerSplat);
  }

  const uint64_t geom_pts = std::max(bundle.geom_point_count, bundle.init_point_count);
  size_t scene_cap = static_cast<size_t>(base_config.max_cap);
  if (geom_pts > 0) {
    const double view_factor = std::clamp(
        static_cast<double>(std::max(1, res.train_view_count)) / 400.0, 0.5, 2.0);
    const double raw_scene_cap = std::max(
        static_cast<double>(bundle.init_point_count) * 1.32,
        static_cast<double>(geom_pts) * 1.5 * view_factor);
    scene_cap = static_cast<size_t>(
        std::clamp(raw_scene_cap, 250000.0,
                   static_cast<double>(base_config.max_cap)));
  }
  res.config.max_cap = static_cast<int>(
      std::clamp<size_t>(std::min({static_cast<size_t>(base_config.max_cap), vram_cap, scene_cap}),
                         1000, 20000000));
  if (std::abs(base_config.sh0_lr - 0.0025f) < 1e-7f) {
    res.config.sh0_lr = compute_policy_sh0_lr(res.config.max_cap);
  }

  // Gate mask, supervision, and skybox from SceneBundle v4 flags.
  const uint32_t f = bundle.flags;
  res.has_masks = (f & geosun::SceneBundle::kFlagHasMasks) != 0;
  const bool has_sup = (f & geosun::SceneBundle::kFlagHasSupervision) != 0;
  res.has_depths = has_sup && ((f & geosun::SceneBundle::kFlagHasDepths) != 0);
  res.has_normals = has_sup && ((f & geosun::SceneBundle::kFlagHasNormals) != 0);
  res.has_supervision = res.has_depths && res.has_normals;
  res.has_supervision_pack = (f & geosun::SceneBundle::kFlagHasSupervisionPack) != 0;
  res.has_rolling_shutter = (f & geosun::SceneBundle::kFlagHasRollingShutter) != 0;

  if (!res.has_masks) {
    res.config.use_mask = false;
  }
  if (!res.has_depths) {
    res.config.use_depth_loss = false;
  }
  if (!res.has_normals) {
    res.config.use_normal_loss = false;
  }

  const bool has_solid_band = (f & geosun::SceneBundle::kFlagHasSolidMaskBand) != 0;
  res.locked_closed_black = res.has_masks ? !has_solid_band : false;

  if ((f & geosun::SceneBundle::kFlagHasCropbox) != 0) {
    const double min_x = bundle.cropbox[0], min_y = bundle.cropbox[1], min_z = bundle.cropbox[2];
    const double max_x = bundle.cropbox[3], max_y = bundle.cropbox[4], max_z = bundle.cropbox[5];
    if (max_x > min_x && max_y > min_y && max_z > min_z) {
      res.cropbox.enabled = true;
      res.cropbox.center[0] = static_cast<float>(0.5 * (min_x + max_x));
      res.cropbox.center[1] = static_cast<float>(0.5 * (min_y + max_y));
      res.cropbox.center[2] = static_cast<float>(0.5 * (min_z + max_z));
      res.cropbox.half_extent[0] = static_cast<float>(0.5 * (max_x - min_x));
      res.cropbox.half_extent[1] = static_cast<float>(0.5 * (max_y - min_y));
      res.cropbox.half_extent[2] = static_cast<float>(0.5 * (max_z - min_z));

      double yaw_rad = 0.0;
      if ((f & geosun::SceneBundle::kFlagHasCropboxRotation) != 0) {
        constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
        yaw_rad = bundle.cropbox_rotation[2] * kDegToRad;
      }
      const float c = static_cast<float>(std::cos(yaw_rad));
      const float s = static_cast<float>(std::sin(yaw_rad));
      // R_world_to_box = R_z(-yaw)
      res.cropbox.R_world_to_box[0] = c;
      res.cropbox.R_world_to_box[1] = s;
      res.cropbox.R_world_to_box[2] = 0.0f;
      res.cropbox.R_world_to_box[3] = -s;
      res.cropbox.R_world_to_box[4] = c;
      res.cropbox.R_world_to_box[5] = 0.0f;
      res.cropbox.R_world_to_box[6] = 0.0f;
      res.cropbox.R_world_to_box[7] = 0.0f;
      res.cropbox.R_world_to_box[8] = 1.0f;
    }
  } else {
    res.config.crop_to_cropbox = false;
  }

  return res;
}

Result<ScenePolicyResult> derive_scene_policy_from_device(
    const geosun::SceneBundle& bundle,
    const TrainConfig& base_config) {
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  const cudaError_t err = cudaMemGetInfo(&free_bytes, &total_bytes);
  if (err != cudaSuccess) {
    return make_error(std::string("cudaMemGetInfo failed: ") + cudaGetErrorString(err));
  }
  return derive_scene_policy(bundle, base_config, total_bytes, free_bytes);
}

}  // namespace geosun::splat
