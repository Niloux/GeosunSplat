/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "app/runtime_context.hpp"
#include "base/log.hpp"
#include "base/platform.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <format>
#include <unordered_set>

namespace geosun::splat::app {
namespace {

int scale_step(int val, double ratio, int min_v) {
  return std::max(min_v, static_cast<int>(std::llround(static_cast<double>(val) * ratio)));
}

}  // namespace

std::string GpuPreflightResult::display_label() const {
  const std::string& name = device_name.empty() ? std::string("CUDA GPU") : device_name;
  const double gb = static_cast<double>(total_mem_bytes) / (1024.0 * 1024.0 * 1024.0);
  return std::format("{} ({:.1f} GB)", name, gb);
}

void apply_process_tuning() {
#ifdef _WIN32
  if (!env_value("CUDA_MODULE_LOADING")) {
    _putenv_s("CUDA_MODULE_LOADING", "LAZY");
  }
#else
  setenv("CUDA_MODULE_LOADING", "LAZY", 0);
#endif
}

GpuPreflightResult preflight_gpu(int min_sm, std::optional<int> requested_device) {
  GpuPreflightResult res;
  int count = 0;
  const cudaError_t cnt_err = cudaGetDeviceCount(&count);
  if (cnt_err != cudaSuccess || count <= 0) {
    res.error = "No CUDA-capable GPU detected";
    return res;
  }

  int chosen = 0;
  if (requested_device.has_value()) {
    if (*requested_device < 0 || *requested_device >= count) {
      res.error = std::format("Requested GPU index {} out of range (0..{})",
                              *requested_device, count - 1);
      return res;
    }
    chosen = *requested_device;
  } else {
    size_t best_mem = 0;
    for (int i = 0; i < count; ++i) {
      cudaDeviceProp prop{};
      if (cudaGetDeviceProperties(&prop, i) == cudaSuccess) {
        if (prop.totalGlobalMem > best_mem) {
          best_mem = prop.totalGlobalMem;
          chosen = i;
        }
      }
    }
  }

  cudaDeviceProp prop{};
  if (const cudaError_t err = cudaGetDeviceProperties(&prop, chosen); err != cudaSuccess) {
    res.error = std::string("cudaGetDeviceProperties failed: ") + cudaGetErrorString(err);
    return res;
  }

  const int sm = prop.major * 10 + prop.minor;
  if (min_sm > 0 && sm < min_sm) {
    res.error = std::format("GPU {} (SM {}.{}) is below required SM {}",
                            prop.name, prop.major, prop.minor, min_sm);
    return res;
  }

  if (const cudaError_t err = cudaSetDevice(chosen); err != cudaSuccess) {
    res.error = std::string("cudaSetDevice failed: ") + cudaGetErrorString(err);
    return res;
  }

  size_t free_b = 0;
  size_t total_b = prop.totalGlobalMem;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
    free_b = prop.totalGlobalMem;
  }

  res.ok = true;
  res.device_id = chosen;
  res.device_name = prop.name;
  res.total_mem_bytes = total_b;
  res.free_mem_bytes = free_b;
  res.sm_major = prop.major;
  res.sm_minor = prop.minor;

  log::info("GPU [{}]: {} (SM {}.{}, {} MB VRAM)",
            res.device_id, res.device_name, res.sm_major, res.sm_minor,
            res.total_mem_bytes / (1024 * 1024));
  return res;
}

void apply_iteration_schedule_scale(TrainConfig& cfg,
                                    int base_iterations,
                                    int target_iterations) {
  cfg.iterations = std::max(1, target_iterations);
  if (base_iterations <= 0 || target_iterations == base_iterations) return;

  const double ratio = static_cast<double>(target_iterations) / static_cast<double>(base_iterations);
  cfg.stop_refine = std::min(cfg.iterations, scale_step(cfg.stop_refine, ratio, 1));
  if (cfg.iterations > 100 && cfg.stop_refine >= cfg.iterations) {
    cfg.stop_refine = std::max(1, cfg.iterations - 50);
  }
  cfg.grow_until_iter = std::min(cfg.stop_refine, scale_step(cfg.grow_until_iter, ratio, 1));
  cfg.morton_reorder_interval = std::max(0, scale_step(cfg.morton_reorder_interval, ratio, 50));
  cfg.sb_start_iter = std::min(cfg.iterations, scale_step(cfg.sb_start_iter, ratio, 1));
  cfg.exposure_grid_start_iter =
      std::min(cfg.iterations, scale_step(cfg.exposure_grid_start_iter, ratio, 1));
}

Result<LoadedSceneBundle> load_scene_bundle_and_dataset(
    const std::filesystem::path& data_dir,
    const std::filesystem::path& config_path,
    const CliConfigOverrides& overrides,
    size_t gpu_total_vram_bytes,
    size_t gpu_free_vram_bytes) {
  std::error_code ec;
  if (!std::filesystem::is_directory(data_dir, ec)) {
    return make_error("Dataset directory does not exist: " + path_to_utf8(data_dir));
  }

  TrainConfig base_cfg{};
  std::unordered_set<std::string> config_explicit_keys;
  if (!config_path.empty()) {
    auto cfg_res = load_train_config_file(config_path, base_cfg, &config_explicit_keys);
    if (!cfg_res) return std::unexpected(cfg_res.error());
    base_cfg = *cfg_res;
  }

  TrainConfig policy_input{};
  policy_input.eval_all = base_cfg.eval_all;
  policy_input.test_every = base_cfg.test_every;
  if (overrides.eval_all.has_value()) {
    policy_input.eval_all = *overrides.eval_all;
  }
  for (const auto& [flag, val] : overrides.raw_config_args) {
    if (flag == "test_every" || flag == "--test-every") {
      if (auto st = apply_train_config_cli_arg(policy_input, flag, val); !st) {
        return std::unexpected(st.error());
      }
    }
  }

  LoadedSceneBundle out{};
  const auto bundle_path = data_dir / "scene.dat";
  geosun::SceneBundle bundle{};
  const geosun::SceneBundle* bundle_ptr = nullptr;

  if (std::filesystem::is_regular_file(bundle_path, ec)) {
    std::string berr;
    if (!geosun::TryReadSceneBundle(bundle_path, bundle, berr)) {
      return make_error(berr);
    }
    out.has_bundle = true;
    bundle_ptr = &bundle;

    ScenePolicyResult pol = derive_scene_policy(
        bundle, policy_input, gpu_total_vram_bytes, gpu_free_vram_bytes);
    out.policy_config = pol.config;
    out.config = pol.config;
    out.cropbox = pol.cropbox;
    out.locked_closed_black = pol.locked_closed_black;
    out.has_masks = pol.has_masks;
    out.has_depths = pol.has_depths;
    out.has_normals = pol.has_normals;
    out.has_rolling_shutter = pol.has_rolling_shutter;
    out.has_supervision_pack = pol.has_supervision_pack;
    if (out.has_supervision_pack) {
      out.supervision_pack_path = data_dir / "supervision.pack";
    }

    if (!config_explicit_keys.empty()) {
      if (config_explicit_keys.contains("iterations")) {
        apply_iteration_schedule_scale(out.config, out.config.iterations, base_cfg.iterations);
      }
#define GSPLAT_INT_FIELD(name, def, cli_flag, min_v, max_v, desc) \
      if (config_explicit_keys.contains(#name)) out.config.name = base_cfg.name;
#define GSPLAT_FLOAT_FIELD(name, def, cli_flag, min_v, max_v, desc) \
      if (config_explicit_keys.contains(#name)) out.config.name = base_cfg.name;
#define GSPLAT_BOOL_FIELD(name, def, cli_flag, desc) \
      if (config_explicit_keys.contains(#name)) out.config.name = base_cfg.name;
#include "model/train_config.def"

      // Keep modality safety gates when the scene bundle physically lacks those channels.
      if (!pol.has_masks) out.config.use_mask = false;
      if (!pol.has_depths) out.config.use_depth_loss = false;
      if (!pol.has_normals) out.config.use_normal_loss = false;
      if (!pol.cropbox.enabled) out.config.crop_to_cropbox = false;

      if (config_explicit_keys.contains("max_cap") && !config_explicit_keys.contains("sh0_lr")) {
        out.config.sh0_lr = compute_policy_sh0_lr(out.config.max_cap);
      }
    }
  } else {
#ifdef GSPLAT_DELIVERY_MODE
    return make_error("Missing required dataset metadata: scene.dat");
#else
    out.policy_config = TrainConfig{};
    out.policy_config.use_mask = false;
    out.policy_config.use_depth_loss = false;
    out.policy_config.use_normal_loss = false;
    out.policy_config.crop_to_cropbox = false;
    out.config = base_cfg;
    out.config.use_mask = false;
    out.config.use_depth_loss = false;
    out.config.use_normal_loss = false;
    out.config.crop_to_cropbox = false;
#endif
  }

  bool sh0_lr_explicit = config_explicit_keys.contains("sh0_lr");
  bool max_cap_cli_overridden = false;
  for (const auto& [flag, val] : overrides.raw_config_args) {
    if (auto st = apply_train_config_cli_arg(out.config, flag, val); !st) {
      return std::unexpected(st.error());
    }
    if (flag == "sh0_lr" || flag == "--sh0-lr") {
      sh0_lr_explicit = true;
    }
    if (flag == "max_cap" || flag == "--max-cap") {
      max_cap_cli_overridden = true;
    }
  }
  if (overrides.iterations.has_value()) {
    apply_iteration_schedule_scale(out.config, out.config.iterations, *overrides.iterations);
  }
  if (overrides.max_cap.has_value()) {
    out.config.max_cap = *overrides.max_cap;
    max_cap_cli_overridden = true;
  }
  if (out.has_bundle && max_cap_cli_overridden && !sh0_lr_explicit) {
    out.config.sh0_lr = compute_policy_sh0_lr(out.config.max_cap);
  }
  if (overrides.resize_factor.has_value()) {
    out.config.resize_factor = *overrides.resize_factor;
  }
  if (overrides.eval_all.has_value()) {
    out.config.eval_all = *overrides.eval_all;
  }

  if (auto st = validate_train_config(out.config); !st) {
    return std::unexpected(st.error());
  }

  auto ds_res = load_colmap_dataset(data_dir, bundle_ptr);
  if (!ds_res) return std::unexpected(ds_res.error());
  out.dataset = std::move(*ds_res);

  if (out.dataset.frames.empty()) {
    return make_error("Dataset contains zero registered camera frames");
  }
  if (out.dataset.points_xyz.empty()) {
    return make_error("Dataset contains zero initial 3D points");
  }

  return out;
}

}  // namespace geosun::splat::app
