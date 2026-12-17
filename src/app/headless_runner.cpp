/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "app/headless_runner.hpp"

#include "app/headless_run_coordinator.hpp"
#include "app/runtime_context.hpp"
#include "base/log.hpp"
#include "base/platform.hpp"
#include "engine/trainer.hpp"
#include "io/checkpoint_io.hpp"
#include "io/frame_prefetcher.hpp"
#include "io/ply_io.hpp"
#include "io/scene_policy.hpp"
#include "io/sog_io.hpp"
#include "model/gaussian_model.hpp"
#include "product_identity.hpp"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace geosun::splat::app {
namespace {

class ProgressReporter {
 public:
  explicit ProgressReporter(std::filesystem::path path) : path_(std::move(path)) {}

  void emit(const nlohmann::json& payload) {
    if (path_.empty()) return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (!dir_created_) {
      std::error_code ec;
      if (const auto parent = path_.parent_path(); !parent.empty()) {
        std::filesystem::create_directories(parent, ec);
      }
      dir_created_ = true;
    }
    std::ofstream out(path_, std::ios::app | std::ios::binary);
    if (!out) return;
    const std::string line =
        payload.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n";
    out.write(line.data(), static_cast<std::streamsize>(line.size()));
    out.flush();
  }

  void emit_throttled_progress(int iter, int total_iters) {
    if (path_.empty()) return;
    const auto now = std::chrono::steady_clock::now();
    const bool force = (iter <= 1 || iter >= total_iters);
    if (!force && (now - last_progress_at_) < std::chrono::milliseconds(250)) {
      return;
    }
    last_progress_at_ = now;
    emit({
        {"type", "progress"},
        {"stage", "training"},
        {"current_iteration", iter},
        {"total_iterations", total_iters},
    });
  }

 private:
  std::filesystem::path path_;
  std::mutex mutex_;
  bool dir_created_ = false;
  std::chrono::steady_clock::time_point last_progress_at_{};
};

const char* export_format_name(ExportFormat fmt) noexcept {
  return (fmt == ExportFormat::SOG) ? "sog" : "ply";
}

std::string sanitize_stem(std::string s) {
  if (s.empty()) return "splats";
  for (char& c : s) {
    if (c == '\\' || c == '/' || c == ':' || c == '*' ||
        c == '?' || c == '"' || c == '<' || c == '>' || c == '|') {
      c = '_';
    }
  }
  return s;
}

bool has_extension_ci(const std::filesystem::path& p, std::string_view ext) {
  std::string s = path_to_utf8(p.extension());
  for (char& c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return s == ext;
}

void log_eval_summary(std::string_view prefix, const EvalSummary& ev) {
  std::string line1 = std::format(
      "{}: views={}, {} PSNR={:.4f} dB, SSIM={:.4f}, L1={:.4f}, bias={:+.4f}",
      prefix, ev.num_views, ev.used_ppisp_eval ? "Diffuse(PPISP)" : "Diffuse",
      ev.mean_psnr, ev.mean_ssim, ev.mean_l1, ev.mean_bias);
  if (ev.mean_full_psnr > 0.0f) {
    line1 += std::format(" | Full PSNR={:.4f} dB, SSIM={:.4f}, bias={:+.4f}",
                         ev.mean_full_psnr, ev.mean_full_ssim, ev.mean_full_bias);
  }
  line1 += std::format(" | Raw PSNR={:.4f} dB, PhotoAligned={:.4f} dB",
                       ev.mean_raw_psnr, ev.mean_psnr_photo_aligned);
  if (ev.num_flip_views > 0) {
    line1 += std::format(" | FLIP={:.4f} (p95={:.4f})", ev.mean_flip, ev.mean_flip_p95);
  }
  if (ev.num_perceptual_views > 0) {
    line1 += std::format(" | LPIPS={:.4f}, DISTS={:.4f}", ev.mean_lpips, ev.mean_dists);
  }
  log::info("{}", line1);

  if (ev.num_alpha_views > 0 || ev.num_depth_views > 0) {
    std::string line2 = std::format("{} [Geom/Alpha]:", prefix);
    if (ev.num_alpha_views > 0) {
      line2 += std::format(" Alpha={:.4f}, Hole<0.95={:.2f}%, Hole<0.50={:.2f}%",
                           ev.mean_alpha, ev.mean_hole_ratio_95 * 100.0f, ev.mean_hole_ratio_50 * 100.0f);
    }
    if (ev.num_depth_views > 0) {
      line2 += std::format(" | Depth(n={}) MAE={:.4f} m, AbsRel={:.4f}, RMSE={:.4f} m, FloaterGap={:.4f} m",
                           ev.num_depth_views, ev.mean_depth_mae_m, ev.mean_depth_absrel,
                           ev.mean_depth_rmse_m, ev.mean_depth_floater_gap_m);
    }
    log::info("{}", line2);
  }
}

#ifndef GSPLAT_DELIVERY_MODE
void append_eval_summary_json(nlohmann::json& j, const EvalSummary& ev) {
  j["num_views"] = ev.num_views;
  j["used_ppisp_eval"] = ev.used_ppisp_eval;
  j["mean_psnr"] = ev.mean_psnr;
  j["mean_ssim"] = ev.mean_ssim;
  j["mean_l1"] = ev.mean_l1;
  j["mean_bias"] = ev.mean_bias;
  j["mean_raw_psnr"] = ev.mean_raw_psnr;
  j["mean_raw_ssim"] = ev.mean_raw_ssim;
  j["mean_raw_l1"] = ev.mean_raw_l1;
  j["mean_raw_bias"] = ev.mean_raw_bias;
  j["mean_psnr_photo_aligned"] = ev.mean_psnr_photo_aligned;
  if (ev.mean_full_psnr > 0.0f) {
    j["mean_full_psnr"] = ev.mean_full_psnr;
    j["mean_full_ssim"] = ev.mean_full_ssim;
    j["mean_full_bias"] = ev.mean_full_bias;
    if (ev.num_flip_views > 0) {
      j["mean_full_flip"] = ev.mean_full_flip;
    }
    if (ev.num_perceptual_views > 0) {
      j["mean_full_lpips"] = ev.mean_full_lpips;
      j["mean_full_dists"] = ev.mean_full_dists;
    }
  }
  j["flip_ppd"] = ev.flip_ppd;
  j["num_flip_views"] = ev.num_flip_views;
  if (ev.num_flip_views > 0) {
    j["mean_flip"] = ev.mean_flip;
    j["mean_flip_p95"] = ev.mean_flip_p95;
  }
  j["perceptual_max_side"] = ev.perceptual_max_side;
  j["perceptual_available"] = ev.perceptual_available;
  j["num_perceptual_views"] = ev.num_perceptual_views;
  if (ev.num_perceptual_views > 0) {
    j["mean_lpips"] = ev.mean_lpips;
    j["mean_dists"] = ev.mean_dists;
  }
  j["num_alpha_views"] = ev.num_alpha_views;
  if (ev.num_alpha_views > 0) {
    j["mean_alpha"] = ev.mean_alpha;
    j["mean_hole_ratio_95"] = ev.mean_hole_ratio_95;
    j["mean_hole_ratio_50"] = ev.mean_hole_ratio_50;
  }
  j["num_depth_views"] = ev.num_depth_views;
  if (ev.num_depth_views > 0) {
    j["mean_depth_mae_m"] = ev.mean_depth_mae_m;
    j["mean_depth_absrel"] = ev.mean_depth_absrel;
    j["mean_depth_rmse_m"] = ev.mean_depth_rmse_m;
    j["mean_depth_floater_gap_m"] = ev.mean_depth_floater_gap_m;
  }

  nlohmann::json pv = nlohmann::json::array();
  for (const auto& v : ev.per_view) {
    nlohmann::json item = {
        {"uid", v.uid},
        {"width", v.width},
        {"height", v.height},
        {"psnr", v.psnr},
        {"ssim", v.ssim},
        {"l1", v.l1},
        {"raw_psnr", v.raw_psnr},
        {"psnr_photo_aligned", v.psnr_photo_aligned},
    };
    if (v.has_flip) {
      item["flip_mean"] = v.flip_mean;
      item["flip_p95"] = v.flip_p95;
    }
    if (v.has_perceptual) {
      item["lpips"] = v.lpips;
      item["dists"] = v.dists;
    }
    if (v.has_alpha) {
      item["alpha_mean"] = v.alpha_mean;
      item["hole_ratio_95"] = v.hole_ratio_95;
      item["hole_ratio_50"] = v.hole_ratio_50;
    }
    if (v.has_depth) {
      item["depth_mae_m"] = v.depth_mae_m;
      item["depth_absrel"] = v.depth_absrel;
      item["depth_rmse_m"] = v.depth_rmse_m;
      item["depth_floater_gap_m"] = v.depth_floater_gap_m;
      item["depth_valid_pixels"] = v.depth_valid_pixels;
    }
    pv.push_back(std::move(item));
  }
  j["per_view"] = std::move(pv);
}
#endif

#ifndef GSPLAT_DELIVERY_MODE
Status write_resumable_checkpoint_atomic(const std::filesystem::path& dst_path,
                                         int iteration,
                                         const TrainConfig& cfg,
                                         const OrientedCropBox& cropbox,
                                         const Trainer& trainer) {
  std::error_code ec;
  if (const auto parent = dst_path.parent_path(); !parent.empty()) {
    std::filesystem::create_directories(parent, ec);
    if (ec) {
      return make_error("Failed to create checkpoint directory: " + path_to_utf8(parent));
    }
  }
  const cudaStream_t s = trainer.stream();
  if (s != nullptr) {
    GSPLAT_CUDA_CHECK(cudaStreamSynchronize(s));
  }
  OptimizerStateSnapshot opt_snap;
  AppearanceStateSnapshot app_snap;
  trainer.export_checkpoint_states(opt_snap, app_snap, s);

  std::filesystem::path tmp_path = dst_path;
  tmp_path += ".tmp";
  if (auto st = save_checkpoint(tmp_path, iteration, cfg, cropbox,
                                trainer.model(), trainer.skybox(), s,
                                &opt_snap, &app_snap);
      !st) {
    std::filesystem::remove(tmp_path, ec);
    return st;
  }
  std::filesystem::rename(tmp_path, dst_path, ec);
  if (ec) {
    std::filesystem::remove(tmp_path, ec);
    return make_error("Failed to finalize checkpoint file: " + path_to_utf8(dst_path));
  }
  return {};
}
#endif

bool restore_checkpoint_config(const TrainConfig& ckpt_cfg,
                               const OrientedCropBox& ckpt_cropbox,
                               const ParsedCli& cli,
                               const LoadedSceneBundle& loaded,
                               TrainConfig& out_cfg,
                               std::string& out_error) {
  TrainConfig restored = ckpt_cfg;
  if (!cli.config_path.empty()) {
    TrainConfig file_cfg{};
    std::unordered_set<std::string> explicit_keys;
    auto cfg_res = load_train_config_file(cli.config_path, file_cfg, &explicit_keys);
    if (!cfg_res) {
      out_error = "Failed to reload config '" + path_to_utf8(cli.config_path) +
                  "' on checkpoint load: " + cfg_res.error();
      return false;
    }
    file_cfg = *cfg_res;
    if (explicit_keys.contains("iterations")) {
      apply_iteration_schedule_scale(restored, restored.iterations, file_cfg.iterations);
    }
#define GSPLAT_INT_FIELD(name, def, cli_flag, min_v, max_v, desc) \
    if (explicit_keys.contains(#name)) restored.name = file_cfg.name;
#define GSPLAT_FLOAT_FIELD(name, def, cli_flag, min_v, max_v, desc) \
    if (explicit_keys.contains(#name)) restored.name = file_cfg.name;
#define GSPLAT_BOOL_FIELD(name, def, cli_flag, desc) \
    if (explicit_keys.contains(#name)) restored.name = file_cfg.name;
#include "model/train_config.def"
  }
  for (const auto& [flag, val] : cli.overrides.raw_config_args) {
    if (auto st = apply_train_config_cli_arg(restored, flag, val); !st) {
      out_error = "Invalid CLI override '" + flag + "' on checkpoint load: " + st.error();
      return false;
    }
  }
  if (cli.overrides.iterations.has_value()) {
    apply_iteration_schedule_scale(restored, restored.iterations, *cli.overrides.iterations);
  }
  if (cli.overrides.max_cap.has_value()) {
    restored.max_cap = *cli.overrides.max_cap;
  }
  if (cli.overrides.resize_factor.has_value()) {
    restored.resize_factor = *cli.overrides.resize_factor;
  }
  if (cli.overrides.eval_all.has_value()) {
    restored.eval_all = *cli.overrides.eval_all;
  }
  if (!loaded.has_masks) {
    restored.use_mask = false;
  }
  if (!loaded.has_depths) {
    restored.use_depth_loss = false;
  }
  if (!loaded.has_normals) {
    restored.use_normal_loss = false;
  }
  if (!ckpt_cropbox.enabled) {
    restored.crop_to_cropbox = false;
  }
  if (auto st = validate_train_config(restored); !st) {
    out_error = "Invalid restored checkpoint config: " + st.error();
    return false;
  }
  out_cfg = restored;
  return true;
}

}  // namespace

int run_headless_training(const ParsedCli& cli, int min_sm) {
  if (cli.data_path.empty()) {
    log::error("Training requires --data-path");
    return 1;
  }

  ProgressReporter progress(cli.progress_file);

#ifdef GSPLAT_DELIVERY_MODE
  log::delivery("{} started", GSPLAT_PRODUCT_NAME);
#else
  log::info("{} started (headless)", GSPLAT_PRODUCT_NAME);
  if (!cli.config_path.empty()) {
    log::info("Config override: {}", path_to_utf8(cli.config_path));
  }
#endif

  apply_process_tuning();
  const auto gpu = preflight_gpu(min_sm, cli.gpu_device);
  if (!gpu.ok) {
    log::error("{}", gpu.error);
    progress.emit({{"type", "failed"}, {"stage", "loading"}, {"error", gpu.error}});
    log::flush();
    return 1;
  }

  HeadlessRunCoordinator coordinator(cli.cancel_event_name);
  progress.emit({{"type", "stage"}, {"stage", "loading"}});
#ifdef GSPLAT_DELIVERY_MODE
  log::delivery("Loading scene");
#endif

  auto loaded_res = load_scene_bundle_and_dataset(
      cli.data_path, cli.config_path, cli.overrides,
      gpu.total_mem_bytes, gpu.free_mem_bytes);
  if (!loaded_res) {
    log::error("Failed to load scene: {}", loaded_res.error());
    progress.emit({{"type", "failed"}, {"stage", "loading"}, {"error", loaded_res.error()}});
    log::flush();
    return 1;
  }
  auto loaded = std::move(*loaded_res);

  if (coordinator.interrupted()) {
    progress.emit({
        {"type", "cancelled"},
        {"stage", "loading"},
        {"current_iteration", 0},
        {"total_iterations", loaded.config.iterations},
    });
    log::flush();
    return coordinator.interrupted_exit_code();
  }

#ifdef GSPLAT_DELIVERY_MODE
  log::delivery("Scene loaded ({} views, {} iterations, max_cap={})",
                loaded.dataset.frames.size(),
                loaded.config.iterations,
                loaded.config.max_cap);
#endif

  log::info("Scene policy: views={} (train_eval_every={}, eval_all={}), iters={}, max_cap={}, resize={}x, skybox={}, cropbox={}",
            loaded.dataset.frames.size(),
            loaded.config.test_every,
            loaded.config.eval_all ? "true" : "false",
            loaded.config.iterations,
            loaded.config.max_cap,
            loaded.config.resize_factor,
            (loaded.config.use_skybox && !loaded.locked_closed_black) ? "active" : "closed",
            loaded.cropbox.enabled ? "on" : "off");

  std::optional<CheckpointData> resume_ckpt;
  GaussianModel initial_model;
  bool init_locked_closed_black = loaded.locked_closed_black;
  if (!cli.checkpoint_path.empty()) {
    auto ckpt_res = load_checkpoint(cli.checkpoint_path);
    if (!ckpt_res) {
      log::error("Failed to load resume checkpoint '{}': {}",
                 path_to_utf8(cli.checkpoint_path), ckpt_res.error());
      progress.emit({{"type", "failed"}, {"stage", "loading"}, {"error", ckpt_res.error()}});
      log::flush();
      return 1;
    }
    if (ckpt_res->model.empty()) {
      const std::string err = "Resume checkpoint contains zero gaussians: " +
                              path_to_utf8(cli.checkpoint_path);
      log::error("{}", err);
      progress.emit({{"type", "failed"}, {"stage", "loading"}, {"error", err}});
      log::flush();
      return 1;
    }
    init_locked_closed_black = ckpt_res->skybox.locked_closed_black;
    // Restore checkpoint config & cropbox, then re-apply any explicit CLI overrides.
    TrainConfig resumed_cfg{};
    std::string cfg_err;
    if (!restore_checkpoint_config(ckpt_res->config, ckpt_res->cropbox, cli, loaded, resumed_cfg,
                                   cfg_err)) {
      log::error("{}", cfg_err);
      progress.emit({{"type", "failed"}, {"stage", "loading"}, {"error", cfg_err}});
      log::flush();
      return 1;
    }
    loaded.config = resumed_cfg;
    loaded.cropbox = ckpt_res->cropbox;
    initial_model = std::move(ckpt_res->model);
    resume_ckpt = std::move(*ckpt_res);
  } else {
    initial_model.init_from_points(
        loaded.dataset.points_xyz, loaded.dataset.points_rgb,
        loaded.config.sb_lobes, 0.50f);
  }

  FramePrefetcher prefetcher;
  PrefetcherOptions pf_opts{};
  pf_opts.resize_factor = loaded.config.resize_factor;
  pf_opts.max_width = loaded.config.max_width;
  std::string pf_err;
  if (!prefetcher.init(loaded.dataset.frames, loaded.supervision_pack_path, pf_opts, pf_err)) {
    log::error("Failed to initialize frame prefetcher: {}", pf_err);
    progress.emit({{"type", "failed"}, {"stage", "loading"}, {"error", pf_err}});
    log::flush();
    return 1;
  }

  Trainer trainer;
  const std::vector<float>* ref_las_xyz =
      resume_ckpt.has_value() ? &loaded.dataset.points_xyz : nullptr;
  if (auto st = trainer.init(loaded.config, loaded.cropbox, std::move(loaded.dataset.frames),
                             std::move(initial_model), init_locked_closed_black, nullptr,
                             ref_las_xyz);
      !st) {
    log::error("Failed to initialize trainer: {}", st.error());
    progress.emit({{"type", "failed"}, {"stage", "loading"}, {"error", st.error()}});
    prefetcher.close();
    log::flush();
    return 1;
  }

  if (resume_ckpt.has_value()) {
    if (auto st = trainer.restore_from_checkpoint(*resume_ckpt); !st) {
      log::error("Failed to restore checkpoint state: {}", st.error());
      progress.emit({{"type", "failed"}, {"stage", "loading"}, {"error", st.error()}});
      prefetcher.close();
      log::flush();
      return 1;
    }
    log::info("Resuming from checkpoint '{}': iter {}/{}, {} splats, optimizer={}, appearance={}",
              path_to_utf8(cli.checkpoint_path),
              trainer.start_iteration(),
              loaded.config.iterations,
              trainer.model().active_count(),
              resume_ckpt->has_optimizer_state ? "restored" : "fresh",
              resume_ckpt->has_appearance_state ? "restored" : "fresh");
    resume_ckpt.reset();
  }

  if (cli.enable_eval) {
#ifdef GSPLAT_DELIVERY_MODE
    constexpr bool kDeliveryMode = true;
#else
    constexpr bool kDeliveryMode = false;
#endif
    std::string eval_warn;
    if (auto st = trainer.preflight_eval_weights(cli.eval_weights_path, kDeliveryMode, eval_warn);
        !st) {
      log::error("Perceptual eval weights preflight failed: {}", st.error());
      progress.emit({{"type", "failed"}, {"stage", "loading"}, {"error", st.error()}});
      prefetcher.close();
      log::flush();
      return 1;
    }
    if (!eval_warn.empty()) {
      log::warn("{}", eval_warn);
    }
  }

  const int start_iter = trainer.start_iteration();
  if (coordinator.interrupted()) {
    progress.emit({
        {"type", "cancelled"},
        {"stage", "loading"},
        {"current_iteration", start_iter},
        {"total_iterations", loaded.config.iterations},
    });
    prefetcher.close();
    log::flush();
    return coordinator.interrupted_exit_code();
  }

  const int total_iters = loaded.config.iterations;
  progress.emit({
      {"type", "stage"},
      {"stage", "training"},
      {"current_iteration", start_iter},
      {"total_iterations", total_iters},
  });
#ifdef GSPLAT_DELIVERY_MODE
  log::delivery("Training started ({} iterations)", total_iters);
#endif

  const auto train_start = std::chrono::steady_clock::now();
  std::atomic<int> completed_iters{start_iter};
  const int initial_bucket =
      (total_iters > 0 && start_iter > 0)
          ? (std::clamp(static_cast<int>((static_cast<long long>(start_iter) * 100LL) / total_iters),
                        0, 100) /
             10)
          : -1;
  std::atomic<int> last_logged_bucket{initial_bucket};
  std::atomic<bool> nan_detected{false};
  std::string nan_error;
  float last_loss = 0.0f;

  TrainCallbacks callbacks{};
  callbacks.should_stop = [&]() -> bool {
    return coordinator.interrupted() || nan_detected.load(std::memory_order_acquire);
  };
  callbacks.on_step = [&](const TrainStepMetrics& m) {
    const int cur = m.iter + 1;
    completed_iters.store(cur, std::memory_order_release);
    last_loss = m.total_loss;

    if (!std::isfinite(m.total_loss)) {
      nan_error = std::format("Non-finite total loss at iteration {}", cur);
      nan_detected.store(true, std::memory_order_release);
      return;
    }

    progress.emit_throttled_progress(cur, total_iters);

    if (total_iters > 0) {
      const int pct = std::clamp(
          static_cast<int>((static_cast<long long>(cur) * 100LL) / total_iters), 0, 100);
      const int bucket = pct / 10;
      int prev = last_logged_bucket.load(std::memory_order_relaxed);
      while (bucket > prev &&
             !last_logged_bucket.compare_exchange_weak(prev, bucket, std::memory_order_relaxed)) {
      }
      if (bucket > prev) {
#ifdef GSPLAT_DELIVERY_MODE
        log::delivery("Progress: {}% ({}/{})", bucket * 10, cur, total_iters);
#else
        log::info("Iter {}/{} ({}%) | loss={:.4f} (photo={:.4f}, depth={:.4f}, norm={:.4f}) | splats={}",
                  cur, total_iters, bucket * 10,
                  m.total_loss, m.photometric_loss, m.depth_loss, m.normal_loss,
                  m.active_splats);
#endif
      }
    }

#ifndef GSPLAT_DELIVERY_MODE
    if (cli.checkpoint_every > 0 && (cur % cli.checkpoint_every == 0) && cur < total_iters) {
      const std::filesystem::path periodic_ckpt =
          !cli.save_checkpoint_path.empty() ? cli.save_checkpoint_path
                                            : (cli.output_path / "checkpoint.gsckpt");
      if (auto st = write_resumable_checkpoint_atomic(
              periodic_ckpt, cur, loaded.config, loaded.cropbox, trainer);
          !st) {
        log::warn("Periodic checkpoint save failed at iter {}: {}", cur, st.error());
      } else {
        log::info("Saved checkpoint at iter {} -> {}", cur, path_to_utf8(periodic_ckpt));
      }
    }
#endif
  };

  if (cli.enable_eval) {
    callbacks.on_eval = [](int iter, const EvalSummary& ev) {
      log_eval_summary(std::format("Eval @ iter {}", iter), ev);
    };
  }

  const int eval_interval = cli.enable_eval ? cli.eval_interval : 0;
  auto run_res = trainer.run(prefetcher, callbacks, eval_interval, nullptr, cli.enable_eval);
  const double train_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - train_start).count();

  if (nan_detected.load(std::memory_order_acquire)) {
    log::error("{}", nan_error);
    progress.emit({{"type", "failed"}, {"stage", "training"}, {"error", nan_error}});
    prefetcher.close();
    log::flush();
    return 1;
  }
  if (!run_res) {
    log::error("Training failed: {}", run_res.error());
    progress.emit({{"type", "failed"}, {"stage", "training"}, {"error", run_res.error()}});
    prefetcher.close();
    log::flush();
    return 1;
  }
  GSPLAT_CUDA_CHECK(cudaDeviceSynchronize());

  const int final_iters = completed_iters.load(std::memory_order_acquire);
  if (coordinator.interrupted() && cli.skip_export_on_cancel) {
#ifdef GSPLAT_DELIVERY_MODE
    log::delivery("Cancelled ({}/{})", final_iters, total_iters);
#else
    log::info("Training cancelled at {}/{}; skipping export", final_iters, total_iters);
#endif
    progress.emit({
        {"type", "cancelled"},
        {"stage", "training"},
        {"current_iteration", final_iters},
        {"total_iterations", total_iters},
    });
    prefetcher.close();
    log::flush();
    return coordinator.interrupted_exit_code();
  }

  if (cli.enable_eval) {
    log_eval_summary("Final Eval", *run_res);
  }

  progress.emit({
      {"type", "stage"},
      {"stage", "exporting"},
      {"current_iteration", final_iters},
      {"total_iterations", total_iters},
  });

  std::error_code dir_ec;
  std::filesystem::create_directories(cli.output_path, dir_ec);
  if (dir_ec) {
    const std::string err = "Failed to create output directory: " + path_to_utf8(cli.output_path);
    log::error("{}", err);
    progress.emit({{"type", "failed"}, {"stage", "exporting"}, {"error", err}});
    prefetcher.close();
    log::flush();
    return 1;
  }

  const std::string stem = sanitize_stem(cli.output_name);
  const bool has_background = loaded.config.use_skybox && !trainer.skybox().locked_closed_black;
  const uint64_t fg_count = static_cast<uint64_t>(trainer.model().active_count());
  const uint64_t bg_shell_count = has_background ? uint64_t{32 * 64} : uint64_t{0};
  const uint64_t bg_count = fg_count + bg_shell_count;

  nlohmann::json files_json = nlohmann::json::array();
  for (const ExportFormat fmt : cli.export_formats) {
    const std::string ext = (fmt == ExportFormat::SOG) ? ".sog" : ".ply";
    const std::filesystem::path fg_path = cli.output_path / utf8_to_path(stem + ext);
    Status exp_st = (fmt == ExportFormat::SOG)
                        ? write_sog(fg_path, trainer.model())
                        : write_splat_ply(fg_path, trainer.model(), loaded.config.sb_strip_on_export);
    if (!exp_st) {
      log::error("Export failed ({}): {}", path_to_utf8(fg_path), exp_st.error());
      progress.emit({{"type", "failed"}, {"stage", "exporting"}, {"error", exp_st.error()}});
      prefetcher.close();
      log::flush();
      return 1;
    }
    files_json.push_back({
        {"format", export_format_name(fmt)},
        {"with_background", false},
        {"path", path_to_utf8(fg_path)},
        {"gaussians", fg_count},
    });

    if (cli.export_background_variants && has_background) {
      const std::filesystem::path bg_path =
          cli.output_path / utf8_to_path(stem + "_with_background" + ext);
      Status bg_st = (fmt == ExportFormat::SOG)
                         ? write_sog_with_background(bg_path, trainer.model(), trainer.skybox())
                         : write_splat_ply_with_background(bg_path, trainer.model(), trainer.skybox());
      if (!bg_st) {
        log::error("Background export failed ({}): {}", path_to_utf8(bg_path), bg_st.error());
        progress.emit({{"type", "failed"}, {"stage", "exporting"}, {"error", bg_st.error()}});
        prefetcher.close();
        log::flush();
        return 1;
      }
      files_json.push_back({
          {"format", export_format_name(fmt)},
          {"with_background", true},
          {"path", path_to_utf8(bg_path)},
          {"gaussians", bg_count},
      });
    }
  }

#ifndef GSPLAT_DELIVERY_MODE
  if (!cli.save_checkpoint_path.empty()) {
    if (auto ckpt_st = write_resumable_checkpoint_atomic(
            cli.save_checkpoint_path, final_iters, loaded.config, loaded.cropbox, trainer);
        !ckpt_st) {
      log::error("Checkpoint save failed ({}): {}",
                 path_to_utf8(cli.save_checkpoint_path), ckpt_st.error());
      progress.emit({{"type", "failed"}, {"stage", "exporting"}, {"error", ckpt_st.error()}});
      prefetcher.close();
      log::flush();
      return 1;
    }
    log::info("Saved final checkpoint ({} iters) -> {}",
              final_iters, path_to_utf8(cli.save_checkpoint_path));
  }

  if (cli.enable_eval) {
    nlohmann::json ev_json = {
        {"iterations", final_iters},
        {"train_seconds", train_seconds},
        {"active_gaussians", fg_count},
        {"has_background", has_background},
        {"last_loss", last_loss},
        {"eval_all", loaded.config.eval_all},
    };
    append_eval_summary_json(ev_json, *run_res);
    std::ofstream ev_out(cli.output_path / "eval_summary.json", std::ios::binary | std::ios::trunc);
    if (ev_out) {
      const std::string dumped = ev_json.dump(2);
      ev_out.write(dumped.data(), static_cast<std::streamsize>(dumped.size()));
    }
  }
#endif

  progress.emit({
      {"type", "completed"},
      {"completed_iterations", static_cast<uint32_t>(final_iters)},
      {"has_background", has_background},
      {"files", files_json},
  });

#ifdef GSPLAT_DELIVERY_MODE
  log::delivery("Training completed ({} iterations, {} gaussians, {:.1f}s)",
                final_iters, fg_count, train_seconds);
#else
  log::info("Completed {} iterations in {:.2f}s ({} active gaussians)",
            final_iters, train_seconds, fg_count);
#endif

  prefetcher.close();
  log::flush();
  return 0;
}

int run_headless_eval_only(const ParsedCli& cli, int min_sm) {
  if (cli.data_path.empty()) {
    log::error("--eval-only requires --data-path");
    return 1;
  }

  apply_process_tuning();
  const auto gpu = preflight_gpu(min_sm, cli.gpu_device);
  if (!gpu.ok) {
    log::error("{}", gpu.error);
    return 1;
  }

  auto loaded_res = load_scene_bundle_and_dataset(
      cli.data_path, cli.config_path, cli.overrides,
      gpu.total_mem_bytes, gpu.free_mem_bytes);
  if (!loaded_res) {
    log::error("Failed to load scene: {}", loaded_res.error());
    return 1;
  }
  auto loaded = std::move(*loaded_res);

  std::filesystem::path model_path =
      !cli.checkpoint_path.empty() ? cli.checkpoint_path : cli.view_path;
  if (model_path.empty() && !cli.output_path.empty()) {
    for (const auto* cand : {"checkpoint.gsckpt", "splats.ply", "splats.sog"}) {
      std::error_code ec;
      const auto p = cli.output_path / cand;
      if (std::filesystem::is_regular_file(p, ec)) {
        model_path = p;
        break;
      }
    }
  }
  if (model_path.empty()) {
    log::error("--eval-only requires --checkpoint <path> or --view <path>");
    return 1;
  }

  GaussianModel model;
  SkyboxSH skybox;
  const bool is_checkpoint = has_extension_ci(model_path, ".gsckpt");
  bool use_eval_skybox = false;
  bool use_ppisp_eval = false;
  std::vector<float> ckpt_exp_ev;
  std::vector<float> ckpt_col_off;

  if (is_checkpoint) {
    auto ckpt = load_checkpoint(model_path);
    if (!ckpt) {
      log::error("Failed to load checkpoint: {}", ckpt.error());
      return 1;
    }
    TrainConfig eval_cfg{};
    std::string cfg_err;
    if (!restore_checkpoint_config(ckpt->config, ckpt->cropbox, cli, loaded, eval_cfg, cfg_err)) {
      log::error("{}", cfg_err);
      return 1;
    }
    loaded.config = eval_cfg;
    loaded.cropbox = ckpt->cropbox;
    model = std::move(ckpt->model);
    skybox = std::move(ckpt->skybox);
    use_eval_skybox = loaded.config.use_skybox && !skybox.locked_closed_black;
    if (loaded.config.use_exposure_correction && ckpt->has_appearance_state &&
        !ckpt->appearance.exposure_ev.empty()) {
      use_ppisp_eval = true;
      ckpt_exp_ev = std::move(ckpt->appearance.exposure_ev);
      ckpt_col_off = std::move(ckpt->appearance.color_offset);
    }
  } else if (has_extension_ci(model_path, ".sog")) {
    // Exported SOG is diffuse-only (no SB lobes or standalone SkyboxSH coefficients).
    if (auto st = read_sog(model_path, model, 0); !st) {
      log::error("Failed to load SOG: {}", st.error());
      return 1;
    }
  } else {
    // Exported PLY is diffuse-only (no SB lobes or standalone SkyboxSH coefficients).
    if (auto st = read_splat_ply(model_path, model, 0); !st) {
      log::error("Failed to load PLY: {}", st.error());
      return 1;
    }
  }

  DiffuseEvaluator evaluator;
  {
    std::string eval_warn;
    if (auto st = evaluator.preflight_perceptual_weights(cli.eval_weights_path, false, eval_warn);
        !st) {
      log::error("Perceptual eval weights preflight failed: {}", st.error());
      log::flush();
      return 1;
    }
    if (!eval_warn.empty()) {
      log::warn("{}", eval_warn);
    }
  }

  FramePrefetcher prefetcher;
  PrefetcherOptions pf_opts{};
  pf_opts.resize_factor = loaded.config.resize_factor;
  pf_opts.max_width = loaded.config.max_width;
  std::string pf_err;
  if (!prefetcher.init(loaded.dataset.frames, loaded.supervision_pack_path, pf_opts, pf_err)) {
    log::error("Failed to initialize frame prefetcher: {}", pf_err);
    return 1;
  }

  const std::vector<uint8_t> is_eval =
      compute_eval_split_mask(loaded.dataset.frames, loaded.config.test_every, loaded.config.eval_all);
  std::vector<uint32_t> eval_indices;
  std::vector<uint32_t> train_indices;
  eval_indices.reserve(loaded.dataset.frames.size());
  train_indices.reserve(loaded.dataset.frames.size());
  for (size_t i = 0; i < loaded.dataset.frames.size(); ++i) {
    if (loaded.config.eval_all || loaded.config.test_every <= 1 || is_eval[i]) {
      eval_indices.push_back(static_cast<uint32_t>(i));
    }
    if (loaded.config.eval_all || loaded.config.test_every <= 1 || !is_eval[i]) {
      train_indices.push_back(static_cast<uint32_t>(i));
    }
  }
  if (eval_indices.empty()) {
    eval_indices = train_indices;
  }

  PhaseArena arena;
  EvalOptions eval_opts{};
  eval_opts.mip_filter = loaded.config.use_mip_filter;
  eval_opts.tile_ray_sort = loaded.config.raster_tile_ray_sort;
  eval_opts.conservative_bounds = loaded.config.raster_conservative_bounds;
  auto ev_res = evaluate_dataset_views(
      evaluator, prefetcher, loaded.dataset.frames, eval_indices, train_indices,
      model, use_eval_skybox ? &skybox : nullptr,
      loaded.config.use_mask, use_ppisp_eval, ckpt_exp_ev, ckpt_col_off,
      loaded.config.sb_min_beta, eval_opts, arena, nullptr);
  evaluator.release_perceptual_gpu();
  if (!ev_res) {
    log::error("Eval-only failed: {}", ev_res.error());
    prefetcher.close();
    log::flush();
    return 1;
  }

  log_eval_summary(std::format("Eval-only ({})", path_to_utf8(model_path)), *ev_res);

#ifndef GSPLAT_DELIVERY_MODE
  if (!cli.output_path.empty()) {
    std::error_code dir_ec;
    std::filesystem::create_directories(cli.output_path, dir_ec);
    if (!dir_ec) {
      nlohmann::json ev_json = {
          {"model_path", path_to_utf8(model_path)},
          {"eval_all", loaded.config.eval_all},
          {"active_gaussians", static_cast<uint64_t>(model.active_count())},
          {"has_background", use_eval_skybox},
      };
      append_eval_summary_json(ev_json, *ev_res);
      const auto out_file = cli.output_path / "eval_only_summary.json";
      std::ofstream ev_out(out_file, std::ios::binary | std::ios::trunc);
      if (ev_out) {
        const std::string dumped = ev_json.dump(2);
        ev_out.write(dumped.data(), static_cast<std::streamsize>(dumped.size()));
        log::info("Wrote eval-only summary -> {}", path_to_utf8(out_file));
      }
    }
  }
#endif

  prefetcher.close();
  log::flush();
  return 0;
}

}  // namespace geosun::splat::app
