/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/headless_runner.hpp"

#include "app/headless_run_coordinator.hpp"
#include "app/progress_reporter.hpp"
#include "app/run_artifacts.hpp"
#include "app/runtime_context.hpp"
#include "core/environment.hpp"
#include "core/error.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "core/scene.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "git_version.h"
#include "io/loader.hpp"
#include "io/scene_bundle.hpp"
#include "io/scene_policy.hpp"
#include "product_identity.hpp"
#include "training/dataset.hpp"
#include "training/metrics/metrics.hpp"
#include "training/partition/partition_orchestrator.hpp"
#include "training/trainer.hpp"
#include "training/training_cropbox_mask.hpp"
#include "training/training_setup.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <fstream>
#include <memory>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <utility>

namespace geosun::splat::app {

    std::string classify_delivery_init_error(
        const std::string_view base_msg,
        const std::string_view detail) {
        std::string lower;
        lower.reserve(detail.size());
        for (const unsigned char c : detail) {
            lower.push_back(static_cast<char>(std::tolower(c)));
        }
        if (lower.find("out of memory") != std::string::npos ||
            lower.find("memoryallocation") != std::string::npos ||
            lower.find("cuda error: memory") != std::string::npos) {
            return std::string(base_msg) + " (insufficient GPU memory)";
        }
        if (lower.find("insufficient disk") != std::string::npos ||
            lower.find("disk space") != std::string::npos ||
            lower.find("no space") != std::string::npos) {
            return std::string(base_msg) + " (insufficient disk space)";
        }
        if (lower.find("corrupt") != std::string::npos ||
            lower.find("checksum") != std::string::npos ||
            lower.find("invalid dataset") != std::string::npos ||
            lower.find("invalid magic") != std::string::npos) {
            return std::string(base_msg) + " (invalid or corrupt dataset)";
        }
        if (lower.find("missing") != std::string::npos ||
            lower.find("not found") != std::string::npos ||
            lower.find("cannot open") != std::string::npos ||
            lower.find("does not exist") != std::string::npos) {
            return std::string(base_msg) + " (missing required file)";
        }
        return std::string(base_msg);
    }

    namespace {

        [[nodiscard]] const char* format_name(const geosun::splat::core::param::OutputFormat fmt) noexcept {
            switch (fmt) {
            case geosun::splat::core::param::OutputFormat::PLY: return "ply";
            case geosun::splat::core::param::OutputFormat::SOG: return "sog";
            }
            return "other";
        }

#ifndef GSPLAT_DELIVERY_MODE
        void log_headless_perf_summary(const geosun::splat::training::Trainer& trainer) {
            const auto prof = geosun::splat::core::environment::value("GSPLAT_GUT_PROFILE");
            if (!prof || prof->empty() || (*prof)[0] == '0') {
                return;
            }
            const auto ps = trainer.perf_snapshot();
            if (!ps.timing_valid) {
                return;
            }
            LOG_INFO(
                "[STEP_TIMING_EMA iter={} samples={} splats={}] fwd={:.2f}ms bwd={:.2f}ms loss={:.2f}ms "
                "optim={:.2f}ms densify_amort={:.2f}ms gpu_total={:.2f}ms wall={:.2f}ms prefetch={:.2f}ms",
                ps.sample_iter, ps.sample_count, ps.splat_count,
                ps.raster_fwd_ms, ps.raster_bwd_ms, ps.loss_ms,
                ps.optim_ms, ps.densify_amortized_ms, ps.total_ms,
                trainer.last_wall_step_ms(), trainer.last_prefetch_wait_ms());
        }
#endif

    } // namespace

    int run_headless_training(
        std::unique_ptr<geosun::splat::core::param::TrainingParameters> params,
        const int min_sm) {
        if (!params || params->dataset.data_path.empty()) {
            LOG_ERROR("Training requires --data-path");
            return 1;
        }
        params->optimization.headless = true;
        ProgressReporter progress(params->progress_file);

#ifdef GSPLAT_DELIVERY_MODE
        LOG_DELIVERY("{} started", GSPLAT_PRODUCT_NAME);
#else
        LOG_INFO("{} {} ({})", GSPLAT_PRODUCT_NAME, GIT_TAGGED_VERSION, GIT_COMMIT_HASH_SHORT);
        if (!params->optimization.config_file.empty()) {
            LOG_INFO("Using training config: {}", params->optimization.config_file);
        }
        if (!params->dataset.output_path.empty()) {
            if (const auto saved_cfg = RunArtifacts::save_run_config(params->dataset.output_path, *params);
                !saved_cfg) {
                LOG_WARN("Failed saving run config snapshot: {}", saved_cfg.error());
            }
        }
#endif
        apply_process_tuning();
        if (const auto gpu = preflight_gpu(min_sm, params->gpu_device); !gpu.ok) {
            progress.emit({{"type", "failed"}, {"stage", "loading"}, {"error", gpu.error}});
            teardown_and_exit(1);
        }

        install_image_loader(params->dataset.loading_params.use_cpu_memory);

        HeadlessRunCoordinator coordinator(params->cancel_event_name);
        progress.emit({{"type", "stage"}, {"stage", "loading"}});

        // Auto-route scenes exceeding single-GPU VRAM capacity into M3 spatial partitioning.
        // Small/medium scenes that fit natively on the active GPU stay on the single-block fast path.
        {
            geosun::splat::io::PartitionPolicyDecision part_decision;
            if (const auto bundle_res = geosun::splat::io::read_scene_bundle_cached(
                    params->dataset.data_path / "scene.dat");
                bundle_res.has_value() && *bundle_res != nullptr) {
                part_decision = geosun::splat::io::evaluate_partition_policy(*params, **bundle_res);
            }
#ifndef GSPLAT_DELIVERY_MODE
            else if (geosun::splat::core::environment::flag("GSPLAT_FORCE_PARTITION", false)) {
                geosun::splat::io::SceneBundle empty_bundle{};
                part_decision = geosun::splat::io::evaluate_partition_policy(*params, empty_bundle);
            }
#endif
            if (part_decision.use_partitioning) {
                if (std::ranges::find(params->export_formats,
                                      geosun::splat::core::param::OutputFormat::SOG) !=
                    params->export_formats.end()) {
                    const std::string err_msg =
                        "Partitioned training does not support SOG export yet; use --export ply";
                    LOG_ERROR("{}", err_msg);
                    progress.emit({{"type", "failed"}, {"stage", "loading"}, {"error", err_msg}});
                    teardown_and_exit(1);
                }
                const auto part_cfg =
                    geosun::splat::training::partition::build_partition_run_config(*params, part_decision);
#ifdef GSPLAT_DELIVERY_MODE
                LOG_DELIVERY("Training started");
                std::atomic<int> last_logged_bucket{-1};
#else
                if (params->save_checkpoint) {
                    LOG_WARN("--save-checkpoint is ignored for multi-block partitioned training; per-block resume artifacts are managed automatically");
                }
                LOG_INFO("Routing to spatial partitioning (reason={}, vram={:.1f} GiB, est_cap={}, single_gpu_cap={})",
                         part_decision.reason, part_decision.vram_gb,
                         part_decision.estimated_scene_cap, part_decision.single_gpu_max_cap);
#endif
                progress.emit({
                    {"type", "stage"},
                    {"stage", "training"},
                    {"current_iteration", 0},
                    {"total_iterations", 1000},
                });

                std::atomic<int> last_global_step{0};
                auto part_cb = [&progress, &last_global_step
#ifdef GSPLAT_DELIVERY_MODE
                                , &last_logged_bucket
#endif
                ](const geosun::splat::training::partition::PartitionProgressEvent& ev) {
                    // Map Stage-1 (0..150), Stage-2 blocks (150..950), Stitching (950..1000) to unified [0..1000].
                    int global_step = 0;
                    if (ev.stage == "stage1_coarse") {
                        const double f = ev.total_steps > 0
                                             ? std::clamp(static_cast<double>(ev.current_step) / ev.total_steps, 0.0, 1.0)
                                             : 0.0;
                        global_step = static_cast<int>(std::llround(f * 150.0));
                    } else if (ev.stage == "planning") {
                        global_step = 150;
                    } else if (ev.stage == "stage2_block" && ev.total_blocks > 0) {
                        const double bf = ev.total_steps > 0
                                              ? std::clamp(static_cast<double>(ev.current_step) / ev.total_steps, 0.0, 1.0)
                                              : 0.0;
                        const double frac =
                            (static_cast<double>(std::max(0, ev.block_index)) + bf) /
                            static_cast<double>(ev.total_blocks);
                        global_step = 150 + static_cast<int>(std::llround(std::clamp(frac, 0.0, 1.0) * 800.0));
                    } else if (ev.stage == "stitching") {
                        global_step = (ev.current_step >= ev.total_steps) ? 1000 : 960;
                    }
                    last_global_step.store(global_step, std::memory_order_relaxed);
                    progress.emit_throttled_progress(global_step, 1000);
#ifdef GSPLAT_DELIVERY_MODE
                    const int pct = std::clamp(global_step / 10, 0, 100);
                    const int bucket = pct / 10;
                    int prev = last_logged_bucket.load(std::memory_order_relaxed);
                    while (bucket > prev &&
                           !last_logged_bucket.compare_exchange_weak(prev, bucket, std::memory_order_relaxed)) {
                    }
                    if (bucket > prev) {
                        LOG_DELIVERY("Progress: {}%", bucket * 10);
                    }
#endif
                };

                const auto part_res = geosun::splat::training::partition::PartitionOrchestrator::run(
                    *params, part_cfg, std::move(part_cb), coordinator.stop_token());
                if (!part_res) {
                    if (coordinator.interrupted()) {
#ifdef GSPLAT_DELIVERY_MODE
                        LOG_DELIVERY("Cancelled");
#else
                        LOG_INFO("Partitioned training cancelled: {}", part_res.error());
#endif
                        progress.emit({
                            {"type", "cancelled"},
                            {"stage", "training"},
                            {"current_iteration", last_global_step.load(std::memory_order_relaxed)},
                            {"total_iterations", 1000},
                        });
                        teardown_and_exit(coordinator.interrupted_exit_code());
                    }
#ifdef GSPLAT_DELIVERY_MODE
                    const std::string err_msg = classify_delivery_init_error("Training failed", part_res.error());
                    LOG_ERROR("{}", err_msg);
                    progress.emit({{"type", "failed"}, {"stage", "training"}, {"error", err_msg}});
#else
                    LOG_ERROR("Partitioned training failed: {}", part_res.error());
                    progress.emit({{"type", "failed"}, {"stage", "training"}, {"error", part_res.error()}});
#endif
                    teardown_and_exit(1);
                }

#ifdef GSPLAT_DELIVERY_MODE
                LOG_DELIVERY("Completed ({} files exported)", part_res->export_summary.files.size());
#else
                LOG_INFO("Partitioned training completed: {} blocks (resumed={}), {} core splats, stage1={:.1f}s, stage2={:.1f}s",
                         part_res->blocks_total, part_res->blocks_resumed, part_res->total_core_splats,
                         part_res->stage1_seconds, part_res->stage2_seconds);
#endif
                nlohmann::json files_json = nlohmann::json::array();
                for (const auto& f : part_res->export_summary.files) {
                    files_json.push_back({
                        {"format", format_name(f.format)},
                        {"with_background", f.with_background},
                        {"path", geosun::splat::core::path_to_utf8(f.path)},
                        {"gaussians", f.gaussian_count},
                    });
                }
                progress.emit({
                    {"type", "completed"},
                    {"completed_iterations", part_res->export_summary.completed_iterations},
                    {"has_background", part_res->export_summary.has_background},
                    {"files", std::move(files_json)},
                });
                teardown_and_exit(0);
            }
        }

        // Scene and trainer stay alive until flush_and_exit so CUDA allocations
        // are torn down explicitly through teardown_and_exit().
#ifdef GSPLAT_DELIVERY_MODE
        LOG_DELIVERY("Loading scene");
#endif
        geosun::splat::core::Scene scene;
        if (const auto result = geosun::splat::training::loadTrainingDataIntoScene(*params, scene); !result) {
#ifdef GSPLAT_DELIVERY_MODE
            const std::string err_msg = classify_delivery_init_error("Failed to load scene", result.error());
            LOG_ERROR("{}", err_msg);
            progress.emit({{"type", "failed"}, {"stage", "loading"}, {"error", err_msg}});
#else
            LOG_ERROR("Failed to load training data: {}", result.error());
            progress.emit({{"type", "failed"}, {"stage", "loading"}, {"error", result.error()}});
#endif
            teardown_and_exit(1);
        }
        if (coordinator.interrupted()) {
#ifdef GSPLAT_DELIVERY_MODE
            LOG_DELIVERY("Cancelled during loading");
#else
            LOG_INFO("Training cancelled during scene loading");
#endif
            progress.emit({
                {"type", "cancelled"},
                {"stage", "loading"},
                {"current_iteration", 0},
                {"total_iterations", params->optimization.iterations},
            });
            teardown_and_exit(coordinator.interrupted_exit_code());
        }
        if (const auto result = geosun::splat::training::initializeTrainingModel(*params, scene); !result) {
#ifdef GSPLAT_DELIVERY_MODE
            const std::string err_msg = classify_delivery_init_error("Failed to initialize scene", result.error());
            LOG_ERROR("{}", err_msg);
            progress.emit({{"type", "failed"}, {"stage", "loading"}, {"error", err_msg}});
#else
            LOG_ERROR("Failed to initialize model: {}", result.error());
            progress.emit({{"type", "failed"}, {"stage", "loading"}, {"error", result.error()}});
#endif
            teardown_and_exit(1);
        }
        if (coordinator.interrupted()) {
#ifdef GSPLAT_DELIVERY_MODE
            LOG_DELIVERY("Cancelled during initialization");
#else
            LOG_INFO("Training cancelled during model initialization");
#endif
            progress.emit({
                {"type", "cancelled"},
                {"stage", "loading"},
                {"current_iteration", 0},
                {"total_iterations", params->optimization.iterations},
            });
            teardown_and_exit(coordinator.interrupted_exit_code());
        }

        auto trainer = std::make_unique<geosun::splat::training::Trainer>(scene);
        if (const auto result = trainer->initialize(*params); !result) {
#ifdef GSPLAT_DELIVERY_MODE
            const std::string err_msg = classify_delivery_init_error("Failed to initialize trainer", result.error());
            LOG_ERROR("{}", err_msg);
            progress.emit({{"type", "failed"}, {"stage", "loading"}, {"error", err_msg}});
#else
            LOG_ERROR("Failed to initialize trainer: {}", result.error());
            progress.emit({{"type", "failed"}, {"stage", "loading"}, {"error", result.error()}});
#endif
            trainer->shutdown();
            static_cast<void>(trainer.release());
            teardown_and_exit(1);
        }
        configure_lpips_preparer(*trainer, *params);
        geosun::splat::core::Tensor::trim_memory_pool();

#ifdef GSPLAT_DELIVERY_MODE
        std::atomic<int> last_logged_bucket{-1};
        trainer->set_progress_callback([&progress, &last_logged_bucket](const int iter, const int total_iters) {
            progress.emit_throttled_progress(iter, total_iters);
            if (total_iters > 0) {
                const int pct = std::clamp(
                    static_cast<int>((static_cast<long long>(iter) * 100LL) / total_iters),
                    0, 100);
                const int bucket = pct / 10;
                int prev = last_logged_bucket.load(std::memory_order_relaxed);
                while (bucket > prev &&
                       !last_logged_bucket.compare_exchange_weak(prev, bucket, std::memory_order_relaxed)) {
                }
                if (bucket > prev) {
                    LOG_DELIVERY("Progress: {}% ({}/{})", bucket * 10, iter, total_iters);
                }
            }
        });
        LOG_DELIVERY("Training started ({} iterations)", trainer->get_total_iterations());
#else
        trainer->set_progress_callback([&progress](const int iter, const int total_iters) {
            progress.emit_throttled_progress(iter, total_iters);
        });
#endif
        progress.emit({
            {"type", "stage"},
            {"stage", "training"},
            {"current_iteration", trainer->get_current_iteration()},
            {"total_iterations", trainer->get_total_iterations()},
        });

        if (const auto result = trainer->train(coordinator.stop_token()); !result) {
#ifdef GSPLAT_DELIVERY_MODE
            const std::string user_msg(result.error().user_message());
            const std::string& err_msg = user_msg.empty() ? std::string("Training failed") : user_msg;
            LOG_ERROR("{}", err_msg);
#else
            const std::string err_msg = geosun::splat::format_for_developer(result.error());
            LOG_ERROR("Training error: {}", err_msg);
#endif
            progress.emit({{"type", "failed"}, {"stage", "training"}, {"error", err_msg}});
            trainer->shutdown();
            static_cast<void>(trainer.release());
            teardown_and_exit(1);
        }

        if (coordinator.interrupted() && params->skip_export_on_cancel) {
            const int cur_iter = trainer->get_current_iteration();
            const int total_iters = trainer->get_total_iterations();
#ifdef GSPLAT_DELIVERY_MODE
            LOG_DELIVERY("Cancelled ({}/{})", cur_iter, total_iters);
#else
            LOG_INFO("Training cancelled at iteration {}/{}; skipping final export", cur_iter, total_iters);
#endif
            progress.emit({
                {"type", "cancelled"},
                {"stage", "training"},
                {"current_iteration", cur_iter},
                {"total_iterations", total_iters},
            });
#ifndef GSPLAT_DELIVERY_MODE
            log_headless_perf_summary(*trainer);
#endif
            trainer->shutdown();
            static_cast<void>(trainer.release());
            teardown_and_exit(coordinator.interrupted_exit_code());
        }

        const int cur_export_iter = trainer->get_current_iteration();
        const int total_export_iters = trainer->get_total_iterations();
#ifndef GSPLAT_DELIVERY_MODE
        log_headless_perf_summary(*trainer);
        if (params->save_checkpoint && !params->dataset.output_path.empty() && !coordinator.interrupted()) {
            std::error_code ec;
            geosun::splat::core::native_fs::create_directories(params->dataset.output_path, ec);
            const auto dst_ckpt = params->dataset.output_path / RunArtifacts::kDefaultCheckpointName;
            auto tmp_ckpt = dst_ckpt;
            tmp_ckpt += ".tmp";
            int saved_iter = cur_export_iter;
            {
                std::shared_lock<std::shared_mutex> rlock(trainer->getRenderMutex());
                trainer->flush_optimizer_lazy_steps();
                std::shared_lock<std::shared_mutex> mlock(trainer->getModelAccessMutex());
                const cudaError_t sync_err = cudaStreamSynchronize(trainer->trainingStream());
                if (sync_err != cudaSuccess) {
                    const std::string err_msg = std::string("CUDA stream synchronize failed before checkpoint save: ") +
                                                cudaGetErrorString(sync_err);
                    LOG_ERROR("{}", err_msg);
                    progress.emit({{"type", "failed"}, {"stage", "exporting"}, {"error", err_msg}});
                    trainer->shutdown();
                    static_cast<void>(trainer.release());
                    teardown_and_exit(1);
                }

                std::ofstream ofs;
                if (!geosun::splat::core::open_file_for_write(
                        tmp_ckpt, std::ios::out | std::ios::binary | std::ios::trunc, ofs)) {
                    const std::string err_msg = "Failed to open checkpoint file for writing: " +
                                                geosun::splat::core::path_to_utf8(tmp_ckpt);
                    LOG_ERROR("{}", err_msg);
                    progress.emit({{"type", "failed"}, {"stage", "exporting"}, {"error", err_msg}});
                    trainer->shutdown();
                    static_cast<void>(trainer.release());
                    teardown_and_exit(1);
                }
                const auto snap_params = trainer->getParams();
                saved_iter = trainer->get_progress_iteration();
                const auto ckpt_res = geosun::splat::training::serialize_checkpoint(
                    ofs,
                    saved_iter,
                    trainer->get_strategy(),
                    snap_params,
                    trainer->getBilateralGrid(),
                    trainer->getPPISP(),
                    trainer->getCalibrationCorrection(),
                    trainer->getSkybox(),
                    trainer->getCameraLightGrid(),
                    trainer->getCameraVeilingGlare());
                ofs.flush();
                ofs.close();
                if (!ckpt_res || !ofs) {
                    geosun::splat::core::native_fs::remove(tmp_ckpt, ec);
                    const std::string err_msg =
                        "Failed to serialize checkpoint '" + geosun::splat::core::path_to_utf8(dst_ckpt) + "': " +
                        (ckpt_res ? std::string("stream write error")
                                  : geosun::splat::format_for_developer(ckpt_res.error()));
                    LOG_ERROR("{}", err_msg);
                    progress.emit({{"type", "failed"}, {"stage", "exporting"}, {"error", err_msg}});
                    trainer->shutdown();
                    static_cast<void>(trainer.release());
                    teardown_and_exit(1);
                }
            }
            geosun::splat::core::native_fs::remove(dst_ckpt, ec);
            ec.clear();
            geosun::splat::core::native_fs::rename(tmp_ckpt, dst_ckpt, ec);
            if (ec) {
                const std::string err_msg =
                    "Failed to finalize checkpoint '" + geosun::splat::core::path_to_utf8(dst_ckpt) + "': " +
                    ec.message();
                LOG_ERROR("{}", err_msg);
                progress.emit({{"type", "failed"}, {"stage", "exporting"}, {"error", err_msg}});
                trainer->shutdown();
                static_cast<void>(trainer.release());
                teardown_and_exit(1);
            }
            LOG_INFO("Saved checkpoint '{}' (iter={})",
                     geosun::splat::core::path_to_utf8(dst_ckpt), saved_iter);
        }
#endif
        progress.emit({
            {"type", "stage"},
            {"stage", "exporting"},
            {"current_iteration", cur_export_iter},
            {"total_iterations", total_export_iters},
        });
        geosun::splat::training::ExportFinalSummary export_summary;
        const auto exported = geosun::splat::training::export_final_splats(
            *trainer, *params, &export_summary, coordinator.stop_token());
        trainer->shutdown();
        static_cast<void>(trainer.release());
        if (!exported) {
            if (coordinator.interrupted()) {
#ifdef GSPLAT_DELIVERY_MODE
                LOG_DELIVERY("Cancelled during export ({}/{})", cur_export_iter, total_export_iters);
#else
                LOG_INFO("Export cancelled at iteration {}/{}", cur_export_iter, total_export_iters);
#endif
                progress.emit({
                    {"type", "cancelled"},
                    {"stage", "exporting"},
                    {"current_iteration", cur_export_iter},
                    {"total_iterations", total_export_iters},
                });
                teardown_and_exit(coordinator.interrupted_exit_code());
            }
#ifdef GSPLAT_DELIVERY_MODE
            const std::string user_msg(exported.error().user_message());
            const std::string& err_msg = user_msg.empty() ? std::string("Export failed") : user_msg;
#else
            const std::string err_msg = geosun::splat::format_for_developer(exported.error());
#endif
            LOG_ERROR("{}", err_msg);
            progress.emit({{"type", "failed"}, {"stage", "exporting"}, {"error", err_msg}});
            teardown_and_exit(1);
        }
#ifdef GSPLAT_DELIVERY_MODE
        LOG_DELIVERY("Completed ({} files exported)", export_summary.files.size());
#endif

        nlohmann::json files_json = nlohmann::json::array();
        for (const auto& f : export_summary.files) {
            files_json.push_back({
                {"format", format_name(f.format)},
                {"with_background", f.with_background},
                {"path", geosun::splat::core::path_to_utf8(f.path)},
                {"gaussians", f.gaussian_count},
            });
        }
        progress.emit({
            {"type", "completed"},
            {"completed_iterations", export_summary.completed_iterations},
            {"has_background", export_summary.has_background},
            {"files", std::move(files_json)},
        });

        teardown_and_exit(coordinator.interrupted() ? coordinator.interrupted_exit_code() : 0);
    }

#ifndef GSPLAT_DELIVERY_MODE
    int run_headless_eval_only(
        std::unique_ptr<geosun::splat::core::param::TrainingParameters> params,
        const int min_sm) {
        if (!params || params->dataset.data_path.empty() || params->eval_only_model_path.empty()) {
            LOG_ERROR("Offline evaluation requires --data-path and --eval-only");
            return 1;
        }
        if (params->dataset.output_path.empty()) {
            LOG_ERROR("Offline evaluation requires --output-path");
            return 1;
        }
        params->optimization.headless = true;
        params->optimization.enable_eval = true;

        LOG_INFO("{} {} ({}) [eval-only]", GSPLAT_PRODUCT_NAME, GIT_TAGGED_VERSION, GIT_COMMIT_HASH_SHORT);
        LOG_INFO("Model: {}", geosun::splat::core::path_to_utf8(params->eval_only_model_path));
        LOG_INFO("Dataset: {}", geosun::splat::core::path_to_utf8(params->dataset.data_path));

        apply_process_tuning();
        if (const auto gpu = preflight_gpu(min_sm, params->gpu_device); !gpu.ok) {
            teardown_and_exit(1);
        }

        install_image_loader(params->dataset.loading_params.use_cpu_memory);

        geosun::splat::core::Scene scene;
        if (const auto result = geosun::splat::training::loadTrainingDataIntoScene(*params, scene); !result) {
            LOG_ERROR("Failed to load evaluation dataset: {}", result.error());
            teardown_and_exit(1);
        }

        auto cameras = scene.getActiveCameras();
        std::erase_if(cameras, [](const auto& cam) { return !cam || !cam->has_image(); });
        std::vector<std::shared_ptr<geosun::splat::core::Camera>> eval_cameras;
        eval_cameras.reserve(cameras.size());
        for (const auto& cam : cameras) {
            if (params->optimization.eval_all || cam->split() == geosun::splat::core::CameraSplit::Eval) {
                eval_cameras.push_back(cam);
            }
        }
        if (eval_cameras.empty()) {
            LOG_ERROR("No evaluation cameras selected (check --eval-all / --val-list / --test-every)");
            teardown_and_exit(1);
        }
        LOG_INFO("Offline evaluation cameras: {} / {}", eval_cameras.size(), cameras.size());

        if (const auto rs = geosun::splat::training::attach_rolling_shutter_from_dataset(
                params->dataset.data_path, eval_cameras);
            !rs) {
            LOG_ERROR("Failed to attach rolling shutter metadata: {}", rs.error());
            teardown_and_exit(1);
        }

        auto model_loader = geosun::splat::io::Loader::create();
        auto loaded_model = model_loader->load(params->eval_only_model_path);
        if (!loaded_model) {
            LOG_ERROR("Failed to load model '{}': {}",
                      geosun::splat::core::path_to_utf8(params->eval_only_model_path),
                      loaded_model.error().format());
            teardown_and_exit(1);
        }
        auto* splat_ptr = std::get_if<std::shared_ptr<geosun::splat::core::SplatData>>(&loaded_model->data);
        if (!splat_ptr || !*splat_ptr || (*splat_ptr)->size() == 0) {
            LOG_ERROR("Loaded file '{}' is not a non-empty splat model",
                      geosun::splat::core::path_to_utf8(params->eval_only_model_path));
            teardown_and_exit(1);
        }

        auto model_owned = ((*splat_ptr)->means_raw().device() == geosun::splat::core::Device::CUDA)
                               ? std::make_unique<geosun::splat::core::SplatData>(std::move(**splat_ptr))
                               : std::make_unique<geosun::splat::core::SplatData>((*splat_ptr)->to(geosun::splat::core::Device::CUDA));
        scene.setTrainingModel(std::move(model_owned));
        if (params->cropbox.has_value()) {
            if (const auto applied = geosun::splat::training::applyTrainingCropBox(*params, scene); !applied) {
                LOG_WARN("CropBox skipped during eval-only health check: {}", applied.error().user_message());
            }
        }
        const auto* eval_splat = scene.getTrainingModel();
        if (!eval_splat) {
            LOG_ERROR("Evaluation model unavailable from scene");
            teardown_and_exit(1);
        }

        const auto crop_geom = geosun::splat::training::resolve_training_cropbox_geom(scene);
        geosun::splat::training::write_splat_model_health(
            *eval_splat,
            crop_geom,
            params->dataset.output_path / "model_health.json",
            0,
            "eval_only");

        geosun::splat::training::DatasetConfig ds_cfg;
        ds_cfg.resize_factor = params->dataset.resize_factor;
        ds_cfg.max_width = params->dataset.max_width;
        ds_cfg.test_every = params->dataset.test_every;
        auto val_dataset = std::make_shared<geosun::splat::training::CameraDataset>(
            std::move(eval_cameras), ds_cfg, geosun::splat::training::CameraDataset::Split::ALL);

        geosun::splat::training::MetricsEvaluator evaluator(*params);
        evaluator.set_lpips_weights_preparer(make_lpips_weights_preparer());
        const glm::vec3 origin = scene.getTrainingDataOrigin();
        evaluator.set_training_origin({origin.x, origin.y, origin.z});

        geosun::splat::core::Camera::NormalPriorDecode normal_decode{};
        switch (params->optimization.normal_loss_space) {
        case geosun::splat::core::param::NormalLossSpace::CameraOpenGL:
            normal_decode.flip_yz = true;
            break;
        case geosun::splat::core::param::NormalLossSpace::World:
            normal_decode.world_space = true;
            break;
        case geosun::splat::core::param::NormalLossSpace::Auto:
        case geosun::splat::core::param::NormalLossSpace::CameraOpenCV:
            break;
        }
        evaluator.set_normal_prior_decode(normal_decode);

        if (!params->optimization.eval_mask.empty() && params->optimization.eval_mask != "none") {
            auto installed = evaluator.install_eval_mask_source();
            if (!installed) {
                LOG_ERROR("Failed to install eval mask: {}", installed.error().user_message());
                teardown_and_exit(1);
            }
        }

        const auto& bg_c = params->optimization.bg_color;
        auto background = geosun::splat::core::Tensor::from_vector(
            std::vector<float>{bg_c[0], bg_c[1], bg_c[2]},
            geosun::splat::core::TensorShape({3}),
            geosun::splat::core::Device::CUDA);
        auto image_loader = geosun::splat::training::make_eval_image_loader(*params);
        const auto metrics = evaluator.evaluate(0, *eval_splat, val_dataset, background, image_loader.get());
        evaluator.save_report();

        if (!metrics.valid || metrics.cancelled) {
            LOG_ERROR("Offline evaluation produced no valid metrics");
            teardown_and_exit(1);
        }
        LOG_INFO("Offline evaluation result: {}", metrics.to_string());
        teardown_and_exit(0);
    }
#endif

} // namespace geosun::splat::app
