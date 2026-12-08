/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/headless_runner.hpp"

#include "app/headless_run_coordinator.hpp"
#include "app/runtime_context.hpp"
#include "core/error.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "core/scene.hpp"
#include "core/tensor.hpp"
#include "git_version.h"
#include "product_identity.hpp"
#include "training/trainer.hpp"
#include "training/training_setup.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

namespace lfs::app {

    namespace {

        class ProgressReporter {
        public:
            explicit ProgressReporter(std::filesystem::path path) : path_(std::move(path)) {}

            void emit(const nlohmann::json& payload) {
                if (path_.empty()) {
                    return;
                }
                std::lock_guard<std::mutex> lock(mutex_);
                if (!dir_created_) {
                    std::error_code ec;
                    if (const auto parent = path_.parent_path(); !parent.empty()) {
                        lfs::core::native_fs::create_directories(parent, ec);
                    }
                    dir_created_ = true;
                }
                std::ofstream out(path_, std::ios::app | std::ios::binary);
                if (!out) {
                    return;
                }
                const std::string line =
                    payload.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n";
                out.write(line.data(), static_cast<std::streamsize>(line.size()));
                out.flush();
            }

            void emit_throttled_progress(const int iter, const int total_iters) {
                if (path_.empty()) {
                    return;
                }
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

        [[nodiscard]] const char* format_name(const lfs::core::param::OutputFormat fmt) noexcept {
            switch (fmt) {
            case lfs::core::param::OutputFormat::PLY: return "ply";
            case lfs::core::param::OutputFormat::SOG: return "sog";
            default: return "other";
            }
        }

#ifdef GSPLAT_DELIVERY_MODE
        [[nodiscard]] std::string classify_delivery_init_error(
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
#endif

    } // namespace

    int run_headless_training(
        std::unique_ptr<lfs::core::param::TrainingParameters> params,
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
#endif
        apply_process_tuning();
        if (const auto gpu = preflight_gpu(min_sm, params->gpu_device); !gpu.ok) {
            progress.emit({{"type", "failed"}, {"stage", "loading"}, {"error", gpu.error}});
            teardown_and_exit(1, false);
        }

        install_image_loader(params->dataset.loading_params.use_cpu_memory);
        initialize_training_runtime();

        HeadlessRunCoordinator coordinator(params->cancel_event_name);
        progress.emit({{"type", "stage"}, {"stage", "loading"}});

        // Scene and trainer stay alive until flush_and_exit so CUDA allocations
        // are torn down explicitly through teardown_and_exit().
#ifdef GSPLAT_DELIVERY_MODE
        LOG_DELIVERY("Loading scene");
#endif
        lfs::core::Scene scene;
        if (const auto result = lfs::training::loadTrainingDataIntoScene(*params, scene); !result) {
#ifdef GSPLAT_DELIVERY_MODE
            const std::string err_msg = classify_delivery_init_error("Failed to load scene", result.error());
            LOG_ERROR("{}", err_msg);
            progress.emit({{"type", "failed"}, {"stage", "loading"}, {"error", err_msg}});
#else
            LOG_ERROR("Failed to load training data: {}", result.error());
            progress.emit({{"type", "failed"}, {"stage", "loading"}, {"error", result.error()}});
#endif
            teardown_and_exit(1, false);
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
            teardown_and_exit(coordinator.interrupted_exit_code(), true);
        }
        if (const auto result = lfs::training::initializeTrainingModel(*params, scene); !result) {
#ifdef GSPLAT_DELIVERY_MODE
            const std::string err_msg = classify_delivery_init_error("Failed to initialize scene", result.error());
            LOG_ERROR("{}", err_msg);
            progress.emit({{"type", "failed"}, {"stage", "loading"}, {"error", err_msg}});
#else
            LOG_ERROR("Failed to initialize model: {}", result.error());
            progress.emit({{"type", "failed"}, {"stage", "loading"}, {"error", result.error()}});
#endif
            teardown_and_exit(1, false);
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
            teardown_and_exit(coordinator.interrupted_exit_code(), true);
        }

        auto trainer = std::make_unique<lfs::training::Trainer>(scene);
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
            teardown_and_exit(1, false);
        }
        configure_lpips_preparer(*trainer, *params);
        lfs::core::Tensor::trim_memory_pool();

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
            const std::string err_msg = lfs::format_for_developer(result.error());
            LOG_ERROR("Training error: {}", err_msg);
#endif
            progress.emit({{"type", "failed"}, {"stage", "training"}, {"error", err_msg}});
            trainer->shutdown();
            static_cast<void>(trainer.release());
            teardown_and_exit(1, false);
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
            trainer->shutdown();
            static_cast<void>(trainer.release());
            teardown_and_exit(coordinator.interrupted_exit_code(), true);
        }

        const int cur_export_iter = trainer->get_current_iteration();
        const int total_export_iters = trainer->get_total_iterations();
        progress.emit({
            {"type", "stage"},
            {"stage", "exporting"},
            {"current_iteration", cur_export_iter},
            {"total_iterations", total_export_iters},
        });
        lfs::training::ExportFinalSummary export_summary;
        const auto exported = lfs::training::export_final_splats(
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
                teardown_and_exit(coordinator.interrupted_exit_code(), true);
            }
#ifdef GSPLAT_DELIVERY_MODE
            const std::string user_msg(exported.error().user_message());
            const std::string& err_msg = user_msg.empty() ? std::string("Export failed") : user_msg;
#else
            const std::string err_msg = lfs::format_for_developer(exported.error());
#endif
            LOG_ERROR("{}", err_msg);
            progress.emit({{"type", "failed"}, {"stage", "exporting"}, {"error", err_msg}});
            teardown_and_exit(1, false);
        }
#ifdef GSPLAT_DELIVERY_MODE
        LOG_DELIVERY("Completed ({} files exported)", export_summary.files.size());
#endif

        nlohmann::json files_json = nlohmann::json::array();
        for (const auto& f : export_summary.files) {
            files_json.push_back({
                {"format", format_name(f.format)},
                {"with_background", f.with_background},
                {"path", lfs::core::path_to_utf8(f.path)},
                {"gaussians", f.gaussian_count},
            });
        }
        progress.emit({
            {"type", "completed"},
            {"completed_iterations", export_summary.completed_iterations},
            {"has_background", export_summary.has_background},
            {"files", std::move(files_json)},
        });

        teardown_and_exit(coordinator.interrupted() ? coordinator.interrupted_exit_code() : 0, true);
    }

} // namespace lfs::app
