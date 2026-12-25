/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/mesh_runner.hpp"

#ifdef GSPLAT_ENABLE_MESH

#include "app/headless_run_coordinator.hpp"
#include "app/headless_runner.hpp"
#include "app/progress_reporter.hpp"
#include "app/runtime_context.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "git_version.h"
#include "mesh/mesh_input.hpp"
#include "mesh/mesh_pipeline.hpp"
#include "product_identity.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <format>
#include <mutex>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>

namespace geosun::splat::app {

    namespace {

        constexpr std::string_view mesh_stage_name(const mesh::MeshStage stage) noexcept {
            switch (stage) {
            case mesh::MeshStage::Loading: return "loading";
            case mesh::MeshStage::Extracting: return "extracting";
            case mesh::MeshStage::Cleaning: return "cleaning";
            case mesh::MeshStage::Tiling: return "tiling";
            case mesh::MeshStage::Unwrapping: return "unwrapping";
            case mesh::MeshStage::Baking: return "baking";
            case mesh::MeshStage::Exporting: return "exporting";
            }
            return "loading";
        }

        [[nodiscard]] bool has_ply_extension(const std::filesystem::path& path) {
            std::string ext = core::path_to_utf8(path.extension());
            std::transform(ext.begin(), ext.end(), ext.begin(), [](const unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            return ext == ".ply";
        }

        [[nodiscard]] std::filesystem::path normalize_dir_no_trailing_sep(
            const std::filesystem::path& path) {
            std::filesystem::path norm = path.lexically_normal();
            if (norm.empty()) {
                return norm;
            }
            const std::filesystem::path root = norm.root_path();
            while (norm != root && !norm.has_filename()) {
                const std::filesystem::path trimmed = norm.parent_path();
                if (trimmed == norm) {
                    break;
                }
                norm = trimmed;
            }
            return norm;
        }

        [[nodiscard]] std::filesystem::path resolve_page_scratch_dir(
            const std::filesystem::path& output_dir) {
            const std::filesystem::path norm = normalize_dir_no_trailing_sep(output_dir);
            if (norm.empty()) {
                return std::filesystem::path(".");
            }
            const std::filesystem::path parent = norm.parent_path();
            if (!parent.empty() && parent != norm.root_path()) {
                return parent;
            }
            return norm;
        }

        [[nodiscard]] std::string format_mesh_error(
            const std::string_view base_msg,
            const std::string_view detail) {
#ifdef GSPLAT_DELIVERY_MODE
            return classify_delivery_init_error(base_msg, detail);
#else
            (void)base_msg;
            return std::string(detail);
#endif
        }

        class ScopedCancelBridge {
        public:
            ScopedCancelBridge(const HeadlessRunCoordinator& coordinator, std::stop_source& stop_source)
                : thread_([&coordinator, &stop_source](const std::stop_token watcher_stop) {
                      std::mutex wait_mutex;
                      std::condition_variable_any cv;
                      std::unique_lock<std::mutex> lock(wait_mutex);
                      while (!watcher_stop.stop_requested()) {
                          if (coordinator.interrupted()) {
                              stop_source.request_stop();
                              return;
                          }
                          (void)cv.wait_for(
                              lock,
                              watcher_stop,
                              std::chrono::milliseconds(50),
                              [] { return false; });
                      }
                  }) {}

            ~ScopedCancelBridge() {
                thread_.request_stop();
                if (thread_.joinable()) {
                    thread_.join();
                }
            }

            ScopedCancelBridge(const ScopedCancelBridge&) = delete;
            ScopedCancelBridge& operator=(const ScopedCancelBridge&) = delete;

        private:
            std::jthread thread_;
        };

        struct MeshExitOutcome {
            int code = 1;
            bool clean = false;
        };

    } // namespace

    int run_headless_mesh(const ParsedCli& cli, const int min_sm) {
        if (!cli.mesh_settings.has_value() || cli.mesh_model_path.empty() ||
            cli.data_path.empty() || cli.output_path.empty()) {
            LOG_ERROR("Mesh generation requires --model, --data-path, and --output-path");
            return 1;
        }

        MeshExitOutcome outcome{};
        {
            ProgressReporter progress(cli.mesh_progress_file);
            std::atomic<mesh::MeshStage> last_stage{mesh::MeshStage::Loading};

#ifdef GSPLAT_DELIVERY_MODE
            LOG_DELIVERY("{} mesh started", GSPLAT_PRODUCT_NAME);
#else
            LOG_INFO("{} {} ({}) [mesh]", GSPLAT_PRODUCT_NAME, GIT_TAGGED_VERSION, GIT_COMMIT_HASH_SHORT);
#endif
            apply_process_tuning();
            if (const auto gpu = preflight_gpu(min_sm, cli.mesh_gpu_device); !gpu.ok) {
                progress.emit_failed("loading", gpu.error);
                outcome = {1, false};
            } else {
                install_image_loader(core::param::LoadingParams{}.use_cpu_memory);

                try {
                    HeadlessRunCoordinator coordinator(cli.mesh_cancel_event);
                    std::stop_source stop_source;
                    ScopedCancelBridge cancel_bridge(coordinator, stop_source);

                    mesh::SplatMeshSettings settings = *cli.mesh_settings;
                    const bool is_ply_file =
                        settings.format == mesh::MeshOutputFormat::Ply && has_ply_extension(cli.output_path);
                    const std::filesystem::path output_dir =
                        is_ply_file ? cli.output_path.parent_path() : cli.output_path;

                    bool output_ready = true;
                    if (!output_dir.empty()) {
                        std::error_code ec;
                        core::native_fs::create_directories(output_dir, ec);
                        if (ec) {
                            const std::string detail = std::format(
                                "Failed to create output directory '{}': {}",
                                core::path_to_utf8(output_dir), ec.message());
                            const std::string err_msg = format_mesh_error("Failed to prepare output", detail);
                            LOG_ERROR("{}", err_msg);
                            progress.emit_failed("loading", err_msg);
                            outcome = {1, false};
                            output_ready = false;
                        }
                    }

                    if (output_ready) {
                        if (settings.page_scratch_dir.empty()) {
                            settings.page_scratch_dir = resolve_page_scratch_dir(output_dir);
                        }

                        last_stage.store(mesh::MeshStage::Loading, std::memory_order_release);
                        progress.emit_stage("loading");

#ifdef GSPLAT_DELIVERY_MODE
                        constexpr bool kDeliveryMode = true;
                        LOG_DELIVERY("Loading scene");
#else
                        constexpr bool kDeliveryMode = false;
#endif
                        auto scene_res = mesh::load_mesh_input(
                            cli.mesh_model_path, cli.data_path, settings, kDeliveryMode);
                        if (!scene_res) {
                            if (coordinator.interrupted()) {
#ifdef GSPLAT_DELIVERY_MODE
                                LOG_DELIVERY("Cancelled during loading");
#else
                                LOG_INFO("Mesh generation cancelled during loading");
#endif
                                progress.emit_cancelled("loading");
                                outcome = {coordinator.interrupted_exit_code(), true};
                            } else {
                                const std::string err_msg =
                                    format_mesh_error("Failed to load mesh input", scene_res.error());
                                LOG_ERROR("{}", err_msg);
                                progress.emit_failed("loading", err_msg);
                                outcome = {1, false};
                            }
                        } else if (coordinator.interrupted()) {
#ifdef GSPLAT_DELIVERY_MODE
                            LOG_DELIVERY("Cancelled during loading");
#else
                            LOG_INFO("Mesh generation cancelled during loading");
#endif
                            progress.emit_cancelled("loading");
                            outcome = {coordinator.interrupted_exit_code(), true};
                        } else {
                            std::mutex cb_mutex;
                            mesh::MeshStage emitted_stage = mesh::MeshStage::Loading;
                            auto on_progress = [&](const mesh::MeshProgressEvent& ev) {
                                std::lock_guard<std::mutex> lock(cb_mutex);
                                last_stage.store(ev.stage, std::memory_order_release);
                                const std::string_view stage_str = mesh_stage_name(ev.stage);
                                if (ev.stage != emitted_stage) {
                                    progress.emit_stage(stage_str);
                                    emitted_stage = ev.stage;
                                }
                                progress.emit_throttled_percent(stage_str, ev.percent);
                            };

                            auto build_res = mesh::run_mesh_pipeline(
                                *scene_res, cli.output_path, settings, on_progress, stop_source.get_token());
                            const std::string_view cur_stage =
                                mesh_stage_name(last_stage.load(std::memory_order_acquire));

                            if (!build_res) {
                                if (coordinator.interrupted()) {
#ifdef GSPLAT_DELIVERY_MODE
                                    LOG_DELIVERY("Cancelled during {}", cur_stage);
#else
                                    LOG_INFO("Mesh generation cancelled during {}", cur_stage);
#endif
                                    progress.emit_cancelled(cur_stage);
                                    outcome = {coordinator.interrupted_exit_code(), true};
                                } else {
                                    const std::string err_msg =
                                        format_mesh_error("Mesh generation failed", build_res.error());
                                    LOG_ERROR("{}", err_msg);
                                    progress.emit_failed(cur_stage, err_msg);
                                    outcome = {1, false};
                                }
                            } else if (coordinator.interrupted()) {
#ifdef GSPLAT_DELIVERY_MODE
                                LOG_DELIVERY("Cancelled during {}", cur_stage);
#else
                                LOG_INFO("Mesh generation cancelled during {}", cur_stage);
#endif
                                progress.emit_cancelled(cur_stage);
                                outcome = {coordinator.interrupted_exit_code(), true};
                            } else {
                                progress.emit_completed(
                                    build_res->osgb_path, build_res->osgb_dir, build_res->ply_path);
#ifdef GSPLAT_DELIVERY_MODE
                                LOG_DELIVERY("Mesh generation completed");
#else
                                LOG_INFO("Mesh generation completed in {:.2f}s (faces={} nodes={} pages={})",
                                         build_res->stats.elapsed_seconds,
                                         build_res->stats.final_faces,
                                         build_res->stats.hlod_node_count,
                                         build_res->stats.texture_page_count);
#endif
                                outcome = {0, true};
                            }
                        }
                    }
                } catch (const std::exception& e) {
                    const std::string_view cur_stage =
                        mesh_stage_name(last_stage.load(std::memory_order_acquire));
                    const std::string err_msg = format_mesh_error("Mesh generation failed", e.what());
                    LOG_ERROR("{}", err_msg);
                    progress.emit_failed(cur_stage, err_msg);
                    outcome = {1, false};
                } catch (...) {
                    const std::string_view cur_stage =
                        mesh_stage_name(last_stage.load(std::memory_order_acquire));
                    const std::string err_msg = "Mesh generation failed (unexpected error)";
                    LOG_ERROR("{}", err_msg);
                    progress.emit_failed(cur_stage, err_msg);
                    outcome = {1, false};
                }
            }
        }

        teardown_and_exit(outcome.code, outcome.clean);
    }

} // namespace geosun::splat::app

#endif
