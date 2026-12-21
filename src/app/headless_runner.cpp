/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/headless_runner.hpp"

#include "app/cli_parser.hpp"
#include "app/headless_run_coordinator.hpp"
#include "app/runtime_context.hpp"
#include "core/checkpoint_format.hpp"
#include "core/error.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/scene.hpp"
#include "core/splat_data.hpp"
#include "core/splat_mesh_settings.hpp"
#include "core/tensor.hpp"
#include "git_version.h"
#include "io/loader.hpp"
#include "product_identity.hpp"
#include "training/dataset.hpp"
#include "training/metrics/metrics.hpp"
#include "training/splat_mesh.hpp"
#include "training/trainer.hpp"
#include "training/training_cropbox_mask.hpp"
#include "training/training_setup.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <format>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <print>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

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

    namespace {

        constexpr std::string_view kMeshUsage =
            "usage:\n"
            "  GeosunSplat mesh <model.ply|model.sog|model.resume> -o <mesh.ply> -d <dataset> [options]\n"
            "\n"
            "Renders the model, fuses the depth into a surface, writes a vertex-colored PLY and,\n"
            "unless --no-texture, bakes the photos into an OSGB model at --osgb.\n"
            "A .resume model needs no -d; a splat file does, for the camera poses and colors.\n"
            "\n"
            "options:\n"
            "  -d, --data-path DIR        COLMAP dataset the model was trained on\n"
            "  -o, --output mesh.ply      destination PLY\n"
            "  --osgb DIR                 destination folder of the textured OSGB model; needed\n"
            "                             while the texture bake is on (see --no-texture)\n"
            "  --progress-file FILE       JSONL stage events (stage_start, stage_done, completed)\n"
            "  --no-texture               write the PLY only, without baking a texture or OSGB\n"
            "  --texel-size V             texel size on the surface; 0 derives it (default 0)\n"
            "  --texture-size N           texture page side (default 4096)\n"
            "  --lod-levels N             levels of detail per OSGB tile, 1-8 (default 6)\n"
            "  --texture-sharpen V        unsharp mask amount on the pages (default 0.5)\n"
            "  --local-seam-leveling      level the colors along the borders between view labels on a page\n"
            "  --keep-unobserved-faces    keep the faces no view colors\n"
            "  --voxel-size V             voxel size in scene units; 0 derives it (default 0)\n"
            "  --iso-threshold V          adaptive solid occupancy threshold, 0-1 (default 0.4)\n"
            "  --truncation V             half band around the surface; 0 derives it (default 0)\n"
            "  --fill-holes V             close holes with a shorter rim; 0 derives it (default 0)\n"
            "  --ear-cut-holes N          ear-clip rims with fewer edges; 0 uses the fan (default 50)\n"
            "  --full-weight-range V      views beyond this count less; 0 weighs them equally (default 1)\n"
            "  --view-stride N            fuse every Nth view (default 1)\n"
            "  --color-stride N           vertex colors from every Nth view (default 2)\n"
            "  --simplify-error V         surface deviation allowed when reducing faces; 0 derives it\n"
            "  --simplify-color-weight V  color weight against surface error (default 0.2)\n"
            "  --no-simplify-seam-thinning   keep the simplify piece seams untouched\n"
            "  --no-reproject-vertex-colors  keep the fused vertex colors after simplifying\n"
            "  --spurious-edge-factor V   drop faces with edges over the 95th percentile times V;\n"
            "                             0 disables this pass (default 30)\n"
            "  --spurious-component-factor V  drop components smaller than the 55th percentile\n"
            "                                 edge times V; 0 disables (default 10)\n"
            "  --no-clean-topology        skip the topology cleanup\n"
            "  --no-clean-non-manifold    skip the last non-manifold cleanup\n"
            "  --no-remove-spikes         keep vertices that hang off one face\n"
            "  --no-remove-isolated-small-components  keep small isolated components\n"
            "  --isolated-max-faces N     faces under which a component counts as small (default 150)\n"
            "  --isolated-neighbor-radius V  how far a component may lie from the rest, in voxels,\n"
            "                                and still count as beside it (default 5)\n"
            "  --keep-unobserved-faces    keep the patches no view sees, to measure them instead\n"
            "  --unobserved-visibility-texels  judge a face by its texels rather than its points\n"
            "  --unobserved-patch-points N  samples a view must hold, as a floor (default 2)\n"
            "  --unobserved-patch-share V   share of a face's samples a view must hold (default 0.28)\n"
            "  --no-cross-view-color      take every texel from its chosen view alone, without the blend\n"
            "  --adaptive-band-pixels V   adaptive band in pixel footprints (default 4)\n"
            "  --max-range V              ignore surfaces no view saw from closer; 0 = no limit\n"
            "  --render-width N           render and photo width limit (default 1600)\n"
            "  --from-mesh mesh.ply       use this mesh instead of extracting one\n"
            "  -h, --help\n";

        struct MeshCommandOptions {
            lfs::core::SplatMeshSettings settings;
            std::string model;
            std::string output;
            std::string osgb;
            std::vector<std::string> forwarded;
        };

        std::optional<std::string> forwarded_value(const std::vector<std::string>& args,
                                                   const std::string_view short_name,
                                                   const std::string_view long_name) {
            for (size_t i = 0; i < args.size(); ++i) {
                if (args[i] == short_name || args[i] == long_name) {
                    if (i + 1 < args.size())
                        return args[i + 1];
                } else if (args[i].starts_with(std::string(long_name) + "=")) {
                    return args[i].substr(long_name.size() + 1);
                }
            }
            return std::nullopt;
        }

        bool parse_mesh_command(int argc, const char* const* argv, MeshCommandOptions& options, std::string& error) {
            if (argc < 3) {
                error = "mesh needs a model file";
                return false;
            }
            std::vector<std::string> args(argv + 2, argv + argc);
            if (args.front() == "-h" || args.front() == "--help") {
                error = {};
                return false;
            }
            options.model = args.front();
            if (options.model.starts_with('-')) {
                error = "mesh: the model file comes first";
                return false;
            }
            for (size_t i = 1; i < args.size(); ++i) {
                std::string flag = args[i];
                std::optional<std::string> inline_value;
                if (const auto equals = flag.find('='); flag.starts_with("--") && equals != std::string::npos) {
                    inline_value = flag.substr(equals + 1);
                    flag.resize(equals);
                }
                const auto value = [&]() -> std::string {
                    if (inline_value)
                        return *inline_value;
                    if (i + 1 >= args.size())
                        throw std::invalid_argument(flag + " needs a value");
                    return args[++i];
                };
                try {
                    if (flag == "--voxel-size") {
                        options.settings.voxel_size = std::stof(value());
                    } else if (flag == "--truncation") {
                        options.settings.truncation = std::stof(value());
                    } else if (flag == "--fill-holes") {
                        options.settings.fill_hole_perimeter = std::stof(value());
                    } else if (flag == "--full-weight-range") {
                        options.settings.full_weight_range = std::stof(value());
                    } else if (flag == "--view-stride") {
                        options.settings.view_stride = std::max(1, std::stoi(value()));
                    } else if (flag == "--color-stride") {
                        options.settings.color_stride = std::max(1, std::stoi(value()));
                    } else if (flag == "--simplify-error") {
                        options.settings.simplify_error = std::stof(value());
                    } else if (flag == "--iso-threshold") {
                        options.settings.iso_threshold = std::clamp(std::stof(value()), 0.01f, 0.99f);
                    } else if (flag == "--ear-cut-holes") {
                        options.settings.ear_cut_holes = std::max(0, std::stoi(value()));
                    } else if (flag == "--simplify-color-weight") {
                        options.settings.simplify_color_weight = std::max(0.0f, std::stof(value()));
                    } else if (flag == "--spurious-edge-factor") {
                        options.settings.spurious_edge_factor = std::max(0.0f, std::stof(value()));
                    } else if (flag == "--spurious-component-factor") {
                        options.settings.spurious_component_factor = std::max(0.0f, std::stof(value()));
                    } else if (flag == "--isolated-max-faces") {
                        options.settings.isolated_component_max_faces = std::max(0, std::stoi(value()));
                    } else if (flag == "--isolated-neighbor-radius") {
                        options.settings.isolated_component_neighbor_radius = std::max(0.0f, std::stof(value()));
                    } else if (flag == "--adaptive-band-pixels") {
                        options.settings.adaptive_band_pixels = std::max(0.0f, std::stof(value()));
                    } else if (flag == "--no-simplify-seam-thinning") {
                        options.settings.simplify_seam_thinning = false;
                    } else if (flag == "--no-reproject-vertex-colors") {
                        options.settings.reproject_vertex_colors = false;
                    } else if (flag == "--no-clean-topology") {
                        options.settings.clean_topology = false;
                    } else if (flag == "--no-clean-non-manifold") {
                        options.settings.clean_non_manifold = false;
                    } else if (flag == "--no-remove-spikes") {
                        options.settings.remove_spikes = false;
                    } else if (flag == "--no-remove-isolated-small-components") {
                        options.settings.remove_isolated_small_components = 0;
                    } else if (flag == "--keep-unobserved-faces") {
                        options.settings.drop_unobserved_faces = false;
                    } else if (flag == "--unobserved-visibility-texels") {
                        options.settings.unobserved_visibility_texels = true;
                    } else if (flag == "--unobserved-patch-points") {
                        options.settings.unobserved_patch_points = std::max(1, std::stoi(value()));
                    } else if (flag == "--unobserved-patch-share") {
                        options.settings.unobserved_patch_share = std::clamp(std::stof(value()), 0.f, 1.f);
                    } else if (flag == "--no-cross-view-color") {
                        options.settings.texture_cross_view_color = false;
                    } else if (flag == "--max-range") {
                        options.settings.max_range = std::stof(value());
                    } else if (flag == "--render-width") {
                        options.settings.max_width = std::max(1, std::stoi(value()));
                    } else if (flag == "--from-mesh") {
                        options.settings.from_mesh = value();
                    } else if (flag == "-o" || flag == "--output" || flag == "--output-path") {
                        options.output = value();
                    } else if (flag == "--osgb") {
                        options.osgb = value();
                    } else if (flag == "--no-texture") {
                        options.settings.bake_texture = false;
                    } else if (flag == "--texel-size") {
                        options.settings.texel_size = std::max(0.0f, std::stof(value()));
                    } else if (flag == "--texture-size") {
                        options.settings.texture_size = std::clamp(std::stoi(value()), 256, 8192);
                    } else if (flag == "--lod-levels") {
                        options.settings.lod_levels = std::clamp(std::stoi(value()), 1, 8);
                    } else if (flag == "--texture-sharpen") {
                        options.settings.texture_sharpen = std::max(0.0f, std::stof(value()));
                    } else if (flag == "--local-seam-leveling") {
                        options.settings.texture_local_seam_leveling = true;
                    } else if (flag == "--keep-unobserved-faces") {
                        options.settings.drop_unobserved_faces = false;
                    } else {
                        options.forwarded.push_back(args[i]);
                        if (inline_value)
                            options.forwarded.back() += "=" + *inline_value;
                    }
                } catch (const std::exception& e) {
                    error = std::format("mesh: invalid {}: {}", flag, e.what());
                    return false;
                }
            }

            if (options.output.empty() || lfs::core::path_to_utf8(lfs::core::utf8_to_path(options.output).extension()) != ".ply") {
                error = "mesh needs -o <mesh.ply>";
                return false;
            }
            if (options.settings.bake_texture && options.osgb.empty()) {
                error = "mesh: the texture bake needs --osgb <folder>; pass --no-texture for the PLY only";
                return false;
            }
            return true;
        }

        bool is_checkpoint_model(const std::string& model) {
            return lfs::core::path_to_utf8(lfs::core::utf8_to_path(model).extension()) == ".resume";
        }

        int run_headless_mesh(std::unique_ptr<lfs::core::param::TrainingParameters> params,
                              const lfs::core::SplatMeshSettings& settings,
                              const std::filesystem::path& osgb_dir,
                              const bool checkpoint,
                              const int min_sm) {
            params->optimization.headless = true;
            apply_process_tuning();
            ProgressReporter reporter(params->progress_file);
            if (const auto gpu = preflight_gpu(min_sm); !gpu.ok) {
                LOG_ERROR("{}", gpu.error);
                teardown_and_exit(1, false);
            }
            install_image_loader(params->dataset.loading_params.use_cpu_memory);
            initialize_training_runtime();

            lfs::core::Scene scene;
            if (const auto result = lfs::training::loadTrainingDataIntoScene(*params, scene); !result) {
                LOG_ERROR("Failed to load training data: {}", result.error());
                teardown_and_exit(1, false);
            }
            if (const auto result = lfs::training::initializeTrainingModel(*params, scene); !result) {
                LOG_ERROR("Failed to load the model: {}", result.error());
                teardown_and_exit(1, false);
            }

            auto trainer = std::make_unique<lfs::training::Trainer>(scene);
            if (const auto result = trainer->initialize(*params); !result) {
                LOG_ERROR("Failed to initialize trainer: {}", result.error());
                trainer->shutdown();
                static_cast<void>(trainer.release());
                teardown_and_exit(1, false);
            }
            if (checkpoint) {
                if (const auto loaded = trainer->load_checkpoint(*params->resume_checkpoint); !loaded) {
                    LOG_ERROR("Failed to restore checkpoint state: {}", loaded.error());
                    trainer->shutdown();
                    static_cast<void>(trainer.release());
                    teardown_and_exit(1, false);
                }
            } else {
                auto& model = trainer->get_strategy_mutable().get_model();
                model.set_active_sh_degree(model.get_max_sh_degree());
            }

            const auto& dataset = trainer->train_dataset();
            std::vector<lfs::core::Camera*> cameras;
            if (dataset) {
                cameras.reserve(dataset->size());
                for (size_t i = 0; i < dataset->size(); ++i)
                    cameras.push_back(dataset->get_camera(i));
            }
            if (cameras.empty()) {
                LOG_ERROR("The dataset has no cameras; the mesh needs the views the model was trained on");
                trainer->shutdown();
                static_cast<void>(trainer.release());
                teardown_and_exit(1, false);
            }

            std::string current_stage;
            std::size_t stage_index = 0;
            std::chrono::steady_clock::time_point stage_started_at{};
            const auto close_stage = [&] {
                if (current_stage.empty())
                    return;
                const auto seconds =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - stage_started_at).count();
                reporter.emit({{"type", "stage_done"}, {"stage", current_stage},
                               {"stage_index", stage_index}, {"seconds", seconds}});
                current_stage.clear();
            };
            const auto progress = [&](const float, const std::string& stage) {
                if (stage == current_stage)
                    return true;
                close_stage();
                current_stage = stage;
                ++stage_index;
                stage_started_at = std::chrono::steady_clock::now();
                LOG_DELIVERY("Mesh: {}", stage);
                reporter.emit(
                    {{"type", "stage_start"}, {"stage", stage}, {"stage_index", stage_index}});
                return true;
            };
            std::optional<lfs::training::SplatMesh> mesh;
            try {
                const bool appearance_known = checkpoint && trainer->hasPPISP();
                mesh = lfs::training::extract_splat_mesh(
                    trainer->get_strategy_mutable().get_model(), cameras, settings, {},
                    progress, appearance_known ? trainer->getPPISP() : nullptr);
            } catch (const std::exception& e) {
                LOG_ERROR("Mesh extraction failed: {}", e.what());
                reporter.emit({{"type", "failed"}, {"stage", current_stage}, {"error", e.what()}});
                trainer->shutdown();
                static_cast<void>(trainer.release());
                teardown_and_exit(1, false);
            }
            close_stage();

            std::error_code ec;
            const auto parent = params->mesh_output.parent_path();
            if (!parent.empty())
                lfs::core::native_fs::create_directories(parent, ec);
            lfs::training::write_splat_mesh_ply(*mesh, params->mesh_output);
            const auto seconds = mesh->seconds_render + mesh->seconds_fusion + mesh->seconds_extract +
                                 mesh->seconds_color + mesh->seconds_simplify;
            LOG_DELIVERY("Mesh written to {}: {} vertices, {} faces, {} views, {}s",
                         lfs::core::path_to_utf8(params->mesh_output), mesh->vertices.size(), mesh->faces.size(),
                         mesh->views, seconds);
            size_t tiles = 0;
            if (mesh->tiled) {
                for (const auto& level : mesh->tiled->levels)
                    if (level.level == 0)
                        ++tiles;
                lfs::training::write_splat_mesh_osgb(*mesh->tiled, osgb_dir);
                LOG_DELIVERY("OSGB model written to {} ({} tiles, {} level files)",
                             lfs::core::path_to_utf8(osgb_dir), tiles, mesh->tiled->levels.size());
            }
            reporter.emit({{"type", "completed"},
                           {"output", lfs::core::path_to_utf8(params->mesh_output)},
                           {"vertices", mesh->vertices.size()},
                           {"faces", mesh->faces.size()},
                           {"views", mesh->views},
                           {"seconds", seconds},
                           {"osgb", mesh->tiled ? lfs::core::path_to_utf8(osgb_dir) : std::string()},
                           {"tiles", tiles},
                           {"level_files", mesh->tiled ? mesh->tiled->levels.size() : 0}});
            trainer->shutdown();
            static_cast<void>(trainer.release());
            teardown_and_exit(0, true);
        }

    } // namespace

    int run_mesh_command(const int argc, const char* const* argv, const int min_sm) {
        if (argc >= 3 && (std::string_view(argv[2]) == "-h" || std::string_view(argv[2]) == "--help")) {
            std::print("{}", kMeshUsage);
            return 0;
        }

        MeshCommandOptions options;
        std::string error;
        if (!parse_mesh_command(argc, argv, options, error)) {
            if (!error.empty())
                std::print(stderr, "Error: {}\n\n{}", error, kMeshUsage);
            return error.empty() ? 0 : 1;
        }
        const auto output_path = lfs::core::utf8_to_path(options.output);
        const auto output_absolute = std::filesystem::absolute(output_path);
        const bool checkpoint = is_checkpoint_model(options.model);

        std::unique_ptr<lfs::core::param::TrainingParameters> params;
        if (checkpoint) {
            auto checkpoint_params = lfs::core::load_checkpoint_params(lfs::core::utf8_to_path(options.model));
            if (!checkpoint_params) {
                LOG_ERROR("Failed to read checkpoint parameters: {}", checkpoint_params.error());
                return 1;
            }
            params = std::make_unique<lfs::core::param::TrainingParameters>(std::move(*checkpoint_params));
            if (const auto data = forwarded_value(options.forwarded, "-d", "--data-path")) {
                params->dataset.data_path = lfs::core::utf8_to_path(*data);
            }
            if (params->dataset.data_path.empty()) {
                LOG_ERROR("A .resume checkpoint without a dataset path needs -d <dataset>");
                return 1;
            }
            params->resume_checkpoint = lfs::core::utf8_to_path(options.model);
            params->dataset.output_path = output_absolute.parent_path();
        } else {
            // The model is handed in after parsing: the delivery build's restricted parser knows no --init.
            std::vector<std::string> training_args{
                argv[0], "--headless",
                "-o", lfs::core::path_to_utf8(output_absolute.parent_path())};
            training_args.insert(training_args.end(), options.forwarded.begin(), options.forwarded.end());
            std::vector<const char*> training_argv;
            training_argv.reserve(training_args.size());
            for (const auto& arg : training_args)
                training_argv.push_back(arg.c_str());
            auto parsed = lfs::app::parse_cli(static_cast<int>(training_argv.size()), training_argv.data(), false);
            if (!parsed) {
                LOG_ERROR("{}", parsed.error());
                return 1;
            }
            if (parsed->mode != AppMode::HeadlessTrain) {
                LOG_ERROR("mesh needs a dataset and a model file");
                return 1;
            }
            params = std::move(parsed->params);
            const auto model_path = std::filesystem::absolute(lfs::core::utf8_to_path(options.model));
            if (!lfs::core::native_fs::exists(model_path)) {
                LOG_ERROR("The model file does not exist: {}", lfs::core::path_to_utf8(model_path));
                return 1;
            }
            params->init_path = lfs::core::path_to_utf8(model_path);
        }

        params->mesh_settings = options.settings;
        params->mesh_output = output_absolute;
        const auto osgb_dir = options.osgb.empty()
                                  ? std::filesystem::path{}
                                  : std::filesystem::absolute(lfs::core::utf8_to_path(options.osgb));
        return run_headless_mesh(std::move(params), options.settings, osgb_dir, checkpoint, min_sm);
    }

#ifndef GSPLAT_DELIVERY_MODE
    int run_headless_eval_only(
        std::unique_ptr<lfs::core::param::TrainingParameters> params,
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
        LOG_INFO("Model: {}", lfs::core::path_to_utf8(params->eval_only_model_path));
        LOG_INFO("Dataset: {}", lfs::core::path_to_utf8(params->dataset.data_path));

        apply_process_tuning();
        if (const auto gpu = preflight_gpu(min_sm, params->gpu_device); !gpu.ok) {
            teardown_and_exit(1, false);
        }

        install_image_loader(params->dataset.loading_params.use_cpu_memory);
        initialize_training_runtime();

        lfs::core::Scene scene;
        if (const auto result = lfs::training::loadTrainingDataIntoScene(*params, scene); !result) {
            LOG_ERROR("Failed to load evaluation dataset: {}", result.error());
            teardown_and_exit(1, false);
        }

        auto cameras = scene.getActiveCameras();
        std::erase_if(cameras, [](const auto& cam) { return !cam || !cam->has_image(); });
        std::vector<std::shared_ptr<lfs::core::Camera>> eval_cameras;
        eval_cameras.reserve(cameras.size());
        for (const auto& cam : cameras) {
            if (params->optimization.eval_all || cam->split() == lfs::core::CameraSplit::Eval) {
                eval_cameras.push_back(cam);
            }
        }
        if (eval_cameras.empty()) {
            LOG_ERROR("No evaluation cameras selected (check --eval-all / --val-list / --test-every)");
            teardown_and_exit(1, false);
        }
        LOG_INFO("Offline evaluation cameras: {} / {}", eval_cameras.size(), cameras.size());

        if (const auto rs = lfs::training::attach_rolling_shutter_from_dataset(
                params->dataset.data_path, params->optimization.undistort, eval_cameras);
            !rs) {
            LOG_ERROR("Failed to attach rolling shutter metadata: {}", rs.error());
            teardown_and_exit(1, false);
        }

        auto model_loader = lfs::io::Loader::create();
        auto loaded_model = model_loader->load(params->eval_only_model_path);
        if (!loaded_model) {
            LOG_ERROR("Failed to load model '{}': {}",
                      lfs::core::path_to_utf8(params->eval_only_model_path),
                      loaded_model.error().format());
            teardown_and_exit(1, false);
        }
        auto* splat_ptr = std::get_if<std::shared_ptr<lfs::core::SplatData>>(&loaded_model->data);
        if (!splat_ptr || !*splat_ptr || (*splat_ptr)->size() == 0) {
            LOG_ERROR("Loaded file '{}' is not a non-empty splat model",
                      lfs::core::path_to_utf8(params->eval_only_model_path));
            teardown_and_exit(1, false);
        }

        auto model_owned = ((*splat_ptr)->means_raw().device() == lfs::core::Device::CUDA)
                               ? std::make_unique<lfs::core::SplatData>(std::move(**splat_ptr))
                               : std::make_unique<lfs::core::SplatData>((*splat_ptr)->to(lfs::core::Device::CUDA));
        const auto model_id = scene.addSplat("eval_model", std::move(model_owned));
        if (model_id == lfs::core::NULL_NODE) {
            LOG_ERROR("Failed to register evaluation model in scene");
            teardown_and_exit(1, false);
        }
        scene.setTrainingModelNode(model_id);
        if (params->cropbox.has_value()) {
            if (const auto applied = lfs::training::applyTrainingCropBox(*params, scene); !applied) {
                LOG_WARN("CropBox skipped during eval-only health check: {}", applied.error().user_message());
            }
        }
        const auto* eval_splat = scene.getTrainingModel();
        if (!eval_splat) {
            LOG_ERROR("Evaluation model unavailable from scene");
            teardown_and_exit(1, false);
        }

        const auto crop_geom = lfs::training::resolve_training_cropbox_geom(scene);
        lfs::training::write_splat_model_health(
            *eval_splat,
            crop_geom,
            params->dataset.output_path / "model_health.json",
            0,
            "eval_only");

        lfs::training::DatasetConfig ds_cfg;
        ds_cfg.resize_factor = params->dataset.resize_factor;
        ds_cfg.max_width = params->dataset.max_width;
        ds_cfg.test_every = params->dataset.test_every;
        auto val_dataset = std::make_shared<lfs::training::CameraDataset>(
            std::move(eval_cameras), ds_cfg, lfs::training::CameraDataset::Split::ALL);

        lfs::training::MetricsEvaluator evaluator(*params);
        evaluator.set_lpips_weights_preparer(make_lpips_weights_preparer());
        const glm::vec3 origin = scene.getTrainingDataOrigin();
        evaluator.set_training_origin({origin.x, origin.y, origin.z});

        lfs::core::Camera::NormalPriorDecode normal_decode{};
        switch (params->optimization.normal_loss_space) {
        case lfs::core::param::NormalLossSpace::CameraOpenGL:
            normal_decode.flip_yz = true;
            break;
        case lfs::core::param::NormalLossSpace::World:
            normal_decode.world_space = true;
            break;
        case lfs::core::param::NormalLossSpace::Auto:
        case lfs::core::param::NormalLossSpace::CameraOpenCV:
            break;
        }
        evaluator.set_normal_prior_decode(normal_decode);

        if (!params->optimization.eval_mask.empty()) {
            auto installed = evaluator.install_eval_mask_source({origin.x, origin.y, origin.z});
            if (!installed) {
                LOG_ERROR("Failed to install eval mask: {}", installed.error().user_message());
                teardown_and_exit(1, false);
            }
        }

        const auto& bg_c = params->optimization.bg_color;
        auto background = lfs::core::Tensor::from_vector(
            std::vector<float>{bg_c[0], bg_c[1], bg_c[2]},
            lfs::core::TensorShape({3}),
            lfs::core::Device::CUDA);
        auto image_loader = lfs::training::make_eval_image_loader(*params);
        const auto metrics = evaluator.evaluate(0, *eval_splat, val_dataset, background, image_loader.get());
        evaluator.save_report();

        if (!metrics.valid || metrics.cancelled) {
            LOG_ERROR("Offline evaluation produced no valid metrics");
            teardown_and_exit(1, false);
        }
        LOG_INFO("Offline evaluation result: {}", metrics.to_string());
        teardown_and_exit(0, true);
    }
#endif

} // namespace lfs::app
