/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/gui_entry.hpp"

#include "app/runtime_context.hpp"
#include "app/training_session.hpp"
#include "core/executable_path.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "gui/app_context.hpp"
#include "gui/command_palette.hpp"
#include "gui/confirm_modals.hpp"
#include "gui/cuda_renderer.hpp"
#include "gui/d3d11_host.hpp"
#include "gui/export_modal.hpp"
#include "gui/gui_helpers.hpp"
#include "gui/image_compare.hpp"
#ifdef GSPLAT_ENABLE_MESH
#include "gui/mesh_modal.hpp"
#endif
#include "gui/nav_camera.hpp"
#include "gui/outliner_panel.hpp"
#include "gui/params_panel.hpp"
#include "gui/sidebar_panel.hpp"
#include "gui/start_train_modal.hpp"
#include "gui/status_bar.hpp"
#include "gui/telemetry_dock.hpp"
#include "gui/theme.hpp"
#include "gui/title_bar.hpp"
#include "gui/toast_overlay.hpp"
#include "gui/ui_state.hpp"
#include "gui/viewport_bridge.hpp"
#include "gui/viewport_stage.hpp"

#include <cuda_runtime.h>
#include <imgui.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <format>
#include <string>

namespace geosun::splat::gui {

    int run_gui(GuiLaunchOptions options) {
        detachOwnedConsoleIfExplorerLaunch();

        app::apply_process_tuning();
        app::initialize_process_diagnostics();

        const std::optional<int> requested_gpu =
            options.initial_params ? options.initial_params->gpu_device : std::nullopt;
        const auto gpu_preflight = app::preflight_gpu(options.min_sm, requested_gpu);
        if (!gpu_preflight.ok) {
            MessageBoxW(
                nullptr,
                geosun::splat::core::utf8_to_wstring("CUDA / GPU 初始化失败:\n\n" + gpu_preflight.error).c_str(),
                L"Geosun Splat",
                MB_OK | MB_ICONERROR);
            app::teardown_and_exit(1, false);
        }

        UiState ui_state = loadUiState();

        D3D11Host host;
        HostConfig host_cfg{};
        host_cfg.title = L"Geosun Splat";
        host_cfg.width = ui_state.win_width;
        host_cfg.height = ui_state.win_height;
        host_cfg.start_maximized = ui_state.win_maximized;
        host_cfg.vsync = true;

        if (!host.create(host_cfg)) {
            MessageBoxW(
                nullptr,
                L"创建 D3D11 窗口失败。",
                L"Geosun Splat",
                MB_OK | MB_ICONERROR);
            app::teardown_and_exit(1, false);
        }

        theme::applyGraphiteStyle();
        const theme::Fonts fonts = theme::loadFonts(geosun::splat::core::getExecutableDir());

        float applied_dpi_scale = 0.0f;
        auto sync_dpi_scale = [&](float target_dpi) {
            target_dpi = std::clamp(target_dpi, 0.85f, 3.0f);
            if (std::abs(target_dpi - applied_dpi_scale) > 0.01f) {
                if (applied_dpi_scale > 0.0f) {
                    ImGui::GetStyle() = ImGuiStyle{};
                    theme::applyGraphiteStyle();
                }
                theme::applyDpiScale(target_dpi);
                applied_dpi_scale = target_dpi;
            }
        };
        sync_dpi_scale(host.dpiScale() * ui_state.ui_scale_multiplier);

        std::string err;
        app::TrainingSession session;
        if (!session.initializeRuntime(err)) {
            LOG_ERROR("Runtime initialization warning: {}", err);
        }
        const bool has_cli_params = static_cast<bool>(options.initial_params);
        if (has_cli_params) {
            session.params() = *options.initial_params;
            if (!options.config_path.empty()) {
                session.setLoadedConfigPath(options.config_path);
            }
            session.sync_eval_mode_from_params();
        } else if (!options.config_path.empty()) {
            std::string cfg_err;
            if (!session.loadConfigJson(options.config_path, cfg_err)) {
                LOG_WARN("Initial config load failed: {}", cfg_err);
            }
        }
        if (!options.output_path.empty()) {
            session.params().dataset.output_path = options.output_path;
            session.params().dataset.output_path_explicit = options.output_path_explicit;
        }

        ViewportBridge viewport_bridge;
        CudaViewportRenderer renderer;
        if (!renderer.initialize()) {
            LOG_WARN("CudaViewportRenderer initialization failed; viewport will retry on demand.");
        }
        CudaD3D11Texture viewport_tex;
        NavCamera nav;
        RenderSettings render_settings;
        ParamsPanel params_panel;
        ImageComparePanel compare_panel;
        const std::string gpu_label = gpu_preflight.display_label();

        GuiAppContext ctx{
            .session = session,
            .viewport_bridge = viewport_bridge,
            .host = host,
            .renderer = renderer,
            .viewport_tex = viewport_tex,
            .nav = nav,
            .render_settings = render_settings,
            .ui_state = ui_state,
            .fonts = fonts,
            .params_panel = params_panel,
            .compare_panel = compare_panel,
            .gpu_label = gpu_label,
        };
        ctx.policy_defaults = app::default_training_parameters();
#ifdef GSPLAT_ENABLE_MESH
        {
            std::string mesh_init_err;
            if (!ctx.mesh_viewer.initialize(host.device(), host.context(), mesh_init_err)) {
                LOG_WARN("MeshViewportController initialization failed: {}", mesh_init_err);
            }
        }
#endif
        ctx.ui_scale_multiplier = std::clamp(ui_state.ui_scale_multiplier, 0.85f, 1.50f);
        ctx.left_outliner_width = ui_state.left_outliner_width;
        ctx.studio_inspector_width = ui_state.studio_inspector_width;
        ctx.lab_inspector_width = ui_state.lab_inspector_width;
        ctx.bottom_dock_height = ui_state.bottom_dock_height;
        ctx.bottom_dock_tab = std::clamp(ui_state.bottom_dock_tab, 0, 2);
        ctx.bottom_dock_open = ui_state.bottom_dock_open;
        ctx.lab_param_page = std::clamp(ui_state.lab_param_page, 0, 5);
        ctx.lab_mode = ui_state.lab_mode;
        ctx.zen_mode = false;
        ctx.inspector_open = ui_state.inspector_open;
        render_settings.show_frustums = ui_state.show_frustums;
        render_settings.show_cropbox = ui_state.show_cropbox;
        ctx.show_gizmo = ui_state.show_gizmo;
        ctx.show_hud = ui_state.show_hud;

        ctx.run_options.eval_mode = ui_state.run_defaults.eval_mode;
        ctx.run_options.eval_interval = ui_state.run_defaults.eval_interval;
        ctx.run_options.save_log = ui_state.run_defaults.save_log;
        ctx.run_options.save_config = ui_state.run_defaults.save_config;
        ctx.run_options.save_eval_summary = ui_state.run_defaults.save_eval_summary;
        ctx.run_options.save_checkpoint = ui_state.run_defaults.save_checkpoint;
        ctx.run_options.checkpoint_every = ui_state.run_defaults.checkpoint_every;
        ctx.run_options.auto_export_sog = ui_state.run_defaults.auto_export_sog;
        ctx.run_options.auto_export_ply = ui_state.run_defaults.auto_export_ply;
        ctx.run_options.export_background_variants = ui_state.run_defaults.export_background_variants;
        if (!options.output_path.empty()) {
            ctx.run_options.output_dir = options.output_path;
            ctx.output_dir_confirmed_for_scene = options.output_path_explicit;
        }
        if (has_cli_params || !options.config_path.empty()) {
            ctx.run_options.eval_mode = session.eval_mode();
            ctx.run_options.apply_eval_policy = false;
        } else {
            ctx.run_options.apply_eval_policy = true;
            session.set_eval_policy(ctx.run_options.eval_mode, ctx.run_options.eval_interval);
        }

        host.setDropCallback([&](const std::vector<std::filesystem::path>& paths) {
            if (ctx.isMeshing()) {
                ctx.banner_error = "正在生成 Mesh / OSGB，请等待完成或取消后再拖放打开文件";
                ctx.showToast(ctx.banner_error, ImGui::GetTime(), ToastLevel::Warning);
                return;
            }
            auto lower_ext = [](const std::filesystem::path& p) {
                std::string ext = geosun::splat::core::path_to_utf8(p.extension());
                for (char& c : ext) {
                    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                }
                return ext;
            };
            std::filesystem::path dropped_config;
            std::filesystem::path dropped_dataset;
            std::filesystem::path dropped_file;
            for (const auto& dropped : paths) {
                std::error_code ec;
                if (geosun::splat::core::native_fs::is_directory(dropped, ec) && !ec) {
                    if (dropped_dataset.empty())
                        dropped_dataset = dropped;
                } else if (lower_ext(dropped) == ".json") {
                    if (dropped_config.empty())
                        dropped_config = dropped;
                } else {
                    if (dropped_file.empty())
                        dropped_file = dropped;
                }
            }
            const bool replacing_scene = !dropped_dataset.empty() || !dropped_file.empty();
            if (replacing_scene && ctx.needsReplaceConfirm()) {
                ctx.queueReplaceAction(GuiAppContext::PendingSceneAction{
                    .active = true,
                    .config_path = dropped_config,
                    .dataset_path = dropped_dataset,
                    .file_path = dropped_file,
                    .auto_load_config = dropped_config.empty(),
                });
                return;
            }
            if (!dropped_config.empty())
                ctx.openConfig(dropped_config);
            if (!dropped_dataset.empty())
                ctx.openDataset(dropped_dataset, dropped_config.empty(), true);
            else if (!dropped_file.empty())
                ctx.openFile(dropped_file, true);
        });

        host.setPreFrameCallback([&](float host_dpi_scale) {
            sync_dpi_scale(host_dpi_scale * ctx.ui_scale_multiplier);
        });

        host.setMinimizedTickCallback([&](float dt) {
            session.pollUpdates(static_cast<double>(dt));
#ifdef GSPLAT_ENABLE_MESH
            ctx.mesh_flow.tick(0.0);
#endif
        });

        host.setCloseCheckCallback([&]() -> bool {
            if (ctx.confirmed_close)
                return true;
            const auto st = session.stats().state;
            if (st == app::SessionState::Training || st == app::SessionState::Paused ||
                session.is_evaluating() || session.isExporting() || ctx.isMeshing() ||
                ctx.has_unexported_result) {
                ctx.show_close_confirm_modal = true;
                return false;
            }
            return true;
        });

        if (!options.data_path.empty()) {
            const bool auto_load_cfg = !has_cli_params && options.config_path.empty();
            ctx.openDataset(options.data_path, auto_load_cfg);
        } else if (!options.view_path.empty()) {
            std::error_code ec;
            if (geosun::splat::core::native_fs::is_directory(options.view_path, ec) && !ec) {
                ctx.openDataset(options.view_path);
            } else {
                ctx.openFile(options.view_path);
            }
        }

        host.run([&](float dt, float /*host_dpi_scale*/) {
            ctx.frame_dt = dt;
            ctx.dpi_scale = applied_dpi_scale;

            session.pollUpdates(static_cast<double>(dt));

            const auto load_done = session.consumeCompletedLoad();
            if (load_done.completed) {
                if (load_done.success) {
                    pushRecent(ctx.ui_state, load_done.path, load_done.is_dataset);
                    if (load_done.is_dataset) {
                        ctx.policy_defaults = session.params();
                        ctx.run_options.eval_mode = session.eval_mode();
                        ctx.run_options.eval_interval = session.eval_interval();
                        ctx.run_options.apply_eval_policy =
                            session.params().optimization.eval_steps.empty();
                        ctx.run_options.output_dir = session.params().dataset.output_path;
                        if (const std::string stem = session.params().dataset.output_stem(); !stem.empty()) {
                            ctx.run_options.output_stem = app::RunArtifacts::sanitize_output_stem(stem);
                        }
                    }
                    viewport_bridge.syncFromSession(session);
                    viewport_bridge.syncRenderSettingsFromParams(session.params(), render_settings);
                    viewport_bridge.frameLoadedContent(session, nav, render_settings);
                    compare_panel.resetResources();
                    ctx.zen_mode = false;
                    ctx.output_dir_confirmed_for_scene = session.params().dataset.output_path_explicit;
                    ctx.clearResumeCheckpoint(false);
                    ctx.has_unexported_result = false;
                    ctx.last_vram_poll_sec = -10.0;
                    if (!load_done.is_dataset)
                        ctx.main_tab = 0;
                    ctx.banner_error.clear();
                    ctx.showToast(
                        std::format("已加载{}: {}", load_done.is_dataset ? "数据集" : "模型", session.sourceTitle()),
                        ImGui::GetTime(),
                        ToastLevel::Info);
                } else {
                    ctx.clearViewportStateOnSceneReset();
                    if (!load_done.error.empty())
                        ctx.banner_error = load_done.error;
                }
            }

#ifdef GSPLAT_ENABLE_MESH
            if (const auto mesh_load = ctx.mesh_viewer.pollLoadCompletion(); mesh_load.completed) {
                if (mesh_load.success) {
                    const bool emit_toast = std::exchange(ctx.mesh_load_toast_pending, false);
                    if (emit_toast && !mesh_load.is_overlay) {
                        std::error_code ec;
                        const bool is_dir = geosun::splat::core::native_fs::is_directory(mesh_load.path, ec) && !ec;
                        pushRecent(ctx.ui_state, mesh_load.path, is_dir);
                    }
                    if (!ctx.mesh_viewer.isOsgb() &&
                        ctx.mesh_render_settings.display_mode == MeshDisplayMode::LodLevel) {
                        ctx.mesh_render_settings.display_mode = MeshDisplayMode::Textured;
                    }
                    if (mesh_load.frame_needed) {
                        ctx.nav.setWorldUp(glm::vec3(0.0f, 0.0f, 1.0f));
                        ctx.nav.frameBounds(mesh_load.local_bounds_min, mesh_load.local_bounds_max);
                        ctx.zen_mode = false;
                        ctx.main_tab = 0;
                    }
                    ctx.nav_render_pending = true;
                    ctx.nav.markDirty();
                    ctx.last_vram_poll_sec = -10.0;
                    if (emit_toast) {
                        const auto minfo = ctx.mesh_viewer.info();
                        const char* kind_lbl = mesh_load.is_overlay
                                                   ? "对比网格"
                                                   : (minfo.kind == MeshAssetKind::Osgb ? " OSGB" : "网格");
                        ctx.showToast(
                            std::format("已加载{}: {}", kind_lbl, mesh_load.display_name),
                            ImGui::GetTime(),
                            ToastLevel::Info);
                    }
                } else {
                    ctx.mesh_load_toast_pending = false;
                    ctx.banner_error = mesh_load.error;
                    ctx.showToast(mesh_load.error, ImGui::GetTime(), ToastLevel::Error);
                }
            }
#endif

            ctx.stats = session.stats();
            ctx.export_status = session.exportStatus();
            ctx.loading_status = session.loadingStatus();

            if (session.consumePendingRadPreviewAttach()) {
                renderer.releaseRadPool();
                ctx.nav_render_pending = true;
                nav.markDirty();
            }

            if (ctx.main_tab == 1 && !session.isImageCompareAllowed()) {
                ctx.main_tab = 0;
            }

            if (const auto part_snap = session.partitionSnapshot(); part_snap.has_value()) {
                if (part_snap->stage_epoch != ctx.last_seen_partition_stage_epoch) {
                    ctx.last_seen_partition_stage_epoch = part_snap->stage_epoch;
                    if (ctx.follow_active_partition_block &&
                        part_snap->current_block_index >= 0 &&
                        part_snap->current_block_index < static_cast<int>(part_snap->blocks.size())) {
                        const auto& ab = part_snap->blocks[static_cast<std::size_t>(part_snap->current_block_index)];
                        nav.frameBounds(glm::vec3(ab.core_min), glm::vec3(ab.core_max));
                        ctx.nav_render_pending = true;
                        nav.markDirty();
                    }
                }
            }

            const double now_sec = ImGui::GetTime();
            if (const auto run_done = session.consume_run_completion(); run_done.completed) {
                if (run_done.final_iteration > 0 && run_done.exported_files.empty()) {
                    ctx.has_unexported_result = true;
                }
                std::string msg;
                ToastLevel lvl = run_done.warnings.empty() ? ToastLevel::Success : ToastLevel::Warning;
                if (run_done.was_partitioned) {
                    if (run_done.succeeded) {
                        msg = std::format("分块训练完成（用时 {}）", formatDuration(run_done.elapsed_seconds));
                        if (run_done.rad_preview_loaded) {
                            msg += " · 已载入 .rad 流式预览";
                        } else if (!run_done.manifest_path.empty()) {
                            msg += " · 已生成 tiles_manifest.json";
                        }
                    } else if (run_done.stopped) {
                        msg = "分块训练已停止 · 已保留已完成分块断点，下次同目录可继续续训";
                        lvl = run_done.warnings.empty() ? ToastLevel::Info : ToastLevel::Warning;
                    } else {
                        msg = "分块训练失败: " + (run_done.error.empty() ? std::string("未知错误") : run_done.error);
                        lvl = ToastLevel::Error;
                    }
                } else if (run_done.succeeded) {
                    msg = std::format("训练完成 (Iter {})", run_done.final_iteration);
                    if (!run_done.exported_files.empty()) {
                        msg += std::format(" · 已自动导出 {} 个模型文件", run_done.exported_files.size());
                    } else if (!run_done.checkpoint_path.empty()) {
                        msg += " · 已保存检查点与报告";
                    }
                } else if (run_done.stopped) {
                    msg = std::format("训练已停止 (Iter {})", run_done.final_iteration);
                    if (!run_done.checkpoint_path.empty()) {
                        msg += " · 已自动保存检查点";
                    }
                    lvl = run_done.warnings.empty() ? ToastLevel::Info : ToastLevel::Warning;
                } else {
                    msg = "训练失败: " + (run_done.error.empty() ? std::string("未知错误") : run_done.error);
                    lvl = ToastLevel::Error;
                }
                if (!run_done.warnings.empty()) {
                    msg += std::format("（{} 项落盘警告，详见日志）", run_done.warnings.size());
                }
                ctx.showToast(msg, now_sec, lvl, run_done.output_dir);
            }
            if (const auto eval_done = session.consume_manual_eval_completion(); eval_done.completed) {
                if (eval_done.cancelled) {
                    ctx.showToast(
                        std::format("已取消手动评估（用时 {:.1f}s）", eval_done.elapsed_sec),
                        now_sec, ToastLevel::Info);
                } else if (eval_done.success && eval_done.summary.has_value()) {
                    const auto& ev = *eval_done.summary;
                    ctx.showToast(
                        std::format("手动评估完成 (PSNR {:.2f} dB · SSIM {:.4f} · {:.1f}s)",
                                    ev.psnr, ev.ssim, eval_done.elapsed_sec),
                        now_sec, ToastLevel::Success, session.active_output_dir());
                } else {
                    ctx.showToast(
                        "手动评估失败: " + (eval_done.error.empty() ? std::string("未知错误") : eval_done.error),
                        now_sec, ToastLevel::Error);
                }
            }
            if (ctx.prev_export_active && !ctx.export_status.active && !ctx.export_status.last_message.empty()) {
                if (!ctx.export_status.last_error) {
                    ctx.has_unexported_result = false;
                }
                ctx.showToast(
                    ctx.export_status.last_message,
                    now_sec,
                    ctx.export_status.last_error ? ToastLevel::Error : ToastLevel::Success);
            }
            ctx.prev_export_active = ctx.export_status.active;

#ifdef GSPLAT_ENABLE_MESH
            ctx.mesh_flow.tick(now_sec);
            if (const auto mesh_done = ctx.mesh_flow.consumeCompletion(); mesh_done.has_value()) {
                if (ctx.rad_suspended_for_mesh) {
                    ctx.rad_suspended_for_mesh = false;
                    ctx.nav_render_pending = true;
                    nav.markDirty();
                }
                if (mesh_done->succeeded) {
                    std::string msg = std::format("Mesh 生成完成（用时 {}）", formatDuration(mesh_done->elapsed_seconds));
                    if (!mesh_done->osgb_path.empty() && !mesh_done->ply_path.empty()) {
                        msg += " · 已输出 OSGB 与 PLY";
                    } else if (!mesh_done->osgb_path.empty()) {
                        msg += " · 已输出 OSGB";
                    } else if (!mesh_done->ply_path.empty()) {
                        msg += " · 已输出 PLY";
                    }
                    const std::filesystem::path preview_path =
                        !mesh_done->osgb_path.empty() ? mesh_done->osgb_path : mesh_done->ply_path;
                    const bool was_minimized = ctx.mesh_modal.minimized;
                    ctx.mesh_modal.inline_error.clear();
                    if (!was_minimized) {
                        ctx.mesh_modal.has_completion = true;
                        ctx.mesh_modal.completed_preview_path = preview_path;
                        ctx.mesh_modal.completed_action_dir = mesh_done->action_dir;
                        ctx.mesh_modal.completed_summary = msg;
                        ctx.mesh_modal.close_requested = false;
                    } else {
                        ctx.mesh_modal.has_completion = false;
                        ctx.mesh_modal.completed_preview_path.clear();
                        ctx.mesh_modal.completed_action_dir.clear();
                        ctx.mesh_modal.completed_summary.clear();
                        ctx.mesh_modal.minimized = false;
                        ctx.mesh_modal.close_requested = true;
                    }
                    ctx.showToast(msg, now_sec, ToastLevel::Success, mesh_done->action_dir, preview_path);
                } else if (mesh_done->cancelled) {
                    ctx.mesh_modal.inline_error.clear();
                    ctx.mesh_modal.has_completion = false;
                    ctx.mesh_modal.completed_preview_path.clear();
                    ctx.mesh_modal.completed_action_dir.clear();
                    ctx.mesh_modal.completed_summary.clear();
                    ctx.mesh_modal.minimized = false;
                    ctx.mesh_modal.close_requested = true;
                    ctx.showToast("已取消 Mesh 生成任务", now_sec, ToastLevel::Info);
                } else {
                    const std::string err_msg = mesh_done->error.empty() ? std::string("未知错误") : mesh_done->error;
                    ctx.mesh_modal.inline_error = err_msg;
                    ctx.mesh_modal.has_completion = false;
                    ctx.mesh_modal.minimized = false;
                    ctx.banner_error = "Mesh 生成失败: " + err_msg;
                    ctx.showToast(ctx.banner_error, now_sec, ToastLevel::Error);
                }
            }
#endif

            if (now_sec - ctx.last_vram_poll_sec >= 0.5) {
                const auto dxgi_vram = host.queryProcessVram();
                ctx.perf_snapshot = session.perf_snapshot();

                size_t free_b = 0, total_b = 0;
                bool cuda_ok = false;
                const bool has_active_trainer = session.hasTrainer() || session.isPartitionTrainingActive();
                if (has_active_trainer && ctx.perf_snapshot.cuda_total_bytes > 0) {
                    // Reuse Trainer::perf_snapshot()'s cudaMemGetInfo instead of stalling
                    // the CUDA driver twice every 0.5 s during active training.
                    free_b = static_cast<size_t>(ctx.perf_snapshot.cuda_free_bytes);
                    total_b = static_cast<size_t>(ctx.perf_snapshot.cuda_total_bytes);
                    cuda_ok = true;
                } else {
                    cuda_ok = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0);
                }
                if (cuda_ok) {
                    constexpr double kInvGiB = 1.0 / (1024.0 * 1024.0 * 1024.0);
                    ctx.vram_total_gb = static_cast<double>(total_b) * kInvGiB;
                    ctx.vram_used_gb = static_cast<double>(total_b - free_b) * kInvGiB;
                }

                const ViewerGpuMemory vmem = renderer.gpuMemoryBreakdown();
                const size_t compare_bytes = compare_panel.gpuMemoryBytes();
                const size_t vp_tex_bytes = viewport_tex.cudaStagingBytes() + viewport_tex.d3dTextureBytes();
                const size_t mesh_bytes =
#ifdef GSPLAT_ENABLE_MESH
                    ctx.mesh_viewer.gpuMemoryBytes();
#else
                    0u;
#endif
                const size_t viewer_bytes = vmem.point_cloud_bytes + compare_bytes + vp_tex_bytes + mesh_bytes;

                telemetry::VramBreakdownInput vin{};
                vin.device_total_bytes = cuda_ok ? total_b : ctx.perf_snapshot.cuda_total_bytes;
                vin.device_used_bytes = (cuda_ok && total_b >= free_b)
                                            ? (total_b - free_b)
                                            : (ctx.perf_snapshot.cuda_total_bytes > ctx.perf_snapshot.cuda_free_bytes
                                                   ? (ctx.perf_snapshot.cuda_total_bytes - ctx.perf_snapshot.cuda_free_bytes)
                                                   : 0u);
                vin.dxgi_valid = dxgi_vram.valid || ctx.perf_snapshot.dxgi_valid;
                vin.process_used_bytes = dxgi_vram.valid
                                             ? static_cast<size_t>(dxgi_vram.current_usage_bytes)
                                             : ctx.perf_snapshot.dxgi_used_bytes;
                vin.process_budget_bytes = dxgi_vram.valid
                                               ? static_cast<size_t>(dxgi_vram.budget_bytes)
                                               : ctx.perf_snapshot.dxgi_budget_bytes;

                if (has_active_trainer) {
                    vin.model_bytes = ctx.perf_snapshot.model_bytes;
                    vin.optimizer_bytes = ctx.perf_snapshot.optimizer_bytes;
                    vin.arena_mapped_bytes = ctx.perf_snapshot.arena_bytes;
                    vin.arena_peak_bytes = ctx.perf_snapshot.arena_peak_bytes;
                    vin.prefetcher_viewer_bytes = ctx.perf_snapshot.prefetcher_gpu_bytes + viewer_bytes;
                    vin.splat_count = static_cast<int64_t>(ctx.perf_snapshot.splat_count);
                    vin.is_training_model = true;
                } else {
                    size_t standalone_model_bytes = 0;
                    int64_t standalone_splat_count = 0;
                    if (const auto* sm = session.standaloneSplatPtr()) {
                        const auto tb = [](const geosun::splat::core::Tensor& t) noexcept -> size_t {
                            return (t.is_valid() && t.device() == geosun::splat::core::Device::CUDA) ? t.bytes() : 0u;
                        };
                        standalone_model_bytes =
                            tb(sm->means_raw()) + tb(sm->sh0_raw()) + tb(sm->shN_raw()) +
                            tb(sm->scaling_raw()) +
                            tb(sm->rotation_raw()) + tb(sm->opacity_raw()) +
                            tb(sm->sb_params_raw()) + tb(sm->deleted());
                        standalone_splat_count = static_cast<int64_t>(sm->size());
                    }
                    const size_t rad_pool_extra =
                        (vmem.rad_pool_bytes > standalone_model_bytes)
                            ? (vmem.rad_pool_bytes - standalone_model_bytes)
                            : 0u;
                    vin.model_bytes = standalone_model_bytes;
                    vin.prefetcher_viewer_bytes = viewer_bytes + rad_pool_extra;
                    vin.splat_count = standalone_splat_count;
                    vin.is_training_model = false;
                }
                ctx.vram_breakdown = telemetry::computeVramBreakdown(vin);
                ctx.last_vram_poll_sec = now_sec;
            }

            const std::string src_title = session.sourceTitle();
            std::string desired_title = src_title.empty() ? "Geosun Splat" : (src_title + " - Geosun Splat");
#ifdef GSPLAT_ENABLE_MESH
            if (!session.hasRenderableContent() && ctx.mesh_viewer.hasContent()) {
                const std::string mesh_name = ctx.mesh_viewer.info().display_name;
                if (!mesh_name.empty()) {
                    desired_title = mesh_name + " [Mesh/OSGB] - Geosun Splat";
                }
            }
#endif
            if ((ctx.stats.state == app::SessionState::Training ||
                 ctx.stats.state == app::SessionState::Paused) &&
                ctx.stats.total_iterations > 0) {
                const int pct = std::clamp(
                    static_cast<int>((static_cast<long long>(ctx.stats.iteration) * 100LL) /
                                     static_cast<long long>(ctx.stats.total_iterations)),
                    0, 100);
                desired_title = std::format("[{}%] {}", pct, desired_title);
            }
            if (desired_title != ctx.last_window_title) {
                host.setTitle(geosun::splat::core::utf8_to_wstring(desired_title));
                ctx.last_window_title = desired_title;
            }

            update_unread_logs(ctx);
            theme::beginFrame(dt);

            const ImGuiIO& cur_io = ImGui::GetIO();
            const bool any_popup = ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId);
            const bool shortcuts_open = ImGui::IsPopupOpen("快捷键速查##ShortcutsModal");
            if (!cur_io.WantTextInput && (!any_popup || shortcuts_open)) {
                if ((!cur_io.KeyCtrl && !cur_io.KeyAlt && !cur_io.KeySuper && ImGui::IsKeyPressed(ImGuiKey_F1)) ||
                    (!cur_io.KeyCtrl && !cur_io.KeyAlt && !cur_io.KeySuper && cur_io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_Slash))) {
                    ctx.show_shortcuts_modal = true;
                }
            }
            if (!cur_io.WantTextInput && !any_popup) {
                if (cur_io.KeyCtrl && !cur_io.KeyAlt && !cur_io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_K))
                    ctx.show_command_palette = true;
                if (cur_io.KeyCtrl && !cur_io.KeyAlt && !cur_io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_E) &&
                    ctx.isDatasetScene()) {
                    ctx.lab_mode = !ctx.lab_mode;
                    ctx.zen_mode = false;
                    ctx.bottom_dock_open = ctx.lab_mode;
                    if (ctx.lab_mode)
                        ctx.inspector_open = true;
                }
                if (cur_io.KeyCtrl && !cur_io.KeyAlt && !cur_io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_B) &&
                    ctx.hasLoadedScene() && !ctx.zen_mode) {
                    ctx.inspector_open = !ctx.inspector_open;
                }
                if (cur_io.KeyCtrl && !cur_io.KeyAlt && !cur_io.KeyShift && ImGui::IsKeyPressed(ImGuiKey_F) &&
                    ctx.isDatasetScene()) {
                    ctx.lab_mode = true;
                    ctx.zen_mode = false;
                    ctx.inspector_open = true;
                    params_panel.requestSearchFocus();
                }
                if (cur_io.KeyCtrl && !cur_io.KeyAlt && !cur_io.KeySuper) {
                    if (ImGui::IsKeyPressed(ImGuiKey_Equal) || ImGui::IsKeyPressed(ImGuiKey_KeypadAdd))
                        ctx.stepUiScale(1);
                    else if (ImGui::IsKeyPressed(ImGuiKey_Minus) || ImGui::IsKeyPressed(ImGuiKey_KeypadSubtract))
                        ctx.stepUiScale(-1);
                    else if (ImGui::IsKeyPressed(ImGuiKey_0) || ImGui::IsKeyPressed(ImGuiKey_Keypad0))
                        ctx.resetUiScale();
                }

                const bool no_mods = !cur_io.KeyCtrl && !cur_io.KeyAlt && !cur_io.KeySuper;
                const bool no_mods_or_shift = no_mods && !cur_io.KeyShift;
                if (no_mods && !ImGui::IsAnyItemActive()) {
                    if (no_mods_or_shift && ImGui::IsKeyPressed(ImGuiKey_Z) &&
                        ctx.hasAnyRenderableContent() && !ctx.loading_status.active) {
                        ctx.zen_mode = !ctx.zen_mode;
                        if (ctx.zen_mode)
                            ctx.main_tab = 0;
                    }
                    if (no_mods_or_shift && ImGui::IsKeyPressed(ImGuiKey_Escape) && ctx.zen_mode)
                        ctx.zen_mode = false;
                    if (no_mods_or_shift && ImGui::IsKeyPressed(ImGuiKey_GraveAccent)) {
                        if (ctx.bottom_dock_open && ctx.bottom_dock_tab == 2) {
                            ctx.bottom_dock_open = false;
                        } else {
                            ctx.bottom_dock_open = true;
                            ctx.zen_mode = false;
                            ctx.bottom_dock_tab = 2;
                        }
                    }
                    if (no_mods_or_shift && !ctx.zen_mode && ImGui::IsKeyPressed(ImGuiKey_Tab) &&
                        !viewport_bridge.cameras().empty()) {
                        std::string cmp_reason;
                        if (ctx.main_tab == 0 && ctx.isMeshing()) {
                            ctx.showToast("正在生成 Mesh / OSGB，已临时禁用图像对比视图",
                                          ImGui::GetTime(), ToastLevel::Warning);
                        } else if (ctx.main_tab == 0 && !session.isImageCompareAllowed(&cmp_reason)) {
                            ctx.showToast(cmp_reason.empty() ? "当前模式暂不支持图像对比视图" : cmp_reason,
                                          ImGui::GetTime(), ToastLevel::Info);
                        } else {
                            ctx.main_tab = (ctx.main_tab == 0) ? 1 : 0;
                        }
                    }
                    if (no_mods_or_shift && ImGui::IsKeyPressed(ImGuiKey_Space) &&
                        !ctx.loading_status.active && ctx.isDatasetScene() &&
                        !session.is_evaluating() && !ctx.isMeshing()) {
                        if (ctx.stats.state == app::SessionState::Training) {
                            session.pauseTraining();
                        } else if (ctx.stats.state == app::SessionState::Paused) {
                            if (!ctx.export_status.active)
                                session.pauseTraining();
                        } else if (!ctx.export_status.active) {
                            ctx.startTraining();
                        }
                    }
#ifdef GSPLAT_ENABLE_MESH
                    if (no_mods_or_shift && ctx.main_tab == 0 && ImGui::IsKeyPressed(ImGuiKey_M) &&
                        ctx.session.hasRenderableContent() && ctx.mesh_viewer.hasContent()) {
                        ctx.viewport_source = (ctx.viewport_source == GuiAppContext::ViewportSource::Mesh)
                                                  ? GuiAppContext::ViewportSource::Splat
                                                  : GuiAppContext::ViewportSource::Mesh;
                        ctx.nav_render_pending = true;
                        ctx.nav.markDirty();
                    }
#endif
                    if (no_mods_or_shift && ctx.main_tab == 0 && !ctx.loading_status.active && !ctx.isViewingMesh()) {
                        if (ImGui::IsKeyPressed(ImGuiKey_1)) {
                            render_settings.display_mode = DisplayMode::RGB;
                            nav.markDirty();
                        }
                        if (ImGui::IsKeyPressed(ImGuiKey_2)) {
                            render_settings.display_mode = DisplayMode::Depth;
                            nav.markDirty();
                        }
                        if (ImGui::IsKeyPressed(ImGuiKey_3)) {
                            render_settings.display_mode = DisplayMode::Normal;
                            nav.markDirty();
                        }
                        if (ImGui::IsKeyPressed(ImGuiKey_4)) {
                            render_settings.display_mode = DisplayMode::Alpha;
                            nav.markDirty();
                        }
                        if (ImGui::IsKeyPressed(ImGuiKey_5)) {
                            render_settings.display_mode = DisplayMode::PointCloud;
                            nav.markDirty();
                        }
                        if (ImGui::IsKeyPressed(ImGuiKey_6)) {
                            render_settings.display_mode = DisplayMode::Rings;
                            nav.markDirty();
                        }
                    }
                }
            }

            if (ctx.main_tab == 1 && ctx.prev_main_tab != 1 && nav.lockedCameraIndex() >= 0 && !ctx.isMeshing()) {
                compare_panel.syncCameraIndex(nav.lockedCameraIndex());
            }
            ctx.prev_main_tab = ctx.main_tab;

            if (ctx.stats.state != ctx.prev_session_state) {
                if (ctx.stats.state == app::SessionState::Paused ||
                    ctx.stats.state == app::SessionState::Completed ||
                    ctx.stats.state == app::SessionState::Stopped) {
                    nav.markDirty();
                    compare_panel.markDirty();
                }
                ctx.prev_session_state = ctx.stats.state;
            }

            const ImGuiViewport* vp = ImGui::GetMainViewport();
            const float dpi = ctx.dpi_scale;
            const float top_bar_h = ctx.zen_mode ? 0.0f : std::max(46.0f * dpi, ImGui::GetFrameHeight() + 14.0f * dpi);
            const float status_bar_h = ctx.zen_mode ? 0.0f : std::max(30.0f * dpi, ImGui::GetTextLineHeight() + 12.0f * dpi);

            const bool has_scene = ctx.hasLoadedScene();
            const bool is_ds = ctx.isDatasetScene();
            const bool effective_lab = is_ds && ctx.lab_mode;
            const bool want_left = has_scene && effective_lab && !ctx.zen_mode;
            const bool want_right = has_scene && ctx.inspector_open && !ctx.zen_mode;
            const bool want_bottom = !ctx.zen_mode && ctx.bottom_dock_open &&
                                     (is_ds || ctx.bottom_dock_tab == 2 || (has_scene && ctx.bottom_dock_tab == 1));

            auto snap_anim = [](float v) {
                if (v < 0.002f)
                    return 0.0f;
                if (v > 0.998f)
                    return 1.0f;
                return v;
            };
            ctx.left_anim = snap_anim(theme::smoothDamp(ctx.left_anim, want_left ? 1.0f : 0.0f, 16.0f, dt));
            ctx.right_anim = snap_anim(theme::smoothDamp(ctx.right_anim, want_right ? 1.0f : 0.0f, 16.0f, dt));
            ctx.bottom_anim = snap_anim(theme::smoothDamp(ctx.bottom_anim, want_bottom ? 1.0f : 0.0f, 16.0f, dt));

            const float max_left_w = std::max(160.0f * dpi, std::min(380.0f * dpi, vp->Size.x * 0.28f));
            const float min_left_w = std::min(220.0f * dpi, max_left_w);
            const float target_left_w = std::clamp(ctx.left_outliner_width * dpi, min_left_w, max_left_w);
            const float right_base_w = effective_lab ? ctx.lab_inspector_width : ctx.studio_inspector_width;
            const float max_right_w = std::max(200.0f * dpi, std::min(560.0f * dpi, vp->Size.x * 0.44f));
            const float min_right_w = std::min(290.0f * dpi, max_right_w);
            const float target_right_w = std::clamp(right_base_w * dpi, min_right_w, max_right_w);
            const float max_dock_h = std::max(160.0f * dpi, (vp->Size.y - top_bar_h - status_bar_h) * 0.55f);
            const float target_bottom_h = std::clamp(ctx.bottom_dock_height * dpi, 160.0f * dpi, max_dock_h);

            const float cur_left_w = target_left_w * ctx.left_anim;
            const float cur_right_w = target_right_w * ctx.right_anim;
            const float cur_bottom_h = target_bottom_h * ctx.bottom_anim;

            const float body_y = vp->Pos.y + top_bar_h;
            const float body_h = std::max(120.0f, vp->Size.y - top_bar_h - status_bar_h - cur_bottom_h);
            const float dock_y = body_y + body_h;
            const float status_bar_y = vp->Pos.y + vp->Size.y - status_bar_h;
            const float center_x = vp->Pos.x + cur_left_w;
            const float center_w = std::max(120.0f, vp->Size.x - cur_left_w - cur_right_w);

            draw_title_bar(ctx, top_bar_h, cur_left_w, cur_right_w);
            if (cur_left_w >= 4.0f)
                draw_outliner_panel(ctx, body_y, body_h, cur_left_w, target_left_w);
            draw_center_stage(ctx, center_x, body_y, center_w, body_h);
            if (cur_right_w >= 4.0f)
                draw_sidebar_panel(ctx, body_y, body_h, cur_right_w, target_right_w);
            if (cur_bottom_h >= 4.0f)
                draw_telemetry_dock(ctx, dock_y, cur_bottom_h, target_bottom_h);
            if (!ctx.zen_mode)
                draw_status_bar(ctx, status_bar_y, status_bar_h);
            draw_toast_overlay(ctx, center_x + center_w, body_y + body_h);
            draw_export_modal(ctx);
#ifdef GSPLAT_ENABLE_MESH
            draw_mesh_modal(ctx);
#endif
            draw_start_train_modal(ctx);
            draw_confirm_modals(ctx);
            draw_shortcuts_modal(ctx);
            draw_command_palette(ctx);
        });

        host.windowRestoredSize(ctx.ui_state.win_width, ctx.ui_state.win_height);
        ctx.ui_state.win_maximized = host.isMaximized();
        ctx.ui_state.left_outliner_width = ctx.left_outliner_width;
        ctx.ui_state.studio_inspector_width = ctx.studio_inspector_width;
        ctx.ui_state.lab_inspector_width = ctx.lab_inspector_width;
        ctx.ui_state.bottom_dock_height = ctx.bottom_dock_height;
        ctx.ui_state.bottom_dock_tab = ctx.bottom_dock_tab;
        ctx.ui_state.bottom_dock_open = ctx.bottom_dock_open;
        ctx.ui_state.lab_mode = ctx.lab_mode;
        ctx.ui_state.inspector_open = ctx.inspector_open;
        ctx.ui_state.lab_param_page = ctx.lab_param_page;
        ctx.ui_state.ui_scale_multiplier = ctx.ui_scale_multiplier;
        ctx.ui_state.run_defaults.eval_mode = ctx.run_options.eval_mode;
        ctx.ui_state.run_defaults.eval_interval = ctx.run_options.eval_interval;
        ctx.ui_state.run_defaults.save_log = ctx.run_options.save_log;
        ctx.ui_state.run_defaults.save_config = ctx.run_options.save_config;
        ctx.ui_state.run_defaults.save_eval_summary = ctx.run_options.save_eval_summary;
        ctx.ui_state.run_defaults.save_checkpoint = ctx.run_options.save_checkpoint;
        ctx.ui_state.run_defaults.checkpoint_every = ctx.run_options.checkpoint_every;
        ctx.ui_state.run_defaults.auto_export_sog = ctx.run_options.auto_export_sog;
        ctx.ui_state.run_defaults.auto_export_ply = ctx.run_options.auto_export_ply;
        ctx.ui_state.run_defaults.export_background_variants = ctx.run_options.export_background_variants;
        ctx.ui_state.show_frustums = render_settings.show_frustums;
        ctx.ui_state.show_cropbox = render_settings.show_cropbox;
        ctx.ui_state.show_gizmo = ctx.show_gizmo;
        ctx.ui_state.show_hud = ctx.show_hud;
        saveUiState(ctx.ui_state);

#ifdef GSPLAT_ENABLE_MESH
        // Strictly stop and join MeshFlow worker, then release D3D11 mesh viewer resources
        // BEFORE tearing down TrainingSession and D3D11Host.
        ctx.mesh_flow.shutdown();
        ctx.mesh_viewer.shutdown();
#endif
        session.shutdown();
        viewport_tex.reset();
        compare_panel.resetResources();
        renderer.shutdown();
        host.shutdown();
        return 0;
    }

} // namespace geosun::splat::gui
