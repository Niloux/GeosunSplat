/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui_entry.hpp"

#include "app_context.hpp"
#include "cuda_renderer.hpp"
#include "d3d11_host.hpp"
#include "export_modal.hpp"
#include "gui_helpers.hpp"
#include "image_compare.hpp"
#include "log_drawer.hpp"
#include "nav_camera.hpp"
#include "params_panel.hpp"
#include "sidebar_panel.hpp"
#include "status_bar.hpp"
#include "theme.hpp"
#include "title_bar.hpp"
#include "ui_state.hpp"
#include "viewport_bridge.hpp"
#include "viewport_stage.hpp"

#include "app/runtime_context.hpp"
#include "app/training_session.hpp"
#include "core/executable_path.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"

#include <cuda_runtime.h>
#include <imgui.h>

#include <algorithm>
#include <filesystem>
#include <format>
#include <string>
#include <vector>

namespace lfs::gui {

    int run_gui(GuiLaunchOptions options) {
        detachOwnedConsoleIfExplorerLaunch();
        lfs::app::apply_process_tuning();

        const auto preflight = lfs::app::preflight_gpu(options.min_sm);
        if (!preflight.ok) {
            MessageBoxW(
                nullptr,
                L"未检测到可用的 NVIDIA CUDA GPU 或驱动版本过低。",
                L"Geosun Splat",
                MB_ICONERROR | MB_OK);
            lfs::app::teardown_and_exit(1, false);
        }
        const std::string gpu_label = preflight.display_label();

        {
            UiState ui_state = loadUiState();

            D3D11Host host;
            if (!host.create({L"Geosun Splat", ui_state.win_width, ui_state.win_height, true, ui_state.win_maximized})) {
                MessageBoxW(nullptr, L"无法初始化 Direct3D 11 窗口。", L"Geosun Splat", MB_ICONERROR | MB_OK);
                lfs::app::teardown_and_exit(1, false);
            }

            theme::applyGraphiteStyle();
            const auto fonts = theme::loadFonts(lfs::core::getExecutableDir());
            theme::applyDpiScale(host.dpiScale());

            CudaViewportRenderer renderer;
            if (!renderer.initialize()) {
                host.shutdown();
                lfs::app::teardown_and_exit(1, false);
            }

            CudaD3D11Texture viewport_tex;
            NavCamera nav;
            RenderSettings render_settings{};
            render_settings.show_frustums = ui_state.show_frustums;
            render_settings.show_cropbox = ui_state.show_cropbox;

            lfs::app::TrainingSession session;
            ViewportBridge viewport_bridge;
            ParamsPanel params_panel;
            ImageComparePanel compare_panel;

            GuiAppContext ctx{
                session,
                viewport_bridge,
                host,
                renderer,
                viewport_tex,
                nav,
                render_settings,
                ui_state,
                fonts,
                params_panel,
                compare_panel,
                gpu_label,
            };
            ctx.sidebar_open = ui_state.sidebar_open;
            ctx.sidebar_width = ui_state.sidebar_width;
            ctx.sidebar_anim = ctx.sidebar_open ? 1.0f : 0.0f;
            ctx.log_drawer_open = ui_state.log_drawer_open;
            ctx.log_drawer_height = ui_state.log_drawer_height;
            ctx.show_gizmo = ui_state.show_gizmo;
            ctx.show_hud = ui_state.show_hud;

            if (!session.initializeRuntime(ctx.banner_error)) {
                LOG_ERROR("Runtime init failed: {}", ctx.banner_error);
            }

            if (options.initial_params) {
                session.params() = *options.initial_params;
                session.params().optimization.gut = true;
                session.params().optimization.pose_opt = false;
                viewport_bridge.syncRenderSettingsFromParams(session.params(), render_settings);
            }
            if (!options.output_path.empty()) {
                session.params().dataset.output_path = options.output_path;
                session.params().dataset.output_path_explicit = options.output_path_explicit;
            }
            if (!options.config_path.empty()) {
                session.setLoadedConfigPath(options.config_path);
            }

            if (!options.data_path.empty()) {
                ctx.openDataset(options.data_path, false);
            } else if (!options.view_path.empty()) {
                ctx.openFile(options.view_path);
            }

            host.setDropCallback([&ctx](const std::vector<std::filesystem::path>& paths) {
                if (paths.empty())
                    return;
                const auto& p = paths.front();
                std::error_code ec;
                if (std::filesystem::is_directory(p, ec)) {
                    ctx.openDataset(p);
                } else if (p.extension() == ".json") {
                    ctx.openConfig(p);
                } else {
                    ctx.openFile(p);
                }
            });

            host.setCloseCheckCallback([&ctx]() -> bool {
                const auto st = ctx.session.stats().state;
                if (st == lfs::app::SessionState::Training || st == lfs::app::SessionState::Paused) {
                    const int ans = MessageBoxW(
                        ctx.host.hwnd(),
                        L"当前仍有训练正在运行，确定要停止训练并退出吗？",
                        L"确认退出",
                        MB_YESNO | MB_ICONQUESTION);
                    return ans == IDYES;
                }
                return true;
            });

            host.setMinimizedTickCallback([&ctx](const float dt) {
                ctx.session.pollUpdates(dt);
            });

            host.run([&ctx](const float dt, const float dpi_scale) {
                ctx.frame_dt = dt;
                ctx.dpi_scale = dpi_scale;

                theme::applyDpiScale(dpi_scale);
                theme::beginFrame(dt);
                ctx.session.pollUpdates(dt);
                ctx.partition_flow.tick(ctx);
                ctx.mesh_flow.tick(ctx);
                if (const double now_sec = ImGui::GetTime(); (now_sec - ctx.last_vram_poll_sec) >= 0.5) {
                    ctx.last_vram_poll_sec = now_sec;
                    size_t free_b = 0;
                    size_t total_b = 0;
                    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b >= free_b) {
                        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
                        ctx.vram_total_gb = static_cast<double>(total_b) / kGiB;
                        ctx.vram_used_gb = static_cast<double>(total_b - free_b) / kGiB;
                    }
                }
                ctx.nav.update(dt);

                if (const auto load_done = ctx.session.consumeCompletedLoad(); load_done.completed) {
                    if (load_done.success) {
                        ctx.banner_error.clear();
                        ctx.viewport_bridge.syncFromSession(ctx.session);
                        if (load_done.is_dataset || load_done.params_updated) {
                            ctx.viewport_bridge.syncRenderSettingsFromParams(ctx.session.params(), ctx.render_settings);
                        }
                        ctx.viewport_bridge.frameLoadedContent(ctx.session, ctx.nav, ctx.render_settings);
                        ctx.compare_panel.resetResources();
                        pushRecent(ctx.ui_state, load_done.path, load_done.is_dataset);
                        saveUiState(ctx.ui_state);
                        ctx.sidebar_tab = load_done.is_dataset ? 0 : 1;
                        if (ctx.viewport_bridge.cameras().empty() && ctx.main_tab == 1) {
                            ctx.main_tab = 0;
                        }
                        if (load_done.config_auto_loaded) {
                            ctx.showToast("已自动加载数据集配置: trainer.json", ImGui::GetTime(), ToastLevel::Info);
                        }
                    } else {
                        ctx.banner_error = load_done.error;
                    }
                }

                update_unread_logs(ctx);

                if (ctx.main_tab == 1 && ctx.prev_main_tab != 1) {
                    if (ctx.nav.lockedCameraIndex() >= 0)
                        ctx.compare_panel.syncCameraIndex(ctx.nav.lockedCameraIndex());
                    ctx.compare_panel.markDirty();
                }
                ctx.prev_main_tab = ctx.main_tab;

                ctx.stats = ctx.session.stats();
                if (ctx.session.consumeTrainingRenderDirty()) {
                    ctx.training_render_pending = true;
                }
                const bool training_just_ended =
                    (ctx.prev_session_state == lfs::app::SessionState::Training &&
                     ctx.stats.state != lfs::app::SessionState::Training);
                ctx.prev_session_state = ctx.stats.state;
                if (training_just_ended) {
                    ctx.training_render_pending = true;
                }
                ctx.export_status = ctx.session.exportStatus();
                ctx.loading_status = ctx.session.loadingStatus();
                if (ctx.prev_export_active && !ctx.export_status.active && !ctx.export_status.last_message.empty()) {
                    ctx.showToast(ctx.export_status.last_message, ImGui::GetTime(),
                                  ctx.export_status.last_error ? ToastLevel::Error : ToastLevel::Success);
                }
                ctx.prev_export_active = ctx.export_status.active;
                if (!ctx.export_status.active && !ctx.export_toast.empty() && ImGui::GetTime() > ctx.export_toast_expire_sec) {
                    ctx.export_toast.clear();
                }

                // Global hotkeys (only when no text input, active widget, or modal/popup is active)
                const bool shortcut_modal_open = ImGui::IsPopupOpen("快捷键速查##ShortcutsModal");
                if (shortcut_modal_open && !ImGui::GetIO().WantTextInput &&
                    (ImGui::IsKeyPressed(ImGuiKey_F1) ||
                     (ImGui::IsKeyPressed(ImGuiKey_Slash) && ImGui::GetIO().KeyShift))) {
                    ctx.show_shortcuts_modal = true;
                } else if (!ImGui::GetIO().WantTextInput &&
                           !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId)) {
                    if (ImGui::IsKeyPressed(ImGuiKey_B) && ImGui::GetIO().KeyCtrl) {
                        ctx.sidebar_open = !ctx.sidebar_open;
                    }
                    if (ImGui::IsKeyPressed(ImGuiKey_F) && ImGui::GetIO().KeyCtrl) {
                        ctx.sidebar_open = true;
                        ctx.sidebar_tab = 0;
                        ctx.params_panel.requestSearchFocus();
                    }
                    if (ImGui::IsKeyPressed(ImGuiKey_GraveAccent)) {
                        ctx.log_drawer_open = !ctx.log_drawer_open;
                    }
                    if (ImGui::IsKeyPressed(ImGuiKey_F1) ||
                        (ImGui::IsKeyPressed(ImGuiKey_Slash) && ImGui::GetIO().KeyShift)) {
                        ctx.show_shortcuts_modal = true;
                    }
                    if (!ImGui::IsAnyItemActive()) {
                        if (ImGui::IsKeyPressed(ImGuiKey_Tab) && !ctx.viewport_bridge.cameras().empty()) {
                            ctx.main_tab = (ctx.main_tab == 0) ? 1 : 0;
                        }
                        if (ImGui::IsKeyPressed(ImGuiKey_Space) && !ctx.loading_status.active &&
                            (!ctx.session.params().dataset.data_path.empty() || ctx.session.hasTrainer())) {
                            if (ctx.stats.state == lfs::app::SessionState::Training ||
                                ctx.stats.state == lfs::app::SessionState::Paused) {
                                ctx.session.pauseTraining();
                            } else {
                                ctx.startTraining();
                            }
                        }
                        if (ctx.main_tab == 0 && ctx.session.hasRenderableContent()) {
                            const DisplayMode modes[6] = {
                                DisplayMode::RGB,
                                DisplayMode::Depth,
                                DisplayMode::Normal,
                                DisplayMode::Alpha,
                                DisplayMode::Rings,
                                DisplayMode::PointCloud,
                            };
                            const ImGuiKey keys[6] = {
                                ImGuiKey_1, ImGuiKey_2, ImGuiKey_3, ImGuiKey_4, ImGuiKey_5, ImGuiKey_6};
                            for (int k = 0; k < 6; ++k) {
                                if (ImGui::IsKeyPressed(keys[k])) {
                                    ctx.render_settings.display_mode = modes[k];
                                    ctx.nav.markDirty();
                                }
                            }
                        }
                    }
                }

                const std::string src_title = ctx.session.sourceTitle();
                const float title_progress = (ctx.stats.total_iterations > 0)
                                                 ? std::clamp(static_cast<float>(ctx.stats.iteration) / static_cast<float>(ctx.stats.total_iterations), 0.0f, 1.0f)
                                                 : 0.0f;
                std::string desired_title = "Geosun Splat";
                if (ctx.stats.state == lfs::app::SessionState::Training && ctx.stats.total_iterations > 0) {
                    desired_title = std::format("[{:.0f}%] {} - Geosun Splat", title_progress * 100.0f, src_title);
                } else if (ctx.stats.state == lfs::app::SessionState::Paused && ctx.stats.total_iterations > 0) {
                    desired_title = std::format("[已暂停 {:.0f}%] {} - Geosun Splat", title_progress * 100.0f, src_title);
                } else if (ctx.session.hasRenderableContent() || !ctx.session.params().dataset.data_path.empty()) {
                    desired_title = std::format("{} - Geosun Splat", src_title);
                }
                if (desired_title != ctx.last_window_title) {
                    ctx.host.setTitle(lfs::core::utf8_to_wstring(desired_title));
                    ctx.last_window_title = desired_title;
                }

                const ImGuiViewport* vp = ImGui::GetMainViewport();
                ctx.sidebar_anim = theme::smoothDamp(ctx.sidebar_anim, ctx.sidebar_open ? 1.0f : 0.0f, 18.0f, dt);
                const float target_sidebar_w = std::clamp(ctx.sidebar_width * dpi_scale, 280.0f * dpi_scale, 500.0f * dpi_scale);
                const float cur_sidebar_w = target_sidebar_w * ctx.sidebar_anim;

                const float top_bar_pad_y = 6.0f * dpi_scale;
                const float top_bar_h = std::max(42.0f * dpi_scale, ImGui::GetFrameHeight() + top_bar_pad_y * 2.0f);
                const float status_bar_pad_y = 4.0f * dpi_scale;
                const float log_btn_h = ImGui::GetTextLineHeight() + 6.0f * dpi_scale;
                const float status_bar_h = std::max(28.0f * dpi_scale, log_btn_h + status_bar_pad_y * 2.0f);
                const float actual_log_h = ctx.log_drawer_open ? std::clamp(ctx.log_drawer_height * dpi_scale, 110.0f * dpi_scale, 420.0f * dpi_scale) : 0.0f;
                const float body_y = vp->Pos.y + top_bar_h;
                const float body_h = std::max(100.0f, vp->Size.y - top_bar_h - status_bar_h - actual_log_h);
                const float status_y = vp->Pos.y + vp->Size.y - status_bar_h;

                draw_title_bar(ctx, top_bar_h, cur_sidebar_w);
                draw_sidebar_panel(ctx, body_y, body_h, cur_sidebar_w, target_sidebar_w);
                draw_center_stage(ctx, body_y, body_h, cur_sidebar_w);
                if (ctx.log_drawer_open) {
                    draw_log_drawer(ctx, body_y, body_h, actual_log_h);
                }
                draw_status_bar(ctx, status_y, status_bar_h);
                draw_shortcuts_modal(ctx);
                draw_export_modal(ctx);
                ctx.partition_flow.drawModal(ctx);
                ctx.mesh_flow.drawModal(ctx);
            });

            // Save persistent UI layout & preferences before shutdown
            ui_state.win_maximized = host.isMaximized();
            host.windowRestoredSize(ui_state.win_width, ui_state.win_height);
            ui_state.sidebar_open = ctx.sidebar_open;
            ui_state.sidebar_width = ctx.sidebar_width;
            ui_state.log_drawer_open = ctx.log_drawer_open;
            ui_state.log_drawer_height = ctx.log_drawer_height;
            ui_state.show_frustums = render_settings.show_frustums;
            ui_state.show_cropbox = render_settings.show_cropbox;
            ui_state.show_gizmo = ctx.show_gizmo;
            ui_state.show_hud = ctx.show_hud;
            saveUiState(ui_state);

            // Deterministic GPU/D3D11 shutdown order.
            session.shutdown();
            compare_panel.resetResources();
            viewport_tex.reset();
            renderer.shutdown();
            host.shutdown();
        }

        lfs::app::teardown_and_exit(0, true);
    }

} // namespace lfs::gui
