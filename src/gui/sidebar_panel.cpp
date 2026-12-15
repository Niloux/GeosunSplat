/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "sidebar_panel.hpp"

#include "export_modal.hpp"
#include "gui_helpers.hpp"
#include "theme.hpp"

#include "core/path_utils.hpp"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <cmath>
#include <format>
#include <iterator>
#include <string>

namespace lfs::gui {

    void draw_sidebar_panel(
        GuiAppContext& ctx,
        const float body_y,
        const float body_h,
        const float cur_sidebar_w,
        const float target_sidebar_w) {
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        const ImGuiStyle& ui_style = ImGui::GetStyle();
        const float dpi_scale = ctx.dpi_scale;
        const ImU32 hairline_col = theme::colors::u32(theme::colors::kBorderSubtle);

        if (cur_sidebar_w <= 2.0f * dpi_scale)
            return;

        // Slide smoothly off-screen to the left at fixed width so internal content never reflows mid-animation
        ImGui::SetNextWindowPos(ImVec2(vp->Pos.x + cur_sidebar_w - target_sidebar_w, body_y));
        ImGui::SetNextWindowSize(ImVec2(target_sidebar_w, body_h));
        ImGui::PushStyleColor(ImGuiCol_WindowBg, theme::colors::kBgSurface);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::Begin("##Sidebar", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                         ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings |
                         ImGuiWindowFlags_NoScrollbar);

        // Top Sidebar Tab Switcher (full-width equal split)
        constexpr const char* kSidebarTabs[] = {"训练参数", "视口与场景"};
        const float sb_avail_w = ImGui::GetContentRegionAvail().x;
        theme::segmentedToggle("##SidebarTab", kSidebarTabs, 2, &ctx.sidebar_tab, 0.0f, nullptr, nullptr, sb_avail_w);
        ImGui::Spacing();

        const auto& st = ctx.stats;
        const auto& exp_st = ctx.export_status;
        const auto& load_st = ctx.loading_status;

        const bool show_train_card = (!ctx.session.params().dataset.data_path.empty() || ctx.session.hasTrainer()) && !load_st.active;
        const bool show_model_card = !show_train_card && (st.state == lfs::app::SessionState::StandaloneReady);

        float bottom_card_h = 0.0f;
        if (show_train_card) {
            const float base_card_h = 316.0f * dpi_scale + (st.last_eval.has_value() ? 26.0f * dpi_scale : 0.0f);
            bottom_card_h = std::min(base_card_h, std::max(170.0f * dpi_scale, body_h * 0.52f));
        } else if (show_model_card) {
            bottom_card_h = 128.0f * dpi_scale;
        }

        const float scroll_h = bottom_card_h > 0.0f
                                   ? std::max(100.0f, ImGui::GetContentRegionAvail().y - bottom_card_h - 8.0f * dpi_scale)
                                   : ImGui::GetContentRegionAvail().y;

        ImGui::BeginChild("##SidebarScroll", ImVec2(-1.0f, scroll_h), ImGuiChildFlags_None);
        {
            if (ctx.sidebar_tab == 0) {
                auto& ds = ctx.session.params().dataset;

                if (theme::collapsingSection("##SecDsOut", "数据集与输出", true, false, 0, false)) {
                    ImGui::Spacing();
                    const std::string ds_utf8 = lfs::core::path_to_utf8(ds.data_path);
                    const bool has_ds_path = !ds.data_path.empty();
                    const float open_dir_sz = ImGui::GetFrameHeight();
                    const float browse_w = std::max(54.0f * dpi_scale,
                                                    ImGui::CalcTextSize("浏览").x + ui_style.FramePadding.x * 2.0f);
                    const float ds_row_y = ImGui::GetCursorScreenPos().y;
                    const float ds_row_right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(theme::colors::kTextSecondary, "输入:");
                    ImGui::SameLine();
                    if (has_ds_path) {
                        const float path_avail = std::max(
                            40.0f * dpi_scale,
                            ImGui::GetContentRegionAvail().x - open_dir_sz - ui_style.ItemSpacing.x);
                        const std::string disp_ds = theme::elideMiddleUtf8(ds_utf8, path_avail, 0.65f);
                        ImGui::AlignTextToFramePadding();
                        ImGui::TextUnformatted(disp_ds.c_str());
                        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
                            ImGui::SetTooltip("%s", ds_utf8.c_str());
                        ImGui::SameLine(0.0f, 0.0f);
                        ImGui::SetCursorScreenPos(ImVec2(ds_row_right - open_dir_sz, ds_row_y));
                        if (theme::ghostIconButton("##OpenDsDir", theme::IconType::Folder, "在资源管理器中打开数据集目录")) {
                            openDirectoryInExplorer(ds.data_path);
                        }
                    } else {
                        const float hint_avail = std::max(
                            40.0f * dpi_scale,
                            ImGui::GetContentRegionAvail().x - browse_w - ui_style.ItemSpacing.x);
                        const std::string disp_hint = truncateUtf8ToWidth("未选择 (支持拖放目录)", hint_avail);
                        ImGui::AlignTextToFramePadding();
                        ImGui::TextColored(theme::colors::kTextMuted, "%s", disp_hint.c_str());
                        ImGui::SameLine(0.0f, 0.0f);
                        ImGui::SetCursorScreenPos(ImVec2(ds_row_right - browse_w, ds_row_y));
                        ImGui::BeginDisabled(load_st.active);
                        if (ImGui::Button("浏览##PickDsDir", ImVec2(browse_w, 0.0f))) {
                            ctx.openDataset(D3D11Host::pickFolder(ctx.host.hwnd(), L"选择 COLMAP 数据集目录"));
                        }
                        if (ImGui::IsItemHovered())
                            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                        ImGui::EndDisabled();
                    }

                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(theme::colors::kTextSecondary, "输出:");
                    ImGui::SameLine();
                    std::string out_buf = lfs::core::path_to_utf8(ds.output_path);
                    out_buf.resize(512, '\0');
                    std::error_code out_ec;
                    const bool has_out_dir = !ds.output_path.empty() && std::filesystem::exists(ds.output_path, out_ec);
                    const float out_open_reserve = has_out_dir ? (open_dir_sz + ui_style.ItemSpacing.x) : 0.0f;
                    ImGui::SetNextItemWidth(-(browse_w + ui_style.ItemSpacing.x + out_open_reserve));
                    if (ImGui::InputTextWithHint("##OutputDir", "输出目录 (留空则自动生成)", out_buf.data(), out_buf.size())) {
                        ds.output_path = lfs::core::utf8_to_path(out_buf.c_str());
                        ds.output_path_explicit = !ds.output_path.empty();
                    }
                    if (!ds.output_path.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) {
                        ImGui::SetTooltip("%s", lfs::core::path_to_utf8(ds.output_path).c_str());
                    }
                    ImGui::SameLine();
                    if (ImGui::Button("浏览", ImVec2(browse_w, 0.0f))) {
                        if (auto p = D3D11Host::pickFolder(ctx.host.hwnd(), L"选择输出目录"); !p.empty()) {
                            ds.output_path = p;
                            ds.output_path_explicit = true;
                        }
                    }
                    if (ImGui::IsItemHovered())
                        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                    if (has_out_dir) {
                        ImGui::SameLine();
                        if (theme::ghostIconButton("##OpenOutDir", theme::IconType::Folder, "在资源管理器中打开输出目录")) {
                            openDirectoryInExplorer(ds.output_path);
                        }
                    }

                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(theme::colors::kTextSecondary,
                                       "相机: %d 训练 / %d 验证", ctx.session.trainCameraCount(), ctx.session.valCameraCount());
                    if (ctx.session.cropboxGeom().has_value()) {
                        ImGui::SameLine();
                        ImGui::AlignTextToFramePadding();
                        ImGui::TextColored(theme::colors::kWarning, "  [Auto-CropBox]");
                    }
                }

                const bool lock_core = (st.state == lfs::app::SessionState::Training ||
                                        st.state == lfs::app::SessionState::Paused ||
                                        load_st.active);
                bool params_nav_dirty = false;
                ctx.params_panel.drawTrainingParams(
                    ctx.session.params(),
                    ctx.render_settings,
                    lock_core,
                    ctx.session.needsDatasetReload(),
                    dpi_scale,
                    ParamsPanelCallbacks{
                        .on_save_json = [&]() {
                            if (auto dst = D3D11Host::pickSaveFile(
                                    ctx.host.hwnd(), L"保存训练配置", L"JSON 文件 (*.json)", L"*.json", L"json", L"trainer.json");
                                !dst.empty()) {
                                std::string err;
                                if (!ctx.session.saveConfigJson(dst, err)) {
                                    ctx.banner_error = err;
                                } else {
                                    ctx.showToast("已保存配置: " + lfs::core::path_to_utf8(dst), ImGui::GetTime());
                                }
                            }
                        },
                        .on_pick_bg_image = [&]() {
                            return D3D11Host::pickOpenFile(
                                ctx.host.hwnd(),
                                L"选择背景图像",
                                L"图像文件 (*.png;*.jpg;*.jpeg;*.bmp;*.webp)",
                                L"*.png;*.jpg;*.jpeg;*.bmp;*.webp");
                        },
                        .on_pick_ppisp_sidecar = [&]() {
                            return D3D11Host::pickOpenFile(
                                ctx.host.hwnd(),
                                L"选择 PPISP Sidecar 文件",
                                L"PPISP / JSON 文件 (*.ppisp;*.json;*.*)",
                                L"*.ppisp;*.json;*.*");
                        },
                    },
                    params_nav_dirty);
                if (params_nav_dirty)
                    ctx.nav.markDirty();
            } else {
                bool vp_nav_dirty = false;
                const float prev_vfov = ctx.render_settings.vfov_deg;
                const bool reset_viewport = ctx.params_panel.drawViewportParams(
                    ctx.render_settings,
                    ctx.session.hasSplats(),
                    ctx.session.hasPointCloud(),
                    st.has_skybox,
                    st.has_ppisp,
                    ctx.session.cropboxGeom().has_value(),
                    ctx.show_gizmo,
                    ctx.show_hud,
                    dpi_scale,
                    vp_nav_dirty);
                if (reset_viewport && ctx.viewport_bridge.usesStandaloneWorldUp(ctx.session))
                    ctx.viewport_bridge.resetStandaloneWorldUp(ctx.nav);
                if (std::abs(ctx.render_settings.vfov_deg - prev_vfov) > 1e-4f ||
                    (vp_nav_dirty && ctx.render_settings.lens_mode == ViewportLensMode::Pinhole &&
                     std::abs(ctx.nav.vfovDeg() - ctx.render_settings.vfov_deg) > 1e-4f)) {
                    ctx.nav.setVfovDeg(ctx.render_settings.vfov_deg);
                }
                if (vp_nav_dirty)
                    ctx.nav.markDirty();
            }
        }
        ImGui::EndChild();

        // Contextual bottom card (Training Dashboard OR Standalone Model Summary)
        bool request_reset_modal = false;
        if (show_train_card) {
            ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::colors::kBgElevated);
            ImGui::BeginChild("##TrainingCard", ImVec2(-1.0f, -1.0f), ImGuiChildFlags_Borders);
            {
                const float card_w = ImGui::GetContentRegionAvail().x;
                const float hdr_y = ImGui::GetCursorPosY();
                theme::statusBadge(stateLabel(st.state), stateColor(st.state));

                const std::string step_str = (st.total_iterations > 0)
                                                 ? std::format("{} / {}", st.iteration, st.total_iterations)
                                                 : std::format("目标 {} 步", ctx.session.params().optimization.iterations);
                const float mono_delta = ctx.fonts.mono ? theme::fontBaselineDelta(ctx.fonts.mono, theme::kFontSizeMono) : 0.0f;
                if (ctx.fonts.mono)
                    ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeMono);
                const float step_w = ImGui::CalcTextSize(step_str.c_str()).x;
                ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 8.0f, card_w - step_w));
                ImGui::SetCursorPosY(std::floor(hdr_y + mono_delta + 0.5f));
                ImGui::TextColored(theme::colors::kTextSecondary, "%s", step_str.c_str());
                if (ctx.fonts.mono)
                    ImGui::PopFont();

                const float progress = (st.total_iterations > 0)
                                           ? std::clamp(static_cast<float>(st.iteration) / static_cast<float>(st.total_iterations), 0.0f, 1.0f)
                                           : 0.0f;
                const bool running = (st.state == lfs::app::SessionState::Training);
                const bool paused = (st.state == lfs::app::SessionState::Paused);
                theme::slimProgressBar(progress, 5.0f * dpi_scale, running);

                const float stop_w = std::max(60.0f * dpi_scale, theme::iconTextButtonWidth("停止"));
                const float rst_w = std::max(60.0f * dpi_scale, theme::iconTextButtonWidth("重置"));
                const float primary_w = std::max(68.0f * dpi_scale, card_w - stop_w - rst_w - ui_style.ItemSpacing.x * 2.0f);

                if (!running)
                    theme::pushPrimaryButtonColors();
                ImGui::BeginDisabled(ctx.mesh_flow.active());
                const char* primary_lbl = running ? "暂停" : (paused ? "继续训练" : "开始训练");
                const auto primary_icon = running ? theme::IconType::Pause : theme::IconType::Play;
                if (theme::iconTextButton(primary_lbl, primary_icon, ImVec2(primary_w, 0.0f))) {
                    if (running || paused) {
                        ctx.session.pauseTraining();
                    } else {
                        ctx.startTraining();
                    }
                }
                ImGui::EndDisabled();
                if (!running)
                    theme::popButtonColors();

                ImGui::SameLine();
                ImGui::BeginDisabled(!running && !paused);
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, theme::colors::kDanger);
                ImGui::PushStyleColor(ImGuiCol_ButtonActive, theme::colors::kDangerActive);
                if (theme::iconTextButton("停止", theme::IconType::Stop, ImVec2(stop_w, 0.0f))) {
                    ctx.session.stopTraining();
                }
                ImGui::PopStyleColor(2);
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
                    ImGui::SetTooltip("停止训练 (保留当前模型以便查看或导出)");
                ImGui::EndDisabled();

                ImGui::SameLine();
                const bool can_reset = ctx.session.hasTrainer() || ctx.session.hasRenderableContent();
                ImGui::BeginDisabled(!can_reset || ctx.mesh_flow.active());
                if (theme::iconTextButton("重置", theme::IconType::Reset, ImVec2(rst_w, 0.0f))) {
                    if (running || paused || st.iteration > 0) {
                        request_reset_modal = true;
                    } else {
                        ctx.resetTraining();
                    }
                }
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
                    ImGui::SetTooltip("重置训练状态并重新加载数据集");
                ImGui::EndDisabled();

                ImGui::Spacing();
                ImGui::BeginDisabled(ctx.partition_flow.active() || ctx.mesh_flow.active());
                if (theme::iconTextButton("分块训练", theme::IconType::Layers, ImVec2(card_w, 0.0f))) {
                    ctx.partition_flow.setOpen(true);
                }
                ImGui::EndDisabled();
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
                    ImGui::SetTooltip("把数据集按相机分区，逐块训练后合并；相机模型与 mask 保持不变");

                ImGui::BeginDisabled(!ctx.session.hasSplats() || running || paused ||
                                     ctx.partition_flow.active() || ctx.mesh_flow.active());
                if (theme::iconTextButton("生成 Mesh", theme::IconType::Box, ImVec2(card_w, 0.0f))) {
                    ctx.mesh_flow.setOpen(true);
                }
                ImGui::EndDisabled();
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
                    ImGui::SetTooltip("从当前模型提取表面，输出顶点色 PLY；生成期间视口暂停");

                // 2x2 KPI Tile Grid
                const float kpi_gap = ui_style.ItemSpacing.x * 0.75f;
                const float tile_w = (card_w - kpi_gap) * 0.5f;
                const std::string loss_s = (st.iteration > 0 && std::isfinite(st.loss))
                                               ? std::format("{:.5f}", st.loss)
                                               : "—";
                const std::string splats_s = theme::formatCount(st.splat_count);
                const double avg_iters_per_sec = (st.elapsed_seconds > 0.5 && st.iteration > 0)
                                                     ? (static_cast<double>(st.iteration) / st.elapsed_seconds)
                                                     : 0.0;
                const double iters_per_sec =
                    (running && st.recent_iters_per_sec > 0.01) ? st.recent_iters_per_sec : avg_iters_per_sec;
                const std::string speed_s = (iters_per_sec > 0.01)
                                                ? std::format("{:.1f} it/s", iters_per_sec)
                                                : "—";
                std::string time_s = formatDuration(st.elapsed_seconds);
                if (running && iters_per_sec > 0.01 && st.total_iterations > st.iteration) {
                    const double eta_sec = static_cast<double>(st.total_iterations - st.iteration) / iters_per_sec;
                    time_s = std::format("{} / {}", time_s, formatDuration(eta_sec));
                }

                theme::kpiTile("Loss", loss_s.c_str(), ctx.fonts.mono, theme::colors::kTextPrimary, tile_w);
                ImGui::SameLine(0.0f, kpi_gap);
                theme::kpiTile("高斯点数", splats_s.c_str(), ctx.fonts.mono, theme::colors::kTextPrimary, tile_w);

                theme::kpiTile("训练速度", speed_s.c_str(), ctx.fonts.mono, theme::colors::kTextSecondary, tile_w);
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal) && avg_iters_per_sec > 0.01) {
                    ImGui::SetTooltip("实时 (5s 滑窗): %.1f it/s\n全程均值: %.1f it/s",
                                      iters_per_sec, avg_iters_per_sec);
                }
                ImGui::SameLine(0.0f, kpi_gap);
                theme::kpiTile("已耗时 / ETA", time_s.c_str(), ctx.fonts.mono, theme::colors::kTextSecondary, tile_w);

                ImGui::Checkbox("训练时暂停实时预览", &ctx.pause_viewport_during_training);
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) {
                    ImGui::SetTooltip("暂停训练过程中的自动视口刷新 (仍可手动拖动视角)，在大场景下可避免预览光栅化拖慢训练");
                }

                if (st.last_eval.has_value()) {
                    if (ctx.fonts.mono)
                        ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeMono);
                    if (st.last_eval->lpips.has_value()) {
                        ImGui::TextColored(theme::colors::kInfo,
                                           "Eval PSNR %.2f dB · SSIM %.4f · LPIPS %.4f",
                                           st.last_eval->psnr, st.last_eval->ssim, *st.last_eval->lpips);
                    } else {
                        ImGui::TextColored(theme::colors::kInfo,
                                           "Eval PSNR %.2f dB · SSIM %.4f",
                                           st.last_eval->psnr, st.last_eval->ssim);
                    }
                    if (ctx.fonts.mono)
                        ImGui::PopFont();
                }

                const auto& iters = ctx.session.lossIters();
                const auto& vals = ctx.session.lossValues();
                const auto& ema_vals = ctx.session.lossEmaValues();
                constexpr size_t kMaxPlotPoints = 2000;
                const float last_iter_val = iters.empty() ? 0.0f : iters.back();
                if (iters.size() <= kMaxPlotPoints || vals.size() != iters.size()) {
                    ctx.loss_plot_src_count = iters.size();
                    ctx.loss_plot_last_iter = last_iter_val;
                    ctx.loss_plot_iters.clear();
                    ctx.loss_plot_vals.clear();
                    ctx.loss_plot_ema.clear();
                } else if (ctx.loss_plot_src_count != iters.size() || ctx.loss_plot_last_iter != last_iter_val) {
                    ctx.loss_plot_src_count = iters.size();
                    ctx.loss_plot_last_iter = last_iter_val;
                    const size_t n = iters.size();
                    const bool has_ema = (ema_vals.size() == n);
                    ctx.loss_plot_iters.resize(kMaxPlotPoints);
                    ctx.loss_plot_vals.resize(kMaxPlotPoints);
                    if (has_ema) {
                        ctx.loss_plot_ema.resize(kMaxPlotPoints);
                    } else {
                        ctx.loss_plot_ema.clear();
                    }
                    ctx.loss_plot_iters[0] = iters[0];
                    ctx.loss_plot_vals[0] = vals[0];
                    if (has_ema)
                        ctx.loss_plot_ema[0] = ema_vals[0];

                    const size_t inner_bins = kMaxPlotPoints - 2;
                    const size_t inner_count = n - 2;
                    for (size_t b = 0; b < inner_bins; ++b) {
                        const size_t start = 1 + (b * inner_count) / inner_bins;
                        const size_t end = std::max(start + 1, 1 + ((b + 1) * inner_count) / inner_bins);
                        double sum_x = 0.0;
                        double sum_y = 0.0;
                        double sum_ema = 0.0;
                        for (size_t i = start; i < end; ++i) {
                            sum_x += iters[i];
                            sum_y += vals[i];
                            if (has_ema)
                                sum_ema += ema_vals[i];
                        }
                        const double inv = 1.0 / static_cast<double>(end - start);
                        ctx.loss_plot_iters[b + 1] = static_cast<float>(sum_x * inv);
                        ctx.loss_plot_vals[b + 1] = static_cast<float>(sum_y * inv);
                        if (has_ema)
                            ctx.loss_plot_ema[b + 1] = static_cast<float>(sum_ema * inv);
                    }
                    ctx.loss_plot_iters[kMaxPlotPoints - 1] = iters.back();
                    ctx.loss_plot_vals[kMaxPlotPoints - 1] = vals.back();
                    if (has_ema)
                        ctx.loss_plot_ema[kMaxPlotPoints - 1] = ema_vals.back();
                }

                const auto& plot_iters = (iters.size() <= kMaxPlotPoints || vals.size() != iters.size()) ? iters : ctx.loss_plot_iters;
                const auto& plot_vals = (iters.size() <= kMaxPlotPoints || vals.size() != iters.size()) ? vals : ctx.loss_plot_vals;
                const auto& plot_ema = (iters.size() <= kMaxPlotPoints || vals.size() != iters.size()) ? ema_vals : ctx.loss_plot_ema;

                if (plot_iters.empty()) {
                    ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::colors::kBgCanvas);
                    ImGui::BeginChild("##LossPlaceholder", ImVec2(-1.0f, -1.0f),
                                      ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
                    {
                        const char* msg = "开始训练后显示实时 Loss 曲线";
                        const ImVec2 msg_sz = ImGui::CalcTextSize(msg);
                        const ImVec2 box_sz = ImGui::GetContentRegionAvail();
                        ImGui::SetCursorPos(ImVec2(
                            ImGui::GetCursorPosX() + std::max(0.0f, (box_sz.x - msg_sz.x) * 0.5f),
                            ImGui::GetCursorPosY() + std::max(0.0f, (box_sz.y - msg_sz.y) * 0.5f)));
                        ImGui::TextColored(theme::colors::kTextMuted, "%s", msg);
                    }
                    ImGui::EndChild();
                    ImGui::PopStyleColor();
                } else if (ImPlot::BeginPlot("##LossPlot", ImVec2(-1.0f, -1.0f),
                                             ImPlotFlags_NoLegend | ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect)) {
                    ImPlot::SetupAxes(nullptr, nullptr,
                                      ImPlotAxisFlags_AutoFit | ImPlotAxisFlags_NoTickLabels,
                                      ImPlotAxisFlags_AutoFit);
                    const int count = static_cast<int>(plot_iters.size());
                    if (plot_ema.size() == plot_iters.size()) {
                        ImPlotSpec shade_spec;
                        shade_spec.FillColor = theme::colors::kAccent;
                        shade_spec.FillAlpha = 0.16f;
                        ImPlot::PlotShaded("LossFill", plot_iters.data(), plot_ema.data(), count, 0.0, shade_spec);
                    }
                    ImPlotSpec raw_spec;
                    raw_spec.LineColor = ImVec4(
                        theme::colors::kAccent.x,
                        theme::colors::kAccent.y,
                        theme::colors::kAccent.z,
                        0.32f);
                    raw_spec.LineWeight = 1.0f;
                    ImPlot::PlotLine("LossRaw", plot_iters.data(), plot_vals.data(), count, raw_spec);

                    if (plot_ema.size() == plot_iters.size()) {
                        ImPlotSpec ema_spec;
                        ema_spec.LineColor = theme::colors::kAccent;
                        ema_spec.LineWeight = 2.0f;
                        ImPlot::PlotLine("LossEMA", plot_iters.data(), plot_ema.data(), count, ema_spec);
                    }

                    if (ImPlot::IsPlotHovered() && count > 0) {
                        const ImPlotPoint mouse_pt = ImPlot::GetPlotMousePos();
                        const auto it = std::lower_bound(plot_iters.begin(), plot_iters.end(), static_cast<float>(mouse_pt.x));
                        size_t idx = static_cast<size_t>(std::distance(plot_iters.begin(), it));
                        if (idx >= plot_iters.size())
                            idx = plot_iters.size() - 1;
                        const ImVec2 px = ImPlot::PlotToPixels(ImPlotPoint(plot_iters[idx], plot_vals[idx]));
                        const ImVec2 plot_pos = ImPlot::GetPlotPos();
                        const ImVec2 plot_sz = ImPlot::GetPlotSize();
                        ImPlot::GetPlotDrawList()->AddLine(
                            ImVec2(px.x, plot_pos.y),
                            ImVec2(px.x, plot_pos.y + plot_sz.y),
                            IM_COL32(255, 255, 255, 70), 1.0f);
                        const float ema_v = (idx < plot_ema.size()) ? plot_ema[idx] : plot_vals[idx];
                        ImGui::SetTooltip("步数: %.0f\nLoss: %.5f\nEMA: %.5f", plot_iters[idx], plot_vals[idx], ema_v);
                    }
                    ImPlot::EndPlot();
                }
            }
            ImGui::EndChild();
            ImGui::PopStyleColor();
        } else if (show_model_card) {
            const auto ms = ctx.session.modelSummary();
            ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::colors::kBgElevated);
            ImGui::BeginChild("##ModelSummaryCard", ImVec2(-1.0f, -1.0f), ImGuiChildFlags_Borders);
            {
                theme::statusBadge(ms.is_point_cloud ? "点云已加载" : "模型已加载", theme::colors::kInfo);
                const float card_w = ImGui::GetContentRegionAvail().x;
                const float kpi_gap = ui_style.ItemSpacing.x * 0.75f;
                const float tile_w = (card_w - kpi_gap) * 0.5f;
                const std::string cnt_s = theme::formatCount(ms.splat_count);
                const std::string sh_s = ms.is_point_cloud ? "点云 (RGB)" : std::format("SH {}", ms.sh_degree);
                theme::kpiTile(ms.is_point_cloud ? "点云点数" : "高斯点数",
                               cnt_s.c_str(), ctx.fonts.mono, theme::colors::kTextPrimary, tile_w);
                ImGui::SameLine(0.0f, kpi_gap);
                theme::kpiTile("阶数 / 类型", sh_s.c_str(), ctx.fonts.mono, theme::colors::kTextSecondary, tile_w);

                const float btn_w = (card_w - kpi_gap) * 0.5f;
                ImGui::BeginDisabled(!ctx.session.hasSplats() || exp_st.active);
                if (theme::iconTextButton("导出模型", theme::IconType::Export, ImVec2(btn_w, 0.0f))) {
                    open_export_modal(ctx, 0);
                }
                ImGui::EndDisabled();
                ImGui::SameLine(0.0f, kpi_gap);
                ImGui::BeginDisabled(!ctx.viewport_tex.valid());
                if (theme::iconTextButton("保存截图", theme::IconType::Camera, ImVec2(btn_w, 0.0f))) {
                    if (auto dst = D3D11Host::pickSaveFile(
                            ctx.host.hwnd(), L"保存当前视口截图", L"PNG 图像 (*.png)", L"*.png", L"png", L"screenshot.png");
                        !dst.empty()) {
                        std::string err;
                        if (ctx.viewport_bridge.saveScreenshotPng(ctx.viewport_tex, dst, err)) {
                            ctx.showToast("已保存截图: " + lfs::core::path_to_utf8(dst), ImGui::GetTime());
                        } else {
                            ctx.banner_error = err;
                        }
                    }
                }
                ImGui::EndDisabled();
            }
            ImGui::EndChild();
            ImGui::PopStyleColor();
        }

        if (request_reset_modal) {
            ImGui::OpenPopup("确认重置训练##ConfirmReset");
        }
        ImGui::SetNextWindowPos(vp->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
        if (ImGui::BeginPopupModal("确认重置训练##ConfirmReset", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::TextWrapped("确定要重置当前训练吗？\n当前已完成 %d / %d 步训练，重置后进度将被清空并重新加载数据集。",
                               st.iteration, st.total_iterations);
            ImGui::Spacing();
            const float modal_btn_w = 110.0f * dpi_scale;
            const float total_btns_w = modal_btn_w * 2.0f + ui_style.ItemSpacing.x;
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, ImGui::GetContentRegionAvail().x - total_btns_w));
            if (ImGui::Button("取消", ImVec2(modal_btn_w, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();
            theme::pushDangerButtonColors();
            if (ImGui::Button("确认重置", ImVec2(modal_btn_w, 0.0f))) {
                ctx.resetTraining();
                ImGui::CloseCurrentPopup();
            }
            theme::popButtonColors();
            ImGui::EndPopup();
        }

        ImGui::GetWindowDrawList()->AddLine(
            ImVec2(vp->Pos.x + cur_sidebar_w - 1.0f, body_y),
            ImVec2(vp->Pos.x + cur_sidebar_w - 1.0f, body_y + body_h),
            hairline_col, 1.0f);
        ImGui::End();
        ImGui::PopStyleVar();
        ImGui::PopStyleColor();

        // Sidebar vertical splitter handle
        if (ctx.sidebar_open) {
            const float splitter_w = 6.0f * dpi_scale;
            ImGui::SetNextWindowPos(ImVec2(vp->Pos.x + cur_sidebar_w - splitter_w * 0.5f, body_y));
            ImGui::SetNextWindowSize(ImVec2(splitter_w, body_h));
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
            ImGui::Begin("##SidebarSplit", nullptr,
                         ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                             ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoSavedSettings);
            ImGui::InvisibleButton("##SplitDrag", ImVec2(splitter_w, body_h));
            const bool split_hov = ImGui::IsItemHovered();
            const bool split_act = ImGui::IsItemActive();
            if (split_hov || split_act) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
                const ImU32 bar_col = theme::colors::u32(split_act ? theme::colors::kAccent : theme::colors::kBorderStrong);
                ImGui::GetWindowDrawList()->AddLine(
                    ImVec2(vp->Pos.x + cur_sidebar_w - 0.5f, body_y),
                    ImVec2(vp->Pos.x + cur_sidebar_w - 0.5f, body_y + body_h),
                    bar_col, 2.0f * dpi_scale);
            }
            if (split_hov && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                ctx.sidebar_width = 340.0f;
            } else if (split_act) {
                ctx.sidebar_width = std::clamp(ctx.sidebar_width + ImGui::GetIO().MouseDelta.x / dpi_scale, 280.0f, 500.0f);
            }
            ImGui::End();
            ImGui::PopStyleVar();
        }
    }

} // namespace lfs::gui
