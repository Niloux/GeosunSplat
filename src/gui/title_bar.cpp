/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/title_bar.hpp"

#include "core/path_utils.hpp"
#include "gui/app_context.hpp"
#include "gui/export_modal.hpp"
#include "gui/gui_helpers.hpp"
#ifdef GSPLAT_ENABLE_MESH
#include "gui/mesh_modal.hpp"
#endif
#include "gui/theme.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <format>
#include <vector>

namespace geosun::splat::gui {

    void draw_title_bar(
        GuiAppContext& ctx,
        float top_bar_h,
        float cur_left_w,
        float cur_right_w) {
        if (top_bar_h <= 2.0f) {
            ctx.host.setTitleBarHitRegion(0, {}, false);
            return;
        }

        const ImGuiViewport* vp = ImGui::GetMainViewport();
        const ImGuiStyle& ui_style = ImGui::GetStyle();
        const float dpi = ctx.dpi_scale;
        const float pad_x = 12.0f * dpi;
        const float pad_y = 5.0f * dpi;
        const ImU32 hairline_col = theme::colors::u32(theme::colors::kBorderSubtle);
        std::string src_title = ctx.session.sourceTitle();
#ifdef GSPLAT_ENABLE_MESH
        if (src_title.empty() && ctx.mesh_viewer.hasContent()) {
            src_title = ctx.mesh_viewer.info().display_name;
        }
#endif
        const bool loaded = ctx.hasLoadedScene();

        ImGui::SetNextWindowPos(vp->Pos);
        ImGui::SetNextWindowSize(ImVec2(vp->Size.x, top_bar_h));
        ImGui::PushStyleColor(ImGuiCol_WindowBg, theme::colors::kBgSurface);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(pad_x, pad_y));
        ImGui::Begin("##TopBar", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                         ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoScrollbar |
                         ImGuiWindowFlags_NoSavedSettings);
        {
            std::vector<RECT> titlebar_rects;
            auto recordTitlebarItem = [&]() {
                const ImVec2 rmin = ImGui::GetItemRectMin();
                const ImVec2 rmax = ImGui::GetItemRectMax();
                titlebar_rects.push_back(RECT{
                    static_cast<LONG>(std::floor(rmin.x - vp->Pos.x)),
                    static_cast<LONG>(std::floor(rmin.y - vp->Pos.y)),
                    static_cast<LONG>(std::ceil(rmax.x - vp->Pos.x)),
                    static_cast<LONG>(std::ceil(rmax.y - vp->Pos.y)),
                });
            };

            const float item_h = ImGui::GetFrameHeight();
            const float bar_item_y = (top_bar_h - item_h) * 0.5f;
            const float win_btn_w = 42.0f * dpi;
            const float win_ctrl_w = win_btn_w * 3.0f;

            // Brand logo + Wordmark
            ImGui::SetCursorPos(ImVec2(pad_x, bar_item_y + (item_h - 18.0f * dpi) * 0.5f));
            {
                const float logo_sz = 18.0f * dpi;
                const ImVec2 lp = ImGui::GetCursorScreenPos();
                ImGui::Dummy(ImVec2(logo_sz, logo_sz));
                theme::drawBrandLogo(
                    ImGui::GetWindowDrawList(),
                    ImVec2(lp.x + logo_sz * 0.5f, lp.y + logo_sz * 0.5f),
                    logo_sz);
            }

            ImGui::SameLine(0.0f, 8.0f * dpi);
            ImGui::SetCursorPosY(bar_item_y);
            if (ctx.fonts.ui_semibold)
                ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted("Geosun Splat");
            if (ctx.fonts.ui_semibold)
                ImGui::PopFont();

            const bool is_ds = ctx.isDatasetScene();
            const bool has_cams = !ctx.viewport_bridge.cameras().empty();
            const bool show_center_tabs = loaded && has_cams;
            constexpr const char* kMainTabs[] = {"3D 视口", "图像对比"};
            const float toggle_w = show_center_tabs ? theme::segmentedToggleWidth(kMainTabs, 2) : 0.0f;

            const char* cmd_lbl = "Ctrl+K";
            const float cmd_w = theme::iconTextButtonWidth(cmd_lbl);
            constexpr const char* kModeTabs[] = {"工作室", "专家"};
            const float mode_seg_w = is_ds ? theme::segmentedToggleWidth(kModeTabs, 2, item_h) : 0.0f;
            const float open_w = theme::ghostDropdownButtonWidth("打开");
            const float export_w = theme::ghostDropdownButtonWidth("导出");
            const int scale_pct = static_cast<int>(std::lround(ctx.ui_scale_multiplier * 100.0f));
            const std::string scale_lbl = std::format("{}%", scale_pct);
            const float scale_chev_w = 12.0f * dpi;
            const float scale_w = ImGui::CalcTextSize(scale_lbl.c_str()).x + ui_style.FramePadding.x * 1.4f + scale_chev_w;
            const float help_w = item_h;

            float right_group_w = cmd_w + ui_style.ItemSpacing.x +
                                  (is_ds ? (mode_seg_w + ui_style.ItemSpacing.x) : 0.0f) +
                                  open_w + ui_style.ItemSpacing.x +
                                  export_w + ui_style.ItemSpacing.x +
                                  scale_w + ui_style.ItemSpacing.x +
                                  help_w;
            const float right_actions_start_x = vp->Size.x - win_ctrl_w - 14.0f * dpi - right_group_w;

            const float stage_center_x = cur_left_w + std::max(0.0f, vp->Size.x - cur_left_w - cur_right_w) * 0.5f;
            const float ideal_center_x = stage_center_x - toggle_w * 0.5f;

            if (loaded && !src_title.empty()) {
                ImGui::SameLine(0.0f, 0.0f);
                ImGui::SetCursorPosY(bar_item_y);
                ImGui::AlignTextToFramePadding();
                ImGui::TextColored(theme::colors::kTextMuted, "  /  ");

                ImGui::SameLine(0.0f, 0.0f);
                const float title_start_x = ImGui::GetCursorPosX();
                const float right_limit = show_center_tabs
                                              ? std::max(title_start_x + 40.0f * dpi, std::min(ideal_center_x, right_actions_start_x - toggle_w - 14.0f * dpi))
                                              : right_actions_start_x;
                const float avail_title_w = std::max(0.0f, right_limit - title_start_x - 14.0f * dpi);

                std::string live_s;
                float live_w = 0.0f;
                if (ctx.stats.state == app::SessionState::Training || ctx.stats.state == app::SessionState::Paused) {
                    if (ctx.stats.is_partitioned) {
                        const int pct = std::clamp(
                            static_cast<int>(std::lround(ctx.stats.partition_overall_progress * 100.0f)), 0, 100);
                        if (ctx.stats.partition_blocks_total > 0) {
                            live_s = std::format("分块 {}/{} · {}%",
                                                 ctx.stats.partition_blocks_done,
                                                 ctx.stats.partition_blocks_total, pct);
                        } else {
                            live_s = std::format("分块 · {}%", pct);
                        }
                    } else {
                        live_s = std::format("{} / {}", ctx.stats.iteration, std::max(1, ctx.stats.total_iterations));
                    }
                    if (ctx.fonts.mono)
                        ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                    else
                        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                    live_w = ImGui::CalcTextSize(live_s.c_str()).x + 20.0f * dpi;
                    ImGui::PopFont();
                }
                const bool show_live = (!live_s.empty() && avail_title_w > live_w + 64.0f * dpi);
                const std::string disp_title = truncateUtf8ToWidth(src_title, avail_title_w - (show_live ? live_w : 0.0f));
                if (!disp_title.empty()) {
                    ImGui::SetCursorPosY(bar_item_y);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(theme::colors::kTextSecondary, "%s", disp_title.c_str());
                }
                if (show_live) {
                    ImGui::SameLine(0.0f, 10.0f * dpi);
                    const ImVec2 dp = ImGui::GetCursorScreenPos();
                    const float cy = vp->Pos.y + top_bar_h * 0.5f;
                    const ImVec4 dot_col = (ctx.stats.state == app::SessionState::Training)
                                               ? theme::colors::kSuccess
                                               : theme::colors::kWarning;
                    ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(dp.x + 3.0f * dpi, cy), 3.0f * dpi, theme::colors::u32(dot_col), 10);
                    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 10.0f * dpi);
                    if (ctx.fonts.mono)
                        ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                    else
                        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                    const float live_y = std::floor((top_bar_h - ImGui::GetTextLineHeight()) * 0.5f + 0.5f);
                    ImGui::SetCursorPosY(live_y);
                    ImGui::TextColored(dot_col, "%s", live_s.c_str());
                    ImGui::PopFont();
                }
            }

            if (show_center_tabs) {
                const float min_cx = ImGui::GetCursorPosX() + 12.0f * dpi;
                const float max_cx = std::max(min_cx, right_actions_start_x - toggle_w - 12.0f * dpi);
                const float target_cx = std::clamp(ideal_center_x, min_cx, max_cx);
                ImGui::SameLine(target_cx);
                ImGui::SetCursorPosY(bar_item_y);
                const bool meshing_now = ctx.isMeshing();
                std::string cmp_disabled_reason;
                const bool cmp_session_ok = ctx.session.isImageCompareAllowed(&cmp_disabled_reason);
                const bool cmp_allowed = !meshing_now && cmp_session_ok;
                const char* cmp_tip = meshing_now
                                          ? "正在生成 Mesh / OSGB，已临时禁用图像对比视图"
                                          : (cmp_disabled_reason.empty() ? nullptr : cmp_disabled_reason.c_str());
                if (!cmp_allowed && ctx.main_tab == 1) {
                    ctx.main_tab = 0;
                }
                const bool tab_enabled[2] = {true, cmp_allowed};
                const char* const tab_tips[2] = {nullptr, cmp_tip};
                theme::segmentedToggle("##MainTab", kMainTabs, 2, &ctx.main_tab, 0.0f, tab_enabled, tab_tips);
                recordTitlebarItem();
            }

            ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 8.0f * dpi, right_actions_start_x));
            ImGui::SetCursorPosY(bar_item_y);
            if (theme::ghostIconTextButton("Ctrl+K##TopCmd", theme::IconType::Search, ImVec2(cmd_w, 0.0f))) {
                ctx.show_command_palette = true;
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                ImGui::SetTooltip("全局命令面板 (Ctrl+K)");
            }
            recordTitlebarItem();

            if (is_ds) {
                ImGui::SameLine();
                ImGui::SetCursorPosY(bar_item_y);
                int mode_idx = ctx.lab_mode ? 1 : 0;
                if (theme::segmentedToggle("##TopModeSeg", kModeTabs, 2, &mode_idx, item_h)) {
                    ctx.lab_mode = (mode_idx == 1);
                    ctx.zen_mode = false;
                    ctx.bottom_dock_open = ctx.lab_mode;
                    if (ctx.lab_mode)
                        ctx.inspector_open = true;
                }
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                    ImGui::SetTooltip("切换 工作室 / 专家工作台 (Ctrl+E)");
                }
                recordTitlebarItem();
            }

            // Open Dropdown
            ImGui::SameLine();
            ImGui::SetCursorPosY(bar_item_y);
            const bool open_popup_active = ImGui::IsPopupOpen("##OpenPopup");
            if (theme::ghostDropdownButton("打开", theme::IconType::Folder, open_popup_active)) {
                ImGui::OpenPopup("##OpenPopup");
            }
            const ImVec2 open_btn_min = ImGui::GetItemRectMin();
            const ImVec2 open_btn_max = ImGui::GetItemRectMax();
            recordTitlebarItem();

            ImGui::SetNextWindowPos(ImVec2(open_btn_min.x, open_btn_max.y + 4.0f * dpi), ImGuiCond_Appearing);
            if (theme::PopupScope pop("##OpenPopup", dpi); pop) {
                const bool can_open = !ctx.isMeshing();
                if (ImGui::MenuItem("打开数据集", "SceneBundle / COLMAP", false, can_open)) {
                    ctx.openDataset(D3D11Host::pickFolder(ctx.host.hwnd(), L"选择 SceneBundle / COLMAP 数据集目录"));
                }
#ifdef GSPLAT_ENABLE_MESH
                if (ImGui::MenuItem("打开模型", ".ply / .sog / .rad / .osgb / .resume", false, can_open)) {
                    ctx.openFile(D3D11Host::pickOpenFile(
                        ctx.host.hwnd(), L"打开 PLY / SOG / RAD / OSGB / Checkpoint",
                        L"3DGS / Mesh / OSGB / Checkpoint", L"*.ply;*.sog;*.rad;*.osgb;*.resume"));
                }
#else
                if (ImGui::MenuItem("打开模型", ".ply / .sog / .rad / .resume", false, can_open)) {
                    ctx.openFile(D3D11Host::pickOpenFile(
                        ctx.host.hwnd(), L"打开 PLY / SOG / RAD / Checkpoint",
                        L"3DGS / PointCloud / Checkpoint", L"*.ply;*.sog;*.rad;*.resume"));
                }
#endif
                if (ImGui::MenuItem("加载训练配置", ".json", false, can_open)) {
                    ctx.openConfig(D3D11Host::pickOpenFile(
                        ctx.host.hwnd(), L"加载训练配置 JSON", L"JSON 配置文件 (*.json)", L"*.json"));
                }
#ifdef GSPLAT_ENABLE_MESH
                ImGui::Separator();
                const bool can_overlay = ctx.session.hasRenderableContent() && can_open &&
                                         !ctx.session.isLoading() && !ctx.session.isTraining() &&
                                         !ctx.session.isExporting() && !ctx.session.is_evaluating() &&
                                         !ctx.session.isStopping();
                if (ImGui::MenuItem("加载对比 Mesh / OSGB 文件...", ".ply / .osgb", false, can_overlay)) {
                    ctx.openMeshOrOsgb(D3D11Host::pickOpenFile(
                                           ctx.host.hwnd(), L"选择对比 Mesh / OSGB 文件",
                                           L"Mesh / OSGB (*.ply;*.osgb)", L"*.ply;*.osgb"),
                                       true);
                }
                if (ImGui::MenuItem("加载对比 OSGB 目录...", "OSGB", false, can_overlay)) {
                    ctx.openMeshOrOsgb(D3D11Host::pickFolder(ctx.host.hwnd(), L"选择对比 OSGB 目录"), true);
                }
#endif
                ImGui::Separator();
                if (ImGui::BeginMenu("最近打开", can_open && !ctx.ui_state.recent.empty())) {
                    for (size_t ri = 0; ri < ctx.ui_state.recent.size(); ++ri) {
                        const auto& r = ctx.ui_state.recent[ri];
                        const auto p = geosun::splat::core::utf8_to_path(r.path);
                        const std::string name = geosun::splat::core::path_to_utf8(p.filename().empty() ? p : p.filename());
                        const std::string lbl = std::format("{}##rec_{}", name, ri);
                        if (ImGui::MenuItem(lbl.c_str(), r.is_dataset ? "数据集" : "模型")) {
                            if (r.is_dataset)
                                ctx.openDataset(p);
                            else
                                ctx.openFile(p);
                        }
                        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                            ImGui::SetTooltip("%s", r.path.c_str());
                        }
                    }
                    ImGui::EndMenu();
                }
            }

            // Export Dropdown
            ImGui::SameLine();
            ImGui::SetCursorPosY(bar_item_y);
            const bool export_popup_active = ImGui::IsPopupOpen("##ExportPopup");
            if (theme::ghostDropdownButton("导出", theme::IconType::Export, export_popup_active)) {
                ImGui::OpenPopup("##ExportPopup");
            }
            const ImVec2 export_btn_min = ImGui::GetItemRectMin();
            const ImVec2 export_btn_max = ImGui::GetItemRectMax();
            recordTitlebarItem();

            ImGui::SetNextWindowPos(ImVec2(export_btn_min.x, export_btn_max.y + 4.0f * dpi), ImGuiCond_Appearing);
            if (theme::PopupScope pop("##ExportPopup", dpi); pop) {
                const bool trainer_busy = ctx.session.isTrainerBusyForModelOps();
                const bool meshing = ctx.isMeshing();
                const auto* standalone_splat = ctx.session.standaloneSplatPtr();
                const bool is_streaming_rad =
                    !ctx.session.hasTrainer() &&
                    standalone_splat != nullptr &&
                    standalone_splat->lod_tree != nullptr &&
                    standalone_splat->lod_tree->rad_source.valid();
                const bool can_splat = ctx.session.hasSplats() && !is_streaming_rad && !ctx.export_status.active &&
                                       !ctx.loading_status.active && !trainer_busy && !ctx.session.is_evaluating() && !meshing;
                const bool can_ckpt = ctx.session.hasTrainer() && !ctx.export_status.active && !ctx.loading_status.active &&
                                      !trainer_busy && !ctx.session.is_evaluating() && !meshing;
                const auto* shot_tex = (ctx.main_tab == 1 && ctx.compare_panel.primaryExportTexture())
                                           ? ctx.compare_panel.primaryExportTexture()
                                           : &ctx.viewport_tex;
#ifdef GSPLAT_ENABLE_MESH
                const bool use_mesh_shot = (ctx.main_tab == 0 && ctx.isViewingMesh());
                const bool can_shot = use_mesh_shot
                                          ? ctx.mesh_viewer.renderer().valid()
                                          : (shot_tex != nullptr && shot_tex->valid());
#else
                const bool can_shot = (shot_tex != nullptr && shot_tex->valid());
#endif

                constexpr const char* kRadExportBlockedTip =
                    "流式 .rad 模型仅常驻当前视口 LoD 切片，不支持直接导出 PLY / SOG 或生成 Mesh";
                if (ImGui::MenuItem("导出 PLY", ".ply", false, can_splat)) {
                    open_export_modal(ctx, 0);
                }
                if (is_streaming_rad && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled)) {
                    ImGui::SetTooltip("%s", kRadExportBlockedTip);
                }
                if (ImGui::MenuItem("导出 SOG", ".sog", false, can_splat)) {
                    open_export_modal(ctx, 1);
                }
                if (is_streaming_rad && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled)) {
                    ImGui::SetTooltip("%s", kRadExportBlockedTip);
                }
#ifdef GSPLAT_ENABLE_MESH
                const bool has_manifest = !ctx.session.activeTilesManifestPath().empty();
                const bool can_mesh_entry =
                    meshing || can_splat ||
                    (has_manifest && !ctx.export_status.active && !ctx.loading_status.active &&
                     !trainer_busy && !ctx.session.is_evaluating());
                if (ImGui::MenuItem(meshing ? "查看 Mesh / OSGB 进度…" : "生成 Mesh / OSGB…",
                                    ".osgb / .ply", false, can_mesh_entry)) {
                    open_mesh_modal(ctx);
                }
                if (is_streaming_rad && !has_manifest && !meshing &&
                    ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled)) {
                    ImGui::SetTooltip("%s（也可按 Ctrl+K 手动选择 tiles_manifest.json 生成网格）", kRadExportBlockedTip);
                }
#endif
                if (ImGui::MenuItem("保存 Checkpoint", ".resume", false, can_ckpt)) {
                    if (auto dst = D3D11Host::pickSaveFile(
                            ctx.host.hwnd(), L"保存训练 Checkpoint", L"LFKP Checkpoint (*.resume)", L"*.resume", L"resume", L"checkpoint.resume");
                        !dst.empty()) {
                        std::string err;
                        if (ctx.session.saveCheckpoint(dst, err)) {
                            ctx.showToast("已保存 Checkpoint: " + geosun::splat::core::path_to_utf8(dst.filename()),
                                          ImGui::GetTime(), ToastLevel::Success, dst.parent_path());
                        } else {
                            ctx.banner_error = err;
                        }
                    }
                }
                ImGui::Separator();
                if (ImGui::MenuItem("保存视口截图", ".png", false, can_shot)) {
                    if (auto dst = D3D11Host::pickSaveFile(
                            ctx.host.hwnd(), L"保存当前视口截图", L"PNG 图像 (*.png)", L"*.png", L"png", L"screenshot.png");
                        !dst.empty()) {
                        std::string err;
#ifdef GSPLAT_ENABLE_MESH
                        const bool shot_ok = use_mesh_shot
                                                 ? ctx.mesh_viewer.saveScreenshotPng(dst, err)
                                                 : ctx.viewport_bridge.saveScreenshotPng(*shot_tex, dst, err);
#else
                        const bool shot_ok = ctx.viewport_bridge.saveScreenshotPng(*shot_tex, dst, err);
#endif
                        if (shot_ok) {
                            ctx.showToast("已保存截图: " + geosun::splat::core::path_to_utf8(dst.filename()),
                                          ImGui::GetTime(), ToastLevel::Success, dst.parent_path());
                        } else {
                            ctx.banner_error = err;
                        }
                    }
                }
            }

            // UI Scale Dropdown Button
            ImGui::SameLine();
            ImGui::SetCursorPosY(bar_item_y);
            const bool scale_popup_open = ImGui::IsPopupOpen("##UiScalePopup");
            ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, scale_popup_open ? 1.0f : 0.0f);
            ImGui::PushStyleColor(ImGuiCol_Button, scale_popup_open ? theme::colors::kBgInteractive : ImVec4(0, 0, 0, 0));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, theme::colors::kBgInteractive);
            ImGui::PushStyleColor(ImGuiCol_Border, theme::colors::kBorderStrong);
            ImGui::PushStyleColor(ImGuiCol_Text, scale_popup_open ? theme::colors::kTextPrimary : theme::colors::kTextSecondary);
            const ImVec2 sb_min = ImGui::GetCursorScreenPos();
            if (ImGui::Button("##UiScaleBtn", ImVec2(scale_w, item_h))) {
                ImGui::OpenPopup("##UiScalePopup");
            }
            const ImVec2 sb_max = ImGui::GetItemRectMax();
            const bool sb_hov = ImGui::IsItemHovered();
            if (sb_hov)
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                ImGui::SetTooltip("调整界面缩放比例 (Ctrl++ / Ctrl+- / Ctrl+0)");
            }
            {
                ImDrawList* dl = ImGui::GetWindowDrawList();
                if (ctx.fonts.mono)
                    ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                else
                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                const ImVec2 tsz = ImGui::CalcTextSize(scale_lbl.c_str());
                const float tx = sb_min.x + ui_style.FramePadding.x * 0.7f;
                const float ty = std::floor((sb_min.y + sb_max.y - tsz.y) * 0.5f + 0.5f);
                dl->AddText(ImVec2(tx, ty),
                            theme::colors::u32((scale_popup_open || sb_hov) ? theme::colors::kTextPrimary : theme::colors::kTextSecondary),
                            scale_lbl.c_str());
                ImGui::PopFont();
                theme::drawIcon(
                    dl, theme::IconType::ChevronDown,
                    ImVec2(sb_max.x - 8.5f * dpi, (sb_min.y + sb_max.y) * 0.5f),
                    8.5f * dpi,
                    theme::colors::u32((scale_popup_open || sb_hov) ? theme::colors::kTextPrimary : theme::colors::kTextMuted));
            }
            ImGui::PopStyleColor(4);
            ImGui::PopStyleVar();
            recordTitlebarItem();

            ImGui::SetNextWindowPos(ImVec2(sb_max.x, sb_max.y + 4.0f * dpi), ImGuiCond_Appearing, ImVec2(1.0f, 0.0f));
            if (theme::PopupScope pop("##UiScalePopup", dpi); pop) {
                for (const float preset : kUiScalePresets) {
                    const int pct = static_cast<int>(std::lround(preset * 100.0f));
                    const bool selected = std::abs(ctx.ui_scale_multiplier - preset) < 0.01f;
                    const std::string item_lbl = (pct == 100) ? "100%  (默认)" : std::format("{}%", pct);
                    const char* shortcut = (pct == 100) ? "Ctrl+0" : nullptr;
                    if (ImGui::MenuItem(item_lbl.c_str(), shortcut, selected)) {
                        ctx.setUiScale(preset);
                    }
                }
                ImGui::Separator();
                ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                ImGui::TextColored(theme::colors::kTextMuted, "快捷键: Ctrl++ / Ctrl+- / Ctrl+0");
                ImGui::PopFont();
            }

            // Shortcuts Help
            ImGui::SameLine();
            ImGui::SetCursorPosY(bar_item_y);
            if (theme::ghostIconButton("##ShortcutsBtn", theme::IconType::Keyboard, "快捷键速查 (F1 / ?)")) {
                ctx.show_shortcuts_modal = true;
            }
            recordTitlebarItem();

            // Divider & Native Window Controls
            ImDrawList* top_dl = ImGui::GetWindowDrawList();
            const float div_x = vp->Pos.x + vp->Size.x - win_ctrl_w - 7.0f * dpi;
            top_dl->AddLine(
                ImVec2(div_x, vp->Pos.y + 10.0f * dpi),
                ImVec2(div_x, vp->Pos.y + top_bar_h - 10.0f * dpi),
                hairline_col, 1.0f);

            ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0.0f, 0.0f));
            ImGui::SetCursorPos(ImVec2(vp->Size.x - win_ctrl_w, 0.0f));
            if (theme::windowControlButton("##WinMin", theme::IconType::WinMinimize, "最小化", win_btn_w, top_bar_h)) {
                ctx.host.minimizeWindow();
            }
            recordTitlebarItem();

            ImGui::SameLine();
            const bool maximized = ctx.host.isMaximized();
            if (theme::windowControlButton(
                    "##WinMax",
                    maximized ? theme::IconType::WinRestore : theme::IconType::WinMaximize,
                    maximized ? "向下还原" : "最大化",
                    win_btn_w, top_bar_h)) {
                ctx.host.toggleMaximizeWindow();
            }
            recordTitlebarItem();

            ImGui::SameLine();
            if (theme::windowControlButton("##WinClose", theme::IconType::WinClose, "关闭", win_btn_w, top_bar_h, true)) {
                ctx.host.requestClose();
            }
            recordTitlebarItem();
            ImGui::PopStyleVar();

            top_dl->AddLine(
                ImVec2(vp->Pos.x, vp->Pos.y + top_bar_h - 1.0f),
                ImVec2(vp->Pos.x + vp->Size.x, vp->Pos.y + top_bar_h - 1.0f),
                hairline_col, 1.0f);

            const bool any_popup_open = ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup);
            ctx.host.setTitleBarHitRegion(static_cast<int>(std::round(top_bar_h)), std::move(titlebar_rects), !any_popup_open);
        }
        ImGui::End();
        ImGui::PopStyleVar(2);
        ImGui::PopStyleColor();
    }

} // namespace geosun::splat::gui
