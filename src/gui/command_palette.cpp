/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/command_palette.hpp"

#include "core/path_utils.hpp"
#include "gui/app_context.hpp"
#include "gui/export_modal.hpp"
#include "gui/gui_helpers.hpp"
#ifdef GSPLAT_ENABLE_MESH
#include "gui/mesh_modal.hpp"
#endif
#include "gui/start_train_modal.hpp"
#include "gui/theme.hpp"

#include <imgui.h>

#include <algorithm>
#include <format>
#include <functional>
#include <string>
#include <vector>

namespace geosun::splat::gui {

    namespace {
        struct PaletteEntry {
            std::string label;
            std::string category;
            std::string shortcut;
            std::function<void()> action;
        };
    } // namespace

    void draw_command_palette(GuiAppContext& ctx) {
        static char query_buf[128]{};
        static int selected_idx = 0;

        if (ctx.show_command_palette) {
            if (ImGui::IsPopupOpen("##CommandPalette")) {
                ImGui::OpenPopup("##CommandPalette");
            } else {
                query_buf[0] = '\0';
                selected_idx = 0;
                ImGui::OpenPopup("##CommandPalette");
            }
            ctx.show_command_palette = false;
        }

        const ImGuiViewport* vp = ImGui::GetMainViewport();
        const float dpi = ctx.dpi_scale;
        const float modal_w = std::min(580.0f * dpi, vp->Size.x - 32.0f * dpi);

        ImGui::SetNextWindowPos(
            ImVec2(vp->Pos.x + (vp->Size.x - modal_w) * 0.5f, vp->Pos.y + 72.0f * dpi),
            ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(modal_w, 0.0f), ImGuiCond_Always);

        ImGui::PushStyleColor(ImGuiCol_PopupBg, theme::colors::kBgSurface);
        ImGui::PushStyleColor(ImGuiCol_Border, theme::colors::kBorderStrong);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12.0f * dpi, 10.0f * dpi));
        ImGui::PushStyleVar(ImGuiStyleVar_PopupRounding, 8.0f * dpi);

        if (!ImGui::BeginPopup("##CommandPalette",
                               ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                                   ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::PopStyleVar(2);
            ImGui::PopStyleColor(2);
            return;
        }

        const ImVec2 wmin = ImGui::GetWindowPos();
        const ImVec2 wmax(wmin.x + ImGui::GetWindowWidth(), wmin.y + ImGui::GetWindowHeight());
        const float r = 8.0f * dpi;
        if (wmax.x - wmin.x > r * 2.0f + 4.0f) {
            ImGui::GetWindowDrawList()->AddLine(
                ImVec2(wmin.x + r, wmin.y + 1.0f),
                ImVec2(wmax.x - r, wmin.y + 1.0f),
                theme::colors::u32(theme::colors::kHighlightTop), 1.0f);
        }

        const float inner_w = ImGui::GetContentRegionAvail().x;
        const bool appearing = ImGui::IsWindowAppearing();
        if (theme::searchInput("##CmdPalInput", "输入命令、参数页、渲染模式或相机名...",
                               query_buf, sizeof(query_buf), inner_w, dpi, appearing)) {
            selected_idx = 0;
        }

        if (ImGui::IsKeyPressed(ImGuiKey_Escape)) {
            ImGui::CloseCurrentPopup();
            ImGui::EndPopup();
            ImGui::PopStyleVar(2);
            ImGui::PopStyleColor(2);
            return;
        }

        std::vector<PaletteEntry> all;
        all.reserve(64);
        const bool loaded = ctx.hasLoadedScene();
        const bool has_cams = !ctx.viewport_bridge.cameras().empty();
        const bool is_ds = ctx.isDatasetScene();
        const bool meshing = ctx.isMeshing();

        if (is_ds) {
            all.push_back({
                ctx.lab_mode ? "切换到工作室模式" : "展开专家工作台",
                "模式", "Ctrl+E",
                [&ctx]() {
                    ctx.lab_mode = !ctx.lab_mode;
                    ctx.zen_mode = false;
                    ctx.bottom_dock_open = ctx.lab_mode;
                    if (ctx.lab_mode)
                        ctx.inspector_open = true;
                }});
        }
        if (loaded && ctx.hasAnyRenderableContent() && !ctx.loading_status.active) {
            all.push_back({
                ctx.zen_mode ? "退出纯净审片模式" : "进入纯净审片模式 (隐藏全部 UI)",
                "模式", "Z",
                [&ctx]() {
                    ctx.zen_mode = !ctx.zen_mode;
                    if (ctx.zen_mode)
                        ctx.main_tab = 0;
                }});
        }

        if (has_cams) {
            all.push_back({"切换到 3D 视口", "视图", "Tab", [&]() { ctx.main_tab = 0; ctx.zen_mode = false; }});
            if (!meshing) {
                all.push_back({"切换到 GT 图像对比视图", "视图", "Tab", [&]() { ctx.main_tab = 1; ctx.zen_mode = false; }});
            }
        }

#ifdef GSPLAT_ENABLE_MESH
        if (ctx.session.hasRenderableContent() && ctx.mesh_viewer.hasContent()) {
            all.push_back({
                "切换 高斯 / 网格视图 (M)",
                "视图", "M",
                [&ctx]() {
                    ctx.main_tab = 0;
                    ctx.viewport_source = (ctx.viewport_source == GuiAppContext::ViewportSource::Mesh)
                                              ? GuiAppContext::ViewportSource::Splat
                                              : GuiAppContext::ViewportSource::Mesh;
                    ctx.nav_render_pending = true;
                    ctx.nav.markDirty();
                }});
        }
#endif

        if (ctx.session.hasRenderableContent()) {
            auto switch_splat_mode = [&](DisplayMode mode) {
                ctx.main_tab = 0;
#ifdef GSPLAT_ENABLE_MESH
                ctx.viewport_source = GuiAppContext::ViewportSource::Splat;
#endif
                ctx.render_settings.display_mode = mode;
                ctx.nav_render_pending = true;
                ctx.nav.markDirty();
            };
            all.push_back({"渲染模式：RGB 真实着色", "视口", "1", [switch_splat_mode]() { switch_splat_mode(DisplayMode::RGB); }});
            all.push_back({"渲染模式：度量深度伪彩", "视口", "2", [switch_splat_mode]() { switch_splat_mode(DisplayMode::Depth); }});
            all.push_back({"渲染模式：表面法线", "视口", "3", [switch_splat_mode]() { switch_splat_mode(DisplayMode::Normal); }});
            all.push_back({"渲染模式：Alpha 透明度", "视口", "4", [switch_splat_mode]() { switch_splat_mode(DisplayMode::Alpha); }});
            all.push_back({"渲染模式：3D 点云", "视口", "5", [switch_splat_mode]() { switch_splat_mode(DisplayMode::PointCloud); }});
            all.push_back({"渲染模式：椭圆环 (Rings)", "视口", "6", [switch_splat_mode]() { switch_splat_mode(DisplayMode::Rings); }});
            all.push_back({"回到全景视角 (Home)", "视口", "H", [&]() { ctx.nav.resetHome(ctx.render_settings.vfov_deg); ctx.nav.markDirty(); }});
            all.push_back({"重新按场景框选视角", "视口", "", [&]() { ctx.viewport_bridge.reframeContent(ctx.session, ctx.nav); ctx.nav.markDirty(); }});
        }
#ifdef GSPLAT_ENABLE_MESH
        else if (ctx.mesh_viewer.hasContent()) {
            all.push_back({"回到全景视角 (Home)", "视口", "H", [&]() { ctx.nav.resetHome(ctx.render_settings.vfov_deg); ctx.nav.markDirty(); }});
        }
#endif

        if (is_ds) {
            const bool running = (ctx.stats.state == app::SessionState::Training);
            const bool paused = (ctx.stats.state == app::SessionState::Paused);
            if (!meshing) {
                all.push_back({
                    running ? "暂停训练" : (paused ? "继续训练" : "开始训练"),
                    "训练", "Space",
                    [&ctx]() {
                        if (ctx.loading_status.active || ctx.isMeshing())
                            return;
                        const auto cur = ctx.stats.state;
                        if (cur == app::SessionState::Training) {
                            ctx.session.pauseTraining();
                        } else if (cur == app::SessionState::Paused) {
                            if (!ctx.export_status.active && !ctx.session.is_evaluating())
                                ctx.session.pauseTraining();
                        } else if (!ctx.export_status.active && !ctx.session.is_evaluating()) {
                            ctx.startTraining();
                        }
                    }});
            }
            if ((running || paused) && !meshing) {
                all.push_back({"停止训练 (保留当前模型)", "训练", "", [&ctx]() {
                    if (ctx.isMeshing())
                        return;
                    ctx.session.requestStopTraining();
                }});
            }
            all.push_back({
                ctx.pause_viewport_during_training
                    ? "切换：训练期间暂停视口自动预览 (已开启)"
                    : "切换：训练期间暂停视口自动预览 (已关闭)",
                "训练", "",
                [&ctx]() {
                    ctx.pause_viewport_during_training = !ctx.pause_viewport_during_training;
                    ctx.showToast(ctx.pause_viewport_during_training
                                      ? "已开启：训练期间暂停视口自动预览"
                                      : "已恢复：训练期间自动刷新视口预览",
                                  ImGui::GetTime(), ToastLevel::Info);
                }});
            all.push_back({"配置训练输出路径、自动留存与断点续训...", "训练", "", [&ctx]() {
                open_start_train_modal(ctx, true);
            }});

            constexpr const char* kPageNames[] = {
                "参数页：运行与数据",
                "参数页：几何监督与掩码",
                "参数页：外观、天空盒与 SB 高光",
                "参数页：密度生长与 ROI 裁切",
                "参数页：光度损失与核心学习率",
                "参数页：视口与镜头设置",
            };
            for (int pi = 0; pi < 6; ++pi) {
                all.push_back({kPageNames[pi], "参数", "", [&ctx, pi]() {
                    ctx.lab_mode = true;
                    ctx.zen_mode = false;
                    ctx.inspector_open = true;
                    ctx.lab_param_page = pi;
                    ctx.params_panel.clearSearchAndDiff();
                }});
            }
            all.push_back({"搜索全部训练参数", "参数", "Ctrl+F", [&ctx]() {
                ctx.lab_mode = true;
                ctx.zen_mode = false;
                ctx.inspector_open = true;
                ctx.params_panel.requestSearchFocus();
            }});
        }

        if (is_ds) {
            all.push_back({"底部遥测：多维训练曲线", "诊断", "", [&]() { ctx.bottom_dock_open = true; ctx.zen_mode = false; ctx.bottom_dock_tab = 0; }});
        }
        if (loaded) {
            all.push_back({"底部遥测：硬件与渲染性能", "诊断", "", [&]() { ctx.bottom_dock_open = true; ctx.zen_mode = false; ctx.bottom_dock_tab = 1; }});
        }
        all.push_back({"底部遥测：实时日志终端", "诊断", "`", [&]() { ctx.bottom_dock_open = true; ctx.zen_mode = false; ctx.bottom_dock_tab = 2; }});

        if (!meshing) {
            all.push_back({"打开场景数据集 (SceneBundle / COLMAP)...", "文件", "", [&]() {
                ctx.openDataset(D3D11Host::pickFolder(ctx.host.hwnd(), L"选择 SceneBundle / COLMAP 数据集目录"));
            }});
#ifdef GSPLAT_ENABLE_MESH
            all.push_back({"打开独立模型 (.ply / .sog / .rad / .osgb / .resume)...", "文件", "", [&]() {
                ctx.openFile(D3D11Host::pickOpenFile(
                    ctx.host.hwnd(), L"打开 PLY / SOG / RAD / OSGB / Checkpoint",
                    L"3DGS / Mesh / OSGB / Checkpoint", L"*.ply;*.sog;*.rad;*.osgb;*.resume"));
            }});
            if (ctx.session.hasRenderableContent() && !ctx.session.isLoading() &&
                !ctx.session.isTraining() && !ctx.session.isExporting() &&
                !ctx.session.is_evaluating() && !ctx.session.isStopping()) {
                all.push_back({"加载对比 Mesh / OSGB 文件...", "文件", "", [&]() {
                    ctx.openMeshOrOsgb(D3D11Host::pickOpenFile(
                                           ctx.host.hwnd(), L"选择对比 Mesh / OSGB 文件",
                                           L"Mesh / OSGB (*.ply;*.osgb)", L"*.ply;*.osgb"),
                                       true);
                }});
                all.push_back({"加载对比 OSGB 目录...", "文件", "", [&]() {
                    ctx.openMeshOrOsgb(D3D11Host::pickFolder(ctx.host.hwnd(), L"选择对比 OSGB 目录"), true);
                }});
            }
            if (ctx.mesh_viewer.hasContent()) {
                all.push_back({"卸载对比网格", "视图", "", [&]() {
                    ctx.unloadMeshViewer();
                }});
            }
#else
            all.push_back({"打开独立模型 (.ply / .sog / .rad / .resume)...", "文件", "", [&]() {
                ctx.openFile(D3D11Host::pickOpenFile(
                    ctx.host.hwnd(), L"打开 PLY / SOG / RAD / Checkpoint",
                    L"3DGS / PointCloud / Checkpoint", L"*.ply;*.sog;*.rad;*.resume"));
            }});
#endif
            all.push_back({"加载训练配置 JSON...", "文件", "", [&]() {
                ctx.openConfig(D3D11Host::pickOpenFile(
                    ctx.host.hwnd(), L"加载训练配置 JSON", L"JSON 配置文件 (*.json)", L"*.json"));
            }});
        }

        const auto* standalone_splat = ctx.session.standaloneSplatPtr();
        const bool is_streaming_rad =
            !ctx.session.hasTrainer() &&
            standalone_splat != nullptr &&
            standalone_splat->lod_tree != nullptr &&
            standalone_splat->lod_tree->rad_source.valid();
        if (ctx.session.hasSplats() && !is_streaming_rad && !ctx.export_status.active &&
            !ctx.loading_status.active && !ctx.session.is_evaluating() && !meshing) {
            all.push_back({"导出 3DGS PLY 模型 (.ply)...", "导出", "", [&]() { open_export_modal(ctx, 0); }});
            all.push_back({"导出压缩 SOG 模型 (.sog)...", "导出", "", [&]() { open_export_modal(ctx, 1); }});
        }
#ifdef GSPLAT_ENABLE_MESH
        if (meshing || (!ctx.export_status.active && !ctx.loading_status.active && !ctx.session.is_evaluating() &&
                        !ctx.session.isTrainerBusyForModelOps())) {
            all.push_back({
                meshing ? "查看 Mesh / OSGB 进度…" : "生成 Mesh / OSGB (支持 tiles_manifest.json)…",
                "导出", "",
                [&ctx]() { open_mesh_modal(ctx); }});
        }
#endif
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
        if (can_shot) {
#ifdef GSPLAT_ENABLE_MESH
            all.push_back({"保存当前视口截图 (.png)...", "导出", "", [&, shot_tex, use_mesh_shot]() {
#else
            all.push_back({"保存当前视口截图 (.png)...", "导出", "", [&, shot_tex]() {
#endif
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
            }});
        }

        all.push_back({"放大界面缩放", "界面", "Ctrl++", [&]() { ctx.stepUiScale(1); }});
        all.push_back({"缩小界面缩放", "界面", "Ctrl+-", [&]() { ctx.stepUiScale(-1); }});
        all.push_back({"重置界面缩放 (100%)", "界面", "Ctrl+0", [&]() { ctx.resetUiScale(); }});
        all.push_back({"打开快捷键速查表", "帮助", "F1", [&]() { ctx.show_shortcuts_modal = true; }});

        if (!meshing) {
            for (const auto& rec : ctx.ui_state.recent) {
                const auto p = geosun::splat::core::utf8_to_path(rec.path);
                const std::string name = geosun::splat::core::path_to_utf8(p.filename().empty() ? p : p.filename());
                all.push_back({
                    std::format("打开最近: {}", name),
                    rec.is_dataset ? "最近数据集" : "最近模型",
                    "",
                    [&, p, is_d = rec.is_dataset]() {
                        if (is_d)
                            ctx.openDataset(p);
                        else
                            ctx.openFile(p);
                    }});
            }
        }

        const std::string_view q(query_buf);
        if (!q.empty() && has_cams) {
            const auto& cams = ctx.viewport_bridge.cameras();
            const bool match_fov = (ctx.render_settings.lens_mode == ViewportLensMode::MatchCamera);
            int added = 0;
            for (int i = 0; i < static_cast<int>(cams.size()) && added < 16; ++i) {
                const auto& c = cams[i];
                const std::string id_s = std::format("#{}", i);
                if (containsCaseInsensitive(c.name, q) || containsCaseInsensitive(id_s, q)) {
                    const auto fname = theme::cameraBasename(c.name);
                    all.push_back({
                        std::format("跳转相机 #{} {}{}", i, c.is_val ? "[Val] " : "", fname),
                        "相机", "",
                        [&, i, match_fov]() {
                            const auto& cv = ctx.viewport_bridge.cameras();
                            if (i >= 0 && i < static_cast<int>(cv.size())) {
                                ctx.nav.jumpToCamera(cv[i], i, match_fov);
                                ctx.nav.markDirty();
                                if (ctx.main_tab == 1 && !ctx.isMeshing())
                                    ctx.compare_panel.syncCameraIndex(i);
                            }
                        }});
                    ++added;
                }
            }
        }

        std::vector<size_t> hits;
        hits.reserve(all.size());
        for (size_t i = 0; i < all.size(); ++i) {
            if (q.empty() ||
                containsCaseInsensitive(all[i].label, q) ||
                containsCaseInsensitive(all[i].category, q) ||
                containsCaseInsensitive(all[i].shortcut, q)) {
                hits.push_back(i);
            }
        }

        bool kb_navigated = false;
        if (!hits.empty()) {
            if (ImGui::IsKeyPressed(ImGuiKey_DownArrow, true)) {
                selected_idx = (selected_idx + 1) % static_cast<int>(hits.size());
                kb_navigated = true;
            }
            if (ImGui::IsKeyPressed(ImGuiKey_UpArrow, true)) {
                selected_idx = (selected_idx - 1 + static_cast<int>(hits.size())) % static_cast<int>(hits.size());
                kb_navigated = true;
            }
            selected_idx = std::clamp(selected_idx, 0, static_cast<int>(hits.size()) - 1);
        } else {
            selected_idx = 0;
        }

        std::function<void()> pending_exec;
        if ((ImGui::IsKeyPressed(ImGuiKey_Enter) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter)) && !hits.empty()) {
            pending_exec = all[hits[static_cast<size_t>(selected_idx)]].action;
            ImGui::CloseCurrentPopup();
        }

        ImGui::Spacing();
        const float row_h = std::max(32.0f * dpi, ImGui::GetTextLineHeight() + 12.0f * dpi);
        const float list_h = std::min(340.0f * dpi, std::max(64.0f * dpi, static_cast<float>(hits.size()) * (row_h + 2.0f * dpi) + 8.0f * dpi));
        ImGui::BeginChild("##CmdPalList", ImVec2(inner_w, list_h), ImGuiChildFlags_None);
        {
            if (hits.empty()) {
                ImGui::SetCursorPosY(20.0f * dpi);
                const char* msg = "没有匹配的命令或相机";
                ImGui::SetCursorPosX(std::max(0.0f, (inner_w - ImGui::CalcTextSize(msg).x) * 0.5f));
                ImGui::TextColored(theme::colors::kTextMuted, "%s", msg);
            } else {
                const float rounding = 5.0f * dpi;
                const ImVec2 mouse_delta = ImGui::GetIO().MouseDelta;
                const bool mouse_moved = (mouse_delta.x != 0.0f || mouse_delta.y != 0.0f);
                ImDrawList* dl = ImGui::GetWindowDrawList();
                for (int row = 0; row < static_cast<int>(hits.size()); ++row) {
                    const auto& item = all[hits[static_cast<size_t>(row)]];
                    ImGui::PushID(row);
                    const ImVec2 rmin = ImGui::GetCursorScreenPos();
                    const ImVec2 rmax(rmin.x + ImGui::GetContentRegionAvail().x, rmin.y + row_h);
                    const bool clicked = ImGui::InvisibleButton("##CmdRow", ImVec2(rmax.x - rmin.x, row_h));
                    const bool hovered = ImGui::IsItemHovered();
                    if (hovered) {
                        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                        if (mouse_moved) {
                            selected_idx = row;
                        }
                    }
                    const bool sel = (row == selected_idx);
                    if (sel && kb_navigated) {
                        ImGui::SetScrollHereY();
                    }
                    if (sel) {
                        dl->AddRectFilled(rmin, rmax, theme::colors::u32(theme::colors::kAccentMuted), rounding);
                        dl->AddRect(rmin, rmax, theme::colors::u32(theme::colors::kAccentBorder), rounding, 0, 1.0f);
                    }
                    const float cy = (rmin.y + rmax.y) * 0.5f;
                    float right_cursor = rmax.x - 10.0f * dpi;
                    if (!item.shortcut.empty()) {
                        if (ctx.fonts.mono)
                            ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                        else
                            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                        const ImVec2 ssz = ImGui::CalcTextSize(item.shortcut.c_str());
                        right_cursor -= ssz.x;
                        dl->AddText(ImVec2(right_cursor, std::floor(cy - ssz.y * 0.5f + 0.5f)),
                                    theme::colors::u32(sel ? theme::colors::kAccentHover : theme::colors::kTextMuted),
                                    item.shortcut.c_str());
                        right_cursor -= 10.0f * dpi;
                        ImGui::PopFont();
                    }
                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                    const ImVec2 csz = ImGui::CalcTextSize(item.category.c_str());
                    right_cursor -= csz.x;
                    dl->AddText(ImVec2(right_cursor, std::floor(cy - csz.y * 0.5f + 0.5f)),
                                theme::colors::u32(theme::colors::kTextMuted), item.category.c_str());
                    ImGui::PopFont();

                    const float max_lbl_w = std::max(60.0f * dpi, right_cursor - rmin.x - 20.0f * dpi);
                    const std::string disp = truncateUtf8ToWidth(item.label, max_lbl_w);
                    const ImVec2 lsz = ImGui::CalcTextSize(disp.c_str());
                    dl->AddText(ImVec2(rmin.x + 10.0f * dpi, std::floor(cy - lsz.y * 0.5f + 0.5f)),
                                theme::colors::u32(sel ? theme::colors::kTextPrimary : theme::colors::kTextSecondary),
                                disp.c_str());
                    if (clicked) {
                        pending_exec = item.action;
                        ImGui::CloseCurrentPopup();
                    }
                    ImGui::PopID();
                }
            }
        }
        ImGui::EndChild();

        ImGui::EndPopup();
        ImGui::PopStyleVar(2);
        ImGui::PopStyleColor(2);

        if (pending_exec) {
            pending_exec();
        }
    }

} // namespace geosun::splat::gui
