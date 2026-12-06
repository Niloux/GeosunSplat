/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "title_bar.hpp"

#include "gui_helpers.hpp"
#include "theme.hpp"

#include "core/path_utils.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <format>
#include <vector>

namespace lfs::gui {

    void draw_title_bar(GuiAppContext& ctx, const float top_bar_h, const float cur_sidebar_w) {
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        const ImGuiStyle& ui_style = ImGui::GetStyle();
        const float dpi_scale = ctx.dpi_scale;
        const float top_bar_pad_x = 12.0f * dpi_scale;
        const float top_bar_pad_y = 6.0f * dpi_scale;
        const ImU32 hairline_col = theme::colors::u32(theme::colors::kBorderSubtle);
        const std::string src_title = ctx.session.sourceTitle();

        ImGui::SetNextWindowPos(vp->Pos);
        ImGui::SetNextWindowSize(ImVec2(vp->Size.x, top_bar_h));
        ImGui::PushStyleColor(ImGuiCol_WindowBg, theme::colors::kBgSurface);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(top_bar_pad_x, top_bar_pad_y));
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

            const float bar_item_y = (top_bar_h - ImGui::GetFrameHeight()) * 0.5f;
            const float win_btn_w = 44.0f * dpi_scale;
            const float win_ctrl_w = win_btn_w * 3.0f;

            ImGui::SetCursorPos(ImVec2(top_bar_pad_x, bar_item_y));
            if (theme::ghostIconButton("##ToggleSidebar", theme::IconType::SidebarLeft,
                                       "展开/收起侧边栏 (Ctrl+B)", ctx.sidebar_open)) {
                ctx.sidebar_open = !ctx.sidebar_open;
            }
            recordTitlebarItem();

            ImGui::SameLine(0.0f, 10.0f * dpi_scale);
            {
                const float logo_sz = 18.0f * dpi_scale;
                ImGui::SetCursorPosY(bar_item_y + (ImGui::GetFrameHeight() - logo_sz) * 0.5f);
                const ImVec2 lp = ImGui::GetCursorScreenPos();
                ImGui::Dummy(ImVec2(logo_sz, logo_sz));
                theme::drawBrandLogo(
                    ImGui::GetWindowDrawList(),
                    ImVec2(lp.x + logo_sz * 0.5f, lp.y + logo_sz * 0.5f),
                    logo_sz);
            }

            ImGui::SameLine(0.0f, 8.0f * dpi_scale);
            ImGui::SetCursorPosY(bar_item_y);
            if (ctx.fonts.ui_semibold)
                ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted("LichtFeld Slim");
            if (ctx.fonts.ui_semibold)
                ImGui::PopFont();
            ImGui::SameLine(0.0f, 0.0f);
            ImGui::SetCursorPosY(bar_item_y);
            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(theme::colors::kTextMuted, "  /  ");

            constexpr const char* kMainTabs[] = {"3D 视口", "图像对比"};
            const bool has_cams = !ctx.viewport_bridge.cameras().empty();
            const bool tab_enabled[2] = {true, has_cams};
            const char* const tab_disabled_tips[2] = {nullptr, "请先打开包含相机的 COLMAP 数据集"};
            const float toggle_w = theme::segmentedToggleWidth(kMainTabs, 2);
            const float help_w = ImGui::GetFrameHeight();
            const float right_group_w =
                theme::ghostDropdownButtonWidth("打开") +
                theme::ghostDropdownButtonWidth("导出") +
                help_w +
                ui_style.ItemSpacing.x * 2.0f;
            const float right_actions_start_x = vp->Size.x - win_ctrl_w - 14.0f * dpi_scale - right_group_w;
            const float ideal_center_x = cur_sidebar_w + std::max(0.0f, vp->Size.x - cur_sidebar_w) * 0.5f - toggle_w * 0.5f;

            ImGui::SameLine(0.0f, 0.0f);
            const float title_start_x = ImGui::GetCursorPosX();
            const float min_center_x = title_start_x + 12.0f * dpi_scale;
            const float max_center_x = std::max(min_center_x, right_actions_start_x - toggle_w - 12.0f * dpi_scale);
            const float target_center_x = std::clamp(ideal_center_x, min_center_x, max_center_x);

            const float avail_title_w = std::max(0.0f, target_center_x - title_start_x - 12.0f * dpi_scale);
            const std::string disp_title = truncateUtf8ToWidth(src_title, avail_title_w);
            if (!disp_title.empty()) {
                ImGui::SetCursorPosY(bar_item_y);
                ImGui::AlignTextToFramePadding();
                ImGui::TextColored(theme::colors::kTextSecondary, "%s", disp_title.c_str());
            } else {
                ImGui::Dummy(ImVec2(0.0f, ImGui::GetFrameHeight()));
            }

            // Center [3D 视口 | 图像对比] segmented pill aligned over the 3D stage
            ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 8.0f * dpi_scale, target_center_x));
            ImGui::SetCursorPosY(bar_item_y);
            theme::segmentedToggle("##MainTab", kMainTabs, 2, &ctx.main_tab, 0.0f, tab_enabled, tab_disabled_tips);
            recordTitlebarItem();

            // Right unified actions: [打开] [导出] [?]
            ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 8.0f * dpi_scale, right_actions_start_x));
            ImGui::SetCursorPosY(bar_item_y);
            const bool open_popup_active = ImGui::IsPopupOpen("##OpenPopup");
            if (theme::ghostDropdownButton("打开", theme::IconType::Folder, open_popup_active)) {
                ImGui::OpenPopup("##OpenPopup");
            }
            const ImVec2 open_btn_min = ImGui::GetItemRectMin();
            const ImVec2 open_btn_max = ImGui::GetItemRectMax();
            recordTitlebarItem();

            ImGui::SetNextWindowPos(ImVec2(open_btn_min.x, open_btn_max.y + 4.0f * dpi_scale), ImGuiCond_Appearing);
            if (ImGui::BeginPopup("##OpenPopup")) {
                if (ImGui::MenuItem("打开 COLMAP 数据集目录…")) {
                    ctx.openDataset(D3D11Host::pickFolder(ctx.host.hwnd(), L"选择 COLMAP 数据集目录"));
                }
                if (ImGui::MenuItem("打开 3D 模型 (.ply / .sog / .resume)…")) {
                    ctx.openFile(D3D11Host::pickOpenFile(
                        ctx.host.hwnd(), L"打开 PLY / SOG / Checkpoint",
                        L"3DGS / PointCloud / Checkpoint", L"*.ply;*.sog;*.resume"));
                }
                if (ImGui::MenuItem("加载配置文件 (.json)…")) {
                    ctx.openConfig(D3D11Host::pickOpenFile(
                        ctx.host.hwnd(), L"加载 trainer.json", L"JSON 配置文件 (*.json)", L"*.json"));
                }
                ImGui::Separator();
                if (ImGui::BeginMenu("最近打开", !ctx.ui_state.recent.empty())) {
                    for (size_t ri = 0; ri < ctx.ui_state.recent.size(); ++ri) {
                        const auto& r = ctx.ui_state.recent[ri];
                        const auto p = lfs::core::utf8_to_path(r.path);
                        const std::string name = lfs::core::path_to_utf8(p.filename().empty() ? p : p.filename());
                        const std::string lbl = std::format("{}  {}##rec_{}",
                                                            r.is_dataset ? "[数据集]" : "[模型]", name, ri);
                        if (ImGui::MenuItem(lbl.c_str())) {
                            if (r.is_dataset)
                                ctx.openDataset(p);
                            else
                                ctx.openFile(p);
                        }
                        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
                            ImGui::SetTooltip("%s", r.path.c_str());
                    }
                    ImGui::EndMenu();
                }
                ImGui::EndPopup();
            }

            ImGui::SameLine();
            ImGui::SetCursorPosY(bar_item_y);
            const bool export_popup_active = ImGui::IsPopupOpen("##ExportPopup");
            if (theme::ghostDropdownButton("导出", theme::IconType::Export, export_popup_active)) {
                ImGui::OpenPopup("##ExportPopup");
            }
            const ImVec2 export_btn_min = ImGui::GetItemRectMin();
            const ImVec2 export_btn_max = ImGui::GetItemRectMax();
            recordTitlebarItem();

            ImGui::SetNextWindowPos(ImVec2(export_btn_min.x, export_btn_max.y + 4.0f * dpi_scale), ImGuiCond_Appearing);
            if (ImGui::BeginPopup("##ExportPopup")) {
                const bool can_splat = ctx.session.hasSplats() && !ctx.export_status.active && !ctx.loading_status.active;
                const bool can_ckpt = ctx.session.hasTrainer() && !ctx.export_status.active && !ctx.loading_status.active;
                const auto* shot_tex = (ctx.main_tab == 1 && ctx.compare_panel.primaryExportTexture())
                                           ? ctx.compare_panel.primaryExportTexture()
                                           : &ctx.viewport_tex;
                const bool can_shot = (shot_tex != nullptr && shot_tex->valid());

                if (ImGui::MenuItem("导出 PLY (.ply)", nullptr, false, can_splat)) {
                    if (auto dst = D3D11Host::pickSaveFile(
                            ctx.host.hwnd(), L"导出 3DGS PLY", L"PLY 点云/高斯 (*.ply)", L"*.ply", L"ply", L"splat.ply");
                        !dst.empty()) {
                        std::string err;
                        if (!ctx.session.startExportPly(dst, err))
                            ctx.banner_error = err;
                    }
                }
                if (ImGui::MenuItem("导出 SOG (.sog)", nullptr, false, can_splat)) {
                    if (auto dst = D3D11Host::pickSaveFile(
                            ctx.host.hwnd(), L"导出压缩 SOG", L"SOG 档案 (*.sog)", L"*.sog", L"sog", L"splat.sog");
                        !dst.empty()) {
                        std::string err;
                        if (!ctx.session.startExportSog(dst, err))
                            ctx.banner_error = err;
                    }
                }
                if (ImGui::MenuItem("保存训练 Checkpoint (.resume)", nullptr, false, can_ckpt)) {
                    if (auto dst = D3D11Host::pickSaveFile(
                            ctx.host.hwnd(), L"保存训练 Checkpoint", L"Checkpoint (*.resume)", L"*.resume", L"resume", L"checkpoint.resume");
                        !dst.empty()) {
                        std::string err;
                        if (ctx.session.saveCheckpoint(dst, err)) {
                            ctx.showToast("已保存 Checkpoint: " + lfs::core::path_to_utf8(dst), ImGui::GetTime());
                        } else {
                            ctx.banner_error = err;
                        }
                    }
                }
                ImGui::Separator();
                if (ImGui::MenuItem("保存当前截图 (.png)", nullptr, false, can_shot)) {
                    if (auto dst = D3D11Host::pickSaveFile(
                            ctx.host.hwnd(), L"保存当前视口截图", L"PNG 图像 (*.png)", L"*.png", L"png", L"screenshot.png");
                        !dst.empty()) {
                        std::string err;
                        if (ctx.viewport_bridge.saveScreenshotPng(*shot_tex, dst, err)) {
                            ctx.showToast("已保存截图: " + lfs::core::path_to_utf8(dst), ImGui::GetTime());
                        } else {
                            ctx.banner_error = err;
                        }
                    }
                }
                ImGui::EndPopup();
            }

            ImGui::SameLine();
            ImGui::SetCursorPosY(bar_item_y);
            if (theme::ghostIconButton("##ShortcutsBtn", theme::IconType::Keyboard,
                                       "快捷键速查 (F1 / ?)")) {
                ctx.show_shortcuts_modal = true;
            }
            recordTitlebarItem();

            // Subtle vertical divider before native window controls
            ImDrawList* top_dl = ImGui::GetWindowDrawList();
            const float div_x = vp->Pos.x + vp->Size.x - win_ctrl_w - 7.0f * dpi_scale;
            top_dl->AddLine(
                ImVec2(div_x, vp->Pos.y + 10.0f * dpi_scale),
                ImVec2(div_x, vp->Pos.y + top_bar_h - 10.0f * dpi_scale),
                hairline_col, 1.0f);

            // Flush-right window caption buttons (Minimize / Maximize-Restore / Close)
            ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0.0f, 0.0f));
            ImGui::SetCursorPos(ImVec2(vp->Size.x - win_ctrl_w, 0.0f));
            if (theme::windowControlButton(
                    "##WinMin", theme::IconType::WinMinimize, "最小化", win_btn_w, top_bar_h)) {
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
            if (theme::windowControlButton(
                    "##WinClose", theme::IconType::WinClose, "关闭", win_btn_w, top_bar_h, true)) {
                ctx.host.requestClose();
            }
            recordTitlebarItem();
            ImGui::PopStyleVar();

            // Single-pixel bottom hairline across full width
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

} // namespace lfs::gui
