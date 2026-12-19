/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "status_bar.hpp"

#include "gui_helpers.hpp"
#include "theme.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <format>
#include <string>

namespace geosun::splat::gui {

    void draw_status_bar(GuiAppContext& ctx, const float status_bar_y, const float status_bar_h) {
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        const float dpi_scale = ctx.dpi_scale;
        const float status_bar_pad_x = 12.0f * dpi_scale;
        const float status_bar_pad_y = 4.0f * dpi_scale;
        const float log_btn_h = ImGui::GetTextLineHeight() + 6.0f * dpi_scale;
        const ImU32 hairline_col = theme::colors::u32(theme::colors::kBorderSubtle);

        ImGui::SetNextWindowPos(ImVec2(vp->Pos.x, status_bar_y));
        ImGui::SetNextWindowSize(ImVec2(vp->Size.x, status_bar_h));
        ImGui::PushStyleColor(ImGuiCol_WindowBg, theme::colors::kBgElevated);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(status_bar_pad_x, status_bar_pad_y));
        ImGui::Begin("##StatusBar", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                         ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoScrollbar |
                         ImGuiWindowFlags_NoSavedSettings);
        {
            const char* log_lbl = ctx.log_drawer_open ? "隐藏日志" : "显示日志";
            const float btn_w = theme::iconTextButtonWidth(log_lbl, log_btn_h);
            const float log_btn_x = std::max(status_bar_pad_x, vp->Size.x - btn_w - status_bar_pad_x);
            const float info_clip_right_x = vp->Pos.x + std::max(status_bar_pad_x, log_btn_x - 14.0f * dpi_scale);
            const float btn_y = std::floor((status_bar_h - log_btn_h) * 0.5f + 0.5f);
            const float text_y = std::floor((status_bar_h - ImGui::GetTextLineHeight()) * 0.5f + 0.5f);
            const float mono_delta = ctx.fonts.mono ? theme::fontBaselineDelta(ctx.fonts.mono, theme::kFontSizeMono) : 0.0f;
            const float mono_y = std::floor(text_y + mono_delta + 0.5f);

            ImDrawList* dl = ImGui::GetWindowDrawList();
            dl->PushClipRect(ImVec2(vp->Pos.x, status_bar_y), ImVec2(info_clip_right_x, status_bar_y + status_bar_h), true);

            ImGui::SetCursorPosY(text_y);
            ImGui::TextColored(theme::colors::kTextSecondary, "%s  ·  UI ", ctx.gpu_label.c_str());
            ImGui::SameLine(0.0f, 0.0f);
            ImGui::SetCursorPosY(mono_y);
            if (ctx.fonts.mono)
                ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeMono);
            ImGui::TextColored(theme::colors::kTextSecondary, "%.0f FPS", ImGui::GetIO().Framerate);
            if (ctx.fonts.mono)
                ImGui::PopFont();
            ImGui::SameLine(0.0f, 0.0f);
            ImGui::SetCursorPosY(text_y);
            ImGui::TextColored(theme::colors::kTextSecondary, "  ·  高斯点数: ");
            ImGui::SameLine(0.0f, 0.0f);
            ImGui::SetCursorPosY(mono_y);
            if (ctx.fonts.mono)
                ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeMono);
            const std::string splat_fmt = theme::formatCount(ctx.stats.splat_count);
            ImGui::TextColored(theme::colors::kTextPrimary, "%s", splat_fmt.c_str());
            if (ctx.fonts.mono)
                ImGui::PopFont();

            if (ctx.export_status.active) {
                ImGui::SameLine(0.0f, 18.0f * dpi_scale);
                ImGui::SetCursorPosY(text_y);
                const float avail_toast_w = std::max(0.0f, log_btn_x - ImGui::GetCursorPosX() - 14.0f * dpi_scale);
                const std::string msg = std::format("{} ({:.0f}%)", ctx.export_status.label, ctx.export_status.progress * 100.0f);
                const std::string clipped = truncateUtf8ToWidth(msg, avail_toast_w);
                if (!clipped.empty()) {
                    ImGui::TextColored(theme::colors::kAccent, "%s", clipped.c_str());
                }
            } else if (!ctx.export_toast.empty()) {
                ImGui::SameLine(0.0f, 18.0f * dpi_scale);
                ImGui::SetCursorPosY(text_y);
                const float avail_toast_w = std::max(0.0f, log_btn_x - ImGui::GetCursorPosX() - 14.0f * dpi_scale);
                const std::string clipped = truncateUtf8ToWidth(ctx.export_toast, avail_toast_w);
                if (!clipped.empty()) {
                    ImVec4 tcol = theme::colors::kSuccess;
                    if (ctx.toast_level == ToastLevel::Error)
                        tcol = theme::colors::kDanger;
                    else if (ctx.toast_level == ToastLevel::Warning)
                        tcol = theme::colors::kWarning;
                    else if (ctx.toast_level == ToastLevel::Info)
                        tcol = theme::colors::kInfo;
                    ImGui::TextColored(tcol, "%s", clipped.c_str());
                    if (clipped != ctx.export_toast && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) {
                        ImGui::SetTooltip("%s", ctx.export_toast.c_str());
                    }
                }
            }

            dl->PopClipRect();

            ImGui::SetCursorPos(ImVec2(log_btn_x, btn_y));
            if (theme::iconTextButton(log_lbl, theme::IconType::Terminal, ImVec2(btn_w, log_btn_h))) {
                ctx.log_drawer_open = !ctx.log_drawer_open;
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) {
                ImGui::SetTooltip("展开/隐藏实时日志 (`)");
            }
            if (!ctx.log_drawer_open && (ctx.has_unread_err || ctx.has_unread_warn)) {
                const ImVec2 bmax = ImGui::GetItemRectMax();
                const ImVec2 bmin = ImGui::GetItemRectMin();
                const ImVec4 dot_col = ctx.has_unread_err ? theme::colors::kDanger
                                                          : theme::colors::kWarning;
                ImGui::GetWindowDrawList()->AddCircleFilled(
                    ImVec2(bmax.x - 4.0f * dpi_scale, bmin.y + 4.0f * dpi_scale),
                    3.5f * dpi_scale,
                    theme::colors::u32(dot_col), 10);
            }
        }
        ImGui::GetWindowDrawList()->AddLine(
            ImVec2(vp->Pos.x, status_bar_y),
            ImVec2(vp->Pos.x + vp->Size.x, status_bar_y),
            hairline_col, 1.0f);
        ImGui::End();
        ImGui::PopStyleVar(2);
        ImGui::PopStyleColor();
    }

    void draw_shortcuts_modal(GuiAppContext& ctx) {
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        const float dpi_scale = ctx.dpi_scale;

        bool toggle_close = false;
        if (ctx.show_shortcuts_modal) {
            if (ImGui::IsPopupOpen("快捷键速查##ShortcutsModal")) {
                toggle_close = true;
            } else {
                ImGui::OpenPopup("快捷键速查##ShortcutsModal");
            }
            ctx.show_shortcuts_modal = false;
        }
        ImGui::SetNextWindowPos(vp->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
        if (ImGui::BeginPopupModal("快捷键速查##ShortcutsModal", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            if (ImGui::BeginTable("##TblShortcuts", 2, ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_RowBg)) {
                ImGui::TableSetupColumn("Key", ImGuiTableColumnFlags_WidthFixed, 175.0f * dpi_scale);
                ImGui::TableSetupColumn("Action", ImGuiTableColumnFlags_WidthFixed, 320.0f * dpi_scale);
                const float mono_delta =
                    ctx.fonts.mono ? std::floor(theme::fontBaselineDelta(ctx.fonts.mono, theme::kFontSizeMono) + 0.5f) : 0.0f;
                auto row = [&](const char* k, const char* desc) {
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::SetCursorPosY(ImGui::GetCursorPosY() + mono_delta);
                    if (ctx.fonts.mono)
                        ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeMono);
                    ImGui::TextColored(theme::colors::kAccentHover, "%s", k);
                    if (ctx.fonts.mono)
                        ImGui::PopFont();
                    ImGui::TableSetColumnIndex(1);
                    ImGui::TextUnformatted(desc);
                };
                row("Space", "开始 / 暂停 / 继续训练");
                row("Tab", "切换 3D 视口 / 图像对比");
                row("1 ~ 6", "3D 视口切换 RGB / 深度 / 法线 / Alpha / 环 / 点云");
                row("[  /  ]", "上一张 / 下一张相机视角");
                row("H  /  F", "平滑归位到全景视角");
                row("左键拖拽", "围绕目标旋转视角 (点击视锥可跳转)");
                row("中键 / Shift+左键", "平移视口");
                row("WASD / QE", "第一人称漫游 (Shift 加速 · Alt 慢速 · 右键+滚轮调速)");
                row("图像对比", "← / → / [ / ] 切相机 · 1~3 切模式 · 0 / R 重置缩放");
                row("Ctrl + B", "展开 / 收起侧边栏");
                row("Ctrl + F", "聚焦训练参数搜索框");
                row("` (反引号)", "展开 / 隐藏实时日志抽屉");
                row("F1  /  ?", "打开 / 关闭此快捷键速查表");
                ImGui::EndTable();
            }
            ImGui::Spacing();
            const float close_w = 110.0f * dpi_scale;
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, (ImGui::GetContentRegionAvail().x - close_w) * 0.5f));
            if (ImGui::Button("关闭", ImVec2(close_w, 0.0f)) ||
                ImGui::IsKeyPressed(ImGuiKey_Escape) ||
                (!ImGui::IsWindowAppearing() && toggle_close)) {
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }
    }

} // namespace geosun::splat::gui
