/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "status_bar.hpp"

#include "gui_helpers.hpp"
#include "theme.hpp"

#include <imgui.h>

#include <algorithm>
#include <format>
#include <string>

namespace lfs::gui {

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
            const char* log_lbl = ctx.log_drawer_open ? "隐藏日志" : "日志输出";
            const float btn_w = theme::iconTextButtonWidth(log_lbl, log_btn_h);
            const float log_btn_x = vp->Size.x - btn_w - status_bar_pad_x;
            const float text_y = status_bar_pad_y + (log_btn_h - ImGui::GetTextLineHeight()) * 0.5f;

            ImGui::SetCursorPosY(text_y);
            ImGui::TextColored(theme::colors::kTextSecondary, "%s  ·  UI ", ctx.gpu_label.c_str());
            ImGui::SameLine(0.0f, 0.0f);
            ImGui::SetCursorPosY(text_y);
            if (ctx.fonts.mono)
                ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeMono);
            ImGui::TextColored(theme::colors::kTextSecondary, "%.0f FPS", ImGui::GetIO().Framerate);
            if (ctx.fonts.mono)
                ImGui::PopFont();
            ImGui::SameLine(0.0f, 0.0f);
            ImGui::SetCursorPosY(text_y);
            ImGui::TextColored(theme::colors::kTextSecondary, "  ·  高斯点数: ");
            ImGui::SameLine(0.0f, 0.0f);
            ImGui::SetCursorPosY(text_y);
            if (ctx.fonts.mono)
                ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeMono);
            const std::string splat_fmt = theme::formatCount(ctx.stats.splat_count);
            ImGui::TextColored(theme::colors::kTextPrimary, "%s", splat_fmt.c_str());
            if (ctx.fonts.mono)
                ImGui::PopFont();

            if (ctx.export_status.active) {
                ImGui::SameLine(0.0f, 18.0f * dpi_scale);
                ImGui::SetCursorPosY(text_y);
                const float avail_toast_w = std::max(0.0f, log_btn_x - ImGui::GetCursorPosX() - 12.0f * dpi_scale);
                const std::string msg = std::format("{} ({:.0f}%)", ctx.export_status.label, ctx.export_status.progress * 100.0f);
                const std::string clipped = truncateUtf8ToWidth(msg, avail_toast_w);
                if (!clipped.empty()) {
                    ImGui::TextColored(theme::colors::kAccent, "%s", clipped.c_str());
                }
            } else if (!ctx.export_toast.empty()) {
                ImGui::SameLine(0.0f, 18.0f * dpi_scale);
                ImGui::SetCursorPosY(text_y);
                const float avail_toast_w = std::max(0.0f, log_btn_x - ImGui::GetCursorPosX() - 12.0f * dpi_scale);
                const std::string clipped = truncateUtf8ToWidth(ctx.export_toast, avail_toast_w);
                if (!clipped.empty()) {
                    ImGui::TextColored(ctx.export_status.last_error ? theme::colors::kDanger
                                                                    : theme::colors::kSuccess,
                                       "%s", clipped.c_str());
                    if (clipped != ctx.export_toast && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) {
                        ImGui::SetTooltip("%s", ctx.export_toast.c_str());
                    }
                }
            }

            ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 8.0f * dpi_scale, log_btn_x));
            ImGui::SetCursorPosY(status_bar_pad_y);
            if (theme::iconTextButton(log_lbl, theme::IconType::Terminal, ImVec2(btn_w, log_btn_h))) {
                ctx.log_drawer_open = !ctx.log_drawer_open;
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

        if (ctx.show_shortcuts_modal) {
            ImGui::OpenPopup("快捷键速查##ShortcutsModal");
            ctx.show_shortcuts_modal = false;
        }
        ImGui::SetNextWindowPos(vp->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
        if (ImGui::BeginPopupModal("快捷键速查##ShortcutsModal", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            if (ImGui::BeginTable("##TblShortcuts", 2, ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_RowBg)) {
                ImGui::TableSetupColumn("Key", ImGuiTableColumnFlags_WidthFixed, 170.0f * dpi_scale);
                ImGui::TableSetupColumn("Action", ImGuiTableColumnFlags_WidthFixed, 270.0f * dpi_scale);
                auto row = [&](const char* k, const char* desc) {
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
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
                row("1 ~ 6", "切换 RGB / 深度 / 法线 / Alpha / 环 / 点云");
                row("[  /  ]", "上一张 / 下一张相机视角");
                row("H  /  F", "平滑归位到全景视角");
                row("左键拖拽", "围绕目标旋转视角 (点击视锥可跳转)");
                row("中键 / Shift+左键", "平移视口");
                row("右键 + WASD / QE", "第一人称漫游 (滚轮调速 · Shift 加速 · Alt 慢速)");
                row("Ctrl + B", "展开 / 收起侧边栏");
                row("` (反引号)", "展开 / 隐藏实时日志抽屉");
                row("F1  /  ?", "打开此快捷键速查表");
                ImGui::EndTable();
            }
            ImGui::Spacing();
            const float close_w = 110.0f * dpi_scale;
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, (ImGui::GetContentRegionAvail().x - close_w) * 0.5f));
            if (ImGui::Button("关闭", ImVec2(close_w, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }
    }

} // namespace lfs::gui
