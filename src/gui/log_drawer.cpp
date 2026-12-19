/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "log_drawer.hpp"

#include "gui_helpers.hpp"
#include "theme.hpp"

#include <imgui.h>

#include <algorithm>
#include <format>
#include <string>
#include <string_view>
#include <vector>

namespace geosun::splat::gui {

    void update_unread_logs(GuiAppContext& ctx) {
        const auto& logs = ctx.session.logs();
        if (ctx.log_drawer_open) {
            ctx.last_seen_log_count = logs.size();
            ctx.has_unread_warn = false;
            ctx.has_unread_err = false;
        } else {
            if (logs.size() < ctx.last_seen_log_count)
                ctx.last_seen_log_count = 0;
            for (size_t i = ctx.last_seen_log_count; i < logs.size(); ++i) {
                const auto lvl = logs[i].level;
                if (lvl == geosun::splat::core::LogLevel::Error || lvl == geosun::splat::core::LogLevel::Critical)
                    ctx.has_unread_err = true;
                else if (lvl == geosun::splat::core::LogLevel::Warn)
                    ctx.has_unread_warn = true;
            }
            ctx.last_seen_log_count = logs.size();
        }
    }

    void draw_log_drawer(
        GuiAppContext& ctx, const float body_y, const float body_h, const float actual_log_h) {
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        const ImGuiStyle& style = ImGui::GetStyle();
        const float dpi_scale = ctx.dpi_scale;
        const ImU32 hairline_col = theme::colors::u32(theme::colors::kBorderSubtle);
        const float log_y = body_y + body_h;

        ImGui::SetNextWindowPos(ImVec2(vp->Pos.x, log_y));
        ImGui::SetNextWindowSize(ImVec2(vp->Size.x, actual_log_h));
        ImGui::PushStyleColor(ImGuiCol_WindowBg, theme::colors::kBgSurface);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::Begin("##LogDrawer", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                         ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings);

        const auto& logs = ctx.session.logs();
        std::vector<size_t> filtered_indices;
        filtered_indices.reserve(logs.size());
        for (size_t i = 0; i < logs.size(); ++i) {
            const auto lvl = logs[i].level;
            if (ctx.log_filter_level == 1 && lvl != geosun::splat::core::LogLevel::Warn &&
                lvl != geosun::splat::core::LogLevel::Error && lvl != geosun::splat::core::LogLevel::Critical)
                continue;
            if (ctx.log_filter_level == 2 && lvl != geosun::splat::core::LogLevel::Error &&
                lvl != geosun::splat::core::LogLevel::Critical)
                continue;
            if (ctx.log_search[0] != '\0' && !containsCaseInsensitive(logs[i].text, ctx.log_search))
                continue;
            filtered_indices.push_back(i);
        }

        constexpr const char* kLogFilters[] = {"全部", "警告", "错误"};
        const float hdr_h = ImGui::GetFrameHeight();
        const float hdr_row_y = ImGui::GetCursorScreenPos().y;
        theme::segmentedToggle("##LogFilterSeg", kLogFilters, 3, &ctx.log_filter_level, hdr_h);
        ImGui::SameLine();
        theme::searchInput("##LogSearch", "过滤日志关键词...", ctx.log_search, sizeof(ctx.log_search),
                           200.0f * dpi_scale, dpi_scale, false, hdr_h);
        ImGui::SameLine();
        if (theme::iconTextButton("复制", theme::IconType::Copy, ImVec2(0.0f, hdr_h))) {
            std::string out;
            for (const size_t idx : filtered_indices) {
                out += logs[idx].text;
                out.push_back('\n');
            }
            ImGui::SetClipboardText(out.c_str());
            ctx.showToast(std::format("已复制 {} 条日志", filtered_indices.size()), ImGui::GetTime(), ToastLevel::Info);
        }
        ImGui::SameLine();
        if (theme::iconTextButton("清空", theme::IconType::Trash, ImVec2(0.0f, hdr_h))) {
            ctx.session.clearLogs();
            ctx.log_auto_scroll = true;
            ctx.last_log_scroll_y = 0.0f;
        }
        ImGui::SameLine(0.0f, 14.0f * dpi_scale);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(theme::colors::kTextMuted,
                           "显示 %zu / %zu 条", filtered_indices.size(), logs.size());

        const float close_w = hdr_h;
        const float jump_w = !ctx.log_auto_scroll ? (ImGui::CalcTextSize("↓ 到底部").x + style.FramePadding.x * 2.0f) : 0.0f;
        const float right_end = ImGui::GetWindowPos().x + ImGui::GetWindowWidth() - style.WindowPadding.x;
        const float close_x = right_end - close_w;
        if (!ctx.log_auto_scroll) {
            const float jump_x = close_x - style.ItemSpacing.x - jump_w;
            if (jump_x > ImGui::GetItemRectMax().x + style.ItemSpacing.x) {
                ImGui::SameLine();
                ImGui::SetCursorScreenPos(ImVec2(jump_x, hdr_row_y));
                if (ImGui::Button("↓ 到底部##LogJumpBottom", ImVec2(jump_w, hdr_h))) {
                    ctx.log_auto_scroll = true;
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            }
        }
        if (close_x > ImGui::GetItemRectMax().x + style.ItemSpacing.x) {
            ImGui::SameLine();
            ImGui::SetCursorScreenPos(ImVec2(close_x, hdr_row_y));
            if (theme::ghostIconButton("##CloseLogDrawer", theme::IconType::Close, "隐藏日志 (`)", false, close_w)) {
                ctx.log_drawer_open = false;
            }
        }

        ImGui::Spacing();
        ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::colors::kBgCanvas);
        ImGui::PushStyleColor(ImGuiCol_Border, theme::colors::kBorderSubtle);
        ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 6.0f * dpi_scale);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f * dpi_scale, 8.0f * dpi_scale));
        ImGui::BeginChild("##LogScroll", ImVec2(-1.0f, -1.0f), ImGuiChildFlags_Borders);
        if (ctx.fonts.mono)
            ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeMono);
        ImGuiListClipper clipper;
        clipper.Begin(static_cast<int>(filtered_indices.size()));
        while (clipper.Step()) {
            for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row) {
                const auto& entry = logs[filtered_indices[static_cast<size_t>(row)]];
                ImVec4 body_col = theme::colors::kTextSecondary;
                ImVec4 lvl_col = theme::colors::kTextMuted;
                if (entry.level == geosun::splat::core::LogLevel::Error || entry.level == geosun::splat::core::LogLevel::Critical) {
                    body_col = theme::colors::kDangerHover;
                    lvl_col = theme::colors::kDanger;
                } else if (entry.level == geosun::splat::core::LogLevel::Warn) {
                    body_col = theme::colors::kWarning;
                    lvl_col = theme::colors::kWarning;
                } else if (entry.level == geosun::splat::core::LogLevel::Info) {
                    body_col = theme::colors::kTextPrimary;
                    lvl_col = ImVec4(theme::colors::kInfo.x, theme::colors::kInfo.y, theme::colors::kInfo.z, 0.85f);
                }
                ImGui::PushID(row);
                const std::string_view sv(entry.text);
                size_t pos = 0;
                std::string_view ts_part;
                std::string_view lvl_part;
                if (sv.starts_with('[')) {
                    if (const size_t ts_end = sv.find(']'); ts_end != std::string_view::npos) {
                        ts_part = sv.substr(0, ts_end + 1);
                        pos = ts_end + 1;
                        while (pos < sv.size() && sv[pos] == ' ')
                            ++pos;
                        if (pos < sv.size() && sv[pos] == '[') {
                            if (const size_t lvl_end = sv.find(']', pos); lvl_end != std::string_view::npos) {
                                lvl_part = sv.substr(pos, lvl_end - pos + 1);
                                pos = lvl_end + 1;
                            } else {
                                ts_part = {};
                                pos = 0;
                            }
                        } else {
                            ts_part = {};
                            pos = 0;
                        }
                    }
                }
                ImGui::BeginGroup();
                if (!ts_part.empty()) {
                    ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kTextMuted);
                    ImGui::TextUnformatted(ts_part.data(), ts_part.data() + ts_part.size());
                    ImGui::PopStyleColor();
                    ImGui::SameLine(0.0f, 0.0f);
                    ImGui::PushStyleColor(ImGuiCol_Text, lvl_col);
                    ImGui::TextUnformatted(" ");
                    ImGui::SameLine(0.0f, 0.0f);
                    ImGui::TextUnformatted(lvl_part.data(), lvl_part.data() + lvl_part.size());
                    ImGui::PopStyleColor();
                    ImGui::SameLine(0.0f, 0.0f);
                    const std::string_view rest = sv.substr(pos);
                    ImGui::PushStyleColor(ImGuiCol_Text, body_col);
                    ImGui::TextUnformatted(rest.data(), rest.data() + rest.size());
                    ImGui::PopStyleColor();
                } else {
                    ImGui::PushStyleColor(ImGuiCol_Text, body_col);
                    ImGui::TextUnformatted(entry.text.c_str());
                    ImGui::PopStyleColor();
                }
                ImGui::EndGroup();
                if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                    ImGui::SetClipboardText(entry.text.c_str());
                    ctx.showToast("已复制该行日志", ImGui::GetTime(), ToastLevel::Info);
                }
                if (ImGui::BeginPopupContextItem("##LogLineCtx")) {
                    if (ImGui::MenuItem("复制此行")) {
                        ImGui::SetClipboardText(entry.text.c_str());
                        ctx.showToast("已复制该行日志", ImGui::GetTime(), ToastLevel::Info);
                    }
                    ImGui::EndPopup();
                }
                ImGui::PopID();
            }
        }
        clipper.End();

        const float scroll_y = ImGui::GetScrollY();
        const float scroll_max = ImGui::GetScrollMaxY();
        if ((ImGui::IsWindowHovered() && ImGui::GetIO().MouseWheel > 0.0f) ||
            (scroll_y < ctx.last_log_scroll_y - 1.0f)) {
            ctx.log_auto_scroll = false;
        } else if (!ctx.log_auto_scroll && scroll_max > 0.0f && scroll_y >= scroll_max - 4.0f) {
            ctx.log_auto_scroll = true;
        }
        if (ctx.log_auto_scroll) {
            ImGui::SetScrollHereY(1.0f);
        }
        ctx.last_log_scroll_y = scroll_y;

        if (ctx.fonts.mono)
            ImGui::PopFont();
        ImGui::EndChild();
        ImGui::PopStyleVar(2);
        ImGui::PopStyleColor(2);
        ImGui::GetWindowDrawList()->AddLine(
            ImVec2(vp->Pos.x, log_y),
            ImVec2(vp->Pos.x + vp->Size.x, log_y),
            hairline_col, 1.0f);
        ImGui::End();
        ImGui::PopStyleVar();
        ImGui::PopStyleColor();

        // Top vertical resize splitter handle (rendered above drawer so highlight bar is crisp)
        const float split_h = 6.0f * dpi_scale;
        ImGui::SetNextWindowPos(ImVec2(vp->Pos.x, log_y - split_h * 0.5f));
        ImGui::SetNextWindowSize(ImVec2(vp->Size.x, split_h));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
        ImGui::Begin("##LogSplit", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                         ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoSavedSettings);
        ImGui::InvisibleButton("##LogSplitDrag", ImVec2(vp->Size.x, split_h));
        const bool split_hov = ImGui::IsItemHovered();
        const bool split_act = ImGui::IsItemActive();
        if (split_hov || split_act) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
            const ImU32 bar_col = theme::colors::u32(split_act ? theme::colors::kAccent : theme::colors::kBorderStrong);
            ImGui::GetWindowDrawList()->AddLine(
                ImVec2(vp->Pos.x, log_y),
                ImVec2(vp->Pos.x + vp->Size.x, log_y),
                bar_col, 2.0f * dpi_scale);
        }
        if (split_hov && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
            ctx.log_drawer_height = 180.0f;
        } else if (split_act) {
            ctx.log_drawer_height = std::clamp(ctx.log_drawer_height - ImGui::GetIO().MouseDelta.y / dpi_scale, 110.0f, 420.0f);
        }
        ImGui::End();
        ImGui::PopStyleVar();
    }

} // namespace geosun::splat::gui
