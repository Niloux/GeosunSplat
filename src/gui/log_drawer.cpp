/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "log_drawer.hpp"

#include "gui_helpers.hpp"
#include "theme.hpp"

#include <imgui.h>

#include <algorithm>
#include <string>
#include <vector>

namespace lfs::gui {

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
                if (lvl == lfs::core::LogLevel::Error || lvl == lfs::core::LogLevel::Critical)
                    ctx.has_unread_err = true;
                else if (lvl == lfs::core::LogLevel::Warn)
                    ctx.has_unread_warn = true;
            }
            ctx.last_seen_log_count = logs.size();
        }
    }

    void draw_log_drawer(
        GuiAppContext& ctx, const float body_y, const float body_h, const float actual_log_h) {
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        const float dpi_scale = ctx.dpi_scale;
        const ImU32 hairline_col = theme::colors::u32(theme::colors::kBorderSubtle);
        const float log_y = body_y + body_h;

        // Top vertical resize splitter handle
        const float split_h = 4.0f;
        ImGui::SetNextWindowPos(ImVec2(vp->Pos.x, log_y - split_h * 0.5f));
        ImGui::SetNextWindowSize(ImVec2(vp->Size.x, split_h));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
        ImGui::Begin("##LogSplit", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                         ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoSavedSettings);
        ImGui::InvisibleButton("##LogSplitDrag", ImVec2(vp->Size.x, split_h));
        if (ImGui::IsItemHovered() || ImGui::IsItemActive())
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
        if (ImGui::IsItemActive())
            ctx.log_drawer_height = std::clamp(ctx.log_drawer_height - ImGui::GetIO().MouseDelta.y / dpi_scale, 110.0f, 420.0f);
        ImGui::End();
        ImGui::PopStyleVar();

        ImGui::SetNextWindowPos(ImVec2(vp->Pos.x, log_y));
        ImGui::SetNextWindowSize(ImVec2(vp->Size.x, actual_log_h));
        ImGui::PushStyleColor(ImGuiCol_WindowBg, theme::colors::kBgSurface);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::Begin("##LogDrawer", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                         ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings);

        constexpr const char* kLogFilters[] = {"全部", "警告", "错误"};
        const float hdr_h = ImGui::GetFrameHeight() * 0.88f;
        theme::segmentedToggle("##LogFilterSeg", kLogFilters, 3, &ctx.log_filter_level, hdr_h);
        ImGui::SameLine();
        ImGui::SetNextItemWidth(190.0f * dpi_scale);
        ImGui::InputTextWithHint("##LogSearch", "过滤日志关键词...", ctx.log_search, sizeof(ctx.log_search));
        ImGui::SameLine();
        if (theme::iconTextButton("复制全部", theme::IconType::Copy, ImVec2(0.0f, hdr_h))) {
            std::string all;
            for (const auto& entry : ctx.session.logs()) {
                all += entry.text;
                all.push_back('\n');
            }
            ImGui::SetClipboardText(all.c_str());
        }
        ImGui::SameLine();
        if (theme::iconTextButton("清空", theme::IconType::Trash, ImVec2(0.0f, hdr_h)))
            ctx.session.clearLogs();

        const auto& logs = ctx.session.logs();
        std::vector<size_t> filtered_indices;
        filtered_indices.reserve(logs.size());
        for (size_t i = 0; i < logs.size(); ++i) {
            const auto lvl = logs[i].level;
            if (ctx.log_filter_level == 1 && lvl != lfs::core::LogLevel::Warn &&
                lvl != lfs::core::LogLevel::Error && lvl != lfs::core::LogLevel::Critical)
                continue;
            if (ctx.log_filter_level == 2 && lvl != lfs::core::LogLevel::Error &&
                lvl != lfs::core::LogLevel::Critical)
                continue;
            if (ctx.log_search[0] != '\0' && !containsCaseInsensitive(logs[i].text, ctx.log_search))
                continue;
            filtered_indices.push_back(i);
        }

        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(theme::colors::kTextSecondary,
                           "显示 %zu / %zu 条", filtered_indices.size(), logs.size());
        ImGui::Separator();

        ImGui::BeginChild("##LogScroll", ImVec2(-1.0f, -1.0f));
        if (ctx.fonts.mono)
            ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeMono);
        ImGuiListClipper clipper;
        clipper.Begin(static_cast<int>(filtered_indices.size()));
        while (clipper.Step()) {
            for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row) {
                const auto& entry = logs[filtered_indices[static_cast<size_t>(row)]];
                ImVec4 col = theme::colors::kTextSecondary;
                if (entry.level == lfs::core::LogLevel::Error || entry.level == lfs::core::LogLevel::Critical)
                    col = theme::colors::kDanger;
                else if (entry.level == lfs::core::LogLevel::Warn)
                    col = theme::colors::kWarning;
                else if (entry.level == lfs::core::LogLevel::Info)
                    col = theme::colors::kTextPrimary;
                ImGui::TextColored(col, "%s", entry.text.c_str());
            }
        }
        clipper.End();
        if (ImGui::GetScrollY() >= ImGui::GetScrollMaxY())
            ImGui::SetScrollHereY(1.0f);
        if (ctx.fonts.mono)
            ImGui::PopFont();
        ImGui::EndChild();
        ImGui::GetWindowDrawList()->AddLine(
            ImVec2(vp->Pos.x, log_y),
            ImVec2(vp->Pos.x + vp->Size.x, log_y),
            hairline_col, 1.0f);
        ImGui::End();
        ImGui::PopStyleVar();
        ImGui::PopStyleColor();
    }

} // namespace lfs::gui
