/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui_helpers.hpp"

#include "theme.hpp"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <format>

namespace lfs::gui {

    const char* stateLabel(const lfs::app::SessionState st) {
        switch (st) {
        case lfs::app::SessionState::Idle:
            return "空闲";
        case lfs::app::SessionState::Loading:
            return "加载中";
        case lfs::app::SessionState::DatasetReady:
            return "数据集就绪";
        case lfs::app::SessionState::StandaloneReady:
            return "模型已加载";
        case lfs::app::SessionState::Training:
            return "训练中";
        case lfs::app::SessionState::Paused:
            return "已暂停";
        case lfs::app::SessionState::Completed:
            return "训练完成";
        case lfs::app::SessionState::Stopped:
            return "已停止";
        case lfs::app::SessionState::Failed:
            return "错误";
        }
        return "";
    }

    ImVec4 stateColor(const lfs::app::SessionState st) {
        switch (st) {
        case lfs::app::SessionState::Loading:
            return theme::colors::kAccent;
        case lfs::app::SessionState::Training:
            return theme::colors::kSuccess;
        case lfs::app::SessionState::Paused:
            return theme::colors::kWarning;
        case lfs::app::SessionState::Completed:
            return theme::colors::kInfo;
        case lfs::app::SessionState::Failed:
            return theme::colors::kDanger;
        default:
            return theme::colors::kTextSecondary;
        }
    }

    std::string formatDuration(const double sec) {
        const int total = static_cast<int>(std::max(0.0, sec));
        const int h = total / 3600;
        const int m = (total % 3600) / 60;
        const int s = total % 60;
        if (h > 0)
            return std::format("{:02d}:{:02d}:{:02d}", h, m, s);
        return std::format("{:02d}:{:02d}", m, s);
    }

    bool containsCaseInsensitive(std::string_view haystack, std::string_view needle) {
        if (needle.empty())
            return true;
        const auto it = std::search(
            haystack.begin(), haystack.end(),
            needle.begin(), needle.end(),
            [](const unsigned char a, const unsigned char b) {
                return std::tolower(a) == std::tolower(b);
            });
        return it != haystack.end();
    }

    std::string truncateUtf8ToWidth(const std::string& text, const float max_width) {
        if (max_width <= 0.0f)
            return "";
        if (ImGui::CalcTextSize(text.c_str()).x <= max_width)
            return text;
        const float ell_w = ImGui::CalcTextSize("...").x;
        if (max_width <= ell_w)
            return "";

        size_t best_len = 0;
        size_t i = 0;
        while (i < text.size()) {
            const unsigned char c = static_cast<unsigned char>(text[i]);
            size_t char_len = 1;
            if ((c & 0xE0) == 0xC0)
                char_len = 2;
            else if ((c & 0xF0) == 0xE0)
                char_len = 3;
            else if ((c & 0xF8) == 0xF0)
                char_len = 4;
            const size_t next = std::min(text.size(), i + char_len);
            const std::string candidate = text.substr(0, next) + "...";
            if (ImGui::CalcTextSize(candidate.c_str()).x > max_width)
                break;
            best_len = next;
            i = next;
        }
        return best_len > 0 ? (text.substr(0, best_len) + "...") : "";
    }

    void drawDashedRoundedRect(
        ImDrawList* dl, const ImVec2 rmin, const ImVec2 rmax,
        const ImU32 col, const float rounding, const float dash_len, const float gap_len) {
        if (!dl)
            return;
        auto drawDashedEdge = [&](const ImVec2 a, const ImVec2 b) {
            const float dx = b.x - a.x;
            const float dy = b.y - a.y;
            const float len = std::sqrt(dx * dx + dy * dy);
            if (len <= 1.0f)
                return;
            const float ux = dx / len;
            const float uy = dy / len;
            for (float d = 0.0f; d < len; d += dash_len + gap_len) {
                const float d2 = std::min(len, d + dash_len);
                dl->AddLine(ImVec2(a.x + ux * d, a.y + uy * d),
                            ImVec2(a.x + ux * d2, a.y + uy * d2), col, 1.2f);
            }
        };
        drawDashedEdge(ImVec2(rmin.x + rounding, rmin.y), ImVec2(rmax.x - rounding, rmin.y));
        drawDashedEdge(ImVec2(rmin.x + rounding, rmax.y), ImVec2(rmax.x - rounding, rmax.y));
        drawDashedEdge(ImVec2(rmin.x, rmin.y + rounding), ImVec2(rmin.x, rmax.y - rounding));
        drawDashedEdge(ImVec2(rmax.x, rmin.y + rounding), ImVec2(rmax.x, rmax.y - rounding));
    }

    void detachOwnedConsoleIfExplorerLaunch() {
        DWORD pids[2]{};
        if (GetConsoleProcessList(pids, 2) == 1 &&
            GetFileType(GetStdHandle(STD_OUTPUT_HANDLE)) == FILE_TYPE_CHAR) {
            FreeConsole();
            FILE* dummy = nullptr;
            (void)freopen_s(&dummy, "NUL", "r", stdin);
            (void)freopen_s(&dummy, "NUL", "w", stdout);
            (void)freopen_s(&dummy, "NUL", "w", stderr);
        }
    }

} // namespace lfs::gui
