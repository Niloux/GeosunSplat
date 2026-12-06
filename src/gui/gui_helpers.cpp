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
#include <shellapi.h>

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

    void openDirectoryInExplorer(const std::filesystem::path& dir) {
        if (dir.empty())
            return;
        std::error_code ec;
        if (!std::filesystem::exists(dir, ec))
            return;
        ShellExecuteW(nullptr, L"open", dir.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    }

    bool drawCameraPickerPopup(
        const char* list_id,
        const char* filter_id,
        char* filter_buf,
        const size_t filter_buf_size,
        const std::vector<CameraEntry>& cams,
        const int active_idx,
        const bool only_val,
        const float min_width,
        const float dpi_scale,
        int& out_selected_idx) {
        const ImGuiStyle& st = ImGui::GetStyle();
        const int n = static_cast<int>(cams.size());
        std::vector<int> hits;
        hits.reserve(cams.size());
        int total_pool = 0;
        for (int i = 0; i < n; ++i) {
            if (only_val && !cams[i].is_val)
                continue;
            ++total_pool;
            if (filter_buf && filter_buf[0] != '\0' && !containsCaseInsensitive(cams[i].name, filter_buf))
                continue;
            hits.push_back(i);
        }

        float max_lbl_w = 0.0f;
        if (!hits.empty()) {
            std::vector<size_t> by_len(hits.size());
            for (size_t k = 0; k < hits.size(); ++k)
                by_len[k] = k;
            const size_t sample_n = std::min<size_t>(8, by_len.size());
            std::partial_sort(by_len.begin(), by_len.begin() + sample_n, by_len.end(),
                              [&](const size_t a, const size_t b) {
                                  const auto& ca = cams[hits[a]];
                                  const auto& cb = cams[hits[b]];
                                  const size_t la = theme::cameraBasename(ca.name).size() + (ca.is_val ? 6 : 0);
                                  const size_t lb = theme::cameraBasename(cb.name).size() + (cb.is_val ? 6 : 0);
                                  return la > lb;
                              });
            for (size_t k = 0; k < sample_n; ++k) {
                const int i = hits[by_len[k]];
                const auto fname = theme::cameraBasename(cams[i].name);
                const std::string lbl = cams[i].is_val
                                            ? std::format("#{:<4d} [Val] {}", i, fname)
                                            : std::format("#{:<4d} {}", i, fname);
                max_lbl_w = std::max(max_lbl_w, ImGui::CalcTextSize(lbl.c_str()).x);
            }
        }
        const float max_popup_w = std::min(720.0f * dpi_scale, ImGui::GetMainViewport()->Size.x * 0.65f);
        const float popup_list_w = std::clamp(
            max_lbl_w + st.ScrollbarSize + st.WindowPadding.x * 2.0f + 16.0f * dpi_scale,
            std::max(min_width, 320.0f * dpi_scale),
            std::max(min_width, max_popup_w));

        const bool appearing = ImGui::IsWindowAppearing();
        theme::searchInput(filter_id, "搜索相机名称...", filter_buf, filter_buf_size, popup_list_w, dpi_scale, appearing);

        const bool enter_pressed = ImGui::IsKeyPressed(ImGuiKey_Enter) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter);
        if (enter_pressed && !hits.empty()) {
            out_selected_idx = hits.front();
            ImGui::CloseCurrentPopup();
            return true;
        }

        if (filter_buf && filter_buf[0] != '\0') {
            ImGui::TextColored(theme::colors::kTextMuted, "匹配 %zu / %d", hits.size(), total_pool);
        }

        bool selected_any = false;
        ImGui::BeginChild(list_id, ImVec2(popup_list_w, 280.0f * dpi_scale),
                          ImGuiChildFlags_None, ImGuiWindowFlags_HorizontalScrollbar);
        if (hits.empty()) {
            const char* empty_msg = "未找到匹配的相机";
            const ImVec2 msg_sz = ImGui::CalcTextSize(empty_msg);
            const ImVec2 box_sz = ImGui::GetContentRegionAvail();
            ImGui::SetCursorPos(ImVec2(
                std::max(0.0f, (box_sz.x - msg_sz.x) * 0.5f),
                std::max(0.0f, (box_sz.y - msg_sz.y) * 0.45f)));
            ImGui::TextColored(theme::colors::kTextMuted, "%s", empty_msg);
        } else {
            if (appearing) {
                for (size_t r = 0; r < hits.size(); ++r) {
                    if (hits[r] == active_idx) {
                        ImGui::SetScrollY(std::max(
                            0.0f,
                            static_cast<float>(r) * ImGui::GetTextLineHeightWithSpacing() - 100.0f * dpi_scale));
                        break;
                    }
                }
            }
            ImGuiListClipper clip;
            clip.Begin(static_cast<int>(hits.size()));
            while (clip.Step()) {
                for (int r = clip.DisplayStart; r < clip.DisplayEnd; ++r) {
                    const int i = hits[r];
                    const auto fname = theme::cameraBasename(cams[i].name);
                    const std::string item_lbl = cams[i].is_val
                                                     ? std::format("#{:<4d} [Val] {}", i, fname)
                                                     : std::format("#{:<4d} {}", i, fname);
                    const bool selected = (i == active_idx);
                    if (ImGui::Selectable(item_lbl.c_str(), selected)) {
                        out_selected_idx = i;
                        selected_any = true;
                        ImGui::CloseCurrentPopup();
                    }
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort) &&
                        (ImGui::CalcTextSize(item_lbl.c_str()).x >
                             popup_list_w - st.ScrollbarSize - st.WindowPadding.x * 2.0f ||
                         fname.size() != cams[i].name.size())) {
                        ImGui::SetTooltip("#%d  %s%s", i, cams[i].is_val ? "[Val] " : "", cams[i].name.c_str());
                    }
                }
            }
            clip.End();
        }
        ImGui::EndChild();
        return selected_any;
    }

} // namespace lfs::gui
