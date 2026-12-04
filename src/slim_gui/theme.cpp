/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "theme.hpp"

#include <imgui_internal.h>
#include <implot.h>

#include <algorithm>
#include <array>
#include <cmath>

namespace lfs::slim::theme {

    namespace {
        constexpr float kBaseFontSize = 15.0f;
        constexpr float kMonoFontSize = 13.0f;

        bool fileExists(const std::filesystem::path& p) {
            std::error_code ec;
            return !p.empty() && std::filesystem::exists(p, ec);
        }

        void loadMergedUiFont(
            ImGuiIO& io,
            const std::filesystem::path& primary_ttf,
            const std::filesystem::path& cjk_ttc,
            const float size_px,
            ImFont*& out_font) {
            ImFontConfig cfg;
            cfg.OversampleH = 2;
            cfg.OversampleV = 2;
            if (fileExists(primary_ttf)) {
                out_font = io.Fonts->AddFontFromFileTTF(primary_ttf.string().c_str(), size_px, &cfg);
            }
            if (!out_font) {
                cfg.SizePixels = size_px;
                out_font = io.Fonts->AddFontDefault(&cfg);
            }
            if (fileExists(cjk_ttc)) {
                ImFontConfig cjk_cfg;
                cjk_cfg.MergeMode = true;
                cjk_cfg.OversampleH = 1;
                cjk_cfg.OversampleV = 1;
                cjk_cfg.FontNo = 0; // Microsoft YaHei Regular inside msyh.ttc
                io.Fonts->AddFontFromFileTTF(cjk_ttc.string().c_str(), size_px, &cjk_cfg);
            }
        }
    } // namespace

    void applyGraphiteStyle() {
        ImGuiStyle& style = ImGui::GetStyle();
        style = ImGuiStyle();

        style.WindowPadding = ImVec2(12.0f, 10.0f);
        style.FramePadding = ImVec2(10.0f, 5.5f);
        style.CellPadding = ImVec2(6.0f, 4.0f);
        style.ItemSpacing = ImVec2(8.0f, 7.0f);
        style.ItemInnerSpacing = ImVec2(6.0f, 4.0f);
        style.IndentSpacing = 14.0f;
        style.ScrollbarSize = 11.0f;
        style.GrabMinSize = 8.0f;

        style.WindowRounding = 0.0f;
        style.ChildRounding = 6.0f;
        style.FrameRounding = 5.0f;
        style.PopupRounding = 6.0f;
        style.ScrollbarRounding = 6.0f;
        style.GrabRounding = 4.0f;
        style.TabRounding = 5.0f;

        style.WindowBorderSize = 1.0f;
        style.ChildBorderSize = 1.0f;
        style.PopupBorderSize = 1.0f;
        style.FrameBorderSize = 1.0f;
        style.TabBorderSize = 0.0f;

        auto* c = style.Colors;
        c[ImGuiCol_Text] = colors::kTextPrimary;
        c[ImGuiCol_TextDisabled] = colors::kTextMuted;
        c[ImGuiCol_WindowBg] = colors::kBgCanvas;
        c[ImGuiCol_ChildBg] = colors::kBgSurface;
        c[ImGuiCol_PopupBg] = colors::kBgElevated;
        c[ImGuiCol_Border] = colors::kBorderSubtle;
        c[ImGuiCol_BorderShadow] = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);

        c[ImGuiCol_FrameBg] = colors::kBgElevated;
        c[ImGuiCol_FrameBgHovered] = colors::kBgInteractive;
        c[ImGuiCol_FrameBgActive] = ImVec4(0.188f, 0.208f, 0.243f, 1.0f);

        c[ImGuiCol_TitleBg] = colors::kBgSurface;
        c[ImGuiCol_TitleBgActive] = colors::kBgSurface;
        c[ImGuiCol_TitleBgCollapsed] = colors::kBgSurface;
        c[ImGuiCol_MenuBarBg] = colors::kBgSurface;

        c[ImGuiCol_ScrollbarBg] = colors::kBgCanvas;
        c[ImGuiCol_ScrollbarGrab] = ImVec4(0.24f, 0.26f, 0.30f, 1.0f);
        c[ImGuiCol_ScrollbarGrabHovered] = ImVec4(0.32f, 0.35f, 0.40f, 1.0f);
        c[ImGuiCol_ScrollbarGrabActive] = colors::kAccent;

        c[ImGuiCol_CheckMark] = colors::kAccent;
        c[ImGuiCol_SliderGrab] = colors::kAccent;
        c[ImGuiCol_SliderGrabActive] = colors::kAccentHover;

        c[ImGuiCol_Button] = colors::kBgInteractive;
        c[ImGuiCol_ButtonHovered] = ImVec4(0.204f, 0.227f, 0.267f, 1.0f);
        c[ImGuiCol_ButtonActive] = ImVec4(0.243f, 0.271f, 0.318f, 1.0f);

        c[ImGuiCol_Header] = ImVec4(0.165f, 0.184f, 0.216f, 1.0f);
        c[ImGuiCol_HeaderHovered] = ImVec4(0.204f, 0.227f, 0.267f, 1.0f);
        c[ImGuiCol_HeaderActive] = colors::kAccentMuted;

        c[ImGuiCol_Separator] = colors::kBorderSubtle;
        c[ImGuiCol_SeparatorHovered] = colors::kAccent;
        c[ImGuiCol_SeparatorActive] = colors::kAccent;

        c[ImGuiCol_ResizeGrip] = ImVec4(0.24f, 0.26f, 0.30f, 0.35f);
        c[ImGuiCol_ResizeGripHovered] = colors::kAccent;
        c[ImGuiCol_ResizeGripActive] = colors::kAccentHover;

        c[ImGuiCol_Tab] = colors::kBgSurface;
        c[ImGuiCol_TabHovered] = colors::kBgInteractive;
        c[ImGuiCol_TabSelected] = colors::kBgElevated;

        c[ImGuiCol_PlotLines] = colors::kAccent;
        c[ImGuiCol_PlotHistogram] = colors::kAccent;
        c[ImGuiCol_TextSelectedBg] = colors::kAccentMuted;
        c[ImGuiCol_ModalWindowDimBg] = ImVec4(0.03f, 0.035f, 0.045f, 0.65f);

        ImPlotStyle& pstyle = ImPlot::GetStyle();
        pstyle.PlotPadding = ImVec2(6.0f, 6.0f);
        pstyle.LabelPadding = ImVec2(4.0f, 3.0f);
        pstyle.Colors[ImPlotCol_PlotBg] = colors::kBgCanvas;
        pstyle.Colors[ImPlotCol_PlotBorder] = colors::kBorderSubtle;
        pstyle.Colors[ImPlotCol_AxisGrid] = ImVec4(0.20f, 0.22f, 0.25f, 0.35f);
        pstyle.Colors[ImPlotCol_AxisText] = colors::kTextSecondary;
    }

    Fonts loadFonts(const std::filesystem::path& exe_dir) {
        ImGuiIO& io = ImGui::GetIO();
        Fonts fonts{};

        const auto fonts_dir = exe_dir / "assets" / "fonts";
        const auto cjk_sys = std::filesystem::path(L"C:/Windows/Fonts/msyh.ttc");
        const auto cjk_fallback = std::filesystem::path(L"C:/Windows/Fonts/simhei.ttf");
        const auto& cjk_path = fileExists(cjk_sys) ? cjk_sys : cjk_fallback;

        loadMergedUiFont(io, fonts_dir / "Inter-Regular.ttf", cjk_path, kBaseFontSize, fonts.ui_regular);
        loadMergedUiFont(io, fonts_dir / "Inter-SemiBold.ttf", cjk_path, kBaseFontSize, fonts.ui_semibold);
        loadMergedUiFont(io, fonts_dir / "JetBrainsMono-Regular.ttf", cjk_path, kMonoFontSize, fonts.mono);

        io.FontDefault = fonts.ui_regular;
        return fonts;
    }

    void applyDpiScale(const float dpi_scale) {
        ImGuiStyle& style = ImGui::GetStyle();
        style.FontScaleMain = std::clamp(dpi_scale, 0.85f, 2.5f);
    }

    void drawIcon(ImDrawList* dl, const IconType icon, const ImVec2 c, const float size, const ImU32 col) {
        if (!dl)
            return;
        const float r = size * 0.42f;
        const float t = std::max(1.4f, size * 0.11f);

        switch (icon) {
        case IconType::Folder: {
            const ImVec2 p0(c.x - r, c.y - r * 0.65f);
            const ImVec2 p1(c.x + r, c.y + r * 0.72f);
            dl->AddRect(p0, p1, col, 2.0f, 0, t);
            dl->AddLine(ImVec2(p0.x + 1.0f, c.y - r * 0.25f), ImVec2(p1.x - 1.0f, c.y - r * 0.25f), col, t);
            break;
        }
        case IconType::File: {
            const ImVec2 p0(c.x - r * 0.75f, c.y - r * 0.9f);
            const ImVec2 p1(c.x + r * 0.75f, c.y + r * 0.9f);
            dl->AddRect(p0, p1, col, 2.0f, 0, t);
            dl->AddLine(ImVec2(c.x - r * 0.4f, c.y - r * 0.2f), ImVec2(c.x + r * 0.4f, c.y - r * 0.2f), col, t);
            dl->AddLine(ImVec2(c.x - r * 0.4f, c.y + r * 0.25f), ImVec2(c.x + r * 0.25f, c.y + r * 0.25f), col, t);
            break;
        }
        case IconType::Play: {
            dl->AddTriangleFilled(
                ImVec2(c.x - r * 0.55f, c.y - r * 0.78f),
                ImVec2(c.x + r * 0.85f, c.y),
                ImVec2(c.x - r * 0.55f, c.y + r * 0.78f),
                col);
            break;
        }
        case IconType::Pause: {
            const float w = r * 0.34f;
            dl->AddRectFilled(ImVec2(c.x - r * 0.62f, c.y - r * 0.72f), ImVec2(c.x - r * 0.62f + w, c.y + r * 0.72f), col, 1.0f);
            dl->AddRectFilled(ImVec2(c.x + r * 0.62f - w, c.y - r * 0.72f), ImVec2(c.x + r * 0.62f, c.y + r * 0.72f), col, 1.0f);
            break;
        }
        case IconType::Stop: {
            dl->AddRectFilled(ImVec2(c.x - r * 0.65f, c.y - r * 0.65f), ImVec2(c.x + r * 0.65f, c.y + r * 0.65f), col, 1.5f);
            break;
        }
        case IconType::Reset: {
            dl->PathClear();
            dl->PathArcTo(c, r * 0.78f, -2.5f, 1.8f, 18);
            dl->PathStroke(col, 0, t);
            const ImVec2 tip(c.x - r * 0.65f, c.y - r * 0.55f);
            dl->AddTriangleFilled(
                tip,
                ImVec2(tip.x + r * 0.5f, tip.y - r * 0.1f),
                ImVec2(tip.x + r * 0.05f, tip.y + r * 0.45f),
                col);
            break;
        }
        case IconType::Camera: {
            dl->AddRect(ImVec2(c.x - r, c.y - r * 0.6f), ImVec2(c.x + r, c.y + r * 0.75f), col, 2.5f, 0, t);
            dl->AddCircle(ImVec2(c.x, c.y + r * 0.08f), r * 0.38f, col, 16, t);
            break;
        }
        case IconType::Prev: {
            dl->AddPolyline(
                std::array<ImVec2, 3>{
                    ImVec2(c.x + r * 0.35f, c.y - r * 0.7f),
                    ImVec2(c.x - r * 0.45f, c.y),
                    ImVec2(c.x + r * 0.35f, c.y + r * 0.7f),
                }
                    .data(),
                3, col, 0, t);
            break;
        }
        case IconType::Next: {
            dl->AddPolyline(
                std::array<ImVec2, 3>{
                    ImVec2(c.x - r * 0.35f, c.y - r * 0.7f),
                    ImVec2(c.x + r * 0.45f, c.y),
                    ImVec2(c.x - r * 0.35f, c.y + r * 0.7f),
                }
                    .data(),
                3, col, 0, t);
            break;
        }
        case IconType::Home: {
            dl->AddTriangle(
                ImVec2(c.x, c.y - r * 0.85f),
                ImVec2(c.x - r * 0.9f, c.y + r * 0.05f),
                ImVec2(c.x + r * 0.9f, c.y + r * 0.05f),
                col, t);
            dl->AddRect(ImVec2(c.x - r * 0.55f, c.y + r * 0.05f), ImVec2(c.x + r * 0.55f, c.y + r * 0.8f), col, 0.0f, 0, t);
            break;
        }
        case IconType::Export: {
            dl->AddLine(ImVec2(c.x, c.y - r * 0.85f), ImVec2(c.x, c.y + r * 0.35f), col, t);
            dl->AddPolyline(
                std::array<ImVec2, 3>{
                    ImVec2(c.x - r * 0.45f, c.y - r * 0.35f),
                    ImVec2(c.x, c.y - r * 0.85f),
                    ImVec2(c.x + r * 0.45f, c.y - r * 0.35f),
                }
                    .data(),
                3, col, 0, t);
            dl->AddLine(ImVec2(c.x - r * 0.8f, c.y + r * 0.75f), ImVec2(c.x + r * 0.8f, c.y + r * 0.75f), col, t);
            break;
        }
        case IconType::Check: {
            dl->AddPolyline(
                std::array<ImVec2, 3>{
                    ImVec2(c.x - r * 0.7f, c.y + r * 0.05f),
                    ImVec2(c.x - r * 0.15f, c.y + r * 0.6f),
                    ImVec2(c.x + r * 0.75f, c.y - r * 0.55f),
                }
                    .data(),
                3, col, 0, t);
            break;
        }
        case IconType::Terminal: {
            dl->AddRect(ImVec2(c.x - r, c.y - r * 0.75f), ImVec2(c.x + r, c.y + r * 0.75f), col, 2.0f, 0, t);
            dl->AddPolyline(
                std::array<ImVec2, 3>{
                    ImVec2(c.x - r * 0.55f, c.y - r * 0.28f),
                    ImVec2(c.x - r * 0.15f, c.y + r * 0.05f),
                    ImVec2(c.x - r * 0.55f, c.y + r * 0.38f),
                }
                    .data(),
                3, col, 0, t);
            dl->AddLine(ImVec2(c.x + r * 0.05f, c.y + r * 0.38f), ImVec2(c.x + r * 0.55f, c.y + r * 0.38f), col, t);
            break;
        }
        case IconType::SplitView: {
            dl->AddRect(ImVec2(c.x - r, c.y - r * 0.75f), ImVec2(c.x + r, c.y + r * 0.75f), col, 2.0f, 0, t);
            dl->AddLine(ImVec2(c.x, c.y - r * 0.75f), ImVec2(c.x, c.y + r * 0.75f), col, t);
            break;
        }
        case IconType::SidebarLeft: {
            dl->AddRect(ImVec2(c.x - r, c.y - r * 0.75f), ImVec2(c.x + r, c.y + r * 0.75f), col, 2.0f, 0, t);
            dl->AddLine(ImVec2(c.x - r * 0.32f, c.y - r * 0.75f), ImVec2(c.x - r * 0.32f, c.y + r * 0.75f), col, t);
            break;
        }
        case IconType::Search: {
            dl->AddCircle(ImVec2(c.x - r * 0.18f, c.y - r * 0.18f), r * 0.56f, col, 16, t);
            dl->AddLine(ImVec2(c.x + r * 0.24f, c.y + r * 0.24f), ImVec2(c.x + r * 0.8f, c.y + r * 0.8f), col, t);
            break;
        }
        case IconType::Eye: {
            dl->AddEllipse(c, ImVec2(r, r * 0.58f), col, 0.0f, 16, t);
            dl->AddCircleFilled(c, r * 0.26f, col, 12);
            break;
        }
        }
    }

    bool iconButton(const char* id, const IconType icon, const char* tooltip, const bool active, const float width) {
        const float h = ImGui::GetFrameHeight();
        const float w = width > 0.0f ? width : h;
        if (active) {
            ImGui::PushStyleColor(ImGuiCol_Button, colors::kAccentMuted);
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, colors::kAccent);
            ImGui::PushStyleColor(ImGuiCol_Border, colors::kAccent);
        }
        const bool clicked = ImGui::Button(id, ImVec2(w, h));
        const ImVec2 rmin = ImGui::GetItemRectMin();
        const ImVec2 rmax = ImGui::GetItemRectMax();
        const ImVec2 center((rmin.x + rmax.x) * 0.5f, (rmin.y + rmax.y) * 0.5f);
        const ImU32 col = colors::u32(active ? colors::kTextPrimary : colors::kTextSecondary);
        drawIcon(ImGui::GetWindowDrawList(), icon, center, h * 0.62f, col);
        if (active)
            ImGui::PopStyleColor(3);
        if (tooltip && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
            ImGui::SetTooltip("%s", tooltip);
        return clicked;
    }

    bool segmentedToggle2(const char* id, const char* label_a, const char* label_b, int* current_idx) {
        if (!current_idx)
            return false;
        ImGui::PushID(id);
        bool changed = false;

        const float pad_x = 12.0f;
        const float h = ImGui::GetFrameHeight();
        const ImVec2 sz_a = ImGui::CalcTextSize(label_a);
        const ImVec2 sz_b = ImGui::CalcTextSize(label_b);
        const float btn_w = std::max(sz_a.x, sz_b.x) + pad_x * 2.0f;

        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(2.0f, 0.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 5.0f);

        auto draw_seg = [&](const int idx, const char* lbl) {
            const bool sel = (*current_idx == idx);
            ImGui::PushStyleColor(ImGuiCol_Button, sel ? colors::kAccent : colors::kBgElevated);
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, sel ? colors::kAccentHover : colors::kBgInteractive);
            ImGui::PushStyleColor(ImGuiCol_Text, sel ? colors::kTextPrimary : colors::kTextSecondary);
            if (ImGui::Button(lbl, ImVec2(btn_w, h)) && *current_idx != idx) {
                *current_idx = idx;
                changed = true;
            }
            ImGui::PopStyleColor(3);
        };

        draw_seg(0, label_a);
        ImGui::SameLine();
        draw_seg(1, label_b);

        ImGui::PopStyleVar(2);
        ImGui::PopID();
        return changed;
    }

    void sectionLabel(const char* text) {
        ImGui::Spacing();
        ImGui::TextColored(colors::kTextSecondary, "%s", text);
        ImGui::Separator();
    }

    void statusBadge(const char* label, const ImVec4& color) {
        const ImVec2 pos = ImGui::GetCursorScreenPos();
        const float h = ImGui::GetTextLineHeight();
        const ImVec2 center(pos.x + 5.0f, pos.y + h * 0.5f);
        ImGui::GetWindowDrawList()->AddCircleFilled(center, 4.0f, colors::u32(color), 12);
        ImGui::SetCursorScreenPos(ImVec2(pos.x + 14.0f, pos.y));
        ImGui::TextColored(colors::kTextPrimary, "%s", label);
    }

} // namespace lfs::slim::theme
