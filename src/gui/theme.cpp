/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/theme.hpp"

#include "core/executable_path.hpp"
#include "core/path_utils.hpp"

#ifdef IMGUI_ENABLE_FREETYPE
#include <imgui_freetype.h>
#endif
#include <imgui_internal.h>
#include <implot.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace geosun::splat::gui::theme {

    namespace {
        ImGuiStyle g_base_style{};
        ImPlotStyle g_base_plot_style{};
        bool g_base_style_ready = false;
        float g_applied_dpi = 0.0f;
        float g_frame_dt = 1.0f / 60.0f;
        Fonts g_fonts{};

        std::unordered_map<ImGuiID, float> g_anim_floats;

        float stepAnimFloat(const ImGuiID id, const float target, const float speed = 18.0f) {
            auto [it, inserted] = g_anim_floats.try_emplace(id, target);
            if (!inserted) {
                it->second = smoothDamp(it->second, target, speed, g_frame_dt);
            }
            return it->second;
        }

        bool fileExists(const std::filesystem::path& p) {
            std::error_code ec;
            return !p.empty() && std::filesystem::exists(p, ec);
        }

        void loadMergedUiFont(
            ImGuiIO& io,
            const std::filesystem::path& primary_ttf,
            const std::filesystem::path& cjk_ttc,
            const float size_px,
            const float cjk_size_scale,
            const float cjk_y_offset,
            ImFont*& out_font) {
            ImFontConfig cfg;
            cfg.OversampleH = 2;
            cfg.OversampleV = 2;
#ifdef IMGUI_ENABLE_FREETYPE
            cfg.FontLoaderFlags = ImGuiFreeTypeLoaderFlags_LightHinting;
#endif
            if (fileExists(primary_ttf)) {
                const std::string primary_utf8 = geosun::splat::core::path_to_utf8(primary_ttf);
                out_font = io.Fonts->AddFontFromFileTTF(primary_utf8.c_str(), size_px, &cfg);
            }
            if (!out_font) {
                cfg.SizePixels = size_px;
                out_font = io.Fonts->AddFontDefault(&cfg);
            }
            if (fileExists(cjk_ttc)) {
                ImFontConfig cjk_cfg;
                cjk_cfg.MergeMode = true;
                cjk_cfg.OversampleH = 2;
                cjk_cfg.OversampleV = 1;
                cjk_cfg.FontNo = 0;
                cjk_cfg.GlyphOffset = ImVec2(0.0f, cjk_y_offset);
#ifdef IMGUI_ENABLE_FREETYPE
                cjk_cfg.FontLoaderFlags = ImGuiFreeTypeLoaderFlags_LightHinting;
#endif
                const std::string cjk_utf8 = geosun::splat::core::path_to_utf8(cjk_ttc);
                io.Fonts->AddFontFromFileTTF(cjk_utf8.c_str(), size_px * cjk_size_scale, &cjk_cfg);
            }
        }
    } // namespace

    void beginFrame(const float dt_seconds) {
        g_frame_dt = std::clamp(dt_seconds, 1.0e-4f, 0.1f);
    }

    float smoothDamp(const float current, const float target, const float speed, const float dt_seconds) {
        const float alpha = 1.0f - std::exp(-std::max(0.01f, speed) * std::max(0.0f, dt_seconds));
        const float next = current + (target - current) * alpha;
        return std::abs(target - next) < 1.0e-4f ? target : next;
    }

    void applyGraphiteStyle() {
        ImGuiStyle& style = ImGui::GetStyle();
        style = ImGuiStyle();

        style.WindowPadding = ImVec2(12.0f, 10.0f);
        style.FramePadding = ImVec2(10.0f, 6.0f);
        style.CellPadding = ImVec2(7.0f, 5.0f);
        style.ItemSpacing = ImVec2(8.0f, 8.0f);
        style.ItemInnerSpacing = ImVec2(6.0f, 4.0f);
        style.IndentSpacing = 14.0f;
        style.ScrollbarSize = 8.0f;
        style.GrabMinSize = 12.0f;

        style.WindowRounding = 0.0f;
        style.ChildRounding = 6.0f;
        style.FrameRounding = 5.0f;
        style.PopupRounding = 6.0f;
        style.ScrollbarRounding = 5.0f;
        style.GrabRounding = 4.0f;
        style.TabRounding = 5.0f;

        style.WindowBorderSize = 0.0f;
        style.ChildBorderSize = 0.0f;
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
        c[ImGuiCol_FrameBgActive] = colors::kBgInteractiveHover;

        c[ImGuiCol_TitleBg] = colors::kBgSurface;
        c[ImGuiCol_TitleBgActive] = colors::kBgSurface;
        c[ImGuiCol_TitleBgCollapsed] = colors::kBgSurface;
        c[ImGuiCol_MenuBarBg] = colors::kBgSurface;

        c[ImGuiCol_ScrollbarBg] = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);
        c[ImGuiCol_ScrollbarGrab] = ImVec4(1.0f, 1.0f, 1.0f, 0.09f);
        c[ImGuiCol_ScrollbarGrabHovered] = ImVec4(1.0f, 1.0f, 1.0f, 0.22f);
        c[ImGuiCol_ScrollbarGrabActive] = colors::kAccent;

        c[ImGuiCol_CheckMark] = colors::kAccent;
        c[ImGuiCol_SliderGrab] = ImVec4(0.45f, 0.48f, 0.52f, 0.85f);
        c[ImGuiCol_SliderGrabActive] = colors::kAccent;

        c[ImGuiCol_Button] = colors::kBgInteractive;
        c[ImGuiCol_ButtonHovered] = colors::kBgInteractiveHover;
        c[ImGuiCol_ButtonActive] = ImVec4(0.22f, 0.24f, 0.27f, 1.0f);

        c[ImGuiCol_Header] = colors::kBgElevated;
        c[ImGuiCol_HeaderHovered] = colors::kBgInteractive;
        c[ImGuiCol_HeaderActive] = colors::kAccentMuted;

        c[ImGuiCol_Separator] = colors::kBorderSubtle;
        c[ImGuiCol_SeparatorHovered] = colors::kAccent;
        c[ImGuiCol_SeparatorActive] = colors::kAccent;

        c[ImGuiCol_ResizeGrip] = ImVec4(1.0f, 1.0f, 1.0f, 0.12f);
        c[ImGuiCol_ResizeGripHovered] = colors::kAccent;
        c[ImGuiCol_ResizeGripActive] = colors::kAccentHover;

        c[ImGuiCol_Tab] = colors::kBgSurface;
        c[ImGuiCol_TabHovered] = colors::kBgInteractive;
        c[ImGuiCol_TabSelected] = colors::kBgElevated;

        c[ImGuiCol_PlotLines] = colors::kAccent;
        c[ImGuiCol_PlotHistogram] = colors::kAccent;
        c[ImGuiCol_TextSelectedBg] = colors::kAccentMuted;
        c[ImGuiCol_NavHighlight] = colors::kAccentBorder;
        c[ImGuiCol_ModalWindowDimBg] = ImVec4(0.02f, 0.022f, 0.026f, 0.68f);

        ImPlotStyle& pstyle = ImPlot::GetStyle();
        pstyle.PlotPadding = ImVec2(4.0f, 6.0f);
        pstyle.LabelPadding = ImVec2(4.0f, 3.0f);
        pstyle.PlotMinSize = ImVec2(80.0f, 56.0f);
        pstyle.Colors[ImPlotCol_PlotBg] = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);
        pstyle.Colors[ImPlotCol_FrameBg] = ImVec4(0.0f, 0.0f, 0.0f, 0.0f);
        pstyle.Colors[ImPlotCol_PlotBorder] = colors::kBorderSubtle;
        pstyle.Colors[ImPlotCol_AxisGrid] = ImVec4(1.0f, 1.0f, 1.0f, 0.06f);
        pstyle.Colors[ImPlotCol_AxisText] = colors::kTextMuted;

        g_base_style = style;
        g_base_plot_style = pstyle;
        g_base_style_ready = true;
        g_applied_dpi = 0.0f;
    }

    Fonts loadFonts(const std::filesystem::path& exe_dir) {
        ImGuiIO& io = ImGui::GetIO();
        Fonts fonts{};

        auto fonts_dir = exe_dir / "assets" / "fonts";
        if (!fileExists(fonts_dir / "Inter-Regular.ttf")) {
            const auto fallback_dir = geosun::splat::core::getFontsDir();
            if (fileExists(fallback_dir / "Inter-Regular.ttf")) {
                fonts_dir = fallback_dir;
            }
        }
        const auto cjk_reg_sys = std::filesystem::path(L"C:/Windows/Fonts/msyh.ttc");
        const auto cjk_bold_sys = std::filesystem::path(L"C:/Windows/Fonts/msyhbd.ttc");
        const auto cjk_fallback = std::filesystem::path(L"C:/Windows/Fonts/simhei.ttf");
        const auto& cjk_reg = fileExists(cjk_reg_sys) ? cjk_reg_sys : cjk_fallback;
        const auto& cjk_bold = fileExists(cjk_bold_sys) ? cjk_bold_sys : cjk_reg;

        loadMergedUiFont(io, fonts_dir / "Inter-Regular.ttf", cjk_reg, kFontSizeBody, 1.06f, -0.55f, fonts.ui_regular);
        loadMergedUiFont(io, fonts_dir / "Inter-SemiBold.ttf", cjk_bold, kFontSizeBody, 1.06f, -0.55f, fonts.ui_semibold);
        loadMergedUiFont(io, fonts_dir / "JetBrainsMono-Regular.ttf", cjk_reg, kFontSizeMono, 1.0f, -0.50f, fonts.mono);

        g_fonts = fonts;
        io.FontDefault = fonts.ui_regular;
        return fonts;
    }

    void applyDpiScale(const float dpi_scale) {
        const float s = std::clamp(dpi_scale, 0.85f, 3.0f);
        if (!g_base_style_ready) {
            ImGui::GetStyle().FontScaleMain = s;
            return;
        }
        if (std::abs(s - g_applied_dpi) > 1e-3f) {
            ImGuiStyle& style = ImGui::GetStyle();
            style = g_base_style;
            style.ScaleAllSizes(s);
            style.FontScaleMain = s;

            ImPlotStyle& pstyle = ImPlot::GetStyle();
            pstyle = g_base_plot_style;
            pstyle.PlotPadding = ImVec2(g_base_plot_style.PlotPadding.x * s, g_base_plot_style.PlotPadding.y * s);
            pstyle.LabelPadding = ImVec2(g_base_plot_style.LabelPadding.x * s, g_base_plot_style.LabelPadding.y * s);
            pstyle.PlotMinSize = ImVec2(g_base_plot_style.PlotMinSize.x * s, g_base_plot_style.PlotMinSize.y * s);
            g_applied_dpi = s;
        }
    }

    void drawIcon(ImDrawList* dl, const IconType icon, const ImVec2 c, const float size, const ImU32 col) {
        if (!dl)
            return;
        const float r = size * 0.42f;
        const float t = std::max(1.35f, size * 0.105f);

        switch (icon) {
        case IconType::Folder: {
            const ImVec2 pts[6] = {
                {c.x - r, c.y - r * 0.68f},
                {c.x - r * 0.22f, c.y - r * 0.68f},
                {c.x - r * 0.04f, c.y - r * 0.42f},
                {c.x + r, c.y - r * 0.42f},
                {c.x + r, c.y + r * 0.72f},
                {c.x - r, c.y + r * 0.72f},
            };
            dl->AddPolyline(pts, 6, col, ImDrawFlags_Closed, t);
            break;
        }
        case IconType::File: {
            const ImVec2 p0(c.x - r * 0.72f, c.y - r * 0.88f);
            const ImVec2 p1(c.x + r * 0.72f, c.y + r * 0.88f);
            dl->AddRect(p0, p1, col, 2.0f, 0, t);
            dl->AddLine(ImVec2(c.x - r * 0.38f, c.y - r * 0.22f), ImVec2(c.x + r * 0.38f, c.y - r * 0.22f), col, t);
            dl->AddLine(ImVec2(c.x - r * 0.38f, c.y + r * 0.24f), ImVec2(c.x + r * 0.22f, c.y + r * 0.24f), col, t);
            break;
        }
        case IconType::Play: {
            dl->AddTriangleFilled(
                ImVec2(c.x - r * 0.52f, c.y - r * 0.76f),
                ImVec2(c.x + r * 0.82f, c.y),
                ImVec2(c.x - r * 0.52f, c.y + r * 0.76f),
                col);
            break;
        }
        case IconType::Pause: {
            const float w = r * 0.32f;
            dl->AddRectFilled(ImVec2(c.x - r * 0.60f, c.y - r * 0.70f), ImVec2(c.x - r * 0.60f + w, c.y + r * 0.70f), col, 1.5f);
            dl->AddRectFilled(ImVec2(c.x + r * 0.60f - w, c.y - r * 0.70f), ImVec2(c.x + r * 0.60f, c.y + r * 0.70f), col, 1.5f);
            break;
        }
        case IconType::Stop: {
            const float h = r * 0.68f;
            const float rnd = std::min(1.2f, size * 0.08f);
            dl->AddRectFilled(ImVec2(c.x - h, c.y - h), ImVec2(c.x + h, c.y + h), col, rnd);
            break;
        }
        case IconType::Reset: {
            dl->PathClear();
            dl->PathArcTo(c, r * 0.76f, -2.45f, 1.9f, 20);
            dl->PathStroke(col, 0, t);
            const ImVec2 tip(c.x - r * 0.62f, c.y - r * 0.50f);
            dl->AddTriangleFilled(
                tip,
                ImVec2(tip.x + r * 0.52f, tip.y - r * 0.08f),
                ImVec2(tip.x + r * 0.08f, tip.y + r * 0.48f),
                col);
            break;
        }
        case IconType::Camera: {
            dl->AddRect(ImVec2(c.x - r, c.y - r * 0.58f), ImVec2(c.x + r, c.y + r * 0.74f), col, 2.5f, 0, t);
            dl->AddCircle(ImVec2(c.x, c.y + r * 0.08f), r * 0.36f, col, 16, t);
            break;
        }
        case IconType::Prev: {
            dl->AddPolyline(
                std::array<ImVec2, 3>{
                    ImVec2(c.x + r * 0.32f, c.y - r * 0.68f),
                    ImVec2(c.x - r * 0.42f, c.y),
                    ImVec2(c.x + r * 0.32f, c.y + r * 0.68f),
                }
                    .data(),
                3, col, 0, t);
            break;
        }
        case IconType::Next: {
            dl->AddPolyline(
                std::array<ImVec2, 3>{
                    ImVec2(c.x - r * 0.32f, c.y - r * 0.68f),
                    ImVec2(c.x + r * 0.42f, c.y),
                    ImVec2(c.x - r * 0.32f, c.y + r * 0.68f),
                }
                    .data(),
                3, col, 0, t);
            break;
        }
        case IconType::Home: {
            const ImVec2 roof[3] = {
                {c.x - r * 0.90f, c.y - r * 0.02f},
                {c.x, c.y - r * 0.85f},
                {c.x + r * 0.90f, c.y - r * 0.02f},
            };
            dl->AddPolyline(roof, 3, col, 0, t);
            const ImVec2 body[4] = {
                {c.x - r * 0.62f, c.y + r * 0.08f},
                {c.x - r * 0.62f, c.y + r * 0.78f},
                {c.x + r * 0.62f, c.y + r * 0.78f},
                {c.x + r * 0.62f, c.y + r * 0.08f},
            };
            dl->AddPolyline(body, 4, col, 0, t);
            break;
        }
        case IconType::Export: {
            dl->AddLine(ImVec2(c.x, c.y - r * 0.82f), ImVec2(c.x, c.y + r * 0.32f), col, t);
            dl->AddPolyline(
                std::array<ImVec2, 3>{
                    ImVec2(c.x - r * 0.44f, c.y - r * 0.34f),
                    ImVec2(c.x, c.y - r * 0.82f),
                    ImVec2(c.x + r * 0.44f, c.y - r * 0.34f),
                }
                    .data(),
                3, col, 0, t);
            const ImVec2 tray[4] = {
                {c.x - r * 0.78f, c.y + r * 0.35f},
                {c.x - r * 0.78f, c.y + r * 0.76f},
                {c.x + r * 0.78f, c.y + r * 0.76f},
                {c.x + r * 0.78f, c.y + r * 0.35f},
            };
            dl->AddPolyline(tray, 4, col, 0, t);
            break;
        }
        case IconType::Check: {
            dl->AddPolyline(
                std::array<ImVec2, 3>{
                    ImVec2(c.x - r * 0.68f, c.y + r * 0.04f),
                    ImVec2(c.x - r * 0.14f, c.y + r * 0.58f),
                    ImVec2(c.x + r * 0.74f, c.y - r * 0.54f),
                }
                    .data(),
                3, col, 0, t);
            break;
        }
        case IconType::Terminal: {
            dl->AddRect(ImVec2(c.x - r, c.y - r * 0.74f), ImVec2(c.x + r, c.y + r * 0.74f), col, 2.5f, 0, t);
            dl->AddPolyline(
                std::array<ImVec2, 3>{
                    ImVec2(c.x - r * 0.54f, c.y - r * 0.28f),
                    ImVec2(c.x - r * 0.16f, c.y + r * 0.04f),
                    ImVec2(c.x - r * 0.54f, c.y + r * 0.36f),
                }
                    .data(),
                3, col, 0, t);
            dl->AddLine(ImVec2(c.x + r * 0.05f, c.y + r * 0.36f), ImVec2(c.x + r * 0.54f, c.y + r * 0.36f), col, t);
            break;
        }
        case IconType::SplitView:
        case IconType::CompareSplit: {
            dl->AddRect(ImVec2(c.x - r, c.y - r * 0.74f), ImVec2(c.x + r, c.y + r * 0.74f), col, 2.5f, 0, t);
            dl->AddLine(ImVec2(c.x, c.y - r * 0.74f), ImVec2(c.x, c.y + r * 0.74f), col, t);
            break;
        }
        case IconType::SidebarLeft: {
            dl->AddRect(ImVec2(c.x - r, c.y - r * 0.74f), ImVec2(c.x + r, c.y + r * 0.74f), col, 2.5f, 0, t);
            dl->AddLine(ImVec2(c.x - r * 0.32f, c.y - r * 0.74f), ImVec2(c.x - r * 0.32f, c.y + r * 0.74f), col, t);
            break;
        }
        case IconType::SidebarRight: {
            dl->AddRect(ImVec2(c.x - r, c.y - r * 0.74f), ImVec2(c.x + r, c.y + r * 0.74f), col, 2.5f, 0, t);
            dl->AddLine(ImVec2(c.x + r * 0.32f, c.y - r * 0.74f), ImVec2(c.x + r * 0.32f, c.y + r * 0.74f), col, t);
            break;
        }
        case IconType::Save: {
            const ImVec2 body[5] = {
                {c.x - r * 0.80f, c.y - r * 0.82f},
                {c.x + r * 0.42f, c.y - r * 0.82f},
                {c.x + r * 0.80f, c.y - r * 0.44f},
                {c.x + r * 0.80f, c.y + r * 0.82f},
                {c.x - r * 0.80f, c.y + r * 0.82f},
            };
            dl->AddPolyline(body, 5, col, ImDrawFlags_Closed, t);
            dl->AddRect(ImVec2(c.x - r * 0.44f, c.y - r * 0.82f), ImVec2(c.x + r * 0.24f, c.y - r * 0.26f), col, 0.0f, 0, t * 0.9f);
            dl->AddRect(ImVec2(c.x - r * 0.46f, c.y + r * 0.14f), ImVec2(c.x + r * 0.46f, c.y + r * 0.82f), col, 0.0f, 0, t * 0.9f);
            break;
        }
        case IconType::Search: {
            dl->AddCircle(ImVec2(c.x - r * 0.18f, c.y - r * 0.18f), r * 0.54f, col, 16, t);
            dl->AddLine(ImVec2(c.x + r * 0.22f, c.y + r * 0.22f), ImVec2(c.x + r * 0.78f, c.y + r * 0.78f), col, t);
            break;
        }
        case IconType::Eye: {
            dl->AddEllipse(c, ImVec2(r, r * 0.56f), col, 0.0f, 18, t);
            dl->AddCircleFilled(c, r * 0.25f, col, 12);
            break;
        }
        case IconType::WinMinimize: {
            const float wt = std::max(1.2f, size * 0.08f);
            dl->AddLine(ImVec2(c.x - r * 0.65f, c.y + r * 0.1f), ImVec2(c.x + r * 0.65f, c.y + r * 0.1f), col, wt);
            break;
        }
        case IconType::WinMaximize: {
            const float wt = std::max(1.2f, size * 0.08f);
            dl->AddRect(ImVec2(c.x - r * 0.58f, c.y - r * 0.58f), ImVec2(c.x + r * 0.58f, c.y + r * 0.58f), col, 0.0f, 0, wt);
            break;
        }
        case IconType::WinRestore: {
            const float wt = std::max(1.2f, size * 0.08f);
            const float d = r * 0.24f;
            dl->AddRect(ImVec2(c.x - r * 0.62f, c.y - r * 0.34f), ImVec2(c.x + r * 0.34f, c.y + r * 0.62f), col, 0.0f, 0, wt);
            dl->AddPolyline(
                std::array<ImVec2, 3>{
                    ImVec2(c.x - r * 0.34f, c.y - r * 0.34f),
                    ImVec2(c.x - r * 0.34f, c.y - r * 0.34f - d),
                    ImVec2(c.x + r * 0.62f, c.y - r * 0.34f - d),
                }
                    .data(),
                3, col, 0, wt);
            dl->AddPolyline(
                std::array<ImVec2, 2>{
                    ImVec2(c.x + r * 0.62f, c.y - r * 0.34f - d),
                    ImVec2(c.x + r * 0.62f, c.y + r * 0.34f),
                }
                    .data(),
                2, col, 0, wt);
            dl->AddLine(ImVec2(c.x + r * 0.34f, c.y + r * 0.34f), ImVec2(c.x + r * 0.62f, c.y + r * 0.34f), col, wt);
            break;
        }
        case IconType::WinClose: {
            const float wt = std::max(1.3f, size * 0.085f);
            dl->AddLine(ImVec2(c.x - r * 0.56f, c.y - r * 0.56f), ImVec2(c.x + r * 0.56f, c.y + r * 0.56f), col, wt);
            dl->AddLine(ImVec2(c.x - r * 0.56f, c.y + r * 0.56f), ImVec2(c.x + r * 0.56f, c.y - r * 0.56f), col, wt);
            break;
        }
        case IconType::ChevronDown: {
            dl->AddPolyline(
                std::array<ImVec2, 3>{
                    ImVec2(c.x - r * 0.55f, c.y - r * 0.25f),
                    ImVec2(c.x, c.y + r * 0.32f),
                    ImVec2(c.x + r * 0.55f, c.y - r * 0.25f),
                }
                    .data(),
                3, col, 0, t);
            break;
        }
        case IconType::ChevronRight: {
            dl->AddPolyline(
                std::array<ImVec2, 3>{
                    ImVec2(c.x - r * 0.25f, c.y - r * 0.55f),
                    ImVec2(c.x + r * 0.32f, c.y),
                    ImVec2(c.x - r * 0.25f, c.y + r * 0.55f),
                }
                    .data(),
                3, col, 0, t);
            break;
        }
        case IconType::Sliders: {
            for (int row = -1; row <= 1; ++row) {
                const float y = c.y + static_cast<float>(row) * r * 0.56f;
                dl->AddLine(ImVec2(c.x - r * 0.85f, y), ImVec2(c.x + r * 0.85f, y), col, t);
                const float kx = c.x + (row == 0 ? r * 0.35f : -r * 0.32f);
                dl->AddCircleFilled(ImVec2(kx, y), r * 0.21f, col, 10);
            }
            break;
        }
        case IconType::Layers: {
            const float dx = r * 0.88f;
            const float dy = r * 0.34f;
            const ImVec2 top[4] = {
                {c.x, c.y - r * 0.82f},
                {c.x + dx, c.y - r * 0.34f},
                {c.x, c.y + r * 0.14f},
                {c.x - dx, c.y - r * 0.34f},
            };
            dl->AddPolyline(top, 4, col, ImDrawFlags_Closed, t);
            dl->AddPolyline(
                std::array<ImVec2, 3>{
                    ImVec2(c.x - dx, c.y + dy * 0.3f),
                    ImVec2(c.x, c.y + dy * 0.3f + r * 0.48f),
                    ImVec2(c.x + dx, c.y + dy * 0.3f),
                }
                    .data(),
                3, col, 0, t);
            dl->AddPolyline(
                std::array<ImVec2, 3>{
                    ImVec2(c.x - dx, c.y + dy * 1.4f),
                    ImVec2(c.x, c.y + dy * 1.4f + r * 0.48f),
                    ImVec2(c.x + dx, c.y + dy * 1.4f),
                }
                    .data(),
                3, col, 0, t);
            break;
        }
        case IconType::Box: {
            const float dx = r * 0.78f;
            const float dy = r * 0.42f;
            const ImVec2 top(c.x, c.y - r * 0.88f);
            const ImVec2 mid(c.x, c.y);
            const ImVec2 bot(c.x, c.y + r * 0.88f);
            const ImVec2 tl(c.x - dx, c.y - dy);
            const ImVec2 tr(c.x + dx, c.y - dy);
            const ImVec2 bl(c.x - dx, c.y + dy);
            const ImVec2 br(c.x + dx, c.y + dy);
            const ImVec2 ring[6] = {top, tr, br, bot, bl, tl};
            dl->AddPolyline(ring, 6, col, ImDrawFlags_Closed, t);
            dl->AddLine(tl, mid, col, t);
            dl->AddLine(tr, mid, col, t);
            dl->AddLine(mid, bot, col, t);
            break;
        }
        case IconType::Copy: {
            dl->AddRect(ImVec2(c.x - r * 0.28f, c.y - r * 0.75f), ImVec2(c.x + r * 0.78f, c.y + r * 0.42f), col, 2.0f, 0, t);
            const ImVec2 back[4] = {
                {c.x - r * 0.28f, c.y - r * 0.42f},
                {c.x - r * 0.74f, c.y - r * 0.42f},
                {c.x - r * 0.74f, c.y + r * 0.78f},
                {c.x + r * 0.34f, c.y + r * 0.78f},
            };
            dl->AddPolyline(back, 4, col, 0, t);
            dl->AddLine(ImVec2(c.x + r * 0.34f, c.y + r * 0.78f), ImVec2(c.x + r * 0.34f, c.y + r * 0.42f), col, t);
            break;
        }
        case IconType::Trash: {
            dl->AddLine(ImVec2(c.x - r * 0.78f, c.y - r * 0.48f), ImVec2(c.x + r * 0.78f, c.y - r * 0.48f), col, t);
            dl->AddRect(ImVec2(c.x - r * 0.32f, c.y - r * 0.80f), ImVec2(c.x + r * 0.32f, c.y - r * 0.48f), col, 1.0f, 0, t);
            dl->AddRect(ImVec2(c.x - r * 0.58f, c.y - r * 0.48f), ImVec2(c.x + r * 0.58f, c.y + r * 0.80f), col, 2.0f, 0, t);
            dl->AddLine(ImVec2(c.x - r * 0.20f, c.y - r * 0.16f), ImVec2(c.x - r * 0.20f, c.y + r * 0.48f), col, t);
            dl->AddLine(ImVec2(c.x + r * 0.20f, c.y - r * 0.16f), ImVec2(c.x + r * 0.20f, c.y + r * 0.48f), col, t);
            break;
        }
        case IconType::Keyboard: {
            dl->AddRect(ImVec2(c.x - r, c.y - r * 0.62f), ImVec2(c.x + r, c.y + r * 0.62f), col, 2.5f, 0, t);
            dl->AddLine(ImVec2(c.x - r * 0.55f, c.y - r * 0.18f), ImVec2(c.x + r * 0.55f, c.y - r * 0.18f), col, t);
            dl->AddLine(ImVec2(c.x - r * 0.40f, c.y + r * 0.24f), ImVec2(c.x + r * 0.40f, c.y + r * 0.24f), col, t);
            break;
        }
        case IconType::CompareGrid: {
            const float g = r * 0.18f;
            dl->AddRect(ImVec2(c.x - r * 0.85f, c.y - r * 0.85f), ImVec2(c.x - g, c.y - g), col, 1.5f, 0, t);
            dl->AddRect(ImVec2(c.x + g, c.y - r * 0.85f), ImVec2(c.x + r * 0.85f, c.y - g), col, 1.5f, 0, t);
            dl->AddRect(ImVec2(c.x - r * 0.85f, c.y + g), ImVec2(c.x - g, c.y + r * 0.85f), col, 1.5f, 0, t);
            dl->AddRect(ImVec2(c.x + g, c.y + g), ImVec2(c.x + r * 0.85f, c.y + r * 0.85f), col, 1.5f, 0, t);
            break;
        }
        case IconType::CompareBlend: {
            dl->AddCircle(ImVec2(c.x - r * 0.30f, c.y), r * 0.58f, col, 16, t);
            dl->AddCircle(ImVec2(c.x + r * 0.30f, c.y), r * 0.58f, col, 16, t);
            break;
        }
        case IconType::Info: {
            dl->AddCircle(c, r * 0.88f, col, 20, t);
            dl->AddCircleFilled(ImVec2(c.x, c.y - r * 0.36f), t * 0.6f, col, 8);
            dl->AddLine(ImVec2(c.x, c.y - r * 0.08f), ImVec2(c.x, c.y + r * 0.44f), col, t);
            break;
        }
        case IconType::Close: {
            dl->AddLine(ImVec2(c.x - r * 0.58f, c.y - r * 0.58f), ImVec2(c.x + r * 0.58f, c.y + r * 0.58f), col, t);
            dl->AddLine(ImVec2(c.x - r * 0.58f, c.y + r * 0.58f), ImVec2(c.x + r * 0.58f, c.y - r * 0.58f), col, t);
            break;
        }
        case IconType::Locate: {
            dl->AddCircle(c, r * 0.58f, col, 20, t);
            dl->AddCircleFilled(c, r * 0.16f, col, 10);
            dl->AddLine(ImVec2(c.x - r * 0.92f, c.y), ImVec2(c.x - r * 0.40f, c.y), col, t);
            dl->AddLine(ImVec2(c.x + r * 0.40f, c.y), ImVec2(c.x + r * 0.92f, c.y), col, t);
            dl->AddLine(ImVec2(c.x, c.y - r * 0.92f), ImVec2(c.x, c.y - r * 0.40f), col, t);
            dl->AddLine(ImVec2(c.x, c.y + r * 0.40f), ImVec2(c.x, c.y + r * 0.92f), col, t);
            break;
        }
        case IconType::Sun: {
            dl->AddCircle(c, r * 0.42f, col, 16, t);
            for (int k = 0; k < 8; ++k) {
                const float a = static_cast<float>(k) * 0.78539816f;
                const float ca = std::cos(a);
                const float sa = std::sin(a);
                dl->AddLine(ImVec2(c.x + ca * r * 0.64f, c.y + sa * r * 0.64f),
                            ImVec2(c.x + ca * r * 0.92f, c.y + sa * r * 0.92f), col, t);
            }
            break;
        }
        case IconType::Sparkles: {
            dl->AddCircleFilled(ImVec2(c.x - r * 0.46f, c.y - r * 0.36f), r * 0.22f, col, 10);
            dl->AddCircleFilled(ImVec2(c.x + r * 0.46f, c.y - r * 0.26f), r * 0.28f, col, 12);
            dl->AddCircleFilled(ImVec2(c.x - r * 0.02f, c.y + r * 0.46f), r * 0.32f, col, 12);
            break;
        }
        case IconType::Chart: {
            const ImVec2 pts[4] = {
                {c.x - r * 0.85f, c.y + r * 0.55f},
                {c.x - r * 0.25f, c.y - r * 0.12f},
                {c.x + r * 0.22f, c.y + r * 0.22f},
                {c.x + r * 0.85f, c.y - r * 0.62f},
            };
            dl->AddPolyline(pts, 4, col, 0, t);
            break;
        }
        case IconType::Shield: {
            const ImVec2 hex[6] = {
                {c.x, c.y - r * 0.90f},
                {c.x + r * 0.80f, c.y - r * 0.45f},
                {c.x + r * 0.80f, c.y + r * 0.45f},
                {c.x, c.y + r * 0.90f},
                {c.x - r * 0.80f, c.y + r * 0.45f},
                {c.x - r * 0.80f, c.y - r * 0.45f},
            };
            dl->AddPolyline(hex, 6, col, ImDrawFlags_Closed, t);
            dl->AddLine(ImVec2(c.x, c.y), ImVec2(c.x, c.y + r * 0.88f), col, t);
            break;
        }
        case IconType::Command: {
            const float d = r * 0.34f;
            const float cr = r * 0.26f;
            dl->AddRect(ImVec2(c.x - d, c.y - d), ImVec2(c.x + d, c.y + d), col, 0.0f, 0, t);
            dl->AddCircle(ImVec2(c.x - d - cr * 0.6f, c.y - d - cr * 0.6f), cr, col, 12, t);
            dl->AddCircle(ImVec2(c.x + d + cr * 0.6f, c.y - d - cr * 0.6f), cr, col, 12, t);
            dl->AddCircle(ImVec2(c.x - d - cr * 0.6f, c.y + d + cr * 0.6f), cr, col, 12, t);
            dl->AddCircle(ImVec2(c.x + d + cr * 0.6f, c.y + d + cr * 0.6f), cr, col, 12, t);
            break;
        }
        case IconType::Zen: {
            const float arm = r * 0.42f;
            dl->AddLine(ImVec2(c.x - r * 0.82f, c.y - r * 0.82f), ImVec2(c.x - r * 0.82f + arm, c.y - r * 0.82f), col, t);
            dl->AddLine(ImVec2(c.x - r * 0.82f, c.y - r * 0.82f), ImVec2(c.x - r * 0.82f, c.y - r * 0.82f + arm), col, t);
            dl->AddLine(ImVec2(c.x + r * 0.82f, c.y - r * 0.82f), ImVec2(c.x + r * 0.82f - arm, c.y - r * 0.82f), col, t);
            dl->AddLine(ImVec2(c.x + r * 0.82f, c.y - r * 0.82f), ImVec2(c.x + r * 0.82f, c.y - r * 0.82f + arm), col, t);
            dl->AddLine(ImVec2(c.x - r * 0.82f, c.y + r * 0.82f), ImVec2(c.x - r * 0.82f + arm, c.y + r * 0.82f), col, t);
            dl->AddLine(ImVec2(c.x - r * 0.82f, c.y + r * 0.82f), ImVec2(c.x - r * 0.82f, c.y + r * 0.82f - arm), col, t);
            dl->AddLine(ImVec2(c.x + r * 0.82f, c.y + r * 0.82f), ImVec2(c.x + r * 0.82f - arm, c.y + r * 0.82f), col, t);
            dl->AddLine(ImVec2(c.x + r * 0.82f, c.y + r * 0.82f), ImVec2(c.x + r * 0.82f, c.y + r * 0.82f - arm), col, t);
            break;
        }
        case IconType::Cpu: {
            const float b = r * 0.55f;
            dl->AddRect(ImVec2(c.x - b, c.y - b), ImVec2(c.x + b, c.y + b), col, 2.0f, 0, t);
            dl->AddRectFilled(ImVec2(c.x - b * 0.38f, c.y - b * 0.38f), ImVec2(c.x + b * 0.38f, c.y + b * 0.38f), col, 1.0f);
            dl->AddLine(ImVec2(c.x - b * 0.4f, c.y - r * 0.88f), ImVec2(c.x - b * 0.4f, c.y - b), col, t);
            dl->AddLine(ImVec2(c.x + b * 0.4f, c.y - r * 0.88f), ImVec2(c.x + b * 0.4f, c.y - b), col, t);
            dl->AddLine(ImVec2(c.x - b * 0.4f, c.y + b), ImVec2(c.x - b * 0.4f, c.y + r * 0.88f), col, t);
            dl->AddLine(ImVec2(c.x + b * 0.4f, c.y + b), ImVec2(c.x + b * 0.4f, c.y + r * 0.88f), col, t);
            dl->AddLine(ImVec2(c.x - r * 0.88f, c.y), ImVec2(c.x - b, c.y), col, t);
            dl->AddLine(ImVec2(c.x + b, c.y), ImVec2(c.x + r * 0.88f, c.y), col, t);
            break;
        }
        }
    }

    void drawBrandLogo(ImDrawList* dl, const ImVec2 c, const float size) {
        if (!dl)
            return;
        const float r = size * 0.46f;
        const float t = std::max(1.5f, size * 0.088f);
        const ImVec2 hex[6] = {
            {c.x, c.y - r},
            {c.x + r * 0.866f, c.y - r * 0.5f},
            {c.x + r * 0.866f, c.y + r * 0.5f},
            {c.x, c.y + r},
            {c.x - r * 0.866f, c.y + r * 0.5f},
            {c.x - r * 0.866f, c.y - r * 0.5f},
        };
        dl->AddConvexPolyFilled(hex, 6, colors::u32(colors::kAccentMuted));
        dl->AddPolyline(hex, 6, colors::u32(colors::kAccent), ImDrawFlags_Closed, t);
        dl->AddCircleFilled(c, r * 0.28f, colors::u32(colors::kTextPrimary), 16);
    }

    void drawFloatingShadow(ImDrawList* dl, const ImVec2 rmin, const ImVec2 rmax, const float rounding, const float dpi_scale) {
        if (!dl)
            return;
        const float style_alpha = std::clamp(ImGui::GetStyle().Alpha, 0.0f, 1.0f);
        for (int i = 3; i >= 1; --i) {
            const float spread = static_cast<float>(i) * 2.5f * dpi_scale;
            const int alpha = static_cast<int>(std::lround((30 - i * 7) * style_alpha));
            if (alpha <= 0)
                continue;
            dl->AddRectFilled(
                ImVec2(rmin.x - spread * 0.5f, rmin.y - spread * 0.25f + static_cast<float>(i) * 1.5f * dpi_scale),
                ImVec2(rmax.x + spread * 0.5f, rmax.y + spread * 0.85f + static_cast<float>(i) * 1.5f * dpi_scale),
                IM_COL32(0, 0, 0, alpha),
                rounding + spread * 0.4f);
        }
        dl->AddRect(rmin, rmax, ImGui::GetColorU32(colors::kBorderStrong), rounding, 0, 1.0f);
        if (rmax.x - rmin.x > rounding * 2.0f + 4.0f) {
            dl->AddLine(
                ImVec2(rmin.x + rounding, rmin.y + 1.0f),
                ImVec2(rmax.x - rounding, rmin.y + 1.0f),
                ImGui::GetColorU32(colors::kHighlightTop), 1.0f);
        }
    }

    void drawSpinner(ImDrawList* dl, const ImVec2 c, const float radius, const float thickness, const double time_sec, const ImU32 col) {
        if (!dl)
            return;
        const float start_ang = static_cast<float>(std::fmod(time_sec * 4.2, 6.2831853));
        const float arc_len = 4.3f;
        dl->AddCircle(c, radius, IM_COL32(255, 255, 255, 22), 32, thickness);
        dl->PathClear();
        dl->PathArcTo(c, radius, start_ang, start_ang + arc_len, 28);
        dl->PathStroke(col, 0, thickness);
    }

    ModalScope::ModalScope(
        const char* popup_id,
        bool* p_open,
        const float preferred_width,
        const float dpi_scale,
        const ImGuiWindowFlags extra_flags) {
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        const float dpi = std::max(0.85f, dpi_scale);
        const float max_w = std::max(320.0f * dpi, vp->Size.x * 0.90f);
        const float target_w = std::min(preferred_width * dpi, max_w);
        const float max_h = std::max(260.0f * dpi, vp->Size.y * 0.88f);

        ImGui::SetNextWindowPos(vp->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
        ImGui::SetNextWindowSizeConstraints(ImVec2(target_w, 0.0f), ImVec2(target_w, max_h));

        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(22.0f * dpi, 18.0f * dpi));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 10.0f * dpi);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(10.0f * dpi, 9.0f * dpi));
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(10.0f * dpi, 6.0f * dpi));
        ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(8.0f * dpi, 6.0f * dpi));

        ImGui::PushStyleColor(ImGuiCol_WindowBg, colors::kBgElevated);
        ImGui::PushStyleColor(ImGuiCol_PopupBg, colors::kBgElevated);
        ImGui::PushStyleColor(ImGuiCol_TitleBg, colors::kBgSurface);
        ImGui::PushStyleColor(ImGuiCol_TitleBgActive, colors::kBgSurface);
        ImGui::PushStyleColor(ImGuiCol_Border, colors::kBorderStrong);

        const ImGuiWindowFlags flags =
            ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
            ImGuiWindowFlags_NoCollapse | extra_flags;
        open_ = ImGui::BeginPopupModal(popup_id, p_open, flags);
        if (open_) {
            const ImVec2 wmin = ImGui::GetWindowPos();
            const ImVec2 wmax(wmin.x + ImGui::GetWindowWidth(), wmin.y + ImGui::GetWindowHeight());
            const float r = 10.0f * dpi;
            if (wmax.x - wmin.x > r * 2.0f + 4.0f) {
                ImGui::GetWindowDrawList()->AddLine(
                    ImVec2(wmin.x + r, wmin.y + 1.0f),
                    ImVec2(wmax.x - r, wmin.y + 1.0f),
                    colors::u32(colors::kHighlightTop), 1.0f);
            }
        }
    }

    ModalScope::~ModalScope() {
        if (open_) {
            ImGui::EndPopup();
        }
        ImGui::PopStyleColor(5);
        ImGui::PopStyleVar(6);
    }

    PopupScope::PopupScope(const char* popup_id, const float dpi_scale, const ImGuiWindowFlags flags) {
        const float dpi = std::max(0.85f, dpi_scale);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12.0f * dpi, 10.0f * dpi));
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8.0f * dpi, 7.0f * dpi));
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(10.0f * dpi, 6.0f * dpi));
        ImGui::PushStyleVar(ImGuiStyleVar_PopupRounding, 8.0f * dpi);
        ImGui::PushStyleVar(ImGuiStyleVar_PopupBorderSize, 1.0f);

        ImGui::PushStyleColor(ImGuiCol_PopupBg, colors::kBgElevated);
        ImGui::PushStyleColor(ImGuiCol_Border, colors::kBorderStrong);

        open_ = ImGui::BeginPopup(popup_id, flags);
        if (open_) {
            const ImVec2 wmin = ImGui::GetWindowPos();
            const ImVec2 wmax(wmin.x + ImGui::GetWindowWidth(), wmin.y + ImGui::GetWindowHeight());
            const float r = 8.0f * dpi;
            if (wmax.x - wmin.x > r * 2.0f + 4.0f) {
                ImGui::GetWindowDrawList()->AddLine(
                    ImVec2(wmin.x + r, wmin.y + 1.0f),
                    ImVec2(wmax.x - r, wmin.y + 1.0f),
                    colors::u32(colors::kHighlightTop), 1.0f);
            }
        }
    }

    PopupScope::~PopupScope() {
        if (open_) {
            ImGui::EndPopup();
        }
        ImGui::PopStyleColor(2);
        ImGui::PopStyleVar(5);
    }

    void pushPrimaryButtonColors() {
        ImGui::PushStyleColor(ImGuiCol_Button, colors::kAccent);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, colors::kAccentHover);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, colors::kAccentActive);
        ImGui::PushStyleColor(ImGuiCol_Text, colors::kAccentFg);
    }

    void pushRestrainedCtaColors() {
        ImGui::PushStyleColor(ImGuiCol_Button, colors::kBgInteractive);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, colors::kBgInteractiveHover);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, colors::kBgSegmentActive);
        ImGui::PushStyleColor(ImGuiCol_Border, colors::kAccentBorder);
        ImGui::PushStyleColor(ImGuiCol_Text, colors::kTextPrimary);
        ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
    }

    void pushDangerButtonColors() {
        ImGui::PushStyleColor(ImGuiCol_Button, colors::kDanger);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, colors::kDangerHover);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, colors::kDangerActive);
        ImGui::PushStyleColor(ImGuiCol_Text, colors::kTextPrimary);
    }

    void popButtonColors() {
        ImGui::PopStyleColor(4);
    }

    void popRestrainedCtaColors() {
        ImGui::PopStyleVar(1);
        ImGui::PopStyleColor(5);
    }

    bool iconButton(const char* id, const IconType icon, const char* tooltip, const bool active, const float size) {
        const float sz = size > 0.0f ? size : ImGui::GetFrameHeight();
        if (active) {
            ImGui::PushStyleColor(ImGuiCol_Button, colors::kAccentMuted);
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, colors::kAccent);
            ImGui::PushStyleColor(ImGuiCol_Border, colors::kAccentBorder);
            ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
        }
        const bool clicked = ImGui::Button(id, ImVec2(sz, sz));
        if (ImGui::IsItemHovered())
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        const ImVec2 rmin = ImGui::GetItemRectMin();
        const ImVec2 rmax = ImGui::GetItemRectMax();
        const ImVec2 center((rmin.x + rmax.x) * 0.5f, (rmin.y + rmax.y) * 0.5f);
        const ImU32 col = colors::u32(active ? colors::kTextPrimary : colors::kTextSecondary);
        drawIcon(ImGui::GetWindowDrawList(), icon, center, sz * 0.58f, col);
        if (active) {
            ImGui::PopStyleVar();
            ImGui::PopStyleColor(3);
        }
        if (tooltip && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
            ImGui::SetTooltip("%s", tooltip);
        return clicked;
    }

    bool ghostIconButton(const char* id, const IconType icon, const char* tooltip, const bool active, const float size) {
        const float sz = size > 0.0f ? size : ImGui::GetFrameHeight();
        ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
        ImGui::PushStyleColor(ImGuiCol_Button, active ? colors::kAccentMuted : ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, colors::kBgInteractive);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, colors::kBgInteractiveHover);
        const bool clicked = ImGui::Button(id, ImVec2(sz, sz));
        const bool hovered = ImGui::IsItemHovered();
        if (hovered)
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        const ImVec2 rmin = ImGui::GetItemRectMin();
        const ImVec2 rmax = ImGui::GetItemRectMax();
        const ImVec2 center((rmin.x + rmax.x) * 0.5f, (rmin.y + rmax.y) * 0.5f);
        const ImU32 col = ImGui::GetColorU32(active ? colors::kAccent : (hovered ? colors::kTextPrimary : colors::kTextSecondary));
        drawIcon(ImGui::GetWindowDrawList(), icon, center, sz * 0.58f, col);
        ImGui::PopStyleColor(3);
        ImGui::PopStyleVar();
        if (tooltip && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
            ImGui::SetTooltip("%s", tooltip);
        return clicked;
    }

    float iconTextButtonWidth(const char* label, const float height) {
        const ImGuiStyle& style = ImGui::GetStyle();
        const char* text_end = ImGui::FindRenderedTextEnd(label);
        const float h = height > 0.0f ? height : ImGui::GetFrameHeight();
        const float pad_x = height > 0.0f ? std::min(style.FramePadding.x, height * 0.38f) : style.FramePadding.x;
        const float icon_sz = h * 0.54f;
        const float gap = style.ItemInnerSpacing.x;
        const ImVec2 text_sz = ImGui::CalcTextSize(label, text_end);
        return pad_x * 2.0f + icon_sz + (text_sz.x > 0.0f ? (gap + text_sz.x) : 0.0f);
    }

    bool iconTextButton(const char* label, const IconType icon, const ImVec2& size) {
        const ImGuiStyle& style = ImGui::GetStyle();
        const char* text_end = ImGui::FindRenderedTextEnd(label);
        const float h = size.y > 0.0f ? size.y : ImGui::GetFrameHeight();
        const float pad_x = size.y > 0.0f ? std::min(style.FramePadding.x, size.y * 0.38f) : style.FramePadding.x;
        const float icon_sz = h * 0.54f;
        const float gap = style.ItemInnerSpacing.x;
        const ImVec2 text_sz = ImGui::CalcTextSize(label, text_end);
        const float natural_w = pad_x * 2.0f + icon_sz + (text_sz.x > 0.0f ? (gap + text_sz.x) : 0.0f);
        const float w = size.x > 0.0f ? size.x : natural_w;

        std::string btn_id;
        if (const char* hash = std::strstr(label, "##")) {
            btn_id = hash;
        } else {
            btn_id = std::string("##itb_") + label;
        }

        const bool clicked = ImGui::Button(btn_id.c_str(), ImVec2(w, h));
        if (ImGui::IsItemHovered())
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        const ImVec2 rmin = ImGui::GetItemRectMin();
        const ImVec2 rmax = ImGui::GetItemRectMax();
        const float cy = (rmin.y + rmax.y) * 0.5f;
        const float content_w = icon_sz + (text_sz.x > 0.0f ? (gap + text_sz.x) : 0.0f);
        const float start_x = rmin.x + std::max(pad_x, (rmax.x - rmin.x - content_w) * 0.5f);
        const ImU32 col = ImGui::GetColorU32(ImGuiCol_Text);

        ImDrawList* dl = ImGui::GetWindowDrawList();
        drawIcon(dl, icon, ImVec2(start_x + icon_sz * 0.5f, cy), icon_sz, col);
        if (text_sz.x > 0.0f) {
            dl->AddText(ImVec2(start_x + icon_sz + gap, std::floor(cy - text_sz.y * 0.5f + 0.5f)), col, label, text_end);
        }
        return clicked;
    }

    bool ghostIconTextButton(const char* label, const IconType icon, const ImVec2& size, const bool active) {
        ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
        ImGui::PushStyleColor(ImGuiCol_Button, active ? colors::kBgInteractive : ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, colors::kBgInteractive);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, colors::kBgInteractiveHover);
        ImGui::PushStyleColor(ImGuiCol_Text, active ? colors::kTextPrimary : ImVec4(0.84f, 0.87f, 0.91f, 1.0f));
        const bool clicked = iconTextButton(label, icon, size);
        ImGui::PopStyleColor(4);
        ImGui::PopStyleVar();
        return clicked;
    }

    float ghostDropdownButtonWidth(const char* label, const float height) {
        const ImGuiStyle& style = ImGui::GetStyle();
        const char* text_end = ImGui::FindRenderedTextEnd(label);
        const float h = height > 0.0f ? height : ImGui::GetFrameHeight();
        const float pad_x = height > 0.0f ? std::min(style.FramePadding.x, height * 0.38f) : style.FramePadding.x;
        const float icon_sz = h * 0.54f;
        const float chev_sz = h * 0.42f;
        const float gap = style.ItemInnerSpacing.x;
        const ImVec2 text_sz = ImGui::CalcTextSize(label, text_end);
        return pad_x * 2.0f + icon_sz + gap + text_sz.x + gap * 0.75f + chev_sz;
    }

    bool ghostDropdownButton(const char* label, const IconType icon, const bool active, const ImVec2& size) {
        const ImGuiStyle& style = ImGui::GetStyle();
        const char* text_end = ImGui::FindRenderedTextEnd(label);
        const float h = size.y > 0.0f ? size.y : ImGui::GetFrameHeight();
        const float pad_x = size.y > 0.0f ? std::min(style.FramePadding.x, size.y * 0.38f) : style.FramePadding.x;
        const float icon_sz = h * 0.54f;
        const float chev_sz = h * 0.42f;
        const float gap = style.ItemInnerSpacing.x;
        const ImVec2 text_sz = ImGui::CalcTextSize(label, text_end);
        const float natural_w = pad_x * 2.0f + icon_sz + gap + text_sz.x + gap * 0.75f + chev_sz;
        const float w = size.x > 0.0f ? size.x : natural_w;

        std::string btn_id;
        if (const char* hash = std::strstr(label, "##")) {
            btn_id = hash;
        } else {
            btn_id = std::string("##gdb_") + label;
        }

        ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
        ImGui::PushStyleColor(ImGuiCol_Button, active ? colors::kBgInteractive : ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, colors::kBgInteractive);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, colors::kBgInteractiveHover);
        ImGui::PushStyleColor(ImGuiCol_Text, active ? colors::kTextPrimary : ImVec4(0.84f, 0.87f, 0.91f, 1.0f));
        const bool clicked = ImGui::Button(btn_id.c_str(), ImVec2(w, h));
        const bool hovered = ImGui::IsItemHovered();
        if (hovered)
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        const ImVec2 rmin = ImGui::GetItemRectMin();
        const ImVec2 rmax = ImGui::GetItemRectMax();
        const float cy = (rmin.y + rmax.y) * 0.5f;
        const float content_w = icon_sz + gap + text_sz.x + gap * 0.75f + chev_sz;
        const float start_x = rmin.x + std::max(pad_x, (rmax.x - rmin.x - content_w) * 0.5f);
        const ImU32 col = ImGui::GetColorU32(ImGuiCol_Text);
        const ImU32 chev_col = ImGui::GetColorU32((active || hovered) ? colors::kTextPrimary : colors::kTextSecondary);

        ImDrawList* dl = ImGui::GetWindowDrawList();
        drawIcon(dl, icon, ImVec2(start_x + icon_sz * 0.5f, cy), icon_sz, col);
        if (text_sz.x > 0.0f) {
            dl->AddText(ImVec2(start_x + icon_sz + gap, std::floor(cy - text_sz.y * 0.5f + 0.5f)), col, label, text_end);
        }
        drawIcon(dl, IconType::ChevronDown,
                 ImVec2(start_x + icon_sz + gap + text_sz.x + gap * 0.75f + chev_sz * 0.5f, cy),
                 chev_sz, chev_col);

        ImGui::PopStyleColor(4);
        ImGui::PopStyleVar();
        return clicked;
    }

    bool windowControlButton(
        const char* id, const IconType icon, const char* tooltip,
        const float width, const float height, const bool is_close) {
        ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered,
                              is_close ? ImVec4(0.84f, 0.17f, 0.20f, 1.0f) : ImVec4(1.0f, 1.0f, 1.0f, 0.08f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive,
                              is_close ? ImVec4(0.68f, 0.13f, 0.16f, 1.0f) : ImVec4(1.0f, 1.0f, 1.0f, 0.14f));
        const bool clicked = ImGui::Button(id, ImVec2(width, height));
        const bool hovered = ImGui::IsItemHovered();
        const ImVec2 rmin = ImGui::GetItemRectMin();
        const ImVec2 rmax = ImGui::GetItemRectMax();
        const ImVec2 center((rmin.x + rmax.x) * 0.5f, (rmin.y + rmax.y) * 0.5f);
        const ImU32 col = colors::u32((is_close && hovered) ? ImVec4(1.0f, 1.0f, 1.0f, 1.0f)
                                                            : (hovered ? colors::kTextPrimary : colors::kTextSecondary));
        drawIcon(ImGui::GetWindowDrawList(), icon, center, height * 0.42f, col);
        ImGui::PopStyleColor(3);
        ImGui::PopStyleVar(2);
        if (tooltip && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
            ImGui::SetTooltip("%s", tooltip);
        return clicked;
    }

    float fontBaselineDelta(ImFont* target_font, const float target_size) {
        const ImFontBaked* cur = ImGui::GetFontBaked();
        const float cur_ascent = cur ? cur->Ascent : 0.0f;
        ImGui::PushFont(target_font, target_size);
        const ImFontBaked* dst = ImGui::GetFontBaked();
        const float dst_ascent = dst ? dst->Ascent : cur_ascent;
        ImGui::PopFont();
        return cur_ascent - dst_ascent;
    }

    bool beginCombo(const char* label, const char* preview_value, const ImGuiComboFlags flags) {
        ImGuiWindow* parent_win = ImGui::GetCurrentWindow();
        const bool parent_skipped = (!parent_win || parent_win->SkipItems);
        ImDrawList* parent_dl = parent_win ? parent_win->DrawList : nullptr;
        const ImGuiStyle& style = ImGui::GetStyle();
        const ImVec2 rmin = ImGui::GetCursorScreenPos();
        const char* label_end = ImGui::FindRenderedTextEnd(label);
        const ImVec2 label_sz = ImGui::CalcTextSize(label, label_end, false);
        const float frame_h = std::max(ImGui::GetFrameHeight(), label_sz.y + style.FramePadding.y * 2.0f);
        const bool disabled = (ImGui::GetCurrentContext()->CurrentItemFlags & ImGuiItemFlags_Disabled) != 0;
        ImFont* preview_font = ImGui::GetFont();
        const float preview_font_size = ImGui::GetFontSize();
        const float text_h = ImGui::GetTextLineHeight();
        const ImU32 text_col = ImGui::GetColorU32(ImGuiCol_Text);
        const ImU32 chev_col_idle = ImGui::GetColorU32(colors::kTextSecondary);
        const ImU32 chev_col_hi = ImGui::GetColorU32(colors::kTextPrimary);

        ImGuiComboFlags inner_flags = flags | ImGuiComboFlags_NoArrowButton;
        float frame_w = 0.0f;
        if (flags & ImGuiComboFlags_WidthFitPreview) {
            const float preview_w = preview_value ? ImGui::CalcTextSize(preview_value, nullptr, false).x : 0.0f;
            frame_w = preview_w + style.FramePadding.x * 2.0f + frame_h * 0.85f;
            ImGui::SetNextItemWidth(frame_w);
            inner_flags &= ~ImGuiComboFlags_WidthFitPreview;
        } else {
            frame_w = ImGui::CalcItemWidth();
        }
        const ImVec2 rmax(rmin.x + frame_w, rmin.y + frame_h);

        const float s = std::max(0.85f, style.FontScaleMain);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f * s, 8.0f * s));
        ImGui::PushStyleVar(ImGuiStyleVar_PopupRounding, 8.0f * s);
        ImGui::PushStyleVar(ImGuiStyleVar_PopupBorderSize, 1.0f);
        ImGui::PushStyleColor(ImGuiCol_PopupBg, colors::kBgElevated);
        ImGui::PushStyleColor(ImGuiCol_Border, colors::kBorderStrong);
        const bool open = ImGui::BeginCombo(label, "", inner_flags);
        ImGui::PopStyleColor(2);
        ImGui::PopStyleVar(3);
        if (parent_skipped)
            return open;

        const bool hovered = !open && !disabled && ImGui::IsItemHovered();
        if (hovered)
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);

        if (parent_dl && frame_w > 0.0f && (open || ImGui::IsItemVisible())) {
            const float chev_reserve = (frame_w > frame_h) ? (frame_h * 0.85f) : style.FramePadding.x;
            const ImVec2 clip_min(rmin.x + style.FramePadding.x, rmin.y);
            const ImVec2 clip_max(std::max(clip_min.x, rmax.x - chev_reserve), rmax.y);
            if (preview_value && preview_value[0] != '\0' && !(flags & ImGuiComboFlags_NoPreview) && clip_max.x > clip_min.x) {
                parent_dl->PushClipRect(clip_min, clip_max, true);
                parent_dl->AddText(
                    preview_font,
                    preview_font_size,
                    ImVec2(clip_min.x, std::floor(rmin.y + (frame_h - text_h) * 0.5f + 0.5f)),
                    text_col,
                    preview_value);
                parent_dl->PopClipRect();
            }
            if (frame_w > frame_h) {
                drawIcon(parent_dl, IconType::ChevronDown,
                         ImVec2(rmax.x - frame_h * 0.44f, (rmin.y + rmax.y) * 0.5f),
                         frame_h * 0.36f, (open || hovered) ? chev_col_hi : chev_col_idle);
            }
        }
        return open;
    }

    bool combo(const char* label, int* current_item, const char* const items[], const int items_count) {
        if (!current_item || !items || items_count <= 0)
            return false;
        const int clamped = std::clamp(*current_item, 0, items_count - 1);
        const char* preview = items[clamped] ? items[clamped] : "";
        bool changed = false;
        if (beginCombo(label, preview, 0)) {
            for (int i = 0; i < items_count; ++i) {
                const bool is_sel = (*current_item == i);
                if (ImGui::Selectable(items[i], is_sel)) {
                    if (*current_item != i) {
                        *current_item = i;
                        changed = true;
                    }
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                if (is_sel)
                    ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        return changed;
    }

    float segmentedToggleWidth(const char* const* labels, const int count, const float height) {
        if (!labels || count <= 0)
            return 0.0f;
        const ImGuiStyle& style = ImGui::GetStyle();
        const float h = height > 0.0f ? height : ImGui::GetFrameHeight();
        const float pad_x = std::max(8.0f, style.FramePadding.x * 1.15f);
        const float track_pad = std::max(2.0f, h * 0.08f);
        const float gap = std::max(2.0f, style.ItemInnerSpacing.x * 0.35f);
        float max_txt = 0.0f;
        for (int i = 0; i < count; ++i) {
            max_txt = std::max(max_txt, ImGui::CalcTextSize(labels[i]).x);
        }
        const float btn_w = max_txt + pad_x * 2.0f;
        return btn_w * static_cast<float>(count) + gap * static_cast<float>(count - 1) + track_pad * 2.0f;
    }

    bool segmentedToggle(
        const char* id,
        const char* const* labels,
        const int count,
        int* current_idx,
        const float height,
        const bool* enabled_flags,
        const char* const* disabled_tooltips,
        const float total_width) {
        if (!current_idx || !labels || count <= 0)
            return false;
        ImGuiWindow* win = ImGui::GetCurrentWindow();
        if (!win || win->SkipItems)
            return false;
        const bool parent_disabled = (ImGui::GetCurrentContext()->CurrentItemFlags & ImGuiItemFlags_Disabled) != 0;
        ImGui::PushID(id);
        bool changed = false;

        const ImGuiStyle& style = ImGui::GetStyle();
        const float h = height > 0.0f ? height : ImGui::GetFrameHeight();
        const float pad_x = std::max(8.0f, style.FramePadding.x * 1.15f);
        const float track_pad = std::max(2.0f, h * 0.08f);
        const float gap = std::max(2.0f, style.ItemInnerSpacing.x * 0.35f);
        const float inner_h = std::max(12.0f, h - track_pad * 2.0f);

        float max_txt = 0.0f;
        for (int i = 0; i < count; ++i) {
            max_txt = std::max(max_txt, ImGui::CalcTextSize(labels[i]).x);
        }
        const float natural_btn_w = max_txt + pad_x * 2.0f;
        const float natural_total_w = natural_btn_w * static_cast<float>(count) + gap * static_cast<float>(count - 1) + track_pad * 2.0f;
        const float total_w = (total_width > 0.0f) ? total_width : natural_total_w;
        const float btn_w = std::max(12.0f, (total_w - track_pad * 2.0f - gap * static_cast<float>(count - 1)) / static_cast<float>(count));

        const ImVec2 track_min = ImGui::GetCursorScreenPos();
        const ImVec2 track_max(track_min.x + total_w, track_min.y + h);
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const float track_rounding = style.FrameRounding + 1.5f;
        dl->AddRectFilled(track_min, track_max, ImGui::GetColorU32(colors::kBgCanvas), track_rounding);
        dl->AddRect(track_min, track_max, ImGui::GetColorU32(colors::kBorderSubtle), track_rounding, 0, 1.0f);

        const bool has_valid_sel = (*current_idx >= 0 && *current_idx < count);
        const int clamped_idx = has_valid_sel ? *current_idx : 0;
        const float anim_idx = stepAnimFloat(ImGui::GetID("##seg_anim"), static_cast<float>(clamped_idx), 20.0f);
        if (has_valid_sel) {
            const float pill_x = track_min.x + track_pad + anim_idx * (btn_w + gap);
            const ImVec2 pill_min(pill_x, track_min.y + track_pad);
            const ImVec2 pill_max(pill_x + btn_w, track_min.y + track_pad + inner_h);
            dl->AddRectFilled(pill_min, pill_max, ImGui::GetColorU32(colors::kBgSegmentActive), style.FrameRounding);
            dl->AddRect(pill_min, pill_max, ImGui::GetColorU32(colors::kBorderStrong), style.FrameRounding, 0, 1.0f);
            if (pill_max.x - pill_min.x > style.FrameRounding * 2.0f + 2.0f) {
                dl->AddLine(ImVec2(pill_min.x + style.FrameRounding, pill_min.y + 1.0f),
                            ImVec2(pill_max.x - style.FrameRounding, pill_min.y + 1.0f),
                            ImGui::GetColorU32(colors::kHighlightTop), 1.0f);
            }
        }

        ImGui::BeginGroup();
        for (int i = 0; i < count; ++i) {
            const float bx = track_min.x + track_pad + static_cast<float>(i) * (btn_w + gap);
            ImGui::SetCursorScreenPos(ImVec2(bx, track_min.y + track_pad));
            const bool sel = has_valid_sel && (*current_idx == i);
            const bool seg_enabled = (!enabled_flags || enabled_flags[i]);
            const bool interactive = !parent_disabled && seg_enabled;
            ImGui::PushID(i);
            const bool clicked = ImGui::InvisibleButton("##seg_btn", ImVec2(btn_w, inner_h));
            const bool hovered = ImGui::IsItemHovered();
            if (interactive) {
                if (hovered)
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                if (clicked && *current_idx != i) {
                    *current_idx = i;
                    changed = true;
                }
                if (hovered && !sel) {
                    dl->AddRectFilled(ImVec2(bx, track_min.y + track_pad),
                                      ImVec2(bx + btn_w, track_min.y + track_pad + inner_h),
                                      ImGui::GetColorU32(ImVec4(1.0f, 1.0f, 1.0f, 12.0f / 255.0f)), style.FrameRounding);
                }
            } else if (!seg_enabled && hovered && disabled_tooltips && disabled_tooltips[i] && disabled_tooltips[i][0] != '\0') {
                ImGui::SetTooltip("%s", disabled_tooltips[i]);
            }
            const bool use_semibold = (sel && seg_enabled && g_fonts.ui_semibold != nullptr);
            if (use_semibold)
                ImGui::PushFont(g_fonts.ui_semibold, 0.0f);
            const ImVec2 tsz = ImGui::CalcTextSize(labels[i]);
            const ImVec4 txt_col = !seg_enabled
                                       ? colors::kTextMuted
                                       : (sel ? colors::kTextPrimary
                                              : ((interactive && hovered) ? colors::kTextPrimary : colors::kTextSecondary));
            dl->AddText(ImVec2(std::floor(bx + (btn_w - tsz.x) * 0.5f + 0.5f),
                               std::floor(track_min.y + track_pad + (inner_h - tsz.y) * 0.5f + 0.5f)),
                        ImGui::GetColorU32(txt_col), labels[i]);
            if (use_semibold)
                ImGui::PopFont();
            ImGui::PopID();
        }
        ImGui::SetCursorScreenPos(track_min);
        ImGui::Dummy(ImVec2(total_w, h));
        ImGui::EndGroup();

        ImGui::PopID();
        return changed;
    }

    float segmentedToggle2Width(const char* label_a, const char* label_b) {
        const char* labels[2] = {label_a, label_b};
        return segmentedToggleWidth(labels, 2, 0.0f);
    }

    bool segmentedToggle2(const char* id, const char* label_a, const char* label_b, int* current_idx) {
        const char* labels[2] = {label_a, label_b};
        return segmentedToggle(id, labels, 2, current_idx, 0.0f);
    }

    bool searchInput(
        const char* id,
        const char* hint,
        char* buf,
        const size_t buf_size,
        const float width,
        const float dpi_scale,
        const bool focus_now,
        const float height) {
        if (!buf || buf_size == 0 || width <= 8.0f)
            return false;

        ImGui::PushID(id);
        const ImGuiStyle& style = ImGui::GetStyle();
        const float h = height > 0.0f ? height : ImGui::GetFrameHeight();
        const float icon_sz = h * 0.46f;
        const float left_pad = 10.0f * dpi_scale + icon_sz + 6.0f * dpi_scale;
        const bool has_text_initial = (buf[0] != '\0');
        const float clear_btn_sz = has_text_initial ? (h - 4.0f * dpi_scale) : 0.0f;
        const float right_pad = has_text_initial ? (clear_btn_sz + 4.0f * dpi_scale) : style.FramePadding.x;

        const ImVec2 box_min = ImGui::GetCursorScreenPos();
        const ImVec2 box_max(box_min.x + width, box_min.y + h);
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const float pad_y = std::max(1.0f, (h - ImGui::GetTextLineHeight()) * 0.5f);

        // Draw outer shell in channel 0 (background), then InputText and icons in channel 1 (foreground).
        dl->ChannelsSplit(2);
        dl->ChannelsSetCurrent(1);

        const float input_w = std::max(20.0f, width - left_pad - right_pad);
        ImGui::SetCursorScreenPos(ImVec2(box_min.x + left_pad, box_min.y));
        ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
        ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
        ImGui::PushStyleColor(ImGuiCol_FrameBgActive, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(0.0f, pad_y));
        if (focus_now)
            ImGui::SetKeyboardFocusHere();
        ImGui::SetNextItemWidth(input_w);
        bool changed = ImGui::InputTextWithHint("##Input", hint ? hint : "", buf, buf_size);
        const bool input_active = ImGui::IsItemActive();
        const bool input_hovered = ImGui::IsItemHovered();
        const bool input_escaped =
            (input_active || ImGui::IsItemDeactivated()) && ImGui::IsKeyPressed(ImGuiKey_Escape);
        ImGui::PopStyleVar(2);
        ImGui::PopStyleColor(3);

        if (input_escaped && buf[0] != '\0') {
            buf[0] = '\0';
            changed = true;
        }

        bool clear_hovered = false;
        if (buf[0] != '\0') {
            const float btn_sz = h - 4.0f * dpi_scale;
            const float c_x = box_max.x - btn_sz - 2.0f * dpi_scale;
            const float c_y = box_min.y + (h - btn_sz) * 0.5f;
            ImGui::SetCursorScreenPos(ImVec2(c_x, c_y));
            const bool clear_clicked = ImGui::InvisibleButton("##Clear", ImVec2(btn_sz, btn_sz));
            clear_hovered = ImGui::IsItemHovered();
            if (clear_hovered)
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            if (clear_hovered) {
                dl->AddCircleFilled(
                    ImVec2(c_x + btn_sz * 0.5f, c_y + btn_sz * 0.5f),
                    btn_sz * 0.40f,
                    IM_COL32(255, 255, 255, 24),
                    16);
            }
            drawIcon(dl, IconType::Close, ImVec2(c_x + btn_sz * 0.5f, c_y + btn_sz * 0.5f),
                     btn_sz * 0.52f, colors::u32(clear_hovered ? colors::kTextPrimary : colors::kTextSecondary));
            if (clear_clicked) {
                buf[0] = '\0';
                changed = true;
            }
        }

        drawIcon(dl, IconType::Search,
                 ImVec2(box_min.x + 10.0f * dpi_scale + icon_sz * 0.5f, box_min.y + h * 0.5f),
                 icon_sz, colors::u32(input_active ? colors::kAccentHover : colors::kTextMuted));

        dl->ChannelsSetCurrent(0);
        const bool win_hovered = ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem);
        const bool box_hovered =
            input_hovered || clear_hovered || (win_hovered && ImGui::IsMouseHoveringRect(box_min, box_max));
        const ImVec4 bg_col = (input_active || box_hovered) ? colors::kBgInteractive : colors::kBgElevated;
        const ImVec4 border_col = input_active ? colors::kAccentBorder
                                               : (box_hovered ? colors::kBorderStrong : colors::kBorderSubtle);
        dl->AddRectFilled(box_min, box_max, colors::u32(bg_col), style.FrameRounding);
        dl->AddRect(box_min, box_max, colors::u32(border_col), style.FrameRounding, 0, 1.0f);
        dl->ChannelsMerge();

        ImGui::SetCursorScreenPos(box_min);
        ImGui::Dummy(ImVec2(width, h));
        ImGui::PopID();
        return changed;
    }

    bool toggleSwitch(const char* id, bool* value) {
        if (!value)
            return false;
        ImGuiWindow* win = ImGui::GetCurrentWindow();
        if (!win || win->SkipItems)
            return false;
        const bool disabled = (ImGui::GetCurrentContext()->CurrentItemFlags & ImGuiItemFlags_Disabled) != 0;
        const float fh = ImGui::GetFrameHeight();
        const float h = std::max(16.0f, fh * 0.68f);
        const float w = h * 1.85f;
        const float pad_y = (fh - h) * 0.5f;

        const ImVec2 cur = ImGui::GetCursorScreenPos();
        ImGui::SetCursorScreenPos(ImVec2(cur.x, cur.y + pad_y));
        const bool clicked = ImGui::InvisibleButton(id, ImVec2(w, h));
        const bool hovered = !disabled && ImGui::IsItemHovered();
        if (hovered)
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        if (clicked && !disabled)
            *value = !*value;

        const float t = stepAnimFloat(ImGui::GetID(id), *value ? 1.0f : 0.0f, 18.0f);
        const ImVec2 pmin = ImGui::GetItemRectMin();
        const ImVec2 pmax = ImGui::GetItemRectMax();
        const float r = h * 0.5f;
        ImDrawList* dl = ImGui::GetWindowDrawList();

        const ImVec4 off_col = hovered ? colors::kBgInteractiveHover : colors::kBgInteractive;
        const ImVec4 on_col = hovered ? colors::kAccentActive : colors::kSwitchOnBg;
        const ImVec4 track_col(
            off_col.x + (on_col.x - off_col.x) * t,
            off_col.y + (on_col.y - off_col.y) * t,
            off_col.z + (on_col.z - off_col.z) * t,
            1.0f);
        dl->AddRectFilled(pmin, pmax, ImGui::GetColorU32(track_col), r);
        dl->AddRect(pmin, pmax, ImGui::GetColorU32(*value ? colors::kAccentBorder : colors::kBorderStrong), r, 0, 1.0f);

        const float knob_r = r - 2.5f;
        const float kx = pmin.x + r + t * (w - h);
        const float ky = pmin.y + r;
        dl->AddCircleFilled(ImVec2(kx, ky + 0.5f), knob_r,
                            ImGui::GetColorU32(ImVec4(0.0f, 0.0f, 0.0f, 55.0f / 255.0f)), 14);
        dl->AddCircleFilled(ImVec2(kx, ky), knob_r,
                            ImGui::GetColorU32(*value ? colors::kTextPrimary : colors::kTextSecondary), 14);

        // Restore cursor height to standard frame height for table/form row alignment.
        ImGui::SetCursorScreenPos(cur);
        ImGui::Dummy(ImVec2(w, fh));
        return clicked && !disabled;
    }

    bool collapsingSection(
        const char* id, const char* title, const bool default_open, const bool force_open,
        const int modified_count, const bool show_top_divider) {
        ImGuiStorage* storage = ImGui::GetStateStorage();
        const ImGuiID key = ImGui::GetID(id);
        bool open = storage->GetBool(key, default_open);
        if (force_open)
            open = true;

        const float w = ImGui::GetContentRegionAvail().x;
        const float h = ImGui::GetFrameHeight() * 1.05f;
        const ImVec2 pmin = ImGui::GetCursorScreenPos();
        const ImVec2 pmax(pmin.x + w, pmin.y + h);

        ImDrawList* dl = ImGui::GetWindowDrawList();
        if (show_top_divider) {
            dl->AddLine(ImVec2(pmin.x + 2.0f, pmin.y - 3.0f),
                        ImVec2(pmax.x - 2.0f, pmin.y - 3.0f),
                        colors::u32(colors::kBorderSubtle), 1.0f);
        }

        ImGui::PushID(id);
        const bool clicked = ImGui::InvisibleButton("##sec_hdr", ImVec2(w, h));
        const bool hovered = ImGui::IsItemHovered();
        if (hovered)
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        if (clicked && !force_open) {
            open = !open;
            storage->SetBool(key, open);
        }

        const float rounding = ImGui::GetStyle().FrameRounding;
        if (hovered) {
            dl->AddRectFilled(pmin, pmax, IM_COL32(255, 255, 255, 14), rounding);
        }

        const float cy = (pmin.y + pmax.y) * 0.5f;
        const float icon_sz = h * 0.42f;
        const ImVec2 chev_c(pmin.x + 4.0f + icon_sz * 0.35f, cy);
        drawIcon(dl, open ? IconType::ChevronDown : IconType::ChevronRight, chev_c, icon_sz,
                 colors::u32(hovered ? colors::kTextPrimary : colors::kTextSecondary));

        if (g_fonts.ui_semibold)
            ImGui::PushFont(g_fonts.ui_semibold, kFontSizeBody);
        const ImVec2 tsz = ImGui::CalcTextSize(title);
        dl->AddText(ImVec2(pmin.x + 18.0f + icon_sz * 0.35f, std::floor(cy - tsz.y * 0.5f + 0.5f)),
                    colors::u32(open ? colors::kTextPrimary : colors::kTextSecondary), title);
        if (g_fonts.ui_semibold)
            ImGui::PopFont();

        if (modified_count > 0) {
            char badge[16];
            std::snprintf(badge, sizeof(badge), "%d", modified_count);
            ImGui::PushFont(nullptr, kFontSizeSmall);
            const ImVec2 bsz = ImGui::CalcTextSize(badge);
            const float bh = bsz.y + 4.0f;
            const float bw = std::max(bh, bsz.x + 10.0f);
            const ImVec2 bmin(pmax.x - bw - 6.0f, cy - bh * 0.5f);
            const ImVec2 bmax(pmax.x - 6.0f, cy + bh * 0.5f);
            dl->AddRectFilled(bmin, bmax, colors::u32(colors::kAccentMuted), bh * 0.5f);
            dl->AddText(ImVec2(std::floor(bmin.x + (bw - bsz.x) * 0.5f + 0.5f),
                               std::floor(cy - bsz.y * 0.5f + 0.5f)),
                        colors::u32(colors::kAccentHover), badge);
            ImGui::PopFont();
        }

        ImGui::PopID();
        return open;
    }

    void slimProgressBar(const float fraction, const float height, const bool animated_sheen) {
        const float frac = std::clamp(fraction, 0.0f, 1.0f);
        const float w = std::max(24.0f, ImGui::GetContentRegionAvail().x);
        const ImVec2 pmin = ImGui::GetCursorScreenPos();
        const ImVec2 pmax(pmin.x + w, pmin.y + height);
        ImGui::Dummy(ImVec2(w, height));

        ImDrawList* dl = ImGui::GetWindowDrawList();
        const float r = height * 0.5f;
        dl->AddRectFilled(pmin, pmax, colors::u32(colors::kBgCanvas), r);
        if (frac > 0.002f) {
            const float fill_w = std::max(height, w * frac);
            const ImVec2 fmax(pmin.x + fill_w, pmax.y);
            dl->AddRectFilled(pmin, fmax, colors::u32(colors::kAccent), r);
            if (animated_sheen && fill_w > height * 2.0f) {
                const float phase = static_cast<float>(std::fmod(ImGui::GetTime() * 0.85, 1.4)) - 0.2f;
                const float sx0 = std::clamp(pmin.x + fill_w * phase, pmin.x, fmax.x);
                const float sx1 = std::clamp(sx0 + fill_w * 0.22f, pmin.x, fmax.x);
                if (sx1 - sx0 > 2.0f) {
                    dl->AddRectFilled(ImVec2(sx0, pmin.y), ImVec2(sx1, pmax.y), IM_COL32(255, 255, 255, 55), r);
                }
            }
        }
    }

    void milestoneProgressBar(
        const float fraction,
        const float height,
        const bool animated_sheen,
        const MilestoneTick* ticks,
        const int tick_count,
        const float dpi_scale) {
        const float frac = std::clamp(fraction, 0.0f, 1.0f);
        const float w = std::max(24.0f, ImGui::GetContentRegionAvail().x);
        const float tick_ext = 2.5f * dpi_scale;
        const float total_h = height + tick_ext * 2.0f;
        const ImVec2 box_min = ImGui::GetCursorScreenPos();
        const ImVec2 pmin(box_min.x, box_min.y + tick_ext);
        const ImVec2 pmax(box_min.x + w, pmin.y + height);
        ImGui::Dummy(ImVec2(w, total_h));

        ImDrawList* dl = ImGui::GetWindowDrawList();
        const float r = height * 0.5f;
        dl->AddRectFilled(pmin, pmax, colors::u32(colors::kBgInteractive), r);
        if (frac > 0.002f) {
            const float fill_w = std::max(height, w * frac);
            const ImVec2 fmax(pmin.x + fill_w, pmax.y);
            dl->AddRectFilled(pmin, fmax, colors::u32(colors::kAccent), r);
            if (animated_sheen && fill_w > height * 2.0f) {
                const float phase = static_cast<float>(std::fmod(ImGui::GetTime() * 0.85, 1.4)) - 0.2f;
                const float sx0 = std::clamp(pmin.x + fill_w * phase, pmin.x, fmax.x);
                const float sx1 = std::clamp(sx0 + fill_w * 0.22f, pmin.x, fmax.x);
                if (sx1 - sx0 > 2.0f) {
                    dl->AddRectFilled(ImVec2(sx0, pmin.y), ImVec2(sx1, pmax.y), IM_COL32(255, 255, 255, 55), r);
                }
            }
        }

        const bool bar_hovered = ImGui::IsItemHovered();
        const ImVec2 mouse = ImGui::GetMousePos();
        const char* hovered_tip = nullptr;
        float best_dist = 8.0f * dpi_scale;
        for (int i = 0; i < tick_count; ++i) {
            if (!ticks) break;
            const float tf = std::clamp(ticks[i].fraction, 0.01f, 0.99f);
            const float tx = pmin.x + w * tf;
            const ImU32 tcol = ticks[i].reached ? colors::u32(colors::kSuccess) : IM_COL32(255, 255, 255, 90);
            dl->AddRectFilled(
                ImVec2(tx - 1.2f * dpi_scale, box_min.y),
                ImVec2(tx + 1.2f * dpi_scale, box_min.y + total_h),
                tcol, 1.0f * dpi_scale);
            if (bar_hovered && ticks[i].label) {
                const float d = std::abs(mouse.x - tx);
                if (d < best_dist) {
                    best_dist = d;
                    hovered_tip = ticks[i].label;
                }
            }
        }
        if (hovered_tip) {
            ImGui::SetTooltip("%s", hovered_tip);
        }
    }

    void kpiTile(
        const char* label, const char* value, ImFont* mono_font, const ImVec4& value_col, const float width) {
        const ImGuiStyle& st = ImGui::GetStyle();
        const float pad_x = st.FramePadding.x * 0.9f;
        const float pad_y = st.FramePadding.y * 0.8f;
        constexpr float kKpiValueSize = 17.5f;

        ImGui::PushFont(nullptr, kFontSizeSmall);
        const float lbl_h = ImGui::GetTextLineHeight();
        ImGui::PopFont();

        if (mono_font)
            ImGui::PushFont(mono_font, kKpiValueSize);
        const float val_h = ImGui::GetTextLineHeight();
        const float max_text_w = std::max(8.0f, width - pad_x * 2.0f);
        const std::string disp_value = elideMiddleUtf8(value ? value : "", max_text_w, 0.55f);
        const bool clipped = (value && disp_value != value);
        if (mono_font)
            ImGui::PopFont();

        const float val_gap = 4.0f;
        const float total_h = pad_y * 2.0f + lbl_h + val_gap + val_h;
        const ImVec2 pmin = ImGui::GetCursorScreenPos();
        const ImVec2 pmax(pmin.x + width, pmin.y + total_h);
        ImGui::Dummy(ImVec2(width, total_h));
        if (clipped && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
            ImGui::SetTooltip("%s: %s", label, value);

        ImDrawList* dl = ImGui::GetWindowDrawList();
        dl->AddRectFilled(pmin, pmax, colors::u32(colors::kBgSurface), st.FrameRounding);
        dl->AddRect(pmin, pmax, colors::u32(colors::kBorderSubtle), st.FrameRounding, 0, 1.0f);

        dl->PushClipRect(pmin, pmax, true);
        ImGui::PushFont(nullptr, kFontSizeSmall);
        dl->AddText(ImVec2(pmin.x + pad_x, std::floor(pmin.y + pad_y + 0.5f)),
                    colors::u32(colors::kTextMuted), label);
        ImGui::PopFont();

        if (mono_font)
            ImGui::PushFont(mono_font, kKpiValueSize);
        dl->AddText(ImVec2(pmin.x + pad_x, std::floor(pmin.y + pad_y + lbl_h + val_gap + 0.5f)),
                    colors::u32(value_col), disp_value.c_str());
        if (mono_font)
            ImGui::PopFont();
        dl->PopClipRect();
    }

    std::string formatCount(const int64_t n) {
        const bool neg = (n < 0);
        const uint64_t abs_v = neg ? static_cast<uint64_t>(-(n + 1)) + 1ULL : static_cast<uint64_t>(n);
        const std::string raw = std::to_string(abs_v);
        std::string out;
        out.reserve(raw.size() + raw.size() / 3 + 1);
        for (size_t i = 0; i < raw.size(); ++i) {
            if (i > 0 && (raw.size() - i) % 3 == 0)
                out.push_back(',');
            out.push_back(raw[i]);
        }
        if (neg)
            out.insert(out.begin(), '-');
        return out;
    }

    void sectionLabel(const char* text) {
        ImGui::Spacing();
        ImGui::TextColored(colors::kTextSecondary, "%s", text);
        ImGui::Separator();
    }

    void statusBadge(const char* label, const ImVec4& color) {
        const ImVec2 pos = ImGui::GetCursorScreenPos();
        const float h = ImGui::GetTextLineHeight();
        const float radius = h * 0.27f;
        const ImVec2 center(pos.x + radius + 1.0f, pos.y + h * 0.5f);
        ImDrawList* dl = ImGui::GetWindowDrawList();
        dl->AddCircleFilled(center, radius * 1.7f,
                            IM_COL32(static_cast<int>(color.x * 255), static_cast<int>(color.y * 255),
                                     static_cast<int>(color.z * 255), 55),
                            14);
        dl->AddCircleFilled(center, radius, colors::u32(color), 12);
        ImGui::SetCursorScreenPos(ImVec2(pos.x + radius * 2.0f + ImGui::GetStyle().ItemInnerSpacing.x + 2.0f, pos.y));
        ImGui::TextColored(colors::kTextPrimary, "%s", label);
    }

    std::string_view cameraBasename(std::string_view name) noexcept {
        const size_t slash = name.find_last_of("/\\");
        if (slash == std::string_view::npos || slash + 1 >= name.size())
            return name;
        return name.substr(slash + 1);
    }

    std::string elideMiddleUtf8(std::string_view text, const float max_width, const float tail_ratio) {
        if (max_width <= 0.0f || text.empty())
            return "";
        const char* const begin = text.data();
        const char* const end = begin + text.size();
        if (ImGui::CalcTextSize(begin, end).x <= max_width)
            return std::string(text);

        const float ell_w = ImGui::CalcTextSize("...").x;
        if (max_width <= ell_w)
            return "";

        std::vector<size_t> cuts;
        cuts.reserve(text.size() + 1);
        for (size_t i = 0; i < text.size();) {
            cuts.push_back(i);
            const unsigned char c = static_cast<unsigned char>(text[i]);
            size_t char_len = 1;
            if ((c & 0xE0) == 0xC0)
                char_len = 2;
            else if ((c & 0xF0) == 0xE0)
                char_len = 3;
            else if ((c & 0xF8) == 0xF0)
                char_len = 4;
            i = std::min(text.size(), i + char_len);
        }
        cuts.push_back(text.size());

        const size_t n_cp = cuts.size() - 1;
        if (n_cp <= 1)
            return "";

        const float avail = max_width - ell_w;
        const float tail_budget = avail * std::clamp(tail_ratio, 0.35f, 0.85f);

        size_t tail_idx = n_cp;
        while (tail_idx > 1) {
            const size_t next_idx = tail_idx - 1;
            const float w = ImGui::CalcTextSize(begin + cuts[next_idx], end).x;
            if (w <= tail_budget || tail_idx == n_cp) {
                if (w > avail && tail_idx == n_cp)
                    break;
                tail_idx = next_idx;
                if (w > tail_budget)
                    break;
            } else {
                break;
            }
        }

        const float tail_w = (tail_idx < n_cp) ? ImGui::CalcTextSize(begin + cuts[tail_idx], end).x : 0.0f;
        const float head_budget = std::max(0.0f, avail - tail_w);
        size_t head_idx = 0;
        while (head_idx + 1 < tail_idx) {
            const size_t next_idx = head_idx + 1;
            if (ImGui::CalcTextSize(begin, begin + cuts[next_idx]).x > head_budget)
                break;
            head_idx = next_idx;
        }

        auto build = [&](const size_t h, const size_t t) {
            std::string out;
            out.reserve(cuts[h] + 3 + (text.size() - cuts[t]));
            out.append(text.substr(0, cuts[h]));
            out.append("...");
            out.append(text.substr(cuts[t]));
            return out;
        };

        std::string res = build(head_idx, tail_idx);
        while (ImGui::CalcTextSize(res.c_str()).x > max_width) {
            if (head_idx > 0) {
                --head_idx;
            } else if (tail_idx < n_cp) {
                ++tail_idx;
            } else {
                return "";
            }
            res = build(head_idx, tail_idx);
        }
        return res;
    }

}  // namespace geosun::splat::gui::theme
