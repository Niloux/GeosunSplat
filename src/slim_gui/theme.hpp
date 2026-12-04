/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <imgui.h>

#include <filesystem>

namespace lfs::slim::theme {

    struct Fonts {
        ImFont* ui_regular = nullptr;
        ImFont* ui_semibold = nullptr;
        ImFont* mono = nullptr;
    };

    namespace colors {
        // Graphite Neutral palette
        inline constexpr ImVec4 kBgCanvas{0.067f, 0.071f, 0.078f, 1.0f};      // #111214
        inline constexpr ImVec4 kBgSurface{0.094f, 0.102f, 0.118f, 1.0f};     // #181A1E
        inline constexpr ImVec4 kBgElevated{0.125f, 0.137f, 0.157f, 1.0f};    // #202328
        inline constexpr ImVec4 kBgInteractive{0.157f, 0.173f, 0.200f, 1.0f}; // #282C33
        inline constexpr ImVec4 kBorderSubtle{0.200f, 0.216f, 0.243f, 0.45f}; // subtle hairline
        inline constexpr ImVec4 kBorderStrong{0.235f, 0.255f, 0.290f, 0.75f};

        inline constexpr ImVec4 kTextPrimary{0.933f, 0.941f, 0.957f, 1.0f};   // #EEF0F4
        inline constexpr ImVec4 kTextSecondary{0.620f, 0.651f, 0.706f, 1.0f}; // #9EA6B4
        inline constexpr ImVec4 kTextMuted{0.427f, 0.459f, 0.514f, 1.0f};     // #6D7583

        inline constexpr ImVec4 kAccent{0.231f, 0.510f, 0.965f, 1.0f};        // #3B82F6
        inline constexpr ImVec4 kAccentHover{0.314f, 0.569f, 0.980f, 1.0f};
        inline constexpr ImVec4 kAccentActive{0.184f, 0.431f, 0.878f, 1.0f};
        inline constexpr ImVec4 kAccentMuted{0.231f, 0.510f, 0.965f, 0.18f};

        inline constexpr ImVec4 kSuccess{0.133f, 0.773f, 0.369f, 1.0f};       // #22C55E
        inline constexpr ImVec4 kWarning{0.961f, 0.620f, 0.043f, 1.0f};       // #F59E0B
        inline constexpr ImVec4 kDanger{0.937f, 0.267f, 0.267f, 1.0f};        // #EF4444
        inline constexpr ImVec4 kDangerHover{0.973f, 0.376f, 0.376f, 1.0f};
        inline constexpr ImVec4 kDangerActive{0.800f, 0.200f, 0.200f, 1.0f};
        inline constexpr ImVec4 kDangerMuted{0.937f, 0.267f, 0.267f, 0.20f};
        inline constexpr ImVec4 kInfo{0.220f, 0.741f, 0.973f, 1.0f};          // #38BDF8

        inline ImU32 u32(const ImVec4& c) { return ImGui::ColorConvertFloat4ToU32(c); }
    } // namespace colors

    enum class IconType {
        Folder,
        File,
        Play,
        Pause,
        Stop,
        Reset,
        Camera,
        Prev,
        Next,
        Home,
        Export,
        Check,
        Terminal,
        SplitView,
        SidebarLeft,
        Search,
        Eye,
        WinMinimize,
        WinMaximize,
        WinRestore,
        WinClose,
    };

    void applyGraphiteStyle();
    Fonts loadFonts(const std::filesystem::path& exe_dir);
    void applyDpiScale(float dpi_scale);

    // Draws crisp vector icons directly onto ImDrawList (zero icon-font dependency).
    void drawIcon(ImDrawList* dl, IconType icon, ImVec2 center, float size, ImU32 col);

    void pushPrimaryButtonColors();
    void pushDangerButtonColors();
    void popButtonColors();

    bool iconButton(const char* id, IconType icon, const char* tooltip = nullptr, bool active = false, float width = 0.0f);
    bool ghostIconButton(const char* id, IconType icon, const char* tooltip = nullptr, bool active = false, float width = 0.0f);
    float iconTextButtonWidth(const char* label, float height = 0.0f);
    bool iconTextButton(const char* label, IconType icon, const ImVec2& size = ImVec2(0.0f, 0.0f));
    bool ghostIconTextButton(const char* label, IconType icon, const ImVec2& size = ImVec2(0.0f, 0.0f));
    bool windowControlButton(const char* id, IconType icon, const char* tooltip, float width, float height, bool is_close = false);
    float segmentedToggle2Width(const char* label_a, const char* label_b);
    bool segmentedToggle2(const char* id, const char* label_a, const char* label_b, int* current_idx);
    void sectionLabel(const char* text);
    void statusBadge(const char* label, const ImVec4& color);

} // namespace lfs::slim::theme
