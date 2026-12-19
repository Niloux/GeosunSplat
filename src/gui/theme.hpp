/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <imgui.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace geosun::splat::gui::theme {

    struct Fonts {
        ImFont* ui_regular = nullptr;
        ImFont* ui_semibold = nullptr;
        ImFont* mono = nullptr;
    };

    inline constexpr float kFontSizeTitle = 20.0f;
    inline constexpr float kFontSizeBody = 14.0f;
    inline constexpr float kFontSizeSmall = 12.0f;
    inline constexpr float kFontSizeMono = 13.5f;

    namespace colors {
        // Obsidian-Graphite darkroom palette
        inline constexpr ImVec4 kBgCanvas{0.043f, 0.047f, 0.059f, 1.0f};           // #0B0C0F
        inline constexpr ImVec4 kBgSurface{0.078f, 0.086f, 0.106f, 1.0f};          // #14161B
        inline constexpr ImVec4 kBgElevated{0.106f, 0.118f, 0.145f, 1.0f};         // #1B1E25
        inline constexpr ImVec4 kBgInteractive{0.137f, 0.153f, 0.188f, 1.0f};      // #232730
        inline constexpr ImVec4 kBgInteractiveHover{0.169f, 0.188f, 0.231f, 1.0f}; // #2B303B
        inline constexpr ImVec4 kBorderSubtle{1.0f, 1.0f, 1.0f, 0.07f};
        inline constexpr ImVec4 kBorderStrong{1.0f, 1.0f, 1.0f, 0.14f};
        inline constexpr ImVec4 kHighlightTop{1.0f, 1.0f, 1.0f, 0.06f};

        inline constexpr ImVec4 kTextPrimary{0.941f, 0.949f, 0.961f, 1.0f};   // #F0F2F5
        inline constexpr ImVec4 kTextSecondary{0.635f, 0.667f, 0.725f, 1.0f}; // #A2AAB9
        inline constexpr ImVec4 kTextMuted{0.486f, 0.522f, 0.592f, 1.0f};     // #7C8597

        inline constexpr ImVec4 kAccent{0.298f, 0.545f, 0.961f, 1.0f};        // #4C8BF5
        inline constexpr ImVec4 kAccentHover{0.384f, 0.608f, 0.973f, 1.0f};
        inline constexpr ImVec4 kAccentActive{0.220f, 0.467f, 0.878f, 1.0f};
        inline constexpr ImVec4 kAccentMuted{0.298f, 0.545f, 0.961f, 0.16f};
        inline constexpr ImVec4 kAccentBorder{0.298f, 0.545f, 0.961f, 0.48f};

        inline constexpr ImVec4 kSuccess{0.176f, 0.831f, 0.482f, 1.0f};       // #2DD47B
        inline constexpr ImVec4 kWarning{0.961f, 0.647f, 0.141f, 1.0f};       // #F5A524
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
        ChevronDown,
        ChevronRight,
        Sliders,
        Layers,
        Box,
        Copy,
        Trash,
        Keyboard,
        CompareSplit,
        CompareGrid,
        CompareBlend,
        Info,
        Close,
        Locate,
    };

    void applyGraphiteStyle();
    Fonts loadFonts(const std::filesystem::path& exe_dir);
    void applyDpiScale(float dpi_scale);

    // Call once per frame before drawing UI so animated widgets use actual dt.
    void beginFrame(float dt_seconds);
    float smoothDamp(float current, float target, float speed, float dt_seconds);

    // Draws crisp vector icons directly onto ImDrawList (zero icon-font dependency).
    void drawIcon(ImDrawList* dl, IconType icon, ImVec2 center, float size, ImU32 col);
    void drawBrandLogo(ImDrawList* dl, ImVec2 center, float size);
    void drawFloatingShadow(ImDrawList* dl, ImVec2 rmin, ImVec2 rmax, float rounding, float dpi_scale);
    void drawSpinner(ImDrawList* dl, ImVec2 center, float radius, float thickness, double time_sec, ImU32 col);

    void pushPrimaryButtonColors();
    void pushDangerButtonColors();
    void popButtonColors();

    bool iconButton(const char* id, IconType icon, const char* tooltip = nullptr, bool active = false, float size = 0.0f);
    bool ghostIconButton(const char* id, IconType icon, const char* tooltip = nullptr, bool active = false, float size = 0.0f);
    float iconTextButtonWidth(const char* label, float height = 0.0f);
    bool iconTextButton(const char* label, IconType icon, const ImVec2& size = ImVec2(0.0f, 0.0f));
    bool ghostIconTextButton(const char* label, IconType icon, const ImVec2& size = ImVec2(0.0f, 0.0f), bool active = false);
    float ghostDropdownButtonWidth(const char* label, float height = 0.0f);
    bool ghostDropdownButton(const char* label, IconType icon, bool active = false, const ImVec2& size = ImVec2(0.0f, 0.0f));
    bool windowControlButton(const char* id, IconType icon, const char* tooltip, float width, float height, bool is_close = false);

    float fontBaselineDelta(ImFont* target_font, float target_size);
    bool beginCombo(const char* label, const char* preview_value, ImGuiComboFlags flags = 0);
    bool combo(const char* label, int* current_item, const char* const items[], int items_count);

    float segmentedToggleWidth(const char* const* labels, int count, float height = 0.0f);
    bool segmentedToggle(
        const char* id,
        const char* const* labels,
        int count,
        int* current_idx,
        float height = 0.0f,
        const bool* enabled_flags = nullptr,
        const char* const* disabled_tooltips = nullptr,
        float total_width = 0.0f);
    float segmentedToggle2Width(const char* label_a, const char* label_b);
    bool segmentedToggle2(const char* id, const char* label_a, const char* label_b, int* current_idx);

    bool searchInput(
        const char* id,
        const char* hint,
        char* buf,
        size_t buf_size,
        float width,
        float dpi_scale,
        bool focus_now = false,
        float height = 0.0f);

    bool toggleSwitch(const char* id, bool* value);
    bool collapsingSection(const char* id, const char* title, bool default_open, bool force_open, int modified_count = 0, bool show_top_divider = true);
    void slimProgressBar(float fraction, float height, bool animated_sheen = false);
    void kpiTile(const char* label, const char* value, ImFont* mono_font, const ImVec4& value_col, float width);
    std::string formatCount(int64_t n);

    void sectionLabel(const char* text);
    void statusBadge(const char* label, const ImVec4& color);

    std::string_view cameraBasename(std::string_view name) noexcept;
    std::string elideMiddleUtf8(std::string_view text, float max_width, float tail_ratio = 0.65f);

} // namespace geosun::splat::gui::theme
