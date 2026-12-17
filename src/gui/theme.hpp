/* Copyright (c) 2026 Geosun. All rights reserved. */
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

inline constexpr float kFontSizeTitle = 22.0f;
inline constexpr float kFontSizeBody = 16.0f;
inline constexpr float kFontSizeSmall = 13.5f;
inline constexpr float kFontSizeMono = 14.5f;

namespace colors {
// Optical Neutral Darkroom × LiDAR Mineral Cyan (Restrained)
inline constexpr ImVec4 kBgCanvas{0.051f, 0.059f, 0.067f, 1.0f};          // #0D0F11
inline constexpr ImVec4 kBgSurface{0.082f, 0.090f, 0.102f, 1.0f};         // #15171A
inline constexpr ImVec4 kBgSurfaceAlt{0.071f, 0.078f, 0.090f, 1.0f};      // #121417
inline constexpr ImVec4 kBgElevated{0.114f, 0.125f, 0.141f, 1.0f};        // #1D2024
inline constexpr ImVec4 kBgInteractive{0.149f, 0.165f, 0.188f, 1.0f};     // #262A30
inline constexpr ImVec4 kBgInteractiveHover{0.184f, 0.204f, 0.231f, 1.0f};// #2F343B
inline constexpr ImVec4 kBgSegmentActive{0.169f, 0.184f, 0.216f, 1.0f};   // #2B2F37
inline constexpr ImVec4 kBorderSubtle{1.0f, 1.0f, 1.0f, 0.075f};
inline constexpr ImVec4 kBorderStrong{1.0f, 1.0f, 1.0f, 0.145f};
inline constexpr ImVec4 kHighlightTop{1.0f, 1.0f, 1.0f, 0.065f};

inline constexpr ImVec4 kTextPrimary{0.925f, 0.933f, 0.949f, 1.0f};       // #ECEEF2
inline constexpr ImVec4 kTextSecondary{0.627f, 0.651f, 0.690f, 1.0f};     // #A0A6B0
inline constexpr ImVec4 kTextMuted{0.451f, 0.475f, 0.514f, 1.0f};         // #737983

inline constexpr ImVec4 kAccent{0.169f, 0.722f, 0.784f, 1.0f};            // #2BB8C8 LiDAR Mineral Cyan
inline constexpr ImVec4 kAccentHover{0.271f, 0.796f, 0.851f, 1.0f};       // #45CBD9
inline constexpr ImVec4 kAccentActive{0.129f, 0.588f, 0.643f, 1.0f};      // #2196A4
inline constexpr ImVec4 kAccentFg{0.031f, 0.071f, 0.078f, 1.0f};          // #081214 Dark ink on solid accent
inline constexpr ImVec4 kAccentMuted{0.169f, 0.722f, 0.784f, 0.13f};
inline constexpr ImVec4 kAccentBorder{0.169f, 0.722f, 0.784f, 0.42f};
inline constexpr ImVec4 kSwitchOnBg{0.137f, 0.459f, 0.502f, 1.0f};        // #237580 Restrained switch track

inline constexpr ImVec4 kSuccess{0.173f, 0.784f, 0.518f, 1.0f};           // #2CC884
inline constexpr ImVec4 kWarning{0.851f, 0.627f, 0.263f, 1.0f};           // #D9A043
inline constexpr ImVec4 kDanger{0.898f, 0.325f, 0.325f, 1.0f};            // #E55353
inline constexpr ImVec4 kDangerHover{0.945f, 0.420f, 0.420f, 1.0f};
inline constexpr ImVec4 kDangerActive{0.765f, 0.235f, 0.235f, 1.0f};
inline constexpr ImVec4 kDangerMuted{0.898f, 0.325f, 0.325f, 0.20f};
inline constexpr ImVec4 kInfo{0.337f, 0.722f, 0.902f, 1.0f};              // #56B8E6
inline constexpr ImVec4 kSeriesViolet{0.655f, 0.545f, 0.980f, 1.0f};      // #A78BFA

inline ImU32 u32(const ImVec4& c) { return ImGui::ColorConvertFloat4ToU32(c); }
}  // namespace colors

enum class IconType {
  Folder, File, Play, Pause, Stop, Reset, Camera, Prev, Next, Home, Export,
  Check, Terminal, SplitView, SidebarLeft, SidebarRight, Save, Search, Eye, WinMinimize, WinMaximize,
  WinRestore, WinClose, ChevronDown, ChevronRight, Sliders, Layers, Box, Copy,
  Trash, Keyboard, CompareSplit, CompareGrid, CompareBlend, Info, Close, Locate,
  Sun, Sparkles, Chart, Shield, Command, Zen, Cpu,
};

struct MilestoneTick {
  float fraction = 0.0f;
  const char* label = nullptr;
  bool reached = false;
};

void applyGraphiteStyle();
Fonts loadFonts(const std::filesystem::path& exe_dir);
void applyDpiScale(float dpi_scale);

void beginFrame(float dt_seconds);
float smoothDamp(float current, float target, float speed, float dt_seconds);

void drawIcon(ImDrawList* dl, IconType icon, ImVec2 center, float size, ImU32 col);
void drawBrandLogo(ImDrawList* dl, ImVec2 center, float size);
void drawFloatingShadow(ImDrawList* dl, ImVec2 rmin, ImVec2 rmax, float rounding, float dpi_scale);
void drawSpinner(ImDrawList* dl, ImVec2 center, float radius, float thickness, double time_sec, ImU32 col);

class ModalScope {
 public:
  ModalScope(const char* popup_id,
             bool* p_open,
             float preferred_width,
             float dpi_scale,
             ImGuiWindowFlags extra_flags = 0);
  ~ModalScope();

  ModalScope(const ModalScope&) = delete;
  ModalScope& operator=(const ModalScope&) = delete;

  explicit operator bool() const noexcept { return open_; }

 private:
  bool open_ = false;
};

class PopupScope {
 public:
  PopupScope(const char* popup_id, float dpi_scale, ImGuiWindowFlags flags = 0);
  ~PopupScope();

  PopupScope(const PopupScope&) = delete;
  PopupScope& operator=(const PopupScope&) = delete;

  explicit operator bool() const noexcept { return open_; }

 private:
  bool open_ = false;
};

void pushPrimaryButtonColors();
void pushRestrainedCtaColors();
void pushDangerButtonColors();
void popButtonColors();
void popRestrainedCtaColors();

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
void milestoneProgressBar(
    float fraction,
    float height,
    bool animated_sheen,
    const MilestoneTick* ticks,
    int tick_count,
    float dpi_scale);
void kpiTile(const char* label, const char* value, ImFont* mono_font, const ImVec4& value_col, float width);
std::string formatCount(int64_t n);

void sectionLabel(const char* text);
void statusBadge(const char* label, const ImVec4& color);

std::string_view cameraBasename(std::string_view name) noexcept;
std::string elideMiddleUtf8(std::string_view text, float max_width, float tail_ratio = 0.65f);

}  // namespace geosun::splat::gui::theme
