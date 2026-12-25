/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/toast_overlay.hpp"

#include "gui/app_context.hpp"
#include "gui/gui_helpers.hpp"
#include "gui/theme.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <format>

namespace geosun::splat::gui {

void draw_toast_overlay(
    GuiAppContext& ctx,
    float stage_right_x,
    float stage_bottom_y) {
  const double now = ImGui::GetTime();
  ctx.toasts.erase(
      std::remove_if(ctx.toasts.begin(), ctx.toasts.end(),
                     [now](const ToastItem& t) { return now >= t.expire_sec; }),
      ctx.toasts.end());
  if (ctx.toasts.empty()) return;

  const float dpi = ctx.dpi_scale;
  const float pad_x = 12.0f * dpi;
  const float pad_y = 9.0f * dpi;
  const float toast_w = 340.0f * dpi;
  const float gap = 8.0f * dpi;
  const float rounding = 6.0f * dpi;

  const bool gizmo_visible =
      ctx.show_gizmo && !ctx.zen_mode && ctx.main_tab == 0 && ctx.hasAnyRenderableContent();
  float cursor_bottom = stage_bottom_y - (gizmo_visible ? 106.0f * dpi : 14.0f * dpi);
  uint64_t dismiss_id = 0;

  for (int i = static_cast<int>(ctx.toasts.size()) - 1; i >= 0; --i) {
    const auto& t = ctx.toasts[static_cast<size_t>(i)];
    const float fade_in = static_cast<float>(std::clamp((now - t.created_sec) / 0.16, 0.0, 1.0));
    const float fade_out = static_cast<float>(std::clamp((t.expire_sec - now) / 0.35, 0.0, 1.0));
    const float alpha = std::min(fade_in, fade_out);

    const bool has_action = !t.action_dir.empty();
#ifdef GSPLAT_ENABLE_MESH
    const bool has_preview = !t.preview_mesh_path.empty();
    const float preview_w = has_preview ? (ImGui::CalcTextSize("在视口中预览").x + 14.0f * dpi) : 0.0f;
#else
    const bool has_preview = false;
    const float preview_w = 0.0f;
#endif
    const float card_w = (has_preview && has_action) ? 420.0f * dpi : (has_preview ? 380.0f * dpi : toast_w);
    const float open_w = has_action ? (ImGui::CalcTextSize("打开目录").x + 14.0f * dpi) : 0.0f;
    const float close_w = 20.0f * dpi;
    const float btns_gap = (has_preview ? 4.0f * dpi : 0.0f) + (has_action ? 4.0f * dpi : 0.0f);
    const float text_w = std::max(80.0f * dpi, card_w - pad_x * 2.0f - preview_w - open_w - close_w - btns_gap - 14.0f * dpi);
    const float text_h = ImGui::CalcTextSize(t.message.c_str(), nullptr, false, text_w).y;
    const float card_h = std::max(38.0f * dpi, text_h + pad_y * 2.0f);
    const float card_x = stage_right_x - card_w - 14.0f * dpi;
    const float card_y = cursor_bottom - card_h;
    cursor_bottom = card_y - gap;

    ImVec4 stripe = theme::colors::kInfo;
    if (t.level == ToastLevel::Success) stripe = theme::colors::kSuccess;
    else if (t.level == ToastLevel::Warning) stripe = theme::colors::kWarning;
    else if (t.level == ToastLevel::Error) stripe = theme::colors::kDanger;

    const std::string win_id = std::format("##ToastCard_{}", t.id);
    ImGui::SetNextWindowPos(ImVec2(card_x, card_y));
    ImGui::SetNextWindowSize(ImVec2(card_w, card_h));
    ImGui::PushStyleVar(ImGuiStyleVar_Alpha, alpha);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(pad_x, pad_y));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, rounding);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.095f, 0.105f, 0.120f, 0.96f));
    if (ImGui::Begin(win_id.c_str(), nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                         ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings |
                         ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav |
                         ImGuiWindowFlags_NoScrollbar)) {
      ImDrawList* dl = ImGui::GetWindowDrawList();
      const ImVec2 rmin(card_x, card_y);
      const ImVec2 rmax(card_x + card_w, card_y + card_h);
      dl->AddRect(rmin, rmax, ImGui::GetColorU32(theme::colors::kBorderStrong), rounding, 0, 1.0f);
      if (card_w > rounding * 2.0f + 4.0f) {
        dl->AddLine(
            ImVec2(rmin.x + rounding, rmin.y + 1.0f),
            ImVec2(rmax.x - rounding, rmin.y + 1.0f),
            ImGui::GetColorU32(theme::colors::kHighlightTop), 1.0f);
      }
      dl->AddRectFilled(
          ImVec2(rmin.x + 1.0f, rmin.y + 4.0f * dpi),
          ImVec2(rmin.x + 4.0f * dpi, rmax.y - 4.0f * dpi),
          ImGui::GetColorU32(stripe), 1.5f * dpi);

      ImGui::SetCursorPos(ImVec2(pad_x + 4.0f * dpi, std::floor((card_h - text_h) * 0.5f + 0.5f)));
      ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + text_w);
      ImGui::TextColored(theme::colors::kTextPrimary, "%s", t.message.c_str());
      ImGui::PopTextWrapPos();

      const float btn_h = ImGui::GetTextLineHeight() + 6.0f * dpi;
      const float btn_y = std::floor((card_h - btn_h) * 0.5f + 0.5f);
      float right_x = card_w - pad_x - close_w;
      ImGui::SetCursorPos(ImVec2(right_x, std::floor((card_h - close_w) * 0.5f + 0.5f)));
      if (theme::ghostIconButton("##ToastClose", theme::IconType::Close, nullptr, false, close_w)) {
        dismiss_id = t.id;
      }

      if (has_action) {
        right_x -= open_w + 4.0f * dpi;
        ImGui::SetCursorPos(ImVec2(right_x, btn_y));
        ImGui::PushStyleColor(ImGuiCol_Button, theme::colors::kAccentMuted);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, theme::colors::kBgInteractiveHover);
        ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kAccentHover);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(6.0f * dpi, 2.0f * dpi));
        if (ImGui::Button("打开目录##ToastOpen", ImVec2(open_w, btn_h))) {
          openDirectoryInExplorer(t.action_dir);
          dismiss_id = t.id;
        }
        if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        ImGui::PopStyleVar();
        ImGui::PopStyleColor(3);
      }
#ifdef GSPLAT_ENABLE_MESH
      if (has_preview) {
        right_x -= preview_w + 4.0f * dpi;
        ImGui::SetCursorPos(ImVec2(right_x, btn_y));
        ImGui::PushStyleColor(ImGuiCol_Button, theme::colors::kAccentMuted);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, theme::colors::kBgInteractiveHover);
        ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kAccentHover);
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(6.0f * dpi, 2.0f * dpi));
        if (ImGui::Button("在视口中预览##ToastPreview", ImVec2(preview_w, btn_h))) {
          ctx.openMeshOrOsgb(t.preview_mesh_path, ctx.session.hasRenderableContent());
          dismiss_id = t.id;
        }
        if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        ImGui::PopStyleVar();
        ImGui::PopStyleColor(3);
      }
#endif
    }
    ImGui::End();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(4);
  }

  if (dismiss_id != 0) {
    ctx.toasts.erase(
        std::remove_if(ctx.toasts.begin(), ctx.toasts.end(),
                       [dismiss_id](const ToastItem& t) { return t.id == dismiss_id; }),
        ctx.toasts.end());
  }
}

}  // namespace geosun::splat::gui
