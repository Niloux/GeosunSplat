/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/status_bar.hpp"

#include "gui/app_context.hpp"
#include "gui/gui_helpers.hpp"
#ifdef GSPLAT_ENABLE_MESH
#include "gui/mesh_modal.hpp"
#endif
#include "gui/theme.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <format>
#include <string>

namespace geosun::splat::gui {

void draw_status_bar(GuiAppContext& ctx, float status_bar_y, float status_bar_h) {
  if (status_bar_h <= 2.0f) return;

  const ImGuiViewport* vp = ImGui::GetMainViewport();
  const float dpi = ctx.dpi_scale;
  const float pad_x = 12.0f * dpi;
  const float pad_y = 3.0f * dpi;
  const ImU32 hairline_col = theme::colors::u32(theme::colors::kBorderSubtle);

  ImGui::SetNextWindowPos(ImVec2(vp->Pos.x, status_bar_y));
  ImGui::SetNextWindowSize(ImVec2(vp->Size.x, status_bar_h));
  ImGui::PushStyleColor(ImGuiCol_WindowBg, theme::colors::kBgSurface);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(pad_x, pad_y));
  ImGui::Begin("##StatusBar", nullptr,
               ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                   ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoScrollbar |
                   ImGuiWindowFlags_NoSavedSettings);
  {
    const bool loaded = ctx.hasLoadedScene();
    const bool is_ds = ctx.isDatasetScene();
    const float btn_gap = 4.0f * dpi;

    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
    const float small_btn_h = std::min(status_bar_h - 6.0f * dpi, ImGui::GetTextLineHeight() + 6.0f * dpi);
    const float curves_w = is_ds ? theme::iconTextButtonWidth("曲线", small_btn_h) : 0.0f;
    const float perf_w = loaded ? theme::iconTextButtonWidth("性能", small_btn_h) : 0.0f;
    const float log_w = theme::iconTextButtonWidth("日志", small_btn_h);
    const float small_text_h = ImGui::GetTextLineHeight();
    const float mono_delta = ctx.fonts.mono ? theme::fontBaselineDelta(ctx.fonts.mono, theme::kFontSizeSmall) : 0.0f;
    ImGui::PopFont();

    const float insp_w = loaded ? small_btn_h : 0.0f;
    const float div_extra = loaded ? (10.0f * dpi) : 0.0f;
    const float right_total_w =
        (is_ds ? (curves_w + btn_gap) : 0.0f) +
        (loaded ? (perf_w + btn_gap) : 0.0f) +
        log_w +
        (loaded ? (div_extra + insp_w) : 0.0f);
    const float right_start_x = std::max(pad_x, vp->Size.x - right_total_w - pad_x);
    const float clip_right = vp->Pos.x + std::max(pad_x, right_start_x - 14.0f * dpi);
    const float btn_y = std::floor((status_bar_h - small_btn_h) * 0.5f + 0.5f);
    const float text_y = std::floor((status_bar_h - small_text_h) * 0.5f + 0.5f);
    const float mono_y = std::floor(text_y + mono_delta + 0.5f);

    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->PushClipRect(ImVec2(vp->Pos.x, status_bar_y), ImVec2(clip_right, status_bar_y + status_bar_h), true);

    ImGui::SetCursorPosY(text_y);
    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
    ImGui::TextColored(theme::colors::kTextSecondary, "%s", ctx.gpu_label.c_str());
    ImGui::PopFont();

    if (ctx.vram_total_gb > 0.1) {
      constexpr double kInvGiB = 1.0 / (1024.0 * 1024.0 * 1024.0);
      const auto& vb = ctx.vram_breakdown;
      ImGui::SameLine(0.0f, 0.0f);
      ImGui::SetCursorPosY(mono_y);
      if (ctx.fonts.mono) ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
      else ImGui::PushFont(nullptr, theme::kFontSizeSmall);

      ImGui::BeginGroup();
      if (vb.valid && vb.dxgi_valid) {
        const double proc_gb = static_cast<double>(vb.process_used_bytes) * kInvGiB;
        const double dev_gb = static_cast<double>(vb.device_used_bytes) * kInvGiB;
        const double tot_gb = static_cast<double>(vb.device_total_bytes) * kInvGiB;
        const double budget_gb = static_cast<double>(vb.process_budget_bytes) * kInvGiB;
        const bool vram_warn = (budget_gb > 0.1) ? (proc_gb / budget_gb > 0.88) : (dev_gb / tot_gb > 0.88);
        ImGui::TextColored(theme::colors::kTextMuted, "  ·  VRAM ");
        ImGui::SameLine(0.0f, 0.0f);
        ImGui::TextColored(vram_warn ? theme::colors::kWarning : theme::colors::kTextPrimary,
                           "%.1fG", proc_gb);
        ImGui::SameLine(0.0f, 0.0f);
        if (vp->Size.x >= 1120.0f * dpi) {
          ImGui::TextColored(theme::colors::kTextMuted, " (整卡 %.1f/%.1fG)", dev_gb, tot_gb);
        } else {
          ImGui::TextColored(theme::colors::kTextMuted, "/%.1fG", tot_gb);
        }
      } else {
        ImGui::TextColored(theme::colors::kTextMuted, "  ·  VRAM %.1f/%.1f GB", ctx.vram_used_gb, ctx.vram_total_gb);
      }
      ImGui::EndGroup();

      if (ImGui::IsItemHovered()) {
        if (loaded) {
          ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        }
        if (vb.valid) {
          const double proc_gb = static_cast<double>(vb.process_used_bytes) * kInvGiB;
          const double other_gb = static_cast<double>(vb.other_process_bytes) * kInvGiB;
          const double dev_gb = static_cast<double>(vb.device_used_bytes) * kInvGiB;
          const double tot_gb = static_cast<double>(vb.device_total_bytes) * kInvGiB;
          const double budget_gb = static_cast<double>(vb.process_budget_bytes) * kInvGiB;
          std::string tip = std::format("本进程 (GeosunSplat): {:.2f} GB", proc_gb);
          if (vb.dxgi_valid && budget_gb > 0.1) {
            tip += std::format(" / 预算 {:.1f} GB", budget_gb);
          }
          tip += std::format("\n其他进程显存: {:.2f} GB\n整卡已用: {:.2f} / {:.1f} GB",
                             other_gb, dev_gb, tot_gb);
          if (loaded) {
            tip += "\n点击展开「硬件与渲染性能」显存剖析";
          }
          ImGui::SetTooltip("%s", tip.c_str());
        }
      }
      if (loaded && ImGui::IsItemClicked(ImGuiMouseButton_Left)) {
        if (ctx.bottom_dock_open && !ctx.zen_mode && ctx.bottom_dock_tab == 1) {
          ctx.bottom_dock_open = false;
        } else {
          ctx.bottom_dock_open = true;
          ctx.zen_mode = false;
          ctx.bottom_dock_tab = 1;
        }
      }
      ImGui::PopFont();
    }

    ImGui::SameLine(0.0f, 0.0f);
    ImGui::SetCursorPosY(mono_y);
    if (ctx.fonts.mono) ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
    else ImGui::PushFont(nullptr, theme::kFontSizeSmall);
    const std::string splat_fmt = theme::formatCount(ctx.stats.splat_count);
    ImGui::TextColored(theme::colors::kTextMuted, "  ·  高斯 ");
    ImGui::SameLine(0.0f, 0.0f);
    ImGui::TextColored(theme::colors::kTextPrimary, "%s", splat_fmt.c_str());
    if (loaded && ctx.last_render_w > 0 && ctx.last_render_ms > 0.05) {
      const double vp_fps = 1000.0 / ctx.last_render_ms;
      ImGui::SameLine(0.0f, 0.0f);
      ImGui::TextColored(theme::colors::kTextMuted, "  ·  视口 %.1f ms (%.0f FPS)", ctx.last_render_ms, vp_fps);
    }
    ImGui::PopFont();

    if (ctx.stats.is_partitioned &&
        (ctx.stats.state == app::SessionState::Training || ctx.stats.state == app::SessionState::Paused)) {
      const int pct = std::clamp(
          static_cast<int>(std::lround(ctx.stats.partition_overall_progress * 100.0f)), 0, 100);
      const std::string part_msg =
          ctx.stats.partition_stage_label.empty()
              ? std::format("分块 · {}%", pct)
              : std::format("分块 · {} · {}%", ctx.stats.partition_stage_label, pct);
      ImGui::SameLine(0.0f, 14.0f * dpi);
      ImGui::SetCursorPosY(text_y);
      ImGui::PushFont(nullptr, theme::kFontSizeSmall);
      const float avail_w = std::max(0.0f, right_start_x - ImGui::GetCursorPosX() - 12.0f * dpi);
      const std::string clipped = truncateUtf8ToWidth(part_msg, avail_w);
      if (!clipped.empty()) {
        ImGui::TextColored(
            ctx.stats.state == app::SessionState::Paused ? theme::colors::kWarning : theme::colors::kAccent,
            "%s", clipped.c_str());
      }
      ImGui::PopFont();
    }

    if (ctx.export_status.active) {
      ImGui::SameLine(0.0f, 16.0f * dpi);
      ImGui::SetCursorPosY(text_y);
      ImGui::PushFont(nullptr, theme::kFontSizeSmall);
      const float avail_w = std::max(0.0f, right_start_x - ImGui::GetCursorPosX() - 12.0f * dpi);
      const std::string msg = std::format("{} ({:.0f}%)", ctx.export_status.label, ctx.export_status.progress * 100.0f);
      const std::string clipped = truncateUtf8ToWidth(msg, avail_w);
      if (!clipped.empty()) {
        ImGui::TextColored(theme::colors::kAccent, "%s", clipped.c_str());
      }
      ImGui::PopFont();
    }

#ifdef GSPLAT_ENABLE_MESH
    if (ctx.isMeshing()) {
      const auto snap = ctx.mesh_flow.snapshot();
      const int pct = std::clamp(static_cast<int>(std::lround(snap.percent)), 0, 100);
      const std::string pill_full = snap.cancel_requested
                                        ? std::string("Mesh: 正在取消...")
                                        : std::format("Mesh: {} {}%", mesh_stage_label_zh(snap.stage), pct);
      ImGui::SameLine(0.0f, 14.0f * dpi);
      ImGui::PushFont(nullptr, theme::kFontSizeSmall);
      const float avail_w = std::max(0.0f, right_start_x - ImGui::GetCursorPosX() - 12.0f * dpi);
      const float pill_pad_x = 9.0f * dpi;
      const float dot_slot = 12.0f * dpi;
      const float pill_h = small_btn_h;
      const std::string pill_txt = truncateUtf8ToWidth(pill_full, std::max(0.0f, avail_w - pill_pad_x * 2.0f - dot_slot));
      if (!pill_txt.empty() && avail_w >= 88.0f * dpi) {
        const ImVec2 tsz = ImGui::CalcTextSize(pill_txt.c_str());
        const float pill_w = std::min(avail_w, tsz.x + pill_pad_x * 2.0f + dot_slot);
        ImGui::SetCursorPosY(btn_y);
        const ImVec2 pmin = ImGui::GetCursorScreenPos();
        const ImVec2 pmax(pmin.x + pill_w, pmin.y + pill_h);
        const bool clicked = ImGui::InvisibleButton("##MeshProgressPill", ImVec2(pill_w, pill_h));
        const bool hovered = ImGui::IsItemHovered();
        if (hovered) {
          ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
          ImGui::SetTooltip("点击查看 Mesh / OSGB 生成进度或取消任务");
        }
        const float r = pill_h * 0.5f;
        const ImVec4 fill = hovered ? theme::colors::kBgInteractiveHover : theme::colors::kAccentMuted;
        const ImVec4 border = snap.cancel_requested ? theme::colors::kWarning : theme::colors::kAccentBorder;
        dl->AddRectFilled(pmin, pmax, theme::colors::u32(fill), r);
        dl->AddRect(pmin, pmax, theme::colors::u32(border), r, 0, 1.0f);
        const ImVec4 dot_col = snap.cancel_requested ? theme::colors::kWarning : theme::colors::kAccentHover;
        dl->AddCircleFilled(ImVec2(pmin.x + pill_pad_x + 2.5f * dpi, (pmin.y + pmax.y) * 0.5f),
                            3.0f * dpi, theme::colors::u32(dot_col), 10);
        dl->AddText(ImVec2(pmin.x + pill_pad_x + dot_slot, std::floor((pmin.y + pmax.y - tsz.y) * 0.5f + 0.5f)),
                    theme::colors::u32(hovered ? theme::colors::kTextPrimary : theme::colors::kAccentHover),
                    pill_txt.c_str());
        if (clicked) {
          open_mesh_modal(ctx);
        }
      }
      ImGui::PopFont();
    }
#endif

    dl->PopClipRect();

    float cur_rx = right_start_x;
    auto drawDockToggle = [&](const char* lbl, theme::IconType icon, float w, int tab_idx, const char* tooltip) {
      ImGui::SetCursorPos(ImVec2(cur_rx, btn_y));
      const bool active = ctx.bottom_dock_open && !ctx.zen_mode && ctx.bottom_dock_tab == tab_idx;
      if (theme::ghostIconTextButton(lbl, icon, ImVec2(w, small_btn_h), active)) {
        if (active) {
          ctx.bottom_dock_open = false;
        } else {
          ctx.bottom_dock_open = true;
          ctx.zen_mode = false;
          ctx.bottom_dock_tab = tab_idx;
        }
      }
      if (tooltip && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) {
        ImGui::SetTooltip("%s", tooltip);
      }
      cur_rx += w + btn_gap;
    };

    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
    if (is_ds) {
      drawDockToggle("曲线##SbCurvesBtn", theme::IconType::Chart, curves_w, 0, "展开/收起多维训练曲线");
    }
    if (loaded) {
      drawDockToggle("性能##SbPerfBtn", theme::IconType::Cpu, perf_w, 1, "展开/收起硬件与渲染性能");
    }
    drawDockToggle("日志##SbLogBtn", theme::IconType::Terminal, log_w, 2, "独立展开/收起底部实时日志 (`)");
    if (!(ctx.bottom_dock_open && !ctx.zen_mode && ctx.bottom_dock_tab == 2) &&
        (ctx.has_unread_err || ctx.has_unread_warn)) {
      const ImVec2 bmax = ImGui::GetItemRectMax();
      const ImVec2 bmin = ImGui::GetItemRectMin();
      const ImVec4 dot_col = ctx.has_unread_err ? theme::colors::kDanger : theme::colors::kWarning;
      ImGui::GetWindowDrawList()->AddCircleFilled(
          ImVec2(bmax.x - 4.0f * dpi, bmin.y + 4.0f * dpi),
          3.2f * dpi, theme::colors::u32(dot_col), 10);
    }
    ImGui::PopFont();

    if (loaded) {
      cur_rx += (div_extra - btn_gap);
      const float div_x = vp->Pos.x + cur_rx - 5.0f * dpi;
      dl->AddLine(
          ImVec2(div_x, status_bar_y + 7.0f * dpi),
          ImVec2(div_x, status_bar_y + status_bar_h - 7.0f * dpi),
          hairline_col, 1.0f);
      ImGui::SetCursorPos(ImVec2(cur_rx, btn_y));
      if (theme::ghostIconButton(
              "##SbInspectorBtn",
              theme::IconType::SidebarRight,
              "展开/收起右侧栏 (Ctrl+B)",
              ctx.inspector_open && !ctx.zen_mode,
              small_btn_h)) {
        ctx.inspector_open = !ctx.inspector_open;
        ctx.zen_mode = false;
      }
    }
  }
  ImGui::GetWindowDrawList()->AddLine(
      ImVec2(vp->Pos.x, status_bar_y),
      ImVec2(vp->Pos.x + vp->Size.x, status_bar_y),
      hairline_col, 1.0f);
  ImGui::End();
  ImGui::PopStyleVar(2);
  ImGui::PopStyleColor();
}

void draw_shortcuts_modal(GuiAppContext& ctx) {
  const float dpi = ctx.dpi_scale;

  bool toggle_close = false;
  if (ctx.show_shortcuts_modal) {
    if (ImGui::IsPopupOpen("快捷键速查##ShortcutsModal")) {
      toggle_close = true;
    } else {
      ImGui::OpenPopup("快捷键速查##ShortcutsModal");
    }
    ctx.show_shortcuts_modal = false;
  }
  if (theme::ModalScope modal("快捷键速查##ShortcutsModal", nullptr, 640.0f, dpi); modal) {
    if (ImGui::BeginTable("##TblShortcuts", 2, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) {
      ImGui::TableSetupColumn("Key", ImGuiTableColumnFlags_WidthFixed, 185.0f * dpi);
      ImGui::TableSetupColumn("Action", ImGuiTableColumnFlags_WidthStretch);
      const float mono_delta =
          ctx.fonts.mono ? std::floor(theme::fontBaselineDelta(ctx.fonts.mono, theme::kFontSizeMono) + 0.5f) : 0.0f;
      auto row = [&](const char* k, const char* desc) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::SetCursorPosY(ImGui::GetCursorPosY() + mono_delta);
        if (ctx.fonts.mono) ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeMono);
        ImGui::TextColored(theme::colors::kAccentHover, "%s", k);
        if (ctx.fonts.mono) ImGui::PopFont();
        ImGui::TableSetColumnIndex(1);
        ImGui::TextWrapped("%s", desc);
      };
      row("Ctrl + K", "打开全局命令面板（搜索命令 / 相机 / 参数页）");
      row("Ctrl + E", "切换 工作室模式 / 专家工作台");
      row("Ctrl + + / - / 0", "放大 / 缩小 / 重置界面缩放 (85% ~ 150%)");
      row("Z", "进入 / 退出纯净审片模式（全屏无 UI）");
      row("Space", "开始 / 暂停 / 继续训练");
      row("Tab", "切换 3D 视口 / GT 图像对比");
      row("1 ~ 6", "3D 视口切换 RGB / 深度 / 法线 / Alpha / 点云 / 环");
      row("[  /  ]", "上一张 / 下一张相机视角");
      row("H  /  F", "平滑归位到全景视角");
      row("左键拖拽", "围绕目标旋转视角（拖拽时浮层自动微淡化）");
      row("中键 / Shift+左键", "平移视口");
      row("WASD / QE", "第一人称漫游（Shift 加速 · Alt 慢速 · 右键+滚轮调速）");
      row("Ctrl + B", "展开 / 收起右侧栏");
      row("Ctrl + F", "展开专家工作台并聚焦参数搜索框");
      row("` (反引号)", "独立展开 / 收起底部实时日志终端");
      row("F1  /  ?", "打开 / 关闭此快捷键速查表");
      ImGui::EndTable();
    }
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();
    const float close_w = std::max(112.0f * dpi, ImGui::CalcTextSize("关闭").x + ImGui::GetStyle().FramePadding.x * 2.4f);
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, (ImGui::GetContentRegionAvail().x - close_w) * 0.5f));
    if (ImGui::Button("关闭", ImVec2(close_w, 0.0f)) ||
        ImGui::IsKeyPressed(ImGuiKey_Escape) ||
        (!ImGui::IsWindowAppearing() && toggle_close)) {
      ImGui::CloseCurrentPopup();
    }
    if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
  }
}

}  // namespace geosun::splat::gui
