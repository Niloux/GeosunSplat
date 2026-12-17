/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/export_modal.hpp"

#include "base/platform.hpp"
#include "gui/app_context.hpp"
#include "gui/theme.hpp"

#include <imgui.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <format>
#include <string>

namespace geosun::splat::gui {

namespace {

std::string to_lower_ascii(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return s;
}

std::filesystem::path replace_export_extension(const std::filesystem::path& path, int format_idx) {
  if (path.empty()) return {};
  const std::string ext = (format_idx == 1) ? ".sog" : ".ply";
  std::filesystem::path updated = path;
  const std::string cur_ext = to_lower_ascii(path_to_utf8(updated.extension()));
  if (cur_ext == ".ply" || cur_ext == ".sog") {
    updated.replace_extension(utf8_to_path(ext));
  } else if (cur_ext.empty()) {
    updated += utf8_to_path(ext);
  }
  return updated;
}

std::string sanitize_filename_stem(std::string stem) {
  if (stem.empty()) return "splats";
  for (char& ch : stem) {
    if (ch == '\\' || ch == '/' || ch == ':' || ch == '*' ||
        ch == '?' || ch == '"' || ch == '<' || ch == '>' || ch == '|') {
      ch = '_';
    }
  }
  return stem;
}

std::filesystem::path default_export_path(
    const GuiAppContext& ctx,
    const app::ModelSummary& ms,
    int format_idx) {
  std::filesystem::path dir;
  if (const auto last_run = ctx.session.lastRunOutputDir(); !last_run.empty()) {
    dir = last_run;
  } else if (!ctx.session.outputPath().empty()) {
    dir = ctx.session.outputPath();
  } else if (!ctx.session.dataPath().empty()) {
    dir = ctx.session.dataPath();
  } else {
    std::error_code ec;
    dir = std::filesystem::current_path(ec);
  }

  std::string stem;
  if (!ctx.session.outputName().empty()) {
    stem = ctx.session.outputName();
  } else if (!ms.source_name.empty()) {
    const auto src_path = utf8_to_path(ms.source_name);
    const std::string src_stem = path_to_utf8(src_path.stem());
    stem = src_stem.empty() ? ms.source_name : src_stem;
  } else {
    stem = "splats";
  }
  stem = sanitize_filename_stem(std::move(stem));
  const std::string ext = (format_idx == 1) ? ".sog" : ".ply";
  return dir / utf8_to_path(stem + ext);
}

void write_path_buf(char (&buf)[1024], const std::filesystem::path& p) {
  const std::string utf8 = path_to_utf8(p);
  std::snprintf(buf, sizeof(buf), "%s", utf8.c_str());
}

std::string estimateExportSize(int64_t splats, bool is_sog, bool include_bg) {
  if (splats <= 0) return "—";
  const int64_t total_splats = splats + (include_bg ? 2048 : 0);
  // PLY always exports standard SH0 (17 floats = 68 B/splat); SOG uses Morton-sorted WebP (~8.5 B/splat).
  const double bytes_per_splat = is_sog ? 8.5 : 68.0;
  const double mb = (static_cast<double>(total_splats) * bytes_per_splat) / (1024.0 * 1024.0);
  if (mb >= 1024.0) return std::format("~{:.2f} GB", mb / 1024.0);
  return std::format("~{:.0f} MB", std::max(1.0, mb));
}

}  // namespace

void open_export_modal(GuiAppContext& ctx, int initial_format_idx) {
  const auto ms = ctx.session.modelSummary();
  auto& st = ctx.export_modal;

  st.format_idx = std::clamp(initial_format_idx, 0, 1);
  st.strip_sb = true;  // PLY and SOG both export standard diffuse SH0
  st.include_background = ms.has_skybox;
  write_path_buf(st.path_buf, default_export_path(ctx, ms, st.format_idx));
  st.inline_error.clear();
  st.open_requested = true;
}

void draw_export_modal(GuiAppContext& ctx) {
  auto& st = ctx.export_modal;
  if (st.open_requested) {
    ImGui::OpenPopup("导出 3DGS 模型##ExportModal");
    st.open_requested = false;
  }

  const float dpi = ctx.dpi_scale;
  bool modal_open = true;
  theme::ModalScope modal("导出 3DGS 模型##ExportModal", &modal_open, 600.0f, dpi);
  if (!modal) {
    return;
  }

  const auto ms = ctx.session.modelSummary();
  const bool is_sog = (st.format_idx == 1);
  const ImGuiStyle& style = ImGui::GetStyle();
  const float avail_w = ImGui::GetContentRegionAvail().x;

  // 1. 3-column Model Summary Strip
  const float kpi_gap = style.ItemSpacing.x;
  const float tile_w = (avail_w - kpi_gap * 2.0f) / 3.0f;
  const std::string cnt_s = theme::formatCount(ms.splat_count);
  const std::string sh_s = ms.sb_lobes > 0 ? std::format("SH{} + SB {}", ms.sh_degree, ms.sb_lobes)
                                           : std::format("SH{} 漫反射", ms.sh_degree);
  const std::string est_s = estimateExportSize(ms.splat_count, is_sog, ms.has_skybox && st.include_background);
  theme::kpiTile("活跃高斯", cnt_s.c_str(), ctx.fonts.mono, theme::colors::kTextPrimary, tile_w);
  ImGui::SameLine(0.0f, kpi_gap);
  theme::kpiTile("光照表示", sh_s.c_str(), ctx.fonts.mono, theme::colors::kInfo, tile_w);
  ImGui::SameLine(0.0f, kpi_gap);
  theme::kpiTile("预估体积", est_s.c_str(), ctx.fonts.mono, theme::colors::kAccent, tile_w);

  ImGui::Spacing();

  // 2. Two Visual Format Cards (PLY vs SOG) — dynamic wrapped height so text never overflows
  constexpr const char* kPlyTitle = "标准 PLY (.ply)";
  constexpr const char* kPlyDesc = "全精度 SH0 通用格式，兼容主流 3DGS 查看器";
  constexpr const char* kSogTitle = "压缩 SOG (.sog)";
  constexpr const char* kSogDesc = "体积缩小约 8x，适合网页与交付分发";

  const float card_w = (avail_w - kpi_gap) * 0.5f;
  const float card_pad_x = 13.0f * dpi;
  const float card_pad_y = 11.0f * dpi;
  const float card_inner_w = std::max(80.0f * dpi, card_w - card_pad_x * 2.0f);

  if (ctx.fonts.ui_semibold) ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
  const float title_h = ImGui::GetTextLineHeight();
  if (ctx.fonts.ui_semibold) ImGui::PopFont();

  ImGui::PushFont(nullptr, theme::kFontSizeSmall);
  const float desc_h_ply = ImGui::CalcTextSize(kPlyDesc, nullptr, false, card_inner_w).y;
  const float desc_h_sog = ImGui::CalcTextSize(kSogDesc, nullptr, false, card_inner_w).y;
  ImGui::PopFont();

  const float title_desc_gap = 6.0f * dpi;
  const float card_h = std::max(76.0f * dpi, card_pad_y * 2.0f + title_h + title_desc_gap + std::max(desc_h_ply, desc_h_sog));

  auto drawFormatCard = [&](const char* id, const char* title, const char* desc, int idx) {
    const bool sel = (st.format_idx == idx);
    const ImVec2 pmin = ImGui::GetCursorScreenPos();
    const ImVec2 pmax(pmin.x + card_w, pmin.y + card_h);
    const bool clicked = ImGui::InvisibleButton(id, ImVec2(card_w, card_h));
    const bool hovered = ImGui::IsItemHovered();
    if (hovered) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float r = 7.0f * dpi;
    dl->AddRectFilled(pmin, pmax,
                      theme::colors::u32(sel ? theme::colors::kAccentMuted
                                             : (hovered ? theme::colors::kBgInteractive : theme::colors::kBgCanvas)),
                      r);
    dl->AddRect(pmin, pmax,
                theme::colors::u32(sel ? theme::colors::kAccentBorder
                                       : (hovered ? theme::colors::kBorderStrong : theme::colors::kBorderSubtle)),
                r, 0, 1.0f);

    dl->PushClipRect(pmin, pmax, true);
    if (ctx.fonts.ui_semibold) ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
    dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(),
                ImVec2(pmin.x + card_pad_x, pmin.y + card_pad_y),
                theme::colors::u32(theme::colors::kTextPrimary), title, nullptr, card_inner_w);
    if (ctx.fonts.ui_semibold) ImGui::PopFont();

    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
    dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(),
                ImVec2(pmin.x + card_pad_x, pmin.y + card_pad_y + title_h + title_desc_gap),
                theme::colors::u32(theme::colors::kTextSecondary), desc, nullptr, card_inner_w);
    ImGui::PopFont();
    dl->PopClipRect();

    if (clicked && st.format_idx != idx) {
      st.format_idx = idx;
      const auto cur_path = utf8_to_path(st.path_buf);
      if (!cur_path.empty()) {
        write_path_buf(st.path_buf, replace_export_extension(cur_path, st.format_idx));
      }
      st.inline_error.clear();
    }
  };
  drawFormatCard("##FmtCardPly", kPlyTitle, kPlyDesc, 0);
  ImGui::SameLine(0.0f, kpi_gap);
  drawFormatCard("##FmtCardSog", kSogTitle, kSogDesc, 1);

  ImGui::Spacing();

  // 3. Export Switches & Path
  const float label_col_w = 104.0f * dpi;
  if (ImGui::BeginTable("##TblExportModal", 2, ImGuiTableFlags_SizingStretchProp)) {
    ImGui::TableSetupColumn("Label", ImGuiTableColumnFlags_WidthFixed, label_col_w);
    ImGui::TableSetupColumn("Control", ImGuiTableColumnFlags_WidthStretch);

    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(theme::colors::kTextSecondary, "光照格式");
    ImGui::TableSetColumnIndex(1);
    ImGui::AlignTextToFramePadding();
    ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kTextMuted);
    if (ms.sb_lobes > 0) {
      ImGui::TextWrapped("PLY / SOG 固定导出标准 SH0 (完整 SB 请保存 .gsckpt)");
    } else {
      ImGui::TextWrapped("标准 SH0 漫反射");
    }
    ImGui::PopStyleColor();

    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(theme::colors::kTextSecondary, "天空背景");
    ImGui::TableSetColumnIndex(1);
    bool display_bg = ms.has_skybox ? st.include_background : false;
    ImGui::BeginDisabled(!ms.has_skybox);
    if (theme::toggleSwitch("##ExportBg", &display_bg) && ms.has_skybox) {
      st.include_background = display_bg;
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::PushStyleColor(ImGuiCol_Text, ms.has_skybox ? theme::colors::kTextSecondary : theme::colors::kTextMuted);
    ImGui::TextWrapped("%s", ms.has_skybox ? "包含远景天空球高斯基元" : "当前场景无天空背景");
    ImGui::PopStyleColor();

    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(theme::colors::kTextSecondary, "保存路径");
    ImGui::TableSetColumnIndex(1);
    const float browse_w = std::max(78.0f * dpi, ImGui::CalcTextSize("浏览").x + style.FramePadding.x * 2.2f);
    const float input_w = std::max(160.0f * dpi, ImGui::GetContentRegionAvail().x - browse_w - style.ItemSpacing.x);
    ImGui::SetNextItemWidth(input_w);
    if (ImGui::InputText("##ExportPath", st.path_buf, sizeof(st.path_buf))) {
      st.inline_error.clear();
    }
    ImGui::SameLine();
    if (ImGui::Button("浏览", ImVec2(browse_w, 0.0f))) {
      const auto cur = utf8_to_path(st.path_buf);
      const std::string cur_name = cur.filename().empty()
                                       ? (is_sog ? "splats.sog" : "splats.ply")
                                       : path_to_utf8(cur.filename());
      const std::wstring w_name = utf8_to_wstring(cur_name);
      std::filesystem::path picked;
      if (is_sog) {
        picked = D3D11Host::pickSaveFile(
            ctx.host.hwnd(), L"导出压缩 SOG", L"SOG 档案 (*.sog)", L"*.sog", L"sog", w_name.c_str());
      } else {
        picked = D3D11Host::pickSaveFile(
            ctx.host.hwnd(), L"导出 3DGS PLY", L"PLY 点云/高斯 (*.ply)", L"*.ply", L"ply", w_name.c_str());
      }
      if (!picked.empty()) {
        write_path_buf(st.path_buf, picked);
        st.inline_error.clear();
      }
    }
    if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);

    ImGui::EndTable();
  }

  if (!st.inline_error.empty()) {
    ImGui::Spacing();
    ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kDanger);
    ImGui::TextWrapped("%s", st.inline_error.c_str());
    ImGui::PopStyleColor();
  }

  ImGui::Spacing();
  ImGui::Separator();
  ImGui::Spacing();

  const bool is_training = (ctx.stats.state == app::SessionState::Training);
  if (is_training) {
    ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kWarning);
    ImGui::TextWrapped("训练进行中，请先暂停或停止训练后再导出。");
    ImGui::PopStyleColor();
    ImGui::Spacing();
  }

  const float btn_w = std::max(114.0f * dpi, ImGui::CalcTextSize("开始导出").x + style.FramePadding.x * 2.4f);
  const float total_btns_w = btn_w * 2.0f + style.ItemSpacing.x;
  ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, ImGui::GetContentRegionAvail().x - total_btns_w));
  if (ImGui::Button("取消", ImVec2(btn_w, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
    ImGui::CloseCurrentPopup();
  }
  if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
  ImGui::SameLine();

  const bool can_export = ctx.session.hasSplats() && !is_training && !ctx.export_status.active && !ctx.loading_status.active;
  ImGui::BeginDisabled(!can_export);
  theme::pushPrimaryButtonColors();
  if (ImGui::Button("开始导出", ImVec2(btn_w, 0.0f))) {
    std::filesystem::path out_path = utf8_to_path(st.path_buf);
    if (out_path.empty()) {
      st.inline_error = "请填写或选择导出文件路径";
    } else {
      if (!out_path.has_extension()) {
        out_path += is_sog ? ".sog" : ".ply";
        write_path_buf(st.path_buf, out_path);
      }
      app::ExportRequest req{
          .format = is_sog ? app::ExportFormat::SOG : app::ExportFormat::PLY,
          .path = std::move(out_path),
          .strip_sb = st.strip_sb,
          .include_background = ms.has_skybox && st.include_background,
      };
      std::string err;
      if (ctx.session.startExport(req, err)) {
        ImGui::CloseCurrentPopup();
      } else {
        st.inline_error = err;
      }
    }
  }
  if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
  theme::popButtonColors();
  ImGui::EndDisabled();
}

}  // namespace geosun::splat::gui
