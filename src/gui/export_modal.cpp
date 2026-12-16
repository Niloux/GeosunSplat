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
  if (!ctx.session.outputPath().empty()) {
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

}  // namespace

void open_export_modal(GuiAppContext& ctx, int initial_format_idx) {
  const auto ms = ctx.session.modelSummary();
  const auto& cfg = ctx.session.config();
  auto& st = ctx.export_modal;

  st.format_idx = std::clamp(initial_format_idx, 0, 1);
  st.strip_sb = cfg.sb_strip_on_export || (ms.sb_lobes <= 0);
  st.include_background = ms.has_skybox;
  write_path_buf(st.path_buf, default_export_path(ctx, ms, st.format_idx));
  st.inline_error.clear();
  st.open_requested = true;
}

void draw_export_modal(GuiAppContext& ctx) {
  auto& st = ctx.export_modal;
  if (st.open_requested) {
    ImGui::OpenPopup("导出模型##ExportModal");
    st.open_requested = false;
  }

  const ImGuiViewport* vp = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(vp->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
  const float dpi = ctx.dpi_scale;
  ImGui::SetNextWindowSize(ImVec2(540.0f * dpi, 0.0f), ImGuiCond_Appearing);

  bool modal_open = true;
  if (!ImGui::BeginPopupModal("导出模型##ExportModal", &modal_open, ImGuiWindowFlags_AlwaysAutoResize)) {
    return;
  }

  const auto ms = ctx.session.modelSummary();
  const bool is_sog = (st.format_idx == 1);
  const float label_col_w = 98.0f * dpi;
  const ImGuiStyle& style = ImGui::GetStyle();

  if (ImGui::BeginTable("##TblExportModal", 2, ImGuiTableFlags_SizingStretchProp)) {
    ImGui::TableSetupColumn("Label", ImGuiTableColumnFlags_WidthFixed, label_col_w);
    ImGui::TableSetupColumn("Control", ImGuiTableColumnFlags_WidthStretch);

    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(theme::colors::kTextSecondary, "导出格式");
    ImGui::TableSetColumnIndex(1);
    const int prev_fmt = st.format_idx;
    if (theme::segmentedToggle2("##ExportFmt", "PLY (.ply)", "SOG (.sog)", &st.format_idx) &&
        st.format_idx != prev_fmt) {
      const auto cur_path = utf8_to_path(st.path_buf);
      if (!cur_path.empty()) {
        write_path_buf(st.path_buf, replace_export_extension(cur_path, st.format_idx));
      }
      st.inline_error.clear();
    }

    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(theme::colors::kTextSecondary, "SB 剥离");
    ImGui::TableSetColumnIndex(1);
    const bool sb_available = (ms.sb_lobes > 0) && !is_sog;
    bool keep_sb = sb_available ? !st.strip_sb : false;
    ImGui::BeginDisabled(!sb_available);
    if (theme::toggleSwitch("##ExportSb", &keep_sb) && sb_available) {
      st.strip_sb = !keep_sb;
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    if (ms.sb_lobes <= 0) {
      ImGui::TextColored(theme::colors::kTextMuted, "当前模型不含 SB 系数 (SH0 漫反射)");
    } else if (is_sog) {
      ImGui::TextColored(theme::colors::kTextMuted, "SOG 固定导出标准 SH0 (不含 SB)");
    } else {
      ImGui::TextColored(theme::colors::kTextSecondary,
                         keep_sb ? "保留 Spherical Beta 镜面分量" : "剥离 SB 仅导出兼容标准 SH0");
    }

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
    if (ms.has_skybox) {
      ImGui::TextColored(theme::colors::kTextSecondary, "包含远景天空球高斯基元");
    } else {
      ImGui::TextColored(theme::colors::kTextMuted, "当前场景无天空背景");
    }

    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(theme::colors::kTextSecondary, "保存路径");
    ImGui::TableSetColumnIndex(1);
    const float browse_w = 82.0f * dpi;
    const float input_w = std::max(180.0f * dpi, ImGui::GetContentRegionAvail().x - browse_w - style.ItemSpacing.x);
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

    ImGui::EndTable();
  }

  if (!st.inline_error.empty()) {
    ImGui::Spacing();
    ImGui::TextColored(theme::colors::kDanger, "%s", st.inline_error.c_str());
  }

  ImGui::Spacing();
  ImGui::Separator();
  ImGui::Spacing();

  const bool is_training = (ctx.stats.state == app::SessionState::Training);
  if (is_training) {
    ImGui::TextDisabled("训练进行中，请先暂停或停止训练后再导出");
    ImGui::Spacing();
  }

  const float btn_w = 110.0f * dpi;
  const float total_btns_w = btn_w * 2.0f + style.ItemSpacing.x;
  ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, ImGui::GetContentRegionAvail().x - total_btns_w));
  if (ImGui::Button("取消", ImVec2(btn_w, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
    ImGui::CloseCurrentPopup();
  }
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
  theme::popButtonColors();
  ImGui::EndDisabled();

  ImGui::EndPopup();
}

}  // namespace geosun::splat::gui
