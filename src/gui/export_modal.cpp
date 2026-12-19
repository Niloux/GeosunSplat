/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "export_modal.hpp"

#include "app_context.hpp"
#include "core/path_utils.hpp"
#include "core/skybox_shell.hpp"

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
            std::transform(s.begin(), s.end(), s.begin(), [](const unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            return s;
        }

        std::filesystem::path replace_export_extension(const std::filesystem::path& path, const int format_idx) {
            if (path.empty()) {
                return {};
            }
            const std::string ext = (format_idx == 1) ? ".sog" : ".ply";
            std::filesystem::path updated = path;
            const std::string cur_ext = to_lower_ascii(geosun::splat::core::path_to_utf8(updated.extension()));
            if (cur_ext == ".ply" || cur_ext == ".sog") {
                updated.replace_extension(geosun::splat::core::utf8_to_path(ext));
            } else if (cur_ext.empty()) {
                updated += geosun::splat::core::utf8_to_path(ext);
            }
            return updated;
        }

        std::string sanitize_filename_stem(std::string stem) {
            if (stem.empty()) {
                return "splat";
            }
            for (char& ch : stem) {
                if (ch == '\\' || ch == '/' || ch == ':' || ch == '*' ||
                    ch == '?' || ch == '"' || ch == '<' || ch == '>' || ch == '|') {
                    ch = '_';
                }
            }
            return stem;
        }

        std::filesystem::path default_export_path(const GuiAppContext& ctx,
                                                  const geosun::splat::app::ModelSummary& ms,
                                                  const int format_idx) {
            const auto& params = ctx.session.params();
            std::filesystem::path dir;
            if (!params.dataset.output_path.empty()) {
                dir = params.dataset.output_path;
            } else if (!params.dataset.data_path.empty()) {
                dir = params.dataset.data_path;
            } else {
                std::error_code ec;
                dir = std::filesystem::current_path(ec);
            }

            std::string stem;
            if (!params.dataset.output_name.empty()) {
                stem = params.dataset.output_stem();
            } else if (!ms.source_name.empty()) {
                const auto src_path = geosun::splat::core::utf8_to_path(ms.source_name);
                const std::string src_stem = geosun::splat::core::path_to_utf8(src_path.stem());
                stem = src_stem.empty() ? ms.source_name : src_stem;
            } else {
                stem = "splat";
            }
            stem = sanitize_filename_stem(std::move(stem));
            const std::string ext = (format_idx == 1) ? ".sog" : ".ply";
            return dir / geosun::splat::core::utf8_to_path(stem + ext);
        }

        void write_path_buf(char (&buf)[1024], const std::filesystem::path& p) {
            const std::string utf8 = geosun::splat::core::path_to_utf8(p);
            std::snprintf(buf, sizeof(buf), "%s", utf8.c_str());
        }

    } // namespace

    void open_export_modal(GuiAppContext& ctx, const int initial_format_idx) {
        const auto ms = ctx.session.modelSummary();
        const auto& params = ctx.session.params();
        auto& st = ctx.export_modal;

        st.format_idx = std::clamp(initial_format_idx, 0, 1);
        st.include_sb = (ms.sb_lobes > 0) && !params.optimization.sb_strip_on_export;
        st.include_background = ms.has_skybox && params.optimization.export_background;
        st.sog_iterations = std::clamp(params.sog_iterations, 1, 50);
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

            // 1. Output format
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(theme::colors::kTextSecondary, "导出格式");
            ImGui::TableSetColumnIndex(1);
            const int prev_fmt = st.format_idx;
            if (theme::segmentedToggle2("##ExportFmt", "PLY (.ply)", "SOG (.sog)", &st.format_idx) &&
                st.format_idx != prev_fmt) {
                const auto cur_path = geosun::splat::core::utf8_to_path(st.path_buf);
                if (!cur_path.empty()) {
                    write_path_buf(st.path_buf, replace_export_extension(cur_path, st.format_idx));
                }
                st.inline_error.clear();
            }

            // 2. SH degree (locked to SH0 on export)
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(theme::colors::kTextSecondary, "SH 阶数");
            ImGui::TableSetColumnIndex(1);
            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(theme::colors::kTextMuted, "SH 0（导出已锁定为 SH0）");

            // 3. Spherical Beta (SB)
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(theme::colors::kTextSecondary, "SB 系数");
            ImGui::TableSetColumnIndex(1);
            const bool sb_available = (ms.sb_lobes > 0) && !is_sog;
            bool display_sb = sb_available ? st.include_sb : false;
            ImGui::BeginDisabled(!sb_available);
            if (theme::toggleSwitch("##ExportSb", &display_sb) && sb_available) {
                st.include_sb = display_sb;
            }
            ImGui::EndDisabled();
            ImGui::SameLine();
            ImGui::AlignTextToFramePadding();
            if (ms.sb_lobes <= 0) {
                ImGui::TextColored(theme::colors::kTextMuted, "当前模型不含 SB 系数");
            } else if (is_sog) {
                ImGui::TextColored(theme::colors::kTextMuted, "仅 PLY 支持 SB (SOG v2 仅导出 SH)");
            } else {
                ImGui::TextColored(theme::colors::kTextSecondary, "保留全部 %d 个 Spherical Beta 瓣", ms.sb_lobes);
            }

            // 4. Merged Skybox Background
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
                ImGui::TextColored(theme::colors::kTextSecondary, "与前景合并导出到同一文件");
            } else {
                ImGui::TextColored(theme::colors::kTextMuted, "当前场景无天空背景");
            }

            // 5. SOG k-means iterations (SOG only)
            if (is_sog) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::AlignTextToFramePadding();
                ImGui::TextColored(theme::colors::kTextSecondary, "SOG 迭代");
                ImGui::TableSetColumnIndex(1);
                ImGui::SetNextItemWidth(220.0f * dpi);
                ImGui::SliderInt("##ExportSogIter", &st.sog_iterations, 1, 50);
            }

            // 6. Save Path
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
                const auto cur = geosun::splat::core::utf8_to_path(st.path_buf);
                const std::string cur_name = cur.filename().empty()
                                                 ? (is_sog ? "splat.sog" : "splat.ply")
                                                 : geosun::splat::core::path_to_utf8(cur.filename());
                const std::wstring w_name = geosun::splat::core::utf8_to_wstring(cur_name);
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

        const bool is_training = (ctx.stats.state == geosun::splat::app::SessionState::Training);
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
            std::filesystem::path out_path = geosun::splat::core::utf8_to_path(st.path_buf);
            if (out_path.empty()) {
                st.inline_error = "请填写或选择导出文件路径";
            } else {
                if (!out_path.has_extension()) {
                    out_path += is_sog ? ".sog" : ".ply";
                    write_path_buf(st.path_buf, out_path);
                }
                geosun::splat::app::ExportRequest req{
                    .format = is_sog ? geosun::splat::core::param::OutputFormat::SOG
                                     : geosun::splat::core::param::OutputFormat::PLY,
                    .path = std::move(out_path),
                    .options = {
                        .include_sb = !is_sog && (ms.sb_lobes > 0) && st.include_sb,
                        .include_background = ms.has_skybox && st.include_background,
                    },
                    .sog_iterations = st.sog_iterations,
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

} // namespace geosun::splat::gui
