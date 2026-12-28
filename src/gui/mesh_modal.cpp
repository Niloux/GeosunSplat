/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/mesh_modal.hpp"

#ifdef GSPLAT_ENABLE_MESH

#include "app/run_artifacts.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "gui/app_context.hpp"
#include "gui/gui_helpers.hpp"
#include "gui/mesh_flow.hpp"
#include "gui/theme.hpp"
#include "mesh/io/tile_shard_store.hpp"
#include "mesh/mesh_settings.hpp"

#include <imgui.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <optional>
#include <string>
#include <string_view>

namespace geosun::splat::gui {

    namespace {

        constexpr const char* kMeshPopupId = "生成 Mesh / OSGB##MeshModal";

        std::string to_lower_ascii(std::string s) {
            for (char& c : s) {
                c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            }
            return s;
        }

        template <size_t N>
        void write_utf8_buf(char (&buf)[N], const std::string& s) {
            std::snprintf(buf, N, "%s", s.c_str());
        }

        template <size_t N>
        void write_path_buf(char (&buf)[N], const std::filesystem::path& p) {
            write_utf8_buf(buf, core::path_to_utf8(p));
        }

        mesh::MeshOutputFormat format_from_idx(const int idx) noexcept {
            switch (idx) {
            case 1:
                return mesh::MeshOutputFormat::Ply;
            case 2:
                return mesh::MeshOutputFormat::Both;
            default:
                return mesh::MeshOutputFormat::Osgb;
            }
        }

        mesh::MeshQualityPreset preset_from_idx(const int idx) noexcept {
            switch (idx) {
            case 0:
                return mesh::MeshQualityPreset::Fast;
            case 2:
                return mesh::MeshQualityPreset::High;
            default:
                return mesh::MeshQualityPreset::Balanced;
            }
        }

        void apply_preset_to_modal(GuiAppContext::MeshModalState& st, const int preset_idx) {
            st.preset_idx = std::clamp(preset_idx, 0, 2);
            const auto s = mesh::SplatMeshSettings::from_preset(preset_from_idx(st.preset_idx));
            st.texture_size = s.texture_size;
            st.extract_max_width = s.extract_max_width;
            st.texture_max_width = s.texture_max_width;
        }

        std::filesystem::path default_mesh_output_path(const GuiAppContext& ctx, const int format_idx) {
            std::filesystem::path dir;
            if (const auto last_run = ctx.session.active_output_dir(); !last_run.empty()) {
                dir = last_run;
            } else if (const auto cur_out = ctx.currentOutputDir(); !cur_out.empty()) {
                dir = cur_out;
            } else if (!ctx.session.params().dataset.data_path.empty()) {
                dir = ctx.session.params().dataset.data_path;
            } else {
                std::error_code ec;
                dir = std::filesystem::current_path(ec);
            }

            std::string stem;
            if (!ctx.session.params().dataset.output_name.empty()) {
                stem = ctx.session.params().dataset.output_name;
            } else if (!ctx.run_options.output_stem.empty()) {
                stem = ctx.run_options.output_stem;
            } else if (const std::string src_title = ctx.session.sourceTitle(); !src_title.empty()) {
                const auto src_path = core::utf8_to_path(src_title);
                const std::string src_stem = core::path_to_utf8(src_path.stem());
                stem = src_stem.empty() ? src_title : src_stem;
            } else {
                stem = "model";
            }
            stem = app::RunArtifacts::sanitize_output_stem(std::move(stem));
            if (format_idx == 1) {
                return dir / core::utf8_to_path(stem + "_mesh.ply");
            }
            return dir / core::utf8_to_path(stem + "_osgb");
        }

        std::filesystem::path retarget_output_path_for_format(
            const std::filesystem::path& current,
            const int new_format_idx) {
            if (current.empty()) {
                return {};
            }
            const std::string ext = to_lower_ascii(core::path_to_utf8(current.extension()));
            const std::filesystem::path parent = current.parent_path();
            std::string stem = core::path_to_utf8(current.stem());
            if (new_format_idx == 1) {
                if (ext == ".ply") {
                    return current;
                }
                constexpr std::string_view kOsgbSuffix = "_osgb";
                if (stem.ends_with(kOsgbSuffix) && stem.size() > kOsgbSuffix.size()) {
                    stem.resize(stem.size() - kOsgbSuffix.size());
                }
                return parent / core::utf8_to_path(stem + "_mesh.ply");
            }
            if (ext == ".ply") {
                constexpr std::string_view kMeshSuffix = "_mesh";
                if (stem.ends_with(kMeshSuffix) && stem.size() > kMeshSuffix.size()) {
                    stem.resize(stem.size() - kMeshSuffix.size());
                }
                return parent / core::utf8_to_path(stem + "_osgb");
            }
            return current;
        }

        std::optional<glm::dvec3> parse_origin_xyz(std::string_view text, std::string& error_out) {
            auto trim = [](std::string_view sv) {
                while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) {
                    sv.remove_prefix(1);
                }
                while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) {
                    sv.remove_suffix(1);
                }
                return sv;
            };
            text = trim(text);
            if (text.empty()) {
                return std::nullopt;
            }
            double vals[3]{};
            size_t pos = 0;
            for (int i = 0; i < 3; ++i) {
                const size_t comma = text.find(',', pos);
                if (i < 2 && comma == std::string_view::npos) {
                    error_out = "SRSOrigin 格式须为 x,y,z（例如 0,0,0）";
                    return std::nullopt;
                }
                if (i == 2 && comma != std::string_view::npos) {
                    error_out = "SRSOrigin 只能包含 3 个数值 (x,y,z)";
                    return std::nullopt;
                }
                const std::string_view part =
                    trim((i < 2) ? text.substr(pos, comma - pos) : text.substr(pos));
                if (part.empty()) {
                    error_out = "SRSOrigin 存在空分量，格式须为 x,y,z";
                    return std::nullopt;
                }
                const std::string token(part);
                char* endp = nullptr;
                vals[i] = std::strtod(token.c_str(), &endp);
                if (endp != token.c_str() + token.size() || !std::isfinite(vals[i])) {
                    error_out = "SRSOrigin 包含无效数字，格式须为 x,y,z";
                    return std::nullopt;
                }
                pos = (i < 2) ? (comma + 1) : text.size();
            }
            return glm::dvec3{vals[0], vals[1], vals[2]};
        }

        int texture_size_to_idx(const int tex_size) noexcept {
            switch (tex_size) {
            case 512:
                return 0;
            case 1024:
                return 1;
            case 2048:
                return 2;
            case 4096:
                return 3;
            case 8192:
                return 4;
            default:
                return 2;
            }
        }

        int idx_to_texture_size(const int idx) noexcept {
            constexpr int kSizes[5] = {512, 1024, 2048, 4096, 8192};
            return kSizes[std::clamp(idx, 0, 4)];
        }

    } // namespace

    void open_mesh_modal(GuiAppContext& ctx) {
        auto& st = ctx.mesh_modal;
        if (ctx.mesh_flow.active()) {
            st.minimized = false;
            st.open_requested = true;
            return;
        }

        if (!st.initialized) {
            st.format_idx = 0;
            apply_preset_to_modal(st, 1);
            st.osgb_write_metadata = true;
            write_utf8_buf(st.osgb_srs_buf, "ENU:0,0");
            st.osgb_origin_buf[0] = '\0';
            st.initialized = true;
        }

        // Prefill model source: prefer active partition tiles_manifest.json (streaming low-VRAM),
        // else use in-memory session splats if non-RAD, else switch to file picker mode.
        {
            std::error_code ec;
            const auto active_manifest = ctx.session.activeTilesManifestPath();
            if (!active_manifest.empty() && core::native_fs::is_regular_file(active_manifest, ec)) {
                st.use_model_file = true;
                write_path_buf(st.model_source_buf, active_manifest);
            } else if (ctx.session.hasSplats() && !ctx.session.hasStreamingRadPreview()) {
                st.use_model_file = false;
                st.model_source_buf[0] = '\0';
            } else {
                st.use_model_file = true;
            }
        }

        // Prefill dataset path from active session (keep user's previous choice when standalone has none).
        const auto session_data = ctx.session.params().dataset.data_path;
        if (!session_data.empty()) {
            write_path_buf(st.dataset_buf, session_data);
        }
        write_path_buf(st.output_buf, default_mesh_output_path(ctx, st.format_idx));
        st.show_advanced = ctx.lab_mode;
        st.inline_error.clear();
        st.has_completion = false;
        st.completed_preview_path.clear();
        st.completed_action_dir.clear();
        st.completed_summary.clear();
        st.minimized = false;
        st.close_requested = false;
        st.open_requested = true;
    }

    void draw_mesh_modal(GuiAppContext& ctx) {
        auto& st = ctx.mesh_modal;
        if (st.open_requested) {
            ImGui::OpenPopup(kMeshPopupId);
            st.open_requested = false;
        }

        const float dpi = ctx.dpi_scale;
        bool modal_open = true;
        theme::ModalScope modal(kMeshPopupId, &modal_open, 640.0f, dpi);
        if (!modal) {
            if (ctx.mesh_flow.active()) {
                st.minimized = true;
            }
            return;
        }

        if (st.close_requested) {
            st.close_requested = false;
            ImGui::CloseCurrentPopup();
            return;
        }

        const bool meshing = ctx.mesh_flow.active();
        if (!modal_open) {
            if (meshing) {
                st.minimized = true;
            }
            ImGui::CloseCurrentPopup();
            return;
        }

        const ImGuiStyle& style = ImGui::GetStyle();
        const float avail_w = ImGui::GetContentRegionAvail().x;

        if (meshing) {
            const auto snap = ctx.mesh_flow.snapshot();
            const float kpi_gap = style.ItemSpacing.x;
            const float tile_w = (avail_w - kpi_gap * 2.0f) / 3.0f;
            const std::string pct_s = std::format("{:.0f}%", snap.percent);
            const std::string elapsed_s = formatDuration(snap.elapsed_seconds);

            theme::kpiTile("当前阶段", mesh_stage_label_zh(snap.stage), nullptr, theme::colors::kInfo, tile_w);
            ImGui::SameLine(0.0f, kpi_gap);
            theme::kpiTile("进度", pct_s.c_str(), ctx.fonts.mono, theme::colors::kAccent, tile_w);
            ImGui::SameLine(0.0f, kpi_gap);
            theme::kpiTile("已用时间", elapsed_s.c_str(), ctx.fonts.mono, theme::colors::kTextPrimary, tile_w);

            ImGui::Spacing();
            theme::slimProgressBar(std::clamp(snap.percent * 0.01f, 0.0f, 1.0f), 7.0f * dpi, !snap.cancel_requested);

            ImGui::Spacing();
            const float spin_r = 5.5f * dpi;
            const ImVec2 sp = ImGui::GetCursorScreenPos();
            const float lh = ImGui::GetTextLineHeight();
            theme::drawSpinner(
                ImGui::GetWindowDrawList(),
                ImVec2(sp.x + spin_r + 1.0f * dpi, sp.y + lh * 0.5f),
                spin_r, 1.7f * dpi, ImGui::GetTime(),
                theme::colors::u32(snap.cancel_requested ? theme::colors::kWarning : theme::colors::kAccentHover));
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + spin_r * 2.0f + 9.0f * dpi);
            ImGui::TextWrapped("%s", snap.message.empty() ? "正在处理..." : snap.message.c_str());

            ImGui::Spacing();
            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
            const std::string out_utf8 = core::path_to_utf8(snap.output_path);
            ImGui::TextColored(theme::colors::kTextMuted, "输出: %s",
                               theme::elideMiddleUtf8(out_utf8, avail_w - 48.0f * dpi, 0.55f).c_str());
            ImGui::TextColored(theme::colors::kTextMuted, "提示: 可收起弹窗至后台运行，点击底部状态栏进度胶囊可随时返回查看或取消。");
            ImGui::PopFont();

            ImGui::Spacing();
            ImGui::Separator();
            ImGui::Spacing();

            const float hide_w = std::max(114.0f * dpi, ImGui::CalcTextSize("收起至后台").x + style.FramePadding.x * 2.2f);
            const float cancel_w = std::max(108.0f * dpi, ImGui::CalcTextSize("正在取消...").x + style.FramePadding.x * 2.2f);
            const float total_w = hide_w + style.ItemSpacing.x + cancel_w;
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, avail_w - total_w));

            if (ImGui::Button("收起至后台##MeshHide", ImVec2(hide_w, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
                st.minimized = true;
                ImGui::CloseCurrentPopup();
            }
            if (ImGui::IsItemHovered())
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);

            ImGui::SameLine();
            ImGui::BeginDisabled(snap.cancel_requested);
            theme::pushDangerButtonColors();
            if (ImGui::Button(snap.cancel_requested ? "正在取消...##MeshCanceling" : "取消任务##MeshCancel",
                              ImVec2(cancel_w, 0.0f))) {
                ctx.mesh_flow.requestCancel();
            }
            if (ImGui::IsItemHovered())
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            theme::popButtonColors();
            ImGui::EndDisabled();
            return;
        }

        if (st.has_completion && !meshing) {
            theme::statusBadge("生成完成", theme::colors::kSuccess);
            ImGui::Spacing();
            if (ctx.fonts.ui_semibold)
                ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
            ImGui::TextWrapped("%s", st.completed_summary.empty() ? "Mesh / OSGB 生成完成" : st.completed_summary.c_str());
            if (ctx.fonts.ui_semibold)
                ImGui::PopFont();
            ImGui::Spacing();
            const std::string preview_utf8 = core::path_to_utf8(st.completed_preview_path);
            if (!preview_utf8.empty()) {
                ImGui::TextColored(theme::colors::kTextSecondary, "产物路径: %s",
                                   theme::elideMiddleUtf8(preview_utf8, avail_w - 72.0f * dpi, 0.55f).c_str());
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                    ImGui::SetTooltip("%s", preview_utf8.c_str());
                }
            }
            const std::string dir_utf8 = core::path_to_utf8(st.completed_action_dir);
            if (!dir_utf8.empty()) {
                ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                ImGui::TextColored(theme::colors::kTextMuted, "输出目录: %s",
                                   theme::elideMiddleUtf8(dir_utf8, avail_w - 72.0f * dpi, 0.55f).c_str());
                ImGui::PopFont();
            }

            ImGui::Spacing();
            ImGui::Separator();
            ImGui::Spacing();

            const float preview_btn_w = std::max(122.0f * dpi, ImGui::CalcTextSize("在视口中预览").x + style.FramePadding.x * 2.2f);
            const float dir_btn_w = std::max(116.0f * dpi, ImGui::CalcTextSize("打开输出目录").x + style.FramePadding.x * 2.2f);
            const float close_btn_w = std::max(84.0f * dpi, ImGui::CalcTextSize("关闭").x + style.FramePadding.x * 2.2f);
            const float total_w = preview_btn_w + dir_btn_w + close_btn_w + style.ItemSpacing.x * 2.0f;
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, avail_w - total_w));

            ImGui::BeginDisabled(st.completed_preview_path.empty());
            theme::pushPrimaryButtonColors();
            if (ImGui::Button("在视口中预览##MeshDonePreview", ImVec2(preview_btn_w, 0.0f))) {
                const auto preview_path = st.completed_preview_path;
                st.has_completion = false;
                st.completed_preview_path.clear();
                st.completed_action_dir.clear();
                st.completed_summary.clear();
                ctx.openMeshOrOsgb(preview_path, ctx.session.hasRenderableContent());
                ImGui::CloseCurrentPopup();
            }
            if (ImGui::IsItemHovered())
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            theme::popButtonColors();
            ImGui::EndDisabled();

            ImGui::SameLine();
            ImGui::BeginDisabled(st.completed_action_dir.empty());
            if (ImGui::Button("打开输出目录##MeshDoneDir", ImVec2(dir_btn_w, 0.0f))) {
                openDirectoryInExplorer(st.completed_action_dir);
            }
            if (ImGui::IsItemHovered())
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            ImGui::EndDisabled();

            ImGui::SameLine();
            if (ImGui::Button("关闭##MeshDoneClose", ImVec2(close_btn_w, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
                st.has_completion = false;
                st.completed_preview_path.clear();
                st.completed_action_dir.clear();
                st.completed_summary.clear();
                ImGui::CloseCurrentPopup();
            }
            if (ImGui::IsItemHovered())
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            return;
        }

        // Configuration view
        const auto ms = ctx.session.modelSummary();
        const bool is_ply_only = (st.format_idx == 1);
        const float kpi_gap = style.ItemSpacing.x;
        const float tile_w = (avail_w - kpi_gap * 2.0f) / 3.0f;
        const std::string cnt_s = st.use_model_file
                                      ? std::string("流式分片")
                                      : theme::formatCount(ms.splat_count);
        const char* src_s = st.use_model_file
                                ? "分块清单 / 文件"
                                : (ctx.isDatasetScene() ? "当前数据集" : "独立模型");
        const std::string tex_s = is_ply_only ? "仅顶点色" : std::format("{} px", st.texture_size);

        theme::kpiTile("活跃高斯", cnt_s.c_str(), ctx.fonts.mono, theme::colors::kTextPrimary, tile_w);
        ImGui::SameLine(0.0f, kpi_gap);
        theme::kpiTile("模型来源", src_s, nullptr, theme::colors::kInfo, tile_w);
        ImGui::SameLine(0.0f, kpi_gap);
        theme::kpiTile("贴图规格", tex_s.c_str(), ctx.fonts.mono, theme::colors::kAccent, tile_w);

        ImGui::Spacing();

        // Format Cards (OSGB / PLY / Both)
        constexpr const char* kFmtTitles[3] = {"倾斜摄影 OSGB", "顶点色 PLY (.ply)", "OSGB + PLY"};
        constexpr const char* kFmtDescs[3] = {
            "四叉树 HLOD + 漫反射锚定贴图，兼容主流 GIS 工具",
            "单文件二进制网格（跳过 UV 展开与贴图烘焙）",
            "同时产出顶点色 PLY 与分层纹理 OSGB",
        };
        const float card_w = (avail_w - kpi_gap * 2.0f) / 3.0f;
        const float card_pad_x = 11.0f * dpi;
        const float card_pad_y = 10.0f * dpi;
        const float card_inner_w = std::max(72.0f * dpi, card_w - card_pad_x * 2.0f);

        if (ctx.fonts.ui_semibold)
            ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
        const float title_h = ImGui::GetTextLineHeight();
        if (ctx.fonts.ui_semibold)
            ImGui::PopFont();

        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
        float max_desc_h = 0.0f;
        for (int i = 0; i < 3; ++i) {
            max_desc_h = std::max(max_desc_h, ImGui::CalcTextSize(kFmtDescs[i], nullptr, false, card_inner_w).y);
        }
        ImGui::PopFont();

        const float title_desc_gap = 5.0f * dpi;
        const float card_h = std::max(78.0f * dpi, card_pad_y * 2.0f + title_h + title_desc_gap + max_desc_h);

        for (int idx = 0; idx < 3; ++idx) {
            if (idx > 0)
                ImGui::SameLine(0.0f, kpi_gap);
            const bool sel = (st.format_idx == idx);
            const ImVec2 pmin = ImGui::GetCursorScreenPos();
            const ImVec2 pmax(pmin.x + card_w, pmin.y + card_h);
            ImGui::PushID(idx);
            const bool clicked = ImGui::InvisibleButton("##MeshFmtCard", ImVec2(card_w, card_h));
            const bool hovered = ImGui::IsItemHovered();
            ImGui::PopID();
            if (hovered)
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);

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
            if (ctx.fonts.ui_semibold)
                ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
            dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(),
                        ImVec2(pmin.x + card_pad_x, pmin.y + card_pad_y),
                        theme::colors::u32(theme::colors::kTextPrimary), kFmtTitles[idx], nullptr, card_inner_w);
            if (ctx.fonts.ui_semibold)
                ImGui::PopFont();
            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
            dl->AddText(ImGui::GetFont(), ImGui::GetFontSize(),
                        ImVec2(pmin.x + card_pad_x, pmin.y + card_pad_y + title_h + title_desc_gap),
                        theme::colors::u32(theme::colors::kTextSecondary), kFmtDescs[idx], nullptr, card_inner_w);
            ImGui::PopFont();
            dl->PopClipRect();

            if (clicked && st.format_idx != idx) {
                st.format_idx = idx;
                const auto cur = core::utf8_to_path(st.output_buf);
                if (!cur.empty()) {
                    write_path_buf(st.output_buf, retarget_output_path_for_format(cur, st.format_idx));
                }
                st.inline_error.clear();
            }
        }

        ImGui::Spacing();

        const float label_col_w = 104.0f * dpi;
        const float browse_w = std::max(78.0f * dpi, ImGui::CalcTextSize("浏览").x + style.FramePadding.x * 2.2f);
        if (ImGui::BeginTable("##TblMeshModalMain", 2, ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupColumn("Label", ImGuiTableColumnFlags_WidthFixed, label_col_w);
            ImGui::TableSetupColumn("Control", ImGuiTableColumnFlags_WidthStretch);

            // Model source row (supports session memory model OR tiles_manifest.json / .ply file)
            {
                const bool has_mem_splats = ctx.session.hasSplats() && !ctx.session.hasStreamingRadPreview();
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::AlignTextToFramePadding();
                ImGui::TextColored(theme::colors::kTextSecondary, "模型来源");
                ImGui::TableSetColumnIndex(1);
                if (st.use_model_file) {
                    const float reset_w = has_mem_splats
                                              ? (std::max(84.0f * dpi, ImGui::CalcTextSize("用当前模型").x + style.FramePadding.x * 1.8f) + style.ItemSpacing.x)
                                              : 0.0f;
                    ImGui::SetNextItemWidth(std::max(100.0f * dpi, ImGui::GetContentRegionAvail().x - browse_w - style.ItemSpacing.x - reset_w));
                    if (ImGui::InputTextWithHint("##MeshModelFile", "选择 tiles_manifest.json 或 .ply 模型",
                                                 st.model_source_buf, sizeof(st.model_source_buf))) {
                        st.inline_error.clear();
                    }
                    ImGui::SameLine();
                    if (ImGui::Button("浏览##MeshPickModel", ImVec2(browse_w, 0.0f))) {
                        if (auto picked = D3D11Host::pickOpenFile(
                                ctx.host.hwnd(),
                                L"选择分块清单 (tiles_manifest.json) 或 3DGS 模型 (.ply)",
                                L"分块清单 / 3DGS 模型 (*.json;*.ply)",
                                L"*.json;*.ply");
                            !picked.empty()) {
                            write_path_buf(st.model_source_buf, picked);
                            st.inline_error.clear();
                        }
                    }
                    if (ImGui::IsItemHovered())
                        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                    if (has_mem_splats) {
                        ImGui::SameLine();
                        if (ImGui::Button("用当前模型##MeshUseMem", ImVec2(reset_w - style.ItemSpacing.x, 0.0f))) {
                            st.use_model_file = false;
                            st.inline_error.clear();
                        }
                        if (ImGui::IsItemHovered())
                            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                    }
                } else {
                    const float pick_file_w = std::max(118.0f * dpi, ImGui::CalcTextSize("改选清单/文件").x + style.FramePadding.x * 1.8f);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(theme::colors::kTextPrimary, "当前会话内存高斯 (%s)", theme::formatCount(ms.splat_count).c_str());
                    ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 6.0f, ImGui::GetWindowContentRegionMax().x - pick_file_w));
                    if (ImGui::Button("改选清单/文件##MeshSwitchFile", ImVec2(pick_file_w, 0.0f))) {
                        st.use_model_file = true;
                        if (st.model_source_buf[0] == '\0' && !ctx.session.activeTilesManifestPath().empty()) {
                            write_path_buf(st.model_source_buf, ctx.session.activeTilesManifestPath());
                        }
                        st.inline_error.clear();
                    }
                    if (ImGui::IsItemHovered())
                        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                }
            }

            // Quality Preset
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(theme::colors::kTextSecondary, "质量档位");
            ImGui::TableSetColumnIndex(1);
            constexpr const char* kPresets[3] = {"快速 Fast", "均衡 Balanced", "高质 High"};
            int preset_tmp = st.preset_idx;
            if (theme::segmentedToggle("##MeshPresetSeg", kPresets, 3, &preset_tmp, 0.0f,
                                       nullptr, nullptr, ImGui::GetContentRegionAvail().x)) {
                apply_preset_to_modal(st, preset_tmp);
                st.inline_error.clear();
            }

            // Dataset directory picker (pre-filled from session, editable for standalone .ply/.sog)
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(theme::colors::kTextSecondary, "数据集目录");
            ImGui::TableSetColumnIndex(1);
            const float input_w = std::max(160.0f * dpi, ImGui::GetContentRegionAvail().x - browse_w - style.ItemSpacing.x);
            ImGui::SetNextItemWidth(input_w);
            if (ImGui::InputTextWithHint("##MeshDatasetPath", "选择原始数据集目录（提供相机/掩码/测色照片）",
                                         st.dataset_buf, sizeof(st.dataset_buf))) {
                st.inline_error.clear();
            }
            ImGui::SameLine();
            if (ImGui::Button("浏览##MeshBrowseDs", ImVec2(browse_w, 0.0f))) {
                if (auto picked = D3D11Host::pickFolder(ctx.host.hwnd(), L"选择原始数据集目录 (SceneBundle / COLMAP)");
                    !picked.empty()) {
                    write_path_buf(st.dataset_buf, picked);
                    st.inline_error.clear();
                }
            }
            if (ImGui::IsItemHovered())
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);

            // Output path picker
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(theme::colors::kTextSecondary, is_ply_only ? "输出文件" : "输出目录");
            ImGui::TableSetColumnIndex(1);
            ImGui::SetNextItemWidth(input_w);
            if (ImGui::InputText("##MeshOutputPath", st.output_buf, sizeof(st.output_buf))) {
                st.inline_error.clear();
            }
            ImGui::SameLine();
            if (ImGui::Button("浏览##MeshBrowseOut", ImVec2(browse_w, 0.0f))) {
                std::filesystem::path picked;
                if (is_ply_only) {
                    const auto cur = core::utf8_to_path(st.output_buf);
                    const std::string cur_name = cur.filename().empty()
                                                     ? "model_mesh.ply"
                                                     : core::path_to_utf8(cur.filename());
                    const std::wstring w_name = core::utf8_to_wstring(cur_name);
                    picked = D3D11Host::pickSaveFile(
                        ctx.host.hwnd(), L"保存顶点色网格 PLY", L"PLY 网格 (*.ply)", L"*.ply", L"ply", w_name.c_str());
                } else {
                    picked = D3D11Host::pickFolder(ctx.host.hwnd(), L"选择 Mesh / OSGB 输出目录");
                }
                if (!picked.empty()) {
                    write_path_buf(st.output_buf, picked);
                    st.inline_error.clear();
                }
            }
            if (ImGui::IsItemHovered())
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);

            ImGui::EndTable();
        }

        // Optional Lab Mode advanced parameters
        ImGui::Spacing();
        if (ImGui::IsWindowAppearing()) {
            ImGui::GetStateStorage()->SetBool(ImGui::GetID("##MeshAdvSec"), st.show_advanced);
        }
        const bool adv_open = theme::collapsingSection(
            "##MeshAdvSec", "高级参数 (Lab Mode)", st.show_advanced, false, 0, true);
        st.show_advanced = adv_open;
        if (adv_open) {
            if (ImGui::BeginTable("##TblMeshAdv", 2, ImGuiTableFlags_SizingStretchProp)) {
                ImGui::TableSetupColumn("Label", ImGuiTableColumnFlags_WidthFixed, label_col_w + 18.0f * dpi);
                ImGui::TableSetupColumn("Control", ImGuiTableColumnFlags_WidthStretch);

                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::AlignTextToFramePadding();
                ImGui::TextColored(theme::colors::kTextSecondary, "体素尺寸 (m)");
                ImGui::TableSetColumnIndex(1);
                ImGui::SetNextItemWidth(-FLT_MIN);
                if (ImGui::DragFloat("##MeshVoxel", &st.voxel_size, 0.01f, 0.0f, 10.0f, st.voxel_size <= 0.0f ? "自动" : "%.3f m")) {
                    st.voxel_size = std::max(0.0f, st.voxel_size);
                }

                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::AlignTextToFramePadding();
                ImGui::TextColored(theme::colors::kTextSecondary, "最大距离 (m)");
                ImGui::TableSetColumnIndex(1);
                ImGui::SetNextItemWidth(-FLT_MIN);
                if (ImGui::DragFloat("##MeshMaxRange", &st.max_range, 1.0f, 0.0f, 5000.0f, st.max_range <= 0.0f ? "不限" : "%.1f m")) {
                    st.max_range = std::max(0.0f, st.max_range);
                }

                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::AlignTextToFramePadding();
                ImGui::TextColored(theme::colors::kTextSecondary, "提取最大宽");
                ImGui::TableSetColumnIndex(1);
                ImGui::SetNextItemWidth(-FLT_MIN);
                if (ImGui::DragInt("##MeshExtW", &st.extract_max_width, 32.0f, 0, 8192, st.extract_max_width <= 0 ? "原生全分辨率" : "%d px")) {
                    st.extract_max_width = std::max(0, st.extract_max_width);
                }

                if (!is_ply_only) {
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(theme::colors::kTextSecondary, "瓦片边长 (m)");
                    ImGui::TableSetColumnIndex(1);
                    ImGui::SetNextItemWidth(-FLT_MIN);
                    if (ImGui::DragFloat("##MeshTileSz", &st.tile_size, 1.0f, 0.0f, 500.0f, st.tile_size <= 0.0f ? "自动" : "%.1f m")) {
                        st.tile_size = std::max(0.0f, st.tile_size);
                    }

                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(theme::colors::kTextSecondary, "纹素尺寸 (m)");
                    ImGui::TableSetColumnIndex(1);
                    ImGui::SetNextItemWidth(-FLT_MIN);
                    if (ImGui::DragFloat("##MeshTexelSz", &st.texel_size, 0.005f, 0.0f, 2.0f, st.texel_size <= 0.0f ? "自动" : "%.4f m")) {
                        st.texel_size = std::max(0.0f, st.texel_size);
                    }

                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(theme::colors::kTextSecondary, "纹理分辨率");
                    ImGui::TableSetColumnIndex(1);
                    constexpr const char* kTexItems[5] = {"512", "1024", "2048", "4096", "8192"};
                    int tex_idx = texture_size_to_idx(st.texture_size);
                    ImGui::SetNextItemWidth(-FLT_MIN);
                    if (theme::combo("##MeshTexSz", &tex_idx, kTexItems, 5)) {
                        st.texture_size = idx_to_texture_size(tex_idx);
                    }

                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(theme::colors::kTextSecondary, "烘焙最大宽");
                    ImGui::TableSetColumnIndex(1);
                    ImGui::SetNextItemWidth(-FLT_MIN);
                    if (ImGui::DragInt("##MeshTexMaxW", &st.texture_max_width, 64.0f, 0, 16384, st.texture_max_width <= 0 ? "原生全分辨率" : "%d px")) {
                        st.texture_max_width = std::max(0, st.texture_max_width);
                    }

                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(theme::colors::kTextSecondary, "metadata.xml");
                    ImGui::TableSetColumnIndex(1);
                    theme::toggleSwitch("##MeshWriteMeta", &st.osgb_write_metadata);
                    ImGui::SameLine();
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(theme::colors::kTextMuted, "写出标准 Smart3D 坐标声明");

                    if (st.osgb_write_metadata) {
                        ImGui::TableNextRow();
                        ImGui::TableSetColumnIndex(0);
                        ImGui::AlignTextToFramePadding();
                        ImGui::TextColored(theme::colors::kTextSecondary, "OSGB SRS");
                        ImGui::TableSetColumnIndex(1);
                        ImGui::SetNextItemWidth(-FLT_MIN);
                        ImGui::InputText("##MeshOsgbSrs", st.osgb_srs_buf, sizeof(st.osgb_srs_buf));

                        ImGui::TableNextRow();
                        ImGui::TableSetColumnIndex(0);
                        ImGui::AlignTextToFramePadding();
                        ImGui::TextColored(theme::colors::kTextSecondary, "SRSOrigin");
                        ImGui::TableSetColumnIndex(1);
                        ImGui::SetNextItemWidth(-FLT_MIN);
                        ImGui::InputTextWithHint("##MeshOsgbOrigin", "可选，格式 x,y,z（默认沿用场景原点）",
                                                 st.osgb_origin_buf, sizeof(st.osgb_origin_buf));
                    }
                }

                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::AlignTextToFramePadding();
                ImGui::TextColored(theme::colors::kTextSecondary, "ROI 裁切盒");
                ImGui::TableSetColumnIndex(1);
                theme::toggleSwitch("##MeshRoi", &st.respect_roi_cropbox);
                ImGui::SameLine();
                ImGui::AlignTextToFramePadding();
                ImGui::TextColored(theme::colors::kTextMuted, "自动忽略 scene.dat 盒外高斯");

                ImGui::EndTable();
            }
        }

        if (!st.inline_error.empty()) {
            ImGui::Spacing();
            ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kDanger);
            ImGui::TextWrapped("%s", st.inline_error.c_str());
            ImGui::PopStyleColor();
        }

        const bool busy_other = ctx.loading_status.active || ctx.export_status.active ||
                                ctx.session.isTrainerBusyForModelOps() || ctx.session.is_evaluating();
        if (busy_other) {
            ImGui::Spacing();
            ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kWarning);
            ImGui::TextWrapped("当前正在执行训练、评估、加载或导出，请完成后再启动网格生成。");
            ImGui::PopStyleColor();
        }

        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();

        const float btn_w = std::max(114.0f * dpi, ImGui::CalcTextSize("开始生成").x + style.FramePadding.x * 2.4f);
        const float total_btns_w = btn_w * 2.0f + style.ItemSpacing.x;
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, avail_w - total_btns_w));

        if (ImGui::Button("取消##MeshCfgCancel", ImVec2(btn_w, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
            ImGui::CloseCurrentPopup();
        }
        if (ImGui::IsItemHovered())
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);

        ImGui::SameLine();
        const bool has_valid_source =
            st.use_model_file
                ? (st.model_source_buf[0] != '\0')
                : (ctx.session.hasSplats() && !ctx.session.hasStreamingRadPreview());
        const bool can_start = has_valid_source && !busy_other;
        ImGui::BeginDisabled(!can_start);
        theme::pushPrimaryButtonColors();
        if (ImGui::Button("开始生成##MeshStart", ImVec2(btn_w, 0.0f))) {
            const std::filesystem::path data_path = core::utf8_to_path(st.dataset_buf);
            const std::filesystem::path out_path = core::utf8_to_path(st.output_buf);
            const std::filesystem::path src_file_path = core::utf8_to_path(st.model_source_buf);
            std::error_code ec;
            if (st.use_model_file &&
                (src_file_path.empty() || !core::native_fs::is_regular_file(src_file_path, ec))) {
                st.inline_error = "请选择有效的 tiles_manifest.json 分块清单或 .ply 模型文件";
            } else if (data_path.empty() || !core::native_fs::is_directory(data_path, ec)) {
                st.inline_error = "请填写或选择有效的原始数据集目录";
            } else if (out_path.empty()) {
                st.inline_error = "请填写或选择输出路径";
            } else {
                std::string origin_err;
                const auto parsed_origin = parse_origin_xyz(st.osgb_origin_buf, origin_err);
                if (!origin_err.empty()) {
                    st.inline_error = origin_err;
                } else {
                    auto settings = mesh::SplatMeshSettings::from_preset(preset_from_idx(st.preset_idx));
                    settings.format = format_from_idx(st.format_idx);
                    settings.voxel_size = st.voxel_size;
                    settings.max_range = st.max_range;
                    settings.extract_max_width = st.extract_max_width;
                    settings.tile_size = st.tile_size;
                    settings.texel_size = st.texel_size;
                    settings.texture_size = st.texture_size;
                    settings.texture_max_width = st.texture_max_width;
                    settings.respect_roi_cropbox = st.respect_roi_cropbox;
                    settings.osgb_write_metadata = st.osgb_write_metadata;
                    settings.osgb_srs = (st.osgb_srs_buf[0] != '\0') ? std::string(st.osgb_srs_buf) : "ENU:0,0";
                    settings.osgb_origin = parsed_origin;

                    if (const auto valid = settings.validate(); !valid) {
                        st.inline_error = valid.error();
                    } else if (st.use_model_file) {
                        const std::string ext = to_lower_ascii(core::path_to_utf8(src_file_path.extension()));
                        bool source_ok = true;
                        if (ext == ".json") {
                            if (const auto probe = mesh::read_tile_shard_manifest(src_file_path); !probe) {
                                st.inline_error = "无法解析分块清单: " + probe.error();
                                source_ok = false;
                            }
                        }
                        if (source_ok) {
                            MeshJobRequest req{
                                .model_path = src_file_path,
                                .data_path = data_path,
                                .output_path = out_path,
                                .settings = std::move(settings),
                                .model_snapshot = nullptr,
                                .use_model_file = true,
                            };
                            std::string start_err;
                            ctx.unloadMeshViewer();
                            const bool suspend_rad = ctx.session.hasStreamingRadPreview();
                            if (suspend_rad) {
                                ctx.renderer.releaseRadPool(ctx.session.standaloneSplatPtr());
                                ctx.rad_stream_poll_pending = false;
                                ctx.rad_suspended_for_mesh = true;
                            }
                            if (ctx.mesh_flow.start(std::move(req), start_err)) {
                                st.inline_error.clear();
                                st.has_completion = false;
                                st.completed_preview_path.clear();
                                st.completed_action_dir.clear();
                                st.completed_summary.clear();
                                st.minimized = false;
                            } else {
                                ctx.rad_suspended_for_mesh = false;
                                st.inline_error = start_err;
                            }
                        }
                    } else {
                        auto snap_res = snapshot_session_splats_for_mesh(ctx.session);
                        if (!snap_res) {
                            st.inline_error = snap_res.error();
                        } else {
                            std::filesystem::path model_hint;
                            if (const std::string title = ctx.session.sourceTitle(); !title.empty()) {
                                model_hint = core::utf8_to_path(title);
                            }
                            MeshJobRequest req{
                                .model_path = std::move(model_hint),
                                .data_path = data_path,
                                .output_path = out_path,
                                .settings = std::move(settings),
                                .model_snapshot = std::move(*snap_res),
                                .use_model_file = false,
                            };
                            std::string start_err;
                            ctx.unloadMeshViewer();
                            if (ctx.mesh_flow.start(std::move(req), start_err)) {
                                st.inline_error.clear();
                                st.has_completion = false;
                                st.completed_preview_path.clear();
                                st.completed_action_dir.clear();
                                st.completed_summary.clear();
                                st.minimized = false;
                            } else {
                                st.inline_error = start_err;
                            }
                        }
                    }
                }
            }
        }
        if (ImGui::IsItemHovered())
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        theme::popButtonColors();
        ImGui::EndDisabled();
    }

} // namespace geosun::splat::gui

#endif
