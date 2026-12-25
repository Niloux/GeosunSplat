/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/outliner_panel.hpp"

#include "core/native_fs.hpp"
#include "gui/app_context.hpp"
#include "gui/gui_helpers.hpp"
#include "gui/theme.hpp"

#include <imgui.h>

#include <algorithm>
#include <format>
#include <string>
#include <string_view>
#include <vector>

namespace geosun::splat::gui {

    namespace {
        void drawPolicyBadgeRow(
            const char* table_id,
            const char* k1, const char* v1, const ImVec4& c1,
            const char* k2, const char* v2, const ImVec4& c2,
            ImFont* mono_font) {
            if (ImGui::BeginTable(table_id, 2, ImGuiTableFlags_SizingStretchSame)) {
                ImGui::TableNextRow();
                auto cell = [&](const char* k, const char* v, const ImVec4& col) {
                    ImGui::TableNextColumn();
                    const float col_w = ImGui::GetContentRegionAvail().x;
                    ImGui::TextColored(theme::colors::kTextSecondary, "%s", k);
                    const float kw = ImGui::GetItemRectSize().x;
                    if (mono_font)
                        ImGui::PushFont(mono_font, theme::kFontSizeSmall);
                    else
                        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                    const float vw = ImGui::CalcTextSize(v).x;
                    ImGui::SameLine(0.0f, std::max(4.0f, col_w - kw - vw));
                    ImGui::TextColored(col, "%s", v);
                    ImGui::PopFont();
                };
                cell(k1, v1, c1);
                cell(k2, v2, c2);
                ImGui::EndTable();
            }
        }
    } // namespace

    void draw_outliner_panel(
        GuiAppContext& ctx,
        float body_y,
        float body_h,
        float cur_left_w,
        float target_left_w) {
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        const float dpi = ctx.dpi_scale;
        const ImU32 hairline_col = theme::colors::u32(theme::colors::kBorderSubtle);

        if (cur_left_w <= 2.0f * dpi)
            return;

        ImGui::SetNextWindowPos(ImVec2(vp->Pos.x + cur_left_w - target_left_w, body_y));
        ImGui::SetNextWindowSize(ImVec2(target_left_w, body_h));
        ImGui::PushStyleColor(ImGuiCol_WindowBg, theme::colors::kBgSurface);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(11.0f * dpi, 10.0f * dpi));
        ImGui::Begin("##LeftOutliner", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                         ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings |
                         ImGuiWindowFlags_NoScrollbar);
        {
            const auto& opt = ctx.session.params().optimization;
            const auto& ds = ctx.session.params().dataset;
            const auto& cams = ctx.viewport_bridge.cameras();
            const float avail_w = ImGui::GetContentRegionAvail().x;
            const auto& crop = ctx.session.cropboxGeom();
            const auto& sidecar = ctx.session.lasPriorSidecar();

            std::error_code ec;
            const bool has_bundle = !ds.data_path.empty() &&
                                    geosun::splat::core::native_fs::is_regular_file(ds.data_path / "scene.dat", ec);
            const bool has_masks = (opt.mask_mode != geosun::splat::core::param::MaskMode::None);
            const bool has_depths = sidecar.has_value() || opt.use_depth_loss;
            const bool has_normals = opt.use_normal_loss;
            const bool is_skybox = (opt.bg_mode == geosun::splat::core::param::BackgroundMode::Skybox);

            // 1. Scene Summary
            {
                if (ctx.fonts.ui_semibold)
                    ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
                ImGui::TextUnformatted("场景策略诊断");
                if (ctx.fonts.ui_semibold)
                    ImGui::PopFont();

                const char* tag = has_bundle ? "SceneBundle" : "COLMAP";
                if (ctx.fonts.mono)
                    ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                else
                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                const float tw = ImGui::CalcTextSize(tag).x;
                ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 6.0f, ImGui::GetWindowContentRegionMax().x - tw));
                ImGui::TextColored(theme::colors::kAccent, "%s", tag);
                ImGui::PopFont();

                ImGui::Spacing();
                drawPolicyBadgeRow(
                    "##PolRow1",
                    "掩码", has_masks ? "已启用" : "无",
                    has_masks ? theme::colors::kSuccess : theme::colors::kTextMuted,
                    "深度", has_depths ? (opt.use_depth_loss ? "已启用" : "先验就绪") : "无",
                    has_depths ? theme::colors::kSuccess : theme::colors::kTextMuted,
                    ctx.fonts.mono);
                drawPolicyBadgeRow(
                    "##PolRow2",
                    "法向", has_normals ? "已启用" : "关闭",
                    has_normals ? theme::colors::kSuccess : theme::colors::kTextMuted,
                    "天空盒", is_skybox ? "Skybox" : "纯色/其他",
                    is_skybox ? theme::colors::kInfo : theme::colors::kTextSecondary,
                    ctx.fonts.mono);

                if (crop.has_value()) {
                    if (ctx.fonts.mono)
                        ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                    else
                        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                    const float sx = std::abs(crop->max.x - crop->min.x);
                    const float sy = std::abs(crop->max.y - crop->min.y);
                    const float sz = std::abs(crop->max.z - crop->min.z);
                    ImGui::TextColored(theme::colors::kTextMuted, "ROI %.1f × %.1f × %.1f m", sx, sy, sz);
                    ImGui::PopFont();
                }
                if (const auto* pc = ctx.session.initialPointCloudPtr(); pc && pc->size() > 0) {
                    if (ctx.fonts.mono)
                        ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                    else
                        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                    const std::string pts_s = theme::formatCount(pc->size());
                    ImGui::TextColored(theme::colors::kTextMuted, "初始点云 %s", pts_s.c_str());
                    ImGui::PopFont();
                }
            }

            ImGui::Spacing();
            ImGui::Separator();
            ImGui::Spacing();

            // 2. Scene Layers & Overlays
            {
                ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                ImGui::TextColored(theme::colors::kTextMuted, "图层与辅助线");
                ImGui::PopFont();
                ImGui::Spacing();

                auto layer_toggle = [&](const char* lbl, const char* tid, bool* val, bool mark_nav) {
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(theme::colors::kTextPrimary, "%s", lbl);
                    const float sw_w = std::max(16.0f, ImGui::GetFrameHeight() * 0.68f) * 1.85f;
                    ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 6.0f, ImGui::GetWindowContentRegionMax().x - sw_w));
                    if (theme::toggleSwitch(tid, val) && mark_nav) {
                        ctx.nav.markDirty();
                    }
                };

                if (ctx.session.hasSplats() || ctx.session.hasPointCloud()) {
                    bool pc_mode = (ctx.render_settings.display_mode == DisplayMode::PointCloud);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(theme::colors::kTextPrimary, "点云检视模式");
                    const float sw_w = std::max(16.0f, ImGui::GetFrameHeight() * 0.68f) * 1.85f;
                    ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 6.0f, ImGui::GetWindowContentRegionMax().x - sw_w));
                    if (theme::toggleSwitch("##OutPc", &pc_mode)) {
                        ctx.render_settings.display_mode = pc_mode ? DisplayMode::PointCloud : DisplayMode::RGB;
                        ctx.nav.markDirty();
                    }
                }
                if (!cams.empty()) {
                    layer_toggle("相机视锥线框", "##OutFrust", &ctx.render_settings.show_frustums, true);
                }
                if (crop.has_value()) {
                    layer_toggle("ROI 裁切盒", "##OutCrop", &ctx.render_settings.show_cropbox, true);
                }
                layer_toggle("3D 坐标导航球", "##OutGizmo", &ctx.show_gizmo, false);
                layer_toggle("性能 HUD", "##OutHud", &ctx.show_hud, false);
            }

            ImGui::Spacing();
            ImGui::Separator();
            ImGui::Spacing();

            // 3. Camera Outliner List
            {
                const int total_cams = static_cast<int>(cams.size());
                const int val_cams = ctx.session.valCameraCount();

                if (ctx.fonts.ui_semibold)
                    ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
                ImGui::AlignTextToFramePadding();
                ImGui::Text("相机 (%d)", total_cams);
                if (ctx.fonts.ui_semibold)
                    ImGui::PopFont();

                if (val_cams > 0) {
                    const std::string val_lbl = ctx.outliner_only_val
                                                    ? std::format("仅 Val ({})", val_cams)
                                                    : std::format("Val {}", val_cams);
                    const float btn_w = ImGui::CalcTextSize(val_lbl.c_str()).x + ImGui::GetStyle().FramePadding.x * 1.6f;
                    ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 6.0f, ImGui::GetWindowContentRegionMax().x - btn_w));
                    const bool was_only_val = ctx.outliner_only_val;
                    if (was_only_val) {
                        ImGui::PushStyleColor(ImGuiCol_Button, theme::colors::kAccentMuted);
                        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, theme::colors::kAccentMuted);
                        ImGui::PushStyleColor(ImGuiCol_Border, theme::colors::kAccentBorder);
                        ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kAccentHover);
                        ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
                    }
                    if (ImGui::Button((val_lbl + "##OutValBtn").c_str(), ImVec2(btn_w, 0.0f))) {
                        ctx.outliner_only_val = !ctx.outliner_only_val;
                    }
                    if (ImGui::IsItemHovered())
                        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                    if (was_only_val) {
                        ImGui::PopStyleVar();
                        ImGui::PopStyleColor(4);
                    }
                }

                ImGui::Spacing();
                theme::searchInput(
                    "##OutCamSearch", "筛选编号或文件名...",
                    ctx.outliner_cam_search, sizeof(ctx.outliner_cam_search), avail_w, dpi);
                ImGui::Spacing();

                std::vector<int> filtered;
                filtered.reserve(cams.size());
                const std::string_view q(ctx.outliner_cam_search);
                for (int i = 0; i < total_cams; ++i) {
                    if (ctx.outliner_only_val && !cams[i].is_val)
                        continue;
                    if (!q.empty() && !containsCaseInsensitive(cams[i].name, q) &&
                        !containsCaseInsensitive(std::to_string(i), q)) {
                        continue;
                    }
                    filtered.push_back(i);
                }

                const int active_idx = ctx.nav.lockedCameraIndex();
                const bool match_fov = (ctx.render_settings.lens_mode == ViewportLensMode::MatchCamera);
                ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::colors::kBgCanvas);
                ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 5.0f * dpi);
                ImGui::BeginChild("##OutCamList", ImVec2(-1.0f, -1.0f), ImGuiChildFlags_Borders);
                {
                    if (filtered.empty()) {
                        ImGui::SetCursorPos(ImVec2(10.0f * dpi, 10.0f * dpi));
                        ImGui::TextColored(theme::colors::kTextMuted, cams.empty() ? "当前无相机数据" : "无匹配相机");
                    } else {
                        ImGuiListClipper clipper;
                        clipper.Begin(static_cast<int>(filtered.size()));
                        while (clipper.Step()) {
                            for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row) {
                                const int idx = filtered[row];
                                const auto& cam = cams[idx];
                                const auto fname = theme::cameraBasename(cam.name);
                                const bool sel = (idx == active_idx);
                                ImGui::PushID(idx);
                                if (sel) {
                                    ImGui::PushStyleColor(ImGuiCol_Header, theme::colors::kAccentMuted);
                                    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, theme::colors::kAccentMuted);
                                }
                                const std::string row_lbl = std::format("#{:03d} {}", idx, fname);
                                const float tag_w = cam.is_val ? (32.0f * dpi) : 0.0f;
                                const float name_max_w = std::max(40.0f * dpi, ImGui::GetContentRegionAvail().x - tag_w - 6.0f * dpi);
                                const std::string elided = theme::elideMiddleUtf8(row_lbl, name_max_w, 0.65f);
                                if (ImGui::Selectable(elided.c_str(), sel, ImGuiSelectableFlags_SpanAllColumns)) {
                                    ctx.nav.jumpToCamera(cam, idx, match_fov);
                                    ctx.nav.markDirty();
                                    if (ctx.main_tab == 1 && !ctx.isMeshing()) {
                                        ctx.compare_panel.syncCameraIndex(idx);
                                    }
                                }
                                if (sel)
                                    ImGui::PopStyleColor(2);
                                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                                    ImGui::SetTooltip("#%d %s%s\n左键点击跳转视角", idx, cam.is_val ? "[Val] " : "", cam.name.c_str());
                                }
                                if (cam.is_val) {
                                    const ImVec2 rmin = ImGui::GetItemRectMin();
                                    const ImVec2 rmax = ImGui::GetItemRectMax();
                                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                                    const ImVec2 tsz = ImGui::CalcTextSize("Val");
                                    ImGui::GetWindowDrawList()->AddText(
                                        ImVec2(rmax.x - tsz.x - 4.0f * dpi, std::floor((rmin.y + rmax.y - tsz.y) * 0.5f + 0.5f)),
                                        theme::colors::u32(theme::colors::kInfo), "Val");
                                    ImGui::PopFont();
                                }
                                ImGui::PopID();
                            }
                        }
                        clipper.End();
                    }
                }
                ImGui::EndChild();
                ImGui::PopStyleVar();
                ImGui::PopStyleColor();
            }
        }
        ImGui::GetWindowDrawList()->AddLine(
            ImVec2(vp->Pos.x + cur_left_w - 1.0f, body_y),
            ImVec2(vp->Pos.x + cur_left_w - 1.0f, body_y + body_h),
            hairline_col, 1.0f);
        ImGui::End();
        ImGui::PopStyleVar(2);
        ImGui::PopStyleColor();

        // Resizable right edge splitter
        if (ctx.lab_mode && !ctx.zen_mode && ctx.isDatasetScene()) {
            const float split_w = 6.0f * dpi;
            ImGui::SetNextWindowPos(ImVec2(vp->Pos.x + cur_left_w - split_w * 0.5f, body_y));
            ImGui::SetNextWindowSize(ImVec2(split_w, body_h));
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
            ImGui::Begin("##LeftOutlinerSplit", nullptr,
                         ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                             ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoSavedSettings);
            ImGui::InvisibleButton("##LeftSplitDrag", ImVec2(split_w, body_h));
            const bool hov = ImGui::IsItemHovered();
            const bool act = ImGui::IsItemActive();
            if (hov || act) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
                const ImU32 col = theme::colors::u32(act ? theme::colors::kAccent : theme::colors::kBorderStrong);
                ImGui::GetWindowDrawList()->AddLine(
                    ImVec2(vp->Pos.x + cur_left_w - 0.5f, body_y),
                    ImVec2(vp->Pos.x + cur_left_w - 0.5f, body_y + body_h),
                    col, 2.0f * dpi);
            }
            if (hov && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                ctx.left_outliner_width = 252.0f;
            } else if (act) {
                const float max_w = std::max(220.0f, std::min(380.0f, (vp->Size.x * 0.28f) / dpi));
                ctx.left_outliner_width = std::clamp(ctx.left_outliner_width + ImGui::GetIO().MouseDelta.x / dpi, 220.0f, max_w);
            }
            ImGui::End();
            ImGui::PopStyleVar();
        }
    }

} // namespace geosun::splat::gui
