/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/viewport_stage.hpp"

#include "core/path_utils.hpp"
#include "gui/app_context.hpp"
#include "gui/gui_helpers.hpp"
#ifdef GSPLAT_ENABLE_MESH
#include "gui/mesh_modal.hpp"
#endif
#include "gui/theme.hpp"

#include <imgui.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <iterator>
#include <string>
#include <vector>

namespace geosun::splat::gui {

    namespace {
        void drawDashedRect(
            ImDrawList* dl, ImVec2 rmin, ImVec2 rmax, ImU32 col, float dash, float gap, float thickness) {
            auto drawH = [&](float x0, float x1, float y) {
                for (float x = x0; x < x1; x += dash + gap) {
                    dl->AddLine(ImVec2(x, y), ImVec2(std::min(x + dash, x1), y), col, thickness);
                }
            };
            auto drawV = [&](float x, float y0, float y1) {
                for (float y = y0; y < y1; y += dash + gap) {
                    dl->AddLine(ImVec2(x, y), ImVec2(x, std::min(y + dash, y1)), col, thickness);
                }
            };
            drawH(rmin.x, rmax.x, rmin.y);
            drawH(rmin.x, rmax.x, rmax.y);
            drawV(rmin.x, rmin.y, rmax.y);
            drawV(rmax.x, rmin.y, rmax.y);
        }

        void drawWelcomeLauncher(
            GuiAppContext& ctx,
            ImDrawList* stage_dl,
            ImVec2 rect_min,
            ImVec2 avail,
            float dpi_scale) {
            static float launcher_h = 0.0f;
            const ImGuiStyle& ui_style = ImGui::GetStyle();
            const bool two_col = avail.x >= 600.0f * dpi_scale;
            const float card_w = std::min(
                two_col ? 790.0f * dpi_scale : 460.0f * dpi_scale,
                std::max(300.0f * dpi_scale, avail.x - 48.0f * dpi_scale));
            const float est_h = launcher_h > 0.0f ? launcher_h : (two_col ? 350.0f * dpi_scale : 420.0f * dpi_scale);
            const ImVec2 card_pos(
                rect_min.x + std::max(0.0f, (avail.x - card_w) * 0.5f),
                rect_min.y + std::max(0.0f, (avail.y - est_h) * 0.46f));

            ImGui::SetCursorScreenPos(card_pos);
            ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.082f, 0.090f, 0.102f, 0.96f));
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(28.0f * dpi_scale, 26.0f * dpi_scale));
            ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 12.0f * dpi_scale);
            ImGui::BeginChild("##DarkroomWelcome", ImVec2(card_w, 0.0f),
                              ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding,
                              ImGuiWindowFlags_NoScrollbar);
            {
                const ImVec2 cmin = ImGui::GetWindowPos();
                const ImVec2 cmax(cmin.x + ImGui::GetWindowWidth(), cmin.y + ImGui::GetWindowHeight());
                const float card_r = 12.0f * dpi_scale;
                theme::drawFloatingShadow(stage_dl, cmin, cmax, card_r, dpi_scale);
                ImDrawList* card_dl = ImGui::GetWindowDrawList();
                card_dl->AddRect(cmin, cmax, theme::colors::u32(theme::colors::kBorderStrong), card_r, 0, 1.0f);
                card_dl->AddLine(
                    ImVec2(cmin.x + card_r, cmin.y + 1.0f),
                    ImVec2(cmax.x - card_r, cmin.y + 1.0f),
                    theme::colors::u32(theme::colors::kHighlightTop), 1.0f);

                auto drawLeftHero = [&]() {
                    const float col_w = ImGui::GetContentRegionAvail().x;
                    const float logo_sz = 34.0f * dpi_scale;
                    const ImVec2 logo_pos = ImGui::GetCursorScreenPos();
                    theme::drawBrandLogo(
                        card_dl,
                        ImVec2(logo_pos.x + logo_sz * 0.5f, logo_pos.y + logo_sz * 0.5f),
                        logo_sz);
                    ImGui::SetCursorScreenPos(ImVec2(logo_pos.x + logo_sz + 12.0f * dpi_scale, logo_pos.y - 1.0f * dpi_scale));
                    ImGui::BeginGroup();
                    if (ctx.fonts.ui_semibold)
                        ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeTitle);
                    ImGui::TextUnformatted("Geosun Splat");
                    if (ctx.fonts.ui_semibold)
                        ImGui::PopFont();
                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                    ImGui::TextColored(theme::colors::kTextSecondary, "3DGUT 原生重建与实景审片工作台");
                    ImGui::PopFont();
                    ImGui::EndGroup();

                    ImGui::SetCursorScreenPos(ImVec2(logo_pos.x, logo_pos.y + logo_sz + 18.0f * dpi_scale));

                    const float drop_h = std::max(126.0f * dpi_scale, ImGui::GetTextLineHeight() * 4.5f + 56.0f * dpi_scale);
                    const ImVec2 dmin = ImGui::GetCursorScreenPos();
                    const ImVec2 dmax(dmin.x + col_w, dmin.y + drop_h);
                    const bool drop_clicked = ImGui::InvisibleButton("##DropZoneClick", ImVec2(col_w, drop_h));
                    const bool drop_hov = ImGui::IsItemHovered();
                    if (drop_hov)
                        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                    card_dl->AddRectFilled(
                        dmin, dmax,
                        drop_hov ? IM_COL32(43, 184, 200, 14) : theme::colors::u32(theme::colors::kBgCanvas),
                        8.0f * dpi_scale);
                    drawDashedRect(
                        card_dl,
                        ImVec2(dmin.x + 1.0f, dmin.y + 1.0f),
                        ImVec2(dmax.x - 1.0f, dmax.y - 1.0f),
                        drop_hov ? theme::colors::u32(theme::colors::kAccentBorder)
                                 : theme::colors::u32(theme::colors::kBorderStrong),
                        6.0f * dpi_scale, 4.5f * dpi_scale, 1.0f);

                    const float dcx = (dmin.x + dmax.x) * 0.5f;
                    const float icon_y = dmin.y + 30.0f * dpi_scale;
                    theme::drawIcon(
                        card_dl, theme::IconType::Folder,
                        ImVec2(dcx, icon_y),
                        24.0f * dpi_scale,
                        theme::colors::u32(drop_hov ? theme::colors::kAccent : theme::colors::kTextSecondary));
                    const char* drop_main = "拖放数据集目录或模型文件至此窗口";
                    const ImVec2 dm_sz = ImGui::CalcTextSize(drop_main);
                    const float dm_y = icon_y + 20.0f * dpi_scale;
                    card_dl->AddText(
                        ImVec2(dcx - dm_sz.x * 0.5f, dm_y),
                        theme::colors::u32(theme::colors::kTextPrimary), drop_main);
                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
#ifdef GSPLAT_ENABLE_MESH
                    const char* drop_sub = "支持 SceneBundle / COLMAP / OSGB 目录 · .ply / .sog / .rad / .osgb / .resume";
#else
                    const char* drop_sub = "支持 SceneBundle / COLMAP 目录 · .ply / .sog / .rad / .resume";
#endif
                    const float sub_max_w = std::max(120.0f * dpi_scale, col_w - 20.0f * dpi_scale);
                    const ImVec2 ds_sz = ImGui::CalcTextSize(drop_sub, nullptr, false, sub_max_w);
                    card_dl->AddText(
                        ImGui::GetFont(), ImGui::GetFontSize(),
                        ImVec2(dcx - ds_sz.x * 0.5f, dm_y + dm_sz.y + 6.0f * dpi_scale),
                        theme::colors::u32(theme::colors::kTextMuted), drop_sub, nullptr, sub_max_w);
                    ImGui::PopFont();

                    if (drop_clicked) {
                        ctx.openDataset(D3D11Host::pickFolder(ctx.host.hwnd(), L"选择 SceneBundle / COLMAP 数据集目录"));
                    }

                    ImGui::Dummy(ImVec2(0.0f, 10.0f * dpi_scale));

                    const float btn_h = std::max(38.0f * dpi_scale, ImGui::GetFrameHeight() + 8.0f * dpi_scale);
                    const float gap = 8.0f * dpi_scale;
                    const float primary_w = std::floor((col_w - gap) * 0.56f);
                    const float secondary_w = col_w - gap - primary_w;

                    theme::pushPrimaryButtonColors();
                    if (theme::iconTextButton("打开场景数据集##OnboardDs", theme::IconType::Folder, ImVec2(primary_w, btn_h))) {
                        ctx.openDataset(D3D11Host::pickFolder(ctx.host.hwnd(), L"选择 SceneBundle / COLMAP 数据集目录"));
                    }
                    theme::popButtonColors();
                    ImGui::SameLine(0.0f, gap);
                    if (theme::iconTextButton("浏览独立模型##OnboardMdl", theme::IconType::Eye, ImVec2(secondary_w, btn_h))) {
                        ctx.openFile(D3D11Host::pickOpenFile(
#ifdef GSPLAT_ENABLE_MESH
                            ctx.host.hwnd(), L"打开 PLY / SOG / RAD / OSGB / Checkpoint",
                            L"3DGS / Mesh / OSGB / Checkpoint", L"*.ply;*.sog;*.rad;*.osgb;*.resume"));
#else
                            ctx.host.hwnd(), L"打开 PLY / SOG / RAD / Checkpoint",
                            L"3DGS / PointCloud / Checkpoint", L"*.ply;*.sog;*.rad;*.resume"));
#endif
                    }

                    ImGui::Dummy(ImVec2(0.0f, 10.0f * dpi_scale));
                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                    ImGui::TextColored(theme::colors::kTextMuted, "左键旋转 · 中键平移 · 右键环视 · WASD 漫游");
                    ImGui::TextColored(theme::colors::kTextMuted, "Ctrl+K 命令面板 · Ctrl+E 专家工作台 · Z 纯净审片");
                    ImGui::PopFont();
                };

                auto drawRecentCol = [&]() {
                    const float col_w = ImGui::GetContentRegionAvail().x;
                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                    ImGui::TextColored(theme::colors::kTextMuted, "最近项目");
                    if (!ctx.ui_state.recent.empty()) {
                        const float lbl_w = ImGui::GetItemRectSize().x;
                        const std::string cnt_str = std::format("{} 项", ctx.ui_state.recent.size());
                        const float cnt_w = ImGui::CalcTextSize(cnt_str.c_str()).x;
                        ImGui::SameLine(0.0f, std::max(8.0f, col_w - lbl_w - cnt_w));
                        ImGui::TextColored(theme::colors::kTextMuted, "%s", cnt_str.c_str());
                    }
                    ImGui::PopFont();
                    ImGui::Dummy(ImVec2(0.0f, 4.0f * dpi_scale));

                    if (ctx.ui_state.recent.empty()) {
                        const float empty_h = two_col ? 200.0f * dpi_scale : 92.0f * dpi_scale;
                        const ImVec2 emin = ImGui::GetCursorScreenPos();
                        const ImVec2 emax(emin.x + col_w, emin.y + empty_h);
                        card_dl->AddRectFilled(emin, emax, theme::colors::u32(theme::colors::kBgSurfaceAlt), 8.0f * dpi_scale);
                        card_dl->AddRect(emin, emax, theme::colors::u32(theme::colors::kBorderSubtle), 8.0f * dpi_scale, 0, 1.0f);
                        const char* empty_lbl = "暂无最近打开记录";
                        const ImVec2 el_sz = ImGui::CalcTextSize(empty_lbl);
                        card_dl->AddText(
                            ImVec2((emin.x + emax.x - el_sz.x) * 0.5f, (emin.y + emax.y - el_sz.y) * 0.5f - 8.0f * dpi_scale),
                            theme::colors::u32(theme::colors::kTextMuted), empty_lbl);
                        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                        const char* tip_lbl = "加载过的场景与模型会自动归档于此";
                        const ImVec2 tl_sz = ImGui::CalcTextSize(tip_lbl);
                        card_dl->AddText(
                            ImVec2((emin.x + emax.x - tl_sz.x) * 0.5f, (emin.y + emax.y) * 0.5f + 10.0f * dpi_scale),
                            theme::colors::u32(theme::colors::kTextMuted), tip_lbl);
                        ImGui::PopFont();
                        ImGui::Dummy(ImVec2(col_w, empty_h));
                        return;
                    }

                    const size_t show_n = std::min<size_t>(5, ctx.ui_state.recent.size());
                    const float body_lh = ImGui::GetTextLineHeight();
                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                    const float small_lh = ImGui::GetTextLineHeight();
                    ImGui::PopFont();
                    const float row_h = std::max(50.0f * dpi_scale, body_lh + small_lh + 18.0f * dpi_scale);
                    const float icon_sz = 16.0f * dpi_scale;
                    const float row_round = 7.0f * dpi_scale;
                    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ui_style.ItemSpacing.x, 4.0f * dpi_scale));
                    for (size_t ri = 0; ri < show_n; ++ri) {
                        const auto& rec = ctx.ui_state.recent[ri];
                        const auto p = geosun::splat::core::utf8_to_path(rec.path);
                        const std::string name = geosun::splat::core::path_to_utf8(p.filename().empty() ? p : p.filename());
                        const std::string parent_dir = geosun::splat::core::path_to_utf8(p.parent_path());
                        const char* tag = rec.is_dataset ? "数据集" : "模型";

                        ImGui::PushID(static_cast<int>(ri));
                        const ImVec2 rmin = ImGui::GetCursorScreenPos();
                        const ImVec2 rmax(rmin.x + col_w, rmin.y + row_h);
                        const bool clicked = ImGui::InvisibleButton("##OnboardRec", ImVec2(col_w, row_h));
                        const bool hovered = ImGui::IsItemHovered();
                        if (hovered) {
                            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                            card_dl->AddRectFilled(rmin, rmax, theme::colors::u32(theme::colors::kBgElevated), row_round);
                            card_dl->AddRect(rmin, rmax, theme::colors::u32(theme::colors::kBorderStrong), row_round, 0, 1.0f);
                        } else {
                            card_dl->AddRectFilled(rmin, rmax, theme::colors::u32(theme::colors::kBgSurfaceAlt), row_round);
                            card_dl->AddRect(rmin, rmax, theme::colors::u32(theme::colors::kBorderSubtle), row_round, 0, 1.0f);
                        }

                        const float cy = (rmin.y + rmax.y) * 0.5f;
                        theme::drawIcon(
                            card_dl,
                            rec.is_dataset ? theme::IconType::Folder : theme::IconType::Box,
                            ImVec2(rmin.x + 17.0f * dpi_scale, cy),
                            icon_sz,
                            theme::colors::u32(rec.is_dataset ? theme::colors::kAccent : theme::colors::kTextSecondary));

                        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                        const ImVec2 tag_sz = ImGui::CalcTextSize(tag);
                        const float tag_pad_x = 6.0f * dpi_scale;
                        const float tag_w = tag_sz.x + tag_pad_x * 2.0f;
                        const float tag_h = tag_sz.y + 4.0f * dpi_scale;
                        const ImVec2 tmin(rmax.x - 10.0f * dpi_scale - tag_w, rmin.y + 7.0f * dpi_scale);
                        const ImVec2 tmax(tmin.x + tag_w, tmin.y + tag_h);
                        card_dl->AddRectFilled(
                            tmin, tmax,
                            rec.is_dataset ? theme::colors::u32(theme::colors::kAccentMuted)
                                           : theme::colors::u32(theme::colors::kBgInteractive),
                            4.0f * dpi_scale);
                        card_dl->AddText(
                            ImVec2(tmin.x + tag_pad_x, tmin.y + 2.0f * dpi_scale),
                            theme::colors::u32(rec.is_dataset ? theme::colors::kAccentHover : theme::colors::kTextSecondary),
                            tag);
                        ImGui::PopFont();

                        const float text_x = rmin.x + 34.0f * dpi_scale;
                        const float max_name_w = std::max(40.0f * dpi_scale, tmin.x - text_x - 8.0f * dpi_scale);
                        const std::string disp_name = theme::elideMiddleUtf8(name, max_name_w, 0.65f);
                        card_dl->AddText(
                            ImVec2(text_x, rmin.y + 7.0f * dpi_scale),
                            theme::colors::u32(hovered ? theme::colors::kTextPrimary : theme::colors::kTextSecondary),
                            disp_name.c_str());

                        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                        const float max_path_w = std::max(40.0f * dpi_scale, rmax.x - text_x - 10.0f * dpi_scale);
                        const std::string disp_dir = theme::elideMiddleUtf8(parent_dir, max_path_w, 0.35f);
                        card_dl->AddText(
                            ImVec2(text_x, rmin.y + 9.0f * dpi_scale + body_lh),
                            theme::colors::u32(theme::colors::kTextMuted),
                            disp_dir.c_str());
                        ImGui::PopFont();

                        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                            ImGui::SetTooltip("%s", rec.path.c_str());
                        }
                        if (clicked) {
                            if (rec.is_dataset)
                                ctx.openDataset(p);
                            else
                                ctx.openFile(p);
                        }
                        ImGui::PopID();
                    }
                    ImGui::PopStyleVar();
                };

                if (two_col) {
                    if (ImGui::BeginTable("##WelcomeCols", 2, ImGuiTableFlags_SizingStretchProp)) {
                        ImGui::TableSetupColumn("Hero", ImGuiTableColumnFlags_WidthStretch, 0.54f);
                        ImGui::TableSetupColumn("Recent", ImGuiTableColumnFlags_WidthStretch, 0.46f);
                        ImGui::TableNextRow();
                        ImGui::TableNextColumn();
                        drawLeftHero();
                        ImGui::TableNextColumn();
                        const float sep_x = ImGui::GetCursorScreenPos().x - 6.0f * dpi_scale;
                        card_dl->AddLine(
                            ImVec2(sep_x, cmin.y + 24.0f * dpi_scale),
                            ImVec2(sep_x, cmax.y - 24.0f * dpi_scale),
                            theme::colors::u32(theme::colors::kBorderSubtle), 1.0f);
                        ImGui::Indent(10.0f * dpi_scale);
                        drawRecentCol();
                        ImGui::Unindent(10.0f * dpi_scale);
                        ImGui::EndTable();
                    }
                } else {
                    drawLeftHero();
                    ImGui::Spacing();
                    ImGui::Separator();
                    ImGui::Spacing();
                    drawRecentCol();
                }

                launcher_h = ImGui::GetWindowHeight();
            }
            ImGui::EndChild();
            ImGui::PopStyleVar(2);
            ImGui::PopStyleColor();
        }
    } // namespace

    void draw_center_stage(
        GuiAppContext& ctx,
        float center_x,
        float body_y,
        float center_w,
        float body_h) {
        const ImGuiStyle& ui_style = ImGui::GetStyle();
        const float dpi_scale = ctx.dpi_scale;
        const auto& st = ctx.stats;
        const auto& load_st = ctx.loading_status;
        const auto& cams = ctx.viewport_bridge.cameras();

        center_w = std::max(100.0f, center_w);
        ImGui::SetNextWindowPos(ImVec2(center_x, body_y));
        ImGui::SetNextWindowSize(ImVec2(center_w, body_h));
        ImGui::PushStyleColor(ImGuiCol_WindowBg, theme::colors::kBgCanvas);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
        ImGui::Begin("##CenterStage", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                         ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoScrollbar |
                         ImGuiWindowFlags_NoSavedSettings);
        {
            const ImVec2 rect_min = ImGui::GetCursorScreenPos();
            const ImVec2 avail = ImGui::GetContentRegionAvail();
            const ImVec2 rect_max(rect_min.x + avail.x, rect_min.y + avail.y);

            const bool has_any_content = ctx.hasAnyRenderableContent();
            const bool viewing_mesh = ctx.isViewingMesh();
#ifdef GSPLAT_ENABLE_MESH
            const bool has_splat_content = ctx.session.hasRenderableContent();
            const bool has_mesh_content = ctx.mesh_viewer.hasContent();
            const bool both_loaded = has_splat_content && has_mesh_content;
            const bool mesh_is_osgb = has_mesh_content && ctx.mesh_viewer.isOsgb();
            const bool mesh_loading = ctx.mesh_viewer.isLoading();
#else
            const bool mesh_loading = false;
#endif

            const float icon_btn_sz = ImGui::GetFrameHeight() * 0.9f;
            const float tb_pad_y = 5.0f * dpi_scale;
            const float tb_h = icon_btn_sz + tb_pad_y * 2.0f;
            const float item_gap = ui_style.ItemSpacing.x * 0.6f;
            constexpr const char* kVpModes[] = {"RGB", "深度", "法线", "Alpha", "点云", "环"};
            static_assert(static_cast<int>(DisplayMode::RGB) == 0 &&
                              static_cast<int>(DisplayMode::Depth) == 1 &&
                              static_cast<int>(DisplayMode::Normal) == 2 &&
                              static_cast<int>(DisplayMode::Alpha) == 3 &&
                              static_cast<int>(DisplayMode::PointCloud) == 4 &&
                              static_cast<int>(DisplayMode::Rings) == 5 &&
                              IM_ARRAYSIZE(kVpModes) == 6,
                          "kVpModes must match DisplayMode enum order");
#ifdef GSPLAT_ENABLE_MESH
            constexpr const char* kSrcModes[] = {"高斯", "网格"};
            constexpr const char* kMeshModes3[] = {"纹理", "白模", "法线"};
            constexpr const char* kMeshModes4[] = {"纹理", "白模", "法线", "LOD"};
            const float wire_w = std::max(icon_btn_sz * 1.45f, ImGui::CalcTextSize("线框").x + ui_style.FramePadding.x * 1.5f);
#endif
            const float tb_pad_x = 6.0f * dpi_scale;
            const bool has_cb = ctx.session.cropboxGeom().has_value();
            const auto part_snap = ctx.session.partitionSnapshot();
            const bool has_part_blocks = part_snap.has_value() && !part_snap->blocks.empty();
            const float part_box_w = std::max(icon_btn_sz * 1.45f, ImGui::CalcTextSize("分块").x + ui_style.FramePadding.x * 1.4f);
            const float part_halo_w = std::max(icon_btn_sz * 1.45f, ImGui::CalcTextSize("Halo").x + ui_style.FramePadding.x * 1.4f);
            float tb_inner_w = 0.0f;
            auto add_tb_part = [&](float w) {
                if (tb_inner_w > 0.0f)
                    tb_inner_w += item_gap;
                tb_inner_w += w;
            };
#ifdef GSPLAT_ENABLE_MESH
            if (both_loaded) {
                add_tb_part(theme::segmentedToggleWidth(kSrcModes, 2, icon_btn_sz));
                add_tb_part(icon_btn_sz);
            }
            if (viewing_mesh) {
                const char* const* m_labels = mesh_is_osgb ? kMeshModes4 : kMeshModes3;
                const int m_count = mesh_is_osgb ? 4 : 3;
                add_tb_part(theme::segmentedToggleWidth(m_labels, m_count, icon_btn_sz));
                add_tb_part(wire_w);
                if (!cams.empty())
                    add_tb_part(icon_btn_sz);
                if (has_cb)
                    add_tb_part(icon_btn_sz);
                if (has_part_blocks) {
                    add_tb_part(part_box_w);
                    add_tb_part(part_halo_w);
                }
                add_tb_part(icon_btn_sz);
                add_tb_part(icon_btn_sz);
            } else
#endif
            {
                add_tb_part(theme::segmentedToggleWidth(kVpModes, IM_ARRAYSIZE(kVpModes), icon_btn_sz));
                add_tb_part(icon_btn_sz);
                if (has_cb)
                    add_tb_part(icon_btn_sz);
                if (has_part_blocks) {
                    add_tb_part(part_box_w);
                    add_tb_part(part_halo_w);
                }
                add_tb_part(icon_btn_sz);
                add_tb_part(icon_btn_sz);
            }
            const float tb_w = tb_pad_x * 2.0f + tb_inner_w;
            const bool show_toolbar =
                !ctx.zen_mode && has_any_content && (avail.x > tb_w + 24.0f * dpi_scale);
            const ImVec2 tb_pos(rect_max.x - tb_w - 12.0f * dpi_scale, rect_min.y + 10.0f * dpi_scale);

            const char* zen_label = "纯净审片模式 · 按 Z 退出";
            const float zen_pad_x = 12.0f * dpi_scale;
            const float zen_pad_y = 6.0f * dpi_scale;
            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
            const ImVec2 zen_tsz = ImGui::CalcTextSize(zen_label);
            ImGui::PopFont();
            const float zen_w = zen_tsz.x + zen_pad_x * 2.0f;
            const float zen_h = zen_tsz.y + zen_pad_y * 2.0f;
            const ImVec2 zen_pos(rect_max.x - zen_w - 14.0f * dpi_scale, rect_min.y + 12.0f * dpi_scale);
            const bool show_zen_pill = ctx.zen_mode && has_any_content;

            const std::string active_err = !st.last_error.empty() ? st.last_error : ctx.banner_error;
            const float err_pad_x = 12.0f * dpi_scale;
            const float err_pad_y = 10.0f * dpi_scale;
            const float err_w = std::min(440.0f * dpi_scale, avail.x - 24.0f * dpi_scale);
            float err_h = 0.0f;
            ImVec2 err_pos(0.0f, 0.0f);
            if (!active_err.empty()) {
                const float text_wrap_w = std::max(80.0f * dpi_scale, err_w - err_pad_x * 2.0f);
                const float text_h = ImGui::CalcTextSize(active_err.c_str(), nullptr, false, text_wrap_w).y;
                const float hdr_h = ImGui::GetFrameHeight() * 0.9f;
                err_h = std::clamp(
                    text_h + hdr_h + err_pad_y * 2.0f + ui_style.ItemSpacing.y + 6.0f * dpi_scale,
                    72.0f * dpi_scale, 220.0f * dpi_scale);
                const float top_offset =
                    (ctx.main_tab == 0 && show_toolbar)
                        ? (tb_h + 18.0f * dpi_scale)
                        : (show_zen_pill ? (zen_h + 20.0f * dpi_scale) : (12.0f * dpi_scale));
                err_pos = ImVec2(rect_max.x - err_w - 12.0f * dpi_scale, rect_min.y + top_offset);
            }

            if (ctx.main_tab == 1 && !ctx.zen_mode) {
                if (ctx.isMeshing()) {
                    const float card_w = std::min(440.0f * dpi_scale, avail.x - 32.0f * dpi_scale);
                    const float est_h = 160.0f * dpi_scale;
                    const ImVec2 cpos(
                        rect_min.x + (avail.x - card_w) * 0.5f,
                        rect_min.y + (avail.y - est_h) * 0.5f);
                    ImGui::SetCursorScreenPos(cpos);
                    ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::colors::kBgSurface);
                    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(22.0f * dpi_scale, 20.0f * dpi_scale));
                    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 10.0f * dpi_scale);
                    ImGui::BeginChild("##ComparePausedMeshCard", ImVec2(card_w, 0.0f),
                                      ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding,
                                      ImGuiWindowFlags_NoScrollbar);
                    {
                        const ImVec2 wmin = ImGui::GetWindowPos();
                        const ImVec2 wmax(wmin.x + ImGui::GetWindowWidth(), wmin.y + ImGui::GetWindowHeight());
                        ImDrawList* stage_dl = ImGui::GetWindowDrawList();
                        stage_dl->AddRect(wmin, wmax, theme::colors::u32(theme::colors::kBorderStrong),
                                          10.0f * dpi_scale, 0, 1.0f);
                        if (ctx.fonts.ui_semibold)
                            ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
                        ImGui::TextUnformatted("图像对比已临时暂停");
                        if (ctx.fonts.ui_semibold)
                            ImGui::PopFont();
                        ImGui::Spacing();
                        ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kTextSecondary);
                        ImGui::TextWrapped("正在后台生成 Mesh / OSGB，为避免 GPU 显存与纹理并发冲突，图像对比视图将在任务完成后恢复。");
                        ImGui::PopStyleColor();
                        ImGui::Spacing();
                        const float gap = ui_style.ItemSpacing.x;
                        const float bw = (ImGui::GetContentRegionAvail().x - gap) * 0.5f;
                        if (ImGui::Button("返回 3D 视口##CmpBackVp", ImVec2(bw, 0.0f))) {
                            ctx.main_tab = 0;
                        }
                        if (ImGui::IsItemHovered())
                            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
#ifdef GSPLAT_ENABLE_MESH
                        ImGui::SameLine(0.0f, gap);
                        theme::pushPrimaryButtonColors();
                        if (ImGui::Button("查看进度 / 取消##CmpOpenMesh", ImVec2(bw, 0.0f))) {
                            open_mesh_modal(ctx);
                        }
                        if (ImGui::IsItemHovered())
                            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                        theme::popButtonColors();
#endif
                    }
                    ImGui::EndChild();
                    ImGui::PopStyleVar(2);
                    ImGui::PopStyleColor();
                } else {
                    const bool match_cam_fov = (ctx.render_settings.lens_mode == ViewportLensMode::MatchCamera);
                    ctx.compare_panel.draw(
                        ctx.host.device(),
                        ctx.host.pointSampler(),
                        ctx.renderer,
                        ctx.session,
                        cams,
                        ctx.render_settings,
                        dpi_scale,
                        ImGui::GetTime(),
                        ctx.banner_error,
                        ctx.fonts.mono,
                        [&](int idx) {
                            if (idx >= 0 && idx < static_cast<int>(cams.size())) {
                                ctx.main_tab = 0;
                                ctx.nav.jumpToCamera(cams[idx], idx, match_cam_fov);
                            }
                        },
                        ctx.pause_viewport_during_training);
                }
                ctx.nav.update(ctx.frame_dt);
            } else {
                ImGui::InvisibleButton("##ViewportCanvas", avail,
                                       ImGuiButtonFlags_MouseButtonLeft |
                                           ImGuiButtonFlags_MouseButtonRight |
                                           ImGuiButtonFlags_MouseButtonMiddle);
                const bool vp_hovered = ImGui::IsItemHovered();
                const bool vp_active = ImGui::IsItemActive();
                const bool vp_focused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);

                const float gizmo_r = 36.0f * dpi_scale;
                const ImVec2 gizmo_center(
                    rect_max.x - gizmo_r - 18.0f * dpi_scale,
                    rect_max.y - gizmo_r - 18.0f * dpi_scale);
                const bool show_gizmo_now = !ctx.zen_mode && has_any_content && ctx.show_gizmo;
                const bool show_cam_bar = !ctx.zen_mode && !cams.empty() && !load_st.active;
                const float gizmo_left = show_gizmo_now
                                             ? (rect_max.x - gizmo_r * 2.0f - 18.0f * dpi_scale)
                                             : rect_max.x;
                const float max_bar_w = std::max(180.0f * dpi_scale, gizmo_left - rect_min.x - 24.0f * dpi_scale);
                const float bar_w = std::min(480.0f * dpi_scale, max_bar_w);
                const float bar_pad_x = 6.0f * dpi_scale;
                const float bar_pad_y = 5.0f * dpi_scale;
                const float bar_h = ImGui::GetFrameHeight() + bar_pad_y * 2.0f;
                const float ideal_bar_x = rect_min.x + (avail.x - bar_w) * 0.5f;
                const float max_bar_x = std::max(rect_min.x + 12.0f * dpi_scale, gizmo_left - 12.0f * dpi_scale - bar_w);
                const ImVec2 bar_pos(
                    std::clamp(ideal_bar_x, rect_min.x + 12.0f * dpi_scale, max_bar_x),
                    rect_max.y - bar_h - 14.0f * dpi_scale);

                const ImVec2 mouse_pos = ImGui::GetMousePos();
                const float gdx = mouse_pos.x - gizmo_center.x;
                const float gdy = mouse_pos.y - gizmo_center.y;
                const bool over_gizmo = show_gizmo_now &&
                                        (gdx * gdx + gdy * gdy) <= (gizmo_r * gizmo_r);
                auto pt_in_rect = [](ImVec2 p, ImVec2 rmin, float w, float h) {
                    return p.x >= rmin.x && p.x <= rmin.x + w && p.y >= rmin.y && p.y <= rmin.y + h;
                };
                const bool can_interact = has_any_content && !load_st.active;
                const bool over_overlay =
                    !can_interact ||
                    ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId) ||
                    (show_toolbar && pt_in_rect(mouse_pos, tb_pos, tb_w, tb_h)) ||
                    (show_zen_pill && pt_in_rect(mouse_pos, zen_pos, zen_w, zen_h)) ||
                    (show_cam_bar && pt_in_rect(mouse_pos, bar_pos, bar_w, bar_h)) ||
                    (!active_err.empty() && pt_in_rect(mouse_pos, err_pos, err_w, err_h));

                if (can_interact && vp_hovered && !over_gizmo && !over_overlay &&
                    (ImGui::IsMouseClicked(ImGuiMouseButton_Left) ||
                     ImGui::IsMouseClicked(ImGuiMouseButton_Right) ||
                     ImGui::IsMouseClicked(ImGuiMouseButton_Middle))) {
                    ImGui::SetWindowFocus();
                }
                if (can_interact && vp_hovered && over_gizmo && !over_overlay && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                    ctx.gizmo_click_captured = true;
                }
                if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                    ctx.gizmo_click_captured = false;
                }

                ctx.nav.handleInput(can_interact && vp_hovered && !over_gizmo && !over_overlay,
                                    can_interact && vp_active && !ctx.gizmo_click_captured,
                                    can_interact && vp_focused, avail, ctx.frame_dt);

                if (can_interact && vp_active && !ctx.gizmo_click_captured && ctx.nav.isMouseDragging()) {
                    const ImGuiIO& nav_io = ImGui::GetIO();
                    if (ImGui::IsMouseDown(ImGuiMouseButton_Middle) ||
                        (ImGui::IsMouseDown(ImGuiMouseButton_Left) && nav_io.KeyShift)) {
                        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
                    }
                }

                const bool dim_overlays = can_interact && ctx.nav.isMouseDragging() &&
                                          !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId);
                ctx.viewport_overlay_alpha = theme::smoothDamp(
                    ctx.viewport_overlay_alpha, dim_overlays ? 0.22f : 1.0f, 14.0f, ctx.frame_dt);

                const bool match_cam_fov = (ctx.render_settings.lens_mode == ViewportLensMode::MatchCamera);
                const ImGuiIO& cur_io = ImGui::GetIO();
                const bool no_mods = !cur_io.KeyCtrl && !cur_io.KeyAlt && !cur_io.KeySuper;
                if (can_interact && no_mods && !cur_io.WantTextInput && !ImGui::IsAnyItemActive() &&
                    !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId)) {
                    if (ImGui::IsKeyPressed(ImGuiKey_LeftBracket))
                        ctx.nav.stepCamera(cams, -1, match_cam_fov);
                    if (ImGui::IsKeyPressed(ImGuiKey_RightBracket))
                        ctx.nav.stepCamera(cams, 1, match_cam_fov);
                    if (ImGui::IsKeyPressed(ImGuiKey_H) || ImGui::IsKeyPressed(ImGuiKey_F))
                        ctx.nav.resetHome(ctx.render_settings.vfov_deg);
                    if (ImGui::IsKeyPressed(ImGuiKey_F12)) {
#ifdef GSPLAT_ENABLE_MESH
                        const bool can_shot = viewing_mesh ? ctx.mesh_viewer.renderer().valid() : ctx.viewport_tex.valid();
#else
                        const bool can_shot = ctx.viewport_tex.valid();
#endif
                        if (can_shot) {
                            if (auto dst = D3D11Host::pickSaveFile(
                                    ctx.host.hwnd(), L"保存当前视口截图", L"PNG 图像 (*.png)", L"*.png", L"png", L"screenshot.png");
                                !dst.empty()) {
                                std::string shot_err;
#ifdef GSPLAT_ENABLE_MESH
                                const bool shot_ok = viewing_mesh
                                                         ? ctx.mesh_viewer.saveScreenshotPng(dst, shot_err)
                                                         : ctx.viewport_bridge.saveScreenshotPng(ctx.viewport_tex, dst, shot_err);
#else
                                const bool shot_ok = ctx.viewport_bridge.saveScreenshotPng(ctx.viewport_tex, dst, shot_err);
#endif
                                if (shot_ok) {
                                    ctx.showToast("已保存截图: " + geosun::splat::core::path_to_utf8(dst.filename()),
                                                  ImGui::GetTime(), ToastLevel::Success, dst.parent_path());
                                } else {
                                    ctx.banner_error = shot_err;
                                    ctx.showToast(shot_err, ImGui::GetTime(), ToastLevel::Error);
                                }
                            }
                        }
                    }
                }

                ctx.nav.update(ctx.frame_dt);

                if (ctx.nav.lockedCameraIndex() < 0 && !ctx.nav.isGliding() &&
                    std::abs(ctx.nav.vfovDeg() - ctx.render_settings.vfov_deg) > 1e-3f) {
                    ctx.nav.setVfovDeg(ctx.render_settings.vfov_deg);
                }

                const int locked_idx = ctx.nav.lockedCameraIndex();
                const CameraEntry* locked_cam =
                    (locked_idx >= 0 && locked_idx < static_cast<int>(cams.size())) ? &cams[locked_idx] : nullptr;

                const bool training_active = (ctx.stats.state == app::SessionState::Training);
                const float scale = ctx.nav.renderScale(
                    ctx.frame_dt, ctx.last_full_render_ms, training_active, ctx.stats.splat_count, avail.x, avail.y);
                const int target_w = std::max(64, static_cast<int>(avail.x * scale));
                const int target_h = std::max(64, static_cast<int>(avail.y * scale));
                const bool size_changed = (target_w != ctx.last_render_w || target_h != ctx.last_render_h);
                if (ctx.nav.consumeDirty() || size_changed) {
                    ctx.nav_render_pending = true;
                }
                if (ctx.session.consumeTrainingRenderDirty()) {
                    ctx.training_render_pending = true;
                }
                const double splat_interval =
                    (ctx.stats.splat_count >= 5000000) ? 1.5 :
                    (ctx.stats.splat_count >= 2000000) ? 0.75 : 0.35;
                const double cost_basis_ms = (ctx.last_viewer_gpu_ms > 0.0) ? ctx.last_viewer_gpu_ms : ctx.last_render_ms;
                const double cost_interval =
                    (cost_basis_ms > 0.0) ? std::clamp(cost_basis_ms * 0.04, 0.25, 3.0) : 0.25;
                const double train_viewport_interval_sec = std::max(splat_interval, cost_interval);
                const double now_sec = ImGui::GetTime();
                const bool minimized = (IsIconic(ctx.host.hwnd()) != 0);

                const bool viewing_initial_pc =
                    (ctx.render_settings.display_mode == DisplayMode::PointCloud) &&
                    ctx.session.hasPointCloud() &&
                    (ctx.render_settings.point_cloud_source == PointCloudSource::Initial ||
                     !ctx.session.hasSplats());

                const double interact_cost_ms = (ctx.interact_render_ema_ms > 0.0) ? ctx.interact_render_ema_ms : 3.0;
                const double train_interact_interval_sec = std::clamp(interact_cost_ms * 0.0035, 0.013, 0.033);
                const bool interact_render_due =
                    ctx.nav_render_pending &&
                    (!training_active ||
                     (now_sec - ctx.last_viewport_render_sec) >= train_interact_interval_sec);

                const bool train_render_due =
                    viewing_initial_pc
                        ? false
                        : (!training_active
                               ? ctx.training_render_pending
                               : (!ctx.pause_viewport_during_training &&
                                  ctx.training_render_pending &&
                                  (now_sec - ctx.last_train_viewport_render_sec) >= train_viewport_interval_sec));

                const bool err_backoff = (now_sec - ctx.last_viewport_err_sec) < 0.5;
                ImDrawList* dl = ImGui::GetWindowDrawList();
#ifdef GSPLAT_ENABLE_MESH
                if (viewing_mesh) {
                    const int mesh_w = std::max(64, static_cast<int>(avail.x));
                    const int mesh_h = std::max(64, static_cast<int>(avail.y));
                    const bool mesh_size_changed = (mesh_w != ctx.last_render_w || mesh_h != ctx.last_render_h);
                    const bool force_render =
                        ctx.nav_render_pending || mesh_size_changed || !ctx.mesh_viewer.renderer().valid();
                    if (!minimized && !err_backoff) {
                        const auto t0 = std::chrono::steady_clock::now();
                        std::string render_err;
                        if (ctx.mesh_viewer.updateAndRender(
                                ctx.nav, locked_cam, ctx.render_settings.lens_mode,
                                mesh_w, mesh_h, ctx.mesh_render_settings, force_render, render_err)) {
                            const double wall_ms = std::chrono::duration<double, std::milli>(
                                                       std::chrono::steady_clock::now() - t0)
                                                       .count();
                            ctx.last_render_w = mesh_w;
                            ctx.last_render_h = mesh_h;
                            if (force_render || ctx.last_render_ms <= 0.0 || wall_ms > 0.2) {
                                ctx.last_render_ms = wall_ms;
                                ctx.last_full_render_ms = wall_ms;
                            }
                            ctx.nav_render_pending = false;
                            ctx.last_viewport_render_sec = now_sec;
                        } else {
                            ctx.last_viewport_render_sec = now_sec;
                            ctx.last_viewport_err_sec = now_sec;
                            if (!render_err.empty()) {
                                ctx.banner_error = render_err;
                            }
                        }
                    }
                    if (ctx.mesh_viewer.renderer().valid()) {
                        dl->AddImage(
                            reinterpret_cast<ImTextureID>(ctx.mesh_viewer.renderer().imgui_tex_id()),
                            rect_min,
                            rect_max,
                            ImVec2(0.0f, 0.0f),
                            ImVec2(ctx.mesh_viewer.renderer().uv_max_x(), ctx.mesh_viewer.renderer().uv_max_y()));
                    } else {
                        drawEmptyViewportBackdrop(dl, rect_min, rect_max, dpi_scale);
                    }
                } else
#endif
                {
                    const bool rad_paused_for_mesh =
                        ctx.rad_suspended_for_mesh && ctx.isMeshing() && ctx.session.hasStreamingRadPreview();
                    if (rad_paused_for_mesh) {
                        drawEmptyViewportBackdrop(dl, rect_min, rect_max, dpi_scale);
                        const char* suspend_msg = "网格生成中，已暂时释放 .rad 显存池以保障 8 GB 低显存稳定";
                        ImGui::PushFont(nullptr, theme::kFontSizeBody);
                        const ImVec2 tsz = ImGui::CalcTextSize(suspend_msg);
                        const float pad_x = 16.0f * dpi_scale;
                        const float pad_y = 10.0f * dpi_scale;
                        const ImVec2 bmin(rect_min.x + (avail.x - tsz.x) * 0.5f - pad_x,
                                          rect_min.y + (avail.y - tsz.y) * 0.5f - pad_y);
                        const ImVec2 bmax(bmin.x + tsz.x + pad_x * 2.0f, bmin.y + tsz.y + pad_y * 2.0f);
                        dl->AddRectFilled(bmin, bmax, IM_COL32(14, 17, 22, 220), 8.0f * dpi_scale);
                        dl->AddRect(bmin, bmax, theme::colors::u32(theme::colors::kBorderStrong), 8.0f * dpi_scale, 0, 1.0f);
                        dl->AddText(ImVec2(bmin.x + pad_x, bmin.y + pad_y),
                                    theme::colors::u32(theme::colors::kTextSecondary), suspend_msg);
                        ImGui::PopFont();
                    } else {
                    const bool full_render_due =
                        interact_render_due || train_render_due || !ctx.viewport_tex.valid();
                    const bool rad_poll_only =
                        !full_render_due && !training_active && ctx.rad_stream_poll_pending && !ctx.nav.isInteracting();
                    if (!minimized && !err_backoff && ctx.session.hasRenderableContent() &&
                        (full_render_due || rad_poll_only)) {
                        const auto t0 = std::chrono::steady_clock::now();
                        std::string render_err;
                        bool render_skipped = false;
                        if (ctx.viewport_bridge.renderViewport(
                                ctx.session, ctx.renderer, ctx.host.device(), ctx.viewport_tex,
                                ctx.nav, target_w, target_h, ctx.render_settings, render_err,
                                rad_poll_only, &render_skipped)) {
                            if (!render_skipped) {
                                ctx.last_render_w = target_w;
                                ctx.last_render_h = target_h;
                                const double wall_ms = std::chrono::duration<double, std::milli>(
                                                           std::chrono::steady_clock::now() - t0)
                                                           .count();
                                const double gpu_ms = ctx.renderer.lastGpuRenderMs();
                                ctx.last_viewer_gpu_ms = (gpu_ms > 0.0) ? gpu_ms : wall_ms;
                                ctx.last_render_ms = (training_active && gpu_ms > 0.0) ? gpu_ms : wall_ms;
                                if (training_active && (ctx.nav.isInteracting() || scale < 0.99f)) {
                                    const double sample_ms = (gpu_ms > 0.0) ? gpu_ms : wall_ms;
                                    ctx.interact_render_ema_ms =
                                        (ctx.interact_render_ema_ms > 0.0)
                                            ? (0.75 * ctx.interact_render_ema_ms + 0.25 * sample_ms)
                                            : sample_ms;
                                }
                                if (scale >= 0.99f)
                                    ctx.last_full_render_ms = ctx.last_viewer_gpu_ms;
                                ctx.last_viewport_render_sec = now_sec;
                                ctx.last_train_viewport_render_sec = now_sec;
                            }
                            ctx.nav_render_pending = false;
                            ctx.rad_stream_poll_pending = (!training_active && ctx.renderer.hasPendingRadStreaming());
                            ctx.training_render_pending = false;
                        } else {
                            ctx.rad_stream_poll_pending = false;
                            ctx.last_viewport_render_sec = now_sec;
                            ctx.last_viewport_err_sec = now_sec;
                            if (!render_err.empty())
                                ctx.banner_error = render_err;
                        }
                    }

                    if (ctx.viewport_tex.valid() && ctx.session.hasRenderableContent()) {
                        dl->AddImage(
                            reinterpret_cast<ImTextureID>(ctx.viewport_tex.imguiTexId()),
                            rect_min,
                            rect_max,
                            ImVec2(0.0f, 0.0f),
                            ImVec2(ctx.viewport_tex.uvMaxX(), ctx.viewport_tex.uvMaxY()));
                    } else {
                        drawEmptyViewportBackdrop(dl, rect_min, rect_max, dpi_scale);
                    }
                    }
                }

                const bool active_non_pinhole =
                    !viewing_mesh &&
                    (ctx.render_settings.lens_mode == ViewportLensMode::Fisheye ||
                     ctx.render_settings.lens_mode == ViewportLensMode::Equirectangular ||
                     (ctx.render_settings.lens_mode == ViewportLensMode::MatchCamera &&
                      locked_cam != nullptr && !ctx.nav.isGliding() &&
                      locked_cam->model_type != geosun::splat::core::CameraModelType::PINHOLE));

                int hovered_frustum = -1;
                if (!active_non_pinhole && has_any_content && ctx.render_settings.show_frustums &&
                    !cams.empty() && vp_hovered && !over_gizmo && !over_overlay) {
                    hovered_frustum = ctx.nav.pickFrustum(mouse_pos, rect_min, rect_max, cams, dpi_scale);
                    if (hovered_frustum >= 0) {
                        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                        const auto& hc = cams[hovered_frustum];
                        ImGui::SetTooltip("#%d %s%s\n点击跳转到此相机",
                                          hovered_frustum,
                                          hc.is_val ? "[Val] " : "",
                                          hc.name.c_str());
                        if (ImGui::IsMouseReleased(ImGuiMouseButton_Left) &&
                            ImGui::GetIO().MouseDragMaxDistanceSqr[ImGuiMouseButton_Left] < 16.0f) {
                            ctx.nav.jumpToCamera(hc, hovered_frustum, match_cam_fov);
                        }
                    }
                }

                int hovered_part_block = -1;
                if (!active_non_pinhole && has_any_content && has_part_blocks &&
                    ctx.render_settings.show_partition_blocks && hovered_frustum < 0 &&
                    vp_hovered && !over_gizmo && !over_overlay) {
                    hovered_part_block = ctx.nav.pickPartitionBlock(
                        mouse_pos, rect_min, rect_max, part_snap->blocks,
                        ctx.selected_partition_block_idx, dpi_scale);
                    if (hovered_part_block >= 0 &&
                        hovered_part_block < static_cast<int>(part_snap->blocks.size())) {
                        const auto& hb = part_snap->blocks[static_cast<std::size_t>(hovered_part_block)];
                        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                        const char* st_zh = "待训练";
                        using BStatus = geosun::splat::training::partition::PartitionBlockStatus;
                        if (hb.status == BStatus::Running) st_zh = "训练中";
                        else if (hb.status == BStatus::Completed) st_zh = "已完成";
                        else if (hb.status == BStatus::Resumed) st_zh = "续训复用";
                        else if (hb.status == BStatus::SkippedEmpty) st_zh = "空块跳过";
                        else if (hb.status == BStatus::Failed) st_zh = "失败";
                        const std::string tip = std::format(
                            "{} · {}\n相机: {} · 预估: {} · 进度: {}/{}\n单击选中 · 双击聚焦",
                            hb.id, st_zh, hb.assigned_cameras,
                            theme::formatCount(static_cast<int64_t>(hb.estimated_splats)),
                            hb.current_iter, std::max(1, hb.planned_iters));
                        ImGui::SetTooltip("%s", tip.c_str());
                        if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                            ctx.selected_partition_block_idx = hovered_part_block;
                            ctx.nav.frameBounds(glm::vec3(hb.core_min), glm::vec3(hb.core_max));
                            ctx.nav.markDirty();
                        } else if (ImGui::IsMouseReleased(ImGuiMouseButton_Left) &&
                                   ImGui::GetIO().MouseDragMaxDistanceSqr[ImGuiMouseButton_Left] < 16.0f) {
                            ctx.selected_partition_block_idx = hovered_part_block;
                            ctx.nav.markDirty();
                        }
                    }
                }
                ctx.hovered_partition_block_idx = hovered_part_block;

                if (!active_non_pinhole) {
                    if (has_part_blocks) {
                        ctx.nav.drawPartitionOverlays(
                            dl,
                            rect_min,
                            rect_max,
                            part_snap->blocks,
                            part_snap->current_block_index,
                            ctx.selected_partition_block_idx,
                            hovered_part_block,
                            ctx.render_settings.show_partition_blocks,
                            ctx.render_settings.show_partition_halo,
                            dpi_scale);
                    }
                    ctx.nav.drawOverlays(
                        dl,
                        rect_min,
                        rect_max,
                        cams,
                        ctx.render_settings.show_frustums,
                        ctx.session.cropboxGeom(),
                        ctx.render_settings.show_cropbox,
                        hovered_frustum);
                }

                if (show_gizmo_now) {
                    ctx.nav.drawOrientationGizmo(dl, gizmo_center, gizmo_r, dpi_scale,
                                                 vp_hovered && !over_overlay && !ctx.nav.isMouseDragging());
                }

                if (!has_any_content && !load_st.active && !mesh_loading) {
                    drawWelcomeLauncher(ctx, dl, rect_min, avail, dpi_scale);
                } else if (has_any_content) {
                    ImGui::PushStyleVar(ImGuiStyleVar_Alpha, ctx.viewport_overlay_alpha);

                    if (!ctx.zen_mode && ctx.show_hud) {
                        std::string hud_text;
#ifdef GSPLAT_ENABLE_MESH
                        if (viewing_mesh) {
                            const auto minfo = ctx.mesh_viewer.info();
                            const char* m_lbl = "纹理";
                            switch (ctx.mesh_render_settings.display_mode) {
                            case MeshDisplayMode::Textured:
                                m_lbl = "纹理";
                                break;
                            case MeshDisplayMode::Shaded:
                                m_lbl = "白模";
                                break;
                            case MeshDisplayMode::Normal:
                                m_lbl = "法线";
                                break;
                            case MeshDisplayMode::LodLevel:
                                m_lbl = "LOD";
                                break;
                            }
                            std::string mode_part = m_lbl;
                            if (ctx.mesh_render_settings.wireframe_overlay)
                                mode_part += " + 线框";
                            const double render_fps = (ctx.last_render_ms > 0.05) ? (1000.0 / ctx.last_render_ms) : 0.0;
                            hud_text = (render_fps > 0.0)
                                           ? std::format("{} · {:.0f} FPS ({:.1f}ms)", mode_part, render_fps, ctx.last_render_ms)
                                           : std::format("{} · {:.1f}ms", mode_part, ctx.last_render_ms);
                            hud_text += std::format(" · {} 三角面",
                                                    theme::formatCount(static_cast<int64_t>(minfo.triangle_count)));
                            if (minfo.kind == MeshAssetKind::Osgb) {
                                const double gpu_mb = static_cast<double>(minfo.gpu_bytes) / (1024.0 * 1024.0);
                                hud_text += std::format(" · 瓦片 {}/{} · {:.0f} MB",
                                                        minfo.drawn_tiles, minfo.resident_tiles, gpu_mb);
                                if (minfo.queued_tiles > 0 || minfo.loading) {
                                    hud_text += " · 加载中";
                                }
                            }
                            if (minfo.forced_perspective_fallback) {
                                hud_text += " · 透视";
                            }
                        } else
#endif
                        {
                            const char* mode_lbl = "RGB";
                            switch (ctx.render_settings.display_mode) {
                            case DisplayMode::RGB:
                                mode_lbl = "RGB";
                                break;
                            case DisplayMode::Depth:
                                mode_lbl = "深度";
                                break;
                            case DisplayMode::Normal:
                                mode_lbl = "法线";
                                break;
                            case DisplayMode::Alpha:
                                mode_lbl = "Alpha";
                                break;
                            case DisplayMode::Rings:
                                mode_lbl = "椭圆环";
                                break;
                            case DisplayMode::PointCloud: {
                                const bool use_gaussian_pc =
                                    ctx.session.hasSplats() &&
                                    (ctx.render_settings.point_cloud_source == PointCloudSource::Gaussians ||
                                     !ctx.session.hasPointCloud());
                                mode_lbl = use_gaussian_pc ? "点云 (高斯)" : "点云 (初始)";
                                break;
                            }
                            }
                            const double render_fps = (ctx.last_render_ms > 0.05) ? (1000.0 / ctx.last_render_ms) : 0.0;
                            const bool effective_lab = ctx.lab_mode && ctx.isDatasetScene();
                            if (!effective_lab) {
                                hud_text = (render_fps > 0.0)
                                               ? std::format("{} · {:.0f} FPS", mode_lbl, render_fps)
                                               : std::format("{} · {:.1f}ms", mode_lbl, ctx.last_render_ms);
                            } else {
                                hud_text = (render_fps > 0.0)
                                               ? std::format("{}x{} · {:.1f}ms ({:.0f} FPS) · {}",
                                                             ctx.last_render_w, ctx.last_render_h, ctx.last_render_ms, render_fps, mode_lbl)
                                               : std::format("{}x{} · {:.1f}ms · {}",
                                                             ctx.last_render_w, ctx.last_render_h, ctx.last_render_ms, mode_lbl);
                            }
                            if (ctx.render_settings.lens_mode == ViewportLensMode::MatchCamera)
                                hud_text += " · 匹配相机";
                            else if (ctx.render_settings.lens_mode == ViewportLensMode::Fisheye)
                                hud_text += std::format(" · 鱼眼 {:.0f}°", ctx.render_settings.fisheye_fov_deg);
                            else if (ctx.render_settings.lens_mode == ViewportLensMode::Equirectangular)
                                hud_text += " · 360°";
                            if (scale < 0.99f)
                                hud_text += " · Preview";
                        }

                        if (ctx.fonts.mono)
                            ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeMono);
                        const float hud_pad_x = 10.0f * dpi_scale;
                        const float hud_pad_y = 5.0f * dpi_scale;
                        const float full_w = ImGui::CalcTextSize(hud_text.c_str()).x + hud_pad_x * 2.0f;
                        const float max_top_hud_w =
                            show_toolbar ? std::max(0.0f, avail.x - tb_w - 36.0f * dpi_scale) : (avail.x - 24.0f * dpi_scale);

                        float hud_y = rect_min.y + 10.0f * dpi_scale;
                        if (show_toolbar && full_w > max_top_hud_w) {
                            hud_y = rect_min.y + tb_h + 18.0f * dpi_scale;
                            const float max_below_w = std::max(80.0f * dpi_scale, avail.x - 24.0f * dpi_scale);
                            if (full_w > max_below_w)
                                hud_text = truncateUtf8ToWidth(hud_text, max_below_w - hud_pad_x * 2.0f);
                        }

                        const ImVec2 hud_tsz = ImGui::CalcTextSize(hud_text.c_str());
                        const float hud_w = hud_tsz.x + hud_pad_x * 2.0f;
                        const float hud_h = hud_tsz.y + hud_pad_y * 2.0f;
                        const ImVec2 hmin(rect_min.x + 12.0f * dpi_scale, hud_y);
                        const ImVec2 hmax(hmin.x + hud_w, hmin.y + hud_h);
                        theme::drawFloatingShadow(dl, hmin, hmax, 7.0f * dpi_scale, dpi_scale);

                        ImGui::SetCursorScreenPos(hmin);
                        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.055f, 0.063f, 0.075f, 0.84f));
                        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(hud_pad_x, hud_pad_y));
                        ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 7.0f * dpi_scale);
                        ImGui::BeginChild("##VpHud", ImVec2(hud_w, hud_h),
                                          ImGuiChildFlags_AlwaysUseWindowPadding,
                                          ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoInputs);
                        {
                            ImGui::GetWindowDrawList()->AddRect(
                                hmin, hmax, ImGui::GetColorU32(theme::colors::kBorderStrong), 7.0f * dpi_scale, 0, 1.0f);
                            ImGui::TextColored(theme::colors::kTextSecondary, "%s", hud_text.c_str());
                        }
                        ImGui::EndChild();
                        ImGui::PopStyleVar(2);
                        ImGui::PopStyleColor();
                        if (ctx.fonts.mono)
                            ImGui::PopFont();
                    }

                    // Active spatial partition stage pill at top-center of viewport
                    if (!ctx.zen_mode && st.is_partitioned &&
                        (st.state == app::SessionState::Training || st.state == app::SessionState::Paused)) {
                        const int pct = std::clamp(
                            static_cast<int>(std::lround(st.partition_overall_progress * 100.0f)), 0, 100);
                        std::string pill_txt;
                        if (st.partition_phase == geosun::splat::training::partition::PartitionPhase::BuildingRad) {
                            pill_txt = "分块训练 · 正在构建 .rad 流式预览...";
                        } else if (!st.partition_stage_label.empty()) {
                            pill_txt = (st.total_iterations > 1)
                                           ? std::format("分块 · {} · {}/{} ({}%)",
                                                         st.partition_stage_label,
                                                         st.iteration, st.total_iterations, pct)
                                           : std::format("分块 · {} ({}%)", st.partition_stage_label, pct);
                        } else {
                            pill_txt = std::format("分块训练 · {}%", pct);
                        }
                        if (st.state == app::SessionState::Paused) {
                            pill_txt += " · 已暂停";
                        }

                        if (ctx.fonts.mono)
                            ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                        else
                            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                        const float p_pad_x = 11.0f * dpi_scale;
                        const float p_pad_y = 5.0f * dpi_scale;
                        const float max_pill_w = std::max(120.0f * dpi_scale, avail.x - 40.0f * dpi_scale);
                        const std::string disp_pill = truncateUtf8ToWidth(pill_txt, max_pill_w - p_pad_x * 2.0f);
                        const ImVec2 ptsz = ImGui::CalcTextSize(disp_pill.c_str());
                        const float pw = ptsz.x + p_pad_x * 2.0f;
                        const float ph = ptsz.y + p_pad_y * 2.0f;
                        const float py = rect_min.y + tb_h + 18.0f * dpi_scale;
                        const ImVec2 pmin(rect_min.x + std::max(12.0f * dpi_scale, (avail.x - pw) * 0.5f), py);
                        const ImVec2 pmax(pmin.x + pw, pmin.y + ph);
                        const ImVec4 accent_c = (st.state == app::SessionState::Paused)
                                                    ? theme::colors::kWarning
                                                    : theme::colors::kAccent;
                        dl->AddRectFilled(pmin, pmax, IM_COL32(14, 17, 22, 224), 7.0f * dpi_scale);
                        dl->AddRect(pmin, pmax, theme::colors::u32(accent_c), 7.0f * dpi_scale, 0, 1.0f);
                        dl->AddText(ImVec2(pmin.x + p_pad_x, pmin.y + p_pad_y),
                                    theme::colors::u32(theme::colors::kTextPrimary), disp_pill.c_str());
                        ImGui::PopFont();
                    }

                    if (show_toolbar) {
                        theme::drawFloatingShadow(
                            dl, tb_pos,
                            ImVec2(tb_pos.x + tb_w, tb_pos.y + tb_h),
                            8.0f * dpi_scale, dpi_scale);
                        ImGui::SetCursorScreenPos(tb_pos);
                        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.055f, 0.063f, 0.075f, 0.88f));
                        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(tb_pad_x, tb_pad_y));
                        ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 8.0f * dpi_scale);
                        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ui_style.ItemSpacing.x * 0.6f, 0.0f));
                        ImGui::BeginChild("##VpToolbar", ImVec2(tb_w, tb_h), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
                        {
                            ImDrawList* tdl = ImGui::GetWindowDrawList();
                            tdl->AddRect(
                                tb_pos, ImVec2(tb_pos.x + tb_w, tb_pos.y + tb_h),
                                ImGui::GetColorU32(theme::colors::kBorderStrong), 8.0f * dpi_scale, 0, 1.0f);

                            ImGui::SetCursorPos(ImVec2(tb_pad_x, tb_pad_y));
#ifdef GSPLAT_ENABLE_MESH
                            if (both_loaded) {
                                int src_idx = (ctx.viewport_source == GuiAppContext::ViewportSource::Mesh) ? 1 : 0;
                                if (theme::segmentedToggle("##VpSrcSeg", kSrcModes, 2, &src_idx, icon_btn_sz)) {
                                    ctx.viewport_source = (src_idx == 1)
                                                              ? GuiAppContext::ViewportSource::Mesh
                                                              : GuiAppContext::ViewportSource::Splat;
                                    ctx.nav_render_pending = true;
                                    ctx.nav.markDirty();
                                }
                                ImGui::SameLine();
                                if (theme::ghostIconButton("##VpUnloadMesh", theme::IconType::Close,
                                                           "卸载对比网格", false, icon_btn_sz)) {
                                    ctx.unloadMeshViewer();
                                }
                                ImGui::SameLine();
                            }
                            if (viewing_mesh) {
                                const char* const* m_labels = mesh_is_osgb ? kMeshModes4 : kMeshModes3;
                                const int m_count = mesh_is_osgb ? 4 : 3;
                                int mdm = static_cast<int>(ctx.mesh_render_settings.display_mode);
                                if (mdm >= m_count)
                                    mdm = 0;
                                if (theme::segmentedToggle("##VpMeshDispSeg", m_labels, m_count, &mdm, icon_btn_sz)) {
                                    ctx.mesh_render_settings.display_mode = static_cast<MeshDisplayMode>(mdm);
                                    ctx.nav.markDirty();
                                }
                                ImGui::SameLine();
                                const bool wire_on = ctx.mesh_render_settings.wireframe_overlay;
                                ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, wire_on ? 1.0f : 0.0f);
                                ImGui::PushStyleColor(ImGuiCol_Button,
                                                      wire_on ? theme::colors::kAccentMuted : ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
                                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, theme::colors::kBgInteractive);
                                ImGui::PushStyleColor(ImGuiCol_ButtonActive, theme::colors::kBgInteractiveHover);
                                ImGui::PushStyleColor(ImGuiCol_Border, theme::colors::kAccentBorder);
                                ImGui::PushStyleColor(ImGuiCol_Text,
                                                      wire_on ? theme::colors::kAccentHover : theme::colors::kTextSecondary);
                                if (ImGui::Button("线框##VpWire", ImVec2(wire_w, icon_btn_sz))) {
                                    ctx.mesh_render_settings.wireframe_overlay = !wire_on;
                                    ctx.nav.markDirty();
                                }
                                if (ImGui::IsItemHovered()) {
                                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                                    ImGui::SetTooltip("切换网格线框叠加");
                                }
                                ImGui::PopStyleColor(5);
                                ImGui::PopStyleVar();
                                if (!cams.empty()) {
                                    ImGui::SameLine();
                                    if (theme::ghostIconButton("##VpFrustums", theme::IconType::Camera,
                                                               "显示/隐藏相机视锥", ctx.render_settings.show_frustums, icon_btn_sz)) {
                                        ctx.render_settings.show_frustums = !ctx.render_settings.show_frustums;
                                        ctx.nav.markDirty();
                                    }
                                }
                            } else
#endif
                            {
                                int dm = std::clamp(static_cast<int>(ctx.render_settings.display_mode), 0, IM_ARRAYSIZE(kVpModes) - 1);
                                if (theme::segmentedToggle("##VpDispSeg", kVpModes, IM_ARRAYSIZE(kVpModes), &dm, icon_btn_sz)) {
                                    ctx.render_settings.display_mode = static_cast<DisplayMode>(dm);
                                    ctx.nav.markDirty();
                                }
                                ImGui::SameLine();
                                if (theme::ghostIconButton("##VpFrustums", theme::IconType::Camera,
                                                           "显示/隐藏相机视锥", ctx.render_settings.show_frustums, icon_btn_sz)) {
                                    ctx.render_settings.show_frustums = !ctx.render_settings.show_frustums;
                                    ctx.nav.markDirty();
                                }
                            }
                            if (has_cb) {
                                ImGui::SameLine();
                                if (theme::ghostIconButton("##VpCropBox", theme::IconType::Box,
                                                           "显示/隐藏 CropBox 线框", ctx.render_settings.show_cropbox, icon_btn_sz)) {
                                    ctx.render_settings.show_cropbox = !ctx.render_settings.show_cropbox;
                                    ctx.nav.markDirty();
                                }
                            }
                            if (has_part_blocks) {
                                auto draw_tb_toggle = [&](const char* lbl, const char* tip, bool& flag, float btn_w) {
                                    ImGui::SameLine();
                                    const bool on = flag;
                                    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, on ? 1.0f : 0.0f);
                                    ImGui::PushStyleColor(ImGuiCol_Button,
                                                          on ? theme::colors::kAccentMuted : ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
                                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, theme::colors::kBgInteractive);
                                    ImGui::PushStyleColor(ImGuiCol_ButtonActive, theme::colors::kBgInteractiveHover);
                                    ImGui::PushStyleColor(ImGuiCol_Border, theme::colors::kAccentBorder);
                                    ImGui::PushStyleColor(ImGuiCol_Text,
                                                          on ? theme::colors::kAccentHover : theme::colors::kTextSecondary);
                                    if (ImGui::Button(lbl, ImVec2(btn_w, icon_btn_sz))) {
                                        flag = !on;
                                        ctx.nav.markDirty();
                                    }
                                    if (ImGui::IsItemHovered()) {
                                        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                                        ImGui::SetTooltip("%s", tip);
                                    }
                                    ImGui::PopStyleColor(5);
                                    ImGui::PopStyleVar();
                                };
                                draw_tb_toggle("分块##VpPartBox", "显示/隐藏 3D 分块 Core 边界框",
                                               ctx.render_settings.show_partition_blocks, part_box_w);
                                draw_tb_toggle("Halo##VpPartHalo", "显示/隐藏当前块/选中块的 Halo 缓冲虚框",
                                               ctx.render_settings.show_partition_halo, part_halo_w);
                            }
                            ImGui::SameLine();
                            const bool qp_open = ImGui::IsPopupOpen("##VpQuickPop");
                            if (theme::ghostIconButton("##VpQuickPopBtn", theme::IconType::Sliders,
                                                       "快捷渲染参数", qp_open, icon_btn_sz)) {
                                ImGui::OpenPopup("##VpQuickPop");
                            }
                            const ImVec2 qp_max = ImGui::GetItemRectMax();
                            ImGui::SetNextWindowPos(ImVec2(qp_max.x, qp_max.y + 6.0f * dpi_scale),
                                                    ImGuiCond_Appearing, ImVec2(1.0f, 0.0f));
                            if (theme::PopupScope pop("##VpQuickPop", dpi_scale); pop) {
                                const float ctrl_w = 192.0f * dpi_scale;
#ifdef GSPLAT_ENABLE_MESH
                                if (viewing_mesh) {
                                    if (ImGui::BeginTable("##QpMeshToggles", 2, ImGuiTableFlags_SizingStretchProp)) {
                                        ImGui::TableSetupColumn("Label", ImGuiTableColumnFlags_WidthStretch, 0.72f);
                                        ImGui::TableSetupColumn("Ctrl", ImGuiTableColumnFlags_WidthFixed, 48.0f * dpi_scale);
                                        auto qpm_toggle = [&](const char* lbl, const char* tid, bool* val) {
                                            ImGui::TableNextRow();
                                            ImGui::TableNextColumn();
                                            ImGui::AlignTextToFramePadding();
                                            ImGui::TextUnformatted(lbl);
                                            ImGui::TableNextColumn();
                                            if (theme::toggleSwitch(tid, val)) {
                                                ctx.nav.markDirty();
                                            }
                                        };
                                        qpm_toggle("背面剔除", "##QpMeshCull", &ctx.mesh_render_settings.backface_culling);
                                        if (mesh_is_osgb) {
                                            qpm_toggle("锁定当前 LOD", "##QpMeshFreeze", &ctx.mesh_render_settings.lod_freeze);
                                        }
                                        qpm_toggle("3D 坐标轴导航球", "##QpGizmo", &ctx.show_gizmo);
                                        qpm_toggle("视口性能 HUD", "##QpHud", &ctx.show_hud);
                                        ImGui::EndTable();
                                    }
                                    if (mesh_is_osgb) {
                                        ImGui::Spacing();
                                        ImGui::SetNextItemWidth(ctrl_w);
                                        if (ImGui::SliderFloat("LOD 精细度", &ctx.mesh_render_settings.lod_bias, 0.5f, 2.0f, "%.2fx")) {
                                            ctx.nav.markDirty();
                                        }
                                    }
                                    ImGui::Spacing();
                                    if (ImGui::Button("重置视角 (H)##QpMeshHome", ImVec2(ctrl_w, 0.0f))) {
                                        ctx.nav.resetHome(ctx.render_settings.vfov_deg);
                                        ctx.nav.markDirty();
                                    }
                                    if (ImGui::IsItemHovered())
                                        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                                } else
#endif
                                {
                                    constexpr const char* kLensModes[] = {
                                        "透视 (Pinhole)", "匹配原相机", "鱼眼 (Fisheye)", "360° 全景 (Equirect)"};
                                    int lm = static_cast<int>(ctx.render_settings.lens_mode);
                                    ImGui::SetNextItemWidth(ctrl_w);
                                    if (theme::combo("镜头模型", &lm, kLensModes, IM_ARRAYSIZE(kLensModes))) {
                                        ctx.render_settings.lens_mode = static_cast<ViewportLensMode>(lm);
                                        if (ctx.render_settings.lens_mode == ViewportLensMode::Pinhole) {
                                            ctx.nav.setVfovDeg(ctx.render_settings.vfov_deg);
                                        } else if (ctx.render_settings.lens_mode == ViewportLensMode::MatchCamera &&
                                                   locked_cam != nullptr &&
                                                   locked_cam->model_type == geosun::splat::core::CameraModelType::PINHOLE) {
                                            ctx.nav.setVfovDeg(locked_cam->vfov_deg);
                                        }
                                        ctx.nav.markDirty();
                                    }
                                    if (ctx.render_settings.lens_mode == ViewportLensMode::Pinhole ||
                                        ctx.render_settings.lens_mode == ViewportLensMode::MatchCamera) {
                                        const bool fov_locked_to_cam =
                                            (ctx.render_settings.lens_mode == ViewportLensMode::MatchCamera &&
                                             locked_cam != nullptr && !ctx.nav.isGliding());
                                        ImGui::BeginDisabled(fov_locked_to_cam);
                                        ImGui::SetNextItemWidth(ctrl_w);
                                        if (ImGui::SliderFloat("视口 FOV", &ctx.render_settings.vfov_deg, 25.0f, 120.0f, "%.0f°")) {
                                            ctx.nav.setVfovDeg(ctx.render_settings.vfov_deg);
                                        }
                                        ImGui::EndDisabled();
                                    } else if (ctx.render_settings.lens_mode == ViewportLensMode::Fisheye) {
                                        ImGui::SetNextItemWidth(ctrl_w);
                                        if (ImGui::SliderFloat("鱼眼 FOV", &ctx.render_settings.fisheye_fov_deg, 60.0f, 300.0f, "%.0f°")) {
                                            ctx.nav.markDirty();
                                        }
                                    }
                                    if (ctx.viewport_bridge.usesStandaloneWorldUp(ctx.session)) {
                                        constexpr const char* kUpLabels[] = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};
                                        constexpr glm::vec3 kUpDirections[] = {
                                            {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
                                        const auto* current = std::find(std::begin(kUpDirections), std::end(kUpDirections),
                                                                        ctx.viewport_bridge.standaloneWorldUp());
                                        int axis = (current != std::end(kUpDirections))
                                                       ? static_cast<int>(current - std::begin(kUpDirections))
                                                       : 4;
                                        ImGui::SetNextItemWidth(ctrl_w);
                                        if (theme::combo("朝上方向", &axis, kUpLabels, IM_ARRAYSIZE(kUpLabels))) {
                                            ctx.viewport_bridge.setStandaloneWorldUp(kUpDirections[axis], ctx.nav);
                                        }
                                    }
                                    if (ctx.render_settings.display_mode == DisplayMode::Rings) {
                                        ImGui::SetNextItemWidth(ctrl_w);
                                        if (ImGui::SliderFloat("环宽度", &ctx.render_settings.ring_width, 0.01f, 0.30f, "%.2f"))
                                            ctx.nav.markDirty();
                                    } else if (ctx.render_settings.display_mode == DisplayMode::PointCloud) {
                                        if (ctx.session.hasSplats() && ctx.session.hasPointCloud()) {
                                            constexpr const char* kPcSources[] = {"高斯中心", "初始点云 (SfM/LAS)"};
                                            int pc_src = static_cast<int>(ctx.render_settings.point_cloud_source);
                                            ImGui::SetNextItemWidth(ctrl_w);
                                            if (theme::combo("点云来源", &pc_src, kPcSources, IM_ARRAYSIZE(kPcSources))) {
                                                ctx.render_settings.point_cloud_source = static_cast<PointCloudSource>(pc_src);
                                                ctx.nav.markDirty();
                                            }
                                        }
                                        ImGui::SetNextItemWidth(ctrl_w);
                                        if (ImGui::SliderInt("点云像素半径", &ctx.render_settings.point_radius, 0, 3))
                                            ctx.nav.markDirty();
                                    }
                                    ImGui::Spacing();
                                    if (ImGui::BeginTable("##QpToggles", 2, ImGuiTableFlags_SizingStretchProp)) {
                                        ImGui::TableSetupColumn("Label", ImGuiTableColumnFlags_WidthStretch, 0.72f);
                                        ImGui::TableSetupColumn("Ctrl", ImGuiTableColumnFlags_WidthFixed, 48.0f * dpi_scale);
                                        auto qp_toggle = [&](const char* lbl, const char* tid, bool* val, bool mark_nav) {
                                            ImGui::TableNextRow();
                                            ImGui::TableNextColumn();
                                            ImGui::AlignTextToFramePadding();
                                            ImGui::TextUnformatted(lbl);
                                            ImGui::TableNextColumn();
                                            if (theme::toggleSwitch(tid, val) && mark_nav) {
                                                ctx.nav.markDirty();
                                                ctx.compare_panel.markDirty();
                                            }
                                        };
                                        if (ctx.isDatasetScene())
                                            qp_toggle("训练暂停自动预览", "##QpPausePrev", &ctx.pause_viewport_during_training, false);
                                        if (st.has_skybox)
                                            qp_toggle("天空盒背景", "##QpSky", &ctx.render_settings.show_skybox, true);
                                        if (st.has_ppisp)
                                            qp_toggle("实时 PPISP", "##QpApp", &ctx.render_settings.apply_ppisp, true);
                                        qp_toggle("3D 坐标轴导航球", "##QpGizmo", &ctx.show_gizmo, false);
                                        qp_toggle("视口性能 HUD", "##QpHud", &ctx.show_hud, false);
                                        ImGui::EndTable();
                                    }
                                }
                            }

                            ImGui::SameLine();
                            if (theme::ghostIconButton("##VpZen", theme::IconType::Zen,
                                                       "纯净审片模式 (Z)", ctx.zen_mode, icon_btn_sz)) {
                                ctx.zen_mode = true;
                                ctx.main_tab = 0;
                            }
                        }
                        ImGui::EndChild();
                        ImGui::PopStyleVar(3);
                        ImGui::PopStyleColor();
                    }

                    if (show_zen_pill) {
                        ImGui::SetCursorScreenPos(zen_pos);
                        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.055f, 0.063f, 0.075f, 0.78f));
                        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(zen_pad_x, zen_pad_y));
                        ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, zen_h * 0.5f);
                        ImGui::BeginChild("##ZenExitPill", ImVec2(zen_w, zen_h),
                                          ImGuiChildFlags_AlwaysUseWindowPadding,
                                          ImGuiWindowFlags_NoScrollbar);
                        {
                            ImDrawList* zdl = ImGui::GetWindowDrawList();
                            zdl->AddRect(
                                zen_pos, ImVec2(zen_pos.x + zen_w, zen_pos.y + zen_h),
                                theme::colors::u32(theme::colors::kAccentBorder), zen_h * 0.5f, 0, 1.0f);
                            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                            ImGui::TextColored(theme::colors::kAccentHover, "%s", zen_label);
                            ImGui::PopFont();
                            if (ImGui::IsWindowHovered()) {
                                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                                if (ImGui::IsMouseClicked(ImGuiMouseButton_Left))
                                    ctx.zen_mode = false;
                            }
                        }
                        ImGui::EndChild();
                        ImGui::PopStyleVar(2);
                        ImGui::PopStyleColor();
                    }

                    ImGui::PopStyleVar(); // viewport_overlay_alpha

                    if (ctx.nav.showSpeedToast()) {
                        const float fade = std::clamp(ctx.nav.speedToastRemaining() / 0.4f, 0.0f, 1.0f);
                        const std::string spd_txt = std::format("漫游速度  {:.1f}", ctx.nav.speed());
                        const float sp_pad_x = 12.0f * dpi_scale;
                        const float sp_pad_y = 5.0f * dpi_scale;
                        const float sp_w = ImGui::CalcTextSize(spd_txt.c_str()).x + sp_pad_x * 2.0f;
                        const float sp_h = ImGui::GetTextLineHeight() + sp_pad_y * 2.0f;
                        const float round_r = sp_h * 0.5f;
                        const float cam_bar_reserve = show_cam_bar
                                                          ? (ImGui::GetFrameHeight() + 10.0f * dpi_scale + 24.0f * dpi_scale)
                                                          : (20.0f * dpi_scale);
                        const float sp_y = rect_max.y - cam_bar_reserve - sp_h;
                        const ImVec2 sp_pos(rect_min.x + std::max(12.0f * dpi_scale, (avail.x - sp_w) * 0.5f), sp_y);

                        ImGui::PushStyleVar(ImGuiStyleVar_Alpha, fade);
                        ImGui::SetCursorScreenPos(sp_pos);
                        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.075f, 0.086f, 0.098f, 0.92f));
                        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(sp_pad_x, sp_pad_y));
                        ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, round_r);
                        ImGui::BeginChild("##VpSpeedToast", ImVec2(sp_w, sp_h),
                                          ImGuiChildFlags_AlwaysUseWindowPadding,
                                          ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoInputs);
                        {
                            ImGui::GetWindowDrawList()->AddRect(
                                sp_pos, ImVec2(sp_pos.x + sp_w, sp_pos.y + sp_h),
                                theme::colors::u32(theme::colors::kAccentBorder), round_r, 0, 1.0f);
                            ImGui::TextColored(theme::colors::kAccentHover, "%s", spd_txt.c_str());
                        }
                        ImGui::EndChild();
                        ImGui::PopStyleVar(3);
                        ImGui::PopStyleColor();
                    }
                }

                if (show_cam_bar) {
                    const int active_idx = ctx.nav.lockedCameraIndex();
                    const float pad_x = bar_pad_x;
                    const float pad_y = bar_pad_y;
                    const float icon_w = ImGui::GetFrameHeight();
                    const float combo_w = std::max(
                        90.0f * dpi_scale,
                        bar_w - pad_x * 2.0f - icon_w * 3.0f - ui_style.ItemSpacing.x * 3.0f);

                    ImGui::PushStyleVar(ImGuiStyleVar_Alpha, ctx.viewport_overlay_alpha);
                    theme::drawFloatingShadow(
                        dl, bar_pos,
                        ImVec2(bar_pos.x + bar_w, bar_pos.y + bar_h),
                        9.0f * dpi_scale, dpi_scale);
                    ImGui::SetCursorScreenPos(bar_pos);
                    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.067f, 0.075f, 0.086f, 0.90f));
                    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 9.0f * dpi_scale);
                    ImGui::BeginChild("##CameraJumpBar", ImVec2(bar_w, bar_h),
                                      ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
                    {
                        ImDrawList* bdl = ImGui::GetWindowDrawList();
                        bdl->AddRect(
                            bar_pos, ImVec2(bar_pos.x + bar_w, bar_pos.y + bar_h),
                            ImGui::GetColorU32(theme::colors::kBorderStrong), 9.0f * dpi_scale, 0, 1.0f);

                        ImGui::SetCursorPos(ImVec2(pad_x, pad_y));
                        if (theme::iconButton("##PrevCam", theme::IconType::Prev, "上一张相机 ([)"))
                            ctx.nav.stepCamera(cams, -1, match_cam_fov);
                        ImGui::SameLine();

                        std::string preview;
                        if (active_idx >= 0 && active_idx < static_cast<int>(cams.size())) {
                            const auto fname = theme::cameraBasename(cams[active_idx].name);
                            const std::string full_preview = std::format(
                                "#{} {}{}", active_idx, cams[active_idx].is_val ? "[Val] " : "", fname);
                            const float preview_text_w = std::max(40.0f * dpi_scale, combo_w - ImGui::GetFrameHeight() - ui_style.FramePadding.x * 2.0f);
                            preview = theme::elideMiddleUtf8(full_preview, preview_text_w, 0.65f);
                        } else {
                            preview = std::format("自由视角 (共 {} 个相机)", cams.size());
                        }
                        ImGui::SetNextItemWidth(combo_w);
                        const bool vp_combo_open = theme::beginCombo("##CamSelect", preview.c_str(), ImGuiComboFlags_HeightLarge);
                        if (!vp_combo_open && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort) &&
                            active_idx >= 0 && active_idx < static_cast<int>(cams.size())) {
                            const auto& c = cams[active_idx];
                            ImGui::SetTooltip("#%d  %s%s", active_idx, c.is_val ? "[Val] " : "", c.name.c_str());
                        }
                        if (vp_combo_open) {
                            int picked = -1;
                            if (drawCameraPickerPopup(
                                    "##VpCamList", "##CamFilter", ctx.cam_filter, sizeof(ctx.cam_filter),
                                    cams, active_idx, false, combo_w, dpi_scale, picked) &&
                                picked >= 0 && picked < static_cast<int>(cams.size())) {
                                ctx.nav.jumpToCamera(cams[picked], picked, match_cam_fov);
                            }
                            ImGui::EndCombo();
                        }

                        ImGui::SameLine();
                        if (theme::iconButton("##NextCam", theme::IconType::Next, "下一张相机 (])"))
                            ctx.nav.stepCamera(cams, 1, match_cam_fov);
                        ImGui::SameLine();
                        if (theme::iconButton("##HomeCam", theme::IconType::Home, "回到全景视角 (H)"))
                            ctx.nav.resetHome(ctx.render_settings.vfov_deg);
                    }
                    ImGui::EndChild();
                    ImGui::PopStyleVar(2);
                    ImGui::PopStyleColor();
                }
            }

            if (load_st.active || mesh_loading) {
                ImDrawList* stage_dl = ImGui::GetWindowDrawList();
                stage_dl->AddRectFilled(rect_min, rect_max, IM_COL32(8, 10, 12, 178));
                const float lcard_w = std::min(400.0f * dpi_scale, avail.x - 32.0f * dpi_scale);
                const float lcard_h = std::max(156.0f * dpi_scale, ImGui::GetTextLineHeight() * 2.5f + 96.0f * dpi_scale);
                const ImVec2 lpos(
                    rect_min.x + (avail.x - lcard_w) * 0.5f,
                    rect_min.y + (avail.y - lcard_h) * 0.5f);
                theme::drawFloatingShadow(
                    stage_dl, lpos,
                    ImVec2(lpos.x + lcard_w, lpos.y + lcard_h),
                    10.0f * dpi_scale, dpi_scale);
                ImGui::SetCursorScreenPos(lpos);
                ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::colors::kBgSurface);
                ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(22.0f * dpi_scale, 20.0f * dpi_scale));
                ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 10.0f * dpi_scale);
                ImGui::BeginChild("##AsyncLoadingCard", ImVec2(lcard_w, lcard_h),
                                  ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_NoScrollbar);
                {
                    ImDrawList* ldl = ImGui::GetWindowDrawList();
                    ldl->AddRect(lpos, ImVec2(lpos.x + lcard_w, lpos.y + lcard_h),
                                 theme::colors::u32(theme::colors::kBorderStrong), 10.0f * dpi_scale, 0, 1.0f);
                    const float inner_w = ImGui::GetContentRegionAvail().x;
                    const float spin_r = 14.0f * dpi_scale;
                    const ImVec2 sp_pos = ImGui::GetCursorScreenPos();
                    ImGui::Dummy(ImVec2(inner_w, spin_r * 2.0f + 4.0f * dpi_scale));
                    theme::drawSpinner(
                        ldl,
                        ImVec2(sp_pos.x + inner_w * 0.5f, sp_pos.y + spin_r + 2.0f * dpi_scale),
                        spin_r, 2.6f * dpi_scale, ImGui::GetTime(),
                        theme::colors::u32(theme::colors::kAccent));

                    ImGui::Spacing();
                    std::string active_title = load_st.title;
                    std::string active_stage = load_st.stage;
#ifdef GSPLAT_ENABLE_MESH
                    if (!load_st.active && mesh_loading) {
                        const auto minfo = ctx.mesh_viewer.info();
                        active_title = minfo.display_name;
                        active_stage = "正在读取网格 / OSGB 索引…";
                    }
#endif
                    const std::string title_txt = std::format("正在加载 {}", active_title);
                    const std::string clipped_t = truncateUtf8ToWidth(title_txt, inner_w);
                    if (ctx.fonts.ui_semibold)
                        ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
                    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, (inner_w - ImGui::CalcTextSize(clipped_t.c_str()).x) * 0.5f));
                    ImGui::TextUnformatted(clipped_t.c_str());
                    if (ctx.fonts.ui_semibold)
                        ImGui::PopFont();

                    const std::string clipped_s = truncateUtf8ToWidth(active_stage, inner_w);
                    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, (inner_w - ImGui::CalcTextSize(clipped_s.c_str()).x) * 0.5f));
                    ImGui::TextColored(theme::colors::kTextSecondary, "%s", clipped_s.c_str());
                }
                ImGui::EndChild();
                ImGui::PopStyleVar(2);
                ImGui::PopStyleColor();
            }

            if (!active_err.empty()) {
                const float hdr_h = ImGui::GetFrameHeight() * 0.9f;
                const ImVec2 epos = err_pos;
                theme::drawFloatingShadow(
                    ImGui::GetWindowDrawList(), epos,
                    ImVec2(epos.x + err_w, epos.y + err_h),
                    8.0f * dpi_scale, dpi_scale);
                ImGui::SetCursorScreenPos(epos);
                ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.16f, 0.065f, 0.075f, 0.96f));
                ImGui::PushStyleColor(ImGuiCol_Border, theme::colors::kDanger);
                ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(err_pad_x, err_pad_y));
                ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 8.0f * dpi_scale);
                ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 1.0f);
                ImGui::BeginChild("##ErrToast", ImVec2(err_w, err_h), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);
                {
                    ImGui::GetWindowDrawList()->AddRect(
                        epos, ImVec2(epos.x + err_w, epos.y + err_h),
                        theme::colors::u32(ImVec4(theme::colors::kDanger.x, theme::colors::kDanger.y, theme::colors::kDanger.z, 0.55f)),
                        8.0f * dpi_scale, 0, 1.0f);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(theme::colors::kDangerHover, "错误");
                    const float right_btns_x = err_w - err_pad_x - hdr_h * 2.0f - ui_style.ItemSpacing.x * 0.5f;
                    ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 8.0f, right_btns_x));
                    if (theme::ghostIconButton("##ErrCopy", theme::IconType::Copy, "复制错误信息", false, hdr_h)) {
                        ImGui::SetClipboardText(active_err.c_str());
                        ctx.showToast("已复制错误信息到剪贴板", ImGui::GetTime(), ToastLevel::Info);
                    }
                    ImGui::SameLine(0.0f, ui_style.ItemSpacing.x * 0.5f);
                    if (theme::ghostIconButton("##ErrClose", theme::IconType::Close, "关闭错误提示", false, hdr_h)) {
                        ctx.banner_error.clear();
                        ctx.session.clearError();
                    }
                    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.0f, 0.0f, 0.0f, 0.0f));
                    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
                    ImGui::BeginChild("##ErrBody", ImVec2(-1.0f, -1.0f), ImGuiChildFlags_None);
                    ImGui::TextWrapped("%s", active_err.c_str());
                    ImGui::EndChild();
                    ImGui::PopStyleVar();
                    ImGui::PopStyleColor();
                }
                ImGui::EndChild();
                ImGui::PopStyleVar(3);
                ImGui::PopStyleColor(2);
            }
        }
        ImGui::End();
        ImGui::PopStyleVar(2);
        ImGui::PopStyleColor();
    }

} // namespace geosun::splat::gui
