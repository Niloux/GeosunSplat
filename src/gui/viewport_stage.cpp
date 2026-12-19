/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "viewport_stage.hpp"

#include "gui_helpers.hpp"
#include "theme.hpp"

#include "core/path_utils.hpp"

#include <imgui.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <iterator>
#include <string>
#include <vector>

namespace geosun::splat::gui {

    void draw_center_stage(
        GuiAppContext& ctx, const float body_y, const float body_h, const float cur_sidebar_w) {
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        const ImGuiStyle& ui_style = ImGui::GetStyle();
        const float dpi_scale = ctx.dpi_scale;
        const auto& st = ctx.stats;
        const auto& load_st = ctx.loading_status;
        const auto& cams = ctx.viewport_bridge.cameras();

        const float center_x = vp->Pos.x + cur_sidebar_w;
        const float center_w = std::max(100.0f, vp->Size.x - cur_sidebar_w);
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

            const float icon_btn_sz = ImGui::GetFrameHeight() * 0.9f;
            const float tb_pad_y = 5.0f * dpi_scale;
            const float tb_h = icon_btn_sz + tb_pad_y * 2.0f;
            bool show_toolbar = false;

            if (ctx.main_tab == 1) {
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
                    [&](const int idx) {
                        if (idx >= 0 && idx < static_cast<int>(cams.size())) {
                            ctx.main_tab = 0;
                            ctx.nav.jumpToCamera(cams[idx], idx, match_cam_fov);
                        }
                    });
            } else {
                // Invisible canvas receiver for mouse/keyboard navigation
                ImGui::InvisibleButton("##ViewportCanvas", avail,
                                       ImGuiButtonFlags_MouseButtonLeft |
                                           ImGuiButtonFlags_MouseButtonRight |
                                           ImGuiButtonFlags_MouseButtonMiddle);
                const bool vp_hovered = ImGui::IsItemHovered();
                const bool vp_active = ImGui::IsItemActive();
                const bool vp_focused = ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);

                const float gizmo_r = 38.0f * dpi_scale;
                const ImVec2 gizmo_center(
                    rect_max.x - gizmo_r - 18.0f * dpi_scale,
                    rect_max.y - gizmo_r - 18.0f * dpi_scale);
                const ImVec2 mouse_pos = ImGui::GetMousePos();
                const float gdx = mouse_pos.x - gizmo_center.x;
                const float gdy = mouse_pos.y - gizmo_center.y;
                const bool over_gizmo = ctx.session.hasRenderableContent() && ctx.show_gizmo &&
                                        (gdx * gdx + gdy * gdy) <= (gizmo_r * gizmo_r);

                if (vp_hovered && !over_gizmo &&
                    (ImGui::IsMouseClicked(ImGuiMouseButton_Left) ||
                     ImGui::IsMouseClicked(ImGuiMouseButton_Right) ||
                     ImGui::IsMouseClicked(ImGuiMouseButton_Middle))) {
                    ImGui::SetWindowFocus();
                }
                if (vp_hovered && over_gizmo && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                    ctx.gizmo_click_captured = true;
                }
                if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                    ctx.gizmo_click_captured = false;
                }

                ctx.nav.handleInput(vp_hovered && !over_gizmo, vp_active && !ctx.gizmo_click_captured, vp_focused, avail, ctx.frame_dt);

                if (vp_active && !ctx.gizmo_click_captured && ctx.nav.isMouseDragging()) {
                    const ImGuiIO& nav_io = ImGui::GetIO();
                    if (ImGui::IsMouseDown(ImGuiMouseButton_Middle) ||
                        (ImGui::IsMouseDown(ImGuiMouseButton_Left) && nav_io.KeyShift)) {
                        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
                    }
                }

                const bool match_cam_fov = (ctx.render_settings.lens_mode == ViewportLensMode::MatchCamera);

                // Keyboard shortcuts for camera stepping ([ / ]) and Home (H / F)
                if (!ImGui::GetIO().WantTextInput && !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId)) {
                    if (ImGui::IsKeyPressed(ImGuiKey_LeftBracket))
                        ctx.nav.stepCamera(cams, -1, match_cam_fov);
                    if (ImGui::IsKeyPressed(ImGuiKey_RightBracket))
                        ctx.nav.stepCamera(cams, 1, match_cam_fov);
                    if (ImGui::IsKeyPressed(ImGuiKey_H) || ImGui::IsKeyPressed(ImGuiKey_F))
                        ctx.nav.resetHome();
                }

                if (ctx.nav.lockedCameraIndex() < 0 && !ctx.nav.isGliding() &&
                    std::abs(ctx.nav.vfovDeg() - ctx.render_settings.vfov_deg) > 1e-3f) {
                    ctx.nav.setVfovDeg(ctx.render_settings.vfov_deg);
                }

                const float scale = ctx.nav.renderScale(ctx.frame_dt, ctx.last_full_render_ms);
                const int target_w = std::max(64, static_cast<int>(avail.x * scale));
                const int target_h = std::max(64, static_cast<int>(avail.y * scale));
                const bool size_changed = (target_w != ctx.last_render_w || target_h != ctx.last_render_h);
                const bool nav_dirty = ctx.nav.consumeDirty();
                if (ctx.session.consumeTrainingRenderDirty()) {
                    ctx.training_render_pending = true;
                }
                const double splat_interval =
                    (ctx.stats.splat_count >= 5000000) ? 1.5 :
                    (ctx.stats.splat_count >= 2000000) ? 0.75 : 0.35;
                const double cost_interval =
                    (ctx.last_render_ms > 0.0) ? std::clamp(ctx.last_render_ms * 0.04, 0.25, 3.0) : 0.25;
                const double train_viewport_interval_sec = std::max(splat_interval, cost_interval);
                const double now_sec = ImGui::GetTime();
                const bool training_active = (ctx.stats.state == geosun::splat::app::SessionState::Training);
                const bool train_render_due =
                    ctx.training_render_pending &&
                    (!training_active ||
                     (!ctx.pause_viewport_during_training &&
                      (now_sec - ctx.last_train_viewport_render_sec) >= train_viewport_interval_sec));
                const bool minimized = (IsIconic(ctx.host.hwnd()) != 0);

                if (!minimized && ctx.session.hasRenderableContent() &&
                    (size_changed || nav_dirty || train_render_due || !ctx.viewport_tex.valid())) {
                    const auto t0 = std::chrono::steady_clock::now();
                    std::string render_err;
                    if (ctx.viewport_bridge.renderViewport(
                            ctx.session, ctx.renderer, ctx.host.device(), ctx.viewport_tex,
                            ctx.nav, target_w, target_h, ctx.render_settings, render_err)) {
                        ctx.last_render_w = target_w;
                        ctx.last_render_h = target_h;
                        ctx.last_render_ms = std::chrono::duration<double, std::milli>(
                                                 std::chrono::steady_clock::now() - t0)
                                                 .count();
                        if (scale >= 0.99f)
                            ctx.last_full_render_ms = ctx.last_render_ms;
                        ctx.training_render_pending = false;
                        ctx.last_train_viewport_render_sec = now_sec;
                    } else if (!render_err.empty()) {
                        ctx.banner_error = render_err;
                    }
                }

                ImDrawList* dl = ImGui::GetWindowDrawList();
                if (ctx.viewport_tex.valid() && ctx.session.hasRenderableContent()) {
                    dl->AddImage(reinterpret_cast<ImTextureID>(ctx.viewport_tex.imguiTexId()), rect_min, rect_max);
                } else {
                    drawEmptyViewportBackdrop(dl, rect_min, rect_max, dpi_scale);
                }

                const int locked_idx = ctx.nav.lockedCameraIndex();
                const CameraEntry* locked_cam =
                    (locked_idx >= 0 && locked_idx < static_cast<int>(cams.size())) ? &cams[locked_idx] : nullptr;
                const bool active_non_pinhole =
                    (ctx.render_settings.lens_mode == ViewportLensMode::Fisheye ||
                     ctx.render_settings.lens_mode == ViewportLensMode::Equirectangular ||
                     (ctx.render_settings.lens_mode == ViewportLensMode::MatchCamera &&
                      locked_cam != nullptr && !ctx.nav.isGliding() &&
                      locked_cam->model_type != geosun::splat::core::CameraModelType::PINHOLE));

                int hovered_frustum = -1;
                if (!active_non_pinhole && ctx.session.hasRenderableContent() && ctx.render_settings.show_frustums &&
                    !cams.empty() && vp_hovered && !over_gizmo) {
                    hovered_frustum = ctx.nav.pickFrustum(mouse_pos, rect_min, rect_max, cams, dpi_scale);
                    if (hovered_frustum >= 0) {
                        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                        const auto& hc = cams[hovered_frustum];
                        ImGui::SetTooltip("#%d %s%s\n点击跳转到此相机",
                                          hovered_frustum,
                                          hc.is_val ? "[Val] " : "",
                                          hc.name.c_str());
                        if (ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
                            if (ImGui::GetIO().MouseDragMaxDistanceSqr[ImGuiMouseButton_Left] < 16.0f) {
                                ctx.nav.jumpToCamera(hc, hovered_frustum, match_cam_fov);
                            }
                        }
                    }
                }

                // Draw camera frustums + auto-CropBox overlay (pinhole projection only)
                if (!active_non_pinhole) {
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

                if (ctx.session.hasRenderableContent() && ctx.show_gizmo) {
                    ctx.nav.drawOrientationGizmo(dl, gizmo_center, gizmo_r, dpi_scale, vp_hovered && !ctx.nav.isMouseDragging());
                }

                constexpr const char* kVpModes[] = {"RGB", "深度", "法线", "Alpha", "环", "点云"};
                const float seg_w = theme::segmentedToggleWidth(kVpModes, 6, icon_btn_sz);
                const float tb_pad_x = 6.0f * dpi_scale;
                const bool has_cb = ctx.session.cropboxGeom().has_value();
                const int extra_btns = 2 + (has_cb ? 1 : 0);
                const float tb_w = tb_pad_x * 2.0f + seg_w +
                                   static_cast<float>(extra_btns) * (icon_btn_sz + ui_style.ItemSpacing.x * 0.6f);
                show_toolbar = ctx.session.hasRenderableContent() && (avail.x > tb_w + 24.0f * dpi_scale);

                if (!ctx.session.hasRenderableContent() && !load_st.active) {
                    static float onboard_card_h = 0.0f;
                    const float card_w = std::min(520.0f * dpi_scale, std::max(280.0f * dpi_scale, avail.x - 40.0f * dpi_scale));
                    const float est_h = onboard_card_h > 0.0f ? onboard_card_h : (260.0f * dpi_scale);
                    const ImVec2 card_pos(
                        rect_min.x + std::max(0.0f, (avail.x - card_w) * 0.5f),
                        rect_min.y + std::max(0.0f, (avail.y - est_h) * 0.48f));
                    ImDrawList* stage_dl = ImGui::GetWindowDrawList();
                    ImGui::SetCursorScreenPos(card_pos);
                    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.078f, 0.086f, 0.106f, 0.90f));
                    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(28.0f * dpi_scale, 24.0f * dpi_scale));
                    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 12.0f * dpi_scale);
                    ImGui::BeginChild("##EmptyOnboarding", ImVec2(card_w, 0.0f),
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

                        const float start_inner_x = ImGui::GetCursorPosX();
                        const float inner_w = ImGui::GetContentRegionAvail().x;
                        auto centeredOrWrapped = [&](const char* txt, const ImVec4& col) {
                            const float w = ImGui::CalcTextSize(txt).x;
                            ImGui::PushStyleColor(ImGuiCol_Text, col);
                            if (w <= inner_w) {
                                ImGui::SetCursorPosX(start_inner_x + (inner_w - w) * 0.5f);
                                ImGui::TextUnformatted(txt);
                            } else {
                                ImGui::TextWrapped("%s", txt);
                            }
                            ImGui::PopStyleColor();
                        };

                        const float logo_sz = 36.0f * dpi_scale;
                        const ImVec2 logo_pos = ImGui::GetCursorScreenPos();
                        ImGui::Dummy(ImVec2(inner_w, logo_sz + 4.0f * dpi_scale));
                        theme::drawBrandLogo(
                            card_dl,
                            ImVec2(logo_pos.x + inner_w * 0.5f, logo_pos.y + logo_sz * 0.5f),
                            logo_sz);

                        ImGui::Spacing();
                        const char* title = "Geosun Splat";
                        if (ctx.fonts.ui_semibold)
                            ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeTitle);
                        const ImVec2 title_sz = ImGui::CalcTextSize(title);
                        ImGui::SetCursorPosX(start_inner_x + std::max(0.0f, (inner_w - title_sz.x) * 0.5f));
                        ImGui::TextUnformatted(title);
                        if (ctx.fonts.ui_semibold)
                            ImGui::PopFont();

                        ImGui::Spacing();
                        centeredOrWrapped(
                            "拖放 COLMAP 数据集目录，或 .ply / .sog / .resume 文件到此窗口",
                            theme::colors::kTextSecondary);

                        ImGui::Spacing();
                        ImGui::Spacing();
                        const float ds_btn_w = theme::iconTextButtonWidth("打开数据集");
                        const float mdl_btn_w = theme::iconTextButtonWidth("打开模型");
                        const float btns_w = ds_btn_w + ui_style.ItemSpacing.x + mdl_btn_w;
                        ImGui::SetCursorPosX(start_inner_x + std::max(0.0f, (inner_w - btns_w) * 0.5f));

                        theme::pushPrimaryButtonColors();
                        if (theme::iconTextButton("打开数据集##OnboardDs", theme::IconType::Folder, ImVec2(ds_btn_w, 0.0f))) {
                            ctx.openDataset(D3D11Host::pickFolder(ctx.host.hwnd(), L"选择 COLMAP 数据集目录"));
                        }
                        theme::popButtonColors();
                        ImGui::SameLine();
                        if (theme::iconTextButton("打开模型##OnboardMdl", theme::IconType::Eye, ImVec2(mdl_btn_w, 0.0f))) {
                            ctx.openFile(D3D11Host::pickOpenFile(
                                ctx.host.hwnd(), L"打开 PLY / SOG / Checkpoint",
                                L"3DGS / PointCloud / Checkpoint", L"*.ply;*.sog;*.resume"));
                        }

                        if (!ctx.ui_state.recent.empty()) {
                            ImGui::Spacing();
                            ImGui::Spacing();
                            ImGui::Separator();
                            ImGui::Spacing();
                            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                            ImGui::TextColored(theme::colors::kTextMuted, "最近打开");
                            ImGui::PopFont();
                            ImGui::Spacing();

                            const size_t show_n = std::min<size_t>(4, ctx.ui_state.recent.size());
                            const float row_h = 30.0f * dpi_scale;
                            const float icon_sz = 14.0f * dpi_scale;
                            const float row_round = 6.0f * dpi_scale;
                            ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ui_style.ItemSpacing.x, 2.0f * dpi_scale));
                            for (size_t ri = 0; ri < show_n; ++ri) {
                                const auto& rec = ctx.ui_state.recent[ri];
                                const auto p = geosun::splat::core::utf8_to_path(rec.path);
                                const std::string name = geosun::splat::core::path_to_utf8(p.filename().empty() ? p : p.filename());
                                const char* tag = rec.is_dataset ? "数据集" : "模型";

                                ImGui::PushID(static_cast<int>(ri));
                                const ImVec2 rmin = ImGui::GetCursorScreenPos();
                                const ImVec2 rmax(rmin.x + inner_w, rmin.y + row_h);
                                const bool clicked = ImGui::InvisibleButton("##OnboardRec", ImVec2(inner_w, row_h));
                                const bool hovered = ImGui::IsItemHovered();
                                if (hovered) {
                                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                                    card_dl->AddRectFilled(rmin, rmax, IM_COL32(255, 255, 255, 14), row_round);
                                }

                                const float cy = (rmin.y + rmax.y) * 0.5f;
                                theme::drawIcon(
                                    card_dl,
                                    rec.is_dataset ? theme::IconType::Folder : theme::IconType::Box,
                                    ImVec2(rmin.x + 14.0f * dpi_scale, cy),
                                    icon_sz,
                                    theme::colors::u32(rec.is_dataset ? theme::colors::kAccent : theme::colors::kTextSecondary));

                                ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                                const ImVec2 tag_sz = ImGui::CalcTextSize(tag);
                                const float tag_x = rmax.x - 10.0f * dpi_scale - tag_sz.x;
                                card_dl->AddText(
                                    ImVec2(tag_x, std::floor(cy - tag_sz.y * 0.5f + 0.5f)),
                                    theme::colors::u32(theme::colors::kTextMuted), tag);
                                ImGui::PopFont();

                                const float name_x = rmin.x + 32.0f * dpi_scale;
                                const float max_name_w = std::max(40.0f * dpi_scale, tag_x - name_x - 12.0f * dpi_scale);
                                const std::string disp_name = theme::elideMiddleUtf8(name, max_name_w, 0.65f);
                                const ImVec2 name_sz = ImGui::CalcTextSize(disp_name.c_str());
                                card_dl->AddText(
                                    ImVec2(name_x, std::floor(cy - name_sz.y * 0.5f + 0.5f)),
                                    theme::colors::u32(hovered ? theme::colors::kTextPrimary : theme::colors::kTextSecondary),
                                    disp_name.c_str());

                                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
                                    ImGui::SetTooltip("%s", rec.path.c_str());
                                if (clicked) {
                                    if (rec.is_dataset)
                                        ctx.openDataset(p);
                                    else
                                        ctx.openFile(p);
                                }
                                ImGui::PopID();
                            }
                            ImGui::PopStyleVar();
                        }

                        ImGui::Spacing();
                        ImGui::Separator();
                        ImGui::Spacing();
                        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                        centeredOrWrapped(
                            "左键旋转 · 中键平移 · 右键环视 (+滚轮调速) · WASD/QE 漫游 · H 归位",
                            theme::colors::kTextMuted);
                        ImGui::PopFont();

                        onboard_card_h = ImGui::GetWindowHeight();
                    }
                    ImGui::EndChild();
                    ImGui::PopStyleVar(2);
                    ImGui::PopStyleColor();
                } else if (ctx.session.hasRenderableContent()) {
                    // Pre-compute HUD readout to prevent collision with top-right toolbar
                    if (ctx.show_hud) {
                        const char* mode_lbl = "RGB";
                        switch (ctx.render_settings.display_mode) {
                        case DisplayMode::RGB: mode_lbl = "RGB"; break;
                        case DisplayMode::Depth: mode_lbl = "深度"; break;
                        case DisplayMode::Normal: mode_lbl = "法线"; break;
                        case DisplayMode::Alpha: mode_lbl = "Alpha"; break;
                        case DisplayMode::Rings: mode_lbl = "环"; break;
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
                        std::string base_hud = (render_fps > 0.0)
                                                   ? std::format("{}x{} · {:.1f}ms ({:.0f} FPS) · {}",
                                                                 ctx.last_render_w, ctx.last_render_h, ctx.last_render_ms, render_fps, mode_lbl)
                                                   : std::format("{}x{} · {:.1f}ms · {}",
                                                                 ctx.last_render_w, ctx.last_render_h, ctx.last_render_ms, mode_lbl);
                        if (ctx.render_settings.lens_mode == ViewportLensMode::MatchCamera) {
                            base_hud += " · 匹配相机";
                        } else if (ctx.render_settings.lens_mode == ViewportLensMode::Fisheye) {
                            base_hud += std::format(" · 鱼眼 {:.0f}°", ctx.render_settings.fisheye_fov_deg);
                        } else if (ctx.render_settings.lens_mode == ViewportLensMode::Equirectangular) {
                            base_hud += " · 360° 全景";
                        }
                        if (scale < 0.99f)
                            base_hud += " · Preview";
                        std::string full_hud = base_hud;
                        if (ctx.vram_total_gb > 0.0)
                            full_hud += std::format(" · VRAM {:.1f}/{:.1f} GB", ctx.vram_used_gb, ctx.vram_total_gb);

                        if (ctx.fonts.mono)
                            ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeMono);
                        const float hud_pad_x = 10.0f * dpi_scale;
                        const float full_w = ImGui::CalcTextSize(full_hud.c_str()).x + hud_pad_x * 2.0f;
                        const float compact_w = ImGui::CalcTextSize(base_hud.c_str()).x + hud_pad_x * 2.0f;
                        const float max_top_hud_w = show_toolbar ? std::max(0.0f, avail.x - tb_w - 36.0f * dpi_scale) : (avail.x - 24.0f * dpi_scale);

                        std::string hud_text = full_hud;
                        float hud_y = rect_min.y + 10.0f * dpi_scale;
                        if (show_toolbar && full_w > max_top_hud_w) {
                            if (compact_w <= max_top_hud_w) {
                                hud_text = base_hud;
                            } else {
                                hud_y = rect_min.y + tb_h + 18.0f * dpi_scale;
                                const float max_below_w = std::max(80.0f * dpi_scale, avail.x - 24.0f * dpi_scale);
                                if (full_w > max_below_w)
                                    hud_text = truncateUtf8ToWidth(base_hud, max_below_w - hud_pad_x * 2.0f);
                            }
                        }

                        ImGui::SetCursorScreenPos(ImVec2(rect_min.x + 12.0f * dpi_scale, hud_y));
                        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.059f, 0.067f, 0.086f, 0.80f));
                        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(hud_pad_x, 5.0f * dpi_scale));
                        ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 7.0f * dpi_scale);
                        ImGui::BeginChild("##VpHud", ImVec2(0.0f, 0.0f),
                                          ImGuiChildFlags_AutoResizeX | ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding,
                                          ImGuiWindowFlags_NoScrollbar);
                        {
                            theme::drawFloatingShadow(
                                ImGui::GetWindowDrawList(),
                                ImGui::GetWindowPos(),
                                ImVec2(ImGui::GetWindowPos().x + ImGui::GetWindowWidth(),
                                       ImGui::GetWindowPos().y + ImGui::GetWindowHeight()),
                                7.0f * dpi_scale, dpi_scale);
                            ImGui::TextUnformatted(hud_text.c_str());
                        }
                        ImGui::EndChild();
                        ImGui::PopStyleVar(2);
                        ImGui::PopStyleColor();
                        if (ctx.fonts.mono)
                            ImGui::PopFont();
                    }

                    // Independent floating roam-speed toast (works even if HUD is hidden, anchored bottom-center above camera bar)
                    if (ctx.nav.showSpeedToast()) {
                        const float fade = std::clamp(ctx.nav.speedToastRemaining() / 0.4f, 0.0f, 1.0f);
                        const std::string spd_txt = std::format("漫游速度  {:.1f}", ctx.nav.speed());
                        const float sp_pad_x = 12.0f * dpi_scale;
                        const float sp_pad_y = 5.0f * dpi_scale;
                        const float sp_w = ImGui::CalcTextSize(spd_txt.c_str()).x + sp_pad_x * 2.0f;
                        const float sp_h = ImGui::GetTextLineHeight() + sp_pad_y * 2.0f;
                        const float round_r = sp_h * 0.5f;
                        const float cam_bar_reserve = (!cams.empty() && !load_st.active)
                                                          ? (ImGui::GetFrameHeight() + 10.0f * dpi_scale + 24.0f * dpi_scale)
                                                          : (20.0f * dpi_scale);
                        const float sp_y = rect_max.y - cam_bar_reserve - sp_h;
                        const ImVec2 sp_pos(rect_min.x + std::max(12.0f * dpi_scale, (avail.x - sp_w) * 0.5f), sp_y);

                        ImGui::PushStyleVar(ImGuiStyleVar_Alpha, fade);
                        ImGui::SetCursorScreenPos(sp_pos);
                        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.078f, 0.086f, 0.106f, 0.90f));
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

                    // Top-right floating Viewport Toolbar
                    if (show_toolbar) {
                        const ImVec2 tb_pos(rect_max.x - tb_w - 12.0f * dpi_scale, rect_min.y + 10.0f * dpi_scale);
                        ImGui::SetCursorScreenPos(tb_pos);
                        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.059f, 0.067f, 0.086f, 0.84f));
                        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(tb_pad_x, tb_pad_y));
                        ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 8.0f * dpi_scale);
                        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ui_style.ItemSpacing.x * 0.6f, 0.0f));
                        ImGui::BeginChild("##VpToolbar", ImVec2(tb_w, tb_h), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
                        {
                            theme::drawFloatingShadow(
                                ImGui::GetWindowDrawList(), tb_pos,
                                ImVec2(tb_pos.x + tb_w, tb_pos.y + tb_h),
                                8.0f * dpi_scale, dpi_scale);

                            ImGui::SetCursorPos(ImVec2(tb_pad_x, tb_pad_y));
                            int dm = static_cast<int>(ctx.render_settings.display_mode);
                            if (theme::segmentedToggle("##VpDispSeg", kVpModes, 6, &dm, icon_btn_sz)) {
                                ctx.render_settings.display_mode = static_cast<DisplayMode>(dm);
                                ctx.nav.markDirty();
                            }
                            ImGui::SameLine();
                            if (theme::ghostIconButton("##VpFrustums", theme::IconType::Camera,
                                                       "显示/隐藏相机视锥", ctx.render_settings.show_frustums, icon_btn_sz)) {
                                ctx.render_settings.show_frustums = !ctx.render_settings.show_frustums;
                                ctx.nav.markDirty();
                            }
                            if (has_cb) {
                                ImGui::SameLine();
                                if (theme::ghostIconButton("##VpCropBox", theme::IconType::Box,
                                                           "显示/隐藏 CropBox 线框", ctx.render_settings.show_cropbox, icon_btn_sz)) {
                                    ctx.render_settings.show_cropbox = !ctx.render_settings.show_cropbox;
                                    ctx.nav.markDirty();
                                }
                            }
                            ImGui::SameLine();
                            const bool qp_open = ImGui::IsPopupOpen("##VpQuickPop");
                            if (theme::ghostIconButton("##VpQuickPopBtn", theme::IconType::Sliders,
                                                       "快捷渲染参数", qp_open, icon_btn_sz)) {
                                ImGui::OpenPopup("##VpQuickPop");
                            }
                            const ImVec2 qp_min = ImGui::GetItemRectMin();
                            const ImVec2 qp_max = ImGui::GetItemRectMax();
                            ImGui::SetNextWindowPos(ImVec2(qp_max.x, qp_max.y + 6.0f * dpi_scale),
                                                    ImGuiCond_Appearing, ImVec2(1.0f, 0.0f));
                            if (ImGui::BeginPopup("##VpQuickPop")) {
                                {
                                    constexpr const char* kLensModes[] = {
                                        "透视 (Pinhole)", "匹配原相机", "鱼眼 (Fisheye)", "360° 全景 (Equirect)"};
                                    int lm = static_cast<int>(ctx.render_settings.lens_mode);
                                    ImGui::SetNextItemWidth(160.0f * dpi_scale);
                                    if (theme::combo("镜头模型", &lm, kLensModes, IM_ARRAYSIZE(kLensModes))) {
                                        ctx.render_settings.lens_mode = static_cast<ViewportLensMode>(lm);
                                        if (ctx.render_settings.lens_mode == ViewportLensMode::Pinhole) {
                                            ctx.nav.setVfovDeg(ctx.render_settings.vfov_deg);
                                        }
                                        ctx.nav.markDirty();
                                    }
                                    if (ctx.render_settings.lens_mode == ViewportLensMode::Pinhole ||
                                        ctx.render_settings.lens_mode == ViewportLensMode::MatchCamera) {
                                        ImGui::SetNextItemWidth(160.0f * dpi_scale);
                                        if (ImGui::SliderFloat("视口 FOV", &ctx.render_settings.vfov_deg, 20.0f, 120.0f, "%.0f°")) {
                                            ctx.nav.setVfovDeg(ctx.render_settings.vfov_deg);
                                        }
                                    } else if (ctx.render_settings.lens_mode == ViewportLensMode::Fisheye) {
                                        ImGui::SetNextItemWidth(160.0f * dpi_scale);
                                        if (ImGui::SliderFloat("鱼眼 FOV", &ctx.render_settings.fisheye_fov_deg, 60.0f, 300.0f, "%.0f°")) {
                                            ctx.nav.markDirty();
                                        }
                                    }
                                }
                                 if (ctx.viewport_bridge.usesStandaloneWorldUp(ctx.session)) {
                                     constexpr const char* kUpLabels[] = {"+X", "-X", "+Y", "-Y", "+Z", "-Z"};
                                     constexpr glm::vec3 kUpDirections[] = {
                                         {1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
                                     const auto* current = std::find(std::begin(kUpDirections), std::end(kUpDirections),
                                                                     ctx.viewport_bridge.standaloneWorldUp());
                                     int axis = static_cast<int>(current - std::begin(kUpDirections));
                                     ImGui::SetNextItemWidth(160.0f * dpi_scale);
                                     if (theme::combo("朝上方向", &axis, kUpLabels, IM_ARRAYSIZE(kUpLabels))) {
                                         ctx.viewport_bridge.setStandaloneWorldUp(kUpDirections[axis], ctx.nav);
                                     }
                                 }
                                if (ctx.render_settings.display_mode == DisplayMode::Rings) {
                                    ImGui::SetNextItemWidth(160.0f * dpi_scale);
                                    if (ImGui::SliderFloat("环宽度", &ctx.render_settings.ring_width, 0.01f, 0.30f, "%.2f"))
                                        ctx.nav.markDirty();
                                } else if (ctx.render_settings.display_mode == DisplayMode::PointCloud) {
                                    if (ctx.session.hasSplats() && ctx.session.hasPointCloud()) {
                                        constexpr const char* kPcSources[] = {"高斯中心", "初始点云 (SfM/LAS)"};
                                        int pc_src = static_cast<int>(ctx.render_settings.point_cloud_source);
                                        ImGui::SetNextItemWidth(160.0f * dpi_scale);
                                        if (theme::combo("点云来源", &pc_src, kPcSources, IM_ARRAYSIZE(kPcSources))) {
                                            ctx.render_settings.point_cloud_source = static_cast<PointCloudSource>(pc_src);
                                            ctx.nav.markDirty();
                                        }
                                    }
                                    ImGui::SetNextItemWidth(160.0f * dpi_scale);
                                    if (ImGui::SliderInt("点云像素半径", &ctx.render_settings.point_radius, 0, 3))
                                        ctx.nav.markDirty();
                                }
                                ImGui::SetNextItemWidth(160.0f * dpi_scale);
                                if (ImGui::SliderFloat("高斯缩放", &ctx.render_settings.scaling_modifier, 0.1f, 1.5f, "%.2f"))
                                    ctx.nav.markDirty();
                                if (st.has_skybox && ImGui::Checkbox("显示 Skybox", &ctx.render_settings.show_skybox))
                                    ctx.nav.markDirty();
                                if (st.has_ppisp && ImGui::Checkbox("实时 PPISP", &ctx.render_settings.apply_ppisp))
                                    ctx.nav.markDirty();
                                if (ImGui::Checkbox("视口 MIP 滤波", &ctx.render_settings.mip_filter))
                                    ctx.nav.markDirty();
                                ImGui::Checkbox("3D 坐标轴 Gizmo", &ctx.show_gizmo);
                                ImGui::Checkbox("视口性能 HUD", &ctx.show_hud);
                                ImGui::EndPopup();
                            }
                            (void)qp_min;
                        }
                        ImGui::EndChild();
                        ImGui::PopStyleVar(3);
                        ImGui::PopStyleColor();
                    }
                }

                // Bottom floating Spirula-style Camera Jump Bar (gizmo-safe horizontal placement)
                if (!cams.empty() && !load_st.active) {
                    const int active_idx = ctx.nav.lockedCameraIndex();
                    const float gizmo_left = (ctx.session.hasRenderableContent() && ctx.show_gizmo)
                                                 ? (rect_max.x - gizmo_r * 2.0f - 18.0f * dpi_scale)
                                                 : rect_max.x;
                    const float max_bar_w = std::max(180.0f * dpi_scale, gizmo_left - rect_min.x - 24.0f * dpi_scale);
                    const float bar_w = std::min(500.0f * dpi_scale, max_bar_w);
                    const float pad_x = 6.0f * dpi_scale;
                    const float pad_y = 5.0f * dpi_scale;
                    const float bar_h = ImGui::GetFrameHeight() + pad_y * 2.0f;
                    const float icon_w = ImGui::GetFrameHeight();
                    const float combo_w = std::max(
                        90.0f * dpi_scale,
                        bar_w - pad_x * 2.0f - icon_w * 3.0f - ui_style.ItemSpacing.x * 3.0f);
                    const float ideal_bar_x = rect_min.x + (avail.x - bar_w) * 0.5f;
                    const float max_bar_x = std::max(rect_min.x + 12.0f * dpi_scale, gizmo_left - 12.0f * dpi_scale - bar_w);
                    const ImVec2 bar_pos(
                        std::clamp(ideal_bar_x, rect_min.x + 12.0f * dpi_scale, max_bar_x),
                        rect_max.y - bar_h - 14.0f * dpi_scale);

                    ImGui::SetCursorScreenPos(bar_pos);
                    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.078f, 0.086f, 0.106f, 0.90f));
                    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 9.0f * dpi_scale);
                    ImGui::BeginChild("##CameraJumpBar", ImVec2(bar_w, bar_h),
                                      ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
                    {
                        theme::drawFloatingShadow(
                            ImGui::GetWindowDrawList(), bar_pos,
                            ImVec2(bar_pos.x + bar_w, bar_pos.y + bar_h),
                            9.0f * dpi_scale, dpi_scale);

                        ImGui::SetCursorPos(ImVec2(pad_x, pad_y));
                        if (theme::iconButton("##PrevCam", theme::IconType::Prev, "上一张相机 ([)")) {
                            ctx.nav.stepCamera(cams, -1, match_cam_fov);
                        }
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
                        if (theme::iconButton("##NextCam", theme::IconType::Next, "下一张相机 (])")) {
                            ctx.nav.stepCamera(cams, 1, match_cam_fov);
                        }
                        ImGui::SameLine();
                        if (theme::iconButton("##HomeCam", theme::IconType::Home, "回到全景视角 (H)")) {
                            ctx.nav.resetHome();
                        }
                    }
                    ImGui::EndChild();
                    ImGui::PopStyleVar();
                    ImGui::PopStyleColor();
                }
            }

            // Async Loading Overlay (centered over stage)
            if (load_st.active) {
                ImGui::GetWindowDrawList()->AddRectFilled(rect_min, rect_max, IM_COL32(6, 7, 10, 170));
                const float lcard_w = std::min(360.0f * dpi_scale, avail.x - 32.0f * dpi_scale);
                const float lcard_h = 136.0f * dpi_scale;
                const ImVec2 lpos(
                    rect_min.x + (avail.x - lcard_w) * 0.5f,
                    rect_min.y + (avail.y - lcard_h) * 0.5f);
                ImGui::SetCursorScreenPos(lpos);
                ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::colors::kBgSurface);
                ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(22.0f * dpi_scale, 20.0f * dpi_scale));
                ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 10.0f * dpi_scale);
                ImGui::BeginChild("##AsyncLoadingCard", ImVec2(lcard_w, lcard_h),
                                  ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_NoScrollbar);
                {
                    theme::drawFloatingShadow(
                        ImGui::GetWindowDrawList(), lpos,
                        ImVec2(lpos.x + lcard_w, lpos.y + lcard_h),
                        10.0f * dpi_scale, dpi_scale);
                    const float inner_w = ImGui::GetContentRegionAvail().x;
                    const float spin_r = 14.0f * dpi_scale;
                    const ImVec2 sp_pos = ImGui::GetCursorScreenPos();
                    ImGui::Dummy(ImVec2(inner_w, spin_r * 2.0f + 4.0f * dpi_scale));
                    theme::drawSpinner(
                        ImGui::GetWindowDrawList(),
                        ImVec2(sp_pos.x + inner_w * 0.5f, sp_pos.y + spin_r + 2.0f * dpi_scale),
                        spin_r, 2.6f * dpi_scale, ImGui::GetTime(),
                        theme::colors::u32(theme::colors::kAccent));

                    ImGui::Spacing();
                    const std::string title_txt = std::format("正在加载 {}", load_st.title);
                    const std::string clipped_t = truncateUtf8ToWidth(title_txt, inner_w);
                    if (ctx.fonts.ui_semibold)
                        ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
                    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, (inner_w - ImGui::CalcTextSize(clipped_t.c_str()).x) * 0.5f));
                    ImGui::TextUnformatted(clipped_t.c_str());
                    if (ctx.fonts.ui_semibold)
                        ImGui::PopFont();

                    const std::string clipped_s = truncateUtf8ToWidth(load_st.stage, inner_w);
                    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, (inner_w - ImGui::CalcTextSize(clipped_s.c_str()).x) * 0.5f));
                    ImGui::TextColored(theme::colors::kTextSecondary, "%s", clipped_s.c_str());
                }
                ImGui::EndChild();
                ImGui::PopStyleVar(2);
                ImGui::PopStyleColor();
            }

            // Dismissible global error toast banner (positioned cleanly below top-right toolbar)
            const std::string active_err = !st.last_error.empty() ? st.last_error : ctx.banner_error;
            if (!active_err.empty()) {
                const float err_pad_x = 12.0f * dpi_scale;
                const float err_pad_y = 10.0f * dpi_scale;
                const float err_w = std::min(440.0f * dpi_scale, avail.x - 24.0f * dpi_scale);
                const float text_wrap_w = std::max(80.0f * dpi_scale, err_w - err_pad_x * 2.0f);
                const float text_h = ImGui::CalcTextSize(active_err.c_str(), nullptr, false, text_wrap_w).y;
                const float hdr_h = ImGui::GetFrameHeight() * 0.9f;
                const float err_h = std::clamp(
                    text_h + hdr_h + err_pad_y * 2.0f + ui_style.ItemSpacing.y + 6.0f * dpi_scale,
                    72.0f * dpi_scale,
                    220.0f * dpi_scale);
                const float top_offset = (ctx.main_tab == 0 && show_toolbar) ? (tb_h + 18.0f * dpi_scale) : (12.0f * dpi_scale);
                const ImVec2 epos(rect_max.x - err_w - 12.0f * dpi_scale, rect_min.y + top_offset);
                ImGui::SetCursorScreenPos(epos);
                ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.18f, 0.07f, 0.08f, 0.95f));
                ImGui::PushStyleColor(ImGuiCol_Border, theme::colors::kDanger);
                ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(err_pad_x, err_pad_y));
                ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 8.0f * dpi_scale);
                ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 1.0f);
                ImGui::BeginChild("##ErrToast", ImVec2(err_w, err_h), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);
                {
                    theme::drawFloatingShadow(
                        ImGui::GetWindowDrawList(), epos,
                        ImVec2(epos.x + err_w, epos.y + err_h),
                        8.0f * dpi_scale, dpi_scale);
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
