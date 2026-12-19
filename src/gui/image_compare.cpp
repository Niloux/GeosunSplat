/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "image_compare.hpp"

#include "gui_helpers.hpp"
#include "theme.hpp"

#include <imgui_impl_dx11.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <format>
#include <string_view>

namespace geosun::splat::gui {

    namespace {
        constexpr float kBlendSweepHz = 2.5f;

        void setPointSamplerCallback(const ImDrawList*, const ImDrawCmd* cmd) {
            auto* rs = static_cast<ImGui_ImplDX11_RenderState*>(ImGui::GetPlatformIO().Renderer_RenderState);
            auto* sampler = static_cast<ID3D11SamplerState*>(cmd->UserCallbackData);
            if (rs && rs->DeviceContext && sampler) {
                rs->DeviceContext->PSSetSamplers(0, 1, &sampler);
            }
        }

        const char* kBlendPairs[][2] = {
            {"GT 原图", "Render 渲染"},
            {"GT 原图", "误差热图"},
            {"Render 渲染", "误差热图"},
            {"Render 渲染", "深度图"},
            {"Render 渲染", "法线图"},
            {"GT 深度", "Render 深度"},
            {"GT 法线", "Render 法线"},
        };

        bool isBlendPairAvailable(const int pair, const CompareCapture& cap) {
            switch (pair) {
            case 0: return true;
            case 1:
            case 2:
            case 3:
            case 4: return cap.has_render;
            case 5: return cap.has_gt_depth && cap.has_render;
            case 6: return cap.has_gt_normal && cap.has_render;
            default: return false;
            }
        }

        std::string blendPairLabel(const int pair) {
            return std::format("{} <-> {}", kBlendPairs[pair][0], kBlendPairs[pair][1]);
        }

        void drawCornerBadge(
            ImDrawList* dl, const ImVec2 pos, const char* text, const float dpi_scale, const bool align_right = false) {
            if (!dl || !text || text[0] == '\0')
                return;
            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
            const ImVec2 tsz = ImGui::CalcTextSize(text);
            const float pad_x = 8.0f * dpi_scale;
            const float pad_y = 3.5f * dpi_scale;
            const float bw = tsz.x + pad_x * 2.0f;
            const float bh = tsz.y + pad_y * 2.0f;
            const ImVec2 rmin(align_right ? (pos.x - bw) : pos.x, pos.y);
            const ImVec2 rmax(rmin.x + bw, rmin.y + bh);
            dl->AddRectFilled(rmin, rmax, IM_COL32(11, 12, 15, 200), 5.0f * dpi_scale);
            dl->AddRect(rmin, rmax, theme::colors::u32(theme::colors::kBorderStrong), 5.0f * dpi_scale, 0, 1.0f);
            dl->AddText(ImVec2(rmin.x + pad_x, rmin.y + pad_y),
                        theme::colors::u32(theme::colors::kTextPrimary), text);
            ImGui::PopFont();
        }

        // Spirula-style smooth track slider with midpoint notch and circular knob.
        void drawBlendSlider(float* amount, const float width, const float dpi_scale) {
            const ImVec2 p = ImGui::GetCursorScreenPos();
            const float h = ImGui::GetFrameHeight();
            const float cy = p.y + h * 0.5f;
            const float cx = p.x + width * 0.5f;
            ImDrawList* dl = ImGui::GetWindowDrawList();
            const ImU32 track = ImGui::GetColorU32(ImGuiCol_TextDisabled);
            dl->AddLine(ImVec2(p.x + h * 0.5f, cy), ImVec2(p.x + width - h * 0.5f, cy),
                        track, 2.0f * dpi_scale);
            dl->AddLine(ImVec2(cx, cy - 4.0f * dpi_scale), ImVec2(cx, cy + 4.0f * dpi_scale), track);

            for (const ImGuiCol col : {ImGuiCol_FrameBg, ImGuiCol_FrameBgHovered, ImGuiCol_FrameBgActive})
                ImGui::PushStyleColor(col, ImVec4(0, 0, 0, 0));
            ImGui::PushStyleVar(ImGuiStyleVar_GrabMinSize, h - 5.0f);
            ImGui::PushStyleVar(ImGuiStyleVar_GrabRounding, h * 0.5f);
            ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 0.0f);
            ImGui::SetNextItemWidth(width);
            ImGui::SliderFloat("##blendamount", amount, 0.0f, 100.0f, "",
                               ImGuiSliderFlags_NoInput | ImGuiSliderFlags_NoRoundToFormat);
            ImGui::PopStyleVar(3);
            ImGui::PopStyleColor(3);
            if (ImGui::IsItemHovered() || ImGui::IsItemActive())
                ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
        }

        bool pillToggle(const char* label, bool* v) {
            const bool active = *v;
            if (active) {
                ImGui::PushStyleColor(ImGuiCol_Button, theme::colors::kAccentMuted);
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, theme::colors::kAccentMuted);
                ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kAccentHover);
                ImGui::PushStyleColor(ImGuiCol_Border, theme::colors::kAccentBorder);
                ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
            }
            const bool clicked = ImGui::Button(label);
            if (ImGui::IsItemHovered())
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            if (clicked)
                *v = !*v;
            if (active) {
                ImGui::PopStyleVar();
                ImGui::PopStyleColor(4);
            }
            return clicked;
        }

        float pillToggleWidth(const char* label) {
            const ImGuiStyle& style = ImGui::GetStyle();
            const char* text_end = std::strstr(label, "##");
            return ImGui::CalcTextSize(label, text_end).x + style.FramePadding.x * 2.0f;
        }

        // Optimal grid packing (adapted from Spirula Studio's ImageCompare::plan_grid).
        struct GridPlan {
            int cols = 1;
            int rows = 1;
            float cell_w = 100.0f;
            float cell_h = 100.0f;
        };

        GridPlan planGrid(const int count, const ImVec2& avail, const float aspect,
                          const ImVec2& spacing, const ImVec2& chrome) {
            GridPlan best{};
            float best_score = -1e30f;
            for (int cols = 1; cols <= count; ++cols) {
                const int rows = (count + cols - 1) / cols;
                const float cw = (avail.x - spacing.x * (cols - 1)) / cols;
                const float ch = (avail.y - spacing.y * (rows - 1)) / rows;
                const float pic_h = std::min((cw - chrome.x) / std::max(aspect, 0.1f), ch - chrome.y);
                if (pic_h > best_score) {
                    best_score = pic_h;
                    best = GridPlan{cols, rows, cw, ch};
                }
            }
            return best;
        }
    } // namespace

    void ImageComparePanel::syncCameraIndex(const int index) noexcept {
        if (index >= 0 && index != selected_cam_idx_) {
            selected_cam_idx_ = index;
            need_gt_reload_ = true;
            needs_refresh_ = true;
        }
    }

    void ImageComparePanel::selectCamera(const int new_idx) {
        if (new_idx != selected_cam_idx_) {
            selected_cam_idx_ = new_idx;
            need_gt_reload_ = true;
            needs_refresh_ = true;
        }
    }

    void ImageComparePanel::resetResources() {
        capture_.reset();
        needs_refresh_ = true;
        need_gt_reload_ = true;
    }

    void ImageComparePanel::resetZoom() noexcept {
        zoom_ = 1.0f;
        cx_ = 0.5f;
        cy_ = 0.5f;
    }

    const CudaD3D11Texture* ImageComparePanel::primaryExportTexture() const {
        if (capture_.tex_render.valid())
            return &capture_.tex_render;
        if (capture_.tex_gt.valid())
            return &capture_.tex_gt;
        return nullptr;
    }

    void ImageComparePanel::stepCamera(const std::vector<CameraEntry>& cams, const int delta) {
        if (cams.empty())
            return;
        const int n = static_cast<int>(cams.size());
        int cur = std::clamp(selected_cam_idx_, 0, n - 1);
        for (int tries = 0; tries < n; ++tries) {
            cur = (cur + delta % n + n) % n;
            if (!only_val_ || cams[cur].is_val) {
                selectCamera(cur);
                return;
            }
        }
    }

    void ImageComparePanel::selectBoundaryCamera(const std::vector<CameraEntry>& cams, const bool from_end) {
        if (cams.empty())
            return;
        const int n = static_cast<int>(cams.size());
        if (!from_end) {
            for (int i = 0; i < n; ++i) {
                if (!only_val_ || cams[i].is_val) {
                    selectCamera(i);
                    return;
                }
            }
        } else {
            for (int i = n - 1; i >= 0; --i) {
                if (!only_val_ || cams[i].is_val) {
                    selectCamera(i);
                    return;
                }
            }
        }
    }

    void ImageComparePanel::drawToolbar(
        geosun::splat::app::TrainingSession& session,
        const std::vector<CameraEntry>& cams,
        const RenderSettings& /*render_settings*/,
        const float dpi_scale,
        ImFont* mono_font,
        const std::function<void(int)>& on_jump_to_3d) {
        const int n = static_cast<int>(cams.size());
        const ImGuiStyle& st = ImGui::GetStyle();
        const float pad_x = 12.0f * dpi_scale;
        const float pad_y = 8.0f * dpi_scale;

        ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::colors::kBgSurface);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(pad_x, pad_y));
        ImGui::BeginChild("##CompareToolbar", ImVec2(-1.0f, 0.0f),
                          ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding,
                          ImGuiWindowFlags_NoScrollbar);
        {
            const float row_w = ImGui::GetContentRegionAvail().x;
            const float start_x = ImGui::GetCursorPosX();

            // --- Row 1: Camera Picker (left) | Mode Toggle (center) | Metrics & Actions (right) ---
            ImGui::BeginDisabled(n <= 1);
            if (theme::iconButton("##CmpPrev", theme::IconType::Prev, "上一张相机 (← / [)"))
                stepCamera(cams, -1);
            ImGui::SameLine();
            if (theme::iconButton("##CmpNext", theme::IconType::Next, "下一张相机 (→ / ])"))
                stepCamera(cams, 1);
            ImGui::EndDisabled();

            ImGui::SameLine();
            char fmt[32];
            std::snprintf(fmt, sizeof(fmt), "%%d / %d", std::max(n, 1));
            int one_based = selected_cam_idx_ + 1;
            const float slider_w = 105.0f * dpi_scale;
            ImGui::SetNextItemWidth(slider_w);
            if (ImGui::SliderInt("##CamIdxSlider", &one_based, 1, std::max(n, 1), fmt)) {
                selectCamera(std::clamp(one_based - 1, 0, std::max(0, n - 1)));
            }

            constexpr const char* kModes[] = {"并排", "卷帘", "融合"};
            const float mode_w = theme::segmentedToggleWidth(kModes, 3);
            const float ideal_mode_x = start_x + (row_w - mode_w) * 0.5f;
            const float only_val_w = (session.valCameraCount() > 0)
                                         ? (pillToggleWidth("仅 Val") + st.ItemSpacing.x)
                                         : 0.0f;

            const std::string stats_s = capture_.has_render
                                            ? std::format("PSNR {:.2f} dB  ·  L1 {:.4f}", capture_.psnr, capture_.mae_l1)
                                            : std::string();
            float stats_w = 0.0f;
            if (!stats_s.empty()) {
                if (mono_font)
                    ImGui::PushFont(mono_font, theme::kFontSizeMono);
                stats_w = ImGui::CalcTextSize(stats_s.c_str()).x + st.ItemSpacing.x;
                if (mono_font)
                    ImGui::PopFont();
            }
            const float jump_btn_w = on_jump_to_3d ? (ImGui::GetFrameHeight() + st.ItemSpacing.x) : 0.0f;
            const float switch_w = std::max(16.0f, ImGui::GetFrameHeight() * 0.68f) * 1.85f;
            const float auto_lbl_w = ImGui::CalcTextSize("自动").x + switch_w + 4.0f * dpi_scale + st.ItemSpacing.x;
            const float right_w = stats_w + jump_btn_w + ImGui::GetFrameHeight() + st.ItemSpacing.x + auto_lbl_w;

            ImGui::SameLine();
            const float cur_x_before_combo = ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x;
            const float avail_combo_w = ideal_mode_x - cur_x_before_combo - st.ItemSpacing.x * 2.0f - only_val_w;
            const float combo_w = std::clamp(avail_combo_w, 130.0f * dpi_scale, 340.0f * dpi_scale);
            ImGui::SetNextItemWidth(combo_w);
            std::string cur_full;
            if (selected_cam_idx_ >= 0 && selected_cam_idx_ < n) {
                const auto cur_fname = theme::cameraBasename(cams[selected_cam_idx_].name);
                cur_full = cams[selected_cam_idx_].is_val
                               ? std::format("[Val] {}", cur_fname)
                               : std::string(cur_fname);
            }
            const float preview_text_w = std::max(40.0f * dpi_scale, combo_w - ImGui::GetFrameHeight() - st.FramePadding.x * 2.0f);
            const std::string cur_preview = theme::elideMiddleUtf8(cur_full, preview_text_w, 0.65f);
            const bool combo_open = theme::beginCombo("##CmpCamName", cur_preview.c_str(), ImGuiComboFlags_HeightLarge);
            if (!combo_open && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort) &&
                selected_cam_idx_ >= 0 && selected_cam_idx_ < n) {
                const auto& c = cams[selected_cam_idx_];
                ImGui::SetTooltip("#%d  %s%s", selected_cam_idx_, c.is_val ? "[Val] " : "", c.name.c_str());
            }
            if (combo_open) {
                int picked = -1;
                if (drawCameraPickerPopup(
                        "##CmpCamList", "##CmpFilter", cam_filter_, sizeof(cam_filter_),
                        cams, selected_cam_idx_, only_val_, combo_w, dpi_scale, picked)) {
                    selectCamera(picked);
                }
                ImGui::EndCombo();
            }

            if (session.valCameraCount() > 0) {
                ImGui::SameLine();
                pillToggle("仅 Val", &only_val_);
            }

            const float cur_x_after_left = ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x;
            const bool single_row_fits = (cur_x_after_left + st.ItemSpacing.x * 2.0f + mode_w + right_w <= start_x + row_w);

            if (single_row_fits) {
                const float right_x = start_x + row_w - right_w;
                const float mode_x = std::clamp(ideal_mode_x, cur_x_after_left + st.ItemSpacing.x,
                                                std::max(cur_x_after_left + st.ItemSpacing.x, right_x - mode_w - st.ItemSpacing.x));
                ImGui::SameLine(mode_x);
                int mode_idx = static_cast<int>(mode_);
                if (theme::segmentedToggle("##CmpMode", kModes, 3, &mode_idx)) {
                    mode_ = static_cast<CompareMode>(mode_idx);
                }
                const float actual_right_x = std::max(ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x + st.ItemSpacing.x, right_x);
                ImGui::SameLine(actual_right_x);
            } else if (cur_x_after_left + st.ItemSpacing.x + mode_w <= start_x + row_w) {
                ImGui::SameLine(std::max(cur_x_after_left + st.ItemSpacing.x, start_x + row_w - mode_w));
                int mode_idx = static_cast<int>(mode_);
                if (theme::segmentedToggle("##CmpMode", kModes, 3, &mode_idx)) {
                    mode_ = static_cast<CompareMode>(mode_idx);
                }
            } else {
                int mode_idx = static_cast<int>(mode_);
                if (theme::segmentedToggle("##CmpMode", kModes, 3, &mode_idx)) {
                    mode_ = static_cast<CompareMode>(mode_idx);
                }
            }

            if (!stats_s.empty()) {
                const float row_y = ImGui::GetCursorPosY();
                const float row_h = ImGui::GetFrameHeight();
                if (mono_font)
                    ImGui::PushFont(mono_font, theme::kFontSizeMono);
                ImGui::SetCursorPosY(row_y + std::floor((row_h - ImGui::GetTextLineHeight()) * 0.5f + 0.5f));
                ImGui::TextColored(theme::colors::kInfo, "%s", stats_s.c_str());
                if (mono_font)
                    ImGui::PopFont();
                ImGui::SameLine();
            }
            if (on_jump_to_3d &&
                theme::iconButton("##CmpJump3D", theme::IconType::Locate, "在 3D 视口中定位到此相机")) {
                on_jump_to_3d(selected_cam_idx_);
            }
            if (on_jump_to_3d)
                ImGui::SameLine();
            if (theme::iconButton("##CmpRefresh", theme::IconType::Reset, "立即刷新渲染对比"))
                needs_refresh_ = true;
            ImGui::SameLine();
            theme::toggleSwitch("##CmpAuto", &auto_follow_training_);
            ImGui::SameLine(0.0f, 4.0f * dpi_scale);
            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(theme::colors::kTextSecondary, "自动");

            // --- Row 2: Contextual Channel / Pair Controls (flow-wrapped so nothing clips off-screen) ---
            const float row_right = start_x + row_w;
            bool row2_started = false;
            auto placeNextOrWrap = [&](const float item_w) {
                if (!row2_started) {
                    row2_started = true;
                    return;
                }
                const float cur_rel_x = ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x;
                if (cur_rel_x + st.ItemSpacing.x + item_w <= row_right) {
                    ImGui::SameLine();
                }
            };

            if (!isBlendPairAvailable(blend_pair_, capture_)) {
                blend_pair_ = static_cast<int>(BlendPair::GtVsRender);
            }
            if (mode_ == CompareMode::Separate) {
                placeNextOrWrap(pillToggleWidth("误差图"));
                pillToggle("误差图", &show_error_);
                placeNextOrWrap(pillToggleWidth("深度图"));
                pillToggle("深度图", &show_depth_);
                if (capture_.has_gt_depth) {
                    placeNextOrWrap(pillToggleWidth("GT 深度"));
                    pillToggle("GT 深度", &show_gt_depth_);
                }
                placeNextOrWrap(pillToggleWidth("法线图"));
                pillToggle("法线图", &show_normal_);
                if (capture_.has_gt_normal) {
                    placeNextOrWrap(pillToggleWidth("GT 法线"));
                    pillToggle("GT 法线", &show_gt_normal_);
                }
            } else {
                const float pw = 185.0f * dpi_scale;
                placeNextOrWrap(pw);
                ImGui::SetNextItemWidth(pw);
                if (theme::beginCombo("##CmpBlendPair", blendPairLabel(blend_pair_).c_str())) {
                    for (int i = 0; i < static_cast<int>(BlendPair::Count); ++i) {
                        if (!isBlendPairAvailable(i, capture_))
                            continue;
                        if (ImGui::Selectable(blendPairLabel(i).c_str(), i == blend_pair_))
                            blend_pair_ = i;
                    }
                    ImGui::EndCombo();
                }

                if (mode_ == CompareMode::Blend) {
                    const int right_pct = static_cast<int>(std::lround(blend_amount_[blend_pair_]));
                    const int left_pct = 100 - right_pct;
                    const std::string left_str = std::format("{} {}%", kBlendPairs[blend_pair_][0], left_pct);
                    const std::string right_str = std::format("{}% {}", right_pct, kBlendPairs[blend_pair_][1]);
                    const std::string max_left_str = std::format("{} 100%", kBlendPairs[blend_pair_][0]);
                    const std::string max_right_str = std::format("100% {}", kBlendPairs[blend_pair_][1]);
                    const float blend_group_w =
                        ImGui::CalcTextSize(max_left_str.c_str()).x + 140.0f * dpi_scale +
                        ImGui::CalcTextSize(max_right_str.c_str()).x + ImGui::GetFrameHeight() + st.ItemSpacing.x * 3.0f;
                    placeNextOrWrap(blend_group_w);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(theme::colors::kTextSecondary, "%s", left_str.c_str());
                    ImGui::SameLine();
                    drawBlendSlider(&blend_amount_[blend_pair_], 140.0f * dpi_scale, dpi_scale);
                    if (ImGui::IsItemActive())
                        blend_playing_ = false;
                    ImGui::SameLine();
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(theme::colors::kTextSecondary, "%s", right_str.c_str());
                    ImGui::SameLine();
                    if (theme::iconButton("##BlendPlay", blend_playing_ ? theme::IconType::Pause : theme::IconType::Play,
                                          blend_playing_ ? "暂停往返融合" : "自动往返对比")) {
                        blend_playing_ = !blend_playing_;
                        blend_phase_ = blend_amount_[blend_pair_] / 100.0f;
                    }
                    if (blend_playing_) {
                        blend_phase_ = std::fmod(blend_phase_ + ImGui::GetIO().DeltaTime * kBlendSweepHz, 2.0f);
                        blend_amount_[blend_pair_] =
                            100.0f * (blend_phase_ < 1.0f ? blend_phase_ : 2.0f - blend_phase_);
                    }
                }
            }

            if (capture_.has_mask) {
                const float mw = 110.0f * dpi_scale;
                placeNextOrWrap(mw);
                ImGui::SetNextItemWidth(mw);
                constexpr const char* kMaskOpts[] = {"暗化遮罩", "不标记", "隐藏遮罩"};
                if (theme::combo("##CmpMaskShow", &mask_show_mode_, kMaskOpts, IM_ARRAYSIZE(kMaskOpts))) {
                    need_mask_reapply_ = true;
                }
            }

            if (session.stats().has_ppisp) {
                placeNextOrWrap(pillToggleWidth("外观匹配"));
                if (pillToggle("外观匹配", &apply_ppisp_))
                    needs_refresh_ = true;
            }

            if (session.stats().has_calib_correction) {
                placeNextOrWrap(pillToggleWidth("校准修正"));
                if (pillToggle("校准修正", &apply_calib_warp_))
                    needs_refresh_ = true;
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                    ImGui::SetTooltip("对 GT 原图、Mask、深度与法线叠加训练学到的标定形变位移场 (与训练 Loss 对齐口径一致)");
                }
            }

            const bool uses_err = (mode_ == CompareMode::Separate)
                                      ? show_error_
                                      : (blend_pair_ == static_cast<int>(BlendPair::GtVsError) ||
                                         blend_pair_ == static_cast<int>(BlendPair::RenderVsError));
            if (uses_err) {
                const float gw = 105.0f * dpi_scale;
                placeNextOrWrap(gw);
                ImGui::SetNextItemWidth(gw);
                if (ImGui::SliderFloat("##CmpGain", &error_gain_, 1.0f, 10.0f, "增益 %.1fx"))
                    need_error_recompute_ = true;
            }
        }
        ImGui::EndChild();
        ImGui::PopStyleVar();
        ImGui::PopStyleColor();

        // Single bottom hairline under toolbar
        const ImVec2 tb_min = ImGui::GetItemRectMin();
        const ImVec2 tb_max = ImGui::GetItemRectMax();
        ImGui::GetWindowDrawList()->AddLine(
            ImVec2(tb_min.x, tb_max.y), ImVec2(tb_max.x, tb_max.y),
            theme::colors::u32(theme::colors::kBorderSubtle), 1.0f);
    }

    void ImageComparePanel::handleViewInput(const bool allow_pan) {
        ImGuiIO& io = ImGui::GetIO();
        const float dw = std::max(hot_w_, 1.0f);
        const float dh = std::max(hot_h_, 1.0f);

        if (hot_ && io.MouseWheel != 0.0f) {
            // Keep pixel directly under cursor fixed during zoom (Spirula formula).
            const float u = cx_ + (io.MousePos.x - hot_min_.x - hot_size_.x * 0.5f) / dw;
            const float v = cy_ + (io.MousePos.y - hot_min_.y - hot_size_.y * 0.5f) / dh;
            const float prev = zoom_;
            zoom_ = std::clamp(zoom_ * std::pow(1.2f, io.MouseWheel), 1.0f, 64.0f);
            const float k = prev / zoom_;
            cx_ = u + (cx_ - u) * k;
            cy_ = v + (cy_ - v) * k;
        }

        if (hot_ && allow_pan && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
            resetZoom();
            return;
        }

        if (hot_ && allow_pan && ImGui::IsMouseClicked(ImGuiMouseButton_Left))
            dragging_ = true;
        if (dragging_) {
            if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                dragging_ = false;
            } else {
                cx_ -= io.MouseDelta.x / dw;
                cy_ -= io.MouseDelta.y / dh;
            }
        }
    }

    void ImageComparePanel::drawPane(
        ID3D11SamplerState* point_sampler,
        const CudaD3D11Texture* base,
        const ImVec2& box,
        const char* id,
        const char* caption,
        const float dpi_scale,
        const CudaD3D11Texture* overlay,
        const float opacity,
        const bool split_wipe,
        const char* right_caption) {
        ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::colors::kBgSurface);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(4.0f * dpi_scale, 4.0f * dpi_scale));
        ImGui::BeginChild(id, box, ImGuiChildFlags_None,
                          ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);

        ImVec2 avail = ImGui::GetContentRegionAvail();
        avail.x = std::max(avail.x, 16.0f);
        avail.y = std::max(avail.y, 16.0f);

        if (base && base->valid()) {
            const float iw = static_cast<float>(base->width());
            const float ih = static_cast<float>(base->height());
            const float fit = std::min(avail.x / iw, avail.y / ih);
            const float disp_w = iw * fit * zoom_;
            const float disp_h = ih * fit * zoom_;
            const float vw = std::min(avail.x, disp_w);
            const float vh = std::min(avail.y, disp_h);
            const float fu = vw / disp_w;
            const float fv = vh / disp_h;
            cx_ = std::clamp(cx_, fu * 0.5f, 1.0f - fu * 0.5f);
            cy_ = std::clamp(cy_, fv * 0.5f, 1.0f - fv * 0.5f);

            ImGui::SetCursorPos(ImVec2(
                ImGui::GetCursorPosX() + (avail.x - vw) * 0.5f,
                ImGui::GetCursorPosY() + (avail.y - vh) * 0.5f));
            const ImVec2 org = ImGui::GetCursorScreenPos();
            ImGui::Dummy(ImVec2(vw, vh));

            if (ImGui::BeginPopupContextItem("##CmpViewCtx")) {
                if (ImGui::MenuItem("重置缩放 (适应窗口)", nullptr, false, zoom_ != 1.0f))
                    resetZoom();
                if (split_wipe && ImGui::MenuItem("居中卷帘分割线"))
                    wipe_pos_ = 0.5f;
                ImGui::EndPopup();
            }

            const float ox = org.x - (cx_ - fu * 0.5f) * disp_w;
            const float oy = org.y - (cy_ - fv * 0.5f) * disp_h;
            const ImVec2 p0(ox, oy);
            const ImVec2 p1(ox + disp_w, oy + disp_h);
            const ImVec2 org_max(org.x + vw, org.y + vh);

            ImDrawList* dl = ImGui::GetWindowDrawList();
            const bool use_point = (zoom_ >= 4.0f && point_sampler != nullptr);

            if (split_wipe && overlay && overlay->valid()) {
                const float split_x = org.x + vw * wipe_pos_;
                const ImVec2 mouse = ImGui::GetMousePos();
                const bool pane_hovered = ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem);
                const bool popup_open = ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId);
                const bool near_handle = !dragging_ && !popup_open && pane_hovered &&
                                         (std::abs(mouse.x - split_x) <= 14.0f * dpi_scale) &&
                                         (mouse.y >= org.y && mouse.y <= org_max.y);
                if (near_handle) {
                    wipe_interacted_ = true;
                    ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
                    if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                        wipe_pos_ = 0.5f;
                    } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                        dragging_wipe_ = true;
                    }
                }
                if (dragging_wipe_) {
                    wipe_interacted_ = true;
                    if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                        dragging_wipe_ = false;
                    } else {
                        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
                        wipe_pos_ = std::clamp((mouse.x - org.x) / std::max(vw, 1.0f), 0.02f, 0.98f);
                    }
                }

                const float active_split_x = org.x + vw * wipe_pos_;
                // Left side: Base
                dl->PushClipRect(org, ImVec2(active_split_x, org_max.y), true);
                if (use_point)
                    dl->AddCallback(setPointSamplerCallback, point_sampler);
                dl->AddImage(reinterpret_cast<ImTextureID>(base->imguiTexId()), p0, p1);
                if (use_point)
                    dl->AddCallback(ImDrawCallback_ResetRenderState, nullptr);
                dl->PopClipRect();

                // Right side: Overlay
                dl->PushClipRect(ImVec2(active_split_x, org.y), org_max, true);
                if (use_point)
                    dl->AddCallback(setPointSamplerCallback, point_sampler);
                dl->AddImage(reinterpret_cast<ImTextureID>(overlay->imguiTexId()), p0, p1);
                if (use_point)
                    dl->AddCallback(ImDrawCallback_ResetRenderState, nullptr);
                dl->PopClipRect();

                // Divider line + drag handle
                dl->PushClipRect(org, org_max, true);
                dl->AddLine(ImVec2(active_split_x, org.y), ImVec2(active_split_x, org_max.y),
                            IM_COL32(0, 0, 0, 120), 4.0f);
                dl->AddLine(ImVec2(active_split_x, org.y), ImVec2(active_split_x, org_max.y),
                            IM_COL32(240, 244, 250, 235), 1.6f);

                const ImVec2 hcenter(active_split_x, org.y + vh * 0.5f);
                const float hr = 13.0f * dpi_scale;
                dl->AddCircleFilled(ImVec2(hcenter.x, hcenter.y + 1.0f), hr, IM_COL32(0, 0, 0, 110), 24);
                dl->AddCircleFilled(hcenter, hr, theme::colors::u32(theme::colors::kBgElevated), 24);
                dl->AddCircle(hcenter, hr,
                              (near_handle || dragging_wipe_) ? theme::colors::u32(theme::colors::kAccentHover)
                                                              : IM_COL32(240, 244, 250, 220),
                              24, 1.5f);
                theme::drawIcon(dl, theme::IconType::Prev, ImVec2(hcenter.x - 4.0f * dpi_scale, hcenter.y),
                                9.0f * dpi_scale, theme::colors::u32(theme::colors::kTextPrimary));
                theme::drawIcon(dl, theme::IconType::Next, ImVec2(hcenter.x + 4.0f * dpi_scale, hcenter.y),
                                9.0f * dpi_scale, theme::colors::u32(theme::colors::kTextPrimary));
                dl->PopClipRect();

                drawCornerBadge(dl, ImVec2(org.x + 10.0f * dpi_scale, org.y + 10.0f * dpi_scale), caption, dpi_scale);
                if (right_caption) {
                    drawCornerBadge(dl, ImVec2(org_max.x - 10.0f * dpi_scale, org.y + 10.0f * dpi_scale),
                                    right_caption, dpi_scale, true);
                }
            } else {
                dl->PushClipRect(org, org_max, true);
                if (use_point)
                    dl->AddCallback(setPointSamplerCallback, point_sampler);
                if (!overlay || opacity < 1.0f) {
                    dl->AddImage(reinterpret_cast<ImTextureID>(base->imguiTexId()), p0, p1);
                }
                if (overlay && overlay->valid() && opacity > 0.0f) {
                    const int alpha_u8 = std::clamp(static_cast<int>(std::lround(opacity * 255.0f)), 0, 255);
                    dl->AddImage(reinterpret_cast<ImTextureID>(overlay->imguiTexId()), p0, p1,
                                 ImVec2(0, 0), ImVec2(1, 1), IM_COL32(255, 255, 255, alpha_u8));
                }
                if (use_point)
                    dl->AddCallback(ImDrawCallback_ResetRenderState, nullptr);
                dl->PopClipRect();

                drawCornerBadge(dl, ImVec2(org.x + 8.0f * dpi_scale, org.y + 8.0f * dpi_scale), caption, dpi_scale);
            }

            if (ImGui::IsItemHovered()) {
                hot_ = true;
                hot_min_ = org;
                hot_size_ = ImVec2(vw, vh);
                hot_w_ = disp_w;
                hot_h_ = disp_h;
                if (dragging_) {
                    ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
                } else if (zoom_ > 1.01f && !wipe_interacted_ && !over_zoom_badge_) {
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                }
            }
        } else {
            ImGui::SetCursorPos(ImVec2(14.0f * dpi_scale, 18.0f * dpi_scale));
            ImGui::TextColored(theme::colors::kTextMuted, "%s · 暂无图像", caption);
        }

        ImGui::EndChild();
        ImGui::PopStyleVar();
        ImGui::PopStyleColor();
    }

    void ImageComparePanel::draw(
        ID3D11Device* d3d_device,
        ID3D11SamplerState* point_sampler,
        CudaViewportRenderer& renderer,
        geosun::splat::app::TrainingSession& session,
        const std::vector<CameraEntry>& cams,
        const RenderSettings& render_settings,
        const float dpi_scale,
        const double current_time_sec,
        std::string& error_out,
        ImFont* mono_font,
        const std::function<void(int)>& on_jump_to_3d) {
        if (cams.empty()) {
            ImGui::SetCursorPos(ImVec2(28.0f * dpi_scale, 28.0f * dpi_scale));
            ImGui::TextColored(theme::colors::kTextSecondary,
                               "请先打开包含训练/验证相机的 COLMAP 数据集，即可在此使用图像对比视图。");
            return;
        }

        selected_cam_idx_ = std::clamp(selected_cam_idx_, 0, static_cast<int>(cams.size()) - 1);
        if (only_val_ && session.valCameraCount() > 0 && !cams[selected_cam_idx_].is_val) {
            stepCamera(cams, 1);
        }

        ImGui::BeginChild("##ImageCompareRoot", ImVec2(-1.0f, -1.0f), ImGuiChildFlags_None,
                          ImGuiWindowFlags_NoScrollbar);
        {
            drawToolbar(session, cams, render_settings, dpi_scale, mono_font, on_jump_to_3d);

            // Keyboard navigation (matching Spirula)
            if (!ImGui::GetIO().WantTextInput &&
                !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId) &&
                (ImGui::IsWindowHovered(ImGuiHoveredFlags_ChildWindows) ||
                 ImGui::IsWindowFocused(ImGuiFocusedFlags_ChildWindows))) {
                const int n = static_cast<int>(cams.size());
                if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow, true) || ImGui::IsKeyPressed(ImGuiKey_LeftBracket, true))
                    stepCamera(cams, -1);
                if (ImGui::IsKeyPressed(ImGuiKey_RightArrow, true) || ImGui::IsKeyPressed(ImGuiKey_RightBracket, true))
                    stepCamera(cams, 1);
                if (ImGui::IsKeyPressed(ImGuiKey_PageUp, true))
                    stepCamera(cams, -10);
                if (ImGui::IsKeyPressed(ImGuiKey_PageDown, true))
                    stepCamera(cams, 10);
                if (ImGui::IsKeyPressed(ImGuiKey_Home))
                    selectBoundaryCamera(cams, false);
                if (ImGui::IsKeyPressed(ImGuiKey_End) && n > 0)
                    selectBoundaryCamera(cams, true);
                if (ImGui::IsKeyPressed(ImGuiKey_0) || ImGui::IsKeyPressed(ImGuiKey_R))
                    resetZoom();
                if (ImGui::IsKeyPressed(ImGuiKey_1))
                    mode_ = CompareMode::Separate;
                if (ImGui::IsKeyPressed(ImGuiKey_2))
                    mode_ = CompareMode::SplitWipe;
                if (ImGui::IsKeyPressed(ImGuiKey_3))
                    mode_ = CompareMode::Blend;
            }

            // Refresh GPU textures if needed
            const auto& cur_cam = cams[selected_cam_idx_];
            const bool want_gt_depth = (mode_ == CompareMode::Separate)
                                           ? show_gt_depth_
                                           : (blend_pair_ == static_cast<int>(BlendPair::GtDepthVsRenderDepth));
            const bool want_gt_normal = (mode_ == CompareMode::Separate)
                                            ? show_gt_normal_
                                            : (blend_pair_ == static_cast<int>(BlendPair::GtNormalVsRenderNormal));

            if (capture_.captured_uid != cur_cam.uid) {
                need_gt_reload_ = true;
                needs_refresh_ = true;
            }
            if ((want_gt_depth && capture_.has_gt_depth && !capture_.gt_depth_loaded) ||
                (want_gt_normal && capture_.has_gt_normal && !capture_.gt_normal_loaded)) {
                needs_refresh_ = true;
            }

            const auto st = session.stats();
            const bool is_training = (st.state == geosun::splat::app::SessionState::Training);
            if (auto_follow_training_ && is_training && st.iteration > last_seen_iter_ &&
                (current_time_sec - last_auto_refresh_sec_) >= 1.5) {
                needs_refresh_ = true;
            }

            if (needs_refresh_) {
                if (auto core_cam = session.getCoreCameraByUid(cur_cam.uid)) {
                    RenderSettings eff = render_settings;
                    eff.apply_ppisp = apply_ppisp_;
                    std::string err;
                    if (renderer.renderCameraCompare(
                            d3d_device,
                            capture_,
                            *core_cam,
                            session.trainerPtr(),
                            session.standaloneSplatPtr(),
                            session.params().dataset,
                            session.params().optimization,
                            session.lasPriorSidecar() ? &*session.lasPriorSidecar() : nullptr,
                            eff,
                            error_gain_,
                            mask_show_mode_,
                            apply_calib_warp_,
                            need_gt_reload_,
                            want_gt_depth,
                            want_gt_normal,
                            err)) {
                        need_gt_reload_ = false;
                        needs_refresh_ = false;
                        need_mask_reapply_ = false;
                        need_error_recompute_ = false;
                        last_seen_iter_ = st.iteration;
                        last_auto_refresh_sec_ = current_time_sec;
                    } else if (!err.empty()) {
                        error_out = err;
                        needs_refresh_ = false;
                    }
                }
            } else {
                if (need_mask_reapply_) {
                    std::string err;
                    renderer.reapplyMaskOverlay(
                        d3d_device,
                        capture_,
                        mask_show_mode_,
                        error_gain_,
                        render_settings.depth_near,
                        render_settings.depth_far,
                        err);
                    need_mask_reapply_ = false;
                }
                if (need_error_recompute_) {
                    std::string err;
                    renderer.recomputeErrorHeatmap(d3d_device, capture_, error_gain_, mask_show_mode_, err);
                    need_error_recompute_ = false;
                }
            }

            ImGui::Spacing();
            ImVec2 avail = ImGui::GetContentRegionAvail();
            avail.x = std::max(avail.x - 16.0f * dpi_scale, 32.0f);
            avail.y = std::max(avail.y - 10.0f * dpi_scale, 32.0f);

            hot_ = false;
            wipe_interacted_ = false;
            over_zoom_badge_ = false;

            char zbuf[64]{};
            ImVec2 zbtn_pos(0.0f, 0.0f);
            ImVec2 zbtn_sz(0.0f, 0.0f);
            if (zoom_ > 1.01f) {
                const char* zoom_fmt = (zoom_ >= 4.0f && point_sampler != nullptr)
                                           ? "%.1fx · 像素点采样 · 重置"
                                           : "%.1fx · 重置缩放";
                std::snprintf(zbuf, sizeof(zbuf), zoom_fmt, zoom_);
                if (mono_font)
                    ImGui::PushFont(mono_font, theme::kFontSizeMono);
                const float zbtn_w = ImGui::CalcTextSize(zbuf).x + 20.0f * dpi_scale;
                if (mono_font)
                    ImGui::PopFont();
                const float zbtn_h = ImGui::GetFrameHeight() * 0.85f;
                const ImVec2 root_min = ImGui::GetWindowPos();
                const ImVec2 root_sz = ImGui::GetWindowSize();
                zbtn_pos = ImVec2(
                    root_min.x + root_sz.x - zbtn_w - 16.0f * dpi_scale,
                    root_min.y + root_sz.y - zbtn_h - 14.0f * dpi_scale);
                zbtn_sz = ImVec2(zbtn_w, zbtn_h);
                over_zoom_badge_ = ImGui::IsMouseHoveringRect(
                    zbtn_pos, ImVec2(zbtn_pos.x + zbtn_sz.x, zbtn_pos.y + zbtn_sz.y), false);
            }

            if (!capture_.valid || capture_.captured_uid != cur_cam.uid ||
                capture_.width <= 0 || capture_.height <= 0) {
                ImGui::SetCursorPos(ImVec2(24.0f * dpi_scale, ImGui::GetCursorPosY() + 24.0f * dpi_scale));
                ImGui::TextColored(theme::colors::kTextSecondary, "正在准备对比图像...");
            } else if (mode_ == CompareMode::SplitWipe || mode_ == CompareMode::Blend) {
                if (!isBlendPairAvailable(blend_pair_, capture_)) {
                    blend_pair_ = static_cast<int>(BlendPair::GtVsRender);
                }
                const CudaD3D11Texture* bases[] = {
                    &capture_.tex_gt,
                    &capture_.tex_gt,
                    &capture_.tex_render,
                    &capture_.tex_render,
                    &capture_.tex_render,
                    &capture_.tex_gt_depth,
                    &capture_.tex_gt_normal};
                const CudaD3D11Texture* overlays[] = {
                    &capture_.tex_render,
                    &capture_.tex_error,
                    &capture_.tex_error,
                    &capture_.tex_depth,
                    &capture_.tex_normal,
                    &capture_.tex_depth,
                    &capture_.tex_normal};
                const bool is_wipe = (mode_ == CompareMode::SplitWipe);
                const std::string title = is_wipe ? std::string(kBlendPairs[blend_pair_][0])
                                                  : blendPairLabel(blend_pair_);
                ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 8.0f * dpi_scale);
                drawPane(
                    point_sampler,
                    bases[blend_pair_],
                    avail,
                    is_wipe ? "##SplitWipePane" : "##BlendPane",
                    title.c_str(),
                    dpi_scale,
                    overlays[blend_pair_],
                    blend_amount_[blend_pair_] / 100.0f,
                    is_wipe,
                    is_wipe ? kBlendPairs[blend_pair_][1] : nullptr);
                const bool allow_canvas_pan =
                    !dragging_wipe_ && !wipe_interacted_ && !over_zoom_badge_ &&
                    !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId);
                handleViewInput(allow_canvas_pan);
            } else {
                struct PaneSpec {
                    const CudaD3D11Texture* tex;
                    const char* id;
                    std::string caption;
                };
                std::vector<PaneSpec> panes;
                panes.push_back({&capture_.tex_gt, "##PaneGT",
                                 capture_.calib_warp_applied ? "GT 原图 (校准对齐)" : "GT 原图"});
                panes.push_back({capture_.has_render ? &capture_.tex_render : nullptr, "##PaneRender", "Render 渲染"});
                if (show_error_ && capture_.has_render)
                    panes.push_back({&capture_.tex_error, "##PaneError", "误差热图 (L1)"});
                if (show_gt_depth_ && capture_.has_gt_depth) {
                    const std::string gt_d_cap = capture_.has_gt_depth_metric
                                                     ? std::format("GT 深度 ({:.1f}-{:.1f}m)", capture_.gt_depth_min_m, capture_.gt_depth_max_m)
                                                     : std::string("GT 深度 (相对)");
                    panes.push_back({&capture_.tex_gt_depth, "##PaneGtDepth", gt_d_cap});
                }
                if (show_depth_ && capture_.has_render) {
                    const std::string ren_d_cap = capture_.has_gt_depth_metric
                                                      ? std::format("Render 深度 ({:.1f}-{:.1f}m)", capture_.depth_vis_near, capture_.depth_vis_far)
                                                      : std::string("Render 深度 (Turbo)");
                    panes.push_back({&capture_.tex_depth, "##PaneDepth", ren_d_cap});
                }
                if (show_gt_normal_ && capture_.has_gt_normal)
                    panes.push_back({&capture_.tex_gt_normal, "##PaneGtNormal", "GT 法线"});
                if (show_normal_ && capture_.has_render)
                    panes.push_back({&capture_.tex_normal, "##PaneNormal", "Render 法线"});

                const ImGuiStyle& ui_style = ImGui::GetStyle();
                const ImVec2 chrome(8.0f * dpi_scale, 8.0f * dpi_scale);
                const float aspect = static_cast<float>(capture_.width) / static_cast<float>(capture_.height);
                const GridPlan g = planGrid(static_cast<int>(panes.size()), avail, aspect, ui_style.ItemSpacing, chrome);

                const float drawn_h = std::max(
                    std::min((g.cell_w - chrome.x) / std::max(aspect, 0.1f), g.cell_h - chrome.y), 48.0f);
                const ImVec2 box(drawn_h * aspect + chrome.x, drawn_h + chrome.y);
                const float step_x = box.x + ui_style.ItemSpacing.x;
                const float step_y = box.y + ui_style.ItemSpacing.y;

                const ImVec2 start(
                    ImGui::GetCursorPosX() + 8.0f * dpi_scale + std::max(0.0f, (avail.x - (g.cols * step_x - ui_style.ItemSpacing.x)) * 0.5f),
                    ImGui::GetCursorPosY() + std::max(0.0f, (avail.y - (g.rows * step_y - ui_style.ItemSpacing.y)) * 0.5f));

                for (size_t i = 0; i < panes.size(); ++i) {
                    const int col = static_cast<int>(i) % g.cols;
                    const int row = static_cast<int>(i) / g.cols;
                    ImGui::SetCursorPos(ImVec2(start.x + col * step_x, start.y + row * step_y));
                    drawPane(point_sampler, panes[i].tex, box, panes[i].id, panes[i].caption.c_str(), dpi_scale);
                }
                const bool allow_canvas_pan =
                    !dragging_wipe_ && !wipe_interacted_ && !over_zoom_badge_ &&
                    !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId);
                handleViewInput(allow_canvas_pan);
            }

            // Bottom-right floating zoom badge when zoomed in
            if (zoom_ > 1.01f) {
                ImGui::SetCursorScreenPos(zbtn_pos);
                ImGui::PushStyleColor(ImGuiCol_Button, IM_COL32(15, 17, 22, 215));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, theme::colors::kBgInteractive);
                ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kTextPrimary);
                ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
                ImGui::PushStyleColor(ImGuiCol_Border, theme::colors::kBorderStrong);
                if (mono_font)
                    ImGui::PushFont(mono_font, theme::kFontSizeMono);
                if (ImGui::Button(zbuf, zbtn_sz)) {
                    resetZoom();
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                if (mono_font)
                    ImGui::PopFont();
                ImGui::PopStyleColor(4);
                ImGui::PopStyleVar();
            }
        }
        ImGui::EndChild();
    }

} // namespace geosun::splat::gui
