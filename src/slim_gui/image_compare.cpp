/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "image_compare.hpp"

#include "session.hpp"
#include "theme.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <string_view>

namespace lfs::slim {

    namespace {
        constexpr float kBlendSweepHz = 2.5f;

        bool containsCaseInsensitive(std::string_view haystack, std::string_view needle) {
            if (needle.empty())
                return true;
            const auto it = std::search(
                haystack.begin(), haystack.end(),
                needle.begin(), needle.end(),
                [](const unsigned char a, const unsigned char b) {
                    return std::tolower(a) == std::tolower(b);
                });
            return it != haystack.end();
        }

        const char* kBlendPairs[][2] = {
            {"GT 原图", "Render 渲染"},
            {"GT 原图", "误差热图"},
            {"Render 渲染", "误差热图"},
            {"Render 渲染", "深度图"},
            {"Render 渲染", "法线图"},
        };

        std::string blendPairLabel(const int pair) {
            return std::format("{} <-> {}", kBlendPairs[pair][0], kBlendPairs[pair][1]);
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
            ImGui::PushStyleVar(ImGuiStyleVar_GrabMinSize, h - 4.0f);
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

    void ImageComparePanel::drawToolbar(
        SlimSession& session, const RenderSettings& /*render_settings*/, const float dpi_scale) {
        const auto& cams = session.cameras();
        const int n = static_cast<int>(cams.size());
        const ImGuiStyle& st = ImGui::GetStyle();
        const float row_w = ImGui::GetContentRegionAvail().x;
        float row_used = 0.0f;

        auto place = [&](const float w) {
            if (row_used > 0.0f && row_used + st.ItemSpacing.x + w <= row_w) {
                ImGui::SameLine();
                row_used += st.ItemSpacing.x + w;
            } else {
                row_used = w;
            }
        };
        auto check_w = [&](const char* lbl) {
            return ImGui::GetFrameHeight() + st.ItemInnerSpacing.x + ImGui::CalcTextSize(lbl).x;
        };

        // 1. Camera picker (<, >, slider i/N, searchable combo, only-val)
        place(ImGui::GetFrameHeight() * 2.0f + st.ItemSpacing.x);
        ImGui::BeginDisabled(n <= 1);
        if (theme::iconButton("##CmpPrev", theme::IconType::Prev, "上一张相机 (← / [)"))
            stepCamera(cams, -1);
        ImGui::SameLine();
        if (theme::iconButton("##CmpNext", theme::IconType::Next, "下一张相机 (→ / ])"))
            stepCamera(cams, 1);
        ImGui::EndDisabled();

        char fmt[32];
        std::snprintf(fmt, sizeof(fmt), "%%d / %d", std::max(n, 1));
        int one_based = selected_cam_idx_ + 1;
        const float slider_w = 150.0f * dpi_scale;
        place(slider_w);
        ImGui::SetNextItemWidth(slider_w);
        if (ImGui::SliderInt("##CamIdxSlider", &one_based, 1, std::max(n, 1), fmt)) {
            selectCamera(std::clamp(one_based - 1, 0, std::max(0, n - 1)));
        }

        const float combo_w = 210.0f * dpi_scale;
        place(combo_w);
        ImGui::SetNextItemWidth(combo_w);
        const std::string cur_label = (selected_cam_idx_ < n)
                                          ? std::format("{} {}", cams[selected_cam_idx_].is_val ? "[Val]" : "",
                                                        std::filesystem::path(cams[selected_cam_idx_].name).filename().string())
                                          : "";
        if (ImGui::BeginCombo("##CmpCamName", cur_label.c_str(), ImGuiComboFlags_HeightLarge)) {
            ImGui::SetNextItemWidth(-1.0f);
            ImGui::InputTextWithHint("##CmpFilter", "搜索相机文件名...", cam_filter_, sizeof(cam_filter_));
            std::vector<int> hits;
            hits.reserve(cams.size());
            for (int i = 0; i < n; ++i) {
                if (only_val_ && !cams[i].is_val)
                    continue;
                if (cam_filter_[0] != '\0' && !containsCaseInsensitive(cams[i].name, cam_filter_))
                    continue;
                hits.push_back(i);
            }
            ImGui::BeginChild("##CmpCamList", ImVec2(0.0f, 250.0f * dpi_scale));
            ImGuiListClipper clip;
            clip.Begin(static_cast<int>(hits.size()));
            while (clip.Step()) {
                for (int r = clip.DisplayStart; r < clip.DisplayEnd; ++r) {
                    const int i = hits[r];
                    const std::string lbl = std::format("#{:<4d} {} {}", i, cams[i].is_val ? "[Val]" : "     ",
                                                        std::filesystem::path(cams[i].name).filename().string());
                    if (ImGui::Selectable(lbl.c_str(), i == selected_cam_idx_)) {
                        selectCamera(i);
                        ImGui::CloseCurrentPopup();
                    }
                }
            }
            clip.End();
            ImGui::EndChild();
            ImGui::EndCombo();
        }

        if (session.valCameraCount() > 0) {
            place(check_w("仅 Val"));
            ImGui::Checkbox("仅 Val", &only_val_);
        }

        // 2. Separate vs Blend radio toggle
        place(check_w("并排"));
        if (ImGui::RadioButton("并排", !blend_mode_))
            blend_mode_ = false;
        place(check_w("融合"));
        if (ImGui::RadioButton("融合", blend_mode_))
            blend_mode_ = true;

        // 3. Mask visibility (Dim / Unmarked / Hide) when camera has a mask
        if (capture_.has_mask) {
            const float mw = 110.0f * dpi_scale;
            place(mw);
            ImGui::SetNextItemWidth(mw);
            constexpr const char* kMaskOpts[] = {"暗化遮罩", "不标记", "隐藏遮罩"};
            if (ImGui::Combo("##CmpMaskShow", &mask_show_mode_, kMaskOpts, IM_ARRAYSIZE(kMaskOpts))) {
                need_mask_reapply_ = true;
            }
        }

        // 4. PPISP color match toggle when trainer has PPISP
        if (session.stats().has_ppisp) {
            place(check_w("外观匹配"));
            if (ImGui::Checkbox("外观匹配", &apply_ppisp_))
                needs_refresh_ = true;
        }

        // 5. Channel toggles (Separate) or Pair + Blend Slider + Play (Blend)
        if (!blend_mode_) {
            place(check_w("误差图"));
            ImGui::Checkbox("误差图", &show_error_);
            place(check_w("深度图"));
            ImGui::Checkbox("深度图", &show_depth_);
            place(check_w("法线图"));
            ImGui::Checkbox("法线图", &show_normal_);
        } else {
            const float pw = 175.0f * dpi_scale;
            place(pw);
            ImGui::SetNextItemWidth(pw);
            if (ImGui::BeginCombo("##CmpBlendPair", blendPairLabel(blend_pair_).c_str())) {
                for (int i = 0; i < static_cast<int>(BlendPair::Count); ++i) {
                    if (ImGui::Selectable(blendPairLabel(i).c_str(), i == blend_pair_))
                        blend_pair_ = i;
                }
                ImGui::EndCombo();
            }

            const int right_pct = static_cast<int>(std::lround(blend_amount_[blend_pair_]));
            const int left_pct = 100 - right_pct;
            const std::string left_str = std::format("{} {}%", kBlendPairs[blend_pair_][0], left_pct);
            const std::string right_str = std::format("{}% {}", right_pct, kBlendPairs[blend_pair_][1]);
            const float slider_blk_w = ImGui::CalcTextSize(left_str.c_str()).x + 150.0f * dpi_scale +
                                       ImGui::CalcTextSize(right_str.c_str()).x +
                                       ImGui::GetFrameHeight() + st.ItemSpacing.x * 4.0f;
            place(slider_blk_w);
            ImGui::TextColored(theme::colors::kTextSecondary, "%s", left_str.c_str());
            ImGui::SameLine();
            drawBlendSlider(&blend_amount_[blend_pair_], 140.0f * dpi_scale, dpi_scale);
            if (ImGui::IsItemActive())
                blend_playing_ = false;
            ImGui::SameLine();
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

        // 6. Error gain, Refresh, Auto-follow & Metrics
        const bool uses_err = blend_mode_
                                  ? (blend_pair_ == static_cast<int>(BlendPair::GtVsError) ||
                                     blend_pair_ == static_cast<int>(BlendPair::RenderVsError))
                                  : show_error_;
        if (uses_err) {
            const float gw = 82.0f * dpi_scale;
            place(gw);
            ImGui::SetNextItemWidth(gw);
            if (ImGui::SliderFloat("##CmpGain", &error_gain_, 1.0f, 10.0f, "增益 %.1fx"))
                need_error_recompute_ = true;
        }

        place(check_w("自动") + 48.0f * dpi_scale);
        if (ImGui::Button("刷新"))
            needs_refresh_ = true;
        ImGui::SameLine();
        ImGui::Checkbox("自动", &auto_follow_training_);

        if (capture_.has_render) {
            const std::string stats_s = std::format(
                "PSNR {:.2f} dB  ·  L1 {:.4f}  ·  {}x{}",
                capture_.psnr, capture_.mae_l1, capture_.width, capture_.height);
            place(ImGui::CalcTextSize(stats_s.c_str()).x);
            ImGui::TextColored(theme::colors::kInfo, "%s", stats_s.c_str());
        }
    }

    void ImageComparePanel::handleViewInput() {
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

        if (hot_ && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
            resetZoom();
            return;
        }

        if (hot_ && ImGui::IsMouseClicked(ImGuiMouseButton_Left))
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
        const CudaD3D11Texture* base,
        const ImVec2& box,
        const char* id,
        const char* caption,
        const CudaD3D11Texture* overlay,
        const float opacity) {
        ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::colors::kBgSurface);
        ImGui::BeginChild(id, box, ImGuiChildFlags_Borders,
                          ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
        ImGui::TextColored(theme::colors::kTextSecondary, "%s", caption);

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
                ImGui::EndPopup();
            }

            const float ox = org.x - (cx_ - fu * 0.5f) * disp_w;
            const float oy = org.y - (cy_ - fv * 0.5f) * disp_h;
            const ImVec2 p0(ox, oy);
            const ImVec2 p1(ox + disp_w, oy + disp_h);

            ImDrawList* dl = ImGui::GetWindowDrawList();
            dl->PushClipRect(org, ImVec2(org.x + vw, org.y + vh), true);
            if (!overlay || opacity < 1.0f) {
                dl->AddImage(reinterpret_cast<ImTextureID>(base->imguiTexId()), p0, p1);
            }
            if (overlay && overlay->valid() && opacity > 0.0f) {
                const int alpha_u8 = std::clamp(static_cast<int>(std::lround(opacity * 255.0f)), 0, 255);
                dl->AddImage(reinterpret_cast<ImTextureID>(overlay->imguiTexId()), p0, p1,
                             ImVec2(0, 0), ImVec2(1, 1), IM_COL32(255, 255, 255, alpha_u8));
            }
            dl->PopClipRect();

            if (ImGui::IsItemHovered()) {
                hot_ = true;
                hot_min_ = org;
                hot_size_ = ImVec2(vw, vh);
                hot_w_ = disp_w;
                hot_h_ = disp_h;
            }
        } else {
            ImGui::SetCursorPos(ImVec2(14.0f, 36.0f));
            ImGui::TextColored(theme::colors::kTextMuted, "暂无该通道图像");
        }

        ImGui::EndChild();
        ImGui::PopStyleColor();
    }

    void ImageComparePanel::draw(
        ID3D11Device* d3d_device,
        CudaViewportRenderer& renderer,
        SlimSession& session,
        const RenderSettings& render_settings,
        const float dpi_scale,
        const double current_time_sec,
        std::string& error_out) {
        const auto& cams = session.cameras();
        if (cams.empty()) {
            ImGui::SetCursorPos(ImVec2(28.0f * dpi_scale, 28.0f * dpi_scale));
            ImGui::TextColored(theme::colors::kTextSecondary,
                               "请先打开包含训练/验证相机的 COLMAP 数据集，即可在此使用 Spirula 风格对比视图。");
            return;
        }

        selected_cam_idx_ = std::clamp(selected_cam_idx_, 0, static_cast<int>(cams.size()) - 1);
        if (only_val_ && session.valCameraCount() > 0 && !cams[selected_cam_idx_].is_val) {
            stepCamera(cams, 1);
        }

        ImGui::BeginChild("##ImageCompareRoot", ImVec2(-1.0f, -1.0f), ImGuiChildFlags_None,
                          ImGuiWindowFlags_NoScrollbar);
        {
            ImGui::SetCursorPos(ImVec2(10.0f * dpi_scale, 8.0f * dpi_scale));
            ImGui::BeginGroup();
            drawToolbar(session, render_settings, dpi_scale);
            ImGui::EndGroup();

            // Keyboard navigation (matching Spirula)
            if (!ImGui::GetIO().WantTextInput &&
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
                    selectCamera(0);
                if (ImGui::IsKeyPressed(ImGuiKey_End) && n > 0)
                    selectCamera(n - 1);
            }

            // Refresh GPU textures if needed
            const auto st = session.stats();
            const bool is_training = (st.state == SessionState::Training);
            if (auto_follow_training_ && is_training && st.iteration > last_seen_iter_ &&
                (current_time_sec - last_auto_refresh_sec_) >= 1.5) {
                needs_refresh_ = true;
            }

            if (needs_refresh_) {
                if (auto core_cam = session.getCoreCameraByUid(cams[selected_cam_idx_].uid)) {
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
                            eff,
                            error_gain_,
                            mask_show_mode_,
                            need_gt_reload_,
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
                    renderer.reapplyMaskOverlay(d3d_device, capture_, mask_show_mode_, err);
                    need_mask_reapply_ = false;
                }
                if (need_error_recompute_) {
                    std::string err;
                    renderer.recomputeErrorHeatmap(d3d_device, capture_, error_gain_, err);
                    need_error_recompute_ = false;
                }
            }

            ImGui::Separator();
            ImVec2 avail = ImGui::GetContentRegionAvail();
            avail.x = std::max(avail.x - 16.0f * dpi_scale, 32.0f);
            avail.y = std::max(avail.y - 8.0f * dpi_scale, 32.0f);

            hot_ = false;
            if (!capture_.valid || capture_.width <= 0 || capture_.height <= 0) {
                ImGui::SetCursorPos(ImVec2(24.0f * dpi_scale, ImGui::GetCursorPosY() + 24.0f * dpi_scale));
                ImGui::TextColored(theme::colors::kTextSecondary, "正在准备对比图像...");
            } else if (blend_mode_) {
                const CudaD3D11Texture* bases[] = {
                    &capture_.tex_gt, &capture_.tex_gt, &capture_.tex_render, &capture_.tex_render, &capture_.tex_render};
                const CudaD3D11Texture* overlays[] = {
                    &capture_.tex_render, &capture_.tex_error, &capture_.tex_error, &capture_.tex_depth, &capture_.tex_normal};
                const std::string title = blendPairLabel(blend_pair_);
                ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 8.0f * dpi_scale);
                drawPane(bases[blend_pair_], avail, "##BlendPane", title.c_str(),
                         overlays[blend_pair_], blend_amount_[blend_pair_] / 100.0f);
                handleViewInput();
            } else {
                struct PaneSpec {
                    const CudaD3D11Texture* tex;
                    const char* id;
                    const char* caption;
                };
                std::vector<PaneSpec> panes;
                panes.push_back({&capture_.tex_gt, "##PaneGT", "GT 原图"});
                panes.push_back({capture_.has_render ? &capture_.tex_render : nullptr, "##PaneRender", "Render 渲染"});
                if (show_error_ && capture_.has_render)
                    panes.push_back({&capture_.tex_error, "##PaneError", "误差热图 (L1)"});
                if (show_depth_ && capture_.has_render)
                    panes.push_back({&capture_.tex_depth, "##PaneDepth", "深度图 (Turbo)"});
                if (show_normal_ && capture_.has_render)
                    panes.push_back({&capture_.tex_normal, "##PaneNormal", "法线图"});

                const ImGuiStyle& ui_style = ImGui::GetStyle();
                const ImVec2 chrome(
                    2.0f * (ui_style.WindowPadding.x + ui_style.ChildBorderSize),
                    2.0f * (ui_style.WindowPadding.y + ui_style.ChildBorderSize) + ImGui::GetTextLineHeight() + ui_style.ItemSpacing.y);
                const float aspect = static_cast<float>(capture_.width) / static_cast<float>(capture_.height);
                const GridPlan g = planGrid(static_cast<int>(panes.size()), avail, aspect, ui_style.ItemSpacing, chrome);

                // Tightly hug the fitted picture inside each cell (Spirula layout).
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
                    drawPane(panes[i].tex, box, panes[i].id, panes[i].caption);
                }
                handleViewInput();
            }
        }
        ImGui::EndChild();
    }

} // namespace lfs::slim
