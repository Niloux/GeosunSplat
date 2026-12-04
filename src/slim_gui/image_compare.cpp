/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "image_compare.hpp"

#include "session.hpp"
#include "theme.hpp"

#include <algorithm>
#include <cmath>
#include <format>

namespace lfs::slim {

    namespace {
        constexpr const char* kChannelNames[] = {
            "GT 原图",
            "Render 渲染",
            "深度图 (Turbo)",
            "法线图",
            "误差热图 (L1)",
            "Mask 遮罩",
        };

        const char* channelLabel(const CompareChannel ch) {
            const int idx = std::clamp(static_cast<int>(ch), 0, 5);
            return kChannelNames[idx];
        }

        void computeFittedRect(
            const ImVec2 canvas_min,
            const ImVec2 canvas_max,
            const int img_w,
            const int img_h,
            const float zoom,
            const ImVec2 pan,
            ImVec2& out_min,
            ImVec2& out_max) {
            const float cw = std::max(1.0f, canvas_max.x - canvas_min.x);
            const float ch = std::max(1.0f, canvas_max.y - canvas_min.y);
            const float iw = static_cast<float>(std::max(1, img_w));
            const float ih = static_cast<float>(std::max(1, img_h));

            const float base_scale = std::min(cw / iw, ch / ih);
            const float disp_w = iw * base_scale * zoom;
            const float disp_h = ih * base_scale * zoom;

            const ImVec2 center(
                (canvas_min.x + canvas_max.x) * 0.5f + pan.x * disp_w,
                (canvas_min.y + canvas_max.y) * 0.5f + pan.y * disp_h);
            out_min = ImVec2(center.x - disp_w * 0.5f, center.y - disp_h * 0.5f);
            out_max = ImVec2(center.x + disp_w * 0.5f, center.y + disp_h * 0.5f);
        }

        void drawPillBadge(ImDrawList* dl, const ImVec2 pos, const char* text, const ImU32 accent_col = 0) {
            if (!dl || !text || text[0] == '\0')
                return;
            const ImVec2 tsz = ImGui::CalcTextSize(text);
            const ImVec2 pad(8.0f, 3.0f);
            const ImVec2 p1(pos.x + tsz.x + pad.x * 2.0f, pos.y + tsz.y + pad.y * 2.0f);
            dl->AddRectFilled(pos, p1, IM_COL32(17, 18, 20, 210), 4.0f);
            dl->AddRect(pos, p1, accent_col ? accent_col : IM_COL32(75, 85, 99, 180), 4.0f);
            dl->AddText(ImVec2(pos.x + pad.x, pos.y + pad.y), IM_COL32(238, 240, 244, 255), text);
        }
    } // namespace

    void ImageComparePanel::syncCameraIndex(const int index) noexcept {
        if (index >= 0 && index != selected_cam_idx_) {
            selected_cam_idx_ = index;
            need_gt_reload_ = true;
            needs_refresh_ = true;
        }
    }

    void ImageComparePanel::resetResources() {
        capture_.reset();
        needs_refresh_ = true;
        need_gt_reload_ = true;
    }

    void ImageComparePanel::resetPanZoom() noexcept {
        zoom_ = 1.0f;
        pan_ = ImVec2(0.0f, 0.0f);
    }

    const CudaD3D11Texture* ImageComparePanel::textureForChannel(const CompareChannel ch) const {
        switch (ch) {
        case CompareChannel::GT:
            return capture_.tex_gt.valid() ? &capture_.tex_gt : nullptr;
        case CompareChannel::Render:
            return capture_.tex_render.valid() ? &capture_.tex_render : nullptr;
        case CompareChannel::Depth:
            return capture_.tex_depth.valid() ? &capture_.tex_depth : nullptr;
        case CompareChannel::Normal:
            return capture_.tex_normal.valid() ? &capture_.tex_normal : nullptr;
        case CompareChannel::Error:
            return capture_.tex_error.valid() ? &capture_.tex_error : nullptr;
        case CompareChannel::Mask:
            return capture_.has_mask && capture_.tex_mask.valid() ? &capture_.tex_mask : nullptr;
        }
        return nullptr;
    }

    const CudaD3D11Texture* ImageComparePanel::primaryExportTexture() const {
        if (layout_mode_ == 0) {
            if (const auto* right = textureForChannel(split_right_))
                return right;
        }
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
                if (cur != selected_cam_idx_) {
                    selected_cam_idx_ = cur;
                    need_gt_reload_ = true;
                    needs_refresh_ = true;
                }
                return;
            }
        }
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
                               "请先打开包含训练/验证相机的 COLMAP 数据集，即可在此对比 GT 原图与渲染结果。");
            return;
        }

        selected_cam_idx_ = std::clamp(selected_cam_idx_, 0, static_cast<int>(cams.size()) - 1);
        if (only_val_ && session.valCameraCount() > 0 && !cams[selected_cam_idx_].is_val) {
            stepCamera(cams, 1);
        }

        // Toolbar bar
        const float toolbar_h = 42.0f * dpi_scale;
        ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::colors::kBgSurface);
        ImGui::BeginChild("##CompareToolbar", ImVec2(-1.0f, toolbar_h), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);
        {
            ImGui::SetCursorPos(ImVec2(10.0f, 6.0f));
            theme::segmentedToggle2("##CompareLayout", "卷帘对比", "2x2 宫格", &layout_mode_);

            ImGui::SameLine(0.0f, 12.0f);
            if (theme::iconButton("##CmpPrev", theme::IconType::Prev, "上一张相机 ["))
                stepCamera(cams, -1);
            ImGui::SameLine();

            const auto& cur_cam = cams[selected_cam_idx_];
            const std::string cam_preview = std::format(
                "#{} {} {}", selected_cam_idx_, cur_cam.is_val ? "[Val]" : "", cur_cam.name);
            ImGui::SetNextItemWidth(220.0f * dpi_scale);
            if (ImGui::BeginCombo("##CmpCamCombo", cam_preview.c_str(), ImGuiComboFlags_HeightLarge)) {
                ImGui::SetNextItemWidth(-1.0f);
                ImGui::InputTextWithHint("##CmpCamSearch", "搜索相机...", cam_filter_, sizeof(cam_filter_));
                for (size_t i = 0; i < cams.size(); ++i) {
                    const auto& c = cams[i];
                    if (only_val_ && !c.is_val)
                        continue;
                    if (cam_filter_[0] != '\0' && c.name.find(cam_filter_) == std::string::npos)
                        continue;
                    const std::string lbl = std::format("#{:<4d} {} {}", static_cast<int>(i), c.is_val ? "[Val]" : "     ", c.name);
                    const bool sel = (static_cast<int>(i) == selected_cam_idx_);
                    if (ImGui::Selectable(lbl.c_str(), sel)) {
                        if (selected_cam_idx_ != static_cast<int>(i)) {
                            selected_cam_idx_ = static_cast<int>(i);
                            need_gt_reload_ = true;
                            needs_refresh_ = true;
                        }
                    }
                    if (sel)
                        ImGui::SetItemDefaultFocus();
                }
                ImGui::EndCombo();
            }
            ImGui::SameLine();
            if (theme::iconButton("##CmpNext", theme::IconType::Next, "下一张相机 ]"))
                stepCamera(cams, 1);

            if (session.valCameraCount() > 0) {
                ImGui::SameLine();
                ImGui::Checkbox("仅 Val", &only_val_);
            }

            if (layout_mode_ == 0) {
                ImGui::SameLine(0.0f, 12.0f);
                int left_i = static_cast<int>(split_left_);
                ImGui::SetNextItemWidth(115.0f * dpi_scale);
                if (ImGui::Combo("##LeftCh", &left_i, kChannelNames, IM_ARRAYSIZE(kChannelNames)))
                    split_left_ = static_cast<CompareChannel>(left_i);
                ImGui::SameLine();
                ImGui::TextColored(theme::colors::kTextSecondary, "vs");
                ImGui::SameLine();
                int right_i = static_cast<int>(split_right_);
                ImGui::SetNextItemWidth(115.0f * dpi_scale);
                if (ImGui::Combo("##RightCh", &right_i, kChannelNames, IM_ARRAYSIZE(kChannelNames)))
                    split_right_ = static_cast<CompareChannel>(right_i);
            } else {
                ImGui::SameLine(0.0f, 12.0f);
                constexpr const char* kFourthNames[] = {"深度图 (Turbo)", "法线图", "Mask 遮罩"};
                int g4_idx = 0;
                if (grid_fourth_ == CompareChannel::Normal)
                    g4_idx = 1;
                else if (grid_fourth_ == CompareChannel::Mask)
                    g4_idx = 2;
                ImGui::SetNextItemWidth(135.0f * dpi_scale);
                if (ImGui::Combo("第4格", &g4_idx, kFourthNames, IM_ARRAYSIZE(kFourthNames))) {
                    grid_fourth_ = (g4_idx == 0) ? CompareChannel::Depth
                                                 : (g4_idx == 1 ? CompareChannel::Normal : CompareChannel::Mask);
                }
            }

            ImGui::SameLine(0.0f, 10.0f);
            ImGui::SetNextItemWidth(85.0f * dpi_scale);
            if (ImGui::SliderFloat("增益", &error_gain_, 1.0f, 10.0f, "%.1fx")) {
                need_error_recompute_ = true;
            }

            ImGui::SameLine();
            if (ImGui::Button("刷新"))
                needs_refresh_ = true;
            ImGui::SameLine();
            ImGui::Checkbox("自动", &auto_follow_training_);
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
                ImGui::SetTooltip("训练过程中每 1.5s 自动刷新一次对比渲染");

            ImGui::SameLine();
            if (ImGui::Button("适应"))
                resetPanZoom();
            ImGui::SameLine();
            if (ImGui::Button("1:1") && capture_.width > 0 && capture_.height > 0) {
                const float avail_w = std::max(1.0f, ImGui::GetWindowWidth());
                const float base = avail_w / static_cast<float>(capture_.width);
                zoom_ = std::clamp(base > 1e-3f ? (1.0f / base) : 1.0f, 0.25f, 16.0f);
                pan_ = ImVec2(0.0f, 0.0f);
            }

            // Metrics readout on the right of toolbar
            const auto st = session.stats();
            if (capture_.has_render) {
                ImGui::SameLine(0.0f, 14.0f);
                ImGui::TextColored(theme::colors::kInfo, "PSNR %.2f dB  L1 %.4f", capture_.psnr, capture_.mae_l1);
            } else if (st.last_eval.has_value()) {
                ImGui::SameLine(0.0f, 14.0f);
                ImGui::TextColored(theme::colors::kInfo, "Eval PSNR %.2f / SSIM %.4f",
                                   st.last_eval->psnr, st.last_eval->ssim);
            }
        }
        ImGui::EndChild();
        ImGui::PopStyleColor();

        // Keyboard stepping inside ImageCompare
        if (!ImGui::GetIO().WantTextInput) {
            if (ImGui::IsKeyPressed(ImGuiKey_LeftBracket))
                stepCamera(cams, -1);
            if (ImGui::IsKeyPressed(ImGuiKey_RightBracket))
                stepCamera(cams, 1);
        }

        // Refresh comparison textures on demand / training cadence
        const auto st = session.stats();
        const bool is_training = (st.state == SessionState::Training);
        if (auto_follow_training_ && is_training && st.iteration > last_seen_iter_ &&
            (current_time_sec - last_auto_refresh_sec_) >= 1.5) {
            needs_refresh_ = true;
        }

        if (needs_refresh_) {
            if (auto core_cam = session.getCoreCameraByUid(cams[selected_cam_idx_].uid)) {
                std::string err;
                if (renderer.renderCameraCompare(
                        d3d_device,
                        capture_,
                        *core_cam,
                        session.trainerPtr(),
                        session.standaloneSplatPtr(),
                        session.params().dataset,
                        session.params().optimization,
                        render_settings,
                        error_gain_,
                        need_gt_reload_,
                        err)) {
                    need_gt_reload_ = false;
                    needs_refresh_ = false;
                    need_error_recompute_ = false;
                    last_seen_iter_ = st.iteration;
                    last_auto_refresh_sec_ = current_time_sec;
                } else if (!err.empty()) {
                    error_out = err;
                    needs_refresh_ = false;
                }
            }
        } else if (need_error_recompute_) {
            std::string err;
            renderer.recomputeErrorHeatmap(d3d_device, capture_, error_gain_, err);
            need_error_recompute_ = false;
        }

        // Drawing canvas
        const ImVec2 canvas_min = ImGui::GetCursorScreenPos();
        const ImVec2 canvas_sz = ImGui::GetContentRegionAvail();
        const ImVec2 canvas_max(canvas_min.x + std::max(1.0f, canvas_sz.x), canvas_min.y + std::max(1.0f, canvas_sz.y));

        ImGui::InvisibleButton("##CompareCanvas", ImVec2(std::max(1.0f, canvas_sz.x), std::max(1.0f, canvas_sz.y)),
                               ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonMiddle);
        const bool hovered = ImGui::IsItemHovered();

        ImDrawList* dl = ImGui::GetWindowDrawList();
        dl->AddRectFilled(canvas_min, canvas_max, theme::colors::u32(theme::colors::kBgCanvas));

        if (!capture_.valid || capture_.width <= 0 || capture_.height <= 0) {
            const char* msg = "等待解码对比图像...";
            const ImVec2 tsz = ImGui::CalcTextSize(msg);
            dl->AddText(ImVec2(canvas_min.x + (canvas_sz.x - tsz.x) * 0.5f,
                               canvas_min.y + (canvas_sz.y - tsz.y) * 0.5f),
                        theme::colors::u32(theme::colors::kTextSecondary), msg);
            return;
        }

        // Shared mouse zoom & pan across Split / 2x2 Grid
        ImGuiIO& io = ImGui::GetIO();
        if (hovered && io.MouseWheel != 0.0f) {
            const float factor = std::pow(1.12f, io.MouseWheel);
            zoom_ = std::clamp(zoom_ * factor, 0.25f, 16.0f);
        }
        if (hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
            resetPanZoom();
        }

        if (layout_mode_ == 0) {
            // Split Wipe View
            const float split_x = canvas_min.x + (canvas_max.x - canvas_min.x) * split_pos_;
            const bool near_handle = hovered && std::abs(io.MousePos.x - split_x) < 10.0f * dpi_scale;

            if (near_handle || dragging_split_)
                ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
            if (near_handle && ImGui::IsMouseClicked(ImGuiMouseButton_Left))
                dragging_split_ = true;
            if (!ImGui::IsMouseDown(ImGuiMouseButton_Left))
                dragging_split_ = false;

            if (dragging_split_) {
                split_pos_ = std::clamp((io.MousePos.x - canvas_min.x) / std::max(1.0f, canvas_sz.x), 0.02f, 0.98f);
            } else if (hovered && (ImGui::IsMouseDown(ImGuiMouseButton_Left) || ImGui::IsMouseDown(ImGuiMouseButton_Middle))) {
                const float denom = std::max(64.0f, std::min(canvas_sz.x, canvas_sz.y) * zoom_);
                pan_.x += io.MouseDelta.x / denom;
                pan_.y += io.MouseDelta.y / denom;
            }

            ImVec2 img_min{}, img_max{};
            computeFittedRect(canvas_min, canvas_max, capture_.width, capture_.height, zoom_, pan_, img_min, img_max);

            const float cur_split_x = canvas_min.x + (canvas_max.x - canvas_min.x) * split_pos_;

            // Draw left half
            dl->PushClipRect(canvas_min, ImVec2(cur_split_x, canvas_max.y), true);
            if (const auto* tex = textureForChannel(split_left_)) {
                dl->AddImage(reinterpret_cast<ImTextureID>(tex->imguiTexId()), img_min, img_max);
            } else {
                const ImVec2 tsz = ImGui::CalcTextSize("无该通道数据");
                dl->AddText(ImVec2(canvas_min.x + 24.0f, canvas_min.y + 44.0f),
                            theme::colors::u32(theme::colors::kTextMuted), "无该通道数据");
                (void)tsz;
            }
            dl->PopClipRect();

            // Draw right half
            dl->PushClipRect(ImVec2(cur_split_x, canvas_min.y), canvas_max, true);
            if (const auto* tex = textureForChannel(split_right_)) {
                dl->AddImage(reinterpret_cast<ImTextureID>(tex->imguiTexId()), img_min, img_max);
            } else {
                dl->AddText(ImVec2(cur_split_x + 24.0f, canvas_min.y + 44.0f),
                            theme::colors::u32(theme::colors::kTextMuted),
                            capture_.has_render ? "无该通道数据" : "尚未训练 / 加载模型");
            }
            dl->PopClipRect();

            // Split line & circular grip handle
            const ImU32 line_col = dragging_split_ ? theme::colors::u32(theme::colors::kAccent)
                                                   : IM_COL32(238, 240, 244, 210);
            dl->AddLine(ImVec2(cur_split_x, canvas_min.y), ImVec2(cur_split_x, canvas_max.y), line_col, 2.0f);
            const ImVec2 handle_c(cur_split_x, (canvas_min.y + canvas_max.y) * 0.5f);
            dl->AddCircleFilled(handle_c, 12.0f * dpi_scale, IM_COL32(24, 26, 30, 235), 24);
            dl->AddCircle(handle_c, 12.0f * dpi_scale, line_col, 24, 1.5f);
            dl->AddText(ImVec2(handle_c.x - 6.0f * dpi_scale, handle_c.y - 7.0f * dpi_scale), line_col, "<>");

            drawPillBadge(dl, ImVec2(canvas_min.x + 12.0f, canvas_min.y + 10.0f), channelLabel(split_left_));
            const char* r_lbl = channelLabel(split_right_);
            const ImVec2 r_sz = ImGui::CalcTextSize(r_lbl);
            drawPillBadge(dl, ImVec2(canvas_max.x - r_sz.x - 28.0f, canvas_min.y + 10.0f), r_lbl,
                          theme::colors::u32(theme::colors::kAccent));
        } else {
            // 2x2 Synchronized Grid View
            if (hovered && (ImGui::IsMouseDown(ImGuiMouseButton_Left) || ImGui::IsMouseDown(ImGuiMouseButton_Middle))) {
                const float denom = std::max(64.0f, std::min(canvas_sz.x, canvas_sz.y) * 0.5f * zoom_);
                pan_.x += io.MouseDelta.x / denom;
                pan_.y += io.MouseDelta.y / denom;
            }

            const float mid_x = canvas_min.x + (canvas_max.x - canvas_min.x) * 0.5f;
            const float mid_y = canvas_min.y + (canvas_max.y - canvas_min.y) * 0.5f;

            struct Tile {
                ImVec2 min;
                ImVec2 max;
                CompareChannel ch;
                bool accent;
            };
            const Tile tiles[4] = {
                {canvas_min, ImVec2(mid_x, mid_y), CompareChannel::GT, false},
                {ImVec2(mid_x, canvas_min.y), ImVec2(canvas_max.x, mid_y), CompareChannel::Render, true},
                {ImVec2(canvas_min.x, mid_y), ImVec2(mid_x, canvas_max.y), CompareChannel::Error, false},
                {ImVec2(mid_x, mid_y), canvas_max, grid_fourth_, false},
            };

            for (const auto& t : tiles) {
                dl->PushClipRect(t.min, t.max, true);
                if (const auto* tex = textureForChannel(t.ch)) {
                    ImVec2 im_min{}, im_max{};
                    computeFittedRect(t.min, t.max, capture_.width, capture_.height, zoom_, pan_, im_min, im_max);
                    dl->AddImage(reinterpret_cast<ImTextureID>(tex->imguiTexId()), im_min, im_max);
                } else {
                    dl->AddText(ImVec2(t.min.x + 16.0f, t.min.y + 42.0f),
                                theme::colors::u32(theme::colors::kTextMuted),
                                t.ch == CompareChannel::Mask ? "该视角无 Mask 文件" : "尚未渲染 / 无数据");
                }
                drawPillBadge(dl, ImVec2(t.min.x + 10.0f, t.min.y + 10.0f), channelLabel(t.ch),
                              t.accent ? theme::colors::u32(theme::colors::kAccent) : 0);
                dl->PopClipRect();
            }

            const ImU32 div_col = theme::colors::u32(theme::colors::kBorderStrong);
            dl->AddLine(ImVec2(mid_x, canvas_min.y), ImVec2(mid_x, canvas_max.y), div_col, 1.0f);
            dl->AddLine(ImVec2(canvas_min.x, mid_y), ImVec2(canvas_max.x, mid_y), div_col, 1.0f);
        }
    }

} // namespace lfs::slim
