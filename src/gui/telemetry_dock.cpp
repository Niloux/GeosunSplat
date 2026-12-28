/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/telemetry_dock.hpp"

#include "app/training_session.hpp"
#include "core/logger.hpp"
#include "gui/app_context.hpp"
#include "gui/gui_helpers.hpp"
#include "gui/telemetry_math.hpp"
#include "gui/theme.hpp"
#include "training/kernels/gradient_residual.hpp"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace geosun::splat::gui {

    namespace {
        constexpr float kLossEmaAlpha = 0.14f;
        constexpr double kLogFloor = 1e-6;

        struct LossChannelMeta {
            const char* label = "";
            const char* chip_id = "";
            const char* tip = "";
            ImVec4 color{};
        };

        const std::array<LossChannelMeta, telemetry::kLossChannelCount>& lossChannelMeta() {
            static const std::array<LossChannelMeta, telemetry::kLossChannelCount> kMeta = {{
                {"Total", "Total##lc0", "总训练损失（全部标量项之和）", theme::colors::kAccent},
                {"光度", "光度##lc1", "纯光度损失 (L1 + D-SSIM，已剥离掩码惩罚)", theme::colors::kInfo},
                {"梯度", "梯度##lc2", "高频梯度残差损失 (Iter 2000 起开启)", theme::colors::kWarning},
                {"深度", "深度##lc3", "稀疏 LAS 深度监督损失", theme::colors::kSuccess},
                {"掩码", "掩码##lc4", "天空不透明度清除与实心前景封孔屏障惩罚", theme::colors::kSeriesViolet},
                {"法线", "法线##lc5", "表面法线先验监督损失", ImVec4(0.95f, 0.52f, 0.42f, 1.0f)},
                {"外观TV", "外观TV##lc6", "双边曝光网格、相机光照与眩光平滑正则", ImVec4(0.62f, 0.72f, 0.80f, 1.0f)},
            }};
            return kMeta;
        }

        void refreshPlotCache(GuiAppContext& ctx) {
            const uint64_t live_rev = ctx.session.telemetry_revision();
            if (ctx.telemetry_cache_valid && live_rev == ctx.telemetry_cached_revision) {
                return;
            }

            ctx.telemetry = ctx.session.telemetry_snapshot();
            ctx.telemetry_cached_revision = ctx.telemetry.revision;
            ctx.telemetry_cache_valid = true;

            constexpr size_t kMaxPts = 1200;
            const auto& src_it = ctx.telemetry.iters;
            const size_t n = std::min({
                src_it.size(),
                ctx.telemetry.loss_total.size(),
                ctx.telemetry.loss_photo.size(),
                ctx.telemetry.loss_grad.size(),
                ctx.telemetry.loss_depth.size(),
                ctx.telemetry.loss_mask.size(),
                ctx.telemetry.loss_normal.size(),
                ctx.telemetry.loss_tv.size(),
                ctx.telemetry.loss_color_var.size(),
                ctx.telemetry.loss_other_reg.size(),
                ctx.telemetry.splats_millions.size(),
            });

            if (n == 0) {
                ctx.plot_iters.clear();
                for (auto& v : ctx.plot_loss_raw)
                    v.clear();
                for (auto& v : ctx.plot_loss_ema)
                    v.clear();
                ctx.plot_loss_has_data.fill(false);
                ctx.plot_color_var_raw.clear();
                ctx.plot_other_reg_raw.clear();
                ctx.plot_splats_millions.clear();
                return;
            }

            const std::array<std::span<const float>, telemetry::kLossChannelCount> src_channels = {{
                std::span<const float>(ctx.telemetry.loss_total.data(), n),
                std::span<const float>(ctx.telemetry.loss_photo.data(), n),
                std::span<const float>(ctx.telemetry.loss_grad.data(), n),
                std::span<const float>(ctx.telemetry.loss_depth.data(), n),
                std::span<const float>(ctx.telemetry.loss_mask.data(), n),
                std::span<const float>(ctx.telemetry.loss_normal.data(), n),
                std::span<const float>(ctx.telemetry.loss_tv.data(), n),
            }};

            telemetry::downsampleChannelMean(std::span<const float>(src_it.data(), n), kMaxPts, ctx.plot_iters);
            for (size_t c = 0; c < telemetry::kLossChannelCount; ++c) {
                ctx.plot_loss_has_data[c] = (c == 0) || telemetry::hasMeaningfulData(src_channels[c]);
                telemetry::downsampleChannelMean(src_channels[c], kMaxPts, ctx.plot_loss_raw[c]);
                telemetry::computeSeriesEma(ctx.plot_loss_raw[c], kLossEmaAlpha, ctx.plot_loss_ema[c]);
            }
            telemetry::downsampleChannelMean(
                std::span<const float>(ctx.telemetry.loss_color_var.data(), n), kMaxPts, ctx.plot_color_var_raw);
            telemetry::downsampleChannelMean(
                std::span<const float>(ctx.telemetry.loss_other_reg.data(), n), kMaxPts, ctx.plot_other_reg_raw);
            telemetry::downsampleChannelMean(
                std::span<const float>(ctx.telemetry.splats_millions.data(), n), kMaxPts, ctx.plot_splats_millions);
        }

        // Scheme A: Render anti-aliased polylines, stairsteps, fills, and crosshairs directly via
        // ImPlot::PlotToPixels + ImDrawList::AddPolyline so Dear ImGui 1.93's native TexUvLines AA
        // pipeline is used (bypassing ImPlot 1.0's incompatible TexUvLines UV reader).

        void drawPlotPolylineAA(
            ImDrawList* dl,
            std::span<const float> xs,
            std::span<const float> ys,
            const ImVec4& color,
            float thickness,
            ImAxis y_axis = ImAxis_Y1,
            double min_valid_y = -std::numeric_limits<double>::infinity()) {
            const size_t n = std::min(xs.size(), ys.size());
            if (!dl || n == 0)
                return;

            const ImU32 col = ImGui::ColorConvertFloat4ToU32(color);
            std::vector<ImVec2> seg;
            seg.reserve(n);
            auto flush = [&]() {
                if (seg.size() >= 2) {
                    dl->AddPolyline(seg.data(), static_cast<int>(seg.size()), col, thickness, ImDrawFlags_None);
                } else if (seg.size() == 1) {
                    dl->AddCircleFilled(seg[0], std::max(1.5f, thickness * 1.1f), col, 12);
                }
                seg.clear();
            };

            for (size_t i = 0; i < n; ++i) {
                if (!std::isfinite(xs[i]) || !std::isfinite(ys[i]) || static_cast<double>(ys[i]) < min_valid_y) {
                    flush();
                    continue;
                }
                const ImVec2 pt = ImPlot::PlotToPixels(static_cast<double>(xs[i]), static_cast<double>(ys[i]), ImAxis_X1, y_axis);
                if (!std::isfinite(pt.x) || !std::isfinite(pt.y)) {
                    flush();
                    continue;
                }
                seg.push_back(pt);
            }
            flush();
        }

        void drawPlotStairsAA(
            ImDrawList* dl,
            std::span<const float> xs,
            std::span<const float> ys,
            const ImVec4& color,
            float thickness,
            ImAxis y_axis = ImAxis_Y1) {
            const size_t n = std::min(xs.size(), ys.size());
            if (!dl || n == 0)
                return;

            const ImU32 col = ImGui::ColorConvertFloat4ToU32(color);
            std::vector<ImVec2> pts;
            pts.reserve(n * 2);
            bool have_prev = false;
            ImVec2 prev_px{};
            for (size_t i = 0; i < n; ++i) {
                if (!std::isfinite(xs[i]) || !std::isfinite(ys[i])) {
                    if (pts.size() >= 2) {
                        dl->AddPolyline(pts.data(), static_cast<int>(pts.size()), col, thickness, ImDrawFlags_None);
                    }
                    pts.clear();
                    have_prev = false;
                    continue;
                }
                const ImVec2 cur_px =
                    ImPlot::PlotToPixels(static_cast<double>(xs[i]), static_cast<double>(ys[i]), ImAxis_X1, y_axis);
                if (have_prev && std::abs(cur_px.y - prev_px.y) > 0.25f) {
                    pts.push_back(ImVec2(cur_px.x, prev_px.y));
                }
                pts.push_back(cur_px);
                prev_px = cur_px;
                have_prev = true;
            }
            if (pts.size() >= 2) {
                dl->AddPolyline(pts.data(), static_cast<int>(pts.size()), col, thickness, ImDrawFlags_None);
            } else if (pts.size() == 1) {
                dl->AddCircleFilled(pts[0], std::max(1.5f, thickness * 1.1f), col, 12);
            }
        }

        void drawPlotShadedArea(
            ImDrawList* dl,
            std::span<const float> xs,
            std::span<const float> ys,
            double y_base,
            const ImVec4& color,
            float alpha,
            bool stairstep = false,
            ImAxis y_axis = ImAxis_Y1,
            double min_valid_y = -std::numeric_limits<double>::infinity()) {
            const size_t n = std::min(xs.size(), ys.size());
            if (!dl || n < 2 || alpha <= 0.001f || !std::isfinite(y_base))
                return;

            const float y_base_px = ImPlot::PlotToPixels(0.0, y_base, ImAxis_X1, y_axis).y;
            if (!std::isfinite(y_base_px))
                return;
            const ImU32 col_top = ImGui::ColorConvertFloat4ToU32(ImVec4(color.x, color.y, color.z, alpha));
            const ImU32 col_bot = ImGui::ColorConvertFloat4ToU32(ImVec4(color.x, color.y, color.z, 0.0f));
            const ImVec2 uv = ImGui::GetFontTexUvWhitePixel();

            std::vector<ImVec2> seg;
            seg.reserve(stairstep ? (n * 2) : n);
            auto flush = [&]() {
                if (seg.size() >= 2) {
                    const int m = static_cast<int>(seg.size());
                    dl->PrimReserve((m - 1) * 6, m * 2);
                    const ImDrawIdx base_idx = static_cast<ImDrawIdx>(dl->_VtxCurrentIdx);
                    for (int i = 0; i < m; ++i) {
                        const float px = seg[static_cast<size_t>(i)].x;
                        const float py = std::min(seg[static_cast<size_t>(i)].y, y_base_px);
                        dl->PrimWriteVtx(ImVec2(px, py), uv, col_top);
                        dl->PrimWriteVtx(ImVec2(px, y_base_px), uv, col_bot);
                    }
                    for (int i = 0; i < m - 1; ++i) {
                        const ImDrawIdx t0 = static_cast<ImDrawIdx>(base_idx + i * 2);
                        const ImDrawIdx b0 = static_cast<ImDrawIdx>(t0 + 1);
                        const ImDrawIdx t1 = static_cast<ImDrawIdx>(t0 + 2);
                        const ImDrawIdx b1 = static_cast<ImDrawIdx>(t0 + 3);
                        dl->PrimWriteIdx(t0);
                        dl->PrimWriteIdx(t1);
                        dl->PrimWriteIdx(b1);
                        dl->PrimWriteIdx(t0);
                        dl->PrimWriteIdx(b1);
                        dl->PrimWriteIdx(b0);
                    }
                }
                seg.clear();
            };

            bool have_prev = false;
            ImVec2 prev_px{};
            for (size_t i = 0; i < n; ++i) {
                if (!std::isfinite(xs[i]) || !std::isfinite(ys[i]) || static_cast<double>(ys[i]) < min_valid_y) {
                    flush();
                    have_prev = false;
                    continue;
                }
                const ImVec2 cur_px =
                    ImPlot::PlotToPixels(static_cast<double>(xs[i]), static_cast<double>(ys[i]), ImAxis_X1, y_axis);
                if (!std::isfinite(cur_px.x) || !std::isfinite(cur_px.y)) {
                    flush();
                    have_prev = false;
                    continue;
                }
                if (have_prev && cur_px.x < prev_px.x) {
                    flush();
                    have_prev = false;
                }
                if (stairstep && have_prev && std::abs(cur_px.y - prev_px.y) > 0.25f) {
                    seg.push_back(ImVec2(cur_px.x, prev_px.y));
                }
                seg.push_back(cur_px);
                prev_px = cur_px;
                have_prev = true;
            }
            flush();
        }

        void drawPlotHLineDashed(
            ImDrawList* dl,
            double y_val,
            const ImVec4& color,
            float thickness,
            float dpi,
            ImAxis y_axis = ImAxis_Y1) {
            if (!dl || !std::isfinite(y_val))
                return;
            const ImVec2 pmin = ImPlot::GetPlotPos();
            const ImVec2 psz = ImPlot::GetPlotSize();
            const ImPlotRect lim = ImPlot::GetPlotLimits(ImAxis_X1, y_axis);
            if (y_val < lim.Y.Min || y_val > lim.Y.Max)
                return;

            const float py = ImPlot::PlotToPixels(lim.X.Min, y_val, ImAxis_X1, y_axis).y;
            const float dash = 5.0f * dpi;
            const float gap = 4.0f * dpi;
            const ImU32 col = ImGui::ColorConvertFloat4ToU32(color);
            for (float x = pmin.x; x < pmin.x + psz.x; x += dash + gap) {
                dl->AddLine(ImVec2(x, py), ImVec2(std::min(x + dash, pmin.x + psz.x), py), col, thickness);
            }
        }

        struct PlotMilestone {
            int iter = 0;
            const char* short_label = "";
            ImVec4 color{};
        };

        std::vector<PlotMilestone> buildPlotMilestones(const GuiAppContext& ctx) {
            const auto& opt = ctx.session.params().optimization;
            const int total = std::max(
                1, ctx.stats.total_iterations > 0 ? ctx.stats.total_iterations : static_cast<int>(opt.iterations));
            std::vector<PlotMilestone> out;
            out.reserve(6);
            const ImVec4 subtle(1.0f, 1.0f, 1.0f, 0.22f);
            if (opt.use_exposure_correction && opt.exposure_correction_grid_start_iter > 0 &&
                opt.exposure_correction_grid_start_iter < total) {
                out.push_back({opt.exposure_correction_grid_start_iter, "网格", subtle});
            }
            if (opt.sb_lobes > 0 && opt.sb_start_iter > 0 && opt.sb_start_iter < total) {
                out.push_back({opt.sb_start_iter, "SB", subtle});
            }
            if (opt.gradient_loss_weight > 0.0f &&
                geosun::splat::training::kernels::GRADIENT_LOSS_START_STEP < total) {
                out.push_back({geosun::splat::training::kernels::GRADIENT_LOSS_START_STEP, "梯度",
                               ImVec4(theme::colors::kWarning.x, theme::colors::kWarning.y, theme::colors::kWarning.z, 0.34f)});
            }
            if (opt.grow_until_iter > 0 && static_cast<int>(opt.grow_until_iter) < total) {
                out.push_back({static_cast<int>(opt.grow_until_iter), "停生长", subtle});
            }
            if (opt.stop_refine > 0 && static_cast<int>(opt.stop_refine) < total) {
                out.push_back({static_cast<int>(opt.stop_refine), "停致密", subtle});
            }
            if (ctx.telemetry.resume_marker_iter > 0) {
                out.push_back({ctx.telemetry.resume_marker_iter, "续训",
                               ImVec4(theme::colors::kAccent.x, theme::colors::kAccent.y, theme::colors::kAccent.z, 0.48f)});
            }
            std::stable_sort(out.begin(), out.end(),
                             [](const PlotMilestone& a, const PlotMilestone& b) { return a.iter < b.iter; });
            return out;
        }

        void drawPlotMilestones(
            ImDrawList* dl,
            std::span<const PlotMilestone> milestones,
            float dpi) {
            if (!dl || milestones.empty())
                return;
            const ImVec2 pmin = ImPlot::GetPlotPos();
            const ImVec2 psz = ImPlot::GetPlotSize();
            const ImPlotRect lim = ImPlot::GetPlotLimits(ImAxis_X1, ImAxis_Y1);
            const float dash = 4.0f * dpi;
            const float gap = 3.5f * dpi;

            ImGui::PushFont(nullptr, std::max(10.5f, theme::kFontSizeSmall - 1.5f));
            float last_lbl_right = pmin.x - 100.0f;
            for (const auto& m : milestones) {
                const double x = static_cast<double>(m.iter);
                if (x <= lim.X.Min || x >= lim.X.Max)
                    continue;
                const float px = ImPlot::PlotToPixels(x, lim.Y.Min, ImAxis_X1, ImAxis_Y1).x;
                if (!std::isfinite(px) || px <= pmin.x + 2.0f || px >= pmin.x + psz.x - 2.0f)
                    continue;
                const ImU32 line_col = ImGui::ColorConvertFloat4ToU32(m.color);
                for (float y = pmin.y; y < pmin.y + psz.y; y += dash + gap) {
                    dl->AddLine(ImVec2(px, y), ImVec2(px, std::min(y + dash, pmin.y + psz.y)), line_col, 1.0f);
                }
                if (m.short_label && m.short_label[0] != '\0') {
                    const ImVec2 tsz = ImGui::CalcTextSize(m.short_label);
                    const float tx = px + 3.0f * dpi;
                    if (tx >= last_lbl_right + 4.0f * dpi && tx + tsz.x < pmin.x + psz.x - 4.0f * dpi) {
                        const ImVec4 text_c(
                            std::min(1.0f, m.color.x * 0.6f + theme::colors::kTextMuted.x * 0.5f),
                            std::min(1.0f, m.color.y * 0.6f + theme::colors::kTextMuted.y * 0.5f),
                            std::min(1.0f, m.color.z * 0.6f + theme::colors::kTextMuted.z * 0.5f),
                            0.80f);
                        dl->AddText(ImVec2(tx, pmin.y + 2.0f * dpi),
                                    ImGui::ColorConvertFloat4ToU32(text_c), m.short_label);
                        last_lbl_right = tx + tsz.x;
                    }
                }
            }
            ImGui::PopFont();
        }

        void drawPlotVerticalHairline(ImDrawList* dl, double x_val, ImU32 col) {
            if (!dl || !std::isfinite(x_val))
                return;
            const ImVec2 pmin = ImPlot::GetPlotPos();
            const ImVec2 psz = ImPlot::GetPlotSize();
            const ImPlotRect lim = ImPlot::GetPlotLimits(ImAxis_X1, ImAxis_Y1);
            if (x_val < lim.X.Min || x_val > lim.X.Max)
                return;
            const float px = ImPlot::PlotToPixels(x_val, lim.Y.Min, ImAxis_X1, ImAxis_Y1).x;
            if (std::isfinite(px)) {
                dl->AddLine(ImVec2(px, pmin.y), ImVec2(px, pmin.y + psz.y), col, 1.0f);
            }
        }

        void drawPlotDot(
            ImDrawList* dl,
            double x_val,
            double y_val,
            const ImVec4& dot_color,
            float dpi,
            ImAxis y_axis = ImAxis_Y1) {
            if (!dl || !std::isfinite(x_val) || !std::isfinite(y_val))
                return;
            const ImVec2 pt = ImPlot::PlotToPixels(x_val, y_val, ImAxis_X1, y_axis);
            if (!std::isfinite(pt.x) || !std::isfinite(pt.y))
                return;
            dl->AddCircleFilled(pt, 4.6f * dpi, ImGui::ColorConvertFloat4ToU32(ImVec4(dot_color.x, dot_color.y, dot_color.z, 0.25f)), 16);
            dl->AddCircleFilled(pt, 2.7f * dpi, ImGui::ColorConvertFloat4ToU32(dot_color), 16);
            dl->AddCircle(pt, 2.7f * dpi, IM_COL32(13, 15, 17, 220), 16, 1.0f);
        }

        void drawPlotCrosshairAndDot(
            ImDrawList* dl,
            double x_val,
            double y_val,
            const ImVec4& dot_color,
            float dpi,
            ImAxis y_axis = ImAxis_Y1) {
            if (!dl || !std::isfinite(x_val) || !std::isfinite(y_val))
                return;
            drawPlotVerticalHairline(dl, x_val, IM_COL32(255, 255, 255, 46));
            drawPlotDot(dl, x_val, y_val, dot_color, dpi, y_axis);
        }

        struct ChipAction {
            bool clicked = false;
            bool double_clicked = false;
        };

        float compactPillWidth(const char* label, float dpi, bool with_dot) {
            const char* hash = std::strstr(label, "##");
            const char* text_end = hash ? hash : (label + std::strlen(label));
            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
            const float text_w = ImGui::CalcTextSize(label, text_end).x;
            ImGui::PopFont();
            const float dot_extra = with_dot ? ((2.5f * 2.0f + 4.0f) * dpi) : 0.0f;
            return (5.5f * 2.0f) * dpi + dot_extra + text_w;
        }

        ChipAction drawChannelChip(const char* label, bool on, const ImVec4& col, float dpi, const char* tip = nullptr) {
            const char* hash = std::strstr(label, "##");
            const char* text_end = hash ? hash : (label + std::strlen(label));
            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
            const ImVec2 tsz = ImGui::CalcTextSize(label, text_end);
            const float dot_r = 2.5f * dpi;
            const float pad_x = 5.5f * dpi;
            const float gap = 4.0f * dpi;
            const float w = pad_x * 2.0f + dot_r * 2.0f + gap + tsz.x;
            const float h = ImGui::GetTextLineHeight() + 3.5f * dpi;

            const ImVec2 pmin = ImGui::GetCursorScreenPos();
            const ImVec2 pmax(pmin.x + w, pmin.y + h);
            ImGui::PushID(label);
            const bool raw_clicked = ImGui::InvisibleButton("##chip", ImVec2(w, h));
            const bool hovered = ImGui::IsItemHovered();
            const bool dbl_clicked = hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left);
            // InvisibleButton fires on mouse-up; suppress single-click toggle on the release of a double-click.
            const bool single_clicked =
                raw_clicked && (ImGui::GetIO().MouseClickedLastCount[ImGuiMouseButton_Left] < 2);
            if (hovered)
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);

            ImDrawList* dl = ImGui::GetWindowDrawList();
            const float r = 4.0f * dpi;
            const ImVec4 bg = on ? ImVec4(col.x, col.y, col.z, hovered ? 0.25f : 0.16f)
                                 : (hovered ? theme::colors::kBgInteractive : theme::colors::kBgElevated);
            const ImVec4 brd = on ? ImVec4(col.x, col.y, col.z, 0.45f) : theme::colors::kBorderSubtle;
            dl->AddRectFilled(pmin, pmax, theme::colors::u32(bg), r);
            dl->AddRect(pmin, pmax, theme::colors::u32(brd), r, 0, 1.0f);

            const float cy = (pmin.y + pmax.y) * 0.5f;
            const ImVec4 dot_col = on ? col : ImVec4(col.x, col.y, col.z, 0.42f);
            dl->AddCircleFilled(ImVec2(pmin.x + pad_x + dot_r, cy), dot_r, theme::colors::u32(dot_col), 10);
            dl->AddText(ImVec2(pmin.x + pad_x + dot_r * 2.0f + gap, std::floor(cy - tsz.y * 0.5f + 0.5f)),
                        theme::colors::u32(on ? theme::colors::kTextPrimary : theme::colors::kTextMuted),
                        label, text_end);
            if (hovered && tip && tip[0] != '\0' && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                ImGui::SetTooltip("%s", tip);
            }
            ImGui::PopID();
            ImGui::PopFont();
            return {single_clicked, dbl_clicked};
        }

        bool drawCompactPillButton(const char* label, bool active, const ImVec4& accent, float dpi, const char* tip = nullptr) {
            const char* hash = std::strstr(label, "##");
            const char* text_end = hash ? hash : (label + std::strlen(label));
            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
            const ImVec2 tsz = ImGui::CalcTextSize(label, text_end);
            const float pad_x = 5.5f * dpi;
            const float w = pad_x * 2.0f + tsz.x;
            const float h = ImGui::GetTextLineHeight() + 3.5f * dpi;

            const ImVec2 pmin = ImGui::GetCursorScreenPos();
            const ImVec2 pmax(pmin.x + w, pmin.y + h);
            ImGui::PushID(label);
            const bool clicked = ImGui::InvisibleButton("##pill", ImVec2(w, h));
            const bool hovered = ImGui::IsItemHovered();
            if (hovered)
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);

            ImDrawList* dl = ImGui::GetWindowDrawList();
            const float r = 4.0f * dpi;
            const ImVec4 bg = active ? ImVec4(accent.x, accent.y, accent.z, hovered ? 0.26f : 0.18f)
                                     : (hovered ? theme::colors::kBgInteractive : theme::colors::kBgElevated);
            const ImVec4 brd = active ? ImVec4(accent.x, accent.y, accent.z, 0.48f) : theme::colors::kBorderSubtle;
            dl->AddRectFilled(pmin, pmax, theme::colors::u32(bg), r);
            dl->AddRect(pmin, pmax, theme::colors::u32(brd), r, 0, 1.0f);

            const float cy = (pmin.y + pmax.y) * 0.5f;
            dl->AddText(ImVec2(pmin.x + pad_x, std::floor(cy - tsz.y * 0.5f + 0.5f)),
                        theme::colors::u32(active ? theme::colors::kTextPrimary : theme::colors::kTextSecondary),
                        label, text_end);
            if (hovered && tip && tip[0] != '\0' && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                ImGui::SetTooltip("%s", tip);
            }
            ImGui::PopID();
            ImGui::PopFont();
            return clicked;
        }

        size_t nearestIndex(std::span<const float> xs, double target_x) noexcept {
            const size_t n = xs.size();
            if (n <= 1)
                return 0;
            const auto it = std::lower_bound(xs.begin(), xs.end(), static_cast<float>(target_x));
            size_t idx = std::min(static_cast<size_t>(std::distance(xs.begin(), it)), n - 1);
            if (idx > 0 &&
                std::abs(static_cast<double>(xs[idx - 1]) - target_x) <
                    std::abs(static_cast<double>(xs[idx]) - target_x)) {
                --idx;
            }
            return idx;
        }

        void syncXViewBeforePlot(
            telemetry::PlotXViewState& view,
            double data_x0,
            double data_x1,
            double& out_prev_min,
            double& out_prev_max) noexcept {
            const double safe_x1 = std::max(data_x0 + 1.0, data_x1);
            if (view.auto_follow || !std::isfinite(view.x_min) || !std::isfinite(view.x_max) ||
                view.x_max <= view.x_min + 1e-6) {
                view.auto_follow = true;
                view.x_min = data_x0;
                view.x_max = safe_x1;
            }
            out_prev_min = view.x_min;
            out_prev_max = view.x_max;
        }

        void syncXViewAfterPlot(
            telemetry::PlotXViewState& view,
            double data_x0,
            double data_x1,
            double prev_min,
            double prev_max,
            bool reset_requested) noexcept {
            const double safe_x1 = std::max(data_x0 + 1.0, data_x1);
            if (reset_requested || !std::isfinite(view.x_min) || !std::isfinite(view.x_max) ||
                view.x_max <= view.x_min + 1e-6) {
                view.auto_follow = true;
                view.x_min = data_x0;
                view.x_max = safe_x1;
                return;
            }
            const double tol = std::max(1e-3, (safe_x1 - data_x0) * 1e-4);
            if (view.x_min <= data_x0 + tol && view.x_max >= safe_x1 - tol) {
                view.auto_follow = true;
                view.x_min = data_x0;
                view.x_max = safe_x1;
                return;
            }
            if (view.auto_follow &&
                (std::abs(view.x_min - prev_min) > tol || std::abs(view.x_max - prev_max) > tol)) {
                view.auto_follow = false;
            }
        }

        void drawScheduleStrip(const GuiAppContext& ctx, float dpi, float right_reserve) {
            const auto& opt = ctx.session.params().optimization;
            const int cur = ctx.stats.iteration;
            const int total = std::max(1, ctx.stats.total_iterations > 0 ? ctx.stats.total_iterations : static_cast<int>(opt.iterations));
            const bool active_or_finished =
                ctx.stats.state == app::SessionState::Training ||
                ctx.stats.state == app::SessionState::Paused ||
                ctx.stats.state == app::SessionState::Completed ||
                ctx.stats.state == app::SessionState::Stopped;
            const app::EvalMode emode = active_or_finished ? ctx.stats.eval_mode : ctx.run_options.eval_mode;

            struct RawNode {
                int iter = 0;
                std::string text;
                std::string desc;
            };
            std::vector<RawNode> raw_nodes;
            if (opt.use_exposure_correction && opt.exposure_correction_grid_start_iter >= 0) {
                raw_nodes.push_back({opt.exposure_correction_grid_start_iter,
                                     std::format("外观网格 {}", opt.exposure_correction_grid_start_iter),
                                     "双边曝光残差网格开启"});
            }
            if (opt.sb_lobes > 0) {
                raw_nodes.push_back({opt.sb_start_iter, std::format("SB 解锁 {}", opt.sb_start_iter), "Spherical Beta 镜面高光解锁"});
            }
            if (opt.gradient_loss_weight > 0.0f &&
                geosun::splat::training::kernels::GRADIENT_LOSS_START_STEP < total) {
                const int grad_step = geosun::splat::training::kernels::GRADIENT_LOSS_START_STEP;
                raw_nodes.push_back({grad_step, std::format("梯度残差 {}", grad_step), "高频梯度残差损失开启"});
            }
            raw_nodes.push_back({static_cast<int>(opt.grow_until_iter),
                                 std::format("停生长 {}", opt.grow_until_iter),
                                 "MRNF 停止新增高斯"});
            raw_nodes.push_back({static_cast<int>(opt.stop_refine),
                                 std::format("停致密 {}", opt.stop_refine),
                                 "MRNF 停止全部致密化"});
            if (emode != app::EvalMode::Off) {
                raw_nodes.push_back({total, std::format("终评 {}", total), "最终验证与收尾"});
            } else {
                raw_nodes.push_back({total, std::format("结束 {}", total), "训练收尾与导出"});
            }
            std::stable_sort(raw_nodes.begin(), raw_nodes.end(),
                             [](const RawNode& a, const RawNode& b) { return a.iter < b.iter; });

            struct Node {
                int iter = 0;
                std::string text;
                std::string desc;
                const char* status_lbl = "未到达";
                ImVec4 col;
            };
            std::vector<Node> nodes;
            nodes.reserve(raw_nodes.size());
            for (size_t i = 0; i < raw_nodes.size(); ++i) {
                const int step_it = raw_nodes[i].iter;
                ImVec4 col = theme::colors::kTextMuted;
                const char* st_lbl = "未到达";
                if (cur > 0) {
                    if (i + 1 < raw_nodes.size()) {
                        const int next_it = raw_nodes[i + 1].iter;
                        if (cur >= next_it && cur >= step_it) {
                            col = theme::colors::kSuccess;
                            st_lbl = "已完成";
                        } else if (cur >= step_it) {
                            col = theme::colors::kAccent;
                            st_lbl = "进行中";
                        }
                    } else if (cur >= step_it) {
                        col = theme::colors::kSuccess;
                        st_lbl = "已完成";
                    }
                }
                nodes.push_back({step_it, raw_nodes[i].text, raw_nodes[i].desc, st_lbl, col});
            }

            if (ctx.fonts.mono)
                ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
            else
                ImGui::PushFont(nullptr, theme::kFontSizeSmall);

            float total_w = 0.0f;
            const float sep_w = ImGui::CalcTextSize(" > ").x;
            for (size_t i = 0; i < nodes.size(); ++i) {
                total_w += ImGui::CalcTextSize(nodes[i].text.c_str()).x;
                if (i + 1 < nodes.size())
                    total_w += sep_w;
            }

            const float right_x = ImGui::GetWindowContentRegionMax().x - right_reserve - total_w;
            if (right_x > ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x + 16.0f * dpi) {
                ImGui::SameLine(right_x);
                ImGui::BeginGroup();
                ImGui::AlignTextToFramePadding();
                for (size_t i = 0; i < nodes.size(); ++i) {
                    if (i > 0) {
                        ImGui::SameLine(0.0f, 0.0f);
                        ImGui::TextColored(theme::colors::kTextMuted, " > ");
                        ImGui::SameLine(0.0f, 0.0f);
                    }
                    ImGui::TextColored(nodes[i].col, "%s", nodes[i].text.c_str());
                }
                ImGui::EndGroup();
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                    std::string tip = "训练日程节点";
                    for (const auto& nd : nodes) {
                        tip += std::format("\nIter {} · {} ({})", nd.iter, nd.desc, nd.status_lbl);
                    }
                    ImGui::SetTooltip("%s", tip.c_str());
                }
            }
            ImGui::PopFont();
        }

        void drawCurvesTab(GuiAppContext& ctx, float dpi) {
            refreshPlotCache(ctx);
            const auto& iters = ctx.plot_iters;
            const auto& evals = ctx.telemetry.eval_history;
            const auto& meta = lossChannelMeta();

            const bool active_or_finished =
                ctx.stats.state == app::SessionState::Training ||
                ctx.stats.state == app::SessionState::Paused ||
                ctx.stats.state == app::SessionState::Completed ||
                ctx.stats.state == app::SessionState::Stopped;
            const app::EvalMode emode = active_or_finished ? ctx.stats.eval_mode : ctx.run_options.eval_mode;
            const bool show_eval_card = !evals.empty() || (emode != app::EvalMode::Off);
            if (ctx.plot_expanded_card == 1 && !show_eval_card) {
                ctx.plot_expanded_card = -1;
            }

            const float avail_w = ImGui::GetContentRegionAvail().x;
            const float avail_h = std::max(72.0f * dpi, ImGui::GetContentRegionAvail().y);
            const float gap = 8.0f * dpi;
            const auto card_w = telemetry::computeCurveCardWidths(avail_w, gap, show_eval_card, ctx.plot_expanded_card);
            const auto milestones = buildPlotMilestones(ctx);

            // Snapshot previous frame's cross-chart hover sync, then collect this frame's hover target.
            const bool prev_sync_active = ctx.plot_hover_sync_active;
            const double prev_sync_iter = ctx.plot_hover_sync_iter;
            const int prev_sync_card = ctx.plot_hover_source_card;
            bool next_sync_active = false;
            double next_sync_iter = 0.0;
            int next_sync_card = -1;

            auto beginCard = [&](const char* id, float w) {
                ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::colors::kBgCanvas);
                ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 5.0f * dpi);
                ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.0f * dpi, 6.0f * dpi));
                ImGui::BeginChild(id, ImVec2(w, avail_h), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);
            };
            auto endCard = []() {
                ImGui::EndChild();
                ImGui::PopStyleVar(2);
                ImGui::PopStyleColor();
            };

            constexpr ImPlotFlags kInteractivePlotFlags =
                ImPlotFlags_NoLegend | ImPlotFlags_NoMenus | ImPlotFlags_NoMouseText;

            bool any_card_drawn = false;

            // =====================================================================
            // Card 0: Loss Breakdown (Single Y1, Multi-select / Double-click Solo, Linear/Log)
            // =====================================================================
            if (card_w[0] > 1.0f) {
                beginCard("##ChartLoss", card_w[0]);
                any_card_drawn = true;
                {
                    // Ensure at least one visible channel with data is selected.
                    int active_count = 0;
                    int solo_idx = 0;
                    for (size_t c = 0; c < telemetry::kLossChannelCount; ++c) {
                        if (ctx.plot_loss_visible[c]) {
                            ++active_count;
                            solo_idx = static_cast<int>(c);
                        }
                    }
                    if (active_count == 0) {
                        ctx.plot_loss_visible[0] = true;
                        active_count = 1;
                        solo_idx = 0;
                    }

                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                    const float small_lh = ImGui::GetTextLineHeight();
                    ImGui::PopFont();
                    const float ctrl_h = small_lh + 3.5f * dpi;
                    const float btn_sz = ctrl_h;
                    const float right_max = ImGui::GetWindowContentRegionMax().x;
                    auto& xview = ctx.plot_x_view[0];

                    // Row 1: Title + live readout (left) | Follow-reset + Log + Expand (right)
                    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(4.0f * dpi, 3.0f * dpi));
                    {
                        const float row_y = ImGui::GetCursorPosY();
                        const float txt_off = std::floor((ctrl_h - small_lh) * 0.5f + 0.5f);
                        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                        ImGui::SetCursorPosY(row_y + txt_off);
                        const std::string loss_title = ctx.telemetry.series_label.empty()
                                                           ? std::string("Loss")
                                                           : std::format("Loss · {}", ctx.telemetry.series_label);
                        ImGui::TextColored(theme::colors::kTextSecondary, "%s", loss_title.c_str());
                        ImGui::PopFont();

                        // Live readout right next to title
                        if (!iters.empty()) {
                            const size_t disp_c = (active_count == 1) ? static_cast<size_t>(solo_idx) : 0u;
                            const auto& disp_ema = ctx.plot_loss_ema[disp_c];
                            if (!disp_ema.empty() && std::isfinite(disp_ema.back())) {
                                const float lv = disp_ema.back();
                                const std::string val_s = (disp_c == 0)
                                                              ? std::format("{:.4f}", lv)
                                                              : std::format("{} {:.4f}", meta[disp_c].label, lv);
                                ImGui::SameLine(0.0f, 7.0f * dpi);
                                if (ctx.fonts.mono)
                                    ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                                else
                                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                                ImGui::SetCursorPosY(row_y + txt_off);
                                ImGui::TextColored(meta[disp_c].color, "%s", val_s.c_str());
                                ImGui::PopFont();
                            }
                        }

                        // Right-aligned controls
                        const float log_w = compactPillWidth("Log##LossLog", dpi, false);
                        const float rst_w = (!xview.auto_follow) ? (compactPillWidth("跟随##LossFollow", dpi, false) + 4.0f * dpi) : 0.0f;
                        const float right_group_w = rst_w + log_w + 4.0f * dpi + btn_sz;
                        const float rx = std::max(ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x + 6.0f * dpi,
                                                  right_max - right_group_w);
                        ImGui::SameLine(rx);
                        ImGui::SetCursorPosY(row_y);
                        if (!xview.auto_follow) {
                            if (drawCompactPillButton("跟随##LossFollow", true, theme::colors::kAccent, dpi,
                                                      "恢复自动跟随全部训练步数（也可双击图表）")) {
                                xview.auto_follow = true;
                            }
                            ImGui::SameLine(0.0f, 4.0f * dpi);
                            ImGui::SetCursorPosY(row_y);
                        }
                        if (drawCompactPillButton("Log##LossLog", ctx.plot_loss_log_scale, theme::colors::kInfo, dpi,
                                                  "切换线性 / 对数(Log10)纵轴，便于跨量级分项同屏对比")) {
                            ctx.plot_loss_log_scale = !ctx.plot_loss_log_scale;
                        }
                        ImGui::SameLine(0.0f, 4.0f * dpi);
                        ImGui::SetCursorPosY(row_y);
                        const bool is_exp = (ctx.plot_expanded_card == 0);
                        if (theme::ghostIconButton("##LossExpand",
                                                   is_exp ? theme::IconType::WinRestore : theme::IconType::WinMaximize,
                                                   is_exp ? "还原多卡视图" : "全宽展开 Loss 曲线",
                                                   is_exp, btn_sz)) {
                            ctx.plot_expanded_card = is_exp ? -1 : 0;
                        }
                    }

                    // Row 2: Dynamic channel toggle chips (only when data is available)
                    if (!iters.empty()) {
                        const float right_edge_screen = ImGui::GetWindowPos().x + right_max;
                        bool first_chip = true;
                        for (size_t c = 0; c < telemetry::kLossChannelCount; ++c) {
                            if (c > 0 && !ctx.plot_loss_has_data[c] && !ctx.plot_loss_visible[c]) {
                                continue;
                            }
                            const float cw = compactPillWidth(meta[c].chip_id, dpi, true);
                            if (!first_chip && ImGui::GetItemRectMax().x + 3.0f * dpi + cw <= right_edge_screen + 0.5f) {
                                ImGui::SameLine(0.0f, 3.0f * dpi);
                            }
                            first_chip = false;
                            const std::string tip = std::format("{}\n单击开关 · 双击独奏此项", meta[c].tip);
                            const auto act = drawChannelChip(meta[c].chip_id, ctx.plot_loss_visible[c], meta[c].color, dpi, tip.c_str());
                            if (act.double_clicked) {
                                ctx.plot_loss_visible.fill(false);
                                ctx.plot_loss_visible[c] = true;
                            } else if (act.clicked) {
                                ctx.plot_loss_visible[c] = !ctx.plot_loss_visible[c];
                                bool any_on = false;
                                for (bool v : ctx.plot_loss_visible)
                                    any_on |= v;
                                if (!any_on) {
                                    ctx.plot_loss_visible[0] = true;
                                }
                            }
                        }
                    }
                    ImGui::PopStyleVar();

                    // Recompute active count after chip clicks this frame.
                    active_count = 0;
                    solo_idx = 0;
                    for (size_t c = 0; c < telemetry::kLossChannelCount; ++c) {
                        if (ctx.plot_loss_visible[c]) {
                            ++active_count;
                            solo_idx = static_cast<int>(c);
                        }
                    }
                    if (active_count == 0) {
                        ctx.plot_loss_visible[0] = true;
                        active_count = 1;
                        solo_idx = 0;
                    }

                    if (iters.empty()) {
                        const char* msg = "开始训练后显示 Loss 分项曲线（支持滚轮缩放、拖拽平移与右键框选）";
                        const ImVec2 box = ImGui::GetContentRegionAvail();
                        const std::string disp = truncateUtf8ToWidth(msg, std::max(40.0f, box.x - 8.0f * dpi));
                        const ImVec2 sz = ImGui::CalcTextSize(disp.c_str());
                        ImGui::SetCursorPos(ImVec2(ImGui::GetCursorPosX() + std::max(0.0f, (box.x - sz.x) * 0.5f),
                                                   ImGui::GetCursorPosY() + std::max(0.0f, (box.y - sz.y) * 0.45f)));
                        ImGui::TextColored(theme::colors::kTextMuted, "%s", disp.c_str());
                    } else {
                        const size_t n = iters.size();
                        const double data_x0 = (n == 1) ? 0.0 : static_cast<double>(iters.front());
                        const double data_x1 = (n == 1) ? std::max(10.0, static_cast<double>(iters.back()) * 1.2)
                                                        : std::max(data_x0 + 1.0, static_cast<double>(iters.back()));
                        double prev_min = data_x0;
                        double prev_max = data_x1;
                        syncXViewBeforePlot(xview, data_x0, data_x1, prev_min, prev_max);

                        const bool log_mode = ctx.plot_loss_log_scale;
                        const bool solo_mode = (active_count == 1);
                        telemetry::AxisRange y_range{};
                        for (size_t c = 0; c < telemetry::kLossChannelCount; ++c) {
                            if (!ctx.plot_loss_visible[c])
                                continue;
                            if (log_mode) {
                                y_range = telemetry::mergeRanges(
                                    y_range,
                                    telemetry::computeVisibleLogRange(iters, ctx.plot_loss_ema[c], xview.x_min, xview.x_max, kLogFloor));
                                if (solo_mode) {
                                    y_range = telemetry::mergeRanges(
                                        y_range,
                                        telemetry::computeVisibleLogRange(iters, ctx.plot_loss_raw[c], xview.x_min, xview.x_max, kLogFloor));
                                }
                            } else {
                                y_range = telemetry::mergeRanges(
                                    y_range,
                                    telemetry::computeVisiblePaddedRange(iters, ctx.plot_loss_ema[c], xview.x_min, xview.x_max, 0.12, 0.001, 0.0));
                                if (solo_mode) {
                                    y_range = telemetry::mergeRanges(
                                        y_range,
                                        telemetry::computeVisiblePaddedRange(iters, ctx.plot_loss_raw[c], xview.x_min, xview.x_max, 0.06, 0.001, 0.0));
                                }
                            }
                        }
                        if (!y_range.valid) {
                            y_range = log_mode ? telemetry::AxisRange{kLogFloor, 1.0, true}
                                               : telemetry::AxisRange{0.0, 1.0, true};
                        }

                        bool reset_req = false;
                        if (ImPlot::BeginPlot("##DockLossPlot",
                                              ImVec2(-1.0f, std::max(56.0f * dpi, ImGui::GetContentRegionAvail().y)),
                                              kInteractivePlotFlags)) {
                            const double x_span = std::max(1.0, data_x1 - data_x0);
                            const double x_pad = x_span * 0.05;
                            ImPlot::SetupAxis(ImAxis_X1, nullptr, ImPlotAxisFlags_NoHighlight);
                            ImPlot::SetupAxisFormat(ImAxis_X1, telemetry::formatIterTick);
                            ImPlot::SetupAxisLinks(ImAxis_X1, &xview.x_min, &xview.x_max);
                            ImPlot::SetupAxisLimitsConstraints(ImAxis_X1, std::max(0.0, data_x0 - x_pad), data_x1 + x_pad);
                            ImPlot::SetupAxisZoomConstraints(ImAxis_X1, std::min(10.0, std::max(1.0, x_span * 0.15)), x_span * 1.15);

                            ImPlot::SetupAxis(ImAxis_Y1, nullptr, ImPlotAxisFlags_NoHighlight | ImPlotAxisFlags_Lock);
                            ImPlot::SetupAxisScale(ImAxis_Y1, log_mode ? ImPlotScale_Log10 : ImPlotScale_Linear);
                            ImPlot::SetupAxisFormat(ImAxis_Y1, telemetry::formatCompactValueTick);
                            ImPlot::SetupAxisLimits(ImAxis_Y1, y_range.min_val, y_range.max_val, ImPlotCond_Always);
                            ImPlot::SetupFinish();

                            ImDrawList* dl = ImPlot::GetPlotDrawList();
                            ImPlot::PushPlotClipRect();
                            {
                                drawPlotMilestones(dl, milestones, dpi);
                                const double min_y_draw = log_mode ? kLogFloor : -std::numeric_limits<double>::infinity();

                                if (solo_mode) {
                                    const size_t c = static_cast<size_t>(solo_idx);
                                    drawPlotShadedArea(dl, iters, ctx.plot_loss_ema[c], y_range.min_val, meta[c].color, 0.10f, false, ImAxis_Y1, min_y_draw);
                                    drawPlotPolylineAA(dl, iters, ctx.plot_loss_raw[c],
                                                       ImVec4(meta[c].color.x, meta[c].color.y, meta[c].color.z, 0.24f),
                                                       1.0f * dpi, ImAxis_Y1, min_y_draw);
                                    drawPlotPolylineAA(dl, iters, ctx.plot_loss_ema[c], meta[c].color, 1.85f * dpi, ImAxis_Y1, min_y_draw);
                                } else {
                                    // Draw sub-terms first, then Total on top so Total stays crisp.
                                    for (size_t c = telemetry::kLossChannelCount; c-- > 0;) {
                                        if (!ctx.plot_loss_visible[c])
                                            continue;
                                        const float thick = (c == 0) ? (2.0f * dpi) : (1.55f * dpi);
                                        const float alpha = (c == 0) ? 1.0f : 0.90f;
                                        drawPlotPolylineAA(dl, iters, ctx.plot_loss_ema[c],
                                                           ImVec4(meta[c].color.x, meta[c].color.y, meta[c].color.z, alpha),
                                                           thick, ImAxis_Y1, min_y_draw);
                                    }
                                }

                                if ((ImPlot::IsPlotHovered() || ImPlot::IsAxisHovered(ImAxis_X1)) &&
                                    ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                                    reset_req = true;
                                }

                                if (ImPlot::IsPlotHovered() && n > 0) {
                                    const ImPlotPoint mp = ImPlot::GetPlotMousePos(ImAxis_X1, ImAxis_Y1);
                                    const size_t idx = nearestIndex(iters, mp.x);
                                    next_sync_active = true;
                                    next_sync_iter = static_cast<double>(iters[idx]);
                                    next_sync_card = 0;

                                    drawPlotVerticalHairline(dl, iters[idx], IM_COL32(255, 255, 255, 48));
                                    for (size_t c = 0; c < telemetry::kLossChannelCount; ++c) {
                                        if (!ctx.plot_loss_visible[c])
                                            continue;
                                        const float yv = ctx.plot_loss_ema[c][idx];
                                        if (std::isfinite(yv) && (!log_mode || static_cast<double>(yv) >= min_y_draw)) {
                                            drawPlotDot(dl, iters[idx], yv, meta[c].color, dpi);
                                        }
                                    }

                                    const float tot_raw = ctx.plot_loss_raw[0][idx];
                                    const float tot_ema = ctx.plot_loss_ema[0][idx];
                                    float pos_sum = 0.0f;
                                    for (size_t c = 1; c < telemetry::kLossChannelCount; ++c) {
                                        const float rv = ctx.plot_loss_raw[c][idx];
                                        if (std::isfinite(rv) && rv > 0.0f)
                                            pos_sum += rv;
                                    }
                                    const float cvar = (idx < ctx.plot_color_var_raw.size()) ? ctx.plot_color_var_raw[idx] : 0.0f;
                                    const float oreg = (idx < ctx.plot_other_reg_raw.size()) ? ctx.plot_other_reg_raw[idx] : 0.0f;
                                    if (std::isfinite(cvar) && cvar > 0.0f)
                                        pos_sum += cvar;
                                    if (std::isfinite(oreg) && oreg > 0.0f)
                                        pos_sum += oreg;
                                    const float pct_denom = std::max(tot_raw, pos_sum);
                                    const bool show_pct = (pct_denom > 1e-6f);

                                    std::string tip = std::format("步数 {}\nTotal {:.5f} (EMA {:.5f})",
                                                                  theme::formatCount(static_cast<int64_t>(std::llround(iters[idx]))),
                                                                  tot_raw, tot_ema);
                                    for (size_t c = 1; c < telemetry::kLossChannelCount; ++c) {
                                        if (!ctx.plot_loss_has_data[c] && !ctx.plot_loss_visible[c])
                                            continue;
                                        const float rv = ctx.plot_loss_raw[c][idx];
                                        const float ev = ctx.plot_loss_ema[c][idx];
                                        if (std::abs(rv) <= 1e-6f && std::abs(ev) <= 1e-6f && !ctx.plot_loss_visible[c])
                                            continue;
                                        if (show_pct && rv >= 0.0f) {
                                            const float pct = std::clamp(rv / pct_denom * 100.0f, 0.0f, 100.0f);
                                            tip += std::format("\n{} {:.5f} ({:.1f}%)", meta[c].label, rv, pct);
                                        } else {
                                            tip += std::format("\n{} {:.5f}", meta[c].label, rv);
                                        }
                                    }
                                    if (std::abs(cvar) > 1e-6f || std::abs(oreg) > 1e-6f) {
                                        tip += std::format("\n颜色方差 {:.5f} · 其他正则 {:.5f}", cvar, oreg);
                                    }
                                    ImGui::SetTooltip("%s", tip.c_str());
                                } else if (prev_sync_active && prev_sync_card != 0 && n > 0) {
                                    const size_t idx = nearestIndex(iters, prev_sync_iter);
                                    drawPlotVerticalHairline(dl, prev_sync_iter, IM_COL32(255, 255, 255, 34));
                                    for (size_t c = 0; c < telemetry::kLossChannelCount; ++c) {
                                        if (!ctx.plot_loss_visible[c])
                                            continue;
                                        const float yv = ctx.plot_loss_ema[c][idx];
                                        if (std::isfinite(yv) && (!log_mode || static_cast<double>(yv) >= min_y_draw)) {
                                            drawPlotDot(dl, iters[idx], yv, meta[c].color, dpi);
                                        }
                                    }
                                }
                            }
                            ImPlot::PopPlotClipRect();
                            ImPlot::EndPlot();
                        }
                        syncXViewAfterPlot(xview, data_x0, data_x1, prev_min, prev_max, reset_req);
                    }
                }
                endCard();
            }

            // =====================================================================
            // Card 1: Eval History (Dynamic Visual + Geometry metrics: PSNR / SSIM / Depth / Normal / FLIP / LPIPS)
            // =====================================================================
            if (show_eval_card && card_w[1] > 1.0f) {
                if (any_card_drawn)
                    ImGui::SameLine(0.0f, gap);
                beginCard("##ChartEval", card_w[1]);
                any_card_drawn = true;
                {
                    const auto avail_metrics = telemetry::collectAvailableEvalMetrics(evals, ctx.stats.last_eval);
                    int sel_pos = 0;
                    for (size_t i = 0; i < avail_metrics.size(); ++i) {
                        if (static_cast<int>(avail_metrics[i]) == ctx.plot_eval_metric) {
                            sel_pos = static_cast<int>(i);
                            break;
                        }
                    }
                    ctx.plot_eval_metric = static_cast<int>(avail_metrics[static_cast<size_t>(sel_pos)]);
                    const auto cur_metric = avail_metrics[static_cast<size_t>(sel_pos)];

                    auto metricName = [](telemetry::EvalPlotMetric m) -> const char* {
                        switch (m) {
                        case telemetry::EvalPlotMetric::Psnr: return "PSNR";
                        case telemetry::EvalPlotMetric::Ssim: return "SSIM";
                        case telemetry::EvalPlotMetric::DepthAbsRel: return "深度";
                        case telemetry::EvalPlotMetric::NormalDeg: return "法线";
                        case telemetry::EvalPlotMetric::Flip: return "FLIP";
                        case telemetry::EvalPlotMetric::Lpips: return "LPIPS";
                        default: return "PSNR";
                        }
                    };
                    auto metricColor = [](telemetry::EvalPlotMetric m) -> ImVec4 {
                        switch (m) {
                        case telemetry::EvalPlotMetric::Psnr: return theme::colors::kInfo;
                        case telemetry::EvalPlotMetric::Ssim: return theme::colors::kSuccess;
                        case telemetry::EvalPlotMetric::DepthAbsRel: return theme::colors::kAccent;
                        case telemetry::EvalPlotMetric::NormalDeg: return ImVec4(0.95f, 0.52f, 0.42f, 1.0f);
                        case telemetry::EvalPlotMetric::Flip: return theme::colors::kWarning;
                        case telemetry::EvalPlotMetric::Lpips: return theme::colors::kSeriesViolet;
                        default: return theme::colors::kInfo;
                        }
                    };
                    const ImVec4 metric_col = metricColor(cur_metric);
                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                    const float small_lh = ImGui::GetTextLineHeight();
                    ImGui::PopFont();
                    const float ctrl_h = small_lh + 3.5f * dpi;
                    const float btn_sz = ctrl_h;
                    const float right_max = ImGui::GetWindowContentRegionMax().x;
                    auto& xview = ctx.plot_x_view[1];

                    // Row 1: Title + latest value + Follow reset + Expand
                    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(4.0f * dpi, 3.0f * dpi));
                    {
                        const float row_y = ImGui::GetCursorPosY();
                        const float txt_off = std::floor((ctrl_h - small_lh) * 0.5f + 0.5f);
                        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                        ImGui::SetCursorPosY(row_y + txt_off);
                        ImGui::TextColored(theme::colors::kTextSecondary, "验证集 Eval");
                        ImGui::PopFont();

                        std::string ev_s;
                        if (ctx.stats.last_eval.has_value()) {
                            const auto& le = *ctx.stats.last_eval;
                            switch (cur_metric) {
                            case telemetry::EvalPlotMetric::Psnr:
                                ev_s = std::format("{:.2f} dB", le.psnr);
                                break;
                            case telemetry::EvalPlotMetric::Ssim:
                                ev_s = std::format("{:.4f}", le.ssim);
                                break;
                            case telemetry::EvalPlotMetric::DepthAbsRel:
                                if (le.depth_absrel.has_value())
                                    ev_s = std::format("{:.4f}", *le.depth_absrel);
                                break;
                            case telemetry::EvalPlotMetric::NormalDeg:
                                if (le.normal_angle_deg.has_value())
                                    ev_s = std::format("{:.1f}°", *le.normal_angle_deg);
                                break;
                            case telemetry::EvalPlotMetric::Flip:
                                if (le.flip.has_value())
                                    ev_s = std::format("{:.4f}", *le.flip);
                                break;
                            case telemetry::EvalPlotMetric::Lpips:
                                if (le.lpips.has_value())
                                    ev_s = std::format("{:.4f}", *le.lpips);
                                break;
                            default:
                                break;
                            }
                        }

                        float ev_w = 0.0f;
                        if (!ev_s.empty()) {
                            if (ctx.fonts.mono)
                                ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                            else
                                ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                            ev_w = ImGui::CalcTextSize(ev_s.c_str()).x + 6.0f * dpi;
                            ImGui::PopFont();
                        }
                        const float rst_w = (!xview.auto_follow) ? (compactPillWidth("跟随##EvalFollow", dpi, false) + 4.0f * dpi) : 0.0f;
                        const float right_group_w = ev_w + rst_w + btn_sz;
                        const float rx = std::max(ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x + 6.0f * dpi,
                                                  right_max - right_group_w);
                        ImGui::SameLine(rx);
                        if (!ev_s.empty()) {
                            if (ctx.fonts.mono)
                                ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                            else
                                ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                            ImGui::SetCursorPosY(row_y + txt_off);
                            ImGui::TextColored(metric_col, "%s", ev_s.c_str());
                            ImGui::PopFont();
                            ImGui::SameLine(0.0f, 6.0f * dpi);
                        }
                        ImGui::SetCursorPosY(row_y);
                        if (!xview.auto_follow) {
                            if (drawCompactPillButton("跟随##EvalFollow", true, metric_col, dpi,
                                                      "恢复自动跟随全部评估步数（也可双击图表）")) {
                                xview.auto_follow = true;
                            }
                            ImGui::SameLine(0.0f, 4.0f * dpi);
                            ImGui::SetCursorPosY(row_y);
                        }
                        const bool is_exp = (ctx.plot_expanded_card == 1);
                        if (theme::ghostIconButton("##EvalExpand",
                                                   is_exp ? theme::IconType::WinRestore : theme::IconType::WinMaximize,
                                                   is_exp ? "还原多卡视图" : "全宽展开 Eval 曲线",
                                                   is_exp, btn_sz)) {
                            ctx.plot_expanded_card = is_exp ? -1 : 1;
                        }
                    }

                    // Row 2: Dynamic metric selector (single segmented bar when wide enough, wrapping pills on narrow cards)
                    {
                        std::array<const char*, 6> lbls{};
                        const int cnt = static_cast<int>(std::min<size_t>(avail_metrics.size(), 6));
                        for (int i = 0; i < cnt; ++i)
                            lbls[static_cast<size_t>(i)] = metricName(avail_metrics[static_cast<size_t>(i)]);
                        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                        const float seg_h = ImGui::GetTextLineHeight() + 5.0f * dpi;
                        const float avail_seg_w = ImGui::GetContentRegionAvail().x;
                        const float nat_seg_w = theme::segmentedToggleWidth(lbls.data(), cnt, seg_h);
                        if (nat_seg_w <= avail_seg_w + 4.0f * dpi) {
                            if (theme::segmentedToggle("##EvalMetricSeg", lbls.data(), cnt, &sel_pos,
                                                       seg_h, nullptr, nullptr, avail_seg_w)) {
                                ctx.plot_eval_metric = static_cast<int>(avail_metrics[static_cast<size_t>(sel_pos)]);
                            }
                            ImGui::PopFont();
                        } else {
                            ImGui::PopFont();
                            const float right_edge_screen = ImGui::GetWindowPos().x + right_max;
                            for (int i = 0; i < cnt; ++i) {
                                const auto m = avail_metrics[static_cast<size_t>(i)];
                                const std::string pill_lbl = std::format("{}##em{}", metricName(m), i);
                                const float pw = compactPillWidth(pill_lbl.c_str(), dpi, false);
                                if (i > 0 && ImGui::GetItemRectMax().x + 3.0f * dpi + pw <= right_edge_screen + 0.5f) {
                                    ImGui::SameLine(0.0f, 3.0f * dpi);
                                }
                                if (drawCompactPillButton(pill_lbl.c_str(), i == sel_pos, metricColor(m), dpi)) {
                                    sel_pos = i;
                                    ctx.plot_eval_metric = static_cast<int>(m);
                                }
                            }
                        }
                    }
                    ImGui::PopStyleVar();

                    const auto final_metric = static_cast<telemetry::EvalPlotMetric>(ctx.plot_eval_metric);
                    const ImVec4 final_col = metricColor(final_metric);

                    if (evals.empty()) {
                        const int eval_iv = active_or_finished ? ctx.stats.eval_interval : ctx.run_options.eval_interval;
                        const std::string msg =
                            (emode == app::EvalMode::FinalOnly || eval_iv <= 0)
                                ? "将在训练结束时记录最终 Eval 指标"
                                : std::format("每 {} 步与结束时记录 Eval 趋势", theme::formatCount(eval_iv));
                        const ImVec2 box = ImGui::GetContentRegionAvail();
                        const std::string disp = truncateUtf8ToWidth(msg, std::max(40.0f, box.x - 8.0f * dpi));
                        const ImVec2 sz = ImGui::CalcTextSize(disp.c_str());
                        ImGui::SetCursorPos(ImVec2(ImGui::GetCursorPosX() + std::max(0.0f, (box.x - sz.x) * 0.5f),
                                                   ImGui::GetCursorPosY() + std::max(0.0f, (box.y - sz.y) * 0.45f)));
                        ImGui::TextColored(theme::colors::kTextMuted, "%s", disp.c_str());
                    } else {
                        std::vector<float> ex, ey;
                        std::vector<size_t> orig_idx;
                        ex.reserve(evals.size());
                        ey.reserve(evals.size());
                        orig_idx.reserve(evals.size());
                        for (size_t i = 0; i < evals.size(); ++i) {
                            const auto& pt = evals[i];
                            float val = 0.0f;
                            bool ok = false;
                            switch (final_metric) {
                            case telemetry::EvalPlotMetric::Psnr:
                                val = pt.psnr;
                                ok = std::isfinite(val);
                                break;
                            case telemetry::EvalPlotMetric::Ssim:
                                val = pt.ssim;
                                ok = std::isfinite(val);
                                break;
                            case telemetry::EvalPlotMetric::DepthAbsRel:
                                ok = pt.depth_absrel.has_value() && std::isfinite(*pt.depth_absrel);
                                if (ok)
                                    val = *pt.depth_absrel;
                                break;
                            case telemetry::EvalPlotMetric::NormalDeg:
                                ok = pt.normal_angle_deg.has_value() && std::isfinite(*pt.normal_angle_deg);
                                if (ok)
                                    val = *pt.normal_angle_deg;
                                break;
                            case telemetry::EvalPlotMetric::Flip:
                                ok = pt.flip.has_value() && std::isfinite(*pt.flip);
                                if (ok)
                                    val = *pt.flip;
                                break;
                            case telemetry::EvalPlotMetric::Lpips:
                                ok = pt.lpips.has_value() && std::isfinite(*pt.lpips);
                                if (ok)
                                    val = *pt.lpips;
                                break;
                            default:
                                break;
                            }
                            if (ok) {
                                ex.push_back(static_cast<float>(pt.iter));
                                ey.push_back(val);
                                orig_idx.push_back(i);
                            }
                        }

                        const double total_it = static_cast<double>(
                            std::max(1, ctx.stats.total_iterations > 0
                                            ? ctx.stats.total_iterations
                                            : static_cast<int>(ctx.session.params().optimization.iterations)));
                        double data_x0 = 0.0;
                        double data_x1 = total_it;
                        if (ex.size() >= 2) {
                            data_x0 = static_cast<double>(ex.front());
                            data_x1 = std::max(data_x0 + 1.0, static_cast<double>(ex.back()));
                            const double xpad = std::max(100.0, (data_x1 - data_x0) * 0.06);
                            data_x0 = std::max(0.0, data_x0 - xpad);
                            data_x1 += xpad;
                        } else if (ex.size() == 1) {
                            data_x0 = 0.0;
                            data_x1 = std::max(total_it, static_cast<double>(ex[0]) * 1.25);
                        }

                        double prev_min = data_x0;
                        double prev_max = data_x1;
                        syncXViewBeforePlot(xview, data_x0, data_x1, prev_min, prev_max);

                        const double min_half =
                            (final_metric == telemetry::EvalPlotMetric::Psnr)      ? 1.2
                            : (final_metric == telemetry::EvalPlotMetric::NormalDeg) ? 1.5
                                                                                    : 0.02;
                        const std::optional<double> clamp_lo =
                            (final_metric == telemetry::EvalPlotMetric::Psnr) ? std::nullopt : std::optional<double>(0.0);
                        auto y_range = telemetry::computeVisiblePaddedRange(
                            ex, ey, xview.x_min, xview.x_max, 0.14, min_half, clamp_lo);
                        if (!y_range.valid) {
                            y_range = (final_metric == telemetry::EvalPlotMetric::Psnr)      ? telemetry::AxisRange{15.0, 35.0, true}
                                      : (final_metric == telemetry::EvalPlotMetric::NormalDeg) ? telemetry::AxisRange{0.0, 30.0, true}
                                                                                              : telemetry::AxisRange{0.0, 1.0, true};
                        }

                        bool reset_req = false;
                        if (ImPlot::BeginPlot("##DockEvalPlot",
                                              ImVec2(-1.0f, std::max(56.0f * dpi, ImGui::GetContentRegionAvail().y)),
                                              kInteractivePlotFlags)) {
                            const double x_span = std::max(1.0, data_x1 - data_x0);
                            const double x_pad = x_span * 0.06;
                            ImPlot::SetupAxis(ImAxis_X1, nullptr, ImPlotAxisFlags_NoHighlight);
                            ImPlot::SetupAxisFormat(ImAxis_X1, telemetry::formatIterTick);
                            ImPlot::SetupAxisLinks(ImAxis_X1, &xview.x_min, &xview.x_max);
                            ImPlot::SetupAxisLimitsConstraints(ImAxis_X1, std::max(0.0, data_x0 - x_pad), data_x1 + x_pad);
                            ImPlot::SetupAxisZoomConstraints(ImAxis_X1, std::min(100.0, std::max(10.0, x_span * 0.15)), x_span * 1.2);

                            ImPlot::SetupAxis(ImAxis_Y1, nullptr, ImPlotAxisFlags_NoHighlight | ImPlotAxisFlags_Lock);
                            if (final_metric == telemetry::EvalPlotMetric::NormalDeg)
                                ImPlot::SetupAxisFormat(ImAxis_Y1, "%.1f°");
                            else
                                ImPlot::SetupAxisFormat(ImAxis_Y1, telemetry::formatCompactValueTick);
                            ImPlot::SetupAxisLimits(ImAxis_Y1, y_range.min_val, y_range.max_val, ImPlotCond_Always);
                            ImPlot::SetupFinish();

                            ImDrawList* dl = ImPlot::GetPlotDrawList();
                            ImPlot::PushPlotClipRect();
                            drawPlotMilestones(dl, milestones, dpi);
                            if (!ex.empty()) {
                                if (ex.size() == 1) {
                                    drawPlotHLineDashed(dl, ey[0], ImVec4(final_col.x, final_col.y, final_col.z, 0.45f), 1.0f, dpi);
                                    const ImVec2 pt = ImPlot::PlotToPixels(ex[0], ey[0], ImAxis_X1, ImAxis_Y1);
                                    dl->AddCircleFilled(pt, 7.0f * dpi, ImGui::ColorConvertFloat4ToU32(ImVec4(final_col.x, final_col.y, final_col.z, 0.22f)), 20);
                                    dl->AddCircleFilled(pt, 4.0f * dpi, ImGui::ColorConvertFloat4ToU32(final_col), 20);
                                    dl->AddCircle(pt, 4.0f * dpi, IM_COL32(13, 15, 17, 230), 20, 1.2f);
                                    std::string lbl;
                                    if (final_metric == telemetry::EvalPlotMetric::Psnr)
                                        lbl = std::format("{:.2f} dB", ey[0]);
                                    else if (final_metric == telemetry::EvalPlotMetric::NormalDeg)
                                        lbl = std::format("{:.1f}°", ey[0]);
                                    else
                                        lbl = std::format("{:.4f}", ey[0]);
                                    if (ctx.fonts.mono)
                                        ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                                    else
                                        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                                    const ImVec2 lsz = ImGui::CalcTextSize(lbl.c_str());
                                    const ImVec2 pmax(ImPlot::GetPlotPos().x + ImPlot::GetPlotSize().x,
                                                      ImPlot::GetPlotPos().y + ImPlot::GetPlotSize().y);
                                    const float tx = (pt.x + 10.0f * dpi + lsz.x < pmax.x) ? (pt.x + 10.0f * dpi) : (pt.x - lsz.x - 10.0f * dpi);
                                    const float ty = std::clamp(pt.y - lsz.y * 0.5f, ImPlot::GetPlotPos().y + 4.0f * dpi, pmax.y - lsz.y - 4.0f * dpi);
                                    dl->AddText(ImVec2(tx, ty), ImGui::ColorConvertFloat4ToU32(final_col), lbl.c_str());
                                    ImGui::PopFont();
                                } else {
                                    drawPlotShadedArea(dl, ex, ey, y_range.min_val, final_col, 0.08f);
                                    drawPlotPolylineAA(dl, ex, ey, final_col, 2.0f * dpi);
                                    for (size_t i = 0; i < ex.size(); ++i) {
                                        const ImVec2 pt = ImPlot::PlotToPixels(ex[i], ey[i], ImAxis_X1, ImAxis_Y1);
                                        dl->AddCircleFilled(pt, 3.6f * dpi, ImGui::ColorConvertFloat4ToU32(final_col), 16);
                                        dl->AddCircle(pt, 3.6f * dpi, IM_COL32(13, 15, 17, 230), 16, 1.1f);
                                    }
                                }

                                if ((ImPlot::IsPlotHovered() || ImPlot::IsAxisHovered(ImAxis_X1)) &&
                                    ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                                    reset_req = true;
                                }

                                if (ImPlot::IsPlotHovered()) {
                                    const ImPlotPoint mp = ImPlot::GetPlotMousePos(ImAxis_X1, ImAxis_Y1);
                                    const size_t best_k = nearestIndex(ex, mp.x);
                                    next_sync_active = true;
                                    next_sync_iter = static_cast<double>(ex[best_k]);
                                    next_sync_card = 1;

                                    drawPlotCrosshairAndDot(dl, ex[best_k], ey[best_k], final_col, dpi);
                                    const auto& pt = evals[orig_idx[best_k]];
                                    std::string tip = std::format("Iter {}\nPSNR {:.2f} dB · SSIM {:.4f}",
                                                                  theme::formatCount(pt.iter), pt.psnr, pt.ssim);
                                    if (pt.depth_absrel.has_value() || pt.normal_angle_deg.has_value()) {
                                        tip += "\n";
                                        if (pt.depth_absrel.has_value())
                                            tip += std::format("Depth AbsRel {:.4f}", *pt.depth_absrel);
                                        if (pt.depth_absrel.has_value() && pt.normal_angle_deg.has_value())
                                            tip += " · ";
                                        if (pt.normal_angle_deg.has_value())
                                            tip += std::format("Normal {:.1f}°", *pt.normal_angle_deg);
                                    }
                                    if (pt.flip.has_value() || pt.lpips.has_value()) {
                                        tip += "\n";
                                        if (pt.flip.has_value())
                                            tip += std::format("FLIP {:.4f}", *pt.flip);
                                        if (pt.flip.has_value() && pt.lpips.has_value())
                                            tip += " · ";
                                        if (pt.lpips.has_value())
                                            tip += std::format("LPIPS {:.4f}", *pt.lpips);
                                    }
                                    if (pt.solid255_alpha_lt05_frac.has_value()) {
                                        tip += std::format("\n实心孔洞率(α<0.5) {:.2f}%", *pt.solid255_alpha_lt05_frac * 100.0f);
                                    }
                                    if (pt.num_gaussians > 0)
                                        tip += std::format("\n高斯数量 {}", theme::formatCount(pt.num_gaussians));
                                    ImGui::SetTooltip("%s", tip.c_str());
                                } else if (prev_sync_active && prev_sync_card != 1) {
                                    drawPlotVerticalHairline(dl, prev_sync_iter, IM_COL32(255, 255, 255, 34));
                                }
                            }
                            ImPlot::PopPlotClipRect();
                            ImPlot::EndPlot();
                        }
                        syncXViewAfterPlot(xview, data_x0, data_x1, prev_min, prev_max, reset_req);
                    }
                }
                endCard();
            }

            // =====================================================================
            // Card 2: Active Splats Growth (MRNF)
            // =====================================================================
            if (card_w[2] > 1.0f) {
                if (any_card_drawn)
                    ImGui::SameLine(0.0f, gap);
                beginCard("##ChartSplats", card_w[2]);
                any_card_drawn = true;
                {
                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                    const float small_lh = ImGui::GetTextLineHeight();
                    ImGui::PopFont();
                    const float ctrl_h = small_lh + 3.5f * dpi;
                    const float btn_sz = ctrl_h;
                    const float right_max = ImGui::GetWindowContentRegionMax().x;
                    auto& xview = ctx.plot_x_view[2];

                    const double cur_m = static_cast<double>(ctx.stats.splat_count) * 1.0e-6;
                    const double cap_m = static_cast<double>(ctx.session.params().optimization.max_cap) * 1.0e-6;
                    const int cap_pct = (cap_m > 1e-6) ? static_cast<int>(std::lround(std::clamp(cur_m / cap_m, 0.0, 9.99) * 100.0)) : 0;
                    const std::string sp_full = (cap_m > 1e-6)
                                                    ? std::format("{:.2f}M / {:.2f}M ({}%)", cur_m, cap_m, cap_pct)
                                                    : std::format("{:.2f}M", cur_m);
                    const std::string sp_mid = (cap_m > 1e-6)
                                                   ? std::format("{:.2f}/{:.1f}M", cur_m, cap_m)
                                                   : std::format("{:.2f}M", cur_m);
                    const std::string sp_short = std::format("{:.2f}M", cur_m);

                    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(4.0f * dpi, 3.0f * dpi));
                    {
                        const float row_y = ImGui::GetCursorPosY();
                        const float start_x = ImGui::GetCursorPosX();
                        const float txt_off = std::floor((ctrl_h - small_lh) * 0.5f + 0.5f);
                        const float rst_w = (!xview.auto_follow) ? (compactPillWidth("跟随##SplatFollow", dpi, false) + 4.0f * dpi) : 0.0f;
                        const float actions_w = rst_w + btn_sz;

                        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                        const float long_title_w = ImGui::CalcTextSize("活跃高斯 (MRNF)").x;
                        const float short_title_w = ImGui::CalcTextSize("活跃高斯").x;
                        ImGui::PopFont();

                        if (ctx.fonts.mono)
                            ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                        else
                            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                        const float w_full = ImGui::CalcTextSize(sp_full.c_str()).x;
                        const float w_mid = ImGui::CalcTextSize(sp_mid.c_str()).x;
                        const float w_short = ImGui::CalcTextSize(sp_short.c_str()).x;
                        ImGui::PopFont();

                        const float avail_line = std::max(0.0f, right_max - start_x);
                        const float pad_gap = 12.0f * dpi;
                        const char* title_str = "活跃高斯";
                        const std::string* sp_disp = nullptr;
                        float sp_w = 0.0f;

                        if (long_title_w + w_full + actions_w + pad_gap <= avail_line) {
                            title_str = "活跃高斯 (MRNF)";
                            sp_disp = &sp_full;
                            sp_w = w_full;
                        } else if (short_title_w + w_full + actions_w + pad_gap <= avail_line) {
                            sp_disp = &sp_full;
                            sp_w = w_full;
                        } else if (short_title_w + w_mid + actions_w + pad_gap <= avail_line) {
                            sp_disp = &sp_mid;
                            sp_w = w_mid;
                        } else if (short_title_w + w_short + actions_w + pad_gap <= avail_line) {
                            sp_disp = &sp_short;
                            sp_w = w_short;
                        }

                        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                        ImGui::SetCursorPosY(row_y + txt_off);
                        const std::string splat_title = ctx.telemetry.series_label.empty()
                                                            ? std::string(title_str)
                                                            : std::format("{} · {}", title_str, ctx.telemetry.series_label);
                        ImGui::TextColored(theme::colors::kTextSecondary, "%s", splat_title.c_str());
                        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                            ImGui::SetTooltip("活跃高斯 (MRNF): %s", sp_full.c_str());
                        }
                        ImGui::PopFont();

                        const float right_group_w = (sp_disp ? (sp_w + 6.0f * dpi) : 0.0f) + actions_w;
                        const float rx = std::max(start_x, right_max - right_group_w);
                        ImGui::SameLine(rx);
                        if (sp_disp) {
                            if (ctx.fonts.mono)
                                ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                            else
                                ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                            ImGui::SetCursorPosY(row_y + txt_off);
                            ImGui::TextColored(theme::colors::kSuccess, "%s", sp_disp->c_str());
                            if (sp_disp != &sp_full && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                                ImGui::SetTooltip("%s", sp_full.c_str());
                            }
                            ImGui::PopFont();
                            ImGui::SameLine(0.0f, 6.0f * dpi);
                        }
                        ImGui::SetCursorPosY(row_y);
                        if (!xview.auto_follow) {
                            if (drawCompactPillButton("跟随##SplatFollow", true, theme::colors::kSuccess, dpi,
                                                      "恢复自动跟随全部训练步数（也可双击图表）")) {
                                xview.auto_follow = true;
                            }
                            ImGui::SameLine(0.0f, 4.0f * dpi);
                            ImGui::SetCursorPosY(row_y);
                        }
                        const bool is_exp = (ctx.plot_expanded_card == 2);
                        if (theme::ghostIconButton("##SplatExpand",
                                                   is_exp ? theme::IconType::WinRestore : theme::IconType::WinMaximize,
                                                   is_exp ? "还原多卡视图" : "全宽展开活跃高斯曲线",
                                                   is_exp, btn_sz)) {
                            ctx.plot_expanded_card = is_exp ? -1 : 2;
                        }
                    }
                    ImGui::PopStyleVar();

                    std::vector<float> fallback_it, fallback_m;
                    const std::vector<float>* sx_ptr = &ctx.plot_iters;
                    const std::vector<float>* sy_ptr = &ctx.plot_splats_millions;
                    if ((sx_ptr->empty() || !telemetry::hasMeaningfulData(*sy_ptr, 1e-7f)) && !evals.empty()) {
                        for (const auto& pt : evals) {
                            if (pt.num_gaussians > 0) {
                                fallback_it.push_back(static_cast<float>(pt.iter));
                                fallback_m.push_back(static_cast<float>(pt.num_gaussians) * 1.0e-6f);
                            }
                        }
                        sx_ptr = &fallback_it;
                        sy_ptr = &fallback_m;
                    }
                    const auto& sx = *sx_ptr;
                    const auto& sy = *sy_ptr;

                    if (sx.empty() || sy.size() != sx.size()) {
                        const char* msg = "开始训练后显示高斯基元增长曲线";
                        const ImVec2 box = ImGui::GetContentRegionAvail();
                        const std::string disp = truncateUtf8ToWidth(msg, std::max(40.0f, box.x - 8.0f * dpi));
                        const ImVec2 sz = ImGui::CalcTextSize(disp.c_str());
                        ImGui::SetCursorPos(ImVec2(ImGui::GetCursorPosX() + std::max(0.0f, (box.x - sz.x) * 0.5f),
                                                   ImGui::GetCursorPosY() + std::max(0.0f, (box.y - sz.y) * 0.45f)));
                        ImGui::TextColored(theme::colors::kTextMuted, "%s", disp.c_str());
                    } else {
                        const size_t n = sx.size();
                        const double data_x0 = (n == 1) ? 0.0 : static_cast<double>(sx.front());
                        const double data_x1 = (n == 1) ? std::max(10.0, static_cast<double>(sx.back()) * 1.2)
                                                        : std::max(data_x0 + 1.0, static_cast<double>(sx.back()));
                        double prev_min = data_x0;
                        double prev_max = data_x1;
                        syncXViewBeforePlot(xview, data_x0, data_x1, prev_min, prev_max);

                        bool show_cap_line = false;
                        auto y_range = telemetry::computeVisibleMrnfRange(sx, sy, xview.x_min, xview.x_max, cap_m, show_cap_line);
                        if (!y_range.valid)
                            y_range = telemetry::AxisRange{0.0, std::max(0.5, cap_m), true};

                        bool reset_req = false;
                        if (ImPlot::BeginPlot("##DockSplatPlot",
                                              ImVec2(-1.0f, std::max(56.0f * dpi, ImGui::GetContentRegionAvail().y)),
                                              kInteractivePlotFlags)) {
                            const double x_span = std::max(1.0, data_x1 - data_x0);
                            const double x_pad = x_span * 0.05;
                            ImPlot::SetupAxis(ImAxis_X1, nullptr, ImPlotAxisFlags_NoHighlight);
                            ImPlot::SetupAxisFormat(ImAxis_X1, telemetry::formatIterTick);
                            ImPlot::SetupAxisLinks(ImAxis_X1, &xview.x_min, &xview.x_max);
                            ImPlot::SetupAxisLimitsConstraints(ImAxis_X1, std::max(0.0, data_x0 - x_pad), data_x1 + x_pad);
                            ImPlot::SetupAxisZoomConstraints(ImAxis_X1, std::min(10.0, std::max(1.0, x_span * 0.15)), x_span * 1.15);

                            ImPlot::SetupAxis(ImAxis_Y1, nullptr, ImPlotAxisFlags_NoHighlight | ImPlotAxisFlags_Lock);
                            ImPlot::SetupAxisFormat(ImAxis_Y1, "%.2fM");
                            ImPlot::SetupAxisLimits(ImAxis_Y1, y_range.min_val, y_range.max_val, ImPlotCond_Always);
                            ImPlot::SetupFinish();

                            ImDrawList* dl = ImPlot::GetPlotDrawList();
                            ImPlot::PushPlotClipRect();
                            {
                                drawPlotMilestones(dl, milestones, dpi);
                                drawPlotShadedArea(dl, sx, sy, y_range.min_val, theme::colors::kSuccess, 0.10f, true);
                                if (show_cap_line) {
                                    drawPlotHLineDashed(dl, cap_m, ImVec4(1.0f, 1.0f, 1.0f, 0.25f), 1.0f, dpi);
                                    const float cap_py = ImPlot::PlotToPixels(xview.x_min, cap_m, ImAxis_X1, ImAxis_Y1).y;
                                    const std::string cap_lbl = std::format("上限 {:.2f}M", cap_m);
                                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                                    const ImVec2 lsz = ImGui::CalcTextSize(cap_lbl.c_str());
                                    const ImVec2 ppos = ImPlot::GetPlotPos();
                                    const ImVec2 psz = ImPlot::GetPlotSize();
                                    const float ly = (cap_py - lsz.y - 2.0f * dpi > ppos.y) ? (cap_py - lsz.y - 2.0f * dpi) : (cap_py + 2.0f * dpi);
                                    dl->AddText(ImVec2(ppos.x + psz.x - lsz.x - 6.0f * dpi, ly),
                                                theme::colors::u32(theme::colors::kTextMuted), cap_lbl.c_str());
                                    ImGui::PopFont();
                                }
                                drawPlotStairsAA(dl, sx, sy, theme::colors::kSuccess, 1.8f * dpi);

                                if ((ImPlot::IsPlotHovered() || ImPlot::IsAxisHovered(ImAxis_X1)) &&
                                    ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                                    reset_req = true;
                                }

                                if (ImPlot::IsPlotHovered() && n > 0) {
                                    const ImPlotPoint mp = ImPlot::GetPlotMousePos(ImAxis_X1, ImAxis_Y1);
                                    const size_t idx = nearestIndex(sx, mp.x);
                                    next_sync_active = true;
                                    next_sync_iter = static_cast<double>(sx[idx]);
                                    next_sync_card = 2;

                                    drawPlotCrosshairAndDot(dl, sx[idx], sy[idx], theme::colors::kSuccess, dpi);
                                    if (cap_m > 1e-6) {
                                        const double p = std::clamp(static_cast<double>(sy[idx]) / cap_m * 100.0, 0.0, 999.0);
                                        ImGui::SetTooltip("步数 %s\n活跃高斯 %.3fM (%.1f%%)",
                                                          theme::formatCount(static_cast<int64_t>(std::llround(sx[idx]))).c_str(),
                                                          sy[idx], p);
                                    } else {
                                        ImGui::SetTooltip("步数 %s\n活跃高斯 %.3fM",
                                                          theme::formatCount(static_cast<int64_t>(std::llround(sx[idx]))).c_str(),
                                                          sy[idx]);
                                    }
                                } else if (prev_sync_active && prev_sync_card != 2 && n > 0) {
                                    const size_t idx = nearestIndex(sx, prev_sync_iter);
                                    drawPlotVerticalHairline(dl, prev_sync_iter, IM_COL32(255, 255, 255, 34));
                                    drawPlotDot(dl, sx[idx], sy[idx], theme::colors::kSuccess, dpi);
                                }
                            }
                            ImPlot::PopPlotClipRect();
                            ImPlot::EndPlot();
                        }
                        syncXViewAfterPlot(xview, data_x0, data_x1, prev_min, prev_max, reset_req);
                    }
                }
                endCard();
            }

            ctx.plot_hover_sync_active = next_sync_active;
            ctx.plot_hover_sync_iter = next_sync_iter;
            ctx.plot_hover_source_card = next_sync_card;
        }

        std::string formatBytesCompact(size_t bytes) {
            constexpr double kKiB = 1024.0;
            constexpr double kMiB = 1024.0 * 1024.0;
            constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
            if (bytes == 0)
                return "0 MB";
            const double d = static_cast<double>(bytes);
            if (d >= kGiB)
                return std::format("{:.2f} GB", d / kGiB);
            if (d >= 10.0 * kMiB)
                return std::format("{:.0f} MB", d / kMiB);
            if (d >= kMiB)
                return std::format("{:.1f} MB", d / kMiB);
            return std::format("{:.0f} KB", std::max(1.0, d / kKiB));
        }

        struct BarSegment {
            const char* label = "";
            double value = 0.0;
            ImVec4 color{};
        };

        bool drawStackedBar(
            const char* id,
            float width,
            float height,
            std::span<const BarSegment> segs,
            double total_denom,
            float dpi) {
            const float w = std::max(24.0f, width);
            const float h = std::max(5.0f, height);
            const ImVec2 pmin = ImGui::GetCursorScreenPos();
            const ImVec2 pmax(pmin.x + w, pmin.y + h);
            ImGui::InvisibleButton(id, ImVec2(w, h));
            const bool hovered = ImGui::IsItemHovered();

            ImDrawList* dl = ImGui::GetWindowDrawList();
            const float r = std::min(h * 0.5f, 4.0f * dpi);
            dl->AddRectFilled(pmin, pmax, theme::colors::u32(theme::colors::kBgElevated), r);
            dl->AddRect(pmin, pmax, theme::colors::u32(theme::colors::kBorderSubtle), r, 0, 1.0f);

            if (total_denom > 1e-9) {
                dl->PushClipRect(ImVec2(pmin.x + 1.0f, pmin.y + 1.0f),
                                 ImVec2(pmax.x - 1.0f, pmax.y - 1.0f), true);
                const float inner_w = std::max(0.0f, w - 2.0f);
                float cur_x = pmin.x + 1.0f;
                const float end_x = pmax.x - 1.0f;
                for (size_t i = 0; i < segs.size(); ++i) {
                    if (segs[i].value <= 0.0 || cur_x >= end_x)
                        continue;
                    const float frac = static_cast<float>(std::clamp(segs[i].value / total_denom, 0.0, 1.0));
                    float sw = inner_w * frac;
                    if (sw < 1.5f)
                        sw = 1.5f;
                    const float next_x = std::min(end_x, cur_x + sw);
                    const float gap_px = (next_x - cur_x > 3.0f) ? 1.0f : 0.0f;
                    dl->AddRectFilled(ImVec2(cur_x, pmin.y + 1.0f),
                                      ImVec2(next_x - gap_px, pmax.y - 1.0f),
                                      theme::colors::u32(segs[i].color), 0.0f);
                    cur_x = next_x;
                }
                dl->PopClipRect();
            }
            return hovered;
        }

        void drawPerfTab(GuiAppContext& ctx, float dpi) {
            const float avail_w = ImGui::GetContentRegionAvail().x;
            const float avail_h = std::max(64.0f * dpi, ImGui::GetContentRegionAvail().y);
            const float gap = 8.0f * dpi;
            const float left_w = std::max(180.0f * dpi, (avail_w - gap) * 0.46f);
            const float right_w = std::max(180.0f * dpi, avail_w - gap - left_w);
            const bool compact_h = avail_h < 145.0f * dpi;
            const float card_pad_x = 10.0f * dpi;
            const float card_pad_y = (compact_h ? 6.0f : 8.0f) * dpi;
            const float bar_h = (compact_h ? 7.0f : 8.5f) * dpi;
            const float sec_gap = (compact_h ? 4.0f : 6.0f) * dpi;

            const auto& st = ctx.stats;
            const auto& vb = ctx.vram_breakdown;
            const auto& ps = ctx.perf_snapshot;
            const auto timing = app::computeTrainingTiming(st);
            const double render_fps = (ctx.last_render_ms > 0.05) ? (1000.0 / ctx.last_render_ms) : 0.0;
            constexpr double kInvGiB = 1.0 / (1024.0 * 1024.0 * 1024.0);

            const ImVec4 col_slate(0.49f, 0.56f, 0.65f, 1.0f);
            const ImVec4 col_other_proc(0.32f, 0.35f, 0.40f, 0.90f);
            const ImVec4 col_gold(0.86f, 0.68f, 0.28f, 1.0f);
            const ImVec4 col_coral(0.90f, 0.45f, 0.45f, 1.0f);
            const ImVec4 col_steel(0.58f, 0.70f, 0.82f, 1.0f);

            auto drawLegendCell = [&](const char* label, const std::string& val_str,
                                      const ImVec4& dot_col, bool highlight, const char* tip = nullptr) {
                const float cell_w = ImGui::GetContentRegionAvail().x;
                const ImVec2 p0 = ImGui::GetCursorScreenPos();
                const float row_h = ImGui::GetTextLineHeight();
                const float dot_r = 3.0f * dpi;
                const float dot_space = dot_r * 2.0f + 5.0f * dpi;

                ImGui::BeginGroup();
                ImDrawList* dl = ImGui::GetWindowDrawList();
                dl->AddCircleFilled(ImVec2(p0.x + dot_r, p0.y + row_h * 0.5f), dot_r,
                                    theme::colors::u32(dot_col), 10);

                if (ctx.fonts.mono)
                    ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                else
                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                const float val_w = ImGui::CalcTextSize(val_str.c_str()).x;
                ImGui::PopFont();

                ImGui::SetCursorScreenPos(ImVec2(p0.x + dot_space, p0.y));
                const float lbl_avail = std::max(24.0f * dpi, cell_w - dot_space - val_w - 6.0f * dpi);
                const std::string elided_lbl = truncateUtf8ToWidth(label, lbl_avail);
                ImGui::TextColored(highlight ? theme::colors::kTextPrimary : theme::colors::kTextSecondary,
                                   "%s", elided_lbl.c_str());

                const float val_x = std::max(p0.x + dot_space + lbl_avail + 4.0f * dpi, p0.x + cell_w - val_w);
                ImGui::SetCursorScreenPos(ImVec2(val_x, p0.y));
                if (ctx.fonts.mono)
                    ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                else
                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                ImGui::TextColored(highlight ? theme::colors::kWarning : theme::colors::kTextPrimary,
                                   "%s", val_str.c_str());
                ImGui::PopFont();
                ImGui::EndGroup();

                if (tip && tip[0] != '\0' && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
                    ImGui::SetTooltip("%s", tip);
            };

            const float card_item_sp_y = (compact_h ? 2.0f : 4.0f) * dpi;
            ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::colors::kBgCanvas);
            ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 5.0f * dpi);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(card_pad_x, card_pad_y));
            ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ImGui::GetStyle().ItemSpacing.x, card_item_sp_y));
            ImGui::BeginChild("##PerfVramCard", ImVec2(left_w, avail_h), ImGuiChildFlags_Borders);
            {
                ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                const double proc_gb = static_cast<double>(vb.process_used_bytes) * kInvGiB;
                const double dev_gb = static_cast<double>(vb.device_used_bytes) * kInvGiB;
                const double tot_gb = vb.valid ? (static_cast<double>(vb.device_total_bytes) * kInvGiB) : ctx.vram_total_gb;
                const double budget_gb = static_cast<double>(vb.process_budget_bytes) * kInvGiB;
                const bool vram_warn = vb.valid &&
                                       ((vb.dxgi_valid && budget_gb > 0.1) ? (proc_gb / budget_gb > 0.88)
                                                                           : (tot_gb > 0.1 && dev_gb / tot_gb > 0.88));

                ImGui::TextColored(theme::colors::kTextSecondary, "显存构成 (VRAM)");
                if (vb.valid) {
                    const std::string proc_s = vb.dxgi_valid
                                                   ? std::format("本进程 {:.2f} GB", proc_gb)
                                                   : std::format("已追踪 {:.2f} GB", proc_gb);
                    const std::string dev_s = std::format("整卡 {:.1f}/{:.1f} GB", dev_gb, tot_gb);
                    if (ctx.fonts.mono)
                        ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                    else
                        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                    const float proc_w = ImGui::CalcTextSize(proc_s.c_str()).x;
                    const float dev_w = ImGui::CalcTextSize(dev_s.c_str()).x;
                    const float sep_w = ImGui::CalcTextSize("  ·  ").x;
                    const float right_max = ImGui::GetWindowContentRegionMax().x;
                    const float cur_x = ImGui::GetCursorPosX();
                    if (cur_x + 8.0f * dpi + proc_w + sep_w + dev_w <= right_max) {
                        ImGui::SameLine(right_max - proc_w - sep_w - dev_w);
                        ImGui::TextColored(vram_warn ? theme::colors::kWarning : theme::colors::kAccent, "%s", proc_s.c_str());
                        ImGui::SameLine(0.0f, 0.0f);
                        ImGui::TextColored(theme::colors::kTextMuted, "  ·  %s", dev_s.c_str());
                    } else {
                        ImGui::SameLine(std::max(cur_x + 6.0f * dpi, right_max - proc_w));
                        ImGui::TextColored(vram_warn ? theme::colors::kWarning : theme::colors::kAccent, "%s", proc_s.c_str());
                    }
                    ImGui::PopFont();
                }

                const std::array<BarSegment, 6> vram_segs = {{
                    {"模型参数", static_cast<double>(vb.model_bytes), theme::colors::kAccent},
                    {"Adam 优化器", static_cast<double>(vb.optimizer_bytes), theme::colors::kInfo},
                    {"暂存池 Arena", static_cast<double>(vb.arena_mapped_bytes), theme::colors::kWarning},
                    {"预取与视口", static_cast<double>(vb.prefetcher_viewer_bytes), theme::colors::kSuccess},
                    {"驱动与 D3D11", static_cast<double>(vb.runtime_overhead_bytes), col_slate},
                    {"其他进程", static_cast<double>(vb.other_process_bytes), col_other_proc},
                }};
                const double vram_denom = vb.valid ? static_cast<double>(vb.device_total_bytes) : 1.0;
                if (drawStackedBar("##VramBar", ImGui::GetContentRegionAvail().x, bar_h, vram_segs, vram_denom, dpi) && vb.valid) {
                    std::string tip = std::format("显存构成 (整卡 {:.2f} / {:.1f} GB)", dev_gb, tot_gb);
                    if (vb.dxgi_valid) {
                        tip += std::format("\n本进程实际占用: {:.2f} GB", proc_gb);
                        if (budget_gb > 0.1)
                            tip += std::format(" (WDDM 预算 {:.1f} GB)", budget_gb);
                    }
                    for (const auto& seg : vram_segs) {
                        const double pct = (vram_denom > 1.0) ? (seg.value / vram_denom * 100.0) : 0.0;
                        tip += std::format("\n  {} : {} ({:.1f}%)",
                                           seg.label, formatBytesCompact(static_cast<size_t>(seg.value)), pct);
                    }
                    if (vb.arena_peak_bytes > 0)
                        tip += std::format("\n暂存池历史峰值: {}", formatBytesCompact(vb.arena_peak_bytes));
                    ImGui::SetTooltip("%s", tip.c_str());
                }

                ImGui::SetCursorPosY(ImGui::GetCursorPosY() + (compact_h ? 1.0f : 2.0f) * dpi);

                ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(6.0f * dpi, (compact_h ? 0.5f : 1.5f) * dpi));
                if (ImGui::BeginTable("##VramBreakdownTbl", 2, ImGuiTableFlags_SizingStretchSame)) {
                    auto vramRow = [&](const BarSegment& a, const char* tip_a, const BarSegment& b, const char* tip_b) {
                        ImGui::TableNextRow();
                        ImGui::TableSetColumnIndex(0);
                        drawLegendCell(a.label, formatBytesCompact(static_cast<size_t>(a.value)), a.color, false, tip_a);
                        ImGui::TableSetColumnIndex(1);
                        drawLegendCell(b.label, formatBytesCompact(static_cast<size_t>(b.value)), b.color, false, tip_b);
                    };
                    vramRow(vram_segs[0], "高斯模型参数 (位置 / 尺度 / 旋转 / 不透明度 / SH/SB)",
                            vram_segs[1], "Adam 优化器一二阶动量与步数状态显存");
                    vramRow(vram_segs[2], "训练器 CUDA 暂存池 Arena 已分配显存",
                            vram_segs[3], "异步图像预取环、3D 视口与对比缓冲显存");
                    vramRow(vram_segs[4], "CUDA 上下文、驱动池、D3D11 交换链与 ImGui 纹理",
                            vram_segs[5], "桌面窗口管理器及其他 GPU 应用占用的显存");

                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex(0);
                    const size_t free_bytes = (vb.device_total_bytes > vb.device_used_bytes)
                                                  ? (vb.device_total_bytes - vb.device_used_bytes)
                                                  : 0u;
                    drawLegendCell("整卡空闲", formatBytesCompact(free_bytes), theme::colors::kBorderStrong, false,
                                   "cudaMemGetInfo 报告的当前剩余可用显存");
                    ImGui::TableSetColumnIndex(1);
                    drawLegendCell("Arena 峰值", formatBytesCompact(vb.arena_peak_bytes), col_gold, false,
                                   "训练过程中 Arena 达到的历史峰值显存");
                    ImGui::EndTable();
                }
                ImGui::PopStyleVar();

                if (ImGui::GetContentRegionAvail().y >= ImGui::GetTextLineHeight()) {
                    std::string foot = ctx.gpu_label;
                    if (vb.bytes_per_splat > 1.0)
                        foot += std::format(" · 单点 ~{:.0f} B/splat", vb.bytes_per_splat);
                    if (ps.prefetcher_ram_cache_bytes > 0)
                        foot += std::format(" · RAM 缓存 {}", formatBytesCompact(static_cast<size_t>(ps.prefetcher_ram_cache_bytes)));
                    const std::string elided_foot = truncateUtf8ToWidth(foot, ImGui::GetContentRegionAvail().x);
                    ImGui::TextColored(theme::colors::kTextMuted, "%s", elided_foot.c_str());
                }
                ImGui::PopFont();
            }
            ImGui::EndChild();
            ImGui::PopStyleVar(3);
            ImGui::PopStyleColor();

            ImGui::SameLine(0.0f, gap);

            // Right Card: 7-Stage Step Timing Profiler
            ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::colors::kBgCanvas);
            ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 5.0f * dpi);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(card_pad_x, card_pad_y));
            ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ImGui::GetStyle().ItemSpacing.x, card_item_sp_y));
            ImGui::BeginChild("##PerfTimingCard", ImVec2(right_w, avail_h), ImGuiChildFlags_Borders);
            {
                ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                const bool show_training_profiler =
                    ctx.isDatasetScene() &&
                    (ctx.session.hasTrainer() || ctx.session.isPartitionTrainingActive() || ps.timing_valid || st.iteration > 0);

                if (show_training_profiler) {
                    const double observed_wall_ms =
                        (st.recent_iters_per_sec > 0.01 && std::isfinite(st.recent_iters_per_sec))
                            ? (1000.0 / st.recent_iters_per_sec)
                            : 0.0;
                    telemetry::StepTimingInput tin{};
                    tin.gpu_valid = ps.timing_valid;
                    tin.raster_fwd_ms = ps.raster_fwd_ms;
                    tin.loss_ms = ps.loss_ms;
                    tin.raster_bwd_ms = ps.raster_bwd_ms;
                    tin.optim_ms = ps.optim_ms;
                    tin.densify_amortized_ms = ps.densify_amortized_ms;
                    tin.gpu_step_total_ms = ps.total_ms;
                    tin.prefetch_wait_ms = ps.prefetch_wait_ms;
                    tin.wall_step_ms =
                        (ps.wall_step_ms > 0.0)
                            ? std::max(ps.wall_step_ms, observed_wall_ms)
                            : ((observed_wall_ms > 0.0)
                                   ? observed_wall_ms
                                   : (timing.effective_ips > 0.01 ? (1000.0 / timing.effective_ips) : 0.0));
                    const telemetry::StepTimingSummary ts = telemetry::buildStepTimingSummary(tin);

                    ImGui::TextColored(theme::colors::kTextSecondary, "训练耗时剖析");
                    {
                        std::string hdr_r;
                        if (ts.valid && ts.total_ms > 0.01) {
                            hdr_r = std::format("{:.1f} it/s · {:.1f} ms/it", ts.effective_ips, ts.total_ms);
                        } else if (timing.effective_ips > 0.01) {
                            hdr_r = std::format("{:.1f} it/s · {:.1f} ms/it", timing.effective_ips, 1000.0 / timing.effective_ips);
                        } else {
                            hdr_r = "采样中...";
                        }
                        if (ctx.fonts.mono)
                            ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                        else
                            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                        const float rw = ImGui::CalcTextSize(hdr_r.c_str()).x;
                        ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 6.0f * dpi,
                                                 ImGui::GetWindowContentRegionMax().x - rw));
                        ImGui::TextColored(theme::colors::kAccent, "%s", hdr_r.c_str());
                        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                            std::string tip = timing.avg_ips > 0.01
                                                  ? std::format("本轮均值 {:.1f} it/s", timing.avg_ips)
                                                  : "训练步速统计";
                            if (ps.timing_valid) {
                                tip += std::format("\nGPU 核心步耗时: {:.2f} ms (采样 Iter {}, 共 {} 次)",
                                                   ps.total_ms, ps.sample_iter, ps.sample_count);
                            }
                            if (ps.prefetcher_ram_cache_bytes > 0) {
                                tip += std::format("\nRAM 图像缓存: {}",
                                                   formatBytesCompact(static_cast<size_t>(ps.prefetcher_ram_cache_bytes)));
                            }
                            ImGui::SetTooltip("%s", tip.c_str());
                        }
                        ImGui::PopFont();
                    }

                    const std::array<ImVec4, 7> stage_cols = {{
                        theme::colors::kInfo,
                        theme::colors::kAccent,
                        theme::colors::kSeriesViolet,
                        col_gold,
                        col_coral,
                        col_steel,
                        col_slate,
                    }};
                    std::array<BarSegment, 7> timing_segs{};
                    for (size_t i = 0; i < 7; ++i)
                        timing_segs[i] = BarSegment{ts.stages[i].name, ts.stages[i].ms, stage_cols[i]};
                    if (drawStackedBar("##TimingBar", ImGui::GetContentRegionAvail().x, bar_h,
                                       timing_segs, ts.valid ? ts.total_ms : 1.0, dpi) &&
                        ts.valid) {
                        std::string tip = std::format("单步耗时剖析 (总计 {:.2f} ms · GPU {:.2f} ms)",
                                                      ts.total_ms, ts.gpu_total_ms);
                        for (size_t i = 0; i < 7; ++i) {
                            tip += std::format("\n  {} : {:.2f} ms ({:.1f}%){}",
                                               ts.stages[i].name, ts.stages[i].ms, ts.stages[i].pct,
                                               ts.stages[i].is_bottleneck ? "  [瓶颈]" : "");
                        }
                        if (ps.densify_count > 0) {
                            tip += std::format("\nMRNF 末次 {:.1f} ms (×{}, 均摊 {:.2f} ms/it)",
                                               ps.last_densify_ms, ps.densify_count, ps.densify_amortized_ms);
                        }
                        ImGui::SetTooltip("%s", tip.c_str());
                    }

                    ImGui::SetCursorPosY(ImGui::GetCursorPosY() + (compact_h ? 1.0f : 2.0f) * dpi);

                    const std::string densify_tip =
                        (ps.densify_count > 0)
                            ? std::format("MRNF 末次 {:.1f} ms (共 {} 次, 均摊 {:.2f} ms/it)",
                                          ps.last_densify_ms, ps.densify_count, ps.densify_amortized_ms)
                            : std::string("MRNF 致密化均摊至每步的耗时");

                    ImGui::PushStyleVar(ImGuiStyleVar_CellPadding, ImVec2(6.0f * dpi, (compact_h ? 0.5f : 1.5f) * dpi));
                    if (ImGui::BeginTable("##TimingBreakdownTbl", 2, ImGuiTableFlags_SizingStretchSame)) {
                        auto fmtStage = [&](size_t idx) -> std::string {
                            if (!ts.valid)
                                return "—";
                            return std::format("{:.1f}ms ({:.0f}%)", ts.stages[idx].ms, ts.stages[idx].pct);
                        };
                        auto stageRow = [&](size_t a, const char* tip_a, size_t b, const char* tip_b) {
                            ImGui::TableNextRow();
                            ImGui::TableSetColumnIndex(0);
                            drawLegendCell(ts.stages[a].name, fmtStage(a), stage_cols[a], ts.stages[a].is_bottleneck, tip_a);
                            ImGui::TableSetColumnIndex(1);
                            drawLegendCell(ts.stages[b].name, fmtStage(b), stage_cols[b], ts.stages[b].is_bottleneck, tip_b);
                        };
                        stageRow(0, "3DGUT 光栅化前向渲染 (CUDA)", 1, "3DGUT 光栅化反向传播梯度 (CUDA)");
                        stageRow(2, "光度 / 深度 / 法向 / 畸变损失计算", 3, "正则项 + 优化器与外观更新");
                        stageRow(4, densify_tip.c_str(), 5, "等待后台图像解码与预取 (prefetch wait)");
                        ImGui::TableNextRow();
                        ImGui::TableSetColumnIndex(0);
                        drawLegendCell(ts.stages[6].name, fmtStage(6), stage_cols[6], ts.stages[6].is_bottleneck,
                                       "CPU 调度、快照拷贝及 3D 视口 GPU 争抢开销");
                        ImGui::TableSetColumnIndex(1);
                        drawLegendCell("GPU 总计", ts.valid ? std::format("{:.1f}ms", ts.gpu_total_ms) : "—",
                                       theme::colors::kTextSecondary, false, "CUDA Event 测量的单步 GPU 核心耗时");
                        ImGui::EndTable();
                    }
                    ImGui::PopStyleVar();

                    if (ImGui::GetContentRegionAvail().y >= ImGui::GetTextLineHeight() + 2.0f * dpi) {
                        const ImVec2 lp = ImGui::GetCursorScreenPos();
                        ImGui::GetWindowDrawList()->AddLine(
                            lp, ImVec2(lp.x + ImGui::GetContentRegionAvail().x, lp.y),
                            theme::colors::u32(theme::colors::kBorderSubtle), 1.0f);
                        ImGui::SetCursorPosY(ImGui::GetCursorPosY() + (compact_h ? 2.0f : 3.0f) * dpi);

                        const std::string vp_s = (ctx.last_render_w > 0)
                                                     ? std::format("视口 {:.1f}ms ({:.0f} FPS) {}×{}",
                                                                   ctx.last_render_ms, render_fps,
                                                                   ctx.last_render_w, ctx.last_render_h)
                                                     : "视口未渲染";
                        const std::string elapsed_s =
                            (st.elapsed_seconds > 0.0 || st.iteration > 0 || st.state == app::SessionState::Training)
                                ? formatDuration(st.elapsed_seconds)
                                : "—";
                        const std::string eta_s = timing.eta_seconds.has_value() ? formatDuration(*timing.eta_seconds) : "—";
                        const std::string run_s =
                            st.is_partitioned
                                ? std::format("{} / 剩 {} · 当前 {:.2f}M",
                                              elapsed_s, eta_s, static_cast<double>(st.splat_count) * 1e-6)
                                : std::format("{} / 剩 {} · {:.2f}M/{:.2f}M",
                                              elapsed_s, eta_s,
                                              static_cast<double>(st.splat_count) * 1e-6,
                                              static_cast<double>(ctx.session.params().optimization.max_cap) * 1e-6);

                        if (ctx.fonts.mono)
                            ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                        else
                            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                        const float run_w = ImGui::CalcTextSize(run_s.c_str()).x;
                        const float vp_avail = std::max(60.0f * dpi, ImGui::GetContentRegionAvail().x - run_w - 10.0f * dpi);
                        const std::string elided_vp = truncateUtf8ToWidth(vp_s, vp_avail);
                        ImGui::TextColored(theme::colors::kInfo, "%s", elided_vp.c_str());
                        if (ImGui::GetContentRegionAvail().x > run_w + 6.0f * dpi) {
                            ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 6.0f * dpi,
                                                     ImGui::GetWindowContentRegionMax().x - run_w));
                            ImGui::TextColored(theme::colors::kTextMuted, "%s", run_s.c_str());
                        }
                        ImGui::PopFont();
                    }
                } else {
                    ImGui::TextColored(theme::colors::kTextSecondary, "3D 视口渲染与模型概览");
                    ImGui::SetCursorPosY(ImGui::GetCursorPosY() + sec_gap * 0.5f);

                    const std::string ren_val = (ctx.last_render_w > 0)
                                                    ? std::format("{:.1f} ms  ·  {:.0f} FPS", ctx.last_render_ms, render_fps)
                                                    : "视口待渲染";
                    if (ctx.fonts.mono)
                        ImGui::PushFont(ctx.fonts.mono, compact_h ? 15.5f : 17.5f);
                    ImGui::TextColored(theme::colors::kInfo, "%s", ren_val.c_str());
                    if (ctx.fonts.mono)
                        ImGui::PopFont();

                    ImGui::SetCursorPosY(ImGui::GetCursorPosY() + sec_gap * 0.25f);
                    const std::string vp_meta = (ctx.last_render_w > 0)
                                                    ? std::format("分辨率 {}×{} · {}",
                                                                  ctx.last_render_w, ctx.last_render_h,
                                                                  ctx.render_settings.enable_sb ? "SB 开" : "SH / 漫反射")
                                                    : "暂无视口帧统计";
                    ImGui::TextColored(theme::colors::kTextSecondary, "%s",
                                       truncateUtf8ToWidth(vp_meta, ImGui::GetContentRegionAvail().x).c_str());

                    const std::string mdl_meta =
                        ctx.session.hasStreamingRadPreview()
                            ? std::format("流式 .rad 活跃高斯 {} · 按视角分页 LoD 预览", theme::formatCount(st.splat_count))
                            : (ctx.isDatasetScene()
                                   ? std::format("初始点云 {} · 上限 {} · 开始训练后显示单步 GPU/CPU 阶段耗时剖析",
                                                 theme::formatCount(st.splat_count),
                                                 theme::formatCount(ctx.session.params().optimization.max_cap))
                                   : std::format("当前高斯 {} · 独立模型审片模式", theme::formatCount(st.splat_count)));
                    ImGui::TextColored(theme::colors::kTextMuted, "%s",
                                       truncateUtf8ToWidth(mdl_meta, ImGui::GetContentRegionAvail().x).c_str());
                }
                ImGui::PopFont();
            }
            ImGui::EndChild();
            ImGui::PopStyleVar(3);
            ImGui::PopStyleColor();
        }

        void drawLogsTab(GuiAppContext& ctx, float dpi) {
            using LogLevel = geosun::splat::core::LogLevel;
            const ImGuiStyle& style = ImGui::GetStyle();
            const auto& logs = ctx.session.logs();
            std::vector<size_t> filtered;
            filtered.reserve(logs.size());
            for (size_t i = 0; i < logs.size(); ++i) {
                const auto lvl = logs[i].level;
                if (ctx.log_filter_level == 1 && lvl != LogLevel::Warn &&
                    lvl != LogLevel::Error && lvl != LogLevel::Critical) {
                    continue;
                }
                if (ctx.log_filter_level == 2 && lvl != LogLevel::Error &&
                    lvl != LogLevel::Critical) {
                    continue;
                }
                if (ctx.log_search[0] != '\0' && !containsCaseInsensitive(logs[i].text, ctx.log_search))
                    continue;
                filtered.push_back(i);
            }

            constexpr const char* kFilters[] = {"全部", "警告", "错误"};
            const float hdr_h = ImGui::GetFrameHeight() * 0.88f;
            const float hdr_y = ImGui::GetCursorScreenPos().y;
            theme::segmentedToggle("##DockLogFilter", kFilters, 3, &ctx.log_filter_level, hdr_h);
            ImGui::SameLine();
            theme::searchInput("##DockLogSearch", "过滤日志关键词...", ctx.log_search, sizeof(ctx.log_search),
                               190.0f * dpi, dpi, false, hdr_h);
            ImGui::SameLine();
            if (theme::iconTextButton("复制##LogCopy", theme::IconType::Copy, ImVec2(0.0f, hdr_h))) {
                std::string out;
                for (const size_t idx : filtered) {
                    out += logs[idx].text;
                    out.push_back('\n');
                }
                ImGui::SetClipboardText(out.c_str());
                ctx.showToast(std::format("已复制 {} 条日志", filtered.size()), ImGui::GetTime(), ToastLevel::Info);
            }
            ImGui::SameLine();
            if (theme::iconTextButton("清空##LogClear", theme::IconType::Trash, ImVec2(0.0f, hdr_h))) {
                ctx.session.clearLogs();
                filtered.clear();
                ctx.log_auto_scroll = true;
                ctx.last_log_scroll_y = 0.0f;
                ctx.last_seen_log_size = 0;
                ctx.last_seen_log_tail.clear();
                ctx.has_unread_warn = false;
                ctx.has_unread_err = false;
            }
            const auto log_run_dir = ctx.session.active_output_dir();
            if (!log_run_dir.empty()) {
                ImGui::SameLine();
                if (theme::iconTextButton("日志目录##LogOpenDir", theme::IconType::Folder, ImVec2(0.0f, hdr_h))) {
                    openDirectoryInExplorer(log_run_dir);
                }
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
                    ImGui::SetTooltip("在资源管理器打开 train.log 所在目录");
            }
            ImGui::SameLine(0.0f, 12.0f * dpi);
            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
            ImGui::AlignTextToFramePadding();
            ImGui::TextColored(theme::colors::kTextMuted, "%zu / %zu 条", filtered.size(), logs.size());
            ImGui::PopFont();

            if (!ctx.log_auto_scroll) {
                const float jw = ImGui::CalcTextSize("↓ 到底部").x + style.FramePadding.x * 2.0f;
                const float jx = ImGui::GetWindowPos().x + ImGui::GetWindowWidth() - style.WindowPadding.x - jw;
                if (jx > ImGui::GetItemRectMax().x + style.ItemSpacing.x) {
                    ImGui::SameLine();
                    ImGui::SetCursorScreenPos(ImVec2(jx, hdr_y));
                    if (ImGui::Button("↓ 到底部##DockLogBottom", ImVec2(jw, hdr_h)))
                        ctx.log_auto_scroll = true;
                    if (ImGui::IsItemHovered())
                        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                }
            }

            ImGui::Spacing();
            ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::colors::kBgCanvas);
            ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 5.0f * dpi);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f * dpi, 6.0f * dpi));
            ImGui::BeginChild("##DockLogScroll", ImVec2(-1.0f, -1.0f), ImGuiChildFlags_Borders);
            if (ctx.fonts.mono)
                ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeMono);
            ImGuiListClipper clipper;
            clipper.Begin(static_cast<int>(filtered.size()));
            while (clipper.Step()) {
                for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row) {
                    const size_t log_idx = filtered[static_cast<size_t>(row)];
                    if (log_idx >= logs.size())
                        continue;
                    const auto& entry = logs[log_idx];
                    ImVec4 body_col = theme::colors::kTextSecondary;
                    ImVec4 lvl_col = theme::colors::kTextMuted;
                    if (entry.level == LogLevel::Error || entry.level == LogLevel::Critical) {
                        body_col = theme::colors::kDangerHover;
                        lvl_col = theme::colors::kDanger;
                    } else if (entry.level == LogLevel::Warn) {
                        body_col = theme::colors::kWarning;
                        lvl_col = theme::colors::kWarning;
                    } else if (entry.level == LogLevel::Info) {
                        body_col = theme::colors::kTextPrimary;
                        lvl_col = theme::colors::kInfo;
                    }

                    ImGui::PushID(row);
                    const std::string_view sv(entry.text);
                    size_t pos = 0;
                    std::string_view ts_part, lvl_part;
                    if (sv.starts_with('[')) {
                        if (const size_t ts_end = sv.find(']'); ts_end != std::string_view::npos) {
                            ts_part = sv.substr(0, ts_end + 1);
                            pos = ts_end + 1;
                            while (pos < sv.size() && sv[pos] == ' ')
                                ++pos;
                            if (pos < sv.size() && sv[pos] == '[') {
                                if (const size_t lvl_end = sv.find(']', pos); lvl_end != std::string_view::npos) {
                                    lvl_part = sv.substr(pos, lvl_end - pos + 1);
                                    pos = lvl_end + 1;
                                } else {
                                    ts_part = {};
                                    pos = 0;
                                }
                            } else {
                                ts_part = {};
                                pos = 0;
                            }
                        }
                    }
                    ImGui::BeginGroup();
                    if (!ts_part.empty()) {
                        ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kTextMuted);
                        ImGui::TextUnformatted(ts_part.data(), ts_part.data() + ts_part.size());
                        ImGui::PopStyleColor();
                        ImGui::SameLine(0.0f, 0.0f);
                        ImGui::PushStyleColor(ImGuiCol_Text, lvl_col);
                        ImGui::TextUnformatted(" ");
                        ImGui::SameLine(0.0f, 0.0f);
                        ImGui::TextUnformatted(lvl_part.data(), lvl_part.data() + lvl_part.size());
                        ImGui::PopStyleColor();
                        ImGui::SameLine(0.0f, 0.0f);
                        const std::string_view rest = sv.substr(pos);
                        ImGui::PushStyleColor(ImGuiCol_Text, body_col);
                        ImGui::TextUnformatted(rest.data(), rest.data() + rest.size());
                        ImGui::PopStyleColor();
                    } else {
                        ImGui::PushStyleColor(ImGuiCol_Text, body_col);
                        ImGui::TextUnformatted(entry.text.c_str());
                        ImGui::PopStyleColor();
                    }
                    ImGui::EndGroup();
                    if (ImGui::IsItemHovered() && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                        ImGui::SetClipboardText(entry.text.c_str());
                        ctx.showToast("已复制该行日志", ImGui::GetTime(), ToastLevel::Info);
                    }
                    if (ImGui::BeginPopupContextItem("##LogLineCtx")) {
                        if (ImGui::MenuItem("复制此行")) {
                            ImGui::SetClipboardText(entry.text.c_str());
                            ctx.showToast("已复制该行日志", ImGui::GetTime(), ToastLevel::Info);
                        }
                        ImGui::EndPopup();
                    }
                    ImGui::PopID();
                }
            }
            clipper.End();

            const float scroll_y = ImGui::GetScrollY();
            const float scroll_max = ImGui::GetScrollMaxY();
            if ((ImGui::IsWindowHovered() && ImGui::GetIO().MouseWheel > 0.0f) ||
                (scroll_y < ctx.last_log_scroll_y - 1.0f)) {
                ctx.log_auto_scroll = false;
            } else if (!ctx.log_auto_scroll && scroll_max > 0.0f && scroll_y >= scroll_max - 4.0f) {
                ctx.log_auto_scroll = true;
            }
            if (ctx.log_auto_scroll)
                ImGui::SetScrollHereY(1.0f);
            ctx.last_log_scroll_y = scroll_y;

            if (ctx.fonts.mono)
                ImGui::PopFont();
            ImGui::EndChild();
            ImGui::PopStyleVar(2);
            ImGui::PopStyleColor();
        }
    } // namespace

    void update_unread_logs(GuiAppContext& ctx) {
        using LogLevel = geosun::splat::core::LogLevel;
        const auto& logs = ctx.session.logs();
        const bool viewing_logs =
            ctx.bottom_dock_open && !ctx.zen_mode && ctx.bottom_dock_tab == 2 && ctx.bottom_anim > 0.01f;
        if (viewing_logs) {
            ctx.last_seen_log_size = logs.size();
            ctx.last_seen_log_tail = logs.empty() ? std::string{} : logs.back().text;
            ctx.has_unread_warn = false;
            ctx.has_unread_err = false;
            return;
        }
        if (logs.empty()) {
            ctx.last_seen_log_size = 0;
            ctx.last_seen_log_tail.clear();
            return;
        }
        const std::string& cur_tail = logs.back().text;
        if (logs.size() == ctx.last_seen_log_size && cur_tail == ctx.last_seen_log_tail) {
            return;
        }
        // Scan backwards until matching previous tail (handles ring-buffer eviction at kMaxLogLines).
        size_t start = logs.size();
        if (!ctx.last_seen_log_tail.empty()) {
            for (size_t i = logs.size(); i-- > 0;) {
                if (logs[i].text == ctx.last_seen_log_tail) {
                    start = i + 1;
                    break;
                }
            }
            if (start == logs.size() && logs.size() != ctx.last_seen_log_size) {
                start = (logs.size() > ctx.last_seen_log_size) ? ctx.last_seen_log_size : 0;
            }
        } else {
            start = 0;
        }
        for (size_t i = start; i < logs.size(); ++i) {
            const auto lvl = logs[i].level;
            if (lvl == LogLevel::Error || lvl == LogLevel::Critical)
                ctx.has_unread_err = true;
            else if (lvl == LogLevel::Warn)
                ctx.has_unread_warn = true;
        }
        ctx.last_seen_log_size = logs.size();
        ctx.last_seen_log_tail = cur_tail;
    }

    void draw_telemetry_dock(
        GuiAppContext& ctx,
        float dock_y,
        float cur_dock_h,
        float target_dock_h) {
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        const float dpi = ctx.dpi_scale;
        const ImU32 hairline_col = theme::colors::u32(theme::colors::kBorderSubtle);

        if (cur_dock_h <= 2.0f * dpi)
            return;

        const bool has_scene = ctx.hasLoadedScene();
        const bool is_ds = ctx.isDatasetScene();
        const bool tab_enabled[3] = {is_ds, has_scene, true};
        int shown_tab = std::clamp(ctx.bottom_dock_tab, 0, 2);
        if (!tab_enabled[shown_tab])
            shown_tab = has_scene ? 1 : 2;

        ImGui::SetNextWindowPos(ImVec2(vp->Pos.x, dock_y));
        ImGui::SetNextWindowSize(ImVec2(vp->Size.x, target_dock_h));
        ImGui::PushStyleColor(ImGuiCol_WindowBg, theme::colors::kBgSurfaceAlt);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12.0f * dpi, 7.0f * dpi));
        ImGui::Begin("##TelemetryDock", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                         ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings |
                         ImGuiWindowFlags_NoScrollbar);
        {
            constexpr const char* kTabs[] = {"多维训练曲线", "硬件与渲染性能", "实时日志"};
            constexpr const char* kDisabledTips[3] = {
                "打开数据集后可查看训练曲线",
                "加载场景或模型后可查看显存与视口性能",
                nullptr,
            };
            const float tab_h = ImGui::GetFrameHeight() * 0.88f;
            if (theme::segmentedToggle("##DockTabs", kTabs, 3, &shown_tab, tab_h, tab_enabled, kDisabledTips)) {
                ctx.bottom_dock_tab = shown_tab;
            }

            if (shown_tab != 2 && (ctx.has_unread_err || ctx.has_unread_warn)) {
                const ImVec2 rmax = ImGui::GetItemRectMax();
                const ImVec2 rmin = ImGui::GetItemRectMin();
                const ImVec4 dot_col = ctx.has_unread_err ? theme::colors::kDanger : theme::colors::kWarning;
                ImGui::GetWindowDrawList()->AddCircleFilled(
                    ImVec2(rmax.x - 6.0f * dpi, rmin.y + 6.0f * dpi),
                    3.2f * dpi, theme::colors::u32(dot_col), 10);
            }

            const float close_btn_sz = tab_h;
            const float close_reserve = close_btn_sz + 10.0f * dpi;
            if (is_ds)
                drawScheduleStrip(ctx, dpi, close_reserve);

            ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 8.0f, ImGui::GetWindowContentRegionMax().x - close_btn_sz));
            if (theme::ghostIconButton("##DockCloseBtn", theme::IconType::Close, "收起底部面板", false, close_btn_sz)) {
                ctx.bottom_dock_open = false;
            }

            ImGui::Spacing();
            if (shown_tab == 0)
                drawCurvesTab(ctx, dpi);
            else if (shown_tab == 1)
                drawPerfTab(ctx, dpi);
            else
                drawLogsTab(ctx, dpi);
        }
        ImGui::GetWindowDrawList()->AddLine(
            ImVec2(vp->Pos.x, dock_y),
            ImVec2(vp->Pos.x + vp->Size.x, dock_y),
            hairline_col, 1.0f);
        ImGui::End();
        ImGui::PopStyleVar(2);
        ImGui::PopStyleColor();

        if (ctx.bottom_dock_open && !ctx.zen_mode &&
            (is_ds || ctx.bottom_dock_tab == 2 || (has_scene && ctx.bottom_dock_tab == 1))) {
            const float split_h = 6.0f * dpi;
            ImGui::SetNextWindowPos(ImVec2(vp->Pos.x, dock_y - split_h * 0.5f));
            ImGui::SetNextWindowSize(ImVec2(vp->Size.x, split_h));
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
            ImGui::Begin("##DockSplit", nullptr,
                         ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                             ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoSavedSettings);
            ImGui::InvisibleButton("##DockSplitDrag", ImVec2(vp->Size.x, split_h));
            const bool hov = ImGui::IsItemHovered();
            const bool act = ImGui::IsItemActive();
            if (hov || act) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeNS);
                const ImU32 col = theme::colors::u32(act ? theme::colors::kAccent : theme::colors::kBorderStrong);
                ImGui::GetWindowDrawList()->AddLine(
                    ImVec2(vp->Pos.x, dock_y),
                    ImVec2(vp->Pos.x + vp->Size.x, dock_y),
                    col, 2.0f * dpi);
            }
            if (hov && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                ctx.bottom_dock_height = 250.0f;
            } else if (act) {
                const float max_h = std::max(160.0f, ((vp->Size.y - 76.0f * dpi) * 0.55f) / dpi);
                ctx.bottom_dock_height = std::clamp(ctx.bottom_dock_height - ImGui::GetIO().MouseDelta.y / dpi, 160.0f, max_h);
            }
            ImGui::End();
            ImGui::PopStyleVar();
        }
    }

} // namespace geosun::splat::gui
