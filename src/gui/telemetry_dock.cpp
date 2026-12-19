/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/telemetry_dock.hpp"

#include "app/training_session.hpp"
#include "core/logger.hpp"
#include "gui/app_context.hpp"
#include "gui/gui_helpers.hpp"
#include "gui/telemetry_math.hpp"
#include "gui/theme.hpp"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace geosun::splat::gui {

    namespace {
        constexpr float kRegEmaAlpha = 0.15f;

        void refreshPlotCache(GuiAppContext& ctx) {
            const double now_sec = ImGui::GetTime();
            // Poll snapshot cleanly when iter changes, while training (~5 Hz), or once on idle/complete.
            const bool poll_due =
                (ctx.telemetry_last_refresh_sec < 0.0) ||
                (ctx.stats.iteration != ctx.telemetry.iteration) ||
                (ctx.stats.state == app::SessionState::Training && (now_sec - ctx.telemetry_last_refresh_sec) >= 0.20) ||
                ((ctx.stats.state == app::SessionState::Completed || ctx.stats.state == app::SessionState::Stopped ||
                  ctx.stats.state == app::SessionState::Paused) &&
                 (now_sec - ctx.telemetry_last_refresh_sec) >= 0.60);

            if (poll_due) {
                ctx.telemetry = ctx.session.telemetry_snapshot();
                ctx.telemetry_last_refresh_sec = now_sec;

                if (ctx.stats.iteration > 0 && ctx.stats.splat_count > 0 &&
                    ctx.stats.iteration != ctx.last_splat_hist_iter) {
                    if (ctx.last_splat_hist_iter > ctx.stats.iteration) {
                        ctx.splat_hist_iters.clear();
                        ctx.splat_hist_millions.clear();
                    }
                    ctx.splat_hist_iters.push_back(static_cast<float>(ctx.stats.iteration));
                    ctx.splat_hist_millions.push_back(static_cast<float>(ctx.stats.splat_count) * 1.0e-6f);
                    ctx.last_splat_hist_iter = ctx.stats.iteration;
                    constexpr size_t kMaxSplatHist = 2048;
                    if (ctx.splat_hist_iters.size() > kMaxSplatHist) {
                        std::vector<float> ni;
                        std::vector<float> nm;
                        ni.reserve(kMaxSplatHist / 2 + 1);
                        nm.reserve(kMaxSplatHist / 2 + 1);
                        for (size_t i = 0; i < ctx.splat_hist_iters.size(); i += 2) {
                            ni.push_back(ctx.splat_hist_iters[i]);
                            nm.push_back(ctx.splat_hist_millions[i]);
                        }
                        if (ni.back() != ctx.splat_hist_iters.back()) {
                            ni.push_back(ctx.splat_hist_iters.back());
                            nm.push_back(ctx.splat_hist_millions.back());
                        }
                        ctx.splat_hist_iters.swap(ni);
                        ctx.splat_hist_millions.swap(nm);
                    }
                }

                constexpr size_t kMaxPts = 1200;
                const auto& src_it = ctx.telemetry.loss_iters;
                const auto& src_raw = ctx.telemetry.loss_values;
                const auto& src_ema = ctx.telemetry.loss_ema_values;
                const size_t n = std::min(src_it.size(), src_raw.size());
                if (n == 0) {
                    ctx.plot_iters.clear();
                    ctx.plot_loss_raw.clear();
                    ctx.plot_loss_ema.clear();
                } else if (n <= kMaxPts) {
                    ctx.plot_iters.assign(src_it.begin(), src_it.begin() + static_cast<ptrdiff_t>(n));
                    ctx.plot_loss_raw.assign(src_raw.begin(), src_raw.begin() + static_cast<ptrdiff_t>(n));
                    if (src_ema.size() >= n) {
                        ctx.plot_loss_ema.assign(src_ema.begin(), src_ema.begin() + static_cast<ptrdiff_t>(n));
                    } else {
                        telemetry::computeSeriesEma(ctx.plot_loss_raw, 0.12f, ctx.plot_loss_ema);
                    }
                } else {
                    const bool has_ema = (src_ema.size() >= n);
                    ctx.plot_iters.resize(kMaxPts);
                    ctx.plot_loss_raw.resize(kMaxPts);
                    ctx.plot_loss_ema.resize(kMaxPts);
                    ctx.plot_iters[0] = src_it[0];
                    ctx.plot_loss_raw[0] = src_raw[0];
                    ctx.plot_loss_ema[0] = has_ema ? src_ema[0] : src_raw[0];
                    ctx.plot_iters[kMaxPts - 1] = src_it[n - 1];
                    ctx.plot_loss_raw[kMaxPts - 1] = src_raw[n - 1];
                    ctx.plot_loss_ema[kMaxPts - 1] = has_ema ? src_ema[n - 1] : src_raw[n - 1];
                    const size_t inner_bins = kMaxPts - 2;
                    const size_t inner_n = n - 2;
                    for (size_t b = 0; b < inner_bins; ++b) {
                        const size_t s = 1 + (b * inner_n) / inner_bins;
                        const size_t e = std::max(s + 1, 1 + ((b + 1) * inner_n) / inner_bins);
                        double sx = 0.0, sr = 0.0, se = 0.0;
                        for (size_t i = s; i < e; ++i) {
                            sx += src_it[i];
                            sr += src_raw[i];
                            se += has_ema ? src_ema[i] : src_raw[i];
                        }
                        const double inv = 1.0 / static_cast<double>(e - s);
                        ctx.plot_iters[b + 1] = static_cast<float>(sx * inv);
                        ctx.plot_loss_raw[b + 1] = static_cast<float>(sr * inv);
                        ctx.plot_loss_ema[b + 1] = static_cast<float>(se * inv);
                    }
                    if (!has_ema) {
                        telemetry::computeSeriesEma(ctx.plot_loss_raw, 0.12f, ctx.plot_loss_ema);
                    }
                }

                // Regularization series (scale / opacity / tv / ppisp)
                const auto& r_it = ctx.telemetry.reg_iters;
                const auto& r_sc = ctx.telemetry.reg_scale_values;
                const auto& r_op = ctx.telemetry.reg_opacity_values;
                const auto& r_tv = ctx.telemetry.reg_tv_values;
                const auto& r_pp = ctx.telemetry.reg_ppisp_values;
                const size_t rn = std::min({r_it.size(), r_sc.size(), r_op.size(), r_tv.size(), r_pp.size()});
                if (rn == 0) {
                    ctx.plot_reg_iters.clear();
                    ctx.plot_reg_scale_ema.clear();
                    ctx.plot_reg_opacity_ema.clear();
                    ctx.plot_reg_tv_ema.clear();
                    ctx.plot_reg_ppisp_ema.clear();
                } else {
                    ctx.plot_reg_iters.assign(r_it.begin(), r_it.begin() + static_cast<ptrdiff_t>(rn));
                    telemetry::computeSeriesEma(std::span<const float>(r_sc.data(), rn), kRegEmaAlpha, ctx.plot_reg_scale_ema);
                    telemetry::computeSeriesEma(std::span<const float>(r_op.data(), rn), kRegEmaAlpha, ctx.plot_reg_opacity_ema);
                    telemetry::computeSeriesEma(std::span<const float>(r_tv.data(), rn), kRegEmaAlpha, ctx.plot_reg_tv_ema);
                    telemetry::computeSeriesEma(std::span<const float>(r_pp.data(), rn), kRegEmaAlpha, ctx.plot_reg_ppisp_ema);
                }
            }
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
            ImAxis y_axis = ImAxis_Y1) {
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
                if (!std::isfinite(xs[i]) || !std::isfinite(ys[i])) {
                    flush();
                    continue;
                }
                seg.push_back(ImPlot::PlotToPixels(static_cast<double>(xs[i]), static_cast<double>(ys[i]), ImAxis_X1, y_axis));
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
            ImAxis y_axis = ImAxis_Y1) {
            const size_t n = std::min(xs.size(), ys.size());
            if (!dl || n < 2 || alpha <= 0.001f)
                return;

            const float y_base_px = ImPlot::PlotToPixels(0.0, y_base, ImAxis_X1, y_axis).y;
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
                if (!std::isfinite(xs[i]) || !std::isfinite(ys[i])) {
                    flush();
                    have_prev = false;
                    continue;
                }
                const ImVec2 cur_px =
                    ImPlot::PlotToPixels(static_cast<double>(xs[i]), static_cast<double>(ys[i]), ImAxis_X1, y_axis);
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

        void drawPlotCrosshairAndDot(
            ImDrawList* dl,
            double x_val,
            double y_val,
            const ImVec4& dot_color,
            float dpi,
            ImAxis y_axis = ImAxis_Y1) {
            if (!dl || !std::isfinite(x_val) || !std::isfinite(y_val))
                return;
            const ImVec2 pmin = ImPlot::GetPlotPos();
            const ImVec2 psz = ImPlot::GetPlotSize();
            const ImVec2 pt = ImPlot::PlotToPixels(x_val, y_val, ImAxis_X1, y_axis);
            dl->AddLine(ImVec2(pt.x, pmin.y), ImVec2(pt.x, pmin.y + psz.y), IM_COL32(255, 255, 255, 42), 1.0f);
            dl->AddCircleFilled(pt, 4.8f * dpi, ImGui::ColorConvertFloat4ToU32(ImVec4(dot_color.x, dot_color.y, dot_color.z, 0.25f)), 16);
            dl->AddCircleFilled(pt, 2.8f * dpi, ImGui::ColorConvertFloat4ToU32(dot_color), 16);
            dl->AddCircle(pt, 2.8f * dpi, IM_COL32(13, 15, 17, 220), 16, 1.0f);
        }

        float subToggleChipWidth(const char* label, float dpi) {
            const char* hash = std::strstr(label, "##");
            const char* text_end = hash ? hash : (label + std::strlen(label));
            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
            const float text_w = ImGui::CalcTextSize(label, text_end).x;
            ImGui::PopFont();
            return (6.0f * 2.0f + 2.6f * 2.0f + 4.5f) * dpi + text_w;
        }

        void drawSubToggleChip(const char* label, bool* val, const ImVec4& col, float dpi) {
            const bool on = *val;
            const char* hash = std::strstr(label, "##");
            const char* text_end = hash ? hash : (label + std::strlen(label));
            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
            const ImVec2 tsz = ImGui::CalcTextSize(label, text_end);
            const float dot_r = 2.6f * dpi;
            const float pad_x = 6.0f * dpi;
            const float gap = 4.5f * dpi;
            const float w = pad_x * 2.0f + dot_r * 2.0f + gap + tsz.x;
            const float h = ImGui::GetTextLineHeight() + 4.0f * dpi;

            const ImVec2 pmin = ImGui::GetCursorScreenPos();
            const ImVec2 pmax(pmin.x + w, pmin.y + h);
            ImGui::PushID(label);
            const bool clicked = ImGui::InvisibleButton("##chip", ImVec2(w, h));
            const bool hovered = ImGui::IsItemHovered();
            if (hovered)
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            if (clicked)
                *val = !*val;

            ImDrawList* dl = ImGui::GetWindowDrawList();
            const float r = 4.0f * dpi;
            const ImVec4 bg = on ? ImVec4(col.x, col.y, col.z, hovered ? 0.24f : 0.16f)
                                 : (hovered ? theme::colors::kBgInteractive : theme::colors::kBgElevated);
            const ImVec4 brd = on ? ImVec4(col.x, col.y, col.z, 0.42f) : theme::colors::kBorderSubtle;
            dl->AddRectFilled(pmin, pmax, theme::colors::u32(bg), r);
            dl->AddRect(pmin, pmax, theme::colors::u32(brd), r, 0, 1.0f);

            const float cy = (pmin.y + pmax.y) * 0.5f;
            const ImVec4 dot_col = on ? col : ImVec4(col.x, col.y, col.z, 0.45f);
            dl->AddCircleFilled(ImVec2(pmin.x + pad_x + dot_r, cy), dot_r, theme::colors::u32(dot_col), 10);
            dl->AddText(ImVec2(pmin.x + pad_x + dot_r * 2.0f + gap, std::floor(cy - tsz.y * 0.5f + 0.5f)),
                        theme::colors::u32(on ? theme::colors::kTextPrimary : theme::colors::kTextMuted),
                        label, text_end);
            ImGui::PopID();
            ImGui::PopFont();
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
            if (opt.sb_lobes > 0) {
                raw_nodes.push_back({opt.sb_start_iter, std::format("SB 解锁 {}", opt.sb_start_iter), "Spherical Beta 镜面高光解锁"});
            }
            if (opt.use_exposure_correction && opt.exposure_correction_grid_start_iter >= 0) {
                raw_nodes.push_back({opt.exposure_correction_grid_start_iter,
                                     std::format("外观网格 {}", opt.exposure_correction_grid_start_iter),
                                     "双边曝光残差网格开启"});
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
            const auto& raw = ctx.plot_loss_raw;
            const auto& ema = ctx.plot_loss_ema;
            const auto& r_it = ctx.plot_reg_iters;
            const auto& r_sc = ctx.plot_reg_scale_ema;
            const auto& r_op = ctx.plot_reg_opacity_ema;
            const auto& r_tv = ctx.plot_reg_tv_ema;
            const auto& r_pp = ctx.plot_reg_ppisp_ema;
            const auto& evals = ctx.telemetry.eval_history;

            const float avail_w = ImGui::GetContentRegionAvail().x;
            const float avail_h = std::max(64.0f * dpi, ImGui::GetContentRegionAvail().y);
            const float gap = 8.0f * dpi;
            const float col_w = std::max(120.0f * dpi, (avail_w - gap * 2.0f) / 3.0f);

            auto beginCard = [&](const char* id) {
                ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::colors::kBgCanvas);
                ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 5.0f * dpi);
                ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.0f * dpi, 6.0f * dpi));
                ImGui::BeginChild(id, ImVec2(col_w, avail_h), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);
            };
            auto endCard = []() {
                ImGui::EndChild();
                ImGui::PopStyleVar(2);
                ImGui::PopStyleColor();
            };

            constexpr ImPlotFlags kBasePlotFlags =
                ImPlotFlags_NoLegend | ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect | ImPlotFlags_NoMouseText;

            // Chart 1: Total Loss + Toggleable Reg Terms (Y2 axis)
            beginCard("##ChartLoss");
            {
                const float right_edge_screen = ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x;
                ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ImGui::GetStyle().ItemSpacing.x, 3.0f * dpi));
                ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                const float hdr_y = ImGui::GetCursorPosY();
                const float text_off_y = 2.0f * dpi;
                ImGui::SetCursorPosY(hdr_y + text_off_y);
                ImGui::TextColored(theme::colors::kTextSecondary, "Loss");
                ImGui::SameLine(0.0f, 6.0f * dpi);
                {
                    const ImVec2 sw_pos = ImGui::GetCursorScreenPos();
                    const float cy = sw_pos.y + text_off_y + ImGui::GetTextLineHeight() * 0.5f;
                    ImGui::GetWindowDrawList()->AddLine(
                        ImVec2(sw_pos.x, cy), ImVec2(sw_pos.x + 10.0f * dpi, cy),
                        theme::colors::u32(theme::colors::kAccent), 2.0f * dpi);
                    ImGui::Dummy(ImVec2(12.0f * dpi, ImGui::GetTextLineHeight() + 4.0f * dpi));
                    ImGui::SameLine(0.0f, 3.0f * dpi);
                    ImGui::SetCursorPosY(hdr_y + text_off_y);
                    ImGui::TextColored(theme::colors::kTextMuted, "Total");
                }
                ImGui::PopFont();

                const float chip_gap = 3.0f * dpi;
                bool first_chip = true;
                auto placeChip = [&](const char* lbl, bool* val, const ImVec4& col) {
                    const float w = subToggleChipWidth(lbl, dpi);
                    const float cg = first_chip ? (6.0f * dpi) : chip_gap;
                    if (ImGui::GetItemRectMax().x + cg + w <= right_edge_screen + 0.5f) {
                        ImGui::SameLine(0.0f, cg);
                    }
                    first_chip = false;
                    drawSubToggleChip(lbl, val, col, dpi);
                };

                placeChip("Scale##rs", &ctx.plot_reg_scale, theme::colors::kInfo);
                placeChip("Opacity##ro", &ctx.plot_reg_opacity, theme::colors::kSeriesViolet);
                placeChip("TV##rtv", &ctx.plot_reg_tv, theme::colors::kWarning);
                placeChip("PPISP##rpp", &ctx.plot_reg_ppisp, theme::colors::kDanger);
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                    ImGui::SetTooltip("正则项绘制在右侧副 Y 轴 (EMA 平滑)，避免量纲差异压扁主 Loss 曲线");
                }
                ImGui::PopStyleVar();

                if (iters.empty()) {
                    const char* msg = "开始训练后显示 Loss 与正则项曲线";
                    const ImVec2 sz = ImGui::CalcTextSize(msg);
                    const ImVec2 box = ImGui::GetContentRegionAvail();
                    ImGui::SetCursorPos(ImVec2(ImGui::GetCursorPosX() + std::max(0.0f, (box.x - sz.x) * 0.5f),
                                               ImGui::GetCursorPosY() + std::max(0.0f, (box.y - sz.y) * 0.45f)));
                    ImGui::TextColored(theme::colors::kTextMuted, "%s", msg);
                } else if (ImPlot::BeginPlot("##DockLossPlot",
                                             ImVec2(-1.0f, std::max(56.0f * dpi, ImGui::GetContentRegionAvail().y)),
                                             kBasePlotFlags)) {
                    const size_t n = iters.size();
                    const bool has_ema = (ema.size() == n);
                    const bool any_reg_on =
                        !r_it.empty() && (ctx.plot_reg_scale || ctx.plot_reg_opacity || ctx.plot_reg_tv || ctx.plot_reg_ppisp);

                    const double x0 = static_cast<double>(iters.front());
                    const double x1 = std::max(x0 + 1.0, static_cast<double>(iters.back()));

                    telemetry::AxisRange y1_range = telemetry::computePaddedRange(
                        has_ema ? std::span<const float>(ema) : std::span<const float>(raw), 0.10, 0.01, 0.0);
                    y1_range = telemetry::mergeRanges(y1_range, telemetry::computePaddedRange(raw, 0.06, 0.01, 0.0));
                    if (!y1_range.valid)
                        y1_range = telemetry::AxisRange{0.0, 1.0, true};

                    ImPlot::SetupAxis(ImAxis_X1, nullptr, ImPlotAxisFlags_NoHighlight);
                    ImPlot::SetupAxisFormat(ImAxis_X1, telemetry::formatIterTick);
                    ImPlot::SetupAxisLimits(ImAxis_X1, x0, x1, ImPlotCond_Always);

                    ImPlot::SetupAxis(ImAxis_Y1, nullptr, ImPlotAxisFlags_NoHighlight);
                    ImPlot::SetupAxisLimits(ImAxis_Y1, y1_range.min_val, y1_range.max_val, ImPlotCond_Always);

                    if (any_reg_on) {
                        telemetry::AxisRange y2_range{};
                        if (ctx.plot_reg_scale)
                            y2_range = telemetry::mergeRanges(y2_range, telemetry::computePaddedRange(r_sc, 0.12, 0.001, 0.0));
                        if (ctx.plot_reg_opacity)
                            y2_range = telemetry::mergeRanges(y2_range, telemetry::computePaddedRange(r_op, 0.12, 0.001, 0.0));
                        if (ctx.plot_reg_tv)
                            y2_range = telemetry::mergeRanges(y2_range, telemetry::computePaddedRange(r_tv, 0.12, 0.001, 0.0));
                        if (ctx.plot_reg_ppisp)
                            y2_range = telemetry::mergeRanges(y2_range, telemetry::computePaddedRange(r_pp, 0.12, 0.001, 0.0));
                        if (!y2_range.valid)
                            y2_range = telemetry::AxisRange{0.0, 0.05, true};
                        ImPlot::SetupAxis(ImAxis_Y2, nullptr,
                                          ImPlotAxisFlags_Opposite | ImPlotAxisFlags_NoGridLines | ImPlotAxisFlags_NoHighlight);
                        ImPlot::SetupAxisLimits(ImAxis_Y2, y2_range.min_val, y2_range.max_val, ImPlotCond_Always);
                    }

                    ImPlot::SetupFinish();
                    ImDrawList* dl = ImPlot::GetPlotDrawList();
                    ImPlot::PushPlotClipRect();
                    {
                        if (has_ema)
                            drawPlotShadedArea(dl, iters, ema, y1_range.min_val, theme::colors::kAccent, 0.10f);
                        drawPlotPolylineAA(dl, iters, raw,
                                           ImVec4(theme::colors::kAccent.x, theme::colors::kAccent.y, theme::colors::kAccent.z, 0.24f),
                                           1.0f * dpi);
                        if (has_ema)
                            drawPlotPolylineAA(dl, iters, ema, theme::colors::kAccent, 1.8f * dpi);
                        if (any_reg_on) {
                            auto draw_reg = [&](bool on, const std::vector<float>& ys, const ImVec4& col) {
                                if (on && ys.size() == r_it.size()) {
                                    drawPlotPolylineAA(dl, r_it, ys, ImVec4(col.x, col.y, col.z, 0.88f), 1.3f * dpi, ImAxis_Y2);
                                }
                            };
                            draw_reg(ctx.plot_reg_scale, r_sc, theme::colors::kInfo);
                            draw_reg(ctx.plot_reg_opacity, r_op, theme::colors::kSeriesViolet);
                            draw_reg(ctx.plot_reg_tv, r_tv, theme::colors::kWarning);
                            draw_reg(ctx.plot_reg_ppisp, r_pp, theme::colors::kDanger);
                        }

                        if (ImPlot::IsPlotHovered() && n > 0) {
                            const ImPlotPoint mp = ImPlot::GetPlotMousePos(ImAxis_X1, ImAxis_Y1);
                            const auto it = std::lower_bound(iters.begin(), iters.end(), static_cast<float>(mp.x));
                            size_t idx = std::min(static_cast<size_t>(std::distance(iters.begin(), it)), n - 1);
                            if (idx > 0 && std::abs(iters[idx - 1] - static_cast<float>(mp.x)) < std::abs(iters[idx] - static_cast<float>(mp.x))) {
                                --idx;
                            }
                            const float ema_v = has_ema ? ema[idx] : raw[idx];
                            drawPlotCrosshairAndDot(dl, iters[idx], ema_v, theme::colors::kAccent, dpi);
                            std::string tip = std::format("步数 {:.0f}\nLoss {:.5f} (EMA {:.5f})", iters[idx], raw[idx], ema_v);
                            if (!r_it.empty()) {
                                const auto rit = std::lower_bound(r_it.begin(), r_it.end(), iters[idx]);
                                size_t ridx = std::min(static_cast<size_t>(std::distance(r_it.begin(), rit)), r_it.size() - 1);
                                if (ridx > 0 && std::abs(r_it[ridx - 1] - iters[idx]) < std::abs(r_it[ridx] - iters[idx]))
                                    --ridx;
                                tip += std::format("\nScale {:.4f} · Opac {:.4f}\nTV {:.4f} · PPISP {:.4f}",
                                                   r_sc[ridx], r_op[ridx], r_tv[ridx], r_pp[ridx]);
                            }
                            ImGui::SetTooltip("%s", tip.c_str());
                        }
                    }
                    ImPlot::PopPlotClipRect();
                    ImPlot::EndPlot();
                }
            }
            endCard();

            ImGui::SameLine(0.0f, gap);

            // Chart 2: Eval History (PSNR / SSIM / FLIP / LPIPS)
            beginCard("##ChartEval");
            {
                bool any_flip = ctx.stats.last_eval.has_value() && ctx.stats.last_eval->flip.has_value();
                bool any_lpips = ctx.stats.last_eval.has_value() && ctx.stats.last_eval->lpips.has_value();
                for (const auto& pt : evals) {
                    if (pt.flip.has_value() && std::isfinite(*pt.flip))
                        any_flip = true;
                    if (pt.lpips.has_value() && std::isfinite(*pt.lpips))
                        any_lpips = true;
                }
                const bool eval_enabled[4] = {true, true, any_flip, any_lpips};
                constexpr const char* kEvalDisabledTips[4] = {
                    nullptr,
                    nullptr,
                    "当前训练未启用或尚未产出 FLIP 感知指标",
                    "当前训练未启用或尚未产出 LPIPS 感知指标",
                };
                ctx.plot_eval_metric = std::clamp(ctx.plot_eval_metric, 0, 3);
                if (!eval_enabled[ctx.plot_eval_metric])
                    ctx.plot_eval_metric = 0;

                const int metric_sel = ctx.plot_eval_metric;
                const ImVec4 metric_col = (metric_sel == 0) ? theme::colors::kInfo
                                          : (metric_sel == 1) ? theme::colors::kSuccess
                                          : (metric_sel == 2) ? theme::colors::kWarning
                                                              : theme::colors::kAccent;

                ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                ImGui::TextColored(theme::colors::kTextSecondary, "验证集 Eval");
                ImGui::PopFont();
                if (ctx.stats.last_eval.has_value()) {
                    const auto& le = *ctx.stats.last_eval;
                    std::string ev_s;
                    if (metric_sel == 0)
                        ev_s = std::format("{:.2f} dB", le.psnr);
                    else if (metric_sel == 1)
                        ev_s = std::format("SSIM {:.4f}", le.ssim);
                    else if (metric_sel == 2 && le.flip.has_value())
                        ev_s = std::format("FLIP {:.4f}", *le.flip);
                    else if (metric_sel == 3 && le.lpips.has_value())
                        ev_s = std::format("LPIPS {:.4f}", *le.lpips);
                    if (!ev_s.empty()) {
                        if (ctx.fonts.mono)
                            ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                        else
                            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                        const float ew = ImGui::CalcTextSize(ev_s.c_str()).x;
                        ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 6.0f, ImGui::GetWindowContentRegionMax().x - ew));
                        ImGui::TextColored(metric_col, "%s", ev_s.c_str());
                        ImGui::PopFont();
                    }
                }

                {
                    constexpr const char* kMetricLbls[4] = {"PSNR", "SSIM", "FLIP", "LPIPS"};
                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                    const float seg_h = ImGui::GetTextLineHeight() + 6.0f * dpi;
                    theme::segmentedToggle("##EvalMetricSeg", kMetricLbls, 4, &ctx.plot_eval_metric,
                                           seg_h, eval_enabled, kEvalDisabledTips, ImGui::GetContentRegionAvail().x);
                    ImGui::PopFont();
                }

                if (evals.empty()) {
                    const bool active_or_finished =
                        ctx.stats.state == app::SessionState::Training ||
                        ctx.stats.state == app::SessionState::Paused ||
                        ctx.stats.state == app::SessionState::Completed ||
                        ctx.stats.state == app::SessionState::Stopped;
                    const app::EvalMode em = active_or_finished ? ctx.stats.eval_mode : ctx.run_options.eval_mode;
                    const int eval_iv = active_or_finished ? ctx.stats.eval_interval : ctx.run_options.eval_interval;
                    std::string msg;
                    if (em == app::EvalMode::Off)
                        msg = "当前已关闭评估（如需训练后手动评估，请改选“仅最终评估”或在启动前开启评估）";
                    else if (em == app::EvalMode::FinalOnly || eval_iv <= 0)
                        msg = "将在训练结束时记录最终 Eval 指标";
                    else
                        msg = std::format("每 {} 步与结束时记录 Eval 趋势", theme::formatCount(eval_iv));
                    const ImVec2 box = ImGui::GetContentRegionAvail();
                    const std::string disp = truncateUtf8ToWidth(msg, std::max(40.0f, box.x - 8.0f * dpi));
                    const ImVec2 sz = ImGui::CalcTextSize(disp.c_str());
                    ImGui::SetCursorPos(ImVec2(ImGui::GetCursorPosX() + std::max(0.0f, (box.x - sz.x) * 0.5f),
                                               ImGui::GetCursorPosY() + std::max(0.0f, (box.y - sz.y) * 0.45f)));
                    ImGui::TextColored(theme::colors::kTextMuted, "%s", disp.c_str());
                } else if (ImPlot::BeginPlot("##DockEvalPlot",
                                             ImVec2(-1.0f, std::max(56.0f * dpi, ImGui::GetContentRegionAvail().y)),
                                             kBasePlotFlags)) {
                    std::vector<float> ex, ey;
                    std::vector<size_t> orig_idx;
                    ex.reserve(evals.size());
                    ey.reserve(evals.size());
                    orig_idx.reserve(evals.size());
                    for (size_t i = 0; i < evals.size(); ++i) {
                        const auto& pt = evals[i];
                        float val = pt.psnr;
                        bool ok = std::isfinite(val);
                        if (metric_sel == 1) {
                            val = pt.ssim;
                            ok = std::isfinite(val);
                        } else if (metric_sel == 2) {
                            ok = pt.flip.has_value() && std::isfinite(*pt.flip);
                            if (ok)
                                val = *pt.flip;
                        } else if (metric_sel == 3) {
                            ok = pt.lpips.has_value() && std::isfinite(*pt.lpips);
                            if (ok)
                                val = *pt.lpips;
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
                    double x0 = 0.0;
                    double x1 = total_it;
                    if (ex.size() >= 2) {
                        x0 = static_cast<double>(ex.front());
                        x1 = std::max(x0 + 1.0, static_cast<double>(ex.back()));
                        const double xpad = std::max(100.0, (x1 - x0) * 0.06);
                        x0 = std::max(0.0, x0 - xpad);
                        x1 += xpad;
                    } else if (ex.size() == 1) {
                        x0 = 0.0;
                        x1 = std::max(total_it, static_cast<double>(ex[0]) * 1.25);
                    }

                    const double min_half = (metric_sel == 0) ? 1.5 : 0.05;
                    const std::optional<double> clamp_lo = (metric_sel == 0) ? std::nullopt : std::optional<double>(0.0);
                    auto y_range = telemetry::computePaddedRange(ey, 0.14, min_half, clamp_lo);
                    if (!y_range.valid) {
                        y_range = (metric_sel == 0) ? telemetry::AxisRange{15.0, 35.0, true}
                                                    : telemetry::AxisRange{0.0, 1.0, true};
                    }

                    ImPlot::SetupAxis(ImAxis_X1, nullptr, ImPlotAxisFlags_NoHighlight);
                    ImPlot::SetupAxisFormat(ImAxis_X1, telemetry::formatIterTick);
                    ImPlot::SetupAxisLimits(ImAxis_X1, x0, x1, ImPlotCond_Always);
                    ImPlot::SetupAxis(ImAxis_Y1, nullptr, ImPlotAxisFlags_NoHighlight);
                    ImPlot::SetupAxisLimits(ImAxis_Y1, y_range.min_val, y_range.max_val, ImPlotCond_Always);
                    ImPlot::SetupFinish();

                    ImDrawList* dl = ImPlot::GetPlotDrawList();
                    ImPlot::PushPlotClipRect();
                    if (!ex.empty()) {
                        if (ex.size() == 1) {
                            drawPlotHLineDashed(dl, ey[0], ImVec4(metric_col.x, metric_col.y, metric_col.z, 0.45f), 1.0f, dpi);
                            const ImVec2 pt = ImPlot::PlotToPixels(ex[0], ey[0], ImAxis_X1, ImAxis_Y1);
                            dl->AddCircleFilled(pt, 7.0f * dpi, ImGui::ColorConvertFloat4ToU32(ImVec4(metric_col.x, metric_col.y, metric_col.z, 0.22f)), 20);
                            dl->AddCircleFilled(pt, 4.0f * dpi, ImGui::ColorConvertFloat4ToU32(metric_col), 20);
                            dl->AddCircle(pt, 4.0f * dpi, IM_COL32(13, 15, 17, 230), 20, 1.2f);
                            const std::string lbl = (metric_sel == 0)
                                                        ? std::format("{:.2f} dB", ey[0])
                                                        : std::format("{:.4f}", ey[0]);
                            if (ctx.fonts.mono)
                                ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                            else
                                ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                            const ImVec2 lsz = ImGui::CalcTextSize(lbl.c_str());
                            const ImVec2 pmax(ImPlot::GetPlotPos().x + ImPlot::GetPlotSize().x,
                                              ImPlot::GetPlotPos().y + ImPlot::GetPlotSize().y);
                            const float tx = (pt.x + 10.0f * dpi + lsz.x < pmax.x) ? (pt.x + 10.0f * dpi) : (pt.x - lsz.x - 10.0f * dpi);
                            const float ty = std::clamp(pt.y - lsz.y * 0.5f, ImPlot::GetPlotPos().y + 4.0f * dpi, pmax.y - lsz.y - 4.0f * dpi);
                            dl->AddText(ImVec2(tx, ty), ImGui::ColorConvertFloat4ToU32(metric_col), lbl.c_str());
                            ImGui::PopFont();
                        } else {
                            drawPlotShadedArea(dl, ex, ey, y_range.min_val, metric_col, 0.08f);
                            drawPlotPolylineAA(dl, ex, ey, metric_col, 2.0f * dpi);
                            for (size_t i = 0; i < ex.size(); ++i) {
                                const ImVec2 pt = ImPlot::PlotToPixels(ex[i], ey[i], ImAxis_X1, ImAxis_Y1);
                                dl->AddCircleFilled(pt, 3.6f * dpi, ImGui::ColorConvertFloat4ToU32(metric_col), 16);
                                dl->AddCircle(pt, 3.6f * dpi, IM_COL32(13, 15, 17, 230), 16, 1.1f);
                            }
                        }

                        if (ImPlot::IsPlotHovered()) {
                            const ImPlotPoint mp = ImPlot::GetPlotMousePos(ImAxis_X1, ImAxis_Y1);
                            size_t best_k = 0;
                            float best_d = 1e30f;
                            for (size_t k = 0; k < ex.size(); ++k) {
                                const float d = std::abs(ex[k] - static_cast<float>(mp.x));
                                if (d < best_d) {
                                    best_d = d;
                                    best_k = k;
                                }
                            }
                            drawPlotCrosshairAndDot(dl, ex[best_k], ey[best_k], metric_col, dpi);
                            const auto& pt = evals[orig_idx[best_k]];
                            std::string tip = std::format("Iter {}\nPSNR {:.2f} dB · SSIM {:.4f}", pt.iter, pt.psnr, pt.ssim);
                            if (pt.flip.has_value())
                                tip += std::format("\nFLIP {:.4f}", *pt.flip);
                            if (pt.lpips.has_value())
                                tip += std::format(" · LPIPS {:.4f}", *pt.lpips);
                            if (pt.depth_absrel.has_value())
                                tip += std::format("\nDepth AbsRel {:.4f}", *pt.depth_absrel);
                            if (pt.normal_angle_deg.has_value())
                                tip += std::format(" · Normal {:.1f}°", *pt.normal_angle_deg);
                            if (pt.num_gaussians > 0)
                                tip += std::format("\n高斯数量 {}", theme::formatCount(pt.num_gaussians));
                            ImGui::SetTooltip("%s", tip.c_str());
                        }
                    }
                    ImPlot::PopPlotClipRect();
                    ImPlot::EndPlot();
                }
            }
            endCard();

            ImGui::SameLine(0.0f, gap);

            // Chart 3: Active Splats Growth (MRNF)
            beginCard("##ChartSplats");
            {
                ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                ImGui::TextColored(theme::colors::kTextSecondary, "活跃高斯 (MRNF)");
                ImGui::PopFont();
                const double cur_m = static_cast<double>(ctx.stats.splat_count) * 1.0e-6;
                const double cap_m = static_cast<double>(ctx.session.params().optimization.max_cap) * 1.0e-6;
                const int cap_pct = (cap_m > 1e-6) ? static_cast<int>(std::lround(std::clamp(cur_m / cap_m, 0.0, 9.99) * 100.0)) : 0;
                const std::string sp_s = (cap_m > 1e-6)
                                             ? std::format("{:.2f}M / {:.2f}M ({}%)", cur_m, cap_m, cap_pct)
                                             : std::format("{:.2f}M", cur_m);
                if (ctx.fonts.mono)
                    ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                else
                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                const float sw = ImGui::CalcTextSize(sp_s.c_str()).x;
                ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 6.0f, ImGui::GetWindowContentRegionMax().x - sw));
                ImGui::TextColored(theme::colors::kSuccess, "%s", sp_s.c_str());
                ImGui::PopFont();

                std::vector<float> fallback_it, fallback_m;
                const std::vector<float>* sx_ptr = &ctx.splat_hist_iters;
                const std::vector<float>* sy_ptr = &ctx.splat_hist_millions;
                if (sx_ptr->empty() && !evals.empty()) {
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
                    const ImVec2 sz = ImGui::CalcTextSize(msg);
                    const ImVec2 box = ImGui::GetContentRegionAvail();
                    ImGui::SetCursorPos(ImVec2(ImGui::GetCursorPosX() + std::max(0.0f, (box.x - sz.x) * 0.5f),
                                               ImGui::GetCursorPosY() + std::max(0.0f, (box.y - sz.y) * 0.45f)));
                    ImGui::TextColored(theme::colors::kTextMuted, "%s", msg);
                } else if (ImPlot::BeginPlot("##DockSplatPlot",
                                             ImVec2(-1.0f, std::max(56.0f * dpi, ImGui::GetContentRegionAvail().y)),
                                             kBasePlotFlags)) {
                    const size_t n = sx.size();
                    const double x0 = static_cast<double>(sx.front());
                    const double x1 = std::max(x0 + 1.0, static_cast<double>(sx.back()));
                    bool show_cap_line = false;
                    auto y_range = telemetry::computeMrnfRange(sy, cap_m, show_cap_line);
                    if (!y_range.valid)
                        y_range = telemetry::AxisRange{0.0, std::max(0.5, cap_m), true};

                    ImPlot::SetupAxis(ImAxis_X1, nullptr, ImPlotAxisFlags_NoHighlight);
                    ImPlot::SetupAxisFormat(ImAxis_X1, telemetry::formatIterTick);
                    ImPlot::SetupAxisLimits(ImAxis_X1, x0, x1, ImPlotCond_Always);
                    ImPlot::SetupAxis(ImAxis_Y1, nullptr, ImPlotAxisFlags_NoHighlight);
                    ImPlot::SetupAxisFormat(ImAxis_Y1, "%.2fM");
                    ImPlot::SetupAxisLimits(ImAxis_Y1, y_range.min_val, y_range.max_val, ImPlotCond_Always);
                    ImPlot::SetupFinish();

                    ImDrawList* dl = ImPlot::GetPlotDrawList();
                    ImPlot::PushPlotClipRect();
                    {
                        drawPlotShadedArea(dl, sx, sy, y_range.min_val, theme::colors::kSuccess, 0.10f, true);
                        if (show_cap_line) {
                            drawPlotHLineDashed(dl, cap_m, ImVec4(1.0f, 1.0f, 1.0f, 0.25f), 1.0f, dpi);
                            const float cap_py = ImPlot::PlotToPixels(x0, cap_m, ImAxis_X1, ImAxis_Y1).y;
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

                        if (ImPlot::IsPlotHovered() && n > 0) {
                            const ImPlotPoint mp = ImPlot::GetPlotMousePos(ImAxis_X1, ImAxis_Y1);
                            const auto it = std::lower_bound(sx.begin(), sx.end(), static_cast<float>(mp.x));
                            size_t idx = std::min(static_cast<size_t>(std::distance(sx.begin(), it)), n - 1);
                            if (idx > 0 && std::abs(sx[idx - 1] - static_cast<float>(mp.x)) < std::abs(sx[idx] - static_cast<float>(mp.x)))
                                --idx;
                            drawPlotCrosshairAndDot(dl, sx[idx], sy[idx], theme::colors::kSuccess, dpi);
                            if (cap_m > 1e-6) {
                                const double p = std::clamp(static_cast<double>(sy[idx]) / cap_m * 100.0, 0.0, 999.0);
                                ImGui::SetTooltip("步数 %.0f\n活跃高斯 %.3fM (%.1f%%)", sx[idx], sy[idx], p);
                            } else {
                                ImGui::SetTooltip("步数 %.0f\n活跃高斯 %.3fM", sx[idx], sy[idx]);
                            }
                        }
                    }
                    ImPlot::PopPlotClipRect();
                    ImPlot::EndPlot();
                }
            }
            endCard();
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
                    ctx.isDatasetScene() && (ctx.session.hasTrainer() || ps.timing_valid || st.iteration > 0);

                if (show_training_profiler) {
                    telemetry::StepTimingInput tin{};
                    tin.gpu_valid = ps.timing_valid;
                    tin.raster_fwd_ms = ps.raster_fwd_ms;
                    tin.loss_ms = ps.loss_ms;
                    tin.raster_bwd_ms = ps.raster_bwd_ms;
                    tin.optim_ms = ps.optim_ms;
                    tin.densify_amortized_ms = ps.densify_amortized_ms;
                    tin.gpu_step_total_ms = ps.total_ms;
                    tin.prefetch_wait_ms = ps.prefetch_wait_ms;
                    tin.wall_step_ms = (ps.wall_step_ms > 0.0)
                                           ? ps.wall_step_ms
                                           : (timing.effective_ips > 0.01 ? (1000.0 / timing.effective_ips) : 0.0);
                    const telemetry::StepTimingSummary ts = telemetry::buildStepTimingSummary(tin);

                    ImGui::TextColored(theme::colors::kTextSecondary, "训练耗时剖析");
                    {
                        std::string hdr_r;
                        if (timing.effective_ips > 0.01) {
                            const double step_ms = (ts.total_ms > 0.01) ? ts.total_ms : (1000.0 / timing.effective_ips);
                            hdr_r = std::format("{:.1f} it/s · {:.1f} ms/it", timing.effective_ips, step_ms);
                        } else if (ts.valid) {
                            hdr_r = std::format("{:.1f} ms/it", ts.total_ms);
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
                        const std::string run_s = std::format("{} / 剩 {} · {:.2f}M/{:.2f}M",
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
                                                    ? std::format("分辨率 {}×{} · {} · {}",
                                                                  ctx.last_render_w, ctx.last_render_h,
                                                                  ctx.render_settings.mip_filter ? "3DGUT Mip" : "No Mip",
                                                                  ctx.render_settings.enable_sb ? "SB 开" : "SH / 漫反射")
                                                    : "暂无视口帧统计";
                    ImGui::TextColored(theme::colors::kTextSecondary, "%s",
                                       truncateUtf8ToWidth(vp_meta, ImGui::GetContentRegionAvail().x).c_str());

                    const std::string mdl_meta =
                        ctx.isDatasetScene()
                            ? std::format("初始点云 {} · 上限 {} · 开始训练后显示单步 GPU/CPU 阶段耗时剖析",
                                          theme::formatCount(st.splat_count),
                                          theme::formatCount(ctx.session.params().optimization.max_cap))
                            : std::format("当前高斯 {} · 独立模型审片模式", theme::formatCount(st.splat_count));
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
                ctx.bottom_dock_height = 220.0f;
            } else if (act) {
                const float max_h = std::max(160.0f, ((vp->Size.y - 76.0f * dpi) * 0.45f) / dpi);
                ctx.bottom_dock_height = std::clamp(ctx.bottom_dock_height - ImGui::GetIO().MouseDelta.y / dpi, 160.0f, max_h);
            }
            ImGui::End();
            ImGui::PopStyleVar();
        }
    }

} // namespace geosun::splat::gui
