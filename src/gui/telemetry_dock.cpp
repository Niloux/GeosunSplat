/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/telemetry_dock.hpp"

#include "base/log.hpp"
#include "gui/app_context.hpp"
#include "gui/gui_helpers.hpp"
#include "gui/theme.hpp"

#include <imgui.h>
#include <implot.h>

#include <algorithm>
#include <cmath>
#include <format>
#include <string>
#include <string_view>
#include <vector>

namespace geosun::splat::gui {

namespace {

void refreshPlotCache(GuiAppContext& ctx) {
  const auto& iters = ctx.session.lossIters();
  const auto& raw = ctx.session.lossValues();
  const auto& ema = ctx.session.lossEmaValues();
  const auto& photo = ctx.session.photoLossValues();
  const auto& depth = ctx.session.depthLossValues();
  const auto& normal = ctx.session.normalLossValues();
  const auto& dist = ctx.session.distortionLossValues();
  const auto& reg = ctx.session.regLossValues();
  const auto& splats = ctx.session.splatCountValues();

  constexpr size_t kMaxPts = 1200;
  const size_t n = iters.size();
  const float last_it = n > 0 ? iters.back() : 0.0f;

  const double now_sec = ImGui::GetTime();
  if (n <= kMaxPts || raw.size() != n) {
    ctx.plot_src_count = n;
    ctx.plot_last_iter = last_it;
    ctx.plot_last_refresh_sec = now_sec;
    ctx.plot_iters.clear();
    return;
  }
  if (ctx.plot_src_count == n && ctx.plot_last_iter == last_it && ctx.plot_iters.size() == kMaxPts) {
    return;
  }
  if (ctx.stats.state == app::SessionState::Training &&
      ctx.plot_iters.size() == kMaxPts &&
      ctx.plot_src_count > kMaxPts &&
      (now_sec - ctx.plot_last_refresh_sec) < 0.20) {
    return;
  }

  ctx.plot_src_count = n;
  ctx.plot_last_iter = last_it;
  ctx.plot_last_refresh_sec = now_sec;
  const bool has_ema = (ema.size() == n);
  const bool has_sub = (photo.size() == n && depth.size() == n && normal.size() == n &&
                        dist.size() == n && reg.size() == n && splats.size() == n);

  ctx.plot_iters.resize(kMaxPts);
  ctx.plot_loss_raw.resize(kMaxPts);
  ctx.plot_loss_ema.resize(has_ema ? kMaxPts : 0);
  ctx.plot_photo.resize(has_sub ? kMaxPts : 0);
  ctx.plot_depth.resize(has_sub ? kMaxPts : 0);
  ctx.plot_normal.resize(has_sub ? kMaxPts : 0);
  ctx.plot_distortion.resize(has_sub ? kMaxPts : 0);
  ctx.plot_reg.resize(has_sub ? kMaxPts : 0);
  ctx.plot_splats_m.resize(has_sub ? kMaxPts : 0);

  auto assign_idx = [&](size_t dst, size_t src) {
    ctx.plot_iters[dst] = iters[src];
    ctx.plot_loss_raw[dst] = raw[src];
    if (has_ema) ctx.plot_loss_ema[dst] = ema[src];
    if (has_sub) {
      ctx.plot_photo[dst] = photo[src];
      ctx.plot_depth[dst] = depth[src];
      ctx.plot_normal[dst] = normal[src];
      ctx.plot_distortion[dst] = dist[src];
      ctx.plot_reg[dst] = reg[src];
      ctx.plot_splats_m[dst] = splats[src];
    }
  };
  assign_idx(0, 0);
  assign_idx(kMaxPts - 1, n - 1);

  const size_t inner_bins = kMaxPts - 2;
  const size_t inner_n = n - 2;
  for (size_t b = 0; b < inner_bins; ++b) {
    const size_t s = 1 + (b * inner_n) / inner_bins;
    const size_t e = std::max(s + 1, 1 + ((b + 1) * inner_n) / inner_bins);
    double sx = 0, sr = 0, se = 0, sp = 0, sd = 0, sn = 0, sdi = 0, srg = 0, ssp = 0;
    for (size_t i = s; i < e; ++i) {
      sx += iters[i];
      sr += raw[i];
      if (has_ema) se += ema[i];
      if (has_sub) {
        sp += photo[i];
        sd += depth[i];
        sn += normal[i];
        sdi += dist[i];
        srg += reg[i];
        ssp += splats[i];
      }
    }
    const double inv = 1.0 / static_cast<double>(e - s);
    ctx.plot_iters[b + 1] = static_cast<float>(sx * inv);
    ctx.plot_loss_raw[b + 1] = static_cast<float>(sr * inv);
    if (has_ema) ctx.plot_loss_ema[b + 1] = static_cast<float>(se * inv);
    if (has_sub) {
      ctx.plot_photo[b + 1] = static_cast<float>(sp * inv);
      ctx.plot_depth[b + 1] = static_cast<float>(sd * inv);
      ctx.plot_normal[b + 1] = static_cast<float>(sn * inv);
      ctx.plot_distortion[b + 1] = static_cast<float>(sdi * inv);
      ctx.plot_reg[b + 1] = static_cast<float>(srg * inv);
      ctx.plot_splats_m[b + 1] = static_cast<float>(ssp * inv);
    }
  }
}

void drawSubToggleChip(const char* label, bool* val, const ImVec4& col, float dpi) {
  const bool on = *val;
  ImGui::PushFont(nullptr, theme::kFontSizeSmall);
  const float w = ImGui::CalcTextSize(label).x + 10.0f * dpi;
  const float h = ImGui::GetTextLineHeight() + 4.0f * dpi;
  ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(5.0f * dpi, 2.0f * dpi));
  ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 4.0f * dpi);
  ImGui::PushStyleColor(ImGuiCol_Button, on ? ImVec4(col.x, col.y, col.z, 0.18f) : theme::colors::kBgElevated);
  ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(col.x, col.y, col.z, 0.28f));
  ImGui::PushStyleColor(ImGuiCol_Text, on ? col : theme::colors::kTextMuted);
  if (ImGui::Button(label, ImVec2(w, h))) {
    *val = !*val;
  }
  if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
  ImGui::PopStyleColor(3);
  ImGui::PopStyleVar(2);
  ImGui::PopFont();
}

void drawScheduleStrip(const GuiAppContext& ctx, float dpi, float right_reserve) {
  const auto& cfg = ctx.session.config();
  const int cur = ctx.stats.iteration;
  const int total = std::max(1, ctx.stats.total_iterations > 0 ? ctx.stats.total_iterations : cfg.iterations);

  struct RawNode {
    int iter = 0;
    std::string text;
  };
  std::vector<RawNode> raw_nodes;
  if (cfg.sb_lobes > 0) {
    raw_nodes.push_back({cfg.sb_start_iter, std::format("SB {}", cfg.sb_start_iter)});
  }
  if (cfg.use_exposure_correction) {
    raw_nodes.push_back({cfg.exposure_grid_start_iter, std::format("外观网格 {}", cfg.exposure_grid_start_iter)});
  }
  raw_nodes.push_back({cfg.grow_until_iter, std::format("停生长 {}", cfg.grow_until_iter)});
  raw_nodes.push_back({cfg.stop_refine, std::format("停致密 {}", cfg.stop_refine)});
  raw_nodes.push_back({total, std::format("终评 {}", total)});
  std::stable_sort(raw_nodes.begin(), raw_nodes.end(),
                   [](const RawNode& a, const RawNode& b) { return a.iter < b.iter; });

  struct Node {
    std::string text;
    ImVec4 col;
  };
  std::vector<Node> nodes;
  nodes.reserve(raw_nodes.size());
  for (size_t i = 0; i < raw_nodes.size(); ++i) {
    const int step_it = raw_nodes[i].iter;
    ImVec4 col = theme::colors::kTextMuted;
    if (cur > 0) {
      if (i + 1 < raw_nodes.size()) {
        const int next_it = raw_nodes[i + 1].iter;
        if (cur >= next_it && cur >= step_it) col = theme::colors::kSuccess;
        else if (cur >= step_it) col = theme::colors::kAccent;
      } else {
        if (cur >= step_it) col = theme::colors::kSuccess;
      }
    }
    nodes.push_back({raw_nodes[i].text, col});
  }

  if (ctx.fonts.mono) ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
  else ImGui::PushFont(nullptr, theme::kFontSizeSmall);

  float total_w = 0.0f;
  const float sep_w = ImGui::CalcTextSize(" > ").x;
  for (size_t i = 0; i < nodes.size(); ++i) {
    total_w += ImGui::CalcTextSize(nodes[i].text.c_str()).x;
    if (i + 1 < nodes.size()) total_w += sep_w;
  }

  const float right_x = ImGui::GetWindowContentRegionMax().x - right_reserve - total_w;
  if (right_x > ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x + 16.0f * dpi) {
    ImGui::SameLine(right_x);
    ImGui::AlignTextToFramePadding();
    for (size_t i = 0; i < nodes.size(); ++i) {
      if (i > 0) {
        ImGui::SameLine(0.0f, 0.0f);
        ImGui::TextColored(theme::colors::kTextMuted, " > ");
        ImGui::SameLine(0.0f, 0.0f);
      }
      ImGui::TextColored(nodes[i].col, "%s", nodes[i].text.c_str());
    }
  }
  ImGui::PopFont();
}

void drawCurvesTab(GuiAppContext& ctx, float dpi) {
  refreshPlotCache(ctx);
  const auto& src_iters = ctx.session.lossIters();
  const bool use_cache = !ctx.plot_iters.empty();
  const auto& iters = use_cache ? ctx.plot_iters : src_iters;
  const auto& raw = use_cache ? ctx.plot_loss_raw : ctx.session.lossValues();
  const auto& ema = use_cache ? ctx.plot_loss_ema : ctx.session.lossEmaValues();
  const auto& photo = use_cache ? ctx.plot_photo : ctx.session.photoLossValues();
  const auto& depth = use_cache ? ctx.plot_depth : ctx.session.depthLossValues();
  const auto& normal = use_cache ? ctx.plot_normal : ctx.session.normalLossValues();
  const auto& dist = use_cache ? ctx.plot_distortion : ctx.session.distortionLossValues();
  const auto& reg = use_cache ? ctx.plot_reg : ctx.session.regLossValues();
  const auto& splats = use_cache ? ctx.plot_splats_m : ctx.session.splatCountValues();
  const auto& evals = ctx.session.evalHistory();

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

  // Chart 1: Total & Sub Losses
  beginCard("##ChartLoss");
  {
    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
    ImGui::TextColored(theme::colors::kTextSecondary, "Loss 曲线");
    ImGui::PopFont();
    ImGui::SameLine(0.0f, 6.0f * dpi);
    drawSubToggleChip("光度##sp", &ctx.plot_sub_photo, theme::colors::kTextPrimary, dpi);
    ImGui::SameLine(0.0f, 3.0f * dpi);
    drawSubToggleChip("深度##sd", &ctx.plot_sub_depth, theme::colors::kInfo, dpi);
    ImGui::SameLine(0.0f, 3.0f * dpi);
    drawSubToggleChip("法向##sn", &ctx.plot_sub_normal, theme::colors::kSeriesViolet, dpi);
    ImGui::SameLine(0.0f, 3.0f * dpi);
    drawSubToggleChip("畸变##sdi", &ctx.plot_sub_distortion, theme::colors::kWarning, dpi);
    ImGui::SameLine(0.0f, 3.0f * dpi);
    drawSubToggleChip("正则##srg", &ctx.plot_sub_reg, theme::colors::kDanger, dpi);

    if (iters.empty()) {
      const char* msg = "开始训练后显示 Loss 与分项曲线";
      const ImVec2 sz = ImGui::CalcTextSize(msg);
      const ImVec2 box = ImGui::GetContentRegionAvail();
      ImGui::SetCursorPos(ImVec2(ImGui::GetCursorPosX() + std::max(0.0f, (box.x - sz.x) * 0.5f),
                                 ImGui::GetCursorPosY() + std::max(0.0f, (box.y - sz.y) * 0.45f)));
      ImGui::TextColored(theme::colors::kTextMuted, "%s", msg);
    } else if (ImPlot::BeginPlot("##DockLossPlot", ImVec2(-1.0f, -1.0f),
                                 ImPlotFlags_NoLegend | ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect)) {
      ImPlot::SetupAxes(nullptr, nullptr, ImPlotAxisFlags_AutoFit | ImPlotAxisFlags_NoTickLabels, ImPlotAxisFlags_AutoFit);
      const int cnt = static_cast<int>(iters.size());
      if (ema.size() == iters.size()) {
        ImPlotSpec shade;
        shade.FillColor = theme::colors::kAccent;
        shade.FillAlpha = 0.12f;
        ImPlot::PlotShaded("Fill", iters.data(), ema.data(), cnt, 0.0, shade);
      }
      if (raw.size() == iters.size()) {
        ImPlotSpec raw_s;
        raw_s.LineColor = ImVec4(theme::colors::kAccent.x, theme::colors::kAccent.y, theme::colors::kAccent.z, 0.28f);
        raw_s.LineWeight = 1.0f;
        ImPlot::PlotLine("Raw", iters.data(), raw.data(), cnt, raw_s);
      }
      if (ema.size() == iters.size()) {
        ImPlotSpec ema_s;
        ema_s.LineColor = theme::colors::kAccent;
        ema_s.LineWeight = 1.8f;
        ImPlot::PlotLine("EMA", iters.data(), ema.data(), cnt, ema_s);
      }
      auto plot_sub = [&](bool on, const std::vector<float>& ys, const char* name, const ImVec4& col) {
        if (on && ys.size() == iters.size()) {
          ImPlotSpec sp;
          sp.LineColor = ImVec4(col.x, col.y, col.z, 0.85f);
          sp.LineWeight = 1.25f;
          ImPlot::PlotLine(name, iters.data(), ys.data(), cnt, sp);
        }
      };
      plot_sub(ctx.plot_sub_photo, photo, "Photo", theme::colors::kTextPrimary);
      plot_sub(ctx.plot_sub_depth, depth, "Depth", theme::colors::kInfo);
      plot_sub(ctx.plot_sub_normal, normal, "Normal", theme::colors::kSeriesViolet);
      plot_sub(ctx.plot_sub_distortion, dist, "Dist", theme::colors::kWarning);
      plot_sub(ctx.plot_sub_reg, reg, "Reg", theme::colors::kDanger);

      if (ImPlot::IsPlotHovered() && cnt > 0) {
        const ImPlotPoint mp = ImPlot::GetPlotMousePos();
        const auto it = std::lower_bound(iters.begin(), iters.end(), static_cast<float>(mp.x));
        size_t idx = std::min(static_cast<size_t>(std::distance(iters.begin(), it)), iters.size() - 1);
        const float ema_v = idx < ema.size() ? ema[idx] : raw[idx];
        if (photo.size() == iters.size()) {
          ImGui::SetTooltip("步数 %.0f\nTotal %.5f (EMA %.5f)\n光度 %.5f · 深度 %.5f · 法向 %.5f",
                            iters[idx], raw[idx], ema_v, photo[idx], depth[idx], normal[idx]);
        } else {
          ImGui::SetTooltip("步数 %.0f\nLoss %.5f (EMA %.5f)", iters[idx], raw[idx], ema_v);
        }
      }
      ImPlot::EndPlot();
    }
  }
  endCard();

  ImGui::SameLine(0.0f, gap);

  // Chart 2: Eval Multi-Metric History (PSNR / FLIP / LPIPS / DISTS)
  beginCard("##ChartEval");
  {
    static constexpr const char* kEvalTitles[] = {
        "验证集 Eval PSNR (dB)",
        "验证集 Eval FLIP ↓",
        "验证集 Eval LPIPS ↓",
        "验证集 Eval DISTS ↓",
    };
    const int metric_sel = std::clamp(ctx.plot_eval_metric, 0, 3);
    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
    ImGui::TextColored(theme::colors::kTextSecondary, "%s", kEvalTitles[metric_sel]);
    ImGui::PopFont();
    if (ctx.stats.last_eval.has_value()) {
      const auto& le = *ctx.stats.last_eval;
      std::string ev_s = std::format("{:.2f} dB", le.psnr);
      if (le.has_flip) ev_s += std::format(" · FLIP {:.3f}", le.flip_mean);
      if (le.has_perceptual) {
        ev_s += std::format(" · LPIPS {:.3f} · DISTS {:.3f}", le.lpips, le.dists);
      } else {
        ev_s += std::format(" · SSIM {:.3f}", le.ssim);
      }
      if (ctx.fonts.mono) ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
      else ImGui::PushFont(nullptr, theme::kFontSizeSmall);
      const float ew = ImGui::CalcTextSize(ev_s.c_str()).x;
      ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 6.0f, ImGui::GetWindowContentRegionMax().x - ew));
      ImGui::TextColored(theme::colors::kInfo, "%s", ev_s.c_str());
      ImGui::PopFont();
    }

    // Compact metric switch chips
    {
      auto drawEvalChip = [&](const char* lbl, int idx, const ImVec4& col) {
        bool active = (ctx.plot_eval_metric == idx);
        drawSubToggleChip(lbl, &active, col, dpi);
        if (active) ctx.plot_eval_metric = idx;
      };
      drawEvalChip("PSNR", 0, theme::colors::kInfo);
      ImGui::SameLine(0.0f, 3.0f * dpi);
      drawEvalChip("FLIP", 1, theme::colors::kWarning);
      ImGui::SameLine(0.0f, 3.0f * dpi);
      drawEvalChip("LPIPS", 2, theme::colors::kSuccess);
      ImGui::SameLine(0.0f, 3.0f * dpi);
      drawEvalChip("DISTS", 3, theme::colors::kAccent);
    }

    if (evals.empty()) {
      const char* msg = "每 5,000 步与结束时记录 Eval 趋势";
      const ImVec2 sz = ImGui::CalcTextSize(msg);
      const ImVec2 box = ImGui::GetContentRegionAvail();
      ImGui::SetCursorPos(ImVec2(ImGui::GetCursorPosX() + std::max(0.0f, (box.x - sz.x) * 0.5f),
                                 ImGui::GetCursorPosY() + std::max(0.0f, (box.y - sz.y) * 0.45f)));
      ImGui::TextColored(theme::colors::kTextMuted, "%s", msg);
    } else if (ImPlot::BeginPlot("##DockEvalPlot", ImVec2(-1.0f, -1.0f),
                                 ImPlotFlags_NoLegend | ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect)) {
      std::vector<float> ex, ey;
      ex.reserve(evals.size());
      ey.reserve(evals.size());
      for (const auto& pt : evals) {
        if (!std::isfinite(pt.iter)) continue;
        float val = pt.psnr;
        bool ok = std::isfinite(pt.psnr);
        if (ctx.plot_eval_metric == 1) { val = pt.flip_mean; ok = pt.has_flip && std::isfinite(val); }
        else if (ctx.plot_eval_metric == 2) { val = pt.lpips; ok = pt.has_perceptual && std::isfinite(val); }
        else if (ctx.plot_eval_metric == 3) { val = pt.dists; ok = pt.has_perceptual && std::isfinite(val); }
        if (ok) {
          ex.push_back(pt.iter);
          ey.push_back(val);
        }
      }
      ImPlot::SetupAxes(nullptr, nullptr, ImPlotAxisFlags_AutoFit | ImPlotAxisFlags_NoTickLabels, ImPlotAxisFlags_AutoFit);
      if (!ex.empty()) {
        const ImVec4 line_col = (ctx.plot_eval_metric == 0) ? theme::colors::kInfo
                                : (ctx.plot_eval_metric == 1) ? theme::colors::kWarning
                                : (ctx.plot_eval_metric == 2) ? theme::colors::kSuccess
                                                              : theme::colors::kAccent;
        ImPlotSpec line_s;
        line_s.LineColor = line_col;
        line_s.LineWeight = 2.0f;
        line_s.Marker = ImPlotMarker_Circle;
        line_s.MarkerSize = 4.0f;
        line_s.MarkerFillColor = line_col;
        ImPlot::PlotLine("Eval", ex.data(), ey.data(), static_cast<int>(ex.size()), line_s);
      }
      if (ImPlot::IsPlotHovered()) {
        const ImPlotPoint mp = ImPlot::GetPlotMousePos();
        size_t best = 0;
        float best_d = 1e30f;
        for (size_t i = 0; i < evals.size(); ++i) {
          const float d = std::abs(evals[i].iter - static_cast<float>(mp.x));
          if (d < best_d) { best_d = d; best = i; }
        }
        const auto& pt = evals[best];
        std::string tip = std::format(
            "Iter {:.0f}\nPSNR {:.2f} dB · SSIM {:.4f} · L1 {:.4f}",
            pt.iter, pt.psnr, pt.ssim, pt.l1);
        if (pt.has_flip) {
          tip += std::format("\nFLIP {:.4f} (p95 {:.4f})", pt.flip_mean, pt.flip_p95);
        }
        if (pt.has_perceptual) {
          tip += std::format("\nLPIPS {:.4f} · DISTS {:.4f}", pt.lpips, pt.dists);
        }
        if (pt.has_depth || pt.has_alpha) {
          tip += "\n";
          if (pt.has_depth) tip += std::format("Depth MAE {:.4f} m", pt.depth_mae_m);
          if (pt.has_depth && pt.has_alpha) tip += " · ";
          if (pt.has_alpha) tip += std::format("Hole<95% {:.2f}%", pt.hole_ratio_95 * 100.0f);
        }
        ImGui::SetTooltip("%s", tip.c_str());
      }
      ImPlot::EndPlot();
    }
  }
  endCard();

  ImGui::SameLine(0.0f, gap);

  // Chart 3: Active Splats Growth (M)
  beginCard("##ChartSplats");
  {
    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
    ImGui::TextColored(theme::colors::kTextSecondary, "活跃高斯数 (MRNF)");
    ImGui::PopFont();
    const std::string sp_s = std::format("{:.2f}M / {:.2f}M",
                                         static_cast<double>(ctx.stats.splat_count) * 1.0e-6,
                                         static_cast<double>(ctx.session.config().max_cap) * 1.0e-6);
    if (ctx.fonts.mono) ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
    else ImGui::PushFont(nullptr, theme::kFontSizeSmall);
    const float sw = ImGui::CalcTextSize(sp_s.c_str()).x;
    ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 6.0f, ImGui::GetWindowContentRegionMax().x - sw));
    ImGui::TextColored(theme::colors::kSuccess, "%s", sp_s.c_str());
    ImGui::PopFont();

    if (iters.empty() || splats.size() != iters.size()) {
      const char* msg = "开始训练后显示高斯基元增长曲线";
      const ImVec2 sz = ImGui::CalcTextSize(msg);
      const ImVec2 box = ImGui::GetContentRegionAvail();
      ImGui::SetCursorPos(ImVec2(ImGui::GetCursorPosX() + std::max(0.0f, (box.x - sz.x) * 0.5f),
                                 ImGui::GetCursorPosY() + std::max(0.0f, (box.y - sz.y) * 0.45f)));
      ImGui::TextColored(theme::colors::kTextMuted, "%s", msg);
    } else if (ImPlot::BeginPlot("##DockSplatPlot", ImVec2(-1.0f, -1.0f),
                                 ImPlotFlags_NoLegend | ImPlotFlags_NoMenus | ImPlotFlags_NoBoxSelect)) {
      ImPlot::SetupAxes(nullptr, nullptr, ImPlotAxisFlags_AutoFit | ImPlotAxisFlags_NoTickLabels, ImPlotAxisFlags_AutoFit);
      const int cnt = static_cast<int>(iters.size());
      ImPlotSpec shade;
      shade.FillColor = theme::colors::kSuccess;
      shade.FillAlpha = 0.11f;
      ImPlot::PlotShaded("SpFill", iters.data(), splats.data(), cnt, 0.0, shade);
      ImPlotSpec line_s;
      line_s.LineColor = theme::colors::kSuccess;
      line_s.LineWeight = 1.8f;
      ImPlot::PlotLine("SplatsM", iters.data(), splats.data(), cnt, line_s);
      if (ImPlot::IsPlotHovered() && cnt > 0) {
        const ImPlotPoint mp = ImPlot::GetPlotMousePos();
        const auto it = std::lower_bound(iters.begin(), iters.end(), static_cast<float>(mp.x));
        size_t idx = std::min(static_cast<size_t>(std::distance(iters.begin(), it)), iters.size() - 1);
        ImGui::SetTooltip("步数 %.0f\n活跃高斯 %.3fM", iters[idx], splats[idx]);
      }
      ImPlot::EndPlot();
    }
  }
  endCard();
}

void drawPerfTab(GuiAppContext& ctx, float dpi) {
  const float avail_w = ImGui::GetContentRegionAvail().x;
  const float avail_h = std::max(64.0f * dpi, ImGui::GetContentRegionAvail().y);
  const float gap = 8.0f * dpi;
  const float col_w = std::max(120.0f * dpi, (avail_w - gap * 3.0f) / 4.0f);

  const auto& st = ctx.stats;
  const bool running = (st.state == app::SessionState::Training);
  const double avg_ips = (st.elapsed_seconds > 0.5 && st.iteration > 0)
                             ? (static_cast<double>(st.iteration) / st.elapsed_seconds)
                             : 0.0;
  const double cur_ips = (running && st.recent_iters_per_sec > 0.01) ? st.recent_iters_per_sec : avg_ips;
  const double render_fps = (ctx.last_render_ms > 0.05) ? (1000.0 / ctx.last_render_ms) : 0.0;

  auto perfCard = [&](const char* id, const char* title, const std::string& value,
                      const ImVec4& val_col, const std::string& sub, float bar_frac = -1.0f) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::colors::kBgCanvas);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 5.0f * dpi);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12.0f * dpi, 10.0f * dpi));
    ImGui::BeginChild(id, ImVec2(col_w, avail_h), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar);
    {
      ImGui::PushFont(nullptr, theme::kFontSizeSmall);
      ImGui::TextColored(theme::colors::kTextSecondary, "%s", title);
      ImGui::PopFont();
      ImGui::Spacing();
      if (ctx.fonts.mono) ImGui::PushFont(ctx.fonts.mono, 18.5f);
      ImGui::TextColored(val_col, "%s", value.c_str());
      if (ctx.fonts.mono) ImGui::PopFont();
      if (bar_frac >= 0.0f) {
        ImGui::Spacing();
        theme::slimProgressBar(bar_frac, 4.5f * dpi, false);
      }
      ImGui::Spacing();
      ImGui::PushFont(nullptr, theme::kFontSizeSmall);
      ImGui::TextColored(theme::colors::kTextMuted, "%s", sub.c_str());
      ImGui::PopFont();
    }
    ImGui::EndChild();
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor();
  };

  const float vram_frac = (ctx.vram_total_gb > 0.1)
                              ? static_cast<float>(std::clamp(ctx.vram_used_gb / ctx.vram_total_gb, 0.0, 1.0))
                              : 0.0f;
  const std::string vram_val = (ctx.vram_total_gb > 0.1)
                                   ? std::format("{:.1f} / {:.1f} GB", ctx.vram_used_gb, ctx.vram_total_gb)
                                   : "—";
  perfCard("##PerfVram", "显存占用 (VRAM)", vram_val,
           vram_frac > 0.88f ? theme::colors::kWarning : theme::colors::kTextPrimary,
           ctx.gpu_label, vram_frac);

  ImGui::SameLine(0.0f, gap);
  const std::string ips_val = cur_ips > 0.01 ? std::format("{:.1f} it/s", cur_ips) : "—";
  const std::string ips_sub = avg_ips > 0.01 ? std::format("全程均值 {:.1f} it/s", avg_ips) : "待启动训练";
  perfCard("##PerfSpeed", "训练迭代速度", ips_val, theme::colors::kAccent, ips_sub);

  ImGui::SameLine(0.0f, gap);
  const std::string ren_val = (ctx.last_render_w > 0)
                                  ? std::format("{:.1f} ms · {:.0f} FPS", ctx.last_render_ms, render_fps)
                                  : "—";
  const std::string ren_sub = (ctx.last_render_w > 0)
                                  ? std::format("{}×{} · {}", ctx.last_render_w, ctx.last_render_h,
                                                ctx.render_settings.mip_filter ? "3DGUT Mip" : "No Mip")
                                  : "视口未渲染";
  perfCard("##PerfRender", "3D 视口渲染性能", ren_val, theme::colors::kInfo, ren_sub);

  ImGui::SameLine(0.0f, gap);
  std::string eta_s = "—";
  if (running && cur_ips > 0.01 && st.total_iterations > st.iteration) {
    eta_s = formatDuration(static_cast<double>(st.total_iterations - st.iteration) / cur_ips);
  }
  const std::string time_val = std::format("{} / {}", formatDuration(st.elapsed_seconds), eta_s);
  const std::string cap_sub = std::format("高斯 {} / 上限 {}",
                                          theme::formatCount(st.splat_count),
                                          theme::formatCount(ctx.session.config().max_cap));
  perfCard("##PerfTime", "已耗时 / 预计剩余", time_val, theme::colors::kTextPrimary, cap_sub);
}

void drawLogsTab(GuiAppContext& ctx, float dpi) {
  const ImGuiStyle& style = ImGui::GetStyle();
  const auto& logs = ctx.session.logs();
  std::vector<size_t> filtered;
  filtered.reserve(logs.size());
  for (size_t i = 0; i < logs.size(); ++i) {
    const auto lvl = logs[i].level;
    if (ctx.log_filter_level == 1 && lvl != log::Level::Warn &&
        lvl != log::Level::Error && lvl != log::Level::Critical) {
      continue;
    }
    if (ctx.log_filter_level == 2 && lvl != log::Level::Error &&
        lvl != log::Level::Critical) {
      continue;
    }
    if (ctx.log_search[0] != '\0' && !containsCaseInsensitive(logs[i].text, ctx.log_search)) {
      continue;
    }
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
    ctx.last_seen_log_total = 0;
    ctx.has_unread_warn = false;
    ctx.has_unread_err = false;
  }
  const auto log_run_dir = ctx.session.lastRunOutputDir();
  if (!log_run_dir.empty()) {
    ImGui::SameLine();
    if (theme::iconTextButton("日志目录##LogOpenDir", theme::IconType::Folder, ImVec2(0.0f, hdr_h))) {
      openDirectoryInExplorer(log_run_dir);
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
      ImGui::SetTooltip("在资源管理器打开 train.log 所在目录");
    }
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
      if (ImGui::Button("↓ 到底部##DockLogBottom", ImVec2(jw, hdr_h))) {
        ctx.log_auto_scroll = true;
      }
      if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    }
  }

  ImGui::Spacing();
  ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::colors::kBgCanvas);
  ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 5.0f * dpi);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f * dpi, 6.0f * dpi));
  ImGui::BeginChild("##DockLogScroll", ImVec2(-1.0f, -1.0f), ImGuiChildFlags_Borders);
  if (ctx.fonts.mono) ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeMono);
  ImGuiListClipper clipper;
  clipper.Begin(static_cast<int>(filtered.size()));
  while (clipper.Step()) {
    for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row) {
      const size_t log_idx = filtered[static_cast<size_t>(row)];
      if (log_idx >= logs.size()) continue;
      const auto& entry = logs[log_idx];
      ImVec4 body_col = theme::colors::kTextSecondary;
      ImVec4 lvl_col = theme::colors::kTextMuted;
      if (entry.level == log::Level::Error || entry.level == log::Level::Critical) {
        body_col = theme::colors::kDangerHover;
        lvl_col = theme::colors::kDanger;
      } else if (entry.level == log::Level::Warn) {
        body_col = theme::colors::kWarning;
        lvl_col = theme::colors::kWarning;
      } else if (entry.level == log::Level::Info) {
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
          while (pos < sv.size() && sv[pos] == ' ') ++pos;
          if (pos < sv.size() && sv[pos] == '[') {
            if (const size_t lvl_end = sv.find(']', pos); lvl_end != std::string_view::npos) {
              lvl_part = sv.substr(pos, lvl_end - pos + 1);
              pos = lvl_end + 1;
            } else { ts_part = {}; pos = 0; }
          } else { ts_part = {}; pos = 0; }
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
  if (ctx.log_auto_scroll) {
    ImGui::SetScrollHereY(1.0f);
  }
  ctx.last_log_scroll_y = scroll_y;

  if (ctx.fonts.mono) ImGui::PopFont();
  ImGui::EndChild();
  ImGui::PopStyleVar(2);
  ImGui::PopStyleColor();
}

}  // namespace

void update_unread_logs(GuiAppContext& ctx) {
  const auto& logs = ctx.session.logs();
  const uint64_t total_seen_now = ctx.session.totalLogCount();
  const bool viewing_logs =
      ctx.bottom_dock_open && !ctx.zen_mode && ctx.bottom_dock_tab == 2 && ctx.bottom_anim > 0.01f;
  if (viewing_logs) {
    ctx.last_seen_log_total = total_seen_now;
    ctx.has_unread_warn = false;
    ctx.has_unread_err = false;
    return;
  }
  if (total_seen_now < ctx.last_seen_log_total) {
    ctx.last_seen_log_total = 0;
  }
  const uint64_t delta = total_seen_now - ctx.last_seen_log_total;
  const size_t scan_n = static_cast<size_t>(std::min<uint64_t>(delta, logs.size()));
  const size_t start = logs.size() - scan_n;
  for (size_t i = start; i < logs.size(); ++i) {
    const auto lvl = logs[i].level;
    if (lvl == log::Level::Error || lvl == log::Level::Critical) {
      ctx.has_unread_err = true;
    } else if (lvl == log::Level::Warn) {
      ctx.has_unread_warn = true;
    }
  }
  ctx.last_seen_log_total = total_seen_now;
}

void draw_telemetry_dock(
    GuiAppContext& ctx,
    float dock_y,
    float cur_dock_h,
    float target_dock_h) {
  const ImGuiViewport* vp = ImGui::GetMainViewport();
  const float dpi = ctx.dpi_scale;
  const ImU32 hairline_col = theme::colors::u32(theme::colors::kBorderSubtle);

  if (cur_dock_h <= 2.0f * dpi) return;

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
    const float tab_h = ImGui::GetFrameHeight() * 0.88f;
    theme::segmentedToggle("##DockTabs", kTabs, 3, &ctx.bottom_dock_tab, tab_h);

    if (ctx.bottom_dock_tab != 2 && (ctx.has_unread_err || ctx.has_unread_warn)) {
      const ImVec2 rmax = ImGui::GetItemRectMax();
      const ImVec2 rmin = ImGui::GetItemRectMin();
      const ImVec4 dot_col = ctx.has_unread_err ? theme::colors::kDanger : theme::colors::kWarning;
      ImGui::GetWindowDrawList()->AddCircleFilled(
          ImVec2(rmax.x - 6.0f * dpi, rmin.y + 6.0f * dpi),
          3.2f * dpi, theme::colors::u32(dot_col), 10);
    }

    const float close_btn_sz = tab_h;
    const float close_reserve = close_btn_sz + 10.0f * dpi;
    if (ctx.isDatasetScene()) {
      drawScheduleStrip(ctx, dpi, close_reserve);
    }

    ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 8.0f, ImGui::GetWindowContentRegionMax().x - close_btn_sz));
    if (theme::ghostIconButton("##DockCloseBtn", theme::IconType::Close, "收起底部面板 (`)", false, close_btn_sz)) {
      ctx.bottom_dock_open = false;
    }

    ImGui::Spacing();
    if (ctx.bottom_dock_tab == 0) {
      drawCurvesTab(ctx, dpi);
    } else if (ctx.bottom_dock_tab == 1) {
      drawPerfTab(ctx, dpi);
    } else {
      drawLogsTab(ctx, dpi);
    }
  }
  ImGui::GetWindowDrawList()->AddLine(
      ImVec2(vp->Pos.x, dock_y),
      ImVec2(vp->Pos.x + vp->Size.x, dock_y),
      hairline_col, 1.0f);
  ImGui::End();
  ImGui::PopStyleVar(2);
  ImGui::PopStyleColor();

  // Resizable top edge splitter
  if (ctx.bottom_dock_open && !ctx.zen_mode) {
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

}  // namespace geosun::splat::gui
