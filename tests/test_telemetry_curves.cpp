/* SPDX-FileCopyrightText: 2026 Geosun. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/run_artifacts.hpp"
#include "gui/telemetry_math.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

    struct ScopedTempDir {
        std::filesystem::path path;
        explicit ScopedTempDir(const std::string& tag) {
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            path = std::filesystem::temp_directory_path() /
                   ("geosunsplat_telemetry_" + tag + "_" + std::to_string(stamp));
            std::filesystem::create_directories(path);
        }
        ~ScopedTempDir() {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    };

} // namespace

TEST(TelemetryCurvesTest, VisibleLinearRangeIgnoresOffscreenWarmupSpikes) {
    using namespace geosun::splat::gui::telemetry;

    const std::vector<float> xs = {1.f, 10.f, 100.f, 5000.f, 10000.f, 15000.f, 20000.f};
    const std::vector<float> ys = {2.5f, 1.4f, 0.9f, 0.36f, 0.34f, 0.33f, 0.32f};

    const auto full = computeVisiblePaddedRange(xs, ys, 0.0, 20000.0, 0.10, 0.001, 0.0);
    ASSERT_TRUE(full.valid);
    EXPECT_GT(full.max_val, 2.5);

    // Zooming into [5000, 20000] must fit tightly around [0.32, 0.36], not 2.5.
    const auto zoomed = computeVisiblePaddedRange(xs, ys, 5000.0, 20000.0, 0.10, 0.001, 0.0);
    ASSERT_TRUE(zoomed.valid);
    EXPECT_LT(zoomed.max_val, 0.40);
    EXPECT_GT(zoomed.min_val, 0.28);

    // Zooming strictly inside a gap between samples [6000, 9000] still brackets neighbors (5000 & 10000).
    const auto gap = computeVisiblePaddedRange(xs, ys, 6000.0, 9000.0, 0.10, 0.001, 0.0);
    ASSERT_TRUE(gap.valid);
    EXPECT_LE(gap.min_val, 0.34);
    EXPECT_GE(gap.max_val, 0.36);
}

TEST(TelemetryCurvesTest, VisibleLogRangeSkipsZerosAndStaysPositive) {
    using namespace geosun::splat::gui::telemetry;

    const std::vector<float> xs = {1.f, 500.f, 1990.f, 2000.f, 5000.f, 10000.f};
    // Grad residual is 0 before iter 2000, then jumps to ~0.06.
    const std::vector<float> ys = {0.0f, 0.0f, 0.0f, 0.065f, 0.052f, 0.048f};

    const auto log_r = computeVisibleLogRange(xs, ys, 0.0, 10000.0, 1e-6, 0.14);
    ASSERT_TRUE(log_r.valid);
    EXPECT_GT(log_r.min_val, 0.0);
    EXPECT_LT(log_r.min_val, 0.048);
    EXPECT_GT(log_r.max_val, 0.065);

    // Small-magnitude terms in (1e-6, 1e-4) (e.g., late mask_reg / tv_reg) remain visible in Log10 mode.
    const std::vector<float> tiny = {0.0f, 1.5e-5f, 3.0e-5f, 5.0e-5f, 4.0e-5f, 2.0e-5f};
    const auto tiny_r = computeVisibleLogRange(xs, tiny, 0.0, 10000.0, 1e-6, 0.14);
    ASSERT_TRUE(tiny_r.valid);
    EXPECT_LT(tiny_r.min_val, 1.5e-5);
    EXPECT_GT(tiny_r.max_val, 5.0e-5);

    // Series that is entirely zero yields invalid log range (caller falls back safely).
    const std::vector<float> zeros(xs.size(), 0.0f);
    const auto empty_r = computeVisibleLogRange(xs, zeros, 0.0, 10000.0, 1e-6, 0.14);
    EXPECT_FALSE(empty_r.valid);
}

TEST(TelemetryCurvesTest, VisibleMrnfRangeAdaptsToZoomAndCapLine) {
    using namespace geosun::splat::gui::telemetry;

    const std::vector<float> xs = {100.f, 500.f, 1000.f, 5000.f, 10000.f};
    const std::vector<float> splats_m = {0.2f, 0.4f, 0.6f, 2.1f, 2.5f};

    bool show_cap = false;
    // Early zoom [100, 1000]: max is 0.6M (< 65% of 3.0M cap), cap line hidden and Y zoomed tight.
    const auto early = computeVisibleMrnfRange(xs, splats_m, 100.0, 1000.0, 3.0, show_cap);
    ASSERT_TRUE(early.valid);
    EXPECT_FALSE(show_cap);
    EXPECT_LT(early.max_val, 1.0);

    // Late zoom [5000, 10000]: max is 2.5M (>= 65% of 3.0M cap), cap line shown and Y includes 3.0M.
    const auto late = computeVisibleMrnfRange(xs, splats_m, 5000.0, 10000.0, 3.0, show_cap);
    ASSERT_TRUE(late.valid);
    EXPECT_TRUE(show_cap);
    EXPECT_GE(late.max_val, 3.0);
}

TEST(TelemetryCurvesTest, AdaptiveCardWidthsAndExpandBehavior) {
    using namespace geosun::splat::gui::telemetry;

    // 3-card layout: ~48% / 26% / 26%
    const auto w3 = computeCurveCardWidths(1016.0f, 8.0f, /*show_eval=*/true, /*expanded_card=*/-1);
    EXPECT_FLOAT_EQ(w3[0], 480.0f);
    EXPECT_FLOAT_EQ(w3[1], 260.0f);
    EXPECT_FLOAT_EQ(w3[2], 260.0f);

    // Without Eval: Loss 65% + MRNF 35%, Eval hidden (0)
    const auto w2 = computeCurveCardWidths(1008.0f, 8.0f, /*show_eval=*/false, /*expanded_card=*/-1);
    EXPECT_FLOAT_EQ(w2[0], 650.0f);
    EXPECT_FLOAT_EQ(w2[1], 0.0f);
    EXPECT_FLOAT_EQ(w2[2], 350.0f);

    // Expanded Loss card takes full width
    const auto w_exp = computeCurveCardWidths(1000.0f, 8.0f, /*show_eval=*/true, /*expanded_card=*/0);
    EXPECT_FLOAT_EQ(w_exp[0], 1000.0f);
    EXPECT_FLOAT_EQ(w_exp[1], 0.0f);
    EXPECT_FLOAT_EQ(w_exp[2], 0.0f);

    // If Eval was expanded then hidden, falls back cleanly to 2-card layout
    const auto w_fallback = computeCurveCardWidths(1008.0f, 8.0f, /*show_eval=*/false, /*expanded_card=*/1);
    EXPECT_FLOAT_EQ(w_fallback[0], 650.0f);
    EXPECT_FLOAT_EQ(w_fallback[1], 0.0f);
    EXPECT_FLOAT_EQ(w_fallback[2], 350.0f);
}

TEST(TelemetryCurvesTest, CollectAvailableEvalMetricsIncludesGeometryDynamically) {
    using namespace geosun::splat::app;
    using namespace geosun::splat::gui::telemetry;

    // Empty history -> PSNR and SSIM only
    const auto base = collectAvailableEvalMetrics({}, std::nullopt);
    ASSERT_EQ(base.size(), 2u);
    EXPECT_EQ(base[0], EvalPlotMetric::Psnr);
    EXPECT_EQ(base[1], EvalPlotMetric::Ssim);

    // Geometry present, FLIP/LPIPS absent -> PSNR, SSIM, DepthAbsRel, NormalDeg
    EvalHistoryRecord r1{};
    r1.iter = 5000;
    r1.psnr = 27.5f;
    r1.ssim = 0.88f;
    r1.depth_absrel = 0.032f;
    r1.normal_angle_deg = 9.8f;
    const std::vector<EvalHistoryRecord> hist = {r1};
    const auto geom = collectAvailableEvalMetrics(hist, std::nullopt);
    ASSERT_EQ(geom.size(), 4u);
    EXPECT_EQ(geom[0], EvalPlotMetric::Psnr);
    EXPECT_EQ(geom[1], EvalPlotMetric::Ssim);
    EXPECT_EQ(geom[2], EvalPlotMetric::DepthAbsRel);
    EXPECT_EQ(geom[3], EvalPlotMetric::NormalDeg);
}

TEST(TelemetryCurvesTest, DownsampleChannelMeanPreservesEndpoints) {
    using namespace geosun::splat::gui::telemetry;

    std::vector<float> src(100);
    for (size_t i = 0; i < src.size(); ++i)
        src[i] = static_cast<float>(i);

    std::vector<float> out;
    downsampleChannelMean(src, 10, out);
    ASSERT_EQ(out.size(), 10u);
    EXPECT_FLOAT_EQ(out.front(), 0.0f);
    EXPECT_FLOAT_EQ(out.back(), 99.0f);
    for (size_t i = 1; i < out.size(); ++i) {
        EXPECT_GT(out[i], out[i - 1]);
    }
}

TEST(TelemetryCurvesTest, LoadLossHistoryParsesDeduplicatesAndFiltersByMaxIter) {
    using geosun::splat::app::RunArtifacts;

    ScopedTempDir tmp("diag_jsonl");
    const auto jsonl = tmp.path / RunArtifacts::kTrainDiagnosticsFileName;
    {
        std::ofstream ofs(jsonl, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(ofs.good());
        ofs << R"({"iter":1,"loss":0.60,"photo":0.45,"mask_reg":0.06,"grad_res":0.0,"depth":0.08,"normal":0.0,"tv_reg":0.005,"color_var":0.001,"opacity_reg":0.003,"scale_reg":0.001,"active_splats":1200000})" << '\n';
        ofs << "NOT VALID JSON LINE" << '\n';
        ofs << R"({"iter":500,"loss":0.50,"photo":0.40,"mask_reg":0.04,"grad_res":0.0,"depth":0.05,"normal":0.002,"tv_reg":0.006,"color_var":0.002,"active_splats":2000000})" << '\n';
        // Duplicate iter=500 from restarted run should supersede earlier row
        ofs << R"({"iter":500,"loss":0.48,"photo":0.39,"mask_reg":0.03,"grad_res":0.0,"depth":0.05,"normal":0.002,"tv_reg":0.006,"color_var":0.002,"active_splats":2100000})" << '\n';
        // Forced end-of-run flush with samples==0 (missed cropbox) must be skipped, not injected as 0.0 loss
        ofs << R"({"iter":500,"samples":0,"missed_cropbox":2,"loss":0.0,"photo":0.0,"active_splats":2100000})" << '\n';
        // Beyond resume cutoff -> must be excluded
        ofs << R"({"iter":1000,"loss":0.42,"photo":0.35,"mask_reg":0.02,"active_splats":2500000})" << '\n';
    }

    std::string warn;
    const auto recs = RunArtifacts::load_loss_history(tmp.path, /*max_iter_inclusive=*/500, &warn);
    EXPECT_FALSE(warn.empty());
    ASSERT_EQ(recs.size(), 2u);

    EXPECT_EQ(recs[0].iter, 1);
    EXPECT_NEAR(recs[0].total, 0.60f, 1e-5f);
    EXPECT_NEAR(recs[0].photo, 0.45f, 1e-5f);
    EXPECT_NEAR(recs[0].mask_reg, 0.06f, 1e-5f);
    EXPECT_NEAR(recs[0].depth, 0.08f, 1e-5f);
    EXPECT_NEAR(recs[0].other_reg, 0.004f, 1e-5f);
    EXPECT_EQ(recs[0].active_splats, 1200000);

    EXPECT_EQ(recs[1].iter, 500);
    EXPECT_NEAR(recs[1].total, 0.48f, 1e-5f);
    EXPECT_NEAR(recs[1].photo, 0.39f, 1e-5f);
    EXPECT_EQ(recs[1].active_splats, 2100000);
}

TEST(TelemetryCurvesTest, StepTimingSummaryIpsAndMsPerItAreReciprocallyConsistent) {
    using namespace geosun::splat::gui::telemetry;

    StepTimingInput in{};
    in.gpu_valid = true;
    in.raster_fwd_ms = 2.4;
    in.raster_bwd_ms = 2.7;
    in.loss_ms = 1.3;
    in.optim_ms = 0.9;
    in.densify_amortized_ms = 0.5;
    in.gpu_step_total_ms = 7.3;
    in.prefetch_wait_ms = 0.1;
    // Observed wall step (10.0 ms = 100 it/s) exceeds GPU+densify+prefetch (7.9 ms) by 2.1 ms -> attributed to scheduling/contention.
    in.wall_step_ms = 10.0;

    const StepTimingSummary s = buildStepTimingSummary(in);
    ASSERT_TRUE(s.valid);
    EXPECT_NEAR(s.total_ms, 10.0, 1e-6);
    EXPECT_NEAR(s.effective_ips, 100.0, 1e-6);
    EXPECT_NEAR(s.effective_ips * s.total_ms, 1000.0, 1e-6);
    EXPECT_NEAR(s.stages[6].ms, 2.1, 1e-6);
}
