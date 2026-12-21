/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "adam_api.h"
#include "training/dataset.hpp"
#include "training/kernels/densification_kernels.hpp"
#include "training/screen_share.cuh"
#include "training/strategies/mrnf.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {

    geosun::splat::core::SplatData make_test_splats(const size_t n) {
        using namespace geosun::splat::core;
        std::vector<float> pos(n * 3, 0.0f);
        std::vector<float> sh0(n * 3, 0.5f);
        std::vector<float> scales(n * 3, -3.0f);
        std::vector<float> rots(n * 4, 0.0f);
        std::vector<float> opac(n, 1.0f);
        for (size_t i = 0; i < n; ++i) {
            pos[i * 3 + 0] = static_cast<float>(i);
            rots[i * 4 + 0] = 1.0f;
        }
        return SplatData(
            0,
            Tensor::from_vector(pos, {n, 3}, Device::CUDA),
            Tensor::from_vector(sh0, {n, 1, 3}, Device::CUDA),
            Tensor::empty({n, 0, 3}, Device::CUDA),
            Tensor::from_vector(scales, {n, 3}, Device::CUDA),
            Tensor::from_vector(rots, {n, 4}, Device::CUDA),
            Tensor::from_vector(opac, {n, 1}, Device::CUDA),
            1.0f);
    }

} // namespace

TEST(MRNFStrategyTest, GrowthExchangeAndEdgeNormalization) {
    using namespace geosun::splat::core;
    constexpr size_t N = 4;
    auto splats = make_test_splats(N);
    geosun::splat::training::MRNF mrnf(splats);

    auto opt = param::OptimizationParameters::mrnf_defaults();
    opt.max_cap = 100;
    opt.refine_every = 10;
    opt.start_refine = 0;
    opt.stop_refine = 100;
    opt.grow_until_iter = 80;
    opt.use_edge_map = true;
    opt.use_error_map = true;
    opt.growth_exchange = true;

    mrnf.initialize(opt);
    EXPECT_TRUE(mrnf.growth_exchange_active(50));

    auto disabled_opt = opt;
    disabled_opt.growth_exchange = false;
    mrnf.set_optimization_params(disabled_opt);
    EXPECT_FALSE(mrnf.growth_exchange_active(50));

    mrnf.set_optimization_params(opt);
    EXPECT_TRUE(mrnf.growth_exchange_active(50));

    const float view_floor = mrnf.exchange_view_floor();
    EXPECT_GE(view_floor, 1.0f);
    EXPECT_LE(view_floor, 4.0f);

    // 1) Victim selection test:
    //   0: small sharp text stroke (area = 2 px, peak = 0.85, low NEED = 0.5) -> must be spared
    //   1: translucent veil        (area = 30 px, peak = 0.08, low NEED = 0.2) -> first victim
    //   2: redundant floor blob    (area = 30 px, peak = 0.25, low NEED = 0.2) -> second victim
    //   3: actively underfit detail (area = 0.25 px, peak = 0.05, high NEED = 4.0) -> protected by NEED > 1
    mrnf._exchange_windows = 10;
    mrnf._exchange_birth = Tensor::zeros({N}, Device::CUDA);
    mrnf._exchange_importance_sum = Tensor::from_vector({8.0f, 600.0f, 600.0f, 1.0f}, {N}, Device::CUDA);
    mrnf._exchange_view_count = Tensor::from_vector({4.0f, 20.0f, 20.0f, 4.0f}, {N}, Device::CUDA);
    mrnf._blend_peak = Tensor::from_vector({0.85f, 0.08f, 0.25f, 0.05f}, {N}, Device::CUDA);
    mrnf._blend_peak_scale = 1.0;
    mrnf._refine_weight_max = Tensor::from_vector({0.5f, 0.2f, 0.2f, 4.0f}, {N}, Device::CUDA);

    const auto victims_two = mrnf.select_exchange_victims(2);
    ASSERT_TRUE(victims_two.is_valid());
    const auto v2 = victims_two.to_vector_int64();
    ASSERT_EQ(v2.size(), 2u);
    EXPECT_EQ(v2[0], 1);
    EXPECT_EQ(v2[1], 2);

    const auto victims_all = mrnf.select_exchange_victims(4);
    ASSERT_TRUE(victims_all.is_valid());
    const auto v_all = victims_all.to_vector_int64();
    ASSERT_EQ(v_all.size(), 3u);
    EXPECT_EQ(std::find(v_all.begin(), v_all.end(), 3), v_all.end());

    // 2) Edge map coverage & visible-view normalization test:
    //   0: 2 px sharp text stroke on edge in 1 of 5 views (cov=2, raw_edge=2) -> per-view cov-norm edge=1.0
    //   1: 100 px floor blob touching edge in 1 of 5 visible views (cov=100, raw_edge=10 on view 1; cov=100, edge=0 on views 2..5)
    //   2: faint 0.01 px ghost clipping an edge (cov=0.01, raw_edge=0.01) -> damped by min_coverage=0.25
    //   3: 4 px medium edge seen in all 5 views (cov=4, raw_edge=2 each) -> normalized then averaged over 5 visible views
    splats._densification_info = Tensor::zeros({4, N}, Device::CUDA);
    const std::vector<std::vector<float>> view_covs = {
        {2.0f, 100.0f, 0.01f, 4.0f},
        {0.0f, 100.0f, 0.0f, 4.0f},
        {0.0f, 100.0f, 0.0f, 4.0f},
        {0.0f, 100.0f, 0.0f, 4.0f},
        {0.0f, 100.0f, 0.0f, 4.0f},
    };
    const std::vector<std::vector<float>> view_edges = {
        {2.0f, 10.0f, 0.01f, 2.0f},
        {0.0f, 0.0f, 0.0f, 2.0f},
        {0.0f, 0.0f, 0.0f, 2.0f},
        {0.0f, 0.0f, 0.0f, 2.0f},
        {0.0f, 0.0f, 0.0f, 2.0f},
    };

    for (size_t step = 0; step < view_covs.size(); ++step) {
        const int iter = static_cast<int>(step) + 1;
        auto scratch = mrnf.edge_score_scratch(iter);
        ASSERT_TRUE(scratch.is_valid());
        ASSERT_EQ(scratch.numel(), N);

        auto src_edge = Tensor::from_vector(view_edges[step], {N}, Device::CUDA);
        scratch.copy_from(src_edge);

        auto src_cov = Tensor::from_vector(view_covs[step], {N}, Device::CUDA);
        ASSERT_EQ(cudaMemcpy(splats._densification_info.ptr<float>(), src_cov.ptr<float>(),
                             N * sizeof(float), cudaMemcpyDeviceToDevice),
                  cudaSuccess);

        mrnf.on_edge_score_accumulated(iter);
    }

    geosun::splat::training::RenderOutput dummy_output{};
    mrnf.pre_step(10, dummy_output);
    ASSERT_TRUE(mrnf._edge_precompute_valid);
    ASSERT_TRUE(mrnf._precomputed_edge_scores.is_valid());

    const auto scores = mrnf._precomputed_edge_scores.to_vector();
    ASSERT_EQ(scores.size(), N);
    EXPECT_GT(scores[0], scores[3]);
    EXPECT_GT(scores[3], scores[1]);
    EXPECT_GT(scores[0], 5.0f * scores[1]);
    EXPECT_GT(scores[0], 5.0f * scores[2]);
}

TEST(MRNFStrategyTest, LargeViewCountScalesPeakHalfLifeAndDelaysRetirement) {
    using namespace geosun::splat::core;
    auto splats = make_test_splats(4);
    geosun::splat::training::MRNF mrnf(splats);

    auto opt = param::OptimizationParameters::mrnf_defaults();
    opt.grow_until_iter = 20000;
    mrnf.initialize(opt);

    // Without views or with <= 1000 views: baseline half-life 800 steps and zero retirement delay.
    EXPECT_DOUBLE_EQ(mrnf.peak_half_life_steps(), 800.0);
    EXPECT_EQ(mrnf.min_retire_iter(), 0);

    auto make_views = [](const size_t count) {
        std::vector<std::shared_ptr<Camera>> cams;
        cams.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            cams.push_back(std::make_shared<Camera>(
                Tensor::eye(3, Device::CPU),
                Tensor::zeros({3}, Device::CPU),
                100.0f, 100.0f, 50.0f, 50.0f,
                Tensor{}, Tensor{},
                geosun::splat::core::CameraModelType::PINHOLE,
                "img_" + std::to_string(i) + ".png",
                std::filesystem::path{"dummy_" + std::to_string(i) + ".png"},
                std::filesystem::path{},
                100, 100,
                static_cast<int>(i),
                0));
        }
        geosun::splat::training::DatasetConfig ds_cfg;
        return std::make_shared<geosun::splat::training::CameraDataset>(
            std::move(cams), ds_cfg, geosun::splat::training::CameraDataset::Split::ALL);
    };

    mrnf.set_training_dataset(make_views(600));
    EXPECT_DOUBLE_EQ(mrnf.peak_half_life_steps(), 800.0);
    EXPECT_EQ(mrnf.min_retire_iter(), 0);

    // Large capture (e.g. 1891 views): 0.75 * N_views half-life and retirement delayed past half an epoch.
    mrnf.set_training_dataset(make_views(1891));
    EXPECT_DOUBLE_EQ(mrnf.peak_half_life_steps(), 0.75 * 1891.0);
    EXPECT_EQ(mrnf.min_retire_iter(), 945);
}

TEST(MRNFStrategyTest, DeadGhostPruningRecyclesMatureLowOpacityRegardlessOfRenders) {
    using namespace geosun::splat::core;
    constexpr size_t N = 4;
    auto splats = make_test_splats(N);
    // Raw opacities:
    //   row 0: op < 0.04 (-4.0 -> ~0.018), mature birth (0 < 8), low peak, low renders (5 < 30) -> PRUNE
    //   row 1: op < 0.04 (-4.0 -> ~0.018), newborn birth (9 >= 8), low peak, low renders (5) -> SPARE
    //   row 2: op ~ 0.60 (+0.40 -> ~0.599), mature birth (0 < 8), low peak, low renders (5) -> SPARE (occluded backing)
    //   row 3: op < 0.04 (-4.0 -> ~0.018), mature birth (0 < 8), high peak (0.05), low renders (5) -> SPARE
    splats.opacity_raw().copy_from(
        Tensor::from_vector({-4.0f, -4.0f, 0.40f, -4.0f}, {N, 1}, Device::CUDA));

    geosun::splat::training::MRNF mrnf(splats);
    auto opt = param::OptimizationParameters::mrnf_defaults();
    opt.max_cap = 100;
    opt.refine_every = 10;
    opt.start_refine = 0;
    opt.stop_refine = 10000;
    opt.iterations = 20000;
    opt.grow_until_iter = 8000;
    mrnf.initialize(opt);

    mrnf._exchange_windows = 10; // warmup == 2 -> mature cutoff == 8.0f
    mrnf._exchange_birth = Tensor::from_vector({0.0f, 9.0f, 0.0f, 0.0f}, {N}, Device::CUDA);
    mrnf._blend_peak = Tensor::from_vector({0.002f, 0.002f, 0.002f, 0.05f}, {N}, Device::CUDA);
    mrnf._blend_peak_scale = 1.0;
    mrnf._renders = Tensor::from_vector({5.0f, 5.0f, 5.0f, 5.0f}, {N}, Device::CUDA);

    // Must run on CUDA fused path.
    const Tensor mask_cuda = mrnf.build_prune_mask(5000);
    ASSERT_TRUE(mask_cuda.is_valid());
    const auto cuda_bits = mask_cuda.cpu().to_vector_bool();
    ASSERT_EQ(cuda_bits.size(), N);
    EXPECT_TRUE(cuda_bits[0]);
    EXPECT_FALSE(cuda_bits[1]);
    EXPECT_FALSE(cuda_bits[2]);
    EXPECT_FALSE(cuda_bits[3]);
}

TEST(MRNFStrategyTest, ScreenShareScaleFloorSparesNearCameraNormalSurfelsAndClipsGiants) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;
    using namespace geosun::splat::training::kernels;

    constexpr size_t N = 4;
    constexpr float kLimit = 0.08f;
    constexpr float kMedianScale = 0.015f;
    const float floor_log = std::log(kMedianScale * kScreenShareScaleFloorFactor); // log(0.090m)

    // Row 0: normal near-camera floor tile (s=0.025m <= 0.090m), share=0.22 -> SPARED
    // Row 1: flat floor tile 21 cm under resting camera (s=0.070m <= 0.090m), isotropic share=1.00 -> SPARED
    // Row 2: slightly oversized splat (s=0.120m > 0.090m), share=0.22 -> clipped down to floor (0.090m), not below
    // Row 3: giant pancake (s=0.600m >> 0.090m), share=0.22 -> clipped by full log(2) to 0.300m (thin axis untouched)
    const std::vector<float> init_scales = {
        std::log(0.025f), std::log(0.025f), std::log(0.002f),
        std::log(0.070f), std::log(0.060f), std::log(0.001f),
        std::log(0.120f), std::log(0.100f), std::log(0.002f),
        std::log(0.600f), std::log(0.500f), std::log(0.002f),
    };
    const std::vector<float> shares_h = {0.22f, 1.00f, 0.22f, 0.22f};

    // 1) Direct clip kernel with finite log_scale_floor.
    Tensor clip_scales = Tensor::from_vector(init_scales, {N, 3}, Device::CUDA);
    Tensor shares = Tensor::from_vector(shares_h, {N}, Device::CUDA);
    launch_clip_log_scale_by_screen_share(
        clip_scales.ptr<float>(), shares.ptr<float>(), kLimit, N, nullptr, floor_log);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto clipped = clip_scales.cpu().to_vector();
    // Row 0 & Row 1: untouched regardless of proximity-inflated isotropic share.
    EXPECT_FLOAT_EQ(clipped[0 * 3 + 0], init_scales[0 * 3 + 0]);
    EXPECT_FLOAT_EQ(clipped[0 * 3 + 1], init_scales[0 * 3 + 1]);
    EXPECT_FLOAT_EQ(clipped[0 * 3 + 2], init_scales[0 * 3 + 2]);
    EXPECT_FLOAT_EQ(clipped[1 * 3 + 0], init_scales[1 * 3 + 0]);
    EXPECT_FLOAT_EQ(clipped[1 * 3 + 1], init_scales[1 * 3 + 1]);
    EXPECT_FLOAT_EQ(clipped[1 * 3 + 2], init_scales[1 * 3 + 2]);
    // Row 2: major axes clamped at floor_log (not crushed below floor_log); thin axis untouched.
    EXPECT_NEAR(clipped[2 * 3 + 0], floor_log, 1e-5f);
    EXPECT_NEAR(clipped[2 * 3 + 1], floor_log, 1e-5f);
    EXPECT_FLOAT_EQ(clipped[2 * 3 + 2], init_scales[2 * 3 + 2]);
    // Row 3: giant pancake shrinks by full log(2) on both major axes; thin axis untouched.
    EXPECT_NEAR(clipped[3 * 3 + 0], std::log(0.300f), 1e-5f);
    EXPECT_NEAR(clipped[3 * 3 + 1], std::log(0.300f), 1e-5f);
    EXPECT_FLOAT_EQ(clipped[3 * 3 + 2], init_scales[3 * 3 + 2]);

    // 2) Legacy -inf floor preserves exact unconditional clipping on Row 0.
    Tensor legacy_scales = Tensor::from_vector(init_scales, {N, 3}, Device::CUDA);
    launch_clip_log_scale_by_screen_share(
        legacy_scales.ptr<float>(), shares.ptr<float>(), kLimit, N);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto legacy = legacy_scales.cpu().to_vector();
    EXPECT_NEAR(legacy[0 * 3 + 0], init_scales[0 * 3 + 0] - std::log(2.0f), 1e-5f);

    // 3) AdamOptimizer batched step applies hinge with the same scale floor.
    auto splats = make_test_splats(N);
    splats.scaling_raw().copy_from(Tensor::from_vector(init_scales, {N, 3}, Device::CUDA));
    splats._max_screen_share = Tensor::from_vector(shares_h, {N}, Device::CUDA);

    AdamConfig cfg{};
    cfg.lr = 0.01f;
    AdamOptimizer opt(splats, cfg);
    opt.allocate_gradients(N);
    opt.set_param_lr(ParamType::Scaling, 0.01);
    ASSERT_TRUE(opt.get_grad(ParamType::Scaling).is_valid());
    opt.set_screen_share_cap(
        splats._max_screen_share.ptr<float>(), static_cast<int>(N), kLimit, 1.0f, floor_log);
    opt.step(1);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto after_adam = splats.scaling_raw().cpu().to_vector();
    // Row 0 & Row 1: zero grad & at or below floor -> unchanged even when share == 1.0.
    EXPECT_FLOAT_EQ(after_adam[0 * 3 + 0], init_scales[0 * 3 + 0]);
    EXPECT_FLOAT_EQ(after_adam[1 * 3 + 0], init_scales[1 * 3 + 0]);
    // Row 2 & Row 3: oversized (> floor) with share=0.22 > 0.08 -> hinge shrinks major axis.
    EXPECT_LT(after_adam[2 * 3 + 0], init_scales[2 * 3 + 0] - 1e-4f);
    EXPECT_LT(after_adam[3 * 3 + 0], init_scales[3 * 3 + 0] - 1e-4f);

    // 4) Non-batched adam_step_joint_contiguous_raw honors the same log_scale_floor.
    Tensor raw_param = Tensor::from_vector(init_scales, {N, 3}, Device::CUDA);
    Tensor raw_packed = Tensor::zeros({N * 3 * 4}, Device::CUDA, DataType::UInt8);
    Tensor raw_bounds = Tensor::zeros({1, 4}, Device::CUDA, DataType::Float32);
    Tensor raw_grad = Tensor::zeros({N, 3}, Device::CUDA, DataType::Float32);
    fast_lfs::optimizer::adam_step_joint_contiguous_raw(
        raw_param.ptr<float>(),
        raw_packed.ptr<uint8_t>(),
        raw_bounds.ptr<float>(),
        raw_grad.ptr<float>(),
        nullptr, 0, 1.0f,
        static_cast<int>(N), 3, 16,
        0.01f, 0.9f, 0.999f, 1e-15f,
        1.0f / (1.0f - 0.9f),
        1.0f / std::sqrt(1.0f - 0.999f),
        nullptr,
        shares.ptr<float>(), static_cast<int>(N), kLimit, 1.0f,
        0u, false, static_cast<int>(N),
        floor_log);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto after_raw = raw_param.cpu().to_vector();
    EXPECT_FLOAT_EQ(after_raw[0 * 3 + 0], init_scales[0 * 3 + 0]);
    EXPECT_FLOAT_EQ(after_raw[1 * 3 + 0], init_scales[1 * 3 + 0]);
    EXPECT_NEAR(after_raw[2 * 3 + 0], after_adam[2 * 3 + 0], 1e-5f);
    EXPECT_NEAR(after_raw[3 * 3 + 0], after_adam[3 * 3 + 0], 1e-5f);
}

TEST(MRNFStrategyTest, OversizeSplitSparesNormalScaleNearCameraSplats) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr size_t N = 20;
    auto splats = make_test_splats(N);

    // Median largest axis across 20 splats = 0.015m -> scale floor = 6 * 0.015m = 0.090m.
    // Row 0: normal-scale near-camera surfel (0.060m <= 0.090m), share = 0.14 in (0.08, 0.16] -> must NOT split.
    // Row 1: genuinely oversized splat (0.200m > 0.090m), share = 0.14 in (0.08, 0.16] -> MUST split.
    std::vector<float> scales(N * 3, std::log(0.015f));
    scales[0 * 3 + 0] = std::log(0.060f);
    scales[0 * 3 + 1] = std::log(0.050f);
    scales[0 * 3 + 2] = std::log(0.002f);
    scales[1 * 3 + 0] = std::log(0.200f);
    scales[1 * 3 + 1] = std::log(0.150f);
    scales[1 * 3 + 2] = std::log(0.002f);
    splats.scaling_raw().copy_from(Tensor::from_vector(scales, {N, 3}, Device::CUDA));

    MRNF mrnf(splats);
    auto opt = param::OptimizationParameters::mrnf_defaults();
    opt.max_cap = 200;
    opt.max_screen_share = 0.08f;
    opt.grow_fraction = 0.8f;
    opt.start_refine = 0;
    opt.stop_refine = 1000;
    opt.grow_until_iter = 800;
    opt.iterations = 1000;
    opt.use_edge_map = false;
    opt.growth_exchange = false;
    mrnf.initialize(opt);

    const float expected_floor = std::log(0.015f * kScreenShareScaleFloorFactor);
    EXPECT_NEAR(mrnf.screen_share_log_scale_floor(), expected_floor, 1e-4f);
    // Optimizer floor is synchronized immediately after initialize() (before the first step).
    EXPECT_NEAR(mrnf.get_optimizer().screen_share_log_scale_floor(), expected_floor, 1e-4f);

    // Isolate the oversize split channel:
    // - rows 0 and 1 have share=0.14 and positive refine weight, but are excluded from normal growth candidates;
    // - rows 2..19 are refine candidates (giving oversize_cap = round(0.15 * round(18 * 0.8)) = 2)
    //   with zero refine weight so normal growth selects 0 rows.
    std::vector<float> shares(N, 0.0f);
    shares[0] = 0.14f;
    shares[1] = 0.14f;
    splats._max_screen_share.copy_from(Tensor::from_vector(shares, {N}, Device::CUDA));

    std::vector<float> rw(N, 0.0f);
    rw[0] = 1.0f;
    rw[1] = 1.0f;
    mrnf._refine_weight_max.copy_from(Tensor::from_vector(rw, {N}, Device::CUDA));

    std::vector<bool> candidates(N, true);
    candidates[0] = false;
    candidates[1] = false;
    Tensor refine_candidates = Tensor::from_vector(candidates, {N}, Device::CUDA);

    const auto growth = mrnf.grow_and_split(/*iter=*/100, /*pruned_count=*/0, std::move(refine_candidates), 0);
    ASSERT_TRUE(growth.split_indices.is_valid());
    const auto split_ids = growth.split_indices.to_vector_int64();
    ASSERT_EQ(split_ids.size(), 1u);
    EXPECT_EQ(split_ids[0], 1);

    // Stepping publishes the finite floor to the optimizer.
    mrnf.step(1);
    EXPECT_NEAR(mrnf.get_optimizer().screen_share_log_scale_floor(), expected_floor, 1e-4f);

    // Updating the covered size floor recomputes _median_log_max_scale and syncs the optimizer.
    const size_t n_after = static_cast<size_t>(splats.size());
    splats.scaling_raw().fill_(std::log(0.025f));
    mrnf.update_covered_size_floor(Tensor::zeros_bool({n_after}, Device::CUDA));
    const float updated_floor = std::log(0.025f * kScreenShareScaleFloorFactor);
    EXPECT_NEAR(mrnf.screen_share_log_scale_floor(), updated_floor, 1e-4f);
    EXPECT_NEAR(mrnf.get_optimizer().screen_share_log_scale_floor(), updated_floor, 1e-4f);
}
