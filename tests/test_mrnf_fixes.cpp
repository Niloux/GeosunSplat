/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "training/dataset.hpp"
#include "training/strategies/mrnf.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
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
