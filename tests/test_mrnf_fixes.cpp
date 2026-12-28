/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "adam_api.h"
#include "training/dataset.hpp"
#include "training/joint_adam_codec.hpp"
#include "training/kernels/densification_kernels.hpp"
#include "training/kernels/gut_regularization.cuh"
#include "training/kernels/mrnf_kernels.hpp"
#include "training/rasterization/gsplat/Ops.h"
#include "training/screen_share.cuh"
#include "training/strategies/mrnf.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <sstream>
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
    mrnf._exchange_birth = Tensor::zeros({N}, Device::CUDA, DataType::Float16);
    mrnf._exchange_importance_sum = Tensor::from_vector({8.0f, 600.0f, 600.0f, 1.0f}, {N}, Device::CUDA).to(DataType::Float16);
    mrnf._exchange_view_count = Tensor::from_vector({4.0f, 20.0f, 20.0f, 4.0f}, {N}, Device::CUDA).to(DataType::Float16);
    mrnf._blend_peak = Tensor::from_vector({0.85f, 0.08f, 0.25f, 0.05f}, {N}, Device::CUDA).to(DataType::Float16);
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

TEST(MRNFStrategyTest, BuildPruneMaskOnlyPrunesInvalidAndCapsuleSplats) {
    using namespace geosun::splat::core;
    constexpr size_t N = 6;
    auto splats = make_test_splats(N);
    //   row 0: op < 1/255 (-6.0) -> PRUNE
    //   row 1: mature low-opacity (op ~ 0.02, -3.9), low peak, high renders -> SPARE (handled by retire/exchange)
    //   row 2: zero quaternion -> PRUNE
    //   row 3: all 3 axes collapsed (-24) -> PRUNE
    //   row 4: single thin surfel axis (-24, -2, -2) -> SPARE
    //   row 5: healthy splat inside camera capsule -> PRUNE
    splats.opacity_raw().copy_from(
        Tensor::from_vector({-6.0f, -3.9f, 1.0f, 1.0f, 1.0f, 1.0f}, {N, 1}, Device::CUDA));
    std::vector<float> rots(N * 4, 0.0f);
    for (size_t i = 0; i < N; ++i) {
        rots[i * 4 + 0] = (i == 2) ? 0.0f : 1.0f;
    }
    splats.rotation_raw().copy_from(Tensor::from_vector(rots, {N, 4}, Device::CUDA));
    std::vector<float> scales(N * 3, -2.0f);
    scales[3 * 3 + 0] = -24.0f;
    scales[3 * 3 + 1] = -24.0f;
    scales[3 * 3 + 2] = -24.0f;
    scales[4 * 3 + 0] = -24.0f;
    splats.scaling_raw().copy_from(Tensor::from_vector(scales, {N, 3}, Device::CUDA));
    std::vector<float> means(N * 3, 10.0f);
    means[5 * 3 + 0] = 0.0f;
    means[5 * 3 + 1] = 0.0f;
    means[5 * 3 + 2] = 0.0f;
    splats.means().copy_from(Tensor::from_vector(means, {N, 3}, Device::CUDA));

    geosun::splat::training::MRNF mrnf(splats);
    auto opt = param::OptimizationParameters::mrnf_defaults();
    opt.max_cap = 100;
    opt.refine_every = 10;
    opt.start_refine = 0;
    opt.stop_refine = 10000;
    opt.iterations = 20000;
    opt.grow_until_iter = 8000;
    mrnf.initialize(opt);

    mrnf._exchange_windows = 10;
    mrnf._exchange_birth = Tensor::full({N}, 0.0f, Device::CUDA, DataType::Float16);
    mrnf._blend_peak = Tensor::full({N}, 0.002f, Device::CUDA, DataType::Float16);
    mrnf._blend_peak_scale = 1.0;
    mrnf._renders = Tensor::full({N}, 100.0f, Device::CUDA, DataType::Float16);
    mrnf._camera_free_space_capsules = Tensor::from_vector(
        std::vector<float>{0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {1, 8}, Device::CUDA);

    // Must prune strictly invalid + capsule splats (no dead_ghost).
    const Tensor mask = mrnf.build_prune_mask();
    ASSERT_TRUE(mask.is_valid());
    const auto bits = mask.cpu().to_vector_bool();
    ASSERT_EQ(bits.size(), N);
    EXPECT_TRUE(bits[0]);
    EXPECT_FALSE(bits[1]) << "op~0.02 must not be dead_ghost-pruned";
    EXPECT_TRUE(bits[2]);
    EXPECT_TRUE(bits[3]);
    EXPECT_FALSE(bits[4]);
    EXPECT_TRUE(bits[5]);
}

TEST(MRNFStrategyTest, RetireAndDecayDoNotExemptLargeCoveredSplats) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr size_t N = 100;
    auto splats = make_test_splats(N);
    const float op85 = std::log(0.85f / 0.15f);
    splats.opacity_raw().copy_from(Tensor::full({N, 1}, op85, Device::CUDA));

    // Row 0 is a huge (>= 6x median) covered splat (reach ~ 0.176 < 0.5, peak > dead_peak 0.01).
    // Rows 1..99 are normal healthy splats (reach == 1.0).
    std::vector<float> scales(N * 3, -2.0f);
    scales[0] = 2.0f;
    scales[1] = 2.0f;
    scales[2] = 2.0f;
    splats.scaling_raw().copy_from(Tensor::from_vector(scales, {N, 3}, Device::CUDA));

    MRNF mrnf(splats);
    auto opt = param::OptimizationParameters::mrnf_defaults();
    opt.max_cap = static_cast<int>(N);
    opt.refine_every = 10;
    opt.start_refine = 0;
    opt.stop_refine = 1000;
    opt.grow_until_iter = 800;
    opt.iterations = 1000;
    opt.opacity_decay = 0.10f;
    opt.scale_decay = 0.0f;
    opt.opacity_decay_rendered_only = false;
    mrnf.initialize(opt);
    mrnf.ensure_peak_rows();

    std::vector<float> bp(N, 0.85f);
    bp[0] = 0.15f;
    mrnf._blend_peak.copy_from(Tensor::from_vector(bp, {N}, Device::CUDA));
    mrnf._blend_peak_scale = 1.0;
    mrnf._renders = Tensor::full({N}, 100.0f, Device::CUDA, DataType::Float16);

    // 1) retire_lowest_reach must retire row 0 (lowest reach) rather than exempting it via keep_covered.
    Tensor prune_mask = Tensor::zeros_bool({N}, Device::CUDA);
    mrnf.retire_lowest_reach(100, prune_mask);
    const auto bits = prune_mask.cpu().to_vector_bool();
    EXPECT_TRUE(bits[0]) << "Large covered splat must NOT be exempt from retire_lowest_reach";
    EXPECT_FALSE(bits[1]);

    // 2) apply_decay must decay row 0 at the exact same uniform rate as row 1 (no covered_factor slowdown).
    mrnf.apply_decay(0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto decayed = splats.opacity_raw().cpu().to_vector();
    EXPECT_NEAR(decayed[0], decayed[1], 1e-5f) << "Large covered splat must NOT have slowed opacity decay";
}

TEST(MRNFStrategyTest, AnisotropicScreenShareMatchesExactEllipsoidAndRotationInvariance) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;
    using namespace geosun::splat::training::kernels;

    const auto logit = [](const float p) { return std::log(p / (1.0f - p)); };
    const auto rotate_vec = [](const float qw, const float qx, const float qy, const float qz,
                               const float vx, const float vy, const float vz) {
        const float inv_n = 1.0f / std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
        const float w = qw * inv_n, x = qx * inv_n, y = qy * inv_n, z = qz * inv_n;
        const float x2 = x * x, y2 = y * y, z2 = z * z;
        const float xy = x * y, xz = x * z, yz = y * z;
        const float wx = w * x, wy = w * y, wz = w * z;
        return std::array<float, 3>{
            (1.0f - 2.0f * (y2 + z2)) * vx + (2.0f * (xy - wz)) * vy + (2.0f * (xz + wy)) * vz,
            (2.0f * (xy + wz)) * vx + (1.0f - 2.0f * (x2 + z2)) * vy + (2.0f * (yz - wx)) * vz,
            (2.0f * (xz - wy)) * vx + (2.0f * (yz + wx)) * vy + (1.0f - 2.0f * (x2 + y2)) * vz,
        };
    };

    const float op80 = logit(0.80f);
    const float ext80 = std::sqrt(2.0f * std::log(255.0f * 0.80f));

    // Arbitrary unit rotation for Case 5/6 rotation-invariance check.
    const float rw = 0.5f, rx = -0.3f, ry = 0.7f, rz = 0.4f;
    const auto rot_mean = rotate_vec(rw, rx, ry, rz, 0.30f, -0.20f, 0.45f);

    constexpr size_t N = 10;
    const std::vector<float> means_h = {
        0.0f, 0.0f, 0.50f,                       // 0: isotropic sphere
        0.0f, 0.0f, 0.21f,                       // 1: flat floor tile 21 cm under camera
        1.0f, 0.0f, 0.21f,                       // 2: grazing floor disk (foreshortened radially, full width laterally)
        1.0f, 0.0f, 0.21f,                       // 3: grazing floor plank aligned along radial axis (edge-on)
        0.0f, 0.0f, 1.50f,                       // 4: ray-aligned thin needle
        0.0f, 0.0f, 0.25f,                       // 5: camera-swallowing fat sphere
        0.30f, -0.20f, 0.45f,                    // 6: oblique triaxial ellipsoid (unrotated)
        rot_mean[0], rot_mean[1], rot_mean[2],   // 7: exact same ellipsoid & offset rotated by q_rot
        0.0f, 0.0f, 0.20f,                       // 8: soft-deleted zero quat
        0.0f, 0.0f, 0.20f,                       // 9: ultra-flat splat (s_min = 1e-12)
    };
    const std::vector<float> scales_h = {
        std::log(0.10f), std::log(0.10f), std::log(0.10f),
        std::log(0.07f), std::log(0.06f), std::log(0.001f),
        std::log(0.07f), std::log(0.06f), std::log(0.001f),
        std::log(0.07f), std::log(0.01f), std::log(0.001f),
        std::log(0.002f), std::log(0.002f), std::log(0.40f),
        std::log(0.10f), std::log(0.10f), std::log(0.10f),
        std::log(0.12f), std::log(0.05f), std::log(0.002f),
        std::log(0.12f), std::log(0.05f), std::log(0.002f),
        std::log(0.20f), std::log(0.20f), std::log(0.20f),
        std::log(0.08f), std::log(0.06f), std::log(1.0e-12f),
    };
    const std::vector<float> quats_h = {
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        rw, rx, ry, rz,
        0.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
    };
    const std::vector<float> opacities_h(N, op80);
    const std::vector<int32_t> radii_h(N * 2, 10);
    const std::vector<float> cam_pos_h = {0.0f, 0.0f, 0.0f};

    std::vector<float> host_shares(N, 0.0f);
    for (size_t i = 0; i < N; ++i) {
        host_shares[i] = gaussian_screen_share(
            means_h[i * 3 + 0], means_h[i * 3 + 1], means_h[i * 3 + 2],
            cam_pos_h[0], cam_pos_h[1], cam_pos_h[2],
            scales_h[i * 3 + 0], scales_h[i * 3 + 1], scales_h[i * 3 + 2],
            quats_h[i * 4 + 0], quats_h[i * 4 + 1], quats_h[i * 4 + 2], quats_h[i * 4 + 3],
            opacities_h[i]);
    }

    const Tensor radii = Tensor::from_vector(radii_h, {N, 2}, Device::CUDA);
    const Tensor means = Tensor::from_vector(means_h, {N, 3}, Device::CUDA);
    const Tensor scales = Tensor::from_vector(scales_h, {N, 3}, Device::CUDA);
    const Tensor quats = Tensor::from_vector(quats_h, {N, 4}, Device::CUDA);
    const Tensor opacities = Tensor::from_vector(opacities_h, {N}, Device::CUDA);
    const Tensor cam_pos = Tensor::from_vector(cam_pos_h, {3}, Device::CUDA);
    Tensor dev_shares_t = Tensor::zeros({N}, Device::CUDA, DataType::Float32);

    launch_accumulate_angular_screen_share(
        radii.ptr<int32_t>(), means.ptr<float>(), scales.ptr<float>(),
        quats.ptr<float>(), opacities.ptr<float>(), cam_pos.ptr<float>(),
        dev_shares_t.ptr<float>(), N, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto dev_shares = dev_shares_t.cpu().to_vector();

    for (size_t i = 0; i < N; ++i) {
        EXPECT_TRUE(std::isfinite(host_shares[i])) << "host non-finite at row " << i;
        EXPECT_NEAR(dev_shares[i], host_shares[i], 1.0e-5f) << "host/device mismatch at row " << i;
    }

    // 0: Exact isotropic sphere formula.
    const float r0 = 0.10f * ext80;
    const float expected_sphere = r0 / (0.50f + std::sqrt(0.50f * 0.50f - r0 * r0));
    EXPECT_NEAR(host_shares[0], expected_sphere, 1.0e-5f);

    // 1: Flat floor tile 21 cm under camera: exact half-angle atan(a_x / d) ~ 47 deg -> share ~ 0.44, never 1.0.
    const float expected_disk = std::tan(0.5f * std::atan(0.07f * ext80 / 0.21f));
    EXPECT_NEAR(host_shares[1], expected_disk, 0.02f);
    EXPECT_LT(host_shares[1], 0.55f);

    // 2: Grazing floor disk is limited by unforeshortened lateral width a_y (share ~0.097),
    //    strictly below its isotropic bounding-sphere share (~0.113).
    const float d2 = std::hypot(1.0f, 0.21f);
    const float r2_iso = 0.07f * ext80;
    const float iso2 = r2_iso / (d2 + std::sqrt(d2 * d2 - r2_iso * r2_iso));
    EXPECT_LT(host_shares[2], iso2 - 0.01f);
    EXPECT_GT(host_shares[2], 0.08f);

    // 3: Grazing floor plank aligned along radial axis is strongly foreshortened (< 0.03 vs iso ~0.113).
    EXPECT_LT(host_shares[3], 0.03f);

    // 4: Ray-aligned needle subtends tiny angle (< 0.006), whereas isotropic sphere gave ~0.58.
    EXPECT_LT(host_shares[4], 0.006f);

    // 5: Camera strictly inside sphere -> saturates to 1.0.
    EXPECT_FLOAT_EQ(host_shares[5], 1.0f);

    // 6 vs 7: Strict SO(3) rotation invariance.
    EXPECT_GT(host_shares[6], 0.20f);
    EXPECT_LT(host_shares[6], 0.60f);
    EXPECT_NEAR(host_shares[7], host_shares[6], 1.0e-4f);

    // 8: Soft-deleted zero quaternion -> 0.0.
    EXPECT_FLOAT_EQ(host_shares[8], 0.0f);

    // 9: Ultra-flat splat (s_min = 1e-12) -> finite and matches thin-disk tangent angle.
    const float expected_ultra = std::tan(0.5f * std::atan(0.08f * ext80 / 0.20f));
    EXPECT_NEAR(host_shares[9], expected_ultra, 1.0e-4f);

    // 10: Camera strictly inside an anisotropic ellipsoid (non-spherical path) -> saturates to 1.0.
    const float share_inside_aniso = gaussian_screen_share(
        0.02f, 0.01f, 0.002f, 0.0f, 0.0f, 0.0f,
        std::log(0.10f), std::log(0.04f), std::log(0.005f),
        1.0f, 0.0f, 0.0f, 0.0f, op80);
    EXPECT_FLOAT_EQ(share_inside_aniso, 1.0f);

    // 11: NaN mean or NaN log-scale (even when the other two scales match) -> 0.0.
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FLOAT_EQ(
        gaussian_screen_share(kNan, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f,
                              -3.0f, -3.0f, -3.0f, 1.0f, 0.0f, 0.0f, 0.0f, op80),
        0.0f);
    EXPECT_FLOAT_EQ(
        gaussian_screen_share(0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f,
                              kNan, -3.0f, -3.0f, 1.0f, 0.0f, 0.0f, 0.0f, op80),
        0.0f);
}

TEST(MRNFStrategyTest, ScreenShareClipHingeAndOversizeSplitControlNearWallGiants) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;
    using namespace geosun::splat::training::kernels;

    constexpr size_t N = 20;
    constexpr float kLimit = 0.08f;

    // Median largest axis = 0.025m; Row 0 (0.102m) is below the old 6x floor (0.150m) yet
    // covers share=0.45 > 0.08 from a near-wall camera, and Row 1 (0.102m) has share=0.14 in (0.08, 0.16].
    // Row 2 has share=0.05 <= 0.08 and must remain untouched.
    std::vector<float> init_scales(N * 3, std::log(0.025f));
    init_scales[0 * 3 + 0] = std::log(0.102f);
    init_scales[0 * 3 + 1] = std::log(0.090f);
    init_scales[0 * 3 + 2] = std::log(0.0003f);
    init_scales[1 * 3 + 0] = std::log(0.102f);
    init_scales[1 * 3 + 1] = std::log(0.085f);
    init_scales[1 * 3 + 2] = std::log(0.0004f);
    init_scales[2 * 3 + 0] = std::log(0.030f);
    init_scales[2 * 3 + 1] = std::log(0.028f);
    init_scales[2 * 3 + 2] = std::log(0.002f);

    std::vector<float> shares_h(N, 0.0f);
    shares_h[0] = 0.45f;
    shares_h[1] = 0.14f;
    shares_h[2] = 0.05f;

    // 1) Direct clip kernel shrinks both major axes of Row 0 & Row 1 and leaves thin axis & Row 2 untouched.
    Tensor clip_scales = Tensor::from_vector(init_scales, {N, 3}, Device::CUDA);
    Tensor shares = Tensor::from_vector(shares_h, {N}, Device::CUDA);
    launch_clip_log_scale_by_screen_share(
        clip_scales.ptr<float>(), shares.ptr<float>(), kLimit, N);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto clipped = clip_scales.cpu().to_vector();
    EXPECT_NEAR(std::exp(clipped[0 * 3 + 0]), 0.051f, 1.0e-4f);
    EXPECT_NEAR(std::exp(clipped[0 * 3 + 1]), 0.051f, 1.0e-4f);
    EXPECT_FLOAT_EQ(clipped[0 * 3 + 2], init_scales[0 * 3 + 2]);
    EXPECT_NEAR(std::exp(clipped[1 * 3 + 0]), 0.102f * (kLimit / 0.14f), 1.0e-4f);
    EXPECT_NEAR(std::exp(clipped[1 * 3 + 1]), 0.102f * (kLimit / 0.14f), 1.0e-4f);
    EXPECT_FLOAT_EQ(clipped[1 * 3 + 2], init_scales[1 * 3 + 2]);
    EXPECT_FLOAT_EQ(clipped[2 * 3 + 0], init_scales[2 * 3 + 0]);

    // 2) Batched AdamOptimizer and non-batched raw Adam hinge shrink Row 0 & Row 1 identically and spare Row 2.
    auto splats_opt = make_test_splats(N);
    splats_opt.scaling_raw().copy_from(Tensor::from_vector(init_scales, {N, 3}, Device::CUDA));
    splats_opt._max_screen_share = Tensor::from_vector(shares_h, {N}, Device::CUDA);
    AdamConfig cfg{};
    cfg.lr = 0.01f;
    AdamOptimizer opt(splats_opt, cfg);
    opt.allocate_gradients(N);
    opt.set_param_lr(ParamType::Scaling, 0.01);
    ASSERT_TRUE(opt.get_grad(ParamType::Scaling).is_valid());
    opt.set_screen_share_cap(splats_opt._max_screen_share.ptr<float>(), static_cast<int>(N), kLimit, 1.0f);
    opt.step(1);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto after_adam = splats_opt.scaling_raw().cpu().to_vector();
    EXPECT_LT(after_adam[0 * 3 + 0], init_scales[0 * 3 + 0] - 1.0e-4f);
    EXPECT_LT(after_adam[1 * 3 + 0], init_scales[1 * 3 + 0] - 1.0e-4f);
    EXPECT_FLOAT_EQ(after_adam[2 * 3 + 0], init_scales[2 * 3 + 0]);

    Tensor raw_param = Tensor::from_vector(init_scales, {N, 3}, Device::CUDA);
    Tensor raw_packed = Tensor::zeros({N * 3 * 4}, Device::CUDA, DataType::UInt8);
    Tensor raw_bounds = Tensor::zeros({1, 4}, Device::CUDA, DataType::Float32);
    Tensor raw_grad = Tensor::zeros({N, 3}, Device::CUDA, DataType::Float32);
    fast_lfs::optimizer::adam_step_joint_contiguous_raw(
        raw_param.ptr<float>(), raw_packed.ptr<uint8_t>(), raw_bounds.ptr<float>(),
        raw_grad.ptr<float>(), nullptr, 0, 1.0f,
        static_cast<int>(N), 3, 16,
        0.01f, 0.9f, 0.999f, 1e-15f,
        1.0f / (1.0f - 0.9f), 1.0f / std::sqrt(1.0f - 0.999f),
        nullptr, shares.ptr<float>(), static_cast<int>(N), kLimit, 1.0f,
        0u, static_cast<int>(N));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto after_raw = raw_param.cpu().to_vector();
    EXPECT_NEAR(after_raw[0 * 3 + 0], after_adam[0 * 3 + 0], 1.0e-5f);
    EXPECT_NEAR(after_raw[1 * 3 + 0], after_adam[1 * 3 + 0], 1.0e-5f);
    EXPECT_FLOAT_EQ(after_raw[2 * 3 + 0], init_scales[2 * 3 + 0]);

    // 3) MRNF oversize-split selects Row 1 (share = 0.14 in (0.08, 0.16]) even though 0.102m < 6x median.
    auto splats = make_test_splats(N);
    splats.scaling_raw().copy_from(Tensor::from_vector(init_scales, {N, 3}, Device::CUDA));
    MRNF mrnf(splats);
    auto opt_params = param::OptimizationParameters::mrnf_defaults();
    opt_params.max_cap = 200;
    opt_params.max_screen_share = kLimit;
    opt_params.grow_fraction = 0.8f;
    opt_params.start_refine = 0;
    opt_params.stop_refine = 1000;
    opt_params.grow_until_iter = 800;
    opt_params.iterations = 1000;
    opt_params.use_edge_map = false;
    opt_params.growth_exchange = false;
    mrnf.initialize(opt_params);

    std::vector<float> mrnf_shares(N, 0.0f);
    mrnf_shares[1] = 0.14f;
    mrnf_shares[2] = 0.05f;
    splats._max_screen_share.copy_from(Tensor::from_vector(mrnf_shares, {N}, Device::CUDA));

    std::vector<float> rw(N, 0.0f);
    rw[1] = 1.0f;
    rw[2] = 1.0f;
    mrnf._refine_weight_max.copy_from(Tensor::from_vector(rw, {N}, Device::CUDA));

    std::vector<bool> candidates(N, true);
    candidates[1] = false;
    candidates[2] = false;
    Tensor refine_candidates = Tensor::from_vector(candidates, {N}, Device::CUDA);

    const auto growth = mrnf.grow_and_split(/*iter=*/100, /*pruned_count=*/0, std::move(refine_candidates), 0);
    ASSERT_TRUE(growth.split_indices.is_valid());
    const auto split_ids = growth.split_indices.to_vector_int64();
    ASSERT_EQ(split_ids.size(), 1u);
    EXPECT_EQ(split_ids[0], 1);
}

TEST(MrnfFixesTest, LogScaleRegSurfelAspectFloorPreservesThinAxis) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr size_t kN = 2;
    // Row 0: flat surfel (s_max = exp(-3.0), s_mid = exp(-3.2), s_min = exp(-7.0) < 0.04 * s_max).
    // Row 1: isotropic splat (-3.0, -3.0, -3.0).
    const std::vector<float> init_scales = {
        -3.0f, -3.2f, -7.0f,
        -3.0f, -3.0f, -3.0f,
    };

    // 1) Non-fused gut_param_regularization_kernel: zero grad on thin axis, +coef on thick axes.
    const Tensor log_scales = Tensor::from_vector(init_scales, {kN, 3}, Device::CUDA);
    Tensor scales_grad = Tensor::zeros({kN, 3}, Device::CUDA, DataType::Float32);
    const Tensor sh0 = Tensor::zeros({kN, 3}, Device::CUDA, DataType::Float32);
    const Tensor blend_peak = Tensor::ones({kN}, Device::CUDA, DataType::Float32);
    Tensor scale_loss = Tensor::zeros({1}, Device::CUDA, DataType::Float32);

    constexpr float kLogScaleWeight = 0.06f;
    kernels::launch_gut_param_regularization(
        log_scales.ptr<float>(), scales_grad.ptr<float>(),
        sh0.ptr<float>(), nullptr, 3, static_cast<int>(kN),
        /*erank_weight=*/0.0f, /*dc_weight=*/0.0f, nullptr, nullptr, nullptr,
        kernels::GutShapeRegularization{
            .blend_peak = blend_peak.ptr<float>(),
            .log_scale_weight = kLogScaleWeight,
            .scale_loss_out = scale_loss.ptr<float>(),
        });
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto grads = scales_grad.cpu().to_vector();
    const float expected_coef = kLogScaleWeight / (3.0f * static_cast<float>(kN));
    EXPECT_NEAR(grads[0 * 3 + 0], expected_coef, 1e-7f);
    EXPECT_NEAR(grads[0 * 3 + 1], expected_coef, 1e-7f);
    EXPECT_FLOAT_EQ(grads[0 * 3 + 2], 0.0f);
    EXPECT_NEAR(grads[1 * 3 + 0], expected_coef, 1e-7f);
    EXPECT_NEAR(grads[1 * 3 + 1], expected_coef, 1e-7f);
    EXPECT_NEAR(grads[1 * 3 + 2], expected_coef, 1e-7f);

    // 2) Fused AdamOptimizer path: thin axis stays exact while thick axes shrink.
    auto splats = make_test_splats(kN);
    splats.scaling_raw().copy_from(log_scales);
    AdamConfig cfg{};
    cfg.lr = 0.01f;
    AdamOptimizer opt(splats, cfg);
    opt.allocate_gradients(kN);
    opt.set_param_lr(ParamType::Scaling, 0.01);
    ASSERT_TRUE(opt.get_grad(ParamType::Scaling).is_valid());
    opt.zero_grad(1);
    opt.set_gut_regularization(GutRegularizationConfig{
        .blend_peak = blend_peak.ptr<float>(),
        .log_scale_weight = kLogScaleWeight,
        .trust_blend_peak_for_active = true,
    });
    opt.step(1);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto after = splats.scaling_raw().cpu().to_vector();
    EXPECT_LT(after[0 * 3 + 0], init_scales[0 * 3 + 0] - 1e-4f);
    EXPECT_LT(after[0 * 3 + 1], init_scales[0 * 3 + 1] - 1e-4f);
    EXPECT_FLOAT_EQ(after[0 * 3 + 2], init_scales[0 * 3 + 2]);
    for (int a = 0; a < 3; ++a) {
        EXPECT_LT(after[1 * 3 + a], init_scales[1 * 3 + a] - 1e-4f);
    }
}

TEST(MrnfFixesTest, SurfelAspectFloorAcrossAdamDecayAndSplit) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr float kHardLogRatio = -3.6888795f; // log(0.025f) = 40:1
    constexpr float kDecayLogRatio = -3.2188758f; // log(0.04f) = 25:1

    // 1) AdamOptimizer min_scale_axis_log_ratio prevents photometric collapse past 40:1.
    auto splats = make_test_splats(1);
    splats.scaling_raw().copy_from(Tensor::from_vector({-2.0f, -2.2f, -5.5f}, {1, 3}, Device::CUDA));
    AdamConfig cfg{};
    cfg.lr = 0.5f;
    AdamOptimizer opt(splats, cfg);
    opt.allocate_gradients(1);
    opt.set_param_lr(ParamType::Scaling, 0.5);
    opt.set_min_scale_axis_log_ratio(kHardLogRatio);
    opt.zero_grad(1);
    // Strong positive gradient trying to crush axis 2 to -infinity while keeping axis 0 at -2.0.
    opt.get_grad(ParamType::Scaling).copy_from(Tensor::from_vector({0.0f, 0.0f, 10.0f}, {1, 3}, Device::CUDA));
    opt.step(1);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto after_adam = splats.scaling_raw().cpu().to_vector();
    EXPECT_NEAR(after_adam[0], -2.0f, 1e-4f);
    EXPECT_NEAR(after_adam[2], after_adam[0] + kHardLogRatio, 1e-4f);

    // 2) mrnf_decay_kernel shrinks thick axes, preserves thin axis below 25:1, and lifts collapsed axes to 40:1.
    Tensor op_raw = Tensor::zeros({2}, Device::CUDA, DataType::Float32);
    Tensor sc_raw = Tensor::from_vector(
        {-2.0f, -2.0f, -5.4f,   // row 0: ratio exp(-3.4)=0.033 (in 25:1..40:1 deadband)
         -2.0f, -2.0f, -10.0f}, // row 1: severely collapsed (3000:1) -> lifted to 40:1
        {2, 3}, Device::CUDA);
    mrnf_strategy::launch_mrnf_decay(
        op_raw.ptr<float>(), sc_raw.ptr<float>(),
        /*opacity_decay=*/0.0f, /*scale_decay=*/0.10f, /*train_t=*/0.0f, 2);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto after_decay = sc_raw.cpu().to_vector();
    EXPECT_LT(after_decay[0], -2.05f);
    EXPECT_NEAR(after_decay[2], -5.4f, 1e-4f); // untouched in 25:1..40:1 deadband
    EXPECT_NEAR(after_decay[5], after_decay[3] + kHardLogRatio, 1e-4f); // lifted to 40:1

    // 3) long_axis_split_gaussians_inplace (cap split conserve_axis_scale=0.7) never pushes s_min past 25:1/40:1.
    Tensor pos = Tensor::zeros({1, 3}, Device::CUDA, DataType::Float32);
    Tensor rot = Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA);
    Tensor scl = Tensor::from_vector({-2.0f, -2.1f, -5.3f}, {1, 3}, Device::CUDA); // 27:1 surfel
    Tensor sh0 = Tensor::zeros({1, 3}, Device::CUDA, DataType::Float32);
    Tensor op = Tensor::zeros({1}, Device::CUDA, DataType::Float32);
    Tensor pos2 = Tensor::zeros({1, 3}, Device::CUDA, DataType::Float32);
    Tensor rot2 = Tensor::zeros({1, 4}, Device::CUDA, DataType::Float32);
    Tensor scl2 = Tensor::zeros({1, 3}, Device::CUDA, DataType::Float32);
    Tensor sh02 = Tensor::zeros({1, 3}, Device::CUDA, DataType::Float32);
    Tensor op2 = Tensor::zeros({1}, Device::CUDA, DataType::Float32);
    Tensor idx = Tensor::zeros({1}, Device::CUDA, DataType::Int64);
    kernels::launch_long_axis_split_gaussians_inplace(
        pos.ptr<float>(), rot.ptr<float>(), scl.ptr<float>(), sh0.ptr<float>(), nullptr, op.ptr<float>(),
        pos2.ptr<float>(), rot2.ptr<float>(), scl2.ptr<float>(), sh02.ptr<float>(), nullptr, op2.ptr<float>(),
        idx.ptr<int64_t>(), 1, 0, nullptr, /*conserve_axis_scale=*/0.7f);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto after_split = scl.cpu().to_vector();
    const float split_smax = std::max(after_split[0], after_split[1]); // -2.1f (middle kept)
    EXPECT_GE(after_split[2], split_smax + kHardLogRatio - 1e-4f);
    // Parent thin axis (-5.3) was already within 25:1 of new_s_max (-2.1 + -3.219 = -5.319), so not shrunk further!
    EXPECT_NEAR(after_split[2], split_smax + kDecayLogRatio, 0.025f);
}

TEST(MRNFStrategyTest, ScreenShareLiveSyncPreventsWindowOvershootAndDoubleClip) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;
    using namespace geosun::splat::training::kernels;

    constexpr size_t N = 4;
    constexpr int kWindowSteps = 217;
    constexpr float kLimit = 0.08f;
    constexpr float kPenalty = 1.0f;
    constexpr float kLr = 0.005f;
    constexpr float kBeta1 = 0.9f;
    constexpr float kBeta2 = 0.999f;
    constexpr float kEps = 1e-15f;

    // Row 0: near-wall surfel (2.2cm, share=0.16 -> target 1.10cm)
    // Row 1: closer wall surfel (4.0cm, share=0.25 -> target 1.28cm)
    // Row 2: giant pancake (20.0cm, share=0.50 -> target 3.20cm)
    // Row 3: within-budget surfel (2.0cm, share=0.06 <= 0.08 -> untouched)
    const std::vector<float> init_scales = {
        std::log(0.022f), std::log(0.022f), std::log(0.0005f),
        std::log(0.040f), std::log(0.038f), std::log(0.0005f),
        std::log(0.200f), std::log(0.180f), std::log(0.0020f),
        std::log(0.020f), std::log(0.020f), std::log(0.0005f),
    };
    const std::vector<float> init_shares = {0.16f, 0.25f, 0.50f, 0.06f};

    // 1) Batched AdamOptimizer over a full 217-step refine window (including lazy steps > 100
    //    with zero blend_peak so ss_active_block tracking and flush_lazy_steps are exercised).
    //    Seed one tiny non-zero gradient step first (as every real rendered splat has v > 0
    //    so joint Adam codec keeps log_s > 0 and preserves momentum across zero-grad steps).
    auto splats = make_test_splats(N);
    splats.scaling_raw().copy_from(Tensor::from_vector(init_scales, {N, 3}, Device::CUDA));
    splats._max_screen_share = Tensor::zeros({N}, Device::CUDA, DataType::Float32);

    AdamConfig cfg{};
    cfg.lr = kLr;
    cfg.beta1 = kBeta1;
    cfg.beta2 = kBeta2;
    cfg.eps = kEps;
    AdamOptimizer opt(splats, cfg);
    opt.allocate_gradients(N);
    opt.set_param_lr(ParamType::Scaling, kLr);
    ASSERT_TRUE(opt.get_grad(ParamType::Scaling).is_valid());
    opt.get_grad(ParamType::Scaling).fill_(1e-4f);
    opt.step(1);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    // Reset scales back to init_scales after seeding v > 0, then install the window peak shares.
    splats.scaling_raw().copy_from(Tensor::from_vector(init_scales, {N, 3}, Device::CUDA));
    splats._max_screen_share.copy_from(Tensor::from_vector(init_shares, {N}, Device::CUDA));
    opt.set_screen_share_cap(
        splats._max_screen_share.ptr<float>(), static_cast<int>(N), kLimit, kPenalty);

    const Tensor zero_bp = Tensor::zeros({N}, Device::CUDA, DataType::Float32);
    for (int step = 2; step <= kWindowSteps + 1; ++step) {
        opt.set_gut_regularization(GutRegularizationConfig{
            .blend_peak = zero_bp.ptr<float>(),
            .trust_blend_peak_for_active = true,
        });
        opt.step(step);
    }
    opt.flush_lazy_steps();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto shares_before_clip = splats._max_screen_share.cpu().to_vector();
    EXPECT_LT(shares_before_clip[0], 0.10f);
    EXPECT_LT(shares_before_clip[1], 0.11f);
    EXPECT_LT(shares_before_clip[2], 0.13f);
    EXPECT_LE(shares_before_clip[3], init_shares[3]);

    // End-of-window refine clip + decay must only trim genuine remaining excess, not double-clip.
    launch_clip_log_scale_by_screen_share(
        splats.scaling_raw().ptr<float>(), splats._max_screen_share.ptr<float>(), kLimit, N);
    launch_decay_screen_share_after_clip(
        splats._max_screen_share.ptr<float>(), kLimit, N);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto final_scales = splats.scaling_raw().cpu().to_vector();
    const auto final_shares = splats._max_screen_share.cpu().to_vector();
    EXPECT_NEAR(std::exp(final_scales[0 * 3 + 0]), 0.022f * (kLimit / 0.16f), 2.0e-3f);
    EXPECT_NEAR(std::exp(final_scales[0 * 3 + 1]), 0.022f * (kLimit / 0.16f), 2.0e-3f);
    EXPECT_NEAR(final_scales[0 * 3 + 2], init_scales[0 * 3 + 2], 0.05f);

    EXPECT_NEAR(std::exp(final_scales[1 * 3 + 0]), 0.040f * (kLimit / 0.25f), 2.0e-3f);
    EXPECT_NEAR(std::exp(final_scales[1 * 3 + 1]), 0.040f * (kLimit / 0.25f), 2.0e-3f);
    EXPECT_NEAR(final_scales[1 * 3 + 2], init_scales[1 * 3 + 2], 0.05f);

    EXPECT_NEAR(std::exp(final_scales[2 * 3 + 0]), 0.200f * (kLimit / 0.50f), 4.0e-3f);
    EXPECT_NEAR(std::exp(final_scales[2 * 3 + 1]), 0.200f * (kLimit / 0.50f), 4.0e-3f);
    EXPECT_NEAR(final_scales[2 * 3 + 2], init_scales[2 * 3 + 2], 0.05f);

    // Row 3 (share = 0.06 <= 0.08) receives no screen-share hinge; only residual step-1 momentum decay.
    EXPECT_GT(std::exp(final_scales[3 * 3 + 0]), 0.018f);

    // No stale residual share should spill into the next refine window.
    for (size_t i = 0; i < N; ++i) {
        EXPECT_FLOAT_EQ(final_shares[i], 0.0f);
    }

    // 2) Non-batched raw Adam path must stay in parity with batched AdamOptimizer.
    Tensor raw_param = Tensor::from_vector(init_scales, {N, 3}, Device::CUDA);
    Tensor raw_packed = Tensor::zeros({N * 3 * 4}, Device::CUDA, DataType::UInt8);
    Tensor raw_bounds = Tensor::zeros({1, 4}, Device::CUDA, DataType::Float32);
    Tensor raw_grad = Tensor::zeros({N, 3}, Device::CUDA, DataType::Float32);
    Tensor raw_shares = Tensor::zeros({N}, Device::CUDA, DataType::Float32);
    // Matching step-1 warmup to seed v > 0
    raw_grad.fill_(1e-4f);
    fast_lfs::optimizer::adam_step_joint_contiguous_raw(
        raw_param.ptr<float>(), raw_packed.ptr<uint8_t>(), raw_bounds.ptr<float>(),
        raw_grad.ptr<float>(), nullptr, 0, 1.0f,
        static_cast<int>(N), 3, 16,
        kLr, kBeta1, kBeta2, kEps,
        static_cast<float>(1.0 / (1.0 - kBeta1)),
        static_cast<float>(1.0 / std::sqrt(1.0 - kBeta2)),
        nullptr, nullptr, 0, 0.0f, 0.0f,
        0u, static_cast<int>(N));
    raw_grad.zero_();
    raw_param.copy_from(Tensor::from_vector(init_scales, {N, 3}, Device::CUDA));
    raw_shares.copy_from(Tensor::from_vector(init_shares, {N}, Device::CUDA));
    for (int step = 2; step <= kWindowSteps + 1; ++step) {
        const float bc1 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(kBeta1), step)));
        const float bc2 = static_cast<float>(1.0 / std::sqrt(1.0 - std::pow(static_cast<double>(kBeta2), step)));
        fast_lfs::optimizer::adam_step_joint_contiguous_raw(
            raw_param.ptr<float>(), raw_packed.ptr<uint8_t>(), raw_bounds.ptr<float>(),
            raw_grad.ptr<float>(), nullptr, 0, 1.0f,
            static_cast<int>(N), 3, 16,
            kLr, kBeta1, kBeta2, kEps, bc1, bc2,
            nullptr, raw_shares.ptr<float>(), static_cast<int>(N), kLimit, kPenalty,
            0u, static_cast<int>(N));
    }
    launch_clip_log_scale_by_screen_share(
        raw_param.ptr<float>(), raw_shares.ptr<float>(), kLimit, N);
    launch_decay_screen_share_after_clip(
        raw_shares.ptr<float>(), kLimit, N);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto raw_final_scales = raw_param.cpu().to_vector();
    const auto raw_final_shares = raw_shares.cpu().to_vector();
    for (size_t i = 0; i < N * 3; ++i) {
        EXPECT_NEAR(raw_final_scales[i], final_scales[i], 2.0e-3f);
    }
    for (size_t i = 0; i < N; ++i) {
        EXPECT_FLOAT_EQ(raw_final_shares[i], 0.0f);
    }

    // 3) Gradient-driven scale shrink also reduces _max_screen_share, while growth never raises it.
    auto splats_grad = make_test_splats(2);
    const std::vector<float> grad_scales = {
        std::log(0.050f), std::log(0.050f), std::log(0.050f),
        std::log(0.050f), std::log(0.050f), std::log(0.050f),
    };
    splats_grad.scaling_raw().copy_from(Tensor::from_vector(grad_scales, {2, 3}, Device::CUDA));
    splats_grad._max_screen_share = Tensor::from_vector({0.06f, 0.06f}, {2}, Device::CUDA);

    AdamConfig grad_cfg{};
    grad_cfg.lr = 0.1f;
    AdamOptimizer opt_grad(splats_grad, grad_cfg);
    opt_grad.allocate_gradients(2);
    opt_grad.set_param_lr(ParamType::Scaling, 0.1);
    opt_grad.set_screen_share_cap(splats_grad._max_screen_share.ptr<float>(), 2, kLimit, 0.0f);
    // Row 0 positive grad -> shrinks all 3 axes; Row 1 negative grad -> grows all 3 axes.
    opt_grad.get_grad(ParamType::Scaling).copy_from(
        Tensor::from_vector({1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f}, {2, 3}, Device::CUDA));
    opt_grad.step(1);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto g_scales = splats_grad.scaling_raw().cpu().to_vector();
    const auto g_shares = splats_grad._max_screen_share.cpu().to_vector();
    const float expected_shrunk_share = 0.06f * std::exp(g_scales[0] - grad_scales[0]);
    EXPECT_LT(g_scales[0], grad_scales[0] - 0.05f);
    EXPECT_NEAR(g_shares[0], expected_shrunk_share, 1.0e-5f);
    EXPECT_GT(g_scales[3], grad_scales[3] + 0.05f);
    EXPECT_FLOAT_EQ(g_shares[1], 0.06f);
}

TEST(MRNFStrategyTest, ScreenShareAfterLogScaleChangePreservesInvariants) {
    using namespace geosun::splat::training;

    // Exact linear decay on shrink.
    const float shrunk = screen_share_after_log_scale_change(0.24f, std::log(0.08f), std::log(0.04f));
    EXPECT_NEAR(shrunk, 0.12f, 1e-6f);

    // No-op on growth, equality, zero/negative share, or non-finite inputs.
    EXPECT_FLOAT_EQ(screen_share_after_log_scale_change(0.12f, -3.0f, -2.5f), 0.12f);
    EXPECT_FLOAT_EQ(screen_share_after_log_scale_change(0.12f, -3.0f, -3.0f), 0.12f);
    EXPECT_FLOAT_EQ(screen_share_after_log_scale_change(0.0f, -2.0f, -3.0f), 0.0f);
    EXPECT_FLOAT_EQ(screen_share_after_log_scale_change(-0.1f, -2.0f, -3.0f), -0.1f);
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    EXPECT_TRUE(std::isnan(screen_share_after_log_scale_change(kNan, -2.0f, -3.0f)));
    EXPECT_FLOAT_EQ(screen_share_after_log_scale_change(0.20f, kNan, -3.0f), 0.20f);
    EXPECT_FLOAT_EQ(screen_share_after_log_scale_change(0.20f, -2.0f, kNan), 0.20f);
    EXPECT_FLOAT_EQ(screen_share_after_log_scale_change(0.20f, -2.0f, -kInf), 0.20f);

    // Conservative upper bound for spheres across shrink factors.
    const float op80 = std::log(0.8f / 0.2f);
    for (float s0 : {0.02f, 0.05f, 0.10f}) {
        const float before = gaussian_screen_share(
            0.0f, 0.0f, 0.5f, 0.0f, 0.0f, 0.0f,
            std::log(s0), std::log(s0), std::log(s0),
            1.0f, 0.0f, 0.0f, 0.0f, op80);
        for (float factor : {0.95f, 0.70f, 0.50f, 0.25f}) {
            const float s1 = s0 * factor;
            const float after = gaussian_screen_share(
                0.0f, 0.0f, 0.5f, 0.0f, 0.0f, 0.0f,
                std::log(s1), std::log(s1), std::log(s1),
                1.0f, 0.0f, 0.0f, 0.0f, op80);
            const float predicted = screen_share_after_log_scale_change(before, std::log(s0), std::log(s1));
            EXPECT_LE(after, predicted + 1e-6f);
        }
    }
}

TEST(MRNFStrategyTest, ScreenShareLazyFlushSyncsMomentumCatchup) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr size_t N = 4;
    constexpr float kLimit = 0.08f;
    constexpr float kLr = 0.02f;

    auto splats = make_test_splats(N);
    const std::vector<float> init_scales(N * 3, std::log(0.050f));
    splats.scaling_raw().copy_from(Tensor::from_vector(init_scales, {N, 3}, Device::CUDA));
    splats._max_screen_share = Tensor::zeros({N}, Device::CUDA, DataType::Float32);

    AdamConfig cfg{};
    cfg.lr = kLr;
    AdamOptimizer opt(splats, cfg);
    opt.allocate_gradients(N);
    opt.set_param_lr(ParamType::Scaling, kLr);
    opt.set_screen_share_cap(splats._max_screen_share.ptr<float>(), static_cast<int>(N), kLimit, 1.0f);

    // Advance past step 100 with positive scaling gradient so allow_lazy=1 engages and m > 0, v > 0.
    const Tensor ones_bp = Tensor::ones({N}, Device::CUDA, DataType::Float32);
    for (int step = 1; step <= 101; ++step) {
        opt.get_grad(ParamType::Scaling).fill_(1.0f);
        opt.set_gut_regularization(GutRegularizationConfig{
            .blend_peak = ones_bp.ptr<float>(),
            .trust_blend_peak_for_active = true,
        });
        opt.step(step);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    // Reset scales and install below-limit _max_screen_share so ss_active_block clears and steps skip lazily.
    splats.scaling_raw().copy_from(Tensor::from_vector(init_scales, {N, 3}, Device::CUDA));
    splats._max_screen_share.copy_from(Tensor::from_vector({0.06f, 0.06f, 0.06f, 0.06f}, {N}, Device::CUDA));

    const Tensor zero_bp = Tensor::zeros({N}, Device::CUDA, DataType::Float32);
    for (int step = 102; step <= 116; ++step) {
        opt.set_gut_regularization(GutRegularizationConfig{
            .blend_peak = zero_bp.ptr<float>(),
            .trust_blend_peak_for_active = true,
        });
        opt.step(step);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    // Before flush, lazy blocks have skipped all 15 steps: scales and shares remain untouched.
    const auto pre_flush_scales = splats.scaling_raw().cpu().to_vector();
    const auto pre_flush_shares = splats._max_screen_share.cpu().to_vector();
    EXPECT_FLOAT_EQ(pre_flush_scales[0], init_scales[0]);
    EXPECT_FLOAT_EQ(pre_flush_shares[0], 0.06f);

    // flush_lazy_steps catches up the 15-step momentum decay and must sync _max_screen_share in lockstep.
    opt.flush_lazy_steps();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto post_flush_scales = splats.scaling_raw().cpu().to_vector();
    const auto post_flush_shares = splats._max_screen_share.cpu().to_vector();
    EXPECT_LT(post_flush_scales[0], init_scales[0] - 0.01f);
    const float expected_share = 0.06f * std::exp(post_flush_scales[0] - init_scales[0]);
    EXPECT_NEAR(post_flush_shares[0], expected_share, 1e-5f);
}

TEST(MRNFStrategyTest, MrnfRefineSplitsBeforeScreenShareClipWithoutDoubleShrink) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr size_t N = 16;
    constexpr float kLimit = 0.08f;

    auto splats = make_test_splats(N);
    std::vector<float> init_pos(N * 3, 0.0f);
    std::vector<float> init_scales(N * 3, std::log(0.010f));
    std::vector<float> init_opac(N, std::log(0.85f / 0.15f));
    for (size_t i = 0; i < N; ++i) {
        init_pos[i * 3 + 0] = static_cast<float>(i);
    }
    // Row 0: elongated near-wall tile in (limit, 2*limit] (0.024m x 0.014m, share = 0.14).
    //        Must be split at unclipped 0.024m (children at +/-0.012m, long axis 0.012m) rather than
    //        first clipped to 0.0137m and then split to 0.00685m.
    init_scales[0 * 3 + 0] = std::log(0.024f);
    init_scales[0 * 3 + 1] = std::log(0.014f);
    init_scales[0 * 3 + 2] = std::log(0.0005f);
    // Row 1: giant floater > 2*limit (0.200m sphere, share = 0.50).
    //        Ineligible for oversize split -> must still be clipped 2x to 0.100m with residual share 0.25.
    init_scales[1 * 3 + 0] = std::log(0.200f);
    init_scales[1 * 3 + 1] = std::log(0.200f);
    init_scales[1 * 3 + 2] = std::log(0.200f);

    splats.means().copy_from(Tensor::from_vector(init_pos, {N, 3}, Device::CUDA));
    splats.scaling_raw().copy_from(Tensor::from_vector(init_scales, {N, 3}, Device::CUDA));
    splats.opacity_raw().copy_from(Tensor::from_vector(init_opac, {N, 1}, Device::CUDA));

    MRNF mrnf(splats);
    auto opt_params = param::OptimizationParameters::mrnf_defaults();
    opt_params.max_cap = 200;
    opt_params.max_screen_share = kLimit;
    opt_params.grow_fraction = 0.8f;
    opt_params.start_refine = 0;
    opt_params.stop_refine = 1000;
    opt_params.grow_until_iter = 800;
    opt_params.refine_every = 10;
    opt_params.iterations = 1000;
    opt_params.scale_decay = 0.0f;
    opt_params.opacity_decay = 0.0f;
    opt_params.use_edge_map = false;
    opt_params.growth_exchange = false;
    opt_params.means_noise_weight = 0.0f;
    mrnf.initialize(opt_params);

    std::vector<float> shares_h(N, 0.02f);
    shares_h[0] = 0.14f;
    shares_h[1] = 0.50f;
    splats._max_screen_share.copy_from(Tensor::from_vector(shares_h, {N}, Device::CUDA));

    // Populate step densification_info: Row 0 gets error (so _refine_weight_max > 0 for oversize split),
    // Rows 2..11 get both weight and error so est_desired = round(10 * 0.8) = 8 -> oversize_cap >= 1.
    // Row 1 gets zero error/weight so it is never picked for normal or oversize split.
    std::vector<float> info_h(4 * N, 0.0f);
    info_h[1 * N + 0] = 1.0f; // Row 0 error -> _refine_weight_max[0] = 1.0 (oversize split eligible)
    for (size_t i = 2; i < 12; ++i) {
        info_h[0 * N + i] = 1.0f; // weight/visibility
        info_h[1 * N + i] = 1.0f; // error
    }
    splats._densification_info.copy_from(Tensor::from_vector(info_h, {4, N}, Device::CUDA));

    RenderOutput dummy_ro{};
    mrnf.post_backward(10, dummy_ro);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    ASSERT_GT(static_cast<size_t>(splats.size()), N);
    const auto after_pos = splats.means().cpu().to_vector();
    const auto after_scales = splats.scaling_raw().cpu().to_vector();
    const auto after_shares = splats._max_screen_share.cpu().to_vector();

    // Row 0 was split BEFORE clipping:
    //   unclipped 0.024m * 0.50 = 0.0120m (not clipped 0.0137m * 0.50 = 0.00685m),
    //   and center shifted by +0.5 * 0.024m = +0.012m from x=0 (not +0.00685m).
    EXPECT_NEAR(std::exp(after_scales[0 * 3 + 0]), 0.0120f, 5e-4f);
    EXPECT_NEAR(std::exp(after_scales[0 * 3 + 1]), 0.014f * 0.85f, 5e-4f);
    EXPECT_NEAR(after_pos[0 * 3 + 0], 0.0120f, 5e-4f);
    EXPECT_FLOAT_EQ(after_shares[0], 0.0f);

    // Row 1 (unsplit > 2*limit giant) is still clipped 2x to 0.100m with 0.25 residual share.
    EXPECT_NEAR(std::exp(after_scales[1 * 3 + 0]), 0.100f, 1e-3f);
    EXPECT_NEAR(std::exp(after_scales[1 * 3 + 1]), 0.100f, 1e-3f);
    EXPECT_NEAR(std::exp(after_scales[1 * 3 + 2]), 0.100f, 1e-3f);
    EXPECT_NEAR(after_shares[1], 0.25f, 1e-5f);
}

namespace {

    std::shared_ptr<geosun::splat::training::CameraDataset> make_dummy_mrnf_views(const size_t count) {
        using namespace geosun::splat::core;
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
    }

    float logit_f(const float p) {
        return std::log(p / (1.0f - p));
    }

} // namespace

TEST(MRNFStrategyTest, GrowthExchangeViewFrequencyInvarianceAndOpacityReach) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr size_t N = 8;
    auto splats = make_test_splats(N);
    // Opacities:
    //   0: few-view solid back wall  (op=0.50, 2 views, cov=2.0, peak=0.50 -> w_peak=0.50, eff_reach=1.0, area=2.0)
    //   1: many-view corridor wall   (op=0.85, 20 views, cov=3.0, peak=0.85 -> w_peak=0.85, eff_reach=1.0, area=3.0->cap 2)
    //   2: occluded floor blob       (op=0.85, 20 views, cov=3.0, peak=0.20 -> w_peak=0.20, eff_reach=0.235)
    //   3: translucent veil          (op=0.08, 20 views, cov=30.0, peak=0.08 -> w_peak=0.08, eff_reach=0.08/0.35=0.229)
    //   4: stale low-view occluded   (op=0.85, decayed views=0.167, imp=0.333, w_peak=0.85, bp=0.03 -> eff_peak=0.15)
    //   5: corrupted NaN / zero row  -> must score 0.0 and be evicted first without NaN propagation
    //   6: high-v0 newly occluded    (op=0.85, stale views=20.0, imp=60.0, w_peak=0.85, bp=0.03 -> MUST NOT freeze!)
    //   7: active 1-view cross-epoch (op=0.85, decayed views=0.58, imp=1.16, w_peak=0.85, bp=0.18 -> MUST survive!)
    splats.opacity_raw().copy_from(Tensor::from_vector(
        {logit_f(0.50f), logit_f(0.85f), logit_f(0.85f), logit_f(0.08f),
         logit_f(0.85f), logit_f(0.85f), logit_f(0.85f), logit_f(0.85f)},
        {N, 1}, Device::CUDA));

    MRNF mrnf(splats);
    auto opt = param::OptimizationParameters::mrnf_defaults();
    opt.max_cap = 100;
    opt.refine_every = 10;
    opt.start_refine = 0;
    opt.stop_refine = 1000;
    opt.grow_until_iter = 800;
    opt.growth_exchange = true;
    mrnf.initialize(opt);
    mrnf.ensure_densification_info_shape();
    mrnf.ensure_peak_rows();
    // Large capture (600 views): view_floor must remain 1.0f (not 4.0f) so 1-2 view solid walls are not penalized.
    mrnf.set_training_dataset(make_dummy_mrnf_views(600));
    EXPECT_FLOAT_EQ(mrnf.exchange_view_floor(), 1.0f);

    // Populate exchange stats via real step folding (unfused dense path):
    auto fold_step = [&](const std::vector<float>& cov, const std::vector<float>& peak, const int iter) {
        std::vector<float> info(4 * N, 0.0f);
        const auto cur_info = splats._densification_info.cpu().to_vector();
        ASSERT_EQ(cur_info.size(), 4 * N);
        info = cur_info;
        for (size_t i = 0; i < N; ++i) {
            info[i] = cov[i];
            info[N + i] = 0.0f;
        }
        splats._densification_info.copy_from(Tensor::from_vector(info, {4, N}, Device::CUDA));
        mrnf._step_blend_peak.copy_from(Tensor::from_vector(peak, {N}, Device::CUDA));
        mrnf.fold_step_error(iter);
    };

    // Window 1: Splat 4 seen once (cov=2.0, peak=0.85) -> decays in window 2 to views=0.167, imp=0.333, w_peak=0.85.
    splats._densification_info.zero_();
    fold_step({0.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 0.0f},
              {0.0f, 0.0f, 0.0f, 0.0f, 0.85f, 0.0f, 0.0f, 0.0f}, 10);
    mrnf.update_exchange_importance();

    mrnf.set_training_dataset(make_dummy_mrnf_views(12));
    EXPECT_FLOAT_EQ(mrnf.exchange_view_floor(), 1.0f);

    // Window 2: Splat 4 unseen (decays by keep=1/6); Splats 0..3 & 6 receive their views.
    splats._densification_info.zero_();
    for (int s = 0; s < 2; ++s) {
        fold_step({2.0f, 3.0f, 3.0f, 30.0f, 0.0f, 0.0f, 3.0f, 0.0f},
                  {0.50f, 0.85f, 0.20f, 0.08f, 0.0f, 0.0f, 0.85f, 0.0f}, 20 + s);
    }
    for (int s = 2; s < 20; ++s) {
        fold_step({0.0f, 3.0f, 3.0f, 30.0f, 0.0f, 0.0f, 3.0f, 0.0f},
                  {0.0f, 0.85f, 0.20f, 0.08f, 0.0f, 0.0f, 0.85f, 0.0f}, 20 + s);
    }
    mrnf.update_exchange_importance();

    // Restore 600-view dataset to prove selection is invariant even on 600-view captures.
    mrnf.set_training_dataset(make_dummy_mrnf_views(600));
    mrnf._exchange_windows = 100;
    mrnf._exchange_birth = Tensor::zeros({N}, Device::CUDA, DataType::Float16);
    mrnf._refine_weight_max = Tensor::full({N}, 0.2f, Device::CUDA);
    // Global _blend_peak (MRNF_EXCHANGE_ACTIVE_DECAY_FLOOR = 0.20):
    //   0: decayed 0.25 (still >= 0.20 * 0.50 -> full eff_reach=1.0)
    //   4: decayed 0.03 (stale low-v occluded -> eff_peak=0.15)
    //   6: decayed 0.03 (stale high-v=20 newly occluded -> eff_peak=0.15, score=0.250 < veil 0.323!)
    //   7: decayed 0.18 (active 1-view ~1.7x epoch shuffled gap, views=0.58, imp=1.16 -> eff_reach=1.0, score=1.08!)
    mrnf._blend_peak = Tensor::from_vector(
        {0.25f, 0.85f, 0.20f, 0.08f, 0.03f, std::numeric_limits<float>::quiet_NaN(), 0.03f, 0.18f},
        {N}, Device::CUDA)
                           .to(DataType::Float16);
    mrnf._blend_peak_scale = 1.0;

    auto imp_h = mrnf._exchange_importance_sum.cpu().to_vector();
    auto views_h = mrnf._exchange_view_count.cpu().to_vector();
    auto peak_h = mrnf._exchange_peak_sum.cpu().to_vector();
    imp_h[5] = std::numeric_limits<float>::quiet_NaN();
    views_h[5] = std::numeric_limits<float>::quiet_NaN();
    peak_h[5] = std::numeric_limits<float>::quiet_NaN();
    views_h[7] = 0.58f;
    imp_h[7] = 1.16f;
    peak_h[7] = 1.16f * 0.85f;
    mrnf._exchange_importance_sum.copy_from(Tensor::from_vector(imp_h, {N}, Device::CUDA));
    mrnf._exchange_view_count.copy_from(Tensor::from_vector(views_h, {N}, Device::CUDA));
    mrnf._exchange_peak_sum.copy_from(Tensor::from_vector(peak_h, {N}, Device::CUDA));

    const auto victims = mrnf.select_exchange_victims(5);
    ASSERT_TRUE(victims.is_valid());
    const auto v = victims.cpu().to_vector_int64();
    ASSERT_EQ(v.size(), 5u);
    // Exact victim order:
    //   5 (NaN -> 0.0) < 4 (stale low-v -> 0.102) < 6 (stale high-v=20 newly occluded -> 0.250)
    //   < 3 (translucent veil -> 0.323) < 2 (occluded floor blob -> 0.333).
    // All 3 active solid surfaces survive: 7 (1-view cross-epoch gap, 1.08), 0 (2-view back wall, 1.41), 1 (20-view wall, 1.41)!
    EXPECT_EQ(v[0], 5);
    EXPECT_EQ(v[1], 4);
    EXPECT_EQ(v[2], 6);
    EXPECT_EQ(v[3], 3);
    EXPECT_EQ(v[4], 2);

    // Verify for_each_gaussian_row visits _exchange_peak_sum & _exchange_window_peak_sum, and reset_exchange_state clears both.
    bool saw_peak_sum = false;
    bool saw_window_peak_sum = false;
    mrnf.for_each_gaussian_row([&](Tensor& t) {
        if (&t == &mrnf._exchange_peak_sum) saw_peak_sum = true;
        if (&t == &mrnf._exchange_window_peak_sum) saw_window_peak_sum = true;
    });
    EXPECT_TRUE(saw_peak_sum);
    EXPECT_TRUE(saw_window_peak_sum);
    mrnf.reset_exchange_state();
    EXPECT_FALSE(mrnf._exchange_peak_sum.is_valid());
    EXPECT_FALSE(mrnf._exchange_window_peak_sum.is_valid());
}

TEST(MRNFStrategyTest, GrowthExchangeCoverageWeightedPeakSparesCornerSplatsAndFoldsAllPaths) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr size_t N = 3;
    // Splat 0: corner splat seen in 2 front views (cov=5.0, peak=0.85) + 8 grazing views (cov=0.02, peak=0.01)
    //          -> w_peak = (2*5*0.85 + 8*0.02*0.01) / (10.16) = 0.8368 -> eff_reach = 0.9845!
    // Splat 1: always-dim occluded blob seen in 10 views (cov=1.0, peak=0.30) -> w_peak = 0.30 -> eff_reach = 0.353
    // Splat 2: solid reference wall seen in 10 views (cov=2.0, peak=0.85) -> w_peak = 0.85 -> eff_reach = 1.0
    enum class FoldPath { UnfusedDense, FusedSparse, FusedAoSScatter };

    auto run_path = [&](const FoldPath path) {
        auto splats = make_test_splats(N);
        splats.opacity_raw().copy_from(Tensor::full({N, 1}, logit_f(0.85f), Device::CUDA));
        MRNF mrnf(splats);
        auto opt = param::OptimizationParameters::mrnf_defaults();
        opt.max_cap = 100;
        opt.refine_every = 50;
        opt.start_refine = 0;
        opt.stop_refine = 1000;
        opt.grow_until_iter = 800;
        opt.growth_exchange = true;
        opt.means_noise_weight = 0.0f;
        opt.use_edge_map = false;
        mrnf.initialize(opt);
        mrnf.ensure_densification_info_shape();
        mrnf.ensure_peak_rows();
        mrnf.set_training_dataset(make_dummy_mrnf_views(100));

        const std::vector<int32_t> all_gids = {0, 1, 2};
        const Tensor vis_gids_t = Tensor::from_vector(all_gids, {N}, Device::CUDA);

        // Pre-allocate AoS dummy buffers for FusedAoSScatter path.
        Tensor vm = Tensor::zeros({N, 3}, Device::CUDA);
        Tensor vq = Tensor::zeros({N, 4}, Device::CUDA);
        Tensor vs = Tensor::zeros({N, 3}, Device::CUDA);
        Tensor vc = Tensor::zeros({N, 3}, Device::CUDA);
        Tensor vo = Tensor::zeros({N}, Device::CUDA);
        Tensor viewmat = Tensor::eye(4, Device::CUDA);
        std::vector<gsplat_lfs::VisibleSplat> vs_host(N);
        std::memset(vs_host.data(), 0, sizeof(gsplat_lfs::VisibleSplat) * N);
        Tensor vs_dev = Tensor::empty({N * sizeof(gsplat_lfs::VisibleSplat)}, Device::CUDA, DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(vs_dev.data_ptr(), vs_host.data(),
                             N * sizeof(gsplat_lfs::VisibleSplat), cudaMemcpyHostToDevice),
                  cudaSuccess);
        Tensor aos_dev = Tensor::empty({N * sizeof(gsplat_lfs::CompactVjpLine)}, Device::CUDA, DataType::UInt8);

        for (int step = 0; step < 10; ++step) {
            const float c0 = (step < 2) ? 5.0f : 0.02f;
            const float p0 = (step < 2) ? 0.85f : 0.01f;
            const std::vector<float> cov = {c0, 1.0f, 2.0f};
            const std::vector<float> pk = {p0, 0.30f, 0.85f};
            const int iter = step + 1;

            if (path == FoldPath::UnfusedDense) {
                auto info = splats._densification_info.cpu().to_vector();
                for (size_t i = 0; i < N; ++i) {
                    info[i] = cov[i];
                    info[N + i] = 0.0f;
                }
                splats._densification_info.copy_from(Tensor::from_vector(info, {4, N}, Device::CUDA));
                mrnf._step_blend_peak.copy_from(Tensor::from_vector(pk, {N}, Device::CUDA));
                mrnf._has_step_vis_gids = false;
                mrnf.fold_step_error(iter);
            } else if (path == FoldPath::FusedSparse) {
                auto info = splats._densification_info.cpu().to_vector();
                for (size_t i = 0; i < N; ++i) {
                    info[i] = cov[i];
                    info[N + i] = 0.0f;
                }
                splats._densification_info.copy_from(Tensor::from_vector(info, {4, N}, Device::CUDA));
                mrnf._step_blend_peak.copy_from(Tensor::from_vector(pk, {N}, Device::CUDA));
                mrnf._step_vis_gids = vis_gids_t.clone();
                mrnf._step_vis_gids_model_size = N;
                mrnf._has_step_vis_gids = true;
                RenderOutput dummy{};
                mrnf.post_backward(iter, dummy);
            } else {
                std::vector<gsplat_lfs::CompactVjpLine> lines(N);
                std::memset(lines.data(), 0, sizeof(gsplat_lfs::CompactVjpLine) * N);
                for (size_t i = 0; i < N; ++i) {
                    lines[i].f[19] = pk[i];  // blend_peak (v4.w)
                    lines[i].f[20] = cov[i]; // dens_w (v5.x)
                }
                ASSERT_EQ(cudaMemcpy(aos_dev.data_ptr(), lines.data(),
                                     N * sizeof(gsplat_lfs::CompactVjpLine), cudaMemcpyHostToDevice),
                          cudaSuccess);
                gsplat_lfs::CompactVjpGradBuf cvjp{};
                cvjp.nnz = static_cast<uint32_t>(N);
                cvjp.aos = reinterpret_cast<gsplat_lfs::CompactVjpLine*>(aos_dev.data_ptr());

                gsplat_lfs::FusedScatterPostBwd fused{};
                ASSERT_TRUE(mrnf.prepare_fused_post_backward(
                    iter, false, N, N, vis_gids_t.ptr<int32_t>(), nullptr, fused));
                gsplat_lfs::launch_visible_splat_aos_vjp_scatter_kernel(
                    reinterpret_cast<const gsplat_lfs::VisibleSplat*>(vs_dev.data_ptr()),
                    splats.means().ptr<float>(), splats.rotation_raw().ptr<float>(),
                    splats.scaling_raw().ptr<float>(), splats.opacity_raw().ptr<float>(),
                    nullptr, nullptr, vis_gids_t.ptr<int32_t>(),
                    viewmat.ptr<float>(), true, 3u, cvjp,
                    vm.ptr<float>(), vq.ptr<float>(), vs.ptr<float>(), vc.ptr<float>(), vo.ptr<float>(),
                    nullptr, nullptr, nullptr, mrnf._step_blend_peak.ptr<float>(),
                    true, nullptr, nullptr, false, true, fused);
                mrnf.mark_fused_post_backward_applied(iter, nullptr);
            }
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        }

        mrnf.update_exchange_importance();
        // Verify exact coverage-weighted peak sum accumulation across all 3 fold paths.
        ASSERT_TRUE(mrnf._exchange_peak_sum.is_valid());
        const auto peak_sum_h = mrnf._exchange_peak_sum.cpu().to_vector();
        ASSERT_EQ(peak_sum_h.size(), N);
        EXPECT_NEAR(peak_sum_h[0], 2.0f * 5.0f * 0.85f + 8.0f * 0.02f * 0.01f, 5e-3f);
        EXPECT_NEAR(peak_sum_h[1], 10.0f * 1.0f * 0.30f, 5e-3f);
        EXPECT_NEAR(peak_sum_h[2], 10.0f * 2.0f * 0.85f, 0.02f);
        mrnf._exchange_windows = 100;
        mrnf._exchange_birth = Tensor::zeros({N}, Device::CUDA, DataType::Float16);
        mrnf._refine_weight_max = Tensor::full({N}, 0.2f, Device::CUDA);
        // Decay global _blend_peak[0] below Splat 1 (0.20 < 0.30) to verify coverage-weighted peak dominates!
        mrnf._blend_peak = Tensor::from_vector({0.20f, 0.30f, 0.85f}, {N}, Device::CUDA).to(DataType::Float16);
        mrnf._blend_peak_scale = 1.0;

        const auto v1 = mrnf.select_exchange_victims(1).cpu().to_vector_int64();
        ASSERT_EQ(v1.size(), 1u);
        EXPECT_EQ(v1[0], 1) << "Corner splat 0 must beat always-dim splat 1 on path " << static_cast<int>(path);

        // Verify compact_splats preserves surviving corner splat's peak state and drops removed row 1.
        mrnf.compact_splats(Tensor::from_vector({true, false, true}, {N}, Device::CUDA));
        ASSERT_EQ(splats.size(), 2);
        ASSERT_EQ(mrnf._exchange_peak_sum.numel(), 2u);
        const auto compacted_pk = mrnf._exchange_peak_sum.cpu().to_vector();
        EXPECT_NEAR(compacted_pk[0], 2.0f * 5.0f * 0.85f + 8.0f * 0.02f * 0.01f, 5e-3f);
        EXPECT_NEAR(compacted_pk[1], 10.0f * 2.0f * 0.85f, 0.02f);
        // After compaction: row 0 is former corner splat 0, row 1 is former solid splat 2.
        // Force row 1's _exchange_importance_sum lower than row 0 only slightly, or set row 1 global peak higher
        // while keeping row 0's global peak decayed at 0.20; row 0 must still have high eff_reach via compacted peak_sum.
        mrnf._blend_peak = Tensor::from_vector({0.20f, 0.85f}, {2}, Device::CUDA).to(DataType::Float16);
        mrnf._blend_peak_scale = 1.0;
        // Now test record_exchange_births resets split parent row 0 and appended newborn row 2 to zero.
        mrnf._exchange_free_before_growth = Tensor::zeros_bool({2}, Device::CUDA);
        splats.means() = Tensor::cat({splats.means(), Tensor::zeros({1, 3}, Device::CUDA)}, 0);
        splats.sh0() = Tensor::cat({splats.sh0(), Tensor::zeros({1, 1, 3}, Device::CUDA)}, 0);
        splats.scaling_raw() = Tensor::cat({splats.scaling_raw(), Tensor::full({1, 3}, -3.0f, Device::CUDA)}, 0);
        splats.rotation_raw() = Tensor::cat({splats.rotation_raw(), Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA)}, 0);
        splats.opacity_raw() = Tensor::cat({splats.opacity_raw(), Tensor::full({1, 1}, logit_f(0.85f), Device::CUDA)}, 0);
        mrnf._free_mask = Tensor::zeros_bool({3}, Device::CUDA);
        mrnf.record_exchange_births(Tensor::zeros({1}, Device::CUDA, DataType::Int64));
        ASSERT_EQ(mrnf._exchange_importance_sum.numel(), 3u);
        ASSERT_EQ(mrnf._exchange_peak_sum.numel(), 3u);
        const auto birth_imp = mrnf._exchange_importance_sum.cpu().to_vector();
        const auto birth_pk = mrnf._exchange_peak_sum.cpu().to_vector();
        EXPECT_FLOAT_EQ(birth_imp[0], 0.0f);
        EXPECT_GT(birth_imp[1], 10.0f);
        EXPECT_FLOAT_EQ(birth_imp[2], 0.0f);
        EXPECT_FLOAT_EQ(birth_pk[0], 0.0f);
        EXPECT_NEAR(birth_pk[1], 10.0f * 2.0f * 0.85f, 0.02f);
        EXPECT_FLOAT_EQ(birth_pk[2], 0.0f);
    };

    run_path(FoldPath::UnfusedDense);
    run_path(FoldPath::FusedSparse);
    run_path(FoldPath::FusedAoSScatter);
}

TEST(MRNFStrategyTest, RetireKeyProtectsActiveFewViewSolidSurfaceWithoutSlowingOccludedRetirement) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    // 334 splats at max_cap=334 -> MRNF_RETIRE_SHARE (0.015) * 334 = 5 retirees at first cap refine.
    constexpr size_t N = 334;
    auto splats = make_test_splats(N);
    splats.opacity_raw().copy_from(Tensor::full({N, 1}, logit_f(0.85f), Device::CUDA));

    MRNF mrnf(splats);
    auto opt = param::OptimizationParameters::mrnf_defaults();
    opt.max_cap = static_cast<int>(N);
    opt.refine_every = 10;
    opt.start_refine = 0;
    opt.stop_refine = 1000;
    opt.grow_until_iter = 800;
    opt.growth_exchange = true;
    mrnf.initialize(opt);
    mrnf.ensure_densification_info_shape();
    mrnf.ensure_peak_rows();
    mrnf.set_training_dataset(make_dummy_mrnf_views(12));

    auto fold_step = [&](const std::vector<float>& cov, const std::vector<float>& peak, const int iter) {
        auto info = splats._densification_info.cpu().to_vector();
        for (size_t i = 0; i < N; ++i) {
            info[i] = cov[i];
            info[N + i] = 0.0f;
        }
        splats._densification_info.copy_from(Tensor::from_vector(info, {4, N}, Device::CUDA));
        mrnf._step_blend_peak.copy_from(Tensor::from_vector(peak, {N}, Device::CUDA));
        mrnf._has_step_vis_gids = false;
        mrnf.fold_step_error(iter);
    };

    // Window 1: Splat 2 (soon-to-be-occluded) seen once with solid peak 0.85.
    splats._densification_info.zero_();
    {
        std::vector<float> cov(N, 0.0f), pk(N, 0.0f);
        cov[2] = 2.0f;
        pk[2] = 0.85f;
        fold_step(cov, pk, 10);
    }
    mrnf.update_exchange_importance();

    // Window 2:
    //   0: active few-view solid back wall (2 views, w_peak=0.85, global bp decayed to 0.30 -> reach 1.0!)
    //   1: occluded floor blob (10 views, w_peak=0.35, bp=0.35 -> reach 0.412)
    //   2: low-v newly-occluded decaying splat (views=0.167, w_peak=0.85, bp=0.05 -> reach 0.168)
    //   3: dead splat (views=0, bp=0 -> key=-1.0)
    //   4..331: healthy solid scene (10 views, w_peak=0.85, bp=0.85)
    //   332: high-v0 dead splat (stale views=10, w_peak=0.85, bp=0.005 < dead_peak -> MUST stay DEAD!)
    //   333: high-v0 newly-occluded decaying splat (stale views=10, w_peak=0.85, bp=0.05 -> reach 0.168, NOT frozen!)
    // Placing 332/333 at the end ensures ascending index tie-breaking at key=1.0 can never mask a bug.
    splats._densification_info.zero_();
    for (int s = 0; s < 10; ++s) {
        std::vector<float> cov(N, 3.0f), pk(N, 0.85f);
        cov[0] = (s < 2) ? 2.0f : 0.0f;
        pk[0] = (s < 2) ? 0.85f : 0.0f;
        cov[1] = 3.0f;
        pk[1] = 0.35f;
        cov[2] = 0.0f;
        pk[2] = 0.0f;
        cov[3] = 0.0f;
        pk[3] = 0.0f;
        fold_step(cov, pk, 20 + s);
    }
    mrnf.update_exchange_importance();

    mrnf._exchange_windows = mrnf.exchange_warmup_windows() + 5;
    mrnf._renders = Tensor::full({N}, 100.0f, Device::CUDA, DataType::Float16);
    mrnf._blend_peak_scale = 1.0;

    std::vector<float> bp(N, 0.85f);
    bp[0] = 0.18f;    // 1-view ~1.7x cross-epoch shuffled gap -> lifted to 0.85 (reach 1.0) under floor=0.20
    bp[1] = 0.35f;    // occluded floor blob -> reach 0.35 / 0.85 = 0.412
    bp[2] = 0.05f;    // low-v newly occluded -> lifted to 0.05/0.20 = 0.250 -> reach 0.294 (< 0.412!)
    bp[3] = 0.00f;    // dead splat -> key = -1.0
    bp[332] = 0.005f; // high-v0 dead splat (< dead_peak 0.01) -> MUST remain dead (key = -0.995)!
    bp[333] = 0.05f;  // high-v0 newly occluded decaying splat -> lifted to 0.05/0.20 = 0.250 -> reach 0.294 (< 0.412!)
    mrnf._blend_peak.copy_from(Tensor::from_vector(bp, {N}, Device::CUDA));

    // Retire 5 splats: must take dead (3, 332), newly-occluded (2, 333), and occluded blob (1), SPARING 2-view wall (0)!
    Tensor prune5 = Tensor::zeros_bool({N}, Device::CUDA);
    const size_t marked5 = mrnf.mark_retirees(100, prune5);
    ASSERT_EQ(marked5, 5u);
    const auto p5 = prune5.cpu().to_vector_bool();
    EXPECT_TRUE(p5[3]) << "Dead splat 3 must retire";
    EXPECT_TRUE(p5[332]) << "High-v0 dead splat 332 must NOT be resurrected by stale exchange history";
    EXPECT_TRUE(p5[2]) << "Low-v newly-occluded splat 2 must retire promptly";
    EXPECT_TRUE(p5[333]) << "High-v0 newly-occluded splat 333 must retire promptly without multi-epoch freeze";
    EXPECT_TRUE(p5[1]) << "Occluded blob 1 must retire ahead of active 2-view solid wall 0";
    EXPECT_FALSE(p5[0]) << "Active 2-view solid back wall 0 must be spared by warm exchange peak";

    // Retire 4 splats (tapered iter): must take (3, 332, 2, 333), sparing occluded blob (1) and active wall (0).
    mrnf._retire_first_iter = 100;
    Tensor prune4 = Tensor::zeros_bool({N}, Device::CUDA);
    const size_t marked4 = mrnf.mark_retirees(230, prune4); // taper = (800-230)/700 = 0.814 -> floor(5.01*0.814) = 4
    ASSERT_EQ(marked4, 4u);
    const auto p4 = prune4.cpu().to_vector_bool();
    EXPECT_TRUE(p4[3]);
    EXPECT_TRUE(p4[332]);
    EXPECT_TRUE(p4[2]);
    EXPECT_TRUE(p4[333]) << "High-v0 newly-occluded splat 333 must retire before occluded blob 1";
    EXPECT_FALSE(p4[1]);
    EXPECT_FALSE(p4[0]);
}

TEST(MRNFStrategyTest, DeadSplatsRetireBelowCapAndAtStopRefineWithFreshExchangeWindow) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    // 1) Below-cap dead-splat sweep: live-reach quota is 0, yet strictly dead mature splats
    //    (renders >= 30, peak < 0.01 or NaN) must still be retired while sparing newborns and live rows.
    {
        constexpr size_t N = 20;
        auto splats = make_test_splats(N);
        splats.opacity_raw().copy_from(Tensor::full({N, 1}, logit_f(0.85f), Device::CUDA));
        MRNF mrnf(splats);
        auto opt = param::OptimizationParameters::mrnf_defaults();
        opt.max_cap = 1000; // far above N=20 -> below cap!
        opt.refine_every = 10;
        opt.start_refine = 0;
        opt.stop_refine = 1000;
        opt.grow_until_iter = 800;
        mrnf.initialize(opt);
        mrnf.ensure_peak_rows();

        std::vector<float> bp(N, 0.85f);
        std::vector<float> rnd(N, 40.0f);
        bp[0] = 0.005f;                                  // mature dead occluded -> RETIRE
        bp[1] = std::numeric_limits<float>::quiet_NaN(); // mature NaN peak -> RETIRE
        bp[2] = 0.002f;                                  // newborn dead peak (renders < 30) -> SPARE
        rnd[2] = 10.0f;
        bp[3] = 0.15f;                                   // live low-reach (>= 0.01) -> SPARE below cap
        mrnf._blend_peak.copy_from(Tensor::from_vector(bp, {N}, Device::CUDA));
        mrnf._renders.copy_from(Tensor::from_vector(rnd, {N}, Device::CUDA));
        mrnf._blend_peak_scale = 1.0;

        // Large-view warmup gate: iter < min_retire_iter() must not sweep dead splats yet.
        mrnf.set_training_dataset(make_dummy_mrnf_views(1200)); // min_retire_iter = min(600, 200) = 200
        Tensor early_mask = Tensor::zeros_bool({N}, Device::CUDA);
        EXPECT_EQ(mrnf.mark_retirees(100, early_mask), 0u);

        // Once iter >= min_retire_iter(), strictly dead rows (0, 1) retire even below cap.
        Tensor prune_mask = Tensor::zeros_bool({N}, Device::CUDA);
        const size_t marked = mrnf.mark_retirees(250, prune_mask);
        EXPECT_EQ(marked, 2u);
        const auto bits = prune_mask.cpu().to_vector_bool();
        EXPECT_TRUE(bits[0]);
        EXPECT_TRUE(bits[1]);
        EXPECT_FALSE(bits[2]) << "Newborn below grace must not retire";
        EXPECT_FALSE(bits[3]) << "Live low-reach row must not retire below cap";
        EXPECT_FALSE(bits[4]);
    }

    // 2) stop_refine prune_at_step(iter, retire_dead=true) sweeps dead splats only (never live quota),
    //    even if stop_refine < grow_until_iter and model is at cap.
    {
        constexpr size_t N = 100;
        auto splats = make_test_splats(N);
        splats.opacity_raw().copy_from(Tensor::full({N, 1}, logit_f(0.85f), Device::CUDA));
        MRNF mrnf(splats);
        auto opt = param::OptimizationParameters::mrnf_defaults();
        opt.max_cap = static_cast<int>(N);
        opt.refine_every = 10;
        opt.start_refine = 0;
        opt.stop_refine = 500;
        opt.grow_until_iter = 800; // intentionally > stop_refine to test dead_only guard
        opt.iterations = 1000;
        mrnf.initialize(opt);
        mrnf.ensure_peak_rows();

        std::vector<float> bp(N, 0.85f);
        bp[0] = 0.004f; // dead -> must be soft-deleted at stop_refine
        bp[1] = 0.15f;  // lowest live reach -> must NOT be deleted by stop_refine dead_only sweep
        mrnf._blend_peak.copy_from(Tensor::from_vector(bp, {N}, Device::CUDA));
        mrnf._renders = Tensor::full({N}, 50.0f, Device::CUDA, DataType::Float16);
        mrnf._blend_peak_scale = 1.0;

        mrnf.prune_at_step(500, /*retire_dead=*/true);
        ASSERT_TRUE(mrnf._free_mask.is_valid());
        const auto freed = mrnf._free_mask.slice(0, 0, N).cpu().to_vector_bool();
        EXPECT_TRUE(freed[0]) << "Dead splat must be swept at stop_refine";
        EXPECT_FALSE(freed[1]) << "Live low-reach splat must NOT be swept by dead_only stop_refine";
    }

    // 3) MRNF::refine() must fold current window's exchange stats BEFORE retire_lowest_reach:
    //    with views == refine_every (keep = 0), Window 2 completely replaces Window 1.
    //    Window 1 had row 0 solid (w_peak=0.85) and row 1 unseen (w_peak=0).
    //    Window 2 (current window) has row 0 newly dim/occluded (w_peak=0.25) and row 1 solid (w_peak=0.85).
    //    With global bp[0]=0.25, bp[1]=0.18, retire must see fresh Window 2 and retire row 0 (not row 1!).
    {
        constexpr size_t N = 100; // at cap -> 1 retiree (floor(0.015 * 100) = 1)
        auto splats = make_test_splats(N);
        // Place splats well outside the dummy cameras at origin so camera free-space capsules do not prune them.
        std::vector<float> far_pos(N * 3, 0.0f);
        for (size_t i = 0; i < N; ++i) {
            far_pos[i * 3 + 0] = static_cast<float>(i);
            far_pos[i * 3 + 2] = 20.0f;
        }
        splats.means().copy_from(Tensor::from_vector(far_pos, {N, 3}, Device::CUDA));
        splats.opacity_raw().copy_from(Tensor::full({N, 1}, logit_f(0.85f), Device::CUDA));
        MRNF mrnf(splats);
        auto opt = param::OptimizationParameters::mrnf_defaults();
        opt.max_cap = static_cast<int>(N);
        opt.refine_every = 10;
        opt.start_refine = 0;
        opt.stop_refine = 1000;
        opt.grow_until_iter = 800;
        opt.growth_exchange = true;
        opt.use_edge_map = false;
        mrnf.initialize(opt);
        mrnf.ensure_densification_info_shape();
        mrnf.ensure_peak_rows();
        mrnf.set_training_dataset(make_dummy_mrnf_views(10)); // keep = 1 - 10/10 = 0.0f
        mrnf._camera_free_space_capsules = {};

        auto fold_step = [&](const std::vector<float>& cov, const std::vector<float>& peak, const int iter) {
            auto info = splats._densification_info.cpu().to_vector();
            for (size_t i = 0; i < N; ++i) {
                info[i] = cov[i];
                info[N + i] = 0.0f;
            }
            splats._densification_info.copy_from(Tensor::from_vector(info, {4, N}, Device::CUDA));
            mrnf._step_blend_peak.copy_from(Tensor::from_vector(peak, {N}, Device::CUDA));
            mrnf._has_step_vis_gids = false;
            mrnf.fold_step_error(iter);
        };

        // Window 1 (stale): row 0 solid, row 1 unseen, rows 2..99 solid.
        splats._densification_info.zero_();
        {
            std::vector<float> cov(N, 3.0f), pk(N, 0.85f);
            cov[1] = 0.0f;
            pk[1] = 0.0f;
            fold_step(cov, pk, 10);
        }
        mrnf.update_exchange_importance();
        mrnf._exchange_windows = mrnf.exchange_warmup_windows() + 5;

        // Window 2 (current, NOT yet folded into _exchange_* before refine()):
        // row 0 became occluded (w_peak=0.25), row 1 is now solid (w_peak=0.85).
        splats._densification_info.zero_();
        {
            std::vector<float> cov(N, 3.0f), pk(N, 0.85f);
            pk[0] = 0.25f;
            fold_step(cov, pk, 20);
        }

        // Global blend_peak: row 0 = 0.25, row 1 = 0.18 (needs fresh Window 2 w_peak=0.85 to lift to 0.85!).
        std::vector<float> bp(N, 0.85f);
        bp[0] = 0.25f;
        bp[1] = 0.18f;
        mrnf._blend_peak.copy_from(Tensor::from_vector(bp, {N}, Device::CUDA));
        mrnf._renders = Tensor::full({N}, 50.0f, Device::CUDA, DataType::Float16);
        mrnf._blend_peak_scale = 1.0;
        mrnf._refine_weight_max = Tensor::zeros({N}, Device::CUDA);

        mrnf.refine(100);
        EXPECT_EQ(mrnf._last_retired, 1u);
        // soft_delete_rows resets peak/renders to 0 on the retired slot (even after grow_and_split refills it).
        const auto renders_after = mrnf._renders.cpu().to_vector();
        const auto bp_after = mrnf._blend_peak.cpu().to_vector();
        EXPECT_FLOAT_EQ(renders_after[0], 0.0f)
            << "refine() must retire row 0 using fresh current-window w_peak=0.25";
        EXPECT_FLOAT_EQ(bp_after[0], 0.0f);
        EXPECT_FLOAT_EQ(renders_after[1], 50.0f)
            << "refine() must spare row 1 using fresh current-window w_peak=0.85";
        EXPECT_NEAR(bp_after[1], 0.18f, 1e-3f);
    }
}

TEST(MRNFStrategyTest, CoverageWeightedRefineErrorResistsFarViewDilutionAndFloorInflation) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr size_t N = 6;
    // Across a 41-view window (1 close view + 40 far views):
    //   0: multi-scale close-up plaque (1 close view cov=100, err=6.4 -> eps=0.064; 40 far views cov=1.0, err=0.002)
    //   1: converged terrazzo floor    (41 views cov=8.0, err=0.0128 -> eps=0.0016)
    //   2: 1-view alcove detail        (1 close view cov=4.0, err=0.256 -> eps=0.064, small 4px text stroke)
    //   3: 41-view identical detail    (41 views cov=4.0, err=0.256 -> must equal row 2: view-frequency invariant!)
    //   4: sub-pixel ghost             (1 view cov=0.01, err=0.00064 -> eps=0.064, damped by min coverage floor)
    //   5: giant near-rim outlier      (1 view cov=500.0, err=32.0 -> eps=0.064, must equal row 2: no area inflation!)
    enum class FoldPath { UnfusedDense, FusedSparse, FusedAoSScatter };

    auto run_path = [&](const FoldPath path) {
        auto splats = make_test_splats(N);
        splats.opacity_raw().copy_from(Tensor::full({N, 1}, logit_f(0.85f), Device::CUDA));
        MRNF mrnf(splats);
        auto opt = param::OptimizationParameters::mrnf_defaults();
        opt.max_cap = 100;
        opt.refine_every = 50;
        opt.start_refine = 0;
        opt.stop_refine = 1000;
        opt.grow_until_iter = 800;
        opt.growth_exchange = true;
        opt.means_noise_weight = 0.0f;
        opt.use_edge_map = false;
        mrnf.initialize(opt);
        mrnf.ensure_densification_info_shape();
        mrnf.ensure_peak_rows();
        mrnf.set_training_dataset(make_dummy_mrnf_views(100));

        const std::vector<int32_t> all_gids = {0, 1, 2, 3, 4, 5};
        const Tensor vis_gids_t = Tensor::from_vector(all_gids, {N}, Device::CUDA);

        Tensor vm = Tensor::zeros({N, 3}, Device::CUDA);
        Tensor vq = Tensor::zeros({N, 4}, Device::CUDA);
        Tensor vs = Tensor::zeros({N, 3}, Device::CUDA);
        Tensor vc = Tensor::zeros({N, 3}, Device::CUDA);
        Tensor vo = Tensor::zeros({N}, Device::CUDA);
        Tensor viewmat = Tensor::eye(4, Device::CUDA);
        std::vector<gsplat_lfs::VisibleSplat> vs_host(N);
        std::memset(vs_host.data(), 0, sizeof(gsplat_lfs::VisibleSplat) * N);
        Tensor vs_dev = Tensor::empty({N * sizeof(gsplat_lfs::VisibleSplat)}, Device::CUDA, DataType::UInt8);
        EXPECT_EQ(cudaMemcpy(vs_dev.data_ptr(), vs_host.data(),
                             N * sizeof(gsplat_lfs::VisibleSplat), cudaMemcpyHostToDevice),
                  cudaSuccess);
        Tensor aos_dev = Tensor::empty({N * sizeof(gsplat_lfs::CompactVjpLine)}, Device::CUDA, DataType::UInt8);

        for (int step = 0; step < 41; ++step) {
            const bool close = (step == 0);
            const std::vector<float> cov = {
                close ? 100.0f : 1.0f,
                8.0f,
                close ? 4.0f : 0.0f,
                4.0f,
                close ? 0.01f : 0.0f,
                close ? 500.0f : 0.0f,
            };
            const std::vector<float> err = {
                close ? 6.4f : 0.002f,
                0.0128f,
                close ? 0.256f : 0.0f,
                0.256f,
                close ? 0.00064f : 0.0f,
                close ? 32.0f : 0.0f,
            };
            const std::vector<float> pk = {
                0.85f, 0.70f, close ? 0.85f : 0.0f, 0.85f, close ? 0.50f : 0.0f, close ? 0.85f : 0.0f,
            };
            const int iter = step + 1;

            if (path == FoldPath::UnfusedDense) {
                auto info = splats._densification_info.cpu().to_vector();
                for (size_t i = 0; i < N; ++i) {
                    info[i] = cov[i];
                    info[N + i] = err[i];
                }
                splats._densification_info.copy_from(Tensor::from_vector(info, {4, N}, Device::CUDA));
                mrnf._step_blend_peak.copy_from(Tensor::from_vector(pk, {N}, Device::CUDA));
                mrnf._has_step_vis_gids = false;
                mrnf.fold_step_error(iter);
            } else if (path == FoldPath::FusedSparse) {
                auto info = splats._densification_info.cpu().to_vector();
                for (size_t i = 0; i < N; ++i) {
                    info[i] = cov[i];
                    info[N + i] = err[i];
                }
                splats._densification_info.copy_from(Tensor::from_vector(info, {4, N}, Device::CUDA));
                mrnf._step_blend_peak.copy_from(Tensor::from_vector(pk, {N}, Device::CUDA));
                mrnf._step_vis_gids = vis_gids_t.clone();
                mrnf._step_vis_gids_model_size = N;
                mrnf._has_step_vis_gids = true;
                RenderOutput dummy{};
                mrnf.post_backward(iter, dummy);
            } else {
                std::vector<gsplat_lfs::CompactVjpLine> lines(N);
                std::memset(lines.data(), 0, sizeof(gsplat_lfs::CompactVjpLine) * N);
                for (size_t i = 0; i < N; ++i) {
                    lines[i].f[19] = pk[i];
                    lines[i].f[20] = cov[i];
                    lines[i].f[21] = err[i];
                }
                EXPECT_EQ(cudaMemcpy(aos_dev.data_ptr(), lines.data(),
                                     N * sizeof(gsplat_lfs::CompactVjpLine), cudaMemcpyHostToDevice),
                          cudaSuccess);
                gsplat_lfs::CompactVjpGradBuf cvjp{};
                cvjp.nnz = static_cast<uint32_t>(N);
                cvjp.aos = reinterpret_cast<gsplat_lfs::CompactVjpLine*>(aos_dev.data_ptr());

                gsplat_lfs::FusedScatterPostBwd fused{};
                EXPECT_TRUE(mrnf.prepare_fused_post_backward(
                    iter, false, N, N, vis_gids_t.ptr<int32_t>(), nullptr, fused));
                gsplat_lfs::launch_visible_splat_aos_vjp_scatter_kernel(
                    reinterpret_cast<const gsplat_lfs::VisibleSplat*>(vs_dev.data_ptr()),
                    splats.means().ptr<float>(), splats.rotation_raw().ptr<float>(),
                    splats.scaling_raw().ptr<float>(), splats.opacity_raw().ptr<float>(),
                    nullptr, nullptr, vis_gids_t.ptr<int32_t>(),
                    viewmat.ptr<float>(), true, 3u, cvjp,
                    vm.ptr<float>(), vq.ptr<float>(), vs.ptr<float>(), vc.ptr<float>(), vo.ptr<float>(),
                    nullptr, nullptr, nullptr, mrnf._step_blend_peak.ptr<float>(),
                    true, nullptr, nullptr, false, true, fused);
                mrnf.mark_fused_post_backward_applied(iter, nullptr);
            }
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        }

        mrnf.average_refine_error_over_views();
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto scores = mrnf._refine_weight_max.cpu().to_vector();

        mrnf.fold_need_into_refine_weights();
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto needs = mrnf._refine_weight_max.cpu().to_vector();
        return std::pair{scores, needs};
    };

    const auto [s_dense, n_dense] = run_path(FoldPath::UnfusedDense);
    const auto [s_sparse, n_sparse] = run_path(FoldPath::FusedSparse);
    const auto [s_aos, n_aos] = run_path(FoldPath::FusedAoSScatter);

    for (size_t i = 0; i < N; ++i) {
        EXPECT_NEAR(s_sparse[i], s_dense[i], 1e-5f) << "sparse mismatch at " << i;
        EXPECT_NEAR(s_aos[i], s_dense[i], 1e-5f) << "aos mismatch at " << i;
        EXPECT_NEAR(n_sparse[i], n_dense[i], 1e-4f) << "sparse need mismatch at " << i;
        EXPECT_NEAR(n_aos[i], n_dense[i], 1e-4f) << "aos need mismatch at " << i;
    }

    // 1. Strict view-frequency invariance (41 identical views == 1 alcove view).
    EXPECT_NEAR(s_dense[3], s_dense[2], 1e-5f);
    // 2. Strict footprint-area invariance (500px near-rim outlier == 4px fine text stroke at equal per-pixel error).
    EXPECT_NEAR(s_dense[5], s_dense[2], 1e-5f);
    // 3. Far-view dilution resistance: 1 close view + 40 far views retains > 50% of pure close-view score.
    EXPECT_GT(s_dense[0], 0.50f * s_dense[2]);
    // 4. Converged floor rejection: blurry close-up plaque outscores converged floor by > 20x.
    EXPECT_GT(s_dense[0], 20.0f * s_dense[1]);
    // 5. Sub-pixel ghost damping.
    EXPECT_LT(s_dense[4], 0.05f * s_dense[0]);
    // 6. NEED protection: blurry close-up plaque stays above exchange NEED protect threshold (1.0),
    //    while converged floor drops well below 0.5 so it can donate slots.
    EXPECT_GT(n_dense[0], 1.0f);
    EXPECT_LT(n_dense[1], 0.5f);

    // 7. Non-finite and negative coverage inputs must not poison row-2 coverage sum or exchange accumulators.
    {
        auto splats = make_test_splats(3);
        MRNF mrnf(splats);
        auto opt = param::OptimizationParameters::mrnf_defaults();
        opt.max_cap = 100;
        opt.refine_every = 50;
        opt.start_refine = 0;
        opt.stop_refine = 1000;
        opt.grow_until_iter = 800;
        opt.growth_exchange = true;
        opt.use_edge_map = false;
        mrnf.initialize(opt);
        mrnf.ensure_densification_info_shape();
        mrnf.ensure_peak_rows();

        std::vector<float> info(4 * 3, 0.0f);
        info[0] = std::numeric_limits<float>::quiet_NaN();
        info[1] = std::numeric_limits<float>::infinity();
        info[2] = -2.5f;
        splats._densification_info.copy_from(Tensor::from_vector(info, {4, 3}, Device::CUDA));
        mrnf._step_blend_peak.copy_from(Tensor::from_vector({0.8f, 0.8f, 0.8f}, {3}, Device::CUDA));
        mrnf._has_step_vis_gids = false;
        mrnf.fold_step_error(1);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto after_info = splats._densification_info.cpu().to_vector();
        const auto after_views = mrnf._exchange_window_views.cpu().to_vector();
        const auto after_peak = mrnf._exchange_window_peak_sum.cpu().to_vector();
        const auto after_c2 = mrnf._exchange_window_cov_sq.cpu().to_vector();
        for (size_t i = 0; i < 3; ++i) {
            EXPECT_FLOAT_EQ(after_info[i], 0.0f);
            EXPECT_FLOAT_EQ(after_info[2 * 3 + i], 0.0f);
            EXPECT_FLOAT_EQ(after_views[i], 0.0f);
            EXPECT_FLOAT_EQ(after_peak[i], 0.0f);
            EXPECT_FLOAT_EQ(after_c2[i], 0.0f);
        }
    }
}

TEST(MRNFStrategyTest, GrowthExchangeContraharmonicAreaSparesMultiScaleCloseUpDetail) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr size_t N = 3;
    //   0: multi-scale close-up text splat (2 close views cov=8.0, peak=0.85 + 50 far views cov=0.05, peak=0.40)
    //      -> contraharmonic eff_area ~ 6.93 (capped at 2.0), w_peak ~ 0.79 -> high score (~1.31), MUST survive!
    //   1: redundant dimmer floor blob (52 views cov=1.2, peak=0.65)
    //      -> eff_area = 1.2, reach = 0.765 -> score ~ 0.838, MUST be evicted before close-up text!
    //   2: truly sub-pixel far noise (52 views cov=0.05, peak=0.85)
    //      -> eff_area = 0.05, reach = 1.0 -> score ~ 0.224, MUST be evicted first!
    enum class FoldPath { UnfusedDense, FusedSparse, FusedAoSScatter };

    auto run_path = [&](const FoldPath path) {
        auto splats = make_test_splats(N);
        splats.opacity_raw().copy_from(Tensor::full({N, 1}, logit_f(0.85f), Device::CUDA));
        MRNF mrnf(splats);
        auto opt = param::OptimizationParameters::mrnf_defaults();
        opt.max_cap = 100;
        opt.refine_every = 60;
        opt.start_refine = 0;
        opt.stop_refine = 1000;
        opt.grow_until_iter = 800;
        opt.growth_exchange = true;
        opt.means_noise_weight = 0.0f;
        opt.use_edge_map = false;
        mrnf.initialize(opt);
        mrnf.ensure_densification_info_shape();
        mrnf.ensure_peak_rows();
        mrnf.set_training_dataset(make_dummy_mrnf_views(120));

        const std::vector<int32_t> all_gids = {0, 1, 2};
        const Tensor vis_gids_t = Tensor::from_vector(all_gids, {N}, Device::CUDA);

        Tensor vm = Tensor::zeros({N, 3}, Device::CUDA);
        Tensor vq = Tensor::zeros({N, 4}, Device::CUDA);
        Tensor vs = Tensor::zeros({N, 3}, Device::CUDA);
        Tensor vc = Tensor::zeros({N, 3}, Device::CUDA);
        Tensor vo = Tensor::zeros({N}, Device::CUDA);
        Tensor viewmat = Tensor::eye(4, Device::CUDA);
        std::vector<gsplat_lfs::VisibleSplat> vs_host(N);
        std::memset(vs_host.data(), 0, sizeof(gsplat_lfs::VisibleSplat) * N);
        Tensor vs_dev = Tensor::empty({N * sizeof(gsplat_lfs::VisibleSplat)}, Device::CUDA, DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(vs_dev.data_ptr(), vs_host.data(),
                             N * sizeof(gsplat_lfs::VisibleSplat), cudaMemcpyHostToDevice),
                  cudaSuccess);
        Tensor aos_dev = Tensor::empty({N * sizeof(gsplat_lfs::CompactVjpLine)}, Device::CUDA, DataType::UInt8);

        for (int step = 0; step < 52; ++step) {
            const bool close = (step < 2);
            const std::vector<float> cov = {close ? 8.0f : 0.05f, 1.2f, 0.05f};
            const std::vector<float> pk = {close ? 0.85f : 0.40f, 0.65f, 0.85f};
            const int iter = step + 1;

            if (path == FoldPath::UnfusedDense) {
                auto info = splats._densification_info.cpu().to_vector();
                for (size_t i = 0; i < N; ++i) {
                    info[i] = cov[i];
                    info[N + i] = 0.0f;
                }
                splats._densification_info.copy_from(Tensor::from_vector(info, {4, N}, Device::CUDA));
                mrnf._step_blend_peak.copy_from(Tensor::from_vector(pk, {N}, Device::CUDA));
                mrnf._has_step_vis_gids = false;
                mrnf.fold_step_error(iter);
            } else if (path == FoldPath::FusedSparse) {
                auto info = splats._densification_info.cpu().to_vector();
                for (size_t i = 0; i < N; ++i) {
                    info[i] = cov[i];
                    info[N + i] = 0.0f;
                }
                splats._densification_info.copy_from(Tensor::from_vector(info, {4, N}, Device::CUDA));
                mrnf._step_blend_peak.copy_from(Tensor::from_vector(pk, {N}, Device::CUDA));
                mrnf._step_vis_gids = vis_gids_t.clone();
                mrnf._step_vis_gids_model_size = N;
                mrnf._has_step_vis_gids = true;
                RenderOutput dummy{};
                mrnf.post_backward(iter, dummy);
            } else {
                std::vector<gsplat_lfs::CompactVjpLine> lines(N);
                std::memset(lines.data(), 0, sizeof(gsplat_lfs::CompactVjpLine) * N);
                for (size_t i = 0; i < N; ++i) {
                    lines[i].f[19] = pk[i];
                    lines[i].f[20] = cov[i];
                }
                ASSERT_EQ(cudaMemcpy(aos_dev.data_ptr(), lines.data(),
                                     N * sizeof(gsplat_lfs::CompactVjpLine), cudaMemcpyHostToDevice),
                          cudaSuccess);
                gsplat_lfs::CompactVjpGradBuf cvjp{};
                cvjp.nnz = static_cast<uint32_t>(N);
                cvjp.aos = reinterpret_cast<gsplat_lfs::CompactVjpLine*>(aos_dev.data_ptr());

                gsplat_lfs::FusedScatterPostBwd fused{};
                ASSERT_TRUE(mrnf.prepare_fused_post_backward(
                    iter, false, N, N, vis_gids_t.ptr<int32_t>(), nullptr, fused));
                gsplat_lfs::launch_visible_splat_aos_vjp_scatter_kernel(
                    reinterpret_cast<const gsplat_lfs::VisibleSplat*>(vs_dev.data_ptr()),
                    splats.means().ptr<float>(), splats.rotation_raw().ptr<float>(),
                    splats.scaling_raw().ptr<float>(), splats.opacity_raw().ptr<float>(),
                    nullptr, nullptr, vis_gids_t.ptr<int32_t>(),
                    viewmat.ptr<float>(), true, 3u, cvjp,
                    vm.ptr<float>(), vq.ptr<float>(), vs.ptr<float>(), vc.ptr<float>(), vo.ptr<float>(),
                    nullptr, nullptr, nullptr, mrnf._step_blend_peak.ptr<float>(),
                    true, nullptr, nullptr, false, true, fused);
                mrnf.mark_fused_post_backward_applied(iter, nullptr);
            }
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        }

        mrnf.update_exchange_importance();
        ASSERT_TRUE(mrnf._exchange_cov_sq_sum.is_valid());
        const auto cov_sq_h = mrnf._exchange_cov_sq_sum.cpu().to_vector();
        ASSERT_EQ(cov_sq_h.size(), N);
        EXPECT_NEAR(cov_sq_h[0], 2.0f * 64.0f + 50.0f * 0.0025f, 1e-3f);
        EXPECT_NEAR(cov_sq_h[1], 52.0f * 1.44f, 1e-3f);
        EXPECT_NEAR(cov_sq_h[2], 52.0f * 0.0025f, 1e-4f);

        mrnf._exchange_windows = 100;
        mrnf._exchange_birth = Tensor::zeros({N}, Device::CUDA, DataType::Float16);
        mrnf._refine_weight_max = Tensor::full({N}, 0.2f, Device::CUDA);
        mrnf._blend_peak = Tensor::from_vector({0.85f, 0.65f, 0.85f}, {N}, Device::CUDA).to(DataType::Float16);
        mrnf._blend_peak_scale = 1.0;

        const auto victims = mrnf.select_exchange_victims(2).cpu().to_vector_int64();
        ASSERT_EQ(victims.size(), 2u);
        EXPECT_EQ(victims[0], 2) << "Sub-pixel noise row 2 must be evicted first on path " << static_cast<int>(path);
        EXPECT_EQ(victims[1], 1) << "Dimmer floor blob row 1 must be evicted before close-up text row 0 on path "
                                 << static_cast<int>(path);

        // Verify compact_splats and record_exchange_births maintain _exchange_cov_sq_sum alignment.
        mrnf.compact_splats(Tensor::from_vector({true, false, true}, {N}, Device::CUDA));
        ASSERT_EQ(mrnf._exchange_cov_sq_sum.numel(), 2u);
        const auto compacted_c2 = mrnf._exchange_cov_sq_sum.cpu().to_vector();
        EXPECT_NEAR(compacted_c2[0], 2.0f * 64.0f + 50.0f * 0.0025f, 1e-3f);
        EXPECT_NEAR(compacted_c2[1], 52.0f * 0.0025f, 1e-4f);

        mrnf._exchange_free_before_growth = Tensor::zeros_bool({2}, Device::CUDA);
        splats.means() = Tensor::cat({splats.means(), Tensor::zeros({1, 3}, Device::CUDA)}, 0);
        splats.sh0() = Tensor::cat({splats.sh0(), Tensor::zeros({1, 1, 3}, Device::CUDA)}, 0);
        splats.scaling_raw() = Tensor::cat({splats.scaling_raw(), Tensor::full({1, 3}, -3.0f, Device::CUDA)}, 0);
        splats.rotation_raw() = Tensor::cat({splats.rotation_raw(), Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA)}, 0);
        splats.opacity_raw() = Tensor::cat({splats.opacity_raw(), Tensor::full({1, 1}, logit_f(0.85f), Device::CUDA)}, 0);
        mrnf._free_mask = Tensor::zeros_bool({3}, Device::CUDA);
        mrnf.record_exchange_births(Tensor::zeros({1}, Device::CUDA, DataType::Int64));
        ASSERT_EQ(mrnf._exchange_cov_sq_sum.numel(), 3u);
        const auto birth_c2 = mrnf._exchange_cov_sq_sum.cpu().to_vector();
        EXPECT_FLOAT_EQ(birth_c2[0], 0.0f);
        EXPECT_NEAR(birth_c2[1], 52.0f * 0.0025f, 1e-4f);
        EXPECT_FLOAT_EQ(birth_c2[2], 0.0f);

        // Verify for_each_gaussian_row visits both cov_sq tensors (Morton reorder / OOM snapshot)
        // and reset_exchange_state clears both.
        bool saw_cov_sq_sum = false;
        bool saw_window_cov_sq = false;
        mrnf.for_each_gaussian_row([&](Tensor& t) {
            if (&t == &mrnf._exchange_cov_sq_sum) saw_cov_sq_sum = true;
            if (&t == &mrnf._exchange_window_cov_sq) saw_window_cov_sq = true;
        });
        EXPECT_TRUE(saw_cov_sq_sum);
        EXPECT_TRUE(saw_window_cov_sq);
        mrnf.reset_exchange_state();
        EXPECT_FALSE(mrnf._exchange_cov_sq_sum.is_valid());
        EXPECT_FALSE(mrnf._exchange_window_cov_sq.is_valid());
    };

    run_path(FoldPath::UnfusedDense);
    run_path(FoldPath::FusedSparse);
    run_path(FoldPath::FusedAoSScatter);

    // Contraharmonic effective area must honor non-unit view_floor consistently with the fallback branch.
    {
        const Tensor imp = Tensor::from_vector({2.0f}, {1}, Device::CUDA).to(DataType::Float16);
        const Tensor c2 = Tensor::from_vector({16.0f}, {1}, Device::CUDA);
        Tensor scores = Tensor::zeros({1}, Device::CUDA);
        Tensor eligible = Tensor::ones_bool({1}, Device::CUDA);
        mrnf_strategy::launch_exchange_victim_scores(
            imp.ptr<__half>(), nullptr, nullptr, nullptr,
            /*view_floor=*/2.0f, /*area_cap=*/10.0f, /*need_protect_threshold=*/1.0f,
            1, scores.ptr<float>(), eligible.ptr<bool>(), nullptr,
            nullptr, nullptr, c2.ptr<float>());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        // min(c2 / imp = 8.0, imp / view_floor = 1.0) = 1.0.
        EXPECT_NEAR(scores.cpu().to_vector()[0], 1.0f, 1e-5f);
    }

    // When use_error_map is disabled, row 0 holds 3D mean gradient norms rather than pixel coverage;
    // _exchange_window_cov_sq must stay unallocated rather than squaring gradient norms.
    {
        auto splats = make_test_splats(N);
        MRNF mrnf(splats);
        auto opt = param::OptimizationParameters::mrnf_defaults();
        opt.max_cap = 100;
        opt.refine_every = 50;
        opt.start_refine = 0;
        opt.stop_refine = 1000;
        opt.grow_until_iter = 800;
        opt.growth_exchange = true;
        opt.use_error_map = false;
        opt.use_edge_map = false;
        mrnf.initialize(opt);
        mrnf.ensure_densification_info_shape();
        mrnf._has_step_vis_gids = false;
        mrnf.fold_step_error(1);
        EXPECT_FALSE(mrnf._exchange_window_cov_sq.is_valid());
        mrnf.update_exchange_importance();
        EXPECT_FALSE(mrnf._exchange_cov_sq_sum.is_valid());
    }
}

TEST(MRNFStrategyTest, CoverageWeightedEdgeScoresResistFarViewDilutionAcrossDenseAndFusedPaths) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr size_t N = 3;
    // Across 21 views (1 close view + 20 far views):
    //   0: multi-scale close-up text stroke (1 close view cov=8.0, raw_edge=8.0; 20 far views cov=0.05, raw_edge=0.0)
    //      -> coverage-weighted edge density ~ 8/(8 + 1) = 0.89
    //   1: medium distant edge (21 views cov=4.0, raw_edge=2.0 -> density 0.50)
    //   2: large floor blob clipping an edge (21 views cov=100.0, raw_edge=10.0 -> density 0.10)
    auto run_edge_window = [&](const bool fused_scatter) {
        auto splats = make_test_splats(N);
        MRNF mrnf(splats);
        auto opt = param::OptimizationParameters::mrnf_defaults();
        opt.max_cap = 100;
        opt.refine_every = 21;
        opt.start_refine = 0;
        opt.stop_refine = 100;
        opt.grow_until_iter = 80;
        opt.use_edge_map = true;
        opt.use_error_map = true;
        mrnf.initialize(opt);
        mrnf.ensure_densification_info_shape();
        mrnf.ensure_peak_rows();

        const std::vector<int32_t> all_gids = {0, 1, 2};
        const Tensor vis_gids_t = Tensor::from_vector(all_gids, {N}, Device::CUDA);
        Tensor vm = Tensor::zeros({N, 3}, Device::CUDA);
        Tensor vq = Tensor::zeros({N, 4}, Device::CUDA);
        Tensor vs = Tensor::zeros({N, 3}, Device::CUDA);
        Tensor vc = Tensor::zeros({N, 3}, Device::CUDA);
        Tensor vo = Tensor::zeros({N}, Device::CUDA);
        Tensor viewmat = Tensor::eye(4, Device::CUDA);
        std::vector<gsplat_lfs::VisibleSplat> vs_host(N);
        std::memset(vs_host.data(), 0, sizeof(gsplat_lfs::VisibleSplat) * N);
        Tensor vs_dev = Tensor::empty({N * sizeof(gsplat_lfs::VisibleSplat)}, Device::CUDA, DataType::UInt8);
        EXPECT_EQ(cudaMemcpy(vs_dev.data_ptr(), vs_host.data(),
                             N * sizeof(gsplat_lfs::VisibleSplat), cudaMemcpyHostToDevice),
                  cudaSuccess);
        Tensor aos_dev = Tensor::empty({N * sizeof(gsplat_lfs::CompactVjpLine)}, Device::CUDA, DataType::UInt8);

        for (int step = 0; step < 21; ++step) {
            const int iter = step + 1;
            const bool close = (step == 0);
            const std::vector<float> cov = {close ? 8.0f : 0.05f, 4.0f, 100.0f};
            const std::vector<float> edge = {close ? 8.0f : 0.0f, 2.0f, 10.0f};
            auto scratch = mrnf.edge_score_scratch(iter);
            EXPECT_TRUE(scratch.is_valid());

            if (!fused_scatter) {
                scratch.copy_from(Tensor::from_vector(edge, {N}, Device::CUDA));
                EXPECT_EQ(cudaMemcpy(splats._densification_info.ptr<float>(),
                                     Tensor::from_vector(cov, {N}, Device::CUDA).ptr<float>(),
                                     N * sizeof(float), cudaMemcpyDeviceToDevice),
                          cudaSuccess);
                mrnf.on_edge_score_accumulated(iter);
            } else {
                std::vector<gsplat_lfs::CompactVjpLine> lines(N);
                std::memset(lines.data(), 0, sizeof(gsplat_lfs::CompactVjpLine) * N);
                for (size_t i = 0; i < N; ++i) {
                    lines[i].f[19] = 0.85f;
                    lines[i].f[20] = cov[i];
                    lines[i].f[22] = edge[i]; // edge_score (v5.z)
                }
                EXPECT_EQ(cudaMemcpy(aos_dev.data_ptr(), lines.data(),
                                     N * sizeof(gsplat_lfs::CompactVjpLine), cudaMemcpyHostToDevice),
                          cudaSuccess);
                gsplat_lfs::CompactVjpGradBuf cvjp{};
                cvjp.nnz = static_cast<uint32_t>(N);
                cvjp.aos = reinterpret_cast<gsplat_lfs::CompactVjpLine*>(aos_dev.data_ptr());
                gsplat_lfs::FusedScatterPostBwd fused{};
                EXPECT_TRUE(mrnf.prepare_fused_post_backward(
                    iter, false, N, N, vis_gids_t.ptr<int32_t>(), nullptr, fused));
                gsplat_lfs::launch_visible_splat_aos_vjp_scatter_kernel(
                    reinterpret_cast<const gsplat_lfs::VisibleSplat*>(vs_dev.data_ptr()),
                    splats.means().ptr<float>(), splats.rotation_raw().ptr<float>(),
                    splats.scaling_raw().ptr<float>(), splats.opacity_raw().ptr<float>(),
                    nullptr, nullptr, vis_gids_t.ptr<int32_t>(),
                    viewmat.ptr<float>(), true, 3u, cvjp,
                    vm.ptr<float>(), vq.ptr<float>(), vs.ptr<float>(), vc.ptr<float>(), vo.ptr<float>(),
                    nullptr, nullptr, nullptr, mrnf._step_blend_peak.ptr<float>(),
                    true, nullptr, nullptr, false, true, fused);
                mrnf.mark_fused_post_backward_applied(iter, nullptr);
                mrnf.on_edge_score_accumulated(iter);
            }
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        }

        RenderOutput dummy_output{};
        mrnf.pre_step(21, dummy_output);
        EXPECT_TRUE(mrnf._edge_precompute_valid);
        return mrnf._precomputed_edge_scores.cpu().to_vector();
    };

    const auto dense_scores = run_edge_window(false);
    const auto fused_scores = run_edge_window(true);
    ASSERT_EQ(dense_scores.size(), N);
    ASSERT_EQ(fused_scores.size(), N);
    for (size_t i = 0; i < N; ++i) {
        EXPECT_NEAR(fused_scores[i], dense_scores[i], 1e-4f) << "fused/dense edge mismatch at " << i;
    }
    EXPECT_GT(dense_scores[0], dense_scores[1]) << "Close-up text edge must not be diluted below medium distant edge";
    EXPECT_GT(dense_scores[1], dense_scores[2]);
    EXPECT_GT(dense_scores[0], 5.0f * dense_scores[2]);
}

TEST(MRNFStrategyTest, FusedEdgeTrackingSkipsDenseScratchAndReportsAuxBytes) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr size_t N = 64;
    auto splats = make_test_splats(N);
    MRNF mrnf(splats);
    auto opt = param::OptimizationParameters::mrnf_defaults();
    opt.max_cap = 256;
    opt.refine_every = 20;
    opt.start_refine = 0;
    opt.stop_refine = 100;
    opt.grow_until_iter = 80;
    opt.growth_exchange = true;
    opt.use_edge_map = true;
    opt.means_noise_weight = 0.0f;
    mrnf.initialize(opt);

    const size_t bytes_before = mrnf.strategy_aux_gpu_bytes();
    // Fused compact AoS path prepares edge accumulators without allocating dense _edge_view_scores.
    ASSERT_TRUE(mrnf.prepare_edge_score_tracking(1));
    const size_t bytes_after_prepare = mrnf.strategy_aux_gpu_bytes();
    EXPECT_EQ(bytes_after_prepare - bytes_before, N * (2u * sizeof(float)));

    // Fused scatter populates _edge_score_sum and _edge_view_counts while keeping _edge_view_scores unallocated.
    std::vector<int32_t> gids(N);
    for (size_t i = 0; i < N; ++i)
        gids[i] = static_cast<int32_t>(i);
    const Tensor vis_gids_t = Tensor::from_vector(gids, {N}, Device::CUDA);
    Tensor vm = Tensor::zeros({N, 3}, Device::CUDA);
    Tensor vq = Tensor::zeros({N, 4}, Device::CUDA);
    Tensor vs = Tensor::zeros({N, 3}, Device::CUDA);
    Tensor vc = Tensor::zeros({N, 3}, Device::CUDA);
    Tensor vo = Tensor::zeros({N}, Device::CUDA);
    Tensor viewmat = Tensor::eye(4, Device::CUDA);
    std::vector<gsplat_lfs::VisibleSplat> vs_host(N);
    std::memset(vs_host.data(), 0, sizeof(gsplat_lfs::VisibleSplat) * N);
    Tensor vs_dev = Tensor::empty({N * sizeof(gsplat_lfs::VisibleSplat)}, Device::CUDA, DataType::UInt8);
    ASSERT_EQ(cudaMemcpy(vs_dev.data_ptr(), vs_host.data(),
                         N * sizeof(gsplat_lfs::VisibleSplat), cudaMemcpyHostToDevice),
              cudaSuccess);
    std::vector<gsplat_lfs::CompactVjpLine> lines(N);
    std::memset(lines.data(), 0, sizeof(gsplat_lfs::CompactVjpLine) * N);
    for (size_t i = 0; i < N; ++i) {
        lines[i].f[19] = 0.8f;
        lines[i].f[20] = 4.0f;
        lines[i].f[22] = 2.0f;
    }
    Tensor aos_dev = Tensor::empty({N * sizeof(gsplat_lfs::CompactVjpLine)}, Device::CUDA, DataType::UInt8);
    ASSERT_EQ(cudaMemcpy(aos_dev.data_ptr(), lines.data(),
                         N * sizeof(gsplat_lfs::CompactVjpLine), cudaMemcpyHostToDevice),
              cudaSuccess);
    gsplat_lfs::CompactVjpGradBuf cvjp{};
    cvjp.nnz = static_cast<uint32_t>(N);
    cvjp.aos = reinterpret_cast<gsplat_lfs::CompactVjpLine*>(aos_dev.data_ptr());

    gsplat_lfs::FusedScatterPostBwd fused{};
    ASSERT_TRUE(mrnf.prepare_fused_post_backward(
        1, false, N, N, vis_gids_t.ptr<int32_t>(), nullptr, fused));
    EXPECT_NE(fused.edge_score_compact, nullptr);
    EXPECT_NE(fused.edge_view_counts, nullptr);
    gsplat_lfs::launch_visible_splat_aos_vjp_scatter_kernel(
        reinterpret_cast<const gsplat_lfs::VisibleSplat*>(vs_dev.data_ptr()),
        splats.means().ptr<float>(), splats.rotation_raw().ptr<float>(),
        splats.scaling_raw().ptr<float>(), splats.opacity_raw().ptr<float>(),
        nullptr, nullptr, vis_gids_t.ptr<int32_t>(),
        viewmat.ptr<float>(), true, 3u, cvjp,
        vm.ptr<float>(), vq.ptr<float>(), vs.ptr<float>(), vc.ptr<float>(), vo.ptr<float>(),
        nullptr, nullptr, nullptr, nullptr,
        true, nullptr, nullptr, false, true, fused);
    mrnf.mark_fused_post_backward_applied(1, nullptr);
    mrnf.on_edge_score_accumulated(1);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> cnt_h(N, 0.0f);
    ASSERT_EQ(cudaMemcpy(cnt_h.data(), fused.edge_view_counts, N * sizeof(float), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_GT(cnt_h[0], 0.0f);

    // _edge_view_scores must remain unallocated until the dense fallback edge_score_scratch() is requested.
    const size_t bytes_after_fused = mrnf.strategy_aux_gpu_bytes();
    Tensor scratch = mrnf.edge_score_scratch(1);
    EXPECT_TRUE(scratch.is_valid());
    EXPECT_EQ(mrnf.strategy_aux_gpu_bytes(), bytes_after_fused + N * sizeof(float));

    // Dirty the dense fallback scratch (as a refining/non-AoS step would), then verify that
    // the next fused step releases it instead of retaining 91.6 MiB or marking stale data clean.
    scratch.fill_(7.5f);
    scratch = Tensor();
    ASSERT_TRUE(mrnf.prepare_fused_post_backward(
        2, false, N, N, vis_gids_t.ptr<int32_t>(), nullptr, fused));
    mrnf.mark_fused_post_backward_applied(2, nullptr);
    EXPECT_EQ(mrnf.strategy_aux_gpu_bytes(), bytes_after_fused);

    // Subsequent fallback request must return freshly zeroed storage (never stale 7.5f).
    const Tensor scratch2 = mrnf.edge_score_scratch(3);
    ASSERT_TRUE(scratch2.is_valid());
    const auto h_scratch2 = scratch2.cpu().to_vector();
    for (float v : h_scratch2) {
        EXPECT_FLOAT_EQ(v, 0.0f);
    }
}

TEST(MRNFStrategyTest, Fp16ResidentStatsCompactionSaturationOverflowGuardAndLegacyCheckpointCompat) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr size_t N = 7; // Non-multiple-of-4 exercises both half4 body and scalar tail
    auto splats = make_test_splats(N);
    MRNF mrnf(splats);
    auto opt = param::OptimizationParameters::mrnf_defaults();
    opt.max_cap = 16;
    opt.refine_every = 10;
    opt.start_refine = 0;
    opt.stop_refine = 1000;
    opt.grow_until_iter = 800;
    opt.growth_exchange = true;
    opt.opacity_decay_rendered_only = true;
    opt.use_edge_map = false;
    mrnf.initialize(opt);
    mrnf.ensure_densification_info_shape();
    mrnf.ensure_peak_rows();
    mrnf.set_training_dataset(make_dummy_mrnf_views(100));

    // 1) All 9 safe MRNF resident buffers must be Float16 while high-dynamic-range buffers stay Float32.
    EXPECT_EQ(mrnf._rendered_count.dtype(), DataType::Float16);
    EXPECT_EQ(mrnf._blend_peak.dtype(), DataType::Float16);
    EXPECT_EQ(mrnf._renders.dtype(), DataType::Float16);
    EXPECT_EQ(mrnf._step_blend_peak.dtype(), DataType::Float32);
    EXPECT_EQ(mrnf._refine_weight_max.dtype(), DataType::Float32);

    // 2) Counter saturation at 2048 (exact integer in FP16, no drift or overflow to Inf),
    //    exercising both vectorized half4 lanes [0..3] and scalar tail lanes [4..6].
    mrnf._renders.copy_from(Tensor::from_vector({2047.0f, 2048.0f, 0.0f, 29.0f, 2047.0f, 10.0f, 0.0f}, {N}, Device::CUDA));
    mrnf._rendered_count.copy_from(Tensor::from_vector({2047.0f, 2048.0f, 0.0f, 5.0f, 2048.0f, 12.0f, 0.0f}, {N}, Device::CUDA));
    mrnf._step_blend_peak.copy_from(Tensor::from_vector({0.5f, 0.5f, 0.0f, 0.5f, 0.75f, 0.25f, 0.0f}, {N}, Device::CUDA));
    mrnf._has_step_vis_gids = false;
    mrnf.fold_blend_peak(/*clear_step_peak=*/false);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto rnd_sat = mrnf._renders.cpu().to_vector();
    const auto rc_sat = mrnf._rendered_count.cpu().to_vector();
    const auto bp_sat = mrnf._blend_peak.cpu().to_vector();
    EXPECT_FLOAT_EQ(rnd_sat[0], 2048.0f);
    EXPECT_FLOAT_EQ(rnd_sat[1], 2048.0f);
    EXPECT_FLOAT_EQ(rnd_sat[2], 0.0f);
    EXPECT_FLOAT_EQ(rnd_sat[3], 30.0f);
    EXPECT_FLOAT_EQ(rnd_sat[4], 2048.0f);
    EXPECT_FLOAT_EQ(rnd_sat[5], 11.0f);
    EXPECT_FLOAT_EQ(rnd_sat[6], 0.0f);
    EXPECT_FLOAT_EQ(rc_sat[0], 2048.0f);
    EXPECT_FLOAT_EQ(rc_sat[1], 2048.0f);
    EXPECT_FLOAT_EQ(rc_sat[2], 0.0f);
    EXPECT_FLOAT_EQ(rc_sat[3], 6.0f);
    EXPECT_FLOAT_EQ(rc_sat[4], 2048.0f);
    EXPECT_FLOAT_EQ(rc_sat[5], 13.0f);
    EXPECT_FLOAT_EQ(rc_sat[6], 0.0f);
    EXPECT_NEAR(bp_sat[4], 0.75f, 1e-3f);
    EXPECT_NEAR(bp_sat[5], 0.25f, 1e-3f);

    // 3) Scale-invariant overflow guard in update_exchange_importance() AND single-window
    //    window_peak_sum saturation at 65504:
    //    - Row 0: imp = 100000 (> FP16 max 65504), w_peak = 0.25 (peak_sum = 25000) -> rescale to imp=65504, ps/imp=0.25.
    //    - Row 2: single-window peak_sum = 80000 * 1.0 (> 65504) -> preserved exactly in FP32
    //      _exchange_window_peak_sum and safely rescaled when archived into FP16 _exchange_peak_sum.
    std::vector<float> info(4 * N, 0.0f);
    info[0] = 50000.0f; // view 1 coverage
    info[1] = 10.0f;
    info[2] = 80000.0f; // single-window peak_sum = 80000 > 65504
    splats._densification_info.copy_from(Tensor::from_vector(info, {4, N}, Device::CUDA));
    mrnf._step_blend_peak.copy_from(Tensor::from_vector({0.25f, 0.80f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f}, {N}, Device::CUDA));
    mrnf.fold_step_error(1);
    EXPECT_EQ(mrnf._exchange_window_views.dtype(), DataType::Float16);
    EXPECT_EQ(mrnf._exchange_window_peak_sum.dtype(), DataType::Float32);
    const auto wps_h = mrnf._exchange_window_peak_sum.cpu().to_vector();
    EXPECT_TRUE(std::isfinite(wps_h[2]));
    EXPECT_FLOAT_EQ(wps_h[2], 80000.0f);
    // Add a second view with another 50000 coverage and peak 0.25 -> total window coverage = 100000, peak_sum = 25000.
    auto info2 = splats._densification_info.cpu().to_vector();
    info2[0] = 50000.0f;
    info2[2] = 0.0f;
    splats._densification_info.copy_from(Tensor::from_vector(info2, {4, N}, Device::CUDA));
    mrnf.fold_step_error(2);
    mrnf.update_exchange_importance();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(mrnf._exchange_importance_sum.dtype(), DataType::Float16);
    EXPECT_EQ(mrnf._exchange_view_count.dtype(), DataType::Float16);
    EXPECT_EQ(mrnf._exchange_peak_sum.dtype(), DataType::Float16);
    EXPECT_EQ(mrnf._exchange_birth.dtype(), DataType::Float16);
    EXPECT_EQ(mrnf._exchange_cov_sq_sum.dtype(), DataType::Float32);

    const auto imp_h = mrnf._exchange_importance_sum.cpu().to_vector();
    const auto ps_h = mrnf._exchange_peak_sum.cpu().to_vector();
    EXPECT_TRUE(std::isfinite(imp_h[0]));
    EXPECT_TRUE(std::isfinite(ps_h[0]));
    EXPECT_FLOAT_EQ(imp_h[0], 65504.0f);
    EXPECT_NEAR(ps_h[0] / imp_h[0], 0.25f, 2e-3f);
    EXPECT_NEAR(ps_h[1] / imp_h[1], 0.80f, 2e-3f);
    EXPECT_TRUE(std::isfinite(imp_h[2]));
    EXPECT_TRUE(std::isfinite(ps_h[2]));
    EXPECT_LE(ps_h[2] / imp_h[2], 1.001f);
    EXPECT_GE(ps_h[2] / imp_h[2], 0.99f);

    // 4) Legacy Float32 trailing-state checkpoint (including renders = 90000 > FP16 max) loads cleanly into Float16,
    //    and new Float16 trailing-state checkpoint round-trips losslessly.
    std::stringstream legacy_ss(std::ios::in | std::ios::out | std::ios::binary);
    const uint32_t trailing_ver = 2;
    const int32_t retire_iter = 500;
    const uint8_t present = 1;
    legacy_ss.write(reinterpret_cast<const char*>(&trailing_ver), sizeof(trailing_ver));
    legacy_ss.write(reinterpret_cast<const char*>(&retire_iter), sizeof(retire_iter));
    legacy_ss.write(reinterpret_cast<const char*>(&present), sizeof(present));
    const Tensor legacy_bp = Tensor::from_vector({0.75f, 0.005f, 0.50f, 0.25f, 0.10f, 0.20f, 0.30f}, {N}, Device::CPU);
    const Tensor legacy_rnd = Tensor::from_vector({90000.0f, 45.0f, 0.0f, 30.0f, 2050.0f, 1.0f, 0.0f}, {N}, Device::CPU);
    legacy_ss << legacy_bp << legacy_rnd;
    // cycle stats: refine_weight_max (f32), rendered_count (legacy f32), error_views (f32)
    const Tensor legacy_rw = Tensor::from_vector({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f}, {N}, Device::CPU);
    const Tensor legacy_rc = Tensor::from_vector({50000.0f, 3.0f, 0.0f, 1.0f, 4096.0f, 2.0f, 0.0f}, {N}, Device::CPU);
    const Tensor legacy_ev = Tensor::from_vector({2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f}, {N}, Device::CPU);
    legacy_ss.write(reinterpret_cast<const char*>(&present), sizeof(present));
    legacy_ss << legacy_rw;
    legacy_ss.write(reinterpret_cast<const char*>(&present), sizeof(present));
    legacy_ss << legacy_rc;
    legacy_ss.write(reinterpret_cast<const char*>(&present), sizeof(present));
    legacy_ss << legacy_ev;

    legacy_ss.seekg(0);
    mrnf.deserialize_trailing_state(legacy_ss);
    EXPECT_EQ(mrnf._retire_first_iter, 500);
    EXPECT_EQ(mrnf._blend_peak.dtype(), DataType::Float16);
    EXPECT_EQ(mrnf._renders.dtype(), DataType::Float16);
    EXPECT_EQ(mrnf._rendered_count.dtype(), DataType::Float16);
    const auto loaded_bp = mrnf._blend_peak.cpu().to_vector();
    const auto loaded_rnd = mrnf._renders.cpu().to_vector();
    const auto loaded_rc = mrnf._rendered_count.cpu().to_vector();
    EXPECT_NEAR(loaded_bp[0], 0.75f, 1e-3f);
    EXPECT_NEAR(loaded_bp[1], 0.005f, 1e-4f);
    EXPECT_FLOAT_EQ(loaded_rnd[0], 2048.0f); // clamped from 90000 without Inf
    EXPECT_FLOAT_EQ(loaded_rnd[1], 45.0f);
    EXPECT_FLOAT_EQ(loaded_rc[0], 2048.0f); // clamped from 50000 without Inf
    EXPECT_FLOAT_EQ(loaded_rc[1], 3.0f);

    // Round-trip new Float16 trailing state.
    std::stringstream fp16_ss(std::ios::in | std::ios::out | std::ios::binary);
    mrnf.serialize_trailing_state(fp16_ss);
    mrnf._blend_peak.zero_();
    mrnf._renders.zero_();
    mrnf._rendered_count.zero_();
    fp16_ss.seekg(0);
    mrnf.deserialize_trailing_state(fp16_ss);
    EXPECT_EQ(mrnf._blend_peak.dtype(), DataType::Float16);
    EXPECT_EQ(mrnf._renders.dtype(), DataType::Float16);
    EXPECT_EQ(mrnf._rendered_count.dtype(), DataType::Float16);
    EXPECT_EQ(mrnf._blend_peak.cpu().to_vector(), loaded_bp);
    EXPECT_EQ(mrnf._renders.cpu().to_vector(), loaded_rnd);
    EXPECT_EQ(mrnf._rendered_count.cpu().to_vector(), loaded_rc);
}

TEST(MRNFStrategyTest, NoiseStride4FlushesAndScalesAmplitude) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr size_t N = 16;
    auto splats = make_test_splats(N);
    // Low opacity so MRNF noise injection produces observable position jitter.
    splats.opacity_raw().fill_(-4.0f);
    MRNF mrnf(splats);

    auto opt = param::OptimizationParameters::mrnf_defaults();
    opt.max_cap = 100;
    opt.iterations = 1000;
    opt.stop_refine = 100;
    opt.means_noise_weight = 10.0f;
    opt.means_lr = 1e-3f;
    opt.seed = 424242ULL;
    mrnf.initialize(opt);
    ASSERT_TRUE(mrnf._bounds_valid);
    mrnf._splat_data->_densification_info.slice(0, 2, 3).fill_(1.0f);

    // 1) Small model (n < 262144): stride=1 flushes immediately every call.
    const auto before_small = splats.means().cpu().to_vector();
    mrnf.maybe_inject_noise(/*iter=*/10, N, /*refining_this_iter=*/false);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(mrnf._pending_noise_steps, 0);
    const auto after_small = splats.means().cpu().to_vector();
    float max_diff = 0.0f;
    for (size_t i = 0; i < before_small.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(after_small[i] - before_small[i]));
    }
    EXPECT_GT(max_diff, 1e-6f);

    // 2) Simulated large model (n >= 262144 passed to maybe_inject_noise): accumulates 3 silent
    //    steps and flushes on the 4th step with exact sqrt(4) = 2x amplitude scaling, or early on
    //    refining_this_iter / stop_refine.
    // Initialize an identical clean pair so both share identical _bounds.median_size and unclipped noise.
    auto ref_splats = make_test_splats(N);
    ref_splats.opacity_raw().fill_(-4.0f);
    MRNF ref_mrnf(ref_splats);
    ref_mrnf.initialize(opt);
    ref_mrnf._splat_data->_densification_info.slice(0, 2, 3).fill_(1.0f);
    splats.means().copy_from(ref_splats.means());
    const auto before_stride = splats.means().cpu().to_vector();
    ref_mrnf.inject_noise(/*iter=*/14, 1.0f);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto after_ref1 = ref_splats.means().cpu().to_vector();

    mrnf.maybe_inject_noise(/*iter=*/11, 300000u, /*refining_this_iter=*/false);
    mrnf.maybe_inject_noise(/*iter=*/12, 300000u, /*refining_this_iter=*/false);
    mrnf.maybe_inject_noise(/*iter=*/13, 300000u, /*refining_this_iter=*/false);
    EXPECT_EQ(mrnf._pending_noise_steps, 3);
    EXPECT_EQ(splats.means().cpu().to_vector(), before_stride);

    // 4th step triggers sqrt(4)=2x flush and resets pending steps to 0.
    mrnf.maybe_inject_noise(/*iter=*/14, 300000u, /*refining_this_iter=*/false);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(mrnf._pending_noise_steps, 0);
    const auto after_stride4 = splats.means().cpu().to_vector();
    float max_delta1 = 0.0f;
    for (size_t i = 0; i < before_stride.size(); ++i) {
        const float d1 = after_ref1[i] - before_stride[i];
        const float d4 = after_stride4[i] - before_stride[i];
        max_delta1 = std::max(max_delta1, std::fabs(d1));
        EXPECT_NEAR(d4, 2.0f * d1, 1e-4f * std::max(1.0f, std::fabs(d1))) << "coord " << i;
    }
    EXPECT_GT(max_delta1, 1e-6f);

    // Early flush on refining_this_iter mutates means and resets counter.
    const auto before_ref_flush = splats.means().cpu().to_vector();
    mrnf.maybe_inject_noise(/*iter=*/15, 300000u, /*refining_this_iter=*/false);
    EXPECT_EQ(mrnf._pending_noise_steps, 1);
    EXPECT_EQ(splats.means().cpu().to_vector(), before_ref_flush);
    mrnf.maybe_inject_noise(/*iter=*/16, 300000u, /*refining_this_iter=*/true);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(mrnf._pending_noise_steps, 0);
    EXPECT_NE(splats.means().cpu().to_vector(), before_ref_flush);

    // Early flush on iter + 1 == stop_refine mutates means and resets counter.
    const auto before_stop_flush = splats.means().cpu().to_vector();
    mrnf.maybe_inject_noise(/*iter=*/99, 300000u, /*refining_this_iter=*/false);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(mrnf._pending_noise_steps, 0);
    EXPECT_NE(splats.means().cpu().to_vector(), before_stop_flush);

    // Zero noise weight resets pending steps without mutating means.
    opt.means_noise_weight = 0.0f;
    mrnf.set_optimization_params(opt);
    const auto before_zero = splats.means().cpu().to_vector();
    mrnf._pending_noise_steps = 2;
    mrnf.maybe_inject_noise(/*iter=*/20, 300000u, /*refining_this_iter=*/false);
    EXPECT_EQ(mrnf._pending_noise_steps, 0);
    EXPECT_EQ(splats.means().cpu().to_vector(), before_zero);
}

TEST(MRNFStrategyTest, CompactSplatsPreservesJointAdamMomentsForTailSurvivors) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr size_t kN = 64;
    auto splats = make_test_splats(kN);
    MRNF mrnf(splats);

    auto opt = param::OptimizationParameters::mrnf_defaults();
    opt.max_cap = 128;
    opt.iterations = 1000;
    opt.sb_lobes = 0;
    opt.dc_reg = 0.0f;
    mrnf.initialize(opt);
    ASSERT_NE(mrnf._optimizer, nullptr);

    auto decode_row0_cell = [&](const ParamType pt, const size_t row) -> std::pair<float, float> {
        const auto* st = mrnf._optimizer->get_state(pt);
        EXPECT_NE(st, nullptr);
        if (!st || !st->is_joint() || !st->exp_avg.is_valid() || !st->joint_bounds.is_valid()) {
            return {0.0f, 0.0f};
        }
        const int bpc = joint_adam::bytes_per_cell(st->joint_bits);
        const int n_attr = static_cast<int>(st->exp_avg.size(1)) / bpc;
        const Tensor packed_cpu = st->exp_avg.cpu().contiguous();
        const Tensor bounds_cpu = st->joint_bounds.cpu().contiguous();
        const auto* packed = packed_cpu.ptr<uint8_t>();
        const auto* bounds = bounds_cpu.ptr<float>();
        const size_t blk = row / static_cast<size_t>(joint_adam::kBlockSize);
        const float umin = bounds[4 * blk + 0];
        const float umax = bounds[4 * blk + 1];
        const float smin = bounds[4 * blk + 2];
        const float smax = bounds[4 * blk + 3];
        float g1 = 0.0f, g2 = 0.0f;
        const size_t cell = row * static_cast<size_t>(n_attr);
        if (st->joint_bits == 16) {
            joint_adam::Codec<16>::decode_g1g2(packed, cell, umin, umax, smin, smax, g1, g2);
        } else {
            joint_adam::Codec<8>::decode_g1g2(packed, cell, umin, umax, smin, smax, g1, g2);
        }
        return {g1, g2};
    };

    static constexpr ParamType kJointParams[] = {
        ParamType::Means, ParamType::Sh0, ParamType::Scaling, ParamType::Rotation, ParamType::Opacity};

    mrnf._optimizer->allocate_gradients(kN);
    for (int step = 1; step <= 12; ++step) {
        for (const auto pt : kJointParams) {
            mrnf._optimizer->get_grad(pt).fill_(0.05f);
        }
        mrnf._optimizer->step(step);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    constexpr size_t kOldRow = 40; // tail survivor with index >= new_size (32)
    constexpr size_t kNewRow = kOldRow - 32;
    std::array<std::pair<float, float>, 5> before_mv{};
    for (size_t i = 0; i < 5; ++i) {
        before_mv[i] = decode_row0_cell(kJointParams[i], kOldRow);
        ASSERT_GT(before_mv[i].first, 1.0e-4f) << "param " << i << " must have non-zero m before compact";
        ASSERT_GT(before_mv[i].second, 1.0e-6f) << "param " << i << " must have non-zero v before compact";
    }

    // Also exercise cross-stream joint_bounds handoff so compact_splats records stream use safely.
    cudaStream_t s_exp = nullptr;
    cudaStream_t s_bnd = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&s_exp, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_EQ(cudaStreamCreateWithFlags(&s_bnd, cudaStreamNonBlocking), cudaSuccess);
    for (const auto pt : kJointParams) {
        if (auto* st = mrnf._optimizer->get_state_mutable(pt)) {
            st->exp_avg.set_stream(s_exp);
            st->joint_bounds.set_stream(s_bnd);
        }
    }

    std::vector<bool> keep(kN, false);
    for (size_t i = 32; i < kN; ++i) {
        keep[i] = true;
    }
    Tensor keep_t = Tensor::from_vector(keep, {kN}, Device::CUDA);
    keep_t.set_stream(s_bnd);
    mrnf.compact_splats(keep_t);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaStreamDestroy(s_exp), cudaSuccess);
    ASSERT_EQ(cudaStreamDestroy(s_bnd), cudaSuccess);
    ASSERT_EQ(splats.size(), 32);

    for (size_t i = 0; i < 5; ++i) {
        const auto after_mv = decode_row0_cell(kJointParams[i], kNewRow);
        EXPECT_NEAR(after_mv.first, before_mv[i].first, std::max(1.0e-4f, 0.05f * std::fabs(before_mv[i].first)))
            << "compact_splats wiped first moment m for param " << i;
        EXPECT_NEAR(after_mv.second, before_mv[i].second, std::max(1.0e-6f, 0.08f * std::fabs(before_mv[i].second)))
            << "compact_splats wiped second moment v for param " << i;
    }
}

TEST(MRNFStrategyTest, FillFreeSlotsResetsReusedJointAdamMomentsAfterDcReg) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr size_t kN = 8;
    auto splats = make_test_splats(kN);
    // Out-of-bounds SH0 on row 0 so dc_reg will generate non-zero gradients unless soft_delete_rows zeroes it.
    std::vector<float> sh0_init(kN * 3, 0.0f);
    sh0_init[0] = 20.0f;
    sh0_init[1] = 20.0f;
    sh0_init[2] = 20.0f;
    splats.sh0().copy_from(Tensor::from_vector(sh0_init, {kN, 1, 3}, Device::CUDA));

    MRNF mrnf(splats);
    auto opt = param::OptimizationParameters::mrnf_defaults();
    opt.max_cap = 32;
    opt.iterations = 1000;
    opt.sb_lobes = 0;
    opt.dc_reg = 0.05f;
    mrnf.initialize(opt);
    ASSERT_NE(mrnf._optimizer, nullptr);

    auto decode_row_v = [&](const ParamType pt, const size_t row) -> float {
        const auto* st = mrnf._optimizer->get_state(pt);
        if (!st || !st->is_joint() || !st->exp_avg.is_valid() || !st->joint_bounds.is_valid()) {
            return -1.0f;
        }
        const int bpc = joint_adam::bytes_per_cell(st->joint_bits);
        const int n_attr = static_cast<int>(st->exp_avg.size(1)) / bpc;
        const Tensor packed_cpu = st->exp_avg.cpu().contiguous();
        const Tensor bounds_cpu = st->joint_bounds.cpu().contiguous();
        const auto* packed = packed_cpu.ptr<uint8_t>();
        const auto* bounds = bounds_cpu.ptr<float>();
        const size_t blk = row / static_cast<size_t>(joint_adam::kBlockSize);
        float max_v = 0.0f;
        for (int a = 0; a < n_attr; ++a) {
            float g1 = 0.0f, g2 = 0.0f;
            const size_t cell = row * static_cast<size_t>(n_attr) + static_cast<size_t>(a);
            if (st->joint_bits == 16) {
                joint_adam::Codec<16>::decode_g1g2(
                    packed, cell, bounds[4 * blk + 0], bounds[4 * blk + 1],
                    bounds[4 * blk + 2], bounds[4 * blk + 3], g1, g2);
            } else {
                joint_adam::Codec<8>::decode_g1g2(
                    packed, cell, bounds[4 * blk + 0], bounds[4 * blk + 1],
                    bounds[4 * blk + 2], bounds[4 * blk + 3], g1, g2);
            }
            max_v = std::max(max_v, g2);
        }
        return max_v;
    };

    const Tensor del_idx = Tensor::zeros({1}, Device::CUDA, DataType::Int64);
    mrnf.soft_delete_rows(del_idx);

    // Run optimizer steps with dc_reg active + also inject stale gradients on row 0 to simulate
    // dense regularizer accumulation while slot 0 sits in _free_mask.
    mrnf._optimizer->allocate_gradients(kN);
    for (int step = 1; step <= 4; ++step) {
        mrnf._optimizer->set_gut_regularization(GutRegularizationConfig{
            .dc_weight = 0.05f,
            .dc_max_rgb = 1.0f,
        });
        mrnf._optimizer->get_grad(ParamType::Means).fill_(0.05f);
        mrnf._optimizer->get_grad(ParamType::Sh0).zero_();
        mrnf._optimizer->get_grad(ParamType::Scaling).fill_(0.05f);
        mrnf._optimizer->get_grad(ParamType::Rotation).fill_(0.05f);
        mrnf._optimizer->get_grad(ParamType::Opacity).fill_(0.05f);
        mrnf._optimizer->step(step);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    // Dead slot 0's sh0 must have been zeroed on soft_delete_rows so dc_reg never dirtied Sh0 moments.
    EXPECT_FLOAT_EQ(decode_row_v(ParamType::Sh0, 0), 0.0f)
        << "soft_delete_rows must zero sh0 so dc_reg does not accumulate moments on dead slots";

    // Now reuse free slot 0 for a newborn child: ALL 5 joint-Adam states must reset to zero on slot 0.
    const Tensor pos = Tensor::zeros({1, 3}, Device::CUDA);
    const Tensor rot = Tensor::from_vector(std::vector<float>{1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA);
    const Tensor scl = Tensor::full({1, 3}, -3.0f, Device::CUDA);
    const Tensor sh0 = Tensor::zeros({1, 1, 3}, Device::CUDA);
    const Tensor shN = Tensor::empty({1, 0, 3}, Device::CUDA);
    const Tensor opa = Tensor::zeros({1, 1}, Device::CUDA);
    const auto [filled_idx, remaining] = mrnf.fill_free_slots_with_data(pos, rot, scl, sh0, shN, opa, 1);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(remaining, 0);
    ASSERT_EQ(filled_idx.numel(), 1);

    for (const auto pt : {ParamType::Means, ParamType::Sh0, ParamType::Scaling,
                          ParamType::Rotation, ParamType::Opacity}) {
        EXPECT_FLOAT_EQ(decode_row_v(pt, 0), 0.0f)
            << "fill_free_slots_with_data must reset joint-Adam state for reused free slot";
    }
}

TEST(MRNFStrategyTest, ExchangeWindowPeakSumFp32PreventsSaturationBiasAndUlpStagnation) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr size_t kN = 4;
    auto splats = make_test_splats(kN);
    MRNF mrnf(splats);

    auto opt = param::OptimizationParameters::mrnf_defaults();
    opt.max_cap = 16;
    opt.iterations = 2000;
    opt.start_refine = 0;
    opt.stop_refine = 1500;
    opt.grow_until_iter = 1200;
    opt.refine_every = 100;
    opt.growth_exchange = true;
    opt.use_error_map = true;
    mrnf.initialize(opt);
    mrnf.ensure_peak_rows();
    mrnf.ensure_densification_info_shape();

    // Case 1 (row 0): 100 views * 3000 px coverage * 0.25 peak -> W_c=300000, W_p=75000, true w_peak=0.25.
    //   Old FP16 accumulator saturated W_p at 65504 and clamped W_c to 65504, biasing w_peak to 1.0 (4x!).
    // Case 2 (row 1): 1 view * 40000 px * 0.80 peak (=32000) + 100 views * 5 px * 0.80 peak (+4.0 each = +400).
    //   Old FP16 accumulator had ULP=32 at 32000 so every +4.0 rounded to 0 (stagnated at 32000).
    {
        std::vector<float> info(4 * kN, 0.0f);
        info[0] = 3000.0f;
        info[1] = 40000.0f;
        splats._densification_info.copy_from(Tensor::from_vector(info, {4, kN}, Device::CUDA));
        mrnf._step_blend_peak.copy_from(Tensor::from_vector({0.25f, 0.80f, 0.0f, 0.0f}, {kN}, Device::CUDA));
        mrnf.fold_step_error(1);
    }
    for (int step = 2; step <= 101; ++step) {
        auto info = splats._densification_info.cpu().to_vector();
        info[0] = (step <= 100) ? 3000.0f : 0.0f;
        info[1] = 5.0f;
        splats._densification_info.copy_from(Tensor::from_vector(info, {4, kN}, Device::CUDA));
        mrnf.fold_step_error(step);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_EQ(mrnf._exchange_window_peak_sum.dtype(), DataType::Float32);
    const auto wps_h = mrnf._exchange_window_peak_sum.cpu().to_vector();
    EXPECT_NEAR(wps_h[0], 75000.0f, 1.0f)
        << "Window peak_sum saturated in FP16 instead of accumulating exact 75000";
    EXPECT_NEAR(wps_h[1], 32400.0f, 1.0f)
        << "Window peak_sum suffered FP16 ULP stagnation on small-view increments";

    mrnf.update_exchange_importance();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto imp_h = mrnf._exchange_importance_sum.cpu().to_vector();
    const auto ps_h = mrnf._exchange_peak_sum.cpu().to_vector();
    EXPECT_FLOAT_EQ(imp_h[0], 65504.0f);
    EXPECT_NEAR(ps_h[0] / imp_h[0], 0.25f, 2.0e-3f)
        << "Large semi-occluded floater w_peak was biased above true 0.25";
    EXPECT_NEAR(ps_h[1] / imp_h[1], 0.80f, 2.0e-3f);
}

TEST(MRNFStrategyTest, ScaleDecayRespectsRenderedOnlyAndFreeMask) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr size_t kN = 4;
    auto splats = make_test_splats(kN);
    splats.opacity_raw().fill_(0.5f);
    splats.scaling_raw().fill_(-2.0f);
    MRNF mrnf(splats);

    auto opt = param::OptimizationParameters::mrnf_defaults();
    opt.max_cap = 16;
    opt.iterations = 1000;
    opt.opacity_decay = 0.05f;
    opt.scale_decay = 0.10f;
    opt.opacity_decay_rendered_only = true;
    mrnf.initialize(opt);

    // Soft-delete row 2, then give row 0 and row 2 positive rendered_count while row 1 and row 3 are unrendered.
    mrnf.soft_delete_rows(Tensor::full({1}, 2.0f, Device::CUDA).to(DataType::Int64));
    mrnf._rendered_count.copy_from(
        Tensor::from_vector({2.0f, 0.0f, 5.0f, 0.0f}, {kN}, Device::CUDA).to(DataType::Float16));

    const auto op_before = splats.opacity_raw().cpu().to_vector();
    const auto sc_before = splats.scaling_raw().cpu().to_vector();

    // 1) opacity_decay_rendered_only = true: only live rendered row 0 decays (both opacity and scale).
    mrnf.apply_decay(/*iter=*/0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto op_after1 = splats.opacity_raw().cpu().to_vector();
    const auto sc_after1 = splats.scaling_raw().cpu().to_vector();

    // Row 0 (live, rendered): both opacity and scale decay.
    EXPECT_LT(op_after1[0], op_before[0] - 0.1f);
    for (int d = 0; d < 3; ++d) {
        EXPECT_NEAR(sc_after1[0 * 3 + d], -2.0f + std::log(0.9f), 1e-4f);
    }
    // Row 1 (live, unrendered): neither opacity nor scale may decay.
    EXPECT_FLOAT_EQ(op_after1[1], op_before[1]);
    for (int d = 0; d < 3; ++d) {
        EXPECT_FLOAT_EQ(sc_after1[1 * 3 + d], sc_before[1 * 3 + d])
            << "Unrendered row 1 scale decayed under opacity_decay_rendered_only=true";
    }
    // Row 2 (soft-deleted free slot, even with stale rendered_count=5): neither opacity nor scale may decay.
    EXPECT_FLOAT_EQ(op_after1[2], op_before[2])
        << "Soft-deleted row 2 opacity was mutated by apply_decay";
    for (int d = 0; d < 3; ++d) {
        EXPECT_FLOAT_EQ(sc_after1[2 * 3 + d], sc_before[2 * 3 + d])
            << "Soft-deleted row 2 scale was mutated by apply_decay";
    }

    // 2) opacity_decay_rendered_only = false: live unrendered row 3 decays, soft-deleted row 2 stays untouched.
    opt.opacity_decay_rendered_only = false;
    mrnf.set_optimization_params(opt);
    mrnf.apply_decay(/*iter=*/0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto op_after2 = splats.opacity_raw().cpu().to_vector();
    const auto sc_after2 = splats.scaling_raw().cpu().to_vector();
    EXPECT_LT(op_after2[3], op_after1[3] - 0.1f);
    for (int d = 0; d < 3; ++d) {
        EXPECT_NEAR(sc_after2[3 * 3 + d], -2.0f + std::log(0.9f), 1e-4f);
    }
    EXPECT_FLOAT_EQ(op_after2[2], op_before[2])
        << "Soft-deleted row 2 opacity was mutated when opacity_decay_rendered_only=false";
    for (int d = 0; d < 3; ++d) {
        EXPECT_FLOAT_EQ(sc_after2[2 * 3 + d], sc_before[2 * 3 + d])
            << "Soft-deleted row 2 scale was mutated when opacity_decay_rendered_only=false";
    }
}
