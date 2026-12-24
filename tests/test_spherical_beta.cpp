/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "training/joint_adam_codec.hpp"
#include "training/kernels/gut_regularization.cuh"
#include "training/optimizer/adam_optimizer.hpp"
#include "training/rasterization/gsplat_rasterizer.hpp"
#include "optimizer/cuda/include/adam_api.h"
#include "rasterization/gsplat/SphericalBeta.h"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <vector>

namespace {

    std::array<float, 3> axis_from_angles(const float theta, const float phi) {
        const float st = std::sin(theta);
        return {st * std::cos(phi), st * std::sin(phi), std::cos(theta)};
    }

    float dot3(const std::array<float, 3>& a, const std::array<float, 3>& b) {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    }

} // namespace

TEST(SphericalBetaTest, SymmetricSphereInitAndMrnfDefaults) {
    using namespace geosun::splat::core;

    {
        const Tensor sb2 = SplatData::make_spherical_beta_rows(4, 2, 12345u, 0.25f).cpu().contiguous();
        ASSERT_EQ(sb2.shape(), TensorShape({4, 12}));
        const float* ptr = sb2.ptr<float>();
        for (size_t s = 0; s < 4; ++s) {
            const float* row = ptr + s * 12;
            for (int l = 0; l < 2; ++l) {
                const float* lobe = row + l * 6;
                EXPECT_FLOAT_EQ(lobe[0], -0.25f);
                EXPECT_FLOAT_EQ(lobe[1], -0.25f);
                EXPECT_FLOAT_EQ(lobe[2], -0.25f);
                EXPECT_FLOAT_EQ(lobe[5], 0.25f);
            }
            const auto a0 = axis_from_angles(row[3], row[4]);
            const auto a1 = axis_from_angles(row[9], row[10]);
            EXPECT_NEAR(dot3(a0, a1), -1.0f, 1e-5f);
        }
    }

    {
        const Tensor sb4 = SplatData::make_spherical_beta_rows(4, 4, 54321u, 0.1f).cpu().contiguous();
        ASSERT_EQ(sb4.shape(), TensorShape({4, 24}));
        const float* ptr = sb4.ptr<float>();
        for (size_t s = 0; s < 4; ++s) {
            const float* row = ptr + s * 24;
            std::array<std::array<float, 3>, 4> axes{};
            for (int l = 0; l < 4; ++l) {
                const float* lobe = row + l * 6;
                EXPECT_FLOAT_EQ(lobe[0], -0.25f);
                EXPECT_FLOAT_EQ(lobe[1], -0.25f);
                EXPECT_FLOAT_EQ(lobe[2], -0.25f);
                EXPECT_FLOAT_EQ(lobe[5], 0.1f);
                axes[static_cast<size_t>(l)] = axis_from_angles(lobe[3], lobe[4]);
            }
            for (int i = 0; i < 4; ++i) {
                for (int j = i + 1; j < 4; ++j) {
                    EXPECT_NEAR(dot3(axes[static_cast<size_t>(i)], axes[static_cast<size_t>(j)]),
                                -1.0f / 3.0f, 1e-5f);
                }
            }
        }
    }

    const auto mrnf = param::OptimizationParameters::mrnf_defaults();
    EXPECT_TRUE(mrnf.validate().empty());
    EXPECT_EQ(mrnf.sb_lobes, 2);
    EXPECT_TRUE(mrnf.sb_strip_on_export);
    EXPECT_FLOAT_EQ(mrnf.sb_params_lr, 0.0025f);
    EXPECT_EQ(mrnf.sb_start_iter, 300);
    EXPECT_FLOAT_EQ(mrnf.sb_min_beta, 1.0f);
    EXPECT_FLOAT_EQ(mrnf.sb_color_reg, 0.25f);
    EXPECT_FLOAT_EQ(mrnf.sb_chroma_reg, 0.8f);
    EXPECT_EQ(mrnf.exposure_correction_grid_start_iter, 200);
}

TEST(SphericalBetaTest, ForwardClampsNegativeShBeforeAddingSb) {
    using namespace geosun::splat::core;

    const Tensor dirs = Tensor::from_vector(
        {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {2, 3}, Device::CUDA);
    const Tensor sb_params = Tensor::from_vector(
                                 {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                                  0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
                                 {2, 6}, Device::CUDA)
                                 .to(DataType::Float16);
    Tensor colors = Tensor::from_vector(
        {-0.4f, -0.1f, 0.2f, -0.5f, 0.3f, -0.2f}, {2, 3}, Device::CUDA);

    gsplat_lfs::launch_spherical_beta_add_fwd_kernel(
        dirs.ptr<float>(), sb_params.ptr<__half>(), nullptr, 1u, 1u, 2u, 3u, colors.ptr<float>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const Tensor out_cpu = colors.cpu().contiguous();
    const float* out = out_cpu.ptr<float>();
    EXPECT_NEAR(out[0], 0.1f, 1e-5f);
    EXPECT_NEAR(out[1], 0.1f, 1e-5f);
    EXPECT_NEAR(out[2], 0.3f, 1e-5f);
    EXPECT_NEAR(out[3], 0.0f, 1e-5f);
    EXPECT_NEAR(out[4], 0.3f, 1e-5f);
    EXPECT_NEAR(out[5], 0.0f, 1e-5f);
}

TEST(SphericalBetaTest, PostStepClampsRgbAndAppliesWidthWeightedDecay) {
    using namespace geosun::splat::core;

    Tensor sb = Tensor::from_vector(
                    {-2.0f, 3.0f, 0.5f, 0.5f, 0.5f, 0.0f,
                     0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.0f,
                     0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 3.0f},
                    {3, 6}, Device::CUDA)
                    .to(DataType::Float16);

    geosun::splat::training::kernels::launch_gut_sb_post_step(
        sb.ptr<__half>(), 3u, 1, 0.0f, 4.0f, 0.1f, 0.0f, nullptr, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const std::vector<float> p = sb.cpu().to_vector();

    // Row 0: clamped to [-0.75, 1.25] after decay
    EXPECT_NEAR(p[0], -0.75f, 1e-3f);
    EXPECT_NEAR(p[1], 1.25f, 1e-3f);

    // Row 1 (broad, beta=0) vs Row 2 (sharp, beta=3): broad decays much more than sharp
    const float broad_decay = 0.5f - p[6];
    const float sharp_decay = 0.5f - p[12];
    EXPECT_GT(broad_decay, 0.05f);
    EXPECT_GT(sharp_decay, 0.0f);
    EXPECT_NEAR(sharp_decay / broad_decay, std::exp(-3.0f), 1e-2f);
}

TEST(SphericalBetaTest, FusedSbJointWidthDecayCapAndComponentLrMultipliers) {
    using namespace geosun::splat::core;

    // Part A: Width-weighted decay & [-0.75, 1.25] cap with zero gradients
    {
        Tensor sb = Tensor::from_vector(
                        {-2.0f, 3.0f, 0.5f, 0.5f, 0.5f, 0.0f,
                         0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.0f,
                         0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 3.0f},
                        {3, 6}, Device::CUDA)
                        .to(DataType::Float16);
        Tensor packed = Tensor::zeros({3, 12}, Device::CUDA, DataType::UInt8);
        Tensor bounds = Tensor::zeros({1, 4}, Device::CUDA);
        Tensor v_colors = Tensor::zeros({3, 3}, Device::CUDA);
        Tensor dirs = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f}, {3, 3}, Device::CUDA);

        fast_lfs::optimizer::adam_step_sb_joint_from_color(
            sb.ptr<__half>(), packed.ptr<uint8_t>(), bounds.ptr<float>(), nullptr,
            v_colors.ptr<float>(), dirs.ptr<float>(), nullptr, 3,
            nullptr, 0, 1.0f,
            3, 1, 8, 0.0025f, 0.9f, 0.999f, 1e-15f,
            1.0f / (1.0f - 0.9f), 1.0f / std::sqrt(1.0f - 0.999f),
            0.0f, 4.0f, 0.1f, 0.0f, nullptr, 1, false, false, nullptr, 0u, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const std::vector<float> p = sb.cpu().to_vector();
        EXPECT_NEAR(p[0], -0.75f, 1e-3f);
        EXPECT_NEAR(p[1], 1.25f, 1e-3f);
        const float broad_decay = 0.5f - p[6];
        const float sharp_decay = 0.5f - p[12];
        EXPECT_GT(broad_decay, 0.05f);
        EXPECT_NEAR(sharp_decay / broad_decay, std::exp(-3.0f), 1e-2f);
    }

    // Part B: Per-component Adam step multipliers (rgb 1x, theta/phi 5x, beta 2x)
    {
        const std::vector<float> init = {0.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.5f};
        Tensor sb = Tensor::from_vector(init, {1, 6}, Device::CUDA).to(DataType::Float16);
        Tensor packed = Tensor::zeros({1, 12}, Device::CUDA, DataType::UInt8);
        Tensor bounds = Tensor::zeros({1, 4}, Device::CUDA);
        Tensor v_colors = Tensor::from_vector({1.0f, 1.0f, 1.0f}, {1, 3}, Device::CUDA);
        Tensor dirs = Tensor::from_vector({1.0f, 0.0f, 0.0f}, {1, 3}, Device::CUDA);

        constexpr float kLr = 0.0025f;
        constexpr float kBeta1 = 0.9f;
        constexpr float kBeta2 = 0.999f;
        fast_lfs::optimizer::adam_step_sb_joint_from_color(
            sb.ptr<__half>(), packed.ptr<uint8_t>(), bounds.ptr<float>(), nullptr,
            v_colors.ptr<float>(), dirs.ptr<float>(), nullptr, 3,
            nullptr, 0, 1.0f,
            1, 1, 8, kLr, kBeta1, kBeta2, 1e-15f,
            1.0f / (1.0f - kBeta1), 1.0f / std::sqrt(1.0f - kBeta2),
            -4.0f, 4.0f, 0.0f, 0.0f, nullptr, 1, false, false, nullptr, 0u, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const std::vector<float> p = sb.cpu().to_vector();
        EXPECT_NEAR(std::abs(p[0] - init[0]), 1.0f * kLr, 1e-4f);
        EXPECT_NEAR(std::abs(p[1] - init[1]), 1.0f * kLr, 1e-4f);
        EXPECT_NEAR(std::abs(p[2] - init[2]), 1.0f * kLr, 1e-4f);
        EXPECT_NEAR(std::abs(p[3] - init[3]), 5.0f * kLr, 1e-3f);
        EXPECT_NEAR(std::abs(p[4] - init[4]), 5.0f * kLr, 1e-3f);
        EXPECT_NEAR(std::abs(p[5] - init[5]), 2.0f * kLr, 1e-3f);
    }
}

TEST(SphericalBetaTest, BetaAwareChromaDecayAndFusedParity) {
    using namespace geosun::splat::core;

    // Both broad (beta = 0.25) and sharp (beta = 2.50) lobes receive full chroma decay so sharp lobes
    // cannot bypass achromatic regularization to introduce view-dependent color tinting.
    const std::vector<float> init = {
        0.9f, -0.2f, -0.2f, 0.5f, 0.5f, 0.25f,
        0.9f, -0.2f, -0.2f, 0.5f, 0.5f, 2.50f};
    Tensor sb_post = Tensor::from_vector(init, {2, 6}, Device::CUDA).to(DataType::Float16);
    Tensor sb_fused = Tensor::from_vector(init, {2, 6}, Device::CUDA).to(DataType::Float16);
    Tensor packed = Tensor::zeros({2, 12}, Device::CUDA, DataType::UInt8);
    Tensor bounds = Tensor::zeros({1, 4}, Device::CUDA);
    Tensor v_colors = Tensor::zeros({2, 3}, Device::CUDA);
    Tensor dirs = Tensor::from_vector({1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f}, {2, 3}, Device::CUDA);

    constexpr float kColorDecay = 0.0f;
    constexpr float kChromaDecay = 0.12f;
    geosun::splat::training::kernels::launch_gut_sb_post_step(
        sb_post.ptr<__half>(), 2u, 1, 0.0f, 4.0f, kColorDecay, kChromaDecay, nullptr, nullptr);
    fast_lfs::optimizer::adam_step_sb_joint_from_color(
        sb_fused.ptr<__half>(), packed.ptr<uint8_t>(), bounds.ptr<float>(), nullptr,
        v_colors.ptr<float>(), dirs.ptr<float>(), nullptr, 3,
        nullptr, 0, 1.0f,
        2, 1, 8, 0.0025f, 0.9f, 0.999f, 1e-15f,
        1.0f / (1.0f - 0.9f), 1.0f / std::sqrt(1.0f - 0.999f),
        0.0f, 4.0f, kColorDecay, kChromaDecay, nullptr, 1, false, false, nullptr, 0u, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto post_v = sb_post.cpu().to_vector();
    const auto fused_v = sb_fused.cpu().to_vector();
    for (size_t i = 0; i < post_v.size(); ++i) {
        EXPECT_NEAR(post_v[i], fused_v[i], 1e-5f);
    }

    const float broad_drop = init[0] - post_v[0];
    const float sharp_drop = init[6] - post_v[6];
    EXPECT_GT(broad_drop, 0.01f);
    EXPECT_NEAR(sharp_drop / broad_drop, 1.0f, 1e-2f);
}

TEST(SphericalBetaTest, AdamSbJointMultiLobeAndPowfIdentityParity) {
    using namespace geosun::splat::core;

    constexpr float kSoftplusBeta = 6.931471805599453f;
    constexpr float kMinRawRgb = -0.75f;
    constexpr float kMaxRawRgb = 1.25f;
    constexpr float kMinBeta = -4.0f;
    constexpr float kMaxBeta = 4.0f;
    constexpr float kLr = 0.0025f;
    constexpr float kBeta1 = 0.9f;
    constexpr float kBeta2 = 0.999f;
    constexpr float kEps = 1e-15f;
    constexpr float kColorDecay = 0.02f;
    constexpr float kChromaDecay = 0.05f;
    constexpr int kBlockSize = geosun::splat::training::joint_adam::kBlockSize;

    auto softplus = [](const float x) -> float {
        const float z = x * kSoftplusBeta;
        if (z > 20.0f) {
            return x;
        }
        return std::log1p(std::exp(z)) / kSoftplusBeta;
    };
    auto softplus_deriv = [](const float x) -> float {
        const float z = x * kSoftplusBeta;
        if (z > 20.0f) {
            return 1.0f;
        }
        if (z < -20.0f) {
            return std::exp(z);
        }
        return 1.0f / (1.0f + std::exp(-z));
    };
    auto comp_lr_mult = [](const int comp) -> float {
        if (comp < 3) {
            return 1.0f;
        }
        if (comp < 5) {
            return 5.0f;
        }
        return 2.0f;
    };
    auto g1g2_to_us = [](const float m, const float v) -> std::pair<float, float> {
        const float s = std::sqrt(std::fmax(v, 0.0f));
        const float log_s = 0.5f * std::log(std::fmax(v, 0.0f) + 1e-24f);
        const float u = m / (s + 1e-12f);
        return {u, log_s};
    };
    auto decode_packed = [](const std::vector<uint8_t>& packed, const int cell,
                            const int bits, const std::array<float, 4>& mm) -> std::pair<float, float> {
        float g1 = 0.0f;
        float g2 = 0.0f;
        if (bits == 8) {
            geosun::splat::training::joint_adam::Codec<8>::decode_g1g2(
                packed.data(), static_cast<size_t>(cell), mm[0], mm[1], mm[2], mm[3], g1, g2);
        } else {
            geosun::splat::training::joint_adam::Codec<16>::decode_g1g2(
                packed.data(), static_cast<size_t>(cell), mm[0], mm[1], mm[2], mm[3], g1, g2);
        }
        return {g1, g2};
    };
    auto unit_from_angles = [](const float theta, const float phi) -> std::array<float, 3> {
        const float st = std::sin(theta);
        return {st * std::cos(phi), st * std::sin(phi), std::cos(theta)};
    };
    auto make_dir_with_cos = [&](const float theta, const float phi, const float target_cos,
                                 const float scale) -> std::array<float, 3> {
        const auto a = unit_from_angles(theta, phi);
        // Orthogonal unit tangent in phi direction
        std::array<float, 3> t = {-std::sin(phi), std::cos(phi), 0.0f};
        const float tn = std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
        if (tn < 1e-5f) {
            t = {1.0f, 0.0f, 0.0f};
        } else {
            t = {t[0] / tn, t[1] / tn, t[2] / tn};
        }
        const float s = std::sqrt(std::fmax(1.0f - target_cos * target_cos, 0.0f));
        return {
            (target_cos * a[0] + s * t[0]) * scale,
            (target_cos * a[1] + s * t[1]) * scale,
            (target_cos * a[2] + s * t[2]) * scale};
    };

    const std::array<float, 9> beta_cases = {
        -4.5f, -4.0f, -2.5f, -std::log(4.0f), -0.5f, 0.0f, 1.5f, 4.0f, 4.5f};
    const std::array<float, 7> cos_cases = {
        -0.25f, 5e-8f, 2e-7f, 5e-4f, 1e-3f, 0.5f, 1.0f};

    for (const int bits : {8, 16}) {
        for (const int sb_lobes : {1, 2, 3, 4, 8}) {
            const int n_prims = static_cast<int>(beta_cases.size() * cos_cases.size());
            const int n_attr = sb_lobes * 6;
            const int n_blocks = (n_prims + kBlockSize - 1) / kBlockSize;
            const int bpc = (bits == 8) ? 2 : 4;

            std::vector<float> h_sb(static_cast<size_t>(n_prims) * n_attr);
            std::vector<float> h_vc(static_cast<size_t>(n_prims) * 4, 0.0f);
            std::vector<float> h_dirs(static_cast<size_t>(n_prims) * 3, 0.0f);
            std::vector<float> h_bp(static_cast<size_t>(n_prims), 0.0f);

            for (int p = 0; p < n_prims; ++p) {
                const float beta_val = beta_cases[static_cast<size_t>(p / static_cast<int>(cos_cases.size()))];
                const float target_cos = cos_cases[static_cast<size_t>(p % static_cast<int>(cos_cases.size()))];
                const float base_theta = 0.7f + 0.05f * static_cast<float>(p % 7);
                const float base_phi = -0.9f + 0.13f * static_cast<float>(p % 11);
                for (int l = 0; l < sb_lobes; ++l) {
                    const int off = (p * sb_lobes + l) * 6;
                    const float fl = static_cast<float>(l);
                    h_sb[static_cast<size_t>(off + 0)] = -0.35f + 0.18f * std::sin(static_cast<float>(p) * 0.3f + fl);
                    h_sb[static_cast<size_t>(off + 1)] = 0.15f + 0.25f * std::cos(static_cast<float>(p) * 0.2f + fl);
                    h_sb[static_cast<size_t>(off + 2)] = 0.45f - 0.12f * std::sin(static_cast<float>(p) * 0.4f - fl);
                    h_sb[static_cast<size_t>(off + 3)] = base_theta + 0.35f * fl;
                    h_sb[static_cast<size_t>(off + 4)] = base_phi - 0.45f * fl;
                    h_sb[static_cast<size_t>(off + 5)] = (l == 0) ? beta_val : beta_cases[static_cast<size_t>((p + l) % beta_cases.size())];
                }
                const auto d = make_dir_with_cos(base_theta, base_phi, target_cos, 1.5f + 0.1f * static_cast<float>(p % 5));
                h_dirs[static_cast<size_t>(p * 3 + 0)] = d[0];
                h_dirs[static_cast<size_t>(p * 3 + 1)] = d[1];
                h_dirs[static_cast<size_t>(p * 3 + 2)] = d[2];

                h_vc[static_cast<size_t>(p * 4 + 0)] = 0.6f * std::sin(static_cast<float>(p) * 0.7f + 0.2f);
                h_vc[static_cast<size_t>(p * 4 + 1)] = -0.4f * std::cos(static_cast<float>(p) * 0.5f + 0.1f);
                h_vc[static_cast<size_t>(p * 4 + 2)] = 0.5f * std::sin(static_cast<float>(p) * 0.3f - 0.4f);
                h_bp[static_cast<size_t>(p)] = (p % 5 == 0) ? 0.0f : 0.75f;
            }

            Tensor sb_fused = Tensor::from_vector(h_sb, {static_cast<size_t>(n_prims), static_cast<size_t>(n_attr)}, Device::CUDA)
                                  .to(DataType::Float16);
            Tensor packed = Tensor::zeros({static_cast<size_t>(n_prims), static_cast<size_t>(n_attr * bpc)}, Device::CUDA, DataType::UInt8);
            Tensor bounds = Tensor::zeros({static_cast<size_t>(n_blocks), 4}, Device::CUDA);
            Tensor lazy_step = Tensor::zeros({static_cast<size_t>(n_blocks)}, Device::CUDA, DataType::Int32);
            Tensor v_colors = Tensor::from_vector(h_vc, {static_cast<size_t>(n_prims), 4}, Device::CUDA);
            Tensor dirs = Tensor::from_vector(h_dirs, {static_cast<size_t>(n_prims), 3}, Device::CUDA);
            Tensor blend_peak = Tensor::from_vector(h_bp, {static_cast<size_t>(n_prims)}, Device::CUDA);
            Tensor v_means_fused = Tensor::zeros({static_cast<size_t>(n_prims), 3}, Device::CUDA);

            // Warmup step 1 (no decay, gap=0) so packed moments (m, v) and bounds are non-zero before the lazy gap test.
            fast_lfs::optimizer::adam_step_sb_joint_from_color(
                sb_fused.ptr<__half>(), packed.ptr<uint8_t>(), bounds.ptr<float>(), lazy_step.ptr<int32_t>(),
                v_colors.ptr<float>(), dirs.ptr<float>(), v_means_fused.ptr<float>(), 4,
                nullptr, 0, 1.0f, n_prims, sb_lobes, bits, kLr, kBeta1, kBeta2, kEps,
                1.0f / (1.0f - kBeta1), 1.0f / std::sqrt(1.0f - kBeta2),
                kMinBeta, kMaxBeta, 0.0f, 0.0f, blend_peak.ptr<float>(),
                1, false, false, nullptr, 0u, nullptr, false);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            // Snapshot post-warmup state for unfused reference (launch_spherical_beta_bwd_kernel + CPU Adam reference).
            const std::vector<float> h_sb_pre = sb_fused.cpu().to_vector();
            const std::vector<float> h_bounds_pre = bounds.cpu().to_vector();
            const auto packed_cpu_t = packed.cpu().contiguous();
            const std::vector<uint8_t> h_packed_pre(
                packed_cpu_t.ptr<uint8_t>(),
                packed_cpu_t.ptr<uint8_t>() + static_cast<size_t>(n_prims) * n_attr * bpc);

            Tensor v_sb_ref = Tensor::zeros({static_cast<size_t>(n_prims), static_cast<size_t>(n_attr)}, Device::CUDA);
            Tensor v_means_ref = Tensor::zeros({static_cast<size_t>(n_prims), 3}, Device::CUDA);
            gsplat_lfs::launch_spherical_beta_bwd_kernel(
                dirs.ptr<float>(), sb_fused.ptr<__half>(), v_colors.ptr<float>(),
                static_cast<uint32_t>(sb_lobes), 1u, static_cast<uint32_t>(n_prims), 4u,
                v_sb_ref.ptr<float>(), v_means_ref.ptr<float>(), nullptr, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const std::vector<float> h_vsb_ref = v_sb_ref.cpu().to_vector();
            const std::vector<float> h_vm_ref = v_means_ref.cpu().to_vector();

            // Run step 5 with lazy gap = 5 - 1 - 1 = 3, color_decay > 0, chroma_decay > 0.
            constexpr int kStepCount = 5;
            constexpr int kGap = kStepCount - 1 - 1;
            const float bc1_rcp = 1.0f / (1.0f - std::pow(kBeta1, static_cast<float>(kStepCount)));
            const float bc2_sqrt_rcp = 1.0f / std::sqrt(1.0f - std::pow(kBeta2, static_cast<float>(kStepCount)));
            v_means_fused.zero_();
            fast_lfs::optimizer::adam_step_sb_joint_from_color(
                sb_fused.ptr<__half>(), packed.ptr<uint8_t>(), bounds.ptr<float>(), lazy_step.ptr<int32_t>(),
                v_colors.ptr<float>(), dirs.ptr<float>(), v_means_fused.ptr<float>(), 4,
                nullptr, 0, 1.0f, n_prims, sb_lobes, bits, kLr, kBeta1, kBeta2, kEps,
                bc1_rcp, bc2_sqrt_rcp,
                kMinBeta, kMaxBeta, kColorDecay, kChromaDecay, blend_peak.ptr<float>(),
                kStepCount, true, false, nullptr, 0u, nullptr, false);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            const std::vector<float> h_sb_got = sb_fused.cpu().to_vector();
            const std::vector<float> h_vm_got = v_means_fused.cpu().to_vector();

            // 1) Exact v_means parity against unfused launch_spherical_beta_bwd_kernel
            for (size_t i = 0; i < h_vm_ref.size(); ++i) {
                ASSERT_TRUE(std::isfinite(h_vm_got[i])) << "bits=" << bits << " lobes=" << sb_lobes << " i=" << i;
                EXPECT_NEAR(h_vm_got[i], h_vm_ref[i], 1e-5f * std::max(1.0f, std::fabs(h_vm_ref[i])))
                    << "v_means mismatch bits=" << bits << " lobes=" << sb_lobes << " i=" << i;
            }

            // 2) Exact sb_params parity against unfused bwd grad + Adam + lazy catchup + decay reference
            const float gf = static_cast<float>(kGap);
            const float catchup_b1 = std::pow(kBeta1, gf);
            const float catchup_b2 = std::pow(kBeta2, gf);
            const float rho = kBeta1 / std::sqrt(kBeta2);
            const float catchup_geom = rho * (1.0f - std::pow(rho, gf)) / (1.0f - rho);
            const float j_bar = (kGap == 1)
                                    ? 1.0f
                                    : std::fmin(0.5f * static_cast<float>(kGap + 1),
                                                1.0f / std::fmax(1.0f - rho, 1e-6f));
            const float k_eff = std::fmax(1.0f, 1.0f + j_bar);
            const float catchup_bc1_rcp = 1.0f / std::fmax(1.0f - std::pow(kBeta1, k_eff), 1e-12f);
            const float catchup_bc2_sqrt_rcp = 1.0f / std::sqrt(std::fmax(1.0f - std::pow(kBeta2, k_eff), 1e-12f));
            const float step_size = kLr * bc1_rcp;
            const float catchup_step_size = kLr * catchup_bc1_rcp;
            (void)g1g2_to_us;

            std::vector<float> h_sb_exp = h_sb_pre;
            for (int p = 0; p < n_prims; ++p) {
                const size_t b4 = static_cast<size_t>(p / kBlockSize) * 4u;
                const std::array<float, 4> mm = {
                    h_bounds_pre[b4 + 0], h_bounds_pre[b4 + 1],
                    h_bounds_pre[b4 + 2], h_bounds_pre[b4 + 3]};
                const bool visible = (h_bp[static_cast<size_t>(p)] > 0.0f);
                for (int l = 0; l < sb_lobes; ++l) {
                    const int base = p * n_attr + l * 6;
                    std::array<float, 3> lobe_rgb{};
                    for (int comp = 0; comp < 6; ++comp) {
                        const int cell = base + comp;
                        const float comp_step = step_size * comp_lr_mult(comp);
                        const float comp_catchup_step = catchup_step_size * comp_lr_mult(comp);
                        const auto mv = decode_packed(h_packed_pre, cell, bits, mm);
                        float catchup_delta = 0.0f;
                        if (mv.first != 0.0f) {
                            const float denom_c = std::sqrt(mv.second) * catchup_bc2_sqrt_rcp + kEps;
                            catchup_delta = (comp_catchup_step * catchup_geom) * mv.first / denom_c;
                        }
                        float m = mv.first * catchup_b1;
                        float v = mv.second * catchup_b2;
                        const float g = h_vsb_ref[static_cast<size_t>(cell)];
                        m = kBeta1 * m + (1.0f - kBeta1) * g;
                        v = kBeta2 * v + (1.0f - kBeta2) * g * g;
                        float step_delta = 0.0f;
                        if (m != 0.0f) {
                            const float denom = std::sqrt(v) * bc2_sqrt_rcp + kEps;
                            step_delta = comp_step * m / denom;
                        }
                        if (comp < 3) {
                            lobe_rgb[static_cast<size_t>(comp)] = h_sb_pre[static_cast<size_t>(cell)] - catchup_delta - step_delta;
                        } else if (comp < 5) {
                            const float td = catchup_delta + step_delta;
                            float ang = h_sb_pre[static_cast<size_t>(cell)] - td;
                            if (td != 0.0f) {
                                constexpr float kTwoPi = 6.28318530717958647692f;
                                ang -= kTwoPi * std::nearbyint(ang / kTwoPi);
                            }
                            h_sb_exp[static_cast<size_t>(cell)] = ang;
                        } else {
                            h_sb_exp[static_cast<size_t>(cell)] =
                                std::fmin(std::fmax(h_sb_pre[static_cast<size_t>(cell)] - catchup_delta - step_delta, kMinBeta), kMaxBeta);
                        }
                    }
                    if (visible) {
                        const float a0 = softplus(lobe_rgb[0]);
                        const float a1 = softplus(lobe_rgb[1]);
                        const float a2 = softplus(lobe_rgb[2]);
                        const std::array<float, 3> dev = {
                            (2.0f * a0 - a1 - a2) / 3.0f,
                            (2.0f * a1 - a0 - a2) / 3.0f,
                            (2.0f * a2 - a0 - a1) / 3.0f};
                        const float lobe_beta = h_sb_exp[static_cast<size_t>(base + 5)];
                        const float eff_color_decay = kColorDecay * std::exp(-std::fmax(lobe_beta, 0.0f));
                        for (int c = 0; c < 3; ++c) {
                            lobe_rgb[static_cast<size_t>(c)] -=
                                (eff_color_decay + kChromaDecay * dev[static_cast<size_t>(c)]) *
                                softplus_deriv(lobe_rgb[static_cast<size_t>(c)]);
                        }
                    }
                    for (int c = 0; c < 3; ++c) {
                        h_sb_exp[static_cast<size_t>(base + c)] =
                            std::fmin(std::fmax(lobe_rgb[static_cast<size_t>(c)], kMinRawRgb), kMaxRawRgb);
                    }
                }
            }

            for (size_t i = 0; i < h_sb_exp.size(); ++i) {
                ASSERT_TRUE(std::isfinite(h_sb_got[i])) << "bits=" << bits << " lobes=" << sb_lobes << " i=" << i;
                const float tol = std::max(5e-4f, 1.5e-3f * std::fabs(h_sb_exp[i]));
                EXPECT_NEAR(h_sb_got[i], h_sb_exp[i], tol)
                    << "sb_params mismatch bits=" << bits << " lobes=" << sb_lobes << " i=" << i;
            }
        }
    }
}

TEST(SphericalBetaTest, CompactAoSGeometryGradMatchesDenseAndAllocatesZeroDenseGrads) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int kW = 64;
    constexpr int kH = 64;
    constexpr size_t kN = 128;
    constexpr int kSbLobes = 2;

    const Tensor R = Tensor::eye(3, Device::CPU);
    const Tensor T = Tensor::zeros({3}, Device::CPU);
    Camera cam(
        R, T, 64.0f, 64.0f, 32.0f, 32.0f,
        Tensor(), Tensor(), geosun::splat::core::CameraModelType::PINHOLE,
        "cam0", "", "", kW, kH, 0);

    auto make_splats = [&]() {
        std::vector<float> means_h(kN * 3);
        std::vector<float> sh0_h(kN * 3);
        std::vector<float> scale_h(kN * 3);
        std::vector<float> rot_h(kN * 4);
        std::vector<float> opac_h(kN);
        std::vector<float> sb_h(kN * kSbLobes * 6);
        for (size_t i = 0; i < kN; ++i) {
            const float fi = static_cast<float>(i);
            means_h[i * 3 + 0] = -0.8f + 1.6f * (static_cast<float>(i % 16) / 15.0f);
            means_h[i * 3 + 1] = -0.8f + 1.6f * (static_cast<float>(i / 16) / 7.0f);
            means_h[i * 3 + 2] = 2.5f + 0.05f * static_cast<float>(i % 7);
            sh0_h[i * 3 + 0] = 0.2f * std::sin(fi * 0.3f);
            sh0_h[i * 3 + 1] = 0.2f * std::cos(fi * 0.2f);
            sh0_h[i * 3 + 2] = 0.1f * std::sin(fi * 0.5f);
            scale_h[i * 3 + 0] = -2.2f;
            scale_h[i * 3 + 1] = -2.3f;
            scale_h[i * 3 + 2] = -2.5f;
            rot_h[i * 4 + 0] = 1.0f;
            rot_h[i * 4 + 1] = 0.0f;
            rot_h[i * 4 + 2] = 0.0f;
            rot_h[i * 4 + 3] = 0.0f;
            opac_h[i] = 0.6f;
            for (int l = 0; l < kSbLobes; ++l) {
                const size_t base = (i * kSbLobes + static_cast<size_t>(l)) * 6u;
                sb_h[base + 0] = 0.15f;
                sb_h[base + 1] = 0.10f;
                sb_h[base + 2] = 0.05f;
                sb_h[base + 3] = 0.5f + 0.3f * static_cast<float>(l);
                sb_h[base + 4] = 0.4f - 0.2f * static_cast<float>(l);
                sb_h[base + 5] = 0.5f;
            }
        }
        SplatData s(
            0,
            Tensor::from_vector(means_h, {kN, 3}, Device::CUDA),
            Tensor::from_vector(sh0_h, {kN, 1, 3}, Device::CUDA),
            Tensor::empty({kN, 0, 3}, Device::CUDA),
            Tensor::from_vector(scale_h, {kN, 3}, Device::CUDA),
            Tensor::from_vector(rot_h, {kN, 4}, Device::CUDA),
            Tensor::from_vector(opac_h, {kN, 1}, Device::CUDA),
            1.0f);
        s.init_spherical_beta(kSbLobes);
        s.set_sb_params(Tensor::from_vector(sb_h, {kN, static_cast<size_t>(kSbLobes * 6)}, Device::CUDA), kSbLobes);
        s._densification_info = Tensor::zeros({4, kN}, Device::CUDA);
        return s;
    };

    SplatData splat_compact = make_splats();
    SplatData splat_dense = make_splats();

    AdamConfig cfg;
    cfg.lr = 0.005f;
    AdamOptimizer opt_compact(splat_compact, cfg);
    AdamOptimizer opt_dense(splat_dense, cfg);
    opt_compact.allocate_gradients();
    opt_dense.allocate_gradients();
    opt_compact.set_sb_constraints(1, 0.0f, 0.0f, 0.0f);
    opt_dense.set_sb_constraints(1, 0.0f, 0.0f, 0.0f);

    Tensor bg = Tensor::zeros({3}, Device::CUDA);
    Tensor grad_img = Tensor::full({3, kH, kW}, 0.01f, Device::CUDA);
    Tensor grad_alpha = Tensor::zeros({1, kH, kW}, Device::CUDA);
    Tensor pixel_err = Tensor::full({kH, kW}, 0.1f, Device::CUDA);

    for (int iter = 1; iter <= 3; ++iter) {
        Tensor bp_compact = Tensor::zeros({kN}, Device::CUDA);
        Tensor bp_dense = Tensor::zeros({kN}, Device::CUDA);
        splat_compact._densification_info.zero_();
        splat_dense._densification_info.zero_();

        // Compact AoS geometry gradient path (zero persistent dense geometry grads)
        opt_compact.set_gut_sh0_fusion(true);
        auto fwd_c = gsplat_rasterize_forward(
            cam, splat_compact, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N,
            /*use_gut=*/true, {}, {}, nullptr, 8u, /*enable_sb=*/true);
        ASSERT_TRUE(fwd_c.has_value()) << fwd_c.error();
        auto& [out_c, ctx_c] = *fwd_c;
        (void)out_c;
        gsplat_rasterize_backward(
            ctx_c, grad_img, grad_alpha, splat_compact, opt_compact,
            pixel_err, {}, {}, {}, {}, 0.0f, {}, bp_compact, {},
            /*fuse_shN_iteration=*/iter, {}, {}, {}, {}, true);
        ASSERT_TRUE(opt_compact.has_compact_geom_grads(kN));
        for (const auto ptype : AdamOptimizer::all_param_types()) {
            const auto* st = opt_compact.get_state(ptype);
            ASSERT_NE(st, nullptr);
            EXPECT_FALSE(st->grad.is_valid()) << "compact path unexpectedly allocated dense grad";
        }
        {
            const auto& cg = opt_compact.compact_geom_grads();
            kernels::launch_gut_visible_opacity_regularization(
                splat_compact.opacity_raw().ptr<float>(),
                splat_compact.densification_rows(kN).weight,
                nullptr,
                cg.aos_base + CompactGeomGradBinding::kOpacityOffset,
                kN, 0.02f, 1.0f / static_cast<float>(kW * kH), cg.stream,
                {}, cg.vis_gids, cg.nnz, CompactGeomGradBinding::kStrideFloats);
        }
        opt_compact.set_gut_regularization({.blend_peak = bp_compact.ptr<float>(), .trust_blend_peak_for_active = true});
        opt_compact.step(iter);
        opt_compact.zero_grad(iter);
        EXPECT_FALSE(opt_compact.has_compact_geom_grads(kN));
        for (const auto ptype : AdamOptimizer::all_param_types()) {
            const auto* st = opt_compact.get_state(ptype);
            ASSERT_NE(st, nullptr);
            EXPECT_FALSE(st->grad.is_valid()) << "dense grad must remain unallocated after compact step";
        }

        // Dense reference path
        opt_dense.set_gut_sh0_fusion(false);
        auto fwd_d = gsplat_rasterize_forward(
            cam, splat_dense, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N,
            /*use_gut=*/true, {}, {}, nullptr, 8u, /*enable_sb=*/true);
        ASSERT_TRUE(fwd_d.has_value()) << fwd_d.error();
        auto& [out_d, ctx_d] = *fwd_d;
        (void)out_d;
        gsplat_rasterize_backward(
            ctx_d, grad_img, grad_alpha, splat_dense, opt_dense,
            pixel_err, {}, {}, {}, {}, 0.0f, {}, bp_dense, {},
            /*fuse_shN_iteration=*/-1, {}, {}, {}, {}, true);
        kernels::launch_gut_visible_opacity_regularization(
            splat_dense.opacity_raw().ptr<float>(),
            splat_dense.densification_rows(kN).weight,
            nullptr,
            opt_dense.get_grad(ParamType::Opacity).ptr<float>(),
            kN, 0.02f, 1.0f / static_cast<float>(kW * kH), getCurrentCUDAStream());
        opt_dense.set_gut_regularization({.blend_peak = bp_dense.ptr<float>(), .trust_blend_peak_for_active = true});
        opt_dense.step(iter);
        opt_dense.zero_grad(iter);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        auto check_close = [&](const Tensor& a, const Tensor& b, const char* label) {
            const auto av = a.cpu().to_vector();
            const auto bv = b.cpu().to_vector();
            ASSERT_EQ(av.size(), bv.size());
            for (size_t i = 0; i < av.size(); ++i) {
                EXPECT_NEAR(av[i], bv[i], 2e-4f) << label << " iter=" << iter << " idx=" << i;
            }
        };
        check_close(splat_compact.means(), splat_dense.means(), "means");
        check_close(splat_compact.rotation_raw(), splat_dense.rotation_raw(), "rotation");
        check_close(splat_compact.scaling_raw(), splat_dense.scaling_raw(), "scaling");
        check_close(splat_compact.opacity_raw(), splat_dense.opacity_raw(), "opacity");
        check_close(splat_compact.sh0(), splat_dense.sh0(), "sh0");
        {
            const auto av = splat_compact.sb_params().cpu().to_vector();
            const auto bv = splat_dense.sb_params().cpu().to_vector();
            ASSERT_EQ(av.size(), bv.size());
            for (size_t i = 0; i < av.size(); ++i) {
                EXPECT_NEAR(av[i], bv[i], 1.5e-3f) << "sb_params iter=" << iter << " idx=" << i;
            }
        }
    }

    // Verify ray-depth coordinate step matches dense when compact AoS geometry grads are active.
    opt_compact.set_ray_depth(Tensor::zeros({kN, 6}, Device::CUDA), 0.01f);
    opt_dense.set_ray_depth(Tensor::zeros({kN, 6}, Device::CUDA), 0.01f);
    {
        Tensor bp_c = Tensor::zeros({kN}, Device::CUDA);
        Tensor bp_d = Tensor::zeros({kN}, Device::CUDA);
        opt_compact.set_gut_sh0_fusion(true);
        auto fwd_c = gsplat_rasterize_forward(
            cam, splat_compact, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N,
            /*use_gut=*/true, {}, {}, nullptr, 8u, /*enable_sb=*/true);
        ASSERT_TRUE(fwd_c.has_value()) << fwd_c.error();
        gsplat_rasterize_backward(
            fwd_c->second, grad_img, grad_alpha, splat_compact, opt_compact,
            pixel_err, {}, {}, {}, {}, 0.0f, {}, bp_c, {},
            /*fuse_shN_iteration=*/4, {}, {}, {}, {}, true);
        ASSERT_TRUE(opt_compact.has_compact_geom_grads(kN));
        opt_compact.set_gut_regularization({.blend_peak = bp_c.ptr<float>(), .trust_blend_peak_for_active = true});
        opt_compact.step(4);
        opt_compact.zero_grad(4);

        opt_dense.set_gut_sh0_fusion(false);
        auto fwd_d = gsplat_rasterize_forward(
            cam, splat_dense, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N,
            /*use_gut=*/true, {}, {}, nullptr, 8u, /*enable_sb=*/true);
        ASSERT_TRUE(fwd_d.has_value()) << fwd_d.error();
        gsplat_rasterize_backward(
            fwd_d->second, grad_img, grad_alpha, splat_dense, opt_dense,
            pixel_err, {}, {}, {}, {}, 0.0f, {}, bp_d, {},
            /*fuse_shN_iteration=*/-1, {}, {}, {}, {}, true);
        opt_dense.set_gut_regularization({.blend_peak = bp_d.ptr<float>(), .trust_blend_peak_for_active = true});
        opt_dense.step(4);
        opt_dense.zero_grad(4);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto mc = splat_compact.means().cpu().to_vector();
        const auto md = splat_dense.means().cpu().to_vector();
        ASSERT_EQ(mc.size(), md.size());
        for (size_t i = 0; i < mc.size(); ++i) {
            EXPECT_NEAR(mc[i], md[i], 2e-4f) << "ray_depth means idx=" << i;
        }
    }

    // Fail loudly if a dense geometry grad is allocated while compact AoS geometry grads are bound.
    {
        Tensor bp_c = Tensor::zeros({kN}, Device::CUDA);
        opt_compact.set_gut_sh0_fusion(true);
        auto fwd_c = gsplat_rasterize_forward(
            cam, splat_compact, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N,
            /*use_gut=*/true, {}, {}, nullptr, 8u, /*enable_sb=*/true);
        ASSERT_TRUE(fwd_c.has_value()) << fwd_c.error();
        gsplat_rasterize_backward(
            fwd_c->second, grad_img, grad_alpha, splat_compact, opt_compact,
            pixel_err, {}, {}, {}, {}, 0.0f, {}, bp_c, {},
            /*fuse_shN_iteration=*/5, {}, {}, {}, {}, true);
        ASSERT_TRUE(opt_compact.has_compact_geom_grads(kN));
        (void)opt_compact.get_grad(ParamType::Opacity);
        EXPECT_THROW(opt_compact.step(5), std::logic_error);
        opt_compact.clear_compact_geom_grads();
        opt_compact.release_grad(ParamType::Opacity);
    }
}

TEST(SphericalBetaTest, Fp16StochasticRoundingSubUlpAccumulationAngleWrapAndCheckpointCompat) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;

    // 1) Unbiased stochastic rounding: 256 identical splats take 50 tiny steps of size 2e-4
    // (0.2x FP16 ULP at 1.0 where ULP=9.77e-4). Round-to-nearest stalls completely at 1.0,
    // whereas SR advances the population mean accurately by 50 * 2e-4 = 0.01.
    constexpr int kN = 256;
    constexpr int kSteps = 50;
    constexpr float kSubUlpLr = 2.0e-4f;
    std::vector<float> init_h(static_cast<size_t>(kN) * 6u, 0.0f);
    for (int i = 0; i < kN; ++i) {
        init_h[static_cast<size_t>(i) * 6u + 0u] = 1.0f;  // r_raw at 1.0 (ULP = 9.77e-4)
        init_h[static_cast<size_t>(i) * 6u + 1u] = 0.5f;
        init_h[static_cast<size_t>(i) * 6u + 2u] = 0.5f;
        init_h[static_cast<size_t>(i) * 6u + 3u] = 3.13f; // theta near +pi to verify angle wrapping
        init_h[static_cast<size_t>(i) * 6u + 4u] = -3.13f;
        init_h[static_cast<size_t>(i) * 6u + 5u] = 1.5f;
    }
    Tensor sb_sr = Tensor::from_vector(init_h, {kN, 6}, Device::CUDA).to(DataType::Float16);
    Tensor sb_rn = Tensor::from_vector(init_h, {kN, 6}, Device::CUDA).to(DataType::Float16);
    Tensor packed_sr = Tensor::zeros({kN, 12}, Device::CUDA, DataType::UInt8);
    Tensor packed_rn = Tensor::zeros({kN, 12}, Device::CUDA, DataType::UInt8);
    Tensor bounds_sr = Tensor::zeros({(kN + 31) / 32, 4}, Device::CUDA);
    Tensor bounds_rn = Tensor::zeros({(kN + 31) / 32, 4}, Device::CUDA);
    Tensor grad = Tensor::zeros({kN, 6}, Device::CUDA);
    // Negative gradient on r_raw (+step) and theta (+5x step across +pi wrap boundary).
    grad.slice(1, 0, 1).fill_(-1.0f);
    grad.slice(1, 3, 4).fill_(-1.0f);
    grad.slice(1, 4, 5).fill_(1.0f);

    for (int step = 1; step <= kSteps; ++step) {
        const float bc1_rcp = 1.0f / (1.0f - std::pow(0.9f, static_cast<float>(step)));
        const float bc2_sqrt_rcp = 1.0f / std::sqrt(1.0f - std::pow(0.999f, static_cast<float>(step)));
        fast_lfs::optimizer::adam_step_joint_contiguous_fp16_raw(
            sb_sr.ptr<__half>(), packed_sr.ptr<uint8_t>(), bounds_sr.ptr<float>(),
            grad.ptr<float>(), nullptr, 0, 1.0f, kN, 6, 8,
            kSubUlpLr, 0.9f, 0.999f, 1e-15f, bc1_rcp, bc2_sqrt_rcp,
            nullptr, static_cast<uint32_t>(step), true);
        fast_lfs::optimizer::adam_step_joint_contiguous_fp16_raw(
            sb_rn.ptr<__half>(), packed_rn.ptr<uint8_t>(), bounds_rn.ptr<float>(),
            grad.ptr<float>(), nullptr, 0, 1.0f, kN, 6, 8,
            kSubUlpLr, 0.9f, 0.999f, 1e-15f, bc1_rcp, bc2_sqrt_rcp,
            nullptr, 0u, true);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto got_sr = sb_sr.cpu().to_vector();
    const auto got_rn = sb_rn.cpu().to_vector();
    double mean_r_sr = 0.0;
    double mean_r_rn = 0.0;
    for (int i = 0; i < kN; ++i) {
        mean_r_sr += got_sr[static_cast<size_t>(i) * 6u + 0u];
        mean_r_rn += got_rn[static_cast<size_t>(i) * 6u + 0u];
        // Wrapped angles stay strictly inside [-pi, pi].
        EXPECT_LE(std::fabs(got_sr[static_cast<size_t>(i) * 6u + 3u]), 3.15f);
        EXPECT_LE(std::fabs(got_sr[static_cast<size_t>(i) * 6u + 4u]), 3.15f);
    }
    mean_r_sr /= kN;
    mean_r_rn /= kN;
    // RN stalls at 1.0000; SR reaches ~1.0100 within Monte Carlo SE (~0.0004).
    EXPECT_NEAR(mean_r_rn, 1.0, 1e-4);
    EXPECT_NEAR(mean_r_sr, 1.0 + kSteps * kSubUlpLr, 2.5e-3);

    // 2) SplatData FP16 checkpoint serialize/deserialize + skip_serialized round-trip.
    SplatData s(
        0,
        Tensor::zeros({16, 3}, Device::CUDA),
        Tensor::zeros({16, 1, 3}, Device::CUDA),
        Tensor::empty({16, 0, 3}, Device::CUDA),
        Tensor::full({16, 3}, -2.0f, Device::CUDA),
        Tensor::full({16, 4}, 1.0f, Device::CUDA),
        Tensor::zeros({16, 1}, Device::CUDA),
        1.0f);
    s.init_spherical_beta(2, 1.0f);
    ASSERT_EQ(s.sb_params().dtype(), DataType::Float16);
    EXPECT_EQ(s.sb_params().bytes(), 16u * 12u * 2u);

    std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
    s.serialize(ss);
    const auto end_pos = ss.tellp();
    ss.seekg(0);
    SplatData::skip_serialized(ss);
    EXPECT_EQ(ss.tellg(), end_pos);

    ss.clear();
    ss.seekg(0);
    SplatData loaded;
    loaded.deserialize(ss);
    ASSERT_TRUE(loaded.has_spherical_beta());
    EXPECT_EQ(loaded.get_sb_lobes(), 2);
    EXPECT_EQ(loaded.sb_params().dtype(), DataType::Float16);
    const auto orig_v = s.sb_params().cpu().to_vector();
    const auto load_v = loaded.sb_params().cpu().to_vector();
    ASSERT_EQ(orig_v.size(), load_v.size());
    for (size_t i = 0; i < orig_v.size(); ++i) {
        EXPECT_FLOAT_EQ(load_v[i], orig_v[i]);
    }

    // 3) Legacy Float32 SplatData::deserialize & set_sb_params(Float32) compatibility.
    {
        std::vector<float> legacy_sb_vals(16u * 12u, 0.0f);
        for (size_t i = 0; i < legacy_sb_vals.size(); ++i) {
            legacy_sb_vals[i] = -0.5f + 0.01f * static_cast<float>(i % 100u);
        }
        const Tensor legacy_sb_f32_cpu = Tensor::from_vector(legacy_sb_vals, {16, 12}, Device::CPU);
        const Tensor legacy_sb_f32_gpu = legacy_sb_f32_cpu.to(Device::CUDA);

        // set_sb_params must accept legacy Float32 and store Float16 on CUDA.
        SplatData s_set(
            0,
            Tensor::zeros({16, 3}, Device::CUDA),
            Tensor::zeros({16, 1, 3}, Device::CUDA),
            Tensor::empty({16, 0, 3}, Device::CUDA),
            Tensor::full({16, 3}, -2.0f, Device::CUDA),
            Tensor::full({16, 4}, 1.0f, Device::CUDA),
            Tensor::zeros({16, 1}, Device::CUDA),
            1.0f);
        s_set.set_sb_params(legacy_sb_f32_gpu, 2);
        EXPECT_EQ(s_set.sb_params().dtype(), DataType::Float16);
        EXPECT_EQ(s_set.sb_params().device(), Device::CUDA);
        const auto set_v = s_set.sb_params().cpu().to_vector();
        ASSERT_EQ(set_v.size(), legacy_sb_vals.size());
        for (size_t i = 0; i < legacy_sb_vals.size(); ++i) {
            EXPECT_NEAR(set_v[i], legacy_sb_vals[i], 1e-3f);
        }

        // Authentic legacy v5 SplatData binary stream with Float32 sb_params tensor.
        std::stringstream legacy_ss(std::ios::in | std::ios::out | std::ios::binary);
        const uint32_t magic = 0x4C465350u;
        const uint32_t version = 5u;
        const int32_t active_sh = 0;
        const int32_t max_sh = 0;
        const float scene_scale = 1.0f;
        const uint8_t has_deleted = 0;
        const uint8_t has_densification = 0;
        const uint8_t has_frozen = 0;
        const int32_t sb_lobes = 2;
        legacy_ss.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        legacy_ss.write(reinterpret_cast<const char*>(&version), sizeof(version));
        legacy_ss.write(reinterpret_cast<const char*>(&active_sh), sizeof(active_sh));
        legacy_ss.write(reinterpret_cast<const char*>(&max_sh), sizeof(max_sh));
        legacy_ss.write(reinterpret_cast<const char*>(&scene_scale), sizeof(scene_scale));
        legacy_ss << Tensor::zeros({16, 3}, Device::CPU)
                  << Tensor::zeros({16, 1, 3}, Device::CPU)
                  << Tensor::full({16, 3}, -2.0f, Device::CPU)
                  << Tensor::full({16, 4}, 1.0f, Device::CPU)
                  << Tensor::zeros({16, 1}, Device::CPU);
        legacy_ss.write(reinterpret_cast<const char*>(&has_deleted), sizeof(has_deleted));
        legacy_ss.write(reinterpret_cast<const char*>(&has_densification), sizeof(has_densification));
        legacy_ss.write(reinterpret_cast<const char*>(&has_frozen), sizeof(has_frozen));
        legacy_ss.write(reinterpret_cast<const char*>(&sb_lobes), sizeof(sb_lobes));
        legacy_ss << legacy_sb_f32_cpu;

        legacy_ss.seekg(0);
        SplatData legacy_loaded;
        ASSERT_NO_THROW(legacy_loaded.deserialize(legacy_ss));
        ASSERT_TRUE(legacy_loaded.has_spherical_beta());
        EXPECT_EQ(legacy_loaded.get_sb_lobes(), 2);
        EXPECT_EQ(legacy_loaded.sb_params().dtype(), DataType::Float16);
        const auto leg_v = legacy_loaded.sb_params().cpu().to_vector();
        ASSERT_EQ(leg_v.size(), legacy_sb_vals.size());
        for (size_t i = 0; i < legacy_sb_vals.size(); ++i) {
            EXPECT_NEAR(leg_v[i], legacy_sb_vals[i], 1e-3f);
        }
    }

    // 4) Non-fused launch_gut_sb_post_step sub-ULP decay with stochastic rounding vs RN stall.
    {
        constexpr size_t kPostN = 256;
        std::vector<float> post_init(kPostN * 6u, 0.0f);
        for (size_t i = 0; i < kPostN; ++i) {
            post_init[i * 6u + 0u] = 0.8f; // ULP at 0.8 is 4.88e-4; step decay ~1e-4 is < 0.25 ULP
            post_init[i * 6u + 1u] = 0.8f;
            post_init[i * 6u + 2u] = 0.8f;
            post_init[i * 6u + 5u] = 0.0f; // exp(-0) = 1
        }
        Tensor post_sr = Tensor::from_vector(post_init, {kPostN, 6}, Device::CUDA).to(DataType::Float16);
        Tensor post_rn = Tensor::from_vector(post_init, {kPostN, 6}, Device::CUDA).to(DataType::Float16);
        constexpr float kTinyDecay = 1.0e-4f;
        for (uint32_t st = 1u; st <= 60u; ++st) {
            geosun::splat::training::kernels::launch_gut_sb_post_step(
                post_sr.ptr<__half>(), kPostN, 1, 0.0f, 4.0f, kTinyDecay, 0.0f,
                nullptr, nullptr, nullptr, 0, 1.0f, st);
            geosun::splat::training::kernels::launch_gut_sb_post_step(
                post_rn.ptr<__half>(), kPostN, 1, 0.0f, 4.0f, kTinyDecay, 0.0f,
                nullptr, nullptr, nullptr, 0, 1.0f, 0u);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto sr_v = post_sr.cpu().to_vector();
        const auto rn_v = post_rn.cpu().to_vector();
        double mean_sr = 0.0;
        double mean_rn = 0.0;
        for (size_t i = 0; i < kPostN; ++i) {
            mean_sr += sr_v[i * 6u + 0u];
            mean_rn += rn_v[i * 6u + 0u];
        }
        mean_sr /= static_cast<double>(kPostN);
        mean_rn /= static_cast<double>(kPostN);
        EXPECT_NEAR(mean_rn, 0.8, 5e-4);               // RN stalls completely
        EXPECT_NEAR(mean_sr, 0.8 - 60.0 * kTinyDecay, 2.0e-3); // SR tracks unbiased decay
    }

    // 5) Fast CUDA Float16 has_nan() / has_inf() across scalar and vectorized+tail paths.
    for (const size_t len : {size_t{17}, size_t{2051}}) {
        std::vector<float> vals(len, 1.0f);
        vals[0] = 65504.0f;
        vals[len - 1] = -65504.0f;
        Tensor t_ok = Tensor::from_vector(vals, {len}, Device::CUDA).to(DataType::Float16);
        EXPECT_FALSE(t_ok.has_nan());
        EXPECT_FALSE(t_ok.has_inf());

        auto vals_nan = vals;
        vals_nan[len - 1] = std::numeric_limits<float>::quiet_NaN();
        Tensor t_nan = Tensor::from_vector(vals_nan, {len}, Device::CUDA).to(DataType::Float16);
        EXPECT_TRUE(t_nan.has_nan());
        EXPECT_FALSE(t_nan.has_inf());

        auto vals_inf = vals;
        vals_inf[len - 1] = -std::numeric_limits<float>::infinity();
        Tensor t_inf = Tensor::from_vector(vals_inf, {len}, Device::CUDA).to(DataType::Float16);
        EXPECT_FALSE(t_inf.has_nan());
        EXPECT_TRUE(t_inf.has_inf());
    }
}


