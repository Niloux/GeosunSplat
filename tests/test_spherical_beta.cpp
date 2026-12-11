/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "lfs/kernels/gut_regularization.cuh"
#include "optimizer/cuda/include/adam_api.h"
#include "rasterization/gsplat/SphericalBeta.h"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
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
    using namespace lfs::core;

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
    EXPECT_FLOAT_EQ(mrnf.sb_min_beta, 0.25f);
    EXPECT_FLOAT_EQ(mrnf.sb_color_reg, 0.15f);
    EXPECT_FLOAT_EQ(mrnf.sb_chroma_reg, 0.6f);
    EXPECT_EQ(mrnf.exposure_correction_grid_start_iter, 200);
}

TEST(SphericalBetaTest, ForwardClampsNegativeShBeforeAddingSb) {
    using namespace lfs::core;

    const Tensor dirs = Tensor::from_vector(
        {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {2, 3}, Device::CUDA);
    const Tensor sb_params = Tensor::from_vector(
        {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
         0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
        {2, 6}, Device::CUDA);
    Tensor colors = Tensor::from_vector(
        {-0.4f, -0.1f, 0.2f, -0.5f, 0.3f, -0.2f}, {2, 3}, Device::CUDA);

    gsplat_lfs::launch_spherical_beta_add_fwd_kernel(
        dirs.ptr<float>(), sb_params.ptr<float>(), nullptr, 1u, 1u, 2u, 3u, colors.ptr<float>());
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
    using namespace lfs::core;

    Tensor sb = Tensor::from_vector(
        {-2.0f, 3.0f, 0.5f, 0.5f, 0.5f, 0.0f,
         0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.0f,
         0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 3.0f},
        {3, 6}, Device::CUDA);

    lfs::training::kernels::launch_gut_sb_post_step(
        sb.ptr<float>(), 3u, 1, 0.0f, 4.0f, 0.1f, 0.0f, nullptr, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const Tensor sb_cpu = sb.cpu().contiguous();
    const float* p = sb_cpu.ptr<float>();

    // Row 0: clamped to [-0.75, 1.25] after decay
    EXPECT_NEAR(p[0], -0.75f, 1e-6f);
    EXPECT_NEAR(p[1], 1.25f, 1e-6f);

    // Row 1 (broad, beta=0) vs Row 2 (sharp, beta=3): broad decays much more than sharp
    const float broad_decay = 0.5f - p[6];
    const float sharp_decay = 0.5f - p[12];
    EXPECT_GT(broad_decay, 0.05f);
    EXPECT_GT(sharp_decay, 0.0f);
    EXPECT_NEAR(sharp_decay / broad_decay, std::exp(-3.0f), 1e-4f);
}

TEST(SphericalBetaTest, FusedSbJointWidthDecayCapAndComponentLrMultipliers) {
    using namespace lfs::core;

    // Part A: Width-weighted decay & [-0.75, 1.25] cap with zero gradients
    {
        Tensor sb = Tensor::from_vector(
            {-2.0f, 3.0f, 0.5f, 0.5f, 0.5f, 0.0f,
             0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.0f,
             0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 3.0f},
            {3, 6}, Device::CUDA);
        Tensor packed = Tensor::zeros({3, 12}, Device::CUDA, DataType::UInt8);
        Tensor bounds = Tensor::zeros({1, 4}, Device::CUDA);
        Tensor v_colors = Tensor::zeros({3, 3}, Device::CUDA);
        Tensor dirs = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f}, {3, 3}, Device::CUDA);

        fast_lfs::optimizer::adam_step_sb_joint_from_color(
            sb.ptr<float>(), packed.ptr<uint8_t>(), bounds.ptr<float>(), nullptr,
            v_colors.ptr<float>(), dirs.ptr<float>(), nullptr, 3,
            nullptr, 0, 0.0f, nullptr, 0, 1.0f,
            3, 1, 8, 0.0025f, 0.9f, 0.999f, 1e-15f,
            1.0f / (1.0f - 0.9f), 1.0f / std::sqrt(1.0f - 0.999f),
            0.0f, 4.0f, 0.1f, 0.0f, nullptr, 1, false, false, nullptr, 0u, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const Tensor sb_cpu = sb.cpu().contiguous();
        const float* p = sb_cpu.ptr<float>();
        EXPECT_NEAR(p[0], -0.75f, 1e-6f);
        EXPECT_NEAR(p[1], 1.25f, 1e-6f);
        const float broad_decay = 0.5f - p[6];
        const float sharp_decay = 0.5f - p[12];
        EXPECT_GT(broad_decay, 0.05f);
        EXPECT_NEAR(sharp_decay / broad_decay, std::exp(-3.0f), 1e-4f);
    }

    // Part B: Per-component Adam step multipliers (rgb 1x, theta/phi 5x, beta 2x)
    {
        const std::vector<float> init = {0.0f, 0.0f, 0.0f, 1.0f, 0.5f, 0.5f};
        Tensor sb = Tensor::from_vector(init, {1, 6}, Device::CUDA);
        Tensor packed = Tensor::zeros({1, 12}, Device::CUDA, DataType::UInt8);
        Tensor bounds = Tensor::zeros({1, 4}, Device::CUDA);
        Tensor v_colors = Tensor::from_vector({1.0f, 1.0f, 1.0f}, {1, 3}, Device::CUDA);
        Tensor dirs = Tensor::from_vector({1.0f, 0.0f, 0.0f}, {1, 3}, Device::CUDA);

        constexpr float kLr = 0.0025f;
        constexpr float kBeta1 = 0.9f;
        constexpr float kBeta2 = 0.999f;
        fast_lfs::optimizer::adam_step_sb_joint_from_color(
            sb.ptr<float>(), packed.ptr<uint8_t>(), bounds.ptr<float>(), nullptr,
            v_colors.ptr<float>(), dirs.ptr<float>(), nullptr, 3,
            nullptr, 0, 0.0f, nullptr, 0, 1.0f,
            1, 1, 8, kLr, kBeta1, kBeta2, 1e-15f,
            1.0f / (1.0f - kBeta1), 1.0f / std::sqrt(1.0f - kBeta2),
            -4.0f, 4.0f, 0.0f, 0.0f, nullptr, 1, false, false, nullptr, 0u, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const Tensor sb_cpu = sb.cpu().contiguous();
        const float* p = sb_cpu.ptr<float>();
        EXPECT_NEAR(std::abs(p[0] - init[0]), 1.0f * kLr, 1e-5f);
        EXPECT_NEAR(std::abs(p[1] - init[1]), 1.0f * kLr, 1e-5f);
        EXPECT_NEAR(std::abs(p[2] - init[2]), 1.0f * kLr, 1e-5f);
        EXPECT_NEAR(std::abs(p[3] - init[3]), 5.0f * kLr, 1e-5f);
        EXPECT_NEAR(std::abs(p[4] - init[4]), 5.0f * kLr, 1e-5f);
        EXPECT_NEAR(std::abs(p[5] - init[5]), 2.0f * kLr, 1e-5f);
    }
}

TEST(SphericalBetaTest, BetaAwareChromaDecayAndFusedParity) {
    using namespace lfs::core;

    // Row 0: broad colored lobe (beta = 0.25) -> retains strong chroma pull toward grey.
    // Row 1: sharp colored lobe (beta = 2.50) -> exp(-0.75 * beta) attenuates chroma decay so saturated specular stays.
    const std::vector<float> init = {
        0.9f, -0.2f, -0.2f, 0.5f, 0.5f, 0.25f,
        0.9f, -0.2f, -0.2f, 0.5f, 0.5f, 2.50f};
    Tensor sb_post = Tensor::from_vector(init, {2, 6}, Device::CUDA);
    Tensor sb_fused = Tensor::from_vector(init, {2, 6}, Device::CUDA);
    Tensor packed = Tensor::zeros({2, 12}, Device::CUDA, DataType::UInt8);
    Tensor bounds = Tensor::zeros({1, 4}, Device::CUDA);
    Tensor v_colors = Tensor::zeros({2, 3}, Device::CUDA);
    Tensor dirs = Tensor::from_vector({1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f}, {2, 3}, Device::CUDA);

    constexpr float kColorDecay = 0.0f;
    constexpr float kChromaDecay = 0.12f;
    lfs::training::kernels::launch_gut_sb_post_step(
        sb_post.ptr<float>(), 2u, 1, 0.0f, 4.0f, kColorDecay, kChromaDecay, nullptr, nullptr);
    fast_lfs::optimizer::adam_step_sb_joint_from_color(
        sb_fused.ptr<float>(), packed.ptr<uint8_t>(), bounds.ptr<float>(), nullptr,
        v_colors.ptr<float>(), dirs.ptr<float>(), nullptr, 3,
        nullptr, 0, 0.0f, nullptr, 0, 1.0f,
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
    EXPECT_GT(sharp_drop, 0.0f);
    EXPECT_NEAR(sharp_drop / broad_drop, std::exp(-0.75f * (2.50f - 0.25f)), 1e-4f);
}
