/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "components/bilateral_grid.hpp"
#include "core/tensor.hpp"
#include "tensor_hardening_test_utils.hpp"

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <vector>

namespace {

    using lfs::core::Device;
    using lfs::core::Tensor;
    using lfs::training::BilateralGrid;
    using lfs::training::BilateralGridParameterization;

    class BilateralGridExposureChromaTest : public tensor_hardening::CudaTest {};

    std::vector<float> cpu_copy(const Tensor& tensor) {
        return tensor.cpu().contiguous().to_vector();
    }

    Tensor random_image(const lfs::core::TensorShape& shape, const float seed) {
        std::vector<float> values(shape.elements());
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = 0.15f + 0.7f * std::fmod(seed * 0.173f * static_cast<float>(i + 1), 1.0f);
        }
        return Tensor::from_vector(values, shape, Device::CUDA);
    }

    float max_abs_diff(const Tensor& a, const Tensor& b) {
        const auto da = cpu_copy(a);
        const auto db = cpu_copy(b);
        float max_diff = 0.0f;
        for (size_t i = 0; i < da.size(); ++i) {
            max_diff = std::max(max_diff, std::abs(da[i] - db[i]));
        }
        return max_diff;
    }

    float relative_error(const float analytical, const float numerical) {
        return std::abs(analytical - numerical) /
               std::max({std::abs(analytical), std::abs(numerical), 1e-6f});
    }

    TEST_F(BilateralGridExposureChromaTest, ZeroGridIsIdentityHWC) {
        BilateralGrid grid(1, 2, 2, 2, 10, {}, BilateralGridParameterization::ExposureChroma);
        const auto image = random_image({6, 6, 3}, 1.0f);
        const auto out = grid.apply(image, 0);
        EXPECT_LE(max_abs_diff(out, image), 1e-5f);
    }

    TEST_F(BilateralGridExposureChromaTest, ZeroGridIsIdentityCHW) {
        BilateralGrid grid(1, 2, 2, 2, 10, {}, BilateralGridParameterization::ExposureChroma);
        const auto image = random_image({3, 6, 6}, 2.0f);
        const auto out = grid.apply(image, 0);
        EXPECT_LE(max_abs_diff(out, image), 1e-5f);
    }

    void fill_nonzero_grid(BilateralGrid& grid) {
        auto host = cpu_copy(grid.grids());
        for (size_t i = 0; i < host.size(); ++i) {
            host[i] = 0.15f * std::sin(0.31f * static_cast<float>(i + 1));
        }
        grid.grids().copy_from(Tensor::from_vector(host, grid.grids().shape(), Device::CUDA));
    }

    void check_finite_difference(BilateralGrid& grid, const Tensor& image,
                                 const float rel_tol = 1e-2f, const float abs_tol = 2.5e-3f) {
        const auto output = grid.apply(image, 0);
        const auto grad_output = output * 2.0f;
        grid.zero_grad();
        const auto grad_rgb = grid.backward(image, grad_output, 0);
        const auto grad_grid = cpu_copy(grid.grad_slice());
        const auto rgb_grad = cpu_copy(grad_rgb);
        auto grid_host = cpu_copy(grid.grids());
        auto image_host = cpu_copy(image);
        constexpr float kEps = 1e-3f;

        auto set_grid = [&](const std::vector<float>& values) {
            grid.grids().copy_from(Tensor::from_vector(values, grid.grids().shape(), Device::CUDA));
        };
        auto loss_of = [&](const Tensor& img) {
            const auto out = cpu_copy(grid.apply(img, 0));
            double loss = 0.0;
            for (float v : out)
                loss += static_cast<double>(v) * static_cast<double>(v);
            return static_cast<float>(loss);
        };

        for (size_t i = 0; i < grid_host.size(); ++i) {
            auto plus = grid_host;
            auto minus = grid_host;
            plus[i] += kEps;
            minus[i] -= kEps;
            set_grid(plus);
            const float lp = loss_of(image);
            set_grid(minus);
            const float lm = loss_of(image);
            set_grid(grid_host);
            const float numerical = (lp - lm) / (2.0f * kEps);
            const float abs_diff = std::abs(grad_grid[i] - numerical);
            if (std::max(std::abs(grad_grid[i]), std::abs(numerical)) < 1e-3f && abs_diff < 1e-3f)
                continue;
            EXPECT_TRUE(relative_error(grad_grid[i], numerical) < rel_tol || abs_diff < abs_tol)
                << "grid index " << i << " analytical=" << grad_grid[i]
                << " numerical=" << numerical;
        }

        for (size_t i = 0; i < image_host.size(); ++i) {
            auto plus = image_host;
            auto minus = image_host;
            plus[i] += kEps;
            minus[i] -= kEps;
            const auto img_plus = Tensor::from_vector(plus, image.shape(), Device::CUDA);
            const auto img_minus = Tensor::from_vector(minus, image.shape(), Device::CUDA);
            const float numerical = (loss_of(img_plus) - loss_of(img_minus)) / (2.0f * kEps);
            const float abs_diff = std::abs(rgb_grad[i] - numerical);
            if (std::max(std::abs(rgb_grad[i]), std::abs(numerical)) < 1e-3f && abs_diff < 1e-3f)
                continue;
            EXPECT_TRUE(relative_error(rgb_grad[i], numerical) < rel_tol || abs_diff < abs_tol)
                << "rgb index " << i << " analytical=" << rgb_grad[i]
                << " numerical=" << numerical;
        }
    }

    TEST_F(BilateralGridExposureChromaTest, FiniteDifferenceHWC) {
        BilateralGrid grid(1, 2, 2, 2, 10, {}, BilateralGridParameterization::ExposureChroma);
        fill_nonzero_grid(grid);
        check_finite_difference(grid, random_image({6, 6, 3}, 3.0f));
    }

    TEST_F(BilateralGridExposureChromaTest, FiniteDifferenceCHW) {
        BilateralGrid grid(1, 2, 2, 2, 10, {}, BilateralGridParameterization::ExposureChroma);
        fill_nonzero_grid(grid);
        check_finite_difference(grid, random_image({3, 6, 6}, 4.0f));
    }

    TEST_F(BilateralGridExposureChromaTest, NegativeRadianceStaysDarkAndMatchesFiniteDifference) {
        BilateralGrid grid(1, 2, 2, 2, 10, {}, BilateralGridParameterization::ExposureChroma);
        std::vector<float> rgb(3 * 4 * 4, 0.05f);
        std::fill_n(rgb.begin(), 4 * 4, -0.2f);
        const auto image = Tensor::from_vector(rgb, {3, 4, 4}, Device::CUDA);
        const auto out = cpu_copy(grid.apply(image, 0));
        for (size_t i = 0; i < out.size(); ++i) {
            EXPECT_TRUE(std::isfinite(out[i]));
            EXPECT_NEAR(out[i], i < 16 ? 0.0f : 0.05f, 1e-5f);
        }
        // The grid shares PPISP's color math, but also differentiates its RGB
        // lookup coordinate. Check the complete VJP with spatially varying latents.
        fill_nonzero_grid(grid);
        check_finite_difference(grid, image);
    }

    TEST_F(BilateralGridExposureChromaTest, NegativeNeutralLatentStaysFiniteAndMatchesFD) {
        BilateralGrid grid(1, 2, 2, 2, 10, {}, BilateralGridParameterization::ExposureChroma);
        auto host = cpu_copy(grid.grids());
        const int cells = 2 * 2 * 2;
        for (int cell = 0; cell < cells; ++cell) {
            host[static_cast<size_t>(7 * cells + cell)] = -8.0f;
            host[static_cast<size_t>(8 * cells + cell)] = -8.0f;
        }
        grid.grids().copy_from(Tensor::from_vector(host, grid.grids().shape(), Device::CUDA));

        std::vector<float> rgb(3 * 4 * 4, 1.0f);
        const auto image = Tensor::from_vector(rgb, {3, 4, 4}, Device::CUDA);
        const auto out = grid.apply(image, 0);
        const auto out_host = cpu_copy(out);
        for (float v : out_host) {
            EXPECT_TRUE(std::isfinite(v));
        }
        // No sign-flip inversion of a positive input into large negatives.
        float min_v = out_host[0];
        for (float v : out_host)
            min_v = std::min(min_v, v);
        EXPECT_GT(min_v, -1.0f);

        // Clamp at z<=0 makes the VJP piecewise; float32 FD at the kink is a few
        // parts in 1e-2, so allow a slightly looser floor than the smooth case.
        check_finite_difference(grid, image, 3e-2f, 5e-3f);
    }

    TEST_F(BilateralGridExposureChromaTest, AdaGradMatchesClosedFormUnderSparseImageStepping) {
        BilateralGrid::Config cfg;
        cfg.lr = 0.04;
        cfg.eps = 1e-15;
        cfg.warmup_steps = 500; // ignored in AdaGrad mode
        cfg.use_adagrad = true;

        constexpr int kImages = 200;
        BilateralGrid grid(kImages, 2, 2, 2, 1000, cfg, BilateralGridParameterization::ExposureChroma);
        EXPECT_DOUBLE_EQ(grid.get_lr(), 0.04);

        const auto grad_shape = grid.grad_slice().shape();
        const size_t n_cells = grad_shape.elements();
        const int target_img = 17;
        const int other_img = 42;

        // First update on target_img
        const auto g1 = Tensor::full(grad_shape, 0.25f, Device::CUDA);
        grid.grad_slice().copy_from(g1);
        grid.optimizer_step(target_img);
        grid.zero_grad();
        grid.scheduler_step();
        EXPECT_DOUBLE_EQ(grid.get_lr(), 0.04);

        // Simulate sparse iterations touching other_img (must not decay target_img's AdaGrad accum)
        for (int step = 0; step < 5; ++step) {
            grid.grad_slice().fill_(0.1f);
            grid.optimizer_step(other_img);
            grid.zero_grad();
            grid.scheduler_step();
        }
        EXPECT_DOUBLE_EQ(grid.get_lr(), 0.04);

        // Second update on target_img
        const auto g2 = Tensor::full(grad_shape, 0.5f, Device::CUDA);
        grid.grad_slice().copy_from(g2);
        grid.optimizer_step(target_img);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const float x1 = -0.04f * 0.25f / (std::sqrt(0.25f * 0.25f) + 1e-15f);
        const float a2 = 0.25f * 0.25f + 0.5f * 0.5f;
        const float expected_x2 = x1 - 0.04f * 0.5f / (std::sqrt(a2) + 1e-15f);

        const auto grids_h = cpu_copy(grid.grids());
        const size_t base = static_cast<size_t>(target_img) * n_cells;
        for (size_t i = 0; i < n_cells; ++i) {
            EXPECT_NEAR(grids_h[base + i], expected_x2, 1e-5f) << "cell=" << i;
            EXPECT_FLOAT_EQ(grids_h[i], 0.0f); // untouched image 0 stays identity
        }
    }

    TEST_F(BilateralGridExposureChromaTest, StepImageDoesNotPolluteOtherFramesOrDriftSharedOffset) {
        BilateralGrid::Config cfg;
        cfg.lr = 0.04;
        cfg.eps = 1e-15;
        cfg.warmup_steps = 0;
        cfg.use_adagrad = true;

        constexpr int kImages = 8;
        BilateralGrid grid(kImages, 4, 4, 4, 1000, cfg, BilateralGridParameterization::ExposureChroma);
        const auto probe_img = random_image({8, 8, 3}, 5.0f);

        // Apply repeated non-zero constant image gradients only to frame 0 (mean shifts during optimizer_step,
        // then per-image mean projection subtracts the shift back to 0).
        const auto grad_shape = grid.grad_slice().shape();
        for (int s = 0; s < 5; ++s) {
            grid.grad_slice().copy_from(Tensor::full(grad_shape, 0.35f, Device::CUDA));
            grid.step_image(0, 10.0f);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        EXPECT_LT(grid.max_abs_channel_mean_deviation(), 1e-5f);

        const auto offset = cpu_copy(grid.shared_offset());
        for (size_t c = 0; c < offset.size(); ++c) {
            EXPECT_NEAR(offset[c], 0.0f, 1e-5f) << "channel=" << c;
        }

        const auto out1 = grid.apply(probe_img, 1);
        EXPECT_LT(max_abs_diff(out1, probe_img), 1e-5f);
    }

} // namespace
