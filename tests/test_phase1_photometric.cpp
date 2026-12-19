/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "training/kernels/camera_veiling_glare.cuh"
#include "training/checkpoint.hpp"
#include "training/components/bilateral_grid.hpp"
#include "training/components/camera_veiling_glare.hpp"
#include "training/components/corner_wedges.hpp"
#include "training/dataset.hpp"
#include "training/kernels/densification_kernels.hpp"
#include "training/kernels/depth_distortion_loss.hpp"
#include "training/kernels/depth_loss.hpp"
#include "training/kernels/mrnf_kernels.hpp"
#include "training/optimizer/adam_optimizer.hpp"
#include "training/rasterization/gsplat/Ops.h"
#include "training/rasterization/gsplat_rasterizer.hpp"
#include "training/strategies/mrnf.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <vector>

TEST(Phase1PhotometricTest, BilateralGridDepthGuidanceAndRgbOnlyBackward) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int L = 8;
    constexpr int H = 4;
    constexpr int W = 4;
    constexpr int h = 12;
    constexpr int w = 16;

    BilateralGridConfig cfg;
    cfg.lr = 0.05;
    cfg.per_image_adam = true;
    cfg.charbonnier_tv = true;
    cfg.zero_prior_weight = 0.075f;
    cfg.warmup_steps = 0;

    BilateralGrid grid(1, W, H, L, 100, cfg, BilateralGridParameterization::ExposureChroma);

    // Populate non-uniform exposure + chroma values across slices so guidance matters.
    {
        auto& host_grids = grid.grids();
        auto cpu_g = host_grids.contiguous();
        float* ptr = cpu_g.ptr<float>();
        const size_t spatial = static_cast<size_t>(L) * H * W;
        for (int z = 0; z < L; ++z) {
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const size_t off = (static_cast<size_t>(z) * H + y) * W + x;
                    ptr[0 * spatial + off] = -0.35f * static_cast<float>(z) + 0.05f * static_cast<float>(x);
                    ptr[1 * spatial + off] = 0.04f * static_cast<float>(y - 1);
                    ptr[7 * spatial + off] = -0.03f * static_cast<float>(z - 3);
                }
            }
        }
        host_grids.copy_from(cpu_g);
    }

    std::vector<float> rgb_host(static_cast<size_t>(3 * h * w));
    std::vector<float> grad_host(static_cast<size_t>(3 * h * w));
    std::vector<float> guide_host(static_cast<size_t>(h * w));
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t p = static_cast<size_t>(y) * w + x;
            guide_host[p] = std::clamp((static_cast<float>(x) + 0.37f * static_cast<float>(y)) / static_cast<float>(w + 2), 0.02f, 0.98f);
            rgb_host[0 * h * w + p] = 0.15f + 0.65f * static_cast<float>(x) / static_cast<float>(w);
            rgb_host[1 * h * w + p] = 0.20f + 0.50f * static_cast<float>(y) / static_cast<float>(h);
            rgb_host[2 * h * w + p] = 0.25f + 0.40f * static_cast<float>((x + y) % 5) / 5.0f;
            grad_host[0 * h * w + p] = 0.3f * std::sin(static_cast<float>(p) * 0.17f);
            grad_host[1 * h * w + p] = -0.25f * std::cos(static_cast<float>(p) * 0.23f);
            grad_host[2 * h * w + p] = 0.4f * std::sin(static_cast<float>(p) * 0.31f + 0.5f);
        }
    }

    const Tensor rgb = Tensor::from_vector(rgb_host, {3, static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CUDA);
    const Tensor grad_out = Tensor::from_vector(grad_host, {3, static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CUDA);
    const Tensor guidance = Tensor::from_vector(guide_host, {static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CUDA);

    const Tensor grad_rgb_full = grid.backward(rgb, grad_out, 0, guidance);
    const Tensor grad_grid_analytic = grid.grad_slice().cpu().contiguous();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    // Confirm backward_rgb_only_in_place matches grad_rgb_full and leaves slice_grad_ strictly zero.
    grid.zero_grad();
    Tensor grad_rgb_only = grad_out.clone();
    grid.backward_rgb_only_in_place(rgb, grad_rgb_only, 0, guidance);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const Tensor grad_rgb_full_cpu = grad_rgb_full.cpu().contiguous();
    const Tensor grad_rgb_only_cpu = grad_rgb_only.cpu().contiguous();
    const Tensor zero_slice_cpu = grid.grad_slice().cpu().contiguous();
    for (size_t i = 0; i < grad_rgb_full_cpu.numel(); ++i) {
        EXPECT_NEAR(grad_rgb_only_cpu.ptr<float>()[i], grad_rgb_full_cpu.ptr<float>()[i], 1e-6f);
    }
    for (size_t i = 0; i < zero_slice_cpu.numel(); ++i) {
        EXPECT_FLOAT_EQ(zero_slice_cpu.ptr<float>()[i], 0.0f);
    }

    // Finite-difference check on RGB input (verifies gz_grad == 0 when external guidance is used).
    auto eval_objective = [&](const Tensor& r_in) {
        const Tensor out = grid.apply(r_in, 0, guidance);
        return (out * grad_out).sum().item();
    };
    constexpr float kEps = 1e-3f;
    for (const size_t idx : {size_t{0}, size_t{h * w + 19}, size_t{2 * h * w + 73}}) {
        std::vector<float> plus = rgb_host;
        std::vector<float> minus = rgb_host;
        plus[idx] += kEps;
        minus[idx] -= kEps;
        const float fd = (eval_objective(Tensor::from_vector(plus, {3, static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CUDA)) -
                          eval_objective(Tensor::from_vector(minus, {3, static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CUDA))) /
                         (2.0f * kEps);
        EXPECT_NEAR(grad_rgb_full_cpu.ptr<float>()[idx], fd, 2e-3f);
    }

    // Finite-difference check on grid coefficients.
    const float* g_analytic = grad_grid_analytic.ptr<float>();
    const size_t spatial = static_cast<size_t>(L) * H * W;
    for (const size_t g_idx : {size_t{0 * spatial + (3 * H + 1) * W + 2},
                               size_t{1 * spatial + (4 * H + 2) * W + 1},
                               size_t{7 * spatial + (2 * H + 1) * W + 3}}) {
        Tensor plus_g = grid.grids().clone();
        plus_g.ptr<float>()[g_idx] += kEps;
        Tensor minus_g = grid.grids().clone();
        minus_g.ptr<float>()[g_idx] -= kEps;

        grid.grids().copy_from(plus_g);
        const float fp = eval_objective(rgb);
        grid.grids().copy_from(minus_g);
        const float fm = eval_objective(rgb);
        const float fd = (fp - fm) / (2.0f * kEps);
        EXPECT_NEAR(g_analytic[g_idx], fd, 3e-3f);
    }
}

TEST(Phase1PhotometricTest, BilateralGridCharbonnierTvAndPerImageAdam) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int num_images = 614;
    constexpr int target_uid = 121;
    constexpr int L = 8;
    constexpr int H = 4;
    constexpr int W = 4;

    BilateralGridConfig cfg;
    cfg.lr = 0.45;
    cfg.beta1 = 0.7;
    cfg.beta2 = 0.85;
    cfg.eps = 2e-5;
    cfg.warmup_steps = 0;
    cfg.final_lr_factor = 0.05;
    cfg.per_image_adam = true;
    cfg.charbonnier_tv = true;
    cfg.zero_prior_weight = 0.003f;

    BilateralGrid grid(num_images, W, H, L, 30000, cfg, BilateralGridParameterization::ExposureChroma);

    // 1. Finite-difference check on symmetric C1 gain-space Charbonnier TV + weak zero prior
    // covering both negative and positive EVs across the 0.0 seam.
    {
        auto& host_grids = grid.grids();
        auto cpu_g = host_grids.contiguous();
        float* ptr = cpu_g.ptr<float>();
        const size_t slice_elems = static_cast<size_t>(9) * L * H * W;
        for (size_t i = 0; i < slice_elems; ++i) {
            ptr[i] = 0.35f * std::sin(static_cast<float>(i) * 0.29f);
        }
        const size_t spatial = static_cast<size_t>(L) * H * W;
        const std::vector<float> test_evs = {-4.0f, -1.5f, -0.05f, 0.05f, 1.0f, 2.5f};
        const std::vector<size_t> ev_indices = {
            size_t{0},
            size_t{(1 * H + 1) * W + 1},
            size_t{(2 * H + 2) * W + 2},
            size_t{(3 * H + 1) * W + 3},
            size_t{(4 * H + 2) * W + 1},
            size_t{(5 * H + 1) * W + 2},
        };
        for (size_t k = 0; k < test_evs.size(); ++k) {
            ptr[ev_indices[k]] = test_evs[k];
        }
        host_grids.copy_from(cpu_g);

        constexpr float kTvWeight = 10.0f;
        grid.zero_grad();
        grid.tv_backward(kTvWeight, 0);
        const Tensor tv_grad_cpu = grid.grad_slice().cpu().contiguous();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        constexpr float kEps = 1e-3f;
        std::vector<size_t> check_indices = ev_indices;
        check_indices.push_back(1 * spatial + (2 * H + 1) * W + 2);
        check_indices.push_back(4 * spatial + 15);
        for (const size_t idx : check_indices) {
            Tensor base = grid.grids().clone();
            Tensor plus = base.clone();
            plus.ptr<float>()[idx] += kEps;
            grid.grids().copy_from(plus);
            const float lp = grid.tv_loss_gpu(0).item() * kTvWeight;

            Tensor minus = base.clone();
            minus.ptr<float>()[idx] -= kEps;
            grid.grids().copy_from(minus);
            const float lm = grid.tv_loss_gpu(0).item() * kTvWeight;
            grid.grids().copy_from(base);

            const float fd = (lp - lm) / (2.0f * kEps);
            EXPECT_NEAR(tv_grad_cpu.ptr<float>()[idx], fd, 1e-3f) << "idx=" << idx;
        }

        // Verify C1 derivative continuity across 0.0 for an isolated nonzero ev perturbation.
        Tensor zero_g = Tensor::zeros(grid.grids().shape(), Device::CPU);
        auto check_zero_slope = [&](const float ev) {
            Tensor g = zero_g.clone();
            g.ptr<float>()[spatial / 2] = ev;
            grid.grids().copy_from(g);
            grid.zero_grad();
            grid.tv_backward(kTvWeight, 0);
            const float grad_val = grid.grad_slice().cpu().contiguous().ptr<float>()[spatial / 2];
            return grad_val;
        };
        const float slope_neg = check_zero_slope(-1e-4f);
        const float slope_pos = check_zero_slope(1e-4f);
        EXPECT_NEAR(slope_pos, -slope_neg, 5e-4f);

        // Reset slice 0 back to zero for the optimizer test.
        grid.grids().copy_from(zero_g);
        grid.zero_grad();
    }

    // 2. Simulate 15 visits to uid=121 out of 614 images with a dark far region (z=1.0) and lit near region (z=0.0).
    constexpr int h = 16;
    constexpr int w = 16;
    std::vector<float> render_host(static_cast<size_t>(3 * h * w), 0.5f);
    std::vector<float> gt_host(static_cast<size_t>(3 * h * w), 0.5f);
    std::vector<float> guide_host(static_cast<size_t>(h * w), 0.0f);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t p = static_cast<size_t>(y) * w + x;
            if (x >= w / 2) {
                guide_host[p] = 1.0f;
                gt_host[0 * h * w + p] = 0.01f;
                gt_host[1 * h * w + p] = 0.01f;
                gt_host[2 * h * w + p] = 0.01f;
            }
        }
    }
    const Tensor render = Tensor::from_vector(render_host, {3, static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CUDA);
    const Tensor gt = Tensor::from_vector(gt_host, {3, static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CUDA);
    const Tensor guidance = Tensor::from_vector(guide_host, {static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CUDA);

    for (int visit = 0; visit < 15; ++visit) {
        const Tensor corr = grid.apply(render, target_uid, guidance);
        const Tensor diff = corr - gt;
        const float inv_n = 1.0f / static_cast<float>(3 * h * w);
        const Tensor grad_out = diff.sign() * inv_n;
        grid.backward(render, grad_out, target_uid, guidance);
        grid.step_image(target_uid, 10.0f);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    // Shared offset must remain strictly zero under Charbonnier ExposureChroma.
    const Tensor shared_cpu = grid.shared_offset().cpu().contiguous();
    for (size_t c = 0; c < shared_cpu.numel(); ++c) {
        EXPECT_FLOAT_EQ(shared_cpu.ptr<float>()[c], 0.0f);
    }

    {
        const Tensor grids_cpu = grid.grids().contiguous();
        const float* g_ptr = grids_cpu.ptr<float>();
        const size_t slice_elems = static_cast<size_t>(9) * L * H * W;
        const float* uid_slice = g_ptr + static_cast<size_t>(target_uid) * slice_elems;
        const float far_ev = uid_slice[((L - 1) * H + (H / 2)) * W + (W - 1)];
        const float near_ev = uid_slice[(0 * H + (H / 2)) * W + 0];
        EXPECT_LT(far_ev, -4.2f);
        EXPECT_NEAR(near_ev, 0.0f, 0.25f);
    }

    for (int visit = 15; visit < 25; ++visit) {
        const Tensor corr = grid.apply(render, target_uid, guidance);
        const Tensor diff = corr - gt;
        const float inv_n = 1.0f / static_cast<float>(3 * h * w);
        const Tensor grad_out = diff.sign() * inv_n;
        grid.backward(render, grad_out, target_uid, guidance);
        grid.step_image(target_uid, 10.0f);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const Tensor grids_cpu = grid.grids().contiguous();
    const float* g_ptr = grids_cpu.ptr<float>();
    const size_t slice_elems = static_cast<size_t>(9) * L * H * W;
    const float* uid_slice = g_ptr + static_cast<size_t>(target_uid) * slice_elems;
    const float far_ev_25 = uid_slice[((L - 1) * H + (H / 2)) * W + (W - 1)];
    const float near_ev_25 = uid_slice[(0 * H + (H / 2)) * W + 0];
    EXPECT_LT(far_ev_25, -5.2f);
    EXPECT_NEAR(near_ev_25, 0.0f, 0.25f);

    // 3. Serialize / deserialize round-trip preserves v4 config and image_steps_.
    std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
    grid.serialize(ss);
    ss.seekg(0);
    BilateralGrid restored(1, 2, 2, 2, 10, {}, BilateralGridParameterization::ExposureChroma);
    restored.deserialize(ss);
    EXPECT_TRUE(restored.get_config().per_image_adam);
    EXPECT_TRUE(restored.get_config().charbonnier_tv);
    EXPECT_FLOAT_EQ(restored.get_config().zero_prior_weight, 0.003f);
    const Tensor restored_shared = restored.shared_offset().cpu().contiguous();
    EXPECT_FLOAT_EQ(restored_shared.ptr<float>()[0], 0.0f);
}

TEST(Phase1PhotometricTest, MrnfCameraFreeSpaceEnvelope) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    // 8 corridor cameras along x=0..7m, plus 2 cameras on opposite sides of a blocking wall at x=21m.
    std::vector<std::shared_ptr<Camera>> cams;
    auto add_cam = [&](const float x, const float y, const float z, const int uid) {
        auto t = Tensor::from_vector({-x, -y, -z}, {3}, Device::CPU);
        cams.push_back(std::make_shared<Camera>(
            Tensor::eye(3, Device::CPU),
            t,
            100.0f, 100.0f, 50.0f, 50.0f,
            Tensor{}, Tensor{},
            geosun::splat::core::CameraModelType::PINHOLE,
            "cam_" + std::to_string(uid) + ".png",
            std::filesystem::path{"cam_" + std::to_string(uid) + ".png"},
            std::filesystem::path{},
            100, 100, uid, 0));
    };
    for (int i = 0; i < 8; ++i) {
        add_cam(static_cast<float>(i), 0.0f, 0.0f, i);
    }
    add_cam(20.0f, 0.0f, 0.0f, 8);
    add_cam(21.0f, 0.0f, 0.0f, 9);
    auto dataset = std::make_shared<CameraDataset>(
        std::move(cams), DatasetConfig{}, CameraDataset::Split::ALL);

    // Build initial scene splats (no corridor floaters yet — floaters spawn during training):
    // - 200 wall points around the corridor at |y|=1.0 or |z|=1.0
    // - 25 blocking wall points at x=20.5, |y|<=0.3, |z|<=0.3 between cam 8 and cam 9
    // - 20 wall points behind cam 8 and cam 9 at x=19.0 and x=22.0 so d10 ~ 1.0m
    // - 20 dummy far points at x=100+ that we move into the corridor after MRNF::initialize()
    std::vector<float> pos;
    auto push_pt = [&](const float x, const float y, const float z) {
        pos.push_back(x);
        pos.push_back(y);
        pos.push_back(z);
    };
    for (int i = 0; i < 50; ++i) {
        const float x = 0.15f * static_cast<float>(i);
        push_pt(x, 1.0f, 0.0f);
        push_pt(x, -1.0f, 0.0f);
        push_pt(x, 0.0f, 1.0f);
        push_pt(x, 0.0f, -1.0f);
    }
    for (int iy = -2; iy <= 2; ++iy) {
        for (int iz = -2; iz <= 2; ++iz) {
            push_pt(20.5f, 0.15f * static_cast<float>(iy), 0.15f * static_cast<float>(iz));
        }
    }
    for (int k = 0; k < 10; ++k) {
        const float a = 0.2f * static_cast<float>(k);
        push_pt(19.0f, std::cos(a), std::sin(a));
        push_pt(22.0f, std::cos(a), std::sin(a));
    }
    const size_t wall_count = pos.size() / 3;
    for (int i = 0; i < 20; ++i) {
        push_pt(100.0f + static_cast<float>(i), 0.0f, 0.0f);
    }
    const size_t total_n = pos.size() / 3;
    ASSERT_EQ(total_n - wall_count, 20u);

    std::vector<float> sh0(total_n * 3, 0.5f);
    std::vector<float> scales(total_n * 3, -3.0f);
    std::vector<float> rots(total_n * 4, 0.0f);
    std::vector<float> opac(total_n, 1.0f);
    for (size_t i = 0; i < total_n; ++i) {
        rots[i * 4 + 0] = 1.0f;
    }

    SplatData splats(
        0,
        Tensor::from_vector(pos, {total_n, 3}, Device::CUDA),
        Tensor::from_vector(sh0, {total_n, 1, 3}, Device::CUDA),
        Tensor::empty({total_n, 0, 3}, Device::CUDA),
        Tensor::from_vector(scales, {total_n, 3}, Device::CUDA),
        Tensor::from_vector(rots, {total_n, 4}, Device::CUDA),
        Tensor::from_vector(opac, {total_n, 1}, Device::CUDA),
        1.0f);

    MRNF mrnf(splats);
    auto opt = param::OptimizationParameters::mrnf_defaults();
    opt.max_cap = static_cast<int>(total_n) + 100;
    mrnf.set_training_dataset(dataset);
    mrnf.initialize(opt);

    // Move the 20 tail splats into the corridor centerline after envelope construction.
    {
        std::vector<float> updated_pos = pos;
        for (int i = 0; i < 20; ++i) {
            const size_t idx = wall_count + static_cast<size_t>(i);
            updated_pos[idx * 3 + 0] = 0.2f + 0.33f * static_cast<float>(i);
            updated_pos[idx * 3 + 1] = 0.02f * static_cast<float>((i % 3) - 1);
            updated_pos[idx * 3 + 2] = 0.02f * static_cast<float>((i % 5) - 2);
        }
        splats.means().copy_from(Tensor::from_vector(updated_pos, {total_n, 3}, Device::CUDA));
    }

    const Tensor prune = mrnf.build_prune_mask(0).cpu().contiguous();
    ASSERT_EQ(prune.numel(), total_n);
    const bool* p = prune.ptr<bool>();
    for (size_t i = 0; i < wall_count; ++i) {
        EXPECT_FALSE(p[i]) << "Wall splat " << i << " should NOT be pruned";
    }
    for (size_t i = wall_count; i < total_n; ++i) {
        EXPECT_TRUE(p[i]) << "Corridor floater " << (i - wall_count) << " SHOULD be pruned";
    }
}

TEST(Phase1PhotometricTest, MrnfCameraFreeSpaceEnvelopeTightSpotDoesNotCrushWideCorridor) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    std::vector<std::shared_ptr<Camera>> cams;
    auto add_cam = [&](const float x, const float y, const float z, const int uid) {
        auto t = Tensor::from_vector({-x, -y, -z}, {3}, Device::CPU);
        cams.push_back(std::make_shared<Camera>(
            Tensor::eye(3, Device::CPU),
            t,
            100.0f, 100.0f, 50.0f, 50.0f,
            Tensor{}, Tensor{},
            geosun::splat::core::CameraModelType::PINHOLE,
            "cam_" + std::to_string(uid) + ".png",
            std::filesystem::path{"cam_" + std::to_string(uid) + ".png"},
            std::filesystem::path{},
            100, 100, uid, 0));
    };
    // 8 wide-corridor cameras along x=0..7m (wall at radius 1.0m) + 10 stationary tight-spot cameras
    // at x=30..30.09m (ring at radius 0.30m) so median_d10 is pulled down to ~0.32m.
    for (int i = 0; i < 8; ++i) {
        add_cam(static_cast<float>(i), 0.0f, 0.0f, i);
    }
    for (int i = 0; i < 10; ++i) {
        add_cam(30.0f + 0.01f * static_cast<float>(i), 0.0f, 0.0f, 8 + i);
    }
    auto dataset = std::make_shared<CameraDataset>(
        std::move(cams), DatasetConfig{}, CameraDataset::Split::ALL);

    std::vector<float> pos;
    auto push_pt = [&](const float x, const float y, const float z) {
        pos.push_back(x);
        pos.push_back(y);
        pos.push_back(z);
    };
    for (int i = 0; i < 50; ++i) {
        const float x = 0.15f * static_cast<float>(i);
        push_pt(x, 1.0f, 0.0f);
        push_pt(x, -1.0f, 0.0f);
        push_pt(x, 0.0f, 1.0f);
        push_pt(x, 0.0f, -1.0f);
    }
    // Real surface ring around tight station (radius 0.32m, >= 12 points so d10 ~ 0.32m).
    for (int k = 0; k < 16; ++k) {
        const float a = 0.392699f * static_cast<float>(k);
        push_pt(30.04f, 0.32f * std::cos(a), 0.32f * std::sin(a));
    }
    const size_t wall_count = pos.size() / 3;
    for (int i = 0; i < 16; ++i) {
        push_pt(100.0f + static_cast<float>(i), 0.0f, 0.0f);
    }
    const size_t total_n = pos.size() / 3;

    std::vector<float> sh0(total_n * 3, 0.5f);
    std::vector<float> scales(total_n * 3, -3.0f);
    std::vector<float> rots(total_n * 4, 0.0f);
    std::vector<float> opac(total_n, 1.0f);
    for (size_t i = 0; i < total_n; ++i) {
        rots[i * 4 + 0] = 1.0f;
    }

    SplatData splats(
        0,
        Tensor::from_vector(pos, {total_n, 3}, Device::CUDA),
        Tensor::from_vector(sh0, {total_n, 1, 3}, Device::CUDA),
        Tensor::empty({total_n, 0, 3}, Device::CUDA),
        Tensor::from_vector(scales, {total_n, 3}, Device::CUDA),
        Tensor::from_vector(rots, {total_n, 4}, Device::CUDA),
        Tensor::from_vector(opac, {total_n, 1}, Device::CUDA),
        1.0f);

    MRNF mrnf(splats);
    auto opt = param::OptimizationParameters::mrnf_defaults();
    opt.max_cap = static_cast<int>(total_n) + 100;
    mrnf.set_training_dataset(dataset);
    mrnf.initialize(opt);

    // Move tail splats to wide-corridor halo r = 0.42m (outside old 0.30*median_d10 cap, inside 1.50*median_d10).
    {
        std::vector<float> updated_pos = pos;
        for (int i = 0; i < 16; ++i) {
            const size_t idx = wall_count + static_cast<size_t>(i);
            updated_pos[idx * 3 + 0] = 0.3f + 0.40f * static_cast<float>(i);
            updated_pos[idx * 3 + 1] = 0.42f;
            updated_pos[idx * 3 + 2] = 0.0f;
        }
        splats.means().copy_from(Tensor::from_vector(updated_pos, {total_n, 3}, Device::CUDA));
    }

    const Tensor prune = mrnf.build_prune_mask(0).cpu().contiguous();
    ASSERT_EQ(prune.numel(), total_n);
    const bool* p = prune.ptr<bool>();
    for (size_t i = 0; i < wall_count; ++i) {
        EXPECT_FALSE(p[i]) << "Wall/tight-spot surface splat " << i << " must be preserved";
    }
    for (size_t i = wall_count; i < total_n; ++i) {
        EXPECT_TRUE(p[i]) << "Wide-corridor halo floater " << (i - wall_count) << " SHOULD be pruned";
    }
}

TEST(Phase1PhotometricTest, CameraActiveLightGridFastConvergenceAndFlatSceneIdentity) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int num_cams = 2;
    constexpr int L = 8;
    constexpr int H = 8;
    constexpr int W = 8;
    constexpr int h = 16;
    constexpr int w = 16;

    auto make_cfg = []() {
        BilateralGridConfig cfg;
        cfg.lr = 0.08;
        cfg.beta1 = 0.7;
        cfg.beta2 = 0.85;
        cfg.eps = 2e-5;
        cfg.warmup_steps = 0;
        cfg.final_lr_factor = 0.05;
        cfg.per_image_adam = true;
        cfg.charbonnier_tv = true;
        cfg.zero_prior_weight = 0.005f;
        return cfg;
    };

    std::vector<float> render_host(static_cast<size_t>(3 * h * w), 0.5f);
    std::vector<float> dark_far_gt(static_cast<size_t>(3 * h * w), 0.5f);
    std::vector<float> guide_host(static_cast<size_t>(h * w), 0.25f);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t p = static_cast<size_t>(y) * w + x;
            if (x >= w / 2) {
                guide_host[p] = 0.9f;
                dark_far_gt[0 * h * w + p] = 0.01f;
                dark_far_gt[1 * h * w + p] = 0.01f;
                dark_far_gt[2 * h * w + p] = 0.01f;
            }
        }
    }
    const Tensor render = Tensor::from_vector(render_host, {3, static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CUDA);
    const Tensor gt_dark = Tensor::from_vector(dark_far_gt, {3, static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CUDA);
    const Tensor guidance = Tensor::from_vector(guide_host, {static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CUDA);
    const float inv_n = 1.0f / static_cast<float>(3 * h * w);

    // 1. Active-light tunnel simulation: 80 updates on slot 0 (~iter 160 in dual-fisheye).
    BilateralGrid cam_grid(num_cams, W, H, L, 10000, make_cfg(), BilateralGridParameterization::ExposureChroma);
    for (int u = 0; u < 80; ++u) {
        const Tensor corr = cam_grid.apply(render, 0, guidance);
        const Tensor grad_out = (corr - gt_dark).sign() * inv_n;
        cam_grid.backward(render, grad_out, 0, guidance);
        cam_grid.step_image(0, 10.0f);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    {
        const Tensor grids_cpu = cam_grid.grids().contiguous();
        const float* slot0 = grids_cpu.ptr<float>();
        const int z_far = L - 1;
        const float far_ev = slot0[(z_far * H + (H / 2)) * W + (W - 1)];
        const int z_near = 1;
        const float near_ev = slot0[(z_near * H + (H / 2)) * W + 1];
        EXPECT_LT(far_ev, -4.5f);
        EXPECT_NEAR(near_ev, 0.0f, 0.25f);
    }

    // 2. Flat-albedo baseline simulation: target == raw must stay near zero EV everywhere.
    BilateralGrid flat_grid(num_cams, W, H, L, 10000, make_cfg(), BilateralGridParameterization::ExposureChroma);
    for (int u = 0; u < 80; ++u) {
        const int slot = u % num_cams;
        const Tensor corr = flat_grid.apply(render, slot, guidance);
        const Tensor grad_out = (corr - render) * (2.0f * inv_n);
        flat_grid.backward(render, grad_out, slot, guidance);
        flat_grid.step_image(slot, 10.0f);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    {
        const Tensor flat_cpu = flat_grid.grids().contiguous();
        const float* ptr = flat_cpu.ptr<float>();
        float max_abs_ev = 0.0f;
        const size_t cam0_ch0_end = static_cast<size_t>(L) * H * W;
        for (size_t i = 0; i < cam0_ch0_end; ++i) {
            max_abs_ev = std::max(max_abs_ev, std::abs(ptr[i]));
        }
        EXPECT_LT(max_abs_ev, 0.02f);
    }
}

TEST(Phase1PhotometricTest, GainSpaceTvReachesDeepDarkOnSmallTunnelMouthPatch) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int num_cams = 2;
    constexpr int L = 8;
    constexpr int H = 16;
    constexpr int W = 16;
    constexpr int h = 64;
    constexpr int w = 64;

    BilateralGridConfig cfg;
    cfg.lr = 0.08;
    cfg.beta1 = 0.7;
    cfg.beta2 = 0.85;
    cfg.eps = 1e-6;
    cfg.warmup_steps = 0;
    cfg.final_lr_factor = 0.05;
    cfg.per_image_adam = true;
    cfg.charbonnier_tv = true;
    cfg.zero_prior_weight = 0.006f;

    BilateralGrid grid(num_cams, W, H, L, 10000, cfg, BilateralGridParameterization::ExposureChroma);

    // 97.6% bright wall (gt=0.5, guide=0.30) + small 10x10 (2.4%) dark tunnel mouth (gt=0.01, guide=0.85).
    std::vector<float> render_host(static_cast<size_t>(3 * h * w), 0.5f);
    std::vector<float> gt_host(static_cast<size_t>(3 * h * w), 0.5f);
    std::vector<float> guide_host(static_cast<size_t>(h * w), 0.30f);
    constexpr int y0 = 26, y1 = 36, x0 = 50, x1 = 60;
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            const size_t p = static_cast<size_t>(y) * w + x;
            guide_host[p] = 0.85f;
            gt_host[0 * h * w + p] = 0.01f;
            gt_host[1 * h * w + p] = 0.01f;
            gt_host[2 * h * w + p] = 0.01f;
        }
    }

    const Tensor render = Tensor::from_vector(render_host, {3, static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CUDA);
    const Tensor gt = Tensor::from_vector(gt_host, {3, static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CUDA);
    const Tensor guidance = Tensor::from_vector(guide_host, {static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CUDA);
    const float inv_n = 1.0f / static_cast<float>(3 * h * w);

    for (int u = 0; u < 150; ++u) {
        const Tensor corr = grid.apply(render, 0, guidance);
        const Tensor grad_out = (corr - gt).sign() * inv_n;
        grid.backward(render, grad_out, 0, guidance);
        grid.step_image(0, 5.0f); // 0.5 * default tv_loss_weight (10.0)
        grid.anchor_mid_depth_gauge(0);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const Tensor grids_cpu = grid.grids().contiguous();
    const float* slot0 = grids_cpu.ptr<float>();
    const int zi = static_cast<int>(std::round(0.85f * (L - 1)));
    const int yi = static_cast<int>(std::round(31.0f / (h - 1) * (H - 1)));
    const int xi = static_cast<int>(std::round(55.0f / (w - 1) * (W - 1)));
    const float dark_ev = slot0[(zi * H + yi) * W + xi];
    const int z_lit = static_cast<int>(std::round(0.30f * (L - 1)));
    const float lit_ev = slot0[(z_lit * H + 4) * W + 4];
    double mid_sum = 0.0;
    const int z_lo = L / 4;
    const int z_hi = std::max(z_lo + 1, L / 2);
    for (int z = z_lo; z < z_hi; ++z) {
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                mid_sum += slot0[(z * H + y) * W + x];
            }
        }
    }
    const double mid_mean = mid_sum / static_cast<double>((z_hi - z_lo) * H * W);
    EXPECT_LT(dark_ev, -4.5f);
    EXPECT_NEAR(lit_ev, 0.0f, 0.20f);
    EXPECT_NEAR(mid_mean, 0.0, 1e-4);
}

TEST(Phase1PhotometricTest, FreeSpaceMapUnblindsGrossAirFloatersWhileProtectingWiresAndWalls) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;

    constexpr int W = 64;
    constexpr int H = 64;
    constexpr float kScale = 10.0f;
    constexpr float kShift = 0.0f;
    constexpr float kWeight = 0.08f;

    std::vector<float> target(static_cast<size_t>(W * H), 0.60f); // 6.0m background
    std::vector<float> median(static_cast<size_t>(W * H), 6.0f);

    // Region C (top-right): genuine near wall 2.4m in target, 2.0m in median (ratio 0.83 >= 0.65 -> protect!)
    for (int y = 4; y < 24; ++y) {
        for (int x = 40; x < 60; ++x) {
            const size_t p = static_cast<size_t>(y) * W + x;
            target[p] = 0.24f;
            median[p] = 2.0f;
        }
    }

    // Region D (bottom-left): sharp target cliff from 2.0m (x < 16) to 6.0m (x >= 16), plus 2.0m foreground.
    for (int y = 40; y < 60; ++y) {
        for (int x = 4; x < 16; ++x) {
            target[static_cast<size_t>(y) * W + x] = 0.20f;
        }
        for (int x = 4; x < 24; ++x) {
            median[static_cast<size_t>(y) * W + x] = 2.0f;
        }
    }

    // Region A (center-left): wide 20x20 opaque floater at 2.0m in front of smooth 6.0m tunnel wall.
    for (int y = 12; y < 32; ++y) {
        for (int x = 10; x < 30; ++x) {
            median[static_cast<size_t>(y) * W + x] = 2.0f;
        }
    }

    // Region B (bottom-right): thin 2px vertical wire at 2.0m over smooth 6.0m wall.
    for (int y = 36; y < 58; ++y) {
        for (int x = 48; x < 50; ++x) {
            median[static_cast<size_t>(y) * W + x] = 2.0f;
        }
    }

    const Tensor target_dev = Tensor::from_vector(target, {H, W}, Device::CUDA);
    const Tensor median_dev = Tensor::from_vector(median, {H, W}, Device::CUDA);
    Tensor limit_dev = Tensor::empty({H, W}, Device::CUDA, DataType::Float32);
    Tensor weight_dev = Tensor::empty({H, W}, Device::CUDA, DataType::Float32);

    launch_build_free_space_map(
        target_dev.ptr<float>(), W, H, kScale, kShift, kWeight,
        limit_dev.ptr<float>(), weight_dev.ptr<float>(),
        nullptr, nullptr, nullptr, median_dev.ptr<float>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const Tensor limit_cpu = limit_dev.cpu().contiguous();
    const Tensor weight_cpu = weight_dev.cpu().contiguous();
    const float* lim = limit_cpu.ptr<float>();
    const float* wt = weight_cpu.ptr<float>();
    const float base_w = kWeight / static_cast<float>(W * H);

    // (A) Wide floater center (20, 22): unblinded to near LAS (6.0 - 0.9 = 5.1m) with 2.5x weight.
    EXPECT_GT(lim[22 * W + 20], 4.5f);
    EXPECT_NEAR(wt[22 * W + 20], base_w * 2.5f, base_w * 0.05f);

    // (B) Thin wire pixel (48, 47): protected (limit clamped below 2.0m).
    EXPECT_LT(lim[47 * W + 48], 2.0f);
    EXPECT_NEAR(wt[47 * W + 48], base_w, base_w * 0.05f);

    // (C) Deep-biased real wall (50, 14): protected.
    EXPECT_LT(lim[14 * W + 50], 2.0f);
    EXPECT_NEAR(wt[14 * W + 50], base_w, base_w * 0.05f);

    // (D) Depth discontinuity cliff pixel (17, 50): 5x5 neighborhood spans 2.0..6.0m -> smooth_patch false -> protected.
    EXPECT_LT(lim[50 * W + 17], 2.0f);
    EXPECT_NEAR(wt[50 * W + 17], base_w, base_w * 0.05f);
}

TEST(Phase1PhotometricTest, CameraVeilingGlareForwardBackwardFiniteDiff) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;
    using namespace geosun::splat::training::kernels;

    constexpr int H_g = 6;
    constexpr int W_g = 8;
    constexpr int h = 23;
    constexpr int w = 31;

    CameraVeilingGlareConfig cfg;
    cfg.height = H_g;
    cfg.width = W_g;
    cfg.l1_weight = 0.55f;
    cfg.sparsity_tau = 0.08f;
    cfg.tv_weight = 0.05f;
    cfg.tv_eps = 1e-3f;
    CameraVeilingGlare glare(2, 100, cfg);

    const size_t plane = static_cast<size_t>(H_g) * W_g;
    const size_t slice_elems = 3 * plane;
    {
        auto g_cpu = glare.grid().cpu().contiguous();
        float* ptr = g_cpu.ptr<float>() + slice_elems;
        for (size_t i = 0; i < slice_elems; ++i) {
            ptr[i] = 0.05f + 0.25f * (0.5f + 0.5f * std::sin(static_cast<float>(i) * 0.37f));
        }
        glare.grid().copy_from(g_cpu);
    }

    std::vector<float> rgb_host(static_cast<size_t>(3 * h * w), 0.25f);
    std::vector<float> w_host(static_cast<size_t>(3 * h * w), 0.0f);
    for (size_t i = 0; i < w_host.size(); ++i) {
        rgb_host[i] = 0.1f + 0.4f * (static_cast<float>(i % 13) / 13.0f);
        w_host[i] = 0.2f * std::sin(static_cast<float>(i) * 0.19f + 0.3f);
    }
    const Tensor rgb_base = Tensor::from_vector(rgb_host, {3, static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CUDA);
    const Tensor grad_rgb = Tensor::from_vector(w_host, {3, static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CUDA);
    Tensor reg_loss = Tensor::zeros({1}, Device::CUDA, DataType::Float32);

    auto eval_total = [&]() -> float {
        Tensor tmp = rgb_base.clone();
        glare.apply_in_place(tmp, 1);
        const float data_val = (tmp * grad_rgb).sum().item();
        Tensor tmp_grad = Tensor::zeros({3, static_cast<size_t>(H_g), static_cast<size_t>(W_g)}, Device::CUDA);
        const float* slot1_ptr = glare.grid().ptr<float>() + slice_elems;
        launch_veiling_glare_reg_forward_backward(
            slot1_ptr, tmp_grad.ptr<float>(), reg_loss.ptr<float>(),
            H_g, W_g, cfg.l1_weight, cfg.sparsity_tau, cfg.tv_weight, cfg.tv_eps);
        return data_val + reg_loss.item();
    };

    glare.zero_grad();
    glare.backward(grad_rgb, 1);
    float* grad_slot1 = glare.grad().ptr<float>() + slice_elems;
    const float* grid_slot1 = glare.grid().ptr<float>() + slice_elems;
    launch_veiling_glare_reg_forward_backward(
        grid_slot1, grad_slot1, reg_loss.ptr<float>(),
        H_g, W_g, cfg.l1_weight, cfg.sparsity_tau, cfg.tv_weight, cfg.tv_eps);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const Tensor grad_cpu = glare.grad().cpu().contiguous();
    const float* g_analytic = grad_cpu.ptr<float>() + slice_elems;

    constexpr float kEps = 1e-3f;
    const std::vector<size_t> test_indices = {
        size_t{0},
        size_t{(H_g - 1) * W_g + (W_g - 1)},
        size_t{1 * plane + 2 * W_g + 3},
        size_t{2 * plane + 4 * W_g + 5},
        size_t{2 * plane + 0 * W_g + 4},
    };
    for (const size_t idx : test_indices) {
        const size_t global_idx = slice_elems + idx;
        Tensor base_cpu = glare.grid().cpu().contiguous();

        Tensor plus_cpu = base_cpu.clone();
        plus_cpu.ptr<float>()[global_idx] += kEps;
        glare.grid().copy_from(plus_cpu);
        const float fp = eval_total();

        Tensor minus_cpu = base_cpu.clone();
        minus_cpu.ptr<float>()[global_idx] -= kEps;
        glare.grid().copy_from(minus_cpu);
        const float fm = eval_total();

        glare.grid().copy_from(base_cpu);
        const float fd = (fp - fm) / (2.0f * kEps);
        const float rel_err = std::abs(g_analytic[idx] - fd) / std::max(std::abs(fd), 1e-2f);
        EXPECT_LT(rel_err, 1e-2f) << "idx=" << idx << " analytic=" << g_analytic[idx] << " fd=" << fd;
    }
}

TEST(Phase1PhotometricTest, CameraVeilingGlareZeroOnCleanLensAndRecoversLocalizedFlare) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int H_g = 32;
    constexpr int W_g = 32;
    constexpr int h = 64;
    constexpr int w = 64;

    CameraVeilingGlareConfig cfg;
    cfg.height = H_g;
    cfg.width = W_g;
    cfg.lr = 0.05;
    cfg.beta1 = 0.92;
    cfg.beta2 = 0.99;
    cfg.warmup_steps = 8;
    cfg.l1_weight = 0.38f;
    cfg.sparsity_tau = 0.06f;
    cfg.tv_weight = 0.04f;
    CameraVeilingGlare glare(2, 2000, cfg); // slot 0 = clean, slot 1 = flared

    // True optical flare on slot 1: white corner glare +0.7 (top-right) and orange bottom arc (0.45, 0.15, 0.0).
    std::vector<float> flare_host(static_cast<size_t>(3 * h * w), 0.0f);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t p = static_cast<size_t>(y) * w + x;
            if (y < 14 && x >= 50) {
                flare_host[0 * h * w + p] = 0.70f;
                flare_host[1 * h * w + p] = 0.70f;
                flare_host[2 * h * w + p] = 0.70f;
            }
            if (y >= 54 && x >= 10 && x < 28) {
                flare_host[0 * h * w + p] = std::max(flare_host[0 * h * w + p], 0.45f);
                flare_host[1 * h * w + p] = std::max(flare_host[1 * h * w + p], 0.15f);
            }
        }
    }
    const Tensor flare_dev = Tensor::from_vector(flare_host, {3, static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CUDA);
    // Simulate a realistic valid-mask fraction f_valid = 0.75 (inv_n scaled by 1/0.75).
    const float inv_n = 1.0f / (0.75f * static_cast<float>(3 * h * w));

    // Check convergence within 35 per-camera steps (e.g. during the pre-grid phase) and stability at 81 steps.
    for (int f = 0; f < 81; ++f) {
        // Varying textured background across frames with asymmetric +60% noise on slot 0.
        std::vector<float> scene_host(static_cast<size_t>(3 * h * w));
        std::vector<float> noise_host(static_cast<size_t>(3 * h * w));
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t p = static_cast<size_t>(y) * w + x;
                const float pat = 0.35f + 0.12f * std::sin(0.3f * x + 0.5f * f) * std::cos(0.3f * y - 0.4f * f);
                const float eps = 0.02f * (((f % 5) < 3) ? 1.0f : -1.0f);
                for (int c = 0; c < 3; ++c) {
                    scene_host[c * h * w + p] = pat;
                    noise_host[c * h * w + p] = pat + eps;
                }
            }
        }
        const Tensor render_dev = Tensor::from_vector(scene_host, {3, static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CUDA);
        const Tensor gt_clean = Tensor::from_vector(noise_host, {3, static_cast<size_t>(h), static_cast<size_t>(w)}, Device::CUDA);
        const Tensor gt_flared = (render_dev + flare_dev).clamp(0.0f, 1.0f);

        // Clean slot 0
        {
            Tensor pred = render_dev.clone();
            glare.apply_in_place(pred, 0);
            const Tensor grad_out = (pred - gt_clean).sign() * (0.8f * inv_n);
            glare.backward(grad_out, 0);
            glare.step_camera(0);
        }
        // Flared slot 1
        {
            Tensor pred = render_dev.clone();
            glare.apply_in_place(pred, 1);
            const Tensor grad_out = (pred - gt_flared).sign() * (0.8f * inv_n);
            glare.backward(grad_out, 1);
            glare.step_camera(1);
        }

        if (f == 34) {
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const Tensor grid35 = glare.grid().cpu().contiguous();
            const float* p35 = grid35.ptr<float>();
            const size_t plane = static_cast<size_t>(H_g) * W_g;
            const size_t slice_elems = 3 * plane;
            for (size_t i = 0; i < slice_elems; ++i) {
                EXPECT_FLOAT_EQ(p35[i], 0.0f) << "at step 35 idx=" << i;
            }
            const float* s1 = p35 + slice_elems;
            const int cy = H_g / 2;
            const int cx = W_g / 2;
            for (int c = 0; c < 3; ++c) {
                EXPECT_LT(s1[c * plane + cy * W_g + cx], 0.01f);
                EXPECT_GT(s1[c * plane + 2 * W_g + 29], 0.45f);
            }
            EXPECT_GT(s1[0 * plane + 29 * W_g + 9], 0.30f);
            EXPECT_GT(s1[1 * plane + 29 * W_g + 9], 0.08f);
            EXPECT_LT(s1[2 * plane + 29 * W_g + 9], 0.02f);
        }
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const Tensor grid_cpu = glare.grid().cpu().contiguous();
    const float* ptr = grid_cpu.ptr<float>();
    const size_t plane = static_cast<size_t>(H_g) * W_g;
    const size_t slice_elems = 3 * plane;

    // Clean lens slot 0 must stay strictly pinned at 0.0f.
    float clean_max = 0.0f;
    for (size_t i = 0; i < slice_elems; ++i) {
        clean_max = std::max(clean_max, ptr[i]);
    }
    EXPECT_FLOAT_EQ(clean_max, 0.0f);

    // Flared lens slot 1 must recover white corner flare and orange arc while keeping center clean.
    const float* slot1 = ptr + slice_elems;
    const int cy = H_g / 2;
    const int cx = W_g / 2;
    for (int c = 0; c < 3; ++c) {
        EXPECT_LT(slot1[c * plane + cy * W_g + cx], 0.01f);
    }
    // Top-right white flare cell (gy=2, gx=29)
    for (int c = 0; c < 3; ++c) {
        EXPECT_GT(slot1[c * plane + 2 * W_g + 29], 0.45f);
    }
    // Bottom-left orange arc cell (gy=29, gx=9): R > 0.30, G > 0.08, B < 0.02
    EXPECT_GT(slot1[0 * plane + 29 * W_g + 9], 0.30f);
    EXPECT_GT(slot1[1 * plane + 29 * W_g + 9], 0.08f);
    EXPECT_LT(slot1[2 * plane + 29 * W_g + 9], 0.02f);
}

TEST(Phase1PhotometricTest, ForegroundOnlySpatialLightAlphaGradExact) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;

    constexpr int h = 8;
    constexpr int w = 8;
    constexpr int hw = h * w;
    constexpr float kGain = 0.01f;
    constexpr float kBg = 0.57f;
    constexpr float kFgRaw = 0.40f; // foreground emission F = alpha * kFgRaw -> R(alpha) = F + (1 - alpha) * B

    const Tensor bg = Tensor::full({3, h, w}, kBg, Device::CUDA, DataType::Float32);
    const Tensor gt = Tensor::zeros({3, h, w}, Device::CUDA, DataType::Float32);

    auto eval_loss_and_dalpha = [&](const float alpha_val) -> std::pair<float, float> {
        const Tensor alpha = Tensor::full({h, w}, alpha_val, Device::CUDA, DataType::Float32);
        const Tensor render = Tensor::full({3, h, w}, alpha_val * kFgRaw + (1.0f - alpha_val) * kBg,
                                           Device::CUDA, DataType::Float32);
        Tensor fg = Tensor::empty({3, h, w}, Device::CUDA, DataType::Float32);
        launch_extract_foreground_radiance_chw(
            render.ptr<float>(), bg.ptr<float>(), alpha.ptr<float>(), fg.ptr<float>(), h, w);

        Tensor fg_lit = fg * kGain;
        Tensor scene = Tensor::empty({3, h, w}, Device::CUDA, DataType::Float32);
        launch_recomposite_background_chw(
            fg_lit.ptr<float>(), bg.ptr<float>(), alpha.ptr<float>(), scene.ptr<float>(), h, w);

        // Loss = 0.5 * mean((scene - gt)^2)
        const Tensor diff = scene - gt;
        const float inv_n = 1.0f / static_cast<float>(3 * hw);
        const float loss = 0.5f * (diff * diff).sum().item() * inv_n;

        const Tensor grad_scene = diff * inv_n;
        const Tensor grad_fg = grad_scene * kGain; // dL / dF (passes back through render!)
        Tensor grad_alpha = Tensor::zeros({h, w}, Device::CUDA, DataType::Float32);
        launch_accumulate_bg_alpha_grad_correction(
            grad_fg.ptr<float>(), grad_scene.ptr<float>(), bg.ptr<float>(),
            grad_alpha.ptr<float>(), h, w);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        // Total derivative dL/d(alpha_val) summed across all hw pixels (since alpha_val is uniform).
        const Tensor grad_fg_cpu = grad_fg.cpu().contiguous();
        const Tensor grad_alpha_cpu = grad_alpha.cpu().contiguous();
        const float* gfg = grad_fg_cpu.ptr<float>();
        const float* gac = grad_alpha_cpu.ptr<float>();
        float total_dalpha = 0.0f;
        for (int p = 0; p < hw; ++p) {
            const float gfg_sum = gfg[p] + gfg[hw + p] + gfg[2 * hw + p];
            total_dalpha += gfg_sum * (kFgRaw - kBg) + gac[p];
        }
        return {loss, total_dalpha};
    };

    const float test_alpha = 0.20f;
    const auto [l0, analytic_dalpha] = eval_loss_and_dalpha(test_alpha);
    (void)l0;
    constexpr float kEps = 1e-3f;
    const auto [lp, _1] = eval_loss_and_dalpha(test_alpha + kEps);
    const auto [lm, _2] = eval_loss_and_dalpha(test_alpha - kEps);
    const float fd_dalpha = (lp - lm) / (2.0f * kEps);

    // Since scene = kGain * alpha * kFgRaw + (1 - alpha) * kBg and gt = 0, decreasing alpha increases bg leakage,
    // so total dL/d(alpha) must be strongly negative (~ -0.566 * diff) matching finite difference.
    EXPECT_LT(analytic_dalpha, 0.0f);
    EXPECT_NEAR(analytic_dalpha, fd_dalpha, 5e-4f);
}

TEST(Phase1PhotometricTest, CulledFrontScreenShareCatchesGiantNearCameraSplatsOnlyInFront) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;

    constexpr size_t N = 5;
    constexpr float kLimit = 0.30f;

    const std::vector<float> means_h = {
        0.0f, 0.0f, 0.5f,  // 0: giant near-camera in front -> must catch in both pinhole & fisheye
        0.0f, 0.0f, -0.5f, // 1: giant near-camera behind -> must remain 0
        2.0f, 0.0f, 0.5f,  // 2: giant wide off-axis -> pinhole=0, fisheye>limit
        0.0f, 0.0f, 3.0f,  // 3: normal distant splat in front -> must remain 0
        0.0f, 0.0f, 0.5f,  // 4: soft-deleted (zero quat) in front -> must remain 0
    };
    const std::vector<float> scales_h = {
        std::log(0.40f), std::log(0.40f), std::log(0.05f),
        std::log(0.40f), std::log(0.40f), std::log(0.05f),
        std::log(0.80f), std::log(0.80f), std::log(0.05f),
        std::log(0.05f), std::log(0.05f), std::log(0.05f),
        std::log(0.50f), std::log(0.50f), std::log(0.05f),
    };
    const auto logit = [](const float p) { return std::log(p / (1.0f - p)); };
    const std::vector<float> opacities_h = {
        logit(0.30f),
        logit(0.30f),
        logit(0.50f),
        logit(0.80f),
        logit(0.80f),
    };
    const std::vector<float> quats_h = {
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, // soft-deleted
    };
    const std::vector<float> viewmat_h = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f,
    };
    const std::vector<float> cam_pos_h = {0.0f, 0.0f, 0.0f};

    const Tensor means = Tensor::from_vector(means_h, {N, 3}, Device::CUDA);
    const Tensor scales = Tensor::from_vector(scales_h, {N, 3}, Device::CUDA);
    const Tensor opacities = Tensor::from_vector(opacities_h, {N}, Device::CUDA);
    const Tensor quats = Tensor::from_vector(quats_h, {N, 4}, Device::CUDA);
    const Tensor viewmat = Tensor::from_vector(viewmat_h, {4, 4}, Device::CUDA);
    const Tensor cam_pos = Tensor::from_vector(cam_pos_h, {3}, Device::CUDA);

    // Pinhole case
    Tensor shares_pin = Tensor::zeros({N}, Device::CUDA, DataType::Float32);
    launch_accumulate_culled_front_screen_share(
        means.ptr<float>(), scales.ptr<float>(), opacities.ptr<float>(), quats.ptr<float>(),
        viewmat.ptr<float>(), cam_pos.ptr<float>(), false, 1.0f, 1.0f, kLimit,
        shares_pin.ptr<float>(), N);
    // Fisheye case
    Tensor shares_fish = Tensor::zeros({N}, Device::CUDA, DataType::Float32);
    launch_accumulate_culled_front_screen_share(
        means.ptr<float>(), scales.ptr<float>(), opacities.ptr<float>(), quats.ptr<float>(),
        viewmat.ptr<float>(), cam_pos.ptr<float>(), true, 1.0f, 1.0f, kLimit,
        shares_fish.ptr<float>(), N);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const Tensor pin_cpu = shares_pin.cpu().contiguous();
    const Tensor fish_cpu = shares_fish.cpu().contiguous();
    const float* p = pin_cpu.ptr<float>();
    const float* f = fish_cpu.ptr<float>();

    EXPECT_GT(p[0], 0.80f);
    EXPECT_GT(f[0], 0.80f);
    EXPECT_FLOAT_EQ(p[1], 0.0f);
    EXPECT_FLOAT_EQ(f[1], 0.0f);
    EXPECT_FLOAT_EQ(p[2], 0.0f);
    EXPECT_GT(f[2], 0.30f);
    EXPECT_FLOAT_EQ(p[3], 0.0f);
    EXPECT_FLOAT_EQ(f[3], 0.0f);
    EXPECT_FLOAT_EQ(p[4], 0.0f);
    EXPECT_FLOAT_EQ(f[4], 0.0f);
}

TEST(Phase1PhotometricTest, ScreenShareClipShrinksBothPancakeAxesPreservesThinAxisAndDecaysResidual) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;

    constexpr size_t N = 3;
    constexpr float kLimit = 0.30f;

    const std::vector<float> scales_h = {
        std::log(0.40f), std::log(0.35f), std::log(0.001f), // 0: flat 2D pancake, share=1.00
        std::log(0.40f), std::log(0.02f), std::log(0.010f), // 1: 1D needle, share=0.50
        std::log(0.05f), std::log(0.05f), std::log(0.010f), // 2: normal splat, share=0.25
    };
    const std::vector<float> shares_h = {1.00f, 0.50f, 0.25f};

    Tensor log_scales = Tensor::from_vector(scales_h, {N, 3}, Device::CUDA);
    Tensor shares = Tensor::from_vector(shares_h, {N}, Device::CUDA);

    launch_clip_log_scale_by_screen_share(
        log_scales.ptr<float>(), shares.ptr<float>(), kLimit, N);
    launch_decay_screen_share_after_clip(
        shares.ptr<float>(), kLimit, N);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const Tensor ls_cpu = log_scales.cpu().contiguous();
    const Tensor sh_cpu = shares.cpu().contiguous();
    const float* ls = ls_cpu.ptr<float>();
    const float* sh = sh_cpu.ptr<float>();

    // [0] Pancake: both long axes clamped to 0.20m (half of 0.40m), thin axis preserved, residual share=0.50 > 0.30.
    EXPECT_NEAR(std::exp(ls[0 * 3 + 0]), 0.20f, 1e-4f);
    EXPECT_NEAR(std::exp(ls[0 * 3 + 1]), 0.20f, 1e-4f);
    EXPECT_NEAR(std::exp(ls[0 * 3 + 2]), 0.001f, 1e-6f);
    EXPECT_NEAR(sh[0], 0.50f, 1e-5f);

    // [1] 1D needle: only longest axis shrunk by 0.30/0.50 = 0.6 -> 0.24m; thinner axes untouched; share cleared.
    EXPECT_NEAR(std::exp(ls[1 * 3 + 0]), 0.24f, 1e-4f);
    EXPECT_NEAR(std::exp(ls[1 * 3 + 1]), 0.02f, 1e-5f);
    EXPECT_NEAR(std::exp(ls[1 * 3 + 2]), 0.010f, 1e-5f);
    EXPECT_FLOAT_EQ(sh[1], 0.0f);

    // [2] Normal splat: below limit -> untouched, share cleared.
    EXPECT_NEAR(std::exp(ls[2 * 3 + 0]), 0.05f, 1e-5f);
    EXPECT_NEAR(std::exp(ls[2 * 3 + 1]), 0.05f, 1e-5f);
    EXPECT_NEAR(std::exp(ls[2 * 3 + 2]), 0.010f, 1e-5f);
    EXPECT_FLOAT_EQ(sh[2], 0.0f);
}

TEST(Phase1PhotometricTest, FreeSpaceMacroAirGapAndWideFloaterCarvingGate) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;

    constexpr int W = 64;
    constexpr int H = 64;
    constexpr float kScale = 10.0f;
    constexpr float kShift = 0.0f;
    constexpr float kWeight = 0.08f;

    // Smooth background at 3.75m.
    std::vector<float> target(static_cast<size_t>(W * H), 0.375f);
    std::vector<float> median(static_cast<size_t>(W * H), 3.75f);

    // Region A: wide 20x20 opaque floater at 2.65m (ratio = 0.707 > 0.65, gap = 1.10m > 0.85m).
    for (int y = 12; y < 32; ++y) {
        for (int x = 10; x < 30; ++x) {
            median[static_cast<size_t>(y) * W + x] = 2.65f;
        }
    }

    // Region B: thin 2px vertical wire at 2.65m over smooth 3.75m background -> protected by cross check.
    for (int y = 36; y < 58; ++y) {
        for (int x = 48; x < 50; ++x) {
            median[static_cast<size_t>(y) * W + x] = 2.65f;
        }
    }

    // Region C: modest bias real wall (target 2.4m, median 2.0m -> ratio 0.83 >= 0.75, gap 0.4m < 0.85m) -> protected.
    for (int y = 4; y < 24; ++y) {
        for (int x = 40; x < 60; ++x) {
            const size_t p = static_cast<size_t>(y) * W + x;
            target[p] = 0.24f;
            median[p] = 2.0f;
        }
    }

    const Tensor target_dev = Tensor::from_vector(target, {H, W}, Device::CUDA);
    const Tensor median_dev = Tensor::from_vector(median, {H, W}, Device::CUDA);
    Tensor limit_dev = Tensor::empty({H, W}, Device::CUDA, DataType::Float32);
    Tensor weight_dev = Tensor::empty({H, W}, Device::CUDA, DataType::Float32);

    launch_build_free_space_map(
        target_dev.ptr<float>(), W, H, kScale, kShift, kWeight,
        limit_dev.ptr<float>(), weight_dev.ptr<float>(),
        nullptr, nullptr, nullptr, median_dev.ptr<float>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const Tensor limit_cpu = limit_dev.cpu().contiguous();
    const Tensor weight_cpu = weight_dev.cpu().contiguous();
    const float* lim = limit_cpu.ptr<float>();
    const float* wt = weight_cpu.ptr<float>();
    const float base_w = kWeight / static_cast<float>(W * H);

    // Wide floater at (20, 22): unblinded (> 3.0m) with 2.5x gross weight.
    EXPECT_GT(lim[22 * W + 20], 3.0f);
    EXPECT_NEAR(wt[22 * W + 20], base_w * 2.5f, base_w * 0.05f);

    // Thin wire at (48, 47): remains protected below 2.65m with 1x base weight.
    EXPECT_LT(lim[47 * W + 48], 2.65f);
    EXPECT_NEAR(wt[47 * W + 48], base_w, base_w * 0.05f);

    // Modest-bias wall at (50, 14): remains protected below 2.0m with 1x base weight.
    EXPECT_LT(lim[14 * W + 50], 2.0f);
    EXPECT_NEAR(wt[14 * W + 50], base_w, base_w * 0.05f);

    // Verify gsplat_lfs dimensionless angular cross-section + relative depth-gap gating.
    constexpr float kFsW = 1.0e-5f;
    const float wire_mid = gsplat_lfs::free_space_mid_scale(0.25f, 0.015f, 0.015f);
    EXPECT_FLOAT_EQ(wire_mid, 0.015f);
    // Thin wire (0.015 / 2.0 = 0.0075 rad <= 0.015 rad) keeps 1x base weight.
    EXPECT_FLOAT_EQ(gsplat_lfs::free_space_effective_weight(2.0f, 2.0f, 4.0f, kFsW, wire_mid), kFsW);

    // Distant aerial branch (0.10 / 20.0 = 0.005 rad <= 0.015 rad) keeps 1x base weight.
    EXPECT_FLOAT_EQ(gsplat_lfs::free_space_effective_weight(20.0f, 20.0f, 35.0f, kFsW, 0.10f), kFsW);

    // Near-surface wide splat (rel_gap = (2.2 - 2.0) / 2.2 = 0.0909 <= 0.12) keeps 1x base weight.
    const float wide_mid = gsplat_lfs::free_space_mid_scale(0.37f, 0.26f, 0.004f);
    EXPECT_FLOAT_EQ(wide_mid, 0.26f);
    EXPECT_FLOAT_EQ(gsplat_lfs::free_space_effective_weight(2.0f, 2.0f, 2.2f, kFsW, wide_mid), kFsW);

    // Mid-angle deep air (ang_mid = 0.05 / 2.0 = 0.025 rad => wide_gate = 0.5; rel_gap = 1.5/3.5 >= 0.32 => rel_gate = 1.0).
    EXPECT_NEAR(gsplat_lfs::free_space_effective_weight(2.0f, 2.0f, 3.5f, kFsW, 0.05f), 5.5f * kFsW, 1e-9f);

    // Wide deep air (ang_mid = 0.26 / 2.2 = 0.118 rad => wide_gate = 1.0; rel_gap >= 0.32 => rel_gate = 1.0).
    EXPECT_NEAR(gsplat_lfs::free_space_effective_weight(2.2f, 2.2f, 3.5f, kFsW, wide_mid), 10.0f * kFsW, 1e-9f);

    // Exact scale invariance across aerial (10x) and macro (0.1x) scene coordinates.
    const float w_unit = gsplat_lfs::free_space_effective_weight(2.0f, 2.0f, 3.0f, kFsW, 0.055f);
    EXPECT_GT(w_unit, 2.0f * kFsW);
    EXPECT_NEAR(gsplat_lfs::free_space_effective_weight(20.0f, 20.0f, 30.0f, kFsW, 0.55f), w_unit, 1e-10f);
    EXPECT_NEAR(gsplat_lfs::free_space_effective_weight(0.20f, 0.20f, 0.30f, kFsW, 0.0055f), w_unit, 1e-10f);

    // Beyond free-space limit -> 0.
    EXPECT_FLOAT_EQ(gsplat_lfs::free_space_effective_weight(3.5f, 3.5f, 3.5f, kFsW, wide_mid), 0.0f);
    EXPECT_FLOAT_EQ(gsplat_lfs::free_space_effective_weight(3.8f, 3.8f, 3.5f, kFsW, wide_mid), 0.0f);
}

TEST(Phase1PhotometricTest, BehindSurfaceMapGates) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;

    constexpr int W = 48;
    constexpr int H = 48;
    constexpr float kScale = 10.0f;
    constexpr float kShift = 0.0f;
    constexpr float kFsWeight = 0.08f;
    constexpr float kBkWeight = 0.50f;

    std::vector<float> target(static_cast<size_t>(W * H), 0.30f); // 3.0 m everywhere
    std::vector<uint8_t> mask(static_cast<size_t>(W * H), 255u);  // Solid Keep by default
    std::vector<float> pix_w(static_cast<size_t>(W * H), 1.0f);

    // Depth jump (>12%) along x >= 24 at y in [10, 22): depth = 4.0 m -> 5x5 boundary around x=24 must disable behind.
    for (int y = 10; y < 22; ++y) {
        for (int x = 24; x < 38; ++x) {
            target[static_cast<size_t>(y) * W + x] = 0.40f;
        }
    }
    // Banded semantic mask cases:
    // (10, 32): 192 transition keep
    // (16, 32): 128 sky
    // (22, 32): 0 ignore
    for (int dy = -3; dy <= 3; ++dy) {
        for (int dx = -3; dx <= 3; ++dx) {
            mask[static_cast<size_t>(32 + dy) * W + (10 + dx)] = 192u;
            mask[static_cast<size_t>(32 + dy) * W + (16 + dx)] = 128u;
            mask[static_cast<size_t>(32 + dy) * W + (22 + dx)] = 0u;
        }
    }
    // Missing depth pixels:
    // (10, 42): 255 Solid Keep with target == 0 -> abstain (0.0).
    // (16, 42): 192 Transition Keep with target == 0 -> keeps front-evidence (-1.0).
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            target[static_cast<size_t>(42 + dy) * W + (10 + dx)] = 0.0f;
            target[static_cast<size_t>(42 + dy) * W + (16 + dx)] = 0.0f;
            mask[static_cast<size_t>(42 + dy) * W + (16 + dx)] = 192u;
        }
    }
    // Zero pixel weight at (36, 36)
    pix_w[36 * W + 36] = 0.0f;

    const Tensor target_dev = Tensor::from_vector(target, {H, W}, Device::CUDA);
    Tensor mask_dev = Tensor::empty({H, W}, Device::CUDA, DataType::UInt8);
    ASSERT_EQ(cudaMemcpy(mask_dev.ptr<uint8_t>(), mask.data(), mask.size(), cudaMemcpyHostToDevice), cudaSuccess);
    const Tensor pix_w_dev = Tensor::from_vector(pix_w, {H, W}, Device::CUDA);
    Tensor fs_lim = Tensor::empty({H, W}, Device::CUDA, DataType::Float32);
    Tensor fs_w = Tensor::empty({H, W}, Device::CUDA, DataType::Float32);
    Tensor bk_lim = Tensor::empty({H, W}, Device::CUDA, DataType::Float32);
    Tensor bk_w = Tensor::empty({H, W}, Device::CUDA, DataType::Float32);

    launch_build_free_space_map(
        target_dev.ptr<float>(), W, H, kScale, kShift, kFsWeight,
        fs_lim.ptr<float>(), fs_w.ptr<float>(),
        nullptr, pix_w_dev.ptr<float>(), nullptr, nullptr,
        kBkWeight, bk_lim.ptr<float>(), bk_w.ptr<float>(),
        mask_dev.ptr<uint8_t>(), nullptr, /*solid_mask_is_band=*/true);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto lim = bk_lim.cpu().to_vector();
    const auto wt = bk_w.cpu().to_vector();
    const float expected_bw = kBkWeight / static_cast<float>(W * H);

    // Smooth Solid Keep pixel (10, 10) at 3.0 m -> limit = 3.0 + max(0.06, 0.035*3.0) = 3.105 m.
    EXPECT_NEAR(lim[10 * W + 10], 3.105f, 1e-4f);
    EXPECT_NEAR(wt[10 * W + 10], expected_bw, 1e-8f);

    // Smooth Solid Keep pixel (30, 16) inside 4.0 m patch -> limit = 4.0 + max(0.06, 0.035*4.0) = 4.14 m.
    EXPECT_NEAR(lim[16 * W + 30], 4.14f, 1e-4f);
    EXPECT_NEAR(wt[16 * W + 30], expected_bw, 1e-8f);

    // Depth-discontinuity edge at (24, 16): penalty disabled (wt == 0), Keep front-evidence enabled (lim == -1).
    EXPECT_FLOAT_EQ(lim[16 * W + 24], -1.0f);
    EXPECT_FLOAT_EQ(wt[16 * W + 24], 0.0f);

    // Non-solid semantic bands & zero pixel_weight:
    // - 192 transition keep gets front-evidence (-1), zero behind penalty.
    // - 128 sky / 0 ignore / pixel_weight == 0 remain neutral (0).
    EXPECT_FLOAT_EQ(lim[32 * W + 10], -1.0f); // 192 transition
    EXPECT_FLOAT_EQ(wt[32 * W + 10], 0.0f);
    EXPECT_FLOAT_EQ(lim[32 * W + 16], 0.0f);  // 128 sky
    EXPECT_FLOAT_EQ(lim[32 * W + 22], 0.0f);  // 0 ignore
    EXPECT_FLOAT_EQ(lim[36 * W + 36], 0.0f);  // pixel_weight == 0
    EXPECT_FLOAT_EQ(lim[42 * W + 10], 0.0f);  // 255 solid with missing depth abstains
    EXPECT_FLOAT_EQ(wt[42 * W + 10], 0.0f);
    EXPECT_FLOAT_EQ(lim[42 * W + 16], -1.0f); // 192 transition keeps front-evidence

    // RayGrid divides d_back by ray_len at off-axis pixel (10, 10).
    DepthRayGrid grid{32.0f, 32.0f, 24.0f, 24.0f};
    launch_build_free_space_map(
        target_dev.ptr<float>(), W, H, kScale, kShift, kFsWeight,
        fs_lim.ptr<float>(), fs_w.ptr<float>(),
        nullptr, pix_w_dev.ptr<float>(), &grid, nullptr,
        kBkWeight, bk_lim.ptr<float>(), bk_w.ptr<float>(),
        mask_dev.ptr<uint8_t>(), nullptr, /*solid_mask_is_band=*/true);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto lim_ray = bk_lim.cpu().to_vector();
    EXPECT_NEAR(lim_ray[10 * W + 10], 3.105f / grid.ray_length(10, 10), 1e-4f);

    // 2-tier median-depth consistency gate + prior_depth_out:
    // - (10, 10): d_med=3.05m agrees with 3.0m prior -> anchored to d_max=3.0m -> 3.105m.
    // - (10, 22): d_med=3.45m (<= 3.0 + 1.05, floor reflection pulling median deep) -> no retreat, stays 3.105m.
    // - (14, 10): d_med=6.0m (> 3.0 + 1.05, glass/underestimated depth) -> behind penalty off (wt=0), Channel A glass (-2.0).
    // - (18, 10): d_med=0.0m (unrendered hole) -> neutral (0).
    std::vector<float> med(static_cast<size_t>(W * H), 3.0f);
    med[10 * W + 10] = 3.05f;
    med[22 * W + 10] = 3.45f;
    med[10 * W + 14] = 6.0f;
    med[10 * W + 18] = 0.0f;
    const Tensor med_dev = Tensor::from_vector(med, {H, W}, Device::CUDA);
    Tensor prior_d = Tensor::empty({H, W}, Device::CUDA, DataType::Float32);
    launch_build_free_space_map(
        target_dev.ptr<float>(), W, H, kScale, kShift, kFsWeight,
        fs_lim.ptr<float>(), fs_w.ptr<float>(),
        nullptr, pix_w_dev.ptr<float>(), nullptr, med_dev.ptr<float>(),
        kBkWeight, bk_lim.ptr<float>(), bk_w.ptr<float>(),
        mask_dev.ptr<uint8_t>(), nullptr, /*solid_mask_is_band=*/true,
        nullptr, prior_d.ptr<float>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto lim_med = bk_lim.cpu().to_vector();
    const auto wt_med = bk_w.cpu().to_vector();
    EXPECT_NEAR(lim_med[10 * W + 10], 3.105f, 1e-4f);
    EXPECT_NEAR(wt_med[10 * W + 10], expected_bw, 1e-8f);
    EXPECT_NEAR(lim_med[22 * W + 10], 3.105f, 1e-4f);
    EXPECT_NEAR(wt_med[22 * W + 10], expected_bw, 1e-8f);
    EXPECT_FLOAT_EQ(lim_med[10 * W + 14], -2.0f);
    EXPECT_FLOAT_EQ(wt_med[10 * W + 14], 0.0f);
    EXPECT_FLOAT_EQ(lim_med[10 * W + 18], 0.0f);
    EXPECT_FLOAT_EQ(wt_med[10 * W + 18], 0.0f);

    // prior_depth_out populates Keep (192 + 255) as signed depth (+dc on 255 solid, -dc on 192 transition)
    // including edges & borders even when behind_weight == 0.
    launch_build_free_space_map(
        target_dev.ptr<float>(), W, H, kScale, kShift, 0.0f,
        nullptr, nullptr, nullptr, pix_w_dev.ptr<float>(), &grid, nullptr,
        0.0f, nullptr, nullptr,
        mask_dev.ptr<uint8_t>(), nullptr, /*solid_mask_is_band=*/true,
        nullptr, prior_d.ptr<float>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto prior_v = prior_d.cpu().to_vector();
    EXPECT_NEAR(prior_v[10 * W + 10], 3.0f / grid.ray_length(10, 10), 1e-4f); // 255 solid
    EXPECT_NEAR(prior_v[16 * W + 24], 4.0f / grid.ray_length(24, 16), 1e-4f); // 255 depth edge
    EXPECT_NEAR(prior_v[0], 3.0f / grid.ray_length(0, 0), 1e-4f);             // 255 border
    EXPECT_NEAR(prior_v[32 * W + 10], -3.0f / grid.ray_length(10, 32), 1e-4f); // 192 transition (signed negative)
    EXPECT_FLOAT_EQ(prior_v[32 * W + 16], 0.0f);                              // 128 sky
    EXPECT_FLOAT_EQ(prior_v[32 * W + 22], 0.0f);                              // 0 ignore
    EXPECT_FLOAT_EQ(prior_v[36 * W + 36], 0.0f);                              // pixel_weight == 0
}

TEST(Phase1PhotometricTest, BehindSurfaceBackwardExactAndDualKernelParity) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int kW = 16;
    constexpr int kH = 16;
    Camera cam(
        Tensor::eye(3, Device::CPU),
        Tensor::zeros({3}, Device::CPU),
        32.0f, 32.0f, 8.0f, 8.0f,
        Tensor{}, Tensor{},
        geosun::splat::core::CameraModelType::PINHOLE,
        "behind_test.png",
        {}, {}, kW, kH, 0, 0);

    // Front physical surface at z=2.0m (sigma_px~7.95px), back reflection ghost at z=3.5m (sigma_px~0.92px inside core).
    auto make_two_splats = [](const float front_logit_opac, const float back_logit_opac) {
        return SplatData(
            0,
            Tensor::from_vector({0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 3.5f}, {2, 3}, Device::CUDA),
            Tensor::from_vector({0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, {2, 1, 3}, Device::CUDA),
            Tensor::empty({2, 0, 3}, Device::CUDA),
            Tensor::from_vector({-0.7f, -0.7f, -2.5f, -2.3f, -2.3f, -2.5f}, {2, 3}, Device::CUDA),
            Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {2, 4}, Device::CUDA),
            Tensor::from_vector({front_logit_opac, back_logit_opac}, {2, 1}, Device::CUDA),
            1.0f);
    };

    Tensor bg = Tensor::zeros({3}, Device::CUDA);
    const Tensor zero_img = Tensor::zeros({3, kH, kW}, Device::CUDA);
    const Tensor zero_alpha = Tensor::zeros({kH, kW}, Device::CUDA);
    const Tensor zero_depth = Tensor::zeros({kH, kW}, Device::CUDA);
    const Tensor zero_depth_sq = Tensor::zeros({kH, kW}, Device::CUDA);
    const Tensor zero_normal = Tensor::zeros({3, kH, kW}, Device::CUDA);
    const Tensor bk_lim = Tensor::full({kH, kW}, 2.5f, Device::CUDA, DataType::Float32);
    const Tensor bk_wt = Tensor::full({kH, kW}, 0.01f, Device::CUDA, DataType::Float32);

    // 1) Half-transparent front surface + behind-surface ghost -> front gets negative opacity grad (seal!),
    //    back gets positive opacity grad (suppress!), and subtile splat kernel matches per-pixel fallback kernel.
    {
        auto splats_sub = make_two_splats(0.0f, 0.0f); // sigmoid(0)=0.5
        AdamOptimizer opt_sub(splats_sub, AdamConfig{});
        opt_sub.allocate_gradients();
        opt_sub.zero_grad(0);

        auto fwd = gsplat_rasterize_forward(
            cam, splats_sub, bg, 0, 0, 0, 0, 1.0f,
            GsplatRenderMode::RGB_D_N, true);
        ASSERT_TRUE(fwd.has_value()) << fwd.error();

        // Run per-pixel fallback kernel BEFORE gsplat_rasterize_backward frees fwd->second arena buffers.
        const auto& ctx = fwd->second;
        Tensor v_means = Tensor::zeros({2, 3}, Device::CUDA);
        Tensor v_quats = Tensor::zeros({2, 4}, Device::CUDA);
        Tensor v_scales = Tensor::zeros({2, 3}, Device::CUDA);
        Tensor v_colors = Tensor::zeros({2, ctx.channels}, Device::CUDA);
        Tensor v_opac = Tensor::zeros({2}, Device::CUDA);
        Tensor zero_grad_rgb = Tensor::zeros({3, kH, kW}, Device::CUDA);
        Tensor zero_grad_d = Tensor::zeros({kH, kW}, Device::CUDA);
        Tensor zero_grad_n = Tensor::zeros({3, kH, kW}, Device::CUDA);
        Tensor zero_grad_d2 = Tensor::zeros({kH, kW}, Device::CUDA);
        gsplat_lfs::RenderGradPlanes gp{
            zero_grad_rgb.ptr<float>(), zero_grad_d.ptr<float>(),
            zero_grad_n.ptr<float>(), zero_grad_d2.ptr<float>()};
        Tensor distrust = Tensor::from_vector({0.0f, 1.0f}, {2}, Device::CUDA);
        Tensor front_pix = Tensor::zeros({2}, Device::CUDA);
        Tensor back_pix = Tensor::zeros({2}, Device::CUDA);
        Tensor front_sub = Tensor::zeros({2}, Device::CUDA);
        Tensor back_sub = Tensor::zeros({2}, Device::CUDA);

        gsplat_lfs::ExtraDepthBwd ed{};
        ed.behind_surface_limit = bk_lim.ptr<float>();
        ed.behind_surface_weight = bk_wt.ptr<float>();
        ed.behind_distrust = distrust.ptr<float>();
        ed.behind_step_front = front_pix.ptr<float>();
        ed.behind_step_back = back_pix.ptr<float>();
        ed.value_only_depth_channel = true;
        ed.value_only_normal_grad = true;
        ed.value_only_median_alpha = true;

        Tensor blend_peak_pix = Tensor::zeros({2}, Device::CUDA);
        Tensor blend_peak_sub = Tensor::zeros({2}, Device::CUDA);

        gsplat_lfs::rasterize_to_pixels_from_world_3dgs_bwd(
            ctx.means.ptr<float>(), ctx.quats.ptr<float>(), ctx.scales.ptr<float>(),
            ctx.colors_ptr, ctx.opacities.ptr<float>(),
            bg.ptr<float>(), nullptr, nullptr,
            ctx.compensations_ptr, ctx.dilations_ptr,
            1u, ctx.N, static_cast<uint32_t>(ctx.n_sort), ctx.channels,
            ctx.image_width, ctx.image_height, ctx.tile_size,
            ctx.viewmat_ptr, nullptr, ctx.K_ptr,
            ctx.camera_model, ::UnscentedTransformParameters{}, ctx.shutter_type,
            ctx.radial_ptr, ctx.tangential_ptr, ctx.thin_prism_ptr,
            ctx.tile_offsets_ptr, ctx.flatten_ids_ptr,
            ctx.render_alphas_ptr, ctx.last_ids_ptr,
            nullptr, zero_alpha.ptr<float>(),
            v_means.ptr<float>(), v_quats.ptr<float>(), v_scales.ptr<float>(),
            v_colors.ptr<float>(), v_opac.ptr<float>(),
            nullptr, nullptr, nullptr, nullptr, nullptr,
            ctx.stream, gsplat_lfs::TileRange{}, gsplat_lfs::ScreenFootprint{},
            {}, blend_peak_pix.ptr<float>(), gp, false, ed, ctx.vis_gids_ptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto pix_opac = v_opac.cpu().to_vector();
        const auto bp_pix = blend_peak_pix.cpu().to_vector();
        const auto sf_pix = front_pix.cpu().to_vector();
        const auto sb_pix = back_pix.cpu().to_vector();

        gsplat_rasterize_backward(
            fwd->second, zero_img, zero_alpha, splats_sub, opt_sub, {}, {}, {},
            zero_depth, zero_normal, 0.f, {}, blend_peak_sub, zero_depth_sq, -1,
            Tensor{}, Tensor{}, Tensor{}, Tensor{}, true, bk_lim, bk_wt, distrust, front_sub, back_sub);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto sub_opac = opt_sub.get_grad(ParamType::Opacity).cpu().to_vector();
        const auto sub_means_grad = opt_sub.get_grad(ParamType::Means).cpu().to_vector();
        const auto sub_scale_grad = opt_sub.get_grad(ParamType::Scaling).cpu().to_vector();
        const auto bp_sub = blend_peak_sub.cpu().to_vector();
        const auto sf_sub = front_sub.cpu().to_vector();
        const auto sb_sub = back_sub.cpu().to_vector();

        EXPECT_LT(sub_opac[0], -1e-4f); // Front wall pushed toward opaque to occlude confirmed ghost
        EXPECT_GT(sub_opac[1], 1e-3f);  // Confirmed behind-only ghost strongly suppressed
        EXPECT_NEAR(sub_opac[0], pix_opac[0], 1e-5f);
        EXPECT_NEAR(sub_opac[1], pix_opac[1], 1e-5f);
        // Opacity-only behind-surface and sealing grads: zero spatial/scale repulsion on both splats.
        for (int k = 0; k < 6; ++k) {
            EXPECT_NEAR(sub_means_grad[k], 0.0f, 1e-6f);
            EXPECT_NEAR(sub_scale_grad[k], 0.0f, 1e-6f);
        }
        // Front-only blend_peak: front splat gets real fac, confirmed behind ghost stays capped at dead threshold.
        EXPECT_GT(bp_pix[0], 0.1f);
        EXPECT_NEAR(bp_pix[1], gsplat_lfs::kBehindDeadBlendPeak, 1e-7f);
        EXPECT_NEAR(bp_sub[0], bp_pix[0], 1e-5f);
        EXPECT_NEAR(bp_sub[1], bp_pix[1], 1e-7f);
        // Even with distrust=[1, 1], a front splat (!is_behind_surface) must keep real blend_peak.
        {
            auto splats_front_trusted = make_two_splats(0.0f, 0.0f);
            AdamOptimizer opt_ft(splats_front_trusted, AdamConfig{});
            opt_ft.allocate_gradients();
            opt_ft.zero_grad(0);
            auto fwd_ft = gsplat_rasterize_forward(
                cam, splats_front_trusted, bg, 0, 0, 0, 0, 1.0f,
                GsplatRenderMode::RGB_D_N, true);
            ASSERT_TRUE(fwd_ft.has_value()) << fwd_ft.error();
            Tensor distrust_both_ft = Tensor::from_vector({1.0f, 1.0f}, {2}, Device::CUDA);
            Tensor bp_ft = Tensor::zeros({2}, Device::CUDA);
            Tensor sf_ft = Tensor::zeros({2}, Device::CUDA);
            Tensor sb_ft = Tensor::zeros({2}, Device::CUDA);
            gsplat_rasterize_backward(
                fwd_ft->second, zero_img, zero_alpha, splats_front_trusted, opt_ft, {}, {}, {},
                zero_depth, zero_normal, 0.f, {}, bp_ft, zero_depth_sq, -1,
                Tensor{}, Tensor{}, Tensor{}, Tensor{}, true, bk_lim, bk_wt, distrust_both_ft, sf_ft, sb_ft);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto bp_ft_v = bp_ft.cpu().to_vector();
            EXPECT_GT(bp_ft_v[0], 0.1f);
            EXPECT_NEAR(bp_ft_v[1], gsplat_lfs::kBehindDeadBlendPeak, 1e-7f);
        }
        // Free-space floater protection: splat at z=1.0m < fs_lim(1.5m) in front of z=2.0m wall & z=3.5m ghost
        // must NOT be boosted by front-wall sealing (opacity grad > 0).
        {
            SplatData splats_fs(
                0,
                Tensor::from_vector({0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 3.5f}, {3, 3}, Device::CUDA),
                Tensor::zeros({3, 1, 3}, Device::CUDA),
                Tensor::empty({3, 0, 3}, Device::CUDA),
                Tensor::from_vector({-1.4f, -1.4f, -2.5f, -0.7f, -0.7f, -2.5f, -2.3f, -2.3f, -2.5f}, {3, 3}, Device::CUDA),
                Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f}, {3, 4}, Device::CUDA),
                Tensor::zeros({3, 1}, Device::CUDA),
                1.0f);
            AdamOptimizer opt_fs(splats_fs, AdamConfig{});
            opt_fs.allocate_gradients();
            opt_fs.zero_grad(0);
            auto fwd_fs = gsplat_rasterize_forward(
                cam, splats_fs, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
            ASSERT_TRUE(fwd_fs.has_value()) << fwd_fs.error();
            const Tensor fs_lim_t = Tensor::full({kH, kW}, 1.5f, Device::CUDA, DataType::Float32);
            const Tensor fs_wt_t = Tensor::full({kH, kW}, 0.001f, Device::CUDA, DataType::Float32);
            const Tensor distrust3 = Tensor::from_vector({0.0f, 0.0f, 1.0f}, {3}, Device::CUDA);
            Tensor sf3 = Tensor::zeros({3}, Device::CUDA);
            Tensor sb3 = Tensor::zeros({3}, Device::CUDA);
            gsplat_rasterize_backward(
                fwd_fs->second, zero_img, zero_alpha, splats_fs, opt_fs, {}, {}, {},
                zero_depth, zero_normal, 0.f, {}, {}, zero_depth_sq, -1,
                Tensor{}, fs_lim_t, fs_wt_t, Tensor{}, true, bk_lim, bk_wt, distrust3, sf3, sb3);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto op_fs = opt_fs.get_grad(ParamType::Opacity).cpu().to_vector();
            EXPECT_GT(op_fs[0], 0.0f); // Free-space floater suppressed, never sealed
            EXPECT_LT(op_fs[1], 0.0f); // Physical front surface sealed
            EXPECT_GT(op_fs[2], 0.0f); // Behind ghost suppressed
        }
        // Continuous front/behind mass accumulation (identical across per-pixel and subtile kernels).
        EXPECT_GT(sf_pix[0], 1.0f);
        EXPECT_FLOAT_EQ(sb_pix[0], 0.0f);
        EXPECT_FLOAT_EQ(sf_pix[1], 0.0f);
        EXPECT_GT(sb_pix[1], 0.05f);
        EXPECT_NEAR(sf_sub[0], sf_pix[0], 1e-4f);
        EXPECT_FLOAT_EQ(sb_sub[0], 0.0f);
        EXPECT_FLOAT_EQ(sf_sub[1], 0.0f);
        EXPECT_NEAR(sb_sub[1], sb_pix[1], 1e-4f);

        // 2) Adjacent-room protection: once front wall seals (alpha ~ 0.9975 -> T_back ~ 0.015),
        //    even confirmed distrust=1.0 gradient on back splat is attenuated by T (< 0.06x).
        auto splats_sealed = make_two_splats(6.0f, 0.0f); // sigmoid(6.0) ~= 0.9975
        AdamOptimizer opt_sealed(splats_sealed, AdamConfig{});
        opt_sealed.allocate_gradients();
        opt_sealed.zero_grad(0);
        auto fwd_sealed = gsplat_rasterize_forward(
            cam, splats_sealed, bg, 0, 0, 0, 0, 1.0f,
            GsplatRenderMode::RGB_D_N, true);
        ASSERT_TRUE(fwd_sealed.has_value()) << fwd_sealed.error();
        Tensor front_sealed = Tensor::zeros({2}, Device::CUDA);
        Tensor back_sealed = Tensor::zeros({2}, Device::CUDA);
        gsplat_rasterize_backward(
            fwd_sealed->second, zero_img, zero_alpha, splats_sealed, opt_sealed, {}, {}, {},
            zero_depth, zero_normal, 0.f, {}, {}, zero_depth_sq, -1,
            Tensor{}, Tensor{}, Tensor{}, Tensor{}, true, bk_lim, bk_wt, distrust, front_sealed, back_sealed);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto sealed_opac = opt_sealed.get_grad(ParamType::Opacity).cpu().to_vector();
        EXPECT_LT(std::abs(sealed_opac[1]), 0.06f * std::abs(sub_opac[1]));

        // 3) Trusted double-sided real surface protection (distrust = [0, 0], e.g. pillar Face B / pedestal back):
        //    zero suppression gradient and real blend_peak preserved on back splat, while
        //    unconditional solid front sealing still pushes semi-transparent front splat opaque.
        auto splats_trusted = make_two_splats(0.0f, 0.0f);
        AdamOptimizer opt_trusted(splats_trusted, AdamConfig{});
        opt_trusted.allocate_gradients();
        opt_trusted.zero_grad(0);
        auto fwd_trusted = gsplat_rasterize_forward(
            cam, splats_trusted, bg, 0, 0, 0, 0, 1.0f,
            GsplatRenderMode::RGB_D_N, true);
        ASSERT_TRUE(fwd_trusted.has_value()) << fwd_trusted.error();
        Tensor distrust_zero = Tensor::zeros({2}, Device::CUDA);
        Tensor front_trusted = Tensor::zeros({2}, Device::CUDA);
        Tensor back_trusted = Tensor::zeros({2}, Device::CUDA);
        Tensor bp_trusted = Tensor::zeros({2}, Device::CUDA);
        gsplat_rasterize_backward(
            fwd_trusted->second, zero_img, zero_alpha, splats_trusted, opt_trusted, {}, {}, {},
            zero_depth, zero_normal, 0.f, {}, bp_trusted, zero_depth_sq, -1,
            Tensor{}, Tensor{}, Tensor{}, Tensor{}, true, bk_lim, bk_wt, distrust_zero, front_trusted, back_trusted);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto trusted_opac = opt_trusted.get_grad(ParamType::Opacity).cpu().to_vector();
        const auto bp_tr = bp_trusted.cpu().to_vector();
        EXPECT_LT(trusted_opac[0], -1e-4f);
        EXPECT_NEAR(trusted_opac[1], 0.0f, 1e-6f);
        EXPECT_GT(bp_tr[1], 0.1f);

        // 4) Continuous behind_evidence EMA + sparse parity + confirmed ghost direct prune:
        //    row 0: double-sided pillar (alternating s_front=50 / s_back=2) -> distrust == 0, spared.
        //    row 1: behind ghost with 1% fringe (s_front=0.05, s_back=5.0 x12) -> distrust >= 0.92, pruned.
        //    row 2: behind ghost marked free -> prune skipped.
        //    row 3: second behind ghost (not free) -> pruned.
        //    row 4: unseen -> distrust == 0, spared.
        constexpr size_t kN = 5;
        Tensor mv_sf = Tensor::zeros({kN}, Device::CUDA);
        Tensor mv_sb = Tensor::zeros({kN}, Device::CUDA);
        Tensor mv_fe = Tensor::zeros({kN}, Device::CUDA);
        Tensor mv_be = Tensor::zeros({kN}, Device::CUDA);
        Tensor mv_oe = Tensor::zeros({kN}, Device::CUDA);
        Tensor mv_d = Tensor::zeros({kN}, Device::CUDA);

        Tensor sp_sf = Tensor::zeros({kN}, Device::CUDA);
        Tensor sp_sb = Tensor::zeros({kN}, Device::CUDA);
        Tensor sp_fe = Tensor::zeros({kN}, Device::CUDA);
        Tensor sp_be = Tensor::zeros({kN}, Device::CUDA);
        Tensor sp_oe = Tensor::zeros({kN}, Device::CUDA);
        Tensor sp_d = Tensor::zeros({kN}, Device::CUDA);
        std::vector<int32_t> vis_host = {0, 1, 2, 3};
        Tensor vis_ids = Tensor::empty({4}, Device::CUDA, DataType::Int32);
        ASSERT_EQ(cudaMemcpy(vis_ids.ptr<int32_t>(), vis_host.data(), 4 * sizeof(int32_t), cudaMemcpyHostToDevice),
                  cudaSuccess);

        for (int step = 0; step < 14; ++step) {
            const float pillar_f = (step % 2 == 0) ? 50.0f : 0.0f;
            const float pillar_b = (step % 2 == 0) ? 0.0f : 2.0f;
            const std::vector<float> host_sf = {pillar_f, 0.05f, 0.05f, 0.05f, 0.0f};
            const std::vector<float> host_sb = {pillar_b, 5.00f, 5.00f, 5.00f, 0.0f};
            ASSERT_EQ(cudaMemcpy(mv_sf.ptr<float>(), host_sf.data(), kN * sizeof(float), cudaMemcpyHostToDevice),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpy(mv_sb.ptr<float>(), host_sb.data(), kN * sizeof(float), cudaMemcpyHostToDevice),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpy(sp_sf.ptr<float>(), host_sf.data(), kN * sizeof(float), cudaMemcpyHostToDevice),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpy(sp_sb.ptr<float>(), host_sb.data(), kN * sizeof(float), cudaMemcpyHostToDevice),
                      cudaSuccess);
            mrnf_strategy::launch_behind_evidence_update(
                mv_sf.ptr<float>(), mv_sb.ptr<float>(), mv_fe.ptr<float>(), mv_be.ptr<float>(),
                mv_oe.ptr<float>(), mv_d.ptr<float>(), 0.92f, 0.92f, 0.85f, kN);
            mrnf_strategy::launch_behind_evidence_update_sparse(
                sp_sf.ptr<float>(), sp_sb.ptr<float>(), sp_fe.ptr<float>(), sp_be.ptr<float>(),
                sp_oe.ptr<float>(), sp_d.ptr<float>(), 0.92f, 0.92f, 0.85f, kN,
                vis_ids.ptr<int32_t>(), 4);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto d_dense = mv_d.cpu().to_vector();
        const auto oe_dense = mv_oe.cpu().to_vector();
        const auto d_sparse = sp_d.cpu().to_vector();
        EXPECT_FLOAT_EQ(d_dense[0], 0.0f);
        EXPECT_GE(d_dense[1], 0.92f);
        EXPECT_GE(oe_dense[1], 0.82f);
        EXPECT_FLOAT_EQ(d_dense[4], 0.0f);
        for (size_t i = 0; i < kN; ++i) {
            EXPECT_NEAR(d_sparse[i], d_dense[i], 1e-6f);
        }
        // Symmetric decay bias check + log1p close-up compression + tiny-grazing obs_ema resistance:
        {
            Tensor b_sf = Tensor::from_vector({5000.0f, 0.002f}, {2}, Device::CUDA);
            Tensor b_sb = Tensor::from_vector({0.0f, 0.002f}, {2}, Device::CUDA);
            Tensor b_fe = Tensor::zeros({2}, Device::CUDA);
            Tensor b_be = Tensor::zeros({2}, Device::CUDA);
            Tensor b_oe = Tensor::zeros({2}, Device::CUDA);
            Tensor b_d = Tensor::zeros({2}, Device::CUDA);
            mrnf_strategy::launch_behind_evidence_update(
                b_sf.ptr<float>(), b_sb.ptr<float>(), b_fe.ptr<float>(), b_be.ptr<float>(),
                b_oe.ptr<float>(), b_d.ptr<float>(), 0.92f, 0.92f, 0.85f, 2);
            for (int step = 0; step < 11; ++step) {
                const std::vector<float> sf_next = {0.0f, 0.002f};
                const std::vector<float> sb_next = {step < 4 ? 5.0f : 0.0f, 0.002f};
                ASSERT_EQ(cudaMemcpy(b_sf.ptr<float>(), sf_next.data(), 2 * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(b_sb.ptr<float>(), sb_next.data(), 2 * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
                mrnf_strategy::launch_behind_evidence_update(
                    b_sf.ptr<float>(), b_sb.ptr<float>(), b_fe.ptr<float>(), b_be.ptr<float>(),
                    b_oe.ptr<float>(), b_d.ptr<float>(), 0.92f, 0.92f, 0.85f, 2);
            }
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto fe_v = b_fe.cpu().to_vector();
            const auto be_v = b_be.cpu().to_vector();
            const auto oe_v = b_oe.cpu().to_vector();
            EXPECT_LT(fe_v[0], 0.55f);            // log1p(5000) capped (~0.488), cannot outweigh views by 100x
            EXPECT_GT(be_v[0], fe_v[0]);          // 4 normal 5px behind views already outweigh one 5000px close-up
            EXPECT_NEAR(fe_v[1], be_v[1], 1e-6f); // Symmetric decay -> zero bias
            EXPECT_LT(oe_v[1], 0.82f);         // Tiny 0.004 grazing mass cannot mature to direct-prune threshold
        }

        Tensor prune_mask = Tensor::zeros_bool({kN}, Device::CUDA);
        Tensor free_mask = Tensor::zeros_bool({kN}, Device::CUDA);
        const uint8_t free_host[kN] = {0, 0, 1, 0, 0};
        ASSERT_EQ(cudaMemcpy(free_mask.ptr<bool>(), free_host, kN, cudaMemcpyHostToDevice), cudaSuccess);
        mrnf_strategy::launch_mark_behind_ghost_prune(
            mv_d.ptr<float>(), mv_oe.ptr<float>(), 0.92f, 0.82f, kN, prune_mask.ptr<bool>(),
            nullptr, free_mask.ptr<bool>());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        uint8_t pruned_host[kN] = {};
        ASSERT_EQ(cudaMemcpy(pruned_host, prune_mask.ptr<bool>(), kN, cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(pruned_host[0], 0u);
        EXPECT_EQ(pruned_host[1], 1u);
        EXPECT_EQ(pruned_host[2], 0u);
        EXPECT_EQ(pruned_host[3], 1u);
        EXPECT_EQ(pruned_host[4], 0u);

        // 5) RefineRowSnapshot order regression: for_each_gaussian_row() runs immediately BEFORE
        //    MRNF::post_backward() inside post_backward_or_undo() and MUST NOT clear step_front/back!
        SplatData mrnf_splats(
            0,
            Tensor::zeros({4, 3}, Device::CUDA),
            Tensor::zeros({4, 1, 3}, Device::CUDA),
            Tensor::empty({4, 0, 3}, Device::CUDA),
            Tensor::full({4, 3}, -3.0f, Device::CUDA),
            Tensor::from_vector(
                std::vector<float>{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f,
                                   1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f},
                {4, 4}, Device::CUDA),
            Tensor::zeros({4, 1}, Device::CUDA),
            1.0f);
        auto mrnf_opt = param::OptimizationParameters::mrnf_defaults();
        mrnf_opt.iterations = 1000;
        MRNF mrnf(mrnf_splats);
        mrnf.initialize(mrnf_opt);
        auto bufs = mrnf.behind_distrust_buffers(10);
        ASSERT_TRUE(bufs.distrust.is_valid());
        ASSERT_TRUE(bufs.step_front.is_valid());
        ASSERT_TRUE(bufs.step_back.is_valid());
        EXPECT_EQ(bufs.distrust.dtype(), DataType::Float32);
        EXPECT_EQ(bufs.step_front.dtype(), DataType::Float32);
        EXPECT_EQ(bufs.step_back.dtype(), DataType::Float32);
        EXPECT_EQ(bufs.distrust.numel(), 4u);

        RenderOutput empty_ro{};
        for (int step = 0; step < 14; ++step) {
            const float pillar_f = (step % 2 == 0) ? 50.0f : 0.0f;
            const float pillar_b = (step % 2 == 0) ? 0.0f : 2.0f;
            const std::vector<float> h_sf = {pillar_f, 0.05f, 0.0f, 0.0f};
            const std::vector<float> h_sb = {pillar_b, 5.00f, 0.0f, 0.0f};
            ASSERT_EQ(cudaMemcpy(bufs.step_front.ptr<float>(), h_sf.data(), 4 * sizeof(float), cudaMemcpyHostToDevice),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpy(bufs.step_back.ptr<float>(), h_sb.data(), 4 * sizeof(float), cudaMemcpyHostToDevice),
                      cudaSuccess);
            mrnf.for_each_gaussian_row([](Tensor&) {});
            mrnf.post_backward(10 + step, empty_ro);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto d_mrnf = bufs.distrust.cpu().to_vector();
        EXPECT_FLOAT_EQ(d_mrnf[0], 0.0f);
        EXPECT_GE(d_mrnf[1], 0.92f);

        // 6) Glass / sharp-edge negative sentinel (bk_lim == -1.0f, bk_wt == 0.0f) parity:
        //    Even with distrust=[1, 1], both splats get ZERO opacity gradient, both credit step_front > 0,
        //    step_back == 0, and per-pixel vs subtile kernels match.
        auto splats_glass = make_two_splats(0.0f, 0.0f);
        AdamOptimizer opt_glass(splats_glass, AdamConfig{});
        opt_glass.allocate_gradients();
        opt_glass.zero_grad(0);
        auto fwd_glass = gsplat_rasterize_forward(
            cam, splats_glass, bg, 0, 0, 0, 0, 1.0f,
            GsplatRenderMode::RGB_D_N, true);
        ASSERT_TRUE(fwd_glass.has_value()) << fwd_glass.error();

        const auto& ctx_gl = fwd_glass->second;
        Tensor bk_lim_neg = Tensor::full({kH, kW}, -1.0f, Device::CUDA, DataType::Float32);
        Tensor bk_wt_zero = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
        Tensor distrust_both = Tensor::from_vector({1.0f, 1.0f}, {2}, Device::CUDA);
        Tensor gl_front_pix = Tensor::zeros({2}, Device::CUDA);
        Tensor gl_back_pix = Tensor::zeros({2}, Device::CUDA);
        Tensor gl_front_sub = Tensor::zeros({2}, Device::CUDA);
        Tensor gl_back_sub = Tensor::zeros({2}, Device::CUDA);
        Tensor gl_v_means = Tensor::zeros({2, 3}, Device::CUDA);
        Tensor gl_v_quats = Tensor::zeros({2, 4}, Device::CUDA);
        Tensor gl_v_scales = Tensor::zeros({2, 3}, Device::CUDA);
        Tensor gl_v_colors = Tensor::zeros({2, ctx_gl.channels}, Device::CUDA);
        Tensor gl_v_opac = Tensor::zeros({2}, Device::CUDA);
        Tensor gl_z_rgb = Tensor::zeros({3, kH, kW}, Device::CUDA);
        Tensor gl_z_d = Tensor::zeros({kH, kW}, Device::CUDA);
        Tensor gl_z_n = Tensor::zeros({3, kH, kW}, Device::CUDA);
        Tensor gl_z_d2 = Tensor::zeros({kH, kW}, Device::CUDA);
        gsplat_lfs::RenderGradPlanes gp_gl{
            gl_z_rgb.ptr<float>(), gl_z_d.ptr<float>(),
            gl_z_n.ptr<float>(), gl_z_d2.ptr<float>()};
        gsplat_lfs::ExtraDepthBwd ed_gl{};
        ed_gl.behind_surface_limit = bk_lim_neg.ptr<float>();
        ed_gl.behind_surface_weight = bk_wt_zero.ptr<float>();
        ed_gl.behind_distrust = distrust_both.ptr<float>();
        ed_gl.behind_step_front = gl_front_pix.ptr<float>();
        ed_gl.behind_step_back = gl_back_pix.ptr<float>();
        ed_gl.value_only_depth_channel = true;
        ed_gl.value_only_normal_grad = true;
        ed_gl.value_only_median_alpha = true;

        gsplat_lfs::rasterize_to_pixels_from_world_3dgs_bwd(
            ctx_gl.means.ptr<float>(), ctx_gl.quats.ptr<float>(), ctx_gl.scales.ptr<float>(),
            ctx_gl.colors_ptr, ctx_gl.opacities.ptr<float>(),
            bg.ptr<float>(), nullptr, nullptr,
            ctx_gl.compensations_ptr, ctx_gl.dilations_ptr,
            1u, ctx_gl.N, static_cast<uint32_t>(ctx_gl.n_sort), ctx_gl.channels,
            ctx_gl.image_width, ctx_gl.image_height, ctx_gl.tile_size,
            ctx_gl.viewmat_ptr, nullptr, ctx_gl.K_ptr,
            ctx_gl.camera_model, ::UnscentedTransformParameters{}, ctx_gl.shutter_type,
            ctx_gl.radial_ptr, ctx_gl.tangential_ptr, ctx_gl.thin_prism_ptr,
            ctx_gl.tile_offsets_ptr, ctx_gl.flatten_ids_ptr,
            ctx_gl.render_alphas_ptr, ctx_gl.last_ids_ptr,
            nullptr, zero_alpha.ptr<float>(),
            gl_v_means.ptr<float>(), gl_v_quats.ptr<float>(), gl_v_scales.ptr<float>(),
            gl_v_colors.ptr<float>(), gl_v_opac.ptr<float>(),
            nullptr, nullptr, nullptr, nullptr, nullptr,
            ctx_gl.stream, gsplat_lfs::TileRange{}, gsplat_lfs::ScreenFootprint{},
            {}, nullptr, gp_gl, false, ed_gl, ctx_gl.vis_gids_ptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto gl_sf_pix = gl_front_pix.cpu().to_vector();
        const auto gl_sb_pix = gl_back_pix.cpu().to_vector();
        const auto gl_op_pix = gl_v_opac.cpu().to_vector();

        gsplat_rasterize_backward(
            fwd_glass->second, zero_img, zero_alpha, splats_glass, opt_glass, {}, {}, {},
            zero_depth, zero_normal, 0.f, {}, {}, zero_depth_sq, -1,
            Tensor{}, Tensor{}, Tensor{}, Tensor{}, true, bk_lim_neg, bk_wt_zero, distrust_both,
            gl_front_sub, gl_back_sub);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto gl_sf_sub = gl_front_sub.cpu().to_vector();
        const auto gl_sb_sub = gl_back_sub.cpu().to_vector();
        const auto gl_op_sub = opt_glass.get_grad(ParamType::Opacity).cpu().to_vector();

        EXPECT_NEAR(gl_op_pix[0], 0.0f, 1e-6f);
        EXPECT_NEAR(gl_op_pix[1], 0.0f, 1e-6f);
        EXPECT_NEAR(gl_op_sub[0], 0.0f, 1e-6f);
        EXPECT_NEAR(gl_op_sub[1], 0.0f, 1e-6f);
        EXPECT_GT(gl_sf_pix[0], 1.0f);
        EXPECT_GT(gl_sf_pix[1], 0.05f);
        EXPECT_FLOAT_EQ(gl_sb_pix[0], 0.0f);
        EXPECT_FLOAT_EQ(gl_sb_pix[1], 0.0f);
        EXPECT_NEAR(gl_sf_sub[0], gl_sf_pix[0], 1e-4f);
        EXPECT_NEAR(gl_sf_sub[1], gl_sf_pix[1], 1e-4f);
        EXPECT_FLOAT_EQ(gl_sb_sub[0], 0.0f);
        EXPECT_FLOAT_EQ(gl_sb_sub[1], 0.0f);
    }
}

TEST(Phase1PhotometricTest, BehindSurfaceLegacySolidOverridePreservesUpperKeepFrontCredit) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;

    constexpr int W = 12;
    constexpr int H = 12;
    const Tensor target = Tensor::full({H, W}, 0.30f, Device::CUDA, DataType::Float32); // 3.0 m
    // Legacy 3-band mask: all foreground=255, upper hemisphere legacy_solid_mask=0, lower=1.
    std::vector<uint8_t> override_h(static_cast<size_t>(W * H), 0u);
    for (int y = H / 2; y < H; ++y) {
        for (int x = 0; x < W; ++x)
            override_h[static_cast<size_t>(y * W + x)] = 1u;
    }
    Tensor mask_u8 = Tensor::full({H, W}, 255u, Device::CUDA, DataType::UInt8);
    Tensor override_dev = Tensor::empty({H, W}, Device::CUDA, DataType::UInt8);
    ASSERT_EQ(cudaMemcpy(override_dev.ptr<uint8_t>(), override_h.data(), override_h.size(), cudaMemcpyHostToDevice),
              cudaSuccess);

    Tensor fs_lim = Tensor::empty({H, W}, Device::CUDA, DataType::Float32);
    Tensor fs_w = Tensor::empty({H, W}, Device::CUDA, DataType::Float32);
    Tensor bk_lim = Tensor::empty({H, W}, Device::CUDA, DataType::Float32);
    Tensor bk_w = Tensor::empty({H, W}, Device::CUDA, DataType::Float32);

    launch_build_free_space_map(
        target.ptr<float>(), W, H, 10.0f, 0.0f, 0.08f,
        fs_lim.ptr<float>(), fs_w.ptr<float>(), nullptr, nullptr, nullptr, nullptr,
        0.50f, bk_lim.ptr<float>(), bk_w.ptr<float>(),
        mask_u8.ptr<uint8_t>(), nullptr, true, override_dev.ptr<uint8_t>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto lim = bk_lim.cpu().to_vector();
    const auto wt = bk_w.cpu().to_vector();
    // Upper hemisphere (y=3, x=6): Keep=255 -> -1.0f front credit, 0 behind penalty.
    EXPECT_FLOAT_EQ(lim[3 * W + 6], -1.0f);
    EXPECT_FLOAT_EQ(wt[3 * W + 6], 0.0f);
    // Lower hemisphere (y=9, x=6): solid_override=1 -> positive behind limit & weight.
    EXPECT_NEAR(lim[9 * W + 6], 3.105f, 1e-4f);
    EXPECT_GT(wt[9 * W + 6], 0.0f);

    // Bool mask must use solid_mask_is_band=false (nonzero=Keep & Solid).
    Tensor mask_bool = Tensor::zeros_bool({H, W}, Device::CUDA);
    mask_bool.slice(0, 2, 10).slice(1, 2, 10).fill_(true);
    launch_build_free_space_map(
        target.ptr<float>(), W, H, 10.0f, 0.0f, 0.08f,
        fs_lim.ptr<float>(), fs_w.ptr<float>(), nullptr, nullptr, nullptr, nullptr,
        0.50f, bk_lim.ptr<float>(), bk_w.ptr<float>(),
        mask_bool.ptr<uint8_t>(), nullptr, false, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto lim_b = bk_lim.cpu().to_vector();
    EXPECT_NEAR(lim_b[6 * W + 6], 3.105f, 1e-4f);
}

TEST(Phase1PhotometricTest, MrnfBehindStateCheckpointRoundTrip) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    auto make_splats = []() {
        return SplatData(
            0,
            Tensor::zeros({4, 3}, Device::CUDA),
            Tensor::zeros({4, 1, 3}, Device::CUDA),
            Tensor::empty({4, 0, 3}, Device::CUDA),
            Tensor::full({4, 3}, -3.0f, Device::CUDA),
            Tensor::from_vector(
                {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f},
                {4, 4}, Device::CUDA),
            Tensor::zeros({4, 1}, Device::CUDA),
            1.0f);
    };

    param::TrainingParameters params;
    params.optimization = param::OptimizationParameters::mrnf_defaults();
    params.optimization.iterations = 2000;

    auto s1 = make_splats();
    MRNF mrnf1(s1);
    mrnf1.initialize(params.optimization);
    auto bufs = mrnf1.behind_distrust_buffers(10);
    RenderOutput empty_ro{};
    for (int step = 0; step < 14; ++step) {
        const std::vector<float> h_sf = {50.0f, 0.05f, 0.0f, 0.0f};
        const std::vector<float> h_sb = {0.0f, 5.0f, 0.0f, 0.0f};
        ASSERT_EQ(cudaMemcpy(bufs.step_front.ptr<float>(), h_sf.data(), 16, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(bufs.step_back.ptr<float>(), h_sb.data(), 16, cudaMemcpyHostToDevice), cudaSuccess);
        mrnf1.post_backward(10 + step, empty_ro);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto d_before = bufs.distrust.cpu().to_vector();
    ASSERT_GE(d_before[1], 0.92f);

    std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
    const auto ser = serialize_checkpoint(ss, 24, mrnf1, params, nullptr, nullptr, nullptr);
    ASSERT_TRUE(ser.has_value()) << ser.error().detail();

    auto s2 = make_splats();
    MRNF mrnf2(s2);
    param::TrainingParameters params2 = params;
    mrnf2.initialize(params2.optimization);
    ss.clear();
    ss.seekg(0, std::ios::beg);
    const auto loaded = load_checkpoint(ss, ser->bytes, mrnf2, params2, nullptr, nullptr, nullptr);
    ASSERT_TRUE(loaded.has_value()) << loaded.error();
    auto bufs2 = mrnf2.behind_distrust_buffers(25);
    const auto d_after = bufs2.distrust.cpu().to_vector();
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_NEAR(d_after[i], d_before[i], 1e-6f);
    }

    // Channel B veto survives v4 checkpoint round-trip: 3 confirm steps on row 0 before 20 behind-only steps
    // keeps row 0 distrust == 0 across reload.
    auto s3 = make_splats();
    MRNF mrnf3(s3);
    mrnf3.initialize(params.optimization);
    auto bufs3 = mrnf3.behind_distrust_buffers(10);
    for (int step = 0; step < 3; ++step) {
        const std::vector<float> h_sc = {0.5f, 0.0f, 0.0f, 0.0f};
        ASSERT_EQ(cudaMemcpy(bufs3.step_confirm.ptr<float>(), h_sc.data(), 16, cudaMemcpyHostToDevice), cudaSuccess);
        mrnf3.post_backward(10 + step, empty_ro);
    }
    std::stringstream ss_v4(std::ios::in | std::ios::out | std::ios::binary);
    const auto ser_v4 = serialize_checkpoint(ss_v4, 15, mrnf3, params, nullptr, nullptr, nullptr);
    ASSERT_TRUE(ser_v4.has_value()) << ser_v4.error().detail();

    auto s4 = make_splats();
    MRNF mrnf4(s4);
    param::TrainingParameters params4 = params;
    mrnf4.initialize(params4.optimization);
    ss_v4.clear();
    ss_v4.seekg(0, std::ios::beg);
    const auto loaded_v4 = load_checkpoint(ss_v4, ser_v4->bytes, mrnf4, params4, nullptr, nullptr, nullptr);
    ASSERT_TRUE(loaded_v4.has_value()) << loaded_v4.error();
    auto bufs4 = mrnf4.behind_distrust_buffers(16);
    for (int step = 0; step < 20; ++step) {
        const std::vector<float> h_sf = {0.0f, 0.0f, 0.0f, 0.0f};
        const std::vector<float> h_sb = {5.0f, 5.0f, 0.0f, 0.0f};
        ASSERT_EQ(cudaMemcpy(bufs4.step_front.ptr<float>(), h_sf.data(), 16, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(bufs4.step_back.ptr<float>(), h_sb.data(), 16, cudaMemcpyHostToDevice), cudaSuccess);
        mrnf4.post_backward(16 + step, empty_ro);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto d_v4 = bufs4.distrust.cpu().to_vector();
    EXPECT_FLOAT_EQ(d_v4[0], 0.0f);
    EXPECT_GE(d_v4[1], 0.92f);

    // Trailing-state v3 backward compatibility: loading v3 bytes (no behind_front_confirm vector) succeeds
    // and initializes front_confirm to zero.
    std::ostringstream ts_v4;
    mrnf1.serialize_trailing_state(ts_v4);
    std::string v3_blob = ts_v4.str();
    std::ostringstream confirm_field;
    const uint8_t one = 1u;
    confirm_field.write(reinterpret_cast<const char*>(&one), sizeof(one));
    confirm_field << Tensor::zeros({4}, Device::CUDA);
    const size_t confirm_bytes = confirm_field.str().size();
    ASSERT_GT(v3_blob.size(), sizeof(uint32_t) + confirm_bytes);
    const uint32_t v3_ver = 3u;
    std::memcpy(v3_blob.data(), &v3_ver, sizeof(v3_ver));
    v3_blob.resize(v3_blob.size() - confirm_bytes);

    auto s_v3 = make_splats();
    MRNF mrnf_v3(s_v3);
    mrnf_v3.initialize(params.optimization);
    std::istringstream ts_v3_in(v3_blob, std::ios::binary);
    EXPECT_NO_THROW(mrnf_v3.deserialize_trailing_state(ts_v3_in));
    auto bufs_v3 = mrnf_v3.behind_distrust_buffers(25);
    const auto d_v3 = bufs_v3.distrust.cpu().to_vector();
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_NEAR(d_v3[i], d_before[i], 1e-6f);
    }
}

TEST(Phase1PhotometricTest, BehindPriorFullTDetachAndDualKernelParity) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int kW = 16;
    constexpr int kH = 16;
    Camera cam(
        Tensor::eye(3, Device::CPU),
        Tensor::zeros({3}, Device::CPU),
        32.0f, 32.0f, 8.0f, 8.0f,
        Tensor{}, Tensor{},
        geosun::splat::core::CameraModelType::PINHOLE,
        "behind_prior_test.png",
        {}, {}, kW, kH, 0, 0);

    auto make_two_splats = [](const float front_logit_opac, const float back_logit_opac) {
        return SplatData(
            0,
            Tensor::from_vector({0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 3.5f}, {2, 3}, Device::CUDA),
            Tensor::from_vector({0.8f, 0.2f, 0.1f, 0.1f, 0.7f, 0.3f}, {2, 1, 3}, Device::CUDA),
            Tensor::empty({2, 0, 3}, Device::CUDA),
            Tensor::from_vector({-0.7f, -0.7f, -2.5f, -2.3f, -2.3f, -2.5f}, {2, 3}, Device::CUDA),
            Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {2, 4}, Device::CUDA),
            Tensor::from_vector({front_logit_opac, back_logit_opac}, {2, 1}, Device::CUDA),
            1.0f);
    };

    const Tensor bg = Tensor::zeros({3}, Device::CUDA);
    const Tensor zero_img = Tensor::zeros({3, kH, kW}, Device::CUDA);
    const Tensor zero_alpha = Tensor::zeros({kH, kW}, Device::CUDA);
    const Tensor zero_depth = Tensor::zeros({kH, kW}, Device::CUDA);
    const Tensor zero_depth_sq = Tensor::zeros({kH, kW}, Device::CUDA);
    const Tensor zero_normal = Tensor::zeros({3, kH, kW}, Device::CUDA);
    const Tensor prior_depth = Tensor::full({kH, kW}, 2.0f, Device::CUDA, DataType::Float32);

    // Case A: Phase 1-v8 external prior (v_d_vo, v_med, v_normal), depth_distortion v_depth,
    // and color_variance detach gates:
    // (has_behind_surface() && solid d_prior > 0 && (T < 0.25 || bk_lim < -1.5f)).
    {
        const Tensor grad_depth_vo = Tensor::full({kH, kW}, 0.10f, Device::CUDA, DataType::Float32);
        const Tensor grad_normal = Tensor::full({3, kH, kW}, 0.12f, Device::CUDA, DataType::Float32);
        const Tensor grad_median = Tensor::full({kH, kW}, 0.08f, Device::CUDA, DataType::Float32);
        const Tensor grad_img = Tensor::full({3, kH, kW}, 0.25f, Device::CUDA, DataType::Float32);
        const Tensor bk_wt_zero = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
        const Tensor bk_lim_zero = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
        const Tensor bk_lim_wall = Tensor::full({kH, kW}, 2.5f, Device::CUDA, DataType::Float32);
        const Tensor bk_lim_edge = Tensor::full({kH, kW}, -1.0f, Device::CUDA, DataType::Float32);
        const Tensor bk_lim_glass = Tensor::full({kH, kW}, -2.0f, Device::CUDA, DataType::Float32);
        const Tensor prior_transition = Tensor::full({kH, kW}, -2.0f, Device::CUDA, DataType::Float32);

        // A1: T_back ~ 0.39 >= 0.15, non-glass:
        //     external v_d_vo, v_med, normal, photometric RGB, and opacity ALL stay ACTIVE on back splat!
        {
            auto splats_hi = make_two_splats(0.45f, 0.0f);
            AdamOptimizer opt_hi(splats_hi, AdamConfig{});
            opt_hi.allocate_gradients();
            opt_hi.zero_grad(0);
            auto fwd_hi = gsplat_rasterize_forward(
                cam, splats_hi, const_cast<Tensor&>(bg), 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
            ASSERT_TRUE(fwd_hi.has_value()) << fwd_hi.error();
            const auto& ctx = fwd_hi->second;

            Tensor pm = Tensor::zeros({2, 3}, Device::CUDA);
            Tensor pq = Tensor::zeros({2, 4}, Device::CUDA);
            Tensor ps = Tensor::zeros({2, 3}, Device::CUDA);
            Tensor pc = Tensor::zeros({2, ctx.channels}, Device::CUDA);
            Tensor po = Tensor::zeros({2}, Device::CUDA);
            gsplat_lfs::RenderGradPlanes gp{
                grad_img.ptr<float>(), zero_depth.ptr<float>(),
                grad_normal.ptr<float>(), zero_depth_sq.ptr<float>()};
            gsplat_lfs::ExtraDepthBwd ed{};
            ed.prior_surface_depth = prior_depth.ptr<float>();
            ed.behind_surface_limit = bk_lim_zero.ptr<float>();
            ed.behind_surface_weight = bk_wt_zero.ptr<float>();
            ed.v_depth_value_only = grad_depth_vo.ptr<float>();
            ed.v_median_depth = grad_median.ptr<float>();
            ed.median_ids = ctx.median_ids_ptr;
            ed.median_deltas = ctx.median_deltas_ptr;
            gsplat_lfs::rasterize_to_pixels_from_world_3dgs_bwd(
                ctx.means.ptr<float>(), ctx.quats.ptr<float>(), ctx.scales.ptr<float>(),
                ctx.colors_ptr, ctx.opacities.ptr<float>(),
                bg.ptr<float>(), nullptr, nullptr,
                ctx.compensations_ptr, ctx.dilations_ptr,
                1u, ctx.N, static_cast<uint32_t>(ctx.n_sort), ctx.channels,
                ctx.image_width, ctx.image_height, ctx.tile_size,
                ctx.viewmat_ptr, nullptr, ctx.K_ptr,
                ctx.camera_model, ::UnscentedTransformParameters{}, ctx.shutter_type,
                ctx.radial_ptr, ctx.tangential_ptr, ctx.thin_prism_ptr,
                ctx.tile_offsets_ptr, ctx.flatten_ids_ptr,
                ctx.render_alphas_ptr, ctx.last_ids_ptr,
                nullptr, zero_alpha.ptr<float>(),
                pm.ptr<float>(), pq.ptr<float>(), ps.ptr<float>(),
                pc.ptr<float>(), po.ptr<float>(),
                nullptr, nullptr, nullptr, nullptr, nullptr,
                ctx.stream, gsplat_lfs::TileRange{}, gsplat_lfs::ScreenFootprint{},
                {}, nullptr, gp, false, ed, ctx.vis_gids_ptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto pm_v = pm.cpu().to_vector();
            const auto pc_v = pc.cpu().to_vector();
            const auto po_v = po.cpu().to_vector();
            const uint32_t ch = ctx.channels;

            gsplat_rasterize_backward(
                fwd_hi->second, grad_img, zero_alpha, splats_hi, opt_hi, {}, {}, {},
                zero_depth, grad_normal, 0.f, {}, {},
                zero_depth_sq, -1, grad_median, Tensor{}, Tensor{}, grad_depth_vo, false,
                bk_lim_zero, bk_wt_zero, Tensor{}, Tensor{}, Tensor{}, prior_depth, Tensor{});
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            const auto sm = opt_hi.get_grad(ParamType::Means).cpu().to_vector();
            const auto so = opt_hi.get_grad(ParamType::Opacity).cpu().to_vector();
            const auto ssh0 = opt_hi.get_grad(ParamType::Sh0).cpu().to_vector();
            EXPECT_GT(std::fabs(sm[5]), 1e-3f);
            EXPECT_NEAR(pm_v[5], sm[5], 1e-5f);
            EXPECT_GT(std::fabs(so[1]), 1e-3f);
            EXPECT_NEAR(po_v[1], so[1], 1e-5f);
            EXPECT_GT(std::fabs(ssh0[3]), 1e-3f);
            EXPECT_GT(std::fabs(pc_v[ch + 4]), 1e-3f);
        }

        // A1b: T_back ~ 0.10 < 0.15, non-glass (front logit = 2.20):
        //      (i) With behind_surface active (bk_lim_zero + bk_wt_zero): external v_d_vo, v_med, normal,
        //          and value_only_depth_channel detach (0.0f) on back splat, while RGB/opacity stay active;
        //      (ii) With has_behind_surface() == false (early training before fs_start): v_d_vo stays ACTIVE!
        {
            auto splats_ref = make_two_splats(2.20f, 0.0f);
            AdamOptimizer opt_ref(splats_ref, AdamConfig{});
            opt_ref.allocate_gradients();
            opt_ref.zero_grad(0);
            auto fwd_ref = gsplat_rasterize_forward(
                cam, splats_ref, const_cast<Tensor&>(bg), 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
            ASSERT_TRUE(fwd_ref.has_value()) << fwd_ref.error();
            gsplat_rasterize_backward(
                fwd_ref->second, zero_img, zero_alpha, splats_ref, opt_ref, {}, {}, {},
                zero_depth, zero_normal, 0.f, {}, {}, zero_depth_sq, -1, grad_median, Tensor{}, Tensor{},
                grad_depth_vo, false);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto ref_means = opt_ref.get_grad(ParamType::Means).cpu().to_vector();
            const auto ref_opac = opt_ref.get_grad(ParamType::Opacity).cpu().to_vector();

            // Early training (has_behind_surface() == false): v_d_vo is NOT detached even with prior_depth!
            {
                auto splats_early = make_two_splats(2.20f, 0.0f);
                AdamOptimizer opt_early(splats_early, AdamConfig{});
                opt_early.allocate_gradients();
                opt_early.zero_grad(0);
                auto fwd_early = gsplat_rasterize_forward(
                    cam, splats_early, const_cast<Tensor&>(bg), 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
                ASSERT_TRUE(fwd_early.has_value()) << fwd_early.error();
                gsplat_rasterize_backward(
                    fwd_early->second, zero_img, zero_alpha, splats_early, opt_early, {}, {}, {},
                    zero_depth, zero_normal, 0.f, {}, {},
                    zero_depth_sq, -1, grad_median, Tensor{}, Tensor{}, grad_depth_vo, false,
                    Tensor{}, Tensor{}, Tensor{}, Tensor{}, Tensor{}, prior_depth, Tensor{});
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                const auto early_means = opt_early.get_grad(ParamType::Means).cpu().to_vector();
                EXPECT_GT(std::fabs(early_means[5]), 1e-3f);
            }

            auto splats_sub = make_two_splats(2.20f, 0.0f);
            AdamOptimizer opt_sub(splats_sub, AdamConfig{});
            opt_sub.allocate_gradients();
            opt_sub.zero_grad(0);
            auto fwd = gsplat_rasterize_forward(
                cam, splats_sub, const_cast<Tensor&>(bg), 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
            ASSERT_TRUE(fwd.has_value()) << fwd.error();
            const auto& ctx = fwd->second;

            Tensor pix_means = Tensor::zeros({2, 3}, Device::CUDA);
            Tensor pix_quats = Tensor::zeros({2, 4}, Device::CUDA);
            Tensor pix_scales = Tensor::zeros({2, 3}, Device::CUDA);
            Tensor pix_colors = Tensor::zeros({2, ctx.channels}, Device::CUDA);
            Tensor pix_opac = Tensor::zeros({2}, Device::CUDA);
            Tensor bp_pix = Tensor::zeros({2}, Device::CUDA);
            gsplat_lfs::RenderGradPlanes gp{
                zero_img.ptr<float>(), zero_depth.ptr<float>(),
                zero_normal.ptr<float>(), zero_depth_sq.ptr<float>()};
            gsplat_lfs::ExtraDepthBwd ed{};
            ed.prior_surface_depth = prior_depth.ptr<float>();
            ed.behind_surface_limit = bk_lim_zero.ptr<float>();
            ed.behind_surface_weight = bk_wt_zero.ptr<float>();
            ed.v_depth_value_only = grad_depth_vo.ptr<float>();
            ed.v_median_depth = grad_median.ptr<float>();
            ed.median_ids = ctx.median_ids_ptr;
            ed.median_deltas = ctx.median_deltas_ptr;
            gsplat_lfs::rasterize_to_pixels_from_world_3dgs_bwd(
                ctx.means.ptr<float>(), ctx.quats.ptr<float>(), ctx.scales.ptr<float>(),
                ctx.colors_ptr, ctx.opacities.ptr<float>(),
                bg.ptr<float>(), nullptr, nullptr,
                ctx.compensations_ptr, ctx.dilations_ptr,
                1u, ctx.N, static_cast<uint32_t>(ctx.n_sort), ctx.channels,
                ctx.image_width, ctx.image_height, ctx.tile_size,
                ctx.viewmat_ptr, nullptr, ctx.K_ptr,
                ctx.camera_model, ::UnscentedTransformParameters{}, ctx.shutter_type,
                ctx.radial_ptr, ctx.tangential_ptr, ctx.thin_prism_ptr,
                ctx.tile_offsets_ptr, ctx.flatten_ids_ptr,
                ctx.render_alphas_ptr, ctx.last_ids_ptr,
                nullptr, zero_alpha.ptr<float>(),
                pix_means.ptr<float>(), pix_quats.ptr<float>(), pix_scales.ptr<float>(),
                pix_colors.ptr<float>(), pix_opac.ptr<float>(),
                nullptr, nullptr, nullptr, nullptr, nullptr,
                ctx.stream, gsplat_lfs::TileRange{}, gsplat_lfs::ScreenFootprint{},
                {}, bp_pix.ptr<float>(), gp, false, ed, ctx.vis_gids_ptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto p_means = pix_means.cpu().to_vector();
            const auto p_opac = pix_opac.cpu().to_vector();
            const auto p_bp = bp_pix.cpu().to_vector();

            Tensor bp_sub = Tensor::zeros({2}, Device::CUDA);
            gsplat_rasterize_backward(
                fwd->second, zero_img, zero_alpha, splats_sub, opt_sub, {}, {}, {},
                zero_depth, zero_normal, 0.f, {}, bp_sub,
                zero_depth_sq, -1, grad_median, Tensor{}, Tensor{}, grad_depth_vo, false,
                bk_lim_zero, bk_wt_zero, Tensor{}, Tensor{}, Tensor{}, prior_depth, Tensor{});
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            const auto s_means = opt_sub.get_grad(ParamType::Means).cpu().to_vector();
            const auto s_opac = opt_sub.get_grad(ParamType::Opacity).cpu().to_vector();
            const auto s_bp = bp_sub.cpu().to_vector();

            // Back splat depth grads (v_d_vo, v_med) detach at T < 0.15!
            for (int k = 0; k < 3; ++k) {
                EXPECT_NEAR(s_means[3 + k], 0.0f, 1e-6f);
                EXPECT_NEAR(p_means[3 + k], 0.0f, 1e-6f);
            }
            EXPECT_GT(s_bp[1], 0.01f);
            EXPECT_NEAR(s_bp[1], p_bp[1], 1e-5f);
            EXPECT_NEAR(s_opac[0], ref_opac[0], 1e-5f);
            EXPECT_NEAR(p_opac[0], s_opac[0], 1e-5f);
            for (int k = 0; k < 3; ++k) {
                EXPECT_NEAR(s_means[k], ref_means[k], 1e-5f);
                EXPECT_NEAR(p_means[k], s_means[k], 1e-5f);
            }

            // External normal channels (ch 4..6) detach at T < 0.15 on both kernels.
            auto sp_n = make_two_splats(2.20f, 0.0f);
            auto fwd_n = gsplat_rasterize_forward(
                cam, sp_n, const_cast<Tensor&>(bg), 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
            ASSERT_TRUE(fwd_n.has_value());
            const auto& cn = fwd_n->second;
            ASSERT_GE(cn.channels, 7u);
            auto run_normal_colors = [&](const float* prior_ptr) {
                Tensor pm = Tensor::zeros({2, 3}, Device::CUDA);
                Tensor pq = Tensor::zeros({2, 4}, Device::CUDA);
                Tensor ps = Tensor::zeros({2, 3}, Device::CUDA);
                Tensor pc = Tensor::zeros({2, cn.channels}, Device::CUDA);
                Tensor po = Tensor::zeros({2}, Device::CUDA);
                gsplat_lfs::RenderGradPlanes gp_n{
                    zero_img.ptr<float>(), zero_depth.ptr<float>(),
                    grad_normal.ptr<float>(), zero_depth_sq.ptr<float>()};
                gsplat_lfs::ExtraDepthBwd ed_n{};
                ed_n.prior_surface_depth = prior_ptr;
                ed_n.behind_surface_limit = bk_lim_zero.ptr<float>();
                ed_n.behind_surface_weight = bk_wt_zero.ptr<float>();
                ed_n.value_only_normal_grad = true;
                gsplat_lfs::rasterize_to_pixels_from_world_3dgs_bwd(
                    cn.means.ptr<float>(), cn.quats.ptr<float>(), cn.scales.ptr<float>(),
                    cn.colors_ptr, cn.opacities.ptr<float>(),
                    bg.ptr<float>(), nullptr, nullptr,
                    cn.compensations_ptr, cn.dilations_ptr,
                    1u, cn.N, static_cast<uint32_t>(cn.n_sort), cn.channels,
                    cn.image_width, cn.image_height, cn.tile_size,
                    cn.viewmat_ptr, nullptr, cn.K_ptr,
                    cn.camera_model, ::UnscentedTransformParameters{}, cn.shutter_type,
                    cn.radial_ptr, cn.tangential_ptr, cn.thin_prism_ptr,
                    cn.tile_offsets_ptr, cn.flatten_ids_ptr,
                    cn.render_alphas_ptr, cn.last_ids_ptr,
                    nullptr, zero_alpha.ptr<float>(),
                    pm.ptr<float>(), pq.ptr<float>(), ps.ptr<float>(),
                    pc.ptr<float>(), po.ptr<float>(),
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    cn.stream, gsplat_lfs::TileRange{}, gsplat_lfs::ScreenFootprint{},
                    {}, nullptr, gp_n, false, ed_n, cn.vis_gids_ptr);
                EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                return pc.cpu().to_vector();
            };
            const auto nc_ref = run_normal_colors(nullptr);
            const auto nc_prior = run_normal_colors(prior_depth.ptr<float>());
            for (int k = 4; k < 7; ++k) {
                EXPECT_GT(std::fabs(nc_ref[cn.channels + k]), 1e-4f);
                EXPECT_NEAR(nc_prior[cn.channels + k], 0.0f, 1e-6f);
                EXPECT_NEAR(nc_prior[k], nc_ref[k], 1e-5f);
            }
            GlobalArenaManager::instance().get_arena().end_frame(cn.frame_id, cn.stream);
        }

        // A1c: At T_back ~ 0.65 >= 0.15:
        //   - Non-glass pixel (bk_lim == 0): external v_d_vo, v_med, and normal stay ACTIVE (non-zero) on back splat!
        //   - Glass sentinel (bk_lim == -2.0f): external v_d_vo, v_med, and normal DETACH even at T >= 0.15!
        auto run_hi_t_ext = [&](const Tensor& bk_lim_opt, const Tensor& g_norm_opt) {
            auto sp_hi = make_two_splats(-0.62f, 0.0f);
            AdamOptimizer opt_hi(sp_hi, AdamConfig{});
            opt_hi.allocate_gradients();
            opt_hi.zero_grad(0);
            auto fwd_hi = gsplat_rasterize_forward(
                cam, sp_hi, const_cast<Tensor&>(bg), 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
            EXPECT_TRUE(fwd_hi.has_value());
            const auto& c = fwd_hi->second;
            Tensor pm = Tensor::zeros({2, 3}, Device::CUDA);
            Tensor pq = Tensor::zeros({2, 4}, Device::CUDA);
            Tensor ps = Tensor::zeros({2, 3}, Device::CUDA);
            Tensor pc = Tensor::zeros({2, c.channels}, Device::CUDA);
            Tensor po = Tensor::zeros({2}, Device::CUDA);
            gsplat_lfs::RenderGradPlanes gp_hi{
                zero_img.ptr<float>(), zero_depth.ptr<float>(),
                g_norm_opt.ptr<float>(), zero_depth_sq.ptr<float>()};
            gsplat_lfs::ExtraDepthBwd ed_hi{};
            ed_hi.prior_surface_depth = prior_depth.ptr<float>();
            ed_hi.v_depth_value_only = grad_depth_vo.ptr<float>();
            ed_hi.v_median_depth = grad_median.ptr<float>();
            ed_hi.median_ids = c.median_ids_ptr;
            ed_hi.median_deltas = c.median_deltas_ptr;
            ed_hi.behind_surface_limit = bk_lim_opt.ptr<float>();
            ed_hi.behind_surface_weight = bk_wt_zero.ptr<float>();
            gsplat_lfs::rasterize_to_pixels_from_world_3dgs_bwd(
                c.means.ptr<float>(), c.quats.ptr<float>(), c.scales.ptr<float>(),
                c.colors_ptr, c.opacities.ptr<float>(),
                bg.ptr<float>(), nullptr, nullptr,
                c.compensations_ptr, c.dilations_ptr,
                1u, c.N, static_cast<uint32_t>(c.n_sort), c.channels,
                c.image_width, c.image_height, c.tile_size,
                c.viewmat_ptr, nullptr, c.K_ptr,
                c.camera_model, ::UnscentedTransformParameters{}, c.shutter_type,
                c.radial_ptr, c.tangential_ptr, c.thin_prism_ptr,
                c.tile_offsets_ptr, c.flatten_ids_ptr,
                c.render_alphas_ptr, c.last_ids_ptr,
                nullptr, zero_alpha.ptr<float>(),
                pm.ptr<float>(), pq.ptr<float>(), ps.ptr<float>(),
                pc.ptr<float>(), po.ptr<float>(),
                nullptr, nullptr, nullptr, nullptr, nullptr,
                c.stream, gsplat_lfs::TileRange{}, gsplat_lfs::ScreenFootprint{},
                {}, nullptr, gp_hi, false, ed_hi, c.vis_gids_ptr);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto pm_v = pm.cpu().to_vector();
            const auto pc_v = pc.cpu().to_vector();
            const uint32_t ch = c.channels;

            gsplat_rasterize_backward(
                fwd_hi->second, zero_img, zero_alpha, sp_hi, opt_hi, {}, {}, {},
                zero_depth, g_norm_opt, 0.f, {}, {}, zero_depth_sq, -1, grad_median,
                Tensor{}, Tensor{}, grad_depth_vo, false,
                bk_lim_opt, bk_wt_zero,
                Tensor{}, Tensor{}, Tensor{}, prior_depth, Tensor{});
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return std::tuple{
                opt_hi.get_grad(ParamType::Means).cpu().to_vector(),
                pm_v,
                pc_v,
                ch};
        };
        // Non-glass T >= 0.50: back splat depth z-grad (vo+med) and normal channels stay non-zero!
        const auto [ng_sm, ng_pm, ng_pc, ng_ch] = run_hi_t_ext(bk_lim_zero, zero_normal);
        EXPECT_GT(std::fabs(ng_sm[5]), 1e-3f);
        EXPECT_NEAR(ng_pm[5], ng_sm[5], 1e-5f);
        const auto [ngn_sm, ngn_pm, ngn_pc, ngn_ch] = run_hi_t_ext(bk_lim_zero, grad_normal);
        (void)ngn_sm;
        (void)ngn_pm;
        EXPECT_GT(std::fabs(ngn_pc[ngn_ch + 4]), 1e-3f);
        (void)ng_pc;
        (void)ng_ch;

        // Glass sentinel (-2.0f) even at T >= 0.50: external v_d_vo / v_med / normal all detach on back splat!
        const auto [gl_sm, gl_pm, gl_pc, gl_ch] = run_hi_t_ext(bk_lim_glass, zero_normal);
        for (int k = 0; k < 3; ++k) {
            EXPECT_NEAR(gl_sm[3 + k], 0.0f, 1e-6f);
            EXPECT_NEAR(gl_pm[3 + k], 0.0f, 1e-6f);
        }
        (void)gl_pc;
        (void)gl_ch;
        const auto [gln_sm, gln_pm, gln_pc, gln_ch] = run_hi_t_ext(bk_lim_glass, grad_normal);
        (void)gln_sm;
        (void)gln_pm;
        for (int k = 4; k < 7; ++k) {
            EXPECT_NEAR(gln_pc[gln_ch + k], 0.0f, 1e-6f);
        }

        // A2: Negative d_prior (mask == 192 transition keep = -2.0f) with bk_lim = -1.0f at T_back ~ 0.10:
        //     - is_behind_prior == false -> normal (ch 4..6) and v_d_vo are NOT detached on back splat!
        //     - bk_front IS awarded to back splat (unlike positive prior_depth)!
        //     - bk_confirm IS still awarded to front splat (fabsf(-2.0f) == 2.0f)!
        {
            auto sp_tr = make_two_splats(2.20f, 0.0f);
            AdamOptimizer opt_tr(sp_tr, AdamConfig{});
            opt_tr.allocate_gradients();
            opt_tr.zero_grad(0);
            auto fwd_tr = gsplat_rasterize_forward(
                cam, sp_tr, const_cast<Tensor&>(bg), 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
            ASSERT_TRUE(fwd_tr.has_value());
            const auto& ct = fwd_tr->second;
            Tensor pm_p = Tensor::zeros({2, 3}, Device::CUDA);
            Tensor pq_p = Tensor::zeros({2, 4}, Device::CUDA);
            Tensor ps_p = Tensor::zeros({2, 3}, Device::CUDA);
            Tensor pc_p = Tensor::zeros({2, ct.channels}, Device::CUDA);
            Tensor po_p = Tensor::zeros({2}, Device::CUDA);
            Tensor sf_p = Tensor::zeros({2}, Device::CUDA);
            Tensor sb_p = Tensor::zeros({2}, Device::CUDA);
            Tensor sc_p = Tensor::zeros({2}, Device::CUDA);
            gsplat_lfs::RenderGradPlanes gp_tr{
                zero_img.ptr<float>(), zero_depth.ptr<float>(),
                grad_normal.ptr<float>(), zero_depth_sq.ptr<float>()};
            gsplat_lfs::ExtraDepthBwd ed_tr{};
            ed_tr.prior_surface_depth = prior_transition.ptr<float>();
            ed_tr.behind_surface_limit = bk_lim_edge.ptr<float>();
            ed_tr.behind_surface_weight = bk_wt_zero.ptr<float>();
            ed_tr.behind_step_front = sf_p.ptr<float>();
            ed_tr.behind_step_back = sb_p.ptr<float>();
            ed_tr.behind_step_confirm = sc_p.ptr<float>();
            ed_tr.v_depth_value_only = grad_depth_vo.ptr<float>();
            gsplat_lfs::rasterize_to_pixels_from_world_3dgs_bwd(
                ct.means.ptr<float>(), ct.quats.ptr<float>(), ct.scales.ptr<float>(),
                ct.colors_ptr, ct.opacities.ptr<float>(),
                bg.ptr<float>(), nullptr, nullptr,
                ct.compensations_ptr, ct.dilations_ptr,
                1u, ct.N, static_cast<uint32_t>(ct.n_sort), ct.channels,
                ct.image_width, ct.image_height, ct.tile_size,
                ct.viewmat_ptr, nullptr, ct.K_ptr,
                ct.camera_model, ::UnscentedTransformParameters{}, ct.shutter_type,
                ct.radial_ptr, ct.tangential_ptr, ct.thin_prism_ptr,
                ct.tile_offsets_ptr, ct.flatten_ids_ptr,
                ct.render_alphas_ptr, ct.last_ids_ptr,
                nullptr, zero_alpha.ptr<float>(),
                pm_p.ptr<float>(), pq_p.ptr<float>(), ps_p.ptr<float>(),
                pc_p.ptr<float>(), po_p.ptr<float>(),
                nullptr, nullptr, nullptr, nullptr, nullptr,
                ct.stream, gsplat_lfs::TileRange{}, gsplat_lfs::ScreenFootprint{},
                {}, nullptr, gp_tr, false, ed_tr, ct.vis_gids_ptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto p_m = pm_p.cpu().to_vector();
            const auto p_c = pc_p.cpu().to_vector();
            const auto p_sf = sf_p.cpu().to_vector();
            const auto p_sc = sc_p.cpu().to_vector();
            const uint32_t tch = ct.channels;

            Tensor sf_s = Tensor::zeros({2}, Device::CUDA);
            Tensor sb_s = Tensor::zeros({2}, Device::CUDA);
            Tensor sc_s = Tensor::zeros({2}, Device::CUDA);
            gsplat_rasterize_backward(
                fwd_tr->second, zero_img, zero_alpha, sp_tr, opt_tr, {}, {}, {},
                zero_depth, grad_normal, 0.f, {}, {}, zero_depth_sq, -1, Tensor{}, Tensor{}, Tensor{},
                grad_depth_vo, false, bk_lim_edge, bk_wt_zero, Tensor{}, sf_s, sb_s,
                prior_transition, sc_s);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto s_m = opt_tr.get_grad(ParamType::Means).cpu().to_vector();
            const auto s_sf = sf_s.cpu().to_vector();
            const auto s_sc = sc_s.cpu().to_vector();

            EXPECT_GT(std::fabs(p_c[tch + 4]), 1e-4f);
            EXPECT_GT(std::fabs(p_m[5]), 1e-3f);
            EXPECT_NEAR(s_m[5], p_m[5], 1e-5f);
            EXPECT_GT(p_sf[1], 0.1f);
            EXPECT_NEAR(s_sf[1], p_sf[1], 1e-4f);
            EXPECT_GT(p_sc[0], 0.5f);
            EXPECT_NEAR(s_sc[0], p_sc[0], 1e-4f);
        }

        // A3: depth_distortion v_depth detachment at T < 0.15 + zero v_render_a leak + RGB/opacity stay active!
        //     (i) Using value_only_depth_channel = true with kDepthChannel grad: z-grad on back splat zeroes out
        //         when detach_behind_prior triggers while RGB/opacity keep full gradients;
        //     (ii) Balanced launch_depth_distortion_loss at T < 0.15 and glass (-2.0f): front splat & back opacity
        //          stay invariant (zero s_buffer_dot leak!), while back splat v_means.z reflects v_depth detachment.
        {
            auto sp_vo_d = make_two_splats(2.20f, 0.0f);
            auto fwd_vd = gsplat_rasterize_forward(
                cam, sp_vo_d, const_cast<Tensor&>(bg), 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
            ASSERT_TRUE(fwd_vd.has_value());
            const auto& cvd = fwd_vd->second;
            auto run_vo_depth_ch = [&](const Tensor& prior_opt, const Tensor& depth_grad) {
                Tensor pm = Tensor::zeros({2, 3}, Device::CUDA);
                Tensor pq = Tensor::zeros({2, 4}, Device::CUDA);
                Tensor ps = Tensor::zeros({2, 3}, Device::CUDA);
                Tensor pc = Tensor::zeros({2, cvd.channels}, Device::CUDA);
                Tensor po = Tensor::zeros({2}, Device::CUDA);
                gsplat_lfs::RenderGradPlanes gp_vd{
                    grad_img.ptr<float>(), depth_grad.ptr<float>(),
                    zero_normal.ptr<float>(), zero_depth_sq.ptr<float>()};
                gsplat_lfs::ExtraDepthBwd ed_vd{};
                ed_vd.prior_surface_depth = prior_opt.is_valid() ? prior_opt.ptr<float>() : nullptr;
                ed_vd.behind_surface_limit = bk_lim_zero.ptr<float>();
                ed_vd.behind_surface_weight = bk_wt_zero.ptr<float>();
                ed_vd.value_only_depth_channel = true;
                gsplat_lfs::rasterize_to_pixels_from_world_3dgs_bwd(
                    cvd.means.ptr<float>(), cvd.quats.ptr<float>(), cvd.scales.ptr<float>(),
                    cvd.colors_ptr, cvd.opacities.ptr<float>(),
                    bg.ptr<float>(), nullptr, nullptr,
                    cvd.compensations_ptr, cvd.dilations_ptr,
                    1u, cvd.N, static_cast<uint32_t>(cvd.n_sort), cvd.channels,
                    cvd.image_width, cvd.image_height, cvd.tile_size,
                    cvd.viewmat_ptr, nullptr, cvd.K_ptr,
                    cvd.camera_model, ::UnscentedTransformParameters{}, cvd.shutter_type,
                    cvd.radial_ptr, cvd.tangential_ptr, cvd.thin_prism_ptr,
                    cvd.tile_offsets_ptr, cvd.flatten_ids_ptr,
                    cvd.render_alphas_ptr, cvd.last_ids_ptr,
                    nullptr, zero_alpha.ptr<float>(),
                    pm.ptr<float>(), pq.ptr<float>(), ps.ptr<float>(),
                    pc.ptr<float>(), po.ptr<float>(),
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    cvd.stream, gsplat_lfs::TileRange{}, gsplat_lfs::ScreenFootprint{},
                    {}, nullptr, gp_vd, false, ed_vd, cvd.vis_gids_ptr);
                EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                return std::tuple{pm.cpu().to_vector(), pc.cpu().to_vector(), po.cpu().to_vector()};
            };
            const auto [pm_img_only, pc_img_only, po_img_only] = run_vo_depth_ch(Tensor{}, zero_depth);
            const auto [pm_nodet, pc_nodet, po_nodet] = run_vo_depth_ch(Tensor{}, grad_depth_vo);
            const auto [pm_det, pc_det, po_det] = run_vo_depth_ch(prior_depth, grad_depth_vo);
            EXPECT_GT(std::fabs(pm_nodet[5] - pm_img_only[5]), 1e-4f);
            for (int k = 0; k < 3; ++k) {
                EXPECT_NEAR(pm_det[3 + k], pm_img_only[3 + k], 1e-6f);
            }
            EXPECT_GT(std::fabs(po_det[1]), 1e-4f);
            EXPECT_NEAR(po_det[1], po_img_only[1], 1e-5f);
            EXPECT_NEAR(po_det[1], po_nodet[1], 1e-5f);
            for (int k = 0; k < 3; ++k) {
                EXPECT_NEAR(pc_det[cvd.channels + k], pc_nodet[cvd.channels + k], 1e-5f);
                EXPECT_NEAR(pc_det[cvd.channels + k], pc_img_only[cvd.channels + k], 1e-5f);
            }
            GlobalArenaManager::instance().get_arena().end_frame(cvd.frame_id, cvd.stream);
        }

        // Balanced launch_depth_distortion_loss invariance + dual-kernel parity at:
        //   (1) T ~ 0.65 (front logit = -0.62, non-glass): matches non-prior identically;
        //   (2) T ~ 0.10 (front logit = 2.20, non-glass): front & opacity invariant (no v_render_a leak),
        //       while back v_means.z detaches distortion v_depth;
        //   (3) T ~ 0.65 (front logit = -0.62, glass -2.0f): front & opacity invariant, back v_depth detached.
        auto run_distortion = [&](const float front_logit, const Tensor& prior_opt,
                                  const Tensor& bk_lim_opt, bool capture_pix) {
            auto sp = make_two_splats(front_logit, 0.0f);
            AdamOptimizer opt(sp, AdamConfig{});
            opt.allocate_gradients();
            opt.zero_grad(0);
            auto fwd_d = gsplat_rasterize_forward(
                cam, sp, const_cast<Tensor&>(bg), 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
            EXPECT_TRUE(fwd_d.has_value());
            auto& out_d = fwd_d->first;
            Tensor g_depth = Tensor::zeros({kH, kW}, Device::CUDA);
            Tensor g_depth_sq = Tensor::zeros({kH, kW}, Device::CUDA);
            Tensor g_alpha = Tensor::zeros({kH, kW}, Device::CUDA);
            Tensor d_acc = out_d.depth.ndim() == 3 ? out_d.depth.squeeze(0).contiguous() : out_d.depth.contiguous();
            Tensor d2_acc = out_d.depth_sq.ndim() == 3 ? out_d.depth_sq.squeeze(0).contiguous() : out_d.depth_sq.contiguous();
            Tensor a_acc = out_d.alpha.ndim() == 3 ? out_d.alpha.squeeze(0).contiguous() : out_d.alpha.contiguous();
            kernels::launch_depth_distortion_loss(
                d_acc.ptr<float>(), d2_acc.ptr<float>(), a_acc.ptr<float>(),
                g_depth.ptr<float>(), g_depth_sq.ptr<float>(), g_alpha.ptr<float>(),
                kW, kH, 0.5f, fwd_d->second.stream);

            std::vector<float> pix_op_vec(2, 0.0f);
            std::vector<float> pix_m_vec(6, 0.0f);
            if (capture_pix) {
                const auto& c = fwd_d->second;
                Tensor pm = Tensor::zeros({2, 3}, Device::CUDA);
                Tensor pq = Tensor::zeros({2, 4}, Device::CUDA);
                Tensor ps = Tensor::zeros({2, 3}, Device::CUDA);
                Tensor pc = Tensor::zeros({2, c.channels}, Device::CUDA);
                Tensor po = Tensor::zeros({2}, Device::CUDA);
                gsplat_lfs::RenderGradPlanes gp_d{
                    zero_img.ptr<float>(), g_depth.ptr<float>(),
                    zero_normal.ptr<float>(), g_depth_sq.ptr<float>()};
                gsplat_lfs::ExtraDepthBwd ed_d{};
                ed_d.prior_surface_depth = prior_opt.is_valid() ? prior_opt.ptr<float>() : nullptr;
                if (bk_lim_opt.is_valid()) {
                    ed_d.behind_surface_limit = bk_lim_opt.ptr<float>();
                    ed_d.behind_surface_weight = bk_wt_zero.ptr<float>();
                }
                gsplat_lfs::rasterize_to_pixels_from_world_3dgs_bwd(
                    c.means.ptr<float>(), c.quats.ptr<float>(), c.scales.ptr<float>(),
                    c.colors_ptr, c.opacities.ptr<float>(),
                    bg.ptr<float>(), nullptr, nullptr,
                    c.compensations_ptr, c.dilations_ptr,
                    1u, c.N, static_cast<uint32_t>(c.n_sort), c.channels,
                    c.image_width, c.image_height, c.tile_size,
                    c.viewmat_ptr, nullptr, c.K_ptr,
                    c.camera_model, ::UnscentedTransformParameters{}, c.shutter_type,
                    c.radial_ptr, c.tangential_ptr, c.thin_prism_ptr,
                    c.tile_offsets_ptr, c.flatten_ids_ptr,
                    c.render_alphas_ptr, c.last_ids_ptr,
                    nullptr, g_alpha.ptr<float>(),
                    pm.ptr<float>(), pq.ptr<float>(), ps.ptr<float>(),
                    pc.ptr<float>(), po.ptr<float>(),
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    c.stream, gsplat_lfs::TileRange{}, gsplat_lfs::ScreenFootprint{},
                    {}, nullptr, gp_d, false, ed_d, c.vis_gids_ptr);
                EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                pix_op_vec = po.cpu().to_vector();
                pix_m_vec = pm.cpu().to_vector();
            }

            gsplat_rasterize_backward(
                fwd_d->second, zero_img, g_alpha, sp, opt, {}, {}, {},
                g_depth, zero_normal, 0.f, {}, {}, g_depth_sq, -1, Tensor{}, Tensor{}, Tensor{},
                Tensor{}, false, bk_lim_opt, bk_lim_opt.is_valid() ? bk_wt_zero : Tensor{},
                Tensor{}, Tensor{}, Tensor{}, prior_opt, Tensor{});
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return std::tuple{
                opt.get_grad(ParamType::Opacity).cpu().to_vector(),
                opt.get_grad(ParamType::Means).cpu().to_vector(),
                pix_op_vec,
                pix_m_vec};
        };

        // At T ~ 0.65 non-glass: exact invariance vs no-prior!
        {
            const auto [op_ref, m_ref, _uo, _um] = run_distortion(-0.62f, Tensor{}, Tensor{}, false);
            const auto [op_pr, m_pr, op_pix, m_pix] = run_distortion(-0.62f, prior_depth, bk_lim_zero, true);
            (void)_uo;
            (void)_um;
            EXPECT_GT(std::fabs(m_ref[5]), 1e-4f);
            EXPECT_NEAR(op_pr[0], op_ref[0], 1e-5f);
            EXPECT_NEAR(op_pr[1], op_ref[1], 1e-5f);
            EXPECT_NEAR(op_pix[0], op_pr[0], 1e-5f);
            EXPECT_NEAR(op_pix[1], op_pr[1], 1e-5f);
            for (int k = 0; k < 6; ++k) {
                EXPECT_NEAR(m_pr[k], m_ref[k], 1e-5f);
                EXPECT_NEAR(m_pix[k], m_pr[k], 1e-5f);
            }
        }
        // At T ~ 0.10 (behind prior) & T ~ 0.65 with glass -2.0f: ZERO opacity/front leak, back v_depth detaches!
        for (const auto& [fl, bk] : std::vector<std::pair<float, Tensor>>{
                 {2.20f, bk_lim_zero}, {-0.62f, bk_lim_glass}}) {
            const auto [op_ref, m_ref, _uo, _um] = run_distortion(fl, Tensor{}, Tensor{}, false);
            const auto [op_pr, m_pr, op_pix, m_pix] = run_distortion(fl, prior_depth, bk, true);
            (void)_uo;
            (void)_um;
            EXPECT_NEAR(op_pr[0], op_ref[0], 1e-5f);
            EXPECT_NEAR(op_pr[1], op_ref[1], 1e-5f);
            EXPECT_NEAR(op_pix[0], op_pr[0], 1e-5f);
            EXPECT_NEAR(op_pix[1], op_pr[1], 1e-5f);
            for (int k = 0; k < 3; ++k) {
                EXPECT_NEAR(m_pr[k], m_ref[k], 1e-5f);
                EXPECT_NEAR(m_pix[k], m_pr[k], 1e-5f);
            }
            EXPECT_GT(std::fabs(m_pr[5] - m_ref[5]), 1e-4f);
            EXPECT_NEAR(m_pix[5], m_pr[5], 1e-5f);
        }

        // A5: color_variance behind-prior detachment & dual-kernel parity:
        //   - At T ~ 0.10 with wall bk_lim = +2.5f AND at T ~ 0.65 with glass bk_lim = -2.0f (& prior_depth = +2.0f):
        //     back splat sh0[3..5] and opacity[1] are < 1e-6f (detached!), while front splat matches ref (1e-5f);
        //   - At T ~ 0.65 non-glass edge (bk_lim = -1.0f) AND Transition Keep (d_prior = -2.0f, T ~ 0.10):
        //     stays active and matches ref!
        auto run_cv = [&](const float front_logit, const Tensor& prior_opt,
                          const Tensor& bk_lim_opt, const bool capture_pix) {
            auto sp = make_two_splats(front_logit, 0.0f);
            AdamOptimizer opt(sp, AdamConfig{});
            opt.allocate_gradients();
            opt.zero_grad(0);
            auto fwd_cv = gsplat_rasterize_forward(
                cam, sp, const_cast<Tensor&>(bg), 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
            EXPECT_TRUE(fwd_cv.has_value());

            std::vector<float> pix_op_vec(2, 0.0f);
            std::vector<float> pix_c_vec;
            uint32_t pix_ch = fwd_cv->second.channels;
            if (capture_pix) {
                const auto& c = fwd_cv->second;
                Tensor pm = Tensor::zeros({2, 3}, Device::CUDA);
                Tensor pq = Tensor::zeros({2, 4}, Device::CUDA);
                Tensor ps = Tensor::zeros({2, 3}, Device::CUDA);
                Tensor pc = Tensor::zeros({2, c.channels}, Device::CUDA);
                Tensor po = Tensor::zeros({2}, Device::CUDA);
                gsplat_lfs::ColorVarianceRender cv_pix{
                    c.render_colors_ptr, nullptr, nullptr, nullptr, 0.5f};
                gsplat_lfs::RenderGradPlanes gp_cv{
                    zero_img.ptr<float>(), zero_depth.ptr<float>(),
                    zero_normal.ptr<float>(), zero_depth_sq.ptr<float>()};
                gsplat_lfs::ExtraDepthBwd ed_cv{};
                ed_cv.prior_surface_depth = prior_opt.is_valid() ? prior_opt.ptr<float>() : nullptr;
                if (bk_lim_opt.is_valid()) {
                    ed_cv.behind_surface_limit = bk_lim_opt.ptr<float>();
                    ed_cv.behind_surface_weight = bk_wt_zero.ptr<float>();
                }
                gsplat_lfs::rasterize_to_pixels_from_world_3dgs_bwd(
                    c.means.ptr<float>(), c.quats.ptr<float>(), c.scales.ptr<float>(),
                    c.colors_ptr, c.opacities.ptr<float>(),
                    bg.ptr<float>(), nullptr, nullptr,
                    c.compensations_ptr, c.dilations_ptr,
                    1u, c.N, static_cast<uint32_t>(c.n_sort), c.channels,
                    c.image_width, c.image_height, c.tile_size,
                    c.viewmat_ptr, nullptr, c.K_ptr,
                    c.camera_model, ::UnscentedTransformParameters{}, c.shutter_type,
                    c.radial_ptr, c.tangential_ptr, c.thin_prism_ptr,
                    c.tile_offsets_ptr, c.flatten_ids_ptr,
                    c.render_alphas_ptr, c.last_ids_ptr,
                    nullptr, zero_alpha.ptr<float>(),
                    pm.ptr<float>(), pq.ptr<float>(), ps.ptr<float>(),
                    pc.ptr<float>(), po.ptr<float>(),
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    c.stream, gsplat_lfs::TileRange{}, gsplat_lfs::ScreenFootprint{},
                    cv_pix, nullptr, gp_cv, false, ed_cv, c.vis_gids_ptr);
                EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                pix_op_vec = po.cpu().to_vector();
                pix_c_vec = pc.cpu().to_vector();
            }

            gsplat_rasterize_backward(
                fwd_cv->second, zero_img, zero_alpha, sp, opt, {}, {}, {},
                zero_depth, zero_normal, 0.f, GsplatColorVarianceLoss{{}, 0.5f, {}}, {},
                zero_depth_sq, -1, Tensor{}, Tensor{}, Tensor{}, Tensor{}, false,
                bk_lim_opt, bk_lim_opt.is_valid() ? bk_wt_zero : Tensor{},
                Tensor{}, Tensor{}, Tensor{}, prior_opt, Tensor{});
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return std::tuple{
                opt.get_grad(ParamType::Opacity).cpu().to_vector(),
                opt.get_grad(ParamType::Sh0).cpu().to_vector(),
                pix_op_vec,
                pix_c_vec,
                pix_ch};
        };
        constexpr float kShC0 = 0.28209479177387814f;
        for (const auto& [fl, bk] : std::vector<std::pair<float, Tensor>>{
                 {2.20f, bk_lim_wall}, {-0.62f, bk_lim_glass}}) {
            const auto [op_ref, sh_ref, _uo, _uc, _uch] = run_cv(fl, Tensor{}, Tensor{}, false);
            const auto [op_det, sh_det, op_pix, c_pix, ch] = run_cv(fl, prior_depth, bk, true);
            (void)_uo;
            (void)_uc;
            (void)_uch;
            EXPECT_GT(std::fabs(op_ref[1]), 1e-5f);
            EXPECT_GT(std::fabs(sh_ref[3]), 1e-5f);
            // Front splat unchanged despite back splat detachment (s_cv_buf invariant!)
            EXPECT_NEAR(op_det[0], op_ref[0], 1e-5f);
            EXPECT_NEAR(op_pix[0], op_det[0], 1e-5f);
            for (int k = 0; k < 3; ++k) {
                EXPECT_NEAR(sh_det[k], sh_ref[k], 1e-5f);
                EXPECT_NEAR(sh_det[k], kShC0 * c_pix[k], 1e-5f);
                EXPECT_LT(std::fabs(sh_det[3 + k]), 1e-6f);
                EXPECT_LT(std::fabs(c_pix[ch + k]), 1e-6f);
            }
            EXPECT_LT(std::fabs(op_det[1]), 1e-6f);
            EXPECT_LT(std::fabs(op_pix[1]), 1e-6f);
        }
        for (const auto& [fl, pr, bk] : std::vector<std::tuple<float, Tensor, Tensor>>{
                 {-0.62f, prior_depth, bk_lim_edge}, {2.20f, prior_transition, bk_lim_edge}}) {
            const auto [op_ref, sh_ref, _uo, _uc, _uch] = run_cv(fl, Tensor{}, Tensor{}, false);
            const auto [op_act, sh_act, op_apix, c_apix, ach] = run_cv(fl, pr, bk, true);
            (void)_uo;
            (void)_uc;
            (void)_uch;
            EXPECT_NEAR(op_act[0], op_ref[0], 1e-5f);
            EXPECT_NEAR(op_act[1], op_ref[1], 1e-5f);
            EXPECT_NEAR(op_apix[1], op_act[1], 1e-5f);
            for (int k = 0; k < 3; ++k) {
                EXPECT_NEAR(sh_act[3 + k], sh_ref[3 + k], 1e-5f);
                EXPECT_NEAR(sh_act[3 + k], kShC0 * c_apix[ach + k], 1e-5f);
            }
        }
    }

    // Case B: Photometric RGB remains active behind prior AND behind-wall bk_back evidence respects T >= 0.02f:
    //   - B1: T_back ~ 0.65 -> back splat receives non-zero RGB & opacity photometric grads;
    //   - B2: T_back < 0.02 (front logit = 5.50, wide front seal) -> bk_back == 0.0f while RGB & opacity stay active;
    //   - B3: T_back ~ 0.10..0.25 >= 0.02 (front logit = 2.20 / 1.10) -> bk_back > 0.01f on BOTH kernels!
    {
        const Tensor grad_img = Tensor::full({3, kH, kW}, 0.25f, Device::CUDA, DataType::Float32);

        // B1: T_back ~ 0.65 -> back splat receives non-zero RGB & opacity photometric grads.
        auto splats_hi_t = make_two_splats(-0.62f, 0.0f);
        AdamOptimizer opt_hi_t(splats_hi_t, AdamConfig{});
        opt_hi_t.allocate_gradients();
        opt_hi_t.zero_grad(0);
        auto fwd_hi = gsplat_rasterize_forward(
            cam, splats_hi_t, const_cast<Tensor&>(bg), 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
        ASSERT_TRUE(fwd_hi.has_value()) << fwd_hi.error();
        gsplat_rasterize_backward(
            fwd_hi->second, grad_img, zero_alpha, splats_hi_t, opt_hi_t, {}, {}, {},
            zero_depth, zero_normal, 0.f, {}, {}, zero_depth_sq, -1, Tensor{}, Tensor{}, Tensor{},
            Tensor{}, false, Tensor{}, Tensor{}, Tensor{}, Tensor{}, Tensor{}, prior_depth, Tensor{});
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto hi_sh0 = opt_hi_t.get_grad(ParamType::Sh0).cpu().to_vector();
        const auto hi_opac = opt_hi_t.get_grad(ParamType::Opacity).cpu().to_vector();
        EXPECT_GT(std::fabs(hi_sh0[3]), 1e-3f);
        EXPECT_GT(std::fabs(hi_opac[1]), 1e-3f);

        auto run_wall_bk = [&](const float front_logit, const float front_xy_log_scale = -0.7f) {
            SplatData sp(
                0,
                Tensor::from_vector({0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 3.5f}, {2, 3}, Device::CUDA),
                Tensor::from_vector({0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, {2, 1, 3}, Device::CUDA),
                Tensor::empty({2, 0, 3}, Device::CUDA),
                Tensor::from_vector(
                    {front_xy_log_scale, front_xy_log_scale, -2.5f, -2.3f, -2.3f, -2.5f},
                    {2, 3}, Device::CUDA),
                Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {2, 4}, Device::CUDA),
                Tensor::from_vector({front_logit, 0.0f}, {2, 1}, Device::CUDA),
                1.0f);
            AdamOptimizer opt(sp, AdamConfig{});
            opt.allocate_gradients();
            opt.zero_grad(0);
            auto fwd = gsplat_rasterize_forward(
                cam, sp, const_cast<Tensor&>(bg), 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
            EXPECT_TRUE(fwd.has_value());
            const auto& ctx = fwd->second;
            const Tensor bk_lim_wall = Tensor::full({kH, kW}, 2.5f, Device::CUDA, DataType::Float32);
            const Tensor bk_wt_wall = Tensor::full({kH, kW}, 0.5f, Device::CUDA, DataType::Float32);
            const Tensor distrust_hi = Tensor::full({2}, 1.0f, Device::CUDA, DataType::Float32);
            Tensor sf_pix = Tensor::zeros({2}, Device::CUDA);
            Tensor sb_pix = Tensor::zeros({2}, Device::CUDA);
            Tensor pm = Tensor::zeros({2, 3}, Device::CUDA);
            Tensor pq = Tensor::zeros({2, 4}, Device::CUDA);
            Tensor ps = Tensor::zeros({2, 3}, Device::CUDA);
            Tensor pc = Tensor::zeros({2, ctx.channels}, Device::CUDA);
            Tensor po = Tensor::zeros({2}, Device::CUDA);
            Tensor bp_pix = Tensor::zeros({2}, Device::CUDA);
            gsplat_lfs::RenderGradPlanes gp{
                grad_img.ptr<float>(), zero_depth.ptr<float>(), zero_normal.ptr<float>(), zero_depth_sq.ptr<float>()};
            gsplat_lfs::ExtraDepthBwd ed{};
            ed.prior_surface_depth = prior_depth.ptr<float>();
            ed.behind_surface_limit = bk_lim_wall.ptr<float>();
            ed.behind_surface_weight = bk_wt_wall.ptr<float>();
            ed.behind_distrust = distrust_hi.ptr<float>();
            ed.behind_step_front = sf_pix.ptr<float>();
            ed.behind_step_back = sb_pix.ptr<float>();
            gsplat_lfs::rasterize_to_pixels_from_world_3dgs_bwd(
                ctx.means.ptr<float>(), ctx.quats.ptr<float>(), ctx.scales.ptr<float>(),
                ctx.colors_ptr, ctx.opacities.ptr<float>(),
                bg.ptr<float>(), nullptr, nullptr,
                ctx.compensations_ptr, ctx.dilations_ptr,
                1u, ctx.N, static_cast<uint32_t>(ctx.n_sort), ctx.channels,
                ctx.image_width, ctx.image_height, ctx.tile_size,
                ctx.viewmat_ptr, nullptr, ctx.K_ptr,
                ctx.camera_model, ::UnscentedTransformParameters{}, ctx.shutter_type,
                ctx.radial_ptr, ctx.tangential_ptr, ctx.thin_prism_ptr,
                ctx.tile_offsets_ptr, ctx.flatten_ids_ptr,
                ctx.render_alphas_ptr, ctx.last_ids_ptr,
                nullptr, zero_alpha.ptr<float>(),
                pm.ptr<float>(), pq.ptr<float>(), ps.ptr<float>(),
                pc.ptr<float>(), po.ptr<float>(),
                nullptr, nullptr, nullptr, nullptr, nullptr,
                ctx.stream, gsplat_lfs::TileRange{}, gsplat_lfs::ScreenFootprint{},
                {}, bp_pix.ptr<float>(), gp, false, ed, ctx.vis_gids_ptr);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            Tensor sf_sub = Tensor::zeros({2}, Device::CUDA);
            Tensor sb_sub = Tensor::zeros({2}, Device::CUDA);
            Tensor bp_sub = Tensor::zeros({2}, Device::CUDA);
            gsplat_rasterize_backward(
                fwd->second, grad_img, zero_alpha, sp, opt, {}, {}, {},
                zero_depth, zero_normal, 0.f, {}, bp_sub, zero_depth_sq, -1, Tensor{}, Tensor{}, Tensor{},
                Tensor{}, false, bk_lim_wall, bk_wt_wall, distrust_hi, sf_sub, sb_sub, prior_depth, Tensor{});
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return std::tuple{
                opt.get_grad(ParamType::Sh0).cpu().to_vector(),
                opt.get_grad(ParamType::Opacity).cpu().to_vector(),
                po.cpu().to_vector(),
                pc.cpu().to_vector(),
                sb_pix.cpu().to_vector(),
                sb_sub.cpu().to_vector(),
                bp_sub.cpu().to_vector(),
                bp_pix.cpu().to_vector(),
                ctx.channels};
        };

        // B2: T_back < 0.02 (front logit = 5.50, wide front): bk_back == 0.0f on BOTH kernels;
        //     RGB, opacity, and blend_peak cap still active.
        {
            const auto [sh0, opac, po, pc, sb_p, sb_s, bp_s, bp_p, ch] = run_wall_bk(5.50f, 1.0f);
            constexpr float kShC0 = 0.28209479177387814f;
            EXPECT_FLOAT_EQ(sb_p[1], 0.0f);
            EXPECT_FLOAT_EQ(sb_s[1], 0.0f);
            EXPECT_GT(std::fabs(sh0[3]), 1e-4f);
            EXPECT_NEAR(pc[ch + 0] * kShC0, sh0[3], 1e-5f);
            EXPECT_GT(std::fabs(opac[1]), 1e-4f);
            EXPECT_NEAR(po[1], opac[1], 1e-5f);
            EXPECT_FLOAT_EQ(bp_s[1], 1.0e-4f);
            EXPECT_FLOAT_EQ(bp_p[1], 1.0e-4f);
        }

        // B3: T_back ~ 0.10 >= 0.02 (front logit = 2.20f) and T_back ~ 0.25 (1.10f): bk_back > 0.01f on BOTH kernels.
        {
            const auto [sh0_low, opac_low, po_low, pc_low, sb_p_low, sb_s_low, bp_s_low, bp_p_low, ch_low] =
                run_wall_bk(2.20f);
            (void)sh0_low;
            (void)opac_low;
            (void)po_low;
            (void)pc_low;
            (void)bp_s_low;
            (void)bp_p_low;
            (void)ch_low;
            EXPECT_GT(sb_p_low[1], 0.01f);
            EXPECT_NEAR(sb_s_low[1], sb_p_low[1], 1e-4f);

            const auto [sh0, opac, po, pc, sb_p, sb_s, bp_s, bp_p, ch] = run_wall_bk(1.10f);
            (void)sh0;
            (void)opac;
            (void)po;
            (void)pc;
            (void)bp_s;
            (void)bp_p;
            (void)ch;
            EXPECT_GT(sb_p[1], 0.01f);
            EXPECT_NEAR(sb_s[1], sb_p[1], 1e-5f);
        }
    }
}

TEST(Phase1PhotometricTest, BehindDistrustDualChannelVetoAndEdgeBugFix) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;
    using namespace geosun::splat::training::mrnf_strategy;

    constexpr int kW = 16;
    constexpr int kH = 16;
    Camera cam(
        Tensor::eye(3, Device::CPU),
        Tensor::zeros({3}, Device::CPU),
        32.0f, 32.0f, 8.0f, 8.0f,
        Tensor{}, Tensor{},
        geosun::splat::core::CameraModelType::PINHOLE,
        "behind_dual_test.png",
        {}, {}, kW, kH, 0, 0);

    auto make_two_splats = []() {
        return SplatData(
            0,
            Tensor::from_vector({0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 3.5f}, {2, 3}, Device::CUDA),
            Tensor::zeros({2, 1, 3}, Device::CUDA),
            Tensor::empty({2, 0, 3}, Device::CUDA),
            Tensor::from_vector({-0.7f, -0.7f, -2.5f, -2.3f, -2.3f, -2.5f}, {2, 3}, Device::CUDA),
            Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {2, 4}, Device::CUDA),
            Tensor::from_vector({-0.62f, 0.0f}, {2, 1}, Device::CUDA),
            1.0f);
    };

    const Tensor bg = Tensor::zeros({3}, Device::CUDA);
    const Tensor zero_img = Tensor::zeros({3, kH, kW}, Device::CUDA);
    const Tensor zero_alpha = Tensor::zeros({kH, kW}, Device::CUDA);
    const Tensor zero_depth = Tensor::zeros({kH, kW}, Device::CUDA);
    const Tensor zero_depth_sq = Tensor::zeros({kH, kW}, Device::CUDA);
    const Tensor zero_normal = Tensor::zeros({3, kH, kW}, Device::CUDA);
    const Tensor prior_depth = Tensor::full({kH, kW}, 2.0f, Device::CUDA, DataType::Float32);
    const Tensor bk_wt_zero = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
    const Tensor distrust_zero = Tensor::zeros({2}, Device::CUDA, DataType::Float32);

    auto run_sentinel = [&](const float sentinel_val) {
        auto splats = make_two_splats();
        AdamOptimizer opt(splats, AdamConfig{});
        opt.allocate_gradients();
        opt.zero_grad(0);
        auto fwd = gsplat_rasterize_forward(
            cam, splats, const_cast<Tensor&>(bg), 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
        EXPECT_TRUE(fwd.has_value());
        const auto& ctx = fwd->second;

        Tensor bk_lim = Tensor::full({kH, kW}, sentinel_val, Device::CUDA, DataType::Float32);
        Tensor sf_pix = Tensor::zeros({2}, Device::CUDA);
        Tensor sb_pix = Tensor::zeros({2}, Device::CUDA);
        Tensor sc_pix = Tensor::zeros({2}, Device::CUDA);
        Tensor sf_sub = Tensor::zeros({2}, Device::CUDA);
        Tensor sb_sub = Tensor::zeros({2}, Device::CUDA);
        Tensor sc_sub = Tensor::zeros({2}, Device::CUDA);

        Tensor v_m = Tensor::zeros({2, 3}, Device::CUDA);
        Tensor v_q = Tensor::zeros({2, 4}, Device::CUDA);
        Tensor v_s = Tensor::zeros({2, 3}, Device::CUDA);
        Tensor v_c = Tensor::zeros({2, ctx.channels}, Device::CUDA);
        Tensor v_o = Tensor::zeros({2}, Device::CUDA);
        gsplat_lfs::RenderGradPlanes gp{
            zero_img.ptr<float>(), zero_depth.ptr<float>(), zero_normal.ptr<float>(), zero_depth_sq.ptr<float>()};
        gsplat_lfs::ExtraDepthBwd ed{};
        ed.behind_surface_limit = bk_lim.ptr<float>();
        ed.behind_surface_weight = bk_wt_zero.ptr<float>();
        ed.behind_distrust = distrust_zero.ptr<float>();
        ed.behind_step_front = sf_pix.ptr<float>();
        ed.behind_step_back = sb_pix.ptr<float>();
        ed.behind_step_confirm = sc_pix.ptr<float>();
        ed.prior_surface_depth = prior_depth.ptr<float>();

        gsplat_lfs::rasterize_to_pixels_from_world_3dgs_bwd(
            ctx.means.ptr<float>(), ctx.quats.ptr<float>(), ctx.scales.ptr<float>(),
            ctx.colors_ptr, ctx.opacities.ptr<float>(),
            bg.ptr<float>(), nullptr, nullptr,
            ctx.compensations_ptr, ctx.dilations_ptr,
            1u, ctx.N, static_cast<uint32_t>(ctx.n_sort), ctx.channels,
            ctx.image_width, ctx.image_height, ctx.tile_size,
            ctx.viewmat_ptr, nullptr, ctx.K_ptr,
            ctx.camera_model, ::UnscentedTransformParameters{}, ctx.shutter_type,
            ctx.radial_ptr, ctx.tangential_ptr, ctx.thin_prism_ptr,
            ctx.tile_offsets_ptr, ctx.flatten_ids_ptr,
            ctx.render_alphas_ptr, ctx.last_ids_ptr,
            nullptr, zero_alpha.ptr<float>(),
            v_m.ptr<float>(), v_q.ptr<float>(), v_s.ptr<float>(),
            v_c.ptr<float>(), v_o.ptr<float>(),
            nullptr, nullptr, nullptr, nullptr, nullptr,
            ctx.stream, gsplat_lfs::TileRange{}, gsplat_lfs::ScreenFootprint{},
            {}, nullptr, gp, false, ed, ctx.vis_gids_ptr);

        gsplat_rasterize_backward(
            fwd->second, zero_img, zero_alpha, splats, opt, {}, {}, {},
            zero_depth, zero_normal, 0.f, {}, {}, zero_depth_sq, -1, Tensor{}, Tensor{}, Tensor{},
            Tensor{}, true, bk_lim, bk_wt_zero, distrust_zero, sf_sub, sb_sub, prior_depth, sc_sub);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return std::tuple{sf_pix.cpu().to_vector(), sf_sub.cpu().to_vector(),
                          sc_pix.cpu().to_vector(), sc_sub.cpu().to_vector()};
    };

    // 1) Opaque edge / 192 sentinel (-1.0f): front gets bk_front > 0, behind_prior back gets ZERO bk_front!
    //    Also Channel B confirm credits ONLY front splat (|depth - 2.0| <= tol, T >= 0.50).
    {
        const auto [sf_p, sf_s, sc_p, sc_s] = run_sentinel(-1.0f);
        EXPECT_GT(sf_p[0], 0.5f);
        EXPECT_FLOAT_EQ(sf_p[1], 0.0f);
        EXPECT_NEAR(sf_s[0], sf_p[0], 1e-4f);
        EXPECT_FLOAT_EQ(sf_s[1], 0.0f);
        EXPECT_GT(sc_p[0], 0.5f);
        EXPECT_FLOAT_EQ(sc_p[1], 0.0f);
        EXPECT_NEAR(sc_s[0], sc_p[0], 1e-4f);
        EXPECT_FLOAT_EQ(sc_s[1], 0.0f);
    }

    // 2) Glass Channel A sentinel (-2.0f): BOTH front and back get bk_front > 0.
    {
        const auto [sf_p, sf_s, sc_p, sc_s] = run_sentinel(-2.0f);
        (void)sc_p;
        (void)sc_s;
        EXPECT_GT(sf_p[0], 0.5f);
        EXPECT_GT(sf_p[1], 0.1f);
        EXPECT_NEAR(sf_s[0], sf_p[0], 1e-4f);
        EXPECT_NEAR(sf_s[1], sf_p[1], 1e-4f);
    }

    // 3) Dual-channel veto + sparse parity:
    //    row 0: 3 confirm steps (sc=0.5) followed by 20 behind-only steps (sb=5.0, sf=0) -> vetoed (distrust == 0).
    //    row 1: 0 confirm steps + 14 behind-only steps (sb=5.0) -> confirmed ghost (distrust >= 0.92, obs >= 0.82).
    {
        constexpr size_t kN = 2;
        Tensor d_sf = Tensor::zeros({kN}, Device::CUDA);
        Tensor d_sb = Tensor::zeros({kN}, Device::CUDA);
        Tensor d_sc = Tensor::zeros({kN}, Device::CUDA);
        Tensor d_fe = Tensor::zeros({kN}, Device::CUDA);
        Tensor d_be = Tensor::zeros({kN}, Device::CUDA);
        Tensor d_oe = Tensor::zeros({kN}, Device::CUDA);
        Tensor d_fc = Tensor::zeros({kN}, Device::CUDA);
        Tensor d_dt = Tensor::zeros({kN}, Device::CUDA);

        Tensor s_sf = Tensor::zeros({kN}, Device::CUDA);
        Tensor s_sb = Tensor::zeros({kN}, Device::CUDA);
        Tensor s_sc = Tensor::zeros({kN}, Device::CUDA);
        Tensor s_fe = Tensor::zeros({kN}, Device::CUDA);
        Tensor s_be = Tensor::zeros({kN}, Device::CUDA);
        Tensor s_oe = Tensor::zeros({kN}, Device::CUDA);
        Tensor s_fc = Tensor::zeros({kN}, Device::CUDA);
        Tensor s_dt = Tensor::zeros({kN}, Device::CUDA);
        Tensor vis = Tensor::from_vector(std::vector<int32_t>{0, 1}, {kN}, Device::CUDA);

        for (int step = 0; step < 23; ++step) {
            const std::vector<float> h_sf = {0.0f, 0.0f};
            const std::vector<float> h_sb = {step < 3 ? 0.0f : 5.0f, step < 3 ? 0.0f : 5.0f};
            const std::vector<float> h_sc = {step < 3 ? 0.5f : 0.0f, 0.0f};
            ASSERT_EQ(cudaMemcpy(d_sf.ptr<float>(), h_sf.data(), 8, cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(d_sb.ptr<float>(), h_sb.data(), 8, cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(d_sc.ptr<float>(), h_sc.data(), 8, cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(s_sf.ptr<float>(), h_sf.data(), 8, cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(s_sb.ptr<float>(), h_sb.data(), 8, cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(s_sc.ptr<float>(), h_sc.data(), 8, cudaMemcpyHostToDevice), cudaSuccess);

            launch_behind_evidence_update(
                d_sf.ptr<float>(), d_sb.ptr<float>(), d_fe.ptr<float>(), d_be.ptr<float>(),
                d_oe.ptr<float>(), d_dt.ptr<float>(), 0.92f, 0.92f, 0.85f, kN,
                nullptr, d_sc.ptr<float>(), d_fc.ptr<float>());
            launch_behind_evidence_update_sparse(
                s_sf.ptr<float>(), s_sb.ptr<float>(), s_fe.ptr<float>(), s_be.ptr<float>(),
                s_oe.ptr<float>(), s_dt.ptr<float>(), 0.92f, 0.92f, 0.85f, kN,
                vis.ptr<int32_t>(), kN, nullptr, s_sc.ptr<float>(), s_fc.ptr<float>());
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto dt_d = d_dt.cpu().to_vector();
        const auto dt_s = s_dt.cpu().to_vector();
        const auto oe_d = d_oe.cpu().to_vector();
        const auto fc_d = d_fc.cpu().to_vector();
        EXPECT_FLOAT_EQ(dt_d[0], 0.0f);
        EXPECT_GT(fc_d[0], 2.0f);
        EXPECT_GE(dt_d[1], 0.92f);
        EXPECT_GE(oe_d[1], 0.82f);
        EXPECT_NEAR(dt_s[0], dt_d[0], 1e-6f);
        EXPECT_NEAR(dt_s[1], dt_d[1], 1e-6f);
    }
}

TEST(Phase1PhotometricTest, BehindSmoothGlassSentinelAndChannelBScaleInvariance) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;
    using namespace geosun::splat::training::mrnf_strategy;

    // 1) build_free_space_map emits -2.0f ONLY when solid_ok && behind_smooth && has_d_med && !med_ok:
    //    - mask == 255 smooth !med_ok -> bk_lim == -2.0f and prior_d == +2.0f
    //    - mask == 192 (Transition Keep) smooth !med_ok -> bk_lim == -1.0f and prior_d == -2.0f
    //    - depth-edge (!behind_smooth && !med_ok) -> bk_lim == -1.0f
    {
        constexpr int kW = 8;
        constexpr int kH = 8;
        const Tensor median = Tensor::full({kH, kW}, 5.0f, Device::CUDA, DataType::Float32);
        const Tensor solid = Tensor::full({kH, kW}, uint8_t{255}, Device::CUDA, DataType::UInt8);
        const Tensor transition = Tensor::full({kH, kW}, uint8_t{192}, Device::CUDA, DataType::UInt8);

        // Smooth patch (all 2.0f < median 5.0f) with mask=255 -> (3, 3) emits -2.0f and +2.0f prior_d.
        {
            const Tensor smooth_target = Tensor::full({kH, kW}, 2.0f, Device::CUDA, DataType::Float32);
            Tensor bk_lim = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
            Tensor bk_wt = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
            Tensor prior_d = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
            kernels::launch_build_free_space_map(
                smooth_target.ptr<float>(), kW, kH, 1.0f, 0.0f, 0.0f,
                nullptr, nullptr, nullptr, nullptr, nullptr, median.ptr<float>(),
                0.5f, bk_lim.ptr<float>(), bk_wt.ptr<float>(),
                solid.ptr<uint8_t>(), nullptr, true, nullptr, prior_d.ptr<float>());
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto bk_v = bk_lim.cpu().to_vector();
            const auto pd_v = prior_d.cpu().to_vector();
            EXPECT_FLOAT_EQ(bk_v[3 * kW + 3], -2.0f);
            EXPECT_FLOAT_EQ(pd_v[3 * kW + 3], 2.0f);
        }

        // Smooth patch with mask=192 (Transition Keep) -> keeps -1.0f and emits negative -2.0f prior_d.
        {
            const Tensor smooth_target = Tensor::full({kH, kW}, 2.0f, Device::CUDA, DataType::Float32);
            Tensor bk_lim = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
            Tensor bk_wt = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
            Tensor prior_d = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
            kernels::launch_build_free_space_map(
                smooth_target.ptr<float>(), kW, kH, 1.0f, 0.0f, 0.0f,
                nullptr, nullptr, nullptr, nullptr, nullptr, median.ptr<float>(),
                0.5f, bk_lim.ptr<float>(), bk_wt.ptr<float>(),
                transition.ptr<uint8_t>(), nullptr, true, nullptr, prior_d.ptr<float>());
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto bk_v = bk_lim.cpu().to_vector();
            const auto pd_v = prior_d.cpu().to_vector();
            EXPECT_FLOAT_EQ(bk_v[3 * kW + 3], -1.0f);
            EXPECT_FLOAT_EQ(pd_v[3 * kW + 3], -2.0f);
        }

        // Depth-edge patch (x < 4 ? 2.0f : 5.0f) -> at (3, 3) 5x5 touches 5.0f so !behind_smooth -> keeps -1.0f.
        {
            std::vector<float> edge_h(static_cast<size_t>(kW) * kH);
            for (int y = 0; y < kH; ++y) {
                for (int x = 0; x < kW; ++x) {
                    edge_h[static_cast<size_t>(y) * kW + x] = (x < 4) ? 2.0f : 5.0f;
                }
            }
            const Tensor edge_target = Tensor::from_vector(edge_h, {kH, kW}, Device::CUDA);
            Tensor bk_lim = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
            Tensor bk_wt = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
            Tensor prior_d = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
            kernels::launch_build_free_space_map(
                edge_target.ptr<float>(), kW, kH, 1.0f, 0.0f, 0.0f,
                nullptr, nullptr, nullptr, nullptr, nullptr, median.ptr<float>(),
                0.5f, bk_lim.ptr<float>(), bk_wt.ptr<float>(),
                solid.ptr<uint8_t>(), nullptr, true, nullptr, prior_d.ptr<float>());
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto bk_v = bk_lim.cpu().to_vector();
            EXPECT_FLOAT_EQ(bk_v[3 * kW + 3], -1.0f);
        }

        // Pixel-level launch_depth_distortion_loss skips see-through glass (-2.0f) strictly (zero grads),
        // while -1.0f and +3.0f produce non-zero gradients across all outputs.
        {
            const Tensor alpha = Tensor::full({kH, kW}, 0.9f, Device::CUDA, DataType::Float32);
            const Tensor s1 = Tensor::full({kH, kW}, 2.7f, Device::CUDA, DataType::Float32);
            const Tensor s2 = Tensor::full({kH, kW}, 10.8f, Device::CUDA, DataType::Float32);
            const Tensor dmed = Tensor::full({kH, kW}, 2.5f, Device::CUDA, DataType::Float32);
            auto run_dd = [&](const float bk_val) {
                const Tensor bk = Tensor::full({kH, kW}, bk_val, Device::CUDA, DataType::Float32);
                Tensor g_s1 = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
                Tensor g_s2 = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
                Tensor g_a = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
                Tensor g_m = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
                kernels::launch_depth_distortion_loss(
                    s1.ptr<float>(), s2.ptr<float>(), alpha.ptr<float>(),
                    g_s1.ptr<float>(), g_s2.ptr<float>(), g_a.ptr<float>(),
                    kW, kH, 0.5f, nullptr, nullptr, dmed.ptr<float>(), g_m.ptr<float>(), 0.25f,
                    nullptr, 0.0f, 0.0f, bk.ptr<float>());
                EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                const size_t idx = 3 * kW + 3;
                return std::tuple{
                    g_s1.cpu().to_vector()[idx], g_s2.cpu().to_vector()[idx],
                    g_a.cpu().to_vector()[idx], g_m.cpu().to_vector()[idx]};
            };
            const auto [g1_gl, g2_gl, ga_gl, gm_gl] = run_dd(-2.0f);
            EXPECT_FLOAT_EQ(g1_gl, 0.0f);
            EXPECT_FLOAT_EQ(g2_gl, 0.0f);
            EXPECT_FLOAT_EQ(ga_gl, 0.0f);
            EXPECT_FLOAT_EQ(gm_gl, 0.0f);

            for (const float active_bk : {-1.0f, 3.0f}) {
                const auto [g1_on, g2_on, ga_on, gm_on] = run_dd(active_bk);
                EXPECT_GT(std::fabs(g1_on), 1e-6f);
                EXPECT_GT(std::fabs(g2_on), 1e-6f);
                EXPECT_GT(std::fabs(ga_on), 1e-6f);
                EXPECT_GT(std::fabs(gm_on), 1e-6f);
            }
        }
    }

    // 2) Channel B confirmation threshold (>= 0.08f) & mass-weighted decay:
    //    row 0: sc=0.10 (>= 0.08), sb=0.00 -> increments fc (+1.0).
    //    row 1: sc=0.10, sb=0.20 (sc < sb) from fc=2.0 -> does NOT increment and decays (< 2.0).
    //    row 2: sc=0.00, sb=0.002 (< 0.01) from fc=2.0 -> does NOT decay (stays 2.0).
    //    row 3: sc=0.05 (< 0.08), sb=0.00 -> does NOT increment (stays 0.0).
    {
        constexpr size_t kN = 4;
        Tensor sf = Tensor::from_vector(std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f}, {kN}, Device::CUDA);
        Tensor sb = Tensor::from_vector(std::vector<float>{0.0f, 0.20f, 0.002f, 0.0f}, {kN}, Device::CUDA);
        Tensor sc = Tensor::from_vector(std::vector<float>{0.10f, 0.10f, 0.0f, 0.05f}, {kN}, Device::CUDA);
        Tensor fe = Tensor::zeros({kN}, Device::CUDA);
        Tensor be = Tensor::zeros({kN}, Device::CUDA);
        Tensor oe = Tensor::zeros({kN}, Device::CUDA);
        Tensor fc = Tensor::from_vector(std::vector<float>{0.0f, 2.0f, 2.0f, 0.0f}, {kN}, Device::CUDA);
        Tensor dt = Tensor::zeros({kN}, Device::CUDA);

        launch_behind_evidence_update(
            sf.ptr<float>(), sb.ptr<float>(), fe.ptr<float>(), be.ptr<float>(),
            oe.ptr<float>(), dt.ptr<float>(), 0.92f, 0.92f, 0.85f, kN,
            nullptr, sc.ptr<float>(), fc.ptr<float>());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto fc_v = fc.cpu().to_vector();
        EXPECT_NEAR(fc_v[0], 1.0f, 1e-6f);
        EXPECT_LT(fc_v[1], 2.0f);
        EXPECT_NEAR(fc_v[2], 2.0f, 1e-6f);
        EXPECT_FLOAT_EQ(fc_v[3], 0.0f);
    }
}

TEST(Phase1PhotometricTest, BehindSurfaceTightConfirmAndGreyBandAbstain) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int kW = 16;
    constexpr int kH = 16;
    Camera cam(
        Tensor::eye(3, Device::CPU),
        Tensor::zeros({3}, Device::CPU),
        32.0f, 32.0f, 8.0f, 8.0f,
        Tensor{}, Tensor{},
        geosun::splat::core::CameraModelType::PINHOLE,
        "tight_confirm_grey_band.png",
        {}, {}, kW, kH, 0, 0);

    const Tensor bg = Tensor::zeros({3}, Device::CUDA);
    const Tensor zero_img = Tensor::zeros({3, kH, kW}, Device::CUDA);
    const Tensor zero_alpha = Tensor::zeros({kH, kW}, Device::CUDA);
    const Tensor zero_depth = Tensor::zeros({kH, kW}, Device::CUDA);
    const Tensor zero_depth_sq = Tensor::zeros({kH, kW}, Device::CUDA);
    const Tensor zero_normal = Tensor::zeros({3, kH, kW}, Device::CUDA);

    // 1) Splat 10 cm behind prior (d_prior=2.0m, splat at z=2.10m > 2.0 + 0.06) gets ZERO step_confirm,
    //    whereas a surface splat at z=2.0m gets positive step_confirm.
    {
        SplatData splats(
            0,
            Tensor::from_vector({0.0f, 0.0f, 2.00f, 0.0f, 0.0f, 2.10f}, {2, 3}, Device::CUDA),
            Tensor::zeros({2, 1, 3}, Device::CUDA),
            Tensor::empty({2, 0, 3}, Device::CUDA),
            Tensor::from_vector({-1.5f, -1.5f, -2.5f, -1.5f, -1.5f, -2.5f}, {2, 3}, Device::CUDA),
            Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f}, {2, 4}, Device::CUDA),
            Tensor::from_vector({-1.5f, 0.0f}, {2, 1}, Device::CUDA), // front T_back ~ 0.82 >= 0.50
            1.0f);
        AdamOptimizer opt(splats, AdamConfig{});
        opt.allocate_gradients();
        opt.zero_grad(0);
        auto fwd = gsplat_rasterize_forward(
            cam, splats, const_cast<Tensor&>(bg), 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
        ASSERT_TRUE(fwd.has_value());
        const Tensor prior_d = Tensor::full({kH, kW}, 2.0f, Device::CUDA, DataType::Float32);
        const Tensor bk_lim = Tensor::full({kH, kW}, 2.07f, Device::CUDA, DataType::Float32);
        const Tensor bk_wt = Tensor::full({kH, kW}, 0.01f, Device::CUDA, DataType::Float32);
        const Tensor distrust = Tensor::zeros({2}, Device::CUDA);
        Tensor sf = Tensor::zeros({2}, Device::CUDA);
        Tensor sb = Tensor::zeros({2}, Device::CUDA);
        Tensor sc = Tensor::zeros({2}, Device::CUDA);
        gsplat_rasterize_backward(
            fwd->second, zero_img, zero_alpha, splats, opt, {}, {}, {},
            zero_depth, zero_normal, 0.f, {}, {}, zero_depth_sq, -1, Tensor{}, Tensor{}, Tensor{},
            Tensor{}, true, bk_lim, bk_wt, distrust, sf, sb, prior_d, sc);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto sc_v = sc.cpu().to_vector();
        const auto sb_v = sb.cpu().to_vector();
        EXPECT_GT(sc_v[0], 0.5f);
        EXPECT_FLOAT_EQ(sc_v[1], 0.0f);
        EXPECT_GT(sb_v[1], 0.5f);
    }

    // 2) Oblique/far camera grey band (d_prior=10.0m -> front_tol=0.30m, bk_lim=11.0m):
    //    splat at z=10.5m lies inside (10.30, 11.0] -> must abstain (zero step_front, zero step_back).
    {
        SplatData splats(
            0,
            Tensor::from_vector({0.0f, 0.0f, 10.5f}, {1, 3}, Device::CUDA),
            Tensor::zeros({1, 1, 3}, Device::CUDA),
            Tensor::empty({1, 0, 3}, Device::CUDA),
            Tensor::from_vector({-0.5f, -0.5f, -2.5f}, {1, 3}, Device::CUDA),
            Tensor::from_vector({1.f, 0.f, 0.f, 0.f}, {1, 4}, Device::CUDA),
            Tensor::from_vector({0.0f}, {1, 1}, Device::CUDA),
            1.0f);
        AdamOptimizer opt(splats, AdamConfig{});
        opt.allocate_gradients();
        opt.zero_grad(0);
        auto fwd = gsplat_rasterize_forward(
            cam, splats, const_cast<Tensor&>(bg), 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
        ASSERT_TRUE(fwd.has_value());
        const Tensor prior_d = Tensor::full({kH, kW}, 10.0f, Device::CUDA, DataType::Float32);
        const Tensor bk_lim = Tensor::full({kH, kW}, 11.0f, Device::CUDA, DataType::Float32);
        const Tensor bk_wt = Tensor::full({kH, kW}, 0.01f, Device::CUDA, DataType::Float32);
        const Tensor distrust = Tensor::zeros({1}, Device::CUDA);
        Tensor sf = Tensor::zeros({1}, Device::CUDA);
        Tensor sb = Tensor::zeros({1}, Device::CUDA);
        Tensor sc = Tensor::zeros({1}, Device::CUDA);
        gsplat_rasterize_backward(
            fwd->second, zero_img, zero_alpha, splats, opt, {}, {}, {},
            zero_depth, zero_normal, 0.f, {}, {}, zero_depth_sq, -1, Tensor{}, Tensor{}, Tensor{},
            Tensor{}, true, bk_lim, bk_wt, distrust, sf, sb, prior_d, sc);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_FLOAT_EQ(sf.cpu().to_vector()[0], 0.0f);
        EXPECT_FLOAT_EQ(sb.cpu().to_vector()[0], 0.0f);
        EXPECT_FLOAT_EQ(sc.cpu().to_vector()[0], 0.0f);
    }

    // 3) Glass Channel A (-2.0f) requires T >= kBehindFrontConfirmMinT (0.50f) to credit bk_front:
    //    front sigmoid(1.1) ~= 0.75 -> back splat sees T <= 0.25 < 0.50 -> bk_front[1] == 0.0 on BOTH kernels.
    //    Also tests low-T behind leakage (T ~= 0.076 >= 0.02, front sigmoid(2.5) ~= 0.924) accumulates bk_back[1] > 0.
    {
        auto run_pair = [&](const float front_logit, const float bk_lim_val, const float bk_wt_val) {
            SplatData splats(
                0,
                Tensor::from_vector({0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 3.5f}, {2, 3}, Device::CUDA),
                Tensor::zeros({2, 1, 3}, Device::CUDA),
                Tensor::empty({2, 0, 3}, Device::CUDA),
                Tensor::from_vector({-0.7f, -0.7f, -2.5f, -2.3f, -2.3f, -2.5f}, {2, 3}, Device::CUDA),
                Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f}, {2, 4}, Device::CUDA),
                Tensor::from_vector({front_logit, 0.0f}, {2, 1}, Device::CUDA),
                1.0f);
            AdamOptimizer opt(splats, AdamConfig{});
            opt.allocate_gradients();
            opt.zero_grad(0);
            auto fwd = gsplat_rasterize_forward(
                cam, splats, const_cast<Tensor&>(bg), 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
            EXPECT_TRUE(fwd.has_value());
            const auto& ctx = fwd->second;
            const Tensor prior_d = Tensor::full({kH, kW}, 2.0f, Device::CUDA, DataType::Float32);
            const Tensor bk_lim = Tensor::full({kH, kW}, bk_lim_val, Device::CUDA, DataType::Float32);
            const Tensor bk_wt = Tensor::full({kH, kW}, bk_wt_val, Device::CUDA, DataType::Float32);
            const Tensor distrust = Tensor::zeros({2}, Device::CUDA, DataType::Float32);
            Tensor sf_pix = Tensor::zeros({2}, Device::CUDA);
            Tensor sb_pix = Tensor::zeros({2}, Device::CUDA);
            Tensor sf_sub = Tensor::zeros({2}, Device::CUDA);
            Tensor sb_sub = Tensor::zeros({2}, Device::CUDA);
            Tensor v_m = Tensor::zeros({2, 3}, Device::CUDA);
            Tensor v_q = Tensor::zeros({2, 4}, Device::CUDA);
            Tensor v_s = Tensor::zeros({2, 3}, Device::CUDA);
            Tensor v_c = Tensor::zeros({2, ctx.channels}, Device::CUDA);
            Tensor v_o = Tensor::zeros({2}, Device::CUDA);
            gsplat_lfs::RenderGradPlanes gp{
                zero_img.ptr<float>(), zero_depth.ptr<float>(), zero_normal.ptr<float>(), zero_depth_sq.ptr<float>()};
            gsplat_lfs::ExtraDepthBwd ed{};
            ed.behind_surface_limit = bk_lim.ptr<float>();
            ed.behind_surface_weight = bk_wt.ptr<float>();
            ed.behind_distrust = distrust.ptr<float>();
            ed.behind_step_front = sf_pix.ptr<float>();
            ed.behind_step_back = sb_pix.ptr<float>();
            ed.prior_surface_depth = prior_d.ptr<float>();
            gsplat_lfs::rasterize_to_pixels_from_world_3dgs_bwd(
                ctx.means.ptr<float>(), ctx.quats.ptr<float>(), ctx.scales.ptr<float>(),
                ctx.colors_ptr, ctx.opacities.ptr<float>(),
                bg.ptr<float>(), nullptr, nullptr,
                ctx.compensations_ptr, ctx.dilations_ptr,
                1u, ctx.N, static_cast<uint32_t>(ctx.n_sort), ctx.channels,
                ctx.image_width, ctx.image_height, ctx.tile_size,
                ctx.viewmat_ptr, nullptr, ctx.K_ptr,
                ctx.camera_model, ::UnscentedTransformParameters{}, ctx.shutter_type,
                ctx.radial_ptr, ctx.tangential_ptr, ctx.thin_prism_ptr,
                ctx.tile_offsets_ptr, ctx.flatten_ids_ptr,
                ctx.render_alphas_ptr, ctx.last_ids_ptr,
                nullptr, zero_alpha.ptr<float>(),
                v_m.ptr<float>(), v_q.ptr<float>(), v_s.ptr<float>(),
                v_c.ptr<float>(), v_o.ptr<float>(),
                nullptr, nullptr, nullptr, nullptr, nullptr,
                ctx.stream, gsplat_lfs::TileRange{}, gsplat_lfs::ScreenFootprint{},
                {}, nullptr, gp, false, ed, ctx.vis_gids_ptr);
            gsplat_rasterize_backward(
                fwd->second, zero_img, zero_alpha, splats, opt, {}, {}, {},
                zero_depth, zero_normal, 0.f, {}, {}, zero_depth_sq, -1, Tensor{}, Tensor{}, Tensor{},
                Tensor{}, true, bk_lim, bk_wt, distrust, sf_sub, sb_sub, prior_d);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return std::tuple{sf_pix.cpu().to_vector(), sb_pix.cpu().to_vector(),
                              sf_sub.cpu().to_vector(), sb_sub.cpu().to_vector()};
        };

        // Glass sentinel (-2.0f) under opaque-ish front surface (T < 0.50): back splat does NOT gain bk_front!
        {
            const auto [sf_p, sb_p, sf_s, sb_s] = run_pair(1.1f, -2.0f, 0.0f);
            (void)sb_p;
            (void)sb_s;
            EXPECT_GT(sf_p[0], 0.5f);
            EXPECT_FLOAT_EQ(sf_p[1], 0.0f);
            EXPECT_NEAR(sf_s[0], sf_p[0], 1e-4f);
            EXPECT_FLOAT_EQ(sf_s[1], 0.0f);
        }

        // Low-T behind-solid leakage (T >= 0.02, T < 0.15): accumulates bk_back on BOTH kernels!
        {
            const auto [sf_p, sb_p, sf_s, sb_s] = run_pair(2.5f, 2.5f, 0.01f);
            (void)sf_p;
            (void)sf_s;
            EXPECT_GT(sb_p[1], 0.02f);
            EXPECT_NEAR(sb_s[1], sb_p[1], 1e-4f);
        }
    }
}

TEST(Phase1PhotometricTest, BehindSurfaceShallowMedianAnchorAndConfirmVetoBlock) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;
    using namespace geosun::splat::training::kernels;

    // 1) build_free_space_map with enable_shallow_median (symmetric slab for fs_lim + bk_lim):
    {
        constexpr int kW = 12;
        constexpr int kH = 12;
        const Tensor solid = Tensor::full({kH, kW}, uint8_t{255}, Device::CUDA, DataType::UInt8);
        const Tensor transition = Tensor::full({kH, kW}, uint8_t{192}, Device::CUDA, DataType::UInt8);
        const Tensor flat_target = Tensor::full({kH, kW}, 1.0f, Device::CUDA, DataType::Float32);
        const Tensor smooth_med = Tensor::full({kH, kW}, 1.002f, Device::CUDA, DataType::Float32);
        Tensor fs_lim = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
        Tensor fs_wt = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
        Tensor bk_lim = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
        Tensor bk_wt = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);

        // 1a) enable_shallow_median=true tightens fs_lim 0.90f -> 1.002f - 0.015f = 0.987f and bk_lim 1.06f -> 1.014f.
        launch_build_free_space_map(
            flat_target.ptr<float>(), kW, kH, 1.0f, 0.0f, 0.08f,
            fs_lim.ptr<float>(), fs_wt.ptr<float>(), nullptr, nullptr, nullptr, smooth_med.ptr<float>(),
            0.5f, bk_lim.ptr<float>(), bk_wt.ptr<float>(),
            solid.ptr<uint8_t>(), nullptr, true, nullptr, nullptr, true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_NEAR(fs_lim.cpu().to_vector()[6 * kW + 6], 0.987f, 1e-4f);
        EXPECT_NEAR(bk_lim.cpu().to_vector()[6 * kW + 6], 1.014f, 1e-4f);

        // With DepthRayGrid, neighbor ray lengths enter d_med_min / d_med_max in ray-distance space before / ray_length(3, 3).
        DepthRayGrid grid{32.0f, 32.0f, 6.0f, 6.0f};
        launch_build_free_space_map(
            flat_target.ptr<float>(), kW, kH, 1.0f, 0.0f, 0.08f,
            fs_lim.ptr<float>(), fs_wt.ptr<float>(), nullptr, nullptr, &grid, smooth_med.ptr<float>(),
            0.5f, bk_lim.ptr<float>(), bk_wt.ptr<float>(),
            solid.ptr<uint8_t>(), nullptr, true, nullptr, nullptr, true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const float min_med_ray = 1.002f * std::min({grid.ray_length(3, 3), grid.ray_length(2, 3),
                                                     grid.ray_length(4, 3), grid.ray_length(3, 2),
                                                     grid.ray_length(3, 4)});
        const float max_med_ray = 1.002f * std::max({grid.ray_length(3, 3), grid.ray_length(2, 3),
                                                     grid.ray_length(4, 3), grid.ray_length(3, 2),
                                                     grid.ray_length(3, 4)});
        const float expected_fs_grid_lim = (min_med_ray - 0.015f) / grid.ray_length(3, 3);
        const float expected_bk_grid_lim = (max_med_ray + 0.012f) / grid.ray_length(3, 3);
        EXPECT_NEAR(fs_lim.cpu().to_vector()[3 * kW + 3], expected_fs_grid_lim, 1e-4f);
        EXPECT_NEAR(bk_lim.cpu().to_vector()[3 * kW + 3], expected_bk_grid_lim, 1e-4f);

        // 1b) enable_shallow_median=false keeps prior limits (0.90f and 1.06f).
        launch_build_free_space_map(
            flat_target.ptr<float>(), kW, kH, 1.0f, 0.0f, 0.08f,
            fs_lim.ptr<float>(), fs_wt.ptr<float>(), nullptr, nullptr, nullptr, smooth_med.ptr<float>(),
            0.5f, bk_lim.ptr<float>(), bk_wt.ptr<float>(),
            solid.ptr<uint8_t>(), nullptr, true, nullptr, nullptr, false);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_NEAR(fs_lim.cpu().to_vector()[6 * kW + 6], 0.90f, 1e-4f);
        EXPECT_NEAR(bk_lim.cpu().to_vector()[6 * kW + 6], 1.06f, 1e-4f);

        // 1c) 1-pixel median floater dip (0.97f surrounded by 1.002f, delta 32mm > 15mm):
        //     rejected by smoothness -> fs_lim stays conservative (0.97 - 0.10 = 0.87f), bk_lim stays 1.06f.
        std::vector<float> spike_med_h(static_cast<size_t>(kW * kH), 1.002f);
        spike_med_h[6 * kW + 6] = 0.97f;
        const Tensor spike_med = Tensor::from_vector(spike_med_h, {kH, kW}, Device::CUDA);
        launch_build_free_space_map(
            flat_target.ptr<float>(), kW, kH, 1.0f, 0.0f, 0.08f,
            fs_lim.ptr<float>(), fs_wt.ptr<float>(), nullptr, nullptr, nullptr, spike_med.ptr<float>(),
            0.5f, bk_lim.ptr<float>(), bk_wt.ptr<float>(),
            solid.ptr<uint8_t>(), nullptr, true, nullptr, nullptr, true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_NEAR(fs_lim.cpu().to_vector()[6 * kW + 6], 0.87f, 1e-4f);
        EXPECT_NEAR(bk_lim.cpu().to_vector()[6 * kW + 6], 1.06f, 1e-4f);

        // 1d) Glossy-floor deep-pulled median (1.25f vs 1.0f prior): rejected by prior confirm gate -> 0.90f / 1.06f.
        const Tensor deep_med = Tensor::full({kH, kW}, 1.25f, Device::CUDA, DataType::Float32);
        launch_build_free_space_map(
            flat_target.ptr<float>(), kW, kH, 1.0f, 0.0f, 0.08f,
            fs_lim.ptr<float>(), fs_wt.ptr<float>(), nullptr, nullptr, nullptr, deep_med.ptr<float>(),
            0.5f, bk_lim.ptr<float>(), bk_wt.ptr<float>(),
            solid.ptr<uint8_t>(), nullptr, true, nullptr, nullptr, true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_NEAR(fs_lim.cpu().to_vector()[6 * kW + 6], 0.90f, 1e-4f);
        EXPECT_NEAR(bk_lim.cpu().to_vector()[6 * kW + 6], 1.06f, 1e-4f);

        // 1e) Non-flat sloped patch (d_max - d_min = 0.08f on 1.0f base): passes behind_smooth (<=0.12)
        //     but fails behind_flat (<=0.05) -> fs_lim stays 0.90f, bk_lim stays 1.14f.
        std::vector<float> slope_h(static_cast<size_t>(kW * kH), 1.0f);
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                slope_h[static_cast<size_t>(y) * kW + x] = 1.0f + 0.02f * static_cast<float>(x - 4);
                slope_h[static_cast<size_t>(y) * kW + x] = std::clamp(slope_h[static_cast<size_t>(y) * kW + x], 1.0f, 1.08f);
            }
        }
        const Tensor slope_target = Tensor::from_vector(slope_h, {kH, kW}, Device::CUDA);
        const Tensor slope_med = Tensor::from_vector(slope_h, {kH, kW}, Device::CUDA);
        launch_build_free_space_map(
            slope_target.ptr<float>(), kW, kH, 1.0f, 0.0f, 0.08f,
            fs_lim.ptr<float>(), fs_wt.ptr<float>(), nullptr, nullptr, nullptr, slope_med.ptr<float>(),
            0.5f, bk_lim.ptr<float>(), bk_wt.ptr<float>(),
            solid.ptr<uint8_t>(), nullptr, true, nullptr, nullptr, true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        // At (6, 6): 5x5 covers x in [4..8] -> d_min=1.00, d_max=1.08 -> 0.08 > 0.05 -> 0.90f / 1.14f.
        EXPECT_NEAR(fs_lim.cpu().to_vector()[6 * kW + 6], 0.90f, 1e-4f);
        EXPECT_NEAR(bk_lim.cpu().to_vector()[6 * kW + 6], 1.14f, 1e-4f);

        // 1f) Glass (!med_ok, median=2.0f vs target=1.0f): fs_lim stays conservative 0.90f, bk_lim emits -2.0f.
        const Tensor glass_med = Tensor::full({kH, kW}, 2.0f, Device::CUDA, DataType::Float32);
        launch_build_free_space_map(
            flat_target.ptr<float>(), kW, kH, 1.0f, 0.0f, 0.08f,
            fs_lim.ptr<float>(), fs_wt.ptr<float>(), nullptr, nullptr, nullptr, glass_med.ptr<float>(),
            0.5f, bk_lim.ptr<float>(), bk_wt.ptr<float>(),
            solid.ptr<uint8_t>(), nullptr, true, nullptr, nullptr, true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_NEAR(fs_lim.cpu().to_vector()[6 * kW + 6], 0.90f, 1e-4f);
        EXPECT_FLOAT_EQ(bk_lim.cpu().to_vector()[6 * kW + 6], -2.0f);

        // 1g) Transition Keep (mask=192): !solid_ok -> fs_lim stays conservative 0.90f, bk_lim stays -1.0f.
        launch_build_free_space_map(
            flat_target.ptr<float>(), kW, kH, 1.0f, 0.0f, 0.08f,
            fs_lim.ptr<float>(), fs_wt.ptr<float>(), nullptr, nullptr, nullptr, smooth_med.ptr<float>(),
            0.5f, bk_lim.ptr<float>(), bk_wt.ptr<float>(),
            transition.ptr<uint8_t>(), nullptr, true, nullptr, nullptr, true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_NEAR(fs_lim.cpu().to_vector()[6 * kW + 6], 0.90f, 1e-4f);
        EXPECT_FLOAT_EQ(bk_lim.cpu().to_vector()[6 * kW + 6], -1.0f);
    }

    // 2) Dual-kernel (pixel + sub-tile) parity for shallow behind-surface bk_confirm block:
    //    Front splat at z=1.000m (logit=-0.5f -> T_back ~ 0.62 >= 0.50),
    //    Shallow behind splat at z=1.020m (inside 50mm front_tol of d_prior=1.000m, but > bk_lim=1.014m).
    {
        constexpr int kW = 16;
        constexpr int kH = 16;
        Camera cam(
            Tensor::eye(3, Device::CPU),
            Tensor::zeros({3}, Device::CPU),
            32.0f, 32.0f, 8.0f, 8.0f,
            Tensor{}, Tensor{},
            geosun::splat::core::CameraModelType::PINHOLE,
            "shallow_confirm_block.png",
            {}, {}, kW, kH, 0, 0);

        const Tensor bg = Tensor::zeros({3}, Device::CUDA);
        const Tensor zero_img = Tensor::zeros({3, kH, kW}, Device::CUDA);
        const Tensor zero_alpha = Tensor::zeros({kH, kW}, Device::CUDA);
        const Tensor zero_depth = Tensor::zeros({kH, kW}, Device::CUDA);
        const Tensor zero_depth_sq = Tensor::zeros({kH, kW}, Device::CUDA);
        const Tensor zero_normal = Tensor::zeros({3, kH, kW}, Device::CUDA);

        SplatData splats(
            0,
            Tensor::from_vector({0.0f, 0.0f, 1.000f, 0.0f, 0.0f, 1.020f}, {2, 3}, Device::CUDA),
            Tensor::zeros({2, 1, 3}, Device::CUDA),
            Tensor::empty({2, 0, 3}, Device::CUDA),
            Tensor::from_vector({-1.5f, -1.5f, -3.5f, -1.5f, -1.5f, -3.5f}, {2, 3}, Device::CUDA),
            Tensor::from_vector({1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f}, {2, 4}, Device::CUDA),
            Tensor::from_vector({-0.5f, 0.0f}, {2, 1}, Device::CUDA),
            1.0f);
        AdamOptimizer opt(splats, AdamConfig{});
        opt.allocate_gradients();
        opt.zero_grad(0);
        auto fwd = gsplat_rasterize_forward(
            cam, splats, const_cast<Tensor&>(bg), 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
        ASSERT_TRUE(fwd.has_value());
        const auto& ctx = fwd->second;

        const Tensor prior_d = Tensor::full({kH, kW}, 1.000f, Device::CUDA, DataType::Float32);
        const Tensor bk_lim = Tensor::full({kH, kW}, 1.014f, Device::CUDA, DataType::Float32);
        const Tensor bk_wt = Tensor::full({kH, kW}, 0.01f, Device::CUDA, DataType::Float32);
        const Tensor distrust = Tensor::zeros({2}, Device::CUDA, DataType::Float32);

        Tensor sf_pix = Tensor::zeros({2}, Device::CUDA);
        Tensor sb_pix = Tensor::zeros({2}, Device::CUDA);
        Tensor sc_pix = Tensor::zeros({2}, Device::CUDA);
        Tensor v_m = Tensor::zeros({2, 3}, Device::CUDA);
        Tensor v_q = Tensor::zeros({2, 4}, Device::CUDA);
        Tensor v_s = Tensor::zeros({2, 3}, Device::CUDA);
        Tensor v_c = Tensor::zeros({2, ctx.channels}, Device::CUDA);
        Tensor v_o = Tensor::zeros({2}, Device::CUDA);
        gsplat_lfs::RenderGradPlanes gp{
            zero_img.ptr<float>(), zero_depth.ptr<float>(), zero_normal.ptr<float>(), zero_depth_sq.ptr<float>()};
        gsplat_lfs::ExtraDepthBwd ed{};
        ed.behind_surface_limit = bk_lim.ptr<float>();
        ed.behind_surface_weight = bk_wt.ptr<float>();
        ed.behind_distrust = distrust.ptr<float>();
        ed.behind_step_front = sf_pix.ptr<float>();
        ed.behind_step_back = sb_pix.ptr<float>();
        ed.behind_step_confirm = sc_pix.ptr<float>();
        ed.prior_surface_depth = prior_d.ptr<float>();
        gsplat_lfs::rasterize_to_pixels_from_world_3dgs_bwd(
            ctx.means.ptr<float>(), ctx.quats.ptr<float>(), ctx.scales.ptr<float>(),
            ctx.colors_ptr, ctx.opacities.ptr<float>(),
            bg.ptr<float>(), nullptr, nullptr,
            ctx.compensations_ptr, ctx.dilations_ptr,
            1u, ctx.N, static_cast<uint32_t>(ctx.n_sort), ctx.channels,
            ctx.image_width, ctx.image_height, ctx.tile_size,
            ctx.viewmat_ptr, nullptr, ctx.K_ptr,
            ctx.camera_model, ::UnscentedTransformParameters{}, ctx.shutter_type,
            ctx.radial_ptr, ctx.tangential_ptr, ctx.thin_prism_ptr,
            ctx.tile_offsets_ptr, ctx.flatten_ids_ptr,
            ctx.render_alphas_ptr, ctx.last_ids_ptr,
            nullptr, zero_alpha.ptr<float>(),
            v_m.ptr<float>(), v_q.ptr<float>(), v_s.ptr<float>(),
            v_c.ptr<float>(), v_o.ptr<float>(),
            nullptr, nullptr, nullptr, nullptr, nullptr,
            ctx.stream, gsplat_lfs::TileRange{}, gsplat_lfs::ScreenFootprint{},
            {}, nullptr, gp, false, ed, ctx.vis_gids_ptr);

        Tensor sf_sub = Tensor::zeros({2}, Device::CUDA);
        Tensor sb_sub = Tensor::zeros({2}, Device::CUDA);
        Tensor sc_sub = Tensor::zeros({2}, Device::CUDA);
        gsplat_rasterize_backward(
            fwd->second, zero_img, zero_alpha, splats, opt, {}, {}, {},
            zero_depth, zero_normal, 0.f, {}, {}, zero_depth_sq, -1, Tensor{}, Tensor{}, Tensor{},
            Tensor{}, true, bk_lim, bk_wt, distrust, sf_sub, sb_sub, prior_d, sc_sub);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto sc_p = sc_pix.cpu().to_vector();
        const auto sb_p = sb_pix.cpu().to_vector();
        const auto sc_s = sc_sub.cpu().to_vector();
        const auto sb_s = sb_sub.cpu().to_vector();

        EXPECT_GT(sc_p[0], 0.5f);
        EXPECT_FLOAT_EQ(sb_p[0], 0.0f);
        EXPECT_FLOAT_EQ(sc_p[1], 0.0f);
        EXPECT_GT(sb_p[1], 0.3f);

        EXPECT_NEAR(sc_s[0], sc_p[0], 1e-4f);
        EXPECT_FLOAT_EQ(sb_s[0], 0.0f);
        EXPECT_FLOAT_EQ(sc_s[1], 0.0f);
        EXPECT_NEAR(sb_s[1], sb_p[1], 1e-4f);
    }
}

TEST(Phase1PhotometricTest, CheckpointRoundTripPreservesCameraLightGridAndVeilingGlare) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr size_t N = 8;
    constexpr int h = 16;
    constexpr int w = 24;

    auto make_splats = [&]() {
        std::vector<float> pos(N * 3, 0.0f);
        std::vector<float> sh0(N * 3, 0.5f);
        std::vector<float> scales(N * 3, -3.0f);
        std::vector<float> rots(N * 4, 0.0f);
        std::vector<float> opac(N, 1.0f);
        for (size_t i = 0; i < N; ++i) {
            pos[i * 3 + 0] = static_cast<float>(i);
            rots[i * 4 + 0] = 1.0f;
        }
        return SplatData(
            0,
            Tensor::from_vector(pos, {N, 3}, Device::CUDA),
            Tensor::from_vector(sh0, {N, 1, 3}, Device::CUDA),
            Tensor::empty({N, 0, 3}, Device::CUDA),
            Tensor::from_vector(scales, {N, 3}, Device::CUDA),
            Tensor::from_vector(rots, {N, 4}, Device::CUDA),
            Tensor::from_vector(opac, {N, 1}, Device::CUDA),
            1.0f);
    };

    param::TrainingParameters params_src;
    params_src.optimization = param::OptimizationParameters::mrnf_defaults();
    params_src.optimization.max_cap = 16;
    params_src.optimization.iterations = 1000;
    params_src.optimization.color_variance_warmup_iters = 500;
    params_src.optimization.use_exposure_correction = true;

    auto splats_src = make_splats();
    MRNF mrnf_src(splats_src);
    mrnf_src.initialize(params_src.optimization);

    BilateralGridConfig bg_cfg;
    bg_cfg.per_image_adam = true;
    bg_cfg.charbonnier_tv = true;
    bg_cfg.zero_prior_weight = 0.003f;
    bg_cfg.lr = 0.25;
    bg_cfg.warmup_steps = 0;
    BilateralGrid img_grid_src(2, 8, 8, 4, 1000, bg_cfg, BilateralGridParameterization::ExposureChroma);

    BilateralGridConfig cl_cfg;
    cl_cfg.per_image_adam = true;
    cl_cfg.charbonnier_tv = true;
    cl_cfg.zero_prior_weight = 0.006f;
    cl_cfg.lr = 0.08;
    cl_cfg.warmup_steps = 0;
    BilateralGrid cam_light_src(2, 8, 8, 4, 1000, cl_cfg, BilateralGridParameterization::ExposureChroma);

    CameraVeilingGlareConfig glare_cfg;
    glare_cfg.height = 8;
    glare_cfg.width = 12;
    glare_cfg.lr = 0.05;
    glare_cfg.warmup_steps = 4;
    CameraVeilingGlare glare_src(2, 1000, glare_cfg);

    const Tensor rgb_in = Tensor::full({3, static_cast<size_t>(h), static_cast<size_t>(w)}, 0.4f, Device::CUDA);
    const Tensor grad_rgb = Tensor::full({3, static_cast<size_t>(h), static_cast<size_t>(w)}, -0.02f, Device::CUDA);
    const Tensor depth_guide = Tensor::full({static_cast<size_t>(h), static_cast<size_t>(w)}, 0.5f, Device::CUDA);
    for (int s = 0; s < 3; ++s) {
        img_grid_src.backward(rgb_in, grad_rgb, 0, depth_guide);
        img_grid_src.step_image(0, 1.0f);
        cam_light_src.backward(rgb_in, grad_rgb, 1, depth_guide);
        cam_light_src.step_image(1, 1.0f);
        glare_src.backward(grad_rgb, 1);
        (void)glare_src.step_camera(1);
    }
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const Tensor cam_light_before = cam_light_src.grids().clone();
    const Tensor glare_before = glare_src.grid().cpu().contiguous();
    float glare_before_max = 0.0f;
    for (size_t i = 0; i < glare_before.numel(); ++i) {
        glare_before_max = std::max(glare_before_max, glare_before.ptr<float>()[i]);
    }
    ASSERT_GT(glare_before_max, 0.02f);

    std::stringstream ckpt_stream(std::ios::in | std::ios::out | std::ios::binary);
    const auto ser = serialize_checkpoint(
        ckpt_stream, 250, mrnf_src, params_src,
        &img_grid_src, nullptr, nullptr, nullptr,
        &cam_light_src, &glare_src);
    ASSERT_TRUE(ser.has_value()) << ser.error().detail();

    auto splats_dst = make_splats();
    MRNF mrnf_dst(splats_dst);
    param::TrainingParameters params_dst;
    params_dst.optimization = params_src.optimization;
    mrnf_dst.initialize(params_dst.optimization);
    BilateralGrid img_grid_dst(2, 8, 8, 4, 1000, bg_cfg, BilateralGridParameterization::ExposureChroma);
    BilateralGrid cam_light_dst(2, 8, 8, 4, 1000, cl_cfg, BilateralGridParameterization::ExposureChroma);
    CameraVeilingGlare glare_dst(2, 1000, glare_cfg);

    ckpt_stream.clear();
    ckpt_stream.seekg(0, std::ios::beg);
    const auto loaded = load_checkpoint(
        ckpt_stream, ser->bytes, mrnf_dst, params_dst,
        &img_grid_dst, nullptr, {}, "mem_ckpt", nullptr,
        nullptr, nullptr, &cam_light_dst, &glare_dst);
    ASSERT_TRUE(loaded.has_value()) << loaded.error();
    EXPECT_EQ(*loaded, 250);

    const Tensor cam_light_after = cam_light_dst.grids().contiguous();
    ASSERT_EQ(cam_light_after.shape(), cam_light_before.shape());
    for (size_t i = 0; i < cam_light_before.numel(); ++i) {
        EXPECT_NEAR(cam_light_after.ptr<float>()[i], cam_light_before.ptr<float>()[i], 1e-6f);
    }

    const Tensor glare_after = glare_dst.grid().cpu().contiguous();
    ASSERT_EQ(glare_after.shape(), glare_before.shape());
    for (size_t i = 0; i < glare_before.numel(); ++i) {
        EXPECT_NEAR(glare_after.ptr<float>()[i], glare_before.ptr<float>()[i], 1e-6f);
    }
    EXPECT_EQ(glare_dst.cam_steps(), glare_src.cam_steps());

    // Step both one more time with the same gradient to verify Adam moment tensors (m, v) restored identically.
    glare_src.zero_grad();
    glare_dst.zero_grad();
    glare_src.backward(grad_rgb, 1);
    glare_dst.backward(grad_rgb, 1);
    (void)glare_src.step_camera(1);
    (void)glare_dst.step_camera(1);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const Tensor src_next = glare_src.grid().cpu().contiguous();
    const Tensor dst_next = glare_dst.grid().cpu().contiguous();
    for (size_t i = 0; i < src_next.numel(); ++i) {
        EXPECT_NEAR(dst_next.ptr<float>()[i], src_next.ptr<float>()[i], 1e-6f);
    }

    // Legacy checkpoint without CameraLightGrid / CameraVeilingGlare resets live non-zero state cleanly.
    std::stringstream legacy_stream(std::ios::in | std::ios::out | std::ios::binary);
    const auto ser_legacy = serialize_checkpoint(
        legacy_stream, 100, mrnf_src, params_src, &img_grid_src, nullptr, nullptr);
    ASSERT_TRUE(ser_legacy.has_value()) << ser_legacy.error().detail();

    legacy_stream.clear();
    legacy_stream.seekg(0, std::ios::beg);
    const auto loaded_legacy = load_checkpoint(
        legacy_stream, ser_legacy->bytes, mrnf_dst, params_dst,
        &img_grid_dst, nullptr, {}, "legacy_ckpt", nullptr,
        nullptr, nullptr, &cam_light_dst, &glare_dst);
    ASSERT_TRUE(loaded_legacy.has_value()) << loaded_legacy.error();
    EXPECT_EQ(*loaded_legacy, 100);
    EXPECT_LT(cam_light_dst.max_abs_channel_mean_deviation(), 1e-6f);
    const Tensor glare_reset = glare_dst.grid().cpu().contiguous();
    for (size_t i = 0; i < glare_reset.numel(); ++i) {
        EXPECT_FLOAT_EQ(glare_reset.ptr<float>()[i], 0.0f);
    }
    EXPECT_EQ(glare_dst.cam_steps(), (std::vector<int>{0, 0}));
}

TEST(Phase1PhotometricTest, CornerWedgesActiveOnNonAlphaJpeg) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int H = 100;
    constexpr int W = 100;
    constexpr int kLeg = 14; // 2 * (14 * 15 / 2) = 210 px = 2.1% of 10000 px (in [0.1%, 10%])

    std::vector<float> rgb(static_cast<size_t>(3 * H * W), 0.5f);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const bool top_left_wedge = (x + y) < kLeg;
            const bool top_right_wedge = ((W - 1 - x) + y) < kLeg;
            const size_t p = static_cast<size_t>(y * W + x);
            if (top_left_wedge || top_right_wedge) {
                rgb[0 * H * W + p] = 0.0f;
                rgb[1 * H * W + p] = 0.0f;
                rgb[2 * H * W + p] = 0.0f;
            } else {
                rgb[0 * H * W + p] = 0.6f;
                rgb[1 * H * W + p] = 0.5f;
                rgb[2 * H * W + p] = 0.4f;
            }
        }
    }

    const Tensor img = Tensor::from_vector(
        rgb, {3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
    const auto wedges = find_corner_wedges(img, kResampledPhotoReach);
    ASSERT_TRUE(wedges.has_value());

    const Tensor weight = corner_wedge_weight(*wedges, 0, 0, W, H).cpu().contiguous();
    ASSERT_EQ(weight.shape(), TensorShape({static_cast<size_t>(H), static_cast<size_t>(W)}));
    const float* w_ptr = weight.ptr<float>();

    EXPECT_LT(w_ptr[0 * W + 0], 1.0f);
    EXPECT_LT(w_ptr[2 * W + 3], 1.0f);
    EXPECT_LT(w_ptr[0 * W + (W - 1)], 1.0f);
    EXPECT_LT(w_ptr[2 * W + (W - 4)], 1.0f);
    EXPECT_FLOAT_EQ(w_ptr[(H / 2) * W + (W / 2)], 1.0f);
    EXPECT_FLOAT_EQ(w_ptr[(H - 1) * W + 0], 1.0f);
    EXPECT_FLOAT_EQ(w_ptr[(H - 1) * W + (W - 1)], 1.0f);
}

TEST(Phase1PhotometricTest, RejectsLegacyCheckpointWithFrozenRanges) {
    using namespace geosun::splat::core;

    SplatData model(
        0,
        Tensor::zeros({1, 3}, Device::CUDA),
        Tensor::zeros({1, 1, 3}, Device::CUDA),
        Tensor::empty({1, 0, 3}, Device::CUDA),
        Tensor::zeros({1, 3}, Device::CUDA),
        Tensor::from_vector(std::vector<float>{1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA),
        Tensor::zeros({1, 1}, Device::CUDA),
        1.0f);

    std::ostringstream out(std::ios::binary);
    model.serialize(out);
    std::string v4_bytes = out.str();
    ASSERT_GT(v4_bytes.size(), 8u);
    ASSERT_EQ(static_cast<uint8_t>(v4_bytes.back()), 0u);

    // Non-frozen v4 round-trips cleanly.
    {
        std::istringstream in(v4_bytes, std::ios::binary);
        SplatData loaded;
        EXPECT_NO_THROW(loaded.deserialize(in));
        EXPECT_EQ(loaded.size(), 1);
    }

    // Legacy v4 with has_frozen_ranges == 1 is rejected cleanly by both deserialize and skip_serialized.
    v4_bytes.back() = static_cast<char>(1);
    {
        std::istringstream in(v4_bytes, std::ios::binary);
        SplatData loaded;
        try {
            loaded.deserialize(in);
            FAIL() << "Expected deserialize to reject legacy v4 payload with has_frozen_ranges=1";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("frozen"), std::string::npos) << e.what();
        }
    }
    {
        std::istringstream in(v4_bytes, std::ios::binary);
        try {
            SplatData::skip_serialized(in);
            FAIL() << "Expected skip_serialized to reject legacy v4 payload with has_frozen_ranges=1";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("frozen"), std::string::npos) << e.what();
        }
    }

    // Legacy v5 with has_frozen_ranges == 1 is also rejected cleanly.
    std::string v5_bytes = v4_bytes;
    const uint32_t v5 = 5;
    std::memcpy(v5_bytes.data() + sizeof(uint32_t), &v5, sizeof(v5));
    const int32_t zero_lobes = 0;
    v5_bytes.append(reinterpret_cast<const char*>(&zero_lobes), sizeof(zero_lobes));
    {
        std::istringstream in(v5_bytes, std::ios::binary);
        SplatData loaded;
        try {
            loaded.deserialize(in);
            FAIL() << "Expected deserialize to reject legacy v5 payload with has_frozen_ranges=1";
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("frozen"), std::string::npos) << e.what();
        }
    }
}
