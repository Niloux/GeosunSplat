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
#include "training/kernels/normal_loss.hpp"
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
        &img_grid_dst, nullptr, "mem_ckpt", nullptr,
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
        &img_grid_dst, nullptr, "legacy_ckpt", nullptr,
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

TEST(Phase1PhotometricTest, MetricDepthGemanMcClureFiniteDiffAndRedescending) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;

    constexpr int kW = 16;
    constexpr int kH = 16;
    constexpr size_t kN = static_cast<size_t>(kW) * kH;
    constexpr size_t kCenter = 8 * kW + 8;

    DepthAnchor anchor{};
    anchor.valid = true;
    anchor.metric_exact = true;
    anchor.model = 1;
    anchor.scale = 4.0f;
    anchor.shift = 0.0f; // target_code = 0.5 -> d_gt = 2.0 m

    const Tensor target = Tensor::full({kH, kW}, 0.5f, Device::CUDA, DataType::Float32);
    const Tensor alpha = Tensor::full({kH, kW}, 1.0f, Device::CUDA, DataType::Float32);
    Tensor grad_d = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
    Tensor grad_a = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
    Tensor grad_m = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
    Tensor loss_out = Tensor::zeros({1}, Device::CUDA, DataType::Float32);
    Tensor partials = Tensor::empty({depth_loss_partial_count(kN)}, Device::CUDA, DataType::Float32);

    auto eval_loss = [&](const std::vector<float>& d_h, const std::vector<float>& med_h,
                         const float w_exp, const float w_med, const float w_grad) {
        const Tensor d_t = Tensor::from_vector(d_h, {kH, kW}, Device::CUDA);
        const Tensor m_t = Tensor::from_vector(med_h, {kH, kW}, Device::CUDA);
        launch_metric_depth_loss(
            d_t.ptr<float>(), alpha.ptr<float>(), m_t.ptr<float>(), target.ptr<float>(),
            grad_d.ptr<float>(), grad_a.ptr<float>(), grad_m.ptr<float>(),
            loss_out.ptr<float>(), partials.ptr<float>(),
            kW, kH, w_exp, w_med, w_grad, 1.0f / 65535.0f, &anchor);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return std::tuple{
            loss_out.cpu().to_vector()[0],
            grad_d.cpu().to_vector()[kCenter],
            grad_m.cpu().to_vector()[kCenter]};
    };

    // 1) Inside deadband (|r| = 0.003 < max(0.008/2.0, 0.005) = 0.005): exact zero loss & grad.
    {
        std::vector<float> d_in(kN, 2.0f * std::exp(0.003f));
        std::vector<float> m_in(kN, 2.0f * std::exp(-0.003f));
        const auto [l, gd, gm] = eval_loss(d_in, m_in, 1.0f, 1.0f, 1.0f);
        EXPECT_FLOAT_EQ(l, 0.0f);
        EXPECT_FLOAT_EQ(gd, 0.0f);
        EXPECT_FLOAT_EQ(gm, 0.0f);
    }

    // 2) Finite-difference gradient check for expected + median + grad terms simultaneously.
    {
        std::vector<float> d_base(kN, 2.0f);
        std::vector<float> m_base(kN, 2.0f);
        d_base[kCenter] = 2.0f * std::exp(0.04f);
        m_base[kCenter] = 2.0f * std::exp(0.045f);
        const auto [l0, gd0, gm0] = eval_loss(d_base, m_base, 1.0f, 0.8f, 0.9f);
        ASSERT_GT(l0, 0.0f);

        constexpr float kEps = 1.0e-3f;
        auto d_p = d_base;
        auto d_m = d_base;
        d_p[kCenter] += kEps;
        d_m[kCenter] -= kEps;
        const float fd_d = (std::get<0>(eval_loss(d_p, m_base, 1.0f, 0.8f, 0.9f)) -
                            std::get<0>(eval_loss(d_m, m_base, 1.0f, 0.8f, 0.9f))) /
                           (2.0f * kEps);
        EXPECT_NEAR(gd0, fd_d, std::max(1.0e-6f, 1.0e-3f * std::fabs(fd_d)));

        auto m_p = m_base;
        auto m_m = m_base;
        m_p[kCenter] += kEps;
        m_m[kCenter] -= kEps;
        const float fd_m = (std::get<0>(eval_loss(d_base, m_p, 1.0f, 0.8f, 0.9f)) -
                            std::get<0>(eval_loss(d_base, m_m, 1.0f, 0.8f, 0.9f))) /
                           (2.0f * kEps);
        EXPECT_NEAR(gm0, fd_m, std::max(1.0e-6f, 1.0e-3f * std::fabs(fd_m)));
    }

    // 3) Redescending Geman-McClure: large residual r = 0.30 has < 10% of |dL/dr| at r = 0.04.
    {
        const float e_small = 2.0f * std::exp(0.04f);
        const float e_large = 2.0f * std::exp(0.30f);
        std::vector<float> d_small(kN, e_small);
        std::vector<float> d_large(kN, e_large);
        std::vector<float> m_flat(kN, 2.0f);
        const float g_small = std::fabs(std::get<1>(eval_loss(d_small, m_flat, 1.0f, 0.0f, 0.0f))) * e_small;
        const float g_large = std::fabs(std::get<1>(eval_loss(d_large, m_flat, 1.0f, 0.0f, 0.0f))) * e_large;
        ASSERT_GT(g_small, 0.0f);
        // At r = 0.04, deadband = max(0.008/2, 0.005) = 0.005 -> er = 0.035, u = er/0.07 = 0.5:
        // normalized GM gradient must match Huber-scale stiffness: 2*u / (1 + u^2)^2 = 1.0 / 1.5625 = 0.64.
        EXPECT_NEAR(g_small * static_cast<float>(kN), 0.64f, 1.0e-3f)
            << "Normalized Geman-McClure gradient magnitude must stay Huber-matched inside clean band";
        EXPECT_LT(g_large, 0.10f * g_small)
            << "Geman-McClure redescending gradient must collapse at r=0.30 (g_small="
            << g_small << ", g_large=" << g_large << ")";
    }
}

TEST(Phase1PhotometricTest, MetricDepthSkipsTinyCoverageFrames) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;

    constexpr int kW = 16;
    constexpr int kH = 16;
    constexpr size_t kN = static_cast<size_t>(kW) * kH;

    DepthAnchor anchor{};
    anchor.valid = true;
    anchor.metric_exact = true;
    anchor.model = 1;
    anchor.scale = 4.0f;
    anchor.shift = 0.0f;

    // Only 32 pixels have valid target_depth -> sum_aw = 32.0 < 64.0 -> must zero loss & grads.
    std::vector<float> target_h(kN, 0.0f);
    for (int y = 4; y < 8; ++y) {
        for (int x = 4; x < 12; ++x) {
            target_h[static_cast<size_t>(y) * kW + x] = 0.5f;
        }
    }
    const Tensor target = Tensor::from_vector(target_h, {kH, kW}, Device::CUDA);
    const Tensor depth = Tensor::full({kH, kW}, 2.5f, Device::CUDA, DataType::Float32);
    const Tensor alpha = Tensor::full({kH, kW}, 1.0f, Device::CUDA, DataType::Float32);
    Tensor grad_d = Tensor::full({kH, kW}, 99.0f, Device::CUDA, DataType::Float32);
    Tensor grad_a = Tensor::full({kH, kW}, 99.0f, Device::CUDA, DataType::Float32);
    Tensor loss_out = Tensor::full({1}, 99.0f, Device::CUDA, DataType::Float32);
    Tensor partials = Tensor::empty({depth_loss_partial_count(kN)}, Device::CUDA, DataType::Float32);

    launch_metric_depth_loss(
        depth.ptr<float>(), alpha.ptr<float>(), nullptr, target.ptr<float>(),
        grad_d.ptr<float>(), grad_a.ptr<float>(), nullptr,
        loss_out.ptr<float>(), partials.ptr<float>(),
        kW, kH, 1.0f, 0.0f, 1.0f, 1.0f / 65535.0f, &anchor);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_FLOAT_EQ(loss_out.cpu().to_vector()[0], 0.0f);
    const auto gd = grad_d.cpu().to_vector();
    for (size_t i = 0; i < kN; ++i) {
        EXPECT_FLOAT_EQ(gd[i], 0.0f);
    }
}

TEST(Phase1PhotometricTest, SharpenedNormalLossFiniteDiffAndSmallAnglePull) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;

    constexpr int kW = 16;
    constexpr int kH = 16;
    constexpr size_t kN = static_cast<size_t>(kW) * kH;
    constexpr size_t kIdx = 8 * kW + 8;

    std::vector<float> tgt_h(3 * kN, 0.0f);
    for (size_t i = 0; i < kN; ++i) {
        tgt_h[2 * kN + i] = -1.0f; // target normal = (0, 0, -1)
    }
    const Tensor target = Tensor::from_vector(tgt_h, {3, kH, kW}, Device::CUDA);
    const Tensor alpha = Tensor::full({kH, kW}, 1.0f, Device::CUDA, DataType::Float32);
    Tensor grad_n = Tensor::zeros({3, kH, kW}, Device::CUDA, DataType::Float32);
    Tensor loss_out = Tensor::zeros({1}, Device::CUDA, DataType::Float32);
    Tensor partials = Tensor::empty({normal_loss_partial_count(kN)}, Device::CUDA, DataType::Float32);

    auto run_n = [&](const std::vector<float>& n_h) {
        const Tensor n_t = Tensor::from_vector(n_h, {3, kH, kW}, Device::CUDA);
        launch_normal_loss(
            n_t.ptr<float>(), alpha.ptr<float>(), target.ptr<float>(),
            grad_n.ptr<float>(), loss_out.ptr<float>(), partials.ptr<float>(),
            kW, kH, 1.0f);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto gn = grad_n.cpu().to_vector();
        return std::tuple{
            loss_out.cpu().to_vector()[0],
            gn[kIdx], gn[kN + kIdx], gn[2 * kN + kIdx]};
    };

    constexpr float kPi = 3.14159265358979323846f;
    for (const float deg : {2.0f, 10.0f, 45.0f, 90.0f}) {
        const float rad = deg * (kPi / 180.0f);
        const float nx = std::sin(rad);
        const float nz = -std::cos(rad);
        std::vector<float> n_base(3 * kN, 0.0f);
        for (size_t i = 0; i < kN; ++i) {
            n_base[i] = nx;
            n_base[2 * kN + i] = nz;
        }
        const auto [l0, gnx, gny, gnz] = run_n(n_base);
        ASSERT_GT(l0, 0.0f);

        // Perturb all identical pixels simultaneously and divide by kN to avoid FP32 loss cancellation.
        constexpr float kEps = 1.0e-3f;
        auto n_px = n_base;
        auto n_mx = n_base;
        for (size_t i = 0; i < kN; ++i) {
            n_px[i] += kEps;
            n_mx[i] -= kEps;
        }
        const float fd_x = (std::get<0>(run_n(n_px)) - std::get<0>(run_n(n_mx))) /
                           (2.0f * kEps * static_cast<float>(kN));
        EXPECT_NEAR(gnx, fd_x, std::max(1.0e-6f, 1.0e-3f * std::fabs(fd_x))) << "deg=" << deg;

        auto n_pz = n_base;
        auto n_mz = n_base;
        for (size_t i = 0; i < kN; ++i) {
            n_pz[2 * kN + i] += kEps;
            n_mz[2 * kN + i] -= kEps;
        }
        const float fd_z = (std::get<0>(run_n(n_pz)) - std::get<0>(run_n(n_mz))) /
                           (2.0f * kEps * static_cast<float>(kN));
        EXPECT_NEAR(gnz, fd_z, std::max(1.0e-6f, 1.0e-3f * std::fabs(fd_z))) << "deg=" << deg;
        EXPECT_NEAR(gny, 0.0f, 1.0e-7f);

        if (deg == 2.0f) {
            // Per-pixel tangential gradient norm (undoing 1/N) must stay bounded in [0.45, 0.55].
            const float tang_norm = std::sqrt(gnx * gnx + gny * gny + gnz * gnz) * static_cast<float>(kN);
            EXPECT_GE(tang_norm, 0.45f) << "2-deg sharpened normal pull too weak: " << tang_norm;
            EXPECT_LE(tang_norm, 0.55f) << "2-deg sharpened normal pull unbounded: " << tang_norm;
        }
    }

    // Verify 4-band Transition (192) scaling (0.25x relative to Solid 255).
    {
        const float rad = 20.0f * (kPi / 180.0f);
        std::vector<float> n_h(3 * kN, 0.0f);
        std::vector<uint8_t> mask_h(kN, 255u);
        for (size_t i = 0; i < kN; ++i) {
            n_h[i] = std::sin(rad);
            n_h[2 * kN + i] = -std::cos(rad);
            if (i >= kN / 2) {
                mask_h[i] = 192u; // Transition Keep
            }
        }
        const Tensor n_t = Tensor::from_vector(n_h, {3, kH, kW}, Device::CUDA);
        Tensor mask_t = Tensor::empty({kH, kW}, Device::CUDA, DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(mask_t.ptr<uint8_t>(), mask_h.data(), kN, cudaMemcpyHostToDevice),
                  cudaSuccess);
        launch_normal_loss(
            n_t.ptr<float>(), alpha.ptr<float>(), target.ptr<float>(),
            grad_n.ptr<float>(), loss_out.ptr<float>(), partials.ptr<float>(),
            kW, kH, 1.0f, nullptr, nullptr, nullptr,
            mask_t.ptr<uint8_t>(), nullptr, true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto gn = grad_n.cpu().to_vector();
        const float g_solid = std::fabs(gn[0]);
        const float g_trans = std::fabs(gn[kN / 2]);
        ASSERT_GT(g_solid, 1.0e-6f);
        EXPECT_NEAR(g_trans, 0.25f * g_solid, 1.0e-6f);
    }
}

TEST(Phase1PhotometricTest, DepthDistortionActiveInSparseDepthHolesAndSkipsRenderedEdges) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;

    constexpr int kW = 16;
    constexpr int kH = 16;
    constexpr size_t kN = static_cast<size_t>(kW) * kH;

    // Pure LAS hole: target_depth is 0.0f everywhere, with valid anchor_scale > 0.
    const Tensor target = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
    const Tensor alpha = Tensor::full({kH, kW}, 0.9f, Device::CUDA, DataType::Float32);
    // Expected depth e = 3.0 m (s1 = 2.7), variance > 0 (s2 = 10.8 -> s2/a - e^2 = 12 - 9 = 3).
    const Tensor s1 = Tensor::full({kH, kW}, 2.7f, Device::CUDA, DataType::Float32);
    const Tensor s2 = Tensor::full({kH, kW}, 10.8f, Device::CUDA, DataType::Float32);
    // Smooth median depth 2.8 m on x < 10, silhouette jump (> 5%) to 5.0 m on x >= 10.
    std::vector<float> med_h(kN, 2.8f);
    for (int y = 0; y < kH; ++y) {
        for (int x = 10; x < kW; ++x) {
            med_h[static_cast<size_t>(y) * kW + x] = 5.0f;
        }
    }
    const Tensor dmed = Tensor::from_vector(med_h, {kH, kW}, Device::CUDA);

    Tensor g_s1 = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
    Tensor g_s2 = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
    Tensor g_a = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
    Tensor g_m = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);

    launch_depth_distortion_loss(
        s1.ptr<float>(), s2.ptr<float>(), alpha.ptr<float>(),
        g_s1.ptr<float>(), g_s2.ptr<float>(), g_a.ptr<float>(),
        kW, kH, 0.5f, nullptr, nullptr, dmed.ptr<float>(), g_m.ptr<float>(), 0.25f,
        target.ptr<float>(), 4.0f, 0.0f);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto gs1 = g_s1.cpu().to_vector();
    const auto gs2 = g_s2.cpu().to_vector();
    const auto ga = g_a.cpu().to_vector();
    const auto gm = g_m.cpu().to_vector();

    // Smooth interior pixel inside LAS hole (4, 4) MUST receive full non-zero distortion & mean-median grads.
    constexpr size_t kHoleInterior = 4 * kW + 4;
    EXPECT_GT(std::fabs(gs1[kHoleInterior]), 1.0e-6f);
    EXPECT_GT(std::fabs(gs2[kHoleInterior]), 1.0e-6f);
    EXPECT_GT(std::fabs(ga[kHoleInterior]), 1.0e-6f);
    EXPECT_GT(std::fabs(gm[kHoleInterior]), 1.0e-6f);

    // Silhouette edge pixels (9, 4) and (10, 4) with > 5% median_depth jump MUST be skipped (zero grads).
    for (const size_t edge_idx : {static_cast<size_t>(4 * kW + 9), static_cast<size_t>(4 * kW + 10)}) {
        EXPECT_FLOAT_EQ(gs1[edge_idx], 0.0f);
        EXPECT_FLOAT_EQ(gs2[edge_idx], 0.0f);
        EXPECT_FLOAT_EQ(ga[edge_idx], 0.0f);
        EXPECT_FLOAT_EQ(gm[edge_idx], 0.0f);
    }
}

TEST(Phase1PhotometricTest, SelfSealingMapRequiresSolidSmoothOpaqueMedian) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;

    constexpr int kW = 32;
    constexpr int kH = 32;
    constexpr float kWeight = 0.60f;
    const float expected_w = kWeight / static_cast<float>(kW * kH);

    // Smooth opaque solid surface at 2.0m, with a small 2cm local slope around (6, 6).
    std::vector<float> med(static_cast<size_t>(kW * kH), 2.0f);
    std::vector<float> alpha(static_cast<size_t>(kW * kH), 0.95f);
    std::vector<uint8_t> mask(static_cast<size_t>(kW * kH), 255u);
    med[static_cast<size_t>(6) * kW + 7] = 2.02f; // d_med_max = 2.02, d_med_min = 2.00 -> diff 0.02 <= max(0.04, 0.10)

    // Transition (192) patch at x in [12, 16), y in [4, 10)
    for (int y = 4; y < 10; ++y) {
        for (int x = 12; x < 16; ++x) {
            mask[static_cast<size_t>(y) * kW + x] = 192u;
        }
    }
    // Semi-transparent patch (alpha = 0.70 < 0.85) at (6, 18); moderately opaque (0.87 in [0.85, 0.90)) at (26, 18)
    alpha[static_cast<size_t>(18) * kW + 6] = 0.70f;
    alpha[static_cast<size_t>(18) * kW + 26] = 0.87f;

    // Silhouette edge (> 5% depth jump): x >= 22 jumps from 2.0m to 2.40m
    for (int y = 0; y < kH; ++y) {
        for (int x = 22; x < kW; ++x) {
            med[static_cast<size_t>(y) * kW + x] = 2.40f;
        }
    }
    // Smooth oblique planar ramp around (6, 26): d(x) = 2.0 + 0.005 * (x - 6) -> zero 2nd derivative, non-grazing 5mm/px slope
    for (int y = 24; y <= 28; ++y) {
        for (int x = 4; x <= 8; ++x) {
            med[static_cast<size_t>(y) * kW + x] = 2.0f + 0.005f * static_cast<float>(x - 6);
        }
    }
    // Grazing planar ramp around (16, 26): d(x) = 2.0 + 0.015 * (x - 16) -> 1.5cm/px > step_tol (1.0cm), must stay coarse
    for (int y = 24; y <= 28; ++y) {
        for (int x = 14; x <= 18; ++x) {
            med[static_cast<size_t>(y) * kW + x] = 2.0f + 0.015f * static_cast<float>(x - 16);
        }
    }

    const Tensor d_med = Tensor::from_vector(med, {kH, kW}, Device::CUDA);
    const Tensor d_alpha = Tensor::from_vector(alpha, {kH, kW}, Device::CUDA);
    Tensor d_mask = Tensor::empty({kH, kW}, Device::CUDA, DataType::UInt8);
    ASSERT_EQ(cudaMemcpy(d_mask.data_ptr(), mask.data(), mask.size(), cudaMemcpyHostToDevice), cudaSuccess);
    Tensor bk_lim = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
    Tensor bk_wt = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);

    launch_build_self_sealing_map(
        d_med.ptr<float>(), d_alpha.ptr<float>(), nullptr,
        d_mask.ptr<uint8_t>(), nullptr, true, nullptr,
        kW, kH, kWeight, bk_lim.ptr<float>(), bk_wt.ptr<float>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto lim = bk_lim.cpu().to_vector();
    const auto wt = bk_wt.cpu().to_vector();

    // Non-planar 1-sided 2cm kink at (6, 6): err_x = 0.01 > planar_tol (0.006) -> conservative coarse bound 2.02 + 0.06 = 2.08
    EXPECT_NEAR(lim[6 * kW + 6], 2.08f, 1e-4f);
    EXPECT_NEAR(wt[6 * kW + 6], expected_w, 1e-7f);

    // Smooth non-grazing planar ramp at (6, 26): err_x == 0, max_step = 0.005 <= step_tol (0.010)
    // -> negative planar shallow bound -(2.0 + 0.012 + 0.5 * 0.005) = -2.0145
    EXPECT_NEAR(lim[26 * kW + 6], -2.0145f, 1e-4f);
    EXPECT_NEAR(wt[26 * kW + 6], expected_w, 1e-7f);
    // Grazing planar ramp at (16, 26): max_step = 0.015 > step_tol (0.010) -> stays conservative coarse +(2.015 + 0.06) = +2.075
    EXPECT_NEAR(lim[26 * kW + 16], 2.075f, 1e-4f);
    EXPECT_NEAR(wt[26 * kW + 16], expected_w, 1e-7f);

    // Transition (192) center (14, 6) AND Solid neighbor (11, 6) whose 3x3 touches 192 -> 0
    EXPECT_FLOAT_EQ(lim[6 * kW + 14], 0.0f);
    EXPECT_FLOAT_EQ(wt[6 * kW + 14], 0.0f);
    EXPECT_FLOAT_EQ(lim[6 * kW + 11], 0.0f);
    EXPECT_FLOAT_EQ(wt[6 * kW + 11], 0.0f);

    // Semi-transparent alpha = 0.70 < 0.85 at (6, 18) -> 0; neighbor (7, 18) with alpha=0.95 touching hole (6, 18) -> stays coarse 2.00 + 0.06 = 2.06
    EXPECT_FLOAT_EQ(lim[18 * kW + 6], 0.0f);
    EXPECT_FLOAT_EQ(wt[18 * kW + 6], 0.0f);
    EXPECT_NEAR(lim[18 * kW + 7], 2.06f, 1e-4f);
    EXPECT_NEAR(wt[18 * kW + 7], expected_w, 1e-7f);
    // Moderately opaque alpha = 0.87 in [0.85, 0.90) on flat 2.40m slab at (26, 18) -> stays on coarse bound +(2.40 + 0.03*2.40)
    EXPECT_NEAR(lim[18 * kW + 26], 2.40f + 0.03f * 2.40f, 1e-4f);
    EXPECT_NEAR(wt[18 * kW + 26], expected_w, 1e-7f);

    // Silhouette edge (> 5% jump) at (21, 6) and (22, 6) -> 0; deep planar interior of 2.4m slab at (26, 6) -> negative planar shallow bound -(2.40 + 0.012)
    EXPECT_FLOAT_EQ(lim[6 * kW + 21], 0.0f);
    EXPECT_FLOAT_EQ(wt[6 * kW + 21], 0.0f);
    EXPECT_FLOAT_EQ(lim[6 * kW + 22], 0.0f);
    EXPECT_FLOAT_EQ(wt[6 * kW + 22], 0.0f);
    EXPECT_NEAR(lim[6 * kW + 26], -2.412f, 1e-4f);
    EXPECT_NEAR(wt[6 * kW + 26], expected_w, 1e-7f);

    // Border pixel (0, 6) -> 0
    EXPECT_FLOAT_EQ(lim[6 * kW + 0], 0.0f);
    EXPECT_FLOAT_EQ(wt[6 * kW + 0], 0.0f);

    // Non-null DepthRayGrid (pinhole) + 3x3 neighbor pixel_weight == 0 guard:
    // Construct constant Euclidean ray distance r = 2.0m => camera-space z(x, y) = 2.0 / ray_length(x, y).
    const DepthRayGrid ray_grid{20.0f, 20.0f, 16.0f, 16.0f};
    std::vector<float> z_pin(static_cast<size_t>(kW * kH), 0.0f);
    std::vector<float> pw(static_cast<size_t>(kW * kH), 1.0f);
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            z_pin[static_cast<size_t>(y) * kW + x] = 2.0f / ray_grid.ray_length(x, y);
        }
    }
    pw[static_cast<size_t>(6) * kW + 10] = 0.0f; // masked-out neighbor at (10, 6)
    const Tensor d_z_pin = Tensor::from_vector(z_pin, {kH, kW}, Device::CUDA);
    const Tensor d_pw = Tensor::from_vector(pw, {kH, kW}, Device::CUDA);
    launch_build_self_sealing_map(
        d_z_pin.ptr<float>(), d_alpha.ptr<float>(), d_pw.ptr<float>(),
        nullptr, nullptr, false, nullptr,
        kW, kH, kWeight, bk_lim.ptr<float>(), bk_wt.ptr<float>(), nullptr, &ray_grid);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto lim_pin = bk_lim.cpu().to_vector();
    const auto wt_pin = bk_wt.cpu().to_vector();
    // Off-axis planar interior pixel (4, 6): Euclidean r = 2.0 -> d_back_r = 2.012 + 2*max_step (flat -> 0) -> signed z_lim = -2.012 / ray_len(4, 6)
    EXPECT_NEAR(lim_pin[6 * kW + 4], -2.012f / ray_grid.ray_length(4, 6), 1e-4f);
    EXPECT_NEAR(wt_pin[6 * kW + 4], expected_w, 1e-7f);
    // Neighbor (9, 6) whose 3x3 touches zero-weight pixel (10, 6) must abstain.
    EXPECT_FLOAT_EQ(lim_pin[6 * kW + 9], 0.0f);
    EXPECT_FLOAT_EQ(wt_pin[6 * kW + 9], 0.0f);
}

TEST(Phase1PhotometricTest, SlimFreeSpaceRespectsMedianDepthNoGrossBypass) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;

    constexpr int kW = 48;
    constexpr int kH = 48;
    constexpr float kScale = 10.0f;
    constexpr float kShift = 0.0f;
    constexpr float kWeight = 0.08f;
    const float base_w = kWeight / static_cast<float>(kW * kH);

    std::vector<float> target(static_cast<size_t>(kW * kH), 0.60f); // 6.0m verified LAS everywhere
    std::vector<float> median(static_cast<size_t>(kW * kH), 6.0f);

    // Wide 20x20 foreground at median_depth = 2.0m in front of 6.0m LAS: MUST NEVER bypass d_med!
    for (int y = 6; y < 26; ++y) {
        for (int x = 6; x < 26; ++x) {
            median[static_cast<size_t>(y) * kW + x] = 2.0f;
        }
    }
    // Single LAS hole pixel at (10, 38): 3x3 neighborhood around it MUST emit limit == 0, weight == 0.
    target[static_cast<size_t>(38) * kW + 10] = 0.0f;

    const Tensor d_target = Tensor::from_vector(target, {kH, kW}, Device::CUDA);
    const Tensor d_median = Tensor::from_vector(median, {kH, kW}, Device::CUDA);
    Tensor lim_dev = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
    Tensor wt_dev = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);

    launch_build_free_space_map(
        d_target.ptr<float>(), kW, kH, kScale, kShift, kWeight,
        lim_dev.ptr<float>(), wt_dev.ptr<float>(),
        nullptr, nullptr, nullptr, d_median.ptr<float>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto lim = lim_dev.cpu().to_vector();
    const auto wt = wt_dev.cpu().to_vector();

    // Foreground center (16, 16): d_ref = min(6.0, 2.0) = 2.0 -> d_free = 2.0 - max(0.20, 0.20) = 1.80m, weight = 1x base_w
    EXPECT_LE(lim[16 * kW + 16], 2.0f - 0.20f + 1e-4f);
    EXPECT_NEAR(lim[16 * kW + 16], 1.80f, 1e-4f);
    EXPECT_NEAR(wt[16 * kW + 16], base_w, base_w * 0.02f);

    // Unobstructed background (36, 16): d_ref = 6.0 -> d_free = 6.0 - max(0.20, 0.60) = 5.40m
    EXPECT_NEAR(lim[16 * kW + 36], 5.40f, 1e-4f);
    EXPECT_NEAR(wt[16 * kW + 36], base_w, base_w * 0.02f);

    // 3x3 around LAS hole (10, 38) emits 0; pixel 2 steps away (12, 38) has full 3x3 valid LAS -> active!
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const size_t p = static_cast<size_t>(38 + dy) * kW + (10 + dx);
            EXPECT_FLOAT_EQ(lim[p], 0.0f);
            EXPECT_FLOAT_EQ(wt[p], 0.0f);
        }
    }
    EXPECT_NEAR(lim[38 * kW + 12], 5.40f, 1e-4f);
    EXPECT_NEAR(wt[38 * kW + 12], base_w, base_w * 0.02f);

    // Preserve dimensionless angular cross-section + relative depth-gap gating coverage.
    constexpr float kFsW = 1.0e-5f;
    const float wire_mid = gsplat_lfs::free_space_mid_scale(0.25f, 0.015f, 0.015f);
    EXPECT_FLOAT_EQ(wire_mid, 0.015f);
    EXPECT_FLOAT_EQ(gsplat_lfs::free_space_effective_weight(2.0f, 2.0f, 4.0f, kFsW, wire_mid), kFsW);
    const float wide_mid = gsplat_lfs::free_space_mid_scale(0.37f, 0.26f, 0.004f);
    EXPECT_NEAR(gsplat_lfs::free_space_effective_weight(2.2f, 2.2f, 3.5f, kFsW, wide_mid), 10.0f * kFsW, 1e-9f);
    EXPECT_FLOAT_EQ(gsplat_lfs::free_space_effective_weight(3.5f, 3.5f, 3.5f, kFsW, wide_mid), 0.0f);
}

TEST(Phase1PhotometricTest, ZeroEmaSelfSealingRasterBackward) {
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
        "self_seal_test.png",
        {}, {}, kW, kH, 0, 0);

    // Front surface at z=2.0m (opac=0.5), behind ghost at z=3.5m (opac=0.5).
    auto make_two_splats = []() {
        return SplatData(
            0,
            Tensor::from_vector({0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 3.5f}, {2, 3}, Device::CUDA),
            Tensor::from_vector({0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, {2, 1, 3}, Device::CUDA),
            Tensor::empty({2, 0, 3}, Device::CUDA),
            Tensor::from_vector({-0.7f, -0.7f, -2.5f, -2.3f, -2.3f, -2.5f}, {2, 3}, Device::CUDA),
            Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {2, 4}, Device::CUDA),
            Tensor::from_vector({0.0f, 0.0f}, {2, 1}, Device::CUDA),
            1.0f);
    };

    Tensor bg = Tensor::zeros({3}, Device::CUDA);
    const Tensor zero_img = Tensor::zeros({3, kH, kW}, Device::CUDA);
    const Tensor zero_alpha = Tensor::zeros({kH, kW}, Device::CUDA);
    const Tensor zero_depth = Tensor::zeros({kH, kW}, Device::CUDA);
    const Tensor zero_depth_sq = Tensor::zeros({kH, kW}, Device::CUDA);
    const Tensor grad_normal = Tensor::full({3, kH, kW}, 0.05f, Device::CUDA, DataType::Float32);
    const Tensor err_map = Tensor::full({kH, kW}, 0.5f, Device::CUDA, DataType::Float32);
    const Tensor edge_map = Tensor::full({kH, kW}, 0.5f, Device::CUDA, DataType::Float32);
    const Tensor bk_lim = Tensor::full({kH, kW}, 2.5f, Device::CUDA, DataType::Float32);
    const Tensor bk_wt = Tensor::full({kH, kW}, 0.01f, Device::CUDA, DataType::Float32);

    auto splats = make_two_splats();
    splats._densification_info = Tensor::zeros({2, 2}, Device::CUDA, DataType::Float32);
    AdamOptimizer opt(splats, AdamConfig{});
    opt.allocate_gradients();
    opt.zero_grad(0);

    auto fwd = gsplat_rasterize_forward(
        cam, splats, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
    ASSERT_TRUE(fwd.has_value()) << fwd.error();
    const auto& ctx = fwd->second;

    gsplat_lfs::RenderGradPlanes gp{
        zero_img.ptr<float>(), zero_depth.ptr<float>(),
        grad_normal.ptr<float>(), zero_depth_sq.ptr<float>()};
    gsplat_lfs::ExtraDepthBwd ed{};
    ed.behind_surface_limit = bk_lim.ptr<float>();
    ed.behind_surface_weight = bk_wt.ptr<float>();
    ed.value_only_depth_channel = true;
    ed.value_only_normal_grad = true;
    ed.value_only_median_alpha = true;

    auto run_raw_bwd = [&](const bool use_splat) {
        struct Res {
            Tensor v_means, v_scales, v_colors, v_opac, dens_w, dens_e, edge, peak;
        };
        Res r;
        r.v_means = Tensor::zeros({2, 3}, Device::CUDA);
        Tensor v_quats = Tensor::zeros({2, 4}, Device::CUDA);
        r.v_scales = Tensor::zeros({2, 3}, Device::CUDA);
        r.v_colors = Tensor::zeros({2, ctx.channels}, Device::CUDA);
        r.v_opac = Tensor::zeros({2}, Device::CUDA);
        r.dens_w = Tensor::zeros({2}, Device::CUDA);
        r.dens_e = Tensor::zeros({2}, Device::CUDA);
        r.edge = Tensor::zeros({2}, Device::CUDA);
        r.peak = Tensor::zeros({2}, Device::CUDA);

        gsplat_lfs::ScreenFootprint fp{};
        if (use_splat) {
            fp.means2d = ctx.means2d_ptr;
            fp.conics = ctx.conics_ptr;
            fp.radii = ctx.radii_ptr;
            fp.tile_keys = ctx.sub_tile_masks ? ctx.isect_ids_ptr : nullptr;
            fp.tile_keys32 = ctx.sub_tile_masks ? ctx.isect_keys32_ptr : nullptr;
            fp.tile_order = ctx.tile_order_ptr;
            fp.tile_keys32_exact_4x8 = ctx.sub_tile_masks && ctx.tile_keys32_exact_4x8;
        }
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
            r.v_means.ptr<float>(), v_quats.ptr<float>(), r.v_scales.ptr<float>(),
            r.v_colors.ptr<float>(), r.v_opac.ptr<float>(),
            r.dens_w.ptr<float>(), r.dens_e.ptr<float>(), err_map.ptr<float>(),
            edge_map.data_ptr(), r.edge.ptr<float>(),
            ctx.stream, gsplat_lfs::TileRange{}, fp,
            {}, r.peak.ptr<float>(), gp, false, ed, ctx.vis_gids_ptr);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return r;
    };

    // 1) Per-pixel fallback kernel and subtile bwd_splat_kernel (non-AoS).
    std::vector<int> gids_host = {0, 1};
    if (ctx.vis_gids_ptr != nullptr && ctx.nnz > 0) {
        gids_host = Tensor::from_blob(
            ctx.vis_gids_ptr, {ctx.nnz}, Device::CUDA, DataType::Int32).cpu().to_vector_int();
    }
    const auto pix = run_raw_bwd(false);
    const auto splat = run_raw_bwd(true);

    // 2) Production gsplat_rasterize_backward (dispatches bwd_micro_kernel + AoS scatter).
    Tensor peak_micro = Tensor::zeros({2}, Device::CUDA);
    Tensor edge_micro = Tensor::zeros({2}, Device::CUDA);
    gsplat_rasterize_backward(
        fwd->second, zero_img, zero_alpha, splats, opt, err_map, edge_map, edge_micro,
        zero_depth, grad_normal, 0.f, {}, peak_micro, zero_depth_sq, -1,
        Tensor{}, Tensor{}, Tensor{}, Tensor{}, true, bk_lim, bk_wt);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto op_pix = pix.v_opac.cpu().to_vector();
    const auto op_splat = splat.v_opac.cpu().to_vector();
    const auto op_micro = opt.get_grad(ParamType::Opacity).cpu().to_vector();
    const auto pk_pix = pix.peak.cpu().to_vector();
    const auto pk_splat = splat.peak.cpu().to_vector();
    const auto pk_micro = peak_micro.cpu().to_vector();
    const auto ed_pix = pix.edge.cpu().to_vector();
    const auto ed_splat = splat.edge.cpu().to_vector();
    const auto ed_micro = edge_micro.cpu().to_vector();
    const auto dw_pix = pix.dens_w.cpu().to_vector();
    const auto dw_splat = splat.dens_w.cpu().to_vector();
    const auto vc_splat = splat.v_colors.cpu().to_vector();
    const auto vm_splat = splat.v_means.cpu().to_vector();
    const auto vs_splat = splat.v_scales.cpu().to_vector();
    const auto di_micro = splats._densification_info.cpu().to_vector();

    // Front shell (0) receives sealing push (< 0), real blend_peak, real edge/dens/normal grads.
    EXPECT_LT(op_pix[0], -1e-4f);
    EXPECT_NEAR(op_splat[0], op_pix[0], 1e-5f);
    EXPECT_NEAR(op_micro[0], op_pix[0], 1e-5f);
    EXPECT_GT(pk_pix[0], 0.1f);
    EXPECT_NEAR(pk_splat[0], pk_pix[0], 1e-5f);
    EXPECT_NEAR(pk_micro[0], pk_pix[0], 1e-5f);
    EXPECT_GT(ed_pix[0], 0.1f);
    EXPECT_NEAR(ed_splat[0], ed_pix[0], 1e-5f);
    EXPECT_NEAR(ed_micro[0], ed_pix[0], 1e-5f);
    EXPECT_GT(dw_pix[0], 0.1f);
    EXPECT_NEAR(dw_splat[0], dw_pix[0], 1e-5f);
    EXPECT_NEAR(di_micro[0], dw_pix[0], 1e-5f);

    // Back splat (1) receives direct positive suppression (> 0) with zero EMA, dead blend_peak,
    // and suppressed normal / densification / edge gradients.
    EXPECT_GT(op_pix[1], 1e-3f);
    EXPECT_NEAR(op_splat[1], op_pix[1], 1e-5f);
    EXPECT_NEAR(op_micro[1], op_pix[1], 1e-5f);
    EXPECT_NEAR(pk_pix[1], gsplat_lfs::kBehindDeadBlendPeak, 1e-7f);
    EXPECT_NEAR(pk_splat[1], gsplat_lfs::kBehindDeadBlendPeak, 1e-7f);
    EXPECT_NEAR(pk_micro[1], gsplat_lfs::kBehindDeadBlendPeak, 1e-7f);
    EXPECT_FLOAT_EQ(ed_pix[1], 0.0f);
    EXPECT_FLOAT_EQ(ed_splat[1], 0.0f);
    EXPECT_FLOAT_EQ(ed_micro[1], 0.0f);
    EXPECT_FLOAT_EQ(dw_pix[1], 0.0f);
    EXPECT_FLOAT_EQ(dw_splat[1], 0.0f);
    EXPECT_FLOAT_EQ(di_micro[1], 0.0f);

    // Normal color grads (channels 4..6): front non-zero, back strictly zero.
    int vid_front = -1, vid_back = -1;
    for (int v = 0; v < static_cast<int>(gids_host.size()); ++v) {
        if (gids_host[v] == 0) vid_front = v;
        if (gids_host[v] == 1) vid_back = v;
    }
    ASSERT_GE(vid_front, 0);
    ASSERT_GE(vid_back, 0);
    EXPECT_GT(std::fabs(vc_splat[static_cast<size_t>(vid_front) * ctx.channels + 4]), 1e-4f);
    EXPECT_FLOAT_EQ(vc_splat[static_cast<size_t>(vid_back) * ctx.channels + 4], 0.0f);
    EXPECT_FLOAT_EQ(vc_splat[static_cast<size_t>(vid_back) * ctx.channels + 5], 0.0f);
    EXPECT_FLOAT_EQ(vc_splat[static_cast<size_t>(vid_back) * ctx.channels + 6], 0.0f);

    // Zero spatial/scale repulsion from self-sealing (only opacity + normal quaternion grads).
    for (float v : vm_splat) EXPECT_FLOAT_EQ(v, 0.0f);
    for (float v : vs_splat) EXPECT_FLOAT_EQ(v, 0.0f);
}

TEST(Phase1PhotometricTest, ShallowPlanarSelfSealingColorAndOcclusionGuard) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    // Pure helper contract checks first.
    {
        // Planar shallow bound -2.012: deep bound = 2.012 + 0.06036 = 2.07236
        const auto match_shallow = gsplat_lfs::eval_behind_surface(
            2.025f, 0.10f, -2.012f, 0.01f, true, 0.85f, 0.85f, 0.85f, 0.84f, 0.84f, 0.84f);
        EXPECT_FALSE(match_shallow.is_deep);
        EXPECT_FALSE(match_shallow.is_shallow_discordant);
        EXPECT_FALSE(match_shallow.suppress_ghost_meta);
        EXPECT_FLOAT_EQ(match_shallow.opac_weight, 0.0f);

        const auto dark_open_T = gsplat_lfs::eval_behind_surface(
            2.025f, 0.45f, -2.012f, 0.01f, true, 0.20f, 0.20f, 0.20f, 0.85f, 0.85f, 0.85f);
        EXPECT_FALSE(dark_open_T.is_shallow_discordant);
        EXPECT_FALSE(dark_open_T.suppress_ghost_meta);
        EXPECT_FLOAT_EQ(dark_open_T.opac_weight, 0.0f);

        const auto dark_occluded = gsplat_lfs::eval_behind_surface(
            2.025f, 0.02f, -2.012f, 0.01f, true, 0.20f, 0.20f, 0.20f, 0.85f, 0.85f, 0.85f);
        EXPECT_FALSE(dark_occluded.is_deep);
        EXPECT_TRUE(dark_occluded.is_shallow_discordant);
        EXPECT_TRUE(dark_occluded.suppress_ghost_meta);
        EXPECT_NEAR(dark_occluded.opac_weight, gsplat_lfs::kBehindShallowMinTScale * 0.01f, 1e-7f);

        // Even color-matching deep ghost past deep_lim (> 2.07236) is unconditionally caught as deep.
        const auto match_deep = gsplat_lfs::eval_behind_surface(
            2.15f, 0.10f, -2.012f, 0.01f, true, 0.85f, 0.85f, 0.85f, 0.85f, 0.85f, 0.85f);
        EXPECT_TRUE(match_deep.is_deep);
        EXPECT_TRUE(match_deep.suppress_ghost_meta);
        EXPECT_NEAR(match_deep.opac_weight, 0.10f * 0.01f, 1e-7f);

        // NaN bk_lim must safely no-op (never treated as active).
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        EXPECT_FALSE(gsplat_lfs::is_behind_limit_active(qnan));
        EXPECT_FALSE(gsplat_lfs::is_behind_limit_active(0.0f));
        EXPECT_FALSE(gsplat_lfs::is_behind_limit_active(-0.0f));
        const auto nan_eval = gsplat_lfs::eval_behind_surface(
            2.5f, 0.05f, qnan, 0.01f, true, 0.1f, 0.1f, 0.1f, 0.9f, 0.9f, 0.9f);
        EXPECT_FALSE(nan_eval.is_deep);
        EXPECT_FALSE(nan_eval.is_shallow_discordant);
        EXPECT_FLOAT_EQ(nan_eval.opac_weight, 0.0f);

        // Boundary checks for T_cur <= 0.20, dist_sq <= 0.10 spared, and mid-ramp (0.10 < dist_sq < 0.15).
        const auto open_t_25 = gsplat_lfs::eval_behind_surface(
            2.025f, 0.25f, -2.012f, 0.01f, true, 0.20f, 0.20f, 0.20f, 0.85f, 0.85f, 0.85f);
        EXPECT_FALSE(open_t_25.is_shallow_discordant);
        EXPECT_FLOAT_EQ(open_t_25.opac_weight, 0.0f);

        // dist_sq = 3 * 0.16^2 = 0.0768 < 0.10 -> spared.
        const auto sub_thresh_col = gsplat_lfs::eval_behind_surface(
            2.025f, 0.10f, -2.012f, 0.01f, true, 0.69f, 0.69f, 0.69f, 0.85f, 0.85f, 0.85f);
        EXPECT_FALSE(sub_thresh_col.is_shallow_discordant);
        EXPECT_FLOAT_EQ(sub_thresh_col.opac_weight, 0.0f);

        // dist_sq = 3 * 0.20^2 = 0.12 -> ramp = 0.20 < 0.50 -> gentle opac push without meta cutoff.
        const auto mid_ramp = gsplat_lfs::eval_behind_surface(
            2.025f, 0.10f, -2.012f, 0.01f, true, 0.65f, 0.65f, 0.65f, 0.85f, 0.85f, 0.85f);
        EXPECT_TRUE(mid_ramp.is_shallow_discordant);
        EXPECT_FALSE(mid_ramp.suppress_ghost_meta);
        EXPECT_NEAR(mid_ramp.opac_weight, 0.10f * 0.20f * 0.01f, 1e-6f);
    }

    constexpr int kW = 16;
    constexpr int kH = 16;
    constexpr float kShC0 = 0.28209479177387814f;
    auto sh0_for = [&](const float rgb) { return (rgb - 0.5f) / kShC0; };
    Camera cam(
        Tensor::eye(3, Device::CPU),
        Tensor::zeros({3}, Device::CPU),
        32.0f, 32.0f, 8.0f, 8.0f,
        Tensor{}, Tensor{},
        geosun::splat::core::CameraModelType::PINHOLE,
        "shallow_planar_seal.png",
        {}, {}, kW, kH, 0, 0);

    Tensor bg = Tensor::zeros({3}, Device::CUDA);
    const Tensor zero_img = Tensor::zeros({3, kH, kW}, Device::CUDA);
    const Tensor zero_alpha = Tensor::zeros({kH, kW}, Device::CUDA);
    const Tensor zero_depth = Tensor::zeros({kH, kW}, Device::CUDA);
    const Tensor zero_depth_sq = Tensor::zeros({kH, kW}, Device::CUDA);
    const Tensor grad_normal = Tensor::full({3, kH, kW}, 0.05f, Device::CUDA, DataType::Float32);
    const Tensor err_map = Tensor::full({kH, kW}, 0.5f, Device::CUDA, DataType::Float32);
    const Tensor edge_map = Tensor::full({kH, kW}, 0.5f, Device::CUDA, DataType::Float32);
    const Tensor bk_lim_neg = Tensor::full({kH, kW}, -2.012f, Device::CUDA, DataType::Float32);
    const Tensor bk_lim_off = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
    const Tensor bk_wt = Tensor::full({kH, kW}, 0.02f, Device::CUDA, DataType::Float32);

    struct CaseRes {
        std::vector<float> op_pix, op_splat, op_micro;
        std::vector<float> pk_pix, pk_splat, pk_micro;
        std::vector<float> ed_pix, ed_splat, ed_micro;
        std::vector<float> dw_pix, dw_splat, dw_micro;
    };

    auto run_case = [&](const float front_raw_op, const float back_rgb, const Tensor& lim_tensor) -> CaseRes {
        const float f_sh = sh0_for(0.85f);
        const float b_sh = sh0_for(back_rgb);
        SplatData splats(
            0,
            Tensor::from_vector({0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 2.025f}, {2, 3}, Device::CUDA),
            Tensor::from_vector({f_sh, f_sh, f_sh, b_sh, b_sh, b_sh}, {2, 1, 3}, Device::CUDA),
            Tensor::empty({2, 0, 3}, Device::CUDA),
            Tensor::from_vector({0.5f, 0.5f, -3.5f, -2.0f, -2.0f, -3.5f}, {2, 3}, Device::CUDA),
            Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {2, 4}, Device::CUDA),
            Tensor::from_vector({front_raw_op, 1.5f}, {2, 1}, Device::CUDA),
            1.0f);
        splats._densification_info = Tensor::zeros({2, 2}, Device::CUDA, DataType::Float32);
        AdamOptimizer opt(splats, AdamConfig{});
        opt.allocate_gradients();
        opt.zero_grad(0);

        auto fwd = gsplat_rasterize_forward(
            cam, splats, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
        EXPECT_TRUE(fwd.has_value()) << fwd.error();
        const auto& ctx = fwd->second;

        gsplat_lfs::RenderGradPlanes gp{
            zero_img.ptr<float>(), zero_depth.ptr<float>(),
            grad_normal.ptr<float>(), zero_depth_sq.ptr<float>()};
        gsplat_lfs::ExtraDepthBwd ed{};
        ed.behind_surface_limit = lim_tensor.ptr<float>();
        ed.behind_surface_weight = bk_wt.ptr<float>();
        ed.value_only_depth_channel = true;
        ed.value_only_normal_grad = true;
        ed.value_only_median_alpha = true;

        Tensor cv_loss = Tensor::zeros({1}, Device::CUDA, DataType::Float32);
        gsplat_lfs::ColorVarianceRender cv{};
        cv.render_colors = ctx.render_colors_ptr;
        cv.loss_out = cv_loss.ptr<float>();
        cv.weight = 1e-6f; // tiny weight so cv supplies pixel C_pix without dominating v_opac

        auto run_raw = [&](const bool use_splat) {
            Tensor v_means = Tensor::zeros({2, 3}, Device::CUDA);
            Tensor v_quats = Tensor::zeros({2, 4}, Device::CUDA);
            Tensor v_scales = Tensor::zeros({2, 3}, Device::CUDA);
            Tensor v_colors = Tensor::zeros({2, ctx.channels}, Device::CUDA);
            Tensor v_opac = Tensor::zeros({2}, Device::CUDA);
            Tensor dens_w = Tensor::zeros({2}, Device::CUDA);
            Tensor dens_e = Tensor::zeros({2}, Device::CUDA);
            Tensor edge = Tensor::zeros({2}, Device::CUDA);
            Tensor peak = Tensor::zeros({2}, Device::CUDA);
            gsplat_lfs::ScreenFootprint fp{};
            if (use_splat) {
                fp.means2d = ctx.means2d_ptr;
                fp.conics = ctx.conics_ptr;
                fp.radii = ctx.radii_ptr;
                fp.tile_keys = ctx.sub_tile_masks ? ctx.isect_ids_ptr : nullptr;
                fp.tile_keys32 = ctx.sub_tile_masks ? ctx.isect_keys32_ptr : nullptr;
                fp.tile_order = ctx.tile_order_ptr;
                fp.tile_keys32_exact_4x8 = ctx.sub_tile_masks && ctx.tile_keys32_exact_4x8;
            }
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
                dens_w.ptr<float>(), dens_e.ptr<float>(), err_map.ptr<float>(),
                edge_map.data_ptr(), edge.ptr<float>(),
                ctx.stream, gsplat_lfs::TileRange{}, fp,
                cv, peak.ptr<float>(), gp, false, ed, ctx.vis_gids_ptr);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return std::tuple{
                v_opac.cpu().to_vector(), peak.cpu().to_vector(),
                edge.cpu().to_vector(), dens_w.cpu().to_vector()};
        };

        const auto [op_p, pk_p, ed_p, dw_p] = run_raw(false);
        const auto [op_s, pk_s, ed_s, dw_s] = run_raw(true);

        Tensor cv_loss_m = Tensor::zeros({1}, Device::CUDA, DataType::Float32);
        Tensor peak_m = Tensor::zeros({2}, Device::CUDA);
        Tensor edge_m = Tensor::zeros({2}, Device::CUDA);
        gsplat_rasterize_backward(
            fwd->second, zero_img, zero_alpha, splats, opt, err_map, edge_map, edge_m,
            zero_depth, grad_normal, 0.f, GsplatColorVarianceLoss{cv_loss_m, 1e-6f}, peak_m,
            zero_depth_sq, -1, Tensor{}, Tensor{}, Tensor{}, Tensor{}, true, lim_tensor, bk_wt);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto di_m = splats._densification_info.cpu().to_vector();
        return CaseRes{
            op_p, op_s, opt.get_grad(ParamType::Opacity).cpu().to_vector(),
            pk_p, pk_s, peak_m.cpu().to_vector(),
            ed_p, ed_s, edge_m.cpu().to_vector(),
            dw_p, dw_s, std::vector<float>{di_m[0], di_m[1]}};
    };

    // Case A: Opaque white front (sigmoid(1.735) ~= 0.85 -> T_cur ~= 0.15 <= 0.20), dark undercoat (0.20) at z=2.025m.
    // Must kill back splat (positive v_opac, dead blend_peak, zero edge/dens) with ZERO front bk_buf boost.
    const auto dark_occ_off = run_case(1.735f, 0.20f, bk_lim_off);
    const auto dark_occ_on = run_case(1.735f, 0.20f, bk_lim_neg);
    EXPECT_NEAR(dark_occ_on.op_pix[0], dark_occ_off.op_pix[0], 1e-5f);
    EXPECT_NEAR(dark_occ_on.op_splat[0], dark_occ_on.op_pix[0], 1e-5f);
    EXPECT_NEAR(dark_occ_on.op_micro[0], dark_occ_on.op_pix[0], 1e-5f);
    EXPECT_GT(dark_occ_on.op_pix[1] - dark_occ_off.op_pix[1], 1e-3f);
    EXPECT_NEAR(dark_occ_on.op_splat[1], dark_occ_on.op_pix[1], 1e-5f);
    EXPECT_NEAR(dark_occ_on.op_micro[1], dark_occ_on.op_pix[1], 1e-5f);
    EXPECT_NEAR(dark_occ_on.pk_pix[1], gsplat_lfs::kBehindDeadBlendPeak, 1e-7f);
    EXPECT_NEAR(dark_occ_on.pk_splat[1], gsplat_lfs::kBehindDeadBlendPeak, 1e-7f);
    EXPECT_NEAR(dark_occ_on.pk_micro[1], gsplat_lfs::kBehindDeadBlendPeak, 1e-7f);
    EXPECT_FLOAT_EQ(dark_occ_on.ed_pix[1], 0.0f);
    EXPECT_FLOAT_EQ(dark_occ_on.ed_splat[1], 0.0f);
    EXPECT_FLOAT_EQ(dark_occ_on.ed_micro[1], 0.0f);
    EXPECT_FLOAT_EQ(dark_occ_on.dw_pix[1], 0.0f);
    EXPECT_FLOAT_EQ(dark_occ_on.dw_splat[1], 0.0f);
    EXPECT_FLOAT_EQ(dark_occ_on.dw_micro[1], 0.0f);

    // Case B: Same opaque white front (T_cur ~= 0.15), color-consistent white sealing splat (0.85) at z=2.025m.
    // Must be completely spared across all 3 backward kernels.
    const auto white_occ_off = run_case(1.735f, 0.85f, bk_lim_off);
    const auto white_occ_on = run_case(1.735f, 0.85f, bk_lim_neg);
    EXPECT_NEAR(white_occ_on.op_pix[1], white_occ_off.op_pix[1], 1e-5f);
    EXPECT_NEAR(white_occ_on.op_splat[1], white_occ_off.op_splat[1], 1e-5f);
    EXPECT_NEAR(white_occ_on.op_micro[1], white_occ_off.op_micro[1], 1e-5f);
    EXPECT_GT(white_occ_on.pk_pix[1], 0.05f);
    EXPECT_NEAR(white_occ_on.pk_splat[1], white_occ_on.pk_pix[1], 1e-5f);
    EXPECT_NEAR(white_occ_on.pk_micro[1], white_occ_on.pk_pix[1], 1e-5f);
    EXPECT_GT(white_occ_on.ed_pix[1], 0.05f);
    EXPECT_GT(white_occ_on.dw_pix[1], 0.05f);

    // Case C: Semi-transparent front (sigmoid(0.0) = 0.50 -> T_cur = 0.50 > 0.20), dark real surface (0.20) at z=2.025m.
    // Must be spared by occlusion guard so a stray translucent front splat cannot kill the real wall behind it.
    const auto dark_open_off = run_case(0.0f, 0.20f, bk_lim_off);
    const auto dark_open_on = run_case(0.0f, 0.20f, bk_lim_neg);
    EXPECT_NEAR(dark_open_on.op_pix[1], dark_open_off.op_pix[1], 1e-5f);
    EXPECT_NEAR(dark_open_on.op_splat[1], dark_open_off.op_splat[1], 1e-5f);
    EXPECT_NEAR(dark_open_on.op_micro[1], dark_open_off.op_micro[1], 1e-5f);
    EXPECT_GT(dark_open_on.pk_pix[1], 0.1f);
    EXPECT_NEAR(dark_open_on.pk_splat[1], dark_open_on.pk_pix[1], 1e-5f);
    EXPECT_NEAR(dark_open_on.pk_micro[1], dark_open_on.pk_pix[1], 1e-5f);
}

TEST(Phase1PhotometricTest, MrnfTrailingStateV2RoundTrip) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr size_t kN = 8;
    auto make_splats = []() {
        std::vector<float> pos(kN * 3, 0.0f);
        std::vector<float> sh0(kN * 3, 0.5f);
        std::vector<float> scales(kN * 3, -3.0f);
        std::vector<float> rots(kN * 4, 0.0f);
        std::vector<float> opac(kN, 1.0f);
        for (size_t i = 0; i < kN; ++i) {
            pos[i * 3] = static_cast<float>(i);
            rots[i * 4] = 1.0f;
        }
        return SplatData(
            0,
            Tensor::from_vector(pos, {kN, 3}, Device::CUDA),
            Tensor::from_vector(sh0, {kN, 1, 3}, Device::CUDA),
            Tensor::empty({kN, 0, 3}, Device::CUDA),
            Tensor::from_vector(scales, {kN, 3}, Device::CUDA),
            Tensor::from_vector(rots, {kN, 4}, Device::CUDA),
            Tensor::from_vector(opac, {kN, 1}, Device::CUDA),
            1.0f);
    };

    auto opt_params = param::OptimizationParameters::mrnf_defaults();
    opt_params.max_cap = 16;
    opt_params.iterations = 1000;

    auto splats1 = make_splats();
    MRNF mrnf1(splats1);
    mrnf1.initialize(opt_params);
    auto step_peak = mrnf1.blend_peak_scratch(10);
    ASSERT_TRUE(step_peak.is_valid());
    step_peak.copy_(Tensor::from_vector({0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f}, {kN}, Device::CUDA));
    RenderOutput ro{};
    mrnf1.post_backward(10, ro);

    std::stringstream ss;
    mrnf1.serialize_trailing_state(ss);
    const std::string bytes = ss.str();
    ASSERT_GE(bytes.size(), sizeof(uint32_t));
    uint32_t version = 0;
    std::memcpy(&version, bytes.data(), sizeof(uint32_t));
    EXPECT_EQ(version, 2u);

    auto splats2 = make_splats();
    MRNF mrnf2(splats2);
    mrnf2.initialize(opt_params);
    std::istringstream in(bytes);
    EXPECT_NO_THROW(mrnf2.deserialize_trailing_state(in));
    EXPECT_EQ(in.peek(), std::char_traits<char>::eof());
}
