/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "lfs/kernels/camera_veiling_glare.cuh"
#include "training/checkpoint.hpp"
#include "training/components/bilateral_grid.hpp"
#include "training/components/camera_veiling_glare.hpp"
#include "training/dataset.hpp"
#include "training/kernels/densification_kernels.hpp"
#include "training/kernels/depth_loss.hpp"
#include "training/rasterization/gsplat/Ops.h"
#include "training/strategies/mrnf.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <vector>

TEST(Phase1PhotometricTest, BilateralGridDepthGuidanceAndRgbOnlyBackward) {
    using namespace lfs::core;
    using namespace lfs::training;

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
    using namespace lfs::core;
    using namespace lfs::training;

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
    using namespace lfs::core;
    using namespace lfs::training;

    // 8 corridor cameras along x=0..7m, plus 2 cameras on opposite sides of a blocking wall at x=21m.
    std::vector<std::shared_ptr<Camera>> cams;
    auto add_cam = [&](const float x, const float y, const float z, const int uid) {
        auto t = Tensor::from_vector({-x, -y, -z}, {3}, Device::CPU);
        cams.push_back(std::make_shared<Camera>(
            Tensor::eye(3, Device::CPU),
            t,
            100.0f, 100.0f, 50.0f, 50.0f,
            Tensor{}, Tensor{},
            lfs::core::CameraModelType::PINHOLE,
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
    using namespace lfs::core;
    using namespace lfs::training;

    std::vector<std::shared_ptr<Camera>> cams;
    auto add_cam = [&](const float x, const float y, const float z, const int uid) {
        auto t = Tensor::from_vector({-x, -y, -z}, {3}, Device::CPU);
        cams.push_back(std::make_shared<Camera>(
            Tensor::eye(3, Device::CPU),
            t,
            100.0f, 100.0f, 50.0f, 50.0f,
            Tensor{}, Tensor{},
            lfs::core::CameraModelType::PINHOLE,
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
    using namespace lfs::core;
    using namespace lfs::training;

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
    using namespace lfs::core;
    using namespace lfs::training;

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
    using namespace lfs::core;
    using namespace lfs::training::kernels;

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
    using namespace lfs::core;
    using namespace lfs::training;
    using namespace lfs::training::kernels;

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
    using namespace lfs::core;
    using namespace lfs::training;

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
    using namespace lfs::core;
    using namespace lfs::training::kernels;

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
    using namespace lfs::core;
    using namespace lfs::training::kernels;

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
    using namespace lfs::core;
    using namespace lfs::training::kernels;

    constexpr size_t N = 4;
    constexpr float kLimit = 0.30f;

    const std::vector<float> scales_h = {
        std::log(0.40f), std::log(0.35f), std::log(0.001f), // 0: flat 2D pancake, share=1.00
        std::log(0.40f), std::log(0.02f), std::log(0.010f), // 1: 1D needle, share=0.50
        std::log(0.05f), std::log(0.05f), std::log(0.010f), // 2: normal splat, share=0.25
        std::log(0.40f), std::log(0.35f), std::log(0.001f), // 3: frozen pancake, share=1.00
    };
    const std::vector<float> shares_h = {1.00f, 0.50f, 0.25f, 1.00f};
    const auto frozen_h = Tensor::from_vector(std::vector<bool>{false, false, false, true}, {N}, Device::CUDA);

    Tensor log_scales = Tensor::from_vector(scales_h, {N, 3}, Device::CUDA);
    Tensor shares = Tensor::from_vector(shares_h, {N}, Device::CUDA);

    launch_clip_log_scale_by_screen_share(
        log_scales.ptr<float>(), shares.ptr<float>(),
        frozen_h.ptr<bool>(), N, kLimit, N);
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

    // [3] Frozen pancake: scales untouched.
    EXPECT_NEAR(std::exp(ls[3 * 3 + 0]), 0.40f, 1e-4f);
    EXPECT_NEAR(std::exp(ls[3 * 3 + 1]), 0.35f, 1e-4f);
    EXPECT_NEAR(std::exp(ls[3 * 3 + 2]), 0.001f, 1e-6f);
}

TEST(Phase1PhotometricTest, FreeSpaceMacroAirGapAndWideFloaterCarvingGate) {
    using namespace lfs::core;
    using namespace lfs::training::kernels;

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

TEST(Phase1PhotometricTest, CheckpointRoundTripPreservesCameraLightGridAndVeilingGlare) {
    using namespace lfs::core;
    using namespace lfs::training;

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
        &img_grid_src, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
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
        &img_grid_dst, nullptr, nullptr, {}, "mem_ckpt", nullptr,
        nullptr, nullptr, nullptr, nullptr, &cam_light_dst, &glare_dst);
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
        &img_grid_dst, nullptr, nullptr, {}, "legacy_ckpt", nullptr,
        nullptr, nullptr, nullptr, nullptr, &cam_light_dst, &glare_dst);
    ASSERT_TRUE(loaded_legacy.has_value()) << loaded_legacy.error();
    EXPECT_EQ(*loaded_legacy, 100);
    EXPECT_LT(cam_light_dst.max_abs_channel_mean_deviation(), 1e-6f);
    const Tensor glare_reset = glare_dst.grid().cpu().contiguous();
    for (size_t i = 0; i < glare_reset.numel(); ++i) {
        EXPECT_FLOAT_EQ(glare_reset.ptr<float>()[i], 0.0f);
    }
    EXPECT_EQ(glare_dst.cam_steps(), (std::vector<int>{0, 0}));
}
