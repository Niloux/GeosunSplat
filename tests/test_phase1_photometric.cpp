/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "training/kernels/camera_veiling_glare.cuh"
#include "training/checkpoint.hpp"
#include "training/components/background_sh.hpp"
#include "training/components/bilateral_grid.hpp"
#include "training/components/camera_veiling_glare.hpp"
#include "training/components/corner_wedges.hpp"
#include "training/components/ppisp.hpp"
#include "training/dataset.hpp"
#include "training/kernels/densification_kernels.hpp"
#include "training/kernels/depth_distortion_loss.hpp"
#include "training/kernels/depth_loss.hpp"
#include "training/kernels/grad_alpha.hpp"
#include "training/kernels/mask_preprocess.hpp"
#include "training/kernels/mrnf_kernels.hpp"
#include "training/kernels/normal_loss.hpp"
#include "training/kernels/ssim.cuh"
#include "training/optimizer/adam_optimizer.hpp"
#include "training/rasterization/gsplat/GeometryFeatures.h"
#include "training/rasterization/gsplat/Ops.h"
#include "training/rasterization/gsplat_rasterizer.hpp"
#include "training/screen_share.cuh"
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

    const Tensor prune = mrnf.build_prune_mask().cpu().contiguous();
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

    const Tensor prune = mrnf.build_prune_mask().cpu().contiguous();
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

    // Row 0 is a 5 cm-thick disk (a_z = 0.147m < 0.5m) of radius 1.18m at d = 0.5m:
    // exact anisotropic half-angle is ~68 deg -> share ~0.673 (isotropic sphere falsely saturated to 1.0).
    EXPECT_GT(p[0], 0.60f);
    EXPECT_GT(f[0], 0.60f);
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
    std::string v6_bytes = out.str();
    ASSERT_GT(v6_bytes.size(), 8u);

    // Current v6 round-trips cleanly via both deserialize and skip_serialized.
    {
        std::istringstream in(v6_bytes, std::ios::binary);
        SplatData loaded;
        EXPECT_NO_THROW(loaded.deserialize(in));
        EXPECT_EQ(loaded.size(), 1);
    }
    {
        std::istringstream in(v6_bytes, std::ios::binary);
        EXPECT_NO_THROW(SplatData::skip_serialized(in));
        EXPECT_EQ(static_cast<size_t>(in.tellg()), v6_bytes.size());
    }

    // Retired legacy versions (v3, v4, v5) are rejected cleanly by both deserialize and skip_serialized.
    for (const uint32_t legacy_ver : {3u, 4u, 5u}) {
        std::string legacy_bytes = v6_bytes;
        std::memcpy(legacy_bytes.data() + sizeof(uint32_t), &legacy_ver, sizeof(legacy_ver));
        {
            std::istringstream in(legacy_bytes, std::ios::binary);
            SplatData loaded;
            try {
                loaded.deserialize(in);
                FAIL() << "Expected deserialize to reject legacy v" << legacy_ver << " SplatData";
            } catch (const std::runtime_error& e) {
                EXPECT_NE(std::string(e.what()).find("Unsupported SplatData version"), std::string::npos) << e.what();
            }
        }
        {
            std::istringstream in(legacy_bytes, std::ios::binary);
            try {
                SplatData::skip_serialized(in);
                FAIL() << "Expected skip_serialized to reject legacy v" << legacy_ver << " SplatData";
            } catch (const std::runtime_error& e) {
                EXPECT_NE(std::string(e.what()).find("Unsupported SplatData version"), std::string::npos) << e.what();
            }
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

TEST(Phase1PhotometricTest, NormalLossPenalizesOpposingTiltedBladesWithoutVectorCancellation) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;

    constexpr int kW = 16;
    constexpr int kH = 16;
    constexpr size_t kN = static_cast<size_t>(kW) * kH;
    constexpr size_t kIdx = 8 * kW + 8;

    std::vector<float> tgt_h(3 * kN, 0.0f);
    for (size_t i = 0; i < kN; ++i) {
        tgt_h[2 * kN + i] = -1.0f; // target wall normal = (0, 0, -1)
    }
    const Tensor target = Tensor::from_vector(tgt_h, {3, kH, kW}, Device::CUDA);
    Tensor grad_n = Tensor::zeros({3, kH, kW}, Device::CUDA, DataType::Float32);
    Tensor loss_out = Tensor::zeros({1}, Device::CUDA, DataType::Float32);
    Tensor partials = Tensor::empty({normal_loss_partial_count(kN)}, Device::CUDA, DataType::Float32);

    auto run_na = [&](const std::vector<float>& n_h, const float alpha_val) {
        const Tensor n_t = Tensor::from_vector(n_h, {3, kH, kW}, Device::CUDA);
        const Tensor a_t = Tensor::full({kH, kW}, alpha_val, Device::CUDA, DataType::Float32);
        launch_normal_loss(
            n_t.ptr<float>(), a_t.ptr<float>(), target.ptr<float>(),
            grad_n.ptr<float>(), loss_out.ptr<float>(), partials.ptr<float>(),
            kW, kH, 1.0f);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto gn = grad_n.cpu().to_vector();
        return std::tuple{
            loss_out.cpu().to_vector()[0],
            gn[kIdx], gn[kN + kIdx], gn[2 * kN + kIdx]};
    };

    // 1) Two opposing +/-60 deg Venetian-blind blades: 0.5*(0,+sin60,-cos60) + 0.5*(0,-sin60,-cos60)
    //    sums to N = (0, 0, -0.5) at alpha = 1.0. Renormalizing by ||N|| hides this completely.
    {
        std::vector<float> n_cancel(3 * kN, 0.0f);
        for (size_t i = 0; i < kN; ++i) {
            n_cancel[2 * kN + i] = -0.5f;
        }
        const auto [l0, gnx, gny, gnz] = run_na(n_cancel, 1.0f);
        EXPECT_GT(l0, 0.25f) << "opposing +/-60 deg blades must not cancel to zero loss";
        // Minimizing loss must push N.z more negative -> dL/d(N.z) > 0.
        EXPECT_GT(gnz * static_cast<float>(kN), 0.5f) << "missing restoring gradient along target normal";
        EXPECT_NEAR(gnx, 0.0f, 1.0e-7f);
        EXPECT_NEAR(gny, 0.0f, 1.0e-7f);

        // Finite-difference check along z and x.
        constexpr float kEps = 1.0e-3f;
        auto n_pz = n_cancel;
        auto n_mz = n_cancel;
        auto n_px = n_cancel;
        auto n_mx = n_cancel;
        for (size_t i = 0; i < kN; ++i) {
            n_pz[2 * kN + i] += kEps;
            n_mz[2 * kN + i] -= kEps;
            n_px[i] += kEps;
            n_mx[i] -= kEps;
        }
        const float fd_z = (std::get<0>(run_na(n_pz, 1.0f)) - std::get<0>(run_na(n_mz, 1.0f))) /
                           (2.0f * kEps * static_cast<float>(kN));
        const float fd_x = (std::get<0>(run_na(n_px, 1.0f)) - std::get<0>(run_na(n_mx, 1.0f))) /
                           (2.0f * kEps * static_cast<float>(kN));
        EXPECT_NEAR(gnz, fd_z, std::max(1.0e-5f, 1.0e-3f * std::fabs(fd_z)));
        EXPECT_NEAR(gnx, fd_x, 1.0e-5f);
    }

    // 2) Severe cancellation (+/-86 deg): N = (0, 0, -0.07) < 0.1 must still receive strong restoring pull.
    {
        std::vector<float> n_severe(3 * kN, 0.0f);
        for (size_t i = 0; i < kN; ++i) {
            n_severe[2 * kN + i] = -0.07f;
        }
        const auto [l0, gnx, gny, gnz] = run_na(n_severe, 1.0f);
        EXPECT_GT(l0, 0.60f);
        EXPECT_GT(gnz * static_cast<float>(kN), 0.70f);
    }

    // 3) Coherent semi-transparent edge pixel: alpha = 0.5, N = 0.5 * (0, 0, -1) -> zero loss and gradient.
    {
        std::vector<float> n_edge(3 * kN, 0.0f);
        for (size_t i = 0; i < kN; ++i) {
            n_edge[2 * kN + i] = -0.5f;
        }
        const auto [l0, gnx, gny, gnz] = run_na(n_edge, 0.5f);
        EXPECT_NEAR(l0, 0.0f, 1.0e-6f);
        EXPECT_NEAR(gnx, 0.0f, 1.0e-7f);
        EXPECT_NEAR(gny, 0.0f, 1.0e-7f);
        EXPECT_NEAR(gnz, 0.0f, 1.0e-7f);
    }
}

TEST(Phase1PhotometricTest, NormalFlatnessVjpIsIsotropicMatchesFiniteDifferenceAndExemptsCreases) {
    using namespace geosun::splat::core;

    constexpr uint32_t kN = 14u;
    constexpr float kW = 0.02f;
    constexpr float kTinyW = 1.0e-20f;
    constexpr double kNoiseFloor = 0.08;
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float th40 = 40.0f * 3.14159265f / 180.0f;
    const float th70 = 70.0f * 3.14159265f / 180.0f;
    const float th4 = 4.0f * 3.14159265f / 180.0f;
    const float th10 = 10.0f * 3.14159265f / 180.0f;
    const float th35 = 35.0f * 3.14159265f / 180.0f;

    // 0: Horizontal shelf on planar wall: s=(9mm along X, 0.34mm along Y, 3.5mm sticking out along Z).
    // 1: 40-deg tilted disk on planar wall: s=(9mm, 9mm, 0.3mm), exact zero in-plane scale shrink, pure rotation torque.
    // 2: 70-deg tilted ellipsoid: s=(9mm, 4.5mm, 0.3mm), proves monotone rotation torque even at large tilt (no L1 flip).
    // 3: Isotropic sphere s=(5mm, 5mm, 5mm) at arbitrary orientation: exact zero rotation torque (SO(3)-equivariant), per-axis FD.
    // 4: Aligned flat wall surfel within 4-deg normal-map noise: exact zero grad on all scales and quats.
    // 5: Equal 90-deg dihedral crease (50% (0,0,-1) + 50% (1,0,0), c_g = cos 45 = 0.7071): surfel on Plane 1 -> exact zero!
    // 6: Asymmetric 90-deg crease (75% (0,0,-1) + 25% (1,0,0)): surfel on majority Plane 1 -> exact zero!
    // 7: Resolution-invariant tiny W = 1e-20 horizontal shelf: must produce exact scaled Z shrink (not zeroed by abs cutoff).
    // 8: Degenerate zero quaternion with active nprior: must emit exact 0 (zero NaN poisoning).
    // 9: NaN log-scale component with active nprior: must emit exact 0 (zero NaN poisoning).
    // 10: Unequal 3-axis tilted thick ellipsoid s=(10mm, 5mm, 2mm) with all u_k != 0, d_k > 0 -> multi-axis q_ray + q_proj FD.
    // 11: Aligned slightly-thick wall s=(10mm, 10mm, 0.85mm) where q_proj <= r_floor^2 < q_ray -> wrote_gR==false, Z shrink active.
    // 12: Sub-micron 33:1 flat surfel straddling raw_scale < -14: (-12.5, -12.5, -16.0) tilted 10 deg -> exact zero scale grad.
    // 13: Giant outdoor 20:1 aligned flat surfel straddling raw_scale > +4: (5.0, 5.0, 2.0) -> exact zero scale & quat grad.
    const std::vector<float> means_h(kN * 3u, 0.0f);
    const std::vector<float> scales_h = {
        std::log(0.0090f), std::log(0.00034f), std::log(0.0035f),
        std::log(0.0090f), std::log(0.0090f), std::log(0.0003f),
        std::log(0.0090f), std::log(0.0045f), std::log(0.0003f),
        std::log(0.0050f), std::log(0.0050f), std::log(0.0050f),
        std::log(0.0100f), std::log(0.0080f), std::log(0.0002f),
        std::log(0.0100f), std::log(0.0100f), std::log(0.0002f),
        std::log(0.0100f), std::log(0.0100f), std::log(0.0002f),
        std::log(0.0090f), std::log(0.00034f), std::log(0.0035f),
        std::log(0.0090f), std::log(0.00034f), std::log(0.0035f),
        kNan, std::log(0.0090f), std::log(0.0035f),
        std::log(0.0100f), std::log(0.0050f), std::log(0.0020f),
        std::log(0.0100f), std::log(0.0100f), std::log(0.00085f),
        -12.5f, -12.5f, -16.0f,
        5.0f, 5.0f, 2.0f,
    };
    const std::vector<float> quats_h = {
        1.0f, 0.0f, 0.0f, 0.0f,
        std::cos(0.5f * th40), std::sin(0.5f * th40), 0.0f, 0.0f,
        std::cos(0.5f * th70), std::sin(0.5f * th70), 0.0f, 0.0f,
        std::cos(0.5f * th35), std::sin(0.5f * th35) * 0.57735027f,
        std::sin(0.5f * th35) * 0.57735027f, std::sin(0.5f * th35) * 0.57735027f,
        std::cos(0.5f * th4), std::sin(0.5f * th4), 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        0.82f, 0.34f, -0.41f, 0.21f,
        1.0f, 0.0f, 0.0f, 0.0f,
        std::cos(0.5f * th10), std::sin(0.5f * th10), 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
    };
    const std::vector<float> viewmat_h = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f,
    };
    const std::vector<float> nprior_h = {
        0.0f, 0.0f, -kW, kW,
        0.0f, 0.0f, -kW, kW,
        0.0f, 0.0f, -kW, kW,
        0.0f, 0.0f, -kW, kW,
        0.0f, 0.0f, -kW, kW,
        0.50f * kW, 0.0f, -0.50f * kW, kW,
        0.25f * kW, 0.0f, -0.75f * kW, kW,
        0.0f, 0.0f, -kTinyW, kTinyW,
        0.0f, 0.0f, -kW, kW,
        0.0f, 0.0f, -kW, kW,
        0.0f, 0.0f, -kW, kW,
        0.0f, 0.0f, -kW, kW,
        0.0f, 0.0f, -kW, kW,
        0.0f, 0.0f, -kW, kW,
    };

    const Tensor means = Tensor::from_vector(means_h, {kN, 3}, Device::CUDA);
    const Tensor scales = Tensor::from_vector(scales_h, {kN, 3}, Device::CUDA);
    const Tensor quats = Tensor::from_vector(quats_h, {kN, 4}, Device::CUDA);
    const Tensor viewmat = Tensor::from_vector(viewmat_h, {4, 4}, Device::CUDA);
    const Tensor nprior = Tensor::from_vector(nprior_h, {kN, 4}, Device::CUDA);
    Tensor v_means = Tensor::zeros({kN, 3}, Device::CUDA);
    Tensor v_scales = Tensor::zeros({kN, 3}, Device::CUDA);
    Tensor v_quats = Tensor::zeros({kN, 4}, Device::CUDA);

    gsplat_lfs::geometry_features_bwd(
        means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(), viewmat.ptr<float>(),
        nullptr, v_means.ptr<float>(), v_quats.ptr<float>(),
        kN, 1u, 8u, ::CameraModelType::PINHOLE, nullptr, nullptr,
        v_scales.ptr<float>(), nprior.ptr<float>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto vs = v_scales.cpu().to_vector();
    const auto vq = v_quats.cpu().to_vector();

    // Exact double-precision scalar energies matching accumulate_normal_flatness_vjp (s_max detached):
    //   eval_rot_energy: projection slab variance q_proj (drives gR)
    //   eval_scale_energy: ray-intersection thickness q_ray (drives g_log_scale)
    auto eval_rot_energy = [&](const double ls0, const double ls1, const double ls2,
                               const double qw, const double qx, const double qy, const double qz,
                               const double s_max_ref, const double W_val) {
        const double inv_n = 1.0 / std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
        const double w = qw * inv_n, x = qx * inv_n, y = qy * inv_n, z = qz * inv_n;
        // t_w = (0, 0, -1) -> u_k = -R[2][k] (3rd row of R)
        const double u[3] = {
            -(2.0 * (x * z - w * y)),
            -(2.0 * (y * z + w * x)),
            -(1.0 - 2.0 * (x * x + y * y)),
        };
        const double r_floor2 = kNoiseFloor * kNoiseFloor;
        const double r_axis2 = 0.25 * r_floor2;
        const double s[3] = {std::exp(ls0), std::exp(ls1), std::exp(ls2)};
        double q = 0.0;
        for (int k = 0; k < 3; ++k) {
            const double sh = s[k] / s_max_ref;
            const double dk = std::max(0.0, sh * sh - r_axis2);
            q += dk * u[k] * u[k];
        }
        if (q <= r_floor2) return 0.0;
        const double ell = 0.5 * std::log(q / r_floor2);
        return 0.5 * W_val * ell * ell;
    };
    auto eval_scale_energy = [&](const double ls0, const double ls1, const double ls2,
                                 const double qw, const double qx, const double qy, const double qz,
                                 const double s_max_ref, const double W_val) {
        const double inv_n = 1.0 / std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
        const double w = qw * inv_n, x = qx * inv_n, y = qy * inv_n, z = qz * inv_n;
        const double u[3] = {
            -(2.0 * (x * z - w * y)),
            -(2.0 * (y * z + w * x)),
            -(1.0 - 2.0 * (x * x + y * y)),
        };
        const double r_floor2 = kNoiseFloor * kNoiseFloor;
        const double r_axis2 = 0.25 * r_floor2;
        const double s[3] = {std::exp(ls0), std::exp(ls1), std::exp(ls2)};
        double p = 0.0;
        for (int k = 0; k < 3; ++k) {
            const double sh = s[k] / s_max_ref;
            p += (u[k] * u[k]) / std::max(sh * sh, r_axis2);
        }
        const double q_ray = 1.0 / p;
        if (q_ray <= r_floor2) return 0.0;
        const double ell = 0.5 * std::log(q_ray / r_floor2);
        return 0.5 * W_val * ell * ell;
    };

    // Row 0 (horizontal shelf): shrinks ONLY protruding Z; orthogonal X & Y stroke axes are exact zero.
    EXPECT_FLOAT_EQ(vs[0 * 3 + 0], 0.0f);
    EXPECT_FLOAT_EQ(vs[0 * 3 + 1], 0.0f);
    EXPECT_GT(vs[0 * 3 + 2], 1.0e-3f);
    {
        constexpr double kEps = 1.0e-5;
        const double fd_z = (eval_scale_energy(scales_h[0], scales_h[1], double(scales_h[2]) + kEps,
                                               1, 0, 0, 0, 0.0090, kW) -
                             eval_scale_energy(scales_h[0], scales_h[1], double(scales_h[2]) - kEps,
                                               1, 0, 0, 0, 0.0090, kW)) /
                            (2.0 * kEps);
        EXPECT_NEAR(vs[0 * 3 + 2], float(fd_z), std::max(1.0e-6f, 1.0e-3f * std::fabs(float(fd_z))));
    }

    // Row 1 (40-deg tilted flat disk): already-flat surfel must NOT shrink in-plane axes (exact zero scale grad),
    // while rotation torque still drives tilt cleanly toward 0.
    EXPECT_FLOAT_EQ(vs[1 * 3 + 0], 0.0f);
    EXPECT_FLOAT_EQ(vs[1 * 3 + 1], 0.0f);
    EXPECT_FLOAT_EQ(vs[1 * 3 + 2], 0.0f);

    // Row 1 (40-deg tilted disk) & Row 2 (70-deg tilted ellipsoid):
    // thin Z axis (0.3mm < 0.36mm) receives exact zero scale grad, all grads match FD, and torque reduces tilt (> 0).
    for (int row : {1, 2}) {
        EXPECT_FLOAT_EQ(vs[row * 3 + 2], 0.0f) << "row " << row;
        EXPECT_GT(vq[row * 4 + 1], 1.0e-3f) << "row " << row << " must rotate tilt toward 0";
        constexpr double kEps = 1.0e-5;
        const double ls0 = scales_h[row * 3 + 0], ls1 = scales_h[row * 3 + 1], ls2 = scales_h[row * 3 + 2];
        const double qw = quats_h[row * 4 + 0], qx = quats_h[row * 4 + 1],
                     qy = quats_h[row * 4 + 2], qz = quats_h[row * 4 + 3];
        for (int a = 0; a < 3; ++a) {
            double p[3] = {ls0, ls1, ls2}, m[3] = {ls0, ls1, ls2};
            p[a] += kEps;
            m[a] -= kEps;
            const double fd = (eval_scale_energy(p[0], p[1], p[2], qw, qx, qy, qz, 0.0090, kW) -
                               eval_scale_energy(m[0], m[1], m[2], qw, qx, qy, qz, 0.0090, kW)) /
                              (2.0 * kEps);
            EXPECT_NEAR(vs[row * 3 + a], float(fd), std::max(1.0e-6f, 1.0e-3f * std::fabs(float(fd))))
                << "row " << row << " scale " << a;
        }
        for (int a = 0; a < 4; ++a) {
            double p[4] = {qw, qx, qy, qz}, m[4] = {qw, qx, qy, qz};
            p[a] += kEps;
            m[a] -= kEps;
            const double fd = (eval_rot_energy(ls0, ls1, ls2, p[0], p[1], p[2], p[3], 0.0090, kW) -
                               eval_rot_energy(ls0, ls1, ls2, m[0], m[1], m[2], m[3], 0.0090, kW)) /
                              (2.0 * kEps);
            EXPECT_NEAR(vq[row * 4 + a], float(fd), std::max(1.0e-6f, 1.0e-3f * std::fabs(float(fd))))
                << "row " << row << " quat " << a;
        }
    }

    // Row 3 (isotropic sphere): exact zero rotation torque (SO(3)-invariant), per-axis FD scale shrink.
    for (int a = 0; a < 4; ++a) {
        EXPECT_NEAR(vq[3 * 4 + a], 0.0f, 1.0e-6f) << "sphere quat " << a;
    }
    EXPECT_GT(vs[3 * 3 + 0] + vs[3 * 3 + 1] + vs[3 * 3 + 2], 1.0e-3f);
    {
        constexpr double kEps = 1.0e-5;
        const double ls0 = scales_h[3 * 3 + 0], ls1 = scales_h[3 * 3 + 1], ls2 = scales_h[3 * 3 + 2];
        const double qw = quats_h[3 * 4 + 0], qx = quats_h[3 * 4 + 1],
                     qy = quats_h[3 * 4 + 2], qz = quats_h[3 * 4 + 3];
        for (int a = 0; a < 3; ++a) {
            double p[3] = {ls0, ls1, ls2}, m[3] = {ls0, ls1, ls2};
            p[a] += kEps;
            m[a] -= kEps;
            const double fd = (eval_scale_energy(p[0], p[1], p[2], qw, qx, qy, qz, 0.0050, kW) -
                               eval_scale_energy(m[0], m[1], m[2], qw, qx, qy, qz, 0.0050, kW)) /
                              (2.0 * kEps);
            EXPECT_NEAR(vs[3 * 3 + a], float(fd), std::max(1.0e-6f, 1.0e-3f * std::fabs(float(fd))))
                << "sphere scale " << a;
        }
    }

    // Rows 4..6 (4-deg noise wall, equal 90-deg crease, asymmetric 90-deg crease): exact zero grad!
    for (uint32_t r = 4u; r <= 6u; ++r) {
        for (int a = 0; a < 3; ++a) {
            EXPECT_FLOAT_EQ(vs[r * 3 + a], 0.0f) << "row " << r << " scale " << a;
        }
        for (int a = 0; a < 4; ++a) {
            EXPECT_FLOAT_EQ(vq[r * 4 + a], 0.0f) << "row " << r << " quat " << a;
        }
    }

    // Row 7 (tiny W = 1e-20 high-res shelf): exact linear scaling of Row 0 (no premature cutoff).
    EXPECT_FLOAT_EQ(vs[7 * 3 + 0], 0.0f);
    EXPECT_FLOAT_EQ(vs[7 * 3 + 1], 0.0f);
    const float expected_tiny = vs[0 * 3 + 2] * (kTinyW / kW);
    EXPECT_GT(vs[7 * 3 + 2], 0.0f);
    EXPECT_NEAR(vs[7 * 3 + 2], expected_tiny, 1.0e-3f * expected_tiny);

    // Rows 8..9 (zero quat, NaN log-scale): exact finite zero (no NaN poisoning).
    for (uint32_t r = 8u; r <= 9u; ++r) {
        for (int a = 0; a < 3; ++a) {
            EXPECT_TRUE(std::isfinite(vs[r * 3 + a])) << "row " << r << " scale " << a;
            EXPECT_FLOAT_EQ(vs[r * 3 + a], 0.0f) << "row " << r << " scale " << a;
        }
        for (int a = 0; a < 4; ++a) {
            EXPECT_TRUE(std::isfinite(vq[r * 4 + a])) << "row " << r << " quat " << a;
            EXPECT_FLOAT_EQ(vq[r * 4 + a], 0.0f) << "row " << r << " quat " << a;
        }
    }

    // Row 10 (unequal 3-axis tilted thick ellipsoid): all 3 axes active in q_ray & q_proj -> full FD check.
    {
        constexpr double kEps = 1.0e-5;
        const double ls0 = scales_h[10 * 3 + 0], ls1 = scales_h[10 * 3 + 1], ls2 = scales_h[10 * 3 + 2];
        const double qw = quats_h[10 * 4 + 0], qx = quats_h[10 * 4 + 1],
                     qy = quats_h[10 * 4 + 2], qz = quats_h[10 * 4 + 3];
        for (int a = 0; a < 3; ++a) {
            EXPECT_GT(vs[10 * 3 + a], 1.0e-5f) << "row 10 scale " << a << " must be active";
            double p[3] = {ls0, ls1, ls2}, m[3] = {ls0, ls1, ls2};
            p[a] += kEps;
            m[a] -= kEps;
            const double fd = (eval_scale_energy(p[0], p[1], p[2], qw, qx, qy, qz, 0.0100, kW) -
                               eval_scale_energy(m[0], m[1], m[2], qw, qx, qy, qz, 0.0100, kW)) /
                              (2.0 * kEps);
            EXPECT_NEAR(vs[10 * 3 + a], float(fd), std::max(1.0e-6f, 1.0e-3f * std::fabs(float(fd))))
                << "row 10 scale " << a;
        }
        for (int a = 0; a < 4; ++a) {
            double p[4] = {qw, qx, qy, qz}, m[4] = {qw, qx, qy, qz};
            p[a] += kEps;
            m[a] -= kEps;
            const double fd = (eval_rot_energy(ls0, ls1, ls2, p[0], p[1], p[2], p[3], 0.0100, kW) -
                               eval_rot_energy(ls0, ls1, ls2, m[0], m[1], m[2], m[3], 0.0100, kW)) /
                              (2.0 * kEps);
            EXPECT_NEAR(vq[10 * 4 + a], float(fd), std::max(1.0e-6f, 1.0e-3f * std::fabs(float(fd))))
                << "row 10 quat " << a;
        }
    }

    // Row 11 (aligned 0.85mm / 10mm slightly-thick wall): q_proj <= r_floor^2 < q_ray -> wrote_gR == false,
    // exact zero quat grad, and Z scale shrink must still be written back and match FD.
    EXPECT_FLOAT_EQ(vs[11 * 3 + 0], 0.0f);
    EXPECT_FLOAT_EQ(vs[11 * 3 + 1], 0.0f);
    EXPECT_GT(vs[11 * 3 + 2], 1.0e-4f);
    for (int a = 0; a < 4; ++a) {
        EXPECT_FLOAT_EQ(vq[11 * 4 + a], 0.0f) << "row 11 quat " << a;
    }
    {
        constexpr double kEps = 1.0e-5;
        const double fd_z = (eval_scale_energy(scales_h[11 * 3 + 0], scales_h[11 * 3 + 1],
                                               double(scales_h[11 * 3 + 2]) + kEps,
                                               1, 0, 0, 0, 0.0100, kW) -
                             eval_scale_energy(scales_h[11 * 3 + 0], scales_h[11 * 3 + 1],
                                               double(scales_h[11 * 3 + 2]) - kEps,
                                               1, 0, 0, 0, 0.0100, kW)) /
                            (2.0 * kEps);
        EXPECT_NEAR(vs[11 * 3 + 2], float(fd_z), std::max(1.0e-6f, 1.0e-3f * std::fabs(float(fd_z))));
    }

    // Row 12 (sub-micron flat surfel straddling -14) & Row 13 (giant outdoor flat surfel straddling +4):
    // log-space ratio invariance guarantees exact zero false scale shrink across extreme world scales.
    for (int a = 0; a < 3; ++a) {
        EXPECT_FLOAT_EQ(vs[12 * 3 + a], 0.0f) << "row 12 scale " << a;
        EXPECT_FLOAT_EQ(vs[13 * 3 + a], 0.0f) << "row 13 scale " << a;
    }
    EXPECT_GT(vq[12 * 4 + 1], 1.0e-3f) << "row 12 10-deg tilt must still emit rotation torque";
    for (int a = 0; a < 4; ++a) {
        EXPECT_FLOAT_EQ(vq[13 * 4 + a], 0.0f) << "row 13 quat " << a;
    }
}

TEST(Phase1PhotometricTest, UnifiedNormalPriorBackwardParityAcrossMicroSplatPixelAndMasks) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;
    using namespace geosun::splat::training::kernels;

    constexpr int kW = 64;
    constexpr int kH = 64;
    constexpr size_t kPix = static_cast<size_t>(kW) * kH;
    constexpr size_t kN = 6;
    const float th40 = 40.0f * 3.14159265f / 180.0f;

    Camera cam(
        Tensor::eye(3, Device::CPU),
        Tensor::zeros({3}, Device::CPU),
        60.0f, 60.0f, 32.0f, 32.0f,
        Tensor{}, Tensor{},
        geosun::splat::core::CameraModelType::PINHOLE,
        "unified_norm_prior_test",
        std::filesystem::path{}, std::filesystem::path{},
        kW, kH, 0);

    // 6 well-separated splats at Z = 2.0m (plus splat 1 occluded directly behind splat 0 along the same ray at Z = 2.2m):
    //   0: Front horizontal shelf at (-0.45, -0.45, 2.0) on planar Solid wall -> strong Z-scale shrink.
    //   1: Smaller horizontal shelf at (-0.495, -0.495, 2.2) directly behind splat 0's opaque core -> occluded (T << 1).
    //   2: Flat wall surfel at (+0.45, -0.45, 2.0) straddling 90-deg normal corner seam (x == 45) -> zero flatness grad.
    //   3: Horizontal shelf at (-0.45, +0.45, 2.0) inside Transition (192) mask band -> zero flatness grad.
    //   4: 40-deg tilted flat surfel at (+0.28, +0.28, 2.0) on Solid wall -> pure rotation, exact zero scale grad.
    //   5: Aligned slightly-thick wall at (+0.72, +0.72, 2.0) (s_hat_z = 0.085) -> wrote_gR == false, Z-scale shrink active.
    const std::vector<float> means_h = {
        -0.450f, -0.450f, 2.00f,
        -0.495f, -0.495f, 2.20f,
         0.450f, -0.450f, 2.00f,
        -0.450f,  0.450f, 2.00f,
         0.280f,  0.280f, 2.00f,
         0.720f,  0.720f, 2.00f,
    };
    const std::vector<float> scales_h = {
        std::log(0.12f), std::log(0.08f), std::log(0.06f),
        std::log(0.04f), std::log(0.015f), std::log(0.025f),
        std::log(0.10f), std::log(0.10f), std::log(0.002f),
        std::log(0.10f), std::log(0.04f), std::log(0.06f),
        std::log(0.05f), std::log(0.05f), std::log(0.0015f),
        std::log(0.05f), std::log(0.05f), std::log(0.00425f),
    };
    const std::vector<float> quats_h = {
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        std::cos(0.5f * th40), std::sin(0.5f * th40), 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
    };
    const std::vector<float> opacs_h = {6.0f, 4.0f, 4.0f, 4.0f, 4.0f, 4.0f}; // sigmoid(6) = 0.9975 (opaque front core)

    SplatData splats(
        0,
        Tensor::from_vector(means_h, {kN, 3}, Device::CUDA),
        Tensor::zeros({kN, 1, 3}, Device::CUDA),
        Tensor::empty({kN, 0, 3}, Device::CUDA),
        Tensor::from_vector(scales_h, {kN, 3}, Device::CUDA),
        Tensor::from_vector(quats_h, {kN, 4}, Device::CUDA),
        Tensor::from_vector(opacs_h, {kN, 1}, Device::CUDA),
        1.0f);

    Tensor bg = Tensor::zeros({3}, Device::CUDA);
    auto fwd = gsplat_rasterize_forward(
        cam, splats, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
    ASSERT_TRUE(fwd.has_value());
    const auto& out = fwd->first;
    const auto& ctx = fwd->second;

    // Target normal: (0, 0, -1) everywhere except right of splat 2's center (x >= 46, y < 32) -> (1, 0, 0) 90-deg corner.
    std::vector<float> tgt_h(3 * kPix, 0.0f);
    std::vector<uint8_t> mask_h(kPix, 255u);
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            const size_t p = static_cast<size_t>(y) * kW + x;
            if (y < 32 && x >= 46) {
                tgt_h[p] = 1.0f;
            } else {
                tgt_h[2 * kPix + p] = -1.0f;
            }
            if (y >= 32 && x < 32) {
                mask_h[p] = 192u; // Transition band over splat 3
            }
        }
    }
    const Tensor tgt = Tensor::from_vector(tgt_h, {3, kH, kW}, Device::CUDA);
    Tensor mask_cpu = Tensor::empty({kH, kW}, Device::CPU, DataType::UInt8);
    std::memcpy(mask_cpu.ptr<uint8_t>(), mask_h.data(), mask_h.size());
    const Tensor mask_t = mask_cpu.cuda();

    Tensor grad_normal = Tensor::zeros({3, kH, kW}, Device::CUDA);
    Tensor normal_prior = Tensor::zeros({3, kH, kW}, Device::CUDA);
    Tensor loss_out = Tensor::zeros({1}, Device::CUDA);
    Tensor partials = Tensor::empty({normal_loss_partial_count(kPix)}, Device::CUDA);
    launch_normal_loss(
        out.normal.ptr<float>(),
        out.alpha.ptr<float>(),
        tgt.ptr<float>(),
        grad_normal.ptr<float>(),
        loss_out.ptr<float>(),
        partials.ptr<float>(),
        kW, kH, 0.05f, nullptr, nullptr, nullptr,
        mask_t.ptr<uint8_t>(), nullptr, true,
        normal_prior.ptr<float>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    // Verify normal_prior_out is strictly zero in Transition band (y >= 32, x < 32) and non-zero on Solid splat 0.
    const auto np_h = normal_prior.cpu().to_vector();
    for (int y = 32; y < kH; ++y) {
        for (int x = 0; x < 32; ++x) {
            const size_t p = static_cast<size_t>(y) * kW + x;
            EXPECT_FLOAT_EQ(np_h[p], 0.0f);
            EXPECT_FLOAT_EQ(np_h[kPix + p], 0.0f);
            EXPECT_FLOAT_EQ(np_h[2 * kPix + p], 0.0f);
        }
    }

    // Run 3 backward engines with ONLY normal_prior + grad_normal (zero RGB/depth/alpha grads, value_only_normal_grad=true):
    //   1) Production gsplat_rasterize_backward (bwd_micro_kernel + AoS scatter)
    //   2) Raw bwd_splat_kernel (non-AoS) + geometry_features_bwd
    //   3) Raw per-pixel bwd_kernel + geometry_features_bwd
    Tensor zero_img = Tensor::zeros({3, kH, kW}, Device::CUDA);
    Tensor zero_alpha = Tensor::zeros({kH, kW}, Device::CUDA);
    Tensor zero_depth = Tensor::zeros({1, kH, kW}, Device::CUDA);
    Tensor zero_depth_sq = Tensor::zeros({1, kH, kW}, Device::CUDA);

    AdamOptimizer opt(splats, AdamConfig{});
    opt.allocate_gradients();
    opt.zero_grad(0);
    gsplat_rasterize_backward(
        ctx, zero_img, zero_alpha, splats, opt,
        Tensor{}, Tensor{}, Tensor{},
        zero_depth, grad_normal, 0.f, {}, Tensor{}, zero_depth_sq, -1,
        Tensor{}, Tensor{}, Tensor{}, Tensor{}, /*value_only_geometry_grad=*/true,
        nullptr, nullptr, normal_prior);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto vs_micro = opt.get_grad(ParamType::Scaling).cpu().to_vector();
    const auto vq_micro = opt.get_grad(ParamType::Rotation).cpu().to_vector();

    auto run_raw_bwd = [&](const bool use_splat) {
        const uint32_t active_n = ctx.vis_gids_ptr != nullptr ? ctx.nnz : ctx.N;
        Tensor v_means = Tensor::zeros({kN, 3}, Device::CUDA);
        Tensor v_quats = Tensor::zeros({kN, 4}, Device::CUDA);
        Tensor v_scales = Tensor::zeros({kN, 3}, Device::CUDA);
        Tensor v_colors = Tensor::zeros(
            {active_n, gsplat_lfs::splat_color_stride_for_channels(ctx.channels)}, Device::CUDA);
        Tensor v_opac = Tensor::zeros({kN}, Device::CUDA);
        Tensor splat_np = Tensor::zeros({active_n, 4}, Device::CUDA);

        gsplat_lfs::RenderGradPlanes gp{};
        gp.v_normal = grad_normal.ptr<float>();
        gp.normal_prior = normal_prior.ptr<float>();
        gp.splat_normal_prior = splat_np.ptr<float>();
        gsplat_lfs::ExtraDepthBwd ed{};
        ed.value_only_normal_grad = true;
        ed.value_only_median_alpha = true;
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
            nullptr, nullptr, nullptr, nullptr, nullptr,
            ctx.stream, gsplat_lfs::TileRange{}, fp,
            {}, nullptr, gp, false, ed, ctx.vis_gids_ptr);
        gsplat_lfs::geometry_features_bwd(
            ctx.means.ptr<float>(), ctx.quats.ptr<float>(), ctx.scales.ptr<float>(),
            ctx.viewmat_ptr, v_colors.ptr<float>(), v_means.ptr<float>(), v_quats.ptr<float>(),
            active_n, 1u, ctx.channels, ctx.camera_model, ctx.stream, ctx.vis_gids_ptr,
            v_scales.ptr<float>(), splat_np.ptr<float>());
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return std::make_pair(v_scales.cpu().to_vector(), v_quats.cpu().to_vector());
    };

    const auto [vs_pix, vq_pix] = run_raw_bwd(false);
    const auto [vs_splat, vq_splat] = run_raw_bwd(true);

    // 3-way exact parity across micro (AoS), splat (non-AoS), and per-pixel fallback kernels!
    for (size_t i = 0; i < kN * 3; ++i) {
        EXPECT_NEAR(vs_micro[i], vs_pix[i], 1.0e-5f) << "scale idx " << i;
        EXPECT_NEAR(vs_splat[i], vs_pix[i], 1.0e-5f) << "scale idx " << i;
    }
    for (size_t i = 0; i < kN * 4; ++i) {
        EXPECT_NEAR(vq_micro[i], vq_pix[i], 1.0e-5f) << "quat idx " << i;
        EXPECT_NEAR(vq_splat[i], vq_pix[i], 1.0e-5f) << "quat idx " << i;
    }

    // Splat 0 (front horizontal shelf): strong Z shrink, exact zero on orthogonal X/Y stroke axes.
    EXPECT_FLOAT_EQ(vs_micro[0 * 3 + 0], 0.0f);
    EXPECT_FLOAT_EQ(vs_micro[0 * 3 + 1], 0.0f);
    EXPECT_GT(vs_micro[0 * 3 + 2], 1.0e-3f);

    // Splat 1 (occluded behind opaque splat 0): transmittance naturally suppresses gradient (< 5% of front).
    EXPECT_LT(vs_micro[1 * 3 + 2], 0.05f * vs_micro[0 * 3 + 2]);

    // Splat 2 (flat surfel straddling 90-deg corner normal seam): coherence floor exempts it -> exact zero!
    EXPECT_FLOAT_EQ(vs_micro[2 * 3 + 0], 0.0f);
    EXPECT_FLOAT_EQ(vs_micro[2 * 3 + 1], 0.0f);
    EXPECT_FLOAT_EQ(vs_micro[2 * 3 + 2], 0.0f);

    // Splat 3 (inside Transition 192 mask band): normal_prior_out == 0 -> exact zero scale grad!
    EXPECT_FLOAT_EQ(vs_micro[3 * 3 + 0], 0.0f);
    EXPECT_FLOAT_EQ(vs_micro[3 * 3 + 1], 0.0f);
    EXPECT_FLOAT_EQ(vs_micro[3 * 3 + 2], 0.0f);

    // Splat 4 (40-deg tilted flat surfel on Solid wall): exact zero in-plane scale shrink, active rotation torque!
    EXPECT_FLOAT_EQ(vs_micro[4 * 3 + 0], 0.0f);
    EXPECT_FLOAT_EQ(vs_micro[4 * 3 + 1], 0.0f);
    EXPECT_FLOAT_EQ(vs_micro[4 * 3 + 2], 0.0f);
    EXPECT_GT(vq_micro[4 * 4 + 1], 1.0e-4f);

    // Splat 5 (aligned 0.085 slightly-thick wall): wrote_gR == false, Z-scale shrink must still be written back!
    EXPECT_FLOAT_EQ(vs_micro[5 * 3 + 0], 0.0f);
    EXPECT_FLOAT_EQ(vs_micro[5 * 3 + 1], 0.0f);
    EXPECT_GT(vs_micro[5 * 3 + 2], 1.0e-5f);
    for (int a = 0; a < 4; ++a) {
        EXPECT_NEAR(vq_micro[5 * 4 + a], 0.0f, 1.0e-6f) << "splat 5 quat " << a;
    }

    // 4) Batched non-AoS compact_vjp fallback with strict LIFO arena_hooks (available_bytes() == 0
    //    forces use_aos = false): verifies strict LIFO rewind order (nprior below compact_vjp) and parity!
    if (ctx.vis_gids_ptr != nullptr && ctx.visible_splats_ptr != nullptr && ctx.nnz > 0 && ctx.n_sort > 0) {
        constexpr size_t kArenaBytes = 4ULL * 1024u * 1024u;
        Tensor arena_backing = Tensor::empty({kArenaBytes}, Device::CUDA, DataType::UInt8);
        size_t arena_cursor = 0;
        bool lifo_ok = true;
        gsplat_lfs::IntersectArenaHooks strict_arena{
            .allocate = [&](const size_t bytes) -> char* {
                const size_t aligned = (bytes + 255u) & ~size_t(255u);
                EXPECT_LE(arena_cursor + aligned, kArenaBytes);
                char* const p = reinterpret_cast<char*>(arena_backing.ptr<uint8_t>()) + arena_cursor;
                arena_cursor += aligned;
                return p;
            },
            .mark = [&]() -> size_t { return arena_cursor; },
            .rewind = [&](const size_t m) {
                if (m > arena_cursor) {
                    lifo_ok = false;
                }
                EXPECT_LE(m, arena_cursor) << "Non-LIFO arena rewind";
                arena_cursor = m;
            },
            .retain_current = {},
            .reserve = [&](const size_t bytes) { EXPECT_LE(bytes, kArenaBytes); },
            .available_bytes = []() -> size_t { return 0u; }, // force non-AoS compact_vjp path
            .retain_outputs = false,
        };

        const uint32_t tile_w = (ctx.image_width + ctx.tile_size - 1u) / ctx.tile_size;
        const uint32_t tile_h = (ctx.image_height + ctx.tile_size - 1u) / ctx.tile_size;
        const std::vector<gsplat_lfs::TileBatch> fake_batches = {
            gsplat_lfs::TileBatch{
                .tiles = gsplat_lfs::TileRange{0u, tile_w * tile_h},
                .count = static_cast<uint32_t>(ctx.n_sort),
            },
        };
        Tensor v_means_b = Tensor::zeros({kN, 3}, Device::CUDA);
        Tensor v_quats_b = Tensor::zeros({kN, 4}, Device::CUDA);
        Tensor v_scales_b = Tensor::zeros({kN, 3}, Device::CUDA);
        Tensor v_opac_b = Tensor::zeros({kN}, Device::CUDA);
        Tensor v_sh0_b = Tensor::zeros({kN, 1, 3}, Device::CUDA);
        Tensor tpg_copy = Tensor::empty({ctx.nnz}, Device::CUDA, DataType::Int32);
        ASSERT_EQ(cudaMemcpy(tpg_copy.ptr<int32_t>(), ctx.tiles_per_gauss_ptr,
                             static_cast<size_t>(ctx.nnz) * sizeof(int32_t), cudaMemcpyDeviceToDevice),
                  cudaSuccess);
        gsplat_lfs::RenderGradPlanes gp_b{};
        gp_b.v_normal = grad_normal.ptr<float>();
        gp_b.normal_prior = normal_prior.ptr<float>();
        gsplat_lfs::ExtraDepthBwd ed_b{};
        ed_b.value_only_normal_grad = true;
        ed_b.value_only_median_alpha = true;

        gsplat_lfs::rasterize_from_world_with_sh_bwd(
            ctx.means.ptr<float>(), ctx.quats.ptr<float>(), ctx.scales.ptr<float>(),
            ctx.opacities.ptr<float>(), 0u, bg.ptr<float>(), nullptr, nullptr,
            ctx.N, 1u, ctx.image_width, ctx.image_height, ctx.tile_size,
            ctx.viewmat_ptr, nullptr, ctx.K_ptr, ctx.camera_model,
            ctx.eps2d, ctx.near_plane, ctx.far_plane, ctx.radius_clip, ctx.scaling_modifier,
            ctx.calc_compensations, static_cast<int>(ctx.render_mode),
            ::UnscentedTransformParameters{}, ctx.shutter_type,
            ctx.radial_ptr, ctx.tangential_ptr, ctx.thin_prism_ptr,
            ctx.render_alphas_ptr, ctx.last_ids_ptr, ctx.tile_offsets_ptr, ctx.flatten_ids_ptr,
            static_cast<uint32_t>(ctx.n_sort), ctx.colors_ptr, ctx.dirs_ptr,
            ctx.radii_ptr, ctx.means2d_ptr, ctx.depths_ptr, ctx.compensations_ptr, ctx.dilations_ptr,
            nullptr, zero_alpha.ptr<float>(),
            v_means_b.ptr<float>(), v_quats_b.ptr<float>(), v_scales_b.ptr<float>(),
            v_opac_b.ptr<float>(), v_sh0_b.ptr<float>(), nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr,
            ctx.stream, fake_batches, tpg_copy.ptr<int32_t>(), ctx.viewmat_ptr,
            ctx.conics_ptr, nullptr, nullptr, {}, nullptr, nullptr, ctx.unit_rays_ptr,
            gp_b, {}, nullptr, false, nullptr, ed_b,
            nullptr, 0u, nullptr, &strict_arena, ctx.vis_gids_ptr, ctx.nnz,
            nullptr, ctx.visible_splats_ptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_TRUE(lifo_ok);
        EXPECT_EQ(arena_cursor, 0u);
        const auto vs_batch = v_scales_b.cpu().to_vector();
        const auto vq_batch = v_quats_b.cpu().to_vector();
        for (size_t i = 0; i < kN * 3; ++i) {
            EXPECT_NEAR(vs_batch[i], vs_pix[i], 1.0e-5f) << "batched non-AoS scale idx " << i;
        }
        for (size_t i = 0; i < kN * 4; ++i) {
            EXPECT_NEAR(vq_batch[i], vq_pix[i], 1.0e-5f) << "batched non-AoS quat idx " << i;
        }
    }
}

TEST(Phase1PhotometricTest, CulledFrontScreenShareRespectsAnisotropicEllipsoidGeometry) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;

    constexpr size_t N = 4;
    constexpr float kLimit = 0.08f;
    const auto logit = [](const float p) { return std::log(p / (1.0f - p)); };

    // 0: Flat floor tile 21 cm directly in front of camera (s=(0.07,0.06,0.001)):
    //    64 sigma clear of camera along thin normal -> must NOT falsely saturate to 1.0 (true share ~0.44).
    // 1: Thin needle aligned along the viewing ray (s=(0.002,0.002,0.40), d=1.5m):
    //    tiny cross-section perpendicular to ray -> share must stay below limit (written as 0).
    // 2: True camera-swallowing fat sphere (s=(0.10,0.10,0.10), d=0.25m, 3.33*0.10 > 0.25):
    //    camera is physically inside ellipsoid -> must saturate to 1.0.
    // 3: Giant near-wall pancake (s=(0.102,0.090,0.0003), d=0.28m):
    //    real half-angle ~50 deg -> must exceed 0.40 (far above 0.08 limit), not saturate to 1.0.
    const std::vector<float> means_h = {
        0.0f, 0.0f, 0.21f,
        0.0f, 0.0f, 1.50f,
        0.0f, 0.0f, 0.25f,
        0.0f, 0.0f, 0.28f,
    };
    const std::vector<float> scales_h = {
        std::log(0.070f), std::log(0.060f), std::log(0.001f),
        std::log(0.002f), std::log(0.002f), std::log(0.400f),
        std::log(0.100f), std::log(0.100f), std::log(0.100f),
        std::log(0.102f), std::log(0.090f), std::log(0.0003f),
    };
    const std::vector<float> opacities_h = {
        logit(0.80f),
        logit(0.80f),
        logit(0.80f),
        logit(0.97f),
    };
    const std::vector<float> quats_h = {
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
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
    Tensor shares = Tensor::zeros({N}, Device::CUDA, DataType::Float32);

    launch_accumulate_culled_front_screen_share(
        means.ptr<float>(), scales.ptr<float>(), opacities.ptr<float>(), quats.ptr<float>(),
        viewmat.ptr<float>(), cam_pos.ptr<float>(), true, 1.0f, 1.0f, kLimit,
        shares.ptr<float>(), N);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto sh = shares.cpu().to_vector();
    EXPECT_GT(sh[0], 0.35f);
    EXPECT_LT(sh[0], 0.55f); // isotropic wrongly returns 1.0
    EXPECT_FLOAT_EQ(sh[1], 0.0f); // ray-aligned needle is below limit; isotropic wrongly returns ~0.58
    EXPECT_FLOAT_EQ(sh[2], 1.0f); // genuinely swallows camera
    EXPECT_GT(sh[3], 0.40f);
    EXPECT_LT(sh[3], 0.55f); // isotropic wrongly returns 1.0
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

TEST(Phase1PhotometricTest, PureFreeSpaceMapRequiresFullNeighborhoodAndUniformWeight) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;

    constexpr int kW = 48;
    constexpr int kH = 48;
    constexpr float kScale = 10.0f;
    constexpr float kShift = 0.0f;
    constexpr float kWeight = 0.05f;
    const float base_w = kWeight / static_cast<float>(kW * kH);

    std::vector<float> target(static_cast<size_t>(kW * kH), 0.60f); // 6.0m verified LAS everywhere
    // Single LAS hole pixel at (10, 38): 3x3 around it MUST emit 0 (no 5/9 sparse-normal recovery).
    target[static_cast<size_t>(38) * kW + 10] = 0.0f;
    // Closer surface at 1.0m around (36, 16) tests abs margin max(0.20m, 0.10*1.0m) = 0.20m -> 0.80m.
    for (int y = 14; y <= 18; ++y) {
        for (int x = 34; x <= 38; ++x) {
            target[static_cast<size_t>(y) * kW + x] = 0.10f;
        }
    }

    const Tensor d_target = Tensor::from_vector(target, {kH, kW}, Device::CUDA);
    Tensor lim_dev = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
    Tensor wt_dev = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);

    launch_build_free_space_map(
        d_target.ptr<float>(), kW, kH, kScale, kShift, kWeight,
        lim_dev.ptr<float>(), wt_dev.ptr<float>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto lim = lim_dev.cpu().to_vector();
    const auto wt = wt_dev.cpu().to_vector();

    // 6.0m interior (16, 16): positive limit = 6.0 - 0.6 = 5.40m, uniform 1x base_w.
    EXPECT_NEAR(lim[16 * kW + 16], 5.40f, 1e-4f);
    EXPECT_NEAR(wt[16 * kW + 16], base_w, base_w * 0.02f);

    // 1.0m interior (36, 16): abs margin 0.20m dominates 0.10*1.0m -> 0.80m.
    EXPECT_NEAR(lim[16 * kW + 36], 0.80f, 1e-4f);
    EXPECT_NEAR(wt[16 * kW + 36], base_w, base_w * 0.02f);

    // 3x3 around LAS hole (10, 38) emits 0; pixel 2 steps away (12, 38) is active.
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const size_t p = static_cast<size_t>(38 + dy) * kW + (10 + dx);
            EXPECT_FLOAT_EQ(lim[p], 0.0f);
            EXPECT_FLOAT_EQ(wt[p], 0.0f);
        }
    }
    EXPECT_NEAR(lim[38 * kW + 12], 5.40f, 1e-4f);
    EXPECT_NEAR(wt[38 * kW + 12], base_w, base_w * 0.02f);

    // Weighted path: a pixel_weight == 0 neighbor with valid LAS depth must suppress the 3x3
    // neighborhood around it, while interior weighted pixels scale weight linearly by pixel_weight.
    std::vector<float> pix_w(static_cast<size_t>(kW * kH), 1.0f);
    pix_w[static_cast<size_t>(24) * kW + 24] = 0.0f;
    pix_w[static_cast<size_t>(28) * kW + 28] = 0.5f;
    const Tensor d_pix_w = Tensor::from_vector(pix_w, {kH, kW}, Device::CUDA);
    launch_build_free_space_map(
        d_target.ptr<float>(), kW, kH, kScale, kShift, kWeight,
        lim_dev.ptr<float>(), wt_dev.ptr<float>(), nullptr, d_pix_w.ptr<float>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto lim_w = lim_dev.cpu().to_vector();
    const auto wt_w = wt_dev.cpu().to_vector();
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const size_t p = static_cast<size_t>(24 + dy) * kW + (24 + dx);
            EXPECT_FLOAT_EQ(lim_w[p], 0.0f) << "zero-weight neighbor must suppress 3x3 at dx=" << dx << ", dy=" << dy;
            EXPECT_FLOAT_EQ(wt_w[p], 0.0f);
        }
    }
    EXPECT_NEAR(lim_w[24 * kW + 26], 5.40f, 1e-4f);
    EXPECT_NEAR(wt_w[24 * kW + 26], base_w, base_w * 0.02f);
    EXPECT_NEAR(lim_w[28 * kW + 28], 5.40f, 1e-4f);
    EXPECT_NEAR(wt_w[28 * kW + 28], base_w * 0.5f, base_w * 0.02f);

    // Pure 1x helper contract checks (uniform weight for 0 < depth < fs_lim, 0 otherwise, NaN-safe).
    constexpr float kFsW = 1.0e-5f;
    EXPECT_FLOAT_EQ(gsplat_lfs::free_space_effective_weight(2.0f, 4.0f, kFsW), kFsW);
    EXPECT_FLOAT_EQ(gsplat_lfs::free_space_effective_weight(2.2f, 3.5f, kFsW), kFsW);
    EXPECT_FLOAT_EQ(gsplat_lfs::free_space_effective_weight(3.5f, 3.5f, kFsW), 0.0f);
    EXPECT_FLOAT_EQ(gsplat_lfs::free_space_effective_weight(4.0f, 3.5f, kFsW), 0.0f);
    EXPECT_FLOAT_EQ(gsplat_lfs::free_space_effective_weight(2.2f, -3.5f, kFsW), 0.0f);
    EXPECT_FLOAT_EQ(gsplat_lfs::free_space_effective_weight(2.2f, 0.0f, kFsW), 0.0f);
    EXPECT_FLOAT_EQ(gsplat_lfs::free_space_effective_weight(2.2f, -0.0f, kFsW), 0.0f);
    EXPECT_FLOAT_EQ(gsplat_lfs::free_space_effective_weight(2.2f, 3.5f, 0.0f), 0.0f);
    EXPECT_FLOAT_EQ(gsplat_lfs::free_space_effective_weight(2.2f, 3.5f, -kFsW), 0.0f);
    EXPECT_FLOAT_EQ(gsplat_lfs::free_space_effective_weight(2.2f, std::numeric_limits<float>::quiet_NaN(), kFsW), 0.0f);
    EXPECT_FLOAT_EQ(gsplat_lfs::free_space_effective_weight(std::numeric_limits<float>::quiet_NaN(), 3.5f, kFsW), 0.0f);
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

TEST(Phase1PhotometricTest, DensifyErrorPreservesSolidAlphaHoles) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;

    constexpr int kH = 1;
    constexpr int kW = 6;

    // Densification error map applies roi_weight without suppressing solid alpha-hole boost.
    const Tensor d_ssim = Tensor::from_vector({0.2f, 0.2f, 0.2f, 0.2f, 0.2f, 0.2f}, {1, kH, kW}, Device::CUDA);
    const std::vector<uint8_t> mask_u8 = {255, 255, 255, 255, 255, 0};
    Tensor d_mask = Tensor::empty({kH, kW}, Device::CUDA, DataType::UInt8);
    ASSERT_EQ(cudaMemcpy(d_mask.ptr<uint8_t>(), mask_u8.data(), mask_u8.size(), cudaMemcpyHostToDevice),
              cudaSuccess);
    const Tensor d_alpha = Tensor::from_vector({1.0f, 1.0f, 1.0f, 1.0f, 0.2f, 1.0f}, {kH, kW}, Device::CUDA);
    const Tensor d_roi = Tensor::from_vector({0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f}, {kH, kW}, Device::CUDA);
    Tensor d_err = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);

    DensifyErrorMapParams ep{};
    ep.ssim_map = d_ssim.ptr<float>();
    ep.ssim_channels = 1;
    ep.mask_u8 = d_mask.ptr<uint8_t>();
    ep.mask_segment_and_ignore = true;
    ep.alpha = d_alpha.ptr<float>();
    ep.solid_boost = 0.5f;
    ep.roi_weight = d_roi.ptr<float>();
    ep.error_out = d_err.ptr<float>();
    ep.H = kH;
    ep.W = kW;
    launch_build_densification_error_map(ep);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto err = d_err.cpu().to_vector();
    // Pixel 0 (alpha=1, no nearby hole): (1 - 0.2) * 0.5 = 0.40.
    EXPECT_NEAR(err[0], 0.40f, 1e-5f);
    // Pixel 3 (neighbor pixel 4 has hole 0.8 -> diffused 0.75*0.8*0.5=0.30): 0.5 * (0.8 + 0.30) = 0.55.
    EXPECT_NEAR(err[3], 0.55f, 1e-5f);
    // Pixel 4 (alpha=0.2 -> hole deficit=0.8): 0.5 * (0.8 + 0.5 * 0.8) = 0.60.
    EXPECT_NEAR(err[4], 0.60f, 1e-5f);
    EXPECT_FLOAT_EQ(err[5], 0.0f);
}

TEST(Phase1PhotometricTest, DistortionGuardedByNormalAndNeighborhoodLas) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;

    constexpr int kW = 32;
    constexpr int kH = 16;
    constexpr size_t kN = static_cast<size_t>(kW * kH);

    // Smooth opaque front surface at d=2.2m, alpha=0.96, zero prior_depth by default (simulating dark room LAS hole).
    std::vector<float> med(kN, 2.2f);
    std::vector<float> s1(kN, 0.96f * 2.5f);       // expected depth e=2.5m (mix of 2.2m front + 5.0m back)
    std::vector<float> s2(kN, 0.96f * (2.5f * 2.5f + 0.6f)); // nonzero variance
    std::vector<float> alpha(kN, 0.96f);
    std::vector<float> prior(kN, 0.0f);
    std::vector<float> r_norm(3 * kN, 0.0f);
    std::vector<float> t_norm(3 * kN, 0.0f);
    for (size_t i = 0; i < kN; ++i) {
        r_norm[2 * kN + i] = 0.96f; // alpha-premultiplied (0, 0, 1)
        t_norm[2 * kN + i] = 1.0f;  // target (0, 0, 1)
    }
    // 1) Region x in [12, 20): wrong rendered normal (1, 0, 0) vs target (0, 0, 1) -> cos = 0 < 0.75 (with prior_depth == 0!).
    for (int y = 0; y < kH; ++y) {
        for (int x = 12; x < 20; ++x) {
            const size_t i = static_cast<size_t>(y) * kW + x;
            r_norm[0 * kN + i] = 0.96f;
            r_norm[2 * kN + i] = 0.0f;
        }
    }
    // 2) Region x >= 24: target_normal jumps 90 deg to (1, 0, 0), rendered matches (1, 0, 0) -> crease at x=23/24.
    for (int y = 0; y < kH; ++y) {
        for (int x = 24; x < kW; ++x) {
            const size_t i = static_cast<size_t>(y) * kW + x;
            t_norm[0 * kN + i] = 1.0f;
            t_norm[2 * kN + i] = 0.0f;
            r_norm[0 * kN + i] = 0.96f;
            r_norm[2 * kN + i] = 0.0f;
        }
    }
    // 3) Single sparse LAS pixel at (5, 8) with d_las = 5.0m (front violation for (6, 8) whose center prior==0),
    //    single sparse foreground-outlier LAS pixel at (1, 13) with d_las = 0.80m << dm = 2.2m (must NOT corroborate (2, 13)),
    //    plus single sparse matching LAS pixels at (1, 1) and (27, 7) (d_las = 2.2m matching dm = 2.2m),
    //    leaving (2, 8) in a 0/9 LAS depth-uncertain hole.
    prior[8 * kW + 5] = 0.50f;   // scale=10 => d_las=5.0m > d_med=2.2m
    prior[13 * kW + 1] = 0.08f;  // scale=10 => d_las=0.8m < d_med=2.2m - front_tol (foreground outlier)
    prior[1 * kW + 1] = 0.22f;   // scale=10 => d_las=2.2m matches (2, 2)'s 3x3
    prior[7 * kW + 27] = 0.22f;  // scale=10 => d_las=2.2m matches (28, 8)'s 3x3

    const Tensor d_med = Tensor::from_vector(med, {kH, kW}, Device::CUDA);
    const Tensor d_s1 = Tensor::from_vector(s1, {kH, kW}, Device::CUDA);
    const Tensor d_s2 = Tensor::from_vector(s2, {kH, kW}, Device::CUDA);
    const Tensor d_alpha = Tensor::from_vector(alpha, {kH, kW}, Device::CUDA);
    const Tensor d_prior = Tensor::from_vector(prior, {kH, kW}, Device::CUDA);
    const Tensor d_rnorm = Tensor::from_vector(r_norm, {3, kH, kW}, Device::CUDA);
    const Tensor d_tnorm = Tensor::from_vector(t_norm, {3, kH, kW}, Device::CUDA);

    // Check depth_distortion guards:
    Tensor g_s1 = Tensor::zeros({kH, kW}, Device::CUDA);
    Tensor g_s2 = Tensor::zeros({kH, kW}, Device::CUDA);
    Tensor g_a = Tensor::zeros({kH, kW}, Device::CUDA);
    Tensor g_m = Tensor::zeros({kH, kW}, Device::CUDA);
    launch_depth_distortion_loss(
        d_s1.ptr<float>(), d_s2.ptr<float>(), d_alpha.ptr<float>(),
        g_s1.ptr<float>(), g_s2.ptr<float>(), g_a.ptr<float>(),
        kW, kH, 0.06f, nullptr, nullptr, d_med.ptr<float>(), g_m.ptr<float>(), 0.015f,
        d_prior.ptr<float>(), 10.0f, 0.0f, d_rnorm.ptr<float>(), d_tnorm.ptr<float>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto gs1_v = g_s1.cpu().to_vector();
    const auto gm_v = g_m.cpu().to_vector();
    // Smooth matched interior (2, 8) inside LAS hole: active!
    EXPECT_NE(gs1_v[8 * kW + 2], 0.0f);
    EXPECT_NE(gm_v[8 * kW + 2], 0.0f);
    // Verified LAS front violation at center (5, 8) AND 3x3 neighbor (6, 8) (center prior==0): MUST abstain!
    EXPECT_FLOAT_EQ(gs1_v[8 * kW + 5], 0.0f);
    EXPECT_FLOAT_EQ(gm_v[8 * kW + 5], 0.0f);
    EXPECT_FLOAT_EQ(gs1_v[8 * kW + 6], 0.0f);
    EXPECT_FLOAT_EQ(gm_v[8 * kW + 6], 0.0f);
    // Normal-discordant pixel (16, 8) (prior==0): MUST abstain!
    EXPECT_FLOAT_EQ(gs1_v[8 * kW + 16], 0.0f);
    EXPECT_FLOAT_EQ(gm_v[8 * kW + 16], 0.0f);
    // Normal-crease pixel (23, 8): MUST abstain!
    EXPECT_FLOAT_EQ(gs1_v[8 * kW + 23], 0.0f);
    EXPECT_FLOAT_EQ(gm_v[8 * kW + 23], 0.0f);

    // 4) Exercise HasRayGrid = true (off-axis pinhole ray_len = sqrt(1 + 1^2) = 1.4142 at x=16, y=0):
    //    Rendered z_med = 2.0m => ray distance dm_ray = 2.8284m.
    //    Prior value d_p = 3.0m:
    //      - If prior_is_ray_distance == true: d_las = 3.0m, dm_ray = 2.8284m < 3.0 - 0.06 = 2.94m -> front violation -> abstain!
    //      - If prior_is_ray_distance == false: d_las = 3.0 * 1.4142 = 4.2426m, dm_ray = 2.8284m << d_las -> front violation -> abstain!
    //    Prior value d_p = 2.80m:
    //      - If prior_is_ray_distance == true: d_las = 2.80m, dm_ray = 2.8284m >= d_las - tol -> consistent -> active!
    //      - If prior_is_ray_distance == false: d_las = 2.80 * 1.4142 = 3.96m, dm_ray = 2.8284m < d_las - tol -> front violation -> abstain!
    {
        // Off-axis pinhole pixel (16, 8) with realistic focal length fx=64, cx=-48:
        //   (16.5 - (-48)) / 64 = 1.0078 => ray_len ~= 1.420, while 3x3 ray_len span is only ~1.5% (smooth).
        const DepthRayGrid rg{64.0f, 64.0f, -48.0f, 8.0f};

        std::vector<float> med_rg(kN, 2.0f);
        std::vector<float> s1_rg(kN, 0.96f * 2.2f);
        std::vector<float> s2_rg(kN, 0.96f * (2.2f * 2.2f + 0.5f));
        std::vector<float> prior_rg(kN, 0.28f); // scale=10 => d_p = 2.80m
        std::vector<float> rn_rg(3 * kN, 0.0f), tn_rg(3 * kN, 0.0f);
        for (size_t i = 0; i < kN; ++i) {
            rn_rg[2 * kN + i] = 0.96f;
            tn_rg[2 * kN + i] = 1.0f;
        }
        const Tensor d_med_rg = Tensor::from_vector(med_rg, {kH, kW}, Device::CUDA);
        const Tensor d_s1_rg = Tensor::from_vector(s1_rg, {kH, kW}, Device::CUDA);
        const Tensor d_s2_rg = Tensor::from_vector(s2_rg, {kH, kW}, Device::CUDA);
        const Tensor d_prior_rg = Tensor::from_vector(prior_rg, {kH, kW}, Device::CUDA);
        const Tensor d_rn_rg = Tensor::from_vector(rn_rg, {3, kH, kW}, Device::CUDA);
        const Tensor d_tn_rg = Tensor::from_vector(tn_rg, {3, kH, kW}, Device::CUDA);

        const int px = 16, py = 8; // (px + 0.5 - cx) / fx = 1.03125 => ray_len ~= 1.4365
        const size_t pidx = static_cast<size_t>(py) * kW + px;

        auto run_rg = [&](const bool prior_is_ray) {
            Tensor gs1_rg = Tensor::zeros({kH, kW}, Device::CUDA);
            Tensor gs2_rg = Tensor::zeros({kH, kW}, Device::CUDA);
            Tensor ga_rg = Tensor::zeros({kH, kW}, Device::CUDA);
            Tensor gm_rg = Tensor::zeros({kH, kW}, Device::CUDA);
            launch_depth_distortion_loss(
                d_s1_rg.ptr<float>(), d_s2_rg.ptr<float>(), d_alpha.ptr<float>(),
                gs1_rg.ptr<float>(), gs2_rg.ptr<float>(), ga_rg.ptr<float>(),
                kW, kH, 0.06f, nullptr, nullptr, d_med_rg.ptr<float>(), gm_rg.ptr<float>(), 0.015f,
                d_prior_rg.ptr<float>(), 10.0f, 0.0f, d_rn_rg.ptr<float>(), d_tn_rg.ptr<float>(),
                &rg, prior_is_ray);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return gs1_rg.cpu().to_vector()[pidx];
        };

        // prior_is_ray == true: d_las = 2.80m, dm_ray = 2.0 * 1.420 = 2.84m >= d_las -> consistent (distortion active)!
        EXPECT_NE(run_rg(true), 0.0f);

        // prior_is_ray == false: d_las = 2.80 * 1.4365 = 4.02m, dm_ray = 2.87m < 4.02 - 0.06 -> front violation (abstains)!
        EXPECT_FLOAT_EQ(run_rg(false), 0.0f);

        // Also check simplified build_free_space_map under HasRayGrid = true (always positive z_lim):
        Tensor fs_lim_rg = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
        Tensor fs_wt_rg = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
        launch_build_free_space_map(
            d_prior_rg.ptr<float>(), kW, kH, 10.0f, 0.0f, 0.05f,
            fs_lim_rg.ptr<float>(), fs_wt_rg.ptr<float>(), nullptr, nullptr, &rg);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const float expected_z_lim = (2.80f - 0.28f) / rg.ray_length(px, py);
        EXPECT_NEAR(fs_lim_rg.cpu().to_vector()[pidx], expected_z_lim, 1e-4f);
    }
}

TEST(Phase1PhotometricTest, QuotientRuleNormalAlphaZeroSingleLayerBiasAndMultiLayerParity) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;
    using namespace geosun::splat::training::kernels;

    constexpr int kW = 16;
    constexpr int kH = 16;
    constexpr size_t kN = static_cast<size_t>(kW * kH);
    Camera cam(
        Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
        32.0f, 32.0f, 8.0f, 8.0f, Tensor{}, Tensor{},
        geosun::splat::core::CameraModelType::PINHOLE, "norm_alpha_test.png", {}, {}, kW, kH, 0, 0);

    Tensor bg = Tensor::zeros({3}, Device::CUDA);
    const Tensor zero_img = Tensor::zeros({3, kH, kW}, Device::CUDA);
    const Tensor zero_depth = Tensor::zeros({kH, kW}, Device::CUDA);
    const Tensor zero_depth_sq = Tensor::zeros({kH, kW}, Device::CUDA);
    // Target normal everywhere = (0, 0, -1) (facing the camera along -Z).
    std::vector<float> tnorm_h(3 * kN, 0.0f);
    for (size_t i = 0; i < kN; ++i) {
        tnorm_h[2 * kN + i] = -1.0f;
    }
    const Tensor tnorm = Tensor::from_vector(tnorm_h, {3, kH, kW}, Device::CUDA);

    // Helper: compute exact normal loss + quotient-rule (grad_normal, grad_alpha) and run pix/splat/micro backward.
    auto eval_normal_bwd = [&](SplatData& splats) {
        auto fwd = gsplat_rasterize_forward(cam, splats, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
        EXPECT_TRUE(fwd.has_value()) << fwd.error();
        const auto& out = fwd->first;
        const auto& ctx = fwd->second;

        Tensor r_norm = out.normal.contiguous();
        Tensor r_alpha = out.alpha.squeeze(0).contiguous();
        Tensor g_norm = Tensor::empty({3, kH, kW}, Device::CUDA);
        Tensor g_alpha = Tensor::empty({kH, kW}, Device::CUDA);
        Tensor n_prior = Tensor::empty({3, kH, kW}, Device::CUDA);
        Tensor loss_out = Tensor::zeros({1}, Device::CUDA);
        Tensor partials = Tensor::empty({normal_loss_partial_count(kN)}, Device::CUDA);
        launch_normal_loss(
            r_norm.ptr<float>(), r_alpha.ptr<float>(), tnorm.ptr<float>(),
            g_norm.ptr<float>(), loss_out.ptr<float>(), partials.ptr<float>(),
            kW, kH, 0.03f, nullptr, nullptr, nullptr, nullptr, nullptr, false,
            n_prior.ptr<float>(), g_alpha.ptr<float>());
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const float loss_val = loss_out.cpu().to_vector()[0];

        const size_t n_splats = splats.size();
        auto run_raw = [&](const bool use_splat) {
            Tensor v_means = Tensor::zeros({n_splats, 3}, Device::CUDA);
            Tensor v_quats = Tensor::zeros({n_splats, 4}, Device::CUDA);
            Tensor v_scales = Tensor::zeros({n_splats, 3}, Device::CUDA);
            Tensor v_colors = Tensor::zeros(
                {n_splats, gsplat_lfs::splat_color_stride_for_channels(ctx.channels)}, Device::CUDA);
            Tensor v_opac = Tensor::zeros({n_splats}, Device::CUDA);
            gsplat_lfs::RenderGradPlanes gp{
                zero_img.ptr<float>(), zero_depth.ptr<float>(),
                g_norm.ptr<float>(), zero_depth_sq.ptr<float>(), nullptr};
            gsplat_lfs::ExtraDepthBwd ed{};
            ed.value_only_depth_channel = true;
            ed.value_only_normal_grad = false; // paired with quotient-rule g_alpha
            ed.value_only_median_alpha = true;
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
                nullptr, g_alpha.ptr<float>(),
                v_means.ptr<float>(), v_quats.ptr<float>(), v_scales.ptr<float>(),
                v_colors.ptr<float>(), v_opac.ptr<float>(),
                nullptr, nullptr, nullptr, nullptr, nullptr,
                ctx.stream, gsplat_lfs::TileRange{}, fp,
                {}, nullptr, gp, false, ed, ctx.vis_gids_ptr);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return std::tuple{
                v_opac.cpu().to_vector(), v_means.cpu().to_vector(),
                v_quats.cpu().to_vector(), v_scales.cpu().to_vector()};
        };
        const auto [op_pix, m_pix, q_pix, s_pix] = run_raw(false);
        const auto [op_splat, m_splat, q_splat, s_splat] = run_raw(true);

        // End-to-end gsplat_rasterize_backward via bwd_micro_kernel + fused AoS scatter (proves AoS path executed!)
        // Pass non-empty zero free_space buffers so extra_depth.enabled() is true even when value_only_geom=false.
        const Tensor zero_fs = Tensor::zeros({kH, kW}, Device::CUDA);
        auto run_e2e = [&](const bool value_only_geom, const bool couple_norm_alpha, bool& out_fused_ran) {
            AdamOptimizer opt(splats, AdamConfig{});
            opt.allocate_gradients();
            opt.zero_grad(0);
            gsplat_lfs::FusedScatterPostBwd fused_probe{};
            fused_probe.mrnf_fold = true;
            out_fused_ran = false;
            gsplat_rasterize_backward(
                fwd->second, zero_img, g_alpha, splats, opt, {}, {}, {},
                zero_depth, g_norm, 0.f, {}, {}, zero_depth_sq, -1,
                Tensor{}, zero_fs, zero_fs, Tensor{}, value_only_geom,
                &fused_probe, &out_fused_ran, Tensor{}, couple_norm_alpha);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return std::tuple{
                opt.get_grad(ParamType::Opacity).cpu().to_vector(),
                opt.get_grad(ParamType::Means).cpu().to_vector(),
                opt.get_grad(ParamType::Rotation).cpu().to_vector(),
                opt.get_grad(ParamType::Scaling).cpu().to_vector()};
        };
        bool micro_ran = false;
        const auto [op_micro, m_micro, q_micro, s_micro] = run_e2e(true, true, micro_ran);
        EXPECT_TRUE(micro_ran) << "couple_normal_alpha=true must execute bwd_micro_kernel / CompactVjp AoS!";
        bool ref_fused_ran = true;
        const auto [op_ref, m_ref, q_ref, s_ref] = run_e2e(false, true, ref_fused_ran);
        EXPECT_FALSE(ref_fused_ran) << "value_only_geom=false reference must take per-pixel fallback";

        // Verify exact raw pix == splat and end-to-end ref(pix) == micro(AoS) across ALL 4 parameter gradients!
        for (size_t i = 0; i < op_pix.size(); ++i) {
            EXPECT_NEAR(op_splat[i], op_pix[i], 1e-5f);
            EXPECT_NEAR(op_micro[i], op_pix[i], 1e-5f);
            EXPECT_NEAR(op_micro[i], op_ref[i], 1e-5f);
        }
        for (size_t i = 0; i < m_pix.size(); ++i) {
            EXPECT_NEAR(m_splat[i], m_pix[i], 1e-5f);
            EXPECT_NEAR(m_micro[i], m_pix[i], 1e-5f);
            EXPECT_NEAR(m_micro[i], m_ref[i], 1e-5f);
        }
        for (size_t i = 0; i < q_pix.size(); ++i) {
            EXPECT_NEAR(q_splat[i], q_pix[i], 1e-5f);
            EXPECT_NEAR(q_micro[i], q_ref[i], 1e-5f);
        }
        for (size_t i = 0; i < s_pix.size(); ++i) {
            EXPECT_NEAR(s_splat[i], s_pix[i], 1e-5f);
            EXPECT_NEAR(s_micro[i], s_ref[i], 1e-5f);
        }
        return std::tuple{loss_val, op_pix, op_splat, op_micro, m_pix, m_splat, m_micro};
    };

    // Case A: Single-layer semi-transparent splat tilted 60 deg away from target normal.
    // MUST produce exact 0 opacity and position gradient (zero alpha-hole bias)!
    {
        // Rotate by 60 deg around Y (cos(30)=0.866, sin(30)=0.5) so shortest Z-axis points 60 deg off -Z.
        SplatData single(
            0,
            Tensor::from_vector({0.0f, 0.0f, 2.0f}, {1, 3}, Device::CUDA),
            Tensor::from_vector({0.0f, 0.0f, 0.0f}, {1, 1, 3}, Device::CUDA),
            Tensor::empty({1, 0, 3}, Device::CUDA),
            Tensor::from_vector({0.2f, 0.2f, -3.0f}, {1, 3}, Device::CUDA),
            Tensor::from_vector({0.8660254f, 0.0f, 0.5f, 0.0f}, {1, 4}, Device::CUDA),
            Tensor::from_vector({0.0f}, {1, 1}, Device::CUDA), // op=0.50
            1.0f);
        const auto [loss_v, op_p, op_s, op_m, m_p, m_s, m_m] = eval_normal_bwd(single);
        EXPECT_GT(loss_v, 1e-3f);
        EXPECT_NEAR(op_p[0], 0.0f, 1e-6f);
        EXPECT_NEAR(op_s[0], 0.0f, 1e-6f);
        EXPECT_NEAR(op_m[0], 0.0f, 1e-6f);
        for (int k = 0; k < 3; ++k) {
            EXPECT_NEAR(m_p[k], 0.0f, 1e-6f);
            EXPECT_NEAR(m_s[k], 0.0f, 1e-6f);
            EXPECT_NEAR(m_m[k], 0.0f, 1e-6f);
        }
    }

    // Case B: Two-layer overlap with IDENTICAL RGB:
    //   Splat 0 (front overhang at z=2.0m, op=0.50): tilted 60 deg away from target normal (wrong normal!).
    //   Splat 1 (back real wall at z=4.0m, op=0.80): aligned with target normal (0, 0, -1).
    // MUST push front opacity DOWN (> 0) and back opacity UP (< 0), matching pix == splat == micro on all params!
    {
        SplatData two(
            0,
            Tensor::from_vector({0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 4.0f}, {2, 3}, Device::CUDA),
            Tensor::from_vector({0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, {2, 1, 3}, Device::CUDA),
            Tensor::empty({2, 0, 3}, Device::CUDA),
            Tensor::from_vector({0.3f, 0.3f, -3.0f, 0.8f, 0.8f, -3.0f}, {2, 3}, Device::CUDA),
            Tensor::from_vector({0.8660254f, 0.0f, 0.5f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {2, 4}, Device::CUDA),
            Tensor::from_vector({0.0f, 1.3862944f}, {2, 1}, Device::CUDA),
            1.0f);
        const auto [loss_0, op_p, op_s, op_m, m_p, m_s, m_m] = eval_normal_bwd(two);
        EXPECT_GT(loss_0, 1e-3f);
        // Front wrong-normal floater gets positive opacity grad (suppresses opacity!), back right-normal wall gets negative grad!
        EXPECT_GT(op_p[0], 1e-4f);
        EXPECT_LT(op_p[1], -1e-4f);
        EXPECT_NEAR(op_s[0], op_p[0], 1e-5f);
        EXPECT_NEAR(op_m[0], op_p[0], 1e-5f);
        EXPECT_NEAR(op_s[1], op_p[1], 1e-5f);
        EXPECT_NEAR(op_m[1], op_p[1], 1e-5f);
        for (size_t k = 0; k < 6; ++k) {
            EXPECT_NEAR(m_s[k], m_p[k], 1e-5f);
            EXPECT_NEAR(m_m[k], m_p[k], 1e-5f);
        }
    }
}

TEST(Phase1PhotometricTest, UniformFreeSpaceHasNoWideBoostAndZeroOnNegativeLimit) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int kW = 16;
    constexpr int kH = 16;
    Camera cam(
        Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
        32.0f, 32.0f, 8.0f, 8.0f, Tensor{}, Tensor{},
        geosun::splat::core::CameraModelType::PINHOLE, "uniform_fs_parity.png", {}, {}, kW, kH, 0, 0);

    // Wide splat at z=2.0m (s_mid = 0.5m) with uniform 1x free_space:
    //   - fs_lim = +5.0m, fs_wt = 1e-4: exact 1x base weight (NO 10x wide-air boost!) matching across pix, splat, micro.
    //   - fs_lim = -5.0m / -0.0f: inactive (exact 0 opacity gradient; no signed dual-mode).
    //   - fs_lim = +1.5m: splat behind limit -> exact 0 opacity gradient.
    //   - fs_wt = 0.0f / -1e-4f: non-positive weight -> exact 0 opacity gradient.
    auto run_fs = [&](const float fs_lim_val, const float fs_wt_val = 1e-4f) {
        SplatData splats(
            0,
            Tensor::from_vector({0.0f, 0.0f, 2.0f}, {1, 3}, Device::CUDA),
            Tensor::from_vector({0.0f, 0.0f, 0.0f}, {1, 1, 3}, Device::CUDA),
            Tensor::empty({1, 0, 3}, Device::CUDA),
            Tensor::from_vector({-0.6931f, -0.6931f, -3.5f}, {1, 3}, Device::CUDA),
            Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA),
            Tensor::from_vector({1.5f}, {1, 1}, Device::CUDA),
            1.0f);
        Tensor bg = Tensor::zeros({3}, Device::CUDA);
        const Tensor zero_img = Tensor::zeros({3, kH, kW}, Device::CUDA);
        const Tensor zero_alpha = Tensor::zeros({kH, kW}, Device::CUDA);
        const Tensor zero_depth = Tensor::zeros({kH, kW}, Device::CUDA);
        const Tensor zero_depth_sq = Tensor::zeros({kH, kW}, Device::CUDA);
        const Tensor zero_normal = Tensor::zeros({3, kH, kW}, Device::CUDA);
        const Tensor fs_lim = Tensor::full({kH, kW}, fs_lim_val, Device::CUDA, DataType::Float32);
        const Tensor fs_wt = Tensor::full({kH, kW}, fs_wt_val, Device::CUDA, DataType::Float32);

        auto fwd = gsplat_rasterize_forward(cam, splats, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
        EXPECT_TRUE(fwd.has_value()) << fwd.error();
        const auto& ctx = fwd->second;

        auto run_raw = [&](const bool use_splat) {
            Tensor v_means = Tensor::zeros({1, 3}, Device::CUDA);
            Tensor v_quats = Tensor::zeros({1, 4}, Device::CUDA);
            Tensor v_scales = Tensor::zeros({1, 3}, Device::CUDA);
            Tensor v_colors = Tensor::zeros(
                {1, gsplat_lfs::splat_color_stride_for_channels(ctx.channels)}, Device::CUDA);
            Tensor v_opac = Tensor::zeros({1}, Device::CUDA);
            gsplat_lfs::RenderGradPlanes gp{
                zero_img.ptr<float>(), zero_depth.ptr<float>(),
                zero_normal.ptr<float>(), zero_depth_sq.ptr<float>()};
            gsplat_lfs::ExtraDepthBwd ed{};
            ed.free_space_limit = fs_lim.ptr<float>();
            ed.free_space_weight = fs_wt.ptr<float>();
            ed.value_only_depth_channel = true;
            ed.value_only_normal_grad = true;
            ed.value_only_median_alpha = true;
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
                nullptr, nullptr, nullptr, nullptr, nullptr,
                ctx.stream, gsplat_lfs::TileRange{}, fp,
                {}, nullptr, gp, false, ed, ctx.vis_gids_ptr);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return v_opac.cpu().to_vector()[0];
        };
        const float op_pix = run_raw(false);
        const float op_splat = run_raw(true);

        AdamOptimizer opt(splats, AdamConfig{});
        opt.allocate_gradients();
        opt.zero_grad(0);
        gsplat_lfs::FusedScatterPostBwd fused_probe{};
        fused_probe.mrnf_fold = true;
        bool micro_ran = false;
        gsplat_rasterize_backward(
            fwd->second, zero_img, zero_alpha, splats, opt, {}, {}, {},
            zero_depth, zero_normal, 0.f, {}, {}, zero_depth_sq, -1,
            Tensor{}, fs_lim, fs_wt, Tensor{}, true,
            &fused_probe, &micro_ran);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_TRUE(micro_ran) << "Uniform free_space must execute bwd_micro_kernel / CompactVjp AoS!";
        const float op_micro = opt.get_grad(ParamType::Opacity).cpu().to_vector()[0];
        return std::tuple{op_pix, op_splat, op_micro};
    };

    // Analytical upper bound for 1x uniform free_space on 16x16 pixels with fs_wt = 1e-4:
    // actual ~0.0028 (legacy 10x wide-air boost was ~0.028).
    const auto [pos_p, pos_s, pos_m] = run_fs(5.0f);
    const auto [neg_p, neg_s, neg_m] = run_fs(-5.0f);
    const auto [nzero_p, nzero_s, nzero_m] = run_fs(-0.0f);
    const auto [near_p, near_s, near_m] = run_fs(1.5f);
    const auto [zw_p, zw_s, zw_m] = run_fs(5.0f, 0.0f);
    const auto [nw_p, nw_s, nw_m] = run_fs(5.0f, -1e-4f);

    EXPECT_GT(pos_p, 1e-4f);
    EXPECT_LT(pos_p, 0.005f) << "Uniform 1x free_space must never apply 10x wide-air boost";
    EXPECT_NEAR(pos_s, pos_p, 1e-5f);
    EXPECT_NEAR(pos_m, pos_p, 1e-5f);

    EXPECT_FLOAT_EQ(neg_p, 0.0f) << "Negative fs_lim must be inactive (no signed dual-mode)";
    EXPECT_FLOAT_EQ(neg_s, 0.0f);
    EXPECT_FLOAT_EQ(neg_m, 0.0f);

    EXPECT_FLOAT_EQ(nzero_p, 0.0f) << "-0.0f fs_lim must be inactive across all 3 backward kernels";
    EXPECT_FLOAT_EQ(nzero_s, 0.0f);
    EXPECT_FLOAT_EQ(nzero_m, 0.0f);

    EXPECT_FLOAT_EQ(near_p, 0.0f) << "Splat at or behind fs_lim must receive zero free_space grad";
    EXPECT_FLOAT_EQ(near_s, 0.0f);
    EXPECT_FLOAT_EQ(near_m, 0.0f);

    EXPECT_FLOAT_EQ(zw_p, 0.0f) << "Zero fs_wt must produce zero free_space grad";
    EXPECT_FLOAT_EQ(zw_s, 0.0f);
    EXPECT_FLOAT_EQ(zw_m, 0.0f);

    EXPECT_FLOAT_EQ(nw_p, 0.0f) << "Negative fs_wt must produce zero free_space grad";
    EXPECT_FLOAT_EQ(nw_s, 0.0f);
    EXPECT_FLOAT_EQ(nw_m, 0.0f);
}

TEST(Phase1PhotometricTest, LowOpacityGhostFloaterCannotEvadeScreenShareCap) {
    using namespace geosun::splat::training;

    // Below 1/255 visibility cutoff -> strictly 0.0 screen share.
    const float logit_sub_cutoff = std::log((0.5f / 255.0f) / (1.0f - 0.5f / 255.0f));
    EXPECT_FLOAT_EQ(
        gaussian_screen_share(0.0f, 0.0f, 4.0f, 0.0f, 0.0f, 0.0f,
                              std::log(0.25f), std::log(0.25f), std::log(0.005f),
                              1.0f, 0.0f, 0.0f, 0.0f, logit_sub_cutoff),
        0.0f);

    // A ghostly op=0.05 doorway pancake (0.24 m at 3.5 m) must be held to the same ~3-sigma
    // angular extent floor as an op=0.35 surface instead of shrinking extend() to evade clipping.
    const float logit_op05 = std::log(0.05f / 0.95f);
    const float logit_op35 = std::log(0.35f / 0.65f);
    const float share_op05 = gaussian_screen_share(
        0.0f, 0.0f, 3.5f, 0.0f, 0.0f, 0.0f,
        std::log(0.24f), std::log(0.20f), std::log(0.005f),
        1.0f, 0.0f, 0.0f, 0.0f, logit_op05);
    const float share_op35 = gaussian_screen_share(
        0.0f, 0.0f, 3.5f, 0.0f, 0.0f, 0.0f,
        std::log(0.24f), std::log(0.20f), std::log(0.005f),
        1.0f, 0.0f, 0.0f, 0.0f, logit_op35);
    EXPECT_FLOAT_EQ(share_op05, share_op35);
    // Exceeds FOV-normalized fisheye screen-share cap (0.08 * 0.45 = 0.036) by > 2.5x -> clipped!
    EXPECT_GT(share_op05, 0.09f);
}

TEST(Phase1PhotometricTest, CameraLightFrameGateDecouplingAndFiniteDiff) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int L = 8;
    constexpr int H = 4;
    constexpr int W = 4;
    constexpr int h = 16;
    constexpr int w = 16;

    // 1. Exact finite-difference check on gate m_i in both single-grid and fused-pair backward.
    {
        BilateralGridConfig cfg;
        cfg.per_image_adam = true;
        cfg.charbonnier_tv = true;
        cfg.warmup_steps = 0;

        BilateralGrid cam_grid(1, W, H, L, 100, cfg, BilateralGridParameterization::ExposureChroma);
        BilateralGrid img_grid(1, W, H, L, 100, cfg, BilateralGridParameterization::ExposureChroma);
        cam_grid.enable_frame_modulation(2);

        {
            auto& g1 = cam_grid.grids();
            auto c1 = g1.contiguous();
            float* p1 = c1.ptr<float>();
            const size_t spatial = static_cast<size_t>(L) * H * W;
            for (size_t z = 0; z < static_cast<size_t>(L); ++z) {
                for (size_t i = 0; i < static_cast<size_t>(H) * W; ++i) {
                    p1[0 * spatial + z * H * W + i] = -0.45f * static_cast<float>(z);
                    p1[1 * spatial + z * H * W + i] = 0.05f * static_cast<float>(z) / static_cast<float>(L);
                }
            }
            g1.copy_from(c1);

            auto& g2 = img_grid.grids();
            auto c2 = g2.contiguous();
            float* p2 = c2.ptr<float>();
            for (size_t i = 0; i < spatial; ++i) {
                p2[0 * spatial + i] = -0.30f;
                p2[2 * spatial + i] = 0.04f;
            }
            g2.copy_from(c2);
        }

        std::vector<float> rgb_h(3 * h * w), grad_h(3 * h * w), g1_h(h * w), g2_h(h * w);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t p = static_cast<size_t>(y) * w + x;
                g1_h[p] = static_cast<float>(x) / static_cast<float>(w - 1);
                g2_h[p] = static_cast<float>(y) / static_cast<float>(h - 1);
                rgb_h[0 * h * w + p] = 0.25f + 0.50f * g1_h[p];
                rgb_h[1 * h * w + p] = 0.30f + 0.40f * g2_h[p];
                rgb_h[2 * h * w + p] = 0.20f + 0.35f * (1.0f - g1_h[p]);
                grad_h[0 * h * w + p] = 0.25f * std::sin(static_cast<float>(p) * 0.13f);
                grad_h[1 * h * w + p] = -0.20f * std::cos(static_cast<float>(p) * 0.19f);
                grad_h[2 * h * w + p] = 0.30f * std::sin(static_cast<float>(p) * 0.27f);
            }
        }
        const Tensor rgb = Tensor::from_vector(rgb_h, {3, h, w}, Device::CUDA);
        const Tensor grad_out = Tensor::from_vector(grad_h, {3, h, w}, Device::CUDA);
        const Tensor guide1 = Tensor::from_vector(g1_h, {h, w}, Device::CUDA);
        const Tensor guide2 = Tensor::from_vector(g2_h, {h, w}, Device::CUDA);

        // Verify fused pair forward/backward matches sequential single-grid forward/backward with gate m=0.5.
        Tensor out_pair, out_seq1, out_seq2;
        BilateralGrid::apply_pair_to(cam_grid, 0, guide1, img_grid, 0, guide2, rgb, out_pair, {}, -1, 0);
        cam_grid.apply_to(rgb, out_seq1, 0, guide1, 0);
        img_grid.apply_to(out_seq1, out_seq2, 0, guide2);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto pair_v = out_pair.cpu().to_vector();
        const auto seq_v = out_seq2.cpu().to_vector();
        for (size_t i = 0; i < pair_v.size(); ++i) {
            EXPECT_NEAR(pair_v[i], seq_v[i], 1e-5f);
        }

        // Verify TRUE numerical central finite difference on gate m_i (dL/dm), dL/d(grid1), dL/d(rgb),
        // AND aux_grad stop-grad isolation (non-zero aux_grad must NOT perturb dL/dm or grad_grid1!).
        auto eval_gate_obj = [&](const float m_val, const bool pair_mode) {
            std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
            cam_grid.serialize(ss);
            BilateralGrid cg_tmp(1, 1, 1, 1, 1);
            cg_tmp.deserialize(ss);
            // Write perturbed gate value directly via a short host->device upload through deserialize?
            // Even cleaner: use a tiny scalar tensor copy via apply on a cloned grid or check via serialize!
            // Instead, perturb frame_gates_dev_ via serialize byte-replace? No: run on a fresh grid where
            // we scale grid1 by (m_val / 0.5f) at m=0.5 — mathematically identical since eff_s = m * raw_s!
            auto& gt = cg_tmp.grids();
            auto c_tmp = gt.contiguous().clone();
            c_tmp.mul_(m_val / 0.5f);
            gt.copy_from(c_tmp);
            Tensor o1, o2;
            if (pair_mode) {
                BilateralGrid::apply_pair_to(cg_tmp, 0, guide1, img_grid, 0, guide2, rgb, o2, {}, -1, 0);
                return (o2 * grad_out).sum().item();
            }
            cg_tmp.apply_to(rgb, o1, 0, guide1, 0);
            return (o1 * grad_out).sum().item();
        };
        constexpr float kEpsGate = 1e-3f;
        // Single-grid analytic dL/dm vs central FD:
        {
            Tensor g_single = grad_out.clone();
            cam_grid.zero_grad();
            cam_grid.backward_in_place(rgb, g_single, 0, guide1, 0);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const float analytic_dm = cam_grid.gate_grad().cpu().to_vector()[0];
            const float fd_dm = (eval_gate_obj(0.5f + kEpsGate, false) - eval_gate_obj(0.5f - kEpsGate, false)) /
                                (2.0f * kEpsGate);
            EXPECT_NEAR(analytic_dm, fd_dm, std::max(5e-3f, 5e-3f * std::fabs(fd_dm)))
                << "Single-grid dL/dm failed finite-difference check";
        }
        // Fused-pair analytic dL/dm vs central FD + non-zero aux_grad stop-grad check:
        {
            Tensor g_pair_noaux = grad_out.clone();
            cam_grid.zero_grad();
            img_grid.zero_grad();
            BilateralGrid::backward_pair_in_place(cam_grid, 0, guide1, img_grid, 0, guide2, rgb, g_pair_noaux, {}, 0);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const float dm_noaux = cam_grid.gate_grad().cpu().to_vector()[0];
            const float fd_dm_pair = (eval_gate_obj(0.5f + kEpsGate, true) - eval_gate_obj(0.5f - kEpsGate, true)) /
                                     (2.0f * kEpsGate);
            EXPECT_NEAR(dm_noaux, fd_dm_pair, std::max(5e-3f, 5e-3f * std::fabs(fd_dm_pair)))
                << "Fused-pair dL/dm failed finite-difference check";

            Tensor aux = Tensor::full({3, h, w}, 0.75f, Device::CUDA, DataType::Float32);
            Tensor g_pair_aux = grad_out.clone();
            cam_grid.zero_grad();
            img_grid.zero_grad();
            BilateralGrid::backward_pair_in_place(cam_grid, 0, guide1, img_grid, 0, guide2, rgb, g_pair_aux, aux, 0);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const float dm_with_aux = cam_grid.gate_grad().cpu().to_vector()[0];
            EXPECT_NEAR(dm_with_aux, dm_noaux, 1e-5f)
                << "aux_grad must stay stop-grad with respect to gate gradient dL/dm";
        }

        Tensor g_pair = grad_out.clone();
        cam_grid.zero_grad();
        img_grid.zero_grad();
        BilateralGrid::backward_pair_in_place(cam_grid, 0, guide1, img_grid, 0, guide2, rgb, g_pair, {}, 0);
        const auto gg1_pair = cam_grid.grad_slice().cpu().to_vector();
        const auto gg2_pair = img_grid.grad_slice().cpu().to_vector();
        const auto grgb_pair = g_pair.cpu().to_vector();
        const float dm_pair = cam_grid.gate_grad().cpu().to_vector()[0];
        cam_grid.step_frame_gate(0);
        const float gate_after_pair = cam_grid.frame_gates_cpu().to_vector()[0];

        cam_grid.reset_frame_modulation();
        cam_grid.zero_grad();
        img_grid.zero_grad();
        Tensor g_seq = grad_out.clone();
        img_grid.backward_in_place(out_seq1, g_seq, 0, guide2);
        cam_grid.backward_in_place(rgb, g_seq, 0, guide1, 0);
        const auto gg1_seq = cam_grid.grad_slice().cpu().to_vector();
        const auto gg2_seq = img_grid.grad_slice().cpu().to_vector();
        const auto grgb_seq = g_seq.cpu().to_vector();
        const float dm_seq = cam_grid.gate_grad().cpu().to_vector()[0];
        cam_grid.step_frame_gate(0);
        const float gate_after_seq = cam_grid.frame_gates_cpu().to_vector()[0];

        EXPECT_NEAR(dm_pair, dm_seq, 1e-4f);
        EXPECT_NEAR(gate_after_pair, gate_after_seq, 1e-5f);
        for (size_t i = 0; i < grgb_pair.size(); ++i)
            EXPECT_NEAR(grgb_pair[i], grgb_seq[i], 1e-4f);
        for (size_t i = 0; i < gg1_pair.size(); ++i)
            EXPECT_NEAR(gg1_pair[i], gg1_seq[i], 1e-4f);
        for (size_t i = 0; i < gg2_pair.size(); ++i)
            EXPECT_NEAR(gg2_pair[i], gg2_seq[i], 1e-4f);
    }

    // 2. Mixed outdoor daylight (frame 0) + dark LED tunnel (frame 1) sharing one CameraLightGrid:
    //    frame 0 must converge to m_0 ~ 0.0 (no darkening leak!), frame 1 must converge to m_1 ~ 1.0.
    {
        BilateralGridConfig cfg;
        cfg.lr = 0.12;
        cfg.beta1 = 0.7;
        cfg.beta2 = 0.85;
        cfg.eps = 1e-6;
        cfg.warmup_steps = 0;
        cfg.final_lr_factor = 0.05;
        cfg.per_image_adam = true;
        cfg.charbonnier_tv = true;
        cfg.zero_prior_weight = 0.006f;

        BilateralGrid cam_grid(1, W, H, L, 200, cfg, BilateralGridParameterization::ExposureChroma);
        cam_grid.enable_frame_modulation(2);

        // Depth guide: left half near (z=0.0), right half far (z=1.0).
        std::vector<float> guide_h(h * w, 0.0f);
        std::vector<float> rgb_h(3 * h * w, 0.50f);
        std::vector<float> gt_outdoor_h(3 * h * w, 0.50f);
        std::vector<float> gt_tunnel_h(3 * h * w, 0.50f);
        for (int y = 0; y < h; ++y) {
            for (int x = w / 2; x < w; ++x) {
                const size_t p = static_cast<size_t>(y) * w + x;
                guide_h[p] = 1.0f;
                for (int c = 0; c < 3; ++c)
                    gt_tunnel_h[c * h * w + p] = 0.03f; // -4 EV far tunnel falloff
            }
        }
        const Tensor guide = Tensor::from_vector(guide_h, {h, w}, Device::CUDA);
        const Tensor rgb = Tensor::from_vector(rgb_h, {3, h, w}, Device::CUDA);
        const Tensor gt_outdoor = Tensor::from_vector(gt_outdoor_h, {3, h, w}, Device::CUDA);
        const Tensor gt_tunnel = Tensor::from_vector(gt_tunnel_h, {3, h, w}, Device::CUDA);
        const float inv_n = 1.0f / static_cast<float>(3 * h * w);

        Tensor out;
        for (int step = 0; step < 50; ++step) {
            for (int frame = 0; frame < 2; ++frame) {
                const Tensor& gt = (frame == 0) ? gt_outdoor : gt_tunnel;
                cam_grid.apply_to(rgb, out, 0, guide, frame);
                Tensor grad = (out - gt) * (2.0f * inv_n);
                cam_grid.zero_grad();
                cam_grid.backward_in_place(rgb, grad, 0, guide, frame);
                cam_grid.step_image(0, 0.5f);
                cam_grid.anchor_mid_depth_gauge(0);
                cam_grid.step_frame_gate(frame);
            }
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto gates = cam_grid.frame_gates_cpu().to_vector();
        ASSERT_EQ(gates.size(), 2u);
        EXPECT_LT(gates[0], 0.08f) << "Outdoor daylight frame must decouple (m_0 -> 0), got " << gates[0];
        EXPECT_GT(gates[1], 0.90f) << "Dark LED tunnel frame must engage active light (m_1 -> 1), got " << gates[1];

        // Verify outdoor far region stays uncorrupted (~0.50) while tunnel far region darkens (<0.06).
        cam_grid.apply_to(rgb, out, 0, guide, 0);
        const auto out_outdoor = out.cpu().to_vector();
        cam_grid.apply_to(rgb, out, 0, guide, 1);
        const auto out_tunnel = out.cpu().to_vector();
        const size_t far_px = (h / 2) * w + (w - 2);
        EXPECT_NEAR(out_outdoor[far_px], 0.50f, 0.03f) << "Outdoor far pixels leaked active-light darkening";
        EXPECT_LT(out_tunnel[far_px], 0.06f) << "Tunnel far pixels failed to learn active-light falloff";
    }
}

TEST(Phase1PhotometricTest, BoundedGainSpaceTvFiniteDiffAndPreventsRunawayNegativeEv) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int L = 8;
    constexpr int H = 4;
    constexpr int W = 4;
    BilateralGridConfig cfg;
    cfg.lr = 0.25;
    cfg.beta1 = 0.7;
    cfg.beta2 = 0.85;
    cfg.eps = 1e-6;
    cfg.warmup_steps = 0;
    cfg.final_lr_factor = 0.05;
    cfg.per_image_adam = true;
    cfg.charbonnier_tv = true;
    cfg.zero_prior_weight = 0.006f;

    BilateralGrid grid(1, W, H, L, 200, cfg, BilateralGridParameterization::ExposureChroma);

    // 1. Finite-difference check across the -5.5 EV slope floor and both [-6.0, +4.0] EV range barriers.
    {
        auto& host_grids = grid.grids();
        auto cpu_g = host_grids.contiguous();
        float* ptr = cpu_g.ptr<float>();
        const std::vector<float> probe_evs = {-7.2f, -6.1f, -5.8f, -5.4f, -2.0f, 3.8f, 4.6f};
        const std::vector<size_t> probe_idx = {
            size_t{(0 * H + 1) * W + 1},
            size_t{(1 * H + 2) * W + 1},
            size_t{(2 * H + 1) * W + 2},
            size_t{(3 * H + 2) * W + 2},
            size_t{(4 * H + 1) * W + 1},
            size_t{(5 * H + 2) * W + 2},
            size_t{(6 * H + 1) * W + 2},
        };
        for (size_t k = 0; k < probe_evs.size(); ++k) {
            ptr[probe_idx[k]] = probe_evs[k];
        }
        host_grids.copy_from(cpu_g);

        constexpr float kTvWeight = 10.0f;
        grid.zero_grad();
        grid.tv_backward(kTvWeight, 0);
        const Tensor tv_grad_cpu = grid.grad_slice().cpu().contiguous();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        constexpr float kEps = 1e-3f;
        for (const size_t idx : probe_idx) {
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
            EXPECT_NEAR(tv_grad_cpu.ptr<float>()[idx], fd, std::max(2e-3f, 5e-3f * std::fabs(fd)))
                << "idx=" << idx << " ev=" << base.ptr<float>()[idx];
        }
        // Reset grid to zero.
        grid.grids().zero_();
        grid.zero_grad();
    }

    // 2. Sustained dark data push must NOT run away to -9..-12 EV (bounded by soft dynamic-range barrier).
    {
        constexpr int h = 16;
        constexpr int w = 16;
        const Tensor rgb = Tensor::full({3, h, w}, 0.5f, Device::CUDA, DataType::Float32);
        const Tensor gt = Tensor::zeros({3, h, w}, Device::CUDA, DataType::Float32);
        const Tensor guide = Tensor::full({h, w}, 1.0f, Device::CUDA, DataType::Float32);
        Tensor out;
        const float inv_n = 1.0f / static_cast<float>(3 * h * w);
        for (int s = 0; s < 80; ++s) {
            grid.apply_to(rgb, out, 0, guide);
            Tensor grad = (out - gt) * (2.0f * inv_n);
            grid.zero_grad();
            grid.backward_in_place(rgb, grad, 0, guide);
            grid.step_image(0, 5.0f);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto gcpu = grid.grids().cpu().contiguous();
        const float* ch0 = gcpu.ptr<float>();
        const size_t spatial = static_cast<size_t>(L) * H * W;
        float min_ev = 0.0f;
        for (size_t i = 0; i < spatial; ++i)
            min_ev = std::min(min_ev, ch0[i]);
        EXPECT_LT(min_ev, -4.0f) << "Bounded TV must still allow deep dark tunnel attenuation";
        EXPECT_GT(min_ev, -7.2f) << "Bounded TV must prevent runaway negative EV drift, got " << min_ev;
    }
}

TEST(Phase1PhotometricTest, VisitOneColdStartExposureInitFlatDarkAndHoles) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int L = 8;
    constexpr int H = 4;
    constexpr int W = 4;
    constexpr int h = 32;
    constexpr int w = 32;
    const size_t spatial = static_cast<size_t>(L) * H * W;

    BilateralGridConfig cfg;
    cfg.per_image_adam = true;
    cfg.charbonnier_tv = true;

    // 1. Flat matched scene -> ~0.0 EV (zero overshoot).
    {
        BilateralGrid grid(1, W, H, L, 100, cfg, BilateralGridParameterization::ExposureChroma);
        const Tensor rgb = Tensor::full({3, h, w}, 0.45f, Device::CUDA, DataType::Float32);
        const Tensor guide = Tensor::full({h, w}, 0.5f, Device::CUDA, DataType::Float32);
        const Tensor alpha = Tensor::full({h, w}, 1.0f, Device::CUDA, DataType::Float32);
        grid.initialize_image_exposure_from_luminance(0, rgb, rgb, guide, alpha);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto gcpu = grid.grids().cpu().contiguous();
        for (size_t i = 0; i < spatial; ++i)
            EXPECT_NEAR(gcpu.ptr<float>()[i], 0.0f, 0.05f);
    }

    // 2. High-contrast tunnel: near rocks (z=0, Y_gt=0.50) + deep tunnel (z=1, Y_gt=0.005) + alpha hole + sky mask.
    {
        BilateralGrid grid(1, W, H, L, 100, cfg, BilateralGridParameterization::ExposureChroma);
        std::vector<float> in_h(3 * h * w, 0.50f);
        std::vector<float> gt_h(3 * h * w, 0.50f);
        std::vector<float> guide_h(h * w, 0.0f);
        std::vector<float> alpha_h(h * w, 1.0f);
        std::vector<uint8_t> mask_h(h * w, 255u);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t p = static_cast<size_t>(y) * w + x;
                if (y < h / 2 && x < w / 2) {
                    // Quadrant 0: near lit rock (z=0.0, keep, alpha=1.0).
                    guide_h[p] = 0.0f;
                } else if (y < h / 2 && x >= w / 2) {
                    // Quadrant 1: deep dark tunnel (z=1.0, keep, alpha=1.0, Y_gt=0.005).
                    guide_h[p] = 1.0f;
                    for (int c = 0; c < 3; ++c)
                        gt_h[c * h * w + p] = 0.005f;
                } else if (y >= h / 2 && x < w / 2) {
                    // Quadrant 2: empty alpha hole (alpha=0.1 < 0.50, z=0.5, bright GT -> must be ignored!).
                    guide_h[p] = 0.5f;
                    alpha_h[p] = 0.1f;
                    for (int c = 0; c < 3; ++c)
                        gt_h[c * h * w + p] = 1.0f;
                } else {
                    // Quadrant 3: sky band (mask=128 in SegmentAndIgnore, z=0.5, black GT -> must be ignored!).
                    guide_h[p] = 0.5f;
                    mask_h[p] = 128u;
                    for (int c = 0; c < 3; ++c)
                        gt_h[c * h * w + p] = 0.0f;
                }
            }
        }
        const Tensor in_t = Tensor::from_vector(in_h, {3, h, w}, Device::CUDA);
        const Tensor gt_t = Tensor::from_vector(gt_h, {3, h, w}, Device::CUDA);
        const Tensor guide_t = Tensor::from_vector(guide_h, {h, w}, Device::CUDA);
        const Tensor alpha_t = Tensor::from_vector(alpha_h, {h, w}, Device::CUDA);
        Tensor mask_t = Tensor::empty({h, w}, Device::CUDA, DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(mask_t.ptr<uint8_t>(), mask_h.data(), h * w, cudaMemcpyHostToDevice), cudaSuccess);

        grid.initialize_image_exposure_from_luminance(0, in_t, gt_t, guide_t, alpha_t, mask_t, true, false);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto gcpu = grid.grids().cpu().contiguous();
        const float* ch0 = gcpu.ptr<float>();

        // Near lit rock cell (z=0, y=0, x=0) stays near 0 EV.
        EXPECT_NEAR(ch0[(0 * H + 0) * W + 0], 0.0f, 0.05f);
        // Deep dark tunnel cell (z=L-1, y=0, x=W-1) jumps immediately to deep negative EV in [-3.55, -2.5].
        const float dark_cell = ch0[((L - 1) * H + 0) * W + (W - 1)];
        EXPECT_LE(dark_cell, -2.5f) << "Cold-start init must immediately attenuate deep dark tunnel cell";
        EXPECT_GE(dark_cell, -3.55f) << "Cold-start init must clamp at -3.5 EV";
        // Alpha-hole and sky-masked cells at z=3, y=H-1 remain untouched at 0 EV.
        EXPECT_FLOAT_EQ(ch0[(3 * H + (H - 1)) * W + 0], 0.0f);
        EXPECT_FLOAT_EQ(ch0[(3 * H + (H - 1)) * W + (W - 1)], 0.0f);
        // Chroma channels 1..8 remain identically zero.
        for (size_t c = 1; c < 9; ++c) {
            for (size_t i = 0; i < spatial; ++i)
                EXPECT_FLOAT_EQ(ch0[c * spatial + i], 0.0f);
        }
    }

    // 3. bg_separate foreground parity: alpha=0.85 over bright sky bg=1.0, fg_base=0.85*0.40, gt=0.85*0.40 + 0.15*1.0.
    //    With bg_rgb_chw supplied, background contribution is subtracted so ev_0 stays ~0.0 EV (zero positive bias!).
    {
        BilateralGrid grid(1, W, H, L, 100, cfg, BilateralGridParameterization::ExposureChroma);
        const Tensor fg_base = Tensor::full({3, h, w}, 0.85f * 0.40f, Device::CUDA, DataType::Float32);
        const Tensor bg = Tensor::full({3, h, w}, 1.0f, Device::CUDA, DataType::Float32);
        const Tensor gt = Tensor::full({3, h, w}, 0.85f * 0.40f + 0.15f * 1.0f, Device::CUDA, DataType::Float32);
        const Tensor guide = Tensor::full({h, w}, 0.5f, Device::CUDA, DataType::Float32);
        const Tensor alpha = Tensor::full({h, w}, 0.85f, Device::CUDA, DataType::Float32);
        grid.initialize_image_exposure_from_luminance(0, fg_base, gt, guide, alpha, {}, false, false, nullptr, bg);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto gcpu = grid.grids().cpu().contiguous();
        for (size_t i = 0; i < spatial; ++i)
            EXPECT_NEAR(gcpu.ptr<float>()[i], 0.0f, 0.05f);
    }

    // 4. Non-per_image_adam & non-charbonnier_tv mode MUST still increment image_step_count
    //    AND keep channel_sum_/shared_offset_ consistent after cold-start exposure init.
    {
        BilateralGridConfig non_pia_cfg;
        non_pia_cfg.per_image_adam = false;
        non_pia_cfg.charbonnier_tv = false;
        BilateralGrid grid(2, W, H, L, 100, non_pia_cfg, BilateralGridParameterization::ExposureChroma);
        EXPECT_EQ(grid.image_step_count(0), 0);
        const Tensor in_t = Tensor::full({3, h, w}, 0.50f, Device::CUDA, DataType::Float32);
        const Tensor gt_t = Tensor::full({3, h, w}, 0.125f, Device::CUDA, DataType::Float32); // -2 EV
        const Tensor guide = Tensor::full({h, w}, 0.5f, Device::CUDA, DataType::Float32);
        const Tensor alpha = Tensor::full({h, w}, 1.0f, Device::CUDA, DataType::Float32);
        grid.initialize_image_exposure_from_luminance(0, in_t, gt_t, guide, alpha);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_LT(grid.max_abs_channel_mean_deviation(), 1e-4f);

        Tensor grad = Tensor::full({3, h, w}, 0.01f, Device::CUDA, DataType::Float32);
        grid.zero_grad();
        grid.backward_in_place(in_t, grad, 0, guide);
        grid.step_image(0, 1.0f);
        EXPECT_EQ(grid.image_step_count(0), 1);
    }
}

TEST(Phase1PhotometricTest, RadiometricObsWeightWienerCurveDensifyAndAlbedoProtection) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;
    using namespace geosun::splat::training::kernels;

    constexpr int L = 4;
    constexpr int H = 2;
    constexpr int W = 4;
    constexpr int h = 8;
    constexpr int w = 16;

    BilateralGridConfig cfg;
    cfg.per_image_adam = true;
    cfg.charbonnier_tv = true;
    BilateralGrid grid1(1, W, H, L, 100, cfg, BilateralGridParameterization::ExposureChroma);
    BilateralGrid grid2(1, W, H, L, 100, cfg, BilateralGridParameterization::ExposureChroma);

    // Column bands in grid2 ch0: x=0 -> +0.5 EV, x=1 -> -1.0 EV, x=2 -> -2.0 EV, x=3 -> -4.2 EV.
    {
        auto& g2 = grid2.grids();
        auto c2 = g2.contiguous();
        float* ptr = c2.ptr<float>();
        const float col_evs[4] = {0.5f, -1.0f, -2.0f, -4.2f};
        for (int z = 0; z < L; ++z) {
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    ptr[(z * H + y) * W + x] = col_evs[x];
                }
            }
        }
        g2.copy_from(c2);
    }

    const Tensor rgb = Tensor::full({3, h, w}, 0.5f, Device::CUDA, DataType::Float32);
    const Tensor guide = Tensor::full({h, w}, 0.5f, Device::CUDA, DataType::Float32);
    Tensor out, obs_w;
    BilateralGrid::apply_pair_to(grid1, 0, guide, grid2, 0, guide, rgb, out, {}, -1, -1, nullptr, &obs_w);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto ow = obs_w.cpu().to_vector();
    // Exact cell centers at x = 0, 5, 10, 15 map to grid x = 0.0, 1.0, 2.0, 3.0.
    EXPECT_FLOAT_EQ(ow[0], 1.0f);
    EXPECT_NEAR(ow[5], 0.818f, 0.015f);
    EXPECT_NEAR(ow[10], 0.376f, 0.015f);
    EXPECT_FLOAT_EQ(ow[15], 0.0f);

    // Verify simultaneous 3-term m_i * ev1 + ev2 + ppisp_ev across BOTH fused-pair and serial fallback!
    // grid1 ch0 = -2.0 EV with gate m=0.5 -> m*ev1 = -1.0 EV; grid2 col x=1 -> ev2 = -1.0 EV; ppisp_ev = -2.0 EV.
    // Total EV = -4.0 EV (g = 0.0625 < 0.08) -> exact 0.0f; col x=0 has +0.5 - 1.0 - 2.0 = -2.5 EV (g = 0.1768) -> ~0.15!
    {
        grid1.enable_frame_modulation(1); // m_0 = 0.5
        auto& g1 = grid1.grids();
        auto c1 = g1.contiguous();
        const size_t sp = static_cast<size_t>(L) * H * W;
        for (size_t i = 0; i < sp; ++i)
            c1.ptr<float>()[i] = -2.0f;
        g1.copy_from(c1);

        const Tensor ppisp_ev = Tensor::full({1}, -2.0f, Device::CUDA, DataType::Float32);
        Tensor out_p, obs_pair, mid_s, out_s, obs_serial;
        BilateralGrid::apply_pair_to(
            grid1, 0, guide, grid2, 0, guide, rgb, out_p, {}, -1, 0, ppisp_ev.ptr<float>(), &obs_pair);
        // Non-fused serial fallback reusing obs_serial in-place for ev1 -> obs_weight:
        grid1.apply_to(rgb, mid_s, 0, guide, 0, nullptr, nullptr, nullptr, &obs_serial);
        grid2.apply_to(mid_s, out_s, 0, guide, -1, ppisp_ev.ptr<float>(), &obs_serial, &obs_serial);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto op = obs_pair.cpu().to_vector();
        const auto os = obs_serial.cpu().to_vector();
        EXPECT_FLOAT_EQ(op[5], 0.0f);
        EXPECT_GT(op[0], 0.10f);
        EXPECT_LT(op[0], 0.25f);
        for (size_t i = 0; i < op.size(); ++i) {
            EXPECT_NEAR(os[i], op[i], 1e-5f) << "Non-fused serial fallback must match fused pair obs_weight";
        }
    }

    // Check PPISP-only fill helper at -4.0 EV (0.0) and +0.2 EV (1.0).
    const Tensor ppisp_dark = Tensor::full({1}, -4.0f, Device::CUDA, DataType::Float32);
    const Tensor ppisp_bright = Tensor::full({1}, 0.2f, Device::CUDA, DataType::Float32);
    Tensor obs_p = Tensor::empty({h, w}, Device::CUDA, DataType::Float32);
    launch_fill_obs_weight_from_ppisp_ev(ppisp_dark.ptr<float>(), obs_p.ptr<float>(), h, w);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_FLOAT_EQ(obs_p.cpu().to_vector()[0], 0.0f);
    launch_fill_obs_weight_from_ppisp_ev(ppisp_bright.ptr<float>(), obs_p.ptr<float>(), h, w);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_FLOAT_EQ(obs_p.cpu().to_vector()[0], 1.0f);

    // Verify launch_apply_obs_weight_chw_inplace zeroes dark-floor noise gradients while preserving bright pixels.
    Tensor rgrad = Tensor::full({3, h, w}, 2.0f, Device::CUDA, DataType::Float32);
    launch_apply_obs_weight_chw_inplace(rgrad.ptr<float>(), obs_w.ptr<float>(), h, w);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto rg = rgrad.cpu().to_vector();
    for (int c = 0; c < 3; ++c) {
        EXPECT_FLOAT_EQ(rg[c * h * w + 0], 2.0f);
        EXPECT_FLOAT_EQ(rg[c * h * w + 15], 0.0f);
    }

    // Verify DensifyErrorMapParams.obs_weight zeroes dark photometric error while preserving solid-alpha hole boost.
    const Tensor ssim_map = Tensor::full({1, 1, h, w}, 0.2f, Device::CUDA, DataType::Float32); // photo err = 0.8
    std::vector<float> alpha_h(h * w, 1.0f);
    alpha_h[1 * w + 15] = 0.2f; // real geometric hole on dark pixel (y=1, x=15)
    const Tensor alpha_t = Tensor::from_vector(alpha_h, {h, w}, Device::CUDA);
    const Tensor mask_t = Tensor::full({h, w}, 1.0f, Device::CUDA, DataType::Float32); // solid 255/255
    Tensor err_out = Tensor::zeros({h, w}, Device::CUDA, DataType::Float32);
    DensifyErrorMapParams ep{};
    ep.ssim_map = ssim_map.ptr<float>();
    ep.ssim_channels = 1;
    ep.mask_f32 = mask_t.ptr<float>();
    ep.mask_segment_and_ignore = true;
    ep.alpha = alpha_t.ptr<float>();
    ep.solid_boost = 0.5f;
    ep.obs_weight = obs_w.ptr<float>();
    ep.error_out = err_out.ptr<float>();
    ep.H = h;
    ep.W = w;
    launch_build_densification_error_map(ep);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto ev = err_out.cpu().to_vector();
    // Bright solid pixel (0, 0): full photometric error = 0.8.
    EXPECT_NEAR(ev[0 * w + 0], 0.8f, 1e-5f);
    // Dark solid pixel with full alpha far from hole (7, 15): photometric error strictly 0.0!
    EXPECT_FLOAT_EQ(ev[7 * w + 15], 0.0f);
    // Dark solid pixel WITH alpha hole (1, 15): solid_boost * (1 - 0.2) = 0.40 preserved!
    EXPECT_NEAR(ev[1 * w + 15], 0.40f, 1e-5f);
}

TEST(Phase1PhotometricTest, CameraLightFrameGateCheckpointV5RoundTrip) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    BilateralGridConfig cfg;
    cfg.per_image_adam = true;
    cfg.charbonnier_tv = true;
    BilateralGrid grid(2, 4, 4, 4, 100, cfg, BilateralGridParameterization::ExposureChroma);
    grid.enable_frame_modulation(4);

    // Mutate grid and run a few gate steps on frames 0 and 2 so gate values & steps are distinct.
    {
        auto& g = grid.grids();
        auto c = g.contiguous();
        c.fill_(-1.0f);
        g.copy_from(c);
    }
    const Tensor rgb = Tensor::full({3, 8, 8}, 0.5f, Device::CUDA, DataType::Float32);
    const Tensor guide = Tensor::full({8, 8}, 0.5f, Device::CUDA, DataType::Float32);
    Tensor grad0 = Tensor::full({3, 8, 8}, -0.05f, Device::CUDA, DataType::Float32);
    Tensor grad2 = Tensor::full({3, 8, 8}, 0.05f, Device::CUDA, DataType::Float32);
    grid.zero_grad();
    grid.backward_in_place(rgb, grad0, 0, guide, 0);
    grid.step_frame_gate(0);
    grid.zero_grad();
    grid.backward_in_place(rgb, grad2, 0, guide, 2);
    grid.step_frame_gate(2);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto gates_before = grid.frame_gates_cpu().to_vector();
    const auto steps_before = grid.gate_steps();

    std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
    grid.serialize(ss);

    BilateralGrid restored(1, 1, 1, 1, 1);
    restored.deserialize(ss);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    ASSERT_TRUE(restored.has_frame_modulation());
    EXPECT_EQ(restored.num_modulation_frames(), 4);
    EXPECT_EQ(restored.gate_steps(), steps_before);
    const auto gates_after = restored.frame_gates_cpu().to_vector();
    ASSERT_EQ(gates_after.size(), gates_before.size());
    for (size_t i = 0; i < gates_before.size(); ++i) {
        EXPECT_FLOAT_EQ(gates_after[i], gates_before[i]);
    }

    // Verify fail-loudly API contracts on BilateralGrid: out-of-range modulation frame_idx & HWC + obs_weight.
    {
        BilateralGrid bg_mod(1, 4, 4, 4, 100, cfg, BilateralGridParameterization::ExposureChroma);
        bg_mod.enable_frame_modulation(2);
        const Tensor rgb_chw = Tensor::full({3, 8, 8}, 0.5f, Device::CUDA, DataType::Float32);
        const Tensor rgb_hwc = Tensor::full({8, 8, 3}, 0.5f, Device::CUDA, DataType::Float32);
        Tensor out_buf, obs_buf;
        EXPECT_THROW(bg_mod.apply_to(rgb_chw, out_buf, 0, {}, 2), std::out_of_range);
        EXPECT_THROW(bg_mod.step_frame_gate(2), std::out_of_range);
        EXPECT_THROW(bg_mod.apply_to(rgb_hwc, out_buf, 0, {}, -1, nullptr, &obs_buf), std::invalid_argument);
        Tensor grad_hwc = Tensor::full({8, 8, 3}, 0.1f, Device::CUDA, DataType::Float32);
        EXPECT_THROW(bg_mod.backward_in_place(rgb_hwc, grad_hwc, 0, {}, 0), std::invalid_argument);
    }
}

TEST(Phase1PhotometricTest, SymmetricPositiveGainSpaceTvFiniteDiffAndSoftTransition) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int L = 8;
    constexpr int H = 4;
    constexpr int W = 4;
    BilateralGridConfig cfg;
    cfg.lr = 0.25;
    cfg.beta1 = 0.7;
    cfg.beta2 = 0.85;
    cfg.eps = 1e-6;
    cfg.warmup_steps = 0;
    cfg.final_lr_factor = 0.05;
    cfg.per_image_adam = true;
    cfg.charbonnier_tv = true;
    cfg.zero_prior_weight = 0.006f;

    // 1. Exact odd symmetry of Charbonnier gain-space TV between +3.0 EV and -3.0 EV
    //    within [-5.5, +3.5] EV so bright courtyard openings are not penalized harder than dark tunnels.
    {
        BilateralGrid grid_pos(1, W, H, L, 200, cfg, BilateralGridParameterization::ExposureChroma);
        BilateralGrid grid_neg(1, W, H, L, 200, cfg, BilateralGridParameterization::ExposureChroma);
        const size_t cell = static_cast<size_t>((L - 1) * H + 1) * W + 2;
        {
            auto cp = grid_pos.grids().contiguous();
            cp.ptr<float>()[cell] = 3.0f;
            grid_pos.grids().copy_from(cp);
            auto cn = grid_neg.grids().contiguous();
            cn.ptr<float>()[cell] = -3.0f;
            grid_neg.grids().copy_from(cn);
        }
        const float tv_pos = grid_pos.tv_loss_gpu(0).item();
        const float tv_neg = grid_neg.tv_loss_gpu(0).item();
        EXPECT_GT(tv_neg, 1e-5f);
        EXPECT_NEAR(tv_pos, tv_neg, 1e-3f * tv_neg)
            << "Positive +3.0 EV cell must match negative -3.0 EV gain-space TV cost (pos="
            << tv_pos << ", neg=" << tv_neg << ")";
    }

    // 2. Finite-difference check across the +3.5 EV positive slope ceiling and +4.0 EV soft range barrier.
    {
        BilateralGrid grid(1, W, H, L, 200, cfg, BilateralGridParameterization::ExposureChroma);
        auto& host_grids = grid.grids();
        auto cpu_g = host_grids.contiguous();
        float* ptr = cpu_g.ptr<float>();
        const std::vector<float> probe_evs = {0.5f, 1.8f, 3.4f, 3.6f, 4.6f};
        const std::vector<size_t> probe_idx = {
            size_t{(1 * H + 1) * W + 1},
            size_t{(2 * H + 2) * W + 1},
            size_t{(3 * H + 1) * W + 2},
            size_t{(4 * H + 2) * W + 2},
            size_t{(5 * H + 1) * W + 2},
        };
        for (size_t k = 0; k < probe_evs.size(); ++k) {
            ptr[probe_idx[k]] = probe_evs[k];
        }
        host_grids.copy_from(cpu_g);

        constexpr float kTvWeight = 10.0f;
        grid.zero_grad();
        grid.tv_backward(kTvWeight, 0);
        const Tensor tv_grad_cpu = grid.grad_slice().cpu().contiguous();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        constexpr float kEps = 1e-3f;
        for (const size_t idx : probe_idx) {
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
            EXPECT_NEAR(tv_grad_cpu.ptr<float>()[idx], fd, std::max(2e-3f, 5e-3f * std::fabs(fd)))
                << "idx=" << idx << " ev=" << base.ptr<float>()[idx];
        }
    }

    // 3. Sustained bright push reaches > +3.0 EV yet stays bounded, and the soft +4 EV range barrier
    //    pulls an over-pushed +7.0 EV cell back down toward the physical dynamic range.
    {
        BilateralGrid grid(1, W, H, L, 200, cfg, BilateralGridParameterization::ExposureChroma);
        constexpr int h = 16;
        constexpr int w = 16;
        const Tensor rgb = Tensor::full({3, h, w}, 0.08f, Device::CUDA, DataType::Float32);
        const Tensor gt = Tensor::full({3, h, w}, 1.0f, Device::CUDA, DataType::Float32);
        const Tensor guide = Tensor::full({h, w}, 1.0f, Device::CUDA, DataType::Float32);
        Tensor out;
        const float inv_n = 1.0f / static_cast<float>(3 * h * w);
        for (int s = 0; s < 80; ++s) {
            grid.apply_to(rgb, out, 0, guide);
            Tensor grad = (out.clamp(0.0f, 1.0f) - gt) * (2.0f * inv_n);
            grid.zero_grad();
            grid.backward_in_place(rgb, grad, 0, guide);
            grid.step_image(0, 10.0f);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto gcpu = grid.grids().cpu().contiguous();
        const float* ch0 = gcpu.ptr<float>();
        const size_t spatial = static_cast<size_t>(L) * H * W;
        float max_ev = 0.0f;
        for (size_t i = 0; i < spatial; ++i)
            max_ev = std::max(max_ev, ch0[i]);
        EXPECT_GT(max_ev, 3.0f) << "Bounded positive TV must allow bright courtyard lift";
        EXPECT_LT(max_ev, 4.5f) << "Positive EV must settle near physical saturation, got " << max_ev;

        // Pure TV + soft range barrier pull on an over-pushed +7.0 EV grid pulls it strictly below +5.0 EV.
        BilateralGrid over_grid(1, W, H, L, 200, cfg, BilateralGridParameterization::ExposureChroma);
        {
            auto og = over_grid.grids().contiguous();
            float* ptr = og.ptr<float>();
            for (size_t i = 0; i < spatial; ++i)
                ptr[i] = 7.0f;
            over_grid.grids().copy_from(og);
        }
        for (int s = 0; s < 30; ++s) {
            over_grid.zero_grad();
            over_grid.step_image(0, 10.0f);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto og_after = over_grid.grids().cpu().contiguous();
        EXPECT_LT(og_after.ptr<float>()[0], 5.0f)
            << "Soft +4 EV range barrier must pull runaway +7.0 EV grid back down";
    }
}

TEST(Phase1PhotometricTest, VisitOneColdStartExposureInitClippedBrightWindowAndWhiteWall) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int L = 8;
    constexpr int H = 4;
    constexpr int W = 4;
    constexpr int h = 32;
    constexpr int w = 32;

    BilateralGridConfig cfg;
    cfg.per_image_adam = true;
    cfg.charbonnier_tv = true;

    // 1. Deep sunlit courtyard opening seen from dark corridor (y_in=0.15, gt=0.98) must jump past old +1.5 EV cap.
    {
        BilateralGrid grid(1, W, H, L, 100, cfg, BilateralGridParameterization::ExposureChroma);
        const Tensor in_t = Tensor::full({3, h, w}, 0.15f, Device::CUDA, DataType::Float32);
        const Tensor gt_t = Tensor::full({3, h, w}, 0.98f, Device::CUDA, DataType::Float32);
        const Tensor guide_t = Tensor::full({h, w}, 1.0f, Device::CUDA, DataType::Float32);
        const Tensor alpha_t = Tensor::full({h, w}, 1.0f, Device::CUDA, DataType::Float32);
        grid.initialize_image_exposure_from_luminance(0, in_t, gt_t, guide_t, alpha_t);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto gcpu = grid.grids().cpu().contiguous();
        const float cell_ev = gcpu.ptr<float>()[((L - 1) * H + 1) * W + 1];
        EXPECT_GT(cell_ev, 2.0f) << "Visit-1 cold-start must initialize clipped bright opening > +2.0 EV";
        EXPECT_LE(cell_ev, 3.05f) << "Visit-1 cold-start must stay clamped at +3.0 EV";
    }

    // 2. Mixed textured clipped courtyard (80% limestone 0.58 + 20% dark stone inlay 0.22,
    //    camera/WB-clipped GT = (0.992, 0.976, 0.929)) must exceed old arithmetic-mean +0.64 EV undershoot.
    {
        BilateralGrid grid(1, W, H, L, 100, cfg, BilateralGridParameterization::ExposureChroma);
        std::vector<float> in_h(3 * h * w);
        std::vector<float> gt_h(3 * h * w);
        for (int p = 0; p < h * w; ++p) {
            const float v = (p % 5 == 0) ? 0.22f : 0.58f;
            in_h[0 * h * w + p] = v;
            in_h[1 * h * w + p] = v;
            in_h[2 * h * w + p] = v;
            gt_h[0 * h * w + p] = 0.992f;
            gt_h[1 * h * w + p] = 0.976f;
            gt_h[2 * h * w + p] = 0.929f;
        }
        const Tensor in_t = Tensor::from_vector(in_h, {3, h, w}, Device::CUDA);
        const Tensor gt_t = Tensor::from_vector(gt_h, {3, h, w}, Device::CUDA);
        const Tensor guide_t = Tensor::full({h, w}, 1.0f, Device::CUDA, DataType::Float32);
        const Tensor alpha_t = Tensor::full({h, w}, 1.0f, Device::CUDA, DataType::Float32);
        grid.initialize_image_exposure_from_luminance(0, in_t, gt_t, guide_t, alpha_t);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto gcpu = grid.grids().cpu().contiguous();
        const float cell_ev = gcpu.ptr<float>()[((L - 1) * H + 1) * W + 1];
        EXPECT_GT(cell_ev, 0.95f)
            << "Per-pixel log-EV + highlight-clipping cold-start must overcome mixed-texture undershoot";
    }

    // 3. Genuine bright white wall (y_in=0.85, gt=0.97) stays mild without over-boosting.
    {
        BilateralGrid grid(1, W, H, L, 100, cfg, BilateralGridParameterization::ExposureChroma);
        const Tensor in_t = Tensor::full({3, h, w}, 0.85f, Device::CUDA, DataType::Float32);
        const Tensor gt_t = Tensor::full({3, h, w}, 0.97f, Device::CUDA, DataType::Float32);
        const Tensor guide_t = Tensor::full({h, w}, 0.5f, Device::CUDA, DataType::Float32);
        const Tensor alpha_t = Tensor::full({h, w}, 1.0f, Device::CUDA, DataType::Float32);
        grid.initialize_image_exposure_from_luminance(0, in_t, gt_t, guide_t, alpha_t);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto gcpu = grid.grids().cpu().contiguous();
        const float cell_ev = gcpu.ptr<float>()[(3 * H + 1) * W + 1];
        EXPECT_GT(cell_ev, 0.05f);
        EXPECT_LT(cell_ev, 0.30f) << "White wall cold-start must remain gentle";
    }

    // 4. UInt8 target (production nvJPEG path) matches Float32 target cold-start initialization.
    {
        BilateralGrid grid_f32(1, W, H, L, 100, cfg, BilateralGridParameterization::ExposureChroma);
        BilateralGrid grid_u8(1, W, H, L, 100, cfg, BilateralGridParameterization::ExposureChroma);
        const Tensor in_t = Tensor::full({3, h, w}, 0.15f, Device::CUDA, DataType::Float32);
        const Tensor gt_f32 = Tensor::full({3, h, w}, 250.0f / 255.0f, Device::CUDA, DataType::Float32);
        Tensor gt_u8 = Tensor::empty({3, h, w}, Device::CUDA, DataType::UInt8);
        const std::vector<uint8_t> gt_u8_h(static_cast<size_t>(3 * h * w), 250u);
        ASSERT_EQ(cudaMemcpy(gt_u8.ptr<uint8_t>(), gt_u8_h.data(), gt_u8_h.size(), cudaMemcpyHostToDevice), cudaSuccess);
        const Tensor guide_t = Tensor::full({h, w}, 1.0f, Device::CUDA, DataType::Float32);
        const Tensor alpha_t = Tensor::full({h, w}, 1.0f, Device::CUDA, DataType::Float32);
        grid_f32.initialize_image_exposure_from_luminance(0, in_t, gt_f32, guide_t, alpha_t);
        grid_u8.initialize_image_exposure_from_luminance(0, in_t, gt_u8, guide_t, alpha_t);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const float ev_f32 = grid_f32.grids().cpu().contiguous().ptr<float>()[((L - 1) * H + 1) * W + 1];
        const float ev_u8 = grid_u8.grids().cpu().contiguous().ptr<float>()[((L - 1) * H + 1) * W + 1];
        EXPECT_NEAR(ev_u8, ev_f32, 1e-4f) << "UInt8 target cold-start must match Float32";
    }

    // 5. bg_separate clipped bright opening (alpha=0.85, bg=1.0, observed gt=0.98): sum_gt_obs drives
    //    the 0.85->1.10 clipped-highlight ramp even after subtracting (1-alpha)*bg from y_gt.
    {
        BilateralGrid grid_bg(1, W, H, L, 100, cfg, BilateralGridParameterization::ExposureChroma);
        BilateralGrid grid_fg_only(1, W, H, L, 100, cfg, BilateralGridParameterization::ExposureChroma);
        const Tensor fg_in = Tensor::full({3, h, w}, 0.25f, Device::CUDA, DataType::Float32);
        const Tensor bg = Tensor::full({3, h, w}, 1.0f, Device::CUDA, DataType::Float32);
        const Tensor gt_obs = Tensor::full({3, h, w}, 0.98f, Device::CUDA, DataType::Float32);
        // Same foreground residual y_gt = 0.98 - 0.15*1.0 = 0.83, but observed luma is 0.83 (< 0.85 -> damp=0.85).
        const Tensor gt_sub = Tensor::full({3, h, w}, 0.83f, Device::CUDA, DataType::Float32);
        const Tensor guide_t = Tensor::full({h, w}, 1.0f, Device::CUDA, DataType::Float32);
        const Tensor alpha_t = Tensor::full({h, w}, 0.85f, Device::CUDA, DataType::Float32);
        grid_bg.initialize_image_exposure_from_luminance(0, fg_in, gt_obs, guide_t, alpha_t, {}, false, false, nullptr, bg);
        grid_fg_only.initialize_image_exposure_from_luminance(0, fg_in, gt_sub, guide_t, alpha_t);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const float ev_bg = grid_bg.grids().cpu().contiguous().ptr<float>()[((L - 1) * H + 1) * W + 1];
        const float ev_fg = grid_fg_only.grids().cpu().contiguous().ptr<float>()[((L - 1) * H + 1) * W + 1];
        EXPECT_NEAR(ev_bg / ev_fg, 1.10f / 0.85f, 0.03f)
            << "Clipped bg_separate opening must use observed y_gt_obs=0.98 for highlight ramp";
    }

    // 6. Negative-EV bright cell (y_in=1.50, gt=0.96 -> mean_ev < 0 with mean_gt_obs > 0.85) must retain
    //    conservative 0.85 damping rather than ramping to 1.10.
    {
        BilateralGrid grid(1, W, H, L, 100, cfg, BilateralGridParameterization::ExposureChroma);
        const Tensor in_t = Tensor::full({3, h, w}, 1.50f, Device::CUDA, DataType::Float32);
        const Tensor gt_t = Tensor::full({3, h, w}, 0.96f, Device::CUDA, DataType::Float32);
        const Tensor guide_t = Tensor::full({h, w}, 1.0f, Device::CUDA, DataType::Float32);
        const Tensor alpha_t = Tensor::full({h, w}, 1.0f, Device::CUDA, DataType::Float32);
        grid.initialize_image_exposure_from_luminance(0, in_t, gt_t, guide_t, alpha_t);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const float cell_ev = grid.grids().cpu().contiguous().ptr<float>()[((L - 1) * H + 1) * W + 1];
        const float raw_ev = std::log2((0.96f + 0.005f) / (1.50f + 0.005f));
        // Interior cell weight w=1024/(3*3)=~113.8 -> conf ~0.88; 0.85*conf*raw_ev vs 1.10*conf*raw_ev.
        EXPECT_GT(cell_ev, 0.92f * raw_ev)
            << "Negative-EV bright cell must NOT apply >0.85 highlight boost (got " << cell_ev << ", raw=" << raw_ev << ")";
        EXPECT_LT(cell_ev, 0.50f * raw_ev);
    }
}

TEST(Phase1PhotometricTest, PpispSaturatedHighlightSteAllowsCourtyardLiftAndDarkRecovery) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int L = 8;
    constexpr int H = 4;
    constexpr int W = 4;
    constexpr int h = 32;
    constexpr int w = 32;
    constexpr int kSteps = 35;
    const float inv_n = 1.0f / static_cast<float>(3 * h * w);

    auto make_grid_cfg = []() {
        BilateralGridConfig cfg;
        cfg.lr = 0.55;
        cfg.beta1 = 0.7;
        cfg.beta2 = 0.85;
        cfg.eps = 1e-6;
        cfg.warmup_steps = 0;
        cfg.final_lr_factor = 0.05;
        cfg.per_image_adam = true;
        cfg.charbonnier_tv = true;
        cfg.zero_prior_weight = 0.003f;
        return cfg;
    };

    auto make_identity_ppisp = []() {
        PPISP ppisp(kSteps);
        ppisp.register_frame(0, 0);
        ppisp.finalize();
        return ppisp;
    };

    // 0. Direct analytical check of ppisp_clamp_bwd_grad across all 5 branches on ClampMain,
    //    ClampAux, ClampAux + mask_aux_lt_one, and PPISP exposure_grad().
    {
        PPISP ppisp = make_identity_ppisp();
        // 5 pixels testing every branch on R (G=0.5, B=0.5 neutral in-range):
        //   p0: v=-0.2, g=+1.0 -> blocked (0.0)
        //   p1: v=-0.2, g=-1.0 -> restored (-1.0)
        //   p2: v= 0.5, g=+1.0 -> pass-through (+1.0)
        //   p3: v= 2.0, g=-1.0 -> blocked (0.0)
        //   p4: v= 2.0, g=+1.0 -> damped restoring (+0.10 / 2^2 = +0.025)
        constexpr int kN = 5;
        const std::vector<float> rgb_h = {
            -0.2f, -0.2f, 0.5f, 2.0f, 2.0f,
             0.5f,  0.5f, 0.5f, 0.5f, 0.5f,
             0.5f,  0.5f, 0.5f, 0.5f, 0.5f,
        };
        const std::vector<float> g_h = {
            +1.0f, -1.0f, +1.0f, -1.0f, +1.0f,
             0.0f,  0.0f,  0.0f,  0.0f,  0.0f,
             0.0f,  0.0f,  0.0f,  0.0f,  0.0f,
        };
        const std::array<float, kN> expected_r = {0.0f, -1.0f, 1.0f, 0.0f, 0.10f / 4.0f};
        const Tensor rgb = Tensor::from_vector(rgb_h, {3, 1, kN}, Device::CUDA);

        // ClampMain=true, ClampAux=true, mask_aux_lt_one=false
        {
            Tensor mg = Tensor::from_vector(g_h, {3, 1, kN}, Device::CUDA);
            Tensor ag = Tensor::from_vector(g_h, {3, 1, kN}, Device::CUDA);
            ppisp.zero_grad();
            ppisp.backward_dual_in_place(rgb, mg, ag, 0, 0,
                                         /*clamp_main=*/true, /*clamp_aux=*/true,
                                         /*accum_vignetting=*/false, /*mask_aux_lt_one=*/false);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto mv = mg.cpu().to_vector();
            const auto av = ag.cpu().to_vector();
            for (int p = 0; p < kN; ++p) {
                // Note: negative rgb_in is zeroed by color-correction lower clamp (p1: v=-0.2 < 0 -> grad_rgb_in=0).
                const float exp_in = (rgb_h[p] < 0.0f) ? 0.0f : expected_r[p];
                EXPECT_NEAR(mv[p], exp_in, 1e-5f) << "ClampMain p=" << p;
                EXPECT_NEAR(av[p], exp_in, 1e-5f) << "ClampAux p=" << p;
            }
            // exposure_grad = sum_p (v_p * grad_clamped_p * ln2) over positive pixels p2 (0.5*1) + p4 (2.0*0.025).
            constexpr float kLn2 = 0.6931471805599453f;
            const float expected_exp_grad = (0.5f * 1.0f + 2.0f * (0.10f / 4.0f)) * kLn2;
            EXPECT_NEAR(ppisp.exposure_grad().cpu().to_vector()[0], expected_exp_grad, 1e-4f);
        }

        // ClampAux=true + mask_aux_lt_one=true: p4 (v=2.0 >= 1.0) must be strictly zeroed on aux.
        {
            Tensor mg = Tensor::from_vector(g_h, {3, 1, kN}, Device::CUDA);
            Tensor ag = Tensor::from_vector(g_h, {3, 1, kN}, Device::CUDA);
            ppisp.zero_grad();
            ppisp.backward_dual_in_place(rgb, mg, ag, 0, 0,
                                         /*clamp_main=*/true, /*clamp_aux=*/true,
                                         /*accum_vignetting=*/false, /*mask_aux_lt_one=*/true);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto av = ag.cpu().to_vector();
            EXPECT_NEAR(av[2], 1.0f, 1e-5f);
            EXPECT_FLOAT_EQ(av[4], 0.0f);
        }
    }

    // 1. Mixed sunlit courtyard (80% bright limestone + 20% dark inlays) vs camera/WB-clipped GT (0.992, 0.976, 0.929).
    //    Unscaled PPISP clamp STE amplifies L1 sign(1 - gt) = +1 by 2^ev and pins ev around +0.75 EV, leaving
    //    dark inlays near 0.38; damped saturation STE must let BilateralGrid lift dark inlays > 0.85 with L1 < 0.06.
    {
        BilateralGrid grid(1, W, H, L, kSteps, make_grid_cfg(), BilateralGridParameterization::ExposureChroma);
        PPISP ppisp = make_identity_ppisp();
        std::vector<float> in_h(3 * h * w);
        std::vector<float> gt_h(3 * h * w);
        for (int p = 0; p < h * w; ++p) {
            const bool dark_inlay = (p % 5 == 0);
            in_h[0 * h * w + p] = dark_inlay ? 0.24f : 0.60f;
            in_h[1 * h * w + p] = dark_inlay ? 0.22f : 0.58f;
            in_h[2 * h * w + p] = dark_inlay ? 0.20f : 0.54f;
            gt_h[0 * h * w + p] = 0.992f;
            gt_h[1 * h * w + p] = 0.976f;
            gt_h[2 * h * w + p] = 0.929f;
        }
        const Tensor render = Tensor::from_vector(in_h, {3, h, w}, Device::CUDA);
        const Tensor gt = Tensor::from_vector(gt_h, {3, h, w}, Device::CUDA);
        const Tensor guide = Tensor::full({h, w}, 1.0f, Device::CUDA, DataType::Float32);
        const Tensor alpha = Tensor::full({h, w}, 1.0f, Device::CUDA, DataType::Float32);

        grid.initialize_image_exposure_from_luminance(0, render, gt, guide, alpha);
        Tensor lit, out;
        for (int s = 0; s < kSteps; ++s) {
            grid.apply_to(render, lit, 0, guide);
            ppisp.apply_to(lit, out, 0, 0, {}, /*clamp_without_crf=*/true);
            Tensor grad = (out - gt).sign() * inv_n;
            ppisp.zero_grad();
            ppisp.backward_in_place(lit, grad, 0, 0, /*clamp_without_crf=*/true, /*accum_vignetting=*/false);
            grid.zero_grad();
            grid.backward_in_place(render, grad, 0, guide);
            grid.step_image(0, 10.0f);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        grid.apply_to(render, lit, 0, guide);
        ppisp.apply_to(lit, out, 0, 0, {}, /*clamp_without_crf=*/true);
        const auto out_v = out.cpu().to_vector();
        double l1_sum = 0.0;
        double dark_g_sum = 0.0;
        int dark_cnt = 0;
        for (int p = 0; p < h * w; ++p) {
            for (int c = 0; c < 3; ++c) {
                l1_sum += std::fabs(out_v[static_cast<size_t>(c) * h * w + p] - gt_h[static_cast<size_t>(c) * h * w + p]);
            }
            if (p % 5 == 0) {
                dark_g_sum += out_v[static_cast<size_t>(1) * h * w + p];
                ++dark_cnt;
            }
        }
        const double mean_l1 = l1_sum / static_cast<double>(3 * h * w);
        const double dark_g_mean = dark_g_sum / static_cast<double>(dark_cnt);
        EXPECT_GT(dark_g_mean, 0.85) << "Dark courtyard inlays stayed unsaturated (mean G=" << dark_g_mean << ")";
        EXPECT_LT(mean_l1, 0.06) << "Clipped courtyard L1 stayed too high (" << mean_l1 << ")";
    }

    // 2. Mistakenly saturated dark patch (init +2.5 EV, render=0.50, gt=0.30) must still recover cleanly.
    {
        BilateralGrid grid(1, W, H, L, kSteps, make_grid_cfg(), BilateralGridParameterization::ExposureChroma);
        PPISP ppisp = make_identity_ppisp();
        {
            auto cg = grid.grids().contiguous();
            float* ch0 = cg.ptr<float>();
            const size_t spatial = static_cast<size_t>(L) * H * W;
            for (size_t i = 0; i < spatial; ++i)
                ch0[i] = 2.5f;
            grid.grids().copy_from(cg);
        }
        const Tensor render = Tensor::full({3, h, w}, 0.50f, Device::CUDA, DataType::Float32);
        const Tensor gt = Tensor::full({3, h, w}, 0.30f, Device::CUDA, DataType::Float32);
        const Tensor guide = Tensor::full({h, w}, 0.5f, Device::CUDA, DataType::Float32);
        Tensor lit, out;
        for (int s = 0; s < kSteps; ++s) {
            grid.apply_to(render, lit, 0, guide);
            ppisp.apply_to(lit, out, 0, 0, {}, /*clamp_without_crf=*/true);
            Tensor grad = (out - gt).sign() * inv_n;
            ppisp.zero_grad();
            ppisp.backward_in_place(lit, grad, 0, 0, /*clamp_without_crf=*/true, /*accum_vignetting=*/false);
            grid.zero_grad();
            grid.backward_in_place(render, grad, 0, guide);
            grid.step_image(0, 10.0f);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        grid.apply_to(render, lit, 0, guide);
        ppisp.apply_to(lit, out, 0, 0, {}, /*clamp_without_crf=*/true);
        const auto out_v = out.cpu().to_vector();
        double mean_out = 0.0;
        for (float v : out_v)
            mean_out += v;
        mean_out /= static_cast<double>(out_v.size());
        EXPECT_NEAR(mean_out, 0.30, 0.04) << "Mistakenly saturated dark patch failed to recover";
    }

    // 3. Genuine bright white wall (0.90/0.82 -> 0.96/0.88) stays accurate with no overexposure blowout.
    {
        BilateralGrid grid(1, W, H, L, kSteps, make_grid_cfg(), BilateralGridParameterization::ExposureChroma);
        PPISP ppisp = make_identity_ppisp();
        std::vector<float> in_h(3 * h * w);
        std::vector<float> gt_h(3 * h * w);
        for (int p = 0; p < h * w; ++p) {
            const bool hi = (p % 2 == 0);
            in_h[0 * h * w + p] = hi ? 0.90f : 0.82f;
            in_h[1 * h * w + p] = hi ? 0.89f : 0.81f;
            in_h[2 * h * w + p] = hi ? 0.87f : 0.79f;
            gt_h[0 * h * w + p] = hi ? 0.96f : 0.88f;
            gt_h[1 * h * w + p] = hi ? 0.95f : 0.87f;
            gt_h[2 * h * w + p] = hi ? 0.93f : 0.85f;
        }
        const Tensor render = Tensor::from_vector(in_h, {3, h, w}, Device::CUDA);
        const Tensor gt = Tensor::from_vector(gt_h, {3, h, w}, Device::CUDA);
        const Tensor guide = Tensor::full({h, w}, 0.5f, Device::CUDA, DataType::Float32);
        const Tensor alpha = Tensor::full({h, w}, 1.0f, Device::CUDA, DataType::Float32);

        grid.initialize_image_exposure_from_luminance(0, render, gt, guide, alpha);
        Tensor lit, out;
        for (int s = 0; s < kSteps; ++s) {
            grid.apply_to(render, lit, 0, guide);
            ppisp.apply_to(lit, out, 0, 0, {}, /*clamp_without_crf=*/true);
            Tensor grad = (out - gt).sign() * inv_n;
            ppisp.zero_grad();
            ppisp.backward_in_place(lit, grad, 0, 0, /*clamp_without_crf=*/true, /*accum_vignetting=*/false);
            grid.zero_grad();
            grid.backward_in_place(render, grad, 0, guide);
            grid.step_image(0, 10.0f);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        grid.apply_to(render, lit, 0, guide);
        ppisp.apply_to(lit, out, 0, 0, {}, /*clamp_without_crf=*/true);
        const auto out_v = out.cpu().to_vector();
        double l1_sum = 0.0;
        for (size_t i = 0; i < out_v.size(); ++i) {
            l1_sum += std::fabs(out_v[i] - gt_h[i]);
        }
        const double mean_l1 = l1_sum / static_cast<double>(out_v.size());
        EXPECT_LT(mean_l1, 0.02) << "Bright white wall drifted or blew out (L1=" << mean_l1 << ")";
    }
}

TEST(Phase1PhotometricTest, MaskedFusedSSIMBrightIsolatedPixelFiniteAndMatchesFD) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;

    constexpr int kH = 16;
    constexpr int kW = 16;
    std::vector<float> mask_h(static_cast<size_t>(kH * kW), 0.0f);
    mask_h[8 * kW + 8] = 1.0f; // single isolated kept pixel -> inv_window ~= 15.26
    const Tensor mask = Tensor::from_vector(mask_h, {static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA);

    // 1) Bright unclamped isolated pixel: previously overflowed FP16 dm_dmu1 (> 65504 -> Inf/NaN),
    //    and high constant brightness (e.g. 250.7f / 1024.3f) suffered FP32 covariance cancellation
    //    violating Cauchy-Schwarz and overflowing FP16 dm_dsigma1_sq to +/-Inf.
    {
        MaskedFusedL1SSIMWorkspace ws;
        const std::array<std::pair<float, float>, 4> bright_pairs = {{
            {8.0f, 1.5f},
            {60.0f, 1.0f},
            {250.7f, 250.7f},
            {1024.3f, 1024.3f},
        }};
        for (const auto& [p_val, g_val] : bright_pairs) {
            const Tensor pred = Tensor::full({1, 3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, p_val, Device::CUDA);
            const Tensor gt = Tensor::full({1, 3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, g_val, Device::CUDA);
            auto [loss, ctx] = masked_fused_l1_ssim_forward(pred, gt, mask, 0.2f, ws);
            const Tensor grad = masked_fused_l1_ssim_backward(ctx, ws);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            const float loss_val = loss.cpu().item<float>();
            EXPECT_TRUE(std::isfinite(loss_val)) << "Non-finite loss at p=" << p_val << " g=" << g_val;
            if (p_val == g_val) {
                EXPECT_NEAR(loss_val, 0.0f, 1.0e-3f) << "Identical bright isolated pixel loss drifted at v=" << p_val;
            }
            for (float g : grad.cpu().contiguous().to_vector()) {
                ASSERT_TRUE(std::isfinite(g))
                    << "Masked fused L1+SSIM backward produced non-finite gradient at p=" << p_val << " g=" << g_val;
            }
        }
    }

    // 2) Finite-difference parity on textured small masked patch (verifies 1/16 forward & *16 backward parity).
    {
        MaskedFusedL1SSIMWorkspace ws;
        std::vector<float> mask2_h(static_cast<size_t>(kH * kW), 0.0f);
        mask2_h[8 * kW + 8] = 1.0f;
        mask2_h[8 * kW + 9] = 1.0f;
        const Tensor mask2 = Tensor::from_vector(mask2_h, {static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA);

        std::vector<float> p_base(3u * kH * kW, 0.4f);
        std::vector<float> g_base(3u * kH * kW, 0.3f);
        p_base[8 * kW + 8] = 1.6f;
        p_base[8 * kW + 9] = 0.5f;
        g_base[8 * kW + 8] = 0.9f;
        g_base[8 * kW + 9] = 0.2f;
        const Tensor pred = Tensor::from_vector(p_base, {1, 3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA);
        const Tensor gt = Tensor::from_vector(g_base, {1, 3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA);
        auto [loss0, ctx0] = masked_fused_l1_ssim_forward(pred, gt, mask2, 0.2f, ws);
        const Tensor grad = masked_fused_l1_ssim_backward(ctx0, ws);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto grad_v = grad.cpu().contiguous().to_vector();
        const float analytic = grad_v[8 * kW + 8];
        EXPECT_TRUE(std::isfinite(analytic));

        constexpr float kEps = 1.0e-3f;
        std::vector<float> p_plus = p_base;
        std::vector<float> p_minus = p_base;
        p_plus[8 * kW + 8] += kEps;
        p_minus[8 * kW + 8] -= kEps;
        auto [lp, ctxp] = masked_fused_l1_ssim_forward(
            Tensor::from_vector(p_plus, {1, 3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA),
            gt, mask2, 0.2f, ws);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const float lp_val = lp.cpu().item<float>();
        auto [lm, ctxm] = masked_fused_l1_ssim_forward(
            Tensor::from_vector(p_minus, {1, 3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA),
            gt, mask2, 0.2f, ws);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const float lm_val = lm.cpu().item<float>();
        const float fd = (lp_val - lm_val) / (2.0f * kEps);
        EXPECT_NEAR(analytic, fd, 2.0e-3f) << "Masked fused SSIM gradient must match finite difference";
    }

    // 3) Constant bright field: FP32 out1 - mu1^2 cancellation must not make variance negative.
    {
        MaskedFusedL1SSIMWorkspace ws;
        const Tensor all_ones = Tensor::ones({static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA);
        for (const float bright : {64.1f, 250.7f, 1024.3f}) {
            const Tensor pred = Tensor::full({1, 3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, bright, Device::CUDA);
            auto [loss, ctx] = masked_fused_l1_ssim_forward(pred, pred, all_ones, 0.2f, ws);
            const Tensor grad = masked_fused_l1_ssim_backward(ctx, ws);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const float loss_val = loss.cpu().item<float>();
            EXPECT_TRUE(std::isfinite(loss_val));
            EXPECT_GE(loss_val, -1.0e-3f);
            EXPECT_LE(loss_val, 1.0e-2f) << "Identical bright constant fields must have ~0 loss at v=" << bright;
            for (float g : grad.cpu().contiguous().to_vector()) {
                EXPECT_TRUE(std::isfinite(g));
            }
        }
    }
}

TEST(Phase1PhotometricTest, BilateralGridEvZeroPriorAndDepthCurvatureNotchSuppression) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int L = 8;
    constexpr int H = 4;
    constexpr int W = 4;
    BilateralGridConfig cfg;
    cfg.lr = 0.25;
    cfg.beta1 = 0.7;
    cfg.beta2 = 0.85;
    cfg.eps = 1e-6;
    cfg.warmup_steps = 0;
    cfg.final_lr_factor = 0.05;
    cfg.per_image_adam = true;
    cfg.charbonnier_tv = true;
    cfg.zero_prior_weight = 0.012f;

    // 1. Finite-difference gradient parity across ALL L=0..7 stencil positions (endpoints, li=1, interior, li=L-2)
    //    covering negative EV, positive EV, range barrier, depth curvature, and chroma channels.
    {
        BilateralGrid grid(1, W, H, L, 200, cfg, BilateralGridParameterization::ExposureChroma);
        auto& host_grids = grid.grids();
        auto cpu_g = host_grids.contiguous();
        float* ptr = cpu_g.ptr<float>();
        const size_t spatial = static_cast<size_t>(L) * H * W;
        const std::array<float, L> col_evs = {-0.3f, -1.8f, -4.6f, -3.2f, -4.9f, -1.1f, +2.4f, +4.3f};
        for (int z = 0; z < L; ++z) {
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const size_t off = (static_cast<size_t>(z) * H + y) * W + x;
                    ptr[0 * spatial + off] = col_evs[static_cast<size_t>(z)] + 0.12f * static_cast<float>(x - y);
                    ptr[2 * spatial + off] = 0.08f * std::sin(static_cast<float>(off) * 0.41f);
                }
            }
        }
        host_grids.copy_from(cpu_g);

        constexpr float kTvWeight = 10.0f;
        grid.zero_grad();
        grid.tv_backward(kTvWeight, 0);
        const Tensor tv_grad_cpu = grid.grad_slice().cpu().contiguous();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        constexpr float kEps = 1e-3f;
        std::vector<size_t> probe_indices;
        for (int z = 0; z < L; ++z) {
            probe_indices.push_back(static_cast<size_t>((z * H + 1) * W + 2));
        }
        probe_indices.push_back(2 * spatial + (3 * H + 2) * W + 1);
        for (const size_t idx : probe_indices) {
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
            EXPECT_NEAR(tv_grad_cpu.ptr<float>()[idx], fd, std::max(2e-3f, 5e-3f * std::fabs(fd)))
                << "idx=" << idx;
        }
    }

    // 2. Mid-depth notch [0, 0, -4.5, -4.5, 0, 0, 0, 0] incurs substantially higher penalty than a
    //    monotonic linear depth ramp of the same total drop [0, -0.64, ..., -4.5], and unsupported
    //    deep-negative EV cells relax cleanly back toward 0 EV instead of stalling below Adam eps.
    {
        BilateralGrid notch_grid(1, W, H, L, 200, cfg, BilateralGridParameterization::ExposureChroma);
        BilateralGrid ramp_grid(1, W, H, L, 200, cfg, BilateralGridParameterization::ExposureChroma);
        auto cn = notch_grid.grids().contiguous();
        auto cr = ramp_grid.grids().contiguous();
        for (int z = 0; z < L; ++z) {
            const float notch_v = (z == 2 || z == 3) ? -4.5f : 0.0f;
            const float ramp_v = -4.5f * static_cast<float>(z) / static_cast<float>(L - 1);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const size_t off = (static_cast<size_t>(z) * H + y) * W + x;
                    cn.ptr<float>()[off] = notch_v;
                    cr.ptr<float>()[off] = ramp_v;
                }
            }
        }
        notch_grid.grids().copy_from(cn);
        ramp_grid.grids().copy_from(cr);

        const float loss_notch = notch_grid.tv_loss_gpu(0).item();
        const float loss_ramp = ramp_grid.tv_loss_gpu(0).item();
        EXPECT_GT(loss_notch, 3.0f * loss_ramp)
            << "Mid-depth EV notch must be penalized much harder than a monotonic ramp (notch="
            << loss_notch << ", ramp=" << loss_ramp << ")";

        // Pure TV + EV-space zero_prior steps must relax the unsupported -4.5 EV notch cleanly toward 0.
        for (int s = 0; s < 20; ++s) {
            notch_grid.zero_grad();
            notch_grid.step_image(0, 10.0f);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto relaxed = notch_grid.grids().cpu().contiguous();
        const float notch_after = relaxed.ptr<float>()[(2 * H + 1) * W + 1];
        EXPECT_GT(notch_after, -1.5f)
            << "Unsupported mid-depth -4.5 EV notch must relax back toward 0 EV (got " << notch_after << ")";

        // Even a uniform -4.5 EV slice (zero spatial/depth TV) must relax under EV-space zero_prior
        // rather than stalling below Adam eps=1e-6 as gain-space zero_prior did.
        BilateralGrid flat_neg(1, W, H, L, 200, cfg, BilateralGridParameterization::ExposureChroma);
        {
            auto cf = flat_neg.grids().contiguous();
            const size_t spatial = static_cast<size_t>(L) * H * W;
            for (size_t i = 0; i < spatial; ++i)
                cf.ptr<float>()[i] = -4.5f;
            flat_neg.grids().copy_from(cf);
        }
        for (int s = 0; s < 10; ++s) {
            flat_neg.zero_grad();
            flat_neg.step_image(0, 10.0f);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const float flat_after = flat_neg.grids().cpu().contiguous().ptr<float>()[0];
        EXPECT_GT(flat_after, -3.0f)
            << "EV-space zero_prior must relax uniform -4.5 EV slice toward 0 EV (got " << flat_after << ")";
    }
}

TEST(Phase1PhotometricTest, PpispVisitOneScalarExposureInitExcludesExtremesAndHonorsMask) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int h = 32;
    constexpr int w = 32;

    // 1. Midtone +1.0 EV scene with embedded pitch-black tunnel mouth (y_gt=0.005) and clipped bright
    //    doorway (y_gt=0.99): scalar PPISP cold-start must ignore both extremes and track midtone ~+0.75 EV.
    {
        PPISP ppisp(100);
        ppisp.register_frame(0, 0);
        ppisp.finalize();
        EXPECT_EQ(ppisp.frame_step_count(0), 0);

        std::vector<float> in_h(3 * h * w, 0.20f);
        std::vector<float> gt_h(3 * h * w, 0.40f);
        std::vector<float> alpha_h(h * w, 1.0f);
        std::vector<uint8_t> mask_h(h * w, 255u);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t p = static_cast<size_t>(y) * w + x;
                if (y < 8 && x < 8) {
                    // Pitch-black shadow/tunnel mouth -> excluded (< 0.02).
                    for (int c = 0; c < 3; ++c)
                        gt_h[c * h * w + p] = 0.005f;
                } else if (y < 8 && x >= 8 && x < 16) {
                    // Clipped bright doorway -> excluded (> 0.95).
                    for (int c = 0; c < 3; ++c)
                        gt_h[c * h * w + p] = 0.99f;
                } else if (y < 8 && x >= 16 && x < 24) {
                    // Sky mask band -> excluded in SegmentAndIgnore.
                    mask_h[p] = 128u;
                    for (int c = 0; c < 3; ++c)
                        gt_h[c * h * w + p] = 0.05f;
                } else if (y < 8 && x >= 24) {
                    // Low-alpha hole -> excluded (< 0.80).
                    alpha_h[p] = 0.2f;
                    for (int c = 0; c < 3; ++c)
                        gt_h[c * h * w + p] = 0.05f;
                }
            }
        }
        const Tensor in_t = Tensor::from_vector(in_h, {3, h, w}, Device::CUDA);
        const Tensor gt_t = Tensor::from_vector(gt_h, {3, h, w}, Device::CUDA);
        const Tensor alpha_t = Tensor::from_vector(alpha_h, {h, w}, Device::CUDA);
        Tensor mask_t = Tensor::empty({h, w}, Device::CUDA, DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(mask_t.ptr<uint8_t>(), mask_h.data(), h * w, cudaMemcpyHostToDevice), cudaSuccess);

        ppisp.initialize_frame_exposure_from_luminance(0, in_t, gt_t, alpha_t, mask_t, true, false);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_TRUE(ppisp.is_frame_exposure_initialized(0));
        const float ev = ppisp.exposure_params().cpu().to_vector()[0];
        // log2((0.405)/(0.205)) = 0.982 EV; 768 pixels -> conf = 768/(768+256) = 0.75; 0.75*0.75*0.982 ~= 0.55 EV.
        EXPECT_GT(ev, 0.48f);
        EXPECT_LT(ev, 0.65f);
    }

    // 2. UInt8 target matches Float32, and composite render (I_fg + (1-alpha)*I_bg) recovers
    //    exact non-zero +1.0 EV and -1.0 EV under bg_separate (where PPISP scales fg + bg jointly).
    {
        PPISP ppisp_f32(100), ppisp_u8(100), ppisp_bg_pos(100), ppisp_bg_neg(100);
        for (PPISP* p : {&ppisp_f32, &ppisp_u8, &ppisp_bg_pos, &ppisp_bg_neg}) {
            p->register_frame(0, 0);
            p->finalize();
            EXPECT_FALSE(p->is_frame_exposure_initialized(0));
        }

        const Tensor in_t = Tensor::full({3, h, w}, 0.40f, Device::CUDA, DataType::Float32);
        const Tensor gt_f32 = Tensor::full({3, h, w}, 51.0f / 255.0f, Device::CUDA, DataType::Float32);
        Tensor gt_u8 = Tensor::empty({3, h, w}, Device::CUDA, DataType::UInt8);
        const std::vector<uint8_t> gt_u8_h(static_cast<size_t>(3 * h * w), 51u);
        ASSERT_EQ(cudaMemcpy(gt_u8.ptr<uint8_t>(), gt_u8_h.data(), gt_u8_h.size(), cudaMemcpyHostToDevice), cudaSuccess);
        const Tensor alpha_t = Tensor::full({h, w}, 1.0f, Device::CUDA, DataType::Float32);

        ppisp_f32.initialize_frame_exposure_from_luminance(0, in_t, gt_f32, alpha_t);
        ppisp_u8.initialize_frame_exposure_from_luminance(0, in_t, gt_u8, alpha_t);

        // Composite render with bright skybox bg=0.90 and alpha=0.85: scene_lit = 0.85*0.25 + 0.15*0.90 = 0.3475.
        constexpr float kSceneLit = 0.85f * 0.25f + 0.15f * 0.90f;
        const Tensor comp_in = Tensor::full({3, h, w}, kSceneLit, Device::CUDA, DataType::Float32);
        const Tensor gt_pos = Tensor::full({3, h, w}, 2.0f * kSceneLit, Device::CUDA, DataType::Float32);
        const Tensor gt_neg = Tensor::full({3, h, w}, 0.5f * kSceneLit, Device::CUDA, DataType::Float32);
        const Tensor alpha_85 = Tensor::full({h, w}, 0.85f, Device::CUDA, DataType::Float32);
        ppisp_bg_pos.initialize_frame_exposure_from_luminance(0, comp_in, gt_pos, alpha_85);
        ppisp_bg_neg.initialize_frame_exposure_from_luminance(0, comp_in, gt_neg, alpha_85);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const float ev_f32 = ppisp_f32.exposure_params().cpu().to_vector()[0];
        const float ev_u8 = ppisp_u8.exposure_params().cpu().to_vector()[0];
        const float ev_pos = ppisp_bg_pos.exposure_params().cpu().to_vector()[0];
        const float ev_neg = ppisp_bg_neg.exposure_params().cpu().to_vector()[0];
        EXPECT_NEAR(ev_u8, ev_f32, 1e-4f);
        EXPECT_LT(ev_f32, -0.45f);
        // Weight w = 0.85 * 1024 = 870.4 -> conf = 870.4 / (870.4 + 256) = 0.7727 -> 0.75 * conf * +/-1.0 ~= +/-0.57 EV.
        EXPECT_NEAR(ev_pos, +0.57f, 0.04f);
        EXPECT_NEAR(ev_neg, -0.57f, 0.04f);
    }

    // 3. Mid-epoch checkpoint resume (0 < step < num_frames) marks frames as initialized so
    //    previously trained PPISP exposure is never clobbered even when step / num_frames == 0.
    {
        PPISP src(100);
        src.register_frame(0, 0);
        src.register_frame(1, 0);
        src.register_frame(2, 0);
        src.finalize();
        const Tensor in_t = Tensor::full({3, h, w}, 0.25f, Device::CUDA, DataType::Float32);
        const Tensor gt_t = Tensor::full({3, h, w}, 0.50f, Device::CUDA, DataType::Float32);
        src.initialize_frame_exposure_from_luminance(0, in_t, gt_t);
        src.scheduler_step(); // step_ = 1 < num_frames_ = 3
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::stringstream ss;
        src.serialize(ss);

        PPISP restored(100);
        restored.deserialize(ss);
        EXPECT_EQ(restored.frame_step_count(0), 0);
        EXPECT_TRUE(restored.is_frame_exposure_initialized(0));
        EXPECT_TRUE(restored.is_frame_exposure_initialized(1));
        EXPECT_TRUE(restored.is_frame_exposure_initialized(2));
        EXPECT_GT(restored.exposure_params().cpu().to_vector()[0], 0.5f);
    }
}

TEST(Phase1PhotometricTest, LinearLightPpispSoftKneeInvertAndDualVjp) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int h = 4;
    constexpr int w = 4;
    constexpr size_t hw = static_cast<size_t>(h * w);

    PPISPConfig cfg;
    cfg.linear_light = true;
    cfg.direct_frame_lr = true;
    cfg.lr = 0.05;
    cfg.warmup_steps = 0;

    PPISP ppisp(100, cfg);
    ppisp.register_frame(0, 0);
    ppisp.finalize();
    EXPECT_TRUE(ppisp.get_config().linear_light);

    // Non-trivial +1.8 EV lift + vignette + chroma so pixels span dark toe, midtones, and > 0.92 soft knee.
    {
        auto exp_t = Tensor::from_vector({1.8f}, {1}, Device::CUDA);
        ppisp.exposure_params().copy_(exp_t);
        auto col_cpu = ppisp.color_params().cpu().contiguous();
        float* cp = col_cpu.ptr<float>();
        cp[0] = 0.35f;
        cp[1] = -0.20f;
        cp[2] = -0.15f;
        cp[3] = 0.25f;
        ppisp.color_params().copy_(col_cpu.cuda());
    }

    std::vector<float> rgb_h(3 * hw);
    for (size_t i = 0; i < hw; ++i) {
        const float t = static_cast<float>(i + 1) / static_cast<float>(hw + 1); // (0.058 .. 0.941)
        rgb_h[0 * hw + i] = 0.02f + 0.90f * t;
        rgb_h[1 * hw + i] = 0.04f + 0.80f * t;
        rgb_h[2 * hw + i] = 0.01f + 0.70f * t;
    }
    const Tensor rgb_in = Tensor::from_vector(rgb_h, {3, h, w}, Device::CUDA);
    Tensor out;
    ppisp.apply_to(rgb_in, out, 0, 0, {}, true);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto out_v = out.cpu().to_vector();

    // Soft knee keeps output strictly inside [0, 1) with smooth headroom above 0.92 sRGB.
    bool has_above_knee = false;
    for (const float v : out_v) {
        EXPECT_GE(v, 0.0f);
        EXPECT_LT(v, 1.0f);
        if (v > 0.93f)
            has_above_knee = true;
    }
    EXPECT_TRUE(has_above_knee);

    // invert_to recovers pre-ISP sRGB radiance across toe, midtone, and soft-knee shoulder (up to 0.99 cap).
    Tensor inv_out;
    ppisp.invert_to(out, inv_out, 0, 0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto inv_v = inv_out.cpu().to_vector();
    for (size_t i = 0; i < 3 * hw; ++i) {
        if (out_v[i] < 0.985f) {
            EXPECT_NEAR(inv_v[i], rgb_h[i], 2.5e-3f) << "invert mismatch at " << i << " out=" << out_v[i];
        }
    }

    // Finite-difference VJP verification of backward_dual_in_place (main + aux) across toe & soft knee!
    std::vector<float> g_main_h(3 * hw), g_aux_h(3 * hw);
    for (size_t i = 0; i < 3 * hw; ++i) {
        g_main_h[i] = 0.13f * std::sin(0.7f * static_cast<float>(i) + 0.3f);
        g_aux_h[i] = 0.19f * std::cos(0.5f * static_cast<float>(i) - 0.2f);
    }
    Tensor g_main = Tensor::from_vector(g_main_h, {3, h, w}, Device::CUDA);
    Tensor g_aux = Tensor::from_vector(g_aux_h, {3, h, w}, Device::CUDA);
    ppisp.zero_grad();
    ppisp.backward_dual_in_place(
        rgb_in, g_main, g_aux, 0, 0,
        /*clamp_main=*/true, /*clamp_aux=*/false, /*accum_vignetting=*/true, /*mask_aux_lt_one=*/true);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto d_main = g_main.cpu().to_vector();
    const auto d_aux = g_aux.cpu().to_vector();

    constexpr float kEps = 2.0e-4f;
    for (const size_t probe : {size_t{0}, size_t{5}, size_t{15}, size_t{hw + 14}, size_t{2 * hw + 15}}) {
        auto plus_h = rgb_h;
        auto minus_h = rgb_h;
        plus_h[probe] += kEps;
        minus_h[probe] -= kEps;
        Tensor out_p, out_m;
        ppisp.apply_to(Tensor::from_vector(plus_h, {3, h, w}, Device::CUDA), out_p, 0, 0, {}, true);
        ppisp.apply_to(Tensor::from_vector(minus_h, {3, h, w}, Device::CUDA), out_m, 0, 0, {}, true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto vp = out_p.cpu().to_vector();
        const auto vm = out_m.cpu().to_vector();
        double fd_main = 0.0;
        double fd_aux = 0.0;
        for (size_t k = 0; k < 3 * hw; ++k) {
            const double dout = (static_cast<double>(vp[k]) - static_cast<double>(vm[k])) / (2.0 * kEps);
            fd_main += dout * static_cast<double>(g_main_h[k]);
            fd_aux += dout * static_cast<double>(g_aux_h[k]);
        }
        EXPECT_NEAR(d_main[probe], static_cast<float>(fd_main), 1.5e-3f) << "main VJP probe=" << probe;
        EXPECT_NEAR(d_aux[probe], static_cast<float>(fd_aux), 1.5e-3f) << "aux VJP probe=" << probe;
    }

    // Checkpoint round-trip preserves linear_light = true, while default legacy checkpoint decodes false.
    {
        std::stringstream ss;
        ppisp.serialize(ss);
        PPISP loaded(100);
        EXPECT_FALSE(loaded.get_config().linear_light);
        loaded.deserialize(ss);
        EXPECT_TRUE(loaded.get_config().linear_light);

        PPISP legacy(100);
        legacy.register_frame(0, 0);
        legacy.finalize();
        std::stringstream ss_leg;
        legacy.serialize(ss_leg);
        PPISP loaded_leg(100, cfg);
        loaded_leg.deserialize(ss_leg);
        EXPECT_FALSE(loaded_leg.get_config().linear_light);
    }
}

TEST(Phase1PhotometricTest, UnpremultipliedLinearLightBilateralGridPairVjpAndResidualSnrObsWeight) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int L = 4, H = 3, W = 3;
    constexpr int h = 4, w = 5;
    constexpr size_t hw = static_cast<size_t>(h * w);

    BilateralGridConfig cfg;
    cfg.linear_light = true;
    cfg.charbonnier_tv = true;
    cfg.per_image_adam = true;
    cfg.lr = 0.05;
    cfg.warmup_steps = 0;

    BilateralGrid g1(1, W, H, L, 100, cfg);
    BilateralGrid g2(1, W, H, L, 100, cfg);
    g1.enable_frame_modulation(1);

    // Populate non-zero exposure + chroma on both grids.
    for (int which = 0; which < 2; ++which) {
        auto& hg = (which == 0 ? g1 : g2).grids();
        float* p = hg.ptr<float>();
        for (size_t i = 0; i < hg.numel(); ++i) {
            p[i] = 0.18f * std::sin(0.37f * static_cast<float>(i + 1 + which * 17));
        }
    }

    std::vector<float> fg_h(3 * hw), bg_h(3 * hw), alpha_h(hw), guide1_h(hw), guide2_h(hw);
    std::vector<float> g_main_h(3 * hw), g_aux_h(3 * hw);
    for (size_t i = 0; i < hw; ++i) {
        const float a = 0.20f + 0.70f * (static_cast<float>(i) / static_cast<float>(hw - 1));
        alpha_h[i] = a;
        fg_h[0 * hw + i] = a * (0.12f + 0.50f * (static_cast<float>(i % 5) / 4.0f));
        fg_h[1 * hw + i] = a * (0.20f + 0.40f * (static_cast<float>(i / 5) / 3.0f));
        fg_h[2 * hw + i] = a * (0.08f + 0.55f * (static_cast<float>((i * 3) % 7) / 6.0f));
        bg_h[0 * hw + i] = 0.75f;
        bg_h[1 * hw + i] = 0.85f;
        bg_h[2 * hw + i] = 0.95f;
        guide1_h[i] = static_cast<float>(i) / static_cast<float>(hw - 1);
        guide2_h[i] = 1.0f - 0.8f * guide1_h[i];
        for (int c = 0; c < 3; ++c) {
            const size_t k = static_cast<size_t>(c) * hw + i;
            g_main_h[k] = 0.17f * std::sin(0.61f * static_cast<float>(k) + 0.2f);
            g_aux_h[k] = 0.11f * std::cos(0.43f * static_cast<float>(k) - 0.4f);
        }
    }
    const Tensor fg_t = Tensor::from_vector(fg_h, {3, h, w}, Device::CUDA);
    const Tensor bg_t = Tensor::from_vector(bg_h, {3, h, w}, Device::CUDA);
    const Tensor alpha_t = Tensor::from_vector(alpha_h, {h, w}, Device::CUDA);
    const Tensor guide1_t = Tensor::from_vector(guide1_h, {h, w}, Device::CUDA);
    const Tensor guide2_t = Tensor::from_vector(guide2_h, {h, w}, Device::CUDA);
    const Tensor obs_ones = Tensor::full({h, w}, 1.0f, Device::CUDA, DataType::Float32);

    // 1) Fused pair forward/backward vs sequential forward/backward parity + finite-difference VJP!
    Tensor pair_out;
    BilateralGrid::apply_pair_to(
        g1, 0, guide1_t, g2, 0, guide2_t, fg_t, pair_out,
        {}, -1, 0, nullptr, nullptr, bg_t, alpha_t, nullptr);

    Tensor seq_mid, seq_fg_out, seq_out = Tensor::empty({3, h, w}, Device::CUDA, DataType::Float32);
    g1.apply_to(fg_t, seq_mid, 0, guide1_t, 0, nullptr, nullptr, nullptr, nullptr, alpha_t);
    g2.apply_to(seq_mid, seq_fg_out, 0, guide2_t, -1, nullptr, nullptr, nullptr, nullptr, alpha_t);
    kernels::launch_recomposite_background_chw(
        seq_fg_out.ptr<float>(), bg_t.ptr<float>(), alpha_t.ptr<float>(), seq_out.ptr<float>(), h, w, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto pair_v = pair_out.cpu().to_vector();
    const auto seq_v = seq_out.cpu().to_vector();
    for (size_t k = 0; k < 3 * hw; ++k) {
        EXPECT_NEAR(pair_v[k], seq_v[k], 1.0e-5f) << "pair vs seq forward mismatch at " << k;
    }

    Tensor gm_pair = Tensor::from_vector(g_main_h, {3, h, w}, Device::CUDA);
    const Tensor ga_pair = Tensor::from_vector(g_aux_h, {3, h, w}, Device::CUDA);
    Tensor grad_alpha_pair = Tensor::zeros({h, w}, Device::CUDA, DataType::Float32);
    g1.zero_grad();
    g2.zero_grad();
    BilateralGrid::backward_pair_in_place(
        g1, 0, guide1_t, g2, 0, guide2_t,
        fg_t, gm_pair, ga_pair, 0,
        bg_t, obs_ones, &grad_alpha_pair, false, alpha_t);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto dfg_pair = gm_pair.cpu().to_vector();
    const auto dalpha_pair = grad_alpha_pair.cpu().to_vector();
    const auto dg1_pair = g1.grad_slice().cpu().to_vector();
    const auto dg2_pair = g2.grad_slice().cpu().to_vector();

    // Sequential backward + bg alpha correction must telescope identically to fused pair!
    Tensor gm_seq = Tensor::from_vector(g_main_h, {3, h, w}, Device::CUDA);
    Tensor ga_seq = Tensor::from_vector(g_aux_h, {3, h, w}, Device::CUDA);
    Tensor g_scene_tot = gm_seq.add(ga_seq).contiguous();
    Tensor grad_alpha_seq = Tensor::zeros({h, w}, Device::CUDA, DataType::Float32);
    g1.zero_grad();
    g2.zero_grad();
    g2.backward_dual_in_place(seq_mid, gm_seq, ga_seq, 0, guide2_t, false, -1, alpha_t, &grad_alpha_seq, obs_ones);
    g1.backward_dual_in_place(fg_t, gm_seq, ga_seq, 0, guide1_t, true, 0, alpha_t, &grad_alpha_seq, obs_ones);
    kernels::launch_accumulate_bg_alpha_grad_correction(
        gm_seq.ptr<float>(), g_scene_tot.ptr<float>(), bg_t.ptr<float>(),
        grad_alpha_seq.ptr<float>(), h, w, nullptr, obs_ones.ptr<float>(), nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto dfg_seq = gm_seq.cpu().to_vector();
    const auto dalpha_seq = grad_alpha_seq.cpu().to_vector();
    for (size_t k = 0; k < 3 * hw; ++k) {
        EXPECT_NEAR(dfg_pair[k], dfg_seq[k], 2.0e-5f) << "dfg mismatch at " << k;
    }
    for (size_t i = 0; i < hw; ++i) {
        EXPECT_NEAR(dalpha_pair[i], dalpha_seq[i], 2.0e-5f) << "dalpha telescoping mismatch at " << i;
    }

    // Finite-difference check on premultiplied fg_rgb, alpha_hw (holding F + (1-alpha)*B rasterizer convention!),
    // grid1 cell, and grid2 cell!
    auto eval_loss = [&](const std::vector<float>& fg_cur, const std::vector<float>& alpha_cur, const bool main_only) {
        Tensor out_cur;
        BilateralGrid::apply_pair_to(
            g1, 0, guide1_t, g2, 0, guide2_t,
            Tensor::from_vector(fg_cur, {3, h, w}, Device::CUDA), out_cur,
            {}, -1, 0, nullptr, nullptr, bg_t,
            Tensor::from_vector(alpha_cur, {h, w}, Device::CUDA), nullptr);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto ov = out_cur.cpu().to_vector();
        double s = 0.0;
        for (size_t k = 0; k < 3 * hw; ++k) {
            const double wgt = main_only
                                   ? static_cast<double>(g_main_h[k])
                                   : static_cast<double>(g_main_h[k] + g_aux_h[k]);
            s += static_cast<double>(ov[k]) * wgt;
        }
        return s;
    };
    constexpr float kEps = 2.0e-4f;
    for (const size_t probe_fg : {size_t{0}, size_t{7}, size_t{hw + 3}, size_t{2 * hw + 11}}) {
        auto fp = fg_h, fm = fg_h;
        fp[probe_fg] += kEps;
        fm[probe_fg] -= kEps;
        const double fd = (eval_loss(fp, alpha_h, false) - eval_loss(fm, alpha_h, false)) / (2.0 * kEps);
        EXPECT_NEAR(dfg_pair[probe_fg], static_cast<float>(fd), 1.5e-3f) << "FD fg probe=" << probe_fg;
    }
    for (const size_t probe_a : {size_t{0}, size_t{6}, size_t{13}, size_t{19}}) {
        auto ap = alpha_h, am = alpha_h;
        ap[probe_a] += kEps;
        am[probe_a] -= kEps;
        // Total dL/d(alpha)|_F = (rasterizer -B . g_fg) + grad_alpha_pair!
        const double fd_total = (eval_loss(fg_h, ap, false) - eval_loss(fg_h, am, false)) / (2.0 * kEps);
        const double raster_bg_term =
            -(static_cast<double>(bg_h[0 * hw + probe_a]) * dfg_pair[0 * hw + probe_a] +
              static_cast<double>(bg_h[1 * hw + probe_a]) * dfg_pair[1 * hw + probe_a] +
              static_cast<double>(bg_h[2 * hw + probe_a]) * dfg_pair[2 * hw + probe_a]);
        EXPECT_NEAR(static_cast<float>(raster_bg_term + dalpha_pair[probe_a]),
                    static_cast<float>(fd_total), 1.5e-3f)
            << "FD alpha probe=" << probe_a;
    }
    for (const size_t probe_g : {size_t{0}, size_t{L * H * W + 4}}) {
        {
            auto& hg1 = g1.grids();
            const float orig = hg1.ptr<float>()[probe_g];
            hg1.ptr<float>()[probe_g] = orig + kEps;
            const double lp = eval_loss(fg_h, alpha_h, true);
            hg1.ptr<float>()[probe_g] = orig - kEps;
            const double lm = eval_loss(fg_h, alpha_h, true);
            hg1.ptr<float>()[probe_g] = orig;
            EXPECT_NEAR(dg1_pair[probe_g], static_cast<float>((lp - lm) / (2.0 * kEps)), 1.5e-3f);
        }
        {
            auto& hg2 = g2.grids();
            const float orig = hg2.ptr<float>()[probe_g];
            hg2.ptr<float>()[probe_g] = orig + kEps;
            const double lp = eval_loss(fg_h, alpha_h, true);
            hg2.ptr<float>()[probe_g] = orig - kEps;
            const double lm = eval_loss(fg_h, alpha_h, true);
            hg2.ptr<float>()[probe_g] = orig;
            EXPECT_NEAR(dg2_pair[probe_g], static_cast<float>((lp - lm) / (2.0 * kEps)), 1.5e-3f);
        }
    }

    // 2) Checkpoint round-trip preserves BilateralGridConfig::linear_light = true.
    {
        std::stringstream ss;
        g2.serialize(ss);
        BilateralGrid loaded(1, W, H, L, 100);
        EXPECT_FALSE(loaded.get_config().linear_light);
        loaded.deserialize(ss);
        EXPECT_TRUE(loaded.get_config().linear_light);
    }

    // 3) Coarse target-depth grid + median_depth protects unmeasured gaps against translucent mid-air floaters!
    {
        constexpr int kGH = 32, kGW = 32;
        std::vector<float> td_h(kGH * kGW, 0.0f);
        // Neighboring tile [0..15, 0..15] has verified 15 m LAS wall (code 0.75 * scale 20 = 15 m);
        // tile [0..15, 16..31] is a scanline gap (target_depth == 0) with a translucent floater (alpha=0.35, med=3.0 m).
        td_h[8 * kGW + 8] = 0.75f;
        const Tensor td_t = Tensor::from_vector(td_h, {kGH, kGW}, Device::CUDA);
        const Tensor rmed_t = Tensor::full({kGH, kGW}, 3.0f, Device::CUDA, DataType::Float32);
        const Tensor ralpha_t = Tensor::full({kGH, kGW}, 0.35f, Device::CUDA, DataType::Float32);
        Tensor coarse_t = Tensor::empty({2, 2}, Device::CUDA, DataType::Float32);
        Tensor guide_t = Tensor::empty({kGH, kGW}, Device::CUDA, DataType::Float32);
        kernels::launch_build_coarse_target_depth_grid(td_t.ptr<float>(), coarse_t.ptr<float>(), kGH, kGW);
        kernels::launch_build_metric_depth_guidance(
            td_t.ptr<float>(), rmed_t.ptr<float>(), ralpha_t.ptr<float>(),
            guide_t.ptr<float>(), kGH, kGW, 20.0f, 0.0f, std::log(1.0f), std::log(20.0f), 20.0f,
            nullptr, coarse_t.ptr<float>(), 2, 2, /*rendered_depth_is_median=*/true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto gv = guide_t.cpu().to_vector();
        const float expected_wall_norm = std::log(15.0f) / std::log(20.0f); // ~0.904 (far wall z slice, NOT 0.366 floater!)
        EXPECT_NEAR(gv[8 * kGW + 20], expected_wall_norm, 1.0e-3f);
    }

    // 4) Residual-SNR splat obs_weight keeps 0.0 inside dark sensor noise floor while restoring >0.85 on floaters!
    {
        const Tensor w_gain = Tensor::from_vector({0.0f, 0.0f, 0.5f, 1.0f}, {2, 2}, Device::CUDA);
        const Tensor corr = Tensor::from_vector(
            {0.015f, 0.24f, 0.24f, 0.50f,
             0.015f, 0.24f, 0.24f, 0.50f,
             0.015f, 0.24f, 0.24f, 0.50f},
            {3, 2, 2}, Device::CUDA);
        const Tensor gt = Tensor::from_vector(
            {0.010f, 0.02f, 0.02f, 0.50f,
             0.010f, 0.02f, 0.02f, 0.50f,
             0.010f, 0.02f, 0.02f, 0.50f},
            {3, 2, 2}, Device::CUDA);
        Tensor w_splat = Tensor::empty({2, 2}, Device::CUDA, DataType::Float32);
        kernels::launch_build_residual_snr_splat_obs_weight(
            w_gain.ptr<float>(), corr.ptr<float>(), gt.ptr<float>(), nullptr, w_splat.ptr<float>(), 2, 2);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto wv = w_splat.cpu().to_vector();
        EXPECT_FLOAT_EQ(wv[0], 0.0f);  // |0.015 - 0.010| = 0.005 <= 6/255 -> exact 0 dark-noise suppression
        EXPECT_GT(wv[1], 0.88f);       // |0.24 - 0.02| = 0.22 -> floater carving gradient restored!
        EXPECT_GT(wv[2], 0.94f);
        EXPECT_FLOAT_EQ(wv[3], 1.0f);
    }
}

TEST(Phase1PhotometricTest, ValueOnlyNormalGradZeroAlphaBiasAndFreeSpaceNormalSuppression) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;
    using namespace geosun::splat::training::kernels;

    constexpr int kW = 16;
    constexpr int kH = 16;
    constexpr size_t kPix = static_cast<size_t>(kW * kH);
    Camera cam(
        Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
        32.0f, 32.0f, 8.0f, 8.0f, Tensor{}, Tensor{},
        geosun::splat::core::CameraModelType::PINHOLE, "vo_norm_test.png", {}, {}, kW, kH, 0, 0);
    Tensor bg = Tensor::zeros({3}, Device::CUDA);
    const Tensor zero_img = Tensor::zeros({3, kH, kW}, Device::CUDA);
    const Tensor zero_alpha = Tensor::zeros({kH, kW}, Device::CUDA);
    const Tensor zero_depth = Tensor::zeros({kH, kW}, Device::CUDA);
    const Tensor zero_depth_sq = Tensor::zeros({kH, kW}, Device::CUDA);

    // 2 overlapping splats: front semi-transparent tilted 60 deg at z=2.0m, back aligned wall at z=4.5m.
    SplatData splats(
        0,
        Tensor::from_vector({0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 4.5f}, {2, 3}, Device::CUDA),
        Tensor::zeros({2, 1, 3}, Device::CUDA),
        Tensor::empty({2, 0, 3}, Device::CUDA),
        Tensor::from_vector({0.3f, 0.3f, -3.0f, 0.8f, 0.8f, -1.6f}, {2, 3}, Device::CUDA),
        Tensor::from_vector({0.8660254f, 0.0f, 0.5f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {2, 4}, Device::CUDA),
        Tensor::from_vector({-0.2f, 2.2f}, {2, 1}, Device::CUDA),
        1.0f);

    std::vector<float> tnorm_h(3 * kPix, 0.0f);
    for (size_t i = 0; i < kPix; ++i)
        tnorm_h[2 * kPix + i] = -1.0f;
    const Tensor tnorm = Tensor::from_vector(tnorm_h, {3, kH, kW}, Device::CUDA);

    auto fwd = gsplat_rasterize_forward(cam, splats, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
    ASSERT_TRUE(fwd.has_value()) << fwd.error();
    const auto& out = fwd->first;

    Tensor r_norm = out.normal.contiguous();
    Tensor r_alpha = out.alpha.squeeze(0).contiguous();
    Tensor g_norm = Tensor::empty({3, kH, kW}, Device::CUDA);
    Tensor n_prior = Tensor::empty({3, kH, kW}, Device::CUDA);
    Tensor loss_out = Tensor::zeros({1}, Device::CUDA);
    Tensor partials = Tensor::empty({normal_loss_partial_count(kPix)}, Device::CUDA);
    // Value-only normal loss: grad_alpha_out = nullptr!
    launch_normal_loss(
        r_norm.ptr<float>(), r_alpha.ptr<float>(), tnorm.ptr<float>(),
        g_norm.ptr<float>(), loss_out.ptr<float>(), partials.ptr<float>(),
        kW, kH, 0.05f, nullptr, nullptr, nullptr, nullptr, nullptr, false,
        n_prior.ptr<float>(), /*grad_alpha_out=*/nullptr, false);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    // 1) Zero-depth frame (free_space empty -> kExtraDepth == false) with couple_normal_alpha = false:
    //    opacity gradient MUST be exact 0 on BOTH splats while front tilted splat gets non-zero rotation torque!
    {
        AdamOptimizer opt(splats, AdamConfig{});
        opt.allocate_gradients();
        opt.zero_grad(0);
        gsplat_rasterize_backward(
            fwd->second, zero_img, zero_alpha, splats, opt, {}, {}, {},
            zero_depth, g_norm, 0.f, {}, {}, zero_depth_sq, -1,
            Tensor{}, Tensor{}, Tensor{}, Tensor{}, /*value_only_geometry_grad=*/true,
            nullptr, nullptr, n_prior, /*couple_normal_alpha=*/false);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto g_op = opt.get_grad(ParamType::Opacity).cpu().to_vector();
        const auto g_rot = opt.get_grad(ParamType::Rotation).cpu().to_vector();
        EXPECT_NEAR(g_op[0], 0.0f, 1.0e-6f);
        EXPECT_NEAR(g_op[1], 0.0f, 1.0e-6f);
        EXPECT_GT(std::fabs(g_rot[0 * 4 + 2]), 1.0e-4f);
    }

    // 2) Active free-space limit at 3.5 m (front floater at z=2.0 m violates free_space; back wall at z=4.5 m is safe):
    //    front floater gets positive opacity carve gradient AND exact ZERO normal rotation / flatness scale gradient!
    {
        const Tensor fs_lim = Tensor::full({kH, kW}, 3.5f, Device::CUDA, DataType::Float32);
        const Tensor fs_wt = Tensor::full({kH, kW}, 1.0e-3f, Device::CUDA, DataType::Float32);
        AdamOptimizer opt(splats, AdamConfig{});
        opt.allocate_gradients();
        opt.zero_grad(0);
        gsplat_rasterize_backward(
            fwd->second, zero_img, zero_alpha, splats, opt, {}, {}, {},
            zero_depth, g_norm, 0.f, {}, {}, zero_depth_sq, -1,
            Tensor{}, fs_lim, fs_wt, Tensor{}, /*value_only_geometry_grad=*/true,
            nullptr, nullptr, n_prior, /*couple_normal_alpha=*/false);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto g_op = opt.get_grad(ParamType::Opacity).cpu().to_vector();
        const auto g_rot = opt.get_grad(ParamType::Rotation).cpu().to_vector();
        const auto g_sc = opt.get_grad(ParamType::Scaling).cpu().to_vector();
        EXPECT_GT(g_op[0], 1.0e-4f); // free-space carving active on front floater
        EXPECT_NEAR(g_op[1], 0.0f, 1.0e-6f); // back wall safe & value-only zero alpha grad
        for (int a = 0; a < 4; ++a) {
            EXPECT_NEAR(g_rot[0 * 4 + a], 0.0f, 1.0e-6f) << "front floater normal rot suppressed axis " << a;
        }
        EXPECT_NEAR(g_sc[0 * 3 + 2], 0.0f, 1.0e-6f); // front floater flatness scale shrink suppressed
        EXPECT_GT(g_sc[1 * 3 + 2], 1.0e-5f);         // back wall flatness Z-shrink preserved
    }
}

TEST(Phase1PhotometricTest, BilateralGridSupportWeightedZeroDcOrthogonalizesPpispAndPreservesEmptySlices) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int kH = 64;
    constexpr int kW = 64;
    constexpr int kGridW = 4;
    constexpr int kGridH = 4;
    constexpr int kGridL = 8;
    constexpr size_t kPix = static_cast<size_t>(kH * kW);

    // Foreground midtone scene occupying ONLY mid-depth guidance z_norm = 0.35 (z = 2.45 -> slices 2 and 3),
    // leaving slices 0, 1, 4, 5, 6, 7 completely unsupported (a_k == 0).
    // Target has a +1.5 EV global frame boost plus +/-0.4 EV left/right spatial illumination gradient
    // (staying below soft-knee saturation so linear luminance mean measures exact scalar EV gauge).
    std::vector<float> rgb_h(3 * kPix, 0.22f);
    std::vector<float> gt_h(3 * kPix, 0.0f);
    std::vector<float> guide_h(kPix, 0.35f);
    const auto srgb_to_lin = [](float c) {
        return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
    };
    const auto lin_to_srgb = [](float c) {
        c = std::clamp(c, 0.0f, 1.0f);
        return (c <= 0.0031308f) ? (12.92f * c) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
    };
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            const size_t idx = static_cast<size_t>(y * kW + x);
            const float base_srgb = 0.16f + 0.08f * (static_cast<float>(y) / static_cast<float>(kH - 1));
            const float local_ev = (x < kW / 2) ? -0.40f : +0.40f;
            const float total_ev = 1.50f + local_ev;
            const float base_lin = srgb_to_lin(base_srgb);
            const float tgt_srgb = lin_to_srgb(base_lin * std::exp2(total_ev));
            for (size_t c = 0; c < 3; ++c) {
                rgb_h[c * kPix + idx] = base_srgb;
                gt_h[c * kPix + idx] = tgt_srgb;
            }
        }
    }
    const Tensor rgb = Tensor::from_vector(rgb_h, {3, kH, kW}, Device::CUDA);
    const Tensor gt = Tensor::from_vector(gt_h, {3, kH, kW}, Device::CUDA);
    const Tensor guide = Tensor::from_vector(guide_h, {kH, kW}, Device::CUDA);
    const Tensor alpha = Tensor::full({kH, kW}, 1.0f, Device::CUDA, DataType::Float32);

    auto run_joint = [&](const bool zero_dc, const float tv_w, const bool with_cold_init) {
        PPISPConfig pcfg{};
        pcfg.direct_frame_lr = true;
        pcfg.linear_light = true;
        pcfg.lr = 0.18;
        pcfg.warmup_steps = 0;
        PPISP ppisp(80, pcfg);
        ppisp.register_frame(0, 1);
        ppisp.finalize();

        BilateralGrid::Config bcfg{};
        bcfg.per_image_adam = true;
        bcfg.charbonnier_tv = true;
        bcfg.linear_light = true;
        bcfg.zero_dc_per_image = zero_dc;
        bcfg.lr = 0.20;
        bcfg.warmup_steps = 0;
        BilateralGrid grid(1, kGridW, kGridH, kGridL, 80, bcfg);

        if (with_cold_init) {
            ppisp.initialize_frame_exposure_from_luminance(0, rgb, gt, alpha, {}, false, false);
            grid.initialize_image_exposure_from_luminance(
                0, rgb, gt, guide, alpha, {}, false, false, ppisp.frame_exposure_ptr(0));
        }

        Tensor scene_lit, pred;
        for (int it = 0; it < 60; ++it) {
            grid.zero_grad();
            ppisp.zero_grad();
            grid.apply_to(rgb, scene_lit, 0, guide, -1, ppisp.frame_exposure_ptr(0), nullptr, nullptr, nullptr, alpha);
            ppisp.apply_to(scene_lit, pred, 1, 0, {}, true);
            Tensor grad = (pred - gt) * (2.0f / static_cast<float>(3 * kPix));
            ppisp.backward_in_place(scene_lit, grad, 1, 0, true, false);
            grid.backward_in_place(rgb, grad, 0, guide, -1, alpha);
            grid.step_image(0, tv_w);
            ppisp.optimizer_step(0, true);
        }

        // Measure optimal eval sRGB photo-alignment EV gain (matching GeosunSplat's eval_photo_align
        // when BilateralGrid is omitted at test/viewer time).
        float best_ev = 0.0f;
        double best_mse = 1.0e30;
        const auto base_ev = ppisp.exposure_params().cpu().to_vector()[0];
        for (int s = -100; s <= 100; ++s) {
            const float d_ev = 0.01f * static_cast<float>(s);
            const Tensor eval_pred = ppisp.apply_with_exposure(rgb, 1, base_ev + d_ev);
            const auto ev_vec = eval_pred.cpu().to_vector();
            double mse = 0.0;
            for (size_t i = 0; i < 3 * kPix; ++i) {
                const double diff = static_cast<double>(ev_vec[i]) - static_cast<double>(gt_h[i]);
                mse += diff * diff;
            }
            if (mse < best_mse) {
                best_mse = mse;
                best_ev = d_ev;
            }
        }
        const auto g_cpu = grid.grids().cpu().contiguous();
        std::vector<float> g_vec(g_cpu.ptr<float>(), g_cpu.ptr<float>() + g_cpu.numel());

        std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
        grid.serialize(ss);
        BilateralGrid loaded(1, 2, 2, 2, 10);
        loaded.deserialize(ss);
        EXPECT_EQ(loaded.get_config().zero_dc_per_image, zero_dc);

        return std::pair{best_ev, g_vec};
    };

    // Both post-Visit-1 pure Adam co-adaptation (with_cold_init=false) AND Visit-1 cold-init + Adam
    // must keep stranded eval_photo_gain_ev near zero!
    const auto [stranded_unprojected, g_unproj] = run_joint(false, 0.2f, false);
    const auto [stranded_ortho, g_ortho] = run_joint(true, 0.2f, false);
    const auto [stranded_cold_init, g_cold] = run_joint(true, 0.2f, true);
    const auto [stranded_no_tv, g_no_tv] = run_joint(true, 0.0f, true);
    (void)g_unproj;
    (void)g_cold;
    (void)stranded_no_tv;

    // Orthogonalized gauge eliminates per-frame scalar EV stranding in BilateralGrid.
    EXPECT_LT(std::fabs(stranded_ortho), 0.04f)
        << "Zero-DC orthogonalized BilateralGrid left stranded EV=" << stranded_ortho
        << " (unprojected=" << stranded_unprojected << ")";
    EXPECT_LT(std::fabs(stranded_cold_init), 0.04f)
        << "Cold-init + Zero-DC BilateralGrid left stranded EV=" << stranded_cold_init;
    EXPECT_LT(std::fabs(stranded_ortho), 0.15f * std::fabs(stranded_unprojected));

    // Without z-TV diffusion (tv_w == 0), P^T and P inject strictly 0.0f into unsupported slices z=0 and z=7!
    constexpr int kHW = kGridH * kGridW;
    constexpr int kLHW = kGridL * kHW;
    for (int c = 0; c < 9; ++c) {
        for (int i = 0; i < kHW; ++i) {
            EXPECT_FLOAT_EQ(g_no_tv[c * kLHW + 0 * kHW + i], 0.0f) << "empty slice z=0 polluted ch=" << c;
            EXPECT_FLOAT_EQ(g_no_tv[c * kLHW + 7 * kHW + i], 0.0f) << "empty slice z=7 polluted ch=" << c;
        }
    }
    const float left_ch0 = g_ortho[2 * kHW + 0];
    const float right_ch0 = g_ortho[2 * kHW + (kGridW - 1)];
    EXPECT_GT(right_ch0 - left_ch0, 0.30f) << "Intra-frame spatial contrast must remain expressive";
}

TEST(Phase1PhotometricTest, RadiometricSplatObsWeightUnCrushesDarkFloatersAndCapsClippedOverexposure) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;

    // 1) Positive-EV Jacobian gain cap: at +4.0 EV, 2^{4.0} * w_obs == 2^{1.25} (bounded <= 2.38x),
    //    while 0.0 EV and +1.0 EV remain exact 1.0f.
    {
        Tensor ev0 = Tensor::from_vector({0.0f}, {1}, Device::CUDA);
        Tensor ev1 = Tensor::from_vector({1.0f}, {1}, Device::CUDA);
        Tensor ev4 = Tensor::from_vector({4.0f}, {1}, Device::CUDA);
        Tensor w_out = Tensor::empty({2, 2}, Device::CUDA, DataType::Float32);

        launch_fill_obs_weight_from_ppisp_ev(ev0.ptr<float>(), w_out.ptr<float>(), 2, 2);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_FLOAT_EQ(w_out.cpu().to_vector()[0], 1.0f);

        launch_fill_obs_weight_from_ppisp_ev(ev1.ptr<float>(), w_out.ptr<float>(), 2, 2);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_FLOAT_EQ(w_out.cpu().to_vector()[0], 1.0f);

        launch_fill_obs_weight_from_ppisp_ev(ev4.ptr<float>(), w_out.ptr<float>(), 2, 2);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const float w4 = w_out.cpu().to_vector()[0];
        EXPECT_NEAR(std::exp2(4.0f) * w4, std::exp2(1.25f), 1.0e-4f);
    }

    // 2) 4-pixel matrix test with raw_rgb_chw provided:
    //    px 0: -3.5 EV dark pocket (w_gain=0.01) + dark sensor noise |0.018 - 0.010| = 0.008 <= 6/255 -> stays w_gain (0.01)
    //    px 1: -3.5 EV dark pocket (w_gain=0.01) + crushed bright floater |0.040 - 0.002| = 0.038 > 6/255 -> un-crushed > 0.70!
    //    px 2: +4.0 EV backlit blow-out (w_gain=0.1486) + sensor-clipped gt=0.99, raw=0.15, corr=0.88 < gt -> damped < 0.02!
    //    px 3:  0.0 EV normal sunlit white wall (w_gain=1.0), raw=0.90, corr=0.90, gt=0.98 -> stays exact 1.0f!
    {
        const float w4 = std::exp2(-(4.0f - 1.25f));
        const Tensor w_gain = Tensor::from_vector({0.01f, 0.01f, w4, 1.0f}, {2, 2}, Device::CUDA);
        const Tensor raw = Tensor::from_vector(
            {0.08f, 0.45f, 0.15f, 0.90f,
             0.08f, 0.45f, 0.15f, 0.90f,
             0.08f, 0.45f, 0.15f, 0.90f},
            {3, 2, 2}, Device::CUDA);
        const Tensor corr = Tensor::from_vector(
            {0.018f, 0.040f, 0.88f, 0.90f,
             0.018f, 0.040f, 0.88f, 0.90f,
             0.018f, 0.040f, 0.88f, 0.90f},
            {3, 2, 2}, Device::CUDA);
        const Tensor gt = Tensor::from_vector(
            {0.010f, 0.002f, 0.99f, 0.98f,
             0.010f, 0.002f, 0.99f, 0.98f,
             0.010f, 0.002f, 0.99f, 0.98f},
            {3, 2, 2}, Device::CUDA);
        Tensor w_splat = Tensor::empty({2, 2}, Device::CUDA, DataType::Float32);
        launch_build_residual_snr_splat_obs_weight(
            w_gain.ptr<float>(), corr.ptr<float>(), gt.ptr<float>(), nullptr,
            w_splat.ptr<float>(), 2, 2, nullptr, raw.ptr<float>());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto wv = w_splat.cpu().to_vector();
        EXPECT_NEAR(wv[0], 0.01f, 1.0e-6f);
        EXPECT_GT(wv[1], 0.70f);
        EXPECT_LT(wv[2], 0.02f);
        EXPECT_FLOAT_EQ(wv[3], 1.0f);
    }
}

TEST(Phase1PhotometricTest, FreeSpaceSpatialVjpShrinksOverhangingPancakeAndDecaysLowOpacityGhost) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int kW = 32;
    constexpr int kH = 32;
    Camera cam(
        Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
        32.0f, 32.0f, 16.0f, 16.0f, Tensor{}, Tensor{},
        geosun::splat::core::CameraModelType::PINHOLE, "fs_spatial_test.png", {}, {}, kW, kH, 0, 0);
    Tensor bg = Tensor::zeros({3}, Device::CUDA);
    const Tensor zero_img = Tensor::zeros({3, kH, kW}, Device::CUDA);
    const Tensor zero_alpha = Tensor::zeros({kH, kW}, Device::CUDA);
    const Tensor zero_depth = Tensor::zeros({kH, kW}, Device::CUDA);
    const Tensor zero_depth_sq = Tensor::zeros({kH, kW}, Device::CUDA);

    // Splat 0: Overhanging pillar pancake centered on left pillar edge (x = -0.15 m, z = 2.0 m)
    //          with wide horizontal scale s_x = 0.28 m overhanging into right-half empty courtyard (x >= 0, fs_lim = 8.0 m).
    // Splat 1: Low-opacity detached ghost (op = 0.035 -> logit = -3.31678, sig_deriv = 0.033775)
    //          floating in right-half verified free space (x = +0.25 m, z = 2.2 m < fs_lim = 8.0 m).
    const float ghost_op = 0.035f;
    const float ghost_logit = std::log(ghost_op / (1.0f - ghost_op));
    SplatData splats(
        0,
        Tensor::from_vector({-0.15f, 0.0f, 2.0f, +0.25f, 0.0f, 2.2f}, {2, 3}, Device::CUDA),
        Tensor::zeros({2, 1, 3}, Device::CUDA),
        Tensor::empty({2, 0, 3}, Device::CUDA),
        Tensor::from_vector({std::log(0.28f), std::log(0.20f), std::log(0.02f),
                             std::log(0.10f), std::log(0.10f), std::log(0.04f)},
                            {2, 3}, Device::CUDA),
        Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f,
                             1.0f, 0.0f, 0.0f, 0.0f},
                            {2, 4}, Device::CUDA),
        Tensor::from_vector({0.0f, ghost_logit}, {2, 1}, Device::CUDA),
        1.0f);
    splats._densification_info = Tensor::zeros({2, 2}, Device::CUDA, DataType::Float32);

    // Left half (x < 16) is solid pillar at z = 2.0 m (fs_lim = 0, inactive);
    // Right half (x >= 16) is verified courtyard free space out to z = 8.0 m!
    std::vector<float> fs_lim_h(kH * kW, 0.0f);
    std::vector<float> fs_wt_h(kH * kW, 0.0f);
    for (int y = 0; y < kH; ++y) {
        for (int x = kW / 2; x < kW; ++x) {
            fs_lim_h[static_cast<size_t>(y * kW + x)] = 8.0f;
            fs_wt_h[static_cast<size_t>(y * kW + x)] = 0.05f;
        }
    }
    const Tensor fs_lim = Tensor::from_vector(fs_lim_h, {kH, kW}, Device::CUDA);
    const Tensor fs_wt = Tensor::from_vector(fs_wt_h, {kH, kW}, Device::CUDA);
    const Tensor err_map = Tensor::full({kH, kW}, 1.0f, Device::CUDA, DataType::Float32);
    // Adversarial negative grad_alpha (-0.02) on right half tries to EXPAND overhanging pancake
    // outward into verified empty courtyard air (g_scale_x < 0 without clamping):
    // free-space clamping (if (in_free_space && v_alpha < 0) v_alpha = 0) must block outward expansion!
    std::vector<float> adv_ga_h(kH * kW, 0.0f);
    for (int y = 0; y < kH; ++y)
        for (int x = kW / 2; x < kW; ++x)
            adv_ga_h[static_cast<size_t>(y * kW + x)] = -0.02f;
    const Tensor adv_grad_alpha = Tensor::from_vector(adv_ga_h, {kH, kW}, Device::CUDA);

    auto fwd = gsplat_rasterize_forward(cam, splats, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
    ASSERT_TRUE(fwd.has_value()) << fwd.error();

    AdamOptimizer opt(splats, AdamConfig{});
    opt.allocate_gradients();
    opt.zero_grad(0);
    gsplat_rasterize_backward(
        fwd->second, zero_img, adv_grad_alpha, splats, opt, err_map, {}, {},
        zero_depth, Tensor{}, 0.f, {}, {}, zero_depth_sq, -1,
        Tensor{}, fs_lim, fs_wt, Tensor{}, /*value_only_geometry_grad=*/true);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto g_mean = opt.get_grad(ParamType::Means).cpu().to_vector();
    const auto g_scale = opt.get_grad(ParamType::Scaling).cpu().to_vector();
    const auto g_op = opt.get_grad(ParamType::Opacity).cpu().to_vector();
    const auto dens_info = splats._densification_info.cpu().to_vector();

    // Splat 0 (overhanging pillar pancake): outward expansion into right-half verified free space
    // is completely blocked (exact 0 spatial pull from negative grad_alpha on free-space pixels)!
    EXPECT_NEAR(g_scale[0 * 3 + 0], 0.0f, 1.0e-6f) << "Outward alpha expansion into free space must be blocked";
    EXPECT_NEAR(g_mean[0 * 3 + 0], 0.0f, 1.0e-6f);

    // Splat 1 (detached low-opacity ghost op=0.035 entirely inside right-half free space):
    // 1) Zero densification error credit (dens_info row 1 == dens_e == 0) despite err_map == 1.0!
    // 2) Non-vanishing free-space logit gradient (0.20 / 0.035 = 5.71x boost over vanishing sig*(1-sig)).
    EXPECT_GT(dens_info[0 * 2 + 1], 0.0f);   // Splat 1 dens_w > 0
    EXPECT_FLOAT_EQ(dens_info[1 * 2 + 1], 0.0f) << "Free-space ghost must accumulate zero densification_error";

    // Compare against vanishing-sigmoid baseline by running identical geometry with zero_alpha + fs_wt=0
    // and positive grad_alpha = +0.05 on right half (pure standard chain-rule sig_deriv without free_space).
    std::vector<float> ref_ga_h(kH * kW, 0.0f);
    for (int y = 0; y < kH; ++y)
        for (int x = kW / 2; x < kW; ++x)
            ref_ga_h[static_cast<size_t>(y * kW + x)] = 0.05f;
    const Tensor ref_ga = Tensor::from_vector(ref_ga_h, {kH, kW}, Device::CUDA);

    auto fwd2 = gsplat_rasterize_forward(cam, splats, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
    ASSERT_TRUE(fwd2.has_value()) << fwd2.error();
    opt.zero_grad(0);
    gsplat_rasterize_backward(
        fwd2->second, zero_img, ref_ga, splats, opt, {}, {}, {},
        zero_depth, Tensor{}, 0.f, {}, {}, zero_depth_sq, -1,
        Tensor{}, Tensor{}, Tensor{}, Tensor{}, /*value_only_geometry_grad=*/true);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto g_op_std = opt.get_grad(ParamType::Opacity).cpu().to_vector();
    ASSERT_GT(g_op_std[1], 1.0e-5f);
    // Notice fs_eff uses smooth ramp over depth < fs_lim (here 2.2 m << 8.0 m -> ramp == 1.0, fs_eff == 0.05)
    // without ra = 1/(1-alpha) (~1.01), so ratio g_op[1] / g_op_std[1] must be ~ 0.20 / 0.0338 > 5.2x!
    EXPECT_GT(g_op[1] / g_op_std[1], 5.2f)
        << "Low-opacity free-space ghost must receive non-vanishing >=5.2x decay boost (got "
        << g_op[1] << " vs std " << g_op_std[1] << ")";
}

TEST(Phase1PhotometricTest, RightCensoredClippedSunlitSkyPreservesNeutralSkyboxWithoutSalmonHallucination) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int kH = 16;
    constexpr int kW = 16;
    constexpr size_t kPix = static_cast<size_t>(kH * kW);

    PPISPConfig pcfg{};
    pcfg.linear_light = true;
    pcfg.direct_frame_lr = true;
    PPISP ppisp(100, pcfg);
    ppisp.register_frame(0, 0);
    ppisp.finalize();
    // Overexposed dark-interior frame (+2.2 EV boost) looking toward near-sun clipped overcast sky!
    ppisp.exposure_params().copy_(Tensor::from_vector({2.2f}, {1}, Device::CUDA));

    // Near-white sensor-clipped sky RGB = (255, 252, 244) (3-11 LSB sun-glare clipping asymmetry)
    // masked as 128 Sky in SegmentAndIgnore.
    std::vector<uint8_t> gt_u8_h(3 * kPix);
    for (size_t i = 0; i < kPix; ++i) {
        gt_u8_h[0 * kPix + i] = 255u;
        gt_u8_h[1 * kPix + i] = 252u;
        gt_u8_h[2 * kPix + i] = 244u;
    }
    Tensor gt_u8 = Tensor::empty({3, kH, kW}, Device::CUDA, DataType::UInt8);
    ASSERT_EQ(cudaMemcpy(gt_u8.ptr<uint8_t>(), gt_u8_h.data(), gt_u8_h.size(), cudaMemcpyHostToDevice), cudaSuccess);
    Tensor sky_mask = Tensor::empty({kH, kW}, Device::CUDA, DataType::UInt8);
    const std::vector<uint8_t> mask_h(kPix, 128u);
    ASSERT_EQ(cudaMemcpy(sky_mask.ptr<uint8_t>(), mask_h.data(), mask_h.size(), cudaMemcpyHostToDevice), cudaSuccess);

    // 1) PPISP::invert_to with sky_mask must preserve neutral white chromaticity on clipped sky
    //    (zero 4x Red/Blue salmon/orange explosion from per-channel 1/(1 - y) divergence!).
    Tensor sky_inv;
    ppisp.invert_to(gt_u8, sky_inv, 0, 0, nullptr, sky_mask);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto inv_v = sky_inv.cpu().to_vector();
    const float inv_r = inv_v[0 * kPix + 0];
    const float inv_g = inv_v[1 * kPix + 0];
    const float inv_b = inv_v[2 * kPix + 0];
    EXPECT_NEAR(inv_r, inv_g, 0.015f) << "Clipped sunlit sky must not split R vs G";
    EXPECT_NEAR(inv_r, inv_b, 0.015f) << "Clipped sunlit sky must not hallucinate salmon R >> B";

    // 2) Tobit right-censored BackgroundSH supervision: an already-bright neutral white skybox
    //    (pred ~ 0.98 > inv ~ 0.91 on +2.2 EV clipped frame) must receive exact ZERO downward
    //    gradient from right-censored saturated sky pixels, while a dark skybox (pred ~ 0.50)
    //    still receives upward recovery gradient!
    Camera cam(
        Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
        16.0f, 16.0f, 8.0f, 8.0f, Tensor{}, Tensor{},
        geosun::splat::core::CameraModelType::PINHOLE, "sky_censor_test.png", {}, {}, kW, kH, 0, 0);
    BackgroundSH sky(3);
    std::vector<float> coeffs(static_cast<size_t>(3 * sky.num_coeffs()), 0.0f);
    // BackgroundSH DC formula is 0.5 + c0 * Y00 (Y00 = 0.28209479f): set DC so pred = 0.98f > inv (~0.91f).
    const float dc_bright = (0.98f - 0.50f) / 0.28209479f;
    coeffs[0] = dc_bright;
    coeffs[1] = dc_bright;
    coeffs[2] = dc_bright;
    sky.set_coefficient_values(coeffs);
    sky.zero_grad();
    sky.backward_segment_and_ignore(
        cam, sky_inv, sky_mask, 1.0f, 2, true, gt_u8, ppisp.frame_exposure_ptr(0));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto g_bright = sky.grad().cpu().to_vector();
    for (float gv : g_bright) {
        EXPECT_NEAR(gv, 0.0f, 1.0e-7f)
            << "Right-censored clipped sky on +2.2 EV frame must not pull bright white skybox downward";
    }

    // Dark skybox (pred = 0.50f < inv ~ 0.91f) still receives negative (upward-pulling) DC gradient!
    std::fill(coeffs.begin(), coeffs.end(), 0.0f);
    sky.set_coefficient_values(coeffs);
    sky.zero_grad();
    sky.backward_segment_and_ignore(
        cam, sky_inv, sky_mask, 1.0f, 2, true, gt_u8, ppisp.frame_exposure_ptr(0));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto g_dark = sky.grad().cpu().to_vector();
    EXPECT_LT(g_dark[0], -1.0e-3f);
    EXPECT_NEAR(g_dark[0], g_dark[2], 1.0e-5f);
}

TEST(Phase1PhotometricTest, ReviewFixesFrozenPpispSoftKneeExplicitEvSignChromaticSkyAndMaskedZeroDc) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;
    using namespace geosun::splat::training::kernels;

    // 1) Frozen-PPISP highlight backward with clamp_without_crf=true matches exact finite differences
    //    of sRGB(soft_knee_linear(x)) at x = 2.0..5.0 (preventing 40x-250x gradient blow-up).
    {
        PPISPConfig pcfg{};
        pcfg.linear_light = true;
        PPISP ppisp(100, pcfg);
        ppisp.register_frame(0, 0);
        ppisp.finalize();
        // High radiance values well above soft-knee threshold (0.83 linear -> ~0.92 sRGB).
        const Tensor rgb = Tensor::from_vector(
            {1.5f, 2.0f, 3.0f, 5.0f,
             1.5f, 2.0f, 3.0f, 5.0f,
             1.5f, 2.0f, 3.0f, 5.0f},
            {3, 2, 2}, Device::CUDA);
        Tensor grad = Tensor::ones({3, 2, 2}, Device::CUDA);
        ppisp.backward_rgb_only_in_place(rgb, grad, 0, 0, /*clamp_without_crf=*/true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto gv = grad.cpu().to_vector();

        constexpr float eps = 1.0e-3f;
        const Tensor rgb_p = rgb + eps;
        const Tensor rgb_m = rgb - eps;
        Tensor out_p, out_m;
        ppisp.apply_to(rgb_p, out_p, 0, 0, {}, /*clamp_without_crf=*/true);
        ppisp.apply_to(rgb_m, out_m, 0, 0, {}, /*clamp_without_crf=*/true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto vp = out_p.cpu().to_vector();
        const auto vm = out_m.cpu().to_vector();
        for (size_t i = 0; i < gv.size(); ++i) {
            const float fd = (vp[i] - vm[i]) / (2.0f * eps);
            EXPECT_NEAR(gv[i], fd, std::max(1.0e-4f, 0.02f * std::fabs(fd))) << "idx=" << i;
        }
        // Also verify PPISP::serialize_inference / deserialize_inference preserves linear_light.
        std::stringstream ss;
        ppisp.serialize_inference(ss);
        PPISP loaded(100, PPISPConfig{.linear_light = false});
        loaded.deserialize_inference(ss);
        EXPECT_TRUE(loaded.get_config().linear_light);
    }

    // 2) Explicit total_ev_hw in build_residual_snr_splat_obs_weight eliminates y_corr > y_raw
    //    misclassifications on +4 EV dark holes (y_raw=0), +4 EV soft-kneed bright splats (y_raw>=1),
    //    and -3.5 EV dark pockets lifted by additive CameraVeilingGlare (y_corr > y_raw).
    {
        const float w4 = std::exp2(-(4.0f - 1.25f));
        const Tensor w_gain = Tensor::from_vector({w4, w4, 0.01f, 0.01f}, {2, 2}, Device::CUDA);
        const Tensor total_ev = Tensor::from_vector({4.0f, 4.0f, -3.5f, -3.5f}, {2, 2}, Device::CUDA);
        // px 0: +4 EV dark hole (raw=0, corr=0, gt=0.40) -> MUST stay capped at w4 (not lifted to ~0.95)!
        // px 1: +4 EV bright splat (raw=1.40, soft-knee corr=0.95 < raw, gt=0.99) -> MUST stay capped & damped!
        // px 2: -3.5 EV dark pocket + veiling glare lifting corr=0.14 > raw=0.10, gt=0.01 -> MUST carve (>0.70)!
        // px 3: -3.5 EV dark pocket within noise floor (corr=0.015, gt=0.010) -> stays 0.01!
        const Tensor raw = Tensor::from_vector(
            {0.00f, 1.40f, 0.10f, 0.10f,
             0.00f, 1.40f, 0.10f, 0.10f,
             0.00f, 1.40f, 0.10f, 0.10f},
            {3, 2, 2}, Device::CUDA);
        const Tensor corr = Tensor::from_vector(
            {0.00f, 0.95f, 0.14f, 0.015f,
             0.00f, 0.95f, 0.14f, 0.015f,
             0.00f, 0.95f, 0.14f, 0.015f},
            {3, 2, 2}, Device::CUDA);
        const Tensor gt = Tensor::from_vector(
            {0.40f, 0.99f, 0.01f, 0.010f,
             0.40f, 0.99f, 0.01f, 0.010f,
             0.40f, 0.99f, 0.01f, 0.010f},
            {3, 2, 2}, Device::CUDA);
        Tensor w_splat = Tensor::empty({2, 2}, Device::CUDA, DataType::Float32);
        launch_build_residual_snr_splat_obs_weight(
            w_gain.ptr<float>(), corr.ptr<float>(), gt.ptr<float>(), nullptr,
            w_splat.ptr<float>(), 2, 2, nullptr, raw.ptr<float>(), total_ev.ptr<float>());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto wv = w_splat.cpu().to_vector();
        EXPECT_NEAR(wv[0], w4, 1.0e-5f) << "+4 EV dark hole must stay Jacobian-capped";
        EXPECT_LT(wv[1], 0.03f) << "+4 EV bright splat under clipped gt must stay highlight-damped";
        EXPECT_GT(wv[2], 0.70f) << "-3.5 EV dark pocket with veiling glare must still carve macro floater";
        EXPECT_NEAR(wv[3], 0.01f, 1.0e-6f);
    }

    // 3) Chromatic bright blue sky (130, 190, 254): PPISP::invert_to preserves blue hue (not whitewashed)
    //    and BackgroundSH per-channel Tobit still pulls unclipped R/G downward while silencing clipped B!
    {
        constexpr int kH = 16, kW = 16;
        constexpr size_t kPix = static_cast<size_t>(kH * kW);
        PPISPConfig pcfg{};
        pcfg.linear_light = true;
        pcfg.direct_frame_lr = true;
        PPISP ppisp(100, pcfg);
        ppisp.register_frame(0, 0);
        ppisp.finalize();
        ppisp.exposure_params().copy_(Tensor::from_vector({2.2f}, {1}, Device::CUDA));

        std::vector<uint8_t> gt_u8_h(3 * kPix);
        for (size_t i = 0; i < kPix; ++i) {
            gt_u8_h[0 * kPix + i] = 130u;
            gt_u8_h[1 * kPix + i] = 190u;
            gt_u8_h[2 * kPix + i] = 254u;
        }
        Tensor gt_u8 = Tensor::empty({3, kH, kW}, Device::CUDA, DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(gt_u8.ptr<uint8_t>(), gt_u8_h.data(), gt_u8_h.size(), cudaMemcpyHostToDevice), cudaSuccess);
        Tensor sky_mask = Tensor::empty({kH, kW}, Device::CUDA, DataType::UInt8);
        const std::vector<uint8_t> mask_h(kPix, 128u);
        ASSERT_EQ(cudaMemcpy(sky_mask.ptr<uint8_t>(), mask_h.data(), mask_h.size(), cudaMemcpyHostToDevice), cudaSuccess);

        Tensor sky_inv;
        ppisp.invert_to(gt_u8, sky_inv, 0, 0, nullptr, sky_mask);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto inv_v = sky_inv.cpu().to_vector();
        EXPECT_GT(inv_v[2 * kPix], inv_v[1 * kPix] + 0.15f) << "Bright blue sky must preserve B >> G";
        EXPECT_GT(inv_v[1 * kPix], inv_v[0 * kPix] + 0.10f) << "Bright blue sky must preserve G > R";

        Camera cam(
            Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
            16.0f, 16.0f, 8.0f, 8.0f, Tensor{}, Tensor{},
            geosun::splat::core::CameraModelType::PINHOLE, "blue_sky_tobit.png", {}, {}, kW, kH, 0, 0);
        BackgroundSH sky(3);
        std::vector<float> coeffs(static_cast<size_t>(3 * sky.num_coeffs()), 0.0f);
        const float dc_white = (0.98f - 0.50f) / 0.28209479f;
        coeffs[0] = dc_white;
        coeffs[1] = dc_white;
        coeffs[2] = dc_white;
        sky.set_coefficient_values(coeffs);
        sky.zero_grad();
        sky.backward_segment_and_ignore(
            cam, sky_inv, sky_mask, 1.0f, 2, true, gt_u8, ppisp.frame_exposure_ptr(0));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto g = sky.grad().cpu().to_vector();
        EXPECT_GT(g[0], 1.0e-3f) << "Unclipped R channel must still pull white skybox down toward blue";
        EXPECT_GT(g[1], 1.0e-3f) << "Unclipped G channel must still pull white skybox down toward blue";
        EXPECT_NEAR(g[2], 0.0f, 1.0e-7f) << "Clipped B channel (>= 245) stays right-censored";
    }

    // 4) Zero-DC masked support (zero grad_output pixels accumulate 0 support) & closed-form Newton
    //    convergence at -3.5 EV (< 1e-4 manifold error).
    {
        constexpr int L = 2, H = 2, W = 2, imgH = 16, imgW = 16;
        Tensor support = Tensor::zeros({static_cast<size_t>(L * H * W)}, Device::CUDA, DataType::Float32);
        const Tensor rgb = Tensor::full({3, imgH, imgW}, 0.5f, Device::CUDA, DataType::Float32);
        const Tensor guide = Tensor::zeros({imgH, imgW}, Device::CUDA, DataType::Float32);
        const Tensor zero_grad = Tensor::zeros({3, imgH, imgW}, Device::CUDA, DataType::Float32);
        launch_bilateral_grid_accumulate_cell_support(
            support.ptr<float>(), rgb.ptr<float>(), guide.ptr<float>(), nullptr,
            L, H, W, imgH, imgW, nullptr, zero_grad.ptr<float>());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        for (float sv : support.cpu().to_vector()) {
            EXPECT_FLOAT_EQ(sv, 0.0f) << "Masked-out pixels (grad_output == 0) must contribute 0 cell support";
        }

        // Closed-form delta_0 + 3 Newton steps on uniform g = -3.5 EV must converge to ~0 EV.
        Tensor grid = Tensor::full({1, L, H, W}, -3.5f, Device::CUDA, DataType::Float32);
        const Tensor ones_support = Tensor::ones({static_cast<size_t>(L * H * W)}, Device::CUDA, DataType::Float32);
        const Tensor id = Tensor::zeros({1}, Device::CUDA, DataType::Float32);
        launch_bilateral_grid_project_support_zero_dc(
            grid.ptr<float>(), ones_support.ptr<float>(), id.ptr<float>(),
            1, L, H, W, nullptr, /*linear_light_ch0=*/true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        for (float gv : grid.cpu().to_vector()) {
            EXPECT_NEAR(gv, 0.0f, 1.0e-4f) << "Uniform -3.5 EV must project accurately onto unit gain manifold";
        }
    }
}

TEST(Phase1PhotometricTest, PpispAntiBleachHighlightAnchorReg) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    // 1) Config serialization round-trip preserves exposure_prior_reg and exposure_bleach_reg.
    {
        PPISPConfig cfg{};
        cfg.exposure_mean = 0.0f;
        cfg.color_mean = 0.0f;
        cfg.exposure_prior_reg = 0.006f;
        cfg.color_l2 = 0.010f;
        cfg.exposure_bleach_reg = 4.0f;
        cfg.linear_light = true;

        PPISP ppisp(100, cfg);
        ppisp.register_frame(0, 1);
        ppisp.finalize();
        std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
        ppisp.serialize(ss);
        PPISP loaded(10);
        loaded.deserialize(ss);
        EXPECT_FLOAT_EQ(loaded.get_config().exposure_prior_reg, cfg.exposure_prior_reg);
        EXPECT_FLOAT_EQ(loaded.get_config().exposure_bleach_reg, cfg.exposure_bleach_reg);
    }

    // 2) Anti-bleaching highlight headroom anchor (exposure_bleach_reg):
    //    - Zero contribution when e >= 0 or when canonical input rgb <= 0.85 (legitimate dark shadow).
    //    - Strictly negative exposure grad (pushes e UP toward 0) when e < 0 and canonical rgb > 0.85,
    //      without modifying grad_rgb_in.
    {
        constexpr int kH = 16, kW = 16;
        PPISPConfig cfg_off{};
        cfg_off.linear_light = true;
        cfg_off.exposure_bleach_reg = 0.0f;
        PPISPConfig cfg_on = cfg_off;
        cfg_on.exposure_bleach_reg = 4.0f;

        PPISP p_off(10, cfg_off), p_on(10, cfg_on);
        p_off.register_frame(0, 1);
        p_off.finalize();
        p_on.register_frame(0, 1);
        p_on.finalize();

        const Tensor g_out = Tensor::full({3, kH, kW}, 1.0e-4f, Device::CUDA, DataType::Float32);
        const Tensor rgb_bleached = Tensor::full({3, kH, kW}, 0.98f, Device::CUDA, DataType::Float32);
        const Tensor rgb_dark = Tensor::full({3, kH, kW}, 0.45f, Device::CUDA, DataType::Float32);

        // Case A: e = +0.5 EV on bleached input -> zero bleach term.
        p_off.exposure_params().copy_(Tensor::from_vector({0.5f}, {1}, Device::CUDA));
        p_on.exposure_params().copy_(Tensor::from_vector({0.5f}, {1}, Device::CUDA));
        p_off.zero_grad();
        p_on.zero_grad();
        (void)p_off.backward(rgb_bleached, g_out, 1, 0, true);
        (void)p_on.backward(rgb_bleached, g_out, 1, 0, true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_NEAR(p_on.exposure_grad().cpu().to_vector()[0],
                    p_off.exposure_grad().cpu().to_vector()[0], 1.0e-6f);

        // Case B: e = -1.0 EV on normal dark-shadow canonical rgb (0.45 <= 0.85) -> zero bleach term.
        p_off.exposure_params().copy_(Tensor::from_vector({-1.0f}, {1}, Device::CUDA));
        p_on.exposure_params().copy_(Tensor::from_vector({-1.0f}, {1}, Device::CUDA));
        p_off.zero_grad();
        p_on.zero_grad();
        (void)p_off.backward(rgb_dark, g_out, 1, 0, true);
        (void)p_on.backward(rgb_dark, g_out, 1, 0, true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_NEAR(p_on.exposure_grad().cpu().to_vector()[0],
                    p_off.exposure_grad().cpu().to_vector()[0], 1.0e-6f);

        // Case C: e = -0.9 EV on bleached canonical rgb (0.98 > 0.85) -> negative delta grad (pushes e -> 0),
        //         and grad_rgb_in stays bit-identical.
        p_off.exposure_params().copy_(Tensor::from_vector({-0.9f}, {1}, Device::CUDA));
        p_on.exposure_params().copy_(Tensor::from_vector({-0.9f}, {1}, Device::CUDA));
        p_off.zero_grad();
        p_on.zero_grad();
        const Tensor gin_off = p_off.backward(rgb_bleached, g_out, 1, 0, true);
        const Tensor gin_on = p_on.backward(rgb_bleached, g_out, 1, 0, true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const float ge_off = p_off.exposure_grad().cpu().to_vector()[0];
        const float ge_on = p_on.exposure_grad().cpu().to_vector()[0];
        const float expected_delta = -4.0f * 0.9f * (0.13f * 0.13f);
        EXPECT_NEAR(ge_on - ge_off, expected_delta, 1.0e-4f)
            << "Negative-EV bleached frame must receive upward exposure pull";
        const auto v_off = gin_off.cpu().to_vector();
        const auto v_on = gin_on.cpu().to_vector();
        for (size_t i = 0; i < v_off.size(); ++i) {
            EXPECT_FLOAT_EQ(v_on[i], v_off[i]);
        }

        // Case D: Sky exclusion via fg_alpha — bright sky (alpha=0, rgb=0.98) must NOT trigger bleach reg.
        const Tensor sky_alpha = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
        p_on.zero_grad();
        (void)p_on.backward(rgb_bleached, g_out, 1, 0, true, sky_alpha);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_NEAR(p_on.exposure_grad().cpu().to_vector()[0], ge_off, 1.0e-6f)
            << "Sky pixels (alpha=0) must not trigger foreground anti-bleach reg";

        // Case E: Tiled invariance via full_num_pixels — two half-height tiles with full_num_pixels == kH*kW
        //         must accumulate the exact same exposure_grad as one full-image call.
        const Tensor fg_alpha_half = Tensor::ones({kH / 2, kW}, Device::CUDA, DataType::Float32);
        const Tensor rgb_half = Tensor::full({3, kH / 2, kW}, 0.98f, Device::CUDA, DataType::Float32);
        const Tensor g_half = Tensor::full({3, kH / 2, kW}, 1.0e-4f, Device::CUDA, DataType::Float32);
        p_on.zero_grad();
        (void)p_on.backward(rgb_half, g_half, 1, 0, true, fg_alpha_half, kH * kW);
        (void)p_on.backward(rgb_half, g_half, 1, 0, true, fg_alpha_half, kH * kW);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_NEAR(p_on.exposure_grad().cpu().to_vector()[0], ge_on, 1.0e-5f)
            << "Tiled anti-bleach reg must be invariant to tile count when full_num_pixels is supplied";
    }
}

TEST(Phase1PhotometricTest, PpispPriorAnchoredZeroMeanAndCheckpointing) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    PPISPConfig cfg{};
    cfg.linear_light = true;
    cfg.exposure_mean = 0.0f;
    cfg.color_mean = 0.0f;
    cfg.color_l2 = 0.010f;
    cfg.exposure_bleach_reg = 4.0f;

    PPISP ppisp(100, cfg);
    ppisp.register_frame(10, 1);
    ppisp.register_frame(20, 1);
    ppisp.register_frame(30, 2);
    ppisp.register_frame(40, 2);
    ppisp.finalize();

    // Set priors on 3 of 4 frames (including a 5.6 EV span); frame 40 receives NaN -> uninitialized.
    ppisp.set_exposure_priors({
        {10, -0.35f},
        {20, +4.16f},
        {30, +5.25f},
        {40, std::numeric_limits<float>::quiet_NaN()},
    });
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(ppisp.valid_exposure_prior_count(), 3);
    EXPECT_TRUE(ppisp.is_frame_exposure_initialized(10));
    EXPECT_TRUE(ppisp.is_frame_exposure_initialized(20));
    EXPECT_TRUE(ppisp.is_frame_exposure_initialized(30));
    EXPECT_FALSE(ppisp.is_frame_exposure_initialized(40));

    // Step 0 starts at exact prior EVs with 0 drift.
    {
        const auto evs = ppisp.exposure_params().cpu().to_vector();
        EXPECT_NEAR(evs[0], -0.35f, 1e-6f);
        EXPECT_NEAR(evs[1], +4.16f, 1e-6f);
        EXPECT_NEAR(evs[2], +5.25f, 1e-6f);
        EXPECT_NEAR(evs[3], 0.0f, 1e-6f);
        EXPECT_NEAR(ppisp.mean_exposure_drift_vs_prior(), 0.0f, 1e-6f);
    }

    // Add global intercept drift +0.80 EV + zero-sum per-frame residual (+0.20, -0.20, 0.0)
    // plus an arbitrary Visit-1 value (+2.10) on the uncalibrated frame 40.
    ppisp.exposure_params().copy_(Tensor::from_vector(
        {-0.35f + 0.80f + 0.20f, +4.16f + 0.80f - 0.20f, +5.25f + 0.80f, +2.10f},
        {4}, Device::CUDA));
    ppisp.project_mean();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    {
        const auto evs = ppisp.exposure_params().cpu().to_vector();
        // Global +0.80 drift is cleanly removed; 5.6 EV inter-frame difference stays completely intact!
        EXPECT_NEAR(evs[0], -0.35f + 0.20f, 1e-5f);
        EXPECT_NEAR(evs[1], +4.16f - 0.20f, 1e-5f);
        EXPECT_NEAR(evs[2], +5.25f, 1e-5f);
        EXPECT_NEAR(evs[3], +2.10f - 0.80f, 1e-5f);
        EXPECT_NEAR(ppisp.mean_exposure_drift_vs_prior(), 0.0f, 1e-5f);
    }

    // Checkpoint v7 serialize/deserialize preserves priors, mask, and frame initialization state.
    {
        std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
        ppisp.serialize(ss);
        PPISP loaded(10);
        loaded.deserialize(ss);
        EXPECT_EQ(loaded.valid_exposure_prior_count(), 3);
        EXPECT_TRUE(loaded.is_frame_exposure_initialized(10));
        EXPECT_FALSE(loaded.is_frame_exposure_initialized(40));
        EXPECT_NEAR(loaded.mean_exposure_drift_vs_prior(), 0.0f, 1e-5f);

        // Drift loaded PPISP by -0.50 EV and verify project_mean restores prior-anchored gauge.
        loaded.exposure_params().copy_(Tensor::from_vector(
            {-0.35f - 0.50f, +4.16f - 0.50f, +5.25f - 0.50f, +1.00f},
            {4}, Device::CUDA));
        loaded.project_mean();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto evs = loaded.exposure_params().cpu().to_vector();
        EXPECT_NEAR(evs[0], -0.35f, 1e-5f);
        EXPECT_NEAR(evs[1], +4.16f, 1e-5f);
        EXPECT_NEAR(evs[2], +5.25f, 1e-5f);
        EXPECT_NEAR(evs[3], +1.50f, 1e-5f);
    }

    // Legacy no-prior PPISP still enforces global zero-mean.
    {
        PPISP legacy(100, cfg);
        legacy.register_frame(0, 1);
        legacy.register_frame(1, 1);
        legacy.finalize();
        EXPECT_EQ(legacy.valid_exposure_prior_count(), 0);
        legacy.exposure_params().copy_(Tensor::from_vector({1.0f, 3.0f}, {2}, Device::CUDA));
        legacy.project_mean();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto evs = legacy.exposure_params().cpu().to_vector();
        EXPECT_NEAR(evs[0], -1.0f, 1e-5f);
        EXPECT_NEAR(evs[1], +1.0f, 1e-5f);
        EXPECT_NEAR(legacy.mean_exposure_ev(), 0.0f, 1e-5f);
    }

    // Prior-centered Charbonnier residual anchor (exposure_prior_reg):
    // - Exact finite-difference parity on both GPU fast path (exposure_mean==0) and CPU fallback path.
    // - Strictly zero loss/grad at e == prior (even at +5.25 EV) and on unmasked NaN-prior frame.
    // - Bounded Charbonnier grad (< w_prior) even for -3.0 EV bad-frame outlier.
    // - Persists cleanly across serialize/deserialize; deserialize_inference clears stale priors.
    for (const float exp_mean_w : {0.0f, 0.5f}) {
        PPISPConfig pcfg = cfg;
        pcfg.exposure_mean = exp_mean_w;
        pcfg.color_mean = 0.0f;
        pcfg.exposure_prior_reg = 0.006f;
        pcfg.color_l2 = 0.0f;

        PPISP p(100, pcfg);
        p.register_frame(10, 1);
        p.register_frame(20, 1);
        p.register_frame(30, 2);
        p.register_frame(40, 2);
        p.finalize();
        p.set_exposure_priors({
            {10, -0.35f},
            {20, +4.16f},
            {30, +5.25f},
            {40, std::numeric_limits<float>::quiet_NaN()},
        });

        // Exactly at priors (+5.25 EV included) + arbitrary unmasked frame 40 -> 0 prior reg loss & grad.
        if (exp_mean_w == 0.0f) {
            p.exposure_params().copy_(Tensor::from_vector({-0.35f, +4.16f, +5.25f, -2.50f}, {4}, Device::CUDA));
            EXPECT_NEAR(p.reg_loss_gpu().cpu().to_vector()[0], 0.0f, 1e-7f);
            p.zero_grad();
            p.reg_backward(/*active_uid=*/-1);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto g0 = p.exposure_grad().cpu().to_vector();
            for (size_t i = 0; i < 4; ++i) {
                EXPECT_NEAR(g0[i], 0.0f, 1e-7f) << "frame " << i;
            }
        }

        // Perturbed exposures including a -3.0 EV bad-frame outlier on frame 10 and unmasked frame 40.
        const std::vector<float> test_ev{-3.35f, +4.51f, +5.25f, +2.80f};
        p.exposure_params().copy_(Tensor::from_vector(test_ev, {4}, Device::CUDA));
        p.zero_grad();
        p.reg_backward(/*active_uid=*/-1);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto anal = p.exposure_grad().cpu().to_vector();

        constexpr float h = 2.0e-3f;
        for (size_t i = 0; i < test_ev.size(); ++i) {
            auto ep = test_ev;
            auto em = test_ev;
            ep[i] += h;
            em[i] -= h;
            p.exposure_params().copy_(Tensor::from_vector(ep, {4}, Device::CUDA));
            const float lp = p.reg_loss_gpu().cpu().to_vector()[0];
            p.exposure_params().copy_(Tensor::from_vector(em, {4}, Device::CUDA));
            const float lm = p.reg_loss_gpu().cpu().to_vector()[0];
            const float fd = (lp - lm) / (2.0f * h);
            EXPECT_NEAR(anal[i], fd, 5.0e-4f) << "exp_mean_w=" << exp_mean_w << " frame=" << i;
        }

        if (exp_mean_w == 0.0f) {
            // Unmasked frame 40 must receive strictly 0 gradient.
            EXPECT_FLOAT_EQ(anal[3], 0.0f);
            // Active-frame gradient on -3.0 EV outlier frame 10 saturates strictly within [-w_prior, 0).
            p.exposure_params().copy_(Tensor::from_vector(test_ev, {4}, Device::CUDA));
            p.zero_grad();
            p.reg_backward(/*active_uid=*/10);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto act = p.exposure_grad().cpu().to_vector();
            EXPECT_NEAR(act[0], anal[0] * 4.0f, 1.0e-5f);
            EXPECT_LT(act[0], 0.0f);
            EXPECT_GE(act[0], -pcfg.exposure_prior_reg - 1.0e-6f);
            EXPECT_FLOAT_EQ(act[1], 0.0f);
            EXPECT_FLOAT_EQ(act[2], 0.0f);
            EXPECT_FLOAT_EQ(act[3], 0.0f);
        }

        // Checkpoint round-trip preserves exposure_prior_reg.
        {
            std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
            p.serialize(ss);
            PPISP loaded(10);
            loaded.deserialize(ss);
            EXPECT_FLOAT_EQ(loaded.get_config().exposure_prior_reg, pcfg.exposure_prior_reg);
            EXPECT_EQ(loaded.valid_exposure_prior_count(), 3);
        }
    }

    // deserialize_inference on a reused PPISP instance must clear stale exposure priors.
    {
        PPISP small_src(10, cfg);
        small_src.register_frame(0, 1);
        small_src.register_frame(1, 1);
        small_src.finalize();
        std::stringstream inf_ss(std::ios::in | std::ios::out | std::ios::binary);
        small_src.serialize_inference(inf_ss);

        EXPECT_EQ(ppisp.valid_exposure_prior_count(), 3);
        ppisp.deserialize_inference(inf_ss);
        EXPECT_EQ(ppisp.num_frames(), 2);
        EXPECT_EQ(ppisp.valid_exposure_prior_count(), 0);
        EXPECT_FLOAT_EQ(ppisp.mean_exposure_drift_vs_prior(), 0.0f);
    }
}

TEST(Phase1PhotometricTest, BilateralGridGentleBarrierFiniteDiffAndZeroDcBeyond4Ev) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int L = 4, H = 4, W = 4;
    BilateralGridConfig cfg{};
    cfg.per_image_adam = true;
    cfg.charbonnier_tv = true;
    cfg.linear_light = true;
    cfg.zero_prior_weight = 0.015f;
    cfg.lr = 0.20;
    cfg.final_lr_factor = 0.05;
    cfg.warmup_steps = 0;

    BilateralGrid grid(1, W, H, L, 200, cfg);
    std::vector<float> init_grid(static_cast<size_t>(9 * L * H * W), 0.0f);
    // Populate ch0 across interior, soft-limit boundary, and runaway values (-4.8, +4.8).
    for (int i = 0; i < L * H * W; ++i) {
        init_grid[static_cast<size_t>(i)] = -4.8f + 9.6f * (static_cast<float>(i) / static_cast<float>(L * H * W - 1));
    }
    grid.grids().copy_from(Tensor::from_vector(init_grid, {1, 9, L, H, W}, Device::CPU));

    // 1) Finite-difference parity of tv_loss_gpu vs tv_backward across +/-4.0 EV gentle range barrier.
    grid.zero_grad();
    grid.tv_backward(10.0f, 0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto g_anal = grid.grad_slice().cpu().to_vector();
    constexpr float h = 2.0e-3f;
    for (int idx : {0, 10, 31, 50, L * H * W - 1}) {
        auto gp = init_grid;
        auto gm = init_grid;
        gp[static_cast<size_t>(idx)] += h;
        gm[static_cast<size_t>(idx)] -= h;
        grid.grids().copy_from(Tensor::from_vector(gp, {1, 9, L, H, W}, Device::CPU));
        const float lp = grid.tv_loss_gpu(0).cpu().to_vector()[0] * 10.0f;
        grid.grids().copy_from(Tensor::from_vector(gm, {1, 9, L, H, W}, Device::CPU));
        const float lm = grid.tv_loss_gpu(0).cpu().to_vector()[0] * 10.0f;
        const float fd = (lp - lm) / (2.0f * h);
        EXPECT_NEAR(g_anal[static_cast<size_t>(idx)], fd, std::max(1.0e-3f, 5.0e-3f * std::fabs(fd)))
            << "TV FD mismatch at cell=" << idx << " ev=" << init_grid[static_cast<size_t>(idx)];
    }

    // 2) Visit-1 cold-start stays bounded in [-3.5, +3.0] EV.
    {
        BilateralGrid init_grid_obj(1, W, H, L, 100, cfg);
        const Tensor in_t = Tensor::full({3, 32, 32}, 0.05f, Device::CUDA, DataType::Float32);
        const Tensor gt_t = Tensor::full({3, 32, 32}, 0.99f, Device::CUDA, DataType::Float32);
        const Tensor guide_t = Tensor::full({32, 32}, 0.5f, Device::CUDA, DataType::Float32);
        const Tensor alpha_t = Tensor::full({32, 32}, 1.0f, Device::CUDA, DataType::Float32);
        init_grid_obj.initialize_image_exposure_from_luminance(0, in_t, gt_t, guide_t, alpha_t);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto v = init_grid_obj.grids().cpu().to_vector();
        for (int i = 0; i < L * H * W; ++i) {
            EXPECT_LE(v[static_cast<size_t>(i)], 3.0f + 1.0e-4f);
            EXPECT_GE(v[static_cast<size_t>(i)], -3.5f - 1.0e-4f);
        }
    }

    // 3) Serialization round-trip preserves schema v5 zero_prior_weight.
    std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
    grid.serialize(ss);
    BilateralGrid loaded(1, 2, 2, 2, 10);
    loaded.deserialize(ss);
    EXPECT_FLOAT_EQ(loaded.get_config().zero_prior_weight, cfg.zero_prior_weight);

    // 4) project_support_zero_dc keeps exact unit effective sRGB gain manifold even when cells exceed +/-4 EV.
    {
        std::vector<float> ch0_high(static_cast<size_t>(L * H * W), 0.0f);
        std::vector<float> support(static_cast<size_t>(L * H * W), 1.0f);
        for (int i = 0; i < L * H * W; ++i) {
            ch0_high[static_cast<size_t>(i)] = (i % 2 == 0) ? 5.2f : -4.8f;
        }
        Tensor d_ch0 = Tensor::from_vector(ch0_high, {1, L, H, W}, Device::CUDA);
        Tensor d_sup = Tensor::from_vector(support, {L, H, W}, Device::CUDA);
        Tensor d_id = Tensor::zeros({1}, Device::CUDA, DataType::Float32);
        kernels::launch_bilateral_grid_project_support_zero_dc(
            d_ch0.ptr<float>(), d_sup.ptr<float>(), d_id.ptr<float>(),
            1, L, H, W, nullptr, /*linear_light_ch0=*/true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto proj = d_ch0.cpu().to_vector();
        double gain_mean = 0.0;
        for (float g : proj) {
            gain_mean += std::exp2(static_cast<double>(g) / 2.2);
        }
        gain_mean /= static_cast<double>(proj.size());
        EXPECT_NEAR(gain_mean, 1.0, 1.0e-4)
            << "Unit sRGB gain manifold projection must stay exact beyond +/-4 EV";
    }
}

TEST(Phase1PhotometricTest, SolidSurfaceGuardAndDistortionBackPenetrationAbstention) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;

    constexpr int kW = 16;
    constexpr int kH = 16;
    constexpr size_t kN = static_cast<size_t>(kW * kH);

    // 1) build_solid_surface_guard_map:
    //    - Solid Keep (255) with >=2 consistent LAS neighbors at d=3.0m AND hollowing/penetrating
    //      rendered depth (d_exp=7.0m, d_med=9.0m, alpha=1.0) -> ACTIVE!
    //    - Same pixel sealed solid (d_exp=3.05m, d_med=3.0m, alpha=0.96) -> SELF-TERMINATES (0)!
    //    - Transition Keep (192), Exterior (176), Sky (128), Ignore (0) -> STRICTLY 0!
    //    - Isolated single-pixel LAS spike (<2 consistent neighbors) -> STRICTLY 0!
    std::vector<float> target_d(kN, 0.0f);
    std::vector<float> s1(kN, 3.05f * 0.96f);
    std::vector<float> alpha(kN, 0.96f);
    std::vector<float> med(kN, 3.0f);
    std::vector<uint8_t> mask(kN, 255u);

    // Fill a 4x4 patch at (2..5, 2..5) with consistent d_las = 3.0m (target code 0.30, scale=10).
    for (int y = 2; y <= 5; ++y) {
        for (int x = 2; x <= 5; ++x) {
            target_d[static_cast<size_t>(y * kW + x)] = 0.30f;
        }
    }
    // Non-penetrating surface at (2, 3) with healthy alpha=0.80 (d_exp=3.0m == d_surf) must stay 0!
    alpha[3 * kW + 2] = 0.80f;
    s1[3 * kW + 2] = 3.0f * 0.80f;
    med[3 * kW + 2] = 3.0f;
    // Severe sky-backed transparency hole at (2, 4) with alpha=0.40 (< 0.65) must activate guard.
    alpha[4 * kW + 2] = 0.40f;
    s1[4 * kW + 2] = 3.0f * 0.40f;
    med[4 * kW + 2] = 3.0f;
    // Hollow out (3, 3) (Solid 255), (4, 3) (Transition 192), (3, 4) (Exterior 176), (4, 4) (Sky 128).
    for (auto [x, y] : std::vector<std::pair<int, int>>{{3, 3}, {4, 3}, {3, 4}, {4, 4}}) {
        const size_t i = static_cast<size_t>(y * kW + x);
        alpha[i] = 1.0f;
        s1[i] = 7.0f;
        med[i] = 9.0f;
    }
    mask[3 * kW + 4] = 192u;
    mask[4 * kW + 3] = 176u;
    mask[4 * kW + 4] = 128u;
    // Isolated single-pixel LAS spike at (12, 12) with hollowing rendered depth -> <2 neighbors -> 0.
    target_d[12 * kW + 12] = 0.30f;
    alpha[12 * kW + 12] = 1.0f;
    s1[12 * kW + 12] = 8.0f;
    med[12 * kW + 12] = 9.0f;

    const Tensor d_tgt = Tensor::from_vector(target_d, {kH, kW}, Device::CUDA);
    const Tensor d_s1 = Tensor::from_vector(s1, {kH, kW}, Device::CUDA);
    const Tensor d_alpha = Tensor::from_vector(alpha, {kH, kW}, Device::CUDA);
    const Tensor d_med = Tensor::from_vector(med, {kH, kW}, Device::CUDA);
    Tensor d_mask = Tensor::empty({kH, kW}, Device::CUDA, DataType::UInt8);
    ASSERT_EQ(cudaMemcpy(d_mask.ptr<uint8_t>(), mask.data(), mask.size(), cudaMemcpyHostToDevice), cudaSuccess);
    Tensor ss_depth = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
    Tensor ss_weight = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);

    launch_build_solid_surface_guard_map(
        d_tgt.ptr<float>(), d_s1.ptr<float>(), d_alpha.ptr<float>(), d_med.ptr<float>(),
        kW, kH, 10.0f, 0.0f, 1.2f, ss_depth.ptr<float>(), ss_weight.ptr<float>(),
        nullptr, nullptr, nullptr, d_mask.ptr<uint8_t>(), nullptr,
        /*mask_segment_and_ignore=*/true, /*mask_ignore=*/false);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto ssd = ss_depth.cpu().to_vector();
    const auto ssw = ss_weight.cpu().to_vector();

    EXPECT_NEAR(ssd[3 * kW + 3], 3.0f, 1.0e-5f);
    EXPECT_GT(ssw[3 * kW + 3], 0.0f) << "Hollowing Solid Keep (255) LAS foreground must activate guard";
    EXPECT_FLOAT_EQ(ssw[2 * kW + 2], 0.0f) << "Already-solid LAS surface must self-terminate guard";
    EXPECT_FLOAT_EQ(ssw[3 * kW + 2], 0.0f) << "Non-penetrating alpha=0.80 surface must not inflate opacity";
    EXPECT_GT(ssw[4 * kW + 2], 0.0f) << "Severe sky-backed hole (alpha=0.40 < 0.65) must activate guard";
    EXPECT_FLOAT_EQ(ssw[3 * kW + 4], 0.0f) << "Transition Keep (192) foliage/wires/glass must stay excluded";
    EXPECT_FLOAT_EQ(ssw[4 * kW + 3], 0.0f) << "Exterior Transition (176) must stay excluded";
    EXPECT_FLOAT_EQ(ssw[4 * kW + 4], 0.0f) << "Sky (128) must stay excluded";
    EXPECT_FLOAT_EQ(ssw[12 * kW + 12], 0.0f) << "Isolated single-pixel LAS spike (<2 neighbors) must stay excluded";

    // Missing mask under SegmentAndIgnore must fail-closed (emit 0 everywhere).
    launch_build_solid_surface_guard_map(
        d_tgt.ptr<float>(), d_s1.ptr<float>(), d_alpha.ptr<float>(), d_med.ptr<float>(),
        kW, kH, 10.0f, 0.0f, 0.35f, ss_depth.ptr<float>(), ss_weight.ptr<float>(),
        nullptr, nullptr, nullptr, nullptr, nullptr,
        /*mask_segment_and_ignore=*/true, /*mask_ignore=*/false);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_FLOAT_EQ(ss_weight.cpu().to_vector()[3 * kW + 3], 0.0f)
        << "SegmentAndIgnore without mask buffer must fail-closed";

    // 2) solid_surface_opacity_pull helper semantics (on-shell vs background vs free-space vs dead/solid).
    EXPECT_GT(gsplat_lfs::solid_surface_opacity_pull(3.0f, 3.0f, 1.0f, 0.20f), 0.5f);
    EXPECT_FLOAT_EQ(gsplat_lfs::solid_surface_opacity_pull(10.0f, 3.0f, 1.0f, 0.20f), 0.0f)
        << "Background splat far behind LAS surface must receive zero pull";
    EXPECT_FLOAT_EQ(gsplat_lfs::solid_surface_opacity_pull(1.5f, 3.0f, 1.0f, 0.20f), 0.0f)
        << "Mid-air floater in front of LAS surface must receive zero pull";
    EXPECT_FLOAT_EQ(gsplat_lfs::solid_surface_opacity_pull(3.0f, 3.0f, 1.0f, 0.01f), 0.0f)
        << "Dead/prunable splat (< 0.03) must receive zero pull so MRNF can retire it";
    EXPECT_FLOAT_EQ(gsplat_lfs::solid_surface_opacity_pull(3.0f, 3.0f, 1.0f, 0.88f), 0.0f)
        << "Already-opaque splat (>= 0.85) must receive zero pull";

    // 3) depth_distortion_loss back-penetration abstention:
    //    When center pixel has valid LAS depth d_las=3.0m and rendered expected depth e=5.0m > 3.0 + 0.45,
    //    depth_distortion must abstain so it does not accelerate foreground guardrail collapse.
    {
        std::vector<float> s1_p(kN, 0.98f * 5.0f);
        std::vector<float> s2_p(kN, 0.98f * (5.0f * 5.0f + 4.0f));
        std::vector<float> a_p(kN, 0.98f);
        std::vector<float> m_p(kN, 5.0f);
        std::vector<float> p_p(kN, 0.0f);
        p_p[8 * kW + 8] = 0.30f; // center pixel d_las = 3.0m << e = 5.0m
        Tensor gs1 = Tensor::zeros({kH, kW}, Device::CUDA);
        Tensor gs2 = Tensor::zeros({kH, kW}, Device::CUDA);
        Tensor ga = Tensor::zeros({kH, kW}, Device::CUDA);
        Tensor gm = Tensor::zeros({kH, kW}, Device::CUDA);
        launch_depth_distortion_loss(
            Tensor::from_vector(s1_p, {kH, kW}, Device::CUDA).ptr<float>(),
            Tensor::from_vector(s2_p, {kH, kW}, Device::CUDA).ptr<float>(),
            Tensor::from_vector(a_p, {kH, kW}, Device::CUDA).ptr<float>(),
            gs1.ptr<float>(), gs2.ptr<float>(), ga.ptr<float>(),
            kW, kH, 0.06f, nullptr, nullptr,
            Tensor::from_vector(m_p, {kH, kW}, Device::CUDA).ptr<float>(),
            gm.ptr<float>(), 0.015f,
            Tensor::from_vector(p_p, {kH, kW}, Device::CUDA).ptr<float>(), 10.0f, 0.0f);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto gs1_v = gs1.cpu().to_vector();
        EXPECT_FLOAT_EQ(gs1_v[8 * kW + 8], 0.0f)
            << "depth_distortion must abstain when ray penetrates past center verified LAS depth";
        EXPECT_NE(gs1_v[8 * kW + 2], 0.0f)
            << "Unmeasured LAS hole pixel without back-penetration stays active";
    }

    // 4) End-to-end 3-kernel GPU backward parity (pixel, splat, micro/AoS) for solid_surface_depth/weight:
    //    - On-shell hollow splat (z=3.0m, opac~0.25) -> strictly NEGATIVE opacity grad (pulls opacity UP),
    //      exact match across all 3 backward kernels.
    //    - Background splat (z=9.0m, surf_d=3.0m) -> exact 0.0f opacity grad.
    //    - Free-space conflict (z=3.0m, surf_d=3.0m, fs_lim=4.0m) -> free_space wins (strictly POSITIVE grad).
    {
        using namespace geosun::splat::training;
        Camera cam(
            Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
            32.0f, 32.0f, 8.0f, 8.0f, Tensor{}, Tensor{},
            geosun::splat::core::CameraModelType::PINHOLE, "solid_surf_parity.png", {}, {}, kW, kH, 0, 0);

        auto run_ss = [&](const float z_splat, const float surf_d_val, const float surf_w_val,
                          const float fs_lim_val = 0.0f, const float fs_w_val = 0.0f) {
            // logit(-1.1) -> sigmoid ~= 0.25
            SplatData splats(
                0,
                Tensor::from_vector({0.0f, 0.0f, z_splat}, {1, 3}, Device::CUDA),
                Tensor::from_vector({0.0f, 0.0f, 0.0f}, {1, 1, 3}, Device::CUDA),
                Tensor::empty({1, 0, 3}, Device::CUDA),
                Tensor::from_vector({-0.4f, -0.4f, -3.5f}, {1, 3}, Device::CUDA),
                Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA),
                Tensor::from_vector({-1.1f}, {1, 1}, Device::CUDA),
                1.0f);
            Tensor bg = Tensor::zeros({3}, Device::CUDA);
            const Tensor zero_img = Tensor::zeros({3, kH, kW}, Device::CUDA);
            const Tensor zero_alpha = Tensor::zeros({kH, kW}, Device::CUDA);
            const Tensor zero_depth = Tensor::zeros({kH, kW}, Device::CUDA);
            const Tensor zero_depth_sq = Tensor::zeros({kH, kW}, Device::CUDA);
            const Tensor zero_normal = Tensor::zeros({3, kH, kW}, Device::CUDA);
            const Tensor ss_d_t = Tensor::full({kH, kW}, surf_d_val, Device::CUDA, DataType::Float32);
            const Tensor ss_w_t = Tensor::full({kH, kW}, surf_w_val, Device::CUDA, DataType::Float32);
            const Tensor fs_lim_t =
                fs_lim_val > 0.0f ? Tensor::full({kH, kW}, fs_lim_val, Device::CUDA, DataType::Float32) : Tensor{};
            const Tensor fs_w_t =
                fs_w_val > 0.0f ? Tensor::full({kH, kW}, fs_w_val, Device::CUDA, DataType::Float32) : Tensor{};

            auto fwd = gsplat_rasterize_forward(cam, splats, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
            EXPECT_TRUE(fwd.has_value()) << fwd.error();
            const auto& ctx = fwd->second;

            auto run_raw = [&](const bool use_splat) {
                Tensor v_means = Tensor::zeros({1, 3}, Device::CUDA);
                Tensor v_quats = Tensor::zeros({1, 4}, Device::CUDA);
                Tensor v_scales = Tensor::zeros({1, 3}, Device::CUDA);
                Tensor v_colors = Tensor::zeros(
                    {1, gsplat_lfs::splat_color_stride_for_channels(ctx.channels)}, Device::CUDA);
                Tensor v_opac = Tensor::zeros({1}, Device::CUDA);
                gsplat_lfs::RenderGradPlanes gp{
                    zero_img.ptr<float>(), zero_depth.ptr<float>(),
                    zero_normal.ptr<float>(), zero_depth_sq.ptr<float>()};
                gsplat_lfs::ExtraDepthBwd ed{};
                ed.solid_surface_depth = ss_d_t.ptr<float>();
                ed.solid_surface_weight = ss_w_t.ptr<float>();
                if (fs_lim_t.is_valid() && fs_w_t.is_valid()) {
                    ed.free_space_limit = fs_lim_t.ptr<float>();
                    ed.free_space_weight = fs_w_t.ptr<float>();
                }
                ed.value_only_depth_channel = true;
                ed.value_only_normal_grad = true;
                ed.value_only_median_alpha = true;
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
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    ctx.stream, gsplat_lfs::TileRange{}, fp,
                    {}, nullptr, gp, false, ed, ctx.vis_gids_ptr);
                EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                return v_opac.cpu().to_vector()[0];
            };
            const float op_pix = run_raw(false);
            const float op_splat = run_raw(true);

            AdamOptimizer opt(splats, AdamConfig{});
            opt.allocate_gradients();
            opt.zero_grad(0);
            gsplat_lfs::FusedScatterPostBwd fused_probe{};
            fused_probe.mrnf_fold = true;
            bool micro_ran = false;
            gsplat_rasterize_backward(
                fwd->second, zero_img, zero_alpha, splats, opt, {}, {}, {},
                zero_depth, zero_normal, 0.f, {}, {}, zero_depth_sq, -1,
                Tensor{}, fs_lim_t, fs_w_t, Tensor{}, true,
                &fused_probe, &micro_ran, Tensor{}, false, ss_d_t, ss_w_t);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            EXPECT_TRUE(micro_ran) << "solid_surface guard must execute bwd_micro_kernel / CompactVjp AoS!";
            const float op_micro = opt.get_grad(ParamType::Opacity).cpu().to_vector()[0];
            return std::tuple{op_pix, op_splat, op_micro};
        };

        const auto [on_p, on_s, on_m] = run_ss(3.0f, 3.0f, 1.0e-3f);
        EXPECT_LT(on_p, -1.0e-3f) << "On-shell hollow LAS foreground must pull opacity UP (negative dL/dopac)";
        EXPECT_NEAR(on_s, on_p, 1.0e-5f);
        EXPECT_NEAR(on_m, on_p, 1.0e-5f);

        const auto [bg_p, bg_s, bg_m] = run_ss(9.0f, 3.0f, 1.0e-3f);
        EXPECT_FLOAT_EQ(bg_p, 0.0f) << "Distant background splat must receive zero solid-surface pull";
        EXPECT_FLOAT_EQ(bg_s, 0.0f);
        EXPECT_FLOAT_EQ(bg_m, 0.0f);

        const auto [fs_p, fs_s, fs_m] = run_ss(3.0f, 3.0f, 1.0e-3f, 4.0f, 1.0e-3f);
        EXPECT_GT(fs_p, 1.0e-3f) << "free_space must override solid_surface pull on in-front floaters";
        EXPECT_NEAR(fs_s, fs_p, 1.0e-5f);
        EXPECT_NEAR(fs_m, fs_p, 1.0e-5f);
    }
}
