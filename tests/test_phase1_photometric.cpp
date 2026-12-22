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
#include "training/kernels/grad_alpha.hpp"
#include "training/kernels/mask_preprocess.hpp"
#include "training/kernels/mrnf_kernels.hpp"
#include "training/kernels/normal_loss.hpp"
#include "training/optimizer/adam_optimizer.hpp"
#include "training/rasterization/gsplat/GeometryFeatures.h"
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

    constexpr uint32_t kN = 10u;
    constexpr float kW = 0.02f;
    constexpr float kTinyW = 1.0e-20f;
    constexpr double kNoiseFloor = 0.08;
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float th40 = 40.0f * 3.14159265f / 180.0f;
    const float th70 = 70.0f * 3.14159265f / 180.0f;
    const float th4 = 4.0f * 3.14159265f / 180.0f;
    const float th35 = 35.0f * 3.14159265f / 180.0f;

    // 0: Horizontal shelf on planar wall: s=(9mm along X, 0.34mm along Y, 3.5mm sticking out along Z).
    // 1: 40-deg tilted disk on planar wall: s=(9mm, 9mm, 0.3mm), thin Z (0.3mm < 0.04*9mm) gets exact zero scale grad.
    // 2: 70-deg tilted ellipsoid: s=(9mm, 4.5mm, 0.3mm), proves monotone rotation torque even at large tilt (no L1 flip).
    // 3: Isotropic sphere s=(5mm, 5mm, 5mm) at arbitrary orientation: exact zero rotation torque (SO(3)-equivariant).
    // 4: Aligned flat wall surfel within 4-deg normal-map noise: exact zero grad on all scales and quats.
    // 5: Equal 90-deg dihedral crease (50% (0,0,-1) + 50% (1,0,0), c_g = cos 45 = 0.7071): surfel on Plane 1 -> exact zero!
    // 6: Asymmetric 90-deg crease (75% (0,0,-1) + 25% (1,0,0)): surfel on majority Plane 1 -> exact zero!
    // 7: Resolution-invariant tiny W = 1e-20 horizontal shelf: must produce exact scaled Z shrink (not zeroed by abs cutoff).
    // 8: Degenerate zero quaternion with active nprior: must emit exact 0 (zero NaN poisoning).
    // 9: NaN log-scale component with active nprior: must emit exact 0 (zero NaN poisoning).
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

    // Exact double-precision scalar energy matching accumulate_normal_flatness_vjp (s_max detached).
    auto eval_flat_energy = [&](const double ls0, const double ls1, const double ls2,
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

    // Row 0 (horizontal shelf): shrinks ONLY protruding Z; orthogonal X & Y stroke axes are exact zero.
    EXPECT_FLOAT_EQ(vs[0 * 3 + 0], 0.0f);
    EXPECT_FLOAT_EQ(vs[0 * 3 + 1], 0.0f);
    EXPECT_GT(vs[0 * 3 + 2], 1.0e-3f);
    {
        constexpr double kEps = 1.0e-5;
        const double fd_z = (eval_flat_energy(scales_h[0], scales_h[1], double(scales_h[2]) + kEps,
                                              1, 0, 0, 0, 0.0090, kW) -
                             eval_flat_energy(scales_h[0], scales_h[1], double(scales_h[2]) - kEps,
                                              1, 0, 0, 0, 0.0090, kW)) /
                            (2.0 * kEps);
        EXPECT_NEAR(vs[0 * 3 + 2], float(fd_z), std::max(1.0e-6f, 1.0e-3f * std::fabs(float(fd_z))));
    }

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
            const double fd = (eval_flat_energy(p[0], p[1], p[2], qw, qx, qy, qz, 0.0090, kW) -
                               eval_flat_energy(m[0], m[1], m[2], qw, qx, qy, qz, 0.0090, kW)) /
                              (2.0 * kEps);
            EXPECT_NEAR(vs[row * 3 + a], float(fd), std::max(1.0e-6f, 1.0e-3f * std::fabs(float(fd))))
                << "row " << row << " scale " << a;
        }
        for (int a = 0; a < 4; ++a) {
            double p[4] = {qw, qx, qy, qz}, m[4] = {qw, qx, qy, qz};
            p[a] += kEps;
            m[a] -= kEps;
            const double fd = (eval_flat_energy(ls0, ls1, ls2, p[0], p[1], p[2], p[3], 0.0090, kW) -
                               eval_flat_energy(ls0, ls1, ls2, m[0], m[1], m[2], m[3], 0.0090, kW)) /
                              (2.0 * kEps);
            EXPECT_NEAR(vq[row * 4 + a], float(fd), std::max(1.0e-6f, 1.0e-3f * std::fabs(float(fd))))
                << "row " << row << " quat " << a;
        }
    }

    // Row 3 (isotropic sphere): exact zero rotation torque (SO(3)-invariant), positive scale shrink.
    for (int a = 0; a < 4; ++a) {
        EXPECT_NEAR(vq[3 * 4 + a], 0.0f, 1.0e-6f) << "sphere quat " << a;
    }
    EXPECT_GT(vs[3 * 3 + 0] + vs[3 * 3 + 1] + vs[3 * 3 + 2], 1.0e-3f);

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
}

TEST(Phase1PhotometricTest, UnifiedNormalPriorBackwardParityAcrossMicroSplatPixelAndMasks) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;
    using namespace geosun::splat::training::kernels;

    constexpr int kW = 64;
    constexpr int kH = 64;
    constexpr size_t kPix = static_cast<size_t>(kW) * kH;
    constexpr size_t kN = 4;

    Camera cam(
        Tensor::eye(3, Device::CPU),
        Tensor::zeros({3}, Device::CPU),
        60.0f, 60.0f, 32.0f, 32.0f,
        Tensor{}, Tensor{},
        geosun::splat::core::CameraModelType::PINHOLE,
        "unified_norm_prior_test",
        std::filesystem::path{}, std::filesystem::path{},
        kW, kH, 0);

    // 4 well-separated splats at Z = 2.0m (plus splat 1 occluded directly behind splat 0 along the same ray at Z = 2.2m):
    //   0: Front horizontal shelf at (-0.45, -0.45, 2.0) on planar Solid wall -> strong Z-scale shrink.
    //   1: Smaller horizontal shelf at (-0.495, -0.495, 2.2) directly behind splat 0's opaque core -> occluded (T << 1).
    //   2: Flat wall surfel at (+0.45, -0.45, 2.0) straddling 90-deg normal corner seam (x == 45) -> zero flatness grad.
    //   3: Horizontal shelf at (-0.45, +0.45, 2.0) inside Transition (192) mask band -> zero flatness grad.
    const std::vector<float> means_h = {
        -0.450f, -0.450f, 2.00f,
        -0.495f, -0.495f, 2.20f,
         0.450f, -0.450f, 2.00f,
        -0.450f,  0.450f, 2.00f,
    };
    const std::vector<float> scales_h = {
        std::log(0.12f), std::log(0.08f), std::log(0.06f),
        std::log(0.04f), std::log(0.015f), std::log(0.025f),
        std::log(0.10f), std::log(0.10f), std::log(0.002f),
        std::log(0.10f), std::log(0.04f), std::log(0.06f),
    };
    const std::vector<float> quats_h = {
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
    };
    const std::vector<float> opacs_h = {6.0f, 4.0f, 4.0f, 4.0f}; // sigmoid(6) = 0.9975 (opaque front core)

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
        Tensor{}, Tensor{}, nullptr, nullptr, normal_prior);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto vs_micro = opt.get_grad(ParamType::Scaling).cpu().to_vector();
    const auto vq_micro = opt.get_grad(ParamType::Rotation).cpu().to_vector();

    auto run_raw_bwd = [&](const bool use_splat) {
        const uint32_t active_n = ctx.vis_gids_ptr != nullptr ? ctx.nnz : ctx.N;
        Tensor v_means = Tensor::zeros({kN, 3}, Device::CUDA);
        Tensor v_quats = Tensor::zeros({kN, 4}, Device::CUDA);
        Tensor v_scales = Tensor::zeros({kN, 3}, Device::CUDA);
        Tensor v_colors = Tensor::zeros({active_n, ctx.channels}, Device::CUDA);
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

    // Wide 20x20 opaque front layer at median_depth = 2.0m in front of 6.0m verified LAS:
    // MUST emit negative bounded limit (-5.40m = 1x base weight, NEVER self-silenced to 1.80m
    // and NEVER 10x/25x wide-air over-boosted!).
    for (int y = 6; y < 26; ++y) {
        for (int x = 6; x < 26; ++x) {
            median[static_cast<size_t>(y) * kW + x] = 2.0f;
        }
    }
    // Single LAS hole pixel at (10, 38): without target_normal, 3x3 around it MUST emit 0.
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

    // Opaque front violation center (16, 16): negative bounded limit = -(6.0 - 0.6) = -5.40m, weight = 1x base_w
    EXPECT_NEAR(lim[16 * kW + 16], -5.40f, 1e-4f);
    EXPECT_NEAR(wt[16 * kW + 16], base_w, base_w * 0.02f);

    // Unobstructed background (36, 16): positive limit = +5.40m
    EXPECT_NEAR(lim[16 * kW + 36], 5.40f, 1e-4f);
    EXPECT_NEAR(wt[16 * kW + 36], base_w, base_w * 0.02f);

    // Without target_normal, 3x3 around LAS hole (10, 38) emits 0; pixel 2 steps away (12, 38) is active!
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const size_t p = static_cast<size_t>(38 + dy) * kW + (10 + dx);
            EXPECT_FLOAT_EQ(lim[p], 0.0f);
            EXPECT_FLOAT_EQ(wt[p], 0.0f);
        }
    }
    EXPECT_NEAR(lim[38 * kW + 12], 5.40f, 1e-4f);
    EXPECT_NEAR(wt[38 * kW + 12], base_w, base_w * 0.02f);

    // With smooth target_normal (continuous background wall), adjacent pixel (11, 38) has 8/9 valid LAS
    // and smooth normals -> recovers free_space! Across a normal edge (40, 38), still abstains!
    std::vector<float> tnorm(static_cast<size_t>(3 * kW * kH), 0.0f);
    for (int i = 0; i < kW * kH; ++i) {
        tnorm[2 * static_cast<size_t>(kW * kH) + i] = 1.0f; // smooth (0, 0, 1)
    }
    // Create a 90-deg normal edge (doorframe lip) at x = 28 with a LAS hole at (28, 38).
    for (int y = 0; y < kH; ++y) {
        for (int x = 28; x < 34; ++x) {
            const size_t i = static_cast<size_t>(y) * kW + x;
            tnorm[0 * static_cast<size_t>(kW * kH) + i] = 1.0f;
            tnorm[2 * static_cast<size_t>(kW * kH) + i] = 0.0f;
        }
    }
    target[static_cast<size_t>(38) * kW + 28] = 0.0f;
    const Tensor d_target2 = Tensor::from_vector(target, {kH, kW}, Device::CUDA);
    const Tensor d_tnorm = Tensor::from_vector(tnorm, {3, kH, kW}, Device::CUDA);
    launch_build_free_space_map(
        d_target2.ptr<float>(), kW, kH, kScale, kShift, kWeight,
        lim_dev.ptr<float>(), wt_dev.ptr<float>(),
        nullptr, nullptr, nullptr, d_median.ptr<float>(), d_tnorm.ptr<float>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto lim2 = lim_dev.cpu().to_vector();
    // Hole itself (10, 38) remains 0; smooth neighbor (11, 38) recovers +5.40m;
    // normal-edge neighbor (27, 38) next to 90-deg crease at x=28 MUST still abstain!
    EXPECT_FLOAT_EQ(lim2[38 * kW + 10], 0.0f);
    EXPECT_NEAR(lim2[38 * kW + 11], 5.40f, 1e-4f);
    EXPECT_FLOAT_EQ(lim2[38 * kW + 27], 0.0f);

    // Preserve dimensionless angular cross-section + relative depth-gap gating coverage,
    // and verify negative bounded limit ALWAYS returns exact 1x base weight (never 10x boost).
    constexpr float kFsW = 1.0e-5f;
    const float wire_mid = gsplat_lfs::free_space_mid_scale(0.25f, 0.015f, 0.015f);
    EXPECT_FLOAT_EQ(wire_mid, 0.015f);
    EXPECT_FLOAT_EQ(gsplat_lfs::free_space_effective_weight(2.0f, 2.0f, 4.0f, kFsW, wire_mid), kFsW);
    const float wide_mid = gsplat_lfs::free_space_mid_scale(0.37f, 0.26f, 0.004f);
    EXPECT_NEAR(gsplat_lfs::free_space_effective_weight(2.2f, 2.2f, 3.5f, kFsW, wide_mid), 10.0f * kFsW, 1e-9f);
    EXPECT_FLOAT_EQ(gsplat_lfs::free_space_effective_weight(2.2f, 2.2f, -3.5f, kFsW, wide_mid), kFsW);
    EXPECT_FLOAT_EQ(gsplat_lfs::free_space_effective_weight(3.5f, 3.5f, 3.5f, kFsW, wide_mid), 0.0f);
    EXPECT_FLOAT_EQ(gsplat_lfs::free_space_effective_weight(3.5f, 3.5f, -3.5f, kFsW, wide_mid), 0.0f);
    EXPECT_FALSE(gsplat_lfs::is_free_space_limit_active(std::numeric_limits<float>::quiet_NaN()));
    EXPECT_FALSE(gsplat_lfs::is_free_space_limit_active(0.0f));
    EXPECT_FALSE(gsplat_lfs::is_free_space_limit_active(-0.0f));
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

    // Front surface at z=2.0m (opac=0.5), local behind ghost at z=2.85m (inside 2.5+0.5=3.0m shell),
    // and far independent background at z=6.0m (beyond max_shell_lim -> must be spared).
    auto make_three_splats = []() {
        return SplatData(
            0,
            Tensor::from_vector({0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 2.85f, 0.0f, 0.0f, 6.0f}, {3, 3}, Device::CUDA),
            Tensor::from_vector({0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, {3, 1, 3}, Device::CUDA),
            Tensor::empty({3, 0, 3}, Device::CUDA),
            Tensor::from_vector({-0.7f, -0.7f, -2.5f, -2.3f, -2.3f, -2.5f, -1.5f, -1.5f, -2.5f}, {3, 3}, Device::CUDA),
            Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {3, 4}, Device::CUDA),
            Tensor::from_vector({0.0f, 0.0f, 0.0f}, {3, 1}, Device::CUDA),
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

    auto splats = make_three_splats();
    splats._densification_info = Tensor::zeros({2, 3}, Device::CUDA, DataType::Float32);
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
        r.v_means = Tensor::zeros({3, 3}, Device::CUDA);
        Tensor v_quats = Tensor::zeros({3, 4}, Device::CUDA);
        r.v_scales = Tensor::zeros({3, 3}, Device::CUDA);
        r.v_colors = Tensor::zeros({3, ctx.channels}, Device::CUDA);
        r.v_opac = Tensor::zeros({3}, Device::CUDA);
        r.dens_w = Tensor::zeros({3}, Device::CUDA);
        r.dens_e = Tensor::zeros({3}, Device::CUDA);
        r.edge = Tensor::zeros({3}, Device::CUDA);
        r.peak = Tensor::zeros({3}, Device::CUDA);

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
    std::vector<int> gids_host = {0, 1, 2};
    if (ctx.vis_gids_ptr != nullptr && ctx.nnz > 0) {
        gids_host = Tensor::from_blob(
            ctx.vis_gids_ptr, {ctx.nnz}, Device::CUDA, DataType::Int32).cpu().to_vector_int();
    }
    const auto pix = run_raw_bwd(false);
    const auto splat = run_raw_bwd(true);

    // 2) Production gsplat_rasterize_backward (dispatches bwd_micro_kernel + AoS scatter).
    Tensor peak_micro = Tensor::zeros({3}, Device::CUDA);
    Tensor edge_micro = Tensor::zeros({3}, Device::CUDA);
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

    // Local behind ghost (1, z=2.85m inside [2.5, 3.0]m shell) receives direct positive suppression (> 0),
    // dead blend_peak, and suppressed normal / densification / edge gradients.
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

    // Independent far background (2, z=6.0m > 3.0m max_shell_lim): spared across all 3 kernels
    // (zero self-sealing opacity penalty, real blend_peak, real edge/dens/normal grads).
    EXPECT_FLOAT_EQ(op_pix[2], 0.0f);
    EXPECT_FLOAT_EQ(op_splat[2], 0.0f);
    EXPECT_FLOAT_EQ(op_micro[2], 0.0f);
    EXPECT_GT(pk_pix[2], 0.05f);
    EXPECT_NEAR(pk_splat[2], pk_pix[2], 1e-5f);
    EXPECT_NEAR(pk_micro[2], pk_pix[2], 1e-5f);
    EXPECT_GT(ed_pix[2], 0.05f);
    EXPECT_NEAR(ed_splat[2], ed_pix[2], 1e-5f);
    EXPECT_NEAR(ed_micro[2], ed_pix[2], 1e-5f);
    EXPECT_GT(dw_pix[2], 0.05f);
    EXPECT_NEAR(dw_splat[2], dw_pix[2], 1e-5f);
    EXPECT_NEAR(di_micro[2], dw_pix[2], 1e-5f);

    // Normal color grads (channels 4..6): front and far background non-zero, local ghost strictly zero.
    int vid_front = -1, vid_back = -1, vid_far = -1;
    for (int v = 0; v < static_cast<int>(gids_host.size()); ++v) {
        if (gids_host[v] == 0) vid_front = v;
        if (gids_host[v] == 1) vid_back = v;
        if (gids_host[v] == 2) vid_far = v;
    }
    ASSERT_GE(vid_front, 0);
    ASSERT_GE(vid_back, 0);
    ASSERT_GE(vid_far, 0);
    EXPECT_GT(std::fabs(vc_splat[static_cast<size_t>(vid_front) * ctx.channels + 4]), 1e-4f);
    EXPECT_FLOAT_EQ(vc_splat[static_cast<size_t>(vid_back) * ctx.channels + 4], 0.0f);
    EXPECT_FLOAT_EQ(vc_splat[static_cast<size_t>(vid_back) * ctx.channels + 5], 0.0f);
    EXPECT_FLOAT_EQ(vc_splat[static_cast<size_t>(vid_back) * ctx.channels + 6], 0.0f);
    EXPECT_GT(std::fabs(vc_splat[static_cast<size_t>(vid_far) * ctx.channels + 4]), 1e-4f);

    // Zero spatial/scale repulsion from self-sealing (only opacity + normal quaternion grads).
    for (float v : vm_splat) EXPECT_FLOAT_EQ(v, 0.0f);
    for (float v : vs_splat) EXPECT_FLOAT_EQ(v, 0.0f);

    // 3) Front (z=2.0m) + ONLY far background (z=6.0m, no local ghost): far background MUST NOT
    //    feed behind_buf to reinforce front opacity.
    {
        SplatData far_only(
            0,
            Tensor::from_vector({0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 6.0f}, {2, 3}, Device::CUDA),
            Tensor::from_vector({0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, {2, 1, 3}, Device::CUDA),
            Tensor::empty({2, 0, 3}, Device::CUDA),
            Tensor::from_vector({-0.7f, -0.7f, -2.5f, -1.5f, -1.5f, -2.5f}, {2, 3}, Device::CUDA),
            Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {2, 4}, Device::CUDA),
            Tensor::from_vector({0.0f, 0.0f}, {2, 1}, Device::CUDA),
            1.0f);
        far_only._densification_info = Tensor::zeros({2, 2}, Device::CUDA, DataType::Float32);
        AdamOptimizer opt2(far_only, AdamConfig{});
        opt2.allocate_gradients();
        opt2.zero_grad(0);
        auto fwd2 = gsplat_rasterize_forward(
            cam, far_only, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
        ASSERT_TRUE(fwd2.has_value()) << fwd2.error();
        Tensor pk2 = Tensor::zeros({2}, Device::CUDA);
        Tensor ed2 = Tensor::zeros({2}, Device::CUDA);
        gsplat_rasterize_backward(
            fwd2->second, zero_img, zero_alpha, far_only, opt2, err_map, edge_map, ed2,
            zero_depth, grad_normal, 0.f, {}, pk2, zero_depth_sq, -1,
            Tensor{}, Tensor{}, Tensor{}, Tensor{}, true, bk_lim, bk_wt);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto op2 = opt2.get_grad(ParamType::Opacity).cpu().to_vector();
        EXPECT_FLOAT_EQ(op2[0], 0.0f);
        EXPECT_FLOAT_EQ(op2[1], 0.0f);
    }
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

        // Even color-matching local deep ghost past deep_lim (> 2.07236) within max_shell_lim (~2.572) is caught.
        const auto match_deep = gsplat_lfs::eval_behind_surface(
            2.40f, 0.10f, -2.012f, 0.01f, true, 0.85f, 0.85f, 0.85f, 0.85f, 0.85f, 0.85f);
        EXPECT_TRUE(match_deep.is_deep);
        EXPECT_TRUE(match_deep.suppress_ghost_meta);
        EXPECT_NEAR(match_deep.opac_weight, 0.10f * 0.01f, 1e-7f);

        // Beyond local shell (depth > max_shell_lim ~ 2.572m):
        // - Never penalizes opacity or feeds behind_buf (is_deep == false, opac_weight == 0.0f).
        // - Through a semi-transparent front (T_cur > kBehindShallowMaxT): completely spared (suppress_ghost_meta == false).
        // - Behind an opaque verified solid wall (T_cur <= kBehindShallowMaxT): suppresses fake occluded
        //   ghost metadata (suppress_ghost_meta == true) so under-floor/behind-wall mirror reflections
        //   cannot earn fake blend_peak / keep_covered protection, while still applying zero opacity erosion.
        for (const float far_d : {3.20f, 10.2f}) {
            const auto far_open = gsplat_lfs::eval_behind_surface(
                far_d, 0.45f, -2.012f, 0.01f, true, 0.1f, 0.1f, 0.1f, 0.85f, 0.85f, 0.85f);
            EXPECT_FALSE(far_open.is_deep);
            EXPECT_FALSE(far_open.is_shallow_discordant);
            EXPECT_FALSE(far_open.suppress_ghost_meta);
            EXPECT_FLOAT_EQ(far_open.opac_weight, 0.0f);

            const auto far_occ = gsplat_lfs::eval_behind_surface(
                far_d, 0.10f, -2.012f, 0.01f, true, 0.1f, 0.1f, 0.1f, 0.85f, 0.85f, 0.85f);
            EXPECT_FALSE(far_occ.is_deep);
            EXPECT_FALSE(far_occ.is_shallow_discordant);
            EXPECT_TRUE(far_occ.suppress_ghost_meta);
            EXPECT_FLOAT_EQ(far_occ.opac_weight, 0.0f);
        }
        const auto inf_bg = gsplat_lfs::eval_behind_surface(
            std::numeric_limits<float>::infinity(), 0.10f, -2.012f, 0.01f, true, 0.1f, 0.1f, 0.1f, 0.85f, 0.85f, 0.85f);
        EXPECT_FALSE(inf_bg.is_deep);
        EXPECT_FALSE(inf_bg.is_shallow_discordant);
        EXPECT_FALSE(inf_bg.suppress_ghost_meta);
        EXPECT_FLOAT_EQ(inf_bg.opac_weight, 0.0f);
        // Relative shell check at 7.7m (max_shell = 7.7 + 0.231 + 1.155 = 9.086m): 8.5m caught, 10.2m spared opacity.
        const auto mid_deep = gsplat_lfs::eval_behind_surface(
            8.50f, 0.10f, -7.7f, 0.01f, false, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);
        EXPECT_TRUE(mid_deep.is_deep);
        const auto far_room_open = gsplat_lfs::eval_behind_surface(
            10.20f, 0.30f, -7.7f, 0.01f, false, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);
        EXPECT_FALSE(far_room_open.is_deep);
        EXPECT_FALSE(far_room_open.suppress_ghost_meta);
        EXPECT_FLOAT_EQ(far_room_open.opac_weight, 0.0f);
        const auto far_room_occ = gsplat_lfs::eval_behind_surface(
            10.20f, 0.10f, -7.7f, 0.01f, false, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);
        EXPECT_FALSE(far_room_occ.is_deep);
        EXPECT_TRUE(far_room_occ.suppress_ghost_meta);
        EXPECT_FLOAT_EQ(far_room_occ.opac_weight, 0.0f);

        // NaN bk_lim or NaN depth must safely no-op (never treated as active).
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        EXPECT_FALSE(gsplat_lfs::is_behind_limit_active(qnan));
        EXPECT_FALSE(gsplat_lfs::is_behind_limit_active(0.0f));
        EXPECT_FALSE(gsplat_lfs::is_behind_limit_active(-0.0f));
        const auto nan_eval = gsplat_lfs::eval_behind_surface(
            2.5f, 0.05f, qnan, 0.01f, true, 0.1f, 0.1f, 0.1f, 0.9f, 0.9f, 0.9f);
        EXPECT_FALSE(nan_eval.is_deep);
        EXPECT_FALSE(nan_eval.is_shallow_discordant);
        EXPECT_FLOAT_EQ(nan_eval.opac_weight, 0.0f);
        const auto nan_depth = gsplat_lfs::eval_behind_surface(
            qnan, 0.05f, -2.012f, 0.01f, true, 0.1f, 0.1f, 0.1f, 0.9f, 0.9f, 0.9f);
        EXPECT_FALSE(nan_depth.is_deep);
        EXPECT_FLOAT_EQ(nan_depth.opac_weight, 0.0f);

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

TEST(Phase1PhotometricTest, ClippedHighlightMaskAndDensifyErrorPreservesSolidAlphaHoles) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;

    // 1x6 image covering 6 regimes when explicit loss_saturation_threshold > 0:
    //  0: normal unclipped pixel (gt=[0.50, 0.50, 0.50], pred=[0.20, 0.20, 0.20])      -> 1.0 * base_w
    //  1: warm sunlit wall / neon (gt=[0.996, 0.941, 0.863], min < 0.98)              -> 1.0 * base_w
    //  2: converging white lamp (gt=[0.996, 0.996, 0.996], pred=[0.25, 0.25, 0.25])   -> 1.0 * base_w
    //  3: yellow-tinted render on white lamp (gt=0.996, pred=[1.00, 0.98, 0.45])      -> 1.0 * base_w
    //  4: mutually all-channel clipped white (gt=0.996, pred=[0.99, 0.99, 0.99])      -> 0.0
    //  5: masked-out pixel (base_w=0.0, gt=0.996)                                     -> 0.0
    constexpr int kH = 1;
    constexpr int kW = 6;
    constexpr float kThresh = 0.98f;

    const std::vector<float> pred_chw = {
        0.20f, 0.99f, 0.25f, 1.00f, 0.99f, 0.20f,
        0.20f, 0.99f, 0.25f, 0.98f, 0.99f, 0.20f,
        0.20f, 0.99f, 0.25f, 0.45f, 0.99f, 0.20f,
    };
    const std::vector<uint8_t> gt_u8_chw = {
        128, 254, 254, 254, 254, 254,
        128, 240, 254, 254, 254, 254,
        128, 220, 254, 254, 254, 254,
    };
    std::vector<float> gt_f32_chw(gt_u8_chw.size());
    for (size_t i = 0; i < gt_u8_chw.size(); ++i) {
        gt_f32_chw[i] = static_cast<float>(gt_u8_chw[i]) / 255.0f;
    }
    const std::vector<float> base_w = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.0f};

    const Tensor d_pred = Tensor::from_vector(pred_chw, {3, kH, kW}, Device::CUDA);
    Tensor d_gt_u8 = Tensor::empty({3, kH, kW}, Device::CUDA, DataType::UInt8);
    ASSERT_EQ(cudaMemcpy(d_gt_u8.ptr<uint8_t>(), gt_u8_chw.data(), gt_u8_chw.size(), cudaMemcpyHostToDevice),
              cudaSuccess);
    const Tensor d_gt_f32 = Tensor::from_vector(gt_f32_chw, {3, kH, kW}, Device::CUDA);
    const Tensor d_base = Tensor::from_vector(base_w, {kH, kW}, Device::CUDA);
    Tensor out_u8 = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
    Tensor out_f32 = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);

    launch_apply_saturation_mask_u8(
        d_pred.ptr<float>(), d_gt_u8.ptr<uint8_t>(), d_base.ptr<float>(),
        out_u8.ptr<float>(), kH, kW, kThresh, nullptr);
    launch_apply_saturation_mask(
        d_pred.ptr<float>(), d_gt_f32.ptr<float>(), d_base.ptr<float>(),
        out_f32.ptr<float>(), kH, kW, kThresh, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto hu8 = out_u8.cpu().to_vector();
    const auto hf32 = out_f32.cpu().to_vector();
    for (int i = 0; i < kW; ++i) {
        EXPECT_NEAR(hu8[i], hf32[i], 1e-6f);
    }
    EXPECT_NEAR(hu8[0], 0.5f, 1e-6f);
    EXPECT_NEAR(hu8[1], 0.5f, 1e-6f);
    EXPECT_NEAR(hu8[2], 0.5f, 1e-6f);
    EXPECT_NEAR(hu8[3], 0.5f, 1e-6f);
    EXPECT_FLOAT_EQ(hu8[4], 0.0f);
    EXPECT_FLOAT_EQ(hu8[5], 0.0f);

    // Densification error map: photo_weight (= roi * sat_w) zeroes mutually clipped SSIM error
    // without squaring roi_weight and without suppressing solid alpha-hole boost.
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
    ep.photo_weight = out_u8.ptr<float>();
    ep.roi_weight = d_roi.ptr<float>();
    ep.error_out = d_err.ptr<float>();
    ep.H = kH;
    ep.W = kW;
    launch_build_densification_error_map(ep);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto err = d_err.cpu().to_vector();
    // Pixel 0 (unclipped, alpha=1, no nearby hole): (1 - 0.2) * 0.5 = 0.40 (NOT 0.5*0.5!).
    EXPECT_NEAR(err[0], 0.40f, 1e-5f);
    // Pixel 3 (yellow-tinted render, photo_w=0.5, neighbor pixel 4 has hole 0.8 -> 0.75*0.8*0.5=0.30):
    //   0.5 * 0.8 + 0.5 * 0.30 = 0.55
    EXPECT_NEAR(err[3], 0.55f, 1e-5f);
    // Pixel 4 (mutually saturated photo_w=0, alpha=0.2 -> hole deficit=0.8):
    //   roi * (0.0 + 0.5 * 0.8) = 0.20 (solid alpha hole still gets full boost!)
    EXPECT_NEAR(err[4], 0.20f, 1e-5f);
    EXPECT_FLOAT_EQ(err[5], 0.0f);
}

TEST(Phase1PhotometricTest, SelfSealingAbstainsInFrontOfVerifiedLasAndNeverBoostsFarFrontFloaters) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;
    using namespace geosun::splat::training::kernels;

    // 1) Self-sealing map with metric LAS prior:
    //    - Left half (x < 16): converged surface d_med = 5.0m matches d_las = 5.0m -> seals normally.
    //    - Right half (x >= 16): false front layer d_med = 4.6m in front of d_las = 5.0m (> 0.075m tol) -> abstains!
    constexpr int kW = 32;
    constexpr int kH = 16;
    constexpr float kWeight = 0.60f;
    std::vector<float> med(static_cast<size_t>(kW * kH), 5.0f);
    std::vector<float> alpha(static_cast<size_t>(kW * kH), 0.96f);
    std::vector<float> prior(static_cast<size_t>(kW * kH), 0.50f); // scale=10 => d_las=5.0m
    for (int y = 0; y < kH; ++y) {
        for (int x = 16; x < kW; ++x) {
            med[static_cast<size_t>(y) * kW + x] = 4.6f;
        }
    }
    const Tensor d_med = Tensor::from_vector(med, {kH, kW}, Device::CUDA);
    const Tensor d_alpha = Tensor::from_vector(alpha, {kH, kW}, Device::CUDA);
    const Tensor d_prior = Tensor::from_vector(prior, {kH, kW}, Device::CUDA);
    Tensor bk_lim = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
    Tensor bk_wt = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);

    launch_build_self_sealing_map(
        d_med.ptr<float>(), d_alpha.ptr<float>(), nullptr,
        nullptr, nullptr, false, nullptr,
        kW, kH, kWeight, bk_lim.ptr<float>(), bk_wt.ptr<float>(),
        nullptr, nullptr, d_prior.ptr<float>(), 10.0f, 0.0f, true);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto lim = bk_lim.cpu().to_vector();
    const auto wt = bk_wt.cpu().to_vector();
    // Converged interior (8, 8): seals cleanly (planar negative bound around -5.012).
    EXPECT_LT(lim[8 * kW + 8], -4.9f);
    EXPECT_GT(wt[8 * kW + 8], 0.0f);
    // False front layer interior (24, 8): MUST abstain so real 5.0m LAS wall is never deleted.
    EXPECT_FLOAT_EQ(lim[8 * kW + 24], 0.0f);
    EXPECT_FLOAT_EQ(wt[8 * kW + 24], 0.0f);

    // 2) Rasterizer backward: when fs_lim == 0 (e.g. LAS-hole pixel), a far-front mid-air floater
    //    at z=2.0m in front of bk_lim=5.0m (2.0 < 0.75 * 5.0) must NEVER receive sealing opacity boost (<0).
    constexpr int kRW = 16;
    constexpr int kRH = 16;
    Camera cam(
        Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
        32.0f, 32.0f, 8.0f, 8.0f, Tensor{}, Tensor{},
        geosun::splat::core::CameraModelType::PINHOLE, "far_front_floater.png", {}, {}, kRW, kRH, 0, 0);
    // Splat 0: mid-air curtain at z=2.0m (op=0.25); Splat 1: wall at z=5.0m (op=0.7);
    // Splat 2: local deep ghost at z=5.6m (inside 5.2+0.78=5.98m shell); Splat 3: far room at z=8.0m (spared).
    SplatData splats(
        0,
        Tensor::from_vector({0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 5.0f, 0.0f, 0.0f, 5.6f, 0.0f, 0.0f, 8.0f}, {4, 3}, Device::CUDA),
        Tensor::from_vector({0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, {4, 1, 3}, Device::CUDA),
        Tensor::empty({4, 0, 3}, Device::CUDA),
        Tensor::from_vector({-0.5f, -0.5f, -2.5f, -0.2f, -0.2f, -2.5f, -0.2f, -0.2f, -2.5f, -0.2f, -0.2f, -2.5f}, {4, 3}, Device::CUDA),
        Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {4, 4}, Device::CUDA),
        Tensor::from_vector({-1.1f, 0.85f, 0.0f, 0.0f}, {4, 1}, Device::CUDA),
        1.0f);
    splats._densification_info = Tensor::zeros({4, 2}, Device::CUDA, DataType::Float32);
    AdamOptimizer opt(splats, AdamConfig{});
    opt.allocate_gradients();
    opt.zero_grad(0);

    Tensor bg = Tensor::zeros({3}, Device::CUDA);
    const Tensor zero_img = Tensor::zeros({3, kRH, kRW}, Device::CUDA);
    const Tensor zero_alpha = Tensor::zeros({kRH, kRW}, Device::CUDA);
    const Tensor zero_depth = Tensor::zeros({kRH, kRW}, Device::CUDA);
    const Tensor zero_depth_sq = Tensor::zeros({kRH, kRW}, Device::CUDA);
    const Tensor zero_normal = Tensor::zeros({3, kRH, kRW}, Device::CUDA);
    const Tensor err_map = Tensor::zeros({kRH, kRW}, Device::CUDA);
    const Tensor edge_map = Tensor::zeros({kRH, kRW}, Device::CUDA);
    const Tensor r_bk_lim = Tensor::full({kRH, kRW}, 5.2f, Device::CUDA, DataType::Float32);
    const Tensor r_bk_wt = Tensor::full({kRH, kRW}, 0.01f, Device::CUDA, DataType::Float32);

    auto fwd = gsplat_rasterize_forward(cam, splats, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
    ASSERT_TRUE(fwd.has_value()) << fwd.error();
    Tensor peak = Tensor::zeros({4}, Device::CUDA);
    Tensor edge = Tensor::zeros({4}, Device::CUDA);
    gsplat_rasterize_backward(
        fwd->second, zero_img, zero_alpha, splats, opt, err_map, edge_map, edge,
        zero_depth, zero_normal, 0.f, {}, peak, zero_depth_sq, -1,
        Tensor{}, Tensor{}, Tensor{}, Tensor{}, true, r_bk_lim, r_bk_wt);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto op_grad = opt.get_grad(ParamType::Opacity).cpu().to_vector();
    // Splat 0 (far-front floater z=2.0m < 0.75 * 5.2m): MUST NOT get negative opacity boost!
    EXPECT_GE(op_grad[0], -1e-6f);
    // Splat 1 (true front shell z=5.0m >= 0.75 * 5.2m): receives sealing push (< 0).
    EXPECT_LT(op_grad[1], -1e-4f);
    // Splat 2 (local deep ghost z=5.6m inside (5.2, 5.98]m): receives suppression (> 0).
    EXPECT_GT(op_grad[2], 1e-4f);
    // Splat 3 (far background z=8.0m > 5.98m): spared (zero self-sealing suppression).
    EXPECT_FLOAT_EQ(op_grad[3], 0.0f);
}

TEST(Phase1PhotometricTest, SelfSealingAndDistortionGuardedByNormalAndNeighborhoodLas) {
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

    // Check self-sealing guards with metric LAS prior active:
    Tensor bk_lim = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
    Tensor bk_wt = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
    launch_build_self_sealing_map(
        d_med.ptr<float>(), d_alpha.ptr<float>(), nullptr,
        nullptr, nullptr, false, nullptr,
        kW, kH, 0.60f, bk_lim.ptr<float>(), bk_wt.ptr<float>(),
        nullptr, nullptr, d_prior.ptr<float>(), 10.0f, 0.0f, true,
        d_rnorm.ptr<float>(), d_tnorm.ptr<float>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto lim = bk_lim.cpu().to_vector();
    const auto wt = bk_wt.cpu().to_vector();

    // Depth-uncertain 0/9 LAS hole at (2, 8) on a metric LAS dataset: MUST abstain!
    EXPECT_FLOAT_EQ(lim[8 * kW + 2], 0.0f);
    EXPECT_FLOAT_EQ(wt[8 * kW + 2], 0.0f);
    // Foreground LAS outlier (d_las=0.8m << dm=2.2m) at (1, 13): MUST NOT corroborate (2, 13)!
    EXPECT_FLOAT_EQ(lim[13 * kW + 2], 0.0f);
    EXPECT_FLOAT_EQ(wt[13 * kW + 2], 0.0f);
    // Thin scanline gap (2, 2) whose 3x3 touches 1/9 matching LAS at (1, 1): seals cleanly.
    EXPECT_LT(lim[2 * kW + 2], -2.2f);
    EXPECT_GT(wt[2 * kW + 2], 0.0f);
    // Neighbor (6, 8) whose 3x3 touches sparse LAS 5.0m at (5, 8) (even though center prior==0): MUST abstain!
    EXPECT_FLOAT_EQ(lim[8 * kW + 6], 0.0f);
    EXPECT_FLOAT_EQ(wt[8 * kW + 6], 0.0f);
    // Normal-discordant pixel (16, 8): MUST abstain!
    EXPECT_FLOAT_EQ(lim[8 * kW + 16], 0.0f);
    EXPECT_FLOAT_EQ(wt[8 * kW + 16], 0.0f);
    // Normal-crease pixel (23, 8) and (24, 8) (4-neighbor target normal jumps 90 deg): MUST abstain!
    EXPECT_FLOAT_EQ(lim[8 * kW + 23], 0.0f);
    EXPECT_FLOAT_EQ(lim[8 * kW + 24], 0.0f);
    // Converged LAS-corroborated interior past crease (28, 8) (1/9 matching LAS at (27, 7)): seals cleanly.
    EXPECT_LT(lim[8 * kW + 28], -2.2f);
    EXPECT_GT(wt[8 * kW + 28], 0.0f);

    // Non-LAS dataset (prior_depth == nullptr): (2, 8) still seals normally.
    launch_build_self_sealing_map(
        d_med.ptr<float>(), d_alpha.ptr<float>(), nullptr,
        nullptr, nullptr, false, nullptr,
        kW, kH, 0.60f, bk_lim.ptr<float>(), bk_wt.ptr<float>(),
        nullptr, nullptr, nullptr, 0.0f, 0.0f, true,
        d_rnorm.ptr<float>(), d_tnorm.ptr<float>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto lim_nolas = bk_lim.cpu().to_vector();
    const auto wt_nolas = bk_wt.cpu().to_vector();
    EXPECT_LT(lim_nolas[8 * kW + 2], -2.2f);
    EXPECT_GT(wt_nolas[8 * kW + 2], 0.0f);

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
        std::vector<float> med_rg_front(kN, 1.5f); // dm_ray = 1.5 * 1.420 = 2.130m < d_free_las (2.52m)
        std::vector<float> s1_rg(kN, 0.96f * 2.2f);
        std::vector<float> s2_rg(kN, 0.96f * (2.2f * 2.2f + 0.5f));
        std::vector<float> prior_rg(kN, 0.28f); // scale=10 => d_p = 2.80m
        std::vector<float> rn_rg(3 * kN, 0.0f), tn_rg(3 * kN, 0.0f);
        for (size_t i = 0; i < kN; ++i) {
            rn_rg[2 * kN + i] = 0.96f;
            tn_rg[2 * kN + i] = 1.0f;
        }
        const Tensor d_med_rg = Tensor::from_vector(med_rg, {kH, kW}, Device::CUDA);
        const Tensor d_med_rg_front = Tensor::from_vector(med_rg_front, {kH, kW}, Device::CUDA);
        const Tensor d_s1_rg = Tensor::from_vector(s1_rg, {kH, kW}, Device::CUDA);
        const Tensor d_s2_rg = Tensor::from_vector(s2_rg, {kH, kW}, Device::CUDA);
        const Tensor d_prior_rg = Tensor::from_vector(prior_rg, {kH, kW}, Device::CUDA);
        const Tensor d_rn_rg = Tensor::from_vector(rn_rg, {3, kH, kW}, Device::CUDA);
        const Tensor d_tn_rg = Tensor::from_vector(tn_rg, {3, kH, kW}, Device::CUDA);

        const int px = 16, py = 8; // (px + 0.5 - cx) / fx = 1.03125 => ray_len ~= 1.4365
        const size_t pidx = static_cast<size_t>(py) * kW + px;

        auto run_rg = [&](const bool prior_is_ray) {
            Tensor lim_rg = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
            Tensor wt_rg = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
            launch_build_self_sealing_map(
                d_med_rg.ptr<float>(), d_alpha.ptr<float>(), nullptr,
                nullptr, nullptr, false, nullptr,
                kW, kH, 0.60f, lim_rg.ptr<float>(), wt_rg.ptr<float>(),
                nullptr, &rg, d_prior_rg.ptr<float>(), 10.0f, 0.0f, prior_is_ray,
                d_rn_rg.ptr<float>(), d_tn_rg.ptr<float>());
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
            return std::tuple{lim_rg.cpu().to_vector()[pidx], gs1_rg.cpu().to_vector()[pidx]};
        };

        // prior_is_ray == true: d_las = 2.80m, dm_ray = 2.0 * 1.420 = 2.84m >= d_las -> consistent (seals & distortion active)!
        const auto [seal_ray, dist_ray] = run_rg(true);
        EXPECT_GT(std::fabs(seal_ray), 1.9f);
        EXPECT_NE(dist_ray, 0.0f);

        // prior_is_ray == false: d_las = 2.80 * 1.4365 = 4.02m, dm_ray = 2.87m < 4.02 - 0.06 -> front violation (both abstain)!
        const auto [seal_z, dist_z] = run_rg(false);
        EXPECT_FLOAT_EQ(seal_z, 0.0f);
        EXPECT_FLOAT_EQ(dist_z, 0.0f);

        // Also check build_free_space_map under HasRayGrid = true (unobstructed z=2.0m -> positive; violating z=1.5m -> negative):
        Tensor fs_lim_ok = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
        Tensor fs_wt_ok = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
        Tensor fs_lim_viol = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
        Tensor fs_wt_viol = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
        launch_build_free_space_map(
            d_prior_rg.ptr<float>(), kW, kH, 10.0f, 0.0f, 0.08f,
            fs_lim_ok.ptr<float>(), fs_wt_ok.ptr<float>(), nullptr, nullptr, &rg,
            d_med_rg.ptr<float>(), d_tn_rg.ptr<float>());
        launch_build_free_space_map(
            d_prior_rg.ptr<float>(), kW, kH, 10.0f, 0.0f, 0.08f,
            fs_lim_viol.ptr<float>(), fs_wt_viol.ptr<float>(), nullptr, nullptr, &rg,
            d_med_rg_front.ptr<float>(), d_tn_rg.ptr<float>());
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const float expected_z_lim = (2.80f - 0.28f) / rg.ray_length(px, py);
        EXPECT_NEAR(fs_lim_ok.cpu().to_vector()[pidx], expected_z_lim, 1e-4f);
        EXPECT_NEAR(fs_lim_viol.cpu().to_vector()[pidx], -expected_z_lim, 1e-4f);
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
            Tensor v_colors = Tensor::zeros({n_splats, ctx.channels}, Device::CUDA);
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
                Tensor{}, zero_fs, zero_fs, Tensor{}, value_only_geom, Tensor{}, Tensor{},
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

TEST(Phase1PhotometricTest, BoundedNegativeFreeSpaceParityAcrossThreeBackwardKernels) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int kW = 16;
    constexpr int kH = 16;
    Camera cam(
        Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
        32.0f, 32.0f, 8.0f, 8.0f, Tensor{}, Tensor{},
        geosun::splat::core::CameraModelType::PINHOLE, "neg_fs_parity.png", {}, {}, kW, kH, 0, 0);

    // Wide opaque splat at z=2.0m (s_mid = 0.5m -> s_mid / ray_dist = 0.25 rad >> 0.035 rad):
    // Under positive fs_lim = +5.0m it gets 10x wide-air boost;
    // under negative fs_lim = -5.0m it MUST get exact 1x base weight across pix, splat, and micro!
    auto run_fs = [&](const float fs_lim_val) {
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
        const Tensor fs_wt = Tensor::full({kH, kW}, 1e-4f, Device::CUDA, DataType::Float32);

        auto fwd = gsplat_rasterize_forward(cam, splats, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, true);
        EXPECT_TRUE(fwd.has_value()) << fwd.error();
        const auto& ctx = fwd->second;

        auto run_raw = [&](const bool use_splat) {
            Tensor v_means = Tensor::zeros({1, 3}, Device::CUDA);
            Tensor v_quats = Tensor::zeros({1, 4}, Device::CUDA);
            Tensor v_scales = Tensor::zeros({1, 3}, Device::CUDA);
            Tensor v_colors = Tensor::zeros({1, ctx.channels}, Device::CUDA);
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
            Tensor{}, fs_lim, fs_wt, Tensor{}, true, Tensor{}, Tensor{},
            &fused_probe, &micro_ran);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_TRUE(micro_ran) << "Negative/positive free_space must execute bwd_micro_kernel / CompactVjp AoS!";
        const float op_micro = opt.get_grad(ParamType::Opacity).cpu().to_vector()[0];
        return std::tuple{op_pix, op_splat, op_micro};
    };

    const auto [pos_p, pos_s, pos_m] = run_fs(5.0f);
    const auto [neg_p, neg_s, neg_m] = run_fs(-5.0f);
    EXPECT_GT(neg_p, 1e-4f);
    EXPECT_NEAR(neg_s, neg_p, 1e-5f);
    EXPECT_NEAR(neg_m, neg_p, 1e-5f);
    EXPECT_NEAR(pos_p, 10.0f * neg_p, 1e-4f);
    EXPECT_NEAR(pos_s, pos_p, 1e-5f);
    EXPECT_NEAR(pos_m, pos_p, 1e-5f);
}
