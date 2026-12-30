/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "io/cuda/masked_image_fill.hpp"
#include "training/components/background_sh.hpp"
#include "training/kernels/depth_loss.hpp"
#include "training/kernels/gut_regularization.cuh"
#include "training/kernels/mask_preprocess.hpp"
#include "training/kernels/roi_weight_map.hpp"
#include "training/losses/mask_loss.hpp"
#include "training/metrics/eval_mask.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

    geosun::splat::core::Tensor tensor_from_u8(const std::vector<uint8_t>& data, const geosun::splat::core::TensorShape& shape) {
        using namespace geosun::splat::core;
        auto cpu = Tensor::empty(shape, Device::CPU, DataType::UInt8);
        std::memcpy(cpu.data_ptr(), data.data(), data.size());
        return cpu.to(Device::CUDA);
    }

    geosun::splat::core::Camera make_pinhole_camera(const int width, const int height, const float focal) {
        using namespace geosun::splat::core;
        auto R = Tensor::eye(3, Device::CPU);
        auto T = Tensor::zeros({3}, Device::CPU, DataType::Float32);
        auto rad = Tensor::empty({0}, Device::CPU, DataType::Float32);
        auto tan = Tensor::empty({0}, Device::CPU, DataType::Float32);
        return Camera(
            R, T,
            focal, focal,
            0.5f * static_cast<float>(width),
            0.5f * static_cast<float>(height),
            rad, tan,
            geosun::splat::core::CameraModelType::PINHOLE,
            "test_cam", {}, {},
            width, height,
            0, 0);
    }

    TEST(SkyboxBoundaryTest, ResizeMaskNearestPreservesWiresAndSplitsMixedBandsToTransition) {
        using namespace geosun::splat::core;
        // 4x4 -> 2x2 blocks:
        // [0,0] mixes 255 & 128 (no 0) -> 192/255 (preserves 1-2px wires)
        // [0,1] pure 255                -> 1.0f
        // [1,0] mixes 255 & 192 (no 0) -> 192/255
        // [1,1] mixes 0, 128, 255      -> 0.0f (protects ignore)
        const std::vector<uint8_t> src_u8{
            255, 128, 255, 255,
            255, 255, 255, 255,
            255, 192,   0, 128,
            192, 192,   0, 255,
        };
        const auto t_u8 = tensor_from_u8(src_u8, {4, 4});
        const auto out_u8 = resize_mask_nearest(t_u8, 2, 2);
        ASSERT_TRUE(out_u8.is_valid());
        const auto v_u8 = out_u8.cpu().to_vector();
        ASSERT_EQ(v_u8.size(), 4u);
        EXPECT_NEAR(v_u8[0], 192.0f / 255.0f, 1e-6f);
        EXPECT_FLOAT_EQ(v_u8[1], 1.0f);
        EXPECT_NEAR(v_u8[2], 192.0f / 255.0f, 1e-6f);
        EXPECT_FLOAT_EQ(v_u8[3], 0.0f);

        // Pure sky 128 block stays 128/255.
        const std::vector<uint8_t> sky_u8(16, 128);
        const auto out_sky = resize_mask_nearest(tensor_from_u8(sky_u8, {4, 4}), 2, 2);
        for (const float val : out_sky.cpu().to_vector()) {
            EXPECT_NEAR(val, 128.0f / 255.0f, 1e-6f);
        }

        // Float32 input matches UInt8 classification.
        std::vector<float> src_f32(src_u8.size());
        for (size_t i = 0; i < src_u8.size(); ++i)
            src_f32[i] = static_cast<float>(src_u8[i]) / 255.0f;
        const auto t_f32 = Tensor::from_vector(src_f32, {4, 4}, Device::CUDA);
        const auto out_f32 = resize_mask_nearest(t_f32, 2, 2);
        const auto v_f32 = out_f32.cpu().to_vector();
        EXPECT_NEAR(v_f32[0], 192.0f / 255.0f, 1e-6f);
        EXPECT_FLOAT_EQ(v_f32[1], 1.0f);
        EXPECT_NEAR(v_f32[2], 192.0f / 255.0f, 1e-6f);
        EXPECT_FLOAT_EQ(v_f32[3], 0.0f);

        // suppress_mixed_sky_keep=false falls back to raw nearest-neighbor.
        const auto raw = resize_mask_nearest(t_u8, 2, 2, nullptr, false);
        EXPECT_FLOAT_EQ(raw.cpu().to_vector()[0], 1.0f);
    }

    TEST(SkyboxBoundaryTest, FourBandPhotometricWeightAndSymmetricSolidBarrier) {
        using namespace geosun::splat::core;
        constexpr int H = 1;
        constexpr int W = 4;
        // Pixels: [0]=Ignore(0), [1]=Sky(128), [2]=TransitionKeep(192), [3]=SolidKeep(255)
        const std::vector<uint8_t> mask_u8_host{0, 128, 192, 255};
        const auto mask_u8 = tensor_from_u8(mask_u8_host, {H, W});
        const auto alpha = Tensor::from_vector({0.25f, 0.50f, 0.50f, 0.25f}, {H, W}, Device::CUDA);

        geosun::splat::training::losses::MaskPreprocessWorkspace ws;
        const auto photo_w = geosun::splat::training::losses::fuse_photometric_mask_weight(
            ws, mask_u8, Tensor{}, true, true);
        cudaDeviceSynchronize();
        const auto pw = photo_w.cpu().to_vector();
        ASSERT_EQ(pw.size(), 4u);
        EXPECT_FLOAT_EQ(pw[0], 0.0f);
        EXPECT_FLOAT_EQ(pw[1], 0.0f);
        EXPECT_FLOAT_EQ(pw[2], 1.0f);
        EXPECT_FLOAT_EQ(pw[3], 1.0f);

        const float sky_scale = 2.0f;
        const float solid_scale = 0.4f;
        const auto pen = geosun::splat::training::losses::fuse_mask_opacity_penalty(
            ws, alpha, mask_u8, Tensor{}, 1.0f, sky_scale, true, true, solid_scale);
        cudaDeviceSynchronize();
        const auto ga = pen.grad_alpha.cpu().to_vector();
        ASSERT_EQ(ga.size(), 4u);
        EXPECT_FLOAT_EQ(ga[0], 0.0f); // Ignore: 0
        EXPECT_NEAR(ga[1], (sky_scale / 4.0f) * (1.0f / (1.0f - 0.50f)), 1e-5f); // Sky: pushes alpha -> 0
        EXPECT_FLOAT_EQ(ga[2], 0.0f); // Transition Keep (192): no opacity barrier
        EXPECT_NEAR(ga[3], -(solid_scale / 4.0f) * (1.0f / 0.25f + 10.0f * (0.98f - 0.25f)), 1e-5f); // Solid Keep (255): pushes alpha -> 1

        // Check clamping at alpha <= 0.05 (max slope -20 minus hinge term).
        const auto alpha_low = Tensor::from_vector({0.01f, 0.01f, 0.01f, 0.01f}, {H, W}, Device::CUDA);
        const auto pen_low = geosun::splat::training::losses::fuse_mask_opacity_penalty(
            ws, alpha_low, mask_u8, Tensor{}, 1.0f, sky_scale, true, true, solid_scale);
        cudaDeviceSynchronize();
        const auto ga_low = pen_low.grad_alpha.cpu().to_vector();
        EXPECT_FLOAT_EQ(ga_low[2], 0.0f);
        EXPECT_NEAR(ga_low[3], -(solid_scale / 4.0f) * (20.0f + 10.0f * (0.98f - 0.01f)), 1e-5f);

        // At alpha=0.99 (>= 0.98), hinge term is zero: pure -log(a) loss & -1/a gradient.
        {
            const auto a99 = Tensor::full({1, 1}, 0.99f, Device::CUDA);
            const auto m_t = tensor_from_u8({255}, {1, 1});
            const auto p99 = geosun::splat::training::losses::fuse_mask_opacity_penalty(
                ws, a99, m_t, Tensor{}, 1.0f, 0.0f, true, true, solid_scale);
            cudaDeviceSynchronize();
            EXPECT_NEAR(p99.loss.item(), -solid_scale * std::log(0.99f), 1e-6f);
            EXPECT_NEAR(p99.grad_alpha.cpu().to_vector()[0], -solid_scale / 0.99f, 1e-5f);
        }

        // Finite-difference check for deficit-only hinge barrier at alpha=0.50 and alpha=0.85,
        // and verify strictly stronger inward pull than pure -log(a).
        for (const float a0 : {0.50f, 0.85f}) {
            const auto a_t = Tensor::full({1, 1}, a0, Device::CUDA);
            const auto m_t = tensor_from_u8({255}, {1, 1});
            const auto p0 = geosun::splat::training::losses::fuse_mask_opacity_penalty(
                ws, a_t, m_t, Tensor{}, 1.0f, 0.0f, true, true, solid_scale);
            cudaDeviceSynchronize();
            const float analytic = p0.grad_alpha.cpu().to_vector()[0];
            EXPECT_LT(analytic, -solid_scale / a0);
            constexpr float kEps = 1e-3f;
            const auto pp = geosun::splat::training::losses::fuse_mask_opacity_penalty(
                ws, Tensor::full({1, 1}, a0 + kEps, Device::CUDA), m_t, Tensor{}, 1.0f, 0.0f, true, true, solid_scale);
            cudaDeviceSynchronize();
            const float loss_p = pp.loss.item();
            const auto pm = geosun::splat::training::losses::fuse_mask_opacity_penalty(
                ws, Tensor::full({1, 1}, a0 - kEps, Device::CUDA), m_t, Tensor{}, 1.0f, 0.0f, true, true, solid_scale);
            cudaDeviceSynchronize();
            const float loss_m = pm.loss.item();
            const float fd = (loss_p - loss_m) / (2.0f * kEps);
            EXPECT_NEAR(analytic, fd, 5e-4f);
        }
    }

    TEST(SkyboxBoundaryTest, SolidAlphaErrorBoostsOnlySolidKeepPixels) {
        using namespace geosun::splat::core;
        constexpr int H = 1;
        constexpr int W = 4;
        const auto mask_u8 = tensor_from_u8({0, 128, 192, 255}, {H, W});
        const auto alpha = Tensor::from_vector({0.1f, 0.1f, 0.1f, 0.2f}, {H, W}, Device::CUDA);
        auto error_map = Tensor::full({H, W}, 0.25f, Device::CUDA);

        geosun::splat::training::kernels::launch_add_solid_alpha_error_u8(
            alpha.ptr<float>(), mask_u8.ptr<uint8_t>(),
            error_map.ptr<float>(), H, W, 0.5f, nullptr);
        cudaDeviceSynchronize();

        const auto err = error_map.cpu().to_vector();
        EXPECT_FLOAT_EQ(err[0], 0.25f);
        EXPECT_FLOAT_EQ(err[1], 0.25f);
        EXPECT_FLOAT_EQ(err[2], 0.25f);
        EXPECT_NEAR(err[3], 0.25f + 0.5f * 0.8f, 1e-6f);
    }

    TEST(SkyboxBoundaryTest, SolidAlphaErrorDiffusesHoleToSolidRimOnly) {
        using namespace geosun::splat::core;
        constexpr int H = 5;
        constexpr int W = 7;
        // Row 2 layout: [0]=0(ignore), [1]=128(sky), [2]=192(trans), [3]=255(alpha=1, 2px from hole),
        // [4]=255(alpha=1, 1px from hole), [5]=255(alpha=0.0 hole), [6]=255(alpha=0.95 -> ndef<=0.15 ignored).
        std::vector<uint8_t> mask_host(static_cast<size_t>(H * W), 255u);
        std::vector<float> alpha_host(static_cast<size_t>(H * W), 1.0f);
        for (int y = 0; y < H; ++y) {
            mask_host[static_cast<size_t>(y * W + 0)] = 0u;
            mask_host[static_cast<size_t>(y * W + 1)] = 128u;
            mask_host[static_cast<size_t>(y * W + 2)] = 192u;
            alpha_host[static_cast<size_t>(y * W + 0)] = 0.0f;
            alpha_host[static_cast<size_t>(y * W + 1)] = 0.0f;
            alpha_host[static_cast<size_t>(y * W + 2)] = 0.0f;
        }
        alpha_host[2 * W + 5] = 0.0f;  // solid hole at (5, 2)
        alpha_host[2 * W + 6] = 0.95f; // shallow dip <= 0.15 should not diffuse further

        const auto mask_u8 = tensor_from_u8(mask_host, {H, W});
        const auto alpha = Tensor::from_vector(alpha_host, {H, W}, Device::CUDA);
        auto error_map = Tensor::zeros({H, W}, Device::CUDA);

        geosun::splat::training::kernels::launch_add_solid_alpha_error_u8(
            alpha.ptr<float>(), mask_u8.ptr<uint8_t>(),
            error_map.ptr<float>(), H, W, 0.5f, nullptr);
        cudaDeviceSynchronize();

        const auto err = error_map.cpu().to_vector();
        EXPECT_FLOAT_EQ(err[2 * W + 0], 0.0f); // Ignore never receives solid error
        EXPECT_FLOAT_EQ(err[2 * W + 1], 0.0f); // Sky never receives solid error
        EXPECT_FLOAT_EQ(err[2 * W + 2], 0.0f); // Transition 192 never receives solid error
        EXPECT_NEAR(err[2 * W + 3], 0.5f * 0.40f * 1.0f, 1e-6f); // 2px Chebyshev from solid hole
        EXPECT_NEAR(err[2 * W + 4], 0.5f * 0.75f * 1.0f, 1e-6f); // 1px Chebyshev from solid hole
        EXPECT_NEAR(err[2 * W + 5], 0.5f * 1.0f, 1e-6f);         // Hole center
        EXPECT_NEAR(err[2 * W + 6], 0.5f * 0.75f * 1.0f, 1e-6f); // 1px from hole overrides own 0.05
    }

    TEST(SkyboxBoundaryTest, RoiWeightMapRetainsOnlyUnrenderedSolidHoles) {
        using namespace geosun::splat::core;
        constexpr int W = 4;
        constexpr int H = 1;
        auto cam = make_pinhole_camera(W, H, 4.0f);

        const auto depth = Tensor::full({H, W}, 2.0f, Device::CUDA);
        const auto alpha = Tensor::full({H, W}, 0.05f, Device::CUDA);
        const auto band_mask = tensor_from_u8({0, 128, 192, 255}, {H, W});
        auto out_aabb = Tensor::empty({H, W}, Device::CUDA, DataType::Float32);

        const glm::mat4 identity(1.0f);
        geosun::splat::training::kernels::launch_roi_weight_map(
            cam.world_view_transform_ptr(), cam.cam_position_ptr(),
            4.0f, 4.0f, 2.0f, 0.5f, W, H,
            identity, glm::vec3(-1.0f, -1.0f, 1.0f), glm::vec3(1.0f, 1.0f, 3.0f),
            false, 0.05f, nullptr,
            depth.ptr<float>(), alpha.ptr<float>(), out_aabb.ptr<float>(),
            nullptr, true, band_mask.ptr<uint8_t>(), nullptr, true);
        cudaDeviceSynchronize();

        const auto w = out_aabb.cpu().to_vector();
        EXPECT_FLOAT_EQ(w[0], 0.05f); // Ignore
        EXPECT_FLOAT_EQ(w[1], 0.05f); // Sky
        EXPECT_FLOAT_EQ(w[2], 0.05f); // Transition Keep
        EXPECT_FLOAT_EQ(w[3], 1.0f);  // Solid Keep keeps full ROI weight on unrendered hole
    }

    TEST(SkyboxBoundaryTest, FillMaskedImagePrefersForegroundOverCloserSkyForIgnorePixels) {
        using namespace geosun::splat::core;
        constexpr int H = 4;
        constexpr int W = 48;
        std::vector<uint8_t> img_host(static_cast<size_t>(H * W * 3), 0);
        std::vector<uint8_t> mask_host(static_cast<size_t>(H * W), 0);

        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t idx = static_cast<size_t>(y * W + x);
                if (x == 0 || x == 24) {
                    mask_host[idx] = 0; // Ignore
                } else if (x < 24) {
                    mask_host[idx] = 128; // Sky
                    img_host[idx * 3 + 0] = 200;
                    img_host[idx * 3 + 1] = 210;
                    img_host[idx * 3 + 2] = 220;
                } else {
                    mask_host[idx] = 192; // Transition Keep foreground
                    img_host[idx * 3 + 0] = 30;
                    img_host[idx * 3 + 1] = 60;
                    img_host[idx * 3 + 2] = 90;
                }
            }
        }

        auto img_cuda = tensor_from_u8(img_host, {static_cast<size_t>(H), static_cast<size_t>(W), 3});
        const auto mask_cuda = tensor_from_u8(mask_host, {static_cast<size_t>(H), static_cast<size_t>(W)});

        geosun::splat::io::MaskedImageFill policy{
            .mask = mask_cuda,
            .alpha = false,
            .invert = false,
            .threshold = 0.0f,
            .keep_high_band = true,
            .keep_segment_band = true,
            .resize_factor = 1,
            .max_width = 0};
        geosun::splat::io::fill_masked_image(img_cuda, policy, nullptr);
        cudaDeviceSynchronize();

        const auto out = img_cuda.cpu().to_vector_uint8();
        EXPECT_EQ(out[(1 * W + 10) * 3 + 0], 200u);
        EXPECT_EQ(out[(1 * W + 24) * 3 + 0], 30u);
        EXPECT_EQ(out[(1 * W + 0) * 3 + 0], 200u);
    }

    TEST(SkyboxBoundaryTest, GutSkyNullspaceProtectsSolidKeepUsesLinearOpacityAndCubemap) {
        using namespace geosun::splat::core;
        constexpr int W = 32;
        constexpr int H = 16;
        constexpr size_t N = 4;

        std::vector<uint8_t> mask_host(static_cast<size_t>(W * H), 192);
        mask_host[4 * W + 4] = 255;  // Solid Keep
        mask_host[4 * W + 12] = 128; // Sky
        const auto mask_cuda = tensor_from_u8(mask_host, {static_cast<size_t>(H), static_cast<size_t>(W)});

        const std::vector<float> means_host{
            0.0f, -2.0f,  5.0f, // 0: inside cropbox, projects to Solid(255) -> protected
            0.0f, -2.0f,  5.0f, // 1: inside cropbox, projects to Sky(128) -> eligible
            0.0f, -2.0f,  5.0f, // 2: inside cropbox, projects to Transition(192) -> protected
            0.0f, -2.0f, 20.0f, // 3: outside cropbox, projects to Solid(255) -> protected when solid band authored
        };
        const std::vector<float> means2d_host{
            4.5f, 4.5f,
            12.5f, 4.5f,
            20.5f, 4.5f,
            4.5f, 4.5f,
        };
        const std::vector<int> radii_host(2 * N, 2);

        const auto means_cuda = Tensor::from_vector(means_host, {N, 3}, Device::CUDA);
        const auto means2d_cuda = Tensor::from_vector(means2d_host, {N, 2}, Device::CUDA);
        const auto radii_cuda = Tensor::from_vector(radii_host, {N, 2}, Device::CUDA);
        auto eligible_cuda = Tensor::zeros({N}, Device::CUDA, DataType::UInt8);

        geosun::splat::training::kernels::GutSkyEligibilityInputs elig{};
        elig.means = means_cuda.ptr<float>();
        elig.width = W;
        elig.height = H;
        elig.mask_u8 = mask_cuda.ptr<uint8_t>();
        elig.mask_segment_and_ignore = true;
        elig.mask_solid_band_authored = true;
        elig.has_cropbox = true;
        elig.model_to_cropbox_rows[0] = 1.0f;
        elig.model_to_cropbox_rows[5] = 1.0f;
        elig.model_to_cropbox_rows[10] = 1.0f;
        elig.crop_min[0] = -5.0f;
        elig.crop_min[1] = -5.0f;
        elig.crop_min[2] = -5.0f;
        elig.crop_max[0] = 5.0f;
        elig.crop_max[1] = 5.0f;
        elig.crop_max[2] = 10.0f;

        geosun::splat::training::kernels::capture_gut_sky_nullspace_eligibility(
            radii_cuda.ptr<int32_t>(), means2d_cuda.ptr<float>(), elig,
            eligible_cuda.ptr<uint8_t>(), N, nullptr, nullptr);
        cudaDeviceSynchronize();

        const auto elig_vec = eligible_cuda.cpu().to_vector_uint8();
        ASSERT_EQ(elig_vec.size(), N);
        EXPECT_EQ(elig_vec[0], 0u);
        EXPECT_EQ(elig_vec[1], 1u);
        EXPECT_EQ(elig_vec[2], 0u);
        EXPECT_EQ(elig_vec[3], 0u);

        // Verify linear_opacity_grad applies exact d(-log(1-alpha))/do = alpha (opaque > transparent)
        // and includes cubemap residual in sky color matching.
        constexpr float kShC0 = 0.28209479177387814f;
        const float dc_base = (0.5f - 0.5f) / kShC0;
        const float dc_splat = (0.9f - 0.5f) / kShC0; // matches SH(0.5) + cubemap(0.4) = 0.9
        const auto sky_coeffs = Tensor::from_vector({dc_base, dc_base, dc_base}, {1, 3}, Device::CUDA);
        const auto cubemap = Tensor::full({6, 4, 4, 3}, 0.4f, Device::CUDA);
        const auto sh0_cuda = Tensor::from_vector(
            std::vector<float>(3 * N, dc_splat), {N, 3}, Device::CUDA);
        const auto cam_pos_cuda = Tensor::zeros({3}, Device::CUDA, DataType::Float32);
        // Splat 1: high opacity (~0.95), Splat 2: low opacity (~0.05), both eligible here.
        const auto opacity_raw = Tensor::from_vector({2.944439f, 2.944439f, -2.944439f, 0.0f}, {N}, Device::CUDA);
        const auto coverage = Tensor::full({N}, 100.0f, Device::CUDA);
        const float inv_area = 1.0f / static_cast<float>(W * H);
        auto opacity_grad = Tensor::zeros({N}, Device::CUDA, DataType::Float32);
        const auto support_all = tensor_from_u8(std::vector<uint8_t>(32 * 64, 1), {32, 64});
        const auto elig_test = tensor_from_u8({0, 1, 1, 0}, {N});

        geosun::splat::training::kernels::GutSkyNullspaceRegularization sky_reg{};
        sky_reg.means = means_cuda.ptr<float>();
        sky_reg.sh0 = sh0_cuda.ptr<float>();
        sky_reg.sh0_stride = 3;
        sky_reg.cam_position = cam_pos_cuda.ptr<float>();
        sky_reg.sky_sh_coeffs = sky_coeffs.ptr<float>();
        sky_reg.sky_sh_degree = 0;
        sky_reg.sky_cubemap = cubemap.ptr<float>();
        sky_reg.sky_cubemap_res = 4;
        sky_reg.sky_up_x = 0.0f;
        sky_reg.sky_up_y = -1.0f;
        sky_reg.sky_up_z = 0.0f;
        sky_reg.weight = 0.1f;
        sky_reg.eligible_mask = elig_test.ptr<uint8_t>();
        sky_reg.sky_support = support_all.ptr<uint8_t>();
        sky_reg.linear_opacity_grad = true;

        geosun::splat::training::kernels::launch_gut_visible_opacity_regularization(
            opacity_raw.ptr<float>(), coverage.ptr<float>(), nullptr,
            opacity_grad.ptr<float>(), N, 0.0f, inv_area, nullptr, sky_reg);
        cudaDeviceSynchronize();

        const auto grads = opacity_grad.cpu().to_vector();
        EXPECT_FLOAT_EQ(grads[0], 0.0f);
        EXPECT_GT(grads[1], grads[2] * 10.0f);
        EXPECT_NEAR(grads[1], sky_reg.weight * (100.0f * inv_area) * 0.95f, 1e-4f);
        EXPECT_NEAR(grads[2], sky_reg.weight * (100.0f * inv_area) * 0.05f, 1e-4f);
    }

    TEST(SkyboxBoundaryTest, FitParallaxPriorLocksClosedWhenAllSegmentMasksLackSkyBand) {
        constexpr int kW = 32;
        constexpr int kH = 32;
        constexpr int kViews = 6;
        constexpr double kPi = 3.14159265358979323846;

        auto make_views = [&](const bool with_mask, const uint8_t upper_band_val) {
            std::vector<geosun::splat::training::ParallaxViewInput> views;
            views.reserve(kViews);
            for (int v = 0; v < kViews; ++v) {
                const double a = 2.0 * kPi * static_cast<double>(v) / static_cast<double>(kViews);
                geosun::splat::training::ParallaxViewInput view;
                view.rotation_w2c = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
                view.cam_center = {2.0 * std::cos(a), 0.0, 2.0 * std::sin(a)};
                view.fx = 16.0;
                view.fy = 16.0;
                view.cx = 16.0;
                view.cy = 16.0;
                view.model = static_cast<int>(geosun::splat::core::CameraModelType::PINHOLE);
                view.width = kW;
                view.height = kH;
                view.rgb_hwc.resize(static_cast<size_t>(kW) * static_cast<size_t>(kH) * 3u);
                for (int y = 0; y < kH; ++y) {
                    const float c = (y < 13) ? 0.95f : 0.20f;
                    for (int x = 0; x < kW; ++x) {
                        const size_t base = (static_cast<size_t>(y) * static_cast<size_t>(kW) +
                                             static_cast<size_t>(x)) *
                                            3u;
                        view.rgb_hwc[base + 0] = c;
                        view.rgb_hwc[base + 1] = c;
                        view.rgb_hwc[base + 2] = c;
                    }
                }
                if (with_mask) {
                    view.mask_u8.assign(static_cast<size_t>(kW) * static_cast<size_t>(kH), 255u);
                    for (int y = 0; y < kH; ++y) {
                        for (int x = 0; x < kW; ++x) {
                            const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(kW) +
                                               static_cast<size_t>(x);
                            if (x == 0 || x == kW - 1 || y == 0 || y == kH - 1) {
                                view.mask_u8[idx] = 0u;
                            } else if (upper_band_val != 255u && y < 8) {
                                view.mask_u8[idx] = upper_band_val;
                            }
                        }
                    }
                }
                views.push_back(std::move(view));
            }
            return views;
        };

        geosun::splat::training::BackgroundSHConfig cfg{};
        cfg.cubemap_res = 0;

        // 1. Unmasked views with bright upper hemisphere -> open via brightness parallax.
        geosun::splat::training::BackgroundSH sky_unmasked(3, cfg);
        const auto sum1 = sky_unmasked.fit_parallax_prior_from_views(make_views(false, 255u));
        EXPECT_FALSE(sum1.closed_scene);
        EXPECT_FALSE(sky_unmasked.is_closed_black());

        // 2. All views carry {0, 255} authored masks with zero sky (128) pixels -> lock closed.
        geosun::splat::training::BackgroundSH sky_nosky(3, cfg);
        const auto sum2 = sky_nosky.fit_parallax_prior_from_views(make_views(true, 255u));
        EXPECT_TRUE(sum2.closed_scene);
        EXPECT_TRUE(sky_nosky.is_closed_black());

        // 3. All views carry {0, 128, 255} masks with sky (128) band -> remain open.
        geosun::splat::training::BackgroundSH sky_masked(3, cfg);
        const auto sum3 = sky_masked.fit_parallax_prior_from_views(make_views(true, 128u));
        EXPECT_FALSE(sum3.closed_scene);
        EXPECT_FALSE(sky_masked.is_closed_black());

        // 4. All views carry {0, 192, 255} masks (transition band present, zero 128 pixels) -> remain open.
        geosun::splat::training::BackgroundSH sky_transition(3, cfg);
        const auto sum4 = sky_transition.fit_parallax_prior_from_views(make_views(true, 192u));
        EXPECT_FALSE(sum4.closed_scene);
        EXPECT_FALSE(sky_transition.is_closed_black());

        // 5. All views carry {0, 255} masks with allow_closed_without_sky_mask = false -> remain open.
        geosun::splat::training::BackgroundSH sky_disallowed(3, cfg);
        const auto sum5 = sky_disallowed.fit_parallax_prior_from_views(make_views(true, 255u), false);
        EXPECT_FALSE(sum5.closed_scene);
        EXPECT_FALSE(sky_disallowed.is_closed_black());
    }

    TEST(SkyboxBoundaryTest, ZeroSkyViewsDoNotAdvanceStepOrInflateFirstActiveStep) {
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        constexpr int kW = 16;
        constexpr int kH = 16;
        auto cam = make_pinhole_camera(kW, kH, 16.0f);
        const auto gt_sky = Tensor::full({3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, 0.85f, Device::CUDA);
        const auto mask_fg = tensor_from_u8(std::vector<uint8_t>(static_cast<size_t>(kH * kW), 255u), {kH, kW});
        const auto mask_sky = tensor_from_u8(std::vector<uint8_t>(static_cast<size_t>(kH * kW), 128u), {kH, kW});

        BackgroundSHConfig cfg{};
        cfg.cubemap_res = 8;
        BackgroundSH sky_gated(3, cfg);
        BackgroundSH sky_fresh(3, cfg);

        for (int i = 0; i < 200; ++i) {
            sky_gated.zero_grad();
            sky_gated.backward_segment_and_ignore(cam, gt_sky, mask_fg, 1.0f, 0, true);
            sky_gated.step();
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(sky_gated.step_count(), 0)
            << "Zero-sky views must not advance BackgroundSH Adam step counter";

        sky_gated.zero_grad();
        sky_gated.backward_segment_and_ignore(cam, gt_sky, mask_sky, 1.0f, 0, true);
        sky_gated.step();

        sky_fresh.zero_grad();
        sky_fresh.backward_segment_and_ignore(cam, gt_sky, mask_sky, 1.0f, 0, true);
        sky_fresh.step();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        EXPECT_EQ(sky_gated.step_count(), 1);
        EXPECT_EQ(sky_fresh.step_count(), 1);

        const auto coeffs_gated = sky_gated.coefficient_values();
        const auto coeffs_fresh = sky_fresh.coefficient_values();
        ASSERT_EQ(coeffs_gated.size(), coeffs_fresh.size());
        for (size_t i = 0; i < coeffs_gated.size(); ++i) {
            EXPECT_NEAR(coeffs_gated[i], coeffs_fresh[i], 1.0e-5f)
                << "SH coeff " << i << " diverged after 200 zero-sky steps";
        }
        const auto cube_gated = sky_gated.cubemap_residual_values();
        const auto cube_fresh = sky_fresh.cubemap_residual_values();
        ASSERT_EQ(cube_gated.size(), cube_fresh.size());
        for (size_t i = 0; i < cube_gated.size(); ++i) {
            EXPECT_NEAR(cube_gated[i], cube_fresh[i], 1.0e-5f)
                << "Cubemap texel " << i << " diverged after 200 zero-sky steps";
        }

        std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
        sky_gated.serialize(ss);
        ss.seekg(0);
        BackgroundSH sky_loaded(3, cfg);
        sky_loaded.adopt(BackgroundSH::deserialize(ss));
        EXPECT_EQ(sky_loaded.step_count(), 1);
        const auto coeffs_loaded = sky_loaded.coefficient_values();
        ASSERT_EQ(coeffs_loaded.size(), coeffs_gated.size());
        for (size_t i = 0; i < coeffs_loaded.size(); ++i) {
            EXPECT_NEAR(coeffs_loaded[i], coeffs_gated[i], 1.0e-6f);
        }

        // Adopting a checkpoint with step=50 must upload device_step_=50, stay at 50 across
        // zero-sky steps, advance to 51 on the next active sky view, and serialize 51.
        ss.clear();
        ss.seekg(0);
        auto resumed_state = BackgroundSH::deserialize(ss);
        resumed_state.step = 50;
        BackgroundSH sky_resumed(3, cfg);
        sky_resumed.adopt(std::move(resumed_state));
        EXPECT_EQ(sky_resumed.step_count(), 50);
        for (int i = 0; i < 10; ++i) {
            sky_resumed.zero_grad();
            sky_resumed.backward_segment_and_ignore(cam, gt_sky, mask_fg, 1.0f, 0, true);
            sky_resumed.step();
        }
        EXPECT_EQ(sky_resumed.step_count(), 50);
        sky_resumed.zero_grad();
        sky_resumed.backward_segment_and_ignore(cam, gt_sky, mask_sky, 1.0f, 0, true);
        sky_resumed.step();
        EXPECT_EQ(sky_resumed.step_count(), 51);
        std::stringstream ss2(std::ios::in | std::ios::out | std::ios::binary);
        sky_resumed.serialize(ss2);
        ss2.seekg(0);
        BackgroundSH sky_resumed_loaded(3, cfg);
        sky_resumed_loaded.adopt(BackgroundSH::deserialize(ss2));
        EXPECT_EQ(sky_resumed_loaded.step_count(), 51);
    }

    TEST(SkyboxBoundaryTest, ParallaxInitRetainsWideFisheyeSkyPast180Degrees) {
        constexpr int kW = 64;
        constexpr int kH = 64;
        constexpr int kViews = 6;
        constexpr double kPi = 3.14159265358979323846;
        constexpr double kF = 12.0;
        constexpr double kCx = 32.0;
        constexpr double kCy = 32.0;

        auto make_fisheye_views = [&](const bool distorted, const bool only_wrapped_corner) {
            std::vector<geosun::splat::training::ParallaxViewInput> views;
            views.reserve(kViews);
            for (int v = 0; v < kViews; ++v) {
                const double a = 2.0 * kPi * static_cast<double>(v) / static_cast<double>(kViews);
                geosun::splat::training::ParallaxViewInput view;
                view.rotation_w2c = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
                view.cam_center = {2.0 * std::cos(a), 0.0, 2.0 * std::sin(a)};
                view.fx = kF;
                view.fy = kF;
                view.cx = kCx;
                view.cy = kCy;
                view.model = static_cast<int>(geosun::splat::core::CameraModelType::FISHEYE);
                view.has_distortion = distorted;
                if (distorted) {
                    view.radial[0] = -0.02;
                    view.radial[1] = 0.002;
                }
                view.width = kW;
                view.height = kH;
                view.rgb_hwc.resize(static_cast<size_t>(kW * kH * 3), 0.2f);
                view.mask_u8.assign(static_cast<size_t>(kW * kH), 255u);
                for (int y = 0; y < kH; ++y) {
                    for (int x = 0; x < kW; ++x) {
                        const double u = (static_cast<double>(x) + 0.5 - kCx) / kF;
                        const double vv = (static_cast<double>(y) + 0.5 - kCy) / kF;
                        const double r_norm = std::hypot(u, vv);
                        const size_t idx = static_cast<size_t>(y * kW + x);
                        const size_t base = idx * 3u;
                        bool is_sky = false;
                        if (only_wrapped_corner) {
                            // Strictly beyond pi (>180 deg half-angle): must be rejected to prevent antipodal wrap.
                            is_sky = (r_norm > kPi + 0.10);
                        } else {
                            // Upper-hemisphere peripheral ring in [92 deg, 108 deg] (~184-216 deg FOV):
                            // strictly above old 0.49*pi (88.2 deg) cutoff, well inside a real >180 deg fisheye.
                            const double r_lo = 92.0 * kPi / 180.0;
                            const double r_hi = 108.0 * kPi / 180.0;
                            is_sky = (vv < -0.2 && r_norm >= r_lo && r_norm <= r_hi);
                        }
                        if (is_sky) {
                            view.mask_u8[idx] = 128u;
                            view.rgb_hwc[base + 0] = 0.85f;
                            view.rgb_hwc[base + 1] = 0.90f;
                            view.rgb_hwc[base + 2] = 0.98f;
                        } else if (r_norm > 110.0 * kPi / 180.0) {
                            view.mask_u8[idx] = 0u;
                        }
                    }
                }
                views.push_back(std::move(view));
            }
            return views;
        };

        geosun::splat::training::BackgroundSHConfig cfg{};
        cfg.cubemap_res = 0;

        // 1) Distorted >180 deg fisheye retains peripheral sky ring past 88.2 deg.
        geosun::splat::training::BackgroundSH sky_dist(3, cfg);
        const auto sum_dist = sky_dist.fit_parallax_prior_from_views(make_fisheye_views(true, false));
        EXPECT_FALSE(sum_dist.closed_scene)
            << "Distorted >180 deg fisheye peripheral sky ring was discarded by 0.49*pi cutoff";
        EXPECT_FALSE(sky_dist.is_closed_black());
        EXPECT_GT(sum_dist.stage2_bins, 0);

        // 2) Undistorted equidistant >180 deg fisheye retains peripheral sky ring past 88.2 deg.
        geosun::splat::training::BackgroundSH sky_eq(3, cfg);
        const auto sum_eq = sky_eq.fit_parallax_prior_from_views(make_fisheye_views(false, false));
        EXPECT_FALSE(sum_eq.closed_scene)
            << "Undistorted equidistant >180 deg fisheye peripheral sky ring was discarded";
        EXPECT_FALSE(sky_eq.is_closed_black());
        EXPECT_GT(sum_eq.stage2_bins, 0);

        // 3) Undistorted equidistant corners beyond pi (antipodal wrap) remain rejected.
        geosun::splat::training::BackgroundSH sky_wrap(3, cfg);
        const auto sum_wrap = sky_wrap.fit_parallax_prior_from_views(make_fisheye_views(false, true));
        EXPECT_TRUE(sum_wrap.closed_scene)
            << "Undistorted equidistant pixels past pi wrapped around antipode and leaked into sky bins";
        EXPECT_TRUE(sky_wrap.is_closed_black());
    }

    TEST(SkyboxBoundaryTest, SkyNullspaceEligibilityProtectsAuthoredTransitionExterior) {
        using namespace geosun::splat::core;
        using namespace geosun::splat::training::kernels;

        // 3 splats all outside cropbox [-10, 10]^3 projecting to mask bands [128 (sky), 192 (transition), 255 (solid)].
        const auto radii = Tensor::from_vector(std::vector<int32_t>{4, 4, 4, 4, 4, 4}, {3, 2}, Device::CUDA);
        const auto means2d = Tensor::from_vector(std::vector<float>{0.5f, 0.5f, 1.5f, 0.5f, 2.5f, 0.5f}, {3, 2}, Device::CUDA);
        const auto means = Tensor::from_vector(std::vector<float>{
                                                   50.0f, 0.0f, 0.0f,
                                                   60.0f, 0.0f, 0.0f,
                                                   70.0f, 0.0f, 0.0f},
                                               {3, 3}, Device::CUDA);
        const auto mask_u8 = tensor_from_u8({128u, 192u, 255u}, {1, 3});

        GutSkyEligibilityInputs inputs{};
        inputs.means = means.ptr<float>();
        inputs.width = 3;
        inputs.height = 1;
        inputs.mask_u8 = mask_u8.ptr<uint8_t>();
        inputs.mask_segment_and_ignore = true;
        inputs.has_cropbox = true;
        inputs.model_to_cropbox_rows[0] = 1.0f;
        inputs.model_to_cropbox_rows[5] = 1.0f;
        inputs.model_to_cropbox_rows[10] = 1.0f;
        inputs.crop_min[0] = -10.0f;
        inputs.crop_min[1] = -10.0f;
        inputs.crop_min[2] = -10.0f;
        inputs.crop_max[0] = 10.0f;
        inputs.crop_max[1] = 10.0f;
        inputs.crop_max[2] = 10.0f;

        // 1. Authored 4-band outdoor mask: only 128 sky is eligible; 192 out-of-box terrain is protected.
        {
            inputs.mask_solid_band_authored = true;
            auto eligible = Tensor::zeros({3}, Device::CUDA, DataType::UInt8);
            capture_gut_sky_nullspace_eligibility(
                radii.ptr<int32_t>(), means2d.ptr<float>(), inputs, eligible.ptr<uint8_t>(), 3u, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto host = eligible.cpu().contiguous();
            const auto* p = host.ptr<uint8_t>();
            EXPECT_EQ(p[0], 1u);
            EXPECT_EQ(p[1], 0u);
            EXPECT_EQ(p[2], 0u);
        }

        // 2. Legacy unauthored mask: preserves sky_px || (outside_cropbox && !solid_px).
        {
            inputs.mask_solid_band_authored = false;
            auto eligible = Tensor::zeros({3}, Device::CUDA, DataType::UInt8);
            capture_gut_sky_nullspace_eligibility(
                radii.ptr<int32_t>(), means2d.ptr<float>(), inputs, eligible.ptr<uint8_t>(), 3u, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto host = eligible.cpu().contiguous();
            const auto* p = host.ptr<uint8_t>();
            EXPECT_EQ(p[0], 1u);
            EXPECT_EQ(p[1], 1u);
            EXPECT_EQ(p[2], 1u);
        }
    }

    TEST(SkyboxBoundaryTest, ExteriorTransition176MaskResizeRoiInvarianceDensifyAndFreeSpace) {
        using namespace geosun::splat::core;
        using namespace geosun::splat::training::kernels;

        // 1) resize_mask_nearest preserves 176 on pure 176 and (176 + 128) blocks while promoting
        //    in-box (192/255 + 128/176) mixtures to 192/255.
        {
            const std::vector<uint8_t> src_u8{
                176, 176, 176, 128,
                176, 176, 128, 128,
                255, 176, 192, 176,
                176, 176, 128, 176,
            };
            const auto t_u8 = tensor_from_u8(src_u8, {4, 4});
            const auto down = resize_mask_nearest(t_u8, 2, 2);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto dv = down.cpu().to_vector();
            ASSERT_EQ(dv.size(), 4u);
            EXPECT_NEAR(dv[0], kMaskExteriorKeepValue, 1.0e-5f);   // pure 176 -> 176/255
            EXPECT_NEAR(dv[1], kMaskExteriorKeepValue, 1.0e-5f);   // 176 + 128 -> 176/255
            EXPECT_NEAR(dv[2], kMaskTransitionValue, 1.0e-5f);     // 255 + 176 -> 192/255
            EXPECT_NEAR(dv[3], kMaskTransitionValue, 1.0e-5f);     // 192 + 176 + 128 -> 192/255
        }

        // 2) roi_weight_map keeps 176 pinned at outside_weight (0.05) even when an inflated foreground
        //    splat renders alpha=0.85, surface_depth/alpha=5.0m strictly INSIDE cropbox [-10, 10]^3!
        {
            auto cam = make_pinhole_camera(4, 1, 8.0f);
            cam.sync_pose_to_stream(nullptr);
            const auto mask_u8 = tensor_from_u8({176u, 192u, 255u, 128u}, {1, 4});
            const Tensor surf_depth = Tensor::from_vector({4.25f, 4.25f, 4.25f, 4.25f}, {1, 4}, Device::CUDA);
            const Tensor surf_alpha = Tensor::from_vector({0.85f, 0.85f, 0.85f, 0.85f}, {1, 4}, Device::CUDA);
            Tensor roi_out = Tensor::empty({1, 4}, Device::CUDA, DataType::Float32);
            launch_roi_weight_map(
                cam.world_view_transform_ptr(), cam.cam_position_ptr(),
                8.0f, 8.0f, 2.0f, 0.5f, 4, 1,
                glm::mat4(1.0f), glm::vec3(-10.0f), glm::vec3(10.0f),
                /*inverse=*/false, /*outside_weight=*/0.05f,
                nullptr, surf_depth.ptr<float>(), surf_alpha.ptr<float>(),
                roi_out.ptr<float>(), nullptr,
                /*keep_unrendered_in_roi=*/true,
                mask_u8.ptr<uint8_t>(), nullptr, /*solid_mask_is_band=*/true);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto rv = roi_out.cpu().to_vector();
            EXPECT_NEAR(rv[0], 0.05f, 1.0e-5f); // 176 exterior building pinned outside ROI!
            EXPECT_NEAR(rv[1], 1.00f, 1.0e-5f); // 192 in-box transition inside cropbox
            EXPECT_NEAR(rv[2], 1.00f, 1.0e-5f); // 255 solid inside cropbox
            EXPECT_NEAR(rv[3], 0.05f, 1.0e-5f); // 128 sky pinned outside ROI!
        }

        // 3) Photometric keep weight & densification error map zero {0, 128, 176} and retain {192, 255};
        //    eval_mask excludes 176.
        {
            const auto mask_u8 = tensor_from_u8({0u, 128u, 176u, 192u, 255u}, {1, 5});
            Tensor photo_w = Tensor::empty({1, 5}, Device::CUDA, DataType::Float32);
            launch_fuse_photometric_mask_weight_u8(
                mask_u8.ptr<uint8_t>(), nullptr, photo_w.ptr<float>(), 1, 5,
                MaskPhotoMode::SegmentAndIgnore, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto pw = photo_w.cpu().to_vector();
            EXPECT_FLOAT_EQ(pw[0], 0.0f);
            EXPECT_FLOAT_EQ(pw[1], 0.0f);
            EXPECT_FLOAT_EQ(pw[2], 0.0f); // 176 has zero photometric pull toward out-of-box dark buildings
            EXPECT_FLOAT_EQ(pw[3], 1.0f);
            EXPECT_FLOAT_EQ(pw[4], 1.0f);

            const Tensor ssim_map = Tensor::full({1, 1, 5}, 0.25f, Device::CUDA, DataType::Float32);
            Tensor err_out = Tensor::empty({1, 5}, Device::CUDA, DataType::Float32);
            DensifyErrorMapParams ep{};
            ep.ssim_map = ssim_map.ptr<float>();
            ep.ssim_channels = 1;
            ep.mask_u8 = mask_u8.ptr<uint8_t>();
            ep.mask_segment_and_ignore = true;
            ep.error_out = err_out.ptr<float>();
            ep.H = 1;
            ep.W = 5;
            launch_build_densification_error_map(ep);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto ev = err_out.cpu().to_vector();
            EXPECT_FLOAT_EQ(ev[0], 0.0f);
            EXPECT_FLOAT_EQ(ev[1], 0.0f);
            EXPECT_FLOAT_EQ(ev[2], 0.0f); // 176 never spawns MRNF splats
            EXPECT_NEAR(ev[3], 0.75f, 1.0e-5f);
            EXPECT_NEAR(ev[4], 0.75f, 1.0e-5f);

            const auto eval_keep = geosun::splat::training::classify_keep_mask_for_metrics(mask_u8);
            const auto kv = eval_keep.to(DataType::Float32).cpu().to_vector();
            EXPECT_FLOAT_EQ(kv[0], 0.0f);
            EXPECT_FLOAT_EQ(kv[1], 0.0f);
            EXPECT_FLOAT_EQ(kv[2], 0.0f); // 176 excluded from foreground eval keep mask
            EXPECT_FLOAT_EQ(kv[3], 1.0f);
            EXPECT_FLOAT_EQ(kv[4], 1.0f);
        }

        // 4) Exterior-box free_space carves mid-air saucers along 3x3 all-176 rays up to cropbox exit - margin
        //    at full 1x base_weight even when photometric pixel_weight is 0 on 176, while protecting thin_structure!
        {
            constexpr int kH = 5, kW = 5;
            auto cam = make_pinhole_camera(kW, kH, 64.0f);
            cam.sync_pose_to_stream(nullptr);
            const auto mask_u8 = tensor_from_u8(std::vector<uint8_t>(kH * kW, 176u), {kH, kW});
            std::vector<uint8_t> thin_h(kH * kW, 0u);
            thin_h[2 * kW + 3] = 64u; // thin structure at (3, 2) must be protected!
            const auto thin_u8 = tensor_from_u8(thin_h, {kH, kW});
            const Tensor pix_w = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
            Tensor fs_lim = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
            Tensor fs_wt = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);

            ExteriorFreeSpaceConfig ext{};
            ext.mask_u8 = mask_u8.ptr<uint8_t>();
            ext.thin_struct_u8 = thin_u8.ptr<uint8_t>();
            ext.world_to_camera = cam.world_view_transform_ptr();
            ext.camera_position = cam.cam_position_ptr();
            ext.world_to_cropbox_rows[0] = 1.0f;
            ext.world_to_cropbox_rows[5] = 1.0f;
            ext.world_to_cropbox_rows[10] = 1.0f;
            ext.crop_min[0] = -10.0f;
            ext.crop_min[1] = -10.0f;
            ext.crop_min[2] = -10.0f;
            ext.crop_max[0] = 10.0f;
            ext.crop_max[1] = 10.0f;
            ext.crop_max[2] = 10.0f;
            ext.fx = 64.0f;
            ext.fy = 64.0f;
            ext.cx = 2.5f;
            ext.cy = 2.5f;

            constexpr float kWeight = 0.05f;
            const float expected_base_w = kWeight / static_cast<float>(kH * kW);
            launch_build_free_space_map(
                /*target_depth=*/nullptr, kW, kH, 1.0f, 0.0f, kWeight,
                fs_lim.ptr<float>(), fs_wt.ptr<float>(), nullptr, pix_w.ptr<float>(), nullptr, &ext);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto lv = fs_lim.cpu().to_vector();
            const auto wv = fs_wt.cpu().to_vector();
            // Center pixel (2, 2) looks straight along +Z through z_max = 10.0m -> d_free = 10.0 - 1.0 = 9.0m, full 1x weight!
            EXPECT_NEAR(lv[2 * kW + 2], 9.0f, 1.0e-3f);
            EXPECT_NEAR(wv[2 * kW + 2], expected_base_w, expected_base_w * 0.02f);
            // Thin-structure pixel (3, 2) is protected (exact 0)!
            EXPECT_FLOAT_EQ(lv[2 * kW + 3], 0.0f);
            EXPECT_FLOAT_EQ(wv[2 * kW + 3], 0.0f);

            // 5) Outside-CropBox camera regressions:
            //    (a) launch_roi_weight_map without surface_depth keeps 128 Sky rays through the
            //        CropBox at 1.0 (full sky opacity penalty) while still pinning 176 Exterior to outside_weight.
            //    (b) launch_build_free_space_map does not emit [0, t_exit] free-space clearing when
            //        camera lies outside the CropBox (t_enter > 0).
            ExteriorFreeSpaceConfig ext_outside = ext;
            ext_outside.crop_min[2] = 5.0f;
            ext_outside.crop_max[2] = 15.0f;
            launch_build_free_space_map(
                /*target_depth=*/nullptr, kW, kH, 1.0f, 0.0f, kWeight,
                fs_lim.ptr<float>(), fs_wt.ptr<float>(), nullptr, pix_w.ptr<float>(), nullptr, &ext_outside);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto lv_out = fs_lim.cpu().to_vector();
            EXPECT_FLOAT_EQ(lv_out[2 * kW + 2], 0.0f)
                << "Outside-CropBox camera (t_enter > 0) must not emit [0, t_exit] exterior free-space";

            auto cam_roi = make_pinhole_camera(4, 1, 8.0f);
            cam_roi.sync_pose_to_stream(nullptr);
            const auto mask_roi = tensor_from_u8({176u, 192u, 255u, 128u}, {1, 4});
            Tensor roi_outside = Tensor::empty({1, 4}, Device::CUDA, DataType::Float32);
            launch_roi_weight_map(
                cam_roi.world_view_transform_ptr(), cam_roi.cam_position_ptr(),
                8.0f, 8.0f, 2.0f, 0.5f, 4, 1,
                glm::mat4(1.0f), glm::vec3(-10.0f, -10.0f, 5.0f), glm::vec3(10.0f, 10.0f, 15.0f),
                /*inverse=*/false, /*outside_weight=*/0.05f,
                nullptr, /*surface_depth=*/nullptr, /*surface_alpha=*/nullptr,
                roi_outside.ptr<float>(), nullptr,
                /*keep_unrendered_in_roi=*/true,
                mask_roi.ptr<uint8_t>(), nullptr, /*solid_mask_is_band=*/true);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto ro = roi_outside.cpu().to_vector();
            EXPECT_NEAR(ro[0], 0.05f, 1.0e-5f) << "176 Exterior stays pinned outside ROI for outside-box camera";
            EXPECT_NEAR(ro[1], 1.00f, 1.0e-5f);
            EXPECT_NEAR(ro[2], 1.00f, 1.0e-5f);
            EXPECT_NEAR(ro[3], 1.00f, 1.0e-5f) << "128 Sky ray through CropBox must keep 1.0 opacity weight";
        }
    }

} // namespace
