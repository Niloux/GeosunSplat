/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/tensor.hpp"
#include "io/cuda/masked_image_fill.hpp"
#include "lfs/kernels/gut_regularization.cuh"
#include "training/components/background_sh.hpp"
#include "training/kernels/roi_weight_map.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <vector>

namespace {

    lfs::core::Tensor tensor_from_u8(const std::vector<uint8_t>& data, const lfs::core::TensorShape& shape) {
        using namespace lfs::core;
        auto cpu = Tensor::empty(shape, Device::CPU, DataType::UInt8);
        std::memcpy(cpu.data_ptr(), data.data(), data.size());
        return cpu.to(Device::CUDA);
    }

    lfs::core::Camera make_pinhole_camera(const int width, const int height, const float focal) {
        using namespace lfs::core;
        auto R = Tensor::eye(3, Device::CPU);
        auto T = Tensor::zeros({3}, Device::CPU, DataType::Float32);
        auto rad = Tensor::empty({0}, Device::CPU, DataType::Float32);
        auto tan = Tensor::empty({0}, Device::CPU, DataType::Float32);
        Camera cam(
            R, T,
            focal, focal,
            0.5f * static_cast<float>(width),
            0.5f * static_cast<float>(height),
            rad, tan,
            CameraModelType::PINHOLE,
            "test_cam", {}, {},
            width, height,
            0, 0);
        return cam;
    }

    TEST(SkyboxBoundaryTest, ApplyKeptBackgroundGatesUpperSkyAndPreservesThinTwigsAndRoads) {
        using namespace lfs::core;
        constexpr int W = 32;
        constexpr int H = 32;
        auto cam = make_pinhole_camera(W, H, 16.0f);

        lfs::training::BackgroundSHConfig cfg{};
        cfg.cubemap_res = 0;
        lfs::training::BackgroundSH sky(0, cfg);
        constexpr float kShC0 = 0.28209479177387814f;
        const std::array<float, 3> sky_rgb{0.85f, 0.88f, 0.92f};
        const std::vector<float> coeffs{
            (sky_rgb[0] - 0.5f) / kShC0,
            (sky_rgb[1] - 0.5f) / kShC0,
            (sky_rgb[2] - 0.5f) / kShC0};
        sky.set_coefficient_values(coeffs);
        sky.set_prior_anchor(coeffs, {0.0f, -1.0f, 0.0f});

        Tensor sky_bg;
        sky.render(cam, sky_bg);

        std::vector<uint8_t> mask_host(static_cast<size_t>(H * W), 255);
        mask_host[4 * W + 20] = 128; // sky pixel in upper hemisphere

        std::vector<float> target_host(static_cast<size_t>(3 * H * W), 0.0f);
        std::vector<float> kept_host(static_cast<size_t>(3 * H * W), 0.0f);
        const std::array<float, 3> kept_rgb{0.25f, 0.35f, 0.45f};
        const std::array<float, 3> dark_rgb{0.10f, 0.20f, 0.10f};

        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t idx = static_cast<size_t>(y * W + x);
                for (int c = 0; c < 3; ++c) {
                    kept_host[static_cast<size_t>(c * H * W) + idx] = kept_rgb[static_cast<size_t>(c)];
                    target_host[static_cast<size_t>(c * H * W) + idx] = dark_rgb[static_cast<size_t>(c)];
                }
            }
        }
        // Case 1: upper-hemisphere kept pixel matching sky color far from 128
        for (int c = 0; c < 3; ++c) {
            target_host[static_cast<size_t>(c * H * W) + (4 * W + 6)] = sky_rgb[static_cast<size_t>(c)];
            // Case 4: lower-hemisphere kept pixel matching sky color (road/walkway)
            target_host[static_cast<size_t>(c * H * W) + (28 * W + 6)] = sky_rgb[static_cast<size_t>(c)];
        }

        const auto mask_cuda = tensor_from_u8(mask_host, {static_cast<size_t>(H), static_cast<size_t>(W)});
        const auto kept_cuda = Tensor::from_vector(kept_host, {3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
        const auto target_cuda = Tensor::from_vector(target_host, {3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
        const Tensor expected_sky = sky_bg.clone();

        lfs::training::BackgroundSHMask bg_mask{
            .mask = mask_cuda,
            .segment_and_ignore = true,
            .sky_boundary_radius = 2};

        Tensor sky_like_kept;
        sky.apply_kept_background(
            cam, sky_bg, bg_mask, kept_cuda, target_cuda, expected_sky,
            0.18f, 0.02f, &sky_like_kept);
        cudaDeviceSynchronize();

        const auto out_vec = sky_bg.cpu().to_vector();
        const auto sky_like_vec = sky_like_kept.cpu().to_vector_uint8();
        const auto expect_rgb = [&](const int x, const int y, const std::array<float, 3>& rgb) {
            const size_t idx = static_cast<size_t>(y * W + x);
            for (int c = 0; c < 3; ++c) {
                EXPECT_NEAR(out_vec[static_cast<size_t>(c * H * W) + idx], rgb[static_cast<size_t>(c)], 1e-4f);
            }
        };

        // Case 1: upper-hemisphere sky-colored kept pixel -> canonical skybox + excluded from unrendered ROI
        expect_rgb(6, 4, sky_rgb);
        EXPECT_EQ(sky_like_vec[4 * W + 6], 1u);

        // Case 2: upper-hemisphere dark foreground pixel far from 128 -> random kept background
        expect_rgb(6, 8, kept_rgb);
        EXPECT_EQ(sky_like_vec[8 * W + 6], 0u);

        // Case 3: upper-hemisphere dark twig pixel within sky_boundary_radius of 128 -> skybox bg, NOT sky-like
        expect_rgb(19, 4, sky_rgb);
        EXPECT_EQ(sky_like_vec[4 * W + 19], 0u);

        // Case 4: lower-hemisphere kept pixel (even bright) -> random kept background, NOT sky-like
        expect_rgb(6, 28, kept_rgb);
        EXPECT_EQ(sky_like_vec[28 * W + 6], 0u);
    }

    TEST(SkyboxBoundaryTest, RoiWeightMapExcludesSkyLikeUnrenderedPixels) {
        using namespace lfs::core;
        constexpr int W = 4;
        constexpr int H = 4;
        auto cam = make_pinhole_camera(W, H, 4.0f);

        const auto depth = Tensor::full({static_cast<size_t>(H), static_cast<size_t>(W)}, 2.0f, Device::CUDA);
        const auto alpha = Tensor::full({static_cast<size_t>(H), static_cast<size_t>(W)}, 0.1f, Device::CUDA);
        std::vector<uint8_t> exclude_host(static_cast<size_t>(H * W), 0);
        exclude_host[1] = 1;
        exclude_host[7] = 1;
        const auto exclude = tensor_from_u8(exclude_host, {static_cast<size_t>(H), static_cast<size_t>(W)});
        auto out_aabb = Tensor::empty({static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA, DataType::Float32);

        const glm::mat4 identity(1.0f);
        lfs::training::kernels::launch_roi_weight_map(
            cam.world_view_transform_ptr(), cam.cam_position_ptr(),
            4.0f, 4.0f, 2.0f, 2.0f, W, H,
            identity, glm::vec3(-1.0f, -1.0f, 1.0f), glm::vec3(1.0f, 1.0f, 3.0f),
            false, 0.05f, nullptr,
            depth.ptr<float>(), alpha.ptr<float>(), out_aabb.ptr<float>(),
            nullptr, true, exclude.ptr<uint8_t>());
        cudaDeviceSynchronize();

        const auto aabb_vec = out_aabb.cpu().to_vector();
        for (size_t i = 0; i < exclude_host.size(); ++i) {
            const float expected = exclude_host[i] ? 0.05f : 1.0f;
            EXPECT_FLOAT_EQ(aabb_vec[i], expected);
        }
    }

    TEST(SkyboxBoundaryTest, ResizeMaskNearestDowngradesMixedSkyKeepBlocksToIgnore) {
        using namespace lfs::core;
        const std::vector<uint8_t> src_u8{
            255, 128, 255, 255,
            255, 255, 255, 255,
            128, 128,   0, 255,
            128, 128,   0, 255,
        };
        const auto t_u8 = tensor_from_u8(src_u8, {4, 4});
        const auto out_u8 = resize_mask_nearest(t_u8, 2, 2);
        ASSERT_TRUE(out_u8.is_valid());
        const auto v_u8 = out_u8.cpu().to_vector();
        ASSERT_EQ(v_u8.size(), 4u);
        EXPECT_FLOAT_EQ(v_u8[0], 0.0f);                  // mixed 128 & 255 -> Ignore (0)
        EXPECT_FLOAT_EQ(v_u8[1], 1.0f);                  // pure 255
        EXPECT_NEAR(v_u8[2], 128.0f / 255.0f, 1e-6f);    // pure 128
        EXPECT_FLOAT_EQ(v_u8[3], 1.0f);                  // 0/255 boundary keeps nearest (1,1) = 255

        std::vector<float> src_f32(src_u8.size());
        for (size_t i = 0; i < src_u8.size(); ++i)
            src_f32[i] = static_cast<float>(src_u8[i]) / 255.0f;
        const auto t_f32 = Tensor::from_vector(src_f32, {4, 4}, Device::CUDA);
        const auto out_f32 = resize_mask_nearest(t_f32, 2, 2);
        const auto v_f32 = out_f32.cpu().to_vector();
        EXPECT_FLOAT_EQ(v_f32[0], 0.0f);
        EXPECT_FLOAT_EQ(v_f32[1], 1.0f);
        EXPECT_NEAR(v_f32[2], 128.0f / 255.0f, 1e-6f);
        EXPECT_FLOAT_EQ(v_f32[3], 1.0f);

        // Upsampling preserves nearest-neighbor without zeroing.
        const auto up = resize_mask_nearest(out_u8, 4, 4);
        const auto v_up = up.cpu().to_vector();
        EXPECT_FLOAT_EQ(v_up[0], 0.0f);
        EXPECT_FLOAT_EQ(v_up[3], 1.0f);
        EXPECT_NEAR(v_up[8], 128.0f / 255.0f, 1e-6f);

        // When suppress_mixed_sky_keep=false, pure nearest-neighbor is preserved on mixed 128/255 blocks.
        const auto raw = resize_mask_nearest(t_u8, 2, 2, nullptr, false);
        const auto v_raw = raw.cpu().to_vector();
        EXPECT_FLOAT_EQ(v_raw[0], 1.0f);
    }

    TEST(SkyboxBoundaryTest, FillMaskedImagePrefersForegroundOverCloserSkyForIgnorePixels) {
        using namespace lfs::core;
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
                    mask_host[idx] = 255; // Foreground keep
                    img_host[idx * 3 + 0] = 30;
                    img_host[idx * 3 + 1] = 60;
                    img_host[idx * 3 + 2] = 90;
                }
            }
        }

        auto img_cuda = tensor_from_u8(img_host, {static_cast<size_t>(H), static_cast<size_t>(W), 3});
        const auto mask_cuda = tensor_from_u8(mask_host, {static_cast<size_t>(H), static_cast<size_t>(W)});

        lfs::io::MaskedImageFill policy{
            .mask = mask_cuda,
            .alpha = false,
            .invert = false,
            .threshold = 0.0f,
            .keep_high_band = true,
            .keep_segment_band = true,
            .resize_factor = 1,
            .max_width = 0};
        lfs::io::fill_masked_image(img_cuda, policy, nullptr);
        cudaDeviceSynchronize();

        const auto out = img_cuda.cpu().to_vector_uint8();
        // Sky pixel (128) keeps original sky RGB.
        EXPECT_EQ(out[(1 * W + 10) * 3 + 0], 200u);
        EXPECT_EQ(out[(1 * W + 10) * 3 + 1], 210u);
        EXPECT_EQ(out[(1 * W + 10) * 3 + 2], 220u);

        // Ignore pixel at x=24 (adjacent to both 128 and 255) copies foreground 255 RGB, not sky 128.
        EXPECT_EQ(out[(1 * W + 24) * 3 + 0], 30u);
        EXPECT_EQ(out[(1 * W + 24) * 3 + 1], 60u);
        EXPECT_EQ(out[(1 * W + 24) * 3 + 2], 90u);

        // Ignore pixel at x=0 (>16 px from 255, adjacent to 128) falls back to 128 within halo.
        EXPECT_EQ(out[(1 * W + 0) * 3 + 0], 200u);
        EXPECT_EQ(out[(1 * W + 0) * 3 + 1], 210u);
        EXPECT_EQ(out[(1 * W + 0) * 3 + 2], 220u);
    }

    TEST(SkyboxBoundaryTest, SkySupportMaskBlocksNonSkyElevationsAndRoundTrips) {
        using namespace lfs::core;
        constexpr int W = 32;
        constexpr int H = 32;
        constexpr float kFocal = 10.0f;
        auto cam = make_pinhole_camera(W, H, kFocal);

        const std::array<float, 3> sky_rgb{0.94f, 0.95f, 0.97f};
        std::vector<lfs::training::ParallaxViewInput> views;
        for (int yaw_idx = 0; yaw_idx < 4; ++yaw_idx) {
            const double angle = static_cast<double>(yaw_idx) * 1.5707963267948966;
            const double c = std::cos(angle);
            const double s = std::sin(angle);
            lfs::training::ParallaxViewInput v;
            // Yaw around world Y axis (up = {0, -1, 0})
            v.rotation_w2c = {c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c};
            v.cam_center = {0.0, 0.0, 0.0};
            v.fx = kFocal;
            v.fy = kFocal;
            v.cx = 0.5 * W;
            v.cy = 0.5 * H;
            v.model = 0;
            v.width = W;
            v.height = H;
            v.rgb_hwc.resize(static_cast<size_t>(W * H * 3));
            v.mask_u8.assign(static_cast<size_t>(W * H), 255);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const size_t idx = static_cast<size_t>(y * W + x);
                    v.rgb_hwc[idx * 3 + 0] = sky_rgb[0];
                    v.rgb_hwc[idx * 3 + 1] = sky_rgb[1];
                    v.rgb_hwc[idx * 3 + 2] = sky_rgb[2];
                    if (y <= 2)
                        v.mask_u8[idx] = 128; // Overhead sky only (el > 50 deg)
                }
            }
            views.push_back(std::move(v));
        }

        lfs::training::BackgroundSHConfig cfg{};
        cfg.cubemap_res = 0;
        lfs::training::BackgroundSH sky(0, cfg);
        const auto summary = sky.fit_parallax_prior_from_views(views);
        ASSERT_FALSE(summary.closed_scene);
        ASSERT_TRUE(sky.sky_support().is_valid());

        std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
        sky.serialize(ss);
        ss.seekg(0);
        auto loaded_state = lfs::training::BackgroundSH::deserialize(ss);
        lfs::training::BackgroundSH sky_loaded(0, cfg);
        sky_loaded.adopt(std::move(loaded_state));
        ASSERT_TRUE(sky_loaded.sky_support().is_valid());
        EXPECT_EQ(sky_loaded.sky_support().cpu().to_vector_uint8(),
                  sky.sky_support().cpu().to_vector_uint8());

        Tensor sky_bg;
        sky_loaded.render(cam, sky_bg);
        const Tensor expected_sky = sky_bg.clone();

        std::vector<uint8_t> mask_host(static_cast<size_t>(H * W), 255);
        std::vector<float> target_host(static_cast<size_t>(3 * H * W), 0.0f);
        std::vector<float> kept_host(static_cast<size_t>(3 * H * W), 0.0f);
        const std::array<float, 3> kept_rgb{0.20f, 0.30f, 0.40f};
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t idx = static_cast<size_t>(y * W + x);
                for (int c = 0; c < 3; ++c) {
                    target_host[static_cast<size_t>(c * H * W) + idx] = sky_rgb[static_cast<size_t>(c)];
                    kept_host[static_cast<size_t>(c * H * W) + idx] = kept_rgb[static_cast<size_t>(c)];
                }
            }
        }

        const auto mask_cuda = tensor_from_u8(mask_host, {static_cast<size_t>(H), static_cast<size_t>(W)});
        const auto kept_cuda = Tensor::from_vector(kept_host, {3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
        const auto target_cuda = Tensor::from_vector(target_host, {3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
        lfs::training::BackgroundSHMask bg_mask{
            .mask = mask_cuda,
            .segment_and_ignore = true,
            .sky_boundary_radius = 2};

        Tensor sky_like_kept;
        sky_loaded.apply_kept_background(
            cam, sky_bg, bg_mask, kept_cuda, target_cuda, expected_sky,
            0.10f, 0.02f, &sky_like_kept);
        cudaDeviceSynchronize();

        const auto out_vec = sky_bg.cpu().to_vector();
        const auto sky_like_vec = sky_like_kept.cpu().to_vector_uint8();

        // Low-elevation white wall (y=12 -> el ~ 19 deg) is outside sky_support -> keeps random bg.
        const size_t wall_idx = static_cast<size_t>(12 * W + 16);
        EXPECT_EQ(sky_like_vec[wall_idx], 0u);
        for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(out_vec[static_cast<size_t>(c * H * W) + wall_idx], kept_rgb[static_cast<size_t>(c)], 1e-4f);
        }

        // Overhead kept pixel matching sky (y=1 -> el ~ 55 deg) is inside sky_support -> gated to skybox.
        const size_t top_idx = static_cast<size_t>(1 * W + 16);
        EXPECT_EQ(sky_like_vec[top_idx], 1u);
        for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(out_vec[static_cast<size_t>(c * H * W) + top_idx],
                        expected_sky.cpu().to_vector()[static_cast<size_t>(c * H * W) + top_idx], 1e-4f);
        }
    }

    TEST(SkyboxBoundaryTest, DepthPriorVetoesBrightForegroundWallAndPreservesUnrenderedSkyGaps) {
        using namespace lfs::core;
        constexpr int W = 32;
        constexpr int H = 32;
        auto cam = make_pinhole_camera(W, H, 16.0f);

        lfs::training::BackgroundSHConfig cfg{};
        cfg.cubemap_res = 0;
        lfs::training::BackgroundSH sky(0, cfg);
        constexpr float kShC0 = 0.28209479177387814f;
        const std::array<float, 3> sky_rgb{0.92f, 0.94f, 0.96f};
        const std::vector<float> coeffs{
            (sky_rgb[0] - 0.5f) / kShC0,
            (sky_rgb[1] - 0.5f) / kShC0,
            (sky_rgb[2] - 0.5f) / kShC0};
        sky.set_coefficient_values(coeffs);
        sky.set_prior_anchor(coeffs, {0.0f, -1.0f, 0.0f});

        Tensor sky_bg;
        sky.render(cam, sky_bg);
        const Tensor expected_sky = sky_bg.clone();

        std::vector<uint8_t> mask_host(static_cast<size_t>(H * W), 255);
        mask_host[5 * W + 16] = 0; // Ignore pixel adjacent to (13, 5)
        std::vector<float> depth_host(static_cast<size_t>(H * W), 0.0f);
        for (int y = 2; y <= 9; ++y) {
            for (int x = 2; x <= 12; ++x) {
                depth_host[static_cast<size_t>(y * W + x)] = 0.5f;
            }
        }
        std::vector<float> target_host(static_cast<size_t>(3 * H * W), 0.0f);
        std::vector<float> kept_host(static_cast<size_t>(3 * H * W), 0.0f);
        const std::array<float, 3> kept_rgb{0.25f, 0.35f, 0.45f};
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t idx = static_cast<size_t>(y * W + x);
                for (int c = 0; c < 3; ++c) {
                    target_host[static_cast<size_t>(c * H * W) + idx] = sky_rgb[static_cast<size_t>(c)];
                    kept_host[static_cast<size_t>(c * H * W) + idx] = kept_rgb[static_cast<size_t>(c)];
                }
            }
        }

        const auto mask_cuda = tensor_from_u8(mask_host, {static_cast<size_t>(H), static_cast<size_t>(W)});
        const auto depth_cuda = Tensor::from_vector(depth_host, {static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
        const auto kept_cuda = Tensor::from_vector(kept_host, {3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
        const auto target_cuda = Tensor::from_vector(target_host, {3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);

        lfs::training::BackgroundSHMask bg_mask{
            .mask = mask_cuda,
            .segment_and_ignore = true,
            .sky_boundary_radius = 2};
        lfs::training::BackgroundSHDepthPrior depth_prior{
            .depth = depth_cuda,
            .metric_ssi = true,
            .scale = 10.0f,
            .shift = 1.0f};

        Tensor sky_like_kept;
        sky.apply_kept_background(
            cam, sky_bg, bg_mask, kept_cuda, target_cuda, expected_sky,
            0.10f, 0.02f, &sky_like_kept, &depth_prior);
        cudaDeviceSynchronize();

        const auto out_vec = sky_bg.cpu().to_vector();
        const auto sky_like_vec = sky_like_kept.cpu().to_vector_uint8();

        // Smooth foreground depth vetoes white wall even though its RGB matches sky.
        const size_t wall_idx = static_cast<size_t>(6 * W + 6);
        EXPECT_EQ(sky_like_vec[wall_idx], 0u);
        for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(out_vec[static_cast<size_t>(c * H * W) + wall_idx], kept_rgb[static_cast<size_t>(c)], 1e-4f);
        }

        // Depth==0 fringe next to ignore(0) without nearby sky(128) is also vetoed.
        const size_t fringe_idx = static_cast<size_t>(5 * W + 13);
        EXPECT_EQ(sky_like_vec[fringe_idx], 0u);
        for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(out_vec[static_cast<size_t>(c * H * W) + fringe_idx], kept_rgb[static_cast<size_t>(c)], 1e-4f);
        }

        // Depth==0 pixel far from ignore(0) matching sky RGB is treated as unrendered sky gap.
        const size_t gap_idx = static_cast<size_t>(4 * W + 24);
        EXPECT_EQ(sky_like_vec[gap_idx], 1u);
        for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(out_vec[static_cast<size_t>(c * H * W) + gap_idx], sky_rgb[static_cast<size_t>(c)], 1e-4f);
        }
    }

    TEST(SkyboxBoundaryTest, GutSkyNullspaceEligibilityAndSupportProtectWhiteWallAndDissolveSkyFloaters) {
        using namespace lfs::core;
        constexpr int W = 32;
        constexpr int H = 16;
        constexpr size_t N = 4;

        std::vector<uint8_t> mask_host(static_cast<size_t>(W * H), 255);
        std::vector<uint8_t> sky_like_host(static_cast<size_t>(W * H), 0);
        mask_host[4 * W + 12] = 128;      // sky pixel
        sky_like_host[4 * W + 20] = 1;    // sky-like kept pixel
        const auto mask_cuda = tensor_from_u8(mask_host, {static_cast<size_t>(H), static_cast<size_t>(W)});
        const auto sky_like_cuda = tensor_from_u8(sky_like_host, {static_cast<size_t>(H), static_cast<size_t>(W)});

        const std::vector<float> means_host{
            0.0f, -2.0f,  5.0f, // 0: inside cropbox, projects to kept(255), not sky-like -> protected
            0.0f, -2.0f,  5.0f, // 1: inside cropbox, projects to sky(128) -> eligible
            0.0f, -2.0f,  5.0f, // 2: inside cropbox, projects to sky_like(1) -> eligible
            0.0f, -2.0f, 20.0f, // 3: outside cropbox, projects to kept(255) -> eligible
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

        lfs::training::kernels::GutSkyEligibilityInputs elig{};
        elig.means = means_cuda.ptr<float>();
        elig.width = W;
        elig.height = H;
        elig.mask_u8 = mask_cuda.ptr<uint8_t>();
        elig.mask_segment_and_ignore = true;
        elig.sky_like_kept = sky_like_cuda.ptr<uint8_t>();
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

        lfs::training::kernels::capture_gut_sky_nullspace_eligibility(
            radii_cuda.ptr<int32_t>(), means2d_cuda.ptr<float>(), elig,
            eligible_cuda.ptr<uint8_t>(), N, nullptr, nullptr);
        cudaDeviceSynchronize();

        const auto elig_vec = eligible_cuda.cpu().to_vector_uint8();
        ASSERT_EQ(elig_vec.size(), N);
        EXPECT_EQ(elig_vec[0], 0u);
        EXPECT_EQ(elig_vec[1], 1u);
        EXPECT_EQ(elig_vec[2], 1u);
        EXPECT_EQ(elig_vec[3], 1u);

        constexpr float kShC0 = 0.28209479177387814f;
        const std::array<float, 3> sky_rgb{0.9f, 0.9f, 0.9f};
        const float dc = (sky_rgb[0] - 0.5f) / kShC0;
        const auto sky_coeffs = Tensor::from_vector({dc, dc, dc}, {1, 3}, Device::CUDA);
        const auto sh0_cuda = Tensor::from_vector(
            std::vector<float>{dc, dc, dc, dc, dc, dc, dc, dc, dc, dc, dc, dc},
            {N, 3}, Device::CUDA);
        const auto cam_pos_cuda = Tensor::zeros({3}, Device::CUDA, DataType::Float32);
        const auto opacity_raw = Tensor::zeros({N}, Device::CUDA, DataType::Float32); // sigmoid(0)=0.5
        const auto coverage = Tensor::full({N}, 100.0f, Device::CUDA);
        const float inv_area = 1.0f / static_cast<float>(W * H);
        auto opacity_grad = Tensor::zeros({N}, Device::CUDA, DataType::Float32);
        const auto support_all = tensor_from_u8(std::vector<uint8_t>(32 * 64, 1), {32, 64});

        lfs::training::kernels::GutSkyNullspaceRegularization sky_reg{};
        sky_reg.means = means_cuda.ptr<float>();
        sky_reg.sh0 = sh0_cuda.ptr<float>();
        sky_reg.sh0_stride = 3;
        sky_reg.cam_position = cam_pos_cuda.ptr<float>();
        sky_reg.sky_sh_coeffs = sky_coeffs.ptr<float>();
        sky_reg.sky_sh_degree = 0;
        sky_reg.sky_up_x = 0.0f;
        sky_reg.sky_up_y = -1.0f;
        sky_reg.sky_up_z = 0.0f;
        sky_reg.weight = 0.1f;
        sky_reg.eligible_mask = eligible_cuda.ptr<uint8_t>();
        sky_reg.sky_support = support_all.ptr<uint8_t>();

        lfs::training::kernels::launch_gut_visible_opacity_regularization(
            opacity_raw.ptr<float>(), coverage.ptr<float>(), nullptr,
            opacity_grad.ptr<float>(), N, 0.0f, inv_area, nullptr, sky_reg);
        cudaDeviceSynchronize();

        const auto grads = opacity_grad.cpu().to_vector();
        const float expected_grad = sky_reg.weight * (100.0f * inv_area) * 1.0f * 0.5f * 0.5f;
        EXPECT_FLOAT_EQ(grads[0], 0.0f);
        EXPECT_NEAR(grads[1], expected_grad, 1e-6f);
        EXPECT_NEAR(grads[2], expected_grad, 1e-6f);
        EXPECT_NEAR(grads[3], expected_grad, 1e-6f);

        // Under semantic sky mask gating (linear_opacity_grad=true), eligible splats receive (1 - opacity)
        // while protected white-wall splat 0 remains at exact 0.0f.
        opacity_grad.zero_();
        sky_reg.linear_opacity_grad = true;
        lfs::training::kernels::launch_gut_visible_opacity_regularization(
            opacity_raw.ptr<float>(), coverage.ptr<float>(), nullptr,
            opacity_grad.ptr<float>(), N, 0.0f, inv_area, nullptr, sky_reg);
        cudaDeviceSynchronize();
        const auto linear_grads = opacity_grad.cpu().to_vector();
        const float expected_linear_grad = sky_reg.weight * (100.0f * inv_area) * 1.0f * 0.5f;
        EXPECT_FLOAT_EQ(linear_grads[0], 0.0f);
        EXPECT_NEAR(linear_grads[1], expected_linear_grad, 1e-6f);
        EXPECT_NEAR(linear_grads[2], expected_linear_grad, 1e-6f);
        EXPECT_NEAR(linear_grads[3], expected_linear_grad, 1e-6f);
        sky_reg.linear_opacity_grad = false;

        // Zero sky_support vetoes all directions even when eligible_mask is null.
        const auto support_none = tensor_from_u8(std::vector<uint8_t>(32 * 64, 0), {32, 64});
        opacity_grad.zero_();
        sky_reg.eligible_mask = nullptr;
        sky_reg.sky_support = support_none.ptr<uint8_t>();
        lfs::training::kernels::launch_gut_visible_opacity_regularization(
            opacity_raw.ptr<float>(), coverage.ptr<float>(), nullptr,
            opacity_grad.ptr<float>(), N, 0.0f, inv_area, nullptr, sky_reg);
        cudaDeviceSynchronize();
        for (const float g : opacity_grad.cpu().to_vector()) {
            EXPECT_FLOAT_EQ(g, 0.0f);
        }
    }

    TEST(SkyboxBoundaryTest, TreeCanopyFoliageBypassesSmearedDepthVetoWhilePlanarWhiteWallStaysProtected) {
        using namespace lfs::core;
        constexpr int W = 128;
        constexpr int H = 128;
        auto cam = make_pinhole_camera(W, H, 64.0f);

        lfs::training::BackgroundSHConfig cfg{};
        cfg.cubemap_res = 0;
        lfs::training::BackgroundSH sky(0, cfg);
        constexpr float kShC0 = 0.28209479177387814f;
        const std::array<float, 3> sky_rgb{0.94f, 0.95f, 0.96f};
        const std::vector<float> coeffs{
            (sky_rgb[0] - 0.5f) / kShC0,
            (sky_rgb[1] - 0.5f) / kShC0,
            (sky_rgb[2] - 0.5f) / kShC0};
        sky.set_coefficient_values(coeffs);
        sky.set_prior_anchor(coeffs, {0.0f, -1.0f, 0.0f});

        Tensor sky_bg;
        sky.render(cam, sky_bg);
        const Tensor expected_sky = sky_bg.clone();

        // Sky row at y=2 puts tiles ty=0..1 (y<32) near sky, and ty>=2 (y>=32) far from sky.
        std::vector<uint8_t> mask_host(static_cast<size_t>(H * W), 255);
        for (int x = 0; x < W; ++x)
            mask_host[static_cast<size_t>(2 * W + x)] = 128;

        // Smooth depth across the whole upper hemisphere (simulating MoGe-2 smearing across tree gaps).
        std::vector<float> depth_host(static_cast<size_t>(H * W), 0.5f);
        // Default planar normals (0, 0, -1), overridden to bumpy on the tree canopy region (x < 64).
        std::vector<float> normal_host(static_cast<size_t>(3 * H * W), 0.0f);
        for (size_t idx = 0; idx < static_cast<size_t>(H * W); ++idx) {
            normal_host[2 * static_cast<size_t>(H * W) + idx] = -1.0f;
        }
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < 64; ++x) {
                if (((x / 2 + y / 2) & 1) != 0) {
                    const size_t idx = static_cast<size_t>(y * W + x);
                    normal_host[0 * static_cast<size_t>(H * W) + idx] = 0.70710678f;
                    normal_host[1 * static_cast<size_t>(H * W) + idx] = 0.70710678f;
                    normal_host[2 * static_cast<size_t>(H * W) + idx] = 0.0f;
                }
            }
        }

        const std::array<float, 3> kept_rgb{0.25f, 0.35f, 0.45f};
        const std::array<float, 3> bloomed_sky_rgb{0.80f, 0.82f, 0.84f}; // rms ~ 0.135 <= 0.18
        const std::array<float, 3> dark_rgb{0.08f, 0.22f, 0.08f};
        std::vector<float> target_host(static_cast<size_t>(3 * H * W), 0.0f);
        std::vector<float> kept_host(static_cast<size_t>(3 * H * W), 0.0f);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t idx = static_cast<size_t>(y * W + x);
                const auto& tgt = (x < 64) ? bloomed_sky_rgb : sky_rgb;
                for (int c = 0; c < 3; ++c) {
                    target_host[static_cast<size_t>(c * H * W) + idx] = tgt[static_cast<size_t>(c)];
                    kept_host[static_cast<size_t>(c * H * W) + idx] = kept_rgb[static_cast<size_t>(c)];
                }
            }
        }
        // Dark foliage leaves adjacent to both near-sky (24, 20) and thick-canopy (24, 48) gaps,
        // plus a dark window frame adjacent to far-from-sky planar white wall (96, 48).
        for (const auto& [px, py] : std::array<std::pair<int, int>, 3>{{{22, 20}, {22, 48}, {94, 48}}}) {
            const size_t idx = static_cast<size_t>(py * W + px);
            for (int c = 0; c < 3; ++c)
                target_host[static_cast<size_t>(c * H * W) + idx] = dark_rgb[static_cast<size_t>(c)];
        }

        const auto mask_cuda = tensor_from_u8(mask_host, {static_cast<size_t>(H), static_cast<size_t>(W)});
        const auto depth_cuda = Tensor::from_vector(depth_host, {static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
        const auto normal_cuda = Tensor::from_vector(normal_host, {3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
        const auto kept_cuda = Tensor::from_vector(kept_host, {3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
        const auto target_cuda = Tensor::from_vector(target_host, {3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);

        lfs::training::BackgroundSHMask bg_mask{
            .mask = mask_cuda,
            .segment_and_ignore = true,
            .sky_boundary_radius = 2};
        lfs::training::BackgroundSHDepthPrior depth_prior{
            .depth = depth_cuda,
            .normal = normal_cuda,
            .metric_ssi = true,
            .scale = 10.0f,
            .shift = 1.0f};

        Tensor sky_like_kept;
        sky.apply_kept_background(
            cam, sky_bg, bg_mask, kept_cuda, target_cuda, expected_sky,
            0.18f, 0.02f, &sky_like_kept, &depth_prior);
        cudaDeviceSynchronize();

        const auto out_vec = sky_bg.cpu().to_vector();
        const auto sky_like_vec = sky_like_kept.cpu().to_vector_uint8();

        // Near-sky and thick-canopy tree gaps bypass smeared depth veto and get canonical sky RGB.
        for (const auto& [gx, gy] : std::array<std::pair<int, int>, 2>{{{24, 20}, {24, 48}}}) {
            const size_t idx = static_cast<size_t>(gy * W + gx);
            EXPECT_EQ(sky_like_vec[idx], 1u);
            for (int c = 0; c < 3; ++c) {
                EXPECT_NEAR(out_vec[static_cast<size_t>(c * H * W) + idx], sky_rgb[static_cast<size_t>(c)], 1e-4f);
            }
        }

        // Near-sky planar wall and far-from-sky planar wall next to dark window stay protected.
        for (const auto& [wx, wy] : std::array<std::pair<int, int>, 2>{{{96, 20}, {96, 48}}}) {
            const size_t idx = static_cast<size_t>(wy * W + wx);
            EXPECT_EQ(sky_like_vec[idx], 0u);
            for (int c = 0; c < 3; ++c) {
                EXPECT_NEAR(out_vec[static_cast<size_t>(c * H * W) + idx], kept_rgb[static_cast<size_t>(c)], 1e-4f);
            }
        }
    }

} // namespace
