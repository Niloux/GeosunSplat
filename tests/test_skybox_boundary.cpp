/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/tensor.hpp"
#include "io/cuda/masked_image_fill.hpp"
#include "training/components/background_sh.hpp"
#include "training/kernels/roi_weight_map.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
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
        auto out_poly = Tensor::empty({static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA, DataType::Float32);

        const glm::mat4 identity(1.0f);
        lfs::training::kernels::launch_roi_weight_map(
            cam.world_view_transform_ptr(), cam.cam_position_ptr(),
            4.0f, 4.0f, 2.0f, 2.0f, W, H,
            identity, glm::vec3(-1.0f, -1.0f, 1.0f), glm::vec3(1.0f, 1.0f, 3.0f),
            false, 0.05f, nullptr,
            depth.ptr<float>(), alpha.ptr<float>(), out_aabb.ptr<float>(),
            nullptr, true, exclude.ptr<uint8_t>());

        const std::array<glm::vec2, 4> poly_verts{
            glm::vec2(-1.0f, -1.0f),
            glm::vec2(1.0f, -1.0f),
            glm::vec2(1.0f, 1.0f),
            glm::vec2(-1.0f, 1.0f)};
        const lfs::training::kernels::RoiPolygon poly{
            .vertices = poly_verts.data(),
            .count = static_cast<int>(poly_verts.size()),
            .half_depth = 4.0f};
        lfs::training::kernels::launch_roi_weight_map(
            cam.world_view_transform_ptr(), cam.cam_position_ptr(),
            4.0f, 4.0f, 2.0f, 2.0f, W, H,
            identity, poly,
            false, 0.05f, nullptr,
            depth.ptr<float>(), alpha.ptr<float>(), out_poly.ptr<float>(),
            nullptr, true, exclude.ptr<uint8_t>());
        cudaDeviceSynchronize();

        const auto aabb_vec = out_aabb.cpu().to_vector();
        const auto poly_vec = out_poly.cpu().to_vector();
        for (size_t i = 0; i < exclude_host.size(); ++i) {
            const float expected = exclude_host[i] ? 0.05f : 1.0f;
            EXPECT_FLOAT_EQ(aabb_vec[i], expected);
            EXPECT_FLOAT_EQ(poly_vec[i], expected);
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

} // namespace
