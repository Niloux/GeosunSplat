/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <gtest/gtest.h>

#include "core/camera.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "mesh/cuda/adaptive_sampler.hpp"
#include "mesh/cuda/view_project.cuh"
#include "mesh/mesh_input.hpp"
#include "mesh/mesh_settings.hpp"

#include <cuda_runtime.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numbers>
#include <vector>

namespace {

    namespace core = geosun::splat::core;
    namespace mesh = geosun::splat::mesh;

    bool has_cuda_device() {
        int count = 0;
        return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    }

    core::Camera make_fisheye_rs_camera(
        const int width,
        const int height,
        const float fx,
        const float fy,
        const float cx,
        const float cy,
        const std::vector<float>& radial_k,
        const std::optional<core::RollingShutterMotion>& motion = std::nullopt) {
        const core::Tensor R = core::Tensor::eye(3, core::Device::CPU);
        const core::Tensor T = core::Tensor::zeros({3}, core::Device::CPU);
        const core::Tensor radial = core::Tensor::from_vector(
            radial_k, {radial_k.size()}, core::Device::CPU);
        core::Camera cam(
            R, T, fx, fy, cx, cy,
            radial, core::Tensor{}, core::CameraModelType::FISHEYE,
            "rs_fisheye", std::filesystem::path{}, std::filesystem::path{},
            width, height, 300, 0);
        if (motion) {
            cam.set_rolling_shutter(*motion);
        }
        return cam;
    }

    core::SplatData make_synthetic_splat(
        const std::vector<float>& means,
        const std::vector<float>& log_scales,
        const std::vector<float>& quats,
        const std::vector<float>& opacity_logits) {
        const size_t n = opacity_logits.size();
        const std::vector<float> sh0(n * 3, 0.0f);
        return core::SplatData(
            0,
            core::Tensor::from_vector(means, {n, 3}, core::Device::CUDA),
            core::Tensor::from_vector(sh0, {n, 1, 3}, core::Device::CUDA),
            core::Tensor::empty({n, 0, 3}, core::Device::CUDA),
            core::Tensor::from_vector(log_scales, {n, 3}, core::Device::CUDA),
            core::Tensor::from_vector(quats, {n, 4}, core::Device::CUDA),
            core::Tensor::from_vector(opacity_logits, {n, 1}, core::Device::CUDA),
            1.0f);
    }

    TEST(ViewProjectTest, RollingShutterRangeMatchesFromWorldRay) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }

        constexpr int kW = 1200;
        constexpr int kH = 1000;
        constexpr float kReadoutS = 0.030f; // 30 ms
        core::RollingShutterMotion motion;
        motion.readout_rows = true;
        // Angular velocity 1.5 rad/s * 0.030 s = 0.045 rad across readout;
        // Linear velocity 10 m/s * 0.030 s = 0.30 m across readout (±0.15 m from mid pose).
        motion.rotation = {0.0f, 1.5f * kReadoutS, 0.0f};
        motion.displacement = {10.0f * kReadoutS, 0.0f, 0.0f};

        const core::Camera cam = make_fisheye_rs_camera(
            kW, kH, 420.0f, 420.0f, 600.0f, 500.0f,
            {-0.04f, 0.01f, -0.002f, 0.0005f}, motion);
        const mesh::MeshCameraView view = mesh::make_mesh_camera_view(cam, kW, kH);
        EXPECT_TRUE(view.has_rolling_shutter);
        EXPECT_EQ(view.shutter_type, mesh::MeshShutterType::RollingTopToBottom);

        const std::array<glm::fvec2, 6> pixels = {{
            {600.5f, 10.5f},
            {420.5f, 10.5f},
            {600.5f, 500.5f},
            {780.5f, 500.5f},
            {600.5f, 989.5f},
            {420.5f, 989.5f},
        }};
        const std::array<float, 3> depths = {2.0f, 5.0f, 15.0f};

        std::vector<glm::fvec2> ray_pixels;
        std::vector<float> ray_depths;
        for (const auto& px : pixels) {
            for (const float d : depths) {
                ray_pixels.push_back(px);
                ray_depths.push_back(d);
            }
        }

        const auto rays = mesh::cuda::unproject_world_rays_for_test(view, ray_pixels);
        ASSERT_EQ(rays.size(), ray_pixels.size());

        std::vector<glm::fvec3> world_pts;
        world_pts.reserve(rays.size());
        for (size_t i = 0; i < rays.size(); ++i) {
            ASSERT_TRUE(rays[i].valid) << "ray " << i;
            world_pts.push_back(rays[i].origin + ray_depths[i] * rays[i].dir);
        }

        const auto projected = mesh::cuda::project_world_points_for_test(view, world_pts);
        ASSERT_EQ(projected.size(), world_pts.size());

        for (size_t i = 0; i < projected.size(); ++i) {
            EXPECT_TRUE(projected[i].valid) << "sample " << i;
            EXPECT_NEAR(projected[i].u, ray_pixels[i].x, 1e-2f) << "sample " << i;
            EXPECT_NEAR(projected[i].v, ray_pixels[i].y, 1e-2f) << "sample " << i;
            EXPECT_NEAR(projected[i].range, ray_depths[i], 1e-4f)
                << "sample " << i << " (u=" << ray_pixels[i].x << ", v=" << ray_pixels[i].y
                << ", d=" << ray_depths[i] << ")";
        }
    }

    TEST(ViewProjectTest, FisheyeJacobianMatchesFiniteDiff) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }

        constexpr int kW = 1600;
        constexpr int kH = 1600;
        constexpr float kRange = 5.0f;
        const core::Camera cam = make_fisheye_rs_camera(
            kW, kH, 480.0f, 450.0f, 800.0f, 800.0f,
            {-0.05f, 0.015f, -0.003f, 0.0005f});
        const mesh::MeshCameraView view = mesh::make_mesh_camera_view(cam, kW, kH);

        const std::array<float, 3> angles_deg = {0.0f, 40.0f, 75.0f};
        const float azimuth = 0.6f;
        constexpr float kStep = 5e-3f;

        std::vector<glm::fvec3> query_pts;
        std::vector<std::array<glm::fvec3, 2>> bases;
        for (const float deg : angles_deg) {
            const float theta = deg * (std::numbers::pi_v<float> / 180.0f);
            const glm::fvec3 dir(
                std::sin(theta) * std::cos(azimuth),
                std::sin(theta) * std::sin(azimuth),
                std::cos(theta));
            const glm::fvec3 p = kRange * dir;
            const glm::fvec3 ref = std::abs(dir.y) < 0.9f
                                       ? glm::fvec3(0.0f, 1.0f, 0.0f)
                                       : glm::fvec3(1.0f, 0.0f, 0.0f);
            const glm::fvec3 e1 = glm::normalize(glm::cross(ref, dir));
            const glm::fvec3 e2 = glm::normalize(glm::cross(dir, e1));
            bases.push_back({e1, e2});
            query_pts.push_back(p);
            query_pts.push_back(p + kStep * e1);
            query_pts.push_back(p - kStep * e1);
            query_pts.push_back(p + kStep * e2);
            query_pts.push_back(p - kStep * e2);
        }

        const auto proj = mesh::cuda::project_world_points_for_test(view, query_pts);
        ASSERT_EQ(proj.size(), query_pts.size());

        for (size_t k = 0; k < angles_deg.size(); ++k) {
            const auto& c = proj[k * 5 + 0];
            const auto& e1p = proj[k * 5 + 1];
            const auto& e1m = proj[k * 5 + 2];
            const auto& e2p = proj[k * 5 + 3];
            const auto& e2m = proj[k * 5 + 4];
            ASSERT_TRUE(c.valid && e1p.valid && e1m.valid && e2p.valid && e2m.valid)
                << "theta=" << angles_deg[k];
            const float du_de1 = (e1p.u - e1m.u) / (2.0f * kStep);
            const float dv_de1 = (e1p.v - e1m.v) / (2.0f * kStep);
            const float du_de2 = (e2p.u - e2m.u) / (2.0f * kStep);
            const float dv_de2 = (e2p.v - e2m.v) / (2.0f * kStep);
            const float det = std::abs(du_de1 * dv_de2 - dv_de1 * du_de2);
            const float nu_fd = std::sqrt(det);
            ASSERT_GT(nu_fd, 0.0f);
            const float rel_err = std::abs(c.nu - nu_fd) / nu_fd;
            EXPECT_LT(rel_err, 0.02f)
                << "theta=" << angles_deg[k] << " deg, nu_analytic=" << c.nu
                << ", nu_fd=" << nu_fd;
        }
    }

    TEST(AdaptiveSamplerTest, FourBandMaskSemantics) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }

        constexpr int kW = 16;
        constexpr int kH = 16;
        constexpr int kNpix = kW * kH;
        const core::Tensor R = core::Tensor::eye(3, core::Device::CPU);
        const core::Tensor T = core::Tensor::zeros({3}, core::Device::CPU);
        core::Camera cam(
            R, T, 80.0f, 80.0f, 8.0f, 8.0f,
            core::Tensor{}, core::Tensor{}, core::CameraModelType::PINHOLE,
            "mask_pinhole", std::filesystem::path{}, std::filesystem::path{},
            kW, kH, 301, 0);

        // 4-band mask layout (top-left, top-right, bottom-left, bottom-right quadrants):
        //   [0..7, 0..7]   = 255 (Solid Keep)
        //   [0..7, 8..15]  = 192 (Transition Keep)
        //   [8..15, 0..7]  = 128 (Sky)
        //   [8..15, 8..15] = 0   (Ignore)
        std::vector<uint8_t> raw_mask(kNpix, 0);
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                uint8_t val = 0;
                if (y < 8 && x < 8) {
                    val = 255;
                } else if (y < 8 && x >= 8) {
                    val = 192;
                } else if (y >= 8 && x < 8) {
                    val = 128;
                } else {
                    val = 0;
                }
                raw_mask[static_cast<size_t>(y * kW + x)] = val;
            }
        }
        auto raw_mask_t = core::Tensor::empty(
            {static_cast<size_t>(kH), static_cast<size_t>(kW)},
            core::Device::CPU,
            core::DataType::UInt8);
        std::memcpy(raw_mask_t.ptr<uint8_t>(), raw_mask.data(), raw_mask.size());
        cam.set_mask_tensor(std::move(raw_mask_t));

        auto mask_gpu = mesh::cuda::load_classified_mask_gpu(
            cam, kW, kH, core::param::MaskMode::SegmentAndIgnore, false, 0.5f, nullptr);
        ASSERT_TRUE(mask_gpu.is_valid());
        ASSERT_EQ(mask_gpu.shape()[0], static_cast<size_t>(kH));
        ASSERT_EQ(mask_gpu.shape()[1], static_cast<size_t>(kW));
        const auto mask_cpu = mask_gpu.cpu().contiguous();
        const uint8_t* mask_host = mask_cpu.ptr<uint8_t>();
        EXPECT_EQ(mask_host[static_cast<size_t>(3 * kW + 3)], static_cast<uint8_t>(mesh::cuda::MaskPixelClass::Keep));
        EXPECT_EQ(mask_host[static_cast<size_t>(3 * kW + 12)], static_cast<uint8_t>(mesh::cuda::MaskPixelClass::Keep));
        EXPECT_EQ(mask_host[static_cast<size_t>(12 * kW + 3)], static_cast<uint8_t>(mesh::cuda::MaskPixelClass::Sky));
        EXPECT_EQ(mask_host[static_cast<size_t>(12 * kW + 12)], static_cast<uint8_t>(mesh::cuda::MaskPixelClass::Ignore));

        // Uniform BAND image representing an opaque wall at z = 2.0 m:
        // m0 = 1.0, c1 = 250.0, c0 = sqrt(ln 2) - 250 * 2.0 -> occupancy crosses 0.5 at z = 2.0 m.
        // At z = 2.015 m (inside the 1.5 px band B ~ 0.038 m), e = 0.8325 + 3.75 -> o = 1.0,
        // and d = clamp(0.015 / 0.038 - 1, 0, 1) = 0 -> solid = nu > 0.
        const float L_iso = std::sqrt(-std::log(0.5f));
        const float c1_val = 250.0f;
        const float c0_val = L_iso - c1_val * 2.0f;
        std::vector<float> band_host(static_cast<size_t>(3 * kNpix), 0.0f);
        for (int i = 0; i < kNpix; ++i) {
            band_host[static_cast<size_t>(i)] = 1.0f;
            band_host[static_cast<size_t>(kNpix + i)] = c0_val;
            band_host[static_cast<size_t>(2 * kNpix + i)] = c1_val;
        }
        auto band_gpu = core::Tensor::from_vector(
            band_host, {3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, core::Device::CUDA);

        const mesh::MeshCameraView view = mesh::make_mesh_camera_view(cam, kW, kH);
        const float z = 2.015f; // behind z=2.0 m wall and within 1.5 px surface band -> votes solid
        auto world_at = [&](const float u, const float v) {
            return glm::fvec3((u - 8.0f) * z / 80.0f, (v - 8.0f) * z / 80.0f, z);
        };
        const std::vector<glm::fvec3> samples = {
            world_at(3.5f, 3.5f),   // 0: inside Solid Keep (255)
            world_at(12.5f, 3.5f),  // 1: inside Transition Keep (192)
            world_at(3.5f, 12.5f),  // 2: inside Sky (128)
            world_at(12.5f, 12.5f), // 3: inside Ignore (0)
            world_at(3.5f, 8.0f),   // 4: midpoint across Keep (y=7.5) / Sky (y=8.5) edge
        };
        std::vector<float> sample_flat;
        sample_flat.reserve(samples.size() * 3);
        for (const auto& p : samples) {
            sample_flat.push_back(p.x);
            sample_flat.push_back(p.y);
            sample_flat.push_back(p.z);
        }
        auto samples_gpu = core::Tensor::from_vector(
            sample_flat, {samples.size(), 3}, core::Device::CUDA);

        auto carve = core::Tensor::zeros({samples.size()}, core::Device::CUDA, core::DataType::Float32);
        auto weight = core::Tensor::zeros({samples.size()}, core::Device::CUDA, core::DataType::Float32);
        auto vote = core::Tensor::zeros({samples.size()}, core::Device::CUDA, core::DataType::Float32);
        auto solid = core::Tensor::zeros({samples.size()}, core::Device::CUDA, core::DataType::Float32);
        auto closest = core::Tensor::zeros({samples.size()}, core::Device::CUDA, core::DataType::Float32);
        uint16_t* view_count_d = nullptr;
        ASSERT_EQ(cudaMalloc(&view_count_d, samples.size() * sizeof(uint16_t)), cudaSuccess);
        ASSERT_EQ(cudaMemset(view_count_d, 0, samples.size() * sizeof(uint16_t)), cudaSuccess);

        mesh::cuda::AdaptiveSampleParams sp;
        sp.band_pixels = 1.5f;
        sp.iso_level = 0.5f;
        sp.deep_weight = 4.0f;
        sp.clean_threshold = 0.1f;

        mesh::cuda::adaptive_sample_view(
            samples_gpu.ptr<float>(),
            samples.size(),
            view,
            band_gpu.ptr<float>(),
            mask_gpu.ptr<uint8_t>(),
            sp,
            carve.ptr<float>(),
            weight.ptr<float>(),
            vote.ptr<float>(),
            solid.ptr<float>(),
            closest.ptr<float>(),
            view_count_d,
            nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<uint16_t> vc_h(samples.size(), 0u);
        ASSERT_EQ(cudaMemcpy(vc_h.data(), view_count_d, samples.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), cudaSuccess);
        cudaFree(view_count_d);

        const auto carve_h = carve.cpu().to_vector();
        const auto weight_h = weight.cpu().to_vector();
        const auto vote_h = vote.cpu().to_vector();
        const auto solid_h = solid.cpu().to_vector();

        // 255 Solid Keep: votes solid, no carve.
        EXPECT_EQ(vc_h[0], 1u);
        EXPECT_GT(weight_h[0], 0.0f);
        EXPECT_NEAR(vote_h[0] / weight_h[0], 1.0f, 1e-4f);
        EXPECT_GT(solid_h[0], 0.0f);
        EXPECT_NEAR(carve_h[0], 0.0f, 1e-5f);

        // 192 Transition Keep: votes solid, no carve.
        EXPECT_EQ(vc_h[1], 1u);
        EXPECT_GT(weight_h[1], 0.0f);
        EXPECT_NEAR(vote_h[1] / weight_h[1], 1.0f, 1e-4f);
        EXPECT_GT(solid_h[1], 0.0f);
        EXPECT_NEAR(carve_h[1], 0.0f, 1e-5f);

        // 128 Sky: actively increases carve, zero vote, zero solid.
        EXPECT_EQ(vc_h[2], 1u);
        EXPECT_GT(weight_h[2], 0.0f);
        EXPECT_NEAR(vote_h[2], 0.0f, 1e-6f);
        EXPECT_NEAR(solid_h[2], 0.0f, 1e-6f);
        EXPECT_GT(carve_h[2], 10.0f);

        // 0 Ignore: completely abstains.
        EXPECT_EQ(vc_h[3], 0u);
        EXPECT_EQ(weight_h[3], 0.0f);
        EXPECT_EQ(vote_h[3], 0.0f);
        EXPECT_EQ(solid_h[3], 0.0f);
        EXPECT_EQ(carve_h[3], 0.0f);

        // Keep/Sky edge midpoint: sky participates in wsum, so occupancy is ~0.5 (not inflated to 1.0).
        EXPECT_EQ(vc_h[4], 1u);
        EXPECT_GT(weight_h[4], 0.0f);
        EXPECT_LT(vote_h[4] / weight_h[4], 0.75f);
        EXPECT_GT(vote_h[4] / weight_h[4], 0.25f);

        // Verify arbitrary mask dimensions resample via nearest-neighbor (exact discrete classes, no blurring).
        auto resampled_gpu = mesh::cuda::load_classified_mask_gpu(
            cam, 8, 8, core::param::MaskMode::SegmentAndIgnore, false, 0.5f, nullptr);
        ASSERT_TRUE(resampled_gpu.is_valid());
        const auto resampled_cpu = resampled_gpu.cpu().contiguous();
        const uint8_t* rh = resampled_cpu.ptr<uint8_t>();
        EXPECT_EQ(rh[1 * 8 + 1], static_cast<uint8_t>(mesh::cuda::MaskPixelClass::Keep));
        EXPECT_EQ(rh[1 * 8 + 6], static_cast<uint8_t>(mesh::cuda::MaskPixelClass::Keep));
        EXPECT_EQ(rh[6 * 8 + 1], static_cast<uint8_t>(mesh::cuda::MaskPixelClass::Sky));
        EXPECT_EQ(rh[6 * 8 + 6], static_cast<uint8_t>(mesh::cuda::MaskPixelClass::Ignore));
    }

    TEST(MeshInputTest, FilterDropsSkyboxAndOutOfCropbox) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }

        const float nan = std::numeric_limits<float>::quiet_NaN();
        // Box centered at (0, 0, 0), half-extents (6, 2, 4), rotated +35 deg yaw around Z.
        // Local point (5, 0, 0) rotated +35 deg yaw -> world (4.0958, 2.8679, 0) -> INSIDE.
        // Unrotated world point (0, 1.9, 0) maps to local (1.0898, 1.5564, 0) -> INSIDE.
        // Unrotated world point (5.0, 0.0, 0.0) maps to local (4.0958, -2.8679, 0) -> |y| = 2.87 > 2.0 -> OUTSIDE rotated box (even though inside AABB!).
        const std::vector<float> means = {
            // 0: valid in-box at origin
            0.0f, 0.0f, 0.0f,
            // 1: valid in-box along rotated +X axis
            4.0958f, 2.8679f, 0.0f,
            // 2: inside axis-aligned box [-6,6]x[-2,2]x[-4,4] but OUTSIDE yaw-35-rotated box
            5.0f, 0.0f, 0.0f,
            // 3: skybox_shell Gaussian at 500 m
            500.0f, 0.0f, 0.0f,
            // 4: NaN mean
            nan, 0.0f, 0.0f,
            // 5: low opacity (<= 1/255)
            0.5f, 0.0f, 0.0f,
        };
        const std::vector<float> log_scales = {
            -2.0f, -2.0f, -2.0f,
            -2.0f, -2.0f, -2.0f,
            -2.0f, -2.0f, -2.0f,
            3.0f, 3.0f, -1.0f,
            -2.0f, -2.0f, -2.0f,
            -2.0f, -2.0f, -2.0f,
        };
        const std::vector<float> quats = {
            1.0f, 0.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f, 0.0f,
        };
        // sigmoid(-6.0) = 0.00247 <= 1/255 (0.00392)
        const std::vector<float> opacity_logits = {
            3.0f,
            3.0f,
            3.0f,
            2.2f,
            3.0f,
            -6.0f,
        };
        auto splats = make_synthetic_splat(means, log_scales, quats, opacity_logits);

        mesh::MeshInputScene scene;
        scene.roi_cropbox = std::array<float, 6>{-6.0f, -2.0f, -4.0f, 6.0f, 2.0f, 4.0f};
        scene.roi_cropbox_rotation = std::array<float, 3>{0.0f, 0.0f, 35.0f};

        const core::Tensor R = core::Tensor::eye(3, core::Device::CPU);
        const core::Tensor T = core::Tensor::zeros({3}, core::Device::CPU);
        scene.cameras.push_back(std::make_shared<core::Camera>(
            R, T, 60.0f, 60.0f, 32.0f, 32.0f,
            core::Tensor{}, core::Tensor{}, core::CameraModelType::PINHOLE,
            "cam0", std::filesystem::path{}, std::filesystem::path{}, 64, 64, 0, 0));

        const auto filtered = mesh::filter_splats_for_mesh(splats, scene, 100.0f);
        ASSERT_TRUE(filtered.has_value()) << filtered.error();
        EXPECT_EQ(filtered->size(), 2u);
        const auto kept_means = filtered->means_raw().cpu().contiguous().to_vector();
        ASSERT_EQ(kept_means.size(), 6u);
        EXPECT_NEAR(kept_means[0], 0.0f, 1e-4f);
        EXPECT_NEAR(kept_means[1], 0.0f, 1e-4f);
        EXPECT_NEAR(kept_means[2], 0.0f, 1e-4f);
        EXPECT_NEAR(kept_means[3], 4.0958f, 1e-3f);
        EXPECT_NEAR(kept_means[4], 2.8679f, 1e-3f);
        EXPECT_NEAR(kept_means[5], 0.0f, 1e-3f);
    }

} // namespace
