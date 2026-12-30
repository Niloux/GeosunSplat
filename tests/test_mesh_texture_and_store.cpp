/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <gtest/gtest.h>

#include "core/camera.hpp"
#include "core/image_io.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "io/cache_image_loader.hpp"
#include "io/exporter.hpp"
#include "io/scene_bundle.hpp"
#include "mesh/cuda/adaptive_sampler.hpp"
#include "mesh/cuda/mesh_bake_kernels.hpp"
#include "mesh/cuda/view_project.cuh"
#include "mesh/mesh_input.hpp"
#include "mesh/mesh_settings.hpp"
#include "mesh/texture/page_store.hpp"
#include "mesh/texture/texture_bake.hpp"
#include "mesh/texture/uv_unwrap.hpp"

#include <cuda_runtime.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <turbojpeg.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numbers>
#include <random>
#include <stop_token>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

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
        sp.band_pixels = 4.0f;
        sp.iso_level = 0.5f;
        sp.deep_weight = 0.01f;
        sp.clean_threshold = 0.2f;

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

        // Verify invert=true under SegmentAndIgnore does NOT scramble the 4 bands.
        auto inverted_sai = mesh::cuda::load_classified_mask_gpu(
            cam, kW, kH, core::param::MaskMode::SegmentAndIgnore, true, 0.5f, nullptr);
        ASSERT_TRUE(inverted_sai.is_valid());
        const auto inv_sai_cpu = inverted_sai.cpu().contiguous();
        const uint8_t* ish = inv_sai_cpu.ptr<uint8_t>();
        EXPECT_EQ(ish[3 * kW + 3], static_cast<uint8_t>(mesh::cuda::MaskPixelClass::Keep));
        EXPECT_EQ(ish[3 * kW + 12], static_cast<uint8_t>(mesh::cuda::MaskPixelClass::Keep));
        EXPECT_EQ(ish[12 * kW + 3], static_cast<uint8_t>(mesh::cuda::MaskPixelClass::Sky));
        EXPECT_EQ(ish[12 * kW + 12], static_cast<uint8_t>(mesh::cuda::MaskPixelClass::Ignore));

        // Verify non-default CUDA stream ordering for both MaskMode::None and resized in-memory mask.
        cudaStream_t non_default_stream = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&non_default_stream, cudaStreamNonBlocking), cudaSuccess);
        std::vector<uint8_t> keep_none_h(kNpix, 0);
        std::vector<uint8_t> stream_resized_h(64, 0);
        {
            auto keep_none = mesh::cuda::load_classified_mask_gpu(
                cam, kW, kH, core::param::MaskMode::None, false, 0.5f, non_default_stream);
            auto stream_resized = mesh::cuda::load_classified_mask_gpu(
                cam, 8, 8, core::param::MaskMode::SegmentAndIgnore, false, 0.5f, non_default_stream);
            ASSERT_EQ(cudaMemcpyAsync(
                          keep_none_h.data(), keep_none.ptr<uint8_t>(), kNpix,
                          cudaMemcpyDeviceToHost, non_default_stream),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(
                          stream_resized_h.data(), stream_resized.ptr<uint8_t>(), 64,
                          cudaMemcpyDeviceToHost, non_default_stream),
                      cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(non_default_stream), cudaSuccess);
        }
        core::CudaMemoryPool::instance().release_stream(non_default_stream);
        ASSERT_EQ(cudaStreamDestroy(non_default_stream), cudaSuccess);
        for (const uint8_t v : keep_none_h) {
            EXPECT_EQ(v, static_cast<uint8_t>(mesh::cuda::MaskPixelClass::Keep));
        }
        EXPECT_EQ(stream_resized_h[1 * 8 + 1], static_cast<uint8_t>(mesh::cuda::MaskPixelClass::Keep));
        EXPECT_EQ(stream_resized_h[1 * 8 + 6], static_cast<uint8_t>(mesh::cuda::MaskPixelClass::Keep));
        EXPECT_EQ(stream_resized_h[6 * 8 + 1], static_cast<uint8_t>(mesh::cuda::MaskPixelClass::Sky));
        EXPECT_EQ(stream_resized_h[6 * 8 + 6], static_cast<uint8_t>(mesh::cuda::MaskPixelClass::Ignore));

        // Verify empty-ray (m0 == 0) on Keep pixels ABSTAINS (no false carving near silhouette
        // gaps or fisheye borders) while a boundary midpoint still votes from the valid Keep corner,
        // and verify deep occluded points receive 100x smaller weight (deep_weight = 0.01).
        std::vector<float> empty_band_host(static_cast<size_t>(3 * kNpix), 0.0f);
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                if (x < 8) {
                    const size_t pix = static_cast<size_t>(y * kW + x);
                    empty_band_host[pix] = 1.0f;
                    empty_band_host[static_cast<size_t>(kNpix) + pix] = c0_val;
                    empty_band_host[static_cast<size_t>(2 * kNpix) + pix] = c1_val;
                }
            }
        }
        auto empty_band_gpu = core::Tensor::from_vector(
            empty_band_host, {3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, core::Device::CUDA);
        const float z_deep = 5.0f; // 3.0 m behind the z = 2.0 m occluder wall (>> 2 * band_thick)
        auto world_at_z = [&](const float u, const float v, const float depth) {
            return glm::fvec3((u - 8.0f) * depth / 80.0f, (v - 8.0f) * depth / 80.0f, depth);
        };
        const std::vector<glm::fvec3> empty_samples = {
            world_at(10.5f, 3.5f),          // 0: Keep pixel with m0 == 0 -> MUST abstain
            world_at(8.0f, 3.5f),           // 1: Midpoint between x=7 (m0=1) and x=8 (m0=0) -> valid corner votes
            world_at_z(3.5f, 3.5f, z_deep), // 2: Deep behind z=2.0 m wall -> downweighted by deep_weight=0.01
        };
        std::vector<float> empty_flat;
        for (const auto& p : empty_samples) {
            empty_flat.push_back(p.x);
            empty_flat.push_back(p.y);
            empty_flat.push_back(p.z);
        }
        auto empty_samples_gpu = core::Tensor::from_vector(
            empty_flat, {empty_samples.size(), 3}, core::Device::CUDA);
        auto e_carve = core::Tensor::zeros({empty_samples.size()}, core::Device::CUDA, core::DataType::Float32);
        auto e_weight = core::Tensor::zeros({empty_samples.size()}, core::Device::CUDA, core::DataType::Float32);
        auto e_vote = core::Tensor::zeros({empty_samples.size()}, core::Device::CUDA, core::DataType::Float32);
        auto e_solid = core::Tensor::zeros({empty_samples.size()}, core::Device::CUDA, core::DataType::Float32);
        auto e_closest = core::Tensor::zeros({empty_samples.size()}, core::Device::CUDA, core::DataType::Float32);
        uint16_t* e_vc_d = nullptr;
        ASSERT_EQ(cudaMalloc(&e_vc_d, empty_samples.size() * sizeof(uint16_t)), cudaSuccess);
        ASSERT_EQ(cudaMemset(e_vc_d, 0, empty_samples.size() * sizeof(uint16_t)), cudaSuccess);
        mesh::cuda::adaptive_sample_view(
            empty_samples_gpu.ptr<float>(),
            empty_samples.size(),
            view,
            empty_band_gpu.ptr<float>(),
            mask_gpu.ptr<uint8_t>(),
            sp,
            e_carve.ptr<float>(),
            e_weight.ptr<float>(),
            e_vote.ptr<float>(),
            e_solid.ptr<float>(),
            e_closest.ptr<float>(),
            e_vc_d,
            nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<uint16_t> e_vc_h(empty_samples.size(), 0u);
        ASSERT_EQ(cudaMemcpy(e_vc_h.data(), e_vc_d, empty_samples.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), cudaSuccess);
        cudaFree(e_vc_d);
        const auto e_carve_h = e_carve.cpu().to_vector();
        const auto e_weight_h = e_weight.cpu().to_vector();
        const auto e_vote_h = e_vote.cpu().to_vector();
        const auto e_solid_h = e_solid.cpu().to_vector();
        const auto e_closest_h = e_closest.cpu().to_vector();
        // Keep pixel with m0 == 0 abstains completely.
        EXPECT_EQ(e_vc_h[0], 0u);
        EXPECT_EQ(e_carve_h[0], 0.0f);
        EXPECT_EQ(e_weight_h[0], 0.0f);
        EXPECT_EQ(e_vote_h[0], 0.0f);
        EXPECT_EQ(e_solid_h[0], 0.0f);
        // Boundary midpoint votes from the valid x=7 corner.
        EXPECT_EQ(e_vc_h[1], 1u);
        EXPECT_GT(e_weight_h[1], 0.0f);
        EXPECT_NEAR(e_vote_h[1] / e_weight_h[1], 1.0f, 1e-4f);
        // Deep behind wall: nu ~ 80/5 = 16, weight damped by deep_weight=0.01 -> ~0.16, solid == 0, closest < 0.
        EXPECT_EQ(e_vc_h[2], 1u);
        EXPECT_LT(e_weight_h[2], 0.5f);
        EXPECT_GT(e_weight_h[2], 0.05f);
        EXPECT_NEAR(e_solid_h[2], 0.0f, 1e-6f);
        EXPECT_LT(e_closest_h[2], 0.0f);
    }

    TEST(ViewProjectTest, EquirectangularRoundTripAndOtherModels) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }

        auto verify_round_trip_and_nu = [](
                                            const mesh::MeshCameraView& view,
                                            const std::vector<glm::fvec2>& pixels,
                                            const std::vector<float>& depths,
                                            const char* label) {
            std::vector<glm::fvec2> ray_pixels;
            std::vector<float> ray_depths;
            for (const auto& px : pixels) {
                for (const float d : depths) {
                    ray_pixels.push_back(px);
                    ray_depths.push_back(d);
                }
            }
            const auto rays = mesh::cuda::unproject_world_rays_for_test(view, ray_pixels);
            ASSERT_EQ(rays.size(), ray_pixels.size()) << label;

            std::vector<glm::fvec3> world_pts;
            world_pts.reserve(rays.size());
            for (size_t i = 0; i < rays.size(); ++i) {
                ASSERT_TRUE(rays[i].valid) << label << " ray " << i;
                world_pts.push_back(rays[i].origin + ray_depths[i] * rays[i].dir);
            }
            const auto proj = mesh::cuda::project_world_points_for_test(view, world_pts);
            ASSERT_EQ(proj.size(), world_pts.size()) << label;

            for (size_t i = 0; i < proj.size(); ++i) {
                EXPECT_TRUE(proj[i].valid) << label << " sample " << i;
                EXPECT_NEAR(proj[i].u, ray_pixels[i].x, 1e-2f) << label << " sample " << i;
                EXPECT_NEAR(proj[i].v, ray_pixels[i].y, 1e-2f) << label << " sample " << i;
                const float expected_range =
                    (view.camera_model == core::CameraModelType::PINHOLE)
                        ? world_pts[i].z
                        : ray_depths[i];
                EXPECT_NEAR(proj[i].range, expected_range, 1e-3f) << label << " sample " << i;
            }

            // Verify analytical nu against finite differences along tangent basis at first depth.
            constexpr float kStep = 5e-3f;
            for (size_t k = 0; k < pixels.size(); ++k) {
                const size_t base_i = k * depths.size();
                const glm::fvec3 dir = glm::normalize(rays[base_i].dir);
                const glm::fvec3 p = world_pts[base_i];
                const glm::fvec3 ref = std::abs(dir.y) < 0.9f
                                           ? glm::fvec3(0.0f, 1.0f, 0.0f)
                                           : glm::fvec3(1.0f, 0.0f, 0.0f);
                const glm::fvec3 e1 = glm::normalize(glm::cross(ref, dir));
                const glm::fvec3 e2 = glm::normalize(glm::cross(dir, e1));
                const auto fd = mesh::cuda::project_world_points_for_test(
                    view, {p, p + kStep * e1, p - kStep * e1, p + kStep * e2, p - kStep * e2});
                ASSERT_TRUE(fd[0].valid && fd[1].valid && fd[2].valid && fd[3].valid && fd[4].valid)
                    << label << " fd " << k;
                const float du1 = (fd[1].u - fd[2].u) / (2.0f * kStep);
                const float dv1 = (fd[1].v - fd[2].v) / (2.0f * kStep);
                const float du2 = (fd[3].u - fd[4].u) / (2.0f * kStep);
                const float dv2 = (fd[3].v - fd[4].v) / (2.0f * kStep);
                const float nu_fd = std::sqrt(std::abs(du1 * dv2 - dv1 * du2));
                ASSERT_GT(nu_fd, 0.0f) << label << " fd " << k;
                EXPECT_LT(std::abs(fd[0].nu - nu_fd) / nu_fd, 0.02f)
                    << label << " px=(" << pixels[k].x << "," << pixels[k].y
                    << ") nu=" << fd[0].nu << " nu_fd=" << nu_fd;
            }
        };

        const core::Tensor R = core::Tensor::eye(3, core::Device::CPU);
        const core::Tensor T = core::Tensor::zeros({3}, core::Device::CPU);

        // 1. EQUIRECTANGULAR (also guards K[0]=W, K[4]=H layout in unproject_pixel_ray).
        {
            core::Camera cam(
                R, T, 1024.0f, 512.0f, 0.0f, 0.0f,
                core::Tensor{}, core::Tensor{}, core::CameraModelType::EQUIRECTANGULAR,
                "equirect", std::filesystem::path{}, std::filesystem::path{},
                1024, 512, 310, 0);
            const auto view = mesh::make_mesh_camera_view(cam, 1024, 512);
            verify_round_trip_and_nu(
                view,
                {{512.5f, 256.5f}, {200.5f, 180.5f}, {820.5f, 340.5f}},
                {2.0f, 5.0f, 15.0f},
                "EQUIRECTANGULAR");
        }

        // 2. OPENCV_PINHOLE with radial and tangential distortion.
        {
            const core::Tensor radial = core::Tensor::from_vector(
                {-0.08f, 0.02f, 0.0f, 0.0f, 0.0f, 0.0f}, {6}, core::Device::CPU);
            const core::Tensor tang = core::Tensor::from_vector(
                {0.002f, -0.0015f}, {2}, core::Device::CPU);
            core::Camera cam(
                R, T, 600.0f, 580.0f, 400.0f, 300.0f,
                radial, tang, core::CameraModelType::PINHOLE,
                "opencv_pinhole", std::filesystem::path{}, std::filesystem::path{},
                800, 600, 311, 0);
            const auto view = mesh::make_mesh_camera_view(cam, 800, 600);
            verify_round_trip_and_nu(
                view,
                {{400.5f, 300.5f}, {220.5f, 180.5f}, {610.5f, 440.5f}},
                {2.0f, 5.0f, 15.0f},
                "OPENCV_PINHOLE");
        }

        // 3. THIN_PRISM_FISHEYE with radial + tangential/prism terms.
        {
            const core::Tensor radial = core::Tensor::from_vector(
                {-0.04f, 0.01f, -0.002f, 0.0004f}, {4}, core::Device::CPU);
            const core::Tensor prism = core::Tensor::from_vector(
                {0.003f, -0.002f, 0.0015f, -0.001f}, {4}, core::Device::CPU);
            core::Camera cam(
                R, T, 420.0f, 400.0f, 500.0f, 450.0f,
                radial, prism, core::CameraModelType::THIN_PRISM_FISHEYE,
                "thin_prism_fisheye", std::filesystem::path{}, std::filesystem::path{},
                1000, 900, 312, 0);
            const auto view = mesh::make_mesh_camera_view(cam, 1000, 900);
            verify_round_trip_and_nu(
                view,
                {{500.5f, 450.5f}, {320.5f, 300.5f}, {740.5f, 650.5f}},
                {2.0f, 5.0f, 15.0f},
                "THIN_PRISM_FISHEYE");
        }
    }

    TEST(AdaptiveSamplerTest, StaticLbvhParityAndLargeOffset) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }

        constexpr size_t kNumSplats = 64;
        constexpr size_t kNumQueries = 128;
        const glm::dvec3 kOffset(15000.0, -12000.0, 300.0);

        std::mt19937 rng(20261225u);
        std::uniform_real_distribution<float> pos_dist(-5.0f, 5.0f);
        std::uniform_real_distribution<float> scale_dist(0.15f, 1.2f);
        std::uniform_real_distribution<float> op_dist(0.1f, 0.9f);
        std::uniform_real_distribution<float> q_dist(-1.0f, 1.0f);

        std::vector<float> means(kNumSplats * 3u);
        std::vector<float> scales(kNumSplats * 3u);
        std::vector<float> quats(kNumSplats * 4u);
        std::vector<float> opacities(kNumSplats);

        for (size_t i = 0; i < kNumSplats; ++i) {
            means[i * 3u + 0u] = static_cast<float>(kOffset.x + pos_dist(rng));
            means[i * 3u + 1u] = static_cast<float>(kOffset.y + pos_dist(rng));
            means[i * 3u + 2u] = static_cast<float>(kOffset.z + pos_dist(rng));
            scales[i * 3u + 0u] = scale_dist(rng);
            scales[i * 3u + 1u] = scale_dist(rng);
            scales[i * 3u + 2u] = scale_dist(rng);
            glm::quat q = glm::normalize(glm::quat(q_dist(rng), q_dist(rng), q_dist(rng), q_dist(rng)));
            if (!std::isfinite(q.w)) {
                q = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
            }
            quats[i * 4u + 0u] = q.w;
            quats[i * 4u + 1u] = q.x;
            quats[i * 4u + 2u] = q.y;
            quats[i * 4u + 3u] = q.z;
            opacities[i] = op_dist(rng);
        }

        std::vector<float> queries(kNumQueries * 3u);
        for (size_t i = 0; i < kNumQueries; ++i) {
            if (i < kNumSplats) {
                queries[i * 3u + 0u] = means[i * 3u + 0u] + 0.15f * pos_dist(rng);
                queries[i * 3u + 1u] = means[i * 3u + 1u] + 0.15f * pos_dist(rng);
                queries[i * 3u + 2u] = means[i * 3u + 2u] + 0.15f * pos_dist(rng);
            } else {
                queries[i * 3u + 0u] = static_cast<float>(kOffset.x + pos_dist(rng) * 1.5f);
                queries[i * 3u + 1u] = static_cast<float>(kOffset.y + pos_dist(rng) * 1.5f);
                queries[i * 3u + 2u] = static_cast<float>(kOffset.z + pos_dist(rng) * 1.5f);
            }
        }

        auto means_d = core::Tensor::from_vector(means, {kNumSplats, 3}, core::Device::CUDA);
        auto scales_d = core::Tensor::from_vector(scales, {kNumSplats, 3}, core::Device::CUDA);
        auto quats_d = core::Tensor::from_vector(quats, {kNumSplats, 4}, core::Device::CUDA);
        auto op_d = core::Tensor::from_vector(opacities, {kNumSplats}, core::Device::CUDA);
        auto queries_d = core::Tensor::from_vector(queries, {kNumQueries, 3}, core::Device::CUDA);
        auto out_d = core::Tensor::zeros({kNumQueries}, core::Device::CUDA, core::DataType::Float32);

        mesh::cuda::StaticSplatLbvh lbvh;
        std::string lerr;
        ASSERT_TRUE(lbvh.build(
            means_d.ptr<float>(), scales_d.ptr<float>(), quats_d.ptr<float>(), op_d.ptr<float>(),
            nullptr, kNumSplats, &lerr, nullptr))
            << lerr;
        ASSERT_TRUE(lbvh.eval(queries_d.ptr<float>(), kNumQueries, out_d.ptr<float>(), &lerr, nullptr))
            << lerr;
        const auto got = out_d.cpu().to_vector();

        size_t nonzero_count = 0;
        for (size_t qi = 0; qi < kNumQueries; ++qi) {
            const glm::dvec3 p(
                queries[qi * 3u + 0u],
                queries[qi * 3u + 1u],
                queries[qi * 3u + 2u]);
            double T = 1.0;
            for (size_t g = 0; g < kNumSplats; ++g) {
                const glm::dvec3 m(
                    means[g * 3u + 0u],
                    means[g * 3u + 1u],
                    means[g * 3u + 2u]);
                const glm::dquat q(
                    quats[g * 4u + 0u],
                    quats[g * 4u + 1u],
                    quats[g * 4u + 2u],
                    quats[g * 4u + 3u]);
                const glm::dmat3 R = glm::mat3_cast(glm::normalize(q));
                const glm::dvec3 local = glm::transpose(R) * (p - m);
                const double qx = local.x / scales[g * 3u + 0u];
                const double qy = local.y / scales[g * 3u + 1u];
                const double qz = local.z / scales[g * 3u + 2u];
                const double q2 = qx * qx + qy * qy + qz * qz;
                if (q2 <= 16.0) {
                    const double a = std::clamp(
                        static_cast<double>(opacities[g]) * std::exp(-0.5 * q2), 0.0, 1.0);
                    T *= (1.0 - a);
                }
            }
            const float expected = static_cast<float>(1.0 - T);
            if (expected > 0.05f) {
                ++nonzero_count;
            }
            EXPECT_NEAR(got[qi], expected, 1e-3f) << "query " << qi;
        }
        EXPECT_GT(nonzero_count, 10u);

        // Edge cases: 0 and 1 splat.
        {
            mesh::cuda::StaticSplatLbvh zero_lbvh;
            std::string zerr;
            ASSERT_TRUE(zero_lbvh.build(nullptr, nullptr, nullptr, nullptr, nullptr, 0, &zerr, nullptr)) << zerr;
            ASSERT_TRUE(zero_lbvh.eval(queries_d.ptr<float>(), kNumQueries, out_d.ptr<float>(), &zerr, nullptr)) << zerr;
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            for (const float v : out_d.cpu().to_vector()) {
                EXPECT_EQ(v, 0.0f);
            }
        }
        {
            mesh::cuda::StaticSplatLbvh one_lbvh;
            std::string oerr;
            ASSERT_TRUE(one_lbvh.build(
                means_d.ptr<float>(), scales_d.ptr<float>(), quats_d.ptr<float>(), op_d.ptr<float>(),
                nullptr, 1, &oerr, nullptr))
                << oerr;
            ASSERT_TRUE(one_lbvh.eval(queries_d.ptr<float>(), 1, out_d.ptr<float>(), &oerr, nullptr)) << oerr;
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            EXPECT_GT(out_d.cpu().to_vector()[0], 0.0f);
        }

        // Persistent StaticSplatLbvh: build once, evaluate multiple times with tight per-splat cutoff_q.
        mesh::cuda::StaticSplatLbvh persistent;
        std::string perr;
        ASSERT_TRUE(persistent.build(
            means_d.ptr<float>(), scales_d.ptr<float>(), quats_d.ptr<float>(), op_d.ptr<float>(),
            nullptr, kNumSplats, &perr, nullptr))
            << perr;
        EXPECT_EQ(persistent.size(), kNumSplats);
        auto out_p1 = core::Tensor::zeros({kNumQueries}, core::Device::CUDA, core::DataType::Float32);
        auto out_p2 = core::Tensor::zeros({kNumQueries}, core::Device::CUDA, core::DataType::Float32);
        ASSERT_TRUE(persistent.eval(queries_d.ptr<float>(), kNumQueries, out_p1.ptr<float>(), &perr, nullptr)) << perr;
        ASSERT_TRUE(persistent.eval(queries_d.ptr<float>(), kNumQueries, out_p2.ptr<float>(), &perr, nullptr)) << perr;
        const auto got_p1 = out_p1.cpu().to_vector();
        const auto got_p2 = out_p2.cpu().to_vector();
        for (size_t qi = 0; qi < kNumQueries; ++qi) {
            EXPECT_NEAR(got_p1[qi], got[qi], 1e-5f) << "persistent eval 1 mismatch at " << qi;
            EXPECT_NEAR(got_p2[qi], got[qi], 1e-5f) << "persistent eval 2 mismatch at " << qi;
        }
    }

    TEST(MeshInputTest, DeliveryModeRequiresSceneDatAndUsesNativeResolution) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        namespace fs = std::filesystem;
        namespace io = geosun::splat::io;

        struct TempDirGuard {
            fs::path path;
            ~TempDirGuard() {
                std::error_code ec;
                fs::remove_all(path, ec);
            }
        };
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        TempDirGuard tmp{fs::temp_directory_path() / ("gsplat_mesh_input_test_" + std::to_string(stamp))};
        fs::create_directories(tmp.path / "images");
        fs::create_directories(tmp.path / "sparse" / "0");

        // Save minimal 16x12 RGB PNG.
        constexpr int kImgW = 16;
        constexpr int kImgH = 12;
        const std::vector<uint8_t> img_rgb(kImgW * kImgH * 3, 128u);
        ASSERT_TRUE(core::save_png(tmp.path / "images" / "frame0.png", img_rgb.data(), kImgW, kImgH, 3, 8, 1));

        // Write minimal binary COLMAP dataset (cameras.bin, images.bin, points3D.bin).
        auto write_pod = [](std::ofstream& out, const auto& val) {
            out.write(reinterpret_cast<const char*>(&val), sizeof(val));
        };
        {
            std::ofstream out(tmp.path / "sparse" / "0" / "cameras.bin", std::ios::binary);
            const uint64_t n_cams = 1;
            const uint32_t cam_id = 1;
            const int32_t model_id = 1; // PINHOLE (fx, fy, cx, cy)
            const uint64_t w = kImgW;
            const uint64_t h = kImgH;
            const std::array<double, 4> params = {20.0, 20.0, 8.0, 6.0};
            write_pod(out, n_cams);
            write_pod(out, cam_id);
            write_pod(out, model_id);
            write_pod(out, w);
            write_pod(out, h);
            out.write(reinterpret_cast<const char*>(params.data()), sizeof(params));
        }
        {
            std::ofstream out(tmp.path / "sparse" / "0" / "images.bin", std::ios::binary);
            const uint64_t n_images = 1;
            const uint32_t img_id = 1;
            const std::array<double, 4> qvec = {1.0, 0.0, 0.0, 0.0};
            const std::array<double, 3> tvec = {0.0, 0.0, 0.0};
            const uint32_t cam_id = 1;
            const char name[] = "frame0.png";
            const uint64_t n_pts2d = 0;
            write_pod(out, n_images);
            write_pod(out, img_id);
            out.write(reinterpret_cast<const char*>(qvec.data()), sizeof(qvec));
            out.write(reinterpret_cast<const char*>(tvec.data()), sizeof(tvec));
            write_pod(out, cam_id);
            out.write(name, sizeof(name)); // includes trailing NUL
            write_pod(out, n_pts2d);
        }
        {
            std::ofstream out(tmp.path / "sparse" / "0" / "points3D.bin", std::ios::binary);
            const uint64_t n_pts = 1;
            const uint64_t pt_id = 1;
            const std::array<double, 3> xyz = {0.0, 0.0, 2.0};
            const std::array<uint8_t, 3> rgb = {128, 128, 128};
            const double err = 0.1;
            const uint64_t track_len = 0;
            write_pod(out, n_pts);
            write_pod(out, pt_id);
            out.write(reinterpret_cast<const char*>(xyz.data()), sizeof(xyz));
            out.write(reinterpret_cast<const char*>(rgb.data()), sizeof(rgb));
            write_pod(out, err);
            write_pod(out, track_len);
        }

        // Write minimal 2-splat binary PLY model.
        const fs::path ply_path = tmp.path / "model.ply";
        auto model = make_synthetic_splat(
            {0.0f, 0.0f, 2.0f, 0.5f, 0.0f, 2.5f},
            {-2.0f, -2.0f, -2.0f, -2.0f, -2.0f, -2.0f},
            {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f},
            {3.0f, 3.0f});
        const auto saved = io::save_ply(model, {.output_path = ply_path, .binary = true});
        ASSERT_TRUE(saved.has_value()) << saved.error().message;

        mesh::SplatMeshSettings settings;
        // delivery_mode = true MUST reject a dataset directory lacking scene.dat.
        const auto missing_bundle = mesh::load_mesh_input(ply_path, tmp.path, settings, /*delivery_mode=*/true);
        EXPECT_FALSE(missing_bundle.has_value());
        if (!missing_bundle) {
            EXPECT_NE(missing_bundle.error().find("scene.dat"), std::string::npos)
                << "error was: " << missing_bundle.error();
        }

        // delivery_mode = false succeeds without scene.dat and preserves native resolution (resize_factor=1).
        const auto desktop_loaded = mesh::load_mesh_input(ply_path, tmp.path, settings, /*delivery_mode=*/false);
        ASSERT_TRUE(desktop_loaded.has_value()) << desktop_loaded.error();
        ASSERT_NE(desktop_loaded->model, nullptr);
        EXPECT_EQ(desktop_loaded->model->size(), 2u);
        ASSERT_EQ(desktop_loaded->cameras.size(), 1u);
        EXPECT_EQ(desktop_loaded->cameras[0]->image_width(), kImgW);
        EXPECT_EQ(desktop_loaded->cameras[0]->image_height(), kImgH);
        EXPECT_EQ(desktop_loaded->scene_bundle, nullptr);

        // Add scene.dat with ROI cropbox and confirm delivery_mode = true succeeds and reads it.
        io::SceneBundle bundle;
        bundle.flags = io::SceneBundle::kFlagHasCropbox;
        bundle.registered_images = 1;
        bundle.selected_images = 1;
        bundle.cropbox = {-10.0, -10.0, -10.0, 10.0, 10.0, 10.0};
        const auto wrote_bundle = io::write_scene_bundle(tmp.path / "scene.dat", bundle);
        ASSERT_TRUE(wrote_bundle.has_value()) << wrote_bundle.error();

        const auto delivery_loaded = mesh::load_mesh_input(ply_path, tmp.path, settings, /*delivery_mode=*/true);
        ASSERT_TRUE(delivery_loaded.has_value()) << delivery_loaded.error();
        ASSERT_TRUE(delivery_loaded->roi_cropbox.has_value());
        EXPECT_EQ(delivery_loaded->cameras[0]->image_width(), kImgW);
        EXPECT_EQ(delivery_loaded->cameras[0]->image_height(), kImgH);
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

    struct UnicodeTempDirGuard {
        std::filesystem::path path;
        ~UnicodeTempDirGuard() {
            std::error_code ec;
            core::native_fs::remove_all(path, ec);
        }
    };

    std::filesystem::path make_unicode_temp_dir(const char* prefix) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const std::string name = std::string(prefix) + "_页缓存_" + std::to_string(stamp);
        const std::filesystem::path dir = core::native_fs::temp_directory_path() / core::utf8_to_path(name);
        std::error_code ec;
        core::native_fs::create_directories(dir, ec);
        return dir;
    }

    std::vector<uint8_t> decode_jpeg_rgb(const std::vector<uint8_t>& jpeg, int& out_w, int& out_h) {
        tjhandle dec = tjInitDecompress();
        EXPECT_NE(dec, nullptr);
        if (!dec) {
            return {};
        }
        int subsamp = 0;
        int colorspace = 0;
        int rc = tjDecompressHeader3(
            dec, jpeg.data(), static_cast<unsigned long>(jpeg.size()),
            &out_w, &out_h, &subsamp, &colorspace);
        EXPECT_EQ(rc, 0) << tjGetErrorStr2(dec);
        if (rc != 0 || out_w <= 0 || out_h <= 0) {
            tjDestroy(dec);
            return {};
        }
        std::vector<uint8_t> rgb(static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * 3u, 0u);
        rc = tjDecompress2(
            dec, jpeg.data(), static_cast<unsigned long>(jpeg.size()),
            rgb.data(), out_w, out_w * 3, out_h, TJPF_RGB, TJFLAG_ACCURATEDCT);
        EXPECT_EQ(rc, 0) << tjGetErrorStr2(dec);
        tjDestroy(dec);
        return rgb;
    }

    std::vector<uint8_t> make_test_pattern_rgb(const int w, const int h, const size_t page_id) {
        std::vector<uint8_t> rgb(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u, 0u);
        const int r_base = static_cast<int>((page_id * 13u) % 128u);
        const int g_base = static_cast<int>((page_id * 23u) % 128u);
        const int b_base = static_cast<int>((page_id * 37u) % 128u);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
                rgb[idx + 0u] = static_cast<uint8_t>(std::clamp(r_base + x * 2, 0, 255));
                rgb[idx + 1u] = static_cast<uint8_t>(std::clamp(g_base + y * 2, 0, 255));
                rgb[idx + 2u] = static_cast<uint8_t>(std::clamp(b_base + x + y, 0, 255));
            }
        }
        return rgb;
    }

    size_t count_dir_entries(const std::filesystem::path& dir) {
        size_t count = 0;
        std::error_code ec;
        for (const auto& entry : core::native_fs::directory_iterator(dir, ec)) {
            (void)entry;
            ++count;
        }
        EXPECT_FALSE(ec) << ec.message();
        return count;
    }

    TEST(PageStoreTest, ConcurrentWriteReadBoundsAndZeroLeak) {
        UnicodeTempDirGuard tmp{make_unicode_temp_dir("gsplat_pagestore")};
        ASSERT_TRUE(core::native_fs::is_directory(tmp.path));

        constexpr size_t kPages = 16;
        constexpr size_t kThreads = 8;
        constexpr int kW = 64;
        constexpr int kH = 64;

        std::vector<std::vector<uint8_t>> expected_rgb(kPages);
        for (size_t p = 0; p < kPages; ++p) {
            expected_rgb[p] = make_test_pattern_rgb(kW, kH, p);
        }

        std::filesystem::path scratch_file_path;
        {
            auto created = mesh::PageStore::create(tmp.path, kPages, 1024u * 1024u);
            ASSERT_TRUE(created.has_value()) << created.error();
            auto store = std::move(*created);
            EXPECT_EQ(store->page_count(), kPages);
            EXPECT_EQ(store->total_bytes(), 0u);
            scratch_file_path = store->scratch_path();
            EXPECT_FALSE(scratch_file_path.empty());
            EXPECT_TRUE(core::native_fs::exists(scratch_file_path));
            EXPECT_EQ(count_dir_entries(tmp.path), 1u);

            // Unwritten valid page must fail explicitly.
            EXPECT_FALSE(store->read_jpeg(0).has_value());

            std::atomic<bool> write_failed{false};
            std::vector<std::thread> workers;
            workers.reserve(kThreads);
            for (size_t t = 0; t < kThreads; ++t) {
                workers.emplace_back([&, t]() {
                    for (size_t p = t; p < kPages; p += kThreads) {
                        const auto res = store->write_rgb_encode_jpeg(
                            p, expected_rgb[p].data(), kW, kH, 95);
                        if (!res.has_value()) {
                            write_failed.store(true);
                        }
                        (void)store->page_count();
                        (void)store->total_bytes();
                    }
                });
            }
            for (auto& w : workers) {
                w.join();
            }
            ASSERT_FALSE(write_failed.load());
            EXPECT_GT(store->total_bytes(), 0u);

            for (size_t p = 0; p < kPages; ++p) {
                const auto jpeg = store->read_jpeg(p);
                ASSERT_TRUE(jpeg.has_value()) << "page " << p << ": " << jpeg.error();
                ASSERT_GE(jpeg->size(), 4u);
                EXPECT_EQ((*jpeg)[0], 0xFFu);
                EXPECT_EQ((*jpeg)[1], 0xD8u);
                EXPECT_EQ((*jpeg)[jpeg->size() - 2u], 0xFFu);
                EXPECT_EQ((*jpeg)[jpeg->size() - 1u], 0xD9u);

                int dw = 0;
                int dh = 0;
                const auto decoded = decode_jpeg_rgb(*jpeg, dw, dh);
                ASSERT_EQ(dw, kW);
                ASSERT_EQ(dh, kH);
                ASSERT_EQ(decoded.size(), expected_rgb[p].size());
                double abs_err_sum = 0.0;
                int max_err = 0;
                for (size_t i = 0; i < decoded.size(); ++i) {
                    const int err = std::abs(static_cast<int>(decoded[i]) - static_cast<int>(expected_rgb[p][i]));
                    abs_err_sum += static_cast<double>(err);
                    max_err = std::max(max_err, err);
                }
                EXPECT_LT(abs_err_sum / static_cast<double>(decoded.size()), 2.0) << "page " << p;
                EXPECT_LE(max_err, 12) << "page " << p;
            }

            // Out-of-bounds read/write must return errors rather than UB.
            EXPECT_FALSE(store->read_jpeg(999).has_value());
            const std::array<uint8_t, 4> dummy = {0xFFu, 0xD8u, 0xFFu, 0xD9u};
            EXPECT_FALSE(store->write_jpeg(999, dummy).has_value());

            // Explicit release closes handle and deletes backing file immediately.
            store->release();
            EXPECT_FALSE(core::native_fs::exists(scratch_file_path));
            EXPECT_FALSE(store->read_jpeg(0).has_value());
            EXPECT_EQ(store->page_count(), 0u);
            EXPECT_EQ(store->total_bytes(), 0u);
        }

        // Zero scratch files remain after destruction without any DeleteFileW call.
        EXPECT_EQ(count_dir_entries(tmp.path), 0u);

#ifdef _WIN32
        // Directly confirm Win32 FILE_FLAG_DELETE_ON_CLOSE deletes on CloseHandle alone.
        const std::filesystem::path raw_path = tmp.path / L"delete_on_close_check.bin";
        const std::filesystem::path native_raw = core::native_fs::native_path(raw_path);
        HANDLE h = CreateFileW(
            native_raw.c_str(),
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ,
            nullptr,
            CREATE_NEW,
            FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE,
            nullptr);
        ASSERT_NE(h, INVALID_HANDLE_VALUE);
        DWORD written = 0;
        const char payload[] = "zero-leak";
        ASSERT_TRUE(WriteFile(h, payload, sizeof(payload), &written, nullptr));
        ASSERT_TRUE(core::native_fs::exists(raw_path));
        ASSERT_TRUE(CloseHandle(h));
        EXPECT_FALSE(core::native_fs::exists(raw_path));
        EXPECT_EQ(count_dir_entries(tmp.path), 0u);
#endif
    }

    TEST(PageStoreTest, DiskSpacePreflightRejectsOversized) {
        UnicodeTempDirGuard tmp{make_unicode_temp_dir("gsplat_pagestore_oom")};
        ASSERT_TRUE(core::native_fs::is_directory(tmp.path));

        const auto res = mesh::PageStore::create(
            tmp.path, 4, std::numeric_limits<std::uint64_t>::max() / 4u);
        ASSERT_FALSE(res.has_value());
        std::string lower_err = res.error();
        std::transform(lower_err.begin(), lower_err.end(), lower_err.begin(),
                       [](const unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
        EXPECT_NE(lower_err.find("space"), std::string::npos) << "error was: " << res.error();
        EXPECT_EQ(count_dir_entries(tmp.path), 0u);
    }

    mesh::TriangleMesh make_unit_cube_mesh() {
        mesh::TriangleMesh m;
        m.vertices = {
            {0.0f, 0.0f, 0.0f}, // 0
            {1.0f, 0.0f, 0.0f}, // 1
            {1.0f, 1.0f, 0.0f}, // 2
            {0.0f, 1.0f, 0.0f}, // 3
            {0.0f, 0.0f, 1.0f}, // 4
            {1.0f, 0.0f, 1.0f}, // 5
            {1.0f, 1.0f, 1.0f}, // 6
            {0.0f, 1.0f, 1.0f}, // 7
        };
        m.normals.reserve(m.vertices.size());
        m.colors.reserve(m.vertices.size());
        for (size_t i = 0; i < m.vertices.size(); ++i) {
            m.normals.push_back(glm::normalize(m.vertices[i] - glm::vec3(0.5f)));
            m.colors.push_back(glm::u8vec3(
                static_cast<uint8_t>(20 + i * 25),
                static_cast<uint8_t>(200 - i * 15),
                static_cast<uint8_t>(100 + i * 10)));
        }
        m.faces = {
            // -Z
            {0, 2, 1}, {0, 3, 2},
            // +Z
            {4, 5, 6}, {4, 6, 7},
            // -Y
            {0, 1, 5}, {0, 5, 4},
            // +Y
            {2, 3, 7}, {2, 7, 6},
            // -X
            {0, 4, 7}, {0, 7, 3},
            // +X
            {1, 2, 6}, {1, 6, 5},
        };
        return m;
    }

    TEST(UvUnwrapTest, DropsNaNAndDegenerateFacesCleanly) {
        mesh::TriangleMesh cube = make_unit_cube_mesh();
        const float nan = std::numeric_limits<float>::quiet_NaN();

        // Add 2 NaN-vertex faces (vertices 8, 9, 10).
        const uint32_t nan_v0 = static_cast<uint32_t>(cube.vertices.size());
        cube.vertices.push_back({nan, 0.0f, 0.0f});
        cube.vertices.push_back({0.0f, nan, 0.0f});
        cube.vertices.push_back({1.0f, 0.0f, 0.0f});
        for (int k = 0; k < 3; ++k) {
            cube.normals.push_back({0.0f, 0.0f, 1.0f});
            cube.colors.push_back({255, 0, 0});
        }
        cube.faces.push_back({nan_v0, nan_v0 + 2u, 1u});
        cube.faces.push_back({nan_v0 + 1u, 2u, 3u});

        // Add 2 zero-area faces: one collinear and one with repeated vertex index.
        const uint32_t col_v0 = static_cast<uint32_t>(cube.vertices.size());
        cube.vertices.push_back({2.0f, 0.0f, 0.0f});
        cube.vertices.push_back({3.0f, 0.0f, 0.0f});
        cube.vertices.push_back({4.0f, 0.0f, 0.0f});
        for (int k = 0; k < 3; ++k) {
            cube.normals.push_back({0.0f, 1.0f, 0.0f});
            cube.colors.push_back({0, 255, 0});
        }
        cube.faces.push_back({col_v0, col_v0 + 1u, col_v0 + 2u});
        cube.faces.push_back({0u, 0u, 1u});

        const auto res = mesh::unwrap_mesh_uvs(cube, 0.05f, 256, 8);
        ASSERT_TRUE(res.has_value()) << res.error();
        EXPECT_EQ(res->dropped_degenerate_faces, 4u);
        EXPECT_EQ(res->mesh.faces.size(), 12u);
        EXPECT_EQ(res->mesh.face_page.size(), 12u);
        EXPECT_EQ(res->mesh.uvs.size(), res->mesh.vertices.size());
        EXPECT_EQ(res->mesh.normals.size(), res->mesh.vertices.size());
        EXPECT_EQ(res->mesh.colors.size(), res->mesh.vertices.size());
        ASSERT_FALSE(res->page_sizes.empty());
        for (const int sz : res->page_sizes) {
            EXPECT_GT(sz, 0);
            EXPECT_LE(sz, 256);
        }
        for (const auto& uv : res->mesh.uvs) {
            EXPECT_TRUE(std::isfinite(uv.x) && std::isfinite(uv.y));
            EXPECT_GE(uv.x, 0.0f);
            EXPECT_LE(uv.x, 1.0f);
            EXPECT_GE(uv.y, 0.0f);
            EXPECT_LE(uv.y, 1.0f);
        }
        for (const int32_t page : res->mesh.face_page) {
            EXPECT_GE(page, 0);
            EXPECT_LT(page, static_cast<int32_t>(res->page_sizes.size()));
        }
        for (const auto& v : res->mesh.vertices) {
            EXPECT_TRUE(std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z));
        }

        // Batch helper runs cleanly across independent meshes, reports Unwrapping progress, and honors cancellation.
        const mesh::TriangleMesh cube_b = make_unit_cube_mesh();
        const std::array<mesh::UnwrapBatchItem, 2> items = {{
            {.mesh = &cube_b, .texel_size = 0.05f, .max_page_size = 256, .padding = 8},
            {.mesh = &cube_b, .texel_size = 0.05f, .max_page_size = 256, .padding = 8},
        }};
        std::vector<mesh::MeshProgressEvent> events;
        const auto batch_ok = mesh::unwrap_mesh_batch(
            items, {}, [&](const mesh::MeshProgressEvent& ev) { events.push_back(ev); });
        ASSERT_TRUE(batch_ok.has_value()) << batch_ok.error();
        ASSERT_EQ(batch_ok->size(), 2u);
        EXPECT_TRUE((*batch_ok)[0].has_value());
        EXPECT_TRUE((*batch_ok)[1].has_value());
        ASSERT_GE(events.size(), 3u);
        for (const auto& ev : events) {
            EXPECT_EQ(ev.stage, mesh::MeshStage::Unwrapping);
        }
        EXPECT_FLOAT_EQ(events.front().percent, 0.0f);
        EXPECT_FLOAT_EQ(events.back().percent, 100.0f);

        std::stop_source cancel_src;
        cancel_src.request_stop();
        const auto cancelled = mesh::unwrap_mesh_uvs(cube_b, 0.05f, 256, 8, cancel_src.get_token());
        EXPECT_FALSE(cancelled.has_value());
    }

    TEST(UvUnwrapTest, PlanarClusterGuaranteesZeroOverlapPositiveWindingAndPageShrink) {
        // Build a closed curved torus + a double-layered overhang spiral ribbon facing +Z so both
        // curved normal clustering and 2D self-overlap rejection are strictly exercised.
        mesh::TriangleMesh combined;
        constexpr int kMajor = 24;
        constexpr int kMinor = 16;
        constexpr float kR = 1.2f;
        constexpr float kr = 0.35f;
        for (int i = 0; i < kMajor; ++i) {
            const float phi = (2.0f * std::numbers::pi_v<float> * static_cast<float>(i)) / static_cast<float>(kMajor);
            for (int j = 0; j < kMinor; ++j) {
                const float theta = (2.0f * std::numbers::pi_v<float> * static_cast<float>(j)) / static_cast<float>(kMinor);
                const float ring = kR + kr * std::cos(theta);
                combined.vertices.emplace_back(ring * std::cos(phi), ring * std::sin(phi), kr * std::sin(theta));
                combined.normals.emplace_back(std::cos(theta) * std::cos(phi), std::cos(theta) * std::sin(phi), std::sin(theta));
                combined.colors.emplace_back(200, 180, 160);
            }
        }
        for (int i = 0; i < kMajor; ++i) {
            const int ni = (i + 1) % kMajor;
            for (int j = 0; j < kMinor; ++j) {
                const int nj = (j + 1) % kMinor;
                const uint32_t v00 = static_cast<uint32_t>(i * kMinor + j);
                const uint32_t v10 = static_cast<uint32_t>(ni * kMinor + j);
                const uint32_t v11 = static_cast<uint32_t>(ni * kMinor + nj);
                const uint32_t v01 = static_cast<uint32_t>(i * kMinor + nj);
                combined.faces.emplace_back(v00, v10, v11);
                combined.faces.emplace_back(v00, v11, v01);
            }
        }

        // Add a 1.5-turn helicoid ramp whose faces all have normal ~ +Z but overlap in XY projection.
        const uint32_t helicoid_base = static_cast<uint32_t>(combined.vertices.size());
        constexpr int kSteps = 36;
        for (int s = 0; s <= kSteps; ++s) {
            const float t = static_cast<float>(s) / static_cast<float>(kSteps);
            const float ang = 3.0f * std::numbers::pi_v<float> * t; // 1.5 full turns
            const float z = 1.5f + 0.6f * t;
            const float c = std::cos(ang);
            const float sn = std::sin(ang);
            combined.vertices.emplace_back(0.25f * c, 0.25f * sn, z);
            combined.vertices.emplace_back(0.75f * c, 0.75f * sn, z);
            combined.normals.emplace_back(0.0f, 0.0f, 1.0f);
            combined.normals.emplace_back(0.0f, 0.0f, 1.0f);
            combined.colors.emplace_back(120, 220, 140);
            combined.colors.emplace_back(120, 220, 140);
        }
        for (int s = 0; s < kSteps; ++s) {
            const uint32_t a0 = helicoid_base + static_cast<uint32_t>(s * 2);
            const uint32_t a1 = a0 + 1u;
            const uint32_t b0 = a0 + 2u;
            const uint32_t b1 = a0 + 3u;
            combined.faces.emplace_back(a0, a1, b1);
            combined.faces.emplace_back(a0, b1, b0);
        }

        constexpr int kPadding = 8;
        constexpr int kMaxPage = 2048;
        const auto res = mesh::unwrap_mesh_uvs(combined, 0.02f, kMaxPage, kPadding);
        ASSERT_TRUE(res.has_value()) << res.error();
        EXPECT_EQ(res->dropped_degenerate_faces, 0u);
        EXPECT_EQ(res->mesh.faces.size(), combined.faces.size());
        ASSERT_FALSE(res->page_sizes.empty());

        // Small surface area (~15 m^2 at 0.02 m/px -> ~38k texels) should shrink well below 2048 px.
        EXPECT_LE(res->page_sizes.front(), 1024);

        // Verify positive 2D UV winding, strict border padding, and ZERO pixel overlap across all pages.
        std::vector<std::vector<int32_t>> page_owner;
        page_owner.reserve(res->page_sizes.size());
        for (const int sz : res->page_sizes) {
            ASSERT_GT(sz, 2 * kPadding);
            ASSERT_LE(sz, kMaxPage);
            page_owner.emplace_back(static_cast<size_t>(sz) * static_cast<size_t>(sz), -1);
        }

        const auto& um = res->mesh;
        for (size_t fi = 0; fi < um.faces.size(); ++fi) {
            const int32_t p = um.face_page[fi];
            ASSERT_GE(p, 0);
            ASSERT_LT(p, static_cast<int32_t>(res->page_sizes.size()));
            const int side = res->page_sizes[static_cast<size_t>(p)];
            const glm::uvec3 f = um.faces[fi];
            const glm::dvec2 uv0 = glm::dvec2(um.uvs[f.x]) * static_cast<double>(side);
            const glm::dvec2 uv1 = glm::dvec2(um.uvs[f.y]) * static_cast<double>(side);
            const glm::dvec2 uv2 = glm::dvec2(um.uvs[f.z]) * static_cast<double>(side);

            // Strict positive 2D orientation (no flipped or zero-area UV triangles).
            const double area2 = (uv1.x - uv0.x) * (uv2.y - uv0.y) - (uv2.x - uv0.x) * (uv1.y - uv0.y);
            EXPECT_GT(area2, 1e-6) << "face " << fi;

            // Strict border margin >= padding on all 4 page edges.
            for (const glm::dvec2& pt : {uv0, uv1, uv2}) {
                EXPECT_GE(pt.x, static_cast<double>(kPadding) + 0.25) << "face " << fi;
                EXPECT_LE(pt.x, static_cast<double>(side - kPadding) - 0.25) << "face " << fi;
                EXPECT_GE(pt.y, static_cast<double>(kPadding) + 0.25) << "face " << fi;
                EXPECT_LE(pt.y, static_cast<double>(side - kPadding) - 0.25) << "face " << fi;
            }

            // Verify interior pixel centers never collide between distinct triangles.
            const int min_x = std::clamp(static_cast<int>(std::floor(std::min({uv0.x, uv1.x, uv2.x}))), 0, side - 1);
            const int max_x = std::clamp(static_cast<int>(std::ceil(std::max({uv0.x, uv1.x, uv2.x}))), 0, side - 1);
            const int min_y = std::clamp(static_cast<int>(std::floor(std::min({uv0.y, uv1.y, uv2.y}))), 0, side - 1);
            const int max_y = std::clamp(static_cast<int>(std::ceil(std::max({uv0.y, uv1.y, uv2.y}))), 0, side - 1);
            const double inv_area2 = 1.0 / area2;
            auto& owner = page_owner[static_cast<size_t>(p)];
            for (int py = min_y; py <= max_y; ++py) {
                const double cy = static_cast<double>(py) + 0.5;
                for (int px = min_x; px <= max_x; ++px) {
                    const double cx = static_cast<double>(px) + 0.5;
                    const double w0 = ((uv1.x - cx) * (uv2.y - cy) - (uv2.x - cx) * (uv1.y - cy)) * inv_area2;
                    const double w1 = ((uv2.x - cx) * (uv0.y - cy) - (uv0.x - cx) * (uv2.y - cy)) * inv_area2;
                    const double w2 = 1.0 - w0 - w1;
                    if (w0 > 1e-3 && w1 > 1e-3 && w2 > 1e-3) {
                        const size_t pidx = static_cast<size_t>(py) * static_cast<size_t>(side) + static_cast<size_t>(px);
                        EXPECT_EQ(owner[pidx], -1)
                            << "UV overlap at page " << p << " pixel (" << px << "," << py
                            << ") between face " << owner[pidx] << " and face " << fi;
                        owner[pidx] = static_cast<int32_t>(fi);
                    }
                }
            }
        }

        // Auto texel_size == 0 mode must also succeed cleanly.
        const auto auto_res = mesh::unwrap_mesh_uvs(combined, 0.0f, 512, 8);
        ASSERT_TRUE(auto_res.has_value()) << auto_res.error();
        EXPECT_EQ(auto_res->mesh.faces.size(), combined.faces.size());
        EXPECT_FALSE(auto_res->page_sizes.empty());
    }

    mesh::MeshCameraView make_bake_test_pinhole_view(const int w, const int h, const float f) {
        const core::Tensor R = core::Tensor::eye(3, core::Device::CPU);
        const core::Tensor T = core::Tensor::zeros({3}, core::Device::CPU);
        core::Camera cam(
            R, T, f, f, 0.5f * static_cast<float>(w), 0.5f * static_cast<float>(h),
            core::Tensor{}, core::Tensor{}, core::CameraModelType::PINHOLE,
            "bake_pinhole", std::filesystem::path{}, std::filesystem::path{},
            w, h, 400, 0);
        return mesh::make_mesh_camera_view(cam, w, h);
    }

    std::vector<float> make_chw_solid(const int w, const int h, const glm::vec3 color) {
        const size_t plane = static_cast<size_t>(w) * static_cast<size_t>(h);
        std::vector<float> chw(plane * 3u, 0.0f);
        for (size_t i = 0; i < plane; ++i) {
            chw[i] = color.r;
            chw[plane + i] = color.g;
            chw[2u * plane + i] = color.b;
        }
        return chw;
    }

    TEST(TextureBakeTest, ForegroundOccluderRejectedOnChosenView) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        constexpr int kW = 64;
        constexpr int kH = 64;
        constexpr size_t kPlane = static_cast<size_t>(kW) * static_cast<size_t>(kH);
        constexpr float kF = 48.0f;
        constexpr float kWallZ = 4.0f;
        constexpr float kPillarZ = 2.0f;
        const auto view = make_bake_test_pinhole_view(kW, kH, kF);

        const glm::vec3 wall_lin(0.45f, 0.42f, 0.38f);
        const glm::vec3 pillar_lin(0.95f, 0.04f, 0.04f);

        // Background wall covers image pixels [16..47] x [16..47]; pillar covers leftmost ~30% (x < 26).
        std::vector<float> photo_lin(kPlane * 3u, 0.0f);
        std::vector<float> splat_lin(kPlane * 3u, 0.0f);
        std::vector<float> median_depth(kPlane, kWallZ);
        std::vector<uint8_t> mask(kPlane, static_cast<uint8_t>(mesh::cuda::MaskPixelClass::Keep));
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const size_t pix = static_cast<size_t>(y * kW + x);
                const bool in_pillar = (x >= 16 && x < 26);
                const glm::vec3 c = in_pillar ? pillar_lin : wall_lin;
                photo_lin[pix] = c.r;
                photo_lin[kPlane + pix] = c.g;
                photo_lin[2u * kPlane + pix] = c.b;
                splat_lin[pix] = c.r;
                splat_lin[kPlane + pix] = c.g;
                splat_lin[2u * kPlane + pix] = c.b;
                if (in_pillar) {
                    median_depth[pix] = kPillarZ;
                }
            }
        }

        std::vector<mesh::cuda::BakeTexelSample> samples;
        std::vector<bool> sample_is_occluded;
        for (int y = 18; y < 46; ++y) {
            for (int x = 18; x < 46; ++x) {
                const float wx = (static_cast<float>(x) + 0.5f - 32.0f) * kWallZ / kF;
                const float wy = (static_cast<float>(y) + 0.5f - 32.0f) * kWallZ / kF;
                mesh::cuda::BakeTexelSample s;
                s.px = wx;
                s.py = wy;
                s.pz = kWallZ;
                s.nx = 0.0f;
                s.ny = 0.0f;
                s.nz = -1.0f;
                s.chosen_view = 0; // explicitly force this camera as the chosen view
                samples.push_back(s);
                sample_is_occluded.push_back(x < 26);
            }
        }

        auto d_photo = core::Tensor::from_vector(photo_lin, {3u, kH, kW}, core::Device::CUDA);
        auto d_splat = core::Tensor::from_vector(splat_lin, {3u, kH, kW}, core::Device::CUDA);
        auto d_depth = core::Tensor::from_vector(median_depth, {kH, kW}, core::Device::CUDA);
        auto d_mask = core::Tensor::empty({kH, kW}, core::Device::CUDA, core::DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(d_mask.ptr<uint8_t>(), mask.data(), mask.size(), cudaMemcpyHostToDevice), cudaSuccess);
        auto d_tmp_photo = core::Tensor::zeros({3u, kH, kW}, core::Device::CUDA, core::DataType::Float32);
        auto d_tmp_splat = core::Tensor::zeros({3u, kH, kW}, core::Device::CUDA, core::DataType::Float32);
        auto d_photo_low = core::Tensor::zeros({3u, kH, kW}, core::Device::CUDA, core::DataType::Float32);
        auto d_splat_low = core::Tensor::zeros({3u, kH, kW}, core::Device::CUDA, core::DataType::Float32);

        mesh::cuda::BilateralLowPassParams lp;
        lp.radius = 12;
        lp.sigma_spatial = 6.0f;
        mesh::cuda::bilateral_low_pass_dual_downsampled_gpu(
            d_photo.ptr<float>(), d_splat.ptr<float>(), d_depth.ptr<float>(), d_mask.ptr<uint8_t>(),
            kW, kH, /*low_scale=*/1, lp,
            nullptr, nullptr, nullptr, nullptr,
            d_tmp_photo.ptr<float>(), d_tmp_splat.ptr<float>(),
            d_photo_low.ptr<float>(), d_splat_low.ptr<float>(), nullptr);

        mesh::cuda::BakeTexelSample* d_samples = nullptr;
        ASSERT_EQ(cudaMalloc(&d_samples, samples.size() * sizeof(mesh::cuda::BakeTexelSample)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_samples, samples.data(), samples.size() * sizeof(mesh::cuda::BakeTexelSample), cudaMemcpyHostToDevice), cudaSuccess);

        auto d_photo_acc = core::Tensor::zeros({samples.size(), 3u}, core::Device::CUDA, core::DataType::Float32);
        auto d_photo_w = core::Tensor::zeros({samples.size()}, core::Device::CUDA, core::DataType::Float32);
        auto d_fb_acc = core::Tensor::zeros({samples.size(), 3u}, core::Device::CUDA, core::DataType::Float32);
        auto d_fb_w = core::Tensor::zeros({samples.size()}, core::Device::CUDA, core::DataType::Float32);

        mesh::cuda::BakeAccumulateParams bp;
        mesh::cuda::mesh_bake_accumulate_gpu(
            d_samples, samples.size(), view, 0,
            d_photo.ptr<float>(), d_photo_low.ptr<float>(),
            d_splat.ptr<float>(), d_splat_low.ptr<float>(),
            d_depth.ptr<float>(), d_mask.ptr<uint8_t>(),
            bp,
            d_photo_acc.ptr<float>(), d_photo_w.ptr<float>(),
            d_fb_acc.ptr<float>(), d_fb_w.ptr<float>(),
            nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        cudaFree(d_samples);

        const auto h_photo_acc = d_photo_acc.cpu().to_vector();
        const auto h_photo_w = d_photo_w.cpu().to_vector();
        const auto h_fb_w = d_fb_w.cpu().to_vector();

        size_t occluded_checked = 0;
        size_t visible_checked = 0;
        for (size_t i = 0; i < samples.size(); ++i) {
            if (sample_is_occluded[i]) {
                EXPECT_EQ(h_photo_w[i], 0.0f) << "occluded texel " << i << " must be rejected even on chosen view";
                EXPECT_EQ(h_fb_w[i], 0.0f) << "occluded texel " << i << " must not pull foreground pillar into fallback";
                ++occluded_checked;
            } else {
                ASSERT_GT(h_photo_w[i], 0.0f) << "visible texel " << i;
                const float r = h_photo_acc[i * 3u + 0u] / h_photo_w[i];
                const float g = h_photo_acc[i * 3u + 1u] / h_photo_w[i];
                const float b = h_photo_acc[i * 3u + 2u] / h_photo_w[i];
                EXPECT_NEAR(r, wall_lin.r, 0.02f) << "visible texel " << i << " leaked red pillar";
                EXPECT_NEAR(g, wall_lin.g, 0.02f) << "visible texel " << i;
                EXPECT_NEAR(b, wall_lin.b, 0.02f) << "visible texel " << i;
                ++visible_checked;
            }
        }
        EXPECT_GT(occluded_checked, 100u);
        EXPECT_GT(visible_checked, 400u);
    }

    TEST(TextureBakeTest, ExposureJumpCancelsInLinearRatioTransfer) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        constexpr int kW = 64;
        constexpr int kH = 64;
        constexpr size_t kPlane = static_cast<size_t>(kW) * static_cast<size_t>(kH);
        constexpr float kF = 48.0f;
        constexpr float kWallZ = 4.0f;
        constexpr float kGain = 2.5f; // +1.32 EV jump in linear radiance
        const auto view = make_bake_test_pinhole_view(kW, kH, kF);

        std::vector<float> photo_a(kPlane * 3u, 0.0f);
        std::vector<float> photo_b(kPlane * 3u, 0.0f);
        const std::vector<float> splat_lin = make_chw_solid(kW, kH, glm::vec3(0.28f, 0.28f, 0.28f));
        const std::vector<float> median_depth(kPlane, kWallZ);
        const std::vector<uint8_t> mask(kPlane, static_cast<uint8_t>(mesh::cuda::MaskPixelClass::Keep));

        // Checkerboard with values that stay strictly unclipped under 2.5x linear gain.
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const bool bright = (((x / 4) + (y / 4)) & 1) != 0;
                const float va = bright ? 0.32f : 0.12f;
                const float vb = va * kGain;
                const size_t pix = static_cast<size_t>(y * kW + x);
                for (size_t c = 0; c < 3u; ++c) {
                    photo_a[c * kPlane + pix] = va;
                    photo_b[c * kPlane + pix] = vb;
                }
            }
        }

        std::vector<mesh::cuda::BakeTexelSample> samples;
        for (int y = 16; y < 48; ++y) {
            for (int x = 16; x < 48; ++x) {
                mesh::cuda::BakeTexelSample s;
                s.px = (static_cast<float>(x) + 0.5f - 32.0f) * kWallZ / kF;
                s.py = (static_cast<float>(y) + 0.5f - 32.0f) * kWallZ / kF;
                s.pz = kWallZ;
                s.nx = 0.0f;
                s.ny = 0.0f;
                s.nz = -1.0f;
                s.chosen_view = 0;
                samples.push_back(s);
            }
        }
        // Append one pure-black probe texel (tested against a zero image below).
        auto d_depth = core::Tensor::from_vector(median_depth, {kH, kW}, core::Device::CUDA);
        auto d_mask = core::Tensor::empty({kH, kW}, core::Device::CUDA, core::DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(d_mask.ptr<uint8_t>(), mask.data(), mask.size(), cudaMemcpyHostToDevice), cudaSuccess);
        auto d_splat = core::Tensor::from_vector(splat_lin, {3u, kH, kW}, core::Device::CUDA);
        auto d_tmp_photo = core::Tensor::zeros({3u, kH, kW}, core::Device::CUDA, core::DataType::Float32);
        auto d_tmp_splat = core::Tensor::zeros({3u, kH, kW}, core::Device::CUDA, core::DataType::Float32);
        auto d_splat_low = core::Tensor::zeros({3u, kH, kW}, core::Device::CUDA, core::DataType::Float32);

        mesh::cuda::BilateralLowPassParams lp;
        lp.radius = 12;
        lp.sigma_spatial = 6.0f;

        mesh::cuda::BakeTexelSample* d_samples = nullptr;
        ASSERT_EQ(cudaMalloc(&d_samples, samples.size() * sizeof(mesh::cuda::BakeTexelSample)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_samples, samples.data(), samples.size() * sizeof(mesh::cuda::BakeTexelSample), cudaMemcpyHostToDevice), cudaSuccess);

        auto bake_view = [&](const std::vector<float>& photo_vec) {
            auto d_photo = core::Tensor::from_vector(photo_vec, {3u, kH, kW}, core::Device::CUDA);
            auto d_photo_low = core::Tensor::zeros({3u, kH, kW}, core::Device::CUDA, core::DataType::Float32);
            mesh::cuda::bilateral_low_pass_dual_downsampled_gpu(
                d_photo.ptr<float>(), d_splat.ptr<float>(), d_depth.ptr<float>(), d_mask.ptr<uint8_t>(),
                kW, kH, /*low_scale=*/1, lp,
                nullptr, nullptr, nullptr, nullptr,
                d_tmp_photo.ptr<float>(), d_tmp_splat.ptr<float>(),
                d_photo_low.ptr<float>(), d_splat_low.ptr<float>(), nullptr);
            auto d_acc = core::Tensor::zeros({samples.size(), 3u}, core::Device::CUDA, core::DataType::Float32);
            auto d_w = core::Tensor::zeros({samples.size()}, core::Device::CUDA, core::DataType::Float32);
            auto d_fb_acc = core::Tensor::zeros({samples.size(), 3u}, core::Device::CUDA, core::DataType::Float32);
            auto d_fb_w = core::Tensor::zeros({samples.size()}, core::Device::CUDA, core::DataType::Float32);
            mesh::cuda::BakeAccumulateParams bp;
            mesh::cuda::mesh_bake_accumulate_gpu(
                d_samples, samples.size(), view, 0,
                d_photo.ptr<float>(), d_photo_low.ptr<float>(),
                d_splat.ptr<float>(), d_splat_low.ptr<float>(),
                d_depth.ptr<float>(), d_mask.ptr<uint8_t>(),
                bp,
                d_acc.ptr<float>(), d_w.ptr<float>(),
                d_fb_acc.ptr<float>(), d_fb_w.ptr<float>(),
                nullptr);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto acc = d_acc.cpu().to_vector();
            const auto w = d_w.cpu().to_vector();
            std::vector<glm::vec3> out(samples.size(), glm::vec3(0.0f));
            for (size_t i = 0; i < samples.size(); ++i) {
                EXPECT_GT(w[i], 0.0f);
                if (w[i] > 0.0f) {
                    out[i] = glm::vec3(acc[i * 3u], acc[i * 3u + 1u], acc[i * 3u + 2u]) / w[i];
                }
            }
            return out;
        };

        const auto baked_a = bake_view(photo_a);
        const auto baked_b = bake_view(photo_b);
        const auto baked_zero = bake_view(make_chw_solid(kW, kH, glm::vec3(0.0f)));
        cudaFree(d_samples);

        float max_srgb_diff = 0.0f;
        for (size_t i = 0; i < samples.size(); ++i) {
            for (int c = 0; c < 3; ++c) {
                const float sa = mesh::cuda::linear_to_srgb_channel(baked_a[i][c]);
                const float sb = mesh::cuda::linear_to_srgb_channel(baked_b[i][c]);
                max_srgb_diff = std::max(max_srgb_diff, std::abs(sa - sb));
                EXPECT_TRUE(std::isfinite(baked_zero[i][c]));
                EXPECT_NEAR(baked_zero[i][c], 0.28f, 1e-4f);
            }
        }
        EXPECT_LE(max_srgb_diff, 2.0f / 255.0f) << "max sRGB exposure seam = " << (max_srgb_diff * 255.0f) << "/255";
    }

    TEST(TextureBakeTest, Sharpen2DSymmetry) {
        constexpr int kSide = 64;
        std::vector<uint8_t> img_h(static_cast<size_t>(kSide * kSide * 3), 0u);
        std::vector<uint8_t> img_v(static_cast<size_t>(kSide * kSide * 3), 0u);
        for (int y = 0; y < kSide; ++y) {
            for (int x = 0; x < kSide; ++x) {
                const uint8_t vh = (y < kSide / 2) ? 80u : 180u;
                const uint8_t vv = (x < kSide / 2) ? 80u : 180u;
                const size_t idx = static_cast<size_t>((y * kSide + x) * 3);
                img_h[idx + 0u] = img_h[idx + 1u] = img_h[idx + 2u] = vh;
                img_v[idx + 0u] = img_v[idx + 1u] = img_v[idx + 2u] = vv;
            }
        }

        mesh::sharpen_page_2d(img_h, kSide, 0.8f);
        mesh::sharpen_page_2d(img_v, kSide, 0.8f);

        // Confirm overshoot actually occurred across both horizontal and vertical step edges.
        const size_t h_dark = static_cast<size_t>(((kSide / 2 - 1) * kSide + (kSide / 2)) * 3);
        const size_t h_bright = static_cast<size_t>(((kSide / 2) * kSide + (kSide / 2)) * 3);
        EXPECT_LT(img_h[h_dark], 80u);
        EXPECT_GT(img_h[h_bright], 180u);

        const size_t v_dark = static_cast<size_t>(((kSide / 2) * kSide + (kSide / 2 - 1)) * 3);
        const size_t v_bright = static_cast<size_t>(((kSide / 2) * kSide + (kSide / 2)) * 3);
        EXPECT_LT(img_v[v_dark], 80u);
        EXPECT_GT(img_v[v_bright], 180u);

        // Confirm exact transpose symmetry across the entire image.
        for (int y = 0; y < kSide; ++y) {
            for (int x = 0; x < kSide; ++x) {
                const size_t idx_h = static_cast<size_t>((y * kSide + x) * 3);
                const size_t idx_v = static_cast<size_t>((x * kSide + y) * 3);
                EXPECT_EQ(img_h[idx_h + 0u], img_v[idx_v + 0u]) << "(" << x << "," << y << ")";
                EXPECT_EQ(img_h[idx_h + 1u], img_v[idx_v + 1u]) << "(" << x << "," << y << ")";
                EXPECT_EQ(img_h[idx_h + 2u], img_v[idx_v + 2u]) << "(" << x << "," << y << ")";
            }
        }
    }

    TEST(TextureBakeTest, SkyMaskExcludedFromLowPassAndBake) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        constexpr int kW = 64;
        constexpr int kH = 64;
        constexpr size_t kPlane = static_cast<size_t>(kW) * static_cast<size_t>(kH);
        constexpr float kF = 48.0f;
        constexpr float kRoofZ = 6.0f;
        const auto view = make_bake_test_pinhole_view(kW, kH, kF);

        const glm::vec3 sky_lin(0.05f, 0.25f, 0.98f);
        const glm::vec3 roof_lin(0.08f, 0.08f, 0.08f);

        std::vector<float> photo_lin(kPlane * 3u, 0.0f);
        std::vector<float> splat_lin(kPlane * 3u, 0.0f);
        std::vector<float> median_depth(kPlane, 0.0f);
        std::vector<uint8_t> mask(kPlane, static_cast<uint8_t>(mesh::cuda::MaskPixelClass::Sky));
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const bool is_roof = (y >= 32);
                const glm::vec3 c = is_roof ? roof_lin : sky_lin;
                const size_t pix = static_cast<size_t>(y * kW + x);
                photo_lin[pix] = splat_lin[pix] = c.r;
                photo_lin[kPlane + pix] = splat_lin[kPlane + pix] = c.g;
                photo_lin[2u * kPlane + pix] = splat_lin[2u * kPlane + pix] = c.b;
                median_depth[pix] = is_roof ? kRoofZ : 0.0f;
                mask[pix] = static_cast<uint8_t>(
                    is_roof ? mesh::cuda::MaskPixelClass::Keep : mesh::cuda::MaskPixelClass::Sky);
            }
        }

        auto d_photo = core::Tensor::from_vector(photo_lin, {3u, kH, kW}, core::Device::CUDA);
        auto d_splat = core::Tensor::from_vector(splat_lin, {3u, kH, kW}, core::Device::CUDA);
        auto d_depth = core::Tensor::from_vector(median_depth, {kH, kW}, core::Device::CUDA);
        auto d_mask = core::Tensor::empty({kH, kW}, core::Device::CUDA, core::DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(d_mask.ptr<uint8_t>(), mask.data(), mask.size(), cudaMemcpyHostToDevice), cudaSuccess);
        auto d_tmp_photo = core::Tensor::zeros({3u, kH, kW}, core::Device::CUDA, core::DataType::Float32);
        auto d_tmp_splat = core::Tensor::zeros({3u, kH, kW}, core::Device::CUDA, core::DataType::Float32);
        auto d_photo_low = core::Tensor::zeros({3u, kH, kW}, core::Device::CUDA, core::DataType::Float32);
        auto d_splat_low = core::Tensor::zeros({3u, kH, kW}, core::Device::CUDA, core::DataType::Float32);

        mesh::cuda::BilateralLowPassParams lp;
        lp.radius = 16;
        lp.sigma_spatial = 8.0f;
        mesh::cuda::bilateral_low_pass_dual_downsampled_gpu(
            d_photo.ptr<float>(), d_splat.ptr<float>(), d_depth.ptr<float>(), d_mask.ptr<uint8_t>(),
            kW, kH, /*low_scale=*/1, lp,
            nullptr, nullptr, nullptr, nullptr,
            d_tmp_photo.ptr<float>(), d_tmp_splat.ptr<float>(),
            d_photo_low.ptr<float>(), d_splat_low.ptr<float>(), nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto h_photo_low = d_photo_low.cpu().to_vector();
        const auto h_splat_low = d_splat_low.cpu().to_vector();
        for (int y = 32; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const size_t pix = static_cast<size_t>(y * kW + x);
                EXPECT_NEAR(h_photo_low[2u * kPlane + pix], roof_lin.b, 1e-4f) << "blue bled at (" << x << "," << y << ")";
                EXPECT_NEAR(h_splat_low[2u * kPlane + pix], roof_lin.b, 1e-4f) << "blue bled at (" << x << "," << y << ")";
            }
        }

        // Verify bake excludes Sky texels completely and preserves pure roof color right at y = 32.
        std::vector<mesh::cuda::BakeTexelSample> samples;
        std::vector<bool> is_sky;
        for (int y = 24; y < 40; ++y) {
            for (int x = 20; x < 44; ++x) {
                mesh::cuda::BakeTexelSample s;
                s.px = (static_cast<float>(x) + 0.5f - 32.0f) * kRoofZ / kF;
                s.py = (static_cast<float>(y) + 0.5f - 32.0f) * kRoofZ / kF;
                s.pz = kRoofZ;
                s.nx = 0.0f;
                s.ny = 0.0f;
                s.nz = -1.0f;
                s.chosen_view = 0;
                samples.push_back(s);
                is_sky.push_back(y < 32);
            }
        }
        mesh::cuda::BakeTexelSample* d_samples = nullptr;
        ASSERT_EQ(cudaMalloc(&d_samples, samples.size() * sizeof(mesh::cuda::BakeTexelSample)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_samples, samples.data(), samples.size() * sizeof(mesh::cuda::BakeTexelSample), cudaMemcpyHostToDevice), cudaSuccess);

        auto d_photo_acc = core::Tensor::zeros({samples.size(), 3u}, core::Device::CUDA, core::DataType::Float32);
        auto d_photo_w = core::Tensor::zeros({samples.size()}, core::Device::CUDA, core::DataType::Float32);
        auto d_fb_acc = core::Tensor::zeros({samples.size(), 3u}, core::Device::CUDA, core::DataType::Float32);
        auto d_fb_w = core::Tensor::zeros({samples.size()}, core::Device::CUDA, core::DataType::Float32);

        mesh::cuda::BakeAccumulateParams bp;
        mesh::cuda::mesh_bake_accumulate_gpu(
            d_samples, samples.size(), view, 0,
            d_photo.ptr<float>(), d_photo_low.ptr<float>(),
            d_splat.ptr<float>(), d_splat_low.ptr<float>(),
            d_depth.ptr<float>(), d_mask.ptr<uint8_t>(),
            bp,
            d_photo_acc.ptr<float>(), d_photo_w.ptr<float>(),
            d_fb_acc.ptr<float>(), d_fb_w.ptr<float>(),
            nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        cudaFree(d_samples);

        const auto h_photo_acc = d_photo_acc.cpu().to_vector();
        const auto h_photo_w = d_photo_w.cpu().to_vector();
        const auto h_fb_w = d_fb_w.cpu().to_vector();
        for (size_t i = 0; i < samples.size(); ++i) {
            if (is_sky[i]) {
                EXPECT_EQ(h_photo_w[i], 0.0f) << "sky texel " << i << " must be excluded";
                EXPECT_EQ(h_fb_w[i], 0.0f) << "sky texel " << i << " must be excluded from fallback";
            } else {
                ASSERT_GT(h_photo_w[i], 0.0f) << "roof texel " << i;
                const float r = h_photo_acc[i * 3u + 0u] / h_photo_w[i];
                const float b = h_photo_acc[i * 3u + 2u] / h_photo_w[i];
                EXPECT_NEAR(r, roof_lin.r, 1e-3f) << "roof texel " << i;
                EXPECT_NEAR(b, roof_lin.b, 1e-3f) << "roof texel " << i << " had blue bleed";
            }
        }
    }

    TEST(TextureBakeTest, InteriorChartInpaintingConvergesWithoutGrayStripes) {
        constexpr int kSide = 16;
        constexpr size_t kPix = static_cast<size_t>(kSide * kSide);
        const glm::u8vec3 wall_color(200u, 100u, 60u);

        std::vector<uint8_t> rgb(kPix * 3u, 0u);
        std::vector<uint8_t> valid(kPix, 0u);
        std::vector<uint8_t> covered(kPix, 0u);

        // Main covered chart [2..13] x [2..13] with a 5-pixel-wide occluded strip x in [6..10].
        for (int y = 2; y <= 13; ++y) {
            for (int x = 2; x <= 13; ++x) {
                const size_t pidx = static_cast<size_t>(y * kSide + x);
                covered[pidx] = 1u;
                const bool occluded = (x >= 6 && x <= 10);
                if (!occluded) {
                    rgb[pidx * 3u + 0u] = wall_color.r;
                    rgb[pidx * 3u + 1u] = wall_color.g;
                    rgb[pidx * 3u + 2u] = wall_color.b;
                    valid[pidx] = 1u;
                }
            }
        }
        // Separate disconnected 1x1 covered pixel in gutter corner with zero valid neighbors.
        constexpr size_t kIsolated = 0u;
        covered[kIsolated] = 1u;

        // 5-pixel strip flanked on both sides converges cleanly in exactly 3 rings (no oscillation!).
        const size_t filled = mesh::inpaint_covered_chart_pixels(rgb, valid, covered, kSide, 3);
        EXPECT_EQ(filled, static_cast<size_t>(12 * 5 + 1));

        for (int y = 2; y <= 13; ++y) {
            for (int x = 6; x <= 10; ++x) {
                const size_t pidx = static_cast<size_t>(y * kSide + x);
                EXPECT_EQ(valid[pidx], 1u) << "(" << x << "," << y << ")";
                EXPECT_EQ(rgb[pidx * 3u + 0u], wall_color.r) << "(" << x << "," << y << ")";
                EXPECT_EQ(rgb[pidx * 3u + 1u], wall_color.g) << "(" << x << "," << y << ")";
                EXPECT_EQ(rgb[pidx * 3u + 2u], wall_color.b) << "(" << x << "," << y << ")";
            }
        }
        // Disconnected island gets neutral gray fallback.
        EXPECT_EQ(valid[kIsolated], 1u);
        EXPECT_EQ(rgb[kIsolated * 3u + 0u], 128u);
        EXPECT_EQ(rgb[kIsolated * 3u + 1u], 128u);
        EXPECT_EQ(rgb[kIsolated * 3u + 2u], 128u);
        // Uncovered gutter remains untouched.
        EXPECT_EQ(valid[1u], 0u);
    }

    TEST(TextureBakeTest, DilatePageChartsMatchesIsotropicRings) {
        constexpr int kSide = 24;
        constexpr int kRings = 6;
        constexpr size_t kPix = static_cast<size_t>(kSide * kSide);
        std::vector<uint8_t> rgb_bfs(kPix * 3u, 0u);
        std::vector<uint8_t> valid_bfs(kPix, 0u);
        // Two separated colored charts to exercise multi-ring meeting & diagonal averages.
        for (int y = 4; y <= 7; ++y) {
            for (int x = 3; x <= 6; ++x) {
                const size_t p = static_cast<size_t>(y * kSide + x);
                rgb_bfs[p * 3u + 0u] = static_cast<uint8_t>(200 + x * 4);
                rgb_bfs[p * 3u + 1u] = static_cast<uint8_t>(40 + y * 5);
                rgb_bfs[p * 3u + 2u] = 20u;
                valid_bfs[p] = 1u;
            }
        }
        for (int y = 14; y <= 18; ++y) {
            for (int x = 13; x <= 17; ++x) {
                const size_t p = static_cast<size_t>(y * kSide + x);
                rgb_bfs[p * 3u + 0u] = 30u;
                rgb_bfs[p * 3u + 1u] = static_cast<uint8_t>(180 + x);
                rgb_bfs[p * 3u + 2u] = static_cast<uint8_t>(220 - y);
                valid_bfs[p] = 1u;
            }
        }
        std::vector<uint8_t> rgb_ref = rgb_bfs;
        std::vector<uint8_t> valid_ref = valid_bfs;

        // Naive full-scan reference implementation.
        constexpr int kOffsets[8][2] = {
            {-1, 0}, {1, 0}, {0, -1}, {0, 1},
            {-1, -1}, {1, -1}, {-1, 1}, {1, 1},
        };
        for (int r = 0; r < kRings; ++r) {
            auto next_rgb = rgb_ref;
            auto next_valid = valid_ref;
            for (int y = 0; y < kSide; ++y) {
                for (int x = 0; x < kSide; ++x) {
                    const size_t p = static_cast<size_t>(y * kSide + x);
                    if (valid_ref[p] != 0u) {
                        continue;
                    }
                    int sr = 0, sg = 0, sb = 0, cnt = 0;
                    for (const auto& off : kOffsets) {
                        const int nx = x + off[0];
                        const int ny = y + off[1];
                        if (nx < 0 || nx >= kSide || ny < 0 || ny >= kSide) {
                            continue;
                        }
                        const size_t np = static_cast<size_t>(ny * kSide + nx);
                        if (valid_ref[np] != 0u) {
                            sr += rgb_ref[np * 3u + 0u];
                            sg += rgb_ref[np * 3u + 1u];
                            sb += rgb_ref[np * 3u + 2u];
                            ++cnt;
                        }
                    }
                    if (cnt > 0) {
                        next_rgb[p * 3u + 0u] = static_cast<uint8_t>((sr + cnt / 2) / cnt);
                        next_rgb[p * 3u + 1u] = static_cast<uint8_t>((sg + cnt / 2) / cnt);
                        next_rgb[p * 3u + 2u] = static_cast<uint8_t>((sb + cnt / 2) / cnt);
                        next_valid[p] = 1u;
                    }
                }
            }
            rgb_ref.swap(next_rgb);
            valid_ref.swap(next_valid);
        }

        mesh::dilate_page_charts(rgb_bfs, valid_bfs, kSide, kRings);
        EXPECT_EQ(valid_bfs, valid_ref);
        EXPECT_EQ(rgb_bfs, rgb_ref);
    }

    TEST(TextureBakeTest, VertexColorNeighborFillPropagatesMultiHop) {
        mesh::TriangleMesh m;
        m.vertices = {
            {0.0f, 0.0f, 0.0f}, // 0 (seeded)
            {1.0f, 0.0f, 0.0f}, // 1 (hop 1)
            {2.0f, 0.0f, 0.0f}, // 2 (hop 2)
            {3.0f, 0.0f, 0.0f}, // 3 (hop 3)
            {4.0f, 0.0f, 0.0f}, // 4 (hop 4)
            {5.0f, 0.0f, 0.0f}, // 5 (hop 5)
            {10.0f, 0.0f, 0.0f}, // 6 (isolated)
        };
        // Linear chain via skinny triangles (0-1, 1-2, 2-3, 3-4, 4-5).
        m.faces = {
            {0u, 1u, 1u},
            {1u, 2u, 2u},
            {2u, 3u, 3u},
            {3u, 4u, 4u},
            {4u, 5u, 5u},
        };
        const glm::u8vec3 seed(210u, 90u, 40u);
        std::vector<glm::u8vec3> colors(m.vertices.size(), glm::u8vec3(128u));
        std::vector<uint8_t> has_color(m.vertices.size(), 0u);
        colors[0] = seed;
        has_color[0] = 1u;

        const size_t filled = mesh::fill_uncolored_vertex_colors(m, colors, has_color, 8);
        EXPECT_EQ(filled, 5u);
        for (size_t v = 0; v <= 5u; ++v) {
            EXPECT_EQ(has_color[v], 1u) << "vertex " << v;
            EXPECT_EQ(colors[v], seed) << "vertex " << v;
        }
        EXPECT_EQ(has_color[6], 0u);
        EXPECT_EQ(colors[6], glm::u8vec3(128u));
    }

    TEST(MeshInputTest, EnsureDefaultNoCacheParamsPreservesConfiguredLoader) {
        namespace io = geosun::splat::io;
        namespace fs = std::filesystem;
        auto& loader = io::CacheLoader::getInstance(/*use_cpu_memory=*/false);
        struct CacheLoaderResetGuard {
            io::CacheLoader& ref;
            ~CacheLoaderResetGuard() {
                ref.reset_cache();
                ref.update_cache_params(
                    false, 0,
                    io::DEFAULT_MIN_FREE_GB,
                    io::DEFAULT_MIN_FREE_MEMORY_RATIO,
                    true,
                    io::DEFAULT_PRINT_STATUS_FREQ);
            }
        } guard{loader};

        // Unconfigured loader gets initialized to safe no-cache defaults.
        loader.reset_cache();
        loader.ensure_default_no_cache_params(12);
        EXPECT_FALSE(loader.use_cpu_memory());
        EXPECT_EQ(loader.num_expected_images(), 12);

        // Already-configured loader (e.g. active/paused GUI TrainingSession) stays untouched.
        loader.update_cache_params(true, 42, 2.5f, 0.25f, true, 123);
        loader.ensure_default_no_cache_params(7);
        EXPECT_TRUE(loader.use_cpu_memory());
        EXPECT_EQ(loader.num_expected_images(), 42);

        if (!has_cuda_device()) {
            return;
        }
        struct TempDirGuard {
            fs::path path;
            ~TempDirGuard() {
                std::error_code ec;
                fs::remove_all(path, ec);
            }
        };
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        TempDirGuard tmp{fs::temp_directory_path() / ("gsplat_mesh_cache_guard_" + std::to_string(stamp))};
        fs::create_directories(tmp.path / "images");
        fs::create_directories(tmp.path / "sparse" / "0");

        constexpr int kImgW = 16;
        constexpr int kImgH = 12;
        const std::vector<uint8_t> img_rgb(kImgW * kImgH * 3, 128u);
        ASSERT_TRUE(core::save_png(tmp.path / "images" / "frame0.png", img_rgb.data(), kImgW, kImgH, 3, 8, 1));
        auto write_pod = [](std::ofstream& out, const auto& val) {
            out.write(reinterpret_cast<const char*>(&val), sizeof(val));
        };
        {
            std::ofstream out(tmp.path / "sparse" / "0" / "cameras.bin", std::ios::binary);
            const uint64_t n_cams = 1;
            const uint32_t cam_id = 1;
            const int32_t model_id = 1;
            const uint64_t w = kImgW;
            const uint64_t h = kImgH;
            const std::array<double, 4> params = {20.0, 20.0, 8.0, 6.0};
            write_pod(out, n_cams);
            write_pod(out, cam_id);
            write_pod(out, model_id);
            write_pod(out, w);
            write_pod(out, h);
            out.write(reinterpret_cast<const char*>(params.data()), sizeof(params));
        }
        {
            std::ofstream out(tmp.path / "sparse" / "0" / "images.bin", std::ios::binary);
            const uint64_t n_images = 1;
            const uint32_t img_id = 1;
            const std::array<double, 4> qvec = {1.0, 0.0, 0.0, 0.0};
            const std::array<double, 3> tvec = {0.0, 0.0, 0.0};
            const uint32_t cam_id = 1;
            const char name[] = "frame0.png";
            const uint64_t n_pts2d = 0;
            write_pod(out, n_images);
            write_pod(out, img_id);
            out.write(reinterpret_cast<const char*>(qvec.data()), sizeof(qvec));
            out.write(reinterpret_cast<const char*>(tvec.data()), sizeof(tvec));
            write_pod(out, cam_id);
            out.write(name, sizeof(name));
            write_pod(out, n_pts2d);
        }
        {
            std::ofstream out(tmp.path / "sparse" / "0" / "points3D.bin", std::ios::binary);
            const uint64_t n_pts = 1;
            const uint64_t pt_id = 1;
            const std::array<double, 3> xyz = {0.0, 0.0, 2.0};
            const std::array<uint8_t, 3> rgb = {128, 128, 128};
            const double err = 0.1;
            const uint64_t track_len = 0;
            write_pod(out, n_pts);
            write_pod(out, pt_id);
            out.write(reinterpret_cast<const char*>(xyz.data()), sizeof(xyz));
            out.write(reinterpret_cast<const char*>(rgb.data()), sizeof(rgb));
            write_pod(out, err);
            write_pod(out, track_len);
        }

        const fs::path ply_path = tmp.path / "model.ply";
        auto model = make_synthetic_splat(
            {0.0f, 0.0f, 2.0f},
            {-2.0f, -2.0f, -2.0f},
            {1.0f, 0.0f, 0.0f, 0.0f},
            {3.0f});
        ASSERT_TRUE(io::save_ply(model, {.output_path = ply_path, .binary = true}).has_value());

        mesh::SplatMeshSettings settings;
        const auto loaded = mesh::load_mesh_input(ply_path, tmp.path, settings, /*delivery_mode=*/false);
        ASSERT_TRUE(loaded.has_value()) << loaded.error();
        EXPECT_TRUE(loader.use_cpu_memory());
        EXPECT_EQ(loader.num_expected_images(), 42);
    }

    TEST(TextureBakeTest, FastPresetVertexColorsVisitOddCameras) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        namespace fs = std::filesystem;
        struct TempDirGuard {
            fs::path path;
            ~TempDirGuard() {
                std::error_code ec;
                fs::remove_all(path, ec);
            }
        };
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        TempDirGuard tmp{fs::temp_directory_path() / ("gsplat_fast_vtx_odd_cam_" + std::to_string(stamp))};
        fs::create_directories(tmp.path);

        constexpr int kW = 64;
        constexpr int kH = 64;
        std::vector<uint8_t> red_img(static_cast<size_t>(kW * kH * 3), 0u);
        for (int i = 0; i < kW * kH; ++i) {
            red_img[static_cast<size_t>(i * 3 + 0)] = 230u;
            red_img[static_cast<size_t>(i * 3 + 1)] = 30u;
            red_img[static_cast<size_t>(i * 3 + 2)] = 25u;
        }
        std::vector<uint8_t> blue_img(static_cast<size_t>(kW * kH * 3), 0u);
        for (int i = 0; i < kW * kH; ++i) {
            blue_img[static_cast<size_t>(i * 3 + 0)] = 20u;
            blue_img[static_cast<size_t>(i * 3 + 1)] = 40u;
            blue_img[static_cast<size_t>(i * 3 + 2)] = 220u;
        }
        const fs::path red_path = tmp.path / "red.png";
        const fs::path blue_path = tmp.path / "blue.png";
        ASSERT_TRUE(core::save_png(red_path, red_img.data(), kW, kH, 3, 8, 1));
        ASSERT_TRUE(core::save_png(blue_path, blue_img.data(), kW, kH, 3, 8, 1));

        // 16 cameras: cameras 0..14 sit far away facing away from the quad; only odd camera 15
        // sits at the origin looking down +Z at the red wall at z = 2.0 m.
        mesh::MeshInputScene scene;
        scene.mask_mode = core::param::MaskMode::None;
        const core::Tensor R_eye = core::Tensor::eye(3, core::Device::CPU);
        const core::Tensor T_zero = core::Tensor::zeros({3}, core::Device::CPU);
        for (int i = 0; i < 16; ++i) {
            if (i == 15) {
                scene.cameras.push_back(std::make_shared<core::Camera>(
                    R_eye, T_zero, 48.0f, 48.0f, 32.0f, 32.0f,
                    core::Tensor{}, core::Tensor{}, core::CameraModelType::PINHOLE,
                    "odd_cam_15", red_path, fs::path{}, kW, kH, 500 + i, 0));
            } else {
                const core::Tensor T_away = core::Tensor::from_vector(
                    {0.0f, 0.0f, 100.0f + static_cast<float>(i)}, {3}, core::Device::CPU);
                scene.cameras.push_back(std::make_shared<core::Camera>(
                    R_eye, T_away, 48.0f, 48.0f, 32.0f, 32.0f,
                    core::Tensor{}, core::Tensor{}, core::CameraModelType::PINHOLE,
                    "away_cam_" + std::to_string(i), blue_path, fs::path{}, kW, kH, 500 + i, 0));
            }
        }

        // Single flat opaque wall of red SH0 Gaussians at z = 2.0 m.
        constexpr float kC0 = 0.28209479f;
        const std::vector<float> sh0_red = {
            (230.0f / 255.0f - 0.5f) / kC0,
            (30.0f / 255.0f - 0.5f) / kC0,
            (25.0f / 255.0f - 0.5f) / kC0,
        };
        scene.model = std::make_unique<core::SplatData>(
            0,
            core::Tensor::from_vector({0.0f, 0.0f, 2.0f}, {1, 3}, core::Device::CUDA),
            core::Tensor::from_vector(sh0_red, {1, 1, 3}, core::Device::CUDA),
            core::Tensor::empty({1, 0, 3}, core::Device::CUDA),
            core::Tensor::from_vector({std::log(3.0f), std::log(3.0f), std::log(0.05f)}, {1, 3}, core::Device::CUDA),
            core::Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, core::Device::CUDA),
            core::Tensor::from_vector({10.0f}, {1, 1}, core::Device::CUDA),
            1.0f);

        mesh::TriangleMesh quad;
        quad.vertices = {
            {-0.3f, -0.3f, 2.0f},
            {0.3f, -0.3f, 2.0f},
            {0.3f, 0.3f, 2.0f},
            {-0.3f, 0.3f, 2.0f},
        };
        quad.normals = {
            {0.0f, 0.0f, -1.0f},
            {0.0f, 0.0f, -1.0f},
            {0.0f, 0.0f, -1.0f},
            {0.0f, 0.0f, -1.0f},
        };
        quad.faces = {
            {0u, 2u, 1u},
            {0u, 3u, 2u},
        };

        const mesh::SplatMeshSettings settings =
            mesh::SplatMeshSettings::from_preset(mesh::MeshQualityPreset::Fast);
        float last_pct = 0.0f;
        const auto res = mesh::bake_vertex_colors(
            quad, scene, settings,
            [&](const mesh::MeshProgressEvent& ev) {
                last_pct = ev.percent;
            });
        ASSERT_TRUE(res.has_value()) << res.error();
        EXPECT_FLOAT_EQ(last_pct, 100.0f);
        ASSERT_EQ(quad.colors.size(), quad.vertices.size());
        for (std::size_t v = 0; v < quad.colors.size(); ++v) {
            EXPECT_GT(quad.colors[v].r, 180u) << "vertex " << v << " missed odd camera 15";
            EXPECT_LT(quad.colors[v].g, 90u) << "vertex " << v;
            EXPECT_LT(quad.colors[v].b, 90u) << "vertex " << v;
        }
    }

    TEST(TextureBakeTest, IgnoreMaskExcludedFromLowPassAndBake) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        constexpr int kW = 64;
        constexpr int kH = 64;
        constexpr size_t kPlane = static_cast<size_t>(kW) * static_cast<size_t>(kH);
        constexpr float kF = 48.0f;
        constexpr float kDepth = 6.0f;
        const auto view = make_bake_test_pinhole_view(kW, kH, kF);

        const glm::vec3 ignore_lin(1.0f, 0.0f, 1.0f); // bright magenta
        const glm::vec3 roof_lin(0.08f, 0.08f, 0.08f);

        std::vector<float> photo_lin(kPlane * 3u, 0.0f);
        std::vector<float> splat_lin(kPlane * 3u, 0.0f);
        // Intentionally IDENTICAL depth across Ignore/Keep border so ONLY the Ignore mask blocks bleed.
        const std::vector<float> median_depth(kPlane, kDepth);
        std::vector<uint8_t> mask(kPlane, static_cast<uint8_t>(mesh::cuda::MaskPixelClass::Ignore));
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const bool is_roof = (y >= 32);
                const glm::vec3 c = is_roof ? roof_lin : ignore_lin;
                const size_t pix = static_cast<size_t>(y * kW + x);
                photo_lin[pix] = splat_lin[pix] = c.r;
                photo_lin[kPlane + pix] = splat_lin[kPlane + pix] = c.g;
                photo_lin[2u * kPlane + pix] = splat_lin[2u * kPlane + pix] = c.b;
                mask[pix] = static_cast<uint8_t>(
                    is_roof ? mesh::cuda::MaskPixelClass::Keep : mesh::cuda::MaskPixelClass::Ignore);
            }
        }

        auto d_photo = core::Tensor::from_vector(photo_lin, {3u, kH, kW}, core::Device::CUDA);
        auto d_splat = core::Tensor::from_vector(splat_lin, {3u, kH, kW}, core::Device::CUDA);
        auto d_depth = core::Tensor::from_vector(median_depth, {kH, kW}, core::Device::CUDA);
        auto d_mask = core::Tensor::empty({kH, kW}, core::Device::CUDA, core::DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(d_mask.ptr<uint8_t>(), mask.data(), mask.size(), cudaMemcpyHostToDevice), cudaSuccess);
        auto d_tmp_photo = core::Tensor::zeros({3u, kH, kW}, core::Device::CUDA, core::DataType::Float32);
        auto d_tmp_splat = core::Tensor::zeros({3u, kH, kW}, core::Device::CUDA, core::DataType::Float32);
        auto d_photo_low = core::Tensor::zeros({3u, kH, kW}, core::Device::CUDA, core::DataType::Float32);
        auto d_splat_low = core::Tensor::zeros({3u, kH, kW}, core::Device::CUDA, core::DataType::Float32);

        mesh::cuda::BilateralLowPassParams lp;
        lp.radius = 16;
        lp.sigma_spatial = 8.0f;
        mesh::cuda::bilateral_low_pass_dual_downsampled_gpu(
            d_photo.ptr<float>(), d_splat.ptr<float>(), d_depth.ptr<float>(), d_mask.ptr<uint8_t>(),
            kW, kH, /*low_scale=*/1, lp,
            nullptr, nullptr, nullptr, nullptr,
            d_tmp_photo.ptr<float>(), d_tmp_splat.ptr<float>(),
            d_photo_low.ptr<float>(), d_splat_low.ptr<float>(), nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto h_photo_low = d_photo_low.cpu().to_vector();
        const auto h_splat_low = d_splat_low.cpu().to_vector();
        for (int y = 32; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const size_t pix = static_cast<size_t>(y * kW + x);
                EXPECT_NEAR(h_photo_low[pix], roof_lin.r, 1e-4f) << "magenta bled at (" << x << "," << y << ")";
                EXPECT_NEAR(h_photo_low[2u * kPlane + pix], roof_lin.b, 1e-4f) << "magenta bled at (" << x << "," << y << ")";
                EXPECT_NEAR(h_splat_low[pix], roof_lin.r, 1e-4f) << "magenta bled at (" << x << "," << y << ")";
                EXPECT_NEAR(h_splat_low[2u * kPlane + pix], roof_lin.b, 1e-4f) << "magenta bled at (" << x << "," << y << ")";
            }
        }

        std::vector<mesh::cuda::BakeTexelSample> samples;
        std::vector<bool> is_ignore;
        for (int y = 24; y < 40; ++y) {
            for (int x = 20; x < 44; ++x) {
                mesh::cuda::BakeTexelSample s;
                s.px = (static_cast<float>(x) + 0.5f - 32.0f) * kDepth / kF;
                s.py = (static_cast<float>(y) + 0.5f - 32.0f) * kDepth / kF;
                s.pz = kDepth;
                s.nx = 0.0f;
                s.ny = 0.0f;
                s.nz = -1.0f;
                s.chosen_view = 0;
                samples.push_back(s);
                is_ignore.push_back(y < 32);
            }
        }
        mesh::cuda::BakeTexelSample* d_samples = nullptr;
        ASSERT_EQ(cudaMalloc(&d_samples, samples.size() * sizeof(mesh::cuda::BakeTexelSample)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_samples, samples.data(), samples.size() * sizeof(mesh::cuda::BakeTexelSample), cudaMemcpyHostToDevice), cudaSuccess);

        auto d_photo_acc = core::Tensor::zeros({samples.size(), 3u}, core::Device::CUDA, core::DataType::Float32);
        auto d_photo_w = core::Tensor::zeros({samples.size()}, core::Device::CUDA, core::DataType::Float32);
        auto d_fb_acc = core::Tensor::zeros({samples.size(), 3u}, core::Device::CUDA, core::DataType::Float32);
        auto d_fb_w = core::Tensor::zeros({samples.size()}, core::Device::CUDA, core::DataType::Float32);

        mesh::cuda::BakeAccumulateParams bp;
        mesh::cuda::mesh_bake_accumulate_gpu(
            d_samples, samples.size(), view, 0,
            d_photo.ptr<float>(), d_photo_low.ptr<float>(),
            d_splat.ptr<float>(), d_splat_low.ptr<float>(),
            d_depth.ptr<float>(), d_mask.ptr<uint8_t>(),
            bp,
            d_photo_acc.ptr<float>(), d_photo_w.ptr<float>(),
            d_fb_acc.ptr<float>(), d_fb_w.ptr<float>(),
            nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        cudaFree(d_samples);

        const auto h_photo_acc = d_photo_acc.cpu().to_vector();
        const auto h_photo_w = d_photo_w.cpu().to_vector();
        const auto h_fb_w = d_fb_w.cpu().to_vector();
        for (size_t i = 0; i < samples.size(); ++i) {
            if (is_ignore[i]) {
                EXPECT_EQ(h_photo_w[i], 0.0f) << "ignore texel " << i << " must abstain";
                EXPECT_EQ(h_fb_w[i], 0.0f) << "ignore texel " << i << " must abstain from fallback";
            } else {
                ASSERT_GT(h_photo_w[i], 0.0f) << "roof texel " << i;
                const float r = h_photo_acc[i * 3u + 0u] / h_photo_w[i];
                const float b = h_photo_acc[i * 3u + 2u] / h_photo_w[i];
                EXPECT_NEAR(r, roof_lin.r, 1e-3f) << "roof texel " << i << " had magenta bleed";
                EXPECT_NEAR(b, roof_lin.b, 1e-3f) << "roof texel " << i << " had magenta bleed";
            }
        }
    }

    TEST(TextureBakeTest, DualDownsampledBilateralBlocksDepthEdgeBleed) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }

        constexpr int kW = 128;
        constexpr int kH = 128;
        constexpr int kScale = 2;
        constexpr int kLw = kW / kScale;
        constexpr int kLh = kH / kScale;
        constexpr size_t kN = static_cast<size_t>(kW) * static_cast<size_t>(kH);
        constexpr size_t kLn = static_cast<size_t>(kLw) * static_cast<size_t>(kLh);

        // Left half: near surface (depth 2.0m, bright warm color);
        // Right half: far surface (depth 10.0m, cool dark color).
        std::vector<float> h_photo(3u * kN, 0.0f);
        std::vector<float> h_splat(3u * kN, 0.0f);
        std::vector<float> h_depth(kN, 0.0f);
        std::vector<uint8_t> h_mask(kN, static_cast<uint8_t>(mesh::cuda::MaskPixelClass::Keep));
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const size_t p = static_cast<size_t>(y) * kW + static_cast<size_t>(x);
                if (x < kW / 2) {
                    h_depth[p] = 2.0f;
                    h_photo[0u * kN + p] = 0.80f;
                    h_photo[1u * kN + p] = 0.20f;
                    h_photo[2u * kN + p] = 0.10f;
                    h_splat[0u * kN + p] = 0.60f;
                    h_splat[1u * kN + p] = 0.25f;
                    h_splat[2u * kN + p] = 0.15f;
                } else {
                    h_depth[p] = 10.0f;
                    h_photo[0u * kN + p] = 0.05f;
                    h_photo[1u * kN + p] = 0.15f;
                    h_photo[2u * kN + p] = 0.75f;
                    h_splat[0u * kN + p] = 0.10f;
                    h_splat[1u * kN + p] = 0.20f;
                    h_splat[2u * kN + p] = 0.65f;
                }
            }
        }

        auto d_photo = core::Tensor::from_vector(h_photo, {3u, static_cast<size_t>(kH), static_cast<size_t>(kW)}, core::Device::CUDA);
        auto d_splat = core::Tensor::from_vector(h_splat, {3u, static_cast<size_t>(kH), static_cast<size_t>(kW)}, core::Device::CUDA);
        auto d_depth = core::Tensor::from_vector(h_depth, {static_cast<size_t>(kH), static_cast<size_t>(kW)}, core::Device::CUDA);
        auto d_mask = core::Tensor::empty({static_cast<size_t>(kH), static_cast<size_t>(kW)}, core::Device::CUDA, core::DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(d_mask.ptr<uint8_t>(), h_mask.data(), kN, cudaMemcpyHostToDevice), cudaSuccess);

        auto d_photo_low = core::Tensor::empty({3u, static_cast<size_t>(kLh), static_cast<size_t>(kLw)}, core::Device::CUDA, core::DataType::Float32);
        auto d_splat_low = core::Tensor::empty({3u, static_cast<size_t>(kLh), static_cast<size_t>(kLw)}, core::Device::CUDA, core::DataType::Float32);
        auto d_tmp_p = core::Tensor::empty({3u, static_cast<size_t>(kLh), static_cast<size_t>(kLw)}, core::Device::CUDA, core::DataType::Float32);
        auto d_tmp_s = core::Tensor::empty({3u, static_cast<size_t>(kLh), static_cast<size_t>(kLw)}, core::Device::CUDA, core::DataType::Float32);
        auto d_low_depth = core::Tensor::empty({static_cast<size_t>(kLh), static_cast<size_t>(kLw)}, core::Device::CUDA, core::DataType::Float32);
        auto d_low_mask = core::Tensor::empty({static_cast<size_t>(kLh), static_cast<size_t>(kLw)}, core::Device::CUDA, core::DataType::UInt8);

        mesh::cuda::BilateralLowPassParams lp;
        mesh::cuda::bilateral_low_pass_dual_downsampled_gpu(
            d_photo.ptr<float>(), d_splat.ptr<float>(),
            d_depth.ptr<float>(), d_mask.ptr<uint8_t>(),
            kW, kH, kScale, lp,
            d_photo_low.ptr<float>(), d_splat_low.ptr<float>(),
            d_low_depth.ptr<float>(), d_low_mask.ptr<uint8_t>(),
            d_tmp_p.ptr<float>(), d_tmp_s.ptr<float>(),
            d_photo_low.ptr<float>(), d_splat_low.ptr<float>(),
            nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto hp_low = d_photo_low.cpu().to_vector();
        const auto hs_low = d_splat_low.cpu().to_vector();
        // Check columns directly adjacent to the x = kLw/2 depth jump: zero bleed across sides.
        for (int ly = 4; ly < kLh - 4; ++ly) {
            const size_t left_p = static_cast<size_t>(ly) * kLw + static_cast<size_t>(kLw / 2 - 1);
            const size_t right_p = static_cast<size_t>(ly) * kLw + static_cast<size_t>(kLw / 2);
            EXPECT_NEAR(hp_low[0u * kLn + left_p], 0.80f, 1e-4f);
            EXPECT_NEAR(hp_low[2u * kLn + left_p], 0.10f, 1e-4f);
            EXPECT_NEAR(hs_low[0u * kLn + left_p], 0.60f, 1e-4f);
            EXPECT_NEAR(hp_low[0u * kLn + right_p], 0.05f, 1e-4f);
            EXPECT_NEAR(hp_low[2u * kLn + right_p], 0.75f, 1e-4f);
            EXPECT_NEAR(hs_low[2u * kLn + right_p], 0.65f, 1e-4f);
        }
    }

    TEST(MeshTextureAndStoreTest, ClassifyMaskGpuExcludesExterior176BandFromMeshKeepAndSkyCarve) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device unavailable";
        }

        // Exact 5-band outdoor mask values {0, 128, 176, 192, 255} normalized to [0, 1]:
        //   0   -> Ignore (0)
        //   128 -> Sky    (1)
        //   176 -> Ignore (0) — exterior out-of-box transition must neither vote Keep nor bake exterior RGB nor carve wires
        //   192 -> Keep   (2) — in-box transition foreground
        //   255 -> Keep   (2) — solid foreground
        const std::vector<float> h_src = {
            0.0f / 255.0f,
            128.0f / 255.0f,
            176.0f / 255.0f,
            192.0f / 255.0f,
            255.0f / 255.0f,
        };
        auto d_src = core::Tensor::from_vector(h_src, {1u, h_src.size()}, core::Device::CUDA);
        auto d_cls = core::Tensor::empty({1u, h_src.size()}, core::Device::CUDA, core::DataType::UInt8);

        mesh::cuda::launch_classify_mask_gpu(
            d_src.ptr<float>(),
            d_cls.ptr<std::uint8_t>(),
            h_src.size(),
            /*segment_and_ignore=*/true,
            /*invert=*/false,
            /*threshold=*/0.5f,
            nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<std::uint8_t> h_cls(h_src.size(), 0xFFu);
        ASSERT_EQ(
            cudaMemcpy(h_cls.data(), d_cls.ptr<std::uint8_t>(), h_cls.size(), cudaMemcpyDeviceToHost),
            cudaSuccess);

        EXPECT_EQ(h_cls[0], static_cast<std::uint8_t>(mesh::cuda::MaskPixelClass::Ignore));
        EXPECT_EQ(h_cls[1], static_cast<std::uint8_t>(mesh::cuda::MaskPixelClass::Sky));
        EXPECT_EQ(h_cls[2], static_cast<std::uint8_t>(mesh::cuda::MaskPixelClass::Ignore));
        EXPECT_EQ(h_cls[3], static_cast<std::uint8_t>(mesh::cuda::MaskPixelClass::Keep));
        EXPECT_EQ(h_cls[4], static_cast<std::uint8_t>(mesh::cuda::MaskPixelClass::Keep));
    }

} // namespace
