/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/cuda_device.hpp"
#include "core/image_io.hpp"
#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "io/loader.hpp"
#include "training/kernels/ssim.cuh"
#include "training/optimizer/adam_optimizer.hpp"
#include "training/rasterization/gsplat/Ops.h"
#include "training/rasterization/gsplat_rasterizer.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

namespace {

    namespace fs = std::filesystem;

    struct ScopedTempDir {
        fs::path path;

        explicit ScopedTempDir(const std::string& tag) {
            const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
            path = fs::temp_directory_path() / ("geosunsplat_qw_" + tag + "_" + std::to_string(ticks));
            std::error_code ec;
            fs::create_directories(path, ec);
        }

        ~ScopedTempDir() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    };

    bool has_cuda_device() {
        int count = 0;
        return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    }

    void write_text_file(const fs::path& p, const std::string& content) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
        std::ofstream out(p, std::ios::binary);
        ASSERT_TRUE(out.is_open()) << p;
        out.write(content.data(), static_cast<std::streamsize>(content.size()));
        ASSERT_TRUE(out.good()) << p;
    }

    void write_points3d_bin(const fs::path& p, const std::vector<uint64_t>& track_lengths) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
        std::ofstream out(p, std::ios::binary);
        ASSERT_TRUE(out.is_open()) << p;
        const uint64_t count = track_lengths.size();
        out.write(reinterpret_cast<const char*>(&count), sizeof(count));
        for (uint64_t i = 0; i < count; ++i) {
            const uint64_t pid = i + 1;
            const double xyz[3] = {static_cast<double>(i), 1.0, 2.0};
            const uint8_t rgb[3] = {10, 20, 30};
            const double err = 0.0;
            const uint64_t tlen = track_lengths[i];
            out.write(reinterpret_cast<const char*>(&pid), sizeof(pid));
            out.write(reinterpret_cast<const char*>(xyz), sizeof(xyz));
            out.write(reinterpret_cast<const char*>(rgb), sizeof(rgb));
            out.write(reinterpret_cast<const char*>(&err), sizeof(err));
            out.write(reinterpret_cast<const char*>(&tlen), sizeof(tlen));
            for (uint64_t j = 0; j < tlen; ++j) {
                const uint32_t image_id = 1;
                const uint32_t point2d_idx = static_cast<uint32_t>(j);
                out.write(reinterpret_cast<const char*>(&image_id), sizeof(image_id));
                out.write(reinterpret_cast<const char*>(&point2d_idx), sizeof(point2d_idx));
            }
        }
        out.close();
        ASSERT_TRUE(out.good()) << p;
    }

    void write_cameras_bin_pinhole(const fs::path& p, uint32_t camera_id, uint64_t width, uint64_t height,
                                   double fx, double fy, double cx, double cy) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
        std::ofstream out(p, std::ios::binary);
        ASSERT_TRUE(out.is_open()) << p;
        const uint64_t num_cameras = 1;
        const int32_t model_id = 1; // PINHOLE
        const double params[4] = {fx, fy, cx, cy};
        out.write(reinterpret_cast<const char*>(&num_cameras), sizeof(num_cameras));
        out.write(reinterpret_cast<const char*>(&camera_id), sizeof(camera_id));
        out.write(reinterpret_cast<const char*>(&model_id), sizeof(model_id));
        out.write(reinterpret_cast<const char*>(&width), sizeof(width));
        out.write(reinterpret_cast<const char*>(&height), sizeof(height));
        out.write(reinterpret_cast<const char*>(params), sizeof(params));
        out.close();
        ASSERT_TRUE(out.good()) << p;
    }

    void write_images_bin_single(const fs::path& p, uint32_t image_id, uint32_t camera_id, const std::string& name) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
        std::ofstream out(p, std::ios::binary);
        ASSERT_TRUE(out.is_open()) << p;
        const uint64_t num_images = 1;
        const double q[4] = {1.0, 0.0, 0.0, 0.0};
        const double t[3] = {0.0, 0.0, 0.0};
        const uint64_t num_points2d = 0;
        out.write(reinterpret_cast<const char*>(&num_images), sizeof(num_images));
        out.write(reinterpret_cast<const char*>(&image_id), sizeof(image_id));
        out.write(reinterpret_cast<const char*>(q), sizeof(q));
        out.write(reinterpret_cast<const char*>(t), sizeof(t));
        out.write(reinterpret_cast<const char*>(&camera_id), sizeof(camera_id));
        out.write(name.c_str(), static_cast<std::streamsize>(name.size() + 1));
        out.write(reinterpret_cast<const char*>(&num_points2d), sizeof(num_points2d));
        out.close();
        ASSERT_TRUE(out.good()) << p;
    }

    TEST(QuickWinsTest, ColmapLoaderPreservesTracklessPointsAndPlyNormals) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }

        ScopedTempDir root("colmap_trackless");
        const fs::path dataset = root.path / "dataset";
        std::error_code ec;
        fs::create_directories(dataset / "images", ec);
        fs::create_directories(dataset / "sparse" / "0", ec);

        const std::vector<uint8_t> rgb(16 * 16 * 3, 128);
        ASSERT_TRUE(geosun::splat::core::save_png(dataset / "images" / "a.png", rgb.data(), 16, 16, 3, 8, 1));
        write_cameras_bin_pinhole(dataset / "sparse" / "0" / "cameras.bin", 1, 16, 16, 100.0, 100.0, 8.0, 8.0);
        write_images_bin_single(dataset / "sparse" / "0" / "images.bin", 1, 1, "a.png");
        write_points3d_bin(dataset / "sparse" / "0" / "points3D.bin", {0, 0, 0});
        write_text_file(
            dataset / "sparse" / "0" / "points3D.ply",
            "ply\n"
            "format ascii 1.0\n"
            "element vertex 3\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property float nx\n"
            "property float ny\n"
            "property float nz\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
            "0 1 2 0 0 1 10 20 30\n"
            "1 1 2 0 0 1 10 20 30\n"
            "2 1 2 0 0 1 10 20 30\n");

        auto loader = geosun::splat::io::Loader::create();
        geosun::splat::io::LoadOptions opts;
        opts.min_track_length = 3;

        // Trackless points3D.bin + companion points3D.ply: skips track filter and reloads PLY with normals.
        {
            const auto loaded = loader->load(dataset, opts);
            ASSERT_TRUE(loaded.has_value()) << loaded.error().format();
            const auto& scene = std::get<geosun::splat::io::LoadedScene>(loaded->data);
            ASSERT_NE(scene.point_cloud, nullptr);
            EXPECT_EQ(scene.point_cloud->size(), 3u);
            EXPECT_TRUE(scene.point_cloud->normals.is_valid());
            EXPECT_TRUE(std::ranges::any_of(loaded->warnings, [](const std::string& w) {
                return w.find("min track length filter skipped") != std::string::npos;
            }));
        }

        // Trackless points3D.bin alone: keeps all 3 points instead of dropping to 0.
        fs::remove(dataset / "sparse" / "0" / "points3D.ply");
        {
            const auto loaded = loader->load(dataset, opts);
            ASSERT_TRUE(loaded.has_value()) << loaded.error().format();
            const auto& scene = std::get<geosun::splat::io::LoadedScene>(loaded->data);
            ASSERT_NE(scene.point_cloud, nullptr);
            EXPECT_EQ(scene.point_cloud->size(), 3u);
        }

        // Points with real track lengths < min_track_length still get filtered as before.
        write_points3d_bin(dataset / "sparse" / "0" / "points3D.bin", {1, 2, 5});
        {
            const auto loaded = loader->load(dataset, opts);
            ASSERT_TRUE(loaded.has_value()) << loaded.error().format();
            const auto& scene = std::get<geosun::splat::io::LoadedScene>(loaded->data);
            ASSERT_NE(scene.point_cloud, nullptr);
            EXPECT_EQ(scene.point_cloud->size(), 1u);
        }
    }

    TEST(QuickWinsTest, BlurTolerantSsimBitsetMaskMatchesUnmaskedAndRespectsZeroRegion) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training::kernels;

        constexpr int kH = 48;
        constexpr int kW = 48;
        std::vector<float> corr_h(3 * kH * kW);
        std::vector<float> raw_h(3 * kH * kW);
        std::vector<float> tgt_h(3 * kH * kW);
        for (int c = 0; c < 3; ++c) {
            for (int y = 0; y < kH; ++y) {
                for (int x = 0; x < kW; ++x) {
                    const size_t i = static_cast<size_t>((c * kH + y) * kW + x);
                    const float base = 0.25f + 0.45f * std::sin(0.25f * x + 0.15f * y + 0.7f * c);
                    tgt_h[i] = std::clamp(base, 0.05f, 0.95f);
                    corr_h[i] = std::clamp(base + 0.07f * std::cos(0.3f * x - 0.2f * y), 0.05f, 0.95f);
                    raw_h[i] = std::clamp(base - 0.04f * std::sin(0.2f * x + 0.3f * y), 0.05f, 0.95f);
                }
            }
        }
        const Tensor corr = Tensor::from_vector(corr_h, {1, 3, kH, kW}, Device::CUDA);
        const Tensor raw = Tensor::from_vector(raw_h, {1, 3, kH, kW}, Device::CUDA);
        const Tensor tgt = Tensor::from_vector(tgt_h, {1, 3, kH, kW}, Device::CUDA);

        LossWorkspaceArena arena_unmasked;
        const auto res_unmasked = blur_tolerant_loss(corr, raw, tgt, Tensor{}, 0.2f, 0.8f, arena_unmasked);
        const float loss_unmasked = res_unmasked.loss.cpu().to_vector()[0];
        const auto grad_unmasked_c = res_unmasked.grad_corrected.cpu().to_vector();
        const auto grad_unmasked_r = res_unmasked.raw->precomputed.cpu().to_vector();
        ASSERT_TRUE(std::isfinite(loss_unmasked));
        ASSERT_TRUE(std::ranges::all_of(grad_unmasked_c, [](const float v) { return std::isfinite(v); }));
        ASSERT_TRUE(std::ranges::all_of(grad_unmasked_r, [](const float v) { return std::isfinite(v); }));

        // All-ones mask with valid-padding denominator (3 channels * interior pixels) must match unmasked gradients.
        const Tensor ones_mask = Tensor::ones({1, kH, kW}, Device::CUDA, DataType::Float32);
        const float valid_denom = static_cast<float>(3 * (kH - 10) * (kW - 10));
        LossWorkspaceArena arena_ones;
        const auto res_ones = blur_tolerant_loss(corr, raw, tgt, ones_mask, 0.2f, 0.8f, arena_ones, valid_denom);
        const float loss_ones = res_ones.loss.cpu().to_vector()[0];
        const auto grad_ones_c = res_ones.grad_corrected.cpu().to_vector();
        const auto grad_ones_r = res_ones.raw->precomputed.cpu().to_vector();
        EXPECT_TRUE(std::isfinite(loss_ones));
        EXPECT_GT(loss_ones, 0.0f);
        for (int c = 0; c < 3; ++c) {
            for (int y = 10; y < kH - 10; ++y) {
                for (int x = 10; x < kW - 10; ++x) {
                    const size_t i = static_cast<size_t>((c * kH + y) * kW + x);
                    EXPECT_NEAR(grad_ones_c[i], grad_unmasked_c[i], 1e-5f);
                    EXPECT_NEAR(grad_ones_r[i], grad_unmasked_r[i], 1e-5f);
                }
            }
        }

        // Zero-masked upper half must receive zero gradient on every channel and nonzero gradient in kept half.
        std::vector<float> half_mask_h(kH * kW, 1.0f);
        for (int y = 0; y < kH / 2; ++y) {
            for (int x = 0; x < kW; ++x) {
                half_mask_h[static_cast<size_t>(y * kW + x)] = 0.0f;
            }
        }
        const Tensor half_mask = Tensor::from_vector(half_mask_h, {1, kH, kW}, Device::CUDA);
        LossWorkspaceArena arena_half;
        const auto res_half = blur_tolerant_loss(corr, raw, tgt, half_mask, 0.2f, 0.8f, arena_half);
        const auto grad_half_c = res_half.grad_corrected.cpu().to_vector();
        const auto grad_half_r = res_half.raw->precomputed.cpu().to_vector();
        float kept_abs_sum = 0.0f;
        for (int c = 0; c < 3; ++c) {
            for (int y = 0; y < kH; ++y) {
                for (int x = 0; x < kW; ++x) {
                    const size_t i = static_cast<size_t>((c * kH + y) * kW + x);
                    ASSERT_TRUE(std::isfinite(grad_half_c[i]));
                    ASSERT_TRUE(std::isfinite(grad_half_r[i]));
                    if (y < kH / 2) {
                        EXPECT_FLOAT_EQ(grad_half_c[i], 0.0f);
                        EXPECT_FLOAT_EQ(grad_half_r[i], 0.0f);
                    } else {
                        kept_abs_sum += std::fabs(grad_half_c[i]) + std::fabs(grad_half_r[i]);
                    }
                }
            }
        }
        EXPECT_GT(kept_abs_sum, 0.0f);
    }

    TEST(QuickWinsTest, GutValueOnlyGeometryGradStopsAlphaButPreservesDistortion) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        constexpr int kW = 32;
        constexpr int kH = 32;
        Camera cam(
            Tensor::eye(3, Device::CPU),
            Tensor::zeros({3}, Device::CPU),
            32.0f, 32.0f, 16.0f, 16.0f,
            Tensor{}, Tensor{},
            geosun::splat::core::CameraModelType::PINHOLE,
            "test.png",
            fs::path{},
            fs::path{},
            kW, kH,
            0, 0);

        // Two overlapping Gaussians in front of the camera so alpha < 1 and transmittance > 0.
        auto make_two_splats = []() {
            return SplatData(
                0,
                Tensor::from_vector({0.0f, 0.0f, 2.0f, 0.05f, 0.05f, 3.0f}, {2, 3}, Device::CUDA),
                Tensor::from_vector({0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, {2, 1, 3}, Device::CUDA),
                Tensor::empty({2, 0, 3}, Device::CUDA),
                Tensor::from_vector({-1.5f, -1.5f, -2.5f, -1.5f, -1.5f, -2.5f}, {2, 3}, Device::CUDA),
                Tensor::from_vector({0.996f, 0.087f, 0.0f, 0.0f, 0.996f, 0.0f, 0.087f, 0.0f}, {2, 4}, Device::CUDA),
                Tensor::from_vector({0.0f, 0.0f}, {2, 1}, Device::CUDA),
                1.0f);
        };

        auto bg = Tensor::zeros({3}, Device::CUDA);
        const Tensor zero_img = Tensor::zeros({3, kH, kW}, Device::CUDA);
        const Tensor zero_alpha = Tensor::zeros({kH, kW}, Device::CUDA);
        const Tensor one_depth = Tensor::ones({kH, kW}, Device::CUDA);
        const Tensor one_normal = Tensor::ones({3, kH, kW}, Device::CUDA);
        const Tensor one_depth_sq = Tensor::ones({kH, kW}, Device::CUDA);

        auto run_rgb_dn = [&](const Tensor& grad_depth_coupled,
                              const Tensor& grad_depth_vo,
                              const Tensor& grad_normal,
                              const Tensor& grad_depth_sq,
                              const Tensor& grad_median,
                              const bool value_only) {
            auto splats = make_two_splats();
            AdamOptimizer opt(splats, AdamConfig{});
            opt.allocate_gradients();
            opt.zero_grad(0);
            Tensor med = Tensor::zeros({kH, kW}, Device::CUDA);
            auto fwd = gsplat_rasterize_forward(
                cam, splats, bg, 0, 0, 0, 0, 1.0f,
                GsplatRenderMode::RGB_D_N, true, {}, {}, med.ptr<float>());
            EXPECT_TRUE(fwd.has_value()) << fwd.error();
            gsplat_rasterize_backward(
                fwd->second, zero_img, zero_alpha, splats, opt, {}, {}, {},
                grad_depth_coupled, grad_normal, 0.f, {}, {}, grad_depth_sq, -1,
                grad_median, {}, {}, grad_depth_vo, value_only);
            const auto opac = opt.get_grad(ParamType::Opacity).cpu().to_vector();
            const auto means = opt.get_grad(ParamType::Means).cpu().to_vector();
            const auto quats = opt.get_grad(ParamType::Rotation).cpu().to_vector();
            return std::tuple{opac, means, quats};
        };

        // 1) Baseline (value_only=false): external depth + normal + median gradients leak into v_opacities.
        {
            const auto [opac, means, quats] = run_rgb_dn(one_depth, Tensor{}, one_normal, Tensor{}, one_depth, false);
            EXPECT_GT(std::fabs(opac[0]) + std::fabs(opac[1]), 1e-4f);
            EXPECT_GT(std::fabs(means[2]) + std::fabs(means[5]), 1e-4f);
            EXPECT_GT(std::fabs(quats[0]) + std::fabs(quats[1]), 1e-4f);
        }

        // 2) Isolated (value_only=true): external depth/normal/median gradients stay completely off v_opacities,
        //    while means (depth/median) and quats (normal) gradients remain nonzero.
        {
            const auto [opac, means, quats] = run_rgb_dn(Tensor{}, one_depth, one_normal, Tensor{}, one_depth, true);
            EXPECT_FLOAT_EQ(opac[0], 0.0f);
            EXPECT_FLOAT_EQ(opac[1], 0.0f);
            EXPECT_GT(std::fabs(means[2]) + std::fabs(means[5]), 1e-4f);
            EXPECT_GT(std::fabs(quats[0]) + std::fabs(quats[1]) + std::fabs(quats[2]), 1e-4f);
        }

        // 3) Distortion channel stays coupled even when value_only=true.
        {
            const auto [opac, means, quats] = run_rgb_dn(one_depth, one_depth, one_normal, one_depth_sq, Tensor{}, true);
            (void)means;
            (void)quats;
            EXPECT_GT(std::fabs(opac[0]) + std::fabs(opac[1]), 1e-4f);
        }

        // 4) Expected-depth mode (RGB_ED) also obeys value_only_geometry_grad.
        {
            auto splats = make_two_splats();
            AdamOptimizer opt(splats, AdamConfig{});
            opt.allocate_gradients();
            opt.zero_grad(0);
            auto fwd = gsplat_rasterize_forward(
                cam, splats, bg, 0, 0, 0, 0, 1.0f,
                GsplatRenderMode::RGB_ED, true);
            ASSERT_TRUE(fwd.has_value()) << fwd.error();
            gsplat_rasterize_backward(
                fwd->second, zero_img, zero_alpha, splats, opt, {}, {}, {},
                one_depth, Tensor{}, 0.f, {}, {}, Tensor{}, -1,
                Tensor{}, {}, {}, Tensor{}, true);
            const auto opac = opt.get_grad(ParamType::Opacity).cpu().to_vector();
            const auto means = opt.get_grad(ParamType::Means).cpu().to_vector();
            EXPECT_FLOAT_EQ(opac[0], 0.0f);
            EXPECT_FLOAT_EQ(opac[1], 0.0f);
            EXPECT_GT(std::fabs(means[2]) + std::fabs(means[5]), 1e-4f);
        }
    }

    TEST(QuickWinsTest, BackwardFusedAosEligibilityHandlesDistortedPinholeAndFallback) {
        using namespace geosun::splat::training;

        int32_t dummy_vis = 0;
        gsplat_lfs::VisibleSplat dummy_vs{};
        float dummy_f = 0.0f;
        int32_t dummy_i = 0;

        GsplatRasterizeContext ctx{};
        ctx.vis_gids_ptr = &dummy_vis;
        ctx.visible_splats_ptr = &dummy_vs;
        ctx.means2d_ptr = &dummy_f;
        ctx.conics_ptr = &dummy_f;
        ctx.radii_ptr = &dummy_i;
        ctx.nnz = 64u;
        ctx.n_isects = 256;
        ctx.channels = 8u;
        ctx.tile_size = 16u;
        ctx.shutter_type = ::ShutterType::GLOBAL;
        ctx.camera_model = ::CameraModelType::PINHOLE;

        const bool splat_bwd_on = gsplat_lfs::use_splat_backward_env();
        EXPECT_EQ(gsplat_backward_will_use_fused_aos(ctx, false, true, false), splat_bwd_on);

        // Global-shutter distorted pinhole (OPENCV) is NOT eligible (must fall back to dense scratch).
        ctx.radial_ptr = &dummy_f;
        EXPECT_FALSE(gsplat_backward_will_use_fused_aos(ctx, false, true, false));
        ctx.radial_ptr = nullptr;

        // Rolling-shutter fisheye IS eligible.
        ctx.camera_model = ::CameraModelType::FISHEYE;
        ctx.shutter_type = ::ShutterType::ROLLING_LEFT_TO_RIGHT;
        ctx.shutter_viewmats_ptr = &dummy_f;
        EXPECT_EQ(gsplat_backward_will_use_fused_aos(ctx, true, true, false), splat_bwd_on);

        // Non-value-only extra depth at CDIM=8, stage_means=true, ORTHO, and n_isects==0 must reject.
        EXPECT_FALSE(gsplat_backward_will_use_fused_aos(ctx, true, false, false));
        EXPECT_FALSE(gsplat_backward_will_use_fused_aos(ctx, false, true, true));
        ctx.camera_model = ::CameraModelType::ORTHO;
        EXPECT_FALSE(gsplat_backward_will_use_fused_aos(ctx, false, true, false));
        ctx.camera_model = ::CameraModelType::FISHEYE;
        ctx.n_isects = 0;
        EXPECT_FALSE(gsplat_backward_will_use_fused_aos(ctx, false, true, false));
    }

} // namespace
