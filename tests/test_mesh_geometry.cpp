/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <gtest/gtest.h>

#include "core/camera.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "mesh/export/ply_writer.hpp"
#include "mesh/extraction/delaunay_surface.hpp"
#include "mesh/geometry/mesh_cleanup.hpp"
#include "mesh/geometry/mesh_hole_fill.hpp"
#include "mesh/geometry/mesh_simplify.hpp"
#include "mesh/mesh_settings.hpp"
#include "mesh/mesh_types.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "training/rasterization/gsplat_rasterizer.hpp"

#ifdef _MSC_VER
#pragma warning(push, 0)
#endif
#include "Delaunay_psm.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numbers>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

    namespace mesh = geosun::splat::mesh;

    TEST(MeshSettingsTest, PresetsAndValidation) {
        const mesh::SplatMeshSettings defaults;
        EXPECT_EQ(defaults.extract_max_width, 1280);
        EXPECT_EQ(defaults.texture_max_width, 2048);
        EXPECT_EQ(defaults.bisect_iters, 1);
        EXPECT_FLOAT_EQ(defaults.band_pixels, 4.0f);
        EXPECT_FLOAT_EQ(defaults.iso_level, 0.4f);
        EXPECT_FLOAT_EQ(defaults.camera_vote_iso, 0.5f);
        EXPECT_FLOAT_EQ(defaults.deep_weight, 0.01f);
        EXPECT_FLOAT_EQ(defaults.clean_threshold, 0.2f);
        EXPECT_TRUE(defaults.osgb_write_metadata);
        EXPECT_TRUE(defaults.validate().has_value());

        const auto high = mesh::SplatMeshSettings::from_preset(mesh::MeshQualityPreset::High);
        EXPECT_EQ(high.texture_max_width, 0);
        EXPECT_EQ(high.bisect_iters, 3);

        for (const auto preset : {
                 mesh::MeshQualityPreset::Fast,
                 mesh::MeshQualityPreset::Balanced,
                 mesh::MeshQualityPreset::High,
             }) {
            const auto s = mesh::SplatMeshSettings::from_preset(preset);
            EXPECT_TRUE(s.validate().has_value()) << "preset " << static_cast<int>(preset);
            EXPECT_EQ(s.preset, preset);
            EXPECT_LE(s.deep_weight, 1.0f);
            EXPECT_GT(s.deep_weight, 0.0f);
            EXPECT_GE(s.band_pixels, 3.0f);
        }

        {
            auto s = defaults;
            s.deep_weight = 4.0f;
            EXPECT_FALSE(s.validate().has_value());
        }
        {
            auto s = defaults;
            s.deep_weight = 0.0f;
            EXPECT_FALSE(s.validate().has_value());
        }
        for (const float bad_vote_iso : {0.0f, -0.2f, 1.0f, 1.5f, std::numeric_limits<float>::quiet_NaN()}) {
            auto s = defaults;
            s.camera_vote_iso = bad_vote_iso;
            EXPECT_FALSE(s.validate().has_value()) << "camera_vote_iso=" << bad_vote_iso;
        }

        {
            auto s = defaults;
            s.voxel_size = -0.01f;
            EXPECT_FALSE(s.validate().has_value());
        }
        {
            auto s = defaults;
            s.max_range = -1.0f;
            EXPECT_FALSE(s.validate().has_value());
        }
        {
            auto s = defaults;
            s.extract_max_width = -1;
            EXPECT_FALSE(s.validate().has_value());
        }
        {
            auto s = defaults;
            s.texture_max_width = -1;
            EXPECT_FALSE(s.validate().has_value());
        }
        for (const int bad_size : {0, 128, 300, 1000, 16384, -2048}) {
            auto s = defaults;
            s.texture_size = bad_size;
            EXPECT_FALSE(s.validate().has_value()) << "texture_size=" << bad_size;
        }
        for (const int good_size : {256, 512, 1024, 2048, 4096, 8192}) {
            auto s = defaults;
            s.texture_size = good_size;
            EXPECT_TRUE(s.validate().has_value()) << "texture_size=" << good_size;
        }
        {
            auto s = defaults;
            s.tile_size = -10.0f;
            EXPECT_FALSE(s.validate().has_value());
        }
        {
            auto s = defaults;
            s.texel_size = -0.05f;
            EXPECT_FALSE(s.validate().has_value());
        }
    }

    void assert_all_tets_positively_oriented(
        GEO::Delaunay* delaunay,
        const std::vector<double>& pts) {
        for (GEO::index_t c = 0; c < delaunay->nb_cells(); ++c) {
            const GEO::index_t v0 = delaunay->cell_vertex(c, 0);
            const GEO::index_t v1 = delaunay->cell_vertex(c, 1);
            const GEO::index_t v2 = delaunay->cell_vertex(c, 2);
            const GEO::index_t v3 = delaunay->cell_vertex(c, 3);
            ASSERT_NE(v0, GEO::NO_INDEX);
            ASSERT_NE(v1, GEO::NO_INDEX);
            ASSERT_NE(v2, GEO::NO_INDEX);
            ASSERT_NE(v3, GEO::NO_INDEX);
            const GEO::Sign s = GEO::PCK::orient_3d(
                &pts[static_cast<size_t>(v0) * 3],
                &pts[static_cast<size_t>(v1) * 3],
                &pts[static_cast<size_t>(v2) * 3],
                &pts[static_cast<size_t>(v3) * 3]);
            EXPECT_EQ(s, GEO::POSITIVE) << "cell " << c;
        }
    }

    std::size_t count_referenced_vertices(GEO::Delaunay* delaunay) {
        std::unordered_set<GEO::index_t> used;
        for (GEO::index_t c = 0; c < delaunay->nb_cells(); ++c) {
            for (GEO::index_t lv = 0; lv < 4; ++lv) {
                used.insert(delaunay->cell_vertex(c, lv));
            }
        }
        return used.size();
    }

    TEST(GeogramDelaunayTest, DegenerateAndLargeOffset) {
        mesh::ensure_geogram_initialized();

        // (a) 1,000 strictly coplanar points on z = 15000.0 + 100 off-plane points
        // shifted around (15000, -12000, 300).
        {
            std::vector<double> pts;
            pts.reserve(1100 * 3);
            for (int iy = 0; iy < 25; ++iy) {
                for (int ix = 0; ix < 40; ++ix) {
                    pts.push_back(15000.0 + static_cast<double>(ix) * 0.5);
                    pts.push_back(-12000.0 + static_cast<double>(iy) * 0.5);
                    pts.push_back(15000.0);
                }
            }
            std::mt19937_64 rng(20261225ULL);
            std::uniform_real_distribution<double> xy_dist(0.0, 20.0);
            std::uniform_real_distribution<double> z_dist(0.1, 5.0);
            for (int i = 0; i < 100; ++i) {
                pts.push_back(15000.0 + xy_dist(rng));
                pts.push_back(-12000.0 + xy_dist(rng));
                pts.push_back(300.0 + z_dist(rng));
            }
            const auto n = static_cast<GEO::index_t>(pts.size() / 3);
            ASSERT_EQ(n, 1100u);

            GEO::Delaunay_var delaunay = GEO::Delaunay::create(3, "BDEL");
            ASSERT_NE(delaunay.get(), nullptr);
            delaunay->set_keeps_infinite(false);
            delaunay->set_vertices(n, pts.data());

            EXPECT_GT(delaunay->nb_cells(), 0u);
            EXPECT_EQ(count_referenced_vertices(delaunay.get()), static_cast<std::size_t>(n));
            assert_all_tets_positively_oriented(delaunay.get(), pts);
        }

        // (b) 200 cospherical points on a 10 m sphere (Fibonacci lattice).
        {
            constexpr int kCount = 200;
            constexpr double kRadius = 10.0;
            const double golden_angle = std::numbers::pi * (3.0 - std::sqrt(5.0));
            std::vector<double> pts;
            pts.reserve(kCount * 3);
            for (int i = 0; i < kCount; ++i) {
                const double y = 1.0 - (2.0 * (static_cast<double>(i) + 0.5)) / static_cast<double>(kCount);
                const double r = std::sqrt(std::max(0.0, 1.0 - y * y));
                const double theta = golden_angle * static_cast<double>(i);
                pts.push_back(kRadius * r * std::cos(theta));
                pts.push_back(kRadius * y);
                pts.push_back(kRadius * r * std::sin(theta));
            }

            GEO::Delaunay_var delaunay = GEO::Delaunay::create(3, "BDEL");
            ASSERT_NE(delaunay.get(), nullptr);
            delaunay->set_keeps_infinite(false);
            delaunay->set_vertices(kCount, pts.data());

            EXPECT_GT(delaunay->nb_cells(), 0u);
            EXPECT_EQ(count_referenced_vertices(delaunay.get()), static_cast<std::size_t>(kCount));
            assert_all_tets_positively_oriented(delaunay.get(), pts);
        }

        // (c) Duplicate vertices (cube corners + interior point duplicated 3x).
        {
            const std::vector<double> base = {
                0.0, 0.0, 0.0,
                1.0, 0.0, 0.0,
                0.0, 1.0, 0.0,
                1.0, 1.0, 0.0,
                0.0, 0.0, 1.0,
                1.0, 0.0, 1.0,
                0.0, 1.0, 1.0,
                1.0, 1.0, 1.0,
                0.5, 0.5, 0.5,
            };
            std::vector<double> pts;
            for (int rep = 0; rep < 3; ++rep) {
                pts.insert(pts.end(), base.begin(), base.end());
            }
            const auto n = static_cast<GEO::index_t>(pts.size() / 3);

            GEO::Delaunay_var delaunay = GEO::Delaunay::create(3, "BDEL");
            ASSERT_NE(delaunay.get(), nullptr);
            delaunay->set_keeps_infinite(false);
            delaunay->set_vertices(n, pts.data());

            EXPECT_GT(delaunay->nb_cells(), 0u);
            assert_all_tets_positively_oriented(delaunay.get(), pts);
        }

        // (d) Purely coplanar points -> 0 finite tets cleanly without hanging.
        {
            std::vector<double> pts;
            pts.reserve(100 * 3);
            for (int iy = 0; iy < 10; ++iy) {
                for (int ix = 0; ix < 10; ++ix) {
                    pts.push_back(static_cast<double>(ix));
                    pts.push_back(static_cast<double>(iy));
                    pts.push_back(42.0);
                }
            }
            const auto n = static_cast<GEO::index_t>(pts.size() / 3);

            GEO::Delaunay_var delaunay = GEO::Delaunay::create(3, "BDEL");
            ASSERT_NE(delaunay.get(), nullptr);
            delaunay->set_keeps_infinite(false);
            delaunay->set_vertices(n, pts.data());

            EXPECT_EQ(delaunay->nb_cells(), 0u);
        }
    }

    bool has_cuda_device() {
        int count = 0;
        return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    }

    geosun::splat::core::SplatData make_band_test_splat(
        const std::vector<float>& means,
        const std::vector<float>& scales,
        const std::vector<float>& rots,
        const std::vector<float>& opacities) {
        using namespace geosun::splat::core;
        const size_t n = opacities.size();
        const std::vector<float> sh0(n * 3, 0.0f);
        return SplatData(
            0,
            Tensor::from_vector(means, {n, 3}, Device::CUDA),
            Tensor::from_vector(sh0, {n, 1, 3}, Device::CUDA),
            Tensor::empty({n, 0, 3}, Device::CUDA),
            Tensor::from_vector(scales, {n, 3}, Device::CUDA),
            Tensor::from_vector(rots, {n, 4}, Device::CUDA),
            Tensor::from_vector(opacities, {n, 1}, Device::CUDA),
            1.0f);
    }

    float band_occupancy(const float c0, const float c1, const float z) {
        const float e = std::max(c0 + c1 * z, 0.0f);
        return 1.0f - std::exp(-(e * e));
    }

    float band_half_crossing(const float c0, const float c1) {
        const float target = std::sqrt(-std::log(0.5f));
        return (target - c0) / c1;
    }

    // Quaternion (w, x, y, z) rotating +Z onto unit normal (nx, ny, nz).
    std::array<float, 4> quat_from_z_to(const float nx, const float ny, const float nz) {
        const float dot = nz;
        if (dot > 0.9999f) {
            return {1.0f, 0.0f, 0.0f, 0.0f};
        }
        if (dot < -0.9999f) {
            return {0.0f, 1.0f, 0.0f, 0.0f};
        }
        const float qw = 1.0f + dot;
        const float qx = -ny;
        const float qy = nx;
        const float qz = 0.0f;
        const float inv = 1.0f / std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
        return {qw * inv, qx * inv, qy * inv, qz * inv};
    }

    struct BandRenderResult {
        geosun::splat::training::RenderOutput output;
        void* colors_ptr = nullptr;
        void* dirs_ptr = nullptr;
    };

    BandRenderResult run_band_forward(
        geosun::splat::core::Camera& cam,
        geosun::splat::core::SplatData& model) {
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;
        Tensor bg = Tensor::zeros({3}, Device::CUDA);
        auto res = gsplat_rasterize_forward(
            cam, model, bg, 0, 0, 0, 0,
            1.0f, GsplatRenderMode::BAND, /*use_gut=*/true,
            {}, {}, nullptr, 8, /*enable_sb=*/false);
        EXPECT_TRUE(res.has_value()) << (res ? "" : res.error());
        BandRenderResult out;
        if (res.has_value()) {
            out.colors_ptr = res->second.colors_ptr;
            out.dirs_ptr = res->second.dirs_ptr;
            const cudaStream_t stream = res->second.stream;
            auto& arena = GlobalArenaManager::instance().get_arena();
            arena.end_frame(res->second.frame_id, stream);
            out.output = std::move(res->first);
        }
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return out;
    }

    TEST(BandRasterizerTest, SingleAndTwoLayerSlab) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        namespace fs = std::filesystem;

        constexpr int kW = 64;
        constexpr int kH = 64;
        const Tensor R = Tensor::eye(3, Device::CPU);
        const Tensor T = Tensor::zeros({3}, Device::CPU);
        Camera cam(R, T, 60.0f, 60.0f, 32.0f, 32.0f,
                   Tensor{}, Tensor{}, geosun::splat::core::CameraModelType::PINHOLE,
                   "band_pinhole", fs::path{}, fs::path{}, kW, kH, 200, 0);

        auto pix_val = [&](const std::vector<float>& img, const int ch, const int y, const int x) {
            return img[static_cast<size_t>(ch * kH * kW + y * kW + x)];
        };

        // (a) Two opaque walls at z = 2.0 m and z = 4.0 m.
        auto model_two_opaque = make_band_test_splat(
            {0.0f, 0.0f, 2.0f,
             0.0f, 0.0f, 4.0f},
            {std::log(0.35f), std::log(0.35f), std::log(0.04f),
             std::log(0.35f), std::log(0.35f), std::log(0.04f)},
            {1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f},
            {10.0f, 10.0f});
        auto r1 = run_band_forward(cam, model_two_opaque);
        ASSERT_TRUE(r1.output.image.is_valid());
        ASSERT_EQ(r1.output.image.ndim(), 3u);
        EXPECT_EQ(r1.output.image.shape()[0], 3u);
        EXPECT_EQ(r1.output.image.shape()[1], static_cast<size_t>(kH));
        EXPECT_EQ(r1.output.image.shape()[2], static_cast<size_t>(kW));
        EXPECT_EQ(r1.colors_ptr, nullptr);
        EXPECT_EQ(r1.dirs_ptr, nullptr);

        const auto img1 = r1.output.image.cpu().contiguous().to_vector();
        const float m0 = pix_val(img1, 0, 32, 32);
        const float c0 = pix_val(img1, 1, 32, 32);
        const float c1 = pix_val(img1, 2, 32, 32);
        EXPECT_GT(m0, 0.99f);
        EXPECT_GT(c1, 0.0f);
        EXPECT_LT(band_occupancy(c0, c1, 1.85f), 0.05f);
        EXPECT_GT(band_occupancy(c0, c1, 2.05f), 0.95f);
        EXPECT_NEAR(band_half_crossing(c0, c1), 1.96f, 0.05f);

        EXPECT_EQ(pix_val(img1, 0, 0, 0), 0.0f);
        EXPECT_EQ(pix_val(img1, 1, 0, 0), 0.0f);
        EXPECT_EQ(pix_val(img1, 2, 0, 0), 0.0f);

        // (b) Semi-opaque front wall (alpha ~ 0.65 >= 0.5) at z = 2.0 m + opaque back wall at z = 4.0 m:
        //     band_Tstop must latch and isolate the back wall.
        auto model_tstop = make_band_test_splat(
            {0.0f, 0.0f, 2.0f,
             0.0f, 0.0f, 4.0f},
            {std::log(0.35f), std::log(0.35f), std::log(0.04f),
             std::log(0.35f), std::log(0.35f), std::log(0.04f)},
            {1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f},
            {0.62f, 10.0f});
        auto r_tstop = run_band_forward(cam, model_tstop);
        const auto img_tstop = r_tstop.output.image.cpu().contiguous().to_vector();
        const float ts_m0 = pix_val(img_tstop, 0, 32, 32);
        const float ts_c0 = pix_val(img_tstop, 1, 32, 32);
        const float ts_c1 = pix_val(img_tstop, 2, 32, 32);
        EXPECT_GT(ts_m0, 0.55f);
        EXPECT_LT(ts_m0, 0.75f);
        EXPECT_GT(ts_c1, 0.0f);
        EXPECT_NEAR(band_half_crossing(ts_c0, ts_c1), 1.96f, 0.08f);

        // (c) Center-vs-entry depth inversion must not prematurely latch band_Tstop:
        //     Splat 0: center 2.00, scale_z 0.01 -> zb = 1.99, alpha ~ 0.30 (T: 1.0 -> 0.70)
        //     Splat 1: center 2.02, scale_z 0.20 -> zb = 1.82, alpha ~ 0.30 (T: 0.70 -> 0.49)
        //     Splat 2: center 2.03, scale_z 0.01 -> zb = 2.02 <= 1.02 * 1.99 (2.0298), alpha ~ 0.90
        //     If band_zmax regressed to 1.82, splat 2 would be cut off and m0 would stay ~0.51.
        auto model_inversion = make_band_test_splat(
            {0.0f, 0.0f, 2.00f,
             0.0f, 0.0f, 2.02f,
             0.0f, 0.0f, 2.03f},
            {std::log(0.35f), std::log(0.35f), std::log(0.01f),
             std::log(0.35f), std::log(0.35f), std::log(0.20f),
             std::log(0.35f), std::log(0.35f), std::log(0.01f)},
            {1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f},
            {-0.847f, -0.847f, 2.2f});
        auto r_inv = run_band_forward(cam, model_inversion);
        const auto img_inv = r_inv.output.image.cpu().contiguous().to_vector();
        EXPECT_GT(pix_val(img_inv, 0, 32, 32), 0.90f);

        // (d) Consecutive BAND calls must return non-aliased [3, H, W] output tensors.
        auto model_far = make_band_test_splat(
            {0.0f, 0.0f, 5.0f},
            {std::log(0.50f), std::log(0.50f), std::log(0.04f)},
            {1.0f, 0.0f, 0.0f, 0.0f},
            {10.0f});
        auto r2 = run_band_forward(cam, model_far);
        EXPECT_NE(r1.output.image.data_ptr(), r2.output.image.data_ptr());
        const auto img1_after = r1.output.image.cpu().contiguous().to_vector();
        const auto img2 = r2.output.image.cpu().contiguous().to_vector();
        EXPECT_NEAR(band_half_crossing(pix_val(img1_after, 1, 32, 32), pix_val(img1_after, 2, 32, 32)),
                    1.96f, 0.05f);
        EXPECT_NEAR(band_half_crossing(pix_val(img2, 1, 32, 32), pix_val(img2, 2, 32, 32)),
                    4.96f, 0.05f);
    }

    TEST(BandRasterizerTest, FisheyeCameraParity) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        namespace fs = std::filesystem;

        constexpr int kW = 64;
        constexpr int kH = 64;
        constexpr int kCount = 4096;
        constexpr float kRadius = 3.0f;
        constexpr float kScaleT = 0.14f;
        constexpr float kScaleR = 0.03f;
        const float golden_angle = std::numbers::pi_v<float> * (3.0f - std::sqrt(5.0f));

        std::vector<float> means;
        std::vector<float> scales;
        std::vector<float> rots;
        std::vector<float> opacities;
        means.reserve(kCount * 3);
        scales.reserve(kCount * 3);
        rots.reserve(kCount * 4);
        opacities.reserve(kCount);

        for (int i = 0; i < kCount; ++i) {
            const float y = 1.0f - (2.0f * (static_cast<float>(i) + 0.5f)) / static_cast<float>(kCount);
            const float r_xy = std::sqrt(std::max(0.0f, 1.0f - y * y));
            const float theta = golden_angle * static_cast<float>(i);
            const float nx = r_xy * std::cos(theta);
            const float ny = y;
            const float nz = r_xy * std::sin(theta);
            means.push_back(kRadius * nx);
            means.push_back(kRadius * ny);
            means.push_back(kRadius * nz);
            scales.push_back(std::log(kScaleT));
            scales.push_back(std::log(kScaleT));
            scales.push_back(std::log(kScaleR));
            const auto q = quat_from_z_to(nx, ny, nz);
            rots.insert(rots.end(), q.begin(), q.end());
            opacities.push_back(10.0f);
        }

        auto model = make_band_test_splat(means, scales, rots, opacities);
        const Tensor R = Tensor::eye(3, Device::CPU);
        const Tensor T = Tensor::zeros({3}, Device::CPU);
        const Tensor radial = Tensor::from_vector({-0.04f, 0.01f, 0.0f, 0.0f}, {4}, Device::CPU);
        Camera cam(R, T, 28.0f, 28.0f, 32.0f, 32.0f,
                   radial, Tensor{}, geosun::splat::core::CameraModelType::FISHEYE,
                   "band_fisheye", fs::path{}, fs::path{}, kW, kH, 201, 0);

        auto res = run_band_forward(cam, model);
        ASSERT_TRUE(res.output.image.is_valid());
        ASSERT_EQ(res.output.image.shape()[0], 3u);
        const auto img = res.output.image.cpu().contiguous().to_vector();
        auto pix_val = [&](const int ch, const int y, const int x) {
            return img[static_cast<size_t>(ch * kH * kW + y * kW + x)];
        };

        const std::vector<std::pair<int, int>> probes = {
            {32, 32},
            {32, 16},
            {32, 48},
            {16, 32},
            {48, 32},
            {20, 20},
        };
        for (const auto& [py, px] : probes) {
            const float m0 = pix_val(0, py, px);
            const float c0 = pix_val(1, py, px);
            const float c1 = pix_val(2, py, px);
            EXPECT_GT(m0, 0.99f) << "pixel (" << px << "," << py << ")";
            EXPECT_GT(c1, 0.0f) << "pixel (" << px << "," << py << ")";
            const float r_cross = band_half_crossing(c0, c1);
            EXPECT_NEAR(r_cross, kRadius - kScaleR, 0.10f)
                << "pixel (" << px << "," << py << ") must report radial distance ~3.0 m, not pinhole z";
        }
    }

    struct DirectedEdgeKey {
        std::uint32_t a = 0;
        std::uint32_t b = 0;
        bool operator==(const DirectedEdgeKey&) const = default;
    };

    struct DirectedEdgeHash {
        std::size_t operator()(const DirectedEdgeKey& e) const noexcept {
            return std::hash<std::uint64_t>{}(
                (static_cast<std::uint64_t>(e.a) << 32u) | static_cast<std::uint64_t>(e.b));
        }
    };

    std::array<std::uint32_t, 3> canonical_face(const glm::uvec3& f) {
        std::array<std::uint32_t, 3> s = {f.x, f.y, f.z};
        std::sort(s.begin(), s.end());
        return s;
    }

    double mesh_surface_area(const mesh::TriangleMesh& m) {
        double area = 0.0;
        for (const auto& f : m.faces) {
            const glm::dvec3 a(m.vertices[f.x]);
            const glm::dvec3 b(m.vertices[f.y]);
            const glm::dvec3 c(m.vertices[f.z]);
            area += 0.5 * glm::length(glm::cross(b - a, c - a));
        }
        return area;
    }

    TEST(MarchingTetsTest, All16CasesManifoldAndOutwardWinding) {
        mesh::ensure_geogram_initialized();

        const std::vector<std::array<glm::dvec3, 4>> tets = {
            // Canonical positive tet
            {glm::dvec3(0.0, 0.0, 0.0), glm::dvec3(1.0, 0.0, 0.0),
             glm::dvec3(0.0, 1.0, 0.0), glm::dvec3(0.0, 0.0, 1.0)},
            // Rotated/skewed positive tet
            {glm::dvec3(1.2, -0.5, 0.3), glm::dvec3(2.8, -0.1, 0.7),
             glm::dvec3(1.5, 1.1, 0.2), glm::dvec3(1.4, 0.1, 2.0)},
        };

        for (std::size_t ti = 0; ti < tets.size(); ++ti) {
            const auto& tv = tets[ti];
            const std::vector<glm::dvec3> pts(tv.begin(), tv.end());
            const std::vector<glm::uvec4> tet_idx = {glm::uvec4(0u, 1u, 2u, 3u)};
            ASSERT_EQ(GEO::PCK::orient_3d(
                          &pts[0].x, &pts[1].x, &pts[2].x, &pts[3].x),
                      GEO::POSITIVE)
                << "tet " << ti;

            std::array<mesh::TriangleMesh, 16> outputs;
            for (std::uint32_t mask = 0; mask < 16u; ++mask) {
                std::vector<float> occ(4u, 0.0f);
                for (std::uint32_t k = 0; k < 4u; ++k) {
                    occ[k] = ((mask & (1u << k)) != 0u) ? 1.0f : 0.0f;
                }
                mesh::extract_marching_tets(pts, tet_idx, occ, {}, 0.5f, outputs[mask]);
            }

            EXPECT_TRUE(outputs[0].faces.empty());
            EXPECT_TRUE(outputs[15].faces.empty());

            for (std::uint32_t mask = 1u; mask < 15u; ++mask) {
                const auto& m = outputs[mask];
                ASSERT_FALSE(m.faces.empty()) << "tet=" << ti << " mask=" << mask;

                glm::dvec3 avg_open(0.0);
                glm::dvec3 avg_solid(0.0);
                int n_open = 0;
                int n_solid = 0;
                for (std::uint32_t k = 0; k < 4u; ++k) {
                    if ((mask & (1u << k)) != 0u) {
                        avg_solid += pts[k];
                        ++n_solid;
                    } else {
                        avg_open += pts[k];
                        ++n_open;
                    }
                }
                avg_open /= static_cast<double>(n_open);
                avg_solid /= static_cast<double>(n_solid);
                const glm::dvec3 toward_open = avg_open - avg_solid;

                for (const auto& f : m.faces) {
                    const glm::dvec3 a(m.vertices[f.x]);
                    const glm::dvec3 b(m.vertices[f.y]);
                    const glm::dvec3 c(m.vertices[f.z]);
                    const glm::dvec3 n = glm::cross(b - a, c - a);
                    ASSERT_GT(glm::length(n), 1e-6) << "tet=" << ti << " mask=" << mask;
                    EXPECT_GT(glm::dot(n, toward_open), 0.0)
                        << "tet=" << ti << " mask=" << mask << " normal must point toward open side";
                    const glm::dvec3 tri_center = (a + b + c) / 3.0;
                    for (std::uint32_t k = 0; k < 4u; ++k) {
                        const double side = glm::dot(n, pts[k] - tri_center);
                        if ((mask & (1u << k)) != 0u) {
                            EXPECT_LT(side, 0.0) << "tet=" << ti << " mask=" << mask << " solid corner " << k;
                        } else {
                            EXPECT_GT(side, 0.0) << "tet=" << ti << " mask=" << mask << " open corner " << k;
                        }
                    }
                }

                // Quad cases must emit 2 triangles traversing the shared diagonal in opposite directions.
                if (mask == 3u || mask == 5u || mask == 6u ||
                    mask == 9u || mask == 10u || mask == 12u) {
                    ASSERT_EQ(m.faces.size(), 2u) << "tet=" << ti << " mask=" << mask;
                    std::unordered_map<std::uint64_t, std::vector<DirectedEdgeKey>> undirected;
                    for (const auto& f : m.faces) {
                        const std::uint32_t v[3] = {f.x, f.y, f.z};
                        for (int e = 0; e < 3; ++e) {
                            const std::uint32_t u = v[e];
                            const std::uint32_t w = v[(e + 1) % 3];
                            undirected[mesh::edge_key(u, w)].push_back({u, w});
                        }
                    }
                    int shared_count = 0;
                    for (const auto& [k, dirs] : undirected) {
                        (void)k;
                        if (dirs.size() == 2u) {
                            ++shared_count;
                            EXPECT_EQ(dirs[0].a, dirs[1].b) << "tet=" << ti << " mask=" << mask;
                            EXPECT_EQ(dirs[0].b, dirs[1].a) << "tet=" << ti << " mask=" << mask;
                        } else {
                            EXPECT_EQ(dirs.size(), 1u);
                        }
                    }
                    EXPECT_EQ(shared_count, 1) << "tet=" << ti << " mask=" << mask;
                }
            }

            // Complementary pairs must emit opposite normals.
            for (std::uint32_t mask = 1u; mask <= 7u; ++mask) {
                const std::uint32_t comp = 15u ^ mask;
                const auto& a = outputs[mask];
                const auto& b = outputs[comp];
                ASSERT_EQ(a.faces.size(), b.faces.size()) << "tet=" << ti << " mask=" << mask;
                glm::dvec3 na(0.0);
                glm::dvec3 nb(0.0);
                for (const auto& f : a.faces) {
                    na += glm::cross(glm::dvec3(a.vertices[f.y]) - glm::dvec3(a.vertices[f.x]),
                                     glm::dvec3(a.vertices[f.z]) - glm::dvec3(a.vertices[f.x]));
                }
                for (const auto& f : b.faces) {
                    nb += glm::cross(glm::dvec3(b.vertices[f.y]) - glm::dvec3(b.vertices[f.x]),
                                     glm::dvec3(b.vertices[f.z]) - glm::dvec3(b.vertices[f.x]));
                }
                const double cos_ab = glm::dot(glm::normalize(na), glm::normalize(nb));
                EXPECT_LT(cos_ab, -0.9999) << "tet=" << ti << " mask=" << mask << " vs " << comp;
            }
        }
    }

    TEST(MeshCleanupTest, ScaleInvariantDegenerateDrop) {
        mesh::TriangleMesh m;
        auto add_tri = [&](const glm::vec3& p0, const glm::vec3& p1, const glm::vec3& p2) {
            const auto base = static_cast<std::uint32_t>(m.vertices.size());
            m.vertices.push_back(p0);
            m.vertices.push_back(p1);
            m.vertices.push_back(p2);
            m.faces.emplace_back(base, base + 1u, base + 2u);
        };

        // Two anchor triangles spanning 1000 m.
        add_tri({0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f});
        add_tri({1000.0f, 1000.0f, 0.0f}, {1001.0f, 1000.0f, 0.0f}, {1000.0f, 1001.0f, 0.0f});

        // 10 healthy equilateral triangles with 2 cm edges near (500, 500, 0).
        constexpr float kEdge = 0.02f;
        const float h = kEdge * std::sqrt(3.0f) * 0.5f;
        for (int i = 0; i < 10; ++i) {
            const float ox = 500.0f + static_cast<float>(i) * 0.1f;
            add_tri({ox, 500.0f, 0.0f}, {ox + kEdge, 500.0f, 0.0f}, {ox + 0.5f * kEdge, 500.0f + h, 0.0f});
        }

        // 5 truly degenerate / near-zero-area slivers.
        for (int i = 0; i < 5; ++i) {
            const float ox = 502.0f + static_cast<float>(i) * 0.1f;
            add_tri({ox, 500.0f, 0.0f}, {ox + 0.02f, 500.0f, 0.0f}, {ox + 0.01f, 500.0f + 1e-7f, 0.0f});
        }

        ASSERT_EQ(m.faces.size(), 17u);
        const std::size_t dropped = mesh::drop_degenerate_faces(m, kEdge);
        EXPECT_EQ(dropped, 5u);
        EXPECT_EQ(m.faces.size(), 12u);
    }

    mesh::TriangleMesh make_planar_strip_for_seam(const int axis, const float spike) {
        // Builds a planar quad split into 4 triangles meeting at a center vertex plus
        // one short interior edge along tangent axis 1.
        auto map_pt = [axis](const float u, const float v, const float w) -> glm::vec3 {
            glm::vec3 p(0.0f);
            p[(axis + 1) % 3] = u;
            p[(axis + 2) % 3] = v;
            p[axis] = w;
            return p;
        };

        mesh::TriangleMesh m;
        m.vertices = {
            map_pt(0.0f, 0.0f, 0.0f),   // 0
            map_pt(1.0f, 0.0f, 0.0f),   // 1
            map_pt(1.0f, 1.0f, 0.0f),   // 2
            map_pt(0.0f, 1.0f, 0.0f),   // 3
            map_pt(0.48f, 0.50f, 0.0f), // 4 (short edge to 5)
            map_pt(0.52f, 0.50f, spike),// 5 (spikes along `axis` when spike != 0)
        };
        m.faces = {
            {0u, 1u, 5u},
            {1u, 2u, 5u},
            {2u, 4u, 5u},
            {2u, 3u, 4u},
            {3u, 0u, 4u},
            {0u, 5u, 4u},
        };
        return m;
    }

    TEST(MeshCleanupTest, ThinPieceSeamsHorizontalAndVertical) {
        // Flat XY floor (normal = +Z, axis = 2) and vertical XZ wall (normal = +Y, axis = 1).
        for (const int axis : {2, 1}) {
            // In-plane collapse must be accepted.
            {
                auto flat = make_planar_strip_for_seam(axis, 0.0f);
                const std::size_t before_faces = flat.faces.size();
                const std::size_t collapses = mesh::thin_piece_seams(
                    flat, axis, /*max_edge_len=*/0.1f, /*plane_tol=*/1e-3f);
                EXPECT_GE(collapses, 1u) << "axis=" << axis;
                EXPECT_LT(flat.faces.size(), before_faces) << "axis=" << axis;

                // All surviving triangles must retain right-handed normal strictly along +axis.
                const int a1 = (axis + 1) % 3;
                const int a2 = (axis + 2) % 3;
                for (const auto& f : flat.faces) {
                    const glm::vec3 e1 = flat.vertices[f.y] - flat.vertices[f.x];
                    const glm::vec3 e2 = flat.vertices[f.z] - flat.vertices[f.x];
                    const float n_axis = e1[a1] * e2[a2] - e1[a2] * e2[a1];
                    EXPECT_GT(n_axis, 0.0f) << "axis=" << axis;
                }
            }

            // Out-of-plane spike collapse must be rejected.
            {
                auto spiked = make_planar_strip_for_seam(axis, 0.5f);
                const std::size_t before_faces = spiked.faces.size();
                EXPECT_FALSE(mesh::seam_collapse_preserves_plane(
                    spiked.vertices[4], spiked.vertices[5], spiked.vertices[2],
                    axis, /*normal_cos_min=*/0.9f, /*plane_tol=*/1e-3f))
                    << "axis=" << axis;
                // Also rejected even with loose plane_tol via the cross-product normal check.
                EXPECT_FALSE(mesh::seam_collapse_preserves_plane(
                    spiked.vertices[4], spiked.vertices[5], spiked.vertices[2],
                    axis, /*normal_cos_min=*/0.9f, /*plane_tol=*/10.0f))
                    << "axis=" << axis;
                const std::size_t collapses = mesh::thin_piece_seams(
                    spiked, axis, /*max_edge_len=*/0.1f, /*plane_tol=*/1e-3f);
                EXPECT_EQ(collapses, 0u) << "axis=" << axis;
                EXPECT_EQ(spiked.faces.size(), before_faces) << "axis=" << axis;
            }
        }
    }

    TEST(MeshCleanupTest, ThinPieceSeamsChainedCollapseValidatesInheritedFaces) {
        // Builds a manifold planar patch with chained short edges w(0)->u(1)->v(2)
        // (both length 0.05). All of u's original incident faces degenerate during
        // w->u or u->v, while inherited face f0=(w, a, b) stays positive for w->u
        // and flips negative if u->v runs.
        for (const int axis : {2, 1}) {
            auto map_pt = [axis](const float s, const float t, const float n) -> glm::vec3 {
                glm::vec3 p(0.0f);
                p[(axis + 1) % 3] = s;
                p[(axis + 2) % 3] = t;
                p[axis] = n;
                return p;
            };

            mesh::TriangleMesh m;
            m.vertices = {
                map_pt(0.44f, 0.50f, 0.0f), // 0: w (interior)
                map_pt(0.49f, 0.50f, 0.0f), // 1: u (interior)
                map_pt(0.54f, 0.50f, 0.0f), // 2: v (boundary)
                map_pt(0.52f, 0.56f, 0.0f), // 3: a (boundary)
                map_pt(0.52f, 0.70f, 0.0f), // 4: b (boundary)
                map_pt(0.49f, 0.30f, 0.0f), // 5: c (boundary)
                map_pt(0.35f, 0.50f, 0.0f), // 6: d (boundary)
            };
            m.faces = {
                {0u, 3u, 4u}, // f0: inherited from w; flips if u->v runs
                {0u, 1u, 3u}, // f1: degenerates on w->u
                {1u, 2u, 3u}, // f2: degenerates on u->v
                {0u, 5u, 1u}, // f3: degenerates on w->u
                {1u, 5u, 2u}, // f4: degenerates on u->v
                {0u, 4u, 6u}, // f5: keeps w interior
                {0u, 6u, 5u}, // f6: keeps w interior
            };

            const std::size_t collapses = mesh::thin_piece_seams(
                m, axis, /*max_edge_len=*/0.06f, /*plane_tol=*/1e-3f);
            EXPECT_EQ(collapses, 1u) << "axis=" << axis << " (w->u allowed, u->v must be rejected)";
            EXPECT_EQ(m.faces.size(), 5u) << "axis=" << axis;

            const int a1 = (axis + 1) % 3;
            const int a2 = (axis + 2) % 3;
            for (const auto& f : m.faces) {
                const glm::vec3 e1 = m.vertices[f.y] - m.vertices[f.x];
                const glm::vec3 e2 = m.vertices[f.z] - m.vertices[f.x];
                const float n_axis = e1[a1] * e2[a2] - e1[a2] * e2[a1];
                EXPECT_GT(n_axis, 0.0f) << "axis=" << axis << " inherited face inverted";
            }
        }
    }

    mesh::TriangleMesh make_subdivided_octahedron_sphere(const int subdivisions) {
        mesh::TriangleMesh m;
        m.vertices = {
            {1.0f, 0.0f, 0.0f},
            {-1.0f, 0.0f, 0.0f},
            {0.0f, 1.0f, 0.0f},
            {0.0f, -1.0f, 0.0f},
            {0.0f, 0.0f, 1.0f},
            {0.0f, 0.0f, -1.0f},
        };
        m.faces = {
            {0u, 2u, 4u}, {2u, 1u, 4u}, {1u, 3u, 4u}, {3u, 0u, 4u},
            {2u, 0u, 5u}, {1u, 2u, 5u}, {3u, 1u, 5u}, {0u, 3u, 5u},
        };
        for (int s = 0; s < subdivisions; ++s) {
            std::unordered_map<std::uint64_t, std::uint32_t> midpoint_cache;
            auto get_mid = [&](const std::uint32_t a, const std::uint32_t b) {
                const std::uint64_t k = mesh::edge_key(a, b);
                if (const auto it = midpoint_cache.find(k); it != midpoint_cache.end()) {
                    return it->second;
                }
                const glm::vec3 mid = glm::normalize(m.vertices[a] + m.vertices[b]);
                const auto idx = static_cast<std::uint32_t>(m.vertices.size());
                m.vertices.push_back(mid);
                midpoint_cache.emplace(k, idx);
                return idx;
            };
            std::vector<glm::uvec3> next_faces;
            next_faces.reserve(m.faces.size() * 4u);
            for (const auto& f : m.faces) {
                const std::uint32_t ab = get_mid(f.x, f.y);
                const std::uint32_t bc = get_mid(f.y, f.z);
                const std::uint32_t ca = get_mid(f.z, f.x);
                next_faces.emplace_back(f.x, ab, ca);
                next_faces.emplace_back(ab, f.y, bc);
                next_faces.emplace_back(ca, bc, f.z);
                next_faces.emplace_back(ab, bc, ca);
            }
            m.faces = std::move(next_faces);
        }
        return m;
    }

    std::unordered_map<std::uint64_t, int> count_undirected_edges(const mesh::TriangleMesh& m) {
        std::unordered_map<std::uint64_t, int> counts;
        for (const auto& f : m.faces) {
            counts[mesh::edge_key(f.x, f.y)]++;
            counts[mesh::edge_key(f.y, f.z)]++;
            counts[mesh::edge_key(f.z, f.x)]++;
        }
        return counts;
    }

    TEST(MeshCleanupTest, TaubinDampsHighFrequencyPreservesRadius) {
        // (a) Flat grid with pure Nyquist checkerboard noise on interior vertices.
        {
            constexpr int kN = 12;
            mesh::TriangleMesh grid;
            grid.vertices.reserve(kN * kN);
            for (int y = 0; y < kN; ++y) {
                for (int x = 0; x < kN; ++x) {
                    const bool border = (x == 0 || y == 0 || x == kN - 1 || y == kN - 1);
                    const float z = border ? 0.0f : (((x + y) % 2 == 0) ? 0.05f : -0.05f);
                    grid.vertices.emplace_back(static_cast<float>(x) * 0.25f, static_cast<float>(y) * 0.25f, z);
                }
            }
            auto vid = [](const int x, const int y) {
                return static_cast<std::uint32_t>(y * kN + x);
            };
            for (int y = 0; y < kN - 1; ++y) {
                for (int x = 0; x < kN - 1; ++x) {
                    grid.faces.emplace_back(vid(x, y), vid(x + 1, y), vid(x + 1, y + 1));
                    grid.faces.emplace_back(vid(x, y), vid(x + 1, y + 1), vid(x, y + 1));
                }
            }
            auto interior_z_rms = [&]() {
                double sum_sq = 0.0;
                int count = 0;
                for (int y = 1; y < kN - 1; ++y) {
                    for (int x = 1; x < kN - 1; ++x) {
                        const double z = grid.vertices[vid(x, y)].z;
                        sum_sq += z * z;
                        ++count;
                    }
                }
                return std::sqrt(sum_sq / static_cast<double>(count));
            };

            const double rms_before = interior_z_rms();
            mesh::smooth_mesh_taubin_csr(grid, /*iters=*/6, 0.5f, -0.53f);
            const double rms_after = interior_z_rms();
            EXPECT_LT(rms_after, rms_before * 0.15)
                << "Taubin smoothing must strongly damp Nyquist checkerboard amplitude";
        }

        // (b) Closed sphere with alternating radial noise: RMS drops while mean radius is preserved.
        {
            auto sphere = make_subdivided_octahedron_sphere(3);
            for (std::size_t i = 0; i < sphere.vertices.size(); ++i) {
                const float r = (i % 2u == 0u) ? 1.03f : 0.97f;
                sphere.vertices[i] *= r;
            }
            auto radial_stats = [&]() -> std::pair<double, double> {
                double sum = 0.0;
                for (const auto& v : sphere.vertices) {
                    sum += glm::length(glm::dvec3(v));
                }
                const double mean = sum / static_cast<double>(sphere.vertices.size());
                double var = 0.0;
                for (const auto& v : sphere.vertices) {
                    const double d = glm::length(glm::dvec3(v)) - 1.0;
                    var += d * d;
                }
                return {mean, std::sqrt(var / static_cast<double>(sphere.vertices.size()))};
            };

            const auto [mean_before, rms_before] = radial_stats();
            mesh::smooth_mesh_taubin_csr(sphere, /*iters=*/6, 0.5f, -0.53f);
            const auto [mean_after, rms_after] = radial_stats();
            EXPECT_LT(rms_after, rms_before * 0.65);
            EXPECT_NEAR(mean_after, mean_before, 0.01);
        }
    }

    TEST(MeshHoleFillTest, RespectsProtectedUnseenRims) {
        auto sphere = make_subdivided_octahedron_sphere(2);
        ASSERT_EQ(sphere.faces.size(), 128u);

        // Open two disjoint small holes: face 0 (protected) and a far-side face (unprotected).
        const glm::uvec3 protected_face = sphere.faces[0];
        std::size_t other_idx = 0;
        for (std::size_t i = 1; i < sphere.faces.size(); ++i) {
            const auto& f = sphere.faces[i];
            const bool shares_vert =
                f.x == protected_face.x || f.x == protected_face.y || f.x == protected_face.z ||
                f.y == protected_face.x || f.y == protected_face.y || f.y == protected_face.z ||
                f.z == protected_face.x || f.z == protected_face.y || f.z == protected_face.z;
            if (!shares_vert) {
                other_idx = i;
                break;
            }
        }
        ASSERT_GT(other_idx, 0u);
        const glm::uvec3 open_face = sphere.faces[other_idx];

        std::vector<glm::uvec3> remaining;
        remaining.reserve(sphere.faces.size() - 2u);
        for (std::size_t i = 0; i < sphere.faces.size(); ++i) {
            if (i != 0u && i != other_idx) {
                remaining.push_back(sphere.faces[i]);
            }
        }
        sphere.faces = std::move(remaining);

        std::unordered_set<std::uint64_t> protected_rim = {
            mesh::edge_key(protected_face.x, protected_face.y),
            mesh::edge_key(protected_face.y, protected_face.z),
            mesh::edge_key(protected_face.z, protected_face.x),
        };

        const std::size_t filled = mesh::fill_small_mesh_holes(sphere, 16, &protected_rim);
        EXPECT_EQ(filled, 1u);

        const auto edge_counts = count_undirected_edges(sphere);
        // Unprotected hole must be closed (all 3 rim edges have 2 incident faces).
        EXPECT_EQ(edge_counts.at(mesh::edge_key(open_face.x, open_face.y)), 2);
        EXPECT_EQ(edge_counts.at(mesh::edge_key(open_face.y, open_face.z)), 2);
        EXPECT_EQ(edge_counts.at(mesh::edge_key(open_face.z, open_face.x)), 2);
        // Protected rim must remain open (all 3 rim edges have 1 incident face).
        for (const std::uint64_t ek : protected_rim) {
            EXPECT_EQ(edge_counts.at(ek), 1);
        }
    }

    TEST(DelaunaySurfaceTest, BlockedStitchingMatchesGlobalWatertight) {
        // Thick spherical shell: center + inner solid shell (occ=1) + outer open shell (occ=0).
        // Surface tetrahedra are local between the two shells so spatial blocks genuinely partition.
        constexpr int kShellCount = 180;
        const double golden_angle = std::numbers::pi * (3.0 - std::sqrt(5.0));
        std::vector<glm::dvec3> pts;
        std::vector<float> occ;
        pts.reserve(static_cast<std::size_t>(kShellCount) * 2u + 1u);
        occ.reserve(static_cast<std::size_t>(kShellCount) * 2u + 1u);

        pts.emplace_back(0.0, 0.0, 0.0);
        occ.push_back(1.0f);
        for (int i = 0; i < kShellCount; ++i) {
            const double y = 1.0 - (2.0 * (static_cast<double>(i) + 0.5)) / static_cast<double>(kShellCount);
            const double r = std::sqrt(std::max(0.0, 1.0 - y * y));
            const double theta = golden_angle * static_cast<double>(i);
            const glm::dvec3 dir(r * std::cos(theta), y, r * std::sin(theta));
            pts.push_back(dir * 0.85);
            occ.push_back(1.0f);
            pts.push_back(dir * 1.15);
            occ.push_back(0.0f);
        }

        mesh::DelaunaySurfaceOptions global_opts;
        global_opts.iso_level = 0.5f;
        global_opts.max_single_block_points = 100000u;
        auto global_res = mesh::run_exact_delaunay_surface(pts, occ, {}, global_opts);
        ASSERT_TRUE(global_res.has_value()) << (global_res ? "" : global_res.error());
        EXPECT_EQ(global_res->block_count, 1u);
        ASSERT_FALSE(global_res->mesh.empty());

        mesh::DelaunaySurfaceOptions blocked_opts;
        blocked_opts.iso_level = 0.5f;
        blocked_opts.max_single_block_points = 64u;
        blocked_opts.block_target_points = 64u;
        auto blocked_res = mesh::run_exact_delaunay_surface(pts, occ, {}, blocked_opts);
        ASSERT_TRUE(blocked_res.has_value()) << (blocked_res ? "" : blocked_res.error());
        EXPECT_GT(blocked_res->block_count, 1u);
        ASSERT_FALSE(blocked_res->mesh.empty());

        for (const auto* res : {&*global_res, &*blocked_res}) {
            const auto& m = res->mesh;
            // Zero duplicate faces (by quantized canonical vertex coordinates).
            std::unordered_set<std::uint64_t> unique_edges;
            const auto edge_counts = count_undirected_edges(m);
            for (const auto& [ek, cnt] : edge_counts) {
                (void)ek;
                EXPECT_EQ(cnt, 2) << "surface must be closed and manifold (blocks=" << res->block_count << ")";
            }
            std::set<std::array<std::uint32_t, 3>> face_set;
            for (const auto& f : m.faces) {
                const auto cf = canonical_face(f);
                EXPECT_TRUE(face_set.insert(cf).second) << "duplicate face detected";
            }
        }

        EXPECT_EQ(blocked_res->mesh.faces.size(), global_res->mesh.faces.size());
        EXPECT_NEAR(mesh_surface_area(blocked_res->mesh), mesh_surface_area(global_res->mesh), 1e-4);

        // Case B: dense multi-layer solid volume containing many interior non-crossing solid tets
        // adjacent to open points across block planes.
        {
            std::vector<glm::dvec3> vpts;
            std::vector<float> vocc;
            std::mt19937_64 rng(424242ULL);
            std::uniform_real_distribution<double> jit(-0.01, 0.01);
            for (int iz = -2; iz <= 2; ++iz) {
                for (int iy = -2; iy <= 2; ++iy) {
                    for (int ix = -2; ix <= 2; ++ix) {
                        const bool inner = (std::abs(ix) <= 1 && std::abs(iy) <= 1 && std::abs(iz) <= 1);
                        vpts.emplace_back(
                            static_cast<double>(ix) * 0.6 + jit(rng),
                            static_cast<double>(iy) * 0.6 + jit(rng),
                            static_cast<double>(iz) * 0.6 + jit(rng));
                        vocc.push_back(inner ? 1.0f : 0.0f);
                    }
                }
            }
            mesh::DelaunaySurfaceOptions g_opt;
            g_opt.iso_level = 0.5f;
            g_opt.max_single_block_points = 100000u;
            auto g_vol = mesh::run_exact_delaunay_surface(vpts, vocc, {}, g_opt);
            ASSERT_TRUE(g_vol.has_value()) << (g_vol ? "" : g_vol.error());

            mesh::DelaunaySurfaceOptions b_opt;
            b_opt.iso_level = 0.5f;
            b_opt.max_single_block_points = 32u;
            b_opt.block_target_points = 32u;
            auto b_vol = mesh::run_exact_delaunay_surface(vpts, vocc, {}, b_opt);
            ASSERT_TRUE(b_vol.has_value()) << (b_vol ? "" : b_vol.error());
            EXPECT_GT(b_vol->block_count, 1u);

            const auto edge_counts = count_undirected_edges(b_vol->mesh);
            for (const auto& [ek, cnt] : edge_counts) {
                (void)ek;
                EXPECT_EQ(cnt, 2) << "multi-layer solid volume must stay watertight";
            }
            std::set<std::array<std::uint32_t, 3>> face_set;
            for (const auto& f : b_vol->mesh.faces) {
                EXPECT_TRUE(face_set.insert(canonical_face(f)).second);
            }
            EXPECT_EQ(b_vol->mesh.faces.size(), g_vol->mesh.faces.size());
            EXPECT_NEAR(mesh_surface_area(b_vol->mesh), mesh_surface_area(g_vol->mesh), 1e-4);
        }

        // Case C: flat near-coplanar wall spanning a block plane (generates slivers with large radii).
        {
            std::vector<glm::dvec3> wpts;
            std::vector<float> wocc;
            std::mt19937_64 rng(991122ULL);
            std::uniform_real_distribution<double> z_jit(-1e-4, 1e-4);
            for (int iy = -3; iy <= 3; ++iy) {
                for (int ix = -3; ix <= 3; ++ix) {
                    const double x = static_cast<double>(ix) * 0.65;
                    const double y = static_cast<double>(iy) * 0.65;
                    const bool inside_xy = (std::abs(ix) <= 2 && std::abs(iy) <= 2);
                    // Lower open sheet, near-coplanar solid/open middle slab, upper open sheet.
                    wpts.emplace_back(x, y, -0.5 + z_jit(rng));
                    wocc.push_back(0.0f);
                    wpts.emplace_back(x, y, 0.0 + z_jit(rng));
                    wocc.push_back(inside_xy ? 1.0f : 0.0f);
                    wpts.emplace_back(x, y, 0.5 + z_jit(rng));
                    wocc.push_back(0.0f);
                }
            }
            mesh::DelaunaySurfaceOptions g_opt;
            g_opt.iso_level = 0.5f;
            g_opt.max_single_block_points = 100000u;
            auto g_wall = mesh::run_exact_delaunay_surface(wpts, wocc, {}, g_opt);
            ASSERT_TRUE(g_wall.has_value()) << (g_wall ? "" : g_wall.error());

            mesh::DelaunaySurfaceOptions b_opt;
            b_opt.iso_level = 0.5f;
            b_opt.max_single_block_points = 40u;
            b_opt.block_target_points = 40u;
            auto b_wall = mesh::run_exact_delaunay_surface(wpts, wocc, {}, b_opt);
            ASSERT_TRUE(b_wall.has_value()) << (b_wall ? "" : b_wall.error());
            EXPECT_GT(b_wall->block_count, 1u);

            const auto edge_counts = count_undirected_edges(b_wall->mesh);
            for (const auto& [ek, cnt] : edge_counts) {
                (void)ek;
                EXPECT_EQ(cnt, 2) << "near-coplanar wall must stay watertight across block planes";
            }
            std::set<std::array<std::uint32_t, 3>> face_set;
            for (const auto& f : b_wall->mesh.faces) {
                EXPECT_TRUE(face_set.insert(canonical_face(f)).second);
            }
            EXPECT_EQ(b_wall->mesh.faces.size(), g_wall->mesh.faces.size());
            EXPECT_NEAR(mesh_surface_area(b_wall->mesh), mesh_surface_area(g_wall->mesh), 1e-4);
        }
    }

    TEST(DelaunaySurfaceTest, EmptyOrCoplanarFailsCleanly) {
        mesh::DelaunaySurfaceOptions opts;
        opts.iso_level = 0.5f;

        // Empty.
        {
            auto res = mesh::run_exact_delaunay_surface({}, {}, {}, opts);
            EXPECT_FALSE(res.has_value());
        }
        // Fewer than 4 points.
        {
            const std::vector<glm::dvec3> pts = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
            const std::vector<float> occ = {1.0f, 0.0f, 0.0f};
            auto res = mesh::run_exact_delaunay_surface(pts, occ, {}, opts);
            EXPECT_FALSE(res.has_value());
        }
        // Mismatched occupancy length.
        {
            const std::vector<glm::dvec3> pts = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
            const std::vector<float> occ = {1.0f, 0.0f};
            auto res = mesh::run_exact_delaunay_surface(pts, occ, {}, opts);
            EXPECT_FALSE(res.has_value());
        }
        // Purely coplanar points.
        {
            std::vector<glm::dvec3> pts;
            std::vector<float> occ;
            for (int y = 0; y < 10; ++y) {
                for (int x = 0; x < 10; ++x) {
                    pts.emplace_back(static_cast<double>(x), static_cast<double>(y), 5.0);
                    occ.push_back((x < 5) ? 1.0f : 0.0f);
                }
            }
            auto res = mesh::run_exact_delaunay_surface(pts, occ, {}, opts);
            EXPECT_FALSE(res.has_value());
        }
    }

    TEST(PlyWriterTest, RoundTripUnicodePath) {
        namespace fs = std::filesystem;
        namespace nfs = geosun::splat::core::native_fs;

        const fs::path dir = nfs::temp_directory_path() /
                             geosun::splat::core::utf8_to_path("geosunsplat_ply_测试目录");
        std::error_code ec;
        nfs::remove_all(dir, ec);
        nfs::create_directories(dir, ec);
        ASSERT_FALSE(ec);

        const fs::path out_path = dir / geosun::splat::core::utf8_to_path("测试网格.ply");

        mesh::TriangleMesh src;
        src.vertices = {
            {0.0f, 0.0f, 0.0f},
            {1.5f, 0.0f, 0.0f},
            {0.0f, 2.25f, 0.0f},
            {0.0f, 0.0f, 3.0f},
        };
        src.normals = {
            {0.0f, 0.0f, -1.0f},
            {1.0f, 0.0f, 0.0f},
            {0.0f, 1.0f, 0.0f},
            {0.0f, 0.0f, 1.0f},
        };
        src.colors = {
            {255u, 0u, 16u},
            {0u, 200u, 32u},
            {12u, 34u, 240u},
            {128u, 128u, 128u},
        };
        src.faces = {
            {0u, 2u, 1u},
            {0u, 1u, 3u},
            {1u, 2u, 3u},
            {2u, 0u, 3u},
        };

        const auto wr = mesh::write_binary_ply_atomic(out_path, src);
        ASSERT_TRUE(wr.has_value()) << (wr ? "" : wr.error());
        ASSERT_TRUE(nfs::is_regular_file(out_path, ec));

        // Verify no leftover .tmp siblings exist.
        int file_count = 0;
        for (const auto& entry : nfs::directory_iterator(dir)) {
            (void)entry;
            ++file_count;
        }
        EXPECT_EQ(file_count, 1);

        // Read back binary PLY and validate header & contents.
        std::ifstream in;
        ASSERT_TRUE(geosun::splat::core::open_file_for_read(out_path, std::ios::binary, in));
        std::string line;
        std::size_t nv = 0;
        std::size_t nf = 0;
        bool saw_end = false;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.starts_with("element vertex ")) {
                nv = static_cast<std::size_t>(std::stoull(line.substr(15)));
            } else if (line.starts_with("element face ")) {
                nf = static_cast<std::size_t>(std::stoull(line.substr(13)));
            } else if (line == "end_header") {
                saw_end = true;
                break;
            }
        }
        ASSERT_TRUE(saw_end);
        ASSERT_EQ(nv, src.vertices.size());
        ASSERT_EQ(nf, src.faces.size());

        for (std::size_t i = 0; i < nv; ++i) {
            float xyz[3]{};
            float nrm[3]{};
            std::uint8_t rgb[3]{};
            ASSERT_TRUE(static_cast<bool>(in.read(reinterpret_cast<char*>(xyz), sizeof(xyz))));
            ASSERT_TRUE(static_cast<bool>(in.read(reinterpret_cast<char*>(nrm), sizeof(nrm))));
            ASSERT_TRUE(static_cast<bool>(in.read(reinterpret_cast<char*>(rgb), sizeof(rgb))));
            EXPECT_FLOAT_EQ(xyz[0], src.vertices[i].x);
            EXPECT_FLOAT_EQ(xyz[1], src.vertices[i].y);
            EXPECT_FLOAT_EQ(xyz[2], src.vertices[i].z);
            EXPECT_FLOAT_EQ(nrm[0], src.normals[i].x);
            EXPECT_FLOAT_EQ(nrm[1], src.normals[i].y);
            EXPECT_FLOAT_EQ(nrm[2], src.normals[i].z);
            EXPECT_EQ(rgb[0], src.colors[i].x);
            EXPECT_EQ(rgb[1], src.colors[i].y);
            EXPECT_EQ(rgb[2], src.colors[i].z);
        }
        for (std::size_t i = 0; i < nf; ++i) {
            std::uint8_t count = 0;
            std::int32_t idx[3]{};
            ASSERT_TRUE(static_cast<bool>(in.read(reinterpret_cast<char*>(&count), sizeof(count))));
            ASSERT_TRUE(static_cast<bool>(in.read(reinterpret_cast<char*>(idx), sizeof(idx))));
            EXPECT_EQ(count, 3u);
            EXPECT_EQ(static_cast<std::uint32_t>(idx[0]), src.faces[i].x);
            EXPECT_EQ(static_cast<std::uint32_t>(idx[1]), src.faces[i].y);
            EXPECT_EQ(static_cast<std::uint32_t>(idx[2]), src.faces[i].z);
        }

        in.close();
        nfs::remove_all(dir, ec);
    }

    TEST(DelaunaySurfaceTest, BridgeEdgeCapDropsGapTriangles) {
        // Two dense solid clusters separated by a 2.5 m empty gap, surrounded by open camera
        // anchors. Without edge capping, Delaunay emits long bridge triangles across the gap;
        // with spacing_floor + first_open_vertex, all bridge triangles are cleanly dropped.
        std::vector<glm::dvec3> pts;
        std::vector<float> occ;
        auto add_cluster = [&](const double cx) {
            for (int iz = -1; iz <= 1; ++iz) {
                for (int iy = -1; iy <= 1; ++iy) {
                    for (int ix = -1; ix <= 1; ++ix) {
                        const bool solid = (ix == 0 && iy == 0 && iz == 0);
                        pts.emplace_back(cx + ix * 0.1, iy * 0.1, iz * 0.1);
                        occ.push_back(solid ? 1.0f : 0.0f);
                    }
                }
            }
        };
        add_cluster(0.0);
        add_cluster(2.5);
        const std::size_t first_open = pts.size();
        // Distant open camera anchors.
        pts.emplace_back(1.25, 0.0, 3.0);
        occ.push_back(0.0f);
        pts.emplace_back(1.25, 3.0, 0.0);
        occ.push_back(0.0f);

        mesh::DelaunaySurfaceOptions opts;
        opts.iso_level = 0.5f;
        opts.first_open_vertex = first_open;
        opts.spacing_floor = 0.05f;
        opts.edge_local_factor = 4.0f;
        opts.edge_ceiling_factor = 10.0f;
        auto res = mesh::run_exact_delaunay_surface(pts, occ, {}, opts);
        ASSERT_TRUE(res.has_value()) << (res ? "" : res.error());
        ASSERT_FALSE(res->mesh.empty());
        for (const auto& f : res->mesh.faces) {
            const glm::vec3& p0 = res->mesh.vertices[f.x];
            const glm::vec3& p1 = res->mesh.vertices[f.y];
            const glm::vec3& p2 = res->mesh.vertices[f.z];
            const float emax = std::max({
                glm::length(p1 - p0),
                glm::length(p2 - p1),
                glm::length(p0 - p2),
            });
            EXPECT_LE(emax, 0.55f) << "bridge triangle across 2.5 m gap must be dropped";
        }
    }

    TEST(MeshCleanupTest, SpuriousAndSpikeRemovalAndWorldErrorSimplify) {
        // Build a dense healthy subdivided sphere (~128 faces, radius 1 m), plus:
        //  - 1 giant 50 m outlier triangle,
        //  - 1 tiny disconnected 2-face debris shard far away,
        //  - 1 dangling degree-1 spike triangle attached to the sphere.
        mesh::TriangleMesh m = make_subdivided_octahedron_sphere(2);
        const std::size_t healthy_faces = m.faces.size();
        ASSERT_EQ(healthy_faces, 128u);

        // Attach a dangling spike triangle (vertex spike_v has degree 1).
        const auto spike_v = static_cast<std::uint32_t>(m.vertices.size());
        m.vertices.emplace_back(0.0f, 0.0f, 1.4f);
        m.faces.emplace_back(m.faces[0].x, m.faces[0].y, spike_v);

        // Add a giant 50 m long-edge outlier triangle.
        const auto big_base = static_cast<std::uint32_t>(m.vertices.size());
        m.vertices.emplace_back(0.0f, 0.0f, 0.0f);
        m.vertices.emplace_back(50.0f, 0.0f, 0.0f);
        m.vertices.emplace_back(0.0f, 50.0f, 0.0f);
        m.faces.emplace_back(big_base, big_base + 1u, big_base + 2u);

        // Add a tiny disconnected 2-face debris component (diagonal ~0.02 m).
        const auto deb_base = static_cast<std::uint32_t>(m.vertices.size());
        m.vertices.emplace_back(10.0f, 10.0f, 10.0f);
        m.vertices.emplace_back(10.01f, 10.0f, 10.0f);
        m.vertices.emplace_back(10.0f, 10.01f, 10.0f);
        m.vertices.emplace_back(10.01f, 10.01f, 10.0f);
        m.faces.emplace_back(deb_base, deb_base + 1u, deb_base + 2u);
        m.faces.emplace_back(deb_base + 1u, deb_base + 3u, deb_base + 2u);

        const std::size_t spurious_removed =
            mesh::remove_spurious_faces_and_components(m, 30.0f, 10.0f);
        EXPECT_EQ(spurious_removed, 3u); // 1 giant outlier + 2 tiny debris faces
        const std::size_t spikes_removed = mesh::remove_mesh_spikes(m);
        EXPECT_EQ(spikes_removed, 1u);
        EXPECT_EQ(m.faces.size(), healthy_faces);

        // World-error simplification must reduce a fine sphere cleanly.
        mesh::TriangleMesh fine_sphere = make_subdivided_octahedron_sphere(4);
        const std::size_t before = fine_sphere.faces.size();
        ASSERT_GT(before, 1000u);
        auto err_res = mesh::simplify_mesh_world_error(fine_sphere, /*max_world_error=*/0.05f, 4u);
        ASSERT_TRUE(err_res.has_value()) << err_res.error();
        EXPECT_LT(fine_sphere.faces.size(), before / 2u);
        EXPECT_GT(fine_sphere.faces.size(), 8u);
    }

    TEST(DelaunaySurfaceTest, EdgeCapSinglePassAndKdBlockedAgreement) {
        // Thick spherical shell + distant exterior camera anchors.
        constexpr int kShellCount = 180;
        const double golden_angle = std::numbers::pi * (3.0 - std::sqrt(5.0));
        std::vector<glm::dvec3> pts;
        std::vector<float> occ;
        pts.reserve(static_cast<std::size_t>(kShellCount) * 2u + 1u + 80u);
        occ.reserve(static_cast<std::size_t>(kShellCount) * 2u + 1u + 80u);

        pts.emplace_back(0.0, 0.0, 0.0);
        occ.push_back(1.0f);
        for (int i = 0; i < kShellCount; ++i) {
            const double y = 1.0 - (2.0 * (static_cast<double>(i) + 0.5)) / static_cast<double>(kShellCount);
            const double r = std::sqrt(std::max(0.0, 1.0 - y * y));
            const double theta = golden_angle * static_cast<double>(i);
            const glm::dvec3 dir(r * std::cos(theta), y, r * std::sin(theta));
            pts.push_back(dir * 0.85);
            occ.push_back(1.0f);
            pts.push_back(dir * 1.15);
            occ.push_back(0.0f);
        }
        const std::size_t first_open = pts.size();
        for (int i = 0; i < 80; ++i) {
            const double angle = (2.0 * std::numbers::pi * static_cast<double>(i)) / 80.0;
            const double z = (i % 2 == 0) ? 2.5 : -2.5;
            pts.emplace_back(4.5 * std::cos(angle), 4.5 * std::sin(angle), z);
            occ.push_back(0.0f);
        }

        // (a) points.size() <= single_limit with use_edge_cap MUST run 1 single global pass.
        mesh::DelaunaySurfaceOptions global_opts;
        global_opts.iso_level = 0.5f;
        global_opts.first_open_vertex = first_open;
        global_opts.spacing_floor = 0.06f;
        global_opts.edge_local_factor = 8.0f;
        global_opts.edge_ceiling_factor = 9.0f;
        global_opts.max_single_block_points = pts.size() + 10u;
        auto global_res = mesh::run_exact_delaunay_surface(pts, occ, {}, global_opts);
        ASSERT_TRUE(global_res.has_value()) << (global_res ? "" : global_res.error());
        EXPECT_EQ(global_res->block_count, 1u);
        ASSERT_FALSE(global_res->mesh.empty());

        // (b) Forced KD-blocked run with use_edge_cap + exterior camera anchors must match
        //     global Delaunay with zero duplicate faces and zero seam cracks.
        mesh::DelaunaySurfaceOptions kd_opts = global_opts;
        kd_opts.max_single_block_points = 64u;
        kd_opts.block_target_points = 64u;
        auto kd_res = mesh::run_exact_delaunay_surface(pts, occ, {}, kd_opts);
        ASSERT_TRUE(kd_res.has_value()) << (kd_res ? "" : kd_res.error());
        EXPECT_GT(kd_res->block_count, 1u);
        ASSERT_FALSE(kd_res->mesh.empty());

        const auto edge_counts = count_undirected_edges(kd_res->mesh);
        for (const auto& [ek, cnt] : edge_counts) {
            (void)ek;
            EXPECT_EQ(cnt, 2) << "KD-blocked surface must be closed and manifold without seam cracks";
        }
        std::set<std::array<std::uint32_t, 3>> face_set;
        for (const auto& f : kd_res->mesh.faces) {
            EXPECT_TRUE(face_set.insert(canonical_face(f)).second) << "duplicate face in KD-blocked output";
        }
        EXPECT_EQ(kd_res->mesh.faces.size(), global_res->mesh.faces.size());
        EXPECT_NEAR(mesh_surface_area(kd_res->mesh), mesh_surface_area(global_res->mesh), 1e-4);
    }

    TEST(MeshCleanupTest, RemoveSpikesPreservesOpenCornersAndDropsNeedles) {
        // Build a healthy open 3x3 rectangular grid (18 faces, regular unit squares with degree-1 corners).
        mesh::TriangleMesh grid;
        constexpr int kCols = 4;
        constexpr int kRows = 4;
        for (int y = 0; y < kRows; ++y) {
            for (int x = 0; x < kCols; ++x) {
                grid.vertices.emplace_back(static_cast<float>(x), static_cast<float>(y), 0.0f);
            }
        }
        auto vid = [](const int x, const int y) {
            return static_cast<std::uint32_t>(y * kCols + x);
        };
        for (int y = 0; y < kRows - 1; ++y) {
            for (int x = 0; x < kCols - 1; ++x) {
                grid.faces.emplace_back(vid(x, y), vid(x + 1, y), vid(x + 1, y + 1));
                grid.faces.emplace_back(vid(x, y), vid(x + 1, y + 1), vid(x, y + 1));
            }
        }
        const std::size_t healthy_faces = grid.faces.size();
        ASSERT_EQ(healthy_faces, 18u);

        // (a) Healthy open-boundary corners must lose 0 faces.
        EXPECT_EQ(mesh::remove_mesh_spikes(grid), 0u);
        EXPECT_EQ(grid.faces.size(), healthy_faces);

        // (b) A true stretched needle spike attached to an open boundary edge must be removed.
        const auto needle_v = static_cast<std::uint32_t>(grid.vertices.size());
        grid.vertices.emplace_back(0.5f, -6.0f, 0.0f);
        grid.faces.emplace_back(vid(0, 0), vid(1, 0), needle_v);
        ASSERT_EQ(grid.faces.size(), healthy_faces + 1u);

        EXPECT_EQ(mesh::remove_mesh_spikes(grid), 1u);
        EXPECT_EQ(grid.faces.size(), healthy_faces);
    }

    TEST(PlyWriterTest, RejectsMismatchedNormalsAndColors) {
        namespace fs = std::filesystem;
        namespace nfs = geosun::splat::core::native_fs;
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const fs::path out_path = nfs::temp_directory_path() /
                                  ("gsplat_ply_mismatch_" + std::to_string(stamp) + ".ply");
        std::error_code ec;
        nfs::remove(out_path, ec);

        mesh::TriangleMesh base;
        base.vertices = {
            {0.0f, 0.0f, 0.0f},
            {1.0f, 0.0f, 0.0f},
            {0.0f, 1.0f, 0.0f},
        };
        base.faces = {{0u, 1u, 2u}};

        {
            mesh::TriangleMesh bad = base;
            bad.normals = {{0.0f, 0.0f, 1.0f}};
            const auto res = mesh::write_binary_ply_atomic(out_path, bad);
            EXPECT_FALSE(res.has_value());
            EXPECT_FALSE(nfs::exists(out_path, ec));
        }
        {
            mesh::TriangleMesh bad = base;
            bad.colors = {{255u, 0u, 0u}, {0u, 255u, 0u}};
            const auto res = mesh::write_binary_ply_atomic(out_path, bad);
            EXPECT_FALSE(res.has_value());
            EXPECT_FALSE(nfs::exists(out_path, ec));
        }
        nfs::remove(out_path, ec);
    }

    TEST(MeshSimplifyTest, ParallelSpatialWorldErrorIsWatertight) {
        // Closed torus with 520x520 = 540,800 faces (> 500k parallel threshold) and 0 boundary edges.
        constexpr int kNu = 520;
        constexpr int kNv = 520;
        constexpr double kR = 4.0;
        constexpr double kr = 1.2;
        mesh::TriangleMesh torus;
        torus.vertices.reserve(static_cast<std::size_t>(kNu) * static_cast<std::size_t>(kNv));
        torus.faces.reserve(2u * static_cast<std::size_t>(kNu) * static_cast<std::size_t>(kNv));
        for (int iv = 0; iv < kNv; ++iv) {
            const double v = (2.0 * std::numbers::pi * static_cast<double>(iv)) / static_cast<double>(kNv);
            const double cv = std::cos(v);
            const double sv = std::sin(v);
            for (int iu = 0; iu < kNu; ++iu) {
                const double u = (2.0 * std::numbers::pi * static_cast<double>(iu)) / static_cast<double>(kNu);
                const double rad = kR + kr * cv;
                torus.vertices.emplace_back(
                    static_cast<float>(rad * std::cos(u)),
                    static_cast<float>(rad * std::sin(u)),
                    static_cast<float>(kr * sv));
            }
        }
        auto vid = [](const int iu, const int iv) -> std::uint32_t {
            return static_cast<std::uint32_t>((iv % kNv) * kNu + (iu % kNu));
        };
        for (int iv = 0; iv < kNv; ++iv) {
            for (int iu = 0; iu < kNu; ++iu) {
                const std::uint32_t a = vid(iu, iv);
                const std::uint32_t b = vid(iu + 1, iv);
                const std::uint32_t c = vid(iu + 1, iv + 1);
                const std::uint32_t d = vid(iu, iv + 1);
                torus.faces.emplace_back(a, b, c);
                torus.faces.emplace_back(a, c, d);
            }
        }
        ASSERT_EQ(torus.faces.size(), 540800u);

        const auto res = mesh::simplify_mesh_world_error(torus, 0.02f, 4u, {}, /*prune_islands=*/true);
        ASSERT_TRUE(res.has_value()) << res.error();
        EXPECT_LT(torus.faces.size(), 100000u) << "Parallel spatial QEM should heavily decimate smooth torus";
        EXPECT_GT(torus.faces.size(), 200u);

        // Verify strictly 0 boundary edges (every undirected edge shared by >= 2 faces): no seam cracks.
        std::vector<std::uint64_t> edges;
        edges.reserve(torus.faces.size() * 3u);
        for (const auto& f : torus.faces) {
            edges.push_back(mesh::edge_key(f.x, f.y));
            edges.push_back(mesh::edge_key(f.y, f.z));
            edges.push_back(mesh::edge_key(f.z, f.x));
        }
        std::sort(edges.begin(), edges.end());
        std::size_t open_edges = 0u;
        for (std::size_t i = 0; i < edges.size();) {
            std::size_t j = i + 1u;
            while (j < edges.size() && edges[j] == edges[i]) {
                ++j;
            }
            if (j - i == 1u) {
                ++open_edges;
            }
            i = j;
        }
        EXPECT_EQ(open_edges, 0u) << "Parallel spatial QEM must remain strictly watertight across bucket seams";
    }

    TEST(MeshSimplifyTest, AbsoluteErrorIndexedHonorsCallerLocksAndPreservesWatertightness) {
        // Closed torus with 520x520 = 540,800 faces (> 500k parallel threshold) and explicit locked
        // seam rings along iu == 0 and iu == kNu / 2.
        constexpr int kNu = 520;
        constexpr int kNv = 520;
        constexpr double kR = 4.0;
        constexpr double kr = 1.2;
        mesh::TriangleMesh torus;
        torus.vertices.reserve(static_cast<std::size_t>(kNu) * static_cast<std::size_t>(kNv));
        torus.faces.reserve(2u * static_cast<std::size_t>(kNu) * static_cast<std::size_t>(kNv));
        std::vector<std::uint8_t> locks(
            static_cast<std::size_t>(kNu) * static_cast<std::size_t>(kNv), 0u);
        for (int iv = 0; iv < kNv; ++iv) {
            const double v = (2.0 * std::numbers::pi * static_cast<double>(iv)) / static_cast<double>(kNv);
            const double cv = std::cos(v);
            const double sv = std::sin(v);
            for (int iu = 0; iu < kNu; ++iu) {
                const double u = (2.0 * std::numbers::pi * static_cast<double>(iu)) / static_cast<double>(kNu);
                const double rad = kR + kr * cv;
                const std::size_t idx = static_cast<std::size_t>(iv) * static_cast<std::size_t>(kNu) +
                                        static_cast<std::size_t>(iu);
                torus.vertices.emplace_back(
                    static_cast<float>(rad * std::cos(u)),
                    static_cast<float>(rad * std::sin(u)),
                    static_cast<float>(kr * sv));
                if (iu == 0 || iu == kNu / 2) {
                    locks[idx] = 1u; // meshopt_SimplifyVertex_Lock
                }
            }
        }
        auto vid = [](const int iu, const int iv) -> std::uint32_t {
            return static_cast<std::uint32_t>((iv % kNv) * kNu + (iu % kNu));
        };
        for (int iv = 0; iv < kNv; ++iv) {
            for (int iu = 0; iu < kNu; ++iu) {
                const std::uint32_t a = vid(iu, iv);
                const std::uint32_t b = vid(iu + 1, iv);
                const std::uint32_t c = vid(iu + 1, iv + 1);
                const std::uint32_t d = vid(iu, iv + 1);
                torus.faces.emplace_back(a, b, c);
                torus.faces.emplace_back(a, c, d);
            }
        }

        std::vector<glm::uvec3> out_faces;
        const auto res = mesh::simplify_mesh_absolute_error_indexed(
            torus, 0.015f, 4u, locks, /*prune_islands=*/false, out_faces);
        ASSERT_TRUE(res.has_value()) << res.error();
        EXPECT_LT(out_faces.size(), torus.faces.size() / 4u);
        EXPECT_GT(out_faces.size(), 500u);

        // Every locked ring edge must remain present and the mesh must stay 100% watertight.
        std::vector<std::uint64_t> edges;
        edges.reserve(out_faces.size() * 3u);
        for (const auto& f : out_faces) {
            ASSERT_LT(f.x, torus.vertices.size());
            ASSERT_LT(f.y, torus.vertices.size());
            ASSERT_LT(f.z, torus.vertices.size());
            edges.push_back(mesh::edge_key(f.x, f.y));
            edges.push_back(mesh::edge_key(f.y, f.z));
            edges.push_back(mesh::edge_key(f.z, f.x));
        }
        std::sort(edges.begin(), edges.end());
        std::size_t open_edges = 0u;
        for (std::size_t i = 0; i < edges.size();) {
            std::size_t j = i + 1u;
            while (j < edges.size() && edges[j] == edges[i]) {
                ++j;
            }
            if (j - i == 1u) {
                ++open_edges;
            }
            i = j;
        }
        EXPECT_EQ(open_edges, 0u);
        for (const int iu : {0, kNu / 2}) {
            for (int iv = 0; iv < kNv; ++iv) {
                const std::uint64_t ek = mesh::edge_key(vid(iu, iv), vid(iu, iv + 1));
                EXPECT_TRUE(std::binary_search(edges.begin(), edges.end(), ek))
                    << "Locked seam ring edge lost at iu=" << iu << " iv=" << iv;
            }
        }
    }

    TEST(DelaunaySurfaceTest, StreamingBatchSimplifyIsWatertightAndMatchesGlobal) {
        // Dense multi-layer spherical shell + exterior camera anchors + analytic bisection callback.
        constexpr int kShellCount = 600;
        const double golden_angle = std::numbers::pi * (3.0 - std::sqrt(5.0));
        std::vector<glm::dvec3> pts;
        std::vector<float> occ;
        pts.reserve(static_cast<std::size_t>(kShellCount) * 4u + 1u + 64u);
        occ.reserve(static_cast<std::size_t>(kShellCount) * 4u + 1u + 64u);

        auto analytic_occ = [](const double r) -> float {
            // Smooth radial transition centered at r = 1.0 (occ = 0.5).
            return static_cast<float>(1.0 / (1.0 + std::exp((r - 1.0) * 14.0)));
        };

        pts.emplace_back(0.0, 0.0, 0.0);
        occ.push_back(1.0f);
        for (int i = 0; i < kShellCount; ++i) {
            const double y = 1.0 - (2.0 * (static_cast<double>(i) + 0.5)) / static_cast<double>(kShellCount);
            const double rad_xy = std::sqrt(std::max(0.0, 1.0 - y * y));
            const double theta = golden_angle * static_cast<double>(i);
            const glm::dvec3 dir(rad_xy * std::cos(theta), y, rad_xy * std::sin(theta));
            for (const double r : {0.82, 0.96, 1.06, 1.22}) {
                pts.push_back(dir * r);
                occ.push_back(analytic_occ(r));
            }
        }
        const std::size_t first_open = pts.size();
        for (int i = 0; i < 64; ++i) {
            const double angle = (2.0 * std::numbers::pi * static_cast<double>(i)) / 64.0;
            const double z = (i % 2 == 0) ? 2.5 : -2.5;
            pts.emplace_back(4.5 * std::cos(angle), 4.5 * std::sin(angle), z);
            occ.push_back(0.0f);
        }

        auto eval_cb = [&](const std::vector<glm::vec3>& queries,
                           std::vector<float>& out_eval,
                           std::string&) -> bool {
            out_eval.resize(queries.size());
            for (std::size_t i = 0; i < queries.size(); ++i) {
                const double r = glm::length(glm::dvec3(queries[i]));
                out_eval[i] = analytic_occ(r);
            }
            return true;
        };

        // Reference A: global + KD-blocked WITHOUT streaming simplify (bisect_iters = 1).
        mesh::DelaunaySurfaceOptions global_opts;
        global_opts.iso_level = 0.5f;
        global_opts.first_open_vertex = first_open;
        global_opts.spacing_floor = 0.05f;
        global_opts.edge_local_factor = 8.0f;
        global_opts.edge_ceiling_factor = 12.0f;
        global_opts.bisect_iters = 1;
        global_opts.edge_occupancy_eval = eval_cb;
        global_opts.max_single_block_points = pts.size() + 100u;
        auto global_res = mesh::run_exact_delaunay_surface(pts, occ, {}, global_opts);
        ASSERT_TRUE(global_res.has_value()) << (global_res ? "" : global_res.error());
        ASSERT_FALSE(global_res->mesh.empty());

        mesh::DelaunaySurfaceOptions kd_raw_opts = global_opts;
        kd_raw_opts.max_single_block_points = 300u;
        kd_raw_opts.block_target_points = 300u;
        auto kd_raw_res = mesh::run_exact_delaunay_surface(pts, occ, {}, kd_raw_opts);
        ASSERT_TRUE(kd_raw_res.has_value()) << (kd_raw_res ? "" : kd_raw_res.error());
        EXPECT_EQ(kd_raw_res->mesh.faces.size(), global_res->mesh.faces.size());
        {
            const auto raw_edges = count_undirected_edges(kd_raw_res->mesh);
            for (const auto& [ek, cnt] : raw_edges) {
                (void)ek;
                EXPECT_EQ(cnt, 2) << "kd_raw without unique_tets must remain strictly closed manifold";
            }
        }

        // Case 1: Smooth linear crossing (bisect_iters = 0) with multi-batch streaming simplify.
        {
            mesh::DelaunaySurfaceOptions smooth_ref_opts = global_opts;
            smooth_ref_opts.bisect_iters = 0;
            auto smooth_ref = mesh::run_exact_delaunay_surface(pts, occ, {}, smooth_ref_opts);
            ASSERT_TRUE(smooth_ref.has_value()) << (smooth_ref ? "" : smooth_ref.error());
            const double smooth_area = mesh_surface_area(smooth_ref->mesh);

            mesh::DelaunaySurfaceOptions smooth_stream = smooth_ref_opts;
            smooth_stream.max_single_block_points = 300u;
            smooth_stream.block_target_points = 300u;
            smooth_stream.stream_simplify_world_error = 0.015f;
            smooth_stream.stream_flush_tets = 1200u;
            auto res = mesh::run_exact_delaunay_surface(pts, occ, {}, smooth_stream);
            ASSERT_TRUE(res.has_value()) << (res ? "" : res.error());
            EXPECT_GT(res->block_count, 2u);
            EXPECT_GE(res->stream_batches, 2u);
            EXPECT_LT(res->mesh.faces.size(), smooth_ref->mesh.faces.size());
            EXPECT_NEAR(mesh_surface_area(res->mesh), smooth_area, smooth_area * 0.02);

            const auto edges = count_undirected_edges(res->mesh);
            for (const auto& [ek, cnt] : edges) {
                (void)ek;
                EXPECT_NE(cnt, 1) << "Smooth streaming stitch must have 0 open seam edges";
            }
            mesh::TriangleMesh polished = res->mesh;
            const auto pol_res = mesh::simplify_mesh_world_error(polished, 0.02f, 4u, {}, /*prune_islands=*/true);
            ASSERT_TRUE(pol_res.has_value()) << pol_res.error();
            for (const auto& [ek, cnt] : count_undirected_edges(polished)) {
                (void)ek;
                EXPECT_NE(cnt, 1) << "Post-streaming global simplify must have 0 open seam edges";
            }
        }

        // Case 2: Production-like bisect_iters = 1 multi-batch streaming simplify + global polish.
        {
            mesh::DelaunaySurfaceOptions stream_opts = global_opts;
            stream_opts.max_single_block_points = 300u;
            stream_opts.block_target_points = 300u;
            stream_opts.stream_simplify_world_error = 0.02f;
            stream_opts.stream_flush_tets = 1200u;
            auto stream_res = mesh::run_exact_delaunay_surface(pts, occ, {}, stream_opts);
            ASSERT_TRUE(stream_res.has_value()) << (stream_res ? "" : stream_res.error());
            EXPECT_GT(stream_res->block_count, 2u);
            EXPECT_GE(stream_res->stream_batches, 2u);
            EXPECT_LT(stream_res->mesh.faces.size(), global_res->mesh.faces.size());

            // Every surviving bisected vertex must lie tightly on the analytic r = 1.0 isosurface
            // and match the unstreamed global extraction's mean radius.
            double global_r_sum = 0.0;
            for (const auto& v : global_res->mesh.vertices) {
                global_r_sum += glm::length(glm::dvec3(v));
            }
            const double global_mean_r = global_r_sum / static_cast<double>(global_res->mesh.vertices.size());

            double r_sum = 0.0;
            double max_r_err = 0.0;
            for (const auto& v : stream_res->mesh.vertices) {
                const double r = glm::length(glm::dvec3(v));
                r_sum += r;
                max_r_err = std::max(max_r_err, std::abs(r - 1.0));
            }
            const double mean_r = r_sum / static_cast<double>(stream_res->mesh.vertices.size());
            EXPECT_NEAR(mean_r, global_mean_r, 0.01);
            EXPECT_LT(max_r_err, 0.05);

            // Strictly 0 open boundary edges across all streaming seams (bit-exact bisected weld).
            for (const auto& [ek, cnt] : count_undirected_edges(stream_res->mesh)) {
                (void)ek;
                EXPECT_NE(cnt, 1) << "Bisected streaming stitch must have 0 open seam edges";
            }

            mesh::TriangleMesh global_polished = global_res->mesh;
            const auto gpol_res = mesh::simplify_mesh_world_error(global_polished, 0.025f, 4u, {}, /*prune_islands=*/true);
            ASSERT_TRUE(gpol_res.has_value()) << gpol_res.error();

            mesh::TriangleMesh polished = stream_res->mesh;
            const auto pol_res = mesh::simplify_mesh_world_error(polished, 0.025f, 4u, {}, /*prune_islands=*/true);
            ASSERT_TRUE(pol_res.has_value()) << pol_res.error();
            const double global_pol_area = mesh_surface_area(global_polished);
            EXPECT_NEAR(mesh_surface_area(polished), global_pol_area, global_pol_area * 0.05);
            for (const auto& [ek, cnt] : count_undirected_edges(polished)) {
                (void)ek;
                EXPECT_NE(cnt, 1) << "Post-streaming global simplify must remain watertight (0 open edges)";
            }
        }
    }

    TEST(MeshSimplifyTest, AbsoluteErrorIndexedValidationAndSmallMeshLocks) {
        // Small closed torus (40x40 = 3,200 faces, below the 500k parallel threshold) testing
        // input validation, aliasing safety, and single-bucket caller lock honoring.
        constexpr int kNu = 40;
        constexpr int kNv = 40;
        mesh::TriangleMesh torus;
        torus.vertices.reserve(static_cast<std::size_t>(kNu * kNv));
        torus.faces.reserve(static_cast<std::size_t>(2 * kNu * kNv));
        std::vector<std::uint8_t> locks(static_cast<std::size_t>(kNu * kNv), 0u);
        for (int iv = 0; iv < kNv; ++iv) {
            const double v = (2.0 * std::numbers::pi * static_cast<double>(iv)) / static_cast<double>(kNv);
            for (int iu = 0; iu < kNu; ++iu) {
                const double u = (2.0 * std::numbers::pi * static_cast<double>(iu)) / static_cast<double>(kNu);
                const double rad = 3.0 + 1.0 * std::cos(v);
                torus.vertices.emplace_back(
                    static_cast<float>(rad * std::cos(u)),
                    static_cast<float>(rad * std::sin(u)),
                    static_cast<float>(1.0 * std::sin(v)));
                if (iu == 0) {
                    locks[static_cast<std::size_t>(iv * kNu + iu)] = 1u;
                }
            }
        }
        auto vid = [](const int iu, const int iv) -> std::uint32_t {
            return static_cast<std::uint32_t>((iv % kNv) * kNu + (iu % kNu));
        };
        for (int iv = 0; iv < kNv; ++iv) {
            for (int iu = 0; iu < kNu; ++iu) {
                const std::uint32_t a = vid(iu, iv);
                const std::uint32_t b = vid(iu + 1, iv);
                const std::uint32_t c = vid(iu + 1, iv + 1);
                const std::uint32_t d = vid(iu, iv + 1);
                torus.faces.emplace_back(a, b, c);
                torus.faces.emplace_back(a, c, d);
            }
        }

        std::vector<glm::uvec3> out_faces;
        // Validation errors: negative/NaN error, locks size mismatch, non-finite vertex, OOB index.
        EXPECT_FALSE(mesh::simplify_mesh_absolute_error_indexed(torus, -0.01f, 4u, {}, false, out_faces).has_value());
        EXPECT_FALSE(mesh::simplify_mesh_absolute_error_indexed(
                         torus, std::numeric_limits<float>::quiet_NaN(), 4u, {}, false, out_faces)
                         .has_value());
        std::vector<std::uint8_t> bad_locks(10u, 0u);
        EXPECT_FALSE(mesh::simplify_mesh_absolute_error_indexed(torus, 0.05f, 4u, bad_locks, false, out_faces).has_value());
        {
            mesh::TriangleMesh bad_v = torus;
            bad_v.vertices[5].y = std::numeric_limits<float>::quiet_NaN();
            EXPECT_FALSE(mesh::simplify_mesh_absolute_error_indexed(bad_v, 0.05f, 4u, {}, false, out_faces).has_value());
        }
        {
            mesh::TriangleMesh bad_f = torus;
            bad_f.faces[0].z = static_cast<std::uint32_t>(bad_f.vertices.size());
            EXPECT_FALSE(mesh::simplify_mesh_absolute_error_indexed(bad_f, 0.05f, 4u, {}, false, out_faces).has_value());
        }

        // Single-bucket caller lock honoring + aliased &out_faces == &mesh.faces safety.
        mesh::TriangleMesh aliased = torus;
        const std::size_t orig_nf = aliased.faces.size();
        const auto res = mesh::simplify_mesh_absolute_error_indexed(
            aliased, 0.05f, 4u, locks, /*prune_islands=*/false, aliased.faces);
        ASSERT_TRUE(res.has_value()) << res.error();
        EXPECT_LT(aliased.faces.size(), orig_nf / 2u);
        EXPECT_GT(aliased.faces.size(), 50u);

        const auto edge_counts = count_undirected_edges(aliased);
        for (const auto& [ek, cnt] : edge_counts) {
            (void)ek;
            EXPECT_EQ(cnt, 2) << "Small-mesh locked simplify must stay watertight";
        }
        for (int iv = 0; iv < kNv; ++iv) {
            const std::uint64_t ek = mesh::edge_key(vid(0, iv), vid(0, iv + 1));
            EXPECT_TRUE(edge_counts.contains(ek)) << "Locked ring edge lost in single-bucket path at iv=" << iv;
        }
    }

    TEST(DelaunaySurfaceTest, StreamingBatchSimplifyWithBridgeCappingPreservesSeamWelding) {
        // Two well-separated dense spherical shells (centers at x = -4 and x = +4, radius = 1)
        // with bridge tets across the 6 m gap exceeding edge_ceiling so batch_capped > 0 exercises
        // compact_mesh_vertices_only(..., &vert_edge_keys) in multi-batch streaming mode.
        constexpr int kShellCount = 320;
        const double golden_angle = std::numbers::pi * (3.0 - std::sqrt(5.0));
        std::vector<glm::dvec3> pts;
        std::vector<float> occ;

        auto add_shell = [&](const glm::dvec3& center) {
            pts.push_back(center);
            occ.push_back(1.0f);
            for (int i = 0; i < kShellCount; ++i) {
                const double y = 1.0 - (2.0 * (static_cast<double>(i) + 0.5)) / static_cast<double>(kShellCount);
                const double rad_xy = std::sqrt(std::max(0.0, 1.0 - y * y));
                const double theta = golden_angle * static_cast<double>(i);
                const glm::dvec3 dir(rad_xy * std::cos(theta), y, rad_xy * std::sin(theta));
                for (const double r : {0.82, 0.96, 1.06, 1.22}) {
                    pts.push_back(center + dir * r);
                    occ.push_back(r < 1.0 ? 0.9f : 0.1f);
                }
            }
        };
        add_shell(glm::dvec3(-4.0, 0.0, 0.0));
        add_shell(glm::dvec3(4.0, 0.0, 0.0));
        // Add an isolated solid outlier cluster at the origin (2.78 m from the nearest open shell
        // >> edge_ceiling = 0.60 m) so crossing bridge tets span the gap and get capped, forcing
        // compact_mesh_vertices_only(batch_mesh, &vert_edge_keys) to run inside streaming batches.
        for (int ix = -1; ix <= 1; ++ix) {
            for (int iy = -1; iy <= 1; ++iy) {
                for (int iz = -1; iz <= 1; ++iz) {
                    pts.emplace_back(0.05 * ix, 0.05 * iy, 0.05 * iz);
                    occ.push_back(0.9f);
                }
            }
        }
        const std::size_t first_open = pts.size();
        // Surround both spheres with exterior open camera anchors.
        for (int i = 0; i < 64; ++i) {
            const double angle = (2.0 * std::numbers::pi * static_cast<double>(i)) / 64.0;
            const double z = (i % 2 == 0) ? 3.5 : -3.5;
            pts.emplace_back(9.0 * std::cos(angle), 9.0 * std::sin(angle), z);
            occ.push_back(0.0f);
        }

        mesh::DelaunaySurfaceOptions opts;
        opts.iso_level = 0.5f;
        opts.first_open_vertex = first_open;
        opts.spacing_floor = 0.05f;
        opts.edge_local_factor = 8.0f;
        opts.edge_ceiling_factor = 12.0f; // 0.60 m << 6 m inter-sphere gap -> caps bridge faces
        opts.bisect_iters = 0;
        opts.max_single_block_points = 300u;
        opts.block_target_points = 300u;
        opts.stream_simplify_world_error = 0.015f;
        opts.stream_flush_tets = 1200u;

        // Also check progress monotonicity on both single-batch KD and multi-batch streaming KD.
        float prev_pct = -1.0f;
        opts.progress = [&](const mesh::MeshProgressEvent& p) {
            EXPECT_GE(p.percent, prev_pct - 1e-4f) << "Progress must be monotonic";
            prev_pct = p.percent;
        };

        auto res = mesh::run_exact_delaunay_surface(pts, occ, {}, opts);
        ASSERT_TRUE(res.has_value()) << (res ? "" : res.error());
        EXPECT_GT(res->block_count, 2u);
        EXPECT_GE(res->stream_batches, 2u);
        EXPECT_GT(res->capped_faces, 0u) << "Test must exercise compact_mesh_vertices_only with vert_edge_keys";

        // Single-batch KD (stream_simplify_world_error > 0, stream_flush_tets huge) must also stay monotonic.
        mesh::DelaunaySurfaceOptions single_batch_opts = opts;
        single_batch_opts.stream_flush_tets = 10'000'000u;
        float prev_single = -1.0f;
        single_batch_opts.progress = [&](const mesh::MeshProgressEvent& p) {
            EXPECT_GE(p.percent, prev_single - 1e-4f) << "Single-batch KD progress must not regress";
            prev_single = p.percent;
        };
        auto single_res = mesh::run_exact_delaunay_surface(pts, occ, {}, single_batch_opts);
        ASSERT_TRUE(single_res.has_value()) << (single_res ? "" : single_res.error());
        EXPECT_EQ(single_res->stream_batches, 0u);
        EXPECT_GT(single_res->capped_faces, 0u);

        // Extract only the two closed spheres (|x - (-4)| < 1.8 or |x - (+4)| < 1.8), excluding
        // the intentionally partially-capped origin outlier bridge cluster, and verify that
        // compact_mesh_vertices_only(..., &vert_edge_keys) keeps both spheres 100% watertight
        // across all streaming seams and matches single-batch sphere area.
        auto extract_spheres_only = [](const mesh::TriangleMesh& m) {
            mesh::TriangleMesh out;
            out.vertices = m.vertices;
            for (const auto& f : m.faces) {
                const glm::vec3 c = (m.vertices[f.x] + m.vertices[f.y] + m.vertices[f.z]) * (1.0f / 3.0f);
                if (std::abs(c.x + 4.0f) < 1.8f || std::abs(c.x - 4.0f) < 1.8f) {
                    out.faces.push_back(f);
                }
            }
            return out;
        };
        const mesh::TriangleMesh stream_spheres = extract_spheres_only(res->mesh);
        const mesh::TriangleMesh single_spheres = extract_spheres_only(single_res->mesh);
        const double single_area = mesh_surface_area(single_spheres);
        EXPECT_NEAR(mesh_surface_area(stream_spheres), single_area, single_area * 0.02);

        for (const auto& [ek, cnt] : count_undirected_edges(stream_spheres)) {
            (void)ek;
            EXPECT_NE(cnt, 1) << "Streaming seam welding with capped bridge faces must have 0 open edges on spheres";
        }
    }

    TEST(DelaunaySurfaceTest, BisectionOneStepExactOnLinearField) {
        // Linear occupancy field f(z) = 1.0 - z across z in [0, 1], with iso_level = 0.90
        // so the exact planar isosurface lies at z = 0.10 (t* = 0.10 along vertical edges).
        std::vector<glm::dvec3> pts;
        std::vector<float> occ;
        for (int ix = 0; ix < 4; ++ix) {
            for (int iy = 0; iy < 4; ++iy) {
                for (const double z : {0.0, 1.0}) {
                    const double jx = 0.013 * static_cast<double>((ix * 3 + iy * 7 + (z > 0.5 ? 1 : 0)) % 5);
                    const double jy = 0.011 * static_cast<double>((ix * 5 + iy * 2 + (z > 0.5 ? 2 : 0)) % 5);
                    pts.emplace_back(static_cast<double>(ix) + jx, static_cast<double>(iy) + jy, z);
                    occ.push_back(static_cast<float>(1.0 - z));
                }
            }
        }

        mesh::DelaunaySurfaceOptions opts;
        opts.iso_level = 0.90f;
        opts.bisect_iters = 1;
        opts.spacing_floor = 0.5f;
        opts.edge_local_factor = 100.0f;
        opts.edge_ceiling_factor = 100.0f;
        opts.edge_occupancy_eval = [](const std::vector<glm::vec3>& queries,
                                      std::vector<float>& out_occ,
                                      std::string& /*err*/) -> bool {
            out_occ.resize(queries.size());
            for (std::size_t i = 0; i < queries.size(); ++i) {
                out_occ[i] = 1.0f - queries[i].z;
            }
            return true;
        };

        auto res = mesh::run_exact_delaunay_surface(pts, occ, {}, opts);
        ASSERT_TRUE(res.has_value()) << (res ? "" : res.error());
        ASSERT_GT(res->mesh.vertices.size(), 0u);
        ASSERT_GT(res->mesh.faces.size(), 0u);

        float max_err = 0.0f;
        for (const auto& v : res->mesh.vertices) {
            max_err = std::max(max_err, std::abs(v.z - 0.10f));
        }
        EXPECT_LT(max_err, 1.0e-4f) << "1-step bisection on exact linear field must not teleport root away from z=0.10";
    }

    TEST(DelaunaySurfaceTest, BisectionHandlesNonFiniteAndFlatBrackets) {
        std::vector<glm::dvec3> pts;
        std::vector<float> occ;
        for (int ix = 0; ix < 3; ++ix) {
            for (int iy = 0; iy < 3; ++iy) {
                for (const double z : {0.0, 1.0}) {
                    const double jx = 0.017 * static_cast<double>((ix * 3 + iy * 5 + (z > 0.5 ? 1 : 0)) % 5);
                    const double jy = 0.013 * static_cast<double>((ix * 2 + iy * 7 + (z > 0.5 ? 2 : 0)) % 5);
                    pts.emplace_back(static_cast<double>(ix) + jx, static_cast<double>(iy) + jy, z);
                    occ.push_back(z < 0.5 ? 0.9f : 0.1f);
                }
            }
        }

        mesh::DelaunaySurfaceOptions opts;
        opts.iso_level = 0.5f;
        opts.bisect_iters = 2;
        opts.spacing_floor = 0.5f;
        opts.edge_local_factor = 100.0f;
        opts.edge_ceiling_factor = 100.0f;
        opts.edge_occupancy_eval = [](const std::vector<glm::vec3>& queries,
                                      std::vector<float>& out_occ,
                                      std::string& /*err*/) -> bool {
            out_occ.resize(queries.size());
            for (std::size_t i = 0; i < queries.size(); ++i) {
                if ((i % 3u) == 0u) {
                    out_occ[i] = std::numeric_limits<float>::quiet_NaN();
                } else if ((i % 3u) == 1u) {
                    out_occ[i] = 0.5f; // exact plateau at iso_level
                } else {
                    out_occ[i] = 0.9f - 0.8f * queries[i].z;
                }
            }
            return true;
        };

        auto res = mesh::run_exact_delaunay_surface(pts, occ, {}, opts);
        ASSERT_TRUE(res.has_value()) << (res ? "" : res.error());
        ASSERT_GT(res->mesh.vertices.size(), 0u);
        for (const auto& v : res->mesh.vertices) {
            EXPECT_TRUE(std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z));
            EXPECT_GE(v.z, -1.0e-5f);
            EXPECT_LE(v.z, 1.0f + 1.0e-5f);
        }
    }

} // namespace
