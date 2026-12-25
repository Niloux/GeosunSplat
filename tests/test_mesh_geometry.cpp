/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <gtest/gtest.h>

#include "core/camera.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "mesh/mesh_settings.hpp"
#include "mesh/mesh_types.hpp"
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
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <numbers>
#include <random>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

    namespace mesh = geosun::splat::mesh;

    TEST(MeshSettingsTest, PresetsAndValidation) {
        const mesh::SplatMeshSettings defaults;
        EXPECT_EQ(defaults.extract_max_width, 1600);
        EXPECT_EQ(defaults.texture_max_width, 0);
        EXPECT_TRUE(defaults.osgb_write_metadata);
        EXPECT_TRUE(defaults.validate().has_value());

        for (const auto preset : {
                 mesh::MeshQualityPreset::Fast,
                 mesh::MeshQualityPreset::Balanced,
                 mesh::MeshQualityPreset::High,
             }) {
            const auto s = mesh::SplatMeshSettings::from_preset(preset);
            EXPECT_TRUE(s.validate().has_value()) << "preset " << static_cast<int>(preset);
            EXPECT_EQ(s.preset, preset);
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

} // namespace
