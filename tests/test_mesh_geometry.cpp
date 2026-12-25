/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <gtest/gtest.h>

#include "mesh/mesh_settings.hpp"
#include "mesh/mesh_types.hpp"

#ifdef _MSC_VER
#pragma warning(push, 0)
#endif
#include "Delaunay_psm.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

#include <cmath>
#include <cstdint>
#include <numbers>
#include <random>
#include <unordered_set>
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

} // namespace
