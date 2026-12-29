/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/environment.hpp"
#include "core/image_codecs.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/splat_data.hpp"
#include "io/init_shards_reader.hpp"
#include "io/scene_bundle.hpp"
#include "io/scene_policy.hpp"
#include "io/tile_shard_format.hpp"
#include "training/partition/block_camera_assigner.hpp"
#include "training/partition/coarse_proxy_sampler.hpp"
#include "training/partition/partition_orchestrator.hpp"
#include "training/partition/scene_partitioner.hpp"

#include <cuda_runtime.h>

#ifdef GSPLAT_ENABLE_MESH
#include "mesh/io/tile_shard_store.hpp"
#endif

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <expected>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

    namespace core = geosun::splat::core;
    namespace io = geosun::splat::io;
    namespace part = geosun::splat::training::partition;
    namespace fs = std::filesystem;

    class ScopedTempDir {
    public:
        explicit ScopedTempDir(const std::string& tag) {
            const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
            path_ = fs::temp_directory_path() /
                    core::utf8_to_path("gsplat_m3_test_" + tag + "_" + std::to_string(ts));
            std::error_code ec;
            core::native_fs::create_directories(path_, ec);
        }
        ~ScopedTempDir() {
            std::error_code ec;
            fs::remove_all(path_, ec);
        }
        [[nodiscard]] const fs::path& path() const noexcept { return path_; }

    private:
        fs::path path_;
    };

    std::shared_ptr<core::Camera> make_fisheye_camera_at(
        const glm::dvec3& center,
        const glm::dvec3& look_dir,
        const int uid) {
        const glm::dvec3 fwd = glm::normalize(look_dir);
        const glm::dvec3 up_ref = (std::abs(fwd.z) < 0.9) ? glm::dvec3(0.0, 0.0, 1.0) : glm::dvec3(0.0, 1.0, 0.0);
        const glm::dvec3 right = glm::normalize(glm::cross(fwd, up_ref));
        const glm::dvec3 down = glm::cross(fwd, right);
        // World-to-camera R rows = [right; down; fwd], t = -R * center.
        std::vector<float> r_vals = {
            static_cast<float>(right.x), static_cast<float>(right.y), static_cast<float>(right.z),
            static_cast<float>(down.x), static_cast<float>(down.y), static_cast<float>(down.z),
            static_cast<float>(fwd.x), static_cast<float>(fwd.y), static_cast<float>(fwd.z),
        };
        std::vector<float> t_vals = {
            static_cast<float>(-glm::dot(right, center)),
            static_cast<float>(-glm::dot(down, center)),
            static_cast<float>(-glm::dot(fwd, center)),
        };
        return std::make_shared<core::Camera>(
            core::Tensor::from_vector(r_vals, {3, 3}, core::Device::CPU),
            core::Tensor::from_vector(t_vals, {3}, core::Device::CPU),
            600.0f, 600.0f, 512.0f, 512.0f,
            core::Tensor{}, core::Tensor{},
            core::CameraModelType::FISHEYE,
            "L/frame_" + std::to_string(uid) + ".jpg",
            fs::path{}, fs::path{},
            1024, 1024,
            uid, 1);
    }

    TEST(PartitioningTest, ContentAwarePartitionBalanceGridAlignmentZSplitAndDisjointOwnership) {
        ScopedTempDir tmp("plan");

        // 1. Skewed 2D scene: 300m x 200m with dense left half and sparse right half.
        std::mt19937 rng(1234u);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::vector<part::DensitySample> samples;
        samples.reserve(4000);
        for (int i = 0; i < 2800; ++i) {
            samples.push_back({{u01(rng) * 100.0, u01(rng) * 200.0, u01(rng) * 8.0}, 1.0});
        }
        for (int i = 0; i < 1200; ++i) {
            samples.push_back({{100.0 + u01(rng) * 200.0, u01(rng) * 200.0, u01(rng) * 8.0}, 1.0});
        }

        part::PartitionPlannerConfig cfg;
        cfg.macro_tile_align_m = 50.0;
        cfg.halo_m = 10.0;
        cfg.target_block_splats = 4'000'000u;
        cfg.max_block_splats = 5'000'000u;

        auto plan_res = part::plan_scene_partition(
            samples, {}, {0.0, 0.0, 0.0}, {300.0, 200.0, 8.0}, 16'000'000u, cfg);
        ASSERT_TRUE(plan_res.has_value()) << plan_res.error();
        const auto& plan = *plan_res;
        EXPECT_GE(plan.blocks.size(), 4u);
        EXPECT_FALSE(plan.has_z_split);

        // Verify load balance: every block estimated splats stays close to budget.
        std::size_t max_est = 0;
        for (const auto& b : plan.blocks) {
            max_est = std::max(max_est, b.estimated_splats);
            EXPECT_GT(b.core_max.x, b.core_min.x);
            EXPECT_GT(b.core_max.y, b.core_min.y);
            EXPECT_LE(b.halo_min.x, b.core_min.x);
            EXPECT_GE(b.halo_max.x, b.core_max.x);
        }
        EXPECT_LE(max_est, 6'000'000u);

        // Verify exact disjoint Core ownership across random interior points AND exact cut-face coordinates.
        std::vector<glm::dvec3> test_pts;
        test_pts.reserve(2500);
        for (int i = 0; i < 2000; ++i) {
            test_pts.emplace_back(u01(rng) * 300.0, u01(rng) * 200.0, u01(rng) * 8.0);
        }
        // Explicitly test points right on every block's min/max faces and scene outer corners!
        for (const auto& b : plan.blocks) {
            const glm::dvec3 mid = 0.5 * (b.core_min + b.core_max);
            test_pts.emplace_back(b.core_min.x, mid.y, mid.z);
            test_pts.emplace_back(b.core_max.x, mid.y, mid.z);
            test_pts.emplace_back(mid.x, b.core_min.y, mid.z);
            test_pts.emplace_back(mid.x, b.core_max.y, mid.z);
        }
        test_pts.emplace_back(0.0, 0.0, 0.0);
        test_pts.emplace_back(300.0, 200.0, 8.0);
        for (const auto& p : test_pts) {
            int owners = 0;
            for (const auto& b : plan.blocks) {
                if (b.owns_core_point(p)) {
                    ++owners;
                }
            }
            EXPECT_EQ(owners, 1) << "Point (" << p.x << "," << p.y << "," << p.z
                                 << ") owned by " << owners << " blocks";
        }
        // Exterior points strictly outside [world_min, world_max] must have 0 owners.
        for (const auto& outside_pt : std::array<glm::dvec3, 4>{
                 glm::dvec3{-0.1, 100.0, 4.0},
                 glm::dvec3{300.1, 100.0, 4.0},
                 glm::dvec3{150.0, 200.1, 4.0},
                 glm::dvec3{150.0, 100.0, 8.1},
             }) {
            int owners = 0;
            for (const auto& b : plan.blocks) {
                if (b.owns_core_point(outside_pt)) {
                    ++owners;
                }
            }
            EXPECT_EQ(owners, 0) << "Exterior point must not be owned by any block core";
        }

        // Atomic plan save / reload + tamper detection.
        const fs::path plan_path = tmp.path() / "partition_plan.json";
        ASSERT_TRUE(part::save_partition_plan_atomic(plan_path, plan).has_value());
        const auto reloaded = part::load_partition_plan(plan_path);
        ASSERT_TRUE(reloaded.has_value()) << reloaded.error();
        EXPECT_EQ(reloaded->plan_hash, plan.plan_hash);
        EXPECT_EQ(reloaded->blocks.size(), plan.blocks.size());

        // Corrupt a coordinate in JSON -> hash verification must reject it.
        {
            std::ifstream ifs(plan_path);
            std::string raw((std::istreambuf_iterator<char>(ifs)), {});
            const auto p2 = raw.find("10.0");
            ASSERT_NE(p2, std::string::npos);
            raw.replace(p2, 4, "11.0");
            std::ofstream ofs(plan_path, std::ios::binary | std::ios::trunc);
            ofs << raw;
        }
        EXPECT_FALSE(part::load_partition_plan(plan_path).has_value());

        // 2. Multi-floor dense column triggers 3D Z split cleanly when XY cannot split further.
        std::vector<part::DensitySample> multifloor;
        multifloor.reserve(2000);
        for (int i = 0; i < 1000; ++i) {
            multifloor.push_back({{u01(rng) * 25.0, u01(rng) * 25.0, u01(rng) * 3.0}, 1.0});
            multifloor.push_back({{u01(rng) * 25.0, u01(rng) * 25.0, 15.0 + u01(rng) * 3.0}, 1.0});
        }
        part::PartitionPlannerConfig zcfg;
        zcfg.halo_m = 2.0;
        zcfg.min_block_extent_m = 20.0; // prevents XY split of 25x25m column
        zcfg.max_block_splats = 4'000'000u;
        zcfg.z_split_min_span_m = 12.0;
        auto zplan = part::plan_scene_partition(
            multifloor, {}, {0.0, 0.0, 0.0}, {25.0, 25.0, 18.0}, 8'000'000u, zcfg);
        ASSERT_TRUE(zplan.has_value()) << zplan.error();
        EXPECT_TRUE(zplan->has_z_split);
        EXPECT_EQ(zplan->blocks.size(), 2u);
        EXPECT_GT(zplan->blocks[0].core_max.z, 3.0);
        EXPECT_LT(zplan->blocks[0].core_max.z, 15.0);
        // Exterior Z faces keep lightweight min(halo_m, 2.0) margin; interior Z halo is clamped.
        EXPECT_DOUBLE_EQ(zplan->blocks[0].halo_min.z, -2.0);
        EXPECT_DOUBLE_EQ(zplan->blocks[1].halo_max.z, 20.0);
        EXPECT_LE(zplan->blocks[0].halo_max.z - zplan->blocks[0].core_max.z,
                  0.25 * (zplan->blocks[0].core_max.z - zplan->blocks[0].core_min.z) + 1e-6);
        EXPECT_LE(zplan->blocks[1].core_min.z - zplan->blocks[1].halo_min.z,
                  0.25 * (zplan->blocks[1].core_max.z - zplan->blocks[1].core_min.z) + 1e-6);
    }

    TEST(PartitioningTest, CoreBudgetDecouplingAdaptiveHaloAndExteriorMargins) {
        std::mt19937 rng(4242u);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::vector<part::DensitySample> samples;
        samples.reserve(4000);
        for (int i = 0; i < 4000; ++i) {
            samples.push_back({{u01(rng) * 100.0, u01(rng) * 100.0, u01(rng) * 8.0}, 1.0});
        }

        // 1. 100m x 100m uniform scene, 10M total splats, target=4.0M, max=5.8M, halo=10.0.
        //    Core split threshold = min(5.8M, 4.0M * 1.15) = 4.6M => must split into >= 3 blocks.
        part::PartitionPlannerConfig cfg;
        cfg.macro_tile_align_m = 50.0;
        cfg.halo_m = 10.0;
        cfg.target_block_splats = 4'000'000u;
        cfg.max_block_splats = 5'800'000u;

        const auto plan = part::plan_scene_partition(
            samples, {}, {0.0, 0.0, 0.0}, {100.0, 100.0, 8.0}, 10'000'000u, cfg);
        ASSERT_TRUE(plan.has_value()) << plan.error();
        EXPECT_GE(plan->blocks.size(), 3u);
        EXPECT_FALSE(plan->has_z_split);

        constexpr double kTol = 1e-9;
        for (const auto& b : plan->blocks) {
            EXPECT_LE(b.estimated_splats, 4'800'000u);
            const double dx = b.core_max.x - b.core_min.x;
            const double dy = b.core_max.y - b.core_min.y;
            const double short_xy = std::min(dx, dy);
            const double expected_halo = std::clamp(0.15 * short_xy, 4.0, 10.0);
            EXPECT_NEAR(b.halo_m, expected_halo, kTol);
            if (short_xy <= 50.0 + kTol) {
                EXPECT_LT(b.halo_m, 10.0);
            }

            const double ext_margin = std::min(b.halo_m, 2.0);
            EXPECT_NEAR(b.core_min.x - b.halo_min.x, b.has_neighbor_x_neg ? b.halo_m : ext_margin, kTol);
            EXPECT_NEAR(b.halo_max.x - b.core_max.x, b.has_neighbor_x_pos ? b.halo_m : ext_margin, kTol);
            EXPECT_NEAR(b.core_min.y - b.halo_min.y, b.has_neighbor_y_neg ? b.halo_m : ext_margin, kTol);
            EXPECT_NEAR(b.halo_max.y - b.core_max.y, b.has_neighbor_y_pos ? b.halo_m : ext_margin, kTol);
            EXPECT_NEAR(b.core_min.z - b.halo_min.z, ext_margin, kTol);
            EXPECT_NEAR(b.halo_max.z - b.core_max.z, ext_margin, kTol);
        }

        // 2. Explicit halo_m=2.5 with default adaptive_halo=true keeps floor = min(4.0, 2.5) = 2.5.
        part::PartitionPlannerConfig small_halo_cfg = cfg;
        small_halo_cfg.halo_m = 2.5;
        const auto small_plan = part::plan_scene_partition(
            samples, {}, {0.0, 0.0, 0.0}, {100.0, 100.0, 8.0}, 10'000'000u, small_halo_cfg);
        ASSERT_TRUE(small_plan.has_value()) << small_plan.error();
        ASSERT_GE(small_plan->blocks.size(), 3u);
        for (const auto& b : small_plan->blocks) {
            EXPECT_DOUBLE_EQ(b.halo_m, 2.5);
            EXPECT_NEAR(b.core_min.z - b.halo_min.z, 2.0, kTol);
            EXPECT_NEAR(b.halo_max.z - b.core_max.z, 2.0, kTol);
        }

        // 2b. Explicit adaptive_halo=false preserves full config.halo_m on interior faces across all blocks.
        part::PartitionPlannerConfig fixed_halo_cfg = cfg;
        fixed_halo_cfg.adaptive_halo = false;
        const auto fixed_plan = part::plan_scene_partition(
            samples, {}, {0.0, 0.0, 0.0}, {100.0, 100.0, 8.0}, 10'000'000u, fixed_halo_cfg);
        ASSERT_TRUE(fixed_plan.has_value()) << fixed_plan.error();
        ASSERT_GE(fixed_plan->blocks.size(), 3u);
        for (const auto& b : fixed_plan->blocks) {
            EXPECT_DOUBLE_EQ(b.halo_m, 10.0);
            EXPECT_NEAR(b.core_min.x - b.halo_min.x, b.has_neighbor_x_neg ? 10.0 : 2.0, kTol);
            EXPECT_NEAR(b.halo_max.x - b.core_max.x, b.has_neighbor_x_pos ? 10.0 : 2.0, kTol);
            EXPECT_NEAR(b.core_min.y - b.halo_min.y, b.has_neighbor_y_neg ? 10.0 : 2.0, kTol);
            EXPECT_NEAR(b.halo_max.y - b.core_max.y, b.has_neighbor_y_pos ? 10.0 : 2.0, kTol);
        }

        // 3. Empty-sample node splits cleanly without NaN/div-by-zero and never triggers Z-split.
        const auto empty_plan = part::plan_scene_partition(
            {}, {}, {0.0, 0.0, 0.0}, {100.0, 100.0, 16.0}, 10'000'000u, cfg);
        ASSERT_TRUE(empty_plan.has_value()) << empty_plan.error();
        EXPECT_GE(empty_plan->blocks.size(), 3u);
        EXPECT_FALSE(empty_plan->has_z_split);
        for (const auto& b : empty_plan->blocks) {
            EXPECT_TRUE(std::isfinite(b.core_min.x) && std::isfinite(b.core_max.x));
            EXPECT_TRUE(std::isfinite(b.halo_min.x) && std::isfinite(b.halo_max.x));
            EXPECT_TRUE(std::isfinite(b.halo_m));
        }
    }

    TEST(PartitioningTest, SoftGridAlignmentYieldsToLowDensityValleyAndDualAxisSelection) {
        part::PartitionPlannerConfig cfg;
        cfg.macro_tile_align_m = 50.0;
        cfg.halo_m = 10.0;
        cfg.min_block_extent_m = 20.0;
        cfg.force_block_count = 2u;

        // Low-discrepancy 2D R2 sequence avoids artificial empty-bin aliasing on 64-bin histograms.
        auto r2_point = [](const int i) -> std::pair<double, double> {
            constexpr double g1 = 0.7548776662466927;
            constexpr double g2 = 0.5698402909980532;
            const double ux = std::fmod(0.5 + g1 * static_cast<double>(i), 1.0);
            const double uy = std::fmod(0.5 + g2 * static_cast<double>(i), 1.0);
            return {ux, uy};
        };

        // 1. 120m x 80m scene with a dense wall centered on x=50m and an empty corridor at x=60m.
        //    Cut must avoid the dense wall at x=50m and land near the valley x in [56, 64].
        {
            std::vector<part::DensitySample> samples;
            samples.reserve(4400);
            // Uniform background across [0, 120] x [0, 80] excluding the corridor [56.5, 63.5].
            for (int i = 0; i < 4000; ++i) {
                const auto [ux, uy] = r2_point(i);
                const double x = ux * 120.0;
                if (x >= 56.5 && x <= 63.5) {
                    continue;
                }
                samples.push_back({{x, uy * 80.0, 2.0}, 1.0});
            }
            // Dense wall centered directly on the 50m macro grid line (balanced enough that x=60 stays in [0.3, 0.7]).
            for (int i = 0; i < 800; ++i) {
                const auto [ux, uy] = r2_point(i + 10000);
                samples.push_back({{47.5 + ux * 5.0, uy * 80.0, 2.0}, 1.0});
            }
            const auto plan = part::plan_scene_partition(
                samples, {}, {0.0, 0.0, 0.0}, {120.0, 80.0, 8.0}, 8'000'000u, cfg);
            ASSERT_TRUE(plan.has_value()) << plan.error();
            ASSERT_EQ(plan->blocks.size(), 2u);
            const double cut_x = plan->blocks[0].core_max.x;
            EXPECT_GT(cut_x, 56.0);
            EXPECT_LT(cut_x, 64.0);
            EXPECT_DOUBLE_EQ(plan->blocks[0].core_min.y, 0.0);
            EXPECT_DOUBLE_EQ(plan->blocks[0].core_max.y, 80.0);
        }

        // 2. Uniform 120m x 80m scene: 20% soft alignment bonus snaps cut cleanly to x=50m.
        {
            std::vector<part::DensitySample> uniform;
            uniform.reserve(4096);
            for (int i = 0; i < 4096; ++i) {
                const auto [ux, uy] = r2_point(i);
                uniform.push_back({{ux * 120.0, uy * 80.0, 2.0}, 1.0});
            }
            const auto plan = part::plan_scene_partition(
                uniform, {}, {0.0, 0.0, 0.0}, {120.0, 80.0, 8.0}, 8'000'000u, cfg);
            ASSERT_TRUE(plan.has_value()) << plan.error();
            ASSERT_EQ(plan->blocks.size(), 2u);
            EXPECT_NEAR(plan->blocks[0].core_max.x, 50.0, 1e-6);
        }

        // 3. 100m x 90m scene (aspect < 1.8) with a zero-density gap at Y=45m and uniform X:
        //    dual-axis scoring picks the Y cut over the slightly longer X axis.
        {
            std::vector<part::DensitySample> samples;
            samples.reserve(4096);
            for (int i = 0; i < 4096; ++i) {
                const auto [ux, uy] = r2_point(i);
                const double y = uy * 90.0;
                if (y >= 41.0 && y <= 49.0) {
                    continue;
                }
                samples.push_back({{ux * 100.0, y, 2.0}, 1.0});
            }
            const auto plan = part::plan_scene_partition(
                samples, {}, {0.0, 0.0, 0.0}, {100.0, 90.0, 8.0}, 8'000'000u, cfg);
            ASSERT_TRUE(plan.has_value()) << plan.error();
            ASSERT_EQ(plan->blocks.size(), 2u);
            EXPECT_DOUBLE_EQ(plan->blocks[0].core_min.x, 0.0);
            EXPECT_DOUBLE_EQ(plan->blocks[0].core_max.x, 100.0);
            const double cut_y = plan->blocks[0].core_max.y;
            EXPECT_GT(cut_y, 41.0);
            EXPECT_LT(cut_y, 49.0);
        }
    }

    TEST(PartitioningTest, BimodalMultiFloorZSplitTriggersBeforeXYExhaustionAndRejectsUnimodalOutdoor) {
        std::mt19937 rng(7331u);
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        part::PartitionPlannerConfig cfg;
        cfg.macro_tile_align_m = 50.0;
        cfg.halo_m = 10.0;
        cfg.min_block_extent_m = 20.0;
        cfg.target_block_splats = 4'000'000u;
        cfg.max_block_splats = 5'800'000u;

        // Case A (multi-floor, XY > 40m so XY IS splittable, min_xy=50 <= 2.5*min_ext=50):
        // 50m x 50m x 16m building with dense floors z in [0, 2.5] and [12.5, 15.5], empty shaft between.
        {
            std::vector<part::DensitySample> multifloor;
            multifloor.reserve(4000);
            for (int i = 0; i < 2000; ++i) {
                multifloor.push_back({{u01(rng) * 50.0, u01(rng) * 50.0, u01(rng) * 2.5}, 1.0});
                multifloor.push_back({{u01(rng) * 50.0, u01(rng) * 50.0, 12.5 + u01(rng) * 3.0}, 1.0});
            }
            const auto plan = part::plan_scene_partition(
                multifloor, {}, {0.0, 0.0, 0.0}, {50.0, 50.0, 16.0}, 8'000'000u, cfg);
            ASSERT_TRUE(plan.has_value()) << plan.error();
            EXPECT_TRUE(plan->has_z_split);
            ASSERT_EQ(plan->blocks.size(), 2u);
            const double cut_z = plan->blocks[0].core_max.z;
            EXPECT_GE(cut_z, 3.2);
            EXPECT_LE(cut_z, 12.5);
            EXPECT_GE(plan->blocks[0].core_max.z - plan->blocks[0].core_min.z, 3.2);
            EXPECT_GE(plan->blocks[1].core_max.z - plan->blocks[1].core_min.z, 3.2);
            // Exterior Z faces keep min(blk.halo_m, 2.0) = 2.0 margin.
            EXPECT_DOUBLE_EQ(plan->blocks[0].halo_min.z, -2.0);
            EXPECT_DOUBLE_EQ(plan->blocks[1].halo_max.z, 18.0);
        }

        // Case A2 (tall wide building triggering via span_z >= 0.45 * min(span_x, span_y)):
        // 60m x 60m x 28m (min_xy=60 > 50, span_z=28 >= 27).
        {
            std::vector<part::DensitySample> tall_multifloor;
            tall_multifloor.reserve(4000);
            for (int i = 0; i < 2000; ++i) {
                tall_multifloor.push_back({{u01(rng) * 60.0, u01(rng) * 60.0, u01(rng) * 3.0}, 1.0});
                tall_multifloor.push_back({{u01(rng) * 60.0, u01(rng) * 60.0, 24.0 + u01(rng) * 3.5}, 1.0});
            }
            const auto plan = part::plan_scene_partition(
                tall_multifloor, {}, {0.0, 0.0, 0.0}, {60.0, 60.0, 28.0}, 8'000'000u, cfg);
            ASSERT_TRUE(plan.has_value()) << plan.error();
            EXPECT_TRUE(plan->has_z_split);
            ASSERT_EQ(plan->blocks.size(), 2u);
            const double cut_z = plan->blocks[0].core_max.z;
            EXPECT_GE(cut_z, 3.2);
            EXPECT_LE(cut_z, 24.8);
        }

        // Case B (Review Focus #4 — unimodal outdoor ground + continuous decaying tree canopy):
        // 50m x 50m x 16m outdoor block must NOT falsely Z-split.
        {
            std::vector<part::DensitySample> outdoor;
            outdoor.reserve(5000);
            for (int i = 0; i < 3000; ++i) {
                outdoor.push_back({{u01(rng) * 50.0, u01(rng) * 50.0, u01(rng) * 2.0}, 1.0});
            }
            // Monotonically decaying continuous canopy from z=2 to z=16 (exponential rejection sampling).
            int canopy_added = 0;
            while (canopy_added < 2000) {
                const double z = 2.0 + u01(rng) * 14.0;
                const double accept_p = std::exp(-(z - 2.0) / 5.0);
                if (u01(rng) <= accept_p) {
                    outdoor.push_back({{u01(rng) * 50.0, u01(rng) * 50.0, z}, 1.0});
                    ++canopy_added;
                }
            }
            const auto plan = part::plan_scene_partition(
                outdoor, {}, {0.0, 0.0, 0.0}, {50.0, 50.0, 16.0}, 8'000'000u, cfg);
            ASSERT_TRUE(plan.has_value()) << plan.error();
            EXPECT_FALSE(plan->has_z_split);
            EXPECT_GE(plan->blocks.size(), 2u);
        }
    }

    TEST(PartitioningTest, BimodalOutdoorTallForestCanopyWithGroundCamerasAndEmptyAirDoesNotZSplit) {
        std::mt19937 rng(20261228u);
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        part::PartitionPlannerConfig cfg;
        cfg.macro_tile_align_m = 50.0;
        cfg.halo_m = 10.0;
        cfg.min_block_extent_m = 20.0;
        cfg.target_block_splats = 4'000'000u;
        cfg.max_block_splats = 5'800'000u;

        // Subcase A: 90m x 120m outdoor park with 26m empty sky air above trees, genuine bimodal
        // ground + thin trunks + dense canopy (valley/peak < 0.25), and 400 ground-only cameras.
        // Must split in XY only and never slice tree trunks horizontally.
        {
            std::vector<part::DensitySample> samples;
            samples.reserve(8350);
            for (int i = 0; i < 4000; ++i) {
                samples.push_back({{u01(rng) * 90.0, u01(rng) * 120.0, -1.0 + u01(rng) * 2.5}, 1.0});
            }
            for (int i = 0; i < 350; ++i) {
                samples.push_back({{u01(rng) * 90.0, u01(rng) * 120.0, 1.5 + u01(rng) * 3.5}, 1.0});
            }
            for (int i = 0; i < 4000; ++i) {
                samples.push_back({{u01(rng) * 90.0, u01(rng) * 120.0, 5.0 + u01(rng) * 8.0}, 1.0});
            }
            std::vector<glm::dvec3> cameras;
            cameras.reserve(400);
            for (int i = 0; i < 400; ++i) {
                cameras.emplace_back(u01(rng) * 90.0, u01(rng) * 120.0, 0.5 + u01(rng) * 1.3);
            }

            const auto plan = part::plan_scene_partition(
                samples, cameras, {0.0, 0.0, -4.0}, {90.0, 120.0, 41.0}, 16'000'000u, cfg);
            ASSERT_TRUE(plan.has_value()) << plan.error();
            EXPECT_FALSE(plan->has_z_split);
            EXPECT_GE(plan->blocks.size(), 4u);
        }

        // Subcase B: real 2-floor 50m x 50m building with cameras on both floors and 20m empty air
        // above the roof (eff_span_z ~ 15.5m still passes Gate 3 via min_xy <= 2.5 * min_ext).
        {
            std::vector<part::DensitySample> samples;
            samples.reserve(4000);
            for (int i = 0; i < 2000; ++i) {
                samples.push_back({{u01(rng) * 50.0, u01(rng) * 50.0, u01(rng) * 2.5}, 1.0});
                samples.push_back({{u01(rng) * 50.0, u01(rng) * 50.0, 12.5 + u01(rng) * 3.0}, 1.0});
            }
            std::vector<glm::dvec3> cameras;
            cameras.reserve(200);
            for (int i = 0; i < 100; ++i) {
                cameras.emplace_back(u01(rng) * 50.0, u01(rng) * 50.0, 1.5);
                cameras.emplace_back(u01(rng) * 50.0, u01(rng) * 50.0, 13.5);
            }

            const auto plan = part::plan_scene_partition(
                samples, cameras, {0.0, 0.0, 0.0}, {50.0, 50.0, 36.0}, 8'000'000u, cfg);
            ASSERT_TRUE(plan.has_value()) << plan.error();
            EXPECT_TRUE(plan->has_z_split);
            ASSERT_EQ(plan->blocks.size(), 2u);
            const double cut_z = plan->blocks[0].core_max.z;
            EXPECT_GE(cut_z, 3.2);
            EXPECT_LE(cut_z, 12.5);
            std::size_t below = 0;
            std::size_t above = 0;
            for (const auto& c : cameras) {
                if (c.z < cut_z) {
                    ++below;
                } else {
                    ++above;
                }
            }
            EXPECT_GT(below, 0u);
            EXPECT_GT(above, 0u);
        }
    }

    TEST(PartitioningTest, UnimodalDecayingCanopyWithTopTwoPercentTailDoesNotZSplitWithoutXY) {
        std::mt19937 rng(20261229u);
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        part::PartitionPlannerConfig cfg;
        cfg.macro_tile_align_m = 50.0;
        cfg.halo_m = 10.0;
        cfg.min_block_extent_m = 20.0;
        cfg.target_block_splats = 4'000'000u;
        cfg.max_block_splats = 5'800'000u;

        // !can_xy (30m x 30m < 2 * min_ext = 40m), no cameras.
        // 10,000 samples: 2% below p02 (0.5m), 69% dense lower canopy in [0.5, 3.5),
        // 27% monotonically decaying upper canopy across [3.5, 32.5], and 2% sparse tail > 32.5m.
        // Clamping the upper 2% tail into bin 63 manufactures a fake spike (~174 vs ~52 valley)
        // that triggers a bogus Z split even though the true density strictly decreases with Z.
        std::vector<part::DensitySample> samples;
        samples.reserve(10000);
        for (int i = 0; i < 200; ++i) {
            samples.push_back({{u01(rng) * 30.0, u01(rng) * 30.0, 0.50 * (static_cast<double>(i) / 199.0)}, 1.0});
        }
        for (int i = 0; i < 6875; ++i) {
            const double t = static_cast<double>(i) / 6874.0;
            // Dense peak near z=0.5..3.5 tapering sharply into the upper canopy.
            const double z = 0.5 + 2.99 * (t * t);
            samples.push_back({{u01(rng) * 30.0, u01(rng) * 30.0, z}, 1.0});
        }
        // Monotonically non-increasing density across the 58 bins covering [3.5, 32.5]:
        // 52 down to 41 samples per 0.5m bin (total = 2,725).
        int upper_added = 0;
        for (int k = 0; k < 58; ++k) {
            const int cnt = 52 - (k * 11) / 57;
            const double z0 = 3.5 + 0.5 * static_cast<double>(k);
            for (int j = 0; j < cnt; ++j) {
                const double z = z0 + 0.5 * (static_cast<double>(j) + 0.5) / static_cast<double>(cnt);
                samples.push_back({{u01(rng) * 30.0, u01(rng) * 30.0, z}, 1.0});
                ++upper_added;
            }
        }
        ASSERT_EQ(upper_added, 2725);
        for (int i = 0; i < 200; ++i) {
            samples.push_back({{u01(rng) * 30.0, u01(rng) * 30.0, 32.6 + 3.4 * u01(rng)}, 1.0});
        }
        ASSERT_EQ(samples.size(), 10000u);

        const auto plan = part::plan_scene_partition(
            samples, {}, {0.0, 0.0, 0.0}, {30.0, 30.0, 36.0}, 8'000'000u, cfg);
        ASSERT_TRUE(plan.has_value()) << plan.error();
        EXPECT_FALSE(plan->has_z_split);
        EXPECT_EQ(plan->blocks.size(), 1u);
    }

    TEST(PartitioningTest, TallTreeZeroCameraSubblockAndExteriorCamerasDoNotZSplitWhenXYPossible) {
        std::mt19937 rng(20261230u);
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        part::PartitionPlannerConfig cfg;
        cfg.macro_tile_align_m = 50.0;
        cfg.halo_m = 10.0;
        cfg.min_block_extent_m = 20.0;
        cfg.target_block_splats = 4'000'000u;
        cfg.max_block_splats = 5'800'000u;

        // Subcase A: scene has ground cameras in the west half (x in [5, 45]), while the east
        // 50m x 50m tall-tree sub-block (x in [52, 100]) has 0 cameras and can_xy == true.
        // The east sub-block must NOT bypass multilevel camera gating and slice tree trunks.
        {
            std::vector<part::DensitySample> samples;
            samples.reserve(12350);
            for (int i = 0; i < 4000; ++i) {
                samples.push_back({{u01(rng) * 48.0, u01(rng) * 50.0, -1.0 + u01(rng) * 2.5}, 1.0});
            }
            for (int i = 0; i < 4000; ++i) {
                samples.push_back({{52.0 + u01(rng) * 48.0, u01(rng) * 50.0, -1.0 + u01(rng) * 2.5}, 1.0});
            }
            for (int i = 0; i < 350; ++i) {
                samples.push_back({{52.0 + u01(rng) * 48.0, u01(rng) * 50.0, 1.5 + u01(rng) * 3.5}, 1.0});
            }
            for (int i = 0; i < 4000; ++i) {
                samples.push_back({{52.0 + u01(rng) * 48.0, u01(rng) * 50.0, 5.0 + u01(rng) * 8.0}, 1.0});
            }
            std::vector<glm::dvec3> cameras;
            cameras.reserve(200);
            for (int i = 0; i < 200; ++i) {
                cameras.emplace_back(5.0 + u01(rng) * 40.0, 5.0 + u01(rng) * 40.0, 0.5 + u01(rng) * 1.3);
            }

            const auto plan = part::plan_scene_partition(
                samples, cameras, {0.0, 0.0, -4.0}, {100.0, 50.0, 41.0}, 16'000'000u, cfg);
            ASSERT_TRUE(plan.has_value()) << plan.error();
            EXPECT_FALSE(plan->has_z_split);
            EXPECT_GE(plan->blocks.size(), 3u);
        }

        // Subcase B: tall-tree block has 0 cameras inside [world_min, world_max], while high/low
        // cameras lie outside the cropbox (x = 70.0 > world_max.x = 50.0). Out-of-bounds cameras
        // must not populate root.cam_indices or authorize a Z split on the edge block.
        {
            std::vector<part::DensitySample> samples;
            samples.reserve(8350);
            for (int i = 0; i < 4000; ++i) {
                samples.push_back({{u01(rng) * 50.0, u01(rng) * 50.0, -1.0 + u01(rng) * 2.5}, 1.0});
            }
            for (int i = 0; i < 350; ++i) {
                samples.push_back({{u01(rng) * 50.0, u01(rng) * 50.0, 1.5 + u01(rng) * 3.5}, 1.0});
            }
            for (int i = 0; i < 4000; ++i) {
                samples.push_back({{u01(rng) * 50.0, u01(rng) * 50.0, 5.0 + u01(rng) * 8.0}, 1.0});
            }
            std::vector<glm::dvec3> exterior_cameras;
            exterior_cameras.reserve(40);
            for (int i = 0; i < 20; ++i) {
                exterior_cameras.emplace_back(70.0, 25.0, 1.0);
                exterior_cameras.emplace_back(70.0, 25.0, 11.0);
            }

            const auto plan = part::plan_scene_partition(
                samples, exterior_cameras, {0.0, 0.0, -4.0}, {50.0, 50.0, 41.0}, 8'000'000u, cfg);
            ASSERT_TRUE(plan.has_value()) << plan.error();
            EXPECT_FALSE(plan->has_z_split);
            EXPECT_GE(plan->blocks.size(), 2u);
        }
    }

    TEST(PartitioningTest, HoveringDroneCamerasInEmptyAirDoNotTriggerZSplit) {
        std::mt19937 rng(20261231u);
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        part::PartitionPlannerConfig cfg;
        cfg.macro_tile_align_m = 50.0;
        cfg.halo_m = 10.0;
        cfg.min_block_extent_m = 20.0;
        cfg.target_block_splats = 4'000'000u;
        cfg.max_block_splats = 5'800'000u;

        // Subcase A: single-layer ground/low building (z in [0, 2.5]). West half is dense geometry,
        // east half is sparse geometry plus 100 ground cameras (z=1.5) and 100 hovering drone
        // cameras in empty air (z=20.0). Camera centers must NOT pollute occupied Z bounds or the
        // Z histogram and trigger a bogus empty-air Z split.
        {
            std::vector<part::DensitySample> samples;
            samples.reserve(8400);
            for (int i = 0; i < 8000; ++i) {
                samples.push_back({{u01(rng) * 48.0, u01(rng) * 50.0, u01(rng) * 2.5}, 1.0});
            }
            for (int i = 0; i < 400; ++i) {
                samples.push_back({{52.0 + u01(rng) * 48.0, u01(rng) * 50.0, u01(rng) * 2.5}, 1.0});
            }
            std::vector<glm::dvec3> cameras;
            cameras.reserve(200);
            for (int i = 0; i < 100; ++i) {
                cameras.emplace_back(55.0 + u01(rng) * 40.0, 5.0 + u01(rng) * 40.0, 1.5);
                cameras.emplace_back(55.0 + u01(rng) * 40.0, 5.0 + u01(rng) * 40.0, 20.0);
            }

            const auto plan = part::plan_scene_partition(
                samples, cameras, {0.0, 0.0, 0.0}, {100.0, 50.0, 25.0}, 28'000'000u, cfg);
            ASSERT_TRUE(plan.has_value()) << plan.error();
            EXPECT_FALSE(plan->has_z_split);
        }

        // Subcase B: zero geometry samples + two vertical camera layers must never Z-split.
        {
            std::vector<glm::dvec3> cameras;
            cameras.reserve(40);
            for (int i = 0; i < 20; ++i) {
                cameras.emplace_back(15.0, 15.0, 1.5);
                cameras.emplace_back(15.0, 15.0, 20.0);
            }

            const auto plan = part::plan_scene_partition(
                {}, cameras, {0.0, 0.0, 0.0}, {30.0, 30.0, 25.0}, 8'000'000u, cfg);
            ASSERT_TRUE(plan.has_value()) << plan.error();
            EXPECT_FALSE(plan->has_z_split);
            EXPECT_EQ(plan->blocks.size(), 1u);
        }
    }

    TEST(PartitioningTest, ClampedMedianFallbackNeverBeatsBalancedXYOrBimodalZ) {
        auto r2_point = [](const int i) -> std::pair<double, double> {
            constexpr double g1 = 0.7548776662466927;
            constexpr double g2 = 0.5698402909980532;
            return {std::fmod(0.5 + g1 * static_cast<double>(i), 1.0),
                    std::fmod(0.5 + g2 * static_cast<double>(i), 1.0)};
        };

        // 1. All samples clustered in x in [5, 10] inside [0, 100] x [0, 80] x [0, 8].
        //    X has no candidate in f in [0.30, 0.70] (clamped-median fallback at x=20 scores 0.285),
        //    while Y has a healthy balanced cut (~1.06..1.32). Y must win (no empty dead block).
        {
            std::vector<part::DensitySample> samples;
            samples.reserve(4000);
            for (int i = 0; i < 4000; ++i) {
                const auto [ux, uy] = r2_point(i);
                samples.push_back({{5.0 + ux * 5.0, uy * 80.0, 2.0}, 1.0});
            }
            part::PartitionPlannerConfig cfg;
            cfg.macro_tile_align_m = 50.0;
            cfg.halo_m = 10.0;
            cfg.min_block_extent_m = 20.0;
            cfg.force_block_count = 2u;

            const auto plan = part::plan_scene_partition(
                samples, {}, {0.0, 0.0, 0.0}, {100.0, 80.0, 8.0}, 8'000'000u, cfg);
            ASSERT_TRUE(plan.has_value()) << plan.error();
            ASSERT_EQ(plan->blocks.size(), 2u);
            EXPECT_DOUBLE_EQ(plan->blocks[0].core_min.x, 0.0);
            EXPECT_DOUBLE_EQ(plan->blocks[0].core_max.x, 100.0);
            EXPECT_GE(plan->blocks[0].estimated_splats, 2'400'000u);
            EXPECT_GE(plan->blocks[1].estimated_splats, 2'400'000u);
        }

        // 2. All samples clustered in x,y in [5, 10] inside [0, 50] x [0, 50] x [0, 16] with two
        //    dense floors and a light nonzero shaft (valley_val / mean_density ~ 0.27 -> Z score
        //    ~0.354 > 0.285 X/Y fallback, yet valley/peak ~0.16 <= 0.35). Valid bimodal Z must win.
        {
            std::vector<part::DensitySample> samples;
            samples.reserve(4000);
            for (int i = 0; i < 1700; ++i) {
                const auto [ux, uy] = r2_point(i);
                samples.push_back({{5.0 + ux * 5.0, 5.0 + uy * 5.0, (static_cast<double>(i) / 1700.0) * 3.0}, 1.0});
            }
            for (int i = 0; i < 600; ++i) {
                const auto [ux, uy] = r2_point(i + 5000);
                samples.push_back({{5.0 + ux * 5.0, 5.0 + uy * 5.0, 3.0 + (static_cast<double>(i) / 600.0) * 9.0}, 1.0});
            }
            for (int i = 0; i < 1700; ++i) {
                const auto [ux, uy] = r2_point(i + 10000);
                samples.push_back({{5.0 + ux * 5.0, 5.0 + uy * 5.0, 12.0 + (static_cast<double>(i) / 1700.0) * 4.0}, 1.0});
            }
            part::PartitionPlannerConfig cfg;
            cfg.macro_tile_align_m = 50.0;
            cfg.halo_m = 10.0;
            cfg.min_block_extent_m = 20.0;
            cfg.target_block_splats = 4'000'000u;
            cfg.max_block_splats = 5'800'000u;

            const auto plan = part::plan_scene_partition(
                samples, {}, {0.0, 0.0, 0.0}, {50.0, 50.0, 16.0}, 8'000'000u, cfg);
            ASSERT_TRUE(plan.has_value()) << plan.error();
            EXPECT_TRUE(plan->has_z_split);
            ASSERT_EQ(plan->blocks.size(), 2u);
            EXPECT_DOUBLE_EQ(plan->blocks[0].core_max.x, 50.0);
            EXPECT_DOUBLE_EQ(plan->blocks[0].core_max.y, 50.0);
            EXPECT_GE(plan->blocks[0].core_max.z, 3.2);
            EXPECT_LE(plan->blocks[0].core_max.z, 12.0);
            EXPECT_GE(plan->blocks[0].estimated_splats, 3'000'000u);
            EXPECT_GE(plan->blocks[1].estimated_splats, 3'000'000u);
        }
    }

    TEST(PartitioningTest, CoarseProxySamplingExcludesHaloStratifiesDistanceAndCompensatesScale) {
        ScopedTempDir tmp("proxy");
        const fs::path coarse_path = tmp.path() / "coarse.gshard";

        // Populate 4 zones: Halo [0,10]^3 (2000), Near 15m (4000), Mid 50m (4000), Far 120m (4000).
        std::vector<io::DiffuseSplatRecord> recs;
        recs.reserve(14000);
        auto push_zone = [&](const float x0, const float x1, const int n) {
            for (int i = 0; i < n; ++i) {
                io::DiffuseSplatRecord r{};
                r.x = x0 + (x1 - x0) * (static_cast<float>(i) / static_cast<float>(std::max(1, n - 1)));
                r.y = 5.0f;
                r.z = 5.0f;
                r.scale[0] = r.scale[1] = r.scale[2] = -3.0f;
                r.rot[0] = 1.0f;
                r.opacity = 1.0f;
                recs.push_back(r);
            }
        };
        push_zone(1.0f, 9.0f, 2000);     // Inside Halo -> MUST be excluded
        push_zone(12.0f, 30.0f, 4000);   // Near band (2..20m outside Halo)
        push_zone(40.0f, 80.0f, 4000);   // Mid band (30..70m outside Halo)
        push_zone(110.0f, 180.0f, 4000); // Far band (100..170m outside Halo)
        ASSERT_TRUE(io::write_gshard_atomic(coarse_path, recs).has_value());

        part::CoarseProxyConfig pcfg;
        pcfg.max_proxy_splats = 2000u;
        pcfg.near_band_m = 25.0;
        pcfg.mid_band_m = 80.0;
        pcfg.near_quota_share = 0.50;
        pcfg.mid_quota_share = 0.35;
        pcfg.far_quota_share = 0.15;

        const auto sampled = part::sample_coarse_exterior_records(
            coarse_path, {0.0, 0.0, 0.0}, {10.0, 10.0, 10.0}, pcfg);
        ASSERT_TRUE(sampled.has_value()) << sampled.error();
        EXPECT_EQ(sampled->size(), 2000u);

        int n_near = 0, n_mid = 0, n_far = 0;
        for (const auto& r : *sampled) {
            // Strictly outside Halo!
            const bool inside_halo = (r.x >= 0.0f && r.x <= 10.0f &&
                                      r.y >= 0.0f && r.y <= 10.0f &&
                                      r.z >= 0.0f && r.z <= 10.0f);
            EXPECT_FALSE(inside_halo);
            // Thinned bands boost the 2 largest axes (> -3.0f) while deterministic tie-break
            // keeps axis 2 untouched (-3.0f) when all 3 scales are equal.
            EXPECT_GT(r.scale[0], -3.0f);
            EXPECT_GT(r.scale[1], -3.0f);
            EXPECT_FLOAT_EQ(r.scale[2], -3.0f);
            if (r.x <= 35.0f) ++n_near;
            else if (r.x <= 90.0f) ++n_mid;
            else ++n_far;
        }
        EXPECT_NEAR(n_near, 1000, 5);
        EXPECT_NEAR(n_mid, 700, 5);
        EXPECT_NEAR(n_far, 300, 5);

        // Flat surfels (-2.0, -2.0, -4.5) must preserve smallest axis (-4.5) while boosting 2 largest axes (> -2.0).
        {
            const fs::path flat_path = tmp.path() / "coarse_flat.gshard";
            std::vector<io::DiffuseSplatRecord> flat_recs;
            flat_recs.reserve(2000);
            for (int i = 0; i < 2000; ++i) {
                io::DiffuseSplatRecord r{};
                r.x = 12.0f + 10.0f * (static_cast<float>(i) / 1999.0f);
                r.y = 5.0f;
                r.z = 5.0f;
                r.scale[0] = -2.0f;
                r.scale[1] = -2.0f;
                r.scale[2] = -4.5f;
                r.rot[0] = 1.0f;
                r.opacity = 1.0f;
                flat_recs.push_back(r);
            }
            ASSERT_TRUE(io::write_gshard_atomic(flat_path, flat_recs).has_value());
            part::CoarseProxyConfig flat_cfg = pcfg;
            flat_cfg.max_proxy_splats = 400u;
            const auto flat_sampled = part::sample_coarse_exterior_records(
                flat_path, {0.0, 0.0, 0.0}, {10.0, 10.0, 10.0}, flat_cfg);
            ASSERT_TRUE(flat_sampled.has_value()) << flat_sampled.error();
            ASSERT_EQ(flat_sampled->size(), 400u);
            for (const auto& r : *flat_sampled) {
                EXPECT_GT(r.scale[0], -2.0f);
                EXPECT_GT(r.scale[1], -2.0f);
                EXPECT_FLOAT_EQ(r.scale[2], -4.5f);
            }
        }

        // Non-finite records are skipped and equal shares with small cap never exceed max_proxy_splats.
        recs.push_back(io::DiffuseSplatRecord{
            .x = std::numeric_limits<float>::quiet_NaN(),
            .y = 5.0f,
            .z = 5.0f,
        });
        ASSERT_TRUE(io::write_gshard_atomic(coarse_path, recs).has_value());
        part::CoarseProxyConfig tiny_cfg = pcfg;
        tiny_cfg.max_proxy_splats = 2u;
        tiny_cfg.near_quota_share = 1.0 / 3.0;
        tiny_cfg.mid_quota_share = 1.0 / 3.0;
        tiny_cfg.far_quota_share = 1.0 / 3.0;
        const auto tiny_sampled = part::sample_coarse_exterior_records(
            coarse_path, {0.0, 0.0, 0.0}, {10.0, 10.0, 10.0}, tiny_cfg);
        ASSERT_TRUE(tiny_sampled.has_value()) << tiny_sampled.error();
        EXPECT_LE(tiny_sampled->size(), 2u);
        for (const auto& r : *tiny_sampled) {
            EXPECT_TRUE(std::isfinite(r.x) && std::isfinite(r.y) && std::isfinite(r.z));
        }
    }

    TEST(PartitioningTest, CoarseProxyFiltersLowOpacityNoiseAndPreservesTopImportanceSurfels) {
        ScopedTempDir tmp("proxy_importance");
        const fs::path coarse_path = tmp.path() / "coarse_imp.gshard";

        std::vector<io::DiffuseSplatRecord> recs;
        recs.reserve(4500);
        // 2000 invisible noise splats (opacity logit -5.0 -> sigmoid ~ 0.0067 < 0.05) with HUGE scale.
        for (int i = 0; i < 2000; ++i) {
            io::DiffuseSplatRecord r{};
            r.x = 12.0f + 8.0f * (static_cast<float>(i) / 1999.0f);
            r.y = 5.0f;
            r.z = 5.0f;
            r.scale[0] = r.scale[1] = r.scale[2] = 0.0f;
            r.rot[0] = 1.0f;
            r.opacity = -5.0f;
            recs.push_back(r);
        }
        // 2000 tiny weak splats (sigmoid(-1.0) ~ 0.27 >= 0.05, tiny scale -5.0).
        for (int i = 0; i < 2000; ++i) {
            io::DiffuseSplatRecord r{};
            r.x = 12.0f + 8.0f * (static_cast<float>(i) / 1999.0f);
            r.y = 6.0f;
            r.z = 5.0f;
            r.scale[0] = r.scale[1] = r.scale[2] = -5.0f;
            r.rot[0] = 1.0f;
            r.opacity = -1.0f;
            recs.push_back(r);
        }
        // 500 large opaque structural surfels (sigmoid(1.5) ~ 0.82, flat surfel scale (-1, -1, -3.5)).
        for (int i = 0; i < 500; ++i) {
            io::DiffuseSplatRecord r{};
            r.x = 12.0f + 8.0f * (static_cast<float>(i) / 499.0f);
            r.y = 7.0f;
            r.z = 5.0f;
            r.scale[0] = -1.0f;
            r.scale[1] = -1.0f;
            r.scale[2] = -3.5f;
            r.rot[0] = 1.0f;
            r.opacity = 1.5f;
            recs.push_back(r);
        }
        ASSERT_TRUE(io::write_gshard_atomic(coarse_path, recs).has_value());

        part::CoarseProxyConfig pcfg;
        pcfg.max_proxy_splats = 600u;
        pcfg.near_band_m = 25.0;
        pcfg.mid_band_m = 80.0;
        const auto sampled = part::sample_coarse_exterior_records(
            coarse_path, {0.0, 0.0, 0.0}, {10.0, 10.0, 10.0}, pcfg);
        ASSERT_TRUE(sampled.has_value()) << sampled.error();
        ASSERT_EQ(sampled->size(), 600u);

        int n_noise = 0;
        int n_structural = 0;
        for (const auto& r : *sampled) {
            if (r.opacity < 0.0f && r.y < 5.5f) {
                ++n_noise;
            }
            if (r.y > 6.5f) {
                ++n_structural;
            }
        }
        EXPECT_EQ(n_noise, 0);
        EXPECT_GE(n_structural, 475); // >= 95% of 500 high-importance structural surfels retained
    }

    TEST(PartitioningTest, ScenePolicyAutoRoutingManifestStitchAndInitShardsRoundTrip) {
        ScopedTempDir tmp("policy_and_io");

        core::param::TrainingParameters params;
        params.optimization = core::param::OptimizationParameters::mrnf_defaults();

        // 1. Auto-routing matrix across 8 GB and 24 GB VRAM tiers.
        {
            io::SceneBundle small_scene;
            small_scene.registered_images = 296;
            small_scene.geom_point_count = 800'000;
            io::ScenePolicyOptions opts;
            opts.vram_gb_override = 8.0;
            const auto d = io::evaluate_partition_policy(params, small_scene, opts);
            EXPECT_FALSE(d.use_partitioning);
            EXPECT_EQ(d.single_gpu_max_cap, 12'100'000ULL);
        }
        {
            io::SceneBundle park_scene;
            park_scene.registered_images = 4308;
            park_scene.geom_point_count = 8'500'000; // 3x = 25.5M > 12.1M on 8GB
            io::ScenePolicyOptions opts8;
            opts8.vram_gb_override = 8.0;
            const auto d8 = io::evaluate_partition_policy(params, park_scene, opts8);
            EXPECT_TRUE(d8.use_partitioning);
            EXPECT_LE(d8.max_block_splats, 6'000'000ULL);

            // On 24 GB GPU, a 22.5M scene fits natively on single-block fast path!
            park_scene.geom_point_count = 7'500'000; // 3x = 22.5M <= 47.3M
            io::ScenePolicyOptions opts24;
            opts24.vram_gb_override = 24.0;
            const auto d24 = io::evaluate_partition_policy(params, park_scene, opts24);
            EXPECT_FALSE(d24.use_partitioning);

            // Huge 1 km2 scene (60M) auto-partitions even on 24 GB GPU!
            io::SceneBundle huge_scene;
            huge_scene.registered_images = 10'000;
            huge_scene.geom_point_count = 20'000'000;
            const auto d24_huge = io::evaluate_partition_policy(params, huge_scene, opts24);
            EXPECT_TRUE(d24_huge.use_partitioning);

            // Extra-large scene (70M+ est) auto-partitions even on 32 GB GPU (64M cap).
            io::SceneBundle mega_scene;
            mega_scene.registered_images = 10'000;
            mega_scene.geom_point_count = 23'400'000; // 3x = 70.2M > 64M
            io::ScenePolicyOptions opts32;
            opts32.vram_gb_override = 32.0;
            const auto d32_huge = io::evaluate_partition_policy(params, mega_scene, opts32);
            EXPECT_EQ(d32_huge.single_gpu_max_cap, 64'000'000ULL);
            EXPECT_TRUE(d32_huge.use_partitioning);
        }

        // 2. Write 2 block GSHARD01 shards (Core prefix + Halo suffix), publish tiles_manifest.json,
        //    stitch out-of-core to model.ply, and open directly in M1 TileShardStore!
        std::vector<io::DiffuseSplatRecord> s0, s1;
        for (int i = 0; i < 60; ++i) {
            io::DiffuseSplatRecord r{};
            r.x = (i < 40) ? (1.0f + 0.2f * i) : (10.5f + 0.1f * (i - 40)); // 40 core [0,10), 20 halo [10,12.5)
            r.y = 2.0f;
            r.z = 1.0f;
            r.scale[0] = r.scale[1] = r.scale[2] = -3.0f;
            r.rot[0] = 1.0f;
            r.opacity = 2.0f;
            s0.push_back(r);
        }
        for (int i = 0; i < 50; ++i) {
            io::DiffuseSplatRecord r{};
            r.x = (i < 35) ? (11.0f + 0.2f * i) : (8.5f + 0.05f * (i - 35)); // 35 core [10,20], 15 halo
            r.y = 2.0f;
            r.z = 1.0f;
            r.scale[0] = r.scale[1] = r.scale[2] = -3.0f;
            r.rot[0] = 1.0f;
            r.opacity = 2.0f;
            s1.push_back(r);
        }

        const fs::path p0 = tmp.path() / "shards" / "block_B0000.gshard";
        const fs::path p1 = tmp.path() / "shards" / "block_B0001.gshard";
        ASSERT_TRUE(io::write_gshard_atomic(p0, s0).has_value());
        ASSERT_TRUE(io::write_gshard_atomic(p1, s1).has_value());

        io::TileShardManifest manifest;
        manifest.version = 1;
        manifest.macro_tile_size_m = 10.0;
        manifest.halo_m = 2.5;
        manifest.scene_scale = 10.0f;
        manifest.world_min = {0.0, 0.0, 0.0};
        manifest.world_max = {20.0, 10.0, 5.0};
        manifest.total_core_splats = 75u;
        manifest.base_dir = tmp.path();
        manifest.tiles.push_back({"B0000", 0, 0, {0, 0, 0}, {10, 10, 5}, 2.5, 60u, 40u, p0});
        manifest.tiles.push_back({"B0001", 1, 0, {10, 0, 0}, {20, 10, 5}, 2.5, 50u, 35u, p1});

        const fs::path manifest_path = tmp.path() / "tiles_manifest.json";
        ASSERT_TRUE(io::write_tile_shard_manifest_v1_atomic(manifest_path, manifest).has_value());

        const auto read_back = io::read_tile_shard_manifest_v1(manifest_path);
        ASSERT_TRUE(read_back.has_value()) << read_back.error();
        EXPECT_EQ(read_back->total_core_splats, 75u);
        ASSERT_EQ(read_back->tiles.size(), 2u);

        // Out-of-core streaming PLY stitch emits strictly 40 + 35 = 75 disjoint Core splats.
        const fs::path ply_path = tmp.path() / "model.ply";
        const auto stitched = io::stitch_manifest_cores_to_ply_atomic(*read_back, ply_path);
        ASSERT_TRUE(stitched.has_value()) << stitched.error();
        EXPECT_EQ(*stitched, 75u);

#ifdef GSPLAT_ENABLE_MESH
        // Verify direct M1 TileShardStore interoperability!
        const auto m1_store = geosun::splat::mesh::TileShardStore::open_from_manifest(manifest_path);
        ASSERT_TRUE(m1_store.has_value()) << m1_store.error();
        EXPECT_EQ(m1_store->macro_tiles().size(), 2u);
#endif
    }

    // Helper: serialize a GSIS0001 index.bin for unit tests.
    void write_test_init_shard_index(
        const fs::path& index_path,
        const io::InitShardIndex& idx) {
        std::vector<std::uint8_t> buf;
        buf.insert(buf.end(), io::InitShardIndex::kMagic.begin(), io::InitShardIndex::kMagic.end());
        io::detail::append_pod_le(buf, io::InitShardIndex::kVersion);
        io::detail::append_pod_le(buf, idx.flags);
        io::detail::append_pod_le(buf, idx.tile_size_m);
        for (const double v : idx.world_min) io::detail::append_pod_le(buf, v);
        for (const double v : idx.world_max) io::detail::append_pod_le(buf, v);
        io::detail::append_pod_le(buf, idx.total_points);
        const std::uint32_t tile_count = static_cast<std::uint32_t>(idx.tiles.size());
        io::detail::append_pod_le(buf, tile_count);
        for (const auto& t : idx.tiles) {
            io::detail::append_pod_le(buf, t.gx);
            io::detail::append_pod_le(buf, t.gy);
            io::detail::append_pod_le(buf, t.z_min);
            io::detail::append_pod_le(buf, t.z_max);
            io::detail::append_pod_le(buf, t.point_count);
        }
        const std::uint64_t hash = io::detail::scene_bundle_fnv1a64(buf.data(), buf.size());
        io::detail::append_pod_le(buf, hash);
        std::error_code ec;
        core::native_fs::create_directories(index_path.parent_path(), ec);
        std::ofstream ofs;
        ASSERT_TRUE(core::open_file_for_write(index_path, std::ios::binary | std::ios::trunc, ofs));
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        ASSERT_TRUE(ofs.good());
    }

    TEST(PartitioningTest, InitShardsRoundTripBoxFilterStraddlingDensityAndCorruption) {
        ScopedTempDir tmp("gsis_reader");
        const fs::path shards_dir = tmp.path() / "init_shards";
        std::error_code ec;
        core::native_fs::create_directories(shards_dir, ec);

        // Build 4 tiles of 50m x 50m covering [-50, 50) x [-50, 50), each with 50x50 = 2500 uniform points.
        io::InitShardIndex idx;
        idx.tile_size_m = 50.0;
        idx.world_min = {-50.0, -50.0, 0.0};
        idx.world_max = {50.0, 50.0, 10.0};
        idx.flags = io::InitShardIndex::kFlagDiffuseRecolored;
        idx.total_points = 0;

        for (std::int32_t gy = -1; gy <= 0; ++gy) {
            for (std::int32_t gx = -1; gx <= 0; ++gx) {
                std::vector<std::uint8_t> raw;
                raw.reserve(2500u * io::kInitShardRecordBytes);
                for (int iy = 0; iy < 50; ++iy) {
                    for (int ix = 0; ix < 50; ++ix) {
                        const float x = static_cast<float>(gx * 50.0 + ix + 0.5);
                        const float y = static_cast<float>(gy * 50.0 + iy + 0.5);
                        const float z = static_cast<float>((ix + iy) % 10) + 0.5f;
                        const std::size_t off = raw.size();
                        raw.resize(off + io::kInitShardRecordBytes);
                        std::memcpy(raw.data() + off + 0u, &x, 4u);
                        std::memcpy(raw.data() + off + 4u, &y, 4u);
                        std::memcpy(raw.data() + off + 8u, &z, 4u);
                        raw[off + 12u] = static_cast<std::uint8_t>((gx + 2) * 50);
                        raw[off + 13u] = static_cast<std::uint8_t>((gy + 2) * 50);
                        raw[off + 14u] = static_cast<std::uint8_t>((ix + iy) & 0xFF);
                    }
                }
                const fs::path tile_path = shards_dir / io::init_shard_tile_filename(gx, gy);
                std::ofstream ofs;
                ASSERT_TRUE(core::open_file_for_write(tile_path, std::ios::binary | std::ios::trunc, ofs));
                ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
                ASSERT_TRUE(ofs.good());

                idx.tiles.push_back({gx, gy, 0.5f, 9.5f, 2500u});
                idx.total_points += 2500u;
            }
        }
        const fs::path index_path = shards_dir / "index.bin";
        write_test_init_shard_index(index_path, idx);

        // 1. Round-trip index read.
        const auto parsed = io::read_init_shard_index(shards_dir);
        ASSERT_TRUE(parsed.has_value()) << parsed.error();
        EXPECT_EQ(parsed->total_points, 10'000u);
        EXPECT_EQ(parsed->tiles.size(), 4u);
        EXPECT_DOUBLE_EQ(parsed->tile_size_m, 50.0);
        EXPECT_EQ(parsed->flags, io::InitShardIndex::kFlagDiffuseRecolored);

        // 2. Single-tile box filter returns exact interior points + RGB.
        {
            const auto pts = io::load_init_shard_points_in_box(
                *parsed, {10.0, 10.0, 0.0}, {20.0, 20.0, 10.0}, 5000u);
            ASSERT_TRUE(pts.has_value()) << pts.error();
            EXPECT_EQ(pts->count(), 100u);
            for (std::size_t i = 0; i < pts->count(); ++i) {
                EXPECT_GE(pts->xyz[i * 3u + 0u], 10.0f);
                EXPECT_LE(pts->xyz[i * 3u + 0u], 20.0f);
                EXPECT_GE(pts->xyz[i * 3u + 1u], 10.0f);
                EXPECT_LE(pts->xyz[i * 3u + 1u], 20.0f);
                EXPECT_EQ(pts->rgb[i * 3u + 0u], 100u); // (0 + 2) * 50
                EXPECT_EQ(pts->rgb[i * 3u + 1u], 100u); // (0 + 2) * 50
            }
        }

        // 3. Straddling-4-tiles corner query: [-10, 10]^2 contains 400 true points across all 4 tiles
        //    (only 4% of each 50x50m tile). Overlap-weighted stride must avoid 16x under-sampling!
        {
            const auto pts = io::load_init_shard_points_in_box(
                *parsed, {-10.0, -10.0, 0.0}, {10.0, 10.0, 10.0}, 300u);
            ASSERT_TRUE(pts.has_value()) << pts.error();
            EXPECT_GE(pts->count(), 150u);
            EXPECT_LE(pts->count(), 300u);
            // Verify reservoir capping when max_points < actual corner points covers multiple quadrants.
            const auto capped = io::load_init_shard_points_in_box(
                *parsed, {-10.0, -10.0, 0.0}, {10.0, 10.0, 10.0}, 80u);
            ASSERT_TRUE(capped.has_value()) << capped.error();
            EXPECT_EQ(capped->count(), 80u);
            bool saw_pos_quadrant = false;
            bool saw_neg_quadrant = false;
            for (std::size_t i = 0; i < capped->count(); ++i) {
                if (capped->xyz[i * 3u + 0u] > 0.0f && capped->xyz[i * 3u + 1u] > 0.0f) saw_pos_quadrant = true;
                if (capped->xyz[i * 3u + 0u] < 0.0f && capped->xyz[i * 3u + 1u] < 0.0f) saw_neg_quadrant = true;
            }
            EXPECT_TRUE(saw_pos_quadrant);
            EXPECT_TRUE(saw_neg_quadrant);
        }

        // 4. Corruption, <92-byte truncation, duplicate (gx,gy), and tile truncation checks.
        std::vector<std::uint8_t> orig_index;
        {
            std::ifstream ifs(index_path, std::ios::binary);
            orig_index.assign(std::istreambuf_iterator<char>(ifs), {});
        }
        // Checksum flip
        {
            auto bad = orig_index;
            bad[16] ^= 0xFFu;
            std::ofstream ofs(index_path, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(bad.data()), static_cast<std::streamsize>(bad.size()));
            ofs.close();
            EXPECT_FALSE(io::read_init_shard_index(shards_dir).has_value());
        }
        // Truncated < 92 bytes
        {
            std::ofstream ofs(index_path, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(orig_index.data()), 91);
            ofs.close();
            EXPECT_FALSE(io::read_init_shard_index(shards_dir).has_value());
        }
        // Duplicate (gx, gy) tile entries with valid checksum
        {
            io::InitShardIndex dup = idx;
            dup.tiles = {{0, 0, 0.0f, 5.0f, 100u}, {0, 0, 0.0f, 5.0f, 100u}};
            dup.total_points = 200u;
            write_test_init_shard_index(index_path, dup);
            EXPECT_FALSE(io::read_init_shard_index(shards_dir).has_value());
        }
        // Restore valid index, truncate one tile file -> load_init_shard_points_in_box fails
        {
            std::ofstream ofs(index_path, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(orig_index.data()),
                      static_cast<std::streamsize>(orig_index.size()));
            ofs.close();
            const fs::path tile0 = shards_dir / io::init_shard_tile_filename(0, 0);
            core::native_fs::resize_file(tile0, core::native_fs::file_size(tile0) - 5u);
            const auto loaded = io::load_init_shard_points_in_box(
                *parsed, {0.0, 0.0, 0.0}, {10.0, 10.0, 10.0}, 1000u);
            EXPECT_FALSE(loaded.has_value());
        }
    }

    TEST(PartitioningTest, StitchZeroCoreTileDoesNotEmitHaloAndMalformedJsonNeverThrows) {
        ScopedTempDir tmp("stitch_and_json");

        std::vector<io::DiffuseSplatRecord> halo_only(30);
        for (auto& r : halo_only) {
            r.rot[0] = 1.0f;
            r.scale[0] = r.scale[1] = r.scale[2] = -3.0f;
        }
        std::vector<io::DiffuseSplatRecord> mixed(45);
        for (auto& r : mixed) {
            r.rot[0] = 1.0f;
            r.scale[0] = r.scale[1] = r.scale[2] = -3.0f;
        }
        const fs::path p0 = tmp.path() / "shards" / "block_B0000.gshard";
        const fs::path p1 = tmp.path() / "shards" / "block_B0001.gshard";
        ASSERT_TRUE(io::write_gshard_atomic(p0, halo_only).has_value());
        ASSERT_TRUE(io::write_gshard_atomic(p1, mixed).has_value());

        io::TileShardManifest manifest;
        manifest.version = 1;
        manifest.macro_tile_size_m = 50.0;
        manifest.halo_m = 5.0;
        manifest.scene_scale = 10.0f;
        manifest.world_min = {0.0, 0.0, 0.0};
        manifest.world_max = {100.0, 50.0, 10.0};
        manifest.total_core_splats = 25u;
        manifest.base_dir = tmp.path();
        // B0000 has core_splats == 0 and total_splats == 30 (all Halo) -> MUST emit 0 splats!
        manifest.tiles.push_back({"B0000", 0, 0, {0, 0, 0}, {50, 50, 10}, 5.0, 30u, 0u, p0});
        manifest.tiles.push_back({"B0001", 1, 0, {50, 0, 0}, {100, 50, 10}, 5.0, 45u, 25u, p1});

        const fs::path ply_path = tmp.path() / "stitched.ply";
        const auto stitched = io::stitch_manifest_cores_to_ply_atomic(manifest, ply_path);
        ASSERT_TRUE(stitched.has_value()) << stitched.error();
        EXPECT_EQ(*stitched, 25u);

        // core_splats > probed must fail loudly (no silent clamp).
        manifest.tiles[1].core_splats = 50u;
        const auto bad_stitch = io::stitch_manifest_cores_to_ply_atomic(manifest, tmp.path() / "bad.ply");
        EXPECT_FALSE(bad_stitch.has_value());

        // Malformed tiles_manifest.json must return std::unexpected without throwing.
        const std::array<std::string, 3> bad_manifests = {
            R"({"version":1,"tiles":[{"id":"B0","core_min":[0,0,0],"core_max":[1,1,1],"file_path":"a.gshard"}]})",
            R"({"version":1,"world_min":[0,0,0],"world_max":[1,1,1],"tiles":[{"id":"B0","gx":"bad","core_min":[0,0,0],"core_max":[1,1,1],"file_path":"a.gshard"}]})",
            R"({"version":1,"world_min":[0,0,0],"world_max":[1,1,1],"tiles":[{"id":"B0","file_path":"a.gshard"}]})",
        };
        for (std::size_t i = 0; i < bad_manifests.size(); ++i) {
            const fs::path mp = tmp.path() / ("bad_manifest_" + std::to_string(i) + ".json");
            std::ofstream ofs(mp, std::ios::binary | std::ios::trunc);
            ofs << bad_manifests[i];
            ofs.close();
            std::expected<io::TileShardManifest, std::string> res;
            EXPECT_NO_THROW(res = io::read_tile_shard_manifest_v1(mp));
            EXPECT_FALSE(res.has_value());
        }

        // Malformed partition_plan.json must return std::unexpected without throwing.
        const std::array<std::string, 4> bad_plans = {
            R"({"version":1,"plan_hash":123,"blocks":[{"id":"B0","core_min":[0,0,0],"core_max":[1,1,1],"halo_min":[0,0,0],"halo_max":[1,1,1]}]})",
            R"({"version":1,"plan_hash":123,"halo_m":"bad","world_min":[0,0,0],"world_max":[1,1,1],"blocks":[{"id":"B0","core_min":[0,0,0],"core_max":[1,1,1],"halo_min":[0,0,0],"halo_max":[1,1,1]}]})",
            R"({"version":1,"plan_hash":123,"world_min":[0,0,0],"world_max":[1,1,1],"blocks":[{"id":"B0","core_min":[0,0,0],"core_max":[1,1,1],"halo_min":[0,0,0],"halo_max":[1,1,1],"neighbors":["not_bool",false,false,false,false,false]}]})",
            R"({"version":1,"plan_hash":123,"world_min":[0,0,0],"world_max":[1,1,1],"blocks":[{"id":"B0","core_min":[0,0,0],"core_max":[1,1,1],"halo_min":[0,0,0],"halo_max":[1,1,1]}]})",
        };
        for (std::size_t i = 0; i < bad_plans.size(); ++i) {
            const fs::path pp = tmp.path() / ("bad_plan_" + std::to_string(i) + ".json");
            std::ofstream ofs(pp, std::ios::binary | std::ios::trunc);
            ofs << bad_plans[i];
            ofs.close();
            std::expected<part::PartitionPlan, std::string> res;
            EXPECT_NO_THROW(res = part::load_partition_plan(pp));
            EXPECT_FALSE(res.has_value());
        }
    }

    TEST(PartitioningTest, ExplicitMaxCapOverrideSogRejectionAndDatasetFingerprintResume) {
        ScopedTempDir tmp("orch_contracts");

        // 1. Explicit max_cap recorded in overrides.optimization_json (matching delivery CLI parser)
        //    keeps evaluate_partition_policy on single-block fast path even on a huge scene.
        {
            core::param::TrainingParameters params;
            params.optimization = core::param::OptimizationParameters::mrnf_defaults();
            io::SceneBundle huge;
            huge.registered_images = 4308;
            huge.geom_point_count = 8'500'000;
            io::ScenePolicyOptions opts8;
            opts8.vram_gb_override = 8.0;
            EXPECT_TRUE(io::evaluate_partition_policy(params, huge, opts8).use_partitioning);

            params.optimization.max_cap = 8'000'000;
            core::param::merge_explicit_json_overlay(
                params.overrides.optimization_json, R"({"max_cap":8000000})");
            const auto d_override = io::evaluate_partition_policy(params, huge, opts8);
            EXPECT_FALSE(d_override.use_partitioning);
            EXPECT_EQ(d_override.reason, "explicit_max_cap_fits_single_gpu");
        }

        // 2. Fingerprints cleanly separate dataset, Stage-1, Plan, and Stage-2 config changes.
        {
            core::param::TrainingParameters params;
            params.dataset.data_path = tmp.path() / "ds_a";
            part::PartitionRunConfig cfg;
            const std::vector<std::string> cams = {"L/0002.JPG", "L/0001.JPG"};
            const auto fp_a = part::compute_partition_fingerprints(params, cfg, cams);

            // Order-independent camera list produces identical fingerprints.
            const std::vector<std::string> cams_reordered = {"L/0001.JPG", "L/0002.JPG"};
            const auto fp_same = part::compute_partition_fingerprints(params, cfg, cams_reordered);
            EXPECT_EQ(fp_a.dataset_fingerprint, fp_same.dataset_fingerprint);
            EXPECT_EQ(fp_a.stage1_config_hash, fp_same.stage1_config_hash);
            EXPECT_EQ(fp_a.plan_config_hash, fp_same.plan_config_hash);
            EXPECT_EQ(fp_a.stage2_config_hash, fp_same.stage2_config_hash);

            // Stage-2-only change preserves dataset, Stage-1, and Plan hashes.
            part::PartitionRunConfig cfg_s2 = cfg;
            cfg_s2.max_proxy_splats = 0u;
            const auto fp_s2 = part::compute_partition_fingerprints(params, cfg_s2, cams);
            EXPECT_EQ(fp_s2.dataset_fingerprint, fp_a.dataset_fingerprint);
            EXPECT_EQ(fp_s2.stage1_config_hash, fp_a.stage1_config_hash);
            EXPECT_EQ(fp_s2.plan_config_hash, fp_a.plan_config_hash);
            EXPECT_NE(fp_s2.stage2_config_hash, fp_a.stage2_config_hash);

            // Plan-only change invalidates only plan_config_hash.
            part::PartitionRunConfig cfg_plan = cfg;
            cfg_plan.halo_m = 15.0;
            const auto fp_plan = part::compute_partition_fingerprints(params, cfg_plan, cams);
            EXPECT_EQ(fp_plan.dataset_fingerprint, fp_a.dataset_fingerprint);
            EXPECT_EQ(fp_plan.stage1_config_hash, fp_a.stage1_config_hash);
            EXPECT_NE(fp_plan.plan_config_hash, fp_a.plan_config_hash);
            EXPECT_EQ(fp_plan.stage2_config_hash, fp_a.stage2_config_hash);

            // Stage-1-only change invalidates only stage1_config_hash.
            part::PartitionRunConfig cfg_s1 = cfg;
            cfg_s1.stage1_iterations = 5000u;
            const auto fp_s1 = part::compute_partition_fingerprints(params, cfg_s1, cams);
            EXPECT_EQ(fp_s1.dataset_fingerprint, fp_a.dataset_fingerprint);
            EXPECT_NE(fp_s1.stage1_config_hash, fp_a.stage1_config_hash);
            EXPECT_EQ(fp_s1.plan_config_hash, fp_a.plan_config_hash);
            EXPECT_EQ(fp_s1.stage2_config_hash, fp_a.stage2_config_hash);

            // Different dataset path invalidates dataset_fingerprint and plan_config_hash.
            core::param::TrainingParameters params_b = params;
            params_b.dataset.data_path = tmp.path() / "ds_b";
            const auto fp_b = part::compute_partition_fingerprints(params_b, cfg, cams);
            EXPECT_NE(fp_b.dataset_fingerprint, fp_a.dataset_fingerprint);
            EXPECT_NE(fp_b.plan_config_hash, fp_a.plan_config_hash);
        }

        // 3. Early SOG rejection in PartitionOrchestrator::run.
        {
            core::param::TrainingParameters sog_params;
            sog_params.dataset.data_path = tmp.path() / "nonexistent_ds";
            sog_params.dataset.output_path = tmp.path() / "sog_out";
            sog_params.export_formats = {core::param::OutputFormat::SOG};
            part::PartitionRunConfig cfg;
            const auto res = part::PartitionOrchestrator::run(sog_params, cfg);
            ASSERT_FALSE(res.has_value());
            EXPECT_NE(res.error().find("SOG"), std::string::npos);
        }

        // 4. Dataset fingerprint mismatch rejection on resume via PartitionOrchestrator::run.
        {
            const fs::path ds_dir = tmp.path() / "mini_colmap";
            const fs::path sparse_dir = ds_dir / "sparse" / "0";
            const fs::path img_dir = ds_dir / "images";
            std::error_code ec;
            core::native_fs::create_directories(sparse_dir, ec);
            core::native_fs::create_directories(img_dir, ec);

            // Write 16x16 valid RGB JPEG.
            std::vector<std::uint8_t> rgb(16u * 16u * 3u, 128u);
            std::string img_err;
            ASSERT_TRUE(core::image_codecs::write_jpeg(
                img_dir / "0001.jpg", rgb.data(), 16, 16, 3, 90, std::nullopt, img_err))
                << img_err;

            auto write_pod = [](std::ofstream& ofs, const auto& v) {
                ofs.write(reinterpret_cast<const char*>(&v), sizeof(v));
            };
            // cameras.bin: 1 PINHOLE camera (model_id = 1, 4 params: fx, fy, cx, cy)
            {
                std::ofstream ofs(sparse_dir / "cameras.bin", std::ios::binary);
                write_pod(ofs, std::uint64_t{1});
                write_pod(ofs, std::uint32_t{1});
                write_pod(ofs, std::int32_t{1});
                write_pod(ofs, std::uint64_t{16});
                write_pod(ofs, std::uint64_t{16});
                for (const double p : {16.0, 16.0, 8.0, 8.0}) write_pod(ofs, p);
                ASSERT_TRUE(ofs.good());
            }
            // images.bin: 1 image with identity pose
            {
                std::ofstream ofs(sparse_dir / "images.bin", std::ios::binary);
                write_pod(ofs, std::uint64_t{1});
                write_pod(ofs, std::uint32_t{1});
                for (const double q : {1.0, 0.0, 0.0, 0.0}) write_pod(ofs, q);
                for (const double t : {0.0, 0.0, 0.0}) write_pod(ofs, t);
                write_pod(ofs, std::uint32_t{1});
                const char name[] = "0001.jpg";
                ofs.write(name, sizeof(name)); // includes null terminator
                write_pod(ofs, std::uint64_t{0});
                ASSERT_TRUE(ofs.good());
            }
            // points3D.bin: 1 finite 3D point
            {
                std::ofstream ofs(sparse_dir / "points3D.bin", std::ios::binary);
                write_pod(ofs, std::uint64_t{1});
                write_pod(ofs, std::uint64_t{1});
                for (const double xyz : {0.0, 0.0, 5.0}) write_pod(ofs, xyz);
                for (const std::uint8_t c : {std::uint8_t{120}, std::uint8_t{130}, std::uint8_t{140}}) {
                    write_pod(ofs, c);
                }
                write_pod(ofs, double{0.1});
                write_pod(ofs, std::uint64_t{0});
                ASSERT_TRUE(ofs.good());
            }

            // Pre-seed output directory with stage1_done.json from a DIFFERENT dataset_fingerprint.
            const fs::path out_dir = tmp.path() / "mismatched_out";
            const fs::path s1_done = out_dir / "partition_state" / "stage1" / "stage1_done.json";
            core::native_fs::create_directories(s1_done.parent_path(), ec);
            {
                std::ofstream ofs(s1_done, std::ios::binary | std::ios::trunc);
                ofs << R"({"version":2,"dataset_fingerprint":42,"stage1_config_hash":1,"coarse_splats":10,"scene_scale":1.0})";
                ASSERT_TRUE(ofs.good());
            }

            core::param::TrainingParameters run_params;
            run_params.optimization = core::param::OptimizationParameters::mrnf_defaults();
            run_params.optimization.mask_mode = core::param::MaskMode::None;
            run_params.optimization.use_depth_loss = false;
            run_params.optimization.use_normal_loss = false;
            run_params.dataset.data_path = ds_dir;
            run_params.dataset.output_path = out_dir;
            run_params.dataset.resize_factor = 1;
            part::PartitionRunConfig cfg;

            const auto res = part::PartitionOrchestrator::run(run_params, cfg);
            ASSERT_FALSE(res.has_value());
            EXPECT_NE(res.error().find("different dataset"), std::string::npos) << res.error();
            EXPECT_TRUE(core::native_fs::is_regular_file(s1_done));
        }
    }

    TEST(PartitioningTest, InspectPartitionStateCompatAndLegacyDir) {
        ScopedTempDir tmp("inspect_state");

        // 1. Empty directory has no partition state.
        {
            const auto insp = part::inspect_partition_state_dir(tmp.path());
            EXPECT_FALSE(insp.has_partition_state);
            EXPECT_EQ(insp.compat, part::PartitionResumeCompat::None);
            EXPECT_EQ(insp.total_blocks, 0);
            EXPECT_EQ(insp.completed_blocks, 0);
        }

        // 2. Populate valid stage1_done + plan_meta + partition_plan (2 blocks) + 1 shard + run_config.
        const fs::path state_dir = tmp.path() / "partition_state";
        const fs::path s1_dir = state_dir / "stage1";
        const fs::path blk_dir = state_dir / "blocks";
        const fs::path shards_dir = tmp.path() / "shards";
        std::error_code ec;
        core::native_fs::create_directories(s1_dir, ec);
        core::native_fs::create_directories(blk_dir, ec);
        core::native_fs::create_directories(shards_dir, ec);

        part::PartitionRunConfig cfg;
        cfg.halo_m = 8.5;
        cfg.min_block_extent_m = 16.0;
        cfg.force_block_count = 2;

        core::param::TrainingParameters base_params;
        base_params.dataset.data_path = tmp.path() / "ds_main";
        const std::vector<std::string> cams = {"L/0001.JPG", "L/0002.JPG"};
        const auto fp = part::compute_partition_fingerprints(base_params, cfg, cams);

        // Coarse scaffold + appearance bundle dummy files
        const std::vector<io::DiffuseSplatRecord> dummy_recs(4);
        ASSERT_TRUE(io::write_gshard_atomic(s1_dir / "coarse_model.gshard", dummy_recs).has_value());
        {
            std::ofstream ofs(s1_dir / "global_appearance.gsb", std::ios::binary | std::ios::trunc);
            ofs << "GSAP";
        }
        {
            std::ofstream ofs(s1_dir / "stage1_done.json", std::ios::binary | std::ios::trunc);
            ofs << R"({"version":2,"dataset_fingerprint":)" << fp.dataset_fingerprint
                << R"(,"stage1_config_hash":)" << fp.stage1_config_hash
                << R"(,"coarse_splats":4,"scene_scale":1.0})";
        }

        part::PartitionPlan plan;
        plan.world_min = glm::dvec3(-20.0, -10.0, -5.0);
        plan.world_max = glm::dvec3(20.0, 10.0, 5.0);
        plan.halo_m = cfg.halo_m;
        for (int i = 0; i < 2; ++i) {
            part::PartitionBlock b;
            b.id = (i == 0) ? "B0000" : "B0001";
            b.gx = i;
            b.core_min = glm::dvec3(i == 0 ? -20.0 : 0.0, -10.0, -5.0);
            b.core_max = glm::dvec3(i == 0 ? 0.0 : 20.0, 10.0, 5.0);
            b.halo_min = b.core_min - glm::dvec3(cfg.halo_m);
            b.halo_max = b.core_max + glm::dvec3(cfg.halo_m);
            b.halo_m = cfg.halo_m;
            plan.blocks.push_back(b);
        }
        plan.plan_hash = part::compute_partition_plan_hash(plan);
        ASSERT_TRUE(part::save_partition_plan_atomic(state_dir / "partition_plan.json", plan).has_value());
        {
            std::ofstream ofs(state_dir / "partition_plan_meta.json", std::ios::binary | std::ios::trunc);
            ofs << R"({"version":1,"dataset_fingerprint":)" << fp.dataset_fingerprint
                << R"(,"stage1_config_hash":)" << fp.stage1_config_hash
                << R"(,"plan_config_hash":)" << fp.plan_config_hash
                << R"(,"plan_hash":)" << plan.plan_hash << "}";
        }
        // Complete block B0000 only.
        ASSERT_TRUE(io::write_gshard_atomic(shards_dir / "block_B0000.gshard", dummy_recs).has_value());
        {
            std::ofstream ofs(blk_dir / "block_B0000.done.json", std::ios::binary | std::ios::trunc);
            ofs << R"({"plan_hash":)" << plan.plan_hash
                << R"(,"dataset_fingerprint":)" << fp.dataset_fingerprint
                << R"(,"stage2_config_hash":)" << fp.stage2_config_hash
                << R"(,"block_id":"B0000","core_splats":2,"total_splats":4})";
        }
        ASSERT_TRUE(part::save_partition_run_config_atomic(
                        state_dir / "run_config.json", cfg, /*holdout_eval_views=*/true)
                        .has_value());

        // Exact match check
        {
            const auto insp = part::inspect_partition_state_dir(tmp.path(), fp);
            EXPECT_TRUE(insp.has_partition_state);
            EXPECT_TRUE(insp.stage1_done);
            EXPECT_TRUE(insp.has_plan);
            EXPECT_TRUE(insp.has_saved_run_config);
            ASSERT_TRUE(insp.saved_run_config.has_value());
            EXPECT_DOUBLE_EQ(insp.saved_run_config->halo_m, 8.5);
            EXPECT_DOUBLE_EQ(insp.saved_run_config->min_block_extent_m, 16.0);
            ASSERT_TRUE(insp.saved_holdout_eval_views.has_value());
            EXPECT_TRUE(*insp.saved_holdout_eval_views);
            EXPECT_EQ(insp.total_blocks, 2);
            EXPECT_EQ(insp.completed_blocks, 1);
            EXPECT_EQ(insp.compat, part::PartitionResumeCompat::ExactResume);
        }

        // Dataset mismatch check
        {
            auto fp_diff_ds = fp;
            fp_diff_ds.dataset_fingerprint ^= 0x1234ULL;
            const auto insp = part::inspect_partition_state_dir(tmp.path(), fp_diff_ds);
            EXPECT_EQ(insp.compat, part::PartitionResumeCompat::DatasetMismatch);
            EXPECT_FALSE(insp.status_detail.empty());
        }

        // Legacy CLI dir without run_config.json + stage2/plan/stage1 hash changes
        core::native_fs::remove(state_dir / "run_config.json", ec);
        {
            auto fp_s2 = fp;
            fp_s2.stage2_config_hash ^= 0x55ULL;
            const auto insp = part::inspect_partition_state_dir(tmp.path(), fp_s2);
            EXPECT_FALSE(insp.has_saved_run_config);
            EXPECT_EQ(insp.compat, part::PartitionResumeCompat::PartialInvalidateStage2);
            EXPECT_FALSE(insp.status_detail.empty());
        }
        {
            auto fp_plan = fp;
            fp_plan.plan_config_hash ^= 0x77ULL;
            const auto insp = part::inspect_partition_state_dir(tmp.path(), fp_plan);
            EXPECT_EQ(insp.compat, part::PartitionResumeCompat::PartialInvalidatePlan);
        }
        {
            auto fp_s1 = fp;
            fp_s1.stage1_config_hash ^= 0x99ULL;
            const auto insp = part::inspect_partition_state_dir(tmp.path(), fp_s1);
            EXPECT_EQ(insp.compat, part::PartitionResumeCompat::InvalidateAll);
        }

        // Corrupted JSON
        {
            std::ofstream ofs(s1_dir / "stage1_done.json", std::ios::binary | std::ios::trunc);
            ofs << "{broken_json";
        }
        {
            const auto insp = part::inspect_partition_state_dir(tmp.path(), fp);
            EXPECT_EQ(insp.compat, part::PartitionResumeCompat::Corrupted);
            EXPECT_FALSE(insp.status_detail.empty());
        }
    }

    TEST(PartitioningTest, ForcePartitionSmallExtentShrinkAndAutoInvariant) {
        part::PartitionRunConfig base_cfg;
        base_cfg.halo_m = 10.0;
        base_cfg.min_block_extent_m = 20.0;
        base_cfg.force_block_count = 0;

        // 1. Auto mode preserves 20m / 10m physical floor untouched.
        {
            std::string note;
            const auto auto_cfg = part::resolve_force_partition_config(
                base_cfg, 2'000'000ULL, glm::dvec3(18.0, 18.0, 6.0), /*force_partition=*/false, &note);
            EXPECT_DOUBLE_EQ(auto_cfg.min_block_extent_m, 20.0);
            EXPECT_DOUBLE_EQ(auto_cfg.halo_m, 10.0);
            EXPECT_EQ(auto_cfg.force_block_count, 0u);
        }

        // 2. ForcePartition on an 18m x 18m scene shrinks min_block_extent_m/halo_m >= (4m, 2m)
        //    so plan_scene_partition produces >= 2 blocks.
        {
            std::string note;
            const auto forced = part::resolve_force_partition_config(
                base_cfg, 2'000'000ULL, glm::dvec3(18.0, 18.0, 6.0), /*force_partition=*/true, &note);
            EXPECT_EQ(forced.force_block_count, 4u);
            EXPECT_GE(forced.min_block_extent_m, 4.0);
            EXPECT_GE(forced.halo_m, 2.0);
            EXPECT_FALSE(note.empty());

            std::vector<part::DensitySample> samples;
            std::vector<glm::dvec3> cams;
            for (int ix = 0; ix < 10; ++ix) {
                for (int iy = 0; iy < 10; ++iy) {
                    const glm::dvec3 p(-9.0 + ix * 2.0, -9.0 + iy * 2.0, 0.0);
                    samples.push_back({p, 1.0});
                    cams.push_back(p + glm::dvec3(0.0, 0.0, 2.0));
                }
            }
            part::PartitionPlannerConfig pcfg;
            pcfg.macro_tile_align_m = forced.macro_tile_align_m;
            pcfg.halo_m = forced.halo_m;
            pcfg.min_block_extent_m = forced.min_block_extent_m;
            pcfg.target_block_splats = forced.target_block_splats;
            pcfg.max_block_splats = forced.max_block_splats;
            pcfg.force_block_count = forced.force_block_count;
            const auto plan = part::plan_scene_partition(
                samples, cams, glm::dvec3(-9.0, -9.0, -3.0), glm::dvec3(9.0, 9.0, 3.0), 2'000'000u, pcfg);
            ASSERT_TRUE(plan.has_value()) << plan.error();
            EXPECT_GE(plan->blocks.size(), 2u);
        }

        // 3. Tiny room (< 8m) stays 1 block cleanly and reports diagnostic note.
        {
            std::string note;
            const auto tiny = part::resolve_force_partition_config(
                base_cfg, 500'000ULL, glm::dvec3(6.0, 6.0, 3.0), /*force_partition=*/true, &note);
            EXPECT_FALSE(note.empty());
            part::PartitionPlannerConfig pcfg;
            pcfg.halo_m = tiny.halo_m;
            pcfg.min_block_extent_m = tiny.min_block_extent_m;
            pcfg.force_block_count = tiny.force_block_count;
            const auto plan = part::plan_scene_partition(
                {}, {}, glm::dvec3(-3.0, -3.0, -1.5), glm::dvec3(3.0, 3.0, 1.5), 500'000u, pcfg);
            ASSERT_TRUE(plan.has_value()) << plan.error();
            EXPECT_EQ(plan->blocks.size(), 1u);
        }

        // 4. min_block_extent_m changes plan_config_hash cleanly.
        {
            core::param::TrainingParameters params;
            params.dataset.data_path = fs::path("dummy_ds");
            const std::vector<std::string> cams = {"a.jpg"};
            part::PartitionRunConfig c1;
            part::PartitionRunConfig c2 = c1;
            c2.min_block_extent_m = 12.0;
            const auto fp1 = part::compute_partition_fingerprints(params, c1, cams);
            const auto fp2 = part::compute_partition_fingerprints(params, c2, cams);
            EXPECT_EQ(fp1.stage1_config_hash, fp2.stage1_config_hash);
            EXPECT_NE(fp1.plan_config_hash, fp2.plan_config_hash);
            EXPECT_EQ(fp1.stage2_config_hash, fp2.stage2_config_hash);
        }
    }

    TEST(PartitioningTest, ConcurrentActiveTrainerAttachDetachAndPauseStress) {
        core::param::TrainingParameters params;
        part::PartitionRunConfig cfg;
        part::PartitionRunner runner(params, cfg);

        EXPECT_FALSE(runner.is_paused());
        EXPECT_TRUE(runner.request_pause());
        EXPECT_TRUE(runner.is_paused());
        EXPECT_TRUE(runner.request_resume());
        EXPECT_FALSE(runner.is_paused());

        runner.set_post_phase(part::PartitionPhase::BuildingRad, "构建 .rad 流式预览", 0.96f);
        const auto s0 = runner.snapshot();
        EXPECT_EQ(s0.phase, part::PartitionPhase::BuildingRad);
        EXPECT_GE(s0.revision, 1u);

        std::atomic<bool> stop_flag{false};
        std::vector<std::thread> readers;
        readers.reserve(4);
        for (int t = 0; t < 4; ++t) {
            readers.emplace_back([&runner, &stop_flag]() {
                std::uint64_t last_rev = 0;
                for (int i = 0; i < 2000 && !stop_flag.load(std::memory_order_relaxed); ++i) {
                    const auto snap = runner.snapshot();
                    EXPECT_GE(snap.revision, last_rev);
                    last_rev = snap.revision;
                    (void)runner.with_active_trainer([](const geosun::splat::training::Trainer&) {});
                    if ((i & 31) == 0) {
                        (void)runner.request_pause();
                        (void)runner.request_resume();
                    }
                }
            });
        }
        for (int k = 0; k < 200; ++k) {
            runner.set_post_phase(
                (k & 1) ? part::PartitionPhase::BuildingRad : part::PartitionPhase::Stitching,
                "phase",
                0.5f + 0.002f * static_cast<float>(k));
        }
        stop_flag.store(true, std::memory_order_relaxed);
        for (auto& th : readers) {
            th.join();
        }
    }

    TEST(PartitioningTest, PartitionRunnerStageProgressionAndPauseIntent) {
        core::param::TrainingParameters params;
        params.dataset.data_path = fs::path("nonexistent_partition_runner_ds_12345");
        params.dataset.output_path = fs::path("nonexistent_partition_runner_out_12345");
        part::PartitionRunConfig cfg;
        part::PartitionRunner runner(params, cfg);

        const auto init_snap = runner.snapshot();
        EXPECT_EQ(init_snap.phase, part::PartitionPhase::Idle);
        EXPECT_EQ(init_snap.stage_epoch, 0u);
        EXPECT_EQ(runner.block_count(), 0u);

        const auto prep = runner.prepare();
        EXPECT_FALSE(prep.has_value());
        EXPECT_EQ(runner.snapshot().phase, part::PartitionPhase::Failed);
    }

    TEST(PartitioningTest, PrepareRejectsOrphanedBlockDoneFromDifferentDataset) {
        ScopedTempDir tmp("orphaned_block_mismatch");
        const fs::path ds_dir = tmp.path() / "mini_colmap";
        const fs::path sparse_dir = ds_dir / "sparse" / "0";
        const fs::path img_dir = ds_dir / "images";
        std::error_code ec;
        core::native_fs::create_directories(sparse_dir, ec);
        core::native_fs::create_directories(img_dir, ec);

        std::vector<std::uint8_t> rgb(16u * 16u * 3u, 128u);
        std::string img_err;
        ASSERT_TRUE(core::image_codecs::write_jpeg(
            img_dir / "0001.jpg", rgb.data(), 16, 16, 3, 90, std::nullopt, img_err))
            << img_err;

        auto write_pod = [](std::ofstream& ofs, const auto& v) {
            ofs.write(reinterpret_cast<const char*>(&v), sizeof(v));
        };
        {
            std::ofstream ofs(sparse_dir / "cameras.bin", std::ios::binary);
            write_pod(ofs, std::uint64_t{1});
            write_pod(ofs, std::uint32_t{1});
            write_pod(ofs, std::int32_t{1});
            write_pod(ofs, std::uint64_t{16});
            write_pod(ofs, std::uint64_t{16});
            for (const double p : {16.0, 16.0, 8.0, 8.0}) write_pod(ofs, p);
            ASSERT_TRUE(ofs.good());
        }
        {
            std::ofstream ofs(sparse_dir / "images.bin", std::ios::binary);
            write_pod(ofs, std::uint64_t{1});
            write_pod(ofs, std::uint32_t{1});
            for (const double q : {1.0, 0.0, 0.0, 0.0}) write_pod(ofs, q);
            for (const double t : {0.0, 0.0, 0.0}) write_pod(ofs, t);
            write_pod(ofs, std::uint32_t{1});
            const char name[] = "0001.jpg";
            ofs.write(name, sizeof(name));
            write_pod(ofs, std::uint64_t{0});
            ASSERT_TRUE(ofs.good());
        }
        {
            std::ofstream ofs(sparse_dir / "points3D.bin", std::ios::binary);
            write_pod(ofs, std::uint64_t{1});
            write_pod(ofs, std::uint64_t{1});
            for (const double xyz : {0.0, 0.0, 5.0}) write_pod(ofs, xyz);
            for (const std::uint8_t c : {std::uint8_t{120}, std::uint8_t{130}, std::uint8_t{140}}) {
                write_pod(ofs, c);
            }
            write_pod(ofs, double{0.1});
            write_pod(ofs, std::uint64_t{0});
            ASSERT_TRUE(ofs.good());
        }

        // Seed ONLY an orphaned blocks/block_B0000.done.json from another dataset (no stage1_done / plan_meta).
        const fs::path out_dir = tmp.path() / "out_orphan";
        const fs::path blk_done = out_dir / "partition_state" / "blocks" / "block_B0000.done.json";
        core::native_fs::create_directories(blk_done.parent_path(), ec);
        {
            std::ofstream ofs(blk_done, std::ios::binary | std::ios::trunc);
            ofs << R"({"plan_hash":99,"dataset_fingerprint":42,"stage2_config_hash":7,"block_id":"B0000","core_splats":2,"total_splats":4})";
            ASSERT_TRUE(ofs.good());
        }

        core::param::TrainingParameters run_params;
        run_params.optimization = core::param::OptimizationParameters::mrnf_defaults();
        run_params.optimization.mask_mode = core::param::MaskMode::None;
        run_params.optimization.use_depth_loss = false;
        run_params.optimization.use_normal_loss = false;
        run_params.dataset.data_path = ds_dir;
        run_params.dataset.output_path = out_dir;
        run_params.dataset.resize_factor = 1;
        part::PartitionRunConfig cfg;

        part::PartitionRunner runner(run_params, cfg);
        const auto res = runner.prepare();
        ASSERT_FALSE(res.has_value());
        EXPECT_NE(res.error().find("different dataset"), std::string::npos) << res.error();
        EXPECT_FALSE(core::native_fs::exists(out_dir / "partition_state" / "run_config.json", ec));
    }

    TEST(PartitioningTest, QualityFirstVramTiersStageBudgetsAndHaloMultiplier) {
        core::param::TrainingParameters params;
        params.optimization = core::param::OptimizationParameters::mrnf_defaults();

        io::SceneBundle huge_bundle;
        huge_bundle.registered_images = 15'000;
        huge_bundle.geom_point_count = 30'000'000;

        auto eval_tier = [&](const double vram_gb) {
            io::ScenePolicyOptions opts;
            opts.vram_gb_override = vram_gb;
            return io::evaluate_partition_policy(params, huge_bundle, opts);
        };

        // 1. Elastic VRAM-tiered per-block splat capacities (8-48+ GiB).
        const auto d8 = eval_tier(8.0);
        EXPECT_TRUE(d8.use_partitioning);
        EXPECT_EQ(d8.train_images, 15'000ULL);
        EXPECT_EQ(d8.target_block_splats, 4'000'000ULL);
        EXPECT_EQ(d8.max_block_splats, 5'800'000ULL);
        EXPECT_LT(d8.target_block_splats, d8.max_block_splats);
        EXPECT_LT(d8.max_block_splats, d8.single_gpu_max_cap);

        const auto d12 = eval_tier(12.0);
        EXPECT_EQ(d12.target_block_splats, 5'800'000ULL);
        EXPECT_EQ(d12.max_block_splats, 8'400'000ULL);
        EXPECT_LT(d12.target_block_splats, d12.max_block_splats);
        EXPECT_LT(d12.max_block_splats, d12.single_gpu_max_cap);

        const auto d16 = eval_tier(15.99); // real 16 GB GPUs report ~15.99 GiB via CUDA
        EXPECT_EQ(d16.target_block_splats, 7'600'000ULL);
        EXPECT_EQ(d16.max_block_splats, 11'000'000ULL);
        EXPECT_LT(d16.target_block_splats, d16.max_block_splats);
        EXPECT_LT(d16.max_block_splats, d16.single_gpu_max_cap);

        const auto d24 = eval_tier(23.99);
        EXPECT_EQ(d24.target_block_splats, 11'200'000ULL);
        EXPECT_EQ(d24.max_block_splats, 16'200'000ULL);
        EXPECT_LT(d24.target_block_splats, d24.max_block_splats);
        EXPECT_LT(d24.max_block_splats, d24.single_gpu_max_cap);

        const auto d32 = eval_tier(32.0);
        EXPECT_EQ(d32.target_block_splats, 14'800'000ULL);
        EXPECT_EQ(d32.max_block_splats, 21'500'000ULL);
        EXPECT_LT(d32.target_block_splats, d32.max_block_splats);
        EXPECT_LT(d32.max_block_splats, d32.single_gpu_max_cap);

        const auto d48 = eval_tier(48.0);
        EXPECT_EQ(d48.target_block_splats, 16'000'000ULL);
        EXPECT_EQ(d48.max_block_splats, 23'200'000ULL);
        EXPECT_LT(d48.target_block_splats, d48.max_block_splats);
        EXPECT_LT(d48.max_block_splats, d48.single_gpu_max_cap);

        // 2. Stage-1 & Stage-2 budgets and new PartitionRunConfig defaults scale cleanly by VRAM and image count.
        {
            core::param::TrainingParameters large_params = params;
            large_params.optimization.iterations = 120'000;
            const auto cfg8 = part::build_partition_run_config(large_params, d8);
            EXPECT_EQ(cfg8.stage1_max_cap, 2'200'000u);
            EXPECT_EQ(cfg8.stage1_iterations, 35'000u); // 2.5 * 15,000 = 37.5k -> clamped to 35k
            EXPECT_EQ(cfg8.max_proxy_splats, 400'000u);
            EXPECT_DOUBLE_EQ(cfg8.stage2_iters_per_camera, 25.0);
            EXPECT_EQ(cfg8.stage2_min_block_iters, 8'000u);
            EXPECT_EQ(cfg8.stage2_max_block_iters, 60'000u);
            EXPECT_TRUE(cfg8.adaptive_halo);
            EXPECT_EQ(cfg8.assign_render_max_width, 384);
            EXPECT_DOUBLE_EQ(cfg8.camera_cumulative_vis_stop, 0.85);
            EXPECT_DOUBLE_EQ(cfg8.camera_max_range_m, 0.0);
            EXPECT_DOUBLE_EQ(cfg8.camera_tau_vis, 0.06);

            const auto cfg12 = part::build_partition_run_config(large_params, d12);
            EXPECT_EQ(cfg12.stage1_max_cap, 3'200'000u);
            EXPECT_EQ(cfg12.max_proxy_splats, 600'000u);

            const auto cfg16 = part::build_partition_run_config(large_params, d16);
            EXPECT_EQ(cfg16.stage1_max_cap, 4'200'000u);
            EXPECT_EQ(cfg16.max_proxy_splats, 800'000u);

            const auto cfg24 = part::build_partition_run_config(large_params, d24);
            EXPECT_EQ(cfg24.stage1_max_cap, 6'200'000u);
            EXPECT_EQ(cfg24.stage1_iterations, 35'000u);
            EXPECT_EQ(cfg24.max_proxy_splats, 1'200'000u);

            const auto cfg32 = part::build_partition_run_config(large_params, d32);
            EXPECT_EQ(cfg32.stage1_max_cap, 8'000'000u);
            EXPECT_EQ(cfg32.max_proxy_splats, 1'500'000u);

            const auto cfg48 = part::build_partition_run_config(large_params, d48);
            EXPECT_EQ(cfg48.stage1_max_cap, 8'000'000u);
            EXPECT_EQ(cfg48.max_proxy_splats, 1'500'000u);

#ifndef GSPLAT_DELIVERY_MODE
            struct ScopedEnvVar {
                std::string name;
                std::optional<std::string> prev;
                ScopedEnvVar(std::string n, std::optional<std::string> val)
                    : name(std::move(n)), prev(core::environment::value(name.c_str())) {
                    (void)core::environment::set_value(name, val.value_or(""));
                }
                ~ScopedEnvVar() {
                    (void)core::environment::set_value(name, prev.value_or(""));
                }
            };

            // Kept QA smoke env overrides apply cleanly in non-delivery builds.
            {
                ScopedEnvVar g_blocks("GSPLAT_PARTITION_TARGET_BLOCKS", "4");
                ScopedEnvVar g_proxy("GSPLAT_PARTITION_PROXY_SPLATS", "123456");
                ScopedEnvVar g_iters("GSPLAT_PARTITION_BLOCK_ITERS", "500");
                const auto cfg_env = part::build_partition_run_config(large_params, d8);
                EXPECT_EQ(cfg_env.force_block_count, 4u);
                EXPECT_EQ(cfg_env.max_proxy_splats, 123456u);
                EXPECT_EQ(cfg_env.stage2_explicit_block_iters, 500u);
            }
#endif
        }
        {
            io::SceneBundle small_bundle;
            small_bundle.registered_images = 300;
            small_bundle.geom_point_count = 1'000'000;
            io::ScenePolicyOptions opts;
            opts.vram_gb_override = 8.0;
            const auto ds = io::evaluate_partition_policy(params, small_bundle, opts);
            core::param::TrainingParameters small_params = params;
            small_params.optimization.iterations = 24'000;
            const auto cfg_small = part::build_partition_run_config(small_params, ds);
            EXPECT_EQ(cfg_small.stage1_iterations, 10'000u); // floor
        }

        // 3. Halo area budget multiplier only counts interior neighbor faces and clamps safely.
        {
            part::PartitionBlock blk;
            blk.core_min = glm::dvec3(0.0, 0.0, 0.0);
            blk.core_max = glm::dvec3(50.0, 50.0, 20.0);
            blk.halo_min = glm::dvec3(-10.0, -10.0, -2.0);
            blk.halo_max = glm::dvec3(60.0, 60.0, 22.0);
            blk.halo_m = 10.0;
            // Isolated single block (no neighbors) -> exact 1.0
            EXPECT_DOUBLE_EQ(part::compute_block_halo_cap_multiplier(blk), 1.0);

            // Corner block (2 interior XY neighbors on 50x50m, 10m halo) -> (60/50)^2 = 1.44
            blk.has_neighbor_x_pos = true;
            blk.has_neighbor_y_pos = true;
            EXPECT_NEAR(part::compute_block_halo_cap_multiplier(blk), 1.44, 1e-9);

            // Interior block (4 interior XY neighbors on 50x50m, 10m halo) -> (70/50)^2 = 1.96 -> clamped 1.65
            blk.has_neighbor_x_neg = true;
            blk.has_neighbor_y_neg = true;
            EXPECT_DOUBLE_EQ(part::compute_block_halo_cap_multiplier(blk), 1.65);

            // Zero halo or non-finite halo bounds -> safe fallback 1.0
            blk.halo_m = 0.0;
            EXPECT_DOUBLE_EQ(part::compute_block_halo_cap_multiplier(blk), 1.0);
            blk.halo_m = 10.0;
            blk.halo_min.x = std::numeric_limits<double>::quiet_NaN();
            EXPECT_DOUBLE_EQ(part::compute_block_halo_cap_multiplier(blk), 1.0);
        }
    }

    TEST(PartitioningTest, RobustSceneBoundsClipsStrayFloatersUsingParallaxBaselineGuard) {
        std::vector<glm::dvec3> cams;
        cams.reserve(40);
        for (int iy = 0; iy < 5; ++iy) {
            for (int ix = 0; ix < 8; ++ix) {
                cams.emplace_back(
                    static_cast<double>(ix) * (20.0 / 7.0),
                    static_cast<double>(iy) * 5.0,
                    1.7);
            }
        }

        std::mt19937 rng(2026u);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::vector<glm::dvec3> coarse_pts;
        coarse_pts.reserve(2005);
        for (int i = 0; i < 2000; ++i) {
            coarse_pts.emplace_back(-10.0 + 40.0 * u01(rng), -10.0 + 40.0 * u01(rng), 8.0 * u01(rng));
        }
        for (int i = 0; i < 5; ++i) {
            coarse_pts.emplace_back(600.0 + i, -500.0 - i, 300.0 + i);
        }

        const auto [bmin, bmax] = part::compute_robust_scene_bounds(coarse_pts, cams);
        for (const auto& c : cams) {
            EXPECT_LE(bmin.x, c.x - 2.0 + 1e-9);
            EXPECT_LE(bmin.y, c.y - 2.0 + 1e-9);
            EXPECT_LE(bmin.z, c.z - 2.0 + 1e-9);
            EXPECT_GE(bmax.x, c.x + 2.0 - 1e-9);
            EXPECT_GE(bmax.y, c.y + 2.0 - 1e-9);
            EXPECT_GE(bmax.z, c.z + 2.0 - 1e-9);
        }
        EXPECT_GT(bmin.y, -100.0);
        EXPECT_LT(bmax.x, 100.0);
        EXPECT_LT(bmax.z, 100.0);

        // Edge case: < 2 cameras falls back to minimum margin (25m XY, 15m Z) and clips far floaters.
        const std::vector<glm::dvec3> one_cam = {{0.0, 0.0, 2.0}};
        const std::vector<glm::dvec3> wide_pts = {{-500.0, 0.0, 0.0}, {0.0, 0.0, 2.0}, {500.0, 0.0, 200.0}};
        const auto [omin, omax] = part::compute_robust_scene_bounds(wide_pts, one_cam);
        EXPECT_GE(omin.x, -25.0 - 1e-9);
        EXPECT_LE(omax.x, 25.0 + 1e-9);
        EXPECT_LE(omax.z, 17.0 + 1e-9);
    }

    TEST(PartitioningTest, EmptyCoarseInitShardTilePreservesTrueWeightAndRoiScalesGeomCap) {
        // 1. Two 50m tiles: tile (0,0) has 500k pts and 100 coarse samples;
        //    tile (1,0) has 500k pts and 0 coarse samples.
        io::InitShardIndex idx;
        idx.tile_size_m = 50.0;
        idx.world_min = {0.0, 0.0, 0.0};
        idx.world_max = {100.0, 50.0, 10.0};
        idx.total_points = 1'000'000u;
        idx.tiles.push_back({0, 0, 0.0f, 10.0f, 500'000u});
        idx.tiles.push_back({1, 0, 0.0f, 10.0f, 500'000u});

        std::vector<part::DensitySample> density_samples;
        for (int i = 0; i < 100; ++i) {
            const glm::dvec3 p(0.5 + 0.45 * static_cast<double>(i), 25.0, 5.0);
            density_samples.push_back({p, 1.0});
        }

        part::reweight_density_samples_with_init_shards(idx, density_samples);

        std::size_t tile0_cnt = 0;
        std::size_t tile1_cnt = 0;
        double tile0_w = 0.0;
        double tile1_w = 0.0;
        for (const auto& s : density_samples) {
            if (s.pos.x >= 0.0 && s.pos.x < 50.0 && s.pos.y >= 0.0 && s.pos.y < 50.0) {
                ++tile0_cnt;
                tile0_w += s.weight;
            } else if (s.pos.x >= 50.0 && s.pos.x < 100.0 && s.pos.y >= 0.0 && s.pos.y < 50.0) {
                ++tile1_cnt;
                tile1_w += s.weight;
            }
        }
        EXPECT_EQ(tile0_cnt, 100u);
        EXPECT_GE(tile1_cnt, 2u);
        EXPECT_LE(tile1_cnt, 64u);
        EXPECT_GT(tile0_w, 0.0);
        EXPECT_NEAR(tile1_w, tile0_w, tile0_w * 0.05);

        // 2. ROI estimation scaling with 0.05 floor.
        EXPECT_EQ(part::estimate_partition_scene_splats(10'000'000ULL, 0ULL, 5'000u, 0.10, 1'500'000u),
                  3'000'000u);
        EXPECT_EQ(part::estimate_partition_scene_splats(10'000'000ULL, 0ULL, 5'000u, 0.0, 1'500'000u),
                  1'500'000u);
        EXPECT_EQ(part::estimate_partition_scene_splats(10'000'000ULL, 0ULL, 5'000u, 1.0, 1'500'000u),
                  30'000'000u);
    }

    TEST(PartitioningTest, RunConfigV3RoundTripAndInvalidVersionRejection) {
        ScopedTempDir tmp("run_config_v3");
        const fs::path state_dir = tmp.path() / "partition_state";
        const fs::path s1_dir = state_dir / "stage1";
        std::error_code ec;
        core::native_fs::create_directories(s1_dir, ec);

        // 1. v3 save/load round-trip succeeds and preserves Task 1 fields.
        part::PartitionRunConfig cfg;
        cfg.stage1_iterations = 12'345u;
        cfg.max_proxy_splats = 420'000u;
        cfg.seam_guard_band_m = 2.5f;
        cfg.adaptive_halo = false;
        cfg.assign_render_max_width = 512;
        cfg.camera_cumulative_vis_stop = 0.90;
        cfg.camera_max_range_m = 75.0;
        const fs::path rc_path = state_dir / "run_config.json";
        ASSERT_TRUE(part::save_partition_run_config_atomic(rc_path, cfg, true).has_value());
        const auto loaded = part::load_partition_run_config(rc_path);
        ASSERT_TRUE(loaded.has_value()) << loaded.error();
        EXPECT_TRUE(loaded->holdout_eval_views);
        EXPECT_EQ(loaded->config.stage1_iterations, 12'345u);
        EXPECT_EQ(loaded->config.max_proxy_splats, 420'000u);
        EXPECT_FLOAT_EQ(loaded->config.seam_guard_band_m, 2.5f);
        EXPECT_FALSE(loaded->config.adaptive_halo);
        EXPECT_EQ(loaded->config.assign_render_max_width, 512);
        EXPECT_DOUBLE_EQ(loaded->config.camera_cumulative_vis_stop, 0.90);
        EXPECT_DOUBLE_EQ(loaded->config.camera_max_range_m, 75.0);

        core::param::TrainingParameters params;
        params.dataset.data_path = tmp.path() / "ds_v3";
        const std::vector<std::string> cams = {"L/0001.JPG", "R/0001.JPG"};
        const auto fp_same = part::compute_partition_fingerprints(params, cfg, cams);

        core::param::TrainingParameters params_other = params;
        params_other.dataset.data_path = tmp.path() / "ds_other";
        const auto fp_other = part::compute_partition_fingerprints(params_other, cfg, cams);

        // 2. Complete Stage-1 artifacts + partition plan + valid v3 run_config.json -> ExactResume.
        const std::vector<io::DiffuseSplatRecord> dummy_recs(4);
        ASSERT_TRUE(io::write_gshard_atomic(s1_dir / "coarse_model.gshard", dummy_recs).has_value());
        {
            std::ofstream out(core::native_fs::native_path(s1_dir / "global_appearance.gsb"),
                              std::ios::binary | std::ios::trunc);
            out << "GSAP";
        }
        part::PartitionPlan plan;
        plan.world_min = {0.0, 0.0, 0.0};
        plan.world_max = {40.0, 20.0, 10.0};
        plan.halo_m = 10.0;
        part::PartitionBlock blk;
        blk.id = "B0000";
        blk.core_min = plan.world_min;
        blk.core_max = plan.world_max;
        blk.halo_min = plan.world_min;
        blk.halo_max = plan.world_max;
        blk.halo_m = 10.0;
        plan.blocks.push_back(blk);
        plan.plan_hash = part::compute_partition_plan_hash(plan);
        ASSERT_TRUE(part::save_partition_plan_atomic(state_dir / "partition_plan.json", plan).has_value());
        {
            std::ofstream out(core::native_fs::native_path(state_dir / "partition_plan_meta.json"),
                              std::ios::binary | std::ios::trunc);
            out << R"({"version":1,"dataset_fingerprint":)" << fp_same.dataset_fingerprint
                << R"(,"stage1_config_hash":)" << fp_same.stage1_config_hash
                << R"(,"plan_config_hash":)" << fp_same.plan_config_hash
                << R"(,"plan_hash":)" << plan.plan_hash << "}";
        }
        {
            std::ofstream out(core::native_fs::native_path(s1_dir / "stage1_done.json"),
                              std::ios::binary | std::ios::trunc);
            out << R"({"version":2,"dataset_fingerprint":)" << fp_same.dataset_fingerprint
                << R"(,"stage1_config_hash":)" << fp_same.stage1_config_hash
                << R"(,"coarse_splats":4,"scene_scale":1.0})";
        }

        ASSERT_TRUE(part::save_partition_run_config_atomic(rc_path, cfg, true).has_value());
        const auto insp_v3_exact = part::inspect_partition_state_dir(tmp.path(), fp_same);
        EXPECT_EQ(insp_v3_exact.compat, part::PartitionResumeCompat::ExactResume);
        EXPECT_TRUE(insp_v3_exact.has_saved_run_config);
        ASSERT_TRUE(insp_v3_exact.saved_run_config.has_value());
        EXPECT_TRUE(insp_v3_exact.saved_holdout_eval_views);
        EXPECT_EQ(insp_v3_exact.saved_run_config->stage1_iterations, 12'345u);
        EXPECT_EQ(insp_v3_exact.saved_run_config->max_proxy_splats, 420'000u);

        EXPECT_EQ(part::inspect_partition_state_dir(tmp.path(), fp_other).compat,
                  part::PartitionResumeCompat::DatasetMismatch);

        // 3. Unsupported versions (including retired v1/v2), overflow versions, and malformed JSON return Corrupted.
        for (const std::string bad_ver : {"0", "1", "2", "4", "99", "4294967297", "4294967298", "-1"}) {
            std::ofstream out(core::native_fs::native_path(rc_path), std::ios::binary | std::ios::trunc);
            out << R"({"version":)" << bad_ver << "}";
            out.close();
            EXPECT_FALSE(part::load_partition_run_config(rc_path).has_value());
            EXPECT_EQ(part::inspect_partition_state_dir(tmp.path(), fp_same).compat,
                      part::PartitionResumeCompat::Corrupted)
                << "version=" << bad_ver;
        }
        {
            std::ofstream out(core::native_fs::native_path(rc_path), std::ios::binary | std::ios::trunc);
            out << "{not valid json";
        }
        EXPECT_EQ(part::inspect_partition_state_dir(tmp.path(), fp_same).compat,
                  part::PartitionResumeCompat::Corrupted);

        // 4. New fingerprint fields isolate plan vs stage2 changes cleanly.
        {
            part::PartitionRunConfig c_base;
            const auto fp0 = part::compute_partition_fingerprints(params, c_base, cams);

            part::PartitionRunConfig c_ah = c_base;
            c_ah.adaptive_halo = !c_base.adaptive_halo;
            const auto fp_ah = part::compute_partition_fingerprints(params, c_ah, cams);
            EXPECT_EQ(fp_ah.dataset_fingerprint, fp0.dataset_fingerprint);
            EXPECT_EQ(fp_ah.stage1_config_hash, fp0.stage1_config_hash);
            EXPECT_NE(fp_ah.plan_config_hash, fp0.plan_config_hash);
            EXPECT_EQ(fp_ah.stage2_config_hash, fp0.stage2_config_hash);

            auto check_s2_only = [&](auto mutate) {
                part::PartitionRunConfig cm = c_base;
                mutate(cm);
                const auto fpm = part::compute_partition_fingerprints(params, cm, cams);
                EXPECT_EQ(fpm.dataset_fingerprint, fp0.dataset_fingerprint);
                EXPECT_EQ(fpm.stage1_config_hash, fp0.stage1_config_hash);
                EXPECT_EQ(fpm.plan_config_hash, fp0.plan_config_hash);
                EXPECT_NE(fpm.stage2_config_hash, fp0.stage2_config_hash);
            };
            check_s2_only([](part::PartitionRunConfig& c) { c.assign_render_max_width = 512; });
            check_s2_only([](part::PartitionRunConfig& c) { c.camera_cumulative_vis_stop = 0.70; });
            check_s2_only([](part::PartitionRunConfig& c) { c.camera_max_range_m = 60.0; });
            check_s2_only([](part::PartitionRunConfig& c) { c.camera_tau_vis = 0.12; });
            check_s2_only([](part::PartitionRunConfig& c) { c.max_blocks_per_camera = 6u; });
            check_s2_only([](part::PartitionRunConfig& c) { c.min_cameras_per_block = 32u; });
        }

        // 6. Appearance and background switches invalidate Stage-1 and Stage-2 fingerprints so
        //    switching between PPISP-only / full bilateral / SolidColor / Skybox cannot ExactResume.
        core::param::TrainingParameters p_base = params;
        p_base.optimization.use_exposure_correction = true;
        p_base.optimization.exposure_correction_grid_start_iter = 200;
        p_base.optimization.bg_mode = core::param::BackgroundMode::Skybox;
        const auto fp_base = part::compute_partition_fingerprints(p_base, cfg, cams);

        core::param::TrainingParameters p_ppisp_only = p_base;
        p_ppisp_only.optimization.exposure_correction_grid_start_iter = -1;
        const auto fp_ppisp_only = part::compute_partition_fingerprints(p_ppisp_only, cfg, cams);
        EXPECT_NE(fp_ppisp_only.stage1_config_hash, fp_base.stage1_config_hash);
        EXPECT_NE(fp_ppisp_only.stage2_config_hash, fp_base.stage2_config_hash);

        core::param::TrainingParameters p_no_exp = p_base;
        p_no_exp.optimization.use_exposure_correction = false;
        const auto fp_no_exp = part::compute_partition_fingerprints(p_no_exp, cfg, cams);
        EXPECT_NE(fp_no_exp.stage1_config_hash, fp_base.stage1_config_hash);
        EXPECT_NE(fp_no_exp.stage2_config_hash, fp_base.stage2_config_hash);

        core::param::TrainingParameters p_solid_bg = p_base;
        p_solid_bg.optimization.bg_mode = core::param::BackgroundMode::SolidColor;
        const auto fp_solid_bg = part::compute_partition_fingerprints(p_solid_bg, cfg, cams);
        EXPECT_NE(fp_solid_bg.stage1_config_hash, fp_base.stage1_config_hash);
        EXPECT_NE(fp_solid_bg.stage2_config_hash, fp_base.stage2_config_hash);

        core::param::TrainingParameters p_grid_dim = p_base;
        p_grid_dim.optimization.bilateral_grid_X = p_base.optimization.bilateral_grid_X + 2;
        const auto fp_grid_dim = part::compute_partition_fingerprints(p_grid_dim, cfg, cams);
        EXPECT_NE(fp_grid_dim.stage1_config_hash, fp_base.stage1_config_hash);
    }

    namespace {

        bool has_cuda_device() {
            int count = 0;
            return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
        }

        class ScopedEnvGuard {
        public:
            ScopedEnvGuard(std::string name, std::optional<std::string> value)
                : name_(std::move(name)), prev_(core::environment::value(name_.c_str())) {
                (void)core::environment::set_value(name_, value.value_or(""));
            }
            ~ScopedEnvGuard() {
                (void)core::environment::set_value(name_, prev_.value_or(""));
            }

            ScopedEnvGuard(const ScopedEnvGuard&) = delete;
            ScopedEnvGuard& operator=(const ScopedEnvGuard&) = delete;

        private:
            std::string name_;
            std::optional<std::string> prev_;
        };

        std::shared_ptr<core::Camera> make_pinhole_camera_at(
            const glm::dvec3& center,
            const glm::dvec3& look_dir,
            const float focal,
            const int width,
            const int height,
            const int uid) {
            const glm::dvec3 fwd = glm::normalize(look_dir);
            const glm::dvec3 up_ref = (std::abs(fwd.z) < 0.9) ? glm::dvec3(0.0, 0.0, 1.0) : glm::dvec3(0.0, 1.0, 0.0);
            const glm::dvec3 right = glm::normalize(glm::cross(fwd, up_ref));
            const glm::dvec3 down = glm::cross(fwd, right);
            std::vector<float> r_vals = {
                static_cast<float>(right.x), static_cast<float>(right.y), static_cast<float>(right.z),
                static_cast<float>(down.x), static_cast<float>(down.y), static_cast<float>(down.z),
                static_cast<float>(fwd.x), static_cast<float>(fwd.y), static_cast<float>(fwd.z),
            };
            std::vector<float> t_vals = {
                static_cast<float>(-glm::dot(right, center)),
                static_cast<float>(-glm::dot(down, center)),
                static_cast<float>(-glm::dot(fwd, center)),
            };
            return std::make_shared<core::Camera>(
                core::Tensor::from_vector(r_vals, {3, 3}, core::Device::CPU),
                core::Tensor::from_vector(t_vals, {3}, core::Device::CPU),
                focal, focal, 0.5f * static_cast<float>(width), 0.5f * static_cast<float>(height),
                core::Tensor{}, core::Tensor{},
                core::CameraModelType::PINHOLE,
                "pinhole_" + std::to_string(uid) + ".jpg",
                fs::path{}, fs::path{},
                width, height,
                uid, 1);
        }

        struct SplatBuilder {
            std::vector<float> pos;
            std::vector<float> scales;
            std::vector<float> rots;
            std::vector<float> opac;

            void add(const float x, const float y, const float z,
                     const float sx, const float sy, const float sz,
                     const float logit_opac = 6.0f) {
                pos.push_back(x);
                pos.push_back(y);
                pos.push_back(z);
                scales.push_back(std::log(sx));
                scales.push_back(std::log(sy));
                scales.push_back(std::log(sz));
                rots.push_back(1.0f);
                rots.push_back(0.0f);
                rots.push_back(0.0f);
                rots.push_back(0.0f);
                opac.push_back(logit_opac);
            }

            void add_wall_x(const float x, const float y0, const float y1,
                            const float z0, const float z1, const float step,
                            const float thickness = 0.08f, const float radius = 1.0f) {
                for (float y = y0; y <= y1 + 1e-4f; y += step) {
                    for (float z = z0; z <= z1 + 1e-4f; z += step) {
                        add(x, y, z, thickness, radius, radius);
                    }
                }
            }

            void add_wall_y(const float y, const float x0, const float x1,
                            const float z0, const float z1, const float step,
                            const float thickness = 0.08f, const float radius = 1.0f,
                            const float skip_x0 = 1e9f, const float skip_x1 = -1e9f,
                            const float skip_z0 = 1e9f, const float skip_z1 = -1e9f) {
                for (float x = x0; x <= x1 + 1e-4f; x += step) {
                    for (float z = z0; z <= z1 + 1e-4f; z += step) {
                        if (x >= skip_x0 && x <= skip_x1 && z >= skip_z0 && z <= skip_z1) {
                            continue;
                        }
                        add(x, y, z, radius, thickness, radius);
                    }
                }
            }

            void add_plane_z(const float z, const float x0, const float x1,
                             const float y0, const float y1, const float step,
                             const float thickness = 0.08f, const float radius = 1.0f) {
                for (float x = x0; x <= x1 + 1e-4f; x += step) {
                    for (float y = y0; y <= y1 + 1e-4f; y += step) {
                        add(x, y, z, radius, radius, thickness);
                    }
                }
            }

            [[nodiscard]] core::SplatData build(const float scene_scale = 20.0f) const {
                const std::size_t n = opac.size();
                std::vector<float> sh0(n * 3u, 0.25f);
                return core::SplatData(
                    0,
                    core::Tensor::from_vector(pos, {n, 3}, core::Device::CUDA),
                    core::Tensor::from_vector(sh0, {n, 1, 3}, core::Device::CUDA),
                    core::Tensor::empty({n, 0, 3}, core::Device::CUDA),
                    core::Tensor::from_vector(scales, {n, 3}, core::Device::CUDA),
                    core::Tensor::from_vector(rots, {n, 4}, core::Device::CUDA),
                    core::Tensor::from_vector(opac, {n, 1}, core::Device::CUDA),
                    scene_scale);
            }
        };

        bool block_contains_cam(const part::CameraAssignmentSummary& summary,
                                const std::size_t block_idx,
                                const std::size_t cam_idx) {
            const auto& v = summary.block_camera_indices.at(block_idx);
            return std::find(v.begin(), v.end(), cam_idx) != v.end();
        }

        std::size_t count_blocks_for_cam(const part::CameraAssignmentSummary& summary,
                                         const std::size_t cam_idx) {
            std::size_t count = 0;
            for (const auto& v : summary.block_camera_indices) {
                if (std::find(v.begin(), v.end(), cam_idx) != v.end()) {
                    ++count;
                }
            }
            return count;
        }

        struct SavedCamDims {
            int w = 0;
            int h = 0;
            bool loaded = false;
        };

        std::vector<SavedCamDims> snapshot_cam_dims(
            const std::vector<std::shared_ptr<core::Camera>>& cams) {
            std::vector<SavedCamDims> out;
            out.reserve(cams.size());
            for (const auto& c : cams) {
                out.push_back({c->image_width(), c->image_height(), c->image_size_loaded()});
            }
            return out;
        }

        void expect_cam_dims_restored(
            const std::vector<std::shared_ptr<core::Camera>>& cams,
            const std::vector<SavedCamDims>& saved) {
            ASSERT_EQ(cams.size(), saved.size());
            for (std::size_t i = 0; i < cams.size(); ++i) {
                EXPECT_EQ(cams[i]->image_width(), saved[i].w) << "cam " << i;
                EXPECT_EQ(cams[i]->image_height(), saved[i].h) << "cam " << i;
                EXPECT_EQ(cams[i]->image_size_loaded(), saved[i].loaded) << "cam " << i;
            }
        }

    } // namespace

    TEST(PartitioningTest, RenderedCameraAssignmentRespectsOcclusionCumulativeStopAndRestoresCameraDims) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "No CUDA device available";
        }

        // 1. Two-room opaque wall test: Block 0 x in [0, 20], Block 1 x in [20, 40], halo 10m.
        //    Room 0 camera sits at x=15 (inside Block 1's 10m Halo!) looking toward the solid wall at x=19.5.
        //    Room 1 camera sits at x=25 (inside Block 0's 10m Halo!) looking toward the solid wall at x=20.5.
        {
            part::PartitionPlan plan;
            plan.world_min = {0.0, 0.0, 0.0};
            plan.world_max = {40.0, 20.0, 10.0};
            plan.halo_m = 10.0;
            part::PartitionBlock b0;
            b0.id = "B0000";
            b0.gx = 0;
            b0.core_min = {0.0, 0.0, 0.0};
            b0.core_max = {20.0, 20.0, 10.0};
            b0.halo_min = {-2.0, -2.0, -2.0};
            b0.halo_max = {30.0, 22.0, 12.0};
            b0.halo_m = 10.0;
            b0.has_neighbor_x_pos = true;
            part::PartitionBlock b1;
            b1.id = "B0001";
            b1.gx = 1;
            b1.core_min = {20.0, 0.0, 0.0};
            b1.core_max = {40.0, 20.0, 10.0};
            b1.halo_min = {10.0, -2.0, -2.0};
            b1.halo_max = {42.0, 22.0, 12.0};
            b1.halo_m = 10.0;
            b1.has_neighbor_x_neg = true;
            plan.blocks = {b0, b1};

            SplatBuilder sb;
            // Opaque separating walls owned by Block 0 (x=19.5) and Block 1 (x=20.5),
            // extended beyond the rooms so wide fisheye rays cannot leak around the wall.
            sb.add_wall_x(19.5f, -4.0f, 24.0f, -4.0f, 14.0f, 1.0f, 0.08f, 1.2f);
            sb.add_wall_x(20.5f, -4.0f, 24.0f, -4.0f, 14.0f, 1.0f, 0.08f, 1.2f);
            // Textured floor & ceiling in both rooms.
            sb.add_plane_z(0.5f, 1.0f, 19.0f, 1.0f, 19.0f, 1.5f, 0.08f, 1.2f);
            sb.add_plane_z(9.5f, 1.0f, 19.0f, 1.0f, 19.0f, 1.5f, 0.08f, 1.2f);
            sb.add_plane_z(0.5f, 21.0f, 39.0f, 1.0f, 19.0f, 1.5f, 0.08f, 1.2f);
            sb.add_plane_z(9.5f, 21.0f, 39.0f, 1.0f, 19.0f, 1.5f, 0.08f, 1.2f);
            auto model = sb.build(20.0f);

            std::vector<std::shared_ptr<core::Camera>> cams = {
                make_fisheye_camera_at({15.0, 10.0, 5.0}, {1.0, 0.0, 0.0}, 0),
                make_fisheye_camera_at({25.0, 10.0, 5.0}, {-1.0, 0.0, 0.0}, 1),
            };
            cams[1]->set_image_dimensions(800, 800);
            const auto saved_dims = snapshot_cam_dims(cams);

            part::BlockCameraAssignerConfig cfg;
            cfg.min_cameras_per_block = 1u;
            cfg.assign_render_max_width = 256;
            const auto res = part::assign_cameras_to_blocks_rendered(plan, cams, model, cfg);
            ASSERT_TRUE(res.has_value()) << res.error();
            expect_cam_dims_restored(cams, saved_dims);

            EXPECT_TRUE(block_contains_cam(*res, 0u, 0u));
            EXPECT_FALSE(block_contains_cam(*res, 1u, 0u))
                << "Opaque wall must prevent Room 0 camera from binding to Block 1 despite being inside Block 1's halo";
            EXPECT_TRUE(block_contains_cam(*res, 1u, 1u));
            EXPECT_FALSE(block_contains_cam(*res, 0u, 1u))
                << "Opaque wall must prevent Room 1 camera from binding to Block 0 despite being inside Block 0's halo";

            // 1b. Starvation top-up: raising min_cameras_per_block=2 on the same 2-camera scene
            //     must backfill both blocks via finalize_and_summarize_assignments.
            part::BlockCameraAssignerConfig cfg_starve = cfg;
            cfg_starve.min_cameras_per_block = 2u;
            const auto res_starve = part::assign_cameras_to_blocks_rendered(plan, cams, model, cfg_starve);
            ASSERT_TRUE(res_starve.has_value()) << res_starve.error();
            expect_cam_dims_restored(cams, saved_dims);
            EXPECT_EQ(res_starve->min_cameras_in_any_block, 2u);
            EXPECT_EQ(res_starve->max_cameras_in_any_block, 2u);
            EXPECT_TRUE(block_contains_cam(*res_starve, 0u, 0u));
            EXPECT_TRUE(block_contains_cam(*res_starve, 0u, 1u));
            EXPECT_TRUE(block_contains_cam(*res_starve, 1u, 0u));
            EXPECT_TRUE(block_contains_cam(*res_starve, 1u, 1u));
        }

        // 2. Compact 4-block cumulative stop: 4 blocks in [0, 40] x [0, 40] with enclosed cubicle in B0
        //    and open central plaza at (20, 20, 5) viewing all 4 blocks equally.
        {
            part::PartitionPlan plan;
            plan.world_min = {0.0, 0.0, 0.0};
            plan.world_max = {40.0, 40.0, 10.0};
            plan.halo_m = 6.0;
            for (int gy = 0; gy < 2; ++gy) {
                for (int gx = 0; gx < 2; ++gx) {
                    part::PartitionBlock b;
                    b.id = "B000" + std::to_string(gy * 2 + gx);
                    b.gx = gx;
                    b.gy = gy;
                    b.core_min = {gx * 20.0, gy * 20.0, 0.0};
                    b.core_max = {(gx + 1) * 20.0, (gy + 1) * 20.0, 10.0};
                    b.halo_min = {b.core_min.x - (gx > 0 ? 6.0 : 2.0),
                                  b.core_min.y - (gy > 0 ? 6.0 : 2.0), -2.0};
                    b.halo_max = {b.core_max.x + (gx == 0 ? 6.0 : 2.0),
                                  b.core_max.y + (gy == 0 ? 6.0 : 2.0), 12.0};
                    b.halo_m = 6.0;
                    b.has_neighbor_x_neg = (gx > 0);
                    b.has_neighbor_x_pos = (gx == 0);
                    b.has_neighbor_y_neg = (gy > 0);
                    b.has_neighbor_y_pos = (gy == 0);
                    plan.blocks.push_back(b);
                }
            }

            SplatBuilder sb;
            // Fully enclosed cubicle deep inside Block 0: [2, 10] x [2, 10] x [0.5, 9.5].
            sb.add_wall_x(2.0f, 2.0f, 10.0f, 0.5f, 9.5f, 1.0f, 0.08f, 1.0f);
            sb.add_wall_x(10.0f, 2.0f, 10.0f, 0.5f, 9.5f, 1.0f, 0.08f, 1.0f);
            sb.add_wall_y(2.0f, 2.0f, 10.0f, 0.5f, 9.5f, 1.0f, 0.08f, 1.0f);
            sb.add_wall_y(10.0f, 2.0f, 10.0f, 0.5f, 9.5f, 1.0f, 0.08f, 1.0f);
            sb.add_plane_z(0.5f, 2.0f, 10.0f, 2.0f, 10.0f, 1.0f, 0.08f, 1.0f);
            sb.add_plane_z(9.5f, 2.0f, 10.0f, 2.0f, 10.0f, 1.0f, 0.08f, 1.0f);
            // Open central plaza floor spanning all 4 blocks cleanly (no occlusion around x=20, y=20).
            sb.add_plane_z(0.5f, 11.0f, 38.0f, 1.0f, 38.0f, 1.5f, 0.08f, 1.3f);
            sb.add_plane_z(0.5f, 1.0f, 10.5f, 11.0f, 38.0f, 1.5f, 0.08f, 1.3f);
            auto model = sb.build(20.0f);

            std::vector<std::shared_ptr<core::Camera>> cams = {
                make_fisheye_camera_at({6.0, 6.0, 5.0}, {-1.0, -1.0, 0.0}, 10),
                make_fisheye_camera_at({20.0, 20.0, 6.0}, {0.0, 0.0, -1.0}, 11),
            };
            const auto saved_dims = snapshot_cam_dims(cams);

            part::BlockCameraAssignerConfig cfg;
            cfg.min_cameras_per_block = 1u;
            cfg.cumulative_vis_stop = 0.85;
            cfg.tau_vis = 0.06;
            cfg.min_cov_share = 0.01;
            cfg.max_blocks_per_camera = 4u;
            cfg.assign_render_max_width = 256;
            const auto res = part::assign_cameras_to_blocks_rendered(plan, cams, model, cfg);
            ASSERT_TRUE(res.has_value()) << res.error();
            expect_cam_dims_restored(cams, saved_dims);

            EXPECT_EQ(count_blocks_for_cam(*res, 0u), 1u);
            EXPECT_TRUE(block_contains_cam(*res, 0u, 0u));
            const std::size_t plaza_blocks = count_blocks_for_cam(*res, 1u);
            EXPECT_GE(plaza_blocks, 3u);
            EXPECT_LE(plaza_blocks, 4u);

            // 2b. Binding max_blocks_per_camera cap: restrict the open-plaza camera to <= 2 blocks
            //     (with min_cameras_per_block=0 so starvation top-up does not mask the cap).
            part::BlockCameraAssignerConfig cfg_cap = cfg;
            cfg_cap.min_cameras_per_block = 0u;
            cfg_cap.max_blocks_per_camera = 2u;
            const auto res_cap = part::assign_cameras_to_blocks_rendered(plan, cams, model, cfg_cap);
            ASSERT_TRUE(res_cap.has_value()) << res_cap.error();
            expect_cam_dims_restored(cams, saved_dims);
            EXPECT_EQ(count_blocks_for_cam(*res_cap, 0u), 1u);
            EXPECT_EQ(count_blocks_for_cam(*res_cap, 1u), 2u);
            EXPECT_LE(res_cap->max_blocks_per_camera_observed, 2u);
        }
    }

    TEST(PartitioningTest, SingleBlockCameraAssignmentSummary) {
        const auto zero_blocks = part::make_single_block_camera_assignment(0u, 5u);
        EXPECT_TRUE(zero_blocks.block_camera_indices.empty());
        EXPECT_EQ(zero_blocks.min_cameras_in_any_block, 0u);
        EXPECT_EQ(zero_blocks.max_cameras_in_any_block, 0u);

        const auto zero_cams = part::make_single_block_camera_assignment(1u, 0u);
        ASSERT_EQ(zero_cams.block_camera_indices.size(), 1u);
        EXPECT_TRUE(zero_cams.block_camera_indices[0].empty());
        EXPECT_EQ(zero_cams.min_cameras_in_any_block, 0u);
        EXPECT_EQ(zero_cams.max_cameras_in_any_block, 0u);

        const auto single = part::make_single_block_camera_assignment(1u, 5u);
        ASSERT_EQ(single.block_camera_indices.size(), 1u);
        EXPECT_EQ(single.block_camera_indices[0], (std::vector<std::size_t>{0u, 1u, 2u, 3u, 4u}));
        EXPECT_DOUBLE_EQ(single.avg_blocks_per_camera, 1.0);
        EXPECT_EQ(single.max_blocks_per_camera_observed, 1u);
        EXPECT_EQ(single.min_cameras_in_any_block, 5u);
        EXPECT_EQ(single.max_cameras_in_any_block, 5u);

        EXPECT_THROW((void)part::make_single_block_camera_assignment(2u, 5u), std::invalid_argument);
    }

    TEST(PartitioningTest, RenderedCameraAssignmentSmallRoiExteriorAndTileBatchRetry) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "No CUDA device available";
        }

        // 1. Review Focus #3: 2-block ROI [0, 20] x [0, 10] x [0, 10] surrounded by dense exterior
        //    coarse splats (bid == -1) covering > 40% of an exterior camera's view while ROI blocks
        //    cover ~18-25% each. Verify exterior camera binds to BOTH ROI blocks, while a far
        //    camera hitting < 1% foreground ROI pixels is NOT assigned to both as non-core candidates.
        {
            part::PartitionPlan plan;
            plan.world_min = {0.0, 0.0, 0.0};
            plan.world_max = {20.0, 10.0, 10.0};
            plan.halo_m = 4.0;
            part::PartitionBlock b0;
            b0.id = "B0000";
            b0.gx = 0;
            b0.core_min = {0.0, 0.0, 0.0};
            b0.core_max = {10.0, 10.0, 10.0};
            b0.halo_min = {-2.0, -2.0, -2.0};
            b0.halo_max = {14.0, 12.0, 12.0};
            b0.halo_m = 4.0;
            b0.has_neighbor_x_pos = true;
            part::PartitionBlock b1;
            b1.id = "B0001";
            b1.gx = 1;
            b1.core_min = {10.0, 0.0, 0.0};
            b1.core_max = {20.0, 10.0, 10.0};
            b1.halo_min = {6.0, -2.0, -2.0};
            b1.halo_max = {22.0, 12.0, 12.0};
            b1.halo_m = 4.0;
            b1.has_neighbor_x_neg = true;
            plan.blocks = {b0, b1};

            SplatBuilder sb;
            // ROI solid panels inside B0 (x in [0.5, 9.5]) and B1 (x in [10.5, 19.5]) at y=8.
            sb.add_wall_y(8.0f, 0.5f, 9.5f, 0.5f, 9.5f, 0.75f, 0.08f, 0.9f);
            sb.add_wall_y(8.0f, 10.5f, 19.5f, 0.5f, 9.5f, 0.75f, 0.08f, 0.9f);
            // Surrounding exterior coarse wall (bid == -1) framing the ROI tightly so
            // exterior camera sees >40% exterior and ~18-22% of each ROI block, and far camera
            // sees >99% exterior and <1% of each ROI block.
            sb.add_wall_y(8.0f, -20.0f, 40.0f, -15.0f, 25.0f, 1.5f, 0.08f, 1.3f,
                          -0.2f, 20.2f, -0.2f, 10.2f);
            sb.add_wall_y(8.0f, -180.0f, 200.0f, -140.0f, 150.0f, 8.0f, 0.2f, 6.5f,
                          -22.0f, 42.0f, -17.0f, 27.0f);
            auto model = sb.build(20.0f);

            // cam 0: exterior camera framed on ROI + surrounding exterior wall
            // cam 1: far camera at dy=128m where each ROI block is ~0.15% (< 1%) of valid pixels
            // cam 2, cam 3: core cameras inside B0 and B1 to satisfy min_cameras_per_block=1
            std::vector<std::shared_ptr<core::Camera>> cams = {
                make_pinhole_camera_at({10.0, -2.0, 5.0}, {0.0, 1.0, 0.0}, 480.0f, 1024, 1024, 0),
                make_pinhole_camera_at({10.0, -120.0, 5.0}, {0.0, 1.0, 0.0}, 512.0f, 1024, 1024, 1),
                make_pinhole_camera_at({5.0, 2.0, 5.0}, {0.0, 1.0, 0.0}, 512.0f, 1024, 1024, 2),
                make_pinhole_camera_at({15.0, 2.0, 5.0}, {0.0, 1.0, 0.0}, 512.0f, 1024, 1024, 3),
            };
            const auto saved_dims = snapshot_cam_dims(cams);

            // Explicit max_range_m > 128m ensures cam 1's pixels are NOT discarded by the auto 50m cutoff
            // (so the test genuinely exercises min_cov_share rather than depth truncation).
            part::BlockCameraAssignerConfig cfg;
            cfg.max_range_m = 200.0;
            cfg.min_cameras_per_block = 1u;
            cfg.tau_vis = 0.06;
            cfg.min_cov_share = 0.01;
            cfg.cumulative_vis_stop = 0.85;
            cfg.assign_render_max_width = 256;
            const auto res = part::assign_cameras_to_blocks_rendered(plan, cams, model, cfg);
            ASSERT_TRUE(res.has_value()) << res.error();
            expect_cam_dims_restored(cams, saved_dims);

            EXPECT_TRUE(block_contains_cam(*res, 0u, 0u))
                << "Exterior camera must not be dropped from ROI Block 0 by bid==-1 dilution";
            EXPECT_TRUE(block_contains_cam(*res, 1u, 0u))
                << "Exterior camera must not be dropped from ROI Block 1 by bid==-1 dilution";
            EXPECT_EQ(count_blocks_for_cam(*res, 1u), 1u)
                << "Far camera hitting < 1% ROI pixels must not be added to non-core candidates";

            // Control assertion: with min_cov_share = 0.0, the exact same in-range far camera
            // sees both ROI blocks (~50% vis_share each) and binds to BOTH blocks, proving the
            // rejection above came from min_cov_share and not max_range_m truncation.
            part::BlockCameraAssignerConfig cfg_no_cov = cfg;
            cfg_no_cov.min_cov_share = 0.0;
            const auto res_no_cov = part::assign_cameras_to_blocks_rendered(plan, cams, model, cfg_no_cov);
            ASSERT_TRUE(res_no_cov.has_value()) << res_no_cov.error();
            expect_cam_dims_restored(cams, saved_dims);
            EXPECT_EQ(count_blocks_for_cam(*res_no_cov, 1u), 2u)
                << "Control check failed: far camera must see both ROI blocks when min_cov_share=0.0";
        }

        // 2. Review Focus #2: Tile-batching retry under tight GSPLAT_PAIR_BUDGET.
        {
            part::PartitionPlan plan;
            plan.world_min = {0.0, 0.0, 0.0};
            plan.world_max = {20.0, 20.0, 10.0};
            plan.halo_m = 4.0;
            part::PartitionBlock b0;
            b0.id = "B0000";
            b0.core_min = {0.0, 0.0, 0.0};
            b0.core_max = {10.0, 20.0, 10.0};
            b0.halo_min = {-2.0, -2.0, -2.0};
            b0.halo_max = {14.0, 22.0, 12.0};
            b0.halo_m = 4.0;
            b0.has_neighbor_x_pos = true;
            part::PartitionBlock b1;
            b1.id = "B0001";
            b1.gx = 1;
            b1.core_min = {10.0, 0.0, 0.0};
            b1.core_max = {20.0, 20.0, 10.0};
            b1.halo_min = {6.0, -2.0, -2.0};
            b1.halo_max = {22.0, 22.0, 12.0};
            b1.halo_m = 4.0;
            b1.has_neighbor_x_neg = true;
            plan.blocks = {b0, b1};

            SplatBuilder sb;
            // 1500 large overlapping splats filling every tile of the camera view:
            // ~864K pairs at 384px, ~216K at 192px, ~54K at 96px, ~24K at 64px.
            for (int i = 0; i < 1500; ++i) {
                const float x = (i % 2 == 0) ? 5.0f : 15.0f;
                const float y = 10.0f + 0.002f * static_cast<float>(i);
                const float z = 5.0f;
                sb.add(x, y, z, 20.0f, 1.0f, 20.0f, 0.5f);
            }
            auto model = sb.build(20.0f);

            std::vector<std::shared_ptr<core::Camera>> cams = {
                make_pinhole_camera_at({10.0, -2.0, 5.0}, {0.0, 1.0, 0.0}, 400.0f, 1024, 1024, 20),
            };
            const auto saved_dims = snapshot_cam_dims(cams);

            part::BlockCameraAssignerConfig cfg;
            cfg.min_cameras_per_block = 1u;
            cfg.assign_render_max_width = 384;

            // Budget forces tile-batching at 384px (and 192px), succeeds via halved resolution (<= 96px).
            {
                ScopedEnvGuard env_budget("GSPLAT_PAIR_BUDGET", "100000");
                const auto res = part::assign_cameras_to_blocks_rendered(plan, cams, model, cfg);
                ASSERT_TRUE(res.has_value()) << res.error();
                expect_cam_dims_restored(cams, saved_dims);
            }

            // Budget=1 forces tile-batching even at 64px -> must fail explicitly without crashing.
            {
                ScopedEnvGuard env_budget("GSPLAT_PAIR_BUDGET", "1");
                const auto res = part::assign_cameras_to_blocks_rendered(plan, cams, model, cfg);
                ASSERT_FALSE(res.has_value());
                EXPECT_NE(res.error().find("64px"), std::string::npos) << res.error();
                expect_cam_dims_restored(cams, saved_dims);
            }
        }
    }

    TEST(PartitioningTest, ClipExteriorHaloAndRotatedObbProxyExclusion) {
        constexpr double kTol = 1e-6;

        // 1. clip_exterior_halo_to_world=true aligns exterior faces strictly to core/world (ext_margin=0),
        //    while keeping full blk.halo_m on every interior seam shared with a neighbor.
        {
            std::vector<part::DensitySample> samples;
            samples.reserve(1600);
            for (int ix = 0; ix < 40; ++ix) {
                for (int iy = 0; iy < 40; ++iy) {
                    samples.push_back({{2.5 * ix + 1.0, 2.5 * iy + 1.0, 4.0}, 1.0});
                }
            }
            part::PartitionPlannerConfig cfg;
            cfg.halo_m = 10.0;
            cfg.adaptive_halo = false;
            cfg.clip_exterior_halo_to_world = true;
            cfg.force_block_count = 4u;

            const auto plan = part::plan_scene_partition(
                samples, {}, {0.0, 0.0, 0.0}, {100.0, 100.0, 8.0}, 16'000'000u, cfg);
            ASSERT_TRUE(plan.has_value()) << plan.error();
            ASSERT_EQ(plan->blocks.size(), 4u);
            for (const auto& b : plan->blocks) {
                EXPECT_NEAR(b.core_min.x - b.halo_min.x, b.has_neighbor_x_neg ? 10.0 : 0.0, kTol);
                EXPECT_NEAR(b.halo_max.x - b.core_max.x, b.has_neighbor_x_pos ? 10.0 : 0.0, kTol);
                EXPECT_NEAR(b.core_min.y - b.halo_min.y, b.has_neighbor_y_neg ? 10.0 : 0.0, kTol);
                EXPECT_NEAR(b.halo_max.y - b.core_max.y, b.has_neighbor_y_pos ? 10.0 : 0.0, kTol);
                EXPECT_NEAR(b.core_min.z - b.halo_min.z, 0.0, kTol);
                EXPECT_NEAR(b.halo_max.z - b.core_max.z, 0.0, kTol);
            }
        }

        // 2. Rotated global_roi OBB in CoarseProxyConfig keeps corner triangles (blk.halo \ global_roi)
        //    and out-of-halo exterior absorbers in the frozen proxy, while strictly excluding (blk.halo ∩ global_roi).
        {
            ScopedTempDir tmp("obb_proxy");
            const fs::path gshard_path = tmp.path() / "coarse_obb.gshard";
            const float c45 = std::cos(glm::radians(45.0f));
            const float s45 = std::sin(glm::radians(45.0f));
            part::GlobalRoiObb roi{};
            roi.active = true;
            roi.min_local = {-10.0f, -10.0f, -5.0f};
            roi.max_local = {10.0f, 10.0f, 5.0f};
            glm::mat4 box_to_world{1.0f};
            box_to_world[0][0] = c45;
            box_to_world[0][1] = s45;
            box_to_world[1][0] = -s45;
            box_to_world[1][1] = c45;
            roi.world_to_box = glm::inverse(box_to_world);

            auto make_rec = [](const float x, const float y, const float z) {
                io::DiffuseSplatRecord r{};
                r.x = x;
                r.y = y;
                r.z = z;
                r.scale[0] = r.scale[1] = r.scale[2] = std::log(0.5f);
                r.rot[0] = 1.0f;
                r.opacity = 2.0f; // high opacity
                return r;
            };

            // AABB halo [-14, 14] x [-14, 14] x [-5, 5] encloses the 45-deg rotated square [-10, 10]^2.
            // (0, 0, 0): inside halo ∩ roi -> MUST be excluded.
            // (12, 12, 0): inside AABB halo, outside rotated roi (|x'| = 16.97 > 10) -> MUST be retained as proxy.
            // (25, 0, 0): outside halo and outside roi -> MUST be retained as proxy.
            const std::vector<io::DiffuseSplatRecord> recs = {
                make_rec(0.0f, 0.0f, 0.0f),
                make_rec(12.0f, 12.0f, 0.0f),
                make_rec(25.0f, 0.0f, 0.0f),
            };
            ASSERT_TRUE(io::write_gshard_atomic(gshard_path, recs).has_value());

            part::CoarseProxyConfig pcfg{};
            pcfg.max_proxy_splats = 100u;
            pcfg.global_roi = roi;
            const auto sampled = part::sample_coarse_exterior_records(
                gshard_path, {-14.0, -14.0, -5.0}, {14.0, 14.0, 5.0}, pcfg);
            ASSERT_TRUE(sampled.has_value()) << sampled.error();
            ASSERT_EQ(sampled->size(), 2u);
            bool saw_corner = false;
            bool saw_exterior = false;
            for (const auto& r : *sampled) {
                EXPECT_FALSE(roi.contains(r.x, r.y, r.z));
                if (std::abs(r.x - 12.0f) < 1e-3f && std::abs(r.y - 12.0f) < 1e-3f) saw_corner = true;
                if (std::abs(r.x - 25.0f) < 1e-3f) saw_exterior = true;
            }
            EXPECT_TRUE(saw_corner);
            EXPECT_TRUE(saw_exterior);
        }

        // 3. Toggling crop_to_cropbox with an active cropbox invalidates both stage1_config_hash and plan_config_hash.
        {
            core::param::TrainingParameters p_crop;
            p_crop.dataset.data_path = "C:/dummy/scene";
            p_crop.cropbox = std::array<float, 6>{-10.0f, -10.0f, -5.0f, 10.0f, 10.0f, 5.0f};
            p_crop.optimization.crop_to_cropbox = true;

            core::param::TrainingParameters p_nocrop = p_crop;
            p_nocrop.optimization.crop_to_cropbox = false;

            const part::PartitionRunConfig pcfg{};
            const std::vector<std::string> cams = {"0001.jpg", "0002.jpg"};
            const auto fp_crop = part::compute_partition_fingerprints(p_crop, pcfg, cams);
            const auto fp_nocrop = part::compute_partition_fingerprints(p_nocrop, pcfg, cams);
            EXPECT_NE(fp_crop.stage1_config_hash, fp_nocrop.stage1_config_hash);
            EXPECT_NE(fp_crop.plan_config_hash, fp_nocrop.plan_config_hash);
        }
    }

} // namespace
