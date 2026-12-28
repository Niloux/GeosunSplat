/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/run_artifacts.hpp"
#include "app/training_session.hpp"
#include "core/native_fs.hpp"
#include "io/formats/rad_lod_builder.hpp"
#include "io/scene_bundle.hpp"
#include "io/tile_shard_format.hpp"
#include "training/partition/partition_orchestrator.hpp"
#ifdef GSPLAT_ENABLE_MESH
#include "mesh/io/tile_shard_store.hpp"
#endif

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

    namespace app = geosun::splat::app;
    namespace core = geosun::splat::core;
    namespace io = geosun::splat::io;
    namespace part = geosun::splat::training::partition;
    namespace fs = std::filesystem;

    class ScopedTempDir {
    public:
        explicit ScopedTempDir(const std::string& tag) {
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            dir_ = fs::temp_directory_path() / ("gs_gui_part_" + tag + "_" + std::to_string(stamp));
            std::error_code ec;
            core::native_fs::create_directories(dir_, ec);
        }
        ~ScopedTempDir() {
            std::error_code ec;
            core::native_fs::remove_all(dir_, ec);
        }
        const fs::path& path() const noexcept { return dir_; }

    private:
        fs::path dir_;
    };

    TEST(GuiPartitionSessionTest, RunArtifactsInspectPartitionAndOverwriteCleanup) {
        ScopedTempDir tmp("artifacts_cleanup");
        const fs::path state_dir = tmp.path() / "partition_state";
        const fs::path s1_dir = state_dir / "stage1";
        const fs::path blk_dir = state_dir / "blocks";
        const fs::path shards_dir = tmp.path() / "shards";
        std::error_code ec;
        core::native_fs::create_directories(s1_dir, ec);
        core::native_fs::create_directories(blk_dir, ec);
        core::native_fs::create_directories(shards_dir, ec);

        part::PartitionRunConfig cfg;
        core::param::TrainingParameters base_params;
        base_params.dataset.data_path = tmp.path() / "ds";
        const std::vector<std::string> cams = {"0001.jpg"};
        const auto fp = part::compute_partition_fingerprints(base_params, cfg, cams);

        const std::vector<io::DiffuseSplatRecord> recs(4);
        ASSERT_TRUE(io::write_gshard_atomic(s1_dir / "coarse_model.gshard", recs).has_value());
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
        ASSERT_TRUE(part::save_partition_run_config_atomic(state_dir / "run_config.json", cfg, false).has_value());
        ASSERT_TRUE(io::write_gshard_atomic(shards_dir / "block_B0000.gshard", recs).has_value());
        {
            std::ofstream ofs(tmp.path() / "tiles_manifest.json", std::ios::binary | std::ios::trunc);
            ofs << "{}";
        }
        {
            std::ofstream ofs(tmp.path() / "splats.rad", std::ios::binary | std::ios::trunc);
            ofs << "RAD";
        }
        {
            std::ofstream ofs(tmp.path() / "splats.rad.meta", std::ios::binary | std::ios::trunc);
            ofs << "META";
        }
        {
            std::ofstream ofs(tmp.path() / "keep_me.txt", std::ios::binary | std::ios::trunc);
            ofs << "keep";
        }

        const auto insp = app::RunArtifacts::inspect_output_dir(tmp.path(), fp);
        EXPECT_TRUE(insp.has_any_artifacts);
        EXPECT_TRUE(insp.has_partition_artifacts);
        EXPECT_EQ(insp.partition_info.compat, part::PartitionResumeCompat::ExactResume);
        EXPECT_TRUE(insp.partition_info.stage1_done);

        const auto cleaned = app::RunArtifacts::clean_run_artifacts_for_overwrite(
            tmp.path(), "splats", {}, /*cleanup_partition_artifacts=*/true);
        ASSERT_TRUE(cleaned.has_value()) << cleaned.error();
        EXPECT_FALSE(core::native_fs::exists(state_dir, ec));
        EXPECT_FALSE(core::native_fs::exists(shards_dir, ec));
        EXPECT_FALSE(core::native_fs::exists(tmp.path() / "tiles_manifest.json", ec));
        EXPECT_FALSE(core::native_fs::exists(tmp.path() / "splats.rad", ec));
        EXPECT_FALSE(core::native_fs::exists(tmp.path() / "splats.rad.meta", ec));
        EXPECT_TRUE(core::native_fs::is_regular_file(tmp.path() / "keep_me.txt", ec));
    }

    TEST(GuiPartitionSessionTest, PartitionHoldoutDecoupledFromSingleBlockEval) {
        core::param::TrainingParameters params;
        params.optimization = core::param::OptimizationParameters::mrnf_defaults();
        params.optimization.enable_eval = true;
        params.optimization.eval_all = false;
        params.dataset.test_every = 8;

        app::RunOptions opt_no_holdout;
        opt_no_holdout.partition_holdout_eval_views = false;
        const auto p_no = app::TrainingSession::preparePartitionBaseParams(params, opt_no_holdout);
        EXPECT_FALSE(p_no.optimization.enable_eval);
        EXPECT_FALSE(p_no.optimization.holds_out_eval_images());

        app::RunOptions opt_holdout;
        opt_holdout.partition_holdout_eval_views = true;
        const auto p_yes = app::TrainingSession::preparePartitionBaseParams(params, opt_holdout);
        EXPECT_TRUE(p_yes.optimization.enable_eval);
        EXPECT_FALSE(p_yes.optimization.eval_all);
        EXPECT_TRUE(p_yes.optimization.holds_out_eval_images());
        EXPECT_EQ(p_yes.dataset.test_every, 8);
    }

    TEST(GuiPartitionSessionTest, MaxCapRoutingAutoAndForceSinglePolicy) {
        io::SceneBundle huge;
        huge.registered_images = 4308;
        huge.geom_point_count = 8'500'000;

        core::param::TrainingParameters params;
        params.optimization = core::param::OptimizationParameters::mrnf_defaults();
        params.optimization.max_cap = 12'100'000;
        const int policy_default_cap = 12'100'000;

        // 1. Auto untouched max_cap on 8 GB -> partitions.
        {
            const auto d = app::TrainingSession::evaluatePartitionRouting(
                params, huge, /*vram_gb=*/8.0, app::PartitionRunMode::Auto, policy_default_cap, nullptr);
            EXPECT_TRUE(d.use_partitioning);
        }

        // 2. Auto with user-lowered max_cap below single_gpu_max_cap -> single block.
        {
            auto lowered = params;
            lowered.optimization.max_cap = 8'000'000;
            const auto d = app::TrainingSession::evaluatePartitionRouting(
                lowered, huge, /*vram_gb=*/8.0, app::PartitionRunMode::Auto, policy_default_cap, nullptr);
            EXPECT_FALSE(d.use_partitioning);
        }

        // 3. ForceSingle -> never partitions; warns when explicitly raised over single_gpu_max_cap.
        {
            auto raised = params;
            raised.optimization.max_cap = 20'000'000;
            std::string warn;
            const auto d = app::TrainingSession::evaluatePartitionRouting(
                raised, huge, /*vram_gb=*/8.0, app::PartitionRunMode::ForceSingle, policy_default_cap, &warn);
            EXPECT_FALSE(d.use_partitioning);
            EXPECT_FALSE(warn.empty());
        }

        // 4. ForcePartition on small 2M scene -> partitions.
        {
            io::SceneBundle small_b;
            small_b.registered_images = 200;
            small_b.geom_point_count = 400'000;
            const auto d = app::TrainingSession::evaluatePartitionRouting(
                params, small_b, /*vram_gb=*/24.0, app::PartitionRunMode::ForcePartition, 2'000'000, nullptr);
            EXPECT_TRUE(d.use_partitioning);
        }
    }

    TEST(GuiPartitionSessionTest, SessionDatasetAndRadCoexistenceAndManifestLifecycle) {
        ScopedTempDir tmp("rad_coexist");
        const fs::path shards_dir = tmp.path() / "shards";
        std::error_code ec;
        core::native_fs::create_directories(shards_dir, ec);

        std::vector<io::DiffuseSplatRecord> recs(128);
        for (std::size_t i = 0; i < recs.size(); ++i) {
            recs[i].x = static_cast<float>(i % 16) * 0.25f;
            recs[i].y = static_cast<float>(i / 16) * 0.25f;
            recs[i].z = 0.0f;
            recs[i].scale[0] = -2.0f;
            recs[i].scale[1] = -2.0f;
            recs[i].scale[2] = -2.0f;
            recs[i].rot[0] = 1.0f;
            recs[i].opacity = 1.5f;
        }
        const fs::path shard_p = shards_dir / "block_B0000.gshard";
        ASSERT_TRUE(io::write_gshard_atomic(shard_p, recs).has_value());

        io::TileShardManifest manifest;
        manifest.version = 1;
        manifest.macro_tile_size_m = 50.0;
        manifest.halo_m = 10.0;
        manifest.scene_scale = 1.0f;
        manifest.world_min = glm::dvec3(0.0, 0.0, -1.0);
        manifest.world_max = glm::dvec3(4.0, 2.0, 1.0);
        manifest.total_core_splats = recs.size();
        manifest.base_dir = tmp.path();
        manifest.tiles.push_back(io::TileShardEntry{
            .id = "B0000",
            .gx = 0,
            .gy = 0,
            .core_min = manifest.world_min,
            .core_max = manifest.world_max,
            .halo_m = 10.0,
            .total_splats = recs.size(),
            .core_splats = recs.size(),
            .file_path = shard_p,
        });
        const fs::path manifest_path = tmp.path() / "tiles_manifest.json";
        ASSERT_TRUE(io::write_tile_shard_manifest_v1_atomic(manifest_path, manifest).has_value());

        const fs::path rad_path = tmp.path() / "scene.rad";
        const auto built = io::build_rad_from_manifest(manifest_path, rad_path);
        ASSERT_TRUE(built.has_value()) << built.error();

        app::TrainingSession session;
        part::PartitionRuntimeSnapshot snap;
        snap.phase = part::PartitionPhase::Completed;
        snap.blocks_total = 1;
        snap.blocks_done = 1;
        snap.manifest_path = manifest_path;
        snap.rad_path = rad_path;

        std::string err;
        ASSERT_TRUE(session.attachPartitionRadPreview(rad_path, manifest_path, snap, err)) << err;
        EXPECT_TRUE(session.hasStreamingRadPreview());
        EXPECT_TRUE(session.hasSplats());
        EXPECT_EQ(session.activeTilesManifestPath(), manifest_path);
        ASSERT_TRUE(session.partitionSnapshot().has_value());
        EXPECT_EQ(session.partitionSnapshot()->blocks_total, 1);

        std::string reason;
        EXPECT_FALSE(session.isImageCompareAllowed(&reason));
        EXPECT_FALSE(reason.empty());

        ASSERT_TRUE(session.clearScene(err)) << err;
        EXPECT_FALSE(session.hasStreamingRadPreview());
        EXPECT_TRUE(session.activeTilesManifestPath().empty());
        EXPECT_FALSE(session.partitionSnapshot().has_value());
    }

    TEST(GuiPartitionSessionTest, TileShardManifestHandoffAndResetLifecycle) {
        ScopedTempDir tmp("manifest_handoff");
        const fs::path shards_dir = tmp.path() / "shards";
        std::error_code ec;
        core::native_fs::create_directories(shards_dir, ec);

        std::vector<io::DiffuseSplatRecord> recs(64);
        for (std::size_t i = 0; i < recs.size(); ++i) {
            recs[i].x = static_cast<float>(i % 8) * 0.5f;
            recs[i].y = static_cast<float>(i / 8) * 0.5f;
            recs[i].scale[0] = -2.0f;
            recs[i].scale[1] = -2.0f;
            recs[i].scale[2] = -2.0f;
            recs[i].opacity = 1.0f;
        }
        const fs::path shard_p = shards_dir / "block_B0000.gshard";
        ASSERT_TRUE(io::write_gshard_atomic(shard_p, recs).has_value());

        io::TileShardManifest manifest;
        manifest.version = 1;
        manifest.macro_tile_size_m = 50.0;
        manifest.halo_m = 10.0;
        manifest.scene_scale = 1.0f;
        manifest.world_min = glm::dvec3(0.0, 0.0, -1.0);
        manifest.world_max = glm::dvec3(4.0, 4.0, 1.0);
        manifest.total_core_splats = recs.size();
        manifest.base_dir = tmp.path();
        manifest.tiles.push_back(io::TileShardEntry{
            .id = "B0000",
            .gx = 0,
            .gy = 0,
            .core_min = manifest.world_min,
            .core_max = manifest.world_max,
            .halo_m = 10.0,
            .total_splats = recs.size(),
            .core_splats = recs.size(),
            .file_path = shard_p,
        });
        const fs::path manifest_path = tmp.path() / "tiles_manifest.json";
        ASSERT_TRUE(io::write_tile_shard_manifest_v1_atomic(manifest_path, manifest).has_value());

#ifdef GSPLAT_ENABLE_MESH
        const auto probed_ok = geosun::splat::mesh::read_tile_shard_manifest(manifest_path);
        ASSERT_TRUE(probed_ok.has_value()) << probed_ok.error();
        EXPECT_EQ(probed_ok->tiles.size(), 1u);

        const auto probed_bad = geosun::splat::mesh::read_tile_shard_manifest(tmp.path() / "missing_manifest.json");
        EXPECT_FALSE(probed_bad.has_value());
#endif

        const fs::path rad_path = tmp.path() / "model.rad";
        ASSERT_TRUE(io::build_rad_from_manifest(manifest_path, rad_path).has_value());

        app::TrainingSession session;
        part::PartitionRuntimeSnapshot snap;
        snap.phase = part::PartitionPhase::Completed;
        snap.manifest_path = manifest_path;
        snap.rad_path = rad_path;
        std::string err;
        ASSERT_TRUE(session.attachPartitionRadPreview(rad_path, manifest_path, snap, err)) << err;
        EXPECT_EQ(session.activeTilesManifestPath(), manifest_path);
        EXPECT_TRUE(session.consumePendingRadPreviewAttach());
        EXPECT_FALSE(session.consumePendingRadPreviewAttach());

        ASSERT_TRUE(session.resetTraining(err)) << err;
        EXPECT_TRUE(session.activeTilesManifestPath().empty());
        EXPECT_FALSE(session.partitionSnapshot().has_value());
    }

} // namespace
