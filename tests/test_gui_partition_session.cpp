/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/run_artifacts.hpp"
#include "app/training_session.hpp"
#include "core/image_codecs.hpp"
#include "core/native_fs.hpp"
#include "core/tensor.hpp"
#include "io/formats/rad_lod_builder.hpp"
#include "io/scene_bundle.hpp"
#include "io/tile_shard_format.hpp"
#include "training/partition/partition_orchestrator.hpp"
#ifdef GSPLAT_ENABLE_MESH
#include "mesh/io/tile_shard_store.hpp"
#endif
#include <cuda_runtime.h>
#ifdef GSPLAT_ENABLE_GUI
#include "gui/app_context.hpp"
#include "gui/cuda_renderer.hpp"
#include "gui/start_train_modal.hpp"
#endif

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <type_traits>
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

    TEST(GuiPartitionSessionTest, ActiveTilesManifestPathReturnsByValueThreadSafely) {
        // Must return by value under mutex lock rather than exposing an unsynchronized reference.
        using ReturnT = decltype(std::declval<const app::TrainingSession&>().activeTilesManifestPath());
        EXPECT_FALSE(std::is_reference_v<ReturnT>);

        ScopedTempDir tmp("manifest_path_race_extra_long_directory_name_beyond_sso");
        const fs::path shards_dir = tmp.path() / "shards";
        std::error_code ec;
        core::native_fs::create_directories(shards_dir, ec);
        std::vector<io::DiffuseSplatRecord> recs(16);
        for (std::size_t i = 0; i < recs.size(); ++i) {
            recs[i].x = static_cast<float>(i) * 0.25f;
            recs[i].scale[0] = recs[i].scale[1] = recs[i].scale[2] = -2.0f;
            recs[i].opacity = 1.0f;
        }
        const fs::path shard_p = shards_dir / "block_B0000.gshard";
        ASSERT_TRUE(io::write_gshard_atomic(shard_p, recs).has_value());
        io::TileShardManifest manifest;
        manifest.version = 1;
        manifest.macro_tile_size_m = 50.0;
        manifest.halo_m = 10.0;
        manifest.world_min = glm::dvec3(0.0, 0.0, -1.0);
        manifest.world_max = glm::dvec3(4.0, 4.0, 1.0);
        manifest.total_core_splats = recs.size();
        manifest.base_dir = tmp.path();
        manifest.tiles.push_back(io::TileShardEntry{
            .id = "B0000",
            .core_min = manifest.world_min,
            .core_max = manifest.world_max,
            .halo_m = 10.0,
            .total_splats = recs.size(),
            .core_splats = recs.size(),
            .file_path = shard_p,
        });
        const fs::path manifest_path = tmp.path() / "very_long_tiles_manifest_filename_for_heap_alloc.json";
        ASSERT_TRUE(io::write_tile_shard_manifest_v1_atomic(manifest_path, manifest).has_value());
        const fs::path rad_path = tmp.path() / "model.rad";
        ASSERT_TRUE(io::build_rad_from_manifest(manifest_path, rad_path).has_value());

        app::TrainingSession session;
        part::PartitionRuntimeSnapshot snap;
        snap.phase = part::PartitionPhase::Completed;
        snap.manifest_path = manifest_path;
        snap.rad_path = rad_path;

        std::atomic<bool> stop{false};
        std::thread reader([&session, &manifest_path, &stop]() {
            while (!stop.load(std::memory_order_relaxed)) {
                const fs::path p = session.activeTilesManifestPath();
                if (!p.empty()) {
                    EXPECT_EQ(p, manifest_path);
                }
            }
        });
        std::string err;
        for (int i = 0; i < 12; ++i) {
            ASSERT_TRUE(session.attachPartitionRadPreview(rad_path, manifest_path, snap, err)) << err;
            ASSERT_TRUE(session.resetTraining(err)) << err;
        }
        stop.store(true, std::memory_order_relaxed);
        reader.join();
    }

    TEST(GuiPartitionSessionTest, LabNonGeometryOverridePreservesForcePartitionShrinking) {
        app::TrainingSession session;
        app::RunOptions base_opts;
        base_opts.partition_mode = app::PartitionRunMode::Auto;
        part::PartitionRunConfig tweaked = session.resolvePartitionRunConfig(base_opts);
        // Simulate Lab user tweaking only a non-geometry Stage-1 field while in Auto, then switching to ForcePartition.
        tweaked.stage1_iterations = 6000u;

        app::RunOptions force_opts;
        force_opts.partition_mode = app::PartitionRunMode::ForcePartition;
        force_opts.partition_config_override = tweaked;

        const auto resolved = session.resolvePartitionRunConfig(force_opts);
        EXPECT_EQ(resolved.stage1_iterations, 6000u);
        EXPECT_EQ(resolved.force_block_count, 4u);

        // On a 20 m scene, non-geometry Lab override must still trigger small-extent shrinking.
        io::PartitionPolicyDecision dec;
        dec.use_partitioning = true;
        dec.estimated_scene_cap = 1'200'000u;
        dec.single_gpu_max_cap = 2'000'000u;
        std::string note;
        const auto shrunk = app::TrainingSession::resolvePartitionRunConfigForExtent(
            session.params(), dec, glm::dvec3(20.0, 20.0, 5.0), force_opts, &note);
        EXPECT_EQ(shrunk.stage1_iterations, 6000u);
        EXPECT_EQ(shrunk.force_block_count, 4u);
        EXPECT_LT(shrunk.min_block_extent_m, 20.0);
        EXPECT_LT(shrunk.halo_m, 10.0);
        EXPECT_FALSE(note.empty());

        // Exact-resume lock_geometry preserves saved Auto config (force_block_count=0, 20m/10m) verbatim under ForcePartition.
        auto exact_resume_opts = force_opts;
        exact_resume_opts.partition_config_lock_geometry = true;
        const auto locked = app::TrainingSession::resolvePartitionRunConfigForExtent(
            session.params(), dec, glm::dvec3(20.0, 20.0, 5.0), exact_resume_opts, &note);
        EXPECT_EQ(locked.force_block_count, 0u);
        EXPECT_DOUBLE_EQ(locked.min_block_extent_m, 20.0);
        EXPECT_DOUBLE_EQ(locked.halo_m, 10.0);
        EXPECT_TRUE(note.empty());

        // Explicit user geometry override (force_block_count=6) is preserved untouched.
        auto explicit_geom_opts = force_opts;
        explicit_geom_opts.partition_config_override->force_block_count = 6u;
        const auto explicit_res = app::TrainingSession::resolvePartitionRunConfigForExtent(
            session.params(), dec, glm::dvec3(20.0, 20.0, 5.0), explicit_geom_opts, &note);
        EXPECT_EQ(explicit_res.force_block_count, 6u);
        EXPECT_DOUBLE_EQ(explicit_res.min_block_extent_m, 20.0);

        // Toggling adaptive_halo=false is treated as custom_geometry under ForcePartition (no shrinking).
        auto adaptive_halo_opts = force_opts;
        adaptive_halo_opts.partition_config_override->adaptive_halo = false;
        const auto adaptive_res = app::TrainingSession::resolvePartitionRunConfigForExtent(
            session.params(), dec, glm::dvec3(20.0, 20.0, 5.0), adaptive_halo_opts, &note);
        EXPECT_FALSE(adaptive_res.adaptive_halo);
        EXPECT_EQ(adaptive_res.force_block_count, 0u);
        EXPECT_DOUBLE_EQ(adaptive_res.min_block_extent_m, 20.0);
        EXPECT_DOUBLE_EQ(adaptive_res.halo_m, 10.0);
        EXPECT_TRUE(note.empty());
    }

    TEST(GuiPartitionSessionTest, PartitionTimingUsesPartitionEtaAndDoesNotMixTotalElapsedIntoBlockIps) {
        // In Stage 2 Block 3, total elapsed_seconds includes all prior stages/blocks (600 s),
        // while block iteration starts at 0 (e.g. 200/8000). Dividing 200/600 would yield a bogus 0.33 it/s.
        app::TrainingStats st{};
        st.is_partitioned = true;
        st.iteration = 200;
        st.total_iterations = 8000;
        st.elapsed_seconds = 600.0;
        st.recent_iters_per_sec = 0.0;
        st.partition_eta_seconds = 523.0;

        const auto t0 = app::computeTrainingTiming(st);
        EXPECT_DOUBLE_EQ(t0.effective_ips, 0.0);
        ASSERT_TRUE(t0.eta_seconds.has_value());
        EXPECT_NEAR(*t0.eta_seconds, 523.0, 1e-6);

        // Once recent_iters_per_sec is sampled for the active block, effective_ips uses it while ETA stays partition-wide.
        st.recent_iters_per_sec = 128.0;
        const auto t1 = app::computeTrainingTiming(st);
        EXPECT_NEAR(t1.effective_ips, 128.0, 1e-6);
        ASSERT_TRUE(t1.eta_seconds.has_value());
        EXPECT_NEAR(*t1.eta_seconds, 523.0, 1e-6);
    }

    TEST(GuiPartitionSessionTest, PartitionedStartRunBuildsRadAndPublishesManifestAtomically) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
            GTEST_SKIP() << "No CUDA device available";
        }
        ScopedTempDir tmp("session_e2e_rad_atomic");
        const fs::path ds_dir = tmp.path() / "mini_colmap";
        const fs::path sparse_dir = ds_dir / "sparse" / "0";
        const fs::path img_dir = ds_dir / "images";
        std::error_code ec;
        core::native_fs::create_directories(sparse_dir, ec);
        core::native_fs::create_directories(img_dir, ec);

        std::vector<std::uint8_t> rgb(32u * 32u * 3u, 140u);
        std::string img_err;
        for (int v = 0; v < 4; ++v) {
            ASSERT_TRUE(core::image_codecs::write_jpeg(
                img_dir / std::format("{:04d}.jpg", v), rgb.data(), 32, 32, 3, 90, std::nullopt, img_err))
                << img_err;
        }
        auto write_pod = [](std::ofstream& ofs, const auto& v) {
            ofs.write(reinterpret_cast<const char*>(&v), sizeof(v));
        };
        {
            std::ofstream ofs(sparse_dir / "cameras.bin", std::ios::binary);
            write_pod(ofs, std::uint64_t{1});
            write_pod(ofs, std::uint32_t{1});
            write_pod(ofs, std::int32_t{1});
            write_pod(ofs, std::uint64_t{32});
            write_pod(ofs, std::uint64_t{32});
            for (const double p : {32.0, 32.0, 16.0, 16.0}) write_pod(ofs, p);
            ASSERT_TRUE(ofs.good());
        }
        {
            std::ofstream ofs(sparse_dir / "images.bin", std::ios::binary);
            write_pod(ofs, std::uint64_t{4});
            for (int v = 0; v < 4; ++v) {
                write_pod(ofs, std::uint32_t(v + 1));
                for (const double q : {1.0, 0.0, 0.0, 0.0}) write_pod(ofs, q);
                for (const double t : {static_cast<double>(v) * 0.2 - 0.3, 0.0, 3.0}) write_pod(ofs, t);
                write_pod(ofs, std::uint32_t{1});
                const std::string name = std::format("{:04d}.jpg", v);
                ofs.write(name.c_str(), static_cast<std::streamsize>(name.size() + 1));
                write_pod(ofs, std::uint64_t{0});
            }
            ASSERT_TRUE(ofs.good());
        }
        {
            std::ofstream ofs(sparse_dir / "points3D.bin", std::ios::binary);
            write_pod(ofs, std::uint64_t{16});
            for (std::uint64_t p = 0; p < 16; ++p) {
                write_pod(ofs, p + 1);
                write_pod(ofs, (static_cast<double>(p % 4) - 1.5) * 0.25);
                write_pod(ofs, (static_cast<double>(p / 4) - 1.5) * 0.25);
                write_pod(ofs, 0.0);
                for (const std::uint8_t c : {std::uint8_t{120}, std::uint8_t{140}, std::uint8_t{160}}) {
                    write_pod(ofs, c);
                }
                write_pod(ofs, double{0.1});
                write_pod(ofs, std::uint64_t{0});
            }
            ASSERT_TRUE(ofs.good());
        }

        app::TrainingSession session;
        std::string err;
        ASSERT_TRUE(session.loadDataset(ds_dir, err, /*auto_load_config=*/false)) << err;
        session.params().optimization.mask_mode = core::param::MaskMode::None;
        session.params().optimization.use_depth_loss = false;
        session.params().optimization.use_normal_loss = false;
        session.params().optimization.bg_mode = core::param::BackgroundMode::SolidColor;

        part::PartitionRunConfig cfg;
        cfg.stage1_iterations = 2;
        cfg.stage1_max_cap = 2000;
        cfg.stage2_explicit_block_iters = 2;
        cfg.stage2_min_block_iters = 2;
        cfg.stage2_max_block_iters = 2;
        cfg.min_cameras_per_block = 1;
        cfg.stitch_ply = false;

        app::RunOptions opts;
        opts.output_dir = tmp.path() / "out_ok";
        opts.output_stem = "micro";
        opts.partition_mode = app::PartitionRunMode::ForcePartition;
        opts.auto_build_rad_preview = true;
        opts.auto_export_partition_ply = false;
        opts.save_log = true;
        opts.save_config = true;
        opts.partition_config_override = cfg;
        opts.partition_config_lock_geometry = true;
        ASSERT_TRUE(session.start_run(opts, err)) << err;

        bool saw_rad_attach = false;
        app::RunCompletionSummary comp;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(90);
        while (std::chrono::steady_clock::now() < deadline) {
            session.pollUpdates(0.016);
            if (session.consumePendingRadPreviewAttach() || session.hasStreamingRadPreview()) {
                saw_rad_attach = true;
                // Atomic completion publish invariant: by the time .rad preview is visible,
                // runner must be cleared, manifest published, and snapshot terminal.
                EXPECT_FALSE(session.isPartitionTrainingActive());
                EXPECT_FALSE(session.activeTilesManifestPath().empty());
                ASSERT_TRUE(session.partitionSnapshot().has_value());
                EXPECT_EQ(session.partitionSnapshot()->phase, part::PartitionPhase::Completed);
            }
            comp = session.consume_run_completion();
            if (comp.completed) {
                session.pollUpdates(0.016);
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        ASSERT_TRUE(comp.completed);
        ASSERT_TRUE(comp.succeeded) << comp.error;
        EXPECT_TRUE(comp.was_partitioned);
        EXPECT_TRUE(comp.rad_preview_loaded);
        EXPECT_TRUE(saw_rad_attach || session.hasStreamingRadPreview());
        EXPECT_TRUE(session.hasStreamingRadPreview());
        EXPECT_EQ(session.activeTilesManifestPath(), comp.manifest_path);
        EXPECT_FALSE(session.isPartitionTrainingActive());
        EXPECT_FALSE(session.isImageCompareAllowed());
        EXPECT_TRUE(core::native_fs::is_regular_file(opts.output_dir / app::RunArtifacts::kRunLogFileName, ec));
        EXPECT_TRUE(core::native_fs::is_regular_file(opts.output_dir / app::RunArtifacts::kConfigFileName, ec));
    }

    TEST(GuiPartitionSessionTest, StartPartitionedRunDoesNotWriteLogOrConfigOnDatasetMismatch) {
        ScopedTempDir tmp("session_mismatch_no_pollute");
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

        const fs::path out_dir = tmp.path() / "foreign_out";
        const fs::path s1_done = out_dir / "partition_state" / "stage1" / "stage1_done.json";
        core::native_fs::create_directories(s1_done.parent_path(), ec);
        {
            std::ofstream ofs(s1_done, std::ios::binary | std::ios::trunc);
            ofs << R"({"version":2,"dataset_fingerprint":42,"stage1_config_hash":1,"coarse_splats":10,"scene_scale":1.0})";
            ASSERT_TRUE(ofs.good());
        }

        app::TrainingSession session;
        std::string err;
        ASSERT_TRUE(session.loadDataset(ds_dir, err, /*auto_load_config=*/false)) << err;
        session.params().optimization.mask_mode = core::param::MaskMode::None;
        session.params().optimization.use_depth_loss = false;
        session.params().optimization.use_normal_loss = false;

        app::RunOptions opts;
        opts.output_dir = out_dir;
        opts.output_stem = "splats";
        opts.partition_mode = app::PartitionRunMode::ForcePartition;
        opts.overwrite_output = false;
        opts.save_log = true;
        opts.save_config = true;
        ASSERT_TRUE(session.start_run(opts, err)) << err;

        app::RunCompletionSummary comp;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (std::chrono::steady_clock::now() < deadline) {
            session.pollUpdates(0.016);
            comp = session.consume_run_completion();
            if (comp.completed) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        ASSERT_TRUE(comp.completed);
        EXPECT_FALSE(comp.succeeded);
        EXPECT_NE(comp.error.find("different dataset"), std::string::npos) << comp.error;
        EXPECT_FALSE(core::native_fs::exists(out_dir / app::RunArtifacts::kRunLogFileName, ec));
        EXPECT_FALSE(core::native_fs::exists(out_dir / app::RunArtifacts::kConfigFileName, ec));
    }

#ifdef GSPLAT_ENABLE_GUI
    namespace gui = geosun::splat::gui;

    struct TestGuiHarness {
        app::TrainingSession session;
        gui::ViewportBridge viewport_bridge;
        gui::D3D11Host host;
        gui::CudaViewportRenderer renderer;
        gui::CudaD3D11Texture viewport_tex;
        gui::NavCamera nav;
        gui::RenderSettings render_settings;
        gui::UiState ui_state;
        gui::theme::Fonts fonts;
        gui::ParamsPanel params_panel;
        gui::ImageComparePanel compare_panel;
        std::string gpu_label = "TestGPU";
        gui::GuiAppContext ctx{
            session, viewport_bridge, host, renderer, viewport_tex,
            nav, render_settings, ui_state, fonts, params_panel, compare_panel, gpu_label};
    };

    TEST(GuiPartitionSessionTest, StartTrainModalModeSwitchDetachesPartitionResumeCleanly) {
        TestGuiHarness h;
        h.ctx.start_train_modal.options_backup.partition_mode = app::PartitionRunMode::Auto;
        h.ctx.start_train_modal.options_backup.partition_holdout_eval_views = false;
        h.ctx.start_train_modal.options_backup.partition_config_override.reset();

        // Simulate user having selected conflict_action == 3 ("继续分块续训") which attached backup state.
        h.ctx.start_train_modal.conflict_action = 3;
        h.ctx.start_train_modal.conflict_attached_partition_resume = true;
        h.ctx.run_options.partition_mode = app::PartitionRunMode::ForcePartition;
        h.ctx.run_options.partition_holdout_eval_views = true;
        h.ctx.run_options.partition_config_override = part::PartitionRunConfig{};

        gui::apply_start_train_partition_mode(h.ctx, app::PartitionRunMode::ForceSingle);

        EXPECT_EQ(h.ctx.run_options.partition_mode, app::PartitionRunMode::ForceSingle);
        EXPECT_EQ(h.ctx.start_train_modal.conflict_action, 0);
        EXPECT_FALSE(h.ctx.start_train_modal.conflict_attached_partition_resume);
        EXPECT_FALSE(h.ctx.run_options.partition_holdout_eval_views);
        EXPECT_FALSE(h.ctx.run_options.partition_config_override.has_value());
    }

    TEST(GuiPartitionSessionTest, SceneResetClearsPartitionHoldoutAndOverrides) {
        TestGuiHarness h;
        h.ctx.run_options.partition_holdout_eval_views = true;
        h.ctx.run_options.partition_config_override = part::PartitionRunConfig{};

        h.ctx.clearViewportStateOnSceneReset();

        EXPECT_FALSE(h.ctx.run_options.partition_holdout_eval_views);
        EXPECT_FALSE(h.ctx.run_options.partition_config_override.has_value());
    }

    TEST(GuiPartitionSessionTest, ReleaseRadPoolTrimsCudaMemoryPool) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
            GTEST_SKIP() << "No CUDA device available";
        }
        core::Tensor::trim_memory_pool();

        constexpr std::size_t kAllocElems = 16u * 1024u * 1024u; // 64 MiB float32
        {
            auto tmp_gpu = core::Tensor::empty({kAllocElems}, core::Device::CUDA, core::DataType::Float32);
            ASSERT_TRUE(tmp_gpu.is_valid());
        }
        int dev = 0;
        ASSERT_EQ(cudaGetDevice(&dev), cudaSuccess);
        cudaMemPool_t pool = nullptr;
        ASSERT_EQ(cudaDeviceGetDefaultMemPool(&pool, dev), cudaSuccess);
        uint64_t used_before = 0;
        uint64_t reserved_before = 0;
        ASSERT_EQ(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used_before), cudaSuccess);
        ASSERT_EQ(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved_before), cudaSuccess);
        const uint64_t unused_before = (reserved_before > used_before) ? (reserved_before - used_before) : 0u;
        ASSERT_GE(unused_before, 32u * 1024u * 1024u) << "Expected cached pool allocation before releaseRadPool()";

        gui::CudaViewportRenderer renderer;
        renderer.releaseRadPool();

        uint64_t used_after = 0;
        uint64_t reserved_after = 0;
        ASSERT_EQ(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used_after), cudaSuccess);
        ASSERT_EQ(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved_after), cudaSuccess);
        const uint64_t unused_after = (reserved_after > used_after) ? (reserved_after - used_after) : 0u;
        EXPECT_LT(unused_after, 32u * 1024u * 1024u)
            << "releaseRadPool() left " << (unused_after / (1024u * 1024u)) << " MiB parked in CUDA memory pool";
    }

    TEST(GuiPartitionSessionTest, ReleaseStandalonePreviewUnlocksRadOverwriteOnWindows) {
        int device_count = 0;
        if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
            GTEST_SKIP() << "No CUDA device available";
        }
        ScopedTempDir tmp("rad_overwrite_unlock");
        const fs::path shards_dir = tmp.path() / "shards";
        fs::create_directories(shards_dir);

        std::vector<io::DiffuseSplatRecord> recs(1024u);
        for (std::size_t i = 0; i < recs.size(); ++i) {
            auto& r = recs[i];
            r.x = static_cast<float>(i % 32u) * 0.25f;
            r.y = static_cast<float>(i / 32u) * 0.25f;
            r.z = 0.5f;
            r.opacity = 1.0f;
            r.scale[0] = r.scale[1] = r.scale[2] = -2.5f;
            r.rot[0] = 1.0f;
        }
        const fs::path shard_fp = shards_dir / "B0000.gshard";
        ASSERT_TRUE(io::write_gshard_atomic(shard_fp, recs).has_value());

        io::TileShardManifest manifest;
        manifest.macro_tile_size_m = 20.0;
        manifest.scene_scale = 10.0f;
        manifest.base_dir = tmp.path();
        io::TileShardEntry entry;
        entry.id = "B0000";
        entry.file_path = shard_fp;
        entry.core_splats = recs.size();
        entry.total_splats = recs.size();
        manifest.tiles.push_back(std::move(entry));
        manifest.total_core_splats = recs.size();
        const fs::path manifest_path = tmp.path() / "tiles_manifest.json";
        ASSERT_TRUE(io::write_tile_shard_manifest_v1_atomic(manifest_path, manifest).has_value());

        io::RadBuildConfig bcfg;
        bcfg.page_splats = 1024u;
        bcfg.cluster_ratio = 4u;
        bcfg.zstd_level = 1;
        const fs::path rad_path = tmp.path() / "splats.rad";
        ASSERT_TRUE(io::build_rad_from_manifest(manifest_path, rad_path, bcfg).has_value());
        ASSERT_TRUE(fs::is_regular_file(rad_path));
        ASSERT_TRUE(fs::is_regular_file(tmp.path() / "splats.rad.meta"));

        TestGuiHarness h;
        part::PartitionRuntimeSnapshot snap;
        std::string err;
        ASSERT_TRUE(h.ctx.session.attachPartitionRadPreview(rad_path, manifest_path, snap, err)) << err;
        ASSERT_TRUE(h.ctx.session.hasStreamingRadPreview());

        // Releasing the RAD pool + standalone preview BEFORE clean_run_artifacts_for_overwrite()
        // must unmap .rad.meta and allow Windows to delete both .rad and .rad.meta cleanly (C2).
        h.ctx.renderer.releaseRadPool(h.ctx.session.standaloneSplatPtr());
        h.ctx.session.releaseStandalonePreview();
        EXPECT_FALSE(h.ctx.session.hasStreamingRadPreview());

        const auto clean = app::RunArtifacts::clean_run_artifacts_for_overwrite(
            tmp.path(), "splats", {}, /*cleanup_partition_artifacts=*/true);
        ASSERT_TRUE(clean.has_value()) << clean.error();
        EXPECT_FALSE(fs::exists(rad_path));
        EXPECT_FALSE(fs::exists(tmp.path() / "splats.rad.meta"));
    }
#endif

} // namespace
