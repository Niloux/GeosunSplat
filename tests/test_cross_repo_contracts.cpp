/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/checkpoint_format.hpp"
#include "core/image_codecs.hpp"
#include "core/image_io.hpp"
#include "core/native_fs.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"
#include "core/supervision_map.hpp"
#include "core/tensor.hpp"
#include "io/cache_image_loader.hpp"
#include "io/filesystem_utils.hpp"
#include "io/pipelined_image_loader.hpp"
#include "io/scene_bundle.hpp"
#include "io/scene_policy.hpp"
#include "training/components/rolling_shutter.hpp"
#include "training/las_prior_sidecar.hpp"
#include "training/photometric_weights_sidecar.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace {

    namespace fs = std::filesystem;

    struct ScopedTempDir {
        fs::path path;

        explicit ScopedTempDir(const std::string& tag) {
            const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
            path = fs::temp_directory_path() / ("geosunsplat_contract_test_" + tag + "_" + std::to_string(ticks));
            std::error_code ec;
            geosun::splat::core::native_fs::create_directories(path, ec);
        }

        ~ScopedTempDir() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    };

    std::shared_ptr<geosun::splat::core::Camera> make_test_camera(
        const std::string& image_name,
        const int uid,
        const int camera_id) {
        using namespace geosun::splat::core;
        return std::make_shared<Camera>(
            Tensor::eye(3, Device::CPU),
            Tensor::zeros({3}, Device::CPU),
            100.0f, 100.0f, 50.0f, 50.0f,
            Tensor{}, Tensor{},
            CameraModelType::PINHOLE,
            image_name,
            fs::path{},
            fs::path{},
            100, 100,
            uid,
            camera_id);
    }

    TEST(CrossRepoContracts, SceneBundleRoundTripAndCorruption) {
        ScopedTempDir root("bundle");
        const fs::path bundle_path = root.path / "scene.dat";

        geosun::splat::io::SceneBundle in;
        in.flags = geosun::splat::io::SceneBundle::kFlagHasCropbox |
                   geosun::splat::io::SceneBundle::kFlagHasCropboxRotation |
                   geosun::splat::io::SceneBundle::kFlagHasRollingShutter |
                   geosun::splat::io::SceneBundle::kFlagRsReadoutRows |
                   geosun::splat::io::SceneBundle::kFlagHasBlurWeights |
                   geosun::splat::io::SceneBundle::kFlagHasSupervision |
                   geosun::splat::io::SceneBundle::kFlagHasSolidMaskBand |
                   geosun::splat::io::SceneBundle::kFlagHasInitShards;
        in.geom_point_count = 3500000;
        in.registered_images = 12;
        in.selected_images = 10;
        in.init_point_count = 123456;
        in.cropbox = {-10.5, -20.25, -5.0, 15.5, 25.75, 12.0};
        in.cropbox_rotation = {1.5, -2.25, 45.0};
        in.rs_cameras.push_back({1, 0.015});

        geosun::splat::io::SceneBundle::ImageRecord rec;
        rec.name = R"(L\0001.JPG)";
        rec.camera_id = 1;
        rec.image_id = 7;
        rec.blur_weight = 0.65f;
        rec.depth_min_m = 2.0f;
        rec.depth_max_m = 30.0f;
        rec.rs_rotation = {0.01, -0.02, 0.005};
        rec.rs_velocity = {0.5, -0.25, 0.1};
        rec.rs_translation = {0.015 * 0.5, 0.015 * -0.25, 0.015 * 0.1};
        in.images.push_back(rec);

        ASSERT_TRUE(geosun::splat::io::write_scene_bundle(bundle_path, in).has_value());

        const auto out = geosun::splat::io::read_scene_bundle(bundle_path);
        ASSERT_TRUE(out.has_value()) << out.error();
        EXPECT_EQ(out->flags, in.flags);
        EXPECT_NE(out->flags & geosun::splat::io::SceneBundle::kFlagHasInitShards, 0u);
        EXPECT_EQ(out->geom_point_count, in.geom_point_count);
        EXPECT_EQ(out->registered_images, in.registered_images);
        EXPECT_EQ(out->selected_images, in.selected_images);
        EXPECT_EQ(out->init_point_count, in.init_point_count);
        EXPECT_EQ(out->cropbox, in.cropbox);
        EXPECT_EQ(out->cropbox_rotation, in.cropbox_rotation);
        ASSERT_EQ(out->rs_cameras.size(), 1u);
        EXPECT_EQ(out->rs_cameras[0].camera_id, 1);
        EXPECT_DOUBLE_EQ(out->rs_cameras[0].readout_s, 0.015);
        ASSERT_EQ(out->images.size(), 1u);
        EXPECT_EQ(out->images[0].name, "L/0001.JPG");
        EXPECT_FLOAT_EQ(out->images[0].blur_weight, 0.65f);

        std::vector<uint8_t> bytes;
        {
            std::ifstream f(bundle_path, std::ios::binary);
            ASSERT_TRUE(f.good());
            bytes.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        }
        ASSERT_GT(bytes.size(), 124u);

        // 1. Checksum corruption.
        {
            auto corrupted = bytes;
            corrupted[16] ^= 0xFFu;
            const fs::path p = root.path / "bad_crc.dat";
            std::ofstream out_f(p, std::ios::binary);
            out_f.write(reinterpret_cast<const char*>(corrupted.data()), static_cast<std::streamsize>(corrupted.size()));
            out_f.close();
            EXPECT_FALSE(geosun::splat::io::read_scene_bundle(p).has_value());
        }

        // 2. Truncated file.
        {
            const fs::path p = root.path / "trunc.dat";
            std::ofstream out_f(p, std::ios::binary);
            out_f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size() - 10));
            out_f.close();
            EXPECT_FALSE(geosun::splat::io::read_scene_bundle(p).has_value());
        }

        // 3. Wrong magic with recomputed checksum.
        {
            auto bad_magic = bytes;
            bad_magic[0] = 'X';
            const uint64_t h = geosun::splat::io::detail::scene_bundle_fnv1a64(bad_magic.data(), bad_magic.size() - 8);
            std::memcpy(bad_magic.data() + bad_magic.size() - 8, &h, sizeof(h));
            const fs::path p = root.path / "bad_magic.dat";
            std::ofstream out_f(p, std::ios::binary);
            out_f.write(reinterpret_cast<const char*>(bad_magic.data()), static_cast<std::streamsize>(bad_magic.size()));
            out_f.close();
            EXPECT_FALSE(geosun::splat::io::read_scene_bundle(p).has_value());
        }

        // 4. Wrong version with recomputed checksum.
        {
            auto bad_ver = bytes;
            bad_ver[4] = 99;
            const uint64_t h = geosun::splat::io::detail::scene_bundle_fnv1a64(bad_ver.data(), bad_ver.size() - 8);
            std::memcpy(bad_ver.data() + bad_ver.size() - 8, &h, sizeof(h));
            const fs::path p = root.path / "bad_ver.dat";
            std::ofstream out_f(p, std::ios::binary);
            out_f.write(reinterpret_cast<const char*>(bad_ver.data()), static_cast<std::streamsize>(bad_ver.size()));
            out_f.close();
            EXPECT_FALSE(geosun::splat::io::read_scene_bundle(p).has_value());
        }
    }

    TEST(CrossRepoContracts, CheckpointParamsCropboxRoundTrip) {
        using namespace geosun::splat::core;
        const auto base_opt = param::OptimizationParameters::mrnf_defaults();
        const param::DatasetConfig base_ds{};

        // 1. Both cropbox and cropbox_rotation restored.
        {
            nlohmann::json j;
            j["optimization"] = base_opt.to_json();
            j["dataset"] = base_ds.to_json();
            j["cropbox"] = {-1.5f, -2.5f, -3.5f, 4.5f, 5.5f, 6.5f};
            j["cropbox_rotation"] = {1.0f, -2.0f, 33.5f};

            const auto restored = parse_checkpoint_params_json(j.dump());
            ASSERT_TRUE(restored.cropbox.has_value());
            EXPECT_EQ(*restored.cropbox, (std::array<float, 6>{-1.5f, -2.5f, -3.5f, 4.5f, 5.5f, 6.5f}));
            ASSERT_TRUE(restored.cropbox_rotation.has_value());
            EXPECT_EQ(*restored.cropbox_rotation, (std::array<float, 3>{1.0f, -2.0f, 33.5f}));
        }

        // 2. Cropbox only.
        {
            nlohmann::json j;
            j["optimization"] = base_opt.to_json();
            j["dataset"] = base_ds.to_json();
            j["cropbox"] = {0.0f, 0.0f, 0.0f, 2.0f, 3.0f, 4.0f};

            param::TrainingParameters seed;
            seed.cropbox_rotation = std::array<float, 3>{9.0f, 9.0f, 9.0f};
            const auto restored = parse_checkpoint_params_json(j.dump(), seed);
            ASSERT_TRUE(restored.cropbox.has_value());
            EXPECT_EQ(*restored.cropbox, (std::array<float, 6>{0.0f, 0.0f, 0.0f, 2.0f, 3.0f, 4.0f}));
            EXPECT_FALSE(restored.cropbox_rotation.has_value());
        }

        // 3. Absent cropbox resets stale base_params values.
        {
            nlohmann::json j;
            j["optimization"] = base_opt.to_json();
            j["dataset"] = base_ds.to_json();

            param::TrainingParameters stale;
            stale.cropbox = std::array<float, 6>{-1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f};
            stale.cropbox_rotation = std::array<float, 3>{10.0f, 20.0f, 30.0f};
            const auto restored = parse_checkpoint_params_json(j.dump(), stale);
            EXPECT_FALSE(restored.cropbox.has_value());
            EXPECT_FALSE(restored.cropbox_rotation.has_value());
        }

        // 4. Invalid cropbox / dangling rotation throw std::runtime_error.
        {
            nlohmann::json bad_bounds;
            bad_bounds["optimization"] = base_opt.to_json();
            bad_bounds["cropbox"] = {5.0f, 0.0f, 0.0f, 1.0f, 2.0f, 3.0f};
            EXPECT_THROW((void)parse_checkpoint_params_json(bad_bounds.dump()), std::runtime_error);

            nlohmann::json bad_size;
            bad_size["optimization"] = base_opt.to_json();
            bad_size["cropbox"] = {0.0f, 0.0f, 0.0f};
            EXPECT_THROW((void)parse_checkpoint_params_json(bad_size.dump()), std::runtime_error);

            nlohmann::json dangling_rot;
            dangling_rot["optimization"] = base_opt.to_json();
            dangling_rot["cropbox_rotation"] = {1.0f, 2.0f, 3.0f};
            EXPECT_THROW((void)parse_checkpoint_params_json(dangling_rot.dump()), std::runtime_error);
        }

        // 5. Explicit overrides take precedence over checkpoint cropbox.
        {
            nlohmann::json j;
            j["optimization"] = base_opt.to_json();
            j["dataset"] = base_ds.to_json();
            j["cropbox"] = {-1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f};
            j["cropbox_rotation"] = {0.0f, 0.0f, 5.0f};

            auto restored = parse_checkpoint_params_json(j.dump());
            param::ExplicitTrainingOverrides overrides;
            overrides.cropbox = std::array<float, 6>{-10.0f, -10.0f, -10.0f, 10.0f, 10.0f, 10.0f};
            overrides.cropbox_rotation = std::array<float, 3>{0.0f, 0.0f, 25.0f};
            param::apply_explicit_training_overrides(restored, overrides);

            ASSERT_TRUE(restored.cropbox.has_value());
            EXPECT_EQ(*restored.cropbox, *overrides.cropbox);
            ASSERT_TRUE(restored.cropbox_rotation.has_value());
            EXPECT_EQ(*restored.cropbox_rotation, *overrides.cropbox_rotation);
        }
    }

    TEST(CrossRepoContracts, RollingShutterPathNormalization) {
        ScopedTempDir root("rs");

        geosun::splat::io::SceneBundle bundle;
        bundle.flags = geosun::splat::io::SceneBundle::kFlagHasRollingShutter |
                       geosun::splat::io::SceneBundle::kFlagRsReadoutRows;
        bundle.registered_images = 1;
        bundle.selected_images = 1;
        bundle.rs_cameras.push_back({1, 0.02});

        geosun::splat::io::SceneBundle::ImageRecord rec;
        rec.name = R"(L\0001.JPG)";
        rec.camera_id = 1;
        rec.image_id = 1;
        rec.rs_rotation = {0.01, -0.02, 0.03};
        rec.rs_velocity = {1.0, 2.0, -0.5};
        rec.rs_translation = {0.02 * 1.0, 0.02 * 2.0, 0.02 * -0.5};
        bundle.images.push_back(rec);

        ASSERT_TRUE(geosun::splat::io::write_scene_bundle(root.path / "scene.dat", bundle).has_value());

        const auto table_opt = geosun::splat::training::read_rolling_shutter(root.path);
        ASSERT_TRUE(table_opt.has_value()) << table_opt.error();
        ASSERT_TRUE(table_opt->has_value());

        auto cam_slash = make_test_camera("L/0001.JPG", 0, 1);
        auto cam_backslash = make_test_camera(R"(L\0001.JPG)", 1, 1);
        const std::vector<std::shared_ptr<geosun::splat::core::Camera>> cams = {cam_slash, cam_backslash};

        const auto attached = geosun::splat::training::attach_rolling_shutter(**table_opt, cams);
        ASSERT_TRUE(attached.has_value()) << attached.error();
        for (const auto& cam : cams) {
            ASSERT_TRUE(cam->rolling_shutter().has_value());
            EXPECT_TRUE(cam->rolling_shutter()->readout_rows);
            EXPECT_FLOAT_EQ(cam->rolling_shutter()->rotation[0], 0.01f);
            EXPECT_FLOAT_EQ(cam->rolling_shutter()->displacement[0], 0.02f);
            EXPECT_FLOAT_EQ(cam->rolling_shutter()->displacement[1], 0.04f);
            EXPECT_FLOAT_EQ(cam->rolling_shutter()->displacement[2], -0.01f);
        }

#ifndef GSPLAT_DELIVERY_MODE
        const std::string rs_json = R"({
            "readout_axis": "rows",
            "cameras": [{"camera_id": 1, "readout_s": 0.02}],
            "images": [{
                "image_id": 1,
                "camera_id": 1,
                "name": "L\\0001.JPG",
                "rotation_rad": [0.01, -0.02, 0.03],
                "velocity_m_s": [1.0, 2.0, -0.5],
                "translation_m": [0.02, 0.04, -0.01]
            }]
        })";
        const auto parsed = geosun::splat::training::parse_rolling_shutter(rs_json);
        ASSERT_TRUE(parsed.has_value()) << parsed.error();
        auto cam_json = make_test_camera("L/0001.JPG", 2, 1);
        const std::vector<std::shared_ptr<geosun::splat::core::Camera>> json_cams = {cam_json};
        ASSERT_TRUE(geosun::splat::training::attach_rolling_shutter(*parsed, json_cams).has_value());
        ASSERT_TRUE(cam_json->rolling_shutter().has_value());
#endif
    }

    TEST(CrossRepoContracts, LasPriorAndPhotometricSidecarFromSceneBundle) {
        ScopedTempDir root("sidecars");

        geosun::splat::io::SceneBundle bundle;
        bundle.flags = geosun::splat::io::SceneBundle::kFlagHasSsiDepth |
                       geosun::splat::io::SceneBundle::kFlagHasRayDistance |
                       geosun::splat::io::SceneBundle::kFlagHasNormalsCameraOpenCV |
                       geosun::splat::io::SceneBundle::kFlagHasMetricDepthRanges |
                       geosun::splat::io::SceneBundle::kFlagHasBlurWeights;
        bundle.registered_images = 1;
        bundle.selected_images = 1;

        geosun::splat::io::SceneBundle::ImageRecord rec;
        rec.name = R"(L\0001.JPG)";
        rec.camera_id = 1;
        rec.image_id = 1;
        rec.blur_weight = 0.42f;
        rec.depth_min_m = 1.5f;
        rec.depth_max_m = 25.0f;
        bundle.images.push_back(rec);

        ASSERT_TRUE(geosun::splat::io::write_scene_bundle(root.path / "scene.dat", bundle).has_value());

        const auto prior = geosun::splat::training::read_las_prior_sidecar(root.path);
        ASSERT_TRUE(prior.has_value());
        EXPECT_TRUE(prior->ssi_depth);
        EXPECT_TRUE(prior->ray_distance);
        EXPECT_TRUE(prior->normals_camera_opencv);
        EXPECT_TRUE(prior->metric_aligned);
        const auto range_it = prior->metric_depth_ranges.find("L/0001.JPG");
        ASSERT_NE(range_it, prior->metric_depth_ranges.end());
        EXPECT_FLOAT_EQ(range_it->second.min_distance_m, 1.5f);
        EXPECT_FLOAT_EQ(range_it->second.max_distance_m, 25.0f);

        auto cam = make_test_camera("L/0001.JPG", 7, 1);
        geosun::splat::training::PhotometricWeightsSidecar weights;
        weights.load(root.path, {cam});
        EXPECT_TRUE(weights.has_weights());
        EXPECT_EQ(weights.count(), 1u);
        const auto w = weights.weight_for_camera(7);
        ASSERT_TRUE(w.has_value());
        EXPECT_FLOAT_EQ(*w, 0.42f);
    }

    TEST(CrossRepoContracts, ScenePolicyAdaptiveVramAndUnifiedScaling) {
        using namespace geosun::splat::core::param;

        // 1. 8 GiB VRAM + 1200 images + 10M geom points -> max_cap == 12100000 (with 8-bit non-Means Adam), iterations == 48000 (scaled schedule).
        {
            TrainingParameters params;
            params.optimization = OptimizationParameters::mrnf_defaults();
            params.optimization.use_depth_loss = true;
            params.optimization.use_normal_loss = true;

            geosun::splat::io::SceneBundle bundle;
            bundle.flags = geosun::splat::io::SceneBundle::kFlagHasSupervision;
            bundle.registered_images = 1200;
            bundle.geom_point_count = 10000000;

            geosun::splat::io::ScenePolicyOptions opts;
            opts.vram_gb_override = 8.0;
            ASSERT_TRUE(geosun::splat::io::apply_scene_bundle_policy(params, bundle, opts).has_value());
            EXPECT_EQ(params.optimization.max_cap, 12100000);
            EXPECT_EQ(geosun::splat::io::compute_single_gpu_max_cap(8.0), 12100000ULL);
            EXPECT_EQ(geosun::splat::io::compute_single_gpu_max_cap(12.0), 20900000ULL);
            EXPECT_EQ(geosun::splat::io::compute_single_gpu_max_cap(16.0), 29700000ULL);
            EXPECT_EQ(geosun::splat::io::compute_single_gpu_max_cap(24.0), 47300000ULL);
            EXPECT_EQ(geosun::splat::io::compute_single_gpu_max_cap(32.0), 64000000ULL);
            EXPECT_EQ(geosun::splat::io::compute_single_gpu_max_cap(48.0), 64000000ULL);
            EXPECT_EQ(params.optimization.iterations, 48000u);
            EXPECT_GT(params.optimization.stop_refine, 25000u);
            EXPECT_FALSE(params.optimization.eval_steps.empty());
            EXPECT_EQ(params.optimization.eval_steps.back(), 48000u);
            EXPECT_TRUE(params.optimization.use_depth_loss);
            EXPECT_TRUE(params.optimization.use_normal_loss);
            // Refinement waits until at least 1 camera epoch past exposure_correction_grid_start_iter (capped at 8%).
            EXPECT_EQ(params.optimization.start_refine,
                      static_cast<size_t>(params.optimization.exposure_correction_grid_start_iter) + 1200u);
            // SB unlock waits at least 3 camera epochs past exposure_correction_grid_start_iter (capped at 30%).
            EXPECT_EQ(params.optimization.sb_start_iter,
                      params.optimization.exposure_correction_grid_start_iter + 3 * 1200);
            EXPECT_FLOAT_EQ(params.optimization.gut_vis_opacity_entropy_reg, 0.9f);
        }

        // 1b. Explicit sb_start_iter and start_refine overrides are preserved verbatim by scene_policy.
        {
            TrainingParameters params;
            params.optimization = OptimizationParameters::mrnf_defaults();
            params.optimization.sb_start_iter = 450;
            params.optimization.start_refine = 100;
            params.overrides.optimization_json = R"({"sb_start_iter": 450, "start_refine": 100})";

            geosun::splat::io::SceneBundle bundle;
            bundle.flags = geosun::splat::io::SceneBundle::kFlagHasSupervision;
            bundle.registered_images = 1200;
            bundle.geom_point_count = 10000000;

            geosun::splat::io::ScenePolicyOptions opts;
            opts.vram_gb_override = 8.0;
            ASSERT_TRUE(geosun::splat::io::apply_scene_bundle_policy(params, bundle, opts).has_value());
            // Policy skips bumping sb_start_iter and start_refine; explicit overlay restores both.
            EXPECT_LT(params.optimization.sb_start_iter,
                      params.optimization.exposure_correction_grid_start_iter + 3 * 1200);
            EXPECT_LT(params.optimization.start_refine,
                      static_cast<size_t>(params.optimization.exposure_correction_grid_start_iter) + 1200u);
            geosun::splat::core::param::apply_explicit_training_overrides(params, params.overrides);
            EXPECT_EQ(params.optimization.sb_start_iter, 450);
            EXPECT_EQ(params.optimization.start_refine, 100u);
        }

        // 1c. start_refine policy bump is clamped by stop_refine so stop_refine=0 / small stop_refine stays valid.
        for (const size_t stop_val : {size_t{0}, size_t{500}}) {
            TrainingParameters params;
            params.optimization = OptimizationParameters::mrnf_defaults();
            params.optimization.stop_refine = stop_val;
            params.overrides.optimization_json =
                std::format(R"({{"stop_refine": {}, "grow_until_iter": {}}})", stop_val, stop_val);

            geosun::splat::io::SceneBundle bundle;
            bundle.flags = geosun::splat::io::SceneBundle::kFlagHasSupervision;
            bundle.registered_images = 1200;
            bundle.geom_point_count = 10000000;

            geosun::splat::io::ScenePolicyOptions opts;
            opts.vram_gb_override = 8.0;
            ASSERT_TRUE(geosun::splat::io::apply_scene_bundle_policy(params, bundle, opts).has_value());
            EXPECT_LE(params.optimization.start_refine, params.optimization.stop_refine);
            EXPECT_TRUE(params.optimization.validate().empty()) << params.optimization.validate();
        }

        // 1d. Large camera counts (>= 8% of iterations) cap grid_start at 5% so BilateralGrid keeps
        //     a positive warmup window before start_refine (capped at 8%).
        {
            TrainingParameters params;
            params.optimization = OptimizationParameters::mrnf_defaults();
            params.optimization.iterations = 40000;
            params.overrides.optimization_json = R"({"iterations": 40000})";

            geosun::splat::io::SceneBundle bundle;
            bundle.flags = geosun::splat::io::SceneBundle::kFlagHasSupervision;
            bundle.registered_images = 6000;
            bundle.geom_point_count = 10000000;

            geosun::splat::io::ScenePolicyOptions opts;
            opts.vram_gb_override = 24.0;
            ASSERT_TRUE(geosun::splat::io::apply_scene_bundle_policy(params, bundle, opts).has_value());
            EXPECT_EQ(params.optimization.exposure_correction_grid_start_iter, 2000);
            EXPECT_EQ(params.optimization.start_refine, 3200u);
            EXPECT_LT(static_cast<size_t>(params.optimization.exposure_correction_grid_start_iter),
                      params.optimization.start_refine);
        }

        // 2. 24 GiB VRAM + 296 images + 800k geom points -> iterations == 21000, max_cap == 2400000.
        {
            TrainingParameters params;
            params.optimization = OptimizationParameters::mrnf_defaults();
            geosun::splat::io::SceneBundle bundle;
            bundle.flags = 0; // No supervision flag -> disables auto depth/normal loss
            bundle.registered_images = 296;
            bundle.geom_point_count = 800000;

            geosun::splat::io::ScenePolicyOptions opts;
            opts.vram_gb_override = 24.0;
            ASSERT_TRUE(geosun::splat::io::apply_scene_bundle_policy(params, bundle, opts).has_value());
            EXPECT_EQ(params.optimization.iterations, 21000u);
            EXPECT_EQ(params.optimization.max_cap, 2400000);
            EXPECT_FALSE(params.optimization.use_depth_loss);
            EXPECT_FALSE(params.optimization.use_normal_loss);

            // Holdout eval (test_every = 8) -> train_images = 259 -> iterations == 20000.
            TrainingParameters eval_params;
            eval_params.optimization = OptimizationParameters::mrnf_defaults();
            eval_params.optimization.enable_eval = true;
            eval_params.dataset.test_every = 8;
            ASSERT_TRUE(geosun::splat::io::apply_scene_bundle_policy(eval_params, bundle, opts).has_value());
            EXPECT_EQ(eval_params.optimization.iterations, 20000u);
        }

        // 3. Explicit --iter override scales stop_refine / eval_steps via scaled_to_iterations.
        {
            TrainingParameters params;
            params.optimization = OptimizationParameters::mrnf_defaults();
            geosun::splat::io::SceneBundle bundle;
            bundle.registered_images = 550;
            bundle.geom_point_count = 2000000;

            geosun::splat::io::ScenePolicyOptions opts;
            opts.explicit_iterations = 10000;
            opts.vram_gb_override = 24.0;
            ASSERT_TRUE(geosun::splat::io::apply_scene_bundle_policy(params, bundle, opts).has_value());
            EXPECT_EQ(params.optimization.iterations, 10000u);
            EXPECT_LT(params.optimization.stop_refine, 10000u);
            EXPECT_EQ(params.optimization.eval_steps.back(), 10000u);
        }

        // 4. Adaptive near-fine PLY (init_point_count > coarse 5cm geom_point_count, e.g. indoor hall):
        //    cap_geom uses max(3.0 * geom_point_count, 2.0 * init_point_count) so dense near-field seeds
        //    are not truncated at 0.75 * max_cap under normal view budgets while balancing runtime speed and output size.
        {
            TrainingParameters params;
            params.optimization = OptimizationParameters::mrnf_defaults();
            geosun::splat::io::SceneBundle bundle;
            bundle.flags = geosun::splat::io::SceneBundle::kFlagHasSupervision |
                           geosun::splat::io::SceneBundle::kFlagHasMasks;
            bundle.registered_images = 588;
            bundle.geom_point_count = 875869;
            bundle.init_point_count = 1970685;

            geosun::splat::io::ScenePolicyOptions opts;
            opts.vram_gb_override = 16.0;
            ASSERT_TRUE(geosun::splat::io::apply_scene_bundle_policy(params, bundle, opts).has_value());
            // max(3.0 * 875,869 = 2,627,607, 2.0 * 1,970,685 = 3,941,370) -> rounded to 3,900,000.
            EXPECT_EQ(params.optimization.max_cap, 3900000);
            EXPECT_GT(0.75 * static_cast<double>(params.optimization.max_cap),
                      static_cast<double>(bundle.init_point_count));
        }

        // 5. Large outdoor bundle (coarse geom_point_count > capped init_point_count):
        //    3.0 * geom_point_count continues to govern capacity unchanged.
        {
            TrainingParameters params;
            params.optimization = OptimizationParameters::mrnf_defaults();
            geosun::splat::io::SceneBundle bundle;
            bundle.flags = geosun::splat::io::SceneBundle::kFlagHasSupervision |
                           geosun::splat::io::SceneBundle::kFlagHasMasks;
            bundle.registered_images = 1500;
            bundle.geom_point_count = 4000000;
            bundle.init_point_count = 2000000;

            geosun::splat::io::ScenePolicyOptions opts;
            opts.vram_gb_override = 16.0;
            ASSERT_TRUE(geosun::splat::io::apply_scene_bundle_policy(params, bundle, opts).has_value());
            EXPECT_EQ(params.optimization.max_cap, 12000000);
        }
    }

    TEST(CrossRepoContracts, SceneBundleCacheAvoidsRedundantReads) {
        geosun::splat::io::clear_scene_bundle_cache();
        ScopedTempDir root("bundle_cache");
        const fs::path bundle_path = root.path / "scene.dat";

        geosun::splat::io::SceneBundle b1;
        b1.geom_point_count = 500000;
        b1.registered_images = 1;
        geosun::splat::io::SceneBundle::ImageRecord r1;
        r1.name = "L/0001.JPG";
        r1.camera_id = 1;
        r1.image_id = 1;
        b1.images.push_back(r1);
        ASSERT_TRUE(geosun::splat::io::write_scene_bundle(bundle_path, b1).has_value());

        const auto first = geosun::splat::io::read_scene_bundle_cached(bundle_path);
        ASSERT_TRUE(first.has_value()) << first.error();
        const auto second = geosun::splat::io::read_scene_bundle_cached(bundle_path);
        ASSERT_TRUE(second.has_value()) << second.error();
        EXPECT_EQ(first->get(), second->get());

        // Rewrite with different size/content; cache must invalidate automatically.
        b1.geom_point_count = 900000;
        geosun::splat::io::SceneBundle::ImageRecord r2;
        r2.name = "R/0002.JPG";
        r2.camera_id = 2;
        r2.image_id = 2;
        b1.images.push_back(r2);
        ASSERT_TRUE(geosun::splat::io::write_scene_bundle(bundle_path, b1).has_value());

        const auto third = geosun::splat::io::read_scene_bundle_cached(bundle_path);
        ASSERT_TRUE(third.has_value()) << third.error();
        EXPECT_NE(first->get(), third->get());
        EXPECT_EQ((*third)->geom_point_count, 900000u);
        EXPECT_EQ((*third)->images.size(), 2u);

        geosun::splat::io::clear_scene_bundle_cache();
        const auto fourth = geosun::splat::io::read_scene_bundle_cached(bundle_path);
        ASSERT_TRUE(fourth.has_value()) << fourth.error();
        EXPECT_NE(third->get(), fourth->get());
    }

    TEST(CrossRepoContracts, SupervisionMapGsdGsnCodecDiscoveryAndLoaderParity) {
        using namespace geosun::splat::core;
        ScopedTempDir root("gsup");

        // Non-multiple-of-64 dimensions to exercise partial trailing bitmap words.
        constexpr uint32_t kWidth = 137;
        constexpr uint32_t kHeight = 89;
        constexpr size_t kPixels = static_cast<size_t>(kWidth) * kHeight;

        // 1. Build realistic sparse 16-bit depth + Oct16 normal fixtures.
        std::vector<uint16_t> depth_src(kPixels, 0u);
        std::vector<uint8_t> normal_oct16_hw2(kPixels * 2u, kNormalOct16Invalid);
        std::vector<std::array<float, 3>> normal_ref_unit(kPixels, {0.0f, 0.0f, 0.0f});

        for (uint32_t y = 0; y < kHeight; ++y) {
            for (uint32_t x = 0; x < kWidth; ++x) {
                const size_t i = static_cast<size_t>(y) * kWidth + x;
                if ((x + y * 3u) % 5u == 0u) {
                    depth_src[i] = static_cast<uint16_t>(1311u + ((i * 73u) % (65535u - 1311u + 1u)));
                }
                if (i == 0) {
                    depth_src[i] = 1311u;
                } else if (i == 1) {
                    depth_src[i] = 65535u;
                } else if (i == 2) {
                    depth_src[i] = 0u;
                }

                if ((x % 7u) != 0u || (y % 5u) != 0u) {
                    // Mix front-facing (nz <= 0) and grazing/back-facing (nz > 0) unit normals.
                    const float fx = (static_cast<float>(x) / static_cast<float>(kWidth - 1)) * 2.0f - 1.0f;
                    const float fy = (static_cast<float>(y) / static_cast<float>(kHeight - 1)) * 2.0f - 1.0f;
                    const float fz = ((x + y) % 19u == 0u) ? 0.35f : -0.85f;
                    const float inv = 1.0f / std::sqrt(fx * fx + fy * fy + fz * fz);
                    uint8_t u8 = kNormalOct16Invalid;
                    uint8_t v8 = kNormalOct16Invalid;
                    encode_normal_oct16(fx * inv, fy * inv, fz * inv, u8, v8);
                    normal_oct16_hw2[i * 2u + 0u] = u8;
                    normal_oct16_hw2[i * 2u + 1u] = v8;
                    decode_normal_oct16(u8, v8, normal_ref_unit[i][0], normal_ref_unit[i][1], normal_ref_unit[i][2]);
                    // Verify angular error against original unit normal is well within Oct16 bound (< 1.1 deg).
                    const float dot = std::clamp(
                        fx * inv * normal_ref_unit[i][0] + fy * inv * normal_ref_unit[i][1] +
                            fz * inv * normal_ref_unit[i][2],
                        -1.0f, 1.0f);
                    EXPECT_LT(std::acos(dot) * 57.2957795f, 1.1f);
                }
            }
        }
        // Verify exact front center (0, 0, -1) -> (127, 127) -> (0, 0, -1).
        {
            uint8_t cu = 0;
            uint8_t cv = 0;
            encode_normal_oct16(0.0f, 0.0f, -1.0f, cu, cv);
            EXPECT_EQ(cu, 127u);
            EXPECT_EQ(cv, 127u);
            float dx = 0.0f, dy = 0.0f, dz = 0.0f;
            decode_normal_oct16(cu, cv, dx, dy, dz);
            EXPECT_NEAR(dx, 0.0f, 1e-6f);
            EXPECT_NEAR(dy, 0.0f, 1e-6f);
            EXPECT_NEAR(dz, -1.0f, 1e-6f);

            // Non-finite and zero vectors must encode to invalid sentinel (255, 255) without UB.
            const float qnan = std::numeric_limits<float>::quiet_NaN();
            const float inf = std::numeric_limits<float>::infinity();
            for (const auto& bad : std::array<std::array<float, 3>, 3>{
                     {{0.0f, 0.0f, 0.0f}, {qnan, 0.0f, -1.0f}, {inf, 0.0f, 0.0f}}}) {
                uint8_t bu = 0, bv = 0;
                encode_normal_oct16(bad[0], bad[1], bad[2], bu, bv);
                EXPECT_EQ(bu, kNormalOct16Invalid);
                EXPECT_EQ(bv, kNormalOct16Invalid);
            }
        }

        std::vector<uint8_t> gsd_bytes;
        std::vector<uint8_t> gsn_bytes;
        std::string err;
        ASSERT_TRUE(encode_supervision_depth_gsd(depth_src.data(), kWidth, kHeight, gsd_bytes, err)) << err;
        ASSERT_TRUE(encode_supervision_normal_gsn(normal_oct16_hw2.data(), kWidth, kHeight, gsn_bytes, err)) << err;
        EXPECT_TRUE(is_supervision_map(gsd_bytes));
        EXPECT_TRUE(is_supervision_map(gsn_bytes));

        // Write into real GeosunPre naming: images/L/0001.JPG, depths/L/0001.JPG.gsd, normals/L/0001.JPG.gsn
        const fs::path img_path = root.path / "images" / "L" / "0001.JPG";
        const fs::path depth_path = root.path / "depths" / "L" / "0001.JPG.gsd";
        const fs::path normal_path = root.path / "normals" / "L" / "0001.JPG.gsn";
        std::error_code ec;
        native_fs::create_directories(img_path.parent_path(), ec);
        native_fs::create_directories(depth_path.parent_path(), ec);
        native_fs::create_directories(normal_path.parent_path(), ec);

        // Create a valid RGB JPEG for PipelinedImageLoader primary image pairing.
        std::vector<uint8_t> rgb(kPixels * 3u, 128u);
        ASSERT_TRUE(image_codecs::write_jpeg(img_path, rgb.data(), static_cast<int>(kWidth),
                                             static_cast<int>(kHeight), 3, 95, std::nullopt, err))
            << err;
        {
            std::ofstream f(native_fs::native_path(depth_path), std::ios::binary);
            f.write(reinterpret_cast<const char*>(gsd_bytes.data()), static_cast<std::streamsize>(gsd_bytes.size()));
            ASSERT_TRUE(f.good());
        }
        {
            std::ofstream f(native_fs::native_path(normal_path), std::ios::binary);
            f.write(reinterpret_cast<const char*>(gsn_bytes.data()), static_cast<std::streamsize>(gsn_bytes.size()));
            ASSERT_TRUE(f.good());
        }

        // 2. Discovery (.gsd / .gsn in ordinary and delivery .gs/c1 & .gs/c2 layouts),
        //    detect_dataset_info counts, and supervision.json depth_format recognition.
        {
            geosun::splat::io::DepthDirCache depth_cache(root.path);
            geosun::splat::io::NormalDirCache normal_cache(root.path);
            EXPECT_EQ(depth_cache.find("L/0001.JPG"), depth_path);
            EXPECT_EQ(normal_cache.find("L/0001.JPG"), normal_path);

            const auto ds_info = geosun::splat::io::detect_dataset_info(root.path);
            EXPECT_TRUE(ds_info.has_depths);
            EXPECT_EQ(ds_info.depth_count, 1);
            EXPECT_TRUE(ds_info.has_normals);
            EXPECT_EQ(ds_info.normal_count, 1);

            ScopedTempDir deliv_root("gsup_delivery_layout");
            const fs::path c1_path = deliv_root.path / ".gs" / "c1" / "L" / "0001.JPG.gsd";
            const fs::path c2_path = deliv_root.path / ".gs" / "c2" / "L" / "0001.JPG.gsn";
            native_fs::create_directories(c1_path.parent_path(), ec);
            native_fs::create_directories(c2_path.parent_path(), ec);
            {
                std::ofstream f(native_fs::native_path(c1_path), std::ios::binary);
                f.write(reinterpret_cast<const char*>(gsd_bytes.data()), static_cast<std::streamsize>(gsd_bytes.size()));
            }
            {
                std::ofstream f(native_fs::native_path(c2_path), std::ios::binary);
                f.write(reinterpret_cast<const char*>(gsn_bytes.data()), static_cast<std::streamsize>(gsn_bytes.size()));
            }
            geosun::splat::io::DepthDirCache deliv_d(deliv_root.path);
            geosun::splat::io::NormalDirCache deliv_n(deliv_root.path);
            EXPECT_EQ(deliv_d.find("L/0001.JPG"), c1_path);
            EXPECT_EQ(deliv_n.find("L/0001.JPG"), c2_path);
            const auto deliv_info = geosun::splat::io::detect_dataset_info(deliv_root.path);
            EXPECT_TRUE(deliv_info.has_depths);
            EXPECT_EQ(deliv_info.depth_count, 1);
            EXPECT_TRUE(deliv_info.has_normals);
            EXPECT_EQ(deliv_info.normal_count, 1);

#ifndef GSPLAT_DELIVERY_MODE
            std::ofstream sup_f(native_fs::native_path(root.path / "supervision.json"));
            sup_f << R"({
                "depth_format": "gsd_u16_zstd_v1",
                "depth_type": "ray_distance",
                "normal_frame": "opencv_camera",
                "depth_alignment": "las_verified_sparse_v1",
                "depth_encoding": "linear_[min_d,max_d]_to_[0.02,1.0]*65535",
                "images": [{"name": "L/0001.JPG", "monocular": {"min_distance_m": 1.2, "max_distance_m": 18.5}}]
            })";
            sup_f.close();
            const auto sidecar = geosun::splat::training::read_las_prior_sidecar(root.path);
            ASSERT_TRUE(sidecar.has_value());
            EXPECT_TRUE(sidecar->ssi_depth);
            EXPECT_TRUE(sidecar->ray_distance);
            EXPECT_TRUE(sidecar->normals_camera_opencv);
            EXPECT_TRUE(sidecar->metric_aligned);
#endif
        }

        // 3. image_codecs + image_io probe/decode/quantization_step/sample_normal_prior_pixels.
        {
            std::string probe_err;
            EXPECT_TRUE(probe_image_header_bounded(depth_path, probe_err)) << probe_err;
            EXPECT_TRUE(probe_image_header_bounded(normal_path, probe_err)) << probe_err;
            EXPECT_FLOAT_EQ(image_quantization_step(depth_path), 1.0f / 65535.0f);

            image_codecs::Probe dp{};
            ASSERT_TRUE(image_codecs::probe(depth_path, dp, probe_err)) << probe_err;
            EXPECT_EQ(dp.width, static_cast<int>(kWidth));
            EXPECT_EQ(dp.height, static_cast<int>(kHeight));
            EXPECT_EQ(dp.channels, 1);
            EXPECT_EQ(dp.sample_type, image_codecs::SampleType::UInt16);

            image_codecs::Probe np{};
            ASSERT_TRUE(image_codecs::probe(normal_path, np, probe_err)) << probe_err;
            EXPECT_EQ(np.width, static_cast<int>(kWidth));
            EXPECT_EQ(np.height, static_cast<int>(kHeight));
            EXPECT_EQ(np.channels, 3);
            EXPECT_EQ(np.sample_type, image_codecs::SampleType::Float32);

            auto [d_f32, dw, dh] = load_image_gray_high_bitdepth(depth_path);
            ASSERT_NE(d_f32, nullptr);
            ASSERT_EQ(dw, static_cast<int>(kWidth));
            ASSERT_EQ(dh, static_cast<int>(kHeight));
            for (size_t i = 0; i < kPixels; ++i) {
                const uint16_t rec = static_cast<uint16_t>(std::llround(std::clamp(d_f32[i], 0.0f, 1.0f) * 65535.0f));
                ASSERT_EQ(rec, depth_src[i]) << "Depth mismatch at pixel " << i;
            }
            free_image_float(d_f32);

            auto [n_f32, nw, nh] = load_image_rgb_high_bitdepth(normal_path);
            ASSERT_NE(n_f32, nullptr);
            ASSERT_EQ(nw, static_cast<int>(kWidth));
            ASSERT_EQ(nh, static_cast<int>(kHeight));
            for (size_t i = 0; i < kPixels; ++i) {
                const bool valid = normal_oct16_hw2[i * 2u] <= kNormalOct16MaxValid;
                if (!valid) {
                    EXPECT_FLOAT_EQ(n_f32[i * 3u + 0u], 0.0f);
                    EXPECT_FLOAT_EQ(n_f32[i * 3u + 1u], 0.0f);
                    EXPECT_FLOAT_EQ(n_f32[i * 3u + 2u], 0.0f);
                } else {
                    EXPECT_NEAR(n_f32[i * 3u + 0u], normal_ref_unit[i][0] * 0.5f + 0.5f, 1e-5f);
                    EXPECT_NEAR(n_f32[i * 3u + 1u], normal_ref_unit[i][1] * 0.5f + 0.5f, 1e-5f);
                    EXPECT_NEAR(n_f32[i * 3u + 2u], normal_ref_unit[i][2] * 0.5f + 0.5f, 1e-5f);
                }
            }
            free_image_float(n_f32);

            const auto samples = sample_normal_prior_pixels(normal_path, 256);
            EXPECT_FALSE(samples.empty());
        }

        // 4. Corruption detection (bitflip in Zstd payload, truncation, bad magic).
        {
            SupervisionMapHeader hdr{};
            std::vector<uint16_t> out_d;
            std::string bad_err;

            auto flipped = gsd_bytes;
            flipped.back() ^= 0x55u;
            EXPECT_FALSE(decode_supervision_depth_u16(flipped.data(), flipped.size(), out_d, hdr, bad_err));

            EXPECT_FALSE(decode_supervision_depth_u16(gsd_bytes.data(), gsd_bytes.size() - 3u, out_d, hdr, bad_err));

            auto bad_magic = gsd_bytes;
            bad_magic[0] = 'X';
            EXPECT_FALSE(decode_supervision_depth_u16(bad_magic.data(), bad_magic.size(), out_d, hdr, bad_err));
        }

        // 5. PipelinedImageLoader cold-miss + hot-cache hit parity (both compressed GSD/GSN cache
        //    with raw_cache_memory_ratio = 0.0f and raw cache with raw_cache_memory_ratio = 0.25f).
        for (const float raw_ratio : {0.0f, 0.25f}) {
            geosun::splat::io::PipelinedLoaderConfig cfg;
            cfg.io_threads = 1;
            cfg.cold_process_threads = 1;
            cfg.raw_cache_memory_ratio = raw_ratio;
            cfg.use_gpu_jpeg_decode = true;
            cfg.depth_policy = geosun::splat::io::SidecarPolicy::Required;
            cfg.normal_policy = geosun::splat::io::SidecarPolicy::Required;
            geosun::splat::io::PipelinedImageLoader loader(cfg);

            // Passes 0-1: identity (cold + hot); Passes 2-3: flip_yz (cold + hot);
            // Passes 4-5: world_to_camera 90-deg Z rotation (cold + hot);
            // Passes 6-7: resized priors own_size=false 64x48 (cold + hot).
            constexpr std::array<float, 9> kRotZ90{0.0f, -1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
            for (size_t pass = 0; pass < 8; ++pass) {
                const bool flip = (pass == 2 || pass == 3);
                const bool use_w2c = (pass == 4 || pass == 5);
                const bool resized = (pass == 6 || pass == 7);
                geosun::splat::io::ImageRequest req;
                req.sequence_id = pass + 1u;
                req.path = img_path;
                req.depth_path = depth_path;
                req.normal_path = normal_path;
                req.depth_own_size = !resized;
                req.normal_own_size = !resized;
                if (resized) {
                    req.aux_target_width = 64;
                    req.aux_target_height = 48;
                }
                req.normal_flip_yz = flip;
                req.normal_transform_world_to_camera = use_w2c;
                if (use_w2c) {
                    req.normal_world_to_camera = kRotZ90;
                }
                loader.prefetch({req});

                auto ready = loader.get();
                if (ready.depth_ready_event) {
                    ASSERT_EQ(cudaEventSynchronize(ready.depth_ready_event), cudaSuccess);
                    cudaEventDestroy(ready.depth_ready_event);
                }
                if (ready.normal_ready_event) {
                    ASSERT_EQ(cudaEventSynchronize(ready.normal_ready_event), cudaSuccess);
                    cudaEventDestroy(ready.normal_ready_event);
                }
                ASSERT_TRUE(ready.depth.has_value());
                ASSERT_TRUE(ready.normal.has_value());
                if (resized) {
                    ASSERT_EQ(ready.depth->shape(), TensorShape({size_t{48}, size_t{64}}));
                    ASSERT_EQ(ready.normal->shape(), TensorShape({size_t{3}, size_t{48}, size_t{64}}));
                    continue;
                }
                ASSERT_EQ(ready.depth->shape(), TensorShape({size_t(kHeight), size_t(kWidth)}));
                ASSERT_EQ(ready.normal->shape(), TensorShape({size_t{3}, size_t(kHeight), size_t(kWidth)}));

                const auto d_cpu = ready.depth->cpu().contiguous();
                const float* dp = d_cpu.ptr<float>();
                for (size_t i = 0; i < kPixels; ++i) {
                    const uint16_t rec = static_cast<uint16_t>(std::llround(std::clamp(dp[i], 0.0f, 1.0f) * 65535.0f));
                    ASSERT_EQ(rec, depth_src[i]) << "Loader depth mismatch raw_ratio=" << raw_ratio << " pass=" << pass;
                }

                const auto n_cpu = ready.normal->cpu().contiguous();
                const float* np = n_cpu.ptr<float>();
                const float yz_sign = flip ? -1.0f : 1.0f;
                for (size_t i = 0; i < kPixels; ++i) {
                    float ex = normal_ref_unit[i][0];
                    float ey = normal_ref_unit[i][1] * yz_sign;
                    float ez = normal_ref_unit[i][2] * yz_sign;
                    if (use_w2c) {
                        const float rx = -ey;
                        const float ry = ex;
                        ex = rx;
                        ey = ry;
                    }
                    EXPECT_NEAR(np[i], ex, 1e-4f);
                    EXPECT_NEAR(np[kPixels + i], ey, 1e-4f);
                    EXPECT_NEAR(np[2u * kPixels + i], ez, 1e-4f);
                }
            }
            EXPECT_GE(loader.get_stats().hot_path_hits, 8u);
            loader.shutdown();
        }

        // 5b. All-zero depth & all-invalid normal (valid_pixels == 0) + CPU-only (use_gpu_jpeg_decode = false).
        {
            const std::vector<uint16_t> empty_depth(kPixels, 0u);
            const std::vector<uint8_t> empty_normal(kPixels * 2u, kNormalOct16Invalid);
            std::vector<uint8_t> empty_gsd, empty_gsn;
            ASSERT_TRUE(encode_supervision_depth_gsd(empty_depth.data(), kWidth, kHeight, empty_gsd, err)) << err;
            ASSERT_TRUE(encode_supervision_normal_gsn(empty_normal.data(), kWidth, kHeight, empty_gsn, err)) << err;
            const fs::path empty_d_path = root.path / "depths" / "L" / "0002.JPG.gsd";
            const fs::path empty_n_path = root.path / "normals" / "L" / "0002.JPG.gsn";
            {
                std::ofstream f(native_fs::native_path(empty_d_path), std::ios::binary);
                f.write(reinterpret_cast<const char*>(empty_gsd.data()), static_cast<std::streamsize>(empty_gsd.size()));
            }
            {
                std::ofstream f(native_fs::native_path(empty_n_path), std::ios::binary);
                f.write(reinterpret_cast<const char*>(empty_gsn.data()), static_cast<std::streamsize>(empty_gsn.size()));
            }
            geosun::splat::io::PipelinedLoaderConfig cpu_cfg;
            cpu_cfg.io_threads = 1;
            cpu_cfg.cold_process_threads = 1;
            cpu_cfg.use_gpu_jpeg_decode = false;
            cpu_cfg.depth_policy = geosun::splat::io::SidecarPolicy::Required;
            cpu_cfg.normal_policy = geosun::splat::io::SidecarPolicy::Required;
            geosun::splat::io::PipelinedImageLoader cpu_loader(cpu_cfg);
            geosun::splat::io::ImageRequest req;
            req.sequence_id = 1u;
            req.path = img_path;
            req.depth_path = empty_d_path;
            req.normal_path = empty_n_path;
            req.depth_own_size = true;
            req.normal_own_size = true;
            cpu_loader.prefetch({req});
            auto ready = cpu_loader.get();
            if (ready.depth_ready_event) {
                ASSERT_EQ(cudaEventSynchronize(ready.depth_ready_event), cudaSuccess);
                cudaEventDestroy(ready.depth_ready_event);
            }
            if (ready.normal_ready_event) {
                ASSERT_EQ(cudaEventSynchronize(ready.normal_ready_event), cudaSuccess);
                cudaEventDestroy(ready.normal_ready_event);
            }
            ASSERT_TRUE(ready.depth.has_value());
            ASSERT_TRUE(ready.normal.has_value());
            const auto d_cpu = ready.depth->cpu().contiguous();
            const auto n_cpu = ready.normal->cpu().contiguous();
            for (size_t i = 0; i < kPixels; ++i) {
                EXPECT_FLOAT_EQ(d_cpu.ptr<float>()[i], 0.0f);
                EXPECT_FLOAT_EQ(n_cpu.ptr<float>()[i], 0.0f);
                EXPECT_FLOAT_EQ(n_cpu.ptr<float>()[kPixels + i], 0.0f);
                EXPECT_FLOAT_EQ(n_cpu.ptr<float>()[2u * kPixels + i], 0.0f);
            }
            cpu_loader.shutdown();
        }

        // 6. Camera direct load_and_get_depth / load_and_get_normal on .gsd / .gsn (even with srgb=true).
        {
            Camera cam(
                Tensor::eye(3, Device::CPU),
                Tensor::zeros({3}, Device::CPU),
                100.0f, 100.0f, 50.0f, 50.0f,
                Tensor{}, Tensor{},
                CameraModelType::PINHOLE,
                "L/0001.JPG",
                img_path,
                fs::path{},
                static_cast<int>(kWidth), static_cast<int>(kHeight),
                0, 1,
                depth_path,
                normal_path);
            EXPECT_FLOAT_EQ(cam.depth_prior_quantization_step(), 1.0f / 65535.0f);
            const Tensor cam_d = cam.load_and_get_depth(1, 0);
            ASSERT_TRUE(cam_d.is_valid());
            EXPECT_EQ(cam_d.shape(), TensorShape({size_t(kHeight), size_t(kWidth)}));
            Camera::NormalPriorDecode dec_srgb{};
            dec_srgb.srgb = true; // .gsn is already linear; Camera must skip sRGB inverse transform.
            const Tensor cam_n = cam.load_and_get_normal(1, 0, dec_srgb);
            ASSERT_TRUE(cam_n.is_valid());
            EXPECT_EQ(cam_n.shape(), TensorShape({size_t{3}, size_t(kHeight), size_t(kWidth)}));
            const auto cam_n_cpu = cam_n.cpu().contiguous();
            const float* cnp = cam_n_cpu.ptr<float>();
            for (size_t i = 0; i < kPixels; ++i) {
                EXPECT_NEAR(cnp[i], normal_ref_unit[i][0], 1e-4f);
                EXPECT_NEAR(cnp[kPixels + i], normal_ref_unit[i][1], 1e-4f);
                EXPECT_NEAR(cnp[2u * kPixels + i], normal_ref_unit[i][2], 1e-4f);
            }
        }
    }

    TEST(CrossRepoContracts, GsmkMaskCodecRoundTripAndValidation) {
        using namespace geosun::splat::core;
        ScopedTempDir root("gsmk_codec");

        constexpr uint32_t kW = 19u;
        constexpr uint32_t kH = 13u;
        constexpr size_t kN = static_cast<size_t>(kW) * static_cast<size_t>(kH);
        std::vector<uint8_t> src(kN, 255u);
        for (size_t i = 0; i < kN; ++i) {
            if (i < 37u) {
                src[i] = 0u;
            } else if (i < 91u) {
                src[i] = 128u;
            } else if (i < 150u) {
                src[i] = 192u;
            } else if (i < 190u) {
                constexpr uint8_t kCycle[4] = {0u, 128u, 192u, 255u};
                src[i] = kCycle[i & 3u];
            }
        }

        std::vector<uint8_t> encoded;
        std::string err;
        ASSERT_TRUE(encode_gsmk_mask_u8(src.data(), kW, kH, encoded, err)) << err;
        ASSERT_GE(encoded.size(), kGsmkHeaderBytes);
        EXPECT_TRUE(is_gsmk_mask(encoded));
        EXPECT_EQ(std::memcmp(encoded.data(), "GSMK\0\0\0\1", 8), 0);

        GsmkHeader parsed{};
        ASSERT_TRUE(parse_gsmk_header(encoded.data(), encoded.size(), parsed, err)) << err;
        EXPECT_EQ(parsed.width, kW);
        EXPECT_EQ(parsed.height, kH);

        std::vector<uint8_t> decoded;
        GsmkHeader dec_hdr{};
        ASSERT_TRUE(decode_gsmk_mask_u8(encoded.data(), encoded.size(), decoded, dec_hdr, err)) << err;
        EXPECT_EQ(dec_hdr.width, kW);
        EXPECT_EQ(dec_hdr.height, kH);
        EXPECT_EQ(decoded, src);

        const fs::path gsmk_path = root.path / "frame_0001.gsmk";
        {
            std::ofstream f(native_fs::native_path(gsmk_path), std::ios::binary | std::ios::trunc);
            ASSERT_TRUE(f.good());
            f.write(reinterpret_cast<const char*>(encoded.data()), static_cast<std::streamsize>(encoded.size()));
        }

        GsmkHeader probed{};
        ASSERT_TRUE(probe_gsmk_mask(gsmk_path, probed, err)) << err;
        EXPECT_EQ(probed.width, kW);
        EXPECT_EQ(probed.height, kH);

        EXPECT_TRUE(probe_image_header_bounded(gsmk_path, err)) << err;
        const auto [pi_w, pi_h, pi_c] = probe_image_info(gsmk_path);
        EXPECT_EQ(pi_w, static_cast<int>(kW));
        EXPECT_EQ(pi_h, static_cast<int>(kH));
        EXPECT_EQ(pi_c, 1);
        const auto [gi_w, gi_h, gi_c] = get_image_info(gsmk_path);
        EXPECT_EQ(gi_w, static_cast<int>(kW));
        EXPECT_EQ(gi_h, static_cast<int>(kH));
        EXPECT_EQ(gi_c, 1);

        image_codecs::Image img{};
        ASSERT_TRUE(image_codecs::decode(gsmk_path, img, err)) << err;
        EXPECT_EQ(img.width, static_cast<int>(kW));
        EXPECT_EQ(img.height, static_cast<int>(kH));
        EXPECT_EQ(img.channels, 1);
        EXPECT_EQ(img.sample_type, image_codecs::SampleType::UInt8);
        EXPECT_EQ(img.data, src);

        // 3-channel gray replication via decode_to_buffer and decode_memory_to_buffer.
        {
            std::vector<uint8_t> rgb_buf(kN * 3u, 0u);
            image_codecs::DecodeTarget tgt{3, image_codecs::SampleType::UInt8, rgb_buf.data(), nullptr, nullptr, 0};
            image_codecs::Probe p_out{};
            ASSERT_TRUE(image_codecs::decode_to_buffer(gsmk_path, tgt, p_out, err)) << err;
            EXPECT_EQ(p_out.width, static_cast<int>(kW));
            EXPECT_EQ(p_out.height, static_cast<int>(kH));
            EXPECT_EQ(p_out.channels, 3);
            for (size_t i = 0; i < kN; ++i) {
                EXPECT_EQ(rgb_buf[i * 3u + 0u], src[i]);
                EXPECT_EQ(rgb_buf[i * 3u + 1u], src[i]);
                EXPECT_EQ(rgb_buf[i * 3u + 2u], src[i]);
            }
            std::vector<uint8_t> mem_buf(kN * 3u, 0u);
            image_codecs::DecodeTarget mem_tgt{3, image_codecs::SampleType::UInt8, mem_buf.data(), nullptr, nullptr, 0};
            ASSERT_TRUE(image_codecs::decode_memory_to_buffer(encoded.data(), encoded.size(), mem_tgt, p_out, err)) << err;
            EXPECT_EQ(mem_buf, rgb_buf);
        }

        // Adversarial corruption checks.
        {
            // Header-only 16-byte file (zero RLE payload records) must fail both probe and decode.
            std::vector<uint8_t> hdr_only(encoded.begin(), encoded.begin() + static_cast<std::ptrdiff_t>(kGsmkHeaderBytes));
            EXPECT_FALSE(decode_gsmk_mask_u8(hdr_only.data(), hdr_only.size(), decoded, dec_hdr, err));
            const fs::path hdr_only_path = root.path / "header_only.gsmk";
            std::ofstream f(native_fs::native_path(hdr_only_path), std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char*>(hdr_only.data()), static_cast<std::streamsize>(hdr_only.size()));
            f.close();
            EXPECT_FALSE(probe_gsmk_mask(hdr_only_path, probed, err));
            EXPECT_FALSE(probe_image_header_bounded(hdr_only_path, err));
        }
        {
            auto bad_magic = encoded;
            bad_magic[7] = 2u;
            EXPECT_FALSE(is_gsmk_mask(bad_magic));
            EXPECT_FALSE(decode_gsmk_mask_u8(bad_magic.data(), bad_magic.size(), decoded, dec_hdr, err));
            EXPECT_FALSE(err.empty());
        }
        {
            EXPECT_FALSE(decode_gsmk_mask_u8(encoded.data(), 15u, decoded, dec_hdr, err));
            auto misaligned = encoded;
            misaligned.push_back(0u);
            misaligned.push_back(0u);
            EXPECT_FALSE(decode_gsmk_mask_u8(misaligned.data(), misaligned.size(), decoded, dec_hdr, err));
            const fs::path bad_sz = root.path / "misaligned.gsmk";
            std::ofstream f(native_fs::native_path(bad_sz), std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char*>(misaligned.data()), static_cast<std::streamsize>(misaligned.size()));
            f.close();
            EXPECT_FALSE(probe_gsmk_mask(bad_sz, probed, err));
            EXPECT_FALSE(probe_image_header_bounded(bad_sz, err));
        }
        {
            auto bad_dim = encoded;
            const uint32_t bad_w = kGsmkMaxDim + 1u;
            std::memcpy(bad_dim.data() + 8, &bad_w, 4);
            EXPECT_FALSE(parse_gsmk_header(bad_dim.data(), bad_dim.size(), parsed, err));
            const uint32_t zero_w = 0u;
            std::memcpy(bad_dim.data() + 8, &zero_w, 4);
            EXPECT_FALSE(parse_gsmk_header(bad_dim.data(), bad_dim.size(), parsed, err));
        }
        {
            // Zero run length.
            std::vector<uint8_t> zero_run(kGsmkHeaderBytes + 4u, 0u);
            std::memcpy(zero_run.data(), encoded.data(), kGsmkHeaderBytes);
            const uint32_t rec = 255u; // run = 0, val = 255
            std::memcpy(zero_run.data() + kGsmkHeaderBytes, &rec, 4);
            EXPECT_FALSE(decode_gsmk_mask_u8(zero_run.data(), zero_run.size(), decoded, dec_hdr, err));
        }
        {
            // Run overflow past width * height.
            std::vector<uint8_t> over_run(kGsmkHeaderBytes + 4u, 0u);
            std::memcpy(over_run.data(), encoded.data(), kGsmkHeaderBytes);
            const uint32_t rec = (static_cast<uint32_t>(kN + 1u) << 8u) | 255u;
            std::memcpy(over_run.data() + kGsmkHeaderBytes, &rec, 4);
            EXPECT_FALSE(decode_gsmk_mask_u8(over_run.data(), over_run.size(), decoded, dec_hdr, err));
        }
        {
            // Truncated RLE stream (sum < width * height).
            std::vector<uint8_t> short_run(kGsmkHeaderBytes + 4u, 0u);
            std::memcpy(short_run.data(), encoded.data(), kGsmkHeaderBytes);
            const uint32_t rec = (static_cast<uint32_t>(kN - 1u) << 8u) | 255u;
            std::memcpy(short_run.data() + kGsmkHeaderBytes, &rec, 4);
            EXPECT_FALSE(decode_gsmk_mask_u8(short_run.data(), short_run.size(), decoded, dec_hdr, err));
        }
    }

    TEST(CrossRepoContracts, GsmkMaskDiscoveryCpuAndPipelinedLoader) {
        using namespace geosun::splat::core;
        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
            GTEST_SKIP() << "CUDA device required";
        }
        ScopedTempDir root("gsmk_loader");
        std::error_code ec;
        native_fs::create_directories(root.path / "images" / "L", ec);
        native_fs::create_directories(root.path / "masks" / "L", ec);

        constexpr uint32_t kW = 16u;
        constexpr uint32_t kH = 8u;
        constexpr size_t kN = static_cast<size_t>(kW) * static_cast<size_t>(kH);
        const fs::path img_path = root.path / "images" / "L" / "0001.jpg";
        {
            auto rgb = Tensor::full({kH, kW, 3u}, 0.5f, Device::CPU, DataType::Float32);
            save_image(img_path, rgb);
        }

        std::vector<uint8_t> mask_vals(kN, 255u);
        for (size_t i = 0; i < kN; ++i) {
            constexpr uint8_t kBands[4] = {0u, 128u, 192u, 255u};
            mask_vals[i] = kBands[i & 3u];
        }
        std::vector<uint8_t> gsmk_bytes;
        std::string err;
        ASSERT_TRUE(encode_gsmk_mask_u8(mask_vals.data(), kW, kH, gsmk_bytes, err)) << err;
        const fs::path gsmk_path = root.path / "masks" / "L" / "0001.gsmk";
        {
            std::ofstream f(native_fs::native_path(gsmk_path), std::ios::binary | std::ios::trunc);
            ASSERT_TRUE(f.good());
            f.write(reinterpret_cast<const char*>(gsmk_bytes.data()), static_cast<std::streamsize>(gsmk_bytes.size()));
        }

        // 1. detect_dataset_info counts .gsmk masks and MaskDirCache resolves .gsmk.
        const auto ds_info = geosun::splat::io::detect_dataset_info(root.path);
        EXPECT_TRUE(ds_info.has_masks);
        EXPECT_EQ(ds_info.mask_count, 1);
        {
            geosun::splat::io::MaskDirCache cache(root.path);
            EXPECT_EQ(cache.find("L/0001.jpg"), gsmk_path);
        }
        // Prefer .gsmk over legacy .png when both exist (both stem-based and GeosunPre full-name conventions).
        const fs::path png_shadow = root.path / "masks" / "L" / "0001.png";
        {
            auto g = Tensor::full({kH, kW, 1u}, 0.0f, Device::CPU, DataType::Float32);
            save_image(png_shadow, g);
            geosun::splat::io::MaskDirCache cache(root.path);
            EXPECT_EQ(cache.find("L/0001.jpg"), gsmk_path);
            fs::remove(png_shadow, ec);
        }
        {
            ScopedTempDir pre_root("gsmk_geosunpre_naming");
            native_fs::create_directories(pre_root.path / "masks" / "L", ec);
            const fs::path full_gsmk = pre_root.path / "masks" / "L" / "0001.JPG.gsmk";
            const fs::path full_png = pre_root.path / "masks" / "L" / "0001.JPG.png";
            {
                std::ofstream f(native_fs::native_path(full_gsmk), std::ios::binary | std::ios::trunc);
                f.write(reinterpret_cast<const char*>(gsmk_bytes.data()), static_cast<std::streamsize>(gsmk_bytes.size()));
            }
            save_image(full_png, Tensor::full({kH, kW, 1u}, 0.0f, Device::CPU, DataType::Float32));
            geosun::splat::io::MaskDirCache cache(pre_root.path);
            EXPECT_EQ(cache.find("L/0001.JPG"), full_gsmk);
            // Delivery folder (.gs/c0) lookup parity.
            ScopedTempDir del_root("gsmk_delivery_c0");
            native_fs::create_directories(del_root.path / ".gs" / "c0" / "L", ec);
            const fs::path del_gsmk = del_root.path / ".gs" / "c0" / "L" / "0001.JPG.gsmk";
            {
                std::ofstream f(native_fs::native_path(del_gsmk), std::ios::binary | std::ios::trunc);
                f.write(reinterpret_cast<const char*>(gsmk_bytes.data()), static_cast<std::streamsize>(gsmk_bytes.size()));
            }
            geosun::splat::io::MaskDirCache del_cache(del_root.path);
            EXPECT_EQ(del_cache.find("L/0001.JPG"), del_gsmk);
        }

        // 2. Direct CPU-decoded & CacheLoader (cold + warm blob cache hit) mask loads preserve exact 4-band values.
        {
            geosun::splat::io::LoadParams lp{};
            lp.resize_factor = 1;
            lp.max_width = 0;
            lp.mask_grayscale = true;
            lp.mask_nearest = true;
            const Tensor t = geosun::splat::io::load_mask_image_cpu_decoded(gsmk_path, lp);
            ASSERT_TRUE(t.is_valid());
            ASSERT_EQ(t.shape(), TensorShape({1u, size_t(kH), size_t(kW)}));
            const auto v = t.cpu().to_vector();
            ASSERT_EQ(v.size(), kN);
            for (size_t i = 0; i < kN; ++i) {
                EXPECT_NEAR(v[i], static_cast<float>(mask_vals[i]) / 255.0f, 1e-6f);
            }
            // Exercise CacheLoader path twice (cold + repeat load) to verify exact 4-band parity.
            auto& cache_loader = geosun::splat::io::CacheLoader::getInstance(false);
            for (int pass = 0; pass < 2; ++pass) {
                const Tensor ct = cache_loader.load_cached_image(gsmk_path, lp);
                ASSERT_TRUE(ct.is_valid()) << "pass=" << pass;
                const auto cv = ct.cpu().to_vector();
                ASSERT_EQ(cv.size(), kN);
                for (size_t i = 0; i < kN; ++i) {
                    EXPECT_NEAR(cv[i], static_cast<float>(mask_vals[i]) / 255.0f, 1e-6f) << "pass=" << pass << " i=" << i;
                }
            }
            cache_loader.reset_cache();
        }

        // 3. PipelinedImageLoader cold decode + warm .gsmk cache hit (pass-through when raw budget is 0).
        {
            geosun::splat::io::PipelinedLoaderConfig cfg;
            cfg.io_threads = 1;
            cfg.cold_process_threads = 1;
            cfg.use_gpu_jpeg_decode = true;
            cfg.raw_cache_memory_ratio = 0.0f; // forces compact .gsmk pass-through cache path
            cfg.mask_policy = geosun::splat::io::SidecarPolicy::Required;
            geosun::splat::io::PipelinedImageLoader loader(cfg);
            for (uint64_t seq = 1u; seq <= 2u; ++seq) {
                geosun::splat::io::ImageRequest req;
                req.sequence_id = seq;
                req.path = img_path;
                req.mask_path = gsmk_path;
                req.mask_keep_high_band = true;
                req.mask_params.nearest = true;
                loader.prefetch({req});
                auto ready = loader.get();
                ASSERT_TRUE(ready.mask.has_value()) << "seq=" << seq;
                const auto v = ready.mask->cpu().to_vector();
                ASSERT_EQ(v.size(), kN);
                for (size_t i = 0; i < kN; ++i) {
                    EXPECT_NEAR(v[i], static_cast<float>(mask_vals[i]) / 255.0f, 1e-6f) << "seq=" << seq << " i=" << i;
                }
            }
            loader.shutdown();
        }
    }

    TEST(CrossRepoContractsTest, SceneBundlePhotometricActiveLightFlagsAndV2V3ResidualEvRoundtrip) {
        using geosun::splat::io::SceneBundle;
        ScopedTempDir root("scene_bundle_photo_flags");

        // 1) v3 roundtrip with photometric/active-light flags + finite and NaN residual_ev + Inf rejection.
        for (const uint32_t fl : {
                 static_cast<uint32_t>(SceneBundle::kFlagHasPhotometricInfo),
                 static_cast<uint32_t>(SceneBundle::kFlagHasPhotometricInfo | SceneBundle::kFlagActiveLight),
             }) {
            SceneBundle b;
            b.flags = fl;
            b.registered_images = 2u;
            b.selected_images = 2u;
            SceneBundle::ImageRecord r0;
            r0.name = "L/0001.JPG";
            r0.camera_id = 1;
            r0.image_id = 1u;
            r0.residual_ev = 4.16f;
            SceneBundle::ImageRecord r1;
            r1.name = "R/0002.JPG";
            r1.camera_id = 2;
            r1.image_id = 2u;
            EXPECT_TRUE(std::isnan(r1.residual_ev));
            b.images = {r0, r1};

            const auto p = root.path / std::format("scene_v3_{}.dat", fl);
            const auto wr = geosun::splat::io::write_scene_bundle(p, b);
            ASSERT_TRUE(wr.has_value()) << wr.error();
            const auto loaded = geosun::splat::io::read_scene_bundle(p);
            ASSERT_TRUE(loaded.has_value()) << loaded.error();
            EXPECT_EQ(loaded->flags, fl);
            ASSERT_EQ(loaded->images.size(), 2u);
            EXPECT_NEAR(loaded->images[0].residual_ev, 4.16f, 1e-6f);
            EXPECT_TRUE(std::isnan(loaded->images[1].residual_ev));

            // Infinite residual_ev must be rejected on write.
            SceneBundle bad_inf = b;
            bad_inf.images[0].residual_ev = std::numeric_limits<float>::infinity();
            EXPECT_FALSE(geosun::splat::io::write_scene_bundle(root.path / "bad_inf.dat", bad_inf).has_value());
        }

        // 2) Legacy v2 scene.dat backward compatibility: reads cleanly and yields NaN residual_ev.
        {
            std::vector<uint8_t> buf;
            auto append = [&buf](const auto& v) {
                const size_t off = buf.size();
                buf.resize(off + sizeof(v));
                std::memcpy(buf.data() + off, &v, sizeof(v));
            };
            const uint32_t magic = SceneBundle::kMagic;
            const uint32_t version_v2 = 2u;
            const uint32_t flags = SceneBundle::kFlagHasPhotometricInfo | SceneBundle::kFlagHasBlurWeights;
            const uint32_t one32 = 1u;
            const uint32_t zero32 = 0u;
            const uint64_t zero64 = 0ULL;
            const double zero_d = 0.0;
            append(magic);
            append(version_v2);
            append(flags);
            append(one32);
            append(one32);
            append(zero64);
            append(zero64);
            for (int i = 0; i < 9; ++i)
                append(zero_d);
            append(zero32);
            append(one32);
            const std::string name = "L/legacy.JPG";
            const uint16_t name_len = static_cast<uint16_t>(name.size());
            append(name_len);
            buf.insert(buf.end(), name.begin(), name.end());
            const int32_t cam_id = 1;
            const uint32_t img_id = 1u;
            const float blur_w = 0.75f;
            const float dmin = 1.0f;
            const float dmax = 20.0f;
            append(cam_id);
            append(img_id);
            append(blur_w);
            append(dmin);
            append(dmax);
            for (int i = 0; i < 9; ++i)
                append(zero_d);
            const uint64_t hash = geosun::splat::io::detail::scene_bundle_fnv1a64(buf.data(), buf.size());
            append(hash);

            const auto p_v2 = root.path / "scene_v2_legacy.dat";
            std::ofstream os(p_v2, std::ios::binary | std::ios::trunc);
            os.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
            os.close();

            const auto loaded = geosun::splat::io::read_scene_bundle(p_v2);
            ASSERT_TRUE(loaded.has_value()) << loaded.error();
            EXPECT_EQ(loaded->flags, flags);
            ASSERT_EQ(loaded->images.size(), 1u);
            EXPECT_EQ(loaded->images[0].name, name);
            EXPECT_FLOAT_EQ(loaded->images[0].blur_weight, 0.75f);
            EXPECT_TRUE(std::isnan(loaded->images[0].residual_ev));
        }
    }

} // namespace
