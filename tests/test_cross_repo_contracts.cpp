/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/checkpoint_format.hpp"
#include "core/native_fs.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"
#include "core/tensor.hpp"
#include "io/cache_image_loader.hpp"
#include "io/scene_bundle.hpp"
#include "io/scene_policy.hpp"
#include "training/components/rolling_shutter.hpp"
#include "training/las_prior_sidecar.hpp"
#include "training/photometric_weights_sidecar.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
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
                   geosun::splat::io::SceneBundle::kFlagHasSolidMaskBand;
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

        // 1. 8 GiB VRAM + 1200 images + 10M geom points -> max_cap == 9900000, iterations == 48000 (scaled schedule).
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
            EXPECT_EQ(params.optimization.max_cap, 9900000);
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
            EXPECT_FLOAT_EQ(params.optimization.loss_saturation_threshold, 0.0f);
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

} // namespace
