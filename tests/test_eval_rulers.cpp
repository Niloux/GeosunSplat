/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/runtime_context.hpp"
#include "core/camera.hpp"
#include "core/image_io.hpp"
#include "core/native_fs.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "io/scene_bundle.hpp"
#include "io/scene_policy.hpp"
#include "training/dataset.hpp"
#include "training/metrics/metrics.hpp"
#include "training/trainer.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

    namespace fs = std::filesystem;

    struct ScopedTempDir {
        fs::path path;

        explicit ScopedTempDir(const std::string& tag) {
            const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
            path = fs::temp_directory_path() / ("geosunsplat_eval_rulers_" + tag + "_" + std::to_string(ticks));
            std::error_code ec;
            geosun::splat::core::native_fs::create_directories(path, ec);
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

    TEST(EvalRulersTest, ValListLoadAndMatch) {
        ScopedTempDir dir("vallist");
        const fs::path missing_path = dir.path / "missing.txt";
        EXPECT_FALSE(geosun::splat::core::param::load_val_image_name_set(missing_path).has_value());

        const fs::path empty_path = dir.path / "empty.txt";
        {
            std::ofstream out(empty_path, std::ios::binary);
            out << "# only comment\n   \n";
        }
        EXPECT_FALSE(geosun::splat::core::param::load_val_image_name_set(empty_path).has_value());

        const fs::path list_path = dir.path / "val.txt";
        {
            std::ofstream out(list_path, std::ios::binary);
            out << "# rig pair\n"
                << "L\\frame_0010.JPG\n"
                << "R/frame_0010\n"
                << "  only_base.png  \n";
        }
        const auto loaded = geosun::splat::core::param::load_val_image_name_set(list_path);
        ASSERT_TRUE(loaded.has_value()) << loaded.error();
        EXPECT_TRUE(geosun::splat::core::param::is_image_in_val_list(*loaded, "L/frame_0010.JPG"));
        EXPECT_TRUE(geosun::splat::core::param::is_image_in_val_list(*loaded, "R/frame_0010.JPG"));
        EXPECT_TRUE(geosun::splat::core::param::is_image_in_val_list(*loaded, "L/only_base.png"));
        EXPECT_FALSE(geosun::splat::core::param::is_image_in_val_list(*loaded, "L/frame_0011.JPG"));
    }

    TEST(EvalRulersTest, ScenePolicyFullBudgetLockPreservesScheduleUnderEval) {
        geosun::splat::io::SceneBundle bundle;
        bundle.flags = geosun::splat::io::SceneBundle::kFlagHasSupervision | geosun::splat::io::SceneBundle::kFlagHasMasks;
        bundle.registered_images = 600;
        bundle.selected_images = 600;
        bundle.geom_point_count = 1'500'000;

        geosun::splat::core::param::TrainingParameters prod_params;
        prod_params.optimization = geosun::splat::core::param::OptimizationParameters::mrnf_defaults();
        prod_params.optimization.enable_eval = false;
        geosun::splat::io::ScenePolicyOptions prod_opts;
        prod_opts.vram_gb_override = 24.0;
        ASSERT_TRUE(geosun::splat::io::apply_scene_bundle_policy(prod_params, bundle, prod_opts).has_value());

        geosun::splat::core::param::TrainingParameters eval_locked_params;
        eval_locked_params.optimization = geosun::splat::core::param::OptimizationParameters::mrnf_defaults();
        eval_locked_params.optimization.enable_eval = true;
        eval_locked_params.optimization.eval_all = false;
        eval_locked_params.optimization.full_budget_schedule = true;
        eval_locked_params.dataset.test_every = 8;
        geosun::splat::io::ScenePolicyOptions locked_opts;
        locked_opts.vram_gb_override = 24.0;
        locked_opts.lock_full_budget = true;
        ASSERT_TRUE(geosun::splat::io::apply_scene_bundle_policy(eval_locked_params, bundle, locked_opts).has_value());

        EXPECT_EQ(eval_locked_params.optimization.iterations, prod_params.optimization.iterations);
        EXPECT_EQ(eval_locked_params.optimization.max_cap, prod_params.optimization.max_cap);
    }

    TEST(EvalRulersTest, ModelHealthCountsGiantAndNonFiniteSplats) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device unavailable";
        }
        using namespace geosun::splat::core;
        const size_t n = 3;
        auto means = Tensor::zeros({n, 3}, Device::CPU, DataType::Float32);
        auto* mp = means.ptr<float>();
        mp[3] = std::numeric_limits<float>::quiet_NaN(); // row 1 non-finite mean

        auto sh0 = Tensor::zeros({n, 1, 3}, Device::CPU, DataType::Float32);
        auto shN = Tensor::empty({n, 0, 3}, Device::CPU, DataType::Float32);

        // scaling is log(s): log(0.05) ~ -2.99, log(0.75) ~ -0.2877, log(1.5) ~ 0.4055
        auto scaling = Tensor::zeros({n, 3}, Device::CPU, DataType::Float32);
        auto* sp = scaling.ptr<float>();
        for (int k = 0; k < 3; ++k)
            sp[0 * 3 + k] = std::log(0.05f);
        for (int k = 0; k < 3; ++k)
            sp[1 * 3 + k] = std::log(0.75f); // > 0.5 m
        for (int k = 0; k < 3; ++k)
            sp[2 * 3 + k] = std::log(1.50f); // > 1.0 m

        auto rotation = Tensor::zeros({n, 4}, Device::CPU, DataType::Float32);
        for (size_t i = 0; i < n; ++i)
            rotation.ptr<float>()[i * 4] = 1.0f;

        // opacity_raw: row 0 -> 0.5, row 1 -> >0.35 (logit(0.8)), row 2 -> <0.35 (logit(0.1))
        auto opacity = Tensor::zeros({n, 1}, Device::CPU, DataType::Float32);
        auto* op = opacity.ptr<float>();
        op[0] = 0.0f;
        op[1] = std::log(0.8f / 0.2f);
        op[2] = std::log(0.1f / 0.9f);

        SplatData model(0,
                        means.to(Device::CUDA),
                        sh0.to(Device::CUDA),
                        shN.to(Device::CUDA),
                        scaling.to(Device::CUDA),
                        rotation.to(Device::CUDA),
                        opacity.to(Device::CUDA),
                        1.0f);

        ScopedTempDir dir("health");
        const fs::path health_path = dir.path / "model_health.json";
        geosun::splat::training::write_splat_model_health(model, std::nullopt, health_path, 42, "post_crop");

        std::ifstream in(health_path);
        ASSERT_TRUE(in.is_open());
        const auto doc = nlohmann::json::parse(in);
        EXPECT_EQ(doc.at("stage").get<std::string>(), "post_crop");
        EXPECT_EQ(doc.at("means_non_finite").get<size_t>(), 1u);
        EXPECT_EQ(doc.at("giant_s1_gt_05m_op_gt_035").get<size_t>(), 1u);
        EXPECT_EQ(doc.at("giant_s1_gt_10m").get<size_t>(), 1u);
    }

    TEST(EvalRulersTest, MetricsEvaluatorEmitsEvalSummaryAndBands) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device unavailable";
        }
        using namespace geosun::splat::core;
        ScopedTempDir dir("metrics");
        const int W = 32;
        const int H = 32;

        std::vector<uint8_t> rgb(static_cast<size_t>(W * H * 3), 180);
        const fs::path img_path = dir.path / "images" / "L" / "frame_0001.png";
        ASSERT_TRUE(geosun::splat::core::native_fs::create_directories(img_path.parent_path()));
        ASSERT_TRUE(geosun::splat::core::save_png(img_path, rgb.data(), W, H, 3, 8, 1));

        std::vector<uint8_t> mask(static_cast<size_t>(W * H), 255);
        for (int y = 0; y < H / 2; ++y) {
            for (int x = 0; x < W; ++x) {
                mask[static_cast<size_t>(y * W + x)] = 128; // top half sky (128), bottom half solid (255)
            }
        }
        const fs::path mask_path = dir.path / "masks" / "L" / "frame_0001.png";
        ASSERT_TRUE(geosun::splat::core::native_fs::create_directories(mask_path.parent_path()));
        ASSERT_TRUE(geosun::splat::core::save_png(mask_path, mask.data(), W, H, 1, 8, 1));

        // 2x2 splats sitting at z=2.0 in front of camera
        const size_t n = 4;
        auto means = Tensor::zeros({n, 3}, Device::CPU, DataType::Float32);
        auto* mp = means.ptr<float>();
        for (size_t i = 0; i < n; ++i) {
            mp[i * 3 + 0] = (i % 2 == 0) ? -0.3f : 0.3f;
            mp[i * 3 + 1] = (i < 2) ? 0.3f : 0.6f; // bottom half in camera coords
            mp[i * 3 + 2] = 2.0f;
        }
        auto sh0 = Tensor::full({n, 1, 3}, 0.5f, Device::CPU, DataType::Float32);
        auto shN = Tensor::empty({n, 0, 3}, Device::CPU, DataType::Float32);
        auto scaling = Tensor::full({n, 3}, std::log(0.4f), Device::CPU, DataType::Float32);
        auto rotation = Tensor::zeros({n, 4}, Device::CPU, DataType::Float32);
        for (size_t i = 0; i < n; ++i)
            rotation.ptr<float>()[i * 4] = 1.0f;
        auto opacity = Tensor::full({n, 1}, 2.5f, Device::CPU, DataType::Float32);

        SplatData model(0,
                        means.to(Device::CUDA),
                        sh0.to(Device::CUDA),
                        shN.to(Device::CUDA),
                        scaling.to(Device::CUDA),
                        rotation.to(Device::CUDA),
                        opacity.to(Device::CUDA),
                        2.0f);

        auto cam = std::make_shared<Camera>(
            Tensor::eye(3, Device::CPU),
            Tensor::zeros({3}, Device::CPU),
            32.0f, 32.0f, 16.0f, 16.0f,
            Tensor{}, Tensor{},
            CameraModelType::PINHOLE,
            "L/frame_0001.png",
            img_path,
            mask_path,
            W, H,
            0, 1);
        cam->set_rolling_shutter(RollingShutterMotion{
            .readout_rows = true,
            .rotation = {0.0f, 0.005f, 0.0f},
            .displacement = {0.0f, 0.0f, 0.0f},
        });
        cam->set_sfm_observations({Camera::SfmObservation{.u = 16.0f, .v = 24.0f, .x = 0.0f, .y = 0.5f, .z = 2.0f}});

        geosun::splat::core::param::TrainingParameters params;
        params.optimization = geosun::splat::core::param::OptimizationParameters::mrnf_defaults();
        params.optimization.enable_eval = true;
        params.optimization.eval_all = true;
        params.optimization.eval_flip = true;
        params.optimization.eval_align = true;
        params.optimization.eval_photo_align = true;
        params.optimization.calibration_correction = false;
        params.optimization.enable_save_eval_images = false;
        params.optimization.mask_mode = geosun::splat::core::param::MaskMode::SegmentAndIgnore;
        params.dataset.data_path = dir.path;
        params.dataset.output_path = dir.path / "out";
        params.dataset.resize_factor = 1;

        geosun::splat::training::DatasetConfig ds_cfg;
        ds_cfg.resize_factor = 1;
        auto dataset = std::make_shared<geosun::splat::training::CameraDataset>(
            std::vector<std::shared_ptr<Camera>>{cam}, ds_cfg, geosun::splat::training::CameraDataset::Split::ALL);

        geosun::splat::app::install_image_loader(true);
        geosun::splat::training::MetricsEvaluator evaluator(params);
        auto bg = Tensor::zeros({3}, Device::CUDA, DataType::Float32);
        auto loader = geosun::splat::training::make_eval_image_loader(params);
        const auto metrics = evaluator.evaluate(10, model, dataset, bg, loader.get());

        ASSERT_TRUE(metrics.valid) << (metrics.views.empty() ? "no views" : metrics.views[0].skipped_reason);
        EXPECT_EQ(metrics.rolling_shutter_cameras, 1u);
        EXPECT_EQ(metrics.lpips_skipped_views, 0u);
        EXPECT_TRUE(metrics.solid255_alpha_lt05_frac.has_value());
        EXPECT_TRUE(metrics.sky128_alpha_gt01_frac.has_value());
        EXPECT_NEAR(metrics.solid255_pixel_fraction.value_or(-1.0f), 0.5f, 1e-3f);
        EXPECT_NEAR(metrics.sky128_pixel_fraction.value_or(-1.0f), 0.5f, 1e-3f);
        EXPECT_TRUE(metrics.psnr_aligned.has_value());
        EXPECT_TRUE(metrics.psnr_photo_aligned.has_value());
        EXPECT_TRUE(metrics.depth_absrel.has_value());

        const fs::path summary_path = params.dataset.output_path / "eval_summary.json";
        ASSERT_TRUE(geosun::splat::core::native_fs::is_regular_file(summary_path));
        std::ifstream in(summary_path);
        const auto doc = nlohmann::json::parse(in);
        EXPECT_EQ(doc.at("rolling_shutter_cameras").get<size_t>(), 1u);
        EXPECT_TRUE(doc.contains("solid255_alpha_lt05_frac"));
        EXPECT_TRUE(doc.contains("sky128_alpha_gt01_frac"));
        EXPECT_TRUE(doc.at("solid255_alpha_lt05_frac").is_number());
        EXPECT_TRUE(doc.at("sky128_alpha_gt01_frac").is_number());
    }

    TEST(EvalRulersTest, EquirectangularRearHemisphereDepthAbsRelNotDropped) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device unavailable";
        }
        using namespace geosun::splat::core;
        ScopedTempDir dir("equirect_depth");
        const int W = 32;
        const int H = 16;

        std::vector<uint8_t> rgb(static_cast<size_t>(W * H * 3), 160);
        const fs::path img_path = dir.path / "images" / "pano_0001.png";
        ASSERT_TRUE(geosun::splat::core::native_fs::create_directories(img_path.parent_path()));
        ASSERT_TRUE(geosun::splat::core::save_png(img_path, rgb.data(), W, H, 3, 8, 1));

        // Splat strictly in rear hemisphere (z < 0): (x=0.5, y=0.0, z=-2.0) -> radial depth = sqrt(4.25).
        const float px = 0.5f;
        const float py = 0.0f;
        const float pz = -2.0f;
        const float azimuth = std::atan2(px, pz);
        const float u = (azimuth / (2.0f * 3.14159265358979323846f) + 0.5f) * static_cast<float>(W);
        const float v = 0.5f * static_cast<float>(H);

        auto means = Tensor::from_vector({px, py, pz}, {1, 3}, Device::CUDA);
        auto sh0 = Tensor::full({1, 1, 3}, 0.5f, Device::CUDA, DataType::Float32);
        auto shN = Tensor::empty({1, 0, 3}, Device::CUDA, DataType::Float32);
        auto scaling = Tensor::full({1, 3}, std::log(0.45f), Device::CUDA, DataType::Float32);
        auto rotation = Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA);
        auto opacity = Tensor::full({1, 1}, 4.0f, Device::CUDA, DataType::Float32);
        SplatData model(0, means, sh0, shN, scaling, rotation, opacity, 2.0f);

        auto cam = std::make_shared<Camera>(
            Tensor::eye(3, Device::CPU),
            Tensor::zeros({3}, Device::CPU),
            static_cast<float>(W), static_cast<float>(H),
            0.5f * static_cast<float>(W), 0.5f * static_cast<float>(H),
            Tensor{}, Tensor{},
            CameraModelType::EQUIRECTANGULAR,
            "pano_0001.png",
            img_path,
            fs::path{},
            W, H,
            0, 1);
        cam->set_sfm_observations({Camera::SfmObservation{.u = u, .v = v, .x = px, .y = py, .z = pz}});

        geosun::splat::core::param::TrainingParameters params;
        params.optimization = geosun::splat::core::param::OptimizationParameters::mrnf_defaults();
        params.optimization.enable_eval = true;
        params.optimization.eval_all = true;
        params.optimization.enable_save_eval_images = false;
        params.optimization.calibration_correction = false;
        params.optimization.mask_mode = geosun::splat::core::param::MaskMode::None;
        params.dataset.data_path = dir.path;
        params.dataset.output_path = dir.path / "out";
        params.dataset.resize_factor = 1;

        geosun::splat::training::DatasetConfig ds_cfg;
        ds_cfg.resize_factor = 1;
        auto dataset = std::make_shared<geosun::splat::training::CameraDataset>(
            std::vector<std::shared_ptr<Camera>>{cam}, ds_cfg, geosun::splat::training::CameraDataset::Split::ALL);

        geosun::splat::app::install_image_loader(true);
        geosun::splat::training::MetricsEvaluator evaluator(params);
        auto bg = Tensor::zeros({3}, Device::CUDA, DataType::Float32);
        auto loader = geosun::splat::training::make_eval_image_loader(params);
        const auto metrics = evaluator.evaluate(10, model, dataset, bg, loader.get());

        ASSERT_TRUE(metrics.valid);
        ASSERT_TRUE(metrics.depth_absrel.has_value())
            << "Rear-hemisphere equirectangular observation (z < 0) must not be dropped by z <= 0 filter";
        EXPECT_LT(*metrics.depth_absrel, 0.15f);
    }

    TEST(EvalRulersTest, RollingShutterNormalEvalDerotatesInstantaneousPrior) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device unavailable";
        }
        using namespace geosun::splat::core;
        ScopedTempDir dir("rs_normal_eval");
        const int W = 32;
        const int H = 32;

        std::vector<uint8_t> rgb(static_cast<size_t>(W * H * 3), 180);
        const fs::path img_path = dir.path / "images" / "frame_0001.png";
        ASSERT_TRUE(geosun::splat::core::native_fs::create_directories(img_path.parent_path()));
        ASSERT_TRUE(geosun::splat::core::save_png(img_path, rgb.data(), W, H, 3, 8, 1));

        // Instantaneous rolling-shutter camera-space normal for a fronto-parallel wall with
        // reference-frame normal n_ref = (0, 0, -1) and rotation w = (0, 0.24, 0) rad along rows:
        // exp(s * [w]x) * (0, 0, -1) = (-sin(s*wy), 0, -cos(s*wy)).
        constexpr float kWy = 0.24f;
        std::vector<uint8_t> normal_png(static_cast<size_t>(W * H * 3), 0);
        for (int y = 0; y < H; ++y) {
            const float s = (static_cast<float>(y) + 0.5f) / static_cast<float>(H) - 0.5f;
            const float angle = s * kWy;
            const float nx = -std::sin(angle);
            const float ny = 0.0f;
            const float nz = -std::cos(angle);
            const auto enc = [](const float v) -> uint8_t {
                return static_cast<uint8_t>(std::lround(std::clamp(v * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f));
            };
            for (int x = 0; x < W; ++x) {
                const size_t off = (static_cast<size_t>(y) * W + x) * 3u;
                normal_png[off + 0] = enc(nx);
                normal_png[off + 1] = enc(ny);
                normal_png[off + 2] = enc(nz);
            }
        }
        const fs::path normal_path = dir.path / "normals" / "frame_0001.png";
        ASSERT_TRUE(geosun::splat::core::native_fs::create_directories(normal_path.parent_path()));
        ASSERT_TRUE(geosun::splat::core::save_png(normal_path, normal_png.data(), W, H, 3, 8, 1));

        // Dense fronto-parallel wall of thin surfels at z = 2.0 with smallest axis along Z -> n_ref = (0, 0, -1).
        std::vector<float> means_v;
        std::vector<float> scales_v;
        std::vector<float> rots_v;
        std::vector<float> opacs_v;
        std::vector<float> sh0_v;
        for (int iy = -2; iy <= 2; ++iy) {
            for (int ix = -2; ix <= 2; ++ix) {
                means_v.insert(means_v.end(), {0.55f * static_cast<float>(ix), 0.55f * static_cast<float>(iy), 2.0f});
                scales_v.insert(scales_v.end(), {std::log(0.6f), std::log(0.6f), std::log(0.01f)});
                rots_v.insert(rots_v.end(), {1.0f, 0.0f, 0.0f, 0.0f});
                opacs_v.push_back(4.0f);
                sh0_v.insert(sh0_v.end(), {0.5f, 0.5f, 0.5f});
            }
        }
        const size_t n = opacs_v.size();
        SplatData model(
            0,
            Tensor::from_vector(means_v, {n, 3}, Device::CUDA),
            Tensor::from_vector(sh0_v, {n, 1, 3}, Device::CUDA),
            Tensor::empty({n, 0, 3}, Device::CUDA),
            Tensor::from_vector(scales_v, {n, 3}, Device::CUDA),
            Tensor::from_vector(rots_v, {n, 4}, Device::CUDA),
            Tensor::from_vector(opacs_v, {n, 1}, Device::CUDA),
            2.0f);

        auto cam = std::make_shared<Camera>(
            Tensor::eye(3, Device::CPU),
            Tensor::zeros({3}, Device::CPU),
            32.0f, 32.0f, 16.0f, 16.0f,
            Tensor{}, Tensor{},
            CameraModelType::PINHOLE,
            "frame_0001.png",
            img_path,
            fs::path{},
            W, H,
            0, 1);
        cam->set_normal_path(normal_path);
        cam->set_rolling_shutter(RollingShutterMotion{
            .readout_rows = true,
            .rotation = {0.0f, kWy, 0.0f},
            .displacement = {0.0f, 0.0f, 0.0f},
        });

        geosun::splat::core::param::TrainingParameters params;
        params.optimization = geosun::splat::core::param::OptimizationParameters::mrnf_defaults();
        params.optimization.enable_eval = true;
        params.optimization.eval_all = true;
        params.optimization.enable_save_eval_images = false;
        params.optimization.calibration_correction = false;
        params.optimization.mask_mode = geosun::splat::core::param::MaskMode::None;
        params.dataset.data_path = dir.path;
        params.dataset.output_path = dir.path / "out";
        params.dataset.resize_factor = 1;

        geosun::splat::training::DatasetConfig ds_cfg;
        ds_cfg.resize_factor = 1;
        auto dataset = std::make_shared<geosun::splat::training::CameraDataset>(
            std::vector<std::shared_ptr<Camera>>{cam}, ds_cfg, geosun::splat::training::CameraDataset::Split::ALL);

        geosun::splat::app::install_image_loader(true);
        geosun::splat::training::MetricsEvaluator evaluator(params);
        evaluator.set_normal_prior_decode({.srgb = false, .flip_yz = false, .world_space = false});
        auto bg = Tensor::zeros({3}, Device::CUDA, DataType::Float32);
        auto loader = geosun::splat::training::make_eval_image_loader(params);
        const auto metrics = evaluator.evaluate(10, model, dataset, bg, loader.get());

        ASSERT_TRUE(metrics.valid);
        ASSERT_TRUE(metrics.normal_angle_deg.has_value());
        EXPECT_LT(*metrics.normal_angle_deg, 1.0f)
            << "Rolling-shutter camera-space normal prior must be de-rotated to reference frame (got "
            << *metrics.normal_angle_deg << " deg)";
    }

    TEST(EvalRulersTest, SummaryJsonAnnotatesLpipsInputScalingConvention) {
        geosun::splat::training::EvalMetrics metrics;
        metrics.iteration = 100;
        metrics.psnr = 30.0f;
        metrics.ssim = 0.95f;
        metrics.lpips = 0.08f;
        const auto summary = geosun::splat::training::eval_metrics_to_summary_json(metrics);
        ASSERT_TRUE(summary.contains("lpips_input_scaling"))
            << "eval_summary.json must explicitly annotate LPIPS [0,1] Identity scaling convention";
        EXPECT_EQ(summary.at("lpips_input_scaling").get<std::string>(), "identity_01");
    }

} // namespace
