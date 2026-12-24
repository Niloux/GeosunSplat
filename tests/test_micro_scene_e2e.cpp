/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/cli_parser.hpp"
#include "app/runtime_context.hpp"
#include "core/cuda_device.hpp"
#include "core/image_io.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"
#include "core/scene.hpp"
#include "core/splat_data.hpp"
#include "io/exporter.hpp"
#include "io/loader.hpp"
#include "io/scene_bundle.hpp"
#include "io/scene_policy.hpp"
#include "training/checkpoint.hpp"
#include "training/trainer.hpp"
#include "training/training_setup.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace {

    namespace fs = std::filesystem;

    struct ScopedTempDir {
        fs::path path;

        explicit ScopedTempDir(const std::string& tag) {
            const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
            path = fs::temp_directory_path() / ("geosunsplat_e2e_" + tag + "_" + std::to_string(ticks));
            std::error_code ec;
            fs::create_directories(path, ec);
        }

        ~ScopedTempDir() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    };

    template <typename T>
    void write_pod(std::ofstream& out, const T& value) {
        out.write(reinterpret_cast<const char*>(&value), sizeof(T));
    }

    // Quaternion [qw, qx, qy, qz] from a 3x3 row-major proper rotation matrix.
    std::array<double, 4> rotation_matrix_to_quat_wxyz(const std::array<double, 9>& r) {
        const double trace = r[0] + r[4] + r[8];
        double qw = 1.0, qx = 0.0, qy = 0.0, qz = 0.0;
        if (trace > 0.0) {
            const double s = std::sqrt(trace + 1.0) * 2.0;
            qw = 0.25 * s;
            qx = (r[7] - r[5]) / s;
            qy = (r[2] - r[6]) / s;
            qz = (r[3] - r[1]) / s;
        } else if (r[0] > r[4] && r[0] > r[8]) {
            const double s = std::sqrt(1.0 + r[0] - r[4] - r[8]) * 2.0;
            qw = (r[7] - r[5]) / s;
            qx = 0.25 * s;
            qy = (r[1] + r[3]) / s;
            qz = (r[2] + r[6]) / s;
        } else if (r[4] > r[8]) {
            const double s = std::sqrt(1.0 + r[4] - r[0] - r[8]) * 2.0;
            qw = (r[2] - r[6]) / s;
            qx = (r[1] + r[3]) / s;
            qy = 0.25 * s;
            qz = (r[5] + r[7]) / s;
        } else {
            const double s = std::sqrt(1.0 + r[8] - r[0] - r[4]) * 2.0;
            qw = (r[3] - r[1]) / s;
            qx = (r[2] + r[6]) / s;
            qy = (r[5] + r[7]) / s;
            qz = 0.25 * s;
        }
        return {qw, qx, qy, qz};
    }

    void build_synthetic_colmap_dataset(const fs::path& dataset_dir) {
        std::error_code ec;
        fs::create_directories(dataset_dir / "images", ec);
        fs::create_directories(dataset_dir / "sparse/0", ec);

        constexpr int kW = 64;
        constexpr int kH = 64;
        constexpr int kNumViews = 6;
        constexpr double kPi = 3.14159265358979323846;

        // 1. Write 6 synthetic textured RGB PNG images.
        for (int v = 0; v < kNumViews; ++v) {
            std::vector<uint8_t> pixels(static_cast<size_t>(kW * kH * 3));
            for (int y = 0; y < kH; ++y) {
                for (int x = 0; x < kW; ++x) {
                    const size_t idx = static_cast<size_t>((y * kW + x) * 3);
                    pixels[idx + 0] = static_cast<uint8_t>(40 + ((x * 3 + v * 29) % 180));
                    pixels[idx + 1] = static_cast<uint8_t>(50 + ((y * 3 + v * 41) % 170));
                    pixels[idx + 2] = static_cast<uint8_t>(60 + (((x + y) * 2 + v * 17) % 160));
                }
            }
            const fs::path img_path = dataset_dir / "images" / std::format("{:04d}.png", v);
            ASSERT_TRUE(geosun::splat::core::save_png(img_path, pixels.data(), kW, kH, 3, 8, 1));
        }

        // 2. Write cameras.bin (PINHOLE model_id = 1).
        {
            std::ofstream out(dataset_dir / "sparse/0/cameras.bin", std::ios::binary);
            ASSERT_TRUE(out.good());
            const uint64_t n_cams = 1;
            const uint32_t cam_id = 1;
            const int32_t model_id = 1;
            const uint64_t w = kW;
            const uint64_t h = kH;
            const double params[4] = {64.0, 64.0, 32.0, 32.0};
            write_pod(out, n_cams);
            write_pod(out, cam_id);
            write_pod(out, model_id);
            write_pod(out, w);
            write_pod(out, h);
            out.write(reinterpret_cast<const char*>(params), sizeof(params));
            ASSERT_TRUE(out.good());
        }

        // 3. Write images.bin (6 views on radius 3.0 ring looking at origin).
        {
            std::ofstream out(dataset_dir / "sparse/0/images.bin", std::ios::binary);
            ASSERT_TRUE(out.good());
            const uint64_t n_imgs = kNumViews;
            write_pod(out, n_imgs);
            for (int v = 0; v < kNumViews; ++v) {
                const double angle = (2.0 * kPi * v) / static_cast<double>(kNumViews);
                const double cx = 3.0 * std::cos(angle);
                const double cy = 0.25 * std::sin(angle * 2.0);
                const double cz = 3.0 * std::sin(angle);

                // Forward (+Z in camera frame) points from camera position toward origin.
                const double fn = std::sqrt(cx * cx + cy * cy + cz * cz);
                const double fz_x = -cx / fn;
                const double fz_y = -cy / fn;
                const double fz_z = -cz / fn;

                // World up reference +Y; right = normalize(up_ref x f)
                double rx = -fz_z;
                double ry = 0.0;
                double rz = fz_x;
                const double rn = std::sqrt(rx * rx + ry * ry + rz * rz);
                rx /= rn;
                ry /= rn;
                rz /= rn;

                // Camera +Y (down in OpenCV image convention) = f x right
                const double dx = fz_y * rz - fz_z * ry;
                const double dy = fz_z * rx - fz_x * rz;
                const double dz = fz_x * ry - fz_y * rx;

                const std::array<double, 9> r_w2c{rx, ry, rz, dx, dy, dz, fz_x, fz_y, fz_z};
                const auto q = rotation_matrix_to_quat_wxyz(r_w2c);
                const double tx = -(r_w2c[0] * cx + r_w2c[1] * cy + r_w2c[2] * cz);
                const double ty = -(r_w2c[3] * cx + r_w2c[4] * cy + r_w2c[5] * cz);
                const double tz = -(r_w2c[6] * cx + r_w2c[7] * cy + r_w2c[8] * cz);

                const uint32_t img_id = static_cast<uint32_t>(v + 1);
                const uint32_t cam_id = 1;
                const std::string name = std::format("{:04d}.png", v);
                write_pod(out, img_id);
                write_pod(out, q[0]);
                write_pod(out, q[1]);
                write_pod(out, q[2]);
                write_pod(out, q[3]);
                write_pod(out, tx);
                write_pod(out, ty);
                write_pod(out, tz);
                write_pod(out, cam_id);
                out.write(name.c_str(), static_cast<std::streamsize>(name.size() + 1));

                const uint64_t n_pts2d = 1;
                const double px = 32.0;
                const double py = 32.0;
                const int64_t pt3d_id = 1;
                write_pod(out, n_pts2d);
                write_pod(out, px);
                write_pod(out, py);
                write_pod(out, pt3d_id);
            }
            ASSERT_TRUE(out.good());
        }

        // 4. Write points3D.bin (64 points distributed around origin).
        {
            std::ofstream out(dataset_dir / "sparse/0/points3D.bin", std::ios::binary);
            ASSERT_TRUE(out.good());
            const uint64_t n_pts = 64;
            write_pod(out, n_pts);
            for (uint64_t p = 0; p < n_pts; ++p) {
                const uint64_t pid = p + 1;
                const double x = (static_cast<double>(p % 4) - 1.5) * 0.35;
                const double y = (static_cast<double>((p / 4) % 4) - 1.5) * 0.35;
                const double z = (static_cast<double>((p / 16) % 4) - 1.5) * 0.35;
                const uint8_t r = 180;
                const uint8_t g = 140;
                const uint8_t b = 110;
                const double err = 0.25;
                const uint64_t track_len = 1;
                const uint32_t img_id = static_cast<uint32_t>((p % kNumViews) + 1);
                const uint32_t pt2d_idx = 0;
                write_pod(out, pid);
                write_pod(out, x);
                write_pod(out, y);
                write_pod(out, z);
                write_pod(out, r);
                write_pod(out, g);
                write_pod(out, b);
                write_pod(out, err);
                write_pod(out, track_len);
                write_pod(out, img_id);
                write_pod(out, pt2d_idx);
            }
            ASSERT_TRUE(out.good());
        }

        // 5. Write scene.dat bundle contract.
        geosun::splat::io::SceneBundle bundle;
        bundle.flags = 0;
        bundle.geom_point_count = 64;
        bundle.registered_images = kNumViews;
        bundle.selected_images = kNumViews;
        bundle.init_point_count = 64;
        for (int v = 0; v < kNumViews; ++v) {
            geosun::splat::io::SceneBundle::ImageRecord rec;
            rec.name = std::format("{:04d}.png", v);
            rec.camera_id = 1;
            rec.image_id = static_cast<uint32_t>(v + 1);
            rec.blur_weight = 1.0f;
            bundle.images.push_back(std::move(rec));
        }
        ASSERT_TRUE(geosun::splat::io::write_scene_bundle(dataset_dir / "scene.dat", bundle).has_value());
    }

    TEST(MicroSceneE2E, FullTrainResumeAndExportRoundTrip) {
        ASSERT_TRUE(geosun::splat::core::select_cuda_device(std::nullopt, 0).has_value());
        geosun::splat::app::install_image_loader(/*use_cpu_memory=*/true);

        ScopedTempDir root("full_e2e");
        const fs::path dataset_dir = root.path / "dataset";
        const fs::path out_dir1 = root.path / "out1";
        const fs::path out_dir2 = root.path / "out2";
        const fs::path ckpt_path = root.path / "step10.resume";
        std::error_code ec;
        fs::create_directories(out_dir1, ec);
        fs::create_directories(out_dir2, ec);
        build_synthetic_colmap_dataset(dataset_dir);

        // Verify SceneBundle + ScenePolicy integration with explicit iteration & max_cap bounds.
        const auto loaded_bundle = geosun::splat::io::read_scene_bundle_cached(dataset_dir / "scene.dat");
        ASSERT_TRUE(loaded_bundle.has_value()) << loaded_bundle.error();

        geosun::splat::core::param::TrainingParameters params1 = geosun::splat::app::default_training_parameters();
        params1.dataset.data_path = dataset_dir;
        params1.dataset.output_path = out_dir1;
        params1.dataset.output_path_explicit = true;
        params1.dataset.images = "images";
        params1.optimization.enable_eval = false;
        params1.optimization.headless = true;
        params1.optimization.use_exposure_correction = false;

        geosun::splat::io::ScenePolicyOptions policy_opts;
        policy_opts.explicit_iterations = 10;
        policy_opts.explicit_max_cap = 2000;
        ASSERT_TRUE(geosun::splat::io::apply_scene_bundle_policy(params1, **loaded_bundle, policy_opts).has_value());
        params1.optimization.iterations = 10;
        params1.optimization.max_cap = 2000;
        params1.optimization.start_refine = 5;
        params1.optimization.stop_refine = 8;
        params1.optimization.refine_every = 2;
        ASSERT_TRUE(geosun::splat::app::normalize_loaded_training_parameters(params1, /*apply_step_scaling=*/false).has_value());

        // Phase 1: Train 10 iterations and serialize checkpoint.
        {
            geosun::splat::core::Scene scene1;
            const auto load1 = geosun::splat::training::loadTrainingDataIntoScene(params1, scene1);
            ASSERT_TRUE(load1.has_value()) << load1.error();
            const auto init_model1 = geosun::splat::training::initializeTrainingModel(params1, scene1);
            ASSERT_TRUE(init_model1.has_value()) << init_model1.error();

            geosun::splat::training::Trainer trainer1(scene1);
            const auto init1 = trainer1.initialize(params1);
            ASSERT_TRUE(init1.has_value()) << init1.error();

            const auto status1 = trainer1.train();
            ASSERT_TRUE(status1.has_value()) << status1.error().detail();
            EXPECT_EQ(trainer1.get_current_iteration(), 10);
            EXPECT_TRUE(std::isfinite(trainer1.get_current_loss()));
            ASSERT_GT(trainer1.get_strategy().get_model().size(), 0);

            std::ofstream ckpt_out(ckpt_path, std::ios::binary);
            ASSERT_TRUE(ckpt_out.good());
            const auto ser = geosun::splat::training::serialize_checkpoint(
                ckpt_out, 10, trainer1.get_strategy(), params1,
                trainer1.getBilateralGrid(), trainer1.getPPISP(),
                trainer1.getCalibrationCorrection(), trainer1.getSkybox());
            ckpt_out.close();
            ASSERT_TRUE(ser.has_value()) << ser.error().detail();
            trainer1.shutdown();
        }

        // Phase 2: Resume checkpoint, train to 20 iterations, and export PLY + SOG round-trip.
        {
            geosun::splat::core::param::TrainingParameters params2 = params1;
            params2.dataset.output_path = out_dir2;
            params2.optimization.iterations = 20;
            params2.optimization.stop_refine = 16;
            params2.overrides.optimization_json = nlohmann::json{
                {"iterations", 20},
                {"stop_refine", 16},
            }.dump();
            params2.resume_checkpoint = ckpt_path;

            geosun::splat::core::Scene scene2;
            const auto load2 = geosun::splat::training::loadTrainingDataIntoScene(params2, scene2);
            ASSERT_TRUE(load2.has_value()) << load2.error();
            const auto init_model2 = geosun::splat::training::initializeTrainingModel(params2, scene2);
            ASSERT_TRUE(init_model2.has_value()) << init_model2.error();

            geosun::splat::training::Trainer trainer2(scene2);
            const auto init2 = trainer2.initialize(params2);
            ASSERT_TRUE(init2.has_value()) << init2.error();

            const auto status2 = trainer2.train();
            ASSERT_TRUE(status2.has_value()) << status2.error().detail();
            EXPECT_EQ(trainer2.get_current_iteration(), 20);
            EXPECT_TRUE(std::isfinite(trainer2.get_current_loss()));
            const auto& trained_model = trainer2.get_strategy().get_model();
            ASSERT_GT(trained_model.size(), 0);

            auto loader = geosun::splat::io::Loader::create();
            ASSERT_TRUE(loader != nullptr);

            const fs::path ply_path = out_dir2 / "micro_splat.ply";
            const auto ply_save = geosun::splat::io::save_ply(trained_model, {.output_path = ply_path, .binary = true});
            ASSERT_TRUE(ply_save.has_value()) << ply_save.error().format();
            const auto ply_load = loader->load(ply_path);
            ASSERT_TRUE(ply_load.has_value()) << ply_load.error().format();
            ASSERT_TRUE(std::holds_alternative<std::shared_ptr<geosun::splat::core::SplatData>>(ply_load->data));
            const auto& loaded_ply = *std::get<std::shared_ptr<geosun::splat::core::SplatData>>(ply_load->data);
            EXPECT_EQ(loaded_ply.size(), trained_model.size());
            EXPECT_FALSE(loaded_ply.means().has_nan());
            EXPECT_FALSE(loaded_ply.means().has_inf());

            const fs::path sog_path = out_dir2 / "micro_splat.sog";
            const auto sog_save = geosun::splat::io::save_sog(
                trained_model, {.output_path = sog_path, .kmeans_iterations = 4, .use_gpu = true});
            ASSERT_TRUE(sog_save.has_value()) << sog_save.error().format();
            const auto sog_load = loader->load(sog_path);
            ASSERT_TRUE(sog_load.has_value()) << sog_load.error().format();
            ASSERT_TRUE(std::holds_alternative<std::shared_ptr<geosun::splat::core::SplatData>>(sog_load->data));
            const auto& loaded_sog = *std::get<std::shared_ptr<geosun::splat::core::SplatData>>(sog_load->data);
            EXPECT_EQ(loaded_sog.size(), trained_model.size());
            EXPECT_FALSE(loaded_sog.means().has_nan());
            EXPECT_FALSE(loaded_sog.means().has_inf());

            trainer2.shutdown();
        }
    }

    TEST(MicroSceneE2E, ClosedBlackIndoorAppliesSolidAlphaBarrier) {
        ASSERT_TRUE(geosun::splat::core::select_cuda_device(std::nullopt, 0).has_value());
        geosun::splat::app::install_image_loader(/*use_cpu_memory=*/true);

        ScopedTempDir root("closed_black_solid_barrier");
        const fs::path dataset_dir = root.path / "dataset";
        const fs::path out_dir = root.path / "out";
        std::error_code ec;
        fs::create_directories(dataset_dir / "masks", ec);
        fs::create_directories(out_dir, ec);
        build_synthetic_colmap_dataset(dataset_dir);

        constexpr int kW = 64;
        constexpr int kH = 64;
        constexpr int kBorder = 4;
        constexpr int kNumViews = 6;
        std::vector<uint8_t> mask_pixels(static_cast<size_t>(kW * kH), 255);
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                if (x < kBorder || x >= kW - kBorder || y < kBorder || y >= kH - kBorder)
                    mask_pixels[static_cast<size_t>(y * kW + x)] = 0;
            }
        }
        for (int v = 0; v < kNumViews; ++v) {
            const fs::path mask_path = dataset_dir / "masks" / std::format("{:04d}.png", v);
            ASSERT_TRUE(geosun::splat::core::save_png(mask_path, mask_pixels.data(), kW, kH, 1, 8, 1));
        }

        {
            auto bundle = geosun::splat::io::read_scene_bundle(dataset_dir / "scene.dat");
            ASSERT_TRUE(bundle.has_value()) << bundle.error();
            bundle->flags = geosun::splat::io::SceneBundle::kFlagHasMasks |
                            geosun::splat::io::SceneBundle::kFlagHasSolidMaskBand;
            ASSERT_TRUE(geosun::splat::io::write_scene_bundle(dataset_dir / "scene.dat", *bundle).has_value());
        }

        const auto loaded_bundle = geosun::splat::io::read_scene_bundle_cached(dataset_dir / "scene.dat");
        ASSERT_TRUE(loaded_bundle.has_value()) << loaded_bundle.error();

        geosun::splat::core::param::TrainingParameters params = geosun::splat::app::default_training_parameters();
        params.dataset.data_path = dataset_dir;
        params.dataset.output_path = out_dir;
        params.dataset.output_path_explicit = true;
        params.dataset.images = "images";

        geosun::splat::io::ScenePolicyOptions policy_opts;
        policy_opts.explicit_iterations = 10;
        policy_opts.explicit_max_cap = 2000;
        ASSERT_TRUE(geosun::splat::io::apply_scene_bundle_policy(params, **loaded_bundle, policy_opts).has_value());

        params.dataset.resize_factor = 1;
        params.optimization.bg_mode = geosun::splat::core::param::BackgroundMode::Skybox;
        params.optimization.mask_mode = geosun::splat::core::param::MaskMode::SegmentAndIgnore;
        params.optimization.mask_opacity_penalty_weight = 1.0f;
        params.optimization.use_error_map = true;
        params.optimization.iterations = 10;
        params.optimization.max_cap = 2000;
        params.optimization.start_refine = 5;
        params.optimization.stop_refine = 8;
        params.optimization.refine_every = 2;
        params.optimization.enable_eval = false;
        params.optimization.headless = true;
        params.optimization.use_exposure_correction = false;
        ASSERT_TRUE(geosun::splat::app::normalize_loaded_training_parameters(params, /*apply_step_scaling=*/false).has_value());

        geosun::splat::core::Scene scene;
        const auto load_res = geosun::splat::training::loadTrainingDataIntoScene(params, scene);
        ASSERT_TRUE(load_res.has_value()) << load_res.error();
        const auto init_model = geosun::splat::training::initializeTrainingModel(params, scene);
        ASSERT_TRUE(init_model.has_value()) << init_model.error();

        geosun::splat::training::Trainer trainer(scene);
        const auto init_res = trainer.initialize(params);
        ASSERT_TRUE(init_res.has_value()) << init_res.error();
        ASSERT_NE(trainer.getSkybox(), nullptr);
        EXPECT_TRUE(trainer.getSkybox()->is_closed_black());

        const auto status = trainer.train();
        ASSERT_TRUE(status.has_value()) << status.error().detail();
        EXPECT_EQ(trainer.get_current_iteration(), 10);
        EXPECT_TRUE(std::isfinite(trainer.get_current_loss()));
        std::vector<geosun::splat::training::LossTelemetrySample> drained_samples;
        trainer.drain_loss_telemetry(drained_samples);
        ASSERT_FALSE(drained_samples.empty());
        EXPECT_EQ(drained_samples.back().iter, 10);
        EXPECT_GT(drained_samples.back().active_splats, 0);
        trainer.shutdown();

        std::ifstream diag_in(out_dir / "train_diagnostics.jsonl");
        ASSERT_TRUE(diag_in.good());
        std::string line, last_line;
        while (std::getline(diag_in, line)) {
            if (!line.empty())
                last_line = std::move(line);
        }
        ASSERT_FALSE(last_line.empty());
        const auto row = nlohmann::json::parse(last_line);
        ASSERT_TRUE(row.contains("mask_reg"));
        EXPECT_GT(row["mask_reg"].get<double>(), 1e-4);
        EXPECT_FALSE(row.contains("normal_cons"));
        // Pure photo must not double-count mask_reg: sum of all breakdown terms matches total loss.
        const double breakdown_sum =
            row["photo"].get<double>() + row["mask_reg"].get<double>() + row["grad_res"].get<double>() +
            row["depth"].get<double>() + row["normal"].get<double>() + row["color_var"].get<double>() +
            row["scale_reg"].get<double>() + row["erank_reg"].get<double>() + row["dc_reg"].get<double>() +
            row["opacity_reg"].get<double>() + row["tv_reg"].get<double>() + row["ppisp_reg"].get<double>();
        EXPECT_NEAR(breakdown_sum, row["loss"].get<double>(), 1e-4);
    }

    TEST(MicroSceneE2E, StandardAndDeliveryPolicyAndStepParity) {
        ScopedTempDir root("policy_parity");
        const fs::path data_dir = root.path / "dataset";
        const fs::path out_dir = root.path / "output";
        const fs::path cfg_path = root.path / "custom_trainer.json";
        std::error_code ec;
        fs::create_directories(data_dir, ec);

        {
            nlohmann::json opt_j = geosun::splat::core::param::OptimizationParameters::mrnf_defaults().to_json();
            opt_j["mask_mode"] = "none";
            opt_j["invert_masks"] = true;
            opt_j["mask_threshold"] = 0.4f;
            std::ofstream out(cfg_path);
            ASSERT_TRUE(out.good());
            out << opt_j.dump(2);
        }

        // Direct JSON + normalize_loaded_training_parameters synchronizes mask settings identically to CLI parsing.
        auto direct_params = geosun::splat::app::default_training_parameters();
        auto opt_res = geosun::splat::core::param::read_optim_params_from_json(cfg_path);
        ASSERT_TRUE(opt_res.has_value()) << opt_res.error();
        direct_params.optimization = *opt_res;
        ASSERT_TRUE(geosun::splat::app::normalize_loaded_training_parameters(direct_params).has_value());
        EXPECT_TRUE(direct_params.dataset.invert_masks);
        EXPECT_FLOAT_EQ(direct_params.dataset.mask_threshold, 0.4f);

        const std::string data_utf8 = geosun::splat::core::path_to_utf8(data_dir);
        const std::string out_utf8 = geosun::splat::core::path_to_utf8(out_dir);
        const std::string cfg_utf8 = geosun::splat::core::path_to_utf8(cfg_path);

        // Both headless and GUI CLI invocations with --config preserve mask settings and --gpu.
        for (const bool gui_mode : {false, true}) {
            if (!gui_mode) {
                const char* argv[] = {
                    "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(),
                    "-o", out_utf8.c_str(), "--config", cfg_utf8.c_str(), "--gpu", "0"};
                auto parsed = geosun::splat::app::parse_cli(10, argv, false);
                ASSERT_TRUE(parsed.has_value()) << parsed.error();
                ASSERT_TRUE(parsed->params != nullptr);
                EXPECT_TRUE(parsed->params->dataset.invert_masks);
                EXPECT_FLOAT_EQ(parsed->params->dataset.mask_threshold, 0.4f);
                ASSERT_TRUE(parsed->params->gpu_device.has_value());
                EXPECT_EQ(*parsed->params->gpu_device, 0);
            } else {
                const char* argv[] = {
                    "GeosunSplat.exe", "-d", data_utf8.c_str(),
                    "-o", out_utf8.c_str(), "--config", cfg_utf8.c_str(), "--gpu", "0"};
                auto parsed = geosun::splat::app::parse_cli(9, argv, true);
                ASSERT_TRUE(parsed.has_value()) << parsed.error();
                ASSERT_TRUE(parsed->params != nullptr);
                EXPECT_TRUE(parsed->params->dataset.invert_masks);
                EXPECT_FLOAT_EQ(parsed->params->dataset.mask_threshold, 0.4f);
                ASSERT_TRUE(parsed->params->gpu_device.has_value());
                EXPECT_EQ(*parsed->params->gpu_device, 0);
            }
        }

        // Fresh GUI launch without --config keeps default gpu_device unset.
        {
            const char* argv[] = {
                "GeosunSplat.exe", "-d", data_utf8.c_str(), "-o", out_utf8.c_str()};
            auto parsed = geosun::splat::app::parse_cli(5, argv, true);
            ASSERT_TRUE(parsed.has_value()) << parsed.error();
            ASSERT_TRUE(parsed->params != nullptr);
            EXPECT_FALSE(parsed->params->gpu_device.has_value());
        }

        // Invalid --gpu indices fail cleanly.
        {
            const char* bad_neg[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(),
                "-o", out_utf8.c_str(), "--gpu", "-1"};
            EXPECT_FALSE(geosun::splat::app::parse_cli(8, bad_neg, false).has_value());

            const char* bad_oob[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(),
                "-o", out_utf8.c_str(), "--gpu", "999"};
            EXPECT_FALSE(geosun::splat::app::parse_cli(8, bad_oob, false).has_value());
        }
    }

    TEST(MicroSceneE2E, SceneBundleDatasetTrainsFromTunedDefaults) {
        ScopedTempDir root("bundle_defaults");
        const fs::path data_dir = root.path / "dataset";
        const fs::path out_dir = root.path / "output";
        std::error_code ec;
        fs::create_directories(data_dir, ec);

        geosun::splat::io::SceneBundle bundle;
        bundle.flags = geosun::splat::io::SceneBundle::kFlagHasSupervision | geosun::splat::io::SceneBundle::kFlagHasDepths |
                       geosun::splat::io::SceneBundle::kFlagHasNormals | geosun::splat::io::SceneBundle::kFlagHasMasks;
        bundle.registered_images = 588;
        bundle.selected_images = 588;
        bundle.geom_point_count = 881'495;
        bundle.images.resize(2);
        bundle.images[0].name = "L/a.jpg";
        bundle.images[1].name = "R/a.jpg";
        ASSERT_TRUE(geosun::splat::io::write_scene_bundle(data_dir / "scene.dat", bundle).has_value());

        const std::string data_utf8 = geosun::splat::core::path_to_utf8(data_dir);
        const std::string out_utf8 = geosun::splat::core::path_to_utf8(out_dir);
        for (const bool gui_mode : {false, true}) {
            std::vector<const char*> argv = {"GeosunSplat.exe"};
            if (!gui_mode)
                argv.push_back("--headless");
            for (const char* a : {"-d", data_utf8.c_str(), "-o", out_utf8.c_str(), "--max-cap", "2600000"})
                argv.push_back(a);
            auto parsed = geosun::splat::app::parse_cli(static_cast<int>(argv.size()), argv.data(), gui_mode);
            ASSERT_TRUE(parsed.has_value()) << parsed.error();
            const auto& p = *parsed->params;
            // Tuned baseline is the trainer default, not a dataset-dependent template.
            EXPECT_EQ(p.dataset.resize_factor, 2);
            EXPECT_TRUE(p.optimization.use_depth_loss);
            EXPECT_TRUE(p.optimization.use_normal_loss);
            EXPECT_EQ(p.optimization.mask_mode, geosun::splat::core::param::MaskMode::SegmentAndIgnore);
            EXPECT_EQ(p.optimization.bg_mode, geosun::splat::core::param::BackgroundMode::Skybox);
            EXPECT_EQ(p.optimization.sb_lobes, 2);
            // scene_policy adapts the schedule to the scene: 30000 * (588 / 550)^0.6 -> 31000.
            EXPECT_EQ(p.optimization.iterations, 31'000u);
            EXPECT_EQ(p.optimization.max_cap, 2'600'000);
        }
    }

    TEST(MicroSceneE2E, OomPolicyMrnfAutoAndGpuSelection) {
        using geosun::splat::core::param::OptimizationParameters;
        using geosun::splat::training::TrainerOomPolicyTestAccess;

        // 1. Single-source MRNF auto formulas and resolve_mrnf_capacity_defaults() parity.
        for (const int cap : {500'000, 1'000'000, 2'500'000, 5'000'000, 10'000'000}) {
            auto opt = OptimizationParameters::mrnf_defaults();
            opt.max_cap = cap;
            opt.shs_lr = -1.0f;
            opt.grow_fraction = -1.0f;
            opt.resolve_mrnf_capacity_defaults();
            EXPECT_FLOAT_EQ(opt.shs_lr, OptimizationParameters::auto_mrnf_shs_lr(cap));
            EXPECT_FLOAT_EQ(opt.grow_fraction, OptimizationParameters::auto_mrnf_grow_fraction(cap));
        }
        EXPECT_NEAR(OptimizationParameters::auto_mrnf_shs_lr(1'000'000), 0.005f, 1e-6f);
        EXPECT_NEAR(OptimizationParameters::auto_mrnf_grow_fraction(1'000'000), 0.0758f, 1e-5f);
        EXPECT_NEAR(OptimizationParameters::auto_mrnf_grow_fraction(5'000'000), 0.12f, 1e-5f);

        // 2. CUDA device selection: auto pick & invalid rejection without state mutation.
        const auto auto_sel = geosun::splat::core::select_cuda_device(std::nullopt, 0);
        ASSERT_TRUE(auto_sel.has_value()) << auto_sel.error().detail();
        EXPECT_GE(auto_sel->device_count, 1);
        EXPECT_EQ(geosun::splat::core::active_cuda_device(), auto_sel->device_id);

        const auto oob_sel = geosun::splat::core::select_cuda_device(9999, 0);
        ASSERT_FALSE(oob_sel.has_value());
        EXPECT_EQ(oob_sel.error().code(), geosun::splat::ErrorCode::InvalidArgument);
        EXPECT_EQ(geosun::splat::core::active_cuda_device(), auto_sel->device_id);

        const auto neg_sel = geosun::splat::core::select_cuda_device(-1, 0);
        ASSERT_FALSE(neg_sel.has_value());
        EXPECT_EQ(neg_sel.error().code(), geosun::splat::ErrorCode::InvalidArgument);
        EXPECT_EQ(geosun::splat::core::active_cuda_device(), auto_sel->device_id);

        // 3. OOM retry / step classification policy.
        const auto oom_err = geosun::splat::make_error(geosun::splat::ErrorInit{
            .code = geosun::splat::ErrorCode::ResourceExhausted,
            .domain = geosun::splat::ErrorDomain::CUDA,
            .user_message = "out of memory",
            .detection = LFS_SOURCE_SITE_CURRENT(),
        });
        const auto internal_err = geosun::splat::make_error(geosun::splat::ErrorInit{
            .code = geosun::splat::ErrorCode::Internal,
            .domain = geosun::splat::ErrorDomain::Training,
            .user_message = "internal error",
            .detection = LFS_SOURCE_SITE_CURRENT(),
        });

        using Stamp = TrainerOomPolicyTestAccess::MutationStamp;
        using Phase = TrainerOomPolicyTestAccess::StepPhase;
        using Retry = TrainerOomPolicyTestAccess::RetryDecision;
        using Recovery = TrainerOomPolicyTestAccess::StepOomRecovery;

        const Stamp fwd_stamp{1, 0, Phase::Forward, false, false};
        EXPECT_EQ(TrainerOomPolicyTestAccess::classify_forward_retry(oom_err, fwd_stamp, 1),
                  Retry::RetryForwardOnce);
        EXPECT_EQ(TrainerOomPolicyTestAccess::classify_forward_retry(oom_err, fwd_stamp, 2),
                  Retry::DoNotRetry);
        EXPECT_EQ(TrainerOomPolicyTestAccess::classify_forward_retry(internal_err, fwd_stamp, 1),
                  Retry::DoNotRetry);

        EXPECT_EQ(TrainerOomPolicyTestAccess::classify_step_oom(internal_err, fwd_stamp),
                  Recovery::Fail);
        EXPECT_EQ(TrainerOomPolicyTestAccess::classify_step_oom(oom_err, fwd_stamp),
                  Recovery::RetryIteration);
        EXPECT_EQ(TrainerOomPolicyTestAccess::classify_step_oom(
                      oom_err, Stamp{1, 1, Phase::Forward, true, false}),
                  Recovery::SkipRest);
        EXPECT_EQ(TrainerOomPolicyTestAccess::classify_step_oom(
                      oom_err, Stamp{1, 1, Phase::Forward, false, true}),
                  Recovery::SkipRest);
        EXPECT_EQ(TrainerOomPolicyTestAccess::classify_step_oom(
                      oom_err, Stamp{1, 1, Phase::OptimizerCommit, true, false}),
                  Recovery::Fail);
        EXPECT_EQ(TrainerOomPolicyTestAccess::classify_step_oom(
                      oom_err, Stamp{1, 1, Phase::RefinementCommit, true, false}),
                  Recovery::Fail);
    }

} // namespace
