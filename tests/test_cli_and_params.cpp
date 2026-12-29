/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/cli_parser.hpp"
#include "app/headless_run_coordinator.hpp"
#include "core/executable_path.hpp"
#include "core/logger.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"
#include "io/scene_bundle.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

    namespace fs = std::filesystem;

    struct ScopedTempDir {
        fs::path path;

        explicit ScopedTempDir(const std::string& tag) {
            const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
            path = fs::temp_directory_path() / ("geosunsplat_cli_test_" + tag + "_" + std::to_string(ticks));
            std::error_code ec;
            fs::create_directories(path, ec);
        }

        ~ScopedTempDir() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    };

    TEST(CliAndParamsTest, VersionAndHelpDoNotInitializeLoggerOrCreateLogsDir) {
        geosun::splat::core::Logger::get().reset_for_testing();
        const auto exe_dir = geosun::splat::core::getExecutableDir();
        const auto logs_dir = exe_dir / "logs";
        std::error_code ec;
        const bool existed_before = fs::exists(logs_dir, ec);

        {
            const char* argv[] = {"GeosunSplat.exe", "--version"};
            auto res = geosun::splat::app::parse_cli(2, argv, true);
            ASSERT_TRUE(res.has_value());
            EXPECT_EQ(res->mode, geosun::splat::app::AppMode::Version);
            EXPECT_FALSE(geosun::splat::core::Logger::get().is_ready());
        }

        {
            const char* argv[] = {"GeosunSplat.exe", "--help"};
            auto res = geosun::splat::app::parse_cli(2, argv, true);
            ASSERT_TRUE(res.has_value());
            EXPECT_EQ(res->mode, geosun::splat::app::AppMode::Help);
            EXPECT_NE(res->help_text.find("Geosun Splat"), std::string::npos);
            EXPECT_EQ(res->help_text.find("LichtFeld"), std::string::npos);
            EXPECT_EQ(res->help_text.find(".licht"), std::string::npos);
            EXPECT_NE(res->help_text.find("auto (1), 1, 2, 4, 8 (default: 2)"), std::string::npos);
            EXPECT_FALSE(geosun::splat::core::Logger::get().is_ready());
        }

        if (!existed_before) {
            EXPECT_FALSE(fs::exists(logs_dir, ec));
        }
    }

    TEST(CliAndParamsTest, GeosunSplatExeDefaultsToGuiAndSupportsHeadlessFlag) {
        ScopedTempDir root("headless");
        const auto data_dir = root.path / "data";
        const auto out_dir = root.path / "out";
        std::error_code ec;
        fs::create_directories(data_dir, ec);

        {
            const char* argv[] = {"GeosunSplat.exe"};
            auto res = geosun::splat::app::parse_cli(1, argv, true);
            ASSERT_TRUE(res.has_value());
            EXPECT_EQ(res->mode, geosun::splat::app::AppMode::Gui);
        }

        {
            const std::string data_utf8 = geosun::splat::core::path_to_utf8(data_dir);
            const std::string out_utf8 = geosun::splat::core::path_to_utf8(out_dir);
            const char* argv[] = {"GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str()};
            auto res = geosun::splat::app::parse_cli(6, argv, true);
            ASSERT_TRUE(res.has_value());
            EXPECT_EQ(res->mode, geosun::splat::app::AppMode::HeadlessTrain);
            EXPECT_EQ(res->output_path, out_dir);
            EXPECT_TRUE(res->output_path_explicit);
        }
    }

    TEST(CliAndParamsTest, RejectsInvalidFlagsAndUnsupportedFiles) {
        ScopedTempDir root("reject");
        const auto bogus_file = root.path / "project.licht";
        {
            std::ofstream ofs(bogus_file, std::ios::binary);
            ofs << "dummy";
        }
        const std::string bogus_utf8 = geosun::splat::core::path_to_utf8(bogus_file);
        {
            const char* argv[] = {"GeosunSplat.exe", bogus_utf8.c_str()};
            auto res = geosun::splat::app::parse_cli(2, argv, true);
            EXPECT_FALSE(res.has_value());
        }
        {
            const char* argv[] = {"GeosunSplat.exe", "--unknown-cli-flag"};
            auto res = geosun::splat::app::parse_cli(2, argv, true);
            EXPECT_FALSE(res.has_value());
        }
    }

    TEST(CliAndParamsTest, DoesNotAutoDiscoverLegacyTrainerJsonInDataDir) {
        ScopedTempDir root("no_auto_trainer_json");
        const auto data_dir = root.path / "dataset";
        const auto out_dir = root.path / "output";
        std::error_code ec;
        fs::create_directories(data_dir, ec);

        {
            nlohmann::json cfg = {
                {"optimization",
                 {
                     {"iterations", 12345},
                     {"max_cap", 1500000},
                     {"color_variance_weight", 0.25},
                 }},
            };
            std::ofstream ofs(data_dir / "trainer.json", std::ios::binary);
            ofs << cfg.dump(2);
        }

        const auto defaults = geosun::splat::core::param::OptimizationParameters::mrnf_defaults();
        const std::string data_utf8 = geosun::splat::core::path_to_utf8(data_dir);
        const std::string out_utf8 = geosun::splat::core::path_to_utf8(out_dir);

        // Without scene.dat: ignores trainer.json and uses mrnf_defaults().
        {
            const char* argv[] = {"GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str()};
            auto res = geosun::splat::app::parse_cli(6, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            ASSERT_TRUE(res->params != nullptr);
            EXPECT_TRUE(res->config_path.empty());
            EXPECT_EQ(res->params->optimization.iterations, defaults.iterations);
            EXPECT_EQ(res->params->optimization.max_cap, defaults.max_cap);
            EXPECT_FLOAT_EQ(res->params->optimization.color_variance_weight, defaults.color_variance_weight);
        }

        // With scene.dat: still ignores trainer.json and adapts from scene_policy.
        geosun::splat::io::SceneBundle bundle;
        bundle.flags = geosun::splat::io::SceneBundle::kFlagHasSupervision |
                       geosun::splat::io::SceneBundle::kFlagHasMasks;
        bundle.registered_images = 588;
        bundle.selected_images = 588;
        bundle.geom_point_count = 881'495;
        ASSERT_TRUE(geosun::splat::io::write_scene_bundle(data_dir / "scene.dat", bundle).has_value());

        {
            const char* argv[] = {"GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str()};
            auto res = geosun::splat::app::parse_cli(6, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            ASSERT_TRUE(res->params != nullptr);
            EXPECT_TRUE(res->config_path.empty());
            EXPECT_EQ(res->params->optimization.iterations, 31'000u);
            EXPECT_EQ(res->params->optimization.max_cap, 2'600'000);
            EXPECT_FLOAT_EQ(res->params->optimization.color_variance_weight, defaults.color_variance_weight);
        }
    }

    TEST(CliAndParamsTest, PartialConfigExplicitKeysWinOverScenePolicyWhileOmittedKeysAdapt) {
        ScopedTempDir root("partial_config_policy");
        const auto data_dir = root.path / "dataset";
        const auto out_dir = root.path / "output";
        const auto cfg_path = root.path / "partial.json";
        std::error_code ec;
        fs::create_directories(data_dir, ec);

        geosun::splat::io::SceneBundle bundle;
        bundle.flags = geosun::splat::io::SceneBundle::kFlagHasSupervision |
                       geosun::splat::io::SceneBundle::kFlagHasDepths |
                       geosun::splat::io::SceneBundle::kFlagHasNormals |
                       geosun::splat::io::SceneBundle::kFlagHasMasks |
                       geosun::splat::io::SceneBundle::kFlagHasCropbox;
        bundle.registered_images = 588;
        bundle.selected_images = 588;
        bundle.geom_point_count = 881'495;
        bundle.cropbox = {-10.0, -20.0, -5.0, 15.0, 25.0, 12.0};
        ASSERT_TRUE(geosun::splat::io::write_scene_bundle(data_dir / "scene.dat", bundle).has_value());

        {
            nlohmann::json cfg = {
                {"iterations", 12000},
                {"use_depth_loss", false},
                {"color_variance_weight", 0.09},
                {"gut_vis_opacity_entropy_reg", 0.25},
                {"sky_nullspace_reg", 0.075},
            };
            std::ofstream ofs(cfg_path, std::ios::binary);
            ofs << cfg.dump(2);
        }

        const std::string data_utf8 = geosun::splat::core::path_to_utf8(data_dir);
        const std::string out_utf8 = geosun::splat::core::path_to_utf8(out_dir);
        const std::string cfg_utf8 = geosun::splat::core::path_to_utf8(cfg_path);
        const std::array<float, 6> expected_box{-10.0f, -20.0f, -5.0f, 15.0f, 25.0f, 12.0f};

        // Partial --config wins for explicit keys; omitted max_cap and cropbox still adapt from scene.dat.
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--config", cfg_utf8.c_str()};
            auto res = geosun::splat::app::parse_cli(8, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            ASSERT_TRUE(res->params != nullptr);
            EXPECT_EQ(res->params->optimization.iterations, 12000u);
            EXPECT_FALSE(res->params->optimization.use_depth_loss);
            EXPECT_TRUE(res->params->optimization.use_normal_loss);
            EXPECT_FLOAT_EQ(res->params->optimization.color_variance_weight, 0.09f);
            EXPECT_FLOAT_EQ(res->params->optimization.gut_vis_opacity_entropy_reg, 0.25f);
            EXPECT_FLOAT_EQ(res->params->optimization.sky_nullspace_reg, 0.075f);
            EXPECT_EQ(res->params->optimization.max_cap, 2'600'000);
            ASSERT_TRUE(res->params->cropbox.has_value());
            EXPECT_EQ(*res->params->cropbox, expected_box);
        }

        // Explicit CLI -i beats --config while remaining config keys and scene_policy adaptations persist.
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--config", cfg_utf8.c_str(), "-i", "8000"};
            auto res = geosun::splat::app::parse_cli(10, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            ASSERT_TRUE(res->params != nullptr);
            EXPECT_EQ(res->params->optimization.iterations, 8000u);
            EXPECT_FALSE(res->params->optimization.use_depth_loss);
            EXPECT_FLOAT_EQ(res->params->optimization.color_variance_weight, 0.09f);
            EXPECT_EQ(res->params->optimization.max_cap, 2'600'000);
            ASSERT_TRUE(res->params->cropbox.has_value());
            EXPECT_EQ(*res->params->cropbox, expected_box);
        }

        // Positional .json config still works explicitly.
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                cfg_utf8.c_str()};
            auto res = geosun::splat::app::parse_cli(7, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            ASSERT_TRUE(res->params != nullptr);
            EXPECT_EQ(res->config_path, cfg_path);
            EXPECT_EQ(res->params->optimization.iterations, 12000u);
            EXPECT_FALSE(res->params->optimization.use_depth_loss);
            EXPECT_FLOAT_EQ(res->params->optimization.color_variance_weight, 0.09f);
        }
    }

    TEST(CliAndParamsTest, NoDepthLossAndNoNormalLossFlagsDisableDefaults) {
        ScopedTempDir root("no_geom_loss_flags");
        const auto data_dir = root.path / "dataset";
        const auto out_dir = root.path / "output";
        std::error_code ec;
        fs::create_directories(data_dir, ec);

        geosun::splat::io::SceneBundle bundle;
        bundle.flags = geosun::splat::io::SceneBundle::kFlagHasSupervision |
                       geosun::splat::io::SceneBundle::kFlagHasDepths |
                       geosun::splat::io::SceneBundle::kFlagHasNormals;
        bundle.registered_images = 550;
        bundle.selected_images = 550;
        bundle.geom_point_count = 1'000'000;
        ASSERT_TRUE(geosun::splat::io::write_scene_bundle(data_dir / "scene.dat", bundle).has_value());

        const std::string data_utf8 = geosun::splat::core::path_to_utf8(data_dir);
        const std::string out_utf8 = geosun::splat::core::path_to_utf8(out_dir);

        {
            const char* argv[] = {"GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str()};
            auto res = geosun::splat::app::parse_cli(6, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            EXPECT_TRUE(res->params->optimization.use_depth_loss);
            EXPECT_TRUE(res->params->optimization.use_normal_loss);
        }
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--no-depth-loss"};
            auto res = geosun::splat::app::parse_cli(7, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            EXPECT_FALSE(res->params->optimization.use_depth_loss);
            EXPECT_TRUE(res->params->optimization.use_normal_loss);
        }
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--no-normal-loss"};
            auto res = geosun::splat::app::parse_cli(7, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            EXPECT_TRUE(res->params->optimization.use_depth_loss);
            EXPECT_FALSE(res->params->optimization.use_normal_loss);
        }
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--no-depth-loss", "--no-normal-loss"};
            auto res = geosun::splat::app::parse_cli(8, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            EXPECT_FALSE(res->params->optimization.use_depth_loss);
            EXPECT_FALSE(res->params->optimization.use_normal_loss);
        }
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--use-depth-loss", "--no-depth-loss"};
            EXPECT_FALSE(geosun::splat::app::parse_cli(8, argv, true).has_value());
        }
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--use-normal-loss", "--no-normal-loss"};
            EXPECT_FALSE(geosun::splat::app::parse_cli(8, argv, true).has_value());
        }
    }

    TEST(CliAndParamsTest, EvalMaskConvergedToMasksFolderAndCropboxAccepted) {
        ScopedTempDir root("eval_mask_cropbox");
        const auto data_dir = root.path / "dataset";
        const auto out_dir = root.path / "output";
        const auto masks_dir = root.path / "eval_masks";
        std::error_code ec;
        fs::create_directories(data_dir, ec);
        fs::create_directories(masks_dir, ec);

        const std::string data_utf8 = geosun::splat::core::path_to_utf8(data_dir);
        const std::string out_utf8 = geosun::splat::core::path_to_utf8(out_dir);
        const std::string mask_spec = "masks:" + geosun::splat::core::path_to_utf8(masks_dir);

        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--eval", "--eval-mask", mask_spec.c_str(), "--eval-mask-report", "mask,unmasked,inverted"};
            auto res = geosun::splat::app::parse_cli(11, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            EXPECT_TRUE(res->params->optimization.enable_eval);
            EXPECT_TRUE(geosun::splat::core::param::is_eval_mask_folder(res->params->optimization.eval_mask));
            EXPECT_EQ(res->params->optimization.eval_mask_report, "mask,unmasked,inverted");
        }
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--eval", "--eval-mask", "none"};
            auto res = geosun::splat::app::parse_cli(9, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            EXPECT_TRUE(res->params->optimization.eval_mask.empty());
            EXPECT_TRUE(res->params->optimization.eval_mask_report.empty());
        }
        for (const char* rejected_spec : {
                 "bbox:0,0,0,1,1,1", "cropbox", "mesh:scene.obj",
                 "splat:model.ply", "points:cloud.ply", "depth:d.png"}) {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--eval", "--eval-mask", rejected_spec};
            EXPECT_FALSE(geosun::splat::app::parse_cli(9, argv, true).has_value())
                << "Expected --eval-mask rejection for: " << rejected_spec;
        }
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--eval", "--eval-mask-report", "mask"};
            EXPECT_FALSE(geosun::splat::app::parse_cli(9, argv, true).has_value());
        }
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--cropbox", "-1,-2,-3,4,5,6", "--cropbox-rotation", "1,2,3", "--crop"};
            auto res = geosun::splat::app::parse_cli(11, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            ASSERT_TRUE(res->params->cropbox.has_value());
            EXPECT_EQ(*res->params->cropbox, (std::array<float, 6>{-1.0f, -2.0f, -3.0f, 4.0f, 5.0f, 6.0f}));
            ASSERT_TRUE(res->params->cropbox_rotation.has_value());
            EXPECT_EQ(*res->params->cropbox_rotation, (std::array<float, 3>{1.0f, 2.0f, 3.0f}));
            EXPECT_TRUE(res->params->optimization.crop_to_cropbox);
        }
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--crop"};
            EXPECT_FALSE(geosun::splat::app::parse_cli(7, argv, true).has_value());
        }
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--cropbox-rotation", "1,2,3"};
            EXPECT_FALSE(geosun::splat::app::parse_cli(8, argv, true).has_value());
        }
    }

    TEST(CliAndParamsTest, GrowthExchangeJsonRoundTripAndCliFlagsRemoved) {
        EXPECT_TRUE(geosun::splat::core::param::OptimizationParameters::mrnf_defaults().growth_exchange);

        ScopedTempDir root("growth_exchange");
        const auto data_dir = root.path / "dataset";
        const auto out_dir = root.path / "output";
        const auto cfg_path = root.path / "growth.json";
        std::error_code ec;
        fs::create_directories(data_dir, ec);

        {
            auto opt = geosun::splat::core::param::OptimizationParameters::mrnf_defaults();
            opt.growth_exchange = false;
            nlohmann::json cfg;
            cfg["optimization"] = opt.to_json();
            std::ofstream ofs(cfg_path, std::ios::binary);
            ofs << cfg.dump(2);
        }

        const std::string data_utf8 = geosun::splat::core::path_to_utf8(data_dir);
        const std::string out_utf8 = geosun::splat::core::path_to_utf8(out_dir);
        const std::string cfg_utf8 = geosun::splat::core::path_to_utf8(cfg_path);

        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--config", cfg_utf8.c_str()};
            auto res = geosun::splat::app::parse_cli(8, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            ASSERT_TRUE(res->params != nullptr);
            EXPECT_FALSE(res->params->optimization.growth_exchange);
        }
        {
            const char* argv[] = {"GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                                  "--growth-exchange"};
            EXPECT_FALSE(geosun::splat::app::parse_cli(7, argv, true).has_value());
        }
        {
            const char* argv[] = {"GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                                  "--no-growth-exchange"};
            EXPECT_FALSE(geosun::splat::app::parse_cli(7, argv, true).has_value());
        }
    }

    TEST(CliAndParamsTest, ExportOptionsJsonCliAndValidation) {
        // Default values and missing-key backward compatibility
        {
            const auto def = geosun::splat::core::param::OptimizationParameters::mrnf_defaults();
            EXPECT_TRUE(def.export_background);
            EXPECT_TRUE(def.sb_strip_on_export);

            nlohmann::json legacy_json = geosun::splat::core::param::OptimizationParameters::mrnf_defaults().to_json();
            legacy_json.erase("export_background");
            legacy_json.erase("sb_strip_on_export");
            const auto loaded = geosun::splat::core::param::OptimizationParameters::from_json(legacy_json);
            EXPECT_TRUE(loaded.export_background);
            EXPECT_TRUE(loaded.sb_strip_on_export);
        }

        // JSON round-trip
        {
            auto opt = geosun::splat::core::param::OptimizationParameters::mrnf_defaults();
            opt.export_background = false;
            opt.sb_strip_on_export = true;
            EXPECT_TRUE(opt.validate().empty());

            const auto parsed = geosun::splat::core::param::OptimizationParameters::from_json(opt.to_json());
            EXPECT_FALSE(parsed.export_background);
            EXPECT_TRUE(parsed.sb_strip_on_export);
        }

        ScopedTempDir root("export_cli");
        const auto data_dir = root.path / "dataset";
        const auto out_dir = root.path / "output";
        const auto cfg_path = root.path / "export_cfg.json";
        std::error_code ec;
        fs::create_directories(data_dir, ec);

        {
            auto opt = geosun::splat::core::param::OptimizationParameters::mrnf_defaults();
            opt.sb_strip_on_export = false;
            opt.export_background = false;
            nlohmann::json cfg;
            cfg["optimization"] = opt.to_json();
            std::ofstream ofs(cfg_path, std::ios::binary);
            ofs << cfg.dump(2);
        }

        const std::string data_utf8 = geosun::splat::core::path_to_utf8(data_dir);
        const std::string out_utf8 = geosun::splat::core::path_to_utf8(out_dir);
        const std::string cfg_utf8 = geosun::splat::core::path_to_utf8(cfg_path);

        // Explicit --config sets sb_strip_on_export; CLI --export-background overrides JSON.
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--config", cfg_utf8.c_str(), "--export-background"};
            auto res = geosun::splat::app::parse_cli(9, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            ASSERT_TRUE(res->params != nullptr);
            EXPECT_TRUE(res->params->optimization.export_background);
            EXPECT_FALSE(res->params->optimization.sb_strip_on_export);
        }

        // Negative flag and mutual exclusion
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--no-export-background"};
            auto res = geosun::splat::app::parse_cli(7, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            EXPECT_FALSE(res->params->optimization.export_background);
        }
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--export-background", "--no-export-background"};
            EXPECT_FALSE(geosun::splat::app::parse_cli(8, argv, true).has_value());
        }
        // Dropped CLI flags for SB stripping are rejected.
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--sb-strip-on-export"};
            EXPECT_FALSE(geosun::splat::app::parse_cli(7, argv, true).has_value());
        }
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--no-sb-strip-on-export"};
            EXPECT_FALSE(geosun::splat::app::parse_cli(7, argv, true).has_value());
        }
    }

    TEST(CliAndParamsTest, ParsesSdkHeadlessControlFlagsAndNamedCancelEvent) {
        ScopedTempDir root("sdk_flags");
        const auto data_dir = root.path / "dataset";
        const auto out_dir = root.path / "output";
        const auto progress_path = root.path / "progress.jsonl";
        std::error_code ec;
        fs::create_directories(data_dir, ec);

        const std::string data_utf8 = geosun::splat::core::path_to_utf8(data_dir);
        const std::string out_utf8 = geosun::splat::core::path_to_utf8(out_dir);
        const std::string prog_utf8 = geosun::splat::core::path_to_utf8(progress_path);
        const std::string event_name =
            "Local\\geosunsplat_test_cancel_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());

        const char* argv[] = {
            "GeosunSplat.exe",
            "--headless",
            "-d",
            data_utf8.c_str(),
            "-o",
            out_utf8.c_str(),
            "--cancel-event",
            event_name.c_str(),
            "--progress-file",
            prog_utf8.c_str(),
            "--export-background-variants",
            "--skip-export-on-cancel",
        };
        auto res = geosun::splat::app::parse_cli(12, argv, true);
        ASSERT_TRUE(res.has_value()) << res.error();
        ASSERT_TRUE(res->params != nullptr);
        EXPECT_EQ(res->params->cancel_event_name, event_name);
        EXPECT_EQ(res->params->progress_file, progress_path);
        EXPECT_TRUE(res->params->export_background_variants);
        EXPECT_TRUE(res->params->skip_export_on_cancel);

#ifdef _WIN32
        geosun::splat::app::HeadlessRunCoordinator coordinator(event_name);
        EXPECT_FALSE(coordinator.interrupted());
        EXPECT_FALSE(coordinator.cancelled_by_event());

        const int wide_len = MultiByteToWideChar(
            CP_UTF8, 0, event_name.data(), static_cast<int>(event_name.size()), nullptr, 0);
        ASSERT_GT(wide_len, 0);
        std::wstring wide_name(static_cast<size_t>(wide_len), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, event_name.data(), static_cast<int>(event_name.size()),
                            wide_name.data(), wide_len);
        HANDLE evt = OpenEventW(EVENT_MODIFY_STATE, FALSE, wide_name.c_str());
        ASSERT_NE(evt, nullptr);
        EXPECT_TRUE(SetEvent(evt));
        CloseHandle(evt);

        for (int i = 0; i < 100 && !coordinator.stop_token().stop_requested(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        EXPECT_TRUE(coordinator.stop_token().stop_requested());
        EXPECT_TRUE(coordinator.cancelled_by_event());
        EXPECT_TRUE(coordinator.interrupted());
        EXPECT_EQ(coordinator.interrupted_exit_code(), 130);
#endif
    }

    TEST(CliAndParamsTest, ValueOnlyGeometryGradJsonRoundTripAndCliFlagsRemoved) {
        EXPECT_TRUE(geosun::splat::core::param::OptimizationParameters::mrnf_defaults().value_only_geometry_grad);

        ScopedTempDir root("value_only_geom");
        const auto data_dir = root.path / "dataset";
        const auto out_dir = root.path / "output";
        const auto cfg_path = root.path / "value_only_geom.json";
        std::error_code ec;
        fs::create_directories(data_dir, ec);

        {
            auto opt = geosun::splat::core::param::OptimizationParameters::mrnf_defaults();
            opt.value_only_geometry_grad = false;
            nlohmann::json cfg;
            cfg["optimization"] = opt.to_json();
            std::ofstream ofs(cfg_path, std::ios::binary);
            ofs << cfg.dump(2);
        }

        const std::string data_utf8 = geosun::splat::core::path_to_utf8(data_dir);
        const std::string out_utf8 = geosun::splat::core::path_to_utf8(out_dir);
        const std::string cfg_utf8 = geosun::splat::core::path_to_utf8(cfg_path);

        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--config", cfg_utf8.c_str()};
            auto res = geosun::splat::app::parse_cli(8, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            ASSERT_TRUE(res->params != nullptr);
            EXPECT_FALSE(res->params->optimization.value_only_geometry_grad);
        }
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--value-only-geometry-grad"};
            EXPECT_FALSE(geosun::splat::app::parse_cli(7, argv, true).has_value());
        }
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--no-value-only-geometry-grad"};
            EXPECT_FALSE(geosun::splat::app::parse_cli(7, argv, true).has_value());
        }
    }

    TEST(CliAndParamsTest, MaxScreenShareDefaultIs008) {
        EXPECT_FLOAT_EQ(geosun::splat::core::param::OptimizationParameters{}.max_screen_share, 0.08f);
        EXPECT_FLOAT_EQ(geosun::splat::core::param::OptimizationParameters::mrnf_defaults().max_screen_share, 0.08f);
    }

    TEST(CliAndParamsTest, TrainingLocksSh0AndDeliveryRejectsRemovedFlags) {
        ScopedTempDir root("m1b_removed_flags");
        const auto data_dir = root.path / "dataset";
        const auto out_dir = root.path / "output";
        std::error_code ec;
        fs::create_directories(data_dir, ec);
        const std::string data_utf8 = geosun::splat::core::path_to_utf8(data_dir);
        const std::string out_utf8 = geosun::splat::core::path_to_utf8(out_dir);

        auto expect_rejected = [&](const std::vector<const char*>& extra, const char* label) {
            std::vector<const char*> argv = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str()};
            argv.insert(argv.end(), extra.begin(), extra.end());
            auto res = geosun::splat::app::parse_cli(static_cast<int>(argv.size()), argv.data(), true);
            EXPECT_FALSE(res.has_value()) << "Expected CLI rejection for: " << label;
        };

        expect_rejected({"--sh-degree", "3"}, "--sh-degree 3");
        expect_rejected({"--sh-degree-interval", "500"}, "--sh-degree-interval 500");
        expect_rejected({"--strategy", "mcmc"}, "--strategy mcmc");
        expect_rejected({"--use-normal-bilateral-grid"}, "--use-normal-bilateral-grid");
        expect_rejected({"--enable-sparsity"}, "--enable-sparsity");
        expect_rejected({"--colors-only"}, "--colors-only");
        expect_rejected({"--undistort"}, "--undistort");
        expect_rejected({"--bg-modulation"}, "--bg-modulation");
        expect_rejected({"--bg-mode", "modulation"}, "--bg-mode modulation");
        expect_rejected({"--eval-green-infill"}, "--eval-green-infill");
        expect_rejected({"--export-sh-degree", "0"}, "--export-sh-degree 0");
        expect_rejected({"--no-gut"}, "--no-gut");
        expect_rejected({"--gut"}, "--gut");
        expect_rejected({"--random"}, "--random");
        expect_rejected({"--enable-mip"}, "--enable-mip");
        expect_rejected({"--ppisp"}, "--ppisp");
        expect_rejected({"--bilateral-grid"}, "--bilateral-grid");
        expect_rejected({"--timelapse-every", "100"}, "--timelapse-every 100");
        expect_rejected({"--centralize", "by_pointcloud"}, "--centralize by_pointcloud");
        expect_rejected({"--normal-consistency-weight", "0.1"}, "--normal-consistency-weight 0.1");
        expect_rejected({"--normal-flatten-weight", "0.1"}, "--normal-flatten-weight 0.1");
        expect_rejected({"--bg-mode", "image"}, "--bg-mode image");
        expect_rejected({"--bg-mode", "random"}, "--bg-mode random");
        expect_rejected({"--mask-mode", "segment"}, "--mask-mode segment");
        expect_rejected({"--mask-mode", "alpha_consistent"}, "--mask-mode alpha_consistent");
        // Granular internal hyperparameters dropped in P6 CLI convergence (configurable via --config JSON / GUI).
        expect_rejected({"--sb-lobes", "2"}, "--sb-lobes 2");
        expect_rejected({"--sb-params-lr", "0.002"}, "--sb-params-lr 0.002");
        expect_rejected({"--sb-color-reg", "0.1"}, "--sb-color-reg 0.1");
        expect_rejected({"--sb-chroma-reg", "0.5"}, "--sb-chroma-reg 0.5");
        expect_rejected({"--sb-min-beta", "0.2"}, "--sb-min-beta 0.2");
        expect_rejected({"--sb-start-iter", "300"}, "--sb-start-iter 300");
        expect_rejected({"--morton-reorder-interval", "500"}, "--morton-reorder-interval 500");
        expect_rejected({"--min-opacity", "0.01"}, "--min-opacity 0.01");
        expect_rejected({"--cropbox-lr-scale", "0.2"}, "--cropbox-lr-scale 0.2");
        expect_rejected({"--cropbox-loss-weight", "0.1"}, "--cropbox-loss-weight 0.1");
        expect_rejected({"--cropbox-growth-inside", "0.8"}, "--cropbox-growth-inside 0.8");
        expect_rejected({"--thin-structure-weight", "0.5"}, "--thin-structure-weight 0.5");
        expect_rejected({"--late-lr-anneal", "0.5"}, "--late-lr-anneal 0.5");
        expect_rejected({"--gradient-loss-weight", "1.0"}, "--gradient-loss-weight 1.0");
        expect_rejected({"--densify-structure-weight", "0.5"}, "--densify-structure-weight 0.5");
        expect_rejected({"--color-variance-weight", "0.05"}, "--color-variance-weight 0.05");
        expect_rejected({"--color-variance-warmup-iters", "500"}, "--color-variance-warmup-iters 500");
        expect_rejected({"--opacity-decay-rendered-only"}, "--opacity-decay-rendered-only");
        expect_rejected({"--no-opacity-decay-rendered-only"}, "--no-opacity-decay-rendered-only");
        expect_rejected({"--no-error-map"}, "--no-error-map");
        expect_rejected({"--densify-error-map", "ssim"}, "--densify-error-map ssim");
        expect_rejected({"--max-screen-share", "0.1"}, "--max-screen-share 0.1");
        expect_rejected({"--screen-share-penalty", "1.0"}, "--screen-share-penalty 1.0");
        expect_rejected({"--vis-opacity-entropy-reg", "0.5"}, "--vis-opacity-entropy-reg 0.5");
        expect_rejected({"--gut-vis-opacity-entropy-reg", "0.5"}, "--gut-vis-opacity-entropy-reg 0.5");
        expect_rejected({"--sky-nullspace-reg", "0.05"}, "--sky-nullspace-reg 0.05");
        expect_rejected({"--no-edge-map"}, "--no-edge-map");
        expect_rejected({"--min-track-length", "3"}, "--min-track-length 3");
        expect_rejected({"--no-cpu-cache"}, "--no-cpu-cache");
        expect_rejected({"--invert-masks"}, "--invert-masks");
        expect_rejected({"--no-alpha-as-mask"}, "--no-alpha-as-mask");
        expect_rejected({"--depth-loss-weight", "1.0"}, "--depth-loss-weight 1.0");
        expect_rejected({"--depth-loss-mode", "ssi"}, "--depth-loss-mode ssi");
        expect_rejected({"--normal-loss-weight", "0.01"}, "--normal-loss-weight 0.01");
        expect_rejected({"--depth-distortion-weight", "0.02"}, "--depth-distortion-weight 0.02");
        expect_rejected({"--normal-start-fraction", "0.1"}, "--normal-start-fraction 0.1");
        expect_rejected({"--normal-end-fraction", "0.9"}, "--normal-end-fraction 0.9");
        expect_rejected({"--normal-loss-space", "world"}, "--normal-loss-space world");
        expect_rejected({"--loss-saturation-threshold", "0.95"}, "--loss-saturation-threshold 0.95");
        expect_rejected({"--exposure-correction"}, "--exposure-correction");
        expect_rejected({"--ppisp-holdout-appearance", "mean"}, "--ppisp-holdout-appearance mean");
        expect_rejected({"--no-keep-all-checkpoints"}, "--no-keep-all-checkpoints");
        expect_rejected({"--log-filter", "*foo*"}, "--log-filter *foo*");
        expect_rejected({"--resize_factor", "2"}, "--resize_factor 2");

        // Regularization fields remain configurable and round-trip via JSON.
        {
            auto opt = geosun::splat::core::param::OptimizationParameters::mrnf_defaults();
            opt.gut_vis_opacity_entropy_reg = 0.17f;
            opt.sky_nullspace_reg = 0.08f;
            const auto serialized = opt.to_json();
            EXPECT_FLOAT_EQ(serialized.at("gut_vis_opacity_entropy_reg").get<float>(), 0.17f);
            EXPECT_FLOAT_EQ(serialized.at("sky_nullspace_reg").get<float>(), 0.08f);
            const auto loaded = geosun::splat::core::param::OptimizationParameters::from_json(serialized);
            EXPECT_FLOAT_EQ(loaded.gut_vis_opacity_entropy_reg, 0.17f);
            EXPECT_FLOAT_EQ(loaded.sky_nullspace_reg, 0.08f);
        }

        // Serialized optimization defaults must not expose removed training/export fields.
        const auto json = geosun::splat::core::param::OptimizationParameters::mrnf_defaults().to_json();
        for (const char* key : {"sh_degree", "sh_degree_interval", "sh_rest_reg", "export_sh_degree",
                                "gut", "bg_modulation", "colors_only", "undistort",
                                "eval_green_infill", "depth_auto_generate", "normal_auto_generate",
                                "eval_space", "behind_surface", "ppisp_exposure_from_exif",
                                "auto_train", "normal_consistency_weight", "normal_flatten_weight",
                                "mip_filter", "bg_image_path", "bg_match_luminance",
                                "use_bilateral_grid", "bilateral_grid_lr", "bilateral_grid_adagrad_lr",
                                "use_ppisp", "ppisp_lr", "ppisp_adagrad_lr", "ppisp_reg_weight",
                                "ppisp_warmup_steps", "random", "init_num_pts", "init_extent",
                                "vis_opacity_entropy_reg", "loss_saturation_threshold"}) {
            EXPECT_FALSE(json.contains(key)) << "Removed JSON key still present: " << key;
        }

        // Active Delivery/training flags remain accepted.
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--iter", "1000", "--max-cap", "500000", "-r", "2", "--bg-mode", "solid"};
            auto res = geosun::splat::app::parse_cli(14, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            ASSERT_TRUE(res->params != nullptr);
            EXPECT_EQ(res->params->optimization.iterations, 1000u);
            EXPECT_EQ(res->params->optimization.max_cap, 500000);
            EXPECT_EQ(res->params->dataset.resize_factor, 2);
            EXPECT_EQ(res->params->optimization.bg_mode, geosun::splat::core::param::BackgroundMode::SolidColor);
        }
    }

    TEST(CliAndParamsTest, UnknownLegacyJsonKeysWarnAndSkipWhileBadKnownKeyFails) {
        ScopedTempDir root("legacy_unknown_keys");
        const auto good_cfg = root.path / "legacy_keys.json";
        {
            nlohmann::json cfg = {
                {"optimization",
                 {
                     {"iterations", 12000},
                     {"color_variance_weight", 0.08},
                     {"undistort", true},
                     {"use_ppisp", true},
                     {"use_bilateral_grid", true},
                     {"mip_filter", true},
                     {"pose_opt", true},
                     {"sharpen_amount", 0.5},
                     {"use_16bit_color", true},
                     {"ppisp_lr", 0.001},
                     {"background_improvements", true},
                     {"hard_clip_stop_iter", 5000},
                     {"oversize_split_fraction", 0.25},
                     {"image_count_scaler_total", 1.0},
                 }},
                {"dataset",
                 {
                     {"resize_factor", 2},
                     {"legacy_dataset_flag", true},
                     {"loading_params",
                      {
                          {"use_cpu_memory", false},
                          {"removed_loading_flag", 42},
                      }},
                 }},
            };
            std::ofstream ofs(good_cfg, std::ios::binary);
            ofs << cfg.dump(2);
        }

        geosun::splat::core::param::ExplicitTrainingOverrides overrides;
        auto ok = geosun::splat::core::param::read_optim_params_from_json(good_cfg, overrides);
        ASSERT_TRUE(ok.has_value()) << ok.error();
        EXPECT_EQ(ok->iterations, 12000u);
        EXPECT_FLOAT_EQ(ok->color_variance_weight, 0.08f);

        EXPECT_TRUE(overrides.has_optimization_key("iterations"));
        EXPECT_TRUE(overrides.has_optimization_key("color_variance_weight"));
        for (const char* removed : {"undistort", "use_ppisp", "use_bilateral_grid", "mip_filter",
                                    "pose_opt", "sharpen_amount", "use_16bit_color", "ppisp_lr",
                                    "background_improvements", "hard_clip_stop_iter",
                                    "oversize_split_fraction", "image_count_scaler_total"}) {
            EXPECT_FALSE(overrides.has_optimization_key(removed))
                << "Unknown key leaked into ExplicitTrainingOverrides: " << removed;
        }
        EXPECT_TRUE(overrides.has_dataset_key("resize_factor"));
        EXPECT_FALSE(overrides.has_dataset_key("legacy_dataset_flag"));
        ASSERT_TRUE(overrides.has_dataset_key("loading_params"));
        const auto dataset_json = nlohmann::json::parse(overrides.dataset_json);
        EXPECT_TRUE(dataset_json.at("loading_params").contains("use_cpu_memory"));
        EXPECT_FALSE(dataset_json.at("loading_params").contains("removed_loading_flag"));

        const auto bad_cfg = root.path / "bad_known_key.json";
        {
            nlohmann::json cfg = {
                {"optimization", {{"iterations", "bad"}}},
            };
            std::ofstream ofs(bad_cfg, std::ios::binary);
            ofs << cfg.dump(2);
        }
        auto bad = geosun::splat::core::param::read_optim_params_from_json(bad_cfg);
        EXPECT_FALSE(bad.has_value());

        const auto bad_enum_cfg = root.path / "bad_enum_key.json";
        {
            nlohmann::json cfg = {
                {"optimization", {{"mask_mode", "not_a_mode"}}},
            };
            std::ofstream ofs(bad_enum_cfg, std::ios::binary);
            ofs << cfg.dump(2);
        }
        auto bad_enum = geosun::splat::core::param::read_optim_params_from_json(bad_enum_cfg);
        EXPECT_FALSE(bad_enum.has_value());
        EXPECT_THROW(
            (void)geosun::splat::core::param::OptimizationParameters::from_json(
                nlohmann::json{{"mask_mode", "not_a_mode"}}),
            std::runtime_error);

        const auto bad_strategy_cfg = root.path / "bad_strategy.json";
        {
            nlohmann::json cfg = {
                {"optimization", {{"strategy", "mcmc"}}},
            };
            std::ofstream ofs(bad_strategy_cfg, std::ios::binary);
            ofs << cfg.dump(2);
        }
        auto bad_strategy = geosun::splat::core::param::read_optim_params_from_json(bad_strategy_cfg);
        EXPECT_FALSE(bad_strategy.has_value());
        EXPECT_THROW(
            (void)geosun::splat::core::param::OptimizationParameters::from_json(
                nlohmann::json{{"strategy", "mcmc"}}),
            std::runtime_error);

        // Omitting calibration_correction uses the current MRNF preset default (true), not a legacy false fallback.
        {
            auto no_cc = geosun::splat::core::param::OptimizationParameters::mrnf_defaults().to_json();
            no_cc.erase("calibration_correction");
            const auto parsed = geosun::splat::core::param::OptimizationParameters::from_json(no_cc);
            EXPECT_TRUE(parsed.calibration_correction);
        }
    }

    TEST(CliAndParamsTest, NormalLossAndDepthDistortionWeightsRejectNegativeAndNonFinite) {
        ScopedTempDir root("weight_validation");

        const auto expect_json_rejected = [&](const char* key, const double value) {
            const auto cfg_path = root.path / (std::string(key) + "_neg.json");
            {
                nlohmann::json cfg = {
                    {"optimization", {{key, value}}},
                };
                std::ofstream ofs(cfg_path, std::ios::binary);
                ofs << cfg.dump(2);
            }
            const auto res = geosun::splat::core::param::read_optim_params_from_json(cfg_path);
            EXPECT_FALSE(res.has_value()) << key << "=" << value << " should be rejected via JSON";
            if (!res.has_value()) {
                EXPECT_NE(res.error().find(key), std::string::npos) << res.error();
            }
        };

        expect_json_rejected("normal_loss_weight", -0.01);
        expect_json_rejected("depth_distortion_weight", -0.01);

        const float bad_values[] = {
            -1.0f,
            std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
        };
        for (const float bad : bad_values) {
            auto opt_normal = geosun::splat::core::param::OptimizationParameters::mrnf_defaults();
            opt_normal.normal_loss_weight = bad;
            EXPECT_NE(opt_normal.validate().find("normal_loss_weight"), std::string::npos)
                << "normal_loss_weight=" << bad << " should fail validate()";

            auto opt_dist = geosun::splat::core::param::OptimizationParameters::mrnf_defaults();
            opt_dist.depth_distortion_weight = bad;
            EXPECT_NE(opt_dist.validate().find("depth_distortion_weight"), std::string::npos)
                << "depth_distortion_weight=" << bad << " should fail validate()";
        }

        auto valid_opt = geosun::splat::core::param::OptimizationParameters::mrnf_defaults();
        valid_opt.normal_loss_weight = 0.0f;
        valid_opt.depth_distortion_weight = 0.0f;
        EXPECT_TRUE(valid_opt.validate().empty()) << valid_opt.validate();
        valid_opt.normal_loss_weight = 0.05f;
        valid_opt.depth_distortion_weight = 0.02f;
        EXPECT_TRUE(valid_opt.validate().empty()) << valid_opt.validate();
    }

} // namespace
