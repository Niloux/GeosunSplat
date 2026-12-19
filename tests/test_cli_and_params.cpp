/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/cli_parser.hpp"
#include "app/headless_run_coordinator.hpp"
#include "core/executable_path.hpp"
#include "core/logger.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>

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
            EXPECT_FALSE(res->invoked_as_headless_alias);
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
            EXPECT_FALSE(res->invoked_as_headless_alias);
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
        const char* argv[] = {"GeosunSplat.exe", bogus_utf8.c_str()};
        auto res = geosun::splat::app::parse_cli(2, argv, true);
        EXPECT_FALSE(res.has_value());
    }

    TEST(CliAndParamsTest, AutoLoadsTrainerJsonFromDatasetDirectory) {
        ScopedTempDir root("trainer_json");
        const auto data_dir = root.path / "dataset";
        const auto out_dir = root.path / "output";
        std::error_code ec;
        fs::create_directories(data_dir, ec);

        {
            auto opt = geosun::splat::core::param::OptimizationParameters::mrnf_defaults();
            opt.iterations = 12345;
            opt.max_cap = 1500000;
            nlohmann::json cfg;
            cfg["optimization"] = opt.to_json();
            std::ofstream ofs(data_dir / "trainer.json", std::ios::binary);
            ofs << cfg.dump(2);
        }

        const std::string data_utf8 = geosun::splat::core::path_to_utf8(data_dir);
        const std::string out_utf8 = geosun::splat::core::path_to_utf8(out_dir);
        const char* argv[] = {"GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str()};
        auto res = geosun::splat::app::parse_cli(6, argv, true);
        ASSERT_TRUE(res.has_value()) << res.error();
        ASSERT_TRUE(res->params != nullptr);
        EXPECT_EQ(res->config_path, data_dir / "trainer.json");
        EXPECT_EQ(res->params->optimization.iterations, 12345u);
        EXPECT_EQ(res->params->optimization.max_cap, 1500000);
    }

    TEST(CliAndParamsTest, GrowthExchangeJsonAndCliFlags) {
        EXPECT_TRUE(geosun::splat::core::param::OptimizationParameters::mrnf_defaults().growth_exchange);

        ScopedTempDir root("growth_exchange");
        const auto data_dir = root.path / "dataset";
        const auto out_dir = root.path / "output";
        std::error_code ec;
        fs::create_directories(data_dir, ec);

        {
            auto opt = geosun::splat::core::param::OptimizationParameters::mrnf_defaults();
            opt.growth_exchange = false;
            nlohmann::json cfg;
            cfg["optimization"] = opt.to_json();
            std::ofstream ofs(data_dir / "trainer.json", std::ios::binary);
            ofs << cfg.dump(2);
        }

        const std::string data_utf8 = geosun::splat::core::path_to_utf8(data_dir);
        const std::string out_utf8 = geosun::splat::core::path_to_utf8(out_dir);

        {
            const char* argv[] = {"GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str()};
            auto res = geosun::splat::app::parse_cli(6, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            ASSERT_TRUE(res->params != nullptr);
            EXPECT_FALSE(res->params->optimization.growth_exchange);
        }

        {
            const char* argv[] = {"GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                                  "--growth-exchange"};
            auto res = geosun::splat::app::parse_cli(7, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            ASSERT_TRUE(res->params != nullptr);
            EXPECT_TRUE(res->params->optimization.growth_exchange);
        }

        const auto no_cfg_dir = root.path / "no_cfg";
        fs::create_directories(no_cfg_dir, ec);
        const std::string no_cfg_utf8 = geosun::splat::core::path_to_utf8(no_cfg_dir);
        {
            const char* argv[] = {"GeosunSplat.exe", "--headless", "-d", no_cfg_utf8.c_str(), "-o", out_utf8.c_str(),
                                  "--no-growth-exchange"};
            auto res = geosun::splat::app::parse_cli(7, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            ASSERT_TRUE(res->params != nullptr);
            EXPECT_FALSE(res->params->optimization.growth_exchange);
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
        std::error_code ec;
        fs::create_directories(data_dir, ec);

        {
            auto opt = geosun::splat::core::param::OptimizationParameters::mrnf_defaults();
            opt.sb_strip_on_export = true;
            opt.export_background = false;
            nlohmann::json cfg;
            cfg["optimization"] = opt.to_json();
            std::ofstream ofs(data_dir / "trainer.json", std::ios::binary);
            ofs << cfg.dump(2);
        }

        const std::string data_utf8 = geosun::splat::core::path_to_utf8(data_dir);
        const std::string out_utf8 = geosun::splat::core::path_to_utf8(out_dir);

        // CLI overrides JSON settings
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--export-background", "--no-sb-strip-on-export"};
            auto res = geosun::splat::app::parse_cli(8, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            ASSERT_TRUE(res->params != nullptr);
            EXPECT_TRUE(res->params->optimization.export_background);
            EXPECT_FALSE(res->params->optimization.sb_strip_on_export);
        }

        // Negative flags and mutual exclusion
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--no-export-background", "--sb-strip-on-export"};
            auto res = geosun::splat::app::parse_cli(8, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            EXPECT_FALSE(res->params->optimization.export_background);
            EXPECT_TRUE(res->params->optimization.sb_strip_on_export);
        }
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--export-background", "--no-export-background"};
            auto res = geosun::splat::app::parse_cli(8, argv, true);
            EXPECT_FALSE(res.has_value());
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

    TEST(CliAndParamsTest, ValueOnlyGeometryGradCliAndJsonRoundTrip) {
        EXPECT_TRUE(geosun::splat::core::param::OptimizationParameters::mrnf_defaults().value_only_geometry_grad);

        ScopedTempDir root("value_only_geom");
        const auto data_dir = root.path / "dataset";
        const auto out_dir = root.path / "output";
        std::error_code ec;
        fs::create_directories(data_dir, ec);

        {
            auto opt = geosun::splat::core::param::OptimizationParameters::mrnf_defaults();
            opt.value_only_geometry_grad = false;
            nlohmann::json cfg;
            cfg["optimization"] = opt.to_json();
            std::ofstream ofs(data_dir / "trainer.json", std::ios::binary);
            ofs << cfg.dump(2);
        }

        const std::string data_utf8 = geosun::splat::core::path_to_utf8(data_dir);
        const std::string out_utf8 = geosun::splat::core::path_to_utf8(out_dir);

        {
            const char* argv[] = {"GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str()};
            auto res = geosun::splat::app::parse_cli(6, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            ASSERT_TRUE(res->params != nullptr);
            EXPECT_FALSE(res->params->optimization.value_only_geometry_grad);
        }

        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--value-only-geometry-grad"};
            auto res = geosun::splat::app::parse_cli(7, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            ASSERT_TRUE(res->params != nullptr);
            EXPECT_TRUE(res->params->optimization.value_only_geometry_grad);
        }

        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--no-value-only-geometry-grad"};
            auto res = geosun::splat::app::parse_cli(7, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            ASSERT_TRUE(res->params != nullptr);
            EXPECT_FALSE(res->params->optimization.value_only_geometry_grad);
        }

        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--value-only-geometry-grad", "--no-value-only-geometry-grad"};
            auto res = geosun::splat::app::parse_cli(8, argv, true);
            EXPECT_FALSE(res.has_value());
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

        // Serialized optimization defaults must not expose removed training/export fields.
        const auto json = geosun::splat::core::param::OptimizationParameters::mrnf_defaults().to_json();
        for (const char* key : {"sh_degree", "sh_degree_interval", "sh_rest_reg", "export_sh_degree",
                                "gut", "bg_modulation", "colors_only", "undistort",
                                "eval_green_infill", "depth_auto_generate",
                                "auto_train", "normal_consistency_weight", "normal_flatten_weight",
                                "mip_filter", "bg_image_path", "bg_match_luminance",
                                "use_bilateral_grid", "bilateral_grid_lr", "bilateral_grid_adagrad_lr",
                                "use_ppisp", "ppisp_lr", "ppisp_adagrad_lr", "ppisp_reg_weight",
                                "ppisp_warmup_steps", "random", "init_num_pts", "init_extent"}) {
            EXPECT_FALSE(json.contains(key)) << "Removed JSON key still present: " << key;
        }

        // Active v1.2.4 Delivery/training flags remain accepted.
        {
            const char* argv[] = {
                "GeosunSplat.exe", "--headless", "-d", data_utf8.c_str(), "-o", out_utf8.c_str(),
                "--iter", "1000", "--max-cap", "500000", "-r", "2"};
            auto res = geosun::splat::app::parse_cli(12, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            ASSERT_TRUE(res->params != nullptr);
            EXPECT_EQ(res->params->optimization.iterations, 1000u);
            EXPECT_EQ(res->params->optimization.max_cap, 500000);
            EXPECT_EQ(res->params->dataset.resize_factor, 2);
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
    }

} // namespace
