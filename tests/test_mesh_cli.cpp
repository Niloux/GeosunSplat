/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/cli_parser.hpp"
#include "app/progress_reporter.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "core/runtime_paths.hpp"
#include "mesh/mesh_settings.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

    namespace fs = std::filesystem;

    struct ScopedTempDir {
        fs::path path;

        explicit ScopedTempDir(const std::string& tag) {
            const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
            path = fs::temp_directory_path() / ("geosunsplat_mesh_cli_test_" + tag + "_" + std::to_string(ticks));
            std::error_code ec;
            fs::create_directories(path, ec);
        }

        ~ScopedTempDir() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    };

    TEST(MeshCliTest, ParsesDesktopMeshSubcommand) {
        const char* argv[] = {
            "GeosunSplat",
            "mesh",
            "--model", "m.ply",
            "-d", "ds",
            "-o", "out",
            "--format", "both",
            "--quality", "high",
            "--voxel-size", "0.02",
            "--from-mesh", "base.ply",
            "--osgb-srs", "EPSG:4547",
            "--osgb-origin", "100,200,30",
            "--gpu", "1",
            "--progress-file", "p.jsonl",
            "--cancel-event", "ev",
        };
        const auto res = geosun::splat::app::parse_cli(
            static_cast<int>(std::size(argv)), argv, true);
        ASSERT_TRUE(res.has_value()) << res.error();
        EXPECT_EQ(res->mode, geosun::splat::app::AppMode::HeadlessMesh);
        EXPECT_EQ(res->mesh_model_path, fs::path("m.ply"));
        EXPECT_EQ(res->data_path, fs::path("ds"));
        EXPECT_EQ(res->output_path, fs::path("out"));
        EXPECT_EQ(res->log_root_output_path, fs::path("out"));
        EXPECT_TRUE(res->output_path_explicit);
        EXPECT_EQ(res->mesh_from_mesh_path, fs::path("base.ply"));
        ASSERT_TRUE(res->mesh_gpu_device.has_value());
        EXPECT_EQ(*res->mesh_gpu_device, 1);
        EXPECT_EQ(res->mesh_progress_file, fs::path("p.jsonl"));
        EXPECT_EQ(res->mesh_cancel_event, "ev");

        ASSERT_TRUE(res->mesh_settings.has_value());
        const auto& s = *res->mesh_settings;
        EXPECT_EQ(s.format, geosun::splat::mesh::MeshOutputFormat::Both);
        EXPECT_EQ(s.preset, geosun::splat::mesh::MeshQualityPreset::High);
        EXPECT_FLOAT_EQ(s.voxel_size, 0.02f);
        EXPECT_EQ(s.extract_max_width, 2048);
        EXPECT_EQ(s.texture_size, 4096);
        EXPECT_EQ(s.from_mesh_path, fs::path("base.ply"));
        EXPECT_TRUE(s.osgb_write_metadata);
        EXPECT_EQ(s.osgb_srs, "EPSG:4547");
        ASSERT_TRUE(s.osgb_origin.has_value());
        EXPECT_DOUBLE_EQ(s.osgb_origin->x, 100.0);
        EXPECT_DOUBLE_EQ(s.osgb_origin->y, 200.0);
        EXPECT_DOUBLE_EQ(s.osgb_origin->z, 30.0);

        // Explicit fine-tuning flag placed BEFORE --quality must still override preset.
        const char* argv_reversed[] = {
            "GeosunSplat",
            "mesh",
            "--voxel-size", "0.03",
            "--quality", "high",
            "--model", "m.ply",
            "-d", "ds",
            "-o", "out",
        };
        const auto res_rev = geosun::splat::app::parse_cli(
            static_cast<int>(std::size(argv_reversed)), argv_reversed, true);
        ASSERT_TRUE(res_rev.has_value()) << res_rev.error();
        ASSERT_TRUE(res_rev->mesh_settings.has_value());
        EXPECT_EQ(res_rev->mesh_settings->preset, geosun::splat::mesh::MeshQualityPreset::High);
        EXPECT_FLOAT_EQ(res_rev->mesh_settings->voxel_size, 0.03f);
        EXPECT_EQ(res_rev->mesh_settings->texture_size, 4096);
    }

    TEST(MeshCliTest, PlyFileOutputResolvesParentLogDir) {
        {
            const char* argv[] = {
                "GeosunSplat", "mesh",
                "--model", "m.ply",
                "-d", "ds",
                "-o", "C:/tmp/out.ply",
                "--format", "ply",
            };
            const auto res = geosun::splat::app::parse_cli(
                static_cast<int>(std::size(argv)), argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            EXPECT_EQ(res->mode, geosun::splat::app::AppMode::HeadlessMesh);
            EXPECT_EQ(res->output_path, fs::path("C:/tmp/out.ply"));
            EXPECT_EQ(res->log_root_output_path, fs::path("C:/tmp"));
        }
        {
            const char* argv[] = {
                "GeosunSplat", "mesh",
                "--model", "m.ply",
                "-d", "ds",
                "-o", "C:/tmp/OUT.PLY",
                "--format", "ply",
            };
            const auto res = geosun::splat::app::parse_cli(
                static_cast<int>(std::size(argv)), argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            EXPECT_EQ(res->log_root_output_path, fs::path("C:/tmp"));
        }
        {
            const char* argv[] = {
                "GeosunSplat", "mesh",
                "--model", "m.ply",
                "-d", "ds",
                "-o", "out.ply",
                "--format", "ply",
            };
            const auto res = geosun::splat::app::parse_cli(
                static_cast<int>(std::size(argv)), argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            EXPECT_TRUE(res->log_root_output_path.empty());
        }
        {
            const char* argv[] = {
                "GeosunSplat", "mesh",
                "--model", "m.ply",
                "-d", "ds",
                "-o", "C:/tmp/mesh_dir",
                "--format", "ply",
            };
            const auto res = geosun::splat::app::parse_cli(
                static_cast<int>(std::size(argv)), argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            EXPECT_EQ(res->log_root_output_path, fs::path("C:/tmp/mesh_dir"));
        }

        // Verify configure_runtime_log_paths resolves <parent>/logs and never <file.ply>/logs.
        ScopedTempDir temp("ply_log_root");
        const fs::path ply_file = temp.path / "result.ply";
        const std::string ply_utf8 = geosun::splat::core::path_to_utf8(ply_file);
        const char* argv[] = {
            "GeosunSplat", "mesh",
            "--model", "m.ply",
            "-d", "ds",
            "-o", ply_utf8.c_str(),
            "--format", "ply",
        };
        const auto res = geosun::splat::app::parse_cli(
            static_cast<int>(std::size(argv)), argv, true);
        ASSERT_TRUE(res.has_value()) << res.error();
        geosun::splat::core::reset_runtime_log_paths();
        geosun::splat::core::configure_runtime_log_paths(
            res->log_file, res->output_path_explicit ? res->log_root_output_path : fs::path{});
        const auto resolved = geosun::splat::core::resolve_log_directory();
        geosun::splat::core::reset_runtime_log_paths();
        ASSERT_TRUE(resolved.has_value());
        EXPECT_EQ(*resolved, temp.path / "logs");
        EXPECT_FALSE(fs::exists(ply_file / "logs"));
    }

    TEST(MeshCliTest, RejectsMissingRequiredAndInvalidFlags) {
        // Help and version must succeed without initializing Logger.
        geosun::splat::core::Logger::get().reset_for_testing();
        {
            const char* argv[] = {"GeosunSplat", "mesh", "--help"};
            const auto res = geosun::splat::app::parse_cli(3, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            EXPECT_EQ(res->mode, geosun::splat::app::AppMode::Help);
            EXPECT_FALSE(res->help_text.empty());
            EXPECT_FALSE(geosun::splat::core::Logger::get().is_ready());
        }
        {
            const char* argv[] = {"GeosunSplat", "mesh", "--version"};
            const auto res = geosun::splat::app::parse_cli(3, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            EXPECT_EQ(res->mode, geosun::splat::app::AppMode::Version);
            EXPECT_FALSE(geosun::splat::core::Logger::get().is_ready());
        }

        const auto expect_fail = [](std::vector<const char*> args, const char* label) {
            const auto res = geosun::splat::app::parse_cli(
                static_cast<int>(args.size()), args.data(), true);
            EXPECT_FALSE(res.has_value()) << "Expected failure for: " << label;
            if (!res.has_value()) {
                EXPECT_FALSE(res.error().empty()) << "Empty error for: " << label;
            }
        };

        expect_fail({"GeosunSplat", "mesh", "-d", "ds", "-o", "out"}, "missing --model");
        expect_fail({"GeosunSplat", "mesh", "--model", "m.ply", "-o", "out"}, "missing -d");
        expect_fail({"GeosunSplat", "mesh", "--model", "m.ply", "-d", "ds"}, "missing -o");
        expect_fail({"GeosunSplat", "mesh", "--model", "m.ply", "-d", "ds", "-o", "out", "--format", "glb"}, "invalid --format");
        expect_fail({"GeosunSplat", "mesh", "--model", "m.ply", "-d", "ds", "-o", "out", "--quality", "ultra"}, "invalid --quality");
        expect_fail({"GeosunSplat", "mesh", "--model", "m.ply", "-d", "ds", "-o", "out", "--osgb-origin", "1,2"}, "short --osgb-origin");
        expect_fail({"GeosunSplat", "mesh", "--model", "m.ply", "-d", "ds", "-o", "out", "--osgb-origin", "1,2,3,4"}, "long --osgb-origin");
        expect_fail({"GeosunSplat", "mesh", "--model", "m.ply", "-d", "ds", "-o", "out", "--osgb-origin", "1,abc,3"}, "non-numeric --osgb-origin");
        expect_fail({"GeosunSplat", "mesh", "--model", "m.ply", "-d", "ds", "-o", "out", "--osgb-origin", "1,,3"}, "empty component --osgb-origin");
        expect_fail({"GeosunSplat", "mesh", "--model", "m.ply", "-d", "ds", "-o", "out", "--osgb-origin", "nan,0,0"}, "nan --osgb-origin");
        expect_fail({"GeosunSplat", "mesh", "--model", "m.ply", "-d", "ds", "-o", "out", "--gpu", "-1"}, "negative --gpu");
        expect_fail({"GeosunSplat", "mesh", "--model", "m.ply", "-d", "ds", "-o", "out", "--texture-size", "300"}, "non-pow2 --texture-size");
        expect_fail({"GeosunSplat", "mesh", "--model", "m.ply", "-d", "ds", "-o", "out", "--bogus-flag"}, "unknown flag");
    }

    TEST(MeshCliTest, ProgressReporterJsonlContract) {
        ScopedTempDir temp("progress_jsonl");
        const fs::path jsonl_path = temp.path / "events.jsonl";
        const fs::path osgb_dir = temp.path / "osgb_out";
        const fs::path osgb_path = osgb_dir / "Model.osgb";
        const fs::path ply_path = temp.path / "mesh.ply";

        {
            geosun::splat::app::ProgressReporter reporter(jsonl_path);
            reporter.emit_stage("loading");
            reporter.emit_throttled_percent("extracting", 42.4);
            reporter.emit_completed(osgb_path, osgb_dir, {});
            reporter.emit_completed({}, {}, ply_path);
            reporter.emit_cancelled("baking");
            reporter.emit_failed("exporting", "disk full");
        }

        std::ifstream in(jsonl_path);
        ASSERT_TRUE(in.is_open());
        std::vector<nlohmann::json> events;
        std::string line;
        while (std::getline(in, line)) {
            if (!line.empty()) {
                events.push_back(nlohmann::json::parse(line));
            }
        }
        ASSERT_EQ(events.size(), 6u);

        // 0: stage
        EXPECT_EQ(events[0].size(), 2u);
        ASSERT_TRUE(events[0].at("type").is_string());
        ASSERT_TRUE(events[0].at("stage").is_string());
        EXPECT_EQ(events[0].at("type").get<std::string>(), "stage");
        EXPECT_EQ(events[0].at("stage").get<std::string>(), "loading");

        // 1: progress
        EXPECT_EQ(events[1].size(), 3u);
        ASSERT_TRUE(events[1].at("type").is_string());
        ASSERT_TRUE(events[1].at("stage").is_string());
        ASSERT_TRUE(events[1].at("percent").is_number_integer());
        EXPECT_EQ(events[1].at("type").get<std::string>(), "progress");
        EXPECT_EQ(events[1].at("stage").get<std::string>(), "extracting");
        EXPECT_EQ(events[1].at("percent").get<int>(), 42);

        // 2: completed (osgb only; ply key omitted)
        EXPECT_EQ(events[2].size(), 2u);
        ASSERT_TRUE(events[2].at("type").is_string());
        EXPECT_EQ(events[2].at("type").get<std::string>(), "completed");
        ASSERT_TRUE(events[2].at("outputs").is_object());
        const auto& out_osgb = events[2].at("outputs");
        EXPECT_EQ(out_osgb.size(), 2u);
        EXPECT_FALSE(out_osgb.contains("ply"));
        ASSERT_TRUE(out_osgb.at("osgb").is_string());
        ASSERT_TRUE(out_osgb.at("osgb_dir").is_string());
        const std::string osgb_str = out_osgb.at("osgb").get<std::string>();
        EXPECT_TRUE(osgb_str.ends_with("Model.osgb")) << osgb_str;
        EXPECT_EQ(out_osgb.at("osgb_dir").get<std::string>(),
                  geosun::splat::core::path_to_utf8(osgb_dir));

        // 3: completed (ply only; osgb keys omitted)
        EXPECT_EQ(events[3].size(), 2u);
        ASSERT_TRUE(events[3].at("outputs").is_object());
        const auto& out_ply = events[3].at("outputs");
        EXPECT_EQ(out_ply.size(), 1u);
        EXPECT_FALSE(out_ply.contains("osgb"));
        EXPECT_FALSE(out_ply.contains("osgb_dir"));
        ASSERT_TRUE(out_ply.at("ply").is_string());
        EXPECT_EQ(out_ply.at("ply").get<std::string>(),
                  geosun::splat::core::path_to_utf8(ply_path));

        // 4: cancelled
        EXPECT_EQ(events[4].size(), 2u);
        ASSERT_TRUE(events[4].at("type").is_string());
        ASSERT_TRUE(events[4].at("stage").is_string());
        EXPECT_EQ(events[4].at("type").get<std::string>(), "cancelled");
        EXPECT_EQ(events[4].at("stage").get<std::string>(), "baking");

        // 5: failed
        EXPECT_EQ(events[5].size(), 3u);
        ASSERT_TRUE(events[5].at("type").is_string());
        ASSERT_TRUE(events[5].at("stage").is_string());
        ASSERT_TRUE(events[5].at("error").is_string());
        EXPECT_EQ(events[5].at("type").get<std::string>(), "failed");
        EXPECT_EQ(events[5].at("stage").get<std::string>(), "exporting");
        EXPECT_EQ(events[5].at("error").get<std::string>(), "disk full");
    }

} // namespace
