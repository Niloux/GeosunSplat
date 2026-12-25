/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/cli_parser.hpp"
#include "app/progress_reporter.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/runtime_paths.hpp"
#include "mesh/mesh_settings.hpp"
#ifndef GSPLAT_DELIVERY_MODE
#include "app/training_session.hpp"
#include "io/scene_bundle.hpp"
#endif
#ifdef GSPLAT_ENABLE_GUI
#include "gui/mesh_viewer/mesh_viewport_controller.hpp"
#include "gui/nav_camera.hpp"
#include "mesh/export/osgb_writer.hpp"
#include "mesh/export/ply_writer.hpp"
#include "mesh/texture/page_store.hpp"
#include <d3d11.h>
#include <glm/glm.hpp>
#include <wrl/client.h>
#include <thread>
#endif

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

#ifndef GSPLAT_DELIVERY_MODE
    TEST(MeshViewerCliTest, ParsesViewOsgbFileAndDirectories) {
        ScopedTempDir temp("view_osgb");
        const fs::path osgb_dir = temp.path / "model_dir";
        const fs::path model_osgb = osgb_dir / "Model.osgb";
        const fs::path sibling_ply = osgb_dir / "mesh.ply";
        const fs::path virtual_dir = temp.path / "virtual_dir";
        const fs::path virtual_tile = virtual_dir / "Data" / "Tile_0" / "Tile_0.osgb";
        const fs::path dataset_dir = temp.path / "dataset_dir";
        const fs::path dataset_scene_dat = dataset_dir / "scene.dat";
        const fs::path dataset_osgb = dataset_dir / "Model.osgb";

        auto touch = [](const fs::path& p) {
            std::error_code ec;
            fs::create_directories(p.parent_path(), ec);
            std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
            ASSERT_TRUE(ofs.is_open());
            ofs << "stub";
        };
        touch(model_osgb);
        touch(sibling_ply);
        touch(virtual_tile);
        touch(dataset_osgb);
        {
            std::error_code ec;
            fs::create_directories(dataset_dir, ec);
            geosun::splat::io::SceneBundle bundle;
            bundle.flags = geosun::splat::io::SceneBundle::kFlagHasSupervision |
                           geosun::splat::io::SceneBundle::kFlagHasMasks;
            bundle.registered_images = 10;
            bundle.selected_images = 10;
            bundle.geom_point_count = 100;
            ASSERT_TRUE(geosun::splat::io::write_scene_bundle(dataset_scene_dat, bundle).has_value());
        }

        const std::string osgb_dir_u8 = geosun::splat::core::path_to_utf8(osgb_dir);
        const std::string model_osgb_u8 = geosun::splat::core::path_to_utf8(model_osgb);
        const std::string virtual_dir_u8 = geosun::splat::core::path_to_utf8(virtual_dir);
        const std::string dataset_dir_u8 = geosun::splat::core::path_to_utf8(dataset_dir);

        // --view <path>/Model.osgb -> Gui, view_path == Model.osgb
        {
            const char* argv[] = {"GeosunSplat", "--view", model_osgb_u8.c_str()};
            const auto res = geosun::splat::app::parse_cli(3, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            EXPECT_EQ(res->mode, geosun::splat::app::AppMode::Gui);
            EXPECT_EQ(res->view_path, model_osgb);
        }
        // positional <osgb_dir> -> Gui, view_path == osgb_dir
        {
            const char* argv[] = {"GeosunSplat", osgb_dir_u8.c_str()};
            const auto res = geosun::splat::app::parse_cli(2, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            EXPECT_EQ(res->mode, geosun::splat::app::AppMode::Gui);
            EXPECT_EQ(res->view_path, osgb_dir);
            EXPECT_TRUE(res->data_path.empty());
        }
        // positional <virtual_osgb_dir> -> Gui, view_path == virtual_osgb_dir
        {
            const char* argv[] = {"GeosunSplat", virtual_dir_u8.c_str()};
            const auto res = geosun::splat::app::parse_cli(2, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            EXPECT_EQ(res->mode, geosun::splat::app::AppMode::Gui);
            EXPECT_EQ(res->view_path, virtual_dir);
            EXPECT_TRUE(res->data_path.empty());
        }
        // --view <osgb_dir> with sibling PLY prefers OSGB dir
        {
            const char* argv[] = {"GeosunSplat", "--view", osgb_dir_u8.c_str()};
            const auto res = geosun::splat::app::parse_cli(3, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            EXPECT_EQ(res->mode, geosun::splat::app::AppMode::Gui);
            EXPECT_EQ(res->view_path, osgb_dir);
        }
        // --headless --view <path>/Model.osgb -> rejected
        {
            const char* argv[] = {"GeosunSplat", "--headless", "--view", model_osgb_u8.c_str()};
            const auto res = geosun::splat::app::parse_cli(4, argv, true);
            ASSERT_FALSE(res.has_value());
            EXPECT_NE(res.error().find("--view cannot be used in headless mode"), std::string::npos)
                << res.error();
        }
        // Dataset directory containing scene.dat (even with Model.osgb present) stays data_path
        {
            const char* argv[] = {"GeosunSplat", dataset_dir_u8.c_str()};
            const auto res = geosun::splat::app::parse_cli(2, argv, true);
            ASSERT_TRUE(res.has_value()) << res.error();
            EXPECT_EQ(res->mode, geosun::splat::app::AppMode::Gui);
            EXPECT_TRUE(res->view_path.empty());
            EXPECT_EQ(res->data_path, fs::absolute(dataset_dir).lexically_normal());
        }
    }

    TEST(TrainingSessionClearSceneTest, ClearsIdleSessionCleanly) {
        geosun::splat::app::TrainingSession session;
        std::string err;
        EXPECT_TRUE(session.clearScene(err)) << err;
        EXPECT_TRUE(err.empty());
        EXPECT_FALSE(session.hasRenderableContent());
        EXPECT_FALSE(session.hasTrainer());
        EXPECT_FALSE(session.hasStandaloneFile());
        EXPECT_EQ(session.stats().state, geosun::splat::app::SessionState::Idle);
        EXPECT_EQ(session.sourceTitle(), "未加载场景");
    }
#endif

#ifdef GSPLAT_ENABLE_GUI
    namespace {
        void write_controller_test_osgb_tree(
            const fs::path& osgb_dir,
            const fs::path& store_dir,
            const glm::dvec3& center) {
            geosun::splat::mesh::HlodTree tree;
            tree.leaf_size_m = 4.0f;
            tree.macro_tile_size_m = 8.0f;
            tree.max_depth = 0;

            geosun::splat::mesh::HlodNode root;
            root.id = "Tile_+000_+000";
            root.level = 0;
            root.local_origin = center;
            root.sphere_center = center;
            root.sphere_radius = 4.0;
            root.switch_px = 500.0f;
            root.mesh.vertices = {
                glm::vec3(center) + glm::vec3(-2.0f, -2.0f, 0.0f),
                glm::vec3(center) + glm::vec3(2.0f, -2.0f, 0.0f),
                glm::vec3(center) + glm::vec3(2.0f, 2.0f, 0.0f),
                glm::vec3(center) + glm::vec3(-2.0f, 2.0f, 0.0f),
            };
            root.mesh.uvs = {
                {0.0f, 0.0f},
                {1.0f, 0.0f},
                {1.0f, 1.0f},
                {0.0f, 1.0f},
            };
            root.mesh.faces = {{0u, 1u, 2u}, {0u, 2u, 3u}};
            root.mesh.face_page = {0, 0};
            tree.macro_roots.push_back(0);
            tree.nodes.push_back(std::move(root));

            auto store_res = geosun::splat::mesh::PageStore::create(store_dir, 1u, 64u * 1024u);
            ASSERT_TRUE(store_res.has_value()) << store_res.error();
            auto store = std::move(*store_res);
            std::vector<std::uint8_t> rgb(16u * 16u * 3u, 0u);
            for (std::size_t i = 0u; i < 16u * 16u; ++i) {
                rgb[i * 3u + 0u] = 220u;
                rgb[i * 3u + 1u] = 80u;
                rgb[i * 3u + 2u] = 40u;
            }
            ASSERT_TRUE(store->write_rgb_encode_jpeg(0u, rgb.data(), 16, 16, 90).has_value());

            geosun::splat::mesh::OsgbWriteOptions opts;
            opts.srs = "ENU:0,0";
            opts.srs_origin = glm::dvec3(10.0, 20.0, 30.0);
            opts.write_metadata = true;
            ASSERT_TRUE(geosun::splat::mesh::write_osgb_hlod_atomic(osgb_dir, tree, *store, opts).has_value());
        }

        bool has_non_bg_pixel(
            const std::vector<std::uint8_t>& rgba,
            const std::uint8_t bg_r,
            const std::uint8_t bg_g,
            const std::uint8_t bg_b) {
            for (std::size_t i = 0u; i + 3u < rgba.size(); i += 4u) {
                if (rgba[i + 0u] != bg_r || rgba[i + 1u] != bg_g || rgba[i + 2u] != bg_b) {
                    return true;
                }
            }
            return false;
        }
    } // namespace

    TEST(MeshViewerControllerTest, WarpPlyAndOsgbLifecycle) {
        Microsoft::WRL::ComPtr<ID3D11Device> device;
        Microsoft::WRL::ComPtr<ID3D11DeviceContext> context;
        const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_0};
        D3D_FEATURE_LEVEL created_level{};
        const HRESULT hr = D3D11CreateDevice(
            nullptr,
            D3D_DRIVER_TYPE_WARP,
            nullptr,
            0u,
            levels,
            2u,
            D3D11_SDK_VERSION,
            &device,
            &created_level,
            &context);
        ASSERT_TRUE(SUCCEEDED(hr)) << "Failed to create WARP D3D11 device: 0x" << std::hex << hr;

        ScopedTempDir temp("controller_warp");
        std::string err;

        geosun::splat::gui::MeshViewportController controller;
        ASSERT_TRUE(controller.initialize(device.Get(), context.Get(), err)) << err;
        EXPECT_FALSE(controller.hasContent());
        EXPECT_FALSE(controller.isLoading());

        // 1. Real binary PLY under Unicode path.
        const fs::path ply_path =
            temp.path / geosun::splat::core::utf8_to_path("网格测试") / "quad.ply";
        geosun::splat::mesh::TriangleMesh tri_mesh;
        tri_mesh.vertices = {
            {-2.0f, -2.0f, 5.0f},
            {2.0f, -2.0f, 5.0f},
            {2.0f, 2.0f, 5.0f},
            {-2.0f, 2.0f, 5.0f},
        };
        tri_mesh.colors = {
            {240u, 30u, 30u},
            {30u, 240u, 30u},
            {30u, 30u, 240u},
            {240u, 240u, 30u},
        };
        tri_mesh.faces = {{0u, 1u, 2u}, {0u, 2u, 3u}};
        ASSERT_TRUE(geosun::splat::mesh::write_binary_ply_atomic(ply_path, tri_mesh).has_value());

        ASSERT_TRUE(controller.startLoad(ply_path, false, 0u, err)) << err;
        geosun::splat::gui::MeshLoadResult ply_res;
        const auto ply_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (std::chrono::steady_clock::now() < ply_deadline) {
            ply_res = controller.pollLoadCompletion();
            if (ply_res.completed) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        ASSERT_TRUE(ply_res.completed);
        ASSERT_TRUE(ply_res.success) << ply_res.error;
        EXPECT_TRUE(ply_res.frame_needed);
        EXPECT_FALSE(ply_res.is_overlay);
        EXPECT_TRUE(controller.hasContent());
        EXPECT_FALSE(controller.isOsgb());
        EXPECT_FALSE(controller.isOverlayLayer());
        EXPECT_NEAR(controller.sceneOrigin().z, 5.0, 1e-4);
        EXPECT_EQ(controller.info().vertex_count, 4u);
        EXPECT_EQ(controller.info().triangle_count, 2u);

        geosun::splat::gui::NavCamera nav;
        nav.frameBounds(ply_res.local_bounds_min, ply_res.local_bounds_max);
        geosun::splat::gui::MeshRenderSettings settings;
        settings.bg_rgb = {0.0f, 0.0f, 0.0f};
        ASSERT_TRUE(controller.updateAndRender(
            nav, nullptr, geosun::splat::gui::ViewportLensMode::Pinhole, 160, 120, settings, true, err))
            << err;
        ASSERT_TRUE(controller.renderer().valid());
        std::vector<std::uint8_t> rgba;
        int rw = 0;
        int rh = 0;
        ASSERT_TRUE(controller.renderer().readback_rgba8(rgba, rw, rh));
        EXPECT_TRUE(has_non_bg_pixel(rgba, 0u, 0u, 0u));

        // Dirty-skip redraw path with identical camera/settings.
        EXPECT_TRUE(controller.updateAndRender(
            nav, nullptr, geosun::splat::gui::ViewportLensMode::Pinhole, 160, 120, settings, false, err))
            << err;

        controller.unload();
        EXPECT_FALSE(controller.hasContent());
        EXPECT_EQ(controller.info().kind, geosun::splat::gui::MeshAssetKind::None);

        // 2. Real OSGB tree with large world offset (standalone).
        const fs::path osgb_dir = temp.path / "osgb_scene";
        const glm::dvec3 osgb_center(1000.0, 2000.0, 30.0);
        write_controller_test_osgb_tree(osgb_dir, temp.path / "page_store", osgb_center);

        ASSERT_TRUE(controller.startLoad(osgb_dir, false, 0u, err)) << err;
        geosun::splat::gui::MeshLoadResult osgb_res;
        const auto osgb_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (std::chrono::steady_clock::now() < osgb_deadline) {
            osgb_res = controller.pollLoadCompletion();
            if (osgb_res.completed) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        ASSERT_TRUE(osgb_res.completed);
        ASSERT_TRUE(osgb_res.success) << osgb_res.error;
        EXPECT_TRUE(osgb_res.frame_needed);
        EXPECT_TRUE(controller.hasContent());
        EXPECT_TRUE(controller.isOsgb());
        EXPECT_NEAR(controller.sceneOrigin().x, osgb_center.x, 1.0);
        EXPECT_NEAR(controller.sceneOrigin().y, osgb_center.y, 1.0);
        EXPECT_NEAR(controller.sceneOrigin().z, osgb_center.z, 1.0);
        EXPECT_EQ(controller.info().srs, "ENU:0,0");
        ASSERT_TRUE(controller.info().srs_origin.has_value());
        EXPECT_DOUBLE_EQ(controller.info().srs_origin->x, 10.0);

        nav.frameBounds(osgb_res.local_bounds_min, osgb_res.local_bounds_max);
        bool drew_tile = false;
        const auto stream_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (std::chrono::steady_clock::now() < stream_deadline) {
            ASSERT_TRUE(controller.updateAndRender(
                nav, nullptr, geosun::splat::gui::ViewportLensMode::Pinhole, 160, 120, settings, false, err))
                << err;
            if (controller.info().drawn_tiles > 0u) {
                drew_tile = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        ASSERT_TRUE(drew_tile);
        EXPECT_GT(controller.info().triangle_count, 0u);
        ASSERT_TRUE(controller.renderer().readback_rgba8(rgba, rw, rh));
        EXPECT_TRUE(has_non_bg_pixel(rgba, 0u, 0u, 0u));

        // 3. Virtual OSGB tree (no Model.osgb) -> deferred framing flips true after tile loads.
        std::error_code ec;
        geosun::splat::core::native_fs::remove(osgb_dir / "Model.osgb", ec);
        ASSERT_FALSE(ec);
        ASSERT_TRUE(controller.startLoad(osgb_dir, false, 0u, err)) << err;
        geosun::splat::gui::MeshLoadResult virt_open;
        const auto virt_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (std::chrono::steady_clock::now() < virt_deadline) {
            virt_open = controller.pollLoadCompletion();
            if (virt_open.completed) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        ASSERT_TRUE(virt_open.completed);
        ASSERT_TRUE(virt_open.success) << virt_open.error;
        EXPECT_FALSE(virt_open.frame_needed);

        geosun::splat::gui::MeshLoadResult deferred_frame;
        const auto defer_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (std::chrono::steady_clock::now() < defer_deadline) {
            ASSERT_TRUE(controller.updateAndRender(
                nav, nullptr, geosun::splat::gui::ViewportLensMode::Pinhole, 160, 120, settings, false, err))
                << err;
            deferred_frame = controller.pollLoadCompletion();
            if (deferred_frame.completed && deferred_frame.frame_needed) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        ASSERT_TRUE(deferred_frame.completed);
        EXPECT_TRUE(deferred_frame.success);
        EXPECT_TRUE(deferred_frame.frame_needed);
        EXPECT_TRUE(controller.info().bounds_ready);
        EXPECT_NEAR(controller.sceneOrigin().x, osgb_center.x, 1.0);

        // 4. Overlay attach fixes sceneOrigin to (0, 0, 0) and skips framing.
        ASSERT_TRUE(controller.startLoad(ply_path, true, 0u, err)) << err;
        geosun::splat::gui::MeshLoadResult ov_res;
        const auto ov_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (std::chrono::steady_clock::now() < ov_deadline) {
            ov_res = controller.pollLoadCompletion();
            if (ov_res.completed) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        ASSERT_TRUE(ov_res.completed);
        ASSERT_TRUE(ov_res.success) << ov_res.error;
        EXPECT_FALSE(ov_res.frame_needed);
        EXPECT_TRUE(ov_res.is_overlay);
        EXPECT_TRUE(controller.isOverlayLayer());
        EXPECT_DOUBLE_EQ(controller.sceneOrigin().x, 0.0);
        EXPECT_DOUBLE_EQ(controller.sceneOrigin().y, 0.0);
        EXPECT_DOUBLE_EQ(controller.sceneOrigin().z, 0.0);

        controller.unload();
        EXPECT_FALSE(controller.hasContent());
        controller.shutdown();
        EXPECT_FALSE(controller.renderer().initialized());
    }
#endif

} // namespace
