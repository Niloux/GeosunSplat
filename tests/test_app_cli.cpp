/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "app/cli_parser.hpp"
#include "app/headless_run_coordinator.hpp"
#include "app/run_artifacts.hpp"
#include "app/runtime_context.hpp"
#include "app/training_session.hpp"
#include "base/platform.hpp"
#include "gui/telemetry_math.hpp"
#include "gui/ui_state.hpp"
#include "io/checkpoint_io.hpp"
#include "io/scene_bundle.h"
#include "io/scene_policy.hpp"
#include "model/gaussian_model.hpp"
#include "model/train_config.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <turbojpeg.h>

#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace geosun::splat::app {
namespace {

TEST(CliParserTest, ParsesSdkDeliveryFlags) {
  std::vector<const char*> argv = {
      "gs_train.exe",
      "--headless",
      "-d", "C:/data/scene_pack",
      "-o", "C:/out/splats_dir",
      "--output-name", "splats",
      "--export", "ply,sog",
      "--export-background-variants",
      "--skip-export-on-cancel",
      "--cancel-event", "Global\\GeosunCancelTest",
      "--progress-file", "C:/out/splats_dir/train_progress.jsonl",
      "--iter", "15000",
      "--max-cap", "2000000",
      "--resize-factor", "1",
      "--gpu", "0",
      "--enable-eval",
      "--eval-all",
  };

  auto res = parse_cli(static_cast<int>(argv.size()), argv.data(), false);
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_EQ(res->mode, AppMode::HeadlessTrain);
  EXPECT_TRUE(res->headless);
  EXPECT_EQ(res->output_name, "splats");
  ASSERT_EQ(res->export_formats.size(), 2u);
  EXPECT_EQ(res->export_formats[0], ExportFormat::PLY);
  EXPECT_EQ(res->export_formats[1], ExportFormat::SOG);
  EXPECT_TRUE(res->export_background_variants);
  EXPECT_TRUE(res->skip_export_on_cancel);
  EXPECT_EQ(res->cancel_event_name, "Global\\GeosunCancelTest");
  EXPECT_EQ(res->overrides.iterations, 15000);
  EXPECT_EQ(res->overrides.max_cap, 2000000);
  EXPECT_EQ(res->overrides.resize_factor, 1);
  EXPECT_EQ(res->overrides.eval_all, true);
  EXPECT_EQ(res->gpu_device, 0);
  EXPECT_TRUE(res->enable_eval);
}

TEST(CliParserTest, ParsesVersionAndHelpWithoutDataPath) {
  {
    const char* argv[] = {"GeosunSplat.exe", "--version"};
    auto res = parse_cli(2, argv, true);
    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_EQ(res->mode, AppMode::Version);
  }
  {
    const char* argv[] = {"GeosunSplat.exe", "--help"};
    auto res = parse_cli(2, argv, true);
    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_EQ(res->mode, AppMode::Help);
    EXPECT_FALSE(res->help_text.empty());
  }
}

TEST(CliParserTest, RejectsMissingDataPathInHeadlessMode) {
  const char* argv[] = {"GeosunSplat.exe", "--headless", "-o", "C:/tmp/out"};
  auto res = parse_cli(4, argv, true);
  EXPECT_FALSE(res.has_value());
}

TEST(CliParserTest, RejectsUnknownFlag) {
  const char* argv[] = {"GeosunSplat.exe", "--headless", "-d", "C:/data", "--no-such-flag"};
  auto res = parse_cli(5, argv, true);
  EXPECT_FALSE(res.has_value());
}

TEST(CliParserTest, ParsesEvalWeightsFlag) {
  const char* argv[] = {
      "GeosunSplat.exe", "--headless",
      "-d", "C:/data/scene",
      "--enable-eval",
      "--eval-weights", "C:/weights/perceptual_vgg16_fp16.bin",
  };
  auto res = parse_cli(7, argv, true);
#ifdef GSPLAT_DELIVERY_MODE
  EXPECT_FALSE(res.has_value());
#else
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_FALSE(res->eval_weights_path.empty());
  EXPECT_EQ(res->eval_weights_path.filename(), "perceptual_vgg16_fp16.bin");
#endif
}

TEST(CliParserTest, ParsesCheckpointResumeAndPeriodicFlags) {
  {
    const char* argv[] = {
        "GeosunSplat.exe", "--headless",
        "-d", "C:/data/scene",
        "--checkpoint", "C:/data/scene/out/prev.gsckpt",
        "--save-checkpoint", "C:/data/scene/out/final.gsckpt",
        "--checkpoint-every", "2500",
    };
    auto res = parse_cli(10, argv, true);
    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_EQ(res->mode, AppMode::HeadlessTrain);
    EXPECT_FALSE(res->checkpoint_path.empty());
    EXPECT_FALSE(res->save_checkpoint_path.empty());
    EXPECT_EQ(res->checkpoint_every, 2500);
  }
  {
    const char* argv[] = {"GeosunSplat.exe", "C:/models/autosave.resume"};
    auto res = parse_cli(2, argv, true);
    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_EQ(res->mode, AppMode::Gui);
    EXPECT_FALSE(res->view_path.empty());
  }
}

TEST(RuntimeContextTest, IterationScheduleScalesProportionally) {
  TrainConfig cfg{};
  const int base_iters = cfg.iterations;
  const int base_stop_refine = cfg.stop_refine;
  const int base_grow_until = cfg.grow_until_iter;

  apply_iteration_schedule_scale(cfg, base_iters, 15000);
  EXPECT_EQ(cfg.iterations, 15000);
  EXPECT_LT(cfg.stop_refine, base_stop_refine);
  EXPECT_LT(cfg.grow_until_iter, base_grow_until);
  EXPECT_LE(cfg.grow_until_iter, cfg.stop_refine);
  EXPECT_LE(cfg.stop_refine, cfg.iterations);
}

TEST(RuntimeContextTest, ConfigJsonRoundTripAndOverride) {
  TrainConfig cfg{};
  cfg.iterations = 12345;
  cfg.max_cap = 1500000;
  cfg.use_skybox = false;

  const auto tmp_path = std::filesystem::temp_directory_path() / "gsplat_test_config_roundtrip.json";
  std::error_code ec;
  std::filesystem::remove(tmp_path, ec);

  auto saved = save_train_config_file(tmp_path, cfg);
  ASSERT_TRUE(saved.has_value()) << saved.error();

  auto loaded = load_train_config_file(tmp_path);
  std::filesystem::remove(tmp_path, ec);
  ASSERT_TRUE(loaded.has_value()) << loaded.error();
  EXPECT_EQ(loaded->iterations, 12345);
  EXPECT_EQ(loaded->max_cap, 1500000);
  EXPECT_FALSE(loaded->use_skybox);

  auto applied = apply_train_config_cli_arg(*loaded, "use_depth_loss", "false");
  ASSERT_TRUE(applied.has_value()) << applied.error();
  EXPECT_FALSE(loaded->use_depth_loss);
}

TEST(RuntimeContextTest, ConfigExplicitFieldsSurvivePolicyAndMaxCapSyncsSh0Lr) {
  const auto root = std::filesystem::temp_directory_path() / "gsplat_test_runtime_policy_override";
  std::error_code ec;
  std::filesystem::remove_all(root, ec);
  std::filesystem::create_directories(root / "sparse" / "0", ec);

  auto append_le = [](std::vector<uint8_t>& buf, auto val) {
    const size_t pos = buf.size();
    buf.resize(pos + sizeof(val));
    std::memcpy(buf.data() + pos, &val, sizeof(val));
  };

  {
    std::vector<uint8_t> cams;
    append_le(cams, uint64_t{1});
    append_le(cams, uint32_t{1});
    append_le(cams, int32_t{1});  // PINHOLE
    append_le(cams, uint64_t{16});
    append_le(cams, uint64_t{16});
    for (double p : {16.0, 16.0, 8.0, 8.0}) append_le(cams, p);
    std::ofstream ofs(root / "sparse" / "0" / "cameras.bin", std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(cams.data()), static_cast<std::streamsize>(cams.size()));
  }
  {
    std::vector<uint8_t> imgs;
    append_le(imgs, uint64_t{1});
    append_le(imgs, uint32_t{1});
    for (double q : {1.0, 0.0, 0.0, 0.0}) append_le(imgs, q);
    for (double t : {0.0, 0.0, 2.0}) append_le(imgs, t);
    append_le(imgs, int32_t{1});
    const std::string rel = "img_0001.jpg";
    imgs.insert(imgs.end(), rel.begin(), rel.end());
    imgs.push_back('\0');
    append_le(imgs, uint64_t{0});
    std::ofstream ofs(root / "sparse" / "0" / "images.bin", std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(imgs.data()), static_cast<std::streamsize>(imgs.size()));
  }
  {
    std::ofstream ofs(root / "sparse" / "0" / "points3D.ply", std::ios::binary);
    ofs << "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        << "property float x\nproperty float y\nproperty float z\n"
        << "property float nx\nproperty float ny\nproperty float nz\n"
        << "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
    uint8_t row[27]{};
    float xyz[3]{0.0f, 0.0f, 1.0f};
    std::memcpy(row, xyz, 12);
    row[24] = 200; row[25] = 180; row[26] = 160;
    ofs.write(reinterpret_cast<const char*>(row), 27);
  }

  geosun::SceneBundle sb{};
  sb.flags = geosun::SceneBundle::kFlagHasMasks |
             geosun::SceneBundle::kFlagHasSupervision |
             geosun::SceneBundle::kFlagHasDepths |
             geosun::SceneBundle::kFlagHasNormals;
  sb.registered_images = 100;
  sb.selected_images = 100;
  sb.init_point_count = 50000;
  sb.geom_point_count = 100000;
  geosun::SceneBundle::CameraRecord crec{};
  crec.camera_id = 1;
  crec.model_id = 1;
  crec.image_width = 16;
  crec.image_height = 16;
  crec.params = {16.0, 16.0, 8.0, 8.0};
  sb.cameras.push_back(crec);
  geosun::SceneBundle::ImageRecord irec{};
  irec.name = "img_0001.jpg";
  irec.camera_id = 1;
  irec.image_id = 1;
  sb.images.push_back(irec);
  geosun::WriteSceneBundle(root / "scene.dat", sb);

  const auto cfg_path = root / "override.json";
  {
    std::ofstream ofs(cfg_path, std::ios::binary);
    ofs << R"({"iterations": 12000, "max_cap": 1600000, "use_depth_loss": false})";
  }

  const size_t total_24g = size_t{24} << 30;
  const size_t free_20g = size_t{20} << 30;
  {
    auto res = load_scene_bundle_and_dataset(root, cfg_path, CliConfigOverrides{}, total_24g, free_20g);
    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_EQ(res->config.iterations, 12000);
    EXPECT_NE(res->policy_config.iterations, 12000);
    EXPECT_EQ(res->config.max_cap, 1600000);
    EXPECT_FALSE(res->config.use_depth_loss);
    EXPECT_TRUE(res->policy_config.use_depth_loss);
    EXPECT_FLOAT_EQ(res->config.sh0_lr, compute_policy_sh0_lr(1600000));
  }
  {
    CliConfigOverrides ov{};
    ov.max_cap = 4000000;
    auto res = load_scene_bundle_and_dataset(root, {}, ov, total_24g, free_20g);
    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_EQ(res->config.max_cap, 4000000);
    EXPECT_FLOAT_EQ(res->config.sh0_lr, compute_policy_sh0_lr(4000000));
  }
  {
    CliConfigOverrides ov{};
    ov.max_cap = 4000000;
    ov.raw_config_args.emplace_back("--sh0-lr", "0.004");
    auto res = load_scene_bundle_and_dataset(root, {}, ov, total_24g, free_20g);
    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_EQ(res->config.max_cap, 4000000);
    EXPECT_FLOAT_EQ(res->config.sh0_lr, 0.004f);
  }

  std::filesystem::remove_all(root, ec);
}

TEST(RuntimeContextTest, Win32CancelEventStopCoordination) {
#ifdef _WIN32
  const std::string event_name = "Local\\GeosunSplatUnitTestCancelEvent";
  HANDLE h = ::CreateEventA(nullptr, TRUE, FALSE, event_name.c_str());
  ASSERT_NE(h, nullptr);

  HeadlessRunCoordinator coord(event_name);
  EXPECT_FALSE(coord.interrupted());

  ::SetEvent(h);
  for (int i = 0; i < 40 && !coord.interrupted(); ++i) {
    ::Sleep(10);
  }
  EXPECT_TRUE(coord.cancelled_by_event());
  EXPECT_TRUE(coord.stop_token().stop_requested());
  EXPECT_EQ(coord.interrupted_exit_code(), 130);
  ::CloseHandle(h);
#else
  HeadlessRunCoordinator coord("");
  EXPECT_FALSE(coord.interrupted());
#endif
}

TEST(TrainingSessionTest, UnsupportedFileRejectedAndFailedDatasetDoesNotLeaveStalePath) {
  TrainingSession session;
  std::string err;

  // Unsupported extension must fail immediately without entering loading state.
  EXPECT_FALSE(session.startLoadStandaloneFileAsync(std::filesystem::path("notes.txt"), err));
  EXPECT_FALSE(err.empty());
  EXPECT_FALSE(session.isLoading());
  EXPECT_EQ(session.stats().state, SessionState::Idle);

  // Loading an invalid dataset directory must fail cleanly and NOT leave dataPath() populated.
  const auto bad_dir = std::filesystem::temp_directory_path() / "gsplat_nonexistent_bad_dataset_dir";
  std::error_code ec;
  std::filesystem::remove_all(bad_dir, ec);
  err.clear();
  ASSERT_TRUE(session.startLoadDatasetAsync(bad_dir, err, true)) << err;
  LoadCompletion done;
  for (int i = 0; i < 200; ++i) {
    done = session.consumeCompletedLoad();
    if (done.completed) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(done.completed);
  EXPECT_FALSE(done.success);
  EXPECT_TRUE(session.dataPath().empty());
  EXPECT_EQ(session.stats().state, SessionState::Failed);

  // Monotonic log counter tracks total emitted entries even after pollUpdates drains logs.
  session.clearLogs();
  EXPECT_EQ(session.totalLogCount(), 0u);
  geosun::splat::log::warn("TrainingSessionTest monotonic log probe");
  session.pollUpdates(0.016);
  EXPECT_GE(session.totalLogCount(), 1u);
  EXPECT_TRUE(session.consumePerceptualWarning().empty());
}

#ifndef GSPLAT_DELIVERY_MODE
TEST(RunArtifactsTest, InspectsDirAndDetectsPeekedCheckpointWithUtf8Path) {
  const auto root = std::filesystem::temp_directory_path() / "gsplat_run_artifacts_inspect_test";
  std::error_code ec;
  std::filesystem::remove_all(root, ec);

  const auto missing = inspect_output_dir(root / utf8_to_path("不存在目录"));
  EXPECT_FALSE(missing.dir_exists);
  EXPECT_FALSE(missing.has_any_artifacts);

  const auto dir = root / utf8_to_path("中文场景输出");
  std::filesystem::create_directories(dir, ec);
  { std::ofstream(dir / "train.log") << "log"; }
  { std::ofstream(dir / "eval_summary.json") << "{}"; }
  { std::ofstream(dir / "scene.sog") << "sog"; }

  std::vector<float> xyz = {0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 2.0f, -1.0f, 0.5f, 1.5f};
  std::vector<uint8_t> rgb = {255, 0, 0, 0, 255, 0, 0, 0, 255};
  GaussianModel model;
  model.init_from_points(xyz, rgb, 1, 0.5f);
  SkyboxSH sky;
  sky.init(false);
  TrainConfig cfg{};
  cfg.iterations = 20000;
  OrientedCropBox box{};
  ASSERT_TRUE(save_checkpoint(dir / "checkpoint.gsckpt", 5000, cfg, box, model, sky).has_value());

  const auto insp = inspect_output_dir(dir);
  EXPECT_TRUE(insp.dir_exists);
  EXPECT_TRUE(insp.has_log);
  EXPECT_TRUE(insp.has_eval);
  EXPECT_TRUE(insp.has_checkpoint);
  EXPECT_TRUE(insp.has_models);
  EXPECT_TRUE(insp.has_any_artifacts);
  ASSERT_TRUE(insp.checkpoint_info.has_value());
  EXPECT_EQ(insp.checkpoint_info->iteration, 5000);
  EXPECT_EQ(insp.checkpoint_info->splat_count, 3u);

  std::filesystem::remove_all(root, ec);
}

TEST(RunArtifactsTest, MakeTimestampedRunDirAvoidsNestingAndCollisions) {
  const auto root = std::filesystem::temp_directory_path() / "gsplat_run_artifacts_ts_test";
  std::error_code ec;
  std::filesystem::remove_all(root, ec);
  std::filesystem::create_directories(root, ec);

  const auto d1 = make_timestamped_run_dir(root);
  EXPECT_EQ(d1.parent_path(), root);
  const std::string name1 = path_to_utf8(d1.filename());
  EXPECT_TRUE(name1.starts_with("run_"));

  std::filesystem::create_directories(d1, ec);
  const auto d2 = make_timestamped_run_dir(d1);
  EXPECT_EQ(d2.parent_path(), root);
  EXPECT_NE(d2, d1);

  // Relative single-segment run_* path must stay at sibling level (empty parent), never nested
  const auto rel_run = std::filesystem::path("run_20261217_120000");
  const auto d_rel = make_timestamped_run_dir(rel_run);
  EXPECT_TRUE(d_rel.parent_path().empty()) << path_to_utf8(d_rel);
  EXPECT_TRUE(path_to_utf8(d_rel.filename()).starts_with("run_"));

  std::filesystem::remove_all(root, ec);
}

TEST(RunArtifactsTest, CleanOverwriteRemovesOnlyKnownRunFilesAndPreservesResumeAndUnrelated) {
  const auto dir = std::filesystem::temp_directory_path() / "gsplat_run_artifacts_clean_test";
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);

  const auto write_dummy = [&](const char* name) {
    std::ofstream ofs(dir / name, std::ios::binary);
    ofs << "dummy";
  };
  write_dummy("train.log");
  write_dummy("train_config.json");
  write_dummy("eval_summary.json");
  write_dummy("checkpoint.gsckpt");
  write_dummy("scene.sog");
  write_dummy("scene_with_background.sog");
  write_dummy("scene.ply");
  write_dummy("scene_with_background.ply");
  write_dummy("unrelated_export.ply");
  write_dummy("notes.txt");

  auto st1 = clean_run_artifacts_for_overwrite(dir, "scene", dir / "checkpoint.gsckpt");
  ASSERT_TRUE(st1.has_value()) << st1.error();
  EXPECT_FALSE(std::filesystem::exists(dir / "train.log"));
  EXPECT_FALSE(std::filesystem::exists(dir / "train_config.json"));
  EXPECT_FALSE(std::filesystem::exists(dir / "eval_summary.json"));
  EXPECT_FALSE(std::filesystem::exists(dir / "scene.sog"));
  EXPECT_FALSE(std::filesystem::exists(dir / "scene_with_background.sog"));
  EXPECT_FALSE(std::filesystem::exists(dir / "scene.ply"));
  EXPECT_FALSE(std::filesystem::exists(dir / "scene_with_background.ply"));
  EXPECT_TRUE(std::filesystem::exists(dir / "checkpoint.gsckpt"));
  EXPECT_TRUE(std::filesystem::exists(dir / "unrelated_export.ply"));
  EXPECT_TRUE(std::filesystem::exists(dir / "notes.txt"));

  auto st2 = clean_run_artifacts_for_overwrite(dir, "scene");
  ASSERT_TRUE(st2.has_value()) << st2.error();
  EXPECT_FALSE(std::filesystem::exists(dir / "checkpoint.gsckpt"));
  EXPECT_TRUE(std::filesystem::exists(dir / "unrelated_export.ply"));

  std::filesystem::remove_all(dir, ec);
}

TEST(RunArtifactsTest, WriteAndReadEvalSummaryJsonPreservesHistoryAndHandlesCorruptInput) {
  const auto dir = std::filesystem::temp_directory_path() / "gsplat_run_artifacts_eval_test";
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);

  EvalSummary ev{};
  ev.num_views = 2;
  ev.mean_psnr = 29.5f;
  ev.mean_ssim = 0.91f;
  ev.mean_l1 = 0.021f;
  ev.num_flip_views = 2;
  ev.mean_flip = 0.075f;
  ev.mean_flip_p95 = 0.14f;
  decltype(ev.per_view)::value_type v0{};
  v0.uid = 1;
  v0.width = 640;
  v0.height = 480;
  v0.psnr = 29.5f;
  ev.per_view.push_back(v0);

  std::vector<EvalHistoryRecord> hist = {
      EvalHistoryRecord{.iter = 5000, .mean_psnr = 26.2f, .mean_ssim = 0.85f, .mean_l1 = 0.032f},
      EvalHistoryRecord{.iter = 10000, .mean_psnr = 29.5f, .mean_ssim = 0.91f, .mean_l1 = 0.021f,
                        .mean_flip = 0.075f, .mean_flip_p95 = 0.14f, .has_flip = true},
  };

  const auto eval_path = dir / utf8_to_path("评估输出") / "eval_summary.json";
  auto st = write_eval_summary_json(eval_path, 10000, 42.5, 123456, true, 0.019f, false,
                                    ev, "in_progress", &hist);
  ASSERT_TRUE(st.has_value()) << st.error();

  {
    std::ifstream ifs(eval_path, std::ios::binary);
    const auto j = nlohmann::json::parse(ifs);
    EXPECT_EQ(j["iterations"].get<int>(), 10000);
    EXPECT_EQ(j["status"].get<std::string>(), "in_progress");
    EXPECT_FLOAT_EQ(j["mean_psnr"].get<float>(), 29.5f);
    ASSERT_TRUE(j.contains("per_view") && j["per_view"].is_array());
    EXPECT_EQ(j["per_view"].size(), 1u);
    ASSERT_TRUE(j.contains("history") && j["history"].is_array());
    EXPECT_EQ(j["history"].size(), 2u);
  }

  std::string warn;
  const auto filtered = read_eval_history_from_json(eval_path, 5000, &warn);
  EXPECT_TRUE(warn.empty());
  ASSERT_EQ(filtered.size(), 1u);
  EXPECT_EQ(filtered[0].iter, 5000);
  EXPECT_FLOAT_EQ(filtered[0].mean_psnr, 26.2f);

  // Legacy eval_summary.json without "history" array falls back to single-point record
  {
    const auto legacy_path = dir / "legacy_eval_summary.json";
    auto legacy_st = write_eval_summary_json(legacy_path, 7000, 30.0, 99999, false, 0.025f, false,
                                             ev, {}, nullptr);
    ASSERT_TRUE(legacy_st.has_value()) << legacy_st.error();
    warn.clear();
    const auto legacy_hist = read_eval_history_from_json(legacy_path, 10000, &warn);
    EXPECT_TRUE(warn.empty());
    ASSERT_EQ(legacy_hist.size(), 1u);
    EXPECT_EQ(legacy_hist[0].iter, 7000);
    EXPECT_FLOAT_EQ(legacy_hist[0].mean_psnr, 29.5f);
    EXPECT_TRUE(legacy_hist[0].has_flip);
  }

  {
    std::ofstream ofs(eval_path, std::ios::binary | std::ios::trunc);
    ofs << "{corrupt json";
  }
  warn.clear();
  const auto corrupt = read_eval_history_from_json(eval_path, 10000, &warn);
  EXPECT_TRUE(corrupt.empty());
  EXPECT_FALSE(warn.empty());

  std::filesystem::remove_all(dir, ec);
}

TEST(TrainingSessionTest, ValidateResumeIterationsAndConfigRestoreAndSceneReset) {
  std::string err;
  EXPECT_FALSE(TrainingSession::validateResumeIterations(5000, 5000, err));
  EXPECT_FALSE(err.empty());
  err.clear();
  EXPECT_FALSE(TrainingSession::validateResumeIterations(5000, 3000, err));
  EXPECT_FALSE(err.empty());
  err.clear();
  EXPECT_TRUE(TrainingSession::validateResumeIterations(5000, 10000, err));

  TrainingSession session;
  const auto cli_dir = std::filesystem::temp_directory_path() / "gsplat_cli_out_once";
  session.setInitialCliOutputPath(cli_dir);
  EXPECT_EQ(session.outputPath(), cli_dir);
  EXPECT_TRUE(session.outputPathExplicit());
  EXPECT_FALSE(session.consumeRunCompletion().completed);

  CheckpointHeaderInfo info{};
  info.version = 2;
  info.iteration = 8000;
  info.splat_count = 1000;
  info.num_sb_lobes = 2;
  info.config.iterations = 25000;
  info.config.test_every = 6;
  info.config.sb_lobes = 1;  // deliberately out of sync with model num_sb_lobes
  auto restore_st = session.restoreConfigFromCheckpointHeader(info);
  ASSERT_TRUE(restore_st.has_value()) << restore_st.error();
  EXPECT_EQ(session.config().iterations, 25000);
  EXPECT_EQ(session.config().test_every, 6);
  EXPECT_EQ(session.config().sb_lobes, 2);  // synced from checkpoint header num_sb_lobes

  TrainingLaunchOptions empty_launch{};
  err.clear();
  EXPECT_FALSE(session.startTraining(empty_launch, err));
  EXPECT_FALSE(err.empty());

  // After switching to another dataset load (even if invalid), sticky explicit output path must clear.
  const auto bad_dir = std::filesystem::temp_directory_path() / "gsplat_nonexistent_reset_test";
  std::error_code ec;
  std::filesystem::remove_all(bad_dir, ec);
  session.setOutputPath(cli_dir, true);
  err.clear();
  ASSERT_TRUE(session.startLoadDatasetAsync(bad_dir, err, true)) << err;
  for (int i = 0; i < 200; ++i) {
    if (session.consumeCompletedLoad().completed) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  EXPECT_TRUE(session.outputPath().empty());
  EXPECT_FALSE(session.outputPathExplicit());
  EXPECT_TRUE(session.lastRunOutputDir().empty());
}

TEST(TrainingClockTrackerTest, TracksWallClockAcrossStallsPausesAndEvalFreezes) {
  TrainingClockTracker clk;
  clk.reset(5000);
  clk.start(100.0);

  clk.sampleProgress(100.5, 5025, true);
  clk.sampleProgress(101.0, 5050, true);
  EXPECT_NEAR(clk.elapsedSeconds(101.0), 1.0, 1e-6);
  EXPECT_NEAR(clk.recentItersPerSec(), 50.0, 1e-3);

  // Entering non-stepping stage (Eval / checkpoint save) for 5s keeps elapsed running
  // while freezing recent_iters_per_sec at last valid rate (50 it/s).
  clk.sampleProgress(103.5, 5050, false);
  clk.sampleProgress(106.0, 5050, false);
  EXPECT_NEAR(clk.elapsedSeconds(106.0), 6.0, 1e-6);
  EXPECT_NEAR(clk.recentItersPerSec(), 50.0, 1e-3);

  // Immediately exiting non-stepping stage (< 0.35s warmup) must preserve 50 it/s instead of spiking/zeroing.
  clk.sampleProgress(106.1, 5055, true);
  EXPECT_NEAR(clk.recentItersPerSec(), 50.0, 1e-3);

  // Once >= 0.35s of fresh stepping elapses, speed updates cleanly to the new rate (40 it/s).
  clk.sampleProgress(106.6, 5075, true);
  EXPECT_NEAR(clk.recentItersPerSec(), 40.0, 1e-3);

  // Pausing for 10.0s must freeze elapsed time completely.
  clk.pause(107.0);
  EXPECT_NEAR(clk.elapsedSeconds(107.0), 7.0, 1e-6);
  EXPECT_NEAR(clk.elapsedSeconds(117.0), 7.0, 1e-6);

  // Resuming continues accumulating from 7.0s.
  clk.start(117.0);
  EXPECT_NEAR(clk.elapsedSeconds(120.0), 10.0, 1e-6);
  EXPECT_EQ(clk.sessionStartIter(), 5000);
}

TEST(TrainingTimingMetricsTest, ComputesResumeSafeAverageSpeedAndEta) {
  TrainingStats st{};
  st.state = SessionState::Training;
  st.session_start_iter = 5000;
  st.iteration = 5050;
  st.total_iterations = 10050;
  st.elapsed_seconds = 1.0;
  st.recent_iters_per_sec = 0.0;

  const auto m1 = computeTrainingTiming(st);
  EXPECT_NEAR(m1.avg_ips, 50.0, 1e-6);
  EXPECT_NEAR(m1.effective_ips, 50.0, 1e-6);
  ASSERT_TRUE(m1.eta_seconds.has_value());
  EXPECT_NEAR(*m1.eta_seconds, 100.0, 1e-6);

  st.recent_iters_per_sec = 25.0;
  const auto m2 = computeTrainingTiming(st);
  EXPECT_NEAR(m2.effective_ips, 25.0, 1e-6);
  ASSERT_TRUE(m2.eta_seconds.has_value());
  EXPECT_NEAR(*m2.eta_seconds, 200.0, 1e-6);

  st.state = SessionState::Paused;
  EXPECT_FALSE(computeTrainingTiming(st).eta_seconds.has_value());
  st.state = SessionState::Completed;
  EXPECT_FALSE(computeTrainingTiming(st).eta_seconds.has_value());

  // Warmup guard: elapsed <= 0.5s with no recent speed sample must yield zero avg_ips and no ETA.
  TrainingStats warm{};
  warm.state = SessionState::Training;
  warm.session_start_iter = 0;
  warm.iteration = 10;
  warm.total_iterations = 1000;
  warm.elapsed_seconds = 0.25;
  warm.recent_iters_per_sec = 0.0;
  const auto m_warm = computeTrainingTiming(warm);
  EXPECT_DOUBLE_EQ(m_warm.avg_ips, 0.0);
  EXPECT_FALSE(m_warm.eta_seconds.has_value());
}

TEST(TelemetryMathTest, FormatsTicksSmoothsEmaAndComputesRobustAxisRanges) {
  using namespace geosun::splat::gui::telemetry;

  char buf[32]{};
  formatIterTick(500.0, buf, sizeof(buf), nullptr);
  EXPECT_STREQ(buf, "500");
  formatIterTick(5000.0, buf, sizeof(buf), nullptr);
  EXPECT_STREQ(buf, "5k");
  formatIterTick(1500.0, buf, sizeof(buf), nullptr);
  EXPECT_STREQ(buf, "1.5k");

  const std::vector<float> noisy = {1.0f, 0.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f};
  std::vector<float> ema;
  computeSeriesEma(noisy, 0.25f, ema);
  ASSERT_EQ(ema.size(), noisy.size());
  EXPECT_FLOAT_EQ(ema[0], 1.0f);
  EXPECT_FLOAT_EQ(ema[1], 0.75f);
  EXPECT_FLOAT_EQ(ema[2], 0.75f);
  EXPECT_FLOAT_EQ(ema[3], 0.5625f);

  const std::vector<float> non_neg = {0.0f, 0.02f, std::numeric_limits<float>::infinity()};
  const std::vector<float> with_neg = {0.0f, -0.03f, 0.01f};
  EXPECT_FALSE(hasNegativeFinite(non_neg));
  EXPECT_TRUE(hasNegativeFinite(with_neg));

  const std::vector<float> single_psnr = {20.79f};
  const auto r_single = computePaddedRange(single_psnr, 0.12, 1.5);
  ASSERT_TRUE(r_single.valid);
  EXPECT_NEAR(r_single.min_val, 19.29, 1e-4);
  EXPECT_NEAR(r_single.max_val, 22.29, 1e-4);

  const std::vector<float> pos_loss = {0.01f, 0.05f, std::numeric_limits<float>::quiet_NaN()};
  const auto r_loss = computePaddedRange(pos_loss, 0.10, 0.01, 0.0);
  ASSERT_TRUE(r_loss.valid);
  EXPECT_GE(r_loss.min_val, 0.0);
  EXPECT_GT(r_loss.max_val, 0.05);

  const std::vector<float> mrnf = {1.90f, 2.10f, 2.45f};
  bool show_cap = false;
  const auto r_mrnf = computeMrnfRange(mrnf, 2.51, show_cap);
  ASSERT_TRUE(r_mrnf.valid);
  EXPECT_TRUE(show_cap);
  EXPECT_GT(r_mrnf.min_val, 1.5);
  EXPECT_GE(r_mrnf.max_val, 2.51);

  bool show_cap_far = true;
  const auto r_far = computeMrnfRange(std::vector<float>{0.50f, 0.70f}, 2.51, show_cap_far);
  ASSERT_TRUE(r_far.valid);
  EXPECT_FALSE(show_cap_far);
  EXPECT_LT(r_far.max_val, 1.0);

  // Leading NaN must stay NaN (not synthetic 0.0f) so padded axis ranges ignore missing prefix samples.
  const std::vector<float> leading_nan = {
      std::numeric_limits<float>::quiet_NaN(), 2.0f, 4.0f};
  std::vector<float> ema_lead;
  computeSeriesEma(leading_nan, 0.5f, ema_lead);
  ASSERT_EQ(ema_lead.size(), 3u);
  EXPECT_TRUE(std::isnan(ema_lead[0]));
  EXPECT_FLOAT_EQ(ema_lead[1], 2.0f);
  EXPECT_FLOAT_EQ(ema_lead[2], 3.0f);
  const auto r_lead = computePaddedRange(ema_lead, 0.10, 0.05);
  ASSERT_TRUE(r_lead.valid);
  EXPECT_GT(r_lead.min_val, 1.5);

  // Empty and all-NaN series yield invalid AxisRange; mergeRanges propagates the valid operand.
  const std::vector<float> empty_v;
  const std::vector<float> all_nan = {std::numeric_limits<float>::quiet_NaN()};
  EXPECT_FALSE(computePaddedRange(empty_v, 0.1, 0.1).valid);
  EXPECT_FALSE(computePaddedRange(all_nan, 0.1, 0.1).valid);
  const auto merged = mergeRanges(AxisRange{}, AxisRange{1.0, 2.0, true});
  ASSERT_TRUE(merged.valid);
  EXPECT_DOUBLE_EQ(merged.min_val, 1.0);
  EXPECT_DOUBLE_EQ(merged.max_val, 2.0);
}

TEST(UiStateTest, PersistsWorkspaceLayoutAndDefaultsMissingLegacyFields) {
  using namespace geosun::splat::gui;

  // Legacy JSON without lab_mode / inspector_open must default safely.
  const auto legacy = parseUiStateJson(R"({"bottom_dock_open": true, "bottom_dock_tab": 2})");
  EXPECT_FALSE(legacy.lab_mode);
  EXPECT_TRUE(legacy.inspector_open);
  EXPECT_TRUE(legacy.bottom_dock_open);
  EXPECT_EQ(legacy.bottom_dock_tab, 2);

  // Full roundtrip preserves lab_mode = true and inspector_open = false.
  UiState s{};
  s.lab_mode = true;
  s.inspector_open = false;
  s.bottom_dock_open = true;
  s.bottom_dock_tab = 1;
  const std::string dumped = serializeUiStateJson(s);
  const auto loaded = parseUiStateJson(dumped);
  EXPECT_TRUE(loaded.lab_mode);
  EXPECT_FALSE(loaded.inspector_open);
  EXPECT_TRUE(loaded.bottom_dock_open);
  EXPECT_EQ(loaded.bottom_dock_tab, 1);
}

TEST(UiStateTest, PersistsEvalPolicyFieldsAndDefaultsLegacy) {
  using namespace geosun::splat::gui;

  const auto legacy = parseUiStateJson(R"({"run_save_eval_summary": true})");
  EXPECT_TRUE(legacy.run_persistence.enable_eval);
  EXPECT_EQ(legacy.run_persistence.eval_interval, 5000);

  UiState s{};
  s.run_persistence.enable_eval = false;
  s.run_persistence.eval_interval = 0;
  const auto loaded = parseUiStateJson(serializeUiStateJson(s));
  EXPECT_FALSE(loaded.run_persistence.enable_eval);
  EXPECT_EQ(loaded.run_persistence.eval_interval, 0);

  const auto clamped_low = parseUiStateJson(R"({"run_eval_interval": -100})");
  EXPECT_EQ(clamped_low.run_persistence.eval_interval, 0);
  const auto clamped_high = parseUiStateJson(R"({"run_eval_interval": 9999999})");
  EXPECT_EQ(clamped_high.run_persistence.eval_interval, 500000);
}

TEST(TrainingSessionTest, EvalScheduleDecisionRespectsEnableAndEvalAll) {
  EXPECT_TRUE(shouldRunPeriodicEval(true, 5000, 5000, 20000, 614));
  EXPECT_TRUE(shouldRunPeriodicEval(true, 2500, 7500, 20000, 77));
  EXPECT_FALSE(shouldRunPeriodicEval(false, 5000, 5000, 20000, 614));
  EXPECT_FALSE(shouldRunPeriodicEval(true, 0, 5000, 20000, 614));
  EXPECT_FALSE(shouldRunPeriodicEval(true, 5000, 20000, 20000, 614));
  EXPECT_FALSE(shouldRunPeriodicEval(true, 5000, 5000, 20000, 0));
  EXPECT_FALSE(shouldRunPeriodicEval(true, 2500, 2501, 20000, 77));
  EXPECT_FALSE(shouldRunPeriodicEval(true, 5000, 0, 20000, 77));
}

TEST(EvaluatorCancelTest, CancelMidRunLeavesSummaryClean) {
  DiffuseEvaluator evaluator;
  FramePrefetcher prefetcher;
  GaussianModel model;
  PhaseArena arena;
  CameraFrameMeta cam{};
  cam.uid = 1;
  cam.width = 16;
  cam.height = 16;
  std::vector<CameraFrameMeta> frames = {cam, cam};
  std::vector<uint32_t> eval_indices = {0u, 1u};
  std::vector<uint32_t> train_indices = {0u};
  std::vector<float> exp_ev, col_off;
  EvalOptions opts{};
  EvalSummary summary{};
  summary.num_views = 99;  // Must be cleared even on immediate cancellation
  std::string err = "stale";
  bool cancelled = false;
  int progress_calls = 0;

  const bool ok = evaluate_dataset_views_checked(
      evaluator, prefetcher, frames, eval_indices, train_indices, model, nullptr,
      /*use_mask=*/false, /*use_exposure_correction=*/false, exp_ev, col_off,
      /*sb_min_beta=*/0.25f, opts, arena, summary, err, /*stream=*/nullptr,
      [&](int, int) { ++progress_calls; },
      []() { return true; },
      &cancelled);

  EXPECT_FALSE(ok);
  EXPECT_TRUE(cancelled);
  EXPECT_TRUE(err.empty());
  EXPECT_EQ(summary.num_views, 0);
  EXPECT_TRUE(summary.per_view.empty());
  EXPECT_EQ(progress_calls, 0);
}

TEST(TelemetryMathTest, VramBreakdownClampsSkewAndComputesBytesPerSplat) {
  using namespace geosun::splat::gui::telemetry;
  constexpr size_t kGiB = size_t{1} << 30;
  constexpr size_t kMiB = size_t{1} << 20;

  // Normal case: tracked 2.5 GiB inside 3.0 GiB process inside 5.0 GiB device used.
  VramBreakdownInput in{};
  in.device_total_bytes = 16 * kGiB;
  in.device_used_bytes = 5 * kGiB;
  in.dxgi_valid = true;
  in.process_used_bytes = 3 * kGiB;
  in.process_budget_bytes = 14 * kGiB;
  in.model_bytes = 1024 * kMiB;
  in.optimizer_bytes = 819 * kMiB;
  in.grad_density_bytes = 410 * kMiB;
  in.arena_mapped_bytes = 205 * kMiB;
  in.arena_peak_bytes = 320 * kMiB;
  in.frame_io_viewer_bytes = 102 * kMiB;
  in.splat_count = 3000000;
  in.is_training_model = true;

  const VramBreakdown out = computeVramBreakdown(in);
  EXPECT_TRUE(out.dxgi_valid);
  EXPECT_EQ(out.tracked_total_bytes, (1024 + 819 + 410 + 205 + 102) * kMiB);
  EXPECT_EQ(out.runtime_overhead_bytes, 3 * kGiB - out.tracked_total_bytes);
  EXPECT_EQ(out.process_used_bytes, 3 * kGiB);
  EXPECT_EQ(out.other_process_bytes, 2 * kGiB);
  EXPECT_NEAR(out.bytes_per_splat,
              static_cast<double>((1024 + 819 + 410) * kMiB) / 3000000.0, 1e-3);

  // Skewed WDDM/CUDA case: device_used < process_used < tracked_total -> saturates cleanly to 0.
  VramBreakdownInput skewed{};
  skewed.device_total_bytes = 16 * kGiB;
  skewed.device_used_bytes = 2 * kGiB;
  skewed.dxgi_valid = true;
  skewed.process_used_bytes = 2560 * kMiB;
  skewed.model_bytes = 1536 * kMiB;
  skewed.optimizer_bytes = 1024 * kMiB;
  skewed.grad_density_bytes = 512 * kMiB;
  const VramBreakdown out_skew = computeVramBreakdown(skewed);
  EXPECT_EQ(out_skew.other_process_bytes, 0u);
  EXPECT_EQ(out_skew.runtime_overhead_bytes, 0u);
  EXPECT_EQ(out_skew.process_used_bytes, 3 * kGiB);

  // Fallback without DXGI & standalone model bytes_per_splat.
  VramBreakdownInput standalone{};
  standalone.device_total_bytes = 16 * kGiB;
  standalone.device_used_bytes = 4 * kGiB;
  standalone.dxgi_valid = false;
  standalone.model_bytes = 300 * kMiB;
  standalone.splat_count = 1000000;
  standalone.is_training_model = false;
  const VramBreakdown out_st = computeVramBreakdown(standalone);
  EXPECT_FALSE(out_st.dxgi_valid);
  EXPECT_EQ(out_st.process_used_bytes, 300 * kMiB);
  EXPECT_EQ(out_st.runtime_overhead_bytes, 0u);
  EXPECT_EQ(out_st.other_process_bytes, 4 * kGiB - 300 * kMiB);
  EXPECT_NEAR(out_st.bytes_per_splat, static_cast<double>(300 * kMiB) / 1000000.0, 1e-3);
}

TEST(TelemetryMathTest, StepTimingSummaryHandlesWarmupSkewAndBottleneck) {
  using namespace geosun::splat::gui::telemetry;

  // Normal steady-state breakdown.
  StepTimingInput in{};
  in.gpu_valid = true;
  in.raster_fwd_ms = 4.0;
  in.app_fwd_ms = 1.0;
  in.losses_ms = 3.0;
  in.app_bwd_ms = 1.5;
  in.raster_bwd_ms = 9.0;
  in.opt_reg_ms = 2.0;
  in.gpu_step_total_ms = 20.5;
  in.mrnf_amortized_ms = 0.5;
  in.morton_amortized_ms = 0.2;
  in.prefetch_wait_ms = 0.8;
  in.wall_step_ms = 25.0;

  const StepTimingSummary s = buildStepTimingSummary(in);
  EXPECT_TRUE(s.valid);
  EXPECT_NEAR(s.total_ms, 25.0, 1e-6);
  EXPECT_EQ(s.bottleneck_index, 1);  // raster_bwd = 9.0 ms
  EXPECT_TRUE(s.stages[1].is_bottleneck);
  EXPECT_NEAR(s.stages[3].ms, 2.5, 1e-6);   // app_fwd + app_bwd
  EXPECT_NEAR(s.stages[5].ms, 0.7, 1e-6);   // mrnf + morton
  EXPECT_NEAR(s.stages[7].ms, 3.0, 1e-6);   // other host/viewport
  double pct_sum = 0.0;
  for (size_t i = 0; i < s.stages.size(); ++i) {
    EXPECT_TRUE(std::isfinite(s.stages[i].pct));
    EXPECT_GE(s.stages[i].pct, 0.0);
    EXPECT_LE(s.stages[i].pct, 100.0);
    EXPECT_EQ(s.stages[i].is_bottleneck, static_cast<int>(i) == s.bottleneck_index);
    pct_sum += s.stages[i].pct;
  }
  EXPECT_NEAR(pct_sum, 100.0, 1e-4);

  // Warmup zero state must never divide by zero.
  const StepTimingSummary empty = buildStepTimingSummary(StepTimingInput{});
  EXPECT_FALSE(empty.valid);
  EXPECT_EQ(empty.bottleneck_index, -1);
  for (const auto& st : empty.stages) {
    EXPECT_DOUBLE_EQ(st.ms, 0.0);
    EXPECT_DOUBLE_EQ(st.pct, 0.0);
  }

  // Skewed wall_step_ms < gpu_total + NaN guard.
  StepTimingInput skew = in;
  skew.wall_step_ms = 10.0;
  skew.prefetch_wait_ms = std::numeric_limits<double>::quiet_NaN();
  skew.mrnf_amortized_ms = -1.0;
  const StepTimingSummary s_skew = buildStepTimingSummary(skew);
  EXPECT_TRUE(s_skew.valid);
  EXPECT_DOUBLE_EQ(s_skew.stages[7].ms, 0.0);
  EXPECT_DOUBLE_EQ(s_skew.stages[6].ms, 0.0);
  double skew_pct = 0.0;
  for (const auto& st : s_skew.stages) {
    EXPECT_TRUE(std::isfinite(st.ms) && st.ms >= 0.0);
    EXPECT_TRUE(std::isfinite(st.pct) && st.pct >= 0.0 && st.pct <= 100.0);
    skew_pct += st.pct;
  }
  EXPECT_NEAR(skew_pct, 100.0, 1e-4);
}

TEST(TelemetryMathTest, EvalUiModeMappingAndResumeReconciliation) {
  using namespace geosun::splat::gui::telemetry;

  EXPECT_EQ(deriveEvalUiMode(true, false), EvalUiMode::Holdout);
  EXPECT_EQ(deriveEvalUiMode(true, true), EvalUiMode::EvalAll);
  EXPECT_EQ(deriveEvalUiMode(false, true), EvalUiMode::SkipEval);
  EXPECT_EQ(deriveEvalUiMode(false, false), EvalUiMode::SkipEval);

  // Fresh scene: SkipEval sets eval_all = true so 100% frames train.
  bool en = true;
  bool eval_all = false;
  int test_every = 8;
  applyEvalUiMode(EvalUiMode::SkipEval, /*has_holdout_resume_ckpt=*/false, 8, en, eval_all, test_every);
  EXPECT_FALSE(en);
  EXPECT_TRUE(eval_all);

  // Attached holdout checkpoint: SkipEval preserves eval_all = false.
  en = true;
  eval_all = false;
  applyEvalUiMode(EvalUiMode::SkipEval, /*has_holdout_resume_ckpt=*/true, 8, en, eval_all, test_every);
  EXPECT_FALSE(en);
  EXPECT_FALSE(eval_all);

  // EvalAll sets enable_eval = true, eval_all = true.
  applyEvalUiMode(EvalUiMode::EvalAll, false, 8, en, eval_all, test_every);
  EXPECT_TRUE(en);
  EXPECT_TRUE(eval_all);

  // Holdout restores test_every >= 2 from defaults when test_every < 2.
  test_every = 0;
  applyEvalUiMode(EvalUiMode::Holdout, false, 10, en, eval_all, test_every);
  EXPECT_TRUE(en);
  EXPECT_FALSE(eval_all);
  EXPECT_EQ(test_every, 10);

  test_every = 1;
  applyEvalUiMode(EvalUiMode::Holdout, false, 1, en, eval_all, test_every);
  EXPECT_EQ(test_every, 2);
}

TEST(TrainingSessionTest, PausedManualEvalRecordSurvivesResumeAndFinalEval) {
  const auto root = std::filesystem::temp_directory_path() / "gsplat_test_paused_manual_eval_survives";
  const auto data_dir = root / "dataset";
  const auto out_dir = root / "out";
  std::error_code ec;
  std::filesystem::remove_all(root, ec);
  std::filesystem::create_directories(data_dir / "sparse" / "0", ec);
  std::filesystem::create_directories(data_dir / "images", ec);
  std::filesystem::create_directories(out_dir, ec);

  auto append_le = [](std::vector<uint8_t>& buf, auto val) {
    const size_t pos = buf.size();
    buf.resize(pos + sizeof(val));
    std::memcpy(buf.data() + pos, &val, sizeof(val));
  };

  auto write_jpeg = [](const std::filesystem::path& path, int w, int h, uint8_t r, uint8_t g, uint8_t b) {
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    for (size_t i = 0; i < static_cast<size_t>(w * h); ++i) {
      rgb[i * 3 + 0] = r;
      rgb[i * 3 + 1] = g;
      rgb[i * 3 + 2] = b;
    }
    tjhandle tj = tjInitCompress();
    if (!tj) return false;
    unsigned char* jbuf = nullptr;
    unsigned long jsz = 0;
    const int rc = tjCompress2(tj, rgb.data(), w, 0, h, TJPF_RGB,
                               &jbuf, &jsz, TJSAMP_444, 95, TJFLAG_FASTDCT);
    if (rc != 0 || !jbuf) {
      tjDestroy(tj);
      return false;
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(jbuf), static_cast<std::streamsize>(jsz));
    tjFree(jbuf);
    tjDestroy(tj);
    return static_cast<bool>(ofs);
  };

  ASSERT_TRUE(write_jpeg(data_dir / "images" / "img_0001.jpg", 32, 32, 180, 120, 90));
  ASSERT_TRUE(write_jpeg(data_dir / "images" / "img_0002.jpg", 32, 32, 175, 125, 95));

  {
    std::vector<uint8_t> cams;
    append_le(cams, uint64_t{1});
    append_le(cams, uint32_t{1});
    append_le(cams, int32_t{1});  // PINHOLE
    append_le(cams, uint64_t{32});
    append_le(cams, uint64_t{32});
    for (double p : {32.0, 32.0, 16.0, 16.0}) append_le(cams, p);
    std::ofstream ofs(data_dir / "sparse" / "0" / "cameras.bin", std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(cams.data()), static_cast<std::streamsize>(cams.size()));
  }
  {
    std::vector<uint8_t> imgs;
    append_le(imgs, uint64_t{2});
    for (uint32_t id = 1; id <= 2; ++id) {
      append_le(imgs, id);
      for (double q : {1.0, 0.0, 0.0, 0.0}) append_le(imgs, q);
      for (double t : {0.0, 0.0, 2.0 + 0.1 * static_cast<double>(id)}) append_le(imgs, t);
      append_le(imgs, int32_t{1});
      const std::string rel = (id == 1) ? "img_0001.jpg" : "img_0002.jpg";
      imgs.insert(imgs.end(), rel.begin(), rel.end());
      imgs.push_back('\0');
      append_le(imgs, uint64_t{0});
    }
    std::ofstream ofs(data_dir / "sparse" / "0" / "images.bin", std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(imgs.data()), static_cast<std::streamsize>(imgs.size()));
  }
  {
    std::ofstream ofs(data_dir / "sparse" / "0" / "points3D.ply", std::ios::binary);
    ofs << "ply\nformat binary_little_endian 1.0\nelement vertex 4\n"
        << "property float x\nproperty float y\nproperty float z\n"
        << "property float nx\nproperty float ny\nproperty float nz\n"
        << "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
    const float pts[4][3] = {
        {-0.2f, -0.2f, 0.0f}, {0.2f, -0.2f, 0.0f}, {-0.2f, 0.2f, 0.0f}, {0.2f, 0.2f, 0.0f}};
    for (int i = 0; i < 4; ++i) {
      uint8_t row[27]{};
      std::memcpy(row, pts[i], 12);
      row[24] = 180;
      row[25] = 120;
      row[26] = 90;
      ofs.write(reinterpret_cast<const char*>(row), 27);
    }
  }

  TrainingSession session;
  std::string err;
  ASSERT_TRUE(session.initializeRuntime(err)) << err;
  ASSERT_TRUE(session.startLoadDatasetAsync(data_dir, err, /*auto_load_config=*/false)) << err;

  LoadCompletion load_done{};
  for (int i = 0; i < 400 && !load_done.completed; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    load_done = session.consumeCompletedLoad();
  }
  ASSERT_TRUE(load_done.completed && load_done.success) << load_done.error;

  // Applying persisted SkipEval preference on fresh load must not trip needsDatasetReload().
  session.applyInitialSkipEvalPreference();
  EXPECT_TRUE(session.config().eval_all);
  EXPECT_EQ(session.valCameraCount(), 0);
  EXPECT_FALSE(session.needsDatasetReload());

  auto& cfg = session.config();
  cfg.iterations = 600;
  cfg.max_cap = 1000;
  cfg.eval_all = false;
  cfg.test_every = 2;
  cfg.use_mask = false;
  cfg.use_depth_loss = false;
  cfg.use_normal_loss = false;
  cfg.use_skybox = false;
  cfg.use_exposure_correction = false;
  cfg.sb_lobes = 0;
  cfg.stop_refine = 0;
  cfg.grow_until_iter = 0;
  cfg.morton_reorder_interval = 0;

  TrainingLaunchOptions launch{};
  launch.output_dir = out_dir;
  launch.persistence.save_log_and_config = false;
  launch.persistence.save_eval_summary = true;
  launch.persistence.enable_eval = true;
  launch.persistence.eval_interval = 0;  // Final eval only
  launch.persistence.save_checkpoint = false;
  launch.persistence.auto_export_sog = false;
  launch.persistence.auto_export_ply = false;

  ASSERT_TRUE(session.startTraining(launch, err)) << err;

  // Pause promptly once training starts (or before completion).
  bool paused_ok = false;
  for (int i = 0; i < 1000; ++i) {
    const auto st = session.stats();
    if (st.state == SessionState::Training && st.iteration >= 1) {
      session.pauseTraining();
      break;
    }
    if (st.state == SessionState::Completed || st.state == SessionState::Failed) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  for (int i = 0; i < 500; ++i) {
    const auto st = session.stats();
    if (st.state == SessionState::Paused) {
      paused_ok = true;
      break;
    }
    if (st.state == SessionState::Completed || st.state == SessionState::Failed) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  ASSERT_TRUE(paused_ok) << "Failed to pause mid-run before completion";

  ASSERT_TRUE(session.startManualEval(/*save_summary_json=*/true, err)) << err;
  ManualEvalCompletion mev{};
  for (int i = 0; i < 1000 && !mev.completed; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    mev = session.consumeManualEvalCompletion();
  }
  ASSERT_TRUE(mev.completed && mev.success) << mev.error;

  // Resume and let training finish + run final eval.
  session.pauseTraining();
  for (int i = 0; i < 2000; ++i) {
    const auto st = session.stats();
    if (st.state == SessionState::Completed || st.state == SessionState::Failed) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_EQ(session.stats().state, SessionState::Completed) << session.stats().last_error;

  const auto eval_json_path = out_dir / "eval_summary.json";
  ASSERT_TRUE(std::filesystem::exists(eval_json_path));
  std::ifstream ifs(eval_json_path);
  const auto j = nlohmann::json::parse(ifs);
  ASSERT_TRUE(j.contains("history") && j["history"].is_array());
  EXPECT_EQ(j["history"].size(), 2u);

  // Post-completion UI edits to session.config().eval_all must not skew trainer's actual manual eval scope.
  EXPECT_FALSE(session.manualEvalIsEvalAll());
  session.config().eval_all = true;
  EXPECT_FALSE(session.manualEvalIsEvalAll());

  session.shutdown();
  std::filesystem::remove_all(root, ec);
}
#endif

}  // namespace
}  // namespace geosun::splat::app
