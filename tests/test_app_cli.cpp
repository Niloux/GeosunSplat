/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "app/cli_parser.hpp"
#include "app/headless_run_coordinator.hpp"
#include "app/runtime_context.hpp"
#include "model/train_config.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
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

}  // namespace
}  // namespace geosun::splat::app
