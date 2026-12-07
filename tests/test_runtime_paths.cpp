/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/environment.hpp"
#include "core/executable_path.hpp"
#include "core/path_utils.hpp"
#include "core/runtime_paths.hpp"
#include "product_identity.hpp"

#include <gtest/gtest.h>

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
            path = fs::temp_directory_path() / ("geosunsplat_test_" + tag + "_" + std::to_string(ticks));
            std::error_code ec;
            fs::create_directories(path, ec);
        }

        ~ScopedTempDir() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    };

    struct ScopedRuntimePathsReset {
        std::optional<std::string> prev_env;

        ScopedRuntimePathsReset()
            : prev_env(lfs::core::environment::value("GSPLAT_LOG_DIR")) {
            lfs::core::reset_runtime_log_paths();
            static_cast<void>(lfs::core::environment::set_value("GSPLAT_LOG_DIR", ""));
        }

        ~ScopedRuntimePathsReset() {
            lfs::core::reset_runtime_log_paths();
            static_cast<void>(lfs::core::environment::set_value("GSPLAT_LOG_DIR", prev_env.value_or("")));
        }
    };

    TEST(RuntimePathsTest, ExplicitLogFileTakesPrecedenceOverEnvAndOutput) {
        ScopedRuntimePathsReset guard;
        ScopedTempDir root("explicit");

        const auto env_dir = root.path / "env_logs";
        const auto out_dir = root.path / "output";
        const auto explicit_file = root.path / "custom" / "session.log";

        ASSERT_TRUE(lfs::core::environment::set_value("GSPLAT_LOG_DIR", lfs::core::path_to_utf8(env_dir)));
        lfs::core::configure_runtime_log_paths(explicit_file, out_dir);

        const auto resolved_dir = lfs::core::runtime_log_directory();
        const auto resolved_file = lfs::core::runtime_log_file();
        ASSERT_TRUE(resolved_dir.has_value());
        ASSERT_TRUE(resolved_file.has_value());
        EXPECT_EQ(*resolved_dir, explicit_file.parent_path());
        EXPECT_EQ(*resolved_file, explicit_file);
    }

    TEST(RuntimePathsTest, EnvLogDirTakesPrecedenceOverOutputDir) {
        ScopedRuntimePathsReset guard;
        ScopedTempDir root("env");

        const auto env_dir = root.path / "env_logs";
        const auto out_dir = root.path / "output";

        ASSERT_TRUE(lfs::core::environment::set_value("GSPLAT_LOG_DIR", lfs::core::path_to_utf8(env_dir)));
        lfs::core::configure_runtime_log_paths({}, out_dir);

        const auto resolved_dir = lfs::core::runtime_log_directory();
        const auto resolved_file = lfs::core::runtime_log_file();
        ASSERT_TRUE(resolved_dir.has_value());
        ASSERT_TRUE(resolved_file.has_value());
        EXPECT_EQ(*resolved_dir, env_dir);
        EXPECT_EQ(*resolved_file, env_dir / GSPLAT_LOG_FILENAME);
    }

    TEST(RuntimePathsTest, OutputDirResolvesToOutputLogsWithoutTouchingUserProfile) {
        ScopedRuntimePathsReset guard;
        ScopedTempDir root("output");

        const auto out_dir = root.path / "run_out";
        lfs::core::configure_runtime_log_paths({}, out_dir);

        const auto resolved_dir = lfs::core::runtime_log_directory();
        ASSERT_TRUE(resolved_dir.has_value());
        EXPECT_EQ(*resolved_dir, out_dir / "logs");
        EXPECT_EQ(lfs::core::path_to_utf8(*resolved_dir).find(".lichtfeld"), std::string::npos);
    }

    TEST(RuntimePathsTest, ExecutableDirFallbackUsesExeLogs) {
        ScopedRuntimePathsReset guard;
        const auto exe_dir = lfs::core::getExecutableDir();
        ASSERT_FALSE(exe_dir.empty());
        const auto expected_logs = exe_dir / "logs";
        std::error_code ec;
        const bool existed_before = fs::exists(expected_logs, ec);

        const auto resolved_dir = lfs::core::runtime_log_directory();
        ASSERT_TRUE(resolved_dir.has_value());
        EXPECT_EQ(*resolved_dir, expected_logs);

        if (!existed_before) {
            fs::remove_all(expected_logs, ec);
        }
    }

    TEST(RuntimePathsTest, AtomicWritePreservesExactBytes) {
        ScopedTempDir root("atomic");
        const auto target = root.path / "nested" / "breadcrumb.json";
        const std::string payload = "{\n  \"clean_exit\": true\n}\n";

        ASSERT_TRUE(lfs::core::write_text_file_atomically(target, payload));
        std::ifstream ifs(target, std::ios::binary);
        ASSERT_TRUE(ifs.is_open());
        const std::string actual((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        EXPECT_EQ(actual, payload);
    }

} // namespace
