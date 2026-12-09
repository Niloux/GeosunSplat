/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/training_session.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "core/skybox_sh_snapshot.hpp"
#include "core/skybox_shell.hpp"
#include "core/splat_data.hpp"
#include "core/splat_export_prepare.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/size_bucketed_pool.hpp"
#include "io/exporter.hpp"
#include "io/loader.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <memory>
#include <mutex>
#include <thread>
#include <variant>
#include <vector>

namespace {

    namespace fs = std::filesystem;

    struct ScopedTempDir {
        fs::path path;

        explicit ScopedTempDir(const std::string& tag) {
            const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
            path = fs::temp_directory_path() / ("geosunsplat_export_test_" + tag + "_" + std::to_string(ticks));
            std::error_code ec;
            fs::create_directories(path, ec);
        }

        ~ScopedTempDir() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    };

    lfs::core::SplatData make_synthetic_splat(
        const size_t n,
        const int max_sh_degree,
        const int active_sh_degree,
        const int sb_lobes,
        const lfs::core::Device device = lfs::core::Device::CUDA) {

        std::vector<float> means_v(n * 3, 0.0f);
        std::vector<float> sh0_v(n * 3, 0.25f);
        std::vector<float> scaling_v(n * 3, -3.0f);
        std::vector<float> rotation_v(n * 4, 0.0f);
        std::vector<float> opacity_v(n, 1.5f);

        for (size_t i = 0; i < n; ++i) {
            means_v[i * 3 + 0] = static_cast<float>(i % 16) * 0.25f - 2.0f;
            means_v[i * 3 + 1] = static_cast<float>((i / 16) % 16) * 0.25f - 2.0f;
            means_v[i * 3 + 2] = static_cast<float>(i) * 0.01f;
            sh0_v[i * 3 + 0] = 0.1f + 0.01f * static_cast<float>(i % 10);
            rotation_v[i * 4 + 0] = 1.0f;
        }

        const size_t rest_k = max_sh_degree > 0
                                  ? static_cast<size_t>((max_sh_degree + 1) * (max_sh_degree + 1) - 1)
                                  : 0;
        lfs::core::Tensor shN_canon;
        if (rest_k > 0) {
            std::vector<float> shN_v(n * rest_k * 3, 0.0f);
            for (size_t i = 0; i < n; ++i) {
                for (size_t k = 0; k < rest_k; ++k) {
                    const float val = 0.02f * static_cast<float>((k + 1) + (i % 5));
                    shN_v[(i * rest_k + k) * 3 + 0] = val;
                    shN_v[(i * rest_k + k) * 3 + 1] = -val;
                    shN_v[(i * rest_k + k) * 3 + 2] = val * 0.5f;
                }
            }
            shN_canon = lfs::core::Tensor::from_vector(
                shN_v, lfs::core::TensorShape({n, rest_k, 3}), device);
        }

        lfs::core::SplatData splat(
            max_sh_degree,
            lfs::core::Tensor::from_vector(means_v, lfs::core::TensorShape({n, 3}), device),
            lfs::core::Tensor::from_vector(sh0_v, lfs::core::TensorShape({n, 1, 3}), device),
            std::move(shN_canon),
            lfs::core::Tensor::from_vector(scaling_v, lfs::core::TensorShape({n, 3}), device),
            lfs::core::Tensor::from_vector(rotation_v, lfs::core::TensorShape({n, 4}), device),
            lfs::core::Tensor::from_vector(opacity_v, lfs::core::TensorShape({n, 1}), device),
            5.0f,
            lfs::core::SplatData::ShNLayout::Canonical);
        splat.set_active_sh_degree(std::clamp(active_sh_degree, 0, max_sh_degree));

        if (sb_lobes > 0) {
            const size_t sb_cols = static_cast<size_t>(sb_lobes * lfs::core::SplatData::SB_PARAMS_PER_LOBE);
            std::vector<float> sb_v(n * sb_cols, 0.0f);
            for (size_t i = 0; i < n; ++i) {
                for (int l = 0; l < sb_lobes; ++l) {
                    const size_t base = i * sb_cols + static_cast<size_t>(l * lfs::core::SplatData::SB_PARAMS_PER_LOBE);
                    sb_v[base + 0] = 0.3f + 0.1f * static_cast<float>(l);
                    sb_v[base + 1] = 0.4f;
                    sb_v[base + 2] = 0.5f;
                    sb_v[base + 3] = 1.1f;
                    sb_v[base + 4] = 0.7f;
                    sb_v[base + 5] = 0.9f;
                }
            }
            splat.set_sb_params(
                lfs::core::Tensor::from_vector(sb_v, lfs::core::TensorShape({n, sb_cols}), device),
                sb_lobes);
        }
        return splat;
    }

    lfs::core::SkyboxSHSnapshot make_non_black_skybox() {
        lfs::core::SkyboxSHSnapshot sky{};
        sky.degree = 1;
        sky.coeffs[0] = 0.2f;
        sky.coeffs[1] = 0.4f;
        sky.coeffs[2] = 0.9f;
        return sky;
    }

    TEST(ExportPrepareTest, ShDegreeTruncationAndClamping) {
        auto splat = make_synthetic_splat(32, /*max_sh=*/3, /*active_sh=*/2, /*sb_lobes=*/0);
        const auto orig_shN_cpu = splat.shN_canonical().cpu().contiguous();
        const float* orig_ptr = orig_shN_cpu.ptr<float>();

        // -1 follows active effective degree (min(2, 3) == 2).
        {
            const auto prep = lfs::core::prepare_splat_for_export(
                splat, nullptr, {.sh_degree = -1, .include_sb = false, .include_background = false});
            EXPECT_EQ(prep.effective_sh_degree, 2);
            EXPECT_EQ(prep.splat.get_max_sh_degree(), 2);
            EXPECT_EQ(prep.splat.get_active_sh_degree(), 2);
            EXPECT_EQ(prep.splat.max_sh_coeffs_rest(), 8u);

            const auto trunc_cpu = prep.splat.shN_canonical().cpu().contiguous();
            const float* trunc_ptr = trunc_cpu.ptr<float>();
            for (size_t i = 0; i < 32; ++i) {
                for (size_t k = 0; k < 8; ++k) {
                    for (size_t c = 0; c < 3; ++c) {
                        EXPECT_NEAR(trunc_ptr[(i * 8 + k) * 3 + c], orig_ptr[(i * 15 + k) * 3 + c], 1e-6f);
                    }
                }
            }
        }

        // Requesting degree 3 clamps down to active degree 2 (no zero padding).
        {
            const auto prep = lfs::core::prepare_splat_for_export(
                splat, nullptr, {.sh_degree = 3, .include_sb = false, .include_background = false});
            EXPECT_EQ(prep.effective_sh_degree, 2);
            EXPECT_EQ(prep.splat.get_max_sh_degree(), 2);
        }

        // Requesting degree 1 truncates to 1 (3 rest coeffs).
        {
            const auto prep = lfs::core::prepare_splat_for_export(
                splat, nullptr, {.sh_degree = 1, .include_sb = false, .include_background = false});
            EXPECT_EQ(prep.effective_sh_degree, 1);
            EXPECT_EQ(prep.splat.get_max_sh_degree(), 1);
            EXPECT_EQ(prep.splat.max_sh_coeffs_rest(), 3u);
        }

        // Requesting degree 0 drops shN.
        {
            const auto prep = lfs::core::prepare_splat_for_export(
                splat, nullptr, {.sh_degree = 0, .include_sb = false, .include_background = false});
            EXPECT_EQ(prep.effective_sh_degree, 0);
            EXPECT_EQ(prep.splat.get_max_sh_degree(), 0);
            EXPECT_EQ(prep.splat.max_sh_coeffs_rest(), 0u);
        }
    }

    TEST(ExportPrepareTest, SbRetainAndStrip) {
        auto splat = make_synthetic_splat(16, /*max_sh=*/2, /*active_sh=*/2, /*sb_lobes=*/2);

        const auto kept = lfs::core::prepare_splat_for_export(
            splat, nullptr, {.sh_degree = -1, .include_sb = true, .include_background = false});
        EXPECT_TRUE(kept.splat.has_spherical_beta());
        EXPECT_EQ(kept.exported_sb_lobes, 2);
        EXPECT_EQ(kept.splat.get_sb_lobes(), 2);

        const auto stripped = lfs::core::prepare_splat_for_export(
            splat, nullptr, {.sh_degree = -1, .include_sb = false, .include_background = false});
        EXPECT_FALSE(stripped.splat.has_spherical_beta());
        EXPECT_EQ(stripped.exported_sb_lobes, 0);
        EXPECT_EQ(stripped.splat.get_sb_lobes(), 0);
    }

    TEST(ExportPrepareTest, MergeSkyboxBackgroundWithAndWithoutSb) {
        constexpr size_t kFgRows = 24;
        auto splat = make_synthetic_splat(kFgRows, /*max_sh=*/2, /*active_sh=*/2, /*sb_lobes=*/2);
        const auto sky = make_non_black_skybox();

        lfs::core::SkyboxShellOptions shell_opts;
        shell_opts.subdivisions = 2; // small deterministic shell for fast tests

        // Background disabled
        {
            const auto no_bg = lfs::core::prepare_splat_for_export(
                splat, &sky, {.sh_degree = 1, .include_sb = true, .include_background = false}, shell_opts);
            EXPECT_FALSE(no_bg.merged_background);
            EXPECT_EQ(no_bg.foreground_count, kFgRows);
            EXPECT_EQ(no_bg.background_count, 0u);
            EXPECT_EQ(no_bg.splat.size(), kFgRows);
        }

        // Black skybox produces no background merge even when requested
        {
            lfs::core::SkyboxSHSnapshot black_sky{};
            constexpr float kBlackDc = -0.5f / 0.28209479177387814f;
            black_sky.degree = 0;
            black_sky.coeffs[0] = kBlackDc;
            black_sky.coeffs[1] = kBlackDc;
            black_sky.coeffs[2] = kBlackDc;
            const auto black_res = lfs::core::prepare_splat_for_export(
                splat, &black_sky, {.sh_degree = 1, .include_sb = true, .include_background = true}, shell_opts);
            EXPECT_FALSE(black_res.merged_background);
            EXPECT_EQ(black_res.splat.size(), kFgRows);
        }

        // Merged with SB retained: foreground SB preserved, background SB silenced (-10 in RGB, 0 in dir/beta)
        {
            const auto merged = lfs::core::prepare_splat_for_export(
                splat, &sky, {.sh_degree = 1, .include_sb = true, .include_background = true}, shell_opts);
            EXPECT_TRUE(merged.merged_background);
            EXPECT_EQ(merged.foreground_count, kFgRows);
            EXPECT_GT(merged.background_count, 0u);
            EXPECT_EQ(merged.splat.size(), merged.foreground_count + merged.background_count);
            EXPECT_EQ(merged.effective_sh_degree, 1);
            EXPECT_TRUE(merged.splat.has_spherical_beta());
            EXPECT_EQ(merged.exported_sb_lobes, 2);

            const auto sb_cpu = merged.splat.sb_params_raw().cpu().contiguous();
            const float* sb_ptr = sb_cpu.ptr<float>();
            const size_t sb_cols = 2 * lfs::core::SplatData::SB_PARAMS_PER_LOBE;

            // Foreground row 0 retains positive color values
            EXPECT_NEAR(sb_ptr[0], 0.3f, 1e-5f);
            EXPECT_NEAR(sb_ptr[5], 0.9f, 1e-5f);

            // Every background row has -10.0f in RGB channels [0..2] and 0.0f in [3..5] for every lobe
            for (size_t row = merged.foreground_count; row < merged.splat.size(); ++row) {
                for (int l = 0; l < 2; ++l) {
                    const size_t base = row * sb_cols + static_cast<size_t>(l * 6);
                    EXPECT_FLOAT_EQ(sb_ptr[base + 0], -10.0f);
                    EXPECT_FLOAT_EQ(sb_ptr[base + 1], -10.0f);
                    EXPECT_FLOAT_EQ(sb_ptr[base + 2], -10.0f);
                    EXPECT_FLOAT_EQ(sb_ptr[base + 3], 0.0f);
                    EXPECT_FLOAT_EQ(sb_ptr[base + 4], 0.0f);
                    EXPECT_FLOAT_EQ(sb_ptr[base + 5], 0.0f);
                }
            }
        }

        // Merged with SB stripped
        {
            const auto merged_no_sb = lfs::core::prepare_splat_for_export(
                splat, &sky, {.sh_degree = 1, .include_sb = false, .include_background = true}, shell_opts);
            EXPECT_TRUE(merged_no_sb.merged_background);
            EXPECT_FALSE(merged_no_sb.splat.has_spherical_beta());
            EXPECT_EQ(merged_no_sb.exported_sb_lobes, 0);
        }
    }

    TEST(ExportPrepareTest, PlyAndSogRoundTripMergedModel) {
        ScopedTempDir tmp("roundtrip");
        auto splat = make_synthetic_splat(128, /*max_sh=*/3, /*active_sh=*/3, /*sb_lobes=*/2);
        const auto sky = make_non_black_skybox();

        lfs::core::SkyboxShellOptions shell_opts;
        shell_opts.subdivisions = 2;

        auto loader = lfs::io::Loader::create();
        ASSERT_TRUE(loader != nullptr);

        // PLY round-trip: SH=1, SB=2, merged background
        {
            const auto prep = lfs::core::prepare_splat_for_export(
                splat, &sky, {.sh_degree = 1, .include_sb = true, .include_background = true}, shell_opts);
            const fs::path ply_path = tmp.path / "merged_sh1_sb2.ply";
            const auto save_res = lfs::io::save_ply(prep.splat, {.output_path = ply_path, .binary = true});
            ASSERT_TRUE(save_res.has_value()) << save_res.error().format();

            const auto load_res = loader->load(ply_path);
            ASSERT_TRUE(load_res.has_value()) << load_res.error().format();
            ASSERT_TRUE(std::holds_alternative<std::shared_ptr<lfs::core::SplatData>>(load_res->data));
            const auto& loaded = *std::get<std::shared_ptr<lfs::core::SplatData>>(load_res->data);
            EXPECT_EQ(loaded.size(), prep.splat.size());
            EXPECT_EQ(loaded.get_max_sh_degree(), 1);
            EXPECT_TRUE(loaded.has_spherical_beta());
            EXPECT_EQ(loaded.get_sb_lobes(), 2);
        }

        // SOG round-trip: SH=1, SB stripped (SOG v2), merged background
        {
            const auto prep = lfs::core::prepare_splat_for_export(
                splat, &sky, {.sh_degree = 1, .include_sb = false, .include_background = true}, shell_opts);
            const fs::path sog_path = tmp.path / "merged_sh1.sog";
            const auto save_res = lfs::io::save_sog(
                prep.splat, {.output_path = sog_path, .kmeans_iterations = 4, .use_gpu = true});
            ASSERT_TRUE(save_res.has_value()) << save_res.error().format();

            const auto load_res = loader->load(sog_path);
            ASSERT_TRUE(load_res.has_value()) << load_res.error().format();
            ASSERT_TRUE(std::holds_alternative<std::shared_ptr<lfs::core::SplatData>>(load_res->data));
            const auto& loaded = *std::get<std::shared_ptr<lfs::core::SplatData>>(load_res->data);
            EXPECT_EQ(loaded.size(), prep.splat.size());
            EXPECT_EQ(loaded.get_max_sh_degree(), 1);
            EXPECT_FALSE(loaded.has_spherical_beta());
        }
    }

    TEST(ExportPrepareTest, SessionAsyncExportReleasesStreamCleanly) {
        ScopedTempDir tmp("session_export_stream");
        struct LoggerScope {
            bool initialized_here = false;
            explicit LoggerScope(const fs::path& log_dir) {
                if (!lfs::core::Logger::get().is_ready()) {
                    lfs::core::Logger::get().init(
                        lfs::core::LogLevel::Info, "", "", false, lfs::core::path_to_utf8(log_dir));
                    initialized_here = true;
                }
            }
            ~LoggerScope() {
                if (initialized_here) {
                    lfs::core::Logger::get().reset_for_testing();
                }
            }
        } logger_scope(tmp.path);
        ASSERT_TRUE(lfs::core::Logger::get().is_ready());

        constexpr size_t kRows = 180000;
        auto splat = make_synthetic_splat(kRows, /*max_sh=*/0, /*active_sh=*/0, /*sb_lobes=*/0);
        const fs::path input_ply = tmp.path / "input.ply";
        const auto init_save = lfs::io::save_ply(splat, {.output_path = input_ply, .binary = true});
        ASSERT_TRUE(init_save.has_value()) << init_save.error().format();

        lfs::app::TrainingSession session;
        std::string err;
        ASSERT_TRUE(session.loadStandaloneFile(input_ply, err)) << err;
        ASSERT_NE(session.standaloneSplatPtr(), nullptr);

        std::vector<bool> delete_flags(kRows, false);
        delete_flags[0] = true;
        const auto del_mask = lfs::core::Tensor::from_vector(
            delete_flags, lfs::core::TensorShape({kRows}), lfs::core::Device::CUDA);
        session.standaloneSplatPtr()->soft_delete(del_mask);

        struct TrainingActiveScope {
            bool prev = lfs::core::SizeBucketedPool::instance().is_training_active();
            TrainingActiveScope() { lfs::core::SizeBucketedPool::instance().set_training_active(true); }
            ~TrainingActiveScope() { lfs::core::SizeBucketedPool::instance().set_training_active(prev); }
        } training_active_scope;

        std::mutex log_mutex;
        std::vector<std::string> bad_logs;
        bool saw_export_info = false;
        const auto log_token = lfs::core::Logger::get().add_log_handler(
            [&](const lfs::core::LogLevel level, const lfs::core::SourceSite&, const std::string_view msg) {
                if (msg.find("已导出 PLY") != std::string_view::npos) {
                    std::lock_guard<std::mutex> lk(log_mutex);
                    saw_export_info = true;
                }
                if (level < lfs::core::LogLevel::Warn) {
                    return;
                }
                if (msg.find("skipping stream bridge") != std::string_view::npos ||
                    msg.find("cudaErrorInvalidResourceHandle") != std::string_view::npos ||
                    msg.find("LFS FAILURE REPORT") != std::string_view::npos) {
                    std::lock_guard<std::mutex> lk(log_mutex);
                    bad_logs.emplace_back(msg);
                }
            });
        struct LogHandlerScope {
            lfs::core::LogHandlerToken token;
            ~LogHandlerScope() { lfs::core::Logger::get().remove_log_handler(token); }
        } log_scope{log_token};

        (void)cudaGetLastError();

        const fs::path exported_ply = tmp.path / "exported.ply";
        ASSERT_TRUE(session.startExport(
            lfs::app::ExportRequest{
                .format = lfs::core::param::OutputFormat::PLY,
                .path = exported_ply,
                .options = {.sh_degree = 0, .include_sb = false, .include_background = false},
            },
            err))
            << err;

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        auto status = session.exportStatus();
        while (status.active && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            status = session.exportStatus();
        }
        ASSERT_FALSE(status.active) << "Export timed out";
        EXPECT_FALSE(status.last_error) << status.last_message;

        session.shutdown();
        lfs::core::SizeBucketedPool::instance().trim_cache();

        EXPECT_EQ(cudaGetLastError(), cudaSuccess);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        {
            std::lock_guard<std::mutex> lk(log_mutex);
            EXPECT_TRUE(saw_export_info);
            EXPECT_TRUE(bad_logs.empty()) << [&] {
                std::string joined;
                for (const auto& entry : bad_logs) {
                    joined += entry + "\n";
                }
                return joined;
            }();
        }

        ASSERT_TRUE(fs::exists(exported_ply));
        auto loader = lfs::io::Loader::create();
        ASSERT_TRUE(loader != nullptr);
        const auto reload_res = loader->load(exported_ply);
        ASSERT_TRUE(reload_res.has_value()) << reload_res.error().format();
        ASSERT_TRUE(std::holds_alternative<std::shared_ptr<lfs::core::SplatData>>(reload_res->data));
        const auto& reloaded = *std::get<std::shared_ptr<lfs::core::SplatData>>(reload_res->data);
        EXPECT_EQ(reloaded.size(), kRows - 1);
    }

} // namespace
