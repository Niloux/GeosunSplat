/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/training_session.hpp"
#include "core/camera.hpp"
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
#include "training/rasterization/gsplat_rasterizer.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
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

    geosun::splat::core::SplatData make_synthetic_splat(
        const size_t n,
        const int max_sh_degree,
        const int active_sh_degree,
        const int sb_lobes,
        const geosun::splat::core::Device device = geosun::splat::core::Device::CUDA) {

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
        geosun::splat::core::Tensor shN_canon;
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
            shN_canon = geosun::splat::core::Tensor::from_vector(
                shN_v, geosun::splat::core::TensorShape({n, rest_k, 3}), device);
        }

        geosun::splat::core::SplatData splat(
            max_sh_degree,
            geosun::splat::core::Tensor::from_vector(means_v, geosun::splat::core::TensorShape({n, 3}), device),
            geosun::splat::core::Tensor::from_vector(sh0_v, geosun::splat::core::TensorShape({n, 1, 3}), device),
            std::move(shN_canon),
            geosun::splat::core::Tensor::from_vector(scaling_v, geosun::splat::core::TensorShape({n, 3}), device),
            geosun::splat::core::Tensor::from_vector(rotation_v, geosun::splat::core::TensorShape({n, 4}), device),
            geosun::splat::core::Tensor::from_vector(opacity_v, geosun::splat::core::TensorShape({n, 1}), device),
            5.0f);
        splat.set_active_sh_degree(std::clamp(active_sh_degree, 0, max_sh_degree));

        if (sb_lobes > 0) {
            const size_t sb_cols = static_cast<size_t>(sb_lobes * geosun::splat::core::SplatData::SB_PARAMS_PER_LOBE);
            std::vector<float> sb_v(n * sb_cols, 0.0f);
            for (size_t i = 0; i < n; ++i) {
                for (int l = 0; l < sb_lobes; ++l) {
                    const size_t base = i * sb_cols + static_cast<size_t>(l * geosun::splat::core::SplatData::SB_PARAMS_PER_LOBE);
                    sb_v[base + 0] = 0.3f + 0.1f * static_cast<float>(l);
                    sb_v[base + 1] = 0.4f;
                    sb_v[base + 2] = 0.5f;
                    sb_v[base + 3] = 1.1f;
                    sb_v[base + 4] = 0.7f;
                    sb_v[base + 5] = 0.9f;
                }
            }
            splat.set_sb_params(
                geosun::splat::core::Tensor::from_vector(sb_v, geosun::splat::core::TensorShape({n, sb_cols}), device),
                sb_lobes);
        }
        return splat;
    }

    geosun::splat::core::SkyboxSHSnapshot make_non_black_skybox() {
        geosun::splat::core::SkyboxSHSnapshot sky{};
        sky.degree = 1;
        sky.coeffs[0] = 0.2f;
        sky.coeffs[1] = 0.4f;
        sky.coeffs[2] = 0.9f;
        return sky;
    }

    TEST(ExportPrepareTest, ShExportLockedToSh0) {
        auto splat = make_synthetic_splat(32, /*max_sh=*/3, /*active_sh=*/2, /*sb_lobes=*/0);
        const auto prep = geosun::splat::core::prepare_splat_for_export(
            splat, nullptr, {.include_sb = false, .include_background = false});
        EXPECT_EQ(prep.effective_sh_degree, 0);
        EXPECT_EQ(prep.splat.get_max_sh_degree(), 0);
        EXPECT_EQ(prep.splat.get_active_sh_degree(), 0);
        EXPECT_EQ(prep.splat.max_sh_coeffs_rest(), 0u);
    }

    TEST(ExportPrepareTest, SbRetainAndStrip) {
        auto splat = make_synthetic_splat(16, /*max_sh=*/2, /*active_sh=*/2, /*sb_lobes=*/2);

        const auto kept = geosun::splat::core::prepare_splat_for_export(
            splat, nullptr, {.include_sb = true, .include_background = false});
        EXPECT_TRUE(kept.splat.has_spherical_beta());
        EXPECT_EQ(kept.exported_sb_lobes, 2);
        EXPECT_EQ(kept.splat.get_sb_lobes(), 2);

        const auto stripped = geosun::splat::core::prepare_splat_for_export(
            splat, nullptr, {.include_sb = false, .include_background = false});
        EXPECT_FALSE(stripped.splat.has_spherical_beta());
        EXPECT_EQ(stripped.exported_sb_lobes, 0);
        EXPECT_EQ(stripped.splat.get_sb_lobes(), 0);
    }

    TEST(ExportPrepareTest, MergeSkyboxBackgroundWithAndWithoutSb) {
        constexpr size_t kFgRows = 24;
        auto splat = make_synthetic_splat(kFgRows, /*max_sh=*/2, /*active_sh=*/2, /*sb_lobes=*/2);
        const auto sky = make_non_black_skybox();

        geosun::splat::core::SkyboxShellOptions shell_opts;
        shell_opts.subdivisions = 2; // small deterministic shell for fast tests

        // Background disabled
        {
            const auto no_bg = geosun::splat::core::prepare_splat_for_export(
                splat, &sky, {.include_sb = true, .include_background = false}, shell_opts);
            EXPECT_FALSE(no_bg.merged_background);
            EXPECT_EQ(no_bg.foreground_count, kFgRows);
            EXPECT_EQ(no_bg.background_count, 0u);
            EXPECT_EQ(no_bg.splat.size(), kFgRows);
        }

        // Black skybox produces no background merge even when requested
        {
            geosun::splat::core::SkyboxSHSnapshot black_sky{};
            constexpr float kBlackDc = -0.5f / 0.28209479177387814f;
            black_sky.degree = 0;
            black_sky.coeffs[0] = kBlackDc;
            black_sky.coeffs[1] = kBlackDc;
            black_sky.coeffs[2] = kBlackDc;
            const auto black_res = geosun::splat::core::prepare_splat_for_export(
                splat, &black_sky, {.include_sb = true, .include_background = true}, shell_opts);
            EXPECT_FALSE(black_res.merged_background);
            EXPECT_EQ(black_res.splat.size(), kFgRows);
        }

        // Merged with SB retained: foreground SB preserved, background SB silenced (-10 in RGB, 0 in dir/beta)
        {
            const auto merged = geosun::splat::core::prepare_splat_for_export(
                splat, &sky, {.include_sb = true, .include_background = true}, shell_opts);
            EXPECT_TRUE(merged.merged_background);
            EXPECT_EQ(merged.foreground_count, kFgRows);
            EXPECT_GT(merged.background_count, 0u);
            EXPECT_EQ(merged.splat.size(), merged.foreground_count + merged.background_count);
            EXPECT_EQ(merged.effective_sh_degree, 0);
            EXPECT_TRUE(merged.splat.has_spherical_beta());
            EXPECT_EQ(merged.exported_sb_lobes, 2);

            const auto sb_cpu = merged.splat.sb_params_raw().to(geosun::splat::core::DataType::Float32).cpu().contiguous();
            const float* sb_ptr = sb_cpu.ptr<float>();
            const size_t sb_cols = 2 * geosun::splat::core::SplatData::SB_PARAMS_PER_LOBE;

            // Foreground row 0 retains positive color values (stored in Float16)
            EXPECT_NEAR(sb_ptr[0], 0.3f, 1e-3f);
            EXPECT_NEAR(sb_ptr[5], 0.9f, 1e-3f);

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
            const auto merged_no_sb = geosun::splat::core::prepare_splat_for_export(
                splat, &sky, {.include_sb = false, .include_background = true}, shell_opts);
            EXPECT_TRUE(merged_no_sb.merged_background);
            EXPECT_FALSE(merged_no_sb.splat.has_spherical_beta());
            EXPECT_EQ(merged_no_sb.exported_sb_lobes, 0);
        }
    }

    TEST(ExportPrepareTest, PlyAndSogRoundTripMergedModel) {
        ScopedTempDir tmp("roundtrip");
        auto splat = make_synthetic_splat(128, /*max_sh=*/3, /*active_sh=*/3, /*sb_lobes=*/2);
        const auto sky = make_non_black_skybox();

        geosun::splat::core::SkyboxShellOptions shell_opts;
        shell_opts.subdivisions = 2;

        auto loader = geosun::splat::io::Loader::create();
        ASSERT_TRUE(loader != nullptr);

        // PLY round-trip: SH=0 (locked on export), SB=2, merged background
        {
            const auto prep = geosun::splat::core::prepare_splat_for_export(
                splat, &sky, {.include_sb = true, .include_background = true}, shell_opts);
            const fs::path ply_path = tmp.path / "merged_sh0_sb2.ply";
            const auto save_res = geosun::splat::io::save_ply(prep.splat, {.output_path = ply_path, .binary = true});
            ASSERT_TRUE(save_res.has_value()) << save_res.error().format();

            const auto load_res = loader->load(ply_path);
            ASSERT_TRUE(load_res.has_value()) << load_res.error().format();
            ASSERT_TRUE(std::holds_alternative<std::shared_ptr<geosun::splat::core::SplatData>>(load_res->data));
            const auto& loaded = *std::get<std::shared_ptr<geosun::splat::core::SplatData>>(load_res->data);
            EXPECT_EQ(loaded.size(), prep.splat.size());
            EXPECT_EQ(loaded.get_max_sh_degree(), 0);
            EXPECT_TRUE(loaded.has_spherical_beta());
            EXPECT_EQ(loaded.get_sb_lobes(), 2);
        }

        // SOG round-trip: SH=0 (locked on export), SB stripped (SOG v2), merged background
        {
            const auto prep = geosun::splat::core::prepare_splat_for_export(
                splat, &sky, {.include_sb = false, .include_background = true}, shell_opts);
            const fs::path sog_path = tmp.path / "merged_sh0.sog";
            const auto save_res = geosun::splat::io::save_sog(
                prep.splat, {.output_path = sog_path, .kmeans_iterations = 4, .use_gpu = true});
            ASSERT_TRUE(save_res.has_value()) << save_res.error().format();

            const auto load_res = loader->load(sog_path);
            ASSERT_TRUE(load_res.has_value()) << load_res.error().format();
            ASSERT_TRUE(std::holds_alternative<std::shared_ptr<geosun::splat::core::SplatData>>(load_res->data));
            const auto& loaded = *std::get<std::shared_ptr<geosun::splat::core::SplatData>>(load_res->data);
            EXPECT_EQ(loaded.size(), prep.splat.size());
            EXPECT_EQ(loaded.get_max_sh_degree(), 0);
            EXPECT_FALSE(loaded.has_spherical_beta());
        }
    }

    TEST(ExportPrepareTest, SogScaleQuantizationWithOutlierTailsAndShellElevation) {
        ScopedTempDir tmp("sog_scale_quant");
        constexpr size_t kFg = 2048;
        std::vector<float> means_v(kFg * 3, 0.0f);
        std::vector<float> sh0_v(kFg * 3, 0.25f);
        std::vector<float> scaling_v(kFg * 3, 0.0f);
        std::vector<float> rotation_v(kFg * 4, 0.0f);
        std::vector<float> opacity_v(kFg, 1.5f);

        for (size_t i = 0; i < kFg; ++i) {
            // Elongated corridor (-150..+150 on X, narrow Y/Z) plus heavy dead thin-axis tail (-26)
            // and visible foreground scales in [-6.0, 0.0].
            means_v[i * 3 + 0] = -150.0f + 300.0f * (static_cast<float>(i) / static_cast<float>(kFg - 1));
            means_v[i * 3 + 1] = (i % 2 == 0 ? 1.0f : -1.0f) * 5.0f;
            means_v[i * 3 + 2] = 0.2f * static_cast<float>(i % 7);
            const float visible_scale = -6.0f + 6.0f * (static_cast<float>(i) / static_cast<float>(kFg - 1));
            scaling_v[i * 3 + 0] = visible_scale;
            scaling_v[i * 3 + 1] = visible_scale - 0.5f;
            scaling_v[i * 3 + 2] = -26.0f + 0.002f * static_cast<float>(i);
            rotation_v[i * 4 + 0] = 1.0f;
        }

        geosun::splat::core::SplatData splat(
            0,
            geosun::splat::core::Tensor::from_vector(means_v, geosun::splat::core::TensorShape({kFg, 3}), geosun::splat::core::Device::CUDA),
            geosun::splat::core::Tensor::from_vector(sh0_v, geosun::splat::core::TensorShape({kFg, 1, 3}), geosun::splat::core::Device::CUDA),
            geosun::splat::core::Tensor::empty({kFg, 0, 3}, geosun::splat::core::Device::CUDA),
            geosun::splat::core::Tensor::from_vector(scaling_v, geosun::splat::core::TensorShape({kFg, 3}), geosun::splat::core::Device::CUDA),
            geosun::splat::core::Tensor::from_vector(rotation_v, geosun::splat::core::TensorShape({kFg, 4}), geosun::splat::core::Device::CUDA),
            geosun::splat::core::Tensor::from_vector(opacity_v, geosun::splat::core::TensorShape({kFg, 1}), geosun::splat::core::Device::CUDA),
            20.0f);

        auto sky = make_non_black_skybox();
        sky.up_axis = {0.0f, 0.0f, 1.0f};
        geosun::splat::core::SkyboxShellOptions default_shell;
        default_shell.subdivisions = 3;

        const auto shell_only = geosun::splat::core::build_skybox_shell_splat_data(sky, &splat, default_shell);
        ASSERT_TRUE(shell_only != nullptr);
        const auto shell_means = shell_only->means().cpu().contiguous();
        const float* sm_ptr = shell_means.ptr<float>();
        bool has_below_minus02 = false;
        double min_r = std::numeric_limits<double>::infinity();
        double max_r = 0.0;
        for (size_t i = 0; i < shell_only->size(); ++i) {
            const double x = sm_ptr[i * 3 + 0];
            const double y = sm_ptr[i * 3 + 1];
            const double z = sm_ptr[i * 3 + 2];
            const double r = std::sqrt(x * x + y * y + z * z);
            min_r = std::min(min_r, r);
            max_r = std::max(max_r, r);
            if (r > 1e-3 && (z / r) < -0.22 && (z / r) >= -0.36)
                has_below_minus02 = true;
        }
        EXPECT_TRUE(has_below_minus02);
        EXPECT_GT(min_r, 270.0);
        EXPECT_LT(max_r, 330.0);

        const auto prep = geosun::splat::core::prepare_splat_for_export(
            splat, &sky, {.include_sb = false, .include_background = true}, default_shell);
        const fs::path sog_path = tmp.path / "tail_sky.sog";
        ASSERT_TRUE(geosun::splat::io::save_sog(
                        prep.splat, {.output_path = sog_path, .kmeans_iterations = 10, .use_gpu = true})
                        .has_value());

        auto loader = geosun::splat::io::Loader::create();
        ASSERT_TRUE(loader != nullptr);
        const auto load_res = loader->load(sog_path);
        ASSERT_TRUE(load_res.has_value()) << load_res.error().format();
        const auto& loaded = *std::get<std::shared_ptr<geosun::splat::core::SplatData>>(load_res->data);
        const auto orig_sc = prep.splat.scaling_raw().cpu().contiguous();
        const auto load_sc = loaded.scaling_raw().cpu().contiguous();
        const float* o_ptr = orig_sc.ptr<float>();
        const float* l_ptr = load_sc.ptr<float>();
        float max_fg_err = 0.0f;
        for (size_t i = 0; i < kFg; ++i) {
            // Note: encode_sog may Morton-reorder or preserve rows when morton sort runs, so check distribution
            // by comparing per-axis sorted values of col 0 in [-6, 0] indirectly via max error on unique values?
            // Actually loaded splats keep Morton order; check nearest quantization accuracy via min distance!
            (void)i;
        }
        std::vector<float> orig_col0(kFg), load_col0(loaded.size());
        for (size_t i = 0; i < kFg; ++i)
            orig_col0[i] = o_ptr[i * 3 + 0];
        for (size_t i = 0; i < loaded.size(); ++i)
            load_col0[i] = l_ptr[i * 3 + 0];
        std::sort(orig_col0.begin(), orig_col0.end());
        std::sort(load_col0.begin(), load_col0.end());
        for (float v : orig_col0) {
            auto it = std::lower_bound(load_col0.begin(), load_col0.end(), v);
            float d = std::numeric_limits<float>::infinity();
            if (it != load_col0.end())
                d = std::min(d, std::abs(*it - v));
            if (it != load_col0.begin())
                d = std::min(d, std::abs(*std::prev(it) - v));
            max_fg_err = std::max(max_fg_err, d);
        }
        EXPECT_LT(max_fg_err, 0.08f);
    }

    TEST(ExportPrepareTest, SogMeansNearestRoundingEliminatesNegativeQuantizationBias) {
        ScopedTempDir tmp("sog_means_round");
        constexpr size_t kN = 1024;
        std::vector<float> means_v(kN * 3, 0.0f);
        std::vector<float> sh0_v(kN * 3, 0.5f);
        std::vector<float> scaling_v(kN * 3, -3.0f);
        std::vector<float> rotation_v(kN * 4, 0.0f);
        std::vector<float> opacity_v(kN, 2.0f);

        auto log_transform = [](const double v) {
            return (v >= 0.0 ? 1.0 : -1.0) * std::log1p(std::abs(v));
        };

        // Include span [-400, +400] and dense samples near x=1.4, y=-54.68 where biased truncation
        // shifts values by ~1 ULP (-1 cm). Pick fractional steps aligned to 0.75 ULP so truncation
        // would produce ~0.75 ULP error while nearest rounding stays <= 0.5 ULP.
        const double u_lo = log_transform(-400.0);
        const double u_hi = log_transform(400.0);
        const double u_step = (u_hi - u_lo) / 65535.0;
        for (size_t i = 0; i < kN; ++i) {
            rotation_v[i * 4 + 0] = 1.0f;
            if (i == 0) {
                means_v[0] = -400.0f;
                means_v[1] = -400.0f;
                means_v[2] = -20.0f;
            } else if (i == 1) {
                means_v[3] = 400.0f;
                means_v[4] = 400.0f;
                means_v[5] = 200.0f;
            } else {
                const double uy = log_transform(-54.68) + (10.0 * static_cast<double>(i) + 0.75) * u_step;
                const double y = -std::expm1(std::abs(uy));
                means_v[i * 3 + 0] = 1.4f;
                means_v[i * 3 + 1] = static_cast<float>(y);
                means_v[i * 3 + 2] = -0.45f;
            }
        }

        geosun::splat::core::SplatData splat(
            0,
            geosun::splat::core::Tensor::from_vector(means_v, geosun::splat::core::TensorShape({kN, 3}), geosun::splat::core::Device::CUDA),
            geosun::splat::core::Tensor::from_vector(sh0_v, geosun::splat::core::TensorShape({kN, 1, 3}), geosun::splat::core::Device::CUDA),
            geosun::splat::core::Tensor::empty({kN, 0, 3}, geosun::splat::core::Device::CUDA),
            geosun::splat::core::Tensor::from_vector(scaling_v, geosun::splat::core::TensorShape({kN, 3}), geosun::splat::core::Device::CUDA),
            geosun::splat::core::Tensor::from_vector(rotation_v, geosun::splat::core::TensorShape({kN, 4}), geosun::splat::core::Device::CUDA),
            geosun::splat::core::Tensor::from_vector(opacity_v, geosun::splat::core::TensorShape({kN, 1}), geosun::splat::core::Device::CUDA),
            20.0f);

        const fs::path sog_path = tmp.path / "rounded.sog";
        ASSERT_TRUE(geosun::splat::io::save_sog(
                        splat, {.output_path = sog_path, .kmeans_iterations = 5, .use_gpu = false})
                        .has_value());

        auto loader = geosun::splat::io::Loader::create();
        ASSERT_TRUE(loader != nullptr);
        const auto load_res = loader->load(sog_path);
        ASSERT_TRUE(load_res.has_value()) << load_res.error().format();
        const auto& loaded = *std::get<std::shared_ptr<geosun::splat::core::SplatData>>(load_res->data);
        ASSERT_EQ(loaded.size(), kN);
        const auto load_means = loaded.means().cpu().contiguous();
        const float* lm = load_means.ptr<float>();

        std::vector<float> orig_y, load_y;
        orig_y.reserve(kN);
        load_y.reserve(kN);
        for (size_t i = 0; i < kN; ++i) {
            orig_y.push_back(means_v[i * 3 + 1]);
            load_y.push_back(lm[i * 3 + 1]);
        }
        std::sort(orig_y.begin(), orig_y.end());
        std::sort(load_y.begin(), load_y.end());

        double sum_signed_ulp = 0.0;
        double max_abs_ulp = 0.0;
        size_t interior = 0;
        for (size_t i = 1; i + 1 < kN; ++i) {
            const double du = log_transform(static_cast<double>(load_y[i])) -
                              log_transform(static_cast<double>(orig_y[i]));
            const double err_ulp = du / u_step;
            sum_signed_ulp += err_ulp;
            max_abs_ulp = std::max(max_abs_ulp, std::abs(err_ulp));
            ++interior;
        }
        EXPECT_LE(max_abs_ulp, 0.51);
        EXPECT_LT(std::abs(sum_signed_ulp / static_cast<double>(interior)), 0.35);
    }

    TEST(ExportPrepareTest, SessionAsyncExportReleasesStreamCleanly) {
        ScopedTempDir tmp("session_export_stream");
        struct LoggerScope {
            bool initialized_here = false;
            explicit LoggerScope(const fs::path& log_dir) {
                if (!geosun::splat::core::Logger::get().is_ready()) {
                    geosun::splat::core::Logger::get().init(
                        geosun::splat::core::LogLevel::Info, "", "", false, geosun::splat::core::path_to_utf8(log_dir));
                    initialized_here = true;
                }
            }
            ~LoggerScope() {
                if (initialized_here) {
                    geosun::splat::core::Logger::get().reset_for_testing();
                }
            }
        } logger_scope(tmp.path);
        ASSERT_TRUE(geosun::splat::core::Logger::get().is_ready());

        constexpr size_t kRows = 180000;
        auto splat = make_synthetic_splat(kRows, /*max_sh=*/0, /*active_sh=*/0, /*sb_lobes=*/0);
        const fs::path input_ply = tmp.path / "input.ply";
        const auto init_save = geosun::splat::io::save_ply(splat, {.output_path = input_ply, .binary = true});
        ASSERT_TRUE(init_save.has_value()) << init_save.error().format();

        geosun::splat::app::TrainingSession session;
        std::string err;
        ASSERT_TRUE(session.loadStandaloneFile(input_ply, err)) << err;
        ASSERT_NE(session.standaloneSplatPtr(), nullptr);

        std::vector<bool> delete_flags(kRows, false);
        delete_flags[0] = true;
        const auto del_mask = geosun::splat::core::Tensor::from_vector(
            delete_flags, geosun::splat::core::TensorShape({kRows}), geosun::splat::core::Device::CUDA);
        session.standaloneSplatPtr()->soft_delete(del_mask);

        struct TrainingActiveScope {
            bool prev = geosun::splat::core::SizeBucketedPool::instance().is_training_active();
            TrainingActiveScope() { geosun::splat::core::SizeBucketedPool::instance().set_training_active(true); }
            ~TrainingActiveScope() { geosun::splat::core::SizeBucketedPool::instance().set_training_active(prev); }
        } training_active_scope;

        std::mutex log_mutex;
        std::vector<std::string> bad_logs;
        bool saw_export_info = false;
        const auto log_token = geosun::splat::core::Logger::get().add_log_handler(
            [&](const geosun::splat::core::LogLevel level, const geosun::splat::core::SourceSite&, const std::string_view msg) {
                if (msg.find("已导出 PLY") != std::string_view::npos) {
                    std::lock_guard<std::mutex> lk(log_mutex);
                    saw_export_info = true;
                }
                if (level < geosun::splat::core::LogLevel::Warn) {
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
            geosun::splat::core::LogHandlerToken token;
            ~LogHandlerScope() { geosun::splat::core::Logger::get().remove_log_handler(token); }
        } log_scope{log_token};

        (void)cudaGetLastError();

        const fs::path exported_ply = tmp.path / "exported.ply";
        ASSERT_TRUE(session.startExport(
            geosun::splat::app::ExportRequest{
                .format = geosun::splat::core::param::OutputFormat::PLY,
                .path = exported_ply,
                .options = {.include_sb = false, .include_background = false},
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
        geosun::splat::core::SizeBucketedPool::instance().trim_cache();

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
        auto loader = geosun::splat::io::Loader::create();
        ASSERT_TRUE(loader != nullptr);
        const auto reload_res = loader->load(exported_ply);
        ASSERT_TRUE(reload_res.has_value()) << reload_res.error().format();
        ASSERT_TRUE(std::holds_alternative<std::shared_ptr<geosun::splat::core::SplatData>>(reload_res->data));
        const auto& reloaded = *std::get<std::shared_ptr<geosun::splat::core::SplatData>>(reload_res->data);
        EXPECT_EQ(reloaded.size(), kRows - 1);
    }

    TEST(ExportPrepareTest, StandaloneViewerLoadsAndRendersExternalSh3Ply) {
        ScopedTempDir tmp("external_sh3_ply");
        const fs::path ply_path = tmp.path / "external_sh3.ply";

        // Write a minimal valid binary little-endian 3DGS SH-3 PLY (1 Gaussian at z=5).
        {
            std::ofstream ofs(ply_path, std::ios::binary);
            ASSERT_TRUE(ofs.is_open());
            ofs << "ply\n"
                   "format binary_little_endian 1.0\n"
                   "element vertex 1\n"
                   "property float x\n"
                   "property float y\n"
                   "property float z\n"
                   "property float nx\n"
                   "property float ny\n"
                   "property float nz\n"
                   "property float f_dc_0\n"
                   "property float f_dc_1\n"
                   "property float f_dc_2\n";
            for (int i = 0; i < 45; ++i) {
                ofs << "property float f_rest_" << i << "\n";
            }
            ofs << "property float opacity\n"
                   "property float scale_0\n"
                   "property float scale_1\n"
                   "property float scale_2\n"
                   "property float rot_0\n"
                   "property float rot_1\n"
                   "property float rot_2\n"
                   "property float rot_3\n"
                   "end_header\n";

            auto write_f = [&](const float v) { ofs.write(reinterpret_cast<const char*>(&v), sizeof(float)); };
            // x, y, z, nx, ny, nz
            write_f(0.0f);
            write_f(0.0f);
            write_f(5.0f);
            write_f(0.0f);
            write_f(0.0f);
            write_f(-1.0f);
            // f_dc_0..2 (mid-gray)
            write_f(0.0f);
            write_f(0.0f);
            write_f(0.0f);
            // f_rest_0..44 (channel-major: 15 R, 15 G, 15 B) with strong directional SH-1/2/3 terms
            for (int c = 0; c < 3; ++c) {
                const float sign = (c == 0) ? 1.0f : (c == 1 ? -1.0f : 0.7f);
                for (int k = 0; k < 15; ++k) {
                    const float mag = (k == 1 || k == 5 || k == 11) ? 0.8f : 0.25f;
                    write_f(sign * mag);
                }
            }
            // opacity (high logit), scale (exp(-0.5) ~ 0.6m), rot (identity quat)
            write_f(4.0f);
            write_f(-0.5f);
            write_f(-0.5f);
            write_f(-0.5f);
            write_f(1.0f);
            write_f(0.0f);
            write_f(0.0f);
            write_f(0.0f);
        }

        auto loader = geosun::splat::io::Loader::create();
        ASSERT_TRUE(loader != nullptr);
        const auto load_res = loader->load(ply_path);
        ASSERT_TRUE(load_res.has_value()) << load_res.error().format();
        ASSERT_TRUE(std::holds_alternative<std::shared_ptr<geosun::splat::core::SplatData>>(load_res->data));
        auto splat_sh3 = std::get<std::shared_ptr<geosun::splat::core::SplatData>>(load_res->data);
        ASSERT_NE(splat_sh3, nullptr);
        EXPECT_EQ(splat_sh3->size(), 1u);
        EXPECT_EQ(splat_sh3->get_max_sh_degree(), 3);
        EXPECT_EQ(splat_sh3->get_active_sh_degree(), 3);
        ASSERT_TRUE(splat_sh3->shN().is_valid());

        geosun::splat::core::SplatData splat_sh0(
            0,
            splat_sh3->means().clone(),
            splat_sh3->sh0().clone(),
            geosun::splat::core::Tensor{},
            splat_sh3->scaling_raw().clone(),
            splat_sh3->rotation_raw().clone(),
            splat_sh3->opacity_raw().clone(),
            splat_sh3->get_scene_scale());

        constexpr int kSize = 64;
        geosun::splat::core::Camera cam(
            geosun::splat::core::Tensor::eye(3, geosun::splat::core::Device::CPU),
            geosun::splat::core::Tensor::zeros({3}, geosun::splat::core::Device::CPU),
            64.0f, 64.0f, 32.0f, 32.0f,
            geosun::splat::core::Tensor{}, geosun::splat::core::Tensor{},
            geosun::splat::core::CameraModelType::PINHOLE,
            "viewer_sh3.png",
            fs::path{"viewer_sh3.png"},
            fs::path{},
            kSize, kSize, 0, 0);
        auto bg = geosun::splat::core::Tensor::zeros({3}, geosun::splat::core::Device::CUDA);

        const auto out_sh3 = geosun::splat::training::gsplat_rasterize(
            cam, *splat_sh3, bg, 1.0f, geosun::splat::training::GsplatRenderMode::RGB, true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        // gsplat_rasterize reuses a thread-local output buffer; copy img3 before rendering img0.
        const auto img3 = out_sh3.image.cpu().contiguous().clone();

        const auto out_sh0 = geosun::splat::training::gsplat_rasterize(
            cam, splat_sh0, bg, 1.0f, geosun::splat::training::GsplatRenderMode::RGB, true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto img0 = out_sh0.image.cpu().contiguous().clone();
        ASSERT_EQ(img3.numel(), static_cast<size_t>(3 * kSize * kSize));
        ASSERT_EQ(img0.numel(), img3.numel());
        const float* p3 = img3.ptr<float>();
        const float* p0 = img0.ptr<float>();
        float max_diff = 0.0f;
        double sum_diff = 0.0;
        for (size_t i = 0; i < img3.numel(); ++i) {
            const float d = std::abs(p3[i] - p0[i]);
            max_diff = std::max(max_diff, d);
            sum_diff += d;
        }
        EXPECT_GT(max_diff, 0.1f);
        EXPECT_GT(sum_diff / static_cast<double>(img3.numel()), 0.01);
    }

    TEST(ExportPrepareTest, ExternalSh3PlyLoadsDenseFloat32ShNAndSaveSogRejectsUnstrippedSh3) {
        ScopedTempDir tmp("sh3_dense_and_sog_reject");

        // 1. Construct a small SH3 SplatData ([N, 15, 3] float32 shN).
        constexpr size_t kN = 16;
        auto sh3 = make_synthetic_splat(kN, /*max_sh=*/3, /*active_sh=*/3, /*sb_lobes=*/0);
        ASSERT_TRUE(sh3.shN().is_valid());
        EXPECT_EQ(sh3.shN().dtype(), geosun::splat::core::DataType::Float32);
        EXPECT_TRUE(sh3.shN().is_contiguous());
        EXPECT_EQ(sh3.shN().shape().dims(), (std::vector<size_t>{kN, 15, 3}));

        // 2. save_sog() directly on unstripped SH3 must fail explicitly mentioning SH0 / strip.
        const fs::path rejected_sog = tmp.path / "rejected_sh3.sog";
        const auto direct_res = geosun::splat::io::save_sog(
            sh3, {.output_path = rejected_sog, .kmeans_iterations = 4, .use_gpu = true});
        ASSERT_FALSE(direct_res.has_value());
        const std::string err_msg = direct_res.error().format();
        EXPECT_TRUE(err_msg.find("SH0") != std::string::npos || err_msg.find("strip") != std::string::npos)
            << "Unexpected error message: " << err_msg;
        EXPECT_FALSE(fs::exists(rejected_sog));

        // 3. prepare_splat_for_export() -> save_sog() succeeds as SH0.
        const auto prep = geosun::splat::core::prepare_splat_for_export(
            sh3, nullptr, {.include_sb = false, .include_background = false});
        EXPECT_EQ(prep.effective_sh_degree, 0);
        EXPECT_EQ(prep.splat.get_max_sh_degree(), 0);
        EXPECT_FALSE(prep.splat.shN().is_valid() && prep.splat.shN().numel() > 0);
        const fs::path ok_sog = tmp.path / "stripped_sh0.sog";
        const auto ok_res = geosun::splat::io::save_sog(
            prep.splat, {.output_path = ok_sog, .kmeans_iterations = 4, .use_gpu = true});
        ASSERT_TRUE(ok_res.has_value()) << ok_res.error().format();

        auto loader = geosun::splat::io::Loader::create();
        ASSERT_TRUE(loader != nullptr);
        const auto sog_load = loader->load(ok_sog);
        ASSERT_TRUE(sog_load.has_value()) << sog_load.error().format();
        const auto& loaded_sog = *std::get<std::shared_ptr<geosun::splat::core::SplatData>>(sog_load->data);
        EXPECT_EQ(loaded_sog.get_max_sh_degree(), 0);
        EXPECT_EQ(loaded_sog.size(), kN);

        // 4. Write/read an SH3 PLY: verify contiguous float32 [N, 15, 3] shN and clean forward render.
        const fs::path sh3_ply = tmp.path / "roundtrip_sh3.ply";
        const auto ply_save = geosun::splat::io::save_ply(sh3, {.output_path = sh3_ply, .binary = true});
        ASSERT_TRUE(ply_save.has_value()) << ply_save.error().format();

        const auto ply_load = loader->load(sh3_ply);
        ASSERT_TRUE(ply_load.has_value()) << ply_load.error().format();
        ASSERT_TRUE(std::holds_alternative<std::shared_ptr<geosun::splat::core::SplatData>>(ply_load->data));
        const auto loaded_ply = std::get<std::shared_ptr<geosun::splat::core::SplatData>>(ply_load->data);
        ASSERT_NE(loaded_ply, nullptr);
        EXPECT_EQ(loaded_ply->size(), kN);
        EXPECT_EQ(loaded_ply->get_max_sh_degree(), 3);
        EXPECT_EQ(loaded_ply->get_active_sh_degree(), 3);
        ASSERT_TRUE(loaded_ply->shN().is_valid());
        EXPECT_EQ(loaded_ply->shN().dtype(), geosun::splat::core::DataType::Float32);
        EXPECT_TRUE(loaded_ply->shN().is_contiguous());
        EXPECT_EQ(loaded_ply->shN().shape().dims(), (std::vector<size_t>{kN, 15, 3}));

        // Verify SH coefficients round-tripped faithfully.
        const auto orig_shN = sh3.shN().cpu().contiguous();
        const auto load_shN = loaded_ply->shN().cpu().contiguous();
        ASSERT_EQ(orig_shN.numel(), load_shN.numel());
        for (size_t i = 0; i < orig_shN.numel(); ++i) {
            EXPECT_NEAR(orig_shN.ptr<float>()[i], load_shN.ptr<float>()[i], 1e-6f);
        }

        // Forward-render cleanly without crash.
        constexpr int kSize = 32;
        geosun::splat::core::Camera cam(
            geosun::splat::core::Tensor::eye(3, geosun::splat::core::Device::CPU),
            geosun::splat::core::Tensor::zeros({3}, geosun::splat::core::Device::CPU),
            32.0f, 32.0f, 16.0f, 16.0f,
            geosun::splat::core::Tensor{}, geosun::splat::core::Tensor{},
            geosun::splat::core::CameraModelType::PINHOLE,
            "sh3_dense.png",
            fs::path{"sh3_dense.png"},
            fs::path{},
            kSize, kSize, 0, 0);
        auto bg = geosun::splat::core::Tensor::zeros({3}, geosun::splat::core::Device::CUDA);
        const auto rendered = geosun::splat::training::gsplat_rasterize(
            cam, *loaded_ply, bg, 1.0f, geosun::splat::training::GsplatRenderMode::RGB, true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(rendered.image.numel(), static_cast<size_t>(3 * kSize * kSize));

        // 5. CPU SplatData with max_sh_degree=3 must handle empty and mismatched shN without hitting CUDA zeros_direct.
        {
            const auto dev_cpu = geosun::splat::core::Device::CPU;
            auto cpu_means = geosun::splat::core::Tensor::zeros({kN, 3}, dev_cpu);
            auto cpu_sh0 = geosun::splat::core::Tensor::zeros({kN, 1, 3}, dev_cpu);
            auto cpu_scale = geosun::splat::core::Tensor::zeros({kN, 3}, dev_cpu);
            auto cpu_rot = geosun::splat::core::Tensor::zeros({kN, 4}, dev_cpu);
            auto cpu_opacity = geosun::splat::core::Tensor::zeros({kN, 1}, dev_cpu);

            geosun::splat::core::SplatData cpu_empty_sh3(
                3, cpu_means.clone(), cpu_sh0.clone(), geosun::splat::core::Tensor{},
                cpu_scale.clone(), cpu_rot.clone(), cpu_opacity.clone(), 1.0f);
            ASSERT_TRUE(cpu_empty_sh3.shN().is_valid());
            EXPECT_EQ(cpu_empty_sh3.shN().device(), dev_cpu);
            EXPECT_EQ(cpu_empty_sh3.shN().shape().dims(), (std::vector<size_t>{kN, 15, 3}));
            const auto empty_host = cpu_empty_sh3.shN_canonical_cpu();
            EXPECT_EQ(empty_host.shape().dims(), (std::vector<size_t>{kN, 15, 3}));
            for (size_t i = 0; i < empty_host.numel(); ++i) {
                EXPECT_FLOAT_EQ(empty_host.ptr<float>()[i], 0.0f);
            }

            // Mismatched SH1 [kN, 3, 3] padded to SH3 [kN, 15, 3] on CPU, both in ctor and shN_canonical_cpu().
            std::vector<float> sh1_v(kN * 3 * 3, 0.25f);
            auto sh1_cpu = geosun::splat::core::Tensor::from_vector(
                sh1_v, geosun::splat::core::TensorShape({kN, 3, 3}), dev_cpu);
            geosun::splat::core::SplatData cpu_padded_sh3(
                3, cpu_means.clone(), cpu_sh0.clone(), sh1_cpu.clone(),
                cpu_scale.clone(), cpu_rot.clone(), cpu_opacity.clone(), 1.0f);
            EXPECT_EQ(cpu_padded_sh3.shN().device(), dev_cpu);
            EXPECT_EQ(cpu_padded_sh3.shN().shape().dims(), (std::vector<size_t>{kN, 15, 3}));

            // Trigger shN_canonical_cpu()'s mismatched-K normalize_canonical_shN(..., Device::CPU) branch directly.
            cpu_padded_sh3.shN() = sh1_cpu.clone();
            const auto padded_host = cpu_padded_sh3.shN_canonical_cpu();
            ASSERT_EQ(padded_host.shape().dims(), (std::vector<size_t>{kN, 15, 3}));
            EXPECT_EQ(padded_host.device(), dev_cpu);
            for (size_t i = 0; i < kN; ++i) {
                for (size_t k = 0; k < 15; ++k) {
                    const float expected = (k < 3) ? 0.25f : 0.0f;
                    for (size_t c = 0; c < 3; ++c) {
                        EXPECT_FLOAT_EQ(padded_host.ptr<float>()[(i * 15 + k) * 3 + c], expected);
                    }
                }
            }
        }
    }

} // namespace
