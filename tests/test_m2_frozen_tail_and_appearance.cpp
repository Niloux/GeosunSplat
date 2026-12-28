/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <gtest/gtest.h>

#include "core/camera.hpp"
#include "core/native_fs.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "training/components/background_sh.hpp"
#include "training/components/bilateral_grid.hpp"
#include "training/components/global_appearance.hpp"
#include "training/components/ppisp.hpp"
#include "training/kernels/densification_kernels.hpp"
#include "training/kernels/gut_regularization.cuh"
#include "training/losses/regularization.hpp"
#include "training/optimizer/adam_optimizer.hpp"
#include "training/rasterization/gsplat_rasterizer.hpp"
#include "training/strategies/mrnf.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

    namespace core = geosun::splat::core;
    namespace training = geosun::splat::training;
    namespace fs = std::filesystem;

    bool has_cuda_device() {
        int count = 0;
        return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    }

    class ScopedTempDir {
    public:
        explicit ScopedTempDir(const std::string& tag) {
            const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
            path_ = fs::temp_directory_path() /
                    core::utf8_to_path("gsplat_m2_test_" + tag + "_" + std::to_string(ts));
            std::error_code ec;
            core::native_fs::create_directories(path_, ec);
        }
        ~ScopedTempDir() {
            std::error_code ec;
            core::native_fs::remove_all(path_, ec);
        }
        [[nodiscard]] const fs::path& path() const noexcept { return path_; }

    private:
        fs::path path_;
    };

    core::Camera make_pinhole_camera(const int width, const int height, const int uid = 0, const int camera_id = 1) {
        auto R = core::Tensor::eye(3, core::Device::CPU);
        auto T = core::Tensor::zeros({3}, core::Device::CPU);
        core::Camera cam(
            R, T,
            static_cast<float>(width), static_cast<float>(height),
            0.5f * static_cast<float>(width), 0.5f * static_cast<float>(height),
            core::Tensor{}, core::Tensor{},
            core::CameraModelType::PINHOLE,
            "cam/frame_" + std::to_string(uid) + ".jpg",
            {}, {},
            width, height,
            uid, camera_id);
        return cam;
    }

    core::SplatData make_synthetic_splats(
        const size_t n,
        const float z_min,
        const float z_max,
        const uint32_t seed,
        const int sb_lobes) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> xy_dist(-0.6f, 0.6f);
        std::uniform_real_distribution<float> z_dist(z_min, z_max);
        std::uniform_real_distribution<float> sh_dist(-0.8f, 0.8f);
        std::uniform_real_distribution<float> sc_dist(-2.6f, -1.8f);
        std::uniform_real_distribution<float> op_dist(-0.2f, 1.2f);
        std::uniform_real_distribution<float> q_dist(-0.4f, 0.4f);

        std::vector<float> means(n * 3);
        std::vector<float> sh0(n * 3);
        std::vector<float> scales(n * 3);
        std::vector<float> rots(n * 4);
        std::vector<float> opacs(n);

        for (size_t i = 0; i < n; ++i) {
            means[i * 3 + 0] = xy_dist(rng);
            means[i * 3 + 1] = xy_dist(rng);
            means[i * 3 + 2] = z_dist(rng);
            sh0[i * 3 + 0] = sh_dist(rng);
            sh0[i * 3 + 1] = sh_dist(rng);
            sh0[i * 3 + 2] = sh_dist(rng);
            scales[i * 3 + 0] = sc_dist(rng);
            scales[i * 3 + 1] = sc_dist(rng);
            scales[i * 3 + 2] = sc_dist(rng);
            rots[i * 4 + 0] = 1.0f;
            rots[i * 4 + 1] = q_dist(rng);
            rots[i * 4 + 2] = q_dist(rng);
            rots[i * 4 + 3] = q_dist(rng);
            opacs[i] = op_dist(rng);
        }

        core::SplatData model(
            0,
            core::Tensor::from_vector(means, {n, 3}, core::Device::CUDA),
            core::Tensor::from_vector(sh0, {n, 1, 3}, core::Device::CUDA),
            core::Tensor{},
            core::Tensor::from_vector(scales, {n, 3}, core::Device::CUDA),
            core::Tensor::from_vector(rots, {n, 4}, core::Device::CUDA),
            core::Tensor::from_vector(opacs, {n, 1}, core::Device::CUDA),
            5.0f);
        if (sb_lobes > 0) {
            model.init_spherical_beta(sb_lobes, 0.1f);
            // Set non-zero SB color weights so forward/backward actively exercise SB on [0, N_active).
            auto sb_cpu = model.sb_params().cpu().to(core::DataType::Float32).contiguous();
            float* p = sb_cpu.ptr<float>();
            const int stride = sb_lobes * core::SplatData::SB_PARAMS_PER_LOBE;
            for (size_t i = 0; i < n; ++i) {
                for (int l = 0; l < sb_lobes; ++l) {
                    const size_t base = i * static_cast<size_t>(stride) + static_cast<size_t>(l * 6);
                    p[base + 0] = 0.25f;
                    p[base + 1] = 0.15f;
                    p[base + 2] = 0.30f;
                    p[base + 3] = 0.4f * static_cast<float>(l + 1);
                    p[base + 4] = 0.7f * static_cast<float>(l + 1);
                    p[base + 5] = 0.5f;
                }
            }
            model.set_sb_params(sb_cpu.to(core::DataType::Float16).cuda(), sb_lobes);
        }
        return model;
    }

    float max_abs_diff(const core::Tensor& a, const core::Tensor& b, const size_t rows = 0) {
        auto ac = a.cpu().to(core::DataType::Float32).contiguous();
        auto bc = b.cpu().to(core::DataType::Float32).contiguous();
        const size_t row_elems = (ac.ndim() > 0 && ac.shape()[0] > 0) ? (ac.numel() / ac.shape()[0]) : 1u;
        const size_t n = rows > 0 ? (rows * row_elems) : std::min(ac.numel(), bc.numel());
        const float* pa = ac.ptr<float>();
        const float* pb = bc.ptr<float>();
        float m = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            m = std::max(m, std::abs(pa[i] - pb[i]));
        }
        return m;
    }

    TEST(M2FrozenTailAndAppearanceTest, FrozenTailForwardParityExactTransmittanceBackwardAndZeroMutation) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        constexpr size_t kActive = 64;
        constexpr size_t kFrozen = 32;
        constexpr int kSbLobes = 2;
        constexpr int kW = 64;
        constexpr int kH = 64;

        // Place active splats spanning z=[2.0, 5.5] and frozen proxy splats interleaved at z=[2.5, 4.5]
        // so active splats sit BOTH in front of and behind opaque frozen proxy splats.
        auto active = make_synthetic_splats(kActive, 2.0f, 5.5f, 101u, kSbLobes);
        auto proxy = make_synthetic_splats(kFrozen, 2.5f, 4.5f, 202u, /*sb_lobes=*/0);

        // Reference full model: concatenate active + proxy with strictly zero SB contribution on proxy rows.
        auto ref_means = core::Tensor::cat({active.means(), proxy.means()}, 0).contiguous();
        auto ref_sh0 = core::Tensor::cat({active.sh0(), proxy.sh0()}, 0).contiguous();
        auto ref_scales = core::Tensor::cat({active.scaling_raw(), proxy.scaling_raw()}, 0).contiguous();
        auto ref_rots = core::Tensor::cat({active.rotation_raw(), proxy.rotation_raw()}, 0).contiguous();
        auto ref_opacs = core::Tensor::cat({active.opacity_raw(), proxy.opacity_raw()}, 0).contiguous();
        core::SplatData ref_model(0, ref_means, ref_sh0, core::Tensor{}, ref_scales, ref_rots, ref_opacs, 5.0f);
        // Proxy rows in ref_model get raw SB rgb = -20.0f => softplus(-20) == 0.0 exact diffuse SH0 match.
        auto zero_sb = core::Tensor::zeros({kFrozen, static_cast<size_t>(kSbLobes * 6)}, core::Device::CPU, core::DataType::Float32);
        float* zp = zero_sb.ptr<float>();
        for (size_t i = 0; i < kFrozen; ++i) {
            for (int l = 0; l < kSbLobes; ++l) {
                const size_t base = i * static_cast<size_t>(kSbLobes * 6) + static_cast<size_t>(l * 6);
                zp[base + 0] = -20.0f;
                zp[base + 1] = -20.0f;
                zp[base + 2] = -20.0f;
                zp[base + 5] = 0.5f;
            }
        }
        auto ref_sb = core::Tensor::cat({active.sb_params(), zero_sb.to(core::DataType::Float16).cuda()}, 0).contiguous();
        ref_model.set_sb_params(std::move(ref_sb), kSbLobes);

        // Frozen-tail model: append frozen proxy WITHOUT expanding sb_params.
        auto ft_model = active.clone();
        ft_model.append_frozen_tail(proxy);
        ASSERT_EQ(ft_model.size(), kActive + kFrozen);
        ASSERT_EQ(ft_model.active_trainable_count(), kActive);
        ASSERT_EQ(ft_model.frozen_tail_count(), kFrozen);
        ASSERT_TRUE(ft_model.has_frozen_tail());
        ASSERT_TRUE(ft_model.has_spherical_beta());
        EXPECT_EQ(ft_model.sb_params().shape()[0], kActive)
            << "Frozen tail must allocate zero extra Spherical Beta memory";

        // Snapshot frozen tail rows before backward + optimizer + MRNF refine.
        const auto tail_means_before = ft_model.means().slice(0, kActive, kActive + kFrozen).clone();
        const auto tail_sh0_before = ft_model.sh0().slice(0, kActive, kActive + kFrozen).clone();
        const auto tail_scales_before = ft_model.scaling_raw().slice(0, kActive, kActive + kFrozen).clone();
        const auto tail_rots_before = ft_model.rotation_raw().slice(0, kActive, kActive + kFrozen).clone();
        const auto tail_opacs_before = ft_model.opacity_raw().slice(0, kActive, kActive + kFrozen).clone();

        auto cam = make_pinhole_camera(kW, kH);
        auto bg = core::Tensor::zeros({3}, core::Device::CUDA);

        // 1. Reference forward + backward (RGB_D_N exercises SH0 + SB + depth + normal + transmittance).
        //    Note: gsplat_rasterize_forward holds a single-flight arena frame until gsplat_rasterize_backward
        //    releases it, so run ref forward->backward before ft forward->backward.
        training::AdamConfig opt_cfg;
        opt_cfg.lr = 1e-2f;
        training::AdamOptimizer ref_opt(ref_model, opt_cfg);
        ref_opt.allocate_gradients();
        training::AdamOptimizer ft_opt(ft_model, opt_cfg);
        ft_opt.allocate_gradients();

        for (const auto ptype : training::AdamOptimizer::all_param_types()) {
            const auto* st = ft_opt.get_state(ptype);
            ASSERT_NE(st, nullptr);
            EXPECT_EQ(st->size, kActive)
                << "AdamOptimizer state must be sized strictly to active_trainable_count";
        }

        // Non-trivial synthetic pixel gradients on RGB, alpha, depth, and normal.
        std::mt19937 grng(303u);
        std::uniform_real_distribution<float> gd(-1.0f, 1.0f);
        std::vector<float> grad_rgb_v(3u * kH * kW);
        std::vector<float> grad_alpha_v(kH * kW);
        std::vector<float> grad_depth_v(kH * kW);
        std::vector<float> grad_normal_v(3u * kH * kW);
        for (auto& v : grad_rgb_v) v = gd(grng);
        for (auto& v : grad_alpha_v) v = gd(grng);
        for (auto& v : grad_depth_v) v = gd(grng);
        for (auto& v : grad_normal_v) v = gd(grng);

        auto g_rgb = core::Tensor::from_vector(grad_rgb_v, {3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, core::Device::CUDA);
        auto g_alpha = core::Tensor::from_vector(grad_alpha_v, {1, static_cast<size_t>(kH), static_cast<size_t>(kW)}, core::Device::CUDA);
        auto g_depth = core::Tensor::from_vector(grad_depth_v, {1, static_cast<size_t>(kH), static_cast<size_t>(kW)}, core::Device::CUDA);
        auto g_normal = core::Tensor::from_vector(grad_normal_v, {3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, core::Device::CUDA);

        auto ref_fwd = training::gsplat_rasterize_forward(
            cam, ref_model, bg, 0, 0, 0, 0, 1.0f, training::GsplatRenderMode::RGB_D_N,
            true, core::Tensor{}, core::Tensor{}, nullptr, 0, /*enable_sb=*/true);
        ASSERT_TRUE(ref_fwd.has_value()) << ref_fwd.error();
        const auto ref_image = ref_fwd->first.image.clone();
        const auto ref_alpha = ref_fwd->first.alpha.clone();
        const auto ref_depth = ref_fwd->first.depth.clone();
        const auto ref_normal = ref_fwd->first.normal.clone();
        training::gsplat_rasterize_backward(
            ref_fwd->second, g_rgb, g_alpha, ref_model, ref_opt,
            core::Tensor{}, core::Tensor{}, core::Tensor{},
            g_depth, g_normal);

        auto ft_fwd = training::gsplat_rasterize_forward(
            cam, ft_model, bg, 0, 0, 0, 0, 1.0f, training::GsplatRenderMode::RGB_D_N,
            true, core::Tensor{}, core::Tensor{}, nullptr, 0, /*enable_sb=*/true);
        ASSERT_TRUE(ft_fwd.has_value()) << ft_fwd.error();
        const auto ft_image = ft_fwd->first.image.clone();
        const auto ft_alpha = ft_fwd->first.alpha.clone();
        const auto ft_depth = ft_fwd->first.depth.clone();
        const auto ft_normal = ft_fwd->first.normal.clone();
        training::gsplat_rasterize_backward(
            ft_fwd->second, g_rgb, g_alpha, ft_model, ft_opt,
            core::Tensor{}, core::Tensor{}, core::Tensor{},
            g_depth, g_normal);

        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        EXPECT_LT(max_abs_diff(ref_image, ft_image), 1e-5f);
        EXPECT_LT(max_abs_diff(ref_alpha, ft_alpha), 1e-5f);
        EXPECT_LT(max_abs_diff(ref_depth, ft_depth), 1e-5f);
        EXPECT_LT(max_abs_diff(ref_normal, ft_normal), 1e-5f);

        EXPECT_EQ(ft_opt.get_grad(training::ParamType::Means).shape()[0], kActive);
        EXPECT_EQ(ft_opt.get_grad(training::ParamType::Sh0).shape()[0], kActive);
        EXPECT_EQ(ft_opt.get_grad(training::ParamType::Scaling).shape()[0], kActive);
        EXPECT_EQ(ft_opt.get_grad(training::ParamType::Rotation).shape()[0], kActive);
        EXPECT_EQ(ft_opt.get_grad(training::ParamType::Opacity).shape()[0], kActive);
        EXPECT_EQ(ft_opt.get_grad(training::ParamType::SbParams).shape()[0], kActive);

        // Verify non-zero active gradients and tight parity against full-model reference.
        const float mean_grad_diff = max_abs_diff(
            ref_opt.get_grad(training::ParamType::Means),
            ft_opt.get_grad(training::ParamType::Means), kActive);
        const float sh0_grad_diff = max_abs_diff(
            ref_opt.get_grad(training::ParamType::Sh0),
            ft_opt.get_grad(training::ParamType::Sh0), kActive);
        const float scale_grad_diff = max_abs_diff(
            ref_opt.get_grad(training::ParamType::Scaling),
            ft_opt.get_grad(training::ParamType::Scaling), kActive);
        const float rot_grad_diff = max_abs_diff(
            ref_opt.get_grad(training::ParamType::Rotation),
            ft_opt.get_grad(training::ParamType::Rotation), kActive);
        const float opac_grad_diff = max_abs_diff(
            ref_opt.get_grad(training::ParamType::Opacity),
            ft_opt.get_grad(training::ParamType::Opacity), kActive);
        const float sb_grad_diff = max_abs_diff(
            ref_opt.get_grad(training::ParamType::SbParams),
            ft_opt.get_grad(training::ParamType::SbParams), kActive);

        EXPECT_LT(mean_grad_diff, 1e-4f);
        EXPECT_LT(sh0_grad_diff, 1e-4f);
        EXPECT_LT(scale_grad_diff, 1e-4f);
        EXPECT_LT(rot_grad_diff, 1e-4f);
        EXPECT_LT(opac_grad_diff, 1e-4f);
        EXPECT_LT(sb_grad_diff, 1e-4f);

        // 3. Adam step mutates active [0, kActive) while leaving frozen tail bit-identical.
        const auto active_means_before = ft_model.means().slice(0, 0, kActive).clone();
        ft_opt.step(1);
        ft_opt.zero_grad(1);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        EXPECT_GT(max_abs_diff(active_means_before, ft_model.means().slice(0, 0, kActive)), 1e-5f);
        EXPECT_EQ(max_abs_diff(tail_means_before, ft_model.means().slice(0, kActive, kActive + kFrozen)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_sh0_before, ft_model.sh0().slice(0, kActive, kActive + kFrozen)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_scales_before, ft_model.scaling_raw().slice(0, kActive, kActive + kFrozen)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_rots_before, ft_model.rotation_raw().slice(0, kActive, kActive + kFrozen)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_opacs_before, ft_model.opacity_raw().slice(0, kActive, kActive + kFrozen)), 0.0f);

        // 4. MRNF lifecycle (initialize -> post_backward -> refine -> step) keeps frozen tail bit-identical!
        core::param::OptimizationParameters mrnf_params;
        mrnf_params.iterations = 200;
        mrnf_params.start_refine = 1;
        mrnf_params.stop_refine = 100;
        mrnf_params.refine_every = 2;
        mrnf_params.max_cap = 256;
        mrnf_params.use_error_map = true;
        mrnf_params.use_edge_map = false;
        mrnf_params.sb_lobes = kSbLobes;
        mrnf_params.sb_start_iter = 0;

        training::MRNF mrnf(ft_model);
        mrnf.initialize(mrnf_params);
        ASSERT_TRUE(ft_model.has_frozen_tail());
        ASSERT_EQ(ft_model.frozen_tail_count(), kFrozen);

        auto error_map = core::Tensor::full({static_cast<size_t>(kH), static_cast<size_t>(kW)}, 0.5f, core::Device::CUDA);
        for (int it = 1; it <= 3; ++it) {
            auto step_fwd = training::gsplat_rasterize_forward(
                cam, ft_model, bg, 0, 0, 0, 0, 1.0f, training::GsplatRenderMode::RGB,
                true, core::Tensor{}, core::Tensor{}, nullptr, 0, /*enable_sb=*/true);
            ASSERT_TRUE(step_fwd.has_value()) << step_fwd.error();
            auto bp = mrnf.blend_peak_scratch(it);
            if (bp.is_valid()) {
                bp.zero_();
            }
            training::gsplat_rasterize_backward(
                step_fwd->second, g_rgb, g_alpha, ft_model, mrnf.get_optimizer(),
                error_map, core::Tensor{}, core::Tensor{},
                core::Tensor{}, core::Tensor{}, 0.0f, {}, bp);
            mrnf.pre_step(it, step_fwd->first);
            mrnf.post_backward(it, step_fwd->first);
            mrnf.step(it);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        ASSERT_TRUE(ft_model.has_frozen_tail());
        ASSERT_EQ(ft_model.frozen_tail_count(), kFrozen);
        const size_t cur_active = ft_model.active_trainable_count();
        const size_t cur_total = static_cast<size_t>(ft_model.size());
        ASSERT_EQ(cur_total, cur_active + kFrozen);
        EXPECT_EQ(ft_model.sb_params().shape()[0], cur_active);
        EXPECT_EQ(max_abs_diff(tail_means_before, ft_model.means().slice(0, cur_active, cur_total)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_sh0_before, ft_model.sh0().slice(0, cur_active, cur_total)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_scales_before, ft_model.scaling_raw().slice(0, cur_active, cur_total)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_rots_before, ft_model.rotation_raw().slice(0, cur_active, cur_total)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_opacs_before, ft_model.opacity_raw().slice(0, cur_active, cur_total)), 0.0f);

        // 5. strip_frozen_tail leaves strictly [0, cur_active).
        ft_model.strip_frozen_tail();
        EXPECT_FALSE(ft_model.has_frozen_tail());
        EXPECT_EQ(ft_model.size(), cur_active);
        EXPECT_EQ(ft_model.active_trainable_count(), cur_active);
    }

    TEST(M2FrozenTailAndAppearanceTest, GlobalAppearanceBundleRoundTripCollisionFreeRemapAndFrozenBackward) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        ScopedTempDir tmp("global_appearance");

        // Build Stage-1 PPISP with 6 frames across 2 physical cameras and distinct parameters.
        training::PPISPConfig cfg;
        training::PPISP stage1_ppisp(1000, cfg);
        const std::vector<std::tuple<int, int, std::string>> stage1_frames = {
            {10, 1, "cam0/img_000.jpg"},
            {20, 1, "cam0/img_001.jpg"},
            {30, 1, "cam0/img_002.jpg"},
            {40, 2, "cam1/img_000.jpg"},
            {50, 2, "cam1/img_001.jpg"},
            {60, 2, "cam1/img_002.jpg"},
        };
        std::vector<std::pair<int, std::string>> stage1_uid_names;
        for (const auto& [uid, cam_id, name] : stage1_frames) {
            stage1_ppisp.register_frame(uid, cam_id);
            stage1_uid_names.emplace_back(uid, name);
        }
        stage1_ppisp.finalize();

        // Populate distinct non-zero per-frame exposure and color latents.
        const std::vector<float> exp_vals = {-0.35f, 0.22f, -0.10f, 0.45f, -0.28f, 0.17f};
        stage1_ppisp.exposure_params().copy_from(
            core::Tensor::from_vector(exp_vals, {exp_vals.size()}, core::Device::CUDA));
        std::vector<float> color_vals(stage1_frames.size() * 8u);
        for (size_t i = 0; i < color_vals.size(); ++i) {
            color_vals[i] = 0.03f * static_cast<float>((static_cast<int>(i) % 7) - 3);
        }
        stage1_ppisp.color_params().copy_from(
            core::Tensor::from_vector(color_vals, {stage1_frames.size() * 8u}, core::Device::CUDA));

        // Build Stage-1 BackgroundSH with non-zero SH values.
        training::BackgroundSH stage1_sky;
        const size_t n_sky_coeffs = static_cast<size_t>(stage1_sky.num_coeffs()) * 3u;
        std::vector<float> sky_coeffs(n_sky_coeffs);
        for (size_t i = 0; i < n_sky_coeffs; ++i) {
            sky_coeffs[i] = 0.1f + 0.02f * static_cast<float>(i % 5);
        }
        stage1_sky.set_coefficient_values(sky_coeffs);

        // Capture + atomic save + reload.
        auto captured = training::GlobalAppearanceBundle::capture(&stage1_ppisp, stage1_uid_names, &stage1_sky);
        ASSERT_TRUE(captured.has_value()) << captured.error();
        const fs::path bundle_path = tmp.path() / "global_appearance.gsb";
        auto saved = captured->save_atomic(bundle_path);
        ASSERT_TRUE(saved.has_value()) << saved.error();

        auto loaded = training::GlobalAppearanceBundle::load(bundle_path);
        ASSERT_TRUE(loaded.has_value()) << loaded.error();
        EXPECT_TRUE(loaded->has_ppisp);
        EXPECT_TRUE(loaded->has_background_sh);
        EXPECT_FALSE(loaded->background_closed_black);

        // Tricky Stage-2 subset remap with overlapping & swapped UIDs:
        // local_uid 20 -> "cam0/img_000.jpg" (Stage-1 uid 10)
        // local_uid 10 -> "cam0/img_001.jpg" (Stage-1 uid 20)
        // local_uid 0  -> "cam1/img_001.jpg" (Stage-1 uid 50)
        const std::vector<std::pair<int, std::string>> stage2_local_cams = {
            {20, "cam0\\img_000.jpg"}, // test backslash normalization too
            {10, "cam0/img_001.jpg"},
            {0, "cam1/img_001.jpg"},
        };
        auto stage2_ppisp_res = loaded->instantiate_ppisp_for_cameras(500, stage2_local_cams);
        ASSERT_TRUE(stage2_ppisp_res.has_value()) << stage2_ppisp_res.error();
        auto& stage2_ppisp = *stage2_ppisp_res.value();

        // Forward parity for every remapped frame.
        std::mt19937 rng(404u);
        std::uniform_real_distribution<float> pix_dist(0.1f, 0.8f);
        std::vector<float> img_v(3u * 32u * 32u);
        for (auto& v : img_v) v = pix_dist(rng);
        auto rgb = core::Tensor::from_vector(img_v, {3, 32, 32}, core::Device::CUDA);

        const std::vector<std::tuple<int, int, int>> check_pairs = {
            {20, 10, 1},
            {10, 20, 1},
            {0, 50, 2},
        };
        for (const auto& [local_uid, s1_uid, cam_id] : check_pairs) {
            auto ref_out = stage1_ppisp.apply(rgb, cam_id, s1_uid);
            auto s2_out = stage2_ppisp.apply(rgb, cam_id, local_uid);
            EXPECT_LT(max_abs_diff(ref_out, s2_out), 1e-6f)
                << "Mismatch for local_uid=" << local_uid << " vs stage1_uid=" << s1_uid;
        }

        // Frozen backward_rgb_only_in_place matches backward_in_place on dL/drgb and leaves PPISP grads zero.
        stage2_ppisp.zero_grad();
        auto grad_frozen = core::Tensor::full({3, 32, 32}, 0.25f, core::Device::CUDA);
        auto grad_ref = grad_frozen.clone();
        stage2_ppisp.backward_rgb_only_in_place(rgb, grad_frozen, 1, 20, true);
        EXPECT_EQ(stage2_ppisp.exposure_grad().abs().sum_scalar(), 0.0f);
        EXPECT_EQ(stage2_ppisp.color_grad().abs().sum_scalar(), 0.0f);
        EXPECT_EQ(stage2_ppisp.vignetting_grad().abs().sum_scalar(), 0.0f);

        stage1_ppisp.zero_grad();
        stage1_ppisp.backward_in_place(rgb, grad_ref, 1, 10, true, false);
        EXPECT_LT(max_abs_diff(grad_frozen, grad_ref), 1e-6f);

        // BackgroundSH round-trip parity.
        auto stage2_sky_res = loaded->instantiate_background_sh();
        ASSERT_TRUE(stage2_sky_res.has_value()) << stage2_sky_res.error();
        EXPECT_LT(max_abs_diff(stage1_sky.values(), stage2_sky_res.value()->values()), 1e-6f);

        // Missing local camera name must fail loudly when allow_missing_frames=false.
        auto missing_res = loaded->instantiate_ppisp_for_cameras(500, {{99, "cam0/does_not_exist.jpg"}}, false);
        EXPECT_FALSE(missing_res.has_value());

        // Corrupted checksum must fail loudly.
        {
            std::fstream fs_corrupt(core::native_fs::native_path(bundle_path),
                                    std::ios::in | std::ios::out | std::ios::binary);
            ASSERT_TRUE(fs_corrupt.good());
            fs_corrupt.seekp(-1, std::ios::end);
            char last = 0;
            fs_corrupt.seekg(-1, std::ios::end);
            fs_corrupt.read(&last, 1);
            last ^= 0x55;
            fs_corrupt.seekp(-1, std::ios::end);
            fs_corrupt.write(&last, 1);
        }
        auto corrupt_res = training::GlobalAppearanceBundle::load(bundle_path);
        EXPECT_FALSE(corrupt_res.has_value());
    }

    TEST(M2FrozenTailAndAppearanceTest, SeamBandScaleGuardClampsBoundaryOnly) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        // Core box XY = [0, 10] x [0, 10], band_width_m = 1.0 m, max_log_scale = log(0.05).
        const float big = std::log(0.50f);
        const float cap = std::log(0.05f);
        const float small = std::log(0.02f);

        const std::vector<float> means_v = {
            5.0f, 5.0f, 1.0f,  // 0: interior (>1m from all faces) -> untouched
            0.3f, 5.0f, 1.0f,  // 1: inside left XY seam band -> clamped
            9.6f, 5.0f, 1.0f,  // 2: inside right XY seam band -> clamped
            5.0f, 10.4f, 1.0f, // 3: halo just outside top XY face (within +1m) -> clamped
            5.0f, 5.0f, 1.0f,  // 4: interior small -> untouched
            -2.5f, 5.0f, 1.0f, // 5: far outside core (>1m outside) -> untouched
        };
        const std::vector<float> scales_v = {
            big, big, small,
            big, big, small,
            big, small, big,
            big, big, big,
            small, small, small,
            big, big, big,
        };
        auto means = core::Tensor::from_vector(means_v, {6, 3}, core::Device::CUDA);
        auto scales = core::Tensor::from_vector(scales_v, {6, 3}, core::Device::CUDA);

        training::kernels::SeamScaleGuardConfig cfg;
        cfg.enabled = true;
        cfg.core_min[0] = 0.0f;
        cfg.core_min[1] = 0.0f;
        cfg.core_min[2] = 0.0f;
        cfg.core_max[0] = 10.0f;
        cfg.core_max[1] = 10.0f;
        cfg.core_max[2] = 10.0f;
        cfg.band_width_m = 1.0f;
        cfg.max_log_scale = cap;
        cfg.guard_z_faces = false;

        training::kernels::launch_clamp_seam_band_log_scales(
            means.ptr<float>(), scales.ptr<float>(), 6u, cfg);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        auto out = scales.cpu().contiguous();
        const float* p = out.ptr<float>();

        // 0: interior -> untouched
        EXPECT_FLOAT_EQ(p[0 * 3 + 0], big);
        EXPECT_FLOAT_EQ(p[0 * 3 + 1], big);
        EXPECT_FLOAT_EQ(p[0 * 3 + 2], small);
        // 1: left seam -> big axes clamped, small untouched
        EXPECT_FLOAT_EQ(p[1 * 3 + 0], cap);
        EXPECT_FLOAT_EQ(p[1 * 3 + 1], cap);
        EXPECT_FLOAT_EQ(p[1 * 3 + 2], small);
        // 2: right seam -> big axes clamped, small untouched
        EXPECT_FLOAT_EQ(p[2 * 3 + 0], cap);
        EXPECT_FLOAT_EQ(p[2 * 3 + 1], small);
        EXPECT_FLOAT_EQ(p[2 * 3 + 2], cap);
        // 3: halo within +band_width_m -> all clamped
        EXPECT_FLOAT_EQ(p[3 * 3 + 0], cap);
        EXPECT_FLOAT_EQ(p[3 * 3 + 1], cap);
        EXPECT_FLOAT_EQ(p[3 * 3 + 2], cap);
        // 4: interior small -> untouched
        EXPECT_FLOAT_EQ(p[4 * 3 + 0], small);
        // 5: far outside -> untouched
        EXPECT_FLOAT_EQ(p[5 * 3 + 0], big);
    }

    TEST(M2FrozenTailAndAppearanceTest, DistortedPinholeNonAosFrozenTailBackwardAndSafetyInvariants) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        constexpr size_t kActive = 64;
        constexpr size_t kFrozen = 32;
        constexpr int kSbLobes = 2;
        constexpr int kW = 64;
        constexpr int kH = 64;

        // Distorted pinhole camera disables perfect_pinhole while global_shutter=true,
        // forcing gs_contract_ok==false and the non-AoS dense backward + record_blend_peak path.
        auto radial = core::Tensor::from_vector(
            {-0.05f, 0.01f, 0.0f, 0.0f, 0.0f, 0.0f}, {6}, core::Device::CPU);
        auto tangential = core::Tensor::zeros({2}, core::Device::CPU);
        core::Camera cam(
            core::Tensor::eye(3, core::Device::CPU),
            core::Tensor::zeros({3}, core::Device::CPU),
            static_cast<float>(kW), static_cast<float>(kH),
            0.5f * static_cast<float>(kW), 0.5f * static_cast<float>(kH),
            radial, tangential,
            core::CameraModelType::PINHOLE,
            "cam/distorted_0.jpg",
            {}, {},
            kW, kH,
            0, 1);

        auto active = make_synthetic_splats(kActive, 2.0f, 5.5f, 501u, kSbLobes);
        auto proxy = make_synthetic_splats(kFrozen, 2.5f, 4.5f, 602u, /*sb_lobes=*/0);

        // Reference full model with strictly zero SB contribution on proxy rows.
        core::SplatData ref_model(
            0,
            core::Tensor::cat({active.means(), proxy.means()}, 0).contiguous(),
            core::Tensor::cat({active.sh0(), proxy.sh0()}, 0).contiguous(),
            core::Tensor{},
            core::Tensor::cat({active.scaling_raw(), proxy.scaling_raw()}, 0).contiguous(),
            core::Tensor::cat({active.rotation_raw(), proxy.rotation_raw()}, 0).contiguous(),
            core::Tensor::cat({active.opacity_raw(), proxy.opacity_raw()}, 0).contiguous(),
            5.0f);
        auto zero_sb = core::Tensor::zeros(
            {kFrozen, static_cast<size_t>(kSbLobes * 6)}, core::Device::CPU, core::DataType::Float32);
        float* zp = zero_sb.ptr<float>();
        for (size_t i = 0; i < kFrozen; ++i) {
            for (int l = 0; l < kSbLobes; ++l) {
                const size_t base = i * static_cast<size_t>(kSbLobes * 6) + static_cast<size_t>(l * 6);
                zp[base + 0] = -20.0f;
                zp[base + 1] = -20.0f;
                zp[base + 2] = -20.0f;
                zp[base + 5] = 0.5f;
            }
        }
        ref_model.set_sb_params(
            core::Tensor::cat({active.sb_params(), zero_sb.to(core::DataType::Float16).cuda()}, 0).contiguous(),
            kSbLobes);

        auto ft_model = active.clone();
        ft_model.append_frozen_tail(proxy);
        ASSERT_TRUE(ft_model.has_frozen_tail());
        ASSERT_EQ(ft_model.active_trainable_count(), kActive);

        const auto tail_means_before = ft_model.means().slice(0, kActive, kActive + kFrozen).clone();
        const auto tail_sh0_before = ft_model.sh0().slice(0, kActive, kActive + kFrozen).clone();
        const auto tail_scales_before = ft_model.scaling_raw().slice(0, kActive, kActive + kFrozen).clone();
        const auto tail_rots_before = ft_model.rotation_raw().slice(0, kActive, kActive + kFrozen).clone();
        const auto tail_opacs_before = ft_model.opacity_raw().slice(0, kActive, kActive + kFrozen).clone();

        // Size blend_peak and densification_info strictly to kActive on ft_model so any
        // unguarded frozen-tail write triggers an OOB fault or corrupts parity.
        ref_model._densification_info = core::Tensor::zeros({2, kActive + kFrozen}, core::Device::CUDA);
        ft_model._densification_info = core::Tensor::zeros({2, kActive}, core::Device::CUDA);
        auto ref_bp = core::Tensor::zeros({kActive + kFrozen}, core::Device::CUDA);
        auto ft_bp = core::Tensor::zeros({kActive}, core::Device::CUDA);
        auto error_map = core::Tensor::full({static_cast<size_t>(kH), static_cast<size_t>(kW)}, 0.4f, core::Device::CUDA);
        auto bg = core::Tensor::zeros({3}, core::Device::CUDA);

        training::AdamConfig opt_cfg;
        opt_cfg.lr = 1e-2f;
        training::AdamOptimizer ref_opt(ref_model, opt_cfg);
        ref_opt.allocate_gradients();
        training::AdamOptimizer ft_opt(ft_model, opt_cfg);
        ft_opt.allocate_gradients();

        std::mt19937 grng(703u);
        std::uniform_real_distribution<float> gd(-1.0f, 1.0f);
        std::vector<float> grad_rgb_v(3u * kH * kW);
        std::vector<float> grad_alpha_v(kH * kW);
        std::vector<float> grad_depth_v(kH * kW);
        std::vector<float> grad_normal_v(3u * kH * kW);
        for (auto& v : grad_rgb_v) v = gd(grng);
        for (auto& v : grad_alpha_v) v = gd(grng);
        for (auto& v : grad_depth_v) v = gd(grng);
        for (auto& v : grad_normal_v) v = gd(grng);

        auto g_rgb = core::Tensor::from_vector(grad_rgb_v, {3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, core::Device::CUDA);
        auto g_alpha = core::Tensor::from_vector(grad_alpha_v, {1, static_cast<size_t>(kH), static_cast<size_t>(kW)}, core::Device::CUDA);
        auto g_depth = core::Tensor::from_vector(grad_depth_v, {1, static_cast<size_t>(kH), static_cast<size_t>(kW)}, core::Device::CUDA);
        auto g_normal = core::Tensor::from_vector(grad_normal_v, {3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, core::Device::CUDA);

        auto ref_fwd = training::gsplat_rasterize_forward(
            cam, ref_model, bg, 0, 0, 0, 0, 1.0f, training::GsplatRenderMode::RGB_D_N,
            true, core::Tensor{}, core::Tensor{}, nullptr, 0, /*enable_sb=*/true);
        ASSERT_TRUE(ref_fwd.has_value()) << ref_fwd.error();
        const auto ref_image = ref_fwd->first.image.clone();
        training::gsplat_rasterize_backward(
            ref_fwd->second, g_rgb, g_alpha, ref_model, ref_opt,
            error_map, core::Tensor{}, core::Tensor{},
            g_depth, g_normal, 0.0f, {}, ref_bp);

        auto ft_fwd = training::gsplat_rasterize_forward(
            cam, ft_model, bg, 0, 0, 0, 0, 1.0f, training::GsplatRenderMode::RGB_D_N,
            true, core::Tensor{}, core::Tensor{}, nullptr, 0, /*enable_sb=*/true);
        ASSERT_TRUE(ft_fwd.has_value()) << ft_fwd.error();
        const auto ft_image = ft_fwd->first.image.clone();
        training::gsplat_rasterize_backward(
            ft_fwd->second, g_rgb, g_alpha, ft_model, ft_opt,
            error_map, core::Tensor{}, core::Tensor{},
            g_depth, g_normal, 0.0f, {}, ft_bp);

        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_LT(max_abs_diff(ref_image, ft_image), 1e-5f);
        EXPECT_LT(max_abs_diff(ref_bp, ft_bp, kActive), 1e-5f);
        EXPECT_LT(max_abs_diff(ref_opt.get_grad(training::ParamType::Means),
                               ft_opt.get_grad(training::ParamType::Means), kActive), 1e-4f);
        EXPECT_LT(max_abs_diff(ref_opt.get_grad(training::ParamType::Sh0),
                               ft_opt.get_grad(training::ParamType::Sh0), kActive), 1e-4f);
        EXPECT_LT(max_abs_diff(ref_opt.get_grad(training::ParamType::Scaling),
                               ft_opt.get_grad(training::ParamType::Scaling), kActive), 1e-4f);
        EXPECT_LT(max_abs_diff(ref_opt.get_grad(training::ParamType::Rotation),
                               ft_opt.get_grad(training::ParamType::Rotation), kActive), 1e-4f);
        EXPECT_LT(max_abs_diff(ref_opt.get_grad(training::ParamType::Opacity),
                               ft_opt.get_grad(training::ParamType::Opacity), kActive), 1e-4f);
        EXPECT_LT(max_abs_diff(ref_opt.get_grad(training::ParamType::SbParams),
                               ft_opt.get_grad(training::ParamType::SbParams), kActive), 1e-4f);

        ft_opt.step(1);
        ft_opt.zero_grad(1);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(max_abs_diff(tail_means_before, ft_model.means().slice(0, kActive, kActive + kFrozen)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_sh0_before, ft_model.sh0().slice(0, kActive, kActive + kFrozen)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_scales_before, ft_model.scaling_raw().slice(0, kActive, kActive + kFrozen)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_rots_before, ft_model.rotation_raw().slice(0, kActive, kActive + kFrozen)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_opacs_before, ft_model.opacity_raw().slice(0, kActive, kActive + kFrozen)), 0.0f);

        // SplatData::serialize() must reject models with an attached frozen tail.
        {
            std::ostringstream oss(std::ios::binary);
            EXPECT_THROW(ft_model.serialize(oss), std::runtime_error);
        }

        // SplatData::apply_deleted() with frozen tail detaches/reattaches safely, keeping
        // sb_params and active_trainable_count consistent and the frozen tail bit-identical.
        {
            std::vector<bool> del_mask(kActive + kFrozen, false);
            del_mask[0] = true;
            del_mask[5] = true;
            del_mask[10] = true;
            del_mask[kActive + 3] = true; // tail bits must be ignored on compaction
            auto del_tensor = core::Tensor::from_vector(del_mask, {kActive + kFrozen}, core::Device::CUDA);
            (void)ft_model.soft_delete(del_tensor);
            const size_t removed = ft_model.apply_deleted();
            EXPECT_EQ(removed, 3u);
            EXPECT_TRUE(ft_model.has_frozen_tail());
            EXPECT_EQ(ft_model.active_trainable_count(), kActive - 3u);
            EXPECT_EQ(ft_model.frozen_tail_count(), kFrozen);
            EXPECT_EQ(ft_model.size(), kActive - 3u + kFrozen);
            ASSERT_TRUE(ft_model.has_spherical_beta());
            EXPECT_EQ(ft_model.sb_params().shape()[0], kActive - 3u);
            const size_t new_active = ft_model.active_trainable_count();
            const size_t new_total = static_cast<size_t>(ft_model.size());
            EXPECT_EQ(max_abs_diff(tail_means_before, ft_model.means().slice(0, new_active, new_total)), 0.0f);
            EXPECT_EQ(max_abs_diff(tail_sh0_before, ft_model.sh0().slice(0, new_active, new_total)), 0.0f);
        }

        // SplatData::append_frozen_tail() must reject SH1-3 models (_max_sh_degree > 0).
        {
            auto sh1_model = make_synthetic_splats(16, 2.0f, 4.0f, 801u, /*sb_lobes=*/0);
            sh1_model.set_sh_degree(1);
            ASSERT_GT(sh1_model.get_max_sh_degree(), 0);
            EXPECT_THROW(sh1_model.append_frozen_tail(proxy), std::invalid_argument);
        }
    }

    TEST(M2FrozenTailAndAppearanceTest, BilateralGridProjectImageZeroDcPreservesZeroSharedOffset) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        training::BilateralGrid::Config cfg;
        cfg.lr = 0.05;
        cfg.per_image_adam = true;
        cfg.charbonnier_tv = true;
        cfg.warmup_steps = 0;

        constexpr int kNumImages = 4;
        constexpr int kW = 4;
        constexpr int kH = 4;
        constexpr int kL = 2;
        training::BilateralGrid grid(kNumImages, kW, kH, kL, 100, cfg);

        // Non-zero spatially varying RGB and strongly biased grad_out to drive non-zero DC updates.
        std::vector<float> rgb_h(3u * 16u * 16u);
        std::vector<float> grad_h(3u * 16u * 16u);
        for (int y = 0; y < 16; ++y) {
            for (int x = 0; x < 16; ++x) {
                const size_t px = static_cast<size_t>(y * 16 + x);
                rgb_h[0u * 256u + px] = 0.25f + 0.5f * static_cast<float>(x) / 15.0f;
                rgb_h[1u * 256u + px] = 0.30f + 0.4f * static_cast<float>(y) / 15.0f;
                rgb_h[2u * 256u + px] = 0.40f + 0.3f * static_cast<float>((x + y) % 16) / 15.0f;
                grad_h[0u * 256u + px] = 0.35f;
                grad_h[1u * 256u + px] = -0.25f;
                grad_h[2u * 256u + px] = 0.15f;
            }
        }
        auto rgb = core::Tensor::from_vector(rgb_h, {3, 16, 16}, core::Device::CUDA);
        auto grad_out = core::Tensor::from_vector(grad_h, {3, 16, 16}, core::Device::CUDA);

        for (int pass = 0; pass < 3; ++pass) {
            for (int img = 0; img < kNumImages; ++img) {
                grid.zero_grad();
                (void)grid.apply(rgb, img);
                (void)grid.backward(rgb, grad_out, img);
                grid.step_image(img, 0.01f);
                grid.project_image_zero_dc(img);
            }
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            const auto shared_off = grid.shared_offset().cpu().to_vector();
            const auto chan_sum = grid.channel_sum().cpu().to_vector();
            ASSERT_EQ(shared_off.size(), static_cast<size_t>(grid.channels()));
            for (size_t c = 0; c < shared_off.size(); ++c) {
                EXPECT_EQ(shared_off[c], 0.0f) << "shared_offset drifted at pass=" << pass << " ch=" << c;
                EXPECT_EQ(chan_sum[c], 0.0f) << "channel_sum drifted at pass=" << pass << " ch=" << c;
            }

            const auto g_cpu = grid.grids().cpu().contiguous();
            const float* gp = g_cpu.ptr<float>();
            const size_t spatial = static_cast<size_t>(kL * kH * kW);
            const size_t slice_stride = static_cast<size_t>(grid.channels()) * spatial;
            for (int img = 0; img < kNumImages; ++img) {
                for (int c = 0; c < grid.channels(); ++c) {
                    double sum = 0.0;
                    const float* ch_ptr = gp + static_cast<size_t>(img) * slice_stride +
                                          static_cast<size_t>(c) * spatial;
                    for (size_t k = 0; k < spatial; ++k) {
                        sum += static_cast<double>(ch_ptr[k]);
                    }
                    const double mean = sum / static_cast<double>(spatial);
                    EXPECT_NEAR(mean, 0.0, 1e-5) << "Non-zero slice mean img=" << img << " ch=" << c;
                }
            }
        }

        // Calling project_image() on a charbonnier_tv grid must also keep shared_offset strictly zero.
        grid.zero_grad();
        (void)grid.apply(rgb, 0);
        (void)grid.backward(rgb, grad_out, 0);
        grid.step_image(0, 0.01f);
        grid.project_image(0);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        for (const float v : grid.shared_offset().cpu().to_vector()) {
            EXPECT_EQ(v, 0.0f);
        }
        for (const float v : grid.channel_sum().cpu().to_vector()) {
            EXPECT_EQ(v, 0.0f);
        }
    }

    TEST(M2FrozenTailAndAppearanceTest, FrozenTailSkyNullspaceStrideAndRegularizationLosses) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        constexpr size_t kActive = 48;
        constexpr size_t kFrozen = 24;

        auto active = make_synthetic_splats(kActive, 2.0f, 5.0f, 901u, /*sb_lobes=*/0);
        auto proxy = make_synthetic_splats(kFrozen, 2.5f, 4.5f, 902u, /*sb_lobes=*/0);
        auto ft_model = active.clone();
        ft_model.append_frozen_tail(proxy);
        ASSERT_TRUE(ft_model.has_frozen_tail());
        ASSERT_EQ(ft_model.active_trainable_count(), kActive);

        // 1) Verify sh0_stride = sh0.numel() / sh0.shape()[0] == 3 with frozen tail attached
        //    (dividing by active_trainable_count would erroneously compute 4).
        EXPECT_EQ(static_cast<int>(ft_model.sh0().numel() / ft_model.sh0().shape()[0]), 3);
        EXPECT_NE(static_cast<int>(ft_model.sh0().numel() / ft_model.active_trainable_count()), 3);

        training::BackgroundSH sky;
        const size_t n_sky_coeffs = static_cast<size_t>(sky.num_coeffs()) * 3u;
        std::vector<float> sky_vals(n_sky_coeffs, 0.2f);
        sky.set_coefficient_values(sky_vals);

        auto cam = make_pinhole_camera(64, 64);
        auto coverage = core::Tensor::full({kActive}, 12.0f, core::Device::CUDA);
        auto ref_opac_grad = core::Tensor::zeros({kActive}, core::Device::CUDA);
        auto ft_opac_grad = core::Tensor::zeros({kActive}, core::Device::CUDA);

        const auto sky_up = sky.up_axis();
        const auto sky_e1 = sky.sky_frame_e1();
        const auto sky_e2 = sky.sky_frame_e2();

        auto make_sky_reg = [&](const core::SplatData& m) {
            return training::kernels::GutSkyNullspaceRegularization{
                .means = m.means().ptr<float>(),
                .sh0 = m.sh0().ptr<float>(),
                .sh0_stride = static_cast<int>(m.sh0().numel() / m.sh0().shape()[0]),
                .cam_position = cam.cam_position_ptr(),
                .sky_sh_coeffs = sky.values().ptr<float>(),
                .sky_sh_degree = sky.degree(),
                .sky_up_x = sky_up[0],
                .sky_up_y = sky_up[1],
                .sky_up_z = sky_up[2],
                .weight = 0.05f,
                .sky_e1_x = sky_e1[0],
                .sky_e1_y = sky_e1[1],
                .sky_e1_z = sky_e1[2],
                .sky_e2_x = sky_e2[0],
                .sky_e2_y = sky_e2[1],
                .sky_e2_z = sky_e2[2],
            };
        };

        training::kernels::launch_gut_visible_opacity_regularization(
            active.opacity_raw().ptr<float>(), coverage.ptr<float>(), nullptr,
            ref_opac_grad.ptr<float>(), kActive, 0.01f, 1.0f / (64.0f * 64.0f),
            nullptr, make_sky_reg(active));
        training::kernels::launch_gut_visible_opacity_regularization(
            ft_model.opacity_raw().ptr<float>(), coverage.ptr<float>(), nullptr,
            ft_opac_grad.ptr<float>(), kActive, 0.01f, 1.0f / (64.0f * 64.0f),
            nullptr, make_sky_reg(ft_model));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_LT(max_abs_diff(ref_opac_grad, ft_opac_grad), 1e-6f);

        // 2) Verify ScaleRegularization and OpacityRegularization with frozen-tail active prefix slicing.
        training::AdamOptimizer ref_opt(active, training::AdamConfig{});
        ref_opt.allocate_gradients();
        ref_opt.zero_grad(0);
        training::AdamOptimizer ft_opt(ft_model, training::AdamConfig{});
        ft_opt.allocate_gradients();
        ft_opt.zero_grad(0);

        const auto ref_scale_loss = training::losses::ScaleRegularization::forward(
            active.scaling_raw(), ref_opt.get_grad(training::ParamType::Scaling), {.weight = 0.02f});
        const auto ft_scale_loss = training::losses::ScaleRegularization::forward(
            ft_model.scaling_raw().slice(0, 0, ft_model.active_trainable_count()),
            ft_opt.get_grad(training::ParamType::Scaling), {.weight = 0.02f});
        ASSERT_TRUE(ref_scale_loss.has_value()) << ref_scale_loss.error();
        ASSERT_TRUE(ft_scale_loss.has_value()) << ft_scale_loss.error();
        EXPECT_NEAR(ref_scale_loss->item(), ft_scale_loss->item(), 1e-6f);
        EXPECT_LT(max_abs_diff(ref_opt.get_grad(training::ParamType::Scaling),
                               ft_opt.get_grad(training::ParamType::Scaling)), 1e-6f);

        const auto ref_opac_loss = training::losses::OpacityRegularization::forward(
            active.opacity_raw(), ref_opt.get_grad(training::ParamType::Opacity), {.weight = 0.03f});
        const auto ft_opac_loss = training::losses::OpacityRegularization::forward(
            ft_model.opacity_raw().slice(0, 0, ft_model.active_trainable_count()),
            ft_opt.get_grad(training::ParamType::Opacity), {.weight = 0.03f});
        ASSERT_TRUE(ref_opac_loss.has_value()) << ref_opac_loss.error();
        ASSERT_TRUE(ft_opac_loss.has_value()) << ft_opac_loss.error();
        EXPECT_NEAR(ref_opac_loss->item(), ft_opac_loss->item(), 1e-6f);
        EXPECT_LT(max_abs_diff(ref_opt.get_grad(training::ParamType::Opacity),
                               ft_opt.get_grad(training::ParamType::Opacity)), 1e-6f);
    }

    TEST(M2FrozenTailAndAppearanceTest, GlobalAppearanceBundleRemapsRenumberedCameraIds) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        training::PPISP stage1_ppisp(1000, training::PPISPConfig{});
        stage1_ppisp.register_frame(10, 1);
        stage1_ppisp.register_frame(20, 1);
        stage1_ppisp.register_frame(30, 2);
        stage1_ppisp.finalize();

        stage1_ppisp.exposure_params().copy_from(
            core::Tensor::from_vector({-0.25f, 0.30f, -0.15f}, {3}, core::Device::CUDA));
        // Set distinct per-camera vignetting so wrong camera_id mapping would cause large pixel diffs.
        std::vector<float> vig_vals(2u * 3u * 5u, 0.0f);
        for (int ch = 0; ch < 3; ++ch) {
            vig_vals[(0 * 3 + ch) * 5 + 2] = -0.12f; // camera 1
            vig_vals[(1 * 3 + ch) * 5 + 2] = -0.45f; // camera 2
        }
        stage1_ppisp.vignetting_params().copy_from(
            core::Tensor::from_vector(vig_vals, stage1_ppisp.vignetting_params().shape(), core::Device::CUDA));

        const std::vector<std::pair<int, std::string>> stage1_uid_names = {
            {10, "cam0/f0.jpg"},
            {20, "cam0/f1.jpg"},
            {30, "cam1/f0.jpg"},
        };
        auto bundle = training::GlobalAppearanceBundle::capture(&stage1_ppisp, stage1_uid_names, nullptr);
        ASSERT_TRUE(bundle.has_value()) << bundle.error();

        // Partition renumbers camera_id 1 -> 101 and camera_id 2 -> 202, and frame UIDs -> 0, 1, 2.
        const std::vector<training::GlobalAppearanceBundle::LocalCameraMapping> local_cams = {
            {.uid = 0, .camera_id = 101, .image_name = "cam0/f0.jpg"},
            {.uid = 1, .camera_id = 101, .image_name = "cam0/f1.jpg"},
            {.uid = 2, .camera_id = 202, .image_name = "cam1/f0.jpg"},
        };
        auto inst = bundle->instantiate_ppisp_for_cameras(500, local_cams, /*allow_missing_frames=*/false);
        ASSERT_TRUE(inst.has_value()) << inst.error();
        EXPECT_TRUE((*inst)->is_known_camera(101));
        EXPECT_TRUE((*inst)->is_known_camera(202));

        auto rgb = core::Tensor::full({3, 32, 32}, 0.55f, core::Device::CUDA);
        EXPECT_LT(max_abs_diff(stage1_ppisp.apply(rgb, 1, 10), (*inst)->apply(rgb, 101, 0)), 1e-6f);
        EXPECT_LT(max_abs_diff(stage1_ppisp.apply(rgb, 1, 20), (*inst)->apply(rgb, 101, 1)), 1e-6f);
        EXPECT_LT(max_abs_diff(stage1_ppisp.apply(rgb, 2, 30), (*inst)->apply(rgb, 202, 2)), 1e-6f);

        // Conflicting local camera_id mapping (two frames from different Stage-1 cameras sharing
        // one local camera_id) must fail loudly.
        const std::vector<training::GlobalAppearanceBundle::LocalCameraMapping> conflicting_cams = {
            {.uid = 0, .camera_id = 101, .image_name = "cam0/f0.jpg"},
            {.uid = 1, .camera_id = 101, .image_name = "cam1/f0.jpg"},
        };
        auto bad = bundle->instantiate_ppisp_for_cameras(500, conflicting_cams, /*allow_missing_frames=*/false);
        EXPECT_FALSE(bad.has_value());
    }

} // namespace
