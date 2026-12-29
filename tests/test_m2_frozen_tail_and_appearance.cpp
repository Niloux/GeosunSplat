/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <gtest/gtest.h>

#include "core/camera.hpp"
#include "core/image_io.hpp"
#include "core/native_fs.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"
#include "core/scene.hpp"
#include "core/splat_data.hpp"
#include "core/splat_data_transform.hpp"
#include "core/tensor.hpp"
#include "training/components/background_sh.hpp"
#include "training/components/bilateral_grid.hpp"
#include "training/components/camera_veiling_glare.hpp"
#include "training/components/global_appearance.hpp"
#include "training/components/ppisp.hpp"
#include "training/trainer.hpp"
#include "training/kernels/densification_kernels.hpp"
#include "training/kernels/gut_regularization.cuh"
#include "training/losses/regularization.hpp"
#include "training/optimizer/adam_optimizer.hpp"
#include "training/rasterization/gsplat/Projection.h"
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

namespace geosun::splat::training {
    struct TrainerBilateralGridTestAccess {
        static geosun::splat::Status run_settlement(Trainer& trainer) {
            return trainer.run_appearance_settlement({});
        }
        static void fit_depth_anchors(Trainer& trainer, const size_t cameras_with_depth) {
            trainer.fitDepthAnchors(cameras_with_depth);
        }
        static void resolve_global_depth_bounds(Trainer& trainer) {
            trainer.resolve_global_depth_bounds();
        }
    };
} // namespace geosun::splat::training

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

    TEST(M2FrozenTailAndAppearanceTest, FrozenTailPreservesIncrementalChunkAabbAcrossStraddlingChunk) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        constexpr size_t kActive = 300; // 300 % 256 == 44 -> chunk 1 straddles [256..299] active & [300..511] tail
        constexpr size_t kFrozen = 300;
        constexpr size_t kTotal = kActive + kFrozen;
        constexpr size_t kChunks = (kTotal + 255u) / 256u; // 3 chunks

        auto active = make_synthetic_splats(kActive, 2.0f, 4.0f, 1101u, /*sb_lobes=*/0);
        auto proxy = make_synthetic_splats(kFrozen, 2.0f, 4.0f, 1202u, /*sb_lobes=*/0);

        // Start active splat #260 (straddling chunk 1) near origin with small log-scale.
        {
            auto am = active.means().cpu().contiguous();
            auto as = active.scaling_raw().cpu().contiguous();
            auto ao = active.opacity_raw().cpu().contiguous();
            am.ptr<float>()[260 * 3 + 0] = 0.0f;
            am.ptr<float>()[260 * 3 + 1] = 0.0f;
            am.ptr<float>()[260 * 3 + 2] = 3.0f;
            as.ptr<float>()[260 * 3 + 0] = -2.5f;
            as.ptr<float>()[260 * 3 + 1] = -2.5f;
            as.ptr<float>()[260 * 3 + 2] = -2.5f;
            // Splat #261 sits near the x_pos seam face so SeamScaleGuard clamps it downward.
            am.ptr<float>()[261 * 3 + 0] = 9.8f;
            am.ptr<float>()[261 * 3 + 1] = 5.0f;
            am.ptr<float>()[261 * 3 + 2] = 5.0f;
            as.ptr<float>()[261 * 3 + 0] = 0.5f;
            as.ptr<float>()[261 * 3 + 1] = 0.4f;
            as.ptr<float>()[261 * 3 + 2] = -1.0f;
            ao.ptr<float>()[260] = 0.0f;
            ao.ptr<float>()[261] = 0.0f;
            active.means().copy_from(am.cuda());
            active.scaling_raw().copy_from(as.cuda());
            active.opacity_raw().copy_from(ao.cuda());
        }

        // Place frozen tail splat #310 (proxy row 10, straddling chunk 1) far at (+40, -30, +25)
        // with log_scale = 0.2f, and tail splat #550 (proxy row 250, pure tail chunk 2) at (-12, +18, +33).
        {
            auto pm = proxy.means().cpu().contiguous();
            auto ps = proxy.scaling_raw().cpu().contiguous();
            pm.ptr<float>()[10 * 3 + 0] = 40.0f;
            pm.ptr<float>()[10 * 3 + 1] = -30.0f;
            pm.ptr<float>()[10 * 3 + 2] = 25.0f;
            ps.ptr<float>()[10 * 3 + 0] = 0.2f;
            ps.ptr<float>()[10 * 3 + 1] = -0.5f;
            ps.ptr<float>()[10 * 3 + 2] = -0.8f;

            pm.ptr<float>()[250 * 3 + 0] = -12.0f;
            pm.ptr<float>()[250 * 3 + 1] = 18.0f;
            pm.ptr<float>()[250 * 3 + 2] = 33.0f;
            ps.ptr<float>()[250 * 3 + 0] = 0.1f;
            ps.ptr<float>()[250 * 3 + 1] = -0.2f;
            ps.ptr<float>()[250 * 3 + 2] = -0.4f;
            proxy.means().copy_from(pm.cuda());
            proxy.scaling_raw().copy_from(ps.cuda());
        }

        auto model = active.clone();
        model.append_frozen_tail(proxy);
        ASSERT_TRUE(model.has_frozen_tail());
        ASSERT_EQ(model.active_trainable_count(), kActive);
        ASSERT_EQ(static_cast<size_t>(model.size()), kTotal);

        core::param::OptimizationParameters mrnf_params;
        mrnf_params.iterations = 200;
        mrnf_params.start_refine = 100;
        mrnf_params.stop_refine = 200;
        mrnf_params.refine_every = 50;
        mrnf_params.max_cap = 1024;
        mrnf_params.means_noise_weight = 50.0f;
        mrnf_params.use_error_map = false;
        mrnf_params.use_edge_map = false;
        mrnf_params.sb_lobes = 0;

        training::MRNF mrnf(model);
        mrnf.initialize(mrnf_params);
        ASSERT_TRUE(model.has_frozen_tail());
        ASSERT_EQ(static_cast<size_t>(model.size()), kTotal);

        // Configure SeamScaleGuard covering x_pos face of [0, 10]^3.
        training::kernels::SeamScaleGuardConfig guard_cfg;
        guard_cfg.enabled = true;
        guard_cfg.core_min[0] = 0.0f;
        guard_cfg.core_min[1] = 0.0f;
        guard_cfg.core_min[2] = 0.0f;
        guard_cfg.core_max[0] = 10.0f;
        guard_cfg.core_max[1] = 10.0f;
        guard_cfg.core_max[2] = 10.0f;
        guard_cfg.band_width_m = 1.0f;
        guard_cfg.max_log_scale = -1.0f;
        guard_cfg.guard_z_faces = false;
        mrnf.set_seam_scale_guard(guard_cfg);

        // Build initial chunk_aabb + chunk_max_log_scale over all total_n = 600 splats.
        auto build_caches = [&]() {
            const cudaStream_t stream = model.means().stream();
            float* const aabb = model.ensure_chunk_aabb(kTotal, stream);
            gsplat_lfs::launch_build_chunk_aabb(model.means().ptr<float>(), kTotal, aabb, stream);
            model.mark_chunk_aabb_valid(kTotal, stream);
            float* const max_s = model.ensure_chunk_max_log_scale(kTotal, stream);
            training::kernels::launch_build_chunk_max_log_scale(
                model.scaling_raw().ptr<float>(), kTotal, max_s, stream);
            model.mark_chunk_max_log_scale_valid(kTotal, stream);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        };
        build_caches();
        ASSERT_TRUE(model.has_valid_chunk_aabb(kTotal));
        ASSERT_TRUE(model.has_valid_chunk_max_log_scale(kTotal));

        // 1. Run AdamOptimizer step with large gradient pushing active splat #260 to (-50, +45, -20)
        //    and growing its scale, while preserving chunk_aabb and chunk_max_log_scale.
        auto& opt = mrnf.get_optimizer();
        const double saved_means_lr = opt.get_param_lr(training::ParamType::Means);
        const double saved_scale_lr = opt.get_param_lr(training::ParamType::Scaling);
        opt.set_param_lr(training::ParamType::Means, 50.0);
        opt.set_param_lr(training::ParamType::Scaling, 3.0);
        {
            auto mg = core::Tensor::zeros({kActive, 3}, core::Device::CPU);
            // Positive gradient => negative step in Adam => move (-50, +45, -20) by setting sign (+, -, +).
            mg.ptr<float>()[260 * 3 + 0] = 100.0f;
            mg.ptr<float>()[260 * 3 + 1] = -90.0f;
            mg.ptr<float>()[260 * 3 + 2] = 46.0f;
            opt.get_grad(training::ParamType::Means).copy_from(mg.cuda());

            auto sg = core::Tensor::zeros({kActive, 3}, core::Device::CPU);
            sg.ptr<float>()[260 * 3 + 0] = -100.0f;
            sg.ptr<float>()[260 * 3 + 1] = -50.0f;
            sg.ptr<float>()[260 * 3 + 2] = -20.0f;
            opt.get_grad(training::ParamType::Scaling).copy_from(sg.cuda());
        }
        opt.step(1);
        opt.zero_grad(1);
        opt.set_param_lr(training::ParamType::Means, saved_means_lr);
        opt.set_param_lr(training::ParamType::Scaling, saved_scale_lr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        // Verify splat #260 actually moved far in -X/+Y/-Z and grew its log-scale above tail's 0.2f.
        {
            auto mc = model.means().cpu().contiguous();
            auto sc = model.scaling_raw().cpu().contiguous();
            EXPECT_LT(mc.ptr<float>()[260 * 3 + 0], -40.0f);
            EXPECT_GT(mc.ptr<float>()[260 * 3 + 1], 40.0f);
            EXPECT_LT(mc.ptr<float>()[260 * 3 + 2], -15.0f);
            EXPECT_GT(sc.ptr<float>()[260 * 3 + 0], 0.25f);
        }

        // 2. Trigger MRNF noise injection on active splats via post_backward (vis > 0 on row 2).
        ASSERT_TRUE(model._densification_info.is_valid());
        ASSERT_GE(model._densification_info.shape()[0], 3u);
        model._densification_info.slice(0, 2, 3).fill_(1.0f);
        training::RenderOutput dummy_out{};
        mrnf.post_backward(1, dummy_out);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        // 3. Trigger MRNF::step (runs Adam step + SeamScaleGuard clamping on active splats).
        mrnf.step(2);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        // SeamScaleGuard must have clamped splat #261 down to <= -1.0f.
        {
            auto sc = model.scaling_raw().cpu().contiguous();
            EXPECT_LE(sc.ptr<float>()[261 * 3 + 0], -1.0f + 1e-5f);
            EXPECT_LE(sc.ptr<float>()[261 * 3 + 1], -1.0f + 1e-5f);
        }

        // 1. Both caches MUST remain valid (NOT invalidated under frozen_tail!).
        EXPECT_TRUE(model.has_valid_chunk_aabb(kTotal));
        EXPECT_TRUE(model.has_valid_chunk_max_log_scale(kTotal));

        // 2. Every chunk b in [0..2] must conservatively enclose ALL splats (active + frozen tail).
        auto aabb_cpu = model.chunk_aabb_tensor().cpu().contiguous();
        auto max_s_cpu = model.chunk_max_log_scale_tensor().cpu().contiguous();
        auto means_cpu = model.means().cpu().contiguous();
        auto scales_cpu = model.scaling_raw().cpu().contiguous();
        const float* aabb_p = aabb_cpu.ptr<float>();
        const float* max_s_p = max_s_cpu.ptr<float>();
        const float* m_p = means_cpu.ptr<float>();
        const float* s_p = scales_cpu.ptr<float>();

        for (size_t b = 0; b < kChunks; ++b) {
            const float* box = aabb_p + b * 8u;
            const size_t begin = b * 256u;
            const size_t end = std::min(begin + 256u, kTotal);
            for (size_t i = begin; i < end; ++i) {
                for (int d = 0; d < 3; ++d) {
                    EXPECT_LE(box[d], m_p[i * 3 + d] + 1e-5f)
                        << "chunk " << b << " min[" << d << "] misses splat " << i;
                    EXPECT_GE(box[4 + d], m_p[i * 3 + d] - 1e-5f)
                        << "chunk " << b << " max[" << d << "] misses splat " << i;
                    EXPECT_LE(s_p[i * 3 + d], max_s_p[b] + 1e-5f)
                        << "chunk " << b << " max_log_scale misses splat " << i << " axis " << d;
                }
            }
        }
    }

    TEST(M2FrozenTailAndAppearanceTest, SeamBandScaleGuardRespectsNeighborFaceMask) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        const float big = std::log(0.50f);
        const float cap = std::log(0.05f);

        const std::vector<float> means_v = {
            0.2f, 5.0f, 5.0f, // 0: x_neg
            9.8f, 5.0f, 5.0f, // 1: x_pos
            5.0f, 0.2f, 5.0f, // 2: y_neg
            5.0f, 9.8f, 5.0f, // 3: y_pos
            5.0f, 5.0f, 0.2f, // 4: z_neg
            5.0f, 5.0f, 9.8f, // 5: z_pos
        };
        const std::vector<float> init_scales_v(6u * 3u, big);
        auto means = core::Tensor::from_vector(means_v, {6, 3}, core::Device::CUDA);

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
        cfg.neighbor_face_mask = static_cast<uint8_t>(1u << 1); // ONLY x_pos

        // 1. Only x_pos face clamped; all other faces untouched.
        {
            auto scales = core::Tensor::from_vector(init_scales_v, {6, 3}, core::Device::CUDA);
            training::kernels::launch_clamp_seam_band_log_scales(
                means.ptr<float>(), scales.ptr<float>(), 6u, cfg);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            auto out = scales.cpu().contiguous();
            const float* p = out.ptr<float>();
            for (size_t i = 0; i < 6u; ++i) {
                const float expected = (i == 1u) ? cap : big;
                for (int d = 0; d < 3; ++d) {
                    EXPECT_FLOAT_EQ(p[i * 3 + d], expected) << "splat " << i << " axis " << d;
                }
            }
        }

        // 2. neighbor_face_mask = 0u clamps nothing (with or without guard_z_faces).
        {
            auto scales = core::Tensor::from_vector(init_scales_v, {6, 3}, core::Device::CUDA);
            cfg.neighbor_face_mask = 0u;
            cfg.guard_z_faces = false;
            training::kernels::launch_clamp_seam_band_log_scales(
                means.ptr<float>(), scales.ptr<float>(), 6u, cfg);
            cfg.guard_z_faces = true;
            training::kernels::launch_clamp_seam_band_log_scales(
                means.ptr<float>(), scales.ptr<float>(), 6u, cfg);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            auto out = scales.cpu().contiguous();
            const float* p = out.ptr<float>();
            for (size_t i = 0; i < 18u; ++i) {
                EXPECT_FLOAT_EQ(p[i], big);
            }
        }

        // 3. guard_z_faces = true with only z_neg bit clamps ONLY z_neg (index 4).
        {
            auto scales = core::Tensor::from_vector(init_scales_v, {6, 3}, core::Device::CUDA);
            cfg.guard_z_faces = true;
            cfg.neighbor_face_mask = static_cast<uint8_t>(1u << 4); // ONLY z_neg
            training::kernels::launch_clamp_seam_band_log_scales(
                means.ptr<float>(), scales.ptr<float>(), 6u, cfg);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            auto out = scales.cpu().contiguous();
            const float* p = out.ptr<float>();
            for (size_t i = 0; i < 6u; ++i) {
                const float expected = (i == 4u) ? cap : big;
                for (int d = 0; d < 3; ++d) {
                    EXPECT_FLOAT_EQ(p[i * 3 + d], expected) << "splat " << i << " axis " << d;
                }
            }
        }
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

    TEST(M2FrozenTailAndAppearanceTest, SphericalBetaFusedLazyAndPostStepSafeWithFrozenTail) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        constexpr size_t kActive = 32;
        constexpr size_t kFrozen = 24;
        constexpr int kSbLobes = 2;

        auto active = make_synthetic_splats(kActive, 2.0f, 5.5f, 901u, kSbLobes);
        auto proxy = make_synthetic_splats(kFrozen, 2.5f, 4.5f, 902u, /*sb_lobes=*/0);
        auto ft_model = active.clone();
        ft_model.append_frozen_tail(proxy);
        ASSERT_TRUE(ft_model.has_frozen_tail());
        ASSERT_EQ(ft_model.active_trainable_count(), kActive);
        ASSERT_EQ(ft_model.size(), kActive + kFrozen);
        ASSERT_EQ(ft_model.sb_params().shape()[0], kActive);

        const auto tail_means_before = ft_model.means().slice(0, kActive, kActive + kFrozen).clone();
        const auto tail_sh0_before = ft_model.sh0().slice(0, kActive, kActive + kFrozen).clone();
        const auto tail_scales_before = ft_model.scaling_raw().slice(0, kActive, kActive + kFrozen).clone();
        const auto tail_rots_before = ft_model.rotation_raw().slice(0, kActive, kActive + kFrozen).clone();
        const auto tail_opacs_before = ft_model.opacity_raw().slice(0, kActive, kActive + kFrozen).clone();

        training::AdamConfig opt_cfg;
        opt_cfg.lr = 1e-2f;
        training::AdamOptimizer opt(ft_model, opt_cfg);
        opt.set_sb_constraints(0, 1.0f, 0.01f, 0.01f);
        opt.allocate_gradients();

        // Prepare dense active-prefix inputs for fused SB steps across step_count > 100
        // (exercising both eager and lazy SB updates + flush_lazy_steps + launch_gut_sb_post_step).
        auto v_colors = core::Tensor::full({kActive, 3}, 0.05f, core::Device::CUDA);
        auto dirs = core::Tensor::zeros({kActive, 3}, core::Device::CUDA);
        dirs.slice(1, 2, 3).fill_(1.0f);
        auto v_means = core::Tensor::zeros({kActive, 3}, core::Device::CUDA);
        auto blend_peak = core::Tensor::full({kActive}, 0.5f, core::Device::CUDA);

        const auto sb_before = ft_model.sb_params().to(core::DataType::Float32).clone();
        for (int iter = 1; iter <= 105; ++iter) {
            if (iter == 104) {
                blend_peak.zero_(); // leave warp lazy on step 104-105
            }
            const bool fused_ok = opt.step_gut_fused_sb(
                iter,
                v_colors.ptr<float>(),
                dirs.ptr<float>(),
                v_means.ptr<float>(),
                3,
                blend_peak.ptr<float>(),
                nullptr);
            ASSERT_TRUE(fused_ok) << "step_gut_fused_sb failed at iter " << iter;
        }
        opt.step(106); // exercises launch_gut_sb_post_step with sb_color_reg / sb_chroma_reg
        opt.flush_lazy_steps();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto sb_after = ft_model.sb_params().to(core::DataType::Float32);
        EXPECT_GT(max_abs_diff(sb_before, sb_after), 1e-4f);
        EXPECT_EQ(ft_model.sb_params().shape()[0], kActive);
        EXPECT_EQ(max_abs_diff(tail_means_before, ft_model.means().slice(0, kActive, kActive + kFrozen)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_sh0_before, ft_model.sh0().slice(0, kActive, kActive + kFrozen)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_scales_before, ft_model.scaling_raw().slice(0, kActive, kActive + kFrozen)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_rots_before, ft_model.rotation_raw().slice(0, kActive, kActive + kFrozen)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_opacs_before, ft_model.opacity_raw().slice(0, kActive, kActive + kFrozen)), 0.0f);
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

    TEST(M2FrozenTailAndAppearanceTest, FrozenBilateralGridAndGlareContract) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        constexpr int kN = 3, kL = 4, kH = 4, kW = 4;
        constexpr int kImgH = 32, kImgW = 32;

        std::mt19937 rng(707u);
        std::uniform_real_distribution<float> gdist(-0.4f, 0.4f);
        std::uniform_real_distribution<float> pdist(0.05f, 0.9f);

        const size_t grid_elems = static_cast<size_t>(kN) * 9u * kL * kH * kW;
        std::vector<float> grid_v(grid_elems);
        for (float& v : grid_v) v = gdist(rng);
        auto grids_cpu = core::Tensor::from_vector(
            grid_v, {static_cast<size_t>(kN), 9u, static_cast<size_t>(kL), static_cast<size_t>(kH), static_cast<size_t>(kW)},
            core::Device::CPU);
        auto gates_cpu = core::Tensor::from_vector({0.15f, 0.85f, 0.50f, 0.95f, 0.05f}, {5u}, core::Device::CPU);

        // Reference trainable grid with identical weights & gates.
        training::BilateralGrid::Config cfg;
        cfg.charbonnier_tv = true;
        training::BilateralGrid trainable(kN, kW, kH, kL, 100, cfg);
        trainable.grids().copy_from(grids_cpu);
        trainable.enable_frame_modulation(5);
        // Copy exact gates into trainable via CUDA upload through apply_to parity check without modulation first,
        // and verify frozen modulation gates directly.
        auto frozen = training::BilateralGrid::create_frozen(
            grids_cpu, training::BilateralGridParameterization::ExposureChroma, gates_cpu);
        ASSERT_NE(frozen, nullptr);
        EXPECT_TRUE(frozen->is_frozen());
        EXPECT_FALSE(std::as_const(*frozen).grad_slice().is_valid());
        EXPECT_EQ(frozen->num_images(), kN);
        EXPECT_EQ(frozen->num_modulation_frames(), 5);
        EXPECT_LT(max_abs_diff(frozen->frame_gates_cpu(), gates_cpu), 1e-6f);

        std::vector<float> img_v(3u * kImgH * kImgW);
        std::vector<float> guide_v(static_cast<size_t>(kImgH * kImgW));
        for (float& v : img_v) v = pdist(rng);
        for (float& v : guide_v) v = pdist(rng);
        auto rgb = core::Tensor::from_vector(img_v, {3u, static_cast<size_t>(kImgH), static_cast<size_t>(kImgW)}, core::Device::CUDA);
        auto guide = core::Tensor::from_vector(guide_v, {static_cast<size_t>(kImgH), static_cast<size_t>(kImgW)}, core::Device::CUDA);

        // Unmodulated forward parity vs trainable.
        core::Tensor ref_out, frz_out;
        trainable.apply_to(rgb, ref_out, 1, guide, -1);
        frozen->apply_to(rgb, frz_out, 1, guide, -1);
        EXPECT_LT(max_abs_diff(ref_out, frz_out), 1e-6f);

        // Modulated forward (gate != 1.0) differs from unmodulated and succeeds without touching optimizer state.
        core::Tensor frz_mod_out;
        frozen->apply_to(rgb, frz_mod_out, 1, guide, 0);
        EXPECT_GT(max_abs_diff(frz_out, frz_mod_out), 1e-3f);

        // zero_grad is a safe no-op on frozen grid; mutating calls must throw std::logic_error.
        EXPECT_NO_THROW(frozen->zero_grad());
        auto dummy_grad = core::Tensor::full({3u, static_cast<size_t>(kImgH), static_cast<size_t>(kImgW)}, 0.1f, core::Device::CUDA);
        auto dummy_aux = dummy_grad.clone();
        EXPECT_THROW(frozen->step_image(0, 0.01f), std::logic_error);
        EXPECT_THROW(frozen->optimizer_step(0), std::logic_error);
        EXPECT_THROW(frozen->scheduler_step(), std::logic_error);
        EXPECT_THROW(frozen->tv_backward(0.01f, 0), std::logic_error);
        EXPECT_THROW((void)frozen->tv_loss_gpu(), std::logic_error);
        EXPECT_THROW((void)frozen->tv_loss_gpu(0), std::logic_error);
        EXPECT_THROW(frozen->project_image(0), std::logic_error);
        EXPECT_THROW(frozen->project_image_zero_dc(0), std::logic_error);
        EXPECT_THROW(frozen->project_mean(false), std::logic_error);
        EXPECT_THROW(frozen->anchor_mid_depth_gauge(0), std::logic_error);
        EXPECT_THROW(frozen->step_frame_gate(0), std::logic_error);
        EXPECT_THROW(frozen->reset_frame_modulation(), std::logic_error);
        EXPECT_THROW(frozen->enable_frame_modulation(2), std::logic_error);
        EXPECT_THROW(frozen->backward_in_place(rgb, dummy_grad, 0, guide), std::logic_error);
        EXPECT_THROW(frozen->backward_dual_in_place(rgb, dummy_grad, dummy_aux, 0, guide), std::logic_error);
        EXPECT_THROW(frozen->initialize_image_exposure_from_luminance(0, rgb, rgb, guide), std::logic_error);
        EXPECT_THROW((void)frozen->grids(), std::logic_error);
        EXPECT_THROW((void)frozen->grad_slice(), std::logic_error);

        // Frozen CameraVeilingGlare contract.
        std::vector<float> glare_v(2u * 3u * 8u * 8u);
        for (float& v : glare_v) v = std::abs(gdist(rng)) * 0.2f;
        auto glare_cpu = core::Tensor::from_vector(glare_v, {2u, 3u, 8u, 8u}, core::Device::CPU);
        auto frz_glare = training::CameraVeilingGlare::create_frozen(glare_cpu);
        ASSERT_NE(frz_glare, nullptr);
        EXPECT_TRUE(frz_glare->is_frozen());
        EXPECT_FALSE(std::as_const(*frz_glare).grad().is_valid());
        EXPECT_THROW((void)frz_glare->grad(), std::logic_error);
        EXPECT_NO_THROW(frz_glare->zero_grad());
        core::Tensor glare_out;
        EXPECT_NO_THROW(frz_glare->apply_to(rgb, glare_out, 1));
        EXPECT_GT(max_abs_diff(rgb, glare_out), 1e-4f);
        EXPECT_THROW(frz_glare->backward(dummy_grad, 0), std::logic_error);
        EXPECT_THROW((void)frz_glare->step_camera(0), std::logic_error);
        EXPECT_THROW(frz_glare->reset(), std::logic_error);
        training::CameraVeilingGlare trainable_glare(2, 10);
        EXPECT_THROW(frz_glare->adopt_checkpoint_state(trainable_glare), std::logic_error);
        EXPECT_THROW(trainable_glare.adopt_checkpoint_state(*frz_glare), std::logic_error);
    }

    TEST(M2FrozenTailAndAppearanceTest, FrozenPairBackwardRgbOnlyParityAllFourModes) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        constexpr int kL = 4, kH = 4, kW = 4;
        constexpr int kImgH = 36, kImgW = 44;

        std::mt19937 rng(808u);
        std::uniform_real_distribution<float> gdist(-0.35f, 0.35f);
        std::uniform_real_distribution<float> pdist(0.05f, 0.90f);
        std::uniform_real_distribution<float> graddist(-0.5f, 0.5f);

        const size_t slice_elems = 9u * kL * kH * kW;
        std::vector<float> g1_v(slice_elems), g2_v(slice_elems);
        for (float& v : g1_v) v = gdist(rng);
        for (float& v : g2_v) v = gdist(rng);
        auto g1_cpu = core::Tensor::from_vector(g1_v, {1u, 9u, static_cast<size_t>(kL), static_cast<size_t>(kH), static_cast<size_t>(kW)}, core::Device::CPU);
        auto g2_cpu = core::Tensor::from_vector(g2_v, {1u, 9u, static_cast<size_t>(kL), static_cast<size_t>(kH), static_cast<size_t>(kW)}, core::Device::CPU);
        auto gate_cpu = core::Tensor::from_vector({0.5f}, {1u}, core::Device::CPU);

        training::BilateralGrid::Config cfg;
        cfg.charbonnier_tv = true;
        training::BilateralGrid train1(1, kW, kH, kL, 100, cfg);
        training::BilateralGrid train2(1, kW, kH, kL, 100, cfg);
        train1.grids().copy_from(g1_cpu);
        train2.grids().copy_from(g2_cpu);
        train1.enable_frame_modulation(1); // default gate = 0.5f

        auto frz1 = training::BilateralGrid::create_frozen(g1_cpu, training::BilateralGridParameterization::ExposureChroma, gate_cpu);
        auto frz2 = training::BilateralGrid::create_frozen(g2_cpu, training::BilateralGridParameterization::ExposureChroma);

        std::vector<float> rgb_v(3u * kImgH * kImgW), bg_v(3u * kImgH * kImgW);
        std::vector<float> g1m_v(static_cast<size_t>(kImgH * kImgW)), g2m_v(static_cast<size_t>(kImgH * kImgW));
        std::vector<float> main_v(3u * kImgH * kImgW), aux_v(3u * kImgH * kImgW);
        std::vector<float> obs_v(static_cast<size_t>(kImgH * kImgW)), alpha_v(static_cast<size_t>(kImgH * kImgW));
        for (float& v : rgb_v) v = pdist(rng);
        for (float& v : bg_v) v = pdist(rng);
        for (float& v : g1m_v) v = pdist(rng);
        for (float& v : g2m_v) v = pdist(rng);
        for (float& v : main_v) v = graddist(rng);
        for (float& v : aux_v) v = graddist(rng);
        for (float& v : obs_v) v = pdist(rng);
        for (float& v : alpha_v) v = graddist(rng);

        const core::TensorShape img_shape{3u, static_cast<size_t>(kImgH), static_cast<size_t>(kImgW)};
        const core::TensorShape hw_shape{static_cast<size_t>(kImgH), static_cast<size_t>(kImgW)};
        auto rgb = core::Tensor::from_vector(rgb_v, img_shape, core::Device::CUDA);
        auto bg = core::Tensor::from_vector(bg_v, img_shape, core::Device::CUDA);
        auto guide1 = core::Tensor::from_vector(g1m_v, hw_shape, core::Device::CUDA);
        auto guide2 = core::Tensor::from_vector(g2m_v, hw_shape, core::Device::CUDA);
        auto obs = core::Tensor::from_vector(obs_v, hw_shape, core::Device::CUDA);

        for (const bool dual : {false, true}) {
            for (const bool bg_sep : {false, true}) {
                auto ref_grad = core::Tensor::from_vector(main_v, img_shape, core::Device::CUDA);
                auto frz_grad = ref_grad.clone();
                auto aux = dual ? core::Tensor::from_vector(aux_v, img_shape, core::Device::CUDA) : core::Tensor{};
                auto ref_ga = bg_sep ? core::Tensor::from_vector(alpha_v, hw_shape, core::Device::CUDA) : core::Tensor{};
                auto frz_ga = bg_sep ? ref_ga.clone() : core::Tensor{};

                train1.zero_grad();
                train2.zero_grad();
                training::BilateralGrid::backward_pair_in_place(
                    train1, 0, guide1,
                    train2, 0, guide2,
                    rgb, ref_grad, aux, 0,
                    bg_sep ? bg : core::Tensor{},
                    bg_sep ? obs : core::Tensor{},
                    bg_sep ? &ref_ga : nullptr,
                    bg_sep);

                training::BilateralGrid::backward_pair_rgb_only_in_place(
                    *frz1, 0, guide1,
                    *frz2, 0, guide2,
                    rgb, frz_grad, aux, 0,
                    bg_sep ? bg : core::Tensor{},
                    bg_sep ? obs : core::Tensor{},
                    bg_sep ? &frz_ga : nullptr,
                    bg_sep);

                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                EXPECT_LT(max_abs_diff(ref_grad, frz_grad), 1e-5f)
                    << "grad_rgb mismatch for dual=" << dual << " bg_sep=" << bg_sep;
                if (bg_sep) {
                    EXPECT_LT(max_abs_diff(ref_ga, frz_ga), 1e-5f)
                        << "grad_alpha mismatch for dual=" << dual << " bg_sep=" << bg_sep;
                }
            }
        }
    }

    TEST(M2FrozenTailAndAppearanceTest, GlobalAppearanceBundleV2FullFiveComponentsStreamingSubsetAndErrors) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        ScopedTempDir tmp("gsb_v2_full");

        // Build Stage-1 5-component appearance stack across 6 frames & 2 physical cameras.
        const std::vector<training::GlobalAppearanceBundle::LocalCameraMapping> s1_cams = {
            {.uid = 0, .camera_id = 1, .image_name = "L/f0.jpg"},
            {.uid = 1, .camera_id = 1, .image_name = "L/f1.jpg"},
            {.uid = 2, .camera_id = 1, .image_name = "L/f2.jpg"},
            {.uid = 3, .camera_id = 2, .image_name = "R/f0.jpg"},
            {.uid = 4, .camera_id = 2, .image_name = "R/f1.jpg"},
            {.uid = 5, .camera_id = 2, .image_name = "R/f2.jpg"},
        };

        training::PPISP s1_ppisp(1000, training::PPISPConfig{});
        for (const auto& c : s1_cams) s1_ppisp.register_frame(c.uid, c.camera_id);
        s1_ppisp.finalize();
        s1_ppisp.exposure_params().copy_from(
            core::Tensor::from_vector({-0.5f, 0.2f, -0.1f, 0.4f, -0.3f, 0.15f}, {6u}, core::Device::CUDA));

        training::BackgroundSH s1_sky;
        std::vector<float> sky_v(static_cast<size_t>(s1_sky.num_coeffs()) * 3u, 0.25f);
        s1_sky.set_coefficient_values(sky_v);

        constexpr int kW = 4, kH = 4, kL = 4;
        std::mt19937 rng(909u);
        std::uniform_real_distribution<float> gdist(-1.5f, 1.5f);

        training::BilateralGrid::Config bcfg;
        bcfg.charbonnier_tv = false; // exercise non-zero shared_offset_ folding!
        training::BilateralGrid s1_bilat(6, kW, kH, kL, 100, bcfg);
        std::vector<float> bilat_v(6u * 9u * kL * kH * kW);
        for (float& v : bilat_v) v = gdist(rng);
        s1_bilat.grids().copy_from(
            core::Tensor::from_vector(bilat_v, {6u, 9u, static_cast<size_t>(kL), static_cast<size_t>(kH), static_cast<size_t>(kW)}, core::Device::CPU));
        s1_bilat.project_mean(/*per_image=*/false); // populates non-zero shared_offset_

        training::BilateralGrid::Config clcfg;
        clcfg.charbonnier_tv = true;
        training::BilateralGrid s1_cam_light(2, kW, kH, kL, 100, clcfg);
        std::vector<float> cl_v(2u * 9u * kL * kH * kW);
        for (float& v : cl_v) v = gdist(rng) * 0.5f;
        s1_cam_light.grids().copy_from(
            core::Tensor::from_vector(cl_v, {2u, 9u, static_cast<size_t>(kL), static_cast<size_t>(kH), static_cast<size_t>(kW)}, core::Device::CPU));
        s1_cam_light.enable_frame_modulation(6);
        const std::unordered_map<int, int> s1_slot_map = {{1, 0}, {2, 1}};
        const training::GlobalDepthBounds s1_bounds{.log_lo = std::log(0.25f), .log_hi = std::log(18.5f), .max_d = 18.5f};

        training::CameraVeilingGlare s1_glare(2, 100);
        const size_t glare_elems = 2u * 3u * static_cast<size_t>(s1_glare.height()) * static_cast<size_t>(s1_glare.width());
        std::vector<float> glare_v(glare_elems);
        for (float& v : glare_v) v = std::abs(gdist(rng)) * 0.1f;
        s1_glare.grid().copy_from(
            core::Tensor::from_vector(glare_v, {2u, 3u, static_cast<size_t>(s1_glare.height()), static_cast<size_t>(s1_glare.width())}, core::Device::CUDA));

        const fs::path gsb_path = tmp.path() / "full_v2.gsb";
        auto saved = training::GlobalAppearanceBundle::capture_and_save_atomic(
            gsb_path, &s1_ppisp, s1_cams, &s1_sky, &s1_bilat, &s1_cam_light, s1_slot_map, s1_bounds, &s1_glare);
        ASSERT_TRUE(saved.has_value()) << saved.error();

        // Stream-load a 2-camera subset with sparse UIDs {4001, 7500}, renumbered camera_ids {10, 20}, and backslash path.
        const std::vector<training::GlobalAppearanceBundle::LocalCameraMapping> s2_cams = {
            {.uid = 4001, .camera_id = 20, .image_name = "R\\f1.jpg"}, // Stage-1 uid 4, cam_id 2 (slot 1)
            {.uid = 7500, .camera_id = 10, .image_name = "L/f2.jpg"},  // Stage-1 uid 2, cam_id 1 (slot 0)
        };
        auto loaded = training::GlobalAppearanceBundle::load_frozen_for_cameras(
            gsb_path, s2_cams, 500, /*require_ppisp=*/true, /*require_bilateral=*/true, /*require_skybox=*/true);
        ASSERT_TRUE(loaded.has_value()) << loaded.error();
        ASSERT_NE(loaded->ppisp, nullptr);
        ASSERT_NE(loaded->background_sh, nullptr);
        ASSERT_NE(loaded->bilateral_grid, nullptr);
        ASSERT_NE(loaded->camera_light_grid, nullptr);
        ASSERT_NE(loaded->camera_veiling_glare, nullptr);
        ASSERT_TRUE(loaded->global_depth_bounds.has_value());

        EXPECT_TRUE(loaded->bilateral_grid->is_frozen());
        EXPECT_EQ(loaded->bilateral_grid->num_images(), 2); // compact [|C_b|], NOT 7501!
        EXPECT_EQ(loaded->frame_uid_to_compact_slot.at(4001), 0);
        EXPECT_EQ(loaded->frame_uid_to_compact_slot.at(7500), 1);

        EXPECT_FLOAT_EQ(loaded->global_depth_bounds->log_lo, s1_bounds.log_lo);
        EXPECT_FLOAT_EQ(loaded->global_depth_bounds->log_hi, s1_bounds.log_hi);
        EXPECT_FLOAT_EQ(loaded->global_depth_bounds->max_d, s1_bounds.max_d);

        // Verify folded FP16 BilateralGrid slice precision (< 2e-3) and forward parity.
        const auto s1_off_cpu = s1_bilat.shared_offset().cpu().contiguous();
        const float* off_p = s1_off_cpu.ptr<float>();
        const auto s1_g_cpu = std::as_const(s1_bilat).grids().cpu().contiguous();
        const auto s2_g_cpu = std::as_const(*loaded->bilateral_grid).grids().cpu().contiguous();
        const size_t spatial = static_cast<size_t>(kL * kH * kW);
        const size_t slice_elems = 9u * spatial;
        const std::pair<int, int> s2_to_s1_slot[2] = {{0, 4}, {1, 2}};
        for (const auto& [s2_slot, s1_uid] : s2_to_s1_slot) {
            float max_err = 0.0f;
            for (int c = 0; c < 9; ++c) {
                for (size_t k = 0; k < spatial; ++k) {
                    const float ref = s1_g_cpu.ptr<float>()[static_cast<size_t>(s1_uid) * slice_elems + c * spatial + k] + off_p[c];
                    const float got = s2_g_cpu.ptr<float>()[static_cast<size_t>(s2_slot) * slice_elems + c * spatial + k];
                    max_err = std::max(max_err, std::abs(ref - got));
                }
            }
            EXPECT_LT(max_err, 2e-3f);
        }

        // Verify CameraLightGrid & CameraVeilingGlare remapped physical camera slices match Stage-1 exactly.
        const int slot_cam10 = loaded->camera_light_slot_map.at(10); // Stage-1 cam_id 1 -> slot 0
        const int slot_cam20 = loaded->camera_light_slot_map.at(20); // Stage-1 cam_id 2 -> slot 1
        EXPECT_LT(max_abs_diff(
                      std::as_const(s1_cam_light).grids().slice(0, 0, 1),
                      std::as_const(*loaded->camera_light_grid).grids().slice(0, slot_cam10, slot_cam10 + 1)),
                  1e-6f);
        EXPECT_LT(max_abs_diff(
                      std::as_const(s1_cam_light).grids().slice(0, 1, 2),
                      std::as_const(*loaded->camera_light_grid).grids().slice(0, slot_cam20, slot_cam20 + 1)),
                  1e-6f);
        EXPECT_LT(max_abs_diff(
                      s1_glare.grid().slice(0, 0, 1),
                      loaded->camera_veiling_glare->grid().slice(0, slot_cam10, slot_cam10 + 1)),
                  1e-6f);
        EXPECT_LT(max_abs_diff(
                      s1_glare.grid().slice(0, 1, 2),
                      loaded->camera_veiling_glare->grid().slice(0, slot_cam20, slot_cam20 + 1)),
                  1e-6f);
        EXPECT_EQ(loaded->camera_light_grid->num_modulation_frames(), 2);

        // Verify O(1)-RAM skybox-only loader matches Stage-1 BackgroundSH.
        auto sky_only = training::GlobalAppearanceBundle::load_background_sh_only(gsb_path);
        ASSERT_TRUE(sky_only.has_value()) << sky_only.error();
        ASSERT_NE(*sky_only, nullptr);
        EXPECT_LT(max_abs_diff(s1_sky.values(), (*sky_only)->values()), 1e-6f);

        // Error path 1: inconsistent local camera_id mapping fails loudly.
        const std::vector<training::GlobalAppearanceBundle::LocalCameraMapping> bad_cams = {
            {.uid = 0, .camera_id = 99, .image_name = "L/f0.jpg"},
            {.uid = 1, .camera_id = 99, .image_name = "R/f0.jpg"},
        };
        EXPECT_FALSE(training::GlobalAppearanceBundle::load_frozen_for_cameras(
            gsb_path, bad_cams, 500, true, true, true).has_value());

        // Error path 1b: empty local_cameras with require_bilateral=true fails loudly.
        EXPECT_FALSE(training::GlobalAppearanceBundle::load_frozen_for_cameras(
            gsb_path, {}, 500, false, /*require_bilateral=*/true, false).has_value());

        // Error path 1c: allow_missing_frames=true cannot silently bind an unresolved physical camera_id
        // via identity fallback when PPISP is present.
        const std::vector<training::GlobalAppearanceBundle::LocalCameraMapping> unresolved_cam_id = {
            {.uid = 0, .camera_id = 10, .image_name = "L/f0.jpg"},
            {.uid = 1, .camera_id = 1, .image_name = "MISSING/f99.jpg"},
        };
        EXPECT_FALSE(training::GlobalAppearanceBundle::load_frozen_for_cameras(
            gsb_path, unresolved_cam_id, 500, true, true, false, /*allow_missing_frames=*/true).has_value());

        // Error path 1d: capture_and_save_atomic fails loudly on unregistered PPISP frame or missing slot map.
        std::vector<training::GlobalAppearanceBundle::LocalCameraMapping> extra_unregistered = s1_cams;
        extra_unregistered.push_back({.uid = 999, .camera_id = 1, .image_name = "L/extra.jpg"});
        EXPECT_FALSE(training::GlobalAppearanceBundle::capture_and_save_atomic(
            tmp.path() / "unreg.gsb", &s1_ppisp, extra_unregistered, &s1_sky).has_value());
        const std::unordered_map<int, int> incomplete_slots = {{1, 0}}; // missing camera_id 2
        EXPECT_FALSE(training::GlobalAppearanceBundle::capture_and_save_atomic(
            tmp.path() / "bad_slots.gsb", &s1_ppisp, s1_cams, &s1_sky, &s1_bilat,
            &s1_cam_light, incomplete_slots, s1_bounds, &s1_glare).has_value());

        // Error path 2: PPISP-only v2 bundle rejected when require_bilateral=true, accepted when false.
        const fs::path ppisp_only_path = tmp.path() / "ppisp_only_v2.gsb";
        ASSERT_TRUE(training::GlobalAppearanceBundle::capture_and_save_atomic(
            ppisp_only_path, &s1_ppisp, s1_cams, &s1_sky, nullptr).has_value());
        EXPECT_FALSE(training::GlobalAppearanceBundle::load_frozen_for_cameras(
            ppisp_only_path, s2_cams, 500, true, /*require_bilateral=*/true, true).has_value());
        auto ok_ppisp_only = training::GlobalAppearanceBundle::load_frozen_for_cameras(
            ppisp_only_path, s2_cams, 500, true, /*require_bilateral=*/false, true);
        ASSERT_TRUE(ok_ppisp_only.has_value()) << ok_ppisp_only.error();
        EXPECT_NE(ok_ppisp_only->ppisp, nullptr);
        EXPECT_EQ(ok_ppisp_only->bilateral_grid, nullptr);

        // Error path 3: legacy v1 magic rejected loudly.
        const fs::path v1_path = tmp.path() / "legacy_v1.gsb";
        {
            std::ofstream out(core::native_fs::native_path(v1_path), std::ios::binary | std::ios::trunc);
            const char v1_hdr[32] = "GSAP0001\x01\x00\x00\x00\x00\x00\x00\x00";
            out.write(v1_hdr, sizeof(v1_hdr));
        }
        EXPECT_FALSE(training::GlobalAppearanceBundle::load(v1_path).has_value());
        EXPECT_FALSE(training::GlobalAppearanceBundle::load_frozen_for_cameras(
            v1_path, s2_cams, 500, true, true, false).has_value());

        // Error path 4: flipped payload byte inside PPISP section fails FNV-1a checksum BEFORE PPISP::deserialize.
        const fs::path corrupt_ppisp_path = tmp.path() / "corrupt_ppisp.gsb";
        std::error_code copy_ec;
        core::native_fs::copy_file(gsb_path, corrupt_ppisp_path, fs::copy_options::overwrite_existing, copy_ec);
        ASSERT_FALSE(copy_ec);
        {
            std::fstream fs_corrupt(core::native_fs::native_path(corrupt_ppisp_path),
                                    std::ios::in | std::ios::out | std::ios::binary);
            ASSERT_TRUE(fs_corrupt.good());
            // Flip a byte inside the PPISP serialized payload (after header + frame-name table).
            fs_corrupt.seekg(120, std::ios::beg);
            char b = 0;
            fs_corrupt.read(&b, 1);
            b ^= 0x5A;
            fs_corrupt.seekp(120, std::ios::beg);
            fs_corrupt.write(&b, 1);
        }
        auto corrupt_ppisp_res = training::GlobalAppearanceBundle::load_frozen_for_cameras(
            corrupt_ppisp_path, s2_cams, 500, true, true, true);
        ASSERT_FALSE(corrupt_ppisp_res.has_value());
        EXPECT_NE(corrupt_ppisp_res.error().find("checksum"), std::string::npos) << corrupt_ppisp_res.error();
        EXPECT_FALSE(training::GlobalAppearanceBundle::load_background_sh_only(corrupt_ppisp_path).has_value());

        // Error path 4b: corrupted/adversarial oversized counts in tiny truncated files return clean errors
        // without triggering std::bad_alloc.
        auto write_le32 = [](std::vector<uint8_t>& buf, const uint32_t v) {
            buf.push_back(static_cast<uint8_t>(v & 0xFFu));
            buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
            buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
            buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
        };
        auto write_le64 = [&](std::vector<uint8_t>& buf, const uint64_t v) {
            write_le32(buf, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
            write_le32(buf, static_cast<uint32_t>(v >> 32));
        };
        {
            // Tiny file claiming 10,000,000 BilateralGrid frames of 4096x4096x14x9.
            std::vector<uint8_t> raw = {'G', 'S', 'A', 'P', '0', '0', '0', '2'};
            write_le32(raw, training::GlobalAppearanceBundle::kVersion);
            write_le32(raw, training::GlobalAppearanceBundle::kFlagHasBilateralGrid);
            write_le64(raw, 0u);
            write_le32(raw, 4096u);
            write_le32(raw, 4096u);
            write_le32(raw, 14u);
            write_le32(raw, 9u);
            write_le32(raw, 10'000'000u);
            write_le64(raw, 0u); // dummy footer
            const fs::path dos_path = tmp.path() / "oversized_bilat.gsb";
            std::ofstream out(core::native_fs::native_path(dos_path), std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
            out.close();
            EXPECT_FALSE(training::GlobalAppearanceBundle::load(dos_path).has_value());
            EXPECT_FALSE(training::GlobalAppearanceBundle::load_frozen_for_cameras(
                dos_path, s2_cams, 500, false, true, false).has_value());
        }
        {
            // Tiny file claiming 10,000,000 PPISP frame names.
            std::vector<uint8_t> raw = {'G', 'S', 'A', 'P', '0', '0', '0', '2'};
            write_le32(raw, training::GlobalAppearanceBundle::kVersion);
            write_le32(raw, training::GlobalAppearanceBundle::kFlagHasPpisp);
            write_le64(raw, 0u);
            write_le32(raw, 10'000'000u);
            write_le64(raw, 0u);
            const fs::path dos_path = tmp.path() / "oversized_ppisp.gsb";
            std::ofstream out(core::native_fs::native_path(dos_path), std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
            out.close();
            EXPECT_FALSE(training::GlobalAppearanceBundle::load(dos_path).has_value());
            EXPECT_FALSE(training::GlobalAppearanceBundle::load_frozen_for_cameras(
                dos_path, s2_cams, 500, true, false, false).has_value());
        }
        {
            // Tiny file claiming 65,536 CameraVeilingGlare cameras of 4096x4096.
            std::vector<uint8_t> raw = {'G', 'S', 'A', 'P', '0', '0', '0', '2'};
            write_le32(raw, training::GlobalAppearanceBundle::kVersion);
            write_le32(raw, training::GlobalAppearanceBundle::kFlagHasCameraVeilingGlare);
            write_le64(raw, 0u);
            write_le32(raw, 4096u);
            write_le32(raw, 4096u);
            write_le32(raw, 65'536u);
            write_le64(raw, 0u);
            const fs::path dos_path = tmp.path() / "oversized_glare.gsb";
            std::ofstream out(core::native_fs::native_path(dos_path), std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
            out.close();
            EXPECT_FALSE(training::GlobalAppearanceBundle::load(dos_path).has_value());
            EXPECT_FALSE(training::GlobalAppearanceBundle::load_frozen_for_cameras(
                dos_path, s2_cams, 500, false, false, false).has_value());
        }

        // Error path 5: non-finite bilateral grid element fails on save.
        s1_bilat.grids().ptr<float>()[0] = std::numeric_limits<float>::quiet_NaN();
        EXPECT_FALSE(training::GlobalAppearanceBundle::capture_and_save_atomic(
            tmp.path() / "nan.gsb", &s1_ppisp, s1_cams, &s1_sky, &s1_bilat).has_value());
    }

    TEST(M2FrozenTailAndAppearanceTest, TrainerStage1SettlementAndStage2FrozenFullStackE2E) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        ScopedTempDir tmp("trainer_frozen_app_e2e");
        const fs::path img_dir = tmp.path() / "images";
        std::error_code ec;
        core::native_fs::create_directories(img_dir, ec);

        constexpr int kW = 32, kH = 32;
        constexpr int kNumViews = 8; // 2 physical cameras * 4 frames -> enables CameraLightGrid + CameraVeilingGlare!
        std::vector<fs::path> img_paths;
        for (int v = 0; v < kNumViews; ++v) {
            std::vector<uint8_t> pix(static_cast<size_t>(kW * kH * 3));
            const float gain = (v % 2 == 0) ? 0.55f : 1.15f;
            for (int y = 0; y < kH; ++y) {
                for (int x = 0; x < kW; ++x) {
                    const size_t idx = static_cast<size_t>((y * kW + x) * 3);
                    pix[idx + 0] = static_cast<uint8_t>(std::clamp(static_cast<int>((50 + x * 4 + v * 11) * gain), 5, 250));
                    pix[idx + 1] = static_cast<uint8_t>(std::clamp(static_cast<int>((60 + y * 4 + v * 7) * gain), 5, 250));
                    pix[idx + 2] = static_cast<uint8_t>(std::clamp(static_cast<int>((40 + (x + y) * 2) * gain), 5, 250));
                }
            }
            const fs::path p = img_dir / std::format("v{:02d}.png", v);
            ASSERT_TRUE(core::save_png(p, pix.data(), kW, kH, 3, 8, 1));
            img_paths.push_back(p);
        }

        auto make_view_cam = [&](const int uid, const int cam_id, const int v_idx) {
            auto R = core::Tensor::eye(3, core::Device::CPU);
            auto T = core::Tensor::from_vector({0.05f * static_cast<float>(v_idx - 4), 0.0f, 0.0f}, {3u}, core::Device::CPU);
            return std::make_shared<core::Camera>(
                R, T, 32.0f, 32.0f, 16.0f, 16.0f,
                core::Tensor{}, core::Tensor{},
                core::CameraModelType::PINHOLE,
                std::format("cam{}/v{:02d}.png", v_idx / 4, v_idx),
                img_paths[static_cast<size_t>(v_idx)],
                fs::path{},
                kW, kH, uid, cam_id);
        };

        auto make_base_params = [&](const fs::path& out_dir, const int iters, const int grid_start) {
            core::param::TrainingParameters params;
            params.dataset.data_path = tmp.path();
            params.dataset.output_path = out_dir;
            params.dataset.resize_factor = 1;
            params.dataset.max_width = kW;
            params.optimization.headless = true;
            params.optimization.enable_eval = false;
            params.optimization.iterations = iters;
            params.optimization.max_cap = 256;
            params.optimization.start_refine = iters + 100;
            params.optimization.stop_refine = iters + 100;
            params.optimization.use_exposure_correction = true;
            params.optimization.exposure_correction_grid_start_iter = grid_start;
            params.optimization.bilateral_grid_X = 4;
            params.optimization.bilateral_grid_Y = 4;
            params.optimization.bilateral_grid_W = 4;
            params.optimization.bg_mode = core::param::BackgroundMode::Skybox;
            params.optimization.use_depth_loss = false;
            params.optimization.use_normal_loss = false;
            params.optimization.calibration_correction = true;
            params.optimization.sb_lobes = 0;
            params.cropbox = std::array<float, 6>{-10.0f, -10.0f, -10.0f, 10.0f, 10.0f, 10.0f};
            return params;
        };

        // 1. Stage-1 with 4 main iterations (min_visits=0 first so some frames have >=1 visit and others have 0),
        //    then verify strict shared-parameter invariance during appearance settlement (Review Focus #3).
        core::Scene s1_scene;
        std::vector<std::shared_ptr<core::Camera>> s1_cams;
        for (int v = 0; v < kNumViews; ++v) {
            s1_cams.push_back(make_view_cam(v, (v < 4) ? 1 : 2, v));
        }
        s1_scene.setCameras(std::move(s1_cams));
        s1_scene.setTrainingModel(std::make_unique<core::SplatData>(make_synthetic_splats(64, 2.0f, 4.0f, 111u, 0)));

        const auto s1_params = make_base_params(tmp.path() / "s1_out", /*iters=*/4, /*grid_start=*/1);
        training::Trainer s1_trainer(s1_scene);
        s1_trainer.set_write_training_config_on_start(false);
        s1_trainer.set_write_eval_summary_on_eval(false);
        s1_trainer.set_write_eval_report_on_finish(false);
        s1_trainer.set_appearance_settlement_min_visits(0);
        ASSERT_TRUE(s1_trainer.initialize(s1_params).has_value());
        ASSERT_NE(s1_trainer.getBilateralGrid(), nullptr);
        ASSERT_NE(s1_trainer.getCameraLightGrid(), nullptr);
        ASSERT_NE(s1_trainer.getCameraVeilingGlare(), nullptr);
        ASSERT_NE(s1_trainer.getPPISP(), nullptr);
        ASSERT_NE(s1_trainer.getSkybox(), nullptr);

        const auto s1_status = s1_trainer.train();
        ASSERT_TRUE(s1_status.has_value()) << s1_status.error().detail();
        EXPECT_EQ(s1_trainer.get_current_iteration(), 4);

        // Identify frames already visited (>=1) vs unvisited (0) after 4 main iterations on 8 views.
        std::vector<int> already_visited;
        int unvisited_count = 0;
        for (int v = 0; v < kNumViews; ++v) {
            if (s1_trainer.getBilateralGrid()->image_step_count(v) >= 1) {
                already_visited.push_back(v);
            } else {
                ++unvisited_count;
            }
        }
        ASSERT_GT(unvisited_count, 0);
        ASSERT_FALSE(already_visited.empty());

        const auto s1_means_pre = s1_scene.getTrainingModel()->means().clone();
        const auto s1_sh0_pre = s1_scene.getTrainingModel()->sh0().clone();
        const auto s1_sky_pre = s1_trainer.getSkybox()->values().clone();
        const auto s1_cl_pre = s1_trainer.getCameraLightGrid()->grids().clone();
        const auto s1_cl_gates_pre = s1_trainer.getCameraLightGrid()->frame_gates_cpu().clone();
        const auto s1_glare_pre = s1_trainer.getCameraVeilingGlare()->grid().clone();
        const auto s1_bilat_pre = s1_trainer.getBilateralGrid()->grids().clone();
        const auto s1_ppisp_exp_pre = s1_trainer.getPPISP()->exposure_params().cpu().contiguous().clone();
        const auto s1_ppisp_col_pre = s1_trainer.getPPISP()->color_params().cpu().contiguous().clone();

        // Phase A: settle only 0-visit frames to >=1; already-visited frames & all shared fields must be 0.0f invariant.
        s1_trainer.set_appearance_settlement_min_visits(1);
        const auto settle1 = training::TrainerBilateralGridTestAccess::run_settlement(s1_trainer);
        ASSERT_TRUE(settle1.has_value()) << settle1.error().detail();
        EXPECT_EQ(s1_trainer.get_current_iteration(), 4);

        for (int v = 0; v < kNumViews; ++v) {
            EXPECT_GE(s1_trainer.getBilateralGrid()->image_step_count(v), 1);
        }
        EXPECT_EQ(max_abs_diff(s1_means_pre, s1_scene.getTrainingModel()->means()), 0.0f);
        EXPECT_EQ(max_abs_diff(s1_sh0_pre, s1_scene.getTrainingModel()->sh0()), 0.0f);
        EXPECT_EQ(max_abs_diff(s1_sky_pre, s1_trainer.getSkybox()->values()), 0.0f);
        EXPECT_EQ(max_abs_diff(s1_cl_pre, s1_trainer.getCameraLightGrid()->grids()), 0.0f);
        EXPECT_EQ(max_abs_diff(s1_glare_pre, s1_trainer.getCameraVeilingGlare()->grid()), 0.0f);
        const auto s1_bilat_mid = s1_trainer.getBilateralGrid()->grids().clone();
        const auto s1_cl_gates_mid = s1_trainer.getCameraLightGrid()->frame_gates_cpu().clone();
        const auto s1_ppisp_exp_mid = s1_trainer.getPPISP()->exposure_params().cpu().contiguous().clone();
        const auto s1_ppisp_col_mid = s1_trainer.getPPISP()->color_params().cpu().contiguous().clone();
        for (const int v : already_visited) {
            EXPECT_EQ(max_abs_diff(s1_bilat_pre.slice(0, v, v + 1), s1_bilat_mid.slice(0, v, v + 1)), 0.0f)
                << "Already-visited frame " << v << " bilateral slice mutated during settlement";
            EXPECT_FLOAT_EQ(s1_cl_gates_pre.ptr<float>()[v], s1_cl_gates_mid.ptr<float>()[v])
                << "Already-visited frame " << v << " CameraLightGrid gate mutated during settlement";
            EXPECT_FLOAT_EQ(s1_ppisp_exp_pre.ptr<float>()[v], s1_ppisp_exp_mid.ptr<float>()[v])
                << "Already-visited frame " << v << " PPISP exposure mutated during settlement";
            for (int c = 0; c < 8; ++c) {
                EXPECT_FLOAT_EQ(s1_ppisp_col_pre.ptr<float>()[v * 8 + c], s1_ppisp_col_mid.ptr<float>()[v * 8 + c]);
            }
        }

        // Phase B: settle all frames to >=3; all shared fields remain 0.0f invariant.
        s1_trainer.set_appearance_settlement_min_visits(3);
        const auto settle3 = training::TrainerBilateralGridTestAccess::run_settlement(s1_trainer);
        ASSERT_TRUE(settle3.has_value()) << settle3.error().detail();
        for (int v = 0; v < kNumViews; ++v) {
            EXPECT_GE(s1_trainer.getBilateralGrid()->image_step_count(v), 3)
                << "Stage-1 settlement must bring frame " << v << " to >= 3 visits";
        }
        EXPECT_EQ(max_abs_diff(s1_means_pre, s1_scene.getTrainingModel()->means()), 0.0f);
        EXPECT_EQ(max_abs_diff(s1_sh0_pre, s1_scene.getTrainingModel()->sh0()), 0.0f);
        EXPECT_EQ(max_abs_diff(s1_sky_pre, s1_trainer.getSkybox()->values()), 0.0f);
        EXPECT_EQ(max_abs_diff(s1_cl_pre, s1_trainer.getCameraLightGrid()->grids()), 0.0f);
        EXPECT_EQ(max_abs_diff(s1_glare_pre, s1_trainer.getCameraVeilingGlare()->grid()), 0.0f);

        const fs::path gsb_path = tmp.path() / "stage1_full.gsb";
        auto exp_res = s1_trainer.export_global_appearance(gsb_path);
        ASSERT_TRUE(exp_res.has_value()) << exp_res.error();
        const auto s1_bounds = s1_trainer.global_depth_bounds();
        ASSERT_TRUE(s1_bounds.has_value());
        s1_trainer.shutdown();

        // 1b. Verify automatic in-train() settlement hook triggers directly inside Trainer::train()
        //     with cropbox + calibration_correction active (bringing all 8 frames to >= 3 visits).
        {
            core::Scene s1_auto_scene;
            std::vector<std::shared_ptr<core::Camera>> s1_auto_cams;
            for (int v = 0; v < kNumViews; ++v) {
                s1_auto_cams.push_back(make_view_cam(v, (v < 4) ? 1 : 2, v));
            }
            s1_auto_scene.setCameras(std::move(s1_auto_cams));
            s1_auto_scene.setTrainingModel(
                std::make_unique<core::SplatData>(make_synthetic_splats(64, 2.0f, 4.0f, 117u, 0)));
            const auto s1_auto_params = make_base_params(tmp.path() / "s1_auto_out", /*iters=*/4, /*grid_start=*/1);
            training::Trainer s1_auto_trainer(s1_auto_scene);
            s1_auto_trainer.set_write_training_config_on_start(false);
            s1_auto_trainer.set_write_eval_summary_on_eval(false);
            s1_auto_trainer.set_write_eval_report_on_finish(false);
            s1_auto_trainer.set_appearance_settlement_min_visits(3);
            ASSERT_TRUE(s1_auto_trainer.initialize(s1_auto_params).has_value());
            const auto auto_status = s1_auto_trainer.train();
            ASSERT_TRUE(auto_status.has_value()) << auto_status.error().detail();
            for (int v = 0; v < kNumViews; ++v) {
                EXPECT_GE(s1_auto_trainer.getBilateralGrid()->image_step_count(v), 3);
            }
            s1_auto_trainer.shutdown();
        }

        // 2. Stage-2 on 4-camera subset with sparse UIDs {100, 105, 110, 115} and renumbered camera_ids {10, 20},
        //    and grid_start=200 (>> iters=6) to verify frozen full stack activates from iter 1 and stays bit-identical.
        core::Scene s2_scene;
        std::vector<std::shared_ptr<core::Camera>> s2_cams = {
            make_view_cam(100, 10, 0),
            make_view_cam(105, 10, 2),
            make_view_cam(110, 20, 4),
            make_view_cam(115, 20, 7),
        };
        s2_scene.setCameras(std::move(s2_cams));
        s2_scene.setTrainingModel(std::make_unique<core::SplatData>(make_synthetic_splats(64, 2.0f, 4.0f, 222u, 0)));

        const auto s2_params = make_base_params(tmp.path() / "s2_out", /*iters=*/6, /*grid_start=*/200);
        training::Trainer s2_trainer(s2_scene);
        s2_trainer.set_write_training_config_on_start(false);
        s2_trainer.set_write_eval_summary_on_eval(false);
        s2_trainer.set_write_eval_report_on_finish(false);
        s2_trainer.set_global_appearance_frozen_path(gsb_path);
        auto s2_init = s2_trainer.initialize(s2_params);
        ASSERT_TRUE(s2_init.has_value()) << s2_init.error();

        EXPECT_TRUE(s2_trainer.is_ppisp_frozen());
        EXPECT_TRUE(s2_trainer.is_skybox_frozen());
        EXPECT_TRUE(s2_trainer.is_bilateral_grid_frozen());
        EXPECT_TRUE(s2_trainer.is_camera_light_grid_frozen());
        EXPECT_TRUE(s2_trainer.is_camera_veiling_glare_frozen());
        EXPECT_TRUE(s2_trainer.is_global_depth_bounds_frozen());
        EXPECT_EQ(s2_trainer.getBilateralGrid()->num_images(), 4);
        ASSERT_TRUE(s2_trainer.global_depth_bounds().has_value());
        EXPECT_EQ(*s2_trainer.global_depth_bounds(), *s1_bounds);

        const auto s2_means_before = s2_scene.getTrainingModel()->means().clone();
        const auto s2_ppisp_exp_before = s2_trainer.getPPISP()->exposure_params().clone();
        const auto s2_sky_before = s2_trainer.getSkybox()->values().clone();
        const auto s2_bilat_before = s2_trainer.getBilateralGrid()->grids().clone();
        const auto s2_cl_before = s2_trainer.getCameraLightGrid()->grids().clone();
        const auto s2_gates_before = s2_trainer.getCameraLightGrid()->frame_gates_cpu().clone();
        const auto s2_glare_before = s2_trainer.getCameraVeilingGlare()->grid().clone();

        const auto s2_status = s2_trainer.train();
        ASSERT_TRUE(s2_status.has_value()) << s2_status.error().detail();

        // Gaussians trained, while every frozen appearance tensor & depth bound remained bit-identical.
        EXPECT_GT(max_abs_diff(s2_means_before, s2_scene.getTrainingModel()->means()), 1e-6f);
        EXPECT_EQ(max_abs_diff(s2_ppisp_exp_before, s2_trainer.getPPISP()->exposure_params()), 0.0f);
        EXPECT_EQ(max_abs_diff(s2_sky_before, s2_trainer.getSkybox()->values()), 0.0f);
        EXPECT_EQ(max_abs_diff(s2_bilat_before, s2_trainer.getBilateralGrid()->grids()), 0.0f);
        EXPECT_EQ(max_abs_diff(s2_cl_before, s2_trainer.getCameraLightGrid()->grids()), 0.0f);
        EXPECT_EQ(max_abs_diff(s2_gates_before, s2_trainer.getCameraLightGrid()->frame_gates_cpu()), 0.0f);
        EXPECT_EQ(max_abs_diff(s2_glare_before, s2_trainer.getCameraVeilingGlare()->grid()), 0.0f);

        // Explicitly invoke fitDepthAnchors() + resolve_global_depth_bounds() against a conflicting
        // supervision.json metric depth range (50m..100m) to verify frozen Stage-1 bounds cannot be overwritten.
        {
            std::ofstream sup_out(core::native_fs::native_path(tmp.path() / "supervision.json"),
                                  std::ios::binary | std::ios::trunc);
            sup_out << R"({"metric_aligned":true,"depth_ranges":{)"
                    << R"("cam0/v00.png":{"min_distance_m":50.0,"max_distance_m":100.0},)"
                    << R"("cam0/v02.png":{"min_distance_m":50.0,"max_distance_m":100.0},)"
                    << R"("cam1/v04.png":{"min_distance_m":50.0,"max_distance_m":100.0},)"
                    << R"("cam1/v07.png":{"min_distance_m":50.0,"max_distance_m":100.0}}})";
        }
        training::TrainerBilateralGridTestAccess::fit_depth_anchors(s2_trainer, 4);
        training::TrainerBilateralGridTestAccess::resolve_global_depth_bounds(s2_trainer);
        ASSERT_TRUE(s2_trainer.global_depth_bounds().has_value());
        EXPECT_EQ(*s2_trainer.global_depth_bounds(), *s1_bounds);

        // Exporting global appearance from a frozen remapped Stage-2 trainer must fail loudly.
        EXPECT_FALSE(s2_trainer.export_global_appearance(tmp.path() / "should_fail_s2_export.gsb").has_value());
        s2_trainer.shutdown();

        // 3. Explicit PPISP-only user config (exposure_correction_grid_start_iter = -1) stays consistent Stage-1 -> Stage-2.
        core::Scene s1_po_scene;
        std::vector<std::shared_ptr<core::Camera>> s1_po_cams;
        for (int v = 0; v < 4; ++v) s1_po_cams.push_back(make_view_cam(v, 1, v));
        s1_po_scene.setCameras(std::move(s1_po_cams));
        s1_po_scene.setTrainingModel(std::make_unique<core::SplatData>(make_synthetic_splats(32, 2.0f, 4.0f, 333u, 0)));
        const auto s1_po_params = make_base_params(tmp.path() / "s1_po_out", /*iters=*/4, /*grid_start=*/-1);
        training::Trainer s1_po_trainer(s1_po_scene);
        s1_po_trainer.set_write_training_config_on_start(false);
        s1_po_trainer.set_write_eval_summary_on_eval(false);
        s1_po_trainer.set_write_eval_report_on_finish(false);
        s1_po_trainer.set_appearance_settlement_min_visits(3);
        ASSERT_TRUE(s1_po_trainer.initialize(s1_po_params).has_value());
        EXPECT_EQ(s1_po_trainer.getBilateralGrid(), nullptr);
        ASSERT_TRUE(s1_po_trainer.train().has_value());
        const fs::path po_gsb_path = tmp.path() / "stage1_ppisp_only.gsb";
        ASSERT_TRUE(s1_po_trainer.export_global_appearance(po_gsb_path).has_value());
        s1_po_trainer.shutdown();

        core::Scene s2_po_scene;
        std::vector<std::shared_ptr<core::Camera>> s2_po_cams = {make_view_cam(50, 7, 0), make_view_cam(51, 7, 1)};
        s2_po_scene.setCameras(std::move(s2_po_cams));
        s2_po_scene.setTrainingModel(std::make_unique<core::SplatData>(make_synthetic_splats(32, 2.0f, 4.0f, 444u, 0)));
        const auto s2_po_params = make_base_params(tmp.path() / "s2_po_out", /*iters=*/4, /*grid_start=*/-1);
        training::Trainer s2_po_trainer(s2_po_scene);
        s2_po_trainer.set_write_training_config_on_start(false);
        s2_po_trainer.set_write_eval_summary_on_eval(false);
        s2_po_trainer.set_write_eval_report_on_finish(false);
        s2_po_trainer.set_global_appearance_frozen_path(po_gsb_path);
        auto s2_po_init = s2_po_trainer.initialize(s2_po_params);
        ASSERT_TRUE(s2_po_init.has_value()) << s2_po_init.error();
        EXPECT_TRUE(s2_po_trainer.is_ppisp_frozen());
        EXPECT_FALSE(s2_po_trainer.is_bilateral_grid_frozen());
        EXPECT_EQ(s2_po_trainer.getBilateralGrid(), nullptr);
        ASSERT_TRUE(s2_po_trainer.train().has_value());
        s2_po_trainer.shutdown();
    }

    TEST(M2FrozenTailAndAppearanceTest, RandomChooseSubsamplesActiveOnlyAndPreservesFrozenTail) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        constexpr size_t kActive = 80;
        constexpr size_t kFrozen = 120;
        constexpr int kSbLobes = 2;

        // Disjoint z ranges make active/proxy mixing immediately detectable.
        auto active = make_synthetic_splats(kActive, 2.0f, 4.0f, 501u, kSbLobes);
        auto proxy = make_synthetic_splats(kFrozen, 10.0f, 12.0f, 602u, /*sb_lobes=*/0);

        auto model = active.clone();
        model.append_frozen_tail(proxy);
        ASSERT_EQ(model.size(), kActive + kFrozen);
        ASSERT_EQ(model.active_trainable_count(), kActive);
        ASSERT_EQ(model.frozen_tail_count(), kFrozen);
        ASSERT_EQ(model.sb_params().shape()[0], kActive);

        // Attach a valid deleted mask covering active + frozen rows with non-empty
        // active deletions so we verify deleted_count() stays aligned after subsampling.
        std::vector<bool> del_host(kActive + kFrozen, false);
        for (size_t i = 0; i < 20u; ++i) {
            del_host[i] = true;
        }
        auto del_mask = core::Tensor::from_vector(del_host, {kActive + kFrozen}, core::Device::CUDA);
        model.deleted() = std::move(del_mask);
        model.refresh_deleted_count();
        ASSERT_EQ(model.deleted_count(), 20u);

        const auto active_means_before = model.means().slice(0, 0, kActive).clone();
        const auto tail_means_before = model.means().slice(0, kActive, kActive + kFrozen).clone();
        const auto tail_sh0_before = model.sh0().slice(0, kActive, kActive + kFrozen).clone();
        const auto tail_scales_before = model.scaling_raw().slice(0, kActive, kActive + kFrozen).clone();
        const auto tail_rots_before = model.rotation_raw().slice(0, kActive, kActive + kFrozen).clone();
        const auto tail_opacs_before = model.opacity_raw().slice(0, kActive, kActive + kFrozen).clone();

        // 0. extract_by_mask rejects frozen-tail models explicitly instead of indexing past _sb_params.
        {
            auto keep_all = core::Tensor::ones_bool({kActive + kFrozen}, core::Device::CUDA);
            EXPECT_THROW((void)core::extract_by_mask(model, keep_all), std::invalid_argument);
        }

        // 1. Target between active (80) and total (200) must be a no-op.
        core::random_choose(model, 100, /*seed=*/42);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(model.active_trainable_count(), kActive);
        EXPECT_EQ(model.frozen_tail_count(), kFrozen);
        EXPECT_EQ(model.size(), kActive + kFrozen);
        EXPECT_EQ(model.sb_params().shape()[0], kActive);
        EXPECT_EQ(model.deleted_count(), 20u);
        EXPECT_EQ(max_abs_diff(active_means_before, model.means().slice(0, 0, kActive)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_means_before, model.means().slice(0, kActive, kActive + kFrozen)), 0.0f);

        // 2. Target below active (48 < 80) subsamples active rows only and preserves frozen tail.
        constexpr size_t kKept = 48;
        core::random_choose(model, static_cast<int>(kKept), /*seed=*/42);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_TRUE(model.has_frozen_tail());
        EXPECT_EQ(model.active_trainable_count(), kKept);
        EXPECT_EQ(model.frozen_tail_count(), kFrozen);
        EXPECT_EQ(model.size(), kKept + kFrozen);
        EXPECT_TRUE(model.has_spherical_beta());
        EXPECT_EQ(model.sb_params().shape()[0], kKept);
        EXPECT_TRUE(model.deleted_mask_matches_size());
        EXPECT_EQ(model.deleted().numel(), kKept + kFrozen);
        const size_t kept_deleted_active = model.deleted().slice(0, 0, kKept).count_nonzero();
        const size_t kept_deleted_tail = model.deleted().slice(0, kKept, kKept + kFrozen).count_nonzero();
        EXPECT_EQ(kept_deleted_tail, 0u);
        EXPECT_EQ(model.deleted_count(), kept_deleted_active);
        EXPECT_GT(kept_deleted_active, 0u);
        EXPECT_LE(kept_deleted_active, 20u);

        EXPECT_EQ(max_abs_diff(tail_means_before, model.means().slice(0, kKept, kKept + kFrozen)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_sh0_before, model.sh0().slice(0, kKept, kKept + kFrozen)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_scales_before, model.scaling_raw().slice(0, kKept, kKept + kFrozen)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_rots_before, model.rotation_raw().slice(0, kKept, kKept + kFrozen)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_opacs_before, model.opacity_raw().slice(0, kKept, kKept + kFrozen)), 0.0f);

        auto kept_means_cpu = model.means().slice(0, 0, kKept).cpu().contiguous();
        const float* p = kept_means_cpu.ptr<float>();
        for (size_t i = 0; i < kKept; ++i) {
            EXPECT_GE(p[i * 3 + 2], 2.0f - 1e-5f);
            EXPECT_LE(p[i * 3 + 2], 4.0f + 1e-5f)
                << "Active row " << i << " was mixed with frozen tail splats";
        }
    }

    TEST(M2FrozenTailAndAppearanceTest, MrnfAuxCapacityDoesNotInflateFromFrozenTail) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        constexpr size_t kActive = 64;
        constexpr size_t kFrozen = 8192;
        constexpr int kMaxCap = 128;

        auto base_active = make_synthetic_splats(kActive, 2.0f, 4.0f, 901u, /*sb_lobes=*/2);
        auto proxy = make_synthetic_splats(kFrozen, 6.0f, 10.0f, 902u, /*sb_lobes=*/0);

        auto model_plain = base_active.clone();
        auto model_tail = base_active.clone();
        model_tail.append_frozen_tail(proxy);
        ASSERT_GE(model_tail.means().capacity(), kActive + kFrozen);

        core::param::OptimizationParameters mrnf_params;
        mrnf_params.iterations = 20;
        mrnf_params.start_refine = 1;
        mrnf_params.stop_refine = 10;
        mrnf_params.refine_every = 2;
        mrnf_params.max_cap = kMaxCap;
        mrnf_params.opacity_decay_rendered_only = true;
        mrnf_params.use_error_map = true;
        mrnf_params.use_edge_map = false;
        mrnf_params.sb_lobes = 2;

        training::MRNF mrnf_plain(model_plain);
        mrnf_plain.initialize(mrnf_params);
        training::MRNF mrnf_tail(model_tail);
        mrnf_tail.initialize(mrnf_params);

        // MRNF's auxiliary buffers (e.g. _free_mask, _refine_weight_max, _rendered_count)
        // serve strictly active trainable rows and must not scale with frozen proxy tail size.
        EXPECT_EQ(mrnf_tail.strategy_aux_gpu_bytes(), mrnf_plain.strategy_aux_gpu_bytes());
    }

    TEST(M2FrozenTailAndAppearanceTest, TrainerInitializeIgnoresFrozenTailAgainstMaxCap) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        ScopedTempDir tmp("trainer_frozen_tail_cap");
        const fs::path img_dir = tmp.path() / "images";
        std::error_code ec;
        core::native_fs::create_directories(img_dir, ec);

        constexpr int kW = 32;
        constexpr int kH = 32;
        constexpr int kNumViews = 4;
        std::vector<fs::path> img_paths;
        for (int v = 0; v < kNumViews; ++v) {
            std::vector<uint8_t> pix(static_cast<size_t>(kW * kH * 3), static_cast<uint8_t>(80 + v * 20));
            const fs::path p = img_dir / std::format("v{:02d}.png", v);
            ASSERT_TRUE(core::save_png(p, pix.data(), kW, kH, 3, 8, 1));
            img_paths.push_back(p);
        }

        core::Scene scene;
        std::vector<std::shared_ptr<core::Camera>> cams;
        for (int v = 0; v < kNumViews; ++v) {
            auto R = core::Tensor::eye(3, core::Device::CPU);
            auto T = core::Tensor::from_vector({0.05f * static_cast<float>(v - 2), 0.0f, 0.0f}, {3u}, core::Device::CPU);
            cams.push_back(std::make_shared<core::Camera>(
                R, T, 32.0f, 32.0f, 16.0f, 16.0f,
                core::Tensor{}, core::Tensor{},
                core::CameraModelType::PINHOLE,
                std::format("cam0/v{:02d}.png", v),
                img_paths[static_cast<size_t>(v)],
                fs::path{},
                kW, kH, v, 1));
        }
        scene.setCameras(std::move(cams));

        // Mirror Stage-2 block B0000: active (64) <= max_cap (128) < active + frozen_tail (224), sb_lobes = 2.
        constexpr size_t kActive = 64;
        constexpr size_t kFrozen = 160;
        constexpr int kMaxCap = 128;
        constexpr int kSbLobes = 2;

        auto active = make_synthetic_splats(kActive, 2.0f, 4.0f, 701u, kSbLobes);
        auto proxy = make_synthetic_splats(kFrozen, 6.0f, 10.0f, 802u, /*sb_lobes=*/0);
        auto model = std::make_unique<core::SplatData>(std::move(active));
        model->set_scene_scale(15.5f);
        model->append_frozen_tail(proxy);
        ASSERT_EQ(model->size(), kActive + kFrozen);
        ASSERT_EQ(model->active_trainable_count(), kActive);
        ASSERT_EQ(model->sb_params().shape()[0], kActive);

        const auto tail_means_before = model->means().slice(0, kActive, kActive + kFrozen).clone();
        const auto tail_sh0_before = model->sh0().slice(0, kActive, kActive + kFrozen).clone();
        const auto tail_scales_before = model->scaling_raw().slice(0, kActive, kActive + kFrozen).clone();
        const auto tail_rots_before = model->rotation_raw().slice(0, kActive, kActive + kFrozen).clone();
        const auto tail_opacs_before = model->opacity_raw().slice(0, kActive, kActive + kFrozen).clone();
        scene.setTrainingModel(std::move(model));

        core::param::TrainingParameters params;
        params.dataset.data_path = tmp.path();
        params.dataset.output_path = tmp.path() / "out";
        params.dataset.resize_factor = 1;
        params.dataset.max_width = kW;
        params.optimization.headless = true;
        params.optimization.enable_eval = false;
        params.optimization.iterations = 6;
        params.optimization.max_cap = kMaxCap;
        params.optimization.start_refine = 1;
        params.optimization.refine_every = 2;
        params.optimization.stop_refine = 5;
        params.optimization.use_exposure_correction = false;
        params.optimization.bg_mode = core::param::BackgroundMode::SolidColor;
        params.optimization.use_depth_loss = false;
        params.optimization.use_normal_loss = false;
        params.optimization.calibration_correction = false;
        params.optimization.sb_lobes = kSbLobes;
        params.optimization.sb_start_iter = 0;

        training::Trainer trainer(scene);
        trainer.set_write_training_config_on_start(false);
        trainer.set_write_eval_summary_on_eval(false);
        trainer.set_write_eval_report_on_finish(false);

        const auto init_res = trainer.initialize(params);
        ASSERT_TRUE(init_res.has_value()) << init_res.error();

        auto* trained = scene.getTrainingModel();
        ASSERT_NE(trained, nullptr);
        EXPECT_TRUE(trained->has_frozen_tail());
        EXPECT_EQ(trained->active_trainable_count(), kActive);
        EXPECT_EQ(trained->frozen_tail_count(), kFrozen);
        EXPECT_EQ(trained->size(), kActive + kFrozen);
        EXPECT_EQ(trained->sb_params().shape()[0], kActive);
        EXPECT_FLOAT_EQ(trained->get_scene_scale(), 15.5f);

        const auto train_res = trainer.train();
        ASSERT_TRUE(train_res.has_value()) << train_res.error().detail();

        // Telemetry must report active trainable splats rather than active + frozen proxy tail.
        std::vector<training::LossTelemetrySample> samples;
        trainer.drain_loss_telemetry(samples);
        ASSERT_FALSE(samples.empty());
        for (const auto& s : samples) {
            EXPECT_GT(s.active_splats, 0);
            EXPECT_LE(s.active_splats, static_cast<int64_t>(kMaxCap))
                << "Telemetry active_splats must exclude frozen proxy tail";
        }

        ASSERT_TRUE(trained->has_frozen_tail());
        const size_t final_active = trained->active_trainable_count();
        const size_t final_total = static_cast<size_t>(trained->size());
        EXPECT_LE(final_active, static_cast<size_t>(kMaxCap));
        EXPECT_EQ(trained->frozen_tail_count(), kFrozen);
        EXPECT_EQ(final_total, final_active + kFrozen);
        EXPECT_EQ(trained->sb_params().shape()[0], final_active);
        EXPECT_EQ(max_abs_diff(tail_means_before, trained->means().slice(0, final_active, final_total)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_sh0_before, trained->sh0().slice(0, final_active, final_total)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_scales_before, trained->scaling_raw().slice(0, final_active, final_total)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_rots_before, trained->rotation_raw().slice(0, final_active, final_total)), 0.0f);
        EXPECT_EQ(max_abs_diff(tail_opacs_before, trained->opacity_raw().slice(0, final_active, final_total)), 0.0f);

        trainer.shutdown();

        // Also verify Trainer::initialize when max_cap < active_trainable_count() with frozen tail attached:
        // subsamples strictly active rows and preserves the frozen tail untouched.
        core::Scene cap_scene;
        std::vector<std::shared_ptr<core::Camera>> cap_cams;
        for (int v = 0; v < kNumViews; ++v) {
            auto R = core::Tensor::eye(3, core::Device::CPU);
            auto T = core::Tensor::from_vector({0.05f * static_cast<float>(v - 2), 0.0f, 0.0f}, {3u}, core::Device::CPU);
            cap_cams.push_back(std::make_shared<core::Camera>(
                R, T, 32.0f, 32.0f, 16.0f, 16.0f,
                core::Tensor{}, core::Tensor{},
                core::CameraModelType::PINHOLE,
                std::format("cam0/v{:02d}.png", v),
                img_paths[static_cast<size_t>(v)],
                fs::path{},
                kW, kH, v, 1));
        }
        cap_scene.setCameras(std::move(cap_cams));
        constexpr size_t kCapActive = 96;
        constexpr int kSmallCap = 48;
        auto cap_model = std::make_unique<core::SplatData>(
            make_synthetic_splats(kCapActive, 2.0f, 4.0f, 703u, kSbLobes));
        cap_model->append_frozen_tail(proxy);
        cap_scene.setTrainingModel(std::move(cap_model));

        auto cap_params = params;
        cap_params.dataset.output_path = tmp.path() / "out_cap";
        cap_params.optimization.max_cap = kSmallCap;
        training::Trainer cap_trainer(cap_scene);
        cap_trainer.set_write_training_config_on_start(false);
        cap_trainer.set_write_eval_summary_on_eval(false);
        cap_trainer.set_write_eval_report_on_finish(false);
        const auto cap_init = cap_trainer.initialize(cap_params);
        ASSERT_TRUE(cap_init.has_value()) << cap_init.error();
        auto* capped = cap_scene.getTrainingModel();
        ASSERT_NE(capped, nullptr);
        EXPECT_TRUE(capped->has_frozen_tail());
        EXPECT_EQ(capped->active_trainable_count(), static_cast<size_t>(kSmallCap));
        EXPECT_EQ(capped->frozen_tail_count(), kFrozen);
        EXPECT_EQ(capped->size(), static_cast<size_t>(kSmallCap) + kFrozen);
        EXPECT_EQ(capped->sb_params().shape()[0], static_cast<size_t>(kSmallCap));
        EXPECT_EQ(max_abs_diff(tail_means_before, capped->means().slice(0, kSmallCap, kSmallCap + kFrozen)), 0.0f);
        cap_trainer.shutdown();
    }

} // namespace
