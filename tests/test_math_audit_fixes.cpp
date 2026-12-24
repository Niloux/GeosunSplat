/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "io/exporter.hpp"
#include "io/formats/sogs.hpp"
#include "io/loader.hpp"
#include "training/components/background_sh.hpp"
#include "training/components/ppisp.hpp"
#include "training/components/rolling_shutter.hpp"
#include "training/kernels/background_sh_math.hpp"
#include "training/kernels/camera_veiling_glare.cuh"
#include "training/kernels/gut_regularization.cuh"
#include "training/losses/effective_rank_regularization.hpp"
#include "training/optimizer/adam_optimizer.hpp"
#include "training/optimizer/scheduler.hpp"
#include "training/rasterization/gsplat/GeometryFeatures.h"
#include "training/rasterization/gsplat/Ops.h"
#include "training/rasterization/gsplat/Rasterization.h"
#include "training/rasterization/gsplat_rasterizer.hpp"
#include "training/strategies/mrnf.hpp"
#include "training/strategies/postprocess_compaction.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <limits>
#include <sstream>
#include <string>
#include <variant>
#include <vector>

namespace {

    namespace fs = std::filesystem;

    bool has_cuda_device() {
        int count = 0;
        return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    }

    struct ScopedTempDir {
        fs::path path;

        explicit ScopedTempDir(const std::string& tag) {
            const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
            path = fs::temp_directory_path() / ("geosunsplat_math_audit_" + tag + "_" + std::to_string(ticks));
            std::error_code ec;
            fs::create_directories(path, ec);
        }

        ~ScopedTempDir() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    };

    geosun::splat::core::SplatData make_simple_splat(
        const std::vector<float>& means,
        const std::vector<float>& scales,
        const std::vector<float>& rots,
        const std::vector<float>& opacities,
        const std::vector<float>& sh0) {
        using namespace geosun::splat::core;
        const size_t n = opacities.size();
        return SplatData(
            0,
            Tensor::from_vector(means, {n, 3}, Device::CUDA),
            Tensor::from_vector(sh0, {n, 1, 3}, Device::CUDA),
            Tensor::empty({n, 0, 3}, Device::CUDA),
            Tensor::from_vector(scales, {n, 3}, Device::CUDA),
            Tensor::from_vector(rots, {n, 4}, Device::CUDA),
            Tensor::from_vector(opacities, {n, 1}, Device::CUDA),
            1.0f);
    }

} // namespace

TEST(MathAuditFixes, RollingShutterRotationBoundAndWorldTranslationInvariance) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

#ifndef GSPLAT_DELIVERY_MODE
    // 1. GeosunPre ShutterRotationBound = 0.25 rad: accept 0.20 rad, reject 0.26 rad.
    const std::string ok_json = R"({
        "readout_axis": "rows",
        "cameras": [{"camera_id": 1, "readout_s": 0.02}],
        "images": [{
            "image_id": 1, "camera_id": 1, "name": "L/0001.JPG",
            "rotation_rad": [0.0, 0.20, 0.0],
            "velocity_m_s": [0.0, 0.0, 0.0],
            "translation_m": [0.0, 0.0, 0.0]
        }]
    })";
    EXPECT_TRUE(parse_rolling_shutter(ok_json).has_value());

    const std::string bad_json = R"({
        "readout_axis": "rows",
        "cameras": [{"camera_id": 1, "readout_s": 0.02}],
        "images": [{
            "image_id": 1, "camera_id": 1, "name": "L/0001.JPG",
            "rotation_rad": [0.0, 0.26, 0.0],
            "velocity_m_s": [0.0, 0.0, 0.0],
            "translation_m": [0.0, 0.0, 0.0]
        }]
    })";
    EXPECT_FALSE(parse_rolling_shutter(bad_json).has_value());
#endif

    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }

    // 2. World translation invariance under pure rolling-shutter rotation (omega_y = 0.16 rad)
    //    at C0 = (0, 0, 0) vs shifted world C0 = (500, -300, 200) m.
    //    Old W2C t-lerp shifted center scanlines by ~1.9 m; world-center interpolation is invariant.
    constexpr int kW = 64;
    constexpr int kH = 64;
    RollingShutterMotion motion{};
    motion.readout_rows = true;
    motion.rotation = {0.0f, 0.16f, 0.0f};
    motion.displacement = {0.05f, -0.02f, 0.01f};

    auto render_shifted = [&](const std::array<float, 3>& shift, const int uid) -> std::vector<float> {
        const std::vector<float> means = {
            shift[0] + 0.0f, shift[1] + 0.0f, shift[2] + 5.0f,
            shift[0] + 0.8f, shift[1] - 0.6f, shift[2] + 6.0f,
            shift[0] - 0.7f, shift[1] + 0.5f, shift[2] + 4.5f,
        };
        const std::vector<float> scales(9, std::log(0.25f));
        const std::vector<float> rots = {
            1.0f, 0.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f, 0.0f};
        const std::vector<float> opacities = {3.0f, 3.0f, 3.0f};
        const std::vector<float> sh0 = {
            1.2f, -0.4f, 0.3f,
            -0.3f, 1.1f, 0.5f,
            0.2f, 0.4f, 1.3f};
        auto model = make_simple_splat(means, scales, rots, opacities, sh0);

        const Tensor R = Tensor::eye(3, Device::CPU);
        // Camera world center at `shift` => w2c translation t = -R * shift = -shift.
        const Tensor T = Tensor::from_vector({-shift[0], -shift[1], -shift[2]}, {3}, Device::CPU);
        Camera cam(R, T, 60.0f, 60.0f, 32.0f, 32.0f,
                   Tensor{}, Tensor{}, geosun::splat::core::CameraModelType::PINHOLE,
                   "rs_inv", fs::path{}, fs::path{}, kW, kH, uid, 0);
        cam.set_rolling_shutter(motion);
        Tensor bg = Tensor::zeros({3}, Device::CUDA);
        const auto out = gsplat_rasterize(cam, model, bg, 1.0f, GsplatRenderMode::RGB_D, true);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return out.image.cpu().contiguous().to_vector();
    };

    const auto img_origin = render_shifted({0.0f, 0.0f, 0.0f}, 100);
    const auto img_shifted = render_shifted({500.0f, -300.0f, 200.0f}, 101);
    ASSERT_EQ(img_origin.size(), img_shifted.size());

    float max_diff = 0.0f;
    float max_signal = 0.0f;
    for (size_t i = 0; i < img_origin.size(); ++i) {
        max_signal = std::max(max_signal, std::abs(img_origin[i]));
        max_diff = std::max(max_diff, std::abs(img_origin[i] - img_shifted[i]));
    }
    EXPECT_GT(max_signal, 0.2f);
    EXPECT_LT(max_diff, 1e-3f) << "Rolling-shutter render must be world-translation invariant";
}

TEST(MathAuditFixes, OpenCVFisheyeDomainAndTurningPointRoots) {
    using namespace geosun::splat::training::background_sh;

    // 1. Wide 180-deg barrel fisheye (k1 = -0.05): at theta = pi/2, theta_d = 1.377 rad.
    //    Image corner sits at r_max = 1.377 (fx=fy=500, 974x974 => half-diag = 688.7 => r_max = 1.3774).
    //    A pixel at theta = 85 deg (1.4835 rad => theta_d = 1.3203) MUST remain valid (not clipped at 78.9 deg!).
    {
        constexpr int kW = 974;
        constexpr int kH = 974;
        constexpr double kF = 500.0;
        constexpr double kCx = 487.0;
        constexpr double kCy = 487.0;
        CameraDistortion<double> dist{};
        dist.has_distortion = true;
        dist.radial[0] = -0.05;

        const double th_target = 85.0 * 3.14159265358979323846 / 180.0;
        const double td = th_target * (1.0 - 0.05 * th_target * th_target);
        const int px = static_cast<int>(std::floor(kCx + td * kF));
        const int py = static_cast<int>(kCy);
        double dir[3]{};
        bool valid = false;
        camera_ray<double>(kModelFisheye, px, py, kW, kH, kF, kF, kCx, kCy, dist, dir, &valid);
        ASSERT_TRUE(valid);
        const double recovered_theta = std::atan2(std::hypot(dir[0], dir[1]), dir[2]);
        EXPECT_NEAR(recovered_theta, th_target, 3e-3);
    }

    // 2. k4 != 0 turning-point counterexample: k1=-0.2, k4=0.0012 -> smallest positive root ~1.37930 rad
    //    (1 - 0.6*u + 0.0108*u^4 = 0 at u = 1.902463 => theta = 1.379298 rad).
    //    Old single-start Newton jumped to ~1.85 rad!
    {
        const double max_ang = detail::fisheye_max_angle<double>(
            -0.2, 0.0, 0.0, 0.0012, 1000, 1000, 100.0, 100.0, 500.0, 500.0);
        EXPECT_NEAR(max_ang, 1.379298, 1e-4);
    }

    // 3. Cubic k4 == 0 double root P(u) = (1 - u)^2 (1 - 0.5 u) = 1 - 2.5u + 2u^2 - 0.5u^3
    //    => 3*k1=-2.5, 5*k2=2.0, 7*k3=-0.5 => exact smallest root u=1 => theta=1.0 rad.
    {
        const double max_ang = detail::fisheye_max_angle<double>(
            -2.5 / 3.0, 2.0 / 5.0, -0.5 / 7.0, 0.0, 1000, 1000, 100.0, 100.0, 500.0, 500.0);
        EXPECT_NEAR(max_ang, 1.0, 1e-4);
    }

    // 4. Cubic k4 == 0 triple root P(u) = (1 - u)^3 = 1 - 3u + 3u^2 - u^3
    //    => 3*k1=-3, 5*k2=3, 7*k3=-1 => exact root u=1 => theta=1.0 rad.
    {
        const double max_ang = detail::fisheye_max_angle<double>(
            -1.0, 3.0 / 5.0, -1.0 / 7.0, 0.0, 1000, 1000, 100.0, 100.0, 500.0, 500.0);
        EXPECT_NEAR(max_ang, 1.0, 1e-4);
    }

    // 5. Tiny non-zero k4 = 1e-12 & 1e-30 (where Cardano division by k4 suffered catastrophic cancellation):
    //    k1=-0.35, k2=0.04, k3=0.005, k4=0 => root at u=1.469397 => theta=1.212187 rad.
    for (const double tiny_k4 : {0.0, 1e-12, 1e-30}) {
        const double max_ang = detail::fisheye_max_angle<double>(
            -0.35, 0.04, 0.005, tiny_k4, 1000, 1000, 100.0, 100.0, 500.0, 500.0);
        EXPECT_NEAR(max_ang, 1.212187, 1e-4) << "tiny_k4=" << tiny_k4;
    }

    // 6. GPU Cameras.cuh OpenCVFisheyeCameraModel & ThinPrismFisheyeCameraModel parity with background_sh_math.hpp,
    //    plus BackgroundSH host-precomputed fisheye domain cap.
    if (has_cuda_device()) {
        using namespace geosun::splat::core;
        constexpr uint32_t kW = 128;
        constexpr uint32_t kH = 128;
        const Tensor K = Tensor::from_vector(
            {65.0f, 0.0f, 64.0f,
             0.0f, 65.0f, 64.0f,
             0.0f, 0.0f, 1.0f},
            {3, 3}, Device::CUDA);
        const Tensor rad = Tensor::from_vector({-0.05f, 0.0f, 0.0f, 0.0f}, {4}, Device::CUDA);
        Tensor gpu_rays = Tensor::empty({kH, kW, 3}, Device::CUDA);
        gsplat_lfs::geometry_camera_rays(
            gpu_rays.ptr<float>(), kW, kH, K.ptr<float>(), ::CameraModelType::FISHEYE,
            rad.ptr<float>(), nullptr, nullptr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto h_rays = gpu_rays.cpu().contiguous().to_vector();

        // Check a wide-angle peripheral pixel (theta ~ 85 deg) is finite & matches background_sh::camera_ray.
        CameraDistortion<float> dist{};
        dist.has_distortion = true;
        dist.radial[0] = -0.05f;
        const uint32_t px = 126;
        const uint32_t py = 64;
        const size_t off = (static_cast<size_t>(py) * kW + px) * 3;
        ASSERT_TRUE(std::isfinite(h_rays[off + 0]) && std::isfinite(h_rays[off + 2]));

        float host_dir[3]{};
        bool host_valid = false;
        camera_ray<float>(kModelFisheye, static_cast<int>(px), static_cast<int>(py),
                          static_cast<int>(kW), static_cast<int>(kH), 65.0f, 65.0f, 64.0f, 64.0f,
                          dist, host_dir, &host_valid);
        ASSERT_TRUE(host_valid);
        for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(h_rays[off + c], host_dir[c], 1e-4f);
        }

        // ThinPrismFisheyeCameraModel parity with background_sh::camera_ray(kModelThinPrismFisheye).
        const Tensor tp_rad = Tensor::from_vector({-0.05f, 0.01f, -0.002f, 1e-12f}, {4}, Device::CUDA);
        const Tensor tp_prism = Tensor::from_vector({0.003f, -0.002f, 0.004f, -0.003f}, {4}, Device::CUDA);
        Tensor gpu_tp_rays = Tensor::empty({kH, kW, 3}, Device::CUDA);
        gsplat_lfs::geometry_camera_rays(
            gpu_tp_rays.ptr<float>(), kW, kH, K.ptr<float>(), ::CameraModelType::THIN_PRISM_FISHEYE,
            tp_rad.ptr<float>(), nullptr, tp_prism.ptr<float>(), nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto h_tp_rays = gpu_tp_rays.cpu().contiguous().to_vector();

        CameraDistortion<float> tp_dist{};
        tp_dist.has_distortion = true;
        tp_dist.radial[0] = -0.05f;
        tp_dist.radial[1] = 0.01f;
        tp_dist.radial[2] = -0.002f;
        tp_dist.radial[3] = 1e-12f;
        tp_dist.tangential[0] = 0.003f;
        tp_dist.tangential[1] = -0.002f;
        tp_dist.tangential[2] = 0.004f;
        tp_dist.tangential[3] = -0.003f;
        const uint32_t tp_px = 112;
        const uint32_t tp_py = 76;
        const size_t tp_off = (static_cast<size_t>(tp_py) * kW + tp_px) * 3;
        ASSERT_TRUE(std::isfinite(h_tp_rays[tp_off + 0]) && std::isfinite(h_tp_rays[tp_off + 2]));

        float tp_host_dir[3]{};
        bool tp_host_valid = false;
        camera_ray<float>(kModelThinPrismFisheye, static_cast<int>(tp_px), static_cast<int>(tp_py),
                          static_cast<int>(kW), static_cast<int>(kH), 65.0f, 65.0f, 64.0f, 64.0f,
                          tp_dist, tp_host_dir, &tp_host_valid);
        ASSERT_TRUE(tp_host_valid);
        for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(h_tp_rays[tp_off + c], tp_host_dir[c], 1e-4f);
        }

        // BackgroundSH host-precomputed fisheye_max_angle / fisheye_max_norm_dist path on GPU.
        const Tensor R = Tensor::eye(3, Device::CPU);
        const Tensor T = Tensor::zeros({3}, Device::CPU);
        Camera fish_cam(R, T, 65.0f, 65.0f, 64.0f, 64.0f,
                        Tensor::from_vector({-0.05f, 0.0f, 0.0f, 0.0f}, {4}, Device::CPU),
                        Tensor{}, geosun::splat::core::CameraModelType::FISHEYE,
                        "fish_sky", fs::path{}, fs::path{}, static_cast<int>(kW), static_cast<int>(kH), 200, 0);
        geosun::splat::training::BackgroundSH sky(2);
        Tensor sky_img;
        sky.render(fish_cam, sky_img);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto h_sky = sky_img.cpu().contiguous().to_vector();
        ASSERT_EQ(h_sky.size(), static_cast<size_t>(3 * kW * kH));
        for (float v : h_sky) {
            EXPECT_TRUE(std::isfinite(v));
        }
    }
}

TEST(MathAuditFixes, ScalingModifierValidationAndRenderEffect) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int kW = 32;
    constexpr int kH = 32;
    auto model = make_simple_splat(
        {0.0f, 0.0f, 3.0f},
        {std::log(0.4f), std::log(0.4f), std::log(0.4f)},
        {1.0f, 0.0f, 0.0f, 0.0f},
        {2.5f},
        {1.0f, 0.2f, 0.1f});
    Camera cam(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
               32.0f, 32.0f, 16.0f, 16.0f, Tensor{}, Tensor{},
               geosun::splat::core::CameraModelType::PINHOLE,
               "scale_mod", fs::path{}, fs::path{}, kW, kH, 201, 0);
    Tensor bg = Tensor::zeros({3}, Device::CUDA);

    // Invalid scaling_modifier must throw instead of producing NaN via log(<=0).
    EXPECT_THROW(gsplat_rasterize(cam, model, bg, 0.0f, GsplatRenderMode::RGB, true), std::invalid_argument);
    EXPECT_THROW(gsplat_rasterize(cam, model, bg, -1.0f, GsplatRenderMode::RGB, true), std::invalid_argument);
    EXPECT_THROW(gsplat_rasterize(cam, model, bg, std::numeric_limits<float>::quiet_NaN(), GsplatRenderMode::RGB, true),
                 std::invalid_argument);

    const auto img_full = gsplat_rasterize(cam, model, bg, 1.0f, GsplatRenderMode::RGB, true).image.cpu().contiguous().to_vector();
    const auto img_half = gsplat_rasterize(cam, model, bg, 0.5f, GsplatRenderMode::RGB, true).image.cpu().contiguous().to_vector();
    ASSERT_EQ(img_full.size(), img_half.size());
    float sum_full = 0.0f;
    float sum_half = 0.0f;
    for (size_t i = 0; i < img_full.size(); ++i) {
        ASSERT_TRUE(std::isfinite(img_full[i]) && std::isfinite(img_half[i]));
        sum_full += img_full[i];
        sum_half += img_half[i];
    }
    EXPECT_GT(sum_full, sum_half * 1.5f) << "scaling_modifier=0.5 must visibly shrink rendered Gaussian footprint";
}

TEST(MathAuditFixes, BgSeparateAlphaCorrectionMatchesObsWeight) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;

    constexpr int kH = 2;
    constexpr int kW = 2;
    // Pixel 0: w=0.0 (dark floor, g_F=0.2, g_S=1.0)
    // Pixel 1: w=0.04 (ppisp=-4, grid=+1 => g_F=2*g_S)
    // Pixel 2: w=0.5
    // Pixel 3: w=1.0
    const std::vector<float> w_vec = {0.0f, 0.04f, 0.5f, 1.0f};
    const std::vector<float> gf_vec = {
        0.2f, 2.0f, 1.5f, 0.8f,
        0.1f, 2.0f, 1.0f, 0.6f,
        0.3f, 2.0f, 0.5f, 0.4f};
    const std::vector<float> gs_vec = {
        1.0f, 1.0f, 0.5f, 0.4f,
        1.0f, 1.0f, 0.5f, 0.3f,
        1.0f, 1.0f, 0.5f, 0.2f};
    const std::vector<float> bg_vec = {
        0.6f, 0.7f, 0.8f, 0.9f,
        0.5f, 0.6f, 0.7f, 0.8f,
        0.4f, 0.5f, 0.6f, 0.7f};

    Tensor gf = Tensor::from_vector(gf_vec, {3, kH, kW}, Device::CUDA);
    Tensor gs = Tensor::from_vector(gs_vec, {3, kH, kW}, Device::CUDA);
    Tensor bg = Tensor::from_vector(bg_vec, {3, kH, kW}, Device::CUDA);
    Tensor obs_w = Tensor::from_vector(w_vec, {kH, kW}, Device::CUDA);
    Tensor grad_alpha = Tensor::zeros({kH, kW}, Device::CUDA);

    launch_accumulate_bg_alpha_grad_correction(
        gf.ptr<float>(), gs.ptr<float>(), bg.ptr<float>(),
        grad_alpha.ptr<float>(), kH, kW, nullptr, obs_w.ptr<float>());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto corr = grad_alpha.cpu().to_vector();
    // Net background-alpha gradient inside rasterizer is corr[p] - <w[p] * gf[p], bg[p]>,
    // which MUST equal exact -w[p] * <gs[p], bg[p]> (zero leak at w=0, exact sign at w=0.04).
    for (int p = 0; p < kH * kW; ++p) {
        float dot_gf_bg = 0.0f;
        float dot_gs_bg = 0.0f;
        for (int c = 0; c < 3; ++c) {
            dot_gf_bg += gf_vec[c * 4 + p] * bg_vec[c * 4 + p];
            dot_gs_bg += gs_vec[c * 4 + p] * bg_vec[c * 4 + p];
        }
        const float net_bg_alpha_grad = corr[p] - w_vec[p] * dot_gf_bg;
        const float expected = -w_vec[p] * dot_gs_bg;
        EXPECT_NEAR(net_bg_alpha_grad, expected, 1e-6f) << "pixel=" << p;
    }
}

TEST(MathAuditFixes, EffectiveRankNeedleSymmetryAndScaleInvariance) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;
    using namespace geosun::splat::training::kernels;
    using namespace geosun::splat::training::losses;

    // 1. Active kernel (effective_rank.cuh via launch_gut_param_regularization):
    //    Row 0: symmetric needle (0, -9, -9) -> g[1] == g[2] and g[0]+g[1]+g[2] == 0
    //    Row 1: asymmetric needle (0, -9, -20) -> matches FP64 analytic derivative
    const Tensor log_scales = Tensor::from_vector(
        {0.0f, -9.0f, -9.0f,
         0.0f, -9.0f, -20.0f},
        {2, 3}, Device::CUDA);
    Tensor scales_grad = Tensor::zeros({2, 3}, Device::CUDA);
    Tensor sh0 = Tensor::zeros({2, 3}, Device::CUDA);
    Tensor sh0_grad = Tensor::zeros({2, 3}, Device::CUDA);
    Tensor erank_loss = Tensor::zeros({1}, Device::CUDA);

    launch_gut_param_regularization(
        log_scales.ptr<float>(), scales_grad.ptr<float>(),
        sh0.ptr<float>(), sh0_grad.ptr<float>(), 3, 2,
        1.0f, 0.0f, erank_loss.ptr<float>(), nullptr, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto g = scales_grad.cpu().to_vector();
    // Row 0: exact axis symmetry on (0, -9, -9)
    EXPECT_GT(g[0], 0.0f);
    EXPECT_LT(g[1], 0.0f);
    EXPECT_FLOAT_EQ(g[1], g[2]);
    EXPECT_NEAR(g[0] + g[1] + g[2], 0.0f, 1e-5f * std::abs(g[0]));

    // Row 1: compare against exact FP64 analytical gradient for (0, -9, -20), normalized by N=2.
    {
        const double q1 = std::exp(-18.0);
        const double q2 = std::exp(-40.0);
        const double mass = 1.0 + q1 + q2;
        const double p0 = 1.0 / mass, p1 = q1 / mass, p2 = q2 / mass;
        const double d_bar = p1 * (-18.0) + p2 * (-40.0);
        const double H = std::log1p(q1 + q2) - d_bar;
        const double rank = std::exp(H);
        const double gap = std::expm1(H) + 1.0e-5;
        const double dpen_dH = -rank / gap;
        const double exp_g0 = 0.5 * dpen_dH * (2.0 * p0 * d_bar);
        const double exp_g1 = 0.5 * dpen_dH * (2.0 * p1 * (d_bar + 18.0));
        EXPECT_NEAR(g[3], static_cast<float>(exp_g0), 1e-4f * static_cast<float>(std::abs(exp_g0)));
        EXPECT_NEAR(g[4], static_cast<float>(exp_g1), 1e-4f * static_cast<float>(std::abs(exp_g1)));
    }

    // 2. Active kernel extreme overflow edge case {2.0e38f, 0.0f, 0.0f}:
    //    2 * (0 - 2e38) = -inf while p = 0; must not produce 0 * -inf = NaN.
    {
        const Tensor extreme = Tensor::from_vector({2.0e38f, 0.0f, 0.0f}, {1, 3}, Device::CUDA);
        Tensor ext_grad = Tensor::zeros({1, 3}, Device::CUDA);
        Tensor ext_sh0 = Tensor::zeros({1, 3}, Device::CUDA);
        Tensor ext_sh0_grad = Tensor::zeros({1, 3}, Device::CUDA);
        Tensor ext_loss = Tensor::zeros({1}, Device::CUDA);
        launch_gut_param_regularization(
            extreme.ptr<float>(), ext_grad.ptr<float>(),
            ext_sh0.ptr<float>(), ext_sh0_grad.ptr<float>(), 3, 1,
            1.0f, 0.0f, ext_loss.ptr<float>(), nullptr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_TRUE(std::isfinite(ext_loss.cpu().to_vector()[0]));
        for (float v : ext_grad.cpu().to_vector()) {
            EXPECT_TRUE(std::isfinite(v));
        }
    }

    // 3. EffectiveRankRegularization::forward (effective_rank_regularization.cu):
    //    Isotropic spheres at small (-12), huge (+400), and extreme (+800 where exp(800)=+inf)
    //    with thin_scale_weight == 0.0f must NOT produce 0 * +inf = NaN; loss and grads must be 0.
    {
        const Tensor iso = Tensor::from_vector(
            {-12.0f, -12.0f, -12.0f,
             400.0f, 400.0f, 400.0f,
             800.0f, 800.0f, 800.0f},
            {3, 3}, Device::CUDA);
        Tensor iso_grad = Tensor::zeros({3, 3}, Device::CUDA);
        EffectiveRankRegularization::Params p{.erank_weight = 1.0f, .thin_scale_weight = 0.0f, .epsilon = 1e-7f};
        auto res = EffectiveRankRegularization::forward(iso, iso_grad, p);
        ASSERT_TRUE(res.has_value()) << res.error().detail();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const float loss_val = res->cpu().to_vector()[0];
        EXPECT_FLOAT_EQ(loss_val, 0.0f);
        for (float v : iso_grad.cpu().to_vector()) {
            EXPECT_TRUE(std::isfinite(v));
            EXPECT_FLOAT_EQ(v, 0.0f);
        }
    }
}

TEST(MathAuditFixes, PostprocessCompactionPreservesSphericalBeta) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr size_t kN = 8;
    std::vector<float> means(kN * 3, 0.0f), scales(kN * 3, -2.0f), rots(kN * 4, 0.0f),
        opac(kN, 1.0f), sh0(kN * 3, 0.3f);
    for (size_t i = 0; i < kN; ++i) {
        means[i * 3 + 0] = static_cast<float>(i);
        rots[i * 4 + 0] = 1.0f;
    }
    auto model = make_simple_splat(means, scales, rots, opac, sh0);
    std::vector<float> sb_vals(kN * 12);
    for (size_t i = 0; i < sb_vals.size(); ++i) {
        sb_vals[i] = 0.1f * static_cast<float>(i + 1);
    }
    model.set_sb_params(Tensor::from_vector(sb_vals, {kN, 12}, Device::CUDA), 2);

    MRNF mrnf(model);
    auto opt = param::OptimizationParameters::mrnf_defaults();
    opt.max_cap = 16;
    opt.sb_lobes = 2;
    mrnf.initialize(opt);

    const Tensor keep = Tensor::from_vector(std::vector<int>{1, 4, 6}, {3}, Device::CUDA).to(DataType::Int64);
    const auto status = compact_gaussians_for_postprocess(mrnf, opt, keep);
    ASSERT_TRUE(status.has_value()) << status.error().detail();

    const auto& compacted = mrnf.get_model();
    ASSERT_EQ(compacted.size(), 3u);
    ASSERT_TRUE(compacted.has_spherical_beta());
    EXPECT_EQ(compacted.get_sb_lobes(), 2);
    const auto got_sb = compacted.sb_params().cpu().contiguous().to_vector();
    ASSERT_EQ(got_sb.size(), 3u * 12u);
    const std::array<size_t, 3> kept = {1, 4, 6};
    for (size_t r = 0; r < 3; ++r) {
        for (size_t c = 0; c < 12; ++c) {
            const float expected = sb_vals[kept[r] * 12 + c];
            EXPECT_NEAR(got_sb[r * 12 + c], expected, std::max(1e-3f, 1e-3f * std::fabs(expected)));
        }
    }
}

TEST(MathAuditFixes, PPISPOverrideResetDeserializeAndGammaMultiplier) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    PPISP ppisp(100);
    ppisp.register_frame(0, 0);
    ppisp.finalize();

    const Tensor rgb = Tensor::full({3, 8, 8}, 0.4f, Device::CUDA);
    const auto neutral_before = ppisp.apply_with_exposure(rgb, 0, 0.0f).cpu().contiguous().to_vector();

    // Pollute with strong color override, then verify apply_with_exposure resets override_color_.
    PPISPRenderOverrides ov{};
    ov.wb_temperature = 0.5f;
    ov.color_red_x = 0.4f;
    const auto tinted = ppisp.apply_with_exposure_and_overrides(rgb, 0, 0.0f, ov).cpu().contiguous().to_vector();
    const auto neutral_after = ppisp.apply_with_exposure(rgb, 0, 0.0f).cpu().contiguous().to_vector();

    float tint_diff = 0.0f;
    float reset_diff = 0.0f;
    for (size_t i = 0; i < neutral_before.size(); ++i) {
        tint_diff = std::max(tint_diff, std::abs(tinted[i] - neutral_before[i]));
        reset_diff = std::max(reset_diff, std::abs(neutral_after[i] - neutral_before[i]));
    }
    EXPECT_GT(tint_diff, 1e-2f);
    EXPECT_LT(reset_diff, 1e-6f) << "override_color_ leaked into subsequent apply_with_exposure";

    // Full serialize/deserialize & inference serialize/deserialize must allocate override_* buffers.
    {
        std::stringstream ss;
        ppisp.serialize(ss);
        PPISP restored(100);
        restored.deserialize(ss);
        const auto out_exp = restored.apply_with_exposure(rgb, 0, 0.5f).cpu().contiguous().to_vector();
        ASSERT_FALSE(out_exp.empty());
        for (float v : out_exp) {
            EXPECT_TRUE(std::isfinite(v));
        }

        // gamma_multiplier <= 0 must stay finite (no NaN from log(<=0)).
        PPISPRenderOverrides neg_gamma{};
        neg_gamma.gamma_multiplier = 0.0f;
        const auto out_neg = restored.apply_with_exposure_and_overrides(rgb, 0, 0.0f, neg_gamma).cpu().contiguous().to_vector();
        for (float v : out_neg) {
            EXPECT_TRUE(std::isfinite(v));
        }
    }
    {
        std::stringstream ss;
        ppisp.serialize_inference(ss);
        PPISP inf_restored(100);
        inf_restored.deserialize_inference(ss);
        const auto out_inf = inf_restored.apply_with_exposure(rgb, 0, 0.0f).cpu().contiguous().to_vector();
        ASSERT_FALSE(out_inf.empty());
        for (float v : out_inf) {
            EXPECT_TRUE(std::isfinite(v));
        }
    }
}

TEST(MathAuditFixes, SogRobustnessAndAlphaOneRoundTrip) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;
    using namespace geosun::splat::io;

    ScopedTempDir tmp("sog");
    constexpr size_t kN = 16;
    std::vector<float> means(kN * 3, 0.0f);
    std::vector<float> scales(kN * 3, -2.5f);
    std::vector<float> rots(kN * 4, 0.0f);
    std::vector<float> opac(kN, 2.0f);
    std::vector<float> sh0(kN * 3, 0.2f);
    for (size_t i = 0; i < kN; ++i) {
        means[i * 3 + 0] = static_cast<float>(i) * 0.1f;
        means[i * 3 + 1] = -static_cast<float>(i) * 0.05f;
        means[i * 3 + 2] = 3.0f; // Constant Z axis (zero span)
        scales[i * 3 + 0] = -3.0f + 0.1f * static_cast<float>(i);
        rots[i * 4 + 0] = 1.0f;
    }
    // Row 0: zero-norm quaternion, +inf mean, NaN opacity; Row 1: NaN scale & sh0; Rows 2..N-1: alpha == 1 (1/255)
    means[0 * 3 + 0] = std::numeric_limits<float>::infinity();
    opac[0] = std::numeric_limits<float>::quiet_NaN();
    rots[0] = 0.0f;
    scales[1 * 3 + 0] = std::numeric_limits<float>::quiet_NaN();
    sh0[1 * 3 + 0] = std::numeric_limits<float>::quiet_NaN();
    const double p1 = 1.0 / 255.0;
    const float logit_alpha1 = static_cast<float>(std::log(p1 / (1.0 - p1)));
    for (size_t i = 2; i < kN; ++i) {
        opac[i] = logit_alpha1;
    }

    auto model = make_simple_splat(means, scales, rots, opac, sh0);
    auto loader = Loader::create();

    for (const bool fast_webp : {false, true}) {
        for (const int iters : {0, 4}) {
            const fs::path sog_path =
                tmp.path / ("robust_iter" + std::to_string(iters) + (fast_webp ? "_fast.sog" : ".sog"));
            SogEncodeOptions opts{};
            opts.output_path = sog_path;
            opts.kmeans_iterations = iters;
            opts.use_gpu = false;
            opts.fast_webp = fast_webp;
            auto sink = make_sog_archive(sog_path);
            const auto save_res = encode_sog(model, opts, *sink);
            ASSERT_TRUE(save_res.has_value()) << save_res.error().format();

            const auto load_res = loader->load(sog_path);
            ASSERT_TRUE(load_res.has_value()) << load_res.error().format();
            const auto& loaded = *std::get<std::shared_ptr<SplatData>>(load_res->data);
            ASSERT_EQ(loaded.size(), kN);

            const auto loaded_means = loaded.means().cpu().contiguous().to_vector();
            for (float m : loaded_means) {
                ASSERT_TRUE(std::isfinite(m));
            }

            const auto loaded_opac = loaded.opacity_raw().cpu().contiguous().to_vector();
            int alpha1_ok = 0;
            for (float lo : loaded_opac) {
                ASSERT_TRUE(std::isfinite(lo));
                const float sig = 1.0f / (1.0f + std::exp(-lo));
                if (std::abs(sig - static_cast<float>(p1)) < 5e-4f) {
                    ++alpha1_ok;
                }
            }
            EXPECT_GE(alpha1_ok, static_cast<int>(kN - 2))
                << "alpha=1 splats must decode near 1/255 instead of collapsing to 1e-5";

            const auto loaded_scales = loaded.scaling_raw().cpu().contiguous().to_vector();
            float s_min = loaded_scales[0], s_max = loaded_scales[0];
            for (float s : loaded_scales) {
                ASSERT_TRUE(std::isfinite(s));
                s_min = std::min(s_min, s);
                s_max = std::max(s_max, s);
            }
            EXPECT_GT(s_max - s_min, 0.5f)
                << "iterations=" << iters << " fast_webp=" << fast_webp << " must not collapse all labels to min";
        }
    }
}

TEST(MathAuditFixes, AdamExtendStateByGatherPreservesMomentumAcrossBlocks) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    // 260 rows => block 0 full (256), block 1 partial tail (4 rows).
    // Gather 300 rows from block 0 => updates partial tail block 1 AND populates new block 2!
    constexpr size_t kOldN = 260;
    constexpr size_t kNewN = 300;
    std::vector<float> means(kOldN * 3, 0.0f), scales(kOldN * 3, -2.0f), rots(kOldN * 4, 0.0f),
        opac(kOldN, 0.5f), sh0(kOldN * 3, 0.2f);
    for (size_t i = 0; i < kOldN; ++i) {
        means[i * 3 + 0] = static_cast<float>(i) * 0.01f;
        rots[i * 4 + 0] = 1.0f;
    }
    auto model = make_simple_splat(means, scales, rots, opac, sh0);

    AdamConfig cfg{};
    cfg.lr = 0.01f;
    cfg.beta1 = 0.9f;
    cfg.beta2 = 0.999f;
    cfg.eps = 1e-15f;
    AdamOptimizer opt(model, cfg);
    opt.allocate_gradients(kOldN + kNewN);

    // Build heterogeneous momentum: block 0 (rows 0..255) gets grad = 1.0,
    // partial tail block 1 (rows 256..259) gets grad = 5.0 so Pass 1->Pass 2 race or
    // tail-row scale-reencoding bugs immediately show up.
    std::vector<float> grad_init(kOldN, 1.0f);
    for (size_t i = 256; i < kOldN; ++i) {
        grad_init[i] = 5.0f;
    }
    opt.get_grad(ParamType::Opacity).copy_from(Tensor::from_vector(grad_init, {kOldN, 1}, Device::CUDA));
    opt.step(1);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    // Gather from BOTH block 0 (indices 0..31) and partial tail block 1 (indices 256..259):
    // - k = 0..251 land in partial tail block 1 (rows 260..511), with k=0 from row 0 and k=1 from row 256!
    // - k = 252..299 land in new block 2 (rows 512..559), with k=252 from row 0 and k=253 from row 256!
    std::vector<int> idx_v(kNewN);
    for (size_t k = 0; k < kNewN; ++k) {
        idx_v[k] = (k % 2 == 0) ? static_cast<int>((k / 2) % 32) : static_cast<int>(256 + ((k / 2) % 4));
    }
    const Tensor indices = Tensor::from_vector(idx_v, {kNewN}, Device::CUDA).to(DataType::Int64);

    // Grow opacity param + gather optimizer state into partial block 1 & new block 2.
    model.opacity_raw() = Tensor::cat({model.opacity_raw(), model.opacity_raw().index_select(0, indices)}, 0);
    opt.extend_state_by_gather(ParamType::Opacity, indices);

    const auto before = model.opacity_raw().cpu().contiguous().to_vector();
    // Zero-gradient step: gathered rows & re-encoded tail rows must match their source rows' deltas.
    opt.zero_grad(1);
    opt.step(2);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto after = model.opacity_raw().cpu().contiguous().to_vector();

    const float ref_delta_b0 = before[0] - after[0];
    const float ref_delta_tail = before[256] - after[256];
    ASSERT_GT(ref_delta_b0, 1e-4f);
    ASSERT_GT(ref_delta_tail, 1e-4f);
    // Partial tail block 1 gathered rows (row 260 from row 0, row 261 from row 256).
    EXPECT_NEAR(before[260] - after[260], ref_delta_b0, 5e-4f);
    EXPECT_NEAR(before[261] - after[261], ref_delta_tail, 5e-4f);
    // New block 2 gathered rows (row 512 from row 0, row 513 from row 256).
    EXPECT_NEAR(before[512] - after[512], ref_delta_b0, 5e-4f);
    EXPECT_NEAR(before[513] - after[513], ref_delta_tail, 5e-4f);
}

TEST(MathAuditFixes, AdamCropboxFreezeLeavesParamsAndSbUnchanged) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    // 2 splats with 1 Spherical Beta lobe (6 floats/row: R, G, B, theta, phi, beta).
    // Row 0 is damped (cropbox_lr_scale = 0.0 -> frozen); row 1 is active.
    // Give row 0 beta = 0.1 < sb_min_beta = 0.5 and non-zero RGB with strong color/chroma reg
    // so any accidental apply_lobe_updates execution on frozen splats would immediately modify row 0!
    auto model = make_simple_splat(
        {0.0f, 0.0f, 2.0f, 1.0f, 0.0f, 2.0f},
        {-2.0f, -2.0f, -2.0f, -2.0f, -2.0f, -2.0f},
        {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f},
        {0.5f, 0.5f},
        {0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f});
    model.set_sb_params(
        Tensor::from_vector(
            {0.8f, -0.4f, 0.2f, 0.5f, 0.5f, 0.1f,
             0.8f, -0.4f, 0.2f, 0.5f, 0.5f, 0.1f},
            {2, 6}, Device::CUDA),
        1);

    AdamConfig cfg{};
    cfg.lr = 0.05f;
    cfg.beta1 = 0.9f;
    cfg.beta2 = 0.999f;
    cfg.eps = 1e-8f;
    AdamOptimizer opt(model, cfg);
    opt.allocate_gradients(4);
    opt.set_param_lr(ParamType::SbParams, 0.05);
    opt.set_sb_constraints(/*start_iter=*/1, /*min_beta=*/0.5f, /*color_reg=*/0.5f, /*chroma_reg=*/0.5f);
    opt.set_crop_damping_mask(Tensor::from_vector(std::vector<bool>{true, false}, {2}, Device::CUDA));
    opt.set_cropbox_lr_scale(0.0f);

    const auto means_before = model.means().cpu().contiguous().to_vector();
    const auto opac_before = model.opacity_raw().cpu().contiguous().to_vector();
    const auto sb_before = model.sb_params().cpu().contiguous().to_vector();

    opt.get_grad(ParamType::Means).fill_(1.0f);
    opt.get_grad(ParamType::Opacity).fill_(1.0f);
    opt.get_grad(ParamType::SbParams).fill_(1.0f);
    opt.step(1);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto means_after = model.means().cpu().contiguous().to_vector();
    const auto opac_after = model.opacity_raw().cpu().contiguous().to_vector();
    const auto sb_after = model.sb_params().cpu().contiguous().to_vector();

    // Row 0 (frozen): bitwise unchanged across means, opacity, and SB params (no decay, no beta clamp).
    for (int c = 0; c < 3; ++c) {
        EXPECT_FLOAT_EQ(means_after[c], means_before[c]);
    }
    EXPECT_FLOAT_EQ(opac_after[0], opac_before[0]);
    for (int c = 0; c < 6; ++c) {
        EXPECT_FLOAT_EQ(sb_after[c], sb_before[c]) << "frozen SB channel=" << c;
    }

    // Row 1 (active): moved and beta clamped to >= 0.5.
    EXPECT_NE(means_after[3], means_before[3]);
    EXPECT_NE(opac_after[1], opac_before[1]);
    EXPECT_GE(sb_after[6 + 5], 0.5f);
}

TEST(MathAuditFixes, TensorNonContiguousBoolReduceAndUnalignedFloat4) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;

    // 1. Non-contiguous multi-axis Bool reduction along {0, 2} on [2, 3, 4]:
    //    b=0: all true; b=1: mixed true/false; b=2: all false.
    std::vector<bool> h_bool(2 * 3 * 4, false);
    for (int a = 0; a < 2; ++a) {
        for (int c = 0; c < 4; ++c) {
            h_bool[(a * 3 + 0) * 4 + c] = true;
        }
    }
    h_bool[(1 * 3 + 1) * 4 + 2] = true;
    Tensor t_bool = Tensor::from_vector(h_bool, {2, 3, 4}, Device::CUDA);

    const std::array<int, 2> axes{0, 2};
    const auto any_out = t_bool.any(axes, false).cpu().to_vector_bool();
    const auto all_out = t_bool.all(axes, false).cpu().to_vector_bool();
    ASSERT_EQ(any_out.size(), 3u);
    ASSERT_EQ(all_out.size(), 3u);
    EXPECT_EQ(any_out[0], true);
    EXPECT_EQ(any_out[1], true);
    EXPECT_EQ(any_out[2], false);
    EXPECT_EQ(all_out[0], true);
    EXPECT_EQ(all_out[1], false);
    EXPECT_EQ(all_out[2], false);

    // 2. Unaligned (offset by 1 float = 4 bytes) slice hitting scale_inplace, cdist L2 (D=128),
    //    and medium-segment warp reductions (segment_size = 64).
    std::vector<float> buf(3 * 128 + 1, 1.0f);
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<float>(i % 7) + 1.0f;
    }
    Tensor base = Tensor::from_vector(buf, {buf.size()}, Device::CUDA);
    Tensor unaligned = base.slice(0, 1, 1 + 2 * 128);
    unaligned.mul_(2.0f);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    Tensor mat = unaligned.view({2, 128});
    Tensor dists = mat.cdist(mat, 2.0f);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto d_vec = dists.cpu().to_vector();
    ASSERT_EQ(d_vec.size(), 4u);
    EXPECT_NEAR(d_vec[0], 0.0f, 1e-4f);
    EXPECT_NEAR(d_vec[3], 0.0f, 1e-4f);

    Tensor segs = base.slice(0, 1, 1 + 4 * 64).view({4, 64});
    const auto seg_host = segs.cpu().contiguous().to_vector();
    const auto seg_sum = segs.sum({1}).cpu().to_vector();
    const auto seg_mean = segs.mean({1}).cpu().to_vector();
    const auto seg_max = segs.max({1}).cpu().to_vector();
    const auto seg_min = segs.min({1}).cpu().to_vector();
    // Small positive values for unaligned prod reduction (avoid float overflow on 64 terms).
    std::vector<float> prod_buf(4 * 64 + 1, 1.0f);
    for (size_t i = 1; i < prod_buf.size(); ++i) {
        prod_buf[i] = (i % 8 == 0) ? 1.5f : 1.0f;
    }
    Tensor prod_base = Tensor::from_vector(prod_buf, {prod_buf.size()}, Device::CUDA);
    Tensor prod_segs = prod_base.slice(0, 1, 1 + 4 * 64).view({4, 64});
    const auto seg_prod = prod_segs.prod({1}).cpu().to_vector();
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    ASSERT_EQ(seg_sum.size(), 4u);
    ASSERT_EQ(seg_mean.size(), 4u);
    ASSERT_EQ(seg_max.size(), 4u);
    ASSERT_EQ(seg_min.size(), 4u);
    ASSERT_EQ(seg_prod.size(), 4u);
    for (size_t r = 0; r < 4; ++r) {
        double ref_sum = 0.0;
        float ref_max = -std::numeric_limits<float>::infinity();
        float ref_min = std::numeric_limits<float>::infinity();
        double ref_prod = 1.0;
        for (size_t c = 0; c < 64; ++c) {
            const float v = seg_host[r * 64 + c];
            ref_sum += v;
            ref_max = std::max(ref_max, v);
            ref_min = std::min(ref_min, v);
            ref_prod *= prod_buf[1 + r * 64 + c];
        }
        EXPECT_NEAR(seg_sum[r], static_cast<float>(ref_sum), 1e-3f);
        EXPECT_NEAR(seg_mean[r], static_cast<float>(ref_sum / 64.0), 1e-4f);
        EXPECT_FLOAT_EQ(seg_max[r], ref_max);
        EXPECT_FLOAT_EQ(seg_min[r], ref_min);
        EXPECT_NEAR(seg_prod[r], static_cast<float>(ref_prod), 1e-3f * static_cast<float>(ref_prod));
    }
}

TEST(MathAuditFixes, WarmupExponentialLRStep0AndZeroStartFactor) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    auto model = make_simple_splat({0, 0, 1}, {-2, -2, -2}, {1, 0, 0, 0}, {0.5f}, {0.1f, 0.1f, 0.1f});
    AdamConfig cfg{};
    cfg.lr = 0.01f;
    AdamOptimizer opt(model, cfg);
    opt.set_param_lr(ParamType::Means, 0.01);
    opt.set_param_lr(ParamType::Scaling, 0.005);

    // Start factor = 0.0 must apply at step 0 and ramp cleanly without 0/0 NaN.
    WarmupExponentialLR sched(opt, 0.5, 4, 0.0, {ParamType::Means, ParamType::Scaling});
    EXPECT_DOUBLE_EQ(opt.get_lr(), 0.0);
    EXPECT_DOUBLE_EQ(opt.get_param_lr(ParamType::Means), 0.0);
    EXPECT_DOUBLE_EQ(opt.get_param_lr(ParamType::Scaling), 0.0);

    // Serialize at step 0 when optimizer LRs are 0.0, then resume into a fresh scheduler:
    // per-param initial LRs must survive round-trip instead of locking at 0.0 permanently.
    {
        std::stringstream ss;
        sched.serialize(ss);

        auto model2 = make_simple_splat({0, 0, 1}, {-2, -2, -2}, {1, 0, 0, 0}, {0.5f}, {0.1f, 0.1f, 0.1f});
        AdamConfig cfg2{};
        cfg2.lr = 0.0f;
        AdamOptimizer opt2(model2, cfg2);
        opt2.set_param_lr(ParamType::Means, 0.0);
        opt2.set_param_lr(ParamType::Scaling, 0.0);
        WarmupExponentialLR restored(opt2, 0.9, 1, 1.0, {});
        restored.deserialize(ss);

        restored.step(); // step 1/4 -> 0.25x
        EXPECT_NEAR(opt2.get_param_lr(ParamType::Means), 0.0025, 1e-12);
        EXPECT_NEAR(opt2.get_param_lr(ParamType::Scaling), 0.00125, 1e-12);
        restored.step();
        restored.step();
        restored.step(); // step 4/4 -> 1.0x
        EXPECT_NEAR(opt2.get_param_lr(ParamType::Means), 0.01, 1e-12);
        EXPECT_NEAR(opt2.get_param_lr(ParamType::Scaling), 0.005, 1e-12);
        restored.step(); // step 5 -> 0.5x decay
        EXPECT_NEAR(opt2.get_param_lr(ParamType::Means), 0.005, 1e-12);
        EXPECT_NEAR(opt2.get_param_lr(ParamType::Scaling), 0.0025, 1e-12);
    }

    sched.step(); // step 1/4 -> 0.25x
    EXPECT_NEAR(opt.get_param_lr(ParamType::Means), 0.0025, 1e-12);
    EXPECT_NEAR(opt.get_param_lr(ParamType::Scaling), 0.00125, 1e-12);

    sched.step();
    sched.step();
    sched.step(); // step 4/4 -> 1.0x
    EXPECT_NEAR(opt.get_param_lr(ParamType::Means), 0.01, 1e-12);
    EXPECT_NEAR(opt.get_param_lr(ParamType::Scaling), 0.005, 1e-12);

    sched.step(); // step 5 -> 0.5x decay
    EXPECT_NEAR(opt.get_param_lr(ParamType::Means), 0.005, 1e-12);
    EXPECT_NEAR(opt.get_param_lr(ParamType::Scaling), 0.0025, 1e-12);
}

TEST(MathAuditFixes, FallbackForwardMaskedTileNoDeadlockAndNaNOpacityCulled) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;

    // Non-16-aligned 20x19 image => 2x2 tiles with partial border tiles.
    // Pass masks = {false, true, false, false} and ring_width > 0 (forces fallback fwd_kernel).
    // Include one NaN-opacity splat and one extreme thin-scale (-60) splat alongside a normal splat.
    constexpr uint32_t kW = 20;
    constexpr uint32_t kH = 19;
    constexpr uint32_t kTileSize = 16;
    constexpr uint32_t kN = 3;

    const Tensor means = Tensor::from_vector(
        {0.0f, 0.0f, 3.0f,
         0.5f, 0.0f, 3.0f,
         0.0f, 0.0f, 3.0f},
        {kN, 3}, Device::CUDA);
    const Tensor quats = Tensor::from_vector(
        {1.0f, 0.0f, 0.0f, 0.0f,
         1.0f, 0.0f, 0.0f, 0.0f,
         1.0f, 0.0f, 0.0f, 0.0f},
        {kN, 4}, Device::CUDA);
    const Tensor scales = Tensor::from_vector(
        {-1.5f, -1.5f, -1.5f,
         -1.5f, -1.5f, -1.5f,
         -60.0f, -1.5f, -1.5f},
        {kN, 3}, Device::CUDA);
    const Tensor opacities = Tensor::from_vector(
        {std::numeric_limits<float>::quiet_NaN(), 2.0f, 2.0f},
        {kN}, Device::CUDA);
    const Tensor colors = Tensor::from_vector(
        {1.0f, 0.0f, 0.0f,
         0.0f, 1.0f, 0.0f,
         0.0f, 0.0f, 1.0f},
        {1, kN, 3}, Device::CUDA);
    const Tensor viewmat = Tensor::eye(4, Device::CUDA);
    const Tensor K = Tensor::from_vector(
        {20.0f, 0.0f, 10.0f,
         0.0f, 20.0f, 9.5f,
         0.0f, 0.0f, 1.0f},
        {3, 3}, Device::CUDA);
    const Tensor bg = Tensor::from_vector({0.1f, 0.2f, 0.3f}, {3}, Device::CUDA);
    const Tensor masks = Tensor::from_vector(std::vector<bool>{false, true, false, false}, {2, 2}, Device::CUDA);

    // 1. Projection must cull the NaN-opacity splat (radius == 0).
    Tensor radii = Tensor::empty({1, kN, 2}, Device::CUDA, DataType::Int32);
    Tensor means2d = Tensor::empty({1, kN, 2}, Device::CUDA);
    Tensor depths = Tensor::empty({1, kN}, Device::CUDA);
    Tensor conics = Tensor::empty({1, kN, 3}, Device::CUDA);
    Tensor compensations = Tensor::empty({1, kN}, Device::CUDA);
    Tensor dilations = Tensor::empty({1, kN}, Device::CUDA);
    UnscentedTransformParameters ut{};
    gsplat_lfs::projection_ut_3dgs_fused(
        means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(), opacities.ptr<float>(),
        viewmat.ptr<float>(), nullptr, K.ptr<float>(),
        1u, kN, kW, kH, 0.3f, 0.01f, 1000.0f, 0.0f, false,
        ::CameraModelType::PINHOLE, ut, ::ShutterType::GLOBAL,
        nullptr, nullptr, nullptr,
        radii.ptr<int32_t>(), means2d.ptr<float>(), depths.ptr<float>(),
        conics.ptr<float>(), compensations.ptr<float>(), dilations.ptr<float>(), nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto h_radii = radii.cpu().to_vector_int();
    EXPECT_EQ(h_radii[0], 0);
    EXPECT_EQ(h_radii[1], 0);

    // 2. Fallback forward kernel with partial border tiles and masks = {false, true, false, false}
    //    (ring_width > 0 selects the fallback kernel; tile 2 and 3 are masked partial border tiles).
    const Tensor tile_offsets = Tensor::from_vector(
        std::vector<int32_t>{0, 3, 6, 9, 12}, {5}, Device::CUDA);
    const Tensor flatten_ids = Tensor::from_vector(
        std::vector<int32_t>{0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2}, {12}, Device::CUDA);
    Tensor render_colors = Tensor::empty({1, 3, kH, kW}, Device::CUDA);
    Tensor render_alphas = Tensor::full({1, kH, kW}, 99.0f, Device::CUDA);
    Tensor last_ids = Tensor::full({1, kH, kW}, 99, Device::CUDA, DataType::Int32);

    gsplat_lfs::rasterize_to_pixels_from_world_3dgs_fwd(
        means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(),
        colors.ptr<float>(), opacities.ptr<float>(),
        bg.ptr<float>(), nullptr, masks.ptr<bool>(),
        nullptr, nullptr,
        1u, kN, 12u, 3u, kW, kH, kTileSize,
        viewmat.ptr<float>(), nullptr, K.ptr<float>(),
        ::CameraModelType::PINHOLE, ut, ::ShutterType::GLOBAL,
        nullptr, nullptr, nullptr,
        tile_offsets.ptr<int32_t>(), flatten_ids.ptr<int32_t>(),
        render_colors.ptr<float>(), render_alphas.ptr<float>(), last_ids.ptr<int32_t>(),
        nullptr, {}, nullptr, {}, nullptr, nullptr, nullptr, 0.05f);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    // Masked tile pixels (both tile 0 full and tile 3 partial border) must have alpha == 0 and last_id == -1.
    const auto h_alpha = render_alphas.cpu().to_vector();
    const auto h_last = last_ids.cpu().to_vector_int();
    EXPECT_FLOAT_EQ(h_alpha[0], 0.0f);
    EXPECT_EQ(h_last[0], -1);
    const size_t corner_pix = static_cast<size_t>(kH - 1) * kW + (kW - 1);
    EXPECT_FLOAT_EQ(h_alpha[corner_pix], 0.0f);
    EXPECT_EQ(h_last[corner_pix], -1);
    // Unmasked tile 1 (pixel (16, 0)) must stay finite with neither NaN->0.999 red blob (splat 0)
    // nor thin-scale overflow->NaN->0.999 blue blob (splat 2).
    const auto h_rgb = render_colors.cpu().to_vector();
    for (float c : h_rgb) {
        EXPECT_TRUE(std::isfinite(c));
    }
    EXPECT_LT(h_rgb[0 * kH * kW + 16], 0.5f) << "NaN-opacity red splat 0 must not render as solid alpha=0.999";
    EXPECT_LT(h_rgb[2 * kH * kW + 16], 0.4f) << "Extreme thin-scale blue splat 2 must not overflow to alpha=0.999";

    // 3. Backward dual kernel (CDIM=3) with NaN opacity & thin-scale splat:
    //    all gradients must remain finite and NaN-opacity splat 0 must receive zero gradient.
    const Tensor v_colors_in = Tensor::full({1, 3, kH, kW}, 1.0f, Device::CUDA);
    const Tensor v_alphas_in = Tensor::full({1, kH, kW}, 0.25f, Device::CUDA);
    Tensor v_means = Tensor::zeros({kN, 3}, Device::CUDA);
    Tensor v_quats = Tensor::zeros({kN, 4}, Device::CUDA);
    Tensor v_scales = Tensor::zeros({kN, 3}, Device::CUDA);
    Tensor v_colors = Tensor::zeros({1, kN, 3}, Device::CUDA);
    Tensor v_opacities = Tensor::zeros({1, kN}, Device::CUDA);

    gsplat_lfs::rasterize_to_pixels_from_world_3dgs_bwd(
        means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(),
        colors.ptr<float>(), opacities.ptr<float>(),
        bg.ptr<float>(), nullptr, masks.ptr<bool>(),
        nullptr, nullptr,
        1u, kN, 12u, 3u, kW, kH, kTileSize,
        viewmat.ptr<float>(), nullptr, K.ptr<float>(),
        ::CameraModelType::PINHOLE, ut, ::ShutterType::GLOBAL,
        nullptr, nullptr, nullptr,
        tile_offsets.ptr<int32_t>(), flatten_ids.ptr<int32_t>(),
        render_alphas.ptr<float>(), last_ids.ptr<int32_t>(),
        v_colors_in.ptr<float>(), v_alphas_in.ptr<float>(),
        v_means.ptr<float>(), v_quats.ptr<float>(), v_scales.ptr<float>(),
        v_colors.ptr<float>(), v_opacities.ptr<float>(),
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    for (const auto& grad_t : {v_means, v_quats, v_scales, v_colors, v_opacities}) {
        for (float gv : grad_t.cpu().contiguous().to_vector()) {
            EXPECT_TRUE(std::isfinite(gv));
        }
    }
    const auto h_v_opac = v_opacities.cpu().to_vector();
    EXPECT_FLOAT_EQ(h_v_opac[0], 0.0f) << "NaN-opacity splat 0 must contribute zero opacity gradient in backward";
}
