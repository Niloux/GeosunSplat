/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/cuda/mask_normalization.hpp"
#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "io/exporter.hpp"
#include "io/formats/sogs.hpp"
#include "io/loader.hpp"
#include "training/components/background_sh.hpp"
#include "training/components/bilateral_grid.hpp"
#include "training/components/camera_veiling_glare.hpp"
#include "training/components/ppisp.hpp"
#include "training/components/rolling_shutter.hpp"
#include "training/kernels/background_sh_math.hpp"
#include "training/kernels/camera_veiling_glare.cuh"
#include "training/kernels/depth_loss.hpp"
#include "training/kernels/gut_regularization.cuh"
#include "training/kernels/normal_loss.hpp"
#include "training/optimizer/adam_optimizer.hpp"
#include "training/optimizer/scheduler.hpp"
#include "training/rasterization/gsplat/GeometryFeatures.h"
#include "training/rasterization/gsplat/Ops.h"
#include "training/rasterization/gsplat/Projection.h"
#include "training/rasterization/gsplat/Rasterization.h"
#include "training/rasterization/gsplat_rasterizer.hpp"
#include "training/strategies/mrnf.hpp"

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
    EXPECT_LT(reset_diff, 1e-6f) << "color override leaked into subsequent apply_with_exposure";

    // Concurrent-style non-blocking stream isolation: back-to-back calls on distinct
    // cudaStreamNonBlocking streams must not race on shared mutable override buffers.
    {
        cudaStream_t s1 = nullptr;
        cudaStream_t s2 = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), cudaSuccess);
        ASSERT_EQ(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking), cudaSuccess);
        std::vector<float> v1, v2;
        {
            Tensor out_s1, out_s2;
            {
                geosun::splat::core::CUDAStreamGuard guard1(s1);
                out_s1 = ppisp.apply_with_exposure_and_overrides(rgb, 0, 0.0f, ov);
            }
            {
                geosun::splat::core::CUDAStreamGuard guard2(s2);
                out_s2 = ppisp.apply_with_exposure(rgb, 0, 0.0f);
            }
            ASSERT_EQ(cudaStreamSynchronize(s1), cudaSuccess);
            ASSERT_EQ(cudaStreamSynchronize(s2), cudaSuccess);
            v1 = out_s1.cpu().contiguous().to_vector();
            v2 = out_s2.cpu().contiguous().to_vector();
        }
        ASSERT_EQ(cudaStreamSynchronize(s1), cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(s2), cudaSuccess);
        ASSERT_EQ(cudaStreamDestroy(s1), cudaSuccess);
        ASSERT_EQ(cudaStreamDestroy(s2), cudaSuccess);
        ASSERT_EQ(v1.size(), tinted.size());
        ASSERT_EQ(v2.size(), neutral_before.size());
        for (size_t i = 0; i < v1.size(); ++i) {
            EXPECT_NEAR(v1[i], tinted[i], 1e-6f);
            EXPECT_NEAR(v2[i], neutral_before[i], 1e-6f);
        }
    }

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

TEST(MathAuditFixes, RollingShutterNormalDerotationAndExactRodrigues) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    // 1) Exact SO(3) Rodrigues vector rotation preserves Euclidean norm at high 3-axis rotation.
    const std::array<float, 3> rot_3axis = {0.125f, 0.125f, 0.125f};
    const std::array<float, 3> v_in = {1.3f, -0.7f, 2.4f};
    const auto v_rot = rolling_shutter_rotate_vector(rot_3axis, v_in);
    const float norm_in = std::sqrt(v_in[0] * v_in[0] + v_in[1] * v_in[1] + v_in[2] * v_in[2]);
    const float norm_rot = std::sqrt(v_rot[0] * v_rot[0] + v_rot[1] * v_rot[1] + v_rot[2] * v_rot[2]);
    EXPECT_NEAR(norm_rot, norm_in, 1.0e-5f);
    // Inverse rotation recovers v_in exactly.
    const auto v_back = rolling_shutter_rotate_vector({-rot_3axis[0], -rot_3axis[1], -rot_3axis[2]}, v_rot);
    for (int k = 0; k < 3; ++k) {
        EXPECT_NEAR(v_back[k], v_in[k], 1.0e-5f);
    }

    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }

    // 2) GPU scanline de-rotation recovers reference-frame normals across tiled rows & preserves (0,0,0) sentinels.
    constexpr int kW = 16;
    constexpr int kH = 16;
    constexpr int kFullH = 64;
    constexpr int kTileY0 = 24;
    const std::array<float, 3> w = {0.22f, -0.15f, 0.10f};
    const std::array<float, 3> n_ref = {0.24f, -0.36f, -0.9015542f};
    std::vector<float> src_chw(static_cast<size_t>(3 * kH * kW), 0.0f);
    const size_t npix = static_cast<size_t>(kH * kW);
    for (int y = 0; y < kH; ++y) {
        const float s = (static_cast<float>(y + kTileY0) + 0.5f) / static_cast<float>(kFullH) - 0.5f;
        const auto n_inst = rolling_shutter_rotate_vector({s * w[0], s * w[1], s * w[2]}, n_ref);
        for (int x = 0; x < kW; ++x) {
            if (x == 0 && y == 0) {
                continue; // keep (0, 0, 0) invalid sentinel
            }
            const size_t idx = static_cast<size_t>(y * kW + x);
            src_chw[0 * npix + idx] = n_inst[0];
            src_chw[1 * npix + idx] = n_inst[1];
            src_chw[2 * npix + idx] = n_inst[2];
        }
    }
    auto src = Tensor::from_vector(src_chw, {3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA);
    auto dst = Tensor::empty(src.shape(), Device::CUDA, DataType::Float32);
    kernels::launch_derotate_rolling_shutter_normals(
        src.ptr<float>(), dst.ptr<float>(), kW, kH, w[0], w[1], w[2], true, kFullH, kTileY0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto out = dst.cpu().contiguous().to_vector();
    EXPECT_FLOAT_EQ(out[0 * npix + 0], 0.0f);
    EXPECT_FLOAT_EQ(out[1 * npix + 0], 0.0f);
    EXPECT_FLOAT_EQ(out[2 * npix + 0], 0.0f);
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            if (x == 0 && y == 0)
                continue;
            const size_t idx = static_cast<size_t>(y * kW + x);
            EXPECT_NEAR(out[0 * npix + idx], n_ref[0], 1.0e-5f);
            EXPECT_NEAR(out[1 * npix + idx], n_ref[1], 1.0e-5f);
            EXPECT_NEAR(out[2 * npix + idx], n_ref[2], 1.0e-5f);
        }
    }
}

TEST(MathAuditFixes, VeilingGlareAdamSkipsNonFiniteGradWithoutNaNLock) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    CameraVeilingGlareConfig cfg{};
    cfg.height = 4;
    cfg.width = 4;
    cfg.lr = 0.05;
    cfg.l1_weight = 0.0f;
    cfg.tv_weight = 0.0f;
    cfg.warmup_steps = 0;
    CameraVeilingGlare glare(1, 100, cfg);

    const size_t n_elems = static_cast<size_t>(3 * cfg.height * cfg.width);
    std::vector<float> init_grid(n_elems, 0.0f);
    init_grid[0] = 0.5f;
    glare.grid().copy_from(Tensor::from_vector(init_grid, {1, 3, 4, 4}, Device::CUDA));

    // Inject NaN gradient on cell 0 and step: must preserve cell 0 and not poison m/v.
    std::vector<float> nan_grad(n_elems, 0.0f);
    nan_grad[0] = std::numeric_limits<float>::quiet_NaN();
    glare.grad().copy_from(Tensor::from_vector(nan_grad, {1, 3, 4, 4}, Device::CUDA));
    (void)glare.step_camera(0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto after_nan = glare.grid().cpu().contiguous().to_vector();
    EXPECT_TRUE(std::isfinite(after_nan[0]));
    EXPECT_NEAR(after_nan[0], 0.5f, 1.0e-6f)
        << "Non-finite gradient must not zero or corrupt veiling-glare cell";

    // Subsequent finite negative gradient must push cell 0 upward (not NaN-locked at 0).
    std::vector<float> fin_grad(n_elems, 0.0f);
    fin_grad[0] = -1.0f;
    glare.grad().copy_from(Tensor::from_vector(fin_grad, {1, 3, 4, 4}, Device::CUDA));
    (void)glare.step_camera(0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto after_fin = glare.grid().cpu().contiguous().to_vector();
    EXPECT_TRUE(std::isfinite(after_fin[0]));
    EXPECT_GT(after_fin[0], 0.51f)
        << "Cell remained NaN-locked after earlier non-finite gradient";
}

TEST(MathAuditFixes, VeilingGlareSubtractInvertsForwardAdd) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    CameraVeilingGlareConfig cfg{};
    cfg.height = 4;
    cfg.width = 4;
    CameraVeilingGlare glare(1, 100, cfg);
    std::vector<float> g_init(static_cast<size_t>(3 * 4 * 4));
    for (size_t i = 0; i < g_init.size(); ++i) {
        g_init[i] = 0.05f + 0.008f * static_cast<float>(i % 16);
    }
    glare.grid().copy_from(Tensor::from_vector(g_init, {1, 3, 4, 4}, Device::CUDA));

    constexpr size_t kH = 16;
    constexpr size_t kW = 16;
    std::vector<float> base_h(3 * kH * kW);
    for (size_t i = 0; i < base_h.size(); ++i) {
        base_h[i] = 0.15f + 0.65f * static_cast<float>(i % 29) / 28.0f;
    }
    const auto base = Tensor::from_vector(base_h, {3, kH, kW}, Device::CUDA);
    Tensor lit;
    glare.apply_to(base, lit, 0);
    glare.subtract_in_place(lit, 0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto recovered = lit.cpu().contiguous().to_vector();
    ASSERT_EQ(recovered.size(), base_h.size());
    for (size_t i = 0; i < base_h.size(); ++i) {
        EXPECT_NEAR(recovered[i], base_h[i], 1.0e-5f);
    }

    // Subtracting glare from zero clamps non-negative.
    auto zeros = Tensor::zeros({3, kH, kW}, Device::CUDA);
    glare.subtract_in_place(zeros, 0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    for (float v : zeros.cpu().contiguous().to_vector()) {
        EXPECT_FLOAT_EQ(v, 0.0f);
    }
}

TEST(MathAuditFixes, PPISPDualBackwardMasksNegativeClampedAuxGrad) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    PPISPConfig cfg{};
    PPISP ppisp(100, cfg);
    ppisp.register_frame(0, 0);
    ppisp.finalize();
    // Perturb color homography so a strictly-positive input (0.4, 0.4, 0.05) produces
    // rgb_after_color.z < 0.0f (clamped to 0 in forward).
    ppisp.color_params().fill_(2.0f);

    constexpr size_t kH = 4;
    constexpr size_t kW = 4;
    constexpr size_t kPix = kH * kW;
    std::vector<float> rgb_h(3 * kPix);
    for (size_t i = 0; i < kPix; ++i) {
        rgb_h[0 * kPix + i] = 0.4f;
        rgb_h[1 * kPix + i] = 0.4f;
        rgb_h[2 * kPix + i] = 0.05f;
    }
    const Tensor rgb_in = Tensor::from_vector(rgb_h, {3, kH, kW}, Device::CUDA);
    const Tensor unclamped_out = ppisp.apply(rgb_in, 0, 0, {}, /*clamp_without_crf=*/false);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto unclamped_v = unclamped_out.cpu().contiguous().to_vector();
    ASSERT_LT(unclamped_v[2 * kPix + 0], -1.0e-3f)
        << "Test setup requires color homography to push blue channel negative";

    // Only channel 2 (lower-clamped to 0 in forward) carries upstream aux_grad = 1.0f.
    // Its backward contribution to rgb_in must be identically zero.
    std::vector<float> aux_in_h(3 * kPix, 0.0f);
    for (size_t i = 0; i < kPix; ++i) {
        aux_in_h[2 * kPix + i] = 1.0f;
    }
    Tensor main_grad = Tensor::zeros({3, kH, kW}, Device::CUDA);
    Tensor aux_grad = Tensor::from_vector(aux_in_h, {3, kH, kW}, Device::CUDA);

    ppisp.backward_dual_in_place(
        rgb_in, main_grad, aux_grad, /*camera_id=*/0, /*uid=*/0,
        /*clamp_without_crf=*/true, /*clamp_aux=*/false,
        /*accum_vignetting=*/false, /*mask_aux_lt_one=*/true);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto aux_out = aux_grad.cpu().contiguous().to_vector();
    for (size_t c = 0; c < 3; ++c) {
        EXPECT_FLOAT_EQ(aux_out[c * kPix + 0], 0.0f)
            << "Lower-clamped blue channel leaked aux_grad into input channel " << c;
    }
}

TEST(MathAuditFixes, LanczosUpsample6xPreservesConstantField) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;

    // 6x upsampling (8x8 -> 48x48) with kernel_size=2: un-clamped scale=1/6 gives reach=1/3 < 0.5,
    // leaving empty support windows (box.x == box.y) and NaN/zero stripes unless filter_scale >= 1.
    const Tensor in_hwc = Tensor::full({8, 8, 3}, 191.0f, Device::CUDA, DataType::Float32).to(DataType::UInt8);
    const Tensor out_u8 = lanczos_resize(in_hwc, 48, 48, 2);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(out_u8.shape(), (TensorShape{3, 48, 48}));
    const auto out_u8_v = out_u8.cpu().contiguous().to_vector();
    const float expected_u8 = 191.0f / 255.0f;
    for (size_t i = 0; i < out_u8_v.size(); ++i) {
        ASSERT_TRUE(std::isfinite(out_u8_v[i])) << "Lanczos 6x upsample produced non-finite pixel at " << i;
        ASSERT_NEAR(out_u8_v[i], expected_u8, 1.0e-4f) << "Lanczos 6x upsample distorted constant field at " << i;
    }
}

TEST(MathAuditFixes, MaskGridByteRoundsRgbGrayscaleAndHalfWithoutBandShift) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;

    std::vector<float> vals(257, 0.0f);
    for (int b = 0; b <= 255; ++b) {
        const float ch = static_cast<float>(b) / 255.0f;
        vals[static_cast<size_t>(b)] = (ch + ch + ch) / 3.0f;
    }
    vals[256] = 0.5f;

    Tensor mask = Tensor::from_vector(vals, {257}, Device::CUDA);
    const Tensor bytes = cuda::quantize_mask_to_byte_grid(mask, /*keep_bytes=*/true);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const Tensor bytes_cpu = bytes.cpu().contiguous();
    const auto* bp = bytes_cpu.ptr<uint8_t>();
    int mismatches = 0;
    for (int b = 0; b <= 255; ++b) {
        if (bp[b] != static_cast<uint8_t>(b)) {
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0) << "RGB grayscale levels shifted on quantize_mask_to_byte_grid (e.g. 161 -> "
                             << static_cast<int>(bp[161]) << ")";
    EXPECT_EQ(bp[161], 161u);
    EXPECT_EQ(bp[256], 128u) << "0.5f must round to 128 (not truncate to 127)";
}

TEST(MathAuditFixes, SogsQuantileInitCoversAllThreeScaleColumnsWhenStrideDivides3) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;
    using namespace geosun::splat::io;

    // N = 65536 => total_points = 3 * 65536 = 196608 => unadjusted stride = 3 (divides num_columns = 3),
    // which previously sampled ONLY column 0 during quantile initialization.
    constexpr size_t kN = 65536;
    std::vector<float> means(kN * 3, 0.0f);
    std::vector<float> scales(kN * 3, 0.0f);
    std::vector<float> rots(kN * 4, 0.0f);
    std::vector<float> opac(kN, 2.0f);
    std::vector<float> sh0(kN * 3, 0.25f);
    for (size_t i = 0; i < kN; ++i) {
        means[i * 3 + 0] = static_cast<float>(i % 256) * 0.01f;
        means[i * 3 + 1] = static_cast<float>(i / 256) * 0.01f;
        rots[i * 4 + 0] = 1.0f;
        // Column 0 tightly clustered near 0; columns 1 & 2 span 200 distinct levels in [-6, -2].
        const float frac = static_cast<float>(i % 200) / 199.0f;
        scales[i * 3 + 0] = -0.01f + 0.02f * frac;
        scales[i * 3 + 1] = -6.0f + 4.0f * frac;
        scales[i * 3 + 2] = -6.0f + 4.0f * (1.0f - frac);
    }
    SplatData model = make_simple_splat(means, scales, rots, opac, sh0);

    ScopedTempDir tmp("sog_stride");
    const fs::path sog_path = tmp.path / "stride3.sog";
    SogEncodeOptions opts{};
    opts.output_path = sog_path;
    opts.kmeans_iterations = 2;
    opts.use_gpu = false;
    opts.presorted = true;
    opts.fast_webp = true;

    auto sink = make_sog_archive(sog_path);
    const auto save_res = encode_sog(model, opts, *sink);
    ASSERT_TRUE(save_res.has_value()) << save_res.error().format();

    const auto load_res = load_sog(sog_path);
    ASSERT_TRUE(load_res.has_value()) << load_res.error().format();
    const auto& loaded = *load_res;
    ASSERT_EQ(loaded.size(), kN);

    const auto loaded_scales = loaded.scaling_raw().cpu().contiguous().to_vector();
    ASSERT_EQ(loaded_scales.size(), scales.size());
    float max_col12_err = 0.0f;
    for (size_t i = 0; i < kN; ++i) {
        max_col12_err = std::max(max_col12_err, std::fabs(loaded_scales[i * 3 + 1] - scales[i * 3 + 1]));
        max_col12_err = std::max(max_col12_err, std::fabs(loaded_scales[i * 3 + 2] - scales[i * 3 + 2]));
    }
    EXPECT_LT(max_col12_err, 0.08f)
        << "Columns 1 & 2 starved of quantile centroids when stride divided num_columns=3";
}

TEST(MathAuditFixes, ScalingModifierDoesNotPolluteFisheyeChunkMaxLogScaleCache) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int kW = 256;
    constexpr int kH = 256;
    constexpr float kF = 120.0f;
    constexpr float kCx = 128.0f;
    constexpr float kCy = 128.0f;

    // Active pixel mask restricted to central r <= 32 px circle so fisheye chunk culling uses chunk_max_log_scale.
    std::vector<float> pw_h(static_cast<size_t>(kH * kW), 0.0f);
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            const float dx = static_cast<float>(x) + 0.5f - kCx;
            const float dy = static_cast<float>(y) + 0.5f - kCy;
            if (dx * dx + dy * dy <= 32.0f * 32.0f) {
                pw_h[static_cast<size_t>(y * kW + x)] = 1.0f;
            }
        }
    }
    const Tensor pixel_weights = Tensor::from_vector(pw_h, {static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA);

    // 16 chunks (4096 splats, meeting the N >= 4096 chunk-culling threshold) centered at x=5.5, z=10 =>
    // theta=atan2(5.5,10)=0.503 rad => r=60.3 px > active_r=32 px, with sigma=1.4m (3.33*sigma ~ 4.7m => ~45 px
    // footprint) so at scaling_modifier=1.0 it reaches inside r<=32 px, while at scaling_modifier=0.01 it shrinks
    // well outside active_r.
    constexpr size_t kN = 4096;
    std::vector<float> means(kN * 3, 0.0f);
    std::vector<float> scales(kN * 3, std::log(1.4f));
    std::vector<float> rots(kN * 4, 0.0f);
    std::vector<float> opac(kN, 2.0f);
    std::vector<float> sh0(kN * 3, 1.0f);
    for (size_t i = 0; i < kN; ++i) {
        means[i * 3 + 0] = 5.5f + 0.0005f * static_cast<float>(i % 64);
        means[i * 3 + 1] = 0.0005f * static_cast<float>(i / 64);
        means[i * 3 + 2] = 10.0f;
        rots[i * 4 + 0] = 1.0f;
    }
    SplatData model = make_simple_splat(means, scales, rots, opac, sh0);

    const Tensor R = Tensor::eye(3, Device::CPU);
    const Tensor T = Tensor::zeros({3}, Device::CPU);
    const Tensor radial = Tensor::zeros({4}, Device::CPU);
    Camera cam(R, T, kF, kF, kCx, kCy, radial, Tensor{},
               geosun::splat::core::CameraModelType::FISHEYE, "fisheye_chunk_scale", fs::path{}, fs::path{},
               kW, kH, 0, 0);
    Tensor bg = Tensor::zeros({3}, Device::CUDA);

    auto render_once = [&](float scale_mod, ChunkCullMode cull_mode) -> std::vector<float> {
        auto res = gsplat_rasterize_forward(
            cam, model, bg, 0, 0, 0, 0,
            scale_mod, GsplatRenderMode::RGB, /*use_gut=*/true,
            Tensor{}, pixel_weights, nullptr, 8, /*enable_sb=*/false, 0.0f,
            /*allow_speculative=*/true, /*spec_cap_override=*/0, cull_mode);
        EXPECT_TRUE(res.has_value()) << (res ? "" : res.error());
        auto alpha_cpu = res->first.alpha.cpu().contiguous().to_vector();
        GlobalArenaManager::instance().get_arena().end_frame(res->second.frame_id, res->second.stream);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return alpha_cpu;
    };

    // Uncached reference at scaling_modifier = 1.0f (must be visibly rendered inside active circle).
    const auto ref_alpha_1 = render_once(1.0f, ChunkCullMode::Off);
    float max_ref_1 = 0.0f;
    for (float a : ref_alpha_1) max_ref_1 = std::max(max_ref_1, a);
    ASSERT_GT(max_ref_1, 0.2f) << "Test setup: splats must be visible inside active mask at scale_mod=1.0";

    // Step 1: Build cache during a small scaling_modifier=0.01f render (must store canonical raw log-scales!).
    (void)render_once(0.01f, ChunkCullMode::BuildIfMissing);

    // Step 2: Render at scaling_modifier=1.0f reusing the cache -> must match uncached reference identically.
    const auto cached_alpha_1 = render_once(1.0f, ChunkCullMode::BuildIfMissing);
    ASSERT_EQ(cached_alpha_1.size(), ref_alpha_1.size());
    float max_diff_1 = 0.0f;
    for (size_t i = 0; i < ref_alpha_1.size(); ++i) {
        max_diff_1 = std::max(max_diff_1, std::fabs(cached_alpha_1[i] - ref_alpha_1[i]));
    }
    EXPECT_LT(max_diff_1, 1.0e-4f)
        << "Earlier scaling_modifier=0.01f render polluted cached chunk_max_log_scale and culled visible chunk at 1.0f";

    // Step 3: Reverse direction — place a fresh model whose splats are only visible at scaling_modifier = 3.0f,
    // populate cache at 1.0f, then render at 3.0f -> chunk_log_scale_offset = log(3.0f) must prevent false culling!
    std::vector<float> means2 = means;
    for (size_t i = 0; i < kN; ++i) {
        means2[i * 3 + 0] = 6.5f + 0.0005f * static_cast<float>(i % 64);
    }
    std::vector<float> scales_small(kN * 3, std::log(0.5f));
    SplatData model2 = make_simple_splat(means2, scales_small, rots, opac, sh0);
    auto render_m2 = [&](float scale_mod, ChunkCullMode cull_mode) -> std::vector<float> {
        auto res = gsplat_rasterize_forward(
            cam, model2, bg, 0, 0, 0, 0,
            scale_mod, GsplatRenderMode::RGB, /*use_gut=*/true,
            Tensor{}, pixel_weights, nullptr, 8, /*enable_sb=*/false, 0.0f,
            /*allow_speculative=*/true, /*spec_cap_override=*/0, cull_mode);
        EXPECT_TRUE(res.has_value()) << (res ? "" : res.error());
        auto alpha_cpu = res->first.alpha.cpu().contiguous().to_vector();
        GlobalArenaManager::instance().get_arena().end_frame(res->second.frame_id, res->second.stream);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return alpha_cpu;
    };
    const auto ref_alpha_3 = render_m2(3.0f, ChunkCullMode::Off);
    float max_ref_3 = 0.0f;
    for (float a : ref_alpha_3) max_ref_3 = std::max(max_ref_3, a);
    ASSERT_GT(max_ref_3, 0.2f);
    (void)render_m2(1.0f, ChunkCullMode::BuildIfMissing);
    const auto cached_alpha_3 = render_m2(3.0f, ChunkCullMode::BuildIfMissing);
    float max_diff_3 = 0.0f;
    for (size_t i = 0; i < ref_alpha_3.size(); ++i) {
        max_diff_3 = std::max(max_diff_3, std::fabs(cached_alpha_3[i] - ref_alpha_3[i]));
    }
    EXPECT_LT(max_diff_3, 1.0e-4f)
        << "Cached chunk_max_log_scale from scale_mod=1.0f lacked +log(scaling_modifier) offset at scale_mod=3.0f";
}

TEST(MathAuditFixes, UnfilteredGutDynamicMarginEliminatesGrazingTileClip) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int kW = 256;
    constexpr int kH = 256;
    constexpr float kF = 180.0f;
    constexpr float kCx = 128.0f;
    constexpr float kCy = 128.0f;
    constexpr float kOpacRaw = 4.0f;
    const float opac_act = 1.0f / (1.0f + std::exp(-kOpacRaw));

    auto exact_pinhole_alpha = [&](const std::array<float, 3>& mean_c,
                                   const std::array<float, 3>& scale,
                                   const std::array<float, 4>& q_wxyz,
                                   int px, int py) -> float {
        // Normalize quaternion (w, x, y, z) representing local->camera rotation R_g.
        const float qn = std::sqrt(q_wxyz[0] * q_wxyz[0] + q_wxyz[1] * q_wxyz[1] +
                                   q_wxyz[2] * q_wxyz[2] + q_wxyz[3] * q_wxyz[3]);
        const float w = q_wxyz[0] / qn, x = q_wxyz[1] / qn, y = q_wxyz[2] / qn, z = q_wxyz[3] / qn;
        // R_g columns (local axes in camera space); R_g^T transforms camera -> local.
        const float r00 = 1.0f - 2.0f * (y * y + z * z), r01 = 2.0f * (x * y - w * z), r02 = 2.0f * (x * z + w * y);
        const float r10 = 2.0f * (x * y + w * z), r11 = 1.0f - 2.0f * (x * x + z * z), r12 = 2.0f * (y * z - w * x);
        const float r20 = 2.0f * (x * z - w * y), r21 = 2.0f * (y * z + w * x), r22 = 1.0f - 2.0f * (x * x + y * y);
        auto to_local_scaled = [&](float vx, float vy, float vz) -> std::array<float, 3> {
            return {
                (r00 * vx + r10 * vy + r20 * vz) / scale[0],
                (r01 * vx + r11 * vy + r21 * vz) / scale[1],
                (r02 * vx + r12 * vy + r22 * vz) / scale[2],
            };
        };
        const float rx = (static_cast<float>(px) + 0.5f - kCx) / kF;
        const float ry = (static_cast<float>(py) + 0.5f - kCy) / kF;
        const float inv_rn = 1.0f / std::sqrt(rx * rx + ry * ry + 1.0f);
        const auto o_g = to_local_scaled(-mean_c[0], -mean_c[1], -mean_c[2]);
        const auto d_g = to_local_scaled(rx * inv_rn, ry * inv_rn, inv_rn);
        const float dd = d_g[0] * d_g[0] + d_g[1] * d_g[1] + d_g[2] * d_g[2];
        const float od = o_g[0] * d_g[0] + o_g[1] * d_g[1] + o_g[2] * d_g[2];
        const float t_star = -od / dd;
        if (t_star <= 0.0f) {
            return 0.0f;
        }
        const float ex = o_g[0] + t_star * d_g[0];
        const float ey = o_g[1] + t_star * d_g[1];
        const float ez = o_g[2] + t_star * d_g[2];
        const float mahal2 = ex * ex + ey * ey + ez * ez;
        const float a = std::min(0.99f, opac_act * std::exp(-0.5f * mahal2));
        return (a >= 1.0f / 255.0f) ? a : 0.0f;
    };

    const Tensor R = Tensor::eye(3, Device::CPU);
    const Tensor T = Tensor::zeros({3}, Device::CPU);
    Camera cam(R, T, kF, kF, kCx, kCy, Tensor{}, Tensor{},
               geosun::splat::core::CameraModelType::PINHOLE, "grazing_floor", fs::path{}, fs::path{},
               kW, kH, 0, 0);
    Tensor bg = Tensor::zeros({3}, Device::CUDA);

    // 1) Axis-aligned grazing floor surfel at (0, 1.2, 6.0), scale = (1.0, 0.02, 1.0).
    //    Local UT 1.04x footprint terminates near y=183, whereas the true 3DGUT near tip extends to y~207.
    {
        const std::array<float, 3> mean{0.0f, 1.2f, 6.0f};
        const std::array<float, 3> scale{1.0f, 0.02f, 1.0f};
        const std::array<float, 4> quat{1.0f, 0.0f, 0.0f, 0.0f};
        SplatData model = make_simple_splat(
            {mean[0], mean[1], mean[2]},
            {std::log(scale[0]), std::log(scale[1]), std::log(scale[2])},
            {quat[0], quat[1], quat[2], quat[3]},
            {kOpacRaw},
            {1.0f, 1.0f, 1.0f});
        auto res = gsplat_rasterize_forward(
            cam, model, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB, /*use_gut=*/true);
        ASSERT_TRUE(res.has_value()) << res.error();
        const auto alpha = res->first.alpha.cpu().contiguous().to_vector();
        GlobalArenaManager::instance().get_arena().end_frame(res->second.frame_id, res->second.stream);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const float ref_y192 = exact_pinhole_alpha(mean, scale, quat, 128, 192);
        const float ref_y196 = exact_pinhole_alpha(mean, scale, quat, 128, 196);
        ASSERT_GT(ref_y192, 0.02f);
        ASSERT_GT(ref_y196, 0.01f);
        EXPECT_NEAR(alpha[static_cast<size_t>(192 * kW + 128)], ref_y192, 2.0e-3f)
            << "Grazing floor surfel near-tip was clipped at tile boundary (y=192)";
        EXPECT_NEAR(alpha[static_cast<size_t>(196 * kW + 128)], ref_y196, 2.0e-3f)
            << "Grazing floor surfel near-tip was clipped at tile boundary (y=196)";
    }

    // 2) Cyclic-axis-permuted grazing surfel (120 deg around (1,1,1)): R maps local X->world Y (0.02),
    //    local Y->world Z (1.0), local Z->world X (1.0). Thus R^T*e_z = local Y (scale=1.0), whereas
    //    buggy R*e_z = local X (scale=0.02) would shrink sigma_d by 50x and clip the near tip at y=192.
    {
        const std::array<float, 3> mean{0.0f, 1.2f, 6.0f};
        const std::array<float, 3> scale{0.02f, 1.0f, 1.0f};
        const std::array<float, 4> quat{0.5f, 0.5f, 0.5f, 0.5f};
        SplatData model = make_simple_splat(
            {mean[0], mean[1], mean[2]},
            {std::log(scale[0]), std::log(scale[1]), std::log(scale[2])},
            {quat[0], quat[1], quat[2], quat[3]},
            {kOpacRaw},
            {1.0f, 1.0f, 1.0f});
        auto res = gsplat_rasterize_forward(
            cam, model, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB, /*use_gut=*/true);
        ASSERT_TRUE(res.has_value()) << res.error();
        const auto alpha = res->first.alpha.cpu().contiguous().to_vector();
        GlobalArenaManager::instance().get_arena().end_frame(res->second.frame_id, res->second.stream);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const float ref_y192 = exact_pinhole_alpha(mean, scale, quat, 128, 192);
        ASSERT_GT(ref_y192, 0.02f);
        EXPECT_NEAR(alpha[static_cast<size_t>(192 * kW + 128)], ref_y192, 2.0e-3f)
            << "Cyclic-permuted grazing surfel clipped at y=192 (conjugate(quat) mismatch)";
    }

    // 3) Fisheye active-mask chunk culling stays strictly conservative with dynamic unfiltered margin:
    //    4096 grazing surfels whose centers sit outside active_r=40px while their expanded near-tips
    //    reach inside active_r=40px must match ChunkCullMode::Off identically.
    {
        constexpr float kFishF = 120.0f;
        std::vector<float> pw_h(static_cast<size_t>(kH * kW), 0.0f);
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const float dx = static_cast<float>(x) + 0.5f - kCx;
                const float dy = static_cast<float>(y) + 0.5f - kCy;
                if (dx * dx + dy * dy <= 40.0f * 40.0f) {
                    pw_h[static_cast<size_t>(y * kW + x)] = 1.0f;
                }
            }
        }
        const Tensor pixel_weights = Tensor::from_vector(pw_h, {static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA);
        constexpr size_t kN = 4096;
        std::vector<float> means(kN * 3, 0.0f);
        std::vector<float> scales(kN * 3, 0.0f);
        std::vector<float> rots(kN * 4, 0.0f);
        std::vector<float> opac(kN, 3.0f);
        std::vector<float> sh0(kN * 3, 1.0f);
        for (size_t i = 0; i < kN; ++i) {
            // theta = atan2(3.0, 5.0) = 0.540 rad => r = 64.8 px > 40 px; grazing along Z extends inward.
            means[i * 3 + 0] = 3.0f + 0.0005f * static_cast<float>(i % 64);
            means[i * 3 + 1] = 0.0005f * static_cast<float>(i / 64);
            means[i * 3 + 2] = 5.0f;
            scales[i * 3 + 0] = std::log(1.0f);
            scales[i * 3 + 1] = std::log(0.05f);
            scales[i * 3 + 2] = std::log(1.0f);
            rots[i * 4 + 0] = 1.0f;
        }
        SplatData fmodel = make_simple_splat(means, scales, rots, opac, sh0);
        const Tensor radial = Tensor::zeros({4}, Device::CPU);
        Camera fcam(R, T, kFishF, kFishF, kCx, kCy, radial, Tensor{},
                    geosun::splat::core::CameraModelType::FISHEYE, "grazing_fisheye_chunk", fs::path{}, fs::path{},
                    kW, kH, 0, 0);
        auto run_fish = [&](ChunkCullMode cm) {
            auto res = gsplat_rasterize_forward(
                fcam, fmodel, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB, /*use_gut=*/true,
                Tensor{}, pixel_weights, nullptr, 8, /*enable_sb=*/false, 0.0f,
                /*allow_speculative=*/true, /*spec_cap_override=*/0, cm);
            EXPECT_TRUE(res.has_value()) << (res ? "" : res.error());
            auto a = res->first.alpha.cpu().contiguous().to_vector();
            GlobalArenaManager::instance().get_arena().end_frame(res->second.frame_id, res->second.stream);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return a;
        };
        const auto off_a = run_fish(ChunkCullMode::Off);
        const auto on_a = run_fish(ChunkCullMode::BuildIfMissing);
        float max_a = 0.0f, max_diff = 0.0f;
        for (size_t i = 0; i < off_a.size(); ++i) {
            max_a = std::max(max_a, off_a[i]);
            max_diff = std::max(max_diff, std::fabs(off_a[i] - on_a[i]));
        }
        ASSERT_GT(max_a, 0.1f);
        EXPECT_LT(max_diff, 1.0e-4f)
            << "Fisheye chunk culling was not conservative for dynamic unfiltered margin";
    }

    // 4) Rolling-shutter grazing surfel: camera translates forward +2m along +Z across the frame, so
    //    bottom scanlines observe the surfel closer than mid-frame depth (4.78m vs 5.2m). Dynamic
    //    unfiltered margin must evaluate eff_depth/depth_axis_w at the instantaneous shutter pose qc_p0
    //    (mean_relative_time), not mid-frame R_mid / mean_c.
    {
        const std::array<float, 3> mean{0.0f, 1.4f, 5.2f};
        const std::array<float, 3> scale{0.8f, 0.02f, 0.8f};
        const std::array<float, 4> quat{1.0f, 0.0f, 0.0f, 0.0f};
        SplatData rs_model = make_simple_splat(
            {mean[0], mean[1], mean[2]},
            {std::log(scale[0]), std::log(scale[1]), std::log(scale[2])},
            {quat[0], quat[1], quat[2], quat[3]},
            {kOpacRaw},
            {1.0f, 1.0f, 1.0f});

        RollingShutterMotion motion{};
        motion.readout_rows = true;
        motion.rotation = {0.0f, 0.0f, 0.0f};
        motion.displacement = {0.0f, 0.0f, 2.0f};
        Camera rs_cam(R, T, kF, kF, kCx, kCy, Tensor{}, Tensor{},
                      geosun::splat::core::CameraModelType::PINHOLE, "grazing_rs", fs::path{}, fs::path{},
                      kW, kH, 777, 0);
        rs_cam.set_rolling_shutter(motion);

        auto res = gsplat_rasterize_forward(
            rs_cam, rs_model, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB, /*use_gut=*/true);
        ASSERT_TRUE(res.has_value()) << res.error();
        const auto alpha = res->first.alpha.cpu().contiguous().to_vector();
        GlobalArenaManager::instance().get_arena().end_frame(res->second.frame_id, res->second.stream);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        // Evaluate exact instantaneous camera pose C(s) = (0, 0, s * 2.0) for row y (s = y / (H-1) - 0.5).
        int rs_checked = 0;
        for (int py = 224; py <= 248; py += 4) {
            const float s = static_cast<float>(py) / static_cast<float>(kH - 1) - 0.5f;
            const std::array<float, 3> mean_inst{mean[0], mean[1], mean[2] - s * motion.displacement[2]};
            const float ref = exact_pinhole_alpha(mean_inst, scale, quat, 128, py);
            if (ref > 0.02f) {
                EXPECT_NEAR(alpha[static_cast<size_t>(py * kW + 128)], ref, 5.0e-3f)
                    << "Rolling-shutter grazing surfel clipped at bottom scanline y=" << py
                    << " (eff_depth used mid-frame pose instead of qc_p0)";
                ++rs_checked;
            }
        }
        ASSERT_GT(rs_checked, 0);

        // Stronger forward translation (+6m, mean=(0,1.7,7.0)): mid-frame R_mid/mean_c clips y=240..244
        // to alpha=0, whereas instantaneous qc_p0 covers tile y=240..247 accurately.
        const std::array<float, 3> mean_fast{0.0f, 1.7f, 7.0f};
        SplatData rs_fast_model = make_simple_splat(
            {mean_fast[0], mean_fast[1], mean_fast[2]},
            {std::log(scale[0]), std::log(scale[1]), std::log(scale[2])},
            {quat[0], quat[1], quat[2], quat[3]},
            {kOpacRaw},
            {1.0f, 1.0f, 1.0f});
        RollingShutterMotion fast_motion = motion;
        fast_motion.displacement = {0.0f, 0.0f, 6.0f};
        Camera rs_fast_cam(R, T, kF, kF, kCx, kCy, Tensor{}, Tensor{},
                           geosun::splat::core::CameraModelType::PINHOLE, "grazing_rs_fast", fs::path{}, fs::path{},
                           kW, kH, 778, 0);
        rs_fast_cam.set_rolling_shutter(fast_motion);
        auto res_fast = gsplat_rasterize_forward(
            rs_fast_cam, rs_fast_model, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB, /*use_gut=*/true);
        ASSERT_TRUE(res_fast.has_value()) << res_fast.error();
        const auto alpha_fast = res_fast->first.alpha.cpu().contiguous().to_vector();
        GlobalArenaManager::instance().get_arena().end_frame(res_fast->second.frame_id, res_fast->second.stream);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        for (const int py : {240, 244}) {
            const float s = static_cast<float>(py) / static_cast<float>(kH - 1) - 0.5f;
            const std::array<float, 3> mean_inst{mean_fast[0], mean_fast[1], mean_fast[2] - s * fast_motion.displacement[2]};
            const float ref = exact_pinhole_alpha(mean_inst, scale, quat, 128, py);
            ASSERT_GT(ref, 0.10f);
            EXPECT_NEAR(alpha_fast[static_cast<size_t>(py * kW + 128)], ref, 5.0e-3f)
                << "Fast rolling-shutter grazing surfel clipped at y=" << py;
        }
    }
}

TEST(MathAuditFixes, ResizeDepthPriorRejectsCrossJumpPhantomDepth) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;

    // 1) Sharp step edge: left half 2.0m (pole), right half 20.0m (background wall), plus an invalid hole (0.0m).
    constexpr int kSW = 8;
    constexpr int kSH = 8;
    std::vector<float> step_h(static_cast<size_t>(kSH * kSW), 0.0f);
    for (int y = 0; y < kSH; ++y) {
        for (int x = 0; x < kSW; ++x) {
            step_h[static_cast<size_t>(y * kSW + x)] = (x < 4) ? 2.0f : 20.0f;
        }
    }
    step_h[0] = 0.0f; // invalid hole at top-left corner
    const Tensor step_src = Tensor::from_vector(step_h, {static_cast<size_t>(kSH), static_cast<size_t>(kSW)}, Device::CUDA);

    // Downsample (8x8 -> 5x5) and upsample (8x8 -> 15x15): output centers straddle x=3.5 (between 2.0m and 20.0m).
    for (const int dim : {5, 15}) {
        const Tensor out = resize_depth_prior(step_src, dim, dim);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto v = out.cpu().to_vector();
        ASSERT_EQ(v.size(), static_cast<size_t>(dim * dim));
        EXPECT_FLOAT_EQ(v[0], 0.0f) << "Invalid nearest depth hole must remain 0.0 (dim=" << dim << ")";
        for (size_t i = 0; i < v.size(); ++i) {
            const float d = v[i];
            const bool is_valid_side = (d == 0.0f) || (std::fabs(d - 2.0f) < 1e-4f) || (std::fabs(d - 20.0f) < 1e-4f);
            EXPECT_TRUE(is_valid_side)
                << "Phantom mid-air depth " << d << " synthesized across 2m/20m discontinuity at idx=" << i
                << " (dim=" << dim << ")";
        }
    }

    // Two-stage fit_depth_prior (8x8 -> 6x6 -> 5x5) must also never synthesize phantom depths.
    {
        const Tensor fitted = fit_depth_prior(step_src, 6, 6, 5, 5);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto v = fitted.cpu().to_vector();
        for (size_t i = 0; i < v.size(); ++i) {
            const float d = v[i];
            const bool is_valid_side = (d == 0.0f) || (std::fabs(d - 2.0f) < 1e-4f) || (std::fabs(d - 20.0f) < 1e-4f);
            EXPECT_TRUE(is_valid_side)
                << "fit_depth_prior synthesized phantom mid-air depth " << d << " at idx=" << i;
        }
    }

    // 2) Smooth continuous ramp (4.00m .. 4.14m, ~0.5% per pixel << 5% gate): bilinear interpolation preserved.
    std::vector<float> ramp_h(static_cast<size_t>(kSH * kSW), 0.0f);
    for (int y = 0; y < kSH; ++y) {
        for (int x = 0; x < kSW; ++x) {
            ramp_h[static_cast<size_t>(y * kSW + x)] = 4.0f + 0.02f * static_cast<float>(x);
        }
    }
    const Tensor ramp_src = Tensor::from_vector(ramp_h, {static_cast<size_t>(kSH), static_cast<size_t>(kSW)}, Device::CUDA);
    const Tensor ramp_out = resize_depth_prior(ramp_src, 4, 4);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto rv = ramp_out.cpu().to_vector();
    ASSERT_EQ(rv.size(), 16u);
    // For dw=4, sw=8: x=0 -> sx=0.5 (midpoint of 4.00 & 4.02 -> 4.01), x=1 -> sx=2.5 (4.05), etc.
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            const float sx = (static_cast<float>(x) + 0.5f) * 8.0f / 4.0f - 0.5f;
            const float expected = 4.0f + 0.02f * sx;
            EXPECT_NEAR(rv[static_cast<size_t>(y * 4 + x)], expected, 1.0e-4f)
                << "Smooth ramp bilinear interpolation broke at (" << x << "," << y << ")";
        }
    }
}

TEST(MathAuditFixes, EquirectangularUtAndJacobianUnwrapAcrossMeridian) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;

    constexpr uint32_t kW = 256;
    constexpr uint32_t kH = 128;
    // Two identical splats at exact +-pi symmetry:
    //   0: front meridian (0.04, 0, +5.0) -> px ~ 128.3, no wrap
    //   1: rear meridian  (0.04, 0, -5.0) -> px ~ 255.3, sigma points straddle +-pi seam
    const Tensor means = Tensor::from_vector({0.04f, 0.0f, 5.0f, 0.04f, 0.0f, -5.0f}, {2, 3}, Device::CUDA);
    const Tensor quats = Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {2, 4}, Device::CUDA);
    const float ls = std::log(0.5f);
    const Tensor scales = Tensor::from_vector({ls, ls, ls, ls, ls, ls}, {2, 3}, Device::CUDA);
    const Tensor opacs = Tensor::from_vector({4.0f, 4.0f}, {2}, Device::CUDA);
    const Tensor viewmat = Tensor::eye(4, Device::CUDA).reshape({1, 4, 4});
    const Tensor K = Tensor::from_vector(
        {static_cast<float>(kW), 0.0f, 0.0f, 0.0f, static_cast<float>(kH), 0.0f, 0.0f, 0.0f, 1.0f},
        {1, 3, 3}, Device::CUDA);

    for (const bool calc_mip : {false, true}) {
        Tensor radii = Tensor::zeros({1, 2, 2}, Device::CUDA, DataType::Int32);
        Tensor means2d = Tensor::zeros({1, 2, 2}, Device::CUDA, DataType::Float32);
        Tensor depths = Tensor::zeros({1, 2}, Device::CUDA, DataType::Float32);
        Tensor conics = Tensor::zeros({1, 2, 3}, Device::CUDA, DataType::Float32);
        Tensor comps = Tensor::zeros({1, 2}, Device::CUDA, DataType::Float32);
        Tensor dilations = Tensor::zeros({1, 2}, Device::CUDA, DataType::Float32);

        ::UnscentedTransformParameters ut_params{};
        gsplat_lfs::launch_projection_ut_3dgs_fused_kernel(
            means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(), opacs.ptr<float>(),
            viewmat.ptr<float>(), nullptr, K.ptr<float>(),
            2, 1, kW, kH, 0.3f, 0.01f, 100.0f, 0.0f,
            ::CameraModelType::EQUIRECTANGULAR, ut_params, ::ShutterType::GLOBAL,
            nullptr, nullptr, nullptr,
            radii.ptr<int32_t>(), means2d.ptr<float>(), depths.ptr<float>(), conics.ptr<float>(),
            comps.ptr<float>(), dilations.ptr<float>(), nullptr, 0, nullptr, calc_mip);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto r = radii.cpu().to_vector_int();
        const auto m = means2d.cpu().to_vector();
        const auto c = conics.cpu().to_vector();
        const auto cmp = comps.cpu().to_vector();

        ASSERT_GT(r[0], 0);
        ASSERT_GT(r[1], 0);
        EXPECT_EQ(r[2], r[0]) << "Rear-meridian equirectangular splat radius_x corrupted across +-pi (mip=" << calc_mip << ")";
        EXPECT_EQ(r[3], r[1]) << "Rear-meridian equirectangular splat radius_y corrupted across +-pi (mip=" << calc_mip << ")";
        EXPECT_GE(m[2], 0.0f);
        EXPECT_LT(m[2], static_cast<float>(kW));
        EXPECT_NEAR(m[3], m[1], 1e-3f);
        EXPECT_NEAR(c[3], c[0], 1e-2f * std::max(1.0f, c[0])) << "Rear-meridian foot_xx exploded (mip=" << calc_mip << ")";
        EXPECT_NEAR(c[5], c[2], 1e-2f * std::max(1.0f, c[2])) << "Rear-meridian foot_yy exploded (mip=" << calc_mip << ")";
        if (calc_mip) {
            EXPECT_NEAR(cmp[1], cmp[0], 1e-3f) << "MIP view_plane_jacobian compensation corrupted across +-pi";
        }
    }

    // Polar zenith crossing: splat at (0.02, -5.0, 0.0) with scale=0.5 has sigma points crossing
    // the zenith axis (azimuth jump +-pi => d.x = +-W/2). Must stay bounded (rx <= W/2, mean2d.x in [0, W))
    // instead of blowing up to +-8.3W mean shift and 142*W^2 variance.
    {
        const Tensor p_means = Tensor::from_vector({0.02f, -5.0f, 0.0f}, {1, 3}, Device::CUDA);
        const Tensor p_quats = Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA);
        const Tensor p_scales = Tensor::from_vector({ls, ls, ls}, {1, 3}, Device::CUDA);
        const Tensor p_opacs = Tensor::from_vector({4.0f}, {1}, Device::CUDA);
        for (const bool calc_mip : {false, true}) {
            Tensor radii = Tensor::zeros({1, 1, 2}, Device::CUDA, DataType::Int32);
            Tensor means2d = Tensor::zeros({1, 1, 2}, Device::CUDA, DataType::Float32);
            Tensor depths = Tensor::zeros({1, 1}, Device::CUDA, DataType::Float32);
            Tensor conics = Tensor::zeros({1, 1, 3}, Device::CUDA, DataType::Float32);
            Tensor comps = Tensor::zeros({1, 1}, Device::CUDA, DataType::Float32);
            Tensor dilations = Tensor::zeros({1, 1}, Device::CUDA, DataType::Float32);
            ::UnscentedTransformParameters ut_params{};
            gsplat_lfs::launch_projection_ut_3dgs_fused_kernel(
                p_means.ptr<float>(), p_quats.ptr<float>(), p_scales.ptr<float>(), p_opacs.ptr<float>(),
                viewmat.ptr<float>(), nullptr, K.ptr<float>(),
                1, 1, kW, kH, 0.3f, 0.01f, 100.0f, 0.0f,
                ::CameraModelType::EQUIRECTANGULAR, ut_params, ::ShutterType::GLOBAL,
                nullptr, nullptr, nullptr,
                radii.ptr<int32_t>(), means2d.ptr<float>(), depths.ptr<float>(), conics.ptr<float>(),
                comps.ptr<float>(), dilations.ptr<float>(), nullptr, 0, nullptr, calc_mip);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto r = radii.cpu().to_vector_int();
            const auto m = means2d.cpu().to_vector();
            EXPECT_GT(r[0], 0) << "Zenith-straddling equirectangular splat was culled (mip=" << calc_mip << ")";
            EXPECT_GT(r[1], 0);
            EXPECT_LE(r[0], static_cast<int>(kW)) << "Zenith polar jump exploded radius_x (mip=" << calc_mip << ")";
            EXPECT_GE(m[0], 0.0f);
            EXPECT_LT(m[0], static_cast<float>(kW));
        }
    }
}

TEST(MathAuditFixes, UnscentedTransformPartialValidExcludesInvalidOrigin) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;

    constexpr uint32_t kW = 256;
    constexpr uint32_t kH = 256;
    // Splat 0: well in front at z=0.25 with tiny z-scale (all 7 sigma points valid).
    // Splat 1: same center z=0.25 and XY scale 0.05, but huge z-scale=2.0 -> -Z sigma point sits at
    //          z = 0.25 - 0.3464 = -0.0964 < 0 (invalid -> returns {0,0}!). With require_all=false,
    //          invalid {0,0} must NOT pollute mean2d or covariance.
    const Tensor means = Tensor::from_vector({0.0f, 0.0f, 0.25f, 0.0f, 0.0f, 0.25f}, {2, 3}, Device::CUDA);
    const Tensor quats = Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {2, 4}, Device::CUDA);
    const float ls_xy = std::log(0.05f);
    const Tensor scales = Tensor::from_vector(
        {ls_xy, ls_xy, std::log(0.05f), ls_xy, ls_xy, std::log(2.0f)}, {2, 3}, Device::CUDA);
    const Tensor opacs = Tensor::from_vector({4.0f, 4.0f}, {2}, Device::CUDA);
    const Tensor viewmat = Tensor::eye(4, Device::CUDA).reshape({1, 4, 4});
    const Tensor K = Tensor::from_vector(
        {180.0f, 0.0f, 128.0f, 0.0f, 180.0f, 128.0f, 0.0f, 0.0f, 1.0f}, {1, 3, 3}, Device::CUDA);

    Tensor radii = Tensor::zeros({1, 2, 2}, Device::CUDA, DataType::Int32);
    Tensor means2d = Tensor::zeros({1, 2, 2}, Device::CUDA, DataType::Float32);
    Tensor depths = Tensor::zeros({1, 2}, Device::CUDA, DataType::Float32);
    Tensor conics = Tensor::zeros({1, 2, 3}, Device::CUDA, DataType::Float32);

    ::UnscentedTransformParameters ut_params{};
    ut_params.require_all_sigma_points_valid = false;
    gsplat_lfs::launch_projection_ut_3dgs_fused_kernel(
        means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(), opacs.ptr<float>(),
        viewmat.ptr<float>(), nullptr, K.ptr<float>(),
        2, 1, kW, kH, 0.3f, 0.01f, 100.0f, 0.0f,
        ::CameraModelType::PINHOLE, ut_params, ::ShutterType::GLOBAL,
        nullptr, nullptr, nullptr,
        radii.ptr<int32_t>(), means2d.ptr<float>(), depths.ptr<float>(), conics.ptr<float>(),
        nullptr, nullptr, nullptr, 0, nullptr, false);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto r = radii.cpu().to_vector_int();
    const auto m = means2d.cpu().to_vector();
    const auto c = conics.cpu().to_vector();
    ASSERT_GT(r[0], 0);
    EXPECT_EQ(r[2], r[0]) << "Partial-valid splat radius_x did not match exact XY reference (invalid {0,0} leak)";
    EXPECT_EQ(r[3], r[1]) << "Partial-valid splat radius_y did not match exact XY reference (invalid {0,0} leak)";
    EXPECT_NEAR(m[2], 128.0f, 1e-3f) << "Invalid sigma point {0,0} polluted mean2d.x";
    EXPECT_NEAR(m[3], 128.0f, 1e-3f) << "Invalid sigma point {0,0} polluted mean2d.y";
    EXPECT_NEAR(c[3], c[0], 1e-2f * std::max(1.0f, c[0]));
    EXPECT_NEAR(c[5], c[2], 1e-2f * std::max(1.0f, c[2]));
}

TEST(MathAuditFixes, OpenCVPinholeStrongBarrelDomainAndDampedNewtonParity) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int kW = 256;
    constexpr int kH = 256;
    constexpr float kF = 120.0f;
    constexpr float kCx = 128.0f;
    constexpr float kCy = 128.0f;

    // 1) Strong physically monotonic barrel distortion: k1=-0.45, k2=0.20.
    //    At ray (0.75, 0.75, 1.0): r^2 = 1.125, icD = 0.746875 (< old 0.8 hard cutoff!),
    //    while dr_d/dr = 0.450 > 0 (strictly monotonic). Projects to (195.22, 195.22).
    const float ux = 0.75f, uy = 0.75f;
    const float r2 = ux * ux + uy * uy;
    const float k1 = -0.45f, k2 = 0.20f;
    const float icD = 1.0f + r2 * (k1 + r2 * k2);
    const int target_px = static_cast<int>(std::floor(kCx + kF * ux * icD));
    const int target_py = static_cast<int>(std::floor(kCy + kF * uy * icD));

    const Tensor R = Tensor::eye(3, Device::CPU);
    const Tensor T = Tensor::zeros({3}, Device::CPU);
    const Tensor radial = Tensor::from_vector({k1, k2, 0.0f, 0.0f, 0.0f, 0.0f}, {6}, Device::CPU);
    const Tensor tangential = Tensor::zeros({2}, Device::CPU);
    Camera cam(R, T, kF, kF, kCx, kCy, radial, tangential,
               geosun::splat::core::CameraModelType::PINHOLE, "strong_barrel_pinhole", fs::path{}, fs::path{},
               kW, kH, 0, 0);

    SplatData model = make_simple_splat(
        {ux, uy, 1.0f},
        {std::log(0.04f), std::log(0.04f), std::log(0.04f)},
        {1.0f, 0.0f, 0.0f, 0.0f},
        {4.0f},
        {1.0f, 1.0f, 1.0f});
    Tensor bg = Tensor::zeros({3}, Device::CUDA);

    auto res = gsplat_rasterize_forward(
        cam, model, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB, /*use_gut=*/true);
    ASSERT_TRUE(res.has_value()) << res.error();
    const auto alpha = res->first.alpha.cpu().contiguous().to_vector();
    GlobalArenaManager::instance().get_arena().end_frame(res->second.frame_id, res->second.stream);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_GT(alpha[static_cast<size_t>(target_py * kW + target_px)], 0.75f)
        << "Physically monotonic strong-barrel corner splat was clipped by icD>0.8 or failed Newton unprojection";

    // 2) Verify background_sh::camera_ray<double> unprojects the same strong-barrel corner accurately.
    background_sh::CameraDistortion<double> bg_dist{};
    bg_dist.has_distortion = true;
    bg_dist.radial[0] = k1;
    bg_dist.radial[1] = k2;
    double cam_dir[3]{};
    bool ray_valid = false;
    background_sh::camera_ray<double>(
        background_sh::kModelPinhole, target_px, target_py, kW, kH, kF, kF, kCx, kCy, bg_dist, cam_dir, &ray_valid);
    EXPECT_TRUE(ray_valid) << "background_sh OpenCV pinhole Newton failed to converge on strong-barrel corner";
    const double rx = cam_dir[0] / cam_dir[2];
    const double ry = cam_dir[1] / cam_dir[2];
    const double rr2 = rx * rx + ry * ry;
    const double ricD = 1.0 + rr2 * (k1 + rr2 * k2);
    EXPECT_NEAR(kCx + kF * rx * ricD, static_cast<double>(target_px) + 0.5, 1e-3);
    EXPECT_NEAR(kCy + kF * ry * ricD, static_cast<double>(target_py) + 0.5, 1e-3);

    // 3) Truly non-monotonic folded-back ray (k1=-0.35, k2=0, r^2=1.125 -> dr_d/dr = 1 - 3*0.35*1.125 = -0.181 < 0)
    //    must be rejected in forward projection.
    const Tensor radial_fold = Tensor::from_vector({-0.35f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, {6}, Device::CUDA);
    const Tensor tan_zero = Tensor::zeros({2}, Device::CUDA);
    const Tensor tp_zero = Tensor::zeros({4}, Device::CUDA);
    const Tensor means_fold = Tensor::from_vector({0.75f, 0.75f, 1.0f}, {1, 3}, Device::CUDA);
    const Tensor quats_fold = Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA);
    const Tensor scales_fold = Tensor::full({1, 3}, std::log(0.02f), Device::CUDA);
    const Tensor opacs_fold = Tensor::full({1}, 4.0f, Device::CUDA);
    const Tensor viewmat = Tensor::eye(4, Device::CUDA).reshape({1, 4, 4});
    const Tensor K = Tensor::from_vector({kF, 0.0f, kCx, 0.0f, kF, kCy, 0.0f, 0.0f, 1.0f}, {1, 3, 3}, Device::CUDA);
    Tensor radii_fold = Tensor::zeros({1, 1, 2}, Device::CUDA, DataType::Int32);
    Tensor means2d_fold = Tensor::zeros({1, 1, 2}, Device::CUDA, DataType::Float32);
    Tensor depths_fold = Tensor::zeros({1, 1}, Device::CUDA, DataType::Float32);
    Tensor conics_fold = Tensor::zeros({1, 1, 3}, Device::CUDA, DataType::Float32);
    ::UnscentedTransformParameters ut_params{};
    gsplat_lfs::launch_projection_ut_3dgs_fused_kernel(
        means_fold.ptr<float>(), quats_fold.ptr<float>(), scales_fold.ptr<float>(), opacs_fold.ptr<float>(),
        viewmat.ptr<float>(), nullptr, K.ptr<float>(),
        1, 1, kW, kH, 0.3f, 0.01f, 100.0f, 0.0f,
        ::CameraModelType::PINHOLE, ut_params, ::ShutterType::GLOBAL,
        radial_fold.ptr<float>(), tan_zero.ptr<float>(), tp_zero.ptr<float>(),
        radii_fold.ptr<int32_t>(), means2d_fold.ptr<float>(), depths_fold.ptr<float>(), conics_fold.ptr<float>(),
        nullptr, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto rf = radii_fold.cpu().to_vector_int();
    EXPECT_EQ(rf[0], 0) << "Non-monotonic folded-back radial distortion ray must be rejected";
    EXPECT_EQ(rf[1], 0);

    // 4) Narrow intermediate foldback lobes and rational denominator poles must ALSO be rejected:
    //    (a) k1=-1.0, k2=0.42 at r^2=0.92 (passes 0.46 and 0.92, but dr_d/dr < 0 at r^2=0.714)
    //    (b) k1=-5.0, k2=10.0 at r^2=0.24 (r^2 <= 0.25, dr_d/dr < 0 at r^2=0.12)
    //    (c) k4=-5.0, k5=6.0  at r^2=0.60 (beta(u) crosses zero twice at 1/3 and 1/2)
    struct FoldCase {
        std::array<float, 6> k;
        float r2;
        const char* label;
    };
    const std::array<FoldCase, 3> fold_cases{{
        {{-1.0f, 0.42f, 0.0f, 0.0f, 0.0f, 0.0f}, 0.92f, "narrow lobe k1=-1,k2=0.42"},
        {{-5.0f, 10.0f, 0.0f, 0.0f, 0.0f, 0.0f}, 0.24f, "inner lobe k1=-5,k2=10"},
        {{0.0f, 0.0f, 0.0f, -5.0f, 6.0f, 0.0f}, 0.60f, "rational double pole k4=-5,k5=6"},
    }};
    for (const auto& fc : fold_cases) {
        const float u = std::sqrt(0.5f * fc.r2);
        const Tensor rk = Tensor::from_vector(
            std::vector<float>(fc.k.begin(), fc.k.end()), {6}, Device::CUDA);
        const Tensor m_pt = Tensor::from_vector({u, u, 1.0f}, {1, 3}, Device::CUDA);
        Tensor r_out = Tensor::zeros({1, 1, 2}, Device::CUDA, DataType::Int32);
        gsplat_lfs::launch_projection_ut_3dgs_fused_kernel(
            m_pt.ptr<float>(), quats_fold.ptr<float>(), scales_fold.ptr<float>(), opacs_fold.ptr<float>(),
            viewmat.ptr<float>(), nullptr, K.ptr<float>(),
            1, 1, kW, kH, 0.3f, 0.01f, 100.0f, 0.0f,
            ::CameraModelType::PINHOLE, ut_params, ::ShutterType::GLOBAL,
            rk.ptr<float>(), tan_zero.ptr<float>(), tp_zero.ptr<float>(),
            r_out.ptr<int32_t>(), means2d_fold.ptr<float>(), depths_fold.ptr<float>(), conics_fold.ptr<float>(),
            nullptr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto rv = r_out.cpu().to_vector_int();
        EXPECT_EQ(rv[0], 0) << "Failed to reject folded-back / pole-crossed ray (" << fc.label << ")";
        EXPECT_EQ(rv[1], 0) << "Failed to reject folded-back / pole-crossed ray (" << fc.label << ")";
    }
}

TEST(MathAuditFixes, PinholeFarPlaneRadialCullPreventsU24SortKeyCollision) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;

    constexpr uint32_t kW = 256;
    constexpr uint32_t kH = 256;
    constexpr float kNear = 0.1f;
    constexpr float kFar = 10.0f;
    // Wide-angle pinhole (fx=fy=90):
    //   0: (9.0, 0, 8.0) -> z=8 <= 10, but radial ||p||=12.04 > far_plane=10 -> must be culled!
    //   1: (5.0, 0, 6.0) -> radial ||p||=7.81 <= 10 -> visible
    //   2: (5.5, 0, 6.6) -> radial ||p||=8.59 <= 10 -> visible
    const Tensor means = Tensor::from_vector(
        {9.0f, 0.0f, 8.0f, 5.0f, 0.0f, 6.0f, 5.5f, 0.0f, 6.6f}, {3, 3}, Device::CUDA);
    const Tensor quats = Tensor::from_vector(
        {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {3, 4}, Device::CUDA);
    const Tensor scales = Tensor::full({3, 3}, std::log(0.2f), Device::CUDA);
    const Tensor opacs = Tensor::full({3}, 4.0f, Device::CUDA);
    const Tensor viewmat = Tensor::eye(4, Device::CUDA).reshape({1, 4, 4});
    const Tensor K = Tensor::from_vector({90.0f, 0.0f, 128.0f, 0.0f, 90.0f, 128.0f, 0.0f, 0.0f, 1.0f}, {1, 3, 3}, Device::CUDA);

    Tensor radii = Tensor::zeros({1, 3, 2}, Device::CUDA, DataType::Int32);
    Tensor means2d = Tensor::zeros({1, 3, 2}, Device::CUDA, DataType::Float32);
    Tensor depths = Tensor::zeros({1, 3}, Device::CUDA, DataType::Float32);
    Tensor conics = Tensor::zeros({1, 3, 3}, Device::CUDA, DataType::Float32);

    ::UnscentedTransformParameters ut_params{};
    gsplat_lfs::launch_projection_ut_3dgs_fused_kernel(
        means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(), opacs.ptr<float>(),
        viewmat.ptr<float>(), nullptr, K.ptr<float>(),
        3, 1, kW, kH, 0.3f, kNear, kFar, 0.0f,
        ::CameraModelType::PINHOLE, ut_params, ::ShutterType::GLOBAL,
        nullptr, nullptr, nullptr,
        radii.ptr<int32_t>(), means2d.ptr<float>(), depths.ptr<float>(), conics.ptr<float>(),
        nullptr, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto r = radii.cpu().to_vector_int();
    const auto d = depths.cpu().to_vector();
    EXPECT_EQ(r[0], 0) << "Wide-angle pinhole splat with ||p|| > far_plane survived and would clamp u24 sort key";
    EXPECT_EQ(r[1], 0);
    EXPECT_GT(r[2], 0);
    EXPECT_GT(r[4], 0);
    EXPECT_LE(d[1], kFar);
    EXPECT_LE(d[2], kFar);
    EXPECT_LT(d[1], d[2]);
}

TEST(MathAuditFixes, DepthAnchorRansacSurvivesExtremeSfmOutliers) {
    using namespace geosun::splat::training::kernels;

    // 400 clean linear depth inliers: z = 2.0 * t + 1.0 + small jitter (+/- 0.015m),
    // contaminated by 30 moderate outliers (+40m) and 10 extreme far SfM outliers (+5000m).
    // Plain OLS (0% breakdown point) drags (a, b) wildly and inflates MAD tolerance eps to >100m,
    // causing RANSAC to absorb the +40m outliers or drop the entire frame's depth anchor.
    std::vector<float2> pairs;
    pairs.reserve(440);
    for (int i = 0; i < 400; ++i) {
        const float t = 0.1f + 0.9f * (static_cast<float>(i) / 399.0f);
        const float jitter = ((i % 7) - 3) * 0.005f;
        pairs.push_back(make_float2(t, 2.0f * t + 1.0f + jitter));
    }
    for (int i = 0; i < 30; ++i) {
        const float t = 0.15f + 0.7f * (static_cast<float>(i) / 29.0f);
        pairs.push_back(make_float2(t, 45.0f + 0.5f * static_cast<float>(i)));
    }
    for (int i = 0; i < 10; ++i) {
        const float t = 0.2f + 0.6f * (static_cast<float>(i) / 9.0f);
        pairs.push_back(make_float2(t, 5000.0f + 200.0f * static_cast<float>(i)));
    }

    const DepthAnchor anchor = fit_depth_anchor_from_samples(pairs);
    ASSERT_TRUE(anchor.valid) << "Depth anchor fit dropped frame due to OLS-inflated RANSAC threshold";
    ASSERT_TRUE(anchor.depth.valid);
    EXPECT_NEAR(anchor.depth.scale, 2.0f, 0.05f)
        << "RANSAC depth slope was corrupted by SfM outliers (OLS eps inflation)";
    EXPECT_NEAR(anchor.depth.shift, 1.0f, 0.05f)
        << "RANSAC depth shift was corrupted by SfM outliers (OLS eps inflation)";
    EXPECT_GT(anchor.depth.corr, 0.99f);
    EXPECT_LE(anchor.depth.samples, 405);
}

TEST(MathAuditFixes, CameraTransformCopySyncsCpuPoseAndCamPosition) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;

    const Tensor R0 = Tensor::eye(3, Device::CPU);
    const Tensor T0 = Tensor::zeros({3}, Device::CPU);
    Camera orig(R0, T0, 100.0f, 100.0f, 32.0f, 32.0f, Tensor{}, Tensor{},
                geosun::splat::core::CameraModelType::PINHOLE, "cam_copy", fs::path{}, fs::path{},
                64, 64, 0, 0);

    // 90 deg rotation around Z + translation t = (1, 2, 3) => cam_pos = -R^T * t = (-2, 1, -3).
    const Tensor w2v_new = Tensor::from_vector(
        {0.0f, -1.0f, 0.0f, 1.0f,
         1.0f,  0.0f, 0.0f, 2.0f,
         0.0f,  0.0f, 1.0f, 3.0f,
         0.0f,  0.0f, 0.0f, 1.0f},
        {1, 4, 4}, Device::CUDA);
    Camera moved(orig, w2v_new);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto r = moved.R().cpu().contiguous().to_vector();
    const auto t = moved.T().cpu().contiguous().to_vector();
    const auto pos = moved.cam_position().cpu().contiguous().to_vector();
    ASSERT_EQ(r.size(), 9u);
    ASSERT_EQ(t.size(), 3u);
    ASSERT_EQ(pos.size(), 3u);
    EXPECT_NEAR(r[0], 0.0f, 1e-5f);
    EXPECT_NEAR(r[1], -1.0f, 1e-5f);
    EXPECT_NEAR(r[3], 1.0f, 1e-5f);
    EXPECT_NEAR(t[0], 1.0f, 1e-5f);
    EXPECT_NEAR(t[1], 2.0f, 1e-5f);
    EXPECT_NEAR(t[2], 3.0f, 1e-5f);
    EXPECT_NEAR(pos[0], -2.0f, 1e-5f);
    EXPECT_NEAR(pos[1], 1.0f, 1e-5f);
    EXPECT_NEAR(pos[2], -3.0f, 1e-5f);

    // Rolling-shutter pose cache isolation: rendering `orig` then `moved` (which shares uid) must
    // NOT hit `orig`'s stale cached shutter pose; `moved` must match a fresh camera with a distinct uid.
    using namespace geosun::splat::training;
    RollingShutterMotion motion{};
    motion.readout_rows = true;
    motion.rotation = {0.0f, 0.12f, 0.0f};
    motion.displacement = {0.0f, 0.0f, 0.0f};
    Camera rs_orig(R0, T0, 60.0f, 60.0f, 32.0f, 32.0f, Tensor{}, Tensor{},
                   geosun::splat::core::CameraModelType::PINHOLE, "rs_orig", fs::path{}, fs::path{},
                   64, 64, 901, 0);
    rs_orig.set_rolling_shutter(motion);

    const Tensor w2v_shift = Tensor::from_vector(
        {1.0f, 0.0f, 0.0f,  1.2f,
         0.0f, 1.0f, 0.0f,  0.0f,
         0.0f, 0.0f, 1.0f,  0.0f,
         0.0f, 0.0f, 0.0f,  1.0f},
        {1, 4, 4}, Device::CUDA);
    Camera rs_moved(rs_orig, w2v_shift);
    EXPECT_NE(rs_moved.pose_version(), rs_orig.pose_version())
        << "Camera(other, transform) kept identical _pose_version while sharing _uid";

    const Tensor w2v_shift2 = Tensor::from_vector(
        {1.0f, 0.0f, 0.0f, -1.2f,
         0.0f, 1.0f, 0.0f,  0.0f,
         0.0f, 0.0f, 1.0f,  0.0f,
         0.0f, 0.0f, 0.0f,  1.0f},
        {1, 4, 4}, Device::CUDA);
    Camera rs_moved2(rs_orig, w2v_shift2);
    EXPECT_NE(rs_moved2.pose_version(), rs_moved.pose_version())
        << "Sibling Camera(other, transform) copies collided on identical _pose_version=1 and _uid";

    Camera rs_fresh(R0, Tensor::from_vector({-1.2f, 0.0f, 0.0f}, {3}, Device::CPU),
                    60.0f, 60.0f, 32.0f, 32.0f, Tensor{}, Tensor{},
                    geosun::splat::core::CameraModelType::PINHOLE, "rs_fresh", fs::path{}, fs::path{},
                    64, 64, 902, 0);
    rs_fresh.set_rolling_shutter(motion);

    SplatData model = make_simple_splat(
        {0.0f, 0.0f, 5.0f},
        {std::log(0.4f), std::log(0.4f), std::log(0.4f)},
        {1.0f, 0.0f, 0.0f, 0.0f},
        {4.0f},
        {1.0f, 1.0f, 1.0f});
    Tensor bg = Tensor::zeros({3}, Device::CUDA);
    (void)gsplat_rasterize(rs_moved, model, bg, 1.0f, GsplatRenderMode::RGB, true);
    const auto out_moved2 = gsplat_rasterize(rs_moved2, model, bg, 1.0f, GsplatRenderMode::RGB, true);
    const auto out_fresh = gsplat_rasterize(rs_fresh, model, bg, 1.0f, GsplatRenderMode::RGB, true);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto img_moved2 = out_moved2.image.cpu().contiguous().to_vector();
    const auto img_fresh = out_fresh.image.cpu().contiguous().to_vector();
    ASSERT_EQ(img_moved2.size(), img_fresh.size());
    float max_diff = 0.0f;
    for (size_t i = 0; i < img_moved2.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(img_moved2[i] - img_fresh[i]));
    }
    EXPECT_LT(max_diff, 1e-4f)
        << "Sibling Camera(other, transform) rendered stale cached rolling-shutter pose from earlier copy";
}

TEST(MathAuditFixes, BilateralGridLuminanceInternalKnotGradientMatchesFD) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    // ExposureChroma grid with L=5: luminance g=0.5 lands on exact internal knot z = 2.0 (z0 == z).
    // Set linear EV ramp along luminance axis (ch0 = 0.4 * (k - 2)) so left/right d(EV)/dg = 0.4 * 4 = 1.6.
    // Old z0 != z && z1 != z erroneously zeroed gz_grad at exact internal knots.
    constexpr int L = 5, H = 2, W = 2, h = 4, w = 4;
    BilateralGridConfig cfg{};
    cfg.per_image_adam = true;
    BilateralGrid grid(1, W, H, L, 100, cfg, BilateralGridParameterization::ExposureChroma);

    std::vector<float> gvals(static_cast<size_t>(1 * 9 * L * H * W), 0.0f);
    for (int k = 0; k < L; ++k) {
        const float ev = 0.4f * static_cast<float>(k - 2);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                gvals[static_cast<size_t>((0 * L + k) * H * W + y * W + x)] = ev;
            }
        }
    }
    grid.grids().copy_from(Tensor::from_vector(gvals, {1, 9, L, H, W}, Device::CUDA));

    // Uniform gray rgb = (0.5, 0.5, 0.5) => luminance g = (0.299 + 0.587 + 0.114) * 0.5 = 0.500 exactly => z = 2.0.
    const Tensor rgb_base = Tensor::full({3, h, w}, 0.5f, Device::CUDA, DataType::Float32);
    const Tensor grad_out = Tensor::full({3, h, w}, 1.0f, Device::CUDA, DataType::Float32);

    grid.zero_grad();
    const Tensor grad_rgb = grid.backward(rgb_base, grad_out, 0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto ga = grad_rgb.cpu().contiguous().to_vector();

    // Central finite difference on channel 0 (pixel (1, 1)) for sum(apply(rgb)).
    constexpr float kEps = 1e-3f;
    auto eval_loss = [&](float delta_r) -> float {
        auto h_rgb = rgb_base.cpu().contiguous().to_vector();
        h_rgb[static_cast<size_t>(0 * h * w + 1 * w + 1)] += delta_r;
        const Tensor t_rgb = Tensor::from_vector(h_rgb, {3, h, w}, Device::CUDA);
        const Tensor out = grid.apply(t_rgb, 0);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return out.sum().cpu().item<float>();
    };
    const float fd_r = (eval_loss(+kEps) - eval_loss(-kEps)) / (2.0f * kEps);
    const float analytic_r = ga[static_cast<size_t>(0 * h * w + 1 * w + 1)];
    EXPECT_NEAR(analytic_r, fd_r, 5.0e-3f)
        << "Internal luminance knot z=2.0 lost gz_grad (analytic=" << analytic_r << ", fd=" << fd_r << ")";

    // Clamped boundary (rgb = 1.2 => g_raw = 1.2 > 1.0) must still zero gz_grad (derivative of clamp = 0).
    const Tensor rgb_clamped = Tensor::full({3, h, w}, 1.2f, Device::CUDA, DataType::Float32);
    grid.zero_grad();
    const Tensor grad_clamped = grid.backward(rgb_clamped, grad_out, 0);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto gc = grad_clamped.cpu().contiguous().to_vector();
    // At z = L-1, EV = 0.8 => scale = exp2(0.8) = 1.7411011, and gz_grad = 0 => dL/dr = exp2(0.8).
    EXPECT_NEAR(gc[0], std::exp2(0.8f), 1.0e-3f);
}

TEST(MathAuditFixes, RingsModeEndToEndHighlightsBoundaryAndFaintFloater) {
    if (!has_cuda_device()) {
        GTEST_SKIP() << "CUDA device required";
    }
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr int kW = 64;
    constexpr int kH = 64;
    const Tensor R = Tensor::eye(3, Device::CPU);
    const Tensor T = Tensor::zeros({3}, Device::CPU);
    Camera cam(R, T, 60.0f, 60.0f, 32.0f, 32.0f, Tensor{}, Tensor{},
               geosun::splat::core::CameraModelType::PINHOLE, "rings_cam", fs::path{}, fs::path{},
               kW, kH, 950, 0);
    Tensor bg = Tensor::zeros({3}, Device::CUDA);

    // 1. Opaque splat: interior remains unchanged, outer rim gets boosted to alpha=0.8,
    //    and a wider ring_width increases the number of highlighted rim pixels.
    SplatData opaque_model = make_simple_splat(
        {0.0f, 0.0f, 5.0f},
        {std::log(0.4f), std::log(0.4f), std::log(0.4f)},
        {1.0f, 0.0f, 0.0f, 0.0f},
        {4.0f},
        {1.77f, 1.77f, 1.77f});

    auto render_copy = [&](SplatData& mdl, float ring_width) {
        auto out = gsplat_rasterize(
            cam, mdl, bg, 1.0f, GsplatRenderMode::RGB, true, true, {}, ring_width, ChunkCullMode::BuildIfMissing);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return std::pair<std::vector<float>, std::vector<float>>{
            out.image.cpu().contiguous().to_vector(),
            out.alpha.cpu().contiguous().to_vector()};
    };

    const auto [img_rgb, a_rgb] = render_copy(opaque_model, 0.0f);
    const auto [img_thin, a_thin] = render_copy(opaque_model, 0.05f);
    const auto [img_thick, a_thick] = render_copy(opaque_model, 0.25f);
    (void)img_rgb;
    (void)img_thick;
    ASSERT_EQ(a_rgb.size(), static_cast<size_t>(kW * kH));
    ASSERT_EQ(a_thin.size(), a_rgb.size());
    ASSERT_EQ(a_thick.size(), a_rgb.size());
    for (float v : img_thin) {
        EXPECT_TRUE(std::isfinite(v));
    }

    const size_t center_idx = static_cast<size_t>((kH / 2) * kW + (kW / 2));
    EXPECT_GT(a_rgb[center_idx], 0.95f);
    EXPECT_NEAR(a_thin[center_idx], a_rgb[center_idx], 1e-4f)
        << "Rings mode must leave opaque splat center intact";

    int boosted_thin = 0;
    int boosted_thick = 0;
    for (size_t i = 0; i < a_rgb.size(); ++i) {
        if (a_thin[i] > a_rgb[i] + 0.5f) {
            ++boosted_thin;
        }
        if (a_thick[i] > a_rgb[i] + 0.5f) {
            ++boosted_thick;
        }
    }
    EXPECT_GT(boosted_thin, 0) << "Rings mode (ring_width=0.05) should highlight outer boundary pixels";
    EXPECT_GT(boosted_thick, boosted_thin)
        << "Larger ring_width (0.25) should highlight strictly more rim pixels than 0.05";

    // 2. Faint semi-transparent floater (sigmoid(-4.5) ~= 0.011 > 1/255, < ring_outer(0.15) ~= 0.0157):
    //    barely visible in RGB, clearly surfaced at alpha~=0.8 in Rings mode.
    SplatData floater_model = make_simple_splat(
        {0.0f, 0.0f, 5.0f},
        {std::log(0.4f), std::log(0.4f), std::log(0.4f)},
        {1.0f, 0.0f, 0.0f, 0.0f},
        {-4.5f},
        {1.77f, 1.77f, 1.77f});

    const auto [fi_rgb, fa_rgb] = render_copy(floater_model, 0.0f);
    const auto [fi_ring, fa_ring] = render_copy(floater_model, 0.15f);
    EXPECT_LT(fa_rgb[center_idx], 0.02f);
    EXPECT_NEAR(fa_ring[center_idx], 0.8f, 0.05f);
    EXPECT_LT(fi_rgb[center_idx], 0.03f);
    EXPECT_GT(fi_ring[center_idx], 0.5f);
}
