/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "training/components/bilateral_grid.hpp"
#include "training/components/calibration_correction.hpp"
#include "training/components/camera_veiling_glare.hpp"
#include "training/components/host_camera_map_cache.hpp"
#include "training/components/ppisp.hpp"
#include "training/joint_adam_codec.hpp"
#include "training/kernels/bilateral_grid.cuh"
#include "training/kernels/densification_kernels.hpp"
#include "training/kernels/gradient_residual.hpp"
#include "training/kernels/mask_preprocess.hpp"
#include "training/kernels/mrnf_kernels.hpp"
#include "training/kernels/ppisp.cuh"
#include "training/kernels/ssim.cuh"
#include "training/morton_reorder.hpp"
#include "training/optimizer/adam_optimizer.hpp"
#include "training/optimizer/cuda/include/adam_api.h"
#include "training/rasterization/gsplat/Common.h"
#include "training/rasterization/gsplat/GeometryFeatures.h"
#include "training/rasterization/gsplat/Intersect.h"
#include "training/rasterization/gsplat/Ops.h"
#include "training/rasterization/gsplat/SphericalBeta.h"
#include "training/rasterization/gsplat/TileBatch.h"
#include "training/rasterization/gsplat_rasterizer.hpp"
#include "training/strategies/mrnf.hpp"
#include "training/trainer.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

    bool has_cuda_device() {
        int count = 0;
        return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    }

    TEST(Phase1PerfTest, UnfilteredGutZeroPixelCenterCullingAndNeedleScan) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;

        constexpr uint32_t kW = 64;
        constexpr uint32_t kH = 64;
        constexpr uint32_t kN = 3;

        // 0: tiny sub-pixel splat at (10.05, 10.05) -> misses all pixel centers (x.5, y.5) -> must cull.
        // 1: tiny sub-pixel splat at (20.50, 20.50) -> hits pixel center (20.5, 20.5) -> must survive.
        // 2: extreme-aspect diagonal needle at (32.5, 32.5) -> must survive with finite footprint.
        const float z = 100.0f;
        const float fx = 64.0f;
        const float fy = 64.0f;
        const float cx = 32.0f;
        const float cy = 32.0f;
        const auto world_xy = [&](const float px, const float py, const ::CameraModelType cam_type) {
            const float u = (px - cx) / fx;
            const float v = (py - cy) / fy;
            if (cam_type == ::CameraModelType::FISHEYE) {
                const float r_theta = std::hypot(u, v);
                if (r_theta > 1e-6f) {
                    const float s = std::tan(r_theta) / r_theta;
                    return std::pair<float, float>{u * s * z, v * s * z};
                }
            }
            return std::pair<float, float>{u * z, v * z};
        };

        // 45-deg Z rotation for splat 2
        const float c45 = std::cos(0.392699f);
        const float s45 = std::sin(0.392699f);
        const Tensor quats = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             c45, 0.0f, 0.0f, s45},
            {kN, 4}, Device::CUDA);

        // Tiny world scale: 0.005 m at z=100, f=64 -> ~0.0032 px sigma (< 0.09 px with margin)
        // Needle splat 2: major ~2.5m (~1.6px sigma), minor ~1e-4m
        const Tensor scales = Tensor::from_vector(
            {std::log(0.005f), std::log(0.005f), std::log(0.005f),
             std::log(0.005f), std::log(0.005f), std::log(0.005f),
             std::log(2.5f), std::log(1e-4f), std::log(1e-4f)},
            {kN, 3}, Device::CUDA);
        const Tensor opacities = Tensor::from_vector({2.0f, 2.0f, 2.0f}, {kN}, Device::CUDA);
        const Tensor viewmat = Tensor::eye(4, Device::CUDA);
        const Tensor K = Tensor::from_vector(
            {fx, 0.0f, cx,
             0.0f, fy, cy,
             0.0f, 0.0f, 1.0f},
            {3, 3}, Device::CUDA);

        Tensor radii = Tensor::zeros({kN, 2}, Device::CUDA, DataType::Int32);
        Tensor means2d = Tensor::zeros({kN, 2}, Device::CUDA);
        Tensor depths = Tensor::zeros({kN}, Device::CUDA);
        Tensor conics = Tensor::zeros({kN, 3}, Device::CUDA);
        UnscentedTransformParameters ut{};

        for (const auto cam_type : {::CameraModelType::PINHOLE, ::CameraModelType::FISHEYE}) {
            const auto p0 = world_xy(10.05f, 10.05f, cam_type);
            const auto p1 = world_xy(20.50f, 20.50f, cam_type);
            const auto p2 = world_xy(32.50f, 32.50f, cam_type);
            const Tensor means = Tensor::from_vector(
                {p0.first, p0.second, z,
                 p1.first, p1.second, z,
                 p2.first, p2.second, z},
                {kN, 3}, Device::CUDA);
            radii.zero_();
            gsplat_lfs::projection_ut_3dgs_fused(
                means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(), opacities.ptr<float>(),
                viewmat.ptr<float>(), nullptr, K.ptr<float>(),
                kN, 1u, kW, kH, 0.3f, 0.01f, 10000.0f, 0.0f,
                /*calc_compensations=*/false, cam_type, ut, ::ShutterType::GLOBAL,
                nullptr, nullptr, nullptr,
                radii.ptr<int32_t>(), means2d.ptr<float>(), depths.ptr<float>(),
                conics.ptr<float>(), nullptr, nullptr, nullptr, kN, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            const auto r_cpu = radii.cpu().to_vector_int();
            const auto c_cpu = conics.cpu().to_vector();

            // Splat 0 misses all pixel centers -> culled!
            EXPECT_EQ(r_cpu[0], 0);
            EXPECT_EQ(r_cpu[1], 0);
            // Splat 1 hits (20.5, 20.5) -> survives with tight radius (1 px)
            EXPECT_GT(r_cpu[2], 0);
            EXPECT_LE(r_cpu[2], 2);
            // Splat 2 extreme needle survives with finite covariance
            EXPECT_GT(r_cpu[4], 0);
            EXPECT_GT(r_cpu[5], 0);
            EXPECT_TRUE(std::isfinite(c_cpu[6]) && c_cpu[6] > 0.0f);
            EXPECT_TRUE(std::isfinite(c_cpu[7]));
            EXPECT_TRUE(std::isfinite(c_cpu[8]) && c_cpu[8] > 0.0f);

            // Tile intersection with sort=false keeps native splat indexing in tiles_per_gauss
            Tensor tiles_per_gauss = Tensor::zeros({kN}, Device::CUDA, DataType::Int32);
            Tensor tile_offsets = Tensor::zeros({(kH / 16) * (kW / 16) + 1}, Device::CUDA, DataType::Int32);
            const auto isect = gsplat_lfs::intersect_tile(
                means2d.ptr<float>(), radii.ptr<int32_t>(), depths.ptr<float>(),
                nullptr, nullptr, 1u, kN, 16u, kW / 16u, kH / 16u,
                false, tiles_per_gauss.ptr<int32_t>(), nullptr,
                tile_offsets.ptr<int32_t>(), {}, conics.ptr<float>(), nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto tpg_cpu = tiles_per_gauss.cpu().to_vector_int();
            EXPECT_EQ(tpg_cpu[0], 0);
            EXPECT_EQ(tpg_cpu[1], 1);
            EXPECT_GE(tpg_cpu[2], 1);
            EXPECT_GT(isect.n_isects, 0);
        }
    }

    TEST(Phase1PerfTest, SplitKHeavyTileParityAndBackwardExactness) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;

        constexpr uint32_t kW = 16;
        constexpr uint32_t kH = 16;
        constexpr uint32_t kTileSize = 16;
        constexpr uint32_t kCDIM = 8;
        constexpr uint32_t kColorStride = gsplat_lfs::splat_color_stride_for_channels(kCDIM);
        constexpr uint32_t kN = 10240; // > kSplitKThreshold (4096) -> multi-chunk Split-K

        std::vector<float> h_means(kN * 3);
        std::vector<float> h_quats(kN * 4);
        std::vector<float> h_scales(kN * 3);
        std::vector<float> h_colors(kN * kColorStride, 0.0f);
        std::vector<float> h_opacities(kN);
        std::vector<int32_t> h_radii(kN * 2, 16);
        std::vector<float> h_means2d(kN * 2);
        std::vector<float> h_conics(kN * 3);
        std::vector<float> h_depths(kN);
        std::vector<int32_t> h_flatten(kN);
        std::vector<uint32_t> h_keys32(kN);

        for (uint32_t i = 0; i < kN; ++i) {
            const float z = 4.0f + 0.01f * static_cast<float>(i);
            // Place most splats near left half so left pixels saturate early,
            // while right pixels stay semi-transparent across chunk boundaries.
            const float px = (i % 4 == 0) ? 11.5f : 3.5f;
            const float py = (i % 3 == 0) ? 11.5f : 4.5f;
            h_means[i * 3 + 0] = (px - 8.0f) * z / 32.0f;
            h_means[i * 3 + 1] = (py - 8.0f) * z / 32.0f;
            h_means[i * 3 + 2] = z;

            h_quats[i * 4 + 0] = 1.0f;
            h_quats[i * 4 + 1] = 0.0f;
            h_quats[i * 4 + 2] = 0.0f;
            h_quats[i * 4 + 3] = 0.0f;

            h_scales[i * 3 + 0] = std::log(1.8f);
            h_scales[i * 3 + 1] = std::log(1.8f);
            h_scales[i * 3 + 2] = std::log(0.4f);

            h_colors[i * kColorStride + 0] = 0.2f + 0.6f * static_cast<float>((i * 17) % 100) / 100.0f;
            h_colors[i * kColorStride + 1] = 0.3f + 0.5f * static_cast<float>((i * 31) % 100) / 100.0f;
            h_colors[i * kColorStride + 2] = 0.1f + 0.7f * static_cast<float>((i * 47) % 100) / 100.0f;
            h_colors[i * kColorStride + 3] = 0.0f;
            h_colors[i * kColorStride + 4] = 0.0f;
            h_colors[i * kColorStride + 5] = -1.0f;

            h_opacities[i] = -5.5f; // sigmoid(-5.5) ~ 0.00407 -> gradual alpha accumulation across chunks
            h_means2d[i * 2 + 0] = px;
            h_means2d[i * 2 + 1] = py;
            h_conics[i * 3 + 0] = 100.0f;
            h_conics[i * 3 + 1] = 0.0f;
            h_conics[i * 3 + 2] = 100.0f;
            h_depths[i] = z;
            h_flatten[i] = static_cast<int32_t>(i);
            h_keys32[i] = 0xFu; // all 4 sub-tiles live
        }

        const Tensor means = Tensor::from_vector(h_means, {kN, 3}, Device::CUDA);
        const Tensor quats = Tensor::from_vector(h_quats, {kN, 4}, Device::CUDA);
        const Tensor scales = Tensor::from_vector(h_scales, {kN, 3}, Device::CUDA);
        const Tensor colors = Tensor::from_vector(h_colors, {kN, kColorStride}, Device::CUDA);
        const Tensor opacities = Tensor::from_vector(h_opacities, {kN}, Device::CUDA);
        const Tensor radii = Tensor::from_vector(h_radii, {kN, 2}, Device::CUDA);
        const Tensor means2d = Tensor::from_vector(h_means2d, {kN, 2}, Device::CUDA);
        const Tensor conics = Tensor::from_vector(h_conics, {kN, 3}, Device::CUDA);
        const Tensor flatten = Tensor::from_vector(h_flatten, {kN}, Device::CUDA);
        const Tensor tile_offsets = Tensor::from_vector(std::vector<int32_t>{0, static_cast<int32_t>(kN)}, {2}, Device::CUDA);
        const Tensor tile_order = Tensor::from_vector(std::vector<int32_t>{0}, {1}, Device::CUDA);
        const Tensor viewmat = Tensor::eye(4, Device::CUDA);
        const Tensor K = Tensor::from_vector(
            {32.0f, 0.0f, 8.0f,
             0.0f, 32.0f, 8.0f,
             0.0f, 0.0f, 1.0f},
            {3, 3}, Device::CUDA);
        const Tensor bg = Tensor::from_vector({0.1f, 0.2f, 0.3f, 0.f, 0.f, 0.f, 0.f, 0.f}, {kCDIM}, Device::CUDA);
        UnscentedTransformParameters ut{};

        auto run_forward = [&](const bool use_splitk, Tensor& keys32_io,
                               Tensor& renders, Tensor& alphas, Tensor& last_ids,
                               Tensor& med_d, Tensor& med_ids, Tensor& med_deltas) {
            renders = Tensor::zeros({kCDIM, kH, kW}, Device::CUDA);
            alphas = Tensor::zeros({kH, kW}, Device::CUDA);
            last_ids = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Int32);
            med_d = Tensor::zeros({kH, kW}, Device::CUDA);
            med_ids = Tensor::full({kH, kW}, -1.0f, Device::CUDA).to(DataType::Int32);
            med_deltas = Tensor::zeros({kH, kW}, Device::CUDA);
            Tensor scratch;
            if (use_splitk) {
                scratch = Tensor::empty({size_t{4} << 20}, Device::CUDA, DataType::UInt8);
            }
            gsplat_lfs::ScreenFootprint fp{};
            fp.means2d = means2d.ptr<float>();
            fp.conics = conics.ptr<float>();
            fp.radii = radii.ptr<int32_t>();
            fp.tile_keys32 = keys32_io.ptr<uint32_t>();
            fp.prune_tile_keys32 = keys32_io.ptr<uint32_t>();
            fp.tile_order = tile_order.ptr<int32_t>();
            fp.splitk_scratch = use_splitk ? scratch.data_ptr() : nullptr;
            fp.splitk_scratch_bytes = use_splitk ? scratch.bytes() : 0u;

            gsplat_lfs::rasterize_to_pixels_from_world_3dgs_fwd(
                means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(),
                colors.ptr<float>(), opacities.ptr<float>(), bg.ptr<float>(),
                nullptr, nullptr, nullptr, nullptr,
                1u, kN, kN, kCDIM, kW, kH, kTileSize,
                viewmat.ptr<float>(), nullptr, K.ptr<float>(),
                ::CameraModelType::PINHOLE, ut, ::ShutterType::GLOBAL,
                nullptr, nullptr, nullptr,
                tile_offsets.ptr<int32_t>(), flatten.ptr<int32_t>(),
                renders.ptr<float>(), alphas.ptr<float>(), last_ids.ptr<int32_t>(),
                nullptr, {}, med_d.ptr<float>(), fp,
                med_ids.ptr<int32_t>(), med_deltas.ptr<float>(), nullptr, 0.0f);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        };

        Tensor keys_ref = Tensor::from_vector(std::vector<int32_t>(h_keys32.begin(), h_keys32.end()), {kN}, Device::CUDA);
        Tensor keys_sk = Tensor::from_vector(std::vector<int32_t>(h_keys32.begin(), h_keys32.end()), {kN}, Device::CUDA);
        Tensor r_ref, a_ref, lid_ref, md_ref, mid_ref, mdel_ref;
        Tensor r_sk, a_sk, lid_sk, md_sk, mid_sk, mdel_sk;

        run_forward(false, keys_ref, r_ref, a_ref, lid_ref, md_ref, mid_ref, mdel_ref);
        run_forward(true, keys_sk, r_sk, a_sk, lid_sk, md_sk, mid_sk, mdel_sk);

        const auto r_ref_v = r_ref.cpu().to_vector();
        const auto r_sk_v = r_sk.cpu().to_vector();
        const auto a_ref_v = a_ref.cpu().to_vector();
        const auto a_sk_v = a_sk.cpu().to_vector();
        const auto lid_ref_v = lid_ref.cpu().to_vector_int();
        const auto lid_sk_v = lid_sk.cpu().to_vector_int();
        const auto md_ref_v = md_ref.cpu().to_vector();
        const auto md_sk_v = md_sk.cpu().to_vector();
        const auto mid_ref_v = mid_ref.cpu().to_vector_int();
        const auto mid_sk_v = mid_sk.cpu().to_vector_int();
        const auto mdel_ref_v = mdel_ref.cpu().to_vector();
        const auto mdel_sk_v = mdel_sk.cpu().to_vector();

        for (size_t i = 0; i < r_ref_v.size(); ++i) {
            EXPECT_NEAR(r_sk_v[i], r_ref_v[i], 2e-5f * std::max(1.0f, std::fabs(r_ref_v[i])))
                << "channel element " << i;
        }
        bool saw_median = false;
        bool saw_saturated = false;
        for (size_t p = 0; p < kW * kH; ++p) {
            EXPECT_NEAR(a_sk_v[p], a_ref_v[p], 1e-5f) << "pixel " << p;
            EXPECT_EQ(lid_sk_v[p], lid_ref_v[p]) << "last_id pixel " << p;
            EXPECT_EQ(mid_sk_v[p], mid_ref_v[p]) << "median_id pixel " << p;
            EXPECT_NEAR(md_sk_v[p], md_ref_v[p], 1e-4f) << "median_depth pixel " << p;
            EXPECT_NEAR(mdel_sk_v[p], mdel_ref_v[p], 1e-4f) << "median_delta pixel " << p;
            if (mid_ref_v[p] >= 0)
                saw_median = true;
            if (a_ref_v[p] > 0.99f)
                saw_saturated = true;
        }
        EXPECT_TRUE(saw_median);
        EXPECT_TRUE(saw_saturated);

        // Verify Split-K never drops any contributor bit kept by serial micro forward,
        // and backward gradients match!
        const auto k_ref_v = keys_ref.cpu().to_vector_int();
        const auto k_sk_v = keys_sk.cpu().to_vector_int();
        for (size_t i = 0; i < kN; ++i) {
            EXPECT_EQ(k_ref_v[i] & ~k_sk_v[i], 0) << "missing pruned key bit at " << i;
        }

        const Tensor v_colors_in = Tensor::ones({kCDIM, kH, kW}, Device::CUDA);
        const Tensor v_alphas_in = Tensor::ones({kH, kW}, Device::CUDA);
        const Tensor v_med_in = Tensor::ones({kH, kW}, Device::CUDA);

        auto run_bwd = [&](const Tensor& a, const Tensor& lid, const Tensor& keys,
                           const Tensor& mids, const Tensor& mdel,
                           Tensor& vm, Tensor& vs, Tensor& vo, Tensor& vc) {
            vm = Tensor::zeros({kN, 3}, Device::CUDA);
            Tensor vq = Tensor::zeros({kN, 4}, Device::CUDA);
            vs = Tensor::zeros({kN, 3}, Device::CUDA);
            vc = Tensor::zeros({kN, kColorStride}, Device::CUDA);
            vo = Tensor::zeros({kN}, Device::CUDA);
            gsplat_lfs::ScreenFootprint fp{};
            fp.means2d = means2d.ptr<float>();
            fp.conics = conics.ptr<float>();
            fp.radii = radii.ptr<int32_t>();
            fp.tile_keys32 = keys.ptr<uint32_t>();
            fp.tile_order = tile_order.ptr<int32_t>();
            gsplat_lfs::ExtraDepthBwd ed{};
            ed.v_median_depth = v_med_in.ptr<float>();
            ed.median_ids = mids.ptr<int32_t>();
            ed.median_deltas = mdel.ptr<float>();
            gsplat_lfs::rasterize_to_pixels_from_world_3dgs_bwd(
                means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(),
                colors.ptr<float>(), opacities.ptr<float>(), bg.ptr<float>(),
                nullptr, nullptr, nullptr, nullptr,
                1u, kN, kN, kCDIM, kW, kH, kTileSize,
                viewmat.ptr<float>(), nullptr, K.ptr<float>(),
                ::CameraModelType::PINHOLE, ut, ::ShutterType::GLOBAL,
                nullptr, nullptr, nullptr,
                tile_offsets.ptr<int32_t>(), flatten.ptr<int32_t>(),
                a.ptr<float>(), lid.ptr<int32_t>(),
                v_colors_in.ptr<float>(), v_alphas_in.ptr<float>(),
                vm.ptr<float>(), vq.ptr<float>(), vs.ptr<float>(),
                vc.ptr<float>(), vo.ptr<float>(),
                nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, {}, fp, {}, nullptr, {}, false, ed, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        };

        Tensor vm_ref, vs_ref, vo_ref, vc_ref;
        Tensor vm_sk, vs_sk, vo_sk, vc_sk;
        run_bwd(a_ref, lid_ref, keys_ref, mid_ref, mdel_ref, vm_ref, vs_ref, vo_ref, vc_ref);
        run_bwd(a_sk, lid_sk, keys_sk, mid_sk, mdel_sk, vm_sk, vs_sk, vo_sk, vc_sk);

        const auto vm0 = vm_ref.cpu().to_vector();
        const auto vm1 = vm_sk.cpu().to_vector();
        const auto vo0 = vo_ref.cpu().to_vector();
        const auto vo1 = vo_sk.cpu().to_vector();
        for (size_t i = 0; i < vo0.size(); ++i) {
            EXPECT_NEAR(vo1[i], vo0[i], 1e-4f * std::max(1.0f, std::fabs(vo0[i]))) << "v_opac " << i;
        }
        for (size_t i = 0; i < vm0.size(); ++i) {
            EXPECT_NEAR(vm1[i], vm0[i], 1e-4f * std::max(1.0f, std::fabs(vm0[i]))) << "v_means " << i;
        }
    }

    TEST(Phase1PerfTest, TileOrder32BitDescendingAbove65535) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;

        // 4 tiles with counts: 50000, 120000, 70000, 95000
        // Old 16-bit LPT clamped >65535 all to 65535; 32-bit must sort [1, 3, 2, 0].
        const Tensor offsets = Tensor::from_vector(
            std::vector<int32_t>{0, 50000, 170000, 240000, 335000}, {5}, Device::CUDA);
        Tensor keys = Tensor::zeros({4}, Device::CUDA, DataType::Int32);
        Tensor keys_alt = Tensor::zeros({4}, Device::CUDA, DataType::Int32);
        Tensor vals = Tensor::zeros({4}, Device::CUDA, DataType::Int32);
        Tensor vals_alt = Tensor::zeros({4}, Device::CUDA, DataType::Int32);
        const size_t ws_bytes = gsplat_lfs::query_tile_order_workspace_bytes(4u, nullptr);
        Tensor ws = Tensor::empty({std::max<size_t>(ws_bytes, 1)}, Device::CUDA, DataType::UInt8);

        const int32_t* order_ptr = gsplat_lfs::sort_tiles_by_count_descending(
            offsets.ptr<int32_t>(), 4u,
            reinterpret_cast<uint32_t*>(keys.ptr<int32_t>()),
            reinterpret_cast<uint32_t*>(keys_alt.ptr<int32_t>()),
            vals.ptr<int32_t>(), vals_alt.ptr<int32_t>(),
            nullptr, ws.data_ptr(), ws_bytes);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<int32_t> got(4, -1);
        ASSERT_EQ(cudaMemcpy(got.data(), order_ptr, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(got, (std::vector<int32_t>{1, 3, 2, 0}));
    }

    TEST(Phase1PerfTest, OptimizerPooledGradShortStepRangeZeroEncodeAndLazyRayDepth) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        // 1) Pooled grad short-step + range zero-encode across 256-splat block boundary (250 -> 270)
        constexpr size_t kOldN = 250;
        constexpr size_t kNewN = 270;
        SplatData splats(
            0,
            Tensor::zeros({kOldN, 3}, Device::CUDA),
            Tensor::zeros({kOldN, 1, 3}, Device::CUDA),
            Tensor::empty({kOldN, 0, 3}, Device::CUDA),
            Tensor::full({kOldN, 3}, -2.0f, Device::CUDA),
            Tensor::zeros({kOldN, 4}, Device::CUDA),
            Tensor::zeros({kOldN, 1}, Device::CUDA),
            1.0f);
        splats.rotation_raw().slice(1, 0, 1).fill_(1.0f);
        splats.init_spherical_beta(2, 0.1f);

        AdamOptimizer opt(splats, AdamConfig{});
        opt.allocate_gradients();
        opt.zero_grad(0);
        // Run 2 steps so block 0 has non-zero joint bounds on Sh0 and SbParams
        opt.get_grad(ParamType::Sh0).fill_(0.25f);
        opt.get_grad(ParamType::SbParams).fill_(0.1f);
        opt.step(1);
        opt.get_grad(ParamType::Sh0).fill_(0.5f);
        opt.get_grad(ParamType::SbParams).fill_(0.2f);
        const void* sh0_grad_ptr_before = opt.get_grad(ParamType::Sh0).data_ptr();
        const void* sb_grad_ptr_before = opt.get_grad(ParamType::SbParams).data_ptr();

        // Append 20 rows across the 256-splat block boundary without releasing Sh0/SbParams grad
        // Note: add_new_params() appends the new rows to splats in-place.
        const size_t kAdd = kNewN - kOldN;
        opt.add_new_params(ParamType::Means, Tensor::zeros({kAdd, 3}, Device::CUDA), true);
        opt.add_new_params(ParamType::Sh0, Tensor::zeros({kAdd, 1, 3}, Device::CUDA), true);
        opt.add_new_params(ParamType::Scaling, Tensor::full({kAdd, 3}, -2.0f, Device::CUDA), true);
        opt.add_new_params(ParamType::Rotation, Tensor::zeros({kAdd, 4}, Device::CUDA), true);
        opt.add_new_params(ParamType::Opacity, Tensor::zeros({kAdd, 1}, Device::CUDA), true);
        opt.add_new_params(
            ParamType::SbParams,
            SplatData::make_spherical_beta_rows(kAdd, 2, 7u, 0.1f).cuda().to(DataType::Float16),
            true);

        // Neither Sh0 nor SbParams grad should have been reallocated to kNewN during growth
        const auto* sh0_state = opt.get_state(ParamType::Sh0);
        const auto* sb_state = opt.get_state(ParamType::SbParams);
        ASSERT_NE(sh0_state, nullptr);
        ASSERT_NE(sb_state, nullptr);
        EXPECT_EQ(sh0_state->grad.data_ptr(), sh0_grad_ptr_before);
        EXPECT_EQ(sb_state->grad.data_ptr(), sb_grad_ptr_before);
        EXPECT_EQ(sh0_state->grad.shape()[0], kOldN);
        EXPECT_EQ(sb_state->grad.shape()[0], kOldN);

        // Verify range zero-encoding decoded the appended rows [250..270) to exact (0, 0)
        // by verifying step(2) with zero grad on rows >= kOldN does not crash and leaves
        // appended Sh0 rows untouched while updating rows < kOldN.
        opt.step(2);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto sh0_after = splats.sh0().cpu().to_vector();
        EXPECT_NE(sh0_after[0], 0.0f);
        for (size_t i = kOldN; i < kNewN; ++i) {
            EXPECT_FLOAT_EQ(sh0_after[i * 3 + 0], 0.0f);
            EXPECT_FLOAT_EQ(sh0_after[i * 3 + 1], 0.0f);
            EXPECT_FLOAT_EQ(sh0_after[i * 3 + 2], 0.0f);
        }

        // Calling get_grad() externally after growth lazily materializes full kNewN rows
        EXPECT_EQ(opt.get_grad(ParamType::SbParams).shape()[0], kNewN);

        // 2) Lazy _ray_depth_state allocation in MRNF
        SplatData mrnf_splats(
            0,
            Tensor::zeros({32, 3}, Device::CUDA),
            Tensor::zeros({32, 1, 3}, Device::CUDA),
            Tensor::empty({32, 0, 3}, Device::CUDA),
            Tensor::full({32, 3}, -2.0f, Device::CUDA),
            Tensor::zeros({32, 4}, Device::CUDA),
            Tensor::zeros({32, 1}, Device::CUDA),
            1.0f);
        mrnf_splats.rotation_raw().slice(1, 0, 1).fill_(1.0f);
        MRNF mrnf(mrnf_splats);
        auto params = param::OptimizationParameters::mrnf_defaults();
        params.ray_depth_lr = 0.01f;
        mrnf.initialize(params);
        // Should remain unallocated after initialize when no un-skipped ray-depth step ran
        EXPECT_FALSE(mrnf.get_optimizer().ray_depth_state().is_valid());

        const Tensor cam_pos = Tensor::zeros({3}, Device::CUDA);
        mrnf.get_optimizer().set_ray_depth_view(cam_pos.ptr<float>(), 100.0f);
        mrnf.get_optimizer().skip_ray_depth_step();
        mrnf.step(1);
        EXPECT_FALSE(mrnf.get_optimizer().ray_depth_state().is_valid());

        // First un-skipped step with a camera position triggers lazy allocation
        mrnf.get_optimizer().get_grad(ParamType::Means).fill_(0.01f);
        mrnf.get_optimizer().set_ray_depth_view(cam_pos.ptr<float>(), 100.0f);
        mrnf.step(2);
        EXPECT_TRUE(mrnf.get_optimizer().ray_depth_state().is_valid());
        EXPECT_EQ(mrnf.get_optimizer().ray_depth_state().shape()[0], 32u);
    }

    TEST(Phase1PerfTest, RadialSortDepthIsRotationInvariantForPinholeAndFisheye) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;

        constexpr uint32_t kW = 160;
        constexpr uint32_t kH = 160;
        constexpr uint32_t kN = 2;

        // Splat 0: front wall center at (0, 0, 2.50) -> r = 2.50m
        // Splat 1: recessed upper wall at (0, -0.35, 2.60) -> r = hypot(0.35, 2.60) ≈ 2.62345m > 2.50m.
        // Under a 35-deg downward camera pitch around the same camera center, z_cam inverts
        // (1.929 < 2.048), whereas radial sort_depth must remain invariant and keep 0 < 1.
        const float r0_expected = 2.50f;
        const float r1_expected = std::hypot(0.35f, 2.60f);
        const Tensor means = Tensor::from_vector(
            {0.0f, 0.0f, 2.50f,
             0.0f, -0.35f, 2.60f},
            {kN, 3}, Device::CUDA);
        const Tensor quats = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f},
            {kN, 4}, Device::CUDA);
        const Tensor scales = Tensor::from_vector(
            {std::log(0.05f), std::log(0.05f), std::log(0.01f),
             std::log(0.05f), std::log(0.05f), std::log(0.01f)},
            {kN, 3}, Device::CUDA);
        const Tensor opacities = Tensor::from_vector({2.0f, 2.0f}, {kN}, Device::CUDA);
        const Tensor K = Tensor::from_vector(
            {64.0f, 0.0f, 80.0f,
             0.0f, 64.0f, 80.0f,
             0.0f, 0.0f, 1.0f},
            {3, 3}, Device::CUDA);

        const float theta = 35.0f * 3.14159265358979323846f / 180.0f;
        const float ct = std::cos(theta);
        const float st = std::sin(theta);
        const Tensor view_level = Tensor::eye(4, Device::CUDA);
        const Tensor view_pitched = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 0.0f,
             0.0f, ct, -st, 0.0f,
             0.0f, st, ct, 0.0f,
             0.0f, 0.0f, 0.0f, 1.0f},
            {4, 4}, Device::CUDA);

        Tensor radii = Tensor::zeros({kN, 2}, Device::CUDA, DataType::Int32);
        Tensor means2d = Tensor::zeros({kN, 2}, Device::CUDA);
        Tensor depths = Tensor::zeros({kN}, Device::CUDA);
        Tensor conics = Tensor::zeros({kN, 3}, Device::CUDA);
        UnscentedTransformParameters ut{};

        for (const auto cam_type : {::CameraModelType::PINHOLE, ::CameraModelType::FISHEYE}) {
            for (const Tensor* vm : {&view_level, &view_pitched}) {
                radii.zero_();
                depths.zero_();
                gsplat_lfs::projection_ut_3dgs_fused(
                    means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(), opacities.ptr<float>(),
                    vm->ptr<float>(), nullptr, K.ptr<float>(),
                    kN, 1u, kW, kH, 0.3f, 0.01f, 10000.0f, 0.0f,
                    /*calc_compensations=*/false, cam_type, ut, ::ShutterType::GLOBAL,
                    nullptr, nullptr, nullptr,
                    radii.ptr<int32_t>(), means2d.ptr<float>(), depths.ptr<float>(),
                    conics.ptr<float>(), nullptr, nullptr, nullptr, kN, nullptr);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

                const auto r_cpu = radii.cpu().to_vector_int();
                const auto d_cpu = depths.cpu().to_vector();
                EXPECT_GT(r_cpu[0], 0);
                EXPECT_GT(r_cpu[1], 0);
                EXPECT_GT(r_cpu[2], 0);
                EXPECT_GT(r_cpu[3], 0);
                EXPECT_NEAR(d_cpu[0], r0_expected, 1e-4f);
                EXPECT_NEAR(d_cpu[1], r1_expected, 1e-4f);
                EXPECT_LT(d_cpu[0], d_cpu[1]);
            }
        }
    }

    TEST(Phase1PerfTest, BwdSplatCdim8ExtraParityVsPerPixelReference) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;

        constexpr uint32_t kW = 16;
        constexpr uint32_t kH = 16;
        constexpr uint32_t kPixels = kW * kH;
        constexpr uint32_t kTileSize = 16;
        constexpr uint32_t kCDIM = 8;
        constexpr uint32_t kN = 12;

        // Distinct start/end poses so ROLLING_TOP_TO_BOTTOM exercises per-row s_ray_o[u] and R_inv[u].
        const float pitch = 0.08f;
        const float cp = std::cos(pitch);
        const float sp = std::sin(pitch);
        const Tensor view0 = Tensor::eye(4, Device::CUDA);
        const Tensor view1 = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 0.35f,
             0.0f, cp, -sp, -0.20f,
             0.0f, sp, cp, 0.15f,
             0.0f, 0.0f, 0.0f, 1.0f},
            {4, 4}, Device::CUDA);
        const Tensor K = Tensor::from_vector(
            {18.0f, 0.0f, 8.0f,
             0.0f, 18.0f, 8.0f,
             0.0f, 0.0f, 1.0f},
            {3, 3}, Device::CUDA);
        const Tensor radial = Tensor::from_vector({-0.02f, 0.005f, 0.0f, 0.0f}, {4}, Device::CUDA);
        const Tensor bg = Tensor::from_vector(
            {0.08f, 0.12f, 0.16f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, {kCDIM}, Device::CUDA);

        Tensor unit_rays = Tensor::empty({kH, kW, 3}, Device::CUDA);
        gsplat_lfs::geometry_camera_rays(
            unit_rays.ptr<float>(), kW, kH, K.ptr<float>(), ::CameraModelType::FISHEYE,
            radial.ptr<float>(), nullptr, nullptr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        constexpr uint32_t kColorStride = gsplat_lfs::splat_color_stride_for_channels(kCDIM);
        std::vector<float> h_means(kN * 3);
        std::vector<float> h_quats(kN * 4);
        std::vector<float> h_scales(kN * 3);
        std::vector<float> h_colors(kN * kColorStride, 0.0f);
        std::vector<float> h_opacities(kN);
        std::vector<int32_t> h_radii(kN * 2, 16);
        std::vector<float> h_means2d(kN * 2);
        std::vector<float> h_conics(kN * 3);
        std::vector<int32_t> h_flatten(kN);
        std::vector<uint32_t> h_keys32(kN, 0xFu);

        for (uint32_t i = 0; i < kN; ++i) {
            const float z = 2.0f + 0.45f * static_cast<float>(i);
            const float px = 3.0f + 2.5f * static_cast<float>(i % 4) + 0.4f * static_cast<float>(i / 4);
            const float py = 3.0f + 3.0f * static_cast<float>((i * 3) % 4);
            h_means[i * 3 + 0] = (px - 8.0f) * z / 18.0f;
            h_means[i * 3 + 1] = (py - 8.0f) * z / 18.0f;
            h_means[i * 3 + 2] = z;

            const float ang = 0.25f * static_cast<float>(i);
            h_quats[i * 4 + 0] = std::cos(ang * 0.5f);
            h_quats[i * 4 + 1] = 0.6f * std::sin(ang * 0.5f);
            h_quats[i * 4 + 2] = -0.5f * std::sin(ang * 0.5f);
            h_quats[i * 4 + 3] = 0.6245f * std::sin(ang * 0.5f);

            h_scales[i * 3 + 0] = std::log(1.6f + 0.1f * static_cast<float>(i % 3));
            h_scales[i * 3 + 1] = std::log(1.4f + 0.12f * static_cast<float>((i + 1) % 3));
            h_scales[i * 3 + 2] = std::log(0.45f + 0.05f * static_cast<float>(i % 2));

            h_colors[i * kColorStride + 0] = 0.15f + 0.07f * static_cast<float>(i);
            h_colors[i * kColorStride + 1] = 0.85f - 0.05f * static_cast<float>(i);
            h_colors[i * kColorStride + 2] = 0.25f + 0.06f * static_cast<float>((i * 5) % 11);
            h_colors[i * kColorStride + 3] = 0.2f * std::sin(static_cast<float>(i));
            h_colors[i * kColorStride + 4] = 0.2f * std::cos(static_cast<float>(i));
            h_colors[i * kColorStride + 5] = -0.8f;

            h_opacities[i] = -0.9f + 0.18f * static_cast<float>(i % 5);
            h_means2d[i * 2 + 0] = px;
            h_means2d[i * 2 + 1] = py;
            h_conics[i * 3 + 0] = 1.0f;
            h_conics[i * 3 + 1] = 0.0f;
            h_conics[i * 3 + 2] = 1.0f;
            h_flatten[i] = static_cast<int32_t>(i);
        }

        const Tensor means = Tensor::from_vector(h_means, {kN, 3}, Device::CUDA);
        const Tensor quats = Tensor::from_vector(h_quats, {kN, 4}, Device::CUDA);
        const Tensor scales = Tensor::from_vector(h_scales, {kN, 3}, Device::CUDA);
        const Tensor colors = Tensor::from_vector(h_colors, {kN, kColorStride}, Device::CUDA);
        const Tensor opacities = Tensor::from_vector(h_opacities, {kN}, Device::CUDA);
        const Tensor radii = Tensor::from_vector(h_radii, {kN, 2}, Device::CUDA);
        const Tensor means2d = Tensor::from_vector(h_means2d, {kN, 2}, Device::CUDA);
        const Tensor conics = Tensor::from_vector(h_conics, {kN, 3}, Device::CUDA);
        const Tensor flatten = Tensor::from_vector(h_flatten, {kN}, Device::CUDA);
        const Tensor keys32 = Tensor::from_vector(std::vector<int32_t>(h_keys32.begin(), h_keys32.end()), {kN}, Device::CUDA);
        const Tensor tile_offsets = Tensor::from_vector(std::vector<int32_t>{0, static_cast<int32_t>(kN)}, {2}, Device::CUDA);
        const Tensor tile_order = Tensor::from_vector(std::vector<int32_t>{0}, {1}, Device::CUDA);

        Tensor renders = Tensor::zeros({kCDIM, kH, kW}, Device::CUDA);
        Tensor alphas = Tensor::zeros({kH, kW}, Device::CUDA);
        Tensor last_ids = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Int32);
        Tensor med_depth = Tensor::zeros({kH, kW}, Device::CUDA);
        Tensor med_ids = Tensor::full({kH, kW}, -1.0f, Device::CUDA).to(DataType::Int32);
        Tensor med_deltas = Tensor::zeros({kH, kW}, Device::CUDA);
        UnscentedTransformParameters ut{};

        gsplat_lfs::rasterize_to_pixels_from_world_3dgs_fwd(
            means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(),
            colors.ptr<float>(), opacities.ptr<float>(), bg.ptr<float>(),
            nullptr, nullptr, nullptr, nullptr,
            1u, kN, kN, kCDIM, kW, kH, kTileSize,
            view0.ptr<float>(), view1.ptr<float>(), K.ptr<float>(),
            ::CameraModelType::FISHEYE, ut, ::ShutterType::ROLLING_TOP_TO_BOTTOM,
            radial.ptr<float>(), nullptr, nullptr,
            tile_offsets.ptr<int32_t>(), flatten.ptr<int32_t>(),
            renders.ptr<float>(), alphas.ptr<float>(), last_ids.ptr<int32_t>(),
            nullptr, {}, med_depth.ptr<float>(), {},
            med_ids.ptr<int32_t>(), med_deltas.ptr<float>(), nullptr, 0.0f);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<float> h_v_colors(kCDIM * kPixels);
        std::vector<float> h_v_alphas(kPixels);
        std::vector<float> h_v_med(kPixels);
        std::vector<float> h_fs_lim(kPixels);
        std::vector<float> h_fs_w(kPixels);
        std::vector<float> h_v_d_vo(kPixels);
        std::vector<float> h_cv_pw(kPixels);
        std::vector<float> h_err(kPixels);
        std::vector<__half> h_edge_fp16(kPixels);
        double cv_pw_sum = 0.0;

        for (uint32_t p = 0; p < kPixels; ++p) {
            const float fp = static_cast<float>(p);
            for (uint32_t c = 0; c < kCDIM; ++c) {
                h_v_colors[c * kPixels + p] = 0.15f * std::sin(fp * 0.13f + static_cast<float>(c) * 0.7f);
            }
            h_v_alphas[p] = 0.12f * std::cos(fp * 0.19f);
            h_v_med[p] = 0.2f * std::sin(fp * 0.23f + 0.4f);
            h_fs_lim[p] = (p % 3 == 0) ? 0.0f : (3.2f + 0.5f * static_cast<float>(p % 4));
            h_fs_w[p] = (p % 3 == 0) ? 0.0f : (0.05f + 0.01f * static_cast<float>(p % 5));
            h_v_d_vo[p] = 0.09f * std::cos(fp * 0.29f);
            h_cv_pw[p] = 0.2f + 0.1f * static_cast<float>(p % 7);
            cv_pw_sum += h_cv_pw[p];
            h_err[p] = 0.05f * static_cast<float>((p % 6) + 1);
            h_edge_fp16[p] = __float2half(0.1f + 0.05f * static_cast<float>(p % 5));
        }

        const Tensor v_render_colors = Tensor::from_vector(h_v_colors, {kCDIM, kH, kW}, Device::CUDA);
        const Tensor v_render_alphas = Tensor::from_vector(h_v_alphas, {kH, kW}, Device::CUDA);
        const Tensor v_med = Tensor::from_vector(h_v_med, {kH, kW}, Device::CUDA);
        const Tensor fs_lim = Tensor::from_vector(h_fs_lim, {kH, kW}, Device::CUDA);
        const Tensor fs_w = Tensor::from_vector(h_fs_w, {kH, kW}, Device::CUDA);
        const Tensor v_d_vo = Tensor::from_vector(h_v_d_vo, {kH, kW}, Device::CUDA);
        const Tensor cv_pw = Tensor::from_vector(h_cv_pw, {kH, kW}, Device::CUDA);
        const Tensor cv_pw_sum_t = Tensor::from_vector({static_cast<float>(cv_pw_sum)}, {1}, Device::CUDA);
        const Tensor err_map = Tensor::from_vector(h_err, {kH, kW}, Device::CUDA);
        Tensor edge_fp16 = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float16);
        ASSERT_EQ(cudaMemcpy(edge_fp16.data_ptr(), h_edge_fp16.data(),
                             h_edge_fp16.size() * sizeof(__half), cudaMemcpyHostToDevice),
                  cudaSuccess);

        struct BwdOutputs {
            Tensor v_means, v_quats, v_scales, v_colors, v_opacities;
            Tensor edge_score, blend_peak, cv_loss;
        };

        auto run_bwd = [&](const bool use_splat, const bool value_only_geom) {
            BwdOutputs o;
            o.v_means = Tensor::zeros({kN, 3}, Device::CUDA);
            o.v_quats = Tensor::zeros({kN, 4}, Device::CUDA);
            o.v_scales = Tensor::zeros({kN, 3}, Device::CUDA);
            o.v_colors = Tensor::zeros({kN, kColorStride}, Device::CUDA);
            o.v_opacities = Tensor::zeros({kN}, Device::CUDA);
            o.edge_score = Tensor::zeros({kN}, Device::CUDA);
            o.blend_peak = Tensor::zeros({kN}, Device::CUDA);
            o.cv_loss = Tensor::zeros({1}, Device::CUDA);
            Tensor dens_w = Tensor::zeros({kN}, Device::CUDA);
            Tensor dens_e = Tensor::zeros({kN}, Device::CUDA);

            gsplat_lfs::ScreenFootprint fp{};
            if (use_splat) {
                fp.means2d = means2d.ptr<float>();
                fp.conics = conics.ptr<float>();
                fp.radii = radii.ptr<int32_t>();
                fp.tile_keys32 = keys32.ptr<uint32_t>();
                fp.tile_order = tile_order.ptr<int32_t>();
                fp.unit_rays = unit_rays.ptr<float>();
            }
            gsplat_lfs::ColorVarianceRender cv{};
            cv.render_colors = renders.ptr<float>();
            cv.pixel_weight = cv_pw.ptr<float>();
            cv.pixel_weight_sum = cv_pw_sum_t.ptr<float>();
            cv.loss_out = o.cv_loss.ptr<float>();
            cv.weight = 0.25f;

            gsplat_lfs::ExtraDepthBwd ed{};
            ed.v_median_depth = v_med.ptr<float>();
            ed.median_ids = med_ids.ptr<int32_t>();
            ed.median_deltas = med_deltas.ptr<float>();
            ed.free_space_limit = fs_lim.ptr<float>();
            ed.free_space_weight = fs_w.ptr<float>();
            ed.v_depth_value_only = v_d_vo.ptr<float>();
            ed.value_only_depth_channel = false;
            ed.value_only_normal_grad = value_only_geom;
            ed.value_only_median_alpha = value_only_geom;

            gsplat_lfs::rasterize_to_pixels_from_world_3dgs_bwd(
                means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(),
                colors.ptr<float>(), opacities.ptr<float>(), bg.ptr<float>(),
                nullptr, nullptr, nullptr, nullptr,
                1u, kN, kN, kCDIM, kW, kH, kTileSize,
                view0.ptr<float>(), view1.ptr<float>(), K.ptr<float>(),
                ::CameraModelType::FISHEYE, ut, ::ShutterType::ROLLING_TOP_TO_BOTTOM,
                radial.ptr<float>(), nullptr, nullptr,
                tile_offsets.ptr<int32_t>(), flatten.ptr<int32_t>(),
                alphas.ptr<float>(), last_ids.ptr<int32_t>(),
                v_render_colors.ptr<float>(), v_render_alphas.ptr<float>(),
                o.v_means.ptr<float>(), o.v_quats.ptr<float>(), o.v_scales.ptr<float>(),
                o.v_colors.ptr<float>(), o.v_opacities.ptr<float>(),
                dens_w.ptr<float>(), dens_e.ptr<float>(), err_map.ptr<float>(),
                edge_fp16.data_ptr(), o.edge_score.ptr<float>(),
                nullptr, {}, fp, cv, o.blend_peak.ptr<float>(), {}, /*edge_weight_fp16=*/true, ed, nullptr);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return o;
        };

        auto check_parity = [](const BwdOutputs& got, const BwdOutputs& ref, const char* label) {
            auto max_abs_diff = [](const Tensor& a, const Tensor& b) {
                const auto av = a.cpu().to_vector();
                const auto bv = b.cpu().to_vector();
                EXPECT_EQ(av.size(), bv.size());
                float mx = 0.0f;
                for (size_t i = 0; i < av.size(); ++i) {
                    EXPECT_TRUE(std::isfinite(av[i])) << "non-finite got at " << i;
                    EXPECT_TRUE(std::isfinite(bv[i])) << "non-finite ref at " << i;
                    mx = std::max(mx, std::fabs(av[i] - bv[i]));
                }
                return mx;
            };
            EXPECT_LE(max_abs_diff(got.v_means, ref.v_means), 1e-5f) << label << " v_means";
            EXPECT_LE(max_abs_diff(got.v_quats, ref.v_quats), 1e-5f) << label << " v_quats";
            EXPECT_LE(max_abs_diff(got.v_scales, ref.v_scales), 1e-5f) << label << " v_scales";
            EXPECT_LE(max_abs_diff(got.v_colors, ref.v_colors), 1e-5f) << label << " v_colors";
            EXPECT_LE(max_abs_diff(got.v_opacities, ref.v_opacities), 1e-5f) << label << " v_opacities";
            EXPECT_LE(max_abs_diff(got.edge_score, ref.edge_score), 1e-5f) << label << " edge_score";
            EXPECT_LE(max_abs_diff(got.blend_peak, ref.blend_peak), 1e-5f) << label << " blend_peak";
            EXPECT_LE(max_abs_diff(got.cv_loss, ref.cv_loss), 1e-5f) << label << " cv_loss";
        };

        // 1) Value-only geometry specialization path (kValueOnlyGeom=true on CDIM=8 Extra).
        const BwdOutputs ref_vo = run_bwd(/*use_splat=*/false, /*value_only_geom=*/true);
        const BwdOutputs splat_vo = run_bwd(/*use_splat=*/true, /*value_only_geom=*/true);
        check_parity(splat_vo, ref_vo, "value_only_geom=true");

        // Ensure outputs are genuinely non-zero (test cannot pass vacuously).
        auto max_abs_val = [](const Tensor& t) {
            float mx = 0.0f;
            for (const float v : t.cpu().to_vector()) {
                mx = std::max(mx, std::fabs(v));
            }
            return mx;
        };
        EXPECT_GT(max_abs_val(ref_vo.v_means), 0.0f);
        EXPECT_GT(max_abs_val(ref_vo.v_colors), 0.0f);
        EXPECT_GT(max_abs_val(ref_vo.edge_score), 0.0f);
        EXPECT_GT(max_abs_val(ref_vo.blend_peak), 0.0f);
        EXPECT_GT(max_abs_val(ref_vo.cv_loss), 0.0f);

        // 2) Full geometry path (value_only_median_alpha=false) must fall back to per-pixel identically.
        const BwdOutputs ref_full = run_bwd(/*use_splat=*/false, /*value_only_geom=*/false);
        const BwdOutputs fb_full = run_bwd(/*use_splat=*/true, /*value_only_geom=*/false);
        check_parity(fb_full, ref_full, "value_only_geom=false_fallback");
    }

    TEST(Phase1PerfTest, BwdSplatActivePixelCompactionAndZeroSupervisionSubtile) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;

        constexpr uint32_t kW = 32;
        constexpr uint32_t kH = 16;
        constexpr uint32_t kPixels = kW * kH;
        constexpr uint32_t kTileSize = 16;
        constexpr uint32_t kCDIM = 8;
        constexpr uint32_t kNLeft = 3;
        constexpr uint32_t kNRight = 5;
        constexpr uint32_t kN = kNLeft + kNRight;

        const float pitch = 0.06f;
        const float cp = std::cos(pitch);
        const float sp = std::sin(pitch);
        const Tensor view0 = Tensor::eye(4, Device::CUDA);
        const Tensor view1 = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 0.25f,
             0.0f, cp, -sp, -0.15f,
             0.0f, sp, cp, 0.10f,
             0.0f, 0.0f, 0.0f, 1.0f},
            {4, 4}, Device::CUDA);
        const Tensor K = Tensor::from_vector(
            {20.0f, 0.0f, 16.0f,
             0.0f, 20.0f, 8.0f,
             0.0f, 0.0f, 1.0f},
            {3, 3}, Device::CUDA);
        const Tensor bg = Tensor::from_vector(
            {0.05f, 0.09f, 0.13f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, {kCDIM}, Device::CUDA);

        Tensor unit_rays_valid = Tensor::empty({kH, kW, 3}, Device::CUDA);
        gsplat_lfs::geometry_camera_rays(
            unit_rays_valid.ptr<float>(), kW, kH, K.ptr<float>(), ::CameraModelType::FISHEYE,
            nullptr, nullptr, nullptr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        constexpr uint32_t kColorStride = gsplat_lfs::splat_color_stride_for_channels(kCDIM);
        std::vector<float> h_means(kN * 3);
        std::vector<float> h_quats(kN * 4);
        std::vector<float> h_scales(kN * 3);
        std::vector<float> h_colors(kN * kColorStride, 0.0f);
        std::vector<float> h_opacities(kN);
        std::vector<int32_t> h_radii(kN * 2, 16);
        std::vector<float> h_means2d(kN * 2);
        std::vector<float> h_conics(kN * 3);
        std::vector<int32_t> h_flatten(kN);
        std::vector<uint32_t> h_keys32(kN, 0xFu);

        for (uint32_t i = 0; i < kN; ++i) {
            const bool is_left = i < kNLeft;
            const uint32_t local_i = is_left ? i : (i - kNLeft);
            const float px = is_left ? (4.0f + 3.0f * static_cast<float>(local_i))
                                     : (19.0f + 2.5f * static_cast<float>(local_i));
            const float py = 4.0f + 2.2f * static_cast<float>(local_i % 4);
            const float z = 2.2f + 0.5f * static_cast<float>(local_i);
            h_means[i * 3 + 0] = (px - 16.0f) * z / 20.0f;
            h_means[i * 3 + 1] = (py - 8.0f) * z / 20.0f;
            h_means[i * 3 + 2] = z;

            h_quats[i * 4 + 0] = 1.0f;
            h_quats[i * 4 + 1] = 0.0f;
            h_quats[i * 4 + 2] = 0.0f;
            h_quats[i * 4 + 3] = 0.0f;
            h_scales[i * 3 + 0] = std::log(1.8f);
            h_scales[i * 3 + 1] = std::log(1.6f);
            h_scales[i * 3 + 2] = std::log(0.5f);
            h_colors[i * kColorStride + 0] = 0.25f + 0.1f * static_cast<float>(local_i);
            h_colors[i * kColorStride + 1] = 0.75f - 0.08f * static_cast<float>(local_i);
            h_colors[i * kColorStride + 2] = 0.35f + 0.09f * static_cast<float>(local_i);
            h_colors[i * kColorStride + 3] = 0.1f;
            h_colors[i * kColorStride + 4] = -0.1f;
            h_colors[i * kColorStride + 5] = -0.9f;
            h_opacities[i] = -0.3f + 0.2f * static_cast<float>(local_i);
            h_means2d[i * 2 + 0] = px;
            h_means2d[i * 2 + 1] = py;
            h_conics[i * 3 + 0] = 1.0f;
            h_conics[i * 3 + 1] = 0.0f;
            h_conics[i * 3 + 2] = 1.0f;
            h_flatten[i] = static_cast<int32_t>(i);
        }

        const Tensor means = Tensor::from_vector(h_means, {kN, 3}, Device::CUDA);
        const Tensor quats = Tensor::from_vector(h_quats, {kN, 4}, Device::CUDA);
        const Tensor scales = Tensor::from_vector(h_scales, {kN, 3}, Device::CUDA);
        const Tensor colors = Tensor::from_vector(h_colors, {kN, kColorStride}, Device::CUDA);
        const Tensor opacities = Tensor::from_vector(h_opacities, {kN}, Device::CUDA);
        const Tensor radii = Tensor::from_vector(h_radii, {kN, 2}, Device::CUDA);
        const Tensor means2d = Tensor::from_vector(h_means2d, {kN, 2}, Device::CUDA);
        const Tensor conics = Tensor::from_vector(h_conics, {kN, 3}, Device::CUDA);
        const Tensor flatten = Tensor::from_vector(h_flatten, {kN}, Device::CUDA);
        const Tensor keys32 = Tensor::from_vector(std::vector<int32_t>(h_keys32.begin(), h_keys32.end()), {kN}, Device::CUDA);
        const Tensor tile_offsets = Tensor::from_vector(
            std::vector<int32_t>{0, static_cast<int32_t>(kNLeft), static_cast<int32_t>(kN)}, {3}, Device::CUDA);
        const Tensor tile_order = Tensor::from_vector(std::vector<int32_t>{1, 0}, {2}, Device::CUDA);

        Tensor renders = Tensor::zeros({kCDIM, kH, kW}, Device::CUDA);
        Tensor alphas = Tensor::zeros({kH, kW}, Device::CUDA);
        Tensor last_ids = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Int32);
        Tensor med_depth = Tensor::zeros({kH, kW}, Device::CUDA);
        Tensor med_ids = Tensor::full({kH, kW}, -1.0f, Device::CUDA).to(DataType::Int32);
        Tensor med_deltas = Tensor::zeros({kH, kW}, Device::CUDA);
        UnscentedTransformParameters ut{};

        gsplat_lfs::rasterize_to_pixels_from_world_3dgs_fwd(
            means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(),
            colors.ptr<float>(), opacities.ptr<float>(), bg.ptr<float>(),
            nullptr, nullptr, nullptr, nullptr,
            1u, kN, kN, kCDIM, kW, kH, kTileSize,
            view0.ptr<float>(), view1.ptr<float>(), K.ptr<float>(),
            ::CameraModelType::FISHEYE, ut, ::ShutterType::ROLLING_TOP_TO_BOTTOM,
            nullptr, nullptr, nullptr,
            tile_offsets.ptr<int32_t>(), flatten.ptr<int32_t>(),
            renders.ptr<float>(), alphas.ptr<float>(), last_ids.ptr<int32_t>(),
            nullptr, {}, med_depth.ptr<float>(), {},
            med_ids.ptr<int32_t>(), med_deltas.ptr<float>(), nullptr, 0.0f);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        // Inject NaN rays into selected right-tile pixels (both supervised and unsupervised).
        std::vector<float> h_rays = unit_rays_valid.cpu().to_vector();
        std::vector<bool> is_nan_ray(kPixels, false);
        for (uint32_t y = 0; y < kH; ++y) {
            for (uint32_t x = 16; x < kW; ++x) {
                if ((x + y * 3) % 5 == 0) {
                    const uint32_t p = y * kW + x;
                    h_rays[p * 3 + 0] = std::numeric_limits<float>::quiet_NaN();
                    h_rays[p * 3 + 1] = std::numeric_limits<float>::infinity();
                    h_rays[p * 3 + 2] = -std::numeric_limits<float>::quiet_NaN();
                    is_nan_ray[p] = true;
                }
            }
        }
        const Tensor unit_rays_nan = Tensor::from_vector(h_rays, {kH, kW, 3}, Device::CUDA);

        auto build_supervision = [&](const bool mask_out_nan_rays) {
            std::vector<float> h_v_colors(kCDIM * kPixels, 0.0f);
            std::vector<float> h_v_alphas(kPixels, 0.0f);
            std::vector<float> h_v_med(kPixels, 0.0f);
            std::vector<float> h_cv_pw(kPixels, 0.0f);
            std::vector<float> h_err(kPixels, 0.0f);
            std::vector<float> h_edge(kPixels, 0.0f);
            double pw_sum = 0.0;
            for (uint32_t y = 0; y < kH; ++y) {
                for (uint32_t x = 16; x < kW; ++x) {
                    const uint32_t p = y * kW + x;
                    // Checkerboard zero supervision on right sub-tiles.
                    if (((x + y) & 1u) != 0u)
                        continue;
                    const float pw_val = 0.4f + 0.1f * static_cast<float>(p % 5);
                    // Keep pixel_weight_sum identical across both calls so pw_scale matches on valid pixels.
                    pw_sum += pw_val;
                    if (mask_out_nan_rays && is_nan_ray[p])
                        continue;
                    const float fp = static_cast<float>(p);
                    for (uint32_t c = 0; c < kCDIM; ++c) {
                        h_v_colors[c * kPixels + p] = 0.2f * std::sin(fp * 0.17f + static_cast<float>(c));
                    }
                    h_v_alphas[p] = 0.15f * std::cos(fp * 0.11f);
                    h_v_med[p] = 0.18f * std::sin(fp * 0.21f);
                    h_cv_pw[p] = pw_val;
                    h_err[p] = 0.07f;
                    h_edge[p] = 0.12f;
                }
            }
            return std::tuple{
                Tensor::from_vector(h_v_colors, {kCDIM, kH, kW}, Device::CUDA),
                Tensor::from_vector(h_v_alphas, {kH, kW}, Device::CUDA),
                Tensor::from_vector(h_v_med, {kH, kW}, Device::CUDA),
                Tensor::from_vector(h_cv_pw, {kH, kW}, Device::CUDA),
                Tensor::from_vector({static_cast<float>(pw_sum)}, {1}, Device::CUDA),
                Tensor::from_vector(h_err, {kH, kW}, Device::CUDA),
                Tensor::from_vector(h_edge, {kH, kW}, Device::CUDA),
            };
        };

        auto run_case = [&](const bool use_splat, const bool mask_out_nan_rays) {
            auto [vc, va, vm_in, cv_pw, cv_pw_sum, err_map, edge_map] = build_supervision(mask_out_nan_rays);
            Tensor v_means = Tensor::zeros({kN, 3}, Device::CUDA);
            Tensor v_quats = Tensor::zeros({kN, 4}, Device::CUDA);
            Tensor v_scales = Tensor::zeros({kN, 3}, Device::CUDA);
            Tensor v_colors = Tensor::zeros({kN, kColorStride}, Device::CUDA);
            Tensor v_opacities = Tensor::zeros({kN}, Device::CUDA);
            Tensor edge_out = Tensor::zeros({kN}, Device::CUDA);
            Tensor blend_peak = Tensor::zeros({kN}, Device::CUDA);
            Tensor cv_loss = Tensor::zeros({1}, Device::CUDA);
            Tensor dens_w = Tensor::zeros({kN}, Device::CUDA);
            Tensor dens_e = Tensor::zeros({kN}, Device::CUDA);

            gsplat_lfs::ScreenFootprint fp{};
            if (use_splat) {
                fp.means2d = means2d.ptr<float>();
                fp.conics = conics.ptr<float>();
                fp.radii = radii.ptr<int32_t>();
                fp.tile_keys32 = keys32.ptr<uint32_t>();
                fp.tile_order = tile_order.ptr<int32_t>();
                fp.unit_rays = unit_rays_nan.ptr<float>();
            }
            gsplat_lfs::ColorVarianceRender cv{};
            cv.render_colors = renders.ptr<float>();
            cv.pixel_weight = cv_pw.ptr<float>();
            cv.pixel_weight_sum = cv_pw_sum.ptr<float>();
            cv.loss_out = cv_loss.ptr<float>();
            cv.weight = 0.3f;

            gsplat_lfs::ExtraDepthBwd ed{};
            ed.v_median_depth = vm_in.ptr<float>();
            ed.median_ids = med_ids.ptr<int32_t>();
            ed.median_deltas = med_deltas.ptr<float>();
            ed.value_only_depth_channel = false;
            ed.value_only_normal_grad = true;
            ed.value_only_median_alpha = true;

            gsplat_lfs::rasterize_to_pixels_from_world_3dgs_bwd(
                means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(),
                colors.ptr<float>(), opacities.ptr<float>(), bg.ptr<float>(),
                nullptr, nullptr, nullptr, nullptr,
                1u, kN, kN, kCDIM, kW, kH, kTileSize,
                view0.ptr<float>(), view1.ptr<float>(), K.ptr<float>(),
                ::CameraModelType::FISHEYE, ut, ::ShutterType::ROLLING_TOP_TO_BOTTOM,
                nullptr, nullptr, nullptr,
                tile_offsets.ptr<int32_t>(), flatten.ptr<int32_t>(),
                alphas.ptr<float>(), last_ids.ptr<int32_t>(),
                vc.ptr<float>(), va.ptr<float>(),
                v_means.ptr<float>(), v_quats.ptr<float>(), v_scales.ptr<float>(),
                v_colors.ptr<float>(), v_opacities.ptr<float>(),
                dens_w.ptr<float>(), dens_e.ptr<float>(), err_map.ptr<float>(),
                edge_map.data_ptr(), edge_out.ptr<float>(),
                nullptr, {}, fp, cv, blend_peak.ptr<float>(), {}, false, ed, nullptr);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return std::tuple{v_means, v_quats, v_scales, v_colors, v_opacities, edge_out, blend_peak, cv_loss};
        };

        auto [sm, sq, ss, sc, so, se, sb, sl] = run_case(/*use_splat=*/true, /*mask_out_nan_rays=*/false);
        auto [rm, rq, rs, rc, ro, re, rb, rl] = run_case(/*use_splat=*/false, /*mask_out_nan_rays=*/true);

        auto check_split = [&](const Tensor& got, const Tensor& ref, const uint32_t stride, const char* name) {
            const auto gv = got.cpu().to_vector();
            const auto rv = ref.cpu().to_vector();
            ASSERT_EQ(gv.size(), rv.size());
            for (size_t i = 0; i < gv.size(); ++i) {
                EXPECT_TRUE(std::isfinite(gv[i])) << name << " non-finite at " << i;
                EXPECT_TRUE(std::isfinite(rv[i])) << name << " ref non-finite at " << i;
                const uint32_t g_idx = static_cast<uint32_t>(i / stride);
                if (g_idx < kNLeft) {
                    EXPECT_FLOAT_EQ(gv[i], 0.0f) << name << " left sub-tile leaked at " << i;
                    EXPECT_FLOAT_EQ(rv[i], 0.0f) << name << " ref left leaked at " << i;
                } else {
                    EXPECT_LE(std::fabs(gv[i] - rv[i]), 1e-5f) << name << " right mismatch at " << i;
                }
            }
        };

        check_split(sm, rm, 3u, "v_means");
        check_split(sq, rq, 4u, "v_quats");
        check_split(ss, rs, 3u, "v_scales");
        check_split(sc, rc, kColorStride, "v_colors");
        check_split(so, ro, 1u, "v_opacities");
        check_split(se, re, 1u, "edge_score");
        check_split(sb, rb, 1u, "blend_peak");

        const float got_loss = sl.cpu().to_vector()[0];
        const float ref_loss = rl.cpu().to_vector()[0];
        EXPECT_TRUE(std::isfinite(got_loss));
        EXPECT_GT(got_loss, 0.0f);
        EXPECT_LE(std::fabs(got_loss - ref_loss), 1e-5f);
    }

    TEST(Phase1PerfTest, Sh0OobDirtyBitsetSkipsInBoundsAndInvalidatesOnExternalMutation) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        constexpr size_t kN = 512; // 2 blocks of 256
        constexpr float kDcWeight = 1.0f;
        constexpr float kSh0C0 = 0.28209479177387814f;
        constexpr float kLr = 0.05f;
        constexpr float kBeta1 = 0.9f;
        constexpr float kBeta2 = 0.999f;
        constexpr float kEps = 1e-15f;

        auto make_splats = [&](const float oob_val, const float in_bounds_val) {
            std::vector<float> h_means(kN * 3, 0.0f);
            std::vector<float> h_sh0(kN * 3, in_bounds_val);
            for (size_t i = 0; i < kN; ++i) {
                h_means[i * 3 + 0] = static_cast<float>(i % 16) * 0.2f;
                h_means[i * 3 + 1] = static_cast<float>((i / 16) % 16) * 0.2f;
                h_means[i * 3 + 2] = static_cast<float>(i / 256) * 2.0f;
            }
            // Place 1 OOB row in Block 1 only (row 300)
            h_sh0[300 * 3 + 0] = oob_val;
            SplatData s(
                0,
                Tensor::from_vector(h_means, {kN, 3}, Device::CUDA),
                Tensor::from_vector(h_sh0, {kN, 1, 3}, Device::CUDA),
                Tensor::empty({kN, 0, 3}, Device::CUDA),
                Tensor::full({kN, 3}, -2.0f, Device::CUDA),
                Tensor::zeros({kN, 4}, Device::CUDA),
                Tensor::zeros({kN, 1}, Device::CUDA),
                1.0f);
            s.rotation_raw().slice(1, 0, 1).fill_(1.0f);
            return s;
        };

        auto make_config = [&]() {
            AdamConfig cfg;
            cfg.beta1 = kBeta1;
            cfg.beta2 = kBeta2;
            cfg.eps = kEps;
            cfg.param_lrs["sh0"] = kLr;
            cfg.param_lrs["means"] = 0.0;
            cfg.param_lrs["scaling"] = 0.0;
            cfg.param_lrs["rotation"] = 0.0;
            cfg.param_lrs["opacity"] = 0.0;
            return cfg;
        };

        auto read_u8 = [](const Tensor& t) {
            const auto c = t.cpu().contiguous();
            return std::vector<uint8_t>(c.ptr<uint8_t>(), c.ptr<uint8_t>() + c.numel());
        };
        auto read_i32 = [](const Tensor& t) {
            return t.cpu().contiguous().to_vector_int();
        };
        auto expect_bitwise_eq = [](const Tensor& a, const Tensor& b, const char* msg) {
            const auto av = a.cpu().contiguous().to_vector();
            const auto bv = b.cpu().contiguous().to_vector();
            ASSERT_EQ(av.size(), bv.size()) << msg;
            for (size_t i = 0; i < av.size(); ++i) {
                uint32_t ab = 0, bb = 0;
                std::memcpy(&ab, &av[i], sizeof(ab));
                std::memcpy(&bb, &bv[i], sizeof(bb));
                EXPECT_EQ(ab, bb) << msg << " at idx " << i << " (" << av[i] << " vs " << bv[i] << ")";
            }
        };

        auto run_full_scan_fused_step = [&](SplatData& ref_s, AdamOptimizer& ref_opt,
                                            const Tensor& v_colors, const Tensor& bp,
                                            const float dc_max_rgb) {
            auto* st = ref_opt.get_state_mutable(ParamType::Sh0);
            ASSERT_NE(st, nullptr);
            ensure_lazy_step_capacity(st->lazy_step, ref_s.size(), st->capacity, Device::CUDA,
                                      static_cast<int32_t>(st->step_count), false);
            st->step_count++;
            fast_lfs::optimizer::JointContiguousBatchEntry ent{};
            ent.param = ref_s.sh0().ptr<float>();
            ent.packed = st->exp_avg.ptr<uint8_t>();
            ent.bounds = st->joint_bounds.ptr<float>();
            ent.grad = const_cast<float*>(v_colors.ptr<float>());
            ent.n_prims = static_cast<int>(st->size);
            ent.n_attr = 3;
            ent.bits = st->joint_bits;
            ent.lr = kLr;
            ent.bias_correction1_rcp = static_cast<float>(1.0 / (1.0 - std::pow(kBeta1, st->step_count)));
            ent.bias_correction2_sqrt_rcp = static_cast<float>(1.0 / std::sqrt(1.0 - std::pow(kBeta2, st->step_count)));
            ent.apply_gut_dc_reg = 1;
            ent.grad_stride = 3;
            ent.grad_scale = kSh0C0;
            ent.lazy_step = st->lazy_step.ptr<int32_t>();
            ent.step_count = static_cast<int>(st->step_count);
            ent.allow_lazy = 1;
            ent.check_grad_for_active = 0;
            ent.sh0_oob_block = nullptr; // full scan reference
            const fast_lfs::optimizer::GutRegularizationArgs gut_reg{
                bp.ptr<float>(), 0.0f, 0.0f, 0.0f, kDcWeight, nullptr, nullptr, nullptr, dc_max_rgb, 0.0f};
            fast_lfs::optimizer::adam_step_joint_contiguous_batched(
                &ent, 1, nullptr, 0, 1.0f, kBeta1, kBeta2, kEps, nullptr,
                nullptr, 0, 0.0f, nullptr, 0, nullptr, 0, 0.0f, 0.0f, gut_reg);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        };
        auto flush_full_scan = [&](SplatData& ref_s, AdamOptimizer& ref_opt) {
            auto* st = ref_opt.get_state_mutable(ParamType::Sh0);
            ASSERT_NE(st, nullptr);
            if (!st->lazy_step.is_valid() || st->step_count <= 0) {
                return;
            }
            fast_lfs::optimizer::JointContiguousBatchEntry ent{};
            ent.param = ref_s.sh0().ptr<float>();
            ent.packed = st->exp_avg.ptr<uint8_t>();
            ent.bounds = st->joint_bounds.ptr<float>();
            ent.grad = nullptr;
            ent.n_prims = static_cast<int>(st->size);
            ent.n_attr = 3;
            ent.bits = st->joint_bits;
            ent.lr = kLr;
            ent.bias_correction1_rcp = static_cast<float>(1.0 / (1.0 - std::pow(kBeta1, st->step_count)));
            ent.bias_correction2_sqrt_rcp = static_cast<float>(1.0 / std::sqrt(1.0 - std::pow(kBeta2, st->step_count)));
            ent.lazy_step = st->lazy_step.ptr<int32_t>();
            ent.step_count = static_cast<int>(st->step_count);
            fast_lfs::optimizer::adam_step_joint_contiguous_batched(
                &ent, 1, nullptr, 0, 1.0f, kBeta1, kBeta2, kEps, nullptr,
                nullptr, 0, 0.0f, nullptr, 0, nullptr, 0, 0.0f, 0.0f, {}, /*flush_only=*/true);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        };

        // --- Part 1: Hot path step_gut_fused_sh0 ---
        const float hi_1 = (1.0f - 0.5f) / kSh0C0; // ~1.77245f
        SplatData splats = make_splats(2.3f, 0.2f);
        SplatData ref_splats = make_splats(2.3f, 0.2f);
        AdamOptimizer opt(splats, make_config());
        AdamOptimizer ref_opt(ref_splats, make_config());
        opt.allocate_gradients();
        ref_opt.allocate_gradients();

        // Advance step_count to 100 so allow_lazy=1 engages immediately on next step.
        auto* sh0_st = opt.get_state_mutable(ParamType::Sh0);
        auto* ref_st = ref_opt.get_state_mutable(ParamType::Sh0);
        ASSERT_NE(sh0_st, nullptr);
        ASSERT_NE(ref_st, nullptr);
        sh0_st->step_count = 100;
        ref_st->step_count = 100;
        ensure_lazy_step_capacity(sh0_st->lazy_step, kN, sh0_st->capacity, Device::CUDA, 100, true);
        ensure_lazy_step_capacity(ref_st->lazy_step, kN, ref_st->capacity, Device::CUDA, 100, true);

        const Tensor v_colors = Tensor::zeros({kN, 3}, Device::CUDA);
        const Tensor bp = Tensor::zeros({kN}, Device::CUDA);

        const size_t kNumBlocks = joint_adam::n_bounds_for_prims(kN);
        const size_t kOobBlock = 300u / joint_adam::kBlockSize;
        std::vector<uint8_t> expected_oob(kNumBlocks, 0u);
        expected_oob[kOobBlock] = 1u;
        const std::vector<uint8_t> expected_all_zero(kNumBlocks, 0u);

        // Step 101 (dirty initial state): clean warps clear to 0 and keep lazy_step=100; row-300 warp pulls back.
        opt.set_gut_sh0_fusion(true, kDcWeight, 1.0f);
        ASSERT_TRUE(opt.step_gut_fused_sh0(101, v_colors.ptr<float>(), 3, bp.ptr<float>(), nullptr));
        run_full_scan_fused_step(ref_splats, ref_opt, v_colors, bp, 1.0f);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_TRUE(sh0_st->sh0_oob_block.is_valid());
        EXPECT_EQ(read_u8(sh0_st->sh0_oob_block), expected_oob);
        const auto ls_after_101 = read_i32(sh0_st->lazy_step);
        EXPECT_EQ(ls_after_101[0], 100);
        EXPECT_EQ(ls_after_101[kOobBlock], 101);
        expect_bitwise_eq(splats.sh0(), ref_splats.sh0(), "fused step 101");

        // Step 102: clean warps skip (sh0_oob_block[b] == 0, lazy_step stays 100); row-300 warp keeps pulling.
        opt.set_gut_sh0_fusion(true, kDcWeight, 1.0f);
        ASSERT_TRUE(opt.step_gut_fused_sh0(102, v_colors.ptr<float>(), 3, bp.ptr<float>(), nullptr));
        run_full_scan_fused_step(ref_splats, ref_opt, v_colors, bp, 1.0f);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto ls_after_102 = read_i32(sh0_st->lazy_step);
        EXPECT_EQ(ls_after_102[0], 100);
        EXPECT_EQ(ls_after_102[kOobBlock], 102);
        expect_bitwise_eq(splats.sh0(), ref_splats.sh0(), "fused step 102");

        // Step row-300 warp until row 300 is pulled back inside [lo_limit, hi_1], then verify sh0_oob_block clears to 0.
        int iter = 103;
        bool cleared_oob_block = false;
        for (; iter < 160; ++iter) {
            opt.set_gut_sh0_fusion(true, kDcWeight, 1.0f);
            ASSERT_TRUE(opt.step_gut_fused_sh0(iter, v_colors.ptr<float>(), 3, bp.ptr<float>(), nullptr));
            run_full_scan_fused_step(ref_splats, ref_opt, v_colors, bp, 1.0f);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            expect_bitwise_eq(splats.sh0(), ref_splats.sh0(), "fused convergence");
            const auto oob = read_u8(sh0_st->sh0_oob_block);
            EXPECT_EQ(oob[0], 0u);
            if (oob[kOobBlock] == 0u) {
                cleared_oob_block = true;
                EXPECT_LE(splats.sh0().cpu().to_vector()[300 * 3], hi_1);
                break;
            }
        }
        ASSERT_TRUE(cleared_oob_block) << "Row-300 warp did not converge back in bounds and clear sh0_oob_block";

        // --- Part 2: Invalidation on add_new_params(Sh0) ---
        const Tensor add_oob = Tensor::full({1, 1, 3}, 2.4f, Device::CUDA);
        opt.add_new_params(ParamType::Means, Tensor::zeros({1, 3}, Device::CUDA), true);
        opt.add_new_params(ParamType::Sh0, add_oob, true);
        opt.add_new_params(ParamType::Scaling, Tensor::full({1, 3}, -2.0f, Device::CUDA), true);
        opt.add_new_params(ParamType::Rotation, Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA), true);
        opt.add_new_params(ParamType::Opacity, Tensor::zeros({1, 1}, Device::CUDA), true);

        flush_full_scan(ref_splats, ref_opt);
        ref_opt.add_new_params(ParamType::Means, Tensor::zeros({1, 3}, Device::CUDA), true);
        ref_opt.add_new_params(ParamType::Sh0, add_oob, true);
        ref_opt.add_new_params(ParamType::Scaling, Tensor::full({1, 3}, -2.0f, Device::CUDA), true);
        ref_opt.add_new_params(ParamType::Rotation, Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA), true);
        ref_opt.add_new_params(ParamType::Opacity, Tensor::zeros({1, 1}, Device::CUDA), true);

        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto oob_after_add = read_u8(sh0_st->sh0_oob_block);
        for (const uint8_t b : oob_after_add) {
            EXPECT_EQ(b, 1u);
        }
        const Tensor v_colors_513 = Tensor::zeros({kN + 1, 3}, Device::CUDA);
        const Tensor bp_513 = Tensor::zeros({kN + 1}, Device::CUDA);
        ++iter;
        opt.set_gut_sh0_fusion(true, kDcWeight, 1.0f);
        ASSERT_TRUE(opt.step_gut_fused_sh0(iter, v_colors_513.ptr<float>(), 3, bp_513.ptr<float>(), nullptr));
        run_full_scan_fused_step(ref_splats, ref_opt, v_colors_513, bp_513, 1.0f);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        expect_bitwise_eq(splats.sh0(), ref_splats.sh0(), "after add_new_params");

        // --- Part 3: Invalidation on permute (morton::apply_morton_reorder) ---
        // Set all blocks clean first by pulling new row back inside bounds, then reorder.
        const auto reorder_opt = morton::apply_morton_reorder(splats, &opt);
        ASSERT_TRUE(reorder_opt.applied);
        flush_full_scan(ref_splats, ref_opt);
        const auto reorder_ref = morton::apply_morton_reorder(ref_splats, &ref_opt);
        ASSERT_TRUE(reorder_ref.applied);
        const auto oob_after_perm = read_u8(sh0_st->sh0_oob_block);
        for (const uint8_t b : oob_after_perm) {
            EXPECT_EQ(b, 1u);
        }
        ++iter;
        opt.set_gut_sh0_fusion(true, kDcWeight, 1.0f);
        ASSERT_TRUE(opt.step_gut_fused_sh0(iter, v_colors_513.ptr<float>(), 3, bp_513.ptr<float>(), nullptr));
        run_full_scan_fused_step(ref_splats, ref_opt, v_colors_513, bp_513, 1.0f);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        expect_bitwise_eq(splats.sh0(), ref_splats.sh0(), "after permute");

        // --- Part 4: Tightened dc_max_rgb (1.5f -> 1.0f) via BOTH step_gut_fused_sh0 and step ---
        SplatData t_splats = make_splats(0.2f, 0.2f);
        SplatData t_ref = make_splats(0.2f, 0.2f);
        // Put row 10 at 2.5f: in-bounds for dc_max_rgb=1.5f (hi=3.545f), OOB for dc_max_rgb=1.0f (hi=1.772f).
        t_splats.sh0().slice(0, 10, 11).fill_(2.5f);
        t_ref.sh0().slice(0, 10, 11).fill_(2.5f);
        AdamOptimizer t_opt(t_splats, make_config());
        AdamOptimizer t_ref_opt(t_ref, make_config());
        t_opt.allocate_gradients();
        t_ref_opt.allocate_gradients();
        auto* t_st = t_opt.get_state_mutable(ParamType::Sh0);
        auto* t_ref_st = t_ref_opt.get_state_mutable(ParamType::Sh0);
        t_st->step_count = 100;
        t_ref_st->step_count = 100;
        ensure_lazy_step_capacity(t_st->lazy_step, kN, t_st->capacity, Device::CUDA, 100, true);
        ensure_lazy_step_capacity(t_ref_st->lazy_step, kN, t_ref_st->capacity, Device::CUDA, 100, true);

        t_opt.set_gut_sh0_fusion(true, kDcWeight, 1.5f);
        ASSERT_TRUE(t_opt.step_gut_fused_sh0(101, v_colors.ptr<float>(), 3, bp.ptr<float>(), nullptr));
        run_full_scan_fused_step(t_ref, t_ref_opt, v_colors, bp, 1.5f);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(read_u8(t_st->sh0_oob_block), expected_all_zero);

        // Tighten dc_max_rgb to 1.0f without manual mark_sh0_oob_dirty(); auto re-dirty MUST catch row 10.
        t_opt.set_gut_sh0_fusion(true, kDcWeight, 1.0f);
        ASSERT_TRUE(t_opt.step_gut_fused_sh0(102, v_colors.ptr<float>(), 3, bp.ptr<float>(), nullptr));
        run_full_scan_fused_step(t_ref, t_ref_opt, v_colors, bp, 1.0f);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(read_u8(t_st->sh0_oob_block)[0], 1u);
        EXPECT_LT(t_splats.sh0().cpu().to_vector()[10 * 3], 2.5f);
        expect_bitwise_eq(t_splats.sh0(), t_ref.sh0(), "tighten dc_max_rgb fused");

        // --- Part 5: Non-fused AdamOptimizer::step (prepare_contiguous(Sh0)) ---
        SplatData s_splats = make_splats(0.2f, 0.2f);
        SplatData s_ref = make_splats(0.2f, 0.2f);
        s_splats.sh0().slice(0, 10, 11).fill_(2.5f);
        s_ref.sh0().slice(0, 10, 11).fill_(2.5f);
        AdamOptimizer s_opt(s_splats, make_config());
        AdamOptimizer s_ref_opt(s_ref, make_config());
        s_opt.allocate_gradients();
        s_ref_opt.allocate_gradients();
        s_opt.get_grad(ParamType::Sh0).zero_();
        s_ref_opt.get_grad(ParamType::Sh0).zero_();
        auto* s_st = s_opt.get_state_mutable(ParamType::Sh0);
        auto* s_ref_st = s_ref_opt.get_state_mutable(ParamType::Sh0);
        s_st->step_count = 100;
        s_ref_st->step_count = 100;
        ensure_lazy_step_capacity(s_st->lazy_step, kN, s_st->capacity, Device::CUDA, 100, true);
        ensure_lazy_step_capacity(s_ref_st->lazy_step, kN, s_ref_st->capacity, Device::CUDA, 100, true);

        s_opt.set_gut_regularization({bp.ptr<float>(), 0.0f, 0.0f, 0.0f, kDcWeight, 1.5f, 0.0f, true});
        s_opt.step(101);
        run_full_scan_fused_step(s_ref, s_ref_opt, v_colors, bp, 1.5f);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_TRUE(s_st->sh0_oob_block.is_valid());
        EXPECT_EQ(read_u8(s_st->sh0_oob_block), expected_all_zero);

        s_opt.get_grad(ParamType::Sh0).zero_();
        s_opt.set_gut_regularization({bp.ptr<float>(), 0.0f, 0.0f, 0.0f, kDcWeight, 1.5f, 0.0f, true});
        s_opt.step(102);
        run_full_scan_fused_step(s_ref, s_ref_opt, v_colors, bp, 1.5f);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(read_i32(s_st->lazy_step)[0], 100);
        EXPECT_EQ(read_i32(s_st->lazy_step)[1], 100);

        s_opt.get_grad(ParamType::Sh0).zero_();
        s_opt.set_gut_regularization({bp.ptr<float>(), 0.0f, 0.0f, 0.0f, kDcWeight, 1.0f, 0.0f, true});
        s_opt.step(103);
        run_full_scan_fused_step(s_ref, s_ref_opt, v_colors, bp, 1.0f);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(read_u8(s_st->sh0_oob_block)[0], 1u);
        EXPECT_LT(s_splats.sh0().cpu().to_vector()[10 * 3], 2.5f);
        expect_bitwise_eq(s_splats.sh0(), s_ref.sh0(), "tighten dc_max_rgb step()");
    }

    TEST(Phase1PerfTest, HostCameraMapCachePinOnFillAndDynamicBgBypass) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        // 1) Truth table for all 8 (composite_target_alpha, random_bg, use_skybox) combinations.
        for (const bool composite : {false, true}) {
            for (const bool random_bg : {false, true}) {
                for (const bool use_skybox : {false, true}) {
                    const bool expected = !(composite && (random_bg || use_skybox));
                    EXPECT_EQ(can_cache_thin_structure_across_steps(composite, random_bg, use_skybox), expected)
                        << "composite=" << composite << " random_bg=" << random_bg << " use_skybox=" << use_skybox;
                }
            }
        }

        // 2) Default budget is bounded by min(4096 MiB, 12% total_phys) and non-zero.
        const size_t default_budget = HostCameraMapCache::default_budget_bytes();
        EXPECT_GT(default_budget, 0u);
        EXPECT_LE(default_budget, size_t{4096} * 1024u * 1024u);

        // 3) Same EdgeMapCacheKey hits across distinct GPU data_ptr() allocations and copies exact FP16 bytes.
        constexpr size_t kBudget = 4096u;
        constexpr size_t kElems = 512u; // 512 * sizeof(__half) == 1024 B
        constexpr size_t kEntryBytes = kElems * sizeof(__half);
        HostCameraMapCache cache(kBudget);
        EXPECT_EQ(cache.budget_bytes(), kBudget);
        EXPECT_EQ(cache.used_bytes(), 0u);

        auto make_edge_pattern = [&](const uint16_t seed) {
            std::vector<__half> v(kElems);
            for (size_t i = 0; i < kElems; ++i) {
                v[i] = __float2half(0.25f * static_cast<float>((i + seed) % 17u) + 0.01f * static_cast<float>(seed));
            }
            return v;
        };
        auto upload_half = [&](const std::vector<__half>& host) {
            Tensor t = Tensor::empty({16u, 32u}, Device::CUDA, DataType::Float16);
            EXPECT_EQ(cudaMemcpy(t.data_ptr(), host.data(), host.size() * sizeof(__half), cudaMemcpyHostToDevice),
                      cudaSuccess);
            return t;
        };
        auto download_half = [&](const Tensor& t) {
            std::vector<uint16_t> out(kElems, 0u);
            EXPECT_EQ(cudaMemcpy(out.data(), t.data_ptr(), out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                      cudaSuccess);
            return out;
        };
        auto half_bits = [&](const std::vector<__half>& v) {
            std::vector<uint16_t> bits(v.size());
            std::memcpy(bits.data(), v.data(), v.size() * sizeof(uint16_t));
            return bits;
        };

        auto make_edge_key = [&](const int uid, const uint64_t gen = 0, const float thr = 0.0f) {
            return EdgeMapCacheKey{
                uid, 16u, 32u, gen, false, kernels::MaskPhotoMode::BinaryGt0, thr, false};
        };
        auto make_thin_key = [&](const int uid, const uint64_t gen = 0) {
            return ThinStructureCacheKey{
                uid, 32u, 32u, gen, false, false, kernels::MaskPhotoMode::BinaryGt0, 0.0f, false};
        };

        const auto edge0_host = make_edge_pattern(1u);
        const Tensor edge0_src = upload_half(edge0_host);
        Tensor edge0_dst = Tensor::zeros({16u, 32u}, Device::CUDA, DataType::Float16);
        ASSERT_NE(edge0_src.data_ptr(), edge0_dst.data_ptr());

        const auto edge_key0 = make_edge_key(0, 0, +0.0f);
        ASSERT_TRUE(cache.try_insert_edge_from_device(edge_key0, edge0_src.data_ptr(), kEntryBytes, nullptr));
        EXPECT_EQ(cache.used_bytes(), kEntryBytes);

        // Hit with distinct dst pointer and -0.0f mask threshold normalization.
        ASSERT_TRUE(cache.try_copy_edge_to_device(make_edge_key(0, 0, -0.0f), edge0_dst.data_ptr(), kEntryBytes, nullptr));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(download_half(edge0_dst), half_bits(edge0_host));

        // 4) Pin-on-Fill: fill remaining 3 slots (total 4 * 1024 B == 4096 B).
        std::vector<std::vector<__half>> edge_hosts{edge0_host};
        for (int uid = 1; uid < 4; ++uid) {
            const auto h = make_edge_pattern(static_cast<uint16_t>(uid + 1));
            const Tensor src = upload_half(h);
            ASSERT_TRUE(cache.try_insert_edge_from_device(make_edge_key(uid), src.data_ptr(), kEntryBytes, nullptr));
            edge_hosts.push_back(h);
        }
        EXPECT_EQ(cache.used_bytes(), kBudget);

        // 5th edge must be refused without evicting any existing edge entry.
        const auto edge4_host = make_edge_pattern(99u);
        const Tensor edge4_src = upload_half(edge4_host);
        EXPECT_FALSE(cache.try_insert_edge_from_device(make_edge_key(4), edge4_src.data_ptr(), kEntryBytes, nullptr));
        EXPECT_EQ(cache.used_bytes(), kBudget);

        Tensor readback = Tensor::zeros({16u, 32u}, Device::CUDA, DataType::Float16);
        for (int uid = 0; uid < 4; ++uid) {
            readback.zero_();
            ASSERT_TRUE(cache.try_copy_edge_to_device(make_edge_key(uid), readback.data_ptr(), kEntryBytes, nullptr));
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            EXPECT_EQ(download_half(readback), half_bits(edge_hosts[static_cast<size_t>(uid)])) << "edge uid " << uid;
        }
        EXPECT_FALSE(cache.try_copy_edge_to_device(make_edge_key(4), readback.data_ptr(), kEntryBytes, nullptr));

        // 5) thin_structure priority evicts edge when needed; edge never evicts thin_structure.
        auto make_thin_pattern = [&](const uint8_t seed) {
            std::vector<uint8_t> v(kEntryBytes);
            for (size_t i = 0; i < kEntryBytes; ++i) {
                v[i] = static_cast<uint8_t>((i * 7u + seed * 31u) & 0xFFu);
            }
            return v;
        };
        auto upload_u8 = [&](const std::vector<uint8_t>& host) {
            Tensor t = Tensor::empty({32u, 32u}, Device::CUDA, DataType::UInt8);
            EXPECT_EQ(cudaMemcpy(t.data_ptr(), host.data(), host.size(), cudaMemcpyHostToDevice), cudaSuccess);
            return t;
        };
        auto download_u8 = [&](const Tensor& t) {
            std::vector<uint8_t> out(kEntryBytes, 0u);
            EXPECT_EQ(cudaMemcpy(out.data(), t.data_ptr(), out.size(), cudaMemcpyDeviceToHost), cudaSuccess);
            return out;
        };

        const auto thin0_host = make_thin_pattern(10u);
        const Tensor thin0_src = upload_u8(thin0_host);
        ASSERT_TRUE(cache.try_insert_thin_from_device(make_thin_key(10), thin0_src.data_ptr(), kEntryBytes, nullptr));
        EXPECT_LE(cache.used_bytes(), kBudget);

        // Edge must still be refused when full (must never evict thin or edge).
        EXPECT_FALSE(cache.try_insert_edge_from_device(make_edge_key(5), edge4_src.data_ptr(), kEntryBytes, nullptr));
        Tensor thin_readback = Tensor::zeros({32u, 32u}, Device::CUDA, DataType::UInt8);
        ASSERT_TRUE(cache.try_copy_thin_to_device(make_thin_key(10), thin_readback.data_ptr(), kEntryBytes, nullptr));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(download_u8(thin_readback), thin0_host);

        // Fill remaining 3 slots with thin_structure -> evicts all remaining edge entries.
        std::vector<std::vector<uint8_t>> thin_hosts{thin0_host};
        for (int i = 1; i < 4; ++i) {
            const auto h = make_thin_pattern(static_cast<uint8_t>(10 + i));
            const Tensor src = upload_u8(h);
            ASSERT_TRUE(cache.try_insert_thin_from_device(make_thin_key(10 + i), src.data_ptr(), kEntryBytes, nullptr));
            thin_hosts.push_back(h);
        }
        EXPECT_EQ(cache.used_bytes(), kBudget);
        // 5th thin cannot evict existing thin; edge also cannot evict thin.
        const Tensor thin4_src = upload_u8(make_thin_pattern(99u));
        EXPECT_FALSE(cache.try_insert_thin_from_device(make_thin_key(14), thin4_src.data_ptr(), kEntryBytes, nullptr));
        EXPECT_FALSE(cache.try_insert_edge_from_device(make_edge_key(6), edge4_src.data_ptr(), kEntryBytes, nullptr));
        for (int i = 0; i < 4; ++i) {
            thin_readback.zero_();
            ASSERT_TRUE(cache.try_copy_thin_to_device(make_thin_key(10 + i), thin_readback.data_ptr(), kEntryBytes, nullptr));
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            EXPECT_EQ(download_u8(thin_readback), thin_hosts[static_cast<size_t>(i)]) << "thin uid " << (10 + i);
        }

        // 6) preprocessing_generation bump misses.
        EXPECT_FALSE(cache.try_copy_thin_to_device(make_thin_key(10, 1u), thin_readback.data_ptr(), kEntryBytes, nullptr));
        EXPECT_FALSE(cache.try_copy_edge_to_device(make_edge_key(0, 1u), readback.data_ptr(), kEntryBytes, nullptr));

        // 7) release_all() resets used_bytes() == 0 and clears residency.
        cache.release_all();
        EXPECT_EQ(cache.used_bytes(), 0u);
        EXPECT_FALSE(cache.try_copy_thin_to_device(make_thin_key(10), thin_readback.data_ptr(), kEntryBytes, nullptr));
        EXPECT_FALSE(cache.try_copy_edge_to_device(make_edge_key(0), readback.data_ptr(), kEntryBytes, nullptr));
    }

    TEST(Phase1PerfTest, HostCameraMapCacheMultiChunkRoundTrip) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        // 1536 x 1536 FP16 = 4.5 MiB > kMaxStagingBytesPerKind (4 MiB) -> forces 2-chunk transfer.
        constexpr size_t kH = 1536u;
        constexpr size_t kW = 1536u;
        constexpr size_t kElems = kH * kW;
        constexpr size_t kBytes = kElems * sizeof(uint16_t);
        static_assert(kBytes > HostCameraMapCache::kMaxStagingBytesPerKind);
        static_assert(kBytes < size_t{8} * 1024u * 1024u);

        HostCameraMapCache cache(size_t{8} * 1024u * 1024u);
        std::vector<uint16_t> edge_host(kElems);
        for (size_t i = 0; i < kElems; ++i) {
            edge_host[i] = static_cast<uint16_t>((i * 2654435761u >> 16u) & 0xFFFFu);
        }
        Tensor edge_src = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float16);
        Tensor edge_dst = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float16);
        ASSERT_EQ(cudaMemcpy(edge_src.data_ptr(), edge_host.data(), kBytes, cudaMemcpyHostToDevice), cudaSuccess);

        const EdgeMapCacheKey edge_key{
            42, kH, kW, 0u, false, kernels::MaskPhotoMode::BinaryGt0, 0.0f, false};
        ASSERT_TRUE(cache.try_insert_edge_from_device(edge_key, edge_src.data_ptr(), kBytes, nullptr));
        EXPECT_EQ(cache.used_bytes(), kBytes);
        ASSERT_TRUE(cache.try_copy_edge_to_device(edge_key, edge_dst.data_ptr(), kBytes, nullptr));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<uint16_t> edge_got(kElems, 0u);
        ASSERT_EQ(cudaMemcpy(edge_got.data(), edge_dst.data_ptr(), kBytes, cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(std::memcmp(edge_got.data(), edge_host.data(), kBytes), 0);

        // Multi-chunk thin_structure (4.5 MiB UInt8) must evict the 4.5 MiB edge entry and round-trip identically.
        constexpr size_t kThinH = 1536u;
        constexpr size_t kThinW = 3072u;
        static_assert(kThinH * kThinW == kBytes);
        std::vector<uint8_t> thin_host(kBytes);
        for (size_t i = 0; i < kBytes; ++i) {
            thin_host[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
        }
        Tensor thin_src = Tensor::empty({kThinH, kThinW}, Device::CUDA, DataType::UInt8);
        Tensor thin_dst = Tensor::zeros({kThinH, kThinW}, Device::CUDA, DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(thin_src.data_ptr(), thin_host.data(), kBytes, cudaMemcpyHostToDevice), cudaSuccess);

        const ThinStructureCacheKey thin_key{
            42, kThinH, kThinW, 0u, false, false, kernels::MaskPhotoMode::BinaryGt0, 0.0f, false};
        ASSERT_TRUE(cache.try_insert_thin_from_device(thin_key, thin_src.data_ptr(), kBytes, nullptr));
        EXPECT_EQ(cache.used_bytes(), kBytes);
        EXPECT_FALSE(cache.try_copy_edge_to_device(edge_key, edge_dst.data_ptr(), kBytes, nullptr));
        ASSERT_TRUE(cache.try_copy_thin_to_device(thin_key, thin_dst.data_ptr(), kBytes, nullptr));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<uint8_t> thin_got(kBytes, 0u);
        ASSERT_EQ(cudaMemcpy(thin_got.data(), thin_dst.data_ptr(), kBytes, cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(std::memcmp(thin_got.data(), thin_host.data(), kBytes), 0);
    }

    TEST(Phase1PerfTest, HostCameraMapCacheAsyncDualResolutionSlotSync) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        // Dual-fisheye L/R resolution pair (1408x1416 vs 1416x1416) matching real GeosunPre datasets.
        constexpr size_t kHL = 1408u, kWL = 1416u;
        constexpr size_t kHR = 1416u, kWR = 1416u;
        constexpr size_t kElemsL = kHL * kWL;
        constexpr size_t kElemsR = kHR * kWR;
        constexpr size_t kEdgeBytesL = kElemsL * sizeof(uint16_t);
        constexpr size_t kEdgeBytesR = kElemsR * sizeof(uint16_t);
        constexpr size_t kThinBytesL = kElemsL;
        constexpr size_t kThinBytesR = kElemsR;

        HostCameraMapCache cache(size_t{64} * 1024u * 1024u);
        std::vector<uint16_t> edge_L(kElemsL, 0x3C00u); // FP16 1.0
        std::vector<uint16_t> edge_R(kElemsR, 0x4000u); // FP16 2.0
        std::vector<uint8_t> thin_L(kThinBytesL, 0xAAu);
        std::vector<uint8_t> thin_R(kThinBytesR, 0xFFu);

        cudaStream_t train_stream = nullptr;
        ASSERT_EQ(cudaStreamCreate(&train_stream), cudaSuccess);
        cudaEvent_t free_events[2]{};
        ASSERT_EQ(cudaEventCreateWithFlags(&free_events[0], cudaEventDisableTiming), cudaSuccess);
        ASSERT_EQ(cudaEventCreateWithFlags(&free_events[1], cudaEventDisableTiming), cudaSuccess);

        const EdgeMapCacheKey edge_key_L{0, kHL, kWL, 0u, false, kernels::MaskPhotoMode::BinaryGt0, 0.0f, false};
        const EdgeMapCacheKey edge_key_R{1, kHR, kWR, 0u, false, kernels::MaskPhotoMode::BinaryGt0, 0.0f, false};
        const ThinStructureCacheKey thin_key_L{0, kHL, kWL, 0u, false, false, kernels::MaskPhotoMode::BinaryGt0, 0.0f, false};
        const ThinStructureCacheKey thin_key_R{1, kHR, kWR, 0u, false, false, kernels::MaskPhotoMode::BinaryGt0, 0.0f, false};

        {
            const CUDAStreamGuard guard(train_stream);
            Tensor tmp_eL = Tensor::empty_exact({kHL, kWL}, DataType::Float16);
            Tensor tmp_eR = Tensor::empty_exact({kHR, kWR}, DataType::Float16);
            Tensor tmp_tL = Tensor::empty_exact({kHL, kWL}, DataType::UInt8);
            Tensor tmp_tR = Tensor::empty_exact({kHR, kWR}, DataType::UInt8);
            ASSERT_EQ(cudaMemcpyAsync(tmp_eL.data_ptr(), edge_L.data(), kEdgeBytesL, cudaMemcpyHostToDevice, train_stream), cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(tmp_eR.data_ptr(), edge_R.data(), kEdgeBytesR, cudaMemcpyHostToDevice, train_stream), cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(tmp_tL.data_ptr(), thin_L.data(), kThinBytesL, cudaMemcpyHostToDevice, train_stream), cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(tmp_tR.data_ptr(), thin_R.data(), kThinBytesR, cudaMemcpyHostToDevice, train_stream), cudaSuccess);
            ASSERT_TRUE(cache.try_insert_edge_from_device(edge_key_L, tmp_eL.data_ptr(), kEdgeBytesL, train_stream));
            ASSERT_TRUE(cache.try_insert_edge_from_device(edge_key_R, tmp_eR.data_ptr(), kEdgeBytesR, train_stream));
            ASSERT_TRUE(cache.try_insert_thin_from_device(thin_key_L, tmp_tL.data_ptr(), kThinBytesL, train_stream));
            ASSERT_TRUE(cache.try_insert_thin_from_device(thin_key_R, tmp_tR.data_ptr(), kThinBytesR, train_stream));
        }

        EXPECT_TRUE(cache.has_edge(edge_key_L, kEdgeBytesL));
        EXPECT_TRUE(cache.has_edge(edge_key_R, kEdgeBytesR));
        EXPECT_FALSE(cache.has_edge(edge_key_L, kEdgeBytesR));
        EXPECT_TRUE(cache.has_thin(thin_key_L, kThinBytesL));
        EXPECT_TRUE(cache.has_thin(thin_key_R, kThinBytesR));
        EXPECT_FALSE(cache.has_thin(thin_key_L, kThinBytesR));

        // Exercise production `ensure_reusable_map_slot` + `PendingUpload` across a period-4
        // (L, L, R, R, L, L, ...) schedule on 2 double-buffered slots so BOTH slots:
        //   1) allocate at L (1408x1416),
        //   2) grow L -> R (1416x1416) via cudaMallocAsync right after busy train_stream work,
        //   3) prefix-slice R -> L without reallocation.
        constexpr size_t kDelayBytes = size_t{32} * 1024u * 1024u;
        Tensor delay_src = Tensor::zeros({kDelayBytes}, Device::CUDA, DataType::UInt8);
        Tensor delay_dst = Tensor::zeros({kDelayBytes}, Device::CUDA, DataType::UInt8);
        delay_src.set_stream(train_stream);
        delay_dst.set_stream(train_stream);

        std::array<Tensor, 2> backing{};
        std::array<Tensor, 2> views{};
        uint32_t slot_idx = 0;
        HostCameraMapCache::PendingUpload pending{};
        bool saw_growth = false;
        bool saw_prefix_slice = false;
        std::vector<Tensor> scratch_snapshots;
        std::vector<Tensor> upload_snapshots;
        std::vector<uint16_t> expected_upload_vals;
        const uint64_t gen0 = cache.release_generation();

        for (int step = 0; step < 16; ++step) {
            if (pending) {
                ASSERT_EQ(cache.wait_pending_upload(pending, train_stream), cudaSuccess);
            }
            ASSERT_EQ(cudaEventRecord(free_events[slot_idx], train_stream), cudaSuccess);

            const bool is_R = ((step / 2) % 2) == 1;
            const size_t h = is_R ? kHR : kHL;
            const size_t w = is_R ? kWR : kWL;
            const size_t needed = h * w;
            const uint32_t next_slot = slot_idx ^ 1u;

            // Keep train_stream busy on a recycled exact-size block before slot growth:
            // if upload_stream_ failed to wait for post-empty_exact free_events[next_slot],
            // upload_stream_ would clobber `scratch` before `scratch_snap` copies it!
            Tensor scratch_snap;
            {
                const CUDAStreamGuard guard(train_stream);
                Tensor scratch = Tensor::empty_exact({needed}, DataType::Float16);
                ASSERT_EQ(cudaMemsetAsync(scratch.data_ptr(), 0x55, scratch.bytes(), train_stream), cudaSuccess);
                for (int r = 0; r < 6; ++r) {
                    ASSERT_EQ(cudaMemcpyAsync(delay_dst.data_ptr(), delay_src.data_ptr(),
                                              kDelayBytes, cudaMemcpyDeviceToDevice, train_stream),
                              cudaSuccess);
                }
                scratch_snap = Tensor::empty({2u}, Device::CUDA, DataType::Float16);
                ASSERT_EQ(cudaMemcpyAsync(scratch_snap.data_ptr(), scratch.data_ptr(),
                                          sizeof(uint16_t), cudaMemcpyDeviceToDevice, train_stream),
                          cudaSuccess);
                ASSERT_EQ(cudaMemcpyAsync(static_cast<uint16_t*>(scratch_snap.data_ptr()) + 1u,
                                          static_cast<const uint16_t*>(scratch.data_ptr()) + (needed - 1u),
                                          sizeof(uint16_t), cudaMemcpyDeviceToDevice, train_stream),
                          cudaSuccess);
            }
            scratch_snapshots.push_back(std::move(scratch_snap));

            const size_t prev_cap = backing[next_slot].is_valid() ? backing[next_slot].numel() : 0u;
            const TensorShape map_shape{h, w};
            ensure_reusable_map_slot(
                backing[next_slot], views[next_slot], map_shape, DataType::Float16,
                train_stream, free_events[next_slot]);
            if (prev_cap > 0u && backing[next_slot].numel() > prev_cap) {
                saw_growth = true;
            }
            if (backing[next_slot].numel() > needed) {
                saw_prefix_slice = true;
            }
            ASSERT_EQ(views[next_slot].shape(), map_shape);
            ASSERT_TRUE(views[next_slot].is_contiguous());

            ASSERT_TRUE(cache.try_copy_edge_to_device_async(
                is_R ? edge_key_R : edge_key_L,
                views[next_slot].data_ptr(), views[next_slot].bytes(),
                free_events[next_slot], &pending));
            slot_idx = next_slot;
            ASSERT_TRUE(static_cast<bool>(pending));
            ASSERT_EQ(cache.wait_pending_upload(pending, train_stream), cudaSuccess);

            Tensor upload_snap;
            {
                const CUDAStreamGuard guard(train_stream);
                upload_snap = Tensor::empty({2u}, Device::CUDA, DataType::Float16);
            }
            ASSERT_EQ(cudaMemcpyAsync(upload_snap.data_ptr(), views[slot_idx].data_ptr(),
                                      sizeof(uint16_t), cudaMemcpyDeviceToDevice, train_stream),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(static_cast<uint16_t*>(upload_snap.data_ptr()) + 1u,
                                      static_cast<const uint16_t*>(views[slot_idx].data_ptr()) + (needed - 1u),
                                      sizeof(uint16_t), cudaMemcpyDeviceToDevice, train_stream),
                      cudaSuccess);
            upload_snapshots.push_back(std::move(upload_snap));
            expected_upload_vals.push_back(is_R ? 0x4000u : 0x3C00u);
        }

        ASSERT_EQ(cudaStreamSynchronize(train_stream), cudaSuccess);
        EXPECT_TRUE(saw_growth);
        EXPECT_TRUE(saw_prefix_slice);
        for (size_t i = 0; i < scratch_snapshots.size(); ++i) {
            uint16_t s[2]{};
            uint16_t u[2]{};
            ASSERT_EQ(cudaMemcpy(s, scratch_snapshots[i].data_ptr(), sizeof(s), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(u, upload_snapshots[i].data_ptr(), sizeof(u), cudaMemcpyDeviceToHost), cudaSuccess);
            EXPECT_EQ(s[0], 0x5555u) << "scratch head clobbered at step=" << i;
            EXPECT_EQ(s[1], 0x5555u) << "scratch tail clobbered at step=" << i;
            EXPECT_EQ(u[0], expected_upload_vals[i]) << "upload head mismatch at step=" << i;
            EXPECT_EQ(u[1], expected_upload_vals[i]) << "upload tail mismatch at step=" << i;
        }

        // Verify generation-guarded PendingUpload invalidation: calling release_all() while a
        // PendingUpload is still held must make subsequent wait_pending_upload / sync_pending_upload
        // safe no-ops rather than passing a destroyed cudaEvent_t to the CUDA runtime.
        HostCameraMapCache::PendingUpload stale_pending{};
        ASSERT_TRUE(cache.try_copy_edge_to_device_async(
            edge_key_R, views[slot_idx].data_ptr(), views[slot_idx].bytes(),
            free_events[slot_idx], &stale_pending));
        ASSERT_TRUE(static_cast<bool>(stale_pending));
        cache.release_all();
        EXPECT_GT(cache.release_generation(), gen0);
        EXPECT_EQ(cache.wait_pending_upload(stale_pending, train_stream), cudaSuccess);
        EXPECT_FALSE(static_cast<bool>(stale_pending));
        cache.sync_pending_upload(stale_pending);

        views[0] = {};
        views[1] = {};
        backing[0] = {};
        backing[1] = {};
        ASSERT_EQ(cudaEventDestroy(free_events[0]), cudaSuccess);
        ASSERT_EQ(cudaEventDestroy(free_events[1]), cudaSuccess);
        CudaMemoryPool::instance().release_stream(train_stream);
        ASSERT_EQ(cudaStreamDestroy(train_stream), cudaSuccess);
    }

    TEST(Phase1PerfTest, HostCameraMapCacheAsyncInsertAndHarvest) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        constexpr size_t kH = 64u;
        constexpr size_t kW = 64u;
        constexpr size_t kElems = kH * kW;
        constexpr size_t kEdgeBytes = kElems * sizeof(uint16_t);
        constexpr size_t kThinBytes = kElems;

        cudaStream_t train_stream = nullptr;
        ASSERT_EQ(cudaStreamCreate(&train_stream), cudaSuccess);

        std::vector<uint16_t> edge_host(kElems);
        std::vector<uint8_t> thin_host(kElems);
        for (size_t i = 0; i < kElems; ++i) {
            edge_host[i] = static_cast<uint16_t>(0x3C00u + (i % 64u));
            thin_host[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xFFu);
        }

        HostCameraMapCache cache(kEdgeBytes + kThinBytes);
        const EdgeMapCacheKey edge_key{7, kH, kW, 0u, false, kernels::MaskPhotoMode::BinaryGt0, 0.0f, false};
        const ThinStructureCacheKey thin_key{7, kH, kW, 0u, false, false, kernels::MaskPhotoMode::BinaryGt0, 0.0f, false};

        {
            const CUDAStreamGuard guard(train_stream);
            Tensor edge_src = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float16);
            Tensor thin_src = Tensor::empty({kH, kW}, Device::CUDA, DataType::UInt8);
            ASSERT_EQ(cudaMemcpyAsync(edge_src.data_ptr(), edge_host.data(), kEdgeBytes, cudaMemcpyHostToDevice, train_stream),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(thin_src.data_ptr(), thin_host.data(), kThinBytes, cudaMemcpyHostToDevice, train_stream),
                      cudaSuccess);

            HostCameraMapCache::PendingUpload edge_done{};
            HostCameraMapCache::PendingUpload thin_done{};
            ASSERT_TRUE(cache.try_insert_edge_from_device_async(edge_key, edge_src, train_stream, &edge_done));
            ASSERT_TRUE(cache.try_insert_thin_from_device_async(thin_key, thin_src, train_stream, &thin_done));
            ASSERT_TRUE(static_cast<bool>(edge_done));
            ASSERT_TRUE(static_cast<bool>(thin_done));

            // Synchronizing only the returned read-done events and harvesting must populate both maps.
            cache.sync_pending_upload(edge_done);
            cache.sync_pending_upload(thin_done);
            cache.harvest_pending_inserts();
        }

        EXPECT_TRUE(cache.has_edge(edge_key, kEdgeBytes));
        EXPECT_TRUE(cache.has_thin(thin_key, kThinBytes));
        EXPECT_EQ(cache.used_bytes(), kEdgeBytes + kThinBytes);

        Tensor edge_dst = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float16);
        Tensor thin_dst = Tensor::zeros({kH, kW}, Device::CUDA, DataType::UInt8);
        ASSERT_TRUE(cache.try_copy_edge_to_device(edge_key, edge_dst.data_ptr(), kEdgeBytes, train_stream));
        ASSERT_TRUE(cache.try_copy_thin_to_device(thin_key, thin_dst.data_ptr(), kThinBytes, train_stream));
        ASSERT_EQ(cudaStreamSynchronize(train_stream), cudaSuccess);

        std::vector<uint16_t> edge_got(kElems, 0u);
        std::vector<uint8_t> thin_got(kElems, 0u);
        ASSERT_EQ(cudaMemcpy(edge_got.data(), edge_dst.data_ptr(), kEdgeBytes, cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(thin_got.data(), thin_dst.data_ptr(), kThinBytes, cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(edge_got, edge_host);
        EXPECT_EQ(thin_got, thin_host);

        // Verify in-flight async inserts survive clear_edge_maps() cancellation AND
        // recycled-slot PendingUpload handles become safe no-ops after harvest/reuse.
        {
            const CUDAStreamGuard guard(train_stream);
            const EdgeMapCacheKey edge_key2{8, kH, kW, 0u, false, kernels::MaskPhotoMode::BinaryGt0, 0.0f, false};
            Tensor edge_src2 = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float16);

            // 1) In-flight cancellation via clear_edge_maps() must drop the pending entry cleanly.
            cache.clear_edge_maps();
            HostCameraMapCache::PendingUpload cancelled{};
            ASSERT_TRUE(cache.try_insert_edge_from_device_async(edge_key, edge_src2, train_stream, &cancelled));
            cache.clear_edge_maps();
            EXPECT_FALSE(cache.has_edge(edge_key, kEdgeBytes));
            EXPECT_EQ(cache.wait_pending_upload(cancelled, train_stream), cudaSuccess);

            // 2) Harvested PendingUpload handle must not alias a reused AsyncInsertSlot.
            HostCameraMapCache::PendingUpload first_done{};
            ASSERT_TRUE(cache.try_insert_edge_from_device_async(edge_key, edge_src2, train_stream, &first_done));
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            cache.harvest_pending_inserts();
            EXPECT_TRUE(cache.has_edge(edge_key, kEdgeBytes));
            // Start a second insert that may reuse a slot; waiting on the already-harvested handle
            // must be a generation-checked no-op.
            HostCameraMapCache::PendingUpload second_done{};
            (void)cache.try_insert_edge_from_device_async(edge_key2, edge_src2, train_stream, &second_done);
            EXPECT_EQ(cache.wait_pending_upload(first_done, train_stream), cudaSuccess);

            cache.release_all();
            EXPECT_EQ(cache.used_bytes(), 0u);
            EXPECT_EQ(cache.wait_pending_upload(second_done, train_stream), cudaSuccess);
        }

        edge_dst = {};
        thin_dst = {};
        CudaMemoryPool::instance().release_stream(train_stream);
        ASSERT_EQ(cudaStreamDestroy(train_stream), cudaSuccess);
    }

    TEST(Phase1PerfTest, SinglePassUtCompactAndCapacityOverflowRerun) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;

        static_assert(sizeof(gsplat_lfs::VisibleSplat) == 64);
        static_assert(alignof(gsplat_lfs::VisibleSplat) == 16);

        constexpr uint32_t kN = 4096u;
        constexpr uint32_t kW = 256u;
        constexpr uint32_t kH = 256u;
        constexpr uint32_t kGuard = 64u;
        constexpr uint32_t kBufCap = kN + kGuard;
        constexpr uint32_t kSmallCap = 32u;
        constexpr float kEps2d = 0.3f;
        constexpr float kNear = 0.1f;
        constexpr float kFar = 100.0f;
        constexpr float kRadiusClip = 0.0f;
        static constexpr int32_t kCanaryInt = 0x5A5A5A5A;
        static constexpr uint32_t kCanaryFloatBits = 0xCF123456u;

        std::mt19937 rng(20260420u);
        std::uniform_real_distribution<float> u_xy(-4.5f, 4.5f);
        std::uniform_real_distribution<float> u_z(-1.0f, 14.0f);
        std::uniform_real_distribution<float> u_q(-1.0f, 1.0f);
        std::uniform_real_distribution<float> u_log_s(std::log(0.25f), std::log(1.8f));
        std::uniform_real_distribution<float> u_opac(-6.5f, 3.0f);

        std::vector<float> h_means(kN * 3u);
        std::vector<float> h_quats(kN * 4u);
        std::vector<float> h_scales(kN * 3u);
        std::vector<float> h_opacities(kN);
        for (uint32_t i = 0; i < kN; ++i) {
            h_means[i * 3u + 0u] = u_xy(rng);
            h_means[i * 3u + 1u] = u_xy(rng);
            h_means[i * 3u + 2u] = u_z(rng);
            if (i == 17u || i == 1025u) {
                // Near-zero quaternion rows must be culled identically in both paths.
                h_quats[i * 4u + 0u] = 0.0f;
                h_quats[i * 4u + 1u] = 0.0f;
                h_quats[i * 4u + 2u] = 0.0f;
                h_quats[i * 4u + 3u] = 0.0f;
            } else {
                h_quats[i * 4u + 0u] = u_q(rng);
                h_quats[i * 4u + 1u] = u_q(rng);
                h_quats[i * 4u + 2u] = u_q(rng);
                h_quats[i * 4u + 3u] = u_q(rng);
            }
            h_scales[i * 3u + 0u] = u_log_s(rng);
            h_scales[i * 3u + 1u] = u_log_s(rng);
            h_scales[i * 3u + 2u] = u_log_s(rng);
            h_opacities[i] = u_opac(rng);
        }

        // Non-identity orthonormal world-to-camera pose so cam_o = -(R^T * t) != 0.
        auto make_viewmat = [](const float yaw, const float pitch, const float tx, const float ty, const float tz) {
            const float cy = std::cos(yaw), sy = std::sin(yaw);
            const float cp = std::cos(pitch), sp = std::sin(pitch);
            // R = Rx(pitch) * Ry(yaw)
            return std::vector<float>{
                cy, 0.0f, sy, tx,
                sp * sy, cp, -sp * cy, ty,
                -cp * sy, sp, cp * cy, tz,
                0.0f, 0.0f, 0.0f, 1.0f,
            };
        };
        const std::vector<float> h_vm0 = make_viewmat(0.18f, -0.11f, 0.35f, -0.25f, 1.4f);
        const std::vector<float> h_vm1 = make_viewmat(0.24f, -0.07f, 0.42f, -0.20f, 1.48f);
        const std::vector<float> h_K{
            180.0f, 0.0f, 128.0f,
            0.0f, 180.0f, 128.0f,
            0.0f, 0.0f, 1.0f,
        };
        const std::vector<float> h_fisheye_rad{-0.04f, 0.01f, -0.002f, 0.0005f};

        const Tensor d_means = Tensor::from_vector(h_means, {kN, 3}, Device::CUDA);
        const Tensor d_quats = Tensor::from_vector(h_quats, {kN, 4}, Device::CUDA);
        const Tensor d_scales = Tensor::from_vector(h_scales, {kN, 3}, Device::CUDA);
        const Tensor d_opacities = Tensor::from_vector(h_opacities, {kN}, Device::CUDA);
        const Tensor d_vm0 = Tensor::from_vector(h_vm0, {4, 4}, Device::CUDA);
        const Tensor d_vm1 = Tensor::from_vector(h_vm1, {4, 4}, Device::CUDA);
        const Tensor d_K = Tensor::from_vector(h_K, {3, 3}, Device::CUDA);
        const Tensor d_fisheye_rad = Tensor::from_vector(h_fisheye_rad, {4}, Device::CUDA);

        const size_t cub_ws_bytes = gsplat_lfs::query_vis_select_workspace_bytes(kN, nullptr);
        Tensor d_vis_mask = Tensor::zeros({kN}, Device::CUDA, DataType::UInt8);
        Tensor d_cub_ws = Tensor::empty({std::max<size_t>(cub_ws_bytes, 1u)}, Device::CUDA, DataType::UInt8);
        Tensor d_ref_vis_gids = Tensor::zeros({kN}, Device::CUDA, DataType::Int32);
        Tensor d_ref_nnz = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
        Tensor d_ref_radii = Tensor::zeros({kN, 2}, Device::CUDA, DataType::Int32);
        Tensor d_ref_means2d = Tensor::zeros({kN, 2}, Device::CUDA, DataType::Float32);
        Tensor d_ref_depths = Tensor::zeros({kN}, Device::CUDA, DataType::Float32);
        Tensor d_ref_conics = Tensor::zeros({kN, 3}, Device::CUDA, DataType::Float32);
        Tensor d_ref_comp = Tensor::zeros({kN}, Device::CUDA, DataType::Float32);
        Tensor d_ref_dil = Tensor::zeros({kN}, Device::CUDA, DataType::Float32);

        const uint32_t kCanaryFloatInt = kCanaryFloatBits;
        float canary_float = 0.0f;
        std::memcpy(&canary_float, &kCanaryFloatInt, sizeof(float));

        auto fill_canary_f = [&](Tensor& t, const size_t count) {
            std::vector<float> buf(count, canary_float);
            ASSERT_EQ(cudaMemcpy(t.ptr<float>(), buf.data(), count * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        };
        auto fill_canary_i = [&](Tensor& t, const size_t count) {
            std::vector<int32_t> buf(count, kCanaryInt);
            ASSERT_EQ(cudaMemcpy(t.ptr<int32_t>(), buf.data(), count * sizeof(int32_t), cudaMemcpyHostToDevice), cudaSuccess);
        };
        auto fill_canary_bytes = [&](Tensor& t, const size_t bytes) {
            ASSERT_EQ(cudaMemset(t.data_ptr(), 0x5A, bytes), cudaSuccess);
        };

        auto check_canary_i = [&](const Tensor& t, const size_t start_elem, const size_t total_elems, const char* label) {
            std::vector<int32_t> buf(total_elems);
            ASSERT_EQ(cudaMemcpy(buf.data(), t.ptr<int32_t>(), total_elems * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
            for (size_t i = start_elem; i < total_elems; ++i) {
                ASSERT_EQ(buf[i], kCanaryInt) << label << " canary corrupted at elem " << i;
            }
        };
        auto check_canary_f = [&](const Tensor& t, const size_t start_elem, const size_t total_elems, const char* label) {
            std::vector<uint32_t> buf(total_elems);
            ASSERT_EQ(cudaMemcpy(buf.data(), t.ptr<float>(), total_elems * sizeof(uint32_t), cudaMemcpyDeviceToHost), cudaSuccess);
            for (size_t i = start_elem; i < total_elems; ++i) {
                ASSERT_EQ(buf[i], kCanaryFloatBits) << label << " canary corrupted at elem " << i;
            }
        };
        auto check_canary_bytes = [&](const Tensor& t, const size_t start_byte, const size_t total_bytes, const char* label) {
            std::vector<uint8_t> buf(total_bytes);
            ASSERT_EQ(cudaMemcpy(buf.data(), t.data_ptr(), total_bytes, cudaMemcpyDeviceToHost), cudaSuccess);
            for (size_t i = start_byte; i < total_bytes; ++i) {
                ASSERT_EQ(buf[i], 0x5A) << label << " canary corrupted at byte " << i;
            }
        };

        Tensor d_cmp_vis_gids = Tensor::empty({kBufCap}, Device::CUDA, DataType::Int32);
        Tensor d_cmp_radii = Tensor::empty({kBufCap, 2}, Device::CUDA, DataType::Int32);
        Tensor d_cmp_means2d = Tensor::empty({kBufCap, 2}, Device::CUDA, DataType::Float32);
        Tensor d_cmp_depths = Tensor::empty({kBufCap}, Device::CUDA, DataType::Float32);
        Tensor d_cmp_conics = Tensor::empty({kBufCap, 3}, Device::CUDA, DataType::Float32);
        Tensor d_cmp_comp = Tensor::empty({kBufCap}, Device::CUDA, DataType::Float32);
        Tensor d_cmp_dil = Tensor::empty({kBufCap}, Device::CUDA, DataType::Float32);
        Tensor d_cmp_vs = Tensor::empty({static_cast<size_t>(kBufCap) * sizeof(gsplat_lfs::VisibleSplat)},
                                        Device::CUDA, DataType::UInt8);
        Tensor d_cmp_nnz = Tensor::zeros({1}, Device::CUDA, DataType::Int32);

        struct CaseCfg {
            const char* name;
            ::CameraModelType cam;
            ::ShutterType rs;
            bool use_vm1;
            const float* rad_ptr;
            bool calc_comp;
        };
        const std::vector<CaseCfg> cases{
            {"Fisheye_RS_CompOn", ::CameraModelType::FISHEYE, ::ShutterType::ROLLING_TOP_TO_BOTTOM, true, d_fisheye_rad.ptr<float>(), true},
            {"Fisheye_RS_CompOff", ::CameraModelType::FISHEYE, ::ShutterType::ROLLING_TOP_TO_BOTTOM, true, d_fisheye_rad.ptr<float>(), false},
            {"Pinhole_Global_CompOn", ::CameraModelType::PINHOLE, ::ShutterType::GLOBAL, false, nullptr, true},
            {"Pinhole_Global_CompOff", ::CameraModelType::PINHOLE, ::ShutterType::GLOBAL, false, nullptr, false},
        };

        // Precompute camera origin from h_vm0: -(R^T * t)
        const double cam_ox = -(double(h_vm0[0]) * h_vm0[3] + double(h_vm0[4]) * h_vm0[7] + double(h_vm0[8]) * h_vm0[11]);
        const double cam_oy = -(double(h_vm0[1]) * h_vm0[3] + double(h_vm0[5]) * h_vm0[7] + double(h_vm0[9]) * h_vm0[11]);
        const double cam_oz = -(double(h_vm0[2]) * h_vm0[3] + double(h_vm0[6]) * h_vm0[7] + double(h_vm0[10]) * h_vm0[11]);

        UnscentedTransformParameters ut{};

        auto verify_against_ref = [&](const CaseCfg& cfg, const uint32_t ref_nnz) {
            uint32_t cmp_nnz = 0;
            ASSERT_EQ(cudaMemcpy(&cmp_nnz, d_cmp_nnz.data_ptr(), sizeof(uint32_t), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_EQ(cmp_nnz, ref_nnz) << cfg.name;

            std::vector<int32_t> ref_gids(ref_nnz), ref_r(ref_nnz * 2u);
            std::vector<float> ref_m2(ref_nnz * 2u), ref_d(ref_nnz), ref_c(ref_nnz * 3u);
            std::vector<float> ref_comp(ref_nnz, 1.0f), ref_dil(ref_nnz, 0.0f);
            ASSERT_EQ(cudaMemcpy(ref_gids.data(), d_ref_vis_gids.ptr<int32_t>(), ref_nnz * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(ref_r.data(), d_ref_radii.ptr<int32_t>(), ref_nnz * 2u * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(ref_m2.data(), d_ref_means2d.ptr<float>(), ref_nnz * 2u * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(ref_d.data(), d_ref_depths.ptr<float>(), ref_nnz * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(ref_c.data(), d_ref_conics.ptr<float>(), ref_nnz * 3u * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
            if (cfg.calc_comp) {
                ASSERT_EQ(cudaMemcpy(ref_comp.data(), d_ref_comp.ptr<float>(), ref_nnz * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(ref_dil.data(), d_ref_dil.ptr<float>(), ref_nnz * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
            }

            std::vector<int32_t> cmp_gids(cmp_nnz), cmp_r(cmp_nnz * 2u);
            std::vector<float> cmp_m2(cmp_nnz * 2u), cmp_d(cmp_nnz), cmp_c(cmp_nnz * 3u);
            std::vector<float> cmp_comp(cmp_nnz, 1.0f), cmp_dil(cmp_nnz, 0.0f);
            std::vector<gsplat_lfs::VisibleSplat> cmp_vs(cmp_nnz);
            ASSERT_EQ(cudaMemcpy(cmp_gids.data(), d_cmp_vis_gids.ptr<int32_t>(), cmp_nnz * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(cmp_r.data(), d_cmp_radii.ptr<int32_t>(), cmp_nnz * 2u * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(cmp_m2.data(), d_cmp_means2d.ptr<float>(), cmp_nnz * 2u * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(cmp_d.data(), d_cmp_depths.ptr<float>(), cmp_nnz * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(cmp_c.data(), d_cmp_conics.ptr<float>(), cmp_nnz * 3u * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
            if (cfg.calc_comp) {
                ASSERT_EQ(cudaMemcpy(cmp_comp.data(), d_cmp_comp.ptr<float>(), cmp_nnz * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
                ASSERT_EQ(cudaMemcpy(cmp_dil.data(), d_cmp_dil.ptr<float>(), cmp_nnz * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
            }
            ASSERT_EQ(cudaMemcpy(cmp_vs.data(), d_cmp_vs.data_ptr(), cmp_nnz * sizeof(gsplat_lfs::VisibleSplat), cudaMemcpyDeviceToHost), cudaSuccess);

            std::vector<uint32_t> ref_ord(ref_nnz), cmp_ord(cmp_nnz);
            for (uint32_t i = 0; i < ref_nnz; ++i) {
                ref_ord[i] = i;
                cmp_ord[i] = i;
            }
            std::sort(ref_ord.begin(), ref_ord.end(), [&](uint32_t a, uint32_t b) { return ref_gids[a] < ref_gids[b]; });
            std::sort(cmp_ord.begin(), cmp_ord.end(), [&](uint32_t a, uint32_t b) { return cmp_gids[a] < cmp_gids[b]; });

            for (uint32_t k = 0; k < ref_nnz; ++k) {
                const uint32_t ri = ref_ord[k];
                const uint32_t ci = cmp_ord[k];
                const int32_t gid = ref_gids[ri];
                ASSERT_EQ(cmp_gids[ci], gid) << cfg.name << " sorted idx " << k;
                ASSERT_EQ(cmp_r[ci * 2u + 0u], ref_r[ri * 2u + 0u]) << cfg.name << " gid=" << gid;
                ASSERT_EQ(cmp_r[ci * 2u + 1u], ref_r[ri * 2u + 1u]) << cfg.name << " gid=" << gid;
                EXPECT_NEAR(cmp_m2[ci * 2u + 0u], ref_m2[ri * 2u + 0u], 1e-6f) << cfg.name << " gid=" << gid;
                EXPECT_NEAR(cmp_m2[ci * 2u + 1u], ref_m2[ri * 2u + 1u], 1e-6f) << cfg.name << " gid=" << gid;
                EXPECT_NEAR(cmp_d[ci], ref_d[ri], 1e-6f) << cfg.name << " gid=" << gid;
                EXPECT_NEAR(cmp_c[ci * 3u + 0u], ref_c[ri * 3u + 0u], 1e-6f) << cfg.name << " gid=" << gid;
                EXPECT_NEAR(cmp_c[ci * 3u + 1u], ref_c[ri * 3u + 1u], 1e-6f) << cfg.name << " gid=" << gid;
                EXPECT_NEAR(cmp_c[ci * 3u + 2u], ref_c[ri * 3u + 2u], 1e-6f) << cfg.name << " gid=" << gid;
                if (cfg.calc_comp) {
                    EXPECT_NEAR(cmp_comp[ci], ref_comp[ri], 1e-6f) << cfg.name << " gid=" << gid;
                    EXPECT_NEAR(cmp_dil[ci], ref_dil[ri], 1e-6f) << cfg.name << " gid=" << gid;
                }

                // CPU reference for 64B VisibleSplat
                const double qw = h_quats[gid * 4u + 0u];
                const double qx = h_quats[gid * 4u + 1u];
                const double qy = h_quats[gid * 4u + 2u];
                const double qz = h_quats[gid * 4u + 3u];
                const double qinv = 1.0 / std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
                const double w = qw * qinv, x = qx * qinv, y = qy * qinv, z = qz * qinv;
                const double x2 = x * x, y2 = y * y, z2 = z * z;
                const double xy = x * y, xz = x * z, yz = y * z;
                const double wx = w * x, wy = w * y, wz = w * z;
                // R[col][row] matching Utils.cuh quat_to_rotmat
                const double R[3][3] = {
                    {1.0 - 2.0 * (y2 + z2), 2.0 * (xy + wz), 2.0 * (xz - wy)},
                    {2.0 * (xy - wz), 1.0 - 2.0 * (x2 + z2), 2.0 * (yz + wx)},
                    {2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (x2 + y2)},
                };
                const double raw_s[3] = {
                    std::exp(double(h_scales[gid * 3u + 0u])),
                    std::exp(double(h_scales[gid * 3u + 1u])),
                    std::exp(double(h_scales[gid * 3u + 2u])),
                };
                const double sigma2 = cfg.calc_comp ? double(ref_dil[ri]) : 0.0;
                const double eff_s[3] = {
                    std::sqrt(raw_s[0] * raw_s[0] + sigma2),
                    std::sqrt(raw_s[1] * raw_s[1] + sigma2),
                    std::sqrt(raw_s[2] * raw_s[2] + sigma2),
                };
                // Mt = diag(1/eff_s) * R^T, column-major: Mt[col][row] = R[row][col] / eff_s[row]
                double Mt[3][3];
                for (int col = 0; col < 3; ++col) {
                    for (int row = 0; row < 3; ++row) {
                        Mt[col][row] = R[row][col] / eff_s[row];
                    }
                }
                const double mx = h_means[gid * 3u + 0u];
                const double my = h_means[gid * 3u + 1u];
                const double mz = h_means[gid * 3u + 2u];
                double ex_x = mx, ex_y = my, ex_z = mz;
                if (cfg.rs == ::ShutterType::GLOBAL) {
                    const double dx = cam_ox - mx;
                    const double dy = cam_oy - my;
                    const double dz = cam_oz - mz;
                    ex_x = Mt[0][0] * dx + Mt[1][0] * dy + Mt[2][0] * dz;
                    ex_y = Mt[0][1] * dx + Mt[1][1] * dy + Mt[2][1] * dz;
                    ex_z = Mt[0][2] * dx + Mt[1][2] * dy + Mt[2][2] * dz;
                }
                const double opac_act = 1.0 / (1.0 + std::exp(-double(h_opacities[gid])));
                const double opac_eff = opac_act * (cfg.calc_comp ? double(ref_comp[ri]) : 1.0);
                const float exp_max_gd = (static_cast<float>(opac_eff) >= (1.0f / 255.0f))
                                             ? static_cast<float>(2.0 * std::log(255.0 * opac_eff) + 1e-3)
                                             : -1.0f;

                // Pure FP32 (--use_fast_math rsqrtf/__expf/rcp) vs FP64 reference:
                // error scales with row norm (1/eff_s[row]) for Mt and with (1/eff_s[row])*||cam_o-mean|| for gro.
                const double d_norm = (cfg.rs == ::ShutterType::GLOBAL)
                                          ? std::sqrt((cam_ox - mx) * (cam_ox - mx) +
                                                      (cam_oy - my) * (cam_oy - my) +
                                                      (cam_oz - mz) * (cam_oz - mz))
                                          : 1.0;
                auto mt_tol = [&](const int row) {
                    return 1e-6f * std::max(1.0f, static_cast<float>(1.0 / eff_s[row]));
                };
                auto pos_tol = [&](const int row) {
                    return 1e-6f * std::max(1.0f, static_cast<float>(d_norm / eff_s[row]));
                };
                const auto& vs = cmp_vs[ci];
                EXPECT_NEAR(vs.xyz_or_gro_opac.x, static_cast<float>(ex_x), pos_tol(0)) << cfg.name << " gid=" << gid;
                EXPECT_NEAR(vs.xyz_or_gro_opac.y, static_cast<float>(ex_y), pos_tol(1)) << cfg.name << " gid=" << gid;
                EXPECT_NEAR(vs.xyz_or_gro_opac.z, static_cast<float>(ex_z), pos_tol(2)) << cfg.name << " gid=" << gid;
                EXPECT_NEAR(vs.xyz_or_gro_opac.w, static_cast<float>(opac_eff), 1e-6f) << cfg.name << " gid=" << gid;
                EXPECT_NEAR(vs.mt_c0_pad.x, static_cast<float>(Mt[0][0]), mt_tol(0)) << cfg.name << " gid=" << gid;
                EXPECT_NEAR(vs.mt_c0_pad.y, static_cast<float>(Mt[0][1]), mt_tol(1)) << cfg.name << " gid=" << gid;
                EXPECT_NEAR(vs.mt_c0_pad.z, static_cast<float>(Mt[0][2]), mt_tol(2)) << cfg.name << " gid=" << gid;
                EXPECT_EQ(vs.mt_c0_pad.w, 0.0f) << cfg.name << " gid=" << gid;
                EXPECT_NEAR(vs.mt_c1_maxgd.x, static_cast<float>(Mt[1][0]), mt_tol(0)) << cfg.name << " gid=" << gid;
                EXPECT_NEAR(vs.mt_c1_maxgd.y, static_cast<float>(Mt[1][1]), mt_tol(1)) << cfg.name << " gid=" << gid;
                EXPECT_NEAR(vs.mt_c1_maxgd.z, static_cast<float>(Mt[1][2]), mt_tol(2)) << cfg.name << " gid=" << gid;
                EXPECT_NEAR(vs.mt_c1_maxgd.w, exp_max_gd, 1e-6f * std::max(1.0f, std::fabs(exp_max_gd))) << cfg.name << " gid=" << gid;
                EXPECT_NEAR(vs.mt_c2_pad.x, static_cast<float>(Mt[2][0]), mt_tol(0)) << cfg.name << " gid=" << gid;
                EXPECT_NEAR(vs.mt_c2_pad.y, static_cast<float>(Mt[2][1]), mt_tol(1)) << cfg.name << " gid=" << gid;
                EXPECT_NEAR(vs.mt_c2_pad.z, static_cast<float>(Mt[2][2]), mt_tol(2)) << cfg.name << " gid=" << gid;
                EXPECT_EQ(vs.mt_c2_pad.w, 0.0f) << cfg.name << " gid=" << gid;
            }
        };

        for (const auto& cfg : cases) {
            const float* const vm1_ptr = cfg.use_vm1 ? d_vm1.ptr<float>() : nullptr;
            // Reference 2-pass path
            gsplat_lfs::projection_ut_3dgs_cull_and_select(
                d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(), d_opacities.ptr<float>(),
                d_vm0.ptr<float>(), vm1_ptr, d_K.ptr<float>(),
                kN, kW, kH, kEps2d, kNear, kFar, kRadiusClip, cfg.calc_comp,
                cfg.cam, ut, cfg.rs, cfg.rad_ptr, nullptr, nullptr,
                d_vis_mask.ptr<uint8_t>(), d_ref_vis_gids.ptr<int32_t>(),
                reinterpret_cast<uint32_t*>(d_ref_nnz.data_ptr()),
                d_cub_ws.data_ptr(), cub_ws_bytes, nullptr);
            uint32_t ref_nnz = 0;
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(&ref_nnz, d_ref_nnz.data_ptr(), sizeof(uint32_t), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_GT(ref_nnz, kSmallCap) << cfg.name;
            ASSERT_LT(ref_nnz, kN) << cfg.name; // verify culling actually removed splats

            gsplat_lfs::projection_ut_3dgs_fused(
                d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(), d_opacities.ptr<float>(),
                d_vm0.ptr<float>(), vm1_ptr, d_K.ptr<float>(),
                kN, 1u, kW, kH, kEps2d, kNear, kFar, kRadiusClip, cfg.calc_comp,
                cfg.cam, ut, cfg.rs, cfg.rad_ptr, nullptr, nullptr,
                d_ref_radii.ptr<int32_t>(), d_ref_means2d.ptr<float>(), d_ref_depths.ptr<float>(),
                d_ref_conics.ptr<float>(),
                cfg.calc_comp ? d_ref_comp.ptr<float>() : nullptr,
                cfg.calc_comp ? d_ref_dil.ptr<float>() : nullptr,
                nullptr, ref_nnz, d_ref_vis_gids.ptr<int32_t>());
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            // Overflow test: max_vis_cap = 32 with canaries in [32, kBufCap)
            fill_canary_i(d_cmp_vis_gids, kBufCap);
            fill_canary_i(d_cmp_radii, kBufCap * 2u);
            fill_canary_f(d_cmp_means2d, kBufCap * 2u);
            fill_canary_f(d_cmp_depths, kBufCap);
            fill_canary_f(d_cmp_conics, kBufCap * 3u);
            fill_canary_f(d_cmp_comp, kBufCap);
            fill_canary_f(d_cmp_dil, kBufCap);
            fill_canary_bytes(d_cmp_vs, static_cast<size_t>(kBufCap) * sizeof(gsplat_lfs::VisibleSplat));
            d_cmp_nnz.zero_();

            gsplat_lfs::projection_ut_3dgs_compact(
                d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(), d_opacities.ptr<float>(),
                d_vm0.ptr<float>(), vm1_ptr, d_K.ptr<float>(),
                kN, kW, kH, kEps2d, kNear, kFar, kRadiusClip, cfg.calc_comp,
                cfg.cam, ut, cfg.rs, cfg.rad_ptr, nullptr, nullptr,
                kSmallCap,
                d_cmp_vis_gids.ptr<int32_t>(), d_cmp_radii.ptr<int32_t>(),
                d_cmp_means2d.ptr<float>(), d_cmp_depths.ptr<float>(), d_cmp_conics.ptr<float>(),
                cfg.calc_comp ? d_cmp_comp.ptr<float>() : nullptr,
                cfg.calc_comp ? d_cmp_dil.ptr<float>() : nullptr,
                reinterpret_cast<gsplat_lfs::VisibleSplat*>(d_cmp_vs.data_ptr()),
                reinterpret_cast<uint32_t*>(d_cmp_nnz.data_ptr()),
                nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            uint32_t overflow_nnz = 0;
            ASSERT_EQ(cudaMemcpy(&overflow_nnz, d_cmp_nnz.data_ptr(), sizeof(uint32_t), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_EQ(overflow_nnz, ref_nnz) << cfg.name;
            check_canary_i(d_cmp_vis_gids, kSmallCap, kBufCap, "vis_gids_overflow");
            check_canary_i(d_cmp_radii, kSmallCap * 2u, kBufCap * 2u, "radii_overflow");
            check_canary_f(d_cmp_means2d, kSmallCap * 2u, kBufCap * 2u, "means2d_overflow");
            check_canary_f(d_cmp_depths, kSmallCap, kBufCap, "depths_overflow");
            check_canary_f(d_cmp_conics, kSmallCap * 3u, kBufCap * 3u, "conics_overflow");
            check_canary_f(d_cmp_comp, cfg.calc_comp ? kSmallCap : 0u, kBufCap, "comp_overflow");
            check_canary_f(d_cmp_dil, cfg.calc_comp ? kSmallCap : 0u, kBufCap, "dil_overflow");
            check_canary_bytes(d_cmp_vs, static_cast<size_t>(kSmallCap) * sizeof(gsplat_lfs::VisibleSplat),
                               static_cast<size_t>(kBufCap) * sizeof(gsplat_lfs::VisibleSplat), "visible_splats_overflow");

            // Full rerun at max_vis_cap = kN
            fill_canary_i(d_cmp_vis_gids, kBufCap);
            fill_canary_i(d_cmp_radii, kBufCap * 2u);
            fill_canary_f(d_cmp_means2d, kBufCap * 2u);
            fill_canary_f(d_cmp_depths, kBufCap);
            fill_canary_f(d_cmp_conics, kBufCap * 3u);
            fill_canary_f(d_cmp_comp, kBufCap);
            fill_canary_f(d_cmp_dil, kBufCap);
            fill_canary_bytes(d_cmp_vs, static_cast<size_t>(kBufCap) * sizeof(gsplat_lfs::VisibleSplat));
            d_cmp_nnz.zero_();

            gsplat_lfs::projection_ut_3dgs_compact(
                d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(), d_opacities.ptr<float>(),
                d_vm0.ptr<float>(), vm1_ptr, d_K.ptr<float>(),
                kN, kW, kH, kEps2d, kNear, kFar, kRadiusClip, cfg.calc_comp,
                cfg.cam, ut, cfg.rs, cfg.rad_ptr, nullptr, nullptr,
                kN,
                d_cmp_vis_gids.ptr<int32_t>(), d_cmp_radii.ptr<int32_t>(),
                d_cmp_means2d.ptr<float>(), d_cmp_depths.ptr<float>(), d_cmp_conics.ptr<float>(),
                cfg.calc_comp ? d_cmp_comp.ptr<float>() : nullptr,
                cfg.calc_comp ? d_cmp_dil.ptr<float>() : nullptr,
                reinterpret_cast<gsplat_lfs::VisibleSplat*>(d_cmp_vs.data_ptr()),
                reinterpret_cast<uint32_t*>(d_cmp_nnz.data_ptr()),
                nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            verify_against_ref(cfg, ref_nnz);
            check_canary_i(d_cmp_vis_gids, ref_nnz, kBufCap, "vis_gids_tail");
            check_canary_bytes(d_cmp_vs, static_cast<size_t>(ref_nnz) * sizeof(gsplat_lfs::VisibleSplat),
                               static_cast<size_t>(kBufCap) * sizeof(gsplat_lfs::VisibleSplat), "visible_splats_tail");
        }

        // Empty input (N == 0)
        const uint32_t init_nonzero = 7u;
        ASSERT_EQ(cudaMemcpy(d_cmp_nnz.data_ptr(), &init_nonzero, sizeof(uint32_t), cudaMemcpyHostToDevice), cudaSuccess);
        gsplat_lfs::projection_ut_3dgs_compact(
            d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(), d_opacities.ptr<float>(),
            d_vm0.ptr<float>(), nullptr, d_K.ptr<float>(),
            0u, kW, kH, kEps2d, kNear, kFar, kRadiusClip, false,
            ::CameraModelType::PINHOLE, ut, ::ShutterType::GLOBAL, nullptr, nullptr, nullptr,
            0u, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            reinterpret_cast<uint32_t*>(d_cmp_nnz.data_ptr()), nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        uint32_t empty_nnz = 999u;
        ASSERT_EQ(cudaMemcpy(&empty_nnz, d_cmp_nnz.data_ptr(), sizeof(uint32_t), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(empty_nnz, 0u);

        // All-culled input (nnz == 0): near_plane > far_plane-free check via far_plane = 0.01f with splats behind camera
        std::vector<float> h_behind(kSmallCap * 3u, 0.0f);
        for (uint32_t i = 0; i < kSmallCap; ++i) {
            h_behind[i * 3u + 2u] = -50.0f;
        }
        const Tensor d_behind = Tensor::from_vector(h_behind, {kSmallCap, 3}, Device::CUDA);
        fill_canary_i(d_cmp_vis_gids, kSmallCap);
        fill_canary_bytes(d_cmp_vs, static_cast<size_t>(kSmallCap) * sizeof(gsplat_lfs::VisibleSplat));
        ASSERT_EQ(cudaMemcpy(d_cmp_nnz.data_ptr(), &init_nonzero, sizeof(uint32_t), cudaMemcpyHostToDevice), cudaSuccess);
        gsplat_lfs::projection_ut_3dgs_compact(
            d_behind.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(), d_opacities.ptr<float>(),
            d_vm0.ptr<float>(), nullptr, d_K.ptr<float>(),
            kSmallCap, kW, kH, kEps2d, kNear, kFar, kRadiusClip, false,
            ::CameraModelType::PINHOLE, ut, ::ShutterType::GLOBAL, nullptr, nullptr, nullptr,
            kSmallCap,
            d_cmp_vis_gids.ptr<int32_t>(), d_cmp_radii.ptr<int32_t>(),
            d_cmp_means2d.ptr<float>(), d_cmp_depths.ptr<float>(), d_cmp_conics.ptr<float>(),
            nullptr, nullptr,
            reinterpret_cast<gsplat_lfs::VisibleSplat*>(d_cmp_vs.data_ptr()),
            reinterpret_cast<uint32_t*>(d_cmp_nnz.data_ptr()),
            nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        uint32_t all_culled_nnz = 999u;
        ASSERT_EQ(cudaMemcpy(&all_culled_nnz, d_cmp_nnz.data_ptr(), sizeof(uint32_t), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(all_culled_nnz, 0u);
        check_canary_i(d_cmp_vis_gids, 0u, kSmallCap, "vis_gids_all_culled");
        check_canary_bytes(d_cmp_vs, 0u, static_cast<size_t>(kSmallCap) * sizeof(gsplat_lfs::VisibleSplat),
                           "visible_splats_all_culled");
    }

    TEST(Phase1PerfTest, VisibleSplatAoSFwdBwdAndCompactVjpScatterParity) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;

        constexpr uint32_t kN = 256;
        constexpr uint32_t kW = 128;
        constexpr uint32_t kH = 128;
        constexpr uint32_t kTileSize = 16;
        constexpr uint32_t kTileW = kW / kTileSize;
        constexpr uint32_t kTileH = kH / kTileSize;
        constexpr float kEps2d = 0.3f;
        constexpr float kNear = 0.05f;
        constexpr float kFar = 100.0f;
        constexpr float kRadiusClip = 0.0f;

        std::mt19937 rng(20260808u);
        std::uniform_real_distribution<float> u_xy(-2.0f, 2.0f);
        std::uniform_real_distribution<float> u_z(2.5f, 8.0f);
        std::uniform_real_distribution<float> u_q(-1.0f, 1.0f);
        std::uniform_real_distribution<float> u_log_s(-2.3f, -1.2f);
        std::uniform_real_distribution<float> u_opac(-1.2f, 1.6f);
        std::uniform_real_distribution<float> u_col(0.1f, 0.9f);

        std::vector<float> h_means(kN * 3u), h_quats(kN * 4u), h_scales(kN * 3u), h_opacities(kN);
        for (uint32_t i = 0; i < kN; ++i) {
            h_means[i * 3u + 0u] = u_xy(rng);
            h_means[i * 3u + 1u] = u_xy(rng);
            h_means[i * 3u + 2u] = u_z(rng);
            h_quats[i * 4u + 0u] = 0.5f + std::fabs(u_q(rng));
            h_quats[i * 4u + 1u] = u_q(rng);
            h_quats[i * 4u + 2u] = u_q(rng);
            h_quats[i * 4u + 3u] = u_q(rng);
            h_scales[i * 3u + 0u] = u_log_s(rng);
            h_scales[i * 3u + 1u] = u_log_s(rng);
            h_scales[i * 3u + 2u] = u_log_s(rng);
            h_opacities[i] = u_opac(rng);
        }

        auto make_viewmat = [](const float yaw, const float pitch, const float tx, const float ty, const float tz) {
            const float cy = std::cos(yaw), sy = std::sin(yaw);
            const float cp = std::cos(pitch), sp = std::sin(pitch);
            return std::vector<float>{
                cy, 0.0f, sy, tx,
                sp * sy, cp, -sp * cy, ty,
                -cp * sy, sp, cp * cy, tz,
                0.0f, 0.0f, 0.0f, 1.0f,
            };
        };
        const std::vector<float> h_vm0 = make_viewmat(0.08f, -0.05f, 0.2f, -0.15f, 0.3f);
        const std::vector<float> h_vm1 = make_viewmat(0.11f, -0.03f, 0.25f, -0.12f, 0.34f);
        const std::vector<float> h_K{
            120.0f, 0.0f, 64.0f,
            0.0f, 120.0f, 64.0f,
            0.0f, 0.0f, 1.0f,
        };
        const std::vector<float> h_fisheye_rad{-0.03f, 0.008f, -0.001f, 0.0002f};
        const std::vector<float> h_pinhole_rad{-0.06f, 0.02f, 0.0f, 0.0f, 0.0f, 0.0f};

        const Tensor d_means = Tensor::from_vector(h_means, {kN, 3}, Device::CUDA);
        const Tensor d_quats = Tensor::from_vector(h_quats, {kN, 4}, Device::CUDA);
        const Tensor d_scales = Tensor::from_vector(h_scales, {kN, 3}, Device::CUDA);
        const Tensor d_opacities = Tensor::from_vector(h_opacities, {kN}, Device::CUDA);
        const Tensor d_vm0 = Tensor::from_vector(h_vm0, {4, 4}, Device::CUDA);
        const Tensor d_vm1 = Tensor::from_vector(h_vm1, {4, 4}, Device::CUDA);
        const Tensor d_K = Tensor::from_vector(h_K, {3, 3}, Device::CUDA);
        const Tensor d_fisheye_rad = Tensor::from_vector(h_fisheye_rad, {4}, Device::CUDA);
        const Tensor d_pinhole_rad = Tensor::from_vector(h_pinhole_rad, {6}, Device::CUDA);
        UnscentedTransformParameters ut{};

        struct TestCase {
            const char* name;
            ::CameraModelType cam;
            ::ShutterType rs;
            bool use_vm1;
            const float* rad_ptr;
            bool cache_rays;
            uint32_t cdim;
            bool calc_comp;
        };
        const std::vector<TestCase> cases{
            {"Pinhole_Global_C4_NoMip", ::CameraModelType::PINHOLE, ::ShutterType::GLOBAL, false, nullptr, false, 4u, false},
            {"Pinhole_Global_C4_Mip", ::CameraModelType::PINHOLE, ::ShutterType::GLOBAL, false, nullptr, false, 4u, true},
            {"Pinhole_Global_C8Extra_NoMip", ::CameraModelType::PINHOLE, ::ShutterType::GLOBAL, false, nullptr, false, 8u, false},
            {"Pinhole_Global_C8Extra_Mip", ::CameraModelType::PINHOLE, ::ShutterType::GLOBAL, false, nullptr, false, 8u, true},
            {"Fisheye_RS_C4_NoMip", ::CameraModelType::FISHEYE, ::ShutterType::ROLLING_TOP_TO_BOTTOM, true, d_fisheye_rad.ptr<float>(), true, 4u, false},
            {"Fisheye_RS_C4_Mip", ::CameraModelType::FISHEYE, ::ShutterType::ROLLING_TOP_TO_BOTTOM, true, d_fisheye_rad.ptr<float>(), true, 4u, true},
            {"Fisheye_RS_C8Extra_NoMip", ::CameraModelType::FISHEYE, ::ShutterType::ROLLING_TOP_TO_BOTTOM, true, d_fisheye_rad.ptr<float>(), true, 8u, false},
            {"Fisheye_RS_C8Extra_Mip", ::CameraModelType::FISHEYE, ::ShutterType::ROLLING_TOP_TO_BOTTOM, true, d_fisheye_rad.ptr<float>(), true, 8u, true},
            {"DistortedPinhole_Global_C4_Mip", ::CameraModelType::PINHOLE, ::ShutterType::GLOBAL, false, d_pinhole_rad.ptr<float>(), false, 4u, true},
            {"DistortedPinhole_Global_C8Extra_Mip", ::CameraModelType::PINHOLE, ::ShutterType::GLOBAL, false, d_pinhole_rad.ptr<float>(), false, 8u, true},
        };

        for (const auto& tc : cases) {
            const float* const vm1_ptr = tc.use_vm1 ? d_vm1.ptr<float>() : nullptr;
            Tensor d_vis_gids = Tensor::zeros({kN}, Device::CUDA, DataType::Int32);
            Tensor d_radii = Tensor::zeros({kN, 2}, Device::CUDA, DataType::Int32);
            Tensor d_means2d = Tensor::zeros({kN, 2}, Device::CUDA, DataType::Float32);
            Tensor d_depths = Tensor::zeros({kN}, Device::CUDA, DataType::Float32);
            Tensor d_conics = Tensor::zeros({kN, 3}, Device::CUDA, DataType::Float32);
            Tensor d_comp = Tensor::zeros({kN}, Device::CUDA, DataType::Float32);
            Tensor d_dil = Tensor::zeros({kN}, Device::CUDA, DataType::Float32);
            Tensor d_vs = Tensor::empty({static_cast<size_t>(kN) * sizeof(gsplat_lfs::VisibleSplat)},
                                        Device::CUDA, DataType::UInt8);
            Tensor d_nnz = Tensor::zeros({1}, Device::CUDA, DataType::Int32);

            gsplat_lfs::projection_ut_3dgs_compact(
                d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(), d_opacities.ptr<float>(),
                d_vm0.ptr<float>(), vm1_ptr, d_K.ptr<float>(),
                kN, kW, kH, kEps2d, kNear, kFar, kRadiusClip, tc.calc_comp,
                tc.cam, ut, tc.rs, tc.rad_ptr, nullptr, nullptr,
                kN,
                d_vis_gids.ptr<int32_t>(), d_radii.ptr<int32_t>(), d_means2d.ptr<float>(),
                d_depths.ptr<float>(), d_conics.ptr<float>(),
                tc.calc_comp ? d_comp.ptr<float>() : nullptr,
                tc.calc_comp ? d_dil.ptr<float>() : nullptr,
                reinterpret_cast<gsplat_lfs::VisibleSplat*>(d_vs.data_ptr()),
                reinterpret_cast<uint32_t*>(d_nnz.data_ptr()),
                nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            uint32_t nnz = 0;
            ASSERT_EQ(cudaMemcpy(&nnz, d_nnz.data_ptr(), sizeof(uint32_t), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_GT(nnz, 32u) << tc.name;

            Tensor d_tpg = Tensor::zeros({nnz}, Device::CUDA, DataType::Int32);
            Tensor d_offsets = Tensor::zeros({kTileW * kTileH + 1u}, Device::CUDA, DataType::Int32);
            const auto isect = gsplat_lfs::intersect_tile(
                d_means2d.ptr<float>(), d_radii.ptr<int32_t>(), d_depths.ptr<float>(),
                nullptr, nullptr, 1u, nnz, kTileSize, kTileW, kTileH, true,
                d_tpg.ptr<int32_t>(), nullptr, d_offsets.ptr<int32_t>(), {}, d_conics.ptr<float>(), nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            ASSERT_GT(isect.n_sort, 0) << tc.name;

            // Index colors by gid (not atomicAdd vid order) so every repeat tests the exact same scene.
            const uint32_t cstride = gsplat_lfs::splat_color_stride_for_channels(tc.cdim);
            std::vector<float> h_colors_by_gid(static_cast<size_t>(kN) * cstride);
            for (size_t i = 0; i < h_colors_by_gid.size(); ++i) {
                h_colors_by_gid[i] = u_col(rng);
            }
            const auto h_vis_gids = d_vis_gids.cpu().to_vector_int();
            std::vector<float> h_colors(static_cast<size_t>(nnz) * cstride);
            for (uint32_t v = 0; v < nnz; ++v) {
                const uint32_t g = static_cast<uint32_t>(h_vis_gids[v]);
                for (uint32_t c = 0; c < cstride; ++c) {
                    h_colors[static_cast<size_t>(v) * cstride + c] =
                        h_colors_by_gid[static_cast<size_t>(g) * cstride + c];
                }
            }
            const Tensor d_colors = Tensor::from_vector(h_colors, {nnz, cstride}, Device::CUDA);

            Tensor d_unit_rays;
            if (tc.cache_rays) {
                d_unit_rays = Tensor::empty({kH, kW, 3u}, Device::CUDA, DataType::Float32);
                gsplat_lfs::geometry_camera_rays(
                    d_unit_rays.ptr<float>(), kW, kH, d_K.ptr<float>(),
                    tc.cam, tc.rad_ptr, nullptr, nullptr, nullptr);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            }

            gsplat_lfs::ScreenFootprint fp{};
            fp.means2d = d_means2d.ptr<float>();
            fp.conics = d_conics.ptr<float>();
            fp.radii = d_radii.ptr<int32_t>();
            fp.tile_keys = (!isect.isect_keys32 && isect.sub_tile_masks) ? isect.isect_ids : nullptr;
            fp.tile_keys32 = (isect.isect_keys32 && isect.sub_tile_masks) ? isect.isect_keys32 : nullptr;
            fp.unit_rays = tc.cache_rays ? d_unit_rays.ptr<float>() : nullptr;
            fp.tile_order = isect.tile_order;

            auto run_fwd = [&](const gsplat_lfs::VisibleSplat* vs_ptr,
                               Tensor& out_r, Tensor& out_a, Tensor& out_lid,
                               Tensor& out_md, Tensor& out_mid, Tensor& out_mdel) {
                out_r = Tensor::zeros({tc.cdim, kH, kW}, Device::CUDA);
                out_a = Tensor::zeros({kH, kW}, Device::CUDA);
                out_lid = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Int32);
                out_md = Tensor::zeros({kH, kW}, Device::CUDA);
                out_mid = Tensor::full({kH, kW}, -1.0f, Device::CUDA).to(DataType::Int32);
                out_mdel = Tensor::zeros({kH, kW}, Device::CUDA);
                gsplat_lfs::rasterize_to_pixels_from_world_3dgs_fwd(
                    d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(),
                    d_colors.ptr<float>(), d_opacities.ptr<float>(),
                    nullptr, nullptr, nullptr,
                    tc.calc_comp ? d_comp.ptr<float>() : nullptr,
                    tc.calc_comp ? d_dil.ptr<float>() : nullptr,
                    1u, kN, static_cast<uint32_t>(isect.n_sort), tc.cdim, kW, kH, kTileSize,
                    d_vm0.ptr<float>(), vm1_ptr, d_K.ptr<float>(),
                    tc.cam, ut, tc.rs, tc.rad_ptr, nullptr, nullptr,
                    d_offsets.ptr<int32_t>(), isect.flatten_ids,
                    out_r.ptr<float>(), out_a.ptr<float>(), out_lid.ptr<int32_t>(),
                    nullptr, {}, out_md.ptr<float>(), fp, out_mid.ptr<int32_t>(), out_mdel.ptr<float>(),
                    d_vis_gids.ptr<int32_t>(), 0.0f, vs_ptr);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            };

            Tensor r_ref, a_ref, lid_ref, md_ref, mid_ref, mdel_ref;
            Tensor r_vs, a_vs, lid_vs, md_vs, mid_vs, mdel_vs;
            run_fwd(nullptr, r_ref, a_ref, lid_ref, md_ref, mid_ref, mdel_ref);
            run_fwd(reinterpret_cast<const gsplat_lfs::VisibleSplat*>(d_vs.data_ptr()),
                    r_vs, a_vs, lid_vs, md_vs, mid_vs, mdel_vs);

            const auto r0 = r_ref.cpu().to_vector(), r1 = r_vs.cpu().to_vector();
            const auto a0 = a_ref.cpu().to_vector(), a1 = a_vs.cpu().to_vector();
            const auto l0 = lid_ref.cpu().to_vector_int(), l1 = lid_vs.cpu().to_vector_int();
            const auto md0 = md_ref.cpu().to_vector(), md1 = md_vs.cpu().to_vector();
            const auto mi0 = mid_ref.cpu().to_vector_int(), mi1 = mid_vs.cpu().to_vector_int();
            const auto mdel0 = mdel_ref.cpu().to_vector(), mdel1 = mdel_vs.cpu().to_vector();
            for (size_t i = 0; i < r0.size(); ++i) {
                // Pure FP32 --use_fast_math: matches SplitKHeavyTileParityAndBackwardExactness tolerance.
                EXPECT_NEAR(r1[i], r0[i], 2e-5f * std::max(1.0f, std::fabs(r0[i])))
                    << tc.name << " render[" << i << "]";
            }
            for (size_t p = 0; p < kW * kH; ++p) {
                EXPECT_NEAR(a1[p], a0[p], 3e-6f) << tc.name << " alpha[" << p << "]";
                EXPECT_EQ(l1[p], l0[p]) << tc.name << " last_id[" << p << "]";
                // Near-opaque splats amplify 1-ULP alpha diffs by 1/(1-alpha) inside median interpolation.
                EXPECT_NEAR(md1[p], md0[p], 1e-4f * std::max(1.0f, std::fabs(md0[p])))
                    << tc.name << " median_depth[" << p << "]";
                EXPECT_EQ(mi1[p], mi0[p]) << tc.name << " median_id[" << p << "]";
                EXPECT_NEAR(mdel1[p], mdel0[p], 1e-5f * std::max(1.0f, std::fabs(mdel0[p])))
                    << tc.name << " median_delta[" << p << "]";
            }

            std::vector<float> h_vr(static_cast<size_t>(tc.cdim) * kH * kW);
            std::vector<float> h_va(static_cast<size_t>(kH) * kW);
            std::vector<float> h_vmed(static_cast<size_t>(kH) * kW, 0.1f);
            std::vector<float> h_fslim(static_cast<size_t>(kH) * kW, 4.0f);
            std::vector<float> h_fsw(static_cast<size_t>(kH) * kW, 0.05f);
            std::vector<float> h_vdvo(static_cast<size_t>(kH) * kW, 0.03f);
            std::uniform_real_distribution<float> u_grad(-0.2f, 0.2f);
            for (float& v : h_vr) v = u_grad(rng);
            for (float& v : h_va) v = u_grad(rng);
            const Tensor d_vr = Tensor::from_vector(h_vr, {tc.cdim, kH, kW}, Device::CUDA);
            const Tensor d_va = Tensor::from_vector(h_va, {kH, kW}, Device::CUDA);
            const Tensor d_vmed = Tensor::from_vector(h_vmed, {kH, kW}, Device::CUDA);
            const Tensor d_fslim = Tensor::from_vector(h_fslim, {kH, kW}, Device::CUDA);
            const Tensor d_fsw = Tensor::from_vector(h_fsw, {kH, kW}, Device::CUDA);
            const Tensor d_vdvo = Tensor::from_vector(h_vdvo, {kH, kW}, Device::CUDA);

            gsplat_lfs::ExtraDepthBwd ed{};
            if (tc.cdim == 8u) {
                ed.v_median_depth = d_vmed.ptr<float>();
                ed.median_ids = mid_ref.ptr<int32_t>();
                ed.median_deltas = mdel_ref.ptr<float>();
                ed.free_space_limit = d_fslim.ptr<float>();
                ed.free_space_weight = d_fsw.ptr<float>();
                ed.v_depth_value_only = d_vdvo.ptr<float>();
                ed.value_only_normal_grad = true;
                ed.value_only_median_alpha = true;
            }

            auto run_bwd = [&](const bool use_vs, const bool use_compact,
                               Tensor& vm, Tensor& vq, Tensor& vs, Tensor& vc, Tensor& vo) {
                vm = Tensor::zeros({kN, 3}, Device::CUDA);
                vq = Tensor::zeros({kN, 4}, Device::CUDA);
                vs = Tensor::zeros({kN, 3}, Device::CUDA);
                vc = Tensor::zeros({nnz, cstride}, Device::CUDA);
                vo = Tensor::zeros({kN}, Device::CUDA);
                Tensor d_vmt, d_vgro, d_vop;
                gsplat_lfs::CompactVjpGradBuf cvjp{};
                if (use_compact) {
                    d_vmt = Tensor::zeros({nnz, 9}, Device::CUDA);
                    d_vgro = Tensor::zeros({nnz, 3}, Device::CUDA);
                    d_vop = Tensor::zeros({nnz}, Device::CUDA);
                    cvjp.v_mt = d_vmt.ptr<float>();
                    cvjp.v_gro = d_vgro.ptr<float>();
                    cvjp.v_opac = d_vop.ptr<float>();
                    cvjp.nnz = nnz;
                }
                const gsplat_lfs::VisibleSplat* const vs_ptr =
                    use_vs ? reinterpret_cast<const gsplat_lfs::VisibleSplat*>(d_vs.data_ptr()) : nullptr;
                gsplat_lfs::rasterize_to_pixels_from_world_3dgs_bwd(
                    d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(),
                    d_colors.ptr<float>(), d_opacities.ptr<float>(),
                    nullptr, nullptr, nullptr,
                    tc.calc_comp ? d_comp.ptr<float>() : nullptr,
                    tc.calc_comp ? d_dil.ptr<float>() : nullptr,
                    1u, kN, static_cast<uint32_t>(isect.n_sort), tc.cdim, kW, kH, kTileSize,
                    d_vm0.ptr<float>(), vm1_ptr, d_K.ptr<float>(),
                    tc.cam, ut, tc.rs, tc.rad_ptr, nullptr, nullptr,
                    d_offsets.ptr<int32_t>(), isect.flatten_ids,
                    a_ref.ptr<float>(), lid_ref.ptr<int32_t>(),
                    d_vr.ptr<float>(), d_va.ptr<float>(),
                    vm.ptr<float>(), vq.ptr<float>(), vs.ptr<float>(), vc.ptr<float>(), vo.ptr<float>(),
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, {}, fp, {}, nullptr, {}, false, ed, d_vis_gids.ptr<int32_t>(),
                    vs_ptr, cvjp);
                if (use_compact) {
                    const bool gs_flag = (tc.rs == ::ShutterType::GLOBAL && !tc.use_vm1);
                    gsplat_lfs::launch_visible_splat_vjp_scatter_kernel(
                        vs_ptr,
                        d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(), d_opacities.ptr<float>(),
                        tc.calc_comp ? d_comp.ptr<float>() : nullptr,
                        tc.calc_comp ? d_dil.ptr<float>() : nullptr,
                        d_vis_gids.ptr<int32_t>(),
                        d_vm0.ptr<float>(), gs_flag, cvjp,
                        vm.ptr<float>(), vq.ptr<float>(), vs.ptr<float>(), vo.ptr<float>(), nullptr);
                }
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            };

            Tensor vm0, vq0, vs0, vc0, vo0;
            Tensor vm1, vq1, vs1, vc1, vo1;
            Tensor vm_vs, vq_vs, vs_vs, vc_vs, vo_vs;
            run_bwd(false, false, vm0, vq0, vs0, vc0, vo0);
            run_bwd(true, true, vm1, vq1, vs1, vc1, vo1);
            run_bwd(true, false, vm_vs, vq_vs, vs_vs, vc_vs, vo_vs);

            const auto h_vmeans0 = vm0.cpu().to_vector();
            auto check_vec = [&](const Tensor& t0, const Tensor& t1, const char* label,
                                 const uint32_t stride_per_splat, const float vm_cond_factor) {
                const auto h0 = t0.cpu().to_vector();
                const auto h1 = t1.cpu().to_vector();
                float max_abs = 0.0f;
                for (size_t i = 0; i < h0.size(); ++i) {
                    ASSERT_TRUE(std::isfinite(h1[i])) << tc.name << " " << label << "[" << i << "]";
                    max_abs = std::max(max_abs, std::fabs(h0[i]));
                    float cond = std::max(1.0f, std::fabs(h0[i]));
                    if (vm_cond_factor > 0.0f) {
                        const size_t g = i / stride_per_splat;
                        const float vmn = std::sqrt(
                            h_vmeans0[g * 3u + 0u] * h_vmeans0[g * 3u + 0u] +
                            h_vmeans0[g * 3u + 1u] * h_vmeans0[g * 3u + 1u] +
                            h_vmeans0[g * 3u + 2u] * h_vmeans0[g * 3u + 2u]);
                        cond = std::max(cond, vm_cond_factor * vmn);
                    }
                    EXPECT_NEAR(h1[i], h0[i], 1e-5f * cond) << tc.name << " " << label << "[" << i << "]";
                }
                EXPECT_GT(max_abs, 1e-4f) << tc.name << " " << label << " unexpectedly near-zero";
            };
            // VisibleSplat-only (no compact VJP regrouping) matches raw loads tightly.
            check_vec(vm0, vm_vs, "v_means_vs_only", 3u, 0.0f);
            check_vec(vq0, vq_vs, "v_quats_vs_only", 4u, 0.0f);
            check_vec(vs0, vs_vs, "v_scales_vs_only", 3u, 0.0f);
            check_vec(vc0, vc_vs, "v_colors_vs_only", cstride, 0.0f);
            check_vec(vo0, vo_vs, "v_opacities_vs_only", 1u, 0.0f);
            // VisibleSplat + compact_vjp defers outerProduct(v_gro_sum, cam_o - mu) until after
            // summing across sub-tiles; when ||v_means_g|| is large (~100), v_quats/v_scales conditioning
            // scales with ||v_means_g|| * ||cam_o - mu|| (well bounded by 0.5 * ||v_means_g|| here).
            check_vec(vm0, vm1, "v_means", 3u, 0.0f);
            check_vec(vq0, vq1, "v_quats", 4u, 0.5f);
            check_vec(vs0, vs1, "v_scales", 3u, 0.5f);
            check_vec(vc0, vc1, "v_colors", cstride, 0.0f);
            check_vec(vo0, vo1, "v_opacities", 1u, 0.0f);
        }

        // Dense path check: vis_gids == nullptr with compact_vjp.enabled() (nnz == kN).
        {
            constexpr uint32_t kCdim = 4u;
            constexpr uint32_t kCstride = gsplat_lfs::splat_color_stride_for_channels(kCdim);
            Tensor d_radii = Tensor::zeros({kN, 2}, Device::CUDA, DataType::Int32);
            Tensor d_means2d = Tensor::zeros({kN, 2}, Device::CUDA, DataType::Float32);
            Tensor d_depths = Tensor::zeros({kN}, Device::CUDA, DataType::Float32);
            Tensor d_conics = Tensor::zeros({kN, 3}, Device::CUDA, DataType::Float32);
            gsplat_lfs::projection_ut_3dgs_fused(
                d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(), d_opacities.ptr<float>(),
                d_vm0.ptr<float>(), nullptr, d_K.ptr<float>(),
                kN, 1u, kW, kH, kEps2d, kNear, kFar, kRadiusClip, false,
                ::CameraModelType::PINHOLE, ut, ::ShutterType::GLOBAL,
                nullptr, nullptr, nullptr,
                d_radii.ptr<int32_t>(), d_means2d.ptr<float>(), d_depths.ptr<float>(),
                d_conics.ptr<float>(), nullptr, nullptr, nullptr, kN, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            Tensor d_tpg = Tensor::zeros({kN}, Device::CUDA, DataType::Int32);
            Tensor d_offsets = Tensor::zeros({kTileW * kTileH + 1u}, Device::CUDA, DataType::Int32);
            const auto isect = gsplat_lfs::intersect_tile(
                d_means2d.ptr<float>(), d_radii.ptr<int32_t>(), d_depths.ptr<float>(),
                nullptr, nullptr, 1u, kN, kTileSize, kTileW, kTileH, true,
                d_tpg.ptr<int32_t>(), nullptr, d_offsets.ptr<int32_t>(), {}, d_conics.ptr<float>(), nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            ASSERT_GT(isect.n_sort, 0);

            std::vector<float> h_c(static_cast<size_t>(kN) * kCstride, 0.5f);
            const Tensor d_c = Tensor::from_vector(h_c, {kN, kCstride}, Device::CUDA);
            Tensor d_r = Tensor::zeros({kCdim, kH, kW}, Device::CUDA);
            Tensor d_a = Tensor::zeros({kH, kW}, Device::CUDA);
            Tensor d_lid = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Int32);
            gsplat_lfs::ScreenFootprint fp{};
            fp.means2d = d_means2d.ptr<float>();
            fp.conics = d_conics.ptr<float>();
            fp.radii = d_radii.ptr<int32_t>();
            fp.tile_keys = (!isect.isect_keys32 && isect.sub_tile_masks) ? isect.isect_ids : nullptr;
            fp.tile_keys32 = (isect.isect_keys32 && isect.sub_tile_masks) ? isect.isect_keys32 : nullptr;
            fp.tile_order = isect.tile_order;
            gsplat_lfs::rasterize_to_pixels_from_world_3dgs_fwd(
                d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(),
                d_c.ptr<float>(), d_opacities.ptr<float>(),
                nullptr, nullptr, nullptr, nullptr, nullptr,
                1u, kN, static_cast<uint32_t>(isect.n_sort), kCdim, kW, kH, kTileSize,
                d_vm0.ptr<float>(), nullptr, d_K.ptr<float>(),
                ::CameraModelType::PINHOLE, ut, ::ShutterType::GLOBAL,
                nullptr, nullptr, nullptr,
                d_offsets.ptr<int32_t>(), isect.flatten_ids,
                d_r.ptr<float>(), d_a.ptr<float>(), d_lid.ptr<int32_t>(),
                nullptr, {}, nullptr, fp);
            const Tensor d_vr = Tensor::full({kCdim, kH, kW}, 0.05f, Device::CUDA);
            const Tensor d_va = Tensor::full({kH, kW}, 0.02f, Device::CUDA);

            Tensor vm0 = Tensor::zeros({kN, 3}, Device::CUDA), vq0 = Tensor::zeros({kN, 4}, Device::CUDA);
            Tensor vs0 = Tensor::zeros({kN, 3}, Device::CUDA), vc0 = Tensor::zeros({kN, kCstride}, Device::CUDA);
            Tensor vo0 = Tensor::zeros({kN}, Device::CUDA);
            Tensor vm1 = Tensor::zeros({kN, 3}, Device::CUDA), vq1 = Tensor::zeros({kN, 4}, Device::CUDA);
            Tensor vs1 = Tensor::zeros({kN, 3}, Device::CUDA), vc1 = Tensor::zeros({kN, kCstride}, Device::CUDA);
            Tensor vo1 = Tensor::zeros({kN}, Device::CUDA);
            Tensor d_vmt = Tensor::zeros({kN, 9}, Device::CUDA);
            Tensor d_vgro = Tensor::zeros({kN, 3}, Device::CUDA);
            Tensor d_vop = Tensor::zeros({kN}, Device::CUDA);
            gsplat_lfs::CompactVjpGradBuf cvjp{d_vmt.ptr<float>(), d_vgro.ptr<float>(), d_vop.ptr<float>(), kN};

            gsplat_lfs::rasterize_to_pixels_from_world_3dgs_bwd(
                d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(),
                d_c.ptr<float>(), d_opacities.ptr<float>(),
                nullptr, nullptr, nullptr, nullptr, nullptr,
                1u, kN, static_cast<uint32_t>(isect.n_sort), kCdim, kW, kH, kTileSize,
                d_vm0.ptr<float>(), nullptr, d_K.ptr<float>(),
                ::CameraModelType::PINHOLE, ut, ::ShutterType::GLOBAL,
                nullptr, nullptr, nullptr,
                d_offsets.ptr<int32_t>(), isect.flatten_ids,
                d_a.ptr<float>(), d_lid.ptr<int32_t>(),
                d_vr.ptr<float>(), d_va.ptr<float>(),
                vm0.ptr<float>(), vq0.ptr<float>(), vs0.ptr<float>(), vc0.ptr<float>(), vo0.ptr<float>(),
                nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, {}, fp);
            gsplat_lfs::rasterize_to_pixels_from_world_3dgs_bwd(
                d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(),
                d_c.ptr<float>(), d_opacities.ptr<float>(),
                nullptr, nullptr, nullptr, nullptr, nullptr,
                1u, kN, static_cast<uint32_t>(isect.n_sort), kCdim, kW, kH, kTileSize,
                d_vm0.ptr<float>(), nullptr, d_K.ptr<float>(),
                ::CameraModelType::PINHOLE, ut, ::ShutterType::GLOBAL,
                nullptr, nullptr, nullptr,
                d_offsets.ptr<int32_t>(), isect.flatten_ids,
                d_a.ptr<float>(), d_lid.ptr<int32_t>(),
                d_vr.ptr<float>(), d_va.ptr<float>(),
                vm1.ptr<float>(), vq1.ptr<float>(), vs1.ptr<float>(), vc1.ptr<float>(), vo1.ptr<float>(),
                nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, {}, fp, {}, nullptr, {}, false, {}, nullptr, nullptr, cvjp);
            gsplat_lfs::launch_visible_splat_vjp_scatter_kernel(
                nullptr, d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(), d_opacities.ptr<float>(),
                nullptr, nullptr, nullptr, d_vm0.ptr<float>(), true, cvjp,
                vm1.ptr<float>(), vq1.ptr<float>(), vs1.ptr<float>(), vo1.ptr<float>(), nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            const auto hm0 = vm0.cpu().to_vector(), hm1 = vm1.cpu().to_vector();
            const auto hq0 = vq0.cpu().to_vector(), hq1 = vq1.cpu().to_vector();
            const auto hs0 = vs0.cpu().to_vector(), hs1 = vs1.cpu().to_vector();
            const auto ho0 = vo0.cpu().to_vector(), ho1 = vo1.cpu().to_vector();
            float max_hm = 0.0f;
            for (size_t i = 0; i < hm0.size(); ++i) {
                max_hm = std::max(max_hm, std::fabs(hm0[i]));
                EXPECT_NEAR(hm1[i], hm0[i], 1e-5f * std::max(1.0f, std::fabs(hm0[i])));
            }
            EXPECT_GT(max_hm, 1e-4f);
            auto cond_vm = [&](const size_t g, const float ref_val) {
                const float vmn = std::sqrt(
                    hm0[g * 3u + 0u] * hm0[g * 3u + 0u] +
                    hm0[g * 3u + 1u] * hm0[g * 3u + 1u] +
                    hm0[g * 3u + 2u] * hm0[g * 3u + 2u]);
                return std::max({1.0f, std::fabs(ref_val), 0.5f * vmn});
            };
            for (size_t i = 0; i < hq0.size(); ++i) EXPECT_NEAR(hq1[i], hq0[i], 1e-5f * cond_vm(i / 4u, hq0[i]));
            for (size_t i = 0; i < hs0.size(); ++i) EXPECT_NEAR(hs1[i], hs0[i], 1e-5f * cond_vm(i / 3u, hs0[i]));
            for (size_t i = 0; i < ho0.size(); ++i) EXPECT_NEAR(ho1[i], ho0[i], 1e-5f * std::max(1.0f, std::fabs(ho0[i])));
        }
    }

    TEST(Phase1PerfTest, RollingShutterLinearizedAndCurvatureGuardFallback) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;

        constexpr uint32_t kN = 64;
        constexpr uint32_t kW = 64;
        constexpr uint32_t kH = 64;
        constexpr uint32_t kTileSize = 16;
        constexpr uint32_t kTileW = kW / kTileSize;
        constexpr uint32_t kTileH = kH / kTileSize;
        constexpr uint32_t kCDIM = 3;

        std::mt19937 rng(20260809u);
        std::uniform_real_distribution<float> u_x(-1.5f, 1.5f);
        std::uniform_real_distribution<float> u_y(-1.8f, -0.4f); // concentrated in top rows [0..16]
        std::uniform_real_distribution<float> u_z(3.0f, 6.0f);
        std::uniform_real_distribution<float> u_q(-0.8f, 0.8f);
        std::uniform_real_distribution<float> u_log_s(-1.6f, -0.9f);
        std::uniform_real_distribution<float> u_opac(-0.6f, 1.0f);
        std::uniform_real_distribution<float> u_col(0.15f, 0.85f);

        std::vector<float> h_means(kN * 3u), h_quats(kN * 4u), h_scales(kN * 3u), h_opacities(kN), h_colors(kN * kCDIM);
        for (uint32_t i = 0; i < kN; ++i) {
            h_means[i * 3u + 0u] = u_x(rng);
            h_means[i * 3u + 1u] = u_y(rng);
            h_means[i * 3u + 2u] = u_z(rng);
            h_quats[i * 4u + 0u] = 0.7f + std::fabs(u_q(rng));
            h_quats[i * 4u + 1u] = u_q(rng);
            h_quats[i * 4u + 2u] = u_q(rng);
            h_quats[i * 4u + 3u] = u_q(rng);
            h_scales[i * 3u + 0u] = u_log_s(rng);
            h_scales[i * 3u + 1u] = u_log_s(rng);
            h_scales[i * 3u + 2u] = u_log_s(rng);
            h_opacities[i] = u_opac(rng);
            for (uint32_t c = 0; c < kCDIM; ++c) {
                h_colors[i * kCDIM + c] = u_col(rng);
            }
        }

        auto make_viewmat = [](const float yaw, const float pitch, const float tx, const float ty, const float tz) {
            const float cy = std::cos(yaw), sy = std::sin(yaw);
            const float cp = std::cos(pitch), sp = std::sin(pitch);
            return std::vector<float>{
                cy, 0.0f, sy, tx,
                sp * sy, cp, -sp * cy, ty,
                -cp * sy, sp, cp * cy, tz,
                0.0f, 0.0f, 0.0f, 1.0f,
            };
        };
        auto max_row8_residual = [](const std::vector<float>& vm0, const std::vector<float>& vm1,
                                    const uint32_t row0, const uint32_t height) {
            auto to_qt = [](const std::vector<float>& vm) {
                // Row-major 3x3 -> unit quaternion via simple trace/axis extraction (matches glm::quat_cast)
                const double m00 = vm[0], m01 = vm[1], m02 = vm[2];
                const double m10 = vm[4], m11 = vm[5], m12 = vm[6];
                const double m20 = vm[8], m21 = vm[9], m22 = vm[10];
                const double tr = m00 + m11 + m22;
                std::array<double, 4> q{};
                if (tr > 0.0) {
                    const double s = std::sqrt(tr + 1.0) * 2.0;
                    q = {0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s};
                } else if (m00 > m11 && m00 > m22) {
                    const double s = std::sqrt(1.0 + m00 - m11 - m22) * 2.0;
                    q = {(m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s};
                } else if (m11 > m22) {
                    const double s = std::sqrt(1.0 + m11 - m00 - m22) * 2.0;
                    q = {(m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s};
                } else {
                    const double s = std::sqrt(1.0 + m22 - m00 - m11) * 2.0;
                    q = {(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s};
                }
                const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
                for (double& v : q) v /= n;
                std::array<double, 3> t{vm[3], vm[7], vm[11]};
                return std::pair{q, t};
            };
            const auto [q0, t0] = to_qt(vm0);
            auto [q1, t1] = to_qt(vm1);
            double dot = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3];
            if (dot < 0.0) {
                dot = -dot;
                for (double& v : q1) v = -v;
            }
            const double theta = std::acos(std::clamp(dot, -1.0, 1.0));
            const double sin_t = std::sin(theta);
            std::array<std::array<double, 3>, 8> org{};
            for (uint32_t u = 0; u < 8; ++u) {
                const double alpha = double(std::min(row0 + u, height - 1u)) / double(height - 1u);
                std::array<double, 4> q{};
                if (sin_t > 1e-6) {
                    const double w0 = std::sin((1.0 - alpha) * theta) / sin_t;
                    const double w1 = std::sin(alpha * theta) / sin_t;
                    for (int k = 0; k < 4; ++k) q[k] = w0 * q0[k] + w1 * q1[k];
                } else {
                    for (int k = 0; k < 4; ++k) q[k] = (1.0 - alpha) * q0[k] + alpha * q1[k];
                    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
                    for (double& v : q) v /= n;
                }
                const double w = q[0], x = q[1], y = q[2], z = q[3];
                const double t[3] = {
                    (1.0 - alpha) * t0[0] + alpha * t1[0],
                    (1.0 - alpha) * t0[1] + alpha * t1[1],
                    (1.0 - alpha) * t0[2] + alpha * t1[2],
                };
                // R^T * t where R is world->cam
                const double r00 = 1.0 - 2.0 * (y * y + z * z), r01 = 2.0 * (x * y - w * z), r02 = 2.0 * (x * z + w * y);
                const double r10 = 2.0 * (x * y + w * z), r11 = 1.0 - 2.0 * (x * x + z * z), r12 = 2.0 * (y * z - w * x);
                const double r20 = 2.0 * (x * z - w * y), r21 = 2.0 * (y * z + w * x), r22 = 1.0 - 2.0 * (x * x + y * y);
                org[u] = {
                    -(r00 * t[0] + r10 * t[1] + r20 * t[2]),
                    -(r01 * t[0] + r11 * t[1] + r21 * t[2]),
                    -(r02 * t[0] + r12 * t[1] + r22 * t[2]),
                };
            }
            double dmax = 0.0;
            for (int u = 1; u < 7; ++u) {
                const double f = double(u) / 7.0;
                double d2 = 0.0;
                for (int k = 0; k < 3; ++k) {
                    const double e = org[u][k] - (org[0][k] + f * (org[7][k] - org[0][k]));
                    d2 += e * e;
                }
                dmax = std::max(dmax, std::sqrt(d2));
            }
            return static_cast<float>(dmax);
        };

        const std::vector<float> h_K{
            64.0f, 0.0f, 32.0f,
            0.0f, 64.0f, 32.0f,
            0.0f, 0.0f, 1.0f,
        };
        const Tensor d_means = Tensor::from_vector(h_means, {kN, 3}, Device::CUDA);
        const Tensor d_quats = Tensor::from_vector(h_quats, {kN, 4}, Device::CUDA);
        const Tensor d_scales = Tensor::from_vector(h_scales, {kN, 3}, Device::CUDA);
        const Tensor d_opacities = Tensor::from_vector(h_opacities, {kN}, Device::CUDA);
        const Tensor d_colors = Tensor::from_vector(h_colors, {kN, kCDIM}, Device::CUDA);
        const Tensor d_K = Tensor::from_vector(h_K, {3, 3}, Device::CUDA);
        UnscentedTransformParameters ut{};

        std::vector<float> h_vr(static_cast<size_t>(kCDIM) * kH * kW);
        std::vector<float> h_va(static_cast<size_t>(kH) * kW);
        std::uniform_real_distribution<float> u_g(-0.3f, 0.3f);
        for (float& v : h_vr) v = u_g(rng);
        for (float& v : h_va) v = u_g(rng);
        const Tensor d_vr = Tensor::from_vector(h_vr, {kCDIM, kH, kW}, Device::CUDA);
        const Tensor d_va = Tensor::from_vector(h_va, {kH, kW}, Device::CUDA);

        struct RsCase {
            const char* name;
            std::vector<float> vm0;
            std::vector<float> vm1;
            bool expect_linear;
            float tol;
        };
        constexpr float kDeg170 = 170.0f * 3.14159265358979323846f / 180.0f;
        const std::vector<RsCase> cases{
            {"SmoothRS_Linearized", make_viewmat(0.0f, 0.0f, 0.0f, 0.0f, 1.0f),
             make_viewmat(0.008f, -0.004f, 0.04f, -0.02f, 1.02f), true, 1e-5f},
            // Per-splat sub-tile flush vs per-pixel atomicAdd order differs by up to ~7.5e-6 in FP32.
            {"Extreme170DegRS_Fallback", make_viewmat(0.0f, 0.0f, 0.0f, 0.0f, 2.0f),
             make_viewmat(kDeg170, 0.0f, 0.0f, 0.0f, 2.0f), false, 1e-5f},
        };

        for (const auto& rc : cases) {
            const float res0 = max_row8_residual(rc.vm0, rc.vm1, 0u, kH);
            if (rc.expect_linear) {
                EXPECT_LT(res0, 1e-5f) << rc.name;
                EXPECT_LT(res0, gsplat_lfs::kLinearRsMaxResidualM) << rc.name;
            } else {
                EXPECT_GT(res0, 5e-3f) << rc.name;
                EXPECT_GT(res0, gsplat_lfs::kLinearRsMaxResidualM) << rc.name;
            }

            const Tensor d_vm0 = Tensor::from_vector(rc.vm0, {4, 4}, Device::CUDA);
            const Tensor d_vm1 = Tensor::from_vector(rc.vm1, {4, 4}, Device::CUDA);
            // Put every splat in all tiles so both per-splat and per-pixel reference visit the exact same list.
            std::vector<int32_t> h_offsets(kTileW * kTileH + 1u, 0);
            std::vector<int32_t> h_flatten;
            for (uint32_t tile = 0; tile < kTileW * kTileH; ++tile) {
                h_offsets[tile] = static_cast<int32_t>(h_flatten.size());
                for (uint32_t i = 0; i < kN; ++i) {
                    h_flatten.push_back(static_cast<int32_t>(i));
                }
            }
            h_offsets.back() = static_cast<int32_t>(h_flatten.size());
            const Tensor d_offsets = Tensor::from_vector(h_offsets, {kTileW * kTileH + 1u}, Device::CUDA);
            const Tensor d_flatten = Tensor::from_vector(h_flatten, {h_flatten.size()}, Device::CUDA);
            const Tensor d_radii = Tensor::full({kN, 2}, static_cast<float>(kW), Device::CUDA).to(DataType::Int32);
            const Tensor d_means2d = Tensor::full({kN, 2}, 32.0f, Device::CUDA);
            Tensor d_conics = Tensor::zeros({kN, 3}, Device::CUDA);
            d_conics.slice(1, 0, 1).fill_(4096.0f);
            d_conics.slice(1, 2, 3).fill_(4096.0f);

            Tensor r_fwd = Tensor::zeros({kCDIM, kH, kW}, Device::CUDA);
            Tensor a_fwd = Tensor::zeros({kH, kW}, Device::CUDA);
            Tensor lid_fwd = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Int32);
            gsplat_lfs::rasterize_to_pixels_from_world_3dgs_fwd(
                d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(),
                d_colors.ptr<float>(), d_opacities.ptr<float>(),
                nullptr, nullptr, nullptr, nullptr, nullptr,
                1u, kN, static_cast<uint32_t>(h_flatten.size()), kCDIM, kW, kH, kTileSize,
                d_vm0.ptr<float>(), d_vm1.ptr<float>(), d_K.ptr<float>(),
                ::CameraModelType::PINHOLE, ut, ::ShutterType::ROLLING_TOP_TO_BOTTOM,
                nullptr, nullptr, nullptr,
                d_offsets.ptr<int32_t>(), d_flatten.ptr<int32_t>(),
                r_fwd.ptr<float>(), a_fwd.ptr<float>(), lid_fwd.ptr<int32_t>(), nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            auto run_bwd = [&](const gsplat_lfs::ScreenFootprint& fp,
                               Tensor& vm, Tensor& vq, Tensor& vs, Tensor& vc, Tensor& vo) {
                vm = Tensor::zeros({kN, 3}, Device::CUDA);
                vq = Tensor::zeros({kN, 4}, Device::CUDA);
                vs = Tensor::zeros({kN, 3}, Device::CUDA);
                vc = Tensor::zeros({kN, kCDIM}, Device::CUDA);
                vo = Tensor::zeros({kN}, Device::CUDA);
                gsplat_lfs::rasterize_to_pixels_from_world_3dgs_bwd(
                    d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(),
                    d_colors.ptr<float>(), d_opacities.ptr<float>(),
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    1u, kN, static_cast<uint32_t>(h_flatten.size()), kCDIM, kW, kH, kTileSize,
                    d_vm0.ptr<float>(), d_vm1.ptr<float>(), d_K.ptr<float>(),
                    ::CameraModelType::PINHOLE, ut, ::ShutterType::ROLLING_TOP_TO_BOTTOM,
                    nullptr, nullptr, nullptr,
                    d_offsets.ptr<int32_t>(), d_flatten.ptr<int32_t>(),
                    a_fwd.ptr<float>(), lid_fwd.ptr<int32_t>(),
                    d_vr.ptr<float>(), d_va.ptr<float>(),
                    vm.ptr<float>(), vq.ptr<float>(), vs.ptr<float>(), vc.ptr<float>(), vo.ptr<float>(),
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    nullptr, {}, fp);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            };

            gsplat_lfs::ScreenFootprint fp_splat{};
            fp_splat.means2d = d_means2d.ptr<float>();
            fp_splat.conics = d_conics.ptr<float>();
            fp_splat.radii = d_radii.ptr<int32_t>();

            Tensor vm_ref, vq_ref, vs_ref, vc_ref, vo_ref;
            Tensor vm_sp, vq_sp, vs_sp, vc_sp, vo_sp;
            run_bwd(gsplat_lfs::ScreenFootprint{}, vm_ref, vq_ref, vs_ref, vc_ref, vo_ref);
            run_bwd(fp_splat, vm_sp, vq_sp, vs_sp, vc_sp, vo_sp);

            auto check_vec = [&](const Tensor& t0, const Tensor& t1, const char* label) {
                const auto h0 = t0.cpu().to_vector();
                const auto h1 = t1.cpu().to_vector();
                float max_abs = 0.0f;
                for (size_t i = 0; i < h0.size(); ++i) {
                    max_abs = std::max(max_abs, std::fabs(h0[i]));
                    EXPECT_NEAR(h1[i], h0[i], rc.tol) << rc.name << " " << label << "[" << i << "]";
                }
                EXPECT_GT(max_abs, 1e-4f) << rc.name << " " << label << " unexpectedly near-zero";
            };
            check_vec(vm_ref, vm_sp, "v_means");
            check_vec(vq_ref, vq_sp, "v_quats");
            check_vec(vs_ref, vs_sp, "v_scales");
            check_vec(vc_ref, vc_sp, "v_colors");
            check_vec(vo_ref, vo_sp, "v_opacities");
        }
    }

    TEST(Phase1PerfTest, IntersectSingleBandGatherMatchesFullCount) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;

        constexpr uint32_t kN = 192;
        constexpr uint32_t kW = 64;
        constexpr uint32_t kH = 64;
        constexpr uint32_t kTileSize = 16;
        constexpr uint32_t kTileW = kW / kTileSize;
        constexpr uint32_t kTileH = kH / kTileSize;
        constexpr uint32_t kNTiles = kTileW * kTileH;

        std::mt19937 rng(20261219u);
        std::uniform_real_distribution<float> u_pos(0.0f, static_cast<float>(kW));
        std::uniform_real_distribution<float> u_depth(1.0f, 20.0f);
        std::uniform_int_distribution<int32_t> u_rad(2, 20);
        std::uniform_real_distribution<float> u_cov(0.5f, 40.0f);

        std::vector<float> h_means2d(kN * 2u);
        std::vector<int32_t> h_radii(kN * 2u);
        std::vector<float> h_depths(kN);
        std::vector<float> h_conics(kN * 3u);
        std::vector<uint32_t> h_sub_masks(kNTiles, 0xFu);
        h_sub_masks[0] = 0u;
        h_sub_masks[3] = 0x5u;

        for (uint32_t i = 0; i < kN; ++i) {
            h_means2d[i * 2u + 0u] = u_pos(rng);
            h_means2d[i * 2u + 1u] = u_pos(rng);
            if (i % 7u == 0u) {
                h_radii[i * 2u + 0u] = 0;
                h_radii[i * 2u + 1u] = 0;
            } else {
                h_radii[i * 2u + 0u] = u_rad(rng);
                h_radii[i * 2u + 1u] = u_rad(rng);
            }
            h_depths[i] = u_depth(rng);
            const float a = u_cov(rng);
            const float c = u_cov(rng);
            h_conics[i * 3u + 0u] = a;
            h_conics[i * 3u + 1u] = 0.1f * std::sqrt(a * c);
            h_conics[i * 3u + 2u] = c;
        }

        const Tensor d_means2d = Tensor::from_vector(h_means2d, {kN, 2}, Device::CUDA);
        const Tensor d_radii = Tensor::from_vector(h_radii, {kN, 2}, Device::CUDA);
        const Tensor d_depths = Tensor::from_vector(h_depths, {kN}, Device::CUDA);
        const Tensor d_conics = Tensor::from_vector(h_conics, {kN, 3}, Device::CUDA);
        Tensor d_sub_masks = Tensor::empty({kNTiles}, Device::CUDA, DataType::Int32);
        ASSERT_EQ(cudaMemcpy(d_sub_masks.data_ptr(), h_sub_masks.data(),
                             kNTiles * sizeof(uint32_t), cudaMemcpyHostToDevice),
                  cudaSuccess);

        // Direct kernel verification: launch_gather_band_counts_kernel vs full count pass.
        Tensor d_tpg_nat = Tensor::zeros({kN}, Device::CUDA, DataType::Int32);
        Tensor d_row_counts = Tensor::zeros({kTileH * 2u}, Device::CUDA, DataType::Int32);
        gsplat_lfs::launch_intersect_count_rows_kernel(
            d_means2d.ptr<float>(), d_radii.ptr<int32_t>(), nullptr,
            1u, kN, 0u, false, kTileSize, kTileW, kTileH,
            true, {}, d_conics.ptr<float>(),
            reinterpret_cast<const uint32_t*>(d_sub_masks.data_ptr()),
            reinterpret_cast<unsigned long long*>(d_row_counts.data_ptr()),
            d_tpg_nat.ptr<int32_t>(), nullptr);

        Tensor d_dk_a = Tensor::zeros({kN}, Device::CUDA, DataType::Int32);
        Tensor d_dk_b = Tensor::zeros({kN}, Device::CUDA, DataType::Int32);
        Tensor d_dv_a = Tensor::zeros({kN}, Device::CUDA, DataType::Int32);
        Tensor d_dv_b = Tensor::zeros({kN}, Device::CUDA, DataType::Int32);
        const int32_t* d_depth_order = gsplat_lfs::sort_by_depth(
            d_depths.ptr<float>(), kN,
            reinterpret_cast<uint32_t*>(d_dk_a.data_ptr()),
            reinterpret_cast<uint32_t*>(d_dk_b.data_ptr()),
            d_dv_a.ptr<int32_t>(), d_dv_b.ptr<int32_t>(),
            nullptr, d_radii.ptr<int32_t>());

        Tensor d_counts_ref = Tensor::zeros({kN}, Device::CUDA, DataType::Int32);
        Tensor d_counts_gather = Tensor::zeros({kN}, Device::CUDA, DataType::Int32);
        gsplat_lfs::launch_intersect_tile_kernel(
            d_means2d.ptr<float>(), d_radii.ptr<int32_t>(), d_depths.ptr<float>(),
            nullptr, nullptr, 1u, kN, 0u, false, kTileSize, kTileW, kTileH,
            nullptr, d_counts_ref.ptr<int32_t>(), nullptr, nullptr,
            nullptr, -1, {}, d_depth_order, d_conics.ptr<float>(),
            reinterpret_cast<const uint32_t*>(d_sub_masks.data_ptr()));
        gsplat_lfs::launch_gather_band_counts_kernel(
            d_tpg_nat.ptr<int32_t>(), d_depth_order,
            d_counts_gather.ptr<int32_t>(), kN, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(d_counts_gather.cpu().to_vector_int(), d_counts_ref.cpu().to_vector_int());

        // End-to-end intersect_tile comparison: arena single-band gather (allow_speculative=false)
        // vs TLS full count pass.
        Tensor d_tpg_tls = Tensor::zeros({kN}, Device::CUDA, DataType::Int32);
        Tensor d_off_tls = Tensor::zeros({kNTiles + 1u}, Device::CUDA, DataType::Int32);
        const auto tls_res = gsplat_lfs::intersect_tile(
            d_means2d.ptr<float>(), d_radii.ptr<int32_t>(), d_depths.ptr<float>(),
            nullptr, nullptr, 1u, kN, kTileSize, kTileW, kTileH,
            true, d_tpg_tls.ptr<int32_t>(), nullptr, d_off_tls.ptr<int32_t>(),
            {}, d_conics.ptr<float>(),
            reinterpret_cast<const uint32_t*>(d_sub_masks.data_ptr()));
        ASSERT_GT(tls_res.n_isects, 0);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<int32_t> tls_flatten(static_cast<size_t>(tls_res.n_isects));
        std::vector<uint32_t> tls_keys32(tls_res.isect_keys32 ? static_cast<size_t>(tls_res.n_isects) : 0u);
        std::vector<int64_t> tls_keys64(tls_res.isect_ids ? static_cast<size_t>(tls_res.n_isects) : 0u);
        std::vector<int32_t> tls_order(tls_res.tile_order ? kNTiles : 0u);
        ASSERT_EQ(cudaMemcpy(tls_flatten.data(), tls_res.flatten_ids,
                             tls_flatten.size() * sizeof(int32_t), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        if (tls_res.isect_keys32) {
            ASSERT_EQ(cudaMemcpy(tls_keys32.data(), tls_res.isect_keys32,
                                 tls_keys32.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost),
                      cudaSuccess);
        } else {
            ASSERT_EQ(cudaMemcpy(tls_keys64.data(), tls_res.isect_ids,
                                 tls_keys64.size() * sizeof(int64_t), cudaMemcpyDeviceToHost),
                      cudaSuccess);
        }
        if (tls_res.tile_order) {
            ASSERT_EQ(cudaMemcpy(tls_order.data(), tls_res.tile_order,
                                 tls_order.size() * sizeof(int32_t), cudaMemcpyDeviceToHost),
                      cudaSuccess);
        }

        constexpr size_t kArenaCap = size_t{16} << 20;
        Tensor arena_backing = Tensor::empty({kArenaCap}, Device::CUDA, DataType::UInt8);
        size_t cursor = 0;
        size_t retained = 0;
        auto align256 = [](const size_t n) { return (n + 255u) & ~size_t{255}; };
        gsplat_lfs::IntersectArenaHooks hooks{
            .allocate = [&](const size_t bytes) -> char* {
                if (bytes == 0)
                    return nullptr;
                const size_t aligned = align256(bytes);
                if (cursor + aligned > kArenaCap)
                    return nullptr;
                char* p = static_cast<char*>(arena_backing.data_ptr()) + cursor;
                cursor += aligned;
                return p;
            },
            .mark = [&]() { return cursor; },
            .rewind = [&](const size_t m) {
                EXPECT_GE(m, retained);
                EXPECT_LE(m, cursor);
                cursor = m;
            },
            .retain_current = [&]() { retained = cursor; },
            .reserve = [&](const size_t bytes) { EXPECT_LE(cursor + align256(bytes), kArenaCap); },
            .available_bytes = [&]() { return kArenaCap - cursor; },
            .retain_outputs = true,
        };

        Tensor d_tpg_arena = Tensor::zeros({kN}, Device::CUDA, DataType::Int32);
        Tensor d_off_arena = Tensor::zeros({kNTiles + 1u}, Device::CUDA, DataType::Int32);
        const auto arena_res = gsplat_lfs::intersect_tile(
            d_means2d.ptr<float>(), d_radii.ptr<int32_t>(), d_depths.ptr<float>(),
            nullptr, nullptr, 1u, kN, kTileSize, kTileW, kTileH,
            true, d_tpg_arena.ptr<int32_t>(), nullptr, d_off_arena.ptr<int32_t>(),
            {}, d_conics.ptr<float>(),
            reinterpret_cast<const uint32_t*>(d_sub_masks.data_ptr()),
            {}, &hooks, /*allow_speculative=*/false, /*spec_cap_override=*/0);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        ASSERT_EQ(arena_res.n_isects, tls_res.n_isects);
        ASSERT_EQ(arena_res.n_sort, tls_res.n_sort);
        ASSERT_EQ(arena_res.isect_keys32 != nullptr, tls_res.isect_keys32 != nullptr);
        ASSERT_EQ(arena_res.tile_order != nullptr, tls_res.tile_order != nullptr);
        EXPECT_EQ(d_off_arena.cpu().to_vector_int(), d_off_tls.cpu().to_vector_int());

        std::vector<int32_t> arena_flatten(static_cast<size_t>(arena_res.n_isects));
        ASSERT_EQ(cudaMemcpy(arena_flatten.data(), arena_res.flatten_ids,
                             arena_flatten.size() * sizeof(int32_t), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(arena_flatten, tls_flatten);
        if (arena_res.isect_keys32) {
            std::vector<uint32_t> arena_keys32(static_cast<size_t>(arena_res.n_isects));
            ASSERT_EQ(cudaMemcpy(arena_keys32.data(), arena_res.isect_keys32,
                                 arena_keys32.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost),
                      cudaSuccess);
            EXPECT_EQ(arena_keys32, tls_keys32);
        } else {
            std::vector<int64_t> arena_keys64(static_cast<size_t>(arena_res.n_isects));
            ASSERT_EQ(cudaMemcpy(arena_keys64.data(), arena_res.isect_ids,
                                 arena_keys64.size() * sizeof(int64_t), cudaMemcpyDeviceToHost),
                      cudaSuccess);
            EXPECT_EQ(arena_keys64, tls_keys64);
        }
        if (arena_res.tile_order) {
            std::vector<int32_t> arena_order(kNTiles);
            ASSERT_EQ(cudaMemcpy(arena_order.data(), arena_res.tile_order,
                                 arena_order.size() * sizeof(int32_t), cudaMemcpyDeviceToHost),
                      cudaSuccess);
            EXPECT_EQ(arena_order, tls_order);
        }
    }

    TEST(Phase1PerfTest, SpeculativeIntersectOverflowFallbackBeforeRetain) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        constexpr int kW = 64;
        constexpr int kH = 64;
        constexpr uint32_t kTileSize = 16;
        constexpr uint32_t kTileW = kW / kTileSize;
        constexpr uint32_t kTileH = kH / kTileSize;
        constexpr uint32_t kNTiles = kTileW * kTileH;
        constexpr uint32_t kN = 128;

        Camera cam(
            Tensor::eye(3, Device::CPU),
            Tensor::zeros({3}, Device::CPU),
            48.0f, 48.0f, 32.0f, 32.0f,
            Tensor{}, Tensor{},
            geosun::splat::core::CameraModelType::PINHOLE,
            "spec_isect_test.png",
            {}, {}, kW, kH, 0, 0);

        std::mt19937 rng(20261220u);
        std::uniform_real_distribution<float> u_xy(-1.4f, 1.4f);
        std::uniform_real_distribution<float> u_z(2.0f, 6.0f);
        std::uniform_real_distribution<float> u_s(-1.9f, -0.7f);
        std::uniform_real_distribution<float> u_q(-0.3f, 0.3f);
        std::uniform_real_distribution<float> u_op(-0.5f, 1.2f);
        std::uniform_real_distribution<float> u_c(-0.5f, 0.5f);

        std::vector<float> h_means(kN * 3u), h_sh0(kN * 3u), h_scales(kN * 3u);
        std::vector<float> h_quats(kN * 4u), h_opac(kN);
        for (uint32_t i = 0; i < kN; ++i) {
            h_means[i * 3u + 0u] = u_xy(rng);
            h_means[i * 3u + 1u] = u_xy(rng);
            h_means[i * 3u + 2u] = u_z(rng);
            h_sh0[i * 3u + 0u] = u_c(rng);
            h_sh0[i * 3u + 1u] = u_c(rng);
            h_sh0[i * 3u + 2u] = u_c(rng);
            h_scales[i * 3u + 0u] = u_s(rng);
            h_scales[i * 3u + 1u] = u_s(rng);
            h_scales[i * 3u + 2u] = u_s(rng);
            h_quats[i * 4u + 0u] = 1.0f;
            h_quats[i * 4u + 1u] = u_q(rng);
            h_quats[i * 4u + 2u] = u_q(rng);
            h_quats[i * 4u + 3u] = u_q(rng);
            h_opac[i] = u_op(rng);
        }

        auto make_splats = [&]() {
            return SplatData(
                0,
                Tensor::from_vector(h_means, {kN, 3}, Device::CUDA),
                Tensor::from_vector(h_sh0, {kN, 1, 3}, Device::CUDA),
                Tensor::empty({kN, 0, 3}, Device::CUDA),
                Tensor::from_vector(h_scales, {kN, 3}, Device::CUDA),
                Tensor::from_vector(h_quats, {kN, 4}, Device::CUDA),
                Tensor::from_vector(h_opac, {kN, 1}, Device::CUDA),
                1.0f);
        };

        Tensor bg = Tensor::from_vector({0.05f, 0.1f, 0.15f}, {3}, Device::CUDA);
        const Tensor g_img = Tensor::full({3, kH, kW}, 0.1f, Device::CUDA);
        const Tensor g_alpha = Tensor::full({kH, kW}, 0.05f, Device::CUDA);

        struct RunOut {
            std::vector<float> img, alpha;
            std::vector<float> vm, vq, vs, vo, vsh0;
            int64_t n_isects = 0;
            int32_t n_sort = 0;
        };

        auto run_e2e = [&](const bool allow_spec, const int64_t spec_cap_override) -> RunOut {
            auto splats = make_splats();
            AdamOptimizer opt(splats, AdamConfig{});
            opt.allocate_gradients();
            opt.zero_grad(0);
            auto fwd = gsplat_rasterize_forward(
                cam, splats, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB, true,
                {}, {}, nullptr, 8, true, 0.0f,
                allow_spec, spec_cap_override);
            if (!fwd) {
                ADD_FAILURE() << fwd.error();
                return {};
            }
            RunOut out;
            out.n_isects = fwd->second.n_isects;
            out.n_sort = fwd->second.n_sort;
            out.img = fwd->first.image.cpu().to_vector();
            out.alpha = fwd->first.alpha.cpu().to_vector();
            gsplat_rasterize_backward(fwd->second, g_img, g_alpha, splats, opt);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            out.vm = opt.get_grad(ParamType::Means).cpu().to_vector();
            out.vq = opt.get_grad(ParamType::Rotation).cpu().to_vector();
            out.vs = opt.get_grad(ParamType::Scaling).cpu().to_vector();
            out.vo = opt.get_grad(ParamType::Opacity).cpu().to_vector();
            out.vsh0 = opt.get_grad(ParamType::Sh0).cpu().to_vector();
            return out;
        };

        // Baseline sync run
        const auto ref = run_e2e(/*allow_spec=*/false, /*spec_cap_override=*/0);
        ASSERT_GT(ref.n_isects, 32);
        ASSERT_EQ(ref.n_sort, ref.n_isects);

        // Capture geometry once for direct intersect_tile sentinel & guard-byte tests.
        Tensor d_radii = Tensor::zeros({kN, 2}, Device::CUDA, DataType::Int32);
        Tensor d_means2d = Tensor::zeros({kN, 2}, Device::CUDA);
        Tensor d_depths = Tensor::zeros({kN}, Device::CUDA);
        Tensor d_conics = Tensor::zeros({kN, 3}, Device::CUDA);
        Tensor d_vm = Tensor::eye(4, Device::CUDA);
        Tensor d_K = Tensor::from_vector(
            {48.0f, 0.0f, 32.0f, 0.0f, 48.0f, 32.0f, 0.0f, 0.0f, 1.0f}, {3, 3}, Device::CUDA);
        Tensor d_means = Tensor::from_vector(h_means, {kN, 3}, Device::CUDA);
        Tensor d_quats = Tensor::from_vector(h_quats, {kN, 4}, Device::CUDA);
        Tensor d_scales = Tensor::from_vector(h_scales, {kN, 3}, Device::CUDA);
        Tensor d_opac = Tensor::from_vector(h_opac, {kN}, Device::CUDA);
        gsplat_lfs::projection_ut_3dgs_fused(
            d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(), d_opac.ptr<float>(),
            d_vm.ptr<float>(), nullptr, d_K.ptr<float>(),
            kN, 1u, kW, kH, 0.3f, 0.01f, 10000.0f, 0.0f,
            false, ::CameraModelType::PINHOLE, ::UnscentedTransformParameters{}, ::ShutterType::GLOBAL,
            nullptr, nullptr, nullptr,
            d_radii.ptr<int32_t>(), d_means2d.ptr<float>(), d_depths.ptr<float>(), d_conics.ptr<float>(),
            nullptr, nullptr, nullptr, kN, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        // Guarded arena verifying zero OOB writes past each allocation & no premature retain_current().
        struct GuardSpan {
            size_t offset = 0;
            size_t bytes = 0;
        };
        constexpr size_t kArenaCap = size_t{16} << 20;
        constexpr size_t kGuardBytes = 256;
        constexpr uint8_t kCanary = 0xA5u;
        Tensor arena_buf = Tensor::empty({kArenaCap}, Device::CUDA, DataType::UInt8);
        size_t cursor = 0;
        size_t retained = 0;
        int retain_calls = 0;
        std::vector<GuardSpan> guards;
        auto check_and_pop_guards = [&](const size_t min_offset, const char* label) {
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            std::vector<uint8_t> host(kArenaCap);
            ASSERT_EQ(cudaMemcpy(host.data(), arena_buf.data_ptr(), kArenaCap, cudaMemcpyDeviceToHost), cudaSuccess);
            size_t keep = 0;
            for (const auto& g : guards) {
                if (g.offset >= min_offset) {
                    for (size_t i = 0; i < g.bytes; ++i) {
                        ASSERT_EQ(host[g.offset + i], kCanary)
                            << label << " OOB write at offset " << (g.offset + i);
                    }
                } else {
                    guards[keep++] = g;
                }
            }
            guards.resize(keep);
        };
        auto check_guards = [&](const char* label) {
            check_and_pop_guards(0u, label);
        };
        auto align256 = [](const size_t n) { return (n + 255u) & ~size_t{255}; };
        gsplat_lfs::IntersectArenaHooks guarded_hooks{
            .allocate = [&](const size_t bytes) -> char* {
                if (bytes == 0)
                    return nullptr;
                const size_t payload = align256(bytes);
                EXPECT_LE(cursor + payload + kGuardBytes, kArenaCap);
                char* base = static_cast<char*>(arena_buf.data_ptr()) + cursor;
                // Fill the guard band immediately after the requested bytes (including alignment slack >= 0).
                const size_t guard_off = cursor + bytes;
                const size_t guard_len = (payload + kGuardBytes) - bytes;
                EXPECT_EQ(cudaMemset(static_cast<char*>(arena_buf.data_ptr()) + guard_off, kCanary, guard_len), cudaSuccess);
                guards.push_back({guard_off, guard_len});
                cursor += payload + kGuardBytes;
                return base;
            },
            .mark = [&]() { return cursor; },
            .rewind = [&](const size_t m) {
                EXPECT_GE(m, retained);
                EXPECT_LE(m, cursor);
                check_and_pop_guards(m, "rewind_scratch");
                cursor = m;
            },
            .retain_current = [&]() {
                ++retain_calls;
                retained = cursor;
            },
            .reserve = [&](const size_t bytes) { EXPECT_LE(cursor + align256(bytes) + 64u * kGuardBytes, kArenaCap); },
            .available_bytes = [&]() { return kArenaCap - cursor; },
            .retain_outputs = true,
        };

        // 1) Normal speculative hit (spec_cap = n_isects + 64): sentinel keys sort to end cleanly.
        const int64_t hit_cap = ref.n_isects + 64;
        Tensor d_tpg = Tensor::zeros({kN}, Device::CUDA, DataType::Int32);
        Tensor d_off_sync = Tensor::zeros({kNTiles + 1u}, Device::CUDA, DataType::Int32);
        Tensor d_off_hit = Tensor::zeros({kNTiles + 1u}, Device::CUDA, DataType::Int32);
        const auto sync_isect = gsplat_lfs::intersect_tile(
            d_means2d.ptr<float>(), d_radii.ptr<int32_t>(), d_depths.ptr<float>(),
            nullptr, nullptr, 1u, kN, kTileSize, kTileW, kTileH,
            true, d_tpg.ptr<int32_t>(), nullptr, d_off_sync.ptr<int32_t>(),
            {}, d_conics.ptr<float>(), nullptr, {}, &guarded_hooks, false, 0);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(sync_isect.n_isects, ref.n_isects);
        std::vector<int32_t> sync_order(kNTiles);
        ASSERT_EQ(cudaMemcpy(sync_order.data(), sync_isect.tile_order,
                             kNTiles * sizeof(int32_t), cudaMemcpyDeviceToHost),
                  cudaSuccess);

        cursor = 0;
        retained = 0;
        retain_calls = 0;
        guards.clear();
        const auto hit_isect = gsplat_lfs::intersect_tile(
            d_means2d.ptr<float>(), d_radii.ptr<int32_t>(), d_depths.ptr<float>(),
            nullptr, nullptr, 1u, kN, kTileSize, kTileW, kTileH,
            true, d_tpg.ptr<int32_t>(), nullptr, d_off_hit.ptr<int32_t>(),
            {}, d_conics.ptr<float>(), nullptr, {}, &guarded_hooks, true, hit_cap);
        ASSERT_TRUE(hit_isect.speculative.active);
        ASSERT_NE(hit_isect.speculative.count_event, nullptr);
        ASSERT_NE(hit_isect.speculative.h_n_isects, nullptr);
        EXPECT_EQ(retain_calls, 0);
        ASSERT_EQ(cudaEventSynchronize(hit_isect.speculative.count_event), cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(*hit_isect.speculative.h_n_isects, ref.n_isects);
        EXPECT_EQ(d_off_hit.cpu().to_vector_int(), d_off_sync.cpu().to_vector_int());
        EXPECT_EQ(d_off_hit.cpu().to_vector_int()[kNTiles], ref.n_isects);

        std::vector<int32_t> hit_flatten(static_cast<size_t>(hit_cap));
        ASSERT_EQ(cudaMemcpy(hit_flatten.data(), hit_isect.flatten_ids,
                             hit_flatten.size() * sizeof(int32_t), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        for (int64_t i = ref.n_isects; i < hit_cap; ++i) {
            EXPECT_EQ(hit_flatten[static_cast<size_t>(i)], -1) << "tail flatten_id at " << i;
        }
        if (hit_isect.isect_keys32) {
            std::vector<uint32_t> hit_keys(static_cast<size_t>(hit_cap));
            ASSERT_EQ(cudaMemcpy(hit_keys.data(), hit_isect.isect_keys32,
                                 hit_keys.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost),
                      cudaSuccess);
            for (int64_t i = ref.n_isects; i < hit_cap; ++i) {
                EXPECT_EQ(hit_keys[static_cast<size_t>(i)], std::numeric_limits<uint32_t>::max())
                    << "tail sentinel key32 at " << i;
            }
        } else {
            std::vector<int64_t> hit_keys(static_cast<size_t>(hit_cap));
            ASSERT_EQ(cudaMemcpy(hit_keys.data(), hit_isect.isect_ids,
                                 hit_keys.size() * sizeof(int64_t), cudaMemcpyDeviceToHost),
                      cudaSuccess);
            for (int64_t i = ref.n_isects; i < hit_cap; ++i) {
                EXPECT_EQ(hit_keys[static_cast<size_t>(i)], std::numeric_limits<int64_t>::max())
                    << "tail sentinel key64 at " << i;
            }
        }
        std::vector<int32_t> hit_order(kNTiles);
        ASSERT_EQ(cudaMemcpy(hit_order.data(), hit_isect.tile_order,
                             kNTiles * sizeof(int32_t), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        EXPECT_EQ(hit_order, sync_order);
        check_guards("speculative_hit");

        const auto hit_e2e = run_e2e(/*allow_spec=*/true, hit_cap);
        EXPECT_EQ(hit_e2e.n_isects, ref.n_isects);
        EXPECT_EQ(hit_e2e.n_sort, ref.n_sort);
        for (size_t i = 0; i < ref.img.size(); ++i)
            EXPECT_NEAR(hit_e2e.img[i], ref.img[i], 1e-6f);
        for (size_t i = 0; i < ref.alpha.size(); ++i)
            EXPECT_NEAR(hit_e2e.alpha[i], ref.alpha[i], 1e-6f);

        // 2) Forced speculative overflow (spec_cap = n_isects / 2): zero OOB writes + exact fallback before retain.
        const int64_t ovf_cap = std::max<int64_t>(1, ref.n_isects / 2);
        cursor = 0;
        retained = 0;
        retain_calls = 0;
        guards.clear();
        Tensor d_off_ovf = Tensor::zeros({kNTiles + 1u}, Device::CUDA, DataType::Int32);
        const auto ovf_isect = gsplat_lfs::intersect_tile(
            d_means2d.ptr<float>(), d_radii.ptr<int32_t>(), d_depths.ptr<float>(),
            nullptr, nullptr, 1u, kN, kTileSize, kTileW, kTileH,
            true, d_tpg.ptr<int32_t>(), nullptr, d_off_ovf.ptr<int32_t>(),
            {}, d_conics.ptr<float>(), nullptr, {}, &guarded_hooks, true, ovf_cap);
        ASSERT_TRUE(ovf_isect.speculative.active);
        EXPECT_EQ(retain_calls, 0);
        ASSERT_EQ(cudaEventSynchronize(ovf_isect.speculative.count_event), cudaSuccess);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(*ovf_isect.speculative.h_n_isects, ref.n_isects);
        EXPECT_GT(*ovf_isect.speculative.h_n_isects, ovf_cap);
        EXPECT_EQ(d_off_ovf.cpu().to_vector_int()[kNTiles], ovf_cap);
        check_guards("speculative_overflow");

        // E2E overflow fallback through gsplat_rasterize_forward + backward + zero VRAM leak across repeats.
        auto& global_arena = GlobalArenaManager::instance().get_arena();
        (void)run_e2e(/*allow_spec=*/true, ovf_cap);
        const size_t arena_used_before = global_arena.get_memory_info().current_usage;
        for (int iter = 0; iter < 3; ++iter) {
            const auto ovf_e2e = run_e2e(/*allow_spec=*/true, ovf_cap);
            EXPECT_EQ(ovf_e2e.n_isects, ref.n_isects);
            EXPECT_EQ(ovf_e2e.n_sort, ref.n_sort);
            for (size_t i = 0; i < ref.img.size(); ++i)
                EXPECT_NEAR(ovf_e2e.img[i], ref.img[i], 1e-6f);
            for (size_t i = 0; i < ref.alpha.size(); ++i)
                EXPECT_NEAR(ovf_e2e.alpha[i], ref.alpha[i], 1e-6f);
            auto check_grad = [&](const std::vector<float>& got, const std::vector<float>& exp, const char* name) {
                ASSERT_EQ(got.size(), exp.size());
                for (size_t i = 0; i < exp.size(); ++i) {
                    EXPECT_NEAR(got[i], exp[i], 1e-5f * std::max(1.0f, std::fabs(exp[i])))
                        << name << "[" << i << "]";
                }
            };
            check_grad(ovf_e2e.vm, ref.vm, "v_means");
            check_grad(ovf_e2e.vq, ref.vq, "v_quats");
            check_grad(ovf_e2e.vs, ref.vs, "v_scales");
            check_grad(ovf_e2e.vo, ref.vo, "v_opacities");
            check_grad(ovf_e2e.vsh0, ref.vsh0, "v_sh0");
        }
        const size_t arena_used_after = global_arena.get_memory_info().current_usage;
        EXPECT_EQ(arena_used_after, arena_used_before);
    }

    TEST(Phase1PerfTest, DualMetricDepthGuidanceAndAppearanceApplyToParity) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        auto bitwise_eq_vec = [](const std::vector<float>& got, const std::vector<float>& exp, const char* label) {
            ASSERT_EQ(got.size(), exp.size()) << label;
            for (size_t i = 0; i < exp.size(); ++i) {
                uint32_t a = 0, b = 0;
                std::memcpy(&a, &got[i], sizeof(a));
                std::memcpy(&b, &exp[i], sizeof(b));
                ASSERT_EQ(a, b) << label << "[" << i << "] got=" << got[i] << " exp=" << exp[i];
            }
        };

        // 1) Dual metric depth guidance vs two single-output launches
        constexpr int kH = 16;
        constexpr int kW = 24;
        constexpr int kHW = kH * kW;
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> h_target(kHW), h_rdepth(kHW), h_ralpha(kHW);
        for (int i = 0; i < kHW; ++i) {
            if (i % 7 == 0) {
                h_target[i] = 0.0f; // below 0.02 -> fallback to rendered depth
                h_rdepth[i] = 0.8f + 0.05f * static_cast<float>(i % 19);
                h_ralpha[i] = 0.9f;
            } else if (i % 7 == 1) {
                h_target[i] = qnan; // NaN -> fallback to rendered depth -> low alpha -> fallback_a/b
                h_rdepth[i] = 5.0f;
                h_ralpha[i] = 0.05f;
            } else if (i % 7 == 2) {
                h_target[i] = 0.021f; // near min -> tests fmaxf(d, 0.05f)
                h_rdepth[i] = 2.0f;
                h_ralpha[i] = 0.5f;
            } else {
                h_target[i] = 0.05f + 0.95f * static_cast<float>(i % 41) / 40.0f;
                h_rdepth[i] = 1.5f;
                h_ralpha[i] = 0.8f;
            }
        }
        const Tensor d_target = Tensor::from_vector(h_target, {kH, kW}, Device::CUDA);
        const Tensor d_rdepth = Tensor::from_vector(h_rdepth, {kH, kW}, Device::CUDA);
        const Tensor d_ralpha = Tensor::from_vector(h_ralpha, {kH, kW}, Device::CUDA);
        Tensor ref_a = Tensor::empty({kH, kW}, Device::CUDA);
        Tensor ref_b = Tensor::empty({kH, kW}, Device::CUDA);
        Tensor dual_a = Tensor::empty({kH, kW}, Device::CUDA);
        Tensor dual_b = Tensor::empty({kH, kW}, Device::CUDA);

        const float anchor_scale = 12.0f;
        const float anchor_shift = 0.1f;
        const float lo_a = -1.2f, hi_a = 2.7f, fb_a = 15.0f;
        const float lo_b = -0.3f, hi_b = 1.9f, fb_b = 4.5f;
        kernels::launch_build_metric_depth_guidance(
            d_target.ptr<float>(), d_rdepth.ptr<float>(), d_ralpha.ptr<float>(),
            ref_a.ptr<float>(), kH, kW, anchor_scale, anchor_shift, lo_a, hi_a, fb_a, nullptr);
        kernels::launch_build_metric_depth_guidance(
            d_target.ptr<float>(), d_rdepth.ptr<float>(), d_ralpha.ptr<float>(),
            ref_b.ptr<float>(), kH, kW, anchor_scale, anchor_shift, lo_b, hi_b, fb_b, nullptr);
        kernels::launch_build_metric_depth_guidance_dual(
            d_target.ptr<float>(), d_rdepth.ptr<float>(), d_ralpha.ptr<float>(),
            dual_a.ptr<float>(), dual_b.ptr<float>(), kH, kW, anchor_scale, anchor_shift,
            lo_a, hi_a, fb_a, lo_b, hi_b, fb_b, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        bitwise_eq_vec(dual_a.cpu().to_vector(), ref_a.cpu().to_vector(), "depth_guidance_dual_a");
        bitwise_eq_vec(dual_b.cpu().to_vector(), ref_b.cpu().to_vector(), "depth_guidance_dual_b");

        // 2) BilateralGrid::apply_to vs clone() + apply_in_place (CHW and HWC, with and without guidance)
        std::mt19937 rng(20261221u);
        std::uniform_real_distribution<float> dist_g(-0.25f, 0.25f);
        std::uniform_real_distribution<float> dist_rgb(0.05f, 0.95f);

        BilateralGrid bg(2, 4, 4, 4, 100);
        {
            auto& g_host = bg.grids();
            float* gp = g_host.ptr<float>();
            for (size_t i = 0; i < g_host.numel(); ++i) {
                gp[i] = dist_g(rng);
            }
        }
        std::vector<float> h_rgb_chw(3 * kHW);
        for (float& v : h_rgb_chw) {
            v = dist_rgb(rng);
        }
        const Tensor src_chw = Tensor::from_vector(h_rgb_chw, {3, kH, kW}, Device::CUDA);
        const Tensor src_hwc = Tensor::from_vector(h_rgb_chw, {kH, kW, 3}, Device::CUDA);
        Tensor bilat_out;

        for (const bool with_guidance : {false, true}) {
            const Tensor guide = with_guidance ? ref_a : Tensor{};
            Tensor ref_chw = src_chw.clone();
            bg.apply_in_place(ref_chw, 1, guide);
            bg.apply_to(src_chw, bilat_out, 1, guide);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const void* ptr_first = bilat_out.data_ptr();
            bitwise_eq_vec(bilat_out.cpu().to_vector(), ref_chw.cpu().to_vector(),
                           with_guidance ? "bilat_chw_guided" : "bilat_chw");
            bitwise_eq_vec(src_chw.cpu().to_vector(), h_rgb_chw, "bilat_src_chw_untouched");

            // Reuse same output buffer on repeated call with same shape.
            bg.apply_to(src_chw, bilat_out, 0, guide);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            EXPECT_EQ(bilat_out.data_ptr(), ptr_first);
            Tensor ref_chw0 = src_chw.clone();
            bg.apply_in_place(ref_chw0, 0, guide);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            bitwise_eq_vec(bilat_out.cpu().to_vector(), ref_chw0.cpu().to_vector(), "bilat_chw_reuse");

            // HWC path
            Tensor ref_hwc = src_hwc.clone();
            bg.apply_in_place(ref_hwc, 1, guide);
            Tensor bilat_hwc_out;
            bg.apply_to(src_hwc, bilat_hwc_out, 1, guide);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            bitwise_eq_vec(bilat_hwc_out.cpu().to_vector(), ref_hwc.cpu().to_vector(),
                           with_guidance ? "bilat_hwc_guided" : "bilat_hwc");
            bitwise_eq_vec(src_hwc.cpu().to_vector(), h_rgb_chw, "bilat_src_hwc_untouched");
        }

        // 3) CameraVeilingGlare::apply_to vs clone() + apply_in_place
        CameraVeilingGlare::Config glare_cfg{};
        glare_cfg.height = 8;
        glare_cfg.width = 8;
        CameraVeilingGlare glare(2, 100, glare_cfg);
        std::vector<float> h_glare(glare.grid().numel());
        for (size_t i = 0; i < h_glare.size(); ++i) {
            h_glare[i] = (i % 3 == 0) ? -0.05f : (0.02f + 0.08f * static_cast<float>(i % 7) / 6.0f);
        }
        ASSERT_EQ(cudaMemcpy(glare.grid().data_ptr(), h_glare.data(),
                             h_glare.size() * sizeof(float), cudaMemcpyHostToDevice),
                  cudaSuccess);
        Tensor glare_ref = src_chw.clone();
        glare.apply_in_place(glare_ref, 1);
        Tensor glare_out;
        glare.apply_to(src_chw, glare_out, 1);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const void* glare_ptr_first = glare_out.data_ptr();
        bitwise_eq_vec(glare_out.cpu().to_vector(), glare_ref.cpu().to_vector(), "glare_apply_to");
        bitwise_eq_vec(src_chw.cpu().to_vector(), h_rgb_chw, "glare_src_untouched");

        glare.apply_to(src_chw, glare_out, -1); // invalid slot copies source without mutating source
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(glare_out.data_ptr(), glare_ptr_first);
        bitwise_eq_vec(glare_out.cpu().to_vector(), h_rgb_chw, "glare_invalid_slot_copy");
        bitwise_eq_vec(src_chw.cpu().to_vector(), h_rgb_chw, "glare_src_untouched_invalid");

        // 4) NaN-safe zero-alloc mask kernels
        const std::vector<float> base_vals = {
            -0.1f, 0.0f, 0.5f, 1.0f, 1.2f, qnan,
            -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()};
        constexpr size_t kMaskN = 512;
        std::vector<float> h_vals(kMaskN), h_grad_init(kMaskN);
        std::vector<float> exp_open(kMaskN), exp_lt1(kMaskN);
        for (size_t i = 0; i < kMaskN; ++i) {
            const float v = base_vals[i % base_vals.size()];
            const float g = 1.5f + static_cast<float>(i) * 0.25f;
            h_vals[i] = v;
            h_grad_init[i] = g;
            exp_open[i] = (v > 0.0f && v < 1.0f) ? g : 0.0f;
            exp_lt1[i] = (v < 1.0f) ? g : 0.0f;
        }
        const Tensor d_vals = Tensor::from_vector(h_vals, {kMaskN}, Device::CUDA);
        Tensor d_grad_open = Tensor::from_vector(h_grad_init, {kMaskN}, Device::CUDA);
        Tensor d_grad_lt1 = Tensor::from_vector(h_grad_init, {kMaskN}, Device::CUDA);
        kernels::launch_mask_grad_open_unit_interval_inplace(
            d_vals.ptr<float>(), d_grad_open.ptr<float>(), kMaskN, nullptr);
        kernels::launch_mask_grad_lt_one_inplace(
            d_vals.ptr<float>(), d_grad_lt1.ptr<float>(), kMaskN, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        bitwise_eq_vec(d_grad_open.cpu().to_vector(), exp_open, "mask_open_unit_interval");
        bitwise_eq_vec(d_grad_lt1.cpu().to_vector(), exp_lt1, "mask_lt_one");
    }

    TEST(Phase1PerfTest, SparseRowZeroingAndFullFallbackOnMutation) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        constexpr size_t kN = 1024;
        constexpr uint32_t kVisCount = 128;

        std::vector<float> h_p0(kN), h_p1(kN), h_p2(kN), h_p3(kN);
        std::vector<int32_t> h_gid(kN);
        for (size_t i = 0; i < kN; ++i) {
            h_p0[i] = 10.0f + static_cast<float>(i);
            h_p1[i] = 20.0f + static_cast<float>(i);
            h_p2[i] = 30.0f + static_cast<float>(i);
            h_p3[i] = 40.0f + static_cast<float>(i);
            h_gid[i] = static_cast<int32_t>(i + 7);
        }
        std::vector<int32_t> h_vis(kVisCount);
        std::vector<uint8_t> is_vis(kN, 0u);
        for (uint32_t i = 0; i < kVisCount; ++i) {
            const int32_t idx = static_cast<int32_t>((i * 7u + 3u) % kN);
            h_vis[i] = idx;
            is_vis[static_cast<size_t>(idx)] = 1u;
        }
        // Negative index must be safely ignored.
        std::vector<int32_t> h_vis_with_neg = h_vis;
        h_vis_with_neg.push_back(-1);

        Tensor p0 = Tensor::from_vector(h_p0, {kN}, Device::CUDA);
        Tensor p1 = Tensor::from_vector(h_p1, {kN}, Device::CUDA);
        Tensor p2 = Tensor::from_vector(h_p2, {kN}, Device::CUDA);
        Tensor p3 = Tensor::from_vector(h_p3, {kN}, Device::CUDA);
        Tensor gid = Tensor::from_vector(h_gid, {kN}, Device::CUDA);
        Tensor vis = Tensor::from_vector(h_vis_with_neg, {h_vis_with_neg.size()}, Device::CUDA);

        // count == 0 is a no-op
        kernels::launch_zero_rows_at_indices(
            vis.ptr<int32_t>(), 0u,
            p0.ptr<float>(), p1.ptr<float>(), p2.ptr<float>(), p3.ptr<float>(),
            gid.ptr<int32_t>(), -1, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(p0.cpu().to_vector(), h_p0);
        EXPECT_EQ(gid.cpu().to_vector_int(), h_gid);

        // Partial null pointers allowed
        kernels::launch_zero_rows_at_indices(
            vis.ptr<int32_t>(), static_cast<uint32_t>(h_vis_with_neg.size()),
            p0.ptr<float>(), nullptr, p2.ptr<float>(), nullptr,
            nullptr, -1, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        {
            const auto v0 = p0.cpu().to_vector();
            const auto v1 = p1.cpu().to_vector();
            const auto v2 = p2.cpu().to_vector();
            const auto v3 = p3.cpu().to_vector();
            const auto vg = gid.cpu().to_vector_int();
            for (size_t i = 0; i < kN; ++i) {
                EXPECT_FLOAT_EQ(v0[i], is_vis[i] ? 0.0f : h_p0[i]);
                EXPECT_FLOAT_EQ(v1[i], h_p1[i]);
                EXPECT_FLOAT_EQ(v2[i], is_vis[i] ? 0.0f : h_p2[i]);
                EXPECT_FLOAT_EQ(v3[i], h_p3[i]);
                EXPECT_EQ(vg[i], h_gid[i]);
            }
        }

        // All 4 float arrays + gid_to_vis
        kernels::launch_zero_rows_at_indices(
            vis.ptr<int32_t>(), static_cast<uint32_t>(h_vis_with_neg.size()),
            p0.ptr<float>(), p1.ptr<float>(), p2.ptr<float>(), p3.ptr<float>(),
            gid.ptr<int32_t>(), -1, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        {
            const auto v0 = p0.cpu().to_vector();
            const auto v1 = p1.cpu().to_vector();
            const auto v2 = p2.cpu().to_vector();
            const auto v3 = p3.cpu().to_vector();
            const auto vg = gid.cpu().to_vector_int();
            for (size_t i = 0; i < kN; ++i) {
                EXPECT_FLOAT_EQ(v0[i], is_vis[i] ? 0.0f : h_p0[i]);
                EXPECT_FLOAT_EQ(v1[i], is_vis[i] ? 0.0f : h_p1[i]);
                EXPECT_FLOAT_EQ(v2[i], is_vis[i] ? 0.0f : h_p2[i]);
                EXPECT_FLOAT_EQ(v3[i], is_vis[i] ? 0.0f : h_p3[i]);
                EXPECT_EQ(vg[i], is_vis[i] ? -1 : h_gid[i]);
            }
        }

        // Production sparse-reset invalidation state machine
        SparseRowResetState state;
        const std::array<const void*, 4> ptrs_a = {p0.data_ptr(), p1.data_ptr(), p2.data_ptr(), p3.data_ptr()};
        const std::array<const void*, 4> ptrs_b = {p0.data_ptr(), p1.data_ptr(), p2.data_ptr(), p0.data_ptr()};
        constexpr uint32_t kPeak = SparseRowResetState::kBlendPeak;
        constexpr uint32_t kAll = SparseRowResetState::kBlendPeak | (1u << 1) | (1u << 2) | (1u << 3);

        // First step: full clear
        auto plan = state.plan(kN, kPeak, ptrs_a);
        EXPECT_FALSE(plan.use_sparse);
        EXPECT_EQ(plan.full_zero_mask, kPeak);

        // Normal consecutive step: sparse clear
        state.record_step(kN, kPeak, ptrs_a, kVisCount);
        plan = state.plan(kN, kPeak, ptrs_a);
        EXPECT_TRUE(plan.use_sparse);
        EXPECT_EQ(plan.sparse_mask, kPeak);
        EXPECT_EQ(plan.full_zero_mask, 0u);
        EXPECT_EQ(state.prev_vis_count(), kVisCount);

        // Model size change: full clear
        plan = state.plan(kN + 1u, kPeak, ptrs_a);
        EXPECT_FALSE(plan.use_sparse);
        EXPECT_EQ(plan.full_zero_mask, kPeak);

        // Newly activated behind buffers: full clear
        plan = state.plan(kN, kAll, ptrs_a);
        EXPECT_FALSE(plan.use_sparse);
        EXPECT_EQ(plan.full_zero_mask, kAll);

        // Record all 4 active -> consecutive step uses sparse clear for all 4
        state.record_step(kN, kAll, ptrs_a, kVisCount);
        plan = state.plan(kN, kAll, ptrs_a);
        EXPECT_TRUE(plan.use_sparse);
        EXPECT_EQ(plan.sparse_mask, kAll);
        EXPECT_EQ(plan.full_zero_mask, 0u);

        // Buffer reallocation (pointer changed): full clear
        plan = state.plan(kN, kAll, ptrs_b);
        EXPECT_FALSE(plan.use_sparse);
        EXPECT_EQ(plan.full_zero_mask, kAll);

        // Mutation invalidation (refine / Morton / OOM retry): full clear
        state.invalidate();
        plan = state.plan(kN, kAll, ptrs_a);
        EXPECT_FALSE(plan.use_sparse);
        EXPECT_EQ(plan.full_zero_mask, kAll);
    }

    TEST(Phase1PerfTest, Wave1BwdMicroAndAosScatterMatchesLegacyBwdSplat) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;

        constexpr uint32_t kW = 32;
        constexpr uint32_t kH = 32;
        constexpr uint32_t kTileSize = 16;
        constexpr uint32_t kTileW = kW / kTileSize;
        constexpr uint32_t kTileH = kH / kTileSize;
        constexpr uint32_t kN = 192;
        constexpr float kEps2d = 0.3f;
        constexpr float kNear = 0.05f;
        constexpr float kFar = 100.0f;

        std::mt19937 rng(202612201u);
        std::uniform_real_distribution<float> u_xy(-1.8f, 1.8f);
        std::uniform_real_distribution<float> u_z(2.5f, 8.0f);
        std::uniform_real_distribution<float> u_q(-1.0f, 1.0f);
        std::uniform_real_distribution<float> u_s(-2.6f, -1.3f);
        std::uniform_real_distribution<float> u_op(-1.5f, 2.0f);
        std::uniform_real_distribution<float> u_col(0.05f, 0.95f);

        std::vector<float> h_means(kN * 3), h_quats(kN * 4), h_scales(kN * 3), h_opac(kN);
        for (uint32_t i = 0; i < kN; ++i) {
            h_means[i * 3 + 0] = u_xy(rng);
            h_means[i * 3 + 1] = u_xy(rng);
            h_means[i * 3 + 2] = u_z(rng);
            float q0 = u_q(rng), q1 = u_q(rng), q2 = u_q(rng), q3 = u_q(rng);
            const float qn = std::sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) + 1e-6f;
            h_quats[i * 4 + 0] = q0 / qn;
            h_quats[i * 4 + 1] = q1 / qn;
            h_quats[i * 4 + 2] = q2 / qn;
            h_quats[i * 4 + 3] = q3 / qn;
            h_scales[i * 3 + 0] = u_s(rng);
            h_scales[i * 3 + 1] = u_s(rng);
            h_scales[i * 3 + 2] = u_s(rng);
            h_opac[i] = u_op(rng);
        }
        const Tensor d_means = Tensor::from_vector(h_means, {kN, 3}, Device::CUDA);
        const Tensor d_quats = Tensor::from_vector(h_quats, {kN, 4}, Device::CUDA);
        const Tensor d_scales = Tensor::from_vector(h_scales, {kN, 3}, Device::CUDA);
        const Tensor d_opac = Tensor::from_vector(h_opac, {kN}, Device::CUDA);

        const Tensor d_vm0 = Tensor::eye(4, Device::CUDA);
        // Rolling-shutter end pose: pure translation keeps s_ray_o strictly linear across rows
        // (matching legacy bwd_splat linear_rs exactly), while large rotation disables linear_rs
        // so both kernels evaluate exact per-row s_ray_o[u].
        const Tensor d_vm1_trans = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 0.06f,
             0.0f, 1.0f, 0.0f, -0.02f,
             0.0f, 0.0f, 1.0f, 0.01f,
             0.0f, 0.0f, 0.0f, 1.0f},
            {4, 4}, Device::CUDA);
        const float ca = std::cos(0.25f), sa = std::sin(0.25f);
        const Tensor d_vm1_rot = Tensor::from_vector(
            {ca, 0.0f, sa, 0.12f,
             0.0f, 1.0f, 0.0f, -0.05f,
             -sa, 0.0f, ca, 0.04f,
             0.0f, 0.0f, 0.0f, 1.0f},
            {4, 4}, Device::CUDA);
        const Tensor d_K = Tensor::from_vector(
            {28.0f, 0.0f, 16.0f,
             0.0f, 28.0f, 16.0f,
             0.0f, 0.0f, 1.0f},
            {3, 3}, Device::CUDA);
        UnscentedTransformParameters ut{};

        struct Case {
            const char* name;
            uint32_t cdim;
            ::ShutterType rs;
            const Tensor* vm1;
            bool overwrite_vc;
        };
        const Case cases[] = {
            {"cdim8_gs_overwrite", 8u, ::ShutterType::GLOBAL, nullptr, true},
            {"cdim8_rs_row_linear_accum", 8u, ::ShutterType::ROLLING_TOP_TO_BOTTOM, &d_vm1_trans, false},
            {"cdim8_rs_row_nonlin_accum", 8u, ::ShutterType::ROLLING_TOP_TO_BOTTOM, &d_vm1_rot, false},
            {"cdim8_rs_col_ltr_linear_accum", 8u, ::ShutterType::ROLLING_LEFT_TO_RIGHT, &d_vm1_trans, false},
            {"cdim8_rs_col_rtl_linear_overwrite", 8u, ::ShutterType::ROLLING_RIGHT_TO_LEFT, &d_vm1_trans, true},
            {"cdim8_rs_col_ltr_nonlin_accum", 8u, ::ShutterType::ROLLING_LEFT_TO_RIGHT, &d_vm1_rot, false},
            {"cdim3_gs_overwrite", 3u, ::ShutterType::GLOBAL, nullptr, true},
            {"cdim3_rs_col_ltr_linear_overwrite", 3u, ::ShutterType::ROLLING_LEFT_TO_RIGHT, &d_vm1_trans, true},
        };

        for (const auto& tc : cases) {
            const float* vm1_ptr = tc.vm1 ? tc.vm1->ptr<float>() : nullptr;
            Tensor d_vis_gids = Tensor::zeros({kN}, Device::CUDA, DataType::Int32);
            Tensor d_radii = Tensor::zeros({kN, 2}, Device::CUDA, DataType::Int32);
            Tensor d_means2d = Tensor::zeros({kN, 2}, Device::CUDA);
            Tensor d_depths = Tensor::zeros({kN}, Device::CUDA);
            Tensor d_conics = Tensor::zeros({kN, 3}, Device::CUDA);
            Tensor d_comp = Tensor::zeros({kN}, Device::CUDA);
            Tensor d_dil = Tensor::zeros({kN}, Device::CUDA);
            Tensor d_vs = Tensor::empty({kN * sizeof(gsplat_lfs::VisibleSplat)}, Device::CUDA, DataType::UInt8);
            Tensor d_nnz = Tensor::zeros({1}, Device::CUDA, DataType::Int32);

            gsplat_lfs::projection_ut_3dgs_compact(
                d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(), d_opac.ptr<float>(),
                d_vm0.ptr<float>(), vm1_ptr, d_K.ptr<float>(),
                kN, kW, kH, kEps2d, kNear, kFar, 0.0f, true,
                ::CameraModelType::PINHOLE, ut, tc.rs, nullptr, nullptr, nullptr,
                kN, d_vis_gids.ptr<int32_t>(), d_radii.ptr<int32_t>(), d_means2d.ptr<float>(),
                d_depths.ptr<float>(), d_conics.ptr<float>(), d_comp.ptr<float>(), d_dil.ptr<float>(),
                reinterpret_cast<gsplat_lfs::VisibleSplat*>(d_vs.data_ptr()),
                reinterpret_cast<uint32_t*>(d_nnz.ptr<int32_t>()), nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const uint32_t nnz = static_cast<uint32_t>(d_nnz.cpu().to_vector_int()[0]);
            ASSERT_GT(nnz, 16u) << tc.name;

            const uint32_t cstride = gsplat_lfs::splat_color_stride_for_channels(tc.cdim);
            std::vector<float> h_colors(static_cast<size_t>(nnz) * cstride, 0.0f);
            for (uint32_t v = 0; v < nnz; ++v) {
                h_colors[v * cstride + 0] = u_col(rng);
                h_colors[v * cstride + 1] = u_col(rng);
                h_colors[v * cstride + 2] = u_col(rng);
                if (tc.cdim == 8u) {
                    h_colors[v * cstride + 3] = 0.0f;
                    h_colors[v * cstride + 4] = 0.0f;
                    h_colors[v * cstride + 5] = -1.0f;
                }
            }
            const Tensor d_colors = Tensor::from_vector(h_colors, {nnz, cstride}, Device::CUDA);
            Tensor d_tpg = Tensor::zeros({nnz}, Device::CUDA, DataType::Int32);
            Tensor d_offsets = Tensor::zeros({kTileW * kTileH + 1u}, Device::CUDA, DataType::Int32);
            const auto isect = gsplat_lfs::intersect_tile(
                d_means2d.ptr<float>(), d_radii.ptr<int32_t>(), d_depths.ptr<float>(),
                nullptr, nullptr, 1u, nnz, kTileSize, kTileW, kTileH, true,
                d_tpg.ptr<int32_t>(), nullptr, d_offsets.ptr<int32_t>(), {}, d_conics.ptr<float>(), nullptr);
            ASSERT_GT(isect.n_sort, 0) << tc.name;

            Tensor d_ren = Tensor::zeros({tc.cdim, kH, kW}, Device::CUDA);
            Tensor d_alpha = Tensor::zeros({kH, kW}, Device::CUDA);
            Tensor d_lid = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Int32);
            Tensor d_med = Tensor::zeros({kH, kW}, Device::CUDA);
            Tensor d_mid = Tensor::full({kH, kW}, -1.0f, Device::CUDA).to(DataType::Int32);
            Tensor d_mdel = Tensor::zeros({kH, kW}, Device::CUDA);
            gsplat_lfs::ScreenFootprint fp{};
            fp.means2d = d_means2d.ptr<float>();
            fp.conics = d_conics.ptr<float>();
            fp.radii = d_radii.ptr<int32_t>();
            fp.tile_keys32 = isect.isect_keys32;
            fp.tile_order = isect.tile_order;

            const auto* vs_ptr = reinterpret_cast<const gsplat_lfs::VisibleSplat*>(d_vs.data_ptr());
            gsplat_lfs::rasterize_to_pixels_from_world_3dgs_fwd(
                d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(),
                d_colors.ptr<float>(), d_opac.ptr<float>(), nullptr, nullptr, nullptr,
                d_comp.ptr<float>(), d_dil.ptr<float>(),
                1u, kN, static_cast<uint32_t>(isect.n_sort), tc.cdim, kW, kH, kTileSize,
                d_vm0.ptr<float>(), vm1_ptr, d_K.ptr<float>(),
                ::CameraModelType::PINHOLE, ut, tc.rs, nullptr, nullptr, nullptr,
                d_offsets.ptr<int32_t>(), isect.flatten_ids,
                d_ren.ptr<float>(), d_alpha.ptr<float>(), d_lid.ptr<int32_t>(),
                nullptr, {}, d_med.ptr<float>(), fp, d_mid.ptr<int32_t>(), d_mdel.ptr<float>(),
                d_vis_gids.ptr<int32_t>(), 0.0f, vs_ptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            std::uniform_real_distribution<float> u_g(-0.25f, 0.25f);
            std::vector<float> h_vr(static_cast<size_t>(tc.cdim) * kH * kW);
            std::vector<float> h_va(static_cast<size_t>(kH) * kW);
            std::vector<float> h_err(static_cast<size_t>(kH) * kW);
            std::vector<uint16_t> h_edge_f16(static_cast<size_t>(kH) * kW);
            std::vector<float> h_cvw(static_cast<size_t>(kH) * kW, 1.0f);
            for (float& v : h_vr) v = u_g(rng);
            for (float& v : h_va) v = u_g(rng);
            for (size_t p = 0; p < kH * kW; ++p) {
                h_err[p] = 0.05f + 0.01f * static_cast<float>(p % 7);
                const __half h = __float2half(0.25f + 0.05f * static_cast<float>(p % 5));
                std::memcpy(&h_edge_f16[p], &h, sizeof(uint16_t));
            }
            const Tensor d_vr = Tensor::from_vector(h_vr, {tc.cdim, kH, kW}, Device::CUDA);
            const Tensor d_va = Tensor::from_vector(h_va, {kH, kW}, Device::CUDA);
            const Tensor d_err = Tensor::from_vector(h_err, {kH, kW}, Device::CUDA);
            Tensor d_edge_f16 = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float16);
            ASSERT_EQ(cudaMemcpy(d_edge_f16.data_ptr(), h_edge_f16.data(), h_edge_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), cudaSuccess);
            const Tensor d_cvw = Tensor::from_vector(h_cvw, {kH, kW}, Device::CUDA);
            const Tensor d_cvsum = Tensor::from_vector({static_cast<float>(kH * kW)}, {1}, Device::CUDA);
            const Tensor d_vmed = Tensor::full({kH, kW}, 0.12f, Device::CUDA);
            const Tensor d_fslim = Tensor::full({kH, kW}, 4.5f, Device::CUDA);
            const Tensor d_fsw = Tensor::full({kH, kW}, 0.06f, Device::CUDA);
            const Tensor d_vdvo = Tensor::full({kH, kW}, 0.04f, Device::CUDA);

            struct Outputs {
                Tensor vm, vq, vs, vc, vo, dw, de, es, bp;
            };
            auto run_bwd = [&](const bool use_aos, Outputs& out) {
                out.vm = Tensor::zeros({kN, 3}, Device::CUDA);
                out.vq = Tensor::zeros({kN, 4}, Device::CUDA);
                out.vs = Tensor::zeros({kN, 3}, Device::CUDA);
                out.vc = tc.overwrite_vc
                             ? (use_aos ? Tensor::full({nnz, cstride}, std::numeric_limits<float>::quiet_NaN(), Device::CUDA)
                                        : Tensor::zeros({nnz, cstride}, Device::CUDA))
                             : Tensor::full({nnz, cstride}, 0.375f, Device::CUDA);
                out.vo = Tensor::zeros({kN}, Device::CUDA);
                out.dw = Tensor::zeros({kN}, Device::CUDA);
                out.de = Tensor::zeros({kN}, Device::CUDA);
                out.es = Tensor::zeros({kN}, Device::CUDA);
                out.bp = Tensor::zeros({kN}, Device::CUDA);

                gsplat_lfs::ExtraDepthBwd ed{};
                if (tc.cdim == 8u) {
                    ed.v_median_depth = d_vmed.ptr<float>();
                    ed.median_ids = d_mid.ptr<int32_t>();
                    ed.median_deltas = d_mdel.ptr<float>();
                    ed.free_space_limit = d_fslim.ptr<float>();
                    ed.free_space_weight = d_fsw.ptr<float>();
                    ed.v_depth_value_only = d_vdvo.ptr<float>();
                    ed.value_only_normal_grad = true;
                    ed.value_only_median_alpha = true;
                }
                gsplat_lfs::ColorVarianceRender cv{};
                cv.render_colors = d_ren.ptr<float>();
                cv.pixel_weight = d_cvw.ptr<float>();
                cv.pixel_weight_sum = d_cvsum.ptr<float>();
                cv.weight = 0.08f;

                Tensor d_aos;
                gsplat_lfs::CompactVjpGradBuf cvjp{};
                if (use_aos) {
                    d_aos = Tensor::zeros({static_cast<size_t>(nnz) * sizeof(gsplat_lfs::CompactVjpLine)}, Device::CUDA, DataType::UInt8);
                    cvjp.nnz = nnz;
                    cvjp.aos = reinterpret_cast<gsplat_lfs::CompactVjpLine*>(d_aos.data_ptr());
                }

                gsplat_lfs::rasterize_to_pixels_from_world_3dgs_bwd(
                    d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(),
                    d_colors.ptr<float>(), d_opac.ptr<float>(), nullptr, nullptr, nullptr,
                    d_comp.ptr<float>(), d_dil.ptr<float>(),
                    1u, kN, static_cast<uint32_t>(isect.n_sort), tc.cdim, kW, kH, kTileSize,
                    d_vm0.ptr<float>(), vm1_ptr, d_K.ptr<float>(),
                    ::CameraModelType::PINHOLE, ut, tc.rs, nullptr, nullptr, nullptr,
                    d_offsets.ptr<int32_t>(), isect.flatten_ids,
                    d_alpha.ptr<float>(), d_lid.ptr<int32_t>(),
                    d_vr.ptr<float>(), d_va.ptr<float>(),
                    out.vm.ptr<float>(), out.vq.ptr<float>(), out.vs.ptr<float>(),
                    out.vc.ptr<float>(), out.vo.ptr<float>(),
                    out.dw.ptr<float>(), out.de.ptr<float>(), d_err.ptr<float>(),
                    d_edge_f16.data_ptr(), out.es.ptr<float>(),
                    nullptr, {}, fp, cv, out.bp.ptr<float>(), {}, true, ed,
                    d_vis_gids.ptr<int32_t>(), vs_ptr, cvjp);

                if (use_aos) {
                    const bool gs_flag = (tc.rs == ::ShutterType::GLOBAL && tc.vm1 == nullptr);
                    gsplat_lfs::launch_visible_splat_aos_vjp_scatter_kernel(
                        vs_ptr, d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(), d_opac.ptr<float>(),
                        d_comp.ptr<float>(), d_dil.ptr<float>(), d_vis_gids.ptr<int32_t>(),
                        d_vm0.ptr<float>(), gs_flag, tc.cdim, cvjp,
                        out.vm.ptr<float>(), out.vq.ptr<float>(), out.vs.ptr<float>(),
                        out.vc.ptr<float>(), out.vo.ptr<float>(),
                        out.dw.ptr<float>(), out.de.ptr<float>(), out.es.ptr<float>(), out.bp.ptr<float>(),
                        tc.overwrite_vc, nullptr);
                }
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            };

            Outputs ref{}, micro{};
            run_bwd(false, ref);
            run_bwd(true, micro);

            const auto h_vm0 = ref.vm.cpu().to_vector();
            auto check_field = [&](const Tensor& a, const Tensor& b, const char* lbl,
                                   const uint32_t stride, const float vm_cond, const bool require_nonzero) {
                const auto va = a.cpu().to_vector();
                const auto vb = b.cpu().to_vector();
                ASSERT_EQ(va.size(), vb.size());
                float peak = 0.0f;
                for (size_t i = 0; i < va.size(); ++i) {
                    ASSERT_TRUE(std::isfinite(vb[i])) << tc.name << " " << lbl << "[" << i << "]";
                    peak = std::max(peak, std::fabs(va[i]));
                    float cond = std::max(1.0f, std::fabs(va[i]));
                    if (vm_cond > 0.0f) {
                        const size_t g = i / stride;
                        const float vmn = std::sqrt(h_vm0[g * 3] * h_vm0[g * 3] + h_vm0[g * 3 + 1] * h_vm0[g * 3 + 1] + h_vm0[g * 3 + 2] * h_vm0[g * 3 + 2]);
                        cond = std::max(cond, vm_cond * vmn);
                    }
                    EXPECT_NEAR(vb[i], va[i], 2e-5f * cond) << tc.name << " " << lbl << "[" << i << "]";
                }
                if (require_nonzero) {
                    EXPECT_GT(peak, 1e-4f) << tc.name << " " << lbl << " unexpectedly zero";
                }
            };
            check_field(ref.vm, micro.vm, "v_means", 3u, 0.0f, true);
            check_field(ref.vq, micro.vq, "v_quats", 4u, 0.75f, true);
            check_field(ref.vs, micro.vs, "v_scales", 3u, 0.5f, true);
            check_field(ref.vc, micro.vc, "v_colors", cstride, 0.0f, true);
            check_field(ref.vo, micro.vo, "v_opacities", 1u, 0.0f, true);
            check_field(ref.dw, micro.dw, "dens_w", 1u, 0.0f, true);
            check_field(ref.de, micro.de, "dens_e", 1u, 0.0f, true);
            check_field(ref.es, micro.es, "edge_score", 1u, 0.0f, true);
            check_field(ref.bp, micro.bp, "blend_peak", 1u, 0.0f, true);
        }
    }

    TEST(Phase1PerfTest, Wave2FusedVisibleSplatFeaturesMatchesFourKernelBaseline) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;

        constexpr uint32_t kN = 256;
        constexpr uint32_t kNnz = 96;
        constexpr uint32_t kSbLobes = 2;

        std::mt19937 rng(202612202u);
        std::uniform_real_distribution<float> u(-2.0f, 2.0f);
        std::vector<float> h_means(kN * 3), h_quats(kN * 4), h_scales(kN * 3), h_sh0(kN * 3);
        std::vector<float> h_sb(kN * kSbLobes * 6);
        for (uint32_t i = 0; i < kN; ++i) {
            h_means[i * 3 + 0] = u(rng);
            h_means[i * 3 + 1] = u(rng);
            h_means[i * 3 + 2] = 3.0f + std::fabs(u(rng));
            float q0 = u(rng), q1 = u(rng), q2 = u(rng), q3 = u(rng);
            const float qn = std::sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) + 1e-6f;
            h_quats[i * 4 + 0] = q0 / qn;
            h_quats[i * 4 + 1] = q1 / qn;
            h_quats[i * 4 + 2] = q2 / qn;
            h_quats[i * 4 + 3] = q3 / qn;
            h_scales[i * 3 + 0] = -3.0f + 0.5f * u(rng);
            h_scales[i * 3 + 1] = -2.5f + 0.5f * u(rng);
            h_scales[i * 3 + 2] = -2.0f + 0.5f * u(rng);
            h_sh0[i * 3 + 0] = 0.4f * u(rng);
            h_sh0[i * 3 + 1] = 0.4f * u(rng);
            h_sh0[i * 3 + 2] = 0.4f * u(rng);
            for (uint32_t l = 0; l < kSbLobes; ++l) {
                const size_t off = (static_cast<size_t>(i) * kSbLobes + l) * 6;
                h_sb[off + 0] = 0.3f * u(rng);
                h_sb[off + 1] = 0.3f * u(rng);
                h_sb[off + 2] = 0.3f * u(rng);
                h_sb[off + 3] = 0.8f + 0.4f * u(rng);
                h_sb[off + 4] = u(rng);
                h_sb[off + 5] = 0.5f * u(rng);
            }
        }
        std::vector<int32_t> h_vis(kNnz), h_radii(kNnz * 2, 0);
        for (uint32_t v = 0; v < kNnz; ++v) {
            h_vis[v] = static_cast<int32_t>((v * 7u + 3u) % kN);
            h_radii[v * 2 + 0] = (v % 9 == 0) ? 0 : 4;
            h_radii[v * 2 + 1] = (v % 9 == 0) ? 0 : 4;
        }
        const Tensor d_means = Tensor::from_vector(h_means, {kN, 3}, Device::CUDA);
        const Tensor d_quats = Tensor::from_vector(h_quats, {kN, 4}, Device::CUDA);
        const Tensor d_scales = Tensor::from_vector(h_scales, {kN, 3}, Device::CUDA);
        const Tensor d_sh0 = Tensor::from_vector(h_sh0, {kN, 3}, Device::CUDA);
        const Tensor d_sb = Tensor::from_vector(h_sb, {kN, kSbLobes * 6}, Device::CUDA).to(DataType::Float16);
        const Tensor d_vis = Tensor::from_vector(h_vis, {kNnz}, Device::CUDA);
        const Tensor d_radii = Tensor::from_vector(h_radii, {kNnz, 2}, Device::CUDA);
        const Tensor d_vm = Tensor::from_vector(
            {0.8660254f, -0.5f, 0.0f, 0.3f,
             0.5f, 0.8660254f, 0.0f, -0.2f,
             0.0f, 0.0f, 1.0f, 1.1f,
             0.0f, 0.0f, 0.0f, 1.0f},
            {4, 4}, Device::CUDA);

        for (const uint32_t ch : {3u, 4u, 8u}) {
            const uint32_t cstride = gsplat_lfs::splat_color_stride_for_channels(ch);
            for (const bool use_sb : {false, true}) {
                Tensor dirs_ref = Tensor::zeros({kNnz, 3}, Device::CUDA);
                Tensor col_ref = Tensor::zeros({kNnz, cstride}, Device::CUDA);
                if (use_sb) {
                    gsplat_lfs::compute_view_dirs(d_means.ptr<float>(), d_vm.ptr<float>(), 1u, kNnz,
                                                  dirs_ref.ptr<float>(), nullptr, d_vis.ptr<int32_t>());
                }
                gsplat_lfs::spherical_harmonics_streamed_fwd(
                    0u, use_sb ? dirs_ref.ptr<float>() : nullptr, d_sh0.ptr<float>(), {},
                    1u, kNnz, col_ref.ptr<float>(), cstride, nullptr, d_radii.ptr<int32_t>(), d_vis.ptr<int32_t>());
                if (use_sb) {
                    gsplat_lfs::launch_spherical_beta_add_fwd_kernel(
                        dirs_ref.ptr<float>(), d_sb.ptr<__half>(), d_radii.ptr<int32_t>(),
                        kSbLobes, 1u, kNnz, cstride, col_ref.ptr<float>(), nullptr, d_vis.ptr<int32_t>());
                }
                if (ch >= 4u) {
                    gsplat_lfs::geometry_features_fwd(
                        d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(),
                        d_vm.ptr<float>(), col_ref.ptr<float>(), kNnz, 1u, ch,
                        ::CameraModelType::FISHEYE, nullptr, d_radii.ptr<int32_t>(), d_vis.ptr<int32_t>());
                }

                Tensor dirs_fused = Tensor::zeros({kNnz, 3}, Device::CUDA);
                Tensor col_fused = Tensor::full({kNnz, cstride}, -99.0f, Device::CUDA);
                gsplat_lfs::eval_visible_splat_features_fwd(
                    d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(),
                    d_sh0.ptr<float>(), use_sb ? d_sb.ptr<__half>() : nullptr, use_sb ? kSbLobes : 0u,
                    d_vm.ptr<float>(), d_radii.ptr<int32_t>(), d_vis.ptr<int32_t>(),
                    kNnz, ch, use_sb ? dirs_fused.ptr<float>() : nullptr, col_fused.ptr<float>(), nullptr);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

                const auto c0 = col_ref.cpu().to_vector();
                const auto c1 = col_fused.cpu().to_vector();
                for (uint32_t v = 0; v < kNnz; ++v) {
                    if (h_radii[v * 2] <= 0 || h_radii[v * 2 + 1] <= 0)
                        continue;
                    for (uint32_t k = 0; k < cstride; ++k) {
                        const size_t idx = static_cast<size_t>(v) * cstride + k;
                        EXPECT_NEAR(c1[idx], c0[idx], 1e-5f * std::max(1.0f, std::fabs(c0[idx])))
                            << "ch=" << ch << " sb=" << use_sb << " v=" << v << " k=" << k;
                    }
                }
                if (use_sb) {
                    const auto d0 = dirs_ref.cpu().to_vector();
                    const auto d1 = dirs_fused.cpu().to_vector();
                    for (uint32_t v = 0; v < kNnz; ++v) {
                        if (h_radii[v * 2] <= 0 || h_radii[v * 2 + 1] <= 0)
                            continue;
                        for (uint32_t k = 0; k < 3; ++k) {
                            const size_t idx = static_cast<size_t>(v) * 3 + k;
                            EXPECT_NEAR(d1[idx], d0[idx], 1e-6f);
                        }
                    }
                }
            }
        }
    }

    TEST(Phase1PerfTest, Wave3BilateralAndPpispDualBackwardMatchesReference) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        constexpr size_t kH = 48;
        constexpr size_t kW = 64;
        constexpr size_t kHW = kH * kW;
        std::mt19937 rng(202612203u);
        std::uniform_real_distribution<float> u_rgb(-0.15f, 1.15f);
        std::uniform_real_distribution<float> u_grad(-0.4f, 0.4f);
        std::uniform_real_distribution<float> u_p(-0.25f, 0.25f);

        std::vector<float> h_rgb(3 * kHW), h_main(3 * kHW), h_aux(3 * kHW), h_guide(kHW);
        for (size_t i = 0; i < 3 * kHW; ++i) {
            h_rgb[i] = u_rgb(rng);
            h_main[i] = u_grad(rng);
            h_aux[i] = u_grad(rng);
        }
        // Explicitly cover all 4 (main_nz, aux_nz) combinations across pixels
        for (size_t p = 0; p < kHW; ++p) {
            h_guide[p] = static_cast<float>(p % 29) / 28.0f;
            if (p % 11 == 0) {
                h_main[p] = h_main[kHW + p] = h_main[2 * kHW + p] = 0.0f;
            } else if (p % 11 == 1) {
                h_aux[p] = h_aux[kHW + p] = h_aux[2 * kHW + p] = 0.0f;
            } else if (p % 11 == 2) {
                h_main[p] = h_main[kHW + p] = h_main[2 * kHW + p] = 0.0f;
                h_aux[p] = h_aux[kHW + p] = h_aux[2 * kHW + p] = 0.0f;
            }
        }
        const Tensor rgb = Tensor::from_vector(h_rgb, {3, kH, kW}, Device::CUDA);
        const Tensor guide = Tensor::from_vector(h_guide, {kH, kW}, Device::CUDA);

        // 1) BilateralGrid::backward_dual_in_place (add_aux_to_main = false and true)
        BilateralGrid bg(2, 6, 5, 4, 100);
        {
            auto& g_host = bg.grids();
            float* gp = g_host.ptr<float>();
            for (size_t i = 0; i < g_host.numel(); ++i)
                gp[i] = u_p(rng);
        }
        for (const bool add_aux : {false, true}) {
            Tensor m_ref = Tensor::from_vector(h_main, {3, kH, kW}, Device::CUDA);
            Tensor a_ref = Tensor::from_vector(h_aux, {3, kH, kW}, Device::CUDA);
            bg.backward_in_place(rgb, m_ref, 1, guide);
            const Tensor gg_ref = bg.grad_slice().clone();
            bg.backward_rgb_only_in_place(rgb, a_ref, 1, guide);
            if (add_aux)
                m_ref.add_(a_ref);

            Tensor m_dual = Tensor::from_vector(h_main, {3, kH, kW}, Device::CUDA);
            Tensor a_dual = Tensor::from_vector(h_aux, {3, kH, kW}, Device::CUDA);
            bg.backward_dual_in_place(rgb, m_dual, a_dual, 1, guide, add_aux);
            const Tensor gg_dual = bg.grad_slice().clone();
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            const auto check_near = [&](const Tensor& t0, const Tensor& t1, const char* lbl) {
                const auto v0 = t0.cpu().to_vector();
                const auto v1 = t1.cpu().to_vector();
                ASSERT_EQ(v0.size(), v1.size());
                for (size_t i = 0; i < v0.size(); ++i) {
                    EXPECT_NEAR(v1[i], v0[i], 2e-5f * std::max(1.0f, std::fabs(v0[i])))
                        << lbl << " add_aux=" << add_aux << " idx=" << i;
                }
            };
            check_near(gg_ref, gg_dual, "bilat_grad_grid");
            check_near(m_ref, m_dual, "bilat_main_grad");
            if (!add_aux)
                check_near(a_ref, a_dual, "bilat_aux_grad");
        }

        // 2) PPISP::backward_dual_in_place across all 4 (clamp_main, clamp_aux) combinations
        PPISP ppisp(100);
        ppisp.register_frame(10, 1);
        ppisp.register_frame(20, 2);
        ppisp.finalize();
        {
            std::vector<float> h_exp = {0.18f, -0.22f};
            std::vector<float> h_col(16);
            std::vector<float> h_vig(30);
            for (float& v : h_col) v = u_p(rng);
            for (size_t i = 0; i < h_vig.size(); ++i) h_vig[i] = (i % 5 < 2) ? 0.03f * u_p(rng) : -0.15f * std::fabs(u_p(rng));
            ASSERT_EQ(cudaMemcpy(ppisp.exposure_params().data_ptr(), h_exp.data(), h_exp.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(ppisp.color_params().data_ptr(), h_col.data(), h_col.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(ppisp.vignetting_params().data_ptr(), h_vig.data(), h_vig.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        }
        for (const bool cm : {true, false}) {
            for (const bool ca : {false, true}) {
                ppisp.zero_grad();
                Tensor m_ref = Tensor::from_vector(h_main, {3, kH, kW}, Device::CUDA);
                Tensor a_ref = Tensor::from_vector(h_aux, {3, kH, kW}, Device::CUDA);
                ppisp.backward_in_place(rgb, m_ref, 2, 20, cm);
                const Tensor ge_before = ppisp.exposure_grad().clone();
                const Tensor gc_before = ppisp.color_grad().clone();
                const Tensor gv_before = ppisp.vignetting_grad().clone();
                ppisp.backward_rgb_only_in_place(rgb, a_ref, 2, 20, ca);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                // Verify backward_rgb_only_in_place left parameter gradients strictly untouched
                EXPECT_EQ(ppisp.exposure_grad().cpu().to_vector(), ge_before.cpu().to_vector());
                EXPECT_EQ(ppisp.color_grad().cpu().to_vector(), gc_before.cpu().to_vector());
                EXPECT_EQ(ppisp.vignetting_grad().cpu().to_vector(), gv_before.cpu().to_vector());

                ppisp.zero_grad();
                Tensor m_dual = Tensor::from_vector(h_main, {3, kH, kW}, Device::CUDA);
                Tensor a_dual = Tensor::from_vector(h_aux, {3, kH, kW}, Device::CUDA);
                ppisp.backward_dual_in_place(rgb, m_dual, a_dual, 2, 20, cm, ca);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

                const auto check_p = [&](const Tensor& t0, const Tensor& t1, const char* lbl, const float tol) {
                    const auto v0 = t0.cpu().to_vector();
                    const auto v1 = t1.cpu().to_vector();
                    ASSERT_EQ(v0.size(), v1.size());
                    for (size_t i = 0; i < v0.size(); ++i) {
                        EXPECT_NEAR(v1[i], v0[i], tol * std::max(1.0f, std::fabs(v0[i])))
                            << lbl << " cm=" << cm << " ca=" << ca << " i=" << i;
                    }
                };
                check_p(m_ref, m_dual, "ppisp_main_grad", 1e-5f);
                check_p(a_ref, a_dual, "ppisp_aux_grad", 1e-5f);
                check_p(ge_before, ppisp.exposure_grad(), "ppisp_exp_grad", 2e-5f);
                check_p(gc_before, ppisp.color_grad(), "ppisp_col_grad", 2e-5f);
                check_p(gv_before, ppisp.vignetting_grad(), "ppisp_vig_grad", 2e-5f);
            }
        }
    }

    TEST(Phase1PerfTest, Wave4FusedMrnfPostBackwardSparseMatchesThreeKernels) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training::mrnf_strategy;

        constexpr size_t kN = 515; // Non-multiple of 4 to also exercise tail of noise_vec4
        std::vector<int32_t> h_vis;
        for (int32_t i = 1; i < static_cast<int32_t>(kN); i += 3)
            h_vis.push_back(i);
        h_vis.push_back(-1); // invalid negative entry must be ignored
        const Tensor vis = Tensor::from_vector(h_vis, {h_vis.size()}, Device::CUDA);

        std::mt19937 rng(202612204u);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);

        for (const bool clear_peak : {false, true}) {
            std::vector<float> h_rw(kN), h_di(4 * kN), h_cv(kN), h_sp(kN), h_pk(kN), h_rnd(kN), h_rc(kN);
            for (size_t i = 0; i < kN; ++i) {
                h_rw[i] = u(rng);
                h_di[i] = u(rng);
                h_di[kN + i] = (i % 2 == 0) ? u(rng) : 0.0f;
                h_di[2 * kN + i] = u(rng);
                h_di[3 * kN + i] = static_cast<float>(i % 5);
                h_cv[i] = static_cast<float>(i % 4);
                h_sp[i] = (i % 3 == 1) ? (0.1f + 0.8f * u(rng)) : 0.0f;
                h_pk[i] = 0.2f * u(rng);
                h_rnd[i] = static_cast<float>(i % 10);
                h_rc[i] = static_cast<float>(i % 7);
            }
            auto mk = [&](const std::vector<float>& v, TensorShape sh) { return Tensor::from_vector(v, sh, Device::CUDA); };
            auto mk16 = [&](const std::vector<float>& v, TensorShape sh) {
                return Tensor::from_vector(v, sh, Device::CUDA).to(DataType::Float16);
            };
            Tensor rw0 = mk(h_rw, {kN}), rw1 = mk(h_rw, {kN});
            Tensor di0 = mk(h_di, {4, kN}), di1 = mk(h_di, {4, kN});
            Tensor cv0 = mk16(h_cv, {kN}), cv1 = mk16(h_cv, {kN});
            Tensor sp0 = mk(h_sp, {kN}), sp1 = mk(h_sp, {kN});
            Tensor pk0 = mk16(h_pk, {kN}), pk1 = mk16(h_pk, {kN});
            Tensor rnd0 = mk16(h_rnd, {kN}), rnd1 = mk16(h_rnd, {kN});
            Tensor rc0 = mk16(h_rc, {kN}), rc1 = mk16(h_rc, {kN});

            constexpr float kInvScale = 1.25f;
            launch_fold_densification_error_view_sum_and_zero_sparse(
                rw0.ptr<float>(), di0.ptr<float>(), kN, vis.ptr<int32_t>(), vis.numel(), cv0.ptr<__half>());
            launch_blend_peak_update_sparse(
                sp0.ptr<float>(), pk0.ptr<__half>(), rnd0.ptr<__half>(), kInvScale, kN,
                vis.ptr<int32_t>(), vis.numel(), nullptr, rc0.ptr<__half>(), clear_peak);

            MrnfPostBackwardSparseArgs args{};
            args.N = kN;
            args.vis_gids = vis.ptr<int32_t>();
            args.vis_count = vis.numel();
            args.refine_weight = rw1.ptr<float>();
            args.densification_info = di1.ptr<float>();
            args.coverage_views = cv1.ptr<__half>();
            args.step_blend_peak = sp1.ptr<float>();
            args.blend_peak = pk1.ptr<__half>();
            args.renders = rnd1.ptr<__half>();
            args.rendered_count = rc1.ptr<__half>();
            args.blend_peak_inv_scale = kInvScale;
            args.clear_step_peak = clear_peak;
            launch_mrnf_post_backward_sparse(args, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            EXPECT_EQ(rw1.cpu().to_vector(), rw0.cpu().to_vector());
            EXPECT_EQ(di1.cpu().to_vector(), di0.cpu().to_vector());
            EXPECT_EQ(cv1.cpu().to_vector(), cv0.cpu().to_vector());
            EXPECT_EQ(sp1.cpu().to_vector(), sp0.cpu().to_vector());
            EXPECT_EQ(pk1.cpu().to_vector(), pk0.cpu().to_vector());
            EXPECT_EQ(rnd1.cpu().to_vector(), rnd0.cpu().to_vector());
            EXPECT_EQ(rc1.cpu().to_vector(), rc0.cpu().to_vector());
        }

        // Vectorized mrnf_noise_injection (aligned vec4 vs unaligned +1 float offset scalar fallback)
        std::vector<float> h_means_pad((kN + 1) * 3, 0.0f);
        std::vector<float> h_op_pad(kN + 1, 0.0f);
        std::vector<float> h_vis_pad(kN + 1, 1.0f);
        for (size_t i = 0; i < kN; ++i) {
            h_op_pad[i] = (i % 7 == 0) ? -4.5f : 2.5f; // sparse low-opacity splats receive noise
            h_vis_pad[i] = (i % 2 == 0) ? 1.0f : 0.0f;
            h_op_pad[i + 1] = h_op_pad[i];
        }
        std::vector<float> h_op_aligned(h_op_pad.begin(), h_op_pad.begin() + kN);
        std::vector<float> h_op_shifted(kN + 1, 0.0f);
        for (size_t i = 0; i < kN; ++i) h_op_shifted[i + 1] = h_op_aligned[i];
        Tensor m_vec = Tensor::zeros({kN, 3}, Device::CUDA);
        Tensor m_scl = Tensor::zeros({kN, 3}, Device::CUDA);
        const Tensor op_vec = Tensor::from_vector(h_op_aligned, {kN}, Device::CUDA);
        const Tensor op_shf = Tensor::from_vector(h_op_shifted, {kN + 1}, Device::CUDA);
        const Tensor vis_c = Tensor::from_vector(std::vector<float>(h_vis_pad.begin(), h_vis_pad.begin() + kN), {kN}, Device::CUDA);

        launch_mrnf_noise_injection(m_vec.ptr<float>(), op_vec.ptr<float>(), vis_c.ptr<float>(), 1e-4f, 5e5f, 0.05f, kN, 12345ULL);
        launch_mrnf_noise_injection(m_scl.ptr<float>(), op_shf.ptr<float>() + 1, vis_c.ptr<float>(), 1e-4f, 5e5f, 0.05f, kN, 12345ULL);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto mv0 = m_vec.cpu().to_vector();
        const auto mv1 = m_scl.cpu().to_vector();
        EXPECT_EQ(mv0, mv1);
        float max_noise = 0.0f;
        for (float v : mv0) max_noise = std::max(max_noise, std::fabs(v));
        EXPECT_GT(max_noise, 1e-6f);
    }

    TEST(Phase1PerfTest, Wave5BlurTolerantSameInputAndCalibrationCorrectionParity) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        // 1) blur_tolerant_loss SameInput (xc == xr) vs cloned distinct raw tensor (xc != xr)
        constexpr size_t kH = 40;
        constexpr size_t kW = 48;
        std::mt19937 rng(202612205u);
        std::uniform_real_distribution<float> u01(0.05f, 0.95f);
        std::vector<float> h_img(3 * kH * kW), h_gt(3 * kH * kW), h_w(kH * kW);
        for (size_t i = 0; i < 3 * kH * kW; ++i) {
            h_img[i] = u01(rng);
            h_gt[i] = u01(rng);
        }
        for (size_t i = 0; i < kH * kW; ++i) {
            h_w[i] = (i % 13 == 0) ? 0.0f : 1.0f;
        }
        const Tensor img = Tensor::from_vector(h_img, {1, 3, kH, kW}, Device::CUDA);
        const Tensor img_clone = img.clone();
        const Tensor gt = Tensor::from_vector(h_gt, {1, 3, kH, kW}, Device::CUDA);
        const Tensor mask = Tensor::from_vector(h_w, {kH, kW}, Device::CUDA);

        for (const bool masked : {false, true}) {
            for (const float sigma : {0.5f, 1.0f, 1.5f}) {
                kernels::LossWorkspaceArena arena_same, arena_sep;
                const auto res_same = kernels::blur_tolerant_loss(
                    img, Tensor{}, gt, masked ? mask : Tensor{}, 0.2f, sigma, arena_same);
                const auto res_sep = kernels::blur_tolerant_loss(
                    img, img_clone, gt, masked ? mask : Tensor{}, 0.2f, sigma, arena_sep);
                ASSERT_TRUE(res_sep.raw.has_value());
                ASSERT_TRUE(res_sep.raw->precomputed.is_valid());
                Tensor grad_sep = res_sep.grad_corrected.clone();
                grad_sep.add_(res_sep.raw->precomputed);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

                const float l_same = res_same.loss.cpu().to_vector()[0];
                const float l_sep = res_sep.loss.cpu().to_vector()[0];
                EXPECT_NEAR(l_same, l_sep, 1e-6f) << "masked=" << masked << " sigma=" << sigma;

                const auto g0 = res_same.grad_corrected.cpu().to_vector();
                const auto g1 = grad_sep.cpu().to_vector();
                ASSERT_EQ(g0.size(), g1.size());
                for (size_t i = 0; i < g0.size(); ++i) {
                    EXPECT_NEAR(g0[i], g1[i], 2e-5f * std::max(1.0f, std::fabs(g1[i])))
                        << "masked=" << masked << " sigma=" << sigma << " i=" << i;
                }
            }
        }

        // 2) CalibrationCorrection warp (u8/f32, masked/unmasked) + follow (depth/normal) + accumulate/update
        CalibrationCorrection cc(2);
        // Set small non-zero displacement field so cubic interpolation & SMEM row path are exercised
        std::vector<float> h_field(cc.field().numel(), 0.0f);
        for (size_t i = 0; i < h_field.size(); ++i) {
            h_field[i] = (i % 2 == 0) ? 0.35f : -0.25f;
        }
        ASSERT_EQ(cudaMemcpy(cc.field().data_ptr(), h_field.data(), h_field.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);

        std::vector<uint8_t> h_u8(3 * kH * kW);
        std::vector<float> h_ren(3 * kH * kW), h_depth(kH * kW), h_norm(3 * kH * kW);
        std::vector<uint8_t> h_mask_u8(kH * kW, 255u);
        for (size_t i = 0; i < 3 * kH * kW; ++i) {
            h_u8[i] = static_cast<uint8_t>(20 + (i * 19) % 210);
            h_ren[i] = 0.5f;
        }
        for (size_t p = 0; p < kH * kW; ++p) {
            if (p % 17 == 0) h_mask_u8[p] = 0u;
            h_depth[p] = (p % 19 == 0) ? 0.0f : (2.0f + 0.01f * static_cast<float>(p % 100));
            const float nx = 0.2f, ny = -0.3f, nz = std::sqrt(1.0f - nx * nx - ny * ny);
            h_norm[p] = nx;
            h_norm[kH * kW + p] = ny;
            h_norm[2 * kH * kW + p] = nz;
        }
        Tensor photo_u8 = Tensor::empty({3, kH, kW}, Device::CUDA, DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(photo_u8.data_ptr(), h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice), cudaSuccess);
        const Tensor photo_f32 = photo_u8.to(DataType::Float32) * (1.0f / 255.0f);
        const Tensor ren = Tensor::from_vector(h_ren, {3, kH, kW}, Device::CUDA);
        Tensor mask_u8 = Tensor::empty({kH, kW}, Device::CUDA, DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(mask_u8.data_ptr(), h_mask_u8.data(), h_mask_u8.size(), cudaMemcpyHostToDevice), cudaSuccess);

        for (const bool with_mask : {false, true}) {
            Tensor m0 = with_mask ? mask_u8.clone() : Tensor{};
            Tensor m1 = with_mask ? mask_u8.clone() : Tensor{};
            Tensor s0, e0, s1, e1;
            const Tensor w_u8 = cc.warp(0, 1000.0f, 1000.0f, 0, 0, photo_u8, ren, m0, s0, e0, true, nullptr, false, false).clone();
            const Tensor w_f32 = cc.warp(0, 1000.0f, 1000.0f, 0, 0, photo_f32, ren, m1, s1, e1, true, nullptr, false, false).clone();
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto vu = w_u8.cpu().to_vector();
            const auto vf = w_f32.cpu().to_vector();
            for (size_t i = 0; i < vu.size(); ++i) {
                ASSERT_TRUE(std::isfinite(vu[i]));
                EXPECT_NEAR(vu[i], vf[i], 1e-5f) << "with_mask=" << with_mask << " i=" << i;
            }
        }

        const Tensor d_in = Tensor::from_vector(h_depth, {kH, kW}, Device::CUDA);
        const Tensor n_in = Tensor::from_vector(h_norm, {3, kH, kW}, Device::CUDA);
        const Tensor d_out = cc.follow(d_in, false);
        const Tensor n_out = cc.follow(n_in, true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto dv = d_out.cpu().to_vector();
        const auto nv = n_out.cpu().to_vector();
        size_t valid_normals = 0;
        for (size_t p = 0; p < kH * kW; ++p) {
            ASSERT_TRUE(std::isfinite(dv[p]));
            const float n0 = nv[p], n1 = nv[kH * kW + p], n2 = nv[2 * kH * kW + p];
            ASSERT_TRUE(std::isfinite(n0) && std::isfinite(n1) && std::isfinite(n2));
            const float len = std::sqrt(n0 * n0 + n1 * n1 + n2 * n2);
            if (len > 0.5f) {
                EXPECT_NEAR(len, 1.0f, 1e-5f);
                ++valid_normals;
            }
        }
        EXPECT_GT(valid_normals, kH * kW / 2);
    }

    TEST(Phase1PerfTest, BugFixesAndFusedKernelRegressions) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        // 1) CalibrationCorrection::follow exact-tap (zero displacement) invalid depth & normal filtering
        {
            constexpr int kH = 32;
            constexpr int kW = 32;
            CalibrationCorrection cc(1); // zero field -> exact integer tap (s.u == 0 && s.v == 0)
            const Tensor photo = Tensor::full({3, kH, kW}, 0.5f, Device::CUDA);
            const Tensor ren = Tensor::full({3, kH, kW}, 0.5f, Device::CUDA);
            Tensor m, s, e;
            (void)cc.warp(0, 500.0f, 500.0f, 0, 0, photo, ren, m, s, e, true, nullptr, false, false);

            std::vector<float> h_depth(kH * kW, 3.25f);
            h_depth[0] = 0.0f;
            h_depth[1] = -2.5f;
            h_depth[2] = std::numeric_limits<float>::quiet_NaN();
            h_depth[3] = std::numeric_limits<float>::infinity();

            std::vector<float> h_norm(3 * kH * kW, 0.0f);
            for (int p = 0; p < kH * kW; ++p) {
                h_norm[0 * kH * kW + p] = 3.0f; // unnormalized (3, 4, 0) -> must unit-normalize to (0.6, 0.8, 0)
                h_norm[1 * kH * kW + p] = 4.0f;
                h_norm[2 * kH * kW + p] = 0.0f;
            }
            // p=0: zero vector -> invalid (0,0,0)
            h_norm[0 * kH * kW + 0] = 0.0f;
            h_norm[1 * kH * kW + 0] = 0.0f;
            // p=1: tiny sub-threshold vector -> invalid (0,0,0)
            h_norm[0 * kH * kW + 1] = 1e-8f;
            h_norm[1 * kH * kW + 1] = 0.0f;
            // p=2: NaN normal -> invalid (0,0,0)
            h_norm[0 * kH * kW + 2] = std::numeric_limits<float>::quiet_NaN();
            h_norm[1 * kH * kW + 2] = 1.0f;

            const Tensor d_out = cc.follow(Tensor::from_vector(h_depth, {kH, kW}, Device::CUDA), false);
            const Tensor n_out = cc.follow(Tensor::from_vector(h_norm, {3, kH, kW}, Device::CUDA), true);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto dv = d_out.cpu().to_vector();
            const auto nv = n_out.cpu().to_vector();
            EXPECT_EQ(dv[0], 0.0f);
            EXPECT_EQ(dv[1], 0.0f);
            EXPECT_EQ(dv[2], 0.0f);
            EXPECT_EQ(dv[3], 0.0f);
            EXPECT_NEAR(dv[4], 3.25f, 1e-6f);
            for (int bad : {0, 1, 2}) {
                EXPECT_EQ(nv[0 * kH * kW + bad], 0.0f) << "bad normal p=" << bad;
                EXPECT_EQ(nv[1 * kH * kW + bad], 0.0f) << "bad normal p=" << bad;
                EXPECT_EQ(nv[2 * kH * kW + bad], 0.0f) << "bad normal p=" << bad;
            }
            EXPECT_NEAR(nv[0 * kH * kW + 4], 0.6f, 1e-5f);
            EXPECT_NEAR(nv[1 * kH * kW + 4], 0.8f, 1e-5f);
            EXPECT_NEAR(nv[2 * kH * kW + 4], 0.0f, 1e-5f);
        }

        // 2) PPISP backward partial-null param grad pointers + dual accum_params=false + mask_aux_lt_one
        {
            constexpr int kH = 32;
            constexpr int kW = 40;
            Tensor exp_p = Tensor::from_vector({0.15f}, {1}, Device::CUDA);
            Tensor vig_p = Tensor::zeros({1, 3, 5}, Device::CUDA);
            Tensor col_p = Tensor::zeros({1, 8}, Device::CUDA);
            std::vector<float> h_rgb(3 * kH * kW), h_gout(3 * kH * kW), h_aux(3 * kH * kW);
            for (int p = 0; p < kH * kW; ++p) {
                const bool bright = (p % 5 == 0);
                h_rgb[0 * kH * kW + p] = bright ? 1.2f : 0.35f;
                h_rgb[1 * kH * kW + p] = 0.45f;
                h_rgb[2 * kH * kW + p] = 0.55f;
                h_gout[0 * kH * kW + p] = 0.1f;
                h_gout[1 * kH * kW + p] = -0.05f;
                h_gout[2 * kH * kW + p] = 0.08f;
                h_aux[0 * kH * kW + p] = 0.25f;
                h_aux[1 * kH * kW + p] = -0.15f;
                h_aux[2 * kH * kW + p] = 0.20f;
            }
            const Tensor rgb = Tensor::from_vector(h_rgb, {3, kH, kW}, Device::CUDA);
            const Tensor gout = Tensor::from_vector(h_gout, {3, kH, kW}, Device::CUDA);

            Tensor g_exp_full = Tensor::zeros({1}, Device::CUDA);
            Tensor g_vig_full = Tensor::zeros({1, 3, 5}, Device::CUDA);
            Tensor g_col_full = Tensor::zeros({1, 8}, Device::CUDA);
            Tensor g_in_full = Tensor::zeros({3, kH, kW}, Device::CUDA);
            kernels::launch_ppisp_backward_chw(
                exp_p.ptr<float>(), vig_p.ptr<float>(), col_p.ptr<float>(),
                rgb.ptr<float>(), gout.ptr<float>(),
                g_exp_full.ptr<float>(), g_vig_full.ptr<float>(), g_col_full.ptr<float>(),
                g_in_full.ptr<float>(), kH, kW, 1, 1, 0, 0, nullptr, true);

            // Partial-null param grad pointers: only grad_exposure non-null.
            Tensor g_exp_part = Tensor::zeros({1}, Device::CUDA);
            Tensor g_in_part = Tensor::zeros({3, kH, kW}, Device::CUDA);
            kernels::launch_ppisp_backward_chw(
                exp_p.ptr<float>(), vig_p.ptr<float>(), col_p.ptr<float>(),
                rgb.ptr<float>(), gout.ptr<float>(),
                g_exp_part.ptr<float>(), nullptr, nullptr,
                g_in_part.ptr<float>(), kH, kW, 1, 1, 0, 0, nullptr, true);

            // Dual backward with all-null param grad pointers (accum_params=false) + mask_aux_lt_one=true.
            Tensor g_in_dual = Tensor::zeros({3, kH, kW}, Device::CUDA);
            Tensor aux_io = Tensor::from_vector(h_aux, {3, kH, kW}, Device::CUDA);
            kernels::launch_ppisp_backward_dual_chw(
                exp_p.ptr<float>(), vig_p.ptr<float>(), col_p.ptr<float>(),
                rgb.ptr<float>(), gout.ptr<float>(),
                nullptr, nullptr, nullptr,
                g_in_dual.ptr<float>(), aux_io.ptr<float>(),
                kH, kW, 1, 1, 0, 0, nullptr, true, false, true);

            // Reference oracle for mask_aux_lt_one=true: explicitly zero aux_in where rgb_in >= 1.0f, then run mask_aux_lt_one=false.
            std::vector<float> h_aux_masked = h_aux;
            for (size_t i = 0; i < h_aux_masked.size(); ++i) {
                if (!(h_rgb[i] < 1.0f)) {
                    h_aux_masked[i] = 0.0f;
                }
            }
            Tensor g_in_dual_ref = Tensor::zeros({3, kH, kW}, Device::CUDA);
            Tensor aux_ref = Tensor::from_vector(h_aux_masked, {3, kH, kW}, Device::CUDA);
            kernels::launch_ppisp_backward_dual_chw(
                exp_p.ptr<float>(), vig_p.ptr<float>(), col_p.ptr<float>(),
                rgb.ptr<float>(), gout.ptr<float>(),
                nullptr, nullptr, nullptr,
                g_in_dual_ref.ptr<float>(), aux_ref.ptr<float>(),
                kH, kW, 1, 1, 0, 0, nullptr, true, false, false);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            EXPECT_NEAR(g_exp_part.cpu().to_vector()[0], g_exp_full.cpu().to_vector()[0], 1e-5f);
            const auto gf = g_in_full.cpu().to_vector();
            const auto gp = g_in_part.cpu().to_vector();
            const auto gd = g_in_dual.cpu().to_vector();
            const auto ga = aux_io.cpu().to_vector();
            const auto gar = aux_ref.cpu().to_vector();
            for (size_t i = 0; i < gf.size(); ++i) {
                EXPECT_NEAR(gp[i], gf[i], 1e-6f);
                EXPECT_NEAR(gd[i], gf[i], 1e-6f);
                EXPECT_NEAR(ga[i], gar[i], 1e-6f) << "ppisp mask_aux_lt_one i=" << i;
            }
            // Bright pixels (p % 5 == 0) have rgb_in[0] = 1.2 >= 1.0 -> channel 0 aux suppressed to ~0 (not ~0.25).
            for (int p = 0; p < kH * kW; ++p) {
                if (p % 5 == 0) {
                    EXPECT_LT(std::fabs(ga[0 * kH * kW + p]), 1e-5f) << "p=" << p;
                    EXPECT_GT(std::fabs(ga[1 * kH * kW + p]), 0.1f) << "p=" << p;
                } else {
                    EXPECT_GT(std::fabs(ga[0 * kH * kW + p]), 0.1f) << "p=" << p;
                }
            }
        }

        // 3) Thread-local rasterizer cache release (including nnz_event) repeated safely
        {
            geosun::splat::training::release_gsplat_rasterizer_thread_local_caches();
            geosun::splat::training::release_gsplat_rasterizer_thread_local_caches();
            ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        }

        // 4) Fused BilateralGrid pair + CameraVeilingGlare forward & 3ch gather backward parity
        {
            constexpr int kH = 48;
            constexpr int kW = 64;
            BilateralGrid::Config cfg{};
            BilateralGrid g1(2, 8, 8, 4, 1000, cfg, BilateralGridParameterization::ExposureChroma);
            BilateralGrid g2(2, 8, 8, 4, 1000, cfg, BilateralGridParameterization::ExposureChroma);
            std::mt19937 rng(77);
            std::uniform_real_distribution<float> u(-0.15f, 0.15f);
            {
                auto& t1 = g1.grids();
                auto& t2 = g2.grids();
                float* p1 = t1.ptr<float>();
                float* p2 = t2.ptr<float>();
                for (size_t i = 0; i < t1.numel(); ++i) {
                    p1[i] += u(rng);
                    p2[i] += u(rng);
                }
            }
            CameraVeilingGlare::Config gcfg{};
            gcfg.height = 8;
            gcfg.width = 8;
            CameraVeilingGlare glare(2, 1000, gcfg);
            std::vector<float> h_glare(glare.grid().numel());
            for (size_t i = 0; i < h_glare.size(); ++i) {
                h_glare[i] = (i % 3 == 0) ? -0.02f : (0.01f + 0.05f * static_cast<float>(i % 7));
            }
            ASSERT_EQ(cudaMemcpy(glare.grid().data_ptr(), h_glare.data(),
                                 h_glare.size() * sizeof(float), cudaMemcpyHostToDevice),
                      cudaSuccess);

            std::vector<float> h_rgb(3 * kH * kW), h_g1(kH * kW), h_g2(kH * kW), h_grad(3 * kH * kW);
            std::uniform_real_distribution<float> u01(0.05f, 0.95f);
            for (float& v : h_rgb) v = u01(rng);
            for (float& v : h_g1) v = u01(rng);
            for (float& v : h_g2) v = u01(rng);
            for (float& v : h_grad) v = u(rng);
            const Tensor rgb = Tensor::from_vector(h_rgb, {3, kH, kW}, Device::CUDA);
            const Tensor gd1 = Tensor::from_vector(h_g1, {kH, kW}, Device::CUDA);
            const Tensor gd2 = Tensor::from_vector(h_g2, {kH, kW}, Device::CUDA);

            Tensor seq_mid, seq_out, fused_out;
            BilateralGrid::apply_pair_to(g1, 1, gd1, g2, 0, gd2, rgb, seq_mid);
            glare.apply_to(seq_mid, seq_out, 1);
            BilateralGrid::apply_pair_to(g1, 1, gd1, g2, 0, gd2, rgb, fused_out, glare.grid(), 1);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto vs = seq_out.cpu().to_vector();
            const auto vf = fused_out.cpu().to_vector();
            for (size_t i = 0; i < vs.size(); ++i) {
                EXPECT_NEAR(vf[i], vs[i], 1e-6f) << "bilateral+glare i=" << i;
            }

            // 3-channel gather backward vs CPU exact bilinear adjoint
            glare.zero_grad();
            const Tensor d_grad = Tensor::from_vector(h_grad, {3, kH, kW}, Device::CUDA);
            glare.backward(d_grad, 1);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto gg = glare.grad().cpu().to_vector();
            const int Hg = gcfg.height, Wg = gcfg.width;
            std::vector<double> cpu_g(static_cast<size_t>(3 * Hg * Wg), 0.0);
            for (int hi = 0; hi < kH; ++hi) {
                const double gy = static_cast<double>(hi) * (Hg - 1) / (kH - 1);
                const int y0 = std::clamp(static_cast<int>(std::floor(gy)), 0, Hg - 1);
                const int y1 = std::min(y0 + 1, Hg - 1);
                const double fy = gy - y0;
                for (int wi = 0; wi < kW; ++wi) {
                    const double gx = static_cast<double>(wi) * (Wg - 1) / (kW - 1);
                    const int x0 = std::clamp(static_cast<int>(std::floor(gx)), 0, Wg - 1);
                    const int x1 = std::min(x0 + 1, Wg - 1);
                    const double fx = gx - x0;
                    for (int c = 0; c < 3; ++c) {
                        const double gv = h_grad[(c * kH + hi) * kW + wi];
                        cpu_g[(c * Hg + y0) * Wg + x0] += gv * (1.0 - fx) * (1.0 - fy);
                        cpu_g[(c * Hg + y0) * Wg + x1] += gv * fx * (1.0 - fy);
                        cpu_g[(c * Hg + y1) * Wg + x0] += gv * (1.0 - fx) * fy;
                        cpu_g[(c * Hg + y1) * Wg + x1] += gv * fx * fy;
                    }
                }
            }
            const size_t slot_off = static_cast<size_t>(3 * Hg * Wg);
            for (size_t i = 0; i < cpu_g.size(); ++i) {
                EXPECT_NEAR(gg[slot_off + i], static_cast<float>(cpu_g[i]), 2e-5f) << "glare_bwd i=" << i;
                EXPECT_EQ(gg[i], 0.0f) << "untouched slot0 i=" << i;
            }
        }

        // 5) GradientResidual inline-loss vs forward-only loss parity (catches block-tile reduction drift)
        {
            constexpr int kH = 97;
            constexpr int kW = 113;
            std::mt19937 rng(91);
            std::uniform_real_distribution<float> u01(0.0f, 1.0f);
            std::vector<float> h_img(3 * kH * kW), h_tgt(3 * kH * kW), h_w(kH * kW);
            for (float& v : h_img) v = u01(rng);
            for (float& v : h_tgt) v = u01(rng);
            for (int p = 0; p < kH * kW; ++p) h_w[p] = (p % 11 == 0) ? 0.0f : (0.5f + 0.5f * u01(rng));
            const Tensor img = Tensor::from_vector(h_img, {3, kH, kW}, Device::CUDA);
            const Tensor tgt = Tensor::from_vector(h_tgt, {3, kH, kW}, Device::CUDA);
            const Tensor pw = Tensor::from_vector(h_w, {kH, kW}, Device::CUDA);
            Tensor grad = Tensor::zeros({3, kH, kW}, Device::CUDA);
            kernels::GradientResidualWorkspace ws_f, ws_b;
            const Tensor loss_fwd = kernels::gradient_residual_loss(img, tgt, pw, 0.25f, ws_f);
            const Tensor loss_bwd = kernels::gradient_residual_loss_gradient(img, tgt, pw, grad, 0.25f, ws_b);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const float lf = loss_fwd.cpu().to_vector()[0];
            const float lb = loss_bwd.cpu().to_vector()[0];
            EXPECT_GT(lf, 1e-4f);
            EXPECT_NEAR(lb, lf, 1e-5f * std::max(1.0f, std::fabs(lf)));
        }

        // 6) Fused build_densification_error_map parity vs CPU reference (5x5 solid hole boost + ROI + structure)
        {
            constexpr int kH = 35;
            constexpr int kW = 41;
            std::mt19937 rng(103);
            std::uniform_real_distribution<float> u01(0.0f, 1.0f);
            std::vector<float> h_ssim(3 * kH * kW), h_alpha(kH * kW), h_roi(kH * kW);
            std::vector<uint8_t> h_mask(kH * kW), h_struct(kH * kW);
            for (float& v : h_ssim) v = u01(rng);
            for (int p = 0; p < kH * kW; ++p) {
                h_alpha[p] = (p % 17 == 0) ? 0.1f : (0.6f + 0.4f * u01(rng));
                h_roi[p] = 0.25f + 0.75f * u01(rng);
                h_mask[p] = (p % 13 == 0) ? 100u : ((p % 7 == 0) ? 192u : 255u);
                h_struct[p] = static_cast<uint8_t>((p * 37) % 256);
            }
            const Tensor d_ssim = Tensor::from_vector(h_ssim, {3, kH, kW}, Device::CUDA);
            const Tensor d_alpha = Tensor::from_vector(h_alpha, {kH, kW}, Device::CUDA);
            const Tensor d_roi = Tensor::from_vector(h_roi, {kH, kW}, Device::CUDA);
            Tensor d_mask = Tensor::empty({kH, kW}, Device::CUDA, DataType::UInt8);
            Tensor d_struct = Tensor::empty({kH, kW}, Device::CUDA, DataType::UInt8);
            ASSERT_EQ(cudaMemcpy(d_mask.data_ptr(), h_mask.data(), h_mask.size(), cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(d_struct.data_ptr(), h_struct.data(), h_struct.size(), cudaMemcpyHostToDevice), cudaSuccess);
            Tensor d_out = Tensor::zeros({kH, kW}, Device::CUDA);

            kernels::DensifyErrorMapParams p{};
            p.ssim_map = d_ssim.ptr<float>();
            p.ssim_channels = 3;
            p.square_error = true;
            p.mask_u8 = d_mask.ptr<uint8_t>();
            p.mask_segment_and_ignore = true;
            p.alpha = d_alpha.ptr<float>();
            p.solid_boost = 0.5f;
            p.roi_weight = d_roi.ptr<float>();
            p.structure_u8 = d_struct.ptr<uint8_t>();
            p.structure_gain = 1.5f;
            p.final_scale = 0.8f;
            p.error_out = d_out.ptr<float>();
            p.H = kH;
            p.W = kW;
            kernels::launch_build_densification_error_map(p);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto gpu_err = d_out.cpu().to_vector();

            // CPU oracle matching unfused ssim_to_error -> mask -> add_solid_alpha_error_kernel -> roi -> structure -> scale
            constexpr uint8_t kKeepByteMin = kernels::kMaskKeepByteMin;
            constexpr uint8_t kSolidByteMin = kernels::kMaskSolidByteMin;
            constexpr float kStructU8Scale = 4.0f / 255.0f;
            for (int y = 0; y < kH; ++y) {
                for (int x = 0; x < kW; ++x) {
                    const int idx = y * kW + x;
                    const float s0 = h_ssim[0 * kH * kW + idx];
                    const float s1 = h_ssim[1 * kH * kW + idx];
                    const float s2 = h_ssim[2 * kH * kW + idx];
                    const float e = std::max(0.0f, 1.0f - (s0 + s1 + s2) / 3.0f);
                    float err = e * e;
                    if (h_mask[idx] <= kKeepByteMin) {
                        err = 0.0f;
                    }
                    if (h_mask[idx] > kSolidByteMin) {
                        float eff_def = std::max(0.0f, 1.0f - h_alpha[idx]);
                        for (int dy = -2; dy <= 2; ++dy) {
                            const int ny = y + dy;
                            if (ny < 0 || ny >= kH) continue;
                            for (int dx = -2; dx <= 2; ++dx) {
                                if (dx == 0 && dy == 0) continue;
                                const int nx = x + dx;
                                if (nx < 0 || nx >= kW) continue;
                                const int ni = ny * kW + nx;
                                if (h_mask[ni] > kSolidByteMin) {
                                    const float ndef = std::max(0.0f, 1.0f - h_alpha[ni]);
                                    if (ndef > 0.15f) {
                                        const float w = (std::abs(dx) <= 1 && std::abs(dy) <= 1) ? 0.75f : 0.40f;
                                        eff_def = std::max(eff_def, w * ndef);
                                    }
                                }
                            }
                        }
                        if (eff_def > 0.0f) {
                            err += p.solid_boost * eff_def;
                        }
                    }
                    err *= h_roi[idx];
                    err *= (1.0f + p.structure_gain * (static_cast<float>(h_struct[idx]) * kStructU8Scale));
                    err *= p.final_scale;
                    EXPECT_NEAR(gpu_err[idx], err, 1e-5f) << "dens_err (" << y << "," << x << ")";
                }
            }
        }
    }

} // namespace
