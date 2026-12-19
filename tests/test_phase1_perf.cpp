/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "training/joint_adam_codec.hpp"
#include "training/optimizer/adam_optimizer.hpp"
#include "training/optimizer/cuda/include/adam_api.h"
#include "training/rasterization/gsplat/Common.h"
#include "training/rasterization/gsplat/Intersect.h"
#include "training/rasterization/gsplat/Ops.h"
#include "training/rasterization/gsplat/TileBatch.h"
#include "training/rasterization/gsplat_rasterizer.hpp"
#include "training/strategies/mrnf.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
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
        constexpr uint32_t kN = 10240; // > kSplitKThreshold (4096) -> multi-chunk Split-K

        std::vector<float> h_means(kN * 3);
        std::vector<float> h_quats(kN * 4);
        std::vector<float> h_scales(kN * 3);
        std::vector<float> h_colors(kN * kCDIM, 0.0f);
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

            h_colors[i * kCDIM + 0] = 0.2f + 0.6f * static_cast<float>((i * 17) % 100) / 100.0f;
            h_colors[i * kCDIM + 1] = 0.3f + 0.5f * static_cast<float>((i * 31) % 100) / 100.0f;
            h_colors[i * kCDIM + 2] = 0.1f + 0.7f * static_cast<float>((i * 47) % 100) / 100.0f;
            h_colors[i * kCDIM + 4] = 0.0f;
            h_colors[i * kCDIM + 5] = 0.0f;
            h_colors[i * kCDIM + 6] = -1.0f;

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
        const Tensor colors = Tensor::from_vector(h_colors, {kN, kCDIM}, Device::CUDA);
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
            vc = Tensor::zeros({kN, kCDIM}, Device::CUDA);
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
        opt.add_new_params(ParamType::SbParams, SplatData::make_spherical_beta_rows(kAdd, 2, 7u, 0.1f).cuda(), true);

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

} // namespace
