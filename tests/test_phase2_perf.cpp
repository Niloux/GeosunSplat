/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "training/kernels/densification_kernels.hpp"
#include "training/kernels/mrnf_kernels.hpp"
#include "training/optimizer/adam_optimizer.hpp"
#include "training/optimizer/cuda/include/adam_api.h"
#include "training/rasterization/gsplat/Common.h"
#include "training/rasterization/gsplat/Ops.h"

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

    TEST(Phase2PerfTest, ProjectionUtCenterFirstAndFisheyeConeCullMatchesReference) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;

        constexpr uint32_t kW = 128;
        constexpr uint32_t kH = 96;
        constexpr uint32_t kN = 10;

        // Mix of:
        // 0: centered front
        // 1: behind camera (-z)
        // 2: wide off-axis in front (visible on wide fisheye, culled on narrow pinhole)
        // 3: deep rear-hemisphere off-axis (160 deg from +Z)
        // 4: near optical rim (~88 deg)
        // 5: zero-quaternion soft-deleted splat at origin view ray
        // 6: low-opacity splat (< 1/255)
        // 7: off-screen top-right
        // 8: anisotropic tilted splat near corner
        // 9: beyond far plane
        const Tensor means = Tensor::from_vector(
            {0.0f, 0.0f, 10.0f,
             0.0f, 0.0f, -10.0f,
             12.0f, 0.0f, 5.0f,
             1.0f, 0.5f, -3.0f,
             10.0f, 1.0f, 0.35f,
             0.0f, 0.0f, 8.0f,
             0.2f, 0.2f, 8.0f,
             40.0f, 40.0f, 5.0f,
             1.5f, -1.0f, 12.0f,
             0.0f, 0.0f, 2000.0f},
            {kN, 3}, Device::CUDA);

        const float c30 = std::cos(0.261799f);
        const float s30 = std::sin(0.261799f);
        const Tensor quats = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             0.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             c30, s30, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f},
            {kN, 4}, Device::CUDA);

        std::vector<float> scale_vals(kN * 3, std::log(0.15f));
        scale_vals[8 * 3 + 0] = std::log(0.45f);
        scale_vals[8 * 3 + 1] = std::log(0.08f);
        const Tensor scales = Tensor::from_vector(scale_vals, {kN, 3}, Device::CUDA);

        std::vector<float> op_vals(kN, 2.0f);
        op_vals[6] = -7.0f;
        const Tensor opacities = Tensor::from_vector(op_vals, {kN}, Device::CUDA);

        const Tensor viewmat = Tensor::eye(4, Device::CUDA);
        const Tensor radial = Tensor::from_vector({0.02f, -0.005f, 0.0f, 0.0f, 0.0f, 0.0f}, {6}, Device::CUDA);
        const Tensor thin_prism = Tensor::from_vector({0.001f, -0.001f, 0.0f, 0.0f, 0.0f, 0.0f}, {6}, Device::CUDA);

        // Include narrow focal length (typical pinhole) and wide focal length (210+ deg fisheye test)
        struct CamCase {
            ::CameraModelType model;
            float focal;
            bool mip;
        };
        const std::vector<CamCase> cases = {
            {::CameraModelType::PINHOLE, 90.0f, false},
            {::CameraModelType::PINHOLE, 90.0f, true},
            {::CameraModelType::FISHEYE, 38.0f, false}, // max_angle ~ 2.1 rad > pi/2 (>180 deg)
            {::CameraModelType::FISHEYE, 80.0f, true},
            {::CameraModelType::THIN_PRISM_FISHEYE, 60.0f, false},
        };

        for (const auto& c : cases) {
            const Tensor K = Tensor::from_vector(
                {c.focal, 0.0f, 0.5f * kW,
                 0.0f, c.focal, 0.5f * kH,
                 0.0f, 0.0f, 1.0f},
                {3, 3}, Device::CUDA);
            const float* r_ptr = (c.model == ::CameraModelType::PINHOLE) ? nullptr : radial.ptr<float>();
            const float* tp_ptr = (c.model == ::CameraModelType::THIN_PRISM_FISHEYE) ? thin_prism.ptr<float>() : nullptr;

            UnscentedTransformParameters ut_fast{};
            ut_fast.require_all_sigma_points_valid = true;

            // 1) Cull + compact path
            Tensor vis_mask = Tensor::zeros({kN}, Device::CUDA, DataType::UInt8);
            Tensor vis_gids = Tensor::zeros({kN}, Device::CUDA, DataType::Int32);
            Tensor d_nnz = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
            const size_t ws_bytes = gsplat_lfs::query_vis_select_workspace_bytes(kN, nullptr);
            Tensor ws = Tensor::empty({std::max<size_t>(ws_bytes, 1)}, Device::CUDA, DataType::UInt8);

            gsplat_lfs::projection_ut_3dgs_cull_and_select(
                means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(), opacities.ptr<float>(),
                viewmat.ptr<float>(), nullptr, K.ptr<float>(),
                kN, kW, kH, 0.3f, 0.01f, 1000.0f, 0.0f, c.mip,
                c.model, ut_fast, ::ShutterType::GLOBAL,
                r_ptr, nullptr, tp_ptr,
                vis_mask.ptr<uint8_t>(), vis_gids.ptr<int32_t>(),
                reinterpret_cast<uint32_t*>(d_nnz.ptr<int32_t>()),
                ws.data_ptr(), ws_bytes, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            const uint32_t nnz = static_cast<uint32_t>(d_nnz.cpu().to_vector_int()[0]);
            ASSERT_GT(nnz, 0u);
            ASSERT_LT(nnz, kN);

            Tensor c_radii = Tensor::zeros({nnz, 2}, Device::CUDA, DataType::Int32);
            Tensor c_means2d = Tensor::zeros({nnz, 2}, Device::CUDA);
            Tensor c_depths = Tensor::zeros({nnz}, Device::CUDA);
            Tensor c_conics = Tensor::zeros({nnz, 3}, Device::CUDA);
            Tensor c_comp = Tensor::zeros({nnz}, Device::CUDA);
            gsplat_lfs::projection_ut_3dgs_fused(
                means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(), opacities.ptr<float>(),
                viewmat.ptr<float>(), nullptr, K.ptr<float>(),
                kN, 1u, kW, kH, 0.3f, 0.01f, 1000.0f, 0.0f, c.mip,
                c.model, ut_fast, ::ShutterType::GLOBAL,
                r_ptr, nullptr, tp_ptr,
                c_radii.ptr<int32_t>(), c_means2d.ptr<float>(), c_depths.ptr<float>(), c_conics.ptr<float>(),
                c.mip ? c_comp.ptr<float>() : nullptr, nullptr, nullptr, nnz, vis_gids.ptr<int32_t>());

            // 2) Dense projection path
            Tensor d_radii = Tensor::zeros({kN, 2}, Device::CUDA, DataType::Int32);
            Tensor d_means2d = Tensor::zeros({kN, 2}, Device::CUDA);
            Tensor d_depths = Tensor::zeros({kN}, Device::CUDA);
            Tensor d_conics = Tensor::zeros({kN, 3}, Device::CUDA);
            Tensor d_comp = Tensor::zeros({kN}, Device::CUDA);
            gsplat_lfs::projection_ut_3dgs_fused(
                means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(), opacities.ptr<float>(),
                viewmat.ptr<float>(), nullptr, K.ptr<float>(),
                kN, 1u, kW, kH, 0.3f, 0.01f, 1000.0f, 0.0f, c.mip,
                c.model, ut_fast, ::ShutterType::GLOBAL,
                r_ptr, nullptr, tp_ptr,
                d_radii.ptr<int32_t>(), d_means2d.ptr<float>(), d_depths.ptr<float>(), d_conics.ptr<float>(),
                c.mip ? d_comp.ptr<float>() : nullptr, nullptr, nullptr, 0u, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            const auto vis_cpu = vis_gids.cpu().to_vector_int();
            const auto dr = d_radii.cpu().to_vector_int();
            const auto cr = c_radii.cpu().to_vector_int();
            const auto dm = d_means2d.cpu().to_vector();
            const auto cm = c_means2d.cpu().to_vector();
            const auto dd = d_depths.cpu().to_vector();
            const auto cd = c_depths.cpu().to_vector();
            const auto dc = d_conics.cpu().to_vector();
            const auto cc = c_conics.cpu().to_vector();
            const auto dcmp = d_comp.cpu().to_vector();
            const auto ccmp = c_comp.cpu().to_vector();

            // Behind-camera (1), zero-quat (5), low-opacity (6), far (9) must always be culled
            EXPECT_EQ(dr[1 * 2], 0);
            EXPECT_EQ(dr[5 * 2], 0);
            EXPECT_EQ(dr[6 * 2], 0);
            EXPECT_EQ(dr[9 * 2], 0);

            for (uint32_t v = 0; v < nnz; ++v) {
                const uint32_t g = static_cast<uint32_t>(vis_cpu[v]);
                EXPECT_GT(cr[v * 2], 0);
                EXPECT_EQ(cr[v * 2 + 0], dr[g * 2 + 0]);
                EXPECT_EQ(cr[v * 2 + 1], dr[g * 2 + 1]);
                EXPECT_FLOAT_EQ(cm[v * 2 + 0], dm[g * 2 + 0]);
                EXPECT_FLOAT_EQ(cm[v * 2 + 1], dm[g * 2 + 1]);
                EXPECT_FLOAT_EQ(cd[v], dd[g]);
                EXPECT_FLOAT_EQ(cc[v * 3 + 0], dc[g * 3 + 0]);
                EXPECT_FLOAT_EQ(cc[v * 3 + 1], dc[g * 3 + 1]);
                EXPECT_FLOAT_EQ(cc[v * 3 + 2], dc[g * 3 + 2]);
                if (c.mip) {
                    EXPECT_FLOAT_EQ(ccmp[v], dcmp[g]);
                }
            }
        }
    }

    TEST(Phase2PerfTest, LazySh0WithDcRegAndTrustBlendPeakMatchesDense) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        // 768 splats = 3 blocks of 256:
        // Block 0: blend_peak > 0 on first 64 splats + non-zero gradients
        // Block 1: ALL inactive (blend_peak == 0, grad == 0), ALL in-gamut sh0
        // Block 2: ALL blend_peak == 0, grad == 0, ONE splat (#600) out-of-gamut sh0 (must NOT skip DC reg!)
        constexpr size_t kN = 768;
        auto make_splats = [&]() {
            Tensor sh0 = Tensor::zeros({kN, 1, 3}, Device::CUDA);
            std::vector<float> sh0_host(kN * 3, 0.0f);
            sh0_host[600 * 3 + 0] = 3.2f; // above hi_limit = 0.5 / 0.2820948 = 1.772
            sh0_host[600 * 3 + 2] = -2.5f; // below lo_limit = -1.772
            sh0 = Tensor::from_vector(sh0_host, {kN, 1, 3}, Device::CUDA);
            Tensor rots = Tensor::zeros({kN, 4}, Device::CUDA);
            rots.slice(1, 0, 1).fill_(1.0f);
            return SplatData(
                0,
                Tensor::full({kN, 3}, 0.25f, Device::CUDA),
                std::move(sh0),
                Tensor::empty({kN, 0, 3}, Device::CUDA),
                Tensor::full({kN, 3}, -2.0f, Device::CUDA),
                std::move(rots),
                Tensor::full({kN, 1}, 0.4f, Device::CUDA),
                1.0f);
        };

        auto splat_ref = make_splats();
        auto splat_opt = make_splats();
        AdamConfig cfg;
        AdamOptimizer opt_ref(splat_ref, cfg);
        AdamOptimizer opt_fast(splat_opt, cfg);
        opt_ref.allocate_gradients();
        opt_fast.allocate_gradients();
        opt_ref.zero_grad(0);
        opt_fast.zero_grad(0);

        std::vector<float> bp_host(kN, 0.0f);
        std::vector<float> grad3_host(kN * 3, 0.0f);
        std::vector<float> grad4_host(kN * 4, 0.0f);
        std::vector<float> grad1_host(kN, 0.0f);
        for (size_t i = 0; i < 64; ++i) {
            bp_host[i] = 0.2f + 0.005f * static_cast<float>(i);
            for (int c = 0; c < 3; ++c)
                grad3_host[i * 3 + c] = 0.05f * (c + 1);
            for (int c = 0; c < 4; ++c)
                grad4_host[i * 4 + c] = 0.02f * (c + 1);
            grad1_host[i] = -0.04f;
        }
        const Tensor bp = Tensor::from_vector(bp_host, {kN}, Device::CUDA);
        const Tensor g3 = Tensor::from_vector(grad3_host, {kN, 3}, Device::CUDA);
        const Tensor g3_sh0 = Tensor::from_vector(grad3_host, {kN, 1, 3}, Device::CUDA);
        const Tensor g4 = Tensor::from_vector(grad4_host, {kN, 4}, Device::CUDA);
        const Tensor g1 = Tensor::from_vector(grad1_host, {kN, 1}, Device::CUDA);

        // Advance both past step_count > 100 so lazy gating engages cleanly
        for (int s = 1; s <= 105; ++s) {
            opt_ref.get_grad(ParamType::Means).copy_from(g3);
            opt_ref.get_grad(ParamType::Sh0).copy_from(g3_sh0);
            opt_ref.get_grad(ParamType::Scaling).copy_from(g3);
            opt_ref.get_grad(ParamType::Rotation).copy_from(g4);
            opt_ref.get_grad(ParamType::Opacity).copy_from(g1);
            opt_ref.set_gut_regularization({
                .blend_peak = bp.ptr<float>(),
                .log_scale_weight = 0.001f,
                .erank_weight = 0.002f,
                .flatten_weight = 0.0f,
                .dc_weight = 0.001f,
                .dc_max_rgb = 1.0f,
                .opacity_reg_weight = 0.001f,
                .trust_blend_peak_for_active = false,
            });
            opt_ref.step(s);

            opt_fast.get_grad(ParamType::Means).copy_from(g3);
            opt_fast.get_grad(ParamType::Sh0).copy_from(g3_sh0);
            opt_fast.get_grad(ParamType::Scaling).copy_from(g3);
            opt_fast.get_grad(ParamType::Rotation).copy_from(g4);
            opt_fast.get_grad(ParamType::Opacity).copy_from(g1);
            opt_fast.set_gut_regularization({
                .blend_peak = bp.ptr<float>(),
                .log_scale_weight = 0.001f,
                .erank_weight = 0.002f,
                .flatten_weight = 0.0f,
                .dc_weight = 0.001f,
                .dc_max_rgb = 1.0f,
                .opacity_reg_weight = 0.001f,
                .trust_blend_peak_for_active = true,
            });
            opt_fast.step(s);
        }

        // Disable lazy step via explicit flush on both so moments and params match identically
        opt_ref.flush_lazy_steps();
        opt_fast.flush_lazy_steps();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        auto check_equal = [](const Tensor& a, const Tensor& b, const float tol) {
            const auto va = a.cpu().to_vector();
            const auto vb = b.cpu().to_vector();
            ASSERT_EQ(va.size(), vb.size());
            for (size_t i = 0; i < va.size(); ++i) {
                EXPECT_NEAR(va[i], vb[i], tol) << "mismatch at idx=" << i;
            }
        };
        check_equal(splat_opt.means(), splat_ref.means(), 1e-5f);
        check_equal(splat_opt.sh0(), splat_ref.sh0(), 1e-5f);
        check_equal(splat_opt.scaling_raw(), splat_ref.scaling_raw(), 1e-5f);
        check_equal(splat_opt.rotation_raw(), splat_ref.rotation_raw(), 1e-5f);
        check_equal(splat_opt.opacity_raw(), splat_ref.opacity_raw(), 1e-5f);

        // Verify out-of-gamut block 2 splat #600 actually moved toward gamut limits
        const auto sh0_vec = splat_opt.sh0().cpu().to_vector();
        EXPECT_LT(sh0_vec[600 * 3 + 0], 3.2f);
        EXPECT_GT(sh0_vec[600 * 3 + 2], -2.5f);
    }

    TEST(Phase2PerfTest, SbJointOptimizationParityWithLazyAndZeroMomentum) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;

        // 512 splats = 2 blocks of 256; only subset in block 0 is visible via vis_gids / blend_peak.
        constexpr int kN = 512;
        constexpr int kLobes = 2;
        constexpr int kAttr = kLobes * 6;
        constexpr int kVis = 32;

        std::vector<float> sb_init(kN * kAttr, 0.25f);
        for (int i = 0; i < kN; ++i) {
            for (int l = 0; l < kLobes; ++l) {
                sb_init[i * kAttr + l * 6 + 3] = 0.8f;
                sb_init[i * kAttr + l * 6 + 4] = 0.4f;
                sb_init[i * kAttr + l * 6 + 5] = (i == 300) ? 5.0f : 1.0f; // splat 300 out-of-range beta only on first step
            }
        }
        std::vector<float> bp_host(kN, 0.0f);
        std::vector<int32_t> gid_to_vis_host(kN, -1);
        std::vector<float> vc_host(kVis * 3, 0.0f);
        std::vector<float> dirs_host(kVis * 3, 0.0f);
        for (int v = 0; v < kVis; ++v) {
            gid_to_vis_host[v * 2] = v;
            bp_host[v * 2] = 0.3f;
            vc_host[v * 3 + 0] = 0.1f;
            vc_host[v * 3 + 1] = -0.05f;
            vc_host[v * 3 + 2] = 0.08f;
            dirs_host[v * 3 + 0] = 0.6f;
            dirs_host[v * 3 + 1] = 0.4f;
            dirs_host[v * 3 + 2] = 0.7f;
        }

        const Tensor bp = Tensor::from_vector(bp_host, {static_cast<size_t>(kN)}, Device::CUDA);
        const Tensor gid_to_vis = Tensor::from_vector(gid_to_vis_host, {static_cast<size_t>(kN)}, Device::CUDA);
        const Tensor vc = Tensor::from_vector(vc_host, {kVis, 3}, Device::CUDA);
        const Tensor dirs = Tensor::from_vector(dirs_host, {kVis, 3}, Device::CUDA);

        Tensor sb_ref = Tensor::from_vector(sb_init, {kN, kAttr}, Device::CUDA);
        Tensor sb_fast = Tensor::from_vector(sb_init, {kN, kAttr}, Device::CUDA);
        Tensor packed_ref = Tensor::zeros({kN, kAttr * 4}, Device::CUDA, DataType::UInt8);
        Tensor packed_fast = Tensor::zeros({kN, kAttr * 4}, Device::CUDA, DataType::UInt8);
        Tensor bounds_ref = Tensor::zeros({2, 4}, Device::CUDA);
        Tensor bounds_fast = Tensor::zeros({2, 4}, Device::CUDA);
        Tensor lazy_ref = Tensor::full({2}, 100.0f, Device::CUDA).to(DataType::Int32);
        Tensor lazy_fast = Tensor::full({2}, 100.0f, Device::CUDA).to(DataType::Int32);
        Tensor vm_ref = Tensor::zeros({kN, 3}, Device::CUDA);
        Tensor vm_fast = Tensor::zeros({kN, 3}, Device::CUDA);

        constexpr float kLr = 0.002f;
        constexpr float kBeta1 = 0.9f;
        constexpr float kBeta2 = 0.999f;
        for (int step = 101; step <= 115; ++step) {
            const float bc1 = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(kBeta1), step)));
            const float bc2 = static_cast<float>(1.0 / std::sqrt(1.0 - std::pow(static_cast<double>(kBeta2), step)));
            // On step 101, run both dense so splat 300 gets its initial out-of-range beta clamped,
            // matching real training (step_count > 100).
            const bool allow_lazy_fast = (step > 101);
            fast_lfs::optimizer::adam_step_sb_joint_from_color(
                sb_ref.ptr<float>(), packed_ref.ptr<uint8_t>(), bounds_ref.ptr<float>(), lazy_ref.ptr<int32_t>(),
                vc.ptr<float>(), dirs.ptr<float>(), vm_ref.ptr<float>(), 3,
                nullptr, 0, 0.0f, nullptr, 0, 1.0f,
                kN, kLobes, 16, kLr, kBeta1, kBeta2, 1e-15f, bc1, bc2,
                0.0f, 4.0f, 0.005f, 0.002f, bp.ptr<float>(),
                step, false, false, nullptr, 0u, gid_to_vis.ptr<int32_t>(), false);
            fast_lfs::optimizer::adam_step_sb_joint_from_color(
                sb_fast.ptr<float>(), packed_fast.ptr<uint8_t>(), bounds_fast.ptr<float>(), lazy_fast.ptr<int32_t>(),
                vc.ptr<float>(), dirs.ptr<float>(), vm_fast.ptr<float>(), 3,
                nullptr, 0, 0.0f, nullptr, 0, 1.0f,
                kN, kLobes, 16, kLr, kBeta1, kBeta2, 1e-15f, bc1, bc2,
                0.0f, 4.0f, 0.005f, 0.002f, bp.ptr<float>(),
                step, allow_lazy_fast, false, nullptr, 0u, gid_to_vis.ptr<int32_t>(), allow_lazy_fast);
        }
        // Flush both at step 115
        fast_lfs::optimizer::adam_step_sb_joint_from_color(
            sb_fast.ptr<float>(), packed_fast.ptr<uint8_t>(), bounds_fast.ptr<float>(), lazy_fast.ptr<int32_t>(),
            nullptr, nullptr, nullptr, 3,
            nullptr, 0, 0.0f, nullptr, 0, 1.0f,
            kN, kLobes, 16, kLr, kBeta1, kBeta2, 1e-15f,
            static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(kBeta1), 115))),
            static_cast<float>(1.0 / std::sqrt(1.0 - std::pow(static_cast<double>(kBeta2), 115))),
            0.0f, 4.0f, 0.005f, 0.002f, nullptr,
            115, true, true, nullptr, 0u, nullptr, false);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto ref_sb_v = sb_ref.cpu().to_vector();
        const auto fast_sb_v = sb_fast.cpu().to_vector();
        const auto ref_vm_v = vm_ref.cpu().to_vector();
        const auto fast_vm_v = vm_fast.cpu().to_vector();
        for (size_t i = 0; i < ref_sb_v.size(); ++i) {
            EXPECT_NEAR(fast_sb_v[i], ref_sb_v[i], 1e-5f) << "sb mismatch at " << i;
        }
        for (size_t i = 0; i < ref_vm_v.size(); ++i) {
            EXPECT_NEAR(fast_vm_v[i], ref_vm_v[i], 1e-5f) << "v_means mismatch at " << i;
        }
    }

    TEST(Phase2PerfTest, SparseFoldBlendPeakAndStepErrorMatchDense) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training::mrnf_strategy;

        constexpr size_t kN = 512;
        const std::vector<int32_t> vis_host = {3, 17, 64, 129, 255, 410, 511};
        const Tensor vis = Tensor::from_vector(vis_host, {vis_host.size()}, Device::CUDA);

        Tensor sp_dense = Tensor::zeros({kN}, Device::CUDA);
        Tensor sp_sparse = Tensor::zeros({kN}, Device::CUDA);
        Tensor pk_dense = Tensor::zeros({kN}, Device::CUDA);
        Tensor pk_sparse = Tensor::zeros({kN}, Device::CUDA);
        Tensor rnd_dense = Tensor::zeros({kN}, Device::CUDA);
        Tensor rnd_sparse = Tensor::zeros({kN}, Device::CUDA);
        Tensor rc_dense = Tensor::zeros({kN}, Device::CUDA);
        Tensor rc_sparse = Tensor::zeros({kN}, Device::CUDA);

        Tensor rw_dense = Tensor::zeros({kN}, Device::CUDA);
        Tensor rw_sparse = Tensor::zeros({kN}, Device::CUDA);
        Tensor di_dense = Tensor::zeros({4, kN}, Device::CUDA);
        Tensor di_sparse = Tensor::zeros({4, kN}, Device::CUDA);
        Tensor cv_dense = Tensor::zeros({kN}, Device::CUDA);
        Tensor cv_sparse = Tensor::zeros({kN}, Device::CUDA);

        constexpr float kDecay = 0.999f;
        double scale = 1.0;

        for (int step = 0; step < 15; ++step) {
            std::vector<float> step_vals(kN, 0.0f);
            std::vector<float> cov_vals(kN, 0.0f);
            std::vector<float> err_vals(kN, 0.0f);
            for (size_t j = 0; j < vis_host.size(); ++j) {
                const int idx = vis_host[j];
                if ((step + j) % 2 == 0) {
                    step_vals[idx] = 0.05f * static_cast<float>(j + 1);
                    cov_vals[idx] = 1.5f * static_cast<float>(j + 1);
                    err_vals[idx] = 0.02f * static_cast<float>(step + 1);
                }
            }
            const Tensor t_sp = Tensor::from_vector(step_vals, {kN}, Device::CUDA);
            const Tensor t_cov = Tensor::from_vector(cov_vals, {kN}, Device::CUDA);
            const Tensor t_err = Tensor::from_vector(err_vals, {kN}, Device::CUDA);

            sp_dense.copy_from(t_sp);
            sp_sparse.copy_from(t_sp);
            di_dense.slice(0, 0, 1).squeeze(0).copy_from(t_cov);
            di_dense.slice(0, 1, 2).squeeze(0).copy_from(t_err);
            di_sparse.slice(0, 0, 1).squeeze(0).copy_from(t_cov);
            di_sparse.slice(0, 1, 2).squeeze(0).copy_from(t_err);

            launch_fold_densification_error_view_sum_and_zero(
                rw_dense.ptr<float>(), di_dense.ptr<float>(), kN, cv_dense.ptr<float>());
            launch_fold_densification_error_view_sum_and_zero_sparse(
                rw_sparse.ptr<float>(), di_sparse.ptr<float>(), kN,
                vis.ptr<int32_t>(), vis.numel(), cv_sparse.ptr<float>());

            // Non-refining step behavior: keep step_peak through Adam, then sparse-zero
            launch_blend_peak_update(
                sp_dense.ptr<float>(), pk_dense.ptr<float>(), rnd_dense.ptr<float>(),
                kDecay, kN, nullptr, rc_dense.ptr<float>(), false);
            sp_dense.zero_();

            scale *= static_cast<double>(kDecay);
            const float inv_scale = static_cast<float>(1.0 / scale);
            launch_blend_peak_update_sparse(
                sp_sparse.ptr<float>(), pk_sparse.ptr<float>(), rnd_sparse.ptr<float>(),
                inv_scale, kN, vis.ptr<int32_t>(), vis.numel(), nullptr, rc_sparse.ptr<float>(), false);
            launch_zero_float_at_indices(
                sp_sparse.ptr<float>(), vis.ptr<int32_t>(), vis.numel(), kN, nullptr);
        }

        pk_sparse.mul_(static_cast<float>(scale));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto expect_vec_near = [](const Tensor& a, const Tensor& b, const float tol) {
            const auto va = a.cpu().to_vector();
            const auto vb = b.cpu().to_vector();
            ASSERT_EQ(va.size(), vb.size());
            for (size_t i = 0; i < va.size(); ++i) {
                EXPECT_NEAR(va[i], vb[i], tol) << "idx=" << i;
            }
        };
        expect_vec_near(sp_sparse, Tensor::zeros({kN}, Device::CUDA), 0.0f);
        expect_vec_near(pk_sparse, pk_dense, 1e-5f);
        expect_vec_near(rnd_sparse, rnd_dense, 0.0f);
        expect_vec_near(rc_sparse, rc_dense, 0.0f);
        expect_vec_near(rw_sparse, rw_dense, 1e-5f);
        expect_vec_near(cv_sparse, cv_dense, 0.0f);
        expect_vec_near(di_sparse, di_dense, 1e-5f);
    }

    TEST(Phase2PerfTest, FusedBuildPruneMaskMatchesReferenceAndRespectsFreeFrozenCapsules) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training::mrnf_strategy;

        constexpr size_t kN = 10;
        // 0: low opacity (-6.0) -> prune
        // 1: zero quat -> prune
        // 2: all 3 scales collapsed (-24) -> prune
        // 3: 1-axis pancake (-24, -2, -2) -> MUST NOT prune
        // 4: dead ghost (op=-4.0, peak=0.01, renders=40) -> prune
        // 5: newborn ghost (op=-4.0, peak=0.01, renders=10) -> keep
        // 6: free slot with low opacity -> false (already free)
        // 7: frozen slot with low opacity -> false (frozen excluded)
        // 8: healthy splat inside camera capsule -> prune by capsule
        // 9: frozen splat inside camera capsule -> false (frozen excluded)
        const std::vector<float> opacities = {
            -6.0f, 1.0f, 1.0f, 1.0f, -4.0f, -4.0f, -6.0f, -6.0f, 1.0f, 1.0f};
        std::vector<float> rots(kN * 4, 0.0f);
        for (size_t i = 0; i < kN; ++i) {
            rots[i * 4 + 0] = (i == 1) ? 0.0f : 1.0f;
        }
        std::vector<float> scales(kN * 3, -2.0f);
        scales[2 * 3 + 0] = -24.0f;
        scales[2 * 3 + 1] = -24.0f;
        scales[2 * 3 + 2] = -24.0f;
        scales[3 * 3 + 0] = -24.0f; // single thin axis only

        const std::vector<float> peaks(kN, 0.01f);
        std::vector<float> renders(kN, 40.0f);
        renders[5] = 10.0f;

        std::vector<uint8_t> free_h(kN, 0);
        free_h[6] = 1;
        std::vector<uint8_t> frozen_h(kN, 0);
        frozen_h[7] = 1;
        frozen_h[9] = 1;

        std::vector<float> means_h(kN * 3, 10.0f);
        means_h[8 * 3 + 0] = 0.0f;
        means_h[8 * 3 + 1] = 0.0f;
        means_h[8 * 3 + 2] = 0.0f;
        means_h[9 * 3 + 0] = 0.0f;
        means_h[9 * 3 + 1] = 0.0f;
        means_h[9 * 3 + 2] = 0.0f;

        const Tensor t_op = Tensor::from_vector(opacities, {kN}, Device::CUDA);
        const Tensor t_rot = Tensor::from_vector(rots, {kN, 4}, Device::CUDA);
        const Tensor t_sc = Tensor::from_vector(scales, {kN, 3}, Device::CUDA);
        const Tensor t_pk = Tensor::from_vector(peaks, {kN}, Device::CUDA);
        const Tensor t_rnd = Tensor::from_vector(renders, {kN}, Device::CUDA);
        const Tensor t_means = Tensor::from_vector(means_h, {kN, 3}, Device::CUDA);
        const Tensor t_caps = Tensor::from_vector(
            std::vector<float>{0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {1, 8}, Device::CUDA);

        Tensor t_free = Tensor::empty({kN}, Device::CUDA, DataType::Bool);
        Tensor t_frozen = Tensor::empty({kN}, Device::CUDA, DataType::Bool);
        ASSERT_EQ(cudaMemcpy(t_free.ptr<bool>(), free_h.data(), kN, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(t_frozen.ptr<bool>(), frozen_h.data(), kN, cudaMemcpyHostToDevice), cudaSuccess);

        Tensor t_mask = Tensor::empty({kN}, Device::CUDA, DataType::Bool);
        launch_build_mrnf_prune_mask(
            t_op.ptr<float>(), t_rot.ptr<float>(), t_sc.ptr<float>(),
            t_pk.ptr<float>(), t_rnd.ptr<float>(),
            t_free.ptr<bool>(), t_frozen.ptr<bool>(), kN,
            -5.54126358f, -23.0258509f,
            false, true, -3.17805383f, 0.04f, 30.0f,
            kN, t_mask.ptr<bool>());
        launch_mark_camera_free_space_prune(
            t_means.ptr<float>(), t_caps.ptr<float>(), 1, kN,
            t_mask.ptr<bool>(), nullptr, t_free.ptr<bool>(), t_frozen.ptr<bool>(), kN);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        uint8_t got[kN]{};
        ASSERT_EQ(cudaMemcpy(got, t_mask.ptr<bool>(), kN, cudaMemcpyDeviceToHost), cudaSuccess);
        const uint8_t expected[kN] = {1, 1, 1, 0, 1, 0, 0, 0, 1, 0};
        for (size_t i = 0; i < kN; ++i) {
            EXPECT_EQ(got[i] != 0, expected[i] != 0) << "prune mask mismatch at " << i;
        }
    }

    TEST(Phase2PerfTest, CulledFrontScreenShareReorderedMatchesExpected) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;

        constexpr size_t kN = 5;
        // 0: behind camera (z=-2) giant -> ignored (0)
        // 1: outside pinhole FOV (x=5, z=1) giant -> ignored in pinhole (0)
        // 2: front FOV giant (z=1, scale=2) -> share > 0.1 recorded
        // 3: front FOV giant with soft-deleted zero quat -> ignored (0)
        // 4: already saturated (share=1.0) -> remains 1.0
        const Tensor means = Tensor::from_vector(
            {0.0f, 0.0f, -2.0f,
             5.0f, 0.0f, 1.0f,
             0.0f, 0.0f, 1.0f,
             0.0f, 0.0f, 1.0f,
             0.0f, 0.0f, 1.0f},
            {kN, 3}, Device::CUDA);
        const Tensor scales = Tensor::full({kN, 3}, std::log(2.0f), Device::CUDA);
        const Tensor ops = Tensor::full({kN}, 3.0f, Device::CUDA);
        const Tensor quats = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f,
             0.0f, 0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f, 0.0f},
            {kN, 4}, Device::CUDA);
        const Tensor viewmat = Tensor::eye(4, Device::CUDA);
        const Tensor cam_pos = Tensor::zeros({3}, Device::CUDA);
        Tensor shares = Tensor::from_vector({0.0f, 0.0f, 0.0f, 0.0f, 1.0f}, {kN}, Device::CUDA);

        geosun::splat::training::kernels::launch_accumulate_culled_front_screen_share(
            means.ptr<float>(), scales.ptr<float>(), ops.ptr<float>(), quats.ptr<float>(),
            viewmat.ptr<float>(), cam_pos.ptr<float>(),
            false, 1.0f, 1.0f, 0.1f, shares.ptr<float>(), kN);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto got = shares.cpu().to_vector();
        EXPECT_FLOAT_EQ(got[0], 0.0f);
        EXPECT_FLOAT_EQ(got[1], 0.0f);
        EXPECT_GT(got[2], 0.5f);
        EXPECT_FLOAT_EQ(got[3], 0.0f);
        EXPECT_FLOAT_EQ(got[4], 1.0f);
    }

} // namespace
