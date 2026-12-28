/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/fisheye_model.hpp"
#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "core/tensor/internal/tensor_serialization.hpp"
#include "training/components/bilateral_grid.hpp"
#include "training/components/corner_wedges.hpp"
#include "training/components/ppisp.hpp"
#include "training/joint_adam_codec.hpp"
#include "training/kernels/camera_veiling_glare.cuh"
#include "training/kernels/densification_kernels.hpp"
#include "training/kernels/depth_distortion_loss.hpp"
#include "training/kernels/depth_loss.hpp"
#include "training/kernels/grad_alpha.hpp"
#include "training/kernels/gut_regularization.cuh"
#include "training/kernels/mask_preprocess.hpp"
#include "training/kernels/mrnf_kernels.hpp"
#include "training/kernels/normal_loss.hpp"
#include "training/kernels/roi_weight_map.hpp"
#include "training/kernels/ssim.cuh"
#include "training/kernels/thin_structure.hpp"
#include "training/losses/mask_loss.hpp"
#include "training/optimizer/adam_optimizer.hpp"
#include "training/optimizer/cuda/include/adam_api.h"
#include "training/rasterization/gsplat/Common.h"
#include "training/rasterization/gsplat/Intersect.h"
#include "training/rasterization/gsplat/Ops.h"
#include "training/rasterization/gsplat_rasterizer.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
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

        Tensor sb_ref = Tensor::from_vector(sb_init, {kN, kAttr}, Device::CUDA).to(DataType::Float16);
        Tensor sb_fast = Tensor::from_vector(sb_init, {kN, kAttr}, Device::CUDA).to(DataType::Float16);
        // Seed non-zero v on inactive splats (e.g. warp block 1) so flush_only decay is genuinely exercised.
        const size_t kVBytes = static_cast<size_t>(kN) * static_cast<size_t>(kLobes * geosun::splat::training::sb_shrank::kBytesPerLobe);
        std::vector<uint8_t> v_seed_bytes(kVBytes, 0u);
        auto* const v_seed_u16 = reinterpret_cast<uint16_t*>(v_seed_bytes.data());
        const uint16_t init_code = geosun::splat::training::sb_shrank::encode_v(1.0e-4f);
        for (int i = 256; i < kN; ++i) {
            for (int g = 0; g < kLobes * geosun::splat::training::sb_shrank::kGroupsPerLobe; ++g) {
                v_seed_u16[static_cast<size_t>(i) * (kLobes * geosun::splat::training::sb_shrank::kGroupsPerLobe) + g] = init_code;
            }
        }
        Tensor v_ref = Tensor::empty({kN, static_cast<size_t>(kLobes * geosun::splat::training::sb_shrank::kBytesPerLobe)}, Device::CUDA, DataType::UInt8);
        Tensor v_fast = Tensor::empty({kN, static_cast<size_t>(kLobes * geosun::splat::training::sb_shrank::kBytesPerLobe)}, Device::CUDA, DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(v_ref.ptr<uint8_t>(), v_seed_bytes.data(), kVBytes, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(v_fast.ptr<uint8_t>(), v_seed_bytes.data(), kVBytes, cudaMemcpyHostToDevice), cudaSuccess);
        const size_t kJointBlocks = geosun::splat::training::joint_adam::n_bounds_for_prims(kN);
        Tensor lazy_ref = Tensor::full({kJointBlocks}, 100.0f, Device::CUDA).to(DataType::Int32);
        Tensor lazy_fast = Tensor::full({kJointBlocks}, 100.0f, Device::CUDA).to(DataType::Int32);
        Tensor vm_ref = Tensor::zeros({kN, 3}, Device::CUDA);
        Tensor vm_fast = Tensor::zeros({kN, 3}, Device::CUDA);

        constexpr float kLr = 0.002f;
        constexpr float kBeta2 = 0.999f;
        for (int step = 101; step <= 115; ++step) {
            const float bc2 = static_cast<float>(1.0 / std::sqrt(1.0 - std::pow(static_cast<double>(kBeta2), step)));
            // On step 101, run both dense so splat 300 gets its initial out-of-range beta clamped,
            // matching real training (step_count > 100).
            const bool allow_lazy_fast = (step > 101);
            fast_lfs::optimizer::adam_step_sb_shrank_from_color(
                sb_ref.ptr<__half>(), reinterpret_cast<uint16_t*>(v_ref.ptr<uint8_t>()), lazy_ref.ptr<int32_t>(),
                vc.ptr<float>(), dirs.ptr<float>(), vm_ref.ptr<float>(), 3,
                nullptr, 0, 1.0f,
                kN, kLobes, kLr, kBeta2, 1e-15f, bc2,
                0.0f, 4.0f, 0.005f, 0.002f, bp.ptr<float>(),
                step, false, false, nullptr, 0u, gid_to_vis.ptr<int32_t>(), false);
            fast_lfs::optimizer::adam_step_sb_shrank_from_color(
                sb_fast.ptr<__half>(), reinterpret_cast<uint16_t*>(v_fast.ptr<uint8_t>()), lazy_fast.ptr<int32_t>(),
                vc.ptr<float>(), dirs.ptr<float>(), vm_fast.ptr<float>(), 3,
                nullptr, 0, 1.0f,
                kN, kLobes, kLr, kBeta2, 1e-15f, bc2,
                0.0f, 4.0f, 0.005f, 0.002f, bp.ptr<float>(),
                step, allow_lazy_fast, false, nullptr, 0u, gid_to_vis.ptr<int32_t>(), allow_lazy_fast);
        }
        // Flush both at step 115
        fast_lfs::optimizer::adam_step_sb_shrank_from_color(
            sb_fast.ptr<__half>(), reinterpret_cast<uint16_t*>(v_fast.ptr<uint8_t>()), lazy_fast.ptr<int32_t>(),
            nullptr, nullptr, nullptr, 3,
            nullptr, 0, 1.0f,
            kN, kLobes, kLr, kBeta2, 1e-15f,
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
        // Verify non-zero inactive v_state flushed accurately to exact analytical beta2^15 decay
        // (lazy single-shot decay avoids 14x deterministic round-to-nearest drift when sr_seed==0).
        const auto v_fast_cpu = v_fast.cpu().contiguous();
        const auto* const vf_u16 = reinterpret_cast<const uint16_t*>(v_fast_cpu.ptr<uint8_t>());
        const uint16_t expected_inactive_code =
            geosun::splat::training::sb_shrank::encode_v(1.0e-4f * static_cast<float>(std::pow(static_cast<double>(kBeta2), 15)));
        const size_t groups_per_splat = static_cast<size_t>(kLobes * geosun::splat::training::sb_shrank::kGroupsPerLobe);
        for (size_t i = 256u * groups_per_splat; i < static_cast<size_t>(kN) * groups_per_splat; ++i) {
            const int diff = std::abs(static_cast<int>(vf_u16[i]) - static_cast<int>(expected_inactive_code));
            EXPECT_LE(diff, 1) << "v_state flush mismatch vs exact beta2^15 at group " << i;
        }
        const size_t g300 = 300u * groups_per_splat;
        EXPECT_LT(vf_u16[g300], init_code);
        EXPECT_GT(vf_u16[g300], 0u);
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
        Tensor pk_dense = Tensor::zeros({kN}, Device::CUDA, DataType::Float16);
        Tensor pk_sparse = Tensor::zeros({kN}, Device::CUDA, DataType::Float16);
        Tensor rnd_dense = Tensor::zeros({kN}, Device::CUDA, DataType::Float16);
        Tensor rnd_sparse = Tensor::zeros({kN}, Device::CUDA, DataType::Float16);
        Tensor rc_dense = Tensor::zeros({kN}, Device::CUDA, DataType::Float16);
        Tensor rc_sparse = Tensor::zeros({kN}, Device::CUDA, DataType::Float16);

        Tensor rw_dense = Tensor::zeros({kN}, Device::CUDA);
        Tensor rw_sparse = Tensor::zeros({kN}, Device::CUDA);
        Tensor di_dense = Tensor::zeros({4, kN}, Device::CUDA);
        Tensor di_sparse = Tensor::zeros({4, kN}, Device::CUDA);
        Tensor cv_dense = Tensor::zeros({kN}, Device::CUDA, DataType::Float16);
        Tensor cv_sparse = Tensor::zeros({kN}, Device::CUDA, DataType::Float16);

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
                rw_dense.ptr<float>(), di_dense.ptr<float>(), kN, cv_dense.ptr<__half>());
            launch_fold_densification_error_view_sum_and_zero_sparse(
                rw_sparse.ptr<float>(), di_sparse.ptr<float>(), kN,
                vis.ptr<int32_t>(), vis.numel(), cv_sparse.ptr<__half>());

            // Non-refining step behavior: keep step_peak through Adam, then sparse-zero
            launch_blend_peak_update(
                sp_dense.ptr<float>(), pk_dense.ptr<__half>(), rnd_dense.ptr<__half>(),
                kDecay, kN, nullptr, rc_dense.ptr<__half>(), false);
            sp_dense.zero_();

            scale *= static_cast<double>(kDecay);
            const float inv_scale = static_cast<float>(1.0 / scale);
            launch_blend_peak_update_sparse(
                sp_sparse.ptr<float>(), pk_sparse.ptr<__half>(), rnd_sparse.ptr<__half>(),
                inv_scale, kN, vis.ptr<int32_t>(), vis.numel(), nullptr, rc_sparse.ptr<__half>(), false);
            launch_zero_float_at_indices(
                sp_sparse.ptr<float>(), vis.ptr<int32_t>(), vis.numel(), kN, nullptr);
        }

        launch_scale_fp16_inplace(pk_sparse.ptr<__half>(), static_cast<float>(scale), kN, nullptr);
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
        expect_vec_near(pk_sparse, pk_dense, 2e-3f);
        expect_vec_near(rnd_sparse, rnd_dense, 0.0f);
        expect_vec_near(rc_sparse, rc_dense, 0.0f);
        expect_vec_near(rw_sparse, rw_dense, 1e-5f);
        expect_vec_near(cv_sparse, cv_dense, 0.0f);
        expect_vec_near(di_sparse, di_dense, 1e-5f);
    }

    TEST(Phase2PerfTest, FusedBuildPruneMaskMatchesReferenceAndRespectsFreeCapsules) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training::mrnf_strategy;

        constexpr size_t kN = 8;
        // 0: low opacity (-6.0) -> prune
        // 1: zero quat -> prune
        // 2: all 3 scales collapsed (-24) -> prune
        // 3: 1-axis pancake (-24, -2, -2) -> MUST NOT prune
        // 4: low-opacity (~0.018, > 1/255) -> MUST NOT prune (handled by retire/exchange)
        // 5: low-opacity (~0.018, > 1/255) -> MUST NOT prune
        // 6: free slot with low opacity -> false (already free)
        // 7: healthy splat inside camera capsule -> prune by capsule
        const std::vector<float> opacities = {
            -6.0f, 1.0f, 1.0f, 1.0f, -4.0f, -4.0f, -6.0f, 1.0f};
        std::vector<float> rots(kN * 4, 0.0f);
        for (size_t i = 0; i < kN; ++i) {
            rots[i * 4 + 0] = (i == 1) ? 0.0f : 1.0f;
        }
        std::vector<float> scales(kN * 3, -2.0f);
        scales[2 * 3 + 0] = -24.0f;
        scales[2 * 3 + 1] = -24.0f;
        scales[2 * 3 + 2] = -24.0f;
        scales[3 * 3 + 0] = -24.0f; // single thin axis only

        std::vector<uint8_t> free_h(kN, 0);
        free_h[6] = 1;

        std::vector<float> means_h(kN * 3, 10.0f);
        means_h[7 * 3 + 0] = 0.0f;
        means_h[7 * 3 + 1] = 0.0f;
        means_h[7 * 3 + 2] = 0.0f;

        const Tensor t_op = Tensor::from_vector(opacities, {kN}, Device::CUDA);
        const Tensor t_rot = Tensor::from_vector(rots, {kN, 4}, Device::CUDA);
        const Tensor t_sc = Tensor::from_vector(scales, {kN, 3}, Device::CUDA);
        const Tensor t_means = Tensor::from_vector(means_h, {kN, 3}, Device::CUDA);
        const Tensor t_caps = Tensor::from_vector(
            std::vector<float>{0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f}, {1, 8}, Device::CUDA);

        Tensor t_free = Tensor::empty({kN}, Device::CUDA, DataType::Bool);
        ASSERT_EQ(cudaMemcpy(t_free.ptr<bool>(), free_h.data(), kN, cudaMemcpyHostToDevice), cudaSuccess);

        Tensor t_mask = Tensor::empty({kN}, Device::CUDA, DataType::Bool);
        launch_build_mrnf_prune_mask(
            t_op.ptr<float>(), t_rot.ptr<float>(), t_sc.ptr<float>(),
            t_free.ptr<bool>(),
            -5.54126358f, -23.0258509f,
            kN, t_mask.ptr<bool>());
        launch_mark_camera_free_space_prune(
            t_means.ptr<float>(), t_caps.ptr<float>(), 1, kN,
            t_mask.ptr<bool>(), nullptr, t_free.ptr<bool>());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        uint8_t got[kN]{};
        ASSERT_EQ(cudaMemcpy(got, t_mask.ptr<bool>(), kN, cudaMemcpyDeviceToHost), cudaSuccess);
        const uint8_t expected[kN] = {1, 1, 1, 0, 0, 0, 0, 1};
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

    TEST(Phase2PerfTest, CropboxLrScaleAndEmptyMaskPreserveLazySteps) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        constexpr size_t kN = 512; // 2 blocks of 256
        Tensor rots = Tensor::zeros({kN, 4}, Device::CUDA);
        rots.slice(1, 0, 1).fill_(1.0f);
        SplatData splats(
            0,
            Tensor::full({kN, 3}, 0.25f, Device::CUDA),
            Tensor::zeros({kN, 1, 3}, Device::CUDA),
            Tensor::empty({kN, 0, 3}, Device::CUDA),
            Tensor::full({kN, 3}, -2.0f, Device::CUDA),
            std::move(rots),
            Tensor::full({kN, 1}, 0.4f, Device::CUDA),
            1.0f);

        AdamConfig cfg;
        AdamOptimizer opt(splats, cfg);
        opt.allocate_gradients();
        opt.zero_grad(0);

        std::vector<float> bp_host(kN, 0.0f);
        std::vector<float> g3_host(kN * 3, 0.0f);
        for (size_t i = 0; i < 16; ++i) {
            bp_host[i] = 0.5f;
            g3_host[i * 3 + 0] = 0.05f;
        }
        const Tensor bp = Tensor::from_vector(bp_host, {kN}, Device::CUDA);
        const Tensor g3 = Tensor::from_vector(g3_host, {kN, 3}, Device::CUDA);

        // Advance past step_count > 100 so Lazy Adam engages on block 1.
        for (int s = 1; s <= 105; ++s) {
            opt.get_grad(ParamType::Means).copy_from(g3);
            opt.set_gut_regularization({
                .blend_peak = bp.ptr<float>(),
                .trust_blend_peak_for_active = true,
            });
            opt.step(s);
        }
        ASSERT_TRUE(opt.has_lazy_pending());

        // Changing cropbox_lr_scale without an active crop_damping_mask must not flush lazy steps.
        opt.set_cropbox_lr_scale(0.1f);
        EXPECT_TRUE(opt.has_lazy_pending());
        // Setting identical scale repeatedly must also be a no-op.
        opt.set_cropbox_lr_scale(0.1f);
        EXPECT_TRUE(opt.has_lazy_pending());
        // Setting an empty mask when already empty must not flush lazy steps.
        opt.set_crop_damping_mask({});
        EXPECT_TRUE(opt.has_lazy_pending());

        // Installing a real mask must flush pending lazy steps.
        std::vector<bool> mask_h(kN, false);
        mask_h[300] = true;
        opt.set_crop_damping_mask(Tensor::from_vector(mask_h, {kN}, Device::CUDA));
        EXPECT_FALSE(opt.has_lazy_pending());

        // Advance lazily again with mask installed.
        opt.get_grad(ParamType::Means).copy_from(g3);
        opt.set_gut_regularization({
            .blend_peak = bp.ptr<float>(),
            .trust_blend_peak_for_active = true,
        });
        opt.step(106);
        ASSERT_TRUE(opt.has_lazy_pending());

        // Re-setting identical scale with an active mask must still preserve lazy steps.
        opt.set_cropbox_lr_scale(0.1f);
        EXPECT_TRUE(opt.has_lazy_pending());

        // Changing scale while a damping mask is active must flush pending lazy steps.
        opt.set_cropbox_lr_scale(0.25f);
        EXPECT_FALSE(opt.has_lazy_pending());
    }

    TEST(Phase2PerfTest, SparseRayDepthWithLazyMeansAndScalingParity) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        constexpr size_t kN = 512; // 2 blocks of 256
        auto make_splats = [&]() {
            Tensor rots = Tensor::zeros({kN, 4}, Device::CUDA);
            rots.slice(1, 0, 1).fill_(1.0f);
            std::vector<float> means_h(kN * 3, 0.0f);
            for (size_t i = 0; i < kN; ++i) {
                means_h[i * 3 + 0] = 0.2f + 0.001f * static_cast<float>(i);
                means_h[i * 3 + 1] = -0.1f;
                means_h[i * 3 + 2] = 4.0f;
            }
            return SplatData(
                0,
                Tensor::from_vector(means_h, {kN, 3}, Device::CUDA),
                Tensor::zeros({kN, 1, 3}, Device::CUDA),
                Tensor::empty({kN, 0, 3}, Device::CUDA),
                Tensor::full({kN, 3}, -2.0f, Device::CUDA),
                std::move(rots),
                Tensor::full({kN, 1}, 0.4f, Device::CUDA),
                1.0f);
        };

        auto splat_ref = make_splats();
        auto splat_fast = make_splats();
        AdamConfig cfg;
        AdamOptimizer opt_ref(splat_ref, cfg);
        AdamOptimizer opt_fast(splat_fast, cfg);
        opt_ref.allocate_gradients();
        opt_fast.allocate_gradients();
        opt_ref.zero_grad(0);
        opt_fast.zero_grad(0);

        Tensor rd_ref = Tensor::full({kN, 6}, -1.0f, Device::CUDA);
        Tensor rd_fast = Tensor::full({kN, 6}, -1.0f, Device::CUDA);
        opt_ref.set_ray_depth(rd_ref, 0.01f);
        opt_fast.set_ray_depth(rd_fast, 0.01f);

        const Tensor cam_a = Tensor::from_vector({0.0f, 0.0f, 0.0f}, {3}, Device::CUDA);
        const Tensor cam_b = Tensor::from_vector({1.0f, 0.2f, 0.0f}, {3}, Device::CUDA);

        std::vector<float> bp0_h(kN, 0.0f);
        std::vector<float> g3_0_h(kN * 3, 0.0f);
        for (size_t i = 0; i < 32; ++i) {
            bp0_h[i] = 0.4f;
            g3_0_h[i * 3 + 0] = 0.03f;
            g3_0_h[i * 3 + 1] = -0.02f;
            g3_0_h[i * 3 + 2] = 0.04f;
        }
        const Tensor bp0 = Tensor::from_vector(bp0_h, {kN}, Device::CUDA);
        const Tensor g3_0 = Tensor::from_vector(g3_0_h, {kN, 3}, Device::CUDA);

        std::vector<float> bp1_h(kN, 0.0f);
        std::vector<float> g3_1_h(kN * 3, 0.0f);
        for (size_t i = 256; i < 288; ++i) {
            bp1_h[i] = 0.35f;
            g3_1_h[i * 3 + 0] = -0.025f;
            g3_1_h[i * 3 + 1] = 0.015f;
            g3_1_h[i * 3 + 2] = 0.03f;
        }
        const Tensor bp1 = Tensor::from_vector(bp1_h, {kN}, Device::CUDA);
        const Tensor g3_1 = Tensor::from_vector(g3_1_h, {kN, 3}, Device::CUDA);

        auto mark_block_active = [&](AdamOptimizer& opt, const Tensor& bp, const size_t active_block) {
            uint8_t* abp = opt.prepare_active_block_bp(kN, bp.ptr<float>(), nullptr);
            ASSERT_NE(abp, nullptr);
            const uint8_t all_warps = 0xffu;
            ASSERT_EQ(cudaMemcpy(abp + active_block, &all_warps, 1, cudaMemcpyHostToDevice), cudaSuccess);
        };

        // Steps 1..110: only block 0 active (past step 100, block 1 stays lazy on opt_fast).
        for (int s = 1; s <= 110; ++s) {
            const float* cam_ptr = (s % 2 == 0) ? cam_b.ptr<float>() : cam_a.ptr<float>();

            opt_ref.get_grad(ParamType::Means).copy_from(g3_0);
            opt_ref.get_grad(ParamType::Scaling).copy_from(g3_0);
            opt_ref.set_ray_depth_view(cam_ptr, 100.0f);
            opt_ref.set_gut_regularization({
                .blend_peak = bp0.ptr<float>(),
                .log_scale_weight = 0.001f,
                .trust_blend_peak_for_active = false,
            });
            opt_ref.step(s);

            opt_fast.get_grad(ParamType::Means).copy_from(g3_0);
            opt_fast.get_grad(ParamType::Scaling).copy_from(g3_0);
            opt_fast.set_ray_depth_view(cam_ptr, 100.0f);
            mark_block_active(opt_fast, bp0, 0);
            opt_fast.set_gut_regularization({
                .blend_peak = bp0.ptr<float>(),
                .log_scale_weight = 0.001f,
                .trust_blend_peak_for_active = true,
            });
            opt_fast.step(s);
        }
        EXPECT_TRUE(opt_fast.has_lazy_pending());

        // Steps 111..114: wake up block 1 with ray_depth enabled to verify catchup + commit parity.
        for (int s = 111; s <= 114; ++s) {
            const float* cam_ptr = (s % 2 == 0) ? cam_b.ptr<float>() : cam_a.ptr<float>();

            opt_ref.get_grad(ParamType::Means).copy_from(g3_1);
            opt_ref.get_grad(ParamType::Scaling).copy_from(g3_1);
            opt_ref.set_ray_depth_view(cam_ptr, 100.0f);
            opt_ref.set_gut_regularization({
                .blend_peak = bp1.ptr<float>(),
                .log_scale_weight = 0.001f,
                .trust_blend_peak_for_active = false,
            });
            opt_ref.step(s);

            opt_fast.get_grad(ParamType::Means).copy_from(g3_1);
            opt_fast.get_grad(ParamType::Scaling).copy_from(g3_1);
            opt_fast.set_ray_depth_view(cam_ptr, 100.0f);
            mark_block_active(opt_fast, bp1, 1);
            opt_fast.set_gut_regularization({
                .blend_peak = bp1.ptr<float>(),
                .log_scale_weight = 0.001f,
                .trust_blend_peak_for_active = true,
            });
            opt_fast.step(s);
        }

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
        check_equal(splat_fast.means(), splat_ref.means(), 1e-5f);
        check_equal(splat_fast.scaling_raw(), splat_ref.scaling_raw(), 1e-5f);
        check_equal(rd_fast, rd_ref, 1e-5f);
    }

    TEST(Phase2PerfTest, ChunkAabbCompactProjectionParityAcrossCameras) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;

        constexpr uint32_t kBlocks = 32;
        constexpr uint32_t kN = kBlocks * 256u;
        constexpr uint32_t kW = 320;
        constexpr uint32_t kH = 320;
        constexpr float kNear = 0.05f;
        constexpr float kFar = 60.0f;

        std::vector<float> means_h(kN * 3, 0.0f);
        std::vector<float> quats_h(kN * 4, 0.0f);
        std::vector<float> scales_h(kN * 3, std::log(0.12f));
        std::vector<float> opacs_h(kN, 2.0f);

        auto lcg = [state = uint32_t{0xC0FFEE11u}]() mutable -> float {
            state = state * 1664525u + 1013904223u;
            return static_cast<float>((state >> 8) & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
        };

        for (uint32_t i = 0; i < kN; ++i) {
            quats_h[i * 4 + 0] = 1.0f;
            const uint32_t b = i / 256u;
            const float u = lcg() * 2.0f - 1.0f;
            const float v = lcg() * 2.0f - 1.0f;
            const float w = lcg() * 2.0f - 1.0f;
            float x = 0.0f, y = 0.0f, z = 5.0f;
            if (b < 8u) {
                // Front visible & wide-angle clusters
                const float angle = (static_cast<float>(b) - 3.5f) * 0.35f;
                x = std::sin(angle) * 10.0f + u * 0.6f;
                y = v * 3.0f;
                z = std::cos(angle) * 10.0f + w * 0.6f;
            } else if (b < 14u) {
                // Deep rear hemisphere (strictly behind camera / outside fisheye cone)
                x = u * 1.2f + (static_cast<float>(b - 8u) - 2.5f) * 0.8f;
                y = v * 1.2f;
                z = -12.0f - static_cast<float>(b - 8u) * 2.5f + w * 0.5f;
            } else if (b < 16u) {
                // Near ~100-115 deg rim (straddles dual-fisheye cone)
                x = 12.0f + u * 2.0f;
                y = v * 2.0f;
                z = -2.0f + w * 2.5f;
            } else if (b < 20u) {
                // Outside pinhole left/right/top/bottom frustum planes
                const float side = (b % 2u == 0u) ? -1.0f : 1.0f;
                if (b < 18u) {
                    x = side * 25.0f + u * 0.8f;
                    y = v * 0.8f;
                    z = 6.0f + w * 0.5f;
                } else {
                    x = u * 0.8f;
                    y = side * 25.0f + v * 0.8f;
                    z = 6.0f + w * 0.5f;
                }
            } else if (b < 22u) {
                // Straddling pinhole left/right margin boundary
                x = (b == 20u ? -7.0f : 7.0f) + u * 1.5f;
                y = v * 1.5f;
                z = 5.0f + w * 0.5f;
            } else if (b < 24u) {
                // Beyond far_plane
                x = u * 2.0f;
                y = v * 2.0f;
                z = 85.0f + static_cast<float>(b - 22u) * 10.0f + w * 1.0f;
            } else if (b == 24u) {
                // Inside near_plane
                x = u * 0.01f;
                y = v * 0.01f;
                z = 0.01f + w * 0.005f;
            } else if (b == 25u) {
                // All non-finite block
                x = std::numeric_limits<float>::quiet_NaN();
                y = std::numeric_limits<float>::infinity();
                z = 5.0f;
            } else if (b == 26u) {
                // Mixed non-finite block with 1 valid centered splat
                if ((i % 256u) == 137u) {
                    x = 0.1f;
                    y = -0.1f;
                    z = 8.0f;
                } else {
                    x = std::numeric_limits<float>::quiet_NaN();
                    y = 0.0f;
                    z = 5.0f;
                }
            } else {
                // Compact random spatial chunks across [-30, 30]^3
                const float cx = (static_cast<float>((b * 37u) % 11u) - 5.0f) * 5.0f;
                const float cy = (static_cast<float>((b * 53u) % 9u) - 4.0f) * 5.0f;
                const float cz = (static_cast<float>((b * 29u) % 11u) - 4.0f) * 5.0f;
                x = cx + u * 0.9f;
                y = cy + v * 0.9f;
                z = cz + w * 0.9f;
            }
            means_h[i * 3 + 0] = x;
            means_h[i * 3 + 1] = y;
            means_h[i * 3 + 2] = z;
        }

        const Tensor means = Tensor::from_vector(means_h, {kN, 3}, Device::CUDA);
        const Tensor quats = Tensor::from_vector(quats_h, {kN, 4}, Device::CUDA);
        const Tensor scales = Tensor::from_vector(scales_h, {kN, 3}, Device::CUDA);
        const Tensor opacs = Tensor::from_vector(opacs_h, {kN}, Device::CUDA);
        Tensor chunk_aabb = Tensor::empty({kBlocks, 8}, Device::CUDA, DataType::Float32);
        gsplat_lfs::launch_build_chunk_aabb(means.ptr<float>(), kN, chunk_aabb.ptr<float>(), nullptr);

        // Non-trivial rotated camera pose (start & end for rolling shutter).
        auto make_viewmat = [](const float yaw, const float pitch, const float tx, const float ty, const float tz) {
            const float cy = std::cos(yaw), sy = std::sin(yaw);
            const float cp = std::cos(pitch), sp = std::sin(pitch);
            // R = Rx(pitch) * Ry(yaw)
            return Tensor::from_vector(
                {cy, 0.0f, sy, tx,
                 sp * sy, cp, -sp * cy, ty,
                 -cp * sy, sp, cp * cy, tz,
                 0.0f, 0.0f, 0.0f, 1.0f},
                {1, 4, 4}, Device::CUDA);
        };
        const Tensor vm0 = make_viewmat(0.18f, -0.09f, 0.4f, -0.2f, 0.7f);
        const Tensor vm1 = make_viewmat(0.24f, -0.06f, 0.55f, -0.15f, 0.62f);

        // Japan-like dual-fisheye lens coefficients (scaled to 320x320).
        const float fx_fish = 112.0f, fy_fish = 111.5f, cx_fish = 160.2f, cy_fish = 159.8f;
        const Tensor K_fish = Tensor::from_vector(
            {fx_fish, 0.0f, cx_fish,
             0.0f, fy_fish, cy_fish,
             0.0f, 0.0f, 1.0f},
            {1, 3, 3}, Device::CUDA);
        const std::array<float, 4> k_fish_h = {0.03606f, -0.01987f, 0.00317f, -0.00086f};
        const Tensor radial_fish = Tensor::from_vector(
            std::vector<float>(k_fish_h.begin(), k_fish_h.end()), {1, 4}, Device::CUDA);
        const Tensor thin_prism = Tensor::from_vector({0.001f, -0.0015f, 0.0005f, -0.0004f}, {1, 4}, Device::CUDA);

        const Tensor K_pin = Tensor::from_vector(
            {220.0f, 0.0f, 160.0f,
             0.0f, 220.0f, 160.0f,
             0.0f, 0.0f, 1.0f},
            {1, 3, 3}, Device::CUDA);
        const Tensor radial_pin = Tensor::from_vector({-0.08f, 0.02f, 0.0f, 0.0f, 0.0f, 0.0f}, {1, 6}, Device::CUDA);
        const Tensor tang_pin = Tensor::from_vector({0.001f, -0.001f}, {1, 2}, Device::CUDA);
        const Tensor K_equi = Tensor::from_vector(
            {static_cast<float>(kW), 0.0f, 0.0f,
             0.0f, static_cast<float>(kH), 0.0f,
             0.0f, 0.0f, 1.0f},
            {1, 3, 3}, Device::CUDA);

        const float max_diag_x = std::max(static_cast<float>(kW) - cx_fish, cx_fish);
        const float max_diag_y = std::max(static_cast<float>(kH) - cy_fish, cy_fish);
        const float max_r_px = std::sqrt(max_diag_x * max_diag_x + max_diag_y * max_diag_y);
        const float max_r_dist = std::max(max_r_px / fx_fish, max_r_px / fy_fish);
        const float precomp_max_angle = geosun::splat::core::fisheye::compute_fisheye_max_angle<float>(
            k_fish_h[0], k_fish_h[1], k_fish_h[2], k_fish_h[3], max_r_dist);

        struct CompactOut {
            uint32_t nnz = 0;
            uint32_t culled_blocks = 0;
            std::vector<int32_t> gids;
            std::vector<int32_t> radii;
            std::vector<float> means2d;
            std::vector<float> depths;
            std::vector<float> conics;
        };

        auto run_case = [&](const ::CameraModelType cam_model, const ShutterType rs_type,
                            const Tensor& K_t, const float* rad_p, const float* tan_p, const float* tp_p,
                            const float* aabb_p, const float precomp_ang) -> CompactOut {
            Tensor vis_gids = Tensor::empty({kN}, Device::CUDA, DataType::Int32);
            Tensor radii = Tensor::empty({kN, 2}, Device::CUDA, DataType::Int32);
            Tensor means2d = Tensor::empty({kN, 2}, Device::CUDA, DataType::Float32);
            Tensor depths = Tensor::empty({kN}, Device::CUDA, DataType::Float32);
            Tensor conics = Tensor::empty({kN, 3}, Device::CUDA, DataType::Float32);
            Tensor d_counters = Tensor::zeros({2}, Device::CUDA, DataType::Int32);
            UnscentedTransformParameters ut_params{};
            gsplat_lfs::projection_ut_3dgs_compact(
                means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(), opacs.ptr<float>(),
                vm0.ptr<float>(), rs_type == ShutterType::GLOBAL ? nullptr : vm1.ptr<float>(),
                K_t.ptr<float>(), kN, kW, kH,
                0.3f, kNear, kFar, 0.0f, false,
                cam_model, ut_params, rs_type,
                rad_p, tan_p, tp_p,
                kN, vis_gids.ptr<int32_t>(), radii.ptr<int32_t>(),
                means2d.ptr<float>(), depths.ptr<float>(), conics.ptr<float>(),
                nullptr, nullptr, nullptr,
                reinterpret_cast<uint32_t*>(d_counters.ptr<int32_t>()), nullptr,
                aabb_p,
                aabb_p != nullptr ? reinterpret_cast<uint32_t*>(d_counters.ptr<int32_t>()) + 1 : nullptr,
                precomp_ang);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            const auto counters = d_counters.cpu().to_vector_int();
            CompactOut out;
            out.nnz = static_cast<uint32_t>(counters[0]);
            out.culled_blocks = static_cast<uint32_t>(counters[1]);
            const auto raw_gids = vis_gids.slice(0, 0, out.nnz).cpu().to_vector_int();
            const auto raw_radii = radii.slice(0, 0, out.nnz).cpu().to_vector_int();
            const auto raw_m2d = means2d.slice(0, 0, out.nnz).cpu().to_vector();
            const auto raw_dep = depths.slice(0, 0, out.nnz).cpu().to_vector();
            const auto raw_con = conics.slice(0, 0, out.nnz).cpu().to_vector();

            // Atomic compaction order across blocks is nondeterministic; sort by gid before comparing.
            std::vector<uint32_t> order(out.nnz);
            for (uint32_t i = 0; i < out.nnz; ++i) order[i] = i;
            std::sort(order.begin(), order.end(),
                      [&](uint32_t a, uint32_t b) { return raw_gids[a] < raw_gids[b]; });
            out.gids.resize(out.nnz);
            out.radii.resize(out.nnz * 2u);
            out.means2d.resize(out.nnz * 2u);
            out.depths.resize(out.nnz);
            out.conics.resize(out.nnz * 3u);
            for (uint32_t k = 0; k < out.nnz; ++k) {
                const uint32_t src = order[k];
                out.gids[k] = raw_gids[src];
                out.radii[k * 2 + 0] = raw_radii[src * 2 + 0];
                out.radii[k * 2 + 1] = raw_radii[src * 2 + 1];
                out.means2d[k * 2 + 0] = raw_m2d[src * 2 + 0];
                out.means2d[k * 2 + 1] = raw_m2d[src * 2 + 1];
                out.depths[k] = raw_dep[src];
                out.conics[k * 3 + 0] = raw_con[src * 3 + 0];
                out.conics[k * 3 + 1] = raw_con[src * 3 + 1];
                out.conics[k * 3 + 2] = raw_con[src * 3 + 2];
            }
            return out;
        };

        auto verify_parity = [&](const char* label, const ::CameraModelType cam_model, const ShutterType rs_type,
                                 const Tensor& K_t, const float* rad_p, const float* tan_p, const float* tp_p,
                                 const float precomp_ang) {
            const auto ref = run_case(cam_model, rs_type, K_t, rad_p, tan_p, tp_p, nullptr, -1.0f);
            const auto fast = run_case(cam_model, rs_type, K_t, rad_p, tan_p, tp_p, chunk_aabb.ptr<float>(), precomp_ang);
            EXPECT_GT(ref.nnz, 0u) << label;
            EXPECT_GT(fast.culled_blocks, 0u) << label << " expected nonzero culled blocks";
            ASSERT_EQ(fast.nnz, ref.nnz) << label << " nnz mismatch (false cull or extra splat)";
            EXPECT_EQ(fast.gids, ref.gids) << label << " visible gid set mismatch";
            EXPECT_EQ(fast.radii, ref.radii) << label << " radii mismatch";
            for (size_t i = 0; i < ref.means2d.size(); ++i) {
                EXPECT_FLOAT_EQ(fast.means2d[i], ref.means2d[i]) << label << " means2d[" << i << "]";
            }
            for (size_t i = 0; i < ref.depths.size(); ++i) {
                EXPECT_FLOAT_EQ(fast.depths[i], ref.depths[i]) << label << " depths[" << i << "]";
            }
            for (size_t i = 0; i < ref.conics.size(); ++i) {
                EXPECT_FLOAT_EQ(fast.conics[i], ref.conics[i]) << label << " conics[" << i << "]";
            }
            // Verify mixed-NaN block 26's valid splat (gid = 26 * 256 + 137) was never falsely culled.
            const int32_t mixed_valid_gid = static_cast<int32_t>(26u * 256u + 137u);
            const bool ref_has = std::binary_search(ref.gids.begin(), ref.gids.end(), mixed_valid_gid);
            const bool fast_has = std::binary_search(fast.gids.begin(), fast.gids.end(), mixed_valid_gid);
            EXPECT_EQ(fast_has, ref_has) << label << " mixed-NaN block valid splat mismatch";
        };

        verify_parity("FISHEYE_GLOBAL", ::CameraModelType::FISHEYE, ShutterType::GLOBAL,
                      K_fish, radial_fish.ptr<float>(), nullptr, nullptr, precomp_max_angle);
        verify_parity("FISHEYE_ROLLING", ::CameraModelType::FISHEYE, ShutterType::ROLLING_TOP_TO_BOTTOM,
                      K_fish, radial_fish.ptr<float>(), nullptr, nullptr, precomp_max_angle);
        verify_parity("THIN_PRISM_GLOBAL", ::CameraModelType::THIN_PRISM_FISHEYE, ShutterType::GLOBAL,
                      K_fish, radial_fish.ptr<float>(), nullptr, thin_prism.ptr<float>(), precomp_max_angle);
        verify_parity("THIN_PRISM_ROLLING", ::CameraModelType::THIN_PRISM_FISHEYE, ShutterType::ROLLING_TOP_TO_BOTTOM,
                      K_fish, radial_fish.ptr<float>(), nullptr, thin_prism.ptr<float>(), precomp_max_angle);
        verify_parity("PERFECT_PINHOLE_GLOBAL", ::CameraModelType::PINHOLE, ShutterType::GLOBAL,
                      K_pin, nullptr, nullptr, nullptr, -1.0f);
        verify_parity("OPENCV_PINHOLE_GLOBAL", ::CameraModelType::PINHOLE, ShutterType::GLOBAL,
                      K_pin, radial_pin.ptr<float>(), tang_pin.ptr<float>(), nullptr, -1.0f);
        verify_parity("OPENCV_PINHOLE_ROLLING", ::CameraModelType::PINHOLE, ShutterType::ROLLING_TOP_TO_BOTTOM,
                      K_pin, radial_pin.ptr<float>(), tang_pin.ptr<float>(), nullptr, -1.0f);
        verify_parity("EQUIRECTANGULAR_GLOBAL", ::CameraModelType::EQUIRECTANGULAR, ShutterType::GLOBAL,
                      K_equi, nullptr, nullptr, nullptr, -1.0f);
    }

    TEST(Phase2PerfTest, ChunkAabbFisheyeHugeOutlierDoesNotCullHealthyNeighbors) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;

        // 2 blocks of 256: each block has 255 healthy in-front splats + 1 finite outlier whose
        // squared coordinate overflows float32 (> 1.85e19f). Must NEVER overflow denom_lo / denom_hi
        // into false chunk culling of the 255 healthy neighbors.
        constexpr uint32_t kBlocks = 2u;
        constexpr uint32_t kN = kBlocks * 256u;
        constexpr uint32_t kW = 320u;
        constexpr uint32_t kH = 320u;

        std::vector<float> means_h(kN * 3u, 0.0f);
        std::vector<float> quats_h(kN * 4u, 0.0f);
        std::vector<float> scales_h(kN * 3u, std::log(0.15f));
        std::vector<float> opacs_h(kN, 2.0f);
        for (uint32_t i = 0; i < kN; ++i) {
            quats_h[i * 4u + 0u] = 1.0f;
            const uint32_t local = i % 256u;
            means_h[i * 3u + 0u] = (static_cast<float>(local % 16u) - 7.5f) * 0.08f;
            means_h[i * 3u + 1u] = (static_cast<float>(local / 16u) - 7.5f) * 0.08f;
            means_h[i * 3u + 2u] = 5.0f;
        }
        // Block 0 outlier: huge +Z (would overflow d_max^2 -> denom_lo = +inf with naive sqrtf).
        means_h[255u * 3u + 0u] = 0.0f;
        means_h[255u * 3u + 1u] = 0.0f;
        means_h[255u * 3u + 2u] = 2.0e19f;
        // Block 1 outlier: huge +X/+Y (would overflow r_max^2 -> denom_hi = +inf with naive sqrtf).
        means_h[511u * 3u + 0u] = 2.0e19f;
        means_h[511u * 3u + 1u] = 2.0e19f;
        means_h[511u * 3u + 2u] = 5.0f;

        const Tensor means = Tensor::from_vector(means_h, {kN, 3}, Device::CUDA);
        const Tensor quats = Tensor::from_vector(quats_h, {kN, 4}, Device::CUDA);
        const Tensor scales = Tensor::from_vector(scales_h, {kN, 3}, Device::CUDA);
        const Tensor opacs = Tensor::from_vector(opacs_h, {kN}, Device::CUDA);
        Tensor chunk_aabb = Tensor::empty({kBlocks, 8}, Device::CUDA, DataType::Float32);
        gsplat_lfs::launch_build_chunk_aabb(means.ptr<float>(), kN, chunk_aabb.ptr<float>(), nullptr);

        // Narrow fisheye (max_angle < pi/2 => min_cos > 0) so the front-hemisphere cone branch runs.
        const Tensor viewmat = Tensor::eye(4, Device::CUDA).unsqueeze(0);
        const Tensor K_narrow = Tensor::from_vector(
            {260.0f, 0.0f, 160.0f,
             0.0f, 260.0f, 160.0f,
             0.0f, 0.0f, 1.0f},
            {1, 3, 3}, Device::CUDA);
        const Tensor radial_zero = Tensor::zeros({1, 4}, Device::CUDA);
        const float max_r_dist = std::sqrt(160.0f * 160.0f + 160.0f * 160.0f) / 260.0f;
        const float precomp_max_angle = geosun::splat::core::fisheye::compute_fisheye_max_angle<float>(
            0.0f, 0.0f, 0.0f, 0.0f, max_r_dist);
        ASSERT_LT(precomp_max_angle, 1.5f);

        auto run_compact = [&](const float* aabb_ptr, uint32_t& culled_out) -> uint32_t {
            Tensor vis_gids = Tensor::empty({kN}, Device::CUDA, DataType::Int32);
            Tensor radii = Tensor::empty({kN, 2}, Device::CUDA, DataType::Int32);
            Tensor means2d = Tensor::empty({kN, 2}, Device::CUDA, DataType::Float32);
            Tensor depths = Tensor::empty({kN}, Device::CUDA, DataType::Float32);
            Tensor conics = Tensor::empty({kN, 3}, Device::CUDA, DataType::Float32);
            Tensor d_counters = Tensor::zeros({2}, Device::CUDA, DataType::Int32);
            UnscentedTransformParameters ut_params{};
            gsplat_lfs::projection_ut_3dgs_compact(
                means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(), opacs.ptr<float>(),
                viewmat.ptr<float>(), nullptr, K_narrow.ptr<float>(),
                kN, kW, kH, 0.3f, 0.05f, 100.0f, 0.0f, false,
                ::CameraModelType::FISHEYE, ut_params, ShutterType::GLOBAL,
                radial_zero.ptr<float>(), nullptr, nullptr,
                kN, vis_gids.ptr<int32_t>(), radii.ptr<int32_t>(),
                means2d.ptr<float>(), depths.ptr<float>(), conics.ptr<float>(),
                nullptr, nullptr, nullptr,
                reinterpret_cast<uint32_t*>(d_counters.ptr<int32_t>()), nullptr,
                aabb_ptr,
                aabb_ptr != nullptr ? reinterpret_cast<uint32_t*>(d_counters.ptr<int32_t>()) + 1 : nullptr,
                aabb_ptr != nullptr ? precomp_max_angle : -1.0f);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto c = d_counters.cpu().to_vector_int();
            culled_out = static_cast<uint32_t>(c[1]);
            return static_cast<uint32_t>(c[0]);
        };

        uint32_t ref_culled = 0u;
        uint32_t fast_culled = 0u;
        const uint32_t ref_nnz = run_compact(nullptr, ref_culled);
        const uint32_t fast_nnz = run_compact(chunk_aabb.ptr<float>(), fast_culled);
        EXPECT_EQ(ref_nnz, 510u);
        EXPECT_EQ(fast_nnz, ref_nnz);
        EXPECT_EQ(fast_culled, 0u);
    }

    TEST(Phase2PerfTest, ChunkAabbIncrementalMaintenanceCoversAllMutations) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        constexpr size_t kBlocks = 3;
        constexpr size_t kN = kBlocks * 256u;

        Tensor rots = Tensor::zeros({kN, 4}, Device::CUDA);
        rots.slice(1, 0, 1).fill_(1.0f);
        std::vector<float> means_h(kN * 3, 0.0f);
        for (size_t i = 0; i < kN; ++i) {
            const float b = static_cast<float>(i / 256u);
            means_h[i * 3 + 0] = b * 10.0f + 0.002f * static_cast<float>(i % 256u);
            means_h[i * 3 + 1] = -b * 5.0f;
            means_h[i * 3 + 2] = 5.0f + b;
        }
        SplatData splat(
            0,
            Tensor::from_vector(means_h, {kN, 3}, Device::CUDA),
            Tensor::zeros({kN, 1, 3}, Device::CUDA),
            Tensor::empty({kN, 0, 3}, Device::CUDA),
            Tensor::full({kN, 3}, -2.0f, Device::CUDA),
            std::move(rots),
            Tensor::full({kN, 1}, -8.0f, Device::CUDA), // low opacity so MRNF noise moves means
            1.0f);

        AdamConfig cfg;
        cfg.lr = 0.05f;
        AdamOptimizer opt(splat, cfg);
        opt.allocate_gradients();
        opt.zero_grad(0);

        Tensor rd = Tensor::full({kN, 6}, -1.0f, Device::CUDA);
        opt.set_ray_depth(rd, 0.05f);
        const Tensor cam = Tensor::from_vector({0.0f, 0.0f, 0.0f}, {3}, Device::CUDA);

        float* aabb_ptr = splat.ensure_chunk_aabb(kN, nullptr);
        ASSERT_NE(aabb_ptr, nullptr);
        gsplat_lfs::launch_build_chunk_aabb(splat.means().ptr<float>(), static_cast<uint32_t>(kN), aabb_ptr, nullptr);
        splat.mark_chunk_aabb_valid(kN);
        ASSERT_TRUE(splat.has_valid_chunk_aabb(kN));

        auto assert_aabb_contains_all = [&](const char* phase) {
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto cur_means = splat.means().cpu().to_vector();
            const auto cur_aabb = splat.chunk_aabb_tensor().cpu().to_vector();
            for (size_t i = 0; i < kN; ++i) {
                const size_t b = i / 256u;
                const float* box = cur_aabb.data() + b * 8u;
                for (int d = 0; d < 3; ++d) {
                    const float v = cur_means[i * 3 + d];
                    ASSERT_TRUE(std::isfinite(v));
                    EXPECT_GE(v, box[d] - 1e-6f) << phase << " splat " << i << " dim " << d << " below min";
                    EXPECT_LE(v, box[4 + d] + 1e-6f) << phase << " splat " << i << " dim " << d << " above max";
                }
            }
        };
        assert_aabb_contains_all("initial_build");

        // 1. Adam + ray_depth steps pushing block 0 & block 2 outward (block 1 stays lazy past step 100).
        std::vector<float> bp_h(kN, 0.0f);
        std::vector<float> grad_h(kN * 3, 0.0f);
        for (size_t i = 0; i < 64; ++i) {
            bp_h[i] = 0.5f;
            grad_h[i * 3 + 0] = -1.0f;
            grad_h[i * 3 + 1] = 1.0f;
            grad_h[i * 3 + 2] = -0.8f;
        }
        for (size_t i = 512; i < 576; ++i) {
            bp_h[i] = 0.5f;
            grad_h[i * 3 + 0] = 1.5f;
            grad_h[i * 3 + 1] = -1.2f;
            grad_h[i * 3 + 2] = 0.9f;
        }
        const Tensor bp = Tensor::from_vector(bp_h, {kN}, Device::CUDA);
        const Tensor grad = Tensor::from_vector(grad_h, {kN, 3}, Device::CUDA);
        for (int s = 1; s <= 105; ++s) {
            opt.get_grad(ParamType::Means).copy_from(grad);
            opt.set_ray_depth_view(cam.ptr<float>(), 100.0f);
            uint8_t* abp = opt.prepare_active_block_bp(kN, bp.ptr<float>(), nullptr);
            const uint8_t flags[3] = {0xffu, 0u, 0xffu};
            ASSERT_EQ(cudaMemcpy(abp, flags, 3, cudaMemcpyHostToDevice), cudaSuccess);
            opt.set_gut_regularization({
                .blend_peak = bp.ptr<float>(),
                .trust_blend_peak_for_active = true,
            });
            opt.step(s);
        }
        assert_aabb_contains_all("after_adam_and_ray_depth");

        // 2. MRNF noise injection moves low-opacity splats across all blocks including lazy block 1.
        const Tensor vis = Tensor::ones({kN}, Device::CUDA);
        geosun::splat::training::mrnf_strategy::launch_mrnf_noise_injection(
            splat.means().ptr<float>(),
            splat.opacity_raw().ptr<float>(),
            vis.ptr<float>(),
            0.05f, 100.0f, 1.5f, kN, 12345ULL, nullptr,
            splat.chunk_aabb_ptr_if_valid(kN));
        assert_aabb_contains_all("after_mrnf_noise");

        // 3. Flush lazy steps updates block 1 and preserves AABB containment.
        opt.flush_lazy_steps();
        assert_aabb_contains_all("after_flush_lazy");

        // 4. Layout mutation invalidates cached AABB cleanly.
        splat.note_param_layout_changed();
        EXPECT_FALSE(splat.has_valid_chunk_aabb(kN));
        EXPECT_EQ(splat.chunk_aabb_ptr_if_valid(kN), nullptr);
    }

    TEST(Phase2PerfTest, FusedLazyGutRegLossReadbackMatchesReference) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        constexpr size_t kN = 1024; // 4 blocks of 256
        std::vector<float> means_h(kN * 3, 0.0f);
        std::vector<float> scales_h(kN * 3, 0.0f);
        std::vector<float> sh0_h(kN * 3, 0.0f);
        std::vector<float> op_h(kN, 0.0f);
        std::vector<float> rot_h(kN * 4, 0.0f);
        for (size_t i = 0; i < kN; ++i) {
            means_h[i * 3 + 0] = static_cast<float>(i % 64) * 0.1f;
            means_h[i * 3 + 1] = static_cast<float>((i / 64) % 16) * 0.1f;
            means_h[i * 3 + 2] = 2.0f;
            // Mix of isotropic, flat surfel, and elongated needle scales.
            scales_h[i * 3 + 0] = -3.0f + 0.01f * static_cast<float>(i % 50);
            scales_h[i * 3 + 1] = -4.2f + 0.02f * static_cast<float>(i % 30);
            scales_h[i * 3 + 2] = -6.8f + 0.03f * static_cast<float>(i % 20);
            op_h[i] = -1.5f + 0.01f * static_cast<float>(i % 300);
            rot_h[i * 4 + 0] = 1.0f;
            // Keep most sh0 inside [lo, hi], but put OOB entries in block 0 (active)
            // and block 2 (inactive) to verify lazy sh0_oob_block handling.
            sh0_h[i * 3 + 0] = 0.2f;
            sh0_h[i * 3 + 1] = 0.1f;
            sh0_h[i * 3 + 2] = -0.2f;
        }
        // OOB sh0 values (kSh0=0.28209, lo=-1.772, hi(1.5)=3.545).
        sh0_h[5 * 3 + 0] = 5.2f;
        sh0_h[5 * 3 + 1] = -3.1f;
        sh0_h[520 * 3 + 2] = 4.8f; // block 2 (inactive!)

        auto make_splat = [&]() {
            return SplatData(
                0,
                Tensor::from_vector(means_h, {kN, 3}, Device::CUDA),
                Tensor::from_vector(sh0_h, {kN, 1, 3}, Device::CUDA),
                Tensor::empty({kN, 0, 3}, Device::CUDA),
                Tensor::from_vector(scales_h, {kN, 3}, Device::CUDA),
                Tensor::from_vector(rot_h, {kN, 4}, Device::CUDA),
                Tensor::from_vector(op_h, {kN, 1}, Device::CUDA),
                1.0f);
        };

        SplatData splat = make_splat();
        AdamConfig cfg;
        cfg.lr = 1e-4f;
        AdamOptimizer opt(splat, cfg);
        opt.allocate_gradients();
        // Materialize transient grad buffers as backward does before optimizer.step().
        opt.get_grad(ParamType::Means).zero_();
        opt.get_grad(ParamType::Scaling).zero_();
        opt.get_grad(ParamType::Rotation).zero_();
        opt.get_grad(ParamType::Opacity).zero_();
        opt.zero_grad(0);

        // Active blocks: block 0 and block 3 (block 1 and block 2 have blend_peak == 0).
        std::vector<float> bp_h(kN, 0.0f);
        for (size_t i = 0; i < 128; ++i) bp_h[i] = 0.4f;
        for (size_t i = 768; i < 896; ++i) bp_h[i] = 0.7f;
        const Tensor bp = Tensor::from_vector(bp_h, {kN}, Device::CUDA);

        // Advance past step 100 so allow_lazy=1 activates for all params (including Sh0).
        const Tensor zero_vcolors = Tensor::zeros({kN, 3}, Device::CUDA);
        for (int s = 1; s <= 102; ++s) {
            opt.set_gut_sh0_fusion(true, 0.05f, 1.5f, nullptr);
            uint8_t* abp = opt.prepare_active_block_bp(kN, bp.ptr<float>(), nullptr);
            const uint8_t flags[4] = {0xffu, 0u, 0u, 0xffu};
            ASSERT_EQ(cudaMemcpy(abp, flags, 4, cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_TRUE(opt.step_gut_fused_sh0(s, zero_vcolors.ptr<float>(), 3, bp.ptr<float>(), nullptr));
            opt.set_gut_regularization({
                .blend_peak = bp.ptr<float>(),
                .log_scale_weight = 0.02f,
                .erank_weight = 0.015f,
                .dc_weight = 0.05f,
                .dc_max_rgb = 1.5f,
                .opacity_reg_weight = 0.03f,
                .trust_blend_peak_for_active = true,
            });
            opt.step(s);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_TRUE(opt.has_lazy_pending());

        // Snapshot pre-step parameters to compute exact reference losses via launch_gut_param_regularization.
        constexpr float kScaleW = 0.02f;
        constexpr float kErankW = 0.015f;
        constexpr float kDcW = 0.05f;
        constexpr float kDcMaxRgb = 1.5f;
        constexpr float kOpW = 0.03f;

        Tensor ref_scale_loss = Tensor::zeros({1}, Device::CUDA);
        Tensor ref_erank_loss = Tensor::zeros({1}, Device::CUDA);
        Tensor ref_dc_loss = Tensor::zeros({1}, Device::CUDA);
        Tensor ref_op_loss = Tensor::zeros({1}, Device::CUDA);
        Tensor dummy_scale_grad = Tensor::zeros({kN, 3}, Device::CUDA);
        Tensor dummy_sh0_grad = Tensor::zeros({kN, 1, 3}, Device::CUDA);
        Tensor dummy_op_grad = Tensor::zeros({kN, 1}, Device::CUDA);
        geosun::splat::training::kernels::launch_gut_param_regularization(
            splat.scaling_raw().ptr<float>(),
            dummy_scale_grad.ptr<float>(),
            splat.sh0().ptr<float>(),
            dummy_sh0_grad.ptr<float>(),
            3, static_cast<int>(kN),
            kErankW, kDcW,
            ref_erank_loss.ptr<float>(),
            ref_dc_loss.ptr<float>(),
            nullptr,
            geosun::splat::training::kernels::GutShapeRegularization{
                .blend_peak = bp.ptr<float>(),
                .log_scale_weight = kScaleW,
                .scale_loss_out = ref_scale_loss.ptr<float>(),
                .dc_max_rgb = kDcMaxRgb,
                .opacity_raw = splat.opacity_raw().ptr<float>(),
                .opacity_grad = dummy_op_grad.ptr<float>(),
                .opacity_reg_weight = kOpW,
                .opacity_loss_out = ref_op_loss.ptr<float>(),
            });
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const float exp_scale = ref_scale_loss.cpu().to_vector()[0];
        const float exp_erank = ref_erank_loss.cpu().to_vector()[0];
        const float exp_dc = ref_dc_loss.cpu().to_vector()[0];
        const float exp_op = ref_op_loss.cpu().to_vector()[0];
        ASSERT_NE(exp_scale, 0.0f);
        ASSERT_GT(exp_erank, 0.0f);
        ASSERT_GT(exp_dc, 0.0f);
        ASSERT_GT(exp_op, 0.0f);

        // Run fused Sh0 + folded lazy Adam step WITH loss readback outputs.
        Tensor got_scale_loss = Tensor::zeros({1}, Device::CUDA);
        Tensor got_erank_loss = Tensor::zeros({1}, Device::CUDA);
        Tensor got_dc_loss = Tensor::zeros({1}, Device::CUDA);
        Tensor got_op_loss = Tensor::zeros({1}, Device::CUDA);
        uint8_t* abp = opt.prepare_active_block_bp(kN, bp.ptr<float>(), nullptr);
        const uint8_t flags[4] = {0xffu, 0u, 0u, 0xffu};
        ASSERT_EQ(cudaMemcpy(abp, flags, 4, cudaMemcpyHostToDevice), cudaSuccess);
        opt.set_gut_sh0_fusion(true, kDcW, kDcMaxRgb, got_dc_loss.ptr<float>());
        ASSERT_TRUE(opt.step_gut_fused_sh0(103, zero_vcolors.ptr<float>(), 3, bp.ptr<float>(), nullptr));
        ASSERT_TRUE(opt.fused_sh0_ran_for(103));
        opt.set_gut_regularization({
            .blend_peak = bp.ptr<float>(),
            .log_scale_weight = kScaleW,
            .erank_weight = kErankW,
            .dc_weight = kDcW,
            .dc_max_rgb = kDcMaxRgb,
            .opacity_reg_weight = kOpW,
            .trust_blend_peak_for_active = true,
            .scale_loss_out = got_scale_loss.ptr<float>(),
            .erank_loss_out = got_erank_loss.ptr<float>(),
            .dc_loss_out = nullptr,
            .opacity_loss_out = got_op_loss.ptr<float>(),
        });
        opt.step(103);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_TRUE(opt.has_lazy_pending());

        EXPECT_NEAR(got_scale_loss.cpu().to_vector()[0], exp_scale, std::abs(exp_scale) * 1e-5f + 1e-6f);
        EXPECT_NEAR(got_erank_loss.cpu().to_vector()[0], exp_erank, std::abs(exp_erank) * 1e-5f + 1e-6f);
        EXPECT_NEAR(got_dc_loss.cpu().to_vector()[0], exp_dc, std::abs(exp_dc) * 1e-5f + 1e-6f);
        EXPECT_NEAR(got_op_loss.cpu().to_vector()[0], exp_op, std::abs(exp_op) * 1e-5f + 1e-6f);

        // Also test unfused-Sh0 path inside AdamOptimizer::step() directly (dc_loss_out via step()).
        ref_dc_loss.zero_();
        geosun::splat::training::kernels::launch_gut_param_regularization(
            splat.scaling_raw().ptr<float>(),
            dummy_scale_grad.ptr<float>(),
            splat.sh0().ptr<float>(),
            dummy_sh0_grad.ptr<float>(),
            3, static_cast<int>(kN),
            0.0f, kDcW, nullptr, ref_dc_loss.ptr<float>(), nullptr,
            geosun::splat::training::kernels::GutShapeRegularization{.dc_max_rgb = kDcMaxRgb});
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const float exp_dc_step = ref_dc_loss.cpu().to_vector()[0];

        got_dc_loss.zero_();
        abp = opt.prepare_active_block_bp(kN, bp.ptr<float>(), nullptr);
        ASSERT_EQ(cudaMemcpy(abp, flags, 4, cudaMemcpyHostToDevice), cudaSuccess);
        opt.get_grad(ParamType::Sh0).zero_();
        opt.set_gut_regularization({
            .blend_peak = bp.ptr<float>(),
            .dc_weight = kDcW,
            .dc_max_rgb = kDcMaxRgb,
            .trust_blend_peak_for_active = true,
            .dc_loss_out = got_dc_loss.ptr<float>(),
        });
        opt.step(104);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_NEAR(got_dc_loss.cpu().to_vector()[0], exp_dc_step, std::abs(exp_dc_step) * 1e-5f + 1e-6f);
    }

    TEST(Phase2PerfTest, ChunkCulledFrontScreenShareMatchesFullScanAndMaintainsCache) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        constexpr size_t kN = 2048; // 8 chunks of 256 (64 warps of 32)
        constexpr float kLimit = 0.08f;

        std::vector<float> means_h(kN * 3, 0.0f);
        std::vector<float> scales_h(kN * 3, std::log(0.01f));
        std::vector<float> op_h(kN, 2.0f);
        std::vector<float> rot_h(kN * 4, 0.0f);
        for (size_t i = 0; i < kN; ++i) {
            rot_h[i * 4 + 0] = 1.0f;
            const size_t b = i / 256u;
            const size_t t = i % 256u;
            // Block 0: far small splats (z=40m, scale=0.01m) -> provably culled.
            // Block 1: near camera (z=0.5m), one giant splat at t=17.
            // Block 2: far block (z=15m), one giant splat (scale=3.0m) at t=200.
            // Block 3: behind camera (z=-0.4m) with visible splat at t=5 (vis bypasses zc check).
            // Block 4: all NaN means & log_scales -> safely culled.
            // Block 5: one +Inf log_scale + one near giant -> must NOT falsely cull.
            // Block 6: off-axis pinhole outside FOV vs inside FOV.
            // Block 7: already saturated shares=1.0 + near giant.
            if (b == 0) {
                means_h[i * 3 + 0] = -1.0f + 0.01f * static_cast<float>(t);
                means_h[i * 3 + 1] = 0.5f;
                means_h[i * 3 + 2] = 40.0f;
            } else if (b == 1) {
                means_h[i * 3 + 0] = 0.1f;
                means_h[i * 3 + 1] = 0.0f;
                means_h[i * 3 + 2] = 0.5f + 0.002f * static_cast<float>(t);
                if (t == 17) {
                    scales_h[i * 3 + 0] = std::log(0.25f);
                    scales_h[i * 3 + 1] = std::log(0.20f);
                    scales_h[i * 3 + 2] = std::log(0.02f);
                }
            } else if (b == 2) {
                means_h[i * 3 + 0] = 1.0f;
                means_h[i * 3 + 1] = -0.5f;
                means_h[i * 3 + 2] = 15.0f;
                if (t == 200) {
                    scales_h[i * 3 + 0] = std::log(3.0f);
                    scales_h[i * 3 + 1] = std::log(2.5f);
                    scales_h[i * 3 + 2] = std::log(0.1f);
                }
            } else if (b == 3) {
                means_h[i * 3 + 0] = 0.0f;
                means_h[i * 3 + 1] = 0.0f;
                means_h[i * 3 + 2] = -0.4f;
                if (t == 5) {
                    scales_h[i * 3 + 0] = std::log(0.3f);
                    scales_h[i * 3 + 1] = std::log(0.3f);
                    scales_h[i * 3 + 2] = std::log(0.3f);
                }
            } else if (b == 4) {
                const float qnan = std::numeric_limits<float>::quiet_NaN();
                means_h[i * 3 + 0] = qnan;
                means_h[i * 3 + 1] = qnan;
                means_h[i * 3 + 2] = qnan;
                scales_h[i * 3 + 0] = qnan;
                scales_h[i * 3 + 1] = qnan;
                scales_h[i * 3 + 2] = qnan;
            } else if (b == 5) {
                means_h[i * 3 + 0] = 0.0f;
                means_h[i * 3 + 1] = 0.0f;
                means_h[i * 3 + 2] = 1.0f;
                if (t == 1) {
                    scales_h[i * 3 + 0] = std::numeric_limits<float>::infinity();
                } else if (t == 9) {
                    scales_h[i * 3 + 0] = std::log(0.4f);
                    scales_h[i * 3 + 1] = std::log(0.4f);
                    scales_h[i * 3 + 2] = std::log(0.4f);
                }
            } else if (b == 6) {
                means_h[i * 3 + 0] = (t < 128) ? 5.0f : 0.1f;
                means_h[i * 3 + 1] = 0.0f;
                means_h[i * 3 + 2] = 1.0f;
                if (t == 10 || t == 140) {
                    scales_h[i * 3 + 0] = std::log(0.5f);
                    scales_h[i * 3 + 1] = std::log(0.5f);
                    scales_h[i * 3 + 2] = std::log(0.1f);
                }
            } else {
                means_h[i * 3 + 0] = 0.0f;
                means_h[i * 3 + 1] = 0.0f;
                means_h[i * 3 + 2] = 0.8f;
                if (t == 3 || t == 4) {
                    scales_h[i * 3 + 0] = std::log(0.5f);
                    scales_h[i * 3 + 1] = std::log(0.5f);
                    scales_h[i * 3 + 2] = std::log(0.5f);
                }
            }
        }

        SplatData splat(
            0,
            Tensor::from_vector(means_h, {kN, 3}, Device::CUDA),
            Tensor::zeros({kN, 1, 3}, Device::CUDA),
            Tensor::empty({kN, 0, 3}, Device::CUDA),
            Tensor::from_vector(scales_h, {kN, 3}, Device::CUDA),
            Tensor::from_vector(rot_h, {kN, 4}, Device::CUDA),
            Tensor::from_vector(op_h, {kN, 1}, Device::CUDA),
            1.0f);

        float* aabb_ptr = splat.ensure_chunk_aabb(kN, nullptr);
        gsplat_lfs::launch_build_chunk_aabb(splat.means().ptr<float>(), static_cast<uint32_t>(kN), aabb_ptr, nullptr);
        splat.mark_chunk_aabb_valid(kN);
        float* max_s_ptr = splat.ensure_chunk_max_log_scale(kN, nullptr);
        kernels::launch_build_chunk_max_log_scale(splat.scaling_raw().ptr<float>(), kN, max_s_ptr, nullptr);
        splat.mark_chunk_max_log_scale_valid(kN);
        ASSERT_TRUE(splat.has_valid_chunk_max_log_scale(kN));

        const Tensor viewmat = Tensor::eye(4, Device::CUDA);
        const Tensor cam_pos = Tensor::zeros({3}, Device::CUDA);

        // Visible set includes block 3 t=5 (behind camera, tests is_vis path).
        const std::vector<int32_t> vis_list = {17, 256 + 17, 768 + 5, 1792 + 3};
        const Tensor vis_gids = Tensor::from_vector(vis_list, {vis_list.size()}, Device::CUDA);
        std::vector<int32_t> gid_to_vis_init(kN, -1);
        for (size_t idx = 0; idx < vis_list.size(); ++idx) {
            gid_to_vis_init[static_cast<size_t>(vis_list[idx])] = static_cast<int32_t>(idx);
        }

        for (const bool is_wide : {false, true}) {
            std::vector<float> shares_init(kN, 0.0f);
            shares_init[1792 + 3] = 1.0f; // already saturated
            Tensor shares_ref = Tensor::from_vector(shares_init, {kN}, Device::CUDA);
            Tensor shares_opt = Tensor::from_vector(shares_init, {kN}, Device::CUDA);
            const size_t kSsBlocks = geosun::splat::training::joint_adam::n_bounds_for_prims(kN);
            Tensor ss_blk_ref = Tensor::zeros({kSsBlocks}, Device::CUDA, DataType::UInt8);
            Tensor ss_blk_opt = Tensor::zeros({kSsBlocks}, Device::CUDA, DataType::UInt8);
            Tensor g2v_ref = Tensor::from_vector(gid_to_vis_init, {kN}, Device::CUDA);
            Tensor g2v_opt = Tensor::from_vector(gid_to_vis_init, {kN}, Device::CUDA);

            kernels::launch_accumulate_culled_front_screen_share(
                splat.means().ptr<float>(), splat.scaling_raw().ptr<float>(),
                splat.opacity_raw().ptr<float>(), splat.rotation_raw().ptr<float>(),
                viewmat.ptr<float>(), cam_pos.ptr<float>(),
                is_wide, 1.0f, 1.0f, kLimit, shares_ref.ptr<float>(), kN, nullptr,
                g2v_ref.ptr<int32_t>(), ss_blk_ref.ptr<uint8_t>(),
                nullptr, nullptr, /*clear_gid_to_vis=*/true);

            kernels::launch_accumulate_culled_front_screen_share(
                splat.means().ptr<float>(), splat.scaling_raw().ptr<float>(),
                splat.opacity_raw().ptr<float>(), splat.rotation_raw().ptr<float>(),
                viewmat.ptr<float>(), cam_pos.ptr<float>(),
                is_wide, 1.0f, 1.0f, kLimit, shares_opt.ptr<float>(), kN, nullptr,
                g2v_opt.ptr<int32_t>(), ss_blk_opt.ptr<uint8_t>(),
                splat.chunk_aabb_ptr_if_valid(kN),
                splat.chunk_max_log_scale_ptr_if_valid(kN),
                /*clear_gid_to_vis=*/false);
            kernels::launch_zero_rows_at_indices(
                vis_gids.ptr<int32_t>(), static_cast<uint32_t>(vis_list.size()),
                nullptr, nullptr, nullptr, nullptr, g2v_opt.ptr<int32_t>(), -1, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            const auto s_ref = shares_ref.cpu().to_vector();
            const auto s_opt = shares_opt.cpu().to_vector();
            for (size_t i = 0; i < kN; ++i) {
                EXPECT_FLOAT_EQ(s_opt[i], s_ref[i]) << "is_wide=" << is_wide << " splat=" << i;
            }
            const auto b_ref = ss_blk_ref.cpu().to_vector_uint8();
            const auto b_opt = ss_blk_opt.cpu().to_vector_uint8();
            EXPECT_EQ(b_opt, b_ref) << "is_wide=" << is_wide;
            const auto g_ref = g2v_ref.cpu().to_vector_int();
            const auto g_opt = g2v_opt.cpu().to_vector_int();
            EXPECT_EQ(g_opt, g_ref) << "is_wide=" << is_wide;
            EXPECT_GT(s_opt[256 + 17], kLimit);
            EXPECT_GT(s_opt[512 + 200], kLimit);
            EXPECT_GT(s_opt[768 + 5], kLimit);
        }

        // Incremental maintenance: Adam growing a splat in block 0 must expand chunk_max_log_scale.
        SplatData splat2(
            0,
            Tensor::full({512, 3}, 10.0f, Device::CUDA),
            Tensor::zeros({512, 1, 3}, Device::CUDA),
            Tensor::empty({512, 0, 3}, Device::CUDA),
            Tensor::full({512, 3}, -5.0f, Device::CUDA),
            Tensor::from_vector(std::vector<float>(rot_h.begin(), rot_h.begin() + 512 * 4), {512, 4}, Device::CUDA),
            Tensor::full({512, 1}, 2.0f, Device::CUDA),
            1.0f);
        float* s2_max = splat2.ensure_chunk_max_log_scale(512, nullptr);
        kernels::launch_build_chunk_max_log_scale(splat2.scaling_raw().ptr<float>(), 512, s2_max, nullptr);
        splat2.mark_chunk_max_log_scale_valid(512);

        AdamConfig cfg;
        cfg.lr = 0.5f;
        AdamOptimizer opt2(splat2, cfg);
        opt2.allocate_gradients();
        opt2.zero_grad(0);
        std::vector<float> sgrad_h(512 * 3, 0.0f);
        sgrad_h[12 * 3 + 1] = -10.0f; // negative grad increases log_scale
        opt2.get_grad(ParamType::Scaling).copy_from(Tensor::from_vector(sgrad_h, {512, 3}, Device::CUDA));
        opt2.step(1);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto cur_s = splat2.scaling_raw().cpu().to_vector();
        const auto cur_max = splat2.chunk_max_log_scale_tensor().cpu().to_vector();
        EXPECT_GT(cur_s[12 * 3 + 1], -5.0f);
        EXPECT_GE(cur_max[0], cur_s[12 * 3 + 1] - 1e-6f);
        EXPECT_FLOAT_EQ(cur_max[1], -5.0f);

        // Invalidation via invalidate_chunk_aabb also clears chunk_max_log_scale.
        splat2.invalidate_chunk_aabb();
        EXPECT_FALSE(splat2.has_valid_chunk_max_log_scale(512));
        EXPECT_EQ(splat2.chunk_max_log_scale_ptr_if_valid(512), nullptr);
    }

    TEST(Phase2PerfTest, FusedBilateralPairBgGlareForwardAndBackwardMatchReference) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        constexpr int kH = 48;
        constexpr int kW = 64;
        constexpr int kHW = kH * kW;

        BilateralGrid::Config cfg;
        cfg.charbonnier_tv = true;
        BilateralGrid g1_ref(1, 8, 8, 4, 1000, cfg);
        BilateralGrid g2_ref(1, 8, 8, 4, 1000, cfg);
        BilateralGrid g1_opt(1, 8, 8, 4, 1000, cfg);
        BilateralGrid g2_opt(1, 8, 8, 4, 1000, cfg);
        g1_ref.enable_frame_modulation(1);
        g1_opt.enable_frame_modulation(1);

        // Populate non-trivial grid values deterministically.
        auto fill_grid = [](BilateralGrid& bg, const float seed) {
            auto& h = bg.grids();
            float* p = h.ptr<float>();
            const size_t n = h.numel();
            for (size_t i = 0; i < n; ++i) {
                p[i] = 0.25f * std::sin(seed + 0.037f * static_cast<float>(i));
            }
        };
        fill_grid(g1_ref, 1.0f);
        fill_grid(g1_opt, 1.0f);
        fill_grid(g2_ref, 2.5f);
        fill_grid(g2_opt, 2.5f);

        std::vector<float> render_h(3 * kHW), bg_h(3 * kHW), alpha_h(kHW), guide1_h(kHW), guide2_h(kHW);
        std::vector<float> main_g_h(3 * kHW), aux_g_h(3 * kHW), grad_a_init_h(kHW);
        for (int i = 0; i < kHW; ++i) {
            const float fi = static_cast<float>(i);
            alpha_h[i] = 0.05f + 0.9f * (0.5f + 0.5f * std::sin(0.013f * fi));
            guide1_h[i] = 0.5f + 0.45f * std::cos(0.019f * fi);
            guide2_h[i] = 0.5f + 0.45f * std::sin(0.029f * fi);
            grad_a_init_h[i] = 0.1f * std::cos(0.011f * fi);
            for (int c = 0; c < 3; ++c) {
                const int off = c * kHW + i;
                bg_h[off] = 0.2f + 0.6f * (0.5f + 0.5f * std::sin(0.017f * fi + 1.3f * c));
                render_h[off] = (1.0f - alpha_h[i]) * bg_h[off] +
                                0.15f + 0.7f * (0.5f + 0.5f * std::cos(0.023f * fi + 0.9f * c));
                main_g_h[off] = 0.3f * std::sin(0.031f * fi + 1.7f * c);
                aux_g_h[off] = 0.2f * std::cos(0.041f * fi + 2.1f * c);
            }
        }
        std::vector<float> glare_h(3 * 8 * 8);
        for (size_t i = 0; i < glare_h.size(); ++i) {
            glare_h[i] = 0.05f * std::sin(0.11f * static_cast<float>(i));
        }

        const Tensor render = Tensor::from_vector(render_h, {3, kH, kW}, Device::CUDA);
        const Tensor bg = Tensor::from_vector(bg_h, {3, kH, kW}, Device::CUDA);
        const Tensor alpha = Tensor::from_vector(alpha_h, {kH, kW}, Device::CUDA);
        const Tensor guide1 = Tensor::from_vector(guide1_h, {kH, kW}, Device::CUDA);
        const Tensor guide2 = Tensor::from_vector(guide2_h, {kH, kW}, Device::CUDA);
        const Tensor glare = Tensor::from_vector(glare_h, {1, 3, 8, 8}, Device::CUDA);
        const Tensor ppisp_ev = Tensor::from_vector(std::vector<float>{-0.8f}, {1}, Device::CUDA);

        // Reference forward: extract_fg -> apply_pair -> recomposite -> glare.
        Tensor fg_ref = Tensor::empty({3, kH, kW}, Device::CUDA, DataType::Float32);
        kernels::launch_extract_foreground_radiance_chw(
            render.ptr<float>(), bg.ptr<float>(), alpha.ptr<float>(), fg_ref.ptr<float>(), kH, kW);
        Tensor grid_out_ref, obs_ref;
        BilateralGrid::apply_pair_to(
            g1_ref, 0, guide1, g2_ref, 0, guide2,
            fg_ref, grid_out_ref, {}, -1, 0, ppisp_ev.ptr<float>(), &obs_ref);
        Tensor scene_ref = Tensor::empty({3, kH, kW}, Device::CUDA, DataType::Float32);
        kernels::launch_recomposite_background_chw(
            grid_out_ref.ptr<float>(), bg.ptr<float>(), alpha.ptr<float>(), scene_ref.ptr<float>(), kH, kW);
        kernels::launch_veiling_glare_forward_chw(glare.ptr<float>(), scene_ref.ptr<float>(), 8, 8, kH, kW);

        // Fused forward: single apply_pair_to call.
        Tensor fg_opt, scene_opt, obs_opt;
        BilateralGrid::apply_pair_to(
            g1_opt, 0, guide1, g2_opt, 0, guide2,
            render, scene_opt, glare, 0, 0, ppisp_ev.ptr<float>(), &obs_opt,
            bg, alpha, &fg_opt);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto fg_r = fg_ref.cpu().to_vector();
        const auto fg_o = fg_opt.cpu().to_vector();
        const auto sc_r = scene_ref.cpu().to_vector();
        const auto sc_o = scene_opt.cpu().to_vector();
        const auto ob_r = obs_ref.cpu().to_vector();
        const auto ob_o = obs_opt.cpu().to_vector();
        for (size_t i = 0; i < fg_r.size(); ++i) {
            EXPECT_NEAR(fg_o[i], fg_r[i], 1e-6f) << "fg mismatch at " << i;
            EXPECT_NEAR(sc_o[i], sc_r[i], 1e-5f) << "scene mismatch at " << i;
        }
        for (size_t i = 0; i < ob_r.size(); ++i) {
            EXPECT_NEAR(ob_o[i], ob_r[i], 1e-6f) << "obs mismatch at " << i;
        }

        // Reference backward: add_two_buffers -> backward_pair -> bg_alpha_grad_corr -> obs_weight.
        Tensor main_ref = Tensor::from_vector(main_g_h, {3, kH, kW}, Device::CUDA);
        const Tensor aux_t = Tensor::from_vector(aux_g_h, {3, kH, kW}, Device::CUDA);
        Tensor grad_scene_ref = Tensor::empty({3, kH, kW}, Device::CUDA, DataType::Float32);
        kernels::launch_add_two_buffers(
            main_ref.ptr<float>(), aux_t.ptr<float>(), grad_scene_ref.ptr<float>(), 3 * kHW);
        BilateralGrid::backward_pair_in_place(
            g1_ref, 0, guide1, g2_ref, 0, guide2, fg_ref, main_ref, aux_t, 0);
        Tensor grad_a_ref = Tensor::from_vector(grad_a_init_h, {kH, kW}, Device::CUDA);
        kernels::launch_accumulate_bg_alpha_grad_correction(
            main_ref.ptr<float>(), grad_scene_ref.ptr<float>(), bg.ptr<float>(),
            grad_a_ref.ptr<float>(), kH, kW, nullptr, obs_ref.ptr<float>());
        kernels::launch_apply_obs_weight_chw_inplace(main_ref.ptr<float>(), obs_ref.ptr<float>(), kH, kW);

        // Fused backward: single backward_pair_in_place call.
        Tensor main_opt = Tensor::from_vector(main_g_h, {3, kH, kW}, Device::CUDA);
        Tensor grad_a_opt = Tensor::from_vector(grad_a_init_h, {kH, kW}, Device::CUDA);
        BilateralGrid::backward_pair_in_place(
            g1_opt, 0, guide1, g2_opt, 0, guide2, fg_opt, main_opt, aux_t, 0,
            bg, obs_opt, &grad_a_opt, /*scale_grad_fg_by_obs=*/true);

        // Also test standalone fused bg_alpha_grad_correction + obs_weight scaling.
        Tensor main_fb = Tensor::from_vector(main_g_h, {3, kH, kW}, Device::CUDA);
        BilateralGrid::backward_pair_in_place(
            g1_ref, 0, guide1, g2_ref, 0, guide2, fg_ref, main_fb, aux_t, 0);
        Tensor grad_a_fb = Tensor::from_vector(grad_a_init_h, {kH, kW}, Device::CUDA);
        kernels::launch_accumulate_bg_alpha_grad_correction(
            main_fb.ptr<float>(), grad_scene_ref.ptr<float>(), bg.ptr<float>(),
            grad_a_fb.ptr<float>(), kH, kW, nullptr, obs_ref.ptr<float>(), main_fb.ptr<float>());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto mg_r = main_ref.cpu().to_vector();
        const auto mg_o = main_opt.cpu().to_vector();
        const auto mg_fb = main_fb.cpu().to_vector();
        const auto ga_r = grad_a_ref.cpu().to_vector();
        const auto ga_o = grad_a_opt.cpu().to_vector();
        const auto ga_fb = grad_a_fb.cpu().to_vector();
        for (size_t i = 0; i < mg_r.size(); ++i) {
            EXPECT_NEAR(mg_o[i], mg_r[i], 1e-5f) << "grad_fg fused mismatch at " << i;
            EXPECT_NEAR(mg_fb[i], mg_r[i], 1e-6f) << "grad_fg fallback mismatch at " << i;
        }
        for (size_t i = 0; i < ga_r.size(); ++i) {
            EXPECT_NEAR(ga_o[i], ga_r[i], 1e-5f) << "grad_alpha fused mismatch at " << i;
            EXPECT_NEAR(ga_fb[i], ga_r[i], 1e-6f) << "grad_alpha fallback mismatch at " << i;
        }
        const auto gg1_r = g1_ref.grad_slice().cpu().to_vector();
        const auto gg1_o = g1_opt.grad_slice().cpu().to_vector();
        const auto gg2_r = g2_ref.grad_slice().cpu().to_vector();
        const auto gg2_o = g2_opt.grad_slice().cpu().to_vector();
        for (size_t i = 0; i < gg1_r.size(); ++i) {
            EXPECT_NEAR(gg1_o[i], gg1_r[i], 1e-4f) << "grad_grid1 mismatch at " << i;
            EXPECT_NEAR(gg2_o[i], gg2_r[i], 1e-4f) << "grad_grid2 mismatch at " << i;
        }

        // Additional coverage:
        // 1) Pre-extracted fg input (fg_out=nullptr) + [1, H, W] alpha + no glare (glare_cam_slot=-1).
        const Tensor alpha_3d = alpha.unsqueeze(0);
        Tensor scene_pre_fg, obs_pre_fg;
        BilateralGrid::apply_pair_to(
            g1_opt, 0, guide1, g2_opt, 0, guide2,
            fg_ref, scene_pre_fg, {}, -1, 0, ppisp_ev.ptr<float>(), &obs_pre_fg,
            bg, alpha_3d, nullptr);
        Tensor scene_no_glare_ref = Tensor::empty({3, kH, kW}, Device::CUDA, DataType::Float32);
        kernels::launch_recomposite_background_chw(
            grid_out_ref.ptr<float>(), bg.ptr<float>(), alpha.ptr<float>(), scene_no_glare_ref.ptr<float>(), kH, kW);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto sng_r = scene_no_glare_ref.cpu().to_vector();
        const auto sng_o = scene_pre_fg.cpu().to_vector();
        for (size_t i = 0; i < sng_r.size(); ++i) {
            EXPECT_NEAR(sng_o[i], sng_r[i], 1e-5f) << "pre-fg recomposite mismatch at " << i;
        }

        // 2) backward_pair_in_place with aux_grad={} (kDualAux=false, kBgSeparate=true) & scale_grad_fg_by_obs=false.
        Tensor main_noaux_ref = Tensor::from_vector(main_g_h, {3, kH, kW}, Device::CUDA);
        Tensor grad_a_noaux_ref = Tensor::from_vector(grad_a_init_h, {kH, kW}, Device::CUDA);
        const Tensor main_orig_copy = Tensor::from_vector(main_g_h, {3, kH, kW}, Device::CUDA);
        BilateralGrid::backward_pair_in_place(
            g1_ref, 0, guide1, g2_ref, 0, guide2, fg_ref, main_noaux_ref, {}, 0);
        kernels::launch_accumulate_bg_alpha_grad_correction(
            main_noaux_ref.ptr<float>(), main_orig_copy.ptr<float>(), bg.ptr<float>(),
            grad_a_noaux_ref.ptr<float>(), kH, kW, nullptr, obs_ref.ptr<float>());

        Tensor main_noaux_opt = Tensor::from_vector(main_g_h, {3, kH, kW}, Device::CUDA);
        Tensor grad_a_noaux_opt = Tensor::from_vector(grad_a_init_h, {kH, kW}, Device::CUDA);
        BilateralGrid::backward_pair_in_place(
            g1_opt, 0, guide1, g2_opt, 0, guide2, fg_opt, main_noaux_opt, {}, 0,
            bg, obs_opt, &grad_a_noaux_opt, /*scale_grad_fg_by_obs=*/false);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto mna_r = main_noaux_ref.cpu().to_vector();
        const auto mna_o = main_noaux_opt.cpu().to_vector();
        const auto gna_r = grad_a_noaux_ref.cpu().to_vector();
        const auto gna_o = grad_a_noaux_opt.cpu().to_vector();
        for (size_t i = 0; i < mna_r.size(); ++i) {
            EXPECT_NEAR(mna_o[i], mna_r[i], 1e-5f) << "noaux grad_fg mismatch at " << i;
        }
        for (size_t i = 0; i < gna_r.size(); ++i) {
            EXPECT_NEAR(gna_o[i], gna_r[i], 1e-5f) << "noaux grad_alpha mismatch at " << i;
        }

        // 3) Invalid argument / aliasing rejection.
        Tensor alias_buf = render.clone();
        EXPECT_THROW(
            BilateralGrid::apply_pair_to(g1_opt, 0, guide1, g2_opt, 0, guide2, alias_buf, alias_buf),
            std::invalid_argument);
        EXPECT_THROW(
            BilateralGrid::apply_pair_to(
                g1_opt, 0, guide1, g2_opt, 0, guide2, render, alias_buf, {}, -1, 0, nullptr, nullptr, alias_buf, alpha),
            std::invalid_argument);
        EXPECT_THROW(
            BilateralGrid::backward_pair_in_place(
                g1_opt, 0, guide1, g2_opt, 0, guide2, fg_opt, main_noaux_opt, main_noaux_opt, 0),
            std::invalid_argument);
        EXPECT_THROW(
            BilateralGrid::backward_pair_in_place(
                g1_opt, 0, guide1, g2_opt, 0, guide2, fg_opt, main_noaux_opt, {}, 0,
                {}, obs_opt, nullptr, false),
            std::invalid_argument);
        EXPECT_THROW(
            BilateralGrid::backward_pair_in_place(
                g1_opt, 0, guide1, g2_opt, 0, guide2, fg_opt, main_noaux_opt, {}, 0,
                bg, {}, &grad_a_noaux_opt, true),
            std::invalid_argument);
    }

    TEST(Phase2PerfTest, CornerWedgesU8AndFusedRoiWeightMapMatchReference) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        constexpr int kH = 64;
        constexpr int kW = 80;
        std::vector<uint8_t> img_u8_h(3 * kH * kW, 128);
        std::vector<float> img_f32_h(3 * kH * kW, 128.0f / 255.0f);
        // Carve triangular black wedges at all 4 corners (~4% total area, inside [0.1%, 10%]).
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const bool black =
                    (x + y < 12) ||
                    ((kW - 1 - x) + y < 10) ||
                    (x + (kH - 1 - y) < 11) ||
                    ((kW - 1 - x) + (kH - 1 - y) < 9);
                if (black) {
                    for (int c = 0; c < 3; ++c) {
                        img_u8_h[c * kH * kW + y * kW + x] = 0;
                        img_f32_h[c * kH * kW + y * kW + x] = 0.0f;
                    }
                }
            }
        }
        Tensor img_u8 = Tensor::empty({3, kH, kW}, Device::CUDA, DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(img_u8.ptr<uint8_t>(), img_u8_h.data(), img_u8_h.size(), cudaMemcpyHostToDevice),
                  cudaSuccess);
        const Tensor img_f32 = Tensor::from_vector(img_f32_h, {3, kH, kW}, Device::CUDA);

        const auto w_u8 = find_corner_wedges(img_u8, kResampledPhotoReach);
        const auto w_f32 = find_corner_wedges(img_f32, kResampledPhotoReach);
        ASSERT_TRUE(w_u8.has_value());
        ASSERT_TRUE(w_f32.has_value());
        EXPECT_EQ(w_u8->left.to_vector_int(), w_f32->left.to_vector_int());
        EXPECT_EQ(w_u8->right.to_vector_int(), w_f32->right.to_vector_int());
        EXPECT_EQ(w_u8->top.to_vector_int(), w_f32->top.to_vector_int());
        EXPECT_EQ(w_u8->bottom.to_vector_int(), w_f32->bottom.to_vector_int());

        // Compare separate ROI + corner_wedge_weight multiply vs fused launch_roi_weight_map.
        const Tensor viewmat = Tensor::eye(4, Device::CUDA);
        const Tensor cam_pos = Tensor::zeros({3}, Device::CUDA);
        const glm::mat4 w2b(1.0f);
        const glm::vec3 bmin(-0.4f, -0.3f, 0.5f);
        const glm::vec3 bmax(0.4f, 0.3f, 5.0f);

        Tensor roi_ref = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
        Tensor rep_ref = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
        kernels::launch_roi_weight_map(
            viewmat.ptr<float>(), cam_pos.ptr<float>(), 50.0f, 50.0f, 40.0f, 32.0f, kW, kH,
            w2b, bmin, bmax, false, 0.05f, nullptr, nullptr, nullptr, roi_ref.ptr<float>(),
            nullptr, false, nullptr, nullptr, false, rep_ref.ptr<float>());
        const Tensor wedges_ref = corner_wedge_weight(*w_u8, 0, 0, kW, kH);
        const Tensor roi_mul_ref = roi_ref * wedges_ref;
        const Tensor rep_mul_ref = rep_ref * wedges_ref;

        Tensor roi_opt = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
        Tensor rep_opt = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
        Tensor wedges_opt = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
        const kernels::EdgeRuns<const int> runs{
            .left = w_u8->left.ptr<int>(),
            .right = w_u8->right.ptr<int>(),
            .top = w_u8->top.ptr<int>(),
            .bottom = w_u8->bottom.ptr<int>(),
        };
        kernels::launch_roi_weight_map(
            viewmat.ptr<float>(), cam_pos.ptr<float>(), 50.0f, 50.0f, 40.0f, 32.0f, kW, kH,
            w2b, bmin, bmax, false, 0.05f, nullptr, nullptr, nullptr, roi_opt.ptr<float>(),
            nullptr, false, nullptr, nullptr, false, rep_opt.ptr<float>(),
            runs, w_u8->height, w_u8->width, 0, 0, wedges_opt.ptr<float>());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        EXPECT_EQ(roi_opt.cpu().to_vector(), roi_mul_ref.cpu().to_vector());
        EXPECT_EQ(rep_opt.cpu().to_vector(), rep_mul_ref.cpu().to_vector());
        EXPECT_EQ(wedges_opt.cpu().to_vector(), wedges_ref.cpu().to_vector());

        // Sub-tile (wedge_x0, wedge_y0) + inverse=true parity.
        constexpr int kSubX = 7;
        constexpr int kSubY = 5;
        constexpr int kSubW = 40;
        constexpr int kSubH = 32;
        Tensor roi_sub_ref = Tensor::empty({kSubH, kSubW}, Device::CUDA, DataType::Float32);
        kernels::launch_roi_weight_map(
            viewmat.ptr<float>(), cam_pos.ptr<float>(), 50.0f, 50.0f, 40.0f - kSubX, 32.0f - kSubY, kSubW, kSubH,
            w2b, bmin, bmax, /*inverse=*/true, 0.05f, nullptr, nullptr, nullptr, roi_sub_ref.ptr<float>());
        const Tensor wedges_sub_ref = corner_wedge_weight(*w_u8, kSubX, kSubY, kSubW, kSubH);
        const Tensor roi_sub_mul_ref = roi_sub_ref * wedges_sub_ref;

        Tensor roi_sub_opt = Tensor::empty({kSubH, kSubW}, Device::CUDA, DataType::Float32);
        Tensor wedges_sub_opt = Tensor::empty({kSubH, kSubW}, Device::CUDA, DataType::Float32);
        kernels::launch_roi_weight_map(
            viewmat.ptr<float>(), cam_pos.ptr<float>(), 50.0f, 50.0f, 40.0f - kSubX, 32.0f - kSubY, kSubW, kSubH,
            w2b, bmin, bmax, /*inverse=*/true, 0.05f, nullptr, nullptr, nullptr, roi_sub_opt.ptr<float>(),
            nullptr, false, nullptr, nullptr, false, nullptr,
            runs, w_u8->height, w_u8->width, kSubX, kSubY, wedges_sub_opt.ptr<float>());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(roi_sub_opt.cpu().to_vector(), roi_sub_mul_ref.cpu().to_vector());
        EXPECT_EQ(wedges_sub_opt.cpu().to_vector(), wedges_sub_ref.cpu().to_vector());

        // Synthetic overlapping runs (left + right > width, in_top && in_bot).
        CornerWedges overlap;
        overlap.height = 16;
        overlap.width = 16;
        overlap.left = Tensor::from_vector(std::vector<int32_t>(16, 10), {16}, Device::CUDA);
        overlap.right = Tensor::from_vector(std::vector<int32_t>(16, 10), {16}, Device::CUDA);
        overlap.top = Tensor::from_vector(std::vector<int32_t>(16, 10), {16}, Device::CUDA);
        overlap.bottom = Tensor::from_vector(std::vector<int32_t>(16, 10), {16}, Device::CUDA);
        const Tensor ov_ref = corner_wedge_weight(overlap, 0, 0, 16, 16);
        Tensor ov_roi = Tensor::empty({16, 16}, Device::CUDA, DataType::Float32);
        Tensor ov_wedges = Tensor::empty({16, 16}, Device::CUDA, DataType::Float32);
        const kernels::EdgeRuns<const int> ov_runs{
            overlap.left.ptr<int>(), overlap.right.ptr<int>(),
            overlap.top.ptr<int>(), overlap.bottom.ptr<int>()};
        kernels::launch_roi_weight_map(
            viewmat.ptr<float>(), cam_pos.ptr<float>(), 50.0f, 50.0f, 8.0f, 8.0f, 16, 16,
            w2b, bmin, bmax, false, 0.05f, nullptr, nullptr, nullptr, ov_roi.ptr<float>(),
            nullptr, false, nullptr, nullptr, false, nullptr,
            ov_runs, 16, 16, 0, 0, ov_wedges.ptr<float>());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(ov_wedges.cpu().to_vector(), ov_ref.cpu().to_vector());

        // Rejection bounds & uint8==1 non-black sensitivity.
        auto make_u8_tensor = [&](const std::vector<uint8_t>& buf) {
            Tensor t = Tensor::empty({3, kH, kW}, Device::CUDA, DataType::UInt8);
            EXPECT_EQ(cudaMemcpy(t.ptr<uint8_t>(), buf.data(), buf.size(), cudaMemcpyHostToDevice), cudaSuccess);
            return t;
        };
        // uint8 == 1 in R channel at corners must NOT be treated as black.
        std::vector<uint8_t> one_corner_h = img_u8_h;
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                if (one_corner_h[y * kW + x] == 0) {
                    one_corner_h[y * kW + x] = 1;
                }
            }
        }
        EXPECT_FALSE(find_corner_wedges(make_u8_tensor(one_corner_h), kResampledPhotoReach).has_value());
        // All-black image -> nullopt.
        EXPECT_FALSE(find_corner_wedges(make_u8_tensor(std::vector<uint8_t>(3 * kH * kW, 0)), kResampledPhotoReach).has_value());
        // Tiny (<0.1% of 5120 = 5.12 px) -> nullopt.
        std::vector<uint8_t> tiny_h(3 * kH * kW, 128);
        for (int c = 0; c < 3; ++c) tiny_h[c * kH * kW + 0] = 0;
        EXPECT_FALSE(find_corner_wedges(make_u8_tensor(tiny_h), kResampledPhotoReach).has_value());
        // Huge (>10% area) -> nullopt.
        std::vector<uint8_t> huge_h(3 * kH * kW, 128);
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                if (x + y < 40) {
                    for (int c = 0; c < 3; ++c) huge_h[c * kH * kW + y * kW + x] = 0;
                }
            }
        }
        EXPECT_FALSE(find_corner_wedges(make_u8_tensor(huge_h), kResampledPhotoReach).has_value());
    }

    TEST(Phase2PerfTest, AsyncCornerWedgesProbeMatchesSync) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        constexpr int kH = 64;
        constexpr int kW = 80;
        std::vector<uint8_t> wedge_h(3 * kH * kW, 180u);
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                if (x + y < 12) {
                    for (int c = 0; c < 3; ++c) {
                        wedge_h[static_cast<size_t>(c * kH * kW + y * kW + x)] = 0u;
                    }
                }
            }
        }
        std::vector<uint8_t> plain_h(3 * kH * kW, 180u);

        cudaStream_t probe_stream = nullptr;
        cudaStream_t train_stream = nullptr;
        ASSERT_EQ(cudaStreamCreateWithFlags(&probe_stream, cudaStreamNonBlocking), cudaSuccess);
        ASSERT_EQ(cudaStreamCreate(&train_stream), cudaSuccess);

        auto make_u8_cuda = [](const std::vector<uint8_t>& host) {
            Tensor cpu = Tensor::empty({3, static_cast<size_t>(kH), static_cast<size_t>(kW)},
                                       Device::CPU, DataType::UInt8);
            std::memcpy(cpu.data_ptr(), host.data(), host.size());
            return cpu.to(Device::CUDA);
        };

        const Tensor wedge_img = make_u8_cuda(wedge_h);
        const Tensor plain_img = make_u8_cuda(plain_h);
        const auto sync_wedges = find_corner_wedges(wedge_img, kResampledPhotoReach);
        ASSERT_TRUE(sync_wedges.has_value());

        CornerWedgesProbe probe;
        launch_corner_wedges_probe_async(wedge_img, 101, probe_stream, probe);
        EXPECT_TRUE(probe.in_flight);
        EXPECT_EQ(probe.camera_uid, 101);
        const auto async_wedges = finalize_corner_wedges_probe(probe, kResampledPhotoReach, train_stream);
        ASSERT_TRUE(async_wedges.has_value());
        EXPECT_FALSE(probe.in_flight);

        ASSERT_EQ(cudaStreamSynchronize(train_stream), cudaSuccess);
        EXPECT_EQ(async_wedges->left.to_vector_int(), sync_wedges->left.to_vector_int());
        EXPECT_EQ(async_wedges->right.to_vector_int(), sync_wedges->right.to_vector_int());
        EXPECT_EQ(async_wedges->top.to_vector_int(), sync_wedges->top.to_vector_int());
        EXPECT_EQ(async_wedges->bottom.to_vector_int(), sync_wedges->bottom.to_vector_int());

        // Plain image -> nullopt, and multi-resolution growth > 8192 ints while upload_in_flight == true.
        launch_corner_wedges_probe_async(plain_img, 102, probe_stream, probe);
        const auto plain_res = finalize_corner_wedges_probe(probe, kResampledPhotoReach, train_stream);
        EXPECT_FALSE(plain_res.has_value());

        // Trigger upload_in_flight = true, then grow pinned_runs / packed_gpu above 8192 ints (2*(3000+2000)=10000).
        launch_corner_wedges_probe_async(wedge_img, 103, probe_stream, probe);
        const auto small_again = finalize_corner_wedges_probe(probe, kResampledPhotoReach, train_stream);
        ASSERT_TRUE(small_again.has_value());
        EXPECT_TRUE(probe.upload_in_flight);

        constexpr int kBigH = 3000;
        constexpr int kBigW = 2000;
        Tensor big_img = Tensor::full({3, static_cast<size_t>(kBigH), static_cast<size_t>(kBigW)},
                                      180.0f / 255.0f, Device::CUDA, DataType::Float32);
        launch_corner_wedges_probe_async(big_img, 104, probe_stream, probe);
        EXPECT_GE(probe.pinned_capacity, static_cast<size_t>(2 * kBigH + 2 * kBigW));
        probe.sync_and_discard();
        EXPECT_FALSE(probe.in_flight);
        probe.release();

        CudaMemoryPool::instance().release_stream(probe_stream);
        CudaMemoryPool::instance().release_stream(train_stream);
        ASSERT_EQ(cudaStreamDestroy(probe_stream), cudaSuccess);
        ASSERT_EQ(cudaStreamDestroy(train_stream), cudaSuccess);
    }

    TEST(Phase2PerfTest, FusedSaturationAndStructureWeightMatchesReference) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        constexpr int kH = 32;
        constexpr int kW = 48;
        constexpr int kHW = kH * kW;
        std::vector<float> pred_h(3 * kHW), gt_f32_h(3 * kHW), base_h(kHW), struct_f32_h(kHW);
        std::vector<uint8_t> gt_u8_h(3 * kHW), struct_u8_h(kHW);
        for (int i = 0; i < kHW; ++i) {
            base_h[i] = (i % 7 == 0) ? 0.0f : (0.25f + 0.75f * static_cast<float>(i % 5) / 4.0f);
            struct_u8_h[i] = static_cast<uint8_t>((i * 19) % 256);
            if (i == 3) {
                struct_f32_h[i] = -1.5f; // out-of-range low clamp test
            } else if (i == 4) {
                struct_f32_h[i] = 6.0f; // out-of-range high clamp test
            } else {
                struct_f32_h[i] = static_cast<float>(struct_u8_h[i]) * (4.0f / 255.0f);
            }
            const bool both_sat = (i % 11 == 0);
            const bool partial_sat = (!both_sat && i % 13 == 0); // 2 of 3 channels saturated: must NOT mask
            for (int c = 0; c < 3; ++c) {
                const int off = c * kHW + i;
                const bool ch_sat = both_sat || (partial_sat && c < 2);
                const uint8_t gv = ch_sat ? 254 : static_cast<uint8_t>((i * 13 + c * 53) % 240);
                gt_u8_h[off] = gv;
                gt_f32_h[off] = static_cast<float>(gv) / 255.0f;
                pred_h[off] = ch_sat ? 0.99f : (0.1f + 0.75f * static_cast<float>((i + c * 17) % 100) / 100.0f);
            }
        }
        const Tensor pred = Tensor::from_vector(pred_h, {3, kH, kW}, Device::CUDA);
        const Tensor gt_f32 = Tensor::from_vector(gt_f32_h, {3, kH, kW}, Device::CUDA);
        Tensor gt_u8 = Tensor::empty({3, kH, kW}, Device::CUDA, DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(gt_u8.ptr<uint8_t>(), gt_u8_h.data(), gt_u8_h.size(), cudaMemcpyHostToDevice),
                  cudaSuccess);
        const Tensor base = Tensor::from_vector(base_h, {kH, kW}, Device::CUDA);
        Tensor struct_u8 = Tensor::empty({kH, kW}, Device::CUDA, DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(struct_u8.ptr<uint8_t>(), struct_u8_h.data(), struct_u8_h.size(), cudaMemcpyHostToDevice),
                  cudaSuccess);
        const Tensor struct_f32 = Tensor::from_vector(struct_f32_h, {kH, kW}, Device::CUDA);

        constexpr float kThresh = 0.98f;
        constexpr float kGain = 0.5f;

        for (const bool u8_gt : {false, true}) {
            for (const bool u8_struct : {false, true}) {
                for (const bool use_base : {true, false}) {
                    for (const bool valid_padding : {false, true}) {
                        const float* const base_ptr = use_base ? base.ptr<float>() : nullptr;
                        Tensor sat_ref = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
                        if (u8_gt) {
                            kernels::launch_apply_saturation_mask_u8(
                                pred.ptr<float>(), gt_u8.ptr<uint8_t>(), base_ptr, sat_ref.ptr<float>(),
                                kH, kW, kThresh);
                        } else {
                            kernels::launch_apply_saturation_mask(
                                pred.ptr<float>(), gt_f32.ptr<float>(), base_ptr, sat_ref.ptr<float>(),
                                kH, kW, kThresh);
                        }
                        Tensor sw_ref;
                        kernels::structure_photometric_weight(
                            u8_struct ? struct_u8 : struct_f32, sat_ref, sw_ref, kGain, valid_padding);

                        Tensor sat_opt = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
                        Tensor sw_opt = Tensor::empty({kH, kW}, Device::CUDA, DataType::Float32);
                        const void* const s_ptr = u8_struct ? static_cast<const void*>(struct_u8.ptr<uint8_t>())
                                                            : static_cast<const void*>(struct_f32.ptr<float>());
                        if (u8_gt) {
                            kernels::launch_apply_saturation_and_structure_weight_u8(
                                pred.ptr<float>(), gt_u8.ptr<uint8_t>(), base_ptr, s_ptr, u8_struct,
                                sat_opt.ptr<float>(), sw_opt.ptr<float>(), kH, kW, kThresh, kGain, valid_padding);
                        } else {
                            kernels::launch_apply_saturation_and_structure_weight(
                                pred.ptr<float>(), gt_f32.ptr<float>(), base_ptr, s_ptr, u8_struct,
                                sat_opt.ptr<float>(), sw_opt.ptr<float>(), kH, kW, kThresh, kGain, valid_padding);
                        }
                        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

                        const auto sr = sat_ref.cpu().to_vector();
                        const auto so = sat_opt.cpu().to_vector();
                        const auto wr = sw_ref.cpu().to_vector();
                        const auto wo = sw_opt.cpu().to_vector();
                        for (size_t i = 0; i < sr.size(); ++i) {
                            EXPECT_FLOAT_EQ(so[i], sr[i])
                                << "u8_gt=" << u8_gt << " u8_struct=" << u8_struct
                                << " use_base=" << use_base << " pad=" << valid_padding << " i=" << i;
                            EXPECT_NEAR(wo[i], wr[i], 1e-6f)
                                << "u8_gt=" << u8_gt << " u8_struct=" << u8_struct
                                << " use_base=" << use_base << " pad=" << valid_padding << " i=" << i;
                        }
                    }
                }
            }
        }
    }

    TEST(Phase2PerfTest, PpispInvertU8AndApplyToMatchReference) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        PPISP ppisp(1000);
        ppisp.register_frame(7, 1);
        ppisp.finalize();
        ppisp.exposure_params().fill_(0.45f);
        ppisp.vignetting_params().fill_(-0.08f);
        ppisp.color_params().copy_from(Tensor::from_vector(
            {0.1f, -0.05f, 0.08f, 0.04f, -0.06f, 0.03f, 0.05f, -0.02f}, {8}, Device::CUDA));

        constexpr int kH = 32;
        constexpr int kW = 40;
        std::vector<uint8_t> u8_h(3 * kH * kW);
        std::vector<float> f32_h(3 * kH * kW);
        for (size_t i = 0; i < u8_h.size(); ++i) {
            u8_h[i] = static_cast<uint8_t>((i * 29 + 7) % 256);
            f32_h[i] = static_cast<float>(u8_h[i]) * (1.0f / 255.0f);
        }
        Tensor img_u8 = Tensor::empty({3, kH, kW}, Device::CUDA, DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(img_u8.ptr<uint8_t>(), u8_h.data(), u8_h.size(), cudaMemcpyHostToDevice),
                  cudaSuccess);
        const Tensor img_f32 = Tensor::from_vector(f32_h, {3, kH, kW}, Device::CUDA);

        const Tensor inv_ref = ppisp.invert(img_f32, 1, 7);
        Tensor inv_u8;
        ppisp.invert_to(img_u8, inv_u8, 1, 7);
        Tensor inv_f32;
        ppisp.invert_to(img_f32, inv_f32, 1, 7);
        const PPISPRegion band{.y_offset = 6, .full_height = 48};
        const Tensor app_ref = ppisp.apply(img_f32, 1, 7, band, false);
        Tensor app_to;
        ppisp.apply_to(img_f32, app_to, 1, 7, band, false);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto ir = inv_ref.cpu().to_vector();
        const auto iu = inv_u8.cpu().to_vector();
        const auto if32 = inv_f32.cpu().to_vector();
        const auto ar = app_ref.cpu().to_vector();
        const auto at = app_to.cpu().to_vector();
        for (size_t i = 0; i < ir.size(); ++i) {
            EXPECT_NEAR(iu[i], ir[i], 1e-6f) << "invert_u8 mismatch at " << i;
            EXPECT_FLOAT_EQ(if32[i], ir[i]) << "invert_f32 mismatch at " << i;
            EXPECT_FLOAT_EQ(at[i], ar[i]) << "apply_to mismatch at " << i;
        }

        // Aliasing & invalid input rejection.
        Tensor alias_f32 = img_f32.clone();
        EXPECT_THROW(ppisp.apply_to(alias_f32, alias_f32, 1, 7), std::invalid_argument);
        EXPECT_THROW(ppisp.invert_to(alias_f32, alias_f32, 1, 7), std::invalid_argument);
    }

    TEST(Phase2PerfTest, MrnfNoiseInjectionFastPow150UpdatesVisibleLowOpacityAndAabb) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training::mrnf_strategy;

        constexpr size_t kN = 512;
        std::vector<float> means_h(kN * 3, 0.0f);
        std::vector<float> op_h(kN, 5.0f);
        std::vector<float> vis_h(kN, 0.0f);
        for (size_t i = 0; i < kN; ++i) {
            means_h[i * 3 + 0] = 0.01f * static_cast<float>(i);
            means_h[i * 3 + 1] = -0.02f * static_cast<float>(i % 16);
            means_h[i * 3 + 2] = 1.0f;
            if (i % 4 == 0) {
                op_h[i] = -3.0f; // low opacity -> large (1 - sigmoid(x))^150
                vis_h[i] = 2.0f; // visible -> must move
            } else if (i % 4 == 1) {
                op_h[i] = -3.0f;
                vis_h[i] = 0.0f; // invisible -> must NOT move
            } else if (i % 4 == 2) {
                op_h[i] = 4.0f;  // high opacity -> must NOT move
                vis_h[i] = 3.0f;
            }
        }
        Tensor means = Tensor::from_vector(means_h, {kN, 3}, Device::CUDA);
        const Tensor ops = Tensor::from_vector(op_h, {kN}, Device::CUDA);
        const Tensor vis = Tensor::from_vector(vis_h, {kN}, Device::CUDA);
        Tensor aabb = Tensor::empty({2, 8}, Device::CUDA, DataType::Float32);
        gsplat_lfs::launch_build_chunk_aabb(means.ptr<float>(), static_cast<uint32_t>(kN), aabb.ptr<float>(), nullptr);

        launch_mrnf_noise_injection(
            means.ptr<float>(), ops.ptr<float>(), vis.ptr<float>(),
            1e-3f, 5e3f, 0.5f, kN, 12345ULL, nullptr, aabb.ptr<float>());
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto after = means.cpu().to_vector();
        const auto box = aabb.cpu().to_vector();
        int moved = 0;
        for (size_t i = 0; i < kN; ++i) {
            const float dx = after[i * 3 + 0] - means_h[i * 3 + 0];
            const float dy = after[i * 3 + 1] - means_h[i * 3 + 1];
            const float dz = after[i * 3 + 2] - means_h[i * 3 + 2];
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (i % 4 == 0) {
                if (d2 > 0.0f)
                    ++moved;
                EXPECT_LE(std::abs(dx), 0.5f + 1e-6f);
                EXPECT_LE(std::abs(dy), 0.5f + 1e-6f);
                EXPECT_LE(std::abs(dz), 0.5f + 1e-6f);
            } else {
                EXPECT_FLOAT_EQ(d2, 0.0f) << "unexpected move at " << i;
            }
            const size_t b = i >> 8;
            EXPECT_LE(box[b * 8 + 0], after[i * 3 + 0] + 1e-6f);
            EXPECT_LE(box[b * 8 + 1], after[i * 3 + 1] + 1e-6f);
            EXPECT_LE(box[b * 8 + 2], after[i * 3 + 2] + 1e-6f);
            EXPECT_GE(box[b * 8 + 4], after[i * 3 + 0] - 1e-6f);
            EXPECT_GE(box[b * 8 + 5], after[i * 3 + 1] - 1e-6f);
            EXPECT_GE(box[b * 8 + 6], after[i * 3 + 2] - 1e-6f);
        }
        EXPECT_GT(moved, 100);
    }

    TEST(Phase2PerfTest, CompactProjectionTileSubMaskCullsDeadTilesWithoutDroppingLiveSplats) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;

        constexpr uint32_t kW = 128u;
        constexpr uint32_t kH = 128u;
        constexpr uint32_t kTileSize = 16u;
        constexpr uint32_t kTilesX = kW / kTileSize;
        constexpr uint32_t kTilesY = kH / kTileSize;
        constexpr uint32_t kN = 256u;

        // Place splats on a regular 16x16 grid in camera space at z = 4.0f spanning x,y in [-1.6, 1.6].
        // With fx=fy=120, cx=cy=64, x_img = 64 + 120 * (x / 4) = 64 + 30 * x in [16, 112].
        std::vector<float> means_h(kN * 3u, 0.0f);
        std::vector<float> quats_h(kN * 4u, 0.0f);
        std::vector<float> scales_h(kN * 3u, std::log(0.03f));
        std::vector<float> opac_h(kN, 2.0f);
        for (uint32_t i = 0; i < kN; ++i) {
            const uint32_t gx = i % 16u;
            const uint32_t gy = i / 16u;
            means_h[i * 3u + 0u] = -1.5f + 0.2f * static_cast<float>(gx);
            means_h[i * 3u + 1u] = -1.5f + 0.2f * static_cast<float>(gy);
            means_h[i * 3u + 2u] = 4.0f;
            quats_h[i * 4u + 0u] = 1.0f;
        }
        const std::vector<float> vm0_h = {
            1.f, 0.f, 0.f, 0.f,
            0.f, 1.f, 0.f, 0.f,
            0.f, 0.f, 1.f, 0.f,
            0.f, 0.f, 0.f, 1.f,
        };
        const std::vector<float> K_h = {
            120.f, 0.f, 64.f,
            0.f, 120.f, 64.f,
            0.f, 0.f, 1.f,
        };
        // Mask out the entire left half of tiles (tx < 4); keep the right half active (tx >= 4).
        std::vector<uint32_t> masks_h(kTilesX * kTilesY, 0u);
        for (uint32_t ty = 0; ty < kTilesY; ++ty) {
            for (uint32_t tx = 4u; tx < kTilesX; ++tx) {
                masks_h[ty * kTilesX + tx] = 0xffffu;
            }
        }

        const Tensor d_means = Tensor::from_vector(means_h, {kN, 3}, Device::CUDA);
        const Tensor d_quats = Tensor::from_vector(quats_h, {kN, 4}, Device::CUDA);
        const Tensor d_scales = Tensor::from_vector(scales_h, {kN, 3}, Device::CUDA);
        const Tensor d_opac = Tensor::from_vector(opac_h, {kN}, Device::CUDA);
        const Tensor d_vm0 = Tensor::from_vector(vm0_h, {1, 4, 4}, Device::CUDA);
        const Tensor d_K = Tensor::from_vector(K_h, {1, 3, 3}, Device::CUDA);
        Tensor d_masks = Tensor::empty({kTilesX * kTilesY}, Device::CUDA, DataType::Int32);
        ASSERT_EQ(cudaMemcpy(d_masks.data_ptr(), masks_h.data(), masks_h.size() * sizeof(uint32_t),
                             cudaMemcpyHostToDevice),
                  cudaSuccess);

        auto run_compact = [&](const uint32_t* tile_masks) {
            Tensor gids = Tensor::empty({kN}, Device::CUDA, DataType::Int32);
            Tensor radii = Tensor::empty({kN, 2}, Device::CUDA, DataType::Int32);
            Tensor m2 = Tensor::empty({kN, 2}, Device::CUDA);
            Tensor dep = Tensor::empty({kN}, Device::CUDA);
            Tensor con = Tensor::empty({kN, 3}, Device::CUDA);
            Tensor nnz_dev = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
            UnscentedTransformParameters ut{};
            gsplat_lfs::projection_ut_3dgs_compact(
                d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(), d_opac.ptr<float>(),
                d_vm0.ptr<float>(), nullptr, d_K.ptr<float>(),
                kN, kW, kH, 0.3f, 0.1f, 100.f, 0.0f, false,
                ::CameraModelType::PINHOLE, ut, ::ShutterType::GLOBAL,
                nullptr, nullptr, nullptr,
                kN, gids.ptr<int32_t>(), radii.ptr<int32_t>(), m2.ptr<float>(),
                dep.ptr<float>(), con.ptr<float>(), nullptr, nullptr, nullptr,
                reinterpret_cast<uint32_t*>(nnz_dev.data_ptr()), nullptr,
                nullptr, nullptr, -1.0f,
                tile_masks, tile_masks ? kTileSize : 0u,
                tile_masks ? kTilesX : 0u, tile_masks ? kTilesY : 0u);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const uint32_t nnz = static_cast<uint32_t>(nnz_dev.cpu().to_vector_int()[0]);
            struct Out {
                uint32_t nnz;
                std::vector<int32_t> gids;
                std::vector<float> m2;
                std::vector<float> dep;
                std::vector<float> con;
            };
            Out o{};
            o.nnz = nnz;
            o.gids.resize(nnz);
            o.m2.resize(nnz * 2u);
            o.dep.resize(nnz);
            o.con.resize(nnz * 3u);
            if (nnz > 0u) {
                EXPECT_EQ(cudaMemcpy(o.gids.data(), gids.ptr<int32_t>(), nnz * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);
                EXPECT_EQ(cudaMemcpy(o.m2.data(), m2.ptr<float>(), nnz * 2u * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
                EXPECT_EQ(cudaMemcpy(o.dep.data(), dep.ptr<float>(), nnz * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
                EXPECT_EQ(cudaMemcpy(o.con.data(), con.ptr<float>(), nnz * 3u * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
            }
            return o;
        };

        const auto full = run_compact(nullptr);
        const auto masked = run_compact(reinterpret_cast<const uint32_t*>(d_masks.data_ptr()));

        ASSERT_EQ(full.nnz, kN);
        ASSERT_GT(masked.nnz, 0u);
        ASSERT_LT(masked.nnz, full.nnz);

        std::vector<int32_t> masked_slot(kN, -1);
        for (uint32_t i = 0; i < masked.nnz; ++i) {
            ASSERT_GE(masked.gids[i], 0);
            ASSERT_LT(static_cast<uint32_t>(masked.gids[i]), kN);
            masked_slot[static_cast<size_t>(masked.gids[i])] = static_cast<int32_t>(i);
        }

        uint32_t culled_count = 0u;
        for (uint32_t i = 0; i < full.nnz; ++i) {
            const uint32_t gid = static_cast<uint32_t>(full.gids[i]);
            const float mx = full.m2[i * 2u + 0u];
            const float my = full.m2[i * 2u + 1u];
            const float rx = std::sqrt(full.con[i * 3u + 0u]);
            const int32_t px_min = std::max(0, static_cast<int32_t>(std::ceil(mx - rx - 0.5f)));
            const int32_t px_max = std::min(static_cast<int32_t>(kW) - 1,
                                            static_cast<int32_t>(std::floor(mx + rx - 0.5f)));
            const uint32_t tx0 = static_cast<uint32_t>(px_min) / kTileSize;
            const uint32_t tx1 = std::min(kTilesX - 1u, static_cast<uint32_t>(px_max) / kTileSize);
            const bool strictly_dead = (tx1 < 4u);
            if (strictly_dead) {
                EXPECT_EQ(masked_slot[gid], -1) << "dead-tile splat gid=" << gid << " was not culled";
                ++culled_count;
            } else {
                const int32_t ms = masked_slot[gid];
                ASSERT_GE(ms, 0) << "live splat gid=" << gid << " (tx0=" << tx0 << ", tx1=" << tx1 << ") was dropped";
                EXPECT_FLOAT_EQ(masked.m2[static_cast<size_t>(ms) * 2u + 0u], mx);
                EXPECT_FLOAT_EQ(masked.m2[static_cast<size_t>(ms) * 2u + 1u], my);
                EXPECT_FLOAT_EQ(masked.dep[static_cast<size_t>(ms)], full.dep[i]);
                EXPECT_FLOAT_EQ(masked.con[static_cast<size_t>(ms) * 3u + 0u], full.con[i * 3u + 0u]);
                EXPECT_FLOAT_EQ(masked.con[static_cast<size_t>(ms) * 3u + 1u], full.con[i * 3u + 1u]);
                EXPECT_FLOAT_EQ(masked.con[static_cast<size_t>(ms) * 3u + 2u], full.con[i * 3u + 2u]);
            }
        }
        EXPECT_GT(culled_count, 100u);
    }

    TEST(Phase2PerfTest, FisheyeFastRsAndActiveMaskConeConservativeParity) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;

        constexpr uint32_t kBlocks = 8u;
        constexpr uint32_t kN = kBlocks * 256u;
        constexpr uint32_t kW = 1280u;
        constexpr uint32_t kH = 1280u;
        constexpr uint32_t kTileSize = 16u;
        constexpr uint32_t kTilesX = kW / kTileSize;
        constexpr uint32_t kTilesY = kH / kTileSize;
        constexpr float kFx = 485.7f;
        constexpr float kFy = 485.8f;
        constexpr float kCx = 640.0f;
        constexpr float kCy = 640.0f;
        constexpr float kNear = 0.05f;
        constexpr float kFar = 1000.0f;

        std::vector<float> means_h(kN * 3u, 0.0f);
        std::vector<float> quats_h(kN * 4u, 0.0f);
        std::vector<float> scales_h(kN * 3u, std::log(0.04f));
        std::vector<float> opacs_h(kN, 2.0f);
        for (uint32_t i = 0; i < kN; ++i) {
            quats_h[i * 4u + 0u] = 1.0f;
            const uint32_t b = i / 256u;
            const uint32_t l = i % 256u;
            const float phi = 6.2831853f * (static_cast<float>(l) / 256.0f);
            if (b < 3u) {
                // Inside active circle (theta in [15 deg, 65 deg]).
                const float theta = 0.26f + 0.25f * static_cast<float>(b) + 0.001f * static_cast<float>(l % 32u);
                const float dist = 6.0f + 0.05f * static_cast<float>(l % 16u);
                means_h[i * 3u + 0u] = dist * std::sin(theta) * std::cos(phi);
                means_h[i * 3u + 1u] = dist * std::sin(theta) * std::sin(phi);
                means_h[i * 3u + 2u] = dist * std::cos(theta);
            } else if (b < 5u) {
                // Dead fisheye rim (theta ~ 98 deg, inside max_angle=110.3 deg, outside 600 px mask).
                // Cluster tightly in +X/-Z so chunk AABB stays strictly in the dead rim.
                const float theta = 1.71f + 0.0005f * static_cast<float>(l % 16u);
                const float sub_phi = (b == 3u ? 0.0f : 1.57f) + 0.002f * static_cast<float>(l / 16u);
                const float dist = 12.0f + 0.02f * static_cast<float>(l % 8u);
                means_h[i * 3u + 0u] = dist * std::sin(theta) * std::cos(sub_phi);
                means_h[i * 3u + 1u] = dist * std::sin(theta) * std::sin(sub_phi);
                means_h[i * 3u + 2u] = dist * std::cos(theta);
            } else if (b == 5u) {
                // Dead rim block containing one giant splat whose 2D footprint reaches inside the 600 px circle.
                const float theta = 1.48f; // ~84.8 deg (r_px ~ 658 px)
                const float dist = 5.0f;
                means_h[i * 3u + 0u] = dist * std::sin(theta);
                means_h[i * 3u + 1u] = 0.002f * static_cast<float>(l);
                means_h[i * 3u + 2u] = dist * std::cos(theta);
                if (l == 7u) {
                    scales_h[i * 3u + 0u] = std::log(0.6f);
                    scales_h[i * 3u + 1u] = std::log(0.6f);
                    scales_h[i * 3u + 2u] = std::log(0.6f);
                }
            } else {
                // Behind camera (theta > 130 deg): hits fast RS early reject.
                const float dist = 8.0f + 0.1f * static_cast<float>(l % 16u);
                means_h[i * 3u + 0u] = 0.2f * std::cos(phi);
                means_h[i * 3u + 1u] = 0.2f * std::sin(phi);
                means_h[i * 3u + 2u] = -dist;
            }
        }

        // Camera intrinsics & distortion matching real dual-fisheye rig.
        const Tensor d_K = Tensor::from_vector(
            {kFx, 0.0f, kCx,
             0.0f, kFy, kCy,
             0.0f, 0.0f, 1.0f},
            {1, 3, 3}, Device::CUDA);
        const std::vector<float> rad_h = {-0.0304197f, -0.0039649f, 0.0011998f, -0.0004835f};
        const Tensor d_rad = Tensor::from_vector(rad_h, {1, 4}, Device::CUDA);
        const float max_r_dist = std::hypot(kCx, kCy) / kFx;
        const float precomp_ang = geosun::splat::core::fisheye::compute_fisheye_max_angle<float>(
            rad_h[0], rad_h[1], rad_h[2], rad_h[3], max_r_dist);

        // Rolling-shutter pose pair: ~0.012 rad yaw + 0.02 m translation across full frame.
        const Tensor d_vm0 = Tensor::eye(4, Device::CUDA).unsqueeze(0);
        const float a = 0.012f;
        const float ca = std::cos(a);
        const float sa = std::sin(a);
        const Tensor d_vm1 = Tensor::from_vector(
            {ca, 0.0f, sa, 0.02f,
             0.0f, 1.0f, 0.0f, -0.01f,
             -sa, 0.0f, ca, 0.005f,
             0.0f, 0.0f, 0.0f, 1.0f},
            {1, 4, 4}, Device::CUDA);

        // Circular active mask of radius 600 px.
        std::vector<float> weights_h(static_cast<size_t>(kH) * kW, 0.0f);
        for (uint32_t y = 0; y < kH; ++y) {
            const float dy = static_cast<float>(y) + 0.5f - kCy;
            for (uint32_t x = 0; x < kW; ++x) {
                const float dx = static_cast<float>(x) + 0.5f - kCx;
                if (dx * dx + dy * dy <= 600.0f * 600.0f) {
                    weights_h[static_cast<size_t>(y) * kW + x] = 1.0f;
                }
            }
        }
        const Tensor d_weights = Tensor::from_vector(weights_h, {kH, kW}, Device::CUDA);
        Tensor d_tile_masks = Tensor::empty({kTilesY, kTilesX}, Device::CUDA, DataType::Int32);
        Tensor d_active_r_bits = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
        gsplat_lfs::launch_tile_sub_masks_from_pixels(
            d_weights.ptr<float>(), kW, kH, kTileSize, kTilesX, kTilesY,
            reinterpret_cast<uint32_t*>(d_tile_masks.ptr<int32_t>()), nullptr, 8u,
            kCx, kCy, reinterpret_cast<uint32_t*>(d_active_r_bits.ptr<int32_t>()));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const uint32_t active_r_bits = static_cast<uint32_t>(d_active_r_bits.cpu().to_vector_int()[0]);
        float active_r_px = 0.0f;
        std::memcpy(&active_r_px, &active_r_bits, sizeof(float));
        EXPECT_GE(active_r_px, 600.0f);
        EXPECT_LT(active_r_px, 635.0f);

        const Tensor d_means = Tensor::from_vector(means_h, {kN, 3}, Device::CUDA);
        const Tensor d_quats = Tensor::from_vector(quats_h, {kN, 4}, Device::CUDA);
        const Tensor d_scales = Tensor::from_vector(scales_h, {kN, 3}, Device::CUDA);
        const Tensor d_opacs = Tensor::from_vector(opacs_h, {kN}, Device::CUDA);
        Tensor d_chunk_aabb = Tensor::empty({kBlocks, 8}, Device::CUDA, DataType::Float32);
        Tensor d_chunk_max_ls = Tensor::empty({kBlocks}, Device::CUDA, DataType::Float32);
        gsplat_lfs::launch_build_chunk_aabb(d_means.ptr<float>(), kN, d_chunk_aabb.ptr<float>(), nullptr);
        geosun::splat::training::kernels::launch_build_chunk_max_log_scale(
            d_scales.ptr<float>(), kN, d_chunk_max_ls.ptr<float>(), nullptr);

        struct RunRes {
            uint32_t nnz = 0;
            uint32_t culled = 0;
            std::vector<int32_t> gids;
            std::vector<float> m2;
            std::vector<float> con;
        };
        auto run_proj = [&](const float* aabb_p, const uint32_t* tmask_p,
                            const float* max_ls_p, const uint32_t* active_r_p) -> RunRes {
            Tensor gids = Tensor::empty({kN}, Device::CUDA, DataType::Int32);
            Tensor radii = Tensor::empty({kN, 2}, Device::CUDA, DataType::Int32);
            Tensor m2 = Tensor::empty({kN, 2}, Device::CUDA, DataType::Float32);
            Tensor dep = Tensor::empty({kN}, Device::CUDA, DataType::Float32);
            Tensor con = Tensor::empty({kN, 3}, Device::CUDA, DataType::Float32);
            Tensor ctr = Tensor::zeros({2}, Device::CUDA, DataType::Int32);
            UnscentedTransformParameters ut{};
            gsplat_lfs::projection_ut_3dgs_compact(
                d_means.ptr<float>(), d_quats.ptr<float>(), d_scales.ptr<float>(), d_opacs.ptr<float>(),
                d_vm0.ptr<float>(), d_vm1.ptr<float>(), d_K.ptr<float>(),
                kN, kW, kH, 0.3f, kNear, kFar, 0.0f, false,
                ::CameraModelType::FISHEYE, ut, ::ShutterType::ROLLING_LEFT_TO_RIGHT,
                d_rad.ptr<float>(), nullptr, nullptr,
                kN, gids.ptr<int32_t>(), radii.ptr<int32_t>(),
                m2.ptr<float>(), dep.ptr<float>(), con.ptr<float>(),
                nullptr, nullptr, nullptr,
                reinterpret_cast<uint32_t*>(ctr.ptr<int32_t>()), nullptr,
                aabb_p,
                aabb_p ? (reinterpret_cast<uint32_t*>(ctr.ptr<int32_t>()) + 1) : nullptr,
                precomp_ang,
                tmask_p, tmask_p ? kTileSize : 0u, tmask_p ? kTilesX : 0u, tmask_p ? kTilesY : 0u,
                max_ls_p, active_r_p);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto c = ctr.cpu().to_vector_int();
            RunRes r;
            r.nnz = static_cast<uint32_t>(c[0]);
            r.culled = static_cast<uint32_t>(c[1]);
            r.gids = gids.slice(0, 0, r.nnz).cpu().to_vector_int();
            r.m2 = m2.slice(0, 0, r.nnz).cpu().to_vector();
            r.con = con.slice(0, 0, r.nnz).cpu().to_vector();
            return r;
        };

        const auto* const tmask_ptr = reinterpret_cast<const uint32_t*>(d_tile_masks.ptr<int32_t>());
        const auto* const active_r_ptr = reinterpret_cast<const uint32_t*>(d_active_r_bits.ptr<int32_t>());

        const auto base_aabb = run_proj(d_chunk_aabb.ptr<float>(), tmask_ptr, nullptr, nullptr);
        const auto tight = run_proj(d_chunk_aabb.ptr<float>(), tmask_ptr, d_chunk_max_ls.ptr<float>(), active_r_ptr);

        // Tight active-mask cone must cull the dead-rim blocks (blocks 3 and 4) in addition to behind-camera blocks (6, 7).
        EXPECT_GT(tight.culled, base_aabb.culled);
        EXPECT_GE(tight.culled, 4u);

        // Giant rim splat (block 5, local 7) reaches inside the 600 px circle and must NOT be falsely culled.
        std::vector<int32_t> tight_gids_sorted = tight.gids;
        std::sort(tight_gids_sorted.begin(), tight_gids_sorted.end());
        const int32_t giant_gid = static_cast<int32_t>(5u * 256u + 7u);
        EXPECT_TRUE(std::binary_search(tight_gids_sorted.begin(), tight_gids_sorted.end(), giant_gid));

        // Every splat surviving base_aabb (which uses the exact same active tile mask) must survive tight
        // with identical projected means and conics (zero false culls, exact RS projection parity).
        ASSERT_EQ(tight.nnz, base_aabb.nnz);
        std::unordered_map<int32_t, size_t> tight_pos;
        tight_pos.reserve(tight.nnz);
        for (uint32_t i = 0; i < tight.nnz; ++i) {
            tight_pos.emplace(tight.gids[i], static_cast<size_t>(i));
        }
        for (uint32_t i = 0; i < base_aabb.nnz; ++i) {
            const auto it = tight_pos.find(base_aabb.gids[i]);
            ASSERT_NE(it, tight_pos.end()) << "active splat gid=" << base_aabb.gids[i] << " falsely culled";
            const size_t j = it->second;
            EXPECT_NEAR(tight.m2[j * 2u + 0u], base_aabb.m2[i * 2u + 0u], 1e-5f);
            EXPECT_NEAR(tight.m2[j * 2u + 1u], base_aabb.m2[i * 2u + 1u], 1e-5f);
            EXPECT_NEAR(tight.con[j * 3u + 0u], base_aabb.con[i * 3u + 0u], 1e-5f);
            EXPECT_NEAR(tight.con[j * 3u + 1u], base_aabb.con[i * 3u + 1u], 1e-5f);
            EXPECT_NEAR(tight.con[j * 3u + 2u], base_aabb.con[i * 3u + 2u], 1e-5f);
        }

        // Adversarial stress suite: near-camera large splats (d_lo ~ 2.1 * sigma_r), strong rolling-shutter
        // rotation + translation, off-center principal point, margin-band extrapolation (margin=0.1),
        // GLOBAL shutter, ROLLING_TOP_TO_BOTTOM, empty active mask, and calc_mip=true.
        constexpr float kOffCx = 560.0f;
        constexpr float kOffCy = 710.0f;
        const Tensor d_K_off = Tensor::from_vector(
            {kFx, 0.0f, kOffCx,
             0.0f, kFy, kOffCy,
             0.0f, 0.0f, 1.0f},
            {1, 3, 3}, Device::CUDA);
        const float max_diag_off = std::hypot(
            std::max(static_cast<float>(kW) - kOffCx, kOffCx),
            std::max(static_cast<float>(kH) - kOffCy, kOffCy));
        const float precomp_ang_off = geosun::splat::core::fisheye::compute_fisheye_max_angle<float>(
            rad_h[0], rad_h[1], rad_h[2], rad_h[3], max_diag_off / kFx);

        // Strong RS pose pair: 0.12 rad yaw+pitch + 0.14 m translation.
        const float strong_a = 0.12f;
        const float sca = std::cos(strong_a);
        const float ssa = std::sin(strong_a);
        const Tensor d_vm1_strong = Tensor::from_vector(
            {sca, 0.0f, ssa, 0.11f,
             0.0f, 1.0f, 0.0f, -0.07f,
             -ssa, 0.0f, sca, 0.05f,
             0.0f, 0.0f, 0.0f, 1.0f},
            {1, 4, 4}, Device::CUDA);

        // Build near-camera stress splats around the mask rim (radius 520 px around off-center principal point).
        constexpr uint32_t kAdvBlocks = 4u;
        constexpr uint32_t kAdvN = kAdvBlocks * 256u;
        std::vector<float> adv_means_h(kAdvN * 3u, 0.0f);
        std::vector<float> adv_quats_h(kAdvN * 4u, 0.0f);
        std::vector<float> adv_scales_h(kAdvN * 3u, std::log(0.05f));
        std::vector<float> adv_opacs_h(kAdvN, 2.0f);
        for (uint32_t i = 0; i < kAdvN; ++i) {
            adv_quats_h[i * 4u + 0u] = 1.0f;
            const uint32_t b = i / 256u;
            const uint32_t l = i % 256u;
            const float phi = 6.2831853f * (static_cast<float>(l) / 256.0f);
            if (b == 0u) {
                // Near-camera large splats right at the active rim + margin band:
                // scale = 0.42 -> sigma_r = sqrt(3)*0.42 ~= 0.727; dist ~= 1.65 -> d_lo ~= 2.15 * sigma_r.
                const float theta = 1.05f + 0.45f * (static_cast<float>(l % 16u) / 15.0f);
                const float dist = 1.65f + 0.08f * static_cast<float>(l % 8u);
                adv_means_h[i * 3u + 0u] = dist * std::sin(theta) * std::cos(phi);
                adv_means_h[i * 3u + 1u] = dist * std::sin(theta) * std::sin(phi);
                adv_means_h[i * 3u + 2u] = dist * std::cos(theta);
                adv_scales_h[i * 3u + 0u] = std::log(0.42f);
                adv_scales_h[i * 3u + 1u] = std::log(0.38f);
                adv_scales_h[i * 3u + 2u] = std::log(0.40f);
            } else if (b == 1u) {
                // Rim-straddling block with medium splats near active border.
                const float theta = 1.10f + 0.02f * static_cast<float>(l % 16u);
                const float dist = 3.2f + 0.05f * static_cast<float>(l % 8u);
                adv_means_h[i * 3u + 0u] = dist * std::sin(theta) * std::cos(phi);
                adv_means_h[i * 3u + 1u] = dist * std::sin(theta) * std::sin(phi);
                adv_means_h[i * 3u + 2u] = dist * std::cos(theta);
                adv_scales_h[i * 3u + 0u] = std::log(0.28f);
                adv_scales_h[i * 3u + 1u] = std::log(0.28f);
                adv_scales_h[i * 3u + 2u] = std::log(0.28f);
            } else if (b == 2u) {
                // Tightly clustered dead-rim block well outside 520 px mask.
                const float theta = 1.68f + 0.001f * static_cast<float>(l % 8u);
                const float sub_phi = 0.2f + 0.002f * static_cast<float>(l / 16u);
                const float dist = 10.0f;
                adv_means_h[i * 3u + 0u] = dist * std::sin(theta) * std::cos(sub_phi);
                adv_means_h[i * 3u + 1u] = dist * std::sin(theta) * std::sin(sub_phi);
                adv_means_h[i * 3u + 2u] = dist * std::cos(theta);
            } else {
                // Interior active splats.
                const float theta = 0.25f + 0.55f * (static_cast<float>(l % 16u) / 15.0f);
                const float dist = 4.0f + 0.1f * static_cast<float>(l % 8u);
                adv_means_h[i * 3u + 0u] = dist * std::sin(theta) * std::cos(phi);
                adv_means_h[i * 3u + 1u] = dist * std::sin(theta) * std::sin(phi);
                adv_means_h[i * 3u + 2u] = dist * std::cos(theta);
            }
        }
        const Tensor d_adv_means = Tensor::from_vector(adv_means_h, {kAdvN, 3}, Device::CUDA);
        const Tensor d_adv_quats = Tensor::from_vector(adv_quats_h, {kAdvN, 4}, Device::CUDA);
        const Tensor d_adv_scales = Tensor::from_vector(adv_scales_h, {kAdvN, 3}, Device::CUDA);
        const Tensor d_adv_opacs = Tensor::from_vector(adv_opacs_h, {kAdvN}, Device::CUDA);
        Tensor d_adv_aabb = Tensor::empty({kAdvBlocks, 8}, Device::CUDA, DataType::Float32);
        Tensor d_adv_max_ls = Tensor::empty({kAdvBlocks}, Device::CUDA, DataType::Float32);
        gsplat_lfs::launch_build_chunk_aabb(d_adv_means.ptr<float>(), kAdvN, d_adv_aabb.ptr<float>(), nullptr);
        geosun::splat::training::kernels::launch_build_chunk_max_log_scale(
            d_adv_scales.ptr<float>(), kAdvN, d_adv_max_ls.ptr<float>(), nullptr);

        // Off-center active mask (radius 520 px around (kOffCx, kOffCy)) and empty mask (all zeros).
        std::vector<float> off_weights_h(static_cast<size_t>(kH) * kW, 0.0f);
        for (uint32_t y = 0; y < kH; ++y) {
            const float dy = static_cast<float>(y) + 0.5f - kOffCy;
            for (uint32_t x = 0; x < kW; ++x) {
                const float dx = static_cast<float>(x) + 0.5f - kOffCx;
                if (dx * dx + dy * dy <= 520.0f * 520.0f) {
                    off_weights_h[static_cast<size_t>(y) * kW + x] = 1.0f;
                }
            }
        }
        const Tensor d_off_weights = Tensor::from_vector(off_weights_h, {kH, kW}, Device::CUDA);
        Tensor d_off_tile_masks = Tensor::empty({kTilesY, kTilesX}, Device::CUDA, DataType::Int32);
        Tensor d_off_active_r = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
        gsplat_lfs::launch_tile_sub_masks_from_pixels(
            d_off_weights.ptr<float>(), kW, kH, kTileSize, kTilesX, kTilesY,
            reinterpret_cast<uint32_t*>(d_off_tile_masks.ptr<int32_t>()), nullptr, 8u,
            kOffCx, kOffCy, reinterpret_cast<uint32_t*>(d_off_active_r.ptr<int32_t>()));

        const Tensor d_empty_weights = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Float32);
        Tensor d_empty_tile_masks = Tensor::empty({kTilesY, kTilesX}, Device::CUDA, DataType::Int32);
        Tensor d_empty_active_r = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
        gsplat_lfs::launch_tile_sub_masks_from_pixels(
            d_empty_weights.ptr<float>(), kW, kH, kTileSize, kTilesX, kTilesY,
            reinterpret_cast<uint32_t*>(d_empty_tile_masks.ptr<int32_t>()), nullptr, 8u,
            kOffCx, kOffCy, reinterpret_cast<uint32_t*>(d_empty_active_r.ptr<int32_t>()));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(d_empty_active_r.cpu().to_vector_int()[0], 0);

        auto run_adv = [&](const ::ShutterType shutter, const bool calc_mip,
                           const uint32_t* tmask_p, const float* max_ls_p, const uint32_t* active_r_p) -> RunRes {
            Tensor gids = Tensor::empty({kAdvN}, Device::CUDA, DataType::Int32);
            Tensor radii = Tensor::empty({kAdvN, 2}, Device::CUDA, DataType::Int32);
            Tensor m2 = Tensor::empty({kAdvN, 2}, Device::CUDA, DataType::Float32);
            Tensor dep = Tensor::empty({kAdvN}, Device::CUDA, DataType::Float32);
            Tensor con = Tensor::empty({kAdvN, 3}, Device::CUDA, DataType::Float32);
            Tensor comp = calc_mip ? Tensor::empty({kAdvN}, Device::CUDA, DataType::Float32) : Tensor();
            Tensor ctr = Tensor::zeros({2}, Device::CUDA, DataType::Int32);
            UnscentedTransformParameters ut{};
            ut.in_image_margin_factor = 0.1f;
            gsplat_lfs::projection_ut_3dgs_compact(
                d_adv_means.ptr<float>(), d_adv_quats.ptr<float>(), d_adv_scales.ptr<float>(), d_adv_opacs.ptr<float>(),
                d_vm0.ptr<float>(),
                (shutter == ::ShutterType::GLOBAL) ? nullptr : d_vm1_strong.ptr<float>(),
                d_K_off.ptr<float>(),
                kAdvN, kW, kH, 0.3f, kNear, kFar, 0.0f, calc_mip,
                ::CameraModelType::FISHEYE, ut, shutter,
                d_rad.ptr<float>(), nullptr, nullptr,
                kAdvN, gids.ptr<int32_t>(), radii.ptr<int32_t>(),
                m2.ptr<float>(), dep.ptr<float>(), con.ptr<float>(),
                calc_mip ? comp.ptr<float>() : nullptr, nullptr, nullptr,
                reinterpret_cast<uint32_t*>(ctr.ptr<int32_t>()), nullptr,
                d_adv_aabb.ptr<float>(),
                reinterpret_cast<uint32_t*>(ctr.ptr<int32_t>()) + 1,
                precomp_ang_off,
                tmask_p, kTileSize, kTilesX, kTilesY,
                max_ls_p, active_r_p);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto c = ctr.cpu().to_vector_int();
            RunRes r;
            r.nnz = static_cast<uint32_t>(c[0]);
            r.culled = static_cast<uint32_t>(c[1]);
            r.gids = gids.slice(0, 0, r.nnz).cpu().to_vector_int();
            r.m2 = m2.slice(0, 0, r.nnz).cpu().to_vector();
            r.con = con.slice(0, 0, r.nnz).cpu().to_vector();
            // Stash integer radii in extra helper vector via host copy below when needed.
            return r;
        };

        const auto off_tmask_h = d_off_tile_masks.cpu().to_vector_int();
        const auto* const off_tmask_p = reinterpret_cast<const uint32_t*>(d_off_tile_masks.ptr<int32_t>());
        const auto* const off_r_p = reinterpret_cast<const uint32_t*>(d_off_active_r.ptr<int32_t>());
        const auto* const empty_tmask_p = reinterpret_cast<const uint32_t*>(d_empty_tile_masks.ptr<int32_t>());
        const auto* const empty_r_p = reinterpret_cast<const uint32_t*>(d_empty_active_r.ptr<int32_t>());

        auto run_adv_with_radii = [&](const ::ShutterType shutter, const bool calc_mip,
                                      const uint32_t* tmask_p, const float* max_ls_p, const uint32_t* active_r_p,
                                      std::vector<int32_t>& out_radii) -> RunRes {
            Tensor gids = Tensor::empty({kAdvN}, Device::CUDA, DataType::Int32);
            Tensor radii = Tensor::empty({kAdvN, 2}, Device::CUDA, DataType::Int32);
            Tensor m2 = Tensor::empty({kAdvN, 2}, Device::CUDA, DataType::Float32);
            Tensor dep = Tensor::empty({kAdvN}, Device::CUDA, DataType::Float32);
            Tensor con = Tensor::empty({kAdvN, 3}, Device::CUDA, DataType::Float32);
            Tensor comp = calc_mip ? Tensor::empty({kAdvN}, Device::CUDA, DataType::Float32) : Tensor();
            Tensor ctr = Tensor::zeros({2}, Device::CUDA, DataType::Int32);
            UnscentedTransformParameters ut{};
            ut.in_image_margin_factor = 0.1f;
            gsplat_lfs::projection_ut_3dgs_compact(
                d_adv_means.ptr<float>(), d_adv_quats.ptr<float>(), d_adv_scales.ptr<float>(), d_adv_opacs.ptr<float>(),
                d_vm0.ptr<float>(),
                (shutter == ::ShutterType::GLOBAL) ? nullptr : d_vm1_strong.ptr<float>(),
                d_K_off.ptr<float>(),
                kAdvN, kW, kH, 0.3f, kNear, kFar, 0.0f, calc_mip,
                ::CameraModelType::FISHEYE, ut, shutter,
                d_rad.ptr<float>(), nullptr, nullptr,
                kAdvN, gids.ptr<int32_t>(), radii.ptr<int32_t>(),
                m2.ptr<float>(), dep.ptr<float>(), con.ptr<float>(),
                calc_mip ? comp.ptr<float>() : nullptr, nullptr, nullptr,
                reinterpret_cast<uint32_t*>(ctr.ptr<int32_t>()), nullptr,
                d_adv_aabb.ptr<float>(),
                reinterpret_cast<uint32_t*>(ctr.ptr<int32_t>()) + 1,
                precomp_ang_off,
                tmask_p, kTileSize, kTilesX, kTilesY,
                max_ls_p, active_r_p);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto c = ctr.cpu().to_vector_int();
            RunRes r;
            r.nnz = static_cast<uint32_t>(c[0]);
            r.culled = static_cast<uint32_t>(c[1]);
            r.gids = gids.slice(0, 0, r.nnz).cpu().to_vector_int();
            r.m2 = m2.slice(0, 0, r.nnz).cpu().to_vector();
            r.con = con.slice(0, 0, r.nnz).cpu().to_vector();
            out_radii = radii.slice(0, 0, r.nnz).cpu().to_vector_int();
            return r;
        };

        auto bbox_hits_active_tile = [&](const float mx, const float my, const int32_t rx_i, const int32_t ry_i) -> bool {
            const int32_t px_min = std::max(0, static_cast<int32_t>(std::ceil(mx - static_cast<float>(rx_i) - 0.5f)));
            const int32_t px_max = std::min(static_cast<int32_t>(kW) - 1,
                                            static_cast<int32_t>(std::floor(mx + static_cast<float>(rx_i) - 0.5f)));
            const int32_t py_min = std::max(0, static_cast<int32_t>(std::ceil(my - static_cast<float>(ry_i) - 0.5f)));
            const int32_t py_max = std::min(static_cast<int32_t>(kH) - 1,
                                            static_cast<int32_t>(std::floor(my + static_cast<float>(ry_i) - 0.5f)));
            if (px_min > px_max || py_min > py_max) {
                return false;
            }
            const uint32_t tx0 = std::min(kTilesX - 1u, static_cast<uint32_t>(px_min) / kTileSize);
            const uint32_t tx1 = std::min(kTilesX - 1u, static_cast<uint32_t>(px_max) / kTileSize);
            const uint32_t ty0 = std::min(kTilesY - 1u, static_cast<uint32_t>(py_min) / kTileSize);
            const uint32_t ty1 = std::min(kTilesY - 1u, static_cast<uint32_t>(py_max) / kTileSize);
            for (uint32_t ty = ty0; ty <= ty1; ++ty) {
                for (uint32_t tx = tx0; tx <= tx1; ++tx) {
                    if (off_tmask_h[static_cast<size_t>(ty) * kTilesX + tx] != 0) {
                        return true;
                    }
                }
            }
            return false;
        };

        for (const auto shutter : {::ShutterType::GLOBAL,
                                   ::ShutterType::ROLLING_LEFT_TO_RIGHT,
                                   ::ShutterType::ROLLING_TOP_TO_BOTTOM}) {
            for (const bool calc_mip : {false, true}) {
                std::vector<int32_t> ref_radii;
                std::vector<int32_t> tight_radii;
                const auto ref_r = run_adv_with_radii(shutter, calc_mip, off_tmask_p, nullptr, nullptr, ref_radii);
                const auto tight_r = run_adv_with_radii(
                    shutter, calc_mip, off_tmask_p, d_adv_max_ls.ptr<float>(), off_r_p, tight_radii);

                std::unordered_map<int32_t, size_t> tight_map;
                tight_map.reserve(tight_r.nnz);
                for (uint32_t i = 0; i < tight_r.nnz; ++i) {
                    tight_map.emplace(tight_r.gids[i], static_cast<size_t>(i));
                }
                // Note: projection_ut_3dgs_compact only checks tile_sub_masks for <=2x2-tile splats, so ref_r
                // may emit >2x2-tile dead-rim splats that intersect_tile discards. Tight cone culling must NEVER
                // drop any splat whose 2D bbox intersects an active tile, and must match m2/con identically.
                for (uint32_t i = 0; i < ref_r.nnz; ++i) {
                    const float mx = ref_r.m2[i * 2u + 0u];
                    const float my = ref_r.m2[i * 2u + 1u];
                    const int32_t rx_i = ref_radii[i * 2u + 0u];
                    const int32_t ry_i = ref_radii[i * 2u + 1u];
                    const auto it = tight_map.find(ref_r.gids[i]);
                    if (bbox_hits_active_tile(mx, my, rx_i, ry_i)) {
                        ASSERT_NE(it, tight_map.end())
                            << "active splat gid=" << ref_r.gids[i]
                            << " (m2=" << mx << "," << my << " r=" << rx_i << "," << ry_i << ")"
                            << " falsely culled under shutter=" << static_cast<int>(shutter)
                            << " calc_mip=" << calc_mip;
                        const size_t j = it->second;
                        EXPECT_NEAR(tight_r.m2[j * 2u + 0u], mx, 1e-5f);
                        EXPECT_NEAR(tight_r.m2[j * 2u + 1u], my, 1e-5f);
                    }
                }
                if (calc_mip) {
                    EXPECT_EQ(tight_r.nnz, ref_r.nnz);
                } else {
                    EXPECT_GE(tight_r.culled, 1u)
                        << "dead-rim block should be culled under shutter=" << static_cast<int>(shutter);
                }
            }
        }
        // Empty active mask (active_r_px == 0) must safely fall back to max_ang with identical output to ref.
        const auto empty_ref = run_adv(::ShutterType::ROLLING_LEFT_TO_RIGHT, false, empty_tmask_p, nullptr, nullptr);
        const auto empty_tight = run_adv(
            ::ShutterType::ROLLING_LEFT_TO_RIGHT, false, empty_tmask_p, d_adv_max_ls.ptr<float>(), empty_r_p);
        EXPECT_EQ(empty_tight.nnz, empty_ref.nnz);
        EXPECT_EQ(empty_tight.culled, empty_ref.culled);
    }

    TEST(Phase2PerfTest, SplatDataChunkAabbSnapshotSurvivesConcurrentReallocation) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;

        constexpr size_t kN = 512;
        SplatData splats(
            0,
            Tensor::zeros({kN, 3}, Device::CUDA),
            Tensor::zeros({kN, 1, 3}, Device::CUDA),
            Tensor::empty({kN, 0, 3}, Device::CUDA),
            Tensor::full({kN, 3}, -3.0f, Device::CUDA),
            Tensor::full({kN, 4}, 1.0f, Device::CUDA),
            Tensor::zeros({kN, 1}, Device::CUDA),
            1.0f);

        EXPECT_FALSE(splats.snapshot_valid_chunk_aabb(kN).is_valid());
        EXPECT_EQ(splats.chunk_aabb_bytes(), 0u);

        float* const aabb_ptr = splats.ensure_chunk_aabb(kN, nullptr);
        ASSERT_NE(aabb_ptr, nullptr);
        gsplat_lfs::launch_build_chunk_aabb(splats.means().ptr<float>(), static_cast<uint32_t>(kN), aabb_ptr, nullptr);
        splats.mark_chunk_aabb_valid(kN, nullptr);

        const Tensor snap = splats.snapshot_valid_chunk_aabb(kN);
        ASSERT_TRUE(snap.is_valid());
        const void* const snap_ptr = snap.data_ptr();
        EXPECT_GE(splats.chunk_aabb_bytes(), 2u * 8u * sizeof(float));

        // Simulate concurrent invalidation and larger reallocation on training thread:
        // the by-value snapshot must keep its original GPU buffer valid and readable.
        splats.invalidate_chunk_aabb();
        EXPECT_FALSE(splats.snapshot_valid_chunk_aabb(kN).is_valid());
        float* const grown_ptr = splats.ensure_chunk_aabb(kN * 8u, nullptr);
        ASSERT_NE(grown_ptr, nullptr);
        EXPECT_NE(static_cast<const void*>(grown_ptr), snap_ptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto h_snap = snap.cpu().to_vector();
        ASSERT_GE(h_snap.size(), 16u);
        EXPECT_FLOAT_EQ(h_snap[0], 0.0f);
    }

    TEST(Phase2PerfTest, MrnfNoiseInjectionTailAndAllNanChunkSafety) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training::mrnf_strategy;

        // N = 515 covers non-multiple-of-4 and non-multiple-of-256 tail, plus chunk 0 = all-NaN,
        // chunk 1 = finite mixed active/inactive, chunk 2 = 3-splat tail.
        constexpr size_t kN = 515;
        std::vector<float> means_h(kN * 3u, 0.0f);
        std::vector<float> op_h(kN, -3.0f);
        std::vector<float> vis_h(kN, 2.0f);
        for (size_t i = 0; i < 256u; ++i) {
            means_h[i * 3u + 0u] = std::numeric_limits<float>::quiet_NaN();
            means_h[i * 3u + 1u] = std::numeric_limits<float>::quiet_NaN();
            means_h[i * 3u + 2u] = std::numeric_limits<float>::quiet_NaN();
        }
        for (size_t i = 256u; i < kN; ++i) {
            means_h[i * 3u + 0u] = 0.01f * static_cast<float>(i - 256u);
            means_h[i * 3u + 1u] = -0.02f * static_cast<float>(i % 13u);
            means_h[i * 3u + 2u] = 1.0f;
            if (i % 3u == 1u) {
                vis_h[i] = 0.0f;
            }
        }
        Tensor means_a = Tensor::from_vector(means_h, {kN, 3}, Device::CUDA);
        Tensor means_b = Tensor::from_vector(means_h, {kN, 3}, Device::CUDA);
        const Tensor ops = Tensor::from_vector(op_h, {kN}, Device::CUDA);
        const Tensor vis = Tensor::from_vector(vis_h, {kN}, Device::CUDA);
        Tensor aabb = Tensor::empty({3, 8}, Device::CUDA, DataType::Float32);
        gsplat_lfs::launch_build_chunk_aabb(means_a.ptr<float>(), static_cast<uint32_t>(kN), aabb.ptr<float>(), nullptr);

        launch_mrnf_noise_injection(
            means_a.ptr<float>(), ops.ptr<float>(), vis.ptr<float>(),
            1e-3f, 5e3f, 0.5f, kN, 98765ULL, nullptr, aabb.ptr<float>());
        launch_mrnf_noise_injection(
            means_b.ptr<float>(), ops.ptr<float>(), vis.ptr<float>(),
            1e-3f, 5e3f, 0.5f, kN, 98765ULL, nullptr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto h_a = means_a.cpu().to_vector();
        const auto h_b = means_b.cpu().to_vector();
        const auto box = aabb.cpu().to_vector();
        for (size_t i = 256u; i < kN; ++i) {
            for (size_t d = 0; d < 3u; ++d) {
                EXPECT_TRUE(std::isfinite(h_a[i * 3u + d]));
                EXPECT_FLOAT_EQ(h_a[i * 3u + d], h_b[i * 3u + d]) << "chunk_aabb parity mismatch at " << i;
            }
            const size_t b = i >> 8;
            EXPECT_LE(box[b * 8u + 0u], h_a[i * 3u + 0u] + 1e-6f);
            EXPECT_LE(box[b * 8u + 1u], h_a[i * 3u + 1u] + 1e-6f);
            EXPECT_LE(box[b * 8u + 2u], h_a[i * 3u + 2u] + 1e-6f);
            EXPECT_GE(box[b * 8u + 4u], h_a[i * 3u + 0u] - 1e-6f);
            EXPECT_GE(box[b * 8u + 5u], h_a[i * 3u + 1u] - 1e-6f);
            EXPECT_GE(box[b * 8u + 6u], h_a[i * 3u + 2u] - 1e-6f);
        }
        // All-NaN chunk 0 must stay empty (min > max) and never poison finite chunks.
        EXPECT_GT(box[0], box[4]);
    }

    TEST(Phase2PerfTest, SortByDepthMonotonicAndBoundaryHandling) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;

        const float kInf = std::numeric_limits<float>::infinity();
        const float kNan = std::numeric_limits<float>::quiet_NaN();
        const std::vector<float> depths_h = {
            10.001f, // 0: closely spaced vs index 3 (must remain strictly ordered in 32-bit FP32)
            kNan,    // 1: NaN -> tail
            0.05f,   // 2: near
            10.0f,   // 3: normal
            500.0f,  // 4: far
            1.0f,    // 5: culled -> tail
            1e-6f,   // 6: very near positive
            kInf,    // 7: +Inf -> tail
            2.5f,    // 8: mid
            50.001f, // 9: closely spaced vs index 11 (within 16-bit bin, exact in 32-bit)
            1e7f,    // 10: very far finite (before culled/NaN/Inf)
            50.0f,   // 11: mid-far
            0.0f,    // 12: +0 -> front
        };
        const uint32_t n = static_cast<uint32_t>(depths_h.size());
        std::vector<int32_t> radii_h(n * 2u, 4);
        radii_h[5u * 2u + 0u] = 0; // index 5 culled
        radii_h[5u * 2u + 1u] = 0;

        const Tensor d_depths = Tensor::from_vector(depths_h, {n}, Device::CUDA);
        const Tensor d_radii = Tensor::from_vector(radii_h, {n, 2}, Device::CUDA);
        Tensor d_k0 = Tensor::empty({n}, Device::CUDA, DataType::Int32);
        Tensor d_k1 = Tensor::empty({n}, Device::CUDA, DataType::Int32);
        Tensor d_v0 = Tensor::empty({n}, Device::CUDA, DataType::Int32);
        Tensor d_v1 = Tensor::empty({n}, Device::CUDA, DataType::Int32);
        const size_t ws_bytes = gsplat_lfs::query_depth_sort_workspace_bytes(n, nullptr);
        Tensor d_ws = Tensor::empty({std::max<size_t>(ws_bytes, 1u)}, Device::CUDA, DataType::UInt8);

        const int32_t* const sorted_ptr = gsplat_lfs::sort_by_depth(
            d_depths.ptr<float>(), n,
            reinterpret_cast<uint32_t*>(d_k0.data_ptr()),
            reinterpret_cast<uint32_t*>(d_k1.data_ptr()),
            d_v0.ptr<int32_t>(), d_v1.ptr<int32_t>(),
            nullptr, d_radii.ptr<int32_t>(), d_ws.data_ptr(), ws_bytes);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<int32_t> ord(n);
        ASSERT_EQ(cudaMemcpy(ord.data(), sorted_ptr, n * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);

        auto pos_of = [&](const int32_t idx) -> size_t {
            const auto it = std::find(ord.begin(), ord.end(), idx);
            EXPECT_NE(it, ord.end());
            return static_cast<size_t>(it - ord.begin());
        };

        // Exact FP32 monotonic ordering, including closely spaced pairs (10.0 vs 10.001, 50.0 vs 50.001).
        EXPECT_LT(pos_of(12), pos_of(6)); // 0.0 < 1e-6
        EXPECT_LT(pos_of(6), pos_of(2));  // 1e-6 < 0.05
        EXPECT_LT(pos_of(2), pos_of(8));  // 0.05 < 2.5
        EXPECT_LT(pos_of(8), pos_of(3));  // 2.5 < 10.0
        EXPECT_LT(pos_of(3), pos_of(0));  // 10.0 < 10.001
        EXPECT_LT(pos_of(0), pos_of(11)); // 10.001 < 50.0
        EXPECT_LT(pos_of(11), pos_of(9)); // 50.0 < 50.001
        EXPECT_LT(pos_of(9), pos_of(4));  // 50.001 < 500.0
        EXPECT_LT(pos_of(4), pos_of(10)); // 500.0 < 1e7

        // Culled (5), NaN (1), and +Inf (7) must cluster in the last 3 slots.
        EXPECT_GE(pos_of(5), n - 3u);
        EXPECT_GE(pos_of(1), n - 3u);
        EXPECT_GE(pos_of(7), n - 3u);
    }

    TEST(Phase2PerfTest, WarpGranularityLazySkipAndV3CheckpointUpgrade) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        // Part A: Inside a single 256-splat chunk, activating only warp 0 (splats 0..31) and
        // warp 9 (splats 288..319) must keep warps 1..7 and 8, 10..15 strictly lazy, yet match
        // an unskipped reference after flush_lazy_steps().
        constexpr size_t kN = 512;
        auto make_splats = [&]() {
            std::vector<float> means_h(kN * 3, 0.0f);
            std::vector<float> sh0_h(kN * 3, 0.1f);
            std::vector<float> scale_h(kN * 3, -2.5f);
            std::vector<float> rot_h(kN * 4, 0.0f);
            std::vector<float> opac_h(kN, 0.5f);
            for (size_t i = 0; i < kN; ++i) {
                means_h[i * 3 + 0] = 0.01f * static_cast<float>(i);
                means_h[i * 3 + 1] = -0.02f * static_cast<float>(i % 19);
                means_h[i * 3 + 2] = 2.0f;
                rot_h[i * 4 + 0] = 1.0f;
            }
            return SplatData(
                0,
                Tensor::from_vector(means_h, {kN, 3}, Device::CUDA),
                Tensor::from_vector(sh0_h, {kN, 1, 3}, Device::CUDA),
                Tensor::empty({kN, 0, 3}, Device::CUDA),
                Tensor::from_vector(scale_h, {kN, 3}, Device::CUDA),
                Tensor::from_vector(rot_h, {kN, 4}, Device::CUDA),
                Tensor::from_vector(opac_h, {kN, 1}, Device::CUDA),
                1.0f);
        };

        SplatData splat_fast = make_splats();
        SplatData splat_ref = make_splats();
        AdamConfig cfg;
        cfg.lr = 0.01f;
        AdamOptimizer opt_fast(splat_fast, cfg);
        AdamOptimizer opt_ref(splat_ref, cfg);
        opt_fast.allocate_gradients();
        opt_ref.allocate_gradients();

        std::vector<float> bp_h(kN, 0.0f);
        std::vector<float> grad_seed(kN * 3, 0.05f);
        std::vector<float> grad_sparse(kN * 3, 0.0f);
        for (size_t i = 0; i < 32; ++i) {
            bp_h[i] = 0.6f;
            grad_sparse[i * 3 + 0] = 0.12f;
        }
        for (size_t i = 288; i < 320; ++i) {
            bp_h[i] = 0.4f;
            grad_sparse[i * 3 + 1] = -0.08f;
        }
        const Tensor bp = Tensor::from_vector(bp_h, {kN}, Device::CUDA);
        const Tensor t_seed = Tensor::from_vector(grad_seed, {kN, 3}, Device::CUDA);
        const Tensor t_sparse = Tensor::from_vector(grad_sparse, {kN, 3}, Device::CUDA);

        // Steps 1..100: seed moments on all warps.
        for (int s = 1; s <= 100; ++s) {
            opt_fast.get_grad(ParamType::Means).copy_from(t_seed);
            opt_ref.get_grad(ParamType::Means).copy_from(t_seed);
            opt_fast.step(s);
            opt_ref.step(s);
        }
        // Steps 101..106: only warp 0 (bit 0 of chunk 0) and warp 9 (bit 1 of chunk 1) active.
        const uint8_t warp_bits[2] = {0x01u, 0x02u};
        for (int s = 101; s <= 106; ++s) {
            opt_fast.get_grad(ParamType::Means).copy_from(t_sparse);
            uint8_t* abp = opt_fast.prepare_active_block_bp(kN, bp.ptr<float>(), nullptr);
            ASSERT_EQ(cudaMemcpy(abp, warp_bits, 2, cudaMemcpyHostToDevice), cudaSuccess);
            opt_fast.set_gut_regularization({
                .blend_peak = bp.ptr<float>(),
                .trust_blend_peak_for_active = true,
            });
            opt_fast.step(s);

            opt_ref.get_grad(ParamType::Means).copy_from(t_sparse);
            opt_ref.step(s);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto* st_fast = opt_fast.get_state(ParamType::Means);
        ASSERT_NE(st_fast, nullptr);
        ASSERT_EQ(st_fast->lazy_step.numel(), 16u);
        const auto ls_h = st_fast->lazy_step.cpu().to_vector_int();
        for (size_t w = 0; w < 16u; ++w) {
            if (w == 0u || w == 9u) {
                EXPECT_EQ(ls_h[w], 106) << "active warp " << w;
            } else {
                EXPECT_EQ(ls_h[w], 100) << "inactive warp " << w << " should stay skipped inside same 256 chunk";
            }
        }

        opt_fast.flush_lazy_steps();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto m_fast = splat_fast.means().cpu().to_vector();
        const auto m_ref = splat_ref.means().cpu().to_vector();
        for (size_t i = 0; i < m_ref.size(); ++i) {
            EXPECT_NEAR(m_fast[i], m_ref[i], 2e-3f) << "flushed warp-lazy mismatch at " << i;
        }

        // Part B: Backward-compatible v3 (256-splat bounds) -> v4 (32-splat bounds) lossless upgrade.
        SplatData splat_v3 = make_splats();
        AdamOptimizer opt_v3_src(splat_v3, cfg);
        opt_v3_src.allocate_gradients();
        opt_v3_src.get_grad(ParamType::Means).copy_from(t_seed);
        opt_v3_src.step(1);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        // Craft a v3 binary AdamOptimizer stream where each 256-splat chunk has 1 bounds row
        // and packed bytes encode exact values under those coarse chunk bounds.
        std::vector<float> coarse_bounds_h = {
            -1.0f, 1.0f, 0.0f, 20.0f,
            -0.5f, 0.8f, 0.0f, 15.0f,
        };
        Tensor coarse_bounds_cpu = Tensor::from_vector(coarse_bounds_h, {2, 4}, Device::CPU);
        std::vector<uint8_t> packed_bytes_h(kN * 3u * 4u, 0u);
        for (size_t p = 0; p < kN; ++p) {
            const size_t cb = p / 256u;
            const float* mm = coarse_bounds_h.data() + cb * 4u;
            for (size_t c = 0; c < 3u; ++c) {
                const float u = (cb == 0u ? 0.25f : -0.15f) + 0.01f * static_cast<float>(c);
                const float ls = 8.0f + 0.5f * static_cast<float>(c);
                joint_adam::Codec16::encode_us(
                    packed_bytes_h.data(), p * 3u + c, u, ls, mm[0], mm[1], mm[2], mm[3]);
            }
        }
        Tensor packed_cpu = Tensor::empty({kN, 12}, Device::CPU, DataType::UInt8);
        std::memcpy(packed_cpu.data_ptr(), packed_bytes_h.data(), packed_bytes_h.size());

        std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
        const uint32_t magic = 0x4C464144u;
        const uint32_t v3_ver = 3u;
        ss.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        ss.write(reinterpret_cast<const char*>(&v3_ver), sizeof(v3_ver));
        ss.write(reinterpret_cast<const char*>(&cfg.lr), sizeof(cfg.lr));
        ss.write(reinterpret_cast<const char*>(&cfg.beta1), sizeof(cfg.beta1));
        ss.write(reinterpret_cast<const char*>(&cfg.beta2), sizeof(cfg.beta2));
        ss.write(reinterpret_cast<const char*>(&cfg.eps), sizeof(cfg.eps));
        ss.write(reinterpret_cast<const char*>(&cfg.growth_factor), sizeof(cfg.growth_factor));
        ss.write(reinterpret_cast<const char*>(&cfg.initial_capacity), sizeof(cfg.initial_capacity));
        const uint32_t num_lrs = 0u;
        ss.write(reinterpret_cast<const char*>(&num_lrs), sizeof(num_lrs));
        const uint32_t num_states = 1u;
        ss.write(reinterpret_cast<const char*>(&num_states), sizeof(num_states));
        const std::string sname = "means";
        const uint32_t name_len = static_cast<uint32_t>(sname.size());
        const int64_t step_cnt = 1;
        const size_t cap = kN;
        const size_t sz = kN;
        const int32_t jbits = 16;
        ss.write(reinterpret_cast<const char*>(&name_len), sizeof(name_len));
        ss.write(sname.data(), name_len);
        ss.write(reinterpret_cast<const char*>(&step_cnt), sizeof(step_cnt));
        ss.write(reinterpret_cast<const char*>(&cap), sizeof(cap));
        ss.write(reinterpret_cast<const char*>(&sz), sizeof(sz));
        ss.write(reinterpret_cast<const char*>(&jbits), sizeof(jbits));
        ss << packed_cpu << coarse_bounds_cpu;

        SplatData splat_loaded = make_splats();
        AdamOptimizer opt_loaded(splat_loaded, cfg);
        ss.seekg(0);
        ASSERT_NO_THROW(opt_loaded.deserialize(ss));

        const auto* st_loaded = opt_loaded.get_state(ParamType::Means);
        ASSERT_NE(st_loaded, nullptr);
        ASSERT_EQ(st_loaded->joint_bounds.shape()[0], 16u);
        const auto exp_bounds = st_loaded->joint_bounds.cpu().to_vector();
        for (size_t w = 0; w < 16u; ++w) {
            const size_t cb = w / 8u;
            for (size_t d = 0; d < 4u; ++d) {
                EXPECT_FLOAT_EQ(exp_bounds[w * 4u + d], coarse_bounds_h[cb * 4u + d]);
            }
        }

        // Also test non-multiple-of-32/256 N = 257 (v3 has 2 coarse blocks -> v4 expands to 9 warp blocks).
        constexpr size_t kOddN = 257;
        SplatData odd_splats(
            0,
            Tensor::zeros({kOddN, 3}, Device::CUDA),
            Tensor::zeros({kOddN, 1, 3}, Device::CUDA),
            Tensor::empty({kOddN, 0, 3}, Device::CUDA),
            Tensor::full({kOddN, 3}, -2.0f, Device::CUDA),
            Tensor::zeros({kOddN, 4}, Device::CUDA),
            Tensor::zeros({kOddN, 1}, Device::CUDA),
            1.0f);
        Tensor odd_packed = Tensor::zeros({kOddN, 12}, Device::CPU, DataType::UInt8);
        std::vector<float> odd_coarse = {-0.75f, 0.75f, -5.0f, 1.5f, -0.25f, 0.5f, -4.0f, 2.5f};
        Tensor odd_bounds = Tensor::from_vector(odd_coarse, {2, 4}, Device::CPU);
        std::stringstream ss_odd;
        ss_odd.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        ss_odd.write(reinterpret_cast<const char*>(&v3_ver), sizeof(v3_ver));
        ss_odd.write(reinterpret_cast<const char*>(&cfg.lr), sizeof(cfg.lr));
        ss_odd.write(reinterpret_cast<const char*>(&cfg.beta1), sizeof(cfg.beta1));
        ss_odd.write(reinterpret_cast<const char*>(&cfg.beta2), sizeof(cfg.beta2));
        ss_odd.write(reinterpret_cast<const char*>(&cfg.eps), sizeof(cfg.eps));
        ss_odd.write(reinterpret_cast<const char*>(&cfg.growth_factor), sizeof(cfg.growth_factor));
        ss_odd.write(reinterpret_cast<const char*>(&cfg.initial_capacity), sizeof(cfg.initial_capacity));
        ss_odd.write(reinterpret_cast<const char*>(&num_lrs), sizeof(num_lrs));
        ss_odd.write(reinterpret_cast<const char*>(&num_states), sizeof(num_states));
        const size_t odd_sz = kOddN;
        ss_odd.write(reinterpret_cast<const char*>(&name_len), sizeof(name_len));
        ss_odd.write(sname.data(), name_len);
        ss_odd.write(reinterpret_cast<const char*>(&step_cnt), sizeof(step_cnt));
        ss_odd.write(reinterpret_cast<const char*>(&odd_sz), sizeof(odd_sz));
        ss_odd.write(reinterpret_cast<const char*>(&odd_sz), sizeof(odd_sz));
        ss_odd.write(reinterpret_cast<const char*>(&jbits), sizeof(jbits));
        ss_odd << odd_packed << odd_bounds;

        AdamOptimizer opt_odd(odd_splats, cfg);
        ss_odd.seekg(0);
        ASSERT_NO_THROW(opt_odd.deserialize(ss_odd));
        const auto* st_odd = opt_odd.get_state(ParamType::Means);
        ASSERT_NE(st_odd, nullptr);
        ASSERT_EQ(st_odd->joint_bounds.shape()[0], 9u);
        const auto odd_exp = st_odd->joint_bounds.cpu().to_vector();
        for (size_t w = 0; w < 9u; ++w) {
            const size_t cb = w / 8u;
            for (size_t d = 0; d < 4u; ++d) {
                EXPECT_FLOAT_EQ(odd_exp[w * 4u + d], odd_coarse[cb * 4u + d]);
            }
        }
    }

    TEST(Phase2PerfTest, PpispInvertToSkyMaskMatchesFullInvertOnSkyPixels) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        constexpr int kH = 32;
        constexpr int kW = 32;
        PPISPConfig cfg;
        PPISP ppisp(1000, cfg);
        ppisp.register_frame(0, 0);
        ppisp.finalize();

        std::vector<uint8_t> img_u8_h(3u * kH * kW);
        std::vector<uint8_t> mask_u8_h(kH * kW);
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const size_t p = static_cast<size_t>(y * kW + x);
                img_u8_h[0 * kH * kW + p] = static_cast<uint8_t>((x * 7 + y * 3) & 255);
                img_u8_h[1 * kH * kW + p] = static_cast<uint8_t>((x * 5 + y * 11 + 40) & 255);
                img_u8_h[2 * kH * kW + p] = static_cast<uint8_t>((x * 9 + y * 2 + 80) & 255);
                mask_u8_h[p] = (y < 8) ? 128u : ((y < 16) ? 192u : ((y < 24) ? 255u : 0u));
            }
        }
        Tensor img_u8 = Tensor::empty({3, kH, kW}, Device::CUDA, DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(img_u8.data_ptr(), img_u8_h.data(), img_u8_h.size(), cudaMemcpyHostToDevice), cudaSuccess);
        Tensor mask_u8 = Tensor::empty({kH, kW}, Device::CUDA, DataType::UInt8);
        ASSERT_EQ(cudaMemcpy(mask_u8.data_ptr(), mask_u8_h.data(), mask_u8_h.size(), cudaMemcpyHostToDevice), cudaSuccess);

        Tensor out_full = Tensor::full({3, kH, kW}, -9.0f, Device::CUDA);
        Tensor out_masked = Tensor::full({3, kH, kW}, -9.0f, Device::CUDA);
        ppisp.invert_to(img_u8, out_full, 0, 0, nullptr);
        ppisp.invert_to(img_u8, out_masked, 0, 0, nullptr, mask_u8);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto full_v = out_full.cpu().to_vector();
        const auto masked_v = out_masked.cpu().to_vector();
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const size_t p = static_cast<size_t>(y * kW + x);
                for (size_t c = 0; c < 3u; ++c) {
                    const size_t idx = c * kH * kW + p;
                    if (mask_u8_h[p] == 128u) {
                        EXPECT_FLOAT_EQ(masked_v[idx], full_v[idx]) << "sky pixel mismatch at (" << x << "," << y << ")";
                    } else {
                        EXPECT_FLOAT_EQ(masked_v[idx], -9.0f) << "non-sky pixel should be skipped at (" << x << "," << y << ")";
                    }
                }
            }
        }

        // Also test Float32 sky_mask and invalid sky_mask validation.
        std::vector<float> mask_f32_h(kH * kW);
        for (size_t p = 0; p < mask_u8_h.size(); ++p) {
            mask_f32_h[p] = static_cast<float>(mask_u8_h[p]) / 255.0f;
        }
        Tensor mask_f32 = Tensor::from_vector(mask_f32_h, {1, kH, kW}, Device::CUDA);
        Tensor out_f32 = Tensor::full({3, kH, kW}, -7.0f, Device::CUDA);
        ppisp.invert_to(img_u8, out_f32, 0, 0, nullptr, mask_f32);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto f32_v = out_f32.cpu().to_vector();
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const size_t p = static_cast<size_t>(y * kW + x);
                for (size_t c = 0; c < 3u; ++c) {
                    const size_t idx = c * kH * kW + p;
                    if (mask_u8_h[p] == 128u) {
                        EXPECT_FLOAT_EQ(f32_v[idx], full_v[idx]);
                    } else {
                        EXPECT_FLOAT_EQ(f32_v[idx], -7.0f);
                    }
                }
            }
        }
        const Tensor bad_dtype = Tensor::zeros({kH, kW}, Device::CUDA, DataType::Bool);
        EXPECT_THROW(ppisp.invert_to(img_u8, out_f32, 0, 0, nullptr, bad_dtype), std::invalid_argument);
        const Tensor bad_shape = Tensor::zeros({kH, kW, 1}, Device::CUDA, DataType::Float32);
        EXPECT_THROW(ppisp.invert_to(img_u8, out_f32, 0, 0, nullptr, bad_shape), std::invalid_argument);
    }

    TEST(Phase2PerfTest, BilateralGridFullResidencyDeserializeRoundTrip) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        BilateralGrid::Config cfg;
        cfg.lr = 0.05;
        cfg.per_image_adam = true;
        BilateralGrid grid(6, 4, 4, 2, 100, cfg);

        const Tensor rgb = Tensor::full({3, 16, 16}, 0.45f, Device::CUDA);
        const Tensor grad_out = Tensor::full({3, 16, 16}, 0.02f, Device::CUDA);
        for (int img = 0; img < 6; ++img) {
            grid.zero_grad();
            (void)grid.apply(rgb, img);
            (void)grid.backward(rgb, grad_out, img);
            grid.step_image(img, 0.1f);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::stringstream ss;
        grid.serialize(ss);

        BilateralGrid loaded(1, 1, 1, 1, 100, cfg);
        ss.seekg(0);
        ASSERT_NO_THROW(loaded.deserialize(ss));

        // Verify bulk-uploaded full-resident slices match pre-serialize forward outputs bit-for-bit,
        // then mutate and re-serialize to verify dirty write-back works on pre-bound slots.
        for (int img = 0; img < 6; ++img) {
            const auto before = grid.apply(rgb, img).cpu().to_vector();
            const auto after = loaded.apply(rgb, img).cpu().to_vector();
            ASSERT_EQ(before.size(), after.size());
            for (size_t i = 0; i < before.size(); ++i) {
                EXPECT_NEAR(before[i], after[i], 1e-6f) << "img=" << img << " i=" << i;
            }
        }
        loaded.zero_grad();
        (void)loaded.backward(rgb, grad_out, 3);
        loaded.step_image(3, 0.1f);
        std::stringstream ss2;
        loaded.serialize(ss2);
        BilateralGrid reloaded(1, 1, 1, 1, 100, cfg);
        ss2.seekg(0);
        ASSERT_NO_THROW(reloaded.deserialize(ss2));
        const auto mut_before = loaded.apply(rgb, 3).cpu().to_vector();
        const auto mut_after = reloaded.apply(rgb, 3).cpu().to_vector();
        ASSERT_EQ(mut_before.size(), mut_after.size());
        for (size_t i = 0; i < mut_before.size(); ++i) {
            EXPECT_NEAR(mut_before[i], mut_after[i], 1e-6f);
        }
    }

    TEST(Phase2PerfTest, BilateralGridCodec8LegacyV5UpgradeAndTailDimensions) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        // 1) Non-multiple-of-32 slice (1x1x1x9 = 9 elements) + per_image_adam=false lazy decay (K > 1).
        BilateralGrid::Config lazy_cfg;
        lazy_cfg.lr = 0.05;
        lazy_cfg.beta1 = 0.9;
        lazy_cfg.beta2 = 0.99;
        lazy_cfg.eps = 1e-8;
        lazy_cfg.warmup_steps = 0;
        lazy_cfg.per_image_adam = false;
        lazy_cfg.charbonnier_tv = true;

        BilateralGrid tail_grid(3, 1, 1, 1, 100, lazy_cfg);
        const Tensor rgb = Tensor::full({3, 8, 8}, 0.5f, Device::CUDA);
        const Tensor grad_out = Tensor::full({3, 8, 8}, 0.04f, Device::CUDA);
        // Visit image 0, advance global step with images 1 and 2, then revisit image 0 (K = 5 > 1).
        for (int img : {0, 1, 2, 1, 2, 0}) {
            tail_grid.zero_grad();
            (void)tail_grid.apply(rgb, img);
            (void)tail_grid.backward(rgb, grad_out, img);
            tail_grid.step_image(img, 0.01f);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto tail_vals = tail_grid.grids().cpu().to_vector();
        ASSERT_EQ(tail_vals.size(), 27u);
        for (float v : tail_vals) {
            EXPECT_TRUE(std::isfinite(v));
        }
        // Image 0 ch0 EV moved negative under positive dL/dRGB.
        EXPECT_LT(tail_vals[0], -1e-3f);

        // Round-trip v6 checkpoint on the tail-dimension grid and verify zero-grad momentum parity.
        std::stringstream v6_ss(std::ios::in | std::ios::out | std::ios::binary);
        tail_grid.serialize(v6_ss);
        v6_ss.seekg(0);
        BilateralGrid tail_loaded(1, 1, 1, 1, 10, lazy_cfg);
        ASSERT_NO_THROW(tail_loaded.deserialize(v6_ss));
        EXPECT_EQ(tail_loaded.grids().cpu().to_vector(), tail_vals);

        tail_grid.zero_grad();
        tail_grid.step_image(0, 0.0f);
        tail_loaded.zero_grad();
        tail_loaded.step_image(0, 0.0f);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto after_orig_zero = tail_grid.grids().cpu().to_vector();
        const auto after_v6_zero = tail_loaded.grids().cpu().to_vector();
        EXPECT_EQ(after_v6_zero, after_orig_zero);
        EXPECT_LT(after_v6_zero[0], tail_vals[0] - 1e-4f);

        // Corrupt v6 checkpoint with inverted moment_bounds must fail loudly.
        {
            std::stringstream bad_v6(std::ios::in | std::ios::out | std::ios::binary);
            auto write_u = [&](const auto& val) {
                bad_v6.write(reinterpret_cast<const char*>(&val), sizeof(val));
            };
            write_u(uint32_t{0x4C464247u});
            write_u(uint32_t{6u});
            write_u(int32_t{1});
            write_u(int32_t{1});
            write_u(int32_t{1});
            write_u(int32_t{1});
            write_u(uint32_t{4});
            write_u(uint32_t{72});
            write_u(double{0.05});
            write_u(double{0.9});
            write_u(double{0.99});
            write_u(double{1e-8});
            write_u(int32_t{0});
            write_u(double{0.01});
            write_u(double{0.01});
            write_u(int32_t{1});
            write_u(int32_t{0});
            write_u(int32_t{1});
            write_u(int32_t{1});
            write_u(float{0.0f});
            write_u(int64_t{1});
            write_u(double{0.05});
            write_u(double{0.05});
            write_u(int32_t{100});
            const Tensor z_g = Tensor::zeros({1, 9, 1, 1, 1}, Device::CPU, DataType::Float32);
            const Tensor z_p = Tensor::zeros({1, 18}, Device::CPU, DataType::UInt8);
            const Tensor bad_b = Tensor::from_vector({1.0f, -1.0f, 0.0f, 0.0f}, {1, 1, 4}, Device::CPU);
            bad_v6 << z_g << z_p << bad_b;
            const int64_t z64 = 0;
            write_u(z64);
            write_u(z64);
            write_u(int32_t{0});
            bad_v6.seekg(0);
            BilateralGrid bad_loader(1, 1, 1, 1, 10, lazy_cfg);
            EXPECT_THROW(bad_loader.deserialize(bad_v6), std::runtime_error);
        }

        // 2) Authentic legacy v5 FP32 checkpoint deserializes cleanly into Codec8 moments.
        constexpr int kN = 2;
        constexpr int kW = 2;
        constexpr int kH = 2;
        constexpr int kL = 2;
        constexpr int kC = 9;
        const size_t slice_elems = static_cast<size_t>(kC * kL * kH * kW);
        std::vector<float> h_grids(static_cast<size_t>(kN) * slice_elems, 0.0f);
        std::vector<float> h_avg(static_cast<size_t>(kN) * slice_elems, 0.0f);
        std::vector<float> h_avg_sq(static_cast<size_t>(kN) * slice_elems, 0.0f);
        for (size_t i = 0; i < h_grids.size(); ++i) {
            h_grids[i] = 0.02f * std::sin(static_cast<float>(i) * 0.37f);
            h_avg[i] = (i % 2u == 0u ? 1.0f : -1.0f) * (1e-3f + 2e-4f * static_cast<float>(i % 7u));
            h_avg_sq[i] = 1e-5f * static_cast<float>(1u + (i % 11u));
        }
        const TensorShape grid_shape{static_cast<size_t>(kN), static_cast<size_t>(kC),
                                     static_cast<size_t>(kL), static_cast<size_t>(kH), static_cast<size_t>(kW)};
        const Tensor t_grids = Tensor::from_vector(h_grids, grid_shape, Device::CPU);
        const Tensor t_avg = Tensor::from_vector(h_avg, grid_shape, Device::CPU);
        const Tensor t_avg_sq = Tensor::from_vector(h_avg_sq, grid_shape, Device::CPU);

        std::stringstream v5_ss(std::ios::in | std::ios::out | std::ios::binary);
        auto write_le = [&](const auto& val) {
            v5_ss.write(reinterpret_cast<const char*>(&val), sizeof(val));
        };
        const uint32_t magic = 0x4C464247u;
        const uint32_t v5_ver = 5u;
        write_le(magic);
        write_le(v5_ver);
        write_le(static_cast<int32_t>(kN));
        write_le(static_cast<int32_t>(kW));
        write_le(static_cast<int32_t>(kH));
        write_le(static_cast<int32_t>(kL));
        // Config schema v4 (72 bytes)
        write_le(uint32_t{4});
        write_le(uint32_t{72});
        write_le(double{0.05});   // lr
        write_le(double{0.8});    // beta1
        write_le(double{0.95});   // beta2
        write_le(double{1e-8});   // eps
        write_le(int32_t{0});     // warmup_steps
        write_le(double{0.01});   // warmup_start_factor
        write_le(double{0.05});   // final_lr_factor
        write_le(int32_t{1});     // ExposureChroma
        write_le(int32_t{0});     // reserved
        write_le(int32_t{1});     // per_image_adam
        write_le(int32_t{1});     // charbonnier_tv
        write_le(float{0.002f});  // zero_prior_weight
        // Optimizer metadata
        write_le(int64_t{42});    // step
        write_le(double{0.04});   // current_lr
        write_le(double{0.05});   // initial_lr
        write_le(int32_t{1000});  // total_iterations
        v5_ss << t_grids << t_avg << t_avg_sq;
        const std::array<int64_t, 2> last_steps = {40, 41};
        const std::array<int64_t, 2> img_steps = {10, 12};
        v5_ss.write(reinterpret_cast<const char*>(last_steps.data()), sizeof(last_steps));
        v5_ss.write(reinterpret_cast<const char*>(img_steps.data()), sizeof(img_steps));
        write_le(int32_t{0});     // num_mod_frames

        v5_ss.seekg(0);
        BilateralGrid upgraded(1, 1, 1, 1, 10, lazy_cfg);
        ASSERT_NO_THROW(upgraded.deserialize(v5_ss));
        EXPECT_EQ(upgraded.grids().cpu().to_vector(), h_grids);

        // Step upgraded v5 grid with ZERO gradient & ZERO TV to prove Codec8 transcoded moments
        // drive the analytic Adam momentum update within 8-bit quantization accuracy.
        upgraded.zero_grad();
        upgraded.step_image(0, 0.0f);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto after_step = upgraded.grids().cpu().to_vector();
        const double bc1_rcp = 1.0 / (1.0 - std::pow(0.8, 11.0));
        const double bc2_sqrt_rcp = 1.0 / std::sqrt(1.0 - std::pow(0.95, 11.0));
        for (size_t i = 0; i < slice_elems; ++i) {
            ASSERT_TRUE(std::isfinite(after_step[i]));
            const double m_new = 0.8 * static_cast<double>(h_avg[i]);
            const double v_new = 0.95 * static_cast<double>(h_avg_sq[i]);
            const double expected_delta =
                -0.04 * (m_new * bc1_rcp) / (std::sqrt(v_new) * bc2_sqrt_rcp + 1e-8);
            const double actual_delta = static_cast<double>(after_step[i]) - static_cast<double>(h_grids[i]);
            EXPECT_NEAR(actual_delta, expected_delta, 1.5e-3) << "v5 zero-grad momentum cell " << i;
        }

        // Legacy v5 checkpoint with NaN moment must fail loudly instead of UB.
        {
            std::vector<float> bad_avg = h_avg;
            bad_avg[3] = std::numeric_limits<float>::quiet_NaN();
            const Tensor t_bad_avg = Tensor::from_vector(bad_avg, grid_shape, Device::CPU);
            std::stringstream bad_v5(std::ios::in | std::ios::out | std::ios::binary);
            auto write_b = [&](const auto& val) {
                bad_v5.write(reinterpret_cast<const char*>(&val), sizeof(val));
            };
            write_b(magic);
            write_b(v5_ver);
            write_b(static_cast<int32_t>(kN));
            write_b(static_cast<int32_t>(kW));
            write_b(static_cast<int32_t>(kH));
            write_b(static_cast<int32_t>(kL));
            write_b(uint32_t{4});
            write_b(uint32_t{72});
            write_b(double{0.05});
            write_b(double{0.8});
            write_b(double{0.95});
            write_b(double{1e-8});
            write_b(int32_t{0});
            write_b(double{0.01});
            write_b(double{0.05});
            write_b(int32_t{1});
            write_b(int32_t{0});
            write_b(int32_t{1});
            write_b(int32_t{1});
            write_b(float{0.002f});
            write_b(int64_t{42});
            write_b(double{0.04});
            write_b(double{0.05});
            write_b(int32_t{1000});
            bad_v5 << t_grids << t_bad_avg << t_avg_sq;
            bad_v5.write(reinterpret_cast<const char*>(last_steps.data()), sizeof(last_steps));
            bad_v5.write(reinterpret_cast<const char*>(img_steps.data()), sizeof(img_steps));
            write_b(int32_t{0});
            bad_v5.seekg(0);
            BilateralGrid bad_v5_loader(1, 1, 1, 1, 10, lazy_cfg);
            EXPECT_THROW(bad_v5_loader.deserialize(bad_v5), std::runtime_error);
        }
    }

    TEST(Phase2PerfTest, SortByDepthU24MonotonicPrecisionAndFallback) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;

        // 1) Parameter derivation & fallback checks.
        uint32_t min_b = 0, max_b = 0, shift = 0;
        ASSERT_TRUE(gsplat_lfs::compute_depth_u24_key_params(0.05f, 1000.0f, min_b, max_b, shift));
        EXPECT_EQ(shift, 3u); // 20 mantissa bits (~0.000095% relative precision)
        ASSERT_TRUE(gsplat_lfs::compute_depth_u24_key_params(0.01f, 10000.0f, min_b, max_b, shift));
        EXPECT_EQ(shift, 4u); // 19 mantissa bits (~0.00019% relative precision)
        EXPECT_FALSE(gsplat_lfs::compute_depth_u24_key_params(0.0f, 100.0f, min_b, max_b, shift));
        EXPECT_FALSE(gsplat_lfs::compute_depth_u24_key_params(-0.1f, 100.0f, min_b, max_b, shift));
        EXPECT_FALSE(gsplat_lfs::compute_depth_u24_key_params(10.0f, 5.0f, min_b, max_b, shift));
        EXPECT_FALSE(gsplat_lfs::compute_depth_u24_key_params(1e-12f, 1e12f, min_b, max_b, shift));
        EXPECT_FALSE(gsplat_lfs::compute_depth_u24_key_params(
            0.05f, std::numeric_limits<float>::infinity(), min_b, max_b, shift));

        // 2) End-to-end GPU u24 sort on [0.05, 1000] with sub-millimeter separation & edge cases.
        ASSERT_TRUE(gsplat_lfs::compute_depth_u24_key_params(0.05f, 1000.0f, min_b, max_b, shift));
        const float kInf = std::numeric_limits<float>::infinity();
        const float kNan = std::numeric_limits<float>::quiet_NaN();
        const std::vector<float> depths_h = {
            10.0001f, // 0 (100 um separation vs 10.0 at 10m -> resolved cleanly by 20 mantissa bits)
            kNan,     // 1 -> tail (0x00ffffff)
            0.05f,    // 2
            10.0f,    // 3
            500.0f,   // 4
            1.0f,     // 5 culled -> tail
            0.01f,    // 6 below near -> clamped to 0
            kInf,     // 7 -> tail
            2.5f,     // 8
            1500.0f,  // 9 above far -> clamped to <= 0x00fffffe (strictly before tail)
            -1.0f,    // 10 negative -> tail
            1.00001f, // 11 (10 um separation vs 1.00002)
            1.00002f, // 12
        };
        const uint32_t n = static_cast<uint32_t>(depths_h.size());
        std::vector<int32_t> radii_h(n * 2u, 4);
        radii_h[5u * 2u + 0u] = 0;
        radii_h[5u * 2u + 1u] = 0;

        const Tensor d_depths = Tensor::from_vector(depths_h, {n}, Device::CUDA);
        const Tensor d_radii = Tensor::from_vector(radii_h, {n, 2}, Device::CUDA);
        Tensor d_k0 = Tensor::empty({n}, Device::CUDA, DataType::Int32);
        Tensor d_k1 = Tensor::empty({n}, Device::CUDA, DataType::Int32);
        Tensor d_v0 = Tensor::empty({n}, Device::CUDA, DataType::Int32);
        Tensor d_v1 = Tensor::empty({n}, Device::CUDA, DataType::Int32);
        const size_t ws_bytes = gsplat_lfs::query_depth_sort_workspace_bytes_u24(n, nullptr);
        Tensor d_ws = Tensor::empty({std::max<size_t>(ws_bytes, 1u)}, Device::CUDA, DataType::UInt8);

        const int32_t* const sorted_ptr = gsplat_lfs::sort_by_depth_u24(
            d_depths.ptr<float>(), n,
            reinterpret_cast<uint32_t*>(d_k0.data_ptr()),
            reinterpret_cast<uint32_t*>(d_k1.data_ptr()),
            d_v0.ptr<int32_t>(), d_v1.ptr<int32_t>(),
            min_b, max_b, shift, nullptr, d_radii.ptr<int32_t>(),
            d_ws.data_ptr(), ws_bytes);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<int32_t> ord(n);
        ASSERT_EQ(cudaMemcpy(ord.data(), sorted_ptr, n * sizeof(int32_t), cudaMemcpyDeviceToHost), cudaSuccess);

        auto pos_of = [&](const int32_t idx) -> size_t {
            const auto it = std::find(ord.begin(), ord.end(), idx);
            EXPECT_NE(it, ord.end());
            return static_cast<size_t>(it - ord.begin());
        };

        EXPECT_LT(pos_of(2), pos_of(11));  // 0.05 < 1.00001
        EXPECT_LT(pos_of(6), pos_of(11));  // 0.01 (clamped to near) < 1.00001
        EXPECT_LT(pos_of(11), pos_of(12)); // 1.00001 < 1.00002 (10 um at 1m)
        EXPECT_LT(pos_of(12), pos_of(8));  // 1.00002 < 2.5
        EXPECT_LT(pos_of(8), pos_of(3));   // 2.5 < 10.0
        EXPECT_LT(pos_of(3), pos_of(0));   // 10.0 < 10.0001 (100 um at 10m)
        EXPECT_LT(pos_of(0), pos_of(4));   // 10.0001 < 500.0
        EXPECT_LT(pos_of(4), pos_of(9));   // 500.0 < 1500.0 (clamped to far)
        // Culled (5), NaN (1), +Inf (7), and negative (10) must sit in the last 4 slots.
        EXPECT_GE(pos_of(1), n - 4u);
        EXPECT_GE(pos_of(5), n - 4u);
        EXPECT_GE(pos_of(7), n - 4u);
        EXPECT_GE(pos_of(10), n - 4u);
        EXPECT_LT(pos_of(9), n - 4u);

        // 3) Multi-block 3-pass Onesweep path (n = 65536): verify monotonic order, tail placement,
        //    and zero-copy direct landing into d_v0 (values).
        uint32_t mb_min = 0, mb_max = 0, mb_shift = 0;
        ASSERT_TRUE(gsplat_lfs::compute_depth_u24_key_params(0.01f, 10000.0f, mb_min, mb_max, mb_shift));
        constexpr uint32_t kBigN = 65536u;
        std::vector<float> big_depths(kBigN);
        std::vector<int32_t> big_radii(kBigN * 2u, 4);
        uint32_t expected_tail = 0u;
        for (uint32_t i = 0; i < kBigN; ++i) {
            if (i % 1024u == 0u) {
                big_depths[i] = kNan;
                ++expected_tail;
            } else if (i % 1024u == 1u) {
                big_depths[i] = kInf;
                ++expected_tail;
            } else if (i % 1024u == 2u) {
                big_depths[i] = -2.0f;
                ++expected_tail;
            } else if (i % 1024u == 3u) {
                big_depths[i] = 5.0f;
                big_radii[i * 2u + 0u] = 0;
                big_radii[i * 2u + 1u] = 0;
                ++expected_tail;
            } else {
                const uint32_t h = (i * 2654435761u) ^ (i >> 7);
                const float frac = static_cast<float>(h & 0xffffffu) / static_cast<float>(0x1000000u);
                big_depths[i] = 0.005f * std::pow(4.0e6f, frac); // spans below near to above far
            }
        }
        const Tensor db_d = Tensor::from_vector(big_depths, {kBigN}, Device::CUDA);
        const Tensor db_r = Tensor::from_vector(big_radii, {kBigN, 2}, Device::CUDA);
        Tensor db_k0 = Tensor::empty({kBigN}, Device::CUDA, DataType::Int32);
        Tensor db_k1 = Tensor::empty({kBigN}, Device::CUDA, DataType::Int32);
        Tensor db_v0 = Tensor::empty({kBigN}, Device::CUDA, DataType::Int32);
        Tensor db_v1 = Tensor::empty({kBigN}, Device::CUDA, DataType::Int32);
        const size_t big_ws = gsplat_lfs::query_depth_sort_workspace_bytes_u24(kBigN, nullptr);
        Tensor db_ws = Tensor::empty({std::max<size_t>(big_ws, 1u)}, Device::CUDA, DataType::UInt8);

        const int32_t* const big_sorted_ptr = gsplat_lfs::sort_by_depth_u24(
            db_d.ptr<float>(), kBigN,
            reinterpret_cast<uint32_t*>(db_k0.data_ptr()),
            reinterpret_cast<uint32_t*>(db_k1.data_ptr()),
            db_v0.ptr<int32_t>(), db_v1.ptr<int32_t>(),
            mb_min, mb_max, mb_shift, nullptr, db_r.ptr<int32_t>(),
            db_ws.data_ptr(), big_ws);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        // 3-pass Onesweep flips 3 times from values_alt -> values, landing directly in db_v0.
        EXPECT_EQ(big_sorted_ptr, db_v0.ptr<int32_t>());

        std::vector<int32_t> big_ord(kBigN);
        ASSERT_EQ(cudaMemcpy(big_ord.data(), big_sorted_ptr, kBigN * sizeof(int32_t), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        auto make_u24_key = [&](const int32_t idx) -> uint32_t {
            if (big_radii[static_cast<size_t>(idx) * 2u] <= 0) {
                return 0x00ffffffu;
            }
            const float d = big_depths[static_cast<size_t>(idx)];
            if (!std::isfinite(d) || d <= 0.0f) {
                return 0x00ffffffu;
            }
            uint32_t bits = 0u;
            std::memcpy(&bits, &d, sizeof(uint32_t));
            const uint32_t clamped =
                (bits <= mb_min) ? 0u : ((bits >= mb_max) ? (mb_max - mb_min) : (bits - mb_min));
            return std::min<uint32_t>(0x00fffffeu, clamped >> mb_shift);
        };
        uint32_t prev_key = 0u;
        for (uint32_t i = 0; i < kBigN; ++i) {
            const uint32_t key = make_u24_key(big_ord[i]);
            EXPECT_GE(key, prev_key) << "non-monotonic key at position " << i;
            if (i < kBigN - expected_tail) {
                EXPECT_LT(key, 0x00ffffffu) << "tail sentinel leaked before end at " << i;
            } else {
                EXPECT_EQ(key, 0x00ffffffu) << "valid element pushed into tail at " << i;
            }
            prev_key = key;
        }
    }

    TEST(Phase2PerfTest, TaskB1LossFusionParity) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;
        using namespace geosun::splat::training::kernels;

        // 1) B1.1: Fused photometric mask + ROI + structure weight vs unfused two-pass reference.
        {
            constexpr int kH = 32;
            constexpr int kW = 48;
            constexpr size_t kN = static_cast<size_t>(kH) * kW;
            std::vector<uint8_t> mask_u8_h(kN);
            std::vector<float> mask_f32_h(kN);
            std::vector<float> roi_h(kN);
            std::vector<uint8_t> struct_u8_h(kN);
            std::vector<float> struct_f32_h(kN);
            constexpr uint8_t kBands[4] = {0, 128, 192, 255};
            for (size_t i = 0; i < kN; ++i) {
                mask_u8_h[i] = kBands[i % 4];
                mask_f32_h[i] = static_cast<float>(mask_u8_h[i]) / 255.0f;
                roi_h[i] = (i % 5 == 0) ? 0.05f : 1.0f;
                struct_u8_h[i] = static_cast<uint8_t>((i * 17) % 256);
                struct_f32_h[i] = static_cast<float>((i * 13) % 500) * 0.01f; // includes values > 4.0 cap
            }
            Tensor mask_u8 = Tensor::empty({kH, kW}, Device::CUDA, DataType::UInt8);
            ASSERT_EQ(cudaMemcpy(mask_u8.ptr<uint8_t>(), mask_u8_h.data(), kN, cudaMemcpyHostToDevice), cudaSuccess);
            const Tensor mask_f32 = Tensor::from_vector(mask_f32_h, {kH, kW}, Device::CUDA);
            const Tensor roi = Tensor::from_vector(roi_h, {kH, kW}, Device::CUDA);
            Tensor struct_u8 = Tensor::empty({kH, kW}, Device::CUDA, DataType::UInt8);
            ASSERT_EQ(cudaMemcpy(struct_u8.ptr<uint8_t>(), struct_u8_h.data(), kN, cudaMemcpyHostToDevice), cudaSuccess);
            const Tensor struct_f32 = Tensor::from_vector(struct_f32_h, {kH, kW}, Device::CUDA);

            for (const bool seg_mode : {true, false}) {
                for (const bool use_u8_mask : {true, false}) {
                    for (const bool use_u8_struct : {true, false}) {
                        const Tensor& m = use_u8_mask ? mask_u8 : mask_f32;
                        const Tensor& s = use_u8_struct ? struct_u8 : struct_f32;
                        losses::MaskPreprocessWorkspace ws_ref, ws_fused;
                        const Tensor base_ref = losses::fuse_photometric_mask_weight(ws_ref, m, roi, seg_mode, true);
                        Tensor struct_ref;
                        structure_photometric_weight(s, base_ref, struct_ref, 0.5f, false);

                        Tensor struct_fused;
                        const Tensor base_fused = losses::fuse_photometric_mask_and_structure_weight(
                            ws_fused, m, roi, s, struct_fused, seg_mode, 0.5f);
                        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

                        const auto br = base_ref.cpu().to_vector();
                        const auto bf = base_fused.cpu().to_vector();
                        const auto sr = struct_ref.cpu().to_vector();
                        const auto sf = struct_fused.cpu().to_vector();
                        for (size_t i = 0; i < kN; ++i) {
                            EXPECT_NEAR(bf[i], br[i], 1e-6f);
                            EXPECT_NEAR(sf[i], sr[i], 1e-6f);
                        }
                    }
                }
            }
        }

        // 2) B1.2: Direct grad_alpha accumulation in normal_loss + overwrite flags in depth_distortion_loss
        //    + null grad_alpha in metric_depth_loss.
        {
            constexpr int kW = 16;
            constexpr int kH = 16;
            constexpr size_t kN = static_cast<size_t>(kW) * kH;
            std::vector<float> n_h(3 * kN, 0.0f);
            std::vector<float> t_h(3 * kN, 0.0f);
            std::vector<float> a_h(kN, 0.9f);
            std::vector<float> init_ga(kN, 0.123f);
            for (size_t i = 0; i < kN; ++i) {
                n_h[0 * kN + i] = 0.2f;
                n_h[2 * kN + i] = -0.85f;
                t_h[2 * kN + i] = -1.0f;
                if (i < 16) {
                    a_h[i] = 0.0f; // inactive pixels must preserve init_ga under accumulate_grad_alpha=true
                }
            }
            const Tensor rn = Tensor::from_vector(n_h, {3, kH, kW}, Device::CUDA);
            const Tensor tn = Tensor::from_vector(t_h, {3, kH, kW}, Device::CUDA);
            const Tensor alpha = Tensor::from_vector(a_h, {kH, kW}, Device::CUDA);
            Tensor gn_ref = Tensor::empty({3, kH, kW}, Device::CUDA);
            Tensor gn_acc = Tensor::empty({3, kH, kW}, Device::CUDA);
            Tensor ga_ref = Tensor::empty({kH, kW}, Device::CUDA);
            Tensor ga_acc = Tensor::from_vector(init_ga, {kH, kW}, Device::CUDA);
            Tensor loss_ref = Tensor::zeros({1}, Device::CUDA);
            Tensor loss_acc = Tensor::zeros({1}, Device::CUDA);
            Tensor parts = Tensor::empty({normal_loss_partial_count(kN)}, Device::CUDA);

            launch_normal_loss(rn.ptr<float>(), alpha.ptr<float>(), tn.ptr<float>(),
                               gn_ref.ptr<float>(), loss_ref.ptr<float>(), parts.ptr<float>(),
                               kW, kH, 0.05f, nullptr, nullptr, nullptr, nullptr, nullptr, false,
                               nullptr, ga_ref.ptr<float>(), false);
            ga_ref.add_(Tensor::from_vector(init_ga, {kH, kW}, Device::CUDA));

            launch_normal_loss(rn.ptr<float>(), alpha.ptr<float>(), tn.ptr<float>(),
                               gn_acc.ptr<float>(), loss_acc.ptr<float>(), parts.ptr<float>(),
                               kW, kH, 0.05f, nullptr, nullptr, nullptr, nullptr, nullptr, false,
                               nullptr, ga_acc.ptr<float>(), true);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            const auto ga_r = ga_ref.cpu().to_vector();
            const auto ga_a = ga_acc.cpu().to_vector();
            for (size_t i = 0; i < kN; ++i) {
                EXPECT_NEAR(ga_a[i], ga_r[i], 1e-6f) << "normal accum grad_alpha pixel " << i;
            }
            EXPECT_FLOAT_EQ(ga_a[0], 0.123f);

            // depth_distortion_loss overwrite flags on dirty buffers vs zeroed buffers.
            std::vector<float> s1_h(kN, 2.7f);
            std::vector<float> s2_h(kN, 9.5f);
            std::vector<float> med_h(kN, 2.5f);
            for (size_t i = 0; i < 32; ++i) {
                a_h[i] = 0.1f; // early-exit low-alpha pixels
            }
            const Tensor s1 = Tensor::from_vector(s1_h, {kH, kW}, Device::CUDA);
            const Tensor s2 = Tensor::from_vector(s2_h, {kH, kW}, Device::CUDA);
            const Tensor a_d = Tensor::from_vector(a_h, {kH, kW}, Device::CUDA);
            const Tensor med = Tensor::from_vector(med_h, {kH, kW}, Device::CUDA);

            Tensor gs1_ref = Tensor::zeros({kH, kW}, Device::CUDA);
            Tensor gs2_ref = Tensor::empty({kH, kW}, Device::CUDA);
            Tensor gda_ref = Tensor::zeros({kH, kW}, Device::CUDA);
            Tensor gmed_ref = Tensor::zeros({kH, kW}, Device::CUDA);
            launch_depth_distortion_loss(
                s1.ptr<float>(), s2.ptr<float>(), a_d.ptr<float>(),
                gs1_ref.ptr<float>(), gs2_ref.ptr<float>(), gda_ref.ptr<float>(),
                kW, kH, 0.06f, nullptr, nullptr, med.ptr<float>(), gmed_ref.ptr<float>(), 0.015f);

            Tensor gs1_ov = Tensor::full({kH, kW}, 77.0f, Device::CUDA);
            Tensor gs2_ov = Tensor::full({kH, kW}, 77.0f, Device::CUDA);
            Tensor gda_ov = Tensor::full({kH, kW}, 77.0f, Device::CUDA);
            Tensor gmed_ov = Tensor::full({kH, kW}, 77.0f, Device::CUDA);
            launch_depth_distortion_loss(
                s1.ptr<float>(), s2.ptr<float>(), a_d.ptr<float>(),
                gs1_ov.ptr<float>(), gs2_ov.ptr<float>(), gda_ov.ptr<float>(),
                kW, kH, 0.06f, nullptr, nullptr, med.ptr<float>(), gmed_ov.ptr<float>(), 0.015f,
                nullptr, 0.0f, 0.0f, nullptr, nullptr, nullptr, true,
                /*overwrite_s1=*/true, /*overwrite_alpha=*/true, /*overwrite_median=*/true);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            const auto s1_r = gs1_ref.cpu().to_vector();
            const auto s1_o = gs1_ov.cpu().to_vector();
            const auto a_r = gda_ref.cpu().to_vector();
            const auto a_o = gda_ov.cpu().to_vector();
            const auto m_r = gmed_ref.cpu().to_vector();
            const auto m_o = gmed_ov.cpu().to_vector();
            for (size_t i = 0; i < kN; ++i) {
                EXPECT_FLOAT_EQ(s1_o[i], s1_r[i]);
                EXPECT_FLOAT_EQ(a_o[i], a_r[i]);
                EXPECT_FLOAT_EQ(m_o[i], m_r[i]);
            }
            EXPECT_FLOAT_EQ(s1_o[0], 0.0f);
            EXPECT_FLOAT_EQ(a_o[0], 0.0f);
            EXPECT_FLOAT_EQ(m_o[0], 0.0f);

            // metric_depth_loss with grad_alpha == nullptr matches non-null grad_depth & loss.
            DepthAnchor anchor{};
            anchor.valid = true;
            anchor.metric_exact = true;
            anchor.scale = 10.0f;
            anchor.shift = 0.0f;
            const Tensor tgt_d = Tensor::full({kH, kW}, 0.35f, Device::CUDA);
            Tensor gd_a = Tensor::empty({kH, kW}, Device::CUDA);
            Tensor gd_b = Tensor::empty({kH, kW}, Device::CUDA);
            Tensor gda_tmp = Tensor::empty({kH, kW}, Device::CUDA);
            Tensor dl_a = Tensor::zeros({1}, Device::CUDA);
            Tensor dl_b = Tensor::zeros({1}, Device::CUDA);
            Tensor dparts = Tensor::empty({depth_loss_partial_count(kN)}, Device::CUDA);
            launch_metric_depth_loss(s1.ptr<float>(), alpha.ptr<float>(), nullptr, tgt_d.ptr<float>(),
                                     gd_a.ptr<float>(), gda_tmp.ptr<float>(), nullptr,
                                     dl_a.ptr<float>(), dparts.ptr<float>(), kW, kH,
                                     0.2f, 0.0f, 0.08f, 0.0f, &anchor);
            launch_metric_depth_loss(s1.ptr<float>(), alpha.ptr<float>(), nullptr, tgt_d.ptr<float>(),
                                     gd_b.ptr<float>(), nullptr, nullptr,
                                     dl_b.ptr<float>(), dparts.ptr<float>(), kW, kH,
                                     0.2f, 0.0f, 0.08f, 0.0f, &anchor);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            EXPECT_FLOAT_EQ(dl_b.cpu().to_vector()[0], dl_a.cpu().to_vector()[0]);
            const auto gda_v = gd_a.cpu().to_vector();
            const auto gdb_v = gd_b.cpu().to_vector();
            for (size_t i = 0; i < kN; ++i) {
                EXPECT_FLOAT_EQ(gdb_v[i], gda_v[i]);
            }
        }

        // 3) B1.3: Blur-tolerant inline reduction parity (including structure weights > 1.0,
        //    all-zero-mask tiles with denominator_weight, fixed_denominator, and unmasked).
        {
            constexpr int kH = 48;
            constexpr int kW = 64;
            constexpr size_t kPix = static_cast<size_t>(kH) * kW;
            std::vector<float> corr_h(3 * kPix), raw_h(3 * kPix), gt_h(3 * kPix);
            std::vector<float> mask_h(kPix, 0.0f), denom_h(kPix, 0.0f);
            for (int y = 0; y < kH; ++y) {
                for (int x = 0; x < kW; ++x) {
                    const size_t p = static_cast<size_t>(y) * kW + x;
                    // Leave the first 32x16 tile completely masked out (early-exit path test!)
                    // while keeping denom_h non-zero on a pixel to verify early-exit denom sum.
                    const bool in_zero_tile = (y < 16 && x < 32);
                    if (in_zero_tile) {
                        mask_h[p] = 0.0f;
                        denom_h[p] = (x == 0 && y == 0) ? 1.0f : 0.0f;
                    } else {
                        denom_h[p] = ((x + y) % 3 == 0) ? 0.5f : 1.0f;
                        // Structure-boosted mask values > 1.0 test raw unscaled mask weighting!
                        mask_h[p] = denom_h[p] * (1.0f + 0.5f * static_cast<float>((x * 7 + y * 11) % 5));
                    }
                    for (int c = 0; c < 3; ++c) {
                        const float u = static_cast<float>(x) / static_cast<float>(kW);
                        const float v = static_cast<float>(y) / static_cast<float>(kH);
                        gt_h[c * kPix + p] = 0.15f + 0.6f * (0.5f + 0.5f * std::sin(9.0f * u + 7.0f * v + c));
                        corr_h[c * kPix + p] = std::clamp(gt_h[c * kPix + p] + 0.07f * std::cos(13.0f * u - 5.0f * v + c), 0.0f, 1.0f);
                        raw_h[c * kPix + p] = std::clamp(gt_h[c * kPix + p] - 0.04f * std::sin(11.0f * u + 3.0f * v + c), 0.0f, 1.0f);
                    }
                }
            }
            const Tensor corr = Tensor::from_vector(corr_h, {1, 3, kH, kW}, Device::CUDA);
            const Tensor raw = Tensor::from_vector(raw_h, {1, 3, kH, kW}, Device::CUDA);
            const Tensor gt = Tensor::from_vector(gt_h, {1, 3, kH, kW}, Device::CUDA);
            const Tensor mask = Tensor::from_vector(mask_h, {kH, kW}, Device::CUDA);
            const Tensor denom_w = Tensor::from_vector(denom_h, {kH, kW}, Device::CUDA);

            LossWorkspaceArena arena;
            // Masked decoupled with structure weight > 1 + denominator_weight + early-exit zero tile.
            auto res = blur_tolerant_loss(corr, raw, gt, mask, 0.22f, 0.65f, arena, 0.0f, denom_w);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            // Check denominator sum matches exact CPU sum of denom_h * 3 + SSIM_EPSILON.
            double expected_denom = 0.0;
            for (float d : denom_h) expected_denom += static_cast<double>(d);
            expected_denom = expected_denom * 3.0 + static_cast<double>(SSIM_EPSILON);
            const float got_denom = res.mask_sum.cpu().to_vector()[0];
            EXPECT_NEAR(got_denom, static_cast<float>(expected_denom), 1e-3f);

            // Check finite-difference gradient consistency against inline-reduced loss!
            const float loss0 = res.loss.cpu().to_vector()[0];
            ASSERT_TRUE(std::isfinite(loss0));
            ASSERT_GT(loss0, 0.0f);
            const auto gc = res.grad_corrected.cpu().to_vector();
            constexpr float kEps = 2e-3f;
            const size_t probe = 1 * kPix + 24 * kW + 40; // inside active region
            auto corr_p = corr_h;
            auto corr_m = corr_h;
            corr_p[probe] += kEps;
            corr_m[probe] -= kEps;
            auto rp = blur_tolerant_loss(Tensor::from_vector(corr_p, {1, 3, kH, kW}, Device::CUDA),
                                         raw, gt, mask, 0.22f, 0.65f, arena, 0.0f, denom_w);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const float loss_p = rp.loss.cpu().to_vector()[0];
            auto rm = blur_tolerant_loss(Tensor::from_vector(corr_m, {1, 3, kH, kW}, Device::CUDA),
                                         raw, gt, mask, 0.22f, 0.65f, arena, 0.0f, denom_w);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const float loss_m = rm.loss.cpu().to_vector()[0];
            const float fd = (loss_p - loss_m) / (2.0f * kEps);
            EXPECT_NEAR(gc[probe], fd, std::max(1e-5f, 2e-2f * std::fabs(fd)));

            // Unmasked path finite-difference check as well.
            auto res_u = blur_tolerant_loss(corr, Tensor{}, gt, Tensor{}, 0.22f, 0.65f, arena);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto gc_u = res_u.grad_corrected.cpu().to_vector();
            auto rpu = blur_tolerant_loss(Tensor::from_vector(corr_p, {1, 3, kH, kW}, Device::CUDA),
                                          Tensor{}, gt, Tensor{}, 0.22f, 0.65f, arena);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const float loss_pu = rpu.loss.cpu().to_vector()[0];
            auto rmu = blur_tolerant_loss(Tensor::from_vector(corr_m, {1, 3, kH, kW}, Device::CUDA),
                                          Tensor{}, gt, Tensor{}, 0.22f, 0.65f, arena);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const float loss_mu = rmu.loss.cpu().to_vector()[0];
            const float fd_u = (loss_pu - loss_mu) / (2.0f * kEps);
            EXPECT_NEAR(gc_u[probe], fd_u, std::max(1e-5f, 2e-2f * std::fabs(fd_u)));

            // UInt8 GT + UInt8 mask + SameInput=true + fixed_denominator > 0.0f exact parity against Float32.
            std::vector<uint8_t> gt_u8_h(3 * kPix), mask_u8_h(kPix);
            std::vector<float> gt_q_h(3 * kPix), mask_q_h(kPix);
            for (size_t i = 0; i < 3 * kPix; ++i) {
                gt_u8_h[i] = static_cast<uint8_t>(std::clamp(std::lround(gt_h[i] * 255.0f), 0L, 255L));
                gt_q_h[i] = static_cast<float>(gt_u8_h[i]) * (1.0f / 255.0f);
            }
            for (size_t i = 0; i < kPix; ++i) {
                mask_u8_h[i] = (mask_h[i] > 0.0f) ? uint8_t{255} : uint8_t{0};
                mask_q_h[i] = (mask_u8_h[i] > 0u) ? 1.0f : 0.0f;
            }
            Tensor gt_u8 = Tensor::empty({1, 3, kH, kW}, Device::CUDA, DataType::UInt8);
            ASSERT_EQ(cudaMemcpy(gt_u8.ptr<uint8_t>(), gt_u8_h.data(), gt_u8_h.size(), cudaMemcpyHostToDevice), cudaSuccess);
            Tensor mask_u8 = Tensor::empty({kH, kW}, Device::CUDA, DataType::UInt8);
            ASSERT_EQ(cudaMemcpy(mask_u8.ptr<uint8_t>(), mask_u8_h.data(), mask_u8_h.size(), cudaMemcpyHostToDevice), cudaSuccess);
            const Tensor gt_q = Tensor::from_vector(gt_q_h, {1, 3, kH, kW}, Device::CUDA);
            const Tensor mask_q = Tensor::from_vector(mask_q_h, {kH, kW}, Device::CUDA);
            constexpr float kFixedDenom = 1234.5f;

            auto res_u8 = blur_tolerant_loss(corr, Tensor{}, gt_u8, mask_u8, 0.22f, 0.65f, arena, kFixedDenom);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const float loss_u8 = res_u8.loss.cpu().to_vector()[0];
            const auto gc_u8 = res_u8.grad_corrected.cpu().to_vector();

            auto res_f32 = blur_tolerant_loss(corr, Tensor{}, gt_q, mask_q, 0.22f, 0.65f, arena, kFixedDenom);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const float loss_f32 = res_f32.loss.cpu().to_vector()[0];
            const auto gc_f32 = res_f32.grad_corrected.cpu().to_vector();

            EXPECT_NEAR(loss_u8, loss_f32, 1e-6f);
            ASSERT_EQ(gc_u8.size(), gc_f32.size());
            for (size_t i = 0; i < gc_u8.size(); ++i) {
                EXPECT_NEAR(gc_u8[i], gc_f32[i], 1e-6f);
            }
        }

        // 4) B1.4: Normal-loss direct grad_alpha + gsplat_rasterize_backward(couple_normal_alpha=true)
        //    must cancel opacity gradient on a single-layer surface (regression guard for Critical #1).
        {
            constexpr int kW = 32;
            constexpr int kH = 32;
            constexpr size_t kPix = static_cast<size_t>(kW) * kH;
            auto make_single_splat = []() {
                SplatData s(0,
                            Tensor::from_vector({0.0f, 0.0f, 3.0f}, {1, 3}, Device::CUDA),
                            Tensor::from_vector({0.0f, 0.0f, 0.0f}, {1, 1, 3}, Device::CUDA),
                            Tensor::empty({1, 0, 3}, Device::CUDA),
                            Tensor::from_vector({-0.7f, -0.7f, -3.5f}, {1, 3}, Device::CUDA),
                            Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA),
                            Tensor::from_vector({0.2f}, {1, 1}, Device::CUDA),
                            1.0f);
                return s;
            };
            Camera cam(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
                       32.0f, 32.0f, 16.0f, 16.0f,
                       Tensor{}, Tensor{}, geosun::splat::core::CameraModelType::PINHOLE,
                       "norm_cancel.png", {}, {}, kW, kH, 0, 0);
            Tensor bg = Tensor::zeros({3}, Device::CUDA);
            // Tilted target normal so grad_normal != 0 and -(g_n . n_bar) != 0!
            std::vector<float> tn_h(3 * kPix, 0.0f);
            for (size_t i = 0; i < kPix; ++i) {
                tn_h[0 * kPix + i] = 0.6f;
                tn_h[2 * kPix + i] = -0.8f;
            }
            const Tensor target_n = Tensor::from_vector(tn_h, {3, kH, kW}, Device::CUDA);

            auto eval_opac_grad = [&](const bool couple_normal_alpha) -> float {
                SplatData s = make_single_splat();
                AdamConfig cfg{};
                cfg.lr = 1e-3f;
                AdamOptimizer opt(s, cfg);
                opt.allocate_gradients();
                opt.zero_grad(0);
                auto fwd = gsplat_rasterize_forward(cam, s, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, false);
                EXPECT_TRUE(fwd.has_value());
                const Tensor rn = fwd->first.normal.contiguous();
                const Tensor ra = fwd->first.alpha.squeeze(0).contiguous();
                Tensor gn = Tensor::empty({3, kH, kW}, Device::CUDA);
                Tensor ga = Tensor::zeros({kH, kW}, Device::CUDA);
                Tensor nl = Tensor::zeros({1}, Device::CUDA);
                Tensor parts = Tensor::empty({normal_loss_partial_count(kPix)}, Device::CUDA);
                launch_normal_loss(rn.ptr<float>(), ra.ptr<float>(), target_n.ptr<float>(),
                                   gn.ptr<float>(), nl.ptr<float>(), parts.ptr<float>(),
                                   kW, kH, 0.5f, nullptr, nullptr, nullptr, nullptr, nullptr, false,
                                   nullptr, ga.ptr<float>(), /*accumulate_grad_alpha=*/true);
                const Tensor zero_img = Tensor::zeros({3, kH, kW}, Device::CUDA);
                const Tensor zero_hw = Tensor::zeros({kH, kW}, Device::CUDA);
                gsplat_rasterize_backward(
                    fwd->second, zero_img, ga, s, opt, {}, {}, {},
                    zero_hw, gn, 0.f, {}, {}, zero_hw, -1,
                    Tensor{}, zero_hw, zero_hw, Tensor{}, /*value_only_geometry_grad=*/true,
                    nullptr, nullptr, Tensor{}, couple_normal_alpha);
                EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                return opt.get_grad(ParamType::Opacity).cpu().to_vector()[0];
            };

            const float opac_grad_coupled = eval_opac_grad(true);
            const float opac_grad_uncoupled = eval_opac_grad(false);
            EXPECT_NEAR(opac_grad_coupled, 0.0f, 1e-5f)
                << "Quotient-rule normal alpha gradient must cancel on a single-layer surface";
            EXPECT_GT(std::fabs(opac_grad_uncoupled), 1e-3f)
                << "Uncoupled normal alpha gradient must be non-zero (confirms test sensitivity)";
        }
    }

    TEST(Phase2PerfTest, TaskB2ColorsCompactStrideParity) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        // 1) Stride mapping invariants.
        EXPECT_EQ(gsplat_lfs::splat_color_stride_for_channels(1u), 1u);
        EXPECT_EQ(gsplat_lfs::splat_color_stride_for_channels(3u), 3u);
        EXPECT_EQ(gsplat_lfs::splat_color_stride_for_channels(4u), 3u);
        EXPECT_EQ(gsplat_lfs::splat_color_stride_for_channels(8u), 6u);

        constexpr int kW = 64;
        constexpr int kH = 48;
        constexpr uint32_t kN = 45; // odd count exercises odd vid 8-byte alignment for stride-6 colors

        std::vector<float> h_means(kN * 3), h_sh0(kN * 3), h_scales(kN * 3), h_quats(kN * 4), h_opac(kN);
        for (uint32_t i = 0; i < kN; ++i) {
            const float fi = static_cast<float>(i);
            h_means[i * 3 + 0] = -0.9f + 1.8f * static_cast<float>(i % 9) / 8.0f;
            h_means[i * 3 + 1] = -0.6f + 1.2f * static_cast<float>(i / 9) / 4.0f;
            h_means[i * 3 + 2] = 2.5f + 0.12f * fi;
            h_sh0[i * 3 + 0] = -0.4f + 0.8f * static_cast<float>((i * 7) % 13) / 12.0f;
            h_sh0[i * 3 + 1] = -0.3f + 0.7f * static_cast<float>((i * 11) % 13) / 12.0f;
            h_sh0[i * 3 + 2] = -0.5f + 0.9f * static_cast<float>((i * 5) % 13) / 12.0f;
            h_scales[i * 3 + 0] = -1.7f + 0.05f * static_cast<float>(i % 4);
            h_scales[i * 3 + 1] = -1.6f + 0.05f * static_cast<float>((i + 1) % 4);
            h_scales[i * 3 + 2] = -2.8f - 0.04f * static_cast<float>(i % 3);
            const float ang = 0.21f * fi;
            h_quats[i * 4 + 0] = std::cos(0.5f * ang);
            h_quats[i * 4 + 1] = 0.5f * std::sin(0.5f * ang);
            h_quats[i * 4 + 2] = -0.6f * std::sin(0.5f * ang);
            h_quats[i * 4 + 3] = 0.6245f * std::sin(0.5f * ang);
            h_opac[i] = -0.4f + 0.15f * static_cast<float>(i % 7);
        }

        auto make_splats = [&]() {
            SplatData s(
                0,
                Tensor::from_vector(h_means, {kN, 3}, Device::CUDA),
                Tensor::from_vector(h_sh0, {kN, 1, 3}, Device::CUDA),
                Tensor::empty({kN, 0, 3}, Device::CUDA),
                Tensor::from_vector(h_scales, {kN, 3}, Device::CUDA),
                Tensor::from_vector(h_quats, {kN, 4}, Device::CUDA),
                Tensor::from_vector(h_opac, {kN, 1}, Device::CUDA),
                1.0f);
            s.init_spherical_beta(2, 0.0f);
            std::vector<float> sb_h(kN * 12);
            for (uint32_t i = 0; i < kN; ++i) {
                for (int l = 0; l < 2; ++l) {
                    const size_t o = (static_cast<size_t>(i) * 2 + l) * 6;
                    sb_h[o + 0] = -0.5f + 0.1f * static_cast<float>((i + l) % 5);
                    sb_h[o + 1] = -0.4f + 0.1f * static_cast<float>((i * 2 + l) % 5);
                    sb_h[o + 2] = -0.6f + 0.1f * static_cast<float>((i * 3 + l) % 5);
                    sb_h[o + 3] = 0.7f + 0.15f * static_cast<float>(l);
                    sb_h[o + 4] = 0.3f * static_cast<float>(i % 7);
                    sb_h[o + 5] = 0.2f * static_cast<float>(l);
                }
            }
            s.sb_params().copy_from(Tensor::from_vector(sb_h, {kN, 12}, Device::CUDA).to(DataType::Float16));
            return s;
        };

        Camera cam(
            Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
            48.0f, 48.0f, 32.0f, 24.0f, Tensor{}, Tensor{},
            geosun::splat::core::CameraModelType::PINHOLE, "b2_compact.png", {}, {}, kW, kH, 0, 0);
        Tensor bg = Tensor::from_vector({0.1f, 0.2f, 0.3f}, {3}, Device::CUDA);

        // 2) End-to-end RGB_D_N (channels=8 -> colors stride 6) forward + backward parity:
        //    AoS fused SH0+SB (v_colors_rgb_only -> v_colors stride 3) vs unfused non-AoS fallback (v_colors stride 6).
        {
            std::vector<float> g_img_h(3 * kH * kW), g_alp_h(kH * kW), g_dep_h(kH * kW), g_nrm_h(3 * kH * kW), g_d2_h(kH * kW);
            for (int p = 0; p < kH * kW; ++p) {
                const float fp = static_cast<float>(p);
                g_alp_h[p] = 0.05f * std::sin(fp * 0.13f);
                g_dep_h[p] = 0.04f * std::cos(fp * 0.17f);
                g_d2_h[p] = 0.01f * std::sin(fp * 0.11f);
                for (int c = 0; c < 3; ++c) {
                    g_img_h[c * kH * kW + p] = 0.08f * std::sin(fp * 0.09f + static_cast<float>(c));
                    g_nrm_h[c * kH * kW + p] = 0.06f * std::cos(fp * 0.07f + static_cast<float>(c));
                }
            }
            const Tensor g_img = Tensor::from_vector(g_img_h, {3, kH, kW}, Device::CUDA);
            const Tensor g_alp = Tensor::from_vector(g_alp_h, {kH, kW}, Device::CUDA);
            const Tensor g_dep = Tensor::from_vector(g_dep_h, {1, kH, kW}, Device::CUDA);
            const Tensor g_nrm = Tensor::from_vector(g_nrm_h, {3, kH, kW}, Device::CUDA);
            const Tensor g_d2 = Tensor::from_vector(g_d2_h, {1, kH, kW}, Device::CUDA);
            const Tensor zero_fs = Tensor::zeros({kH, kW}, Device::CUDA);

            // Reference: unfused backward with value_only_geometry_grad=false (forces per-pixel fallback + stride-6 v_colors).
            SplatData s_ref = make_splats();
            AdamConfig cfg{};
            cfg.lr = 1e-3f;
            AdamOptimizer opt_ref(s_ref, cfg);
            opt_ref.allocate_gradients();
            opt_ref.zero_grad(0);
            opt_ref.set_sb_constraints(0, 0.0f);
            auto fwd_ref = gsplat_rasterize_forward(cam, s_ref, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, false);
            ASSERT_TRUE(fwd_ref.has_value()) << fwd_ref.error();
            bool ref_fused = true;
            gsplat_lfs::FusedScatterPostBwd probe_ref{};
            probe_ref.mrnf_fold = true;
            gsplat_rasterize_backward(
                fwd_ref->second, g_img, g_alp, s_ref, opt_ref, {}, {}, {},
                g_dep, g_nrm, 0.f, {}, {}, g_d2, -1,
                Tensor{}, zero_fs, zero_fs, Tensor{}, /*value_only_geometry_grad=*/false,
                &probe_ref, &ref_fused, Tensor{}, /*couple_normal_alpha=*/true);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            EXPECT_FALSE(ref_fused);
            opt_ref.step(1);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            // Fused AoS + fused SH0 + fused SB (v_colors_rgb_only -> stride-3 v_colors) + couple_normal_alpha=true
            // (exercises colors stride-6 normal loads inside bwd_micro_kernel + fused geometry_features_bwd in AoS scatter).
            SplatData s_fus = make_splats();
            AdamOptimizer opt_fus(s_fus, cfg);
            opt_fus.allocate_gradients();
            opt_fus.zero_grad(0);
            opt_fus.set_sb_constraints(0, 0.0f);
            opt_fus.set_gut_sh0_fusion(true, 0.0f, 1.0f, nullptr);
            auto fwd_fus = gsplat_rasterize_forward(cam, s_fus, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D_N, false);
            ASSERT_TRUE(fwd_fus.has_value()) << fwd_fus.error();
            bool fus_ran = false;
            gsplat_lfs::FusedScatterPostBwd probe_fus{};
            probe_fus.mrnf_fold = true;
            gsplat_rasterize_backward(
                fwd_fus->second, g_img, g_alp, s_fus, opt_fus, {}, {}, {},
                g_dep, g_nrm, 0.f, {}, {}, g_d2, /*fuse_shN_iteration=*/1,
                Tensor{}, zero_fs, zero_fs, Tensor{}, /*value_only_geometry_grad=*/true,
                &probe_fus, &fus_ran, Tensor{}, /*couple_normal_alpha=*/true);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            EXPECT_TRUE(fus_ran);
            opt_fus.step(1);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            // Forward renders must be bit-close across RGB, Depth, Normal, DepthSq!
            const auto r_img0 = fwd_ref->first.image.cpu().to_vector();
            const auto r_img1 = fwd_fus->first.image.cpu().to_vector();
            const auto r_nrm0 = fwd_ref->first.normal.cpu().to_vector();
            const auto r_nrm1 = fwd_fus->first.normal.cpu().to_vector();
            const auto r_dep0 = fwd_ref->first.depth.cpu().to_vector();
            const auto r_dep1 = fwd_fus->first.depth.cpu().to_vector();
            for (size_t i = 0; i < r_img0.size(); ++i) EXPECT_NEAR(r_img1[i], r_img0[i], 1e-5f);
            for (size_t i = 0; i < r_nrm0.size(); ++i) EXPECT_NEAR(r_nrm1[i], r_nrm0[i], 1e-5f);
            for (size_t i = 0; i < r_dep0.size(); ++i) EXPECT_NEAR(r_dep1[i], r_dep0[i], 1e-5f);

            // Updated parameters after 1 Adam step must match across BOTH paths!
            auto check_param = [](const Tensor& a, const Tensor& b, const char* name, const float tol) {
                const auto va = a.to(DataType::Float32).cpu().contiguous().to_vector();
                const auto vb = b.to(DataType::Float32).cpu().contiguous().to_vector();
                ASSERT_EQ(va.size(), vb.size()) << name;
                for (size_t i = 0; i < va.size(); ++i) {
                    EXPECT_TRUE(std::isfinite(vb[i])) << name << "[" << i << "]";
                    EXPECT_NEAR(vb[i], va[i], tol) << name << "[" << i << "]";
                }
            };
            check_param(s_ref.means(), s_fus.means(), "means", 1e-4f);
            check_param(s_ref.rotation_raw(), s_fus.rotation_raw(), "quats", 1e-4f);
            check_param(s_ref.scaling_raw(), s_fus.scaling_raw(), "scales", 1e-4f);
            check_param(s_ref.opacity_raw(), s_fus.opacity_raw(), "opacities", 1e-4f);
            check_param(s_ref.sh0(), s_fus.sh0(), "sh0", 1e-4f);
            check_param(s_ref.sb_params(), s_fus.sb_params(), "sb_params", 2e-3f);
        }

        // 3) RGB_D (channels=4 -> colors stride 3) forward + PopScores parity against RGB (channels=3).
        {
            SplatData s = make_splats();
            auto fwd_rgb = gsplat_rasterize_forward(cam, s, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB, false);
            ASSERT_TRUE(fwd_rgb.has_value()) << fwd_rgb.error();
            Tensor pop_rgb = Tensor::zeros({kN, sizeof(double)}, Device::CUDA, DataType::UInt8);
            ASSERT_TRUE(gsplat_accumulate_pop_scores(fwd_rgb->second, pop_rgb).has_value());
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            std::vector<double> scores_rgb(kN);
            ASSERT_EQ(cudaMemcpy(scores_rgb.data(), pop_rgb.data_ptr(), kN * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
            GlobalArenaManager::instance().get_arena().end_frame(fwd_rgb->second.frame_id, fwd_rgb->second.stream);

            auto fwd_rgbd = gsplat_rasterize_forward(cam, s, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D, false);
            ASSERT_TRUE(fwd_rgbd.has_value()) << fwd_rgbd.error();
            Tensor pop_rgbd = Tensor::zeros({kN, sizeof(double)}, Device::CUDA, DataType::UInt8);
            ASSERT_TRUE(gsplat_accumulate_pop_scores(fwd_rgbd->second, pop_rgbd).has_value());
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            std::vector<double> scores_rgbd(kN);
            ASSERT_EQ(cudaMemcpy(scores_rgbd.data(), pop_rgbd.data_ptr(), kN * sizeof(double), cudaMemcpyDeviceToHost), cudaSuccess);
            GlobalArenaManager::instance().get_arena().end_frame(fwd_rgbd->second.frame_id, fwd_rgbd->second.stream);

            double max_score = 0.0;
            for (uint32_t i = 0; i < kN; ++i) {
                max_score = std::max(max_score, scores_rgb[i]);
                EXPECT_NEAR(scores_rgbd[i], scores_rgb[i], 1e-6 * std::max(1.0, scores_rgb[i])) << "pop score " << i;
            }
            EXPECT_GT(max_score, 1e-3);
        }

        // 4) RGB_D (channels=4 -> colors/v_colors stride 3) backward parity against RGB (channels=3),
        //    plus D (channels=1) forward+backward end-to-end smoke check.
        {
            std::vector<float> g_img4_h(3 * kH * kW), g_alp4_h(kH * kW), g_dep4_h(kH * kW);
            for (int p = 0; p < kH * kW; ++p) {
                const float fp = static_cast<float>(p);
                g_alp4_h[p] = 0.05f * std::sin(fp * 0.13f);
                g_dep4_h[p] = 0.04f * std::cos(fp * 0.17f);
                for (int c = 0; c < 3; ++c) {
                    g_img4_h[c * kH * kW + p] = 0.08f * std::sin(fp * 0.09f + static_cast<float>(c));
                }
            }
            const Tensor g_img4 = Tensor::from_vector(g_img4_h, {3, kH, kW}, Device::CUDA);
            const Tensor g_alp4 = Tensor::from_vector(g_alp4_h, {kH, kW}, Device::CUDA);
            const Tensor g_dep4 = Tensor::from_vector(g_dep4_h, {kH, kW}, Device::CUDA);
            const Tensor zero_hw = Tensor::zeros({kH, kW}, Device::CUDA);

            SplatData s_rgb = make_splats();
            AdamConfig cfg{};
            cfg.lr = 1e-3f;
            AdamOptimizer opt_rgb(s_rgb, cfg);
            opt_rgb.allocate_gradients();
            opt_rgb.zero_grad(0);
            auto fwd_rgb = gsplat_rasterize_forward(cam, s_rgb, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB, false);
            ASSERT_TRUE(fwd_rgb.has_value()) << fwd_rgb.error();
            gsplat_rasterize_backward(fwd_rgb->second, g_img4, g_alp4, s_rgb, opt_rgb);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            SplatData s_rgbd = make_splats();
            AdamOptimizer opt_rgbd(s_rgbd, cfg);
            opt_rgbd.allocate_gradients();
            opt_rgbd.zero_grad(0);
            auto fwd_rgbd = gsplat_rasterize_forward(cam, s_rgbd, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::RGB_D, false);
            ASSERT_TRUE(fwd_rgbd.has_value()) << fwd_rgbd.error();
            gsplat_rasterize_backward(fwd_rgbd->second, g_img4, g_alp4, s_rgbd, opt_rgbd, {}, {}, {}, zero_hw);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            for (const ParamType pt : {ParamType::Means, ParamType::Rotation, ParamType::Scaling,
                                       ParamType::Opacity, ParamType::Sh0}) {
                const auto a = opt_rgb.get_grad(pt).cpu().to_vector();
                const auto b = opt_rgbd.get_grad(pt).cpu().to_vector();
                ASSERT_EQ(a.size(), b.size());
                for (size_t i = 0; i < a.size(); ++i) {
                    EXPECT_TRUE(std::isfinite(b[i]));
                    EXPECT_NEAR(b[i], a[i], 2e-5f * std::max(1.0f, std::fabs(a[i])));
                }
            }

            // D (channels=1) forward+backward smoke test.
            SplatData s_d = make_splats();
            AdamOptimizer opt_d(s_d, cfg);
            opt_d.allocate_gradients();
            opt_d.zero_grad(0);
            auto fwd_d = gsplat_rasterize_forward(cam, s_d, bg, 0, 0, 0, 0, 1.0f, GsplatRenderMode::D, false);
            ASSERT_TRUE(fwd_d.has_value()) << fwd_d.error();
            gsplat_rasterize_backward(fwd_d->second, Tensor{}, g_alp4, s_d, opt_d, {}, {}, {}, g_dep4);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto gm_d = opt_d.get_grad(ParamType::Means).cpu().to_vector();
            float peak_gm = 0.0f;
            for (float v : gm_d) {
                ASSERT_TRUE(std::isfinite(v));
                peak_gm = std::max(peak_gm, std::fabs(v));
            }
            EXPECT_GT(peak_gm, 1e-4f);
        }
    }

    TEST(Phase2PerfTest, ProjectionUtOpacityEarlyOutBoundaryAndLargeCoordInvariance) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;

        constexpr uint32_t kW = 128;
        constexpr uint32_t kH = 96;

        // 1) Opacity raw-logit early-out boundary check around kMinRawOpacityForAlphaThreshold (-5.55f)
        //    and logit(1/255) = -5.537334f across dense + compact, global + rolling shutter.
        const std::vector<float> test_opacities = {
            std::numeric_limits<float>::quiet_NaN(),
            -std::numeric_limits<float>::infinity(),
            -10.0f,
            gsplat_lfs::kMinRawOpacityForAlphaThreshold - 1e-4f,
            gsplat_lfs::kMinRawOpacityForAlphaThreshold,
            -5.54f,
            -5.5374f,
            -5.53f,
            0.0f,
            std::numeric_limits<float>::infinity(),
        };
        const std::vector<bool> expect_visible = {
            false, false, false, false, false, false, false, true, true, true};
        const uint32_t kN = static_cast<uint32_t>(test_opacities.size());

        std::vector<float> means_h(kN * 3, 0.0f);
        std::vector<float> quats_h(kN * 4, 0.0f);
        // Large enough scale so even raw=-5.53f (extend=sqrt(2*log(sigmoid(-5.53)*255))~0.12)
        // covers multiple pixel centers and is not rejected by zero-pixel-center culling.
        std::vector<float> scales_h(kN * 3, std::log(1.5f));
        for (uint32_t i = 0; i < kN; ++i) {
            means_h[i * 3 + 0] = 0.05f * (static_cast<float>(i) - 4.5f);
            means_h[i * 3 + 1] = 0.03f * (static_cast<float>(i % 3) - 1.0f);
            means_h[i * 3 + 2] = 10.0f;
            quats_h[i * 4 + 0] = 1.0f;
        }

        const Tensor means = Tensor::from_vector(means_h, {kN, 3}, Device::CUDA);
        const Tensor quats = Tensor::from_vector(quats_h, {kN, 4}, Device::CUDA);
        const Tensor scales = Tensor::from_vector(scales_h, {kN, 3}, Device::CUDA);
        const Tensor opacities = Tensor::from_vector(test_opacities, {kN}, Device::CUDA);
        const Tensor vm0 = Tensor::eye(4, Device::CUDA);
        const Tensor vm1 = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f, -0.02f,
             0.0f, 1.0f, 0.0f, 0.01f,
             0.0f, 0.0f, 1.0f, 0.0f,
             0.0f, 0.0f, 0.0f, 1.0f},
            {4, 4}, Device::CUDA);
        const Tensor K = Tensor::from_vector(
            {60.0f, 0.0f, 0.5f * kW,
             0.0f, 60.0f, 0.5f * kH,
             0.0f, 0.0f, 1.0f},
            {3, 3}, Device::CUDA);
        const Tensor radial = Tensor::from_vector({0.02f, -0.005f, 0.0f, 0.0f, 0.0f, 0.0f}, {6}, Device::CUDA);

        struct OpCase {
            ::CameraModelType model;
            ::ShutterType shutter;
            bool use_vm1;
        };
        const std::vector<OpCase> op_cases = {
            {::CameraModelType::PINHOLE, ::ShutterType::GLOBAL, false},
            {::CameraModelType::FISHEYE, ::ShutterType::GLOBAL, false},
            {::CameraModelType::FISHEYE, ::ShutterType::ROLLING_RIGHT_TO_LEFT, true},
        };

        for (const auto& c : op_cases) {
            UnscentedTransformParameters ut{};
            const float* r_ptr = (c.model == ::CameraModelType::PINHOLE) ? nullptr : radial.ptr<float>();
            const float* vm1_ptr = c.use_vm1 ? vm1.ptr<float>() : nullptr;

            // Dense path
            Tensor d_radii = Tensor::zeros({kN, 2}, Device::CUDA, DataType::Int32);
            Tensor d_means2d = Tensor::zeros({kN, 2}, Device::CUDA);
            Tensor d_depths = Tensor::zeros({kN}, Device::CUDA);
            Tensor d_conics = Tensor::zeros({kN, 3}, Device::CUDA);
            gsplat_lfs::projection_ut_3dgs_fused(
                means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(), opacities.ptr<float>(),
                vm0.ptr<float>(), vm1_ptr, K.ptr<float>(),
                kN, 1u, kW, kH, 0.3f, 0.01f, 1000.0f, 0.0f, false,
                c.model, ut, c.shutter, r_ptr, nullptr, nullptr,
                d_radii.ptr<int32_t>(), d_means2d.ptr<float>(), d_depths.ptr<float>(), d_conics.ptr<float>(),
                nullptr, nullptr, nullptr, 0u, nullptr);

            // Compact path
            Tensor c_gids = Tensor::zeros({kN}, Device::CUDA, DataType::Int32);
            Tensor c_vis = Tensor::empty({kN * sizeof(gsplat_lfs::VisibleSplat)}, Device::CUDA, DataType::UInt8);
            Tensor c_nnz = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
            Tensor c_radii = Tensor::zeros({kN, 2}, Device::CUDA, DataType::Int32);
            Tensor c_means2d = Tensor::zeros({kN, 2}, Device::CUDA);
            Tensor c_depths = Tensor::zeros({kN}, Device::CUDA);
            Tensor c_conics = Tensor::zeros({kN, 3}, Device::CUDA);
            gsplat_lfs::projection_ut_3dgs_compact(
                means.ptr<float>(), quats.ptr<float>(), scales.ptr<float>(), opacities.ptr<float>(),
                vm0.ptr<float>(), vm1_ptr, K.ptr<float>(),
                kN, kW, kH, 0.3f, 0.01f, 1000.0f, 0.0f, false,
                c.model, ut, c.shutter, r_ptr, nullptr, nullptr,
                kN, c_gids.ptr<int32_t>(),
                c_radii.ptr<int32_t>(), c_means2d.ptr<float>(), c_depths.ptr<float>(), c_conics.ptr<float>(),
                nullptr, nullptr,
                reinterpret_cast<gsplat_lfs::VisibleSplat*>(c_vis.data_ptr()),
                reinterpret_cast<uint32_t*>(c_nnz.ptr<int32_t>()), nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            const auto dr = d_radii.cpu().to_vector_int();
            uint32_t expected_nnz = 0;
            for (uint32_t i = 0; i < kN; ++i) {
                const bool vis = (dr[i * 2] > 0 && dr[i * 2 + 1] > 0);
                EXPECT_EQ(vis, expect_visible[i]) << "dense opacity boundary mismatch at idx=" << i
                                                  << " raw=" << test_opacities[i];
                if (expect_visible[i]) {
                    expected_nnz++;
                }
            }
            const uint32_t nnz = static_cast<uint32_t>(c_nnz.cpu().to_vector_int()[0]);
            EXPECT_EQ(nnz, expected_nnz);
            const auto gids_h = c_gids.cpu().to_vector_int();
            for (uint32_t v = 0; v < nnz; ++v) {
                ASSERT_GE(gids_h[v], 0);
                ASSERT_LT(static_cast<uint32_t>(gids_h[v]), kN);
                EXPECT_TRUE(expect_visible[static_cast<uint32_t>(gids_h[v])]);
            }
        }

        // 2) Large-coordinate world-translation invariance (verifies c0 = R_p0 * (mean - c) across
        //    both global shutter and fast rolling shutter without catastrophic cancellation).
        constexpr uint32_t kM = 6;
        const float ox = 500.0f;
        const float oy = -300.0f;
        const float oz = 400.0f;
        std::vector<float> m0_h = {
            0.0f, 0.0f, 6.0f,
            1.8f, -1.2f, 5.0f,
            -2.4f, 1.5f, 7.5f,
            0.6f, 0.9f, 3.2f,
            -1.1f, -0.7f, 8.0f,
            2.2f, 1.6f, 4.5f};
        std::vector<float> m1_h = m0_h;
        for (uint32_t i = 0; i < kM; ++i) {
            m1_h[i * 3 + 0] += ox;
            m1_h[i * 3 + 1] += oy;
            m1_h[i * 3 + 2] += oz;
        }
        std::vector<float> q_h(kM * 4, 0.0f);
        std::vector<float> s_h(kM * 3, std::log(0.18f));
        std::vector<float> o_h(kM, 2.0f);
        for (uint32_t i = 0; i < kM; ++i) {
            q_h[i * 4 + 0] = std::cos(0.15f * static_cast<float>(i));
            q_h[i * 4 + 1] = std::sin(0.15f * static_cast<float>(i));
        }

        // Rotated camera pose R0 (yaw=0.3 rad) + slight rolling-shutter rotation R1 (yaw=0.315 rad)
        auto make_yaw_w2c = [](float yaw, float cx, float cy, float cz) {
            const float c = std::cos(yaw);
            const float s = std::sin(yaw);
            // R = [c 0 s; 0 1 0; -s 0 c], t = -R * C
            const float tx = -(c * cx + s * cz);
            const float ty = -cy;
            const float tz = -(-s * cx + c * cz);
            return std::vector<float>{
                c, 0.0f, s, tx,
                0.0f, 1.0f, 0.0f, ty,
                -s, 0.0f, c, tz,
                0.0f, 0.0f, 0.0f, 1.0f};
        };

        const Tensor t_m0 = Tensor::from_vector(m0_h, {kM, 3}, Device::CUDA);
        const Tensor t_m1 = Tensor::from_vector(m1_h, {kM, 3}, Device::CUDA);
        const Tensor t_q = Tensor::from_vector(q_h, {kM, 4}, Device::CUDA);
        const Tensor t_s = Tensor::from_vector(s_h, {kM, 3}, Device::CUDA);
        const Tensor t_o = Tensor::from_vector(o_h, {kM}, Device::CUDA);

        const Tensor w0_orig = Tensor::from_vector(make_yaw_w2c(0.30f, 0.0f, 0.0f, 0.0f), {4, 4}, Device::CUDA);
        const Tensor w1_orig = Tensor::from_vector(make_yaw_w2c(0.315f, 0.04f, -0.02f, 0.01f), {4, 4}, Device::CUDA);
        const Tensor w0_shift = Tensor::from_vector(make_yaw_w2c(0.30f, ox, oy, oz), {4, 4}, Device::CUDA);
        const Tensor w1_shift = Tensor::from_vector(make_yaw_w2c(0.315f, ox + 0.04f, oy - 0.02f, oz + 0.01f), {4, 4}, Device::CUDA);

        for (const bool rs : {false, true}) {
            UnscentedTransformParameters ut{};
            const ::ShutterType st = rs ? ::ShutterType::ROLLING_RIGHT_TO_LEFT : ::ShutterType::GLOBAL;

            Tensor r_a = Tensor::zeros({kM, 2}, Device::CUDA, DataType::Int32);
            Tensor p_a = Tensor::zeros({kM, 2}, Device::CUDA);
            Tensor d_a = Tensor::zeros({kM}, Device::CUDA);
            Tensor c_a = Tensor::zeros({kM, 3}, Device::CUDA);
            gsplat_lfs::projection_ut_3dgs_fused(
                t_m0.ptr<float>(), t_q.ptr<float>(), t_s.ptr<float>(), t_o.ptr<float>(),
                w0_orig.ptr<float>(), rs ? w1_orig.ptr<float>() : nullptr, K.ptr<float>(),
                kM, 1u, kW, kH, 0.3f, 0.01f, 1000.0f, 0.0f, false,
                ::CameraModelType::FISHEYE, ut, st, radial.ptr<float>(), nullptr, nullptr,
                r_a.ptr<int32_t>(), p_a.ptr<float>(), d_a.ptr<float>(), c_a.ptr<float>(),
                nullptr, nullptr, nullptr, 0u, nullptr);

            Tensor r_b = Tensor::zeros({kM, 2}, Device::CUDA, DataType::Int32);
            Tensor p_b = Tensor::zeros({kM, 2}, Device::CUDA);
            Tensor d_b = Tensor::zeros({kM}, Device::CUDA);
            Tensor c_b = Tensor::zeros({kM, 3}, Device::CUDA);
            gsplat_lfs::projection_ut_3dgs_fused(
                t_m1.ptr<float>(), t_q.ptr<float>(), t_s.ptr<float>(), t_o.ptr<float>(),
                w0_shift.ptr<float>(), rs ? w1_shift.ptr<float>() : nullptr, K.ptr<float>(),
                kM, 1u, kW, kH, 0.3f, 0.01f, 1000.0f, 0.0f, false,
                ::CameraModelType::FISHEYE, ut, st, radial.ptr<float>(), nullptr, nullptr,
                r_b.ptr<int32_t>(), p_b.ptr<float>(), d_b.ptr<float>(), c_b.ptr<float>(),
                nullptr, nullptr, nullptr, 0u, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

            const auto ra = r_a.cpu().to_vector_int();
            const auto rb = r_b.cpu().to_vector_int();
            const auto pa = p_a.cpu().to_vector();
            const auto pb = p_b.cpu().to_vector();
            const auto da = d_a.cpu().to_vector();
            const auto db = d_b.cpu().to_vector();
            const auto ca = c_a.cpu().to_vector();
            const auto cb = c_b.cpu().to_vector();

            // At +500 m world shift, FP32 w2c translation t = -R*C loses ~1e-4 m (amplified ~33x by
            // UT alpha=0.1f on rolling-shutter dc = c_end - c_start), so allow 1e-2 px / 1.5e-2 rel conic.
            const float px_tol = rs ? 1e-2f : 1e-3f;
            const float conic_rel_tol = rs ? 1.5e-2f : 1e-3f;
            for (uint32_t i = 0; i < kM; ++i) {
                EXPECT_GT(ra[i * 2], 0);
                EXPECT_EQ(ra[i * 2 + 0], rb[i * 2 + 0]) << "rs=" << rs << " i=" << i;
                EXPECT_EQ(ra[i * 2 + 1], rb[i * 2 + 1]) << "rs=" << rs << " i=" << i;
                EXPECT_NEAR(pa[i * 2 + 0], pb[i * 2 + 0], px_tol) << "rs=" << rs << " i=" << i;
                EXPECT_NEAR(pa[i * 2 + 1], pb[i * 2 + 1], px_tol) << "rs=" << rs << " i=" << i;
                EXPECT_NEAR(da[i], db[i], 1e-3f) << "rs=" << rs << " i=" << i;
                for (int k = 0; k < 3; ++k) {
                    EXPECT_NEAR(ca[i * 3 + k], cb[i * 3 + k], conic_rel_tol * std::max(1.0f, std::fabs(ca[i * 3 + k])))
                        << "rs=" << rs << " i=" << i << " k=" << k;
                }
            }
        }
    }

    TEST(Phase2PerfTest, JointAdam8BitZeroReservedAndMixedBatchRoundTrip) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        // 1) Host Codec<8> zero-reserved precision: 1 zero lane + 31 active lanes in [24, 28]
        //    must keep smin >= 24 (never widened to 0) and decode exact (0, 0) for the zero lane.
        {
            std::array<float, 32> g1{};
            std::array<float, 32> g2{};
            g1[0] = 0.0f;
            g2[0] = 0.0f;
            for (size_t i = 1; i < 32; ++i) {
                const float log_s = 24.0f + 4.0f * (static_cast<float>(i - 1) / 30.0f);
                const float sqrt_v = joint_adam::Codec8::inverse_sqrt_g2(log_s);
                const float u = -0.8f + 1.6f * (static_cast<float>(i - 1) / 30.0f);
                g2[i] = sqrt_v * sqrt_v;
                g1[i] = u * (sqrt_v + joint_adam::kEps);
            }
            float bounds[4] = {};
            joint_adam::Codec8::reduce_bounds(g1.data(), g2.data(), 32, bounds);
            EXPECT_GT(bounds[2], 23.9f);
            EXPECT_LT(bounds[3], 28.1f);

            std::array<uint8_t, 64> packed{};
            for (size_t i = 0; i < 32; ++i) {
                joint_adam::Codec8::encode_g1g2(
                    packed.data(), i, g1[i], g2[i], bounds[0], bounds[1], bounds[2], bounds[3]);
            }
            EXPECT_EQ(packed[0], 0u);
            EXPECT_EQ(packed[1], 0u);
            float d1 = -1.0f, d2 = -1.0f;
            joint_adam::Codec8::decode_g1g2(
                packed.data(), 0, bounds[0], bounds[1], bounds[2], bounds[3], d1, d2);
            EXPECT_EQ(d1, 0.0f);
            EXPECT_EQ(d2, 0.0f);
            for (size_t i = 1; i < 32; ++i) {
                joint_adam::Codec8::decode_g1g2(
                    packed.data(), i, bounds[0], bounds[1], bounds[2], bounds[3], d1, d2);
                const float rel_v = std::fabs(d2 - g2[i]) / std::max(g2[i], 1e-30f);
                // 4.0 / 254 ~= 0.0157 in log(sqrt(v)) => < 3.5% in v (vs > 24% without zero reserve).
                EXPECT_LT(rel_v, 0.035f) << "lane " << i;
            }
        }

        // 2) Mixed-precision AdamOptimizer: Means stays 16-bit while Rot/Scale/Opacity/Sh0 default to 8-bit.
        constexpr size_t kN = 96;
        auto means = Tensor::zeros({kN, 3}, Device::CUDA);
        auto sh0 = Tensor::zeros({kN, 1, 3}, Device::CUDA);
        auto shN = Tensor{};
        auto scaling = Tensor::full({kN, 3}, -2.0f, Device::CUDA);
        auto rotation = Tensor::zeros({kN, 4}, Device::CUDA);
        {
            std::vector<float> q(kN * 4, 0.0f);
            for (size_t i = 0; i < kN; ++i) {
                q[i * 4 + 0] = 1.0f;
            }
            rotation = Tensor::from_vector(q, {kN, 4}, Device::CUDA);
        }
        auto opacity = Tensor::zeros({kN, 1}, Device::CUDA);
        SplatData splat(0, std::move(means), std::move(sh0), std::move(shN),
                        std::move(scaling), std::move(rotation), std::move(opacity), 1.0f);

        AdamConfig cfg;
        cfg.lr = 1e-2f;
        AdamOptimizer opt(splat, cfg);
        opt.allocate_gradients(kN);

        ASSERT_EQ(opt.get_state(ParamType::Means)->joint_bits, 16);
        ASSERT_EQ(opt.get_state(ParamType::Sh0)->joint_bits, 8);
        ASSERT_EQ(opt.get_state(ParamType::Scaling)->joint_bits, 8);
        ASSERT_EQ(opt.get_state(ParamType::Rotation)->joint_bits, 8);
        ASSERT_EQ(opt.get_state(ParamType::Opacity)->joint_bits, 8);

        // Verify mixed-precision batched step, zero-reset on subset, and checkpoint round-trip.
        for (int iter = 1; iter <= 5; ++iter) {
            for (const auto ptype : {ParamType::Means, ParamType::Sh0, ParamType::Scaling,
                                     ParamType::Rotation, ParamType::Opacity}) {
                auto& g = opt.get_grad(ptype);
                const size_t n = g.numel();
                std::vector<float> hv(n, 0.0f);
                const size_t cols = n / kN;
                for (size_t r = 0; r < kN; ++r) {
                    if (r % 3 != 0) { // leave 1/3 rows exact zero inside every warp
                        for (size_t c = 0; c < cols; ++c) {
                            hv[r * cols + c] = 0.05f * static_cast<float>((r % 7) + 1) * (c % 2 == 0 ? 1.0f : -1.0f);
                        }
                    }
                }
                g.copy_from(Tensor::from_vector(hv, g.shape(), Device::CUDA));
            }
            opt.step(iter);
            opt.zero_grad(iter);
        }
        opt.flush_lazy_steps();
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        // Reset one row in an 8-bit group; neighboring active rows must remain untouched.
        opt.reset_state_at_indices(ParamType::Scaling, std::vector<int64_t>{1});
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        {
            const auto* st = opt.get_state(ParamType::Scaling);
            const auto packed_cpu = st->exp_avg.cpu().contiguous();
            const auto* p = packed_cpu.ptr<uint8_t>();
            // Row 1 (3 attrs * 2 bytes = 6 bytes) must be exact zero.
            for (size_t b = 0; b < 6; ++b) {
                EXPECT_EQ(p[6 + b], 0u);
            }
            // Row 2 (active) must remain non-zero.
            bool any_nz = false;
            for (size_t b = 0; b < 6; ++b) {
                any_nz = any_nz || (p[12 + b] != 0u);
            }
            EXPECT_TRUE(any_nz);
        }

        // Checkpoint serialize -> deserialize round-trip preserves 16-bit Means & 8-bit others.
        std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
        opt.serialize(ss);
        ss.seekg(0);
        AdamOptimizer loaded(splat, cfg);
        ASSERT_NO_THROW(loaded.deserialize(ss));
        EXPECT_EQ(loaded.get_state(ParamType::Means)->joint_bits, 16);
        EXPECT_EQ(loaded.get_state(ParamType::Sh0)->joint_bits, 8);
        EXPECT_EQ(loaded.get_state(ParamType::Scaling)->joint_bits, 8);
        EXPECT_EQ(loaded.get_state(ParamType::Rotation)->joint_bits, 8);
        EXPECT_EQ(loaded.get_state(ParamType::Opacity)->joint_bits, 8);
    }

    TEST(Phase2PerfTest, ZeroReservedJoint8LegacyCheckpointTranscode) {
        if (!has_cuda_device()) {
            GTEST_SKIP() << "CUDA device required";
        }
        using namespace geosun::splat::core;
        using namespace geosun::splat::training;

        auto encode_legacy_linear_8bit = [](uint8_t* dst, const size_t idx,
                                            const float u, const float ls,
                                            const float umin, const float umax,
                                            const float smin, const float smax) {
            constexpr float kEps = joint_adam::kEps;
            const float inv_u = 1.0f / std::max(umax - umin, kEps);
            const float inv_s = 1.0f / std::max(smax - smin, kEps);
            const float uq = std::min(std::max(std::round(255.0f * (u - umin) * inv_u), 0.0f), 255.0f);
            const float sq = std::min(std::max(std::round(255.0f * (ls - smin) * inv_s), 0.0f), 255.0f);
            dst[idx * 2u + 0u] = static_cast<uint8_t>(uq);
            dst[idx * 2u + 1u] = static_cast<uint8_t>(sq);
        };

        // 1) Legacy AdamOptimizer v5 linear-8bit (no reserved zero) transcodes cleanly into v6 zero-reserved 8-bit.
        constexpr size_t kN = 64;
        Tensor rots = Tensor::zeros({kN, 4}, Device::CUDA);
        rots.slice(1, 0, 1).fill_(1.0f);
        SplatData splat(
            0,
            Tensor::zeros({kN, 3}, Device::CUDA),
            Tensor::zeros({kN, 1, 3}, Device::CUDA),
            Tensor::empty({kN, 0, 3}, Device::CUDA),
            Tensor::full({kN, 3}, -2.0f, Device::CUDA),
            std::move(rots),
            Tensor::zeros({kN, 1}, Device::CUDA),
            1.0f);

        AdamConfig cfg;
        cfg.lr = 1e-3f;
        const size_t nb = joint_adam::n_bounds_for_prims(kN);
        Tensor legacy_packed = Tensor::zeros({kN, 6}, Device::CPU, DataType::UInt8);
        Tensor legacy_bounds = Tensor::zeros({nb, 4}, Device::CPU, DataType::Float32);
        float* bp = legacy_bounds.ptr<float>();
        uint8_t* pp = legacy_packed.ptr<uint8_t>();
        for (size_t b = 0; b < nb; ++b) {
            bp[b * 4u + 0u] = -0.8f;
            bp[b * 4u + 1u] = 0.8f;
            bp[b * 4u + 2u] = 0.0f;
            bp[b * 4u + 3u] = 30.0f;
        }
        std::vector<float> expected_m(kN * 3u, 0.0f);
        std::vector<float> expected_v(kN * 3u, 0.0f);
        auto decode_legacy_linear_8bit = [](const uint8_t* src, const size_t idx,
                                            const float umin, const float umax,
                                            const float smin, const float smax,
                                            float& g1, float& g2) {
            constexpr float kInv255 = 1.0f / 255.0f;
            const float u = umin + (umax - umin) * (static_cast<float>(src[idx * 2u + 0u]) * kInv255);
            const float ls = smin + (smax - smin) * (static_cast<float>(src[idx * 2u + 1u]) * kInv255);
            joint_adam::Codec8::us_to_g1g2(u, ls > 0.0f ? ls : 0.0f, g1, g2);
        };
        for (size_t p = 0; p < kN; ++p) {
            for (size_t c = 0; c < 3u; ++c) {
                const size_t idx = p * 3u + c;
                if (p % 2u == 0u) {
                    encode_legacy_linear_8bit(pp, idx, 0.0f, 0.0f, -0.8f, 0.8f, 0.0f, 30.0f);
                } else {
                    const float m = (c == 0u ? 2e-4f : -1.5e-4f);
                    const float v = 1e-6f * static_cast<float>(c + 1u);
                    float u = 0.0f, ls = 0.0f;
                    joint_adam::Codec8::g1g2_to_us(m, v, u, ls);
                    encode_legacy_linear_8bit(pp, idx, u, ls, -0.8f, 0.8f, 0.0f, 30.0f);
                    decode_legacy_linear_8bit(pp, idx, -0.8f, 0.8f, 0.0f, 30.0f, expected_m[idx], expected_v[idx]);
                }
            }
        }

        std::stringstream adam_v5(std::ios::in | std::ios::out | std::ios::binary);
        auto write_a = [&](const auto& val) {
            adam_v5.write(reinterpret_cast<const char*>(&val), sizeof(val));
        };
        write_a(uint32_t{0x4C464144u});
        write_a(uint32_t{5u});
        write_a(uint32_t{32u});
        write_a(cfg.lr);
        write_a(cfg.beta1);
        write_a(cfg.beta2);
        write_a(cfg.eps);
        write_a(cfg.growth_factor);
        write_a(cfg.initial_capacity);
        write_a(uint32_t{0u});
        write_a(uint32_t{1u});
        const std::string sname = "sh0";
        write_a(static_cast<uint32_t>(sname.size()));
        adam_v5.write(sname.data(), static_cast<std::streamsize>(sname.size()));
        write_a(int64_t{10});
        write_a(kN);
        write_a(kN);
        write_a(int32_t{8});
        adam_v5 << legacy_packed << legacy_bounds;

        adam_v5.seekg(0);
        AdamOptimizer loaded_opt(splat, cfg);
        ASSERT_NO_THROW(loaded_opt.deserialize(adam_v5));
        const auto* st = loaded_opt.get_state(ParamType::Sh0);
        ASSERT_NE(st, nullptr);
        ASSERT_EQ(st->joint_bits, 8);
        const auto new_p = st->exp_avg.cpu().contiguous();
        const auto new_b = st->joint_bounds.cpu().contiguous();
        const uint8_t* np = new_p.ptr<uint8_t>();
        const float* nbp = new_b.ptr<float>();
        for (size_t p = 0; p < kN; ++p) {
            const size_t b = p / 32u;
            for (size_t c = 0; c < 3u; ++c) {
                const size_t idx = p * 3u + c;
                float g1 = 0.0f, g2 = 0.0f;
                joint_adam::Codec8::decode_g1g2(
                    np, idx, nbp[b * 4u + 0u], nbp[b * 4u + 1u],
                    nbp[b * 4u + 2u], nbp[b * 4u + 3u], g1, g2);
                if (p % 2u == 0u) {
                    EXPECT_EQ(np[idx * 2u + 1u], 0u);
                    EXPECT_EQ(g1, 0.0f);
                    EXPECT_EQ(g2, 0.0f);
                } else {
                    EXPECT_GT(np[idx * 2u + 1u], 0u);
                    EXPECT_NEAR(g1, expected_m[idx], 4e-5f);
                    EXPECT_NEAR(g2, expected_v[idx], 3e-7f);
                }
            }
        }

        // 2) Legacy BilateralGrid v6 linear-8bit transcodes cleanly into v7 zero-reserved 8-bit.
        constexpr size_t kSliceElems = 9u;
        Tensor bg_grids = Tensor::zeros({1, 9, 1, 1, 1}, Device::CPU, DataType::Float32);
        Tensor bg_packed = Tensor::zeros({1, kSliceElems * 2u}, Device::CPU, DataType::UInt8);
        Tensor bg_bounds = Tensor::from_vector({-0.9f, 0.9f, 0.0f, 30.0f}, {1, 1, 4}, Device::CPU);
        uint8_t* bgp = bg_packed.ptr<uint8_t>();
        std::vector<float> bg_m(kSliceElems, 0.0f);
        std::vector<float> bg_v(kSliceElems, 0.0f);
        for (size_t i = 0; i < kSliceElems; ++i) {
            if (i % 2u == 0u) {
                encode_legacy_linear_8bit(bgp, i, 0.0f, 0.0f, -0.9f, 0.9f, 0.0f, 30.0f);
            } else {
                bg_m[i] = (i == 1u ? 5e-4f : -3e-4f);
                bg_v[i] = 2e-6f * static_cast<float>(i);
                float u = 0.0f, ls = 0.0f;
                joint_adam::Codec8::g1g2_to_us(bg_m[i], bg_v[i], u, ls);
                encode_legacy_linear_8bit(bgp, i, u, ls, -0.9f, 0.9f, 0.0f, 30.0f);
            }
        }
        std::stringstream bg_v6(std::ios::in | std::ios::out | std::ios::binary);
        auto write_g = [&](const auto& val) {
            bg_v6.write(reinterpret_cast<const char*>(&val), sizeof(val));
        };
        write_g(uint32_t{0x4C464247u});
        write_g(uint32_t{6u});
        write_g(int32_t{1});
        write_g(int32_t{1});
        write_g(int32_t{1});
        write_g(int32_t{1});
        write_g(uint32_t{4});
        write_g(uint32_t{72});
        write_g(double{0.05});
        write_g(double{0.8});
        write_g(double{0.95});
        write_g(double{1e-8});
        write_g(int32_t{0});
        write_g(double{0.01});
        write_g(double{0.05});
        write_g(int32_t{1});
        write_g(int32_t{0});
        write_g(int32_t{1});
        write_g(int32_t{1});
        write_g(float{0.0f});
        write_g(int64_t{10});
        write_g(double{0.05});
        write_g(double{0.05});
        write_g(int32_t{100});
        bg_v6 << bg_grids << bg_packed << bg_bounds;
        write_g(int64_t{9});
        write_g(int64_t{5});
        write_g(int32_t{0});

        bg_v6.seekg(0);
        BilateralGrid loaded_bg(1, 1, 1, 1, 10);
        ASSERT_NO_THROW(loaded_bg.deserialize(bg_v6));
        loaded_bg.zero_grad();
        loaded_bg.step_image(0, 0.0f);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto after_bg = loaded_bg.grids().cpu().to_vector();
        const double bc1_rcp = 1.0 / (1.0 - std::pow(0.8, 6.0));
        const double bc2_sqrt_rcp = 1.0 / std::sqrt(1.0 - std::pow(0.95, 6.0));
        for (size_t i = 0; i < kSliceElems; ++i) {
            if (i % 2u == 0u) {
                EXPECT_EQ(after_bg[i], 0.0f) << "zero cell drifted at i=" << i;
            } else {
                const double m_new = 0.8 * static_cast<double>(bg_m[i]);
                const double v_new = 0.95 * static_cast<double>(bg_v[i]);
                const double expected = -0.05 * (m_new * bc1_rcp) / (std::sqrt(v_new) * bc2_sqrt_rcp + 1e-8);
                EXPECT_NEAR(static_cast<double>(after_bg[i]), expected, 3e-3) << "v6 transcode cell " << i;
            }
        }
    }

} // namespace
