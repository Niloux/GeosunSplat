/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "training/components/grazing_surfel_prior.hpp"
#include "training/kernels/grazing_surfel_kernels.hpp"
#include "training/rasterization/gsplat/Ops.h"

#include <cuda_runtime.h>
#include <glm/glm.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <unordered_map>
#include <vector>

namespace {

    using geosun::splat::core::DataType;
    using geosun::splat::core::Device;
    using geosun::splat::core::SplatData;
    using geosun::splat::core::Tensor;
    using geosun::splat::training::GrazingSurfelPrior;
    using geosun::splat::training::TrainingCropBoxGeometry;
    namespace kernels = geosun::splat::training::kernels;

    [[nodiscard]] double eval_thick_energy(
        const glm::vec3& ls,
        const glm::vec4& quat,
        const glm::vec3& n,
        const float w_gate,
        const float w_thick,
        const float tau_n,
        const float sigma_n_floor = 0.004f) {
        const double inv_n = 1.0 / std::sqrt(
                                       double(quat.x) * quat.x + double(quat.y) * quat.y +
                                       double(quat.z) * quat.z + double(quat.w) * quat.w);
        const double w = quat.x * inv_n;
        const double x = quat.y * inv_n;
        const double y = quat.z * inv_n;
        const double z = quat.w * inv_n;
        const double x2 = x * x, y2 = y * y, z2 = z * z;
        const double xy = x * y, xz = x * z, yz = y * z;
        const double wx = w * x, wy = w * y, wz = w * z;

        // Column-major basis vectors R[0], R[1], R[2] matching gsplat_lfs::quat_to_rotmat
        const double col[3][3] = {
            {1.0 - 2.0 * (y2 + z2), 2.0 * (xy + wz), 2.0 * (xz - wy)},
            {2.0 * (xy - wz), 1.0 - 2.0 * (x2 + z2), 2.0 * (yz + wx)},
            {2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (x2 + y2)},
        };
        double sigma_n2 = 0.0;
        for (int k = 0; k < 3; ++k) {
            const double sk = std::exp(static_cast<double>(ls[k]));
            const double uk = col[k][0] * n.x + col[k][1] * n.y + col[k][2] * n.z;
            sigma_n2 += sk * sk * uk * uk;
        }
        const double sigma_n = std::sqrt(std::max(0.0, sigma_n2));
        if (sigma_n <= static_cast<double>(sigma_n_floor)) {
            return 0.0;
        }
        const double excess = sigma_n - static_cast<double>(sigma_n_floor);
        return 0.5 * static_cast<double>(w_gate) * static_cast<double>(w_thick) *
               std::log(1.0 + (excess * excess) / (static_cast<double>(tau_n) * tau_n));
    }

    [[nodiscard]] double eval_cov_energy(
        const glm::vec3& ls,
        const glm::vec4& quat,
        const glm::vec3& n,
        const float w_gate,
        const float w_cov,
        const float r_cov) {
        const double inv_n = 1.0 / std::sqrt(
                                       double(quat.x) * quat.x + double(quat.y) * quat.y +
                                       double(quat.z) * quat.z + double(quat.w) * quat.w);
        const double w = quat.x * inv_n;
        const double x = quat.y * inv_n;
        const double y = quat.z * inv_n;
        const double z = quat.w * inv_n;
        const double x2 = x * x, y2 = y * y, z2 = z * z;
        const double xy = x * y, xz = x * z, yz = y * z;
        const double wx = w * x, wy = w * y, wz = w * z;

        const double col[3][3] = {
            {1.0 - 2.0 * (y2 + z2), 2.0 * (xy + wz), 2.0 * (xz - wy)},
            {2.0 * (xy - wz), 1.0 - 2.0 * (x2 + z2), 2.0 * (yz + wx)},
            {2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (x2 + y2)},
        };
        double s2[3]{};
        double u[3]{};
        for (int k = 0; k < 3; ++k) {
            const double sk = std::exp(static_cast<double>(ls[k]));
            s2[k] = sk * sk;
            u[k] = col[k][0] * n.x + col[k][1] * n.y + col[k][2] * n.z;
        }
        const double Tp = s2[0] * (1.0 - u[0] * u[0]) +
                          s2[1] * (1.0 - u[1] * u[1]) +
                          s2[2] * (1.0 - u[2] * u[2]);
        const double Dp = s2[1] * s2[2] * u[0] * u[0] +
                          s2[0] * s2[2] * u[1] * u[1] +
                          s2[0] * s2[1] * u[2] * u[2];
        const double eps = 1.0e-4 * std::max(Tp, 1.0e-8);
        const double disc = std::max(0.0, Tp * Tp - 4.0 * Dp);
        const double delta = std::sqrt(disc + eps * eps);
        const double bp2 = (2.0 * Dp) / std::max(Tp + delta, 1.0e-12);
        if (bp2 >= static_cast<double>(r_cov) * r_cov) {
            return 0.0;
        }
        const double gap = std::min(std::log(r_cov) - 0.5 * std::log(bp2), 2.5);
        return 0.5 * static_cast<double>(w_gate) * static_cast<double>(w_cov) * gap * gap;
    }

} // namespace

TEST(GrazingSurfelPriorTest, PlanarityAndCapsuleFiltering) {
    std::vector<float> pts;
    auto push_pt = [&](const float x, const float y, const float z) {
        pts.push_back(x);
        pts.push_back(y);
        pts.push_back(z);
    };

    // 1) Coplanar planar patch A spanning voxels (0, 0, 0) and (0, 1, 0) at Z = 0 -> ACCEPTED (2 surfels).
    for (int vy = 0; vy < 2; ++vy) {
        for (int iy = 0; iy < 5; ++iy) {
            for (int ix = 0; ix < 5; ++ix) {
                push_pt(0.02f + 0.05f * ix, 0.25f * vy + 0.02f + 0.05f * iy, 0.0f);
            }
        }
    }

    // 2) Coplanar boundary patch B spanning voxels (2, 0, 0) and (2, 1, 0) at x in [0.51, 0.71], Z = 0 -> ACCEPTED (2 surfels).
    for (int vy = 0; vy < 2; ++vy) {
        for (int iy = 0; iy < 5; ++iy) {
            for (int ix = 0; ix < 5; ++ix) {
                push_pt(0.51f + 0.05f * ix, 0.25f * vy + 0.02f + 0.05f * iy, 0.0f);
            }
        }
    }

    // 2b) Isolated 7-point floating stray cluster in voxel (0, 3, 2) -> REJECTED (no coplanar neighbor).
    push_pt(0.05f, 0.80f, 0.56f);
    push_pt(0.12f, 0.81f, 0.56f);
    push_pt(0.18f, 0.94f, 0.56f);
    push_pt(0.19f, 0.80f, 0.55f);
    push_pt(0.18f, 0.83f, 0.57f);
    push_pt(0.19f, 0.78f, 0.54f);
    push_pt(0.17f, 0.87f, 0.56f);

    // 3) Thin 1D wire line inside voxel (1, 0, 2) -> REJECTED (l1 / l2 ~ 0).
    for (int i = 0; i < 10; ++i) {
        push_pt(0.27f + 0.02f * i, 0.12f, 0.55f);
    }

    // 4) Isotropic 3D ball inside voxel (3, 3, 3) -> REJECTED (l0 / l1 ~ 1.0 >= 0.04).
    for (int iz = 0; iz < 3; ++iz) {
        for (int iy = 0; iy < 3; ++iy) {
            for (int ix = 0; ix < 3; ++ix) {
                push_pt(0.80f + 0.05f * ix, 0.80f + 0.05f * iy, 0.80f + 0.05f * iz);
            }
        }
    }

    // 5) Planar patch OUTSIDE cropbox at x = 5.1 -> REJECTED by cropbox.
    for (int iy = 0; iy < 5; ++iy) {
        for (int ix = 0; ix < 5; ++ix) {
            push_pt(5.02f + 0.05f * ix, 0.02f + 0.05f * iy, 0.0f);
        }
    }

    // 6) Planar patch INSIDE camera free-space capsule at (1.5, 0.1, 0.0) -> REJECTED by capsule.
    for (int iy = 0; iy < 5; ++iy) {
        for (int ix = 0; ix < 5; ++ix) {
            push_pt(1.52f + 0.05f * ix, 0.02f + 0.05f * iy, 0.0f);
        }
    }

    const size_t n_pts = pts.size() / 3;
    const Tensor means_gpu = Tensor::from_vector(pts, {n_pts, 3}, Device::CUDA);

    TrainingCropBoxGeometry cropbox{};
    cropbox.min = glm::vec3(-1.0f, -1.0f, -1.0f);
    cropbox.max = glm::vec3(3.0f, 3.0f, 3.0f);
    cropbox.world_to_cropbox = glm::mat4(1.0f);
    cropbox.model_to_cropbox = glm::mat4(1.0f);
    cropbox.inverse = false;

    // Capsule covers patch #6 cleanly with r = 0.6m (r_sq = 0.36).
    const Tensor capsules_gpu = Tensor::from_vector(
        {1.62f, 0.12f, -0.2f, 0.36f, 1.62f, 0.12f, 0.2f, 0.0f},
        {1, 8},
        Device::CUDA);

    GrazingSurfelPrior gsp;
    ASSERT_TRUE(gsp.build_from_initial_points(means_gpu, cropbox, capsules_gpu, 0.25f));
    EXPECT_TRUE(gsp.is_ready());
    EXPECT_EQ(gsp.num_surfels(), 4u);

    const auto normals = gsp.normals().cpu().to_vector();
    for (size_t s = 0; s < 4; ++s) {
        EXPECT_NEAR(std::abs(normals[3 * s + 0]), 0.0f, 1e-5f);
        EXPECT_NEAR(std::abs(normals[3 * s + 1]), 0.0f, 1e-5f);
        EXPECT_NEAR(std::abs(normals[3 * s + 2]), 1.0f, 1e-5f);
    }

    // Mark all 4 surfels observed at grazing angle so regularization runs.
    Tensor fov_hits = Tensor::from_vector({4, 4, 4, 4}, {4}, Device::CUDA);
    Tensor max_cos = Tensor::from_vector({0.20f, 0.20f, 0.20f, 0.20f}, {4}, Device::CUDA);
    ASSERT_EQ(cudaMemcpy(const_cast<Tensor&>(gsp.fov_hits()).ptr<int32_t>(),
                         fov_hits.ptr<int32_t>(), 4 * sizeof(int32_t), cudaMemcpyDeviceToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(const_cast<Tensor&>(gsp.max_cos_inc()).ptr<float>(),
                         max_cos.ptr<float>(), 4 * sizeof(float), cudaMemcpyDeviceToDevice),
              cudaSuccess);

    // 2x2x2 dual-grid lookup test: place splat at x=0.495 (in voxel ix=1), 0.12m from patch B's centroid
    // (at x=0.61, y=0.12, z=0.04m above plane). Even though ix=1 has no surfel, dual-grid finds B in ix=2.
    // Also place a deleted splat & low-opac splat to test refresh_live_counts filtering.
    SplatData model(
        0,
        Tensor::from_vector({
            0.495f, 0.12f, 0.04f,  // live splat straddling voxel boundary near patch B
            0.12f, 0.12f, 0.01f,   // deleted splat on patch A
            0.12f, 0.12f, 0.20f    // too far vertically from patch A (|dp|=0.20 >= 0.10)
        }, {3, 3}, Device::CUDA),
        Tensor::zeros({3, 1, 3}, Device::CUDA),
        Tensor::empty({3, 0, 3}, Device::CUDA),
        Tensor::from_vector({
            -5.0f, -5.0f, -5.0f,
            -5.0f, -5.0f, -5.0f,
            -5.0f, -5.0f, -5.0f
        }, {3, 3}, Device::CUDA),
        Tensor::from_vector({
            1.0f, 0.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f, 0.0f
        }, {3, 4}, Device::CUDA),
        Tensor::from_vector({0.0f, 0.0f, 0.0f}, {3, 1}, Device::CUDA),
        1.0f);
    model.deleted() = Tensor::from_vector({false, true, false}, {3}, Device::CUDA);

    gsp.refresh_live_counts(model);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto live_counts = gsp.live_counts().cpu().to_vector_int();
    // Splat 0 has |dp|=0.04 < 0.10 and falls inside ix=1 (empty voxel center), whereas count_surfel_splats_kernel
    // counts splats whose direct voxel owns a surfel; deleted splat 1 and distant splat 2 must NOT increment patch A.
    int32_t total_live = 0;
    for (const int32_t c : live_counts) {
        total_live += c;
    }
    EXPECT_EQ(total_live, 0);

    // Apply regularization: splat 0 MUST receive plane tether via 2x2x2 dual-grid lookup from patch B.
    Tensor means_grad = Tensor::zeros({3, 3}, Device::CUDA);
    Tensor quats_grad = Tensor::zeros({3, 4}, Device::CUDA);
    Tensor scales_grad = Tensor::zeros({3, 3}, Device::CUDA);
    Tensor opacity_grad = Tensor::zeros({3}, Device::CUDA);

    gsp.apply_regularization(
        model, nullptr, nullptr,
        &means_grad, &quats_grad, &scales_grad, &opacity_grad,
        1.0f / 1000.0f, 1.0f);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto mg = means_grad.cpu().to_vector();
    const auto og = opacity_grad.cpu().to_vector();
    EXPECT_GT(std::abs(mg[2]), 5e-5f);  // splat 0 gets Z-axis plane tether via dual-grid lookup
    EXPECT_LT(og[0], -1e-4f);           // splat 0 gets opacity boost (0.5 < 0.78)
    EXPECT_FLOAT_EQ(og[1], 0.0f);       // deleted splat skipped
    EXPECT_FLOAT_EQ(mg[8], 0.0f);       // splat 2 outside |dp|<0.10 skipped
}

TEST(GrazingSurfelPriorTest, ObservabilityRespectsMaskAndOcclusion) {
    // 1x1x1 pinhole test: S0 unobstructed & kept -> cos_inc ~ 1.0; mask==0 -> max_cos_inc stays 0; occluded -> stays 0.
    constexpr int kW = 64;
    constexpr int kH = 64;
    const Tensor identity_view = Tensor::from_vector({
        1.f, 0.f, 0.f, 0.f,
        0.f, 1.f, 0.f, 0.f,
        0.f, 0.f, 1.f, 0.f,
        0.f, 0.f, 0.f, 1.f
    }, {4, 4}, Device::CUDA);

    auto run_obs = [&](const int camera_model,
                       const Tensor& centroids,
                       const Tensor& normals,
                       const Tensor& d_prior,
                       const Tensor& mask_f32) {
        const size_t m = centroids.shape()[0];
        Tensor hits = Tensor::from_vector(std::vector<int32_t>(m, 0), {m}, Device::CUDA);
        Tensor rejects = Tensor::from_vector(std::vector<int32_t>(m, 0), {m}, Device::CUDA);
        Tensor max_cos = Tensor::from_vector(std::vector<float>(m, 0.0f), {m}, Device::CUDA);
        kernels::SurfelCameraObsParams obs{};
        obs.viewmat = identity_view.ptr<float>();
        obs.camera_model = camera_model;
        obs.fx = 200.0f;
        obs.fy = 200.0f;
        obs.cx = 32.0f;
        obs.cy = 32.0f;
        obs.full_width = kW;
        obs.full_height = kH;
        obs.width = kW;
        obs.height = kH;
        obs.prior_surface_depth = d_prior.is_valid() ? d_prior.ptr<float>() : nullptr;
        obs.mask_f32 = mask_f32.is_valid() ? mask_f32.ptr<float>() : nullptr;
        obs.mask_is_band = true;
        kernels::launch_update_surfel_observability(
            m, centroids.ptr<float>(), normals.ptr<float>(), obs,
            hits.ptr<int32_t>(), rejects.ptr<int32_t>(), max_cos.ptr<float>());
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return std::tuple{hits.cpu().to_vector_int(), rejects.cpu().to_vector_int(), max_cos.cpu().to_vector()};
    };

    // Pinhole: S0 at (0,0,2) normal (0,0,-1) => cos=1.0; S1 at (0,0,4) normal (0, 0.96, -0.28) => cos=0.28
    const Tensor c_pin = Tensor::from_vector({0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 4.0f}, {2, 3}, Device::CUDA);
    const Tensor n_pin = Tensor::from_vector({0.0f, 0.0f, -1.0f, 0.0f, 0.96f, -0.28f}, {2, 3}, Device::CUDA);
    const Tensor mask_keep = Tensor::full({kH, kW}, 1.0f, Device::CUDA, DataType::Float32);
    const Tensor mask_ignore = Tensor::full({kH, kW}, 0.0f, Device::CUDA, DataType::Float32);

    // Unobstructed with prior depth matching S0 (2.0m): S0 updated (cos=1, fov_hits=1), S1 foreground-occluded -> fov_hits=0, free_rejects=0!
    const Tensor d_front = Tensor::full({kH, kW}, 2.0f, Device::CUDA, DataType::Float32);
    const auto [h_vis, r_vis, c_vis] = run_obs(::CameraModelType::PINHOLE, c_pin, n_pin, d_front, mask_keep);
    EXPECT_EQ(h_vis[0], 1);
    EXPECT_EQ(r_vis[0], 0);
    EXPECT_NEAR(c_vis[0], 1.0f, 1e-4f);
    EXPECT_EQ(h_vis[1], 0);
    EXPECT_EQ(r_vis[1], 0);
    EXPECT_FLOAT_EQ(c_vis[1], 0.0f);

    // Negative prior_surface_depth (-dc from mask==192 transition band) matches +dc via fabsf.
    const Tensor d_front_neg = Tensor::full({kH, kW}, -2.0f, Device::CUDA, DataType::Float32);
    const auto [h_neg, r_neg, c_neg] = run_obs(::CameraModelType::PINHOLE, c_pin, n_pin, d_front_neg, mask_keep);
    EXPECT_EQ(h_neg[0], 1);
    EXPECT_EQ(r_neg[0], 0);
    EXPECT_NEAR(c_neg[0], 1.0f, 1e-4f);
    EXPECT_EQ(h_neg[1], 0);
    EXPECT_EQ(r_neg[1], 0);
    EXPECT_FLOAT_EQ(c_neg[1], 0.0f);

    // Mask == 0: ignored mask prevents fov_hits, free_rejects, and cos_inc updates.
    const auto [h_msk, r_msk, c_msk] = run_obs(::CameraModelType::PINHOLE, c_pin, n_pin, d_front, mask_ignore);
    EXPECT_EQ(h_msk[0], 0);
    EXPECT_EQ(r_msk[0], 0);
    EXPECT_FLOAT_EQ(c_msk[0], 0.0f);

    // Free-space penetration (prior 4.0m behind S0 at 2.0m): S0 gets fov_hits=0 AND free_rejects=1; S1 gets fov_hits=1!
    const Tensor d_far = Tensor::full({kH, kW}, 4.0f, Device::CUDA, DataType::Float32);
    const auto [h_far, r_far, c_far] = run_obs(::CameraModelType::PINHOLE, c_pin, n_pin, d_far, mask_keep);
    EXPECT_EQ(h_far[0], 0);
    EXPECT_EQ(r_far[0], 1);
    EXPECT_FLOAT_EQ(c_far[0], 0.0f);
    EXPECT_EQ(h_far[1], 1);
    EXPECT_EQ(r_far[1], 0);
    EXPECT_NEAR(c_far[1], 0.28f, 1e-4f);

    // Fisheye camera: Euclidean ray distance & radial-angle check for off-axis grazing surfel (projects to u ~ 51.9 < 64).
    const Tensor c_fish = Tensor::from_vector({0.2f, 0.0f, 2.0f}, {1, 3}, Device::CUDA);
    const Tensor n_fish = Tensor::from_vector({0.0f, 0.9f, -0.43588989f}, {1, 3}, Device::CUDA);
    const float r_fish = std::sqrt(0.2f * 0.2f + 2.0f * 2.0f);
    const Tensor d_fish = Tensor::full({kH, kW}, r_fish, Device::CUDA, DataType::Float32);
    const auto [h_fish, r_fish_out, c_fish_out] = run_obs(::CameraModelType::FISHEYE, c_fish, n_fish, d_fish, mask_keep);
    EXPECT_EQ(h_fish[0], 1);
    EXPECT_EQ(r_fish_out[0], 0);
    const float expected_cos = std::abs(2.0f * (-0.43588989f)) / r_fish;
    EXPECT_NEAR(c_fish_out[0], expected_cos, 1e-4f);
}

TEST(GrazingSurfelPriorTest, AnalyticalGradientsMatchFiniteDifferences) {
    // Set up 1 surfel at origin with normal along Y (0, 1, 0) or tilted, and explicit table lookup.
    constexpr float kVoxel = 0.25f;
    const uint64_t key = kernels::pack_surfel_voxel_key(0, 0, 0);
    std::vector<uint64_t> t_keys(16, kernels::kEmptySurfelKey);
    std::vector<int32_t> t_vals(16, -1);
    const uint32_t slot = kernels::hash_surfel_key(key) & 15u;
    t_keys[slot] = key;
    t_vals[slot] = 0;

    Tensor t_keys_gpu = Tensor::empty({16}, Device::CUDA, DataType::Int64);
    ASSERT_EQ(cudaMemcpy(t_keys_gpu.ptr<int64_t>(), t_keys.data(),
                         t_keys.size() * sizeof(uint64_t), cudaMemcpyHostToDevice),
              cudaSuccess);
    const Tensor t_vals_gpu = Tensor::from_vector(t_vals, {16}, Device::CUDA);
    const Tensor centroids_gpu = Tensor::from_vector({0.1f, 0.1f, 0.1f}, {1, 3}, Device::CUDA);
    const glm::vec3 n_tilted = glm::normalize(glm::vec3(0.3f, 0.85f, -0.43f));
    const Tensor normals_gpu = Tensor::from_vector({n_tilted.x, n_tilted.y, n_tilted.z}, {1, 3}, Device::CUDA);
    const Tensor counts_gpu = Tensor::from_vector({25}, {1}, Device::CUDA);

    auto run_kernel = [&](const glm::vec3& pos,
                          const glm::vec4& quat,
                          const glm::vec3& ls,
                          const float op_raw,
                          const float cos_inc,
                          const int fov_hit,
                          const float w_thick,
                          const float w_cov,
                          const float w_op,
                          const float w_plane,
                          bool is_deleted = false,
                          float blend_peak_val = 1.0f) {
        const Tensor fov_gpu = Tensor::from_vector({fov_hit}, {1}, Device::CUDA);
        const Tensor cos_gpu = Tensor::from_vector({cos_inc}, {1}, Device::CUDA);
        const Tensor m_gpu = Tensor::from_vector({pos.x, pos.y, pos.z}, {1, 3}, Device::CUDA);
        const Tensor q_gpu = Tensor::from_vector({quat.x, quat.y, quat.z, quat.w}, {1, 4}, Device::CUDA);
        const Tensor s_gpu = Tensor::from_vector({ls.x, ls.y, ls.z}, {1, 3}, Device::CUDA);
        const Tensor o_gpu = Tensor::from_vector({op_raw}, {1}, Device::CUDA);
        const Tensor bp_gpu = Tensor::from_vector({blend_peak_val}, {1}, Device::CUDA);
        const Tensor del_gpu = Tensor::from_vector(std::vector<bool>{is_deleted}, {1}, Device::CUDA);

        Tensor mg = Tensor::zeros({1, 3}, Device::CUDA);
        Tensor qg = Tensor::zeros({1, 4}, Device::CUDA);
        Tensor sg = Tensor::zeros({1, 3}, Device::CUDA);
        Tensor og = Tensor::zeros({1}, Device::CUDA);

        kernels::GrazingSurfelRegParams p{};
        p.table_keys = reinterpret_cast<const uint64_t*>(t_keys_gpu.ptr<int64_t>());
        p.table_vals = t_vals_gpu.ptr<int32_t>();
        p.table_mask = 15u;
        p.voxel_size = kVoxel;
        p.centroids = centroids_gpu.ptr<float>();
        p.normals = normals_gpu.ptr<float>();
        p.las_counts = counts_gpu.ptr<int32_t>();
        p.live_counts = counts_gpu.ptr<int32_t>();
        p.fov_hits = fov_gpu.ptr<int32_t>();
        p.max_cos_inc = cos_gpu.ptr<float>();
        p.means = m_gpu.ptr<float>();
        p.quats = q_gpu.ptr<float>();
        p.log_scales = s_gpu.ptr<float>();
        p.opacity_raw = o_gpu.ptr<float>();
        p.blend_peak = bp_gpu.ptr<float>();
        p.deleted_mask = del_gpu.ptr<bool>();
        p.num_splats = 1;
        p.means_grad = mg.ptr<float>();
        p.quats_grad = qg.ptr<float>();
        p.scales_grad = sg.ptr<float>();
        p.opacity_grad = og.ptr<float>();
        p.inv_pixels = 0.01f;
        p.ramp = 1.0f;
        p.w_thick = w_thick;
        p.w_cov = w_cov;
        p.w_op = w_op;
        p.w_plane = w_plane;

        kernels::launch_apply_grazing_surfel_regularization(p);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return std::tuple{
            mg.cpu().to_vector(),
            qg.cpu().to_vector(),
            sg.cpu().to_vector(),
            og.cpu().to_vector()};
    };

    const glm::vec3 pos_on(0.1f, 0.1f, 0.1f);
    const glm::vec4 q_tilt = glm::normalize(glm::vec4(0.85f, 0.31f, -0.22f, 0.36f));
    const glm::vec3 ls_aniso(-4.5f, -3.1f, -2.4f);
    constexpr float kCosGraze = 0.12f; // < 0.15 => w_graze = 1.0
    constexpr float kWGate = 0.01f;    // dp = 0 => w_plane_gate = 1.0, ramp = 1.0

    // 1) L_thick FD check above C1 floor (sigma_n > 0.004) and zero-grad below floor.
    {
        const auto [mg, qg, sg, og] = run_kernel(
            pos_on, q_tilt, ls_aniso, 0.0f, kCosGraze, 3, 4.0f, 0.0f, 0.0f, 0.0f);
        constexpr double h = 1.0e-4;
        for (int k = 0; k < 3; ++k) {
            glm::vec3 lp = ls_aniso, lm = ls_aniso;
            lp[k] += static_cast<float>(h);
            lm[k] -= static_cast<float>(h);
            const double fd = (eval_thick_energy(lp, q_tilt, n_tilted, kWGate, 4.0f, 0.010f) -
                               eval_thick_energy(lm, q_tilt, n_tilted, kWGate, 4.0f, 0.010f)) / (2.0 * h);
            EXPECT_NEAR(sg[k], static_cast<float>(fd), std::max(1e-6f, 2e-3f * std::abs(static_cast<float>(fd))));
        }
        for (int k = 0; k < 4; ++k) {
            glm::vec4 qp = q_tilt, qm = q_tilt;
            qp[k] += static_cast<float>(h);
            qm[k] -= static_cast<float>(h);
            const double fd = (eval_thick_energy(ls_aniso, qp, n_tilted, kWGate, 4.0f, 0.010f) -
                               eval_thick_energy(ls_aniso, qm, n_tilted, kWGate, 4.0f, 0.010f)) / (2.0 * h);
            EXPECT_NEAR(qg[k], static_cast<float>(fd), std::max(1e-6f, 2e-3f * std::abs(static_cast<float>(fd))));
        }

        // Below 4mm floor (exp(-6.5) = 0.0015m): scales_grad and quats_grad must vanish.
        const glm::vec3 ls_thin(-6.5f, -6.5f, -6.5f);
        const auto [mg_th, qg_th, sg_th, og_th] = run_kernel(
            pos_on, q_tilt, ls_thin, 0.0f, kCosGraze, 3, 4.0f, 0.0f, 0.0f, 0.0f);
        for (float v : sg_th)
            EXPECT_FLOAT_EQ(v, 0.0f);
        for (float v : qg_th)
            EXPECT_FLOAT_EQ(v, 0.0f);
        (void)mg;
        (void)og;
        (void)mg_th;
        (void)og_th;
    }

    // 2) L_cov FD check on 1D needle AND near-isotropic a == b case (using 0.50 * h_eff, [0.008, 0.030]).
    {
        const float max_n = std::max({std::abs(n_tilted.x), std::abs(n_tilted.y), std::abs(n_tilted.z)});
        const float area_v = (kVoxel * kVoxel) / std::max(max_n, 0.5f);
        const float h_eff = std::sqrt(area_v / 25.0f);
        const float r_cov = std::clamp(0.50f * h_eff, 0.008f, 0.030f);

        const glm::vec3 ls_needle(-5.5f, -5.0f, -2.5f); // exp(-5.5)=0.0041m, exp(-5.0)=0.0067m < r_cov
        const auto [mg1, qg1, sg1, og1] = run_kernel(
            pos_on, q_tilt, ls_needle, 0.0f, kCosGraze, 3, 0.0f, 4.0f, 0.0f, 0.0f);
        constexpr double h = 1.0e-4;
        for (int k = 0; k < 3; ++k) {
            glm::vec3 lp = ls_needle, lm = ls_needle;
            lp[k] += static_cast<float>(h);
            lm[k] -= static_cast<float>(h);
            const double fd = (eval_cov_energy(lp, q_tilt, n_tilted, kWGate, 4.0f, r_cov) -
                               eval_cov_energy(lm, q_tilt, n_tilted, kWGate, 4.0f, r_cov)) / (2.0 * h);
            EXPECT_NEAR(sg1[k], static_cast<float>(fd), std::max(1e-5f, 2e-3f * std::abs(static_cast<float>(fd))));
        }
        (void)mg1;
        (void)qg1;
        (void)og1;

        const glm::vec3 ls_iso(-5.5f, -5.5f, -5.5f);
        const auto [mg2, qg2, sg2, og2] = run_kernel(
            pos_on, q_tilt, ls_iso, 0.0f, kCosGraze, 3, 0.0f, 4.0f, 0.0f, 0.0f);
        for (int k = 0; k < 3; ++k) {
            EXPECT_TRUE(std::isfinite(sg2[k]));
            EXPECT_LT(sg2[k], 0.0f); // pushes isotropic tiny splat outward toward r_cov
        }
        (void)mg2;
        (void)qg2;
        (void)og2;
    }

    // 3) L_op FD check (active below op_floor=0.78, zero above op_floor).
    {
        constexpr float op_raw = 0.0f; // op = 0.5 < 0.78
        const auto [mg, qg, sg, og] = run_kernel(
            pos_on, q_tilt, ls_aniso, op_raw, kCosGraze, 3, 0.0f, 0.0f, 5.0f, 0.0f);
        auto eval_op = [&](const float raw) {
            const double op = 1.0 / (1.0 + std::exp(-static_cast<double>(raw)));
            const double diff = std::max(0.0, 0.78 - op);
            return 0.5 * static_cast<double>(kWGate) * 5.0 * diff * diff;
        };
        constexpr float h = 1.0e-4f;
        const double fd = (eval_op(op_raw + h) - eval_op(op_raw - h)) / (2.0 * h);
        EXPECT_NEAR(og[0], static_cast<float>(fd), 2e-3f * std::abs(static_cast<float>(fd)));

        const auto [mg_hi, qg_hi, sg_hi, og_hi] = run_kernel(
            pos_on, q_tilt, ls_aniso, 2.0f, kCosGraze, 3, 0.0f, 0.0f, 5.0f, 0.0f);
        EXPECT_FLOAT_EQ(og_hi[0], 0.0f);
        (void)mg;
        (void)qg;
        (void)sg;
        (void)mg_hi;
        (void)qg_hi;
        (void)sg_hi;
    }

    // 4) L_plane analytical check outside deadband (0.035m > 0.020m) with fixed w_gate, and zero inside (0.015m).
    {
        constexpr float kDpOut = 0.035f;
        const glm::vec3 pos_out = pos_on + kDpOut * n_tilted;
        const auto [mg_out, qg, sg, og] = run_kernel(
            pos_out, q_tilt, ls_aniso, 0.0f, kCosGraze, 3, 0.0f, 0.0f, 0.0f, 6.0f);
        const float w_plane_gate = std::exp(-0.5f * (kDpOut / 0.04f) * (kDpOut / 0.04f));
        const float expected_mag = kWGate * w_plane_gate * 6.0f * (kDpOut - 0.020f);
        EXPECT_NEAR(mg_out[0], expected_mag * n_tilted.x, 1e-6f);
        EXPECT_NEAR(mg_out[1], expected_mag * n_tilted.y, 1e-6f);
        EXPECT_NEAR(mg_out[2], expected_mag * n_tilted.z, 1e-6f);

        const glm::vec3 pos_in = pos_on + 0.015f * n_tilted;
        const auto [mg_in, qg_i, sg_i, og_i] = run_kernel(
            pos_in, q_tilt, ls_aniso, 0.0f, kCosGraze, 3, 0.0f, 0.0f, 0.0f, 6.0f);
        EXPECT_FLOAT_EQ(mg_in[0], 0.0f);
        EXPECT_FLOAT_EQ(mg_in[1], 0.0f);
        EXPECT_FLOAT_EQ(mg_in[2], 0.0f);
        (void)qg;
        (void)sg;
        (void)og;
        (void)qg_i;
        (void)sg_i;
        (void)og_i;
    }

    // 5) Zero-gradient gates + giant splat guard (s_max > 0.30m must skip L_cov and L_op).
    auto expect_all_zero = [](const auto& tuple_grads) {
        const auto& [mg, qg, sg, og] = tuple_grads;
        for (float v : mg)
            EXPECT_FLOAT_EQ(v, 0.0f);
        for (float v : qg)
            EXPECT_FLOAT_EQ(v, 0.0f);
        for (float v : sg)
            EXPECT_FLOAT_EQ(v, 0.0f);
        for (float v : og)
            EXPECT_FLOAT_EQ(v, 0.0f);
    };
    const glm::vec3 pos_out = pos_on + 0.035f * n_tilted;
    // At cos_inc = 0.36 (> 0.35), grazing terms (w_plane, w_op) vanish while front_thick_scale keeps w_thick active.
    {
        const auto [mg_nf, qg_nf, sg_nf, og_nf] =
            run_kernel(pos_out, q_tilt, ls_aniso, 0.0f, 0.36f, 3, 4.f, 4.f, 5.f, 6.f);
        for (float v : mg_nf)
            EXPECT_FLOAT_EQ(v, 0.0f);
        for (float v : og_nf)
            EXPECT_FLOAT_EQ(v, 0.0f);
        EXPECT_GT(std::abs(qg_nf[0]) + std::abs(qg_nf[1]) + std::abs(qg_nf[2]) + std::abs(qg_nf[3]), 0.0f);
        EXPECT_GT(std::abs(sg_nf[0]) + std::abs(sg_nf[1]) + std::abs(sg_nf[2]), 0.0f);
    }
    expect_all_zero(run_kernel(pos_out, q_tilt, ls_aniso, 0.0f, 0.12f, 0, 4.f, 4.f, 5.f, 6.f));
    expect_all_zero(run_kernel(pos_out, q_tilt, ls_aniso, 0.0f, 0.12f, 3, 4.f, 4.f, 5.f, 6.f, true, 1.0f));
    expect_all_zero(run_kernel(pos_out, q_tilt, ls_aniso, 0.0f, 0.12f, 3, 4.f, 4.f, 5.f, 6.f, false, 0.0f));
    expect_all_zero(run_kernel(pos_out, q_tilt, ls_aniso, -3.0f, 0.12f, 3, 4.f, 4.f, 5.f, 6.f));

    // Giant guard: s_max = exp(-0.5) = 0.6065m > 0.30m -> zero L_cov and zero L_op.
    const glm::vec3 ls_giant(-0.5f, -5.0f, -5.5f);
    const auto [mg_g, qg_g, sg_g, og_g] = run_kernel(
        pos_on, q_tilt, ls_giant, 0.0f, kCosGraze, 3, 0.0f, 4.0f, 5.0f, 0.0f);
    for (float v : sg_g)
        EXPECT_FLOAT_EQ(v, 0.0f);
    EXPECT_FLOAT_EQ(og_g[0], 0.0f);
    (void)mg_g;
    (void)qg_g;
}

TEST(GrazingSurfelPriorTest, FreeSpaceRejectionsSuppressGhostSurfelRegularization) {
    constexpr float kVoxel = 0.25f;
    const uint64_t key = kernels::pack_surfel_voxel_key(0, 0, 0);
    std::vector<uint64_t> t_keys(16, kernels::kEmptySurfelKey);
    std::vector<int32_t> t_vals(16, -1);
    const uint32_t slot = kernels::hash_surfel_key(key) & 15u;
    t_keys[slot] = key;
    t_vals[slot] = 0;

    Tensor t_keys_gpu = Tensor::empty({16}, Device::CUDA, DataType::Int64);
    cudaMemcpy(t_keys_gpu.ptr<int64_t>(), t_keys.data(), 16 * sizeof(uint64_t), cudaMemcpyHostToDevice);
    Tensor t_vals_gpu = Tensor::from_vector(t_vals, {16}, Device::CUDA);
    Tensor centroids = Tensor::from_vector({0.1f, 0.1f, 0.1f}, {1, 3}, Device::CUDA);
    Tensor normals = Tensor::from_vector({0.0f, 1.0f, 0.0f}, {1, 3}, Device::CUDA);
    Tensor las_counts = Tensor::from_vector({20}, {1}, Device::CUDA);
    Tensor live_counts = Tensor::from_vector({20}, {1}, Device::CUDA);
    Tensor max_cos = Tensor::from_vector({0.12f}, {1}, Device::CUDA);

    Tensor means = Tensor::from_vector({0.1f, 0.135f, 0.1f}, {1, 3}, Device::CUDA);
    Tensor quats = Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, Device::CUDA);
    Tensor log_scales = Tensor::from_vector({-3.0f, -5.0f, -3.5f}, {1, 3}, Device::CUDA);
    Tensor op_raw = Tensor::from_vector({0.0f}, {1}, Device::CUDA); // op=0.5 < 0.78

    auto run_trust = [&](const int32_t hits_v, const int32_t rejects_v) {
        Tensor fov_hits = Tensor::from_vector({hits_v}, {1}, Device::CUDA);
        Tensor free_rejects = Tensor::from_vector({rejects_v}, {1}, Device::CUDA);
        Tensor mg = Tensor::zeros({1, 3}, Device::CUDA, DataType::Float32);
        Tensor qg = Tensor::zeros({1, 4}, Device::CUDA, DataType::Float32);
        Tensor sg = Tensor::zeros({1, 3}, Device::CUDA, DataType::Float32);
        Tensor og = Tensor::zeros({1}, Device::CUDA, DataType::Float32);

        kernels::GrazingSurfelRegParams p{};
        p.table_keys = reinterpret_cast<const uint64_t*>(t_keys_gpu.ptr<int64_t>());
        p.table_vals = t_vals_gpu.ptr<int32_t>();
        p.table_mask = 15u;
        p.voxel_size = kVoxel;
        p.centroids = centroids.ptr<float>();
        p.normals = normals.ptr<float>();
        p.las_counts = las_counts.ptr<int32_t>();
        p.live_counts = live_counts.ptr<int32_t>();
        p.fov_hits = fov_hits.ptr<int32_t>();
        p.free_rejects = free_rejects.ptr<int32_t>();
        p.max_cos_inc = max_cos.ptr<float>();
        p.means = means.ptr<float>();
        p.quats = quats.ptr<float>();
        p.log_scales = log_scales.ptr<float>();
        p.opacity_raw = op_raw.ptr<float>();
        p.num_splats = 1;
        p.inv_pixels = 1.0f / 1000.0f;
        p.ramp = 1.0f;
        p.means_grad = mg.ptr<float>();
        p.quats_grad = qg.ptr<float>();
        p.scales_grad = sg.ptr<float>();
        p.opacity_grad = og.ptr<float>();
        kernels::launch_apply_grazing_surfel_regularization(p);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return std::pair{mg.cpu().to_vector(), og.cpu().to_vector()};
    };

    // Ghost surfel: 2 grazing hits vs 15 free-space penetrations -> w_trust == 0 -> all gradients zero.
    const auto [mg_ghost, og_ghost] = run_trust(2, 15);
    EXPECT_FLOAT_EQ(og_ghost[0], 0.0f);
    EXPECT_FLOAT_EQ(mg_ghost[1], 0.0f);

    // Real grazing surfel: 10 hits, 0 rejections -> full opacity floor and plane tether gradients.
    const auto [mg_real, og_real] = run_trust(10, 0);
    EXPECT_LT(og_real[0], 0.0f);
    EXPECT_GT(mg_real[1], 0.0f);
}

TEST(GrazingSurfelPriorTest, RenderedMedianDepthRejectsDriftedSurfelEvenWhenPriorMatchesOrIsZero) {
    constexpr int kW = 64;
    constexpr int kH = 64;
    const Tensor identity_view = Tensor::from_vector({
        1.f, 0.f, 0.f, 0.f,
        0.f, 1.f, 0.f, 0.f,
        0.f, 0.f, 1.f, 0.f,
        0.f, 0.f, 0.f, 1.f
    }, {4, 4}, Device::CUDA);

    // Surfel at (0,0,2) with cos_inc = 0.28 (>= 0.15 required by median-depth rejector).
    const Tensor c_pin = Tensor::from_vector({0.0f, 0.0f, 2.0f}, {1, 3}, Device::CUDA);
    const Tensor n_pin = Tensor::from_vector({0.0f, 0.96f, -0.28f}, {1, 3}, Device::CUDA);

    auto run_med_for = [&](const Tensor& centroids, const Tensor& normals,
                           const Tensor* d_prior, const Tensor& d_med, const Tensor* alpha) {
        const size_t m = centroids.shape()[0];
        Tensor hits = Tensor::zeros({m}, Device::CUDA, DataType::Int32);
        Tensor rejects = Tensor::zeros({m}, Device::CUDA, DataType::Int32);
        Tensor max_cos = Tensor::zeros({m}, Device::CUDA, DataType::Float32);
        kernels::SurfelCameraObsParams obs{};
        obs.viewmat = identity_view.ptr<float>();
        obs.camera_model = ::CameraModelType::PINHOLE;
        obs.fx = 200.0f;
        obs.fy = 200.0f;
        obs.cx = 32.0f;
        obs.cy = 32.0f;
        obs.full_width = kW;
        obs.full_height = kH;
        obs.width = kW;
        obs.height = kH;
        obs.prior_surface_depth = d_prior ? d_prior->ptr<float>() : nullptr;
        obs.rendered_median_depth = d_med.ptr<float>();
        obs.rendered_alpha = alpha ? alpha->ptr<float>() : nullptr;
        kernels::launch_update_surfel_observability(
            m, centroids.ptr<float>(), normals.ptr<float>(), obs,
            hits.ptr<int32_t>(), rejects.ptr<int32_t>(), max_cos.ptr<float>());
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return std::tuple{
            hits.cpu().to_vector_int()[0],
            rejects.cpu().to_vector_int()[0],
            max_cos.cpu().to_vector()[0]};
    };

    const Tensor d_hit = Tensor::full({kH, kW}, 2.0f, Device::CUDA, DataType::Float32);
    const Tensor d_zero = Tensor::full({kH, kW}, 0.0f, Device::CUDA, DataType::Float32);
    const Tensor d_med_behind = Tensor::full({kH, kW}, 2.30f, Device::CUDA, DataType::Float32);
    const Tensor d_med_wall = Tensor::full({kH, kW}, 2.01f, Device::CUDA, DataType::Float32);
    const Tensor d_med_far = Tensor::full({kH, kW}, 5.0f, Device::CUDA, DataType::Float32);
    const Tensor alpha_low = Tensor::full({kH, kW}, 0.60f, Device::CUDA, DataType::Float32);
    const Tensor alpha_hi = Tensor::full({kH, kW}, 0.95f, Device::CUDA, DataType::Float32);

    // Case A: drifted surfel at 2.0m whose drifted prior also says 2.0m, but smooth opaque
    // converged render sees 2.30m behind it -> rendered-depth veto fires FIRST with NO fov_hits
    // so sustained vetoes drive compute_surfel_trust_weight all the way to 0.0.
    const auto [h_case_a, r_case_a, c_case_a] = run_med_for(c_pin, n_pin, &d_hit, d_med_behind, &alpha_hi);
    EXPECT_EQ(h_case_a, 0);
    EXPECT_EQ(r_case_a, 1);
    EXPECT_FLOAT_EQ(c_case_a, 0.0f);
    // Warmup hits (5) followed by 7 rendered-depth vetoes must fully deactivate the drifted surfel.
    EXPECT_FLOAT_EQ(kernels::compute_surfel_trust_weight(5 + 7 * h_case_a, 7 * r_case_a), 0.0f);

    // Case B: LAS hole (d_prior == 0.0) must NOT early-return before rendered median veto.
    const auto [h_case_b, r_case_b, c_case_b] = run_med_for(c_pin, n_pin, &d_zero, d_med_behind, &alpha_hi);
    EXPECT_EQ(h_case_b, 0);
    EXPECT_EQ(r_case_b, 1);
    EXPECT_FLOAT_EQ(c_case_b, 0.0f);

    // Case C: true wall surfel (d_prior == 2.0m, d_med == 2.01m) stays un-rejected and hit.
    const auto [h_case_c, r_case_c, c_case_c] = run_med_for(c_pin, n_pin, &d_hit, d_med_wall, &alpha_hi);
    EXPECT_EQ(h_case_c, 1);
    EXPECT_EQ(r_case_c, 0);
    EXPECT_NEAR(c_case_c, 0.28f, 1e-4f);

    // Case D: non-metric_exact frame (prior_surface_depth == nullptr) with rendered_median_depth:
    // 1) Translucent hole (alpha < 0.85) at 5.0m neither false-rejects nor false-confirms surfel at 2.0m.
    const auto [h_low_a, r_low_a, c_low_a] = run_med_for(c_pin, n_pin, nullptr, d_med_far, &alpha_low);
    EXPECT_EQ(h_low_a, 0);
    EXPECT_EQ(r_low_a, 0);
    EXPECT_FLOAT_EQ(c_low_a, 0.0f);
    // 2) Opaque converged wall behind surfel (alpha >= 0.85) vetoes with 0 fov_hits.
    const auto [h_hi_a, r_hi_a, c_hi_a] = run_med_for(c_pin, n_pin, nullptr, d_med_far, &alpha_hi);
    EXPECT_EQ(h_hi_a, 0);
    EXPECT_EQ(r_hi_a, 1);
    EXPECT_FLOAT_EQ(c_hi_a, 0.0f);
    // 3) Occluded back-room surfel at 6.0m behind opaque 2.0m foreground wall must NOT poison fov_hits or max_cos_inc.
    const Tensor c_occ = Tensor::from_vector({0.0f, 0.0f, 6.0f}, {1, 3}, Device::CUDA);
    const Tensor n_occ = Tensor::from_vector({0.0f, 0.0f, -1.0f}, {1, 3}, Device::CUDA);
    const auto [h_occ, r_occ, c_occ_out] = run_med_for(c_occ, n_occ, nullptr, d_hit, &alpha_hi);
    EXPECT_EQ(h_occ, 0);
    EXPECT_EQ(r_occ, 0);
    EXPECT_FLOAT_EQ(c_occ_out, 0.0f);
    // 4) Unoccluded depth-matched surfel on non-metric_exact frame (z=2.0m, d_med=2.01m) IS hit.
    const auto [h_match, r_match, c_match] = run_med_for(c_pin, n_pin, nullptr, d_med_wall, &alpha_hi);
    EXPECT_EQ(h_match, 1);
    EXPECT_EQ(r_match, 0);
    EXPECT_NEAR(c_match, 0.28f, 1e-4f);
}

TEST(GrazingSurfelPriorTest, FrontFacingSurfelAppliesOnlyThicknessAndSparesSmallDetails) {
    constexpr float kVoxel = 0.25f;
    const uint64_t key = kernels::pack_surfel_voxel_key(0, 0, 0);
    std::vector<uint64_t> t_keys(16, kernels::kEmptySurfelKey);
    std::vector<int32_t> t_vals(16, -1);
    const uint32_t slot = kernels::hash_surfel_key(key) & 15u;
    t_keys[slot] = key;
    t_vals[slot] = 0;

    Tensor t_keys_gpu = Tensor::empty({16}, Device::CUDA, DataType::Int64);
    ASSERT_EQ(cudaMemcpy(t_keys_gpu.ptr<int64_t>(), t_keys.data(), 16 * sizeof(uint64_t), cudaMemcpyHostToDevice),
              cudaSuccess);
    const Tensor t_vals_gpu = Tensor::from_vector(t_vals, {16}, Device::CUDA);
    const Tensor centroids = Tensor::from_vector({0.1f, 0.1f, 0.1f}, {1, 3}, Device::CUDA);
    const Tensor normals = Tensor::from_vector({0.0f, 0.0f, 1.0f}, {1, 3}, Device::CUDA);
    const Tensor counts = Tensor::from_vector({25}, {1}, Device::CUDA);
    const Tensor fov_hits = Tensor::from_vector({10}, {1}, Device::CUDA);
    const Tensor max_cos = Tensor::from_vector({0.90f}, {1}, Device::CUDA);

    // Splat 0: wide thin disc tilted 45 deg off the Z-plane (s = [0.05, 0.05, 0.002])
    // Splat 1: small isotropic detail splat (s = [0.003, 0.003, 0.003] <= sigma_n_floor=0.004)
    const float c22 = std::cos(0.39269908f);
    const float s22 = std::sin(0.39269908f);
    const Tensor means = Tensor::from_vector({
        0.1f, 0.1f, 0.135f, // 3.5 cm off plane (> plane_deadband = 2.0 cm)
        0.1f, 0.1f, 0.135f
    }, {2, 3}, Device::CUDA);
    const Tensor quats = Tensor::from_vector({
        c22, s22, 0.0f, 0.0f,
        c22, s22, 0.0f, 0.0f
    }, {2, 4}, Device::CUDA);
    const Tensor log_scales = Tensor::from_vector({
        std::log(0.05f), std::log(0.05f), std::log(0.002f),
        std::log(0.003f), std::log(0.003f), std::log(0.003f)
    }, {2, 3}, Device::CUDA);
    const Tensor op_raw = Tensor::from_vector({0.0f, 0.0f}, {2}, Device::CUDA); // op = 0.5 < op_floor = 0.78

    Tensor mg = Tensor::zeros({2, 3}, Device::CUDA);
    Tensor qg = Tensor::zeros({2, 4}, Device::CUDA);
    Tensor sg = Tensor::zeros({2, 3}, Device::CUDA);
    Tensor og = Tensor::zeros({2}, Device::CUDA);

    kernels::GrazingSurfelRegParams p{};
    p.table_keys = reinterpret_cast<const uint64_t*>(t_keys_gpu.ptr<int64_t>());
    p.table_vals = t_vals_gpu.ptr<int32_t>();
    p.table_mask = 15u;
    p.voxel_size = kVoxel;
    p.centroids = centroids.ptr<float>();
    p.normals = normals.ptr<float>();
    p.las_counts = counts.ptr<int32_t>();
    p.live_counts = counts.ptr<int32_t>();
    p.fov_hits = fov_hits.ptr<int32_t>();
    p.max_cos_inc = max_cos.ptr<float>();
    p.means = means.ptr<float>();
    p.quats = quats.ptr<float>();
    p.log_scales = log_scales.ptr<float>();
    p.opacity_raw = op_raw.ptr<float>();
    p.num_splats = 2;
    p.inv_pixels = 0.01f;
    p.ramp = 1.0f;
    p.means_grad = mg.ptr<float>();
    p.quats_grad = qg.ptr<float>();
    p.scales_grad = sg.ptr<float>();
    p.opacity_grad = og.ptr<float>();

    kernels::launch_apply_grazing_surfel_regularization(p);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto mg_v = mg.cpu().to_vector();
    const auto qg_v = qg.cpu().to_vector();
    const auto sg_v = sg.cpu().to_vector();
    const auto og_v = og.cpu().to_vector();

    // Tilted wide disc gets strong rotation & scale thickness regularization, zero plane/opacity grad.
    EXPECT_GT(std::abs(qg_v[0]) + std::abs(qg_v[1]) + std::abs(qg_v[2]) + std::abs(qg_v[3]), 1e-4f);
    EXPECT_GT(std::abs(sg_v[0]) + std::abs(sg_v[1]) + std::abs(sg_v[2]), 1e-4f);
    for (int k = 0; k < 6; ++k) {
        EXPECT_FLOAT_EQ(mg_v[k], 0.0f);
    }
    EXPECT_FLOAT_EQ(og_v[0], 0.0f);
    EXPECT_FLOAT_EQ(og_v[1], 0.0f);

    // Small 3mm detail splat stays strictly untouched (zero rotation and scale grads).
    for (int k = 0; k < 4; ++k) {
        EXPECT_FLOAT_EQ(qg_v[4 + k], 0.0f);
    }
    for (int k = 0; k < 3; ++k) {
        EXPECT_FLOAT_EQ(sg_v[3 + k], 0.0f);
    }
}

namespace {

    struct RefVoxelAccum {
        double p0x = 0.0, p0y = 0.0, p0z = 0.0;
        double sx = 0.0, sy = 0.0, sz = 0.0;
        double sxx = 0.0, sxy = 0.0, sxz = 0.0;
        double syy = 0.0, syz = 0.0, szz = 0.0;
        int32_t count = 0;
    };

    struct RefSurfel {
        uint64_t key = 0;
        std::array<float, 3> centroid{};
        std::array<float, 3> normal{};
        int32_t count = 0;
    };

    void ref_jacobi_eigen_3x3(double A[3][3], std::array<double, 3>& evals, double V[3][3]) noexcept {
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                V[r][c] = (r == c) ? 1.0 : 0.0;
            }
        }
        for (int iter = 0; iter < 48; ++iter) {
            int p = 0, q = 1;
            double max_off = std::abs(A[0][1]);
            if (std::abs(A[0][2]) > max_off) {
                max_off = std::abs(A[0][2]);
                p = 0;
                q = 2;
            }
            if (std::abs(A[1][2]) > max_off) {
                max_off = std::abs(A[1][2]);
                p = 1;
                q = 2;
            }
            if (max_off < 1.0e-15) {
                break;
            }
            const double app = A[p][p], aqq = A[q][q], apq = A[p][q];
            const double tau = (aqq - app) / (2.0 * apq);
            const double t = (tau >= 0.0)
                                 ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                 : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
            const double c = 1.0 / std::sqrt(1.0 + t * t);
            const double s = t * c;
            A[p][p] = app - t * apq;
            A[q][q] = aqq + t * apq;
            A[p][q] = 0.0;
            A[q][p] = 0.0;
            const int r = 3 - p - q;
            const double arp = A[r][p], arq = A[r][q];
            A[r][p] = c * arp - s * arq;
            A[p][r] = A[r][p];
            A[r][q] = s * arp + c * arq;
            A[q][r] = A[r][q];
            for (int i = 0; i < 3; ++i) {
                const double vip = V[i][p], viq = V[i][q];
                V[i][p] = c * vip - s * viq;
                V[i][q] = s * vip + c * viq;
            }
        }
        std::array<int, 3> order = {0, 1, 2};
        std::array<double, 3> raw_evals = {
            std::max(0.0, A[0][0]),
            std::max(0.0, A[1][1]),
            std::max(0.0, A[2][2]),
        };
        std::ranges::sort(order, [&](const int a, const int b) {
            return raw_evals[a] < raw_evals[b];
        });
        double V_sorted[3][3]{};
        for (int col = 0; col < 3; ++col) {
            const int src = order[col];
            evals[col] = raw_evals[src];
            for (int row = 0; row < 3; ++row) {
                V_sorted[row][col] = V[row][src];
            }
        }
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                V[row][col] = V_sorted[row][col];
            }
        }
    }

    [[nodiscard]] bool ref_inside_any_capsule(
        const double px,
        const double py,
        const double pz,
        const std::vector<float>& caps,
        const size_t num_caps) noexcept {
        for (size_t k = 0; k < num_caps; ++k) {
            const float* const c = caps.data() + k * 8;
            const double ax = c[0], ay = c[1], az = c[2], r_sq = c[3];
            const double bx = c[4], by = c[5], bz = c[6];
            const double abx = bx - ax, aby = by - ay, abz = bz - az;
            const double apx = px - ax, apy = py - ay, apz = pz - az;
            const double ab_len_sq = abx * abx + aby * aby + abz * abz;
            double t = 0.0;
            if (ab_len_sq > 1.0e-12) {
                t = std::clamp((apx * abx + apy * aby + apz * abz) / ab_len_sq, 0.0, 1.0);
            }
            const double dx = apx - t * abx;
            const double dy = apy - t * aby;
            const double dz = apz - t * abz;
            if (dx * dx + dy * dy + dz * dz <= r_sq) {
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] std::vector<RefSurfel> build_reference_surfels(
        const std::vector<float>& pts,
        const size_t num_pts,
        const TrainingCropBoxGeometry& cropbox,
        const std::vector<float>& caps,
        const size_t num_caps,
        const float voxel_size) {
        const double inv_v = 1.0 / static_cast<double>(voxel_size);
        std::unordered_map<uint64_t, RefVoxelAccum> voxels;
        for (size_t i = 0; i < num_pts; ++i) {
            const float fx = pts[i * 3 + 0];
            const float fy = pts[i * 3 + 1];
            const float fz = pts[i * 3 + 2];
            if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(fz)) {
                continue;
            }
            const glm::vec3 local_pt =
                glm::vec3(cropbox.model_to_cropbox * glm::vec4(fx, fy, fz, 1.0f));
            bool inside = geosun::splat::training::training_crop_region_contains(cropbox, local_pt);
            if (cropbox.inverse) {
                inside = !inside;
            }
            if (!inside) {
                continue;
            }
            const double px = static_cast<double>(fx);
            const double py = static_cast<double>(fy);
            const double pz = static_cast<double>(fz);
            if (ref_inside_any_capsule(px, py, pz, caps, num_caps)) {
                continue;
            }
            const int64_t ix = static_cast<int64_t>(std::floor(px * inv_v));
            const int64_t iy = static_cast<int64_t>(std::floor(py * inv_v));
            const int64_t iz = static_cast<int64_t>(std::floor(pz * inv_v));
            const uint64_t key = kernels::pack_surfel_voxel_key(ix, iy, iz);
            if (key == kernels::kEmptySurfelKey) {
                continue;
            }
            auto [it, inserted] = voxels.try_emplace(key);
            RefVoxelAccum& acc = it->second;
            if (inserted) {
                acc.p0x = px;
                acc.p0y = py;
                acc.p0z = pz;
            }
            const double dx = px - acc.p0x;
            const double dy = py - acc.p0y;
            const double dz = pz - acc.p0z;
            acc.sx += dx;
            acc.sy += dy;
            acc.sz += dz;
            acc.sxx += dx * dx;
            acc.sxy += dx * dy;
            acc.sxz += dx * dz;
            acc.syy += dy * dy;
            acc.syz += dy * dz;
            acc.szz += dz * dz;
            ++acc.count;
        }

        std::vector<std::pair<uint64_t, RefVoxelAccum>> sorted_voxels;
        sorted_voxels.reserve(voxels.size());
        for (const auto& [key, acc] : voxels) {
            if (acc.count >= 5) {
                sorted_voxels.emplace_back(key, acc);
            }
        }
        std::sort(sorted_voxels.begin(), sorted_voxels.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        std::vector<RefSurfel> raw;
        for (const auto& [key, acc] : sorted_voxels) {
            const double inv_n = 1.0 / static_cast<double>(acc.count);
            const double mx = acc.sx * inv_n;
            const double my = acc.sy * inv_n;
            const double mz = acc.sz * inv_n;
            double cov[3][3] = {
                {acc.sxx * inv_n - mx * mx, acc.sxy * inv_n - mx * my, acc.sxz * inv_n - mx * mz},
                {acc.sxy * inv_n - mx * my, acc.syy * inv_n - my * my, acc.syz * inv_n - my * mz},
                {acc.sxz * inv_n - mx * mz, acc.syz * inv_n - my * mz, acc.szz * inv_n - mz * mz},
            };
            std::array<double, 3> evals{};
            double V[3][3]{};
            ref_jacobi_eigen_3x3(cov, evals, V);
            const double l0 = evals[0], l1 = evals[1], l2 = evals[2];
            if (!(l1 > 1.0e-8) || !(l2 > 1.0e-8)) {
                continue;
            }
            if ((l0 / l1) >= 0.04 || (l1 / l2) <= 0.25 || std::sqrt(l1) < 0.015) {
                continue;
            }
            double nx = V[0][0], ny = V[1][0], nz = V[2][0];
            const double n_len = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (!(n_len > 1.0e-12) || !std::isfinite(n_len)) {
                continue;
            }
            nx /= n_len;
            ny /= n_len;
            nz /= n_len;
            double dom = nx;
            if (std::abs(ny) > std::abs(dom)) {
                dom = ny;
            }
            if (std::abs(nz) > std::abs(dom)) {
                dom = nz;
            }
            if (dom < 0.0) {
                nx = -nx;
                ny = -ny;
                nz = -nz;
            }
            RefSurfel s{};
            s.key = key;
            s.centroid = {static_cast<float>(acc.p0x + mx),
                          static_cast<float>(acc.p0y + my),
                          static_cast<float>(acc.p0z + mz)};
            s.normal = {static_cast<float>(nx), static_cast<float>(ny), static_cast<float>(nz)};
            s.count = acc.count;
            raw.push_back(s);
        }

        std::unordered_map<uint64_t, size_t> raw_by_key;
        raw_by_key.reserve(raw.size() * 2 + 16);
        for (size_t i = 0; i < raw.size(); ++i) {
            raw_by_key.emplace(raw[i].key, i);
        }
        const float max_plane_gap = 0.24f * voxel_size;
        std::vector<RefSurfel> out;
        out.reserve(raw.size());
        for (const auto& r : raw) {
            int64_t ix = 0, iy = 0, iz = 0;
            kernels::unpack_surfel_voxel_key(r.key, ix, iy, iz);
            bool supported = false;
            for (int dz = -1; dz <= 1 && !supported; ++dz) {
                for (int dy = -1; dy <= 1 && !supported; ++dy) {
                    for (int dx = -1; dx <= 1 && !supported; ++dx) {
                        if (dx == 0 && dy == 0 && dz == 0) {
                            continue;
                        }
                        const uint64_t nk = kernels::pack_surfel_voxel_key(ix + dx, iy + dy, iz + dz);
                        const auto it = raw_by_key.find(nk);
                        if (it == raw_by_key.end()) {
                            continue;
                        }
                        const auto& nb = raw[it->second];
                        const float ndot = std::abs(
                            r.normal[0] * nb.normal[0] + r.normal[1] * nb.normal[1] + r.normal[2] * nb.normal[2]);
                        if (ndot >= 0.90f) {
                            const float dvx = nb.centroid[0] - r.centroid[0];
                            const float dvy = nb.centroid[1] - r.centroid[1];
                            const float dvz = nb.centroid[2] - r.centroid[2];
                            const float gap_a = std::abs(dvx * r.normal[0] + dvy * r.normal[1] + dvz * r.normal[2]);
                            const float gap_b = std::abs(dvx * nb.normal[0] + dvy * nb.normal[1] + dvz * nb.normal[2]);
                            if (gap_a <= max_plane_gap && gap_b <= max_plane_gap) {
                                supported = true;
                            }
                        }
                    }
                }
            }
            if (supported) {
                out.push_back(r);
            }
        }
        return out;
    }

} // namespace

TEST(GrazingSurfelPriorTest, ParallelBuildDeterministicAndMatchesExactCapsuleFiltering) {
    constexpr float kVoxelSize = 0.25f;
    constexpr size_t kNumPoints = 100000;
    constexpr size_t kNumCapsules = 256;

    std::mt19937 rng(20261219u);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::uniform_real_distribution<float> jitter(-0.002f, 0.002f);

    std::vector<float> pts;
    pts.reserve(kNumPoints * 3);
    auto push_pt = [&](const float x, const float y, const float z) {
        if (pts.size() < kNumPoints * 3) {
            pts.push_back(x);
            pts.push_back(y);
            pts.push_back(z);
        }
    };

    // 1) Multi-plane dense patches (floor z=0, wall x=0.12, wall y=0.12, tilted plane z=0.4x+0.2y+1.0).
    // Include patches both inside and outside the global capsule AABB [0.2..9.5].
    for (int vx = 0; vx < 64 && pts.size() < 35000 * 3; ++vx) {
        for (int vy = 0; vy < 40 && pts.size() < 35000 * 3; ++vy) {
            const float bx = 0.02f + 0.25f * static_cast<float>(vx);
            const float by = 0.02f + 0.25f * static_cast<float>(vy);
            for (int sy = 0; sy < 3; ++sy) {
                for (int sx = 0; sx < 3; ++sx) {
                    push_pt(bx + 0.06f * sx + jitter(rng), by + 0.06f * sy + jitter(rng), 0.0f);
                }
            }
        }
    }
    for (int vy = 0; vy < 40 && pts.size() < 55000 * 3; ++vy) {
        for (int vz = 1; vz < 24 && pts.size() < 55000 * 3; ++vz) {
            const float by = 0.02f + 0.25f * static_cast<float>(vy);
            const float bz = 0.02f + 0.25f * static_cast<float>(vz);
            for (int sz = 0; sz < 3; ++sz) {
                for (int sy = 0; sy < 3; ++sy) {
                    push_pt(0.12f, by + 0.06f * sy + jitter(rng), bz + 0.06f * sz + jitter(rng));
                }
            }
        }
    }
    for (int vx = 1; vx < 56 && pts.size() < 75000 * 3; ++vx) {
        for (int vz = 1; vz < 20 && pts.size() < 75000 * 3; ++vz) {
            const float bx = 0.02f + 0.25f * static_cast<float>(vx);
            const float bz = 0.02f + 0.25f * static_cast<float>(vz);
            for (int sz = 0; sz < 3; ++sz) {
                for (int sx = 0; sx < 3; ++sx) {
                    const float px = bx + 0.06f * sx;
                    const float py = 1.0f + 0.05f * sz;
                    const float pz = 0.4f * px + 0.2f * py + 1.0f + (bz - 0.02f) * 0.0f;
                    push_pt(px + jitter(rng), py + jitter(rng), pz);
                }
            }
        }
    }

    // 2) Boundary noise near voxel edges (0.25 * k +/- 1e-4), 3D isotropic blobs, outside-cropbox points, and NaNs/Infs.
    for (int i = 0; i < 4000; ++i) {
        const float gx = 0.25f * static_cast<float>(i % 40) + ((i % 2 == 0) ? 1.0e-4f : -1.0e-4f);
        const float gy = 0.25f * static_cast<float>((i / 40) % 20) + 0.12f;
        const float gz = 2.0f + 0.05f * (u01(rng) - 0.5f);
        push_pt(gx, gy, gz);
    }
    for (int i = 0; i < 4000; ++i) {
        // Points outside cropbox (x > 20.0).
        push_pt(22.0f + 3.0f * u01(rng), 2.0f * u01(rng), 0.0f);
    }
    for (int i = 0; i < 500; ++i) {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        push_pt((i % 3 == 0) ? qnan : 1.0f, (i % 3 == 1) ? inf : 2.0f, (i % 3 == 2) ? -inf : 0.0f);
    }
    // Fill remaining points up to exact 100,000 with isotropic 3D noise + additional planar patches.
    while (pts.size() < kNumPoints * 3) {
        const size_t idx = pts.size() / 3;
        const float x = 10.0f + 5.0f * u01(rng);
        const float y = 5.0f + 5.0f * u01(rng);
        const float z = (idx % 4 == 0) ? 3.5f : (0.5f + 1.5f * u01(rng));
        push_pt(x, y, z);
    }
    ASSERT_EQ(pts.size(), kNumPoints * 3);

    // 256 capsules concentrated in [0.5..9.0] so some planes are inside capsules, some inside AABB-corner but outside capsule,
    // and planes at x > 10 are outside the global capsule AABB.
    std::vector<float> caps(kNumCapsules * 8, 0.0f);
    for (size_t k = 0; k < kNumCapsules; ++k) {
        const float ax = 0.6f + 0.35f * static_cast<float>(k % 24);
        const float ay = 0.6f + 0.80f * static_cast<float>((k / 24) % 10);
        const float az = (k % 5 == 0) ? -0.15f : (0.25f + 0.3f * static_cast<float>(k % 6));
        const bool degenerate = (k == kNumCapsules - 1);
        const float bx = degenerate ? ax : (ax + 0.45f);
        const float by = degenerate ? ay : (ay + 0.25f);
        const float bz = degenerate ? az : (az + 0.35f);
        const float r = (k % 17 == 0) ? 0.0f : (0.18f + 0.04f * static_cast<float>(k % 8));
        caps[k * 8 + 0] = ax;
        caps[k * 8 + 1] = ay;
        caps[k * 8 + 2] = az;
        caps[k * 8 + 3] = r * r;
        caps[k * 8 + 4] = bx;
        caps[k * 8 + 5] = by;
        caps[k * 8 + 6] = bz;
        caps[k * 8 + 7] = 0.0f;
    }

    TrainingCropBoxGeometry cropbox{};
    cropbox.min = glm::vec3(-1.0f, -1.0f, -1.0f);
    cropbox.max = glm::vec3(18.0f, 18.0f, 8.0f);
    cropbox.world_to_cropbox = glm::mat4(1.0f);
    cropbox.model_to_cropbox = glm::mat4(1.0f);
    cropbox.inverse = false;

    const auto ref_surfels = build_reference_surfels(
        pts, kNumPoints, cropbox, caps, kNumCapsules, kVoxelSize);
    ASSERT_GT(ref_surfels.size(), 50u);

    const Tensor means_gpu = Tensor::from_vector(pts, {kNumPoints, 3}, Device::CUDA);
    const Tensor caps_gpu = Tensor::from_vector(caps, {kNumCapsules, 8}, Device::CUDA);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    GrazingSurfelPrior gsp1;
    const auto t1_start = std::chrono::steady_clock::now();
    ASSERT_TRUE(gsp1.build_from_initial_points(means_gpu, cropbox, caps_gpu, kVoxelSize));
    const double ms1 = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t1_start)
                           .count();

    GrazingSurfelPrior gsp2;
    const auto t2_start = std::chrono::steady_clock::now();
    ASSERT_TRUE(gsp2.build_from_initial_points(means_gpu, cropbox, caps_gpu, kVoxelSize));
    const double ms2 = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t2_start)
                           .count();

    std::cout << "[Timing] GrazingSurfelPrior::build_from_initial_points (100k pts, 256 caps): "
              << "run1=" << ms1 << " ms, run2=" << ms2 << " ms, surfels=" << gsp1.num_surfels()
              << "\n";

    // Exact deterministic equality across repeated runs.
    ASSERT_EQ(gsp1.num_surfels(), gsp2.num_surfels());
    const auto c1 = gsp1.centroids().cpu().to_vector();
    const auto c2 = gsp2.centroids().cpu().to_vector();
    const auto n1 = gsp1.normals().cpu().to_vector();
    const auto n2 = gsp2.normals().cpu().to_vector();
    const auto cnt1 = gsp1.las_counts().cpu().to_vector_int();
    const auto cnt2 = gsp2.las_counts().cpu().to_vector_int();
    const auto tv1 = gsp1.table_vals().cpu().to_vector_int();
    const auto tv2 = gsp2.table_vals().cpu().to_vector_int();
    std::vector<uint64_t> tk1(gsp1.table_keys().numel());
    std::vector<uint64_t> tk2(gsp2.table_keys().numel());
    ASSERT_EQ(cudaMemcpy(tk1.data(), gsp1.table_keys().ptr<int64_t>(),
                         tk1.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(tk2.data(), gsp2.table_keys().ptr<int64_t>(),
                         tk2.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost),
              cudaSuccess);

    EXPECT_EQ(c1, c2);
    EXPECT_EQ(n1, n2);
    EXPECT_EQ(cnt1, cnt2);
    EXPECT_EQ(tk1, tk2);
    EXPECT_EQ(tv1, tv2);

    // Exact parity and deterministic key-ascending order against direct brute-force reference.
    ASSERT_EQ(gsp1.num_surfels(), ref_surfels.size());
    const uint32_t mask = gsp1.table_mask();
    for (size_t i = 0; i < ref_surfels.size(); ++i) {
        const auto& r = ref_surfels[i];
        uint32_t slot = kernels::hash_surfel_key(r.key) & mask;
        int32_t val = -1;
        while (tk1[slot] != kernels::kEmptySurfelKey) {
            if (tk1[slot] == r.key) {
                val = tv1[slot];
                break;
            }
            slot = (slot + 1u) & mask;
        }
        ASSERT_EQ(val, static_cast<int32_t>(i)) << "Surfel order/key mismatch at index " << i;
        EXPECT_EQ(cnt1[i], r.count);
        for (int d = 0; d < 3; ++d) {
            EXPECT_NEAR(c1[3 * i + d], r.centroid[d], 1.0e-5f);
            EXPECT_NEAR(n1[3 * i + d], r.normal[d], 1.0e-5f);
        }
    }

    EXPECT_LT(ms1, 500.0);
    EXPECT_LT(ms2, 500.0);
}

TEST(GrazingSurfelPriorTest, IsolatedStrayVoxelRejectedWhileSparseCoplanarPlaneKept) {
    std::vector<float> pts;
    auto push_pt = [&](const float x, const float y, const float z) {
        pts.push_back(x);
        pts.push_back(y);
        pts.push_back(z);
    };

    // 1) Sparse 2x2 coplanar floor (only 9 pts per 0.25m voxel) -> ALL 4 surfels MUST be kept.
    for (int vy = 0; vy < 2; ++vy) {
        for (int vx = 0; vx < 2; ++vx) {
            for (int sy = 0; sy < 3; ++sy) {
                for (int sx = 0; sx < 3; ++sx) {
                    push_pt(0.25f * vx + 0.03f + 0.08f * sx,
                            0.25f * vy + 0.03f + 0.08f * sy,
                            0.0f);
                }
            }
        }
    }

    // 2) Isolated 7-point floating LiDAR noise cluster in mid-air (exact Arm1 failure geometry) -> REJECTED.
    push_pt(-10.395f, 0.822f, 0.863f);
    push_pt(-10.322f, 0.815f, 0.866f);
    push_pt(-10.264f, 0.947f, 0.862f);
    push_pt(-10.262f, 0.808f, 0.857f);
    push_pt(-10.267f, 0.834f, 0.870f);
    push_pt(-10.258f, 0.785f, 0.845f);
    push_pt(-10.282f, 0.875f, 0.863f);

    // 3) Isolated 25-point standalone floating patch with zero coplanar neighbors -> REJECTED.
    for (int iy = 0; iy < 5; ++iy) {
        for (int ix = 0; ix < 5; ++ix) {
            push_pt(2.02f + 0.05f * ix, 2.02f + 0.05f * iy, 1.50f);
        }
    }

    const Tensor means_gpu = Tensor::from_vector(pts, {pts.size() / 3, 3}, Device::CUDA);
    GrazingSurfelPrior gsp;
    ASSERT_TRUE(gsp.build_from_initial_points(means_gpu, std::nullopt, Tensor{}, 0.25f));
    EXPECT_EQ(gsp.num_surfels(), 4u);
}

TEST(GrazingSurfelPriorTest, VoxelKeyRoundTripTrustGateAndTangentialReach) {
    // 1) Bit-exact pack/unpack round-trip across negative and boundary voxel coordinates.
    const std::array<std::array<int64_t, 3>, 4> test_coords = {{
        {-42, 3, 3},
        {-1000, 0, -512},
        {-kernels::kSurfelCoordBias, kernels::kSurfelCoordBias - 1, 0},
        {kernels::kSurfelCoordBias - 1, -kernels::kSurfelCoordBias, 12345},
    }};
    for (const auto& c : test_coords) {
        const uint64_t key = kernels::pack_surfel_voxel_key(c[0], c[1], c[2]);
        ASSERT_NE(key, kernels::kEmptySurfelKey);
        int64_t ix = 0, iy = 0, iz = 0;
        kernels::unpack_surfel_voxel_key(key, ix, iy, iz);
        EXPECT_EQ(ix, c[0]);
        EXPECT_EQ(iy, c[1]);
        EXPECT_EQ(iz, c[2]);
    }

    // 2) Tightened rejection penalty (4.0 * r) vetoes phantom surfels (13 hits vs 6 penetrations -> 0.0),
    //    while leaving zero-rejection surfels (including sparse 1-hit far surfels!) and noisy real surfels intact.
    EXPECT_FLOAT_EQ(kernels::compute_surfel_trust_weight(13, 6), 0.0f);
    EXPECT_GT(kernels::compute_surfel_trust_weight(1, 0), 0.35f);
    EXPECT_FLOAT_EQ(kernels::compute_surfel_trust_weight(3, 0), 1.0f);
    EXPECT_FLOAT_EQ(kernels::compute_surfel_trust_weight(20, 1), 1.0f);

    // 3) Tightened tangential reach (0.75 * V = 0.1875m): splat at 0.22m stays untouched while
    //    splat at 0.15m across the voxel boundary still receives grazing regularization.
    constexpr float kVoxel = 0.25f;
    const uint64_t key = kernels::pack_surfel_voxel_key(0, 0, 0);
    std::vector<uint64_t> t_keys(16, kernels::kEmptySurfelKey);
    std::vector<int32_t> t_vals(16, -1);
    const uint32_t slot = kernels::hash_surfel_key(key) & 15u;
    t_keys[slot] = key;
    t_vals[slot] = 0;

    Tensor t_keys_gpu = Tensor::empty({16}, Device::CUDA, DataType::Int64);
    ASSERT_EQ(cudaMemcpy(t_keys_gpu.ptr<int64_t>(), t_keys.data(), 16 * sizeof(uint64_t), cudaMemcpyHostToDevice),
              cudaSuccess);
    const Tensor t_vals_gpu = Tensor::from_vector(t_vals, {16}, Device::CUDA);
    const Tensor centroids = Tensor::from_vector({0.125f, 0.125f, 0.125f}, {1, 3}, Device::CUDA);
    const Tensor normals = Tensor::from_vector({0.0f, 0.0f, 1.0f}, {1, 3}, Device::CUDA);
    const Tensor counts = Tensor::from_vector({25}, {1}, Device::CUDA);
    const Tensor fov_hits = Tensor::from_vector({10}, {1}, Device::CUDA);
    const Tensor free_rej = Tensor::from_vector({0}, {1}, Device::CUDA);
    const Tensor cos_inc = Tensor::from_vector({0.12f}, {1}, Device::CUDA);

    // Splat 0: r_tang = 0.15m (< 0.1875m) -> regularized; Splat 1: r_tang = 0.22m (> 0.1875m) -> untouched.
    const Tensor means = Tensor::from_vector({
        0.275f, 0.125f, 0.125f,
        0.345f, 0.125f, 0.125f
    }, {2, 3}, Device::CUDA);
    const Tensor quats = Tensor::from_vector({
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f
    }, {2, 4}, Device::CUDA);
    const Tensor log_scales = Tensor::from_vector({
        -5.0f, -5.0f, -5.0f,
        -5.0f, -5.0f, -5.0f
    }, {2, 3}, Device::CUDA);
    const Tensor op_raw = Tensor::from_vector({0.0f, 0.0f}, {2}, Device::CUDA);

    Tensor og = Tensor::zeros({2}, Device::CUDA);
    kernels::GrazingSurfelRegParams p{};
    p.table_keys = reinterpret_cast<const uint64_t*>(t_keys_gpu.ptr<int64_t>());
    p.table_vals = t_vals_gpu.ptr<int32_t>();
    p.table_mask = 15u;
    p.voxel_size = kVoxel;
    p.centroids = centroids.ptr<float>();
    p.normals = normals.ptr<float>();
    p.las_counts = counts.ptr<int32_t>();
    p.live_counts = counts.ptr<int32_t>();
    p.fov_hits = fov_hits.ptr<int32_t>();
    p.free_rejects = free_rej.ptr<int32_t>();
    p.max_cos_inc = cos_inc.ptr<float>();
    p.means = means.ptr<float>();
    p.quats = quats.ptr<float>();
    p.log_scales = log_scales.ptr<float>();
    p.opacity_raw = op_raw.ptr<float>();
    p.num_splats = 2;
    p.inv_pixels = 0.01f;
    p.ramp = 1.0f;
    p.opacity_grad = og.ptr<float>();

    kernels::launch_apply_grazing_surfel_regularization(p);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto og_v = og.cpu().to_vector();
    EXPECT_LT(og_v[0], -1e-4f);
    EXPECT_FLOAT_EQ(og_v[1], 0.0f);
}
