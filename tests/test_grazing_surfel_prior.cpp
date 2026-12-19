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

#include <cmath>
#include <optional>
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

    // 1) Planar patch A inside voxel (0, 0, 0) at Z = 0 -> ACCEPTED.
    for (int iy = 0; iy < 5; ++iy) {
        for (int ix = 0; ix < 5; ++ix) {
            push_pt(0.02f + 0.05f * ix, 0.02f + 0.05f * iy, 0.0f);
        }
    }

    // 2) Planar boundary patch B inside voxel (2, 0, 0) at x in [0.51, 0.71], Z = 0 -> ACCEPTED.
    for (int iy = 0; iy < 5; ++iy) {
        for (int ix = 0; ix < 5; ++ix) {
            push_pt(0.51f + 0.05f * ix, 0.02f + 0.05f * iy, 0.0f);
        }
    }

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
    EXPECT_EQ(gsp.num_surfels(), 2u);

    const auto normals = gsp.normals().cpu().to_vector();
    for (size_t s = 0; s < 2; ++s) {
        EXPECT_NEAR(std::abs(normals[3 * s + 0]), 0.0f, 1e-5f);
        EXPECT_NEAR(std::abs(normals[3 * s + 1]), 0.0f, 1e-5f);
        EXPECT_NEAR(std::abs(normals[3 * s + 2]), 1.0f, 1e-5f);
    }

    // Mark both surfels observed at grazing angle so regularization runs.
    Tensor fov_hits = Tensor::from_vector({4, 4}, {2}, Device::CUDA);
    Tensor max_cos = Tensor::from_vector({0.20f, 0.20f}, {2}, Device::CUDA);
    ASSERT_EQ(cudaMemcpy(const_cast<Tensor&>(gsp.fov_hits()).ptr<int32_t>(),
                         fov_hits.ptr<int32_t>(), 2 * sizeof(int32_t), cudaMemcpyDeviceToDevice),
              cudaSuccess);
    ASSERT_EQ(cudaMemcpy(const_cast<Tensor&>(gsp.max_cos_inc()).ptr<float>(),
                         max_cos.ptr<float>(), 2 * sizeof(float), cudaMemcpyDeviceToDevice),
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
    EXPECT_EQ(live_counts[0] + live_counts[1], 0);

    // Apply regularization: splat 0 MUST receive plane tether via 2x2x2 dual-grid lookup from patch B.
    Tensor means_grad = Tensor::zeros({3, 3}, Device::CUDA);
    Tensor quats_grad = Tensor::zeros({3, 4}, Device::CUDA);
    Tensor scales_grad = Tensor::zeros({3, 3}, Device::CUDA);
    Tensor opacity_grad = Tensor::zeros({3}, Device::CUDA);

    gsp.apply_regularization(
        model, nullptr, nullptr, nullptr,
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
                          bool is_frozen = false,
                          float blend_peak_val = 1.0f) {
        const Tensor fov_gpu = Tensor::from_vector({fov_hit}, {1}, Device::CUDA);
        const Tensor cos_gpu = Tensor::from_vector({cos_inc}, {1}, Device::CUDA);
        const Tensor m_gpu = Tensor::from_vector({pos.x, pos.y, pos.z}, {1, 3}, Device::CUDA);
        const Tensor q_gpu = Tensor::from_vector({quat.x, quat.y, quat.z, quat.w}, {1, 4}, Device::CUDA);
        const Tensor s_gpu = Tensor::from_vector({ls.x, ls.y, ls.z}, {1, 3}, Device::CUDA);
        const Tensor o_gpu = Tensor::from_vector({op_raw}, {1}, Device::CUDA);
        const Tensor bp_gpu = Tensor::from_vector({blend_peak_val}, {1}, Device::CUDA);
        const Tensor del_gpu = Tensor::from_vector(std::vector<bool>{is_deleted}, {1}, Device::CUDA);
        const Tensor frz_gpu = Tensor::from_vector(std::vector<bool>{is_frozen}, {1}, Device::CUDA);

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
        p.frozen_mask = frz_gpu.ptr<bool>();
        p.frozen_n = 1;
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
    expect_all_zero(run_kernel(pos_out, q_tilt, ls_aniso, 0.0f, 0.12f, 3, 4.f, 4.f, 5.f, 6.f, true, false, 1.0f));
    expect_all_zero(run_kernel(pos_out, q_tilt, ls_aniso, 0.0f, 0.12f, 3, 4.f, 4.f, 5.f, 6.f, false, true, 1.0f));
    expect_all_zero(run_kernel(pos_out, q_tilt, ls_aniso, 0.0f, 0.12f, 3, 4.f, 4.f, 5.f, 6.f, false, false, 0.0f));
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

TEST(GrazingSurfelPriorTest, MedianDepthRejectionRespectsPriorHitAndAlphaGate) {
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

    auto run_med = [&](const Tensor* d_prior, const Tensor& d_med, const Tensor* alpha) {
        Tensor hits = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
        Tensor rejects = Tensor::zeros({1}, Device::CUDA, DataType::Int32);
        Tensor max_cos = Tensor::zeros({1}, Device::CUDA, DataType::Float32);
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
            1, c_pin.ptr<float>(), n_pin.ptr<float>(), obs,
            hits.ptr<int32_t>(), rejects.ptr<int32_t>(), max_cos.ptr<float>());
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        return std::pair{hits.cpu().to_vector_int()[0], rejects.cpu().to_vector_int()[0]};
    };

    const Tensor d_hit = Tensor::full({kH, kW}, 2.0f, Device::CUDA, DataType::Float32);
    const Tensor d_med_far = Tensor::full({kH, kW}, 5.0f, Device::CUDA, DataType::Float32);
    const Tensor alpha_low = Tensor::full({kH, kW}, 0.60f, Device::CUDA, DataType::Float32);
    const Tensor alpha_hi = Tensor::full({kH, kW}, 0.90f, Device::CUDA, DataType::Float32);

    // 1) When prior_surface_depth confirms the surfel hit (2.0m), deep rendered_median_depth (5.0m) must NOT false-reject.
    const auto [h_prior_hit, r_prior_hit] = run_med(&d_hit, d_med_far, &alpha_hi);
    EXPECT_EQ(h_prior_hit, 1);
    EXPECT_EQ(r_prior_hit, 0);

    // 2) Without prior hit, translucent hole (alpha < 0.85) must NOT increment free_rejects.
    const auto [h_low_a, r_low_a] = run_med(nullptr, d_med_far, &alpha_low);
    EXPECT_EQ(h_low_a, 1);
    EXPECT_EQ(r_low_a, 0);

    // 3) Without prior hit, opaque converged wall behind surfel (alpha >= 0.85) DOES reject drifted surfel.
    const auto [h_hi_a, r_hi_a] = run_med(nullptr, d_med_far, &alpha_hi);
    EXPECT_EQ(h_hi_a, 1);
    EXPECT_EQ(r_hi_a, 1);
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
