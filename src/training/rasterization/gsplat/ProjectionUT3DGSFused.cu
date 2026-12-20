/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <cooperative_groups.h>
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <new>
#include <stdexcept>

#include "Cameras.cuh"
#include "Common.h"
#include "Ops.h"
#include "Projection.h"
#include "Utils.cuh"

namespace gsplat_lfs {

    namespace cg = cooperative_groups;

    // Pixels per world unit along two directions perpendicular to the view ray through the splat centre, from the
    // camera model's own projection: forward differences with a step of 1e-3 of the distance. Zero if a point fails.
    template <class CameraModel, bool kRollingShutter>
    inline __device__ glm::fmat2 view_plane_jacobian(
        CameraModel const& camera_model, FastRollingShutter const& frs_params, const float margin,
        const glm::fvec3& mean, const glm::fvec3& mean_c, const glm::fmat3& R_mid,
        const glm::fvec2* precomputed_p0 = nullptr) {
        const float dist2 = glm::dot(mean_c, mean_c);
        const float inv_dist = rsqrtf(dist2);
        const float dist = dist2 * inv_dist;
        const glm::fvec3 dir = mean_c * inv_dist;
        const glm::fvec3 u_raw = glm::cross(dir, fabsf(dir.x) < 0.9f ? glm::fvec3(1.f, 0.f, 0.f) : glm::fvec3(0.f, 1.f, 0.f));
        const glm::fvec3 u_c = u_raw * rsqrtf(glm::dot(u_raw, u_raw));
        const glm::fvec3 v_c = glm::cross(dir, u_c);
        const float h = 1e-3f * dist;
        const glm::fvec3 cam_u = mean_c + h * u_c;
        const glm::fvec3 cam_v = mean_c + h * v_c;
        if constexpr (!kRollingShutter) {
            glm::fvec2 p0_pt{};
            if (precomputed_p0 != nullptr) {
                p0_pt = *precomputed_p0;
            } else {
                const auto p0 = camera_model.camera_ray_to_image_point(mean_c, margin);
                if (!p0.valid_flag)
                    return glm::fmat2(0.f);
                p0_pt = p0.imagePoint;
            }
            const auto pu = camera_model.camera_ray_to_image_point(cam_u, margin);
            const auto pv = camera_model.camera_ray_to_image_point(cam_v, margin);
            if (!pu.valid_flag || !pv.valid_flag)
                return glm::fmat2(0.f);
            return glm::fmat2((pu.imagePoint - p0_pt) / h, (pv.imagePoint - p0_pt) / h);
        } else {
            glm::fvec2 p0_pt{};
            if (precomputed_p0 != nullptr) {
                p0_pt = *precomputed_p0;
            } else {
                const auto p0 = camera_model.template world_point_to_image_point_shutter_pose_fast<>(
                    mean, frs_params, margin, &mean_c, 0.5f);
                if (!p0.valid_flag)
                    return glm::fmat2(0.f);
                p0_pt = p0.imagePoint;
            }
            const glm::fmat3 R_mid_t = glm::transpose(R_mid);
            glm::fvec2 dp[2];
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const glm::fvec3 axis_c = (k == 0) ? u_c : v_c;
                const glm::fvec3 cam_k = (k == 0) ? cam_u : cam_v;
                const auto pk = camera_model.template world_point_to_image_point_shutter_pose_fast<>(
                    mean + h * (R_mid_t * axis_c), frs_params, margin, &cam_k, 0.5f);
                if (!pk.valid_flag)
                    return glm::fmat2(0.f);
                dp[k] = (pk.imagePoint - p0_pt) / h;
            }
            return glm::fmat2(dp[0], dp[1]);
        }
    }

    // sqrt(N(s) / N(s')): N is the determinant of the splat's covariance marginalised perpendicular to the view
    // direction d (splat frame), so the factor keeps the splat's integrated contribution when every squared scale
    // grows by sigma2. Written without divisions so needle-thin splats stay finite.
    inline __device__ float mip_compensation(const vec3 scale, const vec4 quat, const vec3 view_dir, const float sigma2) {
        const vec3 d = glm::transpose(quat_to_rotmat(quat)) * view_dir;
        const vec3 a = scale * scale;
        const vec3 b = a + sigma2;
        const float n = d.x * d.x * a.y * a.z + d.y * d.y * a.x * a.z + d.z * d.z * a.x * a.y;
        const float n_dilated = d.x * d.x * b.y * b.z + d.y * d.y * b.x * b.z + d.z * d.z * b.x * b.y;
        return n_dilated > 0.f ? sqrtf(n / n_dilated) : 1.f;
    }

    enum class UtCameraTag {
        PERFECT_PINHOLE,
        OPENCV_PINHOLE,
        FISHEYE,
        EQUIRECTANGULAR,
        THIN_PRISM_FISHEYE
    };

    template <UtCameraTag kCamTag>
    struct UtCameraModelSelector;
    template <>
    struct UtCameraModelSelector<UtCameraTag::PERFECT_PINHOLE> {
        using Type = PerfectPinholeCameraModel;
    };
    template <>
    struct UtCameraModelSelector<UtCameraTag::OPENCV_PINHOLE> {
        using Type = OpenCVPinholeCameraModel<>;
    };
    template <>
    struct UtCameraModelSelector<UtCameraTag::FISHEYE> {
        using Type = OpenCVFisheyeCameraModel<>;
    };
    template <>
    struct UtCameraModelSelector<UtCameraTag::EQUIRECTANGULAR> {
        using Type = EquirectangularCameraModel;
    };
    template <>
    struct UtCameraModelSelector<UtCameraTag::THIN_PRISM_FISHEYE> {
        using Type = ThinPrismFisheyeCameraModel<>;
    };

    template <typename scalar_t, UtCameraTag kCamTag, bool kRollingShutter, bool kCullOnly,
              bool kCompact = false, bool kCalcMip = false, bool kRequireAllSigma = true>
    __global__ void __launch_bounds__(256, 3) projection_ut_3dgs_fused_kernel(
        const uint32_t C,
        const uint32_t N,
        const uint32_t count,
        const int32_t* __restrict__ vis_gids,  // [count] or nullptr for dense
        const scalar_t* __restrict__ means,     // [N, 3]
        const scalar_t* __restrict__ quats,     // [N, 4]
        const scalar_t* __restrict__ scales,    // [N, 3]
        const scalar_t* __restrict__ opacities, // [N] optional
        const scalar_t* __restrict__ viewmats0, // [C, 4, 4]
        const scalar_t* __restrict__ viewmats1, // [C, 4, 4] optional for rolling shutter
        const scalar_t* __restrict__ Ks,        // [C, 3, 3]
        const uint32_t image_width,
        const uint32_t image_height,
        const float eps2d,
        const float near_plane,
        const float far_plane,
        const float radius_clip,
        // uncented transform
        const UnscentedTransformParameters ut_params,
        const ShutterType rs_type,
        const scalar_t* __restrict__ radial_coeffs,     // [C, 6] or [C, 4] optional
        const scalar_t* __restrict__ tangential_coeffs, // [C, 2] optional
        const scalar_t* __restrict__ thin_prism_coeffs, // [C, 2] optional
        // outputs
        uint8_t* __restrict__ vis_mask,       // [count] when kCullOnly
        int32_t* __restrict__ radii,          // [C, N, 2] or [count, 2]
        scalar_t* __restrict__ means2d,       // [C, N, 2] or [count, 2]
        scalar_t* __restrict__ depths,        // [C, N] or [count]
        scalar_t* __restrict__ conics,        // [C, N, 3] or [count, 3]
        scalar_t* __restrict__ compensations, // [C, N] or [count] optional
        scalar_t* __restrict__ dilations,     // [C, N] or [count] optional: mip filter on, world variance added to s^2
        const uint32_t max_vis_cap = 0u,
        int32_t* __restrict__ vis_gids_out = nullptr,
        VisibleSplat* __restrict__ visible_splats_out = nullptr,
        uint32_t* __restrict__ d_nnz_out = nullptr,
        const float* __restrict__ behind_distrust = nullptr,
        const bool* __restrict__ in_roi_mask = nullptr,
        const bool pack_bk_enc = false
    ) {
        using CameraModelT = typename UtCameraModelSelector<kCamTag>::Type;

        const uint32_t cid = (kCompact || vis_gids != nullptr) ? 0u : blockIdx.y;
        const uint32_t out_idx = blockIdx.x * blockDim.x + threadIdx.x;

        __shared__ alignas(RollingShutterParameters) unsigned char s_rs_storage[sizeof(RollingShutterParameters)];
        __shared__ alignas(FastRollingShutter) unsigned char s_frs_storage[sizeof(FastRollingShutter)];
        __shared__ alignas(ShutterPose) unsigned char s_pose_storage[sizeof(ShutterPose)];
        __shared__ alignas(CameraModelT) unsigned char s_cam_storage[sizeof(CameraModelT)];
        __shared__ alignas(glm::fmat3) unsigned char s_R_mid_storage[sizeof(glm::fmat3)];
        __shared__ float s_tile_offset_x;
        __shared__ float s_tile_offset_y;
        __shared__ float s_fisheye_min_cos;
        __shared__ float s_rs_cull_min_d;
        __shared__ float3 s_cam_o;
        __shared__ bool s_use_global_gro;

        if (threadIdx.x == 0) {
            const float* const vm0 = viewmats0 + cid * 16;
            const float* const vm1 = (kRollingShutter && viewmats1 != nullptr) ? (viewmats1 + cid * 16) : nullptr;
            auto* const rs_ptr = new (s_rs_storage) RollingShutterParameters(vm0, vm1);
            if constexpr (kRollingShutter) {
                if (glm::dot(rs_ptr->q_start, rs_ptr->q_end) < 0.0f) {
                    rs_ptr->q_end = -rs_ptr->q_end;
                }
            }
            auto* const frs_ptr = new (s_frs_storage) FastRollingShutter();
            frs_ptr->init(*rs_ptr);
            const ShutterPose mid_pose = interpolate_shutter_pose_fast(vm1 != nullptr ? 0.5f : 0.0f, *frs_ptr);
            new (s_pose_storage) ShutterPose(mid_pose);
            new (s_R_mid_storage) glm::fmat3(glm::mat3_cast(mid_pose.q));

            const vec2 focal_length = {Ks[cid * 9 + 0], Ks[cid * 9 + 4]};
            const vec2 principal_point = {Ks[cid * 9 + 2], Ks[cid * 9 + 5]};
            s_tile_offset_x = 0.f;
            s_tile_offset_y = 0.f;

            if constexpr (kCamTag == UtCameraTag::PERFECT_PINHOLE) {
                PerfectPinholeCameraModel::Parameters cm_params = {};
                cm_params.resolution = {image_width, image_height};
                cm_params.shutter_type = kRollingShutter ? rs_type : ShutterType::GLOBAL;
                cm_params.principal_point = {principal_point.x, principal_point.y};
                cm_params.focal_length = {focal_length.x, focal_length.y};
                new (s_cam_storage) PerfectPinholeCameraModel(cm_params);
            } else if constexpr (kCamTag == UtCameraTag::OPENCV_PINHOLE) {
                OpenCVPinholeCameraModel<>::Parameters cm_params = {};
                cm_params.resolution = {image_width, image_height};
                cm_params.shutter_type = kRollingShutter ? rs_type : ShutterType::GLOBAL;
                cm_params.principal_point = {principal_point.x, principal_point.y};
                cm_params.focal_length = {focal_length.x, focal_length.y};
                if (radial_coeffs != nullptr) {
                    cm_params.radial_coeffs = make_array<float, 6>(radial_coeffs + cid * 6);
                }
                if (tangential_coeffs != nullptr) {
                    cm_params.tangential_coeffs = make_array<float, 2>(tangential_coeffs + cid * 2);
                }
                if (thin_prism_coeffs != nullptr) {
                    cm_params.thin_prism_coeffs = make_array<float, 4>(thin_prism_coeffs + cid * 4);
                }
                new (s_cam_storage) OpenCVPinholeCameraModel(cm_params);
            } else if constexpr (kCamTag == UtCameraTag::FISHEYE) {
                OpenCVFisheyeCameraModel<>::Parameters cm_params = {};
                cm_params.resolution = {image_width, image_height};
                cm_params.shutter_type = kRollingShutter ? rs_type : ShutterType::GLOBAL;
                cm_params.principal_point = {principal_point.x, principal_point.y};
                cm_params.focal_length = {focal_length.x, focal_length.y};
                if (radial_coeffs != nullptr) {
                    cm_params.radial_coeffs = make_array<float, 4>(radial_coeffs + cid * 4);
                }
                new (s_cam_storage) OpenCVFisheyeCameraModel(cm_params);
            } else if constexpr (kCamTag == UtCameraTag::EQUIRECTANGULAR) {
                const uint32_t full_image_width = static_cast<uint32_t>(focal_length.x);
                const uint32_t full_image_height = static_cast<uint32_t>(focal_length.y);
                s_tile_offset_x = principal_point.x;
                s_tile_offset_y = principal_point.y;
                assert(full_image_width >= image_width && "full_image_width must be >= image_width");
                assert(full_image_height >= image_height && "full_image_height must be >= image_height");
                EquirectangularCameraModel::Parameters cm_params = {};
                cm_params.resolution = {full_image_width, full_image_height};
                new (s_cam_storage) EquirectangularCameraModel(cm_params);
            } else {
                ThinPrismFisheyeCameraModel<>::Parameters cm_params = {};
                cm_params.resolution = {image_width, image_height};
                cm_params.shutter_type = kRollingShutter ? rs_type : ShutterType::GLOBAL;
                cm_params.principal_point = {principal_point.x, principal_point.y};
                cm_params.focal_length = {focal_length.x, focal_length.y};
                if (radial_coeffs != nullptr) {
                    cm_params.radial_coeffs = make_array<float, 4>(radial_coeffs + cid * 4);
                }
                if (thin_prism_coeffs != nullptr) {
                    cm_params.thin_prism_coeffs = make_array<float, 4>(thin_prism_coeffs + cid * 4);
                }
                new (s_cam_storage) ThinPrismFisheyeCameraModel(cm_params);
            }
            s_rs_cull_min_d = 0.0f;
            if constexpr (kCamTag == UtCameraTag::FISHEYE || kCamTag == UtCameraTag::THIN_PRISM_FISHEYE) {
                const float max_ang = reinterpret_cast<const CameraModelT*>(s_cam_storage)->max_angle;
                if constexpr (!kRollingShutter) {
                    const float guard_ang = fminf(max_ang + 1e-3f, static_cast<float>(PI));
                    s_fisheye_min_cos = (guard_ang >= static_cast<float>(PI) - 1e-6f) ? -2.0f : cosf(guard_ang);
                } else {
                    // Conservative angular bound from mid_pose to any shutter time t in [0, 1].
                    const float cos_half = fminf(1.0f, fabsf(glm::dot(rs_ptr->q_start, rs_ptr->q_end)));
                    const float half_rot = acosf(cos_half);
                    const float trans_err =
                        0.5f * glm::length(rs_ptr->t_end - rs_ptr->t_start) +
                        2.0f * sinf(0.5f * half_rot) * glm::length(mid_pose.t) + 1e-3f;
                    const float min_d = fmaxf(near_plane, 8.0f * trans_err);
                    s_rs_cull_min_d = min_d;
                    const float disp_ang = asinf(fminf(1.0f, trans_err / fmaxf(min_d, 1e-6f)));
                    const float guard_ang = fminf(max_ang + half_rot + disp_ang + 5e-3f, static_cast<float>(PI));
                    s_fisheye_min_cos = (guard_ang >= static_cast<float>(PI) - 1e-6f) ? -2.0f : cosf(guard_ang);
                }
            } else {
                s_fisheye_min_cos = -2.0f;
            }
            if constexpr (kCompact) {
                if (!kRollingShutter && rs_type == ShutterType::GLOBAL && viewmats1 == nullptr) {
                    const mat3 R_inv = glm::mat3_cast(glm::inverse(mid_pose.q));
                    const vec3 org = -(R_inv * mid_pose.t);
                    s_cam_o = make_float3(org.x, org.y, org.z);
                    s_use_global_gro = true;
                } else {
                    s_cam_o = make_float3(0.f, 0.f, 0.f);
                    s_use_global_gro = false;
                }
            }
        }
        __syncthreads();

        if constexpr (!kCompact) {
            if (out_idx >= count) {
                return;
            }
        }
        const uint32_t gid = (!kCompact && vis_gids != nullptr) ? static_cast<uint32_t>(vis_gids[out_idx]) : out_idx;
        const uint32_t idx = (!kCompact && vis_gids != nullptr) ? out_idx : (cid * N + gid);
        auto write_culled = [&]() {
            if constexpr (kCompact) {
                return;
            } else if constexpr (kCullOnly) {
                vis_mask[idx] = 0u;
            } else {
                radii[idx * 2] = 0;
                radii[idx * 2 + 1] = 0;
            }
        };

        const auto& rs_params = *reinterpret_cast<const RollingShutterParameters*>(s_rs_storage);
        const auto& frs_params = *reinterpret_cast<const FastRollingShutter*>(s_frs_storage);
        const auto& shutter_pose = *reinterpret_cast<const ShutterPose*>(s_pose_storage);
        const auto& camera_model = *reinterpret_cast<const CameraModelT*>(s_cam_storage);
        const auto& R_mid = *reinterpret_cast<const glm::fmat3*>(s_R_mid_storage);

        constexpr bool kIsPinhole =
            (kCamTag == UtCameraTag::PERFECT_PINHOLE || kCamTag == UtCameraTag::OPENCV_PINHOLE);
        constexpr bool kIsFisheye =
            (kCamTag == UtCameraTag::FISHEYE || kCamTag == UtCameraTag::THIN_PRISM_FISHEYE);

        glm::fvec3 mean{0.f};
        vec3 mean_c{0.f};
        float cull_depth = 0.f;
        glm::fvec3 scale{0.f};
        glm::fquat quat{1.f, 0.f, 0.f, 0.f};
        glm::fvec2 mean2d{0.f};
        float sigma2 = 0.f;
        float compensation = 1.f;
        float foot_xx = 0.f;
        float foot_xy = 0.f;
        float foot_yy = 0.f;
        float radius_x = 0.f;
        float radius_y = 0.f;
        float opac_act = 1.f;

        auto load_scale_and_quat = [&]() -> bool {
            const float qw = quats[gid * 4 + 0];
            const float qx = quats[gid * 4 + 1];
            const float qy = quats[gid * 4 + 2];
            const float qz = quats[gid * 4 + 3];
            // MRNF soft-deletes rows by zeroing rotation_raw; match compute_near_zero_rotation_mask (1e-8)
            // and reject non-finite quaternions before glm::normalize would map zero to identity.
            const float q_norm2 = qw * qw + qx * qx + qy * qy + qz * qz;
            if (!(q_norm2 >= 1e-8f) || !isfinite(q_norm2)) {
                return false;
            }
            const float q_inv_norm = rsqrtf(q_norm2);
            quat = glm::fquat{
                qw * q_inv_norm,
                qx * q_inv_norm,
                qy * q_inv_norm,
                qz * q_inv_norm}; // w,x,y,z quaternion
            const glm::fvec3 scale_raw = glm::make_vec3(scales + gid * 3);
            scale = glm::fvec3(expf(scale_raw.x), expf(scale_raw.y), expf(scale_raw.z));
            return true;
        };

        auto project_one = [&]() -> bool {
            if (out_idx >= count) {
                return false;
            }
            // Mip compensation is always <= 1, so raw opacity below ALPHA_THRESHOLD can never survive.
            if (opacities != nullptr) {
                opac_act = activated_opacity(opacities[gid]);
                if (opac_act < ALPHA_THRESHOLD) {
                    return false;
                }
            }

            // transform Gaussian center to camera space before loading quats/scales
            mean = glm::make_vec3(means + gid * 3);
            mean_c = R_mid * mean + shutter_pose.t;
            cull_depth = kIsPinhole ? mean_c.z : glm::length(mean_c);
            if (cull_depth < near_plane || cull_depth > far_plane) {
                return false;
            }

            typename CameraModelT::ImagePointReturn p0_proj{{0.f, 0.f}, false};
            float mean_relative_time = 0.f;
            ImageGaussianReturn image_gaussian_return{{0.f, 0.f}, glm::fmat2{0.f}, false};

            if constexpr (kRequireAllSigma) {
                if constexpr (!kRollingShutter) {
                    if constexpr (kIsPinhole) {
                        if (mean_c.z <= 0.f) {
                            return false;
                        }
                    }
                    if constexpr (kIsFisheye) {
                        if (mean_c.z < cull_depth * s_fisheye_min_cos) {
                            return false;
                        }
                    }
                    p0_proj = camera_model.camera_ray_to_image_point(mean_c, ut_params.in_image_margin_factor);
                    mean_relative_time = 0.f;
                } else {
                    if constexpr (kIsFisheye) {
                        if (cull_depth >= s_rs_cull_min_d && mean_c.z < cull_depth * s_fisheye_min_cos) {
                            return false;
                        }
                    }
                    p0_proj = camera_model.template world_point_to_image_point_shutter_pose_fast<>(
                        mean, frs_params, ut_params.in_image_margin_factor,
                        &mean_c, (viewmats1 != nullptr) ? 0.5f : 0.0f, &mean_relative_time);
                }
                if (!p0_proj.valid_flag || !load_scale_and_quat()) {
                    return false;
                }
                image_gaussian_return = world_gaussian_to_image_gaussian_unscented_transform_from_p0<CameraModelT, kRollingShutter, kRollingShutter>(
                    camera_model, rs_params, ut_params, mean, scale, quat,
                    p0_proj.imagePoint, mean_relative_time,
                    !kRollingShutter ? &R_mid : nullptr,
                    kRollingShutter ? &frs_params : nullptr);
            } else {
                if (!load_scale_and_quat()) {
                    return false;
                }
                image_gaussian_return = world_gaussian_to_image_gaussian_unscented_transform_shutter_pose(
                    camera_model, rs_params, ut_params, mean, scale, quat);
            }

            if constexpr (kCamTag == UtCameraTag::EQUIRECTANGULAR) {
                image_gaussian_return.mean.x -= s_tile_offset_x;
                image_gaussian_return.mean.y -= s_tile_offset_y;
            }

            mean2d = image_gaussian_return.mean;
            glm::fmat2 covar2d = image_gaussian_return.covariance;
            if (!image_gaussian_return.valid) {
                return false;
            }

            float extend = 3.33f;
            if constexpr (kCalcMip) {
                const glm::fmat2 J = view_plane_jacobian<CameraModelT, kRollingShutter>(
                    camera_model, frs_params, ut_params.in_image_margin_factor, mean, mean_c, R_mid,
                    kRequireAllSigma ? &p0_proj.imagePoint : nullptr);
                float blur = eps2d;
                const float det_J = J[0][0] * J[1][1] - J[1][0] * J[0][1];
                const float variance = eps2d / fabsf(det_J);
                if (isfinite(variance)) {
                    const glm::fmat2 JJt = J * glm::transpose(J);
                    const float half_trace = 0.5f * (JJt[0][0] + JJt[1][1]);
                    sigma2 = variance;
                    blur = max(eps2d, variance * (half_trace + sqrtf(max(0.f, half_trace * half_trace - det_J * det_J))));
                }

                const float det = add_blur(blur, covar2d, compensation);
                if (det <= 0.f) {
                    return false;
                }

                const vec3 view_dir = glm::transpose(R_mid) * (mean_c * rsqrtf(glm::dot(mean_c, mean_c)));
                compensation = mip_compensation(scale, vec4(quat.w, quat.x, quat.y, quat.z), view_dir, sigma2);

                if (opacities != nullptr) {
                    const float opacity = opac_act * compensation;
                    if (opacity < ALPHA_THRESHOLD) {
                        return false;
                    }
                    extend = min(extend, sqrtf(2.0f * __logf(opacity / ALPHA_THRESHOLD)));
                }

                const float e2 = extend * extend;
                foot_xx = e2 * covar2d[0][0];
                foot_xy = e2 * covar2d[0][1];
                foot_yy = e2 * covar2d[1][1];
            } else {
                const float raw_xx = covar2d[0][0];
                const float raw_xy = covar2d[0][1];
                const float raw_yy = covar2d[1][1];
                if (!isfinite(raw_xx) || !isfinite(raw_xy) || !isfinite(raw_yy) ||
                    raw_xx < 0.f || raw_yy < 0.f || (raw_xx == 0.f && raw_yy == 0.f)) {
                    return false;
                }

                if (opacities != nullptr) {
                    extend = min(extend, sqrtf(2.0f * __logf(opac_act / ALPHA_THRESHOLD)));
                }

                // Unfiltered 3DGUT evaluates raw 3D rays at pixel centers without 2D blur; keep only
                // a small lens-curvature & rounding safety margin instead of eps2d = 0.3f dilation.
                constexpr float kUnfilteredRelScale = 1.04f;
                constexpr float kUnfilteredMarginPx = 0.08f;
                constexpr float kUnfilteredMarginVar = kUnfilteredMarginPx * kUnfilteredMarginPx;
                const float e2 = extend * extend * kUnfilteredRelScale;
                foot_xx = e2 * raw_xx + kUnfilteredMarginVar;
                foot_xy = e2 * raw_xy;
                foot_yy = e2 * raw_yy + kUnfilteredMarginVar;
            }

            const float rx = sqrtf(foot_xx);
            const float ry = sqrtf(foot_yy);
            if (!isfinite(rx) || !isfinite(ry) || !isfinite(mean2d.x) || !isfinite(mean2d.y)) {
                return false;
            }

            // 3DGUT casts rays at pixel centers (j + 0.5, i + 0.5); drop footprints hitting none.
            const int32_t px_min = max(0, static_cast<int32_t>(ceilf(mean2d.x - rx - 0.5f)));
            const int32_t px_max = min(static_cast<int32_t>(image_width) - 1,
                                       static_cast<int32_t>(floorf(mean2d.x + rx - 0.5f)));
            const int32_t py_min = max(0, static_cast<int32_t>(ceilf(mean2d.y - ry - 0.5f)));
            const int32_t py_max = min(static_cast<int32_t>(image_height) - 1,
                                       static_cast<int32_t>(floorf(mean2d.y + ry - 0.5f)));
            if (px_min > px_max || py_min > py_max) {
                return false;
            }

            radius_x = ceilf(rx);
            radius_y = ceilf(ry);
            if (radius_x <= radius_clip && radius_y <= radius_clip) {
                return false;
            }
            return true;
        };

        const bool visible = project_one();

        if constexpr (kCompact) {
            const unsigned mask = __ballot_sync(0xffffffffu, visible);
            if (!visible) {
                return;
            }
            const uint32_t lane = threadIdx.x & 31u;
            const int leader = __ffs(static_cast<int>(mask)) - 1;
            uint32_t warp_base = 0u;
            if (static_cast<int>(lane) == leader) {
                warp_base = atomicAdd(d_nnz_out, static_cast<uint32_t>(__popc(mask)));
            }
            warp_base = __shfl_sync(mask, warp_base, leader);
            const uint32_t slot = warp_base + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
            if (slot >= max_vis_cap) {
                return;
            }

            vis_gids_out[slot] = static_cast<int32_t>(gid);
            radii[slot * 2] = static_cast<int32_t>(radius_x);
            radii[slot * 2 + 1] = static_cast<int32_t>(radius_y);
            means2d[slot * 2] = mean2d.x;
            means2d[slot * 2 + 1] = mean2d.y;
            const float sort_depth = kIsPinhole ? glm::length(mean_c) : cull_depth;
            depths[slot] = sort_depth;
            conics[slot * 3] = foot_xx;
            conics[slot * 3 + 1] = foot_xy;
            conics[slot * 3 + 2] = foot_yy;
            if (compensations != nullptr) {
                compensations[slot] = compensation;
            }
            if (dilations != nullptr) {
                dilations[slot] = sigma2;
            }
            if (visible_splats_out != nullptr) {
                const float opac_eff = opac_act * (kCalcMip ? compensation : 1.0f);
                const float smid = free_space_mid_scale(scale.x, scale.y, scale.z);
                const vec3 scale_eff_raw = kCalcMip ? dilated_scale(scale, sigma2) : scale;
                // Keep sqrt + rcp separate (matching bwd_splat_kernel's runtime-branched dilated_scale + 1/s)
                // so --use_fast_math does not contract 1/sqrt(s^2+sigma2) into MUFU.RSQ.
                const vec3 scale_eff = kCalcMip
                                           ? vec3(fmaxf(scale_eff_raw.x, 0.f),
                                                  fmaxf(scale_eff_raw.y, 0.f),
                                                  fmaxf(scale_eff_raw.z, 0.f))
                                           : scale_eff_raw;
                const vec4 raw_quat(quats[gid * 4 + 0], quats[gid * 4 + 1],
                                    quats[gid * 4 + 2], quats[gid * 4 + 3]);
                const mat3 Mt = inverse_scale_matrix(scale_eff) * glm::transpose(quat_to_rotmat(raw_quat));
                const vec3 pos_or_gro = s_use_global_gro
                                            ? (Mt * (vec3(s_cam_o.x, s_cam_o.y, s_cam_o.z) - mean))
                                            : mean;
                const float max_gray_dist = (opac_eff >= (1.f / 255.f))
                                                ? (2.0f * __logf(255.0f * opac_eff) + 1e-3f)
                                                : -1.f;
                float bk_enc = 0.0f;
                if (pack_bk_enc) {
                    const float bk_k = (behind_distrust != nullptr)
                                           ? fminf(fmaxf(__ldg(behind_distrust + gid), 0.0f), 1.0f)
                                           : 1.0f;
                    const bool in_roi = (in_roi_mask != nullptr) ? in_roi_mask[gid] : true;
                    bk_enc = in_roi ? bk_k : -(bk_k + 2.0f);
                }
                VisibleSplat vs;
                vs.xyz_or_gro_opac = make_float4(pos_or_gro.x, pos_or_gro.y, pos_or_gro.z, opac_eff);
                vs.mt_c0_smid = make_float4(Mt[0][0], Mt[0][1], Mt[0][2], smid);
                vs.mt_c1_maxgd = make_float4(Mt[1][0], Mt[1][1], Mt[1][2], max_gray_dist);
                vs.mt_c2_pad = make_float4(Mt[2][0], Mt[2][1], Mt[2][2], bk_enc);
                visible_splats_out[slot] = vs;
            }
        } else if (!visible) {
            write_culled();
        } else if constexpr (kCullOnly) {
            vis_mask[idx] = 1u;
        } else {
            radii[idx * 2] = (int32_t)radius_x;
            radii[idx * 2 + 1] = (int32_t)radius_y;
            means2d[idx * 2] = mean2d.x;
            means2d[idx * 2 + 1] = mean2d.y;
            // Rotation-invariant radial distance to the camera center: eliminates
            // view-rotation depth-sorting popping at wide FOV and unifies Pinhole/Fisheye order.
            const float sort_depth = kIsPinhole ? glm::length(mean_c) : cull_depth;
            depths[idx] = sort_depth;
            conics[idx * 3] = foot_xx;
            conics[idx * 3 + 1] = foot_xy;
            conics[idx * 3 + 2] = foot_yy;
            if (compensations != nullptr) {
                compensations[idx] = compensation;
            }
            if (dilations != nullptr) {
                dilations[idx] = sigma2;
            }
        }
    }

    namespace {
        template <bool kCullOnly, bool kCompact = false>
        void launch_projection_ut_dispatch(
            const float* means,
            const float* quats,
            const float* scales,
            const float* opacities,
            const float* viewmats0,
            const float* viewmats1,
            const float* Ks,
            uint32_t N,
            uint32_t C,
            uint32_t count,
            const int32_t* vis_gids,
            bool calc_mip,
            uint32_t image_width,
            uint32_t image_height,
            float eps2d,
            float near_plane,
            float far_plane,
            float radius_clip,
            CameraModelType camera_model,
            const UnscentedTransformParameters& ut_params,
            ShutterType rs_type,
            const float* radial_coeffs,
            const float* tangential_coeffs,
            const float* thin_prism_coeffs,
            uint8_t* vis_mask,
            int32_t* radii,
            float* means2d,
            float* depths,
            float* conics,
            float* compensations,
            float* dilations,
            cudaStream_t stream,
            uint32_t max_vis_cap = 0u,
            int32_t* vis_gids_out = nullptr,
            VisibleSplat* visible_splats_out = nullptr,
            uint32_t* d_nnz_out = nullptr,
            const float* behind_distrust = nullptr,
            const bool* in_roi_mask = nullptr,
            bool pack_bk_enc = false) {
            if (count == 0 || C == 0) {
                return;
            }
            dim3 threads(256);
            dim3 grid((count + threads.x - 1) / threads.x, C);
            const bool rolling = (rs_type != ShutterType::GLOBAL && viewmats1 != nullptr);
            const bool req_all = ut_params.require_all_sigma_points_valid;
            auto launch_cam = [&]<UtCameraTag kCamTag, bool kRolling>() {
                auto run = [&]<bool kMip, bool kReqAll>() {
                    projection_ut_3dgs_fused_kernel<float, kCamTag, kRolling, kCullOnly, kCompact, kMip, kReqAll>
                        <<<grid, threads, 0, stream>>>(
                            C, N, count, vis_gids,
                            means, quats, scales, opacities,
                            viewmats0, viewmats1, Ks,
                            image_width, image_height,
                            eps2d, near_plane, far_plane, radius_clip,
                            ut_params, rs_type,
                            radial_coeffs, tangential_coeffs, thin_prism_coeffs,
                            vis_mask, radii, means2d, depths, conics, compensations, dilations,
                            max_vis_cap, vis_gids_out, visible_splats_out, d_nnz_out,
                            behind_distrust, in_roi_mask, pack_bk_enc);
                };
                if (!calc_mip && req_all) {
                    run.template operator()<false, true>();
                } else if (calc_mip && req_all) {
                    run.template operator()<true, true>();
                } else if (!calc_mip) {
                    run.template operator()<false, false>();
                } else {
                    run.template operator()<true, false>();
                }
                if constexpr (kCompact) {
                    LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.projection_ut_3dgs_compact");
                } else if constexpr (kCullOnly) {
                    LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.projection_ut_3dgs_cull");
                } else {
                    LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.projection_ut_3dgs_fused");
                }
            };
            auto dispatch_cam = [&]<UtCameraTag kCamTag>() {
                if (rolling)
                    launch_cam.template operator()<kCamTag, true>();
                else
                    launch_cam.template operator()<kCamTag, false>();
            };
            if (camera_model == CameraModelType::PINHOLE) {
                if (radial_coeffs == nullptr && tangential_coeffs == nullptr && thin_prism_coeffs == nullptr)
                    dispatch_cam.template operator()<UtCameraTag::PERFECT_PINHOLE>();
                else
                    dispatch_cam.template operator()<UtCameraTag::OPENCV_PINHOLE>();
            } else if (camera_model == CameraModelType::FISHEYE) {
                dispatch_cam.template operator()<UtCameraTag::FISHEYE>();
            } else if (camera_model == CameraModelType::EQUIRECTANGULAR) {
                dispatch_cam.template operator()<UtCameraTag::EQUIRECTANGULAR>();
            } else if (camera_model == CameraModelType::THIN_PRISM_FISHEYE) {
                dispatch_cam.template operator()<UtCameraTag::THIN_PRISM_FISHEYE>();
            } else {
                assert(false);
            }
        }

        __global__ void scatter_gid_to_vis_kernel(
            const int32_t* __restrict__ vis_gids,
            const uint32_t nnz,
            int32_t* __restrict__ gid_to_vis) {
            const uint32_t vid = blockIdx.x * blockDim.x + threadIdx.x;
            if (vid >= nnz) {
                return;
            }
            gid_to_vis[vis_gids[vid]] = static_cast<int32_t>(vid);
        }
    } // namespace

    size_t query_vis_select_workspace_bytes(uint32_t N, cudaStream_t stream) {
        if (N == 0) {
            return 0;
        }
        size_t temp_bytes = 0;
        cub::CountingInputIterator<int32_t> counting(0);
        LFS_CUDA_CHECK_MSG(
            cub::DeviceSelect::Flagged(
                nullptr, temp_bytes, counting, static_cast<const uint8_t*>(nullptr),
                static_cast<int32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
                static_cast<int64_t>(N), stream),
            "cub::DeviceSelect::Flagged workspace query");
        return temp_bytes;
    }

    void projection_ut_3dgs_cull_and_select(
        const float* means,
        const float* quats,
        const float* scales,
        const float* opacities,
        const float* viewmats0,
        const float* viewmats1,
        const float* Ks,
        uint32_t N,
        uint32_t image_width,
        uint32_t image_height,
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        bool calc_compensations,
        CameraModelType camera_model,
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        uint8_t* vis_mask,
        int32_t* vis_gids_out,
        uint32_t* d_nnz_out,
        void* cub_ws,
        size_t cub_ws_bytes,
        cudaStream_t stream) {
        LFS_CUDA_CHECK_MSG(
            cudaMemsetAsync(d_nnz_out, 0, sizeof(uint32_t), stream),
            "gsplat vis select zero nnz");
        if (N == 0) {
            return;
        }
        launch_projection_ut_dispatch<true>(
            means, quats, scales, opacities,
            viewmats0, viewmats1, Ks,
            N, 1u, N, nullptr, calc_compensations,
            image_width, image_height,
            eps2d, near_plane, far_plane, radius_clip,
            camera_model, ut_params, rs_type,
            radial_coeffs, tangential_coeffs, thin_prism_coeffs,
            vis_mask, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            stream);
        cub::CountingInputIterator<int32_t> counting(0);
        size_t storage_bytes = cub_ws_bytes;
        LFS_CUDA_CHECK_MSG(
            cub::DeviceSelect::Flagged(
                cub_ws, storage_bytes, counting, vis_mask,
                vis_gids_out, d_nnz_out, static_cast<int64_t>(N), stream),
            "cub::DeviceSelect::Flagged");
    }

    void projection_ut_3dgs_compact(
        const float* means,
        const float* quats,
        const float* scales,
        const float* opacities,
        const float* viewmats0,
        const float* viewmats1,
        const float* Ks,
        uint32_t N,
        uint32_t image_width,
        uint32_t image_height,
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        bool calc_compensations,
        CameraModelType camera_model,
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        uint32_t max_vis_cap,
        int32_t* vis_gids_out,
        int32_t* radii_out,
        float* means2d_out,
        float* depths_out,
        float* conics_out,
        float* compensations_out,
        float* dilations_out,
        VisibleSplat* visible_splats_out,
        uint32_t* d_nnz_out,
        cudaStream_t stream,
        const float* behind_distrust,
        const bool* in_roi_mask,
        bool pack_bk_enc) {
        LFS_CUDA_CHECK_MSG(
            cudaMemsetAsync(d_nnz_out, 0, sizeof(uint32_t), stream),
            "gsplat compact projection zero nnz");
        if (N == 0) {
            return;
        }
        launch_projection_ut_dispatch<false, true>(
            means, quats, scales, opacities,
            viewmats0, viewmats1, Ks,
            N, 1u, N, nullptr, calc_compensations,
            image_width, image_height,
            eps2d, near_plane, far_plane, radius_clip,
            camera_model, ut_params, rs_type,
            radial_coeffs, tangential_coeffs, thin_prism_coeffs,
            nullptr, radii_out, means2d_out, depths_out, conics_out,
            compensations_out, dilations_out, stream,
            max_vis_cap, vis_gids_out, visible_splats_out, d_nnz_out,
            behind_distrust, in_roi_mask, pack_bk_enc);
    }

    void launch_scatter_gid_to_vis(
        const int32_t* vis_gids,
        uint32_t nnz,
        uint32_t N,
        int32_t* gid_to_vis,
        cudaStream_t stream,
        bool skip_fill) {
        if (N == 0 || gid_to_vis == nullptr) {
            return;
        }
        if (!skip_fill) {
            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(gid_to_vis, 0xff, static_cast<size_t>(N) * sizeof(int32_t), stream),
                "gsplat scatter_gid_to_vis fill -1");
        }
        if (nnz == 0 || vis_gids == nullptr) {
            return;
        }
        const uint32_t blocks = (nnz + 255u) / 256u;
        scatter_gid_to_vis_kernel<<<blocks, 256, 0, stream>>>(vis_gids, nnz, gid_to_vis);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.scatter_gid_to_vis");
    }

    void launch_projection_ut_3dgs_fused_kernel(
        // inputs
        const float* means,     // [N, 3]
        const float* quats,     // [N, 4]
        const float* scales,    // [N, 3]
        const float* opacities, // [N] optional (can be nullptr)
        const float* viewmats0, // [C, 4, 4]
        const float* viewmats1, // [C, 4, 4] optional for rolling shutter (can be nullptr)
        const float* Ks,        // [C, 3, 3]
        uint32_t N,
        uint32_t C,
        uint32_t image_width,
        uint32_t image_height,
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        CameraModelType camera_model,
        // uncented transform
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,     // [C, 6] or [C, 4] optional (can be nullptr)
        const float* tangential_coeffs, // [C, 2] optional (can be nullptr)
        const float* thin_prism_coeffs, // [C, 2] optional (can be nullptr)
        // outputs
        int32_t* radii,       // [C, N, 2] or [count, 2]
        float* means2d,       // [C, N, 2] or [count, 2]
        float* depths,        // [C, N] or [count]
        float* conics,        // [C, N, 3] or [count, 3]
        float* compensations, // [C, N] or [count] optional (can be nullptr)
        float* dilations,     // [C, N] or [count] optional (can be nullptr)
        cudaStream_t stream,
        uint32_t count,
        const int32_t* vis_gids,
        bool calc_compensations) {
        if (vis_gids != nullptr && C != 1u) {
            throw std::invalid_argument("launch_projection_ut_3dgs_fused_kernel: compacted vis_gids requires C == 1");
        }
        const uint32_t effective_count = (vis_gids != nullptr) ? count : N;
        const bool calc_mip = calc_compensations || (dilations != nullptr);
        launch_projection_ut_dispatch<false>(
            means, quats, scales, opacities,
            viewmats0, viewmats1, Ks,
            N, C, effective_count, vis_gids, calc_mip,
            image_width, image_height,
            eps2d, near_plane, far_plane, radius_clip,
            camera_model, ut_params, rs_type,
            radial_coeffs, tangential_coeffs, thin_prism_coeffs,
            nullptr, radii, means2d, depths, conics, compensations, dilations,
            stream);
    }

} // namespace gsplat_lfs
