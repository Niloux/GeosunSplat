/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera_types.h"

#include <array>
#include <cstdint>

#include <glm/glm.hpp>

#ifdef __CUDACC__
#include "Cameras.cuh"
#include "FromWorldRay.cuh"
#include <cmath>
#endif

namespace geosun::splat::core {
    class Camera;
} // namespace geosun::splat::core

namespace geosun::splat::mesh {

    enum class MeshShutterType : std::uint8_t {
        RollingTopToBottom = 0,
        RollingLeftToRight = 1,
        RollingBottomToTop = 2,
        RollingRightToLeft = 3,
        Global = 4,
    };

    // Plain POD camera descriptor passed by value into CUDA projection/sampling kernels.
    struct MeshCameraView {
        int width = 0;
        int height = 0;
        float fx = 0.0f;
        float fy = 0.0f;
        float cx = 0.0f;
        float cy = 0.0f;
        core::CameraModelType camera_model = core::CameraModelType::PINHOLE;
        MeshShutterType shutter_type = MeshShutterType::Global;
        bool has_rolling_shutter = false;
        bool has_distortion = false;
        // Row-major world-to-camera 4x4 matrices at first and last readout lines.
        std::array<float, 16> viewmat0{};
        std::array<float, 16> viewmat1{};
        // OpenCV pinhole: k1..k6; OpenCV fisheye / thin-prism fisheye: k1..k4.
        std::array<float, 6> radial{};
        // OpenCV pinhole: p1, p2; thin-prism fisheye: p1, p2, sx1, sy1.
        std::array<float, 4> tangential{};
        // Host-precomputed fisheye FOV turning angle (avoids device FP64 Rolle solver).
        float fisheye_max_angle = -1.0f;
    };

    struct ProjectedPixel {
        float u = 0.0f;
        float v = 0.0f;
        float range = 0.0f; // p.z for PINHOLE; ||p|| for omnidirectional/fisheye models.
        float nu = 0.0f;    // pixels per meter in the plane perpendicular to the viewing ray.
        bool valid = false;
    };

    struct UnprojectedRay {
        glm::fvec3 origin{0.0f};
        glm::fvec3 dir{0.0f};
        bool valid = false;
    };

    [[nodiscard]] MeshCameraView make_mesh_camera_view(
        const core::Camera& camera,
        int width,
        int height);

#ifdef __CUDACC__
    static_assert(static_cast<int>(MeshShutterType::RollingTopToBottom) == static_cast<int>(ShutterType::ROLLING_TOP_TO_BOTTOM));
    static_assert(static_cast<int>(MeshShutterType::RollingLeftToRight) == static_cast<int>(ShutterType::ROLLING_LEFT_TO_RIGHT));
    static_assert(static_cast<int>(MeshShutterType::RollingBottomToTop) == static_cast<int>(ShutterType::ROLLING_BOTTOM_TO_TOP));
    static_assert(static_cast<int>(MeshShutterType::RollingRightToLeft) == static_cast<int>(ShutterType::ROLLING_RIGHT_TO_LEFT));
    static_assert(static_cast<int>(MeshShutterType::Global) == static_cast<int>(ShutterType::GLOBAL));

    namespace detail {

        __device__ __forceinline__ float nu_from_cam_grad(
            const glm::fvec3& ju,
            const glm::fvec3& jv) {
            // For any projection depending only on ray direction p / ||p||, both ju and jv
            // are orthogonal to p, so sqrt(|det([ju, jv]^T [e1, e2])|) == sqrt(||ju x jv||).
            const glm::fvec3 c = glm::cross(ju, jv);
            const float mag = sqrtf(glm::dot(c, c));
            return (mag > 0.0f && isfinite(mag)) ? sqrtf(mag) : 0.0f;
        }

        __device__ __forceinline__ float compute_pinhole_nu(
            const MeshCameraView& view,
            const glm::fvec3& p) {
            if (!(p.z > 1e-6f)) {
                return 0.0f;
            }
            const float inv_z = 1.0f / p.z;
            const float x = p.x * inv_z;
            const float y = p.y * inv_z;
            if (!view.has_distortion) {
                const glm::fvec3 ju(view.fx * inv_z, 0.0f, -view.fx * x * inv_z);
                const glm::fvec3 jv(0.0f, view.fy * inv_z, -view.fy * y * inv_z);
                return nu_from_cam_grad(ju, jv);
            }

            const float k1 = view.radial[0];
            const float k2 = view.radial[1];
            const float k3 = view.radial[2];
            const float k4 = view.radial[3];
            const float k5 = view.radial[4];
            const float k6 = view.radial[5];
            const float p1 = view.tangential[0];
            const float p2 = view.tangential[1];

            const float r2 = x * x + y * y;
            const float alpha = 1.0f + r2 * (k1 + r2 * (k2 + r2 * k3));
            const float beta = 1.0f + r2 * (k4 + r2 * (k5 + r2 * k6));
            if (!(beta > 1e-6f)) {
                return 0.0f;
            }
            const float d = alpha / beta;
            const float alpha_r = k1 + r2 * (2.0f * k2 + r2 * (3.0f * k3));
            const float beta_r = k4 + r2 * (2.0f * k5 + r2 * (3.0f * k6));
            const float d_r = (alpha_r * beta - alpha * beta_r) / (beta * beta);
            const float d_x = 2.0f * x * d_r;
            const float d_y = 2.0f * y * d_r;

            const float dxd_dx = d + d_x * x + 2.0f * p1 * y + 6.0f * p2 * x;
            const float dxd_dy = d_y * x + 2.0f * p1 * x + 2.0f * p2 * y;
            const float dyd_dx = d_x * y + 2.0f * p2 * y + 2.0f * p1 * x;
            const float dyd_dy = d + d_y * y + 2.0f * p2 * x + 6.0f * p1 * y;

            const float fx_z = view.fx * inv_z;
            const float fy_z = view.fy * inv_z;
            const glm::fvec3 ju(
                fx_z * dxd_dx,
                fx_z * dxd_dy,
                -fx_z * (dxd_dx * x + dxd_dy * y));
            const glm::fvec3 jv(
                fy_z * dyd_dx,
                fy_z * dyd_dy,
                -fy_z * (dyd_dx * x + dyd_dy * y));
            return nu_from_cam_grad(ju, jv);
        }

        __device__ __forceinline__ float compute_fisheye_nu(
            const MeshCameraView& view,
            const glm::fvec3& p,
            const bool include_thin_prism) {
            const float rho = numerically_stable_norm2(p.x, p.y);
            const float r = sqrtf(rho * rho + p.z * p.z);
            if (!(r > 1e-6f)) {
                return 0.0f;
            }
            const float inv_r = 1.0f / r;
            const float theta = atan2f(rho, p.z);
            const float t2 = theta * theta;
            const float k1 = view.radial[0];
            const float k2 = view.radial[1];
            const float k3 = view.radial[2];
            const float k4 = view.radial[3];
            const float radial_poly = 1.0f + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)));
            const float dtheta_d = 1.0f + t2 * (3.0f * k1 + t2 * (5.0f * k2 + t2 * (7.0f * k3 + t2 * 9.0f * k4)));
            const float sinc_theta = (theta < 1e-4f) ? (1.0f - t2 * (1.0f / 6.0f)) : (sinf(theta) / theta);
            if (!(fabsf(sinc_theta) > 1e-6f)) {
                return 0.0f;
            }
            // In orthonormal spherical tangent basis (e_theta, e_phi) perpendicular to p/r:
            //   d(theta)/ds_theta = 1/r,  d(phi)/ds_phi = 1/(r * sin(theta)).
            const float az_scale = radial_poly / sinc_theta; // theta_d / sin(theta)
            if (!include_thin_prism) {
                const float det = fabsf(view.fx * view.fy * inv_r * inv_r * dtheta_d * az_scale);
                return (det > 0.0f && isfinite(det)) ? sqrtf(det) : 0.0f;
            }

            const float cphi = (rho > 1e-6f) ? (p.x / rho) : 1.0f;
            const float sphi = (rho > 1e-6f) ? (p.y / rho) : 0.0f;
            const float tx = theta * cphi;
            const float ty = theta * sphi;
            const float p1 = view.tangential[0];
            const float p2 = view.tangential[1];
            const float sx1 = view.tangential[2];
            const float sy1 = view.tangential[3];

            const float dpx_tx = 2.0f * p1 * ty + 6.0f * p2 * tx + 2.0f * sx1 * tx;
            const float dpx_ty = 2.0f * p1 * tx + 2.0f * p2 * ty + 2.0f * sx1 * ty;
            const float dpy_tx = 2.0f * p1 * tx + 2.0f * p2 * ty + 2.0f * sy1 * tx;
            const float dpy_ty = 6.0f * p1 * ty + 2.0f * p2 * tx + 2.0f * sy1 * ty;

            const float inv_sinc = 1.0f / sinc_theta;
            const float dtx_st = inv_r * cphi;
            const float dty_st = inv_r * sphi;
            const float dtx_sp = -inv_r * inv_sinc * sphi;
            const float dty_sp = inv_r * inv_sinc * cphi;

            const float j00 = view.fx * (inv_r * dtheta_d * cphi + dpx_tx * dtx_st + dpx_ty * dty_st);
            const float j01 = view.fx * (-inv_r * az_scale * sphi + dpx_tx * dtx_sp + dpx_ty * dty_sp);
            const float j10 = view.fy * (inv_r * dtheta_d * sphi + dpy_tx * dtx_st + dpy_ty * dty_st);
            const float j11 = view.fy * (inv_r * az_scale * cphi + dpy_tx * dtx_sp + dpy_ty * dty_sp);
            const float det = fabsf(j00 * j11 - j01 * j10);
            return (det > 0.0f && isfinite(det)) ? sqrtf(det) : 0.0f;
        }

        __device__ __forceinline__ float compute_equirect_nu(
            const MeshCameraView& view,
            const glm::fvec3& p) {
            const float r = glm::length(p);
            if (!(r > 1e-6f)) {
                return 0.0f;
            }
            const float sin_elev = fminf(1.0f, fmaxf(-1.0f, p.y / r));
            const float cos_elev = fmaxf(sqrtf(fmaxf(0.0f, 1.0f - sin_elev * sin_elev)), 1e-4f);
            constexpr float kTwoPiSq = 2.0f * PI * PI;
            const float det = (static_cast<float>(view.width) * static_cast<float>(view.height)) /
                              (kTwoPiSq * r * r * cos_elev);
            return (det > 0.0f && isfinite(det)) ? sqrtf(det) : 0.0f;
        }

        __device__ __forceinline__ ::CameraModelType to_gsplat_camera_model(
            const core::CameraModelType model) {
            return static_cast<::CameraModelType>(static_cast<int>(model));
        }

        __device__ __forceinline__ ::ShutterType to_gsplat_shutter_type(
            const MeshShutterType shutter) {
            return static_cast<::ShutterType>(static_cast<int>(shutter));
        }

    } // namespace detail

    // Projects a world-space point into `view` using the exact converged rolling-shutter
    // readout pose `interpolate_shutter_pose(rel_t)` to match FromWorldRay.cuh bit-for-bit.
    __device__ inline ProjectedPixel project_world_point(
        const MeshCameraView& view,
        const glm::fvec3 world) {
        ProjectedPixel out{};
        if (view.width <= 0 || view.height <= 0) {
            return out;
        }
        if (!isfinite(world.x) || !isfinite(world.y) || !isfinite(world.z)) {
            return out;
        }

        const RollingShutterParameters rs_params(
            view.viewmat0.data(),
            view.has_rolling_shutter ? view.viewmat1.data() : nullptr);
        const ::ShutterType shutter = detail::to_gsplat_shutter_type(view.shutter_type);
        const std::array<uint32_t, 2> res = {
            static_cast<uint32_t>(view.width),
            static_cast<uint32_t>(view.height),
        };
        float rel_t = 0.0f;
        bool valid = false;
        glm::fvec2 img_pt{0.0f, 0.0f};
        constexpr float kMargin = 0.0f;

        if (view.camera_model == core::CameraModelType::PINHOLE) {
            if (!view.has_distortion) {
                PerfectPinholeCameraModel::Parameters cm{};
                cm.resolution = res;
                cm.shutter_type = shutter;
                cm.principal_point = {view.cx, view.cy};
                cm.focal_length = {view.fx, view.fy};
                PerfectPinholeCameraModel model(cm);
                const auto proj = model.world_point_to_image_point_shutter_pose(world, rs_params, kMargin, &rel_t);
                img_pt = proj.imagePoint;
                valid = proj.valid_flag;
            } else {
                OpenCVPinholeCameraModel<>::Parameters cm{};
                cm.resolution = res;
                cm.shutter_type = shutter;
                cm.principal_point = {view.cx, view.cy};
                cm.focal_length = {view.fx, view.fy};
                cm.radial_coeffs = view.radial;
                cm.tangential_coeffs = {view.tangential[0], view.tangential[1]};
                OpenCVPinholeCameraModel<> model(cm);
                const auto proj = model.world_point_to_image_point_shutter_pose(world, rs_params, kMargin, &rel_t);
                img_pt = proj.imagePoint;
                valid = proj.valid_flag;
            }
        } else if (view.camera_model == core::CameraModelType::FISHEYE) {
            OpenCVFisheyeCameraModel<>::Parameters cm{};
            cm.resolution = res;
            cm.shutter_type = shutter;
            cm.principal_point = {view.cx, view.cy};
            cm.focal_length = {view.fx, view.fy};
            cm.radial_coeffs = {view.radial[0], view.radial[1], view.radial[2], view.radial[3]};
            OpenCVFisheyeCameraModel<> model(cm, 1e-6f, view.fisheye_max_angle);
            const auto proj = model.world_point_to_image_point_shutter_pose(world, rs_params, kMargin, &rel_t);
            img_pt = proj.imagePoint;
            valid = proj.valid_flag;
        } else if (view.camera_model == core::CameraModelType::THIN_PRISM_FISHEYE) {
            ThinPrismFisheyeCameraModel<>::Parameters cm{};
            cm.resolution = res;
            cm.shutter_type = shutter;
            cm.principal_point = {view.cx, view.cy};
            cm.focal_length = {view.fx, view.fy};
            cm.radial_coeffs = {view.radial[0], view.radial[1], view.radial[2], view.radial[3]};
            cm.thin_prism_coeffs = view.tangential;
            ThinPrismFisheyeCameraModel<> model(cm, 1e-6f, view.fisheye_max_angle);
            const auto proj = model.world_point_to_image_point_shutter_pose(world, rs_params, kMargin, &rel_t);
            img_pt = proj.imagePoint;
            valid = proj.valid_flag;
        } else if (view.camera_model == core::CameraModelType::EQUIRECTANGULAR) {
            EquirectangularCameraModel::Parameters cm{};
            cm.resolution = res;
            cm.shutter_type = shutter;
            EquirectangularCameraModel model(cm);
            const auto proj = model.world_point_to_image_point_shutter_pose(world, rs_params, kMargin, &rel_t);
            img_pt = proj.imagePoint;
            valid = proj.valid_flag;
        } else {
            return out;
        }

        if (!valid || !isfinite(img_pt.x) || !isfinite(img_pt.y)) {
            return out;
        }

        const ShutterPose pose = interpolate_shutter_pose(rel_t, rs_params);
        const glm::fvec3 p = glm::rotate(pose.q, world - pose.c);
        const float range = (view.camera_model == core::CameraModelType::PINHOLE)
                                ? p.z
                                : glm::length(p);
        if (!(range > 1e-6f) || !isfinite(range)) {
            return out;
        }

        float nu = 0.0f;
        if (view.camera_model == core::CameraModelType::PINHOLE) {
            nu = detail::compute_pinhole_nu(view, p);
        } else if (view.camera_model == core::CameraModelType::FISHEYE) {
            nu = detail::compute_fisheye_nu(view, p, false);
        } else if (view.camera_model == core::CameraModelType::THIN_PRISM_FISHEYE) {
            nu = detail::compute_fisheye_nu(view, p, true);
        } else if (view.camera_model == core::CameraModelType::EQUIRECTANGULAR) {
            nu = detail::compute_equirect_nu(view, p);
        }
        if (!(nu > 0.0f) || !isfinite(nu)) {
            return out;
        }

        out.u = img_pt.x;
        out.v = img_pt.y;
        out.range = range;
        out.nu = nu;
        out.valid = true;
        return out;
    }

    __device__ inline UnprojectedRay unproject_pixel_ray(
        const MeshCameraView& view,
        const float px,
        const float py) {
        float K[9] = {
            view.fx, 0.0f, view.cx,
            0.0f, view.fy, view.cy,
            0.0f, 0.0f, 1.0f,
        };
        if (view.camera_model == core::CameraModelType::EQUIRECTANGULAR) {
            // FromWorldRay.cuh encodes full equirectangular resolution in K[0]/K[4]
            // and tile offsets in K[2]/K[5].
            K[0] = static_cast<float>(view.width);
            K[2] = 0.0f;
            K[4] = static_cast<float>(view.height);
            K[5] = 0.0f;
        }
        const float* radial_ptr = nullptr;
        const float* tang_ptr = nullptr;
        const float* prism_ptr = nullptr;
        if (view.camera_model == core::CameraModelType::PINHOLE && view.has_distortion) {
            radial_ptr = view.radial.data();
            tang_ptr = view.tangential.data();
        } else if (view.camera_model == core::CameraModelType::FISHEYE) {
            radial_ptr = view.radial.data();
        } else if (view.camera_model == core::CameraModelType::THIN_PRISM_FISHEYE) {
            radial_ptr = view.radial.data();
            prism_ptr = view.tangential.data();
        }
        const WorldRay ray = gsplat_lfs::from_world_pixel_ray_generic(
            detail::to_gsplat_camera_model(view.camera_model),
            detail::to_gsplat_shutter_type(view.shutter_type),
            static_cast<uint32_t>(view.width),
            static_cast<uint32_t>(view.height),
            px, py,
            view.viewmat0.data(),
            view.has_rolling_shutter ? view.viewmat1.data() : nullptr,
            K,
            0u,
            radial_ptr,
            tang_ptr,
            prism_ptr);
        return {ray.ray_org, ray.ray_dir, ray.valid_flag};
    }
#endif // __CUDACC__

} // namespace geosun::splat::mesh
