/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "gui/cuda_renderer.hpp"
#include "gui/nav_camera.hpp"

#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace geosun::splat::gui {

    enum class MeshDisplayMode : int {
        Textured = 0,
        Shaded = 1,
        Normal = 2,
        LodLevel = 3,
    };

    struct MeshRenderSettings {
        MeshDisplayMode display_mode = MeshDisplayMode::Textured;
        bool wireframe_overlay = false;
        bool backface_culling = false;
        float lod_bias = 1.0f;
        bool lod_freeze = false;
        std::array<float, 3> bg_rgb{0.043f, 0.047f, 0.059f};
    };

    struct MeshCameraParams {
        std::array<float, 9> r_w2c{}; // row-major 3x3 OpenCV world-to-camera rotation
        glm::dvec3 cam_world{0.0};
        float fx = 0.0f;
        float fy = 0.0f;
        float cx = 0.0f;
        float cy = 0.0f;
        int width = 0;
        int height = 0;
        float near_z = 0.05f;
        bool forced_perspective_fallback = false;
    };

    struct FrustumPlanes {
        // Unit-normal inward-facing planes (nx, ny, nz, d) in OpenCV camera space:
        // Left, Right, Top, Bottom, Near, Far.
        std::array<glm::vec4, 6> planes{};
    };

    namespace detail {

        inline void compute_uniform_camera_intrinsics(
            const CameraEntry& cam,
            const int width,
            const int height,
            float& fx,
            float& fy,
            float& cx,
            float& cy) noexcept {
            const float sx = static_cast<float>(width) / static_cast<float>(cam.width);
            const float sy = static_cast<float>(height) / static_cast<float>(cam.height);
            const float s = std::min(sx, sy);
            fx = cam.fx * s;
            fy = cam.fy * s;
            cx = 0.5f * static_cast<float>(width) + (cam.cx - 0.5f * static_cast<float>(cam.width)) * s;
            cy = 0.5f * static_cast<float>(height) + (cam.cy - 0.5f * static_cast<float>(cam.height)) * s;
        }

        [[nodiscard]] inline glm::dmat3 w2c_row_major_to_dmat3(const std::array<float, 9>& r) noexcept {
            // GLM matrices are column-major: constructor arguments are columns 0, 1, 2.
            return glm::dmat3(
                glm::dvec3(r[0], r[3], r[6]),
                glm::dvec3(r[1], r[4], r[7]),
                glm::dvec3(r[2], r[5], r[8]));
        }

        [[nodiscard]] inline glm::dmat4 build_tile_cam_dmatrix(
            const MeshCameraParams& cam,
            const glm::dmat4& tile_world_transform) noexcept {
            const glm::dmat3 r_w2c = w2c_row_major_to_dmat3(cam.r_w2c);
            const glm::dmat3 tile_rot(tile_world_transform);
            const glm::dmat3 cam_rot = r_w2c * tile_rot;
            const glm::dvec3 d_trans = glm::dvec3(tile_world_transform[3]) - cam.cam_world;
            const glm::dvec3 cam_trans = r_w2c * d_trans;

            glm::dmat4 m(1.0);
            m[0] = glm::dvec4(cam_rot[0], 0.0);
            m[1] = glm::dvec4(cam_rot[1], 0.0);
            m[2] = glm::dvec4(cam_rot[2], 0.0);
            m[3] = glm::dvec4(cam_trans, 1.0);
            return m;
        }

        [[nodiscard]] inline glm::vec4 normalize_plane(
            const double nx,
            const double ny,
            const double nz,
            const double d) noexcept {
            const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (!(len > 1e-12) || !std::isfinite(len)) {
                return glm::vec4(0.0f);
            }
            const double inv = 1.0 / len;
            return glm::vec4(
                static_cast<float>(nx * inv),
                static_cast<float>(ny * inv),
                static_cast<float>(nz * inv),
                static_cast<float>(d * inv));
        }

    } // namespace detail

    [[nodiscard]] inline MeshCameraParams compute_mesh_camera_params(
        const NavCamera& nav,
        const CameraEntry* locked_cam,
        const ViewportLensMode lens_mode,
        const glm::dvec3& scene_origin,
        const float scene_diag,
        const int width,
        const int height) {
        MeshCameraParams out{};
        out.r_w2c = nav.worldToCameraMatrix3x3();
        out.cam_world = scene_origin + glm::dvec3(nav.position());
        out.width = width;
        out.height = height;

        if (lens_mode == ViewportLensMode::MatchCamera &&
            locked_cam != nullptr &&
            locked_cam->width > 0 &&
            locked_cam->height > 0 &&
            !nav.isGliding()) {
            if (locked_cam->model_type == core::CameraModelType::PINHOLE) {
                detail::compute_uniform_camera_intrinsics(
                    *locked_cam, width, height, out.fx, out.fy, out.cx, out.cy);
                out.forced_perspective_fallback = false;
            } else {
                const ViewportIntrinsics intr = nav.intrinsicsForSize(width, height);
                out.fx = intr.fx;
                out.fy = intr.fy;
                out.cx = intr.cx;
                out.cy = intr.cy;
                out.forced_perspective_fallback = true;
            }
        } else if (lens_mode == ViewportLensMode::Fisheye ||
                   lens_mode == ViewportLensMode::Equirectangular) {
            const ViewportIntrinsics intr = nav.intrinsicsForSize(width, height);
            out.fx = intr.fx;
            out.fy = intr.fy;
            out.cx = intr.cx;
            out.cy = intr.cy;
            out.forced_perspective_fallback = true;
        } else {
            const ViewportIntrinsics intr = nav.intrinsicsForSize(width, height);
            out.fx = intr.fx;
            out.fy = intr.fy;
            out.cx = intr.cx;
            out.cy = intr.cy;
            out.forced_perspective_fallback = false;
        }

        const float raw_near = (std::isfinite(scene_diag) && scene_diag > 0.0f)
                                   ? (scene_diag * 1e-4f)
                                   : 0.05f;
        float near_z = std::clamp(raw_near, 0.01f, 0.5f);
        if (nav.orbitDistance() < 5.0f) {
            near_z = std::min(near_z, 0.05f);
        }
        out.near_z = std::clamp(near_z, 0.01f, 0.5f);
        return out;
    }

    [[nodiscard]] inline glm::mat4 build_tile_cam_matrix(
        const MeshCameraParams& cam,
        const glm::dmat4& tile_world_transform) noexcept {
        return glm::mat4(detail::build_tile_cam_dmatrix(cam, tile_world_transform));
    }

    [[nodiscard]] inline glm::mat4 build_tile_clip_matrix(
        const MeshCameraParams& cam,
        const glm::dmat4& tile_world_transform) noexcept {
        if (cam.width <= 0 || cam.height <= 0) {
            return glm::mat4(0.0f);
        }
        const double w = static_cast<double>(cam.width);
        const double h = static_cast<double>(cam.height);
        const double fx = static_cast<double>(cam.fx);
        const double fy = static_cast<double>(cam.fy);
        const double cx = static_cast<double>(cam.cx);
        const double cy = static_cast<double>(cam.cy);
        const double near_z = static_cast<double>(cam.near_z);

        // OpenCV camera space (+X right, +Y down, +Z forward) -> D3D11 NDC with Reversed-Z infinite far:
        //   clip.x = (2*fx/W)*xc + (2*cx/W - 1)*zc
        //   clip.y = -(2*fy/H)*yc + (1 - 2*cy/H)*zc
        //   clip.z = near_z
        //   clip.w = zc
        glm::dmat4 proj(0.0);
        proj[0][0] = (2.0 * fx) / w;
        proj[1][1] = (-2.0 * fy) / h;
        proj[2][0] = (2.0 * cx) / w - 1.0;
        proj[2][1] = 1.0 - (2.0 * cy) / h;
        proj[2][3] = 1.0;
        proj[3][2] = near_z;

        const glm::dmat4 cam_d = detail::build_tile_cam_dmatrix(cam, tile_world_transform);
        return glm::mat4(proj * cam_d);
    }

    [[nodiscard]] inline FrustumPlanes extract_frustum_planes(const MeshCameraParams& cam) noexcept {
        FrustumPlanes out{};
        if (cam.width <= 0 || cam.height <= 0 || cam.fx <= 0.0f || cam.fy <= 0.0f) {
            return out;
        }
        const double w = static_cast<double>(cam.width);
        const double h = static_cast<double>(cam.height);
        const double fx = static_cast<double>(cam.fx);
        const double fy = static_cast<double>(cam.fy);
        const double cx = static_cast<double>(cam.cx);
        const double cy = static_cast<double>(cam.cy);

        out.planes[0] = detail::normalize_plane(fx, 0.0, cx, 0.0);         // Left
        out.planes[1] = detail::normalize_plane(-fx, 0.0, w - cx, 0.0);    // Right
        out.planes[2] = detail::normalize_plane(0.0, fy, cy, 0.0);         // Top
        out.planes[3] = detail::normalize_plane(0.0, -fy, h - cy, 0.0);    // Bottom
        out.planes[4] = glm::vec4(0.0f, 0.0f, 1.0f, -cam.near_z);          // Near
        out.planes[5] = glm::vec4(0.0f, 0.0f, -1.0f, 1.0e30f);             // Far (effectively infinite)
        return out;
    }

    [[nodiscard]] inline bool sphere_in_frustum(
        const FrustumPlanes& f,
        const MeshCameraParams& cam,
        const glm::dvec3& world_center,
        const double radius) noexcept {
        if (!std::isfinite(radius) || radius < 0.0) {
            return false;
        }
        const glm::dvec3 rel = world_center - cam.cam_world;
        const glm::dvec3 p_cam(
            static_cast<double>(cam.r_w2c[0]) * rel.x +
                static_cast<double>(cam.r_w2c[1]) * rel.y +
                static_cast<double>(cam.r_w2c[2]) * rel.z,
            static_cast<double>(cam.r_w2c[3]) * rel.x +
                static_cast<double>(cam.r_w2c[4]) * rel.y +
                static_cast<double>(cam.r_w2c[5]) * rel.z,
            static_cast<double>(cam.r_w2c[6]) * rel.x +
                static_cast<double>(cam.r_w2c[7]) * rel.y +
                static_cast<double>(cam.r_w2c[8]) * rel.z);
        if (!std::isfinite(p_cam.x) || !std::isfinite(p_cam.y) || !std::isfinite(p_cam.z)) {
            return false;
        }
        for (const glm::vec4& pl : f.planes) {
            const double dist =
                static_cast<double>(pl.x) * p_cam.x +
                static_cast<double>(pl.y) * p_cam.y +
                static_cast<double>(pl.z) * p_cam.z +
                static_cast<double>(pl.w);
            if (dist < -radius) {
                return false;
            }
        }
        return true;
    }

} // namespace geosun::splat::gui
