/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

// A learned sky behind the scene: the background colour of a pixel is
//   bg = max(0.5 + sum_k c_k Y_k(d), 0)
// with d the unit world direction of the pixel's ray and Y_k the real spherical harmonics up to degree three. Zero
// coefficients give a neutral grey. Host and device share these functions, so tests evaluate the same model in double.

#include "core/skybox_sh_snapshot.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#if defined(__CUDACC__)
#define LFS_SKY_HD __host__ __device__ __forceinline__
#else
#define LFS_SKY_HD inline
#endif

namespace geosun::splat::training::background_sh {

    inline constexpr int kMaxDegree = geosun::splat::core::kSkyboxShMaxDegree;
    inline constexpr int kMaxCoeffs = geosun::splat::core::kSkyboxShMaxCoeffs;
    inline constexpr float kColorOffset = geosun::splat::core::kSkyboxShColorOffset;

    LFS_SKY_HD constexpr int num_coeffs(const int degree) { return geosun::splat::core::skybox_sh_num_coeffs(degree); }

    // Real spherical harmonics of the unit direction (x, y, z), in the order and sign convention of the splat colours,
    // up to degree three. Writes num_coeffs(Degree) values.
    template <int Degree, typename T>
    LFS_SKY_HD void eval_basis(const T x, const T y, const T z, T* out) {
        geosun::splat::core::eval_sh_basis<Degree, T>(x, y, z, out);
    }

    // Camera model codes, the values of geosun::splat::core::CameraModelType.
    inline constexpr int kModelPinhole = 0;
    inline constexpr int kModelOrtho = 1;
    inline constexpr int kModelFisheye = 2;
    inline constexpr int kModelEquirectangular = 3;
    inline constexpr int kModelThinPrismFisheye = 4;

    template <typename T>
    struct CameraDistortion {
        T radial[6]{};
        T tangential[4]{};
        bool has_distortion = false;
    };

    namespace detail {

        template <typename T>
        LFS_SKY_HD bool is_finite(const T v) {
#ifdef __CUDA_ARCH__
            return isfinite(v);
#else
            return std::isfinite(v);
#endif
        }

        template <typename T, size_t N>
        LFS_SKY_HD T eval_poly_horner(const std::array<T, N>& coeffs, const T x) {
            T y = T(0);
            for (size_t i = N; i > 0; --i) {
                y = x * y + coeffs[i - 1];
            }
            return y;
        }

        template <typename T, size_t N>
        LFS_SKY_HD T eval_poly_odd_horner(const std::array<T, N>& coeffs, const T x) {
            return x * eval_poly_horner(coeffs, x * x);
        }

        template <typename T, size_t N>
        LFS_SKY_HD T eval_poly_even_horner(const std::array<T, N>& coeffs, const T x) {
            return eval_poly_horner(coeffs, x * x);
        }

        // Mirrors compute_opencv_fisheye_max_angle in gsplat/Cameras.cuh.
        template <typename T>
        LFS_SKY_HD T compute_opencv_fisheye_max_angle(const T a, const T b, const T c) {
            const T inf_val = std::numeric_limits<T>::max();
            if (c == T(0)) {
                if (b == T(0)) {
                    return a >= T(0) ? inf_val : (-T(1) / a);
                }
                T delta = a * a - T(4) * b;
                if (delta >= T(0)) {
                    delta = std::sqrt(delta) - a;
                    if (delta > T(0)) {
                        return T(2) / delta;
                    }
                }
            } else {
                const T boc = b / c;
                const T boc2 = boc * boc;
                const T t1 = (T(9) * a * boc - T(2) * b * boc2 - T(27)) / c;
                const T t2 = T(3) * a / c - boc2;
                const T delta = t1 * t1 + T(4) * t2 * t2 * t2;
                if (delta >= T(0)) {
                    const T d2 = std::sqrt(delta);
                    const T cube_root = std::cbrt((d2 + t1) / T(2));
                    if (cube_root != T(0)) {
                        const T soln = (cube_root - (t2 / cube_root) - boc) / T(3);
                        if (soln > T(0)) {
                            return soln;
                        }
                    }
                } else {
                    const T theta = std::atan2(std::sqrt(-delta), t1) / T(3);
                    constexpr T two_third_pi = T(2) * T(3.14159265358979323846) / T(3);
                    const T t3 = T(2) * std::sqrt(-t2);
                    T soln = inf_val;
                    for (int i = -1; i <= 1; ++i) {
                        const T angle = theta + static_cast<T>(i) * two_third_pi;
                        const T s = (t3 * std::cos(angle) - boc) / T(3);
                        if (s > T(0)) {
                            soln = std::min(soln, s);
                        }
                    }
                    return soln;
                }
            }
            return inf_val;
        }

        template <typename T>
        LFS_SKY_HD T solve_fisheye_theta(const std::array<T, 5>& forward_poly_odd,
                                         const std::array<T, 5>& dforward_poly_even,
                                         const T init_slope,
                                         const T target_delta,
                                         bool& converged) {
            T theta = init_slope * target_delta;
            converged = false;
            for (int iter = 0; iter < 20; ++iter) {
                const T dfdx = eval_poly_even_horner(dforward_poly_even, theta);
                if (dfdx == T(0) || !is_finite(dfdx)) {
                    break;
                }
                const T residual = eval_poly_odd_horner(forward_poly_odd, theta) - target_delta;
                const T dx = residual / dfdx;
                theta -= dx;
                if (std::abs(dx) < T(1e-6)) {
                    converged = true;
                    break;
                }
            }
            return theta;
        }

        template <typename T>
        LFS_SKY_HD T fisheye_max_angle(const T k1, const T k2, const T k3, const T k4,
                                       const int width, const int height,
                                       const T fx, const T fy, const T cx, const T cy,
                                       const std::array<T, 5>& dforward_poly_even) {
            constexpr T pi_val = T(3.14159265358979323846);
            T max_angle = std::numeric_limits<T>::max();
            if (k4 == T(0)) {
                const T r = compute_opencv_fisheye_max_angle(T(3) * k1, T(5) * k2, T(7) * k3);
                max_angle = r > T(0) && is_finite(r) ? std::sqrt(r) : std::numeric_limits<T>::max();
            } else {
                const std::array<T, 4> ddforward_poly_odd{T(6) * k1, T(20) * k2, T(42) * k3, T(72) * k4};
                T x = T(1.57);
                bool converged = false;
                for (int iter = 0; iter < 20; ++iter) {
                    const T dfdx = eval_poly_odd_horner(ddforward_poly_odd, x);
                    if (dfdx == T(0) || !is_finite(dfdx)) {
                        break;
                    }
                    const T dx = eval_poly_even_horner(dforward_poly_even, x) / dfdx;
                    x -= dx;
                    if (std::abs(dx) < T(1e-6)) {
                        converged = true;
                        break;
                    }
                }
                max_angle = (converged && x > T(0)) ? x : std::numeric_limits<T>::max();
            }
            const T max_diag_x = std::max(static_cast<T>(width) - cx, cx);
            const T max_diag_y = std::max(static_cast<T>(height) - cy, cy);
            const T max_radius_pixels = std::sqrt(max_diag_x * max_diag_x + max_diag_y * max_diag_y);
            return std::min(std::min(max_angle, pi_val),
                            std::max(max_radius_pixels / fx, max_radius_pixels / fy));
        }

    } // namespace detail

    // Unit direction in the camera's axes (x right, y down, z forward) through the centre of pixel (px, py).
    // Matches gsplat's OpenCVFisheyeCameraModel, ThinPrismFisheyeCameraModel, and OpenCVPinholeCameraModel
    // unprojection when distortion is supplied, falling back to a finite ideal ray if an out-of-FOV pixel
    // fails to converge.
    template <typename T>
    LFS_SKY_HD void camera_ray(const int model, const int px, const int py, const int width, const int height,
                               const T fx, const T fy, const T cx, const T cy,
                               const CameraDistortion<T>& dist, T dir[3], bool* valid_out = nullptr) {
        const T sx = static_cast<T>(px) + T(0.5);
        const T sy = static_cast<T>(py) + T(0.5);
        if (valid_out)
            *valid_out = true;
        if (model == kModelOrtho) {
            dir[0] = T(0);
            dir[1] = T(0);
            dir[2] = T(1);
            return;
        }
        if (model == kModelEquirectangular) {
            constexpr T PI = T(3.14159265358979323846);
            const T azimuth = T(2) * PI * (sx / static_cast<T>(width) - T(0.5));
            const T elevation = PI * (sy / static_cast<T>(height) - T(0.5));
            const T ce = std::cos(elevation);
            dir[0] = ce * std::sin(azimuth);
            dir[1] = std::sin(elevation);
            dir[2] = ce * std::cos(azimuth);
            return;
        }
        const T u = (sx - cx) / fx;
        const T v = (sy - cy) / fy;
        if (model == kModelFisheye) {
            if (dist.has_distortion) {
                const T k1 = dist.radial[0];
                const T k2 = dist.radial[1];
                const T k3 = dist.radial[2];
                const T k4 = dist.radial[3];
                const std::array<T, 5> forward_poly_odd{T(1), k1, k2, k3, k4};
                const std::array<T, 5> dforward_poly_even{T(1), T(3) * k1, T(5) * k2, T(7) * k3, T(9) * k4};
                const T max_angle = detail::fisheye_max_angle(k1, k2, k3, k4, width, height, fx, fy, cx, cy,
                                                              dforward_poly_even);
                const T max_norm_dist = detail::eval_poly_odd_horner(forward_poly_odd, max_angle);
                const T delta = std::sqrt(u * u + v * v);
                if (max_norm_dist > T(0) && detail::is_finite(max_norm_dist)) {
                    bool converged = false;
                    const T theta = detail::solve_fisheye_theta(
                        forward_poly_odd, dforward_poly_even, max_angle / max_norm_dist, delta, converged);
                    if (converged && theta >= T(0) && theta < max_angle) {
                        if (delta >= T(1e-6)) {
                            const T s = std::sin(theta) / delta;
                            dir[0] = s * u;
                            dir[1] = s * v;
                            dir[2] = std::cos(theta);
                        } else {
                            dir[0] = T(0);
                            dir[1] = T(0);
                            dir[2] = T(1);
                        }
                        return;
                    }
                }
                if (valid_out)
                    *valid_out = false;
            }
            const T theta = std::sqrt(u * u + v * v);
            const T s = theta > T(1e-7) ? std::sin(theta) / theta : T(1);
            dir[0] = s * u;
            dir[1] = s * v;
            dir[2] = std::cos(theta);
            return;
        }
        if (model == kModelThinPrismFisheye) {
            if (dist.has_distortion) {
                const T k1 = dist.radial[0];
                const T k2 = dist.radial[1];
                const T k3 = dist.radial[2];
                const T k4 = dist.radial[3];
                const T p1 = dist.tangential[0];
                const T p2 = dist.tangential[1];
                const T sx1 = dist.tangential[2];
                const T sy1 = dist.tangential[3];
                const std::array<T, 5> forward_poly_odd{T(1), k1, k2, k3, k4};
                const std::array<T, 5> dforward_poly_even{T(1), T(3) * k1, T(5) * k2, T(7) * k3, T(9) * k4};
                const T max_angle = detail::fisheye_max_angle(k1, k2, k3, k4, width, height, fx, fy, cx, cy,
                                                              dforward_poly_even);
                const T max_norm_dist = std::max(
                    static_cast<T>(width) / T(2) / fx,
                    static_cast<T>(height) / T(2) / fy);
                if (max_norm_dist > T(0) && detail::is_finite(max_norm_dist)) {
                    const T init_slope = max_angle / max_norm_dist;
                    T rx = u;
                    T ry = v;
                    T tx = T(0);
                    T ty = T(0);
                    T theta = T(0);
                    bool ok = true;
                    for (int outer = 0; outer <= 5; ++outer) {
                        if (outer > 0) {
                            const T r2 = tx * tx + ty * ty;
                            const T px_term = T(2) * p1 * tx * ty + p2 * (r2 + T(2) * tx * tx) + sx1 * r2;
                            const T py_term = p1 * (r2 + T(2) * ty * ty) + T(2) * p2 * tx * ty + sy1 * r2;
                            rx = u - px_term;
                            ry = v - py_term;
                        }
                        const T thetad = std::sqrt(rx * rx + ry * ry);
                        bool converged = false;
                        theta = detail::solve_fisheye_theta(
                            forward_poly_odd, dforward_poly_even, init_slope, thetad, converged);
                        if (!converged || theta < T(0) || theta >= max_angle) {
                            ok = false;
                            break;
                        }
                        if (thetad >= T(1e-6)) {
                            const T scale = theta / thetad;
                            tx = rx * scale;
                            ty = ry * scale;
                        } else {
                            tx = T(0);
                            ty = T(0);
                        }
                    }
                    if (ok) {
                        if (theta >= T(1e-6)) {
                            const T s = std::sin(theta) / theta;
                            dir[0] = s * tx;
                            dir[1] = s * ty;
                            dir[2] = std::cos(theta);
                        } else {
                            dir[0] = T(0);
                            dir[1] = T(0);
                            dir[2] = T(1);
                        }
                        return;
                    }
                }
                if (valid_out)
                    *valid_out = false;
            }
            const T theta = std::sqrt(u * u + v * v);
            const T s = theta > T(1e-7) ? std::sin(theta) / theta : T(1);
            dir[0] = s * u;
            dir[1] = s * v;
            dir[2] = std::cos(theta);
            return;
        }
        if (dist.has_distortion) {
            const T k1 = dist.radial[0];
            const T k2 = dist.radial[1];
            const T k3 = dist.radial[2];
            const T k4 = dist.radial[3];
            const T k5 = dist.radial[4];
            const T k6 = dist.radial[5];
            const T p1 = dist.tangential[0];
            const T p2 = dist.tangential[1];
            T x = u;
            T y = v;
            bool converged = false;
            for (int iter = 0; iter < 5; ++iter) {
                const T r = x * x + y * y;
                const T alpha = T(1) + r * (k1 + r * (k2 + r * k3));
                const T beta = T(1) + r * (k4 + r * (k5 + r * k6));
                if (beta == T(0))
                    break;
                const T d = alpha / beta;
                if (d <= T(0))
                    break;
                const T f_x = d * x + T(2) * p1 * x * y + p2 * (r + T(2) * x * x) - u;
                const T f_y = d * y + T(2) * p2 * x * y + p1 * (r + T(2) * y * y) - v;
                const T alpha_r = k1 + r * (T(2) * k2 + r * (T(3) * k3));
                const T beta_r = k4 + r * (T(2) * k5 + r * (T(3) * k6));
                const T d_r = (alpha_r * beta - alpha * beta_r) / (beta * beta);
                const T d_x = T(2) * x * d_r;
                const T d_y = T(2) * y * d_r;
                const T fx_x = d + d_x * x + T(2) * p1 * y + T(6) * p2 * x;
                const T fx_y = d_y * x + T(2) * p1 * x + T(2) * p2 * y;
                const T fy_x = d_x * y + T(2) * p2 * y + T(2) * p1 * x;
                const T fy_y = d + d_y * y + T(2) * p2 * x + T(6) * p1 * y;
                const T det = fx_y * fy_x - fx_x * fy_y;
                if (std::abs(det) < T(1e-6))
                    break;
                const T dx = (f_x * fy_y - f_y * fx_y) / det;
                const T dy = (f_y * fx_x - f_x * fy_x) / det;
                x += dx;
                y += dy;
                if (std::abs(dx) < T(1e-6) && std::abs(dy) < T(1e-6)) {
                    converged = true;
                    break;
                }
            }
            if (converged) {
                const T inv = T(1) / std::sqrt(x * x + y * y + T(1));
                dir[0] = x * inv;
                dir[1] = y * inv;
                dir[2] = inv;
                return;
            }
            if (valid_out)
                *valid_out = false;
        }
        const T inv = T(1) / std::sqrt(u * u + v * v + T(1));
        dir[0] = u * inv;
        dir[1] = v * inv;
        dir[2] = inv;
    }

    template <typename T>
    LFS_SKY_HD void camera_ray(const int model, const int px, const int py, const int width, const int height,
                               const T fx, const T fy, const T cx, const T cy, T dir[3]) {
        camera_ray(model, px, py, width, height, fx, fy, cx, cy, CameraDistortion<T>{}, dir);
    }

    // Applies inverse rolling-shutter rotation exp(-s [w]x) to a camera-space ray before world_direction,
    // matching rolling_shutter.cpp's SO(3) model R_w2c(s) = exp(s [w]x) R_w2c.
    template <typename T>
    LFS_SKY_HD void apply_rolling_shutter_ray(const T rot[3], const T s, T cam[3]) {
        const T wx = -s * rot[0];
        const T wy = -s * rot[1];
        const T wz = -s * rot[2];
        const T theta2 = wx * wx + wy * wy + wz * wz;
        if (theta2 <= T(0))
            return;
        const T theta = std::sqrt(theta2);
        const T a = theta < T(1e-4) ? (T(1) - theta2 / T(6)) : (std::sin(theta) / theta);
        const T b = theta < T(1e-4) ? (T(0.5) - theta2 / T(24)) : ((T(1) - std::cos(theta)) / theta2);
        // k x cam
        const T kx = wy * cam[2] - wz * cam[1];
        const T ky = wz * cam[0] - wx * cam[2];
        const T kz = wx * cam[1] - wy * cam[0];
        // k x (k x cam)
        const T k2x = wy * kz - wz * ky;
        const T k2y = wz * kx - wx * kz;
        const T k2z = wx * ky - wy * kx;
        cam[0] += a * kx + b * k2x;
        cam[1] += a * ky + b * k2y;
        cam[2] += a * kz + b * k2z;
    }

    // world = R^T camera, R the rotation of the row-major world-to-camera matrix.
    template <typename T>
    LFS_SKY_HD void world_direction(const float* w2c, const T cam[3], T world[3]) {
        world[0] = T(w2c[0]) * cam[0] + T(w2c[4]) * cam[1] + T(w2c[8]) * cam[2];
        world[1] = T(w2c[1]) * cam[0] + T(w2c[5]) * cam[1] + T(w2c[9]) * cam[2];
        world[2] = T(w2c[2]) * cam[0] + T(w2c[6]) * cam[1] + T(w2c[10]) * cam[2];
    }

} // namespace geosun::splat::training::background_sh
