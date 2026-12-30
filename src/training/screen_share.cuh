/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cmath>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace geosun::splat::training {

    namespace detail {

        [[nodiscard]]
#ifdef __CUDACC__
        __host__ __device__ __forceinline__
#else
        inline
#endif
            float ss_fabs(const float x) {
#ifdef __CUDA_ARCH__
            return fabsf(x);
#else
            return std::fabs(x);
#endif
        }

        [[nodiscard]]
#ifdef __CUDACC__
        __host__ __device__ __forceinline__
#else
        inline
#endif
            float ss_sqrt(const float x) {
#ifdef __CUDA_ARCH__
            return sqrtf(x);
#else
            return std::sqrt(x);
#endif
        }

        [[nodiscard]]
#ifdef __CUDACC__
        __host__ __device__ __forceinline__
#else
        inline
#endif
            float ss_fmax(const float a, const float b) {
#ifdef __CUDA_ARCH__
            return fmaxf(a, b);
#else
            return std::fmax(a, b);
#endif
        }

        [[nodiscard]]
#ifdef __CUDACC__
        __host__ __device__ __forceinline__
#else
        inline
#endif
            float ss_fmin(const float a, const float b) {
#ifdef __CUDA_ARCH__
            return fminf(a, b);
#else
            return std::fmin(a, b);
#endif
        }

        [[nodiscard]]
#ifdef __CUDACC__
        __host__ __device__ __forceinline__
#else
        inline
#endif
            float ss_log(const float x) {
#ifdef __CUDA_ARCH__
            return logf(x);
#else
            return std::log(x);
#endif
        }

        [[nodiscard]]
#ifdef __CUDACC__
        __host__ __device__ __forceinline__
#else
        inline
#endif
            float ss_exp(const float x) {
#ifdef __CUDA_ARCH__
            return expf(x);
#else
            return std::exp(x);
#endif
        }

        [[nodiscard]]
#ifdef __CUDACC__
        __host__ __device__ __forceinline__
#else
        inline
#endif
            float ss_hypot(const float a, const float b) {
#ifdef __CUDA_ARCH__
            return hypotf(a, b);
#else
            return std::hypot(a, b);
#endif
        }

        [[nodiscard]]
#ifdef __CUDACC__
        __host__ __device__ __forceinline__
#else
        inline
#endif
            bool ss_isfinite(const float x) {
#ifdef __CUDA_ARCH__
            return isfinite(x);
#else
            return std::isfinite(x);
#endif
        }

        // Exact positive root of 1 = q0 / (A0 + l) + q12 / (A_other + l) for secular lmax bounds.
        [[nodiscard]]
#ifdef __CUDACC__
        __host__ __device__ __forceinline__
#else
        inline
#endif
            float solve_2pole_lmax(const float q0, const float a0_sq, const float q12, const float a_other_sq) {
            const float x = a0_sq - q0;
            const float y = a_other_sq - q12;
            const float b = x + y;
            const float q012 = q0 * q12;
            const float c = x * y - q012;
            const float sdisc = ss_hypot(x - y, 2.0f * ss_sqrt(ss_fmax(q012, 0.0f)));
            if (b >= 0.0f) {
                return (c < 0.0f) ? ((-2.0f * c) / ss_fmax(b + sdisc, 1.0e-30f)) : 0.0f;
            }
            return 0.5f * (-b + sdisc);
        }

        // Exact root in [0, d] of q0 / t = 1 + q_other / (d - t) for secular mu = -lmin bounds.
        [[nodiscard]]
#ifdef __CUDACC__
        __host__ __device__ __forceinline__
#else
        inline
#endif
            float solve_2pole_t(const float q0, const float q_other, const float d) {
            const float b = d + q0 + q_other;
            const float c = q0 * d;
            const float sdisc = ss_hypot((d - q0) + q_other, 2.0f * ss_sqrt(ss_fmax(q0 * q_other, 0.0f)));
            return (2.0f * c) / ss_fmax(b + sdisc, 1.0e-30f);
        }

    } // namespace detail

    // Exact dimensionless angular / screen-share tan(theta_max / 2) in [0, 1] of the 3D
    // anisotropic Gaussian ellipsoid {x : ||S^{-1} R^T (x - mean)|| <= extend(opacity)}
    // viewed from cam, where theta_max is the exact maximum angular half-aperture of its
    // tangent cone from cam. Reduces identically to r / (max(d, r) + sqrt(max(d^2 - r^2, 0)))
    // for spheres, saturates to 1 iff cam lies inside the ellipsoid, and avoids inflating flat
    // near-camera surface tiles or ray-aligned needles to 1. Host and device.
    [[nodiscard]]
#ifdef __CUDACC__
    __host__ __device__
#endif
        inline float gaussian_screen_share(
            const float mean_x,
            const float mean_y,
            const float mean_z,
            const float cam_x,
            const float cam_y,
            const float cam_z,
            const float log_sx,
            const float log_sy,
            const float log_sz,
            const float qw,
            const float qx,
            const float qy,
            const float qz,
            const float opacity_raw) {
        using namespace detail;
        const float qn2 = qw * qw + qx * qx + qy * qy + qz * qz;
        if (!(qn2 >= 1.0e-8f) || !ss_isfinite(qn2))
            return 0.0f;

        const float opacity = 1.0f / (1.0f + ss_exp(-opacity_raw));
        if (!(opacity > (1.0f / 255.0f)))
            return 0.0f;
        // Floor the support-radius opacity at 0.35 (~3.0 sigma) for all render-visible splats
        // (opacity > 1/255) so semi-transparent ghost curtains (opacity 0.02..0.10, which render
        // as full-contour rings and bloat multi-tile intersections) cannot evade screen-share
        // clipping by trading central opacity for 1.7x-3x larger physical extent.
        const float eff_opacity = ss_fmax(opacity, 0.35f);
        const float extend_sq = 2.0f * ss_log(255.0f * eff_opacity);
        if (!(extend_sq > 0.0f))
            return 0.0f;
        const float extend = ss_sqrt(extend_sq);

        const float dx = mean_x - cam_x;
        const float dy = mean_y - cam_y;
        const float dz = mean_z - cam_z;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (!ss_isfinite(d2))
            return 0.0f;
        if (!(d2 > 0.0f))
            return 1.0f;

        if (log_sx != log_sx || log_sy != log_sy || log_sz != log_sz)
            return 0.0f;
        const float max_log = ss_fmax(log_sx, ss_fmax(log_sy, log_sz));
        const float min_log = ss_fmin(log_sx, ss_fmin(log_sy, log_sz));

        // Fast closed-form path for nearly spherical Gaussians (exact to <0.1%).
        if (min_log >= max_log - 1.0e-3f) {
            const float r = ss_exp(max_log) * extend;
            if (!(r > 0.0f))
                return 0.0f;
            if (!ss_isfinite(r))
                return 1.0f;
            const float d = ss_sqrt(d2);
            const float denom = ss_fmax(d, r) + ss_sqrt(ss_fmax(d2 - r * r, 0.0f));
            if (!(denom > 0.0f))
                return 1.0f;
            return ss_fmin(ss_fmax(r / denom, 0.0f), 1.0f);
        }

        const float a0_raw = ss_exp(log_sx) * extend;
        const float a1_raw = ss_exp(log_sy) * extend;
        const float a2_raw = ss_exp(log_sz) * extend;
        if (!ss_isfinite(a0_raw) || !ss_isfinite(a1_raw) || !ss_isfinite(a2_raw)) {
            return (a0_raw != a0_raw || a1_raw != a1_raw || a2_raw != a2_raw) ? 0.0f : 1.0f;
        }
        if (!(a0_raw > 0.0f) && !(a1_raw > 0.0f) && !(a2_raw > 0.0f))
            return 0.0f;

        // Rotate displacement into the ellipsoid's local frame: p = R^T * (mean - cam).
        // Matches gsplat_lfs::quat_to_rotmat layout (w, x, y, z) column-for-column.
        const float inv_qn = 1.0f / ss_sqrt(qn2);
        const float w = qw * inv_qn;
        const float x = qx * inv_qn;
        const float y = qy * inv_qn;
        const float z = qz * inv_qn;
        const float x2 = x * x, y2 = y * y, z2 = z * z;
        const float xy = x * y, xz = x * z, yz = y * z;
        const float wx = w * x, wy = w * y, wz = w * z;

        const float p0_abs = ss_fabs((1.0f - 2.0f * (y2 + z2)) * dx + (2.0f * (xy + wz)) * dy + (2.0f * (xz - wy)) * dz);
        const float p1_abs = ss_fabs((2.0f * (xy - wz)) * dx + (1.0f - 2.0f * (x2 + z2)) * dy + (2.0f * (yz + wx)) * dz);
        const float p2_abs = ss_fabs((2.0f * (xz + wy)) * dx + (2.0f * (yz - wx)) * dy + (1.0f - 2.0f * (x2 + y2)) * dz);

        // Exact camera-inside-ellipsoid check without zero-division on ultra-flat splats.
        if (p0_abs < a0_raw && p1_abs < a1_raw && p2_abs < a2_raw) {
            const float u0 = p0_abs / a0_raw;
            const float u1 = p1_abs / a1_raw;
            const float u2 = p2_abs / a2_raw;
            if (u0 * u0 + u1 * u1 + u2 * u2 <= 1.0f)
                return 1.0f;
        }

        // Normalize by d = ||p|| so Q = p_hat p_hat^T - diag(A0, A1, A2) is dimensionless.
        // The tangent cone from the camera satisfies tan^2(theta_max) = (-lambda_min(Q)) / lambda_max(Q),
        // giving share = tan(theta_max / 2) = sqrt(mu) / (sqrt(lmax) + sqrt(lmax + mu)) with mu = -lambda_min.
        const float inv_d = 1.0f / ss_sqrt(d2);
        const float p0 = p0_abs * inv_d;
        const float p1 = p1_abs * inv_d;
        const float p2 = p2_abs * inv_d;
        const float a0 = ss_fmin(a0_raw * inv_d, 1.0e6f);
        const float a1 = ss_fmin(a1_raw * inv_d, 1.0e6f);
        const float a2 = ss_fmin(a2_raw * inv_d, 1.0e6f);

        float A0 = a0 * a0, A1 = a1 * a1, A2 = a2 * a2;
        float q0 = p0 * p0, q1 = p1 * p1, q2 = p2 * p2;
        // Sort so A0 >= A1 >= A2.
        if (A0 < A1) {
            const float ta = A0; A0 = A1; A1 = ta;
            const float tq = q0; q0 = q1; q1 = tq;
        }
        if (A1 < A2) {
            const float ta = A1; A1 = A2; A2 = ta;
            const float tq = q1; q1 = q2; q2 = tq;
        }
        if (A0 < A1) {
            const float ta = A0; A0 = A1; A1 = ta;
            const float tq = q0; q0 = q1; q1 = tq;
        }
        if (!(A0 > 0.0f))
            return 0.0f;

        // 1) Unique positive eigenvalue lmax of Q: root of sum_k q_k / (A_k + l) = 1.
        const float lo1 = solve_2pole_lmax(q0, A0, q1 + q2, A1);
        const float lo2 = solve_2pole_lmax(q0 + q1, A0, q2, A2);
        const float hi1 = solve_2pole_lmax(q0, A0, q1 + q2, A2);
        const float hi2 = solve_2pole_lmax(q0 + q1, A1, q2, A2);
        float lo = ss_fmax(ss_fmax(lo1, lo2), ss_fmax(1.0f - (q0 * A0 + q1 * A1 + q2 * A2), 0.0f));
        float hi = ss_fmin(ss_fmin(hi1, hi2), 1.0f - A2);
        if (hi < lo)
            hi = lo;

        float lmax;
        if (hi <= lo * (1.0f + 1.0e-6f)) {
            lmax = 0.5f * (lo + hi);
        } else {
            float l = (lo > 0.0f) ? lo : (0.5f * hi);
            for (int iter = 0; iter < 8; ++iter) {
                const float d0 = A0 + l;
                const float d1 = A1 + l;
                const float d2_ = A2 + l;
                const float s0 = (q0 > 0.0f && d0 > 0.0f) ? (q0 / d0) : 0.0f;
                const float s1 = (q1 > 0.0f && d1 > 0.0f) ? (q1 / d1) : 0.0f;
                const float s2 = (q2 > 0.0f && d2_ > 0.0f) ? (q2 / d2_) : 0.0f;
                const float S = s0 + s1 + s2;
                if (S > 1.0f)
                    lo = l;
                else
                    hi = l;
                if (hi - lo <= 1.0e-6f * ss_fmax(l, 1.0e-30f))
                    break;
                float l_new = 0.5f * (lo + hi);
                if (S > 0.0f) {
                    const float inv_S = 1.0f / S;
                    const float dS_over_S =
                        ((s0 > 0.0f) ? ((s0 * inv_S) / d0) : 0.0f) +
                        ((s1 > 0.0f) ? ((s1 * inv_S) / d1) : 0.0f) +
                        ((s2 > 0.0f) ? ((s2 * inv_S) / d2_) : 0.0f);
                    if (dS_over_S > 0.0f) {
                        l_new = l + (S - 1.0f) / dS_over_S;
                    }
                }
                if (ss_fabs(l_new - l) <= 1.0e-6f * ss_fmax(l, 1.0e-30f)) {
                    l = l_new;
                    break;
                }
                if (l_new > lo && l_new < hi) {
                    l = l_new;
                } else {
                    l = (lo > 0.0f) ? ss_sqrt(lo * hi) : (0.5f * hi);
                }
            }
            lmax = l;
        }

        // 2) Negative-most eigenvalue -mu of Q with mu in [A1, A0], solving t = A0 - mu in [0, A0 - A1]:
        //    q0 / t = 1 + q1 / (d01 - t) + q2 / (d02 - t).
        const float d01 = A0 - A1;
        const float d02 = A0 - A2;
        float mu;
        if (d01 <= 1.0e-6f * A0 || q0 <= 1.0e-12f) {
            mu = A0;
        } else {
            const float q_at_a1 = q1 + ((d02 <= d01 * (1.0f + 1.0e-6f)) ? q2 : 0.0f);
            float t;
            if (q_at_a1 <= 0.0f &&
                (q0 / d01 - 1.0f - ((q2 > 0.0f && d02 > d01) ? (q2 / (d02 - d01)) : 0.0f)) >= 0.0f) {
                t = d01;
            } else {
                float t_lo = solve_2pole_t(q0, q1 + q2, d01);
                const float s_c = 1.0f + ((d02 > 0.0f) ? (q2 / d02) : 0.0f);
                float t_hi = ss_fmin(d01, solve_2pole_t(q0 / s_c, q1 / s_c, d01));
                if (t_hi < t_lo)
                    t_hi = t_lo;
                if (t_hi <= t_lo * (1.0f + 1.0e-6f)) {
                    t = 0.5f * (t_lo + t_hi);
                } else {
                    t = 0.5f * (t_lo + t_hi);
                    for (int iter = 0; iter < 8; ++iter) {
                        const float r1 = d01 - t;
                        const float r2 = d02 - t;
                        if (!(t > 0.0f && r1 > 0.0f && r2 > 0.0f))
                            break;
                        const float lhs = q0 / t;
                        const float t1 = (q1 > 0.0f) ? (q1 / r1) : 0.0f;
                        const float t2 = (q2 > 0.0f) ? (q2 / r2) : 0.0f;
                        const float rhs = 1.0f + t1 + t2;
                        if (lhs > rhs)
                            t_lo = t;
                        else
                            t_hi = t;
                        if (t_hi - t_lo <= 1.0e-6f * ss_fmax(t, 1.0e-30f))
                            break;
                        const float inv_rhs = 1.0f / rhs;
                        const float drhs_over_rhs =
                            ((t1 > 0.0f) ? ((t1 * inv_rhs) / r1) : 0.0f) +
                            ((t2 > 0.0f) ? ((t2 * inv_rhs) / r2) : 0.0f);
                        const float dlog = (1.0f / t) + drhs_over_rhs;
                        const float t_new = t + ss_log(lhs / rhs) / dlog;
                        if (ss_fabs(t_new - t) <= 1.0e-6f * ss_fmax(t, 1.0e-30f)) {
                            t = t_new;
                            break;
                        }
                        t = (t_new > t_lo && t_new < t_hi) ? t_new : (0.5f * (t_lo + t_hi));
                    }
                }
            }
            mu = ss_fmax(A0 - t, 0.0f);
        }

        const float denom = ss_sqrt(ss_fmax(lmax, 0.0f)) + ss_sqrt(ss_fmax(lmax + mu, 0.0f));
        if (!(denom > 0.0f))
            return 1.0f;
        return ss_fmin(ss_fmax(ss_sqrt(mu) / denom, 0.0f), 1.0f);
    }

    [[nodiscard]]
#ifdef __CUDACC__
    __host__ __device__
#endif
        inline bool screen_share_cap_active(const float max_screen_share) {
        return max_screen_share > 0.0f && max_screen_share < 1.0f;
    }

    [[nodiscard]]
#ifdef __CUDACC__
    __host__ __device__
#endif
        inline float screen_share_clip_target_log_scale(
            const float max_log_scale,
            const float share,
            const float limit) {
        if (!(limit > 0.0f) || !(limit < 1.0f) || !(share > limit))
            return max_log_scale;
        const float delta = detail::ss_fmin(detail::ss_log(share / limit), detail::ss_log(2.0f));
        return max_log_scale - delta;
    }

    // Synchronize tracked max angular screen-share after log_scales shrink from
    // old_max_log to new_max_log. Matches the linear scale ratio used by
    // screen_share_clip_target_log_scale and decay_screen_share_after_clip:
    //   share_new = share * exp(new_max_log - old_max_log)  when new_max_log < old_max_log.
    // Leaves share unchanged on growth, non-positive share, or non-finite inputs
    // so lazy ss_active_block monotonicity is preserved.
    [[nodiscard]]
#ifdef __CUDACC__
    __host__ __device__ __forceinline__
#else
    inline
#endif
        float screen_share_after_log_scale_change(
            const float share,
            const float old_max_log,
            const float new_max_log) {
        if (!(share > 0.0f) || !detail::ss_isfinite(share) ||
            !detail::ss_isfinite(old_max_log) || !detail::ss_isfinite(new_max_log) ||
            !(new_max_log < old_max_log)) {
            return share;
        }
        return share * detail::ss_exp(new_max_log - old_max_log);
    }

#ifdef __CUDACC__
    __device__ __forceinline__ void atomic_max_float(float* addr, const float val) {
        int* const addr_i = reinterpret_cast<int*>(addr);
        int old = *addr_i;
        while (true) {
            const float old_f = __int_as_float(old);
            if (old_f >= val)
                return;
            const int assumed = old;
            old = atomicCAS(addr_i, assumed, __float_as_int(val));
            if (old == assumed)
                return;
        }
    }

    __device__ __forceinline__ float screen_share_hinge_axis_weight(
        const float log_s_axis,
        const float log_s_max) {
        return __expf((log_s_axis - log_s_max) * 2.0f);
    }

    __device__ __forceinline__ float screen_share_hinge_extra_grad(
        const float share,
        const float limit,
        const float penalty,
        const float old_v,
        const float bias_correction2_sqrt_rcp,
        const float eps) {
        if (!(limit > 0.0f) || !(limit < 1.0f) || !(share > limit) || !(penalty > 0.0f))
            return 0.0f;
        const float hinge = penalty * log2f(share / limit);
        const float denom = sqrtf(old_v) * bias_correction2_sqrt_rcp + eps;
        return hinge * denom;
    }
#endif

} // namespace geosun::splat::training
