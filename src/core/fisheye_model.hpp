/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LFS_FISHEYE_HD __host__ __device__ __forceinline__
#else
#define LFS_FISHEYE_HD inline
#endif

namespace geosun::splat::core::fisheye {

    namespace detail {

        template <typename T>
        LFS_FISHEYE_HD bool is_finite_val(const T v) {
#ifdef __CUDA_ARCH__
            return isfinite(v);
#else
            return std::isfinite(v);
#endif
        }

        template <typename T, size_t N>
        LFS_FISHEYE_HD T eval_poly_horner(const std::array<T, N>& coeffs, const T x) {
            T y = T(0);
            for (size_t i = N; i > 0; --i) {
                y = x * y + coeffs[i - 1];
            }
            return y;
        }

        template <typename T, size_t N>
        LFS_FISHEYE_HD T eval_poly_odd_horner(const std::array<T, N>& coeffs, const T x) {
            return x * eval_poly_horner(coeffs, x * x);
        }

        template <typename T, size_t N>
        LFS_FISHEYE_HD T eval_poly_even_horner(const std::array<T, N>& coeffs, const T x) {
            return eval_poly_horner(coeffs, x * x);
        }

    } // namespace detail

    // Find the smallest positive angle in (0, PI] where the OpenCV fisheye radial derivative
    //   f'(theta) = 1 + 3*k1*u + 5*k2*u^2 + 7*k3*u^3 + 9*k4*u^4 = P(u),  u = theta^2
    // vanishes, using two-level Rolle bracketing:
    //   1. Solve the quadratic P''(u) = 0 with the cancellation-free Citardauq formula (no division by k4).
    //   2. On each monotonic interval of P'(u), locate roots of P'(u) = 0 by safeguarded Newton-bisection.
    //   3. On each monotonic interval of P(u), locate the smallest positive root of P(u) = 0.
    // Then, if f(theta_turn) exceeds 1.25 * max_distorted_radius, monotonically invert
    // f(theta) = 1.25 * max_distorted_radius on [0, theta_turn] so max_angle lives strictly
    // in undistorted angle space while preserving UT in-image margin headroom.
    template <typename T>
    LFS_FISHEYE_HD T compute_fisheye_max_angle(
        const T k1_in, const T k2_in, const T k3_in, const T k4_in,
        const T max_distorted_radius_in) {
        constexpr double kPi = 3.14159265358979323846;
        constexpr double kPiSq = kPi * kPi;
        const double k1 = static_cast<double>(k1_in);
        const double k2 = static_cast<double>(k2_in);
        const double k3 = static_cast<double>(k3_in);
        const double k4 = static_cast<double>(k4_in);

        const double a = 3.0 * k1;
        const double b = 5.0 * k2;
        const double c = 7.0 * k3;
        const double d = 9.0 * k4;

        auto eval_P = [&](const double u) -> double {
            return 1.0 + u * (a + u * (b + u * (c + u * d)));
        };
        auto eval_dP = [&](const double u) -> double {
            return a + u * (2.0 * b + u * (3.0 * c + u * (4.0 * d)));
        };
        auto eval_ddP = [&](const double u) -> double {
            return 2.0 * b + u * (6.0 * c + u * (12.0 * d));
        };
        auto eval_f = [&](const double theta) -> double {
            const double u = theta * theta;
            return theta * (1.0 + u * (k1 + u * (k2 + u * (k3 + u * k4))));
        };

        // Level 1: real roots of quadratic P''(u) = q2*u^2 + q1*u + q0 = 0 in (0, pi^2).
        double infl[4];
        int n_infl = 0;
        infl[n_infl++] = 0.0;
        auto push_infl = [&](const double u) {
            if (u > 0.0 && u < kPiSq && detail::is_finite_val(u)) {
                infl[n_infl++] = u;
            }
        };

        const double q0 = 2.0 * b;
        const double q1 = 6.0 * c;
        const double q2 = 12.0 * d;
        if (q2 == 0.0) {
            if (q1 != 0.0) {
                push_infl(-q0 / q1);
            }
        } else {
            const double disc = q1 * q1 - 4.0 * q2 * q0;
            if (disc >= 0.0 && detail::is_finite_val(disc)) {
                const double s = std::sqrt(disc);
                const double q = -0.5 * (q1 + (q1 >= 0.0 ? s : -s));
                if (q != 0.0) {
                    push_infl(q / q2);
                    push_infl(q0 / q);
                }
            }
        }
        infl[n_infl++] = kPiSq;

        for (int i = 1; i < n_infl; ++i) {
            const double key = infl[i];
            int j = i - 1;
            while (j >= 0 && infl[j] > key) {
                infl[j + 1] = infl[j];
                --j;
            }
            infl[j + 1] = key;
        }

        // Level 2: locate all roots of P'(u) = 0 in (0, pi^2) across monotonic intervals of P'.
        double pts[6];
        int n_pts = 0;
        pts[n_pts++] = 0.0;
        auto push_crit = [&](const double u) {
            if (u > pts[n_pts - 1] && u < kPiSq) {
                pts[n_pts++] = u;
            }
        };

        for (int k = 0; k + 1 < n_infl; ++k) {
            const double v0 = infl[k];
            const double v1 = infl[k + 1];
            if (v1 <= v0) {
                continue;
            }
            const double dp0 = eval_dP(v0);
            const double dp1 = eval_dP(v1);
            if (v0 > 0.0 && dp0 == 0.0) {
                push_crit(v0);
            }
            if ((dp0 > 0.0 && dp1 < 0.0) || (dp0 < 0.0 && dp1 > 0.0)) {
                double lo = v0;
                double hi = v1;
                const bool increasing = (dp1 > dp0);
                double u = 0.5 * (lo + hi);
                for (int it = 0; it < 48; ++it) {
                    const double dpu = eval_dP(u);
                    if (dpu == 0.0) {
                        lo = hi = u;
                        break;
                    }
                    if ((increasing && dpu < 0.0) || (!increasing && dpu > 0.0)) {
                        lo = u;
                    } else {
                        hi = u;
                    }
                    if (hi - lo <= 1e-13 * (hi > 1e-30 ? hi : 1e-30)) {
                        break;
                    }
                    const double ddpu = eval_ddP(u);
                    const double cand = (ddpu != 0.0) ? (u - dpu / ddpu) : 0.5 * (lo + hi);
                    u = (cand > lo && cand < hi) ? cand : 0.5 * (lo + hi);
                }
                push_crit(0.5 * (lo + hi));
            }
            if (v1 < kPiSq && dp1 == 0.0) {
                push_crit(v1);
            }
        }
        pts[n_pts++] = kPiSq;

        // Level 3: scan monotonic intervals [pts[k], pts[k+1]] of P(u) from u = 0 upward.
        // P(0) = 1 > 0, so the first endpoint with P(u) <= 0 brackets the smallest positive root.
        double theta_turn = kPi;
        for (int k = 0; k + 1 < n_pts; ++k) {
            double lo = pts[k];
            double hi = pts[k + 1];
            if (hi <= lo) {
                continue;
            }
            const double p_hi = eval_P(hi);
            if (p_hi <= 1e-12) {
                if (p_hi >= -1e-12) {
                    theta_turn = std::sqrt(hi);
                } else {
                    double u = 0.5 * (lo + hi);
                    for (int it = 0; it < 48; ++it) {
                        const double pu = eval_P(u);
                        if (std::abs(pu) <= 1e-14) {
                            lo = hi = u;
                            break;
                        }
                        if (pu > 0.0) {
                            lo = u;
                        } else {
                            hi = u;
                        }
                        if (hi - lo <= 1e-12 * (hi > 1e-30 ? hi : 1e-30)) {
                            break;
                        }
                        const double dpu = eval_dP(u);
                        const double cand = (dpu != 0.0) ? (u - pu / dpu) : 0.5 * (lo + hi);
                        u = (cand > lo && cand < hi) ? cand : 0.5 * (lo + hi);
                    }
                    theta_turn = std::sqrt(0.5 * (lo + hi));
                }
                break;
            }
        }

        const double r_cap = 1.25 * static_cast<double>(max_distorted_radius_in);
        if (r_cap > 0.0 && detail::is_finite_val(r_cap)) {
            const double r_turn = eval_f(theta_turn);
            if (r_turn > r_cap) {
                double lo = 0.0;
                double hi = theta_turn;
                double th = theta_turn * (r_cap / r_turn);
                if (!(th > lo && th < hi)) {
                    th = 0.5 * (lo + hi);
                }
                for (int it = 0; it < 36; ++it) {
                    const double res = eval_f(th) - r_cap;
                    if (std::abs(res) <= 1e-13 * r_cap) {
                        lo = hi = th;
                        break;
                    }
                    if (res < 0.0) {
                        lo = th;
                    } else {
                        hi = th;
                    }
                    if (hi - lo <= 1e-10 * (hi > 1e-30 ? hi : 1e-30)) {
                        break;
                    }
                    const double df = eval_P(th * th);
                    const double cand = (df > 0.0) ? (th - res / df) : 0.5 * (lo + hi);
                    th = (cand > lo && cand < hi) ? cand : 0.5 * (lo + hi);
                }
                theta_turn = 0.5 * (lo + hi);
            }
        }

        return static_cast<T>(theta_turn);
    }

    template <size_t N_NEWTON_ITERATIONS, typename T>
    LFS_FISHEYE_HD T eval_fisheye_inverse_bounded(
        const std::array<T, 5>& forward_poly_odd,
        const std::array<T, 5>& dforward_poly_even,
        const T init_slope,
        const T max_angle,
        const T max_normalized_dist,
        const T target_delta,
        bool& converged) {
        converged = false;
        if (!(target_delta >= T(0)) || target_delta >= max_normalized_dist || !(max_normalized_dist > T(0))) {
            return max_angle;
        }
        if (target_delta == T(0)) {
            converged = true;
            return T(0);
        }
        T lo = T(0);
        T hi = max_angle;
        T x = init_slope * target_delta;
        if (!(x > lo && x < hi)) {
            x = T(0.5) * (lo + hi);
        }
        for (size_t j = 0; j < N_NEWTON_ITERATIONS; ++j) {
            const T res = detail::eval_poly_odd_horner(forward_poly_odd, x) - target_delta;
            if (std::abs(res) < T(1e-7)) {
                converged = true;
                return x;
            }
            if (res < T(0)) {
                lo = x;
            } else {
                hi = x;
            }
            const T dfdx = detail::eval_poly_even_horner(dforward_poly_even, x);
            const T cand = (dfdx > T(0) && detail::is_finite_val(dfdx))
                               ? (x - res / dfdx)
                               : (T(0.5) * (lo + hi));
            const T x_next = (cand > lo && cand < hi) ? cand : (T(0.5) * (lo + hi));
            if (std::abs(x_next - x) < T(1e-6)) {
                converged = true;
                return x_next;
            }
            x = x_next;
        }
        if (hi - lo < T(1e-5)) {
            converged = true;
        }
        return x;
    }

} // namespace geosun::splat::core::fisheye
