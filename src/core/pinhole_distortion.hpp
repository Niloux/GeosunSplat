/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cmath>
#include <cstddef>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LFS_PINHOLE_HD __host__ __device__ __forceinline__
#else
#define LFS_PINHOLE_HD inline
#endif

namespace geosun::splat::core::pinhole {

    namespace detail {

        template <typename T>
        LFS_PINHOLE_HD bool is_finite_val(const T v) {
#ifdef __CUDA_ARCH__
            return isfinite(v);
#else
            return std::isfinite(v);
#endif
        }

        LFS_PINHOLE_HD double eval_poly(const double* coeffs, const int deg, const double u) {
            double y = coeffs[deg];
            for (int i = deg - 1; i >= 0; --i) {
                y = y * u + coeffs[i];
            }
            return y;
        }

        // Exact smallest positive root in (0, u_cap] of P(u) = c[0] + c[1]*u + ... + c[deg]*u^deg
        // with c[0] > 0 and deg <= 6, via Rolle critical-point ascent from deg-2 down to 0.
        // Returns u_cap when P stays strictly positive on [0, u_cap].
        LFS_PINHOLE_HD double smallest_positive_poly_root(
            const double* coeffs_in,
            const int max_deg,
            const double u_cap) {
            int deg = max_deg;
            while (deg > 0 && coeffs_in[deg] == 0.0) {
                --deg;
            }
            if (deg <= 0 || !(u_cap > 0.0)) {
                return u_cap;
            }

            // Build derivative table deriv[k][i] = coefficient of u^i in P^{(k)}(u), deg_k = deg - k.
            double deriv[7][7]{};
            for (int i = 0; i <= deg; ++i) {
                deriv[0][i] = coeffs_in[i];
            }
            for (int k = 1; k <= deg; ++k) {
                const int d_prev = deg - (k - 1);
                for (int i = 1; i <= d_prev; ++i) {
                    deriv[k][i - 1] = static_cast<double>(i) * deriv[k - 1][i];
                }
            }

            // Helper: insert unique sorted point in (0, u_cap).
            auto push_sorted = [&](double* arr, int& count, const double val) {
                if (!(val > 0.0 && val < u_cap) || !is_finite_val(val)) {
                    return;
                }
                int pos = count;
                while (pos > 0 && arr[pos - 1] > val) {
                    arr[pos] = arr[pos - 1];
                    --pos;
                }
                arr[pos] = val;
                ++count;
            };

            // Start from level k_start = max(0, deg - 2) where degree <= 2.
            const int k_start = (deg >= 2) ? (deg - 2) : 0;
            double pts[10]{};
            int n_pts = 0;
            pts[n_pts++] = 0.0;

            auto solve_low_deg_roots = [&](const int level, double* out_pts, int& out_n) {
                const int d = deg - level;
                const double c0 = deriv[level][0];
                const double c1 = (d >= 1) ? deriv[level][1] : 0.0;
                const double c2 = (d >= 2) ? deriv[level][2] : 0.0;
                if (d == 1 || std::abs(c2) <= 1e-30) {
                    if (std::abs(c1) > 1e-30) {
                        push_sorted(out_pts, out_n, -c0 / c1);
                    }
                    return;
                }
                const double disc = c1 * c1 - 4.0 * c2 * c0;
                if (disc < 0.0 || !is_finite_val(disc)) {
                    return;
                }
                const double s = std::sqrt(disc);
                // Cancellation-free Citardauq formula.
                const double q = -0.5 * (c1 + (c1 >= 0.0 ? s : -s));
                if (std::abs(q) > 1e-30) {
                    push_sorted(out_pts, out_n, q / c2);
                    push_sorted(out_pts, out_n, c0 / q);
                } else {
                    push_sorted(out_pts, out_n, -c1 / (2.0 * c2));
                }
            };

            if (deg <= 2) {
                solve_low_deg_roots(0, pts, n_pts);
                // Smallest positive root in (0, u_cap), if any, is pts[1].
                return (n_pts >= 2) ? pts[1] : u_cap;
            }

            // Initialize critical points of P^{(k_start - 1)} from roots of P^{(k_start)} (degree 2).
            solve_low_deg_roots(k_start, pts, n_pts);
            pts[n_pts++] = u_cap;

            // Ascend Rolle levels k = k_start - 1 down to 1.
            for (int level = k_start - 1; level >= 1; --level) {
                const int d = deg - level;
                double next_pts[10]{};
                int next_n = 0;
                next_pts[next_n++] = 0.0;
                for (int m = 0; m + 1 < n_pts; ++m) {
                    double lo = pts[m];
                    double hi = pts[m + 1];
                    if (hi <= lo) {
                        continue;
                    }
                    const double flo = eval_poly(deriv[level], d, lo);
                    const double fhi = eval_poly(deriv[level], d, hi);
                    if (std::abs(fhi) <= 1e-13) {
                        push_sorted(next_pts, next_n, hi);
                    } else if ((flo > 0.0 && fhi < 0.0) || (flo < 0.0 && fhi > 0.0)) {
                        double a = lo, b = hi, fa = flo;
                        for (int it = 0; it < 36; ++it) {
                            const double mid = 0.5 * (a + b);
                            const double fm = eval_poly(deriv[level], d, mid);
                            if (std::abs(fm) <= 1e-14 || (b - a) <= 1e-12 * (b > 1.0 ? b : 1.0)) {
                                a = b = mid;
                                break;
                            }
                            if ((fa > 0.0 && fm > 0.0) || (fa < 0.0 && fm < 0.0)) {
                                a = mid;
                                fa = fm;
                            } else {
                                b = mid;
                            }
                        }
                        push_sorted(next_pts, next_n, 0.5 * (a + b));
                    }
                }
                next_pts[next_n++] = u_cap;
                n_pts = next_n;
                for (int m = 0; m < n_pts; ++m) {
                    pts[m] = next_pts[m];
                }
            }

            // Final level 0: P(0) = coeffs_in[0] > 0. Scan monotonic intervals from left to right.
            // Tangent double roots are also interval endpoints (roots of P'), so checking fhi <= 1e-12
            // catches both sign-crossing roots and tangent roots.
            for (int m = 0; m + 1 < n_pts; ++m) {
                double lo = pts[m];
                double hi = pts[m + 1];
                if (hi <= lo) {
                    continue;
                }
                const double fhi = eval_poly(deriv[0], deg, hi);
                if (fhi <= 1e-12) {
                    if (fhi >= -1e-12) {
                        return hi;
                    }
                    double a = lo, b = hi;
                    for (int it = 0; it < 40; ++it) {
                        const double mid = 0.5 * (a + b);
                        const double fm = eval_poly(deriv[0], deg, mid);
                        if (std::abs(fm) <= 1e-14 || (b - a) <= 1e-12 * (b > 1.0 ? b : 1.0)) {
                            a = b = mid;
                            break;
                        }
                        if (fm > 0.0) {
                            a = mid;
                        } else {
                            b = mid;
                        }
                    }
                    return 0.5 * (a + b);
                }
            }
            return u_cap;
        }

    } // namespace detail

    // Computes the exact upper bound max_r2 (capped at u_cap = 100.0) such that on [0, max_r2):
    //   1) denominator beta(r^2) = 1 + k4*u + k5*u^2 + k6*u^3 > 0 (no rational pole),
    //   2) numerator  alpha(r^2) = 1 + k1*u + k2*u^2 + k3*u^3 > 0 (no radial sign flip),
    //   3) derivative d(r*alpha/beta)/dr > 0 (strictly monotonic radial mapping, no foldback).
    template <typename T>
    LFS_PINHOLE_HD T compute_pinhole_max_r2(
        const T k1_in, const T k2_in, const T k3_in,
        const T k4_in, const T k5_in, const T k6_in,
        const T u_cap_in = T(100.0)) {
        const double u_cap = static_cast<double>(u_cap_in);
        const double a[4] = {1.0, static_cast<double>(k1_in), static_cast<double>(k2_in), static_cast<double>(k3_in)};
        const double b[4] = {1.0, static_cast<double>(k4_in), static_cast<double>(k5_in), static_cast<double>(k6_in)};

        if (a[1] == 0.0 && a[2] == 0.0 && a[3] == 0.0 &&
            b[1] == 0.0 && b[2] == 0.0 && b[3] == 0.0) {
            return static_cast<T>(u_cap);
        }

        double bound = u_cap;
        if (b[1] != 0.0 || b[2] != 0.0 || b[3] != 0.0) {
            bound = detail::smallest_positive_poly_root(b, 3, bound);
        }
        if (a[1] != 0.0 || a[2] != 0.0 || a[3] != 0.0) {
            bound = detail::smallest_positive_poly_root(a, 3, bound);
        }

        // Exact numerator N(u) of dr_d/dr = N(u) / beta(u)^2:
        //   d/dr (r * u^i / u^j) = (1 + 2*(i - j)) * u^(i - j) => coeff of u^(i+j) is (1 + 2*(i - j)) * a[i] * b[j].
        double n_poly[7]{};
        for (int i = 0; i <= 3; ++i) {
            if (a[i] == 0.0) {
                continue;
            }
            for (int j = 0; j <= 3; ++j) {
                if (b[j] == 0.0) {
                    continue;
                }
                n_poly[i + j] += static_cast<double>(1 + 2 * (i - j)) * a[i] * b[j];
            }
        }
        bound = detail::smallest_positive_poly_root(n_poly, 6, bound);
        return static_cast<T>(bound);
    }

} // namespace geosun::splat::core::pinhole

#undef LFS_PINHOLE_HD
