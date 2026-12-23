/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "Utils.cuh"

#include <cmath>
#include <cuda_runtime.h>

namespace gsplat_lfs {

    // Single physical constant for normal-coupled 3D covariance flatness:
    // dimensionless normal-protrusion noise/aspect floor (~sin(4.6 deg), above real
    // normal-prior noise and healthy ~12.5:1 surfel aspect).
    inline constexpr float kNormalFlatnessNoiseFloor = 0.08f;

    // Unified normal-coupled 3D covariance flatness VJP for a single Gaussian splat.
    //
    // Given the rasterizer-integrated visibility-weighted solid target normal over
    // splat g's exact rendered footprint:
    //   T_cam = sum_p w_{g,p} * w_tilde(p) * t_hat(p)   (camera space)
    //   W_sum = sum_p w_{g,p} * w_tilde(p)              (exact share of normal_loss_weight)
    //
    // Footprint normal coherence c_g = ||T_cam|| / W_sum in [0, 1] measures local
    // planarity directly over splat g's own support:
    //   r_floor = max(kNormalFlatnessNoiseFloor, sqrt(max(0, 1 - c_g^2)))
    //   r_axis  = 0.5 * r_floor
    //
    // On any dihedral crease of angle phi (with majority weight p >= 0.5 on either
    // face), a surfel lying on the majority face has sin(theta) <= sqrt(1 - c_g^2),
    // guaranteeing exact zero false-positive flattening at corners and curved edges.
    //
    // Two canonical dimensionless ellipsoid widths along world target normal t_w,
    // using s_hat_k = s_k / stopgrad(s_max), d_k = max(0, s_hat_k^2 - r_axis^2),
    // and u_k = r_k . t_w:
    //
    //   1. Projection slab variance (drives pure SO(3) rotation gR):
    //        q_proj   = sum_k d_k * u_k^2   (= t_w^T (Sigma - r_axis^2 s_max^2 I)_+ t_w / s_max^2)
    //        ell_rot  = max(0, 0.5 * log(q_proj / r_floor^2))
    //        E_rot    = 0.5 * W_sum * ell_rot^2
    //
    //   2. Ray-intersection half-thickness along t_w (drives scale flattening g_log_scale):
    //        q_ray     = 1 / sum_k (u_k^2 / max(s_hat_k^2, r_axis^2))
    //                  = (t_w^T max(Sigma, r_axis^2 s_max^2 I)^{-1} t_w)^{-1} / s_max^2
    //        ell_scale = max(0, 0.5 * log(q_ray / r_floor^2))
    //        E_scale   = 0.5 * W_sum * ell_scale^2
    //
    // Why separate q_proj (rotation) and q_ray (scale):
    //   Differentiating q_proj w.r.t. log_scales with s_max detached cancels u_k^2 against
    //   q_proj ~= sin^2(theta) on already-flat surfels (d_min == 0), producing a non-conservative
    //   O(W_sum * ell) in-plane shrink gradient on s_max and s_mid that shrinks area without
    //   reducing q_proj whenever noisy or multi-view-conflicting normal priors exceed 4.6 deg.
    //   In contrast, q_ray measures actual 3D thickness along t_w through the ellipsoid center:
    //   for an already-flat 25:1 surfel it stays below r_floor^2 up to arccos(r_axis/r_floor) = 60 deg
    //   (exact zero in-plane shrink; tilt is corrected purely by gR), while preserving:
    //   1. SO(3)-equivariance (exact zero torque on spheres; monotone rotation torque for all
    //      tilt angles in (0, 90 deg)).
    //   2. Direct normal-axis scale shrink on 3D blobs/spheres and 90-deg horizontal shelves,
    //      with exact zero distortion of orthogonal in-plane stroke axes.
    //   3. Exact zero scale grad on already-thin axes (s_k <= r_axis * s_max, aspect >= 25:1).
    //   4. Exact zero grad on aligned walls within normal-map noise and dihedral creases.
    // Returns true iff a non-zero rotation gradient was accumulated into gR (signaling callers
    // to run quat_to_rotmat_vjp). Note that g_log_scale may still be modified when returning false
    // (e.g. an aligned slightly-thick wall with q_proj <= r_floor^2 < q_ray), so callers must
    // check and write back g_log_scale independently of the return value.
    __device__ __forceinline__ bool accumulate_normal_flatness_vjp(
        const vec3 raw_scale,
        const mat3& R,
        const mat3& V,
        const float4 T_cam_w,
        vec3& g_log_scale,
        mat3& gR) {
        const float W = T_cam_w.w;
        if (!(W > 0.0f) || !isfinite(W) ||
            !isfinite(T_cam_w.x) || !isfinite(T_cam_w.y) || !isfinite(T_cam_w.z) ||
            !isfinite(raw_scale.x) || !isfinite(raw_scale.y) || !isfinite(raw_scale.z)) {
            return false;
        }
        // Normalize by W first so footprint coherence stays resolution-invariant and
        // overflow/underflow-free regardless of W magnitude (e.g. high-res cameras).
        const float inv_W = 1.0f / W;
        const float ux = T_cam_w.x * inv_W;
        const float uy = T_cam_w.y * inv_W;
        const float uz = T_cam_w.z * inv_W;
        const float coh2 = ux * ux + uy * uy + uz * uz;
        if (!(coh2 > 1.0e-6f) || !isfinite(coh2)) {
            return false;
        }

        const float disp = sqrtf(fmaxf(0.0f, 1.0f - coh2));
        const float r_floor = fmaxf(kNormalFlatnessNoiseFloor, disp);
        if (!(r_floor < 1.0f)) {
            return false;
        }
        const float r_floor2 = r_floor * r_floor;
        const float r_axis2 = 0.25f * r_floor2; // r_axis = 0.5 * r_floor

        const float inv_coh = rsqrtf(coh2);
        const vec3 t_cam(ux * inv_coh, uy * inv_coh, uz * inv_coh);
        const vec3 t_w_raw = glm::transpose(V) * t_cam;
        const float tw2 = glm::dot(t_w_raw, t_w_raw);
        if (!(tw2 > 1.0e-8f) || !isfinite(tw2)) {
            return false;
        }
        const vec3 t_w = t_w_raw * rsqrtf(tw2);

        // Compute dimensionless squared ratios directly in log-space so aspect ratios remain
        // strictly scale-invariant across the entire FP32 scale range (avoiding clamp distortion
        // when a flat surfel straddles raw_scale < -14 or > +4).
        const float ls_max = fmaxf(raw_scale[0], fmaxf(raw_scale[1], raw_scale[2]));
        float u[3];
        float d[3];
        float ray_term[3];
        float q_proj = 0.0f;
        float p_ray = 0.0f;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            u[k] = glm::dot(R[k], t_w);
            const float sh2 = expf(2.0f * fmaxf(raw_scale[k] - ls_max, -20.0f));
            d[k] = fmaxf(0.0f, sh2 - r_axis2);
            const float u2 = u[k] * u[k];
            q_proj += d[k] * u2;
            const float rt = u2 / fmaxf(sh2, r_axis2);
            ray_term[k] = rt;
            p_ray += rt;
        }

        bool wrote_gR = false;
        if (q_proj > r_floor2) {
            const float ell_rot = 0.5f * logf(q_proj / r_floor2);
            const float gamma_rot = (W * ell_rot) / q_proj;
            if (ell_rot > 0.0f && isfinite(gamma_rot) && gamma_rot > 0.0f) {
#pragma unroll
                for (int k = 0; k < 3; ++k) {
                    if (d[k] > 0.0f) {
                        gR[k] += (gamma_rot * d[k] * u[k]) * t_w;
                    }
                }
                wrote_gR = true;
            }
        }

        if (p_ray > 0.0f && isfinite(p_ray)) {
            const float q_ray = 1.0f / p_ray;
            if (q_ray > r_floor2) {
                const float ell_scale = 0.5f * logf(q_ray / r_floor2);
                const float w_scale = W * ell_scale;
                if (ell_scale > 0.0f && isfinite(w_scale) && w_scale > 0.0f) {
#pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        if (d[k] > 0.0f && raw_scale[k] > -14.0f) {
                            g_log_scale[k] += w_scale * (ray_term[k] * q_ray);
                        }
                    }
                }
            }
        }
        return wrote_gR;
    }

} // namespace gsplat_lfs
