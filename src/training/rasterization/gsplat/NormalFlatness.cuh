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
    // The isotropic excess-covariance normal variance along world target normal t_w:
    //   s_hat_k = s_k / stopgrad(s_max),  d_k = max(0, s_hat_k^2 - r_axis^2)
    //   q       = sum_k d_k * (r_k . t_w)^2   (= t_w^T (Sigma - r_axis^2 s_max^2 I)_+ t_w / s_max^2)
    //   ell     = max(0, 0.5 * log(q / r_floor^2))
    //   E_flat  = 0.5 * W_sum * ell^2
    //
    // Properties:
    //   1. SO(3)-equivariant (exact zero torque on spheres; monotone rotation torque
    //      aligning shorter axes to t_w for all tilt angles in (0, 90 deg)).
    //   2. Scale-invariant in log_scales: dE/d(log s_k) = W_sum * ell * (s_hat_k^2 u_k^2 / q)
    //      stays O(W_sum) even as residual shelves thin toward r_floor, with no ad-hoc multiplier.
    //   3. Exact zero scale grad on already-thin axes (s_k <= r_axis * s_max, aspect >= 25:1),
    //      preventing Adam from collapsing s_min.
    //   4. Exact zero grad on aligned walls within normal-map noise (q <= r_floor^2).
    //   5. Direct normal-axis scale shrink on 90-deg horizontal shelves with exact
    //      zero distortion of orthogonal in-plane stroke axes.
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

        float s_arr[3];
        float u[3];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const float ls_c = fminf(fmaxf(raw_scale[k], -14.0f), 4.0f);
            s_arr[k] = expf(ls_c);
            u[k] = glm::dot(R[k], t_w);
        }
        const float s_max = fmaxf(s_arr[0], fmaxf(s_arr[1], s_arr[2]));
        if (!(s_max > 0.0f) || !isfinite(s_max)) {
            return false;
        }
        const float inv_s_max = 1.0f / s_max;

        float s_hat2[3];
        float d[3];
        float q = 0.0f;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            const float sh = s_arr[k] * inv_s_max;
            s_hat2[k] = sh * sh;
            d[k] = fmaxf(0.0f, s_hat2[k] - r_axis2);
            q += d[k] * u[k] * u[k];
        }
        if (!(q > r_floor2)) {
            return false;
        }

        const float ell = 0.5f * logf(q / r_floor2);
        if (!(ell > 0.0f)) {
            return false;
        }
        const float gamma = (W * ell) / q;
        if (!isfinite(gamma) || !(gamma > 0.0f)) {
            return false;
        }

#pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (d[k] > 0.0f) {
                if (raw_scale[k] > -14.0f) {
                    g_log_scale[k] += gamma * s_hat2[k] * u[k] * u[k];
                }
                gR[k] += (gamma * d[k] * u[k]) * t_w;
            }
        }
        return true;
    }

} // namespace gsplat_lfs
