/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cmath>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

namespace geosun::splat::training {

    // Dimensionless angular / screen-share of a 3D Gaussian. Saturates toward 1
    // when the splat swallows the camera (d ≲ r). Host and device.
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
            const float opacity_raw) {
#ifdef __CUDA_ARCH__
        const float max_log = fmaxf(log_sx, fmaxf(log_sy, log_sz));
        const float opacity = 1.0f / (1.0f + expf(-opacity_raw));
        const float extend = sqrtf(2.0f * logf(fmaxf(255.0f * opacity, 1.0f)));
        const float r = expf(max_log) * extend;
        const float dx = mean_x - cam_x;
        const float dy = mean_y - cam_y;
        const float dz = mean_z - cam_z;
        const float d = sqrtf(dx * dx + dy * dy + dz * dz);
        const float denom = fmaxf(d, r) + sqrtf(fmaxf(d * d - r * r, 0.0f));
        if (!(denom > 0.0f) || !(r > 0.0f))
            return 0.0f;
        return fminf(fmaxf(r / denom, 0.0f), 1.0f);
#else
        const float max_log = std::fmax(log_sx, std::fmax(log_sy, log_sz));
        const float opacity = 1.0f / (1.0f + std::exp(-opacity_raw));
        const float extend = std::sqrt(2.0f * std::log(std::fmax(255.0f * opacity, 1.0f)));
        const float r = std::exp(max_log) * extend;
        const float dx = mean_x - cam_x;
        const float dy = mean_y - cam_y;
        const float dz = mean_z - cam_z;
        const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
        const float denom = std::fmax(d, r) + std::sqrt(std::fmax(d * d - r * r, 0.0f));
        if (!(denom > 0.0f) || !(r > 0.0f))
            return 0.0f;
        const float share = r / denom;
        return share < 0.0f ? 0.0f : (share > 1.0f ? 1.0f : share);
#endif
    }

    // Scale-consistent screen-share enforcement:
    // - Matches MRNF_KEEP_COVERED_SIZE_FACTOR (6x live median largest axis): splats larger than
    //   6x median(s_max) are genuinely oversized and subject to the tight max_screen_share limit
    //   (e.g. 0.08) to suppress giant splats and occluded tails.
    // - Normal surface splats at or below that scale floor (e.g. flat floor tiles 20 cm under a
    //   resting camera, whose isotropic-sphere share can reach 1.0 even while >40 sigma clear of
    //   the lens along the surface normal) are exempt so camera proximity never crushes or splits
    //   normal-resolution geometry.
    inline constexpr float kScreenShareScaleFloorFactor = 6.0f;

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
        inline float effective_screen_share_limit(
            const float max_log_scale,
            const float limit,
            const float log_scale_floor) {
        if (!(limit > 0.0f) || !(limit < 1.0f))
            return limit;
#ifdef __CUDA_ARCH__
        if (!isfinite(log_scale_floor) || max_log_scale > log_scale_floor)
            return limit;
#else
        if (!std::isfinite(log_scale_floor) || max_log_scale > log_scale_floor)
            return limit;
#endif
        return 1.0f;
    }

    [[nodiscard]]
#ifdef __CUDACC__
    __host__ __device__
#endif
        inline float screen_share_clip_target_log_scale(
            const float max_log_scale,
            const float share,
            const float limit,
            const float log_scale_floor) {
        if (!(limit > 0.0f) || !(limit < 1.0f) || !(share > limit))
            return max_log_scale;
#ifdef __CUDA_ARCH__
        const bool has_floor = isfinite(log_scale_floor);
        if (has_floor && !(max_log_scale > log_scale_floor))
            return max_log_scale;
        const float delta = fminf(logf(share / limit), logf(2.0f));
        float target = max_log_scale - delta;
        if (has_floor) {
            target = fmaxf(target, log_scale_floor);
        }
        return target;
#else
        const bool has_floor = std::isfinite(log_scale_floor);
        if (has_floor && !(max_log_scale > log_scale_floor))
            return max_log_scale;
        const float delta = std::fmin(std::log(share / limit), std::log(2.0f));
        float target = max_log_scale - delta;
        if (has_floor) {
            target = std::fmax(target, log_scale_floor);
        }
        return target;
#endif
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
