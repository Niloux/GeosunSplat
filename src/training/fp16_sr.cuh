/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <math.h>

namespace geosun::splat::training::fp16_sr {

    // Wrap an angle (radians) into [-pi, pi] while passing non-finite values through unchanged.
    __device__ __forceinline__ float wrap_angle_pi_f32(const float x) {
        constexpr float kTwoPi = 6.28318530717958647692f;
        constexpr float kInvTwoPi = 0.15915494309189533577f;
        if (!isfinite(x)) {
            return x;
        }
        return x - kTwoPi * nearbyintf(x * kInvTwoPi);
    }

    // Unbiased IEEE-754 binary16 stochastic rounding keyed by (seed, cell_id).
    // When seed == 0 or x is non-finite, falls back deterministically to round-to-nearest-even.
    __device__ __forceinline__ __half float_to_half_sr_f32(
        const float x,
        const std::uint32_t seed,
        const std::int64_t cell_id) {
        if (seed == 0u || !isfinite(x)) {
            return __float2half_rn(x);
        }
        constexpr float kHalfMax = 65504.0f;
        if (x >= kHalfMax) {
            return __float2half_rn(kHalfMax);
        }
        if (x <= -kHalfMax) {
            return __float2half_rn(-kHalfMax);
        }
        const __half h_rz = __float2half_rz(x);
        const float f_rz = __half2float(h_rz);
        if (x == f_rz) {
            return h_rz;
        }
        const std::uint16_t rz_bits = __half_as_ushort(h_rz);
        const std::uint16_t base_bits = (f_rz == 0.0f && x < 0.0f) ? 0x8000u : rz_bits;
        const __half h_away = __ushort_as_half(static_cast<std::uint16_t>(base_bits + 1u));
        const float f_away = __half2float(h_away);
        const float denom = fabsf(f_away - f_rz);
        if (!(denom > 0.0f)) {
            return h_rz;
        }
        const float frac = fabsf(x - f_rz) / denom;
        std::uint32_t h = static_cast<std::uint32_t>(cell_id) ^ (seed * 0x9e3779b9u) ^ 0x517cc1b7u;
        h ^= static_cast<std::uint32_t>(static_cast<std::uint64_t>(cell_id) >> 32) * 0x85ebca6bu;
        h ^= h >> 16;
        h *= 0x7feb352du;
        h ^= h >> 15;
        h *= 0x846ca68bu;
        h ^= h >> 16;
        const float u = static_cast<float>(h >> 8) * (1.0f / 16777216.0f);
        return (u < frac) ? h_away : h_rz;
    }

} // namespace geosun::splat::training::fp16_sr
