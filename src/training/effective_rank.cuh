/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cuda_runtime.h>

namespace geosun::splat::training {

    struct EffectiveRankPenalty {
        float value = 0.0f;
        float gradient[3] = {0.0f, 0.0f, 0.0f};
    };

    __device__ __forceinline__ EffectiveRankPenalty effective_rank_penalty(
        const float x, const float y, const float z) {
        constexpr float kGapFloor = 1.0e-5f;
        EffectiveRankPenalty out;
        if (!isfinite(x) || !isfinite(y) || !isfinite(z))
            return out;
        const float raw[3] = {x, y, z};
        int hi = (y > x) ? 1 : 0;
        if (z > raw[hi])
            hi = 2;
        const float peak = raw[hi];

        // Shift by peak so q[hi] = 1, q[a] = exp(2*(s_a - peak)) in [0, 1].
        // Using log_mass = log1pf(q_rest) and d_bar = sum_{a != hi} p_a * d_a avoids
        // catastrophic FP32 cancellation in (1 - high - low) and (1 - p[hi]) on needles:
        //   H = log_mass - d_bar >= 0
        //   dH/ds_a = 2 * p_a * (d_bar - d_a)   (strictly symmetric and zero-sum)
        float d[3] = {0.0f, 0.0f, 0.0f};
        float q[3] = {1.0f, 1.0f, 1.0f};
        float q_rest = 0.0f;
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            if (a != hi) {
                d[a] = 2.0f * (raw[a] - peak);
                q[a] = expf(d[a]);
                q_rest += q[a];
            }
        }
        const float mass = 1.0f + q_rest;
        const float inv_mass = 1.0f / mass;
        const float log_mass = log1pf(q_rest);

        float p[3];
        float d_bar = 0.0f;
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            p[a] = (a == hi) ? inv_mass : (q[a] * inv_mass);
            if (a != hi && p[a] > 0.0f) {
                d_bar += p[a] * d[a];
            }
        }

        const float entropy = log_mass - d_bar;
        const float expm1_h = expm1f(entropy);
        const float gap = expm1_h + kGapFloor;
        if (!(gap > 0.0f) || gap >= 1.0f)
            return out;
        out.value = -logf(gap);
        if (!(out.value > 0.0f))
            return out;

        const float rank = 1.0f + expm1_h;
        const float dpen_dH = -rank / gap;
#pragma unroll
        for (int a = 0; a < 3; ++a) {
            const float dH_ds = (p[a] > 0.0f) ? (2.0f * p[a] * (d_bar - d[a])) : 0.0f;
            out.gradient[a] = raw[a] < -1.0e4f ? 0.0f : (dpen_dH * dH_ds);
        }
        return out;
    }

} // namespace geosun::splat::training
