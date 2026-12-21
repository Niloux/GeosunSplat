/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace geosun::splat::training::kernels {

    // Final/diagnostic slots at the front of the partials buffer. kSlotCount
    // must stay even: the double-precision block partials start right after
    // the float slots and need 8-byte alignment.
    namespace normal_loss_slots {
        constexpr int kValid = 0;
        constexpr int kSumAlpha = 1;
        constexpr int kCount = 2;
        constexpr int kMeanCos = 3;
        constexpr int kInvNorm = 4;
        constexpr int kSlotCount = 6;
    } // namespace normal_loss_slots

    constexpr float kNormalLossMinAlpha = 1.0e-3f;
    // Priors encode "no prediction" (sky, matting holes) as ~(0.5,0.5,0.5),
    // which decodes to a near-zero vector; a real unit normal decodes to ~1.
    constexpr float kNormalLossMinPriorNorm = 0.5f;
    // Skip pixels whose blended normal nearly cancels (opposing primitives at
    // silhouettes): the direction is ambiguous there and 1/|n| in the cosine
    // gradient would amplify it into the dominant term of the whole image.
    constexpr float kNormalLossMinRenderNorm = 0.1f;
    constexpr float kNormalLossMinValidCount = 64.0f;
    constexpr float kNormalLossMinValidWeight = 16.0f;
    constexpr float kNormalLossTransitionWeightScale = 0.25f;

    [[nodiscard]] size_t normal_loss_partial_count(size_t num_pixels);

    // Alpha-weighted small-angle sharpened normal supervision:
    //   c = 0.5 * (1 - clamp(cos(n, t), -1, 1)),  L_i = c + sqrt(max(c, 1e-8))
    //   L = weight * sum(alpha_eff * L_i) / max(sum(alpha_eff), 1)
    // When a 4-band mask is supplied (mask_is_band=true), Transition (192) pixels
    // are scaled by kNormalLossTransitionWeightScale (0.25) to protect foliage/wires.
    // Silently disables (loss 0, grads 0) when too few pixels carry a valid
    // prior and coverage — check the kValid slot.
    void launch_normal_loss(
        const float* rendered_normal, // [3*H*W] CHW accumulated normals
        const float* rendered_alpha,  // [H*W]
        const float* target_normal,   // [3*H*W] CHW prior in [-1,1]
        float* grad_normal,           // [3*H*W] CHW, written
        float* loss_out,              // [1], written
        float* partial_sums,          // [normal_loss_partial_count(num_pixels)]
        int width,
        int height,
        float weight,
        cudaStream_t stream = nullptr,
        const float* pixel_weight = nullptr,
        float* grad_target_normal = nullptr,
        const uint8_t* mask_u8 = nullptr,
        const float* mask_f32 = nullptr,
        bool mask_is_band = false);

} // namespace geosun::splat::training::kernels
