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

    // Alpha-weighted sharpened normal alignment without vector-sum cancellation:
    //   n_bar = N_sum / alpha  (each splat normal is unit-length, so ||n_bar|| <= 1)
    //   c = 0.25 * ||n_bar - t_hat||^2,  L_i = c + sqrt(c + 1e-8) - 1e-4
    //   L = weight * sum(alpha_eff * L_i) / max(sum(alpha_eff), 1)
    // Because n_bar is normalized by alpha rather than ||N_sum||, opposing tilted
    // surfels that cancel in N_sum shrink ||n_bar|| and receive direct restoring
    // gradients along t_hat instead of vanishing in a renormalization nullspace.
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
        bool mask_is_band = false,
        float* normal_prior_out = nullptr,   // [3*H*W] CHW optional: w_tilde(p) * t_hat(p) on solid pixels
        float* grad_alpha_out = nullptr,     // [H*W] optional exact quotient-rule -(grad_normal . n_bar)
        bool accumulate_grad_alpha = false); // when true, adds into grad_alpha_out instead of overwriting

    // De-rotates camera-space rolling-shutter normal priors from each scanline's instantaneous
    // readout frame exp(+s * [rot]x) * R_ref back to the static mid-frame reference camera frame
    // R_ref via exp(-s * [rot]x). Preserves (0, 0, 0) invalid sentinels identically; safe in-place.
    void launch_derotate_rolling_shutter_normals(
        const float* src_normal_chw, // [3*H*W] CHW
        float* dst_normal_chw,       // [3*H*W] CHW (may alias src_normal_chw)
        int width,
        int height,
        float rot_x,
        float rot_y,
        float rot_z,
        bool readout_rows,
        int full_extent,
        int tile_offset,
        cudaStream_t stream = nullptr);

} // namespace geosun::splat::training::kernels
