/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstddef>
#include <cstdint>

namespace geosun::splat::training::pruning {

    /**
     * Compute boolean mask for near-zero quaternion magnitude.
     *
     * Marks entries where ||rotation||^2 < 1e-8.
     *
     * @param rotations [N, 4] - Quaternion rotations
     * @param mask [N] - Output: boolean mask (uint8_t)
     * @param N - Number of Gaussians
     * @param stream - CUDA stream
     */
    void launch_compute_near_zero_rotation_mask(
        const float* rotations,
        uint8_t* mask,
        size_t N,
        void* stream = nullptr);

} // namespace geosun::splat::training::pruning
