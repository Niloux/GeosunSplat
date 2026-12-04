/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/cuda/undistort/undistort.hpp"
#include "core/tensor.hpp"

#include <array>
#include <cuda_runtime.h>

namespace lfs::training {

    struct MeshMaskCamera {
        std::array<float, 12> world_to_camera{
            1.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 1.0f, 0.0f, 0.0f,
            0.0f, 0.0f, 1.0f, 0.0f};
        float fx = 0.0f;
        float fy = 0.0f;
        float cx = 0.0f;
        float cy = 0.0f;
        int width = 0;
        int height = 0;
    };

    // Pixels within `radius` of each projected point, closed by `close` pixels so gaps between
    // neighbouring points fill in. `distortion` projects through the source lens for distorted evaluation.
    [[nodiscard]] lfs::core::Tensor splat_point_coverage(
        const lfs::core::Tensor& means,
        const MeshMaskCamera& camera,
        int radius,
        int close,
        const lfs::core::UndistortParams* distortion = nullptr,
        cudaStream_t stream = nullptr);

} // namespace lfs::training
