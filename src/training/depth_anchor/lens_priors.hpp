/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "training/kernels/depth_loss.hpp"

#include <cuda_runtime.h>

namespace geosun::splat::core {
    class Camera;
}

namespace geosun::splat::preprocessing {

    // A lens as the rasterizer models it, at width x height pixels.
    struct LensCamera {
        training::kernels::DepthCameraProjection projection;
        float fx = 0.0f;
        float fy = 0.0f;
        float cx = 0.0f;
        float cy = 0.0f;
        int width = 0;
        int height = 0;
    };

    [[nodiscard]] LensCamera make_lens_camera(const core::Camera& photograph);

    // Sample unit camera rays at selected pixel coordinates in the photograph.
    void lens_rays_at(const LensCamera& camera, const float* image_xy, size_t count, float* rays, cudaStream_t stream);

} // namespace geosun::splat::preprocessing
