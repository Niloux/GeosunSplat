/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"

namespace geosun::splat::core {
    class Camera;
}

namespace geosun::splat::training {

    struct RenderOutput {
        geosun::splat::core::Tensor image;        // [..., channels, H, W]
        geosun::splat::core::Tensor target_image; // Current GT image [C, H, W], when available
        geosun::splat::core::Tensor alpha;        // [..., C, H, W, 1]
        geosun::splat::core::Tensor depth;        // [..., C, H, W, 1] - accumulated or expected depth
        geosun::splat::core::Tensor median_depth; // [1, H, W] - ray-Gaussian median depth (T crossing 0.5)
        geosun::splat::core::Tensor normal;       // [3, H, W] - accumulated camera-space normals, empty unless rendered
        geosun::splat::core::Tensor depth_sq;     // [1, H, W] - accumulated squared depth, rendered with normals
        geosun::splat::core::Tensor means2d;      // [..., C, N, 2]
        geosun::splat::core::Tensor depths;       // [..., N] - per-gaussian depths
        geosun::splat::core::Tensor radii;        // [..., N]
        geosun::splat::core::Tensor visibility;   // [..., N]
        geosun::splat::core::Tensor edges_score;
        // target_image over the fixed background instead of a per-step one, for per-camera detectors
        geosun::splat::core::Tensor stable_target_image;
        geosun::splat::core::Camera* camera = nullptr; // Current training camera, when available
        geosun::splat::core::Tensor vis_gids;          // [nnz] Int32 unique sorted global splat indices surviving projection
        size_t vis_gids_model_size = 0;      // Model N when vis_gids was built
        bool has_vis_gids = false;           // Distinguishes empty view (has_vis_gids=true, nnz=0) from dense fallback
        int width = 0;
        int height = 0;
    };

    enum class RenderMode {
        RGB = 0
    };

} // namespace geosun::splat::training
