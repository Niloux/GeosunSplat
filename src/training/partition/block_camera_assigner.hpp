/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "training/partition/scene_partitioner.hpp"

#include <glm/glm.hpp>

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace geosun::splat::training::partition {

    struct BlockCameraAssignerConfig {
        double max_range_m = 50.0;
        double tau_vis = 0.05;
        std::size_t max_blocks_per_camera = 4u;
        std::size_t min_cameras_per_block = 16u;
        // 0 = unbounded; when > 0 caps extreme camera clusters in a single block while
        // preserving spatial uniformity.
        std::size_t max_cameras_per_block = 0u;
    };

    struct CameraAssignmentSummary {
        // Per-block indices into the input `cameras` span (sorted ascending).
        std::vector<std::vector<std::size_t>> block_camera_indices;
        double avg_blocks_per_camera = 0.0;
        std::size_t max_blocks_per_camera_observed = 0;
        std::size_t min_cameras_in_any_block = 0;
        std::size_t max_cameras_in_any_block = 0;
    };

    // O(1)-multiplicity metric-LAS local camera assignment:
    // Each camera is assigned only to nearby blocks (<= max_range_m from Core U Halo)
    // whose sampled 3D geometry falls inside the camera's forward hemisphere/FOV with
    // visibility share >= tau_vis (or that contain the camera center), capped to at most
    // `max_blocks_per_camera` highest-scoring blocks per camera -> O(S) total training time.
    // Every block is guaranteed at least min(min_cameras_per_block, cameras.size()) cameras.
    [[nodiscard]] CameraAssignmentSummary assign_cameras_to_blocks(
        const PartitionPlan& plan,
        std::span<const std::shared_ptr<core::Camera>> cameras,
        std::span<const glm::dvec3> scene_sample_points,
        const BlockCameraAssignerConfig& config = {});

} // namespace geosun::splat::training::partition
