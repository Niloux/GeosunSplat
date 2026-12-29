/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "training/partition/scene_partitioner.hpp"

#include <glm/glm.hpp>

#include <cstddef>
#include <expected>
#include <memory>
#include <span>
#include <stop_token>
#include <string>
#include <vector>

namespace geosun::splat::core {
    class SplatData;
}

namespace geosun::splat::training::partition {

    struct BlockCameraAssignerConfig {
        double max_range_m = 0.0; // <= 0 auto-derives from median block XY span
        double tau_vis = 0.06;
        double cumulative_vis_stop = 0.85;
        double min_cov_share = 0.01;
        int assign_render_max_width = 384;
        std::size_t max_blocks_per_camera = 4u;
        std::size_t min_cameras_per_block = 16u;
    };

    struct CameraAssignmentSummary {
        // Per-block indices into the input `cameras` span (sorted ascending).
        std::vector<std::vector<std::size_t>> block_camera_indices;
        double avg_blocks_per_camera = 0.0;
        std::size_t max_blocks_per_camera_observed = 0;
        std::size_t min_cameras_in_any_block = 0;
        std::size_t max_cameras_in_any_block = 0;
    };

    // Trivial assignment summary for 0- or 1-block plans (all cameras assigned to block 0).
    [[nodiscard]] CameraAssignmentSummary make_single_block_camera_assignment(
        std::size_t num_blocks,
        std::size_t num_cameras);

    // 3DGUT forward-only occlusion-aware camera assignment using the coarse scaffold model
    // and a CUDA per-block visibility histogram over median depth/id intersections.
    // Returns an explicit error (never falls back to CPU assignment) on CUDA/render failure
    // or if tile batching still triggers at the 64 px resolution floor.
    [[nodiscard]] std::expected<CameraAssignmentSummary, std::string> assign_cameras_to_blocks_rendered(
        const PartitionPlan& plan,
        std::span<const std::shared_ptr<core::Camera>> cameras,
        core::SplatData& coarse_model,
        const BlockCameraAssignerConfig& config = {},
        std::stop_token stop = {});

} // namespace geosun::splat::training::partition
