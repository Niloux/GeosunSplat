/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <glm/glm.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace geosun::splat::training::partition {

    struct PartitionBlock {
        std::string id;
        std::int32_t gx = 0;
        std::int32_t gy = 0;
        std::int32_t gz = 0;
        glm::dvec3 core_min{0.0};
        glm::dvec3 core_max{0.0};
        glm::dvec3 halo_min{0.0};
        glm::dvec3 halo_max{0.0};
        double halo_m = 10.0;
        std::size_t estimated_splats = 0;
        bool has_neighbor_x_neg = false;
        bool has_neighbor_x_pos = false;
        bool has_neighbor_y_neg = false;
        bool has_neighbor_y_pos = false;
        bool has_neighbor_z_neg = false;
        bool has_neighbor_z_pos = false;

        // Disjoint half-open core ownership test:
        // [core_min, core_max) on interior faces that border another block,
        // closed [core_min, core_max] on exterior boundary faces (no neighbor).
        [[nodiscard]] bool owns_core_point(const glm::dvec3& p) const noexcept {
            const bool ok_x = (p.x >= core_min.x) &&
                              (has_neighbor_x_pos ? (p.x < core_max.x) : (p.x <= core_max.x));
            const bool ok_y = (p.y >= core_min.y) &&
                              (has_neighbor_y_pos ? (p.y < core_max.y) : (p.y <= core_max.y));
            const bool ok_z = (p.z >= core_min.z) &&
                              (has_neighbor_z_pos ? (p.z < core_max.z) : (p.z <= core_max.z));
            return ok_x && ok_y && ok_z;
        }

        [[nodiscard]] bool contains_halo_point(const glm::dvec3& p) const noexcept {
            return p.x >= halo_min.x && p.x <= halo_max.x &&
                   p.y >= halo_min.y && p.y <= halo_max.y &&
                   p.z >= halo_min.z && p.z <= halo_max.z;
        }
    };

    struct PartitionPlan {
        int version = 1;
        std::uint64_t plan_hash = 0;
        glm::dvec3 world_min{0.0};
        glm::dvec3 world_max{0.0};
        double macro_tile_align_m = 50.0;
        double halo_m = 10.0;
        std::size_t total_estimated_splats = 0;
        std::size_t target_block_splats = 4'000'000u;
        bool has_z_split = false;
        std::vector<PartitionBlock> blocks;
    };

    struct PartitionPlannerConfig {
        double macro_tile_align_m = 50.0;
        double halo_m = 10.0;
        bool adaptive_halo = true;
        std::size_t target_block_splats = 4'000'000u;
        std::size_t max_block_splats = 5'000'000u;
        double min_block_extent_m = 20.0;
        double z_split_min_span_m = 10.0;
        double z_split_min_floor_height_m = 3.2;
        double z_split_valley_peak_ratio = 0.35;
        double z_split_trigger_ratio = 1.4; // retained for compatibility; unused by bimodal valley Z-split
        std::size_t force_block_count = 0; // 0 = automatic from splat budget
        int max_recursion_depth = 10;
    };

    struct DensitySample {
        glm::dvec3 pos{0.0};
        double weight = 1.0;
    };

    // Plans a disjoint content-aware spatial partition (recursive weighted XY bisection
    // scoring low-density valleys with a soft macro_tile_align_m preference, dual-axis
    // X/Y comparison, adaptive per-block halo, and bimodal/multimodal 3D Z split).
    [[nodiscard]] std::expected<PartitionPlan, std::string> plan_scene_partition(
        std::span<const DensitySample> samples,
        std::span<const glm::dvec3> camera_centers,
        const glm::dvec3& world_min,
        const glm::dvec3& world_max,
        std::size_t total_estimated_splats,
        const PartitionPlannerConfig& config = {});

    // Deterministic FNV-1a-64 hash over block geometry & parameters (used for resume validation).
    [[nodiscard]] std::uint64_t compute_partition_plan_hash(const PartitionPlan& plan) noexcept;

    [[nodiscard]] std::expected<void, std::string> save_partition_plan_atomic(
        const std::filesystem::path& path,
        const PartitionPlan& plan);

    [[nodiscard]] std::expected<PartitionPlan, std::string> load_partition_plan(
        const std::filesystem::path& path);

} // namespace geosun::splat::training::partition
