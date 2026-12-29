/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/splat_data.hpp"
#include "io/tile_shard_format.hpp"

#include <glm/glm.hpp>

#include <cstddef>
#include <expected>
#include <filesystem>
#include <optional>
#include <stop_token>
#include <string>
#include <vector>

namespace geosun::splat::training::partition {

    struct GlobalRoiObb {
        bool active = false;
        glm::vec3 min_local{0.0f};
        glm::vec3 max_local{0.0f};
        glm::mat4 world_to_box{1.0f};

        [[nodiscard]] bool contains(const float x, const float y, const float z) const noexcept {
            if (!active) {
                return true;
            }
            const glm::vec4 p = world_to_box * glm::vec4(x, y, z, 1.0f);
            return p.x >= min_local.x && p.x <= max_local.x &&
                   p.y >= min_local.y && p.y <= max_local.y &&
                   p.z >= min_local.z && p.z <= max_local.z;
        }
    };

    struct CoarseProxyConfig {
        std::size_t max_proxy_splats = 500'000u;
        double near_band_m = 25.0;
        double mid_band_m = 80.0;
        double near_quota_share = 0.50;
        double mid_quota_share = 0.35;
        double far_quota_share = 0.15;
        float min_opacity = 0.05f;
        // Optional global ROI OBB: when active, only splats inside (block_halo ∩ global_roi)
        // are excluded as actively trained, so rotated-OBB corner triangles (block_halo \ global_roi)
        // remain seamlessly covered by the Stage-1 frozen proxy.
        GlobalRoiObb global_roi{};
    };

    // Streams Stage-1 coarse SH0 splats from `coarse_gshard_path`, drops everything inside
    // `[block_halo_min, block_halo_max]`, and builds a distance-stratified (near-dense,
    // far-coarse) exterior frozen proxy SplatData capped to `config.max_proxy_splats`.
    // Returns std::nullopt when no exterior splats exist outside the block halo.
    [[nodiscard]] std::expected<std::optional<core::SplatData>, std::string> sample_coarse_exterior_proxy(
        const std::filesystem::path& coarse_gshard_path,
        const glm::dvec3& block_halo_min,
        const glm::dvec3& block_halo_max,
        float scene_scale,
        const CoarseProxyConfig& config = {},
        core::Device target_device = core::Device::CUDA,
        std::stop_token stop = {});

    // Pure-CPU record-level variant (useful for unit tests & diagnostics).
    [[nodiscard]] std::expected<std::vector<io::DiffuseSplatRecord>, std::string> sample_coarse_exterior_records(
        const std::filesystem::path& coarse_gshard_path,
        const glm::dvec3& block_halo_min,
        const glm::dvec3& block_halo_max,
        const CoarseProxyConfig& config = {},
        std::stop_token stop = {});

} // namespace geosun::splat::training::partition
