/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "io/formats/rad_format.hpp"
#include "io/tile_shard_format.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <stop_token>
#include <string>

namespace geosun::splat::io {

    struct RadBuildConfig {
        std::uint32_t page_splats = kRadDefaultPageSplats; // 65,536 splats/page
        std::uint32_t cluster_ratio = 8u;                  // 8:1 moment-matched reduction per LoD level
        int zstd_level = 3;
        std::size_t max_tile_root_splats = 16'384u;        // coarse summary retained per tile for rich upper-tree pages
    };

    struct RadBuildSummary {
        std::filesystem::path rad_path;
        std::filesystem::path meta_path;
        std::uint32_t num_pages = 0;
        std::uint32_t max_lod_level = 0;
        std::uint64_t total_leaves = 0;
        std::uint64_t total_nodes = 0;
        std::uint64_t rad_file_bytes = 0;
        std::uint64_t meta_file_bytes = 0;
    };

    // 4-stage out-of-core .rad paged LoD builder consuming M3 `tiles_manifest.json`.
    // Processes one tile shard at a time (peak RAM << 4 GB regardless of total scene size):
    //   1) Disjoint Core prefix load + 63-bit 3D Morton sort
    //   2) 64K-splat leaf page quantization (16 B/splat + double3 origin) & Zstd spill
    //   3) Bottom-up moment-matched spatial clustering to tile coarse root
    //   4) Merge tile roots into Chunk 0 (Page 0) + atomic .rad and .rad.meta publication
    [[nodiscard]] std::expected<RadBuildSummary, std::string> build_rad_from_manifest(
        const std::filesystem::path& manifest_path,
        const std::filesystem::path& output_rad_path,
        const RadBuildConfig& config = {},
        std::stop_token stop = {});

    // Out-of-core .rad builder directly from a binary_little_endian 3DGS .ply file
    // (streams in bounded chunks of `chunk_splats`, default 2M splats ~ 112 MB RAM).
    [[nodiscard]] std::expected<RadBuildSummary, std::string> build_rad_from_ply(
        const std::filesystem::path& ply_path,
        const std::filesystem::path& output_rad_path,
        const RadBuildConfig& config = {},
        std::size_t chunk_splats = 2'000'000u,
        std::stop_token stop = {});

} // namespace geosun::splat::io
