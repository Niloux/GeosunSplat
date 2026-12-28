/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/splat_data.hpp"

#include <glm/glm.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <span>
#include <stop_token>
#include <string>
#include <type_traits>
#include <vector>

namespace geosun::splat::io {

    // Packed diffuse SH0 splat record shared by GSHARD01 binary shard files across
    // M1 (tiled OSGB mesh extraction), M3 (partitioned training), and M4 (.rad LoD build).
    struct DiffuseSplatRecord {
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
        float f_dc[3] = {0.0f, 0.0f, 0.0f};
        float scale[3] = {0.0f, 0.0f, 0.0f};
        float rot[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        float opacity = 0.0f;
    };
    static_assert(sizeof(DiffuseSplatRecord) == 56u);
    static_assert(std::is_trivially_copyable_v<DiffuseSplatRecord>);

    struct TileShardEntry {
        std::string id;
        std::int32_t gx = 0;
        std::int32_t gy = 0;
        glm::dvec3 core_min{0.0};
        glm::dvec3 core_max{0.0};
        double halo_m = 0.0;
        std::size_t total_splats = 0;
        std::size_t core_splats = 0;
        std::filesystem::path file_path;
    };

    struct TileShardManifest {
        int version = 1;
        double macro_tile_size_m = 0.0;
        double halo_m = 0.0;
        float scene_scale = 1.0f;
        glm::dvec3 world_min{0.0};
        glm::dvec3 world_max{0.0};
        std::size_t total_core_splats = 0;
        std::filesystem::path base_dir;
        std::vector<TileShardEntry> tiles;
    };

    // Writes a GSHARD01 file atomically via .pending + rename.
    [[nodiscard]] std::expected<void, std::string> write_gshard_atomic(
        const std::filesystem::path& path,
        std::span<const DiffuseSplatRecord> records);

    // Reads a complete GSHARD01 file into memory.
    [[nodiscard]] std::expected<std::vector<DiffuseSplatRecord>, std::string> read_gshard_all(
        const std::filesystem::path& path);

    // Streams a GSHARD01 file in bounded chunks (`max_records_to_read == 0` reads all records).
    [[nodiscard]] std::expected<std::uint64_t, std::string> stream_gshard_records(
        const std::filesystem::path& path,
        std::size_t max_records_to_read,
        const std::function<bool(std::span<const DiffuseSplatRecord>)>& on_chunk,
        std::stop_token stop = {});

    // Reads GSHARD01 header only (returns record count).
    [[nodiscard]] std::expected<std::uint64_t, std::string> probe_gshard_count(
        const std::filesystem::path& path);

    // Extracts a diffuse SH0 SplatData (active prefix only, finite + non-deleted) to DiffuseSplatRecord vector.
    [[nodiscard]] std::expected<std::vector<DiffuseSplatRecord>, std::string> extract_diffuse_splat_records(
        const core::SplatData& splats);

    // Builds a diffuse SH0 CUDA SplatData from DiffuseSplatRecord span.
    [[nodiscard]] std::expected<core::SplatData, std::string> splat_data_from_diffuse_records(
        std::span<const DiffuseSplatRecord> records,
        float scene_scale,
        core::Device device = core::Device::CUDA);

    // Writes tiles_manifest.json atomically (schema version 1, byte-compatible with M1 TileShardStore).
    [[nodiscard]] std::expected<void, std::string> write_tile_shard_manifest_v1_atomic(
        const std::filesystem::path& manifest_path,
        const TileShardManifest& manifest);

    // Reads and validates tiles_manifest.json (schema version 1).
    [[nodiscard]] std::expected<TileShardManifest, std::string> read_tile_shard_manifest_v1(
        const std::filesystem::path& manifest_path);

    // Out-of-core streaming PLY stitcher: streams disjoint Core prefixes from every manifest shard
    // into a standard binary_little_endian SH0 3DGS PLY file using bounded (< 16 MiB) RAM.
    // Optionally appends extra records (e.g., Skybox background shell) at the tail.
    [[nodiscard]] std::expected<std::size_t, std::string> stitch_manifest_cores_to_ply_atomic(
        const TileShardManifest& manifest,
        const std::filesystem::path& output_ply_path,
        std::span<const DiffuseSplatRecord> extra_tail_records = {},
        std::stop_token stop = {});

} // namespace geosun::splat::io
