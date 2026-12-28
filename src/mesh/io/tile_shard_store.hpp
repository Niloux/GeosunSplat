/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/splat_data.hpp"

#include <glm/glm.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <type_traits>
#include <vector>

namespace geosun::splat::mesh {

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

    // Fast header-only scan (up to 1 MiB) extracting `element vertex <N>` after validating
    // `ply` magic and `end_header`.
    [[nodiscard]] std::expected<std::size_t, std::string> probe_ply_vertex_count(
        const std::filesystem::path& ply_path);

    // Returns `path` if it is a regular file named `tiles_manifest.json` (case-insensitive),
    // or `path / "tiles_manifest.json"` if `path` is a directory containing it, else `std::nullopt`.
    [[nodiscard]] std::optional<std::filesystem::path> resolve_tile_manifest_path(
        const std::filesystem::path& path);

    // Strictly parses and validates a `tiles_manifest.json` file (version == 1, non-empty tiles,
    // finite ordered bounds, no `..` or absolute/drive path traversal in relative shard paths)
    // and resolves each entry's `file_path` relative to `manifest_path.parent_path()`.
    [[nodiscard]] std::expected<TileShardManifest, std::string> read_tile_shard_manifest(
        const std::filesystem::path& manifest_path);

    // Validates and atomically writes `manifest` via temp-file + rename, storing shard paths
    // relative to `manifest_path.parent_path()` whenever possible.
    [[nodiscard]] std::expected<void, std::string> write_tile_shard_manifest_atomic(
        const std::filesystem::path& manifest_path,
        const TileShardManifest& manifest);

    // Writes a binary GSHARD01 file (16-byte header: 8-byte magic "GSHARD01" + uint64_t count,
    // followed by `count * 56` raw DiffuseSplatRecord bytes) atomically via temp-file + rename.
    [[nodiscard]] std::expected<void, std::string> write_gshard_file(
        const std::filesystem::path& path,
        std::span<const DiffuseSplatRecord> records);

    // Reads and validates a binary GSHARD01 file into a flat vector of DiffuseSplatRecord.
    [[nodiscard]] std::expected<std::vector<DiffuseSplatRecord>, std::string> read_gshard_file(
        const std::filesystem::path& path);

    // Optional spatial pre-filter matching `filter_splats_for_mesh` (rotated ROI cropbox and/or
    // max_range around active cameras) applied during Pass 1/Pass 2 sharding so km-radius
    // skybox_shell splats do not spawn empty macro-tiles or distort spatial spacing estimation.
    struct TileSpatialFilter {
        bool has_cropbox = false;
        glm::mat4 world_to_box{1.0f};
        glm::vec3 box_half_extents{0.0f};
        float max_range = 0.0f; // > 0 filters splats beyond max_range (m) from nearest camera
        std::vector<glm::vec3> camera_centers;
        // Optional camera bounding box fallback when `camera_centers` is empty.
        bool has_camera_bbox = false;
        glm::vec3 camera_bbox_min{0.0f};
        glm::vec3 camera_bbox_max{0.0f};
    };

    // World-origin-aligned out-of-core macro-tile splat store supporting both direct manifest
    // consumption (zero-duplication disjoint core ownership across overlapping manifest shards)
    // and streaming two-pass PLY/SplatData sharding into RAII scratch `.gshard` files.
    //
    // Manifest disjoint-ownership invariant:
    // - If a manifest entry has `0 < core_splats < total_splats`, its prefix `[0, core_splats)`
    //   is treated as its exact disjoint core record set (halo suffix skipped).
    // - Otherwise, if `entry.halo_m > 0`, records are filtered to the entry's half-open core box
    //   `[core_min, core_max)` on X/Y/Z (closed on max edges that have no adjacent neighbor tile,
    //   including the global max edge) BEFORE testing inclusion in the requested macro-tile's
    //   padded box `[core_min - halo_m, core_max + halo_m]`.
    // - Otherwise (`entry.halo_m == 0`), all valid records in the entry are disjoint core records.
    class TileShardStore {
    public:
        struct MacroTileBox {
            std::int32_t mx = 0;
            std::int32_t my = 0;
            std::string id;
            glm::dvec2 core_min{0.0};
            glm::dvec2 core_max{0.0};
            double halo_m = 0.0;
            std::size_t core_splats = 0;
            std::size_t estimated_splats = 0;
        };

        TileShardStore() = default;
        ~TileShardStore();

        TileShardStore(const TileShardStore&) = delete;
        TileShardStore& operator=(const TileShardStore&) = delete;

        TileShardStore(TileShardStore&& other) noexcept;
        TileShardStore& operator=(TileShardStore&& other) noexcept;

        [[nodiscard]] static std::expected<TileShardStore, std::string> open_from_manifest(
            const std::filesystem::path& manifest_path,
            double override_macro_tile_size_m = 0.0,
            double override_halo_m = 0.0,
            std::stop_token stop = {});

        [[nodiscard]] static std::expected<TileShardStore, std::string> create_from_ply(
            const std::filesystem::path& ply_path,
            const std::filesystem::path& scratch_parent_dir,
            double macro_tile_size_m,
            double halo_m,
            std::stop_token stop = {},
            const TileSpatialFilter* spatial_filter = nullptr);

        [[nodiscard]] static std::expected<TileShardStore, std::string> create_from_splat_data(
            const core::SplatData& splats,
            const std::filesystem::path& scratch_parent_dir,
            double macro_tile_size_m,
            double halo_m,
            std::stop_token stop = {},
            const TileSpatialFilter* spatial_filter = nullptr);

        [[nodiscard]] std::expected<core::SplatData, std::string> load_macro_tile_splats(
            std::size_t tile_index,
            std::stop_token stop = {}) const;

        // Loads a bounded uniformly stride-decimated diffuse SH0 proxy SplatData covering
        // `[bmin.x, bmax.x] x [bmin.y, bmax.y]` (at most `max_splats`, widening log-scale by
        // `0.5 * log(stride)` when decimated to preserve 2D surface coverage for coarse upper-LOD
        // texture baking without loading all child macro-tiles into VRAM).
        [[nodiscard]] std::expected<core::SplatData, std::string> load_region_proxy_splats(
            const glm::dvec2& bmin,
            const glm::dvec2& bmax,
            std::size_t max_splats,
            std::stop_token stop = {}) const;

        [[nodiscard]] const std::vector<MacroTileBox>& macro_tiles() const noexcept {
            return macro_tiles_;
        }
        [[nodiscard]] double macro_tile_size_m() const noexcept { return macro_tile_size_m_; }
        [[nodiscard]] double halo_m() const noexcept { return halo_m_; }
        [[nodiscard]] float scene_scale() const noexcept { return scene_scale_; }
        [[nodiscard]] const glm::dvec3& world_min() const noexcept { return world_min_; }
        [[nodiscard]] const glm::dvec3& world_max() const noexcept { return world_max_; }
        [[nodiscard]] std::size_t total_input_splats() const noexcept { return total_input_splats_; }
        [[nodiscard]] float estimated_spatial_spacing() const noexcept {
            return estimated_spatial_spacing_;
        }

        void cleanup() noexcept;

    private:
        struct ManifestTileOwnership {
            bool use_prefix_core = false;
            bool filter_core_box = false;
            bool inclusive_max_x = true;
            bool inclusive_max_y = true;
            bool inclusive_max_z = true;
            std::size_t scanned_core_splats = 0;
        };

        bool is_manifest_mode_ = false;
        bool owns_scratch_dir_ = false;
        std::filesystem::path scratch_dir_;
        double macro_tile_size_m_ = 0.0;
        double halo_m_ = 0.0;
        float scene_scale_ = 1.0f;
        glm::dvec3 world_min_{0.0};
        glm::dvec3 world_max_{0.0};
        std::size_t total_input_splats_ = 0;
        float estimated_spatial_spacing_ = 0.0f;
        std::vector<MacroTileBox> macro_tiles_;
        std::vector<std::filesystem::path> scratch_shard_paths_;
        TileShardManifest manifest_;
        std::vector<ManifestTileOwnership> manifest_ownership_;
    };

} // namespace geosun::splat::mesh
