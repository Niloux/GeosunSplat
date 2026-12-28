/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "mesh/lod/quadtree_hlod.hpp"
#include "mesh/mesh_types.hpp"
#include "mesh/texture/page_store.hpp"

#include <cstddef>
#include <expected>
#include <filesystem>
#include <span>
#include <stop_token>
#include <string>

#include <glm/glm.hpp>

namespace geosun::splat::mesh {

    // Metadata-only options for OSGB export (`srs_origin` is never subtracted from vertices
    // or MatrixTransform translations).
    struct OsgbWriteOptions {
        std::string srs = "ENU:0,0";
        glm::dvec3 srs_origin{0.0, 0.0, 0.0};
        bool write_metadata = true;
    };

    // Writes an HLOD tree as wide-compatible OSG v91 binary `.osgb` files (zlib gzip, attributes=0,
    // double-precision MatrixTransform per tile, zero duplicate JPEGs per file, GL_CLAMP_TO_EDGE,
    // MaxAnisotropy=4.0, WriteHint=STORE_INLINE, NumChildrenThatCannotBeExpired=1, leaf Geodes
    // omitting redundant PagedLOD wrappers) and publishes payload-only (`Data/`, `Model.osgb`,
    // optional `metadata.xml`) via `.osgb.pending/` atomic swap, leaving `<output_dir>/logs/` and
    // sibling `.ply`/`.sog` files untouched. Returns `<output_dir>/Model.osgb`.
    //
    // Infers per-node PageStore offsets sequentially across `tree.nodes` from each node's maximum
    // non-negative `face_page` index + 1.
    [[nodiscard]] std::expected<std::filesystem::path, std::string> write_osgb_hlod_atomic(
        const std::filesystem::path& output_dir,
        const HlodTree& tree,
        const PageStore& page_store,
        const OsgbWriteOptions& options = {},
        const MeshProgressCallback& progress = {},
        std::stop_token stop = {});

    // Same as `write_osgb_hlod_atomic`, using explicit per-node global PageStore offsets
    // (`node_page_offsets.size() == tree.nodes.size()`).
    [[nodiscard]] std::expected<std::filesystem::path, std::string>
    write_osgb_hlod_atomic_with_page_offsets(
        const std::filesystem::path& output_dir,
        const HlodTree& tree,
        const PageStore& page_store,
        std::span<const std::size_t> node_page_offsets,
        const OsgbWriteOptions& options = {},
        const MeshProgressCallback& progress = {},
        std::stop_token stop = {});

    struct OsgbRootRef {
        std::string id;
        std::string data_rel_path; // strictly downward path relative to Data/ (zero "..")
        glm::dvec3 sphere_center{0.0};
        double sphere_radius = 0.0;
    };

    // Incremental payload-atomic OSGB v91 writer for two-phase tiled streaming:
    // - Phase 1 calls `write_macro_tile_subtree` once per macro-tile, immediately persisting
    //   `Data/Tile_+xxx_+yyy/*.osgb` inside `.osgb.pending/Data/` so host RAM/VRAM and PageStore
    //   disk can be released before the next tile.
    // - Phase 2 (when >4 macro-tiles) calls `write_upper_pyramid_node` for each coarsened upper
    //   node directly inside `.osgb.pending/Data/<id>.osgb` with downward relative child paths.
    // - `publish_atomic` writes `Model.osgb` + optional `metadata.xml` and atomically swaps
    //   payloads without touching `<output_dir>/logs/` or sibling `.ply`/`.sog`. Any early exit or
    //   cancellation automatically removes `.osgb.pending/` via RAII with zero residue.
    class OsgbStreamingWriter {
    public:
        OsgbStreamingWriter() = default;
        ~OsgbStreamingWriter() noexcept;
        OsgbStreamingWriter(OsgbStreamingWriter&&) noexcept;
        OsgbStreamingWriter& operator=(OsgbStreamingWriter&&) noexcept;
        OsgbStreamingWriter(const OsgbStreamingWriter&) = delete;
        OsgbStreamingWriter& operator=(const OsgbStreamingWriter&) = delete;

        [[nodiscard]] static std::expected<OsgbStreamingWriter, std::string> begin(
            const std::filesystem::path& output_dir,
            const OsgbWriteOptions& options = {});

        [[nodiscard]] std::expected<void, std::string> write_macro_tile_subtree(
            const HlodTree& tile_tree,
            const PageStore& page_store,
            std::span<const std::size_t> node_page_offsets,
            std::stop_token stop = {});

        [[nodiscard]] std::expected<void, std::string> write_upper_pyramid_node(
            const HlodNode& node,
            std::span<const std::string> child_data_rel_paths,
            const PageStore& page_store,
            std::size_t node_page_offset = 0u,
            std::stop_token stop = {});

        [[nodiscard]] std::expected<std::filesystem::path, std::string> publish_atomic(
            std::span<const OsgbRootRef> top_level_roots,
            std::stop_token stop = {});

        void abort() noexcept;

    private:
        std::filesystem::path output_dir_;
        std::filesystem::path pending_dir_;
        std::filesystem::path pending_data_;
        OsgbWriteOptions options_;
        bool active_ = false;
    };

} // namespace geosun::splat::mesh
