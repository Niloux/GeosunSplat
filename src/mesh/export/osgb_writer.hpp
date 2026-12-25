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

} // namespace geosun::splat::mesh
