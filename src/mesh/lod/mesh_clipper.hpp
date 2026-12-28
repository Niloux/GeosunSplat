/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "mesh/mesh_types.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <stop_token>
#include <string>
#include <vector>

namespace geosun::splat::mesh {

    struct ClippedCell {
        std::int32_t gx = 0;
        std::int32_t gy = 0;
        std::int32_t gz = 0;
        TriangleMesh mesh;
        // 1 if the vertex lies on an active outer cut plane of this cell, 0 if strictly interior.
        std::vector<std::uint8_t> boundary_vertex_mask;
    };

    // Clips `seamless_mesh_with_normals` against axis-aligned world grid planes at multiples of
    // `leaf_size_m` in X and Y (and optionally Z planes for any column exceeding `max_leaf_faces`
    // when `max_leaf_faces > 0`). Computes area-weighted unit vertex normals on the full seamless
    // mesh prior to splitting when `mesh.normals.size() != mesh.vertices.size()`.
    //
    // Edge-plane intersections are evaluated in canonical ordered endpoint order in double
    // precision and pinned to the split plane value so neighboring cells share bit-identical
    // vertex positions and interpolated normals along every shared cut plane.
    [[nodiscard]] std::expected<std::vector<ClippedCell>, std::string> clip_mesh_to_grid(
        const TriangleMesh& seamless_mesh_with_normals,
        float leaf_size_m,
        std::size_t max_leaf_faces = 0u,
        std::stop_token stop = {});

    // Splits a single cell mesh into up to 4 axis-aligned XY quadrants along the midpoint planes
    // `x == 0.5 * (x_lo + x_hi)` and `y == 0.5 * (y_lo + y_hi)` using exact double-precision
    // ordered-endpoint clipping. Returns non-empty quadrants with `gx` in {0, 1} and `gy` in {0, 1}.
    [[nodiscard]] std::expected<std::vector<ClippedCell>, std::string> split_mesh_xy_quadrants(
        const TriangleMesh& cell_mesh,
        double x_lo,
        double x_hi,
        double y_lo,
        double y_hi,
        std::stop_token stop = {});

    // Clips a halo-padded mesh strictly to the axis-aligned XY box `[x_lo, x_hi] x [y_lo, y_hi]`
    // using exact double-precision ordered-endpoint plane intersection so adjacent macro-tiles
    // sharing a cut plane share bit-identical boundary vertices, edges, and pre-clip normals.
    // Polygons lying wholly on `x_lo` or `y_lo` are kept; polygons lying wholly on `x_hi` or
    // `y_hi` are routed to the neighboring tile (half-open ownership, zero duplicate faces).
    // Returns an empty `ClippedCell::mesh` (not an error) if no faces intersect the box.
    [[nodiscard]] std::expected<ClippedCell, std::string> clip_mesh_to_xy_box(
        const TriangleMesh& halo_mesh_with_normals,
        double x_lo,
        double x_hi,
        double y_lo,
        double y_hi,
        std::stop_token stop = {});

} // namespace geosun::splat::mesh
