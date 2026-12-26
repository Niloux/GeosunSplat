/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "mesh/mesh_types.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <span>
#include <stop_token>
#include <string>
#include <utility>
#include <vector>

#include <glm/glm.hpp>

namespace geosun::splat::mesh {

    // Evaluates combined occupancy at batch query points for linear-prediction edge refinement.
    // Returns false and sets `error_out` on failure or cancellation.
    using EdgeOccupancyEval = std::function<bool(
        const std::vector<glm::vec3>& query_points,
        std::vector<float>& out_occupancy,
        std::string& error_out)>;

    struct DelaunaySurfaceOptions {
        float iso_level = 0.5f;
        // 0 = derive from available system RAM (capped at 40M points).
        // Tests may override to a small value to exercise blocked stitching.
        std::size_t max_single_block_points = 0;
        // Target points per spatial block when blocked mode is active (0 = match cap).
        std::size_t block_target_points = 0;
        // Vertices at index >= first_open_vertex (e.g. camera centers) are known-open hull
        // anchors and are excluded from per-vertex local_spacing calculation.
        std::size_t first_open_vertex = static_cast<std::size_t>(-1);
        // When > 0, drops emitted bridge triangles whose longest edge exceeds
        // min(edge_ceiling_factor * spacing_floor, edge_local_factor * min_corner_local_spacing).
        float spacing_floor = 0.0f;
        float edge_local_factor = 8.0f;
        float edge_ceiling_factor = 20.0f;
        // Optional bisection refinement passes on crossing edges.
        int bisect_iters = 0;
        EdgeOccupancyEval edge_occupancy_eval;
        // Optional error-bounded streaming pre-simplification for KD-blocked extraction (> 0 enables).
        // Each flush batch runs MarchingTets + boundary-locked QEM simplification and welds across
        // batches by exact global cut-edge keys so peak host RAM stays O(batch) instead of O(scene).
        float stream_simplify_world_error = 0.0f;
        // Crossing-tet flush threshold for streaming mode (0 = auto-derive from available host RAM).
        std::size_t stream_flush_tets = 0;
        MeshProgressCallback progress;
        float progress_start = 0.0f;
        float progress_end = 100.0f;
    };

    struct DelaunaySurfaceResult {
        TriangleMesh mesh;
        std::size_t block_count = 0;
        std::size_t crossing_tets = 0;
        std::size_t capped_faces = 0;
        std::size_t stream_batches = 0;
    };

    // Extracts the isosurface from tetrahedral cells using a verified 16-case outward-winding
    // MarchingTets table. Positive-oriented tets satisfy ((p1-p0) x (p2-p0)) . (p3-p0) > 0
    // (matching GEO::PCK::orient_3d == GEO::POSITIVE). Negative tets are reoriented locally by
    // swapping (v2, v3); zero-volume tets are skipped. Tets whose solid corners are all marked
    // unknown are skipped.
    void extract_marching_tets(
        std::span<const glm::dvec3> points,
        std::span<const glm::uvec4> tets,
        std::span<const float> occ,
        std::span<const std::uint8_t> unknown_flags,
        float iso,
        TriangleMesh& out_mesh,
        std::vector<std::pair<std::uint32_t, std::uint32_t>>* out_edge_endpoints = nullptr);

    // Builds an exact-predicate 3D Delaunay triangulation (fresh Geogram Delaunay_psm BDEL
    // instance per call with SOS_LEXICO tie-breaking) and extracts the watertight isosurface.
    // Uses global triangulation below max_single_block_points, or circumsphere-verified spatial
    // block stitching with zero distant camera injection above that limit.
    [[nodiscard]] std::expected<DelaunaySurfaceResult, std::string> run_exact_delaunay_surface(
        std::span<const glm::dvec3> points,
        std::span<const float> occ,
        std::span<const std::uint8_t> unknown_flags = {},
        const DelaunaySurfaceOptions& options = {},
        std::stop_token stop = {});

} // namespace geosun::splat::mesh
