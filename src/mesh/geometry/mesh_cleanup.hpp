/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "mesh/mesh_types.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <stop_token>
#include <string>
#include <unordered_set>

namespace geosun::splat::mesh {

    [[nodiscard]] inline std::uint64_t edge_key(const std::uint32_t a, const std::uint32_t b) noexcept {
        const std::uint32_t lo = std::min(a, b);
        const std::uint32_t hi = std::max(a, b);
        return (static_cast<std::uint64_t>(lo) << 32u) | static_cast<std::uint64_t>(hi);
    }

    struct MeshCleanupOptions {
        float merge_distance_factor = 1e-3f; // multiplied by voxel_size
        std::size_t min_component_faces = 0; // 0 = disable small-component culling
        float min_component_area = 0.0f;     // 0 = disable area-based component culling
        float spurious_edge_factor = 0.0f;   // 0 = disabled; >0 drops faces with edge > factor * p95
        float spurious_component_factor = 0.0f; // 0 = disabled; >0 drops components with diag < factor * p55
        bool remove_spikes = false;          // iteratively prune degree-1 spike faces
        // When true, anchors vertex merging at world origin (0,0,0) and uses voxel_size-scaled
        // fixed thresholds instead of mesh-local edge percentiles (p95/p55/median) for spurious
        // and spike pruning, keeping cleanup decisions identical across adjacent halo-padded tiles.
        bool deterministic_world_thresholds = false;
        bool relax_tangential = true;
        int relax_iters = 2;
        float relax_step = 0.35f;
        bool smooth_surface = true;
        int smooth_iters = 2;
        float taubin_lambda = 0.5f;
        float taubin_mu = -0.53f;
        bool fill_small_holes = true;
        int max_hole_edges = 64;
        MeshProgressCallback progress;
    };

    struct MeshCleanupStats {
        std::size_t merged_vertices = 0;
        std::size_t dropped_degenerate_faces = 0;
        std::size_t removed_duplicate_faces = 0;
        std::size_t removed_non_manifold_faces = 0;
        std::size_t removed_small_component_faces = 0;
        std::size_t removed_spurious_faces = 0;
        std::size_t removed_spike_faces = 0;
        std::size_t filled_holes = 0;
        std::size_t reverted_vertices = 0;
    };

    struct BoundaryNormalSample {
        glm::vec3 position{0.0f};
        glm::vec3 normal{0.0f, 0.0f, 1.0f};
    };

    // Recomputes area-weighted unit vertex normals in double precision.
    void compute_vertex_normals(TriangleMesh& mesh);

    // Restores saved pre-clip boundary vertex normals onto `mesh` after simplification by
    // matching bit-exact positions and selecting the candidate normal best aligned (`dot >= 0`)
    // with each vertex's recomputed normal, preserving opposing `+N`/`-N` sheets on double-sided
    // thin walls.
    void restore_compatible_boundary_normals(
        TriangleMesh& mesh,
        const std::vector<BoundaryNormalSample>& saved_boundary_normals);

    // Drops faces with duplicate indices, non-finite coordinates, or area < 1e-4 * voxel_size^2.
    // Never scales the threshold against scene extent.
    std::size_t drop_degenerate_faces(TriangleMesh& mesh, float voxel_size);

    // Merges vertices closer than merge_dist using centroid-shifted (or world-origin-anchored when
    // `anchor_world_origin` is true) double spatial hashing. Remaps `tracked_edges` (if non-null)
    // to the merged vertex indices.
    std::size_t merge_close_vertices(
        TriangleMesh& mesh,
        float merge_dist,
        std::unordered_set<std::uint64_t>* tracked_edges = nullptr,
        bool anchor_world_origin = false);

    // Removes duplicate triangles regardless of vertex order or winding.
    std::size_t remove_duplicate_faces(TriangleMesh& mesh);

    // Removes excess faces on non-manifold edges (>2 incident faces or duplicate directed half-edges)
    // and isolated components smaller than the configured thresholds, compacting all attributes together.
    std::size_t remove_non_manifold_and_small_components(
        TriangleMesh& mesh,
        std::size_t min_component_faces,
        float min_component_area,
        std::unordered_set<std::uint64_t>* tracked_edges = nullptr,
        std::size_t* out_non_manifold_removed = nullptr,
        std::size_t* out_small_component_removed = nullptr,
        std::stop_token stop = {});

    // Drops faces with any edge longer than edge_factor * ref_long and isolated connected
    // components (other than the largest) whose AABB diagonal is shorter than
    // component_factor * ref_comp. When `fixed_ref_edge > 0`, uses `fixed_ref_edge` instead of
    // mesh-local p95/p55 edge percentiles so decisions stay invariant across halo-padded tiles.
    std::size_t remove_spurious_faces_and_components(
        TriangleMesh& mesh,
        float edge_factor,
        float component_factor,
        std::unordered_set<std::uint64_t>* tracked_edges = nullptr,
        std::stop_token stop = {},
        float fixed_ref_edge = 0.0f);

    // Iteratively drops faces incident to degree-1 dangling spike vertices, compacting
    // attributes and remapping tracked_edges. When `fixed_ref_edge > 0`, uses `fixed_ref_edge`
    // instead of the mesh-local median edge length for spike length classification.
    std::size_t remove_mesh_spikes(
        TriangleMesh& mesh,
        std::unordered_set<std::uint64_t>* tracked_edges = nullptr,
        std::stop_token stop = {},
        float fixed_ref_edge = 0.0f);

    // Pure tangential umbrella relaxation (normal_weight = 0.0f) with iterative post-revert
    // inversion checking so reverting one vertex never flips an adjacent triangle.
    std::size_t relax_mesh_tangential(
        TriangleMesh& mesh,
        int iters,
        float step_size,
        const std::unordered_set<std::uint64_t>* locked_edges = nullptr,
        std::stop_token stop = {});

    // Shrink-free Taubin smoothing using compact CSR 1-ring traversal (no vector<vector>,
    // no leaking thread_local buffers) with iterative post-revert inversion checking.
    std::size_t smooth_mesh_taubin_csr(
        TriangleMesh& mesh,
        int iters,
        float lambda,
        float mu,
        const std::unordered_set<std::uint64_t>* locked_edges = nullptr,
        std::stop_token stop = {});

    // Executes full cleanup in strict topological order:
    //   merge vertices -> drop degenerate & duplicate faces -> remove non-manifold & small components
    //   -> tangential relaxation -> CSR 1-ring Taubin smoothing -> rim-preserving hole fill -> normals.
    [[nodiscard]] std::expected<MeshCleanupStats, std::string> clean_mesh_geometry(
        TriangleMesh& mesh,
        float voxel_size,
        const std::unordered_set<std::uint64_t>* protected_rim_edges = nullptr,
        const MeshCleanupOptions& options = {},
        std::stop_token stop = {});

} // namespace geosun::splat::mesh
