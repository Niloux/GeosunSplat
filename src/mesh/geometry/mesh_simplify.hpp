/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "mesh/mesh_types.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <stop_token>
#include <string>

#include <glm/glm.hpp>

namespace geosun::splat::mesh {

    // Evaluates whether collapsing `p_from` -> `p_to` alongside `p_other` preserves the plane
    // perpendicular to `axis` (0=X, 1=Y, 2=Z) using the right-handed tangent axes
    // a1 = (axis + 1) % 3, a2 = (axis + 2) % 3.
    [[nodiscard]] bool seam_collapse_preserves_plane(
        const glm::vec3& p_from,
        const glm::vec3& p_to,
        const glm::vec3& p_other,
        int axis,
        float normal_cos_min = 0.9f,
        float plane_tol = 1e-3f) noexcept;

    // Collapses short edges on a planar thin piece perpendicular to `axis` (0=X, 1=Y, 2=Z),
    // accepting in-plane collapses and rejecting any collapse that flips orientation or
    // introduces an out-of-plane spike. Returns the number of accepted collapses.
    std::size_t thin_piece_seams(
        TriangleMesh& mesh,
        int axis,
        float max_edge_len,
        float plane_tol = 1e-3f,
        std::span<const std::uint8_t> vertex_locks = {},
        std::stop_token stop = {});

    // Simplifies `mesh` via meshoptimizer after shifting vertices to the local centroid origin
    // to preserve float32 quadric precision on large-coordinate scenes. Honors `vertex_locks`
    // (meshopt_SimplifyVertex_* flags) and optional `meshopt_SimplifyPrune`.
    // Returns the resulting relative error from meshoptimizer.
    [[nodiscard]] std::expected<float, std::string> simplify_mesh_local_origin(
        TriangleMesh& mesh,
        std::size_t target_faces,
        float target_error,
        std::span<const std::uint8_t> vertex_locks = {},
        bool prune_islands = false);

    // Convenience wrapper that translates a world-space geometric error budget `max_world_error`
    // (in scene units, e.g. 0.9 * voxel_size) into meshoptimizer's extent-relative target_error
    // using meshopt_simplifyScale on the centroid-shifted mesh.
    [[nodiscard]] std::expected<float, std::string> simplify_mesh_world_error(
        TriangleMesh& mesh,
        float max_world_error,
        std::size_t min_target_faces = 4,
        std::span<const std::uint8_t> vertex_locks = {},
        bool prune_islands = true);

    // Parallel absolute-error QEM simplification via meshopt_simplifyWithAttributes without
    // modifying vertex positions: every surviving triangle in `out_faces` references original
    // vertex indices of `mesh` with bit-exact coordinates. Honors caller `vertex_locks` and
    // automatically locks internal spatial-bucket seams when parallelized.
    [[nodiscard]] std::expected<void, std::string> simplify_mesh_absolute_error_indexed(
        const TriangleMesh& mesh,
        float max_world_error,
        std::size_t min_target_faces,
        std::span<const std::uint8_t> vertex_locks,
        bool prune_islands,
        std::vector<glm::uvec3>& out_faces);

} // namespace geosun::splat::mesh
