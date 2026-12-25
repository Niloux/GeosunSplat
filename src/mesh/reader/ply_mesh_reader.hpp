/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "mesh/mesh_types.hpp"

#include <expected>
#include <filesystem>
#include <string>

#include <glm/glm.hpp>

namespace geosun::splat::mesh {

    struct LoadedPlyMesh {
        TriangleMesh mesh;
        glm::dvec3 bounds_min{0.0};
        glm::dvec3 bounds_max{0.0};
        bool has_vertex_colors = false;
        bool has_uvs = false;
        bool normals_synthesized = false;
    };

    // Scans up to 65536 bytes of a PLY header (Unicode-safe) and returns true iff
    // the file starts with `ply`, reaches `end_header`, and defines an `element face`
    // with count > 0 and a `property list ... vertex_indices|vertex_index`.
    [[nodiscard]] std::expected<bool, std::string> probe_ply_is_triangle_mesh(
        const std::filesystem::path& ply_path);

    // Loads a binary (little/big endian) or ASCII PLY polygon mesh (fan-triangulating
    // k >= 3 faces), validates vertex finiteness and face indices, computes double-precision
    // AABB bounds, preserves optional RGB colors (auto-scaling unit [0, 1] float colors)
    // and UVs (`u/v`, `s/t`, or `texture_u/texture_v`), and synthesizes area-weighted vertex
    // normals when normals are missing or contain non-finite components.
    [[nodiscard]] std::expected<LoadedPlyMesh, std::string> load_ply_mesh(
        const std::filesystem::path& ply_path);

} // namespace geosun::splat::mesh
