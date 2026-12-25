/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "mesh/mesh_settings.hpp"
#include "mesh/mesh_types.hpp"

#include <cstdint>
#include <expected>
#include <stop_token>
#include <string>
#include <vector>

#include <glm/glm.hpp>

namespace geosun::splat::mesh {

    struct HlodNode {
        std::string id;
        int level = 0; // 0 = Smart3D macro root (coarsest), increasing toward leaves.
        std::int32_t macro_x = 0;
        std::int32_t macro_y = 0;
        // Node AABB center in world ENU coordinates; `osgb_writer` subtracts this origin to store
        // float32 vertices under a double-precision MatrixTransform. `mesh.vertices` remain in
        // world ENU coordinates so texture baking can project directly without origin offsets.
        glm::dvec3 local_origin{0.0};
        // Tight bounding sphere in world ENU coordinates enclosing the entire subtree.
        glm::dvec3 sphere_center{0.0};
        double sphere_radius = 0.0;
        // Constant screen-space pixel diameter switch threshold (> 0 for non-leaf, 0 for leaf).
        float switch_px = 0.0f;
        TriangleMesh mesh;
        std::vector<int> children; // indices into HlodTree::nodes
    };

    struct HlodTree {
        std::vector<HlodNode> nodes;
        std::vector<int> macro_roots; // indices into HlodTree::nodes
        float leaf_size_m = 0.0f;
        float macro_tile_size_m = 0.0f;
        int max_depth = 0;
    };

    // Clips `seamless_mesh` to a regular leaf grid, groups leaves into Smart3D macro-tiles
    // (~200-250 m, 3-4 quadtree levels where applicable), and constructs bottom-up 2x2 -> 1 HLOD
    // parents by welding child boundaries, unlocking interior child-to-child seams while locking
    // only outer parent boundaries, simplifying around the parent's local centroid with
    // `prune_islands = true`, collapsing pass-through single children (zero cloned levels), and
    // computing tight double-precision bounding spheres.
    [[nodiscard]] std::expected<HlodTree, std::string> build_smart3d_quadtree_hlod(
        const TriangleMesh& seamless_mesh,
        const SplatMeshSettings& settings,
        const MeshProgressCallback& progress = {},
        std::stop_token stop = {});

} // namespace geosun::splat::mesh
