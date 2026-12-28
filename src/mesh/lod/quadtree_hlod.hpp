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
        // Optional XY clip bounds [bounds_min, bounds_max] of this node in world ENU coordinates
        // so inward LoD skirts can be extruded on every internal quadtree cut plane as well as
        // outer macro-tile borders.
        bool has_xy_bounds = false;
        glm::dvec2 bounds_min{0.0};
        glm::dvec2 bounds_max{0.0};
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

    // Appends inward-oriented anti-crack skirts along open boundary edges lying on the outer XY
    // cut planes `[x_lo, x_hi] x [y_lo, y_hi]`. Skirt quads extrude along `-normalize(normal)` by
    // `skirt_depth` (clamped to `[0.02, max(0.35, 0.03 * node_span)]` m), inherit boundary vertex
    // UVs/normals/colors and parent `face_page`, and leave interior natural rims untouched.
    // Returns number of skirt faces added.
    std::size_t append_lod_boundary_skirts(
        TriangleMesh& mesh,
        double x_lo,
        double x_hi,
        double y_lo,
        double y_hi,
        float skirt_depth);

    // Expands bounding spheres bottom-up across `tree` so every node's sphere strictly encloses
    // both its own mesh vertices (e.g. newly appended LoD skirts) and all child bounding spheres.
    void expand_hlod_tree_spheres_to_geometry(HlodTree& tree);

    // Formats a Smart3D macro-tile identifier ("Tile_+000_+000" / "Tile_-001_+002").
    [[nodiscard]] std::string format_smart3d_macro_id(std::int32_t mx, std::int32_t my);

    // Builds the internal Smart3D quadtree HLOD for a single already-clipped macro-tile `(mx, my)`
    // covering `[mx * M, (mx + 1) * M] x [my * M, (my + 1) * M]` where `M = macro_span_cells * leaf_size_m`.
    [[nodiscard]] std::expected<HlodTree, std::string> build_single_macro_tile_hlod(
        const TriangleMesh& clipped_macro_mesh,
        std::int32_t mx,
        std::int32_t my,
        float leaf_size_m,
        int macro_span_cells,
        const SplatMeshSettings& settings,
        std::stop_token stop = {});

    struct UpperPyramidInput {
        std::int32_t mx = 0;
        std::int32_t my = 0;
        std::string id;            // e.g. "Tile_+000_+000"
        std::string data_rel_path; // relative to Data/, e.g. "Tile_+000_+000/Tile_+000_+000.osgb"
        glm::dvec3 sphere_center{0.0};
        double sphere_radius = 0.0;
        TriangleMesh mesh; // lightweight untextured macro-root mesh in world ENU coords
    };

    struct UpperPyramidNode {
        HlodNode node; // node.id = "Pyramid_L{k}_+xxx_+yyy", node.mesh in world ENU coords
        std::string data_rel_path;             // e.g. "Pyramid_L1_+000_+000.osgb"
        std::vector<std::string> child_rel_paths; // strictly downward relative to Data/ (zero "..")
        int height_above_macro = 1;            // 1 = merges 2x2 macro roots, +1 per upper level
        glm::dvec2 bounds_min{0.0};
        glm::dvec2 bounds_max{0.0};
    };

    struct UpperPyramidRootRef {
        std::string id;
        std::string data_rel_path; // relative to Data/
        glm::dvec3 sphere_center{0.0};
        double sphere_radius = 0.0;
    };

    struct UpperPyramidPlan {
        // Newly synthesized upper-pyramid nodes ordered bottom-up (L1, L2, ...).
        // Empty when macro_roots.size() <= 4 (Model.osgb references macro tiles directly).
        std::vector<UpperPyramidNode> upper_nodes;
        // Final top-level roots referenced by Model.osgb (1..4 entries).
        std::vector<UpperPyramidRootRef> top_roots;
    };

    // Phase 2 upper macro-pyramid builder: when more than 4 macro-tiles exist, iteratively merges
    // 2x2 macro-roots bottom-up, unlocking shared macro-tile seams while locking outer perimeters,
    // until <= 4 top-level roots remain for Model.osgb.
    [[nodiscard]] std::expected<UpperPyramidPlan, std::string> build_upper_macro_pyramid(
        std::vector<UpperPyramidInput> macro_roots,
        float macro_tile_size_m,
        const SplatMeshSettings& settings,
        std::stop_token stop = {});

} // namespace geosun::splat::mesh
