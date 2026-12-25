/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/lod/mesh_clipper.hpp"
#include "mesh/lod/quadtree_hlod.hpp"
#include "mesh/mesh_settings.hpp"
#include "mesh/mesh_types.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numbers>
#include <set>
#include <stop_token>
#include <vector>

#include <glm/glm.hpp>

namespace {

    using geosun::splat::mesh::ClippedCell;
    using geosun::splat::mesh::HlodNode;
    using geosun::splat::mesh::HlodTree;
    using geosun::splat::mesh::SplatMeshSettings;
    using geosun::splat::mesh::TriangleMesh;

    [[nodiscard]] double compute_mesh_area(const TriangleMesh& mesh) {
        double total = 0.0;
        for (const auto& f : mesh.faces) {
            const glm::dvec3 p0(mesh.vertices[f.x]);
            const glm::dvec3 p1(mesh.vertices[f.y]);
            const glm::dvec3 p2(mesh.vertices[f.z]);
            total += 0.5 * glm::length(glm::cross(p1 - p0, p2 - p0));
        }
        return total;
    }

    [[nodiscard]] std::uint32_t canonical_float_bits(const float v) noexcept {
        return std::bit_cast<std::uint32_t>(v == 0.0f ? 0.0f : v);
    }

    struct BitVec3Key {
        std::uint32_t x = 0;
        std::uint32_t y = 0;
        std::uint32_t z = 0;
        auto operator<=>(const BitVec3Key&) const = default;
    };

    [[nodiscard]] BitVec3Key make_bit_key(const glm::vec3& v) noexcept {
        return {canonical_float_bits(v.x), canonical_float_bits(v.y), canonical_float_bits(v.z)};
    }

    // Builds an open curved hemisphere dome centered at (0, 0, 0) without normals.
    [[nodiscard]] TriangleMesh make_dome_mesh(const double radius, const int lon_segs, const int lat_segs) {
        TriangleMesh mesh;
        mesh.vertices.reserve(static_cast<std::size_t>(lat_segs) * static_cast<std::size_t>(lon_segs) + 1u);
        // Apex vertex (index 0).
        mesh.vertices.emplace_back(0.0f, 0.0f, static_cast<float>(radius));

        for (int r = 1; r <= lat_segs; ++r) {
            const double phi = (0.5 * std::numbers::pi) * (static_cast<double>(r) / static_cast<double>(lat_segs));
            const double sin_phi = std::sin(phi);
            const double cos_phi = std::cos(phi);
            for (int c = 0; c < lon_segs; ++c) {
                const double theta = (2.0 * std::numbers::pi) * (static_cast<double>(c) / static_cast<double>(lon_segs));
                mesh.vertices.emplace_back(
                    static_cast<float>(radius * sin_phi * std::cos(theta)),
                    static_cast<float>(radius * sin_phi * std::sin(theta)),
                    static_cast<float>(radius * cos_phi));
            }
        }

        auto ring_idx = [lon_segs](const int r, const int c) -> std::uint32_t {
            return static_cast<std::uint32_t>(1 + (r - 1) * lon_segs + (c % lon_segs));
        };

        for (int c = 0; c < lon_segs; ++c) {
            mesh.faces.emplace_back(0u, ring_idx(1, c), ring_idx(1, c + 1));
        }
        for (int r = 1; r < lat_segs; ++r) {
            for (int c = 0; c < lon_segs; ++c) {
                const std::uint32_t a = ring_idx(r, c);
                const std::uint32_t b = ring_idx(r + 1, c);
                const std::uint32_t d = ring_idx(r + 1, c + 1);
                const std::uint32_t e = ring_idx(r, c + 1);
                mesh.faces.emplace_back(a, b, d);
                mesh.faces.emplace_back(a, d, e);
            }
        }
        return mesh;
    }

    // Builds a tall open cylinder spanning [0, height] in Z centered at (cx, cy).
    [[nodiscard]] TriangleMesh make_tall_cylinder(
        const double cx,
        const double cy,
        const double radius,
        const double height,
        const int lon_segs,
        const int z_segs) {
        TriangleMesh mesh;
        for (int iz = 0; iz <= z_segs; ++iz) {
            const double z = height * (static_cast<double>(iz) / static_cast<double>(z_segs));
            for (int c = 0; c < lon_segs; ++c) {
                const double theta = (2.0 * std::numbers::pi) * (static_cast<double>(c) / static_cast<double>(lon_segs));
                mesh.vertices.emplace_back(
                    static_cast<float>(cx + radius * std::cos(theta)),
                    static_cast<float>(cy + radius * std::sin(theta)),
                    static_cast<float>(z));
            }
        }
        auto idx = [lon_segs](const int iz, const int c) -> std::uint32_t {
            return static_cast<std::uint32_t>(iz * lon_segs + (c % lon_segs));
        };
        for (int iz = 0; iz < z_segs; ++iz) {
            for (int c = 0; c < lon_segs; ++c) {
                const std::uint32_t a = idx(iz, c);
                const std::uint32_t b = idx(iz, c + 1);
                const std::uint32_t d = idx(iz + 1, c + 1);
                const std::uint32_t e = idx(iz + 1, c);
                mesh.faces.emplace_back(a, b, d);
                mesh.faces.emplace_back(a, d, e);
            }
        }
        return mesh;
    }

    // Builds a synthetic undulating terrain over [0, extent] x [0, extent].
    [[nodiscard]] TriangleMesh make_terrain_mesh(const double extent, const int grid_n) {
        TriangleMesh mesh;
        const std::size_t nv = static_cast<std::size_t>(grid_n) * static_cast<std::size_t>(grid_n);
        const std::size_t nf = 2u * static_cast<std::size_t>(grid_n - 1) * static_cast<std::size_t>(grid_n - 1);
        mesh.vertices.reserve(nv);
        mesh.faces.reserve(nf);

        const double step = extent / static_cast<double>(grid_n - 1);
        for (int iy = 0; iy < grid_n; ++iy) {
            const double y = static_cast<double>(iy) * step;
            for (int ix = 0; ix < grid_n; ++ix) {
                const double x = static_cast<double>(ix) * step;
                const double z =
                    18.0 * std::sin(x * 0.008) * std::cos(y * 0.007) +
                    4.5 * std::sin(x * 0.031 + y * 0.023) +
                    1.2 * std::cos(x * 0.097 - y * 0.083);
                mesh.vertices.emplace_back(
                    static_cast<float>(x),
                    static_cast<float>(y),
                    static_cast<float>(z));
            }
        }

        auto vid = [grid_n](const int ix, const int iy) -> std::uint32_t {
            return static_cast<std::uint32_t>(iy * grid_n + ix);
        };
        for (int iy = 0; iy < grid_n - 1; ++iy) {
            for (int ix = 0; ix < grid_n - 1; ++ix) {
                const std::uint32_t a = vid(ix, iy);
                const std::uint32_t b = vid(ix + 1, iy);
                const std::uint32_t c = vid(ix + 1, iy + 1);
                const std::uint32_t d = vid(ix, iy + 1);
                mesh.faces.emplace_back(a, b, c);
                mesh.faces.emplace_back(a, c, d);
            }
        }
        return mesh;
    }

    void assert_subtree_vertices_in_sphere(
        const HlodTree& tree,
        const int node_idx,
        const glm::dvec3& center,
        const double radius) {
        const HlodNode& node = tree.nodes[static_cast<std::size_t>(node_idx)];
        for (const auto& v : node.mesh.vertices) {
            const double dist = glm::length(glm::dvec3(v) - center);
            EXPECT_LE(dist, radius + 1e-6) << "Node " << node.id << " vertex escaped bounding sphere";
        }
        for (const int child_idx : node.children) {
            assert_subtree_vertices_in_sphere(tree, child_idx, center, radius);
        }
    }

    void collect_subtree_bounds(
        const HlodTree& tree,
        const int node_idx,
        glm::dvec3& min_b,
        glm::dvec3& max_b) {
        const HlodNode& node = tree.nodes[static_cast<std::size_t>(node_idx)];
        for (const auto& v : node.mesh.vertices) {
            min_b = glm::min(min_b, glm::dvec3(v));
            max_b = glm::max(max_b, glm::dvec3(v));
        }
        for (const int child_idx : node.children) {
            collect_subtree_bounds(tree, child_idx, min_b, max_b);
        }
    }

    [[nodiscard]] std::size_t count_interior_plane_vertices(
        const TriangleMesh& mesh,
        const double x_lo,
        const double x_hi,
        const double y_lo,
        const double y_hi,
        const double split_x,
        const double split_y) {
        constexpr double kEps = 1e-3;
        std::size_t count = 0u;
        for (const auto& v : mesh.vertices) {
            const double x = static_cast<double>(v.x);
            const double y = static_cast<double>(v.y);
            const bool on_outer =
                std::abs(x - x_lo) <= kEps || std::abs(x - x_hi) <= kEps ||
                std::abs(y - y_lo) <= kEps || std::abs(y - y_hi) <= kEps;
            if (on_outer) {
                continue;
            }
            if (std::abs(x - split_x) <= kEps || std::abs(y - split_y) <= kEps) {
                ++count;
            }
        }
        return count;
    }

} // namespace

TEST(MeshClipperTest, WatertightPlaneClipAndSharedNormals) {
    // Reject empty input cleanly.
    {
        TriangleMesh empty;
        const auto res = geosun::splat::mesh::clip_mesh_to_grid(empty, 60.0f, 0u);
        EXPECT_FALSE(res.has_value());
    }

    // Dome radius 50 m centered at origin clips cleanly along x=0, y=0 for leaf_size=60 m.
    const TriangleMesh dome = make_dome_mesh(50.0, 64, 32);
    ASSERT_TRUE(dome.normals.empty());
    const double expected_area = compute_mesh_area(dome);
    ASSERT_GT(expected_area, 0.0);

    constexpr float kLeafSize = 60.0f;
    const auto clipped_res = geosun::splat::mesh::clip_mesh_to_grid(dome, kLeafSize, 0u);
    ASSERT_TRUE(clipped_res.has_value()) << clipped_res.error();
    const auto& cells = *clipped_res;
    ASSERT_EQ(cells.size(), 4u);

    std::map<std::pair<std::int32_t, std::int32_t>, const ClippedCell*> grid;
    double sum_area = 0.0;
    for (const auto& cell : cells) {
        EXPECT_EQ(cell.gz, 0);
        EXPECT_EQ(cell.mesh.normals.size(), cell.mesh.vertices.size());
        EXPECT_EQ(cell.boundary_vertex_mask.size(), cell.mesh.vertices.size());
        ASSERT_FALSE(cell.mesh.faces.empty());

        const float x_lo = static_cast<float>(static_cast<double>(cell.gx) * kLeafSize);
        const float x_hi = static_cast<float>(static_cast<double>(cell.gx + 1) * kLeafSize);
        const float y_lo = static_cast<float>(static_cast<double>(cell.gy) * kLeafSize);
        const float y_hi = static_cast<float>(static_cast<double>(cell.gy + 1) * kLeafSize);

        for (std::size_t vi = 0; vi < cell.mesh.vertices.size(); ++vi) {
            const auto& v = cell.mesh.vertices[vi];
            const auto& n = cell.mesh.normals[vi];
            EXPECT_GE(v.x, x_lo);
            EXPECT_LE(v.x, x_hi);
            EXPECT_GE(v.y, y_lo);
            EXPECT_LE(v.y, y_hi);
            EXPECT_NEAR(glm::length(n), 1.0f, 1e-4f);
            if (v.x == x_lo || v.x == x_hi || v.y == y_lo || v.y == y_hi) {
                EXPECT_EQ(cell.boundary_vertex_mask[vi], 1u);
            }
        }
        sum_area += compute_mesh_area(cell.mesh);
        grid[{cell.gx, cell.gy}] = &cell;
    }

    const double rel_area_err = std::abs(sum_area - expected_area) / expected_area;
    EXPECT_LT(rel_area_err, 1e-5) << "sum_area=" << sum_area << " expected=" << expected_area;

    // Verify bit-for-bit position AND normal equality across every shared cut plane.
    auto check_shared_plane = [](
                                  const ClippedCell& a,
                                  const ClippedCell& b,
                                  const int axis,
                                  const float plane_val) {
        std::map<BitVec3Key, BitVec3Key> verts_a;
        std::map<BitVec3Key, BitVec3Key> verts_b;
        for (std::size_t i = 0; i < a.mesh.vertices.size(); ++i) {
            if (a.mesh.vertices[i][axis] == plane_val) {
                EXPECT_EQ(a.boundary_vertex_mask[i], 1u);
                verts_a[make_bit_key(a.mesh.vertices[i])] = make_bit_key(a.mesh.normals[i]);
            }
        }
        for (std::size_t i = 0; i < b.mesh.vertices.size(); ++i) {
            if (b.mesh.vertices[i][axis] == plane_val) {
                EXPECT_EQ(b.boundary_vertex_mask[i], 1u);
                verts_b[make_bit_key(b.mesh.vertices[i])] = make_bit_key(b.mesh.normals[i]);
            }
        }
        ASSERT_GT(verts_a.size(), 8u) << "Expected non-trivial cut vertices on shared plane";
        EXPECT_EQ(verts_a, verts_b) << "Shared cut plane vertices or normals diverged bit-wise";
    };

    ASSERT_TRUE(grid.contains({-1, -1}) && grid.contains({0, -1}) &&
                grid.contains({-1, 0}) && grid.contains({0, 0}));
    check_shared_plane(*grid[{-1, -1}], *grid[{0, -1}], 0, 0.0f);
    check_shared_plane(*grid[{-1, 0}], *grid[{0, 0}], 0, 0.0f);
    check_shared_plane(*grid[{-1, -1}], *grid[{-1, 0}], 1, 0.0f);
    check_shared_plane(*grid[{0, -1}], *grid[{0, 0}], 1, 0.0f);

    // Optional Z-subdivision on a tall vertical column exceeding max_leaf_faces.
    const TriangleMesh tower = make_tall_cylinder(15.0, 15.0, 5.0, 110.0, 32, 64);
    const double tower_area = compute_mesh_area(tower);
    const auto z_res = geosun::splat::mesh::clip_mesh_to_grid(tower, 40.0f, 1500u);
    ASSERT_TRUE(z_res.has_value()) << z_res.error();
    ASSERT_GE(z_res->size(), 2u);
    std::set<std::int32_t> unique_gz;
    double z_sum_area = 0.0;
    for (const auto& cell : *z_res) {
        unique_gz.insert(cell.gz);
        z_sum_area += compute_mesh_area(cell.mesh);
    }
    EXPECT_GE(unique_gz.size(), 2u);
    EXPECT_LT(std::abs(z_sum_area - tower_area) / tower_area, 1e-5);
}

TEST(MeshClipperTest, VerticalColumnZSubdivisionNoTJunctions) {
    // Asymmetric tall cylinder straddling x = 0: center at x = +5, radius = 10 =>
    // gx = 0 overflows max_leaf_faces while gx = -1 stays below max_leaf_faces.
    // Global uniform Z grid must still cut both columns at identical Z planes with
    // bit-exact shared vertices along x = 0 (zero T-junctions).
    const TriangleMesh tower = make_tall_cylinder(5.0, 15.0, 10.0, 110.0, 32, 64);
    const double expected_area = compute_mesh_area(tower);
    constexpr float kLeafSize = 40.0f;
    constexpr std::size_t kMaxLeafFaces = 2200u;

    const auto res = geosun::splat::mesh::clip_mesh_to_grid(tower, kLeafSize, kMaxLeafFaces);
    ASSERT_TRUE(res.has_value()) << res.error();

    std::size_t left_faces = 0u;
    std::size_t right_faces = 0u;
    std::set<std::int32_t> unique_gz_left;
    std::set<std::int32_t> unique_gz_right;
    std::map<BitVec3Key, BitVec3Key> left_x0;
    std::map<BitVec3Key, BitVec3Key> right_x0;
    double sum_area = 0.0;

    for (const auto& cell : *res) {
        sum_area += compute_mesh_area(cell.mesh);
        if (cell.gx == -1) {
            left_faces += cell.mesh.faces.size();
            unique_gz_left.insert(cell.gz);
        } else if (cell.gx == 0) {
            right_faces += cell.mesh.faces.size();
            unique_gz_right.insert(cell.gz);
        }
        for (std::size_t vi = 0; vi < cell.mesh.vertices.size(); ++vi) {
            if (cell.mesh.vertices[vi].x == 0.0f) {
                EXPECT_EQ(cell.boundary_vertex_mask[vi], 1u);
                if (cell.gx == -1) {
                    left_x0[make_bit_key(cell.mesh.vertices[vi])] = make_bit_key(cell.mesh.normals[vi]);
                } else if (cell.gx == 0) {
                    right_x0[make_bit_key(cell.mesh.vertices[vi])] = make_bit_key(cell.mesh.normals[vi]);
                }
            }
        }
    }

    EXPECT_LE(left_faces, kMaxLeafFaces);
    EXPECT_GT(right_faces, kMaxLeafFaces);
    EXPECT_GE(unique_gz_left.size(), 2u);
    EXPECT_GE(unique_gz_right.size(), 2u);
    ASSERT_GT(left_x0.size(), 4u);
    EXPECT_EQ(left_x0, right_x0) << "T-junction or normal drift detected across x = 0 during Z-subdivision";
    EXPECT_LT(std::abs(sum_area - expected_area) / expected_area, 1e-5);
}

TEST(QuadtreeHlodTest, UnlocksInteriorSeamsAndBoundsLargeScene) {
    // 448 x 448 grid => 2 * 447 * 447 = 399,618 faces (~400k) across 1 km x 1 km.
    const TriangleMesh terrain = make_terrain_mesh(1000.0, 448);
    ASSERT_EQ(terrain.faces.size(), 399618u);

    SplatMeshSettings settings;
    settings.tile_size = 60.0f;
    settings.leaf_target_faces = 45000u;
    settings.lod_switch_pixels = 768.0f;

    std::size_t progress_calls = 0u;
    auto progress_cb = [&](const geosun::splat::mesh::MeshProgressEvent& ev) {
        EXPECT_EQ(ev.stage, geosun::splat::mesh::MeshStage::Tiling);
        EXPECT_GE(ev.percent, 0.0f);
        EXPECT_LE(ev.percent, 100.0f);
        ++progress_calls;
    };

    const auto tree_res = geosun::splat::mesh::build_smart3d_quadtree_hlod(
        terrain, settings, progress_cb, {});
    ASSERT_TRUE(tree_res.has_value()) << tree_res.error();
    const HlodTree& tree = *tree_res;

    EXPECT_GT(progress_calls, 0u);
    ASSERT_FALSE(tree.nodes.empty());
    ASSERT_FALSE(tree.macro_roots.empty());
    // (a) Smart3D macro-root count bounded (<= 36; 240 m tiles over 1 km^2 yield <= 25).
    EXPECT_LE(tree.macro_roots.size(), 36u);

    std::map<int, std::size_t> interior_checks_by_level;
    std::map<int, double> summed_ratio_by_level;
    std::map<int, double> welded_ratio_by_level;
    std::size_t multi_child_parents = 0u;

    for (std::size_t ni = 0; ni < tree.nodes.size(); ++ni) {
        const HlodNode& node = tree.nodes[ni];
        EXPECT_FALSE(node.id.empty());
        EXPECT_FALSE(node.mesh.faces.empty());
        EXPECT_TRUE(std::isfinite(node.local_origin.x));
        EXPECT_TRUE(std::isfinite(node.local_origin.y));
        EXPECT_TRUE(std::isfinite(node.local_origin.z));
        EXPECT_TRUE(std::isfinite(node.sphere_center.x));
        EXPECT_TRUE(std::isfinite(node.sphere_center.y));
        EXPECT_TRUE(std::isfinite(node.sphere_center.z));
        EXPECT_TRUE(std::isfinite(node.sphere_radius));
        EXPECT_GT(node.sphere_radius, 0.0);

        // (d) Tight bounding sphere encloses every vertex of the node's entire subtree.
        assert_subtree_vertices_in_sphere(
            tree, static_cast<int>(ni), node.sphere_center, node.sphere_radius);

        if (node.children.empty()) {
            EXPECT_FLOAT_EQ(node.switch_px, 0.0f);
        } else {
            // (e) Non-leaf switch_px finite and positive in [512, 1024].
            EXPECT_TRUE(std::isfinite(node.switch_px));
            EXPECT_GE(node.switch_px, 512.0f);
            EXPECT_LE(node.switch_px, 1024.0f);

            // (c) Zero cloned redundant levels.
            EXPECT_GE(node.children.size(), 2u) << "Single-child pass-through should collapse: " << node.id;
            std::size_t child_faces = 0u;
            for (const int ci : node.children) {
                const HlodNode& child = tree.nodes[static_cast<std::size_t>(ci)];
                child_faces += child.mesh.faces.size();
                EXPECT_FALSE(
                    node.mesh.faces.size() == child.mesh.faces.size() &&
                    node.mesh.vertices == child.mesh.vertices)
                    << "Cloned redundant level detected: " << node.id << " -> " << child.id;
            }
            EXPECT_LT(node.mesh.faces.size(), child_faces)
                << "Parent did not reduce face count relative to children: " << node.id;
            ++multi_child_parents;

            // (b) Measure interior seam vertex reduction per level (including level == 0).
            if (node.children.size() == 4u) {
                glm::dvec3 pmin(1e30);
                glm::dvec3 pmax(-1e30);
                collect_subtree_bounds(tree, static_cast<int>(ni), pmin, pmax);
                const double mid_x = std::round((0.5 * (pmin.x + pmax.x)) / 60.0) * 60.0;
                const double mid_y = std::round((0.5 * (pmin.y + pmax.y)) / 60.0) * 60.0;
                const double bx_lo = std::floor(pmin.x / 60.0) * 60.0;
                const double bx_hi = std::ceil(pmax.x / 60.0) * 60.0;
                const double by_lo = std::floor(pmin.y / 60.0) * 60.0;
                const double by_hi = std::ceil(pmax.y / 60.0) * 60.0;

                std::size_t child_seam_sum = 0u;
                std::set<BitVec3Key> unique_child_seam;
                for (const int ci : node.children) {
                    const HlodNode& child = tree.nodes[static_cast<std::size_t>(ci)];
                    child_seam_sum += count_interior_plane_vertices(
                        child.mesh, bx_lo, bx_hi, by_lo, by_hi, mid_x, mid_y);
                    for (const auto& v : child.mesh.vertices) {
                        const double x = static_cast<double>(v.x);
                        const double y = static_cast<double>(v.y);
                        const bool on_outer =
                            std::abs(x - bx_lo) <= 1e-3 || std::abs(x - bx_hi) <= 1e-3 ||
                            std::abs(y - by_lo) <= 1e-3 || std::abs(y - by_hi) <= 1e-3;
                        if (!on_outer && (std::abs(x - mid_x) <= 1e-3 || std::abs(y - mid_y) <= 1e-3)) {
                            unique_child_seam.insert(make_bit_key(v));
                        }
                    }
                }
                const std::size_t parent_seam_count = count_interior_plane_vertices(
                    node.mesh, bx_lo, bx_hi, by_lo, by_hi, mid_x, mid_y);
                if (unique_child_seam.size() >= 20u) {
                    summed_ratio_by_level[node.level] +=
                        static_cast<double>(parent_seam_count) / static_cast<double>(child_seam_sum);
                    welded_ratio_by_level[node.level] +=
                        static_cast<double>(parent_seam_count) / static_cast<double>(unique_child_seam.size());
                    interior_checks_by_level[node.level] += 1u;
                }
            }
        }
    }

    EXPECT_GT(multi_child_parents, 0u);
    ASSERT_GT(interior_checks_by_level[0], 0u) << "Expected macro-root level 0 interior seam checks";
    ASSERT_GT(interior_checks_by_level[1], 0u) << "Expected quadrant level 1 interior seam checks";
    for (const auto& [lvl, count] : interior_checks_by_level) {
        const double avg_summed = summed_ratio_by_level[lvl] / static_cast<double>(count);
        const double avg_welded = welded_ratio_by_level[lvl] / static_cast<double>(count);
        EXPECT_LT(avg_summed, 0.5)
            << "Level " << lvl << " interior seam vertices did not drop sharply vs sum of children";
        EXPECT_LT(avg_welded, 0.75)
            << "Level " << lvl << " simplification did not collapse unlocked interior seam vertices";
    }

    // Verify bit-exact shared outer-boundary vertex positions across adjacent macro-roots.
    std::map<std::pair<std::int32_t, std::int32_t>, const HlodNode*> root_map;
    for (const int root_idx : tree.macro_roots) {
        const HlodNode& root = tree.nodes[static_cast<std::size_t>(root_idx)];
        root_map[{root.macro_x, root.macro_y}] = &root;
    }
    auto check_macro_seam = [&](const HlodNode& a, const HlodNode& b, const int axis, const float plane_val) {
        std::set<BitVec3Key> verts_a;
        std::set<BitVec3Key> verts_b;
        for (const auto& v : a.mesh.vertices) {
            if (v[axis] == plane_val) {
                verts_a.insert(make_bit_key(v));
            }
        }
        for (const auto& v : b.mesh.vertices) {
            if (v[axis] == plane_val) {
                verts_b.insert(make_bit_key(v));
            }
        }
        ASSERT_GT(verts_a.size(), 4u) << "Missing outer boundary vertices on " << a.id << " / " << b.id;
        EXPECT_EQ(verts_a, verts_b)
            << "Bit-exact outer boundary mismatch between macro-roots " << a.id << " and " << b.id;
    };
    const double macro_size = static_cast<double>(tree.macro_tile_size_m);
    for (const auto& [coord, root] : root_map) {
        const auto [mx, my] = coord;
        if (const auto it_x = root_map.find({mx + 1, my}); it_x != root_map.end()) {
            const float shared_x = static_cast<float>(static_cast<double>(mx + 1) * macro_size);
            check_macro_seam(*root, *it_x->second, 0, shared_x);
        }
        if (const auto it_y = root_map.find({mx, my + 1}); it_y != root_map.end()) {
            const float shared_y = static_cast<float>(static_cast<double>(my + 1) * macro_size);
            check_macro_seam(*root, *it_y->second, 1, shared_y);
        }
    }

    // Small scene fitting inside 1 macro-tile produces exactly 1 macro-root.
    const TriangleMesh small_patch = make_terrain_mesh(40.0, 20);
    const auto small_res = geosun::splat::mesh::build_smart3d_quadtree_hlod(small_patch, settings, {}, {});
    ASSERT_TRUE(small_res.has_value()) << small_res.error();
    EXPECT_EQ(small_res->macro_roots.size(), 1u);

    // Cancellation via stop_token fails cleanly.
    std::stop_source stop_src;
    stop_src.request_stop();
    const auto cancelled = geosun::splat::mesh::build_smart3d_quadtree_hlod(
        small_patch, settings, {}, stop_src.get_token());
    EXPECT_FALSE(cancelled.has_value());
}

TEST(QuadtreeHlodTest, WeldPreservesOpposingNormalsAndDistinctUvs) {
    // Double-sided vertical thin wall at y = 10 spanning x in [-15, 15], z in [0, 10].
    // Opposite sides share exact vertex positions but have opposing normals (+Y vs -Y)
    // and disjoint UV islands ([0, 0.2] vs [0.8, 1.0]).
    TriangleMesh wall;
    constexpr int kNx = 16;
    constexpr int kNz = 10;
    auto add_side = [&](const float ny, const float u_base, const float v_base, const bool flip_winding) {
        const auto base = static_cast<std::uint32_t>(wall.vertices.size());
        for (int iz = 0; iz <= kNz; ++iz) {
            const float z = 10.0f * (static_cast<float>(iz) / static_cast<float>(kNz));
            const float v = v_base + 0.2f * (static_cast<float>(iz) / static_cast<float>(kNz));
            for (int ix = 0; ix <= kNx; ++ix) {
                const float x = -15.0f + 30.0f * (static_cast<float>(ix) / static_cast<float>(kNx));
                const float u = u_base + 0.2f * (static_cast<float>(ix) / static_cast<float>(kNx));
                wall.vertices.emplace_back(x, 10.0f, z);
                wall.normals.emplace_back(0.0f, ny, 0.0f);
                wall.uvs.emplace_back(u, v);
            }
        }
        auto vid = [base](const int ix, const int iz) -> std::uint32_t {
            return base + static_cast<std::uint32_t>(iz * (kNx + 1) + ix);
        };
        for (int iz = 0; iz < kNz; ++iz) {
            for (int ix = 0; ix < kNx; ++ix) {
                const std::uint32_t a = vid(ix, iz);
                const std::uint32_t b = vid(ix + 1, iz);
                const std::uint32_t c = vid(ix + 1, iz + 1);
                const std::uint32_t d = vid(ix, iz + 1);
                if (!flip_winding) {
                    wall.faces.emplace_back(a, b, c);
                    wall.faces.emplace_back(a, c, d);
                } else {
                    wall.faces.emplace_back(a, c, b);
                    wall.faces.emplace_back(a, d, c);
                }
            }
        }
    };
    add_side(1.0f, 0.0f, 0.0f, false);
    add_side(-1.0f, 0.8f, 0.8f, true);

    SplatMeshSettings settings;
    settings.tile_size = 10.0f;
    settings.leaf_target_faces = 45000u;
    settings.lod_switch_pixels = 768.0f;

    const auto tree_res = geosun::splat::mesh::build_smart3d_quadtree_hlod(wall, settings, {}, {});
    ASSERT_TRUE(tree_res.has_value()) << tree_res.error();
    ASSERT_EQ(tree_res->macro_roots.size(), 1u);

    const HlodNode& root = tree_res->nodes[static_cast<std::size_t>(tree_res->macro_roots[0])];
    ASSERT_GE(root.children.size(), 2u);
    ASSERT_EQ(root.mesh.normals.size(), root.mesh.vertices.size());
    ASSERT_EQ(root.mesh.uvs.size(), root.mesh.vertices.size());

    std::size_t pos_y = 0u;
    std::size_t neg_y = 0u;
    std::size_t low_uv = 0u;
    std::size_t high_uv = 0u;
    for (std::size_t i = 0; i < root.mesh.vertices.size(); ++i) {
        const auto& n = root.mesh.normals[i];
        const auto& uv = root.mesh.uvs[i];
        // Neither opposing normal should cancel toward (0, 0, 0) -> (0, 0, 1).
        EXPECT_LT(std::abs(n.z), 0.1f);
        if (n.y > 0.9f) {
            ++pos_y;
        } else if (n.y < -0.9f) {
            ++neg_y;
        }
        // Disjoint UV islands must never average into the middle [0.3, 0.7].
        EXPECT_TRUE((uv.x <= 0.25f && uv.y <= 0.25f) || (uv.x >= 0.75f && uv.y >= 0.75f))
            << "UV seam corrupted by welding: (" << uv.x << ", " << uv.y << ")";
        if (uv.x <= 0.25f) {
            ++low_uv;
        } else {
            ++high_uv;
        }
    }
    EXPECT_GT(pos_y, 8u);
    EXPECT_GT(neg_y, 8u);
    EXPECT_GT(low_uv, 8u);
    EXPECT_GT(high_uv, 8u);
}
