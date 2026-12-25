/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/export/osgb_writer.hpp"
#include "mesh/lod/mesh_clipper.hpp"
#include "mesh/lod/quadtree_hlod.hpp"
#include "mesh/mesh_settings.hpp"
#include "mesh/mesh_types.hpp"
#include "mesh/texture/page_store.hpp"

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"

#include <gtest/gtest.h>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <set>
#include <stop_token>
#include <string>
#include <unordered_map>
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

namespace {

    namespace fs = geosun::splat::core::native_fs;
    using geosun::splat::mesh::OsgbWriteOptions;
    using geosun::splat::mesh::PageStore;

    struct ScopedTempDir {
        std::filesystem::path path;
        explicit ScopedTempDir(const std::u8string& label) {
            const auto base = fs::temp_directory_path();
            const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
            path = base / (std::filesystem::path(label + u8"_" +
                                                 std::u8string(reinterpret_cast<const char8_t*>(
                                                     std::to_string(tick).c_str()))));
            std::error_code ec;
            fs::remove_all(path, ec);
            fs::create_directories(path, ec);
        }
        ~ScopedTempDir() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
        ScopedTempDir(const ScopedTempDir&) = delete;
        ScopedTempDir& operator=(const ScopedTempDir&) = delete;
    };

    [[nodiscard]] std::vector<std::uint8_t> read_file_bytes(const std::filesystem::path& path) {
        std::ifstream in;
        if (!geosun::splat::core::open_file_for_read(path, std::ios::binary, in) || !in) {
            return {};
        }
        return std::vector<std::uint8_t>(
            std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }

    [[nodiscard]] std::string read_file_text(const std::filesystem::path& path) {
        const auto bytes = read_file_bytes(path);
        return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }

    // Builds a grid mesh with `2 * nx * ny` faces offset by `origin`.
    [[nodiscard]] TriangleMesh make_offset_textured_grid(
        const int nx,
        const int ny,
        const double size_xy,
        const glm::dvec3& origin,
        const std::int32_t page_idx) {
        TriangleMesh mesh;
        const std::size_t nv = static_cast<std::size_t>(nx + 1) * static_cast<std::size_t>(ny + 1);
        const std::size_t nf = 2u * static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny);
        mesh.vertices.reserve(nv);
        mesh.normals.reserve(nv);
        mesh.uvs.reserve(nv);
        mesh.faces.reserve(nf);
        mesh.face_page.assign(nf, page_idx);

        for (int iy = 0; iy <= ny; ++iy) {
            const double v = static_cast<double>(iy) / static_cast<double>(ny);
            const double y = origin.y + (v - 0.5) * size_xy;
            for (int ix = 0; ix <= nx; ++ix) {
                const double u = static_cast<double>(ix) / static_cast<double>(nx);
                const double x = origin.x + (u - 0.5) * size_xy;
                const double z = origin.z + 0.5 * std::sin(u * 6.283185307179586);
                mesh.vertices.emplace_back(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z));
                mesh.normals.emplace_back(0.0f, 0.0f, 1.0f);
                mesh.uvs.emplace_back(static_cast<float>(u), static_cast<float>(v));
            }
        }
        auto vid = [nx](const int ix, const int iy) -> std::uint32_t {
            return static_cast<std::uint32_t>(iy * (nx + 1) + ix);
        };
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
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

    [[nodiscard]] std::vector<std::uint8_t> make_test_rgb(const int side, const std::uint8_t r, const std::uint8_t g, const std::uint8_t b) {
        std::vector<std::uint8_t> rgb(static_cast<std::size_t>(side) * static_cast<std::size_t>(side) * 3u);
        for (int y = 0; y < side; ++y) {
            for (int x = 0; x < side; ++x) {
                const std::size_t i = (static_cast<std::size_t>(y) * static_cast<std::size_t>(side) + static_cast<std::size_t>(x)) * 3u;
                const bool chk = ((x / 4) + (y / 4)) % 2 == 0;
                rgb[i + 0u] = chk ? r : static_cast<std::uint8_t>(255u - r);
                rgb[i + 1u] = chk ? g : static_cast<std::uint8_t>(255u - g);
                rgb[i + 2u] = chk ? b : static_cast<std::uint8_t>(255u - b);
            }
        }
        return rgb;
    }

    // Independent OSG v91 binary stream parser matching upstream OpenSceneGraph SOVERSION=91.
    struct ParsedOsgImage {
        std::uint32_t id = 0;
        std::string file_name;
        std::int32_t write_hint = -1;
        std::int32_t decision = -1;
        std::vector<std::uint8_t> jpeg;
    };

    struct ParsedOsgTexture {
        std::uint32_t wrap_s = 0;
        std::uint32_t wrap_t = 0;
        std::uint32_t wrap_r = 0;
        std::uint32_t min_filter = 0;
        std::uint32_t mag_filter = 0;
        float max_anisotropy = 0.0f;
        std::uint32_t image_id = 0;
    };

    struct ParsedOsgGeom {
        std::vector<std::uint32_t> indices;
        std::vector<glm::vec3> vertices;
        std::vector<glm::vec3> normals;
        std::vector<glm::vec2> uvs;
        bool has_stateset = false;
        std::vector<std::pair<std::uint32_t, std::int32_t>> modes;
        std::vector<std::pair<std::uint32_t, std::int32_t>> tex_modes;
        std::uint32_t tex_id = 0;
    };

    struct ParsedOsgPagedLod {
        std::int32_t center_mode = -1;
        glm::dvec3 center{0.0};
        double radius = 0.0;
        std::int32_t range_mode = -1;
        std::vector<std::pair<float, float>> ranges;
        std::string db_path;
        std::uint32_t num_unexpirable = 0;
        std::vector<std::string> file_names;
        std::vector<std::pair<float, float>> priorities;
        std::size_t inline_child_count = 0;
        std::vector<ParsedOsgGeom> inline_geoms;
    };

    struct ParsedOsgScene {
        std::uint32_t header_low = 0;
        std::uint32_t header_high = 0;
        std::uint32_t write_type = 0;
        std::uint32_t version = 0;
        std::uint32_t attributes = 0;
        std::string compressor;
        std::string root_class;
        std::vector<glm::dmat4> matrices;
        std::vector<ParsedOsgPagedLod> paged_lods;
        std::size_t geode_count = 0;
        std::vector<ParsedOsgGeom> all_geoms;
        std::vector<ParsedOsgTexture> textures;
        std::vector<ParsedOsgImage> images;
        std::size_t trailing_bytes = 0;
    };

    class OsgV91TestReader {
    public:
        explicit OsgV91TestReader(std::span<const std::uint8_t> data) : data_(data) {}

        [[nodiscard]] std::size_t remaining() const noexcept { return data_.size() - pos_; }

        template <typename T>
        void read(T& out) {
            ASSERT_LE(sizeof(T), remaining()) << "Truncated OSG v91 stream at offset " << pos_;
            std::memcpy(&out, data_.data() + pos_, sizeof(T));
            pos_ += sizeof(T);
        }

        void read_bytes(std::uint8_t* dst, const std::size_t n) {
            ASSERT_LE(n, remaining()) << "Truncated OSG v91 byte array at offset " << pos_;
            if (n > 0) {
                std::memcpy(dst, data_.data() + pos_, n);
                pos_ += n;
            }
        }

        bool read_bool() {
            std::uint8_t c = 0;
            read(c);
            return c != 0;
        }

        std::string read_string() {
            std::int32_t len = 0;
            read(len);
            EXPECT_GE(len, 0);
            EXPECT_LE(static_cast<std::size_t>(len), remaining());
            std::string s(static_cast<std::size_t>(len), '\0');
            if (len > 0) {
                std::memcpy(s.data(), data_.data() + pos_, static_cast<std::size_t>(len));
                pos_ += static_cast<std::size_t>(len);
            }
            return s;
        }

        void skip_object_fields() {
            (void)read_string(); // Name
            std::int32_t variance = -1;
            read(variance);
            EXPECT_TRUE(variance == 0 || variance == 1 || variance == 2);
            const bool has_udc = read_bool();
            EXPECT_FALSE(has_udc);
        }

        void skip_node_fields(const bool expect_no_stateset = true) {
            EXPECT_FALSE(read_bool()); // InitialBound
            EXPECT_FALSE(read_bool()); // ComputeBoundingSphereCallback
            EXPECT_FALSE(read_bool()); // UpdateCallback
            EXPECT_FALSE(read_bool()); // EventCallback
            EXPECT_FALSE(read_bool()); // CullCallback
            (void)read_bool();         // CullingActive
            std::uint32_t mask = 0;
            read(mask);
            if (expect_no_stateset) {
                EXPECT_FALSE(read_bool()); // StateSet
            }
        }

        std::uint32_t read_image(ParsedOsgScene& scene) {
            std::uint32_t id = 0;
            read(id);
            if (seen_objects_.contains(id)) {
                return id;
            }
            seen_objects_.insert(id);
            ParsedOsgImage img;
            img.id = id;
            img.file_name = read_string();
            read(img.write_hint);
            read(img.decision);
            EXPECT_EQ(img.decision, 1) << "Expected IMAGE_INLINE_FILE (1)";
            std::uint32_t size = 0;
            read(size);
            img.jpeg.resize(size);
            read_bytes(img.jpeg.data(), size);
            skip_object_fields();
            scene.images.push_back(std::move(img));
            return id;
        }

        std::uint32_t read_stateset_texture(ParsedOsgGeom& geom, ParsedOsgScene& scene) {
            const std::string cls = read_string();
            EXPECT_EQ(cls, "osg::StateSet");
            std::uint32_t id = 0;
            read(id);
            if (seen_objects_.contains(id)) {
                return id;
            }
            seen_objects_.insert(id);
            skip_object_fields();
            if (read_bool()) { // ModeList
                std::uint32_t n = 0;
                read(n);
                for (std::uint32_t i = 0; i < n; ++i) {
                    std::uint32_t mode = 0;
                    std::int32_t val = 0;
                    read(mode);
                    read(val);
                    geom.modes.emplace_back(mode, val);
                }
            }
            EXPECT_FALSE(read_bool()); // AttributeList
            if (read_bool()) {         // TextureModeList
                std::uint32_t units = 0;
                read(units);
                for (std::uint32_t u = 0; u < units; ++u) {
                    std::uint32_t n = 0;
                    read(n);
                    for (std::uint32_t i = 0; i < n; ++i) {
                        std::uint32_t mode = 0;
                        std::int32_t val = 0;
                        read(mode);
                        read(val);
                        geom.tex_modes.emplace_back(mode, val);
                    }
                }
            }
            if (read_bool()) { // TextureAttributeList
                std::uint32_t units = 0;
                read(units);
                for (std::uint32_t u = 0; u < units; ++u) {
                    std::uint32_t n = 0;
                    read(n);
                    for (std::uint32_t i = 0; i < n; ++i) {
                        const std::string tcls = read_string();
                        EXPECT_EQ(tcls, "osg::Texture2D");
                        std::uint32_t tid = 0;
                        read(tid);
                        geom.tex_id = tid;
                        if (!seen_objects_.contains(tid)) {
                            seen_objects_.insert(tid);
                            skip_object_fields();
                            EXPECT_FALSE(read_bool()); // StateAttribute UpdateCallback
                            EXPECT_FALSE(read_bool()); // StateAttribute EventCallback
                            ParsedOsgTexture tex;
                            EXPECT_TRUE(read_bool()); // WRAP_S
                            read(tex.wrap_s);
                            EXPECT_TRUE(read_bool()); // WRAP_T
                            read(tex.wrap_t);
                            EXPECT_TRUE(read_bool()); // WRAP_R
                            read(tex.wrap_r);
                            EXPECT_TRUE(read_bool()); // MIN_FILTER
                            read(tex.min_filter);
                            EXPECT_TRUE(read_bool()); // MAG_FILTER
                            read(tex.mag_filter);
                            read(tex.max_anisotropy);
                            (void)read_bool(); // UseHardwareMipMapGeneration
                            (void)read_bool(); // UnRefImageDataAfterApply
                            (void)read_bool(); // ClientStorageHint
                            (void)read_bool(); // ResizeNonPowerOfTwoHint
                            double border[4] = {};
                            for (double& b : border) {
                                read(b);
                            }
                            std::int32_t border_w = 0;
                            read(border_w);
                            std::int32_t if_mode = 0;
                            read(if_mode);
                            EXPECT_FALSE(read_bool()); // InternalFormat
                            EXPECT_FALSE(read_bool()); // SourceFormat
                            EXPECT_FALSE(read_bool()); // SourceType
                            (void)read_bool();         // ShadowComparison
                            std::int32_t cmp_func = 0;
                            read(cmp_func);
                            EXPECT_EQ(cmp_func, 0x0203); // GL_LEQUAL
                            std::int32_t shadow_mode = 0;
                            read(shadow_mode);
                            EXPECT_EQ(shadow_mode, 0x1909); // GL_LUMINANCE
                            float shadow_amb = 0.0f;
                            read(shadow_amb);
                            // Texture2D fields:
                            const bool has_img = read_bool();
                            EXPECT_TRUE(has_img);
                            if (has_img) {
                                tex.image_id = read_image(scene);
                            }
                            std::int32_t tw = 0, th = 0;
                            read(tw);
                            read(th);
                            scene.textures.push_back(tex);
                        }
                        std::int32_t attr_val = 0;
                        read(attr_val);
                        EXPECT_EQ(attr_val, 0x1);
                    }
                }
            }
            EXPECT_FALSE(read_bool()); // UniformList
            std::int32_t render_hint = 0;
            read(render_hint);
            std::int32_t bin_mode = 0;
            read(bin_mode);
            std::int32_t bin_num = 0;
            read(bin_num);
            (void)read_string(); // BinName
            (void)read_bool();   // NestRenderBins
            EXPECT_FALSE(read_bool()); // UpdateCallback
            EXPECT_FALSE(read_bool()); // EventCallback
            return id;
        }

        void read_array_data(
            std::vector<glm::vec3>* out_v3,
            std::vector<glm::vec2>* out_v2) {
            const bool has_array = read_bool();
            if (has_array) {
                std::uint32_t arr_id = 0;
                read(arr_id);
                std::int32_t arr_type = -1;
                read(arr_type);
                std::int32_t count = 0;
                read(count);
                EXPECT_GE(count, 0);
                if (arr_type == 16) { // ID_VEC3_ARRAY
                    if (out_v3 != nullptr) {
                        out_v3->resize(static_cast<std::size_t>(count));
                        read_bytes(
                            reinterpret_cast<std::uint8_t*>(out_v3->data()),
                            static_cast<std::size_t>(count) * sizeof(glm::vec3));
                    } else {
                        pos_ += static_cast<std::size_t>(count) * sizeof(glm::vec3);
                    }
                } else if (arr_type == 15) { // ID_VEC2_ARRAY
                    if (out_v2 != nullptr) {
                        out_v2->resize(static_cast<std::size_t>(count));
                        read_bytes(
                            reinterpret_cast<std::uint8_t*>(out_v2->data()),
                            static_cast<std::size_t>(count) * sizeof(glm::vec2));
                    } else {
                        pos_ += static_cast<std::size_t>(count) * sizeof(glm::vec2);
                    }
                } else {
                    ADD_FAILURE() << "Unexpected array type " << arr_type;
                }
            }
            EXPECT_FALSE(read_bool()); // Indices
            std::int32_t binding = 0;
            read(binding);
            EXPECT_EQ(binding, 4); // BIND_PER_VERTEX
            std::int32_t normalize = 0;
            read(normalize);
            EXPECT_EQ(normalize, 0);
        }

        ParsedOsgGeom read_geometry(ParsedOsgScene& scene) {
            ParsedOsgGeom geom;
            std::uint32_t id = 0;
            read(id);
            seen_objects_.insert(id);
            skip_object_fields();
            // Drawable (v91: NO Node fields!)
            geom.has_stateset = read_bool();
            if (geom.has_stateset) {
                (void)read_stateset_texture(geom, scene);
            }
            EXPECT_FALSE(read_bool()); // InitialBound
            EXPECT_FALSE(read_bool()); // ComputeBoundingBoxCallback
            EXPECT_FALSE(read_bool()); // Shape
            (void)read_bool();         // SupportsDisplayList
            (void)read_bool();         // UseDisplayList
            (void)read_bool();         // UseVertexBufferObjects
            EXPECT_FALSE(read_bool()); // UpdateCallback
            EXPECT_FALSE(read_bool()); // EventCallback
            EXPECT_FALSE(read_bool()); // CullCallback
            EXPECT_FALSE(read_bool()); // DrawCallback

            // Geometry (v91 < 112)
            std::uint32_t prim_count = 0;
            read(prim_count);
            for (std::uint32_t p = 0; p < prim_count; ++p) {
                std::int32_t prim_type = -1;
                std::int32_t prim_mode = -1;
                read(prim_type);
                read(prim_mode);
                EXPECT_EQ(prim_type, 54); // ID_DRAWELEMENTS_UINT
                EXPECT_EQ(prim_mode, 4);  // GL_TRIANGLES
                std::int32_t idx_count = 0;
                read(idx_count);
                EXPECT_GE(idx_count, 0);
                const std::size_t base = geom.indices.size();
                geom.indices.resize(base + static_cast<std::size_t>(idx_count));
                read_bytes(
                    reinterpret_cast<std::uint8_t*>(geom.indices.data() + base),
                    static_cast<std::size_t>(idx_count) * sizeof(std::uint32_t));
            }

            if (read_bool()) { // VertexData
                read_array_data(&geom.vertices, nullptr);
            }
            if (read_bool()) { // NormalData
                read_array_data(&geom.normals, nullptr);
            }
            EXPECT_FALSE(read_bool()); // ColorData
            EXPECT_FALSE(read_bool()); // SecondaryColorData
            EXPECT_FALSE(read_bool()); // FogCoordData
            if (read_bool()) {         // TexCoordData
                std::uint32_t units = 0;
                read(units);
                for (std::uint32_t u = 0; u < units; ++u) {
                    read_array_data(nullptr, u == 0 ? &geom.uvs : nullptr);
                }
            }
            EXPECT_FALSE(read_bool()); // VertexAttribData
            (void)read_bool();         // FastPathHint (1 bool byte in v91)
            return geom;
        }

        void read_object(ParsedOsgScene& scene, ParsedOsgPagedLod* parent_plod = nullptr) {
            const std::string cls = read_string();
            if (scene.root_class.empty()) {
                scene.root_class = cls;
            }
            if (cls == "osg::Group") {
                std::uint32_t id = 0;
                read(id);
                seen_objects_.insert(id);
                skip_object_fields();
                skip_node_fields();
                if (read_bool()) {
                    std::uint32_t n = 0;
                    read(n);
                    for (std::uint32_t i = 0; i < n; ++i) {
                        read_object(scene);
                    }
                }
            } else if (cls == "osg::MatrixTransform") {
                std::uint32_t id = 0;
                read(id);
                seen_objects_.insert(id);
                skip_object_fields();
                skip_node_fields();
                if (read_bool()) { // Group children
                    std::uint32_t n = 0;
                    read(n);
                    std::vector<std::size_t> child_dummy;
                    (void)child_dummy;
                    // ReferenceFrame and Matrix follow Group::Children in inheritance order.
                    // Wait: in OSG, Associates order is Object -> Node -> Group -> Transform -> MatrixTransform,
                    // so Group::Children is serialized BEFORE Transform::ReferenceFrame and MatrixTransform::Matrix!
                    // Re-read carefully using a placeholder count stored before descending.
                    for (std::uint32_t i = 0; i < n; ++i) {
                        read_object(scene);
                    }
                }
                std::int32_t ref_frame = -1;
                read(ref_frame);
                EXPECT_EQ(ref_frame, 0); // RELATIVE_RF
                glm::dmat4 mat(0.0);
                for (int r = 0; r < 4; ++r) {
                    for (int c = 0; c < 4; ++c) {
                        read(mat[r][c]);
                    }
                }
                scene.matrices.push_back(mat);
            } else if (cls == "osg::PagedLOD") {
                std::uint32_t id = 0;
                read(id);
                seen_objects_.insert(id);
                skip_object_fields();
                skip_node_fields();
                ParsedOsgPagedLod plod;
                read(plod.center_mode);
                if (plod.center_mode == 1 || plod.center_mode == 2) {
                    EXPECT_TRUE(read_bool()); // UserCenter
                    read(plod.center.x);
                    read(plod.center.y);
                    read(plod.center.z);
                    read(plod.radius);
                } else {
                    EXPECT_FALSE(read_bool());
                }
                read(plod.range_mode);
                if (read_bool()) { // RangeList
                    std::uint32_t n = 0;
                    read(n);
                    for (std::uint32_t i = 0; i < n; ++i) {
                        float lo = 0.0f, hi = 0.0f;
                        read(lo);
                        read(hi);
                        plod.ranges.emplace_back(lo, hi);
                    }
                }
                // PagedLOD fields (no osg::Group!):
                EXPECT_TRUE(read_bool()); // DatabasePath UserSerializer check always true
                if (read_bool()) {
                    plod.db_path = read_string();
                }
                read(plod.num_unexpirable);
                (void)read_bool(); // DisableExternalChildrenPaging
                if (read_bool()) { // RangeDataList
                    std::uint32_t fn_count = 0;
                    read(fn_count);
                    for (std::uint32_t i = 0; i < fn_count; ++i) {
                        plod.file_names.push_back(read_string());
                    }
                    std::uint32_t pr_count = 0;
                    read(pr_count);
                    for (std::uint32_t i = 0; i < pr_count; ++i) {
                        float off = 0.0f, scl = 0.0f;
                        read(off);
                        read(scl);
                        plod.priorities.emplace_back(off, scl);
                    }
                }
                if (read_bool()) { // Inline Children
                    std::uint32_t n = 0;
                    read(n);
                    plod.inline_child_count = n;
                    for (std::uint32_t i = 0; i < n; ++i) {
                        read_object(scene, &plod);
                    }
                }
                scene.paged_lods.push_back(std::move(plod));
            } else if (cls == "osg::Geode") {
                ++scene.geode_count;
                std::uint32_t id = 0;
                read(id);
                seen_objects_.insert(id);
                skip_object_fields();
                skip_node_fields();
                if (read_bool()) {
                    std::uint32_t n = 0;
                    read(n);
                    for (std::uint32_t i = 0; i < n; ++i) {
                        const std::string dcls = read_string();
                        EXPECT_EQ(dcls, "osg::Geometry");
                        ParsedOsgGeom g = read_geometry(scene);
                        if (parent_plod != nullptr) {
                            parent_plod->inline_geoms.push_back(g);
                        }
                        scene.all_geoms.push_back(std::move(g));
                    }
                }
            } else {
                ADD_FAILURE() << "Unexpected OSG class: " << cls;
            }
        }

    private:
        std::span<const std::uint8_t> data_;
        std::size_t pos_ = 0;
        std::set<std::uint32_t> seen_objects_;
    };

    [[nodiscard]] bool gunzip_bytes(
        const std::uint8_t* src,
        const std::size_t src_len,
        std::vector<std::uint8_t>& out) {
        z_stream strm{};
        if (inflateInit2(&strm, 15 + 32) != Z_OK) {
            return false;
        }
        strm.next_in = const_cast<Bytef*>(src);
        strm.avail_in = static_cast<uInt>(src_len);
        std::uint8_t buf[32768];
        int ret = Z_OK;
        do {
            strm.next_out = buf;
            strm.avail_out = sizeof(buf);
            ret = inflate(&strm, Z_NO_FLUSH);
            if (ret != Z_OK && ret != Z_STREAM_END) {
                inflateEnd(&strm);
                return false;
            }
            const std::size_t have = sizeof(buf) - strm.avail_out;
            out.insert(out.end(), buf, buf + have);
        } while (ret != Z_STREAM_END);
        inflateEnd(&strm);
        return true;
    }

    [[nodiscard]] ParsedOsgScene parse_osgb_v91(const std::filesystem::path& path) {
        ParsedOsgScene scene;
        const auto raw = read_file_bytes(path);
        EXPECT_GT(raw.size(), 24u) << "OSGB too small: " << path;
        if (raw.size() <= 24u) {
            return scene;
        }
        std::size_t off = 0;
        auto rd_u32 = [&]() -> std::uint32_t {
            std::uint32_t v = 0;
            std::memcpy(&v, raw.data() + off, 4);
            off += 4;
            return v;
        };
        scene.header_low = rd_u32();
        scene.header_high = rd_u32();
        scene.write_type = rd_u32();
        scene.version = rd_u32();
        scene.attributes = rd_u32();
        const std::uint32_t comp_len = rd_u32();
        EXPECT_EQ(comp_len, 4u);
        if (off + comp_len <= raw.size()) {
            scene.compressor.assign(reinterpret_cast<const char*>(raw.data() + off), comp_len);
            off += comp_len;
        }
        std::vector<std::uint8_t> inflated;
        EXPECT_TRUE(gunzip_bytes(raw.data() + off, raw.size() - off, inflated))
            << "gzip inflate failed for " << path;
        OsgV91TestReader reader(inflated);
        reader.read_object(scene);
        scene.trailing_bytes = reader.remaining();
        return scene;
    }

    [[nodiscard]] HlodTree make_test_hlod_tree(const glm::dvec3& origin) {
        HlodTree tree;
        tree.leaf_size_m = 50.0f;
        tree.macro_tile_size_m = 100.0f;
        tree.max_depth = 1;

        HlodNode root;
        root.id = "Tile_+000_+000";
        root.level = 0;
        root.macro_x = 0;
        root.macro_y = 0;
        root.local_origin = origin;
        root.sphere_center = origin;
        root.sphere_radius = 40.0;
        root.switch_px = 768.0f;
        // >60k faces (180 * 180 * 2 = 64,800 faces) on a SINGLE texture page (0).
        root.mesh = make_offset_textured_grid(180, 180, 50.0, origin, 0);
        root.children = {1, 2};

        HlodNode leaf0;
        leaf0.id = "Tile_+000_+000_L1_0";
        leaf0.level = 1;
        leaf0.macro_x = 0;
        leaf0.macro_y = 0;
        leaf0.local_origin = origin + glm::dvec3(-12.5, 0.0, 0.0);
        leaf0.sphere_center = leaf0.local_origin;
        leaf0.sphere_radius = 22.0;
        leaf0.switch_px = 0.0f;
        leaf0.mesh = make_offset_textured_grid(8, 8, 25.0, leaf0.local_origin, 0);

        HlodNode leaf1;
        leaf1.id = "Tile_+000_+000_L1_1";
        leaf1.level = 1;
        leaf1.macro_x = 0;
        leaf1.macro_y = 0;
        leaf1.local_origin = origin + glm::dvec3(12.5, 0.0, 0.0);
        leaf1.sphere_center = leaf1.local_origin;
        leaf1.sphere_radius = 22.0;
        leaf1.switch_px = 0.0f;
        leaf1.mesh = make_offset_textured_grid(8, 8, 25.0, leaf1.local_origin, 0);

        tree.nodes.push_back(std::move(root));
        tree.nodes.push_back(std::move(leaf0));
        tree.nodes.push_back(std::move(leaf1));
        tree.macro_roots = {0};
        return tree;
    }

    [[nodiscard]] std::unique_ptr<PageStore> make_test_page_store(const std::filesystem::path& scratch_dir) {
        auto store_res = PageStore::create(scratch_dir, 3u, 256u * 1024u);
        EXPECT_TRUE(store_res.has_value()) << (store_res ? "" : store_res.error());
        if (!store_res) {
            return nullptr;
        }
        auto store = std::move(*store_res);
        const auto rgb0 = make_test_rgb(64, 220, 40, 40);
        const auto rgb1 = make_test_rgb(64, 40, 220, 40);
        const auto rgb2 = make_test_rgb(64, 40, 40, 220);
        EXPECT_TRUE(store->write_rgb_encode_jpeg(0, rgb0.data(), 64, 64, 95).has_value());
        EXPECT_TRUE(store->write_rgb_encode_jpeg(1, rgb1.data(), 64, 64, 95).has_value());
        EXPECT_TRUE(store->write_rgb_encode_jpeg(2, rgb2.data(), 64, 64, 95).has_value());
        return store;
    }

} // namespace

TEST(OsgbWriterTest, BinaryV91RoundTripAndZeroDuplicateJpeg) {
    ScopedTempDir tmp(u8"osgb_v91_\u4e2d\u6587\u6d4b\u8bd5");
    const std::filesystem::path out_dir = tmp.path / geosun::splat::core::utf8_to_path("输出目录");
    const glm::dvec3 kOrigin(15000.0, -12000.0, 300.0);

    const HlodTree tree = make_test_hlod_tree(kOrigin);
    ASSERT_GT(tree.nodes[0].mesh.faces.size(), 60000u);
    auto store = make_test_page_store(tmp.path);
    ASSERT_NE(store, nullptr);

    OsgbWriteOptions opts;
    opts.write_metadata = true;
    const auto res = geosun::splat::mesh::write_osgb_hlod_atomic(out_dir, tree, *store, opts, {}, {});
    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_EQ(*res, out_dir / "Model.osgb");
    ASSERT_TRUE(fs::exists(*res));

    // Verify root Model.osgb.
    const ParsedOsgScene model = parse_osgb_v91(*res);
    EXPECT_EQ(model.header_low, 0x6c910ea1u);
    EXPECT_EQ(model.header_high, 0x1afb4545u);
    EXPECT_EQ(model.write_type, 1u);
    EXPECT_EQ(model.version, 91u);
    EXPECT_EQ(model.attributes, 0u);
    EXPECT_EQ(model.compressor, "zlib");
    EXPECT_EQ(model.root_class, "osg::Group");
    EXPECT_EQ(model.trailing_bytes, 0u);
    ASSERT_EQ(model.paged_lods.size(), 1u);
    EXPECT_EQ(model.paged_lods[0].range_mode, 1); // PIXEL_SIZE_ON_SCREEN
    EXPECT_EQ(model.paged_lods[0].inline_child_count, 0u);
    ASSERT_EQ(model.paged_lods[0].file_names.size(), 1u);
    EXPECT_EQ(model.paged_lods[0].file_names[0], "Data/Tile_+000_+000/Tile_+000_+000.osgb");
    EXPECT_EQ(model.paged_lods[0].file_names[0].find('\\'), std::string::npos);
    ASSERT_EQ(model.paged_lods[0].ranges.size(), 1u);
    EXPECT_FLOAT_EQ(model.paged_lods[0].ranges[0].first, 0.0f);
    EXPECT_FLOAT_EQ(model.paged_lods[0].ranges[0].second, std::numeric_limits<float>::max());

    // Verify non-leaf >60k-face single-page node.
    const auto root_path = out_dir / "Data" / "Tile_+000_+000" / "Tile_+000_+000.osgb";
    ASSERT_TRUE(fs::exists(root_path));
    const ParsedOsgScene root = parse_osgb_v91(root_path);
    EXPECT_EQ(root.header_low, 0x6c910ea1u);
    EXPECT_EQ(root.header_high, 0x1afb4545u);
    EXPECT_EQ(root.write_type, 1u);
    EXPECT_EQ(root.version, 91u);
    EXPECT_EQ(root.attributes, 0u);
    EXPECT_EQ(root.compressor, "zlib");
    EXPECT_EQ(root.trailing_bytes, 0u);

    ASSERT_EQ(root.matrices.size(), 1u);
    EXPECT_DOUBLE_EQ(root.matrices[0][3][0], kOrigin.x);
    EXPECT_DOUBLE_EQ(root.matrices[0][3][1], kOrigin.y);
    EXPECT_DOUBLE_EQ(root.matrices[0][3][2], kOrigin.z);
    EXPECT_DOUBLE_EQ(root.matrices[0][3][3], 1.0);

    ASSERT_EQ(root.paged_lods.size(), 1u);
    const auto& plod = root.paged_lods[0];
    EXPECT_EQ(plod.center_mode, 1); // USER_DEFINED_CENTER
    EXPECT_NEAR(plod.center.x, 0.0, 1e-9);
    EXPECT_NEAR(plod.center.y, 0.0, 1e-9);
    EXPECT_NEAR(plod.center.z, 0.0, 1e-9);
    EXPECT_NEAR(plod.radius, 40.0, 1e-9);
    EXPECT_EQ(plod.range_mode, 1); // PIXEL_SIZE_ON_SCREEN
    EXPECT_EQ(plod.num_unexpirable, 1u);
    EXPECT_EQ(plod.inline_child_count, 1u);
    ASSERT_EQ(plod.ranges.size(), 3u);
    EXPECT_FLOAT_EQ(plod.ranges[0].first, 0.0f);
    EXPECT_FLOAT_EQ(plod.ranges[0].second, 768.0f);
    EXPECT_FLOAT_EQ(plod.ranges[1].first, 768.0f);
    EXPECT_FLOAT_EQ(plod.ranges[1].second, std::numeric_limits<float>::max());
    EXPECT_FLOAT_EQ(plod.ranges[2].first, 768.0f);
    EXPECT_FLOAT_EQ(plod.ranges[2].second, std::numeric_limits<float>::max());
    ASSERT_EQ(plod.file_names.size(), 3u);
    EXPECT_TRUE(plod.file_names[0].empty());
    EXPECT_EQ(plod.file_names[1], "Tile_+000_+000_L1_0.osgb");
    EXPECT_EQ(plod.file_names[2], "Tile_+000_+000_L1_1.osgb");
    EXPECT_EQ(plod.file_names[1].find('\\'), std::string::npos);

    // Exactly ONE geometry and ONE embedded JPEG for the 64,800-face single-page node.
    ASSERT_EQ(root.all_geoms.size(), 1u);
    ASSERT_EQ(root.images.size(), 1u);
    ASSERT_EQ(root.textures.size(), 1u);
    EXPECT_EQ(root.images[0].write_hint, 1); // STORE_INLINE
    ASSERT_GE(root.images[0].jpeg.size(), 4u);
    EXPECT_EQ(root.images[0].jpeg[0], 0xFFu);
    EXPECT_EQ(root.images[0].jpeg[1], 0xD8u);
    EXPECT_EQ(root.images[0].jpeg[root.images[0].jpeg.size() - 2u], 0xFFu);
    EXPECT_EQ(root.images[0].jpeg[root.images[0].jpeg.size() - 1u], 0xD9u);

    EXPECT_EQ(root.textures[0].wrap_s, 0x812Fu);     // GL_CLAMP_TO_EDGE
    EXPECT_EQ(root.textures[0].wrap_t, 0x812Fu);     // GL_CLAMP_TO_EDGE
    EXPECT_EQ(root.textures[0].wrap_r, 0x812Fu);     // GL_CLAMP_TO_EDGE
    EXPECT_EQ(root.textures[0].min_filter, 0x2703u); // GL_LINEAR_MIPMAP_LINEAR
    EXPECT_EQ(root.textures[0].mag_filter, 0x2601u); // GL_LINEAR
    EXPECT_FLOAT_EQ(root.textures[0].max_anisotropy, 4.0f);

    const auto& g0 = root.all_geoms[0];
    EXPECT_EQ(g0.indices.size(), tree.nodes[0].mesh.faces.size() * 3u);
    for (const std::uint32_t idx : g0.indices) {
        EXPECT_LT(idx, g0.vertices.size());
    }
    ASSERT_EQ(g0.uvs.size(), g0.vertices.size());
    EXPECT_NEAR(g0.uvs[0].x, 0.0f, 1e-6f);
    EXPECT_NEAR(g0.uvs[0].y, 1.0f, 1e-6f); // V-flipped from 0.0 -> 1.0
    EXPECT_NEAR(g0.uvs.back().x, 1.0f, 1e-6f);
    EXPECT_NEAR(g0.uvs.back().y, 0.0f, 1e-6f); // V-flipped from 1.0 -> 0.0
    // Local vertices are centered near 0, not at (15000, -12000, 300).
    for (const auto& v : g0.vertices) {
        EXPECT_LT(std::abs(v.x), 30.0f);
        EXPECT_LT(std::abs(v.y), 30.0f);
        EXPECT_LT(std::abs(v.z), 5.0f);
    }

    // Verify leaf node omits PagedLOD wrapper and emits Group -> MatrixTransform -> Geode.
    const auto leaf_path = out_dir / "Data" / "Tile_+000_+000" / "Tile_+000_+000_L1_0.osgb";
    ASSERT_TRUE(fs::exists(leaf_path));
    const ParsedOsgScene leaf = parse_osgb_v91(leaf_path);
    EXPECT_EQ(leaf.version, 91u);
    EXPECT_EQ(leaf.attributes, 0u);
    EXPECT_EQ(leaf.trailing_bytes, 0u);
    EXPECT_TRUE(leaf.paged_lods.empty()) << "Leaf node must omit degenerate PagedLOD wrapper";
    EXPECT_EQ(leaf.geode_count, 1u);
    ASSERT_EQ(leaf.matrices.size(), 1u);
    EXPECT_DOUBLE_EQ(leaf.matrices[0][3][0], kOrigin.x - 12.5);
    EXPECT_DOUBLE_EQ(leaf.matrices[0][3][1], kOrigin.y);
    EXPECT_DOUBLE_EQ(leaf.matrices[0][3][2], kOrigin.z);
    ASSERT_EQ(leaf.images.size(), 1u);
}

TEST(OsgbWriterTest, MetadataXmlModes) {
    ScopedTempDir tmp(u8"osgb_meta");
    const glm::dvec3 kOrigin(15000.0, -12000.0, 300.0);
    const HlodTree tree = make_test_hlod_tree(kOrigin);
    auto store = make_test_page_store(tmp.path);
    ASSERT_NE(store, nullptr);

    // 1. Default ENU metadata.xml.
    const auto dir_default = tmp.path / "default";
    OsgbWriteOptions default_opts;
    ASSERT_TRUE(geosun::splat::mesh::write_osgb_hlod_atomic(dir_default, tree, *store, default_opts, {}, {}).has_value());
    const std::string xml_default = read_file_text(dir_default / "metadata.xml");
    EXPECT_NE(xml_default.find("<SRS>ENU:0,0</SRS>"), std::string::npos);
    EXPECT_NE(xml_default.find("<SRSOrigin>0,0,0</SRSOrigin>"), std::string::npos);

    // 2. Custom SRS & SRSOrigin (metadata-only: MatrixTransform & vertices unchanged!).
    const auto dir_custom = tmp.path / "custom";
    OsgbWriteOptions custom_opts;
    custom_opts.srs = "EPSG:4547";
    custom_opts.srs_origin = glm::dvec3(500123.5, 3456789.25, 42.125);
    custom_opts.write_metadata = true;
    ASSERT_TRUE(geosun::splat::mesh::write_osgb_hlod_atomic(dir_custom, tree, *store, custom_opts, {}, {}).has_value());
    const std::string xml_custom = read_file_text(dir_custom / "metadata.xml");
    EXPECT_NE(xml_custom.find("<SRS>EPSG:4547</SRS>"), std::string::npos);
    EXPECT_NE(xml_custom.find("<SRSOrigin>500123.5,3456789.25,42.125</SRSOrigin>"), std::string::npos);

    const ParsedOsgScene root_default = parse_osgb_v91(dir_default / "Data" / "Tile_+000_+000" / "Tile_+000_+000.osgb");
    const ParsedOsgScene root_custom = parse_osgb_v91(dir_custom / "Data" / "Tile_+000_+000" / "Tile_+000_+000.osgb");
    ASSERT_EQ(root_default.matrices.size(), 1u);
    ASSERT_EQ(root_custom.matrices.size(), 1u);
    EXPECT_DOUBLE_EQ(root_custom.matrices[0][3][0], root_default.matrices[0][3][0]);
    EXPECT_DOUBLE_EQ(root_custom.matrices[0][3][1], root_default.matrices[0][3][1]);
    EXPECT_DOUBLE_EQ(root_custom.matrices[0][3][2], root_default.matrices[0][3][2]);
    EXPECT_EQ(root_custom.all_geoms[0].vertices, root_default.all_geoms[0].vertices);

    // 3. write_metadata = false omits metadata.xml.
    const auto dir_nometa = tmp.path / "nometa";
    OsgbWriteOptions nometa_opts;
    nometa_opts.write_metadata = false;
    ASSERT_TRUE(geosun::splat::mesh::write_osgb_hlod_atomic(dir_nometa, tree, *store, nometa_opts, {}, {}).has_value());
    EXPECT_FALSE(fs::exists(dir_nometa / "metadata.xml"));

    // 4. Re-exporting with write_metadata = false cleanly removes pre-existing metadata.xml
    //    and leaves zero .osgb.* staging/backup residue.
    ASSERT_TRUE(fs::exists(dir_custom / "metadata.xml"));
    ASSERT_TRUE(geosun::splat::mesh::write_osgb_hlod_atomic(dir_custom, tree, *store, nometa_opts, {}, {}).has_value());
    EXPECT_FALSE(fs::exists(dir_custom / "metadata.xml"));
    EXPECT_FALSE(fs::exists(dir_custom / ".osgb.pending"));
    EXPECT_FALSE(fs::exists(dir_custom / ".osgb.old_data"));
    EXPECT_FALSE(fs::exists(dir_custom / ".osgb.old_model"));
    EXPECT_FALSE(fs::exists(dir_custom / ".osgb.old_meta"));
    EXPECT_TRUE(fs::exists(dir_custom / "Model.osgb"));
    EXPECT_TRUE(fs::exists(dir_custom / "Data" / "Tile_+000_+000" / "Tile_+000_+000.osgb"));
}

TEST(OsgbWriterTest, PayloadAtomicSwapPreservesLogsAndCleansStaleTiles) {
    ScopedTempDir tmp(u8"osgb_atomic");
    const auto out_dir = tmp.path / "out";
    fs::create_directories(out_dir / "logs");
    fs::create_directories(out_dir / "Data" / "Tile_+099_+099");

    // Hold logs/run.log open with a live ofstream handle throughout the atomic publish!
    std::ofstream log_stream;
    ASSERT_TRUE(geosun::splat::core::open_file_for_write(
        out_dir / "logs" / "run.log", std::ios::binary | std::ios::trunc, log_stream));
    log_stream << "before publish\n";
    log_stream.flush();

    {
        std::ofstream ply;
        ASSERT_TRUE(geosun::splat::core::open_file_for_write(
            out_dir / "model.ply", std::ios::binary | std::ios::trunc, ply));
        ply << "ply-sentinel-content";
    }
    {
        std::ofstream stale;
        ASSERT_TRUE(geosun::splat::core::open_file_for_write(
            out_dir / "Data" / "Tile_+099_+099" / "stale.osgb", std::ios::binary | std::ios::trunc, stale));
        stale << "stale";
    }

    const HlodTree tree = make_test_hlod_tree(glm::dvec3(0.0));
    auto store = make_test_page_store(tmp.path);
    ASSERT_NE(store, nullptr);

    const auto res = geosun::splat::mesh::write_osgb_hlod_atomic(out_dir, tree, *store, {}, {}, {});
    ASSERT_TRUE(res.has_value()) << res.error();

    log_stream << "after publish\n";
    log_stream.close();

    EXPECT_TRUE(fs::exists(out_dir / "Model.osgb"));
    EXPECT_TRUE(fs::exists(out_dir / "Data" / "Tile_+000_+000" / "Tile_+000_+000.osgb"));
    EXPECT_FALSE(fs::exists(out_dir / "Data" / "Tile_+099_+099"));
    EXPECT_FALSE(fs::exists(out_dir / ".osgb.pending"));
    EXPECT_FALSE(fs::exists(out_dir / ".osgb.old_data"));
    EXPECT_FALSE(fs::exists(out_dir / ".osgb.old_model"));
    EXPECT_FALSE(fs::exists(out_dir / ".osgb.old_meta"));
    EXPECT_EQ(read_file_text(out_dir / "model.ply"), "ply-sentinel-content");
    EXPECT_EQ(read_file_text(out_dir / "logs" / "run.log"), "before publish\nafter publish\n");
}

TEST(OsgbWriterTest, WriteMetadataFalseRemovesPreexistingAndStalePendingFails) {
    ScopedTempDir tmp(u8"osgb_rollback_guards");
    const auto out_dir = tmp.path / "out";
    const HlodTree tree = make_test_hlod_tree(glm::dvec3(0.0));
    auto store = make_test_page_store(tmp.path);
    ASSERT_NE(store, nullptr);

    // 1. Seed output with metadata.xml, then re-export with write_metadata = false.
    OsgbWriteOptions with_meta;
    with_meta.write_metadata = true;
    ASSERT_TRUE(geosun::splat::mesh::write_osgb_hlod_atomic(out_dir, tree, *store, with_meta, {}, {}).has_value());
    ASSERT_TRUE(fs::exists(out_dir / "metadata.xml"));

    OsgbWriteOptions no_meta;
    no_meta.write_metadata = false;
    const auto res_nometa = geosun::splat::mesh::write_osgb_hlod_atomic(out_dir, tree, *store, no_meta, {}, {});
    ASSERT_TRUE(res_nometa.has_value()) << res_nometa.error();
    EXPECT_FALSE(fs::exists(out_dir / "metadata.xml"));
    EXPECT_FALSE(fs::exists(out_dir / ".osgb.pending"));
    EXPECT_FALSE(fs::exists(out_dir / ".osgb.old_data"));
    EXPECT_FALSE(fs::exists(out_dir / ".osgb.old_model"));
    EXPECT_FALSE(fs::exists(out_dir / ".osgb.old_meta"));

    // 2. Locked stale file inside .osgb.pending/Data fails explicitly instead of silently publishing stale bytes.
    const auto stale_pending = out_dir / ".osgb.pending" / "Data" / "Tile_+088_+088";
    fs::create_directories(stale_pending);
    const auto locked_path = stale_pending / "locked.osgb";
    std::ofstream lock_stream;
    ASSERT_TRUE(geosun::splat::core::open_file_for_write(
        locked_path, std::ios::binary | std::ios::trunc, lock_stream));
    lock_stream << "locked";
    lock_stream.flush();

    const auto res_locked = geosun::splat::mesh::write_osgb_hlod_atomic(out_dir, tree, *store, with_meta, {}, {});
#ifdef _WIN32
    EXPECT_FALSE(res_locked.has_value());
    EXPECT_FALSE(fs::exists(out_dir / "Data" / "Tile_+088_+088"));
#else
    (void)res_locked;
#endif
    lock_stream.close();
}

TEST(OsgbWriterTest, EmptyTreeFailsExplicitly) {
    ScopedTempDir tmp(u8"osgb_empty");
    const auto out_dir = tmp.path / "must_not_exist";
    HlodTree empty_tree;
    auto store = make_test_page_store(tmp.path);
    ASSERT_NE(store, nullptr);

    const auto res = geosun::splat::mesh::write_osgb_hlod_atomic(out_dir, empty_tree, *store, {}, {}, {});
    EXPECT_FALSE(res.has_value());
    EXPECT_FALSE(fs::exists(out_dir));
}

TEST(QuadtreeHlodTest, OversizedDenseLeafSubdividesInXY) {
    // Build a dense flat indoor-floor patch (220x220 = 95,922 faces, z in [-0.02, 0.02]) inside
    // a single 10m leaf tile so Z-subdivision cannot split it and recursive XY quadrant subdivision
    // splits it into 4 balanced ~24k-face children while keeping the outer boundary locked.
    TriangleMesh dense = make_terrain_mesh(10.0, 220);
    for (auto& v : dense.vertices) {
        v.z *= 1e-3f;
    }
    ASSERT_GT(dense.faces.size(), 90000u);

    SplatMeshSettings settings;
    settings.tile_size = 10.0f;
    settings.leaf_target_faces = 45000u;
    settings.lod_switch_pixels = 768.0f;

    const auto tree_res = geosun::splat::mesh::build_smart3d_quadtree_hlod(dense, settings, {}, {});
    ASSERT_TRUE(tree_res.has_value()) << tree_res.error();
    ASSERT_EQ(tree_res->macro_roots.size(), 1u);

    const HlodNode& root = tree_res->nodes[static_cast<std::size_t>(tree_res->macro_roots[0])];
    EXPECT_EQ(root.children.size(), 4u) << "Oversized 10m leaf should split into 4 XY sub-quadrants";
    EXPECT_LT(root.mesh.faces.size(), dense.faces.size());

    std::size_t max_leaf_faces = 0u;
    for (const auto& node : tree_res->nodes) {
        if (node.children.empty()) {
            max_leaf_faces = std::max(max_leaf_faces, node.mesh.faces.size());
        }
    }
    EXPECT_LE(max_leaf_faces, 30000u) << "Subdivided leaves should each be ~1/4 of original dense cell";
}
