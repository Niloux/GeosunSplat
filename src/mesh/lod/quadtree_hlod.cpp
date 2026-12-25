/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/lod/quadtree_hlod.hpp"

#include "mesh/geometry/mesh_simplify.hpp"
#include "mesh/lod/mesh_clipper.hpp"

#include <meshoptimizer.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

namespace geosun::splat::mesh {

    namespace {

        constexpr float kSimplifyTargetError = 0.03f;
        constexpr float kMinAutoLeafSizeM = 5.0f;
        constexpr float kMaxAutoLeafSizeM = 60.0f;
        constexpr float kMacroTargetMinM = 180.0f;
        constexpr float kMacroTargetMaxM = 360.0f;
        constexpr int kMaxMacroHeight = 4;

        [[nodiscard]] float canonical_zero(const float v) noexcept {
            return v == 0.0f ? 0.0f : v;
        }

        [[nodiscard]] std::uint32_t float_bits(const float v) noexcept {
            return std::bit_cast<std::uint32_t>(canonical_zero(v));
        }

        struct PosBitKey {
            std::uint32_t x = 0;
            std::uint32_t y = 0;
            std::uint32_t z = 0;
            bool operator==(const PosBitKey&) const = default;
        };

        struct PosBitKeyHash {
            std::size_t operator()(const PosBitKey& k) const noexcept {
                std::uint64_t h = (static_cast<std::uint64_t>(k.x) << 32u) | k.y;
                h ^= static_cast<std::uint64_t>(k.z) * 0x9E3779B97F4A7C15ULL + (h << 6u) + (h >> 2u);
                return static_cast<std::size_t>(h);
            }
        };

        [[nodiscard]] std::string format_macro_id(const std::int32_t mx, const std::int32_t my) {
            char buf[64];
            std::snprintf(
                buf,
                sizeof(buf),
                "Tile_%c%03d_%c%03d",
                mx >= 0 ? '+' : '-',
                static_cast<int>(mx >= 0 ? mx : -static_cast<std::int64_t>(mx)),
                my >= 0 ? '+' : '-',
                static_cast<int>(my >= 0 ? my : -static_cast<std::int64_t>(my)));
            return std::string(buf);
        }

        [[nodiscard]] float resolve_leaf_size_m(
            const TriangleMesh& mesh,
            const SplatMeshSettings& settings) {
            if (settings.tile_size > 0.0f) {
                return settings.tile_size;
            }
            glm::dvec3 bmin(std::numeric_limits<double>::infinity());
            glm::dvec3 bmax(-std::numeric_limits<double>::infinity());
            for (const auto& v : mesh.vertices) {
                const glm::dvec3 p(v);
                bmin = glm::min(bmin, p);
                bmax = glm::max(bmax, p);
            }
            const double span_x = std::max(bmax.x - bmin.x, 1.0);
            const double span_y = std::max(bmax.y - bmin.y, 1.0);
            const double area = span_x * span_y;
            const double face_density = static_cast<double>(mesh.faces.size()) / area;
            const double target_area = static_cast<double>(settings.leaf_target_faces) / std::max(face_density, 1e-6);
            const float raw = static_cast<float>(std::sqrt(target_area));
            return std::clamp(raw, kMinAutoLeafSizeM, kMaxAutoLeafSizeM);
        }

        [[nodiscard]] int resolve_macro_span_cells(const float leaf_size_m) noexcept {
            int span = 1;
            int height = 1;
            while (height < kMaxMacroHeight &&
                   static_cast<float>(span) * leaf_size_m < kMacroTargetMinM &&
                   static_cast<float>(span * 2) * leaf_size_m <= kMacroTargetMaxM) {
                span *= 2;
                ++height;
            }
            return span;
        }

        [[nodiscard]] glm::dvec3 compute_aabb_center(const TriangleMesh& mesh) noexcept {
            if (mesh.vertices.empty()) {
                return glm::dvec3(0.0);
            }
            glm::dvec3 bmin(std::numeric_limits<double>::infinity());
            glm::dvec3 bmax(-std::numeric_limits<double>::infinity());
            for (const auto& v : mesh.vertices) {
                const glm::dvec3 p(v);
                bmin = glm::min(bmin, p);
                bmax = glm::max(bmax, p);
            }
            return 0.5 * (bmin + bmax);
        }

        // Welds child meshes by bit-exact float32 world position ONLY when normals are compatible
        // (dot >= 0) and UVs match within 1e-6, preserving opposing normals on double-sided thin
        // walls and keeping distinct UV atlas seams separated.
        [[nodiscard]] TriangleMesh weld_child_meshes(
            const std::vector<HlodNode>& nodes,
            const std::vector<int>& child_indices) {
            constexpr double kUvMatchTol = 1e-6;
            constexpr std::uint32_t kNoNext = std::numeric_limits<std::uint32_t>::max();

            std::size_t total_v = 0u;
            std::size_t total_f = 0u;
            bool all_normals = true;
            bool all_colors = true;
            bool all_uvs = true;
            for (const int ci : child_indices) {
                const TriangleMesh& cm = nodes[static_cast<std::size_t>(ci)].mesh;
                total_v += cm.vertices.size();
                total_f += cm.faces.size();
                all_normals = all_normals && (cm.normals.size() == cm.vertices.size());
                all_colors = all_colors && (cm.colors.size() == cm.vertices.size());
                all_uvs = all_uvs && (cm.uvs.size() == cm.vertices.size());
            }

            TriangleMesh merged;
            merged.vertices.reserve(total_v);
            merged.faces.reserve(total_f);
            std::vector<glm::dvec3> normal_accum;
            std::vector<glm::dvec3> color_accum;
            std::vector<std::uint32_t> color_count;
            std::vector<glm::dvec2> uv_accum;
            std::vector<std::uint32_t> uv_count;
            if (all_normals) {
                normal_accum.reserve(total_v);
            }
            if (all_colors) {
                color_accum.reserve(total_v);
                color_count.reserve(total_v);
            }
            if (all_uvs) {
                uv_accum.reserve(total_v);
                uv_count.reserve(total_v);
            }

            std::unordered_map<PosBitKey, std::uint32_t, PosBitKeyHash> weld_head;
            weld_head.reserve(total_v);
            std::vector<std::uint32_t> next_coincident;
            next_coincident.reserve(total_v);

            std::vector<std::uint32_t> local_remap;
            for (const int ci : child_indices) {
                const TriangleMesh& cm = nodes[static_cast<std::size_t>(ci)].mesh;
                local_remap.resize(cm.vertices.size());
                for (std::size_t vi = 0; vi < cm.vertices.size(); ++vi) {
                    const glm::vec3 pos(
                        canonical_zero(cm.vertices[vi].x),
                        canonical_zero(cm.vertices[vi].y),
                        canonical_zero(cm.vertices[vi].z));
                    const PosBitKey key{float_bits(pos.x), float_bits(pos.y), float_bits(pos.z)};
                    const glm::dvec3 n_in = all_normals ? glm::dvec3(cm.normals[vi]) : glm::dvec3(0.0);
                    const double n_in_len = all_normals ? glm::length(n_in) : 0.0;
                    const glm::dvec2 uv_in = all_uvs ? glm::dvec2(cm.uvs[vi]) : glm::dvec2(0.0);

                    auto head_it = weld_head.find(key);
                    std::uint32_t matched = kNoNext;
                    if (head_it != weld_head.end()) {
                        for (std::uint32_t cand = head_it->second; cand != kNoNext; cand = next_coincident[cand]) {
                            if (all_normals) {
                                const double n_cand_len = glm::length(normal_accum[cand]);
                                if (n_cand_len > 1e-12 && n_in_len > 1e-12 &&
                                    glm::dot(normal_accum[cand] / n_cand_len, n_in / n_in_len) < 0.0) {
                                    continue;
                                }
                            }
                            if (all_uvs) {
                                const glm::dvec2 cand_uv = uv_accum[cand] / static_cast<double>(uv_count[cand]);
                                if (std::abs(uv_in.x - cand_uv.x) > kUvMatchTol ||
                                    std::abs(uv_in.y - cand_uv.y) > kUvMatchTol) {
                                    continue;
                                }
                            }
                            matched = cand;
                            break;
                        }
                    }

                    if (matched == kNoNext) {
                        const auto dst = static_cast<std::uint32_t>(merged.vertices.size());
                        merged.vertices.push_back(pos);
                        if (all_normals) {
                            normal_accum.push_back(n_in);
                        }
                        if (all_colors) {
                            color_accum.emplace_back(cm.colors[vi]);
                            color_count.push_back(1u);
                        }
                        if (all_uvs) {
                            uv_accum.push_back(uv_in);
                            uv_count.push_back(1u);
                        }
                        if (head_it == weld_head.end()) {
                            next_coincident.push_back(kNoNext);
                            weld_head.emplace(key, dst);
                        } else {
                            next_coincident.push_back(head_it->second);
                            head_it->second = dst;
                        }
                        local_remap[vi] = dst;
                    } else {
                        if (all_normals) {
                            normal_accum[matched] += n_in;
                        }
                        if (all_colors) {
                            color_accum[matched] += glm::dvec3(cm.colors[vi]);
                            color_count[matched] += 1u;
                        }
                        if (all_uvs) {
                            uv_accum[matched] += uv_in;
                            uv_count[matched] += 1u;
                        }
                        local_remap[vi] = matched;
                    }
                }
                for (const auto& f : cm.faces) {
                    const std::uint32_t a = local_remap[f.x];
                    const std::uint32_t b = local_remap[f.y];
                    const std::uint32_t c = local_remap[f.z];
                    if (a == b || b == c || c == a) {
                        continue;
                    }
                    merged.faces.emplace_back(a, b, c);
                }
            }

            if (all_normals) {
                merged.normals.resize(merged.vertices.size());
                for (std::size_t i = 0; i < merged.vertices.size(); ++i) {
                    const double len = glm::length(normal_accum[i]);
                    merged.normals[i] = (len > 1e-12 && std::isfinite(len))
                                            ? glm::vec3(normal_accum[i] / len)
                                            : glm::vec3(0.0f, 0.0f, 1.0f);
                }
            }
            if (all_colors) {
                merged.colors.resize(merged.vertices.size());
                for (std::size_t i = 0; i < merged.vertices.size(); ++i) {
                    const glm::dvec3 avg = color_accum[i] / static_cast<double>(color_count[i]);
                    merged.colors[i] = glm::u8vec3(
                        static_cast<std::uint8_t>(std::clamp(std::lround(avg.x), 0L, 255L)),
                        static_cast<std::uint8_t>(std::clamp(std::lround(avg.y), 0L, 255L)),
                        static_cast<std::uint8_t>(std::clamp(std::lround(avg.z), 0L, 255L)));
                }
            }
            if (all_uvs) {
                merged.uvs.resize(merged.vertices.size());
                for (std::size_t i = 0; i < merged.vertices.size(); ++i) {
                    merged.uvs[i] = glm::vec2(uv_accum[i] / static_cast<double>(uv_count[i]));
                }
            }
            return merged;
        }

        // Locks ONLY vertices lying on the parent's outer XY cut planes so interior child-to-child
        // seams are free to collapse during simplification.
        [[nodiscard]] std::vector<std::uint8_t> build_outer_boundary_locks(
            const TriangleMesh& mesh,
            const double x_lo,
            const double x_hi,
            const double y_lo,
            const double y_hi) {
            const float x_lo_f = canonical_zero(static_cast<float>(x_lo));
            const float x_hi_f = canonical_zero(static_cast<float>(x_hi));
            const float y_lo_f = canonical_zero(static_cast<float>(y_lo));
            const float y_hi_f = canonical_zero(static_cast<float>(y_hi));
            std::vector<std::uint8_t> locks(mesh.vertices.size(), 0u);
            for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
                const auto& v = mesh.vertices[i];
                if (v.x == x_lo_f || v.x == x_hi_f || v.y == y_lo_f || v.y == y_hi_f) {
                    locks[i] = static_cast<std::uint8_t>(meshopt_SimplifyVertex_Lock);
                }
            }
            return locks;
        }

        // Traverses every vertex in the subtree rooted at `node_idx`.
        template <typename Fn>
        void visit_subtree_vertices(
            const std::vector<HlodNode>& nodes,
            const int node_idx,
            Fn&& fn) {
            const HlodNode& node = nodes[static_cast<std::size_t>(node_idx)];
            for (const auto& v : node.mesh.vertices) {
                fn(glm::dvec3(v));
            }
            for (const int child_idx : node.children) {
                visit_subtree_vertices(nodes, child_idx, fn);
            }
        }

        // Computes a tight double-precision bounding sphere (EPOS-14 / Ritter + iterative
        // expansion) strictly enclosing every vertex in `node_idx`'s entire subtree.
        void compute_tight_subtree_sphere(
            const std::vector<HlodNode>& nodes,
            const int node_idx,
            glm::dvec3& out_center,
            double& out_radius) {
            // 13 symmetric directions (3 axes + 4 body diagonals + 6 face diagonals) for a tighter
            // initial diameter than axis-only Ritter.
            const std::array<glm::dvec3, 13> dirs = {
                glm::dvec3(1.0, 0.0, 0.0),
                glm::dvec3(0.0, 1.0, 0.0),
                glm::dvec3(0.0, 0.0, 1.0),
                glm::dvec3(1.0, 1.0, 1.0),
                glm::dvec3(1.0, 1.0, -1.0),
                glm::dvec3(1.0, -1.0, 1.0),
                glm::dvec3(1.0, -1.0, -1.0),
                glm::dvec3(1.0, 1.0, 0.0),
                glm::dvec3(1.0, -1.0, 0.0),
                glm::dvec3(1.0, 0.0, 1.0),
                glm::dvec3(1.0, 0.0, -1.0),
                glm::dvec3(0.0, 1.0, 1.0),
                glm::dvec3(0.0, 1.0, -1.0),
            };
            std::array<double, 13> min_proj;
            std::array<double, 13> max_proj;
            min_proj.fill(std::numeric_limits<double>::infinity());
            max_proj.fill(-std::numeric_limits<double>::infinity());
            std::array<glm::dvec3, 13> min_pt{};
            std::array<glm::dvec3, 13> max_pt{};
            bool any = false;

            visit_subtree_vertices(nodes, node_idx, [&](const glm::dvec3& p) {
                any = true;
                for (std::size_t d = 0; d < dirs.size(); ++d) {
                    const double proj = glm::dot(p, dirs[d]);
                    if (proj < min_proj[d]) {
                        min_proj[d] = proj;
                        min_pt[d] = p;
                    }
                    if (proj > max_proj[d]) {
                        max_proj[d] = proj;
                        max_pt[d] = p;
                    }
                }
            });

            if (!any) {
                out_center = glm::dvec3(0.0);
                out_radius = 0.0;
                return;
            }

            std::size_t best_d = 0u;
            double best_dist_sq = -1.0;
            for (std::size_t d = 0; d < dirs.size(); ++d) {
                const glm::dvec3 delta = max_pt[d] - min_pt[d];
                const double dist_sq = glm::dot(delta, delta);
                if (dist_sq > best_dist_sq) {
                    best_dist_sq = dist_sq;
                    best_d = d;
                }
            }

            glm::dvec3 center = 0.5 * (min_pt[best_d] + max_pt[best_d]);
            double radius = 0.5 * std::sqrt(std::max(best_dist_sq, 0.0));

            // Two Ritter expansion passes tighten toward the optimal enclosing center.
            for (int pass = 0; pass < 2; ++pass) {
                visit_subtree_vertices(nodes, node_idx, [&](const glm::dvec3& p) {
                    const glm::dvec3 delta = p - center;
                    const double dist_sq = glm::dot(delta, delta);
                    if (dist_sq > radius * radius) {
                        const double dist = std::sqrt(dist_sq);
                        const double new_radius = 0.5 * (radius + dist);
                        const double shift = (new_radius - radius) / dist;
                        center += delta * shift;
                        radius = new_radius;
                    }
                });
            }

            // Final strict containment pass with tiny double-precision epsilon.
            double max_dist = radius;
            visit_subtree_vertices(nodes, node_idx, [&](const glm::dvec3& p) {
                const double dist = glm::length(p - center);
                if (dist > max_dist) {
                    max_dist = dist;
                }
            });
            out_center = center;
            out_radius = std::max(max_dist, 1e-9) * (1.0 + 1e-12);
        }

        void assign_levels_and_ids(
            HlodTree& tree,
            const int node_idx,
            const int level,
            const std::int32_t macro_x,
            const std::int32_t macro_y,
            const std::string& macro_id,
            std::map<int, int>& level_counters,
            const float switch_px) {
            HlodNode& node = tree.nodes[static_cast<std::size_t>(node_idx)];
            node.level = level;
            node.macro_x = macro_x;
            node.macro_y = macro_y;
            node.local_origin = compute_aabb_center(node.mesh);
            if (level == 0) {
                node.id = macro_id;
            } else {
                const int seq = level_counters[level]++;
                node.id = macro_id + "_L" + std::to_string(level) + "_" + std::to_string(seq);
            }
            node.switch_px = node.children.empty() ? 0.0f : switch_px;
            tree.max_depth = std::max(tree.max_depth, level);

            const std::vector<int> children_copy = node.children;
            for (const int child_idx : children_copy) {
                assign_levels_and_ids(
                    tree, child_idx, level + 1, macro_x, macro_y, macro_id, level_counters, switch_px);
            }
        }

    } // namespace

    std::expected<HlodTree, std::string> build_smart3d_quadtree_hlod(
        const TriangleMesh& seamless_mesh,
        const SplatMeshSettings& settings,
        const MeshProgressCallback& progress,
        const std::stop_token stop) {
        if (stop.stop_requested()) {
            return std::unexpected("HLOD construction cancelled");
        }
        if (seamless_mesh.vertices.empty() || seamless_mesh.faces.empty()) {
            return std::unexpected("build_smart3d_quadtree_hlod requires a non-empty mesh");
        }
        const auto valid = settings.validate();
        if (!valid) {
            return std::unexpected(valid.error());
        }

        auto report = [&](const float pct, const std::string& msg) {
            if (progress) {
                progress(MeshProgressEvent{MeshStage::Tiling, pct, msg});
            }
        };

        report(0.0f, "Clipping mesh to leaf grid");
        const float leaf_size_m = resolve_leaf_size_m(seamless_mesh, settings);
        const double leaf_size_d = static_cast<double>(leaf_size_m);
        const std::size_t max_z_leaf_faces = std::max<std::size_t>(settings.leaf_target_faces * 2u, 60000u);

        auto clipped_res = clip_mesh_to_grid(seamless_mesh, leaf_size_m, max_z_leaf_faces, stop);
        if (!clipped_res) {
            return std::unexpected(clipped_res.error());
        }
        auto& cells = *clipped_res;
        if (cells.empty()) {
            return std::unexpected("HLOD clipper returned no non-empty cells");
        }
        report(25.0f, "Grouping leaves into Smart3D macro-tiles");

        HlodTree tree;
        tree.leaf_size_m = leaf_size_m;
        const int macro_span_cells = resolve_macro_span_cells(leaf_size_m);
        tree.macro_tile_size_m = static_cast<float>(macro_span_cells) * leaf_size_m;

        std::int32_t min_gx = cells[0].gx;
        std::int32_t min_gy = cells[0].gy;
        for (const auto& cell : cells) {
            min_gx = std::min(min_gx, cell.gx);
            min_gy = std::min(min_gy, cell.gy);
        }

        // Group Z-subdivided cells belonging to the same (gx, gy) leaf slot.
        std::map<std::pair<std::int32_t, std::int32_t>, std::vector<ClippedCell>> leaf_columns;
        for (auto& cell : cells) {
            if (cell.mesh.faces.empty()) {
                continue;
            }
            leaf_columns[{cell.gx, cell.gy}].push_back(std::move(cell));
        }

        auto merge_and_simplify_parent = [&](
                                             const std::vector<int>& child_indices,
                                             const double px0,
                                             const double px1,
                                             const double py0,
                                             const double py1) -> std::expected<int, std::string> {
            if (child_indices.empty()) {
                return std::unexpected("Cannot merge zero HLOD children");
            }
            if (child_indices.size() == 1u) {
                return child_indices[0];
            }

            TriangleMesh merged = weld_child_meshes(tree.nodes, child_indices);
            if (merged.faces.empty()) {
                return child_indices[0];
            }
            const std::size_t merged_faces = merged.faces.size();
            const std::vector<std::uint8_t> locks =
                build_outer_boundary_locks(merged, px0, px1, py0, py1);

            const std::size_t target_faces = std::min(
                settings.leaf_target_faces,
                std::max<std::size_t>(merged_faces / 2u, 4u));

            if (merged_faces > target_faces) {
                TriangleMesh attempt = merged;
                const auto simp_res = simplify_mesh_local_origin(
                    attempt, target_faces, kSimplifyTargetError, locks, /*prune_islands=*/true);
                if (!simp_res) {
                    return std::unexpected(simp_res.error());
                }
                if (!attempt.faces.empty()) {
                    merged = std::move(attempt);
                } else {
                    // Retry without island pruning so valid tiny isolated components are retained.
                    const auto retry_res = simplify_mesh_local_origin(
                        merged, target_faces, kSimplifyTargetError, locks, /*prune_islands=*/false);
                    if (!retry_res) {
                        return std::unexpected(retry_res.error());
                    }
                    if (merged.faces.empty()) {
                        return std::unexpected(
                            "HLOD parent simplification produced an empty mesh even without island pruning");
                    }
                }
            }

            const int parent_idx = static_cast<int>(tree.nodes.size());
            HlodNode parent;
            parent.mesh = std::move(merged);
            parent.children = child_indices;
            tree.nodes.push_back(std::move(parent));
            return parent_idx;
        };

        // Subdivides an oversized leaf cell (e.g., dense indoor floor patch > leaf_target_faces)
        // into 2x2 XY sub-quadrants (up to depth 2) while keeping the unsplit parent simplified
        // with its exact outer boundary locked (zero outer seam drift).
        const std::size_t max_xy_leaf_faces =
            std::max<std::size_t>(settings.leaf_target_faces, 45000u);
        constexpr int kMaxXyLeafSubdivDepth = 2;
        constexpr double kMinSubLeafSpanM = 1.0;

        auto insert_leaf_cell_recursive = [&](auto&& self,
                                              ClippedCell&& cell,
                                              const double bx0,
                                              const double bx1,
                                              const double by0,
                                              const double by1,
                                              const int depth) -> std::expected<int, std::string> {
            if (stop.stop_requested()) {
                return std::unexpected("HLOD construction cancelled");
            }
            const std::size_t nf = cell.mesh.faces.size();
            if (depth >= kMaxXyLeafSubdivDepth ||
                nf <= max_xy_leaf_faces ||
                (bx1 - bx0) < kMinSubLeafSpanM * 2.0 ||
                (by1 - by0) < kMinSubLeafSpanM * 2.0) {
                const int idx = static_cast<int>(tree.nodes.size());
                HlodNode leaf;
                leaf.mesh = std::move(cell.mesh);
                tree.nodes.push_back(std::move(leaf));
                return idx;
            }

            auto quads_res = split_mesh_xy_quadrants(cell.mesh, bx0, bx1, by0, by1, stop);
            if (!quads_res) {
                return std::unexpected(quads_res.error());
            }
            auto& quads = *quads_res;
            if (quads.size() < 2u) {
                const int idx = static_cast<int>(tree.nodes.size());
                HlodNode leaf;
                leaf.mesh = std::move(cell.mesh);
                tree.nodes.push_back(std::move(leaf));
                return idx;
            }

            // Simplify the unsplit cell first with its exact outer boundary locked so we only
            // attach sub-quadrant children if parent simplification strictly reduces face count.
            std::vector<std::uint8_t> locks;
            if (cell.boundary_vertex_mask.size() == cell.mesh.vertices.size()) {
                locks.resize(cell.mesh.vertices.size(), 0u);
                for (std::size_t i = 0; i < cell.boundary_vertex_mask.size(); ++i) {
                    if (cell.boundary_vertex_mask[i] != 0u) {
                        locks[i] = static_cast<std::uint8_t>(meshopt_SimplifyVertex_Lock);
                    }
                }
            } else {
                locks = build_outer_boundary_locks(cell.mesh, bx0, bx1, by0, by1);
            }

            const std::size_t target_faces = std::min(
                settings.leaf_target_faces,
                std::max<std::size_t>(nf / 2u, 4u));
            TriangleMesh parent_mesh = cell.mesh;
            const auto simp_res = simplify_mesh_local_origin(
                parent_mesh, target_faces, kSimplifyTargetError, locks, /*prune_islands=*/true);
            if (!simp_res) {
                return std::unexpected(simp_res.error());
            }
            if (parent_mesh.faces.empty()) {
                parent_mesh = cell.mesh;
                const auto retry_res = simplify_mesh_local_origin(
                    parent_mesh, target_faces, kSimplifyTargetError, locks, /*prune_islands=*/false);
                if (!retry_res) {
                    return std::unexpected(retry_res.error());
                }
            }

            std::size_t child_face_sum = 0u;
            for (const auto& q : quads) {
                child_face_sum += q.mesh.faces.size();
            }
            if (parent_mesh.faces.empty() || parent_mesh.faces.size() >= child_face_sum) {
                const int idx = static_cast<int>(tree.nodes.size());
                HlodNode leaf;
                leaf.mesh = std::move(cell.mesh);
                tree.nodes.push_back(std::move(leaf));
                return idx;
            }

            const double xm = 0.5 * (bx0 + bx1);
            const double ym = 0.5 * (by0 + by1);
            std::vector<int> child_indices;
            child_indices.reserve(quads.size());
            for (auto& q : quads) {
                const double qx0 = (q.gx == 0) ? bx0 : xm;
                const double qx1 = (q.gx == 0) ? xm : bx1;
                const double qy0 = (q.gy == 0) ? by0 : ym;
                const double qy1 = (q.gy == 0) ? ym : by1;
                auto child_res = self(self, std::move(q), qx0, qx1, qy0, qy1, depth + 1);
                if (!child_res) {
                    return std::unexpected(child_res.error());
                }
                child_indices.push_back(*child_res);
            }

            const int parent_idx = static_cast<int>(tree.nodes.size());
            HlodNode parent;
            parent.mesh = std::move(parent_mesh);
            parent.children = std::move(child_indices);
            tree.nodes.push_back(std::move(parent));
            return parent_idx;
        };

        // Bucket leaf slots into Smart3D macro-tiles anchored at (min_gx, min_gy).
        using Coord2 = std::pair<std::int32_t, std::int32_t>;
        std::map<Coord2, std::vector<std::pair<Coord2, int>>> macro_buckets;

        for (auto& [coord, col_cells] : leaf_columns) {
            if (stop.stop_requested()) {
                return std::unexpected("HLOD construction cancelled");
            }
            const std::int32_t gx = coord.first;
            const std::int32_t gy = coord.second;
            const double px0 = static_cast<double>(gx) * leaf_size_d;
            const double px1 = static_cast<double>(gx + 1) * leaf_size_d;
            const double py0 = static_cast<double>(gy) * leaf_size_d;
            const double py1 = static_cast<double>(gy + 1) * leaf_size_d;
            int slot_node_idx = -1;

            if (col_cells.size() == 1u) {
                auto leaf_res = insert_leaf_cell_recursive(
                    insert_leaf_cell_recursive, std::move(col_cells[0]), px0, px1, py0, py1, 0);
                if (!leaf_res) {
                    return std::unexpected(leaf_res.error());
                }
                slot_node_idx = *leaf_res;
            } else {
                std::vector<int> z_children;
                z_children.reserve(col_cells.size());
                for (auto& zc : col_cells) {
                    auto z_res = insert_leaf_cell_recursive(
                        insert_leaf_cell_recursive, std::move(zc), px0, px1, py0, py1, 0);
                    if (!z_res) {
                        return std::unexpected(z_res.error());
                    }
                    z_children.push_back(*z_res);
                }
                auto merged_z = merge_and_simplify_parent(z_children, px0, px1, py0, py1);
                if (!merged_z) {
                    return std::unexpected(merged_z.error());
                }
                slot_node_idx = *merged_z;
            }

            const std::int32_t mx = (gx - min_gx) / macro_span_cells;
            const std::int32_t my = (gy - min_gy) / macro_span_cells;
            macro_buckets[{mx, my}].push_back({{gx, gy}, slot_node_idx});
        }

        // Build bottom-up 2x2 -> 1 quadtrees per macro-tile.
        const std::size_t total_macros = macro_buckets.size();
        std::size_t macro_done = 0u;
        for (auto& [macro_coord, entries] : macro_buckets) {
            if (stop.stop_requested()) {
                return std::unexpected("HLOD construction cancelled");
            }
            const std::int32_t mx = macro_coord.first;
            const std::int32_t my = macro_coord.second;
            const std::int32_t base_gx = min_gx + mx * macro_span_cells;
            const std::int32_t base_gy = min_gy + my * macro_span_cells;

            std::map<Coord2, int> level_grid;
            for (const auto& [gcoord, node_idx] : entries) {
                level_grid[{gcoord.first - base_gx, gcoord.second - base_gy}] = node_idx;
            }

            int cur_span_cells = 1;
            while (cur_span_cells < macro_span_cells) {
                const int next_span_cells = cur_span_cells * 2;
                std::map<Coord2, std::vector<int>> parent_groups;
                for (const auto& [local_coord, node_idx] : level_grid) {
                    parent_groups[{local_coord.first / 2, local_coord.second / 2}].push_back(node_idx);
                }

                std::map<Coord2, int> next_grid;
                for (const auto& [pcoord, children] : parent_groups) {
                    if (stop.stop_requested()) {
                        return std::unexpected("HLOD construction cancelled");
                    }
                    if (children.size() == 1u) {
                        // Collapse single-child pass-through without cloning a redundant level.
                        next_grid[pcoord] = children[0];
                        continue;
                    }
                    const std::int32_t px_cell0 = base_gx + pcoord.first * next_span_cells;
                    const std::int32_t py_cell0 = base_gy + pcoord.second * next_span_cells;
                    const double px0 = static_cast<double>(px_cell0) * leaf_size_d;
                    const double px1 = static_cast<double>(px_cell0 + next_span_cells) * leaf_size_d;
                    const double py0 = static_cast<double>(py_cell0) * leaf_size_d;
                    const double py1 = static_cast<double>(py_cell0 + next_span_cells) * leaf_size_d;

                    auto parent_res = merge_and_simplify_parent(children, px0, px1, py0, py1);
                    if (!parent_res) {
                        return std::unexpected(parent_res.error());
                    }
                    next_grid[pcoord] = *parent_res;
                }
                level_grid = std::move(next_grid);
                cur_span_cells = next_span_cells;
            }

            if (level_grid.size() != 1u) {
                return std::unexpected("Internal error: macro-tile quadtree did not converge to a single root");
            }
            const int root_idx = level_grid.begin()->second;
            const std::string macro_id = format_macro_id(mx, my);
            std::map<int, int> level_counters;
            assign_levels_and_ids(
                tree, root_idx, 0, mx, my, macro_id, level_counters, settings.lod_switch_pixels);
            tree.macro_roots.push_back(root_idx);

            ++macro_done;
            const float pct = 25.0f + 65.0f * (static_cast<float>(macro_done) / static_cast<float>(std::max<std::size_t>(total_macros, 1u)));
            report(pct, "Built macro-tile " + macro_id);
        }

        // Compute tight double-precision bounding spheres enclosing each node's entire subtree.
        report(90.0f, "Computing tight HLOD bounding spheres");
        for (std::size_t ni = 0; ni < tree.nodes.size(); ++ni) {
            if ((ni & 0x3Fu) == 0u && stop.stop_requested()) {
                return std::unexpected("HLOD construction cancelled");
            }
            HlodNode& node = tree.nodes[ni];
            compute_tight_subtree_sphere(
                tree.nodes, static_cast<int>(ni), node.sphere_center, node.sphere_radius);
        }

        report(100.0f, "HLOD construction complete");
        return tree;
    }

} // namespace geosun::splat::mesh
