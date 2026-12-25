/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/geometry/mesh_hole_fill.hpp"

#include "mesh/geometry/mesh_cleanup.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace geosun::splat::mesh {

    namespace {

        struct DirectedHalfEdge {
            std::uint64_t undirected = 0;
            std::uint32_t from = 0;
            std::uint32_t to = 0;
        };

        [[nodiscard]] double cross2d(
            const glm::dvec2& o,
            const glm::dvec2& a,
            const glm::dvec2& b) noexcept {
            const glm::dvec2 oa = a - o;
            const glm::dvec2 ob = b - o;
            return oa.x * ob.y - oa.y * ob.x;
        }

        [[nodiscard]] bool point_in_triangle_2d(
            const glm::dvec2& p,
            const glm::dvec2& a,
            const glm::dvec2& b,
            const glm::dvec2& c) noexcept {
            const double c1 = cross2d(a, b, p);
            const double c2 = cross2d(b, c, p);
            const double c3 = cross2d(c, a, p);
            return c1 >= -1e-12 && c2 >= -1e-12 && c3 >= -1e-12;
        }

        [[nodiscard]] bool triangulate_loop_ear_clip(
            const std::vector<glm::vec3>& verts,
            const std::vector<std::uint32_t>& loop,
            std::vector<glm::uvec3>& out_tris) {
            out_tris.clear();
            const std::size_t k = loop.size();
            if (k < 3u) {
                return false;
            }
            if (k == 3u) {
                out_tris.emplace_back(loop[0], loop[1], loop[2]);
                return true;
            }

            // Newell normal of the oriented loop defines the projection plane.
            glm::dvec3 normal(0.0);
            glm::dvec3 centroid(0.0);
            for (std::size_t i = 0; i < k; ++i) {
                const glm::dvec3 cur(verts[loop[i]]);
                const glm::dvec3 nxt(verts[loop[(i + 1u) % k]]);
                normal.x += (cur.y - nxt.y) * (cur.z + nxt.z);
                normal.y += (cur.z - nxt.z) * (cur.x + nxt.x);
                normal.z += (cur.x - nxt.x) * (cur.y + nxt.y);
                centroid += cur;
            }
            const double nlen = glm::length(normal);
            if (!(nlen > 1e-18) || !std::isfinite(nlen)) {
                return false;
            }
            normal /= nlen;
            centroid /= static_cast<double>(k);

            const glm::dvec3 ref = (std::abs(normal.z) < 0.9)
                                       ? glm::dvec3(0.0, 0.0, 1.0)
                                       : glm::dvec3(1.0, 0.0, 0.0);
            const glm::dvec3 u_axis = glm::normalize(glm::cross(ref, normal));
            const glm::dvec3 v_axis = glm::cross(normal, u_axis);

            std::vector<glm::dvec2> pts2(k);
            for (std::size_t i = 0; i < k; ++i) {
                const glm::dvec3 rel = glm::dvec3(verts[loop[i]]) - centroid;
                pts2[i] = glm::dvec2(glm::dot(rel, u_axis), glm::dot(rel, v_axis));
            }

            std::vector<std::size_t> poly(k);
            for (std::size_t i = 0; i < k; ++i) {
                poly[i] = i;
            }

            out_tris.reserve(k - 2u);
            while (poly.size() > 3u) {
                bool clipped = false;
                const std::size_t m = poly.size();
                double best_score = -1.0;
                std::size_t best_idx = 0u;
                for (std::size_t i = 0; i < m; ++i) {
                    const std::size_t ip = poly[(i + m - 1u) % m];
                    const std::size_t ic = poly[i];
                    const std::size_t in = poly[(i + 1u) % m];
                    const double area2 = cross2d(pts2[ip], pts2[ic], pts2[in]);
                    if (!(area2 > 1e-15)) {
                        continue;
                    }
                    bool contains_other = false;
                    for (std::size_t j = 0; j < m; ++j) {
                        const std::size_t ij = poly[j];
                        if (ij == ip || ij == ic || ij == in) {
                            continue;
                        }
                        if (point_in_triangle_2d(pts2[ij], pts2[ip], pts2[ic], pts2[in])) {
                            contains_other = true;
                            break;
                        }
                    }
                    if (contains_other) {
                        continue;
                    }
                    const double e1 = glm::length(pts2[ic] - pts2[ip]);
                    const double e2 = glm::length(pts2[in] - pts2[ic]);
                    const double e3 = glm::length(pts2[ip] - pts2[in]);
                    const double quality = area2 / std::max(e1 * e1 + e2 * e2 + e3 * e3, 1e-18);
                    if (!clipped || quality > best_score) {
                        clipped = true;
                        best_score = quality;
                        best_idx = i;
                    }
                }
                if (!clipped) {
                    out_tris.clear();
                    return false;
                }
                const std::size_t ip = poly[(best_idx + m - 1u) % m];
                const std::size_t ic = poly[best_idx];
                const std::size_t in = poly[(best_idx + 1u) % m];
                out_tris.emplace_back(loop[ip], loop[ic], loop[in]);
                poly.erase(poly.begin() + static_cast<std::ptrdiff_t>(best_idx));
            }
            out_tris.emplace_back(loop[poly[0]], loop[poly[1]], loop[poly[2]]);
            return true;
        }

    } // namespace

    std::size_t fill_small_mesh_holes(
        TriangleMesh& mesh,
        const int max_hole_edges,
        const std::unordered_set<std::uint64_t>* protected_rim_edges,
        const std::stop_token stop) {
        if (max_hole_edges < 3 || mesh.faces.empty() || mesh.vertices.empty()) {
            return 0u;
        }
        const std::size_t old_nf = mesh.faces.size();
        const std::size_t old_nv = mesh.vertices.size();
        const bool has_normals = mesh.normals.size() == old_nv;
        const bool has_colors = mesh.colors.size() == old_nv;
        const bool has_uvs = mesh.uvs.size() == old_nv;
        const bool has_page = mesh.face_page.size() == old_nf;

        // Collect all directed half-edges in one compact sorted vector.
        std::vector<DirectedHalfEdge> half_edges;
        half_edges.reserve(old_nf * 3u);
        for (const auto& f : mesh.faces) {
            const std::uint32_t v[3] = {f.x, f.y, f.z};
            for (int e = 0; e < 3; ++e) {
                const std::uint32_t a = v[e];
                const std::uint32_t b = v[(e + 1) % 3];
                half_edges.push_back({edge_key(a, b), a, b});
            }
        }
        std::sort(half_edges.begin(), half_edges.end(), [](const DirectedHalfEdge& lhs, const DirectedHalfEdge& rhs) {
            return lhs.undirected < rhs.undirected;
        });

        // Extract unpaired boundary half-edges into a compact list.
        std::vector<std::pair<std::uint32_t, std::uint32_t>> boundary_edges;
        for (std::size_t i = 0; i < half_edges.size();) {
            std::size_t j = i + 1u;
            while (j < half_edges.size() && half_edges[j].undirected == half_edges[i].undirected) {
                ++j;
            }
            if (j - i == 1u) {
                boundary_edges.emplace_back(half_edges[i].from, half_edges[i].to);
            }
            i = j;
        }
        if (boundary_edges.size() < 3u) {
            return 0u;
        }

        // Compact map covering ONLY boundary vertices (never all mesh vertices).
        std::unordered_map<std::uint32_t, std::size_t> head;
        head.reserve(boundary_edges.size());
        constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();
        std::vector<std::size_t> next_edge(boundary_edges.size(), kNone);
        for (std::size_t ei = 0; ei < boundary_edges.size(); ++ei) {
            const std::uint32_t u = boundary_edges[ei].first;
            const auto [it, inserted] = head.emplace(u, ei);
            if (!inserted) {
                next_edge[ei] = it->second;
                it->second = ei;
            }
        }

        std::vector<std::uint8_t> visited(boundary_edges.size(), 0u);
        std::vector<std::uint32_t> loop;
        std::vector<glm::uvec3> ear_tris;
        std::size_t filled_holes = 0u;

        for (std::size_t start_ei = 0; start_ei < boundary_edges.size(); ++start_ei) {
            if (stop.stop_requested()) {
                return filled_holes;
            }
            if (visited[start_ei] != 0u) {
                continue;
            }

            loop.clear();
            bool closed = false;
            bool touches_protected = false;
            const std::uint32_t start_v = boundary_edges[start_ei].first;
            std::size_t cur_ei = start_ei;

            while (cur_ei != kNone && visited[cur_ei] == 0u) {
                visited[cur_ei] = 1u;
                const auto [u, v] = boundary_edges[cur_ei];
                loop.push_back(u);
                if (protected_rim_edges != nullptr && protected_rim_edges->contains(edge_key(u, v))) {
                    touches_protected = true;
                }
                if (v == start_v) {
                    closed = true;
                    break;
                }
                if (static_cast<int>(loop.size()) > max_hole_edges) {
                    break;
                }
                std::size_t nxt = kNone;
                if (const auto it = head.find(v); it != head.end()) {
                    for (std::size_t cand = it->second; cand != kNone; cand = next_edge[cand]) {
                        if (visited[cand] == 0u) {
                            nxt = cand;
                            break;
                        }
                    }
                }
                cur_ei = nxt;
            }

            if (!closed || touches_protected ||
                loop.size() < 3u || static_cast<int>(loop.size()) > max_hole_edges) {
                continue;
            }

            // Reverse traced boundary loop so emitted faces match surrounding outward winding.
            std::reverse(loop.begin(), loop.end());

            if (triangulate_loop_ear_clip(mesh.vertices, loop, ear_tris)) {
                for (const auto& t : ear_tris) {
                    mesh.faces.push_back(t);
                    if (has_page) {
                        mesh.face_page.push_back(-1);
                    }
                }
            } else {
                // Centroid-fan fallback for highly non-planar loops.
                glm::dvec3 avg_p(0.0);
                glm::dvec3 avg_n(0.0);
                glm::dvec3 avg_c(0.0);
                glm::dvec2 avg_uv(0.0);
                for (const std::uint32_t vi : loop) {
                    avg_p += glm::dvec3(mesh.vertices[vi]);
                    if (has_normals) {
                        avg_n += glm::dvec3(mesh.normals[vi]);
                    }
                    if (has_colors) {
                        avg_c += glm::dvec3(mesh.colors[vi]);
                    }
                    if (has_uvs) {
                        avg_uv += glm::dvec2(mesh.uvs[vi]);
                    }
                }
                const double inv_k = 1.0 / static_cast<double>(loop.size());
                const auto center_idx = static_cast<std::uint32_t>(mesh.vertices.size());
                mesh.vertices.push_back(glm::vec3(avg_p * inv_k));
                if (has_normals) {
                    const double nl = glm::length(avg_n);
                    mesh.normals.push_back(nl > 1e-12 ? glm::vec3(avg_n / nl) : glm::vec3(0.0f, 0.0f, 1.0f));
                }
                if (has_colors) {
                    const glm::dvec3 c = avg_c * inv_k;
                    mesh.colors.emplace_back(
                        static_cast<std::uint8_t>(std::clamp(std::lround(c.x), 0L, 255L)),
                        static_cast<std::uint8_t>(std::clamp(std::lround(c.y), 0L, 255L)),
                        static_cast<std::uint8_t>(std::clamp(std::lround(c.z), 0L, 255L)));
                }
                if (has_uvs) {
                    mesh.uvs.push_back(glm::vec2(avg_uv * inv_k));
                }
                for (std::size_t i = 0; i < loop.size(); ++i) {
                    mesh.faces.emplace_back(loop[i], loop[(i + 1u) % loop.size()], center_idx);
                    if (has_page) {
                        mesh.face_page.push_back(-1);
                    }
                }
            }
            ++filled_holes;
        }
        return filled_holes;
    }

} // namespace geosun::splat::mesh
