/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/geometry/mesh_cleanup.hpp"

#include "mesh/geometry/mesh_hole_fill.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace geosun::splat::mesh {

    namespace {

        constexpr double kDegenerateAreaFactor = 1e-4;
        constexpr double kRevertMinAreaRatio = 1e-6;

        [[nodiscard]] bool is_finite_vec3(const glm::vec3& v) noexcept {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        }

        [[nodiscard]] double face_double_area(
            const std::vector<glm::vec3>& verts,
            const glm::uvec3& f,
            glm::dvec3& out_cross) noexcept {
            const glm::dvec3 p0(verts[f.x]);
            const glm::dvec3 p1(verts[f.y]);
            const glm::dvec3 p2(verts[f.z]);
            out_cross = glm::cross(p1 - p0, p2 - p0);
            return glm::length(out_cross);
        }

        struct CellCoord {
            std::int64_t x = 0;
            std::int64_t y = 0;
            std::int64_t z = 0;
            bool operator==(const CellCoord&) const = default;
        };

        struct CellCoordHash {
            std::size_t operator()(const CellCoord& c) const noexcept {
                std::uint64_t h = static_cast<std::uint64_t>(c.x) * 0x9E3779B97F4A7C15ULL;
                h ^= static_cast<std::uint64_t>(c.y) * 0xBF58476D1CE4E5B9ULL + 0x9E3779B97F4A7C15ULL + (h << 6u) + (h >> 2u);
                h ^= static_cast<std::uint64_t>(c.z) * 0x94D049BB133111EBULL + 0x9E3779B97F4A7C15ULL + (h << 6u) + (h >> 2u);
                return static_cast<std::size_t>(h);
            }
        };

        struct TriKey {
            std::uint32_t a = 0;
            std::uint32_t b = 0;
            std::uint32_t c = 0;
            bool operator==(const TriKey&) const = default;
        };

        struct TriKeyHash {
            std::size_t operator()(const TriKey& k) const noexcept {
                std::uint64_t h = static_cast<std::uint64_t>(k.a) * 0x9E3779B97F4A7C15ULL;
                h ^= static_cast<std::uint64_t>(k.b) * 0xBF58476D1CE4E5B9ULL + (h << 6u) + (h >> 2u);
                h ^= static_cast<std::uint64_t>(k.c) * 0x94D049BB133111EBULL + (h << 6u) + (h >> 2u);
                return static_cast<std::size_t>(h);
            }
        };

        struct EdgeRef {
            std::uint64_t key = 0;
            std::uint32_t face = 0;
            std::uint8_t forward = 0; // 1 if face traverses lo->hi, 0 if hi->lo
        };

        struct CsrGraph {
            std::vector<std::size_t> offsets;
            std::vector<std::uint32_t> indices;
        };

        void remap_edge_set(
            std::unordered_set<std::uint64_t>* edges,
            const std::vector<std::uint32_t>& remap) {
            if (edges == nullptr || edges->empty()) {
                return;
            }
            std::unordered_set<std::uint64_t> next;
            next.reserve(edges->size());
            constexpr std::uint32_t kInvalid = std::numeric_limits<std::uint32_t>::max();
            for (const std::uint64_t ek : *edges) {
                const auto a = static_cast<std::uint32_t>(ek >> 32u);
                const auto b = static_cast<std::uint32_t>(ek & 0xFFFFFFFFu);
                if (a >= remap.size() || b >= remap.size()) {
                    continue;
                }
                const std::uint32_t na = remap[a];
                const std::uint32_t nb = remap[b];
                if (na != kInvalid && nb != kInvalid && na != nb) {
                    next.insert(edge_key(na, nb));
                }
            }
            *edges = std::move(next);
        }

        void compact_mesh_attributes(
            TriangleMesh& mesh,
            std::unordered_set<std::uint64_t>* tracked_edges) {
            const std::size_t nv = mesh.vertices.size();
            constexpr std::uint32_t kInvalid = std::numeric_limits<std::uint32_t>::max();
            std::vector<std::uint32_t> remap(nv, kInvalid);
            for (const auto& f : mesh.faces) {
                remap[f.x] = 0u;
                remap[f.y] = 0u;
                remap[f.z] = 0u;
            }
            std::uint32_t out_v = 0u;
            for (std::size_t i = 0; i < nv; ++i) {
                if (remap[i] != kInvalid) {
                    remap[i] = out_v++;
                }
            }
            if (static_cast<std::size_t>(out_v) == nv) {
                return;
            }

            const bool has_normals = mesh.normals.size() == nv;
            const bool has_colors = mesh.colors.size() == nv;
            const bool has_uvs = mesh.uvs.size() == nv;

            std::vector<glm::vec3> new_verts(out_v);
            std::vector<glm::vec3> new_normals(has_normals ? out_v : 0u);
            std::vector<glm::u8vec3> new_colors(has_colors ? out_v : 0u);
            std::vector<glm::vec2> new_uvs(has_uvs ? out_v : 0u);

            for (std::size_t i = 0; i < nv; ++i) {
                const std::uint32_t dst = remap[i];
                if (dst == kInvalid) {
                    continue;
                }
                new_verts[dst] = mesh.vertices[i];
                if (has_normals) {
                    new_normals[dst] = mesh.normals[i];
                }
                if (has_colors) {
                    new_colors[dst] = mesh.colors[i];
                }
                if (has_uvs) {
                    new_uvs[dst] = mesh.uvs[i];
                }
            }

            for (auto& f : mesh.faces) {
                f.x = remap[f.x];
                f.y = remap[f.y];
                f.z = remap[f.z];
            }

            mesh.vertices = std::move(new_verts);
            if (has_normals) {
                mesh.normals = std::move(new_normals);
            }
            if (has_colors) {
                mesh.colors = std::move(new_colors);
            }
            if (has_uvs) {
                mesh.uvs = std::move(new_uvs);
            }
            remap_edge_set(tracked_edges, remap);
        }

        // Builds compact CSR 1-ring vertex adjacency and returns boundary vertex flags.
        CsrGraph build_vertex_1ring_csr(
            const TriangleMesh& mesh,
            const std::unordered_set<std::uint64_t>* locked_edges,
            std::vector<std::uint8_t>& out_pinned) {
            const std::size_t nv = mesh.vertices.size();
            const std::size_t nf = mesh.faces.size();
            out_pinned.assign(nv, 0u);

            std::vector<EdgeRef> edges;
            edges.reserve(nf * 3u);
            for (std::uint32_t fi = 0; fi < static_cast<std::uint32_t>(nf); ++fi) {
                const auto& f = mesh.faces[fi];
                const std::uint32_t v[3] = {f.x, f.y, f.z};
                for (int e = 0; e < 3; ++e) {
                    const std::uint32_t a = v[e];
                    const std::uint32_t b = v[(e + 1) % 3];
                    edges.push_back({edge_key(a, b), fi, static_cast<std::uint8_t>(a < b ? 1u : 0u)});
                }
            }
            std::sort(edges.begin(), edges.end(), [](const EdgeRef& lhs, const EdgeRef& rhs) {
                return lhs.key < rhs.key;
            });

            // Count unique undirected edge endpoints for compact CSR.
            std::vector<std::uint64_t> unique_edges;
            unique_edges.reserve(edges.size() / 2u + 1u);
            std::vector<std::size_t> deg(nv, 0u);

            for (std::size_t i = 0; i < edges.size();) {
                std::size_t j = i + 1u;
                while (j < edges.size() && edges[j].key == edges[i].key) {
                    ++j;
                }
                const std::uint64_t ek = edges[i].key;
                const auto a = static_cast<std::uint32_t>(ek >> 32u);
                const auto b = static_cast<std::uint32_t>(ek & 0xFFFFFFFFu);
                const std::size_t count = j - i;
                if (count != 2u || (locked_edges != nullptr && locked_edges->contains(ek))) {
                    out_pinned[a] = 1u;
                    out_pinned[b] = 1u;
                }
                unique_edges.push_back(ek);
                ++deg[a];
                ++deg[b];
                i = j;
            }

            CsrGraph csr;
            csr.offsets.assign(nv + 1u, 0u);
            for (std::size_t v = 0; v < nv; ++v) {
                csr.offsets[v + 1u] = csr.offsets[v] + deg[v];
            }
            csr.indices.resize(csr.offsets[nv]);
            std::vector<std::size_t> cursor = csr.offsets;
            for (const std::uint64_t ek : unique_edges) {
                const auto a = static_cast<std::uint32_t>(ek >> 32u);
                const auto b = static_cast<std::uint32_t>(ek & 0xFFFFFFFFu);
                csr.indices[cursor[a]++] = b;
                csr.indices[cursor[b]++] = a;
            }
            return csr;
        }

        CsrGraph build_vertex_to_face_csr(const TriangleMesh& mesh) {
            const std::size_t nv = mesh.vertices.size();
            const std::size_t nf = mesh.faces.size();
            CsrGraph csr;
            csr.offsets.assign(nv + 1u, 0u);
            for (const auto& f : mesh.faces) {
                ++csr.offsets[f.x + 1u];
                ++csr.offsets[f.y + 1u];
                ++csr.offsets[f.z + 1u];
            }
            for (std::size_t v = 0; v < nv; ++v) {
                csr.offsets[v + 1u] += csr.offsets[v];
            }
            csr.indices.resize(csr.offsets[nv]);
            std::vector<std::size_t> cursor = csr.offsets;
            for (std::uint32_t fi = 0; fi < static_cast<std::uint32_t>(nf); ++fi) {
                const auto& f = mesh.faces[fi];
                csr.indices[cursor[f.x]++] = fi;
                csr.indices[cursor[f.y]++] = fi;
                csr.indices[cursor[f.z]++] = fi;
            }
            return csr;
        }

        // Iteratively reverts vertices whose incident faces flipped or collapsed in area.
        // Repeating until convergence guarantees reverting a vertex never introduces a new flip.
        std::size_t revert_flipped_vertices(
            const TriangleMesh& mesh,
            const std::vector<glm::vec3>& old_verts,
            std::vector<glm::vec3>& new_verts,
            const std::vector<glm::dvec3>& old_face_cross,
            const std::vector<double>& old_face_darea,
            const CsrGraph& v2f) {
            const std::size_t nv = mesh.vertices.size();
            const std::size_t nf = mesh.faces.size();
            std::vector<std::uint8_t> reverted(nv, 0u);
            std::vector<std::uint32_t> stack;
            std::vector<std::uint8_t> face_dirty(nf, 1u);
            std::vector<std::uint32_t> dirty_faces(nf);
            std::iota(dirty_faces.begin(), dirty_faces.end(), 0u);

            std::size_t reverted_count = 0u;
            while (!dirty_faces.empty()) {
                stack.clear();
                for (const std::uint32_t fi : dirty_faces) {
                    face_dirty[fi] = 0u;
                    const double old_da = old_face_darea[fi];
                    if (old_da <= 1e-24) {
                        continue;
                    }
                    const auto& f = mesh.faces[fi];
                    glm::dvec3 new_cross(0.0);
                    const double new_da = face_double_area(new_verts, f, new_cross);
                    const bool flipped =
                        !std::isfinite(new_da) ||
                        new_da < old_da * kRevertMinAreaRatio ||
                        glm::dot(old_face_cross[fi], new_cross) <= 0.0;
                    if (!flipped) {
                        continue;
                    }
                    for (const std::uint32_t v : {f.x, f.y, f.z}) {
                        if (reverted[v] == 0u) {
                            reverted[v] = 1u;
                            new_verts[v] = old_verts[v];
                            ++reverted_count;
                            stack.push_back(v);
                        }
                    }
                }
                dirty_faces.clear();
                for (const std::uint32_t v : stack) {
                    for (std::size_t ei = v2f.offsets[v]; ei < v2f.offsets[v + 1u]; ++ei) {
                        const std::uint32_t nfi = v2f.indices[ei];
                        if (face_dirty[nfi] == 0u) {
                            face_dirty[nfi] = 1u;
                            dirty_faces.push_back(nfi);
                        }
                    }
                }
            }
            return reverted_count;
        }

        void capture_face_geometry(
            const std::vector<glm::vec3>& verts,
            const std::vector<glm::uvec3>& faces,
            std::vector<glm::dvec3>& out_cross,
            std::vector<double>& out_darea) {
            const std::size_t nf = faces.size();
            out_cross.resize(nf);
            out_darea.resize(nf);
            for (std::size_t i = 0; i < nf; ++i) {
                out_darea[i] = face_double_area(verts, faces[i], out_cross[i]);
            }
        }

        void compute_normals_into(
            const std::vector<glm::vec3>& verts,
            const std::vector<glm::uvec3>& faces,
            std::vector<glm::vec3>& out_normals) {
            const std::size_t nv = verts.size();
            std::vector<glm::dvec3> accum(nv, glm::dvec3(0.0));
            for (const auto& f : faces) {
                if (f.x >= nv || f.y >= nv || f.z >= nv) {
                    continue;
                }
                const glm::dvec3 p0(verts[f.x]);
                const glm::dvec3 p1(verts[f.y]);
                const glm::dvec3 p2(verts[f.z]);
                const glm::dvec3 c = glm::cross(p1 - p0, p2 - p0);
                if (std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z)) {
                    accum[f.x] += c;
                    accum[f.y] += c;
                    accum[f.z] += c;
                }
            }
            out_normals.resize(nv);
            for (std::size_t i = 0; i < nv; ++i) {
                const double len = glm::length(accum[i]);
                if (len > 1e-30 && std::isfinite(len)) {
                    out_normals[i] = glm::vec3(accum[i] / len);
                } else {
                    out_normals[i] = glm::vec3(0.0f, 0.0f, 1.0f);
                }
            }
        }

    } // namespace

    void compute_vertex_normals(TriangleMesh& mesh) {
        compute_normals_into(mesh.vertices, mesh.faces, mesh.normals);
    }

    void restore_compatible_boundary_normals(
        TriangleMesh& mesh,
        const std::vector<BoundaryNormalSample>& saved_boundary_normals) {
        if (saved_boundary_normals.empty() || mesh.vertices.empty()) {
            return;
        }
        if (mesh.normals.size() != mesh.vertices.size()) {
            compute_vertex_normals(mesh);
        }

        struct PosBitsKey {
            std::uint32_t x = 0;
            std::uint32_t y = 0;
            std::uint32_t z = 0;
            bool operator==(const PosBitsKey&) const = default;
        };
        struct PosBitsKeyHash {
            std::size_t operator()(const PosBitsKey& k) const noexcept {
                std::uint64_t h = (static_cast<std::uint64_t>(k.x) << 32u) | k.y;
                h ^= static_cast<std::uint64_t>(k.z) * 0x9E3779B97F4A7C15ULL + (h << 6u) + (h >> 2u);
                return static_cast<std::size_t>(h);
            }
        };
        auto make_key = [](const glm::vec3& p) noexcept -> PosBitsKey {
            const float x = (p.x == 0.0f) ? 0.0f : p.x;
            const float y = (p.y == 0.0f) ? 0.0f : p.y;
            const float z = (p.z == 0.0f) ? 0.0f : p.z;
            return PosBitsKey{
                std::bit_cast<std::uint32_t>(x),
                std::bit_cast<std::uint32_t>(y),
                std::bit_cast<std::uint32_t>(z),
            };
        };

        std::unordered_map<PosBitsKey, std::vector<glm::vec3>, PosBitsKeyHash> normal_map;
        normal_map.reserve(saved_boundary_normals.size());
        for (const auto& sample : saved_boundary_normals) {
            if (!is_finite_vec3(sample.position) || !is_finite_vec3(sample.normal)) {
                continue;
            }
            const float nlen = glm::length(sample.normal);
            if (!(nlen > 1e-12f) || !std::isfinite(nlen)) {
                continue;
            }
            const glm::vec3 n = sample.normal / nlen;
            auto& candidates = normal_map[make_key(sample.position)];
            bool duplicate = false;
            for (const glm::vec3& existing : candidates) {
                if (glm::dot(existing, n) > 0.9999f) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) {
                candidates.push_back(n);
            }
        }
        if (normal_map.empty()) {
            return;
        }

        for (std::size_t vi = 0u; vi < mesh.vertices.size(); ++vi) {
            const auto it = normal_map.find(make_key(mesh.vertices[vi]));
            if (it == normal_map.end() || it->second.empty()) {
                continue;
            }
            const glm::vec3 cur_raw = mesh.normals[vi];
            const float cur_len = glm::length(cur_raw);
            if (!(cur_len > 1e-12f) || !std::isfinite(cur_len)) {
                continue;
            }
            const glm::vec3 cur_n = cur_raw / cur_len;
            float best_dot = -1.0f;
            std::size_t best_idx = it->second.size();
            for (std::size_t ci = 0u; ci < it->second.size(); ++ci) {
                const float d = glm::dot(it->second[ci], cur_n);
                if (d >= 0.0f && d > best_dot) {
                    best_dot = d;
                    best_idx = ci;
                }
            }
            if (best_idx < it->second.size()) {
                mesh.normals[vi] = it->second[best_idx];
            }
        }
    }

    std::size_t drop_degenerate_faces(TriangleMesh& mesh, const float voxel_size) {
        if (!std::isfinite(voxel_size) || !(voxel_size > 0.0f)) {
            throw std::invalid_argument("drop_degenerate_faces requires finite positive voxel_size");
        }
        const double min_area = kDegenerateAreaFactor * static_cast<double>(voxel_size) * static_cast<double>(voxel_size);
        const double min_double_area = 2.0 * min_area;
        const std::size_t nv = mesh.vertices.size();
        const std::size_t old_nf = mesh.faces.size();
        const bool has_page = mesh.face_page.size() == old_nf;

        std::size_t write = 0u;
        for (std::size_t i = 0; i < old_nf; ++i) {
            const auto& f = mesh.faces[i];
            if (f.x >= nv || f.y >= nv || f.z >= nv) {
                continue;
            }
            if (f.x == f.y || f.y == f.z || f.z == f.x) {
                continue;
            }
            const glm::vec3& p0 = mesh.vertices[f.x];
            const glm::vec3& p1 = mesh.vertices[f.y];
            const glm::vec3& p2 = mesh.vertices[f.z];
            if (!is_finite_vec3(p0) || !is_finite_vec3(p1) || !is_finite_vec3(p2)) {
                continue;
            }
            glm::dvec3 cross(0.0);
            const double da = face_double_area(mesh.vertices, f, cross);
            if (!std::isfinite(da) || da < min_double_area) {
                continue;
            }
            mesh.faces[write] = f;
            if (has_page) {
                mesh.face_page[write] = mesh.face_page[i];
            }
            ++write;
        }
        const std::size_t dropped = old_nf - write;
        mesh.faces.resize(write);
        if (has_page) {
            mesh.face_page.resize(write);
        }
        return dropped;
    }

    std::size_t merge_close_vertices(
        TriangleMesh& mesh,
        const float merge_dist,
        std::unordered_set<std::uint64_t>* tracked_edges,
        const bool anchor_world_origin) {
        if (!std::isfinite(merge_dist) || !(merge_dist > 0.0f) || mesh.vertices.empty()) {
            return 0u;
        }
        const std::size_t nv = mesh.vertices.size();
        glm::dvec3 origin(0.0);
        if (!anchor_world_origin) {
            std::size_t finite_count = 0u;
            for (const auto& v : mesh.vertices) {
                if (is_finite_vec3(v)) {
                    origin += glm::dvec3(v);
                    ++finite_count;
                }
            }
            if (finite_count == 0u) {
                return 0u;
            }
            origin /= static_cast<double>(finite_count);
        }

        const double cell_size = static_cast<double>(merge_dist);
        const double inv_cell = 1.0 / cell_size;
        const double merge_sq = cell_size * cell_size;

        const bool has_normals = mesh.normals.size() == nv;
        const bool has_colors = mesh.colors.size() == nv;
        const bool has_uvs = mesh.uvs.size() == nv;

        // Compact spatial hash: bucket head map + singly-linked next index array.
        std::unordered_map<CellCoord, std::uint32_t, CellCoordHash> head;
        head.reserve(nv);
        constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();
        std::vector<std::uint32_t> next_rep;
        next_rep.reserve(nv);

        std::vector<std::uint32_t> remap(nv, kNone);
        std::vector<glm::dvec3> sum_pos;
        std::vector<glm::dvec3> sum_nrm;
        std::vector<glm::dvec3> sum_col;
        std::vector<glm::dvec2> sum_uv;
        std::vector<std::uint32_t> counts;
        sum_pos.reserve(nv);
        if (has_normals) {
            sum_nrm.reserve(nv);
        }
        if (has_colors) {
            sum_col.reserve(nv);
        }
        if (has_uvs) {
            sum_uv.reserve(nv);
        }
        counts.reserve(nv);

        std::size_t merged = 0u;
        for (std::size_t i = 0; i < nv; ++i) {
            if (!is_finite_vec3(mesh.vertices[i])) {
                continue;
            }
            const glm::dvec3 p = glm::dvec3(mesh.vertices[i]) - origin;
            const std::int64_t cx = static_cast<std::int64_t>(std::floor(p.x * inv_cell));
            const std::int64_t cy = static_cast<std::int64_t>(std::floor(p.y * inv_cell));
            const std::int64_t cz = static_cast<std::int64_t>(std::floor(p.z * inv_cell));

            std::uint32_t found = kNone;
            double best_sq = merge_sq;
            for (std::int64_t dz = -1; dz <= 1; ++dz) {
                for (std::int64_t dy = -1; dy <= 1; ++dy) {
                    for (std::int64_t dx = -1; dx <= 1; ++dx) {
                        const auto it = head.find(CellCoord{cx + dx, cy + dy, cz + dz});
                        if (it == head.end()) {
                            continue;
                        }
                        for (std::uint32_t rep = it->second; rep != kNone; rep = next_rep[rep]) {
                            const glm::dvec3 rp = sum_pos[rep] / static_cast<double>(counts[rep]);
                            const glm::dvec3 d = p - rp;
                            const double d2 = glm::dot(d, d);
                            if (d2 <= best_sq) {
                                best_sq = d2;
                                found = rep;
                            }
                        }
                    }
                }
            }

            if (found != kNone) {
                remap[i] = found;
                sum_pos[found] += p;
                if (has_normals) {
                    sum_nrm[found] += glm::dvec3(mesh.normals[i]);
                }
                if (has_colors) {
                    sum_col[found] += glm::dvec3(mesh.colors[i]);
                }
                if (has_uvs) {
                    sum_uv[found] += glm::dvec2(mesh.uvs[i]);
                }
                ++counts[found];
                ++merged;
            } else {
                const auto rep = static_cast<std::uint32_t>(sum_pos.size());
                remap[i] = rep;
                sum_pos.push_back(p);
                if (has_normals) {
                    sum_nrm.emplace_back(mesh.normals[i]);
                }
                if (has_colors) {
                    sum_col.emplace_back(mesh.colors[i]);
                }
                if (has_uvs) {
                    sum_uv.emplace_back(mesh.uvs[i]);
                }
                counts.push_back(1u);
                const CellCoord key{cx, cy, cz};
                const auto [it, inserted] = head.emplace(key, rep);
                if (inserted) {
                    next_rep.push_back(kNone);
                } else {
                    next_rep.push_back(it->second);
                    it->second = rep;
                }
            }
        }

        const std::size_t out_nv = sum_pos.size();
        if (merged == 0u && out_nv == nv) {
            return 0u;
        }

        std::vector<glm::vec3> new_verts(out_nv);
        std::vector<glm::vec3> new_normals(has_normals ? out_nv : 0u);
        std::vector<glm::u8vec3> new_colors(has_colors ? out_nv : 0u);
        std::vector<glm::vec2> new_uvs(has_uvs ? out_nv : 0u);
        for (std::size_t r = 0; r < out_nv; ++r) {
            const double inv_c = 1.0 / static_cast<double>(counts[r]);
            new_verts[r] = glm::vec3(origin + sum_pos[r] * inv_c);
            if (has_normals) {
                const glm::dvec3 n = sum_nrm[r];
                const double len = glm::length(n);
                new_normals[r] = (len > 1e-12) ? glm::vec3(n / len) : glm::vec3(0.0f, 0.0f, 1.0f);
            }
            if (has_colors) {
                const glm::dvec3 c = sum_col[r] * inv_c;
                new_colors[r] = glm::u8vec3(
                    static_cast<std::uint8_t>(std::clamp(std::lround(c.x), 0L, 255L)),
                    static_cast<std::uint8_t>(std::clamp(std::lround(c.y), 0L, 255L)),
                    static_cast<std::uint8_t>(std::clamp(std::lround(c.z), 0L, 255L)));
            }
            if (has_uvs) {
                new_uvs[r] = glm::vec2(sum_uv[r] * inv_c);
            }
        }

        const std::size_t old_nf = mesh.faces.size();
        const bool has_page = mesh.face_page.size() == old_nf;
        std::size_t write = 0u;
        for (std::size_t i = 0; i < old_nf; ++i) {
            const auto& f = mesh.faces[i];
            if (f.x >= nv || f.y >= nv || f.z >= nv) {
                continue;
            }
            const std::uint32_t a = remap[f.x];
            const std::uint32_t b = remap[f.y];
            const std::uint32_t c = remap[f.z];
            if (a == kNone || b == kNone || c == kNone || a == b || b == c || c == a) {
                continue;
            }
            mesh.faces[write] = glm::uvec3(a, b, c);
            if (has_page) {
                mesh.face_page[write] = mesh.face_page[i];
            }
            ++write;
        }
        mesh.faces.resize(write);
        if (has_page) {
            mesh.face_page.resize(write);
        }

        mesh.vertices = std::move(new_verts);
        if (has_normals) {
            mesh.normals = std::move(new_normals);
        }
        if (has_colors) {
            mesh.colors = std::move(new_colors);
        }
        if (has_uvs) {
            mesh.uvs = std::move(new_uvs);
        }
        remap_edge_set(tracked_edges, remap);
        return merged;
    }

    std::size_t remove_duplicate_faces(TriangleMesh& mesh) {
        const std::size_t old_nf = mesh.faces.size();
        const bool has_page = mesh.face_page.size() == old_nf;
        std::unordered_set<TriKey, TriKeyHash> seen;
        seen.reserve(old_nf);

        std::size_t write = 0u;
        for (std::size_t i = 0; i < old_nf; ++i) {
            const auto& f = mesh.faces[i];
            std::array<std::uint32_t, 3> s = {f.x, f.y, f.z};
            std::sort(s.begin(), s.end());
            if (!seen.emplace(TriKey{s[0], s[1], s[2]}).second) {
                continue;
            }
            mesh.faces[write] = f;
            if (has_page) {
                mesh.face_page[write] = mesh.face_page[i];
            }
            ++write;
        }
        const std::size_t removed = old_nf - write;
        mesh.faces.resize(write);
        if (has_page) {
            mesh.face_page.resize(write);
        }
        return removed;
    }

    std::size_t remove_non_manifold_and_small_components(
        TriangleMesh& mesh,
        const std::size_t min_component_faces,
        const float min_component_area,
        std::unordered_set<std::uint64_t>* tracked_edges,
        std::size_t* out_non_manifold_removed,
        std::size_t* out_small_component_removed,
        const std::stop_token stop) {
        if (out_non_manifold_removed != nullptr) {
            *out_non_manifold_removed = 0u;
        }
        if (out_small_component_removed != nullptr) {
            *out_small_component_removed = 0u;
        }
        if (mesh.faces.empty()) {
            return 0u;
        }

        const std::size_t nf = mesh.faces.size();
        std::vector<std::uint8_t> keep(nf, 1u);
        std::vector<double> darea(nf, 0.0);
        for (std::size_t i = 0; i < nf; ++i) {
            glm::dvec3 cross(0.0);
            darea[i] = face_double_area(mesh.vertices, mesh.faces[i], cross);
        }

        std::vector<EdgeRef> edges;
        edges.reserve(nf * 3u);
        for (std::uint32_t fi = 0; fi < static_cast<std::uint32_t>(nf); ++fi) {
            const auto& f = mesh.faces[fi];
            const std::uint32_t v[3] = {f.x, f.y, f.z};
            for (int e = 0; e < 3; ++e) {
                const std::uint32_t a = v[e];
                const std::uint32_t b = v[(e + 1) % 3];
                edges.push_back({edge_key(a, b), fi, static_cast<std::uint8_t>(a < b ? 1u : 0u)});
            }
        }
        std::sort(edges.begin(), edges.end(), [](const EdgeRef& lhs, const EdgeRef& rhs) {
            return lhs.key < rhs.key;
        });

        std::size_t nm_removed = 0u;
        for (std::size_t i = 0; i < edges.size();) {
            if (stop.stop_requested()) {
                return 0u;
            }
            std::size_t j = i + 1u;
            while (j < edges.size() && edges[j].key == edges[i].key) {
                ++j;
            }
            const std::size_t count = j - i;
            if (count > 2u || (count == 2u && edges[i].forward == edges[i + 1u].forward)) {
                // Keep at most one forward and one backward face, preferring larger area.
                std::uint32_t best_fwd = std::numeric_limits<std::uint32_t>::max();
                std::uint32_t best_bwd = std::numeric_limits<std::uint32_t>::max();
                double area_fwd = -1.0;
                double area_bwd = -1.0;
                for (std::size_t k = i; k < j; ++k) {
                    const std::uint32_t fi = edges[k].face;
                    if (keep[fi] == 0u) {
                        continue;
                    }
                    if (edges[k].forward != 0u) {
                        if (darea[fi] > area_fwd) {
                            area_fwd = darea[fi];
                            best_fwd = fi;
                        }
                    } else {
                        if (darea[fi] > area_bwd) {
                            area_bwd = darea[fi];
                            best_bwd = fi;
                        }
                    }
                }
                for (std::size_t k = i; k < j; ++k) {
                    const std::uint32_t fi = edges[k].face;
                    if (keep[fi] != 0u && fi != best_fwd && fi != best_bwd) {
                        keep[fi] = 0u;
                        ++nm_removed;
                    }
                }
            }
            i = j;
        }

        std::size_t comp_removed = 0u;
        if (min_component_faces > 0u || min_component_area > 0.0f) {
            const CsrGraph v2f = build_vertex_to_face_csr(mesh);
            std::vector<std::int32_t> comp_id(nf, -1);
            std::vector<std::size_t> comp_faces;
            std::vector<double> comp_area;
            std::vector<std::uint32_t> queue;
            std::size_t largest_comp = 0u;
            std::size_t largest_count = 0u;

            for (std::uint32_t seed = 0; seed < static_cast<std::uint32_t>(nf); ++seed) {
                if (stop.stop_requested()) {
                    return 0u;
                }
                if (keep[seed] == 0u || comp_id[seed] >= 0) {
                    continue;
                }
                const auto cid = static_cast<std::int32_t>(comp_faces.size());
                comp_id[seed] = cid;
                queue.clear();
                queue.push_back(seed);
                std::size_t cnt = 0u;
                double area = 0.0;
                for (std::size_t qi = 0; qi < queue.size(); ++qi) {
                    const std::uint32_t fi = queue[qi];
                    ++cnt;
                    area += 0.5 * darea[fi];
                    const auto& f = mesh.faces[fi];
                    for (const std::uint32_t v : {f.x, f.y, f.z}) {
                        for (std::size_t ei = v2f.offsets[v]; ei < v2f.offsets[v + 1u]; ++ei) {
                            const std::uint32_t nfi = v2f.indices[ei];
                            if (keep[nfi] != 0u && comp_id[nfi] < 0) {
                                comp_id[nfi] = cid;
                                queue.push_back(nfi);
                            }
                        }
                    }
                }
                comp_faces.push_back(cnt);
                comp_area.push_back(area);
                if (cnt > largest_count) {
                    largest_count = cnt;
                    largest_comp = static_cast<std::size_t>(cid);
                }
            }

            for (std::size_t fi = 0; fi < nf; ++fi) {
                if (keep[fi] == 0u || comp_id[fi] < 0) {
                    continue;
                }
                const auto cid = static_cast<std::size_t>(comp_id[fi]);
                if (cid == largest_comp) {
                    continue;
                }
                const bool drop_faces = min_component_faces > 0u && comp_faces[cid] < min_component_faces;
                const bool drop_area = min_component_area > 0.0f && comp_area[cid] < static_cast<double>(min_component_area);
                if (drop_faces || drop_area) {
                    keep[fi] = 0u;
                    ++comp_removed;
                }
            }
        }

        const bool has_page = mesh.face_page.size() == nf;
        std::size_t write = 0u;
        for (std::size_t i = 0; i < nf; ++i) {
            if (keep[i] == 0u) {
                continue;
            }
            mesh.faces[write] = mesh.faces[i];
            if (has_page) {
                mesh.face_page[write] = mesh.face_page[i];
            }
            ++write;
        }
        mesh.faces.resize(write);
        if (has_page) {
            mesh.face_page.resize(write);
        }

        compact_mesh_attributes(mesh, tracked_edges);

        if (out_non_manifold_removed != nullptr) {
            *out_non_manifold_removed = nm_removed;
        }
        if (out_small_component_removed != nullptr) {
            *out_small_component_removed = comp_removed;
        }
        return nm_removed + comp_removed;
    }

    std::size_t remove_spurious_faces_and_components(
        TriangleMesh& mesh,
        const float edge_factor,
        const float component_factor,
        std::unordered_set<std::uint64_t>* tracked_edges,
        const std::stop_token stop,
        const float fixed_ref_edge) {
        if ((!(edge_factor > 0.0f) && !(component_factor > 0.0f)) || mesh.faces.empty()) {
            return 0u;
        }
        float long_edge = 0.0f;
        float min_diag = 0.0f;
        if (std::isfinite(fixed_ref_edge) && fixed_ref_edge > 0.0f) {
            long_edge = (edge_factor > 0.0f) ? (fixed_ref_edge * edge_factor) : 0.0f;
            min_diag = (component_factor > 0.0f) ? (fixed_ref_edge * component_factor) : 0.0f;
        } else {
            const std::size_t nf = mesh.faces.size();
            std::vector<float> sq_edges;
            sq_edges.reserve(nf * 3u);
            for (const auto& f : mesh.faces) {
                const glm::vec3& p0 = mesh.vertices[f.x];
                const glm::vec3& p1 = mesh.vertices[f.y];
                const glm::vec3& p2 = mesh.vertices[f.z];
                const glm::vec3 d0 = p1 - p0;
                const glm::vec3 d1 = p2 - p1;
                const glm::vec3 d2 = p0 - p2;
                sq_edges.push_back(glm::dot(d0, d0));
                sq_edges.push_back(glm::dot(d1, d1));
                sq_edges.push_back(glm::dot(d2, d2));
            }
            if (sq_edges.empty()) {
                return 0u;
            }
            auto nth_pct = [&](const std::size_t pct) -> float {
                const std::size_t idx = std::min(sq_edges.size() - 1u, (pct * sq_edges.size()) / 100u);
                std::nth_element(
                    sq_edges.begin(),
                    sq_edges.begin() + static_cast<std::ptrdiff_t>(idx),
                    sq_edges.end());
                return sq_edges[idx];
            };
            const float sq95 = nth_pct(95u);
            const float sq55 = nth_pct(55u);
            long_edge =
                (edge_factor > 0.0f) ? (std::sqrt(std::max(sq95, 0.0f)) * edge_factor) : 0.0f;
            min_diag =
                (component_factor > 0.0f) ? (std::sqrt(std::max(sq55, 0.0f)) * component_factor) : 0.0f;
        }

        std::size_t removed = 0u;
        if (long_edge > 0.0f) {
            const float long_edge_sq = long_edge * long_edge;
            const bool has_page = mesh.face_page.size() == mesh.faces.size();
            std::size_t write = 0u;
            for (std::size_t i = 0; i < mesh.faces.size(); ++i) {
                const auto& f = mesh.faces[i];
                const glm::vec3 d0 = mesh.vertices[f.y] - mesh.vertices[f.x];
                const glm::vec3 d1 = mesh.vertices[f.z] - mesh.vertices[f.y];
                const glm::vec3 d2 = mesh.vertices[f.x] - mesh.vertices[f.z];
                if (glm::dot(d0, d0) > long_edge_sq ||
                    glm::dot(d1, d1) > long_edge_sq ||
                    glm::dot(d2, d2) > long_edge_sq) {
                    ++removed;
                    continue;
                }
                mesh.faces[write] = f;
                if (has_page) {
                    mesh.face_page[write] = mesh.face_page[i];
                }
                ++write;
            }
            mesh.faces.resize(write);
            if (has_page) {
                mesh.face_page.resize(write);
            }
            if (removed > 0u) {
                compact_mesh_attributes(mesh, tracked_edges);
            }
        }

        if (min_diag > 0.0f && !mesh.faces.empty() && !stop.stop_requested()) {
            const std::size_t cur_nf = mesh.faces.size();
            const CsrGraph v2f = build_vertex_to_face_csr(mesh);
            std::vector<std::int32_t> comp_id(cur_nf, -1);
            std::vector<std::size_t> comp_counts;
            std::vector<float> comp_diags;
            std::vector<std::uint32_t> queue;
            std::size_t largest_comp = 0u;
            std::size_t largest_cnt = 0u;

            for (std::uint32_t seed = 0; seed < static_cast<std::uint32_t>(cur_nf); ++seed) {
                if ((seed & 0x3FFFu) == 0u && stop.stop_requested()) {
                    return removed;
                }
                if (comp_id[seed] >= 0) {
                    continue;
                }
                const auto cid = static_cast<std::int32_t>(comp_counts.size());
                comp_id[seed] = cid;
                queue.clear();
                queue.push_back(seed);
                glm::vec3 lo = mesh.vertices[mesh.faces[seed].x];
                glm::vec3 hi = lo;
                for (std::size_t qi = 0; qi < queue.size(); ++qi) {
                    const auto& f = mesh.faces[queue[qi]];
                    for (const std::uint32_t v : {f.x, f.y, f.z}) {
                        lo = glm::min(lo, mesh.vertices[v]);
                        hi = glm::max(hi, mesh.vertices[v]);
                        for (std::size_t ei = v2f.offsets[v]; ei < v2f.offsets[v + 1u]; ++ei) {
                            const std::uint32_t nfi = v2f.indices[ei];
                            if (comp_id[nfi] < 0) {
                                comp_id[nfi] = cid;
                                queue.push_back(nfi);
                            }
                        }
                    }
                }
                const std::size_t cnt = queue.size();
                comp_counts.push_back(cnt);
                comp_diags.push_back(glm::length(hi - lo));
                if (cnt > largest_cnt) {
                    largest_cnt = cnt;
                    largest_comp = static_cast<std::size_t>(cid);
                }
            }

            const bool has_page = mesh.face_page.size() == cur_nf;
            std::size_t write = 0u;
            std::size_t comp_dropped = 0u;
            for (std::size_t i = 0; i < cur_nf; ++i) {
                const auto cid = static_cast<std::size_t>(comp_id[i]);
                if (cid != largest_comp && comp_diags[cid] < min_diag) {
                    ++comp_dropped;
                    continue;
                }
                mesh.faces[write] = mesh.faces[i];
                if (has_page) {
                    mesh.face_page[write] = mesh.face_page[i];
                }
                ++write;
            }
            if (comp_dropped > 0u) {
                mesh.faces.resize(write);
                if (has_page) {
                    mesh.face_page.resize(write);
                }
                compact_mesh_attributes(mesh, tracked_edges);
                removed += comp_dropped;
            }
        }

        return removed;
    }

    std::size_t remove_mesh_spikes(
        TriangleMesh& mesh,
        std::unordered_set<std::uint64_t>* tracked_edges,
        const std::stop_token stop,
        const float fixed_ref_edge) {
        const bool use_fixed_ref = std::isfinite(fixed_ref_edge) && fixed_ref_edge > 0.0f;
        std::size_t removed = 0u;
        std::vector<std::uint32_t> incident;
        std::vector<std::uint8_t> dead_face;
        std::vector<float> edge_lengths;
        while (mesh.faces.size() > 1u && !stop.stop_requested()) {
            const std::size_t nv = mesh.vertices.size();
            const std::size_t cur_nf = mesh.faces.size();
            incident.assign(nv, 0u);
            if (!use_fixed_ref) {
                edge_lengths.clear();
                edge_lengths.reserve(cur_nf * 3u);
            }
            for (const auto& f : mesh.faces) {
                ++incident[f.x];
                ++incident[f.y];
                ++incident[f.z];
                if (!use_fixed_ref) {
                    const glm::vec3& p0 = mesh.vertices[f.x];
                    const glm::vec3& p1 = mesh.vertices[f.y];
                    const glm::vec3& p2 = mesh.vertices[f.z];
                    edge_lengths.push_back(glm::length(p1 - p0));
                    edge_lengths.push_back(glm::length(p2 - p1));
                    edge_lengths.push_back(glm::length(p0 - p2));
                }
            }
            float med_edge = fixed_ref_edge;
            if (!use_fixed_ref) {
                const std::size_t mid = edge_lengths.size() / 2u;
                std::nth_element(
                    edge_lengths.begin(),
                    edge_lengths.begin() + static_cast<std::ptrdiff_t>(mid),
                    edge_lengths.end());
                med_edge = edge_lengths[mid];
            }

            dead_face.assign(cur_nf, 0u);
            bool any = false;
            for (std::size_t i = 0; i < cur_nf; ++i) {
                const auto& f = mesh.faces[i];
                if (incident[f.x] != 1u && incident[f.y] != 1u && incident[f.z] != 1u) {
                    continue;
                }
                const glm::vec3& p0 = mesh.vertices[f.x];
                const glm::vec3& p1 = mesh.vertices[f.y];
                const glm::vec3& p2 = mesh.vertices[f.z];
                const float e0 = glm::length(p1 - p0);
                const float e1 = glm::length(p2 - p1);
                const float e2 = glm::length(p0 - p2);
                const float max_edge = std::max({e0, e1, e2});
                const float double_area = glm::length(glm::cross(p1 - p0, p2 - p0));
                const float altitude = (max_edge > 1e-12f) ? (double_area / max_edge) : 0.0f;
                const bool is_spike =
                    !std::isfinite(max_edge) || !std::isfinite(double_area) ||
                    !(altitude > 1e-12f) ||
                    (med_edge > 0.0f && max_edge > 3.0f * med_edge) ||
                    (max_edge / altitude > 10.0f);
                if (is_spike) {
                    dead_face[i] = 1u;
                    any = true;
                }
            }
            if (!any) {
                break;
            }
            const bool has_page = mesh.face_page.size() == cur_nf;
            std::size_t write = 0u;
            for (std::size_t i = 0; i < cur_nf; ++i) {
                if (dead_face[i] != 0u) {
                    continue;
                }
                mesh.faces[write] = mesh.faces[i];
                if (has_page) {
                    mesh.face_page[write] = mesh.face_page[i];
                }
                ++write;
            }
            if (write == cur_nf || write == 0u) {
                break;
            }
            removed += (cur_nf - write);
            mesh.faces.resize(write);
            if (has_page) {
                mesh.face_page.resize(write);
            }
            compact_mesh_attributes(mesh, tracked_edges);
        }
        return removed;
    }

    std::size_t relax_mesh_tangential(
        TriangleMesh& mesh,
        const int iters,
        const float step_size,
        const std::unordered_set<std::uint64_t>* locked_edges,
        const std::stop_token stop) {
        if (iters <= 0 || !(step_size > 0.0f) || mesh.faces.empty() || mesh.vertices.empty()) {
            return 0u;
        }
        const std::size_t nv = mesh.vertices.size();
        std::vector<std::uint8_t> pinned;
        const CsrGraph ring = build_vertex_1ring_csr(mesh, locked_edges, pinned);
        const CsrGraph v2f = build_vertex_to_face_csr(mesh);

        std::vector<glm::vec3> normals;
        std::vector<glm::vec3> next_verts(nv);
        std::vector<glm::dvec3> old_cross;
        std::vector<double> old_darea;
        std::size_t total_reverted = 0u;

        for (int it = 0; it < iters; ++it) {
            if (stop.stop_requested()) {
                return total_reverted;
            }
            compute_normals_into(mesh.vertices, mesh.faces, normals);
            capture_face_geometry(mesh.vertices, mesh.faces, old_cross, old_darea);

            for (std::size_t v = 0; v < nv; ++v) {
                const std::size_t begin = ring.offsets[v];
                const std::size_t end = ring.offsets[v + 1u];
                if (pinned[v] != 0u || begin == end) {
                    next_verts[v] = mesh.vertices[v];
                    continue;
                }
                glm::dvec3 avg(0.0);
                for (std::size_t ei = begin; ei < end; ++ei) {
                    avg += glm::dvec3(mesh.vertices[ring.indices[ei]]);
                }
                avg /= static_cast<double>(end - begin);
                const glm::dvec3 pv(mesh.vertices[v]);
                const glm::dvec3 n(normals[v]);
                const glm::dvec3 disp = avg - pv;
                // Strictly tangential projection (normal_weight = 0.0f).
                const glm::dvec3 tang = disp - glm::dot(disp, n) * n;
                next_verts[v] = glm::vec3(pv + static_cast<double>(step_size) * tang);
            }

            total_reverted += revert_flipped_vertices(
                mesh, mesh.vertices, next_verts, old_cross, old_darea, v2f);
            mesh.vertices.swap(next_verts);
        }
        return total_reverted;
    }

    std::size_t smooth_mesh_taubin_csr(
        TriangleMesh& mesh,
        const int iters,
        const float lambda,
        const float mu,
        const std::unordered_set<std::uint64_t>* locked_edges,
        const std::stop_token stop) {
        if (iters <= 0 || mesh.faces.empty() || mesh.vertices.empty()) {
            return 0u;
        }
        const std::size_t nv = mesh.vertices.size();
        std::vector<std::uint8_t> pinned;
        const CsrGraph ring = build_vertex_1ring_csr(mesh, locked_edges, pinned);
        const CsrGraph v2f = build_vertex_to_face_csr(mesh);

        std::vector<glm::vec3> candidate(nv);
        std::vector<glm::dvec3> old_cross;
        std::vector<double> old_darea;
        std::size_t total_reverted = 0u;

        // Standard 1-ring CSR Taubin substep: delta = (W - I)p = -Lp with L eigenvalue u in [0, 2].
        // Combined pass gain (1 - lambda*u)(1 - mu*u) damps Nyquist noise to 0 while preserving
        // low-frequency geometry using strictly O(V + E) CSR storage.
        auto run_substep = [&](const float weight) {
            capture_face_geometry(mesh.vertices, mesh.faces, old_cross, old_darea);
            for (std::size_t v = 0; v < nv; ++v) {
                const std::size_t begin = ring.offsets[v];
                const std::size_t end = ring.offsets[v + 1u];
                if (pinned[v] != 0u || begin == end) {
                    candidate[v] = mesh.vertices[v];
                    continue;
                }
                glm::dvec3 avg(0.0);
                for (std::size_t ei = begin; ei < end; ++ei) {
                    avg += glm::dvec3(mesh.vertices[ring.indices[ei]]);
                }
                avg /= static_cast<double>(end - begin);
                const glm::dvec3 pv(mesh.vertices[v]);
                const glm::dvec3 l1 = avg - pv;
                candidate[v] = glm::vec3(pv + static_cast<double>(weight) * l1);
            }
            total_reverted += revert_flipped_vertices(
                mesh, mesh.vertices, candidate, old_cross, old_darea, v2f);
            mesh.vertices.swap(candidate);
        };

        for (int it = 0; it < iters; ++it) {
            if (stop.stop_requested()) {
                return total_reverted;
            }
            run_substep(lambda);
            if (stop.stop_requested()) {
                return total_reverted;
            }
            run_substep(mu);
        }
        return total_reverted;
    }

    std::expected<MeshCleanupStats, std::string> clean_mesh_geometry(
        TriangleMesh& mesh,
        const float voxel_size,
        const std::unordered_set<std::uint64_t>* protected_rim_edges,
        const MeshCleanupOptions& options,
        const std::stop_token stop) {
        if (!std::isfinite(voxel_size) || !(voxel_size > 0.0f)) {
            return std::unexpected("clean_mesh_geometry requires finite positive voxel_size");
        }
        if (mesh.faces.empty() || mesh.vertices.empty()) {
            return std::unexpected("Cannot clean an empty mesh");
        }

        auto report = [&](const float pct, const char* msg) {
            if (options.progress) {
                options.progress({MeshStage::Cleaning, pct, msg});
            }
        };

        std::unordered_set<std::uint64_t> tracked_rim;
        const std::unordered_set<std::uint64_t>* rim_ptr = nullptr;
        if (protected_rim_edges != nullptr && !protected_rim_edges->empty()) {
            tracked_rim = *protected_rim_edges;
            rim_ptr = &tracked_rim;
        }

        MeshCleanupStats stats;

        // 1. Merge coincident/near-coincident vertices FIRST.
        if (stop.stop_requested()) {
            return std::unexpected("Cancelled during mesh cleanup");
        }
        report(10.0f, "Merging close vertices");
        if (options.merge_distance_factor > 0.0f) {
            stats.merged_vertices = merge_close_vertices(
                mesh, voxel_size * options.merge_distance_factor,
                rim_ptr != nullptr ? &tracked_rim : nullptr,
                options.deterministic_world_thresholds);
        }

        // 2. Drop degenerate faces and duplicate faces SECOND.
        if (stop.stop_requested()) {
            return std::unexpected("Cancelled during mesh cleanup");
        }
        report(25.0f, "Removing degenerate and duplicate faces");
        stats.dropped_degenerate_faces = drop_degenerate_faces(mesh, voxel_size);
        stats.removed_duplicate_faces = remove_duplicate_faces(mesh);

        // 3. Remove non-manifold excess faces & isolated small components, compacting all attributes.
        if (stop.stop_requested()) {
            return std::unexpected("Cancelled during mesh cleanup");
        }
        report(40.0f, "Removing non-manifold edges and small components");
        remove_non_manifold_and_small_components(
            mesh,
            options.min_component_faces,
            options.min_component_area,
            rim_ptr != nullptr ? &tracked_rim : nullptr,
            &stats.removed_non_manifold_faces,
            &stats.removed_small_component_faces,
            stop);
        if (stop.stop_requested()) {
            return std::unexpected("Cancelled during mesh cleanup");
        }
        if (mesh.faces.empty()) {
            return std::unexpected("All faces were removed during mesh cleanup");
        }

        // 3b. Optional spurious long-edge / small-diameter debris and dangling spike removal.
        const float fixed_ref_edge = options.deterministic_world_thresholds ? voxel_size : 0.0f;
        if (options.spurious_edge_factor > 0.0f || options.spurious_component_factor > 0.0f) {
            report(46.0f, "Removing spurious faces and debris components");
            stats.removed_spurious_faces = remove_spurious_faces_and_components(
                mesh,
                options.spurious_edge_factor,
                options.spurious_component_factor,
                rim_ptr != nullptr ? &tracked_rim : nullptr,
                stop,
                fixed_ref_edge);
            if (stop.stop_requested()) {
                return std::unexpected("Cancelled during mesh cleanup");
            }
        }
        if (options.remove_spikes) {
            report(50.0f, "Removing dangling spike faces");
            stats.removed_spike_faces = remove_mesh_spikes(
                mesh,
                rim_ptr != nullptr ? &tracked_rim : nullptr,
                stop,
                fixed_ref_edge);
            if (stop.stop_requested()) {
                return std::unexpected("Cancelled during mesh cleanup");
            }
        }
        if (mesh.faces.empty()) {
            return std::unexpected("All faces were removed during mesh cleanup");
        }

        // 4. Pure tangential relaxation (normal_weight = 0.0f) with iterative post-revert verification.
        if (options.relax_tangential && options.relax_iters > 0) {
            report(55.0f, "Tangential relaxation");
            stats.reverted_vertices += relax_mesh_tangential(
                mesh, options.relax_iters, options.relax_step, rim_ptr, stop);
            if (stop.stop_requested()) {
                return std::unexpected("Cancelled during mesh cleanup");
            }
        }

        // 5. Compact CSR 2-ring Taubin smoothing.
        if (options.smooth_surface && options.smooth_iters > 0) {
            report(70.0f, "Taubin smoothing");
            stats.reverted_vertices += smooth_mesh_taubin_csr(
                mesh, options.smooth_iters, options.taubin_lambda, options.taubin_mu, rim_ptr, stop);
            if (stop.stop_requested()) {
                return std::unexpected("Cancelled during mesh cleanup");
            }
        }

        // 6. Hole fill skipping any boundary loop sharing an edge with protected_rim_edges.
        if (options.fill_small_holes && options.max_hole_edges >= 3) {
            report(85.0f, "Filling small holes");
            stats.filled_holes = fill_small_mesh_holes(mesh, options.max_hole_edges, rim_ptr, stop);
            if (stop.stop_requested()) {
                return std::unexpected("Cancelled during mesh cleanup");
            }
        }

        // 7. Final area-weighted normals.
        report(98.0f, "Computing vertex normals");
        compute_vertex_normals(mesh);
        return stats;
    }

} // namespace geosun::splat::mesh
