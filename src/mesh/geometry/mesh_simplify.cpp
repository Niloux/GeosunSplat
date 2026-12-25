/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/geometry/mesh_simplify.hpp"

#include "mesh/geometry/mesh_cleanup.hpp"

#include <meshoptimizer.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace geosun::splat::mesh {

    namespace {

        // Right-handed cross product in cyclic basis (axis, (axis+1)%3, (axis+2)%3).
        [[nodiscard]] glm::dvec3 cyclic_cross(
            const glm::dvec3& e1,
            const glm::dvec3& e2,
            const int axis) noexcept {
            const int a1 = (axis + 1) % 3;
            const int a2 = (axis + 2) % 3;
            glm::dvec3 n(0.0);
            n[axis] = e1[a1] * e2[a2] - e1[a2] * e2[a1];
            n[a1] = e1[a2] * e2[axis] - e1[axis] * e2[a2];
            n[a2] = e1[axis] * e2[a1] - e1[a1] * e2[axis];
            return n;
        }

        [[nodiscard]] bool triangle_collapse_preserves_plane(
            const glm::vec3& p_from,
            const glm::vec3& p_to,
            const glm::vec3& p_b,
            const glm::vec3& p_c,
            const int axis,
            const float normal_cos_min,
            const float plane_tol) noexcept {
            if (axis < 0 || axis > 2) {
                return false;
            }
            if (std::abs(static_cast<double>(p_to[axis]) - static_cast<double>(p_from[axis])) >
                static_cast<double>(plane_tol)) {
                return false;
            }
            const glm::dvec3 n_old = cyclic_cross(
                glm::dvec3(p_b) - glm::dvec3(p_from),
                glm::dvec3(p_c) - glm::dvec3(p_from),
                axis);
            const glm::dvec3 n_new = cyclic_cross(
                glm::dvec3(p_b) - glm::dvec3(p_to),
                glm::dvec3(p_c) - glm::dvec3(p_to),
                axis);
            const double len_old = glm::length(n_old);
            const double len_new = glm::length(n_new);
            if (!(len_old > 1e-18) || !(len_new > 1e-18) ||
                !std::isfinite(len_old) || !std::isfinite(len_new)) {
                return false;
            }
            if (n_old[axis] * n_new[axis] <= 0.0) {
                return false;
            }
            const double cos_ang = glm::dot(n_old, n_new) / (len_old * len_new);
            return cos_ang >= static_cast<double>(normal_cos_min);
        }

    } // namespace

    bool seam_collapse_preserves_plane(
        const glm::vec3& p_from,
        const glm::vec3& p_to,
        const glm::vec3& p_other,
        const int axis,
        const float normal_cos_min,
        const float plane_tol) noexcept {
        if (axis < 0 || axis > 2) {
            return false;
        }
        if (std::abs(static_cast<double>(p_to[axis]) - static_cast<double>(p_from[axis])) >
            static_cast<double>(plane_tol)) {
            return false;
        }
        const glm::dvec3 e1 = glm::dvec3(p_to) - glm::dvec3(p_from);
        const glm::dvec3 e2 = glm::dvec3(p_other) - glm::dvec3(p_from);
        const glm::dvec3 n = cyclic_cross(e1, e2, axis);
        const double len = glm::length(n);
        if (!(len > 1e-18) || !std::isfinite(len)) {
            return false;
        }
        const double cos_axis = std::abs(n[axis]) / len;
        return cos_axis >= static_cast<double>(normal_cos_min);
    }

    std::size_t thin_piece_seams(
        TriangleMesh& mesh,
        const int axis,
        const float max_edge_len,
        const float plane_tol,
        const std::span<const std::uint8_t> vertex_locks,
        const std::stop_token stop) {
        if (axis < 0 || axis > 2 || !(max_edge_len > 0.0f) || !std::isfinite(max_edge_len) ||
            mesh.faces.empty() || mesh.vertices.empty()) {
            return 0u;
        }
        const std::size_t nv = mesh.vertices.size();
        const std::size_t nf = mesh.faces.size();
        const bool has_locks = vertex_locks.size() == nv;
        const double max_len_sq = static_cast<double>(max_edge_len) * static_cast<double>(max_edge_len);

        // Identify boundary vertices (kept pinned unless unlocked interior collapse).
        std::vector<std::uint8_t> pinned(nv, 0u);
        struct EdgePair {
            std::uint64_t key = 0;
            std::uint32_t a = 0;
            std::uint32_t b = 0;
        };
        std::vector<EdgePair> edges;
        edges.reserve(nf * 3u);
        for (const auto& f : mesh.faces) {
            const std::uint32_t v[3] = {f.x, f.y, f.z};
            for (int e = 0; e < 3; ++e) {
                const std::uint32_t a = v[e];
                const std::uint32_t b = v[(e + 1) % 3];
                edges.push_back({edge_key(a, b), std::min(a, b), std::max(a, b)});
            }
        }
        std::sort(edges.begin(), edges.end(), [](const EdgePair& lhs, const EdgePair& rhs) {
            return lhs.key < rhs.key;
        });

        std::vector<EdgePair> candidate_edges;
        for (std::size_t i = 0; i < edges.size();) {
            std::size_t j = i + 1u;
            while (j < edges.size() && edges[j].key == edges[i].key) {
                ++j;
            }
            const auto& ep = edges[i];
            if (j - i == 1u) {
                pinned[ep.a] = 1u;
                pinned[ep.b] = 1u;
            } else {
                const glm::dvec3 d = glm::dvec3(mesh.vertices[ep.b]) - glm::dvec3(mesh.vertices[ep.a]);
                if (glm::dot(d, d) <= max_len_sq) {
                    candidate_edges.push_back(ep);
                }
            }
            i = j;
        }
        if (has_locks) {
            for (std::size_t v = 0; v < nv; ++v) {
                if ((vertex_locks[v] & meshopt_SimplifyVertex_Lock) != 0u) {
                    pinned[v] = 1u;
                }
            }
        }

        // Intrusive singly-linked incident face lists per union-find representative so
        // chained collapses (w -> u -> v) validate every face inherited from earlier merges.
        constexpr std::uint32_t kNoEntry = std::numeric_limits<std::uint32_t>::max();
        std::vector<std::uint32_t> face_head(nv, kNoEntry);
        std::vector<std::uint32_t> face_tail(nv, kNoEntry);
        std::vector<std::uint32_t> entry_face(nf * 3u);
        std::vector<std::uint32_t> entry_next(nf * 3u, kNoEntry);
        std::uint32_t write_entry = 0u;
        for (std::uint32_t fi = 0; fi < static_cast<std::uint32_t>(nf); ++fi) {
            const auto& f = mesh.faces[fi];
            for (const std::uint32_t v : {f.x, f.y, f.z}) {
                const std::uint32_t eid = write_entry++;
                entry_face[eid] = fi;
                if (face_head[v] == kNoEntry) {
                    face_head[v] = eid;
                    face_tail[v] = eid;
                } else {
                    entry_next[face_tail[v]] = eid;
                    face_tail[v] = eid;
                }
            }
        }

        std::vector<std::uint32_t> rep(nv);
        for (std::uint32_t v = 0; v < static_cast<std::uint32_t>(nv); ++v) {
            rep[v] = v;
        }
        auto find_rep = [&](std::uint32_t v) {
            while (rep[v] != v) {
                rep[v] = rep[rep[v]];
                v = rep[v];
            }
            return v;
        };

        std::size_t collapses = 0u;
        for (const auto& ep : candidate_edges) {
            if (stop.stop_requested()) {
                break;
            }
            std::uint32_t u = find_rep(ep.a);
            std::uint32_t v = find_rep(ep.b);
            if (u == v) {
                continue;
            }
            if (pinned[u] != 0u && pinned[v] != 0u) {
                continue;
            }
            if (pinned[u] != 0u) {
                std::swap(u, v);
            }
            const glm::dvec3 d = glm::dvec3(mesh.vertices[v]) - glm::dvec3(mesh.vertices[u]);
            if (glm::dot(d, d) > max_len_sq) {
                continue;
            }

            // Validate every surviving triangle incident to `u` (including faces inherited from
            // vertices previously collapsed into `u`) remains strictly in-plane with same sign.
            bool ok = true;
            for (std::uint32_t eid = face_head[u]; eid != kNoEntry; eid = entry_next[eid]) {
                const auto& f = mesh.faces[entry_face[eid]];
                const std::uint32_t a = find_rep(f.x);
                const std::uint32_t b = find_rep(f.y);
                const std::uint32_t c = find_rep(f.z);
                if (a == b || b == c || c == a) {
                    continue;
                }
                if (a == v || b == v || c == v) {
                    // Triangle degenerates on collapse (expected for faces sharing edge u-v).
                    continue;
                }
                std::uint32_t pb = 0u;
                std::uint32_t pc = 0u;
                if (a == u) {
                    pb = b;
                    pc = c;
                } else if (b == u) {
                    pb = c;
                    pc = a;
                } else if (c == u) {
                    pb = a;
                    pc = b;
                } else {
                    continue;
                }
                if (!triangle_collapse_preserves_plane(
                        mesh.vertices[u], mesh.vertices[v],
                        mesh.vertices[pb], mesh.vertices[pc],
                        axis, 0.9f, plane_tol)) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                continue;
            }
            rep[u] = v;
            if (face_head[u] != kNoEntry) {
                if (face_head[v] == kNoEntry) {
                    face_head[v] = face_head[u];
                    face_tail[v] = face_tail[u];
                } else {
                    entry_next[face_tail[v]] = face_head[u];
                    face_tail[v] = face_tail[u];
                }
                face_head[u] = kNoEntry;
                face_tail[u] = kNoEntry;
            }
            ++collapses;
        }

        if (collapses == 0u) {
            return 0u;
        }

        const bool has_page = mesh.face_page.size() == nf;
        std::size_t write = 0u;
        for (std::size_t i = 0; i < nf; ++i) {
            const auto& f = mesh.faces[i];
            const std::uint32_t a = find_rep(f.x);
            const std::uint32_t b = find_rep(f.y);
            const std::uint32_t c = find_rep(f.z);
            if (a == b || b == c || c == a) {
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

        // Compact unused vertices and synchronized attributes.
        constexpr std::uint32_t kInvalid = std::numeric_limits<std::uint32_t>::max();
        std::vector<std::uint32_t> remap(nv, kInvalid);
        for (const auto& f : mesh.faces) {
            remap[f.x] = 0u;
            remap[f.y] = 0u;
            remap[f.z] = 0u;
        }
        std::uint32_t out_nv = 0u;
        for (std::size_t i = 0; i < nv; ++i) {
            if (remap[i] != kInvalid) {
                remap[i] = out_nv++;
            }
        }
        const bool has_normals = mesh.normals.size() == nv;
        const bool has_colors = mesh.colors.size() == nv;
        const bool has_uvs = mesh.uvs.size() == nv;
        std::vector<glm::vec3> new_v(out_nv);
        std::vector<glm::vec3> new_n(has_normals ? out_nv : 0u);
        std::vector<glm::u8vec3> new_c(has_colors ? out_nv : 0u);
        std::vector<glm::vec2> new_u(has_uvs ? out_nv : 0u);
        for (std::size_t i = 0; i < nv; ++i) {
            if (remap[i] == kInvalid) {
                continue;
            }
            new_v[remap[i]] = mesh.vertices[i];
            if (has_normals) {
                new_n[remap[i]] = mesh.normals[i];
            }
            if (has_colors) {
                new_c[remap[i]] = mesh.colors[i];
            }
            if (has_uvs) {
                new_u[remap[i]] = mesh.uvs[i];
            }
        }
        for (auto& f : mesh.faces) {
            f.x = remap[f.x];
            f.y = remap[f.y];
            f.z = remap[f.z];
        }
        mesh.vertices = std::move(new_v);
        if (has_normals) {
            mesh.normals = std::move(new_n);
        }
        if (has_colors) {
            mesh.colors = std::move(new_c);
        }
        if (has_uvs) {
            mesh.uvs = std::move(new_u);
        }
        return collapses;
    }

    std::expected<float, std::string> simplify_mesh_local_origin(
        TriangleMesh& mesh,
        const std::size_t target_faces,
        const float target_error,
        const std::span<const std::uint8_t> vertex_locks,
        const bool prune_islands) {
        if (!std::isfinite(target_error) || target_error < 0.0f) {
            return std::unexpected("simplify_mesh_local_origin requires finite target_error >= 0");
        }
        if (mesh.faces.empty() || mesh.vertices.empty()) {
            return 0.0f;
        }
        const std::size_t nv = mesh.vertices.size();
        const std::size_t nf = mesh.faces.size();
        if (!vertex_locks.empty() && vertex_locks.size() != nv) {
            return std::unexpected("simplify_mesh_local_origin vertex_locks size mismatch");
        }
        if (nf <= target_faces && !prune_islands) {
            return 0.0f;
        }

        glm::dvec3 origin(0.0);
        for (const auto& v : mesh.vertices) {
            if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
                return std::unexpected("simplify_mesh_local_origin received non-finite vertex position");
            }
            origin += glm::dvec3(v);
        }
        origin /= static_cast<double>(nv);

        std::vector<float> local_pos(nv * 3u);
        for (std::size_t i = 0; i < nv; ++i) {
            const glm::dvec3 rel = glm::dvec3(mesh.vertices[i]) - origin;
            local_pos[i * 3u + 0u] = static_cast<float>(rel.x);
            local_pos[i * 3u + 1u] = static_cast<float>(rel.y);
            local_pos[i * 3u + 2u] = static_cast<float>(rel.z);
        }

        const std::size_t index_count = nf * 3u;
        const std::size_t target_index_count = std::min(target_faces, nf) * 3u;
        std::vector<unsigned int> indices(index_count);
        for (std::size_t i = 0; i < nf; ++i) {
            const auto& f = mesh.faces[i];
            if (f.x >= nv || f.y >= nv || f.z >= nv) {
                return std::unexpected("simplify_mesh_local_origin face index out of bounds");
            }
            indices[i * 3u + 0u] = f.x;
            indices[i * 3u + 1u] = f.y;
            indices[i * 3u + 2u] = f.z;
        }

        const bool has_normals = mesh.normals.size() == nv;
        const bool has_colors = mesh.colors.size() == nv;
        const bool has_uvs = mesh.uvs.size() == nv;

        const unsigned int options = prune_islands ? static_cast<unsigned int>(meshopt_SimplifyPrune) : 0u;
        float result_error = 0.0f;
        std::size_t new_index_count = index_count;

        // Pack optional vertex attributes so meshopt_simplifyWithUpdate updates them seamlessly
        // while honoring per-vertex locks.
        if (has_normals || has_colors || !vertex_locks.empty()) {
            const std::size_t attr_count = has_normals && has_colors ? 6u
                                                                   : (has_normals || has_colors ? 3u : 1u);
            std::vector<float> attrs(nv * attr_count, 0.0f);
            std::vector<float> weights(attr_count, 0.0f);
            std::size_t off = 0u;
            if (has_normals) {
                for (std::size_t i = 0; i < nv; ++i) {
                    attrs[i * attr_count + off + 0u] = mesh.normals[i].x;
                    attrs[i * attr_count + off + 1u] = mesh.normals[i].y;
                    attrs[i * attr_count + off + 2u] = mesh.normals[i].z;
                }
                weights[off + 0u] = 0.1f;
                weights[off + 1u] = 0.1f;
                weights[off + 2u] = 0.1f;
                off += 3u;
            }
            if (has_colors) {
                for (std::size_t i = 0; i < nv; ++i) {
                    attrs[i * attr_count + off + 0u] = static_cast<float>(mesh.colors[i].x) / 255.0f;
                    attrs[i * attr_count + off + 1u] = static_cast<float>(mesh.colors[i].y) / 255.0f;
                    attrs[i * attr_count + off + 2u] = static_cast<float>(mesh.colors[i].z) / 255.0f;
                }
                weights[off + 0u] = 0.05f;
                weights[off + 1u] = 0.05f;
                weights[off + 2u] = 0.05f;
            }

            new_index_count = meshopt_simplifyWithUpdate(
                indices.data(),
                index_count,
                local_pos.data(),
                nv,
                3u * sizeof(float),
                attrs.data(),
                attr_count * sizeof(float),
                weights.data(),
                attr_count,
                vertex_locks.empty() ? nullptr : vertex_locks.data(),
                target_index_count,
                target_error,
                options,
                &result_error);

            off = 0u;
            if (has_normals) {
                for (std::size_t i = 0; i < nv; ++i) {
                    glm::vec3 n(
                        attrs[i * attr_count + off + 0u],
                        attrs[i * attr_count + off + 1u],
                        attrs[i * attr_count + off + 2u]);
                    const float len = glm::length(n);
                    mesh.normals[i] = (len > 1e-6f && std::isfinite(len)) ? (n / len) : glm::vec3(0.0f, 0.0f, 1.0f);
                }
                off += 3u;
            }
            if (has_colors) {
                for (std::size_t i = 0; i < nv; ++i) {
                    const float r = std::clamp(attrs[i * attr_count + off + 0u] * 255.0f, 0.0f, 255.0f);
                    const float g = std::clamp(attrs[i * attr_count + off + 1u] * 255.0f, 0.0f, 255.0f);
                    const float b = std::clamp(attrs[i * attr_count + off + 2u] * 255.0f, 0.0f, 255.0f);
                    mesh.colors[i] = glm::u8vec3(
                        static_cast<std::uint8_t>(std::lround(r)),
                        static_cast<std::uint8_t>(std::lround(g)),
                        static_cast<std::uint8_t>(std::lround(b)));
                }
            }
        } else {
            std::vector<unsigned int> dst(index_count);
            new_index_count = meshopt_simplify(
                dst.data(),
                indices.data(),
                index_count,
                local_pos.data(),
                nv,
                3u * sizeof(float),
                target_index_count,
                target_error,
                options,
                &result_error);
            indices = std::move(dst);
        }

        // Restore global positions before compacting, preserving bit-exact coordinates
        // for locked vertices so cross-tile boundaries never drift by float32 round-trip ULPs.
        const bool has_locks = !vertex_locks.empty();
        for (std::size_t i = 0; i < nv; ++i) {
            if (has_locks && (vertex_locks[i] & meshopt_SimplifyVertex_Lock) != 0u) {
                continue;
            }
            const glm::dvec3 world = origin + glm::dvec3(
                local_pos[i * 3u + 0u],
                local_pos[i * 3u + 1u],
                local_pos[i * 3u + 2u]);
            mesh.vertices[i] = glm::vec3(world);
        }

        indices.resize(new_index_count);
        std::vector<unsigned int> remap(nv, 0u);
        const std::size_t unique_v = meshopt_optimizeVertexFetchRemap(
            remap.data(), indices.data(), new_index_count, nv);

        std::vector<glm::vec3> new_v(unique_v);
        std::vector<glm::vec3> new_n(has_normals ? unique_v : 0u);
        std::vector<glm::u8vec3> new_c(has_colors ? unique_v : 0u);
        std::vector<glm::vec2> new_u(has_uvs ? unique_v : 0u);
        for (std::size_t i = 0; i < nv; ++i) {
            const unsigned int dst = remap[i];
            if (dst == static_cast<unsigned int>(~0u)) {
                continue;
            }
            new_v[dst] = mesh.vertices[i];
            if (has_normals) {
                new_n[dst] = mesh.normals[i];
            }
            if (has_colors) {
                new_c[dst] = mesh.colors[i];
            }
            if (has_uvs) {
                new_u[dst] = mesh.uvs[i];
            }
        }

        const std::size_t new_nf = new_index_count / 3u;
        mesh.faces.resize(new_nf);
        for (std::size_t i = 0; i < new_nf; ++i) {
            mesh.faces[i] = glm::uvec3(
                remap[indices[i * 3u + 0u]],
                remap[indices[i * 3u + 1u]],
                remap[indices[i * 3u + 2u]]);
        }
        mesh.vertices = std::move(new_v);
        if (has_normals) {
            mesh.normals = std::move(new_n);
        }
        if (has_colors) {
            mesh.colors = std::move(new_c);
        }
        if (has_uvs) {
            mesh.uvs = std::move(new_u);
        }
        mesh.face_page.clear();
        return result_error;
    }

    std::expected<float, std::string> simplify_mesh_world_error(
        TriangleMesh& mesh,
        const float max_world_error,
        const std::size_t min_target_faces,
        const std::span<const std::uint8_t> vertex_locks,
        const bool prune_islands) {
        if (!std::isfinite(max_world_error) || max_world_error < 0.0f) {
            return std::unexpected("simplify_mesh_world_error requires finite max_world_error >= 0");
        }
        if (mesh.faces.empty() || mesh.vertices.empty()) {
            return 0.0f;
        }
        const std::size_t nv = mesh.vertices.size();
        glm::dvec3 origin(0.0);
        for (const auto& v : mesh.vertices) {
            if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
                return std::unexpected("simplify_mesh_world_error received non-finite vertex position");
            }
            origin += glm::dvec3(v);
        }
        origin /= static_cast<double>(nv);
        std::vector<float> local_pos(nv * 3u);
        for (std::size_t i = 0; i < nv; ++i) {
            const glm::dvec3 rel = glm::dvec3(mesh.vertices[i]) - origin;
            local_pos[i * 3u + 0u] = static_cast<float>(rel.x);
            local_pos[i * 3u + 1u] = static_cast<float>(rel.y);
            local_pos[i * 3u + 2u] = static_cast<float>(rel.z);
        }
        const float scale = meshopt_simplifyScale(local_pos.data(), nv, 3u * sizeof(float));
        if (!(scale > 1e-6f) || !std::isfinite(scale)) {
            return 0.0f;
        }
        const float rel_error = std::clamp(max_world_error / scale, 1e-6f, 0.5f);
        return simplify_mesh_local_origin(
            mesh, min_target_faces, rel_error, vertex_locks, prune_islands);
    }

} // namespace geosun::splat::mesh
