/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/geometry/mesh_simplify.hpp"

#include <meshoptimizer.h>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace geosun::splat::mesh {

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

    std::expected<void, std::string> simplify_mesh_absolute_error_indexed(
        const TriangleMesh& mesh,
        const float max_world_error,
        const std::size_t min_target_faces,
        const std::span<const std::uint8_t> vertex_locks,
        const bool prune_islands,
        std::vector<glm::uvec3>& out_faces) {
        const bool is_aliased = (&out_faces == &mesh.faces);
        std::vector<glm::uvec3> aliased_out;
        std::vector<glm::uvec3>& dst_faces = is_aliased ? aliased_out : out_faces;
        if (!is_aliased) {
            out_faces.clear();
        }
        if (!std::isfinite(max_world_error) || max_world_error < 0.0f) {
            return std::unexpected("simplify_mesh_absolute_error_indexed requires finite max_world_error >= 0");
        }
        const std::size_t init_nv = mesh.vertices.size();
        const std::size_t init_nf = mesh.faces.size();
        if (init_nf == 0u) {
            if (is_aliased) {
                out_faces.clear();
            }
            return {};
        }
        if (!vertex_locks.empty() && vertex_locks.size() != init_nv) {
            return std::unexpected("simplify_mesh_absolute_error_indexed vertex_locks size mismatch");
        }
        for (const auto& v : mesh.vertices) {
            if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
                return std::unexpected("simplify_mesh_absolute_error_indexed received non-finite vertex position");
            }
        }
        for (const auto& f : mesh.faces) {
            if (f.x >= init_nv || f.y >= init_nv || f.z >= init_nv) {
                return std::unexpected("simplify_mesh_absolute_error_indexed received out-of-range face vertex index");
            }
        }
        if (init_nf <= min_target_faces || !(max_world_error > 0.0f)) {
            if (!is_aliased) {
                out_faces = mesh.faces;
            }
            return {};
        }

        const unsigned int simp_opts =
            static_cast<unsigned int>(meshopt_SimplifyErrorAbsolute) |
            (prune_islands ? static_cast<unsigned int>(meshopt_SimplifyPrune) : 0u);
        const bool has_caller_locks = !vertex_locks.empty();

        constexpr std::size_t kParallelSpatialThresholdFaces = 500'000u;
        constexpr std::size_t kTargetFacesPerBucket = 150'000u;
        if (init_nf >= kParallelSpatialThresholdFaces) {
            glm::dvec3 bmin(std::numeric_limits<double>::max());
            glm::dvec3 bmax(std::numeric_limits<double>::lowest());
            for (const auto& v : mesh.vertices) {
                const glm::dvec3 p(v);
                bmin = glm::min(bmin, p);
                bmax = glm::max(bmax, p);
            }
            const glm::dvec3 ext = bmax - bmin;
            const std::size_t desired_buckets = std::clamp<std::size_t>(
                init_nf / kTargetFacesPerBucket, 8u, 128u);
            std::array<std::size_t, 3> dims = {1u, 1u, 1u};
            while (dims[0] * dims[1] * dims[2] < desired_buckets) {
                int best_axis = -1;
                double best_step = 1e-6;
                for (int a = 0; a < 3; ++a) {
                    if (dims[a] >= 8u) {
                        continue;
                    }
                    const double step = ext[a] / static_cast<double>(dims[a]);
                    if (step > best_step) {
                        best_step = step;
                        best_axis = a;
                    }
                }
                if (best_axis < 0) {
                    break;
                }
                dims[best_axis] *= 2u;
            }

            const std::size_t num_buckets = dims[0] * dims[1] * dims[2];
            if (num_buckets >= 2u) {
                const glm::dvec3 inv_step(
                    (ext.x > 1e-9) ? (static_cast<double>(dims[0]) / ext.x) : 0.0,
                    (ext.y > 1e-9) ? (static_cast<double>(dims[1]) / ext.y) : 0.0,
                    (ext.z > 1e-9) ? (static_cast<double>(dims[2]) / ext.z) : 0.0);

                std::vector<std::uint16_t> face_bucket(init_nf, 0u);
                tbb::parallel_for(
                    tbb::blocked_range<std::size_t>(0u, init_nf, 16384u),
                    [&](const tbb::blocked_range<std::size_t>& range) {
                        for (std::size_t fi = range.begin(); fi < range.end(); ++fi) {
                            const auto& f = mesh.faces[fi];
                            const glm::dvec3 cen =
                                (glm::dvec3(mesh.vertices[f.x]) +
                                 glm::dvec3(mesh.vertices[f.y]) +
                                 glm::dvec3(mesh.vertices[f.z])) *
                                (1.0 / 3.0);
                            const auto bx = static_cast<std::size_t>(
                                std::clamp<double>((cen.x - bmin.x) * inv_step.x, 0.0, static_cast<double>(dims[0] - 1u)));
                            const auto by = static_cast<std::size_t>(
                                std::clamp<double>((cen.y - bmin.y) * inv_step.y, 0.0, static_cast<double>(dims[1] - 1u)));
                            const auto bz = static_cast<std::size_t>(
                                std::clamp<double>((cen.z - bmin.z) * inv_step.z, 0.0, static_cast<double>(dims[2] - 1u)));
                            face_bucket[fi] = static_cast<std::uint16_t>((bz * dims[1] + by) * dims[0] + bx);
                        }
                    });

                std::vector<std::size_t> bucket_off(num_buckets + 1u, 0u);
                constexpr std::uint16_t kUnassigned = 0xFFFFu;
                constexpr std::uint16_t kSeamVertex = 0xFFFEu;
                std::vector<std::uint16_t> vert_owner(init_nv, kUnassigned);

                for (std::size_t fi = 0; fi < init_nf; ++fi) {
                    const std::uint16_t b = face_bucket[fi];
                    ++bucket_off[static_cast<std::size_t>(b) + 1u];
                    const auto& f = mesh.faces[fi];
                    for (const std::uint32_t v : {f.x, f.y, f.z}) {
                        std::uint16_t& cur = vert_owner[v];
                        if (cur == kUnassigned) {
                            cur = b;
                        } else if (cur != b) {
                            cur = kSeamVertex;
                        }
                    }
                }
                for (std::size_t b = 0; b < num_buckets; ++b) {
                    bucket_off[b + 1u] += bucket_off[b];
                }
                std::vector<std::uint32_t> bucket_faces(init_nf);
                std::vector<std::size_t> write_cur = bucket_off;
                for (std::size_t fi = 0; fi < init_nf; ++fi) {
                    bucket_faces[write_cur[face_bucket[fi]]++] = static_cast<std::uint32_t>(fi);
                }
                std::vector<std::uint16_t>().swap(face_bucket);

                std::vector<std::vector<glm::uvec3>> out_bucket_faces(num_buckets);
                tbb::parallel_for(
                    tbb::blocked_range<std::size_t>(0u, num_buckets, 1u),
                    [&](const tbb::blocked_range<std::size_t>& range) {
                        for (std::size_t b = range.begin(); b < range.end(); ++b) {
                            const std::size_t f_begin = bucket_off[b];
                            const std::size_t f_end = bucket_off[b + 1u];
                            const std::size_t bnf = f_end - f_begin;
                            if (bnf == 0u) {
                                continue;
                            }

                            std::unordered_map<std::uint32_t, std::uint32_t> g2l;
                            g2l.reserve(bnf);
                            std::vector<std::uint32_t> l2g;
                            l2g.reserve(bnf);
                            std::vector<unsigned int> local_idx;
                            local_idx.reserve(bnf * 3u);

                            auto map_v = [&](const std::uint32_t gv) -> std::uint32_t {
                                const auto [it, ins] = g2l.emplace(gv, static_cast<std::uint32_t>(l2g.size()));
                                if (ins) {
                                    l2g.push_back(gv);
                                }
                                return it->second;
                            };

                            for (std::size_t k = f_begin; k < f_end; ++k) {
                                const auto& f = mesh.faces[bucket_faces[k]];
                                local_idx.push_back(map_v(f.x));
                                local_idx.push_back(map_v(f.y));
                                local_idx.push_back(map_v(f.z));
                            }
                            g2l.clear();

                            const std::size_t bnv = l2g.size();
                            glm::dvec3 b_origin(0.0);
                            for (const std::uint32_t gv : l2g) {
                                b_origin += glm::dvec3(mesh.vertices[gv]);
                            }
                            b_origin /= static_cast<double>(bnv);

                            std::vector<float> b_pos(bnv * 3u);
                            std::vector<unsigned char> b_locks(bnv, 0u);
                            for (std::size_t lv = 0; lv < bnv; ++lv) {
                                const std::uint32_t gv = l2g[lv];
                                const glm::dvec3 rel = glm::dvec3(mesh.vertices[gv]) - b_origin;
                                b_pos[lv * 3u + 0u] = static_cast<float>(rel.x);
                                b_pos[lv * 3u + 1u] = static_cast<float>(rel.y);
                                b_pos[lv * 3u + 2u] = static_cast<float>(rel.z);
                                unsigned char lock_flags = 0u;
                                if (vert_owner[gv] == kSeamVertex) {
                                    lock_flags |= static_cast<unsigned char>(meshopt_SimplifyVertex_Lock);
                                }
                                if (has_caller_locks) {
                                    lock_flags |= static_cast<unsigned char>(vertex_locks[gv]);
                                }
                                b_locks[lv] = lock_flags;
                            }
                            // Also lock the 1-ring of inter-bucket seam vertices so no collapse
                            // creates a chord triangle across a jagged spatial-bucket boundary.
                            for (std::size_t t = 0; t < local_idx.size(); t += 3u) {
                                const std::uint32_t la = local_idx[t + 0u];
                                const std::uint32_t lb = local_idx[t + 1u];
                                const std::uint32_t lc = local_idx[t + 2u];
                                if (vert_owner[l2g[la]] == kSeamVertex ||
                                    vert_owner[l2g[lb]] == kSeamVertex ||
                                    vert_owner[l2g[lc]] == kSeamVertex) {
                                    b_locks[la] |= static_cast<unsigned char>(meshopt_SimplifyVertex_Lock);
                                    b_locks[lb] |= static_cast<unsigned char>(meshopt_SimplifyVertex_Lock);
                                    b_locks[lc] |= static_cast<unsigned char>(meshopt_SimplifyVertex_Lock);
                                }
                            }

                            const std::size_t b_target_faces = std::max<std::size_t>(
                                4u, (min_target_faces * bnf) / init_nf);
                            std::vector<unsigned int> dst_idx(local_idx.size());
                            float b_err = 0.0f;
                            const std::size_t new_ic = meshopt_simplifyWithAttributes(
                                dst_idx.data(),
                                local_idx.data(),
                                local_idx.size(),
                                b_pos.data(),
                                bnv,
                                3u * sizeof(float),
                                nullptr,
                                0u,
                                nullptr,
                                0u,
                                b_locks.data(),
                                std::min(b_target_faces, bnf) * 3u,
                                max_world_error,
                                simp_opts,
                                &b_err);

                            const std::size_t new_bnf = new_ic / 3u;
                            auto& out_f = out_bucket_faces[b];
                            out_f.reserve(new_bnf);
                            for (std::size_t t = 0; t < new_bnf; ++t) {
                                const std::uint32_t ga = l2g[dst_idx[t * 3u + 0u]];
                                const std::uint32_t gb = l2g[dst_idx[t * 3u + 1u]];
                                const std::uint32_t gc = l2g[dst_idx[t * 3u + 2u]];
                                if (ga != gb && gb != gc && gc != ga) {
                                    out_f.emplace_back(ga, gb, gc);
                                }
                            }
                        }
                    });

                std::size_t stitched_nf = 0u;
                for (const auto& bf : out_bucket_faces) {
                    stitched_nf += bf.size();
                }
                dst_faces.reserve(stitched_nf);
                for (auto& bf : out_bucket_faces) {
                    dst_faces.insert(dst_faces.end(), bf.begin(), bf.end());
                    std::vector<glm::uvec3>().swap(bf);
                }
                if (is_aliased) {
                    out_faces = std::move(aliased_out);
                }
                return {};
            }
        }

        // Single-bucket direct path for smaller meshes (< 500k faces or degenerate spatial extent).
        glm::dvec3 origin(0.0);
        for (const auto& v : mesh.vertices) {
            origin += glm::dvec3(v);
        }
        origin /= static_cast<double>(init_nv);

        std::vector<float> local_pos(init_nv * 3u);
        for (std::size_t i = 0; i < init_nv; ++i) {
            const glm::dvec3 rel = glm::dvec3(mesh.vertices[i]) - origin;
            local_pos[i * 3u + 0u] = static_cast<float>(rel.x);
            local_pos[i * 3u + 1u] = static_cast<float>(rel.y);
            local_pos[i * 3u + 2u] = static_cast<float>(rel.z);
        }

        const std::size_t index_count = init_nf * 3u;
        std::vector<unsigned int> src_idx(index_count);
        for (std::size_t i = 0; i < init_nf; ++i) {
            const auto& f = mesh.faces[i];
            src_idx[i * 3u + 0u] = f.x;
            src_idx[i * 3u + 1u] = f.y;
            src_idx[i * 3u + 2u] = f.z;
        }
        std::vector<unsigned int> dst_idx(index_count);
        float err = 0.0f;
        const std::size_t new_ic = meshopt_simplifyWithAttributes(
            dst_idx.data(),
            src_idx.data(),
            index_count,
            local_pos.data(),
            init_nv,
            3u * sizeof(float),
            nullptr,
            0u,
            nullptr,
            0u,
            has_caller_locks ? vertex_locks.data() : nullptr,
            std::min(min_target_faces, init_nf) * 3u,
            max_world_error,
            simp_opts,
            &err);

        const std::size_t new_nf = new_ic / 3u;
        dst_faces.reserve(new_nf);
        for (std::size_t t = 0; t < new_nf; ++t) {
            const std::uint32_t ga = dst_idx[t * 3u + 0u];
            const std::uint32_t gb = dst_idx[t * 3u + 1u];
            const std::uint32_t gc = dst_idx[t * 3u + 2u];
            if (ga != gb && gb != gc && gc != ga) {
                dst_faces.emplace_back(ga, gb, gc);
            }
        }
        if (is_aliased) {
            out_faces = std::move(aliased_out);
        }
        return {};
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
        const std::size_t init_nv = mesh.vertices.size();
        const std::size_t init_nf = mesh.faces.size();
        for (const auto& v : mesh.vertices) {
            if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
                return std::unexpected("simplify_mesh_world_error received non-finite vertex position");
            }
        }

        // Stage A: For large raw surfaces (>= 500k faces) without caller locks, run TBB-parallel
        // spatial-bucket QEM simplification with exact seam-vertex locking (preserving original
        // global vertex indices on every inter-bucket boundary so stitching is 100% watertight),
        // followed by Stage B global seamless polish with unlocked seams.
        constexpr std::size_t kParallelSpatialThresholdFaces = 500'000u;
        if (init_nf >= kParallelSpatialThresholdFaces &&
            init_nf > min_target_faces &&
            max_world_error > 0.0f &&
            vertex_locks.empty()) {
            std::vector<glm::uvec3> stage_a_faces;
            auto stage_a_res = simplify_mesh_absolute_error_indexed(
                mesh, max_world_error * 0.75f, min_target_faces, {}, prune_islands, stage_a_faces);
            if (!stage_a_res) {
                return std::unexpected(stage_a_res.error());
            }
            const std::size_t stitched_nf = stage_a_faces.size();
            if (stitched_nf > 0u && stitched_nf < init_nf) {
                constexpr std::uint32_t kUnused = std::numeric_limits<std::uint32_t>::max();
                std::vector<std::uint32_t> remap(init_nv, kUnused);
                const bool has_normals = (mesh.normals.size() == init_nv);
                const bool has_colors = (mesh.colors.size() == init_nv);
                const bool has_uvs = (mesh.uvs.size() == init_nv);

                std::vector<glm::vec3> new_v;
                std::vector<glm::vec3> new_n;
                std::vector<glm::u8vec3> new_c;
                std::vector<glm::vec2> new_u;
                new_v.reserve(std::min(init_nv, stitched_nf));
                if (has_normals) {
                    new_n.reserve(std::min(init_nv, stitched_nf));
                }
                if (has_colors) {
                    new_c.reserve(std::min(init_nv, stitched_nf));
                }
                if (has_uvs) {
                    new_u.reserve(std::min(init_nv, stitched_nf));
                }
                std::vector<glm::uvec3> new_f;
                new_f.reserve(stitched_nf);

                auto remap_v = [&](const std::uint32_t gv) -> std::uint32_t {
                    std::uint32_t& dst = remap[gv];
                    if (dst == kUnused) {
                        dst = static_cast<std::uint32_t>(new_v.size());
                        new_v.push_back(mesh.vertices[gv]);
                        if (has_normals) {
                            new_n.push_back(mesh.normals[gv]);
                        }
                        if (has_colors) {
                            new_c.push_back(mesh.colors[gv]);
                        }
                        if (has_uvs) {
                            new_u.push_back(mesh.uvs[gv]);
                        }
                    }
                    return dst;
                };

                for (const auto& tri : stage_a_faces) {
                    new_f.emplace_back(remap_v(tri.x), remap_v(tri.y), remap_v(tri.z));
                }
                std::vector<glm::uvec3>().swap(stage_a_faces);
                mesh.vertices = std::move(new_v);
                mesh.faces = std::move(new_f);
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
            }
        }

        const std::size_t nv = mesh.vertices.size();
        glm::dvec3 origin(0.0);
        for (const auto& v : mesh.vertices) {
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
