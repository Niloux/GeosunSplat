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
#include <unordered_set>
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
        // When `seam_snap_tol_m > 0`, runs a controlled second pass on remaining open-boundary
        // inner-seam vertices from distinct children within `seam_snap_tol_m` (e.g. 1e-4 m) and
        // `dot(n1, n2) >= 0.5`, snapping 1-ULP smooth/normal drift across macro-tile boundaries
        // while keeping outer-perimeter coordinates bit-exact.
        [[nodiscard]] TriangleMesh weld_child_meshes(
            const std::vector<HlodNode>& nodes,
            const std::vector<int>& child_indices,
            const double seam_snap_tol_m = 0.0,
            const double parent_x0 = 0.0,
            const double parent_x1 = 0.0,
            const double parent_y0 = 0.0,
            const double parent_y1 = 0.0,
            const bool has_parent_box = false,
            const bool has_inner_xy_seam = false) {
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
            std::vector<std::uint64_t> vert_child_mask;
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
            if (seam_snap_tol_m > 0.0) {
                vert_child_mask.reserve(total_v);
            }

            std::unordered_map<PosBitKey, std::uint32_t, PosBitKeyHash> weld_head;
            weld_head.reserve(total_v);
            std::vector<std::uint32_t> next_coincident;
            next_coincident.reserve(total_v);

            std::vector<std::uint32_t> local_remap;
            for (std::size_t child_slot = 0u; child_slot < child_indices.size(); ++child_slot) {
                const int ci = child_indices[child_slot];
                const std::uint64_t child_bit =
                    (child_slot < 64u) ? (std::uint64_t{1} << child_slot) : std::uint64_t{0};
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
                        if (seam_snap_tol_m > 0.0) {
                            vert_child_mask.push_back(child_bit);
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
                        if (seam_snap_tol_m > 0.0) {
                            vert_child_mask[matched] |= child_bit;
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

            // Controlled inner-seam tolerance snap pass (e.g. 1e-4 m) on remaining open boundary
            // vertices from distinct children with compatible normals (dot >= 0.5) so 1-ULP
            // smoothing/float drift across macro-tile boundaries welds cleanly in Phase 2.
            if (seam_snap_tol_m > 0.0 && child_indices.size() >= 2u && child_indices.size() <= 64u &&
                !merged.faces.empty() && !merged.vertices.empty()) {
                const std::size_t nv = merged.vertices.size();
                std::vector<std::uint64_t> edges;
                edges.reserve(merged.faces.size() * 3u);
                for (const auto& f : merged.faces) {
                    const std::uint32_t ev[3][2] = {{f.x, f.y}, {f.y, f.z}, {f.z, f.x}};
                    for (int k = 0; k < 3; ++k) {
                        const std::uint32_t lo = std::min(ev[k][0], ev[k][1]);
                        const std::uint32_t hi = std::max(ev[k][0], ev[k][1]);
                        edges.push_back((static_cast<std::uint64_t>(lo) << 32u) | hi);
                    }
                }
                std::sort(edges.begin(), edges.end());
                std::vector<std::uint8_t> is_open(nv, 0u);
                for (std::size_t i = 0u; i < edges.size();) {
                    std::size_t j = i + 1u;
                    while (j < edges.size() && edges[j] == edges[i]) {
                        ++j;
                    }
                    if (j - i == 1u) {
                        const auto a = static_cast<std::uint32_t>(edges[i] >> 32u);
                        const auto b = static_cast<std::uint32_t>(edges[i] & 0xFFFFFFFFu);
                        is_open[a] = 1u;
                        is_open[b] = 1u;
                    }
                    i = j;
                }

                const float px0_f = canonical_zero(static_cast<float>(parent_x0));
                const float px1_f = canonical_zero(static_cast<float>(parent_x1));
                const float py0_f = canonical_zero(static_cast<float>(parent_y0));
                const float py1_f = canonical_zero(static_cast<float>(parent_y1));
                const double xm = 0.5 * (parent_x0 + parent_x1);
                const double ym = 0.5 * (parent_y0 + parent_y1);

                auto on_outer_box = [&](const glm::vec3& v) noexcept -> bool {
                    if (!has_parent_box) {
                        return false;
                    }
                    const float vx = canonical_zero(v.x);
                    const float vy = canonical_zero(v.y);
                    return vx == px0_f || vx == px1_f || vy == py0_f || vy == py1_f;
                };

                std::vector<std::uint32_t> seam_candidates;
                for (std::size_t vi = 0u; vi < nv; ++vi) {
                    if (is_open[vi] == 0u || vert_child_mask[vi] == 0u) {
                        continue;
                    }
                    if (has_inner_xy_seam) {
                        const double vx = static_cast<double>(merged.vertices[vi].x);
                        const double vy = static_cast<double>(merged.vertices[vi].y);
                        if (std::abs(vx - xm) > seam_snap_tol_m && std::abs(vy - ym) > seam_snap_tol_m) {
                            continue;
                        }
                    }
                    seam_candidates.push_back(static_cast<std::uint32_t>(vi));
                }

                // Process vertices sitting on outer parent cut planes FIRST so outer boundary
                // vertices always serve as canonical snap targets (never drifting off outer locks).
                if (seam_candidates.size() >= 2u) {
                    std::stable_sort(
                        seam_candidates.begin(),
                        seam_candidates.end(),
                        [&](const std::uint32_t a, const std::uint32_t b) {
                            const bool oa = on_outer_box(merged.vertices[a]);
                            const bool ob = on_outer_box(merged.vertices[b]);
                            if (oa != ob) {
                                return oa && !ob;
                            }
                            return a < b;
                        });

                    struct QuantCell {
                        std::int64_t x = 0;
                        std::int64_t y = 0;
                        std::int64_t z = 0;
                        bool operator==(const QuantCell&) const = default;
                    };
                    struct QuantCellHash {
                        std::size_t operator()(const QuantCell& c) const noexcept {
                            std::uint64_t h = static_cast<std::uint64_t>(c.x) * 0x9E3779B97F4A7C15ULL;
                            h ^= static_cast<std::uint64_t>(c.y) * 0xBF58476D1CE4E5B9ULL + (h << 6u) + (h >> 2u);
                            h ^= static_cast<std::uint64_t>(c.z) * 0x94D049BB133111EBULL + (h << 6u) + (h >> 2u);
                            return static_cast<std::size_t>(h);
                        }
                    };

                    const double inv_tol = 1.0 / seam_snap_tol_m;
                    const double tol_sq = seam_snap_tol_m * seam_snap_tol_m;
                    std::unordered_map<QuantCell, std::vector<std::uint32_t>, QuantCellHash> cell_reps;
                    cell_reps.reserve(seam_candidates.size());

                    std::vector<std::uint32_t> snap_remap(nv);
                    for (std::size_t i = 0u; i < nv; ++i) {
                        snap_remap[i] = static_cast<std::uint32_t>(i);
                    }
                    std::size_t snapped_count = 0u;

                    for (const std::uint32_t vi : seam_candidates) {
                        const glm::dvec3 p(merged.vertices[vi]);
                        const std::int64_t cx = static_cast<std::int64_t>(std::floor(p.x * inv_tol));
                        const std::int64_t cy = static_cast<std::int64_t>(std::floor(p.y * inv_tol));
                        const std::int64_t cz = static_cast<std::int64_t>(std::floor(p.z * inv_tol));
                        const std::uint64_t my_mask = vert_child_mask[vi];
                        const double n_in_len = all_normals ? glm::length(normal_accum[vi]) : 0.0;
                        const glm::dvec3 n_in_u =
                            (all_normals && n_in_len > 1e-12) ? (normal_accum[vi] / n_in_len) : glm::dvec3(0.0);
                        const glm::dvec2 uv_in =
                            all_uvs ? (uv_accum[vi] / static_cast<double>(uv_count[vi])) : glm::dvec2(0.0);

                        std::uint32_t best_rep = kNoNext;
                        double best_d2 = tol_sq;
                        for (std::int64_t dz = -1; dz <= 1; ++dz) {
                            for (std::int64_t dy = -1; dy <= 1; ++dy) {
                                for (std::int64_t dx = -1; dx <= 1; ++dx) {
                                    const auto it = cell_reps.find(QuantCell{cx + dx, cy + dy, cz + dz});
                                    if (it == cell_reps.end()) {
                                        continue;
                                    }
                                    for (const std::uint32_t rep : it->second) {
                                        if ((vert_child_mask[rep] & my_mask) != 0u) {
                                            continue;
                                        }
                                        const glm::dvec3 d = p - glm::dvec3(merged.vertices[rep]);
                                        const double d2 = glm::dot(d, d);
                                        if (d2 > best_d2) {
                                            continue;
                                        }
                                        if (all_normals) {
                                            const double n_rep_len = glm::length(normal_accum[rep]);
                                            if (n_rep_len > 1e-12 && n_in_len > 1e-12 &&
                                                glm::dot(normal_accum[rep] / n_rep_len, n_in_u) < 0.5) {
                                                continue;
                                            }
                                        }
                                        if (all_uvs) {
                                            const glm::dvec2 rep_uv =
                                                uv_accum[rep] / static_cast<double>(uv_count[rep]);
                                            if (std::abs(uv_in.x - rep_uv.x) > kUvMatchTol ||
                                                std::abs(uv_in.y - rep_uv.y) > kUvMatchTol) {
                                                continue;
                                            }
                                        }
                                        best_d2 = d2;
                                        best_rep = rep;
                                    }
                                }
                            }
                        }

                        if (best_rep != kNoNext) {
                            snap_remap[vi] = best_rep;
                            vert_child_mask[best_rep] |= my_mask;
                            if (all_normals) {
                                normal_accum[best_rep] += normal_accum[vi];
                            }
                            if (all_colors) {
                                color_accum[best_rep] += color_accum[vi];
                                color_count[best_rep] += color_count[vi];
                            }
                            if (all_uvs) {
                                uv_accum[best_rep] += uv_accum[vi];
                                uv_count[best_rep] += uv_count[vi];
                            }
                            ++snapped_count;
                        } else {
                            cell_reps[QuantCell{cx, cy, cz}].push_back(vi);
                        }
                    }

                    if (snapped_count > 0u) {
                        std::size_t write_f = 0u;
                        for (std::size_t fi = 0u; fi < merged.faces.size(); ++fi) {
                            const auto& f = merged.faces[fi];
                            const std::uint32_t a = snap_remap[f.x];
                            const std::uint32_t b = snap_remap[f.y];
                            const std::uint32_t c = snap_remap[f.z];
                            if (a == b || b == c || c == a) {
                                continue;
                            }
                            merged.faces[write_f++] = glm::uvec3(a, b, c);
                        }
                        merged.faces.resize(write_f);

                        std::vector<std::uint32_t> compact(nv, kNoNext);
                        for (const auto& f : merged.faces) {
                            compact[f.x] = 0u;
                            compact[f.y] = 0u;
                            compact[f.z] = 0u;
                        }
                        std::uint32_t next_v = 0u;
                        for (std::size_t i = 0u; i < nv; ++i) {
                            if (compact[i] != kNoNext) {
                                compact[i] = next_v++;
                            }
                        }
                        if (static_cast<std::size_t>(next_v) < nv) {
                            std::vector<glm::vec3> nv_pos(next_v);
                            std::vector<glm::dvec3> nv_nrm(all_normals ? next_v : 0u);
                            std::vector<glm::dvec3> nv_col(all_colors ? next_v : 0u);
                            std::vector<std::uint32_t> nv_col_cnt(all_colors ? next_v : 0u);
                            std::vector<glm::dvec2> nv_uv(all_uvs ? next_v : 0u);
                            std::vector<std::uint32_t> nv_uv_cnt(all_uvs ? next_v : 0u);
                            for (std::size_t i = 0u; i < nv; ++i) {
                                const std::uint32_t dst = compact[i];
                                if (dst == kNoNext) {
                                    continue;
                                }
                                nv_pos[dst] = merged.vertices[i];
                                if (all_normals) nv_nrm[dst] = normal_accum[i];
                                if (all_colors) {
                                    nv_col[dst] = color_accum[i];
                                    nv_col_cnt[dst] = color_count[i];
                                }
                                if (all_uvs) {
                                    nv_uv[dst] = uv_accum[i];
                                    nv_uv_cnt[dst] = uv_count[i];
                                }
                            }
                            for (auto& f : merged.faces) {
                                f.x = compact[f.x];
                                f.y = compact[f.y];
                                f.z = compact[f.z];
                            }
                            merged.vertices.swap(nv_pos);
                            if (all_normals) normal_accum.swap(nv_nrm);
                            if (all_colors) {
                                color_accum.swap(nv_col);
                                color_count.swap(nv_col_cnt);
                            }
                            if (all_uvs) {
                                uv_accum.swap(nv_uv);
                                uv_count.swap(nv_uv_cnt);
                            }
                        }
                    }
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

        // Merges `src` (e.g. a 1-ULP boundary sliver clamped onto an existing cell) into `dst`
        // while preserving bit-exact vertex deduplication and union of locked boundary masks.
        void merge_clipped_cells_in_place(ClippedCell& dst, ClippedCell&& src) {
            if (src.mesh.faces.empty()) {
                return;
            }
            if (dst.mesh.faces.empty()) {
                dst = std::move(src);
                return;
            }
            std::unordered_set<PosBitKey, PosBitKeyHash> locked_positions;
            const bool track_locks =
                (dst.boundary_vertex_mask.size() == dst.mesh.vertices.size()) &&
                (src.boundary_vertex_mask.size() == src.mesh.vertices.size());
            if (track_locks) {
                for (std::size_t i = 0u; i < dst.mesh.vertices.size(); ++i) {
                    if (dst.boundary_vertex_mask[i] != 0u) {
                        const auto& v = dst.mesh.vertices[i];
                        locked_positions.insert(PosBitKey{float_bits(v.x), float_bits(v.y), float_bits(v.z)});
                    }
                }
                for (std::size_t i = 0u; i < src.mesh.vertices.size(); ++i) {
                    if (src.boundary_vertex_mask[i] != 0u) {
                        const auto& v = src.mesh.vertices[i];
                        locked_positions.insert(PosBitKey{float_bits(v.x), float_bits(v.y), float_bits(v.z)});
                    }
                }
            }

            std::vector<HlodNode> pair_nodes(2u);
            pair_nodes[0].mesh = std::move(dst.mesh);
            pair_nodes[1].mesh = std::move(src.mesh);
            const std::vector<int> pair_ids = {0, 1};
            dst.mesh = weld_child_meshes(pair_nodes, pair_ids);
            if (track_locks) {
                dst.boundary_vertex_mask.assign(dst.mesh.vertices.size(), 0u);
                for (std::size_t i = 0u; i < dst.mesh.vertices.size(); ++i) {
                    const auto& v = dst.mesh.vertices[i];
                    if (locked_positions.contains(PosBitKey{float_bits(v.x), float_bits(v.y), float_bits(v.z)})) {
                        dst.boundary_vertex_mask[i] = 1u;
                    }
                }
            } else {
                dst.boundary_vertex_mask.clear();
            }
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
                                             const double py1,
                                             const bool is_xy_merge = true) -> std::expected<int, std::string> {
            if (child_indices.empty()) {
                return std::unexpected("Cannot merge zero HLOD children");
            }
            if (child_indices.size() == 1u) {
                return child_indices[0];
            }

            TriangleMesh merged = weld_child_meshes(
                tree.nodes, child_indices, 1e-4, px0, px1, py0, py1, /*has_parent_box=*/true, is_xy_merge);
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
            parent.has_xy_bounds = true;
            parent.bounds_min = glm::dvec2(px0, py0);
            parent.bounds_max = glm::dvec2(px1, py1);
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
                leaf.has_xy_bounds = true;
                leaf.bounds_min = glm::dvec2(bx0, by0);
                leaf.bounds_max = glm::dvec2(bx1, by1);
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
                leaf.has_xy_bounds = true;
                leaf.bounds_min = glm::dvec2(bx0, by0);
                leaf.bounds_max = glm::dvec2(bx1, by1);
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
                leaf.has_xy_bounds = true;
                leaf.bounds_min = glm::dvec2(bx0, by0);
                leaf.bounds_max = glm::dvec2(bx1, by1);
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
            parent.has_xy_bounds = true;
            parent.bounds_min = glm::dvec2(bx0, by0);
            parent.bounds_max = glm::dvec2(bx1, by1);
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
                auto merged_z = merge_and_simplify_parent(z_children, px0, px1, py0, py1, /*is_xy_merge=*/false);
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

    std::string format_smart3d_macro_id(const std::int32_t mx, const std::int32_t my) {
        return format_macro_id(mx, my);
    }

    std::size_t append_lod_boundary_skirts(
        TriangleMesh& mesh,
        const double x_lo,
        const double x_hi,
        const double y_lo,
        const double y_hi,
        const float skirt_depth) {
        if (mesh.vertices.empty() || mesh.faces.empty() || !(skirt_depth > 0.0f) || !std::isfinite(skirt_depth)) {
            return 0u;
        }
        const double span_x = std::max(0.0, x_hi - x_lo);
        const double span_y = std::max(0.0, y_hi - y_lo);
        const float node_span = static_cast<float>(std::max(span_x, span_y));
        const float max_depth = std::max(0.35f, 0.03f * node_span);
        const float depth = std::clamp(skirt_depth, 0.02f, max_depth);
        const float x_lo_f = canonical_zero(static_cast<float>(x_lo));
        const float x_hi_f = canonical_zero(static_cast<float>(x_hi));
        const float y_lo_f = canonical_zero(static_cast<float>(y_lo));
        const float y_hi_f = canonical_zero(static_cast<float>(y_hi));

        const std::size_t nv = mesh.vertices.size();
        const std::size_t nf = mesh.faces.size();
        const bool has_normals = (mesh.normals.size() == nv);
        const bool has_colors = (mesh.colors.size() == nv);
        const bool has_uvs = (mesh.uvs.size() == nv);
        const bool has_face_page = (mesh.face_page.size() == nf);

        auto boundary_mask_of = [&](const glm::vec3& v) noexcept -> std::uint8_t {
            const float vx = canonical_zero(v.x);
            const float vy = canonical_zero(v.y);
            std::uint8_t m = 0u;
            if (vx == x_lo_f) m |= 1u;
            if (vx == x_hi_f) m |= 2u;
            if (vy == y_lo_f) m |= 4u;
            if (vy == y_hi_f) m |= 8u;
            return m;
        };

        std::vector<std::uint8_t> vmask(nv, 0u);
        for (std::size_t vi = 0; vi < nv; ++vi) {
            vmask[vi] = boundary_mask_of(mesh.vertices[vi]);
        }

        // Count undirected edge incidences by bit-exact position so UV-split seams do not register
        // as open boundary edges; only true open edges lying on one of the 4 outer cut planes get skirts.
        struct PosEdgeKey {
            PosBitKey a;
            PosBitKey b;
            bool operator==(const PosEdgeKey&) const = default;
        };
        struct PosEdgeKeyHash {
            std::size_t operator()(const PosEdgeKey& k) const noexcept {
                PosBitKeyHash h;
                return h(k.a) ^ (h(k.b) * 0x9E3779B97F4A7C15ULL + 0x9E3779B97F4A7C15ULL);
            }
        };
        auto pos_key_of = [&](const std::uint32_t vi) noexcept -> PosBitKey {
            const auto& v = mesh.vertices[vi];
            return PosBitKey{float_bits(v.x), float_bits(v.y), float_bits(v.z)};
        };
        auto pos_less = [](const PosBitKey& a, const PosBitKey& b) noexcept {
            if (a.x != b.x) return a.x < b.x;
            if (a.y != b.y) return a.y < b.y;
            return a.z < b.z;
        };
        auto make_edge_key = [&](const std::uint32_t u, const std::uint32_t v) noexcept -> PosEdgeKey {
            const PosBitKey pu = pos_key_of(u);
            const PosBitKey pv = pos_key_of(v);
            return pos_less(pu, pv) ? PosEdgeKey{pu, pv} : PosEdgeKey{pv, pu};
        };

        std::unordered_map<PosEdgeKey, std::uint32_t, PosEdgeKeyHash> edge_counts;
        struct CandidateBoundaryEdge {
            std::uint32_t u = 0;
            std::uint32_t v = 0;
            std::size_t face_idx = 0;
            PosEdgeKey key;
        };
        std::vector<CandidateBoundaryEdge> candidates;
        candidates.reserve(nf / 16u + 64u);

        for (std::size_t fi = 0; fi < nf; ++fi) {
            const auto& f = mesh.faces[fi];
            const std::uint32_t e[3][2] = {{f.x, f.y}, {f.y, f.z}, {f.z, f.x}};
            for (int k = 0; k < 3; ++k) {
                const std::uint32_t u = e[k][0];
                const std::uint32_t v = e[k][1];
                if ((vmask[u] & vmask[v]) == 0u) {
                    continue;
                }
                const PosEdgeKey key = make_edge_key(u, v);
                ++edge_counts[key];
                candidates.push_back({u, v, fi, key});
            }
        }

        auto inward_offset_for_vertex = [&](const std::uint32_t vi, const std::size_t fi) noexcept -> glm::vec3 {
            glm::vec3 n(0.0f, 0.0f, 1.0f);
            if (has_normals) {
                const float len = glm::length(mesh.normals[vi]);
                if (std::isfinite(len) && len > 1e-6f) {
                    n = mesh.normals[vi] / len;
                }
            } else {
                const auto& f = mesh.faces[fi];
                const glm::vec3 fn = glm::cross(
                    mesh.vertices[f.y] - mesh.vertices[f.x],
                    mesh.vertices[f.z] - mesh.vertices[f.x]);
                const float len = glm::length(fn);
                if (std::isfinite(len) && len > 1e-8f) {
                    n = fn / len;
                }
            }
            return -n * depth;
        };

        std::size_t added_faces = 0u;
        for (const auto& cand : candidates) {
            const auto it = edge_counts.find(cand.key);
            if (it == edge_counts.end() || it->second != 1u) {
                continue;
            }
            const glm::vec3 p_u = mesh.vertices[cand.u];
            const glm::vec3 p_v = mesh.vertices[cand.v];
            if (glm::length(p_v - p_u) <= 1e-6f) {
                continue;
            }
            const glm::vec3 p_u_sk = p_u + inward_offset_for_vertex(cand.u, cand.face_idx);
            const glm::vec3 p_v_sk = p_v + inward_offset_for_vertex(cand.v, cand.face_idx);

            const auto idx_u_sk = static_cast<std::uint32_t>(mesh.vertices.size());
            mesh.vertices.push_back(p_u_sk);
            const auto idx_v_sk = static_cast<std::uint32_t>(mesh.vertices.size());
            mesh.vertices.push_back(p_v_sk);

            if (has_normals) {
                mesh.normals.push_back(mesh.normals[cand.u]);
                mesh.normals.push_back(mesh.normals[cand.v]);
            }
            if (has_colors) {
                mesh.colors.push_back(mesh.colors[cand.u]);
                mesh.colors.push_back(mesh.colors[cand.v]);
            }
            if (has_uvs) {
                mesh.uvs.push_back(mesh.uvs[cand.u]);
                mesh.uvs.push_back(mesh.uvs[cand.v]);
            }

            // Outward-facing skirt quad matching parent edge orientation (u -> v).
            mesh.faces.emplace_back(cand.v, cand.u, idx_u_sk);
            mesh.faces.emplace_back(cand.v, idx_u_sk, idx_v_sk);
            if (has_face_page) {
                const std::int32_t fp = mesh.face_page[cand.face_idx];
                mesh.face_page.push_back(fp);
                mesh.face_page.push_back(fp);
            }
            added_faces += 2u;
        }
        return added_faces;
    }

    void expand_hlod_tree_spheres_to_geometry(HlodTree& tree) {
        if (tree.nodes.empty()) {
            return;
        }
        std::vector<std::uint8_t> visited(tree.nodes.size(), 0u);
        auto expand_dfs = [&](auto&& self, const int node_idx) -> void {
            if (node_idx < 0 || static_cast<std::size_t>(node_idx) >= tree.nodes.size()) {
                return;
            }
            const auto nu = static_cast<std::size_t>(node_idx);
            if (visited[nu] != 0u) {
                return;
            }
            visited[nu] = 1u;
            const std::vector<int> children = tree.nodes[nu].children;
            for (const int ch : children) {
                self(self, ch);
            }
            HlodNode& node = tree.nodes[nu];
            double max_r = node.sphere_radius;
            for (const glm::vec3& v : node.mesh.vertices) {
                const double dist = glm::length(glm::dvec3(v) - node.sphere_center);
                if (std::isfinite(dist) && dist > max_r) {
                    max_r = dist;
                }
            }
            for (const int ch : children) {
                if (ch < 0 || static_cast<std::size_t>(ch) >= tree.nodes.size()) {
                    continue;
                }
                const HlodNode& child = tree.nodes[static_cast<std::size_t>(ch)];
                const double dist = glm::length(child.sphere_center - node.sphere_center) + child.sphere_radius;
                if (std::isfinite(dist) && dist > max_r) {
                    max_r = dist;
                }
            }
            if (max_r > node.sphere_radius) {
                node.sphere_radius = max_r * (1.0 + 1e-12);
            }
        };
        for (const int root_idx : tree.macro_roots) {
            expand_dfs(expand_dfs, root_idx);
        }
        for (std::size_t ni = 0u; ni < tree.nodes.size(); ++ni) {
            if (visited[ni] == 0u) {
                expand_dfs(expand_dfs, static_cast<int>(ni));
            }
        }
    }

    std::expected<HlodTree, std::string> build_single_macro_tile_hlod(
        const TriangleMesh& clipped_macro_mesh,
        const std::int32_t mx,
        const std::int32_t my,
        const float leaf_size_m,
        const int macro_span_cells,
        const SplatMeshSettings& settings,
        const std::stop_token stop) {
        if (stop.stop_requested()) {
            return std::unexpected("Macro-tile HLOD construction cancelled");
        }
        if (clipped_macro_mesh.vertices.empty() || clipped_macro_mesh.faces.empty()) {
            return std::unexpected("build_single_macro_tile_hlod requires a non-empty mesh");
        }
        if (!(leaf_size_m > 0.0f) || !std::isfinite(leaf_size_m) || macro_span_cells <= 0 ||
            (macro_span_cells & (macro_span_cells - 1)) != 0) {
            return std::unexpected("build_single_macro_tile_hlod requires positive leaf_size_m and power-of-2 macro_span_cells");
        }
        if (const auto valid = settings.validate(); !valid) {
            return std::unexpected(valid.error());
        }

        const double leaf_size_d = static_cast<double>(leaf_size_m);
        const std::int32_t base_gx = mx * macro_span_cells;
        const std::int32_t base_gy = my * macro_span_cells;
        const std::size_t max_z_leaf_faces = std::max<std::size_t>(settings.leaf_target_faces * 2u, 60000u);

        auto clipped_res = clip_mesh_to_grid(clipped_macro_mesh, leaf_size_m, max_z_leaf_faces, stop);
        if (!clipped_res) {
            return std::unexpected(clipped_res.error());
        }
        auto& cells = *clipped_res;
        if (cells.empty()) {
            return std::unexpected("Macro-tile clipper returned no non-empty cells");
        }

        HlodTree tree;
        tree.leaf_size_m = leaf_size_m;
        tree.macro_tile_size_m = static_cast<float>(macro_span_cells) * leaf_size_m;

        using Coord2 = std::pair<std::int32_t, std::int32_t>;
        struct CellKey3 {
            std::int32_t gx = 0;
            std::int32_t gy = 0;
            std::int32_t gz = 0;
            auto operator<=>(const CellKey3&) const = default;
        };
        std::map<CellKey3, ClippedCell> merged_cells;
        for (auto& cell : cells) {
            if (cell.mesh.faces.empty()) {
                continue;
            }
            const std::int32_t clamped_gx = std::clamp(cell.gx, base_gx, base_gx + macro_span_cells - 1);
            const std::int32_t clamped_gy = std::clamp(cell.gy, base_gy, base_gy + macro_span_cells - 1);
            cell.gx = clamped_gx;
            cell.gy = clamped_gy;
            const CellKey3 key{clamped_gx, clamped_gy, cell.gz};
            if (auto it = merged_cells.find(key); it != merged_cells.end()) {
                // 1-ULP clamping mapped a boundary sliver onto an existing (gx, gy, gz) cell:
                // merge into the existing cell rather than pushing a duplicate Z-layer entry.
                merge_clipped_cells_in_place(it->second, std::move(cell));
            } else {
                merged_cells.emplace(key, std::move(cell));
            }
        }
        std::map<Coord2, std::vector<ClippedCell>> leaf_columns;
        for (auto& [key, cell] : merged_cells) {
            if (!cell.mesh.faces.empty()) {
                leaf_columns[{key.gx, key.gy}].push_back(std::move(cell));
            }
        }
        if (leaf_columns.empty()) {
            return std::unexpected("Macro-tile contains no leaf columns after clipping");
        }

        auto merge_and_simplify_parent = [&](
                                             const std::vector<int>& child_indices,
                                             const double px0,
                                             const double px1,
                                             const double py0,
                                             const double py1,
                                             const bool is_xy_merge = true) -> std::expected<int, std::string> {
            if (child_indices.empty()) {
                return std::unexpected("Cannot merge zero HLOD children");
            }
            if (child_indices.size() == 1u) {
                return child_indices[0];
            }

            TriangleMesh merged = weld_child_meshes(
                tree.nodes, child_indices, 1e-4, px0, px1, py0, py1, /*has_parent_box=*/true, is_xy_merge);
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
                    const auto retry_res = simplify_mesh_local_origin(
                        merged, target_faces, kSimplifyTargetError, locks, /*prune_islands=*/false);
                    if (!retry_res) {
                        return std::unexpected(retry_res.error());
                    }
                    if (merged.faces.empty()) {
                        return std::unexpected(
                            "Macro-tile HLOD parent simplification produced an empty mesh");
                    }
                }
            }

            const int parent_idx = static_cast<int>(tree.nodes.size());
            HlodNode parent;
            parent.has_xy_bounds = true;
            parent.bounds_min = glm::dvec2(px0, py0);
            parent.bounds_max = glm::dvec2(px1, py1);
            parent.mesh = std::move(merged);
            parent.children = child_indices;
            tree.nodes.push_back(std::move(parent));
            return parent_idx;
        };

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
                return std::unexpected("Macro-tile HLOD construction cancelled");
            }
            const std::size_t nf = cell.mesh.faces.size();
            if (depth >= kMaxXyLeafSubdivDepth ||
                nf <= max_xy_leaf_faces ||
                (bx1 - bx0) < kMinSubLeafSpanM * 2.0 ||
                (by1 - by0) < kMinSubLeafSpanM * 2.0) {
                const int idx = static_cast<int>(tree.nodes.size());
                HlodNode leaf;
                leaf.has_xy_bounds = true;
                leaf.bounds_min = glm::dvec2(bx0, by0);
                leaf.bounds_max = glm::dvec2(bx1, by1);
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
                leaf.has_xy_bounds = true;
                leaf.bounds_min = glm::dvec2(bx0, by0);
                leaf.bounds_max = glm::dvec2(bx1, by1);
                leaf.mesh = std::move(cell.mesh);
                tree.nodes.push_back(std::move(leaf));
                return idx;
            }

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
                leaf.has_xy_bounds = true;
                leaf.bounds_min = glm::dvec2(bx0, by0);
                leaf.bounds_max = glm::dvec2(bx1, by1);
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
            parent.has_xy_bounds = true;
            parent.bounds_min = glm::dvec2(bx0, by0);
            parent.bounds_max = glm::dvec2(bx1, by1);
            parent.mesh = std::move(parent_mesh);
            parent.children = std::move(child_indices);
            tree.nodes.push_back(std::move(parent));
            return parent_idx;
        };

        std::map<Coord2, int> level_grid;
        for (auto& [coord, col_cells] : leaf_columns) {
            if (stop.stop_requested()) {
                return std::unexpected("Macro-tile HLOD construction cancelled");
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
                auto merged_z = merge_and_simplify_parent(z_children, px0, px1, py0, py1, /*is_xy_merge=*/false);
                if (!merged_z) {
                    return std::unexpected(merged_z.error());
                }
                slot_node_idx = *merged_z;
            }
            level_grid[{gx - base_gx, gy - base_gy}] = slot_node_idx;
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
                    return std::unexpected("Macro-tile HLOD construction cancelled");
                }
                if (children.size() == 1u) {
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
            return std::unexpected("Internal error: single macro-tile quadtree did not converge to one root");
        }
        const int root_idx = level_grid.begin()->second;
        const std::string macro_id = format_macro_id(mx, my);
        std::map<int, int> level_counters;
        assign_levels_and_ids(
            tree, root_idx, 0, mx, my, macro_id, level_counters, settings.lod_switch_pixels);
        tree.macro_roots.push_back(root_idx);

        for (std::size_t ni = 0; ni < tree.nodes.size(); ++ni) {
            HlodNode& node = tree.nodes[ni];
            compute_tight_subtree_sphere(
                tree.nodes, static_cast<int>(ni), node.sphere_center, node.sphere_radius);
        }
        return tree;
    }

    std::expected<UpperPyramidPlan, std::string> build_upper_macro_pyramid(
        std::vector<UpperPyramidInput> macro_roots,
        const float macro_tile_size_m,
        const SplatMeshSettings& settings,
        const std::stop_token stop) {
        if (stop.stop_requested()) {
            return std::unexpected("Upper macro-pyramid construction cancelled");
        }
        if (macro_roots.empty()) {
            return std::unexpected("build_upper_macro_pyramid requires at least one macro-tile");
        }
        if (!(macro_tile_size_m > 0.0f) || !std::isfinite(macro_tile_size_m)) {
            return std::unexpected("build_upper_macro_pyramid requires positive macro_tile_size_m");
        }

        UpperPyramidPlan plan;
        if (macro_roots.size() <= 4u) {
            plan.top_roots.reserve(macro_roots.size());
            for (const auto& mr : macro_roots) {
                plan.top_roots.push_back(UpperPyramidRootRef{
                    .id = mr.id,
                    .data_rel_path = mr.data_rel_path,
                    .sphere_center = mr.sphere_center,
                    .sphere_radius = mr.sphere_radius,
                });
            }
            return plan;
        }

        auto merge_spheres = [](const std::vector<std::pair<glm::dvec3, double>>& spheres,
                                const TriangleMesh& extra_mesh,
                                glm::dvec3& out_center,
                                double& out_radius) {
            glm::dvec3 bmin(std::numeric_limits<double>::infinity());
            glm::dvec3 bmax(-std::numeric_limits<double>::infinity());
            for (const auto& [c, r] : spheres) {
                bmin = glm::min(bmin, c - glm::dvec3(r));
                bmax = glm::max(bmax, c + glm::dvec3(r));
            }
            for (const auto& v : extra_mesh.vertices) {
                const glm::dvec3 p(v);
                bmin = glm::min(bmin, p);
                bmax = glm::max(bmax, p);
            }
            out_center = 0.5 * (bmin + bmax);
            double max_r = 1e-6;
            for (const auto& [c, r] : spheres) {
                max_r = std::max(max_r, glm::length(c - out_center) + r);
            }
            for (const auto& v : extra_mesh.vertices) {
                max_r = std::max(max_r, glm::length(glm::dvec3(v) - out_center));
            }
            out_radius = max_r * (1.0 + 1e-12);
        };

        auto format_pyramid_id = [](const int lvl, const std::int32_t gx, const std::int32_t gy) {
            char buf[64];
            std::snprintf(
                buf, sizeof(buf), "Pyramid_L%d_%c%03d_%c%03d",
                lvl,
                gx >= 0 ? '+' : '-', static_cast<int>(gx >= 0 ? gx : -static_cast<std::int64_t>(gx)),
                gy >= 0 ? '+' : '-', static_cast<int>(gy >= 0 ? gy : -static_cast<std::int64_t>(gy)));
            return std::string(buf);
        };

        struct ActiveSlot {
            std::int32_t gx = 0;
            std::int32_t gy = 0;
            std::string id;
            std::string data_rel_path;
            glm::dvec3 sphere_center{0.0};
            double sphere_radius = 0.0;
            TriangleMesh mesh;
        };

        std::int32_t min_mx = macro_roots[0].mx;
        std::int32_t min_my = macro_roots[0].my;
        for (const auto& mr : macro_roots) {
            min_mx = std::min(min_mx, mr.mx);
            min_my = std::min(min_my, mr.my);
        }

        using Coord2 = std::pair<std::int32_t, std::int32_t>;
        std::map<Coord2, ActiveSlot> current_level;
        for (auto& mr : macro_roots) {
            const std::int32_t lx = mr.mx - min_mx;
            const std::int32_t ly = mr.my - min_my;
            current_level[{lx, ly}] = ActiveSlot{
                .gx = lx,
                .gy = ly,
                .id = std::move(mr.id),
                .data_rel_path = std::move(mr.data_rel_path),
                .sphere_center = mr.sphere_center,
                .sphere_radius = mr.sphere_radius,
                .mesh = std::move(mr.mesh),
            };
        }

        const double base_x0 = static_cast<double>(min_mx) * static_cast<double>(macro_tile_size_m);
        const double base_y0 = static_cast<double>(min_my) * static_cast<double>(macro_tile_size_m);
        double cur_cell_m = static_cast<double>(macro_tile_size_m);
        int pyramid_level = 1;

        while (current_level.size() > 4u && pyramid_level <= 32) {
            if (stop.stop_requested()) {
                return std::unexpected("Upper macro-pyramid construction cancelled");
            }
            const double next_cell_m = cur_cell_m * 2.0;
            bool coords_shrunk = false;
            std::map<Coord2, std::vector<ActiveSlot*>> groups;
            for (auto& [coord, slot] : current_level) {
                const std::int32_t nx = coord.first / 2;
                const std::int32_t ny = coord.second / 2;
                if (nx != coord.first || ny != coord.second) {
                    coords_shrunk = true;
                }
                groups[{nx, ny}].push_back(&slot);
            }

            std::map<Coord2, ActiveSlot> next_level;
            for (auto& [pcoord, children] : groups) {
                if (stop.stop_requested()) {
                    return std::unexpected("Upper macro-pyramid construction cancelled");
                }
                if (children.size() == 1u) {
                    ActiveSlot pass = std::move(*children[0]);
                    pass.gx = pcoord.first;
                    pass.gy = pcoord.second;
                    next_level[pcoord] = std::move(pass);
                    continue;
                }

                // Weld 2x2 child meshes, unlocking interior macro-tile seams while locking only
                // the new outer perimeter of the merged 2x2 parent cell.
                std::vector<HlodNode> temp_nodes;
                std::vector<int> temp_indices;
                std::vector<std::string> child_rel_paths;
                std::vector<std::pair<glm::dvec3, double>> child_spheres;
                temp_nodes.reserve(children.size());
                temp_indices.reserve(children.size());
                child_rel_paths.reserve(children.size());
                child_spheres.reserve(children.size());

                for (ActiveSlot* ch : children) {
                    HlodNode hn;
                    hn.mesh = std::move(ch->mesh);
                    temp_indices.push_back(static_cast<int>(temp_nodes.size()));
                    temp_nodes.push_back(std::move(hn));
                    child_rel_paths.push_back(ch->data_rel_path);
                    child_spheres.emplace_back(ch->sphere_center, ch->sphere_radius);
                }

                const double px0 = base_x0 + static_cast<double>(pcoord.first) * next_cell_m;
                const double px1 = px0 + next_cell_m;
                const double py0 = base_y0 + static_cast<double>(pcoord.second) * next_cell_m;
                const double py1 = py0 + next_cell_m;

                TriangleMesh merged = weld_child_meshes(
                    temp_nodes, temp_indices, 1e-4, px0, px1, py0, py1,
                    /*has_parent_box=*/true, /*has_inner_xy_seam=*/true);
                temp_nodes.clear();

                const std::vector<std::uint8_t> locks =
                    build_outer_boundary_locks(merged, px0, px1, py0, py1);
                const std::size_t target_faces = std::min(
                    settings.leaf_target_faces,
                    std::max<std::size_t>(merged.faces.size() / 2u, 4u));
                if (merged.faces.size() > target_faces) {
                    TriangleMesh attempt = merged;
                    const auto simp = simplify_mesh_local_origin(
                        attempt, target_faces, kSimplifyTargetError, locks, /*prune_islands=*/true);
                    if (!simp) {
                        return std::unexpected(simp.error());
                    }
                    if (!attempt.faces.empty()) {
                        merged = std::move(attempt);
                    } else {
                        const auto retry = simplify_mesh_local_origin(
                            merged, target_faces, kSimplifyTargetError, locks, /*prune_islands=*/false);
                        if (!retry) {
                            return std::unexpected(retry.error());
                        }
                    }
                }

                const std::string pid = format_pyramid_id(pyramid_level, pcoord.first, pcoord.second);
                const std::string rel = pid + ".osgb";
                glm::dvec3 sphere_c(0.0);
                double sphere_r = 0.0;
                merge_spheres(child_spheres, merged, sphere_c, sphere_r);

                UpperPyramidNode up;
                up.node.id = pid;
                up.node.level = 0;
                up.node.macro_x = pcoord.first;
                up.node.macro_y = pcoord.second;
                up.node.local_origin = compute_aabb_center(merged);
                up.node.sphere_center = sphere_c;
                up.node.sphere_radius = sphere_r;
                up.node.switch_px = settings.lod_switch_pixels;
                up.node.has_xy_bounds = true;
                up.node.bounds_min = glm::dvec2(px0, py0);
                up.node.bounds_max = glm::dvec2(px1, py1);
                up.node.mesh = merged;
                up.data_rel_path = rel;
                up.child_rel_paths = std::move(child_rel_paths);
                up.height_above_macro = pyramid_level;
                up.bounds_min = glm::dvec2(px0, py0);
                up.bounds_max = glm::dvec2(px1, py1);
                plan.upper_nodes.push_back(std::move(up));

                next_level[pcoord] = ActiveSlot{
                    .gx = pcoord.first,
                    .gy = pcoord.second,
                    .id = pid,
                    .data_rel_path = rel,
                    .sphere_center = sphere_c,
                    .sphere_radius = sphere_r,
                    .mesh = std::move(merged),
                };
            }

            if (next_level.size() >= current_level.size() && !coords_shrunk) {
                break;
            }
            current_level = std::move(next_level);
            cur_cell_m = next_cell_m;
            ++pyramid_level;
        }

        plan.top_roots.reserve(current_level.size());
        for (const auto& [coord, slot] : current_level) {
            (void)coord;
            plan.top_roots.push_back(UpperPyramidRootRef{
                .id = slot.id,
                .data_rel_path = slot.data_rel_path,
                .sphere_center = slot.sphere_center,
                .sphere_radius = slot.sphere_radius,
            });
        }
        return plan;
    }

} // namespace geosun::splat::mesh
