/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/lod/mesh_clipper.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

#include <glm/glm.hpp>

namespace geosun::splat::mesh {

    namespace {

        struct ClipVertex {
            glm::dvec3 pos{0.0};
            glm::dvec3 normal{0.0, 0.0, 1.0};
            glm::dvec3 color{0.0};
            glm::dvec2 uv{0.0};
        };

        [[nodiscard]] bool is_finite_vec3(const glm::vec3& v) noexcept {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        }

        [[nodiscard]] float canonical_zero(const float v) noexcept {
            return v == 0.0f ? 0.0f : v;
        }

        [[nodiscard]] std::uint32_t float_bits(const float v) noexcept {
            return std::bit_cast<std::uint32_t>(canonical_zero(v));
        }

        [[nodiscard]] bool canonical_less(
            const ClipVertex& a,
            const ClipVertex& b,
            const bool has_colors,
            const bool has_uvs) noexcept {
            for (int k = 0; k < 3; ++k) {
                if (a.pos[k] != b.pos[k]) {
                    return a.pos[k] < b.pos[k];
                }
            }
            for (int k = 0; k < 3; ++k) {
                if (a.normal[k] != b.normal[k]) {
                    return a.normal[k] < b.normal[k];
                }
            }
            if (has_colors) {
                for (int k = 0; k < 3; ++k) {
                    if (a.color[k] != b.color[k]) {
                        return a.color[k] < b.color[k];
                    }
                }
            }
            if (has_uvs) {
                for (int k = 0; k < 2; ++k) {
                    if (a.uv[k] != b.uv[k]) {
                        return a.uv[k] < b.uv[k];
                    }
                }
            }
            return false;
        }

        // Exact ordered-endpoint intersection so adjacent triangles sharing edge (a, b) produce
        // bit-identical position, normal, color, and uv regardless of traversal winding.
        [[nodiscard]] ClipVertex intersect_edge_plane(
            const ClipVertex& a,
            const ClipVertex& b,
            const int axis,
            const double plane_val,
            const bool has_colors,
            const bool has_uvs) noexcept {
            const bool a_first = canonical_less(a, b, has_colors, has_uvs);
            const ClipVertex& lo = a_first ? a : b;
            const ClipVertex& hi = a_first ? b : a;
            const double denom = hi.pos[axis] - lo.pos[axis];
            const double t = (denom != 0.0)
                                 ? std::clamp((plane_val - lo.pos[axis]) / denom, 0.0, 1.0)
                                 : 0.0;

            ClipVertex out;
            out.pos = lo.pos + t * (hi.pos - lo.pos);
            out.pos[axis] = plane_val;

            const glm::dvec3 n_interp = lo.normal + t * (hi.normal - lo.normal);
            const double n_len = glm::length(n_interp);
            out.normal = (n_len > 1e-12 && std::isfinite(n_len)) ? (n_interp / n_len) : lo.normal;

            if (has_colors) {
                out.color = lo.color + t * (hi.color - lo.color);
            }
            if (has_uvs) {
                out.uv = lo.uv + t * (hi.uv - lo.uv);
            }
            return out;
        }

        // Splits a convex polygon along `coord[axis] == plane_val` using exact double comparisons.
        // Polygons wholly on the plane are routed exclusively to `out_pos` to prevent duplicate faces.
        void split_polygon_against_plane(
            const std::vector<ClipVertex>& poly,
            const int axis,
            const double plane_val,
            const bool has_colors,
            const bool has_uvs,
            std::vector<ClipVertex>& out_neg,
            std::vector<ClipVertex>& out_pos) {
            out_neg.clear();
            out_pos.clear();
            const std::size_t n = poly.size();
            if (n < 3u) {
                return;
            }

            bool has_neg = false;
            bool has_pos = false;
            for (const auto& v : poly) {
                const double d = v.pos[axis] - plane_val;
                if (d < 0.0) {
                    has_neg = true;
                } else if (d > 0.0) {
                    has_pos = true;
                }
            }

            if (!has_neg) {
                out_pos = poly;
                return;
            }
            if (!has_pos) {
                out_neg = poly;
                return;
            }

            out_neg.reserve(n + 1u);
            out_pos.reserve(n + 1u);

            for (std::size_t i = 0; i < n; ++i) {
                const ClipVertex& cur = poly[i];
                const ClipVertex& nxt = poly[(i + 1u) % n];
                const double d_cur = cur.pos[axis] - plane_val;
                const double d_nxt = nxt.pos[axis] - plane_val;

                if (d_cur <= 0.0) {
                    out_neg.push_back(cur);
                }
                if (d_cur >= 0.0) {
                    out_pos.push_back(cur);
                }

                if ((d_cur < 0.0 && d_nxt > 0.0) || (d_cur > 0.0 && d_nxt < 0.0)) {
                    const ClipVertex hit = intersect_edge_plane(
                        cur, nxt, axis, plane_val, has_colors, has_uvs);
                    out_neg.push_back(hit);
                    out_pos.push_back(hit);
                }
            }

            if (out_neg.size() < 3u) {
                out_neg.clear();
            }
            if (out_pos.size() < 3u) {
                out_pos.clear();
            }
        }

        // Exact integer grid range covering [lo_val, hi_val] with half-open upper ownership so
        // values sitting strictly on k * cell_size map deterministically without division drift.
        [[nodiscard]] bool compute_grid_range(
            const double lo_val,
            const double hi_val,
            const double cell_size,
            std::int32_t& out_lo,
            std::int32_t& out_hi) noexcept {
            const double raw_lo = std::floor(lo_val / cell_size);
            const double raw_hi = std::floor(hi_val / cell_size);
            constexpr double kMinIdx = static_cast<double>(std::numeric_limits<std::int32_t>::min() + 2);
            constexpr double kMaxIdx = static_cast<double>(std::numeric_limits<std::int32_t>::max() - 2);
            if (!std::isfinite(raw_lo) || !std::isfinite(raw_hi) ||
                raw_lo < kMinIdx || raw_hi > kMaxIdx) {
                return false;
            }
            std::int64_t g_lo = static_cast<std::int64_t>(raw_lo);
            std::int64_t g_hi = static_cast<std::int64_t>(raw_hi);

            while (static_cast<double>(g_lo) * cell_size > lo_val) {
                --g_lo;
            }
            while (static_cast<double>(g_lo + 1) * cell_size <= lo_val) {
                ++g_lo;
            }
            while (static_cast<double>(g_hi) * cell_size >= hi_val && g_hi > g_lo) {
                --g_hi;
            }
            while (static_cast<double>(g_hi + 1) * cell_size < hi_val) {
                ++g_hi;
            }
            if (g_lo < std::numeric_limits<std::int32_t>::min() + 1 ||
                g_hi > std::numeric_limits<std::int32_t>::max() - 1) {
                return false;
            }
            out_lo = static_cast<std::int32_t>(g_lo);
            out_hi = static_cast<std::int32_t>(g_hi);
            return true;
        }

        struct CellVertexKey {
            std::uint32_t px = 0;
            std::uint32_t py = 0;
            std::uint32_t pz = 0;
            std::uint32_t nx = 0;
            std::uint32_t ny = 0;
            std::uint32_t nz = 0;
            std::uint32_t c_packed = 0;
            std::uint32_t u = 0;
            std::uint32_t v = 0;
            bool operator==(const CellVertexKey&) const = default;
        };

        struct CellVertexKeyHash {
            std::size_t operator()(const CellVertexKey& k) const noexcept {
                std::uint64_t h = (static_cast<std::uint64_t>(k.px) << 32u) | k.py;
                h ^= ((static_cast<std::uint64_t>(k.pz) << 32u) | k.nx) * 0x9E3779B97F4A7C15ULL + (h << 6u) + (h >> 2u);
                h ^= ((static_cast<std::uint64_t>(k.ny) << 32u) | k.nz) * 0xBF58476D1CE4E5B9ULL + (h << 6u) + (h >> 2u);
                h ^= ((static_cast<std::uint64_t>(k.c_packed) << 32u) | k.u) * 0x94D049BB133111EBULL + (h << 6u) + (h >> 2u);
                h ^= static_cast<std::uint64_t>(k.v) * 0xD6E8FEB86659FD93ULL + (h << 6u) + (h >> 2u);
                return static_cast<std::size_t>(h);
            }
        };

        struct CellBuilder {
            ClippedCell cell;
            std::unordered_map<CellVertexKey, std::uint32_t, CellVertexKeyHash> dedup;
            bool has_colors = false;
            bool has_uvs = false;
            bool has_face_page = false;
            bool check_z_bounds = false;
            float x_lo_f = 0.0f;
            float x_hi_f = 0.0f;
            float y_lo_f = 0.0f;
            float y_hi_f = 0.0f;
            float z_lo_f = 0.0f;
            float z_hi_f = 0.0f;

            [[nodiscard]] std::uint32_t get_or_add(const ClipVertex& cv) {
                const glm::vec3 pos(
                    canonical_zero(static_cast<float>(cv.pos.x)),
                    canonical_zero(static_cast<float>(cv.pos.y)),
                    canonical_zero(static_cast<float>(cv.pos.z)));
                const glm::vec3 norm(
                    canonical_zero(static_cast<float>(cv.normal.x)),
                    canonical_zero(static_cast<float>(cv.normal.y)),
                    canonical_zero(static_cast<float>(cv.normal.z)));
                glm::u8vec3 col(0);
                std::uint32_t c_packed = 0u;
                if (has_colors) {
                    col = glm::u8vec3(
                        static_cast<std::uint8_t>(std::clamp(std::lround(cv.color.x), 0L, 255L)),
                        static_cast<std::uint8_t>(std::clamp(std::lround(cv.color.y), 0L, 255L)),
                        static_cast<std::uint8_t>(std::clamp(std::lround(cv.color.z), 0L, 255L)));
                    c_packed = static_cast<std::uint32_t>(col.x) |
                               (static_cast<std::uint32_t>(col.y) << 8u) |
                               (static_cast<std::uint32_t>(col.z) << 16u);
                }
                glm::vec2 uv(0.0f);
                if (has_uvs) {
                    uv = glm::vec2(
                        canonical_zero(static_cast<float>(cv.uv.x)),
                        canonical_zero(static_cast<float>(cv.uv.y)));
                }

                const CellVertexKey key{
                    float_bits(pos.x), float_bits(pos.y), float_bits(pos.z),
                    float_bits(norm.x), float_bits(norm.y), float_bits(norm.z),
                    c_packed,
                    has_uvs ? float_bits(uv.x) : 0u,
                    has_uvs ? float_bits(uv.y) : 0u,
                };

                const auto it = dedup.find(key);
                if (it != dedup.end()) {
                    return it->second;
                }

                const auto idx = static_cast<std::uint32_t>(cell.mesh.vertices.size());
                cell.mesh.vertices.push_back(pos);
                cell.mesh.normals.push_back(norm);
                if (has_colors) {
                    cell.mesh.colors.push_back(col);
                }
                if (has_uvs) {
                    cell.mesh.uvs.push_back(uv);
                }
                bool on_boundary =
                    pos.x == x_lo_f || pos.x == x_hi_f ||
                    pos.y == y_lo_f || pos.y == y_hi_f;
                if (check_z_bounds) {
                    on_boundary = on_boundary || pos.z == z_lo_f || pos.z == z_hi_f;
                }
                cell.boundary_vertex_mask.push_back(on_boundary ? 1u : 0u);
                dedup.emplace(key, idx);
                return idx;
            }

            void add_polygon(const std::vector<ClipVertex>& poly, const std::int32_t page_id) {
                if (poly.size() < 3u) {
                    return;
                }
                const std::uint32_t i0 = get_or_add(poly[0]);
                for (std::size_t k = 1u; k + 1u < poly.size(); ++k) {
                    const std::uint32_t i1 = get_or_add(poly[k]);
                    const std::uint32_t i2 = get_or_add(poly[k + 1u]);
                    if (i0 == i1 || i1 == i2 || i2 == i0) {
                        continue;
                    }
                    cell.mesh.faces.emplace_back(i0, i1, i2);
                    if (has_face_page) {
                        cell.mesh.face_page.push_back(page_id);
                    }
                }
            }
        };

        struct GridKey {
            std::int32_t gx = 0;
            std::int32_t gy = 0;
            std::int32_t gz = 0;
            auto operator<=>(const GridKey&) const = default;
        };

        [[nodiscard]] std::vector<glm::vec3> compute_area_weighted_normals_local(const TriangleMesh& mesh) {
            const std::size_t nv = mesh.vertices.size();
            std::vector<glm::dvec3> accum(nv, glm::dvec3(0.0));
            for (const auto& f : mesh.faces) {
                if (f.x >= nv || f.y >= nv || f.z >= nv) {
                    continue;
                }
                const glm::dvec3 p0(mesh.vertices[f.x]);
                const glm::dvec3 p1(mesh.vertices[f.y]);
                const glm::dvec3 p2(mesh.vertices[f.z]);
                const glm::dvec3 fn = glm::cross(p1 - p0, p2 - p0);
                accum[f.x] += fn;
                accum[f.y] += fn;
                accum[f.z] += fn;
            }
            std::vector<glm::vec3> normals(nv);
            for (std::size_t i = 0; i < nv; ++i) {
                const double len = glm::length(accum[i]);
                if (len > 1e-18 && std::isfinite(len)) {
                    normals[i] = glm::vec3(accum[i] / len);
                } else {
                    normals[i] = glm::vec3(0.0f, 0.0f, 1.0f);
                }
            }
            return normals;
        }

        // Subdivides a single (gx, gy) column along the caller-chosen global uniform Z grid
        // (`kz * z_step`) so adjacent XY columns always agree on Z-cut vertices with zero T-junctions.
        [[nodiscard]] std::expected<std::vector<ClippedCell>, std::string> subdivide_column_z(
            CellBuilder&& col_builder,
            const double z_step,
            const std::stop_token stop) {
            const auto& cm = col_builder.cell.mesh;
            const bool has_colors = col_builder.has_colors;
            const bool has_uvs = col_builder.has_uvs;
            const bool has_page = col_builder.has_face_page;
            const std::int32_t gx = col_builder.cell.gx;
            const std::int32_t gy = col_builder.cell.gy;

            std::map<std::int32_t, CellBuilder> z_cells;
            auto emit_z_poly = [&](const std::int32_t gz, const std::vector<ClipVertex>& poly, const std::int32_t page_id) {
                if (poly.size() < 3u) {
                    return;
                }
                auto [it, inserted] = z_cells.try_emplace(gz);
                CellBuilder& dst = it->second;
                if (inserted) {
                    dst.cell.gx = gx;
                    dst.cell.gy = gy;
                    dst.cell.gz = gz;
                    dst.has_colors = has_colors;
                    dst.has_uvs = has_uvs;
                    dst.has_face_page = has_page;
                    dst.check_z_bounds = true;
                    dst.x_lo_f = col_builder.x_lo_f;
                    dst.x_hi_f = col_builder.x_hi_f;
                    dst.y_lo_f = col_builder.y_lo_f;
                    dst.y_hi_f = col_builder.y_hi_f;
                    dst.z_lo_f = canonical_zero(static_cast<float>(static_cast<double>(gz) * z_step));
                    dst.z_hi_f = canonical_zero(static_cast<float>(static_cast<double>(gz + 1) * z_step));
                }
                dst.add_polygon(poly, page_id);
            };

            std::vector<ClipVertex> cur_poly;
            std::vector<ClipVertex> neg_poly;
            std::vector<ClipVertex> pos_poly;
            cur_poly.reserve(8u);
            neg_poly.reserve(8u);
            pos_poly.reserve(8u);

            for (std::size_t fi = 0; fi < cm.faces.size(); ++fi) {
                if ((fi & 0xFFFu) == 0u && stop.stop_requested()) {
                    return std::unexpected("mesh clipping cancelled");
                }
                const auto& f = cm.faces[fi];
                const std::int32_t page_id = has_page ? cm.face_page[fi] : 0;
                cur_poly.clear();
                double tri_z_min = std::numeric_limits<double>::infinity();
                double tri_z_max = -std::numeric_limits<double>::infinity();
                for (const std::uint32_t vi : {f.x, f.y, f.z}) {
                    ClipVertex cv;
                    cv.pos = glm::dvec3(cm.vertices[vi]);
                    cv.normal = glm::dvec3(cm.normals[vi]);
                    if (has_colors) {
                        cv.color = glm::dvec3(cm.colors[vi]);
                    }
                    if (has_uvs) {
                        cv.uv = glm::dvec2(cm.uvs[vi]);
                    }
                    tri_z_min = std::min(tri_z_min, cv.pos.z);
                    tri_z_max = std::max(tri_z_max, cv.pos.z);
                    cur_poly.push_back(cv);
                }

                std::int32_t gz_lo = 0;
                std::int32_t gz_hi = 0;
                if (!compute_grid_range(tri_z_min, tri_z_max, z_step, gz_lo, gz_hi)) {
                    return std::unexpected("Z-subdivision grid index overflow");
                }
                for (std::int32_t kz = gz_lo + 1; kz <= gz_hi; ++kz) {
                    const double plane_z = static_cast<double>(kz) * z_step;
                    split_polygon_against_plane(
                        cur_poly, 2, plane_z, has_colors, has_uvs, neg_poly, pos_poly);
                    if (!neg_poly.empty()) {
                        emit_z_poly(kz - 1, neg_poly, page_id);
                    }
                    cur_poly.swap(pos_poly);
                    if (cur_poly.empty()) {
                        break;
                    }
                }
                if (!cur_poly.empty()) {
                    emit_z_poly(gz_hi, cur_poly, page_id);
                }
            }

            std::vector<ClippedCell> out;
            out.reserve(z_cells.size());
            for (auto& [gz, zb] : z_cells) {
                (void)gz;
                if (!zb.cell.mesh.faces.empty()) {
                    out.push_back(std::move(zb.cell));
                }
            }
            if (out.empty()) {
                return std::vector<ClippedCell>{std::move(col_builder.cell)};
            }
            return out;
        }

    } // namespace

    std::expected<std::vector<ClippedCell>, std::string> clip_mesh_to_grid(
        const TriangleMesh& seamless_mesh_with_normals,
        const float leaf_size_m,
        const std::size_t max_leaf_faces,
        const std::stop_token stop) {
        if (stop.stop_requested()) {
            return std::unexpected("mesh clipping cancelled");
        }
        if (seamless_mesh_with_normals.vertices.empty() || seamless_mesh_with_normals.faces.empty()) {
            return std::unexpected("clip_mesh_to_grid requires a non-empty mesh");
        }
        if (!(leaf_size_m > 0.0f) || !std::isfinite(leaf_size_m)) {
            return std::unexpected("clip_mesh_to_grid requires finite leaf_size_m > 0");
        }

        const std::size_t nv = seamless_mesh_with_normals.vertices.size();
        const std::size_t nf = seamless_mesh_with_normals.faces.size();
        for (const auto& v : seamless_mesh_with_normals.vertices) {
            if (!is_finite_vec3(v)) {
                return std::unexpected("clip_mesh_to_grid received non-finite vertex position");
            }
        }
        for (const auto& f : seamless_mesh_with_normals.faces) {
            if (f.x >= nv || f.y >= nv || f.z >= nv) {
                return std::unexpected("clip_mesh_to_grid face index out of bounds");
            }
        }

        // Compute area-weighted smooth normals on the full seamless mesh BEFORE splitting.
        std::vector<glm::vec3> computed_normals;
        const std::vector<glm::vec3>* normals_ptr = &seamless_mesh_with_normals.normals;
        if (seamless_mesh_with_normals.normals.size() != nv) {
            computed_normals = compute_area_weighted_normals_local(seamless_mesh_with_normals);
            normals_ptr = &computed_normals;
        }
        const auto& normals = *normals_ptr;

        const bool has_colors = seamless_mesh_with_normals.colors.size() == nv;
        const bool has_uvs = seamless_mesh_with_normals.uvs.size() == nv;
        const bool has_face_page = seamless_mesh_with_normals.face_page.size() == nf;
        const double leaf_size_d = static_cast<double>(leaf_size_m);

        std::map<GridKey, CellBuilder> columns;
        auto emit_xy_poly = [&](const std::int32_t gx,
                                const std::int32_t gy,
                                const std::vector<ClipVertex>& poly,
                                const std::int32_t page_id) {
            if (poly.size() < 3u) {
                return;
            }
            const GridKey key{gx, gy, 0};
            auto [it, inserted] = columns.try_emplace(key);
            CellBuilder& dst = it->second;
            if (inserted) {
                dst.cell.gx = gx;
                dst.cell.gy = gy;
                dst.cell.gz = 0;
                dst.has_colors = has_colors;
                dst.has_uvs = has_uvs;
                dst.has_face_page = has_face_page;
                dst.x_lo_f = canonical_zero(static_cast<float>(static_cast<double>(gx) * leaf_size_d));
                dst.x_hi_f = canonical_zero(static_cast<float>(static_cast<double>(gx + 1) * leaf_size_d));
                dst.y_lo_f = canonical_zero(static_cast<float>(static_cast<double>(gy) * leaf_size_d));
                dst.y_hi_f = canonical_zero(static_cast<float>(static_cast<double>(gy + 1) * leaf_size_d));
            }
            dst.add_polygon(poly, page_id);
        };

        std::vector<ClipVertex> x_cur;
        std::vector<ClipVertex> x_neg;
        std::vector<ClipVertex> x_pos;
        std::vector<ClipVertex> y_cur;
        std::vector<ClipVertex> y_neg;
        std::vector<ClipVertex> y_pos;
        x_cur.reserve(8u);
        x_neg.reserve(8u);
        x_pos.reserve(8u);
        y_cur.reserve(8u);
        y_neg.reserve(8u);
        y_pos.reserve(8u);

        auto clip_poly_y_and_emit = [&](const std::int32_t gx,
                                        const std::vector<ClipVertex>& x_slice,
                                        const std::int32_t page_id) -> std::expected<void, std::string> {
            double y_min = std::numeric_limits<double>::infinity();
            double y_max = -std::numeric_limits<double>::infinity();
            for (const auto& v : x_slice) {
                y_min = std::min(y_min, v.pos.y);
                y_max = std::max(y_max, v.pos.y);
            }
            std::int32_t gy_lo = 0;
            std::int32_t gy_hi = 0;
            if (!compute_grid_range(y_min, y_max, leaf_size_d, gy_lo, gy_hi)) {
                return std::unexpected("clip_mesh_to_grid Y grid index overflow");
            }
            y_cur = x_slice;
            for (std::int32_t ky = gy_lo + 1; ky <= gy_hi; ++ky) {
                const double plane_y = static_cast<double>(ky) * leaf_size_d;
                split_polygon_against_plane(
                    y_cur, 1, plane_y, has_colors, has_uvs, y_neg, y_pos);
                if (!y_neg.empty()) {
                    emit_xy_poly(gx, ky - 1, y_neg, page_id);
                }
                y_cur.swap(y_pos);
                if (y_cur.empty()) {
                    break;
                }
            }
            if (!y_cur.empty()) {
                emit_xy_poly(gx, gy_hi, y_cur, page_id);
            }
            return {};
        };

        for (std::size_t fi = 0; fi < nf; ++fi) {
            if ((fi & 0x3FFFu) == 0u && stop.stop_requested()) {
                return std::unexpected("mesh clipping cancelled");
            }
            const auto& f = seamless_mesh_with_normals.faces[fi];
            if (f.x == f.y || f.y == f.z || f.z == f.x) {
                continue;
            }
            const std::int32_t page_id = has_face_page ? seamless_mesh_with_normals.face_page[fi] : 0;

            x_cur.clear();
            double x_min = std::numeric_limits<double>::infinity();
            double x_max = -std::numeric_limits<double>::infinity();
            for (const std::uint32_t vi : {f.x, f.y, f.z}) {
                ClipVertex cv;
                cv.pos = glm::dvec3(seamless_mesh_with_normals.vertices[vi]);
                const glm::dvec3 n_d(normals[vi]);
                const double n_len = glm::length(n_d);
                cv.normal = (n_len > 1e-12 && std::isfinite(n_len)) ? (n_d / n_len) : glm::dvec3(0.0, 0.0, 1.0);
                if (has_colors) {
                    cv.color = glm::dvec3(seamless_mesh_with_normals.colors[vi]);
                }
                if (has_uvs) {
                    cv.uv = glm::dvec2(seamless_mesh_with_normals.uvs[vi]);
                }
                x_min = std::min(x_min, cv.pos.x);
                x_max = std::max(x_max, cv.pos.x);
                x_cur.push_back(cv);
            }

            std::int32_t gx_lo = 0;
            std::int32_t gx_hi = 0;
            if (!compute_grid_range(x_min, x_max, leaf_size_d, gx_lo, gx_hi)) {
                return std::unexpected("clip_mesh_to_grid X grid index overflow");
            }

            for (std::int32_t kx = gx_lo + 1; kx <= gx_hi; ++kx) {
                const double plane_x = static_cast<double>(kx) * leaf_size_d;
                split_polygon_against_plane(
                    x_cur, 0, plane_x, has_colors, has_uvs, x_neg, x_pos);
                if (!x_neg.empty()) {
                    const auto res = clip_poly_y_and_emit(kx - 1, x_neg, page_id);
                    if (!res) {
                        return std::unexpected(res.error());
                    }
                }
                x_cur.swap(x_pos);
                if (x_cur.empty()) {
                    break;
                }
            }
            if (!x_cur.empty()) {
                const auto res = clip_poly_y_and_emit(gx_hi, x_cur, page_id);
                if (!res) {
                    return std::unexpected(res.error());
                }
            }
        }

        // Determine whether any column exceeds max_leaf_faces. If so, select a single global
        // uniform Z grid (power-of-2 divisor of leaf_size_m, anchored at Z = 0) and apply it to
        // all columns uniformly so adjacent XY columns never develop T-junctions.
        bool enable_global_z = false;
        double global_z_step = leaf_size_d;
        if (max_leaf_faces > 0u) {
            bool any_overflow = false;
            double global_z_min = std::numeric_limits<double>::infinity();
            double global_z_max = -std::numeric_limits<double>::infinity();
            for (const auto& [key, builder] : columns) {
                (void)key;
                if (builder.cell.mesh.faces.empty()) {
                    continue;
                }
                if (builder.cell.mesh.faces.size() > max_leaf_faces) {
                    any_overflow = true;
                }
                for (const auto& v : builder.cell.mesh.vertices) {
                    const double z = static_cast<double>(v.z);
                    global_z_min = std::min(global_z_min, z);
                    global_z_max = std::max(global_z_max, z);
                }
            }
            const double z_span = global_z_max - global_z_min;
            if (any_overflow && z_span > 1e-3) {
                int halve_steps = 0;
                while (z_span / global_z_step < 2.0 && global_z_step > 1e-2 && halve_steps < 8) {
                    global_z_step *= 0.5;
                    ++halve_steps;
                }
                if (z_span / global_z_step >= 1.01) {
                    enable_global_z = true;
                }
            }
        }

        std::vector<ClippedCell> result;
        result.reserve(columns.size());
        for (auto& [key, builder] : columns) {
            (void)key;
            if (stop.stop_requested()) {
                return std::unexpected("mesh clipping cancelled");
            }
            if (builder.cell.mesh.faces.empty()) {
                continue;
            }
            if (enable_global_z) {
                auto z_res = subdivide_column_z(std::move(builder), global_z_step, stop);
                if (!z_res) {
                    return std::unexpected(z_res.error());
                }
                for (auto& zcell : *z_res) {
                    result.push_back(std::move(zcell));
                }
            } else {
                result.push_back(std::move(builder.cell));
            }
        }

        if (result.empty()) {
            return std::unexpected("clip_mesh_to_grid produced no non-empty cells");
        }
        return result;
    }

    std::expected<std::vector<ClippedCell>, std::string> split_mesh_xy_quadrants(
        const TriangleMesh& cell_mesh,
        const double x_lo,
        const double x_hi,
        const double y_lo,
        const double y_hi,
        const std::stop_token stop) {
        if (stop.stop_requested()) {
            return std::unexpected("mesh quadrant split cancelled");
        }
        if (cell_mesh.vertices.empty() || cell_mesh.faces.empty()) {
            return std::unexpected("split_mesh_xy_quadrants requires a non-empty mesh");
        }
        if (!(x_hi > x_lo) || !(y_hi > y_lo) ||
            !std::isfinite(x_lo) || !std::isfinite(x_hi) ||
            !std::isfinite(y_lo) || !std::isfinite(y_hi)) {
            return std::unexpected("split_mesh_xy_quadrants requires valid finite XY bounds");
        }

        const std::size_t nv = cell_mesh.vertices.size();
        const std::size_t nf = cell_mesh.faces.size();
        for (const auto& f : cell_mesh.faces) {
            if (f.x >= nv || f.y >= nv || f.z >= nv) {
                return std::unexpected("split_mesh_xy_quadrants face index out of bounds");
            }
        }
        const bool has_normals = (cell_mesh.normals.size() == nv);
        const bool has_colors = (cell_mesh.colors.size() == nv);
        const bool has_uvs = (cell_mesh.uvs.size() == nv);
        const bool has_face_page = (cell_mesh.face_page.size() == nf);
        std::vector<glm::vec3> computed_normals;
        const std::vector<glm::vec3>* normals_ptr = &cell_mesh.normals;
        if (!has_normals) {
            computed_normals = compute_area_weighted_normals_local(cell_mesh);
            normals_ptr = &computed_normals;
        }
        const auto& normals = *normals_ptr;

        const double xm = 0.5 * (x_lo + x_hi);
        const double ym = 0.5 * (y_lo + y_hi);
        std::array<CellBuilder, 4> quads;
        for (int qy = 0; qy < 2; ++qy) {
            for (int qx = 0; qx < 2; ++qx) {
                CellBuilder& dst = quads[static_cast<std::size_t>(qy * 2 + qx)];
                dst.cell.gx = qx;
                dst.cell.gy = qy;
                dst.cell.gz = 0;
                dst.has_colors = has_colors;
                dst.has_uvs = has_uvs;
                dst.has_face_page = has_face_page;
                dst.x_lo_f = canonical_zero(static_cast<float>(qx == 0 ? x_lo : xm));
                dst.x_hi_f = canonical_zero(static_cast<float>(qx == 0 ? xm : x_hi));
                dst.y_lo_f = canonical_zero(static_cast<float>(qy == 0 ? y_lo : ym));
                dst.y_hi_f = canonical_zero(static_cast<float>(qy == 0 ? ym : y_hi));
            }
        }

        std::vector<ClipVertex> tri_poly;
        std::vector<ClipVertex> x_neg;
        std::vector<ClipVertex> x_pos;
        std::vector<ClipVertex> y_neg;
        std::vector<ClipVertex> y_pos;
        tri_poly.reserve(8u);
        x_neg.reserve(8u);
        x_pos.reserve(8u);
        y_neg.reserve(8u);
        y_pos.reserve(8u);

        auto emit_x_slice = [&](const int qx, const std::vector<ClipVertex>& slice, const std::int32_t page_id) {
            if (slice.size() < 3u) {
                return;
            }
            split_polygon_against_plane(slice, 1, ym, has_colors, has_uvs, y_neg, y_pos);
            if (y_neg.size() >= 3u) {
                quads[static_cast<std::size_t>(qx)].add_polygon(y_neg, page_id);
            }
            if (y_pos.size() >= 3u) {
                quads[static_cast<std::size_t>(2 + qx)].add_polygon(y_pos, page_id);
            }
        };

        for (std::size_t fi = 0; fi < nf; ++fi) {
            if ((fi & 0x3FFFu) == 0u && stop.stop_requested()) {
                return std::unexpected("mesh quadrant split cancelled");
            }
            const auto& f = cell_mesh.faces[fi];
            if (f.x >= nv || f.y >= nv || f.z >= nv) {
                return std::unexpected("split_mesh_xy_quadrants face index out of bounds");
            }
            if (f.x == f.y || f.y == f.z || f.z == f.x) {
                continue;
            }
            const std::int32_t page_id = has_face_page ? cell_mesh.face_page[fi] : 0;
            tri_poly.clear();
            for (const std::uint32_t vi : {f.x, f.y, f.z}) {
                ClipVertex cv;
                cv.pos = glm::dvec3(cell_mesh.vertices[vi]);
                const glm::dvec3 n_d(normals[vi]);
                const double n_len = glm::length(n_d);
                cv.normal = (n_len > 1e-12 && std::isfinite(n_len)) ? (n_d / n_len) : glm::dvec3(0.0, 0.0, 1.0);
                if (has_colors) {
                    cv.color = glm::dvec3(cell_mesh.colors[vi]);
                }
                if (has_uvs) {
                    cv.uv = glm::dvec2(cell_mesh.uvs[vi]);
                }
                tri_poly.push_back(cv);
            }
            split_polygon_against_plane(tri_poly, 0, xm, has_colors, has_uvs, x_neg, x_pos);
            emit_x_slice(0, x_neg, page_id);
            emit_x_slice(1, x_pos, page_id);
        }

        std::vector<ClippedCell> out;
        out.reserve(4u);
        for (auto& qb : quads) {
            if (!qb.cell.mesh.faces.empty()) {
                out.push_back(std::move(qb.cell));
            }
        }
        return out;
    }

    std::expected<ClippedCell, std::string> clip_mesh_to_xy_box(
        const TriangleMesh& halo_mesh_with_normals,
        const double x_lo,
        const double x_hi,
        const double y_lo,
        const double y_hi,
        const std::stop_token stop) {
        if (stop.stop_requested()) {
            return std::unexpected("mesh XY box clip cancelled");
        }
        if (!(x_hi > x_lo) || !(y_hi > y_lo) ||
            !std::isfinite(x_lo) || !std::isfinite(x_hi) ||
            !std::isfinite(y_lo) || !std::isfinite(y_hi)) {
            return std::unexpected("clip_mesh_to_xy_box requires valid finite XY bounds");
        }

        ClippedCell empty_out;
        if (halo_mesh_with_normals.vertices.empty() || halo_mesh_with_normals.faces.empty()) {
            return empty_out;
        }

        const std::size_t nv = halo_mesh_with_normals.vertices.size();
        const std::size_t nf = halo_mesh_with_normals.faces.size();
        for (const auto& f : halo_mesh_with_normals.faces) {
            if (f.x >= nv || f.y >= nv || f.z >= nv) {
                return std::unexpected("clip_mesh_to_xy_box face index out of bounds");
            }
        }
        const bool has_normals = (halo_mesh_with_normals.normals.size() == nv);
        const bool has_colors = (halo_mesh_with_normals.colors.size() == nv);
        const bool has_uvs = (halo_mesh_with_normals.uvs.size() == nv);
        const bool has_face_page = (halo_mesh_with_normals.face_page.size() == nf);
        std::vector<glm::vec3> computed_normals;
        const std::vector<glm::vec3>* normals_ptr = &halo_mesh_with_normals.normals;
        if (!has_normals) {
            computed_normals = compute_area_weighted_normals_local(halo_mesh_with_normals);
            normals_ptr = &computed_normals;
        }
        const auto& normals = *normals_ptr;

        CellBuilder builder;
        builder.has_colors = has_colors;
        builder.has_uvs = has_uvs;
        builder.has_face_page = has_face_page;
        builder.x_lo_f = canonical_zero(static_cast<float>(x_lo));
        builder.x_hi_f = canonical_zero(static_cast<float>(x_hi));
        builder.y_lo_f = canonical_zero(static_cast<float>(y_lo));
        builder.y_hi_f = canonical_zero(static_cast<float>(y_hi));

        std::vector<ClipVertex> poly;
        std::vector<ClipVertex> neg;
        std::vector<ClipVertex> pos;
        poly.reserve(12u);
        neg.reserve(12u);
        pos.reserve(12u);

        for (std::size_t fi = 0; fi < nf; ++fi) {
            if ((fi & 0x3FFFu) == 0u && stop.stop_requested()) {
                return std::unexpected("mesh XY box clip cancelled");
            }
            const auto& f = halo_mesh_with_normals.faces[fi];
            if (f.x >= nv || f.y >= nv || f.z >= nv) {
                return std::unexpected("clip_mesh_to_xy_box face index out of bounds");
            }
            if (f.x == f.y || f.y == f.z || f.z == f.x) {
                continue;
            }
            const glm::vec3& p0 = halo_mesh_with_normals.vertices[f.x];
            const glm::vec3& p1 = halo_mesh_with_normals.vertices[f.y];
            const glm::vec3& p2 = halo_mesh_with_normals.vertices[f.z];
            if (!is_finite_vec3(p0) || !is_finite_vec3(p1) || !is_finite_vec3(p2)) {
                continue;
            }
            const double tx_min = std::min({static_cast<double>(p0.x), static_cast<double>(p1.x), static_cast<double>(p2.x)});
            const double tx_max = std::max({static_cast<double>(p0.x), static_cast<double>(p1.x), static_cast<double>(p2.x)});
            const double ty_min = std::min({static_cast<double>(p0.y), static_cast<double>(p1.y), static_cast<double>(p2.y)});
            const double ty_max = std::max({static_cast<double>(p0.y), static_cast<double>(p1.y), static_cast<double>(p2.y)});
            if (tx_max < x_lo || tx_min > x_hi || ty_max < y_lo || ty_min > y_hi) {
                continue;
            }

            poly.clear();
            for (const std::uint32_t vi : {f.x, f.y, f.z}) {
                ClipVertex cv;
                cv.pos = glm::dvec3(halo_mesh_with_normals.vertices[vi]);
                const glm::dvec3 n_d(normals[vi]);
                const double n_len = glm::length(n_d);
                cv.normal = (n_len > 1e-12 && std::isfinite(n_len)) ? (n_d / n_len) : glm::dvec3(0.0, 0.0, 1.0);
                if (has_colors) {
                    cv.color = glm::dvec3(halo_mesh_with_normals.colors[vi]);
                }
                if (has_uvs) {
                    cv.uv = glm::dvec2(halo_mesh_with_normals.uvs[vi]);
                }
                poly.push_back(cv);
            }

            // Keep x >= x_lo (polygons wholly on x == x_lo stay in out_pos).
            split_polygon_against_plane(poly, 0, x_lo, has_colors, has_uvs, neg, pos);
            if (pos.size() < 3u) continue;
            poly.swap(pos);

            // Keep x <= x_hi (polygons wholly on x == x_hi route to out_pos -> neighbor).
            split_polygon_against_plane(poly, 0, x_hi, has_colors, has_uvs, neg, pos);
            if (neg.size() < 3u) continue;
            poly.swap(neg);

            // Keep y >= y_lo (polygons wholly on y == y_lo stay in out_pos).
            split_polygon_against_plane(poly, 1, y_lo, has_colors, has_uvs, neg, pos);
            if (pos.size() < 3u) continue;
            poly.swap(pos);

            // Keep y <= y_hi (polygons wholly on y == y_hi route to out_pos -> neighbor).
            split_polygon_against_plane(poly, 1, y_hi, has_colors, has_uvs, neg, pos);
            if (neg.size() < 3u) continue;

            const std::int32_t page_id = has_face_page ? halo_mesh_with_normals.face_page[fi] : 0;
            builder.add_polygon(neg, page_id);
        }

        return std::move(builder.cell);
    }

} // namespace geosun::splat::mesh
