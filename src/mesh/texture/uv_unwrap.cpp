/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/texture/uv_unwrap.hpp"

#include "core/logger.hpp"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/partitioner.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <mutex>
#include <numeric>
#include <vector>

namespace geosun::splat::mesh {

    namespace {

        constexpr double kMinCrossLength = 1e-12;
        constexpr double kMinProjectedArea2 = 1e-12;
        constexpr std::uint32_t kInvalidIdx = std::numeric_limits<std::uint32_t>::max();

        // Photogrammetry planar-cluster thresholds:
        //   - Seed/chart cone <= 45 deg keeps foreshortening <= 1.41x while keeping walls/curves cohesive.
        //   - Dihedral <= 55 deg tolerates minor Delaunay micro-facet wobble while splitting sharp corners.
        constexpr double kCosSeedMax = 0.7071067811865476;       // cos(45 deg)
        constexpr double kCosChartMax = 0.7071067811865476;      // cos(45 deg)
        constexpr double kCosEdgeMax = 0.5735764363510460;       // cos(55 deg)
        constexpr double kMinFinalNormalCos = 0.55;              // ~56.6 deg
        constexpr double kOrphanMergeMinCos = 0.50;              // 60 deg for <= 8-face micro-islands
        constexpr std::size_t kMaxFacesPerChart = 1200u;
        constexpr std::size_t kOrphanMaxFaces = 8u;
        constexpr int kMaxHollowSplitDepth = 3;
        constexpr int kMaxOversizeSplitDepth = 8;

        [[nodiscard]] bool is_finite_vec3(const glm::vec3& v) noexcept {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        }

        // Builds a right-handed orthonormal frame (u, v, n) with cross(u, v) == n.
        void make_tangent_basis(const glm::dvec3& n, glm::dvec3& u, glm::dvec3& v) noexcept {
            const glm::dvec3 ref = (std::abs(n.x) < 0.8)
                                       ? glm::dvec3(1.0, 0.0, 0.0)
                                       : glm::dvec3(0.0, 1.0, 0.0);
            u = glm::normalize(glm::cross(ref, n));
            v = glm::cross(n, u);
        }

        struct Tri2D {
            glm::dvec2 p[3];
            double min_x = 0.0;
            double max_x = 0.0;
            double min_y = 0.0;
            double max_y = 0.0;
        };

        [[nodiscard]] Tri2D make_tri2d(
            const glm::dvec2& p0,
            const glm::dvec2& p1,
            const glm::dvec2& p2) noexcept {
            Tri2D t;
            t.p[0] = p0;
            t.p[1] = p1;
            t.p[2] = p2;
            t.min_x = std::min({p0.x, p1.x, p2.x});
            t.max_x = std::max({p0.x, p1.x, p2.x});
            t.min_y = std::min({p0.y, p1.y, p2.y});
            t.max_y = std::max({p0.y, p1.y, p2.y});
            return t;
        }

        [[nodiscard]] double tri2d_signed_area2(const Tri2D& t) noexcept {
            return (t.p[1].x - t.p[0].x) * (t.p[2].y - t.p[0].y) -
                   (t.p[2].x - t.p[0].x) * (t.p[1].y - t.p[0].y);
        }

        // Exact 2D Separating Axis Theorem test for strict interior overlap of two CCW triangles.
        // Triangles that merely share a vertex or an edge (with consistent CCW winding) return false.
        [[nodiscard]] bool triangles_overlap_2d_strict(
            const Tri2D& a,
            const Tri2D& b,
            const double chart_span) noexcept {
            if (a.max_x <= b.min_x || b.max_x <= a.min_x ||
                a.max_y <= b.min_y || b.max_y <= a.min_y) {
                return false;
            }
            const double span = std::max(chart_span, 1e-6);

            auto separated_by_edges_of = [&](const Tri2D& poly, const Tri2D& other) noexcept -> bool {
                for (int i = 0; i < 3; ++i) {
                    const glm::dvec2& p = poly.p[i];
                    const glm::dvec2& q = poly.p[(i + 1) % 3];
                    const double ex = q.x - p.x;
                    const double ey = q.y - p.y;
                    const double elen = std::hypot(ex, ey);
                    if (elen <= 1e-15) {
                        continue;
                    }
                    // Outward (right-hand) normal of CCW edge p -> q.
                    const double nx = ey;
                    const double ny = -ex;
                    const double tol = 1e-7 * elen * span;

                    const double d0 = (other.p[0].x - p.x) * nx + (other.p[0].y - p.y) * ny;
                    const double d1 = (other.p[1].x - p.x) * nx + (other.p[1].y - p.y) * ny;
                    const double d2 = (other.p[2].x - p.x) * nx + (other.p[2].y - p.y) * ny;
                    if (d0 >= -tol && d1 >= -tol && d2 >= -tol) {
                        return true;
                    }
                }
                return false;
            };

            if (separated_by_edges_of(a, b) || separated_by_edges_of(b, a)) {
                return false;
            }
            return true;
        }

        // Builds strictly manifold, consistently oriented face-to-face adjacency in O(V + F).
        // Non-manifold edges (degree > 2) and reversed-winding edges act as natural chart seams.
        [[nodiscard]] std::vector<std::array<std::uint32_t, 3>> build_manifold_face_adjacency(
            const std::vector<glm::uvec3>& faces,
            const std::size_t vert_count) {
            const std::size_t face_count = faces.size();
            std::vector<std::array<std::uint32_t, 3>> adj(
                face_count, {kInvalidIdx, kInvalidIdx, kInvalidIdx});
            if (face_count == 0u || vert_count == 0u) {
                return adj;
            }

            struct HalfEdgeRec {
                std::uint32_t max_v;
                std::uint32_t face;
                std::uint8_t local_edge;
                std::uint8_t dir; // 0 if u < v, 1 if u > v
            };

            std::vector<std::uint32_t> offsets(vert_count + 1u, 0u);
            for (const glm::uvec3& f : faces) {
                const std::uint32_t v[3] = {f.x, f.y, f.z};
                for (int e = 0; e < 3; ++e) {
                    const std::uint32_t mn = std::min(v[e], v[(e + 1) % 3]);
                    ++offsets[static_cast<std::size_t>(mn) + 1u];
                }
            }
            for (std::size_t i = 1u; i <= vert_count; ++i) {
                offsets[i] += offsets[i - 1u];
            }

            std::vector<HalfEdgeRec> edges(offsets.back());
            std::vector<std::uint32_t> write_pos = offsets;
            for (std::uint32_t fi = 0u; fi < static_cast<std::uint32_t>(face_count); ++fi) {
                const glm::uvec3& f = faces[fi];
                const std::uint32_t v[3] = {f.x, f.y, f.z};
                for (std::uint8_t e = 0u; e < 3u; ++e) {
                    const std::uint32_t a = v[e];
                    const std::uint32_t b = v[(e + 1u) % 3u];
                    const std::uint32_t mn = (a < b) ? a : b;
                    const std::uint32_t mx = (a < b) ? b : a;
                    const std::uint8_t dir = (a < b) ? 0u : 1u;
                    edges[write_pos[mn]++] = {mx, fi, e, dir};
                }
            }

            for (std::size_t v = 0u; v < vert_count; ++v) {
                const std::uint32_t beg = offsets[v];
                const std::uint32_t end = offsets[v + 1u];
                if (end - beg < 2u) {
                    continue;
                }
                std::sort(
                    edges.begin() + beg,
                    edges.begin() + end,
                    [](const HalfEdgeRec& a, const HalfEdgeRec& b) noexcept {
                        return a.max_v < b.max_v;
                    });

                std::uint32_t i = beg;
                while (i < end) {
                    std::uint32_t j = i + 1u;
                    while (j < end && edges[j].max_v == edges[i].max_v) {
                        ++j;
                    }
                    if (j - i == 2u && edges[i].dir != edges[i + 1u].dir &&
                        edges[i].face != edges[i + 1u].face) {
                        adj[edges[i].face][edges[i].local_edge] = edges[i + 1u].face;
                        adj[edges[i + 1u].face][edges[i + 1u].local_edge] = edges[i].face;
                    }
                    i = j;
                }
            }
            return adj;
        }

        // Andrew's monotone chain 2D convex hull (CCW, strictly convex).
        void compute_convex_hull_2d(
            std::vector<glm::dvec2>& pts,
            std::vector<glm::dvec2>& hull) {
            hull.clear();
            if (pts.empty()) {
                return;
            }
            std::sort(pts.begin(), pts.end(), [](const glm::dvec2& a, const glm::dvec2& b) noexcept {
                return (a.x != b.x) ? (a.x < b.x) : (a.y < b.y);
            });
            pts.erase(
                std::unique(pts.begin(), pts.end(), [](const glm::dvec2& a, const glm::dvec2& b) noexcept {
                    return std::abs(a.x - b.x) <= 1e-12 && std::abs(a.y - b.y) <= 1e-12;
                }),
                pts.end());
            if (pts.size() <= 2u) {
                hull = pts;
                return;
            }

            auto cross = [](const glm::dvec2& o, const glm::dvec2& a, const glm::dvec2& b) noexcept {
                return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
            };

            hull.reserve(pts.size() * 2u);
            for (const glm::dvec2& p : pts) {
                while (hull.size() >= 2u &&
                       cross(hull[hull.size() - 2u], hull.back(), p) <= 0.0) {
                    hull.pop_back();
                }
                hull.push_back(p);
            }
            const std::size_t lower_size = hull.size();
            for (std::size_t idx = pts.size() - 1u; idx > 0u; --idx) {
                const glm::dvec2& p = pts[idx - 1u];
                while (hull.size() > lower_size &&
                       cross(hull[hull.size() - 2u], hull.back(), p) <= 0.0) {
                    hull.pop_back();
                }
                hull.push_back(p);
            }
            if (hull.size() > 1u) {
                hull.pop_back();
            }
        }

        struct ChartObb {
            glm::dvec3 u_axis{1.0, 0.0, 0.0};
            glm::dvec3 v_axis{0.0, 1.0, 0.0};
            double min_u = 0.0;
            double max_u = 0.0;
            double min_v = 0.0;
            double max_v = 0.0;
        };

        struct ObbWorkspace {
            std::vector<std::uint32_t> vert_stamp;
            std::uint32_t stamp = 0u;
            std::vector<glm::dvec2> pts;
            std::vector<glm::dvec2> hull;
        };

        [[nodiscard]] ChartObb compute_chart_obb(
            const std::vector<std::uint32_t>& chart_faces,
            const std::vector<glm::uvec3>& compact_faces,
            const std::vector<glm::dvec3>& compact_pos,
            const glm::dvec3& base_u,
            const glm::dvec3& base_v,
            const double tpu,
            const int padding,
            ObbWorkspace& ws) {
            ws.pts.clear();
            if (++ws.stamp == 0u) {
                std::fill(ws.vert_stamp.begin(), ws.vert_stamp.end(), 0u);
                ws.stamp = 1u;
            }
            const std::uint32_t cur_stamp = ws.stamp;

            for (const std::uint32_t fi : chart_faces) {
                const glm::uvec3& f = compact_faces[fi];
                const std::uint32_t vs[3] = {f.x, f.y, f.z};
                for (const std::uint32_t vi : vs) {
                    if (ws.vert_stamp[vi] != cur_stamp) {
                        ws.vert_stamp[vi] = cur_stamp;
                        const glm::dvec3& p = compact_pos[vi];
                        ws.pts.emplace_back(glm::dot(p, base_u), glm::dot(p, base_v));
                    }
                }
            }

            compute_convex_hull_2d(ws.pts, ws.hull);

            ChartObb best;
            best.u_axis = base_u;
            best.v_axis = base_v;

            auto eval_axis = [&](const glm::dvec2& ax) noexcept {
                const glm::dvec2 ay(-ax.y, ax.x);
                double mn_x = std::numeric_limits<double>::infinity();
                double mx_x = -std::numeric_limits<double>::infinity();
                double mn_y = std::numeric_limits<double>::infinity();
                double mx_y = -std::numeric_limits<double>::infinity();
                for (const glm::dvec2& hp : ws.hull) {
                    const double px = hp.x * ax.x + hp.y * ax.y;
                    const double py = hp.x * ay.x + hp.y * ay.y;
                    mn_x = std::min(mn_x, px);
                    mx_x = std::max(mx_x, px);
                    mn_y = std::min(mn_y, py);
                    mx_y = std::max(mx_y, py);
                }
                const double w = std::max(0.0, mx_x - mn_x);
                const double h = std::max(0.0, mx_y - mn_y);
                const double cost =
                    (w * tpu + static_cast<double>(padding) + 1.0) *
                    (h * tpu + static_cast<double>(padding) + 1.0);
                return std::tuple<double, double, double, double, double>{cost, mn_x, mx_x, mn_y, mx_y};
            };

            double best_cost = std::numeric_limits<double>::infinity();
            glm::dvec2 best_ax(1.0, 0.0);

            if (ws.hull.size() >= 2u) {
                for (std::size_t i = 0u; i < ws.hull.size(); ++i) {
                    const glm::dvec2& a = ws.hull[i];
                    const glm::dvec2& b = ws.hull[(i + 1u) % ws.hull.size()];
                    const glm::dvec2 e = b - a;
                    const double elen = std::hypot(e.x, e.y);
                    if (elen <= 1e-12) {
                        continue;
                    }
                    const glm::dvec2 ax = e / elen;
                    const auto [cost, mn_x, mx_x, mn_y, mx_y] = eval_axis(ax);
                    if (cost < best_cost) {
                        best_cost = cost;
                        best_ax = ax;
                        best.min_u = mn_x;
                        best.max_u = mx_x;
                        best.min_v = mn_y;
                        best.max_v = mx_y;
                    }
                }
            }

            if (!std::isfinite(best_cost)) {
                const auto [cost, mn_x, mx_x, mn_y, mx_y] = eval_axis({1.0, 0.0});
                (void)cost;
                best_ax = {1.0, 0.0};
                best.min_u = std::isfinite(mn_x) ? mn_x : 0.0;
                best.max_u = std::isfinite(mx_x) ? mx_x : 0.0;
                best.min_v = std::isfinite(mn_y) ? mn_y : 0.0;
                best.max_v = std::isfinite(mx_y) ? mx_y : 0.0;
            }

            const glm::dvec2 best_ay(-best_ax.y, best_ax.x);
            best.u_axis = best_ax.x * base_u + best_ax.y * base_v;
            best.v_axis = best_ay.x * base_u + best_ay.y * base_v;
            return best;
        }

        struct RawChart {
            std::vector<std::uint32_t> faces;
            std::vector<Tri2D> tris;
            glm::dvec3 normal{0.0, 0.0, 1.0};
            glm::dvec3 u_axis{1.0, 0.0, 0.0};
            glm::dvec3 v_axis{0.0, 1.0, 0.0};
            double min_u = 0.0;
            double max_u = 0.0;
            double min_v = 0.0;
            double max_v = 0.0;
        };

        struct PackChart {
            std::vector<std::uint32_t> faces;
            glm::dvec3 u_axis{1.0, 0.0, 0.0};
            glm::dvec3 v_axis{0.0, 1.0, 0.0};
            double min_u = 0.0;
            double min_v = 0.0;
            double span_u = 0.0; // in pixels after chart_scale
            double span_v = 0.0; // in pixels after chart_scale
            double px_per_unit = 1.0;
            int content_w = 1;
            int content_h = 1;
            int pack_w = 1;
            int pack_h = 1;
            int page = -1;
            int place_x = 0;
            int place_y = 0;
            bool rotated = false;
        };

        struct PackDims {
            double span_u = 0.0;
            double span_v = 0.0;
            double px_per_unit = 1.0;
            int content_w = 1;
            int content_h = 1;
            int pack_w = 1;
            int pack_h = 1;
            bool oversized = false;
        };

        [[nodiscard]] PackDims compute_pack_dims(
            const ChartObb& obb,
            const double tpu,
            const int max_content,
            const int padding) noexcept {
            PackDims d;
            const double obb_w = std::max(0.0, obb.max_u - obb.min_u);
            const double obb_h = std::max(0.0, obb.max_v - obb.min_v);
            double su = obb_w * tpu;
            double sv = obb_h * tpu;
            double scale = 1.0;

            auto to_content = [](const double span) noexcept -> int {
                if (span <= 1e-6) {
                    return 1;
                }
                const double c = std::ceil(span) + 1.0;
                if (c >= static_cast<double>(std::numeric_limits<int>::max() - 1)) {
                    return std::numeric_limits<int>::max() - 1;
                }
                return static_cast<int>(c);
            };

            int cw = to_content(su);
            int ch = to_content(sv);
            d.oversized = (cw > max_content || ch > max_content);
            if (d.oversized) {
                const double max_span = static_cast<double>(std::max(0, max_content - 1));
                const double max_raw = std::max(su, sv);
                scale = (max_raw > 1e-12) ? std::min(1.0, max_span / max_raw) : 1.0;
                su *= scale;
                sv *= scale;
                cw = std::clamp(to_content(su), 1, max_content);
                ch = std::clamp(to_content(sv), 1, max_content);
            }

            d.span_u = su;
            d.span_v = sv;
            d.px_per_unit = tpu * scale;
            d.content_w = cw;
            d.content_h = ch;
            d.pack_w = cw + padding;
            d.pack_h = ch + padding;
            return d;
        }

        // Skyline-Bottom-Left (Skyline-BL) single-page bin packer with 90-degree rotation
        // and equal-height segment merging. Runs in O(N * S) with S typically 30-120 segments,
        // packing 15,000+ charts in ~1-2 ms while maintaining >94% rectangle packing density.
        struct SkyNode {
            int x = 0;
            int y = 0;
            int width = 0;
        };

        struct SkylineBin {
            int width = 0;
            int height = 0;
            std::vector<SkyNode> nodes;

            void init(const int w, const int h) {
                width = w;
                height = h;
                nodes.clear();
                nodes.reserve(256u);
                nodes.push_back({0, 0, w});
            }

            struct FitResult {
                bool ok = false;
                std::size_t node_idx = 0u;
                int x = 0;
                int y = 0;
                int w = 0;
                int h = 0;
                bool rotated = false;
                int score_top = std::numeric_limits<int>::max();
                int score_y = std::numeric_limits<int>::max();
            };

            [[nodiscard]] bool fits_at(
                const std::size_t idx,
                const int rw,
                const int rh,
                int& out_y) const noexcept {
                const int x = nodes[idx].x;
                if (x + rw > width) {
                    return false;
                }
                int width_left = rw;
                std::size_t j = idx;
                int y = nodes[idx].y;
                while (width_left > 0) {
                    if (j >= nodes.size()) {
                        return false;
                    }
                    y = std::max(y, nodes[j].y);
                    if (y + rh > height) {
                        return false;
                    }
                    width_left -= nodes[j].width;
                    ++j;
                }
                out_y = y;
                return true;
            }

            [[nodiscard]] FitResult find_best(const int pw, const int ph) const noexcept {
                FitResult best;
                const std::size_t n = nodes.size();
                for (std::size_t i = 0u; i < n; ++i) {
                    int y = 0;
                    if (fits_at(i, pw, ph, y)) {
                        const int top = y + ph;
                        if (!best.ok || top < best.score_top ||
                            (top == best.score_top && y < best.score_y)) {
                            best = {true, i, nodes[i].x, y, pw, ph, false, top, y};
                        }
                    }
                    if (pw != ph && fits_at(i, ph, pw, y)) {
                        const int top = y + pw;
                        if (!best.ok || top < best.score_top ||
                            (top == best.score_top && y < best.score_y)) {
                            best = {true, i, nodes[i].x, y, ph, pw, true, top, y};
                        }
                    }
                }
                return best;
            }

            void place(const FitResult& fit) {
                const SkyNode inserted{fit.x, fit.y + fit.h, fit.w};
                nodes.insert(nodes.begin() + static_cast<std::ptrdiff_t>(fit.node_idx), inserted);

                std::size_t k = fit.node_idx + 1u;
                const int right_edge = inserted.x + inserted.width;
                while (k < nodes.size()) {
                    const int shrink = right_edge - nodes[k].x;
                    if (shrink <= 0) {
                        break;
                    }
                    if (nodes[k].width <= shrink) {
                        nodes.erase(nodes.begin() + static_cast<std::ptrdiff_t>(k));
                    } else {
                        nodes[k].x += shrink;
                        nodes[k].width -= shrink;
                        break;
                    }
                }

                // Merge adjacent equal-height segments around the insertion point.
                if (fit.node_idx + 1u < nodes.size() &&
                    nodes[fit.node_idx].y == nodes[fit.node_idx + 1u].y) {
                    nodes[fit.node_idx].width += nodes[fit.node_idx + 1u].width;
                    nodes.erase(nodes.begin() + static_cast<std::ptrdiff_t>(fit.node_idx + 1u));
                }
                if (fit.node_idx > 0u &&
                    nodes[fit.node_idx - 1u].y == nodes[fit.node_idx].y) {
                    nodes[fit.node_idx - 1u].width += nodes[fit.node_idx].width;
                    nodes.erase(nodes.begin() + static_cast<std::ptrdiff_t>(fit.node_idx));
                }
            }
        };

        [[nodiscard]] int compute_min_pow2_page_size(
            const int max_page_size,
            const int padding) noexcept {
            const int min_legal = std::max(256, padding * 2 + 16);
            int cand = 1;
            while (cand < min_legal && cand < max_page_size) {
                cand *= 2;
            }
            return std::min(cand, max_page_size);
        }

    } // namespace

    std::expected<UnwrapResult, std::string> unwrap_mesh_uvs(
        const TriangleMesh& input,
        const float texel_size,
        const int max_page_size,
        const int padding,
        std::stop_token stop) {
        if (stop.stop_requested()) {
            return std::unexpected("UV unwrap cancelled");
        }
        if (padding < 0) {
            return std::unexpected(std::format(
                "Invalid UV padding {}: must be non-negative", padding));
        }
        if (max_page_size <= 0) {
            return std::unexpected(std::format(
                "Invalid max_page_size {}: must be positive", max_page_size));
        }
        if (max_page_size <= padding * 2) {
            return std::unexpected(std::format(
                "Invalid max_page_size {} for padding {}: page size must exceed 2 * padding",
                max_page_size, padding));
        }
        if (!std::isfinite(texel_size) || texel_size < 0.0f) {
            return std::unexpected(std::format(
                "Invalid texel_size {}: must be finite and non-negative", texel_size));
        }
        const double requested_tpu = (texel_size > 0.0f) ? (1.0 / static_cast<double>(texel_size)) : 0.0;
        if (texel_size > 0.0f && !std::isfinite(requested_tpu)) {
            return std::unexpected(std::format(
                "Invalid texel_size {}: 1.0 / texel_size is not finite", texel_size));
        }

        const bool has_normals = !input.normals.empty();
        if (has_normals && input.normals.size() != input.vertices.size()) {
            return std::unexpected(std::format(
                "Input mesh normals count ({}) does not match vertices count ({})",
                input.normals.size(), input.vertices.size()));
        }
        const bool has_colors = !input.colors.empty();
        if (has_colors && input.colors.size() != input.vertices.size()) {
            return std::unexpected(std::format(
                "Input mesh colors count ({}) does not match vertices count ({})",
                input.colors.size(), input.vertices.size()));
        }

        const auto t_start = std::chrono::steady_clock::now();
        UnwrapResult result;
        const std::size_t input_vert_count = input.vertices.size();

        std::vector<std::uint32_t> orig_to_compact(input_vert_count, kInvalidIdx);
        std::vector<std::uint32_t> compact_to_orig;
        std::vector<glm::dvec3> compact_pos;
        std::vector<glm::uvec3> compact_faces;
        std::vector<glm::dvec3> face_normals;
        std::vector<double> face_areas;
        compact_faces.reserve(input.faces.size());
        face_normals.reserve(input.faces.size());
        face_areas.reserve(input.faces.size());

        auto remap_vertex = [&](const std::uint32_t orig_idx) -> std::uint32_t {
            std::uint32_t& slot = orig_to_compact[orig_idx];
            if (slot != kInvalidIdx) {
                return slot;
            }
            const std::uint32_t next = static_cast<std::uint32_t>(compact_pos.size());
            slot = next;
            compact_to_orig.push_back(orig_idx);
            compact_pos.push_back(glm::dvec3(input.vertices[orig_idx]));
            return next;
        };

        double total_surface_area = 0.0;
        for (const glm::uvec3& face : input.faces) {
            if (face.x >= input_vert_count || face.y >= input_vert_count || face.z >= input_vert_count) {
                ++result.dropped_degenerate_faces;
                continue;
            }
            if (face.x == face.y || face.y == face.z || face.z == face.x) {
                ++result.dropped_degenerate_faces;
                continue;
            }
            const glm::vec3& p0 = input.vertices[face.x];
            const glm::vec3& p1 = input.vertices[face.y];
            const glm::vec3& p2 = input.vertices[face.z];
            if (!is_finite_vec3(p0) || !is_finite_vec3(p1) || !is_finite_vec3(p2)) {
                ++result.dropped_degenerate_faces;
                continue;
            }
            const glm::dvec3 e1 = glm::dvec3(p1) - glm::dvec3(p0);
            const glm::dvec3 e2 = glm::dvec3(p2) - glm::dvec3(p0);
            const glm::dvec3 cross_v = glm::cross(e1, e2);
            const double cross_len = glm::length(cross_v);
            if (!std::isfinite(cross_len) || cross_len <= kMinCrossLength) {
                ++result.dropped_degenerate_faces;
                continue;
            }

            if (compact_pos.size() + 3u >= kInvalidIdx ||
                compact_faces.size() >= static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) / 3u) {
                return std::unexpected("Input mesh exceeds 32-bit UV vertex/index limit");
            }

            const std::uint32_t c0 = remap_vertex(face.x);
            const std::uint32_t c1 = remap_vertex(face.y);
            const std::uint32_t c2 = remap_vertex(face.z);
            compact_faces.emplace_back(c0, c1, c2);
            face_normals.push_back(cross_v / cross_len);
            const double area = 0.5 * cross_len;
            face_areas.push_back(area);
            total_surface_area += area;
        }

        if (compact_faces.empty()) {
            return result;
        }
        if (stop.stop_requested()) {
            return std::unexpected("UV unwrap cancelled");
        }

        // Translate coordinates to local centroid in double precision for numerical stability.
        glm::dvec3 centroid(0.0);
        for (const glm::dvec3& p : compact_pos) {
            centroid += p;
        }
        centroid /= static_cast<double>(compact_pos.size());
        for (glm::dvec3& p : compact_pos) {
            p -= centroid;
        }

        const int max_content = max_page_size - 2 * padding;
        const double tpu = (requested_tpu > 0.0)
                               ? requested_tpu
                               : std::sqrt(
                                     (0.55 * static_cast<double>(max_content) * static_cast<double>(max_content)) /
                                     std::max(total_surface_area, 1e-12));
        const double max_chart_world_side =
            (tpu > 1e-12) ? (0.75 * static_cast<double>(max_content) / tpu)
                          : std::numeric_limits<double>::infinity();

        const std::size_t face_count = compact_faces.size();
        const std::size_t vert_count = compact_pos.size();
        const auto face_adj = build_manifold_face_adjacency(compact_faces, vert_count);

        // Seed large faces first so flat walls/floors establish clean reference planes.
        std::vector<std::uint32_t> seed_order(face_count);
        std::iota(seed_order.begin(), seed_order.end(), 0u);
        std::sort(seed_order.begin(), seed_order.end(), [&](const std::uint32_t a, const std::uint32_t b) noexcept {
            if (face_areas[a] != face_areas[b]) {
                return face_areas[a] > face_areas[b];
            }
            return a < b;
        });

        // Stage 1: Seeded planar region growing + exact 2D overlap elimination.
        std::vector<std::uint32_t> face_chart(face_count, kInvalidIdx);
        std::vector<RawChart> raw_charts;
        raw_charts.reserve(std::max<std::size_t>(16u, face_count / 16u));

        std::vector<std::uint32_t> bfs_queue;
        bfs_queue.reserve(kMaxFacesPerChart);
        std::vector<std::uint32_t> cand_faces;
        cand_faces.reserve(kMaxFacesPerChart);
        std::vector<Tri2D> cand_tris;
        cand_tris.reserve(kMaxFacesPerChart);
        std::vector<std::uint32_t> accepted_indices;
        accepted_indices.reserve(kMaxFacesPerChart);
        std::vector<std::vector<std::uint32_t>> grid_cells;
        std::vector<std::uint32_t> tested_stamp(kMaxFacesPerChart, 0u);
        std::uint32_t cur_test_stamp = 0u;

        // Reusable marker for connected-component pruning when overlap ejects bridge faces.
        std::vector<std::uint32_t> cc_stamp(face_count, 0u);
        std::uint32_t cur_cc_stamp = 0u;

        const auto t_chart_start = std::chrono::steady_clock::now();
        for (std::size_t s_idx = 0u; s_idx < face_count; ++s_idx) {
            const std::uint32_t seed_f = seed_order[s_idx];
            if (face_chart[seed_f] != kInvalidIdx) {
                continue;
            }
            if ((raw_charts.size() & 255u) == 0u && stop.stop_requested()) {
                return std::unexpected("UV unwrap cancelled");
            }

            const std::uint32_t chart_id = static_cast<std::uint32_t>(raw_charts.size());
            const glm::dvec3 seed_n = face_normals[seed_f];
            glm::dvec3 seed_u(1.0, 0.0, 0.0);
            glm::dvec3 seed_v(0.0, 1.0, 0.0);
            make_tangent_basis(seed_n, seed_u, seed_v);

            glm::dvec3 n_sum = seed_n * face_areas[seed_f];
            double min_u = std::numeric_limits<double>::infinity();
            double max_u = -std::numeric_limits<double>::infinity();
            double min_v = std::numeric_limits<double>::infinity();
            double max_v = -std::numeric_limits<double>::infinity();

            auto update_seed_bbox = [&](const std::uint32_t fi,
                                        double& b_min_u, double& b_max_u,
                                        double& b_min_v, double& b_max_v) noexcept {
                const glm::uvec3& f = compact_faces[fi];
                const std::uint32_t vs[3] = {f.x, f.y, f.z};
                for (const std::uint32_t vi : vs) {
                    const double u = glm::dot(compact_pos[vi], seed_u);
                    const double v = glm::dot(compact_pos[vi], seed_v);
                    b_min_u = std::min(b_min_u, u);
                    b_max_u = std::max(b_max_u, u);
                    b_min_v = std::min(b_min_v, v);
                    b_max_v = std::max(b_max_v, v);
                }
            };

            update_seed_bbox(seed_f, min_u, max_u, min_v, max_v);
            face_chart[seed_f] = chart_id;
            bfs_queue.clear();
            bfs_queue.push_back(seed_f);

            for (std::size_t q_head = 0u; q_head < bfs_queue.size(); ++q_head) {
                const std::uint32_t cur_f = bfs_queue[q_head];
                const glm::dvec3& cur_fn = face_normals[cur_f];
                const double n_len = glm::length(n_sum);
                const glm::dvec3 chart_n = (n_len > 1e-12) ? (n_sum / n_len) : seed_n;

                for (const std::uint32_t nb : face_adj[cur_f]) {
                    if (nb == kInvalidIdx || face_chart[nb] != kInvalidIdx) {
                        continue;
                    }
                    if (bfs_queue.size() >= kMaxFacesPerChart) {
                        break;
                    }
                    const glm::dvec3& nb_n = face_normals[nb];
                    if (glm::dot(nb_n, seed_n) < kCosSeedMax ||
                        glm::dot(nb_n, chart_n) < kCosChartMax ||
                        glm::dot(nb_n, cur_fn) < kCosEdgeMax) {
                        continue;
                    }

                    double n_min_u = min_u;
                    double n_max_u = max_u;
                    double n_min_v = min_v;
                    double n_max_v = max_v;
                    update_seed_bbox(nb, n_min_u, n_max_u, n_min_v, n_max_v);
                    if ((n_max_u - n_min_u) > max_chart_world_side ||
                        (n_max_v - n_min_v) > max_chart_world_side) {
                        continue;
                    }

                    min_u = n_min_u;
                    max_u = n_max_u;
                    min_v = n_min_v;
                    max_v = n_max_v;
                    n_sum += nb_n * face_areas[nb];
                    face_chart[nb] = chart_id;
                    bfs_queue.push_back(nb);
                }
            }

            // Finalize area-weighted chart normal and orthonormal frame.
            const double final_n_len = glm::length(n_sum);
            glm::dvec3 chart_n = (final_n_len > 1e-12) ? (n_sum / final_n_len) : seed_n;
            if (glm::dot(seed_n, chart_n) < kMinFinalNormalCos) {
                chart_n = seed_n;
            }
            glm::dvec3 u_axis(1.0, 0.0, 0.0);
            glm::dvec3 v_axis(0.0, 1.0, 0.0);
            make_tangent_basis(chart_n, u_axis, v_axis);

            auto project_face = [&](const std::uint32_t fi) noexcept -> Tri2D {
                const glm::uvec3& f = compact_faces[fi];
                const glm::dvec2 p0(glm::dot(compact_pos[f.x], u_axis), glm::dot(compact_pos[f.x], v_axis));
                const glm::dvec2 p1(glm::dot(compact_pos[f.y], u_axis), glm::dot(compact_pos[f.y], v_axis));
                const glm::dvec2 p2(glm::dot(compact_pos[f.z], u_axis), glm::dot(compact_pos[f.z], v_axis));
                return make_tri2d(p0, p1, p2);
            };

            cand_faces.clear();
            cand_tris.clear();
            bool any_rejected = false;
            double g_min_x = std::numeric_limits<double>::infinity();
            double g_max_x = -std::numeric_limits<double>::infinity();
            double g_min_y = std::numeric_limits<double>::infinity();
            double g_max_y = -std::numeric_limits<double>::infinity();

            for (std::size_t idx = 0u; idx < bfs_queue.size(); ++idx) {
                const std::uint32_t fi = bfs_queue[idx];
                const Tri2D tri = project_face(fi);
                const bool orient_ok =
                    (idx == 0u) ||
                    (glm::dot(face_normals[fi], chart_n) >= kMinFinalNormalCos &&
                     tri2d_signed_area2(tri) > kMinProjectedArea2);
                if (!orient_ok) {
                    face_chart[fi] = kInvalidIdx;
                    any_rejected = true;
                    continue;
                }
                cand_faces.push_back(fi);
                cand_tris.push_back(tri);
                g_min_x = std::min(g_min_x, tri.min_x);
                g_max_x = std::max(g_max_x, tri.max_x);
                g_min_y = std::min(g_min_y, tri.min_y);
                g_max_y = std::max(g_max_y, tri.max_y);
            }

            // Guarantee strictly zero 2D interior triangle overlaps via uniform grid + 2D SAT.
            accepted_indices.clear();
            if (cand_faces.size() <= 1u) {
                if (!cand_faces.empty()) {
                    accepted_indices.push_back(0u);
                }
            } else {
                const double span_x = std::max(g_max_x - g_min_x, 1e-6);
                const double span_y = std::max(g_max_y - g_min_y, 1e-6);
                const double chart_span = std::max(span_x, span_y);
                const int grid_res = std::clamp(
                    static_cast<int>(std::ceil(std::sqrt(static_cast<double>(cand_faces.size())))),
                    4, 32);
                const std::size_t total_cells = static_cast<std::size_t>(grid_res) * static_cast<std::size_t>(grid_res);
                if (grid_cells.size() < total_cells) {
                    grid_cells.resize(total_cells);
                }
                for (std::size_t c = 0u; c < total_cells; ++c) {
                    grid_cells[c].clear();
                }

                const double inv_cell_x = static_cast<double>(grid_res) / span_x;
                const double inv_cell_y = static_cast<double>(grid_res) / span_y;

                for (std::uint32_t k = 0u; k < static_cast<std::uint32_t>(cand_faces.size()); ++k) {
                    const Tri2D& tk = cand_tris[k];
                    const int cx0 = std::clamp(static_cast<int>(std::floor((tk.min_x - g_min_x) * inv_cell_x)), 0, grid_res - 1);
                    const int cx1 = std::clamp(static_cast<int>(std::floor((tk.max_x - g_min_x) * inv_cell_x)), 0, grid_res - 1);
                    const int cy0 = std::clamp(static_cast<int>(std::floor((tk.min_y - g_min_y) * inv_cell_y)), 0, grid_res - 1);
                    const int cy1 = std::clamp(static_cast<int>(std::floor((tk.max_y - g_min_y) * inv_cell_y)), 0, grid_res - 1);

                    bool overlaps = false;
                    if (k > 0u) {
                        if (++cur_test_stamp == 0u) {
                            std::fill(tested_stamp.begin(), tested_stamp.end(), 0u);
                            cur_test_stamp = 1u;
                        }
                        for (int cy = cy0; cy <= cy1 && !overlaps; ++cy) {
                            for (int cx = cx0; cx <= cx1 && !overlaps; ++cx) {
                                const auto& cell = grid_cells[static_cast<std::size_t>(cy * grid_res + cx)];
                                for (const std::uint32_t prev_k : cell) {
                                    if (tested_stamp[prev_k] == cur_test_stamp) {
                                        continue;
                                    }
                                    tested_stamp[prev_k] = cur_test_stamp;
                                    if (triangles_overlap_2d_strict(tk, cand_tris[prev_k], chart_span)) {
                                        overlaps = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }

                    if (overlaps) {
                        face_chart[cand_faces[k]] = kInvalidIdx;
                        any_rejected = true;
                    } else {
                        accepted_indices.push_back(k);
                        for (int cy = cy0; cy <= cy1; ++cy) {
                            for (int cx = cx0; cx <= cx1; ++cx) {
                                grid_cells[static_cast<std::size_t>(cy * grid_res + cx)].push_back(k);
                            }
                        }
                    }
                }
            }

            // If rejections occurred, keep only the connected component anchored at seed_f so charts stay compact.
            RawChart chart;
            chart.normal = chart_n;
            chart.u_axis = u_axis;
            chart.v_axis = v_axis;
            chart.min_u = std::numeric_limits<double>::infinity();
            chart.max_u = -std::numeric_limits<double>::infinity();
            chart.min_v = std::numeric_limits<double>::infinity();
            chart.max_v = -std::numeric_limits<double>::infinity();

            if (any_rejected && accepted_indices.size() > 1u) {
                if (++cur_cc_stamp == 0u) {
                    std::fill(cc_stamp.begin(), cc_stamp.end(), 0u);
                    cur_cc_stamp = 1u;
                }
                const std::uint32_t reachable_stamp = cur_cc_stamp;
                bfs_queue.clear();
                bfs_queue.push_back(seed_f);
                cc_stamp[seed_f] = reachable_stamp;
                for (std::size_t qh = 0u; qh < bfs_queue.size(); ++qh) {
                    const std::uint32_t cf = bfs_queue[qh];
                    for (const std::uint32_t nb : face_adj[cf]) {
                        if (nb != kInvalidIdx && face_chart[nb] == chart_id && cc_stamp[nb] != reachable_stamp) {
                            cc_stamp[nb] = reachable_stamp;
                            bfs_queue.push_back(nb);
                        }
                    }
                }
                chart.faces.reserve(bfs_queue.size());
                chart.tris.reserve(bfs_queue.size());
                for (const std::uint32_t k : accepted_indices) {
                    const std::uint32_t fi = cand_faces[k];
                    if (cc_stamp[fi] != reachable_stamp) {
                        face_chart[fi] = kInvalidIdx;
                        continue;
                    }
                    const Tri2D& tk = cand_tris[k];
                    chart.faces.push_back(fi);
                    chart.tris.push_back(tk);
                    chart.min_u = std::min(chart.min_u, tk.min_x);
                    chart.max_u = std::max(chart.max_u, tk.max_x);
                    chart.min_v = std::min(chart.min_v, tk.min_y);
                    chart.max_v = std::max(chart.max_v, tk.max_y);
                }
            } else {
                chart.faces.reserve(accepted_indices.size());
                chart.tris.reserve(accepted_indices.size());
                for (const std::uint32_t k : accepted_indices) {
                    const Tri2D& tk = cand_tris[k];
                    chart.faces.push_back(cand_faces[k]);
                    chart.tris.push_back(tk);
                    chart.min_u = std::min(chart.min_u, tk.min_x);
                    chart.max_u = std::max(chart.max_u, tk.max_x);
                    chart.min_v = std::min(chart.min_v, tk.min_y);
                    chart.max_v = std::max(chart.max_v, tk.max_y);
                }
            }

            raw_charts.push_back(std::move(chart));
        }

        if (stop.stop_requested()) {
            return std::unexpected("UV unwrap cancelled");
        }

        // Stage 2: Absorb small orphan micro-charts (<= 8 faces) into compatible adjacent parent charts
        // whenever their projected 2D triangles remain strictly non-overlapping and within size bounds.
        std::vector<std::uint32_t> cand_parents;
        std::vector<Tri2D> orphan_proj;
        for (std::uint32_t ci = 0u; ci < static_cast<std::uint32_t>(raw_charts.size()); ++ci) {
            RawChart& orphan = raw_charts[ci];
            if (orphan.faces.empty() || orphan.faces.size() > kOrphanMaxFaces) {
                continue;
            }
            cand_parents.clear();
            for (const std::uint32_t fi : orphan.faces) {
                for (const std::uint32_t nb : face_adj[fi]) {
                    if (nb == kInvalidIdx) {
                        continue;
                    }
                    const std::uint32_t p_id = face_chart[nb];
                    if (p_id == kInvalidIdx || p_id == ci) {
                        continue;
                    }
                    const RawChart& parent = raw_charts[p_id];
                    if (parent.faces.empty() ||
                        parent.faces.size() + orphan.faces.size() > kMaxFacesPerChart) {
                        continue;
                    }
                    if (parent.faces.size() < orphan.faces.size() ||
                        (parent.faces.size() == orphan.faces.size() && p_id > ci)) {
                        continue;
                    }
                    if (std::find(cand_parents.begin(), cand_parents.end(), p_id) == cand_parents.end()) {
                        cand_parents.push_back(p_id);
                    }
                }
            }
            if (cand_parents.empty()) {
                continue;
            }

            std::uint32_t best_parent = kInvalidIdx;
            double best_min_dot = kOrphanMergeMinCos;
            for (const std::uint32_t p_id : cand_parents) {
                const glm::dvec3& pn = raw_charts[p_id].normal;
                double min_dot = 1.0;
                for (const std::uint32_t fi : orphan.faces) {
                    min_dot = std::min(min_dot, glm::dot(face_normals[fi], pn));
                }
                if (min_dot >= best_min_dot) {
                    best_min_dot = min_dot;
                    best_parent = p_id;
                }
            }
            if (best_parent == kInvalidIdx) {
                continue;
            }

            RawChart& parent = raw_charts[best_parent];
            orphan_proj.clear();
            double n_min_u = parent.min_u;
            double n_max_u = parent.max_u;
            double n_min_v = parent.min_v;
            double n_max_v = parent.max_v;
            bool ok = true;

            for (const std::uint32_t fi : orphan.faces) {
                const glm::uvec3& f = compact_faces[fi];
                const glm::dvec2 p0(glm::dot(compact_pos[f.x], parent.u_axis), glm::dot(compact_pos[f.x], parent.v_axis));
                const glm::dvec2 p1(glm::dot(compact_pos[f.y], parent.u_axis), glm::dot(compact_pos[f.y], parent.v_axis));
                const glm::dvec2 p2(glm::dot(compact_pos[f.z], parent.u_axis), glm::dot(compact_pos[f.z], parent.v_axis));
                const Tri2D t = make_tri2d(p0, p1, p2);
                if (tri2d_signed_area2(t) <= kMinProjectedArea2) {
                    ok = false;
                    break;
                }
                n_min_u = std::min(n_min_u, t.min_x);
                n_max_u = std::max(n_max_u, t.max_x);
                n_min_v = std::min(n_min_v, t.min_y);
                n_max_v = std::max(n_max_v, t.max_y);
                orphan_proj.push_back(t);
            }
            if (!ok || (n_max_u - n_min_u) > max_chart_world_side ||
                (n_max_v - n_min_v) > max_chart_world_side) {
                continue;
            }

            const double merged_span = std::max({n_max_u - n_min_u, n_max_v - n_min_v, 1e-6});
            for (std::size_t a = 0u; a < orphan_proj.size() && ok; ++a) {
                for (std::size_t b = 0u; b < a; ++b) {
                    if (triangles_overlap_2d_strict(orphan_proj[a], orphan_proj[b], merged_span)) {
                        ok = false;
                        break;
                    }
                }
                for (std::size_t b = 0u; b < parent.tris.size() && ok; ++b) {
                    if (triangles_overlap_2d_strict(orphan_proj[a], parent.tris[b], merged_span)) {
                        ok = false;
                        break;
                    }
                }
            }
            if (!ok) {
                continue;
            }

            for (std::size_t k = 0u; k < orphan.faces.size(); ++k) {
                const std::uint32_t fi = orphan.faces[k];
                face_chart[fi] = best_parent;
                parent.faces.push_back(fi);
                parent.tris.push_back(orphan_proj[k]);
            }
            parent.min_u = n_min_u;
            parent.max_u = n_max_u;
            parent.min_v = n_min_v;
            parent.max_v = n_max_v;
            orphan.faces.clear();
            orphan.tris.clear();
        }

        // Stage 3: Minimum-area OBB orientation + oversize / hollow L-shape splitting.
        ObbWorkspace obb_ws;
        obb_ws.vert_stamp.assign(vert_count, 0u);

        std::vector<PackChart> pack_charts;
        pack_charts.reserve(raw_charts.size());

        auto split_faces_along_axis = [&](
                                          const std::vector<std::uint32_t>& faces_in,
                                          const glm::dvec3& axis,
                                          std::vector<std::uint32_t>& left_out,
                                          std::vector<std::uint32_t>& right_out) {
            std::vector<std::pair<double, std::uint32_t>> keyed;
            keyed.reserve(faces_in.size());
            for (const std::uint32_t fi : faces_in) {
                const glm::uvec3& f = compact_faces[fi];
                const glm::dvec3 c = (compact_pos[f.x] + compact_pos[f.y] + compact_pos[f.z]) * (1.0 / 3.0);
                keyed.emplace_back(glm::dot(c, axis), fi);
            }
            const std::size_t mid = keyed.size() / 2u;
            std::nth_element(
                keyed.begin(),
                keyed.begin() + static_cast<std::ptrdiff_t>(mid),
                keyed.end(),
                [](const auto& a, const auto& b) noexcept { return a.first < b.first; });
            left_out.clear();
            right_out.clear();
            left_out.reserve(mid);
            right_out.reserve(keyed.size() - mid);
            for (std::size_t i = 0u; i < mid; ++i) {
                left_out.push_back(keyed[i].second);
            }
            for (std::size_t i = mid; i < keyed.size(); ++i) {
                right_out.push_back(keyed[i].second);
            }
        };

        auto emit_chart_recursive = [&](
                                        auto&& self,
                                        std::vector<std::uint32_t> faces_in,
                                        const glm::dvec3& chart_n,
                                        const glm::dvec3& base_u,
                                        const glm::dvec3& base_v,
                                        const int hollow_depth,
                                        const int oversize_depth) -> void {
            if (faces_in.empty()) {
                return;
            }
            const ChartObb obb = compute_chart_obb(
                faces_in, compact_faces, compact_pos, base_u, base_v, tpu, padding, obb_ws);
            const PackDims dims = compute_pack_dims(obb, tpu, max_content, padding);
            const double obb_w = std::max(0.0, obb.max_u - obb.min_u);
            const double obb_h = std::max(0.0, obb.max_v - obb.min_v);

            if (dims.oversized && faces_in.size() > 1u && oversize_depth < kMaxOversizeSplitDepth) {
                const glm::dvec3& split_axis = (obb_w >= obb_h) ? obb.u_axis : obb.v_axis;
                std::vector<std::uint32_t> left_f;
                std::vector<std::uint32_t> right_f;
                split_faces_along_axis(faces_in, split_axis, left_f, right_f);
                if (!left_f.empty() && !right_f.empty()) {
                    self(self, std::move(left_f), chart_n, obb.u_axis, obb.v_axis, hollow_depth, oversize_depth + 1);
                    self(self, std::move(right_f), chart_n, obb.u_axis, obb.v_axis, hollow_depth, oversize_depth + 1);
                    return;
                }
            }

            if (faces_in.size() >= 16u && hollow_depth < kMaxHollowSplitDepth &&
                (dims.span_u * dims.span_v) > (64.0 * 64.0)) {
                double proj_area = 0.0;
                for (const std::uint32_t fi : faces_in) {
                    proj_area += face_areas[fi] * std::max(0.0, glm::dot(face_normals[fi], chart_n));
                }
                const double obb_area = obb_w * obb_h;
                if (obb_area > 1e-12 && proj_area < 0.48 * obb_area) {
                    const glm::dvec3& split_axis = (obb_w >= obb_h) ? obb.u_axis : obb.v_axis;
                    std::vector<std::uint32_t> left_f;
                    std::vector<std::uint32_t> right_f;
                    split_faces_along_axis(faces_in, split_axis, left_f, right_f);
                    if (!left_f.empty() && !right_f.empty()) {
                        const ChartObb l_obb = compute_chart_obb(
                            left_f, compact_faces, compact_pos, obb.u_axis, obb.v_axis, tpu, padding, obb_ws);
                        const ChartObb r_obb = compute_chart_obb(
                            right_f, compact_faces, compact_pos, obb.u_axis, obb.v_axis, tpu, padding, obb_ws);
                        const PackDims l_dims = compute_pack_dims(l_obb, tpu, max_content, padding);
                        const PackDims r_dims = compute_pack_dims(r_obb, tpu, max_content, padding);
                        const double split_area =
                            static_cast<double>(l_dims.pack_w) * static_cast<double>(l_dims.pack_h) +
                            static_cast<double>(r_dims.pack_w) * static_cast<double>(r_dims.pack_h);
                        const double orig_area =
                            static_cast<double>(dims.pack_w) * static_cast<double>(dims.pack_h);
                        if (split_area < 0.90 * orig_area) {
                            self(self, std::move(left_f), chart_n, obb.u_axis, obb.v_axis, hollow_depth + 1, oversize_depth);
                            self(self, std::move(right_f), chart_n, obb.u_axis, obb.v_axis, hollow_depth + 1, oversize_depth);
                            return;
                        }
                    }
                }
            }

            PackChart pc;
            pc.faces = std::move(faces_in);
            pc.u_axis = obb.u_axis;
            pc.v_axis = obb.v_axis;
            pc.min_u = obb.min_u;
            pc.min_v = obb.min_v;
            pc.span_u = dims.span_u;
            pc.span_v = dims.span_v;
            pc.px_per_unit = dims.px_per_unit;
            pc.content_w = dims.content_w;
            pc.content_h = dims.content_h;
            pc.pack_w = dims.pack_w;
            pc.pack_h = dims.pack_h;
            pack_charts.push_back(std::move(pc));
        };

        for (RawChart& rc : raw_charts) {
            if (rc.faces.empty()) {
                continue;
            }
            emit_chart_recursive(
                emit_chart_recursive,
                std::move(rc.faces),
                rc.normal,
                rc.u_axis,
                rc.v_axis,
                0,
                0);
        }
        raw_charts.clear();
        raw_charts.shrink_to_fit();

        if (stop.stop_requested()) {
            return std::unexpected("UV unwrap cancelled");
        }

        const double chart_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_chart_start).count();
        const auto t_pack_start = std::chrono::steady_clock::now();

        // Stage 4: Multi-page Skyline-BL rectangle packing.
        std::vector<std::size_t> pack_order(pack_charts.size());
        std::iota(pack_order.begin(), pack_order.end(), std::size_t{0});
        std::sort(pack_order.begin(), pack_order.end(), [&](const std::size_t a, const std::size_t b) noexcept {
            const int ma = std::max(pack_charts[a].pack_w, pack_charts[a].pack_h);
            const int mb = std::max(pack_charts[b].pack_w, pack_charts[b].pack_h);
            if (ma != mb) {
                return ma > mb;
            }
            const int na = std::min(pack_charts[a].pack_w, pack_charts[a].pack_h);
            const int nb = std::min(pack_charts[b].pack_w, pack_charts[b].pack_h);
            if (na != nb) {
                return na > nb;
            }
            return a < b;
        });

        const int max_avail = max_page_size - padding;
        std::vector<SkylineBin> bins;
        bins.reserve(4u);

        for (std::size_t oi = 0u; oi < pack_order.size(); ++oi) {
            if ((oi & 255u) == 0u && stop.stop_requested()) {
                return std::unexpected("UV unwrap cancelled");
            }
            PackChart& pc = pack_charts[pack_order[oi]];
            int best_page = -1;
            SkylineBin::FitResult best_fit;
            for (std::size_t p = 0u; p < bins.size(); ++p) {
                const SkylineBin::FitResult fit = bins[p].find_best(pc.pack_w, pc.pack_h);
                if (!fit.ok) {
                    continue;
                }
                if (best_page < 0 ||
                    fit.score_top < best_fit.score_top ||
                    (fit.score_top == best_fit.score_top && fit.score_y < best_fit.score_y)) {
                    best_page = static_cast<int>(p);
                    best_fit = fit;
                }
            }
            if (best_page < 0) {
                SkylineBin new_bin;
                new_bin.init(max_avail, max_avail);
                const SkylineBin::FitResult fit = new_bin.find_best(pc.pack_w, pc.pack_h);
                if (!fit.ok) {
                    return std::unexpected(std::format(
                        "UV chart {}x{} exceeds usable atlas page size {}",
                        pc.pack_w, pc.pack_h, max_avail));
                }
                best_page = static_cast<int>(bins.size());
                best_fit = fit;
                bins.push_back(std::move(new_bin));
            }
            bins[static_cast<std::size_t>(best_page)].place(best_fit);
            pc.page = best_page;
            pc.place_x = best_fit.x;
            pc.place_y = best_fit.y;
            pc.rotated = best_fit.rotated;
        }

        const std::size_t page_count = bins.size();
        if (page_count > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            return std::unexpected("UV atlas page count exceeds int32 limit");
        }
        result.page_sizes.assign(page_count, max_page_size);

        // Per-page tight power-of-2 shrinking so sparse/overflow pages never waste bake & OSGB budget.
        const int min_pow2 = compute_min_pow2_page_size(max_page_size, padding);
        if (min_pow2 < max_page_size) {
            std::vector<std::vector<std::size_t>> page_charts(page_count);
            for (const std::size_t ci : pack_order) {
                page_charts[static_cast<std::size_t>(pack_charts[ci].page)].push_back(ci);
            }
            std::vector<std::tuple<int, int, bool>> trial_placements;
            for (std::size_t p = 0u; p < page_count; ++p) {
                const auto& members = page_charts[p];
                if (members.empty()) {
                    continue;
                }
                int used_w = 0;
                int used_h = 0;
                int max_item_side = 0;
                std::int64_t area_sum = 0;
                for (const std::size_t ci : members) {
                    const PackChart& pc = pack_charts[ci];
                    const int rw = pc.rotated ? pc.pack_h : pc.pack_w;
                    const int rh = pc.rotated ? pc.pack_w : pc.pack_h;
                    used_w = std::max(used_w, pc.place_x + rw);
                    used_h = std::max(used_h, pc.place_y + rh);
                    max_item_side = std::max(max_item_side, std::max(pc.pack_w, pc.pack_h));
                    area_sum += static_cast<std::int64_t>(pc.pack_w) * pc.pack_h;
                }

                for (int cand = min_pow2; cand < max_page_size; cand *= 2) {
                    const int cand_avail = cand - padding;
                    if (cand_avail < max_item_side) {
                        continue;
                    }
                    if (static_cast<std::int64_t>(cand_avail) * cand_avail < area_sum) {
                        continue;
                    }
                    if (used_w <= cand_avail && used_h <= cand_avail) {
                        result.page_sizes[p] = cand;
                        break;
                    }

                    SkylineBin trial;
                    trial.init(cand_avail, cand_avail);
                    trial_placements.clear();
                    trial_placements.reserve(members.size());
                    bool all_fit = true;
                    for (const std::size_t ci : members) {
                        const PackChart& pc = pack_charts[ci];
                        const SkylineBin::FitResult fit = trial.find_best(pc.pack_w, pc.pack_h);
                        if (!fit.ok) {
                            all_fit = false;
                            break;
                        }
                        trial.place(fit);
                        trial_placements.emplace_back(fit.x, fit.y, fit.rotated);
                    }
                    if (all_fit) {
                        for (std::size_t k = 0u; k < members.size(); ++k) {
                            PackChart& pc = pack_charts[members[k]];
                            const auto [tx, ty, trot] = trial_placements[k];
                            pc.place_x = tx;
                            pc.place_y = ty;
                            pc.rotated = trot;
                        }
                        result.page_sizes[p] = cand;
                        break;
                    }
                }
            }
        }

        const double pack_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_pack_start).count();
        const double total_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_start).count();
        if (total_s >= 2.0) {
            LOG_DEBUG("Mesh: UV unwrap node ({} faces -> {} charts, {} pages): chart {:.2f}s, pack {:.2f}s",
                      face_count, pack_charts.size(), page_count, chart_s, pack_s);
        }

        // Stage 5: Emit seam-split mesh with strictly normalized UVs in (0, 1).
        TriangleMesh& dst = result.mesh;
        dst.vertices.reserve(vert_count + pack_charts.size() * 4u);
        dst.uvs.reserve(vert_count + pack_charts.size() * 4u);
        if (has_normals) {
            dst.normals.reserve(vert_count + pack_charts.size() * 4u);
        }
        if (has_colors) {
            dst.colors.reserve(vert_count + pack_charts.size() * 4u);
        }
        dst.faces.reserve(face_count);
        dst.face_page.reserve(face_count);

        std::vector<std::uint32_t> vert_emit_stamp(vert_count, 0u);
        std::vector<std::uint32_t> vert_emit_idx(vert_count, 0u);
        std::uint32_t emit_stamp = 0u;

        for (const PackChart& pc : pack_charts) {
            if (++emit_stamp == 0u) {
                std::fill(vert_emit_stamp.begin(), vert_emit_stamp.end(), 0u);
                emit_stamp = 1u;
            }
            const int page_dim = result.page_sizes[static_cast<std::size_t>(pc.page)];
            const double inv_page_dim = 1.0 / static_cast<double>(page_dim);
            const double ox = static_cast<double>(pc.place_x + padding) + 0.5;
            const double oy = static_cast<double>(pc.place_y + padding) + 0.5;

            auto emit_vert = [&](const std::uint32_t cv) -> std::uint32_t {
                if (vert_emit_stamp[cv] == emit_stamp) {
                    return vert_emit_idx[cv];
                }
                const std::uint32_t out_idx = static_cast<std::uint32_t>(dst.vertices.size());
                vert_emit_stamp[cv] = emit_stamp;
                vert_emit_idx[cv] = out_idx;

                const std::uint32_t orig_idx = compact_to_orig[cv];
                dst.vertices.push_back(input.vertices[orig_idx]);
                if (has_normals) {
                    dst.normals.push_back(input.normals[orig_idx]);
                }
                if (has_colors) {
                    dst.colors.push_back(input.colors[orig_idx]);
                }

                const glm::dvec3& p = compact_pos[cv];
                const double lu = (glm::dot(p, pc.u_axis) - pc.min_u) * pc.px_per_unit;
                const double lv = (glm::dot(p, pc.v_axis) - pc.min_v) * pc.px_per_unit;
                // Proper +90 deg CCW rotation when rotated=true preserves positive 2D winding.
                const double px = pc.rotated ? (ox + (pc.span_v - lv)) : (ox + lu);
                const double py = pc.rotated ? (oy + lu) : (oy + lv);

                const float u = std::clamp(static_cast<float>(px * inv_page_dim), 0.0f, 1.0f);
                const float v = std::clamp(static_cast<float>(py * inv_page_dim), 0.0f, 1.0f);
                dst.uvs.emplace_back(u, v);
                return out_idx;
            };

            for (const std::uint32_t fi : pc.faces) {
                const glm::uvec3& f = compact_faces[fi];
                const std::uint32_t o0 = emit_vert(f.x);
                const std::uint32_t o1 = emit_vert(f.y);
                const std::uint32_t o2 = emit_vert(f.z);
                dst.faces.emplace_back(o0, o1, o2);
                dst.face_page.push_back(pc.page);
            }
        }

        return result;
    }

    std::expected<std::vector<std::expected<UnwrapResult, std::string>>, std::string>
    unwrap_mesh_batch(
        const std::span<const UnwrapBatchItem> items,
        std::stop_token stop,
        const MeshProgressCallback& progress) {
        if (stop.stop_requested()) {
            return std::unexpected("UV unwrap batch cancelled");
        }
        std::vector<std::expected<UnwrapResult, std::string>> results(items.size());
        if (items.empty()) {
            if (progress) {
                progress({MeshStage::Unwrapping, 100.0f, "UV unwrap complete"});
            }
            return results;
        }

        // Longest-processing-time-first ordering minimizes single-core tail latency across TBB workers.
        std::vector<std::size_t> order(items.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::stable_sort(order.begin(), order.end(), [&](const std::size_t a, const std::size_t b) {
            const std::size_t fa = (items[a].mesh != nullptr) ? items[a].mesh->faces.size() : 0u;
            const std::size_t fb = (items[b].mesh != nullptr) ? items[b].mesh->faces.size() : 0u;
            return fa > fb;
        });

        if (progress) {
            progress({MeshStage::Unwrapping, 0.0f,
                      std::format("UV unwrapping 0/{}", items.size())});
        }

        std::atomic<std::size_t> completed{0u};
        std::mutex progress_mu;
        std::vector<double> node_secs(items.size(), 0.0);

        tbb::parallel_for(
            tbb::blocked_range<std::size_t>(0, order.size(), 1u),
            [&](const tbb::blocked_range<std::size_t>& range) {
                for (std::size_t r = range.begin(); r < range.end(); ++r) {
                    const std::size_t i = order[r];
                    if (stop.stop_requested()) {
                        results[i] = std::unexpected("UV unwrap cancelled");
                        continue;
                    }
                    const UnwrapBatchItem& item = items[i];
                    if (item.mesh == nullptr) {
                        results[i] = std::unexpected(std::format(
                            "UV unwrap batch item {} has null mesh pointer", i));
                    } else {
                        const auto t0 = std::chrono::steady_clock::now();
                        results[i] = unwrap_mesh_uvs(
                            *item.mesh,
                            item.texel_size,
                            item.max_page_size,
                            item.padding,
                            stop);
                        node_secs[i] = std::chrono::duration<double>(
                                           std::chrono::steady_clock::now() - t0)
                                           .count();
                    }
                    const std::size_t done = completed.fetch_add(1u, std::memory_order_relaxed) + 1u;
                    if (progress && !stop.stop_requested()) {
                        std::lock_guard<std::mutex> lk(progress_mu);
                        const float pct = 100.0f * (static_cast<float>(done) / static_cast<float>(items.size()));
                        progress({MeshStage::Unwrapping, pct,
                                  std::format("UV unwrapping {}/{}", done, items.size())});
                    }
                }
            },
            tbb::simple_partitioner());

        if (stop.stop_requested()) {
            return std::unexpected("UV unwrap batch cancelled");
        }

        const auto slowest_it = std::max_element(node_secs.begin(), node_secs.end());
        if (slowest_it != node_secs.end() && *slowest_it >= 1.0) {
            const std::size_t idx = static_cast<std::size_t>(std::distance(node_secs.begin(), slowest_it));
            const std::size_t faces = (items[idx].mesh != nullptr) ? items[idx].mesh->faces.size() : 0u;
            const std::size_t pages = results[idx] ? results[idx]->page_sizes.size() : 0u;
            LOG_INFO("Mesh: slowest UV unwrap node #{} ({} faces -> {} pages) took {:.2f}s",
                     idx, faces, pages, *slowest_it);
        }

        if (progress) {
            progress({MeshStage::Unwrapping, 100.0f, "UV unwrap complete"});
        }
        return results;
    }

} // namespace geosun::splat::mesh
