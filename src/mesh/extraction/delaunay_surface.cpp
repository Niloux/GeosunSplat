/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/extraction/delaunay_surface.hpp"

#include "mesh/geometry/mesh_cleanup.hpp"
#include "core/logger.hpp"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#ifdef _MSC_VER
#pragma warning(push, 0)
#endif
#include "Delaunay_psm.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <format>
#include <limits>
#include <mutex>
#include <new>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace geosun::splat::mesh {

    namespace {

        // Edge index encoding for a tetrahedron (v0, v1, v2, v3):
        //   0:(0,1), 1:(0,2), 2:(0,3), 3:(1,2), 4:(1,3), 5:(2,3)
        constexpr std::array<std::array<std::uint8_t, 2>, 6> kTetEdges = {{
            {0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3},
        }};

        struct TetTriEntry {
            std::uint8_t count = 0; // 0, 1, or 2 triangles
            std::int8_t tris[2][3] = {{-1, -1, -1}, {-1, -1, -1}};
        };

        // Mathematically derived 16-case MarchingTets table for a positive-oriented tet
        // ((p1 - p0) x (p2 - p0)) . (p3 - p0) > 0 (GEO::PCK::orient_3d == GEO::POSITIVE).
        // Bit k of mask is 1 iff corner k is solid (occ >= iso).
        // Invariants:
        //   - Every emitted triangle normal points strictly from solid toward open (occ < iso).
        //   - Complementary masks (m, 15 ^ m) have exact opposite winding.
        //   - All 2-triangle quad cases (3, 5, 6, 9, 10, 12) traverse their shared diagonal
        //     in opposite directions (strictly manifold).
        constexpr std::array<TetTriEntry, 16> kMarchingTetsTable = {{
            {0, {{-1, -1, -1}, {-1, -1, -1}}}, //  0: none solid
            {1, {{0, 1, 2}, {-1, -1, -1}}},    //  1: {0}       -> (e01, e02, e03)
            {1, {{0, 4, 3}, {-1, -1, -1}}},    //  2: {1}       -> (e01, e13, e12)
            {2, {{1, 2, 4}, {1, 4, 3}}},       //  3: {0,1}     -> (e02, e03, e13), (e02, e13, e12)
            {1, {{1, 3, 5}, {-1, -1, -1}}},    //  4: {2}       -> (e02, e12, e23)
            {2, {{0, 3, 5}, {0, 5, 2}}},       //  5: {0,2}     -> (e01, e12, e23), (e01, e23, e03)
            {2, {{0, 5, 1}, {0, 4, 5}}},       //  6: {1,2}     -> (e01, e23, e02), (e01, e13, e23)
            {1, {{2, 4, 5}, {-1, -1, -1}}},    //  7: {0,1,2}   -> reverse of 8:  (e03, e13, e23)
            {1, {{2, 5, 4}, {-1, -1, -1}}},    //  8: {3}       -> (e03, e23, e13)
            {2, {{0, 1, 5}, {0, 5, 4}}},       //  9: {0,3}     -> reverse of 6:  (e01, e02, e23), (e01, e23, e13)
            {2, {{0, 5, 3}, {0, 2, 5}}},       // 10: {1,3}     -> reverse of 5:  (e01, e23, e12), (e01, e03, e23)
            {1, {{1, 5, 3}, {-1, -1, -1}}},    // 11: {0,1,3}   -> reverse of 4:  (e02, e23, e12)
            {2, {{1, 4, 2}, {1, 3, 4}}},       // 12: {2,3}     -> reverse of 3:  (e02, e13, e03), (e02, e12, e13)
            {1, {{0, 3, 4}, {-1, -1, -1}}},    // 13: {0,2,3}   -> reverse of 2:  (e01, e12, e13)
            {1, {{0, 2, 1}, {-1, -1, -1}}},    // 14: {1,2,3}   -> reverse of 1:  (e01, e03, e02)
            {0, {{-1, -1, -1}, {-1, -1, -1}}}, // 15: all solid
        }};

        std::once_flag g_sos_lexico_flag;

        void ensure_geogram_lexico_sos() {
            ensure_geogram_initialized();
            std::call_once(g_sos_lexico_flag, []() {
                GEO::PCK::set_SOS_mode(GEO::PCK::SOS_LEXICO);
            });
        }

        [[nodiscard]] std::size_t default_max_single_block_points() noexcept {
            constexpr std::size_t kHardMax = 40'000'000u;
            constexpr std::size_t kHardMin = 100'000u;
#ifdef _WIN32
            MEMORYSTATUSEX status{};
            status.dwLength = sizeof(status);
            if (GlobalMemoryStatusEx(&status) != FALSE) {
                // Budget ~50% of available RAM assuming ~480 bytes per point in Delaunay3d.
                const double est_bytes = static_cast<double>(status.ullAvailPhys) * 0.5;
                const auto cap = static_cast<std::size_t>(std::max(0.0, est_bytes / 480.0));
                return std::clamp(cap, kHardMin, kHardMax);
            }
#endif
            return 10'000'000u;
        }

        [[nodiscard]] bool is_finite_dvec3(const glm::dvec3& p) noexcept {
            return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
        }

        void atomic_min_float(std::atomic<float>& target, const float value) noexcept {
            float cur = target.load(std::memory_order_relaxed);
            while (value < cur &&
                   !target.compare_exchange_weak(cur, value, std::memory_order_relaxed)) {
            }
        }

        struct CanonicalTet {
            std::uint32_t v[4] = {0, 0, 0, 0};
            bool operator==(const CanonicalTet&) const = default;
        };

        struct CanonicalTetHash {
            std::size_t operator()(const CanonicalTet& t) const noexcept {
                std::uint64_t h = static_cast<std::uint64_t>(t.v[0]) * 0x9E3779B97F4A7C15ULL;
                h ^= static_cast<std::uint64_t>(t.v[1]) * 0xBF58476D1CE4E5B9ULL + (h << 6u) + (h >> 2u);
                h ^= static_cast<std::uint64_t>(t.v[2]) * 0x94D049BB133111EBULL + (h << 6u) + (h >> 2u);
                h ^= static_cast<std::uint64_t>(t.v[3]) * 0xD6E8FEB86659FD93ULL + (h << 6u) + (h >> 2u);
                return static_cast<std::size_t>(h);
            }
        };

        [[nodiscard]] std::uint32_t crossing_mask(
            const std::uint32_t v0,
            const std::uint32_t v1,
            const std::uint32_t v2,
            const std::uint32_t v3,
            const std::span<const float> occ,
            const float iso) noexcept {
            std::uint32_t m = 0u;
            if (occ[v0] >= iso) m |= 1u;
            if (occ[v1] >= iso) m |= 2u;
            if (occ[v2] >= iso) m |= 4u;
            if (occ[v3] >= iso) m |= 8u;
            return m;
        }

        // Computes circumcenter relative to `origin` and circumradius from canonically sorted vertices.
        // Using the sorted vertex tuple ensures bit-for-bit identical ownership across adjacent blocks.
        [[nodiscard]] bool compute_circum_sphere(
            const glm::dvec3& p0_rel,
            const glm::dvec3& p1_rel,
            const glm::dvec3& p2_rel,
            const glm::dvec3& p3_rel,
            glm::dvec3& out_center_rel,
            double& out_radius) noexcept {
            const glm::dvec3 a = p1_rel - p0_rel;
            const glm::dvec3 b = p2_rel - p0_rel;
            const glm::dvec3 c = p3_rel - p0_rel;
            const glm::dvec3 bc = glm::cross(b, c);
            const double det = glm::dot(a, bc);
            const double scale =
                std::max({glm::length(a), glm::length(b), glm::length(c), 1e-12});
            if (std::abs(det) <= 1e-24 * scale * scale * scale) {
                return false;
            }
            const glm::dvec3 ca = glm::cross(c, a);
            const glm::dvec3 ab = glm::cross(a, b);
            const glm::dvec3 num =
                glm::dot(a, a) * bc + glm::dot(b, b) * ca + glm::dot(c, c) * ab;
            const glm::dvec3 offset = num / (2.0 * det);
            if (!is_finite_dvec3(offset)) {
                return false;
            }
            out_center_rel = p0_rel + offset;
            out_radius = glm::length(offset);
            return std::isfinite(out_radius) && is_finite_dvec3(out_center_rel);
        }

        [[nodiscard]] bool tet_aabb_intersects_box(
            const glm::dvec3& p0,
            const glm::dvec3& p1,
            const glm::dvec3& p2,
            const glm::dvec3& p3,
            const glm::dvec3& bmin,
            const glm::dvec3& bmax) noexcept {
            for (int axis = 0; axis < 3; ++axis) {
                const double tmin = std::min({p0[axis], p1[axis], p2[axis], p3[axis]});
                const double tmax = std::max({p0[axis], p1[axis], p2[axis], p3[axis]});
                if (tmax < bmin[axis] || tmin > bmax[axis]) {
                    return false;
                }
            }
            return true;
        }

        [[nodiscard]] bool sphere_intersects_box(
            const glm::dvec3& center,
            const double radius,
            const glm::dvec3& bmin,
            const glm::dvec3& bmax) noexcept {
            double dist_sq = 0.0;
            for (int axis = 0; axis < 3; ++axis) {
                const double v = center[axis];
                if (v < bmin[axis]) {
                    const double d = bmin[axis] - v;
                    dist_sq += d * d;
                } else if (v > bmax[axis]) {
                    const double d = v - bmax[axis];
                    dist_sq += d * d;
                }
            }
            return dist_sq <= radius * radius;
        }

        [[nodiscard]] bool sphere_exits_interior_halo(
            const glm::dvec3& center,
            const double radius,
            const glm::dvec3& halo_min,
            const glm::dvec3& halo_max,
            const glm::dvec3& gmin,
            const glm::dvec3& gmax,
            const std::array<bool, 3>& is_min_face,
            const std::array<bool, 3>& is_max_face) noexcept {
            for (int axis = 0; axis < 3; ++axis) {
                if (!is_min_face[axis] && halo_min[axis] > gmin[axis] &&
                    center[axis] - radius < halo_min[axis]) {
                    return true;
                }
                if (!is_max_face[axis] && halo_max[axis] < gmax[axis] &&
                    center[axis] + radius > halo_max[axis]) {
                    return true;
                }
            }
            return false;
        }

        [[nodiscard]] bool in_half_open_box(
            const glm::dvec3& p,
            const glm::dvec3& bmin,
            const glm::dvec3& bmax,
            const std::array<bool, 3>& is_min_face,
            const std::array<bool, 3>& is_max_face) noexcept {
            // Core boxes partition all of R^3: exterior faces extend to -inf / +inf
            // so circumcenters lying outside the global point-cloud AABB are still owned.
            for (int axis = 0; axis < 3; ++axis) {
                if (!is_min_face[axis] && p[axis] < bmin[axis]) {
                    return false;
                }
                if (!is_max_face[axis] && p[axis] >= bmax[axis]) {
                    return false;
                }
            }
            return true;
        }

        [[nodiscard]] double squared_distance_to_box(
            const glm::dvec3& p,
            const glm::dvec3& lo,
            const glm::dvec3& hi) noexcept {
            double d2 = 0.0;
            for (int axis = 0; axis < 3; ++axis) {
                if (p[axis] < lo[axis]) {
                    const double d = lo[axis] - p[axis];
                    d2 += d * d;
                } else if (p[axis] > hi[axis]) {
                    const double d = p[axis] - hi[axis];
                    d2 += d * d;
                }
            }
            return d2;
        }

        // Fast O(n) exact non-coplanarity witness so ParallelDelaunay3d ("PDEL") never enters
        // its thread0->create_first_tetrahedron() path on purely coplanar/collinear point sets.
        [[nodiscard]] bool has_non_coplanar_tetrahedron(const std::vector<double>& flat_pts) noexcept {
            const std::size_t n_pts = flat_pts.size() / 3u;
            if (n_pts < 4u) {
                return false;
            }
            const double* p0 = &flat_pts[0];
            std::size_t i1 = 1u;
            while (i1 < n_pts &&
                   flat_pts[i1 * 3u + 0u] == p0[0] &&
                   flat_pts[i1 * 3u + 1u] == p0[1] &&
                   flat_pts[i1 * 3u + 2u] == p0[2]) {
                ++i1;
            }
            if (i1 >= n_pts) {
                return false;
            }
            const double* p1 = &flat_pts[i1 * 3u];
            const glm::dvec3 d1(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]);
            std::size_t i2 = i1 + 1u;
            while (i2 < n_pts) {
                const double* cand = &flat_pts[i2 * 3u];
                const glm::dvec3 d2(cand[0] - p0[0], cand[1] - p0[1], cand[2] - p0[2]);
                const glm::dvec3 cr = glm::cross(d1, d2);
                if (glm::dot(cr, cr) > 0.0) {
                    break;
                }
                ++i2;
            }
            if (i2 >= n_pts) {
                return false;
            }
            const double* p2 = &flat_pts[i2 * 3u];
            for (std::size_t i3 = i2 + 1u; i3 < n_pts; ++i3) {
                if (GEO::PCK::orient_3d(p0, p1, p2, &flat_pts[i3 * 3u]) != GEO::ZERO) {
                    return true;
                }
            }
            return false;
        }

        // Returns true when triangulated (nb_cells > 0), false when genuinely coplanar/degenerate
        // (nb_cells == 0 without exception), or std::unexpected(err) on real failure.
        [[nodiscard]] std::expected<bool, std::string> triangulate_points_bdel(
            const std::vector<double>& flat_pts,
            GEO::Delaunay_var& out_delaunay) {
            constexpr std::size_t kParallelDelaunayMinPoints = 16384u;
            if (flat_pts.size() % 3u != 0u) {
                return std::unexpected("Exact Delaunay coordinate buffer length is not divisible by 3");
            }
            const std::size_t n_pts = flat_pts.size() / 3u;
            if (n_pts < 4u) {
                return std::unexpected("Exact Delaunay requires at least 4 points");
            }
            if (n_pts > static_cast<std::size_t>(std::numeric_limits<GEO::index_t>::max())) {
                return std::unexpected("Exact Delaunay point count exceeds Geogram index limit");
            }
            const auto n = static_cast<GEO::index_t>(n_pts);
            const bool use_parallel =
                (n_pts >= kParallelDelaunayMinPoints) && has_non_coplanar_tetrahedron(flat_pts);
            const char* impl_name = use_parallel ? "PDEL" : "BDEL";
            // Always construct a fresh Delaunay instance: set_vertices returns early on purely
            // coplanar inputs without clearing nb_cells_ on reused instances.
            try {
                out_delaunay = GEO::Delaunay::create(3, impl_name);
                if (out_delaunay.get() == nullptr && use_parallel) {
                    out_delaunay = GEO::Delaunay::create(3, "BDEL");
                }
                if (out_delaunay.get() == nullptr) {
                    return std::unexpected("Failed to create Geogram Delaunay3d instance");
                }
                out_delaunay->set_keeps_infinite(false);
                out_delaunay->set_vertices(n, flat_pts.data());
                return out_delaunay->nb_cells() > 0u;
            } catch (const std::bad_alloc&) {
                return std::unexpected("Out of memory during Geogram Delaunay3d triangulation");
            } catch (const std::exception& e) {
                return std::unexpected(std::format("Geogram Delaunay3d failed: {}", e.what()));
            } catch (...) {
                return std::unexpected("Geogram Delaunay3d failed with unknown exception");
            }
        }

        void choose_block_grid(
            const std::size_t n,
            const std::size_t target_block_pts,
            const glm::dvec3& extent,
            std::array<int, 3>& out_dims) {
            out_dims = {1, 1, 1};
            const std::size_t min_blocks =
                std::max<std::size_t>(2u, (n + target_block_pts - 1u) / std::max<std::size_t>(1u, target_block_pts));
            while (static_cast<std::size_t>(out_dims[0]) *
                       static_cast<std::size_t>(out_dims[1]) *
                       static_cast<std::size_t>(out_dims[2]) <
                   min_blocks) {
                int best_axis = 0;
                double best_step = extent[0] / static_cast<double>(out_dims[0]);
                for (int axis = 1; axis < 3; ++axis) {
                    const double step = extent[axis] / static_cast<double>(out_dims[axis]);
                    if (step > best_step) {
                        best_step = step;
                        best_axis = axis;
                    }
                }
                if (best_step <= 0.0) {
                    break;
                }
                ++out_dims[best_axis];
            }
        }

        constexpr std::uint64_t kEmptyEdgeKey = std::numeric_limits<std::uint64_t>::max();
        constexpr std::uint32_t kNoEdgeVert = std::numeric_limits<std::uint32_t>::max();

        // Compact open-addressed cut-edge table (16 B/slot vs ~120 B/node for std::unordered_map).
        class CutEdgeTable {
        public:
            explicit CutEdgeTable(const std::size_t expected_entries) {
                std::size_t cap = 1024u;
                while (cap < expected_entries * 2u) {
                    cap <<= 1u;
                }
                keys_.assign(cap, kEmptyEdgeKey);
                vals_.assign(cap, kNoEdgeVert);
                mask_ = cap - 1u;
            }

            [[nodiscard]] std::uint32_t find(const std::uint64_t key) const noexcept {
                std::size_t slot = mix(key) & mask_;
                while (keys_[slot] != kEmptyEdgeKey) {
                    if (keys_[slot] == key) {
                        return vals_[slot];
                    }
                    slot = (slot + 1u) & mask_;
                }
                return kNoEdgeVert;
            }

            // Inserts `val` for `key` if absent and returns `kNoEdgeVert`; otherwise returns
            // the existing vertex id without overwriting.
            [[nodiscard]] std::uint32_t insert_if_absent(const std::uint64_t key, const std::uint32_t val) {
                if ((load_ + 1u) * 4u > (mask_ + 1u) * 3u) {
                    grow();
                }
                std::size_t slot = mix(key) & mask_;
                while (keys_[slot] != kEmptyEdgeKey) {
                    if (keys_[slot] == key) {
                        return vals_[slot];
                    }
                    slot = (slot + 1u) & mask_;
                }
                keys_[slot] = key;
                vals_[slot] = val;
                ++load_;
                return kNoEdgeVert;
            }

            void release() {
                std::vector<std::uint64_t>().swap(keys_);
                std::vector<std::uint32_t>().swap(vals_);
                mask_ = 0u;
                load_ = 0u;
            }

        private:
            [[nodiscard]] static std::size_t mix(std::uint64_t x) noexcept {
                x ^= x >> 33u;
                x *= 0xff51afd7ed558ccdULL;
                x ^= x >> 33u;
                x *= 0xc4ceb9fe1a85ec53ULL;
                return static_cast<std::size_t>(x ^ (x >> 33u));
            }

            void grow() {
                const std::size_t new_cap = (mask_ + 1u) * 2u;
                std::vector<std::uint64_t> nk(new_cap, kEmptyEdgeKey);
                std::vector<std::uint32_t> nv(new_cap, kNoEdgeVert);
                const std::size_t nmask = new_cap - 1u;
                for (std::size_t i = 0; i <= mask_; ++i) {
                    if (keys_[i] == kEmptyEdgeKey) {
                        continue;
                    }
                    std::size_t slot = mix(keys_[i]) & nmask;
                    while (nk[slot] != kEmptyEdgeKey) {
                        slot = (slot + 1u) & nmask;
                    }
                    nk[slot] = keys_[i];
                    nv[slot] = vals_[i];
                }
                keys_.swap(nk);
                vals_.swap(nv);
                mask_ = nmask;
            }

            std::vector<std::uint64_t> keys_;
            std::vector<std::uint32_t> vals_;
            std::size_t mask_ = 0u;
            std::size_t load_ = 0u;
        };

        [[nodiscard]] std::uint64_t make_undirected_edge_key(
            const std::uint32_t a,
            const std::uint32_t b) noexcept {
            const std::uint32_t lo = std::min(a, b);
            const std::uint32_t hi = std::max(a, b);
            return (static_cast<std::uint64_t>(lo) << 32u) | static_cast<std::uint64_t>(hi);
        }

        void compact_mesh_vertices_only(TriangleMesh& mesh) {
            const std::size_t nv = mesh.vertices.size();
            if (nv == 0u || mesh.faces.empty()) {
                mesh.vertices.clear();
                mesh.faces.clear();
                return;
            }
            constexpr std::uint32_t kUnused = std::numeric_limits<std::uint32_t>::max();
            std::vector<std::uint32_t> remap(nv, kUnused);
            for (const auto& f : mesh.faces) {
                remap[f.x] = 0u;
                remap[f.y] = 0u;
                remap[f.z] = 0u;
            }
            std::uint32_t out_nv = 0u;
            for (std::size_t i = 0; i < nv; ++i) {
                if (remap[i] != kUnused) {
                    remap[i] = out_nv++;
                }
            }
            if (static_cast<std::size_t>(out_nv) == nv) {
                return;
            }
            std::vector<glm::vec3> new_v(out_nv);
            for (std::size_t i = 0; i < nv; ++i) {
                if (remap[i] != kUnused) {
                    new_v[remap[i]] = mesh.vertices[i];
                }
            }
            for (auto& f : mesh.faces) {
                f.x = remap[f.x];
                f.y = remap[f.y];
                f.z = remap[f.z];
            }
            mesh.vertices.swap(new_v);
        }

    } // namespace

    void extract_marching_tets(
        const std::span<const glm::dvec3> points,
        const std::span<const glm::uvec4> tets,
        const std::span<const float> occ,
        const std::span<const std::uint8_t> unknown_flags,
        const float iso,
        TriangleMesh& out_mesh,
        std::vector<std::pair<std::uint32_t, std::uint32_t>>* out_edge_endpoints) {
        ensure_geogram_lexico_sos();
        out_mesh.clear();
        if (out_edge_endpoints != nullptr) {
            out_edge_endpoints->clear();
        }
        const bool has_unknown = !unknown_flags.empty() && unknown_flags.size() == points.size();
        if (points.empty() || tets.empty() || occ.size() != points.size()) {
            return;
        }

        CutEdgeTable edge_to_vert(tets.size() / 2u + 64u);

        auto get_edge_vert = [&](const std::uint32_t a, const std::uint32_t b) -> std::uint32_t {
            const std::uint32_t lo = std::min(a, b);
            const std::uint32_t hi = std::max(a, b);
            const std::uint64_t key =
                (static_cast<std::uint64_t>(lo) << 32u) | static_cast<std::uint64_t>(hi);
            if (const std::uint32_t existing = edge_to_vert.find(key); existing != kNoEdgeVert) {
                return existing;
            }
            const double fa = static_cast<double>(occ[lo]);
            const double fb = static_cast<double>(occ[hi]);
            const double denom = fb - fa;
            double t = 0.5;
            if (std::abs(denom) > 1e-12) {
                t = std::clamp((static_cast<double>(iso) - fa) / denom, 0.0, 1.0);
            }
            const glm::dvec3 p = points[lo] * (1.0 - t) + points[hi] * t;
            const auto vid = static_cast<std::uint32_t>(out_mesh.vertices.size());
            out_mesh.vertices.push_back(glm::vec3(p));
            (void)edge_to_vert.insert_if_absent(key, vid);
            if (out_edge_endpoints != nullptr) {
                out_edge_endpoints->emplace_back(lo, hi);
            }
            return vid;
        };

        for (const auto& raw_tet : tets) {
            std::uint32_t v[4] = {raw_tet.x, raw_tet.y, raw_tet.z, raw_tet.w};
            if (v[0] >= points.size() || v[1] >= points.size() ||
                v[2] >= points.size() || v[3] >= points.size()) {
                continue;
            }
            const std::uint32_t initial_mask = crossing_mask(v[0], v[1], v[2], v[3], occ, iso);
            if (initial_mask == 0u || initial_mask == 15u) {
                continue;
            }
            if (has_unknown) {
                bool all_solid_unknown = true;
                for (int k = 0; k < 4; ++k) {
                    if (occ[v[k]] >= iso && unknown_flags[v[k]] == 0u) {
                        all_solid_unknown = false;
                        break;
                    }
                }
                if (all_solid_unknown) {
                    continue;
                }
            }

            const GEO::Sign orient = GEO::PCK::orient_3d(
                &points[v[0]].x, &points[v[1]].x, &points[v[2]].x, &points[v[3]].x);
            if (orient == GEO::ZERO) {
                continue;
            }
            if (orient == GEO::NEGATIVE) {
                std::swap(v[2], v[3]);
            }

            const std::uint32_t mask = crossing_mask(v[0], v[1], v[2], v[3], occ, iso);
            const auto& entry = kMarchingTetsTable[mask];
            for (std::uint8_t ti = 0; ti < entry.count; ++ti) {
                std::uint32_t tri[3]{};
                for (int c = 0; c < 3; ++c) {
                    const auto edge_id = static_cast<std::size_t>(entry.tris[ti][c]);
                    tri[c] = get_edge_vert(v[kTetEdges[edge_id][0]], v[kTetEdges[edge_id][1]]);
                }
                if (tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0]) {
                    out_mesh.faces.emplace_back(tri[0], tri[1], tri[2]);
                }
            }
        }
    }

    std::expected<DelaunaySurfaceResult, std::string> run_exact_delaunay_surface(
        const std::span<const glm::dvec3> points,
        const std::span<const float> occ,
        const std::span<const std::uint8_t> unknown_flags,
        const DelaunaySurfaceOptions& options,
        const std::stop_token stop) {
        if (!std::isfinite(options.iso_level) || options.iso_level <= 0.0f || options.iso_level >= 1.0f) {
            return std::unexpected("run_exact_delaunay_surface requires iso_level in (0, 1)");
        }
        if (points.size() < 4u) {
            return std::unexpected("Exact Delaunay requires at least 4 non-coplanar points");
        }
        if (occ.size() != points.size()) {
            return std::unexpected("Exact Delaunay occupancy array size mismatch");
        }
        if (!unknown_flags.empty() && unknown_flags.size() != points.size()) {
            return std::unexpected("Exact Delaunay unknown_flags array size mismatch");
        }
        if (points.size() > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
            return std::unexpected("Exact Delaunay point count exceeds 32-bit index limit");
        }
        if (stop.stop_requested()) {
            return std::unexpected("Cancelled before Delaunay triangulation");
        }

        glm::dvec3 gmin(std::numeric_limits<double>::max());
        glm::dvec3 gmax(std::numeric_limits<double>::lowest());
        for (std::size_t i = 0; i < points.size(); ++i) {
            if (!is_finite_dvec3(points[i]) || !std::isfinite(occ[i])) {
                return std::unexpected(std::format("Non-finite input at sample index {}", i));
            }
            gmin = glm::min(gmin, points[i]);
            gmax = glm::max(gmax, points[i]);
        }
        const glm::dvec3 extent = gmax - gmin;
        const double global_diag = glm::length(extent);
        if (!(global_diag > 0.0) || !std::isfinite(global_diag)) {
            return std::unexpected("Exact Delaunay input points are coincident or degenerate");
        }

        ensure_geogram_lexico_sos();

        const std::size_t single_limit = options.max_single_block_points > 0u
                                             ? options.max_single_block_points
                                             : default_max_single_block_points();
        const std::size_t target_block_pts = options.block_target_points > 0u
                                                 ? options.block_target_points
                                                 : single_limit;

        auto report = [&](const float frac, const std::string& msg) {
            if (options.progress) {
                const float pct =
                    options.progress_start + (options.progress_end - options.progress_start) * frac;
                options.progress({MeshStage::Extracting, pct, msg});
            }
        };

        std::vector<glm::uvec4> crossing_tets;
        std::size_t block_count = 0u;
        const bool use_edge_cap =
            std::isfinite(options.spacing_floor) && options.spacing_floor > 0.0f &&
            std::isfinite(options.edge_local_factor) && options.edge_local_factor > 0.0f &&
            std::isfinite(options.edge_ceiling_factor) && options.edge_ceiling_factor > 0.0f;
        const std::size_t sample_count = std::min(points.size(), options.first_open_vertex);
        std::vector<float> local2(
            use_edge_cap ? sample_count : 0u,
            std::numeric_limits<float>::infinity());

        auto record_tet_local_spacing = [&](const std::uint32_t c0,
                                            const std::uint32_t c1,
                                            const std::uint32_t c2,
                                            const std::uint32_t c3) {
            if (!use_edge_cap) {
                return;
            }
            const std::uint32_t cv[4] = {c0, c1, c2, c3};
            for (const auto& edge : kTetEdges) {
                const std::uint32_t a = cv[edge[0]];
                const std::uint32_t b = cv[edge[1]];
                if (a >= sample_count || b >= sample_count) {
                    continue;
                }
                const glm::dvec3 d = points[a] - points[b];
                const float d2 = static_cast<float>(glm::dot(d, d));
                if (d2 < local2[a]) {
                    local2[a] = d2;
                }
                if (d2 < local2[b]) {
                    local2[b] = d2;
                }
            }
        };

        constexpr std::size_t kBoundedKdBlockTarget = 3'000'000u;
        constexpr std::size_t kMaxExteriorBlockCameras = 64u;

        struct KdBox {
            glm::dvec3 lo{0.0};
            glm::dvec3 hi{0.0};
            std::array<bool, 3> is_min_face{true, true, true};
            std::array<bool, 3> is_max_face{true, true, true};
        };

        auto is_kept_scale_sample_tet = [&](const std::uint32_t v0,
                                            const std::uint32_t v1,
                                            const std::uint32_t v2,
                                            const std::uint32_t v3,
                                            const double edge_ceiling_sq) noexcept -> bool {
            if (v0 >= sample_count || v1 >= sample_count ||
                v2 >= sample_count || v3 >= sample_count) {
                return false;
            }
            const std::uint32_t cv[4] = {v0, v1, v2, v3};
            for (const auto& edge : kTetEdges) {
                const glm::dvec3 d = points[cv[edge[0]]] - points[cv[edge[1]]];
                if (glm::dot(d, d) > edge_ceiling_sq) {
                    return false;
                }
            }
            return true;
        };

        auto build_balanced_kd_boxes = [&](
            const std::size_t target_pts,
            const glm::dvec3& smin,
            const glm::dvec3& smax) -> std::vector<KdBox> {
            std::vector<KdBox> boxes;
            if (sample_count == 0u) {
                return boxes;
            }

            struct SplitTask {
                std::size_t begin = 0u;
                std::size_t end = 0u;
                KdBox box;
            };
            std::vector<std::uint32_t> order(sample_count);
            std::iota(order.begin(), order.end(), 0u);
            std::vector<SplitTask> tasks;
            tasks.push_back({0u, sample_count, KdBox{smin, smax, {true, true, true}, {true, true, true}}});

            while (!tasks.empty()) {
                const SplitTask task = tasks.back();
                tasks.pop_back();
                const std::size_t n = task.end - task.begin;
                if (n <= target_pts) {
                    boxes.push_back(task.box);
                    continue;
                }
                int axis = 0;
                double best_span = task.box.hi[0] - task.box.lo[0];
                for (int a = 1; a < 3; ++a) {
                    const double sp = task.box.hi[a] - task.box.lo[a];
                    if (sp > best_span) {
                        best_span = sp;
                        axis = a;
                    }
                }
                if (!(best_span > 1e-9)) {
                    boxes.push_back(task.box);
                    continue;
                }
                const std::size_t mid = task.begin + n / 2u;
                std::nth_element(
                    order.begin() + static_cast<std::ptrdiff_t>(task.begin),
                    order.begin() + static_cast<std::ptrdiff_t>(mid),
                    order.begin() + static_cast<std::ptrdiff_t>(task.end),
                    [&](const std::uint32_t a, const std::uint32_t b) {
                        return points[a][axis] < points[b][axis];
                    });
                const double split = points[order[mid]][axis];
                if (!(split > task.box.lo[axis] && split < task.box.hi[axis])) {
                    boxes.push_back(task.box);
                    continue;
                }
                SplitTask left = task;
                SplitTask right = task;
                left.end = mid;
                left.box.hi[axis] = split;
                left.box.is_max_face[axis] = false;
                right.begin = mid;
                right.box.lo[axis] = split;
                right.box.is_min_face[axis] = false;
                tasks.push_back(left);
                tasks.push_back(right);
            }
            return boxes;
        };

        double tri_s = 0.0;
        double scan_s = 0.0;
        if (use_edge_cap && points.size() > single_limit) {
            // Bounded-halo KD-tree blocked Delaunay (only when total point count exceeds
            // single_limit). Filters camera anchors to block halo (+ bounded nearest exterior
            // cameras when touching an outer boundary or when no cameras fall inside the halo)
            // and expands halo up to 8x edge_ceiling if any kept-scale crossing tet's
            // circumsphere pokes past an interior halo face.
            glm::dvec3 smin(std::numeric_limits<double>::max());
            glm::dvec3 smax(std::numeric_limits<double>::lowest());
            for (std::size_t i = 0; i < sample_count; ++i) {
                smin = glm::min(smin, points[i]);
                smax = glm::max(smax, points[i]);
            }
            const glm::dvec3 sorigin = 0.5 * (smin + smax);
            const std::size_t kd_target = options.block_target_points > 0u
                                              ? options.block_target_points
                                              : std::min(kBoundedKdBlockTarget, single_limit);
            const double edge_ceiling =
                static_cast<double>(options.edge_ceiling_factor) * static_cast<double>(options.spacing_floor);
            const double edge_ceiling_sq = edge_ceiling * edge_ceiling;
            const double base_margin = std::max(2.0 * edge_ceiling, 1e-6 * global_diag);
            const double max_margin = std::max(8.0 * edge_ceiling, base_margin);
            const std::vector<KdBox> boxes = build_balanced_kd_boxes(kd_target, smin, smax);
            LOG_INFO("Mesh: KD-blocked Delaunay using {} blocks (~{:.2f}M pts/block, {:.3f}-{:.3f} m halo, {} camera anchors)",
                     boxes.size(),
                     static_cast<double>(sample_count) / (1e6 * static_cast<double>(std::max<std::size_t>(boxes.size(), 1u))),
                     base_margin,
                     max_margin,
                     points.size() - sample_count);

            std::unordered_set<CanonicalTet, CanonicalTetHash> unique_tets;
            std::vector<std::uint32_t> local_to_global;
            std::vector<double> flat_local;
            std::vector<std::pair<double, std::uint32_t>> exterior_cams;
            std::vector<CanonicalTet> owned_crossing_tets;
            std::vector<std::array<std::uint32_t, 4>> owned_all_tets;
            bool any_non_coplanar = false;
            std::size_t total_owned_tets = 0u;

            for (std::size_t bi = 0; bi < boxes.size(); ++bi) {
                if (stop.stop_requested()) {
                    return std::unexpected("Cancelled during KD-blocked Delaunay triangulation");
                }
                const KdBox& box = boxes[bi];
                const bool touches_outer_boundary =
                    box.is_min_face[0] || box.is_min_face[1] || box.is_min_face[2] ||
                    box.is_max_face[0] || box.is_max_face[1] || box.is_max_face[2];

                double margin = base_margin;
                bool block_done = false;
                bool block_had_cells = false;
                std::size_t owned_here = 0u;
                [[maybe_unused]] GEO::index_t last_nc = 0u;

                while (!block_done) {
                    if (stop.stop_requested()) {
                        return std::unexpected("Cancelled during KD-blocked Delaunay expansion");
                    }
                    glm::dvec3 elo = box.lo - glm::dvec3(margin);
                    glm::dvec3 ehi = box.hi + glm::dvec3(margin);
                    bool covers_all_samples = true;
                    for (int axis = 0; axis < 3; ++axis) {
                        if (box.is_min_face[axis] || elo[axis] <= smin[axis]) {
                            elo[axis] = smin[axis];
                        } else {
                            covers_all_samples = false;
                        }
                        if (box.is_max_face[axis] || ehi[axis] >= smax[axis]) {
                            ehi[axis] = smax[axis];
                        } else {
                            covers_all_samples = false;
                        }
                    }

                    local_to_global.clear();
                    flat_local.clear();
                    for (std::size_t gi = 0; gi < sample_count; ++gi) {
                        const auto& p = points[gi];
                        if (p.x < elo.x || p.x > ehi.x ||
                            p.y < elo.y || p.y > ehi.y ||
                            p.z < elo.z || p.z > ehi.z) {
                            continue;
                        }
                        local_to_global.push_back(static_cast<std::uint32_t>(gi));
                        flat_local.push_back(p.x);
                        flat_local.push_back(p.y);
                        flat_local.push_back(p.z);
                    }

                    bool any_cam_in_halo = false;
                    exterior_cams.clear();
                    for (std::size_t oi = sample_count; oi < points.size(); ++oi) {
                        const auto& p = points[oi];
                        if (p.x >= elo.x && p.x <= ehi.x &&
                            p.y >= elo.y && p.y <= ehi.y &&
                            p.z >= elo.z && p.z <= ehi.z) {
                            any_cam_in_halo = true;
                            local_to_global.push_back(static_cast<std::uint32_t>(oi));
                            flat_local.push_back(p.x);
                            flat_local.push_back(p.y);
                            flat_local.push_back(p.z);
                        } else {
                            const double d2 = squared_distance_to_box(p, box.lo, box.hi);
                            exterior_cams.emplace_back(d2, static_cast<std::uint32_t>(oi));
                        }
                    }
                    if (!exterior_cams.empty() && (touches_outer_boundary || !any_cam_in_halo)) {
                        const std::size_t take = std::min(kMaxExteriorBlockCameras, exterior_cams.size());
                        std::partial_sort(
                            exterior_cams.begin(),
                            exterior_cams.begin() + static_cast<std::ptrdiff_t>(take),
                            exterior_cams.end(),
                            [](const auto& a, const auto& b) {
                                return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
                            });
                        for (std::size_t k = 0; k < take; ++k) {
                            const std::uint32_t oi = exterior_cams[k].second;
                            const auto& p = points[oi];
                            local_to_global.push_back(oi);
                            flat_local.push_back(p.x);
                            flat_local.push_back(p.y);
                            flat_local.push_back(p.z);
                        }
                    }

                    if (local_to_global.size() < 4u) {
                        if (covers_all_samples || margin >= max_margin) {
                            block_done = true;
                            break;
                        }
                        margin = std::min(margin * 2.0, max_margin);
                        continue;
                    }

                    GEO::Delaunay_var del;
                    const auto ok = triangulate_points_bdel(flat_local, del);
                    if (!ok) {
                        return std::unexpected(ok.error());
                    }
                    if (!*ok) {
                        if (covers_all_samples || margin >= max_margin) {
                            block_done = true;
                            break;
                        }
                        margin = std::min(margin * 2.0, max_margin);
                        continue;
                    }

                    any_non_coplanar = true;
                    block_had_cells = true;
                    owned_crossing_tets.clear();
                    owned_all_tets.clear();
                    bool needs_expand = false;
                    const bool can_expand = !covers_all_samples && margin < max_margin;

                    const GEO::index_t nc = del->nb_cells();
                    last_nc = nc;
                    owned_here = 0u;
                    for (GEO::index_t c = 0; c < nc; ++c) {
                        if ((c & 0xFFFFu) == 0u && stop.stop_requested()) {
                            return std::unexpected("Cancelled during KD-block cell extraction");
                        }
                        const std::uint32_t v0 = local_to_global[del->cell_vertex(c, 0)];
                        const std::uint32_t v1 = local_to_global[del->cell_vertex(c, 1)];
                        const std::uint32_t v2 = local_to_global[del->cell_vertex(c, 2)];
                        const std::uint32_t v3 = local_to_global[del->cell_vertex(c, 3)];
                        const glm::dvec3 centroid =
                            0.25 * (points[v0] + points[v1] + points[v2] + points[v3]);
                        if (!in_half_open_box(centroid, box.lo, box.hi, box.is_min_face, box.is_max_face)) {
                            continue;
                        }
                        const std::uint32_t m = crossing_mask(v0, v1, v2, v3, occ, options.iso_level);
                        const bool is_crossing = (m != 0u && m != 15u);

                        if (can_expand && is_crossing &&
                            is_kept_scale_sample_tet(v0, v1, v2, v3, edge_ceiling_sq)) {
                            CanonicalTet st{{v0, v1, v2, v3}};
                            std::sort(st.v, st.v + 4u);
                            glm::dvec3 cc_rel(0.0);
                            double radius = 0.0;
                            const bool has_sphere = compute_circum_sphere(
                                points[st.v[0]] - sorigin,
                                points[st.v[1]] - sorigin,
                                points[st.v[2]] - sorigin,
                                points[st.v[3]] - sorigin,
                                cc_rel, radius);
                            if (!has_sphere || radius > 2.0 * max_margin ||
                                sphere_exits_interior_halo(
                                    cc_rel + sorigin, radius, elo, ehi, smin, smax,
                                    box.is_min_face, box.is_max_face)) {
                                needs_expand = true;
                                break;
                            }
                        }

                        ++owned_here;
                        owned_all_tets.push_back({v0, v1, v2, v3});
                        if (is_crossing) {
                            CanonicalTet ct{{v0, v1, v2, v3}};
                            std::sort(ct.v, ct.v + 4u);
                            owned_crossing_tets.push_back(ct);
                        }
                    }

                    if (needs_expand) {
                        margin = std::min(margin * 2.0, max_margin);
                        continue;
                    }
                    for (const auto& t : owned_all_tets) {
                        record_tet_local_spacing(t[0], t[1], t[2], t[3]);
                    }
                    for (const auto& ct : owned_crossing_tets) {
                        unique_tets.insert(ct);
                    }
                    total_owned_tets += owned_here;
                    block_done = true;
                }

                if (block_had_cells) {
                    ++block_count;
                }
                LOG_INFO("Mesh: Delaunay block {}/{}: {} input pts, {} tets ({} owned, halo {:.3f} m)",
                         bi + 1u, boxes.size(), local_to_global.size(), last_nc, owned_here, margin);
                report(0.1f + 0.65f * (static_cast<float>(bi + 1u) / static_cast<float>(boxes.size())),
                       std::format("Delaunay block {}/{}", bi + 1u, boxes.size()));
            }
            if (!any_non_coplanar || total_owned_tets == 0u) {
                return std::unexpected(
                    "Exact Delaunay produced zero tetrahedra across all KD blocks (input may be coplanar)");
            }
            crossing_tets.reserve(unique_tets.size());
            for (const auto& ct : unique_tets) {
                crossing_tets.emplace_back(ct.v[0], ct.v[1], ct.v[2], ct.v[3]);
            }
        } else if (points.size() <= single_limit) {
            report(0.1f, "Running global exact Delaunay triangulation");
            const auto t_tri0 = std::chrono::steady_clock::now();
            std::vector<double> flat(points.size() * 3u);
            tbb::parallel_for(
                tbb::blocked_range<std::size_t>(0u, points.size(), 16384u),
                [&](const tbb::blocked_range<std::size_t>& range) {
                    for (std::size_t i = range.begin(); i < range.end(); ++i) {
                        flat[i * 3u + 0u] = points[i].x;
                        flat[i * 3u + 1u] = points[i].y;
                        flat[i * 3u + 2u] = points[i].z;
                    }
                });
            GEO::Delaunay_var del;
            const auto ok = triangulate_points_bdel(flat, del);
            if (!ok) {
                return std::unexpected(ok.error());
            }
            if (!*ok) {
                return std::unexpected(
                    "Exact Delaunay produced zero tetrahedra (input is empty, duplicate, or coplanar)");
            }
            tri_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_tri0).count();
            std::vector<double>().swap(flat);

            const auto t_scan0 = std::chrono::steady_clock::now();
            block_count = 1u;
            const GEO::index_t nc = del->nb_cells();
            if (nc >= 65536u) {
                constexpr std::size_t kScanChunks = 64u;
                const std::size_t num_chunks = std::min<std::size_t>(kScanChunks, static_cast<std::size_t>(nc));
                std::vector<std::vector<glm::uvec4>> chunk_tets(num_chunks);
                std::vector<std::atomic<float>> atomic_local2(use_edge_cap ? sample_count : 0u);
                if (use_edge_cap) {
                    for (std::size_t i = 0; i < sample_count; ++i) {
                        atomic_local2[i].store(std::numeric_limits<float>::infinity(), std::memory_order_relaxed);
                    }
                }
                std::atomic<bool> cancelled{false};
                const auto* del_ptr = del.get();

                tbb::parallel_for(
                    tbb::blocked_range<std::size_t>(0u, num_chunks, 1u),
                    [&](const tbb::blocked_range<std::size_t>& range) {
                        for (std::size_t ci = range.begin(); ci < range.end(); ++ci) {
                            const GEO::index_t c_begin =
                                static_cast<GEO::index_t>((static_cast<std::uint64_t>(nc) * ci) / num_chunks);
                            const GEO::index_t c_end =
                                static_cast<GEO::index_t>((static_cast<std::uint64_t>(nc) * (ci + 1u)) / num_chunks);
                            auto& out_ct = chunk_tets[ci];
                            out_ct.reserve(static_cast<std::size_t>(c_end - c_begin) / 4u + 16u);
                            for (GEO::index_t c = c_begin; c < c_end; ++c) {
                                if ((c & 0xFFFFu) == 0u && stop.stop_requested()) {
                                    cancelled.store(true, std::memory_order_relaxed);
                                    return;
                                }
                                const std::uint32_t v0 = del_ptr->cell_vertex(c, 0);
                                const std::uint32_t v1 = del_ptr->cell_vertex(c, 1);
                                const std::uint32_t v2 = del_ptr->cell_vertex(c, 2);
                                const std::uint32_t v3 = del_ptr->cell_vertex(c, 3);
                                if (use_edge_cap) {
                                    const std::uint32_t cv[4] = {v0, v1, v2, v3};
                                    for (const auto& edge : kTetEdges) {
                                        const std::uint32_t a = cv[edge[0]];
                                        const std::uint32_t b = cv[edge[1]];
                                        if (a >= sample_count || b >= sample_count) {
                                            continue;
                                        }
                                        const glm::dvec3 d = points[a] - points[b];
                                        const float d2 = static_cast<float>(glm::dot(d, d));
                                        atomic_min_float(atomic_local2[a], d2);
                                        atomic_min_float(atomic_local2[b], d2);
                                    }
                                }
                                const std::uint32_t m = crossing_mask(v0, v1, v2, v3, occ, options.iso_level);
                                if (m != 0u && m != 15u) {
                                    out_ct.emplace_back(v0, v1, v2, v3);
                                }
                            }
                        }
                    });
                if (cancelled.load(std::memory_order_relaxed) || stop.stop_requested()) {
                    return std::unexpected("Cancelled during Delaunay cell extraction");
                }
                if (use_edge_cap) {
                    for (std::size_t i = 0; i < sample_count; ++i) {
                        local2[i] = atomic_local2[i].load(std::memory_order_relaxed);
                    }
                }
                std::size_t total_ct = 0u;
                for (const auto& ct : chunk_tets) {
                    total_ct += ct.size();
                }
                crossing_tets.reserve(total_ct);
                for (auto& ct : chunk_tets) {
                    crossing_tets.insert(crossing_tets.end(), ct.begin(), ct.end());
                    std::vector<glm::uvec4>().swap(ct);
                }
            } else {
                crossing_tets.reserve(static_cast<std::size_t>(nc) / 4u + 16u);
                for (GEO::index_t c = 0; c < nc; ++c) {
                    if ((c & 0xFFFFu) == 0u && stop.stop_requested()) {
                        return std::unexpected("Cancelled during Delaunay cell extraction");
                    }
                    const std::uint32_t v0 = del->cell_vertex(c, 0);
                    const std::uint32_t v1 = del->cell_vertex(c, 1);
                    const std::uint32_t v2 = del->cell_vertex(c, 2);
                    const std::uint32_t v3 = del->cell_vertex(c, 3);
                    record_tet_local_spacing(v0, v1, v2, v3);
                    const std::uint32_t m = crossing_mask(v0, v1, v2, v3, occ, options.iso_level);
                    if (m != 0u && m != 15u) {
                        crossing_tets.emplace_back(v0, v1, v2, v3);
                    }
                }
            }
            scan_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_scan0).count();
        } else {
            // Circumsphere-verified spatial block stitching with zero distant camera injection.
            const glm::dvec3 gorigin = 0.5 * (gmin + gmax);
            std::array<int, 3> dims{};
            choose_block_grid(points.size(), target_block_pts, extent, dims);

            std::unordered_set<CanonicalTet, CanonicalTetHash> unique_tets;
            const int total_cells = dims[0] * dims[1] * dims[2];
            int done_cells = 0;
            bool any_non_coplanar = false;
            std::vector<std::uint32_t> local_to_global;
            std::vector<double> flat_local;

            for (int iz = 0; iz < dims[2]; ++iz) {
                for (int iy = 0; iy < dims[1]; ++iy) {
                    for (int ix = 0; ix < dims[0]; ++ix) {
                        if (stop.stop_requested()) {
                            return std::unexpected("Cancelled during blocked Delaunay triangulation");
                        }
                        const std::array<int, 3> idx = {ix, iy, iz};
                        const std::array<bool, 3> is_min_face = {ix == 0, iy == 0, iz == 0};
                        const std::array<bool, 3> is_max_face = {
                            ix == dims[0] - 1, iy == dims[1] - 1, iz == dims[2] - 1};
                        glm::dvec3 core_min(0.0);
                        glm::dvec3 core_max(0.0);
                        double max_core_step = 0.0;
                        for (int axis = 0; axis < 3; ++axis) {
                            const double step = extent[axis] / static_cast<double>(dims[axis]);
                            core_min[axis] = gmin[axis] + static_cast<double>(idx[axis]) * step;
                            core_max[axis] = is_max_face[axis]
                                                 ? gmax[axis]
                                                 : gmin[axis] + static_cast<double>(idx[axis] + 1) * step;
                            max_core_step = std::max(max_core_step, step);
                        }

                        double margin = std::max(0.35 * max_core_step, 1e-6 * global_diag);
                        bool block_complete = false;
                        bool block_had_cells = false;
                        std::vector<CanonicalTet> owned_tets;

                        while (!block_complete) {
                            if (stop.stop_requested()) {
                                return std::unexpected("Cancelled during blocked Delaunay expansion");
                            }
                            glm::dvec3 halo_min = core_min - glm::dvec3(margin);
                            glm::dvec3 halo_max = core_max + glm::dvec3(margin);
                            bool covers_all = true;
                            for (int axis = 0; axis < 3; ++axis) {
                                if (is_min_face[axis] || halo_min[axis] <= gmin[axis]) {
                                    halo_min[axis] = gmin[axis];
                                } else {
                                    covers_all = false;
                                }
                                if (is_max_face[axis] || halo_max[axis] >= gmax[axis]) {
                                    halo_max[axis] = gmax[axis];
                                } else {
                                    covers_all = false;
                                }
                            }

                            local_to_global.clear();
                            for (std::uint32_t gi = 0; gi < static_cast<std::uint32_t>(points.size()); ++gi) {
                                const auto& p = points[gi];
                                if (p.x >= halo_min.x && p.x <= halo_max.x &&
                                    p.y >= halo_min.y && p.y <= halo_max.y &&
                                    p.z >= halo_min.z && p.z <= halo_max.z) {
                                    local_to_global.push_back(gi);
                                }
                            }

                            if (local_to_global.size() < 4u) {
                                if (covers_all) {
                                    block_complete = true;
                                    break;
                                }
                                margin *= 2.0;
                                continue;
                            }

                            flat_local.resize(local_to_global.size() * 3u);
                            for (std::size_t li = 0; li < local_to_global.size(); ++li) {
                                const auto& p = points[local_to_global[li]];
                                flat_local[li * 3u + 0u] = p.x;
                                flat_local[li * 3u + 1u] = p.y;
                                flat_local[li * 3u + 2u] = p.z;
                            }

                            GEO::Delaunay_var del;
                            const auto ok = triangulate_points_bdel(flat_local, del);
                            if (!ok) {
                                return std::unexpected(ok.error());
                            }
                            if (!*ok) {
                                if (covers_all) {
                                    return std::unexpected(
                                        "Exact Delaunay produced zero tetrahedra (input is empty, duplicate, or coplanar)");
                                }
                                margin *= 2.0;
                                continue;
                            }

                            any_non_coplanar = true;
                            block_had_cells = true;
                            owned_tets.clear();
                            bool needs_expand = false;

                            const GEO::index_t nc = del->nb_cells();
                            for (GEO::index_t c = 0; c < nc; ++c) {
                                CanonicalTet ct;
                                for (GEO::index_t lv = 0; lv < 4u; ++lv) {
                                    ct.v[lv] = local_to_global[del->cell_vertex(c, lv)];
                                }
                                const std::uint32_t m =
                                    crossing_mask(ct.v[0], ct.v[1], ct.v[2], ct.v[3], occ, options.iso_level);
                                const bool is_crossing = (m != 0u && m != 15u);
                                if (covers_all && !is_crossing) {
                                    continue;
                                }
                                std::sort(ct.v, ct.v + 4u);

                                const glm::dvec3& p0 = points[ct.v[0]];
                                const glm::dvec3& p1 = points[ct.v[1]];
                                const glm::dvec3& p2 = points[ct.v[2]];
                                const glm::dvec3& p3 = points[ct.v[3]];

                                glm::dvec3 cc_rel(0.0);
                                double radius = 0.0;
                                const bool has_sphere = compute_circum_sphere(
                                    p0 - gorigin, p1 - gorigin, p2 - gorigin, p3 - gorigin,
                                    cc_rel, radius);
                                const bool usable_sphere = has_sphere && radius <= 2.0 * global_diag;

                                // Verify ALL local Delaunay cells (crossing, interior non-crossing, and hull):
                                // if a cell's circumsphere touches `core` and exits an interior halo wall,
                                // or a near-coplanar/huge-radius cell touches `core`, expand the halo until
                                // the triangulation around `core` is certifiably globally Delaunay.
                                if (!covers_all) {
                                    if (!usable_sphere) {
                                        if (tet_aabb_intersects_box(p0, p1, p2, p3, core_min, core_max)) {
                                            needs_expand = true;
                                            break;
                                        }
                                    } else {
                                        const glm::dvec3 cc = cc_rel + gorigin;
                                        if (sphere_intersects_box(cc, radius, core_min, core_max) &&
                                            sphere_exits_interior_halo(
                                                cc, radius, halo_min, halo_max, gmin, gmax,
                                                is_min_face, is_max_face)) {
                                            needs_expand = true;
                                            break;
                                        }
                                    }
                                }

                                const glm::dvec3 owner_pt =
                                    usable_sphere ? (cc_rel + gorigin) : (0.25 * (p0 + p1 + p2 + p3));
                                if (!in_half_open_box(owner_pt, core_min, core_max, is_min_face, is_max_face)) {
                                    continue;
                                }
                                if (use_edge_cap) {
                                    record_tet_local_spacing(ct.v[0], ct.v[1], ct.v[2], ct.v[3]);
                                }
                                if (!is_crossing) {
                                    continue;
                                }
                                owned_tets.push_back(ct);
                            }

                            if (needs_expand) {
                                margin *= 2.0;
                                continue;
                            }
                            for (const auto& ct : owned_tets) {
                                unique_tets.insert(ct);
                            }
                            block_complete = true;
                        }

                        if (block_had_cells) {
                            ++block_count;
                        }
                        ++done_cells;
                        report(0.1f + 0.65f * (static_cast<float>(done_cells) / static_cast<float>(total_cells)),
                               std::format("Delaunay block {}/{}", done_cells, total_cells));
                    }
                }
            }

            if (!any_non_coplanar) {
                return std::unexpected(
                    "Exact Delaunay produced zero tetrahedra across all blocks (input may be coplanar)");
            }
            crossing_tets.reserve(unique_tets.size());
            for (const auto& ct : unique_tets) {
                crossing_tets.emplace_back(ct.v[0], ct.v[1], ct.v[2], ct.v[3]);
            }
        }

        if (stop.stop_requested()) {
            return std::unexpected("Cancelled before MarchingTets extraction");
        }

        report(0.8f, "Extracting isosurface with MarchingTets");
        DelaunaySurfaceResult result;
        result.block_count = block_count;
        result.crossing_tets = crossing_tets.size();

        const bool has_unknown = !unknown_flags.empty() && unknown_flags.size() == points.size();
        const bool do_bisect = options.bisect_iters > 0 && static_cast<bool>(options.edge_occupancy_eval);

        const auto t_edges0 = std::chrono::steady_clock::now();
        // Filter unknown-only and zero-volume tets, orient positively, and collect unique cut edges.
        std::vector<glm::uvec4> valid_tets;
        valid_tets.reserve(crossing_tets.size());
        CutEdgeTable edge_table(crossing_tets.size() / 2u + 64u);
        std::vector<std::pair<std::uint32_t, std::uint32_t>> edge_endpoints;
        edge_endpoints.reserve(crossing_tets.size() / 2u + 64u);

        for (const auto& raw_tet : crossing_tets) {
            std::uint32_t v[4] = {raw_tet.x, raw_tet.y, raw_tet.z, raw_tet.w};
            if (v[0] >= points.size() || v[1] >= points.size() ||
                v[2] >= points.size() || v[3] >= points.size()) {
                continue;
            }
            const std::uint32_t init_m = crossing_mask(v[0], v[1], v[2], v[3], occ, options.iso_level);
            if (init_m == 0u || init_m == 15u) {
                continue;
            }
            if (has_unknown) {
                bool all_solid_unknown = true;
                for (int k = 0; k < 4; ++k) {
                    if (occ[v[k]] >= options.iso_level && unknown_flags[v[k]] == 0u) {
                        all_solid_unknown = false;
                        break;
                    }
                }
                if (all_solid_unknown) {
                    continue;
                }
            }
            const GEO::Sign orient = GEO::PCK::orient_3d(
                &points[v[0]].x, &points[v[1]].x, &points[v[2]].x, &points[v[3]].x);
            if (orient == GEO::ZERO) {
                continue;
            }
            if (orient == GEO::NEGATIVE) {
                std::swap(v[2], v[3]);
            }
            const std::uint32_t mask = crossing_mask(v[0], v[1], v[2], v[3], occ, options.iso_level);
            const auto& entry = kMarchingTetsTable[mask];
            for (std::uint8_t ti = 0; ti < entry.count; ++ti) {
                for (int c = 0; c < 3; ++c) {
                    const auto edge_id = static_cast<std::size_t>(entry.tris[ti][c]);
                    const std::uint32_t a = v[kTetEdges[edge_id][0]];
                    const std::uint32_t b = v[kTetEdges[edge_id][1]];
                    const std::uint32_t lo = std::min(a, b);
                    const std::uint32_t hi = std::max(a, b);
                    const std::uint64_t key = make_undirected_edge_key(lo, hi);
                    const auto next_id = static_cast<std::uint32_t>(edge_endpoints.size());
                    if (edge_table.insert_if_absent(key, next_id) == kNoEdgeVert) {
                        edge_endpoints.emplace_back(lo, hi);
                    }
                }
            }
            valid_tets.emplace_back(v[0], v[1], v[2], v[3]);
        }
        std::vector<glm::uvec4>().swap(crossing_tets);

        const double edges_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_edges0).count();
        const auto t_bisect0 = std::chrono::steady_clock::now();

        const std::size_t ne = edge_endpoints.size();
        result.mesh.vertices.resize(ne);
        const double iso_d = static_cast<double>(options.iso_level);

        if (do_bisect && ne > 0u) {
            std::vector<double> t_lo(ne, 0.0);
            std::vector<double> t_hi(ne, 1.0);
            std::vector<double> t_init(ne, 0.5);
            std::vector<std::uint8_t> lo_solid(ne, 0u);
            tbb::parallel_for(
                tbb::blocked_range<std::size_t>(0u, ne, 16384u),
                [&](const tbb::blocked_range<std::size_t>& range) {
                    for (std::size_t i = range.begin(); i < range.end(); ++i) {
                        const double fa = static_cast<double>(occ[edge_endpoints[i].first]);
                        const double fb = static_cast<double>(occ[edge_endpoints[i].second]);
                        lo_solid[i] = (fa >= iso_d) ? 1u : 0u;
                        const double df = fb - fa;
                        t_init[i] = (std::abs(df) > 1e-12)
                                        ? std::clamp((iso_d - fa) / df, 0.05, 0.95)
                                        : 0.5;
                    }
                });

            std::vector<glm::vec3> queries(ne);
            std::vector<float> eval_occ;

            for (int iter = 0; iter < options.bisect_iters; ++iter) {
                if (stop.stop_requested()) {
                    return std::unexpected("Cancelled during isosurface bisection");
                }
                report(0.82f + 0.14f * (static_cast<float>(iter) / static_cast<float>(options.bisect_iters)),
                       std::format("Refining isosurface crossings ({}/{})", iter + 1, options.bisect_iters));
                tbb::parallel_for(
                    tbb::blocked_range<std::size_t>(0u, ne, 16384u),
                    [&](const tbb::blocked_range<std::size_t>& range) {
                        for (std::size_t i = range.begin(); i < range.end(); ++i) {
                            const double t = (iter == 0) ? t_init[i] : 0.5 * (t_lo[i] + t_hi[i]);
                            const auto [a, b] = edge_endpoints[i];
                            const glm::dvec3 p = points[a] * (1.0 - t) + points[b] * t;
                            queries[i] = glm::vec3(p);
                        }
                    });

                std::string err;
                if (!options.edge_occupancy_eval(queries, eval_occ, err)) {
                    return std::unexpected(err.empty() ? "Edge occupancy evaluation failed" : err);
                }
                if (eval_occ.size() != ne) {
                    return std::unexpected("Edge occupancy evaluation returned unexpected size");
                }

                tbb::parallel_for(
                    tbb::blocked_range<std::size_t>(0u, ne, 16384u),
                    [&](const tbb::blocked_range<std::size_t>& range) {
                        for (std::size_t i = range.begin(); i < range.end(); ++i) {
                            const float fm = eval_occ[i];
                            if (!std::isfinite(fm)) {
                                continue;
                            }
                            const double t = (iter == 0) ? t_init[i] : 0.5 * (t_lo[i] + t_hi[i]);
                            const std::uint8_t mid_solid = (fm >= options.iso_level) ? 1u : 0u;
                            if (mid_solid == lo_solid[i]) {
                                t_lo[i] = t;
                            } else {
                                t_hi[i] = t;
                            }
                        }
                    });
            }

            tbb::parallel_for(
                tbb::blocked_range<std::size_t>(0u, ne, 16384u),
                [&](const tbb::blocked_range<std::size_t>& range) {
                    for (std::size_t i = range.begin(); i < range.end(); ++i) {
                        const double t = 0.5 * (t_lo[i] + t_hi[i]);
                        const auto [a, b] = edge_endpoints[i];
                        result.mesh.vertices[i] = glm::vec3(points[a] * (1.0 - t) + points[b] * t);
                    }
                });
        } else {
            tbb::parallel_for(
                tbb::blocked_range<std::size_t>(0u, ne, 16384u),
                [&](const tbb::blocked_range<std::size_t>& range) {
                    for (std::size_t i = range.begin(); i < range.end(); ++i) {
                        const auto [a, b] = edge_endpoints[i];
                        const double fa = static_cast<double>(occ[a]);
                        const double fb = static_cast<double>(occ[b]);
                        const double denom = fb - fa;
                        double t = 0.5;
                        if (std::abs(denom) > 1e-12) {
                            t = std::clamp((iso_d - fa) / denom, 0.0, 1.0);
                        }
                        result.mesh.vertices[i] = glm::vec3(points[a] * (1.0 - t) + points[b] * t);
                    }
                });
        }
        const double bisect_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_bisect0).count();
        const auto t_emit0 = std::chrono::steady_clock::now();
        std::vector<std::pair<std::uint32_t, std::uint32_t>>().swap(edge_endpoints);

        auto local_spacing_of = [&](const std::uint32_t v) noexcept -> float {
            if (v >= sample_count) {
                return options.spacing_floor;
            }
            const float d2 = local2[v];
            return std::isfinite(d2)
                       ? std::max(std::sqrt(d2), options.spacing_floor)
                       : options.spacing_floor;
        };

        result.mesh.faces.reserve(valid_tets.size() * 2u);
        for (const auto& vt : valid_tets) {
            const std::uint32_t v[4] = {vt.x, vt.y, vt.z, vt.w};
            const std::uint32_t mask = crossing_mask(v[0], v[1], v[2], v[3], occ, options.iso_level);
            const auto& entry = kMarchingTetsTable[mask];

            float cap2sq = std::numeric_limits<float>::infinity();
            if (use_edge_cap) {
                const float local_scale = std::min({
                    local_spacing_of(v[0]),
                    local_spacing_of(v[1]),
                    local_spacing_of(v[2]),
                    local_spacing_of(v[3]),
                });
                const float cap = std::min(
                    options.edge_ceiling_factor * options.spacing_floor,
                    options.edge_local_factor * local_scale);
                cap2sq = cap * cap;
            }

            for (std::uint8_t ti = 0; ti < entry.count; ++ti) {
                std::uint32_t tri[3]{};
                bool ok = true;
                for (int c = 0; c < 3; ++c) {
                    const auto edge_id = static_cast<std::size_t>(entry.tris[ti][c]);
                    const std::uint32_t a = v[kTetEdges[edge_id][0]];
                    const std::uint32_t b = v[kTetEdges[edge_id][1]];
                    const std::uint32_t vid = edge_table.find(make_undirected_edge_key(a, b));
                    if (vid == kNoEdgeVert) {
                        ok = false;
                        break;
                    }
                    tri[c] = vid;
                }
                if (!ok || tri[0] == tri[1] || tri[1] == tri[2] || tri[2] == tri[0]) {
                    continue;
                }
                if (use_edge_cap) {
                    const glm::vec3& p0 = result.mesh.vertices[tri[0]];
                    const glm::vec3& p1 = result.mesh.vertices[tri[1]];
                    const glm::vec3& p2 = result.mesh.vertices[tri[2]];
                    const glm::vec3 e0 = p1 - p0;
                    const glm::vec3 e1 = p2 - p1;
                    const glm::vec3 e2 = p0 - p2;
                    const float longest_sq = std::max({
                        glm::dot(e0, e0),
                        glm::dot(e1, e1),
                        glm::dot(e2, e2),
                    });
                    if (longest_sq > cap2sq) {
                        ++result.capped_faces;
                        continue;
                    }
                }
                result.mesh.faces.emplace_back(tri[0], tri[1], tri[2]);
            }
        }
        edge_table.release();
        std::vector<glm::uvec4>().swap(valid_tets);

        if (result.capped_faces > 0u) {
            compact_mesh_vertices_only(result.mesh);
        }

        const double emit_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_emit0).count();
        if (points.size() >= 100'000u) {
            LOG_INFO("Mesh: Delaunay breakdown ({:.2f}M pts, {:.2f}M cut edges): tri {:.2f}s, scan {:.2f}s, edges {:.2f}s, bisect {:.2f}s, emit {:.2f}s",
                     static_cast<double>(points.size()) / 1e6,
                     static_cast<double>(ne) / 1e6,
                     tri_s, scan_s, edges_s, bisect_s, emit_s);
        }

        report(1.0f, "Exact Delaunay surface extraction complete");
        return result;
    }

} // namespace geosun::splat::mesh
