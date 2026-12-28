/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/formats/rad_lod_builder.hpp"

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "io/atomic_output_path.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <numeric>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace geosun::splat::io {

    namespace {

        [[nodiscard]] inline float sigmoid_f(const float x) noexcept {
            if (x >= 0.0f) {
                const float e = std::exp(-x);
                return 1.0f / (1.0f + e);
            }
            const float e = std::exp(x);
            return e / (1.0f + e);
        }

        [[nodiscard]] inline float logit_f(const float p) noexcept {
            const float c = std::clamp(p, 1e-4f, 1.0f - 1e-4f);
            return std::log(c / (1.0f - c));
        }

        [[nodiscard]] inline std::uint64_t split_by_3_21(std::uint32_t x) noexcept {
            std::uint64_t v = static_cast<std::uint64_t>(x & 0x1FFFFFu);
            v = (v | (v << 32)) & 0x1F00000000FFFFULL;
            v = (v | (v << 16)) & 0x1F0000FF0000FFULL;
            v = (v | (v << 8)) & 0x100F00F00F00F00FULL;
            v = (v | (v << 4)) & 0x10C30C30C30C30C3ULL;
            v = (v | (v << 2)) & 0x1249249249249249ULL;
            return v;
        }

        [[nodiscard]] inline std::uint64_t morton_3d_63(
            const double x, const double y, const double z,
            const glm::dvec3& bmin, const glm::dvec3& inv_span) noexcept {
            constexpr double kMax21 = 2097151.0;
            const auto qx = static_cast<std::uint32_t>(std::clamp((x - bmin.x) * inv_span.x, 0.0, 1.0) * kMax21);
            const auto qy = static_cast<std::uint32_t>(std::clamp((y - bmin.y) * inv_span.y, 0.0, 1.0) * kMax21);
            const auto qz = static_cast<std::uint32_t>(std::clamp((z - bmin.z) * inv_span.z, 0.0, 1.0) * kMax21);
            return split_by_3_21(qx) | (split_by_3_21(qy) << 1) | (split_by_3_21(qz) << 2);
        }

        void morton_sort_records(std::vector<DiffuseSplatRecord>& recs) {
            if (recs.size() <= 1u) {
                return;
            }
            glm::dvec3 bmin(std::numeric_limits<double>::infinity());
            glm::dvec3 bmax(-std::numeric_limits<double>::infinity());
            for (const auto& r : recs) {
                bmin.x = std::min(bmin.x, static_cast<double>(r.x));
                bmin.y = std::min(bmin.y, static_cast<double>(r.y));
                bmin.z = std::min(bmin.z, static_cast<double>(r.z));
                bmax.x = std::max(bmax.x, static_cast<double>(r.x));
                bmax.y = std::max(bmax.y, static_cast<double>(r.y));
                bmax.z = std::max(bmax.z, static_cast<double>(r.z));
            }
            const glm::dvec3 inv_span(
                1.0 / std::max(1e-6, bmax.x - bmin.x),
                1.0 / std::max(1e-6, bmax.y - bmin.y),
                1.0 / std::max(1e-6, bmax.z - bmin.z));

            std::vector<std::pair<std::uint64_t, std::uint32_t>> keys;
            keys.reserve(recs.size());
            for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(recs.size()); ++i) {
                keys.emplace_back(morton_3d_63(recs[i].x, recs[i].y, recs[i].z, bmin, inv_span), i);
            }
            std::sort(keys.begin(), keys.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });
            std::vector<DiffuseSplatRecord> sorted;
            sorted.reserve(recs.size());
            for (const auto& kv : keys) {
                sorted.push_back(recs[kv.second]);
            }
            recs = std::move(sorted);
        }

        // Compact 3x3 symmetric Jacobi eigendecomposition: A = V * diag(evals) * V^T with det(V) = +1.
        void jacobi_eigen_sym3x3(double A[3][3], double V[3][3], double evals[3]) noexcept {
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    V[r][c] = (r == c) ? 1.0 : 0.0;
                }
            }
            for (int iter = 0; iter < 24; ++iter) {
                int p = 0;
                int q = 1;
                double max_off = std::abs(A[0][1]);
                if (const double a02 = std::abs(A[0][2]); a02 > max_off) {
                    max_off = a02;
                    p = 0;
                    q = 2;
                }
                if (const double a12 = std::abs(A[1][2]); a12 > max_off) {
                    max_off = a12;
                    p = 1;
                    q = 2;
                }
                const double scale = std::max(1.0, std::abs(A[0][0]) + std::abs(A[1][1]) + std::abs(A[2][2]));
                if (!(max_off > 1e-15 * scale)) {
                    break;
                }
                const double app = A[p][p];
                const double aqq = A[q][q];
                const double apq = A[p][q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                                     ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                     : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;

                A[p][p] = app - t * apq;
                A[q][q] = aqq + t * apq;
                A[p][q] = 0.0;
                A[q][p] = 0.0;

                const int r = 3 - p - q;
                const double arp = A[r][p];
                const double arq = A[r][q];
                A[r][p] = A[p][r] = c * arp - s * arq;
                A[r][q] = A[q][r] = s * arp + c * arq;

                for (int row = 0; row < 3; ++row) {
                    const double vrp = V[row][p];
                    const double vrq = V[row][q];
                    V[row][p] = c * vrp - s * vrq;
                    V[row][q] = s * vrp + c * vrq;
                }
            }

            // Guarantee right-handed orthonormal basis (det(V) = +1).
            const double det =
                V[0][0] * (V[1][1] * V[2][2] - V[1][2] * V[2][1]) -
                V[0][1] * (V[1][0] * V[2][2] - V[1][2] * V[2][0]) +
                V[0][2] * (V[1][0] * V[2][1] - V[1][1] * V[2][0]);
            if (det < 0.0) {
                V[0][2] = -V[0][2];
                V[1][2] = -V[1][2];
                V[2][2] = -V[2][2];
            }
            for (int k = 0; k < 3; ++k) {
                evals[k] = std::max(1e-10, std::isfinite(A[k][k]) ? A[k][k] : 1e-10);
            }
        }

        // Converts right-handed rotation matrix R (det = +1) to canonical unit quaternion (w >= 0, x, y, z).
        void rot_matrix_to_quat(const double R[3][3], float out_rot[4]) noexcept {
            double qw = 1.0;
            double qx = 0.0;
            double qy = 0.0;
            double qz = 0.0;
            const double tr = R[0][0] + R[1][1] + R[2][2];
            if (tr > 0.0) {
                const double s = 2.0 * std::sqrt(std::max(1e-30, tr + 1.0));
                qw = 0.25 * s;
                qx = (R[2][1] - R[1][2]) / s;
                qy = (R[0][2] - R[2][0]) / s;
                qz = (R[1][0] - R[0][1]) / s;
            } else if (R[0][0] > R[1][1] && R[0][0] > R[2][2]) {
                const double s = 2.0 * std::sqrt(std::max(1e-30, 1.0 + R[0][0] - R[1][1] - R[2][2]));
                qw = (R[2][1] - R[1][2]) / s;
                qx = 0.25 * s;
                qy = (R[0][1] + R[1][0]) / s;
                qz = (R[0][2] + R[2][0]) / s;
            } else if (R[1][1] > R[2][2]) {
                const double s = 2.0 * std::sqrt(std::max(1e-30, 1.0 + R[1][1] - R[0][0] - R[2][2]));
                qw = (R[0][2] - R[2][0]) / s;
                qx = (R[0][1] + R[1][0]) / s;
                qy = 0.25 * s;
                qz = (R[1][2] + R[2][1]) / s;
            } else {
                const double s = 2.0 * std::sqrt(std::max(1e-30, 1.0 + R[2][2] - R[0][0] - R[1][1]));
                qw = (R[1][0] - R[0][1]) / s;
                qx = (R[0][2] + R[2][0]) / s;
                qy = (R[1][2] + R[2][1]) / s;
                qz = 0.25 * s;
            }
            const double qn = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
            if (qn > 1e-12 && std::isfinite(qn)) {
                const double inv = (qw < 0.0) ? (-1.0 / qn) : (1.0 / qn);
                out_rot[0] = static_cast<float>(qw * inv);
                out_rot[1] = static_cast<float>(qx * inv);
                out_rot[2] = static_cast<float>(qy * inv);
                out_rot[3] = static_cast<float>(qz * inv);
            } else {
                out_rot[0] = 1.0f;
                out_rot[1] = 0.0f;
                out_rot[2] = 0.0f;
                out_rot[3] = 0.0f;
            }
        }

        // Moment-matched spatial cluster reduction along Morton-ordered groups of `ratio` splats:
        // preserves 1st moment (opacity-area-weighted centroid), full 3x3 world-space 2nd moment
        // Sigma = sum_i w_hat_i * (R_i * diag(s_i^2) * R_i^T + (mu_i - mu_bar)(mu_i - mu_bar)^T),
        // opacity-area-weighted SH0 color, and attenuated coverage opacity (1 - prod(1 - 0.5 * alpha_i)).
        [[nodiscard]] std::vector<DiffuseSplatRecord> moment_match_cluster(
            const std::span<const DiffuseSplatRecord> src,
            const std::uint32_t ratio) {
            if (src.empty()) {
                return {};
            }
            const std::size_t step = std::max<std::size_t>(2u, ratio);
            const std::size_t out_n = (src.size() + step - 1u) / step;
            std::vector<DiffuseSplatRecord> out;
            out.reserve(out_n);

            for (std::size_t base = 0; base < src.size(); base += step) {
                const std::size_t end = std::min(src.size(), base + step);
                const std::size_t cnt = end - base;
                if (cnt == 1u) {
                    out.push_back(src[base]);
                    continue;
                }
                double w_sum = 0.0;
                double mx = 0.0, my = 0.0, mz = 0.0;
                double c0 = 0.0, c1 = 0.0, c2 = 0.0;
                double transp = 1.0;
                for (std::size_t i = base; i < end; ++i) {
                    const auto& r = src[i];
                    const double a = std::clamp(static_cast<double>(sigmoid_f(r.opacity)), 1e-4, 0.9999);
                    const double s_max = std::exp(std::clamp(
                        static_cast<double>(std::max({r.scale[0], r.scale[1], r.scale[2]})), -10.0, 5.0));
                    const double w = a * std::max(1e-6, s_max * s_max);
                    w_sum += w;
                    mx += w * static_cast<double>(r.x);
                    my += w * static_cast<double>(r.y);
                    mz += w * static_cast<double>(r.z);
                    c0 += w * static_cast<double>(r.f_dc[0]);
                    c1 += w * static_cast<double>(r.f_dc[1]);
                    c2 += w * static_cast<double>(r.f_dc[2]);
                    transp *= (1.0 - a * 0.5);
                }
                const double inv_w = 1.0 / std::max(1e-12, w_sum);
                mx *= inv_w;
                my *= inv_w;
                mz *= inv_w;

                double cov00 = 0.0, cov01 = 0.0, cov02 = 0.0;
                double cov11 = 0.0, cov12 = 0.0, cov22 = 0.0;
                for (std::size_t i = base; i < end; ++i) {
                    const auto& r = src[i];
                    const double a = std::clamp(static_cast<double>(sigmoid_f(r.opacity)), 1e-4, 0.9999);
                    const double sx = std::exp(std::clamp(static_cast<double>(r.scale[0]), -10.0, 5.0));
                    const double sy = std::exp(std::clamp(static_cast<double>(r.scale[1]), -10.0, 5.0));
                    const double sz = std::exp(std::clamp(static_cast<double>(r.scale[2]), -10.0, 5.0));
                    const double s_max = std::max({sx, sy, sz});
                    const double w = a * std::max(1e-6, s_max * s_max);

                    // Normalize input quaternion (w, x, y, z) before constructing rotation matrix R_i.
                    double qw = static_cast<double>(r.rot[0]);
                    double qx = static_cast<double>(r.rot[1]);
                    double qy = static_cast<double>(r.rot[2]);
                    double qz = static_cast<double>(r.rot[3]);
                    const double qn = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
                    if (qn > 1e-9 && std::isfinite(qn)) {
                        const double inv_qn = 1.0 / qn;
                        qw *= inv_qn;
                        qx *= inv_qn;
                        qy *= inv_qn;
                        qz *= inv_qn;
                    } else {
                        qw = 1.0;
                        qx = qy = qz = 0.0;
                    }

                    const double r00 = 1.0 - 2.0 * (qy * qy + qz * qz);
                    const double r01 = 2.0 * (qx * qy - qw * qz);
                    const double r02 = 2.0 * (qx * qz + qw * qy);
                    const double r10 = 2.0 * (qx * qy + qw * qz);
                    const double r11 = 1.0 - 2.0 * (qx * qx + qz * qz);
                    const double r12 = 2.0 * (qy * qz - qw * qx);
                    const double r20 = 2.0 * (qx * qz - qw * qy);
                    const double r21 = 2.0 * (qy * qz + qw * qx);
                    const double r22 = 1.0 - 2.0 * (qx * qx + qy * qy);

                    const double vx = sx * sx;
                    const double vy = sy * sy;
                    const double vz = sz * sz;
                    const double dx = static_cast<double>(r.x) - mx;
                    const double dy = static_cast<double>(r.y) - my;
                    const double dz = static_cast<double>(r.z) - mz;

                    cov00 += w * (vx * r00 * r00 + vy * r01 * r01 + vz * r02 * r02 + dx * dx);
                    cov01 += w * (vx * r00 * r10 + vy * r01 * r11 + vz * r02 * r12 + dx * dy);
                    cov02 += w * (vx * r00 * r20 + vy * r01 * r21 + vz * r02 * r22 + dx * dz);
                    cov11 += w * (vx * r10 * r10 + vy * r11 * r11 + vz * r12 * r12 + dy * dy);
                    cov12 += w * (vx * r10 * r20 + vy * r11 * r21 + vz * r12 * r22 + dy * dz);
                    cov22 += w * (vx * r20 * r20 + vy * r21 * r21 + vz * r22 * r22 + dz * dz);
                }

                double cov[3][3] = {
                    {cov00 * inv_w, cov01 * inv_w, cov02 * inv_w},
                    {cov01 * inv_w, cov11 * inv_w, cov12 * inv_w},
                    {cov02 * inv_w, cov12 * inv_w, cov22 * inv_w},
                };
                double eig_vecs[3][3]{};
                double eig_vals[3]{};
                jacobi_eigen_sym3x3(cov, eig_vecs, eig_vals);

                DiffuseSplatRecord merged{};
                merged.x = static_cast<float>(mx);
                merged.y = static_cast<float>(my);
                merged.z = static_cast<float>(mz);
                merged.f_dc[0] = static_cast<float>(c0 * inv_w);
                merged.f_dc[1] = static_cast<float>(c1 * inv_w);
                merged.f_dc[2] = static_cast<float>(c2 * inv_w);
                merged.scale[0] = static_cast<float>(0.5 * std::log(eig_vals[0]));
                merged.scale[1] = static_cast<float>(0.5 * std::log(eig_vals[1]));
                merged.scale[2] = static_cast<float>(0.5 * std::log(eig_vals[2]));
                rot_matrix_to_quat(eig_vecs, merged.rot);
                merged.opacity = logit_f(static_cast<float>(std::clamp(1.0 - transp, 1e-4, 0.995)));
                out.push_back(merged);
            }
            return out;
        }

        // Accumulates compressed pages into a temporary spill stream so leaf RAM is freed immediately.
        struct StagedRadBuilder {
            RadBuildConfig cfg;
            float scene_scale = 1.0f;
            std::filesystem::path spill_path;
            std::ofstream spill_out;
            std::uint64_t spill_cursor = 0;

            struct StagedPage {
                RadPageHeader hdr{};
                std::uint64_t spill_offset = 0;
                std::vector<std::uint32_t> children_local; // indices into `staged_pages`
            };
            struct TileRootEntry {
                std::uint32_t page_id = 0;
                std::vector<DiffuseSplatRecord> summary_splats;
            };
            std::vector<StagedPage> staged_pages;
            std::vector<TileRootEntry> tile_roots;
            std::uint64_t total_leaves = 0;
            std::uint32_t max_lod_seen = 0;

            [[nodiscard]] std::expected<void, std::string> init(
                const std::filesystem::path& output_rad_path,
                const RadBuildConfig& config,
                const float scale) {
                cfg = config;
                if (cfg.page_splats < 1024u) {
                    cfg.page_splats = 1024u;
                }
                if (cfg.cluster_ratio < 2u) {
                    cfg.cluster_ratio = 2u;
                }
                if (cfg.max_tile_root_splats < 1u) {
                    cfg.max_tile_root_splats = 1u;
                }
                scene_scale = scale > 0.0f ? scale : 1.0f;
                if (const auto parent = output_rad_path.parent_path(); !parent.empty()) {
                    std::error_code ec;
                    (void)core::native_fs::create_directories(parent, ec);
                    if (ec) {
                        return std::unexpected(std::format(
                            "Failed creating RAD output dir '{}': {}",
                            core::path_to_utf8(parent), ec.message()));
                    }
                }
                spill_path = make_atomic_staging_path(output_rad_path, ".radspill.pending");
                if (!core::open_file_for_write(spill_path, std::ios::binary | std::ios::trunc, spill_out)) {
                    return std::unexpected("Cannot open RAD staging spill file");
                }
                return {};
            }

            ~StagedRadBuilder() {
                if (spill_out.is_open()) {
                    spill_out.close();
                }
                remove_file_if_exists(spill_path);
            }

            [[nodiscard]] std::expected<std::uint32_t, std::string> append_page(
                const std::span<const DiffuseSplatRecord> recs,
                const std::uint32_t lod_level,
                std::vector<std::uint32_t> children) {
                RadPageHeader hdr{};
                hdr.lod_level = lod_level;
                glm::dvec3 child_min(std::numeric_limits<double>::infinity());
                glm::dvec3 child_max(-std::numeric_limits<double>::infinity());
                float max_child_err = 0.0f;
                const bool has_children = !children.empty();
                if (has_children) {
                    for (const std::uint32_t cid : children) {
                        const auto& ch = staged_pages[cid].hdr;
                        for (int a = 0; a < 3; ++a) {
                            child_min[a] = std::min(child_min[a], ch.origin[a]);
                            child_max[a] = std::max(child_max[a], ch.origin[a] + static_cast<double>(ch.extent[a]));
                        }
                        max_child_err = std::max(max_child_err, ch.geometric_error_m);
                    }
                }
                std::vector<RadQuantSplat> quant;
                quantize_rad_page(
                    recs,
                    hdr,
                    quant,
                    has_children ? &child_min : nullptr,
                    has_children ? &child_max : nullptr);
                if (has_children) {
                    hdr.geometric_error_m = std::max(hdr.geometric_error_m, max_child_err);
                }
                auto comp = compress_rad_page(quant, cfg.zstd_level);
                if (!comp) {
                    return std::unexpected(comp.error());
                }
                hdr.compressed_bytes = static_cast<std::uint64_t>(comp->size());
                if (!comp->empty()) {
                    spill_out.write(reinterpret_cast<const char*>(comp->data()),
                                    static_cast<std::streamsize>(comp->size()));
                    if (!spill_out) {
                        return std::unexpected("Failed writing compressed RAD page to spill file");
                    }
                }
                StagedPage sp;
                sp.hdr = hdr;
                sp.spill_offset = spill_cursor;
                sp.children_local = std::move(children);
                spill_cursor += hdr.compressed_bytes;
                const auto idx = static_cast<std::uint32_t>(staged_pages.size());
                staged_pages.push_back(std::move(sp));
                max_lod_seen = std::max(max_lod_seen, lod_level);
                return idx;
            }

            // Processes one spatial tile / chunk of disjoint Core splats into leaf + internal LoD pages,
            // guaranteeing exact per-parent spatial containment over its linked child pages.
            [[nodiscard]] std::expected<void, std::string> ingest_chunk(
                std::vector<DiffuseSplatRecord> chunk_splats,
                const std::stop_token stop) {
                std::erase_if(chunk_splats, [](const DiffuseSplatRecord& r) noexcept {
                    return !std::isfinite(r.x) || !std::isfinite(r.y) || !std::isfinite(r.z) ||
                           !std::isfinite(r.f_dc[0]) || !std::isfinite(r.f_dc[1]) || !std::isfinite(r.f_dc[2]) ||
                           !std::isfinite(r.opacity) ||
                           !std::isfinite(r.scale[0]) || !std::isfinite(r.scale[1]) || !std::isfinite(r.scale[2]) ||
                           !std::isfinite(r.rot[0]) || !std::isfinite(r.rot[1]) || !std::isfinite(r.rot[2]) || !std::isfinite(r.rot[3]);
                });
                if (chunk_splats.empty()) {
                    return {};
                }
                if (stop.stop_requested()) {
                    return std::unexpected("Cancelled during RAD build");
                }

                // Stage 1: 3D Morton spatial ordering inside the chunk.
                morton_sort_records(chunk_splats);
                total_leaves += static_cast<std::uint64_t>(chunk_splats.size());

                // Stage 2: Emit 64K-splat leaf pages (lod_level = 0), tracking each page's exact span.
                struct LevelPage {
                    std::uint32_t page_id = 0;
                    std::size_t begin = 0;
                    std::size_t end = 0;
                };
                std::vector<DiffuseSplatRecord> cur_splats = std::move(chunk_splats);
                std::vector<LevelPage> cur_level;
                for (std::size_t off = 0; off < cur_splats.size(); off += cfg.page_splats) {
                    if (stop.stop_requested()) {
                        return std::unexpected("Cancelled during RAD leaf paging");
                    }
                    const std::size_t n = std::min<std::size_t>(cfg.page_splats, cur_splats.size() - off);
                    auto pid = append_page(std::span<const DiffuseSplatRecord>(cur_splats.data() + off, n), 0u, {});
                    if (!pid) {
                        return std::unexpected(pid.error());
                    }
                    cur_level.push_back({*pid, off, off + n});
                }

                // Stage 3: Bottom-up per-batch moment-matched clustering until tile fits in 1 coarse root page.
                // Each parent page clusters EXCLUSIVELY the concatenated splats of its disjoint child pages [c0, c1).
                const std::size_t fanout = std::max<std::size_t>(2u, cfg.cluster_ratio);
                std::uint32_t lod = 0;
                while (cur_level.size() > 1u) {
                    if (stop.stop_requested()) {
                        return std::unexpected("Cancelled during RAD LoD clustering");
                    }
                    ++lod;
                    const std::size_t num_groups = (cur_level.size() + fanout - 1u) / fanout;
                    std::vector<DiffuseSplatRecord> next_splats;
                    std::vector<LevelPage> next_level;
                    next_level.reserve(num_groups);
                    for (std::size_t g = 0; g < num_groups; ++g) {
                        const std::size_t c0 = (g * cur_level.size()) / num_groups;
                        const std::size_t c1 = ((g + 1u) * cur_level.size()) / num_groups;
                        const std::size_t s_begin = cur_level[c0].begin;
                        const std::size_t s_end = cur_level[c1 - 1u].end;
                        auto parent_splats = moment_match_cluster(
                            std::span<const DiffuseSplatRecord>(cur_splats.data() + s_begin, s_end - s_begin),
                            static_cast<std::uint32_t>(fanout));
                        while (parent_splats.size() > cfg.page_splats) {
                            parent_splats = moment_match_cluster(parent_splats, static_cast<std::uint32_t>(fanout));
                        }
                        if (parent_splats.empty()) {
                            continue;
                        }
                        std::vector<std::uint32_t> kids;
                        kids.reserve(c1 - c0);
                        for (std::size_t ci = c0; ci < c1; ++ci) {
                            kids.push_back(cur_level[ci].page_id);
                        }
                        auto pid = append_page(parent_splats, lod, std::move(kids));
                        if (!pid) {
                            return std::unexpected(pid.error());
                        }
                        const std::size_t next_begin = next_splats.size();
                        next_splats.insert(next_splats.end(), parent_splats.begin(), parent_splats.end());
                        next_level.push_back({*pid, next_begin, next_splats.size()});
                    }
                    if (next_level.empty()) {
                        break;
                    }
                    cur_splats = std::move(next_splats);
                    cur_level = std::move(next_level);
                }

                if (!cur_level.empty()) {
                    // Retain a bounded coarse root summary for Stage-4 hierarchical upper-tree merge.
                    while (cur_splats.size() > cfg.max_tile_root_splats) {
                        cur_splats = moment_match_cluster(cur_splats, static_cast<std::uint32_t>(fanout));
                    }
                    tile_roots.push_back({cur_level.front().page_id, std::move(cur_splats)});
                }
                return {};
            }

            // Stage 4: Build a balanced hierarchical upper tree over all tile roots (bounded fanout <= max(4, cluster_ratio)),
            // lay out BFS page order so Chunk 0 is final page 0 and every parent's children are contiguous
            // [first_child_page, first_child_page + child_count), and atomically publish `.rad` + `.rad.meta`.
            [[nodiscard]] std::expected<RadBuildSummary, std::string> finalize_atomic(
                const std::filesystem::path& output_rad_path,
                const std::stop_token stop) {
                if (staged_pages.empty() || tile_roots.empty()) {
                    return std::unexpected("Cannot finalize empty RAD hierarchy");
                }
                if (stop.stop_requested()) {
                    return std::unexpected("Cancelled before RAD finalization");
                }

                // Single tile -> its root page IS Chunk 0 directly; multiple tiles -> Morton-sort tile roots
                // by page center and build a recursive upper hierarchy with bounded fan-out.
                std::uint32_t root_staged_idx = tile_roots.front().page_id;
                if (tile_roots.size() > 1u) {
                    glm::dvec3 bmin(std::numeric_limits<double>::infinity());
                    glm::dvec3 bmax(-std::numeric_limits<double>::infinity());
                    for (const auto& tr : tile_roots) {
                        const auto& h = staged_pages[tr.page_id].hdr;
                        for (int a = 0; a < 3; ++a) {
                            const double c = h.origin[a] + 0.5 * static_cast<double>(h.extent[a]);
                            bmin[a] = std::min(bmin[a], c);
                            bmax[a] = std::max(bmax[a], c);
                        }
                    }
                    const glm::dvec3 inv_span(
                        1.0 / std::max(1e-6, bmax.x - bmin.x),
                        1.0 / std::max(1e-6, bmax.y - bmin.y),
                        1.0 / std::max(1e-6, bmax.z - bmin.z));
                    std::vector<std::pair<std::uint64_t, std::size_t>> order;
                    order.reserve(tile_roots.size());
                    for (std::size_t i = 0; i < tile_roots.size(); ++i) {
                        const auto& h = staged_pages[tile_roots[i].page_id].hdr;
                        const double cx = h.origin[0] + 0.5 * static_cast<double>(h.extent[0]);
                        const double cy = h.origin[1] + 0.5 * static_cast<double>(h.extent[1]);
                        const double cz = h.origin[2] + 0.5 * static_cast<double>(h.extent[2]);
                        order.emplace_back(morton_3d_63(cx, cy, cz, bmin, inv_span), i);
                    }
                    std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) {
                        return a.first < b.first;
                    });
                    std::vector<TileRootEntry> cur_roots;
                    cur_roots.reserve(tile_roots.size());
                    for (const auto& kv : order) {
                        cur_roots.push_back(std::move(tile_roots[kv.second]));
                    }
                    tile_roots.clear();

                    const std::size_t upper_fanout = std::max<std::size_t>(4u, cfg.cluster_ratio);
                    const std::uint32_t cluster_step = std::max<std::uint32_t>(2u, cfg.cluster_ratio);
                    while (cur_roots.size() > 1u) {
                        if (stop.stop_requested()) {
                            return std::unexpected("Cancelled during RAD upper-tree finalization");
                        }
                        const std::size_t num_groups = (cur_roots.size() + upper_fanout - 1u) / upper_fanout;
                        std::vector<TileRootEntry> next_roots;
                        next_roots.reserve(num_groups);
                        for (std::size_t g = 0; g < num_groups; ++g) {
                            const std::size_t g0 = (g * cur_roots.size()) / num_groups;
                            const std::size_t g1 = ((g + 1u) * cur_roots.size()) / num_groups;
                            std::vector<std::uint32_t> kids;
                            kids.reserve(g1 - g0);
                            std::size_t total_group_splats = 0;
                            std::uint32_t max_child_lod = 0;
                            for (std::size_t ci = g0; ci < g1; ++ci) {
                                kids.push_back(cur_roots[ci].page_id);
                                total_group_splats += cur_roots[ci].summary_splats.size();
                                max_child_lod = std::max(max_child_lod, staged_pages[cur_roots[ci].page_id].hdr.lod_level);
                            }
                            std::vector<DiffuseSplatRecord> group_splats;
                            group_splats.reserve(total_group_splats);
                            for (std::size_t ci = g0; ci < g1; ++ci) {
                                group_splats.insert(
                                    group_splats.end(),
                                    cur_roots[ci].summary_splats.begin(),
                                    cur_roots[ci].summary_splats.end());
                            }
                            morton_sort_records(group_splats);
                            while (group_splats.size() > cfg.page_splats) {
                                group_splats = moment_match_cluster(group_splats, cluster_step);
                            }
                            auto pid = append_page(group_splats, max_child_lod + 1u, std::move(kids));
                            if (!pid) {
                                return std::unexpected(pid.error());
                            }
                            if (num_groups > 1u) {
                                while (group_splats.size() > cfg.max_tile_root_splats) {
                                    group_splats = moment_match_cluster(group_splats, cluster_step);
                                }
                            }
                            next_roots.push_back({*pid, std::move(group_splats)});
                        }
                        cur_roots = std::move(next_roots);
                    }
                    root_staged_idx = cur_roots.front().page_id;
                }
                spill_out.flush();
                spill_out.close();

                // BFS reorder from root_staged_idx -> final page 0 is Chunk 0, and every page's children
                // occupy a contiguous range [first_child_page, first_child_page + child_count).
                std::vector<std::uint32_t> bfs_order;
                bfs_order.reserve(staged_pages.size());
                std::vector<std::uint32_t> parent_of(staged_pages.size(), 0xFFFFFFFFu);
                std::vector<std::uint32_t> staged_to_final(staged_pages.size(), 0xFFFFFFFFu);

                bfs_order.push_back(root_staged_idx);
                staged_to_final[root_staged_idx] = 0u;
                for (std::size_t q = 0; q < bfs_order.size(); ++q) {
                    const std::uint32_t s_idx = bfs_order[q];
                    for (const std::uint32_t child_s : staged_pages[s_idx].children_local) {
                        if (staged_to_final[child_s] == 0xFFFFFFFFu) {
                            staged_to_final[child_s] = static_cast<std::uint32_t>(bfs_order.size());
                            parent_of[child_s] = static_cast<std::uint32_t>(q);
                            bfs_order.push_back(child_s);
                        }
                    }
                }

                const std::uint32_t num_pages = static_cast<std::uint32_t>(bfs_order.size());
                std::vector<RadPageHeader> final_pages(num_pages);
                std::uint64_t total_nodes = 0;
                std::uint64_t payload_cursor =
                    sizeof(RadFileHeader) + static_cast<std::uint64_t>(num_pages) * sizeof(RadPageHeader);
                for (std::uint32_t fi = 0; fi < num_pages; ++fi) {
                    const auto& sp = staged_pages[bfs_order[fi]];
                    RadPageHeader hdr = sp.hdr;
                    hdr.compressed_offset = payload_cursor;
                    payload_cursor += hdr.compressed_bytes;
                    hdr.parent_page = parent_of[bfs_order[fi]];
                    if (!sp.children_local.empty()) {
                        hdr.first_child_page = staged_to_final[sp.children_local.front()];
                        hdr.child_count = static_cast<std::uint32_t>(sp.children_local.size());
                    } else {
                        hdr.first_child_page = 0xFFFFFFFFu;
                        hdr.child_count = 0u;
                    }
                    final_pages[fi] = hdr;
                    total_nodes += hdr.splat_count;
                }

                // Write final .rad atomically by streaming compressed pages from spill_path in BFS order.
                const auto pending_rad = make_atomic_staging_path(output_rad_path, ".rad.pending");
                {
                    std::ifstream spill_in;
                    if (!core::open_file_for_read(spill_path, std::ios::binary, spill_in)) {
                        return std::unexpected("Cannot reopen RAD spill file");
                    }
                    std::ofstream rad_out;
                    if (!core::open_file_for_write(pending_rad, std::ios::binary | std::ios::trunc, rad_out)) {
                        return std::unexpected("Cannot open pending RAD output");
                    }
                    RadFileHeader fhdr{};
                    fhdr.page_splats = cfg.page_splats;
                    fhdr.num_pages = num_pages;
                    fhdr.root_page_index = 0u;
                    fhdr.max_lod_level = max_lod_seen;
                    fhdr.total_nodes = total_nodes;
                    fhdr.total_leaves = total_leaves;
                    fhdr.scene_scale = scene_scale;
                    fhdr.page_table_offset = sizeof(RadFileHeader);

                    rad_out.write(reinterpret_cast<const char*>(&fhdr), sizeof(fhdr));
                    rad_out.write(reinterpret_cast<const char*>(final_pages.data()),
                                  static_cast<std::streamsize>(final_pages.size() * sizeof(RadPageHeader)));

                    std::vector<std::uint8_t> copy_buf;
                    for (std::uint32_t fi = 0; fi < num_pages; ++fi) {
                        const auto& sp = staged_pages[bfs_order[fi]];
                        const std::size_t nbytes = static_cast<std::size_t>(sp.hdr.compressed_bytes);
                        if (nbytes == 0u) {
                            continue;
                        }
                        copy_buf.resize(nbytes);
                        spill_in.seekg(static_cast<std::streamoff>(sp.spill_offset));
                        if (!spill_in.read(reinterpret_cast<char*>(copy_buf.data()),
                                           static_cast<std::streamsize>(nbytes))) {
                            rad_out.close();
                            remove_file_if_exists(pending_rad);
                            return std::unexpected("Failed reading RAD spill payload during finalize");
                        }
                        rad_out.write(reinterpret_cast<const char*>(copy_buf.data()),
                                      static_cast<std::streamsize>(nbytes));
                    }
                    rad_out.flush();
                    if (!rad_out) {
                        rad_out.close();
                        remove_file_if_exists(pending_rad);
                        return std::unexpected("Failed flushing final RAD file");
                    }
                }

                // Write memory-mappable `.rad.meta` sidecar atomically (1 node entry per page,
                // grouped into `kChunkSplats` (2048) page meta-chunks so SplatLodTree::NodeMetaView::chunkOf(fi)
                // dequantizes every page center and geometric error accurately at any page count).
                std::filesystem::path meta_path = output_rad_path;
                meta_path += ".meta";
                const auto pending_meta = make_atomic_staging_path(meta_path, ".radmeta.pending");
                {
                    constexpr std::size_t kMetaChunkSize = core::SplatLodTree::kChunkSplats;
                    const std::size_t meta_chunk_count =
                        std::max<std::size_t>(1u, (static_cast<std::size_t>(num_pages) + kMetaChunkSize - 1u) / kMetaChunkSize);

                    RadMetaFileHeader mhdr{};
                    mhdr.page_splats = cfg.page_splats;
                    mhdr.node_count = num_pages;
                    mhdr.chunk_count = static_cast<std::uint64_t>(meta_chunk_count);
                    mhdr.leaf_count = total_leaves;
                    mhdr.chunks_offset = sizeof(RadMetaFileHeader);

                    std::vector<core::RadMetaChunkRecord> chunks(meta_chunk_count);
                    std::vector<core::RadMetaBoundsQ> bounds(num_pages);
                    std::vector<core::RadMetaLinksQ> links(num_pages);

                    for (std::size_t mc = 0; mc < meta_chunk_count; ++mc) {
                        const std::size_t begin = mc * kMetaChunkSize;
                        const std::size_t end = std::min<std::size_t>(num_pages, begin + kMetaChunkSize);
                        double bmin[3] = {
                            std::numeric_limits<double>::infinity(),
                            std::numeric_limits<double>::infinity(),
                            std::numeric_limits<double>::infinity(),
                        };
                        double bmax[3] = {
                            -std::numeric_limits<double>::infinity(),
                            -std::numeric_limits<double>::infinity(),
                            -std::numeric_limits<double>::infinity(),
                        };
                        float ls_min = std::numeric_limits<float>::infinity();
                        float ls_max = -std::numeric_limits<float>::infinity();
                        for (std::size_t fi = begin; fi < end; ++fi) {
                            const auto& p = final_pages[fi];
                            for (int a = 0; a < 3; ++a) {
                                const double c = p.origin[a] + 0.5 * static_cast<double>(p.extent[a]);
                                bmin[a] = std::min(bmin[a], c);
                                bmax[a] = std::max(bmax[a], c);
                            }
                            const float ls = std::log(std::max(1e-4f, p.geometric_error_m));
                            ls_min = std::min(ls_min, ls);
                            ls_max = std::max(ls_max, ls);
                        }
                        auto& c = chunks[mc];
                        c.payload_offset = final_pages[begin].compressed_offset;
                        const auto& last_p = final_pages[end - 1u];
                        c.payload_bytes = (last_p.compressed_offset + last_p.compressed_bytes) - c.payload_offset;
                        for (int a = 0; a < 3; ++a) {
                            c.bbox_min[a] = static_cast<float>(bmin[a]);
                            c.bbox_extent[a] = static_cast<float>(std::max(1e-3, bmax[a] - bmin[a]));
                        }
                        c.log_size_min = ls_min;
                        c.log_size_range = std::max(1e-3f, ls_max - ls_min);

                        for (std::size_t fi = begin; fi < end; ++fi) {
                            const auto& p = final_pages[fi];
                            auto q16 = [](const double v, const double lo, const double span) -> std::uint16_t {
                                if (!(span > 1e-9)) {
                                    return 0u;
                                }
                                return static_cast<std::uint16_t>(
                                    std::llround(std::clamp((v - lo) / span, 0.0, 1.0) * 65535.0));
                            };
                            const double cx = p.origin[0] + 0.5 * static_cast<double>(p.extent[0]);
                            const double cy = p.origin[1] + 0.5 * static_cast<double>(p.extent[1]);
                            const double cz = p.origin[2] + 0.5 * static_cast<double>(p.extent[2]);
                            const float ls = std::log(std::max(1e-4f, p.geometric_error_m));
                            bounds[fi].qx = q16(cx, c.bbox_min[0], c.bbox_extent[0]);
                            bounds[fi].qy = q16(cy, c.bbox_min[1], c.bbox_extent[1]);
                            bounds[fi].qz = q16(cz, c.bbox_min[2], c.bbox_extent[2]);
                            bounds[fi].qsize = q16(ls, c.log_size_min, c.log_size_range);
                            links[fi].child_start = p.first_child_page;
                            const std::uint32_t link_flags =
                                ((p.child_count == 0u) ? 1u : 0u) |
                                ((fi == 0u) ? 2u : 0u);
                            links[fi].packed =
                                (p.child_count & 0xFFFFu) |
                                ((p.lod_level & 0xFFu) << 16u) |
                                ((link_flags & 0xFFu) << 24u);
                            links[fi].parent = p.parent_page;
                        }
                    }

                    std::ofstream mout;
                    if (!core::open_file_for_write(pending_meta, std::ios::binary | std::ios::trunc, mout)) {
                        remove_file_if_exists(pending_rad);
                        return std::unexpected("Cannot open pending .rad.meta sidecar");
                    }
                    mout.write(reinterpret_cast<const char*>(&mhdr), sizeof(mhdr));
                    mout.write(reinterpret_cast<const char*>(chunks.data()),
                               static_cast<std::streamsize>(chunks.size() * sizeof(core::RadMetaChunkRecord)));
                    mout.write(reinterpret_cast<const char*>(bounds.data()),
                               static_cast<std::streamsize>(bounds.size() * sizeof(core::RadMetaBoundsQ)));
                    mout.write(reinterpret_cast<const char*>(links.data()),
                               static_cast<std::streamsize>(links.size() * sizeof(core::RadMetaLinksQ)));
                    mout.flush();
                    if (!mout) {
                        mout.close();
                        remove_file_if_exists(pending_rad);
                        remove_file_if_exists(pending_meta);
                        return std::unexpected("Failed flushing .rad.meta sidecar");
                    }
                }

                if (const auto pub_rad = publish_atomic_file(pending_rad, output_rad_path); !pub_rad) {
                    remove_file_if_exists(pending_rad);
                    remove_file_if_exists(pending_meta);
                    return std::unexpected(pub_rad.error());
                }
                if (const auto pub_meta = publish_atomic_file(pending_meta, meta_path); !pub_meta) {
                    remove_file_if_exists(pending_meta);
                    return std::unexpected(pub_meta.error());
                }

                std::error_code ec;
                RadBuildSummary summary;
                summary.rad_path = output_rad_path;
                summary.meta_path = meta_path;
                summary.num_pages = num_pages;
                summary.max_lod_level = max_lod_seen;
                summary.total_leaves = total_leaves;
                summary.total_nodes = total_nodes;
                summary.rad_file_bytes = core::native_fs::file_size(output_rad_path, ec);
                summary.meta_file_bytes = core::native_fs::file_size(meta_path, ec);
                return summary;
            }
        };

    } // namespace

    std::expected<RadBuildSummary, std::string> build_rad_from_manifest(
        const std::filesystem::path& manifest_path,
        const std::filesystem::path& output_rad_path,
        const RadBuildConfig& config,
        const std::stop_token stop) {
        const auto manifest = read_tile_shard_manifest_v1(manifest_path);
        if (!manifest) {
            return std::unexpected(manifest.error());
        }
        StagedRadBuilder builder;
        if (const auto init_res = builder.init(output_rad_path, config, manifest->scene_scale); !init_res) {
            return std::unexpected(init_res.error());
        }

        for (const auto& tile : manifest->tiles) {
            if (stop.stop_requested()) {
                return std::unexpected("Cancelled while building RAD from manifest");
            }
            if (tile.core_splats == 0u && tile.total_splats > 0u) {
                continue;
            }
            std::vector<DiffuseSplatRecord> tile_core;
            if (tile.core_splats > 0u) {
                tile_core.reserve(tile.core_splats);
            }
            const std::size_t limit = tile.core_splats;
            const auto st = stream_gshard_records(
                tile.file_path,
                limit,
                [&](const std::span<const DiffuseSplatRecord> chunk) {
                    tile_core.insert(tile_core.end(), chunk.begin(), chunk.end());
                    return true;
                },
                stop);
            if (!st) {
                return std::unexpected(st.error());
            }
            if (const auto ing = builder.ingest_chunk(std::move(tile_core), stop); !ing) {
                return std::unexpected(ing.error());
            }
        }
        return builder.finalize_atomic(output_rad_path, stop);
    }

    std::expected<RadBuildSummary, std::string> build_rad_from_ply(
        const std::filesystem::path& ply_path,
        const std::filesystem::path& output_rad_path,
        const RadBuildConfig& config,
        const std::size_t chunk_splats,
        const std::stop_token stop) {
        std::error_code ec;
        if (!core::native_fs::is_regular_file(ply_path, ec)) {
            return std::unexpected(std::format("PLY does not exist: '{}'", core::path_to_utf8(ply_path)));
        }
        const std::uint64_t ply_file_size = core::native_fs::file_size(ply_path, ec);
        if (ec) {
            return std::unexpected(std::format("Cannot stat PLY '{}': {}", core::path_to_utf8(ply_path), ec.message()));
        }

        std::ifstream ifs;
        if (!core::open_file_for_read(ply_path, std::ios::binary, ifs)) {
            return std::unexpected(std::format("Cannot open PLY '{}'", core::path_to_utf8(ply_path)));
        }

        enum class PlyScalarType : std::uint8_t {
            Int8,
            UInt8,
            Int16,
            UInt16,
            Int32,
            UInt32,
            Float32,
            Float64,
        };
        struct PlyPropDesc {
            std::size_t offset = 0;
            PlyScalarType type = PlyScalarType::Float32;
        };

        auto parse_scalar_type = [](const std::string_view t) noexcept -> std::optional<std::pair<PlyScalarType, std::size_t>> {
            if (t == "char" || t == "int8") return std::pair{PlyScalarType::Int8, std::size_t{1}};
            if (t == "uchar" || t == "uint8") return std::pair{PlyScalarType::UInt8, std::size_t{1}};
            if (t == "short" || t == "int16") return std::pair{PlyScalarType::Int16, std::size_t{2}};
            if (t == "ushort" || t == "uint16") return std::pair{PlyScalarType::UInt16, std::size_t{2}};
            if (t == "int" || t == "int32") return std::pair{PlyScalarType::Int32, std::size_t{4}};
            if (t == "uint" || t == "uint32") return std::pair{PlyScalarType::UInt32, std::size_t{4}};
            if (t == "float" || t == "float32") return std::pair{PlyScalarType::Float32, std::size_t{4}};
            if (t == "double" || t == "float64") return std::pair{PlyScalarType::Float64, std::size_t{8}};
            return std::nullopt;
        };

        auto read_scalar_f32 = [](const std::uint8_t* const p, const PlyPropDesc d) noexcept -> float {
            const std::uint8_t* const src = p + d.offset;
            switch (d.type) {
            case PlyScalarType::Int8: {
                std::int8_t v = 0;
                std::memcpy(&v, src, sizeof(v));
                return static_cast<float>(v);
            }
            case PlyScalarType::UInt8: {
                std::uint8_t v = 0;
                std::memcpy(&v, src, sizeof(v));
                return static_cast<float>(v);
            }
            case PlyScalarType::Int16: {
                std::int16_t v = 0;
                std::memcpy(&v, src, sizeof(v));
                return static_cast<float>(v);
            }
            case PlyScalarType::UInt16: {
                std::uint16_t v = 0;
                std::memcpy(&v, src, sizeof(v));
                return static_cast<float>(v);
            }
            case PlyScalarType::Int32: {
                std::int32_t v = 0;
                std::memcpy(&v, src, sizeof(v));
                return static_cast<float>(v);
            }
            case PlyScalarType::UInt32: {
                std::uint32_t v = 0;
                std::memcpy(&v, src, sizeof(v));
                return static_cast<float>(v);
            }
            case PlyScalarType::Float32: {
                float v = 0.0f;
                std::memcpy(&v, src, sizeof(v));
                return v;
            }
            case PlyScalarType::Float64: {
                double v = 0.0;
                std::memcpy(&v, src, sizeof(v));
                return static_cast<float>(v);
            }
            }
            return std::numeric_limits<float>::quiet_NaN();
        };

        auto split_tokens = [](const std::string_view sv) {
            std::vector<std::string_view> toks;
            std::size_t pos = 0;
            while (pos < sv.size()) {
                while (pos < sv.size() && (sv[pos] == ' ' || sv[pos] == '\t')) {
                    ++pos;
                }
                if (pos >= sv.size()) {
                    break;
                }
                const std::size_t start = pos;
                while (pos < sv.size() && sv[pos] != ' ' && sv[pos] != '\t') {
                    ++pos;
                }
                toks.push_back(sv.substr(start, pos - start));
            }
            return toks;
        };

        // Parse binary_little_endian PLY header & validate all 14 required 3DGS properties.
        std::string line;
        if (!std::getline(ifs, line)) {
            return std::unexpected("Empty or unreadable PLY header");
        }
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line != "ply") {
            return std::unexpected("File does not start with 'ply' header magic");
        }

        bool is_binary_le = false;
        bool seen_vertex = false;
        bool in_vertex = false;
        bool found_end_header = false;
        std::uint64_t vertex_count = 0;
        std::size_t stride = 0;
        std::unordered_map<std::string, PlyPropDesc> props;

        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "end_header") {
                found_end_header = true;
                break;
            }
            const auto toks = split_tokens(line);
            if (toks.empty() || toks[0] == "comment" || toks[0] == "obj_info") {
                continue;
            }
            if (toks[0] == "format") {
                if (toks.size() >= 3u && toks[1] == "binary_little_endian" && toks[2] == "1.0") {
                    is_binary_le = true;
                }
            } else if (toks[0] == "element") {
                if (toks.size() != 3u) {
                    return std::unexpected("Malformed PLY element declaration");
                }
                if (toks[1] == "vertex") {
                    if (seen_vertex) {
                        return std::unexpected("Duplicate 'element vertex' declaration in PLY header");
                    }
                    std::uint64_t parsed_count = 0;
                    const auto [ptr, ferr] = std::from_chars(
                        toks[2].data(), toks[2].data() + toks[2].size(), parsed_count);
                    if (ferr != std::errc{} || ptr != toks[2].data() + toks[2].size() || parsed_count == 0u) {
                        return std::unexpected("Invalid PLY vertex count");
                    }
                    vertex_count = parsed_count;
                    seen_vertex = true;
                    in_vertex = true;
                } else {
                    if (!seen_vertex) {
                        return std::unexpected(std::format(
                            "Unsupported non-vertex PLY element '{}' preceding 'vertex'", toks[1]));
                    }
                    in_vertex = false;
                }
            } else if (in_vertex && toks[0] == "property") {
                if (toks.size() != 3u || toks[1] == "list") {
                    return std::unexpected("Unsupported PLY vertex property declaration (list or malformed)");
                }
                const auto parsed_type = parse_scalar_type(toks[1]);
                if (!parsed_type) {
                    return std::unexpected(std::format("Unsupported PLY property type '{}'", toks[1]));
                }
                if (stride > std::numeric_limits<std::size_t>::max() - parsed_type->second) {
                    return std::unexpected("PLY vertex stride overflow");
                }
                props[std::string(toks[2])] = PlyPropDesc{stride, parsed_type->first};
                stride += parsed_type->second;
            }
        }
        if (!found_end_header || !is_binary_le || !seen_vertex || vertex_count == 0u || stride == 0u) {
            return std::unexpected("PLY file is not a valid binary_little_endian 3DGS model");
        }

        constexpr std::array<const char*, 14> kRequiredProps = {
            "x", "y", "z",
            "f_dc_0", "f_dc_1", "f_dc_2",
            "opacity",
            "scale_0", "scale_1", "scale_2",
            "rot_0", "rot_1", "rot_2", "rot_3",
        };
        for (const char* name : kRequiredProps) {
            if (!props.contains(name)) {
                return std::unexpected(std::format("PLY missing required 3DGS property '{}'", name));
            }
        }

        const std::streampos data_start_pos = ifs.tellg();
        const std::streamoff data_start_streamoff = static_cast<std::streamoff>(data_start_pos);
        if (data_start_pos == std::streampos(-1) || data_start_streamoff < 0) {
            return std::unexpected("Failed locating PLY binary payload start");
        }
        const auto data_start_off = static_cast<std::uint64_t>(data_start_streamoff);
        if (data_start_off > ply_file_size ||
            (ply_file_size - data_start_off) / static_cast<std::uint64_t>(stride) < vertex_count) {
            return std::unexpected("Truncated PLY payload during RAD build");
        }

        const PlyPropDesc px = props.at("x"), py = props.at("y"), pz = props.at("z");
        const PlyPropDesc pdc0 = props.at("f_dc_0"), pdc1 = props.at("f_dc_1"), pdc2 = props.at("f_dc_2");
        const PlyPropDesc pop = props.at("opacity");
        const PlyPropDesc ps0 = props.at("scale_0"), ps1 = props.at("scale_1"), ps2 = props.at("scale_2");
        const PlyPropDesc pr0 = props.at("rot_0"), pr1 = props.at("rot_1"), pr2 = props.at("rot_2"), pr3 = props.at("rot_3");

        auto decode_record = [&](const std::uint8_t* const p, DiffuseSplatRecord& r) noexcept -> bool {
            r.x = read_scalar_f32(p, px);
            r.y = read_scalar_f32(p, py);
            r.z = read_scalar_f32(p, pz);
            r.f_dc[0] = read_scalar_f32(p, pdc0);
            r.f_dc[1] = read_scalar_f32(p, pdc1);
            r.f_dc[2] = read_scalar_f32(p, pdc2);
            r.opacity = read_scalar_f32(p, pop);
            r.scale[0] = read_scalar_f32(p, ps0);
            r.scale[1] = read_scalar_f32(p, ps1);
            r.scale[2] = read_scalar_f32(p, ps2);
            r.rot[0] = read_scalar_f32(p, pr0);
            r.rot[1] = read_scalar_f32(p, pr1);
            r.rot[2] = read_scalar_f32(p, pr2);
            r.rot[3] = read_scalar_f32(p, pr3);
            return std::isfinite(r.x) && std::isfinite(r.y) && std::isfinite(r.z) &&
                   std::isfinite(r.f_dc[0]) && std::isfinite(r.f_dc[1]) && std::isfinite(r.f_dc[2]) &&
                   std::isfinite(r.opacity) &&
                   std::isfinite(r.scale[0]) && std::isfinite(r.scale[1]) && std::isfinite(r.scale[2]) &&
                   std::isfinite(r.rot[0]) && std::isfinite(r.rot[1]) && std::isfinite(r.rot[2]) && std::isfinite(r.rot[3]);
        };

        // Pass 1: Bounded-RAM scan (<= 16 MiB raw buffer even for wide PLY strides) to compute global AABB & valid count.
        constexpr std::size_t kMaxRawBatchBytes = 16u * 1024u * 1024u;
        const std::size_t kReadBatch = std::clamp<std::size_t>(
            kMaxRawBatchBytes / std::max<std::size_t>(1u, stride), 1u, 65'536u);
        std::vector<std::uint8_t> raw_buf(static_cast<std::size_t>(std::min<std::uint64_t>(vertex_count, kReadBatch)) * stride);
        glm::dvec3 bmin(std::numeric_limits<double>::infinity());
        glm::dvec3 bmax(-std::numeric_limits<double>::infinity());
        std::uint64_t valid_count = 0;

        for (std::uint64_t rem = vertex_count; rem > 0u;) {
            if (stop.stop_requested()) {
                return std::unexpected("Cancelled while scanning PLY for RAD build");
            }
            const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(rem, kReadBatch));
            if (!ifs.read(reinterpret_cast<char*>(raw_buf.data()),
                          static_cast<std::streamsize>(n * stride))) {
                return std::unexpected("Truncated PLY payload during Pass 1 scan");
            }
            rem -= n;
            for (std::size_t i = 0; i < n; ++i) {
                DiffuseSplatRecord r{};
                if (decode_record(raw_buf.data() + i * stride, r)) {
                    bmin.x = std::min(bmin.x, static_cast<double>(r.x));
                    bmin.y = std::min(bmin.y, static_cast<double>(r.y));
                    bmin.z = std::min(bmin.z, static_cast<double>(r.z));
                    bmax.x = std::max(bmax.x, static_cast<double>(r.x));
                    bmax.y = std::max(bmax.y, static_cast<double>(r.y));
                    bmax.z = std::max(bmax.z, static_cast<double>(r.z));
                    ++valid_count;
                }
            }
        }
        if (valid_count == 0u) {
            return std::unexpected("PLY contains no finite 3DGS splats");
        }

        const double scene_diag = glm::length(bmax - bmin);
        const float scene_scale = static_cast<float>(std::max(1.0, 0.5 * scene_diag));
        StagedRadBuilder builder;
        if (const auto init_res = builder.init(output_rad_path, config, scene_scale); !init_res) {
            return std::unexpected(init_res.error());
        }

        // Rewind to payload start for Pass 2.
        ifs.clear();
        ifs.seekg(data_start_pos);
        if (!ifs) {
            return std::unexpected("Failed rewinding PLY stream for Pass 2");
        }

        const std::size_t eff_page = std::max<std::uint32_t>(1024u, config.page_splats);
        const std::size_t eff_chunk = std::max<std::size_t>(eff_page, chunk_splats);

        if (valid_count <= eff_chunk) {
            // Single globally Morton-sorted chunk fits within RAM budget directly.
            std::vector<DiffuseSplatRecord> chunk;
            chunk.reserve(static_cast<std::size_t>(valid_count));
            for (std::uint64_t rem = vertex_count; rem > 0u;) {
                if (stop.stop_requested()) {
                    return std::unexpected("Cancelled while streaming PLY into RAD builder");
                }
                const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(rem, kReadBatch));
                if (!ifs.read(reinterpret_cast<char*>(raw_buf.data()),
                              static_cast<std::streamsize>(n * stride))) {
                    return std::unexpected("Truncated PLY payload during Pass 2");
                }
                rem -= n;
                for (std::size_t i = 0; i < n; ++i) {
                    DiffuseSplatRecord r{};
                    if (decode_record(raw_buf.data() + i * stride, r)) {
                        chunk.push_back(r);
                    }
                }
            }
            if (const auto ing = builder.ingest_chunk(std::move(chunk), stop); !ing) {
                return std::unexpected(ing.error());
            }
            return builder.finalize_atomic(output_rad_path, stop);
        }

        // Multi-chunk PLY: partition spatially across a 2D grid along the two widest axes (default XY)
        // so unsorted PLY inputs produce spatially disjoint tiles and sub-mm quantized page extents.
        const double spans[3] = {
            std::max(1e-6, bmax.x - bmin.x),
            std::max(1e-6, bmax.y - bmin.y),
            std::max(1e-6, bmax.z - bmin.z),
        };
        int axis0 = 0;
        int axis1 = 1;
        if (spans[2] > spans[0] && spans[2] > spans[1]) {
            axis0 = (spans[0] >= spans[1]) ? 0 : 1;
            axis1 = 2;
        }
        constexpr std::size_t kMaxBuckets = 128u;
        const std::size_t target_buckets = static_cast<std::size_t>(
            std::min<std::uint64_t>(kMaxBuckets, std::max<std::uint64_t>(2u, ((valid_count + eff_chunk - 1u) / eff_chunk) * 2u)));
        const double aspect = std::clamp(spans[axis0] / spans[axis1], 0.125, 8.0);
        std::size_t grid0 = std::max<std::size_t>(
            1u, static_cast<std::size_t>(std::llround(std::sqrt(static_cast<double>(target_buckets) * aspect))));
        std::size_t grid1 = std::max<std::size_t>(1u, (target_buckets + grid0 - 1u) / grid0);
        while (grid0 * grid1 > kMaxBuckets) {
            if (grid0 >= grid1 && grid0 > 1u) --grid0;
            else if (grid1 > 1u) --grid1;
            else break;
        }
        const std::size_t num_buckets = grid0 * grid1;
        const double min0 = bmin[axis0], inv0 = 1.0 / spans[axis0];
        const double min1 = bmin[axis1], inv1 = 1.0 / spans[axis1];

        auto bucket_of = [&](const DiffuseSplatRecord& r) noexcept -> std::size_t {
            const double c[3] = {static_cast<double>(r.x), static_cast<double>(r.y), static_cast<double>(r.z)};
            const double u0 = std::clamp((c[axis0] - min0) * inv0, 0.0, 0.999999999);
            const double u1 = std::clamp((c[axis1] - min1) * inv1, 0.0, 0.999999999);
            const auto b0 = std::min<std::size_t>(grid0 - 1u, static_cast<std::size_t>(u0 * static_cast<double>(grid0)));
            const auto b1 = std::min<std::size_t>(grid1 - 1u, static_cast<std::size_t>(u1 * static_cast<double>(grid1)));
            return b1 * grid0 + b0;
        };

        // Keep small/medium scenes in-memory (<= 112 MB); spill huge PLYs to bounded temporary bucket files.
        constexpr std::uint64_t kInMemoryBucketLimit = 2'000'000u;
        if (valid_count <= kInMemoryBucketLimit) {
            std::vector<std::vector<DiffuseSplatRecord>> buckets(num_buckets);
            for (std::uint64_t rem = vertex_count; rem > 0u;) {
                if (stop.stop_requested()) {
                    return std::unexpected("Cancelled while bucketing PLY into spatial grid");
                }
                const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(rem, kReadBatch));
                if (!ifs.read(reinterpret_cast<char*>(raw_buf.data()),
                              static_cast<std::streamsize>(n * stride))) {
                    return std::unexpected("Truncated PLY payload during Pass 2 bucketing");
                }
                rem -= n;
                for (std::size_t i = 0; i < n; ++i) {
                    DiffuseSplatRecord r{};
                    if (decode_record(raw_buf.data() + i * stride, r)) {
                        buckets[bucket_of(r)].push_back(r);
                    }
                }
            }
            for (auto& b : buckets) {
                if (b.empty()) {
                    continue;
                }
                if (const auto ing = builder.ingest_chunk(std::move(b), stop); !ing) {
                    return std::unexpected(ing.error());
                }
            }
            return builder.finalize_atomic(output_rad_path, stop);
        }

        // Disk-backed bounded-RAM spatial bucket spill for huge (> 2M splats) PLYs.
        struct BucketSpillGuard {
            std::vector<std::filesystem::path> paths;
            std::vector<std::ofstream> streams;
            ~BucketSpillGuard() {
                for (auto& s : streams) {
                    if (s.is_open()) {
                        s.close();
                    }
                }
                for (const auto& p : paths) {
                    remove_file_if_exists(p);
                }
            }
        } spill;

        spill.paths.resize(num_buckets);
        spill.streams.resize(num_buckets);
        std::vector<std::uint64_t> bucket_counts(num_buckets, 0u);
        constexpr std::size_t kBucketBufCap = 4096u;
        std::vector<std::vector<DiffuseSplatRecord>> write_bufs(num_buckets);

        auto flush_bucket = [&](const std::size_t bi) -> std::expected<void, std::string> {
            auto& buf = write_bufs[bi];
            if (buf.empty()) {
                return {};
            }
            if (!spill.streams[bi].is_open()) {
                spill.paths[bi] = make_atomic_staging_path(
                    output_rad_path, std::format(".plybucket{}.pending", bi));
                if (!core::open_file_for_write(
                        spill.paths[bi], std::ios::binary | std::ios::trunc, spill.streams[bi])) {
                    return std::unexpected("Cannot open temporary spatial bucket spill file");
                }
            }
            spill.streams[bi].write(
                reinterpret_cast<const char*>(buf.data()),
                static_cast<std::streamsize>(buf.size() * sizeof(DiffuseSplatRecord)));
            if (!spill.streams[bi]) {
                return std::unexpected("Failed writing temporary spatial bucket spill file");
            }
            bucket_counts[bi] += static_cast<std::uint64_t>(buf.size());
            buf.clear();
            return {};
        };

        for (std::uint64_t rem = vertex_count; rem > 0u;) {
            if (stop.stop_requested()) {
                return std::unexpected("Cancelled while spilling PLY spatial buckets");
            }
            const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(rem, kReadBatch));
            if (!ifs.read(reinterpret_cast<char*>(raw_buf.data()),
                          static_cast<std::streamsize>(n * stride))) {
                return std::unexpected("Truncated PLY payload during Pass 2 spatial spill");
            }
            rem -= n;
            for (std::size_t i = 0; i < n; ++i) {
                DiffuseSplatRecord r{};
                if (decode_record(raw_buf.data() + i * stride, r)) {
                    const std::size_t bi = bucket_of(r);
                    auto& buf = write_bufs[bi];
                    if (buf.empty()) {
                        buf.reserve(kBucketBufCap);
                    }
                    buf.push_back(r);
                    if (buf.size() >= kBucketBufCap) {
                        if (const auto fl = flush_bucket(bi); !fl) {
                            return std::unexpected(fl.error());
                        }
                    }
                }
            }
        }
        for (std::size_t bi = 0; bi < num_buckets; ++bi) {
            if (const auto fl = flush_bucket(bi); !fl) {
                return std::unexpected(fl.error());
            }
            if (spill.streams[bi].is_open()) {
                spill.streams[bi].flush();
                if (!spill.streams[bi]) {
                    return std::unexpected("Failed flushing spatial bucket spill file");
                }
                spill.streams[bi].close();
            }
        }
        write_bufs.clear();
        write_bufs.shrink_to_fit();
        raw_buf.clear();
        raw_buf.shrink_to_fit();

        // Feed each spatial bucket into StagedRadBuilder in bounded chunks and remove immediately.
        for (std::size_t bi = 0; bi < num_buckets; ++bi) {
            std::uint64_t brem = bucket_counts[bi];
            if (brem == 0u) {
                continue;
            }
            std::ifstream bin;
            if (!core::open_file_for_read(spill.paths[bi], std::ios::binary, bin)) {
                return std::unexpected("Cannot reopen spatial bucket spill file");
            }
            const std::size_t max_single_ingest =
                (eff_chunk <= std::numeric_limits<std::size_t>::max() / 2u) ? (eff_chunk * 2u) : eff_chunk;
            while (brem > 0u) {
                if (stop.stop_requested()) {
                    return std::unexpected("Cancelled while ingesting spatial PLY buckets");
                }
                const std::size_t take = (brem <= max_single_ingest)
                                             ? static_cast<std::size_t>(brem)
                                             : eff_chunk;
                std::vector<DiffuseSplatRecord> chunk(take);
                if (!bin.read(reinterpret_cast<char*>(chunk.data()),
                              static_cast<std::streamsize>(take * sizeof(DiffuseSplatRecord)))) {
                    return std::unexpected("Failed reading spatial bucket spill records");
                }
                brem -= take;
                if (const auto ing = builder.ingest_chunk(std::move(chunk), stop); !ing) {
                    return std::unexpected(ing.error());
                }
            }
            bin.close();
            remove_file_if_exists(spill.paths[bi]);
            spill.paths[bi].clear();
        }
        return builder.finalize_atomic(output_rad_path, stop);
    }

} // namespace geosun::splat::io
