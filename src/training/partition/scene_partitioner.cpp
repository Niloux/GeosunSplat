/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "training/partition/scene_partitioner.hpp"

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "io/atomic_output_path.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <numeric>
#include <optional>

namespace geosun::splat::training::partition {

    namespace {

        constexpr int kHistBins = 64;
        constexpr double kEps = 1e-6;

        struct WorkNode {
            glm::dvec3 bmin{0.0};
            glm::dvec3 bmax{0.0};
            std::vector<std::size_t> sample_indices;
            std::vector<std::size_t> cam_indices;
            double total_weight = 0.0;
            int depth = 0;
        };

        void fnv1a_mix(std::uint64_t& h, const void* data, const std::size_t bytes) noexcept {
            const auto* p = static_cast<const std::uint8_t*>(data);
            for (std::size_t i = 0; i < bytes; ++i) {
                h ^= static_cast<std::uint64_t>(p[i]);
                h *= 1099511628211ULL;
            }
        }

        void fnv1a_mix_double(std::uint64_t& h, const double v) noexcept {
            const double canonical = (v == 0.0) ? 0.0 : v;
            fnv1a_mix(h, &canonical, sizeof(canonical));
        }

        void fnv1a_mix_dvec3(std::uint64_t& h, const glm::dvec3& v) noexcept {
            fnv1a_mix_double(h, v.x);
            fnv1a_mix_double(h, v.y);
            fnv1a_mix_double(h, v.z);
        }

        [[nodiscard]] bool is_finite_dvec3(const glm::dvec3& v) noexcept {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        }

        struct SplitCandidate {
            int axis = -1;
            double cut = 0.0;
            double left_frac = 0.5;
            double score = std::numeric_limits<double>::infinity();
            bool is_fallback = false;
        };

        [[nodiscard]] bool is_better_candidate(
            const SplitCandidate& challenger,
            const SplitCandidate& current) noexcept {
            if (challenger.is_fallback != current.is_fallback) {
                return !challenger.is_fallback;
            }
            return challenger.score < current.score;
        }

        [[nodiscard]] std::array<double, kHistBins> smooth_histogram_3bin(
            const std::array<double, kHistBins>& hist) noexcept {
            std::array<double, kHistBins> smooth{};
            for (int b = 0; b < kHistBins; ++b) {
                double acc = 0.0;
                double wsum = 0.0;
                if (b > 0) {
                    acc += 0.25 * hist[static_cast<std::size_t>(b - 1)];
                    wsum += 0.25;
                }
                acc += 0.50 * hist[static_cast<std::size_t>(b)];
                wsum += 0.50;
                if (b + 1 < kHistBins) {
                    acc += 0.25 * hist[static_cast<std::size_t>(b + 1)];
                    wsum += 0.25;
                }
                smooth[static_cast<std::size_t>(b)] = acc / wsum;
            }
            return smooth;
        }

        // Jointly scores all 64-bin boundaries and macro_tile_align_m grid lines along an XY axis,
        // trading off lightly smoothed local density against balance with a 20% soft alignment bonus.
        [[nodiscard]] std::optional<SplitCandidate> choose_xy_split_candidate(
            const WorkNode& node,
            std::span<const DensitySample> samples,
            const int axis,
            const double align_m,
            const double min_extent_m) {
            const double lo = node.bmin[axis];
            const double hi = node.bmax[axis];
            const double span = hi - lo;
            if (!std::isfinite(span) || span < 2.0 * min_extent_m) {
                return std::nullopt;
            }
            const double mid = 0.5 * (lo + hi);
            const bool has_align = std::isfinite(align_m) && align_m > 0.0;
            auto is_macro_grid_line = [&](const double c) -> bool {
                if (!has_align) {
                    return false;
                }
                const double snapped = std::round(c / align_m) * align_m;
                return std::abs(c - snapped) <= kEps;
            };

            std::array<double, kHistBins> hist{};
            double total_w = 0.0;
            for (const std::size_t idx : node.sample_indices) {
                const auto& s = samples[idx];
                const double t = (s.pos[axis] - lo) / span;
                const int bin = std::clamp(static_cast<int>(t * kHistBins), 0, kHistBins - 1);
                hist[static_cast<std::size_t>(bin)] += s.weight;
                total_w += s.weight;
            }
            if (total_w <= 0.0) {
                // Uniform geometric split (with balanced macro-grid alignment) when no samples land here.
                double cut = mid;
                if (has_align) {
                    const double snapped = std::round(mid / align_m) * align_m;
                    if (snapped >= lo + min_extent_m - kEps &&
                        snapped <= hi - min_extent_m + kEps) {
                        const double f_snap = (snapped - lo) / span;
                        if (f_snap >= 0.30 && f_snap <= 0.70) {
                            const double s_mid = (0.15 + 1.0) * 1.0;
                            const double s_snap =
                                (0.15 + 1.0) * (1.0 + 1.8 * std::abs(f_snap - 0.5)) * 0.80;
                            if (s_snap < s_mid) {
                                cut = snapped;
                            }
                        }
                    }
                }
                const double left_frac = std::clamp((cut - lo) / span, 0.0, 1.0);
                const double align_bonus = is_macro_grid_line(cut) ? 0.80 : 1.0;
                const double score =
                    (0.15 + 1.0) * (1.0 + 1.8 * std::abs(left_frac - 0.5)) * align_bonus;
                return SplitCandidate{axis, cut, left_frac, score};
            }

            const auto smooth = smooth_histogram_3bin(hist);
            std::array<double, kHistBins + 1> cdf{};
            for (int b = 0; b < kHistBins; ++b) {
                cdf[static_cast<std::size_t>(b + 1)] =
                    cdf[static_cast<std::size_t>(b)] + hist[static_cast<std::size_t>(b)];
            }
            const double mean_density = total_w / static_cast<double>(kHistBins);
            const double denom = std::max(mean_density, 1e-9);

            auto frac_at_coord = [&](const double c) -> double {
                const double u = std::clamp((c - lo) / span, 0.0, 1.0) * kHistBins;
                const int b = std::clamp(static_cast<int>(std::floor(u)), 0, kHistBins - 1);
                const double rem = u - static_cast<double>(b);
                const double w = cdf[static_cast<std::size_t>(b)] +
                                 rem * hist[static_cast<std::size_t>(b)];
                return w / total_w;
            };
            auto smooth_density_at_coord = [&](const double c) -> double {
                const double u = std::clamp((c - lo) / span, 0.0, 1.0) * kHistBins;
                const double idx = std::clamp(u - 0.5, 0.0, static_cast<double>(kHistBins - 1));
                const int i0 = static_cast<int>(std::floor(idx));
                const int i1 = std::min(i0 + 1, kHistBins - 1);
                const double t = idx - static_cast<double>(i0);
                return smooth[static_cast<std::size_t>(i0)] * (1.0 - t) +
                       smooth[static_cast<std::size_t>(i1)] * t;
            };

            std::optional<SplitCandidate> best;
            auto consider = [&](const double c, const bool macro_line) {
                if (c < lo + min_extent_m - kEps || c > hi - min_extent_m + kEps) {
                    return;
                }
                if (!(c > lo && c < hi)) {
                    return;
                }
                const double f = frac_at_coord(c);
                if (f < 0.30 || f > 0.70) {
                    return;
                }
                const double rel_density = smooth_density_at_coord(c) / denom;
                const double balance_pen = 1.0 + 1.8 * std::abs(f - 0.5);
                const double align_bonus = macro_line ? 0.80 : 1.0;
                const double score = (0.15 + rel_density) * balance_pen * align_bonus;
                if (!best.has_value() || score < best->score - 1e-12 ||
                    (std::abs(score - best->score) <= 1e-12 &&
                     std::abs(c - mid) < std::abs(best->cut - mid))) {
                    best = SplitCandidate{axis, c, f, score};
                }
            };

            for (int b = 1; b < kHistBins; ++b) {
                const double c = lo + (static_cast<double>(b) / static_cast<double>(kHistBins)) * span;
                consider(c, is_macro_grid_line(c));
            }
            if (has_align) {
                const double k_lo = std::ceil((lo + min_extent_m - kEps) / align_m);
                const double k_hi = std::floor((hi - min_extent_m + kEps) / align_m);
                if (std::isfinite(k_lo) && std::isfinite(k_hi) &&
                    k_hi >= k_lo && (k_hi - k_lo) <= 4096.0) {
                    for (double k = k_lo; k <= k_hi; k += 1.0) {
                        consider(k * align_m, /*macro_line=*/true);
                    }
                }
            }
            if (best.has_value()) {
                return best;
            }

            // Fallback to clamped median when heavily skewed samples leave no cut in [0.30, 0.70].
            double median_coord = mid;
            for (int b = 0; b < kHistBins; ++b) {
                if (cdf[static_cast<std::size_t>(b + 1)] >= 0.5 * total_w) {
                    const double bin_w = hist[static_cast<std::size_t>(b)];
                    const double rem = (bin_w > 0.0)
                                           ? (0.5 * total_w - cdf[static_cast<std::size_t>(b)]) / bin_w
                                           : 0.5;
                    median_coord = lo + (static_cast<double>(b) + std::clamp(rem, 0.0, 1.0)) *
                                            (span / static_cast<double>(kHistBins));
                    break;
                }
            }
            median_coord = std::clamp(median_coord, lo + min_extent_m, hi - min_extent_m);
            const double f = frac_at_coord(median_coord);
            const double rel_density = smooth_density_at_coord(median_coord) / denom;
            const double align_bonus = is_macro_grid_line(median_coord) ? 0.80 : 1.0;
            const double score =
                (0.15 + rel_density) * (1.0 + 1.8 * std::abs(f - 0.5)) * align_bonus;
            return SplitCandidate{axis, median_coord, f, score, /*is_fallback=*/true};
        }

        // Computes the occupied Z span [p02, p98] via exact weighted quantile over the node's
        // real geometry samples (idx < geom_sample_count, excluding camera-center weights) so
        // empty sky air or hovering drone cameras cannot inflate Z eligibility or compress the
        // 64-bin vertical density histogram.
        [[nodiscard]] std::optional<std::pair<double, double>> compute_occupied_z_bounds(
            const WorkNode& node,
            std::span<const DensitySample> samples,
            const std::size_t geom_sample_count) {
            if (geom_sample_count == 0u || node.sample_indices.empty()) {
                return std::nullopt;
            }
            std::vector<std::pair<double, double>> zw;
            zw.reserve(node.sample_indices.size());
            double total_w = 0.0;
            for (const std::size_t idx : node.sample_indices) {
                if (idx >= geom_sample_count) {
                    continue;
                }
                const auto& s = samples[idx];
                if (std::isfinite(s.pos.z) && std::isfinite(s.weight) && s.weight > 0.0) {
                    zw.emplace_back(s.pos.z, s.weight);
                    total_w += s.weight;
                }
            }
            if (zw.empty() || total_w <= 0.0) {
                return std::nullopt;
            }
            std::sort(zw.begin(), zw.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });
            const double target_lo = 0.02 * total_w;
            const double target_hi = 0.98 * total_w;
            double acc = 0.0;
            double q_lo = zw.front().first;
            double q_hi = zw.back().first;
            bool found_lo = false;
            for (const auto& [z, w] : zw) {
                acc += w;
                if (!found_lo && acc >= target_lo) {
                    q_lo = z;
                    found_lo = true;
                }
                if (acc >= target_hi) {
                    q_hi = z;
                    break;
                }
            }
            q_lo = std::max(node.bmin.z, q_lo);
            q_hi = std::min(node.bmax.z, q_hi);
            if (!std::isfinite(q_lo) || !std::isfinite(q_hi) || !(q_hi > q_lo)) {
                return std::nullopt;
            }
            return std::pair<double, double>{q_lo, q_hi};
        }

        // Detects a genuine bimodal/multimodal vertical floor gap on a 3-bin smoothed Z histogram
        // built over the occupied [z_occ_lo, z_occ_hi] span. Rejects unimodal ground + continuous
        // canopy/slope distributions, empty nodes, and (when require_multilevel_cameras is set)
        // outdoor tall-tree canopies where cameras reside on only one vertical side of the cut.
        [[nodiscard]] std::optional<SplitCandidate> choose_z_split_candidate(
            const WorkNode& node,
            std::span<const DensitySample> samples,
            const std::size_t geom_sample_count,
            const double z_occ_lo,
            const double z_occ_hi,
            const double min_span_m,
            const double min_floor_height_m,
            const double valley_peak_ratio,
            std::span<const glm::dvec3> valid_cameras,
            std::span<const std::size_t> node_cam_indices,
            const bool require_multilevel_cameras) {
            const double lo = z_occ_lo;
            const double hi = z_occ_hi;
            const double span = hi - lo;
            if (geom_sample_count == 0u ||
                !std::isfinite(lo) || !std::isfinite(hi) || !std::isfinite(span) ||
                !std::isfinite(min_span_m) || !std::isfinite(min_floor_height_m) ||
                !std::isfinite(valley_peak_ratio) || valley_peak_ratio < 0.0 ||
                span < min_span_m || span < 2.0 * std::max(0.0, min_floor_height_m)) {
                return std::nullopt;
            }
            const std::size_t min_side_cams =
                require_multilevel_cameras
                    ? std::max<std::size_t>(1u, node_cam_indices.size() / 50u)
                    : 0u;
            std::vector<double> sorted_cam_z;
            if (require_multilevel_cameras) {
                if (node_cam_indices.empty() || node_cam_indices.size() < 2u * min_side_cams) {
                    return std::nullopt;
                }
                sorted_cam_z.reserve(node_cam_indices.size());
                for (const std::size_t ci : node_cam_indices) {
                    sorted_cam_z.push_back(valid_cameras[ci].z);
                }
                std::sort(sorted_cam_z.begin(), sorted_cam_z.end());
            }

            const double floor_h = std::max(0.0, min_floor_height_m);
            const double mid = 0.5 * (lo + hi);

            std::array<double, kHistBins> hist{};
            double total_w = 0.0;
            for (const std::size_t idx : node.sample_indices) {
                if (idx >= geom_sample_count) {
                    continue;
                }
                const auto& s = samples[idx];
                // Skip samples outside the occupied [p02, p98] span so truncated tails cannot
                // pile into bin 0 / bin 63 and manufacture spurious peaks.
                if (!(s.pos.z >= lo && s.pos.z <= hi)) {
                    continue;
                }
                const double t = (s.pos.z - lo) / span;
                const int bin = (s.pos.z == hi)
                                    ? (kHistBins - 1)
                                    : std::clamp(static_cast<int>(t * kHistBins), 0, kHistBins - 1);
                hist[static_cast<std::size_t>(bin)] += s.weight;
                total_w += s.weight;
            }
            if (total_w <= 0.0) {
                return std::nullopt;
            }

            const auto smooth = smooth_histogram_3bin(hist);
            std::array<double, kHistBins + 1> cdf{};
            std::array<double, kHistBins> prefix_peak{};
            std::array<double, kHistBins> suffix_peak{};
            for (int b = 0; b < kHistBins; ++b) {
                cdf[static_cast<std::size_t>(b + 1)] =
                    cdf[static_cast<std::size_t>(b)] + hist[static_cast<std::size_t>(b)];
                const double sv = smooth[static_cast<std::size_t>(b)];
                prefix_peak[static_cast<std::size_t>(b)] =
                    (b == 0) ? sv : std::max(prefix_peak[static_cast<std::size_t>(b - 1)], sv);
            }
            for (int b = kHistBins - 1; b >= 0; --b) {
                const double sv = smooth[static_cast<std::size_t>(b)];
                suffix_peak[static_cast<std::size_t>(b)] =
                    (b + 1 == kHistBins)
                        ? sv
                        : std::max(suffix_peak[static_cast<std::size_t>(b + 1)], sv);
            }

            const double mean_density = total_w / static_cast<double>(kHistBins);
            const double denom = std::max(mean_density, 1e-9);
            std::optional<SplitCandidate> best;
            std::size_t cam_cursor = 0;
            for (int b = 1; b < kHistBins; ++b) {
                const double c = lo + (static_cast<double>(b) / static_cast<double>(kHistBins)) * span;
                if (require_multilevel_cameras) {
                    while (cam_cursor < sorted_cam_z.size() && sorted_cam_z[cam_cursor] < c) {
                        ++cam_cursor;
                    }
                    const std::size_t cams_below = cam_cursor;
                    const std::size_t cams_above = sorted_cam_z.size() - cam_cursor;
                    if (cams_below < min_side_cams || cams_above < min_side_cams) {
                        continue;
                    }
                }
                if (c < lo + floor_h || c > hi - floor_h) {
                    continue;
                }
                const double f = cdf[static_cast<std::size_t>(b)] / total_w;
                if (f < 0.25 || f > 0.75) {
                    continue;
                }
                const double peak_lo = prefix_peak[static_cast<std::size_t>(b - 1)];
                const double peak_hi = suffix_peak[static_cast<std::size_t>(b)];
                const double valley_val = 0.5 * (smooth[static_cast<std::size_t>(b - 1)] +
                                                 smooth[static_cast<std::size_t>(b)]);
                if (peak_lo <= 0.0 || peak_hi <= 0.0 ||
                    valley_val > valley_peak_ratio * std::min(peak_lo, peak_hi)) {
                    continue;
                }
                const double score =
                    0.85 * (0.15 + valley_val / denom) * (1.0 + 1.8 * std::abs(f - 0.5));
                if (!best.has_value() || score < best->score - 1e-12 ||
                    (std::abs(score - best->score) <= 1e-12 &&
                     std::abs(c - mid) < std::abs(best->cut - mid))) {
                    best = SplitCandidate{2, c, f, score};
                }
            }
            return best;
        }

        void populate_neighbor_flags(std::vector<PartitionBlock>& blocks) {
            constexpr double kFaceTol = 1e-4;
            auto overlap_1d = [](const double a0, const double a1, const double b0, const double b1) {
                return std::min(a1, b1) - std::max(a0, b0) > 1e-4;
            };
            for (std::size_t i = 0; i < blocks.size(); ++i) {
                auto& a = blocks[i];
                a.has_neighbor_x_neg = false;
                a.has_neighbor_x_pos = false;
                a.has_neighbor_y_neg = false;
                a.has_neighbor_y_pos = false;
                a.has_neighbor_z_neg = false;
                a.has_neighbor_z_pos = false;
                for (std::size_t j = 0; j < blocks.size(); ++j) {
                    if (i == j) {
                        continue;
                    }
                    const auto& b = blocks[j];
                    const bool ov_x = overlap_1d(a.core_min.x, a.core_max.x, b.core_min.x, b.core_max.x);
                    const bool ov_y = overlap_1d(a.core_min.y, a.core_max.y, b.core_min.y, b.core_max.y);
                    const bool ov_z = overlap_1d(a.core_min.z, a.core_max.z, b.core_min.z, b.core_max.z);
                    if (ov_y && ov_z) {
                        if (std::abs(b.core_max.x - a.core_min.x) <= kFaceTol) a.has_neighbor_x_neg = true;
                        if (std::abs(b.core_min.x - a.core_max.x) <= kFaceTol) a.has_neighbor_x_pos = true;
                    }
                    if (ov_x && ov_z) {
                        if (std::abs(b.core_max.y - a.core_min.y) <= kFaceTol) a.has_neighbor_y_neg = true;
                        if (std::abs(b.core_min.y - a.core_max.y) <= kFaceTol) a.has_neighbor_y_pos = true;
                    }
                    if (ov_x && ov_y) {
                        if (std::abs(b.core_max.z - a.core_min.z) <= kFaceTol) a.has_neighbor_z_neg = true;
                        if (std::abs(b.core_min.z - a.core_max.z) <= kFaceTol) a.has_neighbor_z_pos = true;
                    }
                }
            }
        }

    } // namespace

    std::uint64_t compute_partition_plan_hash(const PartitionPlan& plan) noexcept {
        std::uint64_t h = 14695981039346656037ULL;
        fnv1a_mix(h, &plan.version, sizeof(plan.version));
        fnv1a_mix_dvec3(h, plan.world_min);
        fnv1a_mix_dvec3(h, plan.world_max);
        fnv1a_mix_double(h, plan.macro_tile_align_m);
        fnv1a_mix_double(h, plan.halo_m);
        const std::uint8_t z_flag = plan.has_z_split ? 1u : 0u;
        fnv1a_mix(h, &z_flag, sizeof(z_flag));
        const std::uint64_t n = static_cast<std::uint64_t>(plan.blocks.size());
        fnv1a_mix(h, &n, sizeof(n));
        for (const auto& b : plan.blocks) {
            const std::uint64_t id_len = static_cast<std::uint64_t>(b.id.size());
            fnv1a_mix(h, &id_len, sizeof(id_len));
            fnv1a_mix(h, b.id.data(), b.id.size());
            fnv1a_mix_dvec3(h, b.core_min);
            fnv1a_mix_dvec3(h, b.core_max);
            fnv1a_mix_dvec3(h, b.halo_min);
            fnv1a_mix_dvec3(h, b.halo_max);
            fnv1a_mix_double(h, b.halo_m);
            const std::uint8_t neighbor_bits =
                static_cast<std::uint8_t>((b.has_neighbor_x_neg ? 1u : 0u) |
                                          (b.has_neighbor_x_pos ? 2u : 0u) |
                                          (b.has_neighbor_y_neg ? 4u : 0u) |
                                          (b.has_neighbor_y_pos ? 8u : 0u) |
                                          (b.has_neighbor_z_neg ? 16u : 0u) |
                                          (b.has_neighbor_z_pos ? 32u : 0u));
            fnv1a_mix(h, &neighbor_bits, sizeof(neighbor_bits));
        }
        return h;
    }

    std::expected<PartitionPlan, std::string> plan_scene_partition(
        const std::span<const DensitySample> samples,
        const std::span<const glm::dvec3> camera_centers,
        const glm::dvec3& world_min,
        const glm::dvec3& world_max,
        const std::size_t total_estimated_splats,
        const PartitionPlannerConfig& config) {
        if (!is_finite_dvec3(world_min) || !is_finite_dvec3(world_max) ||
            !(world_min.x < world_max.x && world_min.y < world_max.y && world_min.z < world_max.z)) {
            return std::unexpected("plan_scene_partition requires finite strictly ordered world bounds");
        }
        if (!std::isfinite(config.halo_m) || config.halo_m < 0.0) {
            return std::unexpected("plan_scene_partition requires finite non-negative halo_m");
        }

        // Combine point density samples with mild camera-density weight so camera-dense regions
        // are never starved or overloaded.
        std::vector<DensitySample> combined;
        combined.reserve(samples.size() + camera_centers.size());
        double sample_w_sum = 0.0;
        for (const auto& s : samples) {
            if (is_finite_dvec3(s.pos) && std::isfinite(s.weight) && s.weight > 0.0) {
                combined.push_back(s);
                sample_w_sum += s.weight;
            }
        }
        // Prefix [0, geom_sample_count) holds real geometry samples used for Z occupancy and
        // histogram gating; camera centers appended after it only influence XY weight balance.
        const std::size_t geom_sample_count = combined.size();
        std::vector<glm::dvec3> valid_cameras;
        valid_cameras.reserve(camera_centers.size());
        for (const auto& c : camera_centers) {
            if (is_finite_dvec3(c)) {
                valid_cameras.push_back(c);
            }
        }
        if (!valid_cameras.empty()) {
            const double cam_total_w =
                (sample_w_sum > 0.0) ? (0.20 * sample_w_sum) : static_cast<double>(valid_cameras.size());
            const double per_cam_w = cam_total_w / static_cast<double>(valid_cameras.size());
            for (const auto& c : valid_cameras) {
                combined.push_back({c, per_cam_w});
            }
        }

        WorkNode root;
        root.bmin = world_min;
        root.bmax = world_max;
        root.sample_indices.resize(combined.size());
        std::iota(root.sample_indices.begin(), root.sample_indices.end(), std::size_t{0});
        root.cam_indices.reserve(valid_cameras.size());
        for (std::size_t ci = 0; ci < valid_cameras.size(); ++ci) {
            const auto& c = valid_cameras[ci];
            if (c.x >= world_min.x && c.x <= world_max.x &&
                c.y >= world_min.y && c.y <= world_max.y &&
                c.z >= world_min.z && c.z <= world_max.z) {
                root.cam_indices.push_back(ci);
            }
        }
        for (const auto& s : combined) {
            root.total_weight += s.weight;
        }
        const double root_weight = std::max(root.total_weight, 1e-9);

        const std::size_t effective_total_splats =
            std::max<std::size_t>(total_estimated_splats, 1u);
        const std::size_t target_block_splats =
            std::max<std::size_t>(config.target_block_splats, 100'000u);
        const std::size_t max_block_splats =
            std::max<std::size_t>(config.max_block_splats, 100'000u);
        const std::size_t split_threshold = std::min(
            max_block_splats,
            static_cast<std::size_t>(std::llround(static_cast<double>(target_block_splats) * 1.15)));
        const double min_ext =
            std::max(config.min_block_extent_m, std::max(4.0, 2.0 * std::min(config.halo_m, 6.0)));

        auto est_splats_for_node = [&](const WorkNode& n) -> std::size_t {
            if (combined.empty()) {
                const double vol_r =
                    ((n.bmax.x - n.bmin.x) * (n.bmax.y - n.bmin.y) * (n.bmax.z - n.bmin.z)) /
                    std::max(1e-9, (world_max.x - world_min.x) * (world_max.y - world_min.y) *
                                       (world_max.z - world_min.z));
                return static_cast<std::size_t>(std::llround(vol_r * static_cast<double>(effective_total_splats)));
            }
            return static_cast<std::size_t>(
                std::llround((n.total_weight / root_weight) * static_cast<double>(effective_total_splats)));
        };

        std::vector<WorkNode> leaves;
        leaves.push_back(std::move(root));
        bool any_z_split = false;

        // Iteratively split the heaviest splittable leaf until all leaves satisfy budget
        // (or reach force_block_count when explicitly requested).
        for (;;) {
            const bool want_more_by_count =
                (config.force_block_count > 1u && leaves.size() < config.force_block_count);

            std::size_t pick = leaves.size();
            double pick_weight = -1.0;
            for (std::size_t i = 0; i < leaves.size(); ++i) {
                const auto& lf = leaves[i];
                if (lf.depth >= config.max_recursion_depth) {
                    continue;
                }
                const std::size_t est = est_splats_for_node(lf);
                const bool over_budget = (config.force_block_count == 0u) && (est > split_threshold);
                if (!over_budget && !want_more_by_count) {
                    continue;
                }
                const double span_x = lf.bmax.x - lf.bmin.x;
                const double span_y = lf.bmax.y - lf.bmin.y;
                const double span_z = lf.bmax.z - lf.bmin.z;
                const double min_xy = std::min(span_x, span_y);
                const bool can_xy = (span_x >= 2.0 * min_ext) || (span_y >= 2.0 * min_ext);
                bool can_z = false;
                if (!can_xy && geom_sample_count > 0u && !lf.sample_indices.empty()) {
                    const double floor_h = std::max(0.0, config.z_split_min_floor_height_m);
                    const bool raw_z_ok =
                        (span_z >= config.z_split_min_span_m) &&
                        (span_z >= 2.0 * floor_h) &&
                        (over_budget || want_more_by_count) &&
                        ((min_xy <= 2.5 * min_ext) || (span_z >= 0.45 * min_xy));
                    if (raw_z_ok) {
                        if (const auto occ_z = compute_occupied_z_bounds(lf, combined, geom_sample_count);
                            occ_z.has_value()) {
                            const double eff_span_z = occ_z->second - occ_z->first;
                            can_z =
                                (eff_span_z >= config.z_split_min_span_m) &&
                                (eff_span_z >= 2.0 * floor_h) &&
                                ((min_xy <= 2.5 * min_ext) || (eff_span_z >= 0.45 * min_xy));
                        }
                    }
                }
                if (!can_xy && !can_z) {
                    continue;
                }
                const double key = (combined.empty() ? std::max(span_x, span_y) : lf.total_weight);
                if (key > pick_weight) {
                    pick_weight = key;
                    pick = i;
                }
            }
            if (pick >= leaves.size()) {
                break;
            }

            WorkNode cur = std::move(leaves[pick]);
            leaves.erase(leaves.begin() + static_cast<std::ptrdiff_t>(pick));

            const std::size_t cur_est = est_splats_for_node(cur);
            const bool cur_over_budget =
                (config.force_block_count == 0u) && (cur_est > split_threshold);
            const double span_x = cur.bmax.x - cur.bmin.x;
            const double span_y = cur.bmax.y - cur.bmin.y;
            const double span_z = cur.bmax.z - cur.bmin.z;
            const double min_xy = std::min(span_x, span_y);
            const double max_xy = std::max(span_x, span_y);
            const int primary_xy = (span_x >= span_y) ? 0 : 1;
            const int secondary_xy = 1 - primary_xy;
            const bool can_x = span_x >= 2.0 * min_ext;
            const bool can_y = span_y >= 2.0 * min_ext;
            const bool can_xy = can_x || can_y;

            std::optional<SplitCandidate> chosen;
            if (can_x && can_y && (max_xy / min_xy) < 1.8) {
                auto cand_p = choose_xy_split_candidate(
                    cur, combined, primary_xy, config.macro_tile_align_m, min_ext);
                auto cand_s = choose_xy_split_candidate(
                    cur, combined, secondary_xy, config.macro_tile_align_m, min_ext);
                if (cand_s.has_value()) {
                    cand_s->score *= 1.15;
                }
                if (cand_p.has_value() && cand_s.has_value()) {
                    chosen = is_better_candidate(*cand_s, *cand_p) ? cand_s : cand_p;
                } else {
                    chosen = cand_p.has_value() ? cand_p : cand_s;
                }
            } else {
                chosen = choose_xy_split_candidate(
                    cur, combined, primary_xy, config.macro_tile_align_m, min_ext);
                if (!chosen.has_value() || chosen->is_fallback) {
                    const auto cand_s = choose_xy_split_candidate(
                        cur, combined, secondary_xy, config.macro_tile_align_m, min_ext);
                    if (cand_s.has_value() &&
                        (!chosen.has_value() || is_better_candidate(*cand_s, *chosen))) {
                        chosen = cand_s;
                    }
                }
            }

            const double floor_h = std::max(0.0, config.z_split_min_floor_height_m);
            const bool raw_z_eligible =
                (span_z >= config.z_split_min_span_m) &&
                (span_z >= 2.0 * floor_h) &&
                (cur_over_budget || (want_more_by_count && !can_xy)) &&
                ((min_xy <= 2.5 * min_ext) || (span_z >= 0.45 * min_xy));
            if (raw_z_eligible && geom_sample_count > 0u && !cur.sample_indices.empty()) {
                if (const auto occ_z = compute_occupied_z_bounds(cur, combined, geom_sample_count);
                    occ_z.has_value()) {
                    const double eff_span_z = occ_z->second - occ_z->first;
                    const bool z_eligible =
                        (eff_span_z >= config.z_split_min_span_m) &&
                        (eff_span_z >= 2.0 * floor_h) &&
                        ((min_xy <= 2.5 * min_ext) || (eff_span_z >= 0.45 * min_xy));
                    if (z_eligible) {
                        const bool require_multilevel_cameras = can_xy && !valid_cameras.empty();
                        const auto cand_z = choose_z_split_candidate(
                            cur, combined, geom_sample_count,
                            occ_z->first, occ_z->second,
                            config.z_split_min_span_m,
                            config.z_split_min_floor_height_m,
                            config.z_split_valley_peak_ratio,
                            valid_cameras,
                            cur.cam_indices,
                            require_multilevel_cameras);
                        if (cand_z.has_value() &&
                            (!chosen.has_value() || is_better_candidate(*cand_z, *chosen))) {
                            chosen = cand_z;
                        }
                    }
                }
            }

            if (!chosen.has_value()) {
                cur.depth = config.max_recursion_depth;
                leaves.push_back(std::move(cur));
                continue;
            }
            const int chosen_axis = chosen->axis;
            const double cut = chosen->cut;
            if (chosen_axis == 2) {
                any_z_split = true;
            }

            WorkNode left_node;
            WorkNode right_node;
            left_node.bmin = cur.bmin;
            left_node.bmax = cur.bmax;
            left_node.bmax[chosen_axis] = cut;
            left_node.depth = cur.depth + 1;

            right_node.bmin = cur.bmin;
            right_node.bmax = cur.bmax;
            right_node.bmin[chosen_axis] = cut;
            right_node.depth = cur.depth + 1;

            left_node.sample_indices.reserve(cur.sample_indices.size() / 2u + 1u);
            right_node.sample_indices.reserve(cur.sample_indices.size() / 2u + 1u);
            for (const std::size_t idx : cur.sample_indices) {
                const auto& s = combined[idx];
                if (s.pos[chosen_axis] < cut) {
                    left_node.sample_indices.push_back(idx);
                    left_node.total_weight += s.weight;
                } else {
                    right_node.sample_indices.push_back(idx);
                    right_node.total_weight += s.weight;
                }
            }
            left_node.cam_indices.reserve(cur.cam_indices.size() / 2u + 1u);
            right_node.cam_indices.reserve(cur.cam_indices.size() / 2u + 1u);
            for (const std::size_t ci : cur.cam_indices) {
                if (valid_cameras[ci][chosen_axis] < cut) {
                    left_node.cam_indices.push_back(ci);
                } else {
                    right_node.cam_indices.push_back(ci);
                }
            }
            leaves.push_back(std::move(left_node));
            leaves.push_back(std::move(right_node));
        }

        // Deterministically sort blocks in spatial (gx, gy, gz) order.
        std::sort(leaves.begin(), leaves.end(), [](const WorkNode& a, const WorkNode& b) {
            if (std::abs(a.bmin.x - b.bmin.x) > 1e-4) return a.bmin.x < b.bmin.x;
            if (std::abs(a.bmin.y - b.bmin.y) > 1e-4) return a.bmin.y < b.bmin.y;
            return a.bmin.z < b.bmin.z;
        });

        PartitionPlan plan;
        plan.version = 1;
        plan.world_min = world_min;
        plan.world_max = world_max;
        plan.macro_tile_align_m = config.macro_tile_align_m;
        plan.halo_m = config.halo_m;
        plan.total_estimated_splats = effective_total_splats;
        plan.target_block_splats = config.target_block_splats;
        plan.has_z_split = any_z_split;
        plan.blocks.reserve(leaves.size());

        const double cell_step = (config.macro_tile_align_m > 0.0) ? config.macro_tile_align_m : 50.0;
        for (std::size_t i = 0; i < leaves.size(); ++i) {
            const auto& lf = leaves[i];
            PartitionBlock blk;
            blk.id = std::format("B{:04d}", static_cast<int>(i));
            const glm::dvec3 c = 0.5 * (lf.bmin + lf.bmax);
            blk.gx = static_cast<std::int32_t>(std::floor(c.x / cell_step));
            blk.gy = static_cast<std::int32_t>(std::floor(c.y / cell_step));
            blk.gz = static_cast<std::int32_t>(std::floor(c.z / std::max(1.0, config.z_split_min_span_m)));
            blk.core_min = lf.bmin;
            blk.core_max = lf.bmax;
            blk.halo_m = config.halo_m;
            blk.estimated_splats = std::max<std::size_t>(1u, est_splats_for_node(lf));
            plan.blocks.push_back(std::move(blk));
        }

        populate_neighbor_flags(plan.blocks);
        for (auto& blk : plan.blocks) {
            const double dx = blk.core_max.x - blk.core_min.x;
            const double dy = blk.core_max.y - blk.core_min.y;
            const double dz = blk.core_max.z - blk.core_min.z;
            if (config.adaptive_halo && plan.blocks.size() > 1u) {
                blk.halo_m = std::clamp(
                    0.15 * std::min(dx, dy),
                    std::min(4.0, config.halo_m),
                    config.halo_m);
            } else {
                blk.halo_m = config.halo_m;
            }
            const double ext_margin = std::min(blk.halo_m, 2.0);
            blk.halo_min.x = blk.core_min.x - (blk.has_neighbor_x_neg ? blk.halo_m : ext_margin);
            blk.halo_max.x = blk.core_max.x + (blk.has_neighbor_x_pos ? blk.halo_m : ext_margin);
            blk.halo_min.y = blk.core_min.y - (blk.has_neighbor_y_neg ? blk.halo_m : ext_margin);
            blk.halo_max.y = blk.core_max.y + (blk.has_neighbor_y_pos ? blk.halo_m : ext_margin);
            if (any_z_split) {
                const double z_in = std::min(blk.halo_m, 0.25 * dz);
                blk.halo_min.z = blk.core_min.z - (blk.has_neighbor_z_neg ? z_in : ext_margin);
                blk.halo_max.z = blk.core_max.z + (blk.has_neighbor_z_pos ? z_in : ext_margin);
            } else {
                blk.halo_min.z = blk.core_min.z - ext_margin;
                blk.halo_max.z = blk.core_max.z + ext_margin;
            }
        }
        plan.plan_hash = compute_partition_plan_hash(plan);
        return plan;
    }

    std::expected<void, std::string> save_partition_plan_atomic(
        const std::filesystem::path& path,
        const PartitionPlan& plan) {
        if (path.empty() || plan.blocks.empty()) {
            return std::unexpected("save_partition_plan_atomic requires non-empty path and blocks");
        }
        if (const auto parent = path.parent_path(); !parent.empty()) {
            std::error_code ec;
            (void)core::native_fs::create_directories(parent, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed creating partition plan directory '{}': {}",
                    core::path_to_utf8(parent), ec.message()));
            }
        }
        nlohmann::json root;
        root["version"] = plan.version;
        root["plan_hash"] = plan.plan_hash;
        root["world_min"] = {plan.world_min.x, plan.world_min.y, plan.world_min.z};
        root["world_max"] = {plan.world_max.x, plan.world_max.y, plan.world_max.z};
        root["macro_tile_align_m"] = plan.macro_tile_align_m;
        root["halo_m"] = plan.halo_m;
        root["total_estimated_splats"] = static_cast<std::uint64_t>(plan.total_estimated_splats);
        root["target_block_splats"] = static_cast<std::uint64_t>(plan.target_block_splats);
        root["has_z_split"] = plan.has_z_split;
        nlohmann::json blocks_j = nlohmann::json::array();
        for (const auto& b : plan.blocks) {
            nlohmann::json bj;
            bj["id"] = b.id;
            bj["gx"] = b.gx;
            bj["gy"] = b.gy;
            bj["gz"] = b.gz;
            bj["core_min"] = {b.core_min.x, b.core_min.y, b.core_min.z};
            bj["core_max"] = {b.core_max.x, b.core_max.y, b.core_max.z};
            bj["halo_min"] = {b.halo_min.x, b.halo_min.y, b.halo_min.z};
            bj["halo_max"] = {b.halo_max.x, b.halo_max.y, b.halo_max.z};
            bj["halo_m"] = b.halo_m;
            bj["estimated_splats"] = static_cast<std::uint64_t>(b.estimated_splats);
            bj["neighbors"] = {
                b.has_neighbor_x_neg, b.has_neighbor_x_pos,
                b.has_neighbor_y_neg, b.has_neighbor_y_pos,
                b.has_neighbor_z_neg, b.has_neighbor_z_pos,
            };
            blocks_j.push_back(std::move(bj));
        }
        root["blocks"] = std::move(blocks_j);

        std::string payload = root.dump(2);
        payload.push_back('\n');
        const auto pending = io::make_atomic_staging_path(path, ".plan.pending");
        {
            std::ofstream ofs;
            if (!core::open_file_for_write(pending, std::ios::binary | std::ios::trunc, ofs)) {
                return std::unexpected("Cannot open pending partition plan file");
            }
            ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
            ofs.flush();
            if (!ofs) {
                ofs.close();
                io::remove_file_if_exists(pending);
                return std::unexpected("Failed writing pending partition plan file");
            }
        }
        if (const auto pub = io::publish_atomic_file(pending, path); !pub) {
            io::remove_file_if_exists(pending);
            return std::unexpected(pub.error());
        }
        return {};
    }

    std::expected<PartitionPlan, std::string> load_partition_plan(const std::filesystem::path& path) {
        std::ifstream ifs;
        if (!core::open_file_for_read(path, std::ios::binary, ifs)) {
            return std::unexpected(std::format("Cannot open partition plan '{}'", core::path_to_utf8(path)));
        }
        auto read_vec3 = [](const nlohmann::json& j, glm::dvec3& out) -> bool {
            if (!j.is_array() || j.size() != 3u) return false;
            for (std::size_t i = 0; i < 3u; ++i) {
                if (!j[i].is_number()) return false;
            }
            out.x = j[0].get<double>();
            out.y = j[1].get<double>();
            out.z = j[2].get<double>();
            return is_finite_dvec3(out);
        };
        try {
            const nlohmann::json root = nlohmann::json::parse(ifs);
            if (!root.is_object() ||
                !root.contains("version") || !root.at("version").is_number_integer() ||
                root.at("version").get<int>() != 1 ||
                !root.contains("blocks") || !root.at("blocks").is_array() || root.at("blocks").empty()) {
                return std::unexpected("Malformed partition plan");
            }
            if (!root.contains("world_min") || !root.contains("world_max") ||
                !root.contains("plan_hash") || !root.at("plan_hash").is_number_unsigned()) {
                return std::unexpected("Missing required fields in partition plan");
            }

            PartitionPlan plan;
            plan.version = 1;
            plan.plan_hash = root.at("plan_hash").get<std::uint64_t>();
            if (root.contains("macro_tile_align_m")) {
                if (!root.at("macro_tile_align_m").is_number()) {
                    return std::unexpected("Invalid macro_tile_align_m in partition plan");
                }
                plan.macro_tile_align_m = root.at("macro_tile_align_m").get<double>();
                if (!std::isfinite(plan.macro_tile_align_m) || plan.macro_tile_align_m < 0.0) {
                    return std::unexpected("Invalid macro_tile_align_m value in partition plan");
                }
            }
            if (root.contains("halo_m")) {
                if (!root.at("halo_m").is_number()) {
                    return std::unexpected("Invalid halo_m in partition plan");
                }
                plan.halo_m = root.at("halo_m").get<double>();
                if (!std::isfinite(plan.halo_m) || plan.halo_m < 0.0) {
                    return std::unexpected("Invalid halo_m value in partition plan");
                }
            }
            if (root.contains("total_estimated_splats")) {
                if (!root.at("total_estimated_splats").is_number_unsigned()) {
                    return std::unexpected("Invalid total_estimated_splats in partition plan");
                }
                plan.total_estimated_splats = root.at("total_estimated_splats").get<std::size_t>();
            }
            if (root.contains("target_block_splats")) {
                if (!root.at("target_block_splats").is_number_unsigned()) {
                    return std::unexpected("Invalid target_block_splats in partition plan");
                }
                plan.target_block_splats = root.at("target_block_splats").get<std::size_t>();
            }
            if (root.contains("has_z_split")) {
                if (!root.at("has_z_split").is_boolean()) {
                    return std::unexpected("Invalid has_z_split in partition plan");
                }
                plan.has_z_split = root.at("has_z_split").get<bool>();
            }
            if (!read_vec3(root.at("world_min"), plan.world_min) ||
                !read_vec3(root.at("world_max"), plan.world_max) ||
                !(plan.world_min.x < plan.world_max.x &&
                  plan.world_min.y < plan.world_max.y &&
                  plan.world_min.z < plan.world_max.z)) {
                return std::unexpected("Invalid world bounds in partition plan");
            }

            bool any_missing_neighbors = false;
            for (const auto& bj : root.at("blocks")) {
                if (!bj.is_object() ||
                    !bj.contains("id") || !bj.at("id").is_string() ||
                    !bj.contains("core_min") || !bj.contains("core_max") ||
                    !bj.contains("halo_min") || !bj.contains("halo_max")) {
                    return std::unexpected("Malformed block entry in partition plan");
                }
                PartitionBlock b;
                b.id = bj.at("id").get<std::string>();
                if (bj.contains("gx")) {
                    if (!bj.at("gx").is_number_integer()) {
                        return std::unexpected("Invalid block gx in partition plan");
                    }
                    b.gx = bj.at("gx").get<std::int32_t>();
                }
                if (bj.contains("gy")) {
                    if (!bj.at("gy").is_number_integer()) {
                        return std::unexpected("Invalid block gy in partition plan");
                    }
                    b.gy = bj.at("gy").get<std::int32_t>();
                }
                if (bj.contains("gz")) {
                    if (!bj.at("gz").is_number_integer()) {
                        return std::unexpected("Invalid block gz in partition plan");
                    }
                    b.gz = bj.at("gz").get<std::int32_t>();
                }
                if (bj.contains("halo_m")) {
                    if (!bj.at("halo_m").is_number()) {
                        return std::unexpected("Invalid block halo_m in partition plan");
                    }
                    b.halo_m = bj.at("halo_m").get<double>();
                    if (!std::isfinite(b.halo_m) || b.halo_m < 0.0) {
                        return std::unexpected("Invalid block halo_m value in partition plan");
                    }
                } else {
                    b.halo_m = plan.halo_m;
                }
                if (bj.contains("estimated_splats")) {
                    if (!bj.at("estimated_splats").is_number_unsigned()) {
                        return std::unexpected("Invalid block estimated_splats in partition plan");
                    }
                    b.estimated_splats = bj.at("estimated_splats").get<std::size_t>();
                } else {
                    b.estimated_splats = 1u;
                }
                if (b.id.empty() ||
                    !read_vec3(bj.at("core_min"), b.core_min) ||
                    !read_vec3(bj.at("core_max"), b.core_max) ||
                    !read_vec3(bj.at("halo_min"), b.halo_min) ||
                    !read_vec3(bj.at("halo_max"), b.halo_max) ||
                    !(b.core_min.x < b.core_max.x &&
                      b.core_min.y < b.core_max.y &&
                      b.core_min.z < b.core_max.z) ||
                    !(b.halo_min.x <= b.halo_max.x &&
                      b.halo_min.y <= b.halo_max.y &&
                      b.halo_min.z <= b.halo_max.z)) {
                    return std::unexpected("Invalid block entry in partition plan");
                }
                if (bj.contains("neighbors")) {
                    const auto& nj = bj.at("neighbors");
                    if (!nj.is_array() || nj.size() != 6u) {
                        return std::unexpected("Invalid block neighbors in partition plan");
                    }
                    for (std::size_t k = 0; k < 6u; ++k) {
                        if (!nj[k].is_boolean()) {
                            return std::unexpected("Invalid block neighbor flag type in partition plan");
                        }
                    }
                    b.has_neighbor_x_neg = nj[0].get<bool>();
                    b.has_neighbor_x_pos = nj[1].get<bool>();
                    b.has_neighbor_y_neg = nj[2].get<bool>();
                    b.has_neighbor_y_pos = nj[3].get<bool>();
                    b.has_neighbor_z_neg = nj[4].get<bool>();
                    b.has_neighbor_z_pos = nj[5].get<bool>();
                } else {
                    any_missing_neighbors = true;
                }
                plan.blocks.push_back(std::move(b));
            }
            if (any_missing_neighbors) {
                populate_neighbor_flags(plan.blocks);
            }
            const std::uint64_t expected = compute_partition_plan_hash(plan);
            if (plan.plan_hash != expected) {
                return std::unexpected("Partition plan hash mismatch (file corrupted or modified)");
            }
            return plan;
        } catch (const nlohmann::json::exception& e) {
            return std::unexpected(std::format("Invalid partition plan JSON: {}", e.what()));
        }
    }

} // namespace geosun::splat::training::partition
