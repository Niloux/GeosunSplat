/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "training/partition/coarse_proxy_sampler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace geosun::splat::training::partition {

    namespace {

        [[nodiscard]] double dist_to_box(
            const double x, const double y, const double z,
            const glm::dvec3& bmin, const glm::dvec3& bmax) noexcept {
            const double dx = (x < bmin.x) ? (bmin.x - x) : ((x > bmax.x) ? (x - bmax.x) : 0.0);
            const double dy = (y < bmin.y) ? (bmin.y - y) : ((y > bmax.y) ? (y - bmax.y) : 0.0);
            const double dz = (z < bmin.z) ? (bmin.z - z) : ((z > bmax.z) ? (z - bmax.z) : 0.0);
            return std::sqrt(dx * dx + dy * dy + dz * dz);
        }

        [[nodiscard]] inline int classify_exterior_band(
            const double x, const double y, const double z,
            const glm::dvec3& bmin, const glm::dvec3& bmax,
            const double near_m, const double mid_m) noexcept {
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                return -1;
            }
            if (x >= bmin.x && x <= bmax.x &&
                y >= bmin.y && y <= bmax.y &&
                z >= bmin.z && z <= bmax.z) {
                return -1; // inside Halo (actively trained, exclude from frozen proxy)
            }
            const double d = dist_to_box(x, y, z, bmin, bmax);
            if (!std::isfinite(d)) {
                return -1;
            }
            if (d <= near_m) return 0;
            if (d <= mid_m) return 1;
            return 2;
        }

    } // namespace

    std::expected<std::vector<io::DiffuseSplatRecord>, std::string> sample_coarse_exterior_records(
        const std::filesystem::path& coarse_gshard_path,
        const glm::dvec3& block_halo_min,
        const glm::dvec3& block_halo_max,
        const CoarseProxyConfig& config,
        const std::stop_token stop) {
        if (config.max_proxy_splats == 0u) {
            return std::vector<io::DiffuseSplatRecord>{};
        }

        // Pass 1: count exterior splats in each distance band (near / mid / far) in streaming O(1) RAM.
        std::array<std::uint64_t, 3> band_counts{0, 0, 0};
        const auto pass1 = io::stream_gshard_records(
            coarse_gshard_path,
            0u,
            [&](const std::span<const io::DiffuseSplatRecord> chunk) {
                for (const auto& r : chunk) {
                    const int band = classify_exterior_band(
                        r.x, r.y, r.z, block_halo_min, block_halo_max,
                        config.near_band_m, config.mid_band_m);
                    if (band >= 0) {
                        ++band_counts[static_cast<std::size_t>(band)];
                    }
                }
                return true;
            },
            stop);
        if (!pass1) {
            return std::unexpected(pass1.error());
        }

        const std::uint64_t total_ext = band_counts[0] + band_counts[1] + band_counts[2];
        if (total_ext == 0u) {
            return std::vector<io::DiffuseSplatRecord>{};
        }

        // Allocate per-band quotas, redistributing surplus from underfilled bands so we use
        // the full exterior budget near the block boundary first.
        const std::array<double, 3> shares{
            std::max(0.0, config.near_quota_share),
            std::max(0.0, config.mid_quota_share),
            std::max(0.0, config.far_quota_share),
        };
        const double share_sum = std::max(1e-6, shares[0] + shares[1] + shares[2]);
        std::array<std::uint64_t, 3> quotas{0, 0, 0};
        std::uint64_t assigned = 0;
        for (std::size_t b = 0; b < 3u; ++b) {
            const std::uint64_t remaining =
                (config.max_proxy_splats > assigned) ? (config.max_proxy_splats - assigned) : 0u;
            const std::uint64_t want = static_cast<std::uint64_t>(
                std::llround((shares[b] / share_sum) * static_cast<double>(config.max_proxy_splats)));
            quotas[b] = std::min({band_counts[b], want, remaining});
            assigned += quotas[b];
        }
        // Redistribute leftover budget near -> mid -> far.
        if (assigned < config.max_proxy_splats) {
            std::uint64_t surplus = config.max_proxy_splats - assigned;
            for (std::size_t b = 0; b < 3u && surplus > 0u; ++b) {
                const std::uint64_t avail = band_counts[b] - quotas[b];
                const std::uint64_t add = std::min(avail, surplus);
                quotas[b] += add;
                surplus -= add;
            }
        }

        std::array<float, 3> log_scale_boost{0.0f, 0.0f, 0.0f};
        for (std::size_t b = 0; b < 3u; ++b) {
            if (quotas[b] > 0u && band_counts[b] > quotas[b]) {
                const double ratio = static_cast<double>(band_counts[b]) / static_cast<double>(quotas[b]);
                // Mild log-scale compensation preserves hole-free exterior silhouette when thinned.
                log_scale_boost[b] = static_cast<float>(std::min(0.65, 0.35 * std::log(ratio)));
            }
        }

        // Pass 2: deterministic Bresenham-style proportional selection per band.
        std::vector<io::DiffuseSplatRecord> out;
        out.reserve(static_cast<std::size_t>(quotas[0] + quotas[1] + quotas[2]));
        std::array<std::uint64_t, 3> acc{0, 0, 0};
        std::array<std::uint64_t, 3> emitted{0, 0, 0};

        const auto pass2 = io::stream_gshard_records(
            coarse_gshard_path,
            0u,
            [&](const std::span<const io::DiffuseSplatRecord> chunk) {
                for (const auto& r : chunk) {
                    const int band = classify_exterior_band(
                        r.x, r.y, r.z, block_halo_min, block_halo_max,
                        config.near_band_m, config.mid_band_m);
                    if (band < 0) {
                        continue;
                    }
                    const std::size_t bi = static_cast<std::size_t>(band);
                    if (quotas[bi] == 0u || emitted[bi] >= quotas[bi]) {
                        continue;
                    }
                    acc[bi] += quotas[bi];
                    if (acc[bi] < band_counts[bi]) {
                        continue;
                    }
                    acc[bi] -= band_counts[bi];
                    io::DiffuseSplatRecord rec = r;
                    if (log_scale_boost[bi] > 0.0f) {
                        rec.scale[0] += log_scale_boost[bi];
                        rec.scale[1] += log_scale_boost[bi];
                        rec.scale[2] += log_scale_boost[bi];
                    }
                    out.push_back(rec);
                    ++emitted[bi];
                }
                return true;
            },
            stop);
        if (!pass2) {
            return std::unexpected(pass2.error());
        }
        return out;
    }

    std::expected<std::optional<core::SplatData>, std::string> sample_coarse_exterior_proxy(
        const std::filesystem::path& coarse_gshard_path,
        const glm::dvec3& block_halo_min,
        const glm::dvec3& block_halo_max,
        const float scene_scale,
        const CoarseProxyConfig& config,
        const core::Device target_device,
        const std::stop_token stop) {
        auto recs = sample_coarse_exterior_records(
            coarse_gshard_path, block_halo_min, block_halo_max, config, stop);
        if (!recs) {
            return std::unexpected(recs.error());
        }
        if (recs->empty()) {
            return std::optional<core::SplatData>{std::nullopt};
        }
        auto splats = io::splat_data_from_diffuse_records(*recs, scene_scale, target_device);
        if (!splats) {
            return std::unexpected(splats.error());
        }
        return std::optional<core::SplatData>{std::move(*splats)};
    }

} // namespace geosun::splat::training::partition
