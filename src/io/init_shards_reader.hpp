/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "io/scene_bundle.hpp"

#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace geosun::splat::io {

    inline constexpr std::size_t kInitShardRecordBytes = 15u;

    struct InitShardTileMeta {
        std::int32_t gx = 0;
        std::int32_t gy = 0;
        float z_min = 0.0f;
        float z_max = 0.0f;
        std::uint64_t point_count = 0;
    };

    struct InitShardIndex {
        static constexpr std::array<char, 8> kMagic = {'G', 'S', 'I', 'S', '0', '0', '0', '1'};
        static constexpr std::uint32_t kVersion = 1u;

        enum Flags : std::uint32_t {
            kFlagDiffuseRecolored = 1u << 0,
        };

        double tile_size_m = 50.0;
        std::array<double, 3> world_min{0.0, 0.0, 0.0};
        std::array<double, 3> world_max{0.0, 0.0, 0.0};
        std::uint64_t total_points = 0;
        std::uint32_t flags = 0;
        std::filesystem::path shards_dir;
        std::vector<InitShardTileMeta> tiles;
    };

    [[nodiscard]] inline std::string init_shard_tile_filename(const std::int32_t gx,
                                                              const std::int32_t gy) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "t_%+05d_%+05d.bin", gx, gy);
        return std::string(buf);
    }

    [[nodiscard]] inline std::expected<InitShardIndex, std::string> read_init_shard_index(
        const std::filesystem::path& shards_dir) {
        const std::filesystem::path index_path = shards_dir / "index.bin";
        std::error_code ec;
        if (!core::native_fs::is_regular_file(index_path, ec)) {
            return std::unexpected("Missing init_shards index.bin");
        }
        const std::uint64_t file_bytes = core::native_fs::file_size(index_path, ec);
        if (ec || file_bytes < 92u || file_bytes > (64ULL << 20)) {
            return std::unexpected("Invalid init_shards index size");
        }
        std::ifstream in;
        if (!core::open_file_for_read(index_path, std::ios::binary, in)) {
            return std::unexpected("Cannot open init_shards index.bin");
        }
        std::vector<std::uint8_t> buf(static_cast<std::size_t>(file_bytes));
        if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()))) {
            return std::unexpected("Truncated init_shards index.bin");
        }

        const std::size_t payload_end = buf.size() - sizeof(std::uint64_t);
        std::uint64_t stored_hash = 0;
        std::memcpy(&stored_hash, buf.data() + payload_end, sizeof(std::uint64_t));
        if (stored_hash != detail::scene_bundle_fnv1a64(buf.data(), payload_end)) {
            return std::unexpected("Init shards index checksum mismatch");
        }
        if (std::memcmp(buf.data(), InitShardIndex::kMagic.data(), InitShardIndex::kMagic.size()) != 0) {
            return std::unexpected("Invalid init_shards index magic");
        }

        InitShardIndex out;
        out.shards_dir = shards_dir;
        std::size_t off = InitShardIndex::kMagic.size();
        std::uint32_t version = 0;
        std::uint32_t tile_count = 0;
        if (!detail::read_pod_le(buf, off, payload_end, version) || version != InitShardIndex::kVersion) {
            return std::unexpected("Unsupported init_shards index version");
        }
        if (!detail::read_pod_le(buf, off, payload_end, out.flags) ||
            !detail::read_pod_le(buf, off, payload_end, out.tile_size_m)) {
            return std::unexpected("Truncated init_shards header");
        }
        for (double& v : out.world_min) {
            if (!detail::read_pod_le(buf, off, payload_end, v) || !std::isfinite(v)) {
                return std::unexpected("Invalid init_shards world_min");
            }
        }
        for (double& v : out.world_max) {
            if (!detail::read_pod_le(buf, off, payload_end, v) || !std::isfinite(v)) {
                return std::unexpected("Invalid init_shards world_max");
            }
        }
        if (!detail::read_pod_le(buf, off, payload_end, out.total_points) ||
            !detail::read_pod_le(buf, off, payload_end, tile_count)) {
            return std::unexpected("Truncated init_shards counts");
        }
        if (!std::isfinite(out.tile_size_m) || out.tile_size_m <= 0.0 || tile_count > 1'000'000u) {
            return std::unexpected("Invalid init_shards header bounds");
        }
        for (std::size_t axis = 0; axis < 3u; ++axis) {
            if (out.world_min[axis] > out.world_max[axis]) {
                return std::unexpected("Invalid init_shards world bounds ordering");
            }
        }
        if (static_cast<std::uint64_t>(tile_count) * 24ULL != static_cast<std::uint64_t>(payload_end - off)) {
            return std::unexpected("Init shards index payload size mismatch");
        }

        out.tiles.resize(tile_count);
        std::unordered_set<std::uint64_t> seen_tiles;
        seen_tiles.reserve(tile_count);
        std::uint64_t sum_points = 0;
        for (std::uint32_t i = 0; i < tile_count; ++i) {
            auto& t = out.tiles[i];
            if (!detail::read_pod_le(buf, off, payload_end, t.gx) ||
                !detail::read_pod_le(buf, off, payload_end, t.gy) ||
                !detail::read_pod_le(buf, off, payload_end, t.z_min) ||
                !detail::read_pod_le(buf, off, payload_end, t.z_max) ||
                !detail::read_pod_le(buf, off, payload_end, t.point_count)) {
                return std::unexpected("Truncated init_shards tile entry");
            }
            if (!std::isfinite(t.z_min) || !std::isfinite(t.z_max) || t.z_min > t.z_max || t.point_count == 0u) {
                return std::unexpected("Invalid init_shards tile bounds");
            }
            if (t.point_count > std::numeric_limits<std::uint64_t>::max() / kInitShardRecordBytes) {
                return std::unexpected("Init shards tile point count exceeds byte size bounds");
            }
            if (t.point_count > std::numeric_limits<std::uint64_t>::max() - sum_points) {
                return std::unexpected("Init shards total point count overflow");
            }
            const std::uint64_t tile_key =
                (static_cast<std::uint64_t>(static_cast<std::uint32_t>(t.gx)) << 32) |
                static_cast<std::uint64_t>(static_cast<std::uint32_t>(t.gy));
            if (!seen_tiles.insert(tile_key).second) {
                return std::unexpected("Duplicate tile coordinates in init_shards index");
            }
            sum_points += t.point_count;
        }
        if (off != payload_end || sum_points != out.total_points) {
            return std::unexpected("Init shards index size or total point sum mismatch");
        }
        return out;
    }

    struct LoadedInitPoints {
        std::vector<float> xyz;        // N * 3
        std::vector<std::uint8_t> rgb; // N * 3
        [[nodiscard]] std::size_t count() const noexcept { return xyz.size() / 3u; }
    };

    // Streams all init_shard points inside [bmin, bmax] (inclusive), using XY overlap-area
    // weighted stride estimation plus deterministic reservoir capping at `max_points` so boxes
    // straddling multiple tile corners are neither severely under-sampled nor spatially truncated.
    [[nodiscard]] inline std::expected<LoadedInitPoints, std::string> load_init_shard_points_in_box(
        const InitShardIndex& index,
        const glm::dvec3& bmin,
        const glm::dvec3& bmax,
        const std::size_t max_points) {
        if (index.tiles.empty() || max_points == 0u) {
            return LoadedInitPoints{};
        }
        const double ts = index.tile_size_m;
        if (!std::isfinite(ts) || ts <= 0.0) {
            return std::unexpected("Invalid init_shards tile_size_m");
        }
        if (!(bmin.x <= bmax.x && bmin.y <= bmax.y && bmin.z <= bmax.z)) {
            return LoadedInitPoints{};
        }
        const std::int32_t gx_lo = static_cast<std::int32_t>(std::floor(bmin.x / ts));
        const std::int32_t gx_hi = static_cast<std::int32_t>(std::floor(bmax.x / ts));
        const std::int32_t gy_lo = static_cast<std::int32_t>(std::floor(bmin.y / ts));
        const std::int32_t gy_hi = static_cast<std::int32_t>(std::floor(bmax.y / ts));

        const double tile_area = ts * ts;
        std::vector<const InitShardTileMeta*> overlapping;
        double estimated_in_box = 0.0;
        for (const auto& t : index.tiles) {
            if (t.gx < gx_lo || t.gx > gx_hi || t.gy < gy_lo || t.gy > gy_hi) {
                continue;
            }
            if (static_cast<double>(t.z_max) < bmin.z || static_cast<double>(t.z_min) > bmax.z) {
                continue;
            }
            const double tx0 = static_cast<double>(t.gx) * ts;
            const double tx1 = tx0 + ts;
            const double ty0 = static_cast<double>(t.gy) * ts;
            const double ty1 = ty0 + ts;
            const double ox = std::max(0.0, std::min(bmax.x, tx1) - std::max(bmin.x, tx0));
            const double oy = std::max(0.0, std::min(bmax.y, ty1) - std::max(bmin.y, ty0));
            const double area_frac = std::clamp((ox * oy) / tile_area, 0.05, 1.0);
            overlapping.push_back(&t);
            estimated_in_box += static_cast<double>(t.point_count) * area_frac;
        }
        if (overlapping.empty()) {
            return LoadedInitPoints{};
        }

        const std::uint64_t est_points = static_cast<std::uint64_t>(std::ceil(estimated_in_box));
        // Keep 2x candidate headroom for the bounded SplitMix64 reservoir below so minor
        // area-fraction overestimates never under-fill max_points while still bounding disk CPU.
        const std::uint64_t reservoir_target =
            (max_points <= std::numeric_limits<std::uint64_t>::max() / 2u)
                ? (static_cast<std::uint64_t>(max_points) * 2u)
                : std::numeric_limits<std::uint64_t>::max();
        const std::uint64_t stride =
            (est_points > reservoir_target)
                ? std::max<std::uint64_t>(1u, est_points / reservoir_target)
                : 1u;

        LoadedInitPoints out;
        const std::size_t reserve_n = static_cast<std::size_t>(
            std::min<std::uint64_t>(max_points, std::max<std::uint64_t>(1u, (est_points + stride - 1u) / stride)));
        out.xyz.reserve(reserve_n * 3u);
        out.rgb.reserve(reserve_n * 3u);

        constexpr std::size_t kChunkRecords = 65536u;
        std::vector<std::uint8_t> raw(kChunkRecords * kInitShardRecordBytes);
        std::uint64_t seen = 0;
        std::uint64_t passed = 0;

        for (const InitShardTileMeta* t : overlapping) {
            if (t->point_count > std::numeric_limits<std::uint64_t>::max() / kInitShardRecordBytes) {
                return std::unexpected("Init shard tile point count overflow");
            }
            const std::filesystem::path tile_path =
                index.shards_dir / init_shard_tile_filename(t->gx, t->gy);
            std::error_code sz_ec;
            const std::uint64_t expected_bytes = t->point_count * kInitShardRecordBytes;
            const std::uint64_t actual_bytes = core::native_fs::file_size(tile_path, sz_ec);
            if (sz_ec || actual_bytes != expected_bytes) {
                return std::unexpected(std::format(
                    "Init shard tile size mismatch '{}'", core::path_to_utf8(tile_path)));
            }
            std::ifstream in;
            if (!core::open_file_for_read(tile_path, std::ios::binary, in)) {
                return std::unexpected(std::format(
                    "Cannot open init shard tile '{}'", core::path_to_utf8(tile_path)));
            }
            std::uint64_t remaining = t->point_count;
            while (remaining > 0u) {
                const std::size_t n = static_cast<std::size_t>(
                    std::min<std::uint64_t>(remaining, kChunkRecords));
                if (!in.read(reinterpret_cast<char*>(raw.data()),
                             static_cast<std::streamsize>(n * kInitShardRecordBytes))) {
                    return std::unexpected(std::format(
                        "Truncated init shard tile '{}'", core::path_to_utf8(tile_path)));
                }
                remaining -= n;
                for (std::size_t i = 0; i < n; ++i) {
                    const std::uint8_t* rec = raw.data() + i * kInitShardRecordBytes;
                    float xyz[3];
                    std::memcpy(xyz, rec, 12u);
                    if (!std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2])) {
                        continue;
                    }
                    if (xyz[0] < bmin.x || xyz[0] > bmax.x ||
                        xyz[1] < bmin.y || xyz[1] > bmax.y ||
                        xyz[2] < bmin.z || xyz[2] > bmax.z) {
                        continue;
                    }
                    if ((seen++ % stride) != 0u) {
                        continue;
                    }
                    const std::uint64_t k = passed++;
                    if (k < max_points) {
                        out.xyz.push_back(xyz[0]);
                        out.xyz.push_back(xyz[1]);
                        out.xyz.push_back(xyz[2]);
                        out.rgb.push_back(rec[12]);
                        out.rgb.push_back(rec[13]);
                        out.rgb.push_back(rec[14]);
                    } else {
                        std::uint64_t z = k + 0x9e3779b97f4a7c15ULL;
                        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
                        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
                        z = z ^ (z >> 31);
                        const std::uint64_t slot = z % (k + 1u);
                        if (slot < max_points) {
                            const std::size_t s = static_cast<std::size_t>(slot);
                            out.xyz[s * 3u + 0u] = xyz[0];
                            out.xyz[s * 3u + 1u] = xyz[1];
                            out.xyz[s * 3u + 2u] = xyz[2];
                            out.rgb[s * 3u + 0u] = rec[12];
                            out.rgb[s * 3u + 1u] = rec[13];
                            out.rgb[s * 3u + 2u] = rec[14];
                        }
                    }
                }
            }
        }
        return out;
    }

} // namespace geosun::splat::io
