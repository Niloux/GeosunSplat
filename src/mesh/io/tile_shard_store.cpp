/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/io/tile_shard_store.hpp"

#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/tensor.hpp"
#include "io/atomic_output_path.hpp"
#include "io/loader.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace geosun::splat::mesh {

    namespace {

        static_assert(
            std::endian::native == std::endian::little,
            "TileShardStore requires a little-endian host for GSHARD01 and binary_little_endian PLY I/O");

        constexpr std::array<char, 8> kGshardMagic = {'G', 'S', 'H', 'A', 'R', 'D', '0', '1'};
        constexpr std::size_t kGshardHeaderBytes = 16u;
        constexpr std::size_t kMaxPlyHeaderBytes = 1024u * 1024u;
        constexpr std::size_t kStreamChunkBytes = 64u * 1024u * 1024u;
        constexpr std::size_t kMaxTileBufferBytes = 2u * 1024u * 1024u;
        constexpr std::size_t kMaxTileBufferRecords = kMaxTileBufferBytes / sizeof(DiffuseSplatRecord);
        constexpr std::size_t kMaxTotalBufferBytes = 128u * 1024u * 1024u;
        constexpr std::size_t kMaxOpenShardFiles = 128u;
        constexpr std::size_t kMaxSpacingSamples = 200'000u;
        constexpr std::size_t kSplatDataChunkRows = 1'048'576u;
        constexpr std::size_t kMaxDenseGridCells = 65'536u;

        constexpr float kAlphaThreshold = 1.0f / 255.0f;
        constexpr float kAutoVoxelDetail = 0.65f;
        constexpr float kAutoVoxelMin = 0.015f;
        constexpr float kShC0 = 0.28209479177387814f;
        constexpr float kDefaultLogScale = -5.0f;
        constexpr double kDefaultMacroTileSizeM = 200.0;
        constexpr double kDefaultHaloM = 20.0;

        [[nodiscard]] std::uint64_t current_pid() noexcept {
#ifdef _WIN32
            return static_cast<std::uint64_t>(GetCurrentProcessId());
#else
            return static_cast<std::uint64_t>(::getpid());
#endif
        }

        [[nodiscard]] std::string format_macro_id(const std::int32_t mx, const std::int32_t my) {
            const std::int64_t abs_mx =
                mx >= 0 ? static_cast<std::int64_t>(mx) : -static_cast<std::int64_t>(mx);
            const std::int64_t abs_my =
                my >= 0 ? static_cast<std::int64_t>(my) : -static_cast<std::int64_t>(my);
            return std::format(
                "Tile_{}{:03d}_{}{:03d}",
                mx >= 0 ? '+' : '-',
                abs_mx,
                my >= 0 ? '+' : '-',
                abs_my);
        }

        [[nodiscard]] inline float sigmoid_f(const float x) noexcept {
            if (x >= 0.0f) {
                const float e = std::exp(-x);
                return 1.0f / (1.0f + e);
            }
            const float e = std::exp(x);
            return e / (1.0f + e);
        }

        [[nodiscard]] inline bool is_finite_dvec3(const glm::dvec3& v) noexcept {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        }

        [[nodiscard]] inline bool is_valid_diffuse_record(const DiffuseSplatRecord& r) noexcept {
            if (!std::isfinite(r.x) || !std::isfinite(r.y) || !std::isfinite(r.z) ||
                !std::isfinite(r.f_dc[0]) || !std::isfinite(r.f_dc[1]) || !std::isfinite(r.f_dc[2]) ||
                !std::isfinite(r.scale[0]) || !std::isfinite(r.scale[1]) || !std::isfinite(r.scale[2]) ||
                !std::isfinite(r.rot[0]) || !std::isfinite(r.rot[1]) || !std::isfinite(r.rot[2]) ||
                !std::isfinite(r.rot[3]) || !std::isfinite(r.opacity)) {
                return false;
            }
            if (!std::isfinite(std::exp(r.scale[0])) ||
                !std::isfinite(std::exp(r.scale[1])) ||
                !std::isfinite(std::exp(r.scale[2]))) {
                return false;
            }
            const float q2 = r.rot[0] * r.rot[0] + r.rot[1] * r.rot[1] +
                             r.rot[2] * r.rot[2] + r.rot[3] * r.rot[3];
            if (!(q2 > 1e-16f)) {
                return false;
            }
            return sigmoid_f(r.opacity) > kAlphaThreshold;
        }

        // Conservative XY halo reach including the splat's 3-sigma support radius (capped at halo_m)
        // so large splats whose center lies just outside a macro-tile's Halo wall still enter its Halo.
        [[nodiscard]] inline double splat_halo_reach(
            const DiffuseSplatRecord& rec,
            const double halo_m) noexcept {
            if (!(halo_m > 0.0)) {
                return 0.0;
            }
            const float max_log_scale = std::max({rec.scale[0], rec.scale[1], rec.scale[2]});
            const double support =
                (max_log_scale > 20.0f)
                    ? halo_m
                    : std::clamp(3.0 * std::exp(static_cast<double>(max_log_scale)), 0.0, halo_m);
            return halo_m + support;
        }

        [[nodiscard]] inline bool record_in_owned_core_box(
            const DiffuseSplatRecord& rec,
            const TileShardEntry& entry,
            const bool inclusive_max_x,
            const bool inclusive_max_y,
            const bool inclusive_max_z) noexcept {
            const double px = static_cast<double>(rec.x);
            const double py = static_cast<double>(rec.y);
            const double pz = static_cast<double>(rec.z);
            const bool in_x =
                (px >= entry.core_min.x) &&
                (inclusive_max_x ? (px <= entry.core_max.x) : (px < entry.core_max.x));
            const bool in_y =
                (py >= entry.core_min.y) &&
                (inclusive_max_y ? (py <= entry.core_max.y) : (py < entry.core_max.y));
            const bool in_z =
                (pz >= entry.core_min.z) &&
                (inclusive_max_z ? (pz <= entry.core_max.z) : (pz < entry.core_max.z));
            return in_x && in_y && in_z;
        }

        class PreparedSpatialFilter {
        public:
            [[nodiscard]] static std::expected<PreparedSpatialFilter, std::string> create(
                const TileSpatialFilter* filter) {
                PreparedSpatialFilter out;
                if (filter == nullptr) {
                    return out;
                }
                if (filter->has_cropbox) {
                    if (!std::isfinite(filter->box_half_extents.x) ||
                        !std::isfinite(filter->box_half_extents.y) ||
                        !std::isfinite(filter->box_half_extents.z) ||
                        !(filter->box_half_extents.x > 0.0f) ||
                        !(filter->box_half_extents.y > 0.0f) ||
                        !(filter->box_half_extents.z > 0.0f)) {
                        return std::unexpected("TileSpatialFilter has invalid cropbox half extents");
                    }
                    out.has_cropbox_ = true;
                    out.world_to_box_ = filter->world_to_box;
                    out.box_half_extents_ = filter->box_half_extents;
                }
                if (std::isfinite(filter->max_range) && filter->max_range > 0.0f) {
                    if (!filter->camera_centers.empty()) {
                        out.max_range_ = filter->max_range;
                        out.max_range_sq_ = filter->max_range * filter->max_range;
                        out.cam_centers_.reserve(filter->camera_centers.size());
                        glm::vec3 cmin(std::numeric_limits<float>::infinity());
                        glm::vec3 cmax(-std::numeric_limits<float>::infinity());
                        for (const glm::vec3& c : filter->camera_centers) {
                            if (std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z)) {
                                out.cam_centers_.push_back(c);
                                cmin = glm::min(cmin, c);
                                cmax = glm::max(cmax, c);
                            }
                        }
                        if (!out.cam_centers_.empty()) {
                            out.has_range_filter_ = true;
                            out.aabb_min_ = cmin - glm::vec3(out.max_range_);
                            out.aabb_max_ = cmax + glm::vec3(out.max_range_);
                            if (out.cam_centers_.size() > 32u) {
                                out.use_grid_ = true;
                                out.inv_cell_ = 1.0 / static_cast<double>(out.max_range_);
                                out.cam_grid_.reserve(out.cam_centers_.size());
                                for (std::size_t ci = 0u; ci < out.cam_centers_.size(); ++ci) {
                                    const glm::vec3& c = out.cam_centers_[ci];
                                    const CamCellKey k{
                                        static_cast<std::int64_t>(std::floor(static_cast<double>(c.x) * out.inv_cell_)),
                                        static_cast<std::int64_t>(std::floor(static_cast<double>(c.y) * out.inv_cell_)),
                                        static_cast<std::int64_t>(std::floor(static_cast<double>(c.z) * out.inv_cell_)),
                                    };
                                    out.cam_grid_[k].push_back(static_cast<std::uint32_t>(ci));
                                }
                            }
                        }
                    } else if (filter->has_camera_bbox &&
                               std::isfinite(filter->camera_bbox_min.x) &&
                               std::isfinite(filter->camera_bbox_min.y) &&
                               std::isfinite(filter->camera_bbox_min.z) &&
                               std::isfinite(filter->camera_bbox_max.x) &&
                               std::isfinite(filter->camera_bbox_max.y) &&
                               std::isfinite(filter->camera_bbox_max.z)) {
                        out.has_range_filter_ = true;
                        out.max_range_ = filter->max_range;
                        out.max_range_sq_ = filter->max_range * filter->max_range;
                        out.aabb_min_ = filter->camera_bbox_min - glm::vec3(out.max_range_);
                        out.aabb_max_ = filter->camera_bbox_max + glm::vec3(out.max_range_);
                    }
                }
                return out;
            }

            [[nodiscard]] bool active() const noexcept {
                return has_cropbox_ || has_range_filter_;
            }

            [[nodiscard]] bool accept(const float mx, const float my, const float mz) const noexcept {
                if (has_cropbox_) {
                    const glm::vec4 local = world_to_box_ * glm::vec4(mx, my, mz, 1.0f);
                    if (std::abs(local.x) > box_half_extents_.x ||
                        std::abs(local.y) > box_half_extents_.y ||
                        std::abs(local.z) > box_half_extents_.z) {
                        return false;
                    }
                }
                if (has_range_filter_) {
                    if (mx < aabb_min_.x || mx > aabb_max_.x ||
                        my < aabb_min_.y || my > aabb_max_.y ||
                        mz < aabb_min_.z || mz > aabb_max_.z) {
                        return false;
                    }
                    if (!cam_centers_.empty()) {
                        if (!use_grid_) {
                            for (const glm::vec3& c : cam_centers_) {
                                const float dx = mx - c.x;
                                const float dy = my - c.y;
                                const float dz = mz - c.z;
                                if (dx * dx + dy * dy + dz * dz <= max_range_sq_) {
                                    return true;
                                }
                            }
                            return false;
                        }
                        const std::int64_t cx = static_cast<std::int64_t>(std::floor(static_cast<double>(mx) * inv_cell_));
                        const std::int64_t cy = static_cast<std::int64_t>(std::floor(static_cast<double>(my) * inv_cell_));
                        const std::int64_t cz = static_cast<std::int64_t>(std::floor(static_cast<double>(mz) * inv_cell_));
                        auto check_cell = [&](const std::int64_t gx, const std::int64_t gy, const std::int64_t gz) noexcept {
                            const auto it = cam_grid_.find(CamCellKey{gx, gy, gz});
                            if (it == cam_grid_.end()) {
                                return false;
                            }
                            for (const std::uint32_t ci : it->second) {
                                const glm::vec3& c = cam_centers_[ci];
                                const float dx = mx - c.x;
                                const float dy = my - c.y;
                                const float dz = mz - c.z;
                                if (dx * dx + dy * dy + dz * dz <= max_range_sq_) {
                                    return true;
                                }
                            }
                            return false;
                        };
                        if (check_cell(cx, cy, cz)) {
                            return true;
                        }
                        for (std::int64_t dz = -1; dz <= 1; ++dz) {
                            for (std::int64_t dy = -1; dy <= 1; ++dy) {
                                for (std::int64_t dx = -1; dx <= 1; ++dx) {
                                    if (dx == 0 && dy == 0 && dz == 0) {
                                        continue;
                                    }
                                    if (check_cell(cx + dx, cy + dy, cz + dz)) {
                                        return true;
                                    }
                                }
                            }
                        }
                        return false;
                    }
                }
                return true;
            }

        private:
            struct CamCellKey {
                std::int64_t x = 0;
                std::int64_t y = 0;
                std::int64_t z = 0;
                bool operator==(const CamCellKey&) const = default;
            };
            struct CamCellKeyHash {
                std::size_t operator()(const CamCellKey& k) const noexcept {
                    std::uint64_t h = static_cast<std::uint64_t>(k.x) * 0x9E3779B97F4A7C15ULL;
                    h ^= static_cast<std::uint64_t>(k.y) * 0xBF58476D1CE4E5B9ULL + (h << 6u) + (h >> 2u);
                    h ^= static_cast<std::uint64_t>(k.z) * 0x94D049BB133111EBULL + (h << 6u) + (h >> 2u);
                    return static_cast<std::size_t>(h);
                }
            };

            bool has_cropbox_ = false;
            glm::mat4 world_to_box_{1.0f};
            glm::vec3 box_half_extents_{0.0f};
            bool has_range_filter_ = false;
            bool use_grid_ = false;
            float max_range_ = 0.0f;
            float max_range_sq_ = 0.0f;
            double inv_cell_ = 0.0;
            glm::vec3 aabb_min_{0.0f};
            glm::vec3 aabb_max_{0.0f};
            std::vector<glm::vec3> cam_centers_;
            std::unordered_map<CamCellKey, std::vector<std::uint32_t>, CamCellKeyHash> cam_grid_;
        };

        [[nodiscard]] std::size_t probe_shard_record_count(const std::filesystem::path& path) noexcept {
            try {
                std::ifstream ifs;
                if (!core::open_file_for_read(path, std::ios::binary, ifs)) {
                    return 0u;
                }
                std::array<char, kGshardHeaderBytes> header{};
                ifs.read(header.data(), static_cast<std::streamsize>(header.size()));
                const std::size_t got = static_cast<std::size_t>(ifs.gcount());
                ifs.close();
                if (got == kGshardHeaderBytes &&
                    std::memcmp(header.data(), kGshardMagic.data(), kGshardMagic.size()) == 0) {
                    std::uint64_t count = 0u;
                    std::memcpy(&count, header.data() + 8u, sizeof(count));
                    if (count <= static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
                        return static_cast<std::size_t>(count);
                    }
                    return 0u;
                }
                if (got >= 4u && header[0] == 'p' && header[1] == 'l' && header[2] == 'y' &&
                    (header[3] == '\n' || (header[3] == '\r' && got >= 5u && header[4] == '\n'))) {
                    if (const auto vc = probe_ply_vertex_count(path); vc.has_value()) {
                        return *vc;
                    }
                }
            } catch (...) {
            }
            return 0u;
        }

        [[nodiscard]] bool checked_mul_u64(
            const std::uint64_t a,
            const std::uint64_t b,
            std::uint64_t& out) noexcept {
            if (a != 0u && b > std::numeric_limits<std::uint64_t>::max() / a) {
                return false;
            }
            out = a * b;
            return true;
        }

        [[nodiscard]] bool checked_add_u64(
            const std::uint64_t a,
            const std::uint64_t b,
            std::uint64_t& out) noexcept {
            if (b > std::numeric_limits<std::uint64_t>::max() - a) {
                return false;
            }
            out = a + b;
            return true;
        }

        [[nodiscard]] bool checked_floor_tile_coord(
            const double coord,
            const double tile_size_m,
            std::int32_t& out) noexcept {
            const double q = std::floor(coord / tile_size_m);
            constexpr double kMinIdx = static_cast<double>(std::numeric_limits<std::int32_t>::min() + 1);
            constexpr double kMaxIdx = static_cast<double>(std::numeric_limits<std::int32_t>::max() - 1);
            if (!std::isfinite(q) || q < kMinIdx || q > kMaxIdx) {
                return false;
            }
            out = static_cast<std::int32_t>(q);
            return true;
        }

        [[nodiscard]] bool checked_ceil_minus_one_tile_coord(
            const double coord,
            const double tile_size_m,
            std::int32_t& out) noexcept {
            const double q = std::ceil(coord / tile_size_m) - 1.0;
            constexpr double kMinIdx = static_cast<double>(std::numeric_limits<std::int32_t>::min() + 1);
            constexpr double kMaxIdx = static_cast<double>(std::numeric_limits<std::int32_t>::max() - 1);
            if (!std::isfinite(q) || q < kMinIdx || q > kMaxIdx) {
                return false;
            }
            out = static_cast<std::int32_t>(q);
            return true;
        }

        [[nodiscard]] std::string to_ascii_lower(const std::string_view text) {
            std::string out;
            out.reserve(text.size());
            for (const char ch : text) {
                out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
            }
            return out;
        }

        [[nodiscard]] bool is_safe_relative_shard_path(const std::string_view raw) {
            if (raw.empty()) {
                return false;
            }
            if (raw.front() == '/' || raw.front() == '\\') {
                return false;
            }
            for (const char ch : raw) {
                if (ch == '\0' || ch == ':') {
                    return false;
                }
            }
            if (raw.back() == '/' || raw.back() == '\\') {
                return false;
            }

            std::size_t pos = 0u;
            bool saw_segment = false;
            while (pos < raw.size()) {
                const std::size_t sep = raw.find_first_of("/\\", pos);
                const std::string_view seg =
                    (sep == std::string_view::npos) ? raw.substr(pos) : raw.substr(pos, sep - pos);
                if (seg == "..") {
                    return false;
                }
                if (!seg.empty() && seg != ".") {
                    saw_segment = true;
                }
                if (sep == std::string_view::npos) {
                    break;
                }
                pos = sep + 1u;
            }
            if (!saw_segment) {
                return false;
            }

            const std::filesystem::path rel = core::utf8_to_path(std::string(raw));
            if (rel.empty() || rel.is_absolute() || rel.has_root_name() || rel.has_root_directory()) {
                return false;
            }
            for (const auto& part : rel) {
                if (part == "..") {
                    return false;
                }
            }
            const auto fname = rel.filename();
            if (fname.empty() || fname == "." || fname == "..") {
                return false;
            }
            return true;
        }

        // ---- Multi-scale spatial spacing estimation (matches adaptive_extractor.cpp) ----

        [[nodiscard]] std::expected<float, std::string> estimate_spatial_spacing(
            const std::vector<float>& means_xyz,
            const std::size_t num_splats) {
            constexpr std::size_t kMinPoints = 16u;
            constexpr std::uint32_t kKeyBits = 21u;
            constexpr std::uint64_t kKeyLimit = 1ULL << kKeyBits;
            constexpr float kEnoughRatio = 0.45f;
            constexpr int kRounds = 12;

            if (num_splats < kMinPoints) {
                return kAutoVoxelMin / kAutoVoxelDetail;
            }

            std::array<double, 3> low = {
                std::numeric_limits<double>::max(),
                std::numeric_limits<double>::max(),
                std::numeric_limits<double>::max(),
            };
            std::array<double, 3> high = {
                std::numeric_limits<double>::lowest(),
                std::numeric_limits<double>::lowest(),
                std::numeric_limits<double>::lowest(),
            };
            std::size_t finite_n = 0u;
            for (std::size_t i = 0u; i < num_splats; ++i) {
                const float mx = means_xyz[i * 3u + 0u];
                const float my = means_xyz[i * 3u + 1u];
                const float mz = means_xyz[i * 3u + 2u];
                if (!std::isfinite(mx) || !std::isfinite(my) || !std::isfinite(mz)) {
                    continue;
                }
                low[0] = std::min(low[0], static_cast<double>(mx));
                low[1] = std::min(low[1], static_cast<double>(my));
                low[2] = std::min(low[2], static_cast<double>(mz));
                high[0] = std::max(high[0], static_cast<double>(mx));
                high[1] = std::max(high[1], static_cast<double>(my));
                high[2] = std::max(high[2], static_cast<double>(mz));
                ++finite_n;
            }
            if (finite_n < kMinPoints) {
                return std::unexpected("Insufficient finite Gaussian centers to derive voxel_size");
            }
            const double dx = high[0] - low[0];
            const double dy = high[1] - low[1];
            const double dz = high[2] - low[2];
            const double diag = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (!(diag > 0.0) || !std::isfinite(diag)) {
                return std::unexpected("Degenerate Gaussian bounding box while deriving voxel_size");
            }

            std::vector<std::uint64_t> keys;
            keys.reserve(finite_n);
            std::vector<std::pair<float, std::uint32_t>> occupied;

            auto measure = [&](const float cell_size, float& result) -> bool {
                keys.clear();
                const double inv_cell = 1.0 / static_cast<double>(cell_size);
                for (std::size_t i = 0u; i < num_splats; ++i) {
                    const float mx = means_xyz[i * 3u + 0u];
                    const float my = means_xyz[i * 3u + 1u];
                    const float mz = means_xyz[i * 3u + 2u];
                    if (!std::isfinite(mx) || !std::isfinite(my) || !std::isfinite(mz)) {
                        continue;
                    }
                    const auto q = [&](const double v, const int axis) -> std::uint64_t {
                        const double idx = (v - low[static_cast<std::size_t>(axis)]) * inv_cell;
                        return static_cast<std::uint64_t>(
                            std::clamp(idx, 0.0, static_cast<double>(kKeyLimit - 1u)));
                    };
                    keys.push_back(
                        q(mx, 0) | (q(my, 1) << kKeyBits) | (q(mz, 2) << (2u * kKeyBits)));
                }
                if (keys.size() < kMinPoints) {
                    return false;
                }
                std::sort(keys.begin(), keys.end());
                occupied.clear();
                for (std::size_t i = 0u; i < keys.size();) {
                    const std::size_t first = i;
                    while (++i < keys.size() && keys[i] == keys[first]) {
                    }
                    const std::uint64_t per_cell = i - first;
                    occupied.emplace_back(
                        cell_size / std::sqrt(static_cast<float>(per_cell)),
                        static_cast<std::uint32_t>(per_cell));
                }
                std::sort(occupied.begin(), occupied.end());
                std::uint64_t seen = 0u;
                for (const auto& [val, wt] : occupied) {
                    seen += wt;
                    if (2u * seen >= keys.size()) {
                        result = val;
                        return result <= kEnoughRatio * cell_size;
                    }
                }
                return false;
            };

            float cell = static_cast<float>(diag / 1024.0);
            float spacing = kAutoVoxelMin / kAutoVoxelDetail;
            bool enough = false;
            for (int r = 0; r < kRounds && !enough; ++r) {
                enough = measure(cell, spacing);
                if (!enough) {
                    cell *= 2.0f;
                }
            }
            if (enough) {
                for (int r = 0; r < kRounds; ++r) {
                    float finer = spacing;
                    if (!measure(0.5f * cell, finer)) {
                        break;
                    }
                    cell *= 0.5f;
                    spacing = finer;
                }
            }
            if (!std::isfinite(spacing) || !(spacing > 0.0f)) {
                return std::unexpected("Estimated spatial splat spacing is non-finite or non-positive");
            }
            return spacing;
        }

        // Deterministic power-of-2 stride reservoir maintaining uniform coverage across the full
        // stream with strictly bounded host memory (<= 200,000 points = 2.4 MiB).
        struct SpacingSampleReservoir {
            std::vector<float> xyz;
            std::size_t stride = 1u;
            std::size_t total_seen = 0u;

            void add(const float x, const float y, const float z) {
                if (total_seen % stride == 0u) {
                    const std::size_t current_count = xyz.size() / 3u;
                    if (current_count >= kMaxSpacingSamples) {
                        std::size_t dst = 0u;
                        for (std::size_t src = 0u; src < current_count; src += 2u) {
                            xyz[dst * 3u + 0u] = xyz[src * 3u + 0u];
                            xyz[dst * 3u + 1u] = xyz[src * 3u + 1u];
                            xyz[dst * 3u + 2u] = xyz[src * 3u + 2u];
                            ++dst;
                        }
                        xyz.resize(dst * 3u);
                        stride *= 2u;
                    }
                    if (total_seen % stride == 0u) {
                        xyz.push_back(x);
                        xyz.push_back(y);
                        xyz.push_back(z);
                    }
                }
                ++total_seen;
            }

            [[nodiscard]] std::expected<float, std::string> compute_spacing() const {
                const std::size_t sample_count = xyz.size() / 3u;
                auto spacing_res = estimate_spatial_spacing(xyz, sample_count);
                if (!spacing_res) {
                    return std::unexpected(spacing_res.error());
                }
                float spacing = *spacing_res;
                // Correct 2D surface-density spacing from uniform subsample size back to full valid
                // splat density: spacing_full = spacing_sub * sqrt(sample_count / total_seen).
                if (sample_count >= 16u && total_seen > sample_count) {
                    const double scale =
                        std::sqrt(static_cast<double>(sample_count) / static_cast<double>(total_seen));
                    spacing = static_cast<float>(static_cast<double>(spacing) * scale);
                }
                if (!std::isfinite(spacing) || !(spacing > 0.0f)) {
                    return std::unexpected("Computed spatial splat spacing is non-finite or non-positive");
                }
                return spacing;
            }
        };

        // ---- Grid indexing helpers ----

        struct TileKey {
            std::int32_t mx = 0;
            std::int32_t my = 0;
            bool operator==(const TileKey&) const = default;
        };

        struct TileKeyHash {
            std::size_t operator()(const TileKey& k) const noexcept {
                const std::uint64_t u =
                    (static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.mx)) << 32u) |
                    static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.my));
                const std::uint64_t mixed = (u ^ (u >> 30u)) * 0xBF58476D1CE4E5B9ULL;
                return static_cast<std::size_t>(mixed ^ (mixed >> 27u));
            }
        };

        class TileIndexGrid {
        public:
            void build(const std::vector<TileShardStore::MacroTileBox>& tiles) {
                dense_.clear();
                sparse_.clear();
                use_dense_ = false;
                if (tiles.empty()) {
                    return;
                }
                min_mx_ = tiles.front().mx;
                max_mx_ = tiles.front().mx;
                min_my_ = tiles.front().my;
                max_my_ = tiles.front().my;
                for (const auto& t : tiles) {
                    min_mx_ = std::min(min_mx_, t.mx);
                    max_mx_ = std::max(max_mx_, t.mx);
                    min_my_ = std::min(min_my_, t.my);
                    max_my_ = std::max(max_my_, t.my);
                }
                const std::int64_t span_x = static_cast<std::int64_t>(max_mx_) - static_cast<std::int64_t>(min_mx_) + 1;
                const std::int64_t span_y = static_cast<std::int64_t>(max_my_) - static_cast<std::int64_t>(min_my_) + 1;
                if (span_x > 0 && span_y > 0 &&
                    static_cast<std::uint64_t>(span_x) <= kMaxDenseGridCells &&
                    static_cast<std::uint64_t>(span_y) <= kMaxDenseGridCells / static_cast<std::uint64_t>(span_x)) {
                    use_dense_ = true;
                    width_ = static_cast<std::size_t>(span_x);
                    dense_.assign(static_cast<std::size_t>(span_x * span_y), -1);
                    for (std::size_t i = 0u; i < tiles.size(); ++i) {
                        const std::size_t dx = static_cast<std::size_t>(
                            static_cast<std::int64_t>(tiles[i].mx) - static_cast<std::int64_t>(min_mx_));
                        const std::size_t dy = static_cast<std::size_t>(
                            static_cast<std::int64_t>(tiles[i].my) - static_cast<std::int64_t>(min_my_));
                        dense_[dy * width_ + dx] = static_cast<std::int32_t>(i);
                    }
                } else {
                    sparse_.reserve(tiles.size());
                    for (std::size_t i = 0u; i < tiles.size(); ++i) {
                        sparse_.emplace(TileKey{tiles[i].mx, tiles[i].my}, i);
                    }
                }
            }

            [[nodiscard]] std::optional<std::size_t> find(
                const std::int32_t mx,
                const std::int32_t my) const noexcept {
                if (mx < min_mx_ || mx > max_mx_ || my < min_my_ || my > max_my_) {
                    return std::nullopt;
                }
                if (use_dense_) {
                    const std::size_t dx = static_cast<std::size_t>(
                        static_cast<std::int64_t>(mx) - static_cast<std::int64_t>(min_mx_));
                    const std::size_t dy = static_cast<std::size_t>(
                        static_cast<std::int64_t>(my) - static_cast<std::int64_t>(min_my_));
                    const std::int32_t idx = dense_[dy * width_ + dx];
                    if (idx < 0) {
                        return std::nullopt;
                    }
                    return static_cast<std::size_t>(idx);
                }
                const auto it = sparse_.find(TileKey{mx, my});
                if (it == sparse_.end()) {
                    return std::nullopt;
                }
                return it->second;
            }

            template <typename Fn>
            [[nodiscard]] std::expected<void, std::string> for_each_padded_tile(
                const double px,
                const double py,
                const double tile_size_m,
                const double halo_m,
                const std::vector<TileShardStore::MacroTileBox>& macro_tiles,
                const std::optional<TileKey> guaranteed_own,
                Fn&& fn) const {
                if (halo_m == 0.0 && guaranteed_own.has_value()) {
                    if (const auto idx = find(guaranteed_own->mx, guaranteed_own->my); idx.has_value()) {
                        return fn(*idx);
                    }
                    return {};
                }

                const double lo_x_d = std::floor((px - halo_m) / tile_size_m) - 1.0;
                const double hi_x_d = std::floor((px + halo_m) / tile_size_m) + 1.0;
                const double lo_y_d = std::floor((py - halo_m) / tile_size_m) - 1.0;
                const double hi_y_d = std::floor((py + halo_m) / tile_size_m) + 1.0;

                const double min_x_bound = static_cast<double>(min_mx_);
                const double max_x_bound = static_cast<double>(max_mx_);
                const double min_y_bound = static_cast<double>(min_my_);
                const double max_y_bound = static_cast<double>(max_my_);

                if (hi_x_d < min_x_bound || lo_x_d > max_x_bound ||
                    hi_y_d < min_y_bound || lo_y_d > max_y_bound) {
                    if (guaranteed_own.has_value()) {
                        if (const auto idx = find(guaranteed_own->mx, guaranteed_own->my); idx.has_value()) {
                            return fn(*idx);
                        }
                    }
                    return {};
                }

                const std::int64_t x_begin = static_cast<std::int64_t>(std::max(lo_x_d, min_x_bound));
                const std::int64_t x_end = static_cast<std::int64_t>(std::min(hi_x_d, max_x_bound));
                const std::int64_t y_begin = static_cast<std::int64_t>(std::max(lo_y_d, min_y_bound));
                const std::int64_t y_end = static_cast<std::int64_t>(std::min(hi_y_d, max_y_bound));

                for (std::int64_t gy = y_begin; gy <= y_end; ++gy) {
                    for (std::int64_t gx = x_begin; gx <= x_end; ++gx) {
                        const auto mx = static_cast<std::int32_t>(gx);
                        const auto my = static_cast<std::int32_t>(gy);
                        const auto idx = find(mx, my);
                        if (!idx.has_value()) {
                            continue;
                        }
                        const auto& box = macro_tiles[*idx];
                        const bool is_own =
                            guaranteed_own.has_value() &&
                            guaranteed_own->mx == mx &&
                            guaranteed_own->my == my;
                        if (is_own ||
                            (px >= box.core_min.x - halo_m && px <= box.core_max.x + halo_m &&
                             py >= box.core_min.y - halo_m && py <= box.core_max.y + halo_m)) {
                            if (auto res = fn(*idx); !res) {
                                return res;
                            }
                        }
                    }
                }
                return {};
            }

        private:
            bool use_dense_ = false;
            std::int32_t min_mx_ = 0;
            std::int32_t max_mx_ = 0;
            std::int32_t min_my_ = 0;
            std::int32_t max_my_ = 0;
            std::size_t width_ = 0u;
            std::vector<std::int32_t> dense_;
            std::unordered_map<TileKey, std::size_t, TileKeyHash> sparse_;
        };

        // ---- RAII scratch directory & bounded multi-tile .gshard writer ----

        class ScopedScratchDir {
        public:
            ScopedScratchDir() = default;
            explicit ScopedScratchDir(std::filesystem::path dir)
                : dir_(std::move(dir)), owned_(!dir_.empty()) {}

            ~ScopedScratchDir() { cleanup(); }

            ScopedScratchDir(const ScopedScratchDir&) = delete;
            ScopedScratchDir& operator=(const ScopedScratchDir&) = delete;

            [[nodiscard]] const std::filesystem::path& path() const noexcept { return dir_; }

            [[nodiscard]] std::filesystem::path release() noexcept {
                owned_ = false;
                return std::move(dir_);
            }

            void cleanup() noexcept {
                if (owned_ && !dir_.empty()) {
                    std::error_code ec;
                    (void)core::native_fs::remove_all(dir_, ec);
                }
                owned_ = false;
                dir_.clear();
            }

        private:
            std::filesystem::path dir_;
            bool owned_ = false;
        };

        [[nodiscard]] std::expected<std::filesystem::path, std::string> create_unique_scratch_dir(
            const std::filesystem::path& parent_dir) {
            if (parent_dir.empty()) {
                return std::unexpected("Scratch parent directory must not be empty");
            }
            std::error_code ec;
            (void)core::native_fs::create_directories(parent_dir, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed to create scratch parent directory '{}': {}",
                    core::path_to_utf8(parent_dir),
                    ec.message()));
            }

            static std::atomic<std::uint64_t> s_nonce{0u};
            const std::uint64_t pid = current_pid();
            const std::uint64_t ts = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::system_clock::now().time_since_epoch())
                    .count());

            for (int attempt = 0; attempt < 64; ++attempt) {
                const std::string name =
                    (attempt == 0)
                        ? std::format(".mesh_shards_{}_{}", pid, ts)
                        : std::format(
                              ".mesh_shards_{}_{}_{}",
                              pid,
                              ts,
                              s_nonce.fetch_add(1u, std::memory_order_relaxed) + 1u);
                const std::filesystem::path candidate = parent_dir / core::utf8_to_path(name);
                ec.clear();
                if (core::native_fs::create_directory(candidate, ec)) {
                    return candidate;
                }
                if (ec) {
                    return std::unexpected(std::format(
                        "Failed to create scratch shard directory '{}': {}",
                        core::path_to_utf8(candidate),
                        ec.message()));
                }
            }
            return std::unexpected(std::format(
                "Failed to allocate a unique scratch shard directory under '{}'",
                core::path_to_utf8(parent_dir)));
        }

        void encode_gshard_header(std::array<char, kGshardHeaderBytes>& header, const std::uint64_t count) noexcept {
            std::memcpy(header.data(), kGshardMagic.data(), kGshardMagic.size());
            std::memcpy(header.data() + 8u, &count, sizeof(count));
        }

        class ShardWriterPool {
        public:
            ShardWriterPool(
                const std::filesystem::path& scratch_dir,
                const std::vector<TileShardStore::MacroTileBox>& macro_tiles)
                : release_on_flush_(macro_tiles.size() > 64u) {
                tiles_.resize(macro_tiles.size());
                for (std::size_t i = 0u; i < macro_tiles.size(); ++i) {
                    tiles_[i].path = scratch_dir / core::utf8_to_path(macro_tiles[i].id + ".gshard");
                }
            }

            ~ShardWriterPool() { close_all_noexcept(); }

            ShardWriterPool(const ShardWriterPool&) = delete;
            ShardWriterPool& operator=(const ShardWriterPool&) = delete;

            [[nodiscard]] std::expected<void, std::string> append(
                const std::size_t tile_idx,
                const DiffuseSplatRecord& rec) {
                auto& state = tiles_[tile_idx];
                state.buffer.push_back(rec);
                total_buffered_bytes_ += sizeof(DiffuseSplatRecord);

                if (state.buffer.size() >= kMaxTileBufferRecords) {
                    return flush_tile(tile_idx, release_on_flush_);
                }
                if (total_buffered_bytes_ >= kMaxTotalBufferBytes) {
                    return flush_pressure();
                }
                return {};
            }

            [[nodiscard]] std::expected<std::vector<std::filesystem::path>, std::string> finalize(
                std::vector<TileShardStore::MacroTileBox>& macro_tiles) {
                std::vector<std::filesystem::path> paths;
                paths.reserve(tiles_.size());

                for (std::size_t i = 0u; i < tiles_.size(); ++i) {
                    if (auto r = flush_tile(i, /*release_capacity=*/true); !r) {
                        return std::unexpected(r.error());
                    }
                    auto stream_res = ensure_open_for_update(i, /*seek_end=*/false);
                    if (!stream_res) {
                        return std::unexpected(stream_res.error());
                    }
                    std::ofstream& ofs = **stream_res;
                    ofs.seekp(8, std::ios::beg);
                    const std::uint64_t count = tiles_[i].written_count;
                    ofs.write(reinterpret_cast<const char*>(&count), static_cast<std::streamsize>(sizeof(count)));
                    ofs.flush();
                    const bool ok = !ofs.fail();
                    ofs.close();
                    const bool close_ok = ok && !ofs.fail();
                    tiles_[i].stream.reset();
                    if (open_count_ > 0u) {
                        --open_count_;
                    }
                    if (!close_ok) {
                        return std::unexpected(std::format(
                            "Failed to finalize .gshard header for '{}'",
                            core::path_to_utf8(tiles_[i].path)));
                    }
                    macro_tiles[i].estimated_splats = static_cast<std::size_t>(count);
                    paths.push_back(tiles_[i].path);
                }
                return paths;
            }

        private:
            struct TileState {
                std::filesystem::path path;
                std::vector<DiffuseSplatRecord> buffer;
                std::uint64_t written_count = 0u;
                std::uint64_t last_used_seq = 0u;
                bool file_created = false;
                std::unique_ptr<std::ofstream> stream;
            };

            void close_all_noexcept() noexcept {
                for (auto& t : tiles_) {
                    if (t.stream) {
                        t.stream->close();
                        t.stream.reset();
                    }
                }
                open_count_ = 0u;
            }

            [[nodiscard]] std::expected<void, std::string> evict_lru_handle() {
                std::size_t victim = tiles_.size();
                std::uint64_t oldest_seq = std::numeric_limits<std::uint64_t>::max();
                for (std::size_t i = 0u; i < tiles_.size(); ++i) {
                    if (tiles_[i].stream && tiles_[i].last_used_seq < oldest_seq) {
                        oldest_seq = tiles_[i].last_used_seq;
                        victim = i;
                    }
                }
                if (victim >= tiles_.size()) {
                    return {};
                }
                auto& ofs = *tiles_[victim].stream;
                ofs.flush();
                const bool ok = !ofs.fail();
                ofs.close();
                const bool close_ok = ok && !ofs.fail();
                tiles_[victim].stream.reset();
                if (open_count_ > 0u) {
                    --open_count_;
                }
                if (!close_ok) {
                    return std::unexpected(std::format(
                        "Failed to flush/close .gshard file '{}'",
                        core::path_to_utf8(tiles_[victim].path)));
                }
                return {};
            }

            [[nodiscard]] std::expected<std::ofstream*, std::string> ensure_open_for_update(
                const std::size_t tile_idx,
                const bool seek_end) {
                auto& state = tiles_[tile_idx];
                if (state.stream) {
                    state.last_used_seq = ++use_seq_;
                    return state.stream.get();
                }
                if (open_count_ >= kMaxOpenShardFiles) {
                    if (auto r = evict_lru_handle(); !r) {
                        return std::unexpected(r.error());
                    }
                }
                auto ofs = std::make_unique<std::ofstream>();
                if (!state.file_created) {
                    if (!core::open_file_for_write(
                            state.path,
                            std::ios::binary | std::ios::out | std::ios::trunc,
                            *ofs)) {
                        return std::unexpected(std::format(
                            "Failed to create .gshard file '{}'",
                            core::path_to_utf8(state.path)));
                    }
                    std::array<char, kGshardHeaderBytes> header{};
                    encode_gshard_header(header, 0u);
                    ofs->write(header.data(), static_cast<std::streamsize>(header.size()));
                    if (ofs->fail()) {
                        return std::unexpected(std::format(
                            "Failed to write initial .gshard header to '{}'",
                            core::path_to_utf8(state.path)));
                    }
                    state.file_created = true;
                } else {
                    if (!core::open_file_for_write(
                            state.path,
                            std::ios::binary | std::ios::in | std::ios::out,
                            *ofs)) {
                        return std::unexpected(std::format(
                            "Failed to reopen .gshard file '{}'",
                            core::path_to_utf8(state.path)));
                    }
                    if (seek_end) {
                        ofs->seekp(0, std::ios::end);
                        if (ofs->fail()) {
                            return std::unexpected(std::format(
                                "Failed to seek to end of .gshard file '{}'",
                                core::path_to_utf8(state.path)));
                        }
                    }
                }
                state.stream = std::move(ofs);
                state.last_used_seq = ++use_seq_;
                ++open_count_;
                return state.stream.get();
            }

            [[nodiscard]] std::expected<void, std::string> flush_tile(
                const std::size_t tile_idx,
                const bool release_capacity) {
                auto& state = tiles_[tile_idx];
                if (state.buffer.empty()) {
                    return {};
                }
                auto stream_res = ensure_open_for_update(tile_idx, /*seek_end=*/true);
                if (!stream_res) {
                    return std::unexpected(stream_res.error());
                }
                const std::size_t bytes = state.buffer.size() * sizeof(DiffuseSplatRecord);
                (*stream_res)->write(
                    reinterpret_cast<const char*>(state.buffer.data()),
                    static_cast<std::streamsize>(bytes));
                if ((*stream_res)->fail()) {
                    return std::unexpected(std::format(
                        "Failed to write {} bytes to .gshard file '{}'",
                        bytes,
                        core::path_to_utf8(state.path)));
                }
                state.written_count += static_cast<std::uint64_t>(state.buffer.size());
                total_buffered_bytes_ -= bytes;
                state.buffer.clear();
                if (release_capacity) {
                    std::vector<DiffuseSplatRecord>().swap(state.buffer);
                }
                return {};
            }

            [[nodiscard]] std::expected<void, std::string> flush_pressure() {
                constexpr std::size_t kMinBatchFlushRecords = 1024u;
                for (std::size_t i = 0u; i < tiles_.size(); ++i) {
                    if (tiles_[i].buffer.size() >= kMinBatchFlushRecords) {
                        if (auto r = flush_tile(i, release_on_flush_); !r) {
                            return r;
                        }
                    }
                }
                if (total_buffered_bytes_ >= kMaxTotalBufferBytes / 2u) {
                    for (std::size_t i = 0u; i < tiles_.size(); ++i) {
                        if (!tiles_[i].buffer.empty()) {
                            if (auto r = flush_tile(i, release_on_flush_); !r) {
                                return r;
                            }
                        }
                    }
                }
                return {};
            }

            std::vector<TileState> tiles_;
            std::size_t total_buffered_bytes_ = 0u;
            std::size_t open_count_ = 0u;
            std::uint64_t use_seq_ = 0u;
            bool release_on_flush_ = false;
        };

        // ---- PLY header & binary little-endian streaming parser ----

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

        [[nodiscard]] bool parse_ply_scalar_type(
            const std::string_view token,
            PlyScalarType& out_type,
            std::size_t& out_size) noexcept {
            if (token == "char" || token == "int8") {
                out_type = PlyScalarType::Int8;
                out_size = 1u;
                return true;
            }
            if (token == "uchar" || token == "uint8") {
                out_type = PlyScalarType::UInt8;
                out_size = 1u;
                return true;
            }
            if (token == "short" || token == "int16") {
                out_type = PlyScalarType::Int16;
                out_size = 2u;
                return true;
            }
            if (token == "ushort" || token == "uint16") {
                out_type = PlyScalarType::UInt16;
                out_size = 2u;
                return true;
            }
            if (token == "int" || token == "int32") {
                out_type = PlyScalarType::Int32;
                out_size = 4u;
                return true;
            }
            if (token == "uint" || token == "uint32") {
                out_type = PlyScalarType::UInt32;
                out_size = 4u;
                return true;
            }
            if (token == "float" || token == "float32") {
                out_type = PlyScalarType::Float32;
                out_size = 4u;
                return true;
            }
            if (token == "double" || token == "float64") {
                out_type = PlyScalarType::Float64;
                out_size = 8u;
                return true;
            }
            return false;
        }

        [[nodiscard]] inline float read_ply_scalar_as_float(
            const char* ptr,
            const PlyScalarType type) noexcept {
            switch (type) {
            case PlyScalarType::Float32: {
                float v = 0.0f;
                std::memcpy(&v, ptr, sizeof(v));
                return v;
            }
            case PlyScalarType::Float64: {
                double v = 0.0;
                std::memcpy(&v, ptr, sizeof(v));
                return static_cast<float>(v);
            }
            case PlyScalarType::UInt8: {
                std::uint8_t v = 0u;
                std::memcpy(&v, ptr, sizeof(v));
                return static_cast<float>(v);
            }
            case PlyScalarType::Int8: {
                std::int8_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                return static_cast<float>(v);
            }
            case PlyScalarType::UInt16: {
                std::uint16_t v = 0u;
                std::memcpy(&v, ptr, sizeof(v));
                return static_cast<float>(v);
            }
            case PlyScalarType::Int16: {
                std::int16_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                return static_cast<float>(v);
            }
            case PlyScalarType::UInt32: {
                std::uint32_t v = 0u;
                std::memcpy(&v, ptr, sizeof(v));
                return static_cast<float>(v);
            }
            case PlyScalarType::Int32: {
                std::int32_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                return static_cast<float>(v);
            }
            }
            return 0.0f;
        }

        [[nodiscard]] std::vector<std::string_view> split_ascii_ws(const std::string_view line) {
            std::vector<std::string_view> tokens;
            std::size_t pos = 0u;
            while (pos < line.size()) {
                while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) {
                    ++pos;
                }
                if (pos >= line.size()) {
                    break;
                }
                const std::size_t start = pos;
                while (pos < line.size() && line[pos] != ' ' && line[pos] != '\t') {
                    ++pos;
                }
                tokens.push_back(line.substr(start, pos - start));
            }
            return tokens;
        }

        [[nodiscard]] bool parse_u64_token(const std::string_view token, std::uint64_t& out) noexcept {
            if (token.empty() || token.front() == '-' || token.front() == '+') {
                return false;
            }
            std::uint64_t parsed = 0u;
            const auto* const begin = token.data();
            const auto* const end = begin + token.size();
            const auto [ptr, ec] = std::from_chars(begin, end, parsed);
            if (ec != std::errc{} || ptr != end) {
                return false;
            }
            out = parsed;
            return true;
        }

        struct PlyFieldRef {
            std::size_t offset = std::numeric_limits<std::size_t>::max();
            PlyScalarType type = PlyScalarType::Float32;
            [[nodiscard]] bool present() const noexcept {
                return offset != std::numeric_limits<std::size_t>::max();
            }
        };

        struct BinaryPlyLayout {
            bool requires_fallback = false;
            std::uint64_t vertex_count = 0u;
            std::uint64_t vertex_data_offset = 0u;
            std::size_t vertex_stride = 0u;
            PlyFieldRef x{};
            PlyFieldRef y{};
            PlyFieldRef z{};
            std::array<PlyFieldRef, 3> f_dc{};
            std::array<PlyFieldRef, 3> rgb{};
            std::array<PlyFieldRef, 3> scale{};
            std::array<PlyFieldRef, 4> rot{};
            PlyFieldRef opacity{};
            bool use_rgb_for_dc = false;
            bool fast_all_float32 = false;
        };

        [[nodiscard]] std::expected<BinaryPlyLayout, std::string> parse_binary_ply_layout(
            const std::filesystem::path& ply_path) {
            std::error_code ec;
            if (!core::native_fs::is_regular_file(ply_path, ec)) {
                return std::unexpected(std::format(
                    "PLY file does not exist or is not a regular file: '{}'",
                    core::path_to_utf8(ply_path)));
            }
            const std::uintmax_t file_size_u = core::native_fs::file_size(ply_path, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed to query PLY file size for '{}': {}",
                    core::path_to_utf8(ply_path),
                    ec.message()));
            }

            std::ifstream ifs;
            if (!core::open_file_for_read(ply_path, std::ios::binary, ifs)) {
                return std::unexpected(std::format(
                    "Failed to open PLY file '{}'",
                    core::path_to_utf8(ply_path)));
            }

            const std::size_t read_cap = static_cast<std::size_t>(std::min<std::uint64_t>(
                static_cast<std::uint64_t>(file_size_u),
                static_cast<std::uint64_t>(kMaxPlyHeaderBytes + 1u)));
            std::vector<char> buf(read_cap);
            if (!buf.empty()) {
                ifs.read(buf.data(), static_cast<std::streamsize>(buf.size()));
            }
            const std::size_t bytes_read = static_cast<std::size_t>(ifs.gcount());
            const bool truncated_at_limit = (bytes_read > kMaxPlyHeaderBytes);
            const std::string_view view(buf.data(), std::min(bytes_read, kMaxPlyHeaderBytes));

            BinaryPlyLayout layout;
            bool saw_magic = false;
            bool saw_format = false;
            bool is_binary_le = false;
            bool saw_vertex_element = false;
            bool saw_end_header = false;
            std::size_t header_end_offset = 0u;

            enum class ElemState : std::uint8_t {
                BeforeVertex,
                InVertex,
                AfterVertex,
            };
            ElemState elem_state = ElemState::BeforeVertex;
            std::uint64_t current_pre_count = 0u;
            std::size_t current_pre_stride = 0u;
            bool current_pre_has_list = false;
            std::uint64_t pre_vertex_bytes = 0u;

            auto commit_pre_element = [&]() -> std::expected<void, std::string> {
                if (current_pre_count == 0u) {
                    return {};
                }
                if (current_pre_has_list) {
                    layout.requires_fallback = true;
                    return {};
                }
                std::uint64_t elem_bytes = 0u;
                if (!checked_mul_u64(current_pre_count, static_cast<std::uint64_t>(current_pre_stride), elem_bytes) ||
                    !checked_add_u64(pre_vertex_bytes, elem_bytes, pre_vertex_bytes)) {
                    return std::unexpected(std::format(
                        "PLY header byte offset overflow in '{}'",
                        core::path_to_utf8(ply_path)));
                }
                return {};
            };

            std::size_t pos = 0u;
            while (pos < view.size()) {
                const std::size_t nl = view.find('\n', pos);
                const bool has_nl = (nl != std::string_view::npos);
                if (!has_nl && truncated_at_limit) {
                    break;
                }
                std::string_view line = has_nl ? view.substr(pos, nl - pos) : view.substr(pos);
                const std::size_t next_pos = has_nl ? (nl + 1u) : view.size();
                if (!line.empty() && line.back() == '\r') {
                    line.remove_suffix(1u);
                }

                if (!saw_magic) {
                    if (line != "ply") {
                        return std::unexpected(std::format(
                            "Invalid PLY magic in '{}'",
                            core::path_to_utf8(ply_path)));
                    }
                    saw_magic = true;
                    pos = next_pos;
                    continue;
                }

                if (line == "end_header") {
                    if (elem_state == ElemState::BeforeVertex) {
                        if (auto r = commit_pre_element(); !r) {
                            return std::unexpected(r.error());
                        }
                    }
                    saw_end_header = true;
                    header_end_offset = next_pos;
                    break;
                }

                const auto tokens = split_ascii_ws(line);
                if (tokens.empty() || tokens[0] == "comment" || tokens[0] == "obj_info") {
                    pos = next_pos;
                    continue;
                }

                if (tokens[0] == "format") {
                    if (tokens.size() < 3u || saw_format) {
                        return std::unexpected(std::format(
                            "Malformed PLY format directive in '{}'",
                            core::path_to_utf8(ply_path)));
                    }
                    saw_format = true;
                    if (tokens[1] == "binary_little_endian" && tokens[2] == "1.0") {
                        is_binary_le = true;
                    } else if (tokens[1] == "ascii" || tokens[1] == "binary_big_endian") {
                        is_binary_le = false;
                        layout.requires_fallback = true;
                    } else {
                        return std::unexpected(std::format(
                            "Unsupported PLY format '{} {}' in '{}'",
                            tokens[1],
                            tokens[2],
                            core::path_to_utf8(ply_path)));
                    }
                } else if (tokens[0] == "element") {
                    if (tokens.size() != 3u) {
                        return std::unexpected(std::format(
                            "Malformed PLY element directive in '{}'",
                            core::path_to_utf8(ply_path)));
                    }
                    std::uint64_t count = 0u;
                    if (!parse_u64_token(tokens[2], count)) {
                        return std::unexpected(std::format(
                            "Invalid PLY element count '{}' in '{}'",
                            tokens[2],
                            core::path_to_utf8(ply_path)));
                    }
                    if (elem_state == ElemState::BeforeVertex) {
                        if (auto r = commit_pre_element(); !r) {
                            return std::unexpected(r.error());
                        }
                    }
                    if (tokens[1] == "vertex") {
                        if (saw_vertex_element) {
                            return std::unexpected(std::format(
                                "Duplicate 'element vertex' directive in '{}'",
                                core::path_to_utf8(ply_path)));
                        }
                        saw_vertex_element = true;
                        layout.vertex_count = count;
                        elem_state = ElemState::InVertex;
                    } else if (elem_state == ElemState::BeforeVertex) {
                        current_pre_count = count;
                        current_pre_stride = 0u;
                        current_pre_has_list = false;
                    } else {
                        elem_state = ElemState::AfterVertex;
                    }
                } else if (tokens[0] == "property") {
                    if (elem_state == ElemState::BeforeVertex) {
                        if (tokens.size() >= 2u && tokens[1] == "list") {
                            current_pre_has_list = true;
                        } else if (tokens.size() == 3u) {
                            PlyScalarType st{};
                            std::size_t sz = 0u;
                            if (!parse_ply_scalar_type(tokens[1], st, sz)) {
                                return std::unexpected(std::format(
                                    "Unsupported PLY property type '{}' in '{}'",
                                    tokens[1],
                                    core::path_to_utf8(ply_path)));
                            }
                            current_pre_stride += sz;
                        }
                    } else if (elem_state == ElemState::InVertex) {
                        if (tokens.size() >= 2u && tokens[1] == "list") {
                            layout.requires_fallback = true;
                        } else if (tokens.size() == 3u) {
                            PlyScalarType st{};
                            std::size_t sz = 0u;
                            if (!parse_ply_scalar_type(tokens[1], st, sz)) {
                                return std::unexpected(std::format(
                                    "Unsupported PLY vertex property type '{}' in '{}'",
                                    tokens[1],
                                    core::path_to_utf8(ply_path)));
                            }
                            const std::size_t field_off = layout.vertex_stride;
                            const std::string_view prop = tokens[2];
                            if (prop == "x") {
                                layout.x = {field_off, st};
                            } else if (prop == "y") {
                                layout.y = {field_off, st};
                            } else if (prop == "z") {
                                layout.z = {field_off, st};
                            } else if (prop == "f_dc_0") {
                                layout.f_dc[0] = {field_off, st};
                            } else if (prop == "f_dc_1") {
                                layout.f_dc[1] = {field_off, st};
                            } else if (prop == "f_dc_2") {
                                layout.f_dc[2] = {field_off, st};
                            } else if (prop == "red") {
                                layout.rgb[0] = {field_off, st};
                            } else if (prop == "green") {
                                layout.rgb[1] = {field_off, st};
                            } else if (prop == "blue") {
                                layout.rgb[2] = {field_off, st};
                            } else if (prop == "scale_0") {
                                layout.scale[0] = {field_off, st};
                            } else if (prop == "scale_1") {
                                layout.scale[1] = {field_off, st};
                            } else if (prop == "scale_2") {
                                layout.scale[2] = {field_off, st};
                            } else if (prop == "rot_0") {
                                layout.rot[0] = {field_off, st};
                            } else if (prop == "rot_1") {
                                layout.rot[1] = {field_off, st};
                            } else if (prop == "rot_2") {
                                layout.rot[2] = {field_off, st};
                            } else if (prop == "rot_3") {
                                layout.rot[3] = {field_off, st};
                            } else if (prop == "opacity") {
                                layout.opacity = {field_off, st};
                            }
                            layout.vertex_stride += sz;
                        } else {
                            return std::unexpected(std::format(
                                "Malformed PLY vertex property directive in '{}'",
                                core::path_to_utf8(ply_path)));
                        }
                    }
                }

                pos = next_pos;
            }

            if (!saw_magic || !saw_end_header) {
                return std::unexpected(std::format(
                    "Invalid or truncated PLY header (missing 'ply' or 'end_header' within 1 MiB) in '{}'",
                    core::path_to_utf8(ply_path)));
            }
            if (!saw_format) {
                return std::unexpected(std::format(
                    "PLY header missing 'format' directive in '{}'",
                    core::path_to_utf8(ply_path)));
            }
            if (!saw_vertex_element) {
                return std::unexpected(std::format(
                    "PLY header missing 'element vertex' directive in '{}'",
                    core::path_to_utf8(ply_path)));
            }
            if (!is_binary_le || layout.requires_fallback) {
                layout.requires_fallback = true;
                return layout;
            }
            if (!layout.x.present() || !layout.y.present() || !layout.z.present()) {
                return std::unexpected(std::format(
                    "PLY vertex element is missing required x/y/z properties in '{}'",
                    core::path_to_utf8(ply_path)));
            }
            if (layout.vertex_stride == 0u) {
                return std::unexpected(std::format(
                    "PLY vertex element has zero stride in '{}'",
                    core::path_to_utf8(ply_path)));
            }

            const bool any_dc =
                layout.f_dc[0].present() || layout.f_dc[1].present() || layout.f_dc[2].present();
            const bool any_rgb =
                layout.rgb[0].present() || layout.rgb[1].present() || layout.rgb[2].present();
            layout.use_rgb_for_dc = (!any_dc && any_rgb);

            std::uint64_t vertex_bytes = 0u;
            std::uint64_t data_offset = 0u;
            std::uint64_t min_required_size = 0u;
            if (!checked_add_u64(static_cast<std::uint64_t>(header_end_offset), pre_vertex_bytes, data_offset) ||
                !checked_mul_u64(layout.vertex_count, static_cast<std::uint64_t>(layout.vertex_stride), vertex_bytes) ||
                !checked_add_u64(data_offset, vertex_bytes, min_required_size)) {
                return std::unexpected(std::format(
                    "PLY vertex payload size overflow in '{}'",
                    core::path_to_utf8(ply_path)));
            }
            if (static_cast<std::uint64_t>(file_size_u) < min_required_size) {
                return std::unexpected(std::format(
                    "Truncated binary PLY file '{}': expected at least {} bytes, got {} bytes",
                    core::path_to_utf8(ply_path),
                    min_required_size,
                    static_cast<std::uint64_t>(file_size_u)));
            }
            layout.vertex_data_offset = data_offset;

            const auto is_f32_if_present = [](const PlyFieldRef& f) noexcept {
                return !f.present() || f.type == PlyScalarType::Float32;
            };
            layout.fast_all_float32 =
                !layout.use_rgb_for_dc &&
                is_f32_if_present(layout.x) &&
                is_f32_if_present(layout.y) &&
                is_f32_if_present(layout.z) &&
                is_f32_if_present(layout.f_dc[0]) &&
                is_f32_if_present(layout.f_dc[1]) &&
                is_f32_if_present(layout.f_dc[2]) &&
                is_f32_if_present(layout.scale[0]) &&
                is_f32_if_present(layout.scale[1]) &&
                is_f32_if_present(layout.scale[2]) &&
                is_f32_if_present(layout.rot[0]) &&
                is_f32_if_present(layout.rot[1]) &&
                is_f32_if_present(layout.rot[2]) &&
                is_f32_if_present(layout.rot[3]) &&
                is_f32_if_present(layout.opacity);

            return layout;
        }

        [[nodiscard]] inline float read_f32_unaligned(const char* ptr) noexcept {
            float v = 0.0f;
            std::memcpy(&v, ptr, sizeof(v));
            return v;
        }

        [[nodiscard]] inline DiffuseSplatRecord decode_binary_ply_row(
            const char* row,
            const BinaryPlyLayout& layout) noexcept {
            DiffuseSplatRecord rec{};
            if (layout.fast_all_float32) {
                rec.x = read_f32_unaligned(row + layout.x.offset);
                rec.y = read_f32_unaligned(row + layout.y.offset);
                rec.z = read_f32_unaligned(row + layout.z.offset);
                for (std::size_t c = 0u; c < 3u; ++c) {
                    rec.f_dc[c] = layout.f_dc[c].present()
                                      ? read_f32_unaligned(row + layout.f_dc[c].offset)
                                      : 0.0f;
                    rec.scale[c] = layout.scale[c].present()
                                       ? read_f32_unaligned(row + layout.scale[c].offset)
                                       : kDefaultLogScale;
                }
                const bool has_rot =
                    layout.rot[0].present() && layout.rot[1].present() &&
                    layout.rot[2].present() && layout.rot[3].present();
                if (has_rot) {
                    for (std::size_t c = 0u; c < 4u; ++c) {
                        rec.rot[c] = read_f32_unaligned(row + layout.rot[c].offset);
                    }
                }
                rec.opacity = layout.opacity.present()
                                  ? read_f32_unaligned(row + layout.opacity.offset)
                                  : 0.0f;
                return rec;
            }

            rec.x = read_ply_scalar_as_float(row + layout.x.offset, layout.x.type);
            rec.y = read_ply_scalar_as_float(row + layout.y.offset, layout.y.type);
            rec.z = read_ply_scalar_as_float(row + layout.z.offset, layout.z.type);
            if (layout.use_rgb_for_dc) {
                for (std::size_t c = 0u; c < 3u; ++c) {
                    if (layout.rgb[c].present()) {
                        const float raw =
                            read_ply_scalar_as_float(row + layout.rgb[c].offset, layout.rgb[c].type);
                        const bool is_float =
                            layout.rgb[c].type == PlyScalarType::Float32 ||
                            layout.rgb[c].type == PlyScalarType::Float64;
                        const float norm = is_float ? raw : (raw / 255.0f);
                        rec.f_dc[c] = (norm - 0.5f) / kShC0;
                    } else {
                        rec.f_dc[c] = 0.0f;
                    }
                }
            } else {
                for (std::size_t c = 0u; c < 3u; ++c) {
                    rec.f_dc[c] = layout.f_dc[c].present()
                                      ? read_ply_scalar_as_float(row + layout.f_dc[c].offset, layout.f_dc[c].type)
                                      : 0.0f;
                }
            }
            for (std::size_t c = 0u; c < 3u; ++c) {
                rec.scale[c] = layout.scale[c].present()
                                   ? read_ply_scalar_as_float(row + layout.scale[c].offset, layout.scale[c].type)
                                   : kDefaultLogScale;
            }
            const bool has_rot =
                layout.rot[0].present() && layout.rot[1].present() &&
                layout.rot[2].present() && layout.rot[3].present();
            if (has_rot) {
                for (std::size_t c = 0u; c < 4u; ++c) {
                    rec.rot[c] = read_ply_scalar_as_float(row + layout.rot[c].offset, layout.rot[c].type);
                }
            }
            rec.opacity = layout.opacity.present()
                              ? read_ply_scalar_as_float(row + layout.opacity.offset, layout.opacity.type)
                              : 0.0f;
            return rec;
        }

        template <typename Fn>
        [[nodiscard]] std::expected<void, std::string> stream_binary_ply_rows(
            const std::filesystem::path& ply_path,
            const BinaryPlyLayout& layout,
            const std::uint64_t row_limit,
            const std::stop_token stop,
            Fn&& on_record) {
            std::ifstream ifs;
            if (!core::open_file_for_read(ply_path, std::ios::binary, ifs)) {
                return std::unexpected(std::format(
                    "Failed to open PLY file '{}' for streaming",
                    core::path_to_utf8(ply_path)));
            }
            ifs.seekg(static_cast<std::streamoff>(layout.vertex_data_offset), std::ios::beg);
            if (ifs.fail()) {
                return std::unexpected(std::format(
                    "Failed to seek to PLY vertex payload in '{}'",
                    core::path_to_utf8(ply_path)));
            }

            const std::uint64_t rows_to_read = std::min(layout.vertex_count, row_limit);
            if (rows_to_read == 0u) {
                return {};
            }

            const std::size_t rows_per_chunk = std::max<std::size_t>(
                1u,
                kStreamChunkBytes / std::max<std::size_t>(layout.vertex_stride, 1u));
            const std::size_t alloc_rows = static_cast<std::size_t>(
                std::min<std::uint64_t>(rows_to_read, static_cast<std::uint64_t>(rows_per_chunk)));
            std::vector<char> chunk_buf(alloc_rows * layout.vertex_stride);

            std::uint64_t remaining = rows_to_read;
            while (remaining > 0u) {
                if (stop.stop_requested()) {
                    return std::unexpected("TileShardStore operation cancelled");
                }
                const std::size_t batch = static_cast<std::size_t>(
                    std::min<std::uint64_t>(remaining, static_cast<std::uint64_t>(alloc_rows)));
                const std::size_t bytes = batch * layout.vertex_stride;
                ifs.read(chunk_buf.data(), static_cast<std::streamsize>(bytes));
                if (ifs.fail() || static_cast<std::size_t>(ifs.gcount()) != bytes) {
                    return std::unexpected(std::format(
                        "Unexpected EOF while streaming PLY file '{}'",
                        core::path_to_utf8(ply_path)));
                }
                for (std::size_t i = 0u; i < batch; ++i) {
                    const DiffuseSplatRecord rec =
                        decode_binary_ply_row(chunk_buf.data() + i * layout.vertex_stride, layout);
                    if (auto r = on_record(rec); !r) {
                        return r;
                    }
                }
                remaining -= static_cast<std::uint64_t>(batch);
            }
            return {};
        }

        // ---- Chunked SplatData reader (bounded host memory) ----

        template <typename Fn>
        [[nodiscard]] std::expected<void, std::string> stream_splat_data_rows(
            const core::SplatData& splats,
            const std::size_t row_limit,
            const std::stop_token stop,
            Fn&& on_record) {
            const std::size_t total_n = static_cast<std::size_t>(splats.size());
            if (total_n == 0u) {
                return {};
            }
            if (!splats.means_raw().is_valid() || !splats.sh0_raw().is_valid() ||
                !splats.scaling_raw().is_valid() || !splats.rotation_raw().is_valid() ||
                !splats.opacity_raw().is_valid()) {
                return std::unexpected("SplatData is missing required parameter tensors");
            }

            const auto& means_t = splats.means_raw();
            const auto& sh0_t = splats.sh0_raw();
            const auto& scale_t = splats.scaling_raw();
            const auto& rot_t = splats.rotation_raw();
            const auto& opac_t = splats.opacity_raw();

            if (means_t.ndim() != 2u || means_t.shape()[0] < total_n || means_t.shape()[1] != 3u) {
                return std::unexpected("SplatData means tensor has invalid shape");
            }
            const bool sh0_valid_3d =
                (sh0_t.ndim() == 3u && sh0_t.shape()[0] >= total_n && sh0_t.shape()[1] == 1u && sh0_t.shape()[2] == 3u);
            const bool sh0_valid_2d =
                (sh0_t.ndim() == 2u && sh0_t.shape()[0] >= total_n && sh0_t.shape()[1] == 3u);
            if (!sh0_valid_3d && !sh0_valid_2d) {
                return std::unexpected("SplatData sh0 tensor has invalid shape");
            }
            if (scale_t.ndim() != 2u || scale_t.shape()[0] < total_n || scale_t.shape()[1] != 3u) {
                return std::unexpected("SplatData scaling tensor has invalid shape");
            }
            if (rot_t.ndim() != 2u || rot_t.shape()[0] < total_n || rot_t.shape()[1] != 4u) {
                return std::unexpected("SplatData rotation tensor has invalid shape");
            }
            const bool opac_valid_2d =
                (opac_t.ndim() == 2u && opac_t.shape()[0] >= total_n && opac_t.shape()[1] == 1u);
            const bool opac_valid_1d =
                (opac_t.ndim() == 1u && opac_t.shape()[0] >= total_n);
            if (!opac_valid_2d && !opac_valid_1d) {
                return std::unexpected("SplatData opacity tensor has invalid shape");
            }

            const bool has_deleted =
                splats.has_deleted_mask() && splats.deleted().is_valid() && splats.deleted().numel() >= total_n;

            const auto slice_to_cpu_f32 = [](const core::Tensor& t, const std::size_t row_begin, const std::size_t row_end) {
                core::Tensor chunk = t.slice(0u, row_begin, row_end);
                if (chunk.dtype() != core::DataType::Float32) {
                    chunk = chunk.to(core::DataType::Float32);
                }
                if (chunk.device() != core::Device::CPU) {
                    chunk = chunk.cpu();
                }
                return chunk.contiguous();
            };

            const std::size_t rows_to_read = std::min(total_n, row_limit);
            for (std::size_t start = 0u; start < rows_to_read; start += kSplatDataChunkRows) {
                if (stop.stop_requested()) {
                    return std::unexpected("TileShardStore operation cancelled");
                }
                const std::size_t end = std::min(start + kSplatDataChunkRows, rows_to_read);
                const std::size_t count = end - start;

                const core::Tensor c_means = slice_to_cpu_f32(means_t, start, end);
                const core::Tensor c_sh0 = slice_to_cpu_f32(sh0_t, start, end);
                const core::Tensor c_scale = slice_to_cpu_f32(scale_t, start, end);
                const core::Tensor c_rot = slice_to_cpu_f32(rot_t, start, end);
                const core::Tensor c_opac = slice_to_cpu_f32(opac_t, start, end);

                core::Tensor c_del;
                const bool* del_ptr = nullptr;
                if (has_deleted) {
                    c_del = splats.deleted().slice(0u, start, end);
                    if (c_del.dtype() != core::DataType::Bool) {
                        c_del = c_del.to(core::DataType::Bool);
                    }
                    if (c_del.device() != core::Device::CPU) {
                        c_del = c_del.cpu();
                    }
                    c_del = c_del.contiguous();
                    del_ptr = c_del.ptr<bool>();
                }

                const float* p_means = c_means.ptr<float>();
                const float* p_sh0 = c_sh0.ptr<float>();
                const float* p_scale = c_scale.ptr<float>();
                const float* p_rot = c_rot.ptr<float>();
                const float* p_opac = c_opac.ptr<float>();

                for (std::size_t i = 0u; i < count; ++i) {
                    if (del_ptr != nullptr && del_ptr[i]) {
                        continue;
                    }
                    DiffuseSplatRecord rec{};
                    rec.x = p_means[i * 3u + 0u];
                    rec.y = p_means[i * 3u + 1u];
                    rec.z = p_means[i * 3u + 2u];
                    rec.f_dc[0] = p_sh0[i * 3u + 0u];
                    rec.f_dc[1] = p_sh0[i * 3u + 1u];
                    rec.f_dc[2] = p_sh0[i * 3u + 2u];
                    rec.scale[0] = p_scale[i * 3u + 0u];
                    rec.scale[1] = p_scale[i * 3u + 1u];
                    rec.scale[2] = p_scale[i * 3u + 2u];
                    rec.rot[0] = p_rot[i * 4u + 0u];
                    rec.rot[1] = p_rot[i * 4u + 1u];
                    rec.rot[2] = p_rot[i * 4u + 2u];
                    rec.rot[3] = p_rot[i * 4u + 3u];
                    rec.opacity = p_opac[i];
                    if (auto r = on_record(rec); !r) {
                        return r;
                    }
                }
            }
            return {};
        }

        // ---- Unified streaming reader for manifest shards (.gshard, binary .ply, io::Loader fallback) ----

        template <typename Fn>
        [[nodiscard]] std::expected<void, std::string> stream_gshard_rows(
            const std::filesystem::path& path,
            const std::optional<std::size_t> exact_prefix_count,
            const std::stop_token stop,
            Fn&& on_record) {
            std::error_code ec;
            if (!core::native_fs::is_regular_file(path, ec)) {
                return std::unexpected(std::format(
                    ".gshard file does not exist: '{}'",
                    core::path_to_utf8(path)));
            }
            const std::uintmax_t file_size_u = core::native_fs::file_size(path, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed to query .gshard file size '{}': {}",
                    core::path_to_utf8(path),
                    ec.message()));
            }
            if (file_size_u < kGshardHeaderBytes) {
                return std::unexpected(std::format(
                    "Truncated .gshard header in '{}' ({} bytes)",
                    core::path_to_utf8(path),
                    static_cast<std::uint64_t>(file_size_u)));
            }

            std::ifstream ifs;
            if (!core::open_file_for_read(path, std::ios::binary, ifs)) {
                return std::unexpected(std::format(
                    "Failed to open .gshard file '{}'",
                    core::path_to_utf8(path)));
            }

            std::array<char, kGshardHeaderBytes> header{};
            ifs.read(header.data(), static_cast<std::streamsize>(header.size()));
            if (ifs.fail() || static_cast<std::size_t>(ifs.gcount()) != header.size()) {
                return std::unexpected(std::format(
                    "Failed to read .gshard header from '{}'",
                    core::path_to_utf8(path)));
            }
            if (std::memcmp(header.data(), kGshardMagic.data(), kGshardMagic.size()) != 0) {
                return std::unexpected(std::format(
                    "Invalid .gshard magic in '{}'",
                    core::path_to_utf8(path)));
            }

            std::uint64_t count = 0u;
            std::memcpy(&count, header.data() + 8u, sizeof(count));

            std::uint64_t payload_bytes = 0u;
            std::uint64_t expected_size = 0u;
            if (!checked_mul_u64(count, static_cast<std::uint64_t>(sizeof(DiffuseSplatRecord)), payload_bytes) ||
                !checked_add_u64(static_cast<std::uint64_t>(kGshardHeaderBytes), payload_bytes, expected_size)) {
                return std::unexpected(std::format(
                    "Overflow in .gshard record count in '{}'",
                    core::path_to_utf8(path)));
            }
            if (static_cast<std::uint64_t>(file_size_u) != expected_size) {
                return std::unexpected(std::format(
                    "Corrupt .gshard file '{}': expected {} bytes for {} records, found {} bytes",
                    core::path_to_utf8(path),
                    expected_size,
                    count,
                    static_cast<std::uint64_t>(file_size_u)));
            }

            std::uint64_t rows_to_read = count;
            if (exact_prefix_count.has_value()) {
                if (static_cast<std::uint64_t>(*exact_prefix_count) > count) {
                    return std::unexpected(std::format(
                        "Manifest core_splats ({}) exceeds .gshard record count ({}) in '{}'",
                        *exact_prefix_count,
                        count,
                        core::path_to_utf8(path)));
                }
                rows_to_read = static_cast<std::uint64_t>(*exact_prefix_count);
            }
            if (rows_to_read == 0u) {
                return {};
            }

            constexpr std::size_t kChunkRecords = kStreamChunkBytes / sizeof(DiffuseSplatRecord);
            const std::size_t alloc_records = static_cast<std::size_t>(
                std::min<std::uint64_t>(rows_to_read, static_cast<std::uint64_t>(kChunkRecords)));
            std::vector<DiffuseSplatRecord> chunk(alloc_records);

            std::uint64_t remaining = rows_to_read;
            while (remaining > 0u) {
                if (stop.stop_requested()) {
                    return std::unexpected("TileShardStore operation cancelled");
                }
                const std::size_t batch = static_cast<std::size_t>(
                    std::min<std::uint64_t>(remaining, static_cast<std::uint64_t>(alloc_records)));
                const std::size_t bytes = batch * sizeof(DiffuseSplatRecord);
                ifs.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(bytes));
                if (ifs.fail() || static_cast<std::size_t>(ifs.gcount()) != bytes) {
                    return std::unexpected(std::format(
                        "Unexpected EOF while reading .gshard file '{}'",
                        core::path_to_utf8(path)));
                }
                for (std::size_t i = 0u; i < batch; ++i) {
                    if (auto r = on_record(chunk[i]); !r) {
                        return r;
                    }
                }
                remaining -= static_cast<std::uint64_t>(batch);
            }
            return {};
        }

        template <typename Fn>
        [[nodiscard]] std::expected<void, std::string> stream_manifest_shard_file(
            const std::filesystem::path& path,
            const std::optional<std::size_t> exact_prefix_count,
            const std::stop_token stop,
            Fn&& on_record) {
            if (stop.stop_requested()) {
                return std::unexpected("TileShardStore operation cancelled");
            }
            std::ifstream sniff;
            if (!core::open_file_for_read(path, std::ios::binary, sniff)) {
                return std::unexpected(std::format(
                    "Failed to open manifest shard '{}'",
                    core::path_to_utf8(path)));
            }
            std::array<char, 8> magic{};
            sniff.read(magic.data(), static_cast<std::streamsize>(magic.size()));
            const std::size_t got = static_cast<std::size_t>(sniff.gcount());
            sniff.close();

            if (got == kGshardMagic.size() &&
                std::memcmp(magic.data(), kGshardMagic.data(), kGshardMagic.size()) == 0) {
                return stream_gshard_rows(path, exact_prefix_count, stop, std::forward<Fn>(on_record));
            }

            const bool looks_like_ply =
                got >= 4u &&
                magic[0] == 'p' && magic[1] == 'l' && magic[2] == 'y' &&
                (magic[3] == '\n' || (magic[3] == '\r' && got >= 5u && magic[4] == '\n'));
            if (looks_like_ply) {
                auto layout_res = parse_binary_ply_layout(path);
                if (!layout_res) {
                    return std::unexpected(layout_res.error());
                }
                if (!layout_res->requires_fallback) {
                    if (exact_prefix_count.has_value() &&
                        static_cast<std::uint64_t>(*exact_prefix_count) > layout_res->vertex_count) {
                        return std::unexpected(std::format(
                            "Manifest core_splats ({}) exceeds PLY vertex count ({}) in '{}'",
                            *exact_prefix_count,
                            layout_res->vertex_count,
                            core::path_to_utf8(path)));
                    }
                    const std::uint64_t limit = exact_prefix_count.has_value()
                                                    ? static_cast<std::uint64_t>(*exact_prefix_count)
                                                    : layout_res->vertex_count;
                    return stream_binary_ply_rows(path, *layout_res, limit, stop, std::forward<Fn>(on_record));
                }
            }

            // Fallback via io::Loader for .sog, ASCII PLY, big-endian PLY, or list-property PLY.
            auto loader = io::Loader::create();
            io::LoadOptions opts;
            opts.full_detail = true;
            if (stop.stop_possible()) {
                opts.cancel_requested = [stop]() { return stop.stop_requested(); };
            }
            auto loaded = loader->load(path, opts);
            if (!loaded) {
                return std::unexpected(std::format(
                    "Failed to load manifest shard '{}': {}",
                    core::path_to_utf8(path),
                    loaded.error().format()));
            }
            auto* splat_ptr = std::get_if<std::shared_ptr<core::SplatData>>(&loaded->data);
            if (!splat_ptr || !*splat_ptr) {
                return std::unexpected(std::format(
                    "Manifest shard '{}' does not contain Gaussian splat data",
                    core::path_to_utf8(path)));
            }
            const std::size_t row_limit = exact_prefix_count.value_or(std::numeric_limits<std::size_t>::max());
            return stream_splat_data_rows(**splat_ptr, row_limit, stop, std::forward<Fn>(on_record));
        }

        // ---- Strict JSON parsing helpers for tiles_manifest.json ----

        [[nodiscard]] std::expected<double, std::string> parse_finite_double(
            const nlohmann::json& value,
            const std::string_view field_name) {
            if (value.is_boolean() || !value.is_number()) {
                return std::unexpected(std::format("Manifest field '{}' must be a finite number", field_name));
            }
            const double v = value.get<double>();
            if (!std::isfinite(v)) {
                return std::unexpected(std::format("Manifest field '{}' must be finite", field_name));
            }
            return v;
        }

        [[nodiscard]] std::expected<glm::dvec3, std::string> parse_dvec3_field(
            const nlohmann::json& obj,
            const std::string_view field_name) {
            const std::string key(field_name);
            if (!obj.contains(key)) {
                return std::unexpected(std::format("Manifest missing required '{}' bounds array", field_name));
            }
            const auto& arr = obj.at(key);
            if (!arr.is_array() || arr.size() != 3u) {
                return std::unexpected(std::format("Manifest field '{}' must be a 3-element array", field_name));
            }
            glm::dvec3 out{0.0};
            for (std::size_t i = 0u; i < 3u; ++i) {
                auto v = parse_finite_double(arr[i], field_name);
                if (!v) {
                    return std::unexpected(v.error());
                }
                out[static_cast<glm::length_t>(i)] = *v;
            }
            return out;
        }

        [[nodiscard]] std::expected<std::size_t, std::string> parse_nonneg_size(
            const nlohmann::json& value,
            const std::string_view field_name) {
            if (value.is_boolean()) {
                return std::unexpected(std::format("Manifest field '{}' must be a non-negative integer", field_name));
            }
            if (value.is_number_unsigned()) {
                const auto u = value.get<std::uint64_t>();
                if (u > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
                    return std::unexpected(std::format("Manifest field '{}' overflows size_t", field_name));
                }
                return static_cast<std::size_t>(u);
            }
            if (value.is_number_integer()) {
                const auto s = value.get<std::int64_t>();
                if (s < 0) {
                    return std::unexpected(std::format("Manifest field '{}' must not be negative", field_name));
                }
                return static_cast<std::size_t>(s);
            }
            return std::unexpected(std::format("Manifest field '{}' must be a non-negative integer", field_name));
        }

        [[nodiscard]] std::expected<std::int32_t, std::string> parse_i32_value(
            const nlohmann::json& value,
            const std::string_view field_name) {
            if (value.is_boolean()) {
                return std::unexpected(std::format("Manifest field '{}' must be a 32-bit integer", field_name));
            }
            if (value.is_number_unsigned()) {
                const auto u = value.get<std::uint64_t>();
                if (u > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
                    return std::unexpected(std::format("Manifest field '{}' overflows int32", field_name));
                }
                return static_cast<std::int32_t>(u);
            }
            if (value.is_number_integer()) {
                const auto s = value.get<std::int64_t>();
                if (s < std::numeric_limits<std::int32_t>::min() ||
                    s > std::numeric_limits<std::int32_t>::max()) {
                    return std::unexpected(std::format("Manifest field '{}' overflows int32", field_name));
                }
                return static_cast<std::int32_t>(s);
            }
            return std::unexpected(std::format("Manifest field '{}' must be a 32-bit integer", field_name));
        }

        [[nodiscard]] bool is_ordered_bounds(const glm::dvec3& bmin, const glm::dvec3& bmax) noexcept {
            return is_finite_dvec3(bmin) && is_finite_dvec3(bmax) &&
                   bmin.x <= bmax.x && bmin.y <= bmax.y && bmin.z <= bmax.z;
        }

        [[nodiscard]] std::vector<TileShardStore::MacroTileBox> build_sorted_macro_tiles_from_counts(
            const std::unordered_map<TileKey, std::size_t, TileKeyHash>& core_counts,
            const double macro_tile_size_m,
            const double halo_m) {
            std::vector<TileShardStore::MacroTileBox> boxes;
            boxes.reserve(core_counts.size());
            for (const auto& [key, count] : core_counts) {
                TileShardStore::MacroTileBox box;
                box.mx = key.mx;
                box.my = key.my;
                box.id = format_macro_id(key.mx, key.my);
                box.core_min = glm::dvec2(
                    static_cast<double>(key.mx) * macro_tile_size_m,
                    static_cast<double>(key.my) * macro_tile_size_m);
                box.core_max = glm::dvec2(
                    static_cast<double>(static_cast<std::int64_t>(key.mx) + 1) * macro_tile_size_m,
                    static_cast<double>(static_cast<std::int64_t>(key.my) + 1) * macro_tile_size_m);
                box.halo_m = halo_m;
                box.core_splats = count;
                box.estimated_splats = count;
                boxes.push_back(std::move(box));
            }
            std::sort(
                boxes.begin(),
                boxes.end(),
                [](const TileShardStore::MacroTileBox& a, const TileShardStore::MacroTileBox& b) {
                    if (a.mx != b.mx) {
                        return a.mx < b.mx;
                    }
                    return a.my < b.my;
                });
            return boxes;
        }

        [[nodiscard]] std::expected<core::SplatData, std::string> upload_records_to_splat_data(
            std::vector<DiffuseSplatRecord>& records,
            const float scene_scale,
            const std::string_view tile_id) {
            try {
                const std::size_t n = records.size();
                if (n == 0u) {
                    return core::SplatData(
                        0,
                        core::Tensor::empty({0u, 3u}, core::Device::CUDA, core::DataType::Float32),
                        core::Tensor::empty({0u, 1u, 3u}, core::Device::CUDA, core::DataType::Float32),
                        core::Tensor::empty({0u, 0u, 3u}, core::Device::CUDA, core::DataType::Float32),
                        core::Tensor::empty({0u, 3u}, core::Device::CUDA, core::DataType::Float32),
                        core::Tensor::empty({0u, 4u}, core::Device::CUDA, core::DataType::Float32),
                        core::Tensor::empty({0u, 1u}, core::Device::CUDA, core::DataType::Float32),
                        scene_scale);
                }

                std::vector<float> h_means(n * 3u);
                std::vector<float> h_sh0(n * 3u);
                std::vector<float> h_scales(n * 3u);
                std::vector<float> h_rots(n * 4u);
                std::vector<float> h_opacities(n);

                for (std::size_t i = 0u; i < n; ++i) {
                    const DiffuseSplatRecord& r = records[i];
                    h_means[i * 3u + 0u] = r.x;
                    h_means[i * 3u + 1u] = r.y;
                    h_means[i * 3u + 2u] = r.z;
                    h_sh0[i * 3u + 0u] = r.f_dc[0];
                    h_sh0[i * 3u + 1u] = r.f_dc[1];
                    h_sh0[i * 3u + 2u] = r.f_dc[2];
                    h_scales[i * 3u + 0u] = r.scale[0];
                    h_scales[i * 3u + 1u] = r.scale[1];
                    h_scales[i * 3u + 2u] = r.scale[2];
                    h_rots[i * 4u + 0u] = r.rot[0];
                    h_rots[i * 4u + 1u] = r.rot[1];
                    h_rots[i * 4u + 2u] = r.rot[2];
                    h_rots[i * 4u + 3u] = r.rot[3];
                    h_opacities[i] = r.opacity;
                }
                // Release interleaved record vector before GPU staging uploads to minimize peak RAM.
                std::vector<DiffuseSplatRecord>().swap(records);

                core::Tensor d_means = core::Tensor::from_vector(h_means, {n, 3u}, core::Device::CUDA);
                std::vector<float>().swap(h_means);
                core::Tensor d_sh0 = core::Tensor::from_vector(h_sh0, {n, 1u, 3u}, core::Device::CUDA);
                std::vector<float>().swap(h_sh0);
                core::Tensor d_scales = core::Tensor::from_vector(h_scales, {n, 3u}, core::Device::CUDA);
                std::vector<float>().swap(h_scales);
                core::Tensor d_rots = core::Tensor::from_vector(h_rots, {n, 4u}, core::Device::CUDA);
                std::vector<float>().swap(h_rots);
                core::Tensor d_opacities = core::Tensor::from_vector(h_opacities, {n, 1u}, core::Device::CUDA);
                std::vector<float>().swap(h_opacities);

                return core::SplatData(
                    0,
                    std::move(d_means),
                    std::move(d_sh0),
                    core::Tensor::empty({n, 0u, 3u}, core::Device::CUDA, core::DataType::Float32),
                    std::move(d_scales),
                    std::move(d_rots),
                    std::move(d_opacities),
                    scene_scale);
            } catch (const std::exception& e) {
                return std::unexpected(std::format(
                    "Failed to upload macro-tile '{}' splats to GPU: {}",
                    tile_id,
                    e.what()));
            }
        }

    } // namespace

    // ---- Free functions ----

    std::expected<std::size_t, std::string> probe_ply_vertex_count(
        const std::filesystem::path& ply_path) {
        std::error_code ec;
        if (ply_path.empty() || !core::native_fs::is_regular_file(ply_path, ec)) {
            return std::unexpected(std::format(
                "PLY file does not exist or is not a regular file: '{}'",
                core::path_to_utf8(ply_path)));
        }

        std::ifstream ifs;
        if (!core::open_file_for_read(ply_path, std::ios::binary, ifs)) {
            return std::unexpected(std::format(
                "Failed to open PLY file '{}'",
                core::path_to_utf8(ply_path)));
        }

        std::vector<char> buffer(kMaxPlyHeaderBytes + 1u);
        ifs.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const std::size_t bytes_read = static_cast<std::size_t>(ifs.gcount());
        if (bytes_read == 0u) {
            return std::unexpected(std::format(
                "PLY file '{}' is empty",
                core::path_to_utf8(ply_path)));
        }
        const bool truncated_at_limit = (bytes_read > kMaxPlyHeaderBytes);
        const std::string_view contents(buffer.data(), std::min(bytes_read, kMaxPlyHeaderBytes));

        bool saw_magic = false;
        bool saw_vertex = false;
        bool saw_end_header = false;
        std::uint64_t vertex_count = 0u;

        std::size_t offset = 0u;
        while (offset < contents.size()) {
            const std::size_t nl = contents.find('\n', offset);
            const bool has_nl = (nl != std::string_view::npos);
            if (!has_nl && truncated_at_limit) {
                break;
            }
            std::string_view line = has_nl ? contents.substr(offset, nl - offset) : contents.substr(offset);
            offset = has_nl ? (nl + 1u) : contents.size();
            if (!line.empty() && line.back() == '\r') {
                line.remove_suffix(1u);
            }

            if (!saw_magic) {
                if (line != "ply") {
                    return std::unexpected(std::format(
                        "Invalid PLY magic in '{}'",
                        core::path_to_utf8(ply_path)));
                }
                saw_magic = true;
                continue;
            }
            if (line == "end_header") {
                saw_end_header = true;
                break;
            }
            const auto tokens = split_ascii_ws(line);
            if (tokens.size() >= 2u && tokens[0] == "element" && tokens[1] == "vertex") {
                if (tokens.size() != 3u) {
                    return std::unexpected(std::format(
                        "Malformed 'element vertex' line in '{}'",
                        core::path_to_utf8(ply_path)));
                }
                if (saw_vertex) {
                    return std::unexpected(std::format(
                        "Duplicate 'element vertex' directive in '{}'",
                        core::path_to_utf8(ply_path)));
                }
                if (!parse_u64_token(tokens[2], vertex_count)) {
                    return std::unexpected(std::format(
                        "Invalid 'element vertex' count '{}' in '{}'",
                        tokens[2],
                        core::path_to_utf8(ply_path)));
                }
                saw_vertex = true;
            }
        }

        if (!saw_magic || !saw_end_header) {
            return std::unexpected(std::format(
                "Invalid PLY header (missing 'ply' or 'end_header' within 1 MiB) in '{}'",
                core::path_to_utf8(ply_path)));
        }
        if (!saw_vertex) {
            return std::unexpected(std::format(
                "PLY header missing 'element vertex' in '{}'",
                core::path_to_utf8(ply_path)));
        }
        if (vertex_count > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
            return std::unexpected(std::format(
                "PLY vertex count overflows size_t in '{}'",
                core::path_to_utf8(ply_path)));
        }
        return static_cast<std::size_t>(vertex_count);
    }

    std::optional<std::filesystem::path> resolve_tile_manifest_path(
        const std::filesystem::path& path) {
        if (path.empty()) {
            return std::nullopt;
        }
        std::error_code ec;
        if (core::native_fs::is_regular_file(path, ec) && !ec) {
            const std::string lower_name = to_ascii_lower(core::path_to_utf8(path.filename()));
            if (lower_name == "tiles_manifest.json") {
                return path;
            }
            return std::nullopt;
        }
        ec.clear();
        if (core::native_fs::is_directory(path, ec) && !ec) {
            const std::filesystem::path candidate = path / "tiles_manifest.json";
            ec.clear();
            if (core::native_fs::is_regular_file(candidate, ec) && !ec) {
                return candidate;
            }
        }
        return std::nullopt;
    }

    std::expected<TileShardManifest, std::string> read_tile_shard_manifest(
        const std::filesystem::path& manifest_path) {
        std::error_code ec;
        if (manifest_path.empty() || !core::native_fs::is_regular_file(manifest_path, ec)) {
            return std::unexpected(std::format(
                "Tile shard manifest does not exist: '{}'",
                core::path_to_utf8(manifest_path)));
        }

        std::ifstream ifs;
        if (!core::open_file_for_read(manifest_path, std::ios::binary, ifs)) {
            return std::unexpected(std::format(
                "Failed to open tile shard manifest '{}'",
                core::path_to_utf8(manifest_path)));
        }

        nlohmann::json root;
        try {
            root = nlohmann::json::parse(ifs);
        } catch (const nlohmann::json::exception& e) {
            return std::unexpected(std::format(
                "Failed to parse tile shard manifest '{}': {}",
                core::path_to_utf8(manifest_path),
                e.what()));
        }

        if (!root.is_object()) {
            return std::unexpected(std::format(
                "Tile shard manifest '{}' root must be a JSON object",
                core::path_to_utf8(manifest_path)));
        }

        if (!root.contains("version")) {
            return std::unexpected("Tile shard manifest missing required 'version' field");
        }
        const auto version_res = parse_i32_value(root.at("version"), "version");
        if (!version_res) {
            return std::unexpected(version_res.error());
        }
        if (*version_res != 1) {
            return std::unexpected(std::format(
                "Unsupported tile shard manifest version {} (expected 1)",
                *version_res));
        }

        TileShardManifest out;
        out.version = *version_res;
        out.base_dir = manifest_path.parent_path();

        if (root.contains("macro_tile_size_m")) {
            auto v = parse_finite_double(root.at("macro_tile_size_m"), "macro_tile_size_m");
            if (!v || *v < 0.0) {
                return std::unexpected("Manifest 'macro_tile_size_m' must be finite and >= 0");
            }
            out.macro_tile_size_m = *v;
        }
        if (root.contains("halo_m")) {
            auto v = parse_finite_double(root.at("halo_m"), "halo_m");
            if (!v || *v < 0.0) {
                return std::unexpected("Manifest 'halo_m' must be finite and >= 0");
            }
            out.halo_m = *v;
        }
        if (root.contains("scene_scale")) {
            auto v = parse_finite_double(root.at("scene_scale"), "scene_scale");
            if (!v || !(*v > 0.0)) {
                return std::unexpected("Manifest 'scene_scale' must be finite and > 0");
            }
            out.scene_scale = static_cast<float>(*v);
        }
        const bool has_total_core = root.contains("total_core_splats");
        if (has_total_core) {
            auto v = parse_nonneg_size(root.at("total_core_splats"), "total_core_splats");
            if (!v) {
                return std::unexpected(v.error());
            }
            out.total_core_splats = *v;
        }

        const bool has_world_min = root.contains("world_min");
        const bool has_world_max = root.contains("world_max");
        if (has_world_min != has_world_max) {
            return std::unexpected("Manifest must provide both 'world_min' and 'world_max' together");
        }
        if (has_world_min) {
            auto wmin = parse_dvec3_field(root, "world_min");
            if (!wmin) {
                return std::unexpected(wmin.error());
            }
            auto wmax = parse_dvec3_field(root, "world_max");
            if (!wmax) {
                return std::unexpected(wmax.error());
            }
            if (!is_ordered_bounds(*wmin, *wmax)) {
                return std::unexpected("Manifest 'world_min' must be <= 'world_max' on all axes");
            }
            out.world_min = *wmin;
            out.world_max = *wmax;
        }

        if (!root.contains("tiles") || !root.at("tiles").is_array()) {
            return std::unexpected("Tile shard manifest missing required 'tiles' array");
        }
        const auto& tiles_json = root.at("tiles");
        if (tiles_json.empty()) {
            return std::unexpected("Tile shard manifest 'tiles' array must not be empty");
        }

        out.tiles.reserve(tiles_json.size());
        glm::dvec3 derived_min(std::numeric_limits<double>::infinity());
        glm::dvec3 derived_max(-std::numeric_limits<double>::infinity());
        std::size_t sum_core_splats = 0u;

        for (std::size_t i = 0u; i < tiles_json.size(); ++i) {
            const auto& tj = tiles_json[i];
            if (!tj.is_object()) {
                return std::unexpected(std::format("Manifest tiles[{}] must be a JSON object", i));
            }
            if (!tj.contains("id") || !tj.at("id").is_string() || tj.at("id").get_ref<const std::string&>().empty()) {
                return std::unexpected(std::format("Manifest tiles[{}] missing non-empty string 'id'", i));
            }

            TileShardEntry entry;
            entry.id = tj.at("id").get<std::string>();

            if (tj.contains("gx")) {
                auto v = parse_i32_value(tj.at("gx"), "tiles[].gx");
                if (!v) {
                    return std::unexpected(v.error());
                }
                entry.gx = *v;
            }
            if (tj.contains("gy")) {
                auto v = parse_i32_value(tj.at("gy"), "tiles[].gy");
                if (!v) {
                    return std::unexpected(v.error());
                }
                entry.gy = *v;
            }

            auto cmin = parse_dvec3_field(tj, "core_min");
            if (!cmin) {
                return std::unexpected(std::format("Manifest tiles[{}]: {}", i, cmin.error()));
            }
            auto cmax = parse_dvec3_field(tj, "core_max");
            if (!cmax) {
                return std::unexpected(std::format("Manifest tiles[{}]: {}", i, cmax.error()));
            }
            if (!is_ordered_bounds(*cmin, *cmax)) {
                return std::unexpected(std::format(
                    "Manifest tiles[{}] '{}' has invalid bounds (core_min > core_max)",
                    i,
                    entry.id));
            }
            entry.core_min = *cmin;
            entry.core_max = *cmax;
            derived_min = glm::min(derived_min, entry.core_min);
            derived_max = glm::max(derived_max, entry.core_max);

            if (tj.contains("halo_m")) {
                auto v = parse_finite_double(tj.at("halo_m"), "tiles[].halo_m");
                if (!v || *v < 0.0) {
                    return std::unexpected(std::format(
                        "Manifest tiles[{}] '{}' 'halo_m' must be finite and >= 0",
                        i,
                        entry.id));
                }
                entry.halo_m = *v;
            } else {
                entry.halo_m = out.halo_m;
            }

            if (tj.contains("total_splats")) {
                auto v = parse_nonneg_size(tj.at("total_splats"), "tiles[].total_splats");
                if (!v) {
                    return std::unexpected(v.error());
                }
                entry.total_splats = *v;
            }
            if (tj.contains("core_splats")) {
                auto v = parse_nonneg_size(tj.at("core_splats"), "tiles[].core_splats");
                if (!v) {
                    return std::unexpected(v.error());
                }
                entry.core_splats = *v;
            }
            if (entry.total_splats > 0u && entry.core_splats > entry.total_splats) {
                return std::unexpected(std::format(
                    "Manifest tiles[{}] '{}' has core_splats ({}) > total_splats ({})",
                    i,
                    entry.id,
                    entry.core_splats,
                    entry.total_splats));
            }
            sum_core_splats += entry.core_splats;

            if (!tj.contains("file_path") || !tj.at("file_path").is_string()) {
                return std::unexpected(std::format(
                    "Manifest tiles[{}] '{}' missing string 'file_path'",
                    i,
                    entry.id));
            }
            const std::string raw_path = tj.at("file_path").get<std::string>();
            if (!is_safe_relative_shard_path(raw_path)) {
                return std::unexpected(std::format(
                    "Manifest tiles[{}] '{}' has unsafe or non-relative shard path '{}'",
                    i,
                    entry.id,
                    raw_path));
            }
            const std::filesystem::path rel = core::utf8_to_path(raw_path);
            entry.file_path = (out.base_dir.empty() ? rel : (out.base_dir / rel)).lexically_normal();
            out.tiles.push_back(std::move(entry));
        }

        if (!has_world_min) {
            out.world_min = derived_min;
            out.world_max = derived_max;
        }
        if (!has_total_core) {
            out.total_core_splats = sum_core_splats;
        }
        return out;
    }

    std::expected<void, std::string> write_tile_shard_manifest_atomic(
        const std::filesystem::path& manifest_path,
        const TileShardManifest& manifest) {
        if (manifest_path.empty()) {
            return std::unexpected("Manifest output path must not be empty");
        }
        if (manifest.version != 1) {
            return std::unexpected(std::format(
                "Cannot write tile shard manifest with unsupported version {} (expected 1)",
                manifest.version));
        }
        if (manifest.tiles.empty()) {
            return std::unexpected("Cannot write tile shard manifest with empty tiles list");
        }
        if (!std::isfinite(manifest.macro_tile_size_m) || manifest.macro_tile_size_m < 0.0) {
            return std::unexpected("Manifest 'macro_tile_size_m' must be finite and >= 0");
        }
        if (!std::isfinite(manifest.halo_m) || manifest.halo_m < 0.0) {
            return std::unexpected("Manifest 'halo_m' must be finite and >= 0");
        }
        if (!std::isfinite(manifest.scene_scale) || !(manifest.scene_scale > 0.0f)) {
            return std::unexpected("Manifest 'scene_scale' must be finite and > 0");
        }
        if (!is_ordered_bounds(manifest.world_min, manifest.world_max)) {
            return std::unexpected("Manifest world_min/world_max must be finite and ordered");
        }

        const std::filesystem::path parent_dir = manifest_path.parent_path();
        if (!parent_dir.empty()) {
            std::error_code ec;
            (void)core::native_fs::create_directories(parent_dir, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed to create manifest directory '{}': {}",
                    core::path_to_utf8(parent_dir),
                    ec.message()));
            }
        }
        const std::filesystem::path rel_base = parent_dir.empty() ? std::filesystem::path(".") : parent_dir;

        nlohmann::json root;
        root["version"] = manifest.version;
        root["macro_tile_size_m"] = manifest.macro_tile_size_m;
        root["halo_m"] = manifest.halo_m;
        root["scene_scale"] = static_cast<double>(manifest.scene_scale);
        root["world_min"] = {manifest.world_min.x, manifest.world_min.y, manifest.world_min.z};
        root["world_max"] = {manifest.world_max.x, manifest.world_max.y, manifest.world_max.z};
        root["total_core_splats"] = static_cast<std::uint64_t>(manifest.total_core_splats);

        nlohmann::json tiles_json = nlohmann::json::array();
        for (std::size_t i = 0u; i < manifest.tiles.size(); ++i) {
            const auto& entry = manifest.tiles[i];
            if (entry.id.empty()) {
                return std::unexpected(std::format("Manifest tile {} has empty id", i));
            }
            if (!is_ordered_bounds(entry.core_min, entry.core_max)) {
                return std::unexpected(std::format(
                    "Manifest tile '{}' has non-finite or unordered core bounds",
                    entry.id));
            }
            if (!std::isfinite(entry.halo_m) || entry.halo_m < 0.0) {
                return std::unexpected(std::format(
                    "Manifest tile '{}' has invalid halo_m",
                    entry.id));
            }
            if (entry.total_splats > 0u && entry.core_splats > entry.total_splats) {
                return std::unexpected(std::format(
                    "Manifest tile '{}' has core_splats > total_splats",
                    entry.id));
            }
            if (entry.file_path.empty()) {
                return std::unexpected(std::format(
                    "Manifest tile '{}' has empty file_path",
                    entry.id));
            }

            std::string serialized_path;
            if (entry.file_path.is_relative() &&
                is_safe_relative_shard_path(core::path_to_generic_utf8(entry.file_path))) {
                serialized_path = core::path_to_generic_utf8(entry.file_path.lexically_normal());
            } else {
                std::error_code rel_ec;
                std::filesystem::path rel = core::native_fs::relative(entry.file_path, rel_base, rel_ec);
                if (rel_ec || rel.empty()) {
                    rel = entry.file_path.lexically_relative(rel_base);
                }
                const std::string rel_utf8 = core::path_to_generic_utf8(rel);
                if (!rel.empty() && is_safe_relative_shard_path(rel_utf8)) {
                    serialized_path = rel_utf8;
                } else {
                    return std::unexpected(std::format(
                        "Manifest tile '{}' shard path '{}' cannot be expressed as a safe relative path under '{}'",
                        entry.id,
                        core::path_to_utf8(entry.file_path),
                        core::path_to_utf8(rel_base)));
                }
            }

            nlohmann::json tj;
            tj["id"] = entry.id;
            tj["gx"] = entry.gx;
            tj["gy"] = entry.gy;
            tj["core_min"] = {entry.core_min.x, entry.core_min.y, entry.core_min.z};
            tj["core_max"] = {entry.core_max.x, entry.core_max.y, entry.core_max.z};
            tj["halo_m"] = entry.halo_m;
            tj["total_splats"] = static_cast<std::uint64_t>(entry.total_splats);
            tj["core_splats"] = static_cast<std::uint64_t>(entry.core_splats);
            tj["file_path"] = serialized_path;
            tiles_json.push_back(std::move(tj));
        }
        root["tiles"] = std::move(tiles_json);

        std::string payload;
        try {
            payload = root.dump(2);
            payload.push_back('\n');
        } catch (const nlohmann::json::exception& e) {
            return std::unexpected(std::format("Failed to serialize tile shard manifest JSON: {}", e.what()));
        }

        const std::filesystem::path temp_path = io::make_atomic_temp_output_path(manifest_path);
        auto remove_temp = [&]() noexcept {
            std::error_code rm_ec;
            (void)core::native_fs::remove(temp_path, rm_ec);
        };

        {
            std::ofstream ofs;
            if (!core::open_file_for_write(temp_path, std::ios::binary | std::ios::out | std::ios::trunc, ofs)) {
                return std::unexpected(std::format(
                    "Failed to open temporary manifest file '{}'",
                    core::path_to_utf8(temp_path)));
            }
            ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
            ofs.flush();
            if (ofs.fail()) {
                ofs.close();
                remove_temp();
                return std::unexpected(std::format(
                    "Failed to write temporary manifest file '{}'",
                    core::path_to_utf8(temp_path)));
            }
            ofs.close();
            if (ofs.fail()) {
                remove_temp();
                return std::unexpected(std::format(
                    "Failed to close temporary manifest file '{}'",
                    core::path_to_utf8(temp_path)));
            }
        }

        std::error_code rename_ec;
        core::native_fs::rename(temp_path, manifest_path, rename_ec);
        if (rename_ec) {
            remove_temp();
            return std::unexpected(std::format(
                "Failed to publish tile shard manifest '{}' atomically: {}",
                core::path_to_utf8(manifest_path),
                rename_ec.message()));
        }
        return {};
    }

    std::expected<void, std::string> write_gshard_file(
        const std::filesystem::path& path,
        const std::span<const DiffuseSplatRecord> records) {
        if (path.empty()) {
            return std::unexpected("Output .gshard path must not be empty");
        }
        const std::filesystem::path parent_dir = path.parent_path();
        if (!parent_dir.empty()) {
            std::error_code ec;
            (void)core::native_fs::create_directories(parent_dir, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed to create directory '{}' for .gshard file: {}",
                    core::path_to_utf8(parent_dir),
                    ec.message()));
            }
        }

        const std::filesystem::path temp_path = io::make_atomic_temp_output_path(path);
        auto remove_temp = [&]() noexcept {
            std::error_code rm_ec;
            (void)core::native_fs::remove(temp_path, rm_ec);
        };

        {
            std::ofstream ofs;
            if (!core::open_file_for_write(temp_path, std::ios::binary | std::ios::out | std::ios::trunc, ofs)) {
                return std::unexpected(std::format(
                    "Failed to open temporary .gshard file '{}'",
                    core::path_to_utf8(temp_path)));
            }

            std::array<char, kGshardHeaderBytes> header{};
            encode_gshard_header(header, static_cast<std::uint64_t>(records.size()));
            ofs.write(header.data(), static_cast<std::streamsize>(header.size()));
            if (ofs.fail()) {
                ofs.close();
                remove_temp();
                return std::unexpected(std::format(
                    "Failed to write .gshard header to '{}'",
                    core::path_to_utf8(temp_path)));
            }

            constexpr std::size_t kChunkRecords = kStreamChunkBytes / sizeof(DiffuseSplatRecord);
            std::size_t written = 0u;
            while (written < records.size()) {
                const std::size_t batch = std::min(records.size() - written, kChunkRecords);
                const std::size_t bytes = batch * sizeof(DiffuseSplatRecord);
                ofs.write(
                    reinterpret_cast<const char*>(records.data() + written),
                    static_cast<std::streamsize>(bytes));
                if (ofs.fail()) {
                    ofs.close();
                    remove_temp();
                    return std::unexpected(std::format(
                        "Failed to write .gshard payload to '{}'",
                        core::path_to_utf8(temp_path)));
                }
                written += batch;
            }

            ofs.flush();
            const bool ok = !ofs.fail();
            ofs.close();
            if (!ok || ofs.fail()) {
                remove_temp();
                return std::unexpected(std::format(
                    "Failed to flush/close temporary .gshard file '{}'",
                    core::path_to_utf8(temp_path)));
            }
        }

        std::error_code rename_ec;
        core::native_fs::rename(temp_path, path, rename_ec);
        if (rename_ec) {
            remove_temp();
            return std::unexpected(std::format(
                "Failed to publish .gshard file '{}' atomically: {}",
                core::path_to_utf8(path),
                rename_ec.message()));
        }
        return {};
    }

    std::expected<std::vector<DiffuseSplatRecord>, std::string> read_gshard_file(
        const std::filesystem::path& path) {
        std::error_code ec;
        if (path.empty() || !core::native_fs::is_regular_file(path, ec)) {
            return std::unexpected(std::format(
                ".gshard file does not exist: '{}'",
                core::path_to_utf8(path)));
        }
        const std::uintmax_t file_size_u = core::native_fs::file_size(path, ec);
        if (ec) {
            return std::unexpected(std::format(
                "Failed to query .gshard file size '{}': {}",
                core::path_to_utf8(path),
                ec.message()));
        }
        if (file_size_u < kGshardHeaderBytes) {
            return std::unexpected(std::format(
                "Truncated .gshard file '{}': {} bytes (minimum 16)",
                core::path_to_utf8(path),
                static_cast<std::uint64_t>(file_size_u)));
        }

        std::ifstream ifs;
        if (!core::open_file_for_read(path, std::ios::binary, ifs)) {
            return std::unexpected(std::format(
                "Failed to open .gshard file '{}'",
                core::path_to_utf8(path)));
        }

        std::array<char, kGshardHeaderBytes> header{};
        ifs.read(header.data(), static_cast<std::streamsize>(header.size()));
        if (ifs.fail() || static_cast<std::size_t>(ifs.gcount()) != header.size()) {
            return std::unexpected(std::format(
                "Failed to read .gshard header from '{}'",
                core::path_to_utf8(path)));
        }
        if (std::memcmp(header.data(), kGshardMagic.data(), kGshardMagic.size()) != 0) {
            return std::unexpected(std::format(
                "Invalid .gshard magic in '{}'",
                core::path_to_utf8(path)));
        }

        std::uint64_t count = 0u;
        std::memcpy(&count, header.data() + 8u, sizeof(count));

        std::uint64_t payload_bytes = 0u;
        std::uint64_t expected_size = 0u;
        if (!checked_mul_u64(count, static_cast<std::uint64_t>(sizeof(DiffuseSplatRecord)), payload_bytes) ||
            !checked_add_u64(static_cast<std::uint64_t>(kGshardHeaderBytes), payload_bytes, expected_size)) {
            return std::unexpected(std::format(
                "Overflow in .gshard record count in '{}'",
                core::path_to_utf8(path)));
        }
        if (static_cast<std::uint64_t>(file_size_u) != expected_size) {
            return std::unexpected(std::format(
                "Corrupt .gshard file '{}': expected {} bytes for {} records, got {} bytes",
                core::path_to_utf8(path),
                expected_size,
                count,
                static_cast<std::uint64_t>(file_size_u)));
        }
        if (count > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max() / sizeof(DiffuseSplatRecord))) {
            return std::unexpected(std::format(
                ".gshard record count overflows address space in '{}'",
                core::path_to_utf8(path)));
        }

        std::vector<DiffuseSplatRecord> out(static_cast<std::size_t>(count));
        constexpr std::size_t kChunkRecords = kStreamChunkBytes / sizeof(DiffuseSplatRecord);
        std::size_t read_so_far = 0u;
        while (read_so_far < out.size()) {
            const std::size_t batch = std::min(out.size() - read_so_far, kChunkRecords);
            const std::size_t bytes = batch * sizeof(DiffuseSplatRecord);
            ifs.read(
                reinterpret_cast<char*>(out.data() + read_so_far),
                static_cast<std::streamsize>(bytes));
            if (ifs.fail() || static_cast<std::size_t>(ifs.gcount()) != bytes) {
                return std::unexpected(std::format(
                    "Unexpected EOF while reading .gshard payload from '{}'",
                    core::path_to_utf8(path)));
            }
            read_so_far += batch;
        }
        return out;
    }

    // ---- TileShardStore lifecycle ----

    TileShardStore::~TileShardStore() {
        cleanup();
    }

    TileShardStore::TileShardStore(TileShardStore&& other) noexcept
        : is_manifest_mode_(other.is_manifest_mode_),
          owns_scratch_dir_(other.owns_scratch_dir_),
          scratch_dir_(std::move(other.scratch_dir_)),
          macro_tile_size_m_(other.macro_tile_size_m_),
          halo_m_(other.halo_m_),
          scene_scale_(other.scene_scale_),
          world_min_(other.world_min_),
          world_max_(other.world_max_),
          total_input_splats_(other.total_input_splats_),
          estimated_spatial_spacing_(other.estimated_spatial_spacing_),
          macro_tiles_(std::move(other.macro_tiles_)),
          scratch_shard_paths_(std::move(other.scratch_shard_paths_)),
          manifest_(std::move(other.manifest_)),
          manifest_ownership_(std::move(other.manifest_ownership_)) {
        other.owns_scratch_dir_ = false;
        other.scratch_dir_.clear();
    }

    TileShardStore& TileShardStore::operator=(TileShardStore&& other) noexcept {
        if (this != &other) {
            cleanup();
            is_manifest_mode_ = other.is_manifest_mode_;
            owns_scratch_dir_ = other.owns_scratch_dir_;
            scratch_dir_ = std::move(other.scratch_dir_);
            macro_tile_size_m_ = other.macro_tile_size_m_;
            halo_m_ = other.halo_m_;
            scene_scale_ = other.scene_scale_;
            world_min_ = other.world_min_;
            world_max_ = other.world_max_;
            total_input_splats_ = other.total_input_splats_;
            estimated_spatial_spacing_ = other.estimated_spatial_spacing_;
            macro_tiles_ = std::move(other.macro_tiles_);
            scratch_shard_paths_ = std::move(other.scratch_shard_paths_);
            manifest_ = std::move(other.manifest_);
            manifest_ownership_ = std::move(other.manifest_ownership_);
            other.owns_scratch_dir_ = false;
            other.scratch_dir_.clear();
        }
        return *this;
    }

    void TileShardStore::cleanup() noexcept {
        if (owns_scratch_dir_ && !scratch_dir_.empty()) {
            std::error_code ec;
            (void)core::native_fs::remove_all(scratch_dir_, ec);
        }
        owns_scratch_dir_ = false;
        scratch_dir_.clear();
        scratch_shard_paths_.clear();
    }

    // ---- TileShardStore::open_from_manifest ----

    std::expected<TileShardStore, std::string> TileShardStore::open_from_manifest(
        const std::filesystem::path& manifest_path,
        const double override_macro_tile_size_m,
        const double override_halo_m,
        const std::stop_token stop) {
        if (!std::isfinite(override_macro_tile_size_m) || override_macro_tile_size_m < 0.0) {
            return std::unexpected("override_macro_tile_size_m must be finite and >= 0");
        }
        if (!std::isfinite(override_halo_m) || override_halo_m < 0.0) {
            return std::unexpected("override_halo_m must be finite and >= 0");
        }
        if (stop.stop_requested()) {
            return std::unexpected("TileShardStore open_from_manifest cancelled");
        }

        auto manifest_res = read_tile_shard_manifest(manifest_path);
        if (!manifest_res) {
            return std::unexpected(manifest_res.error());
        }
        TileShardManifest manifest = std::move(*manifest_res);

        // Fail fast if any shard file listed in the manifest is missing.
        for (const auto& entry : manifest.tiles) {
            std::error_code ec;
            if (!core::native_fs::is_regular_file(entry.file_path, ec)) {
                return std::unexpected(std::format(
                    "Manifest shard '{}' file does not exist: '{}'",
                    entry.id,
                    core::path_to_utf8(entry.file_path)));
            }
        }

        const double effective_tile_size_m =
            (override_macro_tile_size_m > 0.0)
                ? override_macro_tile_size_m
                : ((manifest.macro_tile_size_m > 0.0) ? manifest.macro_tile_size_m : kDefaultMacroTileSizeM);
        const double effective_halo_m =
            (override_halo_m > 0.0)
                ? override_halo_m
                : ((manifest.halo_m > 0.0) ? manifest.halo_m : kDefaultHaloM);

        // Precompute disjoint core-ownership rules per manifest tile so overlapping halos never
        // duplicate splats and boundary points on exposed edges are never dropped.
        std::vector<ManifestTileOwnership> ownership(manifest.tiles.size());
        for (std::size_t i = 0u; i < manifest.tiles.size(); ++i) {
            const auto& a = manifest.tiles[i];
            if (a.core_splats > 0u && a.core_splats < a.total_splats) {
                ownership[i].use_prefix_core = true;
                ownership[i].filter_core_box = false;
            } else if (a.halo_m > 0.0) {
                ownership[i].use_prefix_core = false;
                ownership[i].filter_core_box = true;
                bool has_right_neighbor = false;
                bool has_top_neighbor = false;
                bool has_above_neighbor = false;
                for (std::size_t j = 0u; j < manifest.tiles.size(); ++j) {
                    if (i == j) {
                        continue;
                    }
                    const auto& b = manifest.tiles[j];
                    const bool overlap_x =
                        b.core_max.x > a.core_min.x + 1e-9 && b.core_min.x < a.core_max.x - 1e-9;
                    const bool overlap_y =
                        b.core_max.y > a.core_min.y + 1e-9 && b.core_min.y < a.core_max.y - 1e-9;
                    const bool overlap_z =
                        (a.core_max.z <= a.core_min.z + 1e-9) ||
                        (b.core_max.z > a.core_min.z + 1e-9 && b.core_min.z < a.core_max.z - 1e-9);
                    if (std::abs(b.core_min.x - a.core_max.x) <= 1e-6 && overlap_y && overlap_z) {
                        has_right_neighbor = true;
                    }
                    if (std::abs(b.core_min.y - a.core_max.y) <= 1e-6 && overlap_x && overlap_z) {
                        has_top_neighbor = true;
                    }
                    if (std::abs(b.core_min.z - a.core_max.z) <= 1e-6 && overlap_x && overlap_y) {
                        has_above_neighbor = true;
                    }
                }
                ownership[i].inclusive_max_x = !has_right_neighbor;
                ownership[i].inclusive_max_y = !has_top_neighbor;
                ownership[i].inclusive_max_z = !has_above_neighbor;
            }
        }

        // Build world-origin-aligned macro-tile grid covering every manifest tile's core region.
        std::unordered_map<TileKey, std::size_t, TileKeyHash> macro_keys;
        for (const auto& entry : manifest.tiles) {
            std::int32_t mx_min = 0;
            std::int32_t mx_max = 0;
            std::int32_t my_min = 0;
            std::int32_t my_max = 0;
            if (!checked_floor_tile_coord(entry.core_min.x, effective_tile_size_m, mx_min) ||
                !checked_floor_tile_coord(entry.core_min.y, effective_tile_size_m, my_min)) {
                return std::unexpected(std::format(
                    "Manifest tile '{}' core_min exceeds macro-tile index range",
                    entry.id));
            }
            if (entry.core_max.x > entry.core_min.x) {
                if (!checked_ceil_minus_one_tile_coord(entry.core_max.x, effective_tile_size_m, mx_max)) {
                    return std::unexpected(std::format(
                        "Manifest tile '{}' core_max.x exceeds macro-tile index range",
                        entry.id));
                }
                mx_max = std::max(mx_min, mx_max);
            } else {
                mx_max = mx_min;
            }
            if (entry.core_max.y > entry.core_min.y) {
                if (!checked_ceil_minus_one_tile_coord(entry.core_max.y, effective_tile_size_m, my_max)) {
                    return std::unexpected(std::format(
                        "Manifest tile '{}' core_max.y exceeds macro-tile index range",
                        entry.id));
                }
                my_max = std::max(my_min, my_max);
            } else {
                my_max = my_min;
            }

            const std::uint64_t span_x = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(mx_max) - static_cast<std::int64_t>(mx_min) + 1);
            const std::uint64_t span_y = static_cast<std::uint64_t>(
                static_cast<std::int64_t>(my_max) - static_cast<std::int64_t>(my_min) + 1);
            std::uint64_t cell_count = 0u;
            if (!checked_mul_u64(span_x, span_y, cell_count) || cell_count > 1'000'000u) {
                return std::unexpected(std::format(
                    "Manifest tile '{}' spans too many macro-tiles ({}x{}) at tile size {} m",
                    entry.id,
                    span_x,
                    span_y,
                    effective_tile_size_m));
            }
            for (std::int32_t my = my_min; my <= my_max; ++my) {
                for (std::int32_t mx = mx_min; mx <= mx_max; ++mx) {
                    macro_keys.try_emplace(TileKey{mx, my}, 0u);
                }
            }
        }

        std::vector<MacroTileBox> macro_tiles =
            build_sorted_macro_tiles_from_counts(macro_keys, effective_tile_size_m, effective_halo_m);
        TileIndexGrid grid;
        grid.build(macro_tiles);

        // Stream disjoint core records across manifest shards to sample <= 200,000 points for
        // estimated_spatial_spacing_ and accumulate exact macro-tile splat counts.
        SpacingSampleReservoir reservoir;
        std::size_t scanned_valid_splats = 0u;

        for (std::size_t i = 0u; i < manifest.tiles.size(); ++i) {
            if (stop.stop_requested()) {
                return std::unexpected("TileShardStore open_from_manifest cancelled");
            }
            const auto& entry = manifest.tiles[i];
            const auto& own = ownership[i];
            const std::optional<std::size_t> prefix_limit =
                own.use_prefix_core ? std::optional<std::size_t>(entry.core_splats) : std::nullopt;

            auto scan_res = stream_manifest_shard_file(
                entry.file_path,
                prefix_limit,
                stop,
                [&](const DiffuseSplatRecord& rec) -> std::expected<void, std::string> {
                    if (!is_valid_diffuse_record(rec)) {
                        return {};
                    }
                    const double px = static_cast<double>(rec.x);
                    const double py = static_cast<double>(rec.y);
                    if (own.filter_core_box &&
                        !record_in_owned_core_box(
                            rec, entry, own.inclusive_max_x, own.inclusive_max_y, own.inclusive_max_z)) {
                        return {};
                    }

                    ++scanned_valid_splats;
                    ++ownership[i].scanned_core_splats;
                    reservoir.add(rec.x, rec.y, rec.z);
                    std::int32_t core_mx = 0;
                    std::int32_t core_my = 0;
                    if (checked_floor_tile_coord(px, effective_tile_size_m, core_mx) &&
                        checked_floor_tile_coord(py, effective_tile_size_m, core_my)) {
                        if (const auto own_idx = grid.find(core_mx, core_my); own_idx.has_value()) {
                            ++macro_tiles[*own_idx].core_splats;
                        }
                    }
                    (void)grid.for_each_padded_tile(
                        px,
                        py,
                        effective_tile_size_m,
                        splat_halo_reach(rec, effective_halo_m),
                        macro_tiles,
                        std::nullopt,
                        [&](const std::size_t tile_idx) -> std::expected<void, std::string> {
                            ++macro_tiles[tile_idx].estimated_splats;
                            return {};
                        });
                    return {};
                });
            if (!scan_res) {
                return std::unexpected(scan_res.error());
            }
        }

        if (scanned_valid_splats == 0u) {
            return std::unexpected("Manifest shards contain no valid visible Gaussians");
        }

        auto spacing_res = reservoir.compute_spacing();
        if (!spacing_res) {
            return std::unexpected(spacing_res.error());
        }

        TileShardStore store;
        store.is_manifest_mode_ = true;
        store.owns_scratch_dir_ = false;
        store.macro_tile_size_m_ = effective_tile_size_m;
        store.halo_m_ = effective_halo_m;
        store.scene_scale_ = manifest.scene_scale;
        store.world_min_ = manifest.world_min;
        store.world_max_ = manifest.world_max;
        store.total_input_splats_ =
            (manifest.total_core_splats > 0u) ? manifest.total_core_splats : scanned_valid_splats;
        store.estimated_spatial_spacing_ = *spacing_res;
        store.macro_tiles_ = std::move(macro_tiles);
        store.manifest_ = std::move(manifest);
        store.manifest_ownership_ = std::move(ownership);

        LOG_INFO(
            "TileShardStore: opened manifest '{}' ({} manifest shards -> {} macro-tiles, "
            "tile={:.1f}m, halo={:.1f}m, {} splats, spacing={:.4f}m)",
            core::path_to_utf8(manifest_path),
            store.manifest_.tiles.size(),
            store.macro_tiles_.size(),
            store.macro_tile_size_m_,
            store.halo_m_,
            store.total_input_splats_,
            store.estimated_spatial_spacing_);
        return store;
    }

    // ---- TileShardStore::create_from_ply ----

    std::expected<TileShardStore, std::string> TileShardStore::create_from_ply(
        const std::filesystem::path& ply_path,
        const std::filesystem::path& scratch_parent_dir,
        const double macro_tile_size_m,
        const double halo_m,
        const std::stop_token stop,
        const TileSpatialFilter* spatial_filter) {
        if (!std::isfinite(macro_tile_size_m) || !(macro_tile_size_m > 0.0)) {
            return std::unexpected("macro_tile_size_m must be finite and > 0");
        }
        if (!std::isfinite(halo_m) || halo_m < 0.0) {
            return std::unexpected("halo_m must be finite and >= 0");
        }
        if (scratch_parent_dir.empty()) {
            return std::unexpected("scratch_parent_dir must not be empty");
        }
        if (stop.stop_requested()) {
            return std::unexpected("TileShardStore create_from_ply cancelled");
        }

        auto filter_res = PreparedSpatialFilter::create(spatial_filter);
        if (!filter_res) {
            return std::unexpected(filter_res.error());
        }
        const PreparedSpatialFilter prepared_filter = std::move(*filter_res);

        auto layout_res = parse_binary_ply_layout(ply_path);
        if (!layout_res) {
            return std::unexpected(layout_res.error());
        }

        if (layout_res->requires_fallback) {
            auto loader = io::Loader::create();
            io::LoadOptions opts;
            opts.full_detail = true;
            if (stop.stop_possible()) {
                opts.cancel_requested = [stop]() { return stop.stop_requested(); };
            }
            auto loaded = loader->load(ply_path, opts);
            if (!loaded) {
                return std::unexpected(std::format(
                    "Failed to load fallback PLY '{}': {}",
                    core::path_to_utf8(ply_path),
                    loaded.error().format()));
            }
            auto* splat_ptr = std::get_if<std::shared_ptr<core::SplatData>>(&loaded->data);
            if (!splat_ptr || !*splat_ptr || (*splat_ptr)->size() == 0u) {
                return std::unexpected(std::format(
                    "Fallback PLY '{}' did not load as a non-empty Gaussian splat model",
                    core::path_to_utf8(ply_path)));
            }
            return create_from_splat_data(
                **splat_ptr, scratch_parent_dir, macro_tile_size_m, halo_m, stop, spatial_filter);
        }

        // Pass 1: discover non-empty macro-tiles, world bounds, valid count, and spatial spacing sample.
        glm::dvec3 world_min(std::numeric_limits<double>::infinity());
        glm::dvec3 world_max(-std::numeric_limits<double>::infinity());
        std::size_t valid_count = 0u;
        SpacingSampleReservoir reservoir;
        std::unordered_map<TileKey, std::size_t, TileKeyHash> tile_core_counts;

        auto pass1_res = stream_binary_ply_rows(
            ply_path,
            *layout_res,
            layout_res->vertex_count,
            stop,
            [&](const DiffuseSplatRecord& rec) -> std::expected<void, std::string> {
                if (!is_valid_diffuse_record(rec)) {
                    return {};
                }
                if (prepared_filter.active() && !prepared_filter.accept(rec.x, rec.y, rec.z)) {
                    return {};
                }
                const glm::dvec3 p(rec.x, rec.y, rec.z);
                std::int32_t mx = 0;
                std::int32_t my = 0;
                if (!checked_floor_tile_coord(p.x, macro_tile_size_m, mx) ||
                    !checked_floor_tile_coord(p.y, macro_tile_size_m, my)) {
                    return std::unexpected("Gaussian coordinate exceeds macro-tile grid range");
                }
                ++valid_count;
                world_min = glm::min(world_min, p);
                world_max = glm::max(world_max, p);
                reservoir.add(rec.x, rec.y, rec.z);
                ++tile_core_counts[TileKey{mx, my}];
                return {};
            });
        if (!pass1_res) {
            return std::unexpected(pass1_res.error());
        }
        if (valid_count == 0u) {
            return std::unexpected(std::format(
                "No valid visible Gaussians found in PLY '{}'",
                core::path_to_utf8(ply_path)));
        }

        auto spacing_res = reservoir.compute_spacing();
        if (!spacing_res) {
            return std::unexpected(spacing_res.error());
        }
        std::vector<float>().swap(reservoir.xyz);

        std::vector<MacroTileBox> macro_tiles =
            build_sorted_macro_tiles_from_counts(tile_core_counts, macro_tile_size_m, halo_m);
        tile_core_counts.clear();

        TileIndexGrid grid;
        grid.build(macro_tiles);

        // Pass 2: stream records into bounded per-tile buffers and write scratch `.gshard` files.
        auto scratch_dir_res = create_unique_scratch_dir(scratch_parent_dir);
        if (!scratch_dir_res) {
            return std::unexpected(scratch_dir_res.error());
        }
        ScopedScratchDir scratch_guard(std::move(*scratch_dir_res));

        std::vector<std::filesystem::path> shard_paths;
        {
            ShardWriterPool writers(scratch_guard.path(), macro_tiles);
            auto pass2_res = stream_binary_ply_rows(
                ply_path,
                *layout_res,
                layout_res->vertex_count,
                stop,
                [&](const DiffuseSplatRecord& rec) -> std::expected<void, std::string> {
                    if (!is_valid_diffuse_record(rec)) {
                        return {};
                    }
                    if (prepared_filter.active() && !prepared_filter.accept(rec.x, rec.y, rec.z)) {
                        return {};
                    }
                    const double px = static_cast<double>(rec.x);
                    const double py = static_cast<double>(rec.y);
                    std::int32_t own_mx = 0;
                    std::int32_t own_my = 0;
                    if (!checked_floor_tile_coord(px, macro_tile_size_m, own_mx) ||
                        !checked_floor_tile_coord(py, macro_tile_size_m, own_my)) {
                        return std::unexpected("Gaussian coordinate exceeds macro-tile grid range");
                    }
                    return grid.for_each_padded_tile(
                        px,
                        py,
                        macro_tile_size_m,
                        splat_halo_reach(rec, halo_m),
                        macro_tiles,
                        TileKey{own_mx, own_my},
                        [&](const std::size_t tile_idx) -> std::expected<void, std::string> {
                            return writers.append(tile_idx, rec);
                        });
                });
            if (!pass2_res) {
                return std::unexpected(pass2_res.error());
            }
            auto fin_res = writers.finalize(macro_tiles);
            if (!fin_res) {
                return std::unexpected(fin_res.error());
            }
            shard_paths = std::move(*fin_res);
        }

        TileShardStore store;
        store.is_manifest_mode_ = false;
        store.scratch_dir_ = scratch_guard.release();
        store.owns_scratch_dir_ = true;
        store.macro_tile_size_m_ = macro_tile_size_m;
        store.halo_m_ = halo_m;
        store.scene_scale_ = 1.0f;
        store.world_min_ = world_min;
        store.world_max_ = world_max;
        store.total_input_splats_ = valid_count;
        store.estimated_spatial_spacing_ = *spacing_res;
        store.macro_tiles_ = std::move(macro_tiles);
        store.scratch_shard_paths_ = std::move(shard_paths);

        LOG_INFO(
            "TileShardStore: sharded PLY '{}' into {} macro-tiles (tile={:.1f}m, halo={:.1f}m, "
            "{} valid splats, spacing={:.4f}m)",
            core::path_to_utf8(ply_path),
            store.macro_tiles_.size(),
            store.macro_tile_size_m_,
            store.halo_m_,
            store.total_input_splats_,
            store.estimated_spatial_spacing_);
        return store;
    }

    // ---- TileShardStore::create_from_splat_data ----

    std::expected<TileShardStore, std::string> TileShardStore::create_from_splat_data(
        const core::SplatData& splats,
        const std::filesystem::path& scratch_parent_dir,
        const double macro_tile_size_m,
        const double halo_m,
        const std::stop_token stop,
        const TileSpatialFilter* spatial_filter) {
        if (!std::isfinite(macro_tile_size_m) || !(macro_tile_size_m > 0.0)) {
            return std::unexpected("macro_tile_size_m must be finite and > 0");
        }
        if (!std::isfinite(halo_m) || halo_m < 0.0) {
            return std::unexpected("halo_m must be finite and >= 0");
        }
        if (scratch_parent_dir.empty()) {
            return std::unexpected("scratch_parent_dir must not be empty");
        }
        if (splats.size() == 0u) {
            return std::unexpected("Cannot create TileShardStore from empty SplatData");
        }
        if (stop.stop_requested()) {
            return std::unexpected("TileShardStore create_from_splat_data cancelled");
        }

        auto filter_res = PreparedSpatialFilter::create(spatial_filter);
        if (!filter_res) {
            return std::unexpected(filter_res.error());
        }
        const PreparedSpatialFilter prepared_filter = std::move(*filter_res);

        // Pass 1: chunked CPU scan for bounds, valid count, spacing reservoir, and non-empty macro-tiles.
        glm::dvec3 world_min(std::numeric_limits<double>::infinity());
        glm::dvec3 world_max(-std::numeric_limits<double>::infinity());
        std::size_t valid_count = 0u;
        SpacingSampleReservoir reservoir;
        std::unordered_map<TileKey, std::size_t, TileKeyHash> tile_core_counts;

        auto pass1_res = stream_splat_data_rows(
            splats,
            std::numeric_limits<std::size_t>::max(),
            stop,
            [&](const DiffuseSplatRecord& rec) -> std::expected<void, std::string> {
                if (!is_valid_diffuse_record(rec)) {
                    return {};
                }
                if (prepared_filter.active() && !prepared_filter.accept(rec.x, rec.y, rec.z)) {
                    return {};
                }
                const glm::dvec3 p(rec.x, rec.y, rec.z);
                std::int32_t mx = 0;
                std::int32_t my = 0;
                if (!checked_floor_tile_coord(p.x, macro_tile_size_m, mx) ||
                    !checked_floor_tile_coord(p.y, macro_tile_size_m, my)) {
                    return std::unexpected("Gaussian coordinate exceeds macro-tile grid range");
                }
                ++valid_count;
                world_min = glm::min(world_min, p);
                world_max = glm::max(world_max, p);
                reservoir.add(rec.x, rec.y, rec.z);
                ++tile_core_counts[TileKey{mx, my}];
                return {};
            });
        if (!pass1_res) {
            return std::unexpected(pass1_res.error());
        }
        if (valid_count == 0u) {
            return std::unexpected("No valid visible Gaussians found in SplatData");
        }

        auto spacing_res = reservoir.compute_spacing();
        if (!spacing_res) {
            return std::unexpected(spacing_res.error());
        }
        std::vector<float>().swap(reservoir.xyz);

        std::vector<MacroTileBox> macro_tiles =
            build_sorted_macro_tiles_from_counts(tile_core_counts, macro_tile_size_m, halo_m);
        tile_core_counts.clear();

        TileIndexGrid grid;
        grid.build(macro_tiles);

        // Pass 2: chunked CPU bucketing into bounded-RAM scratch `.gshard` files.
        auto scratch_dir_res = create_unique_scratch_dir(scratch_parent_dir);
        if (!scratch_dir_res) {
            return std::unexpected(scratch_dir_res.error());
        }
        ScopedScratchDir scratch_guard(std::move(*scratch_dir_res));

        std::vector<std::filesystem::path> shard_paths;
        {
            ShardWriterPool writers(scratch_guard.path(), macro_tiles);
            auto pass2_res = stream_splat_data_rows(
                splats,
                std::numeric_limits<std::size_t>::max(),
                stop,
                [&](const DiffuseSplatRecord& rec) -> std::expected<void, std::string> {
                    if (!is_valid_diffuse_record(rec)) {
                        return {};
                    }
                    if (prepared_filter.active() && !prepared_filter.accept(rec.x, rec.y, rec.z)) {
                        return {};
                    }
                    const double px = static_cast<double>(rec.x);
                    const double py = static_cast<double>(rec.y);
                    std::int32_t own_mx = 0;
                    std::int32_t own_my = 0;
                    if (!checked_floor_tile_coord(px, macro_tile_size_m, own_mx) ||
                        !checked_floor_tile_coord(py, macro_tile_size_m, own_my)) {
                        return std::unexpected("Gaussian coordinate exceeds macro-tile grid range");
                    }
                    return grid.for_each_padded_tile(
                        px,
                        py,
                        macro_tile_size_m,
                        splat_halo_reach(rec, halo_m),
                        macro_tiles,
                        TileKey{own_mx, own_my},
                        [&](const std::size_t tile_idx) -> std::expected<void, std::string> {
                            return writers.append(tile_idx, rec);
                        });
                });
            if (!pass2_res) {
                return std::unexpected(pass2_res.error());
            }
            auto fin_res = writers.finalize(macro_tiles);
            if (!fin_res) {
                return std::unexpected(fin_res.error());
            }
            shard_paths = std::move(*fin_res);
        }

        const float raw_scale = splats.get_scene_scale();
        const float effective_scale =
            (std::isfinite(raw_scale) && raw_scale > 0.0f) ? raw_scale : 1.0f;

        TileShardStore store;
        store.is_manifest_mode_ = false;
        store.scratch_dir_ = scratch_guard.release();
        store.owns_scratch_dir_ = true;
        store.macro_tile_size_m_ = macro_tile_size_m;
        store.halo_m_ = halo_m;
        store.scene_scale_ = effective_scale;
        store.world_min_ = world_min;
        store.world_max_ = world_max;
        store.total_input_splats_ = valid_count;
        store.estimated_spatial_spacing_ = *spacing_res;
        store.macro_tiles_ = std::move(macro_tiles);
        store.scratch_shard_paths_ = std::move(shard_paths);

        LOG_INFO(
            "TileShardStore: sharded in-memory SplatData into {} macro-tiles (tile={:.1f}m, "
            "halo={:.1f}m, {} valid splats, spacing={:.4f}m)",
            store.macro_tiles_.size(),
            store.macro_tile_size_m_,
            store.halo_m_,
            store.total_input_splats_,
            store.estimated_spatial_spacing_);
        return store;
    }

    // ---- TileShardStore::load_macro_tile_splats ----

    std::expected<core::SplatData, std::string> TileShardStore::load_macro_tile_splats(
        const std::size_t tile_index,
        const std::stop_token stop) const {
        if (tile_index >= macro_tiles_.size()) {
            return std::unexpected(std::format(
                "Macro-tile index {} out of range (total {})",
                tile_index,
                macro_tiles_.size()));
        }
        if (stop.stop_requested()) {
            return std::unexpected("TileShardStore load_macro_tile_splats cancelled");
        }

        const MacroTileBox& tile = macro_tiles_[tile_index];
        std::vector<DiffuseSplatRecord> records;

        if (!is_manifest_mode_) {
            if (tile_index >= scratch_shard_paths_.size() || scratch_shard_paths_[tile_index].empty()) {
                return std::unexpected(std::format(
                    "Scratch shard for macro-tile '{}' is no longer available (store cleaned up?)",
                    tile.id));
            }
            auto read_res = read_gshard_file(scratch_shard_paths_[tile_index]);
            if (!read_res) {
                return std::unexpected(read_res.error());
            }
            if (stop.stop_requested()) {
                return std::unexpected("TileShardStore load_macro_tile_splats cancelled");
            }
            records = std::move(*read_res);
        } else {
            // Broad-phase AABB includes worst-case per-splat support radius (up to 2 * halo_m).
            const double max_reach = tile.halo_m * 2.0;
            const double qx0_broad = tile.core_min.x - max_reach;
            const double qx1_broad = tile.core_max.x + max_reach;
            const double qy0_broad = tile.core_min.y - max_reach;
            const double qy1_broad = tile.core_max.y + max_reach;
            if (tile.estimated_splats > 0u) {
                records.reserve(tile.estimated_splats);
            }

            // Disjoint core ownership invariant: each manifest shard contributes ONLY its own core
            // records (via prefix [0, core_splats) when core_splats < total_splats, or half-open
            // [core_min, core_max) X/Y/Z ownership when entry.halo_m > 0), then those unique core
            // records are clipped to the requested macro-tile's support-expanded halo box.
            for (std::size_t i = 0u; i < manifest_.tiles.size(); ++i) {
                if (stop.stop_requested()) {
                    return std::unexpected("TileShardStore load_macro_tile_splats cancelled");
                }
                const auto& entry = manifest_.tiles[i];
                const double ex0 = entry.core_min.x - entry.halo_m;
                const double ex1 = entry.core_max.x + entry.halo_m;
                const double ey0 = entry.core_min.y - entry.halo_m;
                const double ey1 = entry.core_max.y + entry.halo_m;
                if (ex1 < qx0_broad || ex0 > qx1_broad || ey1 < qy0_broad || ey0 > qy1_broad) {
                    continue;
                }

                const auto& own = manifest_ownership_[i];
                const std::optional<std::size_t> prefix_limit =
                    own.use_prefix_core ? std::optional<std::size_t>(entry.core_splats) : std::nullopt;

                auto stream_res = stream_manifest_shard_file(
                    entry.file_path,
                    prefix_limit,
                    stop,
                    [&](const DiffuseSplatRecord& rec) -> std::expected<void, std::string> {
                        if (!is_valid_diffuse_record(rec)) {
                            return {};
                        }
                        if (own.filter_core_box &&
                            !record_in_owned_core_box(
                                rec, entry, own.inclusive_max_x, own.inclusive_max_y, own.inclusive_max_z)) {
                            return {};
                        }
                        const double px = static_cast<double>(rec.x);
                        const double py = static_cast<double>(rec.y);
                        const double reach = splat_halo_reach(rec, tile.halo_m);
                        if (px >= tile.core_min.x - reach && px <= tile.core_max.x + reach &&
                            py >= tile.core_min.y - reach && py <= tile.core_max.y + reach) {
                            records.push_back(rec);
                        }
                        return {};
                    });
                if (!stream_res) {
                    return std::unexpected(stream_res.error());
                }
            }
        }

        if (stop.stop_requested()) {
            return std::unexpected("TileShardStore load_macro_tile_splats cancelled");
        }
        return upload_records_to_splat_data(records, scene_scale_, tile.id);
    }

    std::expected<core::SplatData, std::string> TileShardStore::load_region_proxy_splats(
        const glm::dvec2& bmin,
        const glm::dvec2& bmax,
        const std::size_t max_splats,
        const std::stop_token stop) const {
        if (stop.stop_requested()) {
            return std::unexpected("TileShardStore load_region_proxy_splats cancelled");
        }
        if (max_splats == 0u) {
            return std::unexpected("load_region_proxy_splats requires max_splats > 0");
        }

        // Estimate total disjoint core splats across intersecting shards to pick a deterministic stride.
        std::size_t est_total = 0u;
        std::vector<std::size_t> candidate_indices;
        TileIndexGrid tile_grid;
        if (!is_manifest_mode_) {
            tile_grid.build(macro_tiles_);
            for (std::size_t ti = 0u; ti < macro_tiles_.size(); ++ti) {
                const auto& tb = macro_tiles_[ti];
                if (tb.core_max.x < bmin.x || tb.core_min.x > bmax.x ||
                    tb.core_max.y < bmin.y || tb.core_min.y > bmax.y) {
                    continue;
                }
                candidate_indices.push_back(ti);
                est_total += (tb.core_splats > 0u) ? tb.core_splats : tb.estimated_splats;
            }
        } else {
            for (std::size_t i = 0u; i < manifest_.tiles.size(); ++i) {
                const auto& e = manifest_.tiles[i];
                if (e.core_max.x < bmin.x || e.core_min.x > bmax.x ||
                    e.core_max.y < bmin.y || e.core_min.y > bmax.y) {
                    continue;
                }
                candidate_indices.push_back(i);
                std::size_t entry_est = (e.core_splats > 0u)
                                            ? e.core_splats
                                            : manifest_ownership_[i].scanned_core_splats;
                if (entry_est == 0u) {
                    entry_est = e.total_splats;
                }
                if (entry_est == 0u) {
                    entry_est = probe_shard_record_count(e.file_path);
                }
                est_total += entry_est;
            }
        }

        const std::size_t stride = std::max<std::size_t>(1u, (est_total + max_splats - 1u) / max_splats);
        const float log_scale_boost = (stride > 1u) ? (0.5f * std::log(static_cast<float>(stride))) : 0.0f;

        std::vector<DiffuseSplatRecord> records;
        records.reserve(std::min(est_total, max_splats));
        std::size_t seen = 0u;

        auto accept = [&](DiffuseSplatRecord rec) {
            if (static_cast<double>(rec.x) < bmin.x || static_cast<double>(rec.x) > bmax.x ||
                static_cast<double>(rec.y) < bmin.y || static_cast<double>(rec.y) > bmax.y) {
                return;
            }
            if ((seen++ % stride) != 0u) {
                return;
            }
            if (records.size() >= max_splats) {
                return;
            }
            if (log_scale_boost > 0.0f) {
                rec.scale[0] += log_scale_boost;
                rec.scale[1] += log_scale_boost;
                rec.scale[2] += log_scale_boost;
            }
            records.push_back(rec);
        };

        if (!is_manifest_mode_) {
            for (const std::size_t ti : candidate_indices) {
                if (stop.stop_requested()) {
                    return std::unexpected("TileShardStore load_region_proxy_splats cancelled");
                }
                if (ti >= scratch_shard_paths_.size() || scratch_shard_paths_[ti].empty()) {
                    continue;
                }
                const auto& tb = macro_tiles_[ti];
                const bool inclusive_max_x = !tile_grid.find(tb.mx + 1, tb.my).has_value();
                const bool inclusive_max_y = !tile_grid.find(tb.mx, tb.my + 1).has_value();
                auto stream_res = stream_gshard_rows(
                    scratch_shard_paths_[ti],
                    std::nullopt,
                    stop,
                    [&](const DiffuseSplatRecord& rec) -> std::expected<void, std::string> {
                        // Only keep disjoint half-open [core_min, core_max) splats of each macro-tile
                        // (closed only on outer boundaries) so halo & boundary splats are never double-counted.
                        const double px = static_cast<double>(rec.x);
                        const double py = static_cast<double>(rec.y);
                        const bool in_x =
                            (px >= tb.core_min.x) &&
                            (inclusive_max_x ? (px <= tb.core_max.x) : (px < tb.core_max.x));
                        const bool in_y =
                            (py >= tb.core_min.y) &&
                            (inclusive_max_y ? (py <= tb.core_max.y) : (py < tb.core_max.y));
                        if (in_x && in_y) {
                            accept(rec);
                        }
                        return {};
                    });
                if (!stream_res) {
                    return std::unexpected(stream_res.error());
                }
            }
        } else {
            for (const std::size_t i : candidate_indices) {
                if (stop.stop_requested()) {
                    return std::unexpected("TileShardStore load_region_proxy_splats cancelled");
                }
                const auto& entry = manifest_.tiles[i];
                const auto& own = manifest_ownership_[i];
                const std::optional<std::size_t> prefix_limit =
                    own.use_prefix_core ? std::optional<std::size_t>(entry.core_splats) : std::nullopt;
                auto stream_res = stream_manifest_shard_file(
                    entry.file_path,
                    prefix_limit,
                    stop,
                    [&](const DiffuseSplatRecord& rec) -> std::expected<void, std::string> {
                        if (!is_valid_diffuse_record(rec)) {
                            return {};
                        }
                        if (own.filter_core_box &&
                            !record_in_owned_core_box(
                                rec, entry, own.inclusive_max_x, own.inclusive_max_y, own.inclusive_max_z)) {
                            return {};
                        }
                        accept(rec);
                        return {};
                    });
                if (!stream_res) {
                    return std::unexpected(stream_res.error());
                }
            }
        }

        if (stop.stop_requested()) {
            return std::unexpected("TileShardStore load_region_proxy_splats cancelled");
        }
        return upload_records_to_splat_data(records, scene_scale_, "upper_pyramid_proxy");
    }

} // namespace geosun::splat::mesh
