/* SPDX-FileCopyrightText: 2026 Geosun */

#pragma once

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace geosun::splat::io {

    struct SceneBundle {
        static constexpr uint32_t kMagic = 0x31425347u; // "GSB1"
        static constexpr uint32_t kMinSupportedVersion = 2u;
        static constexpr uint32_t kVersion = 3u;

        enum Flags : uint32_t {
            kFlagHasCropbox = 1u << 0,
            kFlagHasCropboxRotation = 1u << 1,
            kFlagHasSsiDepth = 1u << 2,
            kFlagHasRayDistance = 1u << 3,
            kFlagHasNormalsCameraOpenCV = 1u << 4,
            kFlagHasMetricDepthRanges = 1u << 5,
            kFlagHasRollingShutter = 1u << 6,
            kFlagRsReadoutRows = 1u << 7,
            kFlagHasBlurWeights = 1u << 8,
            kFlagHasMasks = 1u << 9,
            kFlagHasDepths = 1u << 10,
            kFlagHasNormals = 1u << 11,
            kFlagHasSupervision = 1u << 12,
            kFlagHasSolidMaskBand = 1u << 13,
            kFlagHasInitShards = 1u << 14,
            kFlagHasPhotometricInfo = 1u << 15,
            kFlagActiveLight = 1u << 16,
        };

        struct RsCamera {
            int32_t camera_id = 0;
            double readout_s = 0.0;
        };

        struct ImageRecord {
            std::string name;
            int32_t camera_id = 0;
            uint32_t image_id = 0;
            float blur_weight = 1.0f;
            float depth_min_m = 0.0f;
            float depth_max_m = 0.0f;
            // Per-frame residual EV relative to canonical reference_ev (NaN when unavailable/invalid).
            float residual_ev = std::numeric_limits<float>::quiet_NaN();
            std::array<double, 3> rs_rotation{};
            std::array<double, 3> rs_velocity{};
            std::array<double, 3> rs_translation{};
        };

        uint32_t flags = 0;
        uint32_t registered_images = 0;
        uint32_t selected_images = 0;
        uint64_t init_point_count = 0;
        uint64_t geom_point_count = 0;
        std::array<double, 6> cropbox{};
        std::array<double, 3> cropbox_rotation{};
        std::vector<RsCamera> rs_cameras;
        std::vector<ImageRecord> images;
    };

    namespace detail {

        [[nodiscard]] inline uint64_t scene_bundle_fnv1a64(const uint8_t* data, const size_t size) noexcept {
            uint64_t h = 14695981039346656037ULL;
            for (size_t i = 0; i < size; ++i) {
                h ^= static_cast<uint64_t>(data[i]);
                h *= 1099511628211ULL;
            }
            return h;
        }

        template <class T>
        inline void append_pod_le(std::vector<uint8_t>& buf, const T& value) {
            const size_t offset = buf.size();
            buf.resize(offset + sizeof(T));
            std::memcpy(buf.data() + offset, &value, sizeof(T));
        }

        template <class T>
        [[nodiscard]] inline bool read_pod_le(const std::vector<uint8_t>& buf,
                                              size_t& offset,
                                              const size_t limit,
                                              T& out) noexcept {
            if (offset > limit || sizeof(T) > limit - offset) {
                return false;
            }
            std::memcpy(&out, buf.data() + offset, sizeof(T));
            offset += sizeof(T);
            return true;
        }

        [[nodiscard]] inline std::string normalize_bundle_name(std::string s) {
            std::replace(s.begin(), s.end(), '\\', '/');
            return s;
        }

    } // namespace detail

    [[nodiscard]] inline std::expected<SceneBundle, std::string> read_scene_bundle(
        const std::filesystem::path& path) {
        std::error_code ec;
        if (!geosun::splat::core::native_fs::is_regular_file(path, ec)) {
            return std::unexpected("Missing dataset metadata");
        }
        const uint64_t file_bytes = geosun::splat::core::native_fs::file_size(path, ec);
        if (ec || file_bytes < 124 || file_bytes > (256ULL << 20)) {
            return std::unexpected("Invalid dataset metadata size");
        }
        std::ifstream in;
        if (!geosun::splat::core::open_file_for_read(path, std::ios::binary, in)) {
            return std::unexpected("Cannot open dataset metadata");
        }
        std::vector<uint8_t> buf(static_cast<size_t>(file_bytes));
        if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()))) {
            return std::unexpected("Truncated dataset metadata");
        }

        const size_t payload_size = buf.size() - sizeof(uint64_t);
        uint64_t stored_hash = 0;
        std::memcpy(&stored_hash, buf.data() + payload_size, sizeof(uint64_t));
        if (detail::scene_bundle_fnv1a64(buf.data(), payload_size) != stored_hash) {
            return std::unexpected("Dataset metadata checksum mismatch");
        }

        SceneBundle out;
        size_t off = 0;
        uint32_t magic = 0;
        uint32_t version = 0;
        uint32_t rs_camera_count = 0;
        uint32_t image_count = 0;
        if (!detail::read_pod_le(buf, off, payload_size, magic) || magic != SceneBundle::kMagic ||
            !detail::read_pod_le(buf, off, payload_size, version) ||
            version < SceneBundle::kMinSupportedVersion || version > SceneBundle::kVersion ||
            !detail::read_pod_le(buf, off, payload_size, out.flags) ||
            !detail::read_pod_le(buf, off, payload_size, out.registered_images) ||
            !detail::read_pod_le(buf, off, payload_size, out.selected_images) ||
            !detail::read_pod_le(buf, off, payload_size, out.init_point_count) ||
            !detail::read_pod_le(buf, off, payload_size, out.geom_point_count)) {
            return std::unexpected("Corrupt dataset metadata header");
        }
        for (double& v : out.cropbox) {
            if (!detail::read_pod_le(buf, off, payload_size, v) || !std::isfinite(v)) {
                return std::unexpected("Invalid dataset metadata bounds");
            }
        }
        for (double& v : out.cropbox_rotation) {
            if (!detail::read_pod_le(buf, off, payload_size, v) || !std::isfinite(v)) {
                return std::unexpected("Invalid dataset metadata rotation");
            }
        }
        if (!detail::read_pod_le(buf, off, payload_size, rs_camera_count) ||
            !detail::read_pod_le(buf, off, payload_size, image_count) ||
            rs_camera_count > 1024u || image_count > 1000000u) {
            return std::unexpected("Invalid dataset metadata counts");
        }
        if (static_cast<uint64_t>(rs_camera_count) * 12ULL > static_cast<uint64_t>(payload_size - off)) {
            return std::unexpected("Invalid dataset metadata camera table size");
        }

        out.rs_cameras.resize(rs_camera_count);
        for (uint32_t i = 0; i < rs_camera_count; ++i) {
            if (!detail::read_pod_le(buf, off, payload_size, out.rs_cameras[i].camera_id) ||
                !detail::read_pod_le(buf, off, payload_size, out.rs_cameras[i].readout_s) ||
                !std::isfinite(out.rs_cameras[i].readout_s)) {
                return std::unexpected("Invalid dataset metadata camera table");
            }
        }

        const uint64_t min_rec_bytes = (version >= 3u) ? 99ULL : 95ULL;
        if (static_cast<uint64_t>(image_count) * min_rec_bytes > static_cast<uint64_t>(payload_size - off)) {
            return std::unexpected("Invalid dataset metadata image table size");
        }
        out.images.resize(image_count);
        for (uint32_t i = 0; i < image_count; ++i) {
            uint16_t name_len = 0;
            if (!detail::read_pod_le(buf, off, payload_size, name_len) || name_len == 0 || name_len > 4096u ||
                name_len > payload_size - off) {
                return std::unexpected("Invalid dataset metadata image entry");
            }
            auto& rec = out.images[i];
            rec.name.assign(reinterpret_cast<const char*>(buf.data() + off), name_len);
            off += name_len;
            if (!detail::read_pod_le(buf, off, payload_size, rec.camera_id) ||
                !detail::read_pod_le(buf, off, payload_size, rec.image_id) ||
                !detail::read_pod_le(buf, off, payload_size, rec.blur_weight) ||
                !detail::read_pod_le(buf, off, payload_size, rec.depth_min_m) ||
                !detail::read_pod_le(buf, off, payload_size, rec.depth_max_m) ||
                !std::isfinite(rec.blur_weight) || !std::isfinite(rec.depth_min_m) ||
                !std::isfinite(rec.depth_max_m)) {
                return std::unexpected("Invalid dataset metadata image scalars");
            }
            if (version >= 3u) {
                if (!detail::read_pod_le(buf, off, payload_size, rec.residual_ev) ||
                    std::isinf(rec.residual_ev)) {
                    return std::unexpected("Invalid dataset metadata image residual_ev");
                }
            } else {
                rec.residual_ev = std::numeric_limits<float>::quiet_NaN();
            }
            for (double& v : rec.rs_rotation) {
                if (!detail::read_pod_le(buf, off, payload_size, v) || !std::isfinite(v)) {
                    return std::unexpected("Invalid dataset metadata motion");
                }
            }
            for (double& v : rec.rs_velocity) {
                if (!detail::read_pod_le(buf, off, payload_size, v) || !std::isfinite(v)) {
                    return std::unexpected("Invalid dataset metadata motion");
                }
            }
            for (double& v : rec.rs_translation) {
                if (!detail::read_pod_le(buf, off, payload_size, v) || !std::isfinite(v)) {
                    return std::unexpected("Invalid dataset metadata motion");
                }
            }
        }

        if (off != payload_size) {
            return std::unexpected("Dataset metadata size mismatch");
        }
        return out;
    }

    [[nodiscard]] inline std::expected<void, std::string> write_scene_bundle(
        const std::filesystem::path& path,
        const SceneBundle& bundle) {
        if (bundle.rs_cameras.size() > 1024u || bundle.images.size() > 1000000u) {
            return std::unexpected("Dataset metadata exceeds limits");
        }
        std::vector<uint8_t> buf;
        buf.reserve(128 + bundle.rs_cameras.size() * 12 + bundle.images.size() * 128);

        const uint32_t magic = SceneBundle::kMagic;
        const uint32_t version = SceneBundle::kVersion;
        const uint32_t rs_count = static_cast<uint32_t>(bundle.rs_cameras.size());
        const uint32_t img_count = static_cast<uint32_t>(bundle.images.size());
        detail::append_pod_le(buf, magic);
        detail::append_pod_le(buf, version);
        detail::append_pod_le(buf, bundle.flags);
        detail::append_pod_le(buf, bundle.registered_images);
        detail::append_pod_le(buf, bundle.selected_images);
        detail::append_pod_le(buf, bundle.init_point_count);
        detail::append_pod_le(buf, bundle.geom_point_count);
        for (double v : bundle.cropbox) {
            detail::append_pod_le(buf, v);
        }
        for (double v : bundle.cropbox_rotation) {
            detail::append_pod_le(buf, v);
        }
        detail::append_pod_le(buf, rs_count);
        detail::append_pod_le(buf, img_count);

        for (const auto& cam : bundle.rs_cameras) {
            detail::append_pod_le(buf, cam.camera_id);
            detail::append_pod_le(buf, cam.readout_s);
        }

        for (const auto& rec : bundle.images) {
            const std::string name = detail::normalize_bundle_name(rec.name);
            if (name.empty() || name.size() > 4096u) {
                return std::unexpected("Invalid image name for dataset metadata");
            }
            const uint16_t name_len = static_cast<uint16_t>(name.size());
            detail::append_pod_le(buf, name_len);
            const size_t off = buf.size();
            buf.resize(off + name_len);
            std::memcpy(buf.data() + off, name.data(), name_len);
            if (std::isinf(rec.residual_ev)) {
                return std::unexpected("Invalid dataset metadata residual_ev");
            }
            detail::append_pod_le(buf, rec.camera_id);
            detail::append_pod_le(buf, rec.image_id);
            detail::append_pod_le(buf, rec.blur_weight);
            detail::append_pod_le(buf, rec.depth_min_m);
            detail::append_pod_le(buf, rec.depth_max_m);
            detail::append_pod_le(buf, rec.residual_ev);
            for (double v : rec.rs_rotation) {
                detail::append_pod_le(buf, v);
            }
            for (double v : rec.rs_velocity) {
                detail::append_pod_le(buf, v);
            }
            for (double v : rec.rs_translation) {
                detail::append_pod_le(buf, v);
            }
        }

        const uint64_t hash = detail::scene_bundle_fnv1a64(buf.data(), buf.size());
        detail::append_pod_le(buf, hash);

        std::error_code ec;
        if (const auto parent = path.parent_path(); !parent.empty()) {
            geosun::splat::core::native_fs::create_directories(parent, ec);
        }
        std::ofstream out;
        if (!geosun::splat::core::open_file_for_write(path, std::ios::binary | std::ios::trunc, out)) {
            return std::unexpected("Cannot write dataset metadata");
        }
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        out.flush();
        if (!out) {
            return std::unexpected("Failed writing dataset metadata");
        }
        return {};
    }

    [[nodiscard]] std::expected<std::shared_ptr<const SceneBundle>, std::string>
    read_scene_bundle_cached(const std::filesystem::path& path);

    void clear_scene_bundle_cache();

} // namespace geosun::splat::io
