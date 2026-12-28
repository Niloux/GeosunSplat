/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "training/components/global_appearance.hpp"

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "io/atomic_output_path.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <format>
#include <fstream>
#include <limits>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace geosun::splat::training {
    namespace {

        constexpr std::array<uint8_t, 8> kMagic = {'G', 'S', 'A', 'P', '0', '0', '0', '1'};
        constexpr uint32_t kAllKnownFlags =
            GlobalAppearanceBundle::kFlagHasPpisp |
            GlobalAppearanceBundle::kFlagHasBackgroundSh |
            GlobalAppearanceBundle::kFlagBackgroundClosedBlack;

        constexpr size_t kHeaderBytes = 8u + sizeof(uint32_t) + sizeof(uint32_t) + sizeof(uint64_t);
        constexpr size_t kChecksumBytes = sizeof(uint64_t);
        constexpr uint64_t kMaxBundleBytes = 512ULL * 1024ULL * 1024ULL;
        constexpr uint32_t kMaxFrameNames = 10'000'000u;
        constexpr uint32_t kMaxImageNameBytes = 65'536u;

        constexpr uint64_t kFnv1a64OffsetBasis = 14695981039346656037ULL;
        constexpr uint64_t kFnv1a64Prime = 1099511628211ULL;

        [[nodiscard]] std::string normalize_image_name(std::string name) {
            std::replace(name.begin(), name.end(), '\\', '/');
            return name;
        }

        [[nodiscard]] constexpr uint64_t fnv1a_64_update(
            uint64_t hash,
            const std::span<const uint8_t> bytes) noexcept {
            for (const uint8_t byte : bytes) {
                hash ^= static_cast<uint64_t>(byte);
                hash *= kFnv1a64Prime;
            }
            return hash;
        }

        [[nodiscard]] std::array<uint8_t, 4> encode_u32_le(const uint32_t value) noexcept {
            return {
                static_cast<uint8_t>(value & 0xffu),
                static_cast<uint8_t>((value >> 8) & 0xffu),
                static_cast<uint8_t>((value >> 16) & 0xffu),
                static_cast<uint8_t>((value >> 24) & 0xffu),
            };
        }

        [[nodiscard]] std::array<uint8_t, 4> encode_i32_le(const int32_t value) noexcept {
            return encode_u32_le(std::bit_cast<uint32_t>(value));
        }

        [[nodiscard]] std::array<uint8_t, 8> encode_u64_le(const uint64_t value) noexcept {
            std::array<uint8_t, 8> bytes{};
            for (size_t i = 0; i < bytes.size(); ++i) {
                bytes[i] = static_cast<uint8_t>((value >> (i * 8u)) & 0xffu);
            }
            return bytes;
        }

        [[nodiscard]] uint32_t decode_u32_le(const std::span<const uint8_t, 4> bytes) noexcept {
            return static_cast<uint32_t>(bytes[0]) |
                   (static_cast<uint32_t>(bytes[1]) << 8) |
                   (static_cast<uint32_t>(bytes[2]) << 16) |
                   (static_cast<uint32_t>(bytes[3]) << 24);
        }

        [[nodiscard]] int32_t decode_i32_le(const std::span<const uint8_t, 4> bytes) noexcept {
            return std::bit_cast<int32_t>(decode_u32_le(bytes));
        }

        [[nodiscard]] uint64_t decode_u64_le(const std::span<const uint8_t, 8> bytes) noexcept {
            uint64_t value = 0;
            for (size_t i = 0; i < bytes.size(); ++i) {
                value |= static_cast<uint64_t>(bytes[i]) << (i * 8u);
            }
            return value;
        }

        class HashedStreamWriter {
        public:
            explicit HashedStreamWriter(std::ofstream& out) noexcept : out_(out) {}

            [[nodiscard]] bool write_hashed(const std::span<const uint8_t> bytes) {
                if (bytes.empty()) {
                    return out_.good();
                }
                hash_ = fnv1a_64_update(hash_, bytes);
                out_.write(
                    reinterpret_cast<const char*>(bytes.data()),
                    static_cast<std::streamsize>(bytes.size()));
                return out_.good();
            }

            [[nodiscard]] bool write_hashed_u32(const uint32_t value) {
                const auto encoded = encode_u32_le(value);
                return write_hashed(encoded);
            }

            [[nodiscard]] bool write_hashed_i32(const int32_t value) {
                const auto encoded = encode_i32_le(value);
                return write_hashed(encoded);
            }

            [[nodiscard]] bool write_hashed_u64(const uint64_t value) {
                const auto encoded = encode_u64_le(value);
                return write_hashed(encoded);
            }

            [[nodiscard]] bool write_checksum() {
                const auto encoded = encode_u64_le(hash_);
                out_.write(
                    reinterpret_cast<const char*>(encoded.data()),
                    static_cast<std::streamsize>(encoded.size()));
                return out_.good();
            }

        private:
            std::ofstream& out_;
            uint64_t hash_ = kFnv1a64OffsetBasis;
        };

        class ByteReader {
        public:
            explicit ByteReader(const std::span<const uint8_t> data) noexcept : data_(data) {}

            [[nodiscard]] size_t remaining() const noexcept { return data_.size() - offset_; }

            [[nodiscard]] std::expected<std::span<const uint8_t>, std::string> read_bytes(
                const size_t count,
                const std::string_view field) {
                if (count > remaining()) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::load: truncated while reading {} (need {} bytes, {} remaining)",
                        field, count, remaining()));
                }
                const auto slice = data_.subspan(offset_, count);
                offset_ += count;
                return slice;
            }

            [[nodiscard]] std::expected<uint32_t, std::string> read_u32(const std::string_view field) {
                auto bytes = read_bytes(4u, field);
                if (!bytes) {
                    return std::unexpected(bytes.error());
                }
                return decode_u32_le(bytes->first<4>());
            }

            [[nodiscard]] std::expected<int32_t, std::string> read_i32(const std::string_view field) {
                auto bytes = read_bytes(4u, field);
                if (!bytes) {
                    return std::unexpected(bytes.error());
                }
                return decode_i32_le(bytes->first<4>());
            }

            [[nodiscard]] std::expected<uint64_t, std::string> read_u64(const std::string_view field) {
                auto bytes = read_bytes(8u, field);
                if (!bytes) {
                    return std::unexpected(bytes.error());
                }
                return decode_u64_le(bytes->first<8>());
            }

        private:
            std::span<const uint8_t> data_;
            size_t offset_ = 0;
        };

        struct TempFileGuard {
            std::filesystem::path path;
            bool active = true;

            ~TempFileGuard() {
                if (active && !path.empty()) {
                    std::error_code ec;
                    core::native_fs::remove(path, ec);
                }
            }
        };

    } // namespace

    std::expected<GlobalAppearanceBundle, std::string> GlobalAppearanceBundle::capture(
        const PPISP* const ppisp,
        const std::vector<std::pair<int, std::string>>& ppisp_uid_names,
        const BackgroundSH* const background_sh) {
        GlobalAppearanceBundle bundle;

        if (ppisp != nullptr) {
            if (!ppisp->isFinalized()) {
                return std::unexpected("GlobalAppearanceBundle::capture: PPISP is not finalized");
            }

            bundle.ppisp_uid_to_name.reserve(ppisp_uid_names.size());
            std::unordered_set<std::string> seen_names;
            seen_names.reserve(ppisp_uid_names.size());

            for (const auto& [uid, raw_name] : ppisp_uid_names) {
                if (!ppisp->is_known_frame(uid)) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::capture: PPISP frame UID {} is not registered",
                        uid));
                }
                std::string normalized = normalize_image_name(raw_name);
                if (normalized.empty()) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::capture: empty image name for PPISP frame UID {}",
                        uid));
                }
                if (normalized.size() > kMaxImageNameBytes) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::capture: image name for PPISP frame UID {} exceeds {} bytes",
                        uid, kMaxImageNameBytes));
                }
                if (!bundle.ppisp_uid_to_name.emplace(uid, normalized).second) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::capture: duplicate PPISP frame UID {}",
                        uid));
                }
                if (!seen_names.emplace(std::move(normalized)).second) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::capture: duplicate normalized image name '{}'",
                        bundle.ppisp_uid_to_name.at(uid)));
                }
            }

            try {
                std::ostringstream oss(std::ios::binary);
                ppisp->serialize(oss);
                if (!oss) {
                    return std::unexpected("GlobalAppearanceBundle::capture: failed to serialize PPISP state");
                }
                const std::string bytes = oss.str();
                if (bytes.empty()) {
                    return std::unexpected("GlobalAppearanceBundle::capture: serialized PPISP state is empty");
                }
                bundle.ppisp_blob.resize(bytes.size());
                std::memcpy(bundle.ppisp_blob.data(), bytes.data(), bytes.size());
                bundle.has_ppisp = true;
            } catch (const std::exception& e) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::capture: PPISP serialization threw: {}", e.what()));
            }
        }

        if (background_sh != nullptr) {
            try {
                std::ostringstream oss(std::ios::binary);
                background_sh->serialize(oss);
                if (!oss) {
                    return std::unexpected(
                        "GlobalAppearanceBundle::capture: failed to serialize BackgroundSH state");
                }
                const std::string bytes = oss.str();
                if (bytes.empty()) {
                    return std::unexpected(
                        "GlobalAppearanceBundle::capture: serialized BackgroundSH state is empty");
                }
                bundle.background_sh_blob.resize(bytes.size());
                std::memcpy(bundle.background_sh_blob.data(), bytes.data(), bytes.size());
                bundle.has_background_sh = true;
                bundle.background_closed_black = background_sh->is_closed_black();
            } catch (const std::exception& e) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::capture: BackgroundSH serialization threw: {}", e.what()));
            }
        }

        return bundle;
    }

    std::expected<void, std::string> GlobalAppearanceBundle::save_atomic(
        const std::filesystem::path& path) const {
        if (path.empty()) {
            return std::unexpected("GlobalAppearanceBundle::save_atomic: destination path is empty");
        }
        if (has_ppisp && ppisp_blob.empty()) {
            return std::unexpected(
                "GlobalAppearanceBundle::save_atomic: has_ppisp is true but ppisp_blob is empty");
        }
        if (has_background_sh && background_sh_blob.empty()) {
            return std::unexpected(
                "GlobalAppearanceBundle::save_atomic: has_background_sh is true but background_sh_blob is empty");
        }
        if (!has_background_sh && background_closed_black) {
            return std::unexpected(
                "GlobalAppearanceBundle::save_atomic: background_closed_black is true without BackgroundSH");
        }

        std::vector<std::pair<int32_t, std::string>> sorted_names;
        if (has_ppisp) {
            if (ppisp_uid_to_name.size() > kMaxFrameNames) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::save_atomic: frame name count {} exceeds limit {}",
                    ppisp_uid_to_name.size(), kMaxFrameNames));
            }
            sorted_names.reserve(ppisp_uid_to_name.size());
            std::unordered_set<std::string> seen_names;
            seen_names.reserve(ppisp_uid_to_name.size());
            for (const auto& [uid, raw_name] : ppisp_uid_to_name) {
                if constexpr (!std::is_same_v<int, int32_t>) {
                    if (!std::in_range<int32_t>(uid)) {
                        return std::unexpected(std::format(
                            "GlobalAppearanceBundle::save_atomic: PPISP frame UID {} out of int32 range",
                            uid));
                    }
                }
                std::string normalized = normalize_image_name(raw_name);
                if (normalized.empty()) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::save_atomic: empty image name for PPISP frame UID {}",
                        uid));
                }
                if (normalized.size() > kMaxImageNameBytes) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::save_atomic: image name for PPISP frame UID {} exceeds {} bytes",
                        uid, kMaxImageNameBytes));
                }
                if (!seen_names.insert(normalized).second) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::save_atomic: duplicate normalized image name '{}'",
                        normalized));
                }
                sorted_names.emplace_back(static_cast<int32_t>(uid), std::move(normalized));
            }
            std::sort(
                sorted_names.begin(),
                sorted_names.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
        }

        const auto parent = path.parent_path();
        if (!parent.empty()) {
            std::error_code dir_ec;
            core::native_fs::create_directories(parent, dir_ec);
            if (dir_ec) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::save_atomic: failed to create parent directory '{}': {}",
                    core::path_to_utf8(parent), dir_ec.message()));
            }
        }

        const auto temp_path = io::make_atomic_temp_output_path(path);
        TempFileGuard temp_guard{temp_path, true};

        {
            std::ofstream out;
            if (!core::open_file_for_write(temp_path, std::ios::binary | std::ios::trunc, out)) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::save_atomic: failed to open temporary file '{}'",
                    core::path_to_utf8(temp_path)));
            }

            HashedStreamWriter writer(out);

            uint32_t flags = 0u;
            if (has_ppisp) {
                flags |= kFlagHasPpisp;
            }
            if (has_background_sh) {
                flags |= kFlagHasBackgroundSh;
                if (background_closed_black) {
                    flags |= kFlagBackgroundClosedBlack;
                }
            }

            bool ok = writer.write_hashed(kMagic) &&
                      writer.write_hashed_u32(kVersion) &&
                      writer.write_hashed_u32(flags) &&
                      writer.write_hashed_u64(0u);

            if (ok && has_ppisp) {
                ok = writer.write_hashed_u32(static_cast<uint32_t>(sorted_names.size()));
                for (const auto& [uid, name] : sorted_names) {
                    if (!ok) {
                        break;
                    }
                    const auto name_bytes = std::span<const uint8_t>(
                        reinterpret_cast<const uint8_t*>(name.data()), name.size());
                    ok = writer.write_hashed_i32(uid) &&
                         writer.write_hashed_u32(static_cast<uint32_t>(name.size())) &&
                         writer.write_hashed(name_bytes);
                }
                if (ok) {
                    ok = writer.write_hashed_u64(static_cast<uint64_t>(ppisp_blob.size())) &&
                         writer.write_hashed(ppisp_blob);
                }
            }

            if (ok && has_background_sh) {
                ok = writer.write_hashed_u64(static_cast<uint64_t>(background_sh_blob.size())) &&
                     writer.write_hashed(background_sh_blob);
            }

            if (ok) {
                ok = writer.write_checksum();
            }

            out.flush();
            if (!ok || !out) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::save_atomic: failed while writing '{}'",
                    core::path_to_utf8(temp_path)));
            }
            out.close();
            if (out.fail()) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::save_atomic: failed to close '{}'",
                    core::path_to_utf8(temp_path)));
            }
        }

        std::error_code rename_ec;
        core::native_fs::rename(temp_path, path, rename_ec);
        if (rename_ec) {
            return std::unexpected(std::format(
                "GlobalAppearanceBundle::save_atomic: failed to rename '{}' to '{}': {}",
                core::path_to_utf8(temp_path), core::path_to_utf8(path), rename_ec.message()));
        }

        temp_guard.active = false;
        return {};
    }

    std::expected<GlobalAppearanceBundle, std::string> GlobalAppearanceBundle::load(
        const std::filesystem::path& path) {
        if (path.empty()) {
            return std::unexpected("GlobalAppearanceBundle::load: path is empty");
        }

        std::ifstream in;
        if (!core::open_file_for_read(path, std::ios::binary, in)) {
            return std::unexpected(std::format(
                "GlobalAppearanceBundle::load: failed to open '{}'",
                core::path_to_utf8(path)));
        }

        in.seekg(0, std::ios::end);
        const auto end_pos = in.tellg();
        if (!in || end_pos < 0) {
            return std::unexpected(std::format(
                "GlobalAppearanceBundle::load: failed to determine size of '{}'",
                core::path_to_utf8(path)));
        }
        const auto total_bytes = static_cast<uint64_t>(end_pos);
        in.seekg(0, std::ios::beg);
        if (!in) {
            return std::unexpected(std::format(
                "GlobalAppearanceBundle::load: failed to seek to start of '{}'",
                core::path_to_utf8(path)));
        }

        if (total_bytes < kHeaderBytes + kChecksumBytes) {
            return std::unexpected(std::format(
                "GlobalAppearanceBundle::load: '{}' is truncated ({} bytes, minimum {})",
                core::path_to_utf8(path), total_bytes, kHeaderBytes + kChecksumBytes));
        }
        if (total_bytes > kMaxBundleBytes) {
            return std::unexpected(std::format(
                "GlobalAppearanceBundle::load: '{}' size {} exceeds maximum allowed {} bytes",
                core::path_to_utf8(path), total_bytes, kMaxBundleBytes));
        }

        std::vector<uint8_t> raw(static_cast<size_t>(total_bytes));
        in.read(
            reinterpret_cast<char*>(raw.data()),
            static_cast<std::streamsize>(raw.size()));
        const auto bytes_read = in.gcount();
        if (!in || bytes_read < 0 || static_cast<size_t>(bytes_read) != raw.size()) {
            return std::unexpected(std::format(
                "GlobalAppearanceBundle::load: short read on '{}' (expected {} bytes, got {})",
                core::path_to_utf8(path), raw.size(), bytes_read));
        }

        if (std::memcmp(raw.data(), kMagic.data(), kMagic.size()) != 0) {
            return std::unexpected(std::format(
                "GlobalAppearanceBundle::load: invalid magic header in '{}'",
                core::path_to_utf8(path)));
        }

        const size_t payload_bytes = raw.size() - kChecksumBytes;
        const auto raw_span = std::span<const uint8_t>(raw);
        const auto payload_span = raw_span.first(payload_bytes);
        const auto checksum_span = raw_span.last<kChecksumBytes>();
        const uint64_t stored_checksum = decode_u64_le(checksum_span);
        const uint64_t computed_checksum = fnv1a_64_update(kFnv1a64OffsetBasis, payload_span);
        if (computed_checksum != stored_checksum) {
            return std::unexpected(std::format(
                "GlobalAppearanceBundle::load: FNV-1a checksum mismatch in '{}' (expected {:#018x}, computed {:#018x})",
                core::path_to_utf8(path), stored_checksum, computed_checksum));
        }

        ByteReader reader(payload_span);
        if (auto magic_bytes = reader.read_bytes(kMagic.size(), "magic"); !magic_bytes) {
            return std::unexpected(magic_bytes.error());
        }

        const auto version = reader.read_u32("version");
        if (!version) {
            return std::unexpected(version.error());
        }
        if (*version != kVersion) {
            return std::unexpected(std::format(
                "GlobalAppearanceBundle::load: unsupported version {} in '{}' (expected {})",
                *version, core::path_to_utf8(path), kVersion));
        }

        const auto flags = reader.read_u32("flags");
        if (!flags) {
            return std::unexpected(flags.error());
        }
        if ((*flags & ~kAllKnownFlags) != 0u) {
            return std::unexpected(std::format(
                "GlobalAppearanceBundle::load: unknown flag bits {:#x} in '{}'",
                *flags & ~kAllKnownFlags, core::path_to_utf8(path)));
        }

        const auto reserved = reader.read_u64("reserved");
        if (!reserved) {
            return std::unexpected(reserved.error());
        }
        if (*reserved != 0u) {
            return std::unexpected(std::format(
                "GlobalAppearanceBundle::load: non-zero reserved header value {:#x} in '{}'",
                *reserved, core::path_to_utf8(path)));
        }

        GlobalAppearanceBundle bundle;
        bundle.has_ppisp = (*flags & kFlagHasPpisp) != 0u;
        bundle.has_background_sh = (*flags & kFlagHasBackgroundSh) != 0u;
        bundle.background_closed_black = (*flags & kFlagBackgroundClosedBlack) != 0u;

        if (bundle.background_closed_black && !bundle.has_background_sh) {
            return std::unexpected(std::format(
                "GlobalAppearanceBundle::load: kFlagBackgroundClosedBlack set without kFlagHasBackgroundSh in '{}'",
                core::path_to_utf8(path)));
        }

        if (bundle.has_ppisp) {
            const auto num_frame_names = reader.read_u32("ppisp num_frame_names");
            if (!num_frame_names) {
                return std::unexpected(num_frame_names.error());
            }
            if (*num_frame_names > kMaxFrameNames) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::load: ppisp num_frame_names {} exceeds limit {}",
                    *num_frame_names, kMaxFrameNames));
            }
            constexpr uint64_t kMinFrameNameEntryBytes = sizeof(int32_t) + sizeof(uint32_t);
            if (static_cast<uint64_t>(*num_frame_names) * kMinFrameNameEntryBytes > reader.remaining()) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::load: ppisp num_frame_names {} exceeds remaining payload",
                    *num_frame_names));
            }

            bundle.ppisp_uid_to_name.reserve(*num_frame_names);
            std::unordered_set<std::string> seen_names;
            seen_names.reserve(*num_frame_names);

            for (uint32_t i = 0; i < *num_frame_names; ++i) {
                const auto uid = reader.read_i32("ppisp frame uid");
                if (!uid) {
                    return std::unexpected(uid.error());
                }
                const auto name_len = reader.read_u32("ppisp frame name_len");
                if (!name_len) {
                    return std::unexpected(name_len.error());
                }
                if (*name_len == 0u || *name_len > kMaxImageNameBytes) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::load: invalid image name length {} for PPISP frame UID {}",
                        *name_len, *uid));
                }
                const auto name_bytes = reader.read_bytes(*name_len, "ppisp frame name");
                if (!name_bytes) {
                    return std::unexpected(name_bytes.error());
                }
                std::string name(
                    reinterpret_cast<const char*>(name_bytes->data()), name_bytes->size());
                name = normalize_image_name(std::move(name));
                if (!bundle.ppisp_uid_to_name.emplace(static_cast<int>(*uid), name).second) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::load: duplicate PPISP frame UID {} in '{}'",
                        *uid, core::path_to_utf8(path)));
                }
                if (!seen_names.emplace(std::move(name)).second) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::load: duplicate normalized image name '{}' in '{}'",
                        bundle.ppisp_uid_to_name.at(static_cast<int>(*uid)), core::path_to_utf8(path)));
                }
            }

            const auto ppisp_blob_bytes = reader.read_u64("ppisp_blob_bytes");
            if (!ppisp_blob_bytes) {
                return std::unexpected(ppisp_blob_bytes.error());
            }
            if (*ppisp_blob_bytes == 0u || *ppisp_blob_bytes > reader.remaining()) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::load: invalid ppisp_blob_bytes {} ({} remaining)",
                    *ppisp_blob_bytes, reader.remaining()));
            }
            const auto blob_slice = reader.read_bytes(
                static_cast<size_t>(*ppisp_blob_bytes), "ppisp_blob");
            if (!blob_slice) {
                return std::unexpected(blob_slice.error());
            }
            bundle.ppisp_blob.assign(blob_slice->begin(), blob_slice->end());
        }

        if (bundle.has_background_sh) {
            const auto bg_blob_bytes = reader.read_u64("bg_blob_bytes");
            if (!bg_blob_bytes) {
                return std::unexpected(bg_blob_bytes.error());
            }
            if (*bg_blob_bytes == 0u || *bg_blob_bytes > reader.remaining()) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::load: invalid bg_blob_bytes {} ({} remaining)",
                    *bg_blob_bytes, reader.remaining()));
            }
            const auto blob_slice = reader.read_bytes(
                static_cast<size_t>(*bg_blob_bytes), "background_sh_blob");
            if (!blob_slice) {
                return std::unexpected(blob_slice.error());
            }
            bundle.background_sh_blob.assign(blob_slice->begin(), blob_slice->end());
        }

        if (reader.remaining() != 0u) {
            return std::unexpected(std::format(
                "GlobalAppearanceBundle::load: {} unexpected trailing bytes before checksum in '{}'",
                reader.remaining(), core::path_to_utf8(path)));
        }

        return bundle;
    }

    std::expected<std::unique_ptr<PPISP>, std::string> GlobalAppearanceBundle::instantiate_ppisp_for_cameras(
        const int total_iterations,
        const std::vector<std::pair<int, std::string>>& local_uid_names,
        const bool allow_missing_frames) const {
        if (!has_ppisp || ppisp_blob.empty()) {
            return std::unexpected(
                "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: bundle does not contain PPISP state");
        }

        std::unique_ptr<PPISP> ppisp;
        try {
            std::string blob_str(
                reinterpret_cast<const char*>(ppisp_blob.data()), ppisp_blob.size());
            std::istringstream iss(std::move(blob_str), std::ios::binary);
            ppisp = std::make_unique<PPISP>(std::max(1, total_iterations));
            ppisp->deserialize(iss);
            const auto consumed = iss.tellg();
            if (!iss || consumed != std::streampos(static_cast<std::streamoff>(ppisp_blob.size()))) {
                return std::unexpected(
                    "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: PPISP blob length mismatch");
            }
        } catch (const std::exception& e) {
            return std::unexpected(std::format(
                "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: PPISP deserialization failed: {}",
                e.what()));
        }

        // Build reverse lookup: normalized Stage-1 image_name -> Stage-1 PPISP frame UID.
        std::unordered_map<std::string, int> name_to_stage1_uid;
        name_to_stage1_uid.reserve(ppisp_uid_to_name.size());
        for (const auto& [stage1_uid, raw_name] : ppisp_uid_to_name) {
            if (!ppisp->is_known_frame(stage1_uid)) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: bundle frame UID {} is not present in serialized PPISP",
                    stage1_uid));
            }
            std::string normalized = normalize_image_name(raw_name);
            if (normalized.empty()) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: empty bundle image name for Stage-1 UID {}",
                    stage1_uid));
            }
            if (!name_to_stage1_uid.emplace(std::move(normalized), stage1_uid).second) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: duplicate normalized bundle image name for Stage-1 UID {}",
                    stage1_uid));
            }
        }

        // Collect all Stage-1 UIDs currently resident in PPISP::uid_to_frame_idx_.
        std::vector<std::pair<int, float>> stage1_exposures;
        try {
            stage1_exposures = ppisp->frame_exposures_by_uid();
        } catch (const std::exception& e) {
            return std::unexpected(std::format(
                "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: failed to query PPISP frame UIDs: {}",
                e.what()));
        }

        int64_t max_seen_uid = 0;
        for (const auto& entry : stage1_exposures) {
            max_seen_uid = std::max(max_seen_uid, static_cast<int64_t>(entry.first));
        }

        // Match local cameras to Stage-1 UIDs and reserve EVERY local UID (even unmatched ones
        // when allow_missing_frames is true) so parked Stage-1 frames can never collide with them.
        std::unordered_set<int> reserved_uids;
        reserved_uids.reserve(local_uid_names.size() + stage1_exposures.size());
        std::unordered_map<int, int> matched_stage1_to_local;
        matched_stage1_to_local.reserve(local_uid_names.size());

        for (const auto& [local_uid, raw_local_name] : local_uid_names) {
            if (!reserved_uids.insert(local_uid).second) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: duplicate local camera UID {}",
                    local_uid));
            }
            max_seen_uid = std::max(max_seen_uid, static_cast<int64_t>(local_uid));

            const std::string normalized = normalize_image_name(raw_local_name);
            if (normalized.empty()) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: empty image name for local camera UID {}",
                    local_uid));
            }

            const auto it = name_to_stage1_uid.find(normalized);
            if (it == name_to_stage1_uid.end()) {
                if (!allow_missing_frames) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: local camera UID {} ('{}') is missing from bundle",
                        local_uid, normalized));
                }
                continue;
            }

            const int stage1_uid = it->second;
            if (!matched_stage1_to_local.emplace(stage1_uid, local_uid).second) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: multiple local cameras map to Stage-1 image '{}' (UID {})",
                    normalized, stage1_uid));
            }
        }

        // Build a complete bijection on ALL frames in PPISP::uid_to_frame_idx_:
        // - Every matched Stage-1 UID maps to its requested local_uid.
        // - Every unmatched Stage-1 UID maps to a fresh non-colliding synthetic UID outside reserved_uids.
        const size_t unmatched_count = stage1_exposures.size() - matched_stage1_to_local.size();
        constexpr int64_t kSyntheticOffset = 1'000'000LL;
        constexpr int64_t kIntMax = static_cast<int64_t>(std::numeric_limits<int>::max());
        constexpr int64_t kIntMin = static_cast<int64_t>(std::numeric_limits<int>::min());
        int64_t next_high_uid = max_seen_uid + kSyntheticOffset;
        const bool can_use_high_positive =
            next_high_uid >= 0 &&
            next_high_uid <= kIntMax &&
            static_cast<uint64_t>(unmatched_count) <=
                static_cast<uint64_t>(kIntMax - next_high_uid) + 1u;

        int64_t next_neg_uid = -1;
        int64_t next_scan_pos_uid = 0;

        auto allocate_synthetic_uid = [&]() -> std::expected<int, std::string> {
            if (can_use_high_positive) {
                while (next_high_uid <= kIntMax) {
                    const int candidate = static_cast<int>(next_high_uid++);
                    if (reserved_uids.insert(candidate).second) {
                        return candidate;
                    }
                }
            }
            while (next_neg_uid >= kIntMin) {
                const int candidate = static_cast<int>(next_neg_uid--);
                if (reserved_uids.insert(candidate).second) {
                    return candidate;
                }
            }
            while (next_scan_pos_uid <= kIntMax) {
                const int candidate = static_cast<int>(next_scan_pos_uid++);
                if (reserved_uids.insert(candidate).second) {
                    return candidate;
                }
            }
            return std::unexpected(
                "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: exhausted synthetic UID space");
        };

        std::unordered_map<int, int> renamed;
        renamed.reserve(stage1_exposures.size());
        for (const auto& entry : stage1_exposures) {
            const int stage1_uid = entry.first;
            const auto match_it = matched_stage1_to_local.find(stage1_uid);
            if (match_it != matched_stage1_to_local.end()) {
                renamed.emplace(stage1_uid, match_it->second);
            } else {
                auto synthetic = allocate_synthetic_uid();
                if (!synthetic) {
                    return std::unexpected(synthetic.error());
                }
                renamed.emplace(stage1_uid, *synthetic);
            }
        }

        if (!ppisp->rename_frames(renamed)) {
            return std::unexpected(
                "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: PPISP::rename_frames failed due to UID collision");
        }

        return ppisp;
    }

    std::expected<std::unique_ptr<PPISP>, std::string> GlobalAppearanceBundle::instantiate_ppisp_for_cameras(
        const int total_iterations,
        const std::vector<LocalCameraMapping>& local_cameras,
        const bool allow_missing_frames) const {
        if (!has_ppisp || ppisp_blob.empty()) {
            return std::unexpected(
                "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: bundle does not contain PPISP state");
        }

        std::unique_ptr<PPISP> source_ppisp;
        try {
            std::string blob_str(
                reinterpret_cast<const char*>(ppisp_blob.data()), ppisp_blob.size());
            std::istringstream iss(std::move(blob_str), std::ios::binary);
            source_ppisp = std::make_unique<PPISP>(std::max(1, total_iterations));
            source_ppisp->deserialize(iss);
            const auto consumed = iss.tellg();
            if (!iss || consumed != std::streampos(static_cast<std::streamoff>(ppisp_blob.size()))) {
                return std::unexpected(
                    "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: PPISP blob length mismatch");
            }
        } catch (const std::exception& e) {
            return std::unexpected(std::format(
                "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: PPISP deserialization failed: {}",
                e.what()));
        }

        std::unordered_map<std::string, int> name_to_stage1_uid;
        name_to_stage1_uid.reserve(ppisp_uid_to_name.size());
        for (const auto& [stage1_uid, raw_name] : ppisp_uid_to_name) {
            if (!source_ppisp->is_known_frame(stage1_uid)) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: bundle frame UID {} is not present in serialized PPISP",
                    stage1_uid));
            }
            std::string normalized = normalize_image_name(raw_name);
            if (normalized.empty()) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: empty bundle image name for Stage-1 UID {}",
                    stage1_uid));
            }
            if (!name_to_stage1_uid.emplace(std::move(normalized), stage1_uid).second) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: duplicate normalized bundle image name for Stage-1 UID {}",
                    stage1_uid));
            }
        }

        struct MatchedCameraFrame {
            int local_uid = -1;
            int local_camera_id = -1;
            int stage1_uid = -1;
            int stage1_camera_id = -1;
        };

        std::unordered_set<int> seen_local_uids;
        seen_local_uids.reserve(local_cameras.size());
        std::unordered_set<int> seen_stage1_uids;
        seen_stage1_uids.reserve(local_cameras.size());
        std::unordered_map<int, int> local_cam_to_stage1_cam;
        std::vector<MatchedCameraFrame> matched;
        matched.reserve(local_cameras.size());
        std::vector<std::pair<int, std::string>> local_uid_names;
        local_uid_names.reserve(local_cameras.size());
        bool needs_camera_remap = false;

        for (const auto& cam : local_cameras) {
            if (!seen_local_uids.insert(cam.uid).second) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: duplicate local camera UID {}",
                    cam.uid));
            }
            const std::string normalized = normalize_image_name(cam.image_name);
            if (normalized.empty()) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: empty image name for local camera UID {}",
                    cam.uid));
            }
            local_uid_names.emplace_back(cam.uid, cam.image_name);

            const auto it = name_to_stage1_uid.find(normalized);
            if (it == name_to_stage1_uid.end()) {
                if (!allow_missing_frames) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: local camera UID {} ('{}') is missing from bundle",
                        cam.uid, normalized));
                }
                continue;
            }
            const int stage1_uid = it->second;
            if (!seen_stage1_uids.insert(stage1_uid).second) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: multiple local cameras map to Stage-1 image '{}' (UID {})",
                    normalized, stage1_uid));
            }

            const int stage1_cam_id = source_ppisp->camera_for_frame(stage1_uid);
            if (!source_ppisp->is_known_camera(stage1_cam_id)) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: Stage-1 camera_id {} for frame UID {} is unknown in PPISP",
                    stage1_cam_id, stage1_uid));
            }
            const auto [cam_it, inserted] = local_cam_to_stage1_cam.emplace(cam.camera_id, stage1_cam_id);
            if (!inserted && cam_it->second != stage1_cam_id) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: local camera_id {} maps inconsistently to Stage-1 camera_id {} and {}",
                    cam.camera_id, cam_it->second, stage1_cam_id));
            }
            if (!source_ppisp->is_known_camera(cam.camera_id) || stage1_cam_id != cam.camera_id) {
                needs_camera_remap = true;
            }
            matched.push_back({
                .local_uid = cam.uid,
                .local_camera_id = cam.camera_id,
                .stage1_uid = stage1_uid,
                .stage1_camera_id = stage1_cam_id,
            });
        }

        if (!needs_camera_remap || matched.empty()) {
            return instantiate_ppisp_for_cameras(total_iterations, local_uid_names, allow_missing_frames);
        }

        const float* const exp_base = source_ppisp->exposure_params().ptr<float>();
        if (exp_base == nullptr) {
            return std::unexpected(
                "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: deserialized Stage-1 PPISP has invalid exposure parameters");
        }

        auto target = std::make_unique<PPISP>(std::max(1, total_iterations), source_ppisp->get_config());
        std::vector<int> source_frame_indices;
        source_frame_indices.reserve(matched.size());
        for (const auto& entry : matched) {
            const float* const exp_ptr = source_ppisp->frame_exposure_ptr(entry.stage1_uid);
            if (exp_ptr == nullptr || exp_ptr < exp_base) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: cannot resolve Stage-1 frame index for UID {}",
                    entry.stage1_uid));
            }
            const std::ptrdiff_t offset = exp_ptr - exp_base;
            if (offset < 0 || offset >= static_cast<std::ptrdiff_t>(source_ppisp->num_frames())) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: Stage-1 frame index {} out of range [0, {})",
                    offset, source_ppisp->num_frames()));
            }
            target->register_frame(entry.local_uid, entry.local_camera_id);
            source_frame_indices.push_back(static_cast<int>(offset));
        }
        target->finalize();

        const auto ordered_local_cam_ids = target->ordered_camera_ids();
        std::vector<int> source_camera_indices;
        source_camera_indices.reserve(ordered_local_cam_ids.size());
        for (const int local_cam_id : ordered_local_cam_ids) {
            const int stage1_cam_id = local_cam_to_stage1_cam.at(local_cam_id);
            source_camera_indices.push_back(source_ppisp->camera_index(stage1_cam_id));
        }

        if (auto copied = target->copy_inference_weights_from(
                *source_ppisp, source_frame_indices, source_camera_indices);
            !copied) {
            return std::unexpected(std::format(
                "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: failed to copy remapped PPISP weights: {}",
                copied.error()));
        }

        return target;
    }

    std::expected<std::unique_ptr<BackgroundSH>, std::string> GlobalAppearanceBundle::instantiate_background_sh(
        const BackgroundSHConfig& config) const {
        if (!has_background_sh || background_sh_blob.empty()) {
            return std::unexpected(
                "GlobalAppearanceBundle::instantiate_background_sh: bundle does not contain BackgroundSH state");
        }

        try {
            std::string blob_str(
                reinterpret_cast<const char*>(background_sh_blob.data()), background_sh_blob.size());
            std::istringstream iss(std::move(blob_str), std::ios::binary);
            auto record = BackgroundSH::deserialize_record(iss);
            const auto consumed = iss.tellg();
            if (!iss || consumed != std::streampos(static_cast<std::streamoff>(background_sh_blob.size()))) {
                return std::unexpected(
                    "GlobalAppearanceBundle::instantiate_background_sh: BackgroundSH blob length mismatch");
            }

            auto state = BackgroundSH::state_from_record(std::move(record));
            if (background_closed_black) {
                state.closed_black = true;
            }

            auto bg = std::make_unique<BackgroundSH>(state.degree, config);
            bg->adopt(std::move(state));
            return bg;
        } catch (const std::exception& e) {
            return std::unexpected(std::format(
                "GlobalAppearanceBundle::instantiate_background_sh: BackgroundSH deserialization failed: {}",
                e.what()));
        }
    }

} // namespace geosun::splat::training
