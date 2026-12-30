/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "training/components/global_appearance.hpp"

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/tensor/internal/tensor_serialization.hpp"
#include "io/atomic_output_path.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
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
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace geosun::splat::training {
    namespace {

        constexpr std::array<uint8_t, 8> kMagic = {'G', 'S', 'A', 'P', '0', '0', '0', '2'};
        constexpr uint32_t kAllKnownFlags =
            GlobalAppearanceBundle::kFlagHasPpisp |
            GlobalAppearanceBundle::kFlagHasBackgroundSh |
            GlobalAppearanceBundle::kFlagBackgroundClosedBlack |
            GlobalAppearanceBundle::kFlagHasBilateralGrid |
            GlobalAppearanceBundle::kFlagHasCameraLightGrid |
            GlobalAppearanceBundle::kFlagHasCameraVeilingGlare |
            GlobalAppearanceBundle::kFlagBilateralLinearLight;

        constexpr size_t kHeaderBytes = 8u + sizeof(uint32_t) + sizeof(uint32_t) + sizeof(uint64_t);
        constexpr size_t kChecksumBytes = sizeof(uint64_t);
        constexpr uint64_t kMaxBundleBytes = 4ULL * 1024ULL * 1024ULL * 1024ULL; // 4 GiB
        constexpr uint32_t kMaxFrameNames = 10'000'000u;
        constexpr uint32_t kMaxPhysCams = 65'536u;
        constexpr uint32_t kMaxImageNameBytes = 65'536u;
        constexpr int32_t kMaxGridDim = 4096;
        constexpr size_t kStreamSkipBufferBytes = 256u * 1024u;
        constexpr uint64_t kMinStringRecordBytes = sizeof(uint32_t) + 1u; // length(u32) + >=1 char

        constexpr uint64_t kFnv1a64OffsetBasis = 14695981039346656037ULL;
        constexpr uint64_t kFnv1a64Prime = 1099511628211ULL;

        [[nodiscard]] std::string normalize_image_name(std::string name) {
            std::replace(name.begin(), name.end(), '\\', '/');
            return name;
        }

        [[nodiscard]] constexpr std::optional<uint64_t> checked_mul_u64(
            const uint64_t a, const uint64_t b) noexcept {
            if (a == 0u || b == 0u) {
                return uint64_t{0};
            }
            if (a > std::numeric_limits<uint64_t>::max() / b) {
                return std::nullopt;
            }
            return a * b;
        }

        [[nodiscard]] constexpr std::optional<uint64_t> checked_add_u64(
            const uint64_t a, const uint64_t b) noexcept {
            if (a > std::numeric_limits<uint64_t>::max() - b) {
                return std::nullopt;
            }
            return a + b;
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

        // Exact software IEEE-754 binary16 round-to-nearest-even encoder:
        // - NaN -> canonical qNaN (0x7E00)
        // - +-Inf -> +-Inf (sign | 0x7C00)
        // - finite overflow beyond +-65504 -> saturates to +-65504 (sign | 0x7BFF)
        [[nodiscard]] uint16_t float32_to_fp16(float value) noexcept {
            const uint32_t raw_bits = std::bit_cast<uint32_t>(value);
            const uint32_t sign = (raw_bits >> 16) & 0x8000u;
            if (std::isnan(value)) {
                return 0x7E00u;
            }
            if (std::isinf(value)) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
            value = std::clamp(value, -65504.0f, 65504.0f);
            const uint32_t bits = std::bit_cast<uint32_t>(value);
            const uint32_t abs_bits = bits & 0x7FFFFFFFu;
            if (abs_bits == 0u) {
                return static_cast<uint16_t>(sign);
            }
            const int32_t exp = static_cast<int32_t>((abs_bits >> 23) & 0xFFu) - 127;
            const uint32_t mant = abs_bits & 0x007FFFFFu;
            if (exp < -25) {
                return static_cast<uint16_t>(sign);
            }
            if (exp <= -15) {
                const uint32_t sig = mant | 0x00800000u;
                const uint32_t shift = static_cast<uint32_t>(-1 - exp); // [14, 24]
                const uint32_t q = sig >> shift;
                const uint32_t rem_mask = (uint32_t{1} << shift) - 1u;
                const uint32_t rem = sig & rem_mask;
                const uint32_t half = uint32_t{1} << (shift - 1u);
                const uint32_t rounded = q + ((rem > half || (rem == half && (q & 1u) != 0u)) ? 1u : 0u);
                return static_cast<uint16_t>(sign | rounded);
            }
            uint32_t exp_h = static_cast<uint32_t>(exp + 15);
            uint32_t q = mant >> 13;
            const uint32_t rem = mant & 0x1FFFu;
            if (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0u)) {
                ++q;
                if (q == 0x400u) {
                    q = 0u;
                    ++exp_h;
                }
            }
            if (exp_h >= 31u) {
                return static_cast<uint16_t>(sign | 0x7BFFu);
            }
            return static_cast<uint16_t>(sign | (exp_h << 10) | q);
        }

        [[nodiscard]] float fp16_to_float32(const uint16_t h) noexcept {
            const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
            const uint32_t exp_h = (h >> 10) & 0x1Fu;
            const uint32_t mant_h = h & 0x03FFu;
            if (exp_h == 0u) {
                if (mant_h == 0u) {
                    return std::bit_cast<float>(sign);
                }
                int32_t exp = -14;
                uint32_t m = mant_h;
                while ((m & 0x0400u) == 0u) {
                    m <<= 1;
                    --exp;
                }
                m &= 0x03FFu;
                const uint32_t exp_f = static_cast<uint32_t>(exp + 127);
                return std::bit_cast<float>(sign | (exp_f << 23) | (m << 13));
            }
            if (exp_h == 31u) {
                return std::bit_cast<float>(sign | 0x7F800000u | (mant_h << 13));
            }
            const uint32_t exp_f = exp_h + (127u - 15u);
            return std::bit_cast<float>(sign | (exp_f << 23) | (mant_h << 13));
        }

        [[maybe_unused]] [[nodiscard]] std::array<uint8_t, 2> encode_u16_le(const uint16_t value) noexcept {
            return {
                static_cast<uint8_t>(value & 0xffu),
                static_cast<uint8_t>((value >> 8) & 0xffu),
            };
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

        [[nodiscard]] std::array<uint8_t, 4> encode_f32_le(const float value) noexcept {
            return encode_u32_le(std::bit_cast<uint32_t>(value));
        }

        [[nodiscard]] std::array<uint8_t, 8> encode_u64_le(const uint64_t value) noexcept {
            std::array<uint8_t, 8> bytes{};
            for (size_t i = 0; i < bytes.size(); ++i) {
                bytes[i] = static_cast<uint8_t>((value >> (i * 8u)) & 0xffu);
            }
            return bytes;
        }

        [[nodiscard]] uint16_t decode_u16_le(const uint8_t* bytes) noexcept {
            return static_cast<uint16_t>(
                static_cast<uint32_t>(bytes[0]) | (static_cast<uint32_t>(bytes[1]) << 8));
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

        [[nodiscard]] float decode_f32_le(const std::span<const uint8_t, 4> bytes) noexcept {
            return std::bit_cast<float>(decode_u32_le(bytes));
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
                return write_hashed(encode_u32_le(value));
            }

            [[nodiscard]] bool write_hashed_i32(const int32_t value) {
                return write_hashed(encode_i32_le(value));
            }

            [[nodiscard]] bool write_hashed_f32(const float value) {
                return write_hashed(encode_f32_le(value));
            }

            [[nodiscard]] bool write_hashed_u64(const uint64_t value) {
                return write_hashed(encode_u64_le(value));
            }

            [[nodiscard]] bool write_hashed_string(const std::string_view text) {
                const auto bytes = std::span<const uint8_t>(
                    reinterpret_cast<const uint8_t*>(text.data()), text.size());
                return write_hashed_u32(static_cast<uint32_t>(text.size())) &&
                       write_hashed(bytes);
            }

            [[nodiscard]] bool write_hashed_u16_span(const std::span<const uint16_t> values) {
                if constexpr (std::endian::native == std::endian::little) {
                    return write_hashed(std::span<const uint8_t>(
                        reinterpret_cast<const uint8_t*>(values.data()),
                        values.size() * sizeof(uint16_t)));
                } else {
                    for (const uint16_t v : values) {
                        if (!write_hashed(encode_u16_le(v))) {
                            return false;
                        }
                    }
                    return true;
                }
            }

            [[nodiscard]] bool write_hashed_f32_span(const std::span<const float> values) {
                if constexpr (std::endian::native == std::endian::little) {
                    return write_hashed(std::span<const uint8_t>(
                        reinterpret_cast<const uint8_t*>(values.data()),
                        values.size() * sizeof(float)));
                } else {
                    for (const float v : values) {
                        if (!write_hashed(encode_f32_le(v))) {
                            return false;
                        }
                    }
                    return true;
                }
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

        // Incremental streaming reader that updates FNV-1a 64-bit on every payload byte read
        // or skipped, keeping host memory strictly bounded regardless of bundle size.
        class HashedStreamReader {
        public:
            HashedStreamReader(std::ifstream& in, const uint64_t payload_bytes, std::string path_utf8)
                : in_(in), payload_bytes_(payload_bytes), path_utf8_(std::move(path_utf8)) {}

            [[nodiscard]] uint64_t remaining() const noexcept { return payload_bytes_ - offset_; }
            [[nodiscard]] const std::string& path_utf8() const noexcept { return path_utf8_; }

            [[nodiscard]] std::expected<void, std::string> check_min_bytes(
                const uint64_t count,
                const uint64_t min_bytes_per_entry,
                const std::string_view field) const {
                const auto required = checked_mul_u64(count, min_bytes_per_entry);
                if (!required || *required > remaining()) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle: truncated or oversized {} in '{}' (count={}, min_entry={} B, remaining={} B)",
                        field, path_utf8_, count, min_bytes_per_entry, remaining()));
                }
                return {};
            }

            [[nodiscard]] std::expected<void, std::string> read_exact(
                uint8_t* dst,
                const size_t count,
                const std::string_view field) {
                if (count > remaining()) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle: truncated while reading {} in '{}' (need {} bytes, {} remaining)",
                        field, path_utf8_, count, remaining()));
                }
                if (count == 0u) {
                    return {};
                }
                in_.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(count));
                const auto got = in_.gcount();
                if (!in_ || got < 0 || static_cast<size_t>(got) != count) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle: short read on {} in '{}' (expected {} bytes, got {})",
                        field, path_utf8_, count, got));
                }
                hash_ = fnv1a_64_update(hash_, std::span<const uint8_t>(dst, count));
                offset_ += static_cast<uint64_t>(count);
                return {};
            }

            [[nodiscard]] std::expected<void, std::string> skip_hashed(
                uint64_t count,
                const std::string_view field) {
                if (count > remaining()) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle: truncated while skipping {} in '{}' (need {} bytes, {} remaining)",
                        field, path_utf8_, count, remaining()));
                }
                if (count == 0u) {
                    return {};
                }
                if (skip_buf_.empty()) {
                    skip_buf_.resize(kStreamSkipBufferBytes);
                }
                while (count > 0u) {
                    const size_t chunk = static_cast<size_t>(std::min<uint64_t>(count, skip_buf_.size()));
                    if (auto r = read_exact(skip_buf_.data(), chunk, field); !r) {
                        return r;
                    }
                    count -= static_cast<uint64_t>(chunk);
                }
                return {};
            }

            [[nodiscard]] std::expected<uint32_t, std::string> read_u32(const std::string_view field) {
                std::array<uint8_t, 4> buf{};
                if (auto r = read_exact(buf.data(), buf.size(), field); !r) {
                    return std::unexpected(r.error());
                }
                return decode_u32_le(buf);
            }

            [[nodiscard]] std::expected<int32_t, std::string> read_i32(const std::string_view field) {
                std::array<uint8_t, 4> buf{};
                if (auto r = read_exact(buf.data(), buf.size(), field); !r) {
                    return std::unexpected(r.error());
                }
                return decode_i32_le(buf);
            }

            [[nodiscard]] std::expected<float, std::string> read_f32(const std::string_view field) {
                std::array<uint8_t, 4> buf{};
                if (auto r = read_exact(buf.data(), buf.size(), field); !r) {
                    return std::unexpected(r.error());
                }
                return decode_f32_le(buf);
            }

            [[nodiscard]] std::expected<uint64_t, std::string> read_u64(const std::string_view field) {
                std::array<uint8_t, 8> buf{};
                if (auto r = read_exact(buf.data(), buf.size(), field); !r) {
                    return std::unexpected(r.error());
                }
                return decode_u64_le(buf);
            }

            [[nodiscard]] std::expected<std::string, std::string> read_string(const std::string_view field) {
                const auto len = read_u32(field);
                if (!len) {
                    return std::unexpected(len.error());
                }
                if (*len == 0u || *len > kMaxImageNameBytes || *len > remaining()) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle: invalid string length {} for {} in '{}'",
                        *len, field, path_utf8_));
                }
                std::string out(static_cast<size_t>(*len), '\0');
                if (auto r = read_exact(reinterpret_cast<uint8_t*>(out.data()), out.size(), field); !r) {
                    return std::unexpected(r.error());
                }
                return out;
            }

            [[nodiscard]] std::expected<void, std::string> read_f32_array(
                float* dst,
                const size_t count,
                const std::string_view field) {
                const auto byte_count = checked_mul_u64(static_cast<uint64_t>(count), sizeof(float));
                if (!byte_count || *byte_count > remaining()) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle: truncated f32 array for {} in '{}'", field, path_utf8_));
                }
                if constexpr (std::endian::native == std::endian::little) {
                    return read_exact(
                        reinterpret_cast<uint8_t*>(dst), static_cast<size_t>(*byte_count), field);
                } else {
                    for (size_t i = 0; i < count; ++i) {
                        auto v = read_f32(field);
                        if (!v) {
                            return std::unexpected(v.error());
                        }
                        dst[i] = *v;
                    }
                    return {};
                }
            }

            [[nodiscard]] std::expected<void, std::string> verify_eof_and_checksum() {
                if (remaining() != 0u) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle: {} unexpected trailing bytes before checksum in '{}'",
                        remaining(), path_utf8_));
                }
                std::array<uint8_t, kChecksumBytes> footer{};
                in_.read(reinterpret_cast<char*>(footer.data()), static_cast<std::streamsize>(footer.size()));
                const auto got = in_.gcount();
                if (!in_ || got != static_cast<std::streamsize>(kChecksumBytes)) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle: truncated footer checksum in '{}'",
                        path_utf8_));
                }
                const uint64_t stored = decode_u64_le(footer);
                if (stored != hash_) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle: FNV-1a checksum mismatch in '{}' (expected {:#018x}, computed {:#018x})",
                        path_utf8_, stored, hash_));
                }
                return {};
            }

        private:
            std::ifstream& in_;
            uint64_t payload_bytes_ = 0;
            uint64_t offset_ = 0;
            uint64_t hash_ = kFnv1a64OffsetBasis;
            std::string path_utf8_;
            std::vector<uint8_t> skip_buf_;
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

        template <typename WriteSectionsFn>
        [[nodiscard]] std::expected<void, std::string> write_bundle_atomic(
            const std::filesystem::path& path,
            const uint32_t flags,
            const std::string_view op_name,
            WriteSectionsFn&& write_sections) {
            if (path.empty()) {
                return std::unexpected(std::format("{}: destination path is empty", op_name));
            }
            const auto parent = path.parent_path();
            if (!parent.empty()) {
                std::error_code dir_ec;
                core::native_fs::create_directories(parent, dir_ec);
                if (dir_ec) {
                    return std::unexpected(std::format(
                        "{}: failed to create parent directory '{}': {}",
                        op_name, core::path_to_utf8(parent), dir_ec.message()));
                }
            }

            const auto temp_path = io::make_atomic_temp_output_path(path);
            TempFileGuard temp_guard{temp_path, true};

            {
                std::ofstream out;
                if (!core::open_file_for_write(temp_path, std::ios::binary | std::ios::trunc, out)) {
                    return std::unexpected(std::format(
                        "{}: failed to open temporary file '{}'",
                        op_name, core::path_to_utf8(temp_path)));
                }

                HashedStreamWriter writer(out);
                if (!(writer.write_hashed(kMagic) &&
                      writer.write_hashed_u32(GlobalAppearanceBundle::kVersion) &&
                      writer.write_hashed_u32(flags) &&
                      writer.write_hashed_u64(0u))) {
                    return std::unexpected(std::format(
                        "{}: failed while writing header to '{}'",
                        op_name, core::path_to_utf8(temp_path)));
                }

                if (auto res = write_sections(writer); !res) {
                    return res;
                }

                if (!writer.write_checksum()) {
                    return std::unexpected(std::format(
                        "{}: failed while writing checksum to '{}'",
                        op_name, core::path_to_utf8(temp_path)));
                }

                out.flush();
                if (!out) {
                    return std::unexpected(std::format(
                        "{}: failed while flushing '{}'",
                        op_name, core::path_to_utf8(temp_path)));
                }
                out.close();
                if (out.fail()) {
                    return std::unexpected(std::format(
                        "{}: failed to close '{}'",
                        op_name, core::path_to_utf8(temp_path)));
                }
            }

            std::error_code rename_ec;
            core::native_fs::rename(temp_path, path, rename_ec);
            if (rename_ec) {
                return std::unexpected(std::format(
                    "{}: failed to rename '{}' to '{}': {}",
                    op_name, core::path_to_utf8(temp_path), core::path_to_utf8(path), rename_ec.message()));
            }

            temp_guard.active = false;
            return {};
        }

        [[nodiscard]] bool write_ppisp_section(
            HashedStreamWriter& writer,
            const std::vector<std::pair<int32_t, std::string>>& sorted_names,
            const std::vector<uint8_t>& ppisp_blob) {
            if (!writer.write_hashed_u32(static_cast<uint32_t>(sorted_names.size()))) {
                return false;
            }
            for (const auto& [uid, name] : sorted_names) {
                if (!writer.write_hashed_i32(uid) || !writer.write_hashed_string(name)) {
                    return false;
                }
            }
            return writer.write_hashed_u64(static_cast<uint64_t>(ppisp_blob.size())) &&
                   writer.write_hashed(ppisp_blob);
        }

        [[nodiscard]] bool write_bg_section(
            HashedStreamWriter& writer,
            const std::vector<uint8_t>& bg_blob) {
            return writer.write_hashed_u64(static_cast<uint64_t>(bg_blob.size())) &&
                   writer.write_hashed(bg_blob);
        }

        [[nodiscard]] std::expected<std::pair<std::ifstream, uint64_t>, std::string> open_bundle_stream(
            const std::filesystem::path& path) {
            if (path.empty()) {
                return std::unexpected("GlobalAppearanceBundle: path is empty");
            }
            std::ifstream in;
            if (!core::open_file_for_read(path, std::ios::binary, in)) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle: failed to open '{}'",
                    core::path_to_utf8(path)));
            }
            in.seekg(0, std::ios::end);
            const auto end_pos = in.tellg();
            if (!in || end_pos < 0) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle: failed to determine size of '{}'",
                    core::path_to_utf8(path)));
            }
            const auto total_bytes = static_cast<uint64_t>(end_pos);
            in.seekg(0, std::ios::beg);
            if (!in) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle: failed to seek to start of '{}'",
                    core::path_to_utf8(path)));
            }
            if (total_bytes < kHeaderBytes + kChecksumBytes) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle: '{}' is truncated ({} bytes, minimum {})",
                    core::path_to_utf8(path), total_bytes, kHeaderBytes + kChecksumBytes));
            }
            if (total_bytes > kMaxBundleBytes) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle: '{}' size {} exceeds maximum allowed {} bytes",
                    core::path_to_utf8(path), total_bytes, kMaxBundleBytes));
            }
            return std::make_pair(std::move(in), total_bytes - kChecksumBytes);
        }

        struct ParsedHeader {
            uint32_t flags = 0;

            [[nodiscard]] bool has_ppisp() const noexcept {
                return (flags & GlobalAppearanceBundle::kFlagHasPpisp) != 0u;
            }
            [[nodiscard]] bool has_bg() const noexcept {
                return (flags & GlobalAppearanceBundle::kFlagHasBackgroundSh) != 0u;
            }
            [[nodiscard]] bool bg_closed() const noexcept {
                return (flags & GlobalAppearanceBundle::kFlagBackgroundClosedBlack) != 0u;
            }
            [[nodiscard]] bool has_bilat() const noexcept {
                return (flags & GlobalAppearanceBundle::kFlagHasBilateralGrid) != 0u;
            }
            [[nodiscard]] bool has_cam_light() const noexcept {
                return (flags & GlobalAppearanceBundle::kFlagHasCameraLightGrid) != 0u;
            }
            [[nodiscard]] bool has_glare() const noexcept {
                return (flags & GlobalAppearanceBundle::kFlagHasCameraVeilingGlare) != 0u;
            }
        };

        [[nodiscard]] std::expected<ParsedHeader, std::string> read_and_validate_header(
            HashedStreamReader& reader,
            const std::filesystem::path& path) {
            std::array<uint8_t, 8> magic{};
            if (auto r = reader.read_exact(magic.data(), magic.size(), "magic"); !r) {
                return std::unexpected(r.error());
            }
            if (magic != kMagic) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle: invalid or legacy magic header in '{}' (expected GSAP0002)",
                    core::path_to_utf8(path)));
            }
            const auto version = reader.read_u32("version");
            if (!version) {
                return std::unexpected(version.error());
            }
            if (*version != GlobalAppearanceBundle::kVersion) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle: unsupported version {} in '{}' (expected {})",
                    *version, core::path_to_utf8(path), GlobalAppearanceBundle::kVersion));
            }
            const auto flags = reader.read_u32("flags");
            if (!flags) {
                return std::unexpected(flags.error());
            }
            if ((*flags & ~kAllKnownFlags) != 0u) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle: unknown flag bits {:#x} in '{}'",
                    *flags & ~kAllKnownFlags, core::path_to_utf8(path)));
            }
            const auto reserved = reader.read_u64("reserved");
            if (!reserved) {
                return std::unexpected(reserved.error());
            }
            if (*reserved != 0u) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle: non-zero reserved header value {:#x} in '{}'",
                    *reserved, core::path_to_utf8(path)));
            }
            const ParsedHeader hdr{.flags = *flags};
            if (hdr.bg_closed() && !hdr.has_bg()) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle: kFlagBackgroundClosedBlack set without kFlagHasBackgroundSh in '{}'",
                    core::path_to_utf8(path)));
            }
            return hdr;
        }

        [[nodiscard]] std::expected<size_t, std::string> validated_slice_elements(
            const int32_t w,
            const int32_t h,
            const int32_t l,
            const int32_t c,
            const std::string_view label) {
            if (w <= 0 || w > kMaxGridDim || h <= 0 || h > kMaxGridDim ||
                l <= 0 || l > kMaxGridDim ||
                c != bilateral_grid_channel_count(BilateralGridParameterization::ExposureChroma)) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle: invalid {} grid dims {}x{}x{} C={}",
                    label, w, h, l, c));
            }
            const uint64_t elems = static_cast<uint64_t>(c) * static_cast<uint64_t>(l) *
                                   static_cast<uint64_t>(h) * static_cast<uint64_t>(w);
            if (elems > core::MAX_SERIALIZED_TENSOR_BYTES / sizeof(float) ||
                elems > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle: {} slice element count out of bounds", label));
            }
            return static_cast<size_t>(elems);
        }

        [[nodiscard]] std::expected<size_t, std::string> validated_glare_slice_elements(
            const int32_t h,
            const int32_t w) {
            if (h <= 0 || h > kMaxGridDim || w <= 0 || w > kMaxGridDim) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle: invalid CameraVeilingGlare dims {}x{}", h, w));
            }
            const uint64_t elems = uint64_t{3} * static_cast<uint64_t>(h) * static_cast<uint64_t>(w);
            if (elems > core::MAX_SERIALIZED_TENSOR_BYTES / sizeof(float) ||
                elems > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
                return std::unexpected("GlobalAppearanceBundle: CameraVeilingGlare slice element count out of bounds");
            }
            return static_cast<size_t>(elems);
        }

        [[nodiscard]] std::expected<std::vector<float>, std::string> read_shared_offset_cpu(
            const BilateralGrid& grid) {
            const auto& off = grid.shared_offset();
            const int c = grid.channels();
            std::vector<float> result(static_cast<size_t>(c), 0.0f);
            if (off.is_valid() && off.numel() >= static_cast<size_t>(c)) {
                const auto off_cpu = off.cpu().contiguous();
                const float* p = off_cpu.ptr<float>();
                for (int i = 0; i < c; ++i) {
                    if (!std::isfinite(p[i])) {
                        return std::unexpected("GlobalAppearanceBundle: non-finite BilateralGrid shared_offset");
                    }
                    result[static_cast<size_t>(i)] = p[i];
                }
            }
            return result;
        }

        [[nodiscard]] bool valid_depth_bounds(const GlobalDepthBounds& b) noexcept {
            return std::isfinite(b.log_lo) && std::isfinite(b.log_hi) &&
                   std::isfinite(b.max_d) && b.log_hi > b.log_lo && b.max_d > 0.0f;
        }

        // Single-pass PPISP deserialization & frame-name validation (never deserializes twice).
        struct DeserializedPpisp {
            std::unique_ptr<PPISP> ppisp;
            std::unordered_map<std::string, int> name_to_stage1_uid;
        };

        [[nodiscard]] std::expected<DeserializedPpisp, std::string> deserialize_and_validate_ppisp(
            const std::vector<uint8_t>& ppisp_blob,
            const std::unordered_map<int, std::string>& ppisp_uid_to_name,
            const int total_iterations) {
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

            return DeserializedPpisp{
                .ppisp = std::move(ppisp),
                .name_to_stage1_uid = std::move(name_to_stage1_uid),
            };
        }

        [[nodiscard]] std::expected<void, std::string> rename_ppisp_uids_in_place(
            PPISP& ppisp,
            const std::unordered_map<std::string, int>& name_to_stage1_uid,
            const std::vector<std::pair<int, std::string>>& local_uid_names,
            const bool allow_missing_frames) {
            std::vector<std::pair<int, float>> stage1_exposures;
            try {
                stage1_exposures = ppisp.frame_exposures_by_uid();
            } catch (const std::exception& e) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: failed to query PPISP frame UIDs: {}",
                    e.what()));
            }

            int64_t max_seen_uid = 0;
            for (const auto& entry : stage1_exposures) {
                max_seen_uid = std::max(max_seen_uid, static_cast<int64_t>(entry.first));
            }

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

            if (!ppisp.rename_frames(renamed)) {
                return std::unexpected(
                    "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: PPISP::rename_frames failed due to UID collision");
            }
            return {};
        }

        struct PpispInstantiateResult {
            std::unique_ptr<PPISP> ppisp;
            std::unordered_map<int, int> local_cam_to_stage1_cam;
        };

        [[nodiscard]] std::expected<PpispInstantiateResult, std::string> instantiate_ppisp_with_camera_map(
            const std::vector<uint8_t>& ppisp_blob,
            const std::unordered_map<int, std::string>& ppisp_uid_to_name,
            const int total_iterations,
            const std::vector<GlobalAppearanceBundle::LocalCameraMapping>& local_cameras,
            const bool allow_missing_frames,
            const bool need_ppisp_instance) {
            auto parsed = deserialize_and_validate_ppisp(ppisp_blob, ppisp_uid_to_name, total_iterations);
            if (!parsed) {
                return std::unexpected(parsed.error());
            }
            auto& source_ppisp = parsed->ppisp;
            const auto& name_to_stage1_uid = parsed->name_to_stage1_uid;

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

            if (!need_ppisp_instance) {
                return PpispInstantiateResult{
                    .ppisp = nullptr,
                    .local_cam_to_stage1_cam = std::move(local_cam_to_stage1_cam),
                };
            }

            if (!needs_camera_remap || matched.empty()) {
                if (auto r = rename_ppisp_uids_in_place(
                        *source_ppisp, name_to_stage1_uid, local_uid_names, allow_missing_frames);
                    !r) {
                    return std::unexpected(r.error());
                }
                return PpispInstantiateResult{
                    .ppisp = std::move(source_ppisp),
                    .local_cam_to_stage1_cam = std::move(local_cam_to_stage1_cam),
                };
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

            return PpispInstantiateResult{
                .ppisp = std::move(target),
                .local_cam_to_stage1_cam = std::move(local_cam_to_stage1_cam),
            };
        }

        [[nodiscard]] std::expected<std::unique_ptr<BackgroundSH>, std::string> instantiate_bg_from_blob(
            const std::vector<uint8_t>& bg_blob,
            const bool background_closed_black,
            const BackgroundSHConfig& config) {
            try {
                std::string blob_str(
                    reinterpret_cast<const char*>(bg_blob.data()), bg_blob.size());
                std::istringstream iss(std::move(blob_str), std::ios::binary);
                auto record = BackgroundSH::deserialize_record(iss);
                const auto consumed = iss.tellg();
                if (!iss || consumed != std::streampos(static_cast<std::streamoff>(bg_blob.size()))) {
                    return std::unexpected(
                        "GlobalAppearanceBundle: BackgroundSH blob length mismatch");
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
                    "GlobalAppearanceBundle: BackgroundSH deserialization failed: {}",
                    e.what()));
            }
        }

        // Shared physical-camera FP32 slice reader for both CameraLightGrid and CameraVeilingGlare.
        // Validates count * (4 + slice_bytes) <= reader.remaining(), duplicate camera_ids, and
        // finiteness in one place. When `retain_slices` is false, streams/skips with O(1) memory.
        struct PhysCamSliceTable {
            std::vector<int> camera_ids;
            std::unordered_map<int, std::vector<float>> slices_by_stage1_cam;
            std::vector<float> packed_slices_fp32; // populated only when pack_contiguous == true
        };

        [[nodiscard]] std::expected<PhysCamSliceTable, std::string> read_phys_cam_slices_section(
            HashedStreamReader& reader,
            const uint32_t n_cams,
            const size_t slice_elems,
            const bool retain_by_id,
            const bool pack_contiguous,
            const std::string_view label) {
            if (n_cams == 0u || n_cams > kMaxPhysCams) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle: invalid {} num_phys_cams {}", label, n_cams));
            }
            const auto slice_bytes_opt = checked_mul_u64(static_cast<uint64_t>(slice_elems), sizeof(float));
            const auto entry_bytes_opt = slice_bytes_opt
                                             ? checked_add_u64(sizeof(int32_t), *slice_bytes_opt)
                                             : std::nullopt;
            if (!entry_bytes_opt) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle: {} slice byte size overflows", label));
            }
            if (auto ok = reader.check_min_bytes(n_cams, *entry_bytes_opt, label); !ok) {
                return std::unexpected(ok.error());
            }

            PhysCamSliceTable table;
            if (pack_contiguous) {
                const auto total_elems = checked_mul_u64(n_cams, static_cast<uint64_t>(slice_elems));
                const auto total_bytes = total_elems ? checked_mul_u64(*total_elems, sizeof(float)) : std::nullopt;
                if (!total_bytes || *total_bytes > kMaxBundleBytes) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle: {} total buffer size exceeds limit", label));
                }
                table.camera_ids.reserve(n_cams);
                table.packed_slices_fp32.resize(static_cast<size_t>(*total_elems));
            } else if (retain_by_id) {
                table.camera_ids.reserve(n_cams);
                table.slices_by_stage1_cam.reserve(n_cams);
            }

            std::unordered_set<int> seen_cam_ids;
            seen_cam_ids.reserve(n_cams);
            std::vector<float> tmp_slice;
            if (retain_by_id && !pack_contiguous) {
                tmp_slice.resize(slice_elems);
            }

            for (uint32_t i = 0; i < n_cams; ++i) {
                const auto cid = reader.read_i32(label);
                if (!cid) return std::unexpected(cid.error());
                const int s1_cid = static_cast<int>(*cid);
                if (!seen_cam_ids.insert(s1_cid).second) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle: duplicate {} camera_id {}", label, s1_cid));
                }
                if (pack_contiguous) {
                    table.camera_ids.push_back(s1_cid);
                    float* dst = table.packed_slices_fp32.data() + static_cast<size_t>(i) * slice_elems;
                    if (auto r = reader.read_f32_array(dst, slice_elems, label); !r) {
                        return std::unexpected(r.error());
                    }
                    for (size_t k = 0; k < slice_elems; ++k) {
                        if (!std::isfinite(dst[k])) {
                            return std::unexpected(std::format(
                                "GlobalAppearanceBundle: non-finite {} value for camera_id {}", label, s1_cid));
                        }
                    }
                } else if (retain_by_id) {
                    if (auto r = reader.read_f32_array(tmp_slice.data(), slice_elems, label); !r) {
                        return std::unexpected(r.error());
                    }
                    for (const float v : tmp_slice) {
                        if (!std::isfinite(v)) {
                            return std::unexpected(std::format(
                                "GlobalAppearanceBundle: non-finite {} value for camera_id {}", label, s1_cid));
                        }
                    }
                    table.camera_ids.push_back(s1_cid);
                    table.slices_by_stage1_cam.emplace(s1_cid, tmp_slice);
                } else {
                    if (auto r = reader.skip_hashed(*slice_bytes_opt, label); !r) {
                        return std::unexpected(r.error());
                    }
                }
            }
            return table;
        }

        // Single unified v2 streaming parser shared by load_frozen_for_cameras(), load(),
        // and load_background_sh_only(). Validates all bounds, remaining bytes, duplicates,
        // finiteness, EOF, and FNV-1a checksum in one place — strictly on CPU (zero CUDA calls).
        struct ParsedStreamResult {
            ParsedHeader hdr{};

            // Section 1: PPISP
            std::unordered_map<int, std::string> ppisp_uid_to_name;
            std::vector<uint8_t> ppisp_blob;

            // Section 2: BackgroundSH
            std::vector<uint8_t> bg_blob;

            // Section 3: BilateralGrid
            int bilat_w = 0;
            int bilat_h = 0;
            int bilat_l = 0;
            int bilat_c = 0;
            core::Tensor bilat_subset_cpu_f32; // populated in subset mode
            std::vector<uint8_t> bilat_matched;
            std::vector<std::string> bilat_all_names; // populated in full mode
            std::vector<uint16_t> bilat_all_fp16;

            // Section 4: CameraLightGrid
            int cam_light_w = 0;
            int cam_light_h = 0;
            int cam_light_l = 0;
            int cam_light_c = 0;
            size_t cam_light_slice_elems = 0;
            std::optional<GlobalDepthBounds> depth_bounds;
            PhysCamSliceTable cam_light_table;
            core::Tensor cam_light_gates_subset_cpu_f32; // populated in subset mode
            std::vector<uint8_t> cam_light_gates_matched;
            std::vector<std::pair<std::string, float>> cam_light_all_gates; // populated in full mode

            // Section 5: CameraVeilingGlare
            int glare_h = 0;
            int glare_w = 0;
            size_t glare_slice_elems = 0;
            PhysCamSliceTable glare_table;
        };

        struct StreamParseOptions {
            bool read_ppisp = false;
            bool read_bg = false;
            bool read_bilat_full = false;
            bool read_bilat_subset = false;
            bool read_cam_light_full = false;
            bool read_cam_light_by_id = false;
            bool read_glare_full = false;
            bool read_glare_by_id = false;
            const std::unordered_map<std::string, int>* subset_name_to_slot = nullptr;
            size_t num_subset_frames = 0;
            bool require_ppisp = false;
            bool require_bilateral = false;
            bool require_skybox = false;
        };

        [[nodiscard]] std::expected<ParsedStreamResult, std::string> parse_v2_bundle_stream(
            const std::filesystem::path& path,
            const StreamParseOptions& opts) {
            auto opened = open_bundle_stream(path);
            if (!opened) {
                return std::unexpected(opened.error());
            }
            auto& [in, payload_bytes] = *opened;
            HashedStreamReader reader(in, payload_bytes, core::path_to_utf8(path));

            const auto hdr = read_and_validate_header(reader, path);
            if (!hdr) {
                return std::unexpected(hdr.error());
            }

            if (opts.require_ppisp && !hdr->has_ppisp()) {
                return std::unexpected(
                    "GlobalAppearanceBundle::load_frozen_for_cameras: bundle does not contain PPISP state while PPISP is enabled");
            }
            if (opts.require_bilateral && !hdr->has_bilat()) {
                return std::unexpected(
                    "GlobalAppearanceBundle::load_frozen_for_cameras: bundle does not contain BilateralGrid state while BilateralGrid is enabled");
            }
            if (opts.require_skybox && !hdr->has_bg()) {
                return std::unexpected(
                    "GlobalAppearanceBundle::load_frozen_for_cameras: bundle does not contain BackgroundSH state while Skybox mode is enabled");
            }

            ParsedStreamResult res;
            res.hdr = *hdr;

            // 1. PPISP section
            if (hdr->has_ppisp()) {
                const auto num_names = reader.read_u32("ppisp num_frame_names");
                if (!num_names) return std::unexpected(num_names.error());
                if (*num_names > kMaxFrameNames) {
                    return std::unexpected("GlobalAppearanceBundle: ppisp num_frame_names exceeds limit");
                }
                constexpr uint64_t kMinPpispNameEntryBytes = sizeof(int32_t) + kMinStringRecordBytes;
                if (auto ok = reader.check_min_bytes(*num_names, kMinPpispNameEntryBytes, "ppisp frame names"); !ok) {
                    return std::unexpected(ok.error());
                }

                const bool need_ppisp_payload =
                    opts.read_ppisp || (opts.read_bilat_subset && (hdr->has_cam_light() || hdr->has_glare()));
                if (need_ppisp_payload) {
                    res.ppisp_uid_to_name.reserve(*num_names);
                }
                std::unordered_set<int> seen_uids;
                std::unordered_set<std::string> seen_names;
                seen_uids.reserve(*num_names);
                seen_names.reserve(*num_names);
                for (uint32_t i = 0; i < *num_names; ++i) {
                    const auto uid = reader.read_i32("ppisp frame uid");
                    if (!uid) return std::unexpected(uid.error());
                    auto name = reader.read_string("ppisp frame name");
                    if (!name) return std::unexpected(name.error());
                    *name = normalize_image_name(std::move(*name));
                    if (!seen_uids.insert(static_cast<int>(*uid)).second) {
                        return std::unexpected(std::format(
                            "GlobalAppearanceBundle: duplicate PPISP frame UID {}", *uid));
                    }
                    if (!seen_names.insert(*name).second) {
                        return std::unexpected("GlobalAppearanceBundle: duplicate PPISP frame image name");
                    }
                    if (need_ppisp_payload) {
                        res.ppisp_uid_to_name.emplace(static_cast<int>(*uid), std::move(*name));
                    }
                }
                const auto blob_bytes = reader.read_u64("ppisp_blob_bytes");
                if (!blob_bytes) return std::unexpected(blob_bytes.error());
                if (*blob_bytes == 0u || *blob_bytes > reader.remaining()) {
                    return std::unexpected("GlobalAppearanceBundle: invalid ppisp_blob_bytes");
                }
                if (need_ppisp_payload) {
                    res.ppisp_blob.resize(static_cast<size_t>(*blob_bytes));
                    if (auto r = reader.read_exact(res.ppisp_blob.data(), res.ppisp_blob.size(), "ppisp_blob"); !r) {
                        return std::unexpected(r.error());
                    }
                } else {
                    if (auto r = reader.skip_hashed(*blob_bytes, "ppisp_blob"); !r) {
                        return std::unexpected(r.error());
                    }
                }
            }

            // 2. BackgroundSH section
            if (hdr->has_bg()) {
                const auto blob_bytes = reader.read_u64("bg_blob_bytes");
                if (!blob_bytes) return std::unexpected(blob_bytes.error());
                if (*blob_bytes == 0u || *blob_bytes > reader.remaining()) {
                    return std::unexpected("GlobalAppearanceBundle: invalid bg_blob_bytes");
                }
                if (opts.read_bg) {
                    res.bg_blob.resize(static_cast<size_t>(*blob_bytes));
                    if (auto r = reader.read_exact(
                            res.bg_blob.data(), res.bg_blob.size(), "background_sh_blob");
                        !r) {
                        return std::unexpected(r.error());
                    }
                } else {
                    if (auto r = reader.skip_hashed(*blob_bytes, "background_sh_blob"); !r) {
                        return std::unexpected(r.error());
                    }
                }
            }

            // 3. BilateralGrid section
            if (hdr->has_bilat()) {
                const auto gw = reader.read_i32("bilateral grid_W");
                const auto gh = reader.read_i32("bilateral grid_H");
                const auto gl = reader.read_i32("bilateral grid_L");
                const auto gc = reader.read_i32("bilateral channels");
                const auto nf = reader.read_u32("bilateral num_frames");
                if (!gw || !gh || !gl || !gc || !nf) {
                    return std::unexpected("GlobalAppearanceBundle: truncated BilateralGrid header");
                }
                if (*nf > kMaxFrameNames) {
                    return std::unexpected("GlobalAppearanceBundle: BilateralGrid num_frames exceeds limit");
                }
                const auto slice_elems_res = validated_slice_elements(*gw, *gh, *gl, *gc, "BilateralGrid");
                if (!slice_elems_res) {
                    return std::unexpected(slice_elems_res.error());
                }
                const size_t slice_elems = *slice_elems_res;
                const auto slice_bytes_opt = checked_mul_u64(static_cast<uint64_t>(slice_elems), sizeof(uint16_t));
                const auto min_entry_opt = slice_bytes_opt
                                               ? checked_add_u64(kMinStringRecordBytes, *slice_bytes_opt)
                                               : std::nullopt;
                if (!min_entry_opt) {
                    return std::unexpected("GlobalAppearanceBundle: BilateralGrid slice byte size overflows");
                }
                if (auto ok = reader.check_min_bytes(*nf, *min_entry_opt, "BilateralGrid slices"); !ok) {
                    return std::unexpected(ok.error());
                }

                res.bilat_w = *gw;
                res.bilat_h = *gh;
                res.bilat_l = *gl;
                res.bilat_c = *gc;

                const size_t slice_bytes = static_cast<size_t>(*slice_bytes_opt);
                std::vector<uint8_t> raw_slice;
                float* subset_dst_base = nullptr;

                if (opts.read_bilat_full) {
                    const auto total_elems = checked_mul_u64(*nf, static_cast<uint64_t>(slice_elems));
                    const auto total_bytes = total_elems ? checked_mul_u64(*total_elems, sizeof(uint16_t)) : std::nullopt;
                    if (!total_bytes || *total_bytes > kMaxBundleBytes) {
                        return std::unexpected("GlobalAppearanceBundle: BilateralGrid full buffer exceeds limit");
                    }
                    res.bilat_all_names.reserve(*nf);
                    res.bilat_all_fp16.resize(static_cast<size_t>(*total_elems));
                    raw_slice.resize(slice_bytes);
                } else if (opts.read_bilat_subset && opts.num_subset_frames > 0u) {
                    const auto subset_elems = checked_mul_u64(
                        static_cast<uint64_t>(opts.num_subset_frames), static_cast<uint64_t>(slice_elems));
                    const auto subset_bytes = subset_elems ? checked_mul_u64(*subset_elems, sizeof(float)) : std::nullopt;
                    if (!subset_bytes || *subset_bytes > kMaxBundleBytes) {
                        return std::unexpected("GlobalAppearanceBundle: BilateralGrid subset tensor exceeds limit");
                    }
                    res.bilat_subset_cpu_f32 = core::Tensor::zeros(
                        {opts.num_subset_frames, static_cast<size_t>(*gc), static_cast<size_t>(*gl),
                         static_cast<size_t>(*gh), static_cast<size_t>(*gw)},
                        core::Device::CPU, core::DataType::Float32);
                    subset_dst_base = res.bilat_subset_cpu_f32.ptr<float>();
                    res.bilat_matched.assign(opts.num_subset_frames, 0u);
                    raw_slice.resize(slice_bytes);
                }

                std::unordered_set<std::string> seen_bilat_names;
                seen_bilat_names.reserve(*nf);
                for (uint32_t i = 0; i < *nf; ++i) {
                    auto name = reader.read_string("bilateral frame name");
                    if (!name) return std::unexpected(name.error());
                    *name = normalize_image_name(std::move(*name));
                    if (!seen_bilat_names.insert(*name).second) {
                        return std::unexpected(std::format(
                            "GlobalAppearanceBundle: duplicate BilateralGrid frame name '{}'", *name));
                    }

                    if (opts.read_bilat_full) {
                        if (auto r = reader.read_exact(raw_slice.data(), slice_bytes, "bilateral slice_fp16"); !r) {
                            return std::unexpected(r.error());
                        }
                        uint16_t* dst = res.bilat_all_fp16.data() + static_cast<size_t>(i) * slice_elems;
                        for (size_t k = 0; k < slice_elems; ++k) {
                            const uint16_t h16 = decode_u16_le(raw_slice.data() + k * 2u);
                            if (!std::isfinite(fp16_to_float32(h16))) {
                                return std::unexpected(std::format(
                                    "GlobalAppearanceBundle: non-finite FP16 BilateralGrid value for '{}'", *name));
                            }
                            dst[k] = h16;
                        }
                        res.bilat_all_names.push_back(std::move(*name));
                    } else if (subset_dst_base != nullptr && opts.subset_name_to_slot != nullptr) {
                        const auto slot_it = opts.subset_name_to_slot->find(*name);
                        if (slot_it != opts.subset_name_to_slot->end()) {
                            if (auto r = reader.read_exact(raw_slice.data(), slice_bytes, "bilateral slice_fp16"); !r) {
                                return std::unexpected(r.error());
                            }
                            const int slot = slot_it->second;
                            float* dst = subset_dst_base + static_cast<size_t>(slot) * slice_elems;
                            for (size_t k = 0; k < slice_elems; ++k) {
                                const uint16_t h16 = decode_u16_le(raw_slice.data() + k * 2u);
                                const float v = fp16_to_float32(h16);
                                if (!std::isfinite(v)) {
                                    return std::unexpected(std::format(
                                        "GlobalAppearanceBundle: non-finite decoded FP16 BilateralGrid value for '{}'",
                                        *name));
                                }
                                dst[k] = v;
                            }
                            res.bilat_matched[static_cast<size_t>(slot)] = 1u;
                        } else {
                            if (auto r = reader.skip_hashed(static_cast<uint64_t>(slice_bytes), "bilateral slice_fp16"); !r) {
                                return std::unexpected(r.error());
                            }
                        }
                    } else {
                        if (auto r = reader.skip_hashed(static_cast<uint64_t>(slice_bytes), "bilateral slice_fp16"); !r) {
                            return std::unexpected(r.error());
                        }
                    }
                }
            }

            // 4. CameraLightGrid section
            if (hdr->has_cam_light()) {
                const auto gw = reader.read_i32("camera_light grid_W");
                const auto gh = reader.read_i32("camera_light grid_H");
                const auto gl = reader.read_i32("camera_light grid_L");
                const auto gc = reader.read_i32("camera_light channels");
                const auto log_lo = reader.read_f32("global_depth_log_lo");
                const auto log_hi = reader.read_f32("global_depth_log_hi");
                const auto max_d = reader.read_f32("global_depth_max_d");
                const auto n_cams = reader.read_u32("camera_light num_phys_cams");
                if (!gw || !gh || !gl || !gc || !log_lo || !log_hi || !max_d || !n_cams) {
                    return std::unexpected("GlobalAppearanceBundle: truncated CameraLightGrid header");
                }
                const GlobalDepthBounds bounds{.log_lo = *log_lo, .log_hi = *log_hi, .max_d = *max_d};
                if (!valid_depth_bounds(bounds)) {
                    return std::unexpected("GlobalAppearanceBundle: invalid CameraLightGrid global depth bounds");
                }
                const auto slice_elems_res = validated_slice_elements(*gw, *gh, *gl, *gc, "CameraLightGrid");
                if (!slice_elems_res) {
                    return std::unexpected(slice_elems_res.error());
                }
                res.cam_light_w = *gw;
                res.cam_light_h = *gh;
                res.cam_light_l = *gl;
                res.cam_light_c = *gc;
                res.cam_light_slice_elems = *slice_elems_res;
                res.depth_bounds = bounds;

                auto table = read_phys_cam_slices_section(
                    reader, *n_cams, *slice_elems_res,
                    /*retain_by_id=*/opts.read_cam_light_by_id,
                    /*pack_contiguous=*/opts.read_cam_light_full,
                    "CameraLightGrid");
                if (!table) {
                    return std::unexpected(table.error());
                }
                res.cam_light_table = std::move(*table);

                const auto n_gates = reader.read_u32("camera_light num_gate_frames");
                if (!n_gates) return std::unexpected(n_gates.error());
                if (*n_gates > kMaxFrameNames) {
                    return std::unexpected("GlobalAppearanceBundle: CameraLightGrid num_gate_frames exceeds limit");
                }
                constexpr uint64_t kMinGateEntryBytes = kMinStringRecordBytes + sizeof(float);
                if (auto ok = reader.check_min_bytes(*n_gates, kMinGateEntryBytes, "CameraLightGrid gates"); !ok) {
                    return std::unexpected(ok.error());
                }

                const bool load_gates_subset =
                    opts.read_cam_light_by_id && *n_gates > 0u && opts.num_subset_frames > 0u;
                float* gate_subset_dst = nullptr;
                if (opts.read_cam_light_full) {
                    res.cam_light_all_gates.reserve(*n_gates);
                } else if (load_gates_subset) {
                    res.cam_light_gates_subset_cpu_f32 = core::Tensor::full(
                        {opts.num_subset_frames}, 0.5f, core::Device::CPU, core::DataType::Float32);
                    gate_subset_dst = res.cam_light_gates_subset_cpu_f32.ptr<float>();
                    res.cam_light_gates_matched.assign(opts.num_subset_frames, 0u);
                }

                std::unordered_set<std::string> seen_gate_names;
                seen_gate_names.reserve(*n_gates);
                for (uint32_t i = 0; i < *n_gates; ++i) {
                    auto name = reader.read_string("camera_light gate frame name");
                    if (!name) return std::unexpected(name.error());
                    *name = normalize_image_name(std::move(*name));
                    if (!seen_gate_names.insert(*name).second) {
                        return std::unexpected(std::format(
                            "GlobalAppearanceBundle: duplicate CameraLightGrid gate frame '{}'", *name));
                    }
                    const auto gate_val = reader.read_f32("camera_light gate_fp32");
                    if (!gate_val) return std::unexpected(gate_val.error());
                    if (!std::isfinite(*gate_val)) {
                        return std::unexpected(std::format(
                            "GlobalAppearanceBundle: non-finite CameraLightGrid gate for '{}'", *name));
                    }
                    if (opts.read_cam_light_full) {
                        res.cam_light_all_gates.emplace_back(std::move(*name), *gate_val);
                    } else if (gate_subset_dst != nullptr && opts.subset_name_to_slot != nullptr) {
                        if (const auto slot_it = opts.subset_name_to_slot->find(*name);
                            slot_it != opts.subset_name_to_slot->end()) {
                            gate_subset_dst[slot_it->second] = std::clamp(*gate_val, 0.0f, 1.0f);
                            res.cam_light_gates_matched[static_cast<size_t>(slot_it->second)] = 1u;
                        }
                    }
                }
            }

            // 5. CameraVeilingGlare section
            if (hdr->has_glare()) {
                const auto gh = reader.read_i32("glare height");
                const auto gw = reader.read_i32("glare width");
                const auto n_cams = reader.read_u32("glare num_phys_cams");
                if (!gh || !gw || !n_cams) {
                    return std::unexpected("GlobalAppearanceBundle: truncated CameraVeilingGlare header");
                }
                const auto slice_elems_res = validated_glare_slice_elements(*gh, *gw);
                if (!slice_elems_res) {
                    return std::unexpected(slice_elems_res.error());
                }
                res.glare_h = *gh;
                res.glare_w = *gw;
                res.glare_slice_elems = *slice_elems_res;

                auto table = read_phys_cam_slices_section(
                    reader, *n_cams, *slice_elems_res,
                    /*retain_by_id=*/opts.read_glare_by_id,
                    /*pack_contiguous=*/opts.read_glare_full,
                    "CameraVeilingGlare");
                if (!table) {
                    return std::unexpected(table.error());
                }
                res.glare_table = std::move(*table);
            }

            // Always verify complete EOF & FNV-1a 64-bit checksum BEFORE returning or touching CUDA.
            if (auto ok = reader.verify_eof_and_checksum(); !ok) {
                return std::unexpected(ok.error());
            }

            return res;
        }

        // Assembles compact [K_local, ...] CPU tensor from stage1_cid -> slice map after checksum + PPISP map.
        [[nodiscard]] std::expected<core::Tensor, std::string> assemble_compact_phys_cam_tensor(
            const std::vector<int>& unique_local_cam_ids,
            const std::unordered_map<int, int>& local_cam_to_stage1_cam,
            const std::unordered_map<int, std::vector<float>>& slices_by_stage1_cam,
            const core::TensorShape& tensor_shape,
            const size_t slice_elems,
            const std::string_view label) {
            const size_t num_local_phys = unique_local_cam_ids.size();
            const auto total_elems = checked_mul_u64(
                static_cast<uint64_t>(num_local_phys), static_cast<uint64_t>(slice_elems));
            const auto total_bytes = total_elems ? checked_mul_u64(*total_elems, sizeof(float)) : std::nullopt;
            if (!total_bytes || *total_bytes > kMaxBundleBytes) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::load_frozen_for_cameras: {} compact tensor size exceeds limit",
                    label));
            }
            core::Tensor out = core::Tensor::zeros(tensor_shape, core::Device::CPU, core::DataType::Float32);
            float* const dst_base = out.ptr<float>();
            const size_t slice_bytes = slice_elems * sizeof(float);

            for (size_t k = 0; k < num_local_phys; ++k) {
                const int local_cid = unique_local_cam_ids[k];
                const auto map_it = local_cam_to_stage1_cam.find(local_cid);
                if (map_it == local_cam_to_stage1_cam.end()) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::load_frozen_for_cameras: {} cannot resolve Stage-1 camera_id for local camera_id {} (no matched PPISP frame)",
                        label, local_cid));
                }
                const int s1_cid = map_it->second;
                const auto slice_it = slices_by_stage1_cam.find(s1_cid);
                if (slice_it == slices_by_stage1_cam.end()) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::load_frozen_for_cameras: {} missing local camera_id {} (Stage-1 camera_id {})",
                        label, local_cid, s1_cid));
                }
                std::memcpy(
                    dst_base + k * slice_elems,
                    slice_it->second.data(),
                    slice_bytes);
            }
            return out;
        }

    } // namespace

    std::expected<void, std::string> GlobalAppearanceBundle::capture_and_save_atomic(
        const std::filesystem::path& path,
        const PPISP* const ppisp,
        const std::vector<LocalCameraMapping>& stage1_cameras,
        const BackgroundSH* const background_sh,
        const BilateralGrid* const bilateral_grid,
        const BilateralGrid* const camera_light_grid,
        const std::unordered_map<int, int>& camera_light_slot_map,
        const std::optional<GlobalDepthBounds>& global_depth_bounds,
        const CameraVeilingGlare* const camera_veiling_glare) {
        if (stage1_cameras.size() > kMaxFrameNames) {
            return std::unexpected("GlobalAppearanceBundle::capture_and_save_atomic: stage1_cameras exceeds limit");
        }

        // Validate normalized stage1_cameras once.
        struct NormalizedCam {
            int uid = -1;
            int camera_id = -1;
            std::string name;
        };
        std::vector<NormalizedCam> cams;
        cams.reserve(stage1_cameras.size());
        {
            std::unordered_set<int> seen_uids;
            std::unordered_set<std::string> seen_names;
            seen_uids.reserve(stage1_cameras.size());
            seen_names.reserve(stage1_cameras.size());
            for (const auto& cam : stage1_cameras) {
                std::string norm = normalize_image_name(cam.image_name);
                if (norm.empty() || norm.size() > kMaxImageNameBytes) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::capture_and_save_atomic: invalid image name for UID {}",
                        cam.uid));
                }
                if (!seen_uids.insert(cam.uid).second) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::capture_and_save_atomic: duplicate Stage-1 UID {}",
                        cam.uid));
                }
                if (!seen_names.insert(norm).second) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::capture_and_save_atomic: duplicate normalized image name '{}'",
                        norm));
                }
                cams.push_back({.uid = cam.uid, .camera_id = cam.camera_id, .name = std::move(norm)});
            }
        }

        // 1. Serialize PPISP (if present) — fail loudly if any Stage-1 camera UID is unregistered.
        std::vector<std::pair<int32_t, std::string>> sorted_ppisp_names;
        std::vector<uint8_t> ppisp_blob;
        const bool has_ppisp = (ppisp != nullptr);
        if (has_ppisp) {
            if (!ppisp->isFinalized()) {
                return std::unexpected("GlobalAppearanceBundle::capture_and_save_atomic: PPISP is not finalized");
            }
            sorted_ppisp_names.reserve(cams.size());
            for (const auto& c : cams) {
                if (!ppisp->is_known_frame(c.uid)) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::capture_and_save_atomic: Stage-1 camera UID {} ('{}') is not registered in PPISP",
                        c.uid, c.name));
                }
                sorted_ppisp_names.emplace_back(static_cast<int32_t>(c.uid), c.name);
            }
            std::sort(sorted_ppisp_names.begin(), sorted_ppisp_names.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            try {
                std::ostringstream oss(std::ios::binary);
                ppisp->serialize(oss);
                if (!oss) {
                    return std::unexpected("GlobalAppearanceBundle::capture_and_save_atomic: failed to serialize PPISP");
                }
                const std::string bytes = oss.str();
                if (bytes.empty()) {
                    return std::unexpected("GlobalAppearanceBundle::capture_and_save_atomic: serialized PPISP is empty");
                }
                ppisp_blob.assign(bytes.begin(), bytes.end());
            } catch (const std::exception& e) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::capture_and_save_atomic: PPISP serialization threw: {}", e.what()));
            }
        }

        // 2. Serialize BackgroundSH (if present)
        std::vector<uint8_t> bg_blob;
        const bool has_bg = (background_sh != nullptr);
        const bool bg_closed = has_bg && background_sh->is_closed_black();
        if (has_bg) {
            try {
                std::ostringstream oss(std::ios::binary);
                background_sh->serialize(oss);
                if (!oss) {
                    return std::unexpected("GlobalAppearanceBundle::capture_and_save_atomic: failed to serialize BackgroundSH");
                }
                const std::string bytes = oss.str();
                if (bytes.empty()) {
                    return std::unexpected("GlobalAppearanceBundle::capture_and_save_atomic: serialized BackgroundSH is empty");
                }
                bg_blob.assign(bytes.begin(), bytes.end());
            } catch (const std::exception& e) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::capture_and_save_atomic: BackgroundSH serialization threw: {}", e.what()));
            }
        }

        // 3. Validate BilateralGrid (if present)
        const bool has_bilat = (bilateral_grid != nullptr);
        std::vector<const NormalizedCam*> sorted_bilat_cams;
        std::vector<float> bilat_shared_offset;
        const float* bilat_host_ptr = nullptr;
        size_t bilat_slice_elems = 0;
        size_t bilat_spatial_elems = 0;
        if (has_bilat) {
            const auto elems = validated_slice_elements(
                bilateral_grid->grid_width(),
                bilateral_grid->grid_height(),
                bilateral_grid->grid_guidance(),
                bilateral_grid->channels(),
                "BilateralGrid");
            if (!elems) {
                return std::unexpected(elems.error());
            }
            bilat_slice_elems = *elems;
            bilat_spatial_elems = bilat_slice_elems / static_cast<size_t>(bilateral_grid->channels());
            auto off = read_shared_offset_cpu(*bilateral_grid);
            if (!off) {
                return std::unexpected(off.error());
            }
            bilat_shared_offset = std::move(*off);

            const auto& host_grids = bilateral_grid->grids(); // flushes dirty GPU slices to host
            if (!host_grids.is_valid() || host_grids.device() != core::Device::CPU ||
                host_grids.dtype() != core::DataType::Float32 || !host_grids.is_contiguous()) {
                return std::unexpected("GlobalAppearanceBundle::capture_and_save_atomic: BilateralGrid host tensor invalid");
            }
            bilat_host_ptr = host_grids.ptr<float>();

            sorted_bilat_cams.reserve(cams.size());
            for (const auto& c : cams) {
                if (c.uid < 0 || c.uid >= bilateral_grid->num_images()) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::capture_and_save_atomic: camera UID {} out of BilateralGrid range [0, {})",
                        c.uid, bilateral_grid->num_images()));
                }
                sorted_bilat_cams.push_back(&c);
            }
            std::sort(sorted_bilat_cams.begin(), sorted_bilat_cams.end(),
                      [](const NormalizedCam* a, const NormalizedCam* b) { return a->name < b->name; });
        }

        // Verify camera_light_slot_map covers every Stage-1 camera_id when spatial per-camera components exist.
        const bool has_cam_light = (camera_light_grid != nullptr);
        const bool has_glare = (camera_veiling_glare != nullptr);
        if (has_cam_light || has_glare) {
            if (camera_light_slot_map.empty() || camera_light_slot_map.size() > kMaxPhysCams) {
                return std::unexpected(
                    "GlobalAppearanceBundle::capture_and_save_atomic: invalid camera_light_slot_map size");
            }
            for (const auto& c : cams) {
                if (!camera_light_slot_map.contains(c.camera_id)) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::capture_and_save_atomic: Stage-1 camera_id {} (UID {}) missing from camera_light_slot_map",
                        c.camera_id, c.uid));
                }
            }
        }

        // 4. Validate CameraLightGrid (if present)
        std::vector<std::pair<int, int>> sorted_cam_light_ids;
        std::vector<float> cam_light_shared_offset;
        const float* cam_light_host_ptr = nullptr;
        size_t cam_light_slice_elems = 0;
        size_t cam_light_spatial_elems = 0;
        core::Tensor cam_light_gates_cpu;
        std::vector<const NormalizedCam*> sorted_gate_cams;
        if (has_cam_light) {
            if (!global_depth_bounds.has_value() || !valid_depth_bounds(*global_depth_bounds)) {
                return std::unexpected(
                    "GlobalAppearanceBundle::capture_and_save_atomic: CameraLightGrid requires valid global_depth_bounds");
            }
            const auto elems = validated_slice_elements(
                camera_light_grid->grid_width(),
                camera_light_grid->grid_height(),
                camera_light_grid->grid_guidance(),
                camera_light_grid->channels(),
                "CameraLightGrid");
            if (!elems) {
                return std::unexpected(elems.error());
            }
            cam_light_slice_elems = *elems;
            cam_light_spatial_elems = cam_light_slice_elems / static_cast<size_t>(camera_light_grid->channels());
            auto off = read_shared_offset_cpu(*camera_light_grid);
            if (!off) {
                return std::unexpected(off.error());
            }
            cam_light_shared_offset = std::move(*off);

            const auto& host_grids = camera_light_grid->grids();
            if (!host_grids.is_valid() || host_grids.device() != core::Device::CPU ||
                host_grids.dtype() != core::DataType::Float32 || !host_grids.is_contiguous()) {
                return std::unexpected("GlobalAppearanceBundle::capture_and_save_atomic: CameraLightGrid host tensor invalid");
            }
            cam_light_host_ptr = host_grids.ptr<float>();

            sorted_cam_light_ids.reserve(camera_light_slot_map.size());
            for (const auto& [cam_id, slot] : camera_light_slot_map) {
                if (slot < 0 || slot >= camera_light_grid->num_images()) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::capture_and_save_atomic: CameraLightGrid slot {} out of range for camera_id {}",
                        slot, cam_id));
                }
                sorted_cam_light_ids.emplace_back(cam_id, slot);
            }
            std::sort(sorted_cam_light_ids.begin(), sorted_cam_light_ids.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });

            if (camera_light_grid->has_frame_modulation()) {
                cam_light_gates_cpu = camera_light_grid->frame_gates_cpu();
                const int num_mod = camera_light_grid->num_modulation_frames();
                if (!cam_light_gates_cpu.is_valid() || static_cast<int>(cam_light_gates_cpu.numel()) < num_mod) {
                    return std::unexpected("GlobalAppearanceBundle::capture_and_save_atomic: invalid CameraLightGrid frame_gates");
                }
                sorted_gate_cams.reserve(cams.size());
                for (const auto& c : cams) {
                    if (c.uid < 0 || c.uid >= num_mod) {
                        return std::unexpected(std::format(
                            "GlobalAppearanceBundle::capture_and_save_atomic: camera UID {} out of CameraLightGrid gate range [0, {})",
                            c.uid, num_mod));
                    }
                    sorted_gate_cams.push_back(&c);
                }
                std::sort(sorted_gate_cams.begin(), sorted_gate_cams.end(),
                          [](const NormalizedCam* a, const NormalizedCam* b) { return a->name < b->name; });
            }
        }

        // 5. Validate CameraVeilingGlare (if present)
        std::vector<std::pair<int, int>> sorted_glare_ids;
        core::Tensor glare_cpu;
        size_t glare_slice_elems = 0;
        if (has_glare) {
            const auto elems = validated_glare_slice_elements(
                camera_veiling_glare->height(), camera_veiling_glare->width());
            if (!elems) {
                return std::unexpected(elems.error());
            }
            glare_slice_elems = *elems;
            glare_cpu = camera_veiling_glare->grid().cpu().contiguous();
            if (!glare_cpu.is_valid() || glare_cpu.dtype() != core::DataType::Float32) {
                return std::unexpected("GlobalAppearanceBundle::capture_and_save_atomic: invalid CameraVeilingGlare tensor");
            }
            sorted_glare_ids.reserve(camera_light_slot_map.size());
            for (const auto& [cam_id, slot] : camera_light_slot_map) {
                if (slot < 0 || slot >= camera_veiling_glare->num_cameras()) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::capture_and_save_atomic: CameraVeilingGlare slot {} out of range for camera_id {}",
                        slot, cam_id));
                }
                sorted_glare_ids.emplace_back(cam_id, slot);
            }
            std::sort(sorted_glare_ids.begin(), sorted_glare_ids.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
        }

        uint32_t flags = 0u;
        if (has_ppisp) flags |= kFlagHasPpisp;
        if (has_bg) {
            flags |= kFlagHasBackgroundSh;
            if (bg_closed) flags |= kFlagBackgroundClosedBlack;
        }
        if (has_bilat) flags |= kFlagHasBilateralGrid;
        if (has_cam_light) flags |= kFlagHasCameraLightGrid;
        if (has_glare) flags |= kFlagHasCameraVeilingGlare;
        if (has_bilat && has_cam_light &&
            bilateral_grid->get_config().linear_light != camera_light_grid->get_config().linear_light) {
            return std::unexpected(
                "GlobalAppearanceBundle::capture_and_save_atomic: mismatched linear_light mode between BilateralGrid and CameraLightGrid");
        }
        if ((has_bilat && bilateral_grid->get_config().linear_light) ||
            (has_cam_light && camera_light_grid->get_config().linear_light)) {
            flags |= kFlagBilateralLinearLight;
        }

        return write_bundle_atomic(
            path, flags, "GlobalAppearanceBundle::capture_and_save_atomic",
            [&](HashedStreamWriter& writer) -> std::expected<void, std::string> {
                if (has_ppisp && !write_ppisp_section(writer, sorted_ppisp_names, ppisp_blob)) {
                    return std::unexpected("GlobalAppearanceBundle::capture_and_save_atomic: failed writing PPISP section");
                }
                if (has_bg && !write_bg_section(writer, bg_blob)) {
                    return std::unexpected("GlobalAppearanceBundle::capture_and_save_atomic: failed writing BackgroundSH section");
                }
                if (has_bilat) {
                    const int channels = bilateral_grid->channels();
                    if (!(writer.write_hashed_i32(bilateral_grid->grid_width()) &&
                          writer.write_hashed_i32(bilateral_grid->grid_height()) &&
                          writer.write_hashed_i32(bilateral_grid->grid_guidance()) &&
                          writer.write_hashed_i32(channels) &&
                          writer.write_hashed_u32(static_cast<uint32_t>(sorted_bilat_cams.size())))) {
                        return std::unexpected("GlobalAppearanceBundle::capture_and_save_atomic: failed writing BilateralGrid header");
                    }
                    std::vector<uint16_t> slice_fp16(bilat_slice_elems);
                    for (const NormalizedCam* c : sorted_bilat_cams) {
                        const float* src = bilat_host_ptr + static_cast<size_t>(c->uid) * bilat_slice_elems;
                        for (int ch = 0; ch < channels; ++ch) {
                            const float off = bilat_shared_offset[static_cast<size_t>(ch)];
                            const size_t base = static_cast<size_t>(ch) * bilat_spatial_elems;
                            for (size_t k = 0; k < bilat_spatial_elems; ++k) {
                                const float v = src[base + k] + off;
                                if (!std::isfinite(v)) {
                                    return std::unexpected(std::format(
                                        "GlobalAppearanceBundle::capture_and_save_atomic: non-finite BilateralGrid element for '{}' (UID {})",
                                        c->name, c->uid));
                                }
                                slice_fp16[base + k] = float32_to_fp16(v);
                            }
                        }
                        if (!writer.write_hashed_string(c->name) || !writer.write_hashed_u16_span(slice_fp16)) {
                            return std::unexpected("GlobalAppearanceBundle::capture_and_save_atomic: failed writing BilateralGrid slice");
                        }
                    }
                }
                if (has_cam_light) {
                    const int channels = camera_light_grid->channels();
                    if (!(writer.write_hashed_i32(camera_light_grid->grid_width()) &&
                          writer.write_hashed_i32(camera_light_grid->grid_height()) &&
                          writer.write_hashed_i32(camera_light_grid->grid_guidance()) &&
                          writer.write_hashed_i32(channels) &&
                          writer.write_hashed_f32(global_depth_bounds->log_lo) &&
                          writer.write_hashed_f32(global_depth_bounds->log_hi) &&
                          writer.write_hashed_f32(global_depth_bounds->max_d) &&
                          writer.write_hashed_u32(static_cast<uint32_t>(sorted_cam_light_ids.size())))) {
                        return std::unexpected("GlobalAppearanceBundle::capture_and_save_atomic: failed writing CameraLightGrid header");
                    }
                    std::vector<float> slice_fp32(cam_light_slice_elems);
                    for (const auto& [cam_id, slot] : sorted_cam_light_ids) {
                        const float* src = cam_light_host_ptr + static_cast<size_t>(slot) * cam_light_slice_elems;
                        for (int ch = 0; ch < channels; ++ch) {
                            const float off = cam_light_shared_offset[static_cast<size_t>(ch)];
                            const size_t base = static_cast<size_t>(ch) * cam_light_spatial_elems;
                            for (size_t k = 0; k < cam_light_spatial_elems; ++k) {
                                const float v = src[base + k] + off;
                                if (!std::isfinite(v)) {
                                    return std::unexpected(std::format(
                                        "GlobalAppearanceBundle::capture_and_save_atomic: non-finite CameraLightGrid element for camera_id {}",
                                        cam_id));
                                }
                                slice_fp32[base + k] = v;
                            }
                        }
                        if (!writer.write_hashed_i32(static_cast<int32_t>(cam_id)) ||
                            !writer.write_hashed_f32_span(slice_fp32)) {
                            return std::unexpected("GlobalAppearanceBundle::capture_and_save_atomic: failed writing CameraLightGrid slice");
                        }
                    }
                    if (!writer.write_hashed_u32(static_cast<uint32_t>(sorted_gate_cams.size()))) {
                        return std::unexpected("GlobalAppearanceBundle::capture_and_save_atomic: failed writing gate count");
                    }
                    const float* gates_ptr = sorted_gate_cams.empty() ? nullptr : cam_light_gates_cpu.ptr<float>();
                    for (const NormalizedCam* c : sorted_gate_cams) {
                        const float raw_gate = gates_ptr[static_cast<size_t>(c->uid)];
                        if (!std::isfinite(raw_gate)) {
                            return std::unexpected(std::format(
                                "GlobalAppearanceBundle::capture_and_save_atomic: non-finite frame gate for '{}' (UID {})",
                                c->name, c->uid));
                        }
                        if (!writer.write_hashed_string(c->name) ||
                            !writer.write_hashed_f32(std::clamp(raw_gate, 0.0f, 1.0f))) {
                            return std::unexpected("GlobalAppearanceBundle::capture_and_save_atomic: failed writing frame gate");
                        }
                    }
                }
                if (has_glare) {
                    if (!(writer.write_hashed_i32(camera_veiling_glare->height()) &&
                          writer.write_hashed_i32(camera_veiling_glare->width()) &&
                          writer.write_hashed_u32(static_cast<uint32_t>(sorted_glare_ids.size())))) {
                        return std::unexpected("GlobalAppearanceBundle::capture_and_save_atomic: failed writing CameraVeilingGlare header");
                    }
                    const float* glare_ptr = glare_cpu.ptr<float>();
                    for (const auto& [cam_id, slot] : sorted_glare_ids) {
                        const float* src = glare_ptr + static_cast<size_t>(slot) * glare_slice_elems;
                        for (size_t k = 0; k < glare_slice_elems; ++k) {
                            if (!std::isfinite(src[k])) {
                                return std::unexpected(std::format(
                                    "GlobalAppearanceBundle::capture_and_save_atomic: non-finite CameraVeilingGlare element for camera_id {}",
                                    cam_id));
                            }
                        }
                        if (!writer.write_hashed_i32(static_cast<int32_t>(cam_id)) ||
                            !writer.write_hashed_f32_span(std::span<const float>(src, glare_slice_elems))) {
                            return std::unexpected("GlobalAppearanceBundle::capture_and_save_atomic: failed writing CameraVeilingGlare slice");
                        }
                    }
                }
                return {};
            });
    }

    std::expected<FrozenAppearanceInstance, std::string> GlobalAppearanceBundle::load_frozen_for_cameras(
        const std::filesystem::path& path,
        const std::vector<LocalCameraMapping>& local_cameras,
        const int total_iterations,
        const bool require_ppisp,
        const bool require_bilateral,
        const bool require_skybox,
        const bool allow_missing_frames) {
        if (require_bilateral && local_cameras.empty()) {
            return std::unexpected(
                "GlobalAppearanceBundle::load_frozen_for_cameras: require_bilateral is true but local_cameras is empty");
        }

        // Validate local_cameras and assign compact 0..M-1 frame slots + unique sorted local_camera_ids.
        const size_t num_local = local_cameras.size();
        std::unordered_map<std::string, int> name_to_compact_slot;
        std::unordered_map<int, int> uid_to_compact_slot;
        name_to_compact_slot.reserve(num_local);
        uid_to_compact_slot.reserve(num_local);
        std::vector<int> unique_local_cam_ids;
        unique_local_cam_ids.reserve(num_local);

        for (size_t i = 0; i < num_local; ++i) {
            const auto& cam = local_cameras[i];
            std::string norm = normalize_image_name(cam.image_name);
            if (norm.empty()) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::load_frozen_for_cameras: empty image name for local UID {}",
                    cam.uid));
            }
            if (!uid_to_compact_slot.emplace(cam.uid, static_cast<int>(i)).second) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::load_frozen_for_cameras: duplicate local UID {}",
                    cam.uid));
            }
            if (!name_to_compact_slot.emplace(std::move(norm), static_cast<int>(i)).second) {
                return std::unexpected(std::format(
                    "GlobalAppearanceBundle::load_frozen_for_cameras: duplicate normalized image name '{}'",
                    cam.image_name));
            }
            unique_local_cam_ids.push_back(cam.camera_id);
        }
        std::sort(unique_local_cam_ids.begin(), unique_local_cam_ids.end());
        unique_local_cam_ids.erase(
            std::unique(unique_local_cam_ids.begin(), unique_local_cam_ids.end()),
            unique_local_cam_ids.end());

        // Stream the entire bundle on CPU and verify EOF + FNV-1a checksum BEFORE instantiating any CUDA object.
        const StreamParseOptions parse_opts{
            .read_ppisp = require_ppisp,
            .read_bg = require_skybox,
            .read_bilat_full = false,
            .read_bilat_subset = require_bilateral,
            .read_cam_light_full = false,
            .read_cam_light_by_id = require_bilateral,
            .read_glare_full = false,
            .read_glare_by_id = require_bilateral,
            .subset_name_to_slot = &name_to_compact_slot,
            .num_subset_frames = num_local,
            .require_ppisp = require_ppisp,
            .require_bilateral = require_bilateral,
            .require_skybox = require_skybox,
        };
        auto parsed = parse_v2_bundle_stream(path, parse_opts);
        if (!parsed) {
            return std::unexpected(parsed.error());
        }

        // Verify per-frame matches on BilateralGrid and CameraLightGrid frame_gates.
        if (require_bilateral && !allow_missing_frames) {
            for (size_t slot = 0; slot < num_local; ++slot) {
                if (slot >= parsed->bilat_matched.size() || !parsed->bilat_matched[slot]) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::load_frozen_for_cameras: BilateralGrid missing local frame UID {} ('{}')",
                        local_cameras[slot].uid, local_cameras[slot].image_name));
                }
            }
            if (parsed->cam_light_gates_subset_cpu_f32.is_valid()) {
                for (size_t slot = 0; slot < num_local; ++slot) {
                    if (slot >= parsed->cam_light_gates_matched.size() || !parsed->cam_light_gates_matched[slot]) {
                        return std::unexpected(std::format(
                            "GlobalAppearanceBundle::load_frozen_for_cameras: CameraLightGrid frame_gates missing local frame UID {} ('{}')",
                            local_cameras[slot].uid, local_cameras[slot].image_name));
                    }
                }
            }
        }

        FrozenAppearanceInstance out;
        out.frame_uid_to_compact_slot = std::move(uid_to_compact_slot);

        // Now checksum has passed: instantiate PPISP (once!) and resolve local_camera_id -> stage1_camera_id.
        std::unordered_map<int, int> local_cam_to_stage1_cam;
        if (!parsed->ppisp_blob.empty()) {
            auto inst = instantiate_ppisp_with_camera_map(
                parsed->ppisp_blob,
                parsed->ppisp_uid_to_name,
                total_iterations,
                local_cameras,
                allow_missing_frames,
                /*need_ppisp_instance=*/require_ppisp);
            if (!inst) {
                return std::unexpected(inst.error());
            }
            local_cam_to_stage1_cam = std::move(inst->local_cam_to_stage1_cam);
            if (require_ppisp) {
                out.ppisp = std::move(inst->ppisp);
            }
        } else if (!parsed->hdr.has_ppisp()) {
            // Only use identity camera_id mapping when the bundle contains no PPISP camera table.
            for (const int cid : unique_local_cam_ids) {
                local_cam_to_stage1_cam.emplace(cid, cid);
            }
        }

        std::unordered_map<int, int> local_cam_slot_map;
        const size_t num_local_phys_cams = unique_local_cam_ids.size();
        for (size_t k = 0; k < num_local_phys_cams; ++k) {
            local_cam_slot_map.emplace(unique_local_cam_ids[k], static_cast<int>(k));
        }

        // Assemble compact CameraLightGrid and CameraVeilingGlare CPU tensors.
        core::Tensor cam_light_cpu_f32;
        if (require_bilateral && parsed->hdr.has_cam_light()) {
            auto assembled = assemble_compact_phys_cam_tensor(
                unique_local_cam_ids,
                local_cam_to_stage1_cam,
                parsed->cam_light_table.slices_by_stage1_cam,
                {num_local_phys_cams,
                 static_cast<size_t>(parsed->cam_light_c),
                 static_cast<size_t>(parsed->cam_light_l),
                 static_cast<size_t>(parsed->cam_light_h),
                 static_cast<size_t>(parsed->cam_light_w)},
                parsed->cam_light_slice_elems,
                "CameraLightGrid");
            if (!assembled) {
                return std::unexpected(assembled.error());
            }
            cam_light_cpu_f32 = std::move(*assembled);
        }

        core::Tensor glare_cpu_f32;
        if (require_bilateral && parsed->hdr.has_glare()) {
            auto assembled = assemble_compact_phys_cam_tensor(
                unique_local_cam_ids,
                local_cam_to_stage1_cam,
                parsed->glare_table.slices_by_stage1_cam,
                {num_local_phys_cams,
                 size_t{3},
                 static_cast<size_t>(parsed->glare_h),
                 static_cast<size_t>(parsed->glare_w)},
                parsed->glare_slice_elems,
                "CameraVeilingGlare");
            if (!assembled) {
                return std::unexpected(assembled.error());
            }
            glare_cpu_f32 = std::move(*assembled);
        }

        try {
            if (require_skybox && !parsed->bg_blob.empty()) {
                auto bg = instantiate_bg_from_blob(parsed->bg_blob, parsed->hdr.bg_closed(), {});
                if (!bg) {
                    return std::unexpected(bg.error());
                }
                out.background_sh = std::move(*bg);
            }
            const bool bilat_lin = (parsed->hdr.flags & kFlagBilateralLinearLight) != 0u;
            if (parsed->bilat_subset_cpu_f32.is_valid()) {
                out.bilateral_grid = BilateralGrid::create_frozen(
                    std::move(parsed->bilat_subset_cpu_f32),
                    BilateralGridParameterization::ExposureChroma,
                    {},
                    bilat_lin);
            }
            if (cam_light_cpu_f32.is_valid()) {
                out.camera_light_grid = BilateralGrid::create_frozen(
                    std::move(cam_light_cpu_f32),
                    BilateralGridParameterization::ExposureChroma,
                    parsed->cam_light_gates_subset_cpu_f32,
                    bilat_lin);
                out.camera_light_slot_map = local_cam_slot_map;
                out.global_depth_bounds = parsed->depth_bounds;
            }
            if (glare_cpu_f32.is_valid()) {
                out.camera_veiling_glare = CameraVeilingGlare::create_frozen(std::move(glare_cpu_f32));
                if (out.camera_light_slot_map.empty()) {
                    out.camera_light_slot_map = local_cam_slot_map;
                }
            }
        } catch (const std::exception& e) {
            return std::unexpected(std::format(
                "GlobalAppearanceBundle::load_frozen_for_cameras: failed to construct frozen CUDA components: {}",
                e.what()));
        }

        if (require_bilateral && !out.bilateral_grid) {
            return std::unexpected(
                "GlobalAppearanceBundle::load_frozen_for_cameras: failed to construct required BilateralGrid");
        }
        return out;
    }

    std::expected<std::unique_ptr<BackgroundSH>, std::string> GlobalAppearanceBundle::load_background_sh_only(
        const std::filesystem::path& path,
        const BackgroundSHConfig& config) {
        const StreamParseOptions opts{
            .read_bg = true,
        };
        auto parsed = parse_v2_bundle_stream(path, opts);
        if (!parsed) {
            return std::unexpected(parsed.error());
        }
        if (!parsed->hdr.has_bg() || parsed->bg_blob.empty()) {
            return std::unique_ptr<BackgroundSH>{};
        }
        return instantiate_bg_from_blob(parsed->bg_blob, parsed->hdr.bg_closed(), config);
    }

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
                if (normalized.empty() || normalized.size() > kMaxImageNameBytes) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::capture: invalid image name for PPISP frame UID {}",
                        uid));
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
                bundle.ppisp_blob.assign(bytes.begin(), bytes.end());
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
                bundle.background_sh_blob.assign(bytes.begin(), bytes.end());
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
                std::string normalized = normalize_image_name(raw_name);
                if (normalized.empty() || normalized.size() > kMaxImageNameBytes) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::save_atomic: invalid image name for PPISP frame UID {}",
                        uid));
                }
                if (!seen_names.insert(normalized).second) {
                    return std::unexpected(std::format(
                        "GlobalAppearanceBundle::save_atomic: duplicate normalized image name '{}'",
                        normalized));
                }
                sorted_names.emplace_back(static_cast<int32_t>(uid), std::move(normalized));
            }
            std::sort(
                sorted_names.begin(), sorted_names.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
        }

        // Validate optional spatial sections upfront so partial/invalid bundles fail before touching disk.
        size_t bilat_slice_elems = 0;
        std::vector<std::string> bilat_norm_names;
        if (has_bilateral_grid) {
            if (bilateral_frame_names.size() > kMaxFrameNames) {
                return std::unexpected("GlobalAppearanceBundle::save_atomic: bilateral_frame_names exceeds limit");
            }
            const auto slice_elems = validated_slice_elements(
                bilateral_grid_w, bilateral_grid_h, bilateral_grid_l, bilateral_grid_channels, "BilateralGrid");
            if (!slice_elems) return std::unexpected(slice_elems.error());
            bilat_slice_elems = *slice_elems;
            const auto expected_elems = checked_mul_u64(
                static_cast<uint64_t>(bilateral_frame_names.size()), static_cast<uint64_t>(bilat_slice_elems));
            if (!expected_elems || bilateral_slices_fp16.size() != *expected_elems) {
                return std::unexpected("GlobalAppearanceBundle::save_atomic: bilateral_slices_fp16 size mismatch");
            }
            bilat_norm_names.reserve(bilateral_frame_names.size());
            std::unordered_set<std::string> seen;
            seen.reserve(bilateral_frame_names.size());
            for (const auto& raw_name : bilateral_frame_names) {
                std::string norm = normalize_image_name(raw_name);
                if (norm.empty() || norm.size() > kMaxImageNameBytes || !seen.insert(norm).second) {
                    return std::unexpected("GlobalAppearanceBundle::save_atomic: invalid or duplicate bilateral frame name");
                }
                bilat_norm_names.push_back(std::move(norm));
            }
            for (const uint16_t h16 : bilateral_slices_fp16) {
                if (!std::isfinite(fp16_to_float32(h16))) {
                    return std::unexpected("GlobalAppearanceBundle::save_atomic: non-finite FP16 bilateral slice value");
                }
            }
        }

        size_t cam_light_slice_elems = 0;
        std::vector<std::pair<std::string, float>> norm_gates;
        if (has_camera_light_grid) {
            if (camera_light_camera_ids.empty() || camera_light_camera_ids.size() > kMaxPhysCams ||
                camera_light_frame_gates.size() > kMaxFrameNames) {
                return std::unexpected("GlobalAppearanceBundle::save_atomic: invalid CameraLightGrid counts");
            }
            if (!valid_depth_bounds(global_depth_bounds)) {
                return std::unexpected("GlobalAppearanceBundle::save_atomic: invalid global_depth_bounds");
            }
            const auto slice_elems = validated_slice_elements(
                camera_light_grid_w, camera_light_grid_h, camera_light_grid_l, camera_light_grid_channels,
                "CameraLightGrid");
            if (!slice_elems) return std::unexpected(slice_elems.error());
            cam_light_slice_elems = *slice_elems;
            const auto expected_elems = checked_mul_u64(
                static_cast<uint64_t>(camera_light_camera_ids.size()), static_cast<uint64_t>(cam_light_slice_elems));
            if (!expected_elems || camera_light_slices_fp32.size() != *expected_elems) {
                return std::unexpected("GlobalAppearanceBundle::save_atomic: camera_light_slices_fp32 size mismatch");
            }
            std::unordered_set<int> seen_cids;
            for (const int cid : camera_light_camera_ids) {
                if (!seen_cids.insert(cid).second) {
                    return std::unexpected("GlobalAppearanceBundle::save_atomic: duplicate CameraLightGrid camera_id");
                }
            }
            for (const float v : camera_light_slices_fp32) {
                if (!std::isfinite(v)) {
                    return std::unexpected("GlobalAppearanceBundle::save_atomic: non-finite CameraLightGrid value");
                }
            }
            norm_gates.reserve(camera_light_frame_gates.size());
            std::unordered_set<std::string> seen_gates;
            seen_gates.reserve(camera_light_frame_gates.size());
            for (const auto& [raw_name, gate] : camera_light_frame_gates) {
                std::string norm = normalize_image_name(raw_name);
                if (norm.empty() || norm.size() > kMaxImageNameBytes || !seen_gates.insert(norm).second ||
                    !std::isfinite(gate)) {
                    return std::unexpected("GlobalAppearanceBundle::save_atomic: invalid or duplicate frame gate");
                }
                norm_gates.emplace_back(std::move(norm), std::clamp(gate, 0.0f, 1.0f));
            }
        }

        size_t glare_slice_elems = 0;
        if (has_camera_veiling_glare) {
            if (glare_camera_ids.empty() || glare_camera_ids.size() > kMaxPhysCams) {
                return std::unexpected("GlobalAppearanceBundle::save_atomic: invalid glare_camera_ids count");
            }
            const auto slice_elems = validated_glare_slice_elements(glare_height, glare_width);
            if (!slice_elems) return std::unexpected(slice_elems.error());
            glare_slice_elems = *slice_elems;
            const auto expected_elems = checked_mul_u64(
                static_cast<uint64_t>(glare_camera_ids.size()), static_cast<uint64_t>(glare_slice_elems));
            if (!expected_elems || glare_slices_fp32.size() != *expected_elems) {
                return std::unexpected("GlobalAppearanceBundle::save_atomic: glare_slices_fp32 size mismatch");
            }
            std::unordered_set<int> seen_cids;
            for (const int cid : glare_camera_ids) {
                if (!seen_cids.insert(cid).second) {
                    return std::unexpected("GlobalAppearanceBundle::save_atomic: duplicate glare camera_id");
                }
            }
            for (const float v : glare_slices_fp32) {
                if (!std::isfinite(v)) {
                    return std::unexpected("GlobalAppearanceBundle::save_atomic: non-finite glare slice value");
                }
            }
        }

        uint32_t flags = 0u;
        if (has_ppisp) flags |= kFlagHasPpisp;
        if (has_background_sh) {
            flags |= kFlagHasBackgroundSh;
            if (background_closed_black) flags |= kFlagBackgroundClosedBlack;
        }
        if (has_bilateral_grid) flags |= kFlagHasBilateralGrid;
        if (has_camera_light_grid) flags |= kFlagHasCameraLightGrid;
        if (has_camera_veiling_glare) flags |= kFlagHasCameraVeilingGlare;
        if (bilateral_linear_light) flags |= kFlagBilateralLinearLight;

        return write_bundle_atomic(
            path, flags, "GlobalAppearanceBundle::save_atomic",
            [&](HashedStreamWriter& writer) -> std::expected<void, std::string> {
                if (has_ppisp && !write_ppisp_section(writer, sorted_names, ppisp_blob)) {
                    return std::unexpected("GlobalAppearanceBundle::save_atomic: failed writing PPISP section");
                }
                if (has_background_sh && !write_bg_section(writer, background_sh_blob)) {
                    return std::unexpected("GlobalAppearanceBundle::save_atomic: failed writing BackgroundSH section");
                }
                if (has_bilateral_grid) {
                    if (!(writer.write_hashed_i32(bilateral_grid_w) &&
                          writer.write_hashed_i32(bilateral_grid_h) &&
                          writer.write_hashed_i32(bilateral_grid_l) &&
                          writer.write_hashed_i32(bilateral_grid_channels) &&
                          writer.write_hashed_u32(static_cast<uint32_t>(bilat_norm_names.size())))) {
                        return std::unexpected("GlobalAppearanceBundle::save_atomic: failed writing BilateralGrid header");
                    }
                    for (size_t i = 0; i < bilat_norm_names.size(); ++i) {
                        if (!writer.write_hashed_string(bilat_norm_names[i]) ||
                            !writer.write_hashed_u16_span(std::span<const uint16_t>(
                                bilateral_slices_fp16.data() + i * bilat_slice_elems, bilat_slice_elems))) {
                            return std::unexpected("GlobalAppearanceBundle::save_atomic: failed writing BilateralGrid slice");
                        }
                    }
                }
                if (has_camera_light_grid) {
                    if (!(writer.write_hashed_i32(camera_light_grid_w) &&
                          writer.write_hashed_i32(camera_light_grid_h) &&
                          writer.write_hashed_i32(camera_light_grid_l) &&
                          writer.write_hashed_i32(camera_light_grid_channels) &&
                          writer.write_hashed_f32(global_depth_bounds.log_lo) &&
                          writer.write_hashed_f32(global_depth_bounds.log_hi) &&
                          writer.write_hashed_f32(global_depth_bounds.max_d) &&
                          writer.write_hashed_u32(static_cast<uint32_t>(camera_light_camera_ids.size())))) {
                        return std::unexpected("GlobalAppearanceBundle::save_atomic: failed writing CameraLightGrid header");
                    }
                    for (size_t i = 0; i < camera_light_camera_ids.size(); ++i) {
                        if (!writer.write_hashed_i32(static_cast<int32_t>(camera_light_camera_ids[i])) ||
                            !writer.write_hashed_f32_span(std::span<const float>(
                                camera_light_slices_fp32.data() + i * cam_light_slice_elems, cam_light_slice_elems))) {
                            return std::unexpected("GlobalAppearanceBundle::save_atomic: failed writing CameraLightGrid slice");
                        }
                    }
                    if (!writer.write_hashed_u32(static_cast<uint32_t>(norm_gates.size()))) {
                        return std::unexpected("GlobalAppearanceBundle::save_atomic: failed writing gate count");
                    }
                    for (const auto& [name, gate] : norm_gates) {
                        if (!writer.write_hashed_string(name) || !writer.write_hashed_f32(gate)) {
                            return std::unexpected("GlobalAppearanceBundle::save_atomic: failed writing frame gate");
                        }
                    }
                }
                if (has_camera_veiling_glare) {
                    if (!(writer.write_hashed_i32(glare_height) &&
                          writer.write_hashed_i32(glare_width) &&
                          writer.write_hashed_u32(static_cast<uint32_t>(glare_camera_ids.size())))) {
                        return std::unexpected("GlobalAppearanceBundle::save_atomic: failed writing glare header");
                    }
                    for (size_t i = 0; i < glare_camera_ids.size(); ++i) {
                        if (!writer.write_hashed_i32(static_cast<int32_t>(glare_camera_ids[i])) ||
                            !writer.write_hashed_f32_span(std::span<const float>(
                                glare_slices_fp32.data() + i * glare_slice_elems, glare_slice_elems))) {
                            return std::unexpected("GlobalAppearanceBundle::save_atomic: failed writing glare slice");
                        }
                    }
                }
                return {};
            });
    }

    std::expected<GlobalAppearanceBundle, std::string> GlobalAppearanceBundle::load(
        const std::filesystem::path& path) {
        const StreamParseOptions opts{
            .read_ppisp = true,
            .read_bg = true,
            .read_bilat_full = true,
            .read_cam_light_full = true,
            .read_glare_full = true,
        };
        auto parsed = parse_v2_bundle_stream(path, opts);
        if (!parsed) {
            return std::unexpected(parsed.error());
        }

        GlobalAppearanceBundle bundle;
        bundle.has_ppisp = parsed->hdr.has_ppisp();
        bundle.has_background_sh = parsed->hdr.has_bg();
        bundle.background_closed_black = parsed->hdr.bg_closed();
        bundle.has_bilateral_grid = parsed->hdr.has_bilat();
        bundle.has_camera_light_grid = parsed->hdr.has_cam_light();
        bundle.has_camera_veiling_glare = parsed->hdr.has_glare();
        bundle.bilateral_linear_light = (parsed->hdr.flags & kFlagBilateralLinearLight) != 0u;

        bundle.ppisp_uid_to_name = std::move(parsed->ppisp_uid_to_name);
        bundle.ppisp_blob = std::move(parsed->ppisp_blob);
        bundle.background_sh_blob = std::move(parsed->bg_blob);

        bundle.bilateral_grid_w = parsed->bilat_w;
        bundle.bilateral_grid_h = parsed->bilat_h;
        bundle.bilateral_grid_l = parsed->bilat_l;
        bundle.bilateral_grid_channels = parsed->bilat_c;
        bundle.bilateral_frame_names = std::move(parsed->bilat_all_names);
        bundle.bilateral_slices_fp16 = std::move(parsed->bilat_all_fp16);

        bundle.camera_light_grid_w = parsed->cam_light_w;
        bundle.camera_light_grid_h = parsed->cam_light_h;
        bundle.camera_light_grid_l = parsed->cam_light_l;
        bundle.camera_light_grid_channels = parsed->cam_light_c;
        if (parsed->depth_bounds.has_value()) {
            bundle.global_depth_bounds = *parsed->depth_bounds;
        }
        bundle.camera_light_camera_ids = std::move(parsed->cam_light_table.camera_ids);
        bundle.camera_light_slices_fp32 = std::move(parsed->cam_light_table.packed_slices_fp32);
        bundle.camera_light_frame_gates = std::move(parsed->cam_light_all_gates);

        bundle.glare_height = parsed->glare_h;
        bundle.glare_width = parsed->glare_w;
        bundle.glare_camera_ids = std::move(parsed->glare_table.camera_ids);
        bundle.glare_slices_fp32 = std::move(parsed->glare_table.packed_slices_fp32);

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
        auto parsed = deserialize_and_validate_ppisp(ppisp_blob, ppisp_uid_to_name, total_iterations);
        if (!parsed) {
            return std::unexpected(parsed.error());
        }
        if (auto r = rename_ppisp_uids_in_place(
                *parsed->ppisp, parsed->name_to_stage1_uid, local_uid_names, allow_missing_frames);
            !r) {
            return std::unexpected(r.error());
        }
        return std::move(parsed->ppisp);
    }

    std::expected<std::unique_ptr<PPISP>, std::string> GlobalAppearanceBundle::instantiate_ppisp_for_cameras(
        const int total_iterations,
        const std::vector<LocalCameraMapping>& local_cameras,
        const bool allow_missing_frames) const {
        if (!has_ppisp || ppisp_blob.empty()) {
            return std::unexpected(
                "GlobalAppearanceBundle::instantiate_ppisp_for_cameras: bundle does not contain PPISP state");
        }
        auto res = instantiate_ppisp_with_camera_map(
            ppisp_blob, ppisp_uid_to_name, total_iterations, local_cameras, allow_missing_frames,
            /*need_ppisp_instance=*/true);
        if (!res) {
            return std::unexpected(res.error());
        }
        return std::move(res->ppisp);
    }

    std::expected<std::unique_ptr<BackgroundSH>, std::string> GlobalAppearanceBundle::instantiate_background_sh(
        const BackgroundSHConfig& config) const {
        if (!has_background_sh || background_sh_blob.empty()) {
            return std::unexpected(
                "GlobalAppearanceBundle::instantiate_background_sh: bundle does not contain BackgroundSH state");
        }
        return instantiate_bg_from_blob(background_sh_blob, background_closed_black, config);
    }

} // namespace geosun::splat::training
