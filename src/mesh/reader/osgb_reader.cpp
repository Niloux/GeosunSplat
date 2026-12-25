/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/reader/osgb_reader.hpp"

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"

#include <stb_image.h>
#include <turbojpeg.h>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace geosun::splat::mesh {

    namespace {

        constexpr std::uint32_t kOsgHeaderLow = 0x6C910EA1u;
        constexpr std::uint32_t kOsgHeaderHigh = 0x1AFB4545u;
        constexpr std::uint32_t kOsgWriteScene = 1u;
        constexpr std::uint32_t kOsgWriteObject = 3u;
        constexpr std::uint32_t kMinOsgVersion = 80u;
        constexpr std::uint32_t kMaxOsgVersion = 115u;

        constexpr std::uint32_t kAttrCustomDomains = 0x01u;
        constexpr std::uint32_t kAttrUseSchema = 0x02u;
        constexpr std::uint32_t kAttrBinaryBrackets = 0x04u;

        constexpr std::size_t kMaxDecompressedBytes = 512ULL * 1024ULL * 1024ULL;
        constexpr std::size_t kMaxSingleImageBytes = 256ULL * 1024ULL * 1024ULL;
        constexpr std::size_t kMaxMetadataBytes = 1ULL * 1024ULL * 1024ULL;
        constexpr std::size_t kZlibChunkBytes = 65536u;
        constexpr std::uint32_t kMaxDomains = 1024u;
        constexpr std::uint32_t kMaxMipLevels = 32u;
        constexpr std::uint32_t kMaxContainerEntries = 1048576u;
        constexpr std::uint64_t kMaxTotalTileIndices = 64000000u;
        constexpr int kMaxRecursionDepth = 128;

        constexpr std::int32_t kImageInlineData = 0;
        constexpr std::int32_t kImageInlineFile = 1;
        constexpr std::int32_t kImageExternal = 2;

        constexpr std::int32_t kGlTriangles = 0x0004;
        constexpr std::int32_t kGlTriangleStrip = 0x0005;
        constexpr std::int32_t kGlTriangleFan = 0x0006;

        constexpr std::int32_t kGlUnsignedByte = 0x1401;
        constexpr std::int32_t kGlRed = 0x1903;
        constexpr std::int32_t kGlRgb = 0x1907;
        constexpr std::int32_t kGlRgba = 0x1908;
        constexpr std::int32_t kGlLuminance = 0x1909;
        constexpr std::int32_t kGlLuminanceAlpha = 0x190A;
        constexpr std::int32_t kGlBgra = 0x80E1;

        constexpr std::int32_t kGlCompressedRgbDxt1 = 0x83F0;
        constexpr std::int32_t kGlCompressedRgbaDxt1 = 0x83F1;
        constexpr std::int32_t kGlCompressedRgbaDxt5 = 0x83F3;

        constexpr std::int32_t kBindOff = 0;
        constexpr std::int32_t kBindOverall = 1;

        constexpr std::int32_t kIdDrawArrays = 50;
        constexpr std::int32_t kIdDrawArrayLength = 51;
        constexpr std::int32_t kIdDrawElementsUByte = 52;
        constexpr std::int32_t kIdDrawElementsUShort = 53;
        constexpr std::int32_t kIdDrawElementsUInt = 54;

        constexpr std::int32_t kIdVec4ubArray = 11;
        constexpr std::int32_t kIdVec2Array = 15;
        constexpr std::int32_t kIdVec3Array = 16;
        constexpr std::int32_t kIdVec4Array = 17;
        constexpr std::int32_t kIdVec3ubArray = 20;
        constexpr std::int32_t kIdVec2dArray = 24;
        constexpr std::int32_t kIdVec3dArray = 25;
        constexpr std::int32_t kIdVec4dArray = 26;

        constexpr std::int32_t kIdByteArray = 1;
        constexpr std::int32_t kIdShortArray = 2;
        constexpr std::int32_t kIdIntArray = 3;
        constexpr std::int32_t kIdUByteArray = 4;
        constexpr std::int32_t kIdUShortArray = 5;
        constexpr std::int32_t kIdUIntArray = 6;
        constexpr std::int32_t kIdFloatArray = 7;
        constexpr std::int32_t kIdDoubleArray = 8;
        constexpr std::int32_t kIdVec2bArray = 9;
        constexpr std::int32_t kIdVec3bArray = 10;
        constexpr std::int32_t kIdVec2sArray = 12;
        constexpr std::int32_t kIdVec3sArray = 13;
        constexpr std::int32_t kIdVec4sArray = 14;
        constexpr std::int32_t kIdVec4bArray = 18;
        constexpr std::int32_t kIdVec2ubArray = 19;
        constexpr std::int32_t kIdVec2usArray = 21;
        constexpr std::int32_t kIdVec3usArray = 22;
        constexpr std::int32_t kIdVec4usArray = 23;

        [[nodiscard]] char ascii_lower(const char c) noexcept {
            return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
        }

        [[nodiscard]] bool iequals_ascii(const std::string_view a, const std::string_view b) noexcept {
            if (a.size() != b.size()) {
                return false;
            }
            for (std::size_t i = 0; i < a.size(); ++i) {
                if (ascii_lower(a[i]) != ascii_lower(b[i])) {
                    return false;
                }
            }
            return true;
        }

        [[nodiscard]] bool istarts_with_ascii(const std::string_view s, const std::string_view prefix) noexcept {
            return s.size() >= prefix.size() && iequals_ascii(s.substr(0u, prefix.size()), prefix);
        }

        [[nodiscard]] bool iends_with_ascii(const std::string_view s, const std::string_view suffix) noexcept {
            return s.size() >= suffix.size() &&
                   iequals_ascii(s.substr(s.size() - suffix.size()), suffix);
        }

        [[nodiscard]] std::string_view trim_ascii_ws(std::string_view sv) noexcept {
            auto is_ws = [](const char c) {
                return c == ' ' || c == '\t' || c == '\r' || c == '\n';
            };
            while (!sv.empty() && is_ws(sv.front())) {
                sv.remove_prefix(1u);
            }
            while (!sv.empty() && is_ws(sv.back())) {
                sv.remove_suffix(1u);
            }
            return sv;
        }

        [[nodiscard]] bool is_finite_dvec3(const glm::dvec3& v) noexcept {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        }

        [[nodiscard]] bool is_finite_vec3(const glm::vec3& v) noexcept {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        }

        [[nodiscard]] bool is_finite_vec2(const glm::vec2& v) noexcept {
            return std::isfinite(v.x) && std::isfinite(v.y);
        }

        [[nodiscard]] bool is_identity_dmat4(const glm::dmat4& m) noexcept {
            return m[0][0] == 1.0 && m[0][1] == 0.0 && m[0][2] == 0.0 && m[0][3] == 0.0 &&
                   m[1][0] == 0.0 && m[1][1] == 1.0 && m[1][2] == 0.0 && m[1][3] == 0.0 &&
                   m[2][0] == 0.0 && m[2][1] == 0.0 && m[2][2] == 1.0 && m[2][3] == 0.0 &&
                   m[3][0] == 0.0 && m[3][1] == 0.0 && m[3][2] == 0.0 && m[3][3] == 1.0;
        }

        [[nodiscard]] bool is_finite_dmat4(const glm::dmat4& m) noexcept {
            for (int c = 0; c < 4; ++c) {
                for (int r = 0; r < 4; ++r) {
                    if (!std::isfinite(m[c][r])) {
                        return false;
                    }
                }
            }
            return true;
        }

        [[nodiscard]] std::uint8_t unit_float_to_u8(const float v) noexcept {
            if (!std::isfinite(v) || v <= 0.0f) {
                return 0u;
            }
            if (v >= 1.0f) {
                return 255u;
            }
            return static_cast<std::uint8_t>(std::lround(v * 255.0f));
        }

        [[nodiscard]] bool is_known_compressed_gl_format(const std::int32_t fmt) noexcept {
            // Known S3TC / RGTC / BPTC / ETC / ASTC / PVRTC compressed GL enums.
            return (fmt >= 0x83F0 && fmt <= 0x83F3) || // S3TC DXT1/DXT3/DXT5
                   (fmt >= 0x8C00 && fmt <= 0x8C03) || // PVRTC
                   (fmt >= 0x8C4C && fmt <= 0x8C4F) || // SRGB S3TC
                   fmt == 0x8D64 ||                    // ETC1_RGB8_OES
                   (fmt >= 0x8DBB && fmt <= 0x8DBE) || // RGTC1/2
                   (fmt >= 0x8E8C && fmt <= 0x8E8F) || // BPTC BC6H/BC7
                   (fmt >= 0x9270 && fmt <= 0x9279) || // EAC/ETC2
                   (fmt >= 0x93B0 && fmt <= 0x93BD) || // ASTC LDR
                   (fmt >= 0x93D0 && fmt <= 0x93DD);   // ASTC SRGB
        }

        [[nodiscard]] bool is_supported_s3tc_format(
            const std::int32_t fmt,
            OsgbTextureFormat& out_format,
            std::uint32_t& out_block_bytes) noexcept {
            if (fmt == kGlCompressedRgbDxt1 || fmt == kGlCompressedRgbaDxt1) {
                out_format = OsgbTextureFormat::Bc1;
                out_block_bytes = 8u;
                return true;
            }
            if (fmt == kGlCompressedRgbaDxt5) {
                out_format = OsgbTextureFormat::Bc3;
                out_block_bytes = 16u;
                return true;
            }
            return false;
        }

        [[nodiscard]] std::expected<std::filesystem::path, std::string> resolve_safe_relative_path(
            const std::filesystem::path& base_dir,
            const std::string_view raw_rel,
            const std::string_view label) {
            if (raw_rel.empty()) {
                return std::unexpected(std::format("Empty relative {} path in OSGB", label));
            }
            if (raw_rel.find('\0') != std::string_view::npos) {
                return std::unexpected(std::format("NUL byte in OSGB {} path", label));
            }
            if (raw_rel.front() == '/' || raw_rel.front() == '\\') {
                return std::unexpected(std::format(
                    "Absolute OSGB {} path '{}' is rejected", label, raw_rel));
            }
            if (raw_rel.find(':') != std::string_view::npos) {
                return std::unexpected(std::format(
                    "Drive or scheme qualifier in OSGB {} path '{}' is rejected", label, raw_rel));
            }

            std::string normalized;
            normalized.reserve(raw_rel.size());
            std::size_t pos = 0u;
            while (pos < raw_rel.size()) {
                const std::size_t next = raw_rel.find_first_of("/\\", pos);
                const std::size_t len = (next == std::string_view::npos) ? (raw_rel.size() - pos) : (next - pos);
                const std::string_view seg = raw_rel.substr(pos, len);
                if (seg == "..") {
                    return std::unexpected(std::format(
                        "Path traversal '..' in OSGB {} path '{}' is rejected", label, raw_rel));
                }
                if (!seg.empty() && seg != ".") {
                    if (!normalized.empty()) {
                        normalized.push_back('/');
                    }
                    normalized.append(seg);
                }
                if (next == std::string_view::npos) {
                    break;
                }
                pos = next + 1u;
            }

            if (normalized.empty()) {
                return std::unexpected(std::format(
                    "Invalid OSGB {} path '{}'", label, raw_rel));
            }

            std::filesystem::path rel_path = core::utf8_to_path(normalized).lexically_normal();
            if (rel_path.is_absolute() || rel_path.has_root_name() || rel_path.has_root_directory()) {
                return std::unexpected(std::format(
                    "OSGB {} path '{}' resolved as absolute", label, raw_rel));
            }
            for (const auto& part : rel_path) {
                if (part == "..") {
                    return std::unexpected(std::format(
                        "OSGB {} path '{}' escapes base directory", label, raw_rel));
                }
            }
            return base_dir / rel_path;
        }

        [[nodiscard]] std::expected<std::vector<std::uint8_t>, std::string> read_file_bytes_checked(
            const std::filesystem::path& path,
            const std::size_t max_bytes,
            const std::string_view label) {
            std::error_code ec;
            const auto sz = core::native_fs::file_size(path, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed stating {} '{}': {}", label, core::path_to_utf8(path), ec.message()));
            }
            if (sz > max_bytes) {
                return std::unexpected(std::format(
                    "{} '{}' exceeds size cap ({} > {} bytes)",
                    label, core::path_to_utf8(path), static_cast<std::uint64_t>(sz), max_bytes));
            }

            std::ifstream in;
            if (!core::open_file_for_read(path, std::ios::binary, in) || !in) {
                return std::unexpected(std::format(
                    "Failed opening {} '{}'", label, core::path_to_utf8(path)));
            }
            std::vector<std::uint8_t> buf(static_cast<std::size_t>(sz));
            if (sz > 0u) {
                in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
                if (static_cast<std::size_t>(in.gcount()) != buf.size()) {
                    return std::unexpected(std::format(
                        "Short read while reading {} '{}'", label, core::path_to_utf8(path)));
                }
            }
            return buf;
        }

        struct ZStreamGuard {
            z_stream strm{};
            bool active = false;
            ~ZStreamGuard() noexcept {
                if (active) {
                    (void)inflateEnd(&strm);
                }
            }
        };

        [[nodiscard]] std::expected<std::vector<std::uint8_t>, std::string> decompress_zlib_or_gzip(
            const std::uint8_t* src,
            const std::size_t src_len,
            const std::size_t max_output_bytes) {
            if (src_len == 0u) {
                return std::unexpected("Empty zlib/gzip stream in OSGB");
            }

            ZStreamGuard guard;
            // 32 + MAX_WBITS enables automatic zlib and gzip header detection.
            const int init_rc = inflateInit2(&guard.strm, 32 + MAX_WBITS);
            if (init_rc != Z_OK) {
                return std::unexpected(std::format("zlib inflateInit2 failed ({})", init_rc));
            }
            guard.active = true;

            std::vector<std::uint8_t> out;
            out.reserve(std::min<std::size_t>(src_len * 4u, 1024u * 1024u));
            std::array<std::uint8_t, kZlibChunkBytes> chunk{};

            std::size_t in_offset = 0u;
            int ret = Z_OK;
            while (true) {
                if (guard.strm.avail_in == 0u && in_offset < src_len) {
                    const std::size_t take = std::min<std::size_t>(
                        src_len - in_offset, static_cast<std::size_t>(std::numeric_limits<uInt>::max()));
                    guard.strm.next_in = const_cast<Bytef*>(src + in_offset);
                    guard.strm.avail_in = static_cast<uInt>(take);
                    in_offset += take;
                }

                guard.strm.next_out = chunk.data();
                guard.strm.avail_out = static_cast<uInt>(chunk.size());
                ret = inflate(&guard.strm, Z_NO_FLUSH);
                const std::size_t produced = chunk.size() - static_cast<std::size_t>(guard.strm.avail_out);
                if (produced > 0u) {
                    if (produced > max_output_bytes - out.size()) {
                        return std::unexpected(std::format(
                            "Decompressed OSGB payload exceeds {} MiB limit",
                            max_output_bytes / (1024ULL * 1024ULL)));
                    }
                    out.insert(out.end(), chunk.data(), chunk.data() + produced);
                }

                if (ret == Z_STREAM_END) {
                    break;
                }
                if (ret != Z_OK) {
                    return std::unexpected(std::format("zlib inflate failed ({})", ret));
                }
                if (produced == 0u && guard.strm.avail_in == 0u && in_offset >= src_len) {
                    return std::unexpected("Truncated zlib/gzip stream in OSGB");
                }
            }
            return out;
        }

        struct TjHandleGuard {
            tjhandle handle = nullptr;
            ~TjHandleGuard() noexcept {
                if (handle != nullptr) {
                    (void)tjDestroy(handle);
                }
            }
        };

        struct StbiPixelsGuard {
            stbi_uc* ptr = nullptr;
            ~StbiPixelsGuard() noexcept {
                if (ptr != nullptr) {
                    stbi_image_free(ptr);
                }
            }
        };

        [[nodiscard]] std::expected<OsgbTexturePayload, std::string> decode_encoded_image_bytes(
            const std::uint8_t* data,
            const std::size_t size,
            const std::string_view source_name) {
            if (size == 0u || size > kMaxSingleImageBytes) {
                return std::unexpected(std::format(
                    "Invalid encoded image byte size {} for '{}'", size, source_name));
            }
            if (size > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                return std::unexpected(std::format(
                    "Encoded image '{}' exceeds decoder size limit", source_name));
            }

            OsgbTexturePayload payload;
            payload.format = OsgbTextureFormat::Rgba8;
            payload.source_name = std::string(source_name);

            const bool is_jpeg = size >= 2u && data[0] == 0xFFu && data[1] == 0xD8u;
            if (is_jpeg) {
                TjHandleGuard tj;
                tj.handle = tjInitDecompress();
                if (tj.handle == nullptr) {
                    return std::unexpected("tjInitDecompress failed");
                }
                int w = 0;
                int h = 0;
                int subsamp = 0;
                int colorspace = 0;
                if (tjDecompressHeader3(
                        tj.handle,
                        data,
                        static_cast<unsigned long>(size),
                        &w,
                        &h,
                        &subsamp,
                        &colorspace) != 0) {
                    return std::unexpected(std::format(
                        "Failed parsing JPEG header for '{}': {}", source_name, tjGetErrorStr2(tj.handle)));
                }
                if (w <= 0 || h <= 0) {
                    return std::unexpected(std::format(
                        "Invalid JPEG dimensions {}x{} for '{}'", w, h, source_name));
                }
                const std::uint64_t total_bytes =
                    static_cast<std::uint64_t>(w) * static_cast<std::uint64_t>(h) * 4ULL;
                if (total_bytes > kMaxSingleImageBytes) {
                    return std::unexpected(std::format(
                        "Decoded JPEG '{}' exceeds {} MiB limit ({}x{})",
                        source_name, kMaxSingleImageBytes / (1024ULL * 1024ULL), w, h));
                }

                payload.width = static_cast<std::uint32_t>(w);
                payload.height = static_cast<std::uint32_t>(h);
                payload.bytes.resize(static_cast<std::size_t>(total_bytes));
                if (tjDecompress2(
                        tj.handle,
                        data,
                        static_cast<unsigned long>(size),
                        payload.bytes.data(),
                        w,
                        w * 4,
                        h,
                        TJPF_RGBA,
                        0) != 0) {
                    return std::unexpected(std::format(
                        "Failed decoding JPEG '{}': {}", source_name, tjGetErrorStr2(tj.handle)));
                }
                payload.mips.push_back(OsgbMipLevel{
                    .width = payload.width,
                    .height = payload.height,
                    .row_pitch = payload.width * 4u,
                    .byte_offset = 0u,
                    .byte_size = payload.bytes.size(),
                });
                return payload;
            }

            int w = 0;
            int h = 0;
            int comp = 0;
            if (stbi_info_from_memory(data, static_cast<int>(size), &w, &h, &comp) == 0) {
                return std::unexpected(std::format(
                    "Unsupported or corrupt inline image '{}' ({})",
                    source_name, stbi_failure_reason() != nullptr ? stbi_failure_reason() : "unknown"));
            }
            if (w <= 0 || h <= 0) {
                return std::unexpected(std::format(
                    "Invalid image dimensions {}x{} for '{}'", w, h, source_name));
            }
            const std::uint64_t total_bytes =
                static_cast<std::uint64_t>(w) * static_cast<std::uint64_t>(h) * 4ULL;
            if (total_bytes > kMaxSingleImageBytes) {
                return std::unexpected(std::format(
                    "Decoded image '{}' exceeds {} MiB limit ({}x{})",
                    source_name, kMaxSingleImageBytes / (1024ULL * 1024ULL), w, h));
            }

            StbiPixelsGuard px;
            px.ptr = stbi_load_from_memory(data, static_cast<int>(size), &w, &h, &comp, 4);
            if (px.ptr == nullptr) {
                return std::unexpected(std::format(
                    "Failed decoding image '{}': {}",
                    source_name, stbi_failure_reason() != nullptr ? stbi_failure_reason() : "unknown"));
            }

            payload.width = static_cast<std::uint32_t>(w);
            payload.height = static_cast<std::uint32_t>(h);
            payload.bytes.assign(px.ptr, px.ptr + static_cast<std::size_t>(total_bytes));
            payload.mips.push_back(OsgbMipLevel{
                .width = payload.width,
                .height = payload.height,
                .row_pitch = payload.width * 4u,
                .byte_offset = 0u,
                .byte_size = payload.bytes.size(),
            });
            return payload;
        }

        void flip_dxt_block_vertical(
            std::uint8_t* block,
            const OsgbTextureFormat format,
            const std::uint32_t active_h) noexcept {
            if (active_h <= 1u) {
                return;
            }
            auto flip_color_indices = [active_h](std::uint8_t* idx) noexcept {
                if (active_h >= 4u) {
                    std::swap(idx[0], idx[3]);
                    std::swap(idx[1], idx[2]);
                } else if (active_h == 3u) {
                    std::swap(idx[0], idx[2]);
                } else if (active_h == 2u) {
                    std::swap(idx[0], idx[1]);
                }
            };
            if (format == OsgbTextureFormat::Bc1) {
                // DXT1 block: [0..1] color0, [2..3] color1, [4..7] 4 rows x 4x2-bit color indices.
                flip_color_indices(block + 4u);
                return;
            }
            // DXT5 block: [0..1] alpha0/1, [2..7] 4 rows x 4x3-bit (12-bit) alpha indices,
            // [8..11] color0/1, [12..15] 4 rows x 4x2-bit color indices.
            std::uint64_t alpha_bits = 0u;
            for (int i = 0; i < 6; ++i) {
                alpha_bits |= static_cast<std::uint64_t>(block[2u + static_cast<std::size_t>(i)])
                              << (static_cast<unsigned>(i) * 8u);
            }
            std::array<std::uint16_t, 4> rows = {
                static_cast<std::uint16_t>((alpha_bits >> 0u) & 0x0FFFu),
                static_cast<std::uint16_t>((alpha_bits >> 12u) & 0x0FFFu),
                static_cast<std::uint16_t>((alpha_bits >> 24u) & 0x0FFFu),
                static_cast<std::uint16_t>((alpha_bits >> 36u) & 0x0FFFu),
            };
            if (active_h >= 4u) {
                std::swap(rows[0], rows[3]);
                std::swap(rows[1], rows[2]);
            } else if (active_h == 3u) {
                std::swap(rows[0], rows[2]);
            } else if (active_h == 2u) {
                std::swap(rows[0], rows[1]);
            }
            const std::uint64_t flipped_bits =
                static_cast<std::uint64_t>(rows[0]) |
                (static_cast<std::uint64_t>(rows[1]) << 12u) |
                (static_cast<std::uint64_t>(rows[2]) << 24u) |
                (static_cast<std::uint64_t>(rows[3]) << 36u);
            for (int i = 0; i < 6; ++i) {
                block[2u + static_cast<std::size_t>(i)] =
                    static_cast<std::uint8_t>((flipped_bits >> (static_cast<unsigned>(i) * 8u)) & 0xFFu);
            }
            flip_color_indices(block + 12u);
        }

        void flip_dxt_mip_vertical(
            std::uint8_t* mip_data,
            const OsgbTextureFormat format,
            const std::uint32_t mip_w,
            const std::uint32_t mip_h,
            const std::uint32_t row_pitch,
            const std::uint32_t block_bytes) {
            const std::uint32_t blocks_x = (mip_w + 3u) / 4u;
            const std::uint32_t blocks_y = (mip_h + 3u) / 4u;
            std::vector<std::uint8_t> row_tmp;
            if (blocks_y > 1u) {
                row_tmp.resize(row_pitch);
                for (std::uint32_t by = 0u; by < blocks_y / 2u; ++by) {
                    const std::uint32_t opp_by = blocks_y - 1u - by;
                    std::uint8_t* top = mip_data + static_cast<std::size_t>(by) * row_pitch;
                    std::uint8_t* bot = mip_data + static_cast<std::size_t>(opp_by) * row_pitch;
                    std::memcpy(row_tmp.data(), top, row_pitch);
                    std::memcpy(top, bot, row_pitch);
                    std::memcpy(bot, row_tmp.data(), row_pitch);
                }
            }
            for (std::uint32_t by = 0u; by < blocks_y; ++by) {
                const std::uint32_t orig_by = (blocks_y > 1u) ? (blocks_y - 1u - by) : by;
                const std::uint32_t active_h = std::min(4u, mip_h - orig_by * 4u);
                std::uint8_t* row = mip_data + static_cast<std::size_t>(by) * row_pitch;
                for (std::uint32_t bx = 0u; bx < blocks_x; ++bx) {
                    flip_dxt_block_vertical(row + static_cast<std::size_t>(bx) * block_bytes, format, active_h);
                }
            }
        }

        [[nodiscard]] std::uint16_t read_le16(const std::uint8_t* p) noexcept {
            return static_cast<std::uint16_t>(
                static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8u));
        }

        [[nodiscard]] std::array<std::uint8_t, 3> decode_rgb565(const std::uint16_t c) noexcept {
            const std::uint32_t r5 = (c >> 11u) & 0x1Fu;
            const std::uint32_t g6 = (c >> 5u) & 0x3Fu;
            const std::uint32_t b5 = c & 0x1Fu;
            return {
                static_cast<std::uint8_t>((r5 << 3u) | (r5 >> 2u)),
                static_cast<std::uint8_t>((g6 << 2u) | (g6 >> 4u)),
                static_cast<std::uint8_t>((b5 << 3u) | (b5 >> 2u)),
            };
        }

        void decode_bc1_color_block(
            const std::uint8_t* blk,
            const bool allow_1bit_alpha,
            std::array<std::array<std::uint8_t, 4>, 16>& out_rgba) noexcept {
            const std::uint16_t c0 = read_le16(blk);
            const std::uint16_t c1 = read_le16(blk + 2u);
            const auto rgb0 = decode_rgb565(c0);
            const auto rgb1 = decode_rgb565(c1);

            std::array<std::array<std::uint8_t, 4>, 4> pal{};
            pal[0] = {rgb0[0], rgb0[1], rgb0[2], 255u};
            pal[1] = {rgb1[0], rgb1[1], rgb1[2], 255u};
            if (!allow_1bit_alpha || c0 > c1) {
                pal[2] = {
                    static_cast<std::uint8_t>((2u * rgb0[0] + rgb1[0]) / 3u),
                    static_cast<std::uint8_t>((2u * rgb0[1] + rgb1[1]) / 3u),
                    static_cast<std::uint8_t>((2u * rgb0[2] + rgb1[2]) / 3u),
                    255u,
                };
                pal[3] = {
                    static_cast<std::uint8_t>((rgb0[0] + 2u * rgb1[0]) / 3u),
                    static_cast<std::uint8_t>((rgb0[1] + 2u * rgb1[1]) / 3u),
                    static_cast<std::uint8_t>((rgb0[2] + 2u * rgb1[2]) / 3u),
                    255u,
                };
            } else {
                pal[2] = {
                    static_cast<std::uint8_t>((rgb0[0] + rgb1[0]) / 2u),
                    static_cast<std::uint8_t>((rgb0[1] + rgb1[1]) / 2u),
                    static_cast<std::uint8_t>((rgb0[2] + rgb1[2]) / 2u),
                    255u,
                };
                pal[3] = {0u, 0u, 0u, 0u};
            }

            for (std::uint32_t ly = 0u; ly < 4u; ++ly) {
                const std::uint8_t row_bits = blk[4u + ly];
                for (std::uint32_t lx = 0u; lx < 4u; ++lx) {
                    const std::uint32_t idx = (row_bits >> (lx * 2u)) & 0x3u;
                    out_rgba[ly * 4u + lx] = pal[idx];
                }
            }
        }

        void decode_bc3_alpha_block(
            const std::uint8_t* blk,
            std::array<std::uint8_t, 16>& out_alpha) noexcept {
            const std::uint32_t a0 = blk[0];
            const std::uint32_t a1 = blk[1];
            std::array<std::uint8_t, 8> pal{};
            pal[0] = static_cast<std::uint8_t>(a0);
            pal[1] = static_cast<std::uint8_t>(a1);
            if (a0 > a1) {
                for (std::uint32_t i = 1u; i <= 6u; ++i) {
                    pal[i + 1u] = static_cast<std::uint8_t>(((7u - i) * a0 + i * a1) / 7u);
                }
            } else {
                for (std::uint32_t i = 1u; i <= 4u; ++i) {
                    pal[i + 1u] = static_cast<std::uint8_t>(((5u - i) * a0 + i * a1) / 5u);
                }
                pal[6] = 0u;
                pal[7] = 255u;
            }
            std::uint64_t bits = 0u;
            for (int i = 0; i < 6; ++i) {
                bits |= static_cast<std::uint64_t>(blk[2u + static_cast<std::size_t>(i)])
                        << (static_cast<unsigned>(i) * 8u);
            }
            for (std::uint32_t p = 0u; p < 16u; ++p) {
                out_alpha[p] = pal[(bits >> (p * 3u)) & 0x7u];
            }
        }

        [[nodiscard]] std::expected<OsgbTexturePayload, std::string> decode_dxt_mip0_to_rgba8(
            const std::uint8_t* mip0_data,
            const OsgbTextureFormat format,
            const std::uint32_t width,
            const std::uint32_t height,
            const std::uint32_t row_pitch,
            const std::uint32_t block_bytes,
            const bool flip_y,
            const std::string_view source_name) {
            const std::uint64_t dst_bytes =
                static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height) * 4ULL;
            if (dst_bytes > kMaxSingleImageBytes) {
                return std::unexpected(std::format(
                    "Decoded DXT image '{}' exceeds {} MiB limit ({}x{})",
                    source_name, kMaxSingleImageBytes / (1024ULL * 1024ULL), width, height));
            }
            OsgbTexturePayload out;
            out.format = OsgbTextureFormat::Rgba8;
            out.width = width;
            out.height = height;
            out.source_name = std::string(source_name);
            out.bytes.resize(static_cast<std::size_t>(dst_bytes));

            const std::uint32_t blocks_x = (width + 3u) / 4u;
            const std::uint32_t blocks_y = (height + 3u) / 4u;
            const bool is_bc3 = (format == OsgbTextureFormat::Bc3);
            std::array<std::array<std::uint8_t, 4>, 16> block_rgba{};
            std::array<std::uint8_t, 16> block_alpha{};

            for (std::uint32_t by = 0u; by < blocks_y; ++by) {
                const std::uint8_t* block_row = mip0_data + static_cast<std::size_t>(by) * row_pitch;
                for (std::uint32_t bx = 0u; bx < blocks_x; ++bx) {
                    const std::uint8_t* blk = block_row + static_cast<std::size_t>(bx) * block_bytes;
                    if (is_bc3) {
                        decode_bc3_alpha_block(blk, block_alpha);
                        decode_bc1_color_block(blk + 8u, false, block_rgba);
                    } else {
                        decode_bc1_color_block(blk, true, block_rgba);
                    }
                    for (std::uint32_t ly = 0u; ly < 4u; ++ly) {
                        const std::uint32_t src_y = by * 4u + ly;
                        if (src_y >= height) {
                            break;
                        }
                        const std::uint32_t dst_y = flip_y ? (height - 1u - src_y) : src_y;
                        std::uint8_t* dst_row =
                            out.bytes.data() + static_cast<std::size_t>(dst_y) * width * 4u;
                        for (std::uint32_t lx = 0u; lx < 4u; ++lx) {
                            const std::uint32_t src_x = bx * 4u + lx;
                            if (src_x >= width) {
                                break;
                            }
                            const std::size_t pi = static_cast<std::size_t>(ly * 4u + lx);
                            std::uint8_t* dp = dst_row + static_cast<std::size_t>(src_x) * 4u;
                            dp[0] = block_rgba[pi][0];
                            dp[1] = block_rgba[pi][1];
                            dp[2] = block_rgba[pi][2];
                            dp[3] = is_bc3 ? block_alpha[pi] : block_rgba[pi][3];
                        }
                    }
                }
            }

            out.mips.push_back(OsgbMipLevel{
                .width = width,
                .height = height,
                .row_pitch = width * 4u,
                .byte_offset = 0u,
                .byte_size = out.bytes.size(),
            });
            return out;
        }

        [[nodiscard]] std::expected<OsgbTexturePayload, std::string> parse_inline_raw_image(
            const std::int32_t origin,
            const std::int32_t s,
            const std::int32_t t,
            const std::int32_t r,
            const std::int32_t internal_format,
            const std::int32_t pixel_format,
            const std::int32_t data_type,
            const std::int32_t packing,
            const std::vector<std::uint8_t>& raw,
            const std::vector<std::uint32_t>& mip_offsets,
            const std::string_view source_name) {
            if (s <= 0 || t <= 0 || r < 0 || r > 1) {
                return std::unexpected(std::format(
                    "Unsupported OSGB inline image dimensions {}x{}x{} for '{}'",
                    s, t, r, source_name));
            }
            if (raw.empty()) {
                return std::unexpected(std::format(
                    "Empty OSGB inline image data for '{}'", source_name));
            }

            OsgbTextureFormat bc_fmt = OsgbTextureFormat::Bc1;
            std::uint32_t block_bytes = 0u;
            const bool is_s3tc_internal = is_supported_s3tc_format(internal_format, bc_fmt, block_bytes);
            const bool is_s3tc_pixel = !is_s3tc_internal && is_supported_s3tc_format(pixel_format, bc_fmt, block_bytes);

            if (is_s3tc_internal || is_s3tc_pixel) {
                const auto w0 = static_cast<std::uint32_t>(s);
                const auto h0 = static_cast<std::uint32_t>(t);
                if ((w0 % 4u) != 0u || (h0 % 4u) != 0u) {
                    return std::unexpected(std::format(
                        "Compressed DXT image '{}' top-level dimensions {}x{} must be multiples of 4",
                        source_name, w0, h0));
                }

                const std::size_t mip_count = 1u + mip_offsets.size();
                std::size_t prev_off = 0u;
                for (std::size_t i = 0; i < mip_offsets.size(); ++i) {
                    const std::size_t off = mip_offsets[i];
                    if (off <= prev_off || off >= raw.size()) {
                        return std::unexpected(std::format(
                            "Invalid mipmap offset {} at index {} for DXT image '{}' (total {} bytes)",
                            off, i, source_name, raw.size()));
                    }
                    prev_off = off;
                }

                OsgbTexturePayload payload;
                payload.format = bc_fmt;
                payload.width = w0;
                payload.height = h0;
                payload.source_name = std::string(source_name);
                payload.mips.reserve(mip_count);

                std::uint64_t expected_total = 0u;
                for (std::size_t lvl = 0; lvl < mip_count; ++lvl) {
                    const std::uint32_t mw = (lvl >= 32u) ? 1u : std::max(1u, w0 >> static_cast<unsigned>(lvl));
                    const std::uint32_t mh = (lvl >= 32u) ? 1u : std::max(1u, h0 >> static_cast<unsigned>(lvl));
                    const std::uint64_t blocks_x = (static_cast<std::uint64_t>(mw) + 3u) / 4u;
                    const std::uint64_t blocks_y = (static_cast<std::uint64_t>(mh) + 3u) / 4u;
                    const std::uint64_t row_pitch = blocks_x * block_bytes;
                    const std::uint64_t expected_sz = row_pitch * blocks_y;
                    if (row_pitch > std::numeric_limits<std::uint32_t>::max() ||
                        expected_sz > kMaxSingleImageBytes - expected_total) {
                        return std::unexpected(std::format(
                            "DXT image '{}' mip size overflows limit", source_name));
                    }

                    const std::size_t byte_offset = (lvl == 0u) ? 0u : static_cast<std::size_t>(mip_offsets[lvl - 1u]);
                    const std::size_t byte_end = (lvl + 1u < mip_count)
                                                     ? static_cast<std::size_t>(mip_offsets[lvl])
                                                     : raw.size();
                    const std::size_t actual_sz = byte_end - byte_offset;
                    if (byte_offset != static_cast<std::size_t>(expected_total) ||
                        actual_sz != static_cast<std::size_t>(expected_sz)) {
                        return std::unexpected(std::format(
                            "DXT image '{}' mip {} byte size mismatch (got {} bytes at {}, expected {} bytes at {})",
                            source_name, lvl, actual_sz, byte_offset, expected_sz, expected_total));
                    }

                    payload.mips.push_back(OsgbMipLevel{
                        .width = mw,
                        .height = mh,
                        .row_pitch = static_cast<std::uint32_t>(row_pitch),
                        .byte_offset = byte_offset,
                        .byte_size = actual_sz,
                    });
                    expected_total += expected_sz;
                }
                if (origin == 0) { // OpenGL BOTTOM_LEFT -> D3D11 TOP_LEFT
                    bool needs_rgba_decode_for_flip = false;
                    for (const OsgbMipLevel& mip : payload.mips) {
                        if (mip.height > 4u && (mip.height % 4u) != 0u) {
                            needs_rgba_decode_for_flip = true;
                            break;
                        }
                    }
                    if (needs_rgba_decode_for_flip) {
                        return decode_dxt_mip0_to_rgba8(
                            raw.data(),
                            bc_fmt,
                            w0,
                            h0,
                            payload.mips[0].row_pitch,
                            block_bytes,
                            /*flip_y=*/true,
                            source_name);
                    }
                    payload.bytes = raw;
                    for (const OsgbMipLevel& mip : payload.mips) {
                        flip_dxt_mip_vertical(
                            payload.bytes.data() + mip.byte_offset,
                            bc_fmt,
                            mip.width,
                            mip.height,
                            mip.row_pitch,
                            block_bytes);
                    }
                } else {
                    payload.bytes = raw;
                }
                return payload;
            }

            if (is_known_compressed_gl_format(internal_format) || is_known_compressed_gl_format(pixel_format)) {
                return std::unexpected(std::format(
                    "Unsupported compressed GL image format (internal=0x{:X}, pixel=0x{:X}) for '{}'",
                    static_cast<std::uint32_t>(internal_format),
                    static_cast<std::uint32_t>(pixel_format),
                    source_name));
            }

            if (data_type != kGlUnsignedByte) {
                return std::unexpected(std::format(
                    "Unsupported OSGB inline image data type 0x{:X} for '{}'",
                    static_cast<std::uint32_t>(data_type), source_name));
            }

            std::uint32_t channels = 0u;
            switch (pixel_format) {
            case kGlRgba:
            case kGlBgra:
                channels = 4u;
                break;
            case kGlRgb:
                channels = 3u;
                break;
            case kGlLuminanceAlpha:
                channels = 2u;
                break;
            case kGlLuminance:
            case kGlRed:
                channels = 1u;
                break;
            default:
                return std::unexpected(std::format(
                    "Unsupported OSGB inline pixel format 0x{:X} for '{}'",
                    static_cast<std::uint32_t>(pixel_format), source_name));
            }

            const auto w = static_cast<std::uint32_t>(s);
            const auto h = static_cast<std::uint32_t>(t);
            const std::uint64_t dst_bytes = static_cast<std::uint64_t>(w) * static_cast<std::uint64_t>(h) * 4ULL;
            if (dst_bytes > kMaxSingleImageBytes) {
                return std::unexpected(std::format(
                    "OSGB inline RGBA8 image '{}' exceeds {} MiB limit",
                    source_name, kMaxSingleImageBytes / (1024ULL * 1024ULL)));
            }

            const std::uint64_t pack_align =
                (packing == 1 || packing == 2 || packing == 4 || packing == 8)
                    ? static_cast<std::uint64_t>(packing)
                    : 1ULL;
            const std::uint64_t unaligned_stride = static_cast<std::uint64_t>(w) * channels;
            const std::uint64_t src_stride =
                ((unaligned_stride + pack_align - 1ULL) / pack_align) * pack_align;
            const std::uint64_t min_src_bytes = src_stride * static_cast<std::uint64_t>(h);
            if (raw.size() < min_src_bytes) {
                return std::unexpected(std::format(
                    "Truncated OSGB inline image '{}' ({} < {} bytes)",
                    source_name, raw.size(), min_src_bytes));
            }

            OsgbTexturePayload payload;
            payload.format = OsgbTextureFormat::Rgba8;
            payload.width = w;
            payload.height = h;
            payload.source_name = std::string(source_name);
            payload.bytes.resize(static_cast<std::size_t>(dst_bytes));

            const bool flip_y = (origin == 0); // OpenGL BOTTOM_LEFT -> D3D11 TOP_LEFT
            for (std::uint32_t y = 0u; y < h; ++y) {
                const std::uint32_t src_y = flip_y ? (h - 1u - y) : y;
                const std::uint8_t* src_row = raw.data() + static_cast<std::size_t>(src_y * src_stride);
                std::uint8_t* dst_row = payload.bytes.data() + static_cast<std::size_t>(y) * w * 4u;
                for (std::uint32_t x = 0u; x < w; ++x) {
                    const std::uint8_t* sp = src_row + static_cast<std::size_t>(x) * channels;
                    std::uint8_t* dp = dst_row + static_cast<std::size_t>(x) * 4u;
                    if (pixel_format == kGlRgba) {
                        dp[0] = sp[0];
                        dp[1] = sp[1];
                        dp[2] = sp[2];
                        dp[3] = sp[3];
                    } else if (pixel_format == kGlBgra) {
                        dp[0] = sp[2];
                        dp[1] = sp[1];
                        dp[2] = sp[0];
                        dp[3] = sp[3];
                    } else if (pixel_format == kGlRgb) {
                        dp[0] = sp[0];
                        dp[1] = sp[1];
                        dp[2] = sp[2];
                        dp[3] = 255u;
                    } else if (pixel_format == kGlLuminanceAlpha) {
                        dp[0] = sp[0];
                        dp[1] = sp[0];
                        dp[2] = sp[0];
                        dp[3] = sp[1];
                    } else {
                        dp[0] = sp[0];
                        dp[1] = sp[0];
                        dp[2] = sp[0];
                        dp[3] = 255u;
                    }
                }
            }
            payload.mips.push_back(OsgbMipLevel{
                .width = w,
                .height = h,
                .row_pitch = w * 4u,
                .byte_offset = 0u,
                .byte_size = payload.bytes.size(),
            });
            return payload;
        }

        struct ParsedArray {
            std::vector<glm::vec3> vec3;
            std::vector<glm::vec2> vec2;
            std::vector<glm::u8vec4> color;
            std::vector<std::uint32_t> indices;
            std::int32_t binding = kBindOff;
            bool has_vec3 = false;
            bool has_vec2 = false;
            bool has_color = false;
            bool has_indices = false;
        };

        struct CachedImage {
            int texture_index = -1;
        };

        struct CachedTexture {
            int texture_index = -1;
        };

        struct CachedStateSet {
            int texture_index = -1;
        };

        struct CachedGeometry {
            std::vector<glm::vec3> positions;
            std::vector<glm::vec3> normals;
            std::vector<glm::vec2> uvs;
            std::vector<glm::u8vec4> colors;
            std::vector<std::uint32_t> indices;
            int texture_index = -1;
            bool has_vertex_colors = false;
        };

        struct ParsingInProgress {};

        struct CachedBatchRef {
            std::uint32_t geometry_id = 0u;
            glm::dmat4 local_transform{1.0};
            int texture_index = -1;
            bool is_absolute = false;
        };

        struct CachedNodeSubtree {
            std::vector<CachedBatchRef> batch_refs;
            std::vector<OsgbPagedLodInfo> paged_lods;
            std::vector<bool> plod_is_absolute;
        };

        struct CachedGenericSkipped {};

        using CachedObject = std::variant<
            ParsingInProgress,
            CachedImage,
            CachedTexture,
            CachedStateSet,
            CachedGeometry,
            CachedNodeSubtree,
            CachedGenericSkipped,
            ParsedArray>;

        struct BracketFrame {
            std::size_t start_pos = 0u;
            std::size_t block_size = 0u;
        };

        class OsgBinaryReader {
        public:
            OsgBinaryReader(
                const std::vector<std::uint8_t>& data,
                const std::uint32_t version,
                const std::uint32_t attributes,
                std::filesystem::path base_dir)
                : data_(data),
                  version_(version),
                  use_brackets_((attributes & kAttrBinaryBrackets) != 0u),
                  attributes_(attributes),
                  base_dir_(std::move(base_dir)) {}

            [[nodiscard]] std::expected<OsgbParsedTile, std::string> parse() {
                tile_.osg_version = version_;

                if ((attributes_ & kAttrCustomDomains) != 0u) {
                    std::int32_t num_domains = 0;
                    if (!read_pod(num_domains)) {
                        return std::unexpected("Truncated OSGB custom domain table count");
                    }
                    if (num_domains < 0 || static_cast<std::uint32_t>(num_domains) > kMaxDomains) {
                        return std::unexpected(std::format(
                            "Invalid OSGB custom domain count {}", num_domains));
                    }
                    for (std::int32_t i = 0; i < num_domains; ++i) {
                        auto name = read_string();
                        if (!name) {
                            return std::unexpected(name.error());
                        }
                        std::int32_t ver = 0;
                        if (!read_pod(ver)) {
                            return std::unexpected("Truncated OSGB custom domain version");
                        }
                    }
                }

                if (auto r = read_scene_object(glm::dmat4{1.0}, -1, 0); !r) {
                    return std::unexpected(r.error());
                }

                if (!brackets_.empty()) {
                    return std::unexpected("Unclosed binary bracket in OSGB stream");
                }
                if (auto f = finalize_bounds(); !f) {
                    return std::unexpected(f.error());
                }
                return std::move(tile_);
            }

        private:
            [[nodiscard]] std::size_t remaining() const noexcept {
                return (pos_ <= data_.size()) ? (data_.size() - pos_) : 0u;
            }

            template <typename T>
            [[nodiscard]] bool read_pod(T& out) noexcept {
                if (sizeof(T) > remaining()) {
                    return false;
                }
                std::memcpy(&out, data_.data() + pos_, sizeof(T));
                pos_ += sizeof(T);
                return true;
            }

            [[nodiscard]] bool read_bytes(std::uint8_t* dst, const std::size_t count) noexcept {
                if (count > remaining()) {
                    return false;
                }
                if (count > 0u) {
                    std::memcpy(dst, data_.data() + pos_, count);
                    pos_ += count;
                }
                return true;
            }

            [[nodiscard]] bool skip_bytes(const std::size_t count) noexcept {
                if (count > remaining()) {
                    return false;
                }
                pos_ += count;
                return true;
            }

            [[nodiscard]] std::expected<bool, std::string> read_bool() {
                std::uint8_t b = 0u;
                if (!read_pod(b)) {
                    return std::unexpected(std::format("Truncated bool at OSGB offset {}", pos_));
                }
                return b != 0u;
            }

            [[nodiscard]] std::expected<std::string, std::string> read_string() {
                std::int32_t len = 0;
                if (!read_pod(len)) {
                    return std::unexpected(std::format("Truncated string length at OSGB offset {}", pos_));
                }
                if (len < 0) {
                    return std::unexpected(std::format("Negative string length {} at OSGB offset {}", len, pos_));
                }
                const auto ulen = static_cast<std::size_t>(len);
                if (ulen > remaining()) {
                    return std::unexpected(std::format(
                        "Truncated string payload ({} > {} remaining) at OSGB offset {}",
                        ulen, remaining(), pos_));
                }
                std::string s(ulen, '\0');
                if (ulen > 0u) {
                    std::memcpy(s.data(), data_.data() + pos_, ulen);
                    pos_ += ulen;
                }
                return s;
            }

            [[nodiscard]] std::expected<void, std::string> read_begin_bracket() {
                if (!use_brackets_) {
                    return {};
                }
                const std::size_t start = pos_;
                std::int32_t block_size = 0;
                if (!read_pod(block_size)) {
                    return std::unexpected(std::format("Truncated binary bracket size at OSGB offset {}", start));
                }
                if (block_size < 4 || static_cast<std::size_t>(block_size) > data_.size() - start) {
                    return std::unexpected(std::format(
                        "Invalid binary bracket size {} at OSGB offset {} (file size {})",
                        block_size, start, data_.size()));
                }
                brackets_.push_back(BracketFrame{
                    .start_pos = start,
                    .block_size = static_cast<std::size_t>(block_size),
                });
                return {};
            }

            [[nodiscard]] std::expected<void, std::string> read_end_bracket() {
                if (!use_brackets_) {
                    return {};
                }
                if (brackets_.empty()) {
                    return std::unexpected("Mismatched binary end bracket in OSGB stream");
                }
                const BracketFrame frame = brackets_.back();
                brackets_.pop_back();
                const std::size_t end_pos = frame.start_pos + frame.block_size;
                if (pos_ > end_pos) {
                    return std::unexpected(std::format(
                        "OSGB binary bracket overrun (pos {} > end {})", pos_, end_pos));
                }
                // Advance past any newer optional trailing fields safely inside the bracket.
                pos_ = end_pos;
                return {};
            }

            [[nodiscard]] std::expected<void, std::string> advance_to_end_bracket() {
                if (!use_brackets_) {
                    return std::unexpected("Cannot skip unknown OSGB object without binary brackets");
                }
                if (brackets_.empty()) {
                    return std::unexpected("Mismatched bracket stack while skipping OSGB object");
                }
                const BracketFrame frame = brackets_.back();
                brackets_.pop_back();
                pos_ = frame.start_pos + frame.block_size;
                return {};
            }

            [[nodiscard]] std::expected<void, std::string> skip_object_fields(const int depth) {
                auto name = read_string();
                if (!name) {
                    return std::unexpected(name.error());
                }
                std::int32_t data_variance = 0;
                if (!read_pod(data_variance)) {
                    return std::unexpected("Truncated Object::DataVariance");
                }
                auto has_udc = read_bool();
                if (!has_udc) {
                    return std::unexpected(has_udc.error());
                }
                if (*has_udc) {
                    if (auto r = skip_generic_object(depth + 1); !r) {
                        return r;
                    }
                }
                return {};
            }

            [[nodiscard]] std::expected<void, std::string> begin_object_parse(const std::uint32_t id) {
                auto [it, inserted] = object_cache_.emplace(id, ParsingInProgress{});
                (void)it;
                if (!inserted) {
                    return std::unexpected(std::format(
                        "OSGB UniqueID {} collided with an existing or in-progress object", id));
                }
                return {};
            }

            void finish_object_parse(const std::uint32_t id, CachedObject value) {
                object_cache_[id] = std::move(value);
            }

            [[nodiscard]] std::expected<void, std::string> skip_generic_object(const int depth) {
                if (depth > kMaxRecursionDepth) {
                    return std::unexpected("OSGB object nesting depth exceeded");
                }
                auto cls = read_string();
                if (!cls) {
                    return std::unexpected(cls.error());
                }
                if (cls->empty()) {
                    return {};
                }
                std::uint32_t id = 0u;
                if (!read_pod(id)) {
                    return std::unexpected("Truncated object UniqueID");
                }
                if (id == 0u) {
                    return {};
                }
                if (const auto it = object_cache_.find(id); it != object_cache_.end()) {
                    if (std::holds_alternative<ParsingInProgress>(it->second)) {
                        return std::unexpected(std::format(
                            "OSGB UniqueID {} referenced recursively while being parsed", id));
                    }
                    return {};
                }
                object_cache_.emplace(id, CachedGenericSkipped{});
                if (auto b = read_begin_bracket(); !b) {
                    return b;
                }
                return advance_to_end_bracket();
            }

            [[nodiscard]] std::expected<int, std::string> read_node_fields(const int depth) {
                auto has_init_bound = read_bool();
                if (!has_init_bound) {
                    return std::unexpected(has_init_bound.error());
                }
                if (*has_init_bound) {
                    if (use_brackets_) {
                        if (auto b = read_begin_bracket(); !b) {
                            return std::unexpected(b.error());
                        }
                        if (auto e = advance_to_end_bracket(); !e) {
                            return std::unexpected(e.error());
                        }
                    } else {
                        // BoundingSpheref/d: center (3 doubles) + radius (double).
                        if (!skip_bytes(4u * sizeof(double))) {
                            return std::unexpected("Truncated Node::InitialBound");
                        }
                    }
                }
                for (int cb = 0; cb < 4; ++cb) {
                    auto has_cb = read_bool();
                    if (!has_cb) {
                        return std::unexpected(has_cb.error());
                    }
                    if (*has_cb) {
                        if (auto r = skip_generic_object(depth + 1); !r) {
                            return std::unexpected(r.error());
                        }
                    }
                }
                auto culling_active = read_bool();
                if (!culling_active) {
                    return std::unexpected(culling_active.error());
                }
                std::uint32_t node_mask = 0u;
                if (!read_pod(node_mask)) {
                    return std::unexpected("Truncated Node::NodeMask");
                }
                auto has_stateset = read_bool();
                if (!has_stateset) {
                    return std::unexpected(has_stateset.error());
                }
                if (*has_stateset) {
                    return read_stateset(depth + 1);
                }
                return -1;
            }

            [[nodiscard]] std::expected<int, std::string> read_image(const int depth) {
                if (depth > kMaxRecursionDepth) {
                    return std::unexpected("OSGB image nesting depth exceeded");
                }
                if (version_ >= 95u) {
                    auto cls = read_string();
                    if (!cls) {
                        return std::unexpected(cls.error());
                    }
                    if (cls->empty()) {
                        return -1;
                    }
                }
                std::uint32_t id = 0u;
                if (!read_pod(id)) {
                    return std::unexpected("Truncated Image UniqueID");
                }
                if (id == 0u) {
                    return -1;
                }
                if (const auto it = object_cache_.find(id); it != object_cache_.end()) {
                    const auto* cached = std::get_if<CachedImage>(&it->second);
                    if (cached == nullptr) {
                        return std::unexpected(std::format(
                            "OSGB UniqueID {} already bound to incompatible object type (expected Image)", id));
                    }
                    return cached->texture_index;
                }
                if (auto bp = begin_object_parse(id); !bp) {
                    return std::unexpected(bp.error());
                }

                auto file_name = read_string();
                if (!file_name) {
                    return std::unexpected(file_name.error());
                }
                std::int32_t write_hint = 0;
                std::int32_t decision = -1;
                if (!read_pod(write_hint) || !read_pod(decision)) {
                    return std::unexpected("Truncated Image header fields");
                }

                OsgbTexturePayload tex_payload;
                if (decision == kImageInlineData) {
                    std::int32_t origin = 0, s = 0, t = 0, r = 0, internal_format = 0;
                    std::int32_t pixel_format = 0, data_type = 0, packing = 0, mode = 0;
                    if (!read_pod(origin) || !read_pod(s) || !read_pod(t) || !read_pod(r) ||
                        !read_pod(internal_format) || !read_pod(pixel_format) ||
                        !read_pod(data_type) || !read_pod(packing) || !read_pod(mode)) {
                        return std::unexpected("Truncated IMAGE_INLINE_DATA header");
                    }
                    std::uint32_t data_size = 0u;
                    if (!read_pod(data_size)) {
                        return std::unexpected("Truncated IMAGE_INLINE_DATA size");
                    }
                    if (data_size == 0u || data_size > remaining() || data_size > kMaxSingleImageBytes) {
                        return std::unexpected(std::format(
                            "Invalid IMAGE_INLINE_DATA size {} (remaining {})", data_size, remaining()));
                    }
                    std::vector<std::uint8_t> raw(data_size);
                    if (!read_bytes(raw.data(), raw.size())) {
                        return std::unexpected("Truncated IMAGE_INLINE_DATA pixel bytes");
                    }
                    std::uint32_t num_mips = 0u;
                    if (!read_pod(num_mips)) {
                        return std::unexpected("Truncated IMAGE_INLINE_DATA mipmap count");
                    }
                    if (num_mips > kMaxMipLevels) {
                        return std::unexpected(std::format(
                            "Invalid IMAGE_INLINE_DATA mipmap count {}", num_mips));
                    }
                    std::vector<std::uint32_t> mip_offsets(num_mips);
                    for (std::uint32_t i = 0u; i < num_mips; ++i) {
                        if (!read_pod(mip_offsets[i])) {
                            return std::unexpected("Truncated IMAGE_INLINE_DATA mipmap offset");
                        }
                    }

                    auto parsed_img = parse_inline_raw_image(
                        origin, s, t, r, internal_format, pixel_format, data_type, packing,
                        raw, mip_offsets, *file_name);
                    if (!parsed_img) {
                        return std::unexpected(parsed_img.error());
                    }
                    tex_payload = std::move(*parsed_img);
                } else if (decision == kImageInlineFile) {
                    std::uint32_t file_size = 0u;
                    if (!read_pod(file_size)) {
                        return std::unexpected("Truncated IMAGE_INLINE_FILE size");
                    }
                    if (file_size == 0u || file_size > remaining() || file_size > kMaxSingleImageBytes) {
                        return std::unexpected(std::format(
                            "Invalid IMAGE_INLINE_FILE size {} (remaining {})", file_size, remaining()));
                    }
                    const std::uint8_t* ptr = data_.data() + pos_;
                    pos_ += file_size;
                    auto decoded = decode_encoded_image_bytes(ptr, file_size, *file_name);
                    if (!decoded) {
                        return std::unexpected(decoded.error());
                    }
                    tex_payload = std::move(*decoded);
                } else if (decision == kImageExternal) {
                    auto ext_path = resolve_safe_relative_path(base_dir_, *file_name, "external image");
                    if (!ext_path) {
                        return std::unexpected(ext_path.error());
                    }
                    auto file_bytes = read_file_bytes_checked(*ext_path, kMaxSingleImageBytes, "external image");
                    if (!file_bytes) {
                        return std::unexpected(file_bytes.error());
                    }
                    auto decoded = decode_encoded_image_bytes(file_bytes->data(), file_bytes->size(), *file_name);
                    if (!decoded) {
                        return std::unexpected(decoded.error());
                    }
                    tex_payload = std::move(*decoded);
                } else {
                    return std::unexpected(std::format(
                        "Unsupported OSGB Image decision {} for '{}'", decision, *file_name));
                }

                if (auto b = read_begin_bracket(); !b) {
                    return std::unexpected(b.error());
                }
                if (auto r = skip_object_fields(depth + 1); !r) {
                    return std::unexpected(r.error());
                }
                if (auto e = read_end_bracket(); !e) {
                    return std::unexpected(e.error());
                }

                const int tex_idx = static_cast<int>(tile_.textures.size());
                tile_.textures.push_back(std::move(tex_payload));
                finish_object_parse(id, CachedImage{.texture_index = tex_idx});
                return tex_idx;
            }

            [[nodiscard]] std::expected<int, std::string> read_texture_object(const int depth) {
                if (depth > kMaxRecursionDepth) {
                    return std::unexpected("OSGB texture nesting depth exceeded");
                }
                auto cls = read_string();
                if (!cls) {
                    return std::unexpected(cls.error());
                }
                if (cls->empty()) {
                    return -1;
                }
                std::uint32_t id = 0u;
                if (!read_pod(id)) {
                    return std::unexpected("Truncated Texture UniqueID");
                }
                if (id == 0u) {
                    return -1;
                }
                if (const auto it = object_cache_.find(id); it != object_cache_.end()) {
                    const auto* cached = std::get_if<CachedTexture>(&it->second);
                    if (cached == nullptr) {
                        return std::unexpected(std::format(
                            "OSGB UniqueID {} already bound to incompatible object type (expected Texture)", id));
                    }
                    return cached->texture_index;
                }
                if (auto bp = begin_object_parse(id); !bp) {
                    return std::unexpected(bp.error());
                }

                if (auto b = read_begin_bracket(); !b) {
                    return std::unexpected(b.error());
                }

                if (*cls != "osg::Texture2D") {
                    if (auto e = advance_to_end_bracket(); !e) {
                        return std::unexpected(std::format(
                            "Unsupported texture attribute class '{}': {}", *cls, e.error()));
                    }
                    finish_object_parse(id, CachedTexture{.texture_index = -1});
                    return -1;
                }

                if (auto r = skip_object_fields(depth + 1); !r) {
                    return std::unexpected(r.error());
                }
                // osg::StateAttribute callbacks
                for (int cb = 0; cb < 2; ++cb) {
                    auto has_cb = read_bool();
                    if (!has_cb) {
                        return std::unexpected(has_cb.error());
                    }
                    if (*has_cb) {
                        if (auto r = skip_generic_object(depth + 1); !r) {
                            return std::unexpected(r.error());
                        }
                    }
                }
                // osg::Texture: WRAP_S, WRAP_T, WRAP_R, MIN_FILTER, MAG_FILTER
                for (int p = 0; p < 5; ++p) {
                    auto has_p = read_bool();
                    if (!has_p) {
                        return std::unexpected(has_p.error());
                    }
                    if (*has_p) {
                        std::uint32_t enum_val = 0u;
                        if (!read_pod(enum_val)) {
                            return std::unexpected("Truncated Texture wrap/filter enum");
                        }
                    }
                }
                float max_aniso = 0.0f;
                if (!read_pod(max_aniso)) {
                    return std::unexpected("Truncated Texture::MaxAnisotropy");
                }
                if (!skip_bytes(4u)) { // UseHardwareMipMapGeneration, UnRefImageDataAfterApply, ClientStorageHint, ResizeNonPowerOfTwoHint
                    return std::unexpected("Truncated Texture bool flags");
                }
                if (!skip_bytes(4u * sizeof(double) + 2u * sizeof(std::int32_t))) { // BorderColor, BorderWidth, InternalFormatMode
                    return std::unexpected("Truncated Texture border/format fields");
                }
                for (int p = 0; p < 3; ++p) { // InternalFormat, SourceFormat, SourceType
                    auto has_p = read_bool();
                    if (!has_p) {
                        return std::unexpected(has_p.error());
                    }
                    if (*has_p) {
                        std::int32_t fmt = 0;
                        if (!read_pod(fmt)) {
                            return std::unexpected("Truncated Texture format field");
                        }
                    }
                }
                if (!skip_bytes(1u + 2u * sizeof(std::int32_t) + sizeof(float))) { // ShadowComparison..ShadowAmbient
                    return std::unexpected("Truncated Texture shadow fields");
                }
                if (version_ >= 95u) {
                    auto has_attach = read_bool();
                    if (!has_attach) {
                        return std::unexpected(has_attach.error());
                    }
                    if (*has_attach) {
                        // unit(u32), level(i32), layered(bool), layer(i32), access(i32), format(i32)
                        if (!skip_bytes(sizeof(std::uint32_t) + sizeof(std::int32_t) + 1u + 3u * sizeof(std::int32_t))) {
                            return std::unexpected("Truncated Texture::ImageAttachment");
                        }
                    }
                }
                if (version_ >= 108u) {
                    // Swizzle (Vec4i)
                    if (!skip_bytes(4u * sizeof(std::int32_t))) {
                        return std::unexpected("Truncated Texture::Swizzle");
                    }
                }

                // osg::Texture2D
                int tex_idx = -1;
                auto has_image = read_bool();
                if (!has_image) {
                    return std::unexpected(has_image.error());
                }
                if (*has_image) {
                    auto img_res = read_image(depth + 1);
                    if (!img_res) {
                        return std::unexpected(img_res.error());
                    }
                    tex_idx = *img_res;
                }
                if (!skip_bytes(2u * sizeof(std::int32_t))) { // TextureWidth, TextureHeight
                    return std::unexpected("Truncated Texture2D dimensions");
                }
                if (auto e = read_end_bracket(); !e) {
                    return std::unexpected(e.error());
                }

                finish_object_parse(id, CachedTexture{.texture_index = tex_idx});
                return tex_idx;
            }

            [[nodiscard]] std::expected<int, std::string> read_stateset(const int depth) {
                if (depth > kMaxRecursionDepth) {
                    return std::unexpected("OSGB StateSet nesting depth exceeded");
                }
                auto cls = read_string();
                if (!cls) {
                    return std::unexpected(cls.error());
                }
                if (cls->empty()) {
                    return -1;
                }
                std::uint32_t id = 0u;
                if (!read_pod(id)) {
                    return std::unexpected("Truncated StateSet UniqueID");
                }
                if (id == 0u) {
                    return -1;
                }
                if (const auto it = object_cache_.find(id); it != object_cache_.end()) {
                    const auto* cached = std::get_if<CachedStateSet>(&it->second);
                    if (cached == nullptr) {
                        return std::unexpected(std::format(
                            "OSGB UniqueID {} already bound to incompatible object type (expected StateSet)", id));
                    }
                    return cached->texture_index;
                }
                if (auto bp = begin_object_parse(id); !bp) {
                    return std::unexpected(bp.error());
                }

                if (auto b = read_begin_bracket(); !b) {
                    return std::unexpected(b.error());
                }
                if (*cls != "osg::StateSet") {
                    if (auto e = advance_to_end_bracket(); !e) {
                        return std::unexpected(e.error());
                    }
                    finish_object_parse(id, CachedStateSet{.texture_index = -1});
                    return -1;
                }
                if (auto r = skip_object_fields(depth + 1); !r) {
                    return std::unexpected(r.error());
                }

                // ModeList
                auto has_modes = read_bool();
                if (!has_modes) {
                    return std::unexpected(has_modes.error());
                }
                if (*has_modes) {
                    std::uint32_t n = 0u;
                    if (!read_pod(n) || n > kMaxContainerEntries) {
                        return std::unexpected("Invalid StateSet::ModeList size");
                    }
                    if (auto b = read_begin_bracket(); !b) {
                        return std::unexpected(b.error());
                    }
                    if (n > remaining() / (sizeof(std::uint32_t) + sizeof(std::int32_t))) {
                        return std::unexpected("Truncated StateSet::ModeList");
                    }
                    pos_ += static_cast<std::size_t>(n) * (sizeof(std::uint32_t) + sizeof(std::int32_t));
                    if (auto e = read_end_bracket(); !e) {
                        return std::unexpected(e.error());
                    }
                }

                // AttributeList
                auto has_attrs = read_bool();
                if (!has_attrs) {
                    return std::unexpected(has_attrs.error());
                }
                if (*has_attrs) {
                    std::uint32_t n = 0u;
                    if (!read_pod(n) || n > kMaxContainerEntries) {
                        return std::unexpected("Invalid StateSet::AttributeList size");
                    }
                    if (auto b = read_begin_bracket(); !b) {
                        return std::unexpected(b.error());
                    }
                    for (std::uint32_t i = 0u; i < n; ++i) {
                        if (auto r = skip_generic_object(depth + 1); !r) {
                            return std::unexpected(r.error());
                        }
                        std::int32_t val = 0;
                        if (!read_pod(val)) {
                            return std::unexpected("Truncated StateSet::AttributeList value");
                        }
                    }
                    if (auto e = read_end_bracket(); !e) {
                        return std::unexpected(e.error());
                    }
                }

                // TextureModeList
                auto has_tex_modes = read_bool();
                if (!has_tex_modes) {
                    return std::unexpected(has_tex_modes.error());
                }
                if (*has_tex_modes) {
                    std::uint32_t units = 0u;
                    if (!read_pod(units) || units > kMaxContainerEntries) {
                        return std::unexpected("Invalid StateSet::TextureModeList unit count");
                    }
                    if (auto b = read_begin_bracket(); !b) {
                        return std::unexpected(b.error());
                    }
                    for (std::uint32_t u = 0u; u < units; ++u) {
                        std::uint32_t n = 0u;
                        if (!read_pod(n) || n > kMaxContainerEntries) {
                            return std::unexpected("Invalid StateSet::TextureModeList entry count");
                        }
                        if (auto ub = read_begin_bracket(); !ub) {
                            return std::unexpected(ub.error());
                        }
                        if (n > remaining() / (sizeof(std::uint32_t) + sizeof(std::int32_t))) {
                            return std::unexpected("Truncated StateSet::TextureModeList entries");
                        }
                        pos_ += static_cast<std::size_t>(n) * (sizeof(std::uint32_t) + sizeof(std::int32_t));
                        if (auto ue = read_end_bracket(); !ue) {
                            return std::unexpected(ue.error());
                        }
                    }
                    if (auto e = read_end_bracket(); !e) {
                        return std::unexpected(e.error());
                    }
                }

                // TextureAttributeList
                int tex_idx = -1;
                auto has_tex_attrs = read_bool();
                if (!has_tex_attrs) {
                    return std::unexpected(has_tex_attrs.error());
                }
                if (*has_tex_attrs) {
                    std::uint32_t units = 0u;
                    if (!read_pod(units) || units > kMaxContainerEntries) {
                        return std::unexpected("Invalid StateSet::TextureAttributeList unit count");
                    }
                    if (auto b = read_begin_bracket(); !b) {
                        return std::unexpected(b.error());
                    }
                    for (std::uint32_t u = 0u; u < units; ++u) {
                        std::uint32_t n = 0u;
                        if (!read_pod(n) || n > kMaxContainerEntries) {
                            return std::unexpected("Invalid StateSet::TextureAttributeList entry count");
                        }
                        if (auto ub = read_begin_bracket(); !ub) {
                            return std::unexpected(ub.error());
                        }
                        for (std::uint32_t i = 0u; i < n; ++i) {
                            auto t_res = read_texture_object(depth + 1);
                            if (!t_res) {
                                return std::unexpected(t_res.error());
                            }
                            if (u == 0u && tex_idx < 0 && *t_res >= 0) {
                                tex_idx = *t_res;
                            }
                            std::int32_t attr_val = 0;
                            if (!read_pod(attr_val)) {
                                return std::unexpected("Truncated StateSet::TextureAttributeList value");
                            }
                        }
                        if (auto ue = read_end_bracket(); !ue) {
                            return std::unexpected(ue.error());
                        }
                    }
                    if (auto e = read_end_bracket(); !e) {
                        return std::unexpected(e.error());
                    }
                }

                // UniformList
                auto has_uniforms = read_bool();
                if (!has_uniforms) {
                    return std::unexpected(has_uniforms.error());
                }
                if (*has_uniforms) {
                    std::uint32_t n = 0u;
                    if (!read_pod(n) || n > kMaxContainerEntries) {
                        return std::unexpected("Invalid StateSet::UniformList size");
                    }
                    if (auto b = read_begin_bracket(); !b) {
                        return std::unexpected(b.error());
                    }
                    for (std::uint32_t i = 0u; i < n; ++i) {
                        if (auto r = skip_generic_object(depth + 1); !r) {
                            return std::unexpected(r.error());
                        }
                        std::int32_t val = 0;
                        if (!read_pod(val)) {
                            return std::unexpected("Truncated StateSet::UniformList value");
                        }
                    }
                    if (auto e = read_end_bracket(); !e) {
                        return std::unexpected(e.error());
                    }
                }

                if (!skip_bytes(3u * sizeof(std::int32_t))) { // RenderingHint, RenderBinMode, BinNumber
                    return std::unexpected("Truncated StateSet render bin fields");
                }
                auto bin_name = read_string();
                if (!bin_name) {
                    return std::unexpected(bin_name.error());
                }
                if (!skip_bytes(1u)) { // NestRenderBins
                    return std::unexpected("Truncated StateSet::NestRenderBins");
                }
                for (int cb = 0; cb < 2; ++cb) { // UpdateCallback, EventCallback
                    auto has_cb = read_bool();
                    if (!has_cb) {
                        return std::unexpected(has_cb.error());
                    }
                    if (*has_cb) {
                        if (auto r = skip_generic_object(depth + 1); !r) {
                            return std::unexpected(r.error());
                        }
                    }
                }

                if (auto e = read_end_bracket(); !e) {
                    return std::unexpected(e.error());
                }
                finish_object_parse(id, CachedStateSet{.texture_index = tex_idx});
                return tex_idx;
            }

            [[nodiscard]] std::expected<ParsedArray, std::string> decode_array_payload(
                const std::int32_t array_type,
                const std::uint32_t count) {
                ParsedArray arr;
                if (count > kMaxContainerEntries) {
                    return std::unexpected(std::format("OSGB array count {} exceeds limit", count));
                }

                auto check_float_narrow = [](const double d) -> std::expected<float, std::string> {
                    if (!std::isfinite(d)) {
                        return std::unexpected("Non-finite double value in OSGB array");
                    }
                    const float f = static_cast<float>(d);
                    if (!std::isfinite(f)) {
                        return std::unexpected("Double-to-float narrowing overflow in OSGB array");
                    }
                    return f;
                };

                switch (array_type) {
                case kIdVec3Array: {
                    if (count > remaining() / sizeof(glm::vec3)) {
                        return std::unexpected("Truncated OSGB Vec3Array payload");
                    }
                    arr.vec3.resize(count);
                    if (!read_bytes(reinterpret_cast<std::uint8_t*>(arr.vec3.data()), count * sizeof(glm::vec3))) {
                        return std::unexpected("Truncated OSGB Vec3Array bytes");
                    }
                    arr.has_vec3 = true;
                    return arr;
                }
                case kIdVec2Array: {
                    if (count > remaining() / sizeof(glm::vec2)) {
                        return std::unexpected("Truncated OSGB Vec2Array payload");
                    }
                    arr.vec2.resize(count);
                    if (!read_bytes(reinterpret_cast<std::uint8_t*>(arr.vec2.data()), count * sizeof(glm::vec2))) {
                        return std::unexpected("Truncated OSGB Vec2Array bytes");
                    }
                    arr.has_vec2 = true;
                    return arr;
                }
                case kIdVec4ubArray: {
                    if (count > remaining() / sizeof(glm::u8vec4)) {
                        return std::unexpected("Truncated OSGB Vec4ubArray payload");
                    }
                    arr.color.resize(count);
                    if (!read_bytes(reinterpret_cast<std::uint8_t*>(arr.color.data()), count * sizeof(glm::u8vec4))) {
                        return std::unexpected("Truncated OSGB Vec4ubArray bytes");
                    }
                    arr.has_color = true;
                    return arr;
                }
                case kIdVec3ubArray: {
                    if (count > remaining() / 3u) {
                        return std::unexpected("Truncated OSGB Vec3ubArray payload");
                    }
                    arr.color.resize(count);
                    for (std::uint32_t i = 0u; i < count; ++i) {
                        std::uint8_t rgb[3] = {};
                        if (!read_bytes(rgb, 3u)) {
                            return std::unexpected("Truncated OSGB Vec3ubArray bytes");
                        }
                        arr.color[i] = {rgb[0], rgb[1], rgb[2], 255u};
                    }
                    arr.has_color = true;
                    return arr;
                }
                case kIdVec4Array: {
                    if (count > remaining() / sizeof(glm::vec4)) {
                        return std::unexpected("Truncated OSGB Vec4Array payload");
                    }
                    arr.color.resize(count);
                    for (std::uint32_t i = 0u; i < count; ++i) {
                        glm::vec4 c(0.0f);
                        if (!read_pod(c)) {
                            return std::unexpected("Truncated OSGB Vec4Array element");
                        }
                        arr.color[i] = {
                            unit_float_to_u8(c.r),
                            unit_float_to_u8(c.g),
                            unit_float_to_u8(c.b),
                            unit_float_to_u8(c.a),
                        };
                    }
                    arr.has_color = true;
                    return arr;
                }
                case kIdVec3dArray: {
                    if (count > remaining() / sizeof(glm::dvec3)) {
                        return std::unexpected("Truncated OSGB Vec3dArray payload");
                    }
                    arr.vec3.resize(count);
                    for (std::uint32_t i = 0u; i < count; ++i) {
                        glm::dvec3 d(0.0);
                        if (!read_pod(d)) {
                            return std::unexpected("Truncated OSGB Vec3dArray element");
                        }
                        const auto fx = check_float_narrow(d.x);
                        const auto fy = check_float_narrow(d.y);
                        const auto fz = check_float_narrow(d.z);
                        if (!fx || !fy || !fz) {
                            return std::unexpected("OSGB Vec3dArray contains non-finite or overflowing value");
                        }
                        arr.vec3[i] = {*fx, *fy, *fz};
                    }
                    arr.has_vec3 = true;
                    return arr;
                }
                case kIdVec2dArray: {
                    if (count > remaining() / sizeof(glm::dvec2)) {
                        return std::unexpected("Truncated OSGB Vec2dArray payload");
                    }
                    arr.vec2.resize(count);
                    for (std::uint32_t i = 0u; i < count; ++i) {
                        glm::dvec2 d(0.0);
                        if (!read_pod(d)) {
                            return std::unexpected("Truncated OSGB Vec2dArray element");
                        }
                        const auto fx = check_float_narrow(d.x);
                        const auto fy = check_float_narrow(d.y);
                        if (!fx || !fy) {
                            return std::unexpected("OSGB Vec2dArray contains non-finite or overflowing value");
                        }
                        arr.vec2[i] = {*fx, *fy};
                    }
                    arr.has_vec2 = true;
                    return arr;
                }
                case kIdVec4dArray: {
                    if (count > remaining() / sizeof(glm::dvec4)) {
                        return std::unexpected("Truncated OSGB Vec4dArray payload");
                    }
                    arr.color.resize(count);
                    for (std::uint32_t i = 0u; i < count; ++i) {
                        glm::dvec4 d(0.0);
                        if (!read_pod(d)) {
                            return std::unexpected("Truncated OSGB Vec4dArray element");
                        }
                        arr.color[i] = {
                            unit_float_to_u8(static_cast<float>(d.r)),
                            unit_float_to_u8(static_cast<float>(d.g)),
                            unit_float_to_u8(static_cast<float>(d.b)),
                            unit_float_to_u8(static_cast<float>(d.a)),
                        };
                    }
                    arr.has_color = true;
                    return arr;
                }
                case kIdUIntArray: {
                    if (count > remaining() / sizeof(std::uint32_t)) {
                        return std::unexpected("Truncated OSGB UIntArray payload");
                    }
                    arr.indices.resize(count);
                    if (!read_bytes(reinterpret_cast<std::uint8_t*>(arr.indices.data()), count * sizeof(std::uint32_t))) {
                        return std::unexpected("Truncated OSGB UIntArray bytes");
                    }
                    arr.has_indices = true;
                    return arr;
                }
                case kIdUShortArray: {
                    if (count > remaining() / sizeof(std::uint16_t)) {
                        return std::unexpected("Truncated OSGB UShortArray payload");
                    }
                    arr.indices.resize(count);
                    for (std::uint32_t i = 0u; i < count; ++i) {
                        std::uint16_t v = 0u;
                        if (!read_pod(v)) {
                            return std::unexpected("Truncated OSGB UShortArray element");
                        }
                        arr.indices[i] = v;
                    }
                    arr.has_indices = true;
                    return arr;
                }
                case kIdUByteArray: {
                    if (count > remaining()) {
                        return std::unexpected("Truncated OSGB UByteArray payload");
                    }
                    arr.indices.resize(count);
                    for (std::uint32_t i = 0u; i < count; ++i) {
                        std::uint8_t v = 0u;
                        if (!read_pod(v)) {
                            return std::unexpected("Truncated OSGB UByteArray element");
                        }
                        arr.indices[i] = v;
                    }
                    arr.has_indices = true;
                    return arr;
                }
                default: {
                    std::size_t elem_size = 0u;
                    switch (array_type) {
                    case kIdByteArray: elem_size = 1u; break;
                    case kIdShortArray: elem_size = 2u; break;
                    case kIdIntArray:
                    case kIdFloatArray: elem_size = 4u; break;
                    case kIdDoubleArray: elem_size = 8u; break;
                    case kIdVec2bArray:
                    case kIdVec2ubArray: elem_size = 2u; break;
                    case kIdVec3bArray: elem_size = 3u; break;
                    case kIdVec4bArray: elem_size = 4u; break;
                    case kIdVec2sArray:
                    case kIdVec2usArray: elem_size = 4u; break;
                    case kIdVec3sArray:
                    case kIdVec3usArray: elem_size = 6u; break;
                    case kIdVec4sArray:
                    case kIdVec4usArray: elem_size = 8u; break;
                    default:
                        return std::unexpected(std::format("Unsupported OSGB array type {}", array_type));
                    }
                    if (count > remaining() / elem_size) {
                        return std::unexpected("Truncated OSGB auxiliary array payload");
                    }
                    pos_ += static_cast<std::size_t>(count) * elem_size;
                    return arr;
                }
                }
            }

            [[nodiscard]] std::expected<ParsedArray, std::string> read_legacy_array() {
                std::uint32_t id = 0u;
                if (!read_pod(id)) {
                    return std::unexpected("Truncated OSGB legacy Array UniqueID");
                }
                if (id == 0u) {
                    return ParsedArray{};
                }
                if (const auto it = array_cache_.find(id); it != array_cache_.end()) {
                    return it->second;
                }
                std::int32_t array_type = 0;
                std::int32_t count = 0;
                if (!read_pod(array_type) || !read_pod(count)) {
                    return std::unexpected("Truncated OSGB legacy Array header");
                }
                if (count < 0) {
                    return std::unexpected(std::format("Negative OSGB Array count {}", count));
                }
                auto arr = decode_array_payload(array_type, static_cast<std::uint32_t>(count));
                if (!arr) {
                    return std::unexpected(arr.error());
                }
                array_cache_.emplace(id, *arr);
                return *arr;
            }

            [[nodiscard]] std::expected<ParsedArray, std::string> read_array_data() {
                ParsedArray result;
                auto has_array = read_bool();
                if (!has_array) {
                    return std::unexpected(has_array.error());
                }
                if (*has_array) {
                    auto arr = read_legacy_array();
                    if (!arr) {
                        return std::unexpected(arr.error());
                    }
                    result = std::move(*arr);
                }
                auto has_indices = read_bool();
                if (!has_indices) {
                    return std::unexpected(has_indices.error());
                }
                if (*has_indices) {
                    auto idx_arr = read_legacy_array();
                    if (!idx_arr) {
                        return std::unexpected(idx_arr.error());
                    }
                    if (!idx_arr->indices.empty()) {
                        return std::unexpected("OSGB legacy ArrayData index arrays are not supported");
                    }
                }
                std::int32_t binding = kBindOff;
                std::int32_t normalize = 0;
                if (!read_pod(binding) || !read_pod(normalize)) {
                    return std::unexpected("Truncated OSGB ArrayData metadata");
                }
                result.binding = binding;
                return result;
            }

            [[nodiscard]] std::expected<ParsedArray, std::string> read_array_object(const int depth) {
                auto cls = read_string();
                if (!cls) {
                    return std::unexpected(cls.error());
                }
                if (cls->empty()) {
                    return ParsedArray{};
                }
                std::uint32_t id = 0u;
                if (!read_pod(id)) {
                    return std::unexpected("Truncated OSGB Array object UniqueID");
                }
                if (id == 0u) {
                    return ParsedArray{};
                }
                if (const auto it = object_cache_.find(id); it != object_cache_.end()) {
                    const auto* cached = std::get_if<ParsedArray>(&it->second);
                    if (cached == nullptr) {
                        return std::unexpected(std::format(
                            "OSGB UniqueID {} already bound to incompatible object type (expected Array)", id));
                    }
                    return *cached;
                }
                if (auto bp = begin_object_parse(id); !bp) {
                    return std::unexpected(bp.error());
                }
                if (auto b = read_begin_bracket(); !b) {
                    return std::unexpected(b.error());
                }

                std::int32_t array_type = -1;
                if (*cls == "osg::Vec3Array") {
                    array_type = kIdVec3Array;
                } else if (*cls == "osg::Vec2Array") {
                    array_type = kIdVec2Array;
                } else if (*cls == "osg::Vec4ubArray") {
                    array_type = kIdVec4ubArray;
                } else if (*cls == "osg::Vec3ubArray") {
                    array_type = kIdVec3ubArray;
                } else if (*cls == "osg::Vec4Array") {
                    array_type = kIdVec4Array;
                } else if (*cls == "osg::Vec3dArray") {
                    array_type = kIdVec3dArray;
                } else if (*cls == "osg::Vec2dArray") {
                    array_type = kIdVec2dArray;
                } else if (*cls == "osg::Vec4dArray") {
                    array_type = kIdVec4dArray;
                } else if (*cls == "osg::UIntArray") {
                    array_type = kIdUIntArray;
                } else if (*cls == "osg::UShortArray") {
                    array_type = kIdUShortArray;
                } else if (*cls == "osg::UByteArray") {
                    array_type = kIdUByteArray;
                } else if (use_brackets_) {
                    if (auto e = advance_to_end_bracket(); !e) {
                        return std::unexpected(e.error());
                    }
                    finish_object_parse(id, ParsedArray{});
                    return ParsedArray{};
                } else {
                    return std::unexpected(std::format("Unsupported OSGB Array class '{}'", *cls));
                }

                if (auto r = skip_object_fields(depth + 1); !r) {
                    return std::unexpected(r.error());
                }
                std::int32_t binding = kBindOff;
                if (!read_pod(binding)) {
                    return std::unexpected("Truncated OSGB Array::Binding");
                }
                auto normalize = read_bool();
                if (!normalize) {
                    return std::unexpected(normalize.error());
                }
                auto preserve = read_bool();
                if (!preserve) {
                    return std::unexpected(preserve.error());
                }
                std::uint32_t count = 0u;
                if (!read_pod(count)) {
                    return std::unexpected("Truncated OSGB Array element count");
                }
                if (auto vb = read_begin_bracket(); !vb) {
                    return std::unexpected(vb.error());
                }
                auto arr = decode_array_payload(array_type, count);
                if (!arr) {
                    return std::unexpected(arr.error());
                }
                arr->binding = binding;
                if (auto ve = read_end_bracket(); !ve) {
                    return std::unexpected(ve.error());
                }
                if (auto e = read_end_bracket(); !e) {
                    return std::unexpected(e.error());
                }
                finish_object_parse(id, *arr);
                return *arr;
            }

            static std::expected<void, std::string> append_primitives_as_triangles(
                const std::int32_t mode,
                const std::vector<std::uint32_t>& raw_indices,
                std::vector<std::uint32_t>& dst,
                std::uint64_t& total_tile_indices) {
                if (raw_indices.empty()) {
                    return {};
                }
                if (mode == kGlTriangles) {
                    if ((raw_indices.size() % 3u) != 0u) {
                        return std::unexpected(std::format(
                            "GL_TRIANGLES index count {} is not a multiple of 3", raw_indices.size()));
                    }
                    const std::uint64_t add = static_cast<std::uint64_t>(raw_indices.size());
                    if (add > kMaxTotalTileIndices - total_tile_indices) {
                        return std::unexpected(std::format(
                            "OSGB tile cumulative index count exceeds budget ({})", kMaxTotalTileIndices));
                    }
                    total_tile_indices += add;
                    dst.insert(dst.end(), raw_indices.begin(), raw_indices.end());
                    return {};
                }
                if (mode == kGlTriangleStrip) {
                    if (raw_indices.size() < 3u) {
                        return std::unexpected("GL_TRIANGLE_STRIP has fewer than 3 indices");
                    }
                    const std::uint64_t tri_count = static_cast<std::uint64_t>(raw_indices.size() - 2u);
                    if (tri_count > (kMaxTotalTileIndices - total_tile_indices) / 3u) {
                        return std::unexpected(std::format(
                            "OSGB tile cumulative index count exceeds budget ({})", kMaxTotalTileIndices));
                    }
                    total_tile_indices += tri_count * 3u;
                    dst.reserve(dst.size() + static_cast<std::size_t>(tri_count * 3u));
                    for (std::size_t i = 0u; i + 2u < raw_indices.size(); ++i) {
                        if ((i & 1u) == 0u) {
                            dst.push_back(raw_indices[i]);
                            dst.push_back(raw_indices[i + 1u]);
                            dst.push_back(raw_indices[i + 2u]);
                        } else {
                            dst.push_back(raw_indices[i + 1u]);
                            dst.push_back(raw_indices[i]);
                            dst.push_back(raw_indices[i + 2u]);
                        }
                    }
                    return {};
                }
                if (mode == kGlTriangleFan) {
                    if (raw_indices.size() < 3u) {
                        return std::unexpected("GL_TRIANGLE_FAN has fewer than 3 indices");
                    }
                    const std::uint64_t tri_count = static_cast<std::uint64_t>(raw_indices.size() - 2u);
                    if (tri_count > (kMaxTotalTileIndices - total_tile_indices) / 3u) {
                        return std::unexpected(std::format(
                            "OSGB tile cumulative index count exceeds budget ({})", kMaxTotalTileIndices));
                    }
                    total_tile_indices += tri_count * 3u;
                    dst.reserve(dst.size() + static_cast<std::size_t>(tri_count * 3u));
                    const std::uint32_t anchor = raw_indices[0];
                    for (std::size_t i = 1u; i + 1u < raw_indices.size(); ++i) {
                        dst.push_back(anchor);
                        dst.push_back(raw_indices[i]);
                        dst.push_back(raw_indices[i + 1u]);
                    }
                    return {};
                }
                return std::unexpected(std::format("Unsupported OSGB primitive mode 0x{:X}", static_cast<std::uint32_t>(mode)));
            }

            [[nodiscard]] std::expected<void, std::string> read_primitive_set(std::vector<std::uint32_t>& out_indices) {
                std::int32_t prim_type = 0;
                std::int32_t mode = 0;
                if (!read_pod(prim_type) || !read_pod(mode)) {
                    return std::unexpected("Truncated OSGB PrimitiveSet header");
                }
                if (version_ >= 97u) {
                    std::uint32_t num_instances = 0u;
                    if (!read_pod(num_instances)) {
                        return std::unexpected("Truncated OSGB PrimitiveSet::numInstances");
                    }
                }

                std::vector<std::uint32_t> raw;
                if (prim_type == kIdDrawArrays) {
                    std::int32_t first = 0;
                    std::int32_t count = 0;
                    if (!read_pod(first) || !read_pod(count) || first < 0 || count < 0 ||
                        static_cast<std::uint32_t>(count) > kMaxContainerEntries) {
                        return std::unexpected("Invalid OSGB DrawArrays range");
                    }
                    const std::uint64_t ufirst = static_cast<std::uint64_t>(first);
                    const std::uint64_t ucount = static_cast<std::uint64_t>(count);
                    if (ucount > 0u &&
                        (ufirst + (ucount - 1u)) > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
                        return std::unexpected("OSGB DrawArrays index range overflows uint32");
                    }
                    raw.reserve(static_cast<std::size_t>(ucount));
                    for (std::uint64_t i = 0u; i < ucount; ++i) {
                        raw.push_back(static_cast<std::uint32_t>(ufirst + i));
                    }
                    return append_primitives_as_triangles(mode, raw, out_indices, total_tile_indices_);
                }
                if (prim_type == kIdDrawArrayLength) {
                    std::int32_t first = 0;
                    std::uint32_t num_lengths = 0u;
                    if (!read_pod(first) || !read_pod(num_lengths) || first < 0 ||
                        num_lengths > kMaxContainerEntries) {
                        return std::unexpected("Invalid OSGB DrawArrayLengths header");
                    }
                    if (auto b = read_begin_bracket(); !b) {
                        return b;
                    }
                    std::uint64_t cursor = static_cast<std::uint64_t>(first);
                    for (std::uint32_t i = 0u; i < num_lengths; ++i) {
                        std::int32_t len = 0;
                        if (!read_pod(len) || len < 0 || static_cast<std::uint32_t>(len) > kMaxContainerEntries) {
                            return std::unexpected("Invalid OSGB DrawArrayLengths entry");
                        }
                        const std::uint64_t ulen = static_cast<std::uint64_t>(len);
                        if (ulen > 0u &&
                            (cursor + (ulen - 1u)) > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
                            return std::unexpected("OSGB DrawArrayLengths index range overflows uint32");
                        }
                        raw.clear();
                        raw.reserve(static_cast<std::size_t>(ulen));
                        for (std::uint64_t k = 0u; k < ulen; ++k) {
                            raw.push_back(static_cast<std::uint32_t>(cursor + k));
                        }
                        cursor += ulen;
                        if (auto r = append_primitives_as_triangles(mode, raw, out_indices, total_tile_indices_); !r) {
                            return r;
                        }
                    }
                    return read_end_bracket();
                }
                if (prim_type == kIdDrawElementsUByte) {
                    std::int32_t count = 0;
                    if (!read_pod(count) || count < 0 || static_cast<std::size_t>(count) > remaining()) {
                        return std::unexpected("Invalid OSGB DrawElementsUByte count");
                    }
                    raw.resize(static_cast<std::size_t>(count));
                    for (std::int32_t i = 0; i < count; ++i) {
                        std::uint8_t idx = 0u;
                        if (!read_pod(idx)) {
                            return std::unexpected("Truncated OSGB DrawElementsUByte");
                        }
                        raw[static_cast<std::size_t>(i)] = idx;
                    }
                    return append_primitives_as_triangles(mode, raw, out_indices, total_tile_indices_);
                }
                if (prim_type == kIdDrawElementsUShort) {
                    std::int32_t count = 0;
                    if (!read_pod(count) || count < 0 ||
                        static_cast<std::size_t>(count) > remaining() / sizeof(std::uint16_t)) {
                        return std::unexpected("Invalid OSGB DrawElementsUShort count");
                    }
                    raw.resize(static_cast<std::size_t>(count));
                    for (std::int32_t i = 0; i < count; ++i) {
                        std::uint16_t idx = 0u;
                        if (!read_pod(idx)) {
                            return std::unexpected("Truncated OSGB DrawElementsUShort");
                        }
                        raw[static_cast<std::size_t>(i)] = idx;
                    }
                    return append_primitives_as_triangles(mode, raw, out_indices, total_tile_indices_);
                }
                if (prim_type == kIdDrawElementsUInt) {
                    std::int32_t count = 0;
                    if (!read_pod(count) || count < 0 ||
                        static_cast<std::size_t>(count) > remaining() / sizeof(std::uint32_t)) {
                        return std::unexpected("Invalid OSGB DrawElementsUInt count");
                    }
                    raw.resize(static_cast<std::size_t>(count));
                    if (!read_bytes(
                            reinterpret_cast<std::uint8_t*>(raw.data()),
                            static_cast<std::size_t>(count) * sizeof(std::uint32_t))) {
                        return std::unexpected("Truncated OSGB DrawElementsUInt");
                    }
                    return append_primitives_as_triangles(mode, raw, out_indices, total_tile_indices_);
                }
                return std::unexpected(std::format("Unsupported OSGB PrimitiveSet type {}", prim_type));
            }

            [[nodiscard]] std::expected<void, std::string> emit_batch(
                const std::uint32_t geometry_id,
                const CachedGeometry& geom,
                const glm::dmat4& world_transform,
                const int fallback_texture_index,
                const bool count_indices,
                const bool is_absolute = false) {
                if (geom.positions.empty() || geom.indices.empty()) {
                    return {};
                }
                if (tile_.batches.size() >= kMaxContainerEntries) {
                    return std::unexpected("OSGB batch count exceeds limit");
                }
                if (count_indices) {
                    const std::uint64_t add = static_cast<std::uint64_t>(geom.indices.size());
                    if (add > kMaxTotalTileIndices - total_tile_indices_) {
                        return std::unexpected(std::format(
                            "OSGB tile cumulative index count exceeds budget ({})", kMaxTotalTileIndices));
                    }
                    total_tile_indices_ += add;
                }
                const std::size_t nv = geom.positions.size();
                if (!geom.normals.empty() && geom.normals.size() != nv) {
                    return std::unexpected(std::format(
                        "OSGB Geometry normals count ({}) != vertex count ({})", geom.normals.size(), nv));
                }
                if (!geom.uvs.empty() && geom.uvs.size() != nv) {
                    return std::unexpected(std::format(
                        "OSGB Geometry UV count ({}) != vertex count ({})", geom.uvs.size(), nv));
                }
                if (!geom.colors.empty() && geom.colors.size() != nv) {
                    return std::unexpected(std::format(
                        "OSGB Geometry color count ({}) != vertex count ({})", geom.colors.size(), nv));
                }
                for (const std::uint32_t idx : geom.indices) {
                    if (idx >= nv) {
                        return std::unexpected(std::format(
                            "OSGB Geometry index {} out of range ({})", idx, nv));
                    }
                }
                if (!is_finite_dmat4(world_transform)) {
                    return std::unexpected("Non-finite OSGB world transform");
                }
                for (const glm::vec3& p : geom.positions) {
                    if (!is_finite_vec3(p)) {
                        return std::unexpected("Non-finite vertex position in OSGB Geometry");
                    }
                }
                for (const glm::vec2& uv : geom.uvs) {
                    if (!is_finite_vec2(uv)) {
                        return std::unexpected("Non-finite UV coordinate in OSGB Geometry");
                    }
                }

                OsgbDrawBatch batch;
                batch.world_transform = world_transform;
                batch.local_origin = glm::dvec3(world_transform[3][0], world_transform[3][1], world_transform[3][2]);
                batch.positions = geom.positions;
                batch.normals = geom.normals;
                batch.uvs = geom.uvs;
                batch.colors = geom.colors;
                batch.indices = geom.indices;
                batch.texture_index = (geom.texture_index >= 0) ? geom.texture_index : fallback_texture_index;
                batch.has_vertex_colors = geom.has_vertex_colors;
                // Per-batch and tile-level world AABBs are finalized once at the end of parse().
                tile_.batches.push_back(std::move(batch));
                batch_geometry_ids_.push_back(geometry_id);
                batch_is_absolute_.push_back(is_absolute);
                return {};
            }

            [[nodiscard]] std::expected<void, std::string> read_geometry(
                const std::uint32_t id,
                const glm::dmat4& world_transform,
                const int inherited_tex_idx,
                const int depth) {
                if (id == 0u) {
                    return {};
                }
                if (const auto it = object_cache_.find(id); it != object_cache_.end()) {
                    const auto* cached = std::get_if<CachedGeometry>(&it->second);
                    if (cached == nullptr) {
                        return std::unexpected(std::format(
                            "OSGB UniqueID {} already bound to incompatible object type (expected Geometry)", id));
                    }
                    return emit_batch(id, *cached, world_transform, inherited_tex_idx, true);
                }
                if (auto bp = begin_object_parse(id); !bp) {
                    return bp;
                }

                if (auto b = read_begin_bracket(); !b) {
                    return b;
                }
                if (auto r = skip_object_fields(depth + 1); !r) {
                    return r;
                }

                // osg::Drawable (v80..v115: not derived from osg::Node)
                int geom_tex_idx = -1;
                auto has_ss = read_bool();
                if (!has_ss) {
                    return std::unexpected(has_ss.error());
                }
                if (*has_ss) {
                    auto ss_res = read_stateset(depth + 1);
                    if (!ss_res) {
                        return std::unexpected(ss_res.error());
                    }
                    geom_tex_idx = *ss_res;
                }
                auto has_init_bound = read_bool();
                if (!has_init_bound) {
                    return std::unexpected(has_init_bound.error());
                }
                if (*has_init_bound) {
                    if (use_brackets_) {
                        if (auto bb = read_begin_bracket(); !bb) {
                            return bb;
                        }
                        if (auto be = advance_to_end_bracket(); !be) {
                            return be;
                        }
                    } else if (!skip_bytes(6u * sizeof(float))) {
                        return std::unexpected("Truncated Drawable::InitialBound");
                    }
                }
                for (int cb = 0; cb < 2; ++cb) { // ComputeBoundingBoxCallback, Shape
                    auto has_obj = read_bool();
                    if (!has_obj) {
                        return std::unexpected(has_obj.error());
                    }
                    if (*has_obj) {
                        if (auto r = skip_generic_object(depth + 1); !r) {
                            return r;
                        }
                    }
                }
                if (!skip_bytes(3u)) { // SupportsDisplayList, UseDisplayList, UseVertexBufferObjects
                    return std::unexpected("Truncated Drawable display list flags");
                }
                for (int cb = 0; cb < 4; ++cb) { // Update/Event/Cull/DrawCallback
                    auto has_cb = read_bool();
                    if (!has_cb) {
                        return std::unexpected(has_cb.error());
                    }
                    if (*has_cb) {
                        if (auto r = skip_generic_object(depth + 1); !r) {
                            return r;
                        }
                    }
                }

                // osg::Geometry
                CachedGeometry geom;
                geom.texture_index = geom_tex_idx;

                std::uint32_t prim_count = 0u;
                if (!read_pod(prim_count) || prim_count > kMaxContainerEntries) {
                    return std::unexpected("Invalid OSGB Geometry PrimitiveSetList count");
                }
                if (auto pb = read_begin_bracket(); !pb) {
                    return pb;
                }
                for (std::uint32_t p = 0u; p < prim_count; ++p) {
                    if (auto r = read_primitive_set(geom.indices); !r) {
                        return r;
                    }
                }
                if (auto pe = read_end_bracket(); !pe) {
                    return pe;
                }

                std::int32_t normal_binding = kBindOff;
                std::int32_t color_binding = kBindOff;

                if (version_ < 112u) {
                    auto read_opt_array_data = [&]() -> std::expected<ParsedArray, std::string> {
                        auto active = read_bool();
                        if (!active) {
                            return std::unexpected(active.error());
                        }
                        if (!*active) {
                            return ParsedArray{};
                        }
                        return read_array_data();
                    };

                    auto v_res = read_opt_array_data();
                    if (!v_res) {
                        return std::unexpected(v_res.error());
                    }
                    geom.positions = std::move(v_res->vec3);

                    auto n_res = read_opt_array_data();
                    if (!n_res) {
                        return std::unexpected(n_res.error());
                    }
                    geom.normals = std::move(n_res->vec3);
                    normal_binding = n_res->binding;

                    auto c_res = read_opt_array_data();
                    if (!c_res) {
                        return std::unexpected(c_res.error());
                    }
                    if (c_res->has_color) {
                        geom.colors = std::move(c_res->color);
                        geom.has_vertex_colors = !geom.colors.empty();
                        color_binding = c_res->binding;
                    }

                    if (auto sc_res = read_opt_array_data(); !sc_res) {
                        return std::unexpected(sc_res.error());
                    }
                    if (auto fc_res = read_opt_array_data(); !fc_res) {
                        return std::unexpected(fc_res.error());
                    }

                    auto has_tex = read_bool();
                    if (!has_tex) {
                        return std::unexpected(has_tex.error());
                    }
                    if (*has_tex) {
                        std::uint32_t units = 0u;
                        if (!read_pod(units) || units > kMaxContainerEntries) {
                            return std::unexpected("Invalid OSGB TexCoordData unit count");
                        }
                        if (auto tb = read_begin_bracket(); !tb) {
                            return tb;
                        }
                        for (std::uint32_t u = 0u; u < units; ++u) {
                            auto uv_res = read_array_data();
                            if (!uv_res) {
                                return std::unexpected(uv_res.error());
                            }
                            if (u == 0u && uv_res->has_vec2) {
                                geom.uvs = std::move(uv_res->vec2);
                            }
                        }
                        if (auto te = read_end_bracket(); !te) {
                            return te;
                        }
                    }

                    auto has_attrib = read_bool();
                    if (!has_attrib) {
                        return std::unexpected(has_attrib.error());
                    }
                    if (*has_attrib) {
                        std::uint32_t units = 0u;
                        if (!read_pod(units) || units > kMaxContainerEntries) {
                            return std::unexpected("Invalid OSGB VertexAttribData unit count");
                        }
                        if (auto ab = read_begin_bracket(); !ab) {
                            return ab;
                        }
                        for (std::uint32_t u = 0u; u < units; ++u) {
                            if (auto a_res = read_array_data(); !a_res) {
                                return std::unexpected(a_res.error());
                            }
                        }
                        if (auto ae = read_end_bracket(); !ae) {
                            return ae;
                        }
                    }

                    if (!skip_bytes(1u)) { // FastPathHint
                        return std::unexpected("Truncated Geometry::FastPathHint");
                    }
                } else {
                    auto read_opt_array_obj = [&]() -> std::expected<ParsedArray, std::string> {
                        auto active = read_bool();
                        if (!active) {
                            return std::unexpected(active.error());
                        }
                        if (!*active) {
                            return ParsedArray{};
                        }
                        return read_array_object(depth + 1);
                    };

                    auto v_res = read_opt_array_obj();
                    if (!v_res) {
                        return std::unexpected(v_res.error());
                    }
                    geom.positions = std::move(v_res->vec3);

                    auto n_res = read_opt_array_obj();
                    if (!n_res) {
                        return std::unexpected(n_res.error());
                    }
                    geom.normals = std::move(n_res->vec3);
                    normal_binding = n_res->binding;

                    auto c_res = read_opt_array_obj();
                    if (!c_res) {
                        return std::unexpected(c_res.error());
                    }
                    if (c_res->has_color) {
                        geom.colors = std::move(c_res->color);
                        geom.has_vertex_colors = !geom.colors.empty();
                        color_binding = c_res->binding;
                    }

                    if (auto sc_res = read_opt_array_obj(); !sc_res) {
                        return std::unexpected(sc_res.error());
                    }
                    if (auto fc_res = read_opt_array_obj(); !fc_res) {
                        return std::unexpected(fc_res.error());
                    }

                    auto has_tex = read_bool();
                    if (!has_tex) {
                        return std::unexpected(has_tex.error());
                    }
                    if (*has_tex) {
                        std::uint32_t units = 0u;
                        if (!read_pod(units) || units > kMaxContainerEntries) {
                            return std::unexpected("Invalid OSGB TexCoordArrayList unit count");
                        }
                        if (auto tb = read_begin_bracket(); !tb) {
                            return tb;
                        }
                        for (std::uint32_t u = 0u; u < units; ++u) {
                            auto uv_res = read_array_object(depth + 1);
                            if (!uv_res) {
                                return std::unexpected(uv_res.error());
                            }
                            if (u == 0u && uv_res->has_vec2) {
                                geom.uvs = std::move(uv_res->vec2);
                            }
                        }
                        if (auto te = read_end_bracket(); !te) {
                            return te;
                        }
                    }

                    auto has_attrib = read_bool();
                    if (!has_attrib) {
                        return std::unexpected(has_attrib.error());
                    }
                    if (*has_attrib) {
                        std::uint32_t units = 0u;
                        if (!read_pod(units) || units > kMaxContainerEntries) {
                            return std::unexpected("Invalid OSGB VertexAttribArrayList unit count");
                        }
                        if (auto ab = read_begin_bracket(); !ab) {
                            return ab;
                        }
                        for (std::uint32_t u = 0u; u < units; ++u) {
                            if (auto a_res = read_array_object(depth + 1); !a_res) {
                                return std::unexpected(a_res.error());
                            }
                        }
                        if (auto ae = read_end_bracket(); !ae) {
                            return ae;
                        }
                    }
                }

                if (auto e = read_end_bracket(); !e) {
                    return e;
                }

                const std::size_t nv = geom.positions.size();
                if (normal_binding == kBindOverall && geom.normals.size() == 1u && nv > 0u) {
                    const glm::vec3 n0 = geom.normals[0];
                    geom.normals.assign(nv, n0);
                }
                if (color_binding == kBindOverall && geom.colors.size() == 1u && nv > 0u) {
                    const glm::u8vec4 c0 = geom.colors[0];
                    geom.colors.assign(nv, c0);
                    geom.has_vertex_colors = true;
                }

                // Flip V from OpenGL bottom-left convention to D3D11 top-left convention.
                for (glm::vec2& uv : geom.uvs) {
                    uv.y = 1.0f - uv.y;
                }

                finish_object_parse(id, std::move(geom));
                const auto it = object_cache_.find(id);
                const auto* stored = (it != object_cache_.end())
                                         ? std::get_if<CachedGeometry>(&it->second)
                                         : nullptr;
                if (stored == nullptr) {
                    return std::unexpected(std::format(
                        "OSGB internal error: Geometry UniqueID {} missing from cache", id));
                }
                return emit_batch(id, *stored, world_transform, inherited_tex_idx, false);
            }

            struct LodFields {
                bool has_sphere = false;
                glm::dvec3 local_center{0.0};
                double local_radius = 0.0;
                OsgbRangeMode range_mode = OsgbRangeMode::PixelSizeOnScreen;
                std::vector<std::pair<float, float>> ranges;
            };

            [[nodiscard]] std::expected<LodFields, std::string> read_lod_fields() {
                LodFields lf;
                std::int32_t center_mode = 0;
                if (!read_pod(center_mode)) {
                    return std::unexpected("Truncated LOD::CenterMode");
                }
                auto has_user_center = read_bool();
                if (!has_user_center) {
                    return std::unexpected(has_user_center.error());
                }
                if (*has_user_center) {
                    if (!read_pod(lf.local_center.x) || !read_pod(lf.local_center.y) ||
                        !read_pod(lf.local_center.z) || !read_pod(lf.local_radius)) {
                        return std::unexpected("Truncated LOD::UserCenter");
                    }
                    if (!is_finite_dvec3(lf.local_center) || !std::isfinite(lf.local_radius) || lf.local_radius < 0.0) {
                        return std::unexpected("Invalid LOD::UserCenter sphere values");
                    }
                    lf.has_sphere = true;
                }
                std::int32_t range_mode = 0;
                if (!read_pod(range_mode)) {
                    return std::unexpected("Truncated LOD::RangeMode");
                }
                if (range_mode == 0) {
                    lf.range_mode = OsgbRangeMode::DistanceFromEye;
                } else if (range_mode == 1) {
                    lf.range_mode = OsgbRangeMode::PixelSizeOnScreen;
                } else {
                    return std::unexpected(std::format("Unsupported OSGB LOD::RangeMode {}", range_mode));
                }

                auto has_ranges = read_bool();
                if (!has_ranges) {
                    return std::unexpected(has_ranges.error());
                }
                if (*has_ranges) {
                    std::uint32_t num = 0u;
                    if (!read_pod(num) || num > kMaxContainerEntries) {
                        return std::unexpected("Invalid LOD::RangeList count");
                    }
                    if (auto b = read_begin_bracket(); !b) {
                        return std::unexpected(b.error());
                    }
                    lf.ranges.reserve(num);
                    for (std::uint32_t i = 0u; i < num; ++i) {
                        float rmin = 0.0f;
                        float rmax = 0.0f;
                        if (!read_pod(rmin) || !read_pod(rmax)) {
                            return std::unexpected("Truncated LOD::RangeList entry");
                        }
                        if (!std::isfinite(rmin) || !std::isfinite(rmax)) {
                            return std::unexpected("Non-finite LOD::RangeList value");
                        }
                        lf.ranges.emplace_back(rmin, rmax);
                    }
                    if (auto e = read_end_bracket(); !e) {
                        return std::unexpected(e.error());
                    }
                }
                return lf;
            }

            [[nodiscard]] std::expected<void, std::string> finalize_bounds() {
                glm::dvec3 tile_min(std::numeric_limits<double>::infinity());
                glm::dvec3 tile_max(-std::numeric_limits<double>::infinity());
                bool any = false;
                for (auto& batch : tile_.batches) {
                    if (!is_finite_dmat4(batch.world_transform)) {
                        return std::unexpected("Non-finite OSGB batch world transform");
                    }
                    batch.local_origin = glm::dvec3(
                        batch.world_transform[3][0],
                        batch.world_transform[3][1],
                        batch.world_transform[3][2]);
                    glm::dvec3 aabb_min(std::numeric_limits<double>::infinity());
                    glm::dvec3 aabb_max(-std::numeric_limits<double>::infinity());
                    for (const glm::vec3& p : batch.positions) {
                        const glm::dvec4 wp4 = batch.world_transform * glm::dvec4(
                            static_cast<double>(p.x), static_cast<double>(p.y), static_cast<double>(p.z), 1.0);
                        const glm::dvec3 wp(wp4.x, wp4.y, wp4.z);
                        if (!is_finite_dvec3(wp)) {
                            return std::unexpected("Non-finite transformed vertex position in OSGB Geometry");
                        }
                        aabb_min = glm::min(aabb_min, wp);
                        aabb_max = glm::max(aabb_max, wp);
                    }
                    batch.world_aabb_min = aabb_min;
                    batch.world_aabb_max = aabb_max;
                    tile_min = glm::min(tile_min, aabb_min);
                    tile_max = glm::max(tile_max, aabb_max);
                    any = true;
                }
                if (any) {
                    tile_.world_aabb_min = tile_min;
                    tile_.world_aabb_max = tile_max;
                    tile_.has_bounds = true;
                }
                return {};
            }

            [[nodiscard]] std::expected<void, std::string> apply_transform_to_range(
                const std::size_t batch_start,
                const std::size_t plod_start,
                const glm::dmat4& transform,
                const bool mark_absolute) {
                const bool is_ident = is_identity_dmat4(transform);
                if (is_ident && !mark_absolute) {
                    return {};
                }
                if (!is_finite_dmat4(transform)) {
                    return std::unexpected("Non-finite transform in OSGB scene graph");
                }
                if (is_ident) {
                    for (std::size_t bi = batch_start; bi < tile_.batches.size(); ++bi) {
                        batch_is_absolute_[bi] = true;
                    }
                    for (std::size_t pi = plod_start; pi < tile_.paged_lods.size(); ++pi) {
                        plod_is_absolute_[pi] = true;
                    }
                    return {};
                }

                for (std::size_t bi = batch_start; bi < tile_.batches.size(); ++bi) {
                    if (batch_is_absolute_[bi]) {
                        continue;
                    }
                    auto& batch = tile_.batches[bi];
                    batch.world_transform = transform * batch.world_transform;
                    if (!is_finite_dmat4(batch.world_transform)) {
                        return std::unexpected("Non-finite composed OSGB batch world transform");
                    }
                    batch.local_origin = glm::dvec3(
                        batch.world_transform[3][0],
                        batch.world_transform[3][1],
                        batch.world_transform[3][2]);
                    if (mark_absolute) {
                        batch_is_absolute_[bi] = true;
                    }
                }

                const double sx = glm::length(glm::dvec3(transform[0]));
                const double sy = glm::length(glm::dvec3(transform[1]));
                const double sz = glm::length(glm::dvec3(transform[2]));
                const double max_scale = std::max({sx, sy, sz});
                for (std::size_t pi = plod_start; pi < tile_.paged_lods.size(); ++pi) {
                    if (plod_is_absolute_[pi]) {
                        continue;
                    }
                    auto& plod = tile_.paged_lods[pi];
                    const glm::dvec4 wc4 = transform * glm::dvec4(plod.world_center, 1.0);
                    plod.world_transform = transform * plod.world_transform;
                    plod.world_center = {wc4.x, wc4.y, wc4.z};
                    plod.world_radius *= max_scale;
                    if (!is_finite_dmat4(plod.world_transform) ||
                        !is_finite_dvec3(plod.world_center) ||
                        !std::isfinite(plod.world_radius)) {
                        return std::unexpected("Non-finite PagedLOD bounding sphere after MatrixTransform");
                    }
                    if (mark_absolute) {
                        plod_is_absolute_[pi] = true;
                    }
                }
                return {};
            }

            [[nodiscard]] CachedNodeSubtree snapshot_subtree(
                const std::size_t batch_start,
                const std::size_t plod_start) const {
                CachedNodeSubtree sub;
                const std::size_t n_batches = tile_.batches.size() - batch_start;
                sub.batch_refs.reserve(n_batches);
                for (std::size_t bi = batch_start; bi < tile_.batches.size(); ++bi) {
                    sub.batch_refs.push_back(CachedBatchRef{
                        .geometry_id = batch_geometry_ids_[bi],
                        .local_transform = tile_.batches[bi].world_transform,
                        .texture_index = tile_.batches[bi].texture_index,
                        .is_absolute = batch_is_absolute_[bi],
                    });
                }
                sub.paged_lods.assign(
                    tile_.paged_lods.begin() + static_cast<std::ptrdiff_t>(plod_start),
                    tile_.paged_lods.end());
                sub.plod_is_absolute.assign(
                    plod_is_absolute_.begin() + static_cast<std::ptrdiff_t>(plod_start),
                    plod_is_absolute_.end());
                return sub;
            }

            [[nodiscard]] std::expected<void, std::string> replay_node_subtree(
                const CachedNodeSubtree& sub,
                const glm::dmat4& parent_world) {
                if (sub.batch_refs.size() > kMaxContainerEntries ||
                    tile_.batches.size() > kMaxContainerEntries - sub.batch_refs.size()) {
                    return std::unexpected("OSGB instanced batch count exceeds limit");
                }
                for (const CachedBatchRef& ref : sub.batch_refs) {
                    const auto it = object_cache_.find(ref.geometry_id);
                    const auto* geom = (it != object_cache_.end())
                                           ? std::get_if<CachedGeometry>(&it->second)
                                           : nullptr;
                    if (geom == nullptr) {
                        return std::unexpected(std::format(
                            "OSGB instanced node references missing or invalid Geometry UniqueID {}",
                            ref.geometry_id));
                    }
                    const glm::dmat4 world = ref.is_absolute
                                                 ? ref.local_transform
                                                 : (parent_world * ref.local_transform);
                    if (auto r = emit_batch(ref.geometry_id, *geom, world, ref.texture_index, true, ref.is_absolute); !r) {
                        return r;
                    }
                }

                if (!sub.paged_lods.empty()) {
                    const std::size_t plod_start = tile_.paged_lods.size();
                    tile_.paged_lods.insert(tile_.paged_lods.end(), sub.paged_lods.begin(), sub.paged_lods.end());
                    plod_is_absolute_.insert(
                        plod_is_absolute_.end(), sub.plod_is_absolute.begin(), sub.plod_is_absolute.end());
                    return apply_transform_to_range(tile_.batches.size(), plod_start, parent_world, false);
                }
                return {};
            }

            [[nodiscard]] std::expected<void, std::string> read_scene_object(
                const glm::dmat4& parent_world,
                const int inherited_tex_idx,
                const int depth) {
                if (depth > kMaxRecursionDepth) {
                    return std::unexpected("OSGB scene graph nesting depth exceeded");
                }
                auto cls = read_string();
                if (!cls) {
                    return std::unexpected(cls.error());
                }
                if (cls->empty()) {
                    return {};
                }
                std::uint32_t id = 0u;
                if (!read_pod(id)) {
                    return std::unexpected("Truncated OSGB object UniqueID");
                }
                if (id == 0u) {
                    return {};
                }

                if (*cls == "osg::Geometry") {
                    return read_geometry(id, parent_world, inherited_tex_idx, depth);
                }

                if (const auto it = object_cache_.find(id); it != object_cache_.end()) {
                    const auto* sub = std::get_if<CachedNodeSubtree>(&it->second);
                    if (sub == nullptr) {
                        return std::unexpected(std::format(
                            "OSGB UniqueID {} already bound to incompatible object type (expected scene node)", id));
                    }
                    return replay_node_subtree(*sub, parent_world);
                }
                if (auto bp = begin_object_parse(id); !bp) {
                    return bp;
                }

                const std::size_t batch_start = tile_.batches.size();
                const std::size_t plod_start = tile_.paged_lods.size();

                if (*cls == "osg::Group") {
                    if (auto b = read_begin_bracket(); !b) {
                        return b;
                    }
                    if (auto r = skip_object_fields(depth + 1); !r) {
                        return r;
                    }
                    auto node_tex = read_node_fields(depth + 1);
                    if (!node_tex) {
                        return std::unexpected(node_tex.error());
                    }
                    const int eff_tex = (*node_tex >= 0) ? *node_tex : inherited_tex_idx;
                    auto has_children = read_bool();
                    if (!has_children) {
                        return std::unexpected(has_children.error());
                    }
                    if (*has_children) {
                        std::uint32_t n = 0u;
                        if (!read_pod(n) || n > kMaxContainerEntries) {
                            return std::unexpected("Invalid Group::Children count");
                        }
                        if (auto cb = read_begin_bracket(); !cb) {
                            return cb;
                        }
                        for (std::uint32_t i = 0u; i < n; ++i) {
                            if (auto r = read_scene_object(glm::dmat4{1.0}, eff_tex, depth + 1); !r) {
                                return r;
                            }
                        }
                        if (auto ce = read_end_bracket(); !ce) {
                            return ce;
                        }
                    }
                    if (auto e = read_end_bracket(); !e) {
                        return e;
                    }
                    finish_object_parse(id, snapshot_subtree(batch_start, plod_start));
                    return apply_transform_to_range(batch_start, plod_start, parent_world, false);
                }

                if (*cls == "osg::MatrixTransform") {
                    if (auto b = read_begin_bracket(); !b) {
                        return b;
                    }
                    if (auto r = skip_object_fields(depth + 1); !r) {
                        return r;
                    }
                    auto node_tex = read_node_fields(depth + 1);
                    if (!node_tex) {
                        return std::unexpected(node_tex.error());
                    }
                    const int eff_tex = (*node_tex >= 0) ? *node_tex : inherited_tex_idx;

                    auto has_children = read_bool();
                    if (!has_children) {
                        return std::unexpected(has_children.error());
                    }
                    if (*has_children) {
                        std::uint32_t n = 0u;
                        if (!read_pod(n) || n > kMaxContainerEntries) {
                            return std::unexpected("Invalid MatrixTransform::Children count");
                        }
                        if (auto cb = read_begin_bracket(); !cb) {
                            return cb;
                        }
                        for (std::uint32_t i = 0u; i < n; ++i) {
                            if (auto r = read_scene_object(glm::dmat4{1.0}, eff_tex, depth + 1); !r) {
                                return r;
                            }
                        }
                        if (auto ce = read_end_bracket(); !ce) {
                            return ce;
                        }
                    }

                    std::int32_t ref_frame = 0;
                    if (!read_pod(ref_frame)) {
                        return std::unexpected("Truncated Transform::ReferenceFrame");
                    }
                    // Standard OSG2 MatrixTransform serializes Matrixd directly as 16 doubles
                    // (row-major; translation in elements [12..14] maps to GLM column 3) with no
                    // in-stream float/double type tag in upstream OpenSceneGraph.
                    glm::dmat4 local_mat(0.0);
                    for (int c = 0; c < 4; ++c) {
                        for (int r = 0; r < 4; ++r) {
                            if (!read_pod(local_mat[c][r])) {
                                return std::unexpected("Truncated MatrixTransform::Matrix");
                            }
                        }
                    }
                    if (!is_finite_dmat4(local_mat)) {
                        return std::unexpected("Non-finite MatrixTransform::Matrix");
                    }
                    if (auto e = read_end_bracket(); !e) {
                        return e;
                    }

                    const bool is_abs = (ref_frame != 0);
                    if (auto ar = apply_transform_to_range(batch_start, plod_start, local_mat, is_abs); !ar) {
                        return ar;
                    }
                    finish_object_parse(id, snapshot_subtree(batch_start, plod_start));
                    if (!is_abs) {
                        return apply_transform_to_range(batch_start, plod_start, parent_world, false);
                    }
                    return {};
                }

                if (*cls == "osg::LOD") {
                    if (auto b = read_begin_bracket(); !b) {
                        return b;
                    }
                    if (auto r = skip_object_fields(depth + 1); !r) {
                        return r;
                    }
                    auto node_tex = read_node_fields(depth + 1);
                    if (!node_tex) {
                        return std::unexpected(node_tex.error());
                    }
                    const int eff_tex = (*node_tex >= 0) ? *node_tex : inherited_tex_idx;
                    auto has_children = read_bool();
                    if (!has_children) {
                        return std::unexpected(has_children.error());
                    }
                    if (*has_children) {
                        std::uint32_t n = 0u;
                        if (!read_pod(n) || n > kMaxContainerEntries) {
                            return std::unexpected("Invalid LOD::Children count");
                        }
                        if (auto cb = read_begin_bracket(); !cb) {
                            return cb;
                        }
                        for (std::uint32_t i = 0u; i < n; ++i) {
                            if (auto r = read_scene_object(glm::dmat4{1.0}, eff_tex, depth + 1); !r) {
                                return r;
                            }
                        }
                        if (auto ce = read_end_bracket(); !ce) {
                            return ce;
                        }
                    }
                    auto lf = read_lod_fields();
                    if (!lf) {
                        return std::unexpected(lf.error());
                    }
                    if (auto e = read_end_bracket(); !e) {
                        return e;
                    }
                    finish_object_parse(id, snapshot_subtree(batch_start, plod_start));
                    return apply_transform_to_range(batch_start, plod_start, parent_world, false);
                }

                if (*cls == "osg::PagedLOD") {
                    if (auto b = read_begin_bracket(); !b) {
                        return b;
                    }
                    if (auto r = skip_object_fields(depth + 1); !r) {
                        return r;
                    }
                    auto node_tex = read_node_fields(depth + 1);
                    if (!node_tex) {
                        return std::unexpected(node_tex.error());
                    }
                    const int eff_tex = (*node_tex >= 0) ? *node_tex : inherited_tex_idx;
                    auto lf = read_lod_fields();
                    if (!lf) {
                        return std::unexpected(lf.error());
                    }

                    // DatabasePath (UserSerializer always writes check bool first).
                    std::string db_path;
                    auto db_check = read_bool();
                    if (!db_check) {
                        return std::unexpected(db_check.error());
                    }
                    if (*db_check) {
                        auto has_db_str = read_bool();
                        if (!has_db_str) {
                            return std::unexpected(has_db_str.error());
                        }
                        if (*has_db_str) {
                            auto s = read_string();
                            if (!s) {
                                return std::unexpected(s.error());
                            }
                            db_path = std::move(*s);
                        }
                    }

                    std::uint32_t num_unexpirable = 0u;
                    if (!read_pod(num_unexpirable)) {
                        return std::unexpected("Truncated PagedLOD::NumChildrenThatCannotBeExpired");
                    }
                    auto disable_paging = read_bool();
                    if (!disable_paging) {
                        return std::unexpected(disable_paging.error());
                    }

                    std::vector<std::string> file_names;
                    auto has_range_data = read_bool();
                    if (!has_range_data) {
                        return std::unexpected(has_range_data.error());
                    }
                    if (*has_range_data) {
                        std::uint32_t fn_count = 0u;
                        if (!read_pod(fn_count) || fn_count > kMaxContainerEntries) {
                            return std::unexpected("Invalid PagedLOD::RangeDataList filename count");
                        }
                        if (auto fb = read_begin_bracket(); !fb) {
                            return fb;
                        }
                        file_names.reserve(fn_count);
                        for (std::uint32_t i = 0u; i < fn_count; ++i) {
                            auto fn = read_string();
                            if (!fn) {
                                return std::unexpected(fn.error());
                            }
                            file_names.push_back(std::move(*fn));
                        }
                        if (auto fe = read_end_bracket(); !fe) {
                            return fe;
                        }

                        std::uint32_t pr_count = 0u;
                        if (!read_pod(pr_count) || pr_count > kMaxContainerEntries) {
                            return std::unexpected("Invalid PagedLOD::RangeDataList priority count");
                        }
                        if (auto pb = read_begin_bracket(); !pb) {
                            return pb;
                        }
                        if (pr_count > remaining() / (2u * sizeof(float))) {
                            return std::unexpected("Truncated PagedLOD priority list");
                        }
                        pos_ += static_cast<std::size_t>(pr_count) * (2u * sizeof(float));
                        if (auto pe = read_end_bracket(); !pe) {
                            return pe;
                        }
                    }

                    std::filesystem::path resolved_db_dir = base_dir_;
                    if (!db_path.empty()) {
                        auto safe_db = resolve_safe_relative_path(base_dir_, db_path, "DatabasePath");
                        if (!safe_db) {
                            return std::unexpected(safe_db.error());
                        }
                        resolved_db_dir = *safe_db;
                    }

                    OsgbPagedLodInfo info;
                    info.world_transform = glm::dmat4{1.0};
                    if (lf->has_sphere) {
                        info.world_center = lf->local_center;
                        info.world_radius = lf->local_radius;
                    }
                    info.range_mode = lf->range_mode;

                    const std::size_t pair_count = std::max(lf->ranges.size(), file_names.size());
                    for (std::size_t i = 0u; i < pair_count; ++i) {
                        const float rmin = (i < lf->ranges.size()) ? lf->ranges[i].first : 0.0f;
                        const float rmax = (i < lf->ranges.size())
                                               ? lf->ranges[i].second
                                               : std::numeric_limits<float>::max();
                        const std::string_view fn = (i < file_names.size()) ? std::string_view(file_names[i]) : std::string_view{};
                        if (fn.empty()) {
                            if (i < lf->ranges.size()) {
                                info.has_inline_range = true;
                                info.inline_range_min = rmin;
                                info.inline_range_max = rmax;
                            }
                        } else {
                            auto child_path = resolve_safe_relative_path(resolved_db_dir, fn, "PagedLOD child");
                            if (!child_path) {
                                return std::unexpected(child_path.error());
                            }
                            info.external_children.push_back(OsgbExternalChild{
                                .file_path = std::move(*child_path),
                                .range_min = rmin,
                                .range_max = rmax,
                            });
                        }
                    }
                    tile_.paged_lods.push_back(std::move(info));
                    plod_is_absolute_.push_back(false);

                    auto has_children = read_bool();
                    if (!has_children) {
                        return std::unexpected(has_children.error());
                    }
                    if (*has_children) {
                        std::uint32_t n = 0u;
                        if (!read_pod(n) || n > kMaxContainerEntries) {
                            return std::unexpected("Invalid PagedLOD::Children count");
                        }
                        if (auto cb = read_begin_bracket(); !cb) {
                            return cb;
                        }
                        for (std::uint32_t i = 0u; i < n; ++i) {
                            if (auto r = read_scene_object(glm::dmat4{1.0}, eff_tex, depth + 1); !r) {
                                return r;
                            }
                        }
                        if (auto ce = read_end_bracket(); !ce) {
                            return ce;
                        }
                    }
                    if (auto e = read_end_bracket(); !e) {
                        return e;
                    }
                    finish_object_parse(id, snapshot_subtree(batch_start, plod_start));
                    return apply_transform_to_range(batch_start, plod_start, parent_world, false);
                }

                if (*cls == "osg::Geode") {
                    if (auto b = read_begin_bracket(); !b) {
                        return b;
                    }
                    if (auto r = skip_object_fields(depth + 1); !r) {
                        return r;
                    }
                    auto node_tex = read_node_fields(depth + 1);
                    if (!node_tex) {
                        return std::unexpected(node_tex.error());
                    }
                    const int eff_tex = (*node_tex >= 0) ? *node_tex : inherited_tex_idx;
                    auto has_drawables = read_bool();
                    if (!has_drawables) {
                        return std::unexpected(has_drawables.error());
                    }
                    if (*has_drawables) {
                        std::uint32_t n = 0u;
                        if (!read_pod(n) || n > kMaxContainerEntries) {
                            return std::unexpected("Invalid Geode::Drawables count");
                        }
                        if (auto db = read_begin_bracket(); !db) {
                            return db;
                        }
                        for (std::uint32_t i = 0u; i < n; ++i) {
                            if (auto r = read_scene_object(glm::dmat4{1.0}, eff_tex, depth + 1); !r) {
                                return r;
                            }
                        }
                        if (auto de = read_end_bracket(); !de) {
                            return de;
                        }
                    }
                    if (auto e = read_end_bracket(); !e) {
                        return e;
                    }
                    finish_object_parse(id, snapshot_subtree(batch_start, plod_start));
                    return apply_transform_to_range(batch_start, plod_start, parent_world, false);
                }

                if (use_brackets_) {
                    if (auto b = read_begin_bracket(); !b) {
                        return b;
                    }
                    if (auto e = advance_to_end_bracket(); !e) {
                        return e;
                    }
                    finish_object_parse(id, CachedNodeSubtree{});
                    return {};
                }
                return std::unexpected(std::format("Unsupported OSGB scene object class '{}'", *cls));
            }

            const std::vector<std::uint8_t>& data_;
            std::size_t pos_ = 0u;
            std::uint32_t version_ = 0u;
            bool use_brackets_ = false;
            std::uint32_t attributes_ = 0u;
            std::filesystem::path base_dir_;
            std::vector<BracketFrame> brackets_;
            OsgbParsedTile tile_;
            // Unified OSG _identifierMap namespace for all osg::Object subclasses
            // (Image, Texture, StateSet, Geometry, scene nodes, skipped objects, and v >= 112 Arrays).
            std::unordered_map<std::uint32_t, CachedObject> object_cache_;
            // Pre-v112 legacy Array IDs occupy a separate table (matching OSG v80-v111 and osgb_writer.cpp).
            std::unordered_map<std::uint32_t, ParsedArray> array_cache_;
            std::uint64_t total_tile_indices_ = 0u;
            std::vector<std::uint32_t> batch_geometry_ids_;
            std::vector<bool> batch_is_absolute_;
            std::vector<bool> plod_is_absolute_;
        };

        [[nodiscard]] std::string decode_xml_entities(const std::string_view input) {
            std::string out;
            out.reserve(input.size());
            for (std::size_t i = 0u; i < input.size(); ++i) {
                if (input[i] != '&') {
                    out.push_back(input[i]);
                    continue;
                }
                const std::size_t semi = input.find(';', i + 1u);
                if (semi == std::string_view::npos) {
                    out.push_back(input[i]);
                    continue;
                }
                const std::string_view ent = input.substr(i + 1u, semi - (i + 1u));
                if (ent == "amp") {
                    out.push_back('&');
                } else if (ent == "lt") {
                    out.push_back('<');
                } else if (ent == "gt") {
                    out.push_back('>');
                } else if (ent == "quot") {
                    out.push_back('"');
                } else if (ent == "apos") {
                    out.push_back('\'');
                } else {
                    out.append(input.substr(i, semi - i + 1u));
                }
                i = semi;
            }
            return out;
        }

        [[nodiscard]] std::optional<std::string> extract_xml_tag_value(
            const std::string_view xml,
            const std::string_view tag) {
            const std::string open_prefix = std::format("<{}", tag);
            const std::string close_tag = std::format("</{}>", tag);
            std::size_t pos = 0u;
            while (pos < xml.size()) {
                const std::size_t start = xml.find(open_prefix, pos);
                if (start == std::string_view::npos) {
                    return std::nullopt;
                }
                const std::size_t after_name = start + open_prefix.size();
                if (after_name >= xml.size()) {
                    return std::nullopt;
                }
                const char next_ch = xml[after_name];
                if (next_ch != '>' && next_ch != ' ' && next_ch != '\t' && next_ch != '\r' && next_ch != '\n') {
                    pos = after_name;
                    continue;
                }
                const std::size_t gt = xml.find('>', after_name);
                if (gt == std::string_view::npos) {
                    return std::nullopt;
                }
                if (gt > after_name && xml[gt - 1u] == '/') {
                    return std::string{};
                }
                const std::size_t close_pos = xml.find(close_tag, gt + 1u);
                if (close_pos == std::string_view::npos) {
                    return std::nullopt;
                }
                const std::string_view inner = trim_ascii_ws(xml.substr(gt + 1u, close_pos - (gt + 1u)));
                return decode_xml_entities(inner);
            }
            return std::nullopt;
        }

        [[nodiscard]] std::expected<glm::dvec3, std::string> parse_srs_origin(const std::string_view text) {
            std::array<double, 3> vals{};
            std::size_t pos = 0u;
            for (std::size_t i = 0u; i < 3u; ++i) {
                const std::size_t comma = (i < 2u) ? text.find(',', pos) : std::string_view::npos;
                if (i < 2u && comma == std::string_view::npos) {
                    return std::unexpected(std::format("Invalid SRSOrigin '{}': expected 3 comma-separated numbers", text));
                }
                const std::string_view tok = trim_ascii_ws(
                    (i < 2u) ? text.substr(pos, comma - pos) : text.substr(pos));
                if (tok.empty()) {
                    return std::unexpected(std::format("Empty component in SRSOrigin '{}'", text));
                }
                const std::string tok_str(tok);
                char* end_ptr = nullptr;
                const double v = std::strtod(tok_str.c_str(), &end_ptr);
                if (end_ptr != tok_str.c_str() + tok_str.size() || !std::isfinite(v)) {
                    return std::unexpected(std::format("Invalid numeric component '{}' in SRSOrigin '{}'", tok, text));
                }
                vals[i] = v;
                pos = (i < 2u) ? (comma + 1u) : text.size();
            }
            return glm::dvec3(vals[0], vals[1], vals[2]);
        }

        [[nodiscard]] bool has_colmap_or_scene_bundle_markers(const std::filesystem::path& dir) noexcept {
            std::error_code ec;
            if (core::native_fs::is_regular_file(dir / "scene.dat", ec) && !ec) {
                return true;
            }
            ec.clear();
            for (const char* sub : {"sparse", "colmap", "images"}) {
                ec.clear();
                if (core::native_fs::is_directory(dir / sub, ec) && !ec) {
                    return true;
                }
            }
            ec.clear();
            for (auto it = core::native_fs::directory_iterator(dir, ec);
                 !ec && it != std::filesystem::directory_iterator{};
                 it.increment(ec)) {
                std::error_code entry_ec;
                if (!it->is_regular_file(entry_ec) || entry_ec) {
                    continue;
                }
                const std::string name = core::path_to_utf8(it->path().filename());
                if (istarts_with_ascii(name, "transforms") && iends_with_ascii(name, ".json")) {
                    return true;
                }
            }
            return false;
        }

        [[nodiscard]] std::optional<std::filesystem::path> find_named_file_ci(
            const std::filesystem::path& dir,
            const std::string_view target_name) noexcept {
            std::error_code ec;
            for (auto it = core::native_fs::directory_iterator(dir, ec);
                 !ec && it != std::filesystem::directory_iterator{};
                 it.increment(ec)) {
                std::error_code entry_ec;
                if (!it->is_regular_file(entry_ec) || entry_ec) {
                    continue;
                }
                const std::string name = core::path_to_utf8(it->path().filename());
                if (iequals_ascii(name, target_name)) {
                    return core::native_fs::entry_path(dir, it->path());
                }
            }
            return std::nullopt;
        }

        [[nodiscard]] std::optional<std::filesystem::path> find_named_dir_ci(
            const std::filesystem::path& dir,
            const std::string_view target_name) noexcept {
            std::error_code ec;
            for (auto it = core::native_fs::directory_iterator(dir, ec);
                 !ec && it != std::filesystem::directory_iterator{};
                 it.increment(ec)) {
                std::error_code entry_ec;
                if (!it->is_directory(entry_ec) || entry_ec) {
                    continue;
                }
                const std::string name = core::path_to_utf8(it->path().filename());
                if (iequals_ascii(name, target_name)) {
                    return core::native_fs::entry_path(dir, it->path());
                }
            }
            return std::nullopt;
        }

        [[nodiscard]] std::vector<std::filesystem::path> discover_data_osgb_roots(
            const std::filesystem::path& root_dir) {
            std::vector<std::filesystem::path> out;
            const auto data_dir = find_named_dir_ci(root_dir, "Data");
            if (!data_dir) {
                return out;
            }
            std::vector<std::filesystem::path> subdirs;
            std::error_code ec;
            for (auto it = core::native_fs::directory_iterator(*data_dir, ec);
                 !ec && it != std::filesystem::directory_iterator{};
                 it.increment(ec)) {
                std::error_code entry_ec;
                if (it->is_directory(entry_ec) && !entry_ec) {
                    subdirs.push_back(core::native_fs::entry_path(*data_dir, it->path()));
                }
            }
            std::sort(subdirs.begin(), subdirs.end(), [](const auto& a, const auto& b) {
                return core::path_to_utf8(a) < core::path_to_utf8(b);
            });

            for (const auto& sub : subdirs) {
                const std::string sub_name = core::path_to_utf8(sub.filename());
                if (const auto exact = find_named_file_ci(sub, sub_name + ".osgb")) {
                    out.push_back(*exact);
                    continue;
                }
                std::vector<std::filesystem::path> files;
                ec.clear();
                for (auto it = core::native_fs::directory_iterator(sub, ec);
                     !ec && it != std::filesystem::directory_iterator{};
                     it.increment(ec)) {
                    std::error_code entry_ec;
                    if (!it->is_regular_file(entry_ec) || entry_ec) {
                        continue;
                    }
                    const std::string fname = core::path_to_utf8(it->path().filename());
                    if (iends_with_ascii(fname, ".osgb")) {
                        files.push_back(core::native_fs::entry_path(sub, it->path()));
                    }
                }
                std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) {
                    return core::path_to_utf8(a) < core::path_to_utf8(b);
                });
                out.insert(out.end(), files.begin(), files.end());
            }
            return out;
        }

        [[nodiscard]] std::vector<std::filesystem::path> discover_direct_osgb_files(
            const std::filesystem::path& dir) {
            std::vector<std::filesystem::path> out;
            std::error_code ec;
            for (auto it = core::native_fs::directory_iterator(dir, ec);
                 !ec && it != std::filesystem::directory_iterator{};
                 it.increment(ec)) {
                std::error_code entry_ec;
                if (!it->is_regular_file(entry_ec) || entry_ec) {
                    continue;
                }
                const std::string fname = core::path_to_utf8(it->path().filename());
                if (iends_with_ascii(fname, ".osgb")) {
                    out.push_back(core::native_fs::entry_path(dir, it->path()));
                }
            }
            std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
                return core::path_to_utf8(a) < core::path_to_utf8(b);
            });
            return out;
        }

        void populate_roots_from_manifest_tile(
            const OsgbParsedTile& tile,
            const std::filesystem::path& fallback_file,
            std::vector<OsgbRootEntry>& out_roots) {
            bool added_external = false;
            if (tile.batches.empty()) {
                for (const auto& plod : tile.paged_lods) {
                    for (const auto& child : plod.external_children) {
                        out_roots.push_back(OsgbRootEntry{
                            .file_path = child.file_path,
                            .world_center = plod.world_center,
                            .world_radius = plod.world_radius,
                            .has_sphere = (plod.world_radius > 0.0),
                            .range_mode = plod.range_mode,
                            .range_min = child.range_min,
                            .range_max = child.range_max,
                        });
                        added_external = true;
                    }
                }
            }
            if (!added_external) {
                OsgbRootEntry entry;
                entry.file_path = fallback_file;
                if (tile.has_bounds) {
                    entry.world_center = 0.5 * (tile.world_aabb_min + tile.world_aabb_max);
                    entry.world_radius = 0.5 * glm::length(tile.world_aabb_max - tile.world_aabb_min);
                    entry.has_sphere = entry.world_radius > 0.0;
                }
                out_roots.push_back(std::move(entry));
            }
        }

    } // namespace

    bool is_osgb_directory(const std::filesystem::path& dir) {
        if (dir.empty()) {
            return false;
        }
        std::error_code ec;
        if (!core::native_fs::is_directory(dir, ec) || ec) {
            return false;
        }
        if (has_colmap_or_scene_bundle_markers(dir)) {
            return false;
        }
        if (find_named_file_ci(dir, "Model.osgb").has_value()) {
            return true;
        }
        if (!discover_data_osgb_roots(dir).empty()) {
            return true;
        }
        return !discover_direct_osgb_files(dir).empty();
    }

    std::expected<OsgbMetadataXml, std::string> parse_osgb_metadata_xml(
        const std::filesystem::path& xml_path) {
        auto bytes_res = read_file_bytes_checked(xml_path, kMaxMetadataBytes, "metadata.xml");
        if (!bytes_res) {
            return std::unexpected(bytes_res.error());
        }
        const std::string_view xml(
            reinterpret_cast<const char*>(bytes_res->data()), bytes_res->size());
        if (xml.find("<ModelMetadata") == std::string_view::npos &&
            xml.find("<SRS") == std::string_view::npos) {
            return std::unexpected(std::format(
                "Invalid OSGB metadata.xml '{}': missing <ModelMetadata> or <SRS>",
                core::path_to_utf8(xml_path)));
        }

        OsgbMetadataXml meta;
        if (auto srs = extract_xml_tag_value(xml, "SRS")) {
            meta.srs = std::move(*srs);
        }
        if (auto origin_text = extract_xml_tag_value(xml, "SRSOrigin")) {
            if (!origin_text->empty()) {
                auto origin = parse_srs_origin(*origin_text);
                if (!origin) {
                    return std::unexpected(std::format(
                        "Failed parsing metadata.xml '{}': {}",
                        core::path_to_utf8(xml_path), origin.error()));
                }
                meta.srs_origin = *origin;
            }
        }
        return meta;
    }

    std::expected<OsgbRootManifest, std::string> open_osgb_root(
        const std::filesystem::path& path) {
        if (path.empty()) {
            return std::unexpected("OSGB input path is empty");
        }
        std::error_code ec;
        if (!core::native_fs::exists(path, ec) || ec) {
            return std::unexpected(std::format(
                "OSGB path '{}' does not exist", core::path_to_utf8(path)));
        }

        OsgbRootManifest manifest;
        manifest.source_path = path;

        if (core::native_fs::is_directory(path, ec) && !ec) {
            if (has_colmap_or_scene_bundle_markers(path)) {
                return std::unexpected(std::format(
                    "Directory '{}' is a SceneBundle/COLMAP dataset, not an OSGB directory",
                    core::path_to_utf8(path)));
            }
            manifest.root_dir = path;
            if (const auto meta_path = find_named_file_ci(path, "metadata.xml")) {
                auto meta = parse_osgb_metadata_xml(*meta_path);
                if (!meta) {
                    return std::unexpected(meta.error());
                }
                manifest.metadata = std::move(*meta);
            }

            if (const auto model_path = find_named_file_ci(path, "Model.osgb")) {
                auto parsed = read_osgb_tile(*model_path);
                if (!parsed) {
                    return std::unexpected(parsed.error());
                }
                populate_roots_from_manifest_tile(*parsed, *model_path, manifest.roots);
            } else if (auto data_roots = discover_data_osgb_roots(path); !data_roots.empty()) {
                for (auto& p : data_roots) {
                    manifest.roots.push_back(OsgbRootEntry{.file_path = std::move(p)});
                }
            } else if (auto direct = discover_direct_osgb_files(path); !direct.empty()) {
                for (auto& p : direct) {
                    manifest.roots.push_back(OsgbRootEntry{.file_path = std::move(p)});
                }
            } else {
                return std::unexpected(std::format(
                    "No Model.osgb or *.osgb tiles found in '{}'", core::path_to_utf8(path)));
            }
            return manifest;
        }

        ec.clear();
        if (!core::native_fs::is_regular_file(path, ec) || ec) {
            return std::unexpected(std::format(
                "OSGB path '{}' is neither a regular file nor a directory",
                core::path_to_utf8(path)));
        }
        const std::string ext = core::path_to_utf8(path.extension());
        if (!iequals_ascii(ext, ".osgb")) {
            return std::unexpected(std::format(
                "Expected a .osgb file or OSGB directory, got '{}'", core::path_to_utf8(path)));
        }

        manifest.root_dir = path.parent_path();
        if (const auto meta_path = find_named_file_ci(manifest.root_dir, "metadata.xml")) {
            auto meta = parse_osgb_metadata_xml(*meta_path);
            if (!meta) {
                return std::unexpected(meta.error());
            }
            manifest.metadata = std::move(*meta);
        }

        auto parsed = read_osgb_tile(path);
        if (!parsed) {
            return std::unexpected(parsed.error());
        }
        populate_roots_from_manifest_tile(*parsed, path, manifest.roots);
        return manifest;
    }

    std::expected<OsgbParsedTile, std::string> read_osgb_tile(
        const std::filesystem::path& osgb_path) {
        static_assert(std::endian::native == std::endian::little,
                      "read_osgb_tile assumes little-endian host");

        if (osgb_path.empty()) {
            return std::unexpected("OSGB tile path is empty");
        }
        auto raw_res = read_file_bytes_checked(osgb_path, kMaxDecompressedBytes, "OSGB tile");
        if (!raw_res) {
            return std::unexpected(raw_res.error());
        }
        const std::vector<std::uint8_t>& raw = *raw_res;
        if (raw.size() < 24u) {
            return std::unexpected(std::format(
                "OSGB file '{}' is too small ({} bytes)", core::path_to_utf8(osgb_path), raw.size()));
        }

        std::size_t off = 0u;
        auto rd_u32 = [&]() -> std::uint32_t {
            std::uint32_t v = 0u;
            std::memcpy(&v, raw.data() + off, sizeof(v));
            off += sizeof(v);
            return v;
        };

        const std::uint32_t magic_low = rd_u32();
        const std::uint32_t magic_high = rd_u32();
        if (magic_low != kOsgHeaderLow || magic_high != kOsgHeaderHigh) {
            return std::unexpected(std::format(
                "Invalid OSGB magic header in '{}'", core::path_to_utf8(osgb_path)));
        }

        const std::uint32_t write_type = rd_u32();
        if (write_type != kOsgWriteScene && write_type != kOsgWriteObject) {
            return std::unexpected(std::format(
                "Unsupported OSGB write_type {} in '{}'", write_type, core::path_to_utf8(osgb_path)));
        }

        const std::uint32_t version = rd_u32();
        if (version < kMinOsgVersion || version > kMaxOsgVersion) {
            return std::unexpected(std::format(
                "Unsupported OSGB binary version {} in '{}' (supported range: {}..{})",
                version, core::path_to_utf8(osgb_path), kMinOsgVersion, kMaxOsgVersion));
        }

        const std::uint32_t attributes = rd_u32();
        if ((attributes & kAttrUseSchema) != 0u) {
            return std::unexpected(std::format(
                "Unsupported OSGB schema attribute (0x02) in '{}'", core::path_to_utf8(osgb_path)));
        }

        std::int32_t comp_len = 0;
        std::memcpy(&comp_len, raw.data() + off, sizeof(comp_len));
        off += sizeof(comp_len);
        if (comp_len < 0 || comp_len > 64 || static_cast<std::size_t>(comp_len) > raw.size() - off) {
            return std::unexpected(std::format(
                "Invalid OSGB compressor string length {} in '{}'",
                comp_len, core::path_to_utf8(osgb_path)));
        }
        const std::string compressor(
            reinterpret_cast<const char*>(raw.data() + off), static_cast<std::size_t>(comp_len));
        off += static_cast<std::size_t>(comp_len);

        std::vector<std::uint8_t> payload;
        if (compressor.empty() || compressor == "0") {
            const std::size_t payload_size = raw.size() - off;
            if (payload_size > kMaxDecompressedBytes) {
                return std::unexpected(std::format(
                    "Uncompressed OSGB payload exceeds 512 MiB in '{}'", core::path_to_utf8(osgb_path)));
            }
            payload.assign(raw.begin() + static_cast<std::ptrdiff_t>(off), raw.end());
        } else if (compressor == "zlib") {
            auto decomp = decompress_zlib_or_gzip(
                raw.data() + off, raw.size() - off, kMaxDecompressedBytes);
            if (!decomp) {
                return std::unexpected(std::format(
                    "Failed decompressing OSGB '{}': {}", core::path_to_utf8(osgb_path), decomp.error()));
            }
            payload = std::move(*decomp);
        } else {
            return std::unexpected(std::format(
                "Unsupported OSGB compressor '{}' in '{}'", compressor, core::path_to_utf8(osgb_path)));
        }

        OsgBinaryReader reader(payload, version, attributes, osgb_path.parent_path());
        auto parsed = reader.parse();
        if (!parsed) {
            return std::unexpected(std::format(
                "Failed parsing OSGB '{}': {}", core::path_to_utf8(osgb_path), parsed.error()));
        }
        return parsed;
    }

} // namespace geosun::splat::mesh
