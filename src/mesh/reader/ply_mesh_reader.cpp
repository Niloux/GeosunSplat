/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/reader/ply_mesh_reader.hpp"

#include "core/path_utils.hpp"
#include "mesh/geometry/mesh_cleanup.hpp"

#include "tinyply.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace geosun::splat::mesh {

    namespace {

        constexpr std::size_t kMaxPlyHeaderBytes = 65536u;
        constexpr std::size_t kStreamBufferBytes = 262144u;
        constexpr std::size_t kMaxReserveHint = 1048576u;

        enum class PlyFormat : std::uint8_t {
            Unknown,
            Ascii,
            BinaryLittleEndian,
            BinaryBigEndian,
        };

        [[nodiscard]] std::string_view trim_right_hdr(std::string_view sv) noexcept {
            while (!sv.empty() && (sv.back() == '\r' || sv.back() == ' ' || sv.back() == '\t')) {
                sv.remove_suffix(1u);
            }
            return sv;
        }

        [[nodiscard]] bool is_ascii_space(const char c) noexcept {
            return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
        }

        [[nodiscard]] char ascii_lower(const char c) noexcept {
            if (c >= 'A' && c <= 'Z') {
                return static_cast<char>(c - 'A' + 'a');
            }
            return c;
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

        [[nodiscard]] bool parse_uint64_strict(const std::string_view sv, std::uint64_t& out) noexcept {
            if (sv.empty()) {
                return false;
            }
            const char* begin = sv.data();
            const char* end = begin + sv.size();
            auto [ptr, ec] = std::from_chars(begin, end, out);
            return ec == std::errc{} && ptr == end;
        }

        [[nodiscard]] bool parse_int64_strict(const std::string_view sv, std::int64_t& out) noexcept {
            if (sv.empty()) {
                return false;
            }
            const char* begin = sv.data();
            const char* end = begin + sv.size();
            auto [ptr, ec] = std::from_chars(begin, end, out);
            return ec == std::errc{} && ptr == end;
        }

        [[nodiscard]] bool parse_double_token(std::string_view sv, double& out) noexcept {
            if (sv.empty()) {
                return false;
            }
            double sign = 1.0;
            std::string_view mag = sv;
            if (mag.front() == '+') {
                mag.remove_prefix(1u);
            } else if (mag.front() == '-') {
                sign = -1.0;
                mag.remove_prefix(1u);
            }
            if (iequals_ascii(mag, "nan")) {
                out = std::numeric_limits<double>::quiet_NaN();
                return true;
            }
            if (iequals_ascii(mag, "inf") || iequals_ascii(mag, "infinity")) {
                out = sign * std::numeric_limits<double>::infinity();
                return true;
            }
            if (!sv.empty() && sv.front() == '+') {
                sv.remove_prefix(1u);
            }
            if (sv.empty()) {
                return false;
            }
            const char* begin = sv.data();
            const char* end = begin + sv.size();
            auto [ptr, ec] = std::from_chars(begin, end, out);
            return ec == std::errc{} && ptr == end;
        }

        [[nodiscard]] bool is_integer_type(const tinyply::Type t) noexcept {
            switch (t) {
            case tinyply::Type::INT8:
            case tinyply::Type::UINT8:
            case tinyply::Type::INT16:
            case tinyply::Type::UINT16:
            case tinyply::Type::INT32:
            case tinyply::Type::UINT32:
                return true;
            default:
                return false;
            }
        }

        [[nodiscard]] bool is_float_type(const tinyply::Type t) noexcept {
            return t == tinyply::Type::FLOAT32 || t == tinyply::Type::FLOAT64;
        }

        [[nodiscard]] std::size_t type_stride(const tinyply::Type t) noexcept {
            switch (t) {
            case tinyply::Type::INT8:
            case tinyply::Type::UINT8:
                return 1u;
            case tinyply::Type::INT16:
            case tinyply::Type::UINT16:
                return 2u;
            case tinyply::Type::INT32:
            case tinyply::Type::UINT32:
            case tinyply::Type::FLOAT32:
                return 4u;
            case tinyply::Type::FLOAT64:
                return 8u;
            default:
                return 0u;
            }
        }

        [[nodiscard]] std::uint16_t swap_if_needed(const std::uint16_t v, const bool need_swap) noexcept {
            return need_swap ? std::byteswap(v) : v;
        }

        [[nodiscard]] std::uint32_t swap_if_needed(const std::uint32_t v, const bool need_swap) noexcept {
            return need_swap ? std::byteswap(v) : v;
        }

        [[nodiscard]] std::uint64_t swap_if_needed(const std::uint64_t v, const bool need_swap) noexcept {
            return need_swap ? std::byteswap(v) : v;
        }

        [[nodiscard]] double decode_scalar_binary(
            const std::uint8_t* ptr,
            const tinyply::Type t,
            const bool need_swap) noexcept {
            switch (t) {
            case tinyply::Type::INT8: {
                std::int8_t v = 0;
                std::memcpy(&v, ptr, 1u);
                return static_cast<double>(v);
            }
            case tinyply::Type::UINT8: {
                std::uint8_t v = 0;
                std::memcpy(&v, ptr, 1u);
                return static_cast<double>(v);
            }
            case tinyply::Type::INT16: {
                std::uint16_t raw = 0;
                std::memcpy(&raw, ptr, 2u);
                raw = swap_if_needed(raw, need_swap);
                return static_cast<double>(std::bit_cast<std::int16_t>(raw));
            }
            case tinyply::Type::UINT16: {
                std::uint16_t raw = 0;
                std::memcpy(&raw, ptr, 2u);
                return static_cast<double>(swap_if_needed(raw, need_swap));
            }
            case tinyply::Type::INT32: {
                std::uint32_t raw = 0;
                std::memcpy(&raw, ptr, 4u);
                raw = swap_if_needed(raw, need_swap);
                return static_cast<double>(std::bit_cast<std::int32_t>(raw));
            }
            case tinyply::Type::UINT32: {
                std::uint32_t raw = 0;
                std::memcpy(&raw, ptr, 4u);
                return static_cast<double>(swap_if_needed(raw, need_swap));
            }
            case tinyply::Type::FLOAT32: {
                std::uint32_t raw = 0;
                std::memcpy(&raw, ptr, 4u);
                raw = swap_if_needed(raw, need_swap);
                return static_cast<double>(std::bit_cast<float>(raw));
            }
            case tinyply::Type::FLOAT64: {
                std::uint64_t raw = 0;
                std::memcpy(&raw, ptr, 8u);
                raw = swap_if_needed(raw, need_swap);
                return std::bit_cast<double>(raw);
            }
            default:
                return 0.0;
            }
        }

        [[nodiscard]] std::int64_t decode_index_binary(
            const std::uint8_t* ptr,
            const tinyply::Type t,
            const bool need_swap) noexcept {
            switch (t) {
            case tinyply::Type::INT8: {
                std::int8_t v = 0;
                std::memcpy(&v, ptr, 1u);
                return static_cast<std::int64_t>(v);
            }
            case tinyply::Type::UINT8: {
                std::uint8_t v = 0;
                std::memcpy(&v, ptr, 1u);
                return static_cast<std::int64_t>(v);
            }
            case tinyply::Type::INT16: {
                std::uint16_t raw = 0;
                std::memcpy(&raw, ptr, 2u);
                raw = swap_if_needed(raw, need_swap);
                return static_cast<std::int64_t>(std::bit_cast<std::int16_t>(raw));
            }
            case tinyply::Type::UINT16: {
                std::uint16_t raw = 0;
                std::memcpy(&raw, ptr, 2u);
                return static_cast<std::int64_t>(swap_if_needed(raw, need_swap));
            }
            case tinyply::Type::INT32: {
                std::uint32_t raw = 0;
                std::memcpy(&raw, ptr, 4u);
                raw = swap_if_needed(raw, need_swap);
                return static_cast<std::int64_t>(std::bit_cast<std::int32_t>(raw));
            }
            case tinyply::Type::UINT32: {
                std::uint32_t raw = 0;
                std::memcpy(&raw, ptr, 4u);
                return static_cast<std::int64_t>(swap_if_needed(raw, need_swap));
            }
            default:
                return -1;
            }
        }

        class BufferedBinaryReader {
        public:
            explicit BufferedBinaryReader(std::ifstream& stream)
                : stream_(stream), buf_(kStreamBufferBytes) {}

            [[nodiscard]] bool read(void* dst, std::size_t bytes) {
                auto* out = static_cast<std::uint8_t*>(dst);
                while (bytes > 0u) {
                    const std::size_t avail = len_ - pos_;
                    if (avail == 0u) {
                        if (!refill()) {
                            return false;
                        }
                        continue;
                    }
                    const std::size_t take = std::min(bytes, avail);
                    std::memcpy(out, buf_.data() + pos_, take);
                    pos_ += take;
                    out += take;
                    bytes -= take;
                }
                return true;
            }

            [[nodiscard]] bool skip(std::size_t bytes) {
                while (bytes > 0u) {
                    const std::size_t avail = len_ - pos_;
                    if (avail == 0u) {
                        if (!refill()) {
                            return false;
                        }
                        continue;
                    }
                    const std::size_t take = std::min(bytes, avail);
                    pos_ += take;
                    bytes -= take;
                }
                return true;
            }

        private:
            [[nodiscard]] bool refill() {
                pos_ = 0u;
                len_ = 0u;
                if (!stream_) {
                    return false;
                }
                stream_.read(reinterpret_cast<char*>(buf_.data()), static_cast<std::streamsize>(buf_.size()));
                const std::streamsize got = stream_.gcount();
                if (got <= 0) {
                    return false;
                }
                len_ = static_cast<std::size_t>(got);
                if (stream_.bad()) {
                    return false;
                }
                return true;
            }

            std::ifstream& stream_;
            std::vector<std::uint8_t> buf_;
            std::size_t pos_ = 0u;
            std::size_t len_ = 0u;
        };

        class BufferedAsciiReader {
        public:
            explicit BufferedAsciiReader(std::ifstream& stream)
                : stream_(stream), buf_(kStreamBufferBytes) {}

            [[nodiscard]] bool next_token(std::string& out) {
                out.clear();
                for (;;) {
                    while (pos_ < len_ && is_ascii_space(buf_[pos_])) {
                        ++pos_;
                    }
                    if (pos_ < len_) {
                        break;
                    }
                    if (!refill()) {
                        return false;
                    }
                }
                for (;;) {
                    const std::size_t start = pos_;
                    while (pos_ < len_ && !is_ascii_space(buf_[pos_])) {
                        ++pos_;
                    }
                    out.append(buf_.data() + start, pos_ - start);
                    if (pos_ < len_) {
                        return true;
                    }
                    if (!refill()) {
                        return !out.empty();
                    }
                }
            }

            [[nodiscard]] bool skip_token() {
                bool saw_char = false;
                for (;;) {
                    while (pos_ < len_ && is_ascii_space(buf_[pos_])) {
                        ++pos_;
                    }
                    if (pos_ < len_) {
                        break;
                    }
                    if (!refill()) {
                        return false;
                    }
                }
                for (;;) {
                    while (pos_ < len_ && !is_ascii_space(buf_[pos_])) {
                        saw_char = true;
                        ++pos_;
                    }
                    if (pos_ < len_) {
                        return saw_char;
                    }
                    if (!refill()) {
                        return saw_char;
                    }
                }
            }

            [[nodiscard]] bool read_scalar(const tinyply::Type t, double& out) {
                if (!next_token(token_)) {
                    return false;
                }
                if (is_float_type(t)) {
                    return parse_double_token(token_, out);
                }
                std::int64_t iv = 0;
                if (!parse_int64_strict(token_, iv)) {
                    return false;
                }
                out = static_cast<double>(iv);
                return true;
            }

            [[nodiscard]] bool read_index(std::int64_t& out) {
                if (!next_token(token_)) {
                    return false;
                }
                return parse_int64_strict(token_, out);
            }

        private:
            [[nodiscard]] bool refill() {
                pos_ = 0u;
                len_ = 0u;
                if (!stream_) {
                    return false;
                }
                stream_.read(buf_.data(), static_cast<std::streamsize>(buf_.size()));
                const std::streamsize got = stream_.gcount();
                if (got <= 0) {
                    return false;
                }
                len_ = static_cast<std::size_t>(got);
                return !stream_.bad();
            }

            std::ifstream& stream_;
            std::vector<char> buf_;
            std::size_t pos_ = 0u;
            std::size_t len_ = 0u;
            std::string token_;
        };

        [[nodiscard]] std::expected<void, std::string> read_bounded_header(
            std::ifstream& in,
            const std::filesystem::path& ply_path,
            std::string& out_header,
            std::streamoff& out_payload_offset) {
            std::string buf(kMaxPlyHeaderBytes, '\0');
            in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
            if (in.bad()) {
                return std::unexpected(std::format(
                    "Failed reading PLY header of '{}'", core::path_to_utf8(ply_path)));
            }
            const std::size_t bytes_read = static_cast<std::size_t>(in.gcount());
            buf.resize(bytes_read);
            if (bytes_read == 0u) {
                return std::unexpected(std::format(
                    "PLY file '{}' is empty", core::path_to_utf8(ply_path)));
            }

            std::size_t line_start = 0u;
            bool is_first_line = true;
            while (line_start < bytes_read) {
                const std::size_t nl = buf.find('\n', line_start);
                const std::size_t line_end = (nl == std::string::npos) ? bytes_read : nl;
                const std::size_t next_start = (nl == std::string::npos) ? bytes_read : (nl + 1u);
                const std::string_view line = trim_right_hdr(
                    std::string_view(buf).substr(line_start, line_end - line_start));

                if (is_first_line) {
                    if (line != "ply") {
                        return std::unexpected(std::format(
                            "File '{}' is not a PLY file (expected leading 'ply' magic line)",
                            core::path_to_utf8(ply_path)));
                    }
                    is_first_line = false;
                } else if (line == "end_header") {
                    out_header.assign(buf, 0u, next_start);
                    out_payload_offset = static_cast<std::streamoff>(next_start);
                    return {};
                }

                if (nl == std::string::npos) {
                    break;
                }
                line_start = next_start;
            }

            return std::unexpected(std::format(
                "PLY header of '{}' exceeds {} bytes or is missing 'end_header'",
                core::path_to_utf8(ply_path), kMaxPlyHeaderBytes));
        }

        [[nodiscard]] std::expected<PlyFormat, std::string> parse_header_format(
            const std::string& header,
            const std::filesystem::path& ply_path) {
            std::istringstream ss(header);
            std::string line;
            PlyFormat fmt = PlyFormat::Unknown;
            while (std::getline(ss, line)) {
                std::istringstream ls(line);
                std::string token;
                ls >> token;
                if (token == "format") {
                    std::string fmt_name;
                    ls >> fmt_name;
                    if (fmt_name == "ascii") {
                        fmt = PlyFormat::Ascii;
                    } else if (fmt_name == "binary_little_endian") {
                        fmt = PlyFormat::BinaryLittleEndian;
                    } else if (fmt_name == "binary_big_endian") {
                        fmt = PlyFormat::BinaryBigEndian;
                    } else {
                        return std::unexpected(std::format(
                            "Unsupported PLY format '{}' in '{}'",
                            fmt_name, core::path_to_utf8(ply_path)));
                    }
                    break;
                }
                if (token == "end_header") {
                    break;
                }
            }
            if (fmt == PlyFormat::Unknown) {
                return std::unexpected(std::format(
                    "PLY header of '{}' is missing a valid 'format' line",
                    core::path_to_utf8(ply_path)));
            }
            return fmt;
        }

        struct VertexPropLayout {
            int x = -1;
            int y = -1;
            int z = -1;
            int nx = -1;
            int ny = -1;
            int nz = -1;
            int r = -1;
            int g = -1;
            int b = -1;
            int u = -1;
            int v = -1;
            bool has_normals = false;
            bool has_colors = false;
            bool has_uvs = false;
            bool has_float_colors = false;
        };

        [[nodiscard]] VertexPropLayout inspect_vertex_layout(const tinyply::PlyElement& elem) {
            VertexPropLayout layout;
            int s_idx = -1;
            int t_idx = -1;
            int tu_idx = -1;
            int tv_idx = -1;
            for (std::size_t i = 0; i < elem.properties.size(); ++i) {
                const auto& p = elem.properties[i];
                if (p.isList) {
                    continue;
                }
                const int idx = static_cast<int>(i);
                if (p.name == "x") {
                    layout.x = idx;
                } else if (p.name == "y") {
                    layout.y = idx;
                } else if (p.name == "z") {
                    layout.z = idx;
                } else if (p.name == "nx") {
                    layout.nx = idx;
                } else if (p.name == "ny") {
                    layout.ny = idx;
                } else if (p.name == "nz") {
                    layout.nz = idx;
                } else if (p.name == "red") {
                    layout.r = idx;
                } else if (p.name == "green") {
                    layout.g = idx;
                } else if (p.name == "blue") {
                    layout.b = idx;
                } else if (p.name == "u") {
                    layout.u = idx;
                } else if (p.name == "v") {
                    layout.v = idx;
                } else if (p.name == "s") {
                    s_idx = idx;
                } else if (p.name == "t") {
                    t_idx = idx;
                } else if (p.name == "texture_u") {
                    tu_idx = idx;
                } else if (p.name == "texture_v") {
                    tv_idx = idx;
                }
            }
            layout.has_normals = (layout.nx >= 0 && layout.ny >= 0 && layout.nz >= 0);
            layout.has_colors = (layout.r >= 0 && layout.g >= 0 && layout.b >= 0);
            if (layout.has_colors) {
                layout.has_float_colors =
                    is_float_type(elem.properties[static_cast<std::size_t>(layout.r)].propertyType) ||
                    is_float_type(elem.properties[static_cast<std::size_t>(layout.g)].propertyType) ||
                    is_float_type(elem.properties[static_cast<std::size_t>(layout.b)].propertyType);
            }
            if (layout.u >= 0 && layout.v >= 0) {
                layout.has_uvs = true;
            } else if (s_idx >= 0 && t_idx >= 0) {
                layout.u = s_idx;
                layout.v = t_idx;
                layout.has_uvs = true;
            } else if (tu_idx >= 0 && tv_idx >= 0) {
                layout.u = tu_idx;
                layout.v = tv_idx;
                layout.has_uvs = true;
            }
            return layout;
        }

        [[nodiscard]] std::uint8_t clamp_u8_rounded(const double value) noexcept {
            if (!std::isfinite(value)) {
                return 0u;
            }
            const double clamped = std::clamp(value, 0.0, 255.0);
            return static_cast<std::uint8_t>(std::llround(clamped));
        }

    } // namespace

    std::expected<bool, std::string> probe_ply_is_triangle_mesh(
        const std::filesystem::path& ply_path) {
        std::ifstream in;
        if (!core::open_file_for_read(ply_path, std::ios::binary, in) || !in) {
            return std::unexpected(std::format(
                "Failed to open PLY file '{}'", core::path_to_utf8(ply_path)));
        }

        std::string header;
        std::streamoff payload_offset = 0;
        if (auto hdr_res = read_bounded_header(in, ply_path, header, payload_offset); !hdr_res) {
            return std::unexpected(hdr_res.error());
        }

        std::istringstream ss(header);
        std::string line;
        bool in_face_element = false;
        std::uint64_t face_count = 0u;
        bool face_has_indices = false;

        // Skip verified leading `ply` line.
        std::getline(ss, line);
        while (std::getline(ss, line)) {
            std::istringstream ls(line);
            std::string kw;
            if (!(ls >> kw)) {
                continue;
            }
            if (kw == "end_header") {
                break;
            }
            if (kw == "element") {
                std::string elem_name;
                std::string count_str;
                if (!(ls >> elem_name >> count_str)) {
                    return std::unexpected(std::format(
                        "Malformed 'element' header line in PLY '{}'",
                        core::path_to_utf8(ply_path)));
                }
                if (elem_name == "face") {
                    std::uint64_t parsed_count = 0u;
                    if (!parse_uint64_strict(count_str, parsed_count)) {
                        return std::unexpected(std::format(
                            "Invalid face element count '{}' in PLY '{}'",
                            count_str, core::path_to_utf8(ply_path)));
                    }
                    in_face_element = true;
                    face_count = parsed_count;
                    face_has_indices = false;
                } else {
                    in_face_element = false;
                }
            } else if (kw == "property" && in_face_element) {
                std::string kind;
                if ((ls >> kind) && kind == "list") {
                    std::string count_type;
                    std::string elem_type;
                    std::string prop_name;
                    if ((ls >> count_type >> elem_type >> prop_name) &&
                        (prop_name == "vertex_indices" || prop_name == "vertex_index")) {
                        face_has_indices = true;
                    }
                }
            }
        }

        return (face_count > 0u) && face_has_indices;
    }

    std::expected<LoadedPlyMesh, std::string> load_ply_mesh(
        const std::filesystem::path& ply_path) {
        std::ifstream in;
        if (!core::open_file_for_read(ply_path, std::ios::binary, in) || !in) {
            return std::unexpected(std::format(
                "Failed to open input mesh PLY '{}'", core::path_to_utf8(ply_path)));
        }

        std::string header;
        std::streamoff payload_offset = 0;
        if (auto hdr_res = read_bounded_header(in, ply_path, header, payload_offset); !hdr_res) {
            return std::unexpected(hdr_res.error());
        }

        const auto fmt_res = parse_header_format(header, ply_path);
        if (!fmt_res) {
            return std::unexpected(fmt_res.error());
        }
        const PlyFormat format = *fmt_res;
        const bool is_binary = (format != PlyFormat::Ascii);
        const bool need_swap =
            (format == PlyFormat::BinaryBigEndian && std::endian::native == std::endian::little) ||
            (format == PlyFormat::BinaryLittleEndian && std::endian::native == std::endian::big);

        std::vector<tinyply::PlyElement> elements;
        try {
            tinyply::PlyFile file;
            std::istringstream hdr_stream(header);
            if (!file.parse_header(hdr_stream)) {
                return std::unexpected(std::format(
                    "Failed to parse PLY header of '{}'", core::path_to_utf8(ply_path)));
            }
            elements = file.get_elements();
        } catch (const std::exception& e) {
            return std::unexpected(std::format(
                "Failed to parse PLY header of '{}': {}",
                core::path_to_utf8(ply_path), e.what()));
        }

        // Validate every declared property type before reading payload.
        for (const auto& elem : elements) {
            for (const auto& prop : elem.properties) {
                if (prop.propertyType == tinyply::Type::INVALID ||
                    (prop.isList && !is_integer_type(prop.listType))) {
                    return std::unexpected(std::format(
                        "Invalid property type on '{}.{}' in PLY '{}'",
                        elem.name, prop.name, core::path_to_utf8(ply_path)));
                }
            }
        }

        // Seek precisely to payload start (clear EOF flag if header filled file < 64 KiB).
        in.clear();
        in.seekg(0, std::ios::end);
        const std::streamoff file_end = in.tellg();
        in.seekg(payload_offset, std::ios::beg);
        if (!in) {
            return std::unexpected(std::format(
                "Failed seeking to payload of PLY '{}'", core::path_to_utf8(ply_path)));
        }
        const std::uint64_t remaining_bytes =
            (file_end >= payload_offset) ? static_cast<std::uint64_t>(file_end - payload_offset) : 0u;

        BufferedBinaryReader bin_reader(in);
        BufferedAsciiReader ascii_reader(in);

        const auto read_list_count = [&](const tinyply::Type t, std::int64_t& out) -> bool {
            if (!is_binary) {
                return ascii_reader.read_index(out);
            }
            std::uint8_t raw[8] = {};
            const std::size_t stride = type_stride(t);
            if (stride == 0u || !bin_reader.read(raw, stride)) {
                return false;
            }
            out = decode_index_binary(raw, t, need_swap);
            return true;
        };

        const auto skip_property = [&](const tinyply::PlyProperty& prop) -> bool {
            if (!prop.isList) {
                if (!is_binary) {
                    return ascii_reader.skip_token();
                }
                return bin_reader.skip(type_stride(prop.propertyType));
            }
            std::int64_t count = 0;
            if (!read_list_count(prop.listType, count) || count < 0) {
                return false;
            }
            const auto ucount = static_cast<std::uint64_t>(count);
            if (!is_binary) {
                for (std::uint64_t j = 0; j < ucount; ++j) {
                    if (!ascii_reader.skip_token()) {
                        return false;
                    }
                }
                return true;
            }
            const std::size_t elem_stride = type_stride(prop.propertyType);
            if (elem_stride == 0u || ucount > (std::numeric_limits<std::size_t>::max() / elem_stride)) {
                return false;
            }
            return bin_reader.skip(static_cast<std::size_t>(ucount) * elem_stride);
        };

        LoadedPlyMesh result;
        bool saw_vertex_elem = false;
        bool saw_face_elem = false;
        bool saw_face_prop = false;
        bool faces_validated_against_nv = true;
        bool normals_need_synthesis = false;
        std::size_t nv = 0u;
        std::vector<glm::dvec3> raw_float_colors;
        std::array<bool, 3> is_color_channel_float = {false, false, false};
        double min_float_color = std::numeric_limits<double>::infinity();
        double max_float_color = -std::numeric_limits<double>::infinity();
        glm::dvec3 bmin(std::numeric_limits<double>::infinity());
        glm::dvec3 bmax(-std::numeric_limits<double>::infinity());
        std::vector<std::uint32_t> poly_indices;
        std::vector<double> scalar_row;

        for (const auto& elem : elements) {
            if (elem.name == "vertex") {
                if (saw_vertex_elem) {
                    return std::unexpected(std::format(
                        "PLY '{}' defines duplicate 'vertex' element",
                        core::path_to_utf8(ply_path)));
                }
                saw_vertex_elem = true;
                const VertexPropLayout layout = inspect_vertex_layout(elem);
                if (layout.x < 0 || layout.y < 0 || layout.z < 0) {
                    return std::unexpected(std::format(
                        "Input mesh PLY '{}' vertex element is missing x/y/z properties",
                        core::path_to_utf8(ply_path)));
                }
                if (elem.size == 0u) {
                    return std::unexpected(std::format(
                        "Input mesh PLY '{}' has zero vertices",
                        core::path_to_utf8(ply_path)));
                }
                if (elem.size > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
                    return std::unexpected("Input mesh PLY vertex count exceeds uint32 range");
                }

                // Compute fixed binary row stride when vertex has no list properties.
                bool vertex_has_list = false;
                std::size_t fixed_row_bytes = 0u;
                std::vector<std::size_t> prop_offsets(elem.properties.size(), 0u);
                for (std::size_t pi = 0; pi < elem.properties.size(); ++pi) {
                    prop_offsets[pi] = fixed_row_bytes;
                    if (elem.properties[pi].isList) {
                        vertex_has_list = true;
                    } else {
                        fixed_row_bytes += type_stride(elem.properties[pi].propertyType);
                    }
                }
                if (is_binary && !vertex_has_list && fixed_row_bytes > 0u) {
                    if (static_cast<std::uint64_t>(elem.size) > (remaining_bytes / fixed_row_bytes)) {
                        return std::unexpected(std::format(
                            "Input mesh PLY '{}' is truncated in vertex payload",
                            core::path_to_utf8(ply_path)));
                    }
                }

                nv = elem.size;
                const std::size_t reserve_n = std::min(nv, kMaxReserveHint);
                result.mesh.vertices.reserve(reserve_n);
                if (layout.has_normals) {
                    result.mesh.normals.reserve(reserve_n);
                }
                if (layout.has_colors) {
                    result.has_vertex_colors = true;
                    is_color_channel_float = {
                        is_float_type(elem.properties[static_cast<std::size_t>(layout.r)].propertyType),
                        is_float_type(elem.properties[static_cast<std::size_t>(layout.g)].propertyType),
                        is_float_type(elem.properties[static_cast<std::size_t>(layout.b)].propertyType),
                    };
                    if (layout.has_float_colors) {
                        raw_float_colors.reserve(reserve_n);
                    } else {
                        result.mesh.colors.reserve(reserve_n);
                    }
                }
                if (layout.has_uvs) {
                    result.has_uvs = true;
                    result.mesh.uvs.reserve(reserve_n);
                }

                scalar_row.assign(elem.properties.size(), 0.0);
                std::vector<std::uint8_t> row_buf(vertex_has_list ? 0u : fixed_row_bytes);

                for (std::size_t vi = 0; vi < nv; ++vi) {
                    if (is_binary && !vertex_has_list) {
                        if (!bin_reader.read(row_buf.data(), fixed_row_bytes)) {
                            return std::unexpected(std::format(
                                "Input mesh PLY '{}' is truncated at vertex {}",
                                core::path_to_utf8(ply_path), vi));
                        }
                        for (std::size_t pi = 0; pi < elem.properties.size(); ++pi) {
                            scalar_row[pi] = decode_scalar_binary(
                                row_buf.data() + prop_offsets[pi],
                                elem.properties[pi].propertyType,
                                need_swap);
                        }
                    } else {
                        for (std::size_t pi = 0; pi < elem.properties.size(); ++pi) {
                            const auto& prop = elem.properties[pi];
                            if (prop.isList) {
                                if (!skip_property(prop)) {
                                    return std::unexpected(std::format(
                                        "Input mesh PLY '{}' failed skipping list property '{}.{}' at vertex {}",
                                        core::path_to_utf8(ply_path), elem.name, prop.name, vi));
                                }
                            } else if (is_binary) {
                                std::uint8_t raw[8] = {};
                                if (!bin_reader.read(raw, type_stride(prop.propertyType))) {
                                    return std::unexpected(std::format(
                                        "Input mesh PLY '{}' is truncated at vertex {}",
                                        core::path_to_utf8(ply_path), vi));
                                }
                                scalar_row[pi] = decode_scalar_binary(raw, prop.propertyType, need_swap);
                            } else {
                                if (!ascii_reader.read_scalar(prop.propertyType, scalar_row[pi])) {
                                    return std::unexpected(std::format(
                                        "Input mesh PLY '{}' failed parsing vertex {} property '{}'",
                                        core::path_to_utf8(ply_path), vi, prop.name));
                                }
                            }
                        }
                    }

                    const double x = scalar_row[static_cast<std::size_t>(layout.x)];
                    const double y = scalar_row[static_cast<std::size_t>(layout.y)];
                    const double z = scalar_row[static_cast<std::size_t>(layout.z)];
                    const float fx = static_cast<float>(x);
                    const float fy = static_cast<float>(y);
                    const float fz = static_cast<float>(z);
                    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
                        !std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(fz)) {
                        return std::unexpected(std::format(
                            "Input mesh PLY '{}' contains non-finite vertex {}",
                            core::path_to_utf8(ply_path), vi));
                    }
                    const glm::dvec3 p_d(x, y, z);
                    bmin = glm::min(bmin, p_d);
                    bmax = glm::max(bmax, p_d);
                    result.mesh.vertices.emplace_back(fx, fy, fz);

                    if (layout.has_normals) {
                        const double nx = scalar_row[static_cast<std::size_t>(layout.nx)];
                        const double ny = scalar_row[static_cast<std::size_t>(layout.ny)];
                        const double nz = scalar_row[static_cast<std::size_t>(layout.nz)];
                        const float fnx = static_cast<float>(nx);
                        const float fny = static_cast<float>(ny);
                        const float fnz = static_cast<float>(nz);
                        if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz) ||
                            !std::isfinite(fnx) || !std::isfinite(fny) || !std::isfinite(fnz)) {
                            normals_need_synthesis = true;
                        }
                        result.mesh.normals.emplace_back(fnx, fny, fnz);
                    }

                    if (layout.has_colors) {
                        const double cr = scalar_row[static_cast<std::size_t>(layout.r)];
                        const double cg = scalar_row[static_cast<std::size_t>(layout.g)];
                        const double cb = scalar_row[static_cast<std::size_t>(layout.b)];
                        if (!std::isfinite(cr) || !std::isfinite(cg) || !std::isfinite(cb)) {
                            return std::unexpected(std::format(
                                "Input mesh PLY '{}' contains non-finite color at vertex {}",
                                core::path_to_utf8(ply_path), vi));
                        }
                        if (layout.has_float_colors) {
                            const glm::dvec3 rgb(cr, cg, cb);
                            for (int ch = 0; ch < 3; ++ch) {
                                if (is_color_channel_float[static_cast<std::size_t>(ch)]) {
                                    min_float_color = std::min(min_float_color, rgb[ch]);
                                    max_float_color = std::max(max_float_color, rgb[ch]);
                                }
                            }
                            raw_float_colors.push_back(rgb);
                        } else {
                            result.mesh.colors.emplace_back(
                                clamp_u8_rounded(cr), clamp_u8_rounded(cg), clamp_u8_rounded(cb));
                        }
                    }

                    if (layout.has_uvs) {
                        const double u = scalar_row[static_cast<std::size_t>(layout.u)];
                        const double v = scalar_row[static_cast<std::size_t>(layout.v)];
                        const float fu = static_cast<float>(u);
                        const float fv = static_cast<float>(v);
                        if (!std::isfinite(u) || !std::isfinite(v) ||
                            !std::isfinite(fu) || !std::isfinite(fv)) {
                            return std::unexpected(std::format(
                                "Input mesh PLY '{}' contains non-finite UV at vertex {}",
                                core::path_to_utf8(ply_path), vi));
                        }
                        result.mesh.uvs.emplace_back(fu, fv);
                    }
                }
            } else if (elem.name == "face") {
                if (saw_face_elem) {
                    return std::unexpected(std::format(
                        "PLY '{}' defines duplicate 'face' element",
                        core::path_to_utf8(ply_path)));
                }
                saw_face_elem = true;
                int face_prop_idx = -1;
                for (std::size_t pi = 0; pi < elem.properties.size(); ++pi) {
                    const auto& prop = elem.properties[pi];
                    if (prop.isList && (prop.name == "vertex_indices" || prop.name == "vertex_index")) {
                        if (!is_integer_type(prop.propertyType)) {
                            return std::unexpected(std::format(
                                "Input mesh PLY '{}' face property '{}' must use integer indices",
                                core::path_to_utf8(ply_path), prop.name));
                        }
                        face_prop_idx = static_cast<int>(pi);
                        break;
                    }
                }
                if (face_prop_idx < 0) {
                    return std::unexpected(std::format(
                        "Input mesh PLY '{}' has no face vertex_indices property",
                        core::path_to_utf8(ply_path)));
                }
                saw_face_prop = true;
                if (elem.size == 0u) {
                    return std::unexpected(std::format(
                        "Input mesh PLY '{}' has zero faces",
                        core::path_to_utf8(ply_path)));
                }

                if (!saw_vertex_elem) {
                    faces_validated_against_nv = false;
                }
                result.mesh.faces.reserve(std::min(elem.size, kMaxReserveHint));
                const std::size_t idx_stride =
                    type_stride(elem.properties[static_cast<std::size_t>(face_prop_idx)].propertyType);
                std::uint8_t idx_raw[8] = {};

                for (std::size_t fi = 0; fi < elem.size; ++fi) {
                    for (std::size_t pi = 0; pi < elem.properties.size(); ++pi) {
                        const auto& prop = elem.properties[pi];
                        if (static_cast<int>(pi) != face_prop_idx) {
                            if (!skip_property(prop)) {
                                return std::unexpected(std::format(
                                    "Input mesh PLY '{}' is truncated skipping face {} property '{}'",
                                    core::path_to_utf8(ply_path), fi, prop.name));
                            }
                            continue;
                        }

                        std::int64_t poly_len = 0;
                        if (!read_list_count(prop.listType, poly_len)) {
                            return std::unexpected(std::format(
                                "Input mesh PLY '{}' is truncated reading face {} vertex count",
                                core::path_to_utf8(ply_path), fi));
                        }
                        if (poly_len < 3) {
                            return std::unexpected(std::format(
                                "Input mesh PLY '{}' face {} has {} vertices (expected >= 3)",
                                core::path_to_utf8(ply_path), fi, poly_len));
                        }

                        poly_indices.clear();
                        poly_indices.reserve(std::min<std::size_t>(static_cast<std::size_t>(poly_len), 1024u));
                        for (std::int64_t k = 0; k < poly_len; ++k) {
                            std::int64_t idx = -1;
                            if (is_binary) {
                                if (!bin_reader.read(idx_raw, idx_stride)) {
                                    return std::unexpected(std::format(
                                        "Input mesh PLY '{}' is truncated reading face {}",
                                        core::path_to_utf8(ply_path), fi));
                                }
                                idx = decode_index_binary(idx_raw, prop.propertyType, need_swap);
                            } else {
                                if (!ascii_reader.read_index(idx)) {
                                    return std::unexpected(std::format(
                                        "Input mesh PLY '{}' failed parsing face {} index {}",
                                        core::path_to_utf8(ply_path), fi, k));
                                }
                            }
                            if (idx < 0 ||
                                (saw_vertex_elem && static_cast<std::uint64_t>(idx) >= nv) ||
                                (!saw_vertex_elem &&
                                 static_cast<std::uint64_t>(idx) >
                                     static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()))) {
                                return std::unexpected(std::format(
                                    "Input mesh PLY '{}' face {} has out-of-range index {}",
                                    core::path_to_utf8(ply_path), fi, idx));
                            }
                            poly_indices.push_back(static_cast<std::uint32_t>(idx));
                        }

                        for (std::size_t j = 1u; j + 1u < poly_indices.size(); ++j) {
                            result.mesh.faces.emplace_back(
                                poly_indices[0], poly_indices[j], poly_indices[j + 1u]);
                        }
                    }
                }
            } else {
                for (std::size_t ri = 0; ri < elem.size; ++ri) {
                    for (const auto& prop : elem.properties) {
                        if (!skip_property(prop)) {
                            return std::unexpected(std::format(
                                "Input mesh PLY '{}' is truncated in element '{}' row {}",
                                core::path_to_utf8(ply_path), elem.name, ri));
                        }
                    }
                }
            }
        }

        if (!saw_vertex_elem || result.mesh.vertices.empty()) {
            return std::unexpected(std::format(
                "Input mesh PLY '{}' has no vertex element", core::path_to_utf8(ply_path)));
        }
        if (!saw_face_elem || !saw_face_prop || result.mesh.faces.empty()) {
            return std::unexpected(std::format(
                "Input mesh PLY '{}' has no face vertex_indices property",
                core::path_to_utf8(ply_path)));
        }

        if (!faces_validated_against_nv) {
            for (std::size_t fi = 0; fi < result.mesh.faces.size(); ++fi) {
                const auto& f = result.mesh.faces[fi];
                if (f.x >= nv || f.y >= nv || f.z >= nv) {
                    return std::unexpected(std::format(
                        "Input mesh PLY '{}' face {} has out-of-range index ({}, {}, {})",
                        core::path_to_utf8(ply_path), fi, f.x, f.y, f.z));
                }
            }
        }

        if (!raw_float_colors.empty()) {
            const bool scale_unit = (min_float_color >= 0.0 && max_float_color <= 1.0);
            result.mesh.colors.reserve(raw_float_colors.size());
            for (const glm::dvec3& rgb : raw_float_colors) {
                const double r = (is_color_channel_float[0] && scale_unit) ? (rgb.r * 255.0) : rgb.r;
                const double g = (is_color_channel_float[1] && scale_unit) ? (rgb.g * 255.0) : rgb.g;
                const double b = (is_color_channel_float[2] && scale_unit) ? (rgb.b * 255.0) : rgb.b;
                result.mesh.colors.emplace_back(
                    clamp_u8_rounded(r), clamp_u8_rounded(g), clamp_u8_rounded(b));
            }
        }

        result.bounds_min = bmin;
        result.bounds_max = bmax;

        if (result.mesh.normals.empty() || normals_need_synthesis) {
            compute_vertex_normals(result.mesh);
            result.normals_synthesized = true;
        }

        return result;
    }

} // namespace geosun::splat::mesh
