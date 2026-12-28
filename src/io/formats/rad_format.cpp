/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/formats/rad_format.hpp"

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"

#include <zstd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>

namespace geosun::splat::io {

    namespace {

        constexpr float kShC0 = 0.28209479177387814f;
        constexpr std::uint32_t kMaxRadPages = 4'000'000u;
        constexpr std::uint32_t kMaxRadPageSplats = 1'048'576u;

        [[nodiscard]] inline float finite_or(const float v, const float fallback = 0.0f) noexcept {
            return std::isfinite(v) ? v : fallback;
        }

        [[nodiscard]] inline double finite_or_d(const float v, const double fallback = 0.0) noexcept {
            return std::isfinite(v) ? static_cast<double>(v) : fallback;
        }

        [[nodiscard]] inline float sigmoid_f(const float x) noexcept {
            if (!std::isfinite(x)) {
                return 0.0f;
            }
            if (x >= 0.0f) {
                const float e = std::exp(-x);
                return 1.0f / (1.0f + e);
            }
            const float e = std::exp(x);
            return e / (1.0f + e);
        }

        [[nodiscard]] inline float logit_f(const float p) noexcept {
            const float c = std::clamp(p, 1.0f / 256.0f, 255.0f / 256.0f);
            return std::log(c / (1.0f - c));
        }

        [[nodiscard]] inline std::uint16_t quant_u16(const double v, const double origin, const double extent) noexcept {
            if (!std::isfinite(v) || !std::isfinite(origin) || !std::isfinite(extent) || !(extent > 1e-9)) {
                return 0u;
            }
            const double t = std::clamp((v - origin) / extent, 0.0, 1.0);
            return static_cast<std::uint16_t>(std::llround(t * 65535.0));
        }

        [[nodiscard]] inline std::uint8_t quant_u8(const float v, const float lo, const float hi) noexcept {
            if (!std::isfinite(v) || !std::isfinite(lo) || !std::isfinite(hi)) {
                return 0u;
            }
            const float span = hi - lo;
            if (!(span > 1e-6f)) {
                return 0u;
            }
            const float t = std::clamp((v - lo) / span, 0.0f, 1.0f);
            return static_cast<std::uint8_t>(std::lround(t * 255.0f));
        }

        constexpr std::uint32_t kRadQuatS3Base = 161u;
        constexpr std::uint32_t kRadQuatS3Half = 80u;
        constexpr float kRadQuatInvSqrt2 = 0.70710678118654752440f;

        struct RadDecodeLuts {
            std::array<float, 256> sh0{};
            std::array<float, 256> opacity{};
            std::array<float, kRadQuatS3Base> quat_s3{};

            RadDecodeLuts() noexcept {
                constexpr float kInvU8 = 1.0f / 255.0f;
                for (std::size_t i = 0; i < 256u; ++i) {
                    const float u = static_cast<float>(i) * kInvU8;
                    sh0[i] = (u - 0.5f) / kShC0;
                    opacity[i] = logit_f(u);
                }
                constexpr float kStep = kRadQuatInvSqrt2 / static_cast<float>(kRadQuatS3Half);
                for (std::size_t i = 0; i < kRadQuatS3Base; ++i) {
                    quat_s3[i] = (static_cast<float>(i) - static_cast<float>(kRadQuatS3Half)) * kStep;
                }
            }
        };

        [[nodiscard]] const RadDecodeLuts& decode_luts() noexcept {
            static const RadDecodeLuts kLuts;
            return kLuts;
        }

        inline void encode_smallest3_quat(
            const float rot[4],
            std::uint8_t& out_q0,
            std::uint8_t& out_q1,
            std::uint8_t& out_q2) noexcept {
            float q[4] = {rot[0], rot[1], rot[2], rot[3]};
            const bool rot_finite =
                std::isfinite(q[0]) && std::isfinite(q[1]) && std::isfinite(q[2]) && std::isfinite(q[3]);
            const float n = rot_finite
                                ? std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
                                : 0.0f;
            if (n > 1e-8f && std::isfinite(n)) {
                const float inv = 1.0f / n;
                for (int k = 0; k < 4; ++k) {
                    q[k] *= inv;
                }
            } else {
                q[0] = 1.0f;
                q[1] = 0.0f;
                q[2] = 0.0f;
                q[3] = 0.0f;
            }
            std::uint32_t max_idx = 0u;
            float max_abs = std::abs(q[0]);
            for (std::uint32_t k = 1u; k < 4u; ++k) {
                const float a = std::abs(q[k]);
                if (a > max_abs) {
                    max_abs = a;
                    max_idx = k;
                }
            }
            if (q[max_idx] < 0.0f) {
                for (int k = 0; k < 4; ++k) {
                    q[k] = -q[k];
                }
            }
            constexpr float kScale = static_cast<float>(kRadQuatS3Half) / kRadQuatInvSqrt2;
            std::uint32_t c[3]{};
            int dst = 0;
            for (std::uint32_t k = 0u; k < 4u; ++k) {
                if (k == max_idx) {
                    continue;
                }
                const float v = std::clamp(q[k], -kRadQuatInvSqrt2, kRadQuatInvSqrt2);
                const long idx = std::lround(v * kScale + static_cast<float>(kRadQuatS3Half));
                c[dst++] = static_cast<std::uint32_t>(
                    std::clamp<long>(idx, 0L, static_cast<long>(kRadQuatS3Base - 1u)));
            }
            const std::uint32_t packed =
                (max_idx << 22u) | (c[0] + kRadQuatS3Base * (c[1] + kRadQuatS3Base * c[2]));
            out_q0 = static_cast<std::uint8_t>(packed & 0xFFu);
            out_q1 = static_cast<std::uint8_t>((packed >> 8u) & 0xFFu);
            out_q2 = static_cast<std::uint8_t>((packed >> 16u) & 0xFFu);
        }

        inline void decode_smallest3_quat(
            const std::uint8_t q0,
            const std::uint8_t q1,
            const std::uint8_t q2,
            const RadDecodeLuts& luts,
            float out_rot[4]) noexcept {
            const std::uint32_t packed =
                static_cast<std::uint32_t>(q0) |
                (static_cast<std::uint32_t>(q1) << 8u) |
                (static_cast<std::uint32_t>(q2) << 16u);
            const std::uint32_t max_idx = packed >> 22u;
            const std::uint32_t rem = packed & 0x3FFFFFu;
            const std::uint32_t c0 = rem % kRadQuatS3Base;
            const std::uint32_t t1 = rem / kRadQuatS3Base;
            const std::uint32_t c1 = t1 % kRadQuatS3Base;
            const std::uint32_t c2 = std::min<std::uint32_t>(t1 / kRadQuatS3Base, kRadQuatS3Base - 1u);
            float comp[3] = {luts.quat_s3[c0], luts.quat_s3[c1], luts.quat_s3[c2]};
            const float sum2 = comp[0] * comp[0] + comp[1] * comp[1] + comp[2] * comp[2];
            float largest = 0.0f;
            if (sum2 <= 1.0f) {
                largest = std::sqrt(1.0f - sum2);
            } else {
                const float inv_n = 1.0f / std::sqrt(sum2);
                comp[0] *= inv_n;
                comp[1] *= inv_n;
                comp[2] *= inv_n;
            }
            int src = 0;
            for (std::uint32_t k = 0u; k < 4u; ++k) {
                out_rot[k] = (k == max_idx) ? largest : comp[src++];
            }
        }

    } // namespace

    void quantize_rad_page(
        const std::span<const DiffuseSplatRecord> src,
        RadPageHeader& page_hdr,
        std::vector<RadQuantSplat>& out_quant,
        const glm::dvec3* const enclosing_min,
        const glm::dvec3* const enclosing_max) {
        out_quant.clear();
        page_hdr.splat_count = static_cast<std::uint32_t>(src.size());
        if (src.empty()) {
            return;
        }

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
        std::vector<float> max_radii;
        max_radii.reserve(src.size());

        for (const auto& r : src) {
            const double rx = finite_or_d(r.x, 0.0);
            const double ry = finite_or_d(r.y, 0.0);
            const double rz = finite_or_d(r.z, 0.0);
            bmin[0] = std::min(bmin[0], rx);
            bmin[1] = std::min(bmin[1], ry);
            bmin[2] = std::min(bmin[2], rz);
            bmax[0] = std::max(bmax[0], rx);
            bmax[1] = std::max(bmax[1], ry);
            bmax[2] = std::max(bmax[2], rz);
            const float s0 = finite_or(r.scale[0], -10.0f);
            const float s1 = finite_or(r.scale[1], -10.0f);
            const float s2 = finite_or(r.scale[2], -10.0f);
            const float r_ls_min = std::min({s0, s1, s2});
            const float r_ls_max = std::max({s0, s1, s2});
            ls_min = std::min(ls_min, r_ls_min);
            ls_max = std::max(ls_max, r_ls_max);
            max_radii.push_back(std::exp(std::clamp(r_ls_max, -12.0f, 6.0f)));
        }
        if (enclosing_min != nullptr && enclosing_max != nullptr) {
            for (int a = 0; a < 3; ++a) {
                const double lo = (*enclosing_min)[a];
                const double hi = (*enclosing_max)[a];
                if (std::isfinite(lo) && std::isfinite(hi) && hi >= lo) {
                    bmin[a] = std::min(bmin[a], lo);
                    bmax[a] = std::max(bmax[a], hi);
                }
            }
        }
        ls_min = std::clamp(finite_or(ls_min, -10.0f), -14.0f, 6.0f);
        ls_max = std::clamp(finite_or(ls_max, ls_min + 1e-4f), ls_min + 1e-4f, 8.0f);

        for (int a = 0; a < 3; ++a) {
            if (!std::isfinite(bmin[a]) || !std::isfinite(bmax[a]) || bmax[a] < bmin[a]) {
                bmin[a] = 0.0;
                bmax[a] = 0.0;
            }
            page_hdr.origin[a] = bmin[a];
            float ext = static_cast<float>(std::max(1e-4, bmax[a] - bmin[a]));
            if (page_hdr.origin[a] + static_cast<double>(ext) < bmax[a]) {
                ext = std::nextafter(ext, std::numeric_limits<float>::infinity());
            }
            page_hdr.extent[a] = ext;
        }
        page_hdr.log_scale_min = ls_min;
        page_hdr.log_scale_max = ls_max;

        // Representative geometric error = 75th-percentile splat radius (meters).
        const std::size_t p75 = (max_radii.size() * 3u) / 4u;
        std::nth_element(max_radii.begin(), max_radii.begin() + static_cast<std::ptrdiff_t>(p75), max_radii.end());
        page_hdr.geometric_error_m = std::max(1e-3f, max_radii[p75]);

        out_quant.resize(src.size());
        for (std::size_t i = 0; i < src.size(); ++i) {
            const auto& s = src[i];
            auto& q = out_quant[i];
            q.px = quant_u16(finite_or_d(s.x, page_hdr.origin[0]), page_hdr.origin[0], page_hdr.extent[0]);
            q.py = quant_u16(finite_or_d(s.y, page_hdr.origin[1]), page_hdr.origin[1], page_hdr.extent[1]);
            q.pz = quant_u16(finite_or_d(s.z, page_hdr.origin[2]), page_hdr.origin[2], page_hdr.extent[2]);
            q.sx = quant_u8(finite_or(s.scale[0], ls_min), ls_min, ls_max);
            q.sy = quant_u8(finite_or(s.scale[1], ls_min), ls_min, ls_max);
            q.sz = quant_u8(finite_or(s.scale[2], ls_min), ls_min, ls_max);
            q.r = static_cast<std::uint8_t>(std::lround(std::clamp(0.5f + kShC0 * finite_or(s.f_dc[0], 0.0f), 0.0f, 1.0f) * 255.0f));
            q.g = static_cast<std::uint8_t>(std::lround(std::clamp(0.5f + kShC0 * finite_or(s.f_dc[1], 0.0f), 0.0f, 1.0f) * 255.0f));
            q.b = static_cast<std::uint8_t>(std::lround(std::clamp(0.5f + kShC0 * finite_or(s.f_dc[2], 0.0f), 0.0f, 1.0f) * 255.0f));
            q.a = static_cast<std::uint8_t>(std::lround(std::clamp(sigmoid_f(finite_or(s.opacity, -10.0f)), 0.0f, 1.0f) * 255.0f));

            encode_smallest3_quat(s.rot, q.q0, q.q1, q.q2);
        }
    }

    void dequantize_rad_page(
        const RadPageHeader& page_hdr,
        const std::span<const RadQuantSplat> src,
        std::vector<DiffuseSplatRecord>& out_records) {
        out_records.resize(src.size());
        constexpr double kInvU16 = 1.0 / 65535.0;
        constexpr float kInvU8 = 1.0f / 255.0f;
        const float ls_span = page_hdr.log_scale_max - page_hdr.log_scale_min;
        const auto& luts = decode_luts();

        for (std::size_t i = 0; i < src.size(); ++i) {
            const auto& q = src[i];
            auto& d = out_records[i];
            d.x = static_cast<float>(page_hdr.origin[0] + static_cast<double>(q.px) * kInvU16 * page_hdr.extent[0]);
            d.y = static_cast<float>(page_hdr.origin[1] + static_cast<double>(q.py) * kInvU16 * page_hdr.extent[1]);
            d.z = static_cast<float>(page_hdr.origin[2] + static_cast<double>(q.pz) * kInvU16 * page_hdr.extent[2]);
            d.scale[0] = page_hdr.log_scale_min + static_cast<float>(q.sx) * kInvU8 * ls_span;
            d.scale[1] = page_hdr.log_scale_min + static_cast<float>(q.sy) * kInvU8 * ls_span;
            d.scale[2] = page_hdr.log_scale_min + static_cast<float>(q.sz) * kInvU8 * ls_span;
            d.f_dc[0] = (static_cast<float>(q.r) * kInvU8 - 0.5f) / kShC0;
            d.f_dc[1] = (static_cast<float>(q.g) * kInvU8 - 0.5f) / kShC0;
            d.f_dc[2] = (static_cast<float>(q.b) * kInvU8 - 0.5f) / kShC0;
            d.opacity = logit_f(static_cast<float>(q.a) * kInvU8);

            decode_smallest3_quat(q.q0, q.q1, q.q2, luts, d.rot);
        }
    }

    std::expected<std::vector<std::uint8_t>, std::string> compress_rad_page(
        const std::span<const RadQuantSplat> splats,
        const int zstd_level) {
        const std::size_t raw_bytes = splats.size() * sizeof(RadQuantSplat);
        const std::size_t bound = ZSTD_compressBound(raw_bytes);
        std::vector<std::uint8_t> out(bound);
        const std::size_t written = ZSTD_compress(out.data(), out.size(), splats.data(), raw_bytes, zstd_level);
        if (ZSTD_isError(written)) {
            return std::unexpected(std::format("ZSTD_compress failed: {}", ZSTD_getErrorName(written)));
        }
        out.resize(written);
        return out;
    }

    std::expected<std::vector<RadQuantSplat>, std::string> decompress_rad_page(
        const std::span<const std::uint8_t> compressed,
        const std::uint32_t expected_splats) {
        std::vector<RadQuantSplat> out(expected_splats);
        const std::size_t raw_bytes = static_cast<std::size_t>(expected_splats) * sizeof(RadQuantSplat);
        const std::size_t res = ZSTD_decompress(out.data(), raw_bytes, compressed.data(), compressed.size());
        if (ZSTD_isError(res)) {
            return std::unexpected(std::format("ZSTD_decompress failed: {}", ZSTD_getErrorName(res)));
        }
        if (res != raw_bytes) {
            return std::unexpected(std::format(
                "RAD page decompressed size mismatch: got {}, expected {}", res, raw_bytes));
        }
        return out;
    }

    std::expected<RadFileDirectory, std::string> read_rad_directory(
        const std::filesystem::path& rad_path) {
        std::error_code ec;
        if (!core::native_fs::is_regular_file(rad_path, ec)) {
            return std::unexpected(std::format("RAD file does not exist: '{}'", core::path_to_utf8(rad_path)));
        }
        const std::uint64_t file_size = core::native_fs::file_size(rad_path, ec);
        if (ec || file_size < sizeof(RadFileHeader)) {
            return std::unexpected(std::format("RAD file truncated: '{}'", core::path_to_utf8(rad_path)));
        }

        std::ifstream ifs;
        if (!core::open_file_for_read(rad_path, std::ios::binary, ifs)) {
            return std::unexpected(std::format("Cannot open RAD file '{}'", core::path_to_utf8(rad_path)));
        }
        RadFileDirectory dir;
        dir.rad_path = rad_path;
        dir.meta_path = rad_path;
        dir.meta_path += ".meta";
        if (!ifs.read(reinterpret_cast<char*>(&dir.header), sizeof(RadFileHeader))) {
            return std::unexpected("Failed reading RAD header");
        }
        if (std::memcmp(dir.header.magic, kRadFileMagic.data(), 8u) != 0 ||
            dir.header.version != kRadFormatVersion) {
            return std::unexpected("Invalid RAD file magic or unsupported version");
        }
        if (dir.header.num_pages == 0u || dir.header.num_pages > kMaxRadPages ||
            dir.header.page_splats == 0u || dir.header.page_splats > kMaxRadPageSplats ||
            dir.header.root_page_index >= dir.header.num_pages) {
            return std::unexpected("Invalid RAD directory bounds");
        }
        if (dir.header.page_table_offset < sizeof(RadFileHeader) ||
            dir.header.page_table_offset > file_size ||
            (file_size - dir.header.page_table_offset) / sizeof(RadPageHeader) < dir.header.num_pages) {
            return std::unexpected("RAD page table extends past EOF");
        }
        const std::uint64_t table_bytes = static_cast<std::uint64_t>(dir.header.num_pages) * sizeof(RadPageHeader);
        ifs.seekg(static_cast<std::streamoff>(dir.header.page_table_offset));
        dir.pages.resize(dir.header.num_pages);
        if (!ifs.read(reinterpret_cast<char*>(dir.pages.data()), static_cast<std::streamsize>(table_bytes))) {
            return std::unexpected("Failed reading RAD page table");
        }

        const std::uint32_t num_pages = dir.header.num_pages;
        if (dir.pages[dir.header.root_page_index].parent_page != 0xFFFFFFFFu) {
            return std::unexpected("RAD root page must not specify a parent_page");
        }
        std::vector<std::uint8_t> child_seen(num_pages, 0u);
        for (std::uint32_t i = 0; i < num_pages; ++i) {
            const auto& p = dir.pages[i];
            if (p.compressed_offset > file_size || p.compressed_bytes > file_size - p.compressed_offset) {
                return std::unexpected("RAD page payload range extends past EOF");
            }
            if (p.splat_count > dir.header.page_splats) {
                return std::unexpected("RAD page splat_count exceeds header page_splats");
            }
            if (p.parent_page != 0xFFFFFFFFu && (p.parent_page >= num_pages || p.parent_page == i)) {
                return std::unexpected("RAD page parent_page index out of bounds or self-referential");
            }
            if (p.child_count > 0u) {
                if (p.first_child_page >= num_pages || p.child_count > num_pages - p.first_child_page) {
                    return std::unexpected("RAD page child range out of bounds");
                }
                for (std::uint32_t k = 0; k < p.child_count; ++k) {
                    const std::uint32_t cid = p.first_child_page + k;
                    if (cid == i || child_seen[cid] != 0u) {
                        return std::unexpected("RAD page table contains duplicate or self-referential child link");
                    }
                    if (dir.pages[cid].parent_page != i) {
                        return std::unexpected("RAD page child/parent linkage mismatch");
                    }
                    child_seen[cid] = 1u;
                }
            }
            for (int a = 0; a < 3; ++a) {
                if (!std::isfinite(p.origin[a]) || !std::isfinite(p.extent[a]) || p.extent[a] < 0.0f) {
                    return std::unexpected("RAD page contains non-finite or negative bounds");
                }
            }
            if (!std::isfinite(p.log_scale_min) || !std::isfinite(p.log_scale_max) ||
                p.log_scale_max < p.log_scale_min ||
                !std::isfinite(p.geometric_error_m) || p.geometric_error_m < 0.0f) {
                return std::unexpected("RAD page contains invalid scale or geometric error metadata");
            }
        }

        // Verify parent_page chains are strictly acyclic (O(N), 3-state coloring).
        std::vector<std::uint8_t> visit_state(num_pages, 0u);
        for (std::uint32_t i = 0; i < num_pages; ++i) {
            if (visit_state[i] == 2u) {
                continue;
            }
            std::uint32_t cur = i;
            std::uint32_t hops = 0u;
            while (cur != 0xFFFFFFFFu && visit_state[cur] == 0u) {
                visit_state[cur] = 1u;
                cur = dir.pages[cur].parent_page;
                if (++hops > num_pages) {
                    return std::unexpected("RAD page table contains a parent_page cycle");
                }
            }
            if (cur != 0xFFFFFFFFu && visit_state[cur] == 1u) {
                return std::unexpected("RAD page table contains a parent_page cycle");
            }
            cur = i;
            while (cur != 0xFFFFFFFFu && visit_state[cur] == 1u) {
                visit_state[cur] = 2u;
                cur = dir.pages[cur].parent_page;
            }
        }

        // Verify child-link graph is strictly acyclic (iterative 3-color DFS, O(N) since each child appears <= once).
        std::fill(visit_state.begin(), visit_state.end(), 0u);
        struct DfsFrame {
            std::uint32_t node = 0;
            std::uint32_t next_k = 0;
        };
        std::vector<DfsFrame> stack;
        for (std::uint32_t start = 0; start < num_pages; ++start) {
            if (visit_state[start] != 0u) {
                continue;
            }
            visit_state[start] = 1u;
            stack.push_back({start, 0u});
            while (!stack.empty()) {
                auto& top = stack.back();
                const auto& p = dir.pages[top.node];
                if (top.next_k >= p.child_count) {
                    visit_state[top.node] = 2u;
                    stack.pop_back();
                    continue;
                }
                const std::uint32_t cid = p.first_child_page + top.next_k++;
                if (visit_state[cid] == 1u) {
                    return std::unexpected("RAD page table contains a child-link cycle");
                }
                if (visit_state[cid] == 0u) {
                    visit_state[cid] = 1u;
                    stack.push_back({cid, 0u});
                }
            }
        }
        return dir;
    }

    RadPageDecodeWorkspace::RadPageDecodeWorkspace() = default;

    RadPageDecodeWorkspace::~RadPageDecodeWorkspace() {
        if (zstd_dctx != nullptr) {
            ZSTD_freeDCtx(static_cast<ZSTD_DCtx*>(zstd_dctx));
            zstd_dctx = nullptr;
        }
    }

    RadPageDecodeWorkspace::RadPageDecodeWorkspace(RadPageDecodeWorkspace&& other) noexcept
        : compressed_buf(std::move(other.compressed_buf)),
          quant_buf(std::move(other.quant_buf)),
          zstd_dctx(other.zstd_dctx) {
        other.zstd_dctx = nullptr;
    }

    RadPageDecodeWorkspace& RadPageDecodeWorkspace::operator=(RadPageDecodeWorkspace&& other) noexcept {
        if (this != &other) {
            if (zstd_dctx != nullptr) {
                ZSTD_freeDCtx(static_cast<ZSTD_DCtx*>(zstd_dctx));
            }
            compressed_buf = std::move(other.compressed_buf);
            quant_buf = std::move(other.quant_buf);
            zstd_dctx = other.zstd_dctx;
            other.zstd_dctx = nullptr;
        }
        return *this;
    }

    std::expected<std::uint32_t, std::string> decode_rad_page_to_soa(
        const RadFileDirectory& dir,
        const std::uint32_t page_index,
        std::ifstream& open_stream,
        RadPageDecodeWorkspace& ws,
        const RadSoaPageView& out_soa) {
        if (page_index >= dir.pages.size()) {
            return std::unexpected("RAD page index out of bounds");
        }
        const auto& p = dir.pages[page_index];
        if (p.splat_count == 0u) {
            return 0u;
        }
        if (p.splat_count > dir.header.page_splats) {
            return std::unexpected("RAD page splat_count exceeds directory page_splats");
        }
        if (p.splat_count > out_soa.capacity) {
            return std::unexpected(std::format(
                "RAD SoA output buffer capacity {} is smaller than page splat_count {}",
                out_soa.capacity, p.splat_count));
        }
        if (out_soa.means == nullptr || out_soa.sh0 == nullptr || out_soa.scales == nullptr ||
            out_soa.rots == nullptr || out_soa.opacs == nullptr) {
            return std::unexpected("RAD SoA output buffer contains null slice pointer");
        }
        if (!open_stream.is_open()) {
            return std::unexpected("RAD file stream is not open for page read");
        }

        const std::size_t comp_bytes = static_cast<std::size_t>(p.compressed_bytes);
        ws.compressed_buf.resize(comp_bytes);
        open_stream.clear();
        open_stream.seekg(static_cast<std::streamoff>(p.compressed_offset), std::ios::beg);
        if (!open_stream) {
            return std::unexpected("Failed seeking RAD compressed page payload");
        }
        if (comp_bytes > 0u &&
            !open_stream.read(reinterpret_cast<char*>(ws.compressed_buf.data()), static_cast<std::streamsize>(comp_bytes))) {
            return std::unexpected("Failed reading RAD compressed page payload");
        }

        if (ws.zstd_dctx == nullptr) {
            ws.zstd_dctx = ZSTD_createDCtx();
            if (ws.zstd_dctx == nullptr) {
                return std::unexpected("ZSTD_createDCtx failed");
            }
        }
        const std::uint32_t n = p.splat_count;
        const std::size_t raw_bytes = static_cast<std::size_t>(n) * sizeof(RadQuantSplat);
        ws.quant_buf.resize(n);
        const std::size_t res = ZSTD_decompressDCtx(
            static_cast<ZSTD_DCtx*>(ws.zstd_dctx),
            ws.quant_buf.data(),
            raw_bytes,
            ws.compressed_buf.data(),
            comp_bytes);
        if (ZSTD_isError(res)) {
            return std::unexpected(std::format("ZSTD_decompressDCtx failed: {}", ZSTD_getErrorName(res)));
        }
        if (res != raw_bytes) {
            return std::unexpected(std::format(
                "RAD page decompressed size mismatch: got {}, expected {}", res, raw_bytes));
        }

        const auto& luts = decode_luts();
        constexpr double kInvU16 = 1.0 / 65535.0;
        constexpr float kInvU8 = 1.0f / 255.0f;
        const float ls_min = p.log_scale_min;
        const float ls_span = p.log_scale_max - p.log_scale_min;
        std::array<float, 256> scale_lut{};
        for (std::size_t i = 0; i < 256u; ++i) {
            scale_lut[i] = ls_min + static_cast<float>(i) * kInvU8 * ls_span;
        }

        const double ox = p.origin[0];
        const double oy = p.origin[1];
        const double oz = p.origin[2];
        const double ex = kInvU16 * static_cast<double>(p.extent[0]);
        const double ey = kInvU16 * static_cast<double>(p.extent[1]);
        const double ez = kInvU16 * static_cast<double>(p.extent[2]);

        const RadQuantSplat* const src = ws.quant_buf.data();
        float* const out_means = out_soa.means;
        float* const out_sh0 = out_soa.sh0;
        float* const out_scales = out_soa.scales;
        float* const out_rots = out_soa.rots;
        float* const out_opacs = out_soa.opacs;

        for (std::uint32_t i = 0; i < n; ++i) {
            const RadQuantSplat& q = src[i];
            const std::size_t i3 = static_cast<std::size_t>(i) * 3u;
            const std::size_t i4 = static_cast<std::size_t>(i) * 4u;

            out_means[i3 + 0u] = static_cast<float>(ox + static_cast<double>(q.px) * ex);
            out_means[i3 + 1u] = static_cast<float>(oy + static_cast<double>(q.py) * ey);
            out_means[i3 + 2u] = static_cast<float>(oz + static_cast<double>(q.pz) * ez);

            out_sh0[i3 + 0u] = luts.sh0[q.r];
            out_sh0[i3 + 1u] = luts.sh0[q.g];
            out_sh0[i3 + 2u] = luts.sh0[q.b];

            out_scales[i3 + 0u] = scale_lut[q.sx];
            out_scales[i3 + 1u] = scale_lut[q.sy];
            out_scales[i3 + 2u] = scale_lut[q.sz];

            out_opacs[i] = luts.opacity[q.a];

            decode_smallest3_quat(q.q0, q.q1, q.q2, luts, &out_rots[i4]);
        }
        return n;
    }

    std::expected<std::vector<DiffuseSplatRecord>, std::string> read_rad_page_records(
        const RadFileDirectory& dir,
        const std::uint32_t page_index,
        std::ifstream& open_stream) {
        if (page_index >= dir.pages.size()) {
            return std::unexpected("RAD page index out of bounds");
        }
        const auto& p = dir.pages[page_index];
        if (p.splat_count == 0u) {
            return std::vector<DiffuseSplatRecord>{};
        }
        if (p.splat_count > dir.header.page_splats) {
            return std::unexpected("RAD page splat_count exceeds directory page_splats");
        }
        if (!open_stream.is_open()) {
            return std::unexpected("RAD file stream is not open for page read");
        }
        open_stream.clear();
        open_stream.seekg(static_cast<std::streamoff>(p.compressed_offset), std::ios::beg);
        if (!open_stream) {
            return std::unexpected("Failed seeking RAD compressed page payload");
        }
        std::vector<std::uint8_t> comp(static_cast<std::size_t>(p.compressed_bytes));
        if (!open_stream.read(reinterpret_cast<char*>(comp.data()), static_cast<std::streamsize>(comp.size()))) {
            return std::unexpected("Failed reading RAD compressed page payload");
        }
        auto quant = decompress_rad_page(comp, p.splat_count);
        if (!quant) {
            return std::unexpected(quant.error());
        }
        std::vector<DiffuseSplatRecord> out;
        dequantize_rad_page(p, *quant, out);
        return out;
    }

    std::expected<std::vector<DiffuseSplatRecord>, std::string> read_rad_page_records(
        const RadFileDirectory& dir,
        const std::uint32_t page_index) {
        if (page_index >= dir.pages.size()) {
            return std::unexpected("RAD page index out of bounds");
        }
        if (dir.pages[page_index].splat_count == 0u) {
            return std::vector<DiffuseSplatRecord>{};
        }
        std::ifstream ifs;
        if (!core::open_file_for_read(dir.rad_path, std::ios::binary, ifs)) {
            return std::unexpected("Cannot open RAD file for page read");
        }
        return read_rad_page_records(dir, page_index, ifs);
    }

    std::expected<core::SplatLodTree::NodeMetaView, std::string> map_rad_meta_sidecar(
        const std::filesystem::path& meta_path) {
        auto mapped = std::make_shared<core::MappedFile>();
        if (!mapped->open(meta_path, core::MappedFile::Advice::Random)) {
            return std::unexpected(std::format("Cannot memory-map RAD sidecar '{}'", core::path_to_utf8(meta_path)));
        }
        const std::uint64_t file_size = static_cast<std::uint64_t>(mapped->size());
        if (file_size < sizeof(RadMetaFileHeader)) {
            return std::unexpected("RAD sidecar truncated");
        }
        RadMetaFileHeader hdr{};
        std::memcpy(&hdr, mapped->data(), sizeof(hdr));
        if (std::memcmp(hdr.magic, kRadMetaMagic.data(), 8u) != 0 || hdr.version != kRadFormatVersion) {
            return std::unexpected("Invalid RAD sidecar magic or version");
        }
        if (hdr.node_count == 0u || hdr.chunk_count == 0u) {
            return std::unexpected("RAD sidecar has zero nodes or chunks");
        }
        // Overflow-safe minimum chunk count covering all node_count entries.
        const std::uint64_t min_chunks = (hdr.node_count - 1u) / core::SplatLodTree::kChunkSplats + 1u;
        if (hdr.chunk_count < min_chunks) {
            return std::unexpected("RAD sidecar chunk_count too small for node_count");
        }
        if (hdr.chunks_offset < sizeof(RadMetaFileHeader) ||
            hdr.chunks_offset > file_size ||
            (hdr.chunks_offset % alignof(core::RadMetaChunkRecord)) != 0u) {
            return std::unexpected("Invalid RAD sidecar chunks_offset alignment or bounds");
        }

        std::uint64_t rem = file_size - hdr.chunks_offset;
        if (hdr.chunk_count > rem / sizeof(core::RadMetaChunkRecord)) {
            return std::unexpected("RAD sidecar chunk table extends past EOF");
        }
        const std::uint64_t chunks_off = hdr.chunks_offset;
        const std::uint64_t chunks_bytes = hdr.chunk_count * sizeof(core::RadMetaChunkRecord);
        const std::uint64_t bounds_off = chunks_off + chunks_bytes;
        rem -= chunks_bytes;

        if ((bounds_off % alignof(core::RadMetaBoundsQ)) != 0u ||
            hdr.node_count > rem / sizeof(core::RadMetaBoundsQ)) {
            return std::unexpected("RAD sidecar bounds section extends past EOF");
        }
        const std::uint64_t bounds_bytes = hdr.node_count * sizeof(core::RadMetaBoundsQ);
        const std::uint64_t links_off = bounds_off + bounds_bytes;
        rem -= bounds_bytes;

        if ((links_off % alignof(core::RadMetaLinksQ)) != 0u ||
            hdr.node_count > rem / sizeof(core::RadMetaLinksQ)) {
            return std::unexpected("RAD sidecar links section extends past EOF");
        }

        const auto base_addr = reinterpret_cast<std::uintptr_t>(mapped->data());
        if (((base_addr + static_cast<std::uintptr_t>(chunks_off)) % alignof(core::RadMetaChunkRecord)) != 0u ||
            ((base_addr + static_cast<std::uintptr_t>(bounds_off)) % alignof(core::RadMetaBoundsQ)) != 0u ||
            ((base_addr + static_cast<std::uintptr_t>(links_off)) % alignof(core::RadMetaLinksQ)) != 0u) {
            return std::unexpected("RAD sidecar mapping pointer alignment invalid");
        }

        core::SplatLodTree::NodeMetaView view;
        view.file = std::move(mapped);
        view.chunks = reinterpret_cast<const core::RadMetaChunkRecord*>(view.file->data() + chunks_off);
        view.bounds = reinterpret_cast<const core::RadMetaBoundsQ*>(view.file->data() + bounds_off);
        view.links = reinterpret_cast<const core::RadMetaLinksQ*>(view.file->data() + links_off);
        view.node_count = static_cast<std::size_t>(hdr.node_count);
        view.chunk_count = static_cast<std::size_t>(hdr.chunk_count);
        view.leaf_count = static_cast<std::size_t>(hdr.leaf_count);
        return view;
    }

} // namespace geosun::splat::io
