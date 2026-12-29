/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/supervision_map.hpp"

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"

#include <zstd.h>

#include <bit>
#include <cstring>
#include <fstream>
#include <limits>

namespace geosun::splat::core {

    namespace {

        constexpr std::uint8_t kCodecZstd = 1;
        constexpr std::uint8_t kTransformSparseWord64Delta1DPlanar = 1;
        constexpr std::uint32_t kMaxDimension = 65536u;
        constexpr std::uint64_t kMaxPixels = 1ULL << 28;
        constexpr std::size_t kScratchCapBytes = std::size_t{16} << 20;

        [[nodiscard]] inline std::uint16_t zigzag16(const std::int16_t d) noexcept {
            const std::uint16_t u = static_cast<std::uint16_t>(d);
            return static_cast<std::uint16_t>((u << 1) ^ (d < 0 ? std::uint16_t{0xFFFFu} : std::uint16_t{0u}));
        }

        [[nodiscard]] inline std::int16_t unzigzag16(const std::uint16_t z) noexcept {
            return static_cast<std::int16_t>((z >> 1) ^ static_cast<std::uint16_t>(0u - (z & 1u)));
        }

        [[nodiscard]] inline std::uint8_t zigzag8(const std::int8_t d) noexcept {
            const std::uint8_t u = static_cast<std::uint8_t>(d);
            return static_cast<std::uint8_t>((u << 1) ^ (d < 0 ? std::uint8_t{0xFFu} : std::uint8_t{0u}));
        }

        [[nodiscard]] inline std::int8_t unzigzag8(const std::uint8_t z) noexcept {
            return static_cast<std::int8_t>((z >> 1) ^ static_cast<std::uint8_t>(0u - (z & 1u)));
        }

        [[nodiscard]] inline std::uint32_t read_u32_le(const std::uint8_t* p) noexcept {
            std::uint32_t v = 0;
            std::memcpy(&v, p, sizeof(v));
            return v;
        }

        inline void write_u32_le(std::uint8_t* p, const std::uint32_t v) noexcept {
            std::memcpy(p, &v, sizeof(v));
        }

        [[nodiscard]] inline std::uint64_t read_u64_le(const std::uint8_t* p) noexcept {
            std::uint64_t v = 0;
            std::memcpy(&v, p, sizeof(v));
            return v;
        }

        inline void write_u64_le(std::uint8_t* p, const std::uint64_t v) noexcept {
            std::memcpy(p, &v, sizeof(v));
        }

        struct ThreadZstdState {
            ZSTD_CCtx* cctx = nullptr;
            ZSTD_DCtx* dctx = nullptr;
            std::vector<std::uint8_t> scratch;

            ~ThreadZstdState() {
                if (cctx) {
                    ZSTD_freeCCtx(cctx);
                }
                if (dctx) {
                    ZSTD_freeDCtx(dctx);
                }
            }

            ZSTD_CCtx* compress_ctx() {
                if (!cctx) {
                    cctx = ZSTD_createCCtx();
                }
                return cctx;
            }

            ZSTD_DCtx* decompress_ctx() {
                if (!dctx) {
                    dctx = ZSTD_createDCtx();
                }
                return dctx;
            }
        };

        struct ScratchCapGuard {
            std::vector<std::uint8_t>& buf;
            ~ScratchCapGuard() {
                if (buf.capacity() > kScratchCapBytes) {
                    std::vector<std::uint8_t>().swap(buf);
                }
            }
        };

        ThreadZstdState& thread_zstd() {
            thread_local ThreadZstdState state;
            return state;
        }

        bool decompress_payload(const std::uint8_t* data, const std::size_t size,
                                const SupervisionMapHeader& hdr,
                                std::vector<std::uint8_t>& out_staged,
                                std::string& error) {
            if (size != kSupervisionMapHeaderBytes + static_cast<std::size_t>(hdr.payload_bytes)) {
                error = "Supervision map file size differs from header payload_bytes";
                return false;
            }
            auto& tl = thread_zstd();
            ZSTD_DCtx* dctx = tl.decompress_ctx();
            if (!dctx) {
                error = "Cannot allocate ZSTD decompression context";
                return false;
            }
            out_staged.resize(hdr.uncompressed_bytes);
            const std::size_t got = ZSTD_decompressDCtx(
                dctx, out_staged.data(), out_staged.size(),
                data + kSupervisionMapHeaderBytes, hdr.payload_bytes);
            if (ZSTD_isError(got) || got != hdr.uncompressed_bytes) {
                error = std::string("Corrupt ZSTD supervision map payload: ") +
                        (ZSTD_isError(got) ? ZSTD_getErrorName(got) : "size mismatch");
                return false;
            }
            return true;
        }

        bool validate_bitmap_words(const std::uint8_t* bm_bytes, const std::size_t words,
                                   const std::uint64_t total_px, const std::uint32_t expected_valid,
                                   std::string& error) {
            if (words == 0) {
                return true;
            }
            const unsigned rem = static_cast<unsigned>(total_px & 63ULL);
            if (rem != 0) {
                const std::uint64_t tail_mask = ~((1ULL << rem) - 1ULL);
                if ((read_u64_le(bm_bytes + (words - 1) * 8u) & tail_mask) != 0) {
                    error = "Corrupt supervision map bitmap trailing bits";
                    return false;
                }
            }
            std::uint64_t count = 0;
            for (std::size_t wi = 0; wi < words; ++wi) {
                count += static_cast<std::uint64_t>(std::popcount(read_u64_le(bm_bytes + wi * 8u)));
            }
            if (count != expected_valid) {
                error = "Supervision map bitmap popcount differs from header valid_pixels";
                return false;
            }
            return true;
        }

        bool compress_packet(const SupervisionMapFormat fmt, const std::uint32_t width,
                             const std::uint32_t height, const std::uint32_t valid_pixels,
                             const std::uint8_t* staged, const std::size_t staged_bytes,
                             const int zstd_level, std::vector<std::uint8_t>& out,
                             std::string& error) {
            if (staged_bytes > std::numeric_limits<std::uint32_t>::max()) {
                error = "Supervision map exceeds 32-bit uncompressed size limit";
                return false;
            }
            auto& tl = thread_zstd();
            ZSTD_CCtx* cctx = tl.compress_ctx();
            if (!cctx) {
                error = "Cannot allocate ZSTD compression context";
                return false;
            }
            const std::size_t rc_lvl = ZSTD_CCtx_setParameter(cctx, ZSTD_c_compressionLevel, zstd_level);
            if (ZSTD_isError(rc_lvl)) {
                error = std::string("ZSTD level error: ") + ZSTD_getErrorName(rc_lvl);
                return false;
            }
            const std::size_t rc_chk = ZSTD_CCtx_setParameter(cctx, ZSTD_c_checksumFlag, 1);
            if (ZSTD_isError(rc_chk)) {
                error = std::string("ZSTD checksum flag error: ") + ZSTD_getErrorName(rc_chk);
                return false;
            }

            const std::size_t bound = ZSTD_compressBound(staged_bytes);
            out.resize(kSupervisionMapHeaderBytes + bound);
            const std::size_t got = ZSTD_compress2(
                cctx, out.data() + kSupervisionMapHeaderBytes, bound, staged, staged_bytes);
            if (ZSTD_isError(got)) {
                error = std::string("ZSTD compress failed: ") + ZSTD_getErrorName(got);
                return false;
            }
            if (got > std::numeric_limits<std::uint32_t>::max()) {
                error = "Compressed supervision map exceeds 32-bit payload limit";
                return false;
            }

            out.resize(kSupervisionMapHeaderBytes + got);
            std::memcpy(out.data(), kSupervisionMapMagic.data(), kSupervisionMapMagic.size());
            write_u32_le(out.data() + 8, width);
            write_u32_le(out.data() + 12, height);
            write_u32_le(out.data() + 16, valid_pixels);
            out[20] = static_cast<std::uint8_t>(fmt);
            out[21] = kCodecZstd;
            out[22] = kTransformSparseWord64Delta1DPlanar;
            out[23] = 0;
            write_u32_le(out.data() + 24, static_cast<std::uint32_t>(staged_bytes));
            write_u32_le(out.data() + 28, static_cast<std::uint32_t>(got));
            return true;
        }

    } // namespace

    bool parse_supervision_map_header(const std::uint8_t* data, const std::size_t size,
                                      SupervisionMapHeader& out_header, std::string& error) {
        if (!data || size < kSupervisionMapHeaderBytes) {
            error = "Truncated supervision map header";
            return false;
        }
        if (std::memcmp(data, kSupervisionMapMagic.data(), kSupervisionMapMagic.size()) != 0) {
            error = "Invalid supervision map magic";
            return false;
        }
        const std::uint32_t w = read_u32_le(data + 8);
        const std::uint32_t h = read_u32_le(data + 12);
        const std::uint32_t valid_pixels = read_u32_le(data + 16);
        const std::uint8_t fmt_raw = data[20];
        const std::uint8_t codec = data[21];
        const std::uint8_t transform = data[22];
        const std::uint8_t reserved = data[23];
        const std::uint32_t uncompressed_bytes = read_u32_le(data + 24);
        const std::uint32_t payload_bytes = read_u32_le(data + 28);

        if (w == 0 || h == 0 || w > kMaxDimension || h > kMaxDimension) {
            error = "Invalid supervision map dimensions";
            return false;
        }
        const std::uint64_t total_px = static_cast<std::uint64_t>(w) * static_cast<std::uint64_t>(h);
        if (total_px > kMaxPixels || valid_pixels > total_px) {
            error = "Supervision map pixel count out of range";
            return false;
        }
        if (fmt_raw != static_cast<std::uint8_t>(SupervisionMapFormat::DepthU16) &&
            fmt_raw != static_cast<std::uint8_t>(SupervisionMapFormat::NormalOct16)) {
            error = "Unsupported supervision map pixel format";
            return false;
        }
        if (codec != kCodecZstd || transform != kTransformSparseWord64Delta1DPlanar || reserved != 0) {
            error = "Unsupported supervision map codec or transform";
            return false;
        }

        const std::uint64_t bm_bytes = ((total_px + 63ULL) / 64ULL) * 8ULL;
        const std::uint64_t expected_uncompressed = bm_bytes + static_cast<std::uint64_t>(valid_pixels) * 2ULL;
        if (expected_uncompressed != static_cast<std::uint64_t>(uncompressed_bytes) || payload_bytes == 0) {
            error = "Corrupt supervision map header sizes";
            return false;
        }

        out_header = SupervisionMapHeader{
            .width = w,
            .height = h,
            .valid_pixels = valid_pixels,
            .uncompressed_bytes = uncompressed_bytes,
            .payload_bytes = payload_bytes,
            .format = static_cast<SupervisionMapFormat>(fmt_raw),
        };
        return true;
    }

    bool probe_supervision_map(const std::filesystem::path& path,
                               SupervisionMapHeader& out_header, std::string& error) {
        std::ifstream file(native_fs::native_path(path), std::ios::binary);
        if (!file) {
            error = "Could not open file " + path_to_utf8(path);
            return false;
        }
        std::array<std::uint8_t, kSupervisionMapHeaderBytes> hdr{};
        if (!file.read(reinterpret_cast<char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()))) {
            error = "Truncated supervision map header: " + path_to_utf8(path);
            return false;
        }
        return parse_supervision_map_header(hdr.data(), hdr.size(), out_header, error);
    }

    bool decode_supervision_depth_u16(const std::uint8_t* data, const std::size_t size,
                                      std::vector<std::uint16_t>& out_u16,
                                      SupervisionMapHeader& out_header, std::string& error) {
        if (!parse_supervision_map_header(data, size, out_header, error)) {
            return false;
        }
        if (out_header.format != SupervisionMapFormat::DepthU16) {
            error = "Expected DepthU16 GSD supervision map";
            return false;
        }
        auto& staged = thread_zstd().scratch;
        ScratchCapGuard cap_guard{staged};
        if (!decompress_payload(data, size, out_header, staged, error)) {
            return false;
        }

        const std::size_t n = static_cast<std::size_t>(out_header.width) * static_cast<std::size_t>(out_header.height);
        const std::size_t words = (n + 63u) / 64u;
        const std::size_t bm_bytes = words * 8u;
        const std::uint8_t* bm = staged.data();
        if (!validate_bitmap_words(bm, words, n, out_header.valid_pixels, error)) {
            return false;
        }

        const std::uint8_t* hi = staged.data() + bm_bytes;
        const std::uint8_t* lo = hi + out_header.valid_pixels;

        out_u16.resize(n);
        std::uint16_t* dst = out_u16.data();
        std::uint32_t k = 0;
        std::uint16_t prev = 0;
        for (std::size_t wi = 0; wi < words; ++wi) {
            std::uint64_t mask = read_u64_le(bm + wi * 8u);
            const std::size_t base = wi * 64u;
            const std::size_t lim = std::min<std::size_t>(64u, n - base);
            std::uint16_t* dp = dst + base;
            if (mask == 0) {
                std::memset(dp, 0, lim * sizeof(std::uint16_t));
            } else if (mask == ~0ULL && lim == 64u) {
                for (std::size_t b = 0; b < 64u; ++b) {
                    const std::uint16_t zz =
                        static_cast<std::uint16_t>((static_cast<std::uint16_t>(hi[k]) << 8) | lo[k]);
                    prev = static_cast<std::uint16_t>(prev + unzigzag16(zz));
                    if (prev == 0u) {
                        error = "Corrupt GSD depth stream decoded zero at valid bit";
                        return false;
                    }
                    dp[b] = prev;
                    ++k;
                }
            } else {
                std::memset(dp, 0, lim * sizeof(std::uint16_t));
                while (mask) {
                    const int bit = std::countr_zero(mask);
                    mask &= mask - 1ULL;
                    const std::uint16_t zz =
                        static_cast<std::uint16_t>((static_cast<std::uint16_t>(hi[k]) << 8) | lo[k]);
                    prev = static_cast<std::uint16_t>(prev + unzigzag16(zz));
                    if (prev == 0u) {
                        error = "Corrupt GSD depth stream decoded zero at valid bit";
                        return false;
                    }
                    dp[bit] = prev;
                    ++k;
                }
            }
        }
        return true;
    }

    bool decode_supervision_normal_oct16_planar(const std::uint8_t* data, const std::size_t size,
                                                std::vector<std::uint8_t>& out_uv_planar,
                                                SupervisionMapHeader& out_header, std::string& error) {
        if (!parse_supervision_map_header(data, size, out_header, error)) {
            return false;
        }
        if (out_header.format != SupervisionMapFormat::NormalOct16) {
            error = "Expected NormalOct16 GSN supervision map";
            return false;
        }
        auto& staged = thread_zstd().scratch;
        ScratchCapGuard cap_guard{staged};
        if (!decompress_payload(data, size, out_header, staged, error)) {
            return false;
        }

        const std::size_t n = static_cast<std::size_t>(out_header.width) * static_cast<std::size_t>(out_header.height);
        const std::size_t words = (n + 63u) / 64u;
        const std::size_t bm_bytes = words * 8u;
        const std::uint8_t* bm = staged.data();
        if (!validate_bitmap_words(bm, words, n, out_header.valid_pixels, error)) {
            return false;
        }

        const std::uint8_t* pu = staged.data() + bm_bytes;
        const std::uint8_t* pv = pu + out_header.valid_pixels;

        out_uv_planar.resize(n * 2u);
        std::uint8_t* dst_u = out_uv_planar.data();
        std::uint8_t* dst_v = dst_u + n;
        std::uint32_t k = 0;
        std::uint8_t prev_u = 127u;
        std::uint8_t prev_v = 127u;
        for (std::size_t wi = 0; wi < words; ++wi) {
            std::uint64_t mask = read_u64_le(bm + wi * 8u);
            const std::size_t base = wi * 64u;
            const std::size_t lim = std::min<std::size_t>(64u, n - base);
            std::uint8_t* du = dst_u + base;
            std::uint8_t* dv = dst_v + base;
            if (mask == 0) {
                std::memset(du, kNormalOct16Invalid, lim);
                std::memset(dv, kNormalOct16Invalid, lim);
            } else if (mask == ~0ULL && lim == 64u) {
                for (std::size_t b = 0; b < 64u; ++b) {
                    prev_u = static_cast<std::uint8_t>(prev_u + unzigzag8(pu[k]));
                    prev_v = static_cast<std::uint8_t>(prev_v + unzigzag8(pv[k]));
                    if (prev_u > kNormalOct16MaxValid || prev_v > kNormalOct16MaxValid) {
                        error = "Corrupt GSN normal stream decoded sentinel at valid bit";
                        return false;
                    }
                    du[b] = prev_u;
                    dv[b] = prev_v;
                    ++k;
                }
            } else {
                std::memset(du, kNormalOct16Invalid, lim);
                std::memset(dv, kNormalOct16Invalid, lim);
                while (mask) {
                    const int bit = std::countr_zero(mask);
                    mask &= mask - 1ULL;
                    prev_u = static_cast<std::uint8_t>(prev_u + unzigzag8(pu[k]));
                    prev_v = static_cast<std::uint8_t>(prev_v + unzigzag8(pv[k]));
                    if (prev_u > kNormalOct16MaxValid || prev_v > kNormalOct16MaxValid) {
                        error = "Corrupt GSN normal stream decoded sentinel at valid bit";
                        return false;
                    }
                    du[bit] = prev_u;
                    dv[bit] = prev_v;
                    ++k;
                }
            }
        }
        return true;
    }

    void decode_normal_oct16_planar_to_rgb_float(const std::uint8_t* uv_planar,
                                                 const std::size_t pixel_count,
                                                 float* out_rgb_hwc_f32) noexcept {
        const std::uint8_t* pu = uv_planar;
        const std::uint8_t* pv = uv_planar + pixel_count;
        for (std::size_t i = 0; i < pixel_count; ++i) {
            const std::uint8_t u8 = pu[i];
            const std::uint8_t v8 = pv[i];
            if (u8 > kNormalOct16MaxValid || v8 > kNormalOct16MaxValid) {
                out_rgb_hwc_f32[i * 3 + 0] = 0.0f;
                out_rgb_hwc_f32[i * 3 + 1] = 0.0f;
                out_rgb_hwc_f32[i * 3 + 2] = 0.0f;
            } else {
                float nx = 0.0f;
                float ny = 0.0f;
                float nz = 0.0f;
                decode_normal_oct16(u8, v8, nx, ny, nz);
                out_rgb_hwc_f32[i * 3 + 0] = nx * 0.5f + 0.5f;
                out_rgb_hwc_f32[i * 3 + 1] = ny * 0.5f + 0.5f;
                out_rgb_hwc_f32[i * 3 + 2] = nz * 0.5f + 0.5f;
            }
        }
    }

    bool encode_supervision_depth_gsd(const std::uint16_t* depth_u16,
                                      const std::uint32_t width, const std::uint32_t height,
                                      std::vector<std::uint8_t>& out_bytes,
                                      std::string& error,
                                      const int zstd_level) {
        const std::uint64_t n = static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height);
        if (!depth_u16 || width == 0 || height == 0 || width > kMaxDimension || height > kMaxDimension || n > kMaxPixels) {
            error = "Invalid depth image dimensions for GSD encoding";
            return false;
        }
        const std::size_t total = static_cast<std::size_t>(n);
        const std::size_t words = (total + 63u) / 64u;
        const std::size_t bm_bytes = words * 8u;
        auto& staged = thread_zstd().scratch;
        ScratchCapGuard cap_guard{staged};
        staged.resize(bm_bytes + total * 2u);

        std::uint8_t* bm = staged.data();
        std::uint32_t nv = 0;
        for (std::size_t wi = 0; wi < words; ++wi) {
            const std::size_t base = wi * 64u;
            const std::size_t lim = std::min<std::size_t>(64u, total - base);
            std::uint64_t mask = 0;
            for (std::size_t b = 0; b < lim; ++b) {
                mask |= static_cast<std::uint64_t>(depth_u16[base + b] != 0u) << b;
            }
            write_u64_le(bm + wi * 8u, mask);
            nv += static_cast<std::uint32_t>(std::popcount(mask));
        }

        std::uint8_t* hi = staged.data() + bm_bytes;
        std::uint8_t* lo = hi + nv;
        std::uint32_t k = 0;
        std::uint16_t prev = 0;
        for (std::size_t wi = 0; wi < words; ++wi) {
            std::uint64_t mask = read_u64_le(bm + wi * 8u);
            const std::size_t base = wi * 64u;
            while (mask) {
                const int bit = std::countr_zero(mask);
                mask &= mask - 1ULL;
                const std::uint16_t v = depth_u16[base + static_cast<std::size_t>(bit)];
                const std::uint16_t zz = zigzag16(static_cast<std::int16_t>(v - prev));
                hi[k] = static_cast<std::uint8_t>(zz >> 8);
                lo[k] = static_cast<std::uint8_t>(zz & 0xFFu);
                prev = v;
                ++k;
            }
        }

        return compress_packet(SupervisionMapFormat::DepthU16, width, height, nv,
                               staged.data(), bm_bytes + static_cast<std::size_t>(nv) * 2u,
                               zstd_level, out_bytes, error);
    }

    bool encode_supervision_normal_gsn(const std::uint8_t* normal_oct16_hw2,
                                       const std::uint32_t width, const std::uint32_t height,
                                       std::vector<std::uint8_t>& out_bytes,
                                       std::string& error,
                                       const int zstd_level) {
        const std::uint64_t n = static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height);
        if (!normal_oct16_hw2 || width == 0 || height == 0 || width > kMaxDimension || height > kMaxDimension || n > kMaxPixels) {
            error = "Invalid normal image dimensions for GSN encoding";
            return false;
        }
        const std::size_t total = static_cast<std::size_t>(n);
        const std::size_t words = (total + 63u) / 64u;
        const std::size_t bm_bytes = words * 8u;
        auto& staged = thread_zstd().scratch;
        ScratchCapGuard cap_guard{staged};
        staged.resize(bm_bytes + total * 2u);

        std::uint8_t* bm = staged.data();
        std::uint32_t nv = 0;
        for (std::size_t wi = 0; wi < words; ++wi) {
            const std::size_t base = wi * 64u;
            const std::size_t lim = std::min<std::size_t>(64u, total - base);
            std::uint64_t mask = 0;
            for (std::size_t b = 0; b < lim; ++b) {
                const std::uint8_t u = normal_oct16_hw2[2u * (base + b)];
                const std::uint8_t v = normal_oct16_hw2[2u * (base + b) + 1u];
                const bool u_inv = (u == kNormalOct16Invalid);
                const bool v_inv = (v == kNormalOct16Invalid);
                if (u_inv != v_inv) {
                    error = "Corrupt half-invalid Oct16 normal sample";
                    return false;
                }
                if (!u_inv) {
                    mask |= (1ULL << b);
                }
            }
            write_u64_le(bm + wi * 8u, mask);
            nv += static_cast<std::uint32_t>(std::popcount(mask));
        }

        std::uint8_t* pu = staged.data() + bm_bytes;
        std::uint8_t* pv = pu + nv;
        std::uint32_t k = 0;
        std::uint8_t prev_u = 127u;
        std::uint8_t prev_v = 127u;
        for (std::size_t wi = 0; wi < words; ++wi) {
            std::uint64_t mask = read_u64_le(bm + wi * 8u);
            const std::size_t base = wi * 64u;
            while (mask) {
                const int bit = std::countr_zero(mask);
                mask &= mask - 1ULL;
                const std::size_t idx = base + static_cast<std::size_t>(bit);
                const std::uint8_t u = normal_oct16_hw2[2u * idx];
                const std::uint8_t v = normal_oct16_hw2[2u * idx + 1u];
                pu[k] = zigzag8(static_cast<std::int8_t>(u - prev_u));
                pv[k] = zigzag8(static_cast<std::int8_t>(v - prev_v));
                prev_u = u;
                prev_v = v;
                ++k;
            }
        }

        return compress_packet(SupervisionMapFormat::NormalOct16, width, height, nv,
                               staged.data(), bm_bytes + static_cast<std::size_t>(nv) * 2u,
                               zstd_level, out_bytes, error);
    }

    bool parse_gsmk_header(const std::uint8_t* data, const std::size_t size,
                           GsmkHeader& out_header, std::string& error) {
        if (!data || size < kGsmkHeaderBytes) {
            error = "Truncated GSMK mask header";
            return false;
        }
        if (std::memcmp(data, kGsmkMagic.data(), kGsmkMagic.size()) != 0) {
            error = "Invalid GSMK mask magic";
            return false;
        }
        const std::uint32_t w = read_u32_le(data + 8);
        const std::uint32_t h = read_u32_le(data + 12);
        if (w == 0u || h == 0u || w > kGsmkMaxDim || h > kGsmkMaxDim ||
            static_cast<std::uint64_t>(w) * static_cast<std::uint64_t>(h) > kGsmkMaxPixels) {
            error = "Invalid GSMK mask dimensions";
            return false;
        }
        out_header = GsmkHeader{.width = w, .height = h};
        return true;
    }

    bool probe_gsmk_mask(const std::filesystem::path& path,
                         GsmkHeader& out_header, std::string& error) {
        std::error_code ec;
        const std::uint64_t file_size = native_fs::file_size(path, ec);
        if (ec) {
            error = "Could not determine GSMK file size for " + path_to_utf8(path);
            return false;
        }
        if (file_size < kGsmkHeaderBytes + 4u || ((file_size - kGsmkHeaderBytes) % 4u) != 0u) {
            error = "Corrupt GSMK mask size: " + path_to_utf8(path);
            return false;
        }
        std::ifstream file(native_fs::native_path(path), std::ios::binary);
        if (!file) {
            error = "Could not open file " + path_to_utf8(path);
            return false;
        }
        std::array<std::uint8_t, kGsmkHeaderBytes> hdr{};
        if (!file.read(reinterpret_cast<char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()))) {
            error = "Truncated GSMK mask header: " + path_to_utf8(path);
            return false;
        }
        return parse_gsmk_header(hdr.data(), hdr.size(), out_header, error);
    }

    bool decode_gsmk_mask_u8(const std::uint8_t* data, const std::size_t size,
                             std::vector<std::uint8_t>& out_u8,
                             GsmkHeader& out_header, std::string& error) {
        if (!data || size < kGsmkHeaderBytes + 4u || ((size - kGsmkHeaderBytes) % 4u) != 0u) {
            error = "Corrupt GSMK mask payload size";
            return false;
        }
        if (!parse_gsmk_header(data, size, out_header, error)) {
            return false;
        }
        const std::size_t total =
            static_cast<std::size_t>(out_header.width) * static_cast<std::size_t>(out_header.height);
        out_u8.resize(total);
        std::uint8_t* dst = out_u8.data();
        const std::size_t n_runs = (size - kGsmkHeaderBytes) / 4u;
        std::size_t pos = 0u;
        for (std::size_t r = 0u; r < n_runs; ++r) {
            const std::uint32_t rec = read_u32_le(data + kGsmkHeaderBytes + r * 4u);
            const std::size_t run = static_cast<std::size_t>(rec >> 8u);
            const std::uint8_t val = static_cast<std::uint8_t>(rec & 0xFFu);
            if (run == 0u || run > total - pos) {
                out_u8.clear();
                error = "Corrupt GSMK RLE stream";
                return false;
            }
            std::memset(dst + pos, val, run);
            pos += run;
        }
        if (pos != total) {
            out_u8.clear();
            error = "Truncated GSMK RLE stream";
            return false;
        }
        return true;
    }

    bool encode_gsmk_mask_u8(const std::uint8_t* mask_u8,
                             const std::uint32_t width, const std::uint32_t height,
                             std::vector<std::uint8_t>& out_bytes,
                             std::string& error) {
        const std::uint64_t n64 = static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height);
        if (!mask_u8 || width == 0u || height == 0u || width > kGsmkMaxDim || height > kGsmkMaxDim ||
            n64 > kGsmkMaxPixels) {
            error = "Invalid mask dimensions for GSMK encoding";
            return false;
        }
        const std::size_t n = static_cast<std::size_t>(n64);
        std::vector<std::uint32_t> runs;
        runs.reserve(std::min<std::size_t>(n, 32768u));
        constexpr std::size_t kMaxRun = 0x00FFFFFFu;
        std::size_t i = 0u;
        while (i < n) {
            const std::uint8_t val = mask_u8[i];
            const std::size_t start = i;
            const std::size_t limit = std::min(n, start + kMaxRun);
            const std::uint64_t pat = static_cast<std::uint64_t>(val) * 0x0101010101010101ULL;
            ++i;
            while (i + 8u <= limit) {
                if (read_u64_le(mask_u8 + i) != pat) {
                    break;
                }
                i += 8u;
            }
            while (i < limit && mask_u8[i] == val) {
                ++i;
            }
            runs.push_back((static_cast<std::uint32_t>(i - start) << 8u) | static_cast<std::uint32_t>(val));
        }
        out_bytes.resize(kGsmkHeaderBytes + runs.size() * sizeof(std::uint32_t));
        std::memcpy(out_bytes.data(), kGsmkMagic.data(), kGsmkMagic.size());
        write_u32_le(out_bytes.data() + 8, width);
        write_u32_le(out_bytes.data() + 12, height);
        if (!runs.empty()) {
            std::memcpy(out_bytes.data() + kGsmkHeaderBytes, runs.data(), runs.size() * sizeof(std::uint32_t));
        }
        return true;
    }

} // namespace geosun::splat::core
