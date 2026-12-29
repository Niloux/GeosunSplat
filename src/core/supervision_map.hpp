/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace geosun::splat::core {

    inline constexpr std::array<std::uint8_t, 8> kSupervisionMapMagic{
        'G', 'S', 'S', 'U', 'P', '0', '1', '\0'};
    inline constexpr std::size_t kSupervisionMapHeaderBytes = 32;
    inline constexpr std::uint8_t kNormalOct16MaxValid = 254u;
    inline constexpr std::uint8_t kNormalOct16Invalid = 255u;

    enum class SupervisionMapFormat : std::uint8_t {
        DepthU16 = 1,
        NormalOct16 = 2,
    };

    struct SupervisionMapHeader {
        std::uint32_t width = 0;
        std::uint32_t height = 0;
        std::uint32_t valid_pixels = 0;
        std::uint32_t uncompressed_bytes = 0;
        std::uint32_t payload_bytes = 0;
        SupervisionMapFormat format = SupervisionMapFormat::DepthU16;
    };

    [[nodiscard]] inline bool is_supervision_map(const std::span<const std::uint8_t> data) noexcept {
        return data.size() >= kSupervisionMapMagic.size() &&
               std::equal(kSupervisionMapMagic.begin(), kSupervisionMapMagic.end(), data.begin());
    }

    // Full-sphere octahedron normal quantization for OpenCV camera space (+Z forward,
    // front-facing normals nz <= 0 centered at (127, 127)). Valid codes in [0, 254]^2;
    // (255, 255) is the "no normal" sentinel.
    inline void encode_normal_oct16(const float nx, const float ny, const float nz,
                                    std::uint8_t& out_u, std::uint8_t& out_v) noexcept {
        const float fz = -nz;
        const float l1 = std::fabs(nx) + std::fabs(ny) + std::fabs(fz);
        if (!std::isfinite(l1) || !(l1 > 0.0f)) {
            out_u = kNormalOct16Invalid;
            out_v = kNormalOct16Invalid;
            return;
        }
        float x = nx / l1;
        float y = ny / l1;
        if (fz < 0.0f) {
            const float sx = (x >= 0.0f) ? 1.0f : -1.0f;
            const float sy = (y >= 0.0f) ? 1.0f : -1.0f;
            const float tx = (1.0f - std::fabs(y)) * sx;
            const float ty = (1.0f - std::fabs(x)) * sy;
            x = tx;
            y = ty;
        }
        const int iu = static_cast<int>(std::floor((x + 1.0f) * 127.0f + 0.5f));
        const int iv = static_cast<int>(std::floor((y + 1.0f) * 127.0f + 0.5f));
        out_u = static_cast<std::uint8_t>(std::clamp(iu, 0, static_cast<int>(kNormalOct16MaxValid)));
        out_v = static_cast<std::uint8_t>(std::clamp(iv, 0, static_cast<int>(kNormalOct16MaxValid)));
    }

    inline void decode_normal_oct16(const std::uint8_t u8, const std::uint8_t v8,
                                    float& nx, float& ny, float& nz) noexcept {
        if (u8 > kNormalOct16MaxValid || v8 > kNormalOct16MaxValid) {
            nx = 0.0f;
            ny = 0.0f;
            nz = 0.0f;
            return;
        }
        float x = static_cast<float>(u8) * (1.0f / 127.0f) - 1.0f;
        float y = static_cast<float>(v8) * (1.0f / 127.0f) - 1.0f;
        const float fz = 1.0f - std::fabs(x) - std::fabs(y);
        if (fz < 0.0f) {
            const float sx = (x >= 0.0f) ? 1.0f : -1.0f;
            const float sy = (y >= 0.0f) ? 1.0f : -1.0f;
            const float tx = (1.0f - std::fabs(y)) * sx;
            const float ty = (1.0f - std::fabs(x)) * sy;
            x = tx;
            y = ty;
        }
        const float inv = 1.0f / std::sqrt(x * x + y * y + fz * fz);
        nx = x * inv;
        ny = y * inv;
        nz = -fz * inv;
    }

    LFS_CORE_API bool parse_supervision_map_header(const std::uint8_t* data, std::size_t size,
                                                   SupervisionMapHeader& out_header,
                                                   std::string& error);

    LFS_CORE_API bool probe_supervision_map(const std::filesystem::path& path,
                                            SupervisionMapHeader& out_header,
                                            std::string& error);

    LFS_CORE_API bool decode_supervision_depth_u16(const std::uint8_t* data, std::size_t size,
                                                   std::vector<std::uint16_t>& out_u16,
                                                   SupervisionMapHeader& out_header,
                                                   std::string& error);

    // Decodes a .gsn NormalOct16 map directly into planar [2, H, W] uint8 (u_plane then v_plane).
    LFS_CORE_API bool decode_supervision_normal_oct16_planar(const std::uint8_t* data,
                                                             std::size_t size,
                                                             std::vector<std::uint8_t>& out_uv_planar,
                                                             SupervisionMapHeader& out_header,
                                                             std::string& error);

    // Converts planar [2, H, W] Oct16 uint8 into HWC float32 RGB in [0, 1] via 0.5 * (n + 1);
    // invalid (255, 255) pixels emit (0, 0, 0).
    LFS_CORE_API void decode_normal_oct16_planar_to_rgb_float(const std::uint8_t* uv_planar,
                                                              std::size_t pixel_count,
                                                              float* out_rgb_hwc_f32) noexcept;

    LFS_CORE_API bool encode_supervision_depth_gsd(const std::uint16_t* depth_u16,
                                                   std::uint32_t width, std::uint32_t height,
                                                   std::vector<std::uint8_t>& out_bytes,
                                                   std::string& error,
                                                   int zstd_level = 1);

    // Encodes interleaved [H, W, 2] uint8 Oct16 normals into a .gsn payload.
    LFS_CORE_API bool encode_supervision_normal_gsn(const std::uint8_t* normal_oct16_hw2,
                                                    std::uint32_t width, std::uint32_t height,
                                                    std::vector<std::uint8_t>& out_bytes,
                                                    std::string& error,
                                                    int zstd_level = 1);

    // Lossless RLE mask format (.gsmk, gsmk_rle_v1) matching upstream GeosunPre:
    // 8-byte magic + LE uint32 width + LE uint32 height + LE uint32 runs ((len << 8) | value).
    inline constexpr std::array<std::uint8_t, 8> kGsmkMagic{
        'G', 'S', 'M', 'K', '\0', '\0', '\0', '\1'};
    inline constexpr std::size_t kGsmkHeaderBytes = 16;
    inline constexpr std::uint32_t kGsmkMaxDim = 65536u;
    inline constexpr std::uint64_t kGsmkMaxPixels = 1ULL << 30;

    struct GsmkHeader {
        std::uint32_t width = 0;
        std::uint32_t height = 0;
    };

    [[nodiscard]] inline bool is_gsmk_mask(const std::span<const std::uint8_t> data) noexcept {
        return data.size() >= kGsmkMagic.size() &&
               std::equal(kGsmkMagic.begin(), kGsmkMagic.end(), data.begin());
    }

    LFS_CORE_API bool parse_gsmk_header(const std::uint8_t* data, std::size_t size,
                                        GsmkHeader& out_header, std::string& error);

    LFS_CORE_API bool probe_gsmk_mask(const std::filesystem::path& path,
                                      GsmkHeader& out_header, std::string& error);

    LFS_CORE_API bool decode_gsmk_mask_u8(const std::uint8_t* data, std::size_t size,
                                          std::vector<std::uint8_t>& out_u8,
                                          GsmkHeader& out_header, std::string& error);

    LFS_CORE_API bool encode_gsmk_mask_u8(const std::uint8_t* mask_u8,
                                          std::uint32_t width, std::uint32_t height,
                                          std::vector<std::uint8_t>& out_bytes,
                                          std::string& error);

} // namespace geosun::splat::core
