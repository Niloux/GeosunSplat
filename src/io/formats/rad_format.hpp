/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/mapped_file.hpp"
#include "core/splat_data.hpp"
#include "io/tile_shard_format.hpp"

#include <glm/glm.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <iosfwd>
#include <memory>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace geosun::splat::io {

    inline constexpr std::uint32_t kRadDefaultPageSplats = 65'536u;
    inline constexpr std::array<char, 8> kRadFileMagic = {'G', 'S', 'R', 'A', 'D', '0', '0', '1'};
    inline constexpr std::array<char, 8> kRadMetaMagic = {'G', 'S', 'R', 'M', '0', '0', '0', '1'};
    inline constexpr std::uint32_t kRadFormatVersion = 2u;

    // 16-byte quantized Gaussian splat record stored inside Zstd-compressed 64K-splat pages.
    // Positions are quantized relative to each page's double3 `origin` (sub-cm precision at km scale).
    // Rotations use 24-bit smallest-3 packing (2-bit largest-component index + three base-161
    // components in [-1/sqrt(2), +1/sqrt(2)] with exact zero at 80; worst-case error <= 1.78 deg).
    struct RadQuantSplat {
        std::uint16_t px = 0;
        std::uint16_t py = 0;
        std::uint16_t pz = 0;
        std::uint8_t sx = 0;
        std::uint8_t sy = 0;
        std::uint8_t sz = 0;
        std::uint8_t r = 0;
        std::uint8_t g = 0;
        std::uint8_t b = 0;
        std::uint8_t a = 0;
        std::uint8_t q0 = 0xF0u; // Identity (1,0,0,0): max_idx=0, c={80,80,80} -> 0x1FD6F0
        std::uint8_t q1 = 0xD6u;
        std::uint8_t q2 = 0x1Fu;
    };
    static_assert(sizeof(RadQuantSplat) == 16u);
    static_assert(std::is_trivially_copyable_v<RadQuantSplat>);

    // 64-byte .rad file header.
    struct RadFileHeader {
        char magic[8] = {'G', 'S', 'R', 'A', 'D', '0', '0', '1'};
        std::uint32_t version = kRadFormatVersion;
        std::uint32_t flags = 0;
        std::uint32_t page_splats = kRadDefaultPageSplats;
        std::uint32_t num_pages = 0;
        std::uint32_t root_page_index = 0;
        std::uint32_t max_lod_level = 0;
        std::uint64_t total_nodes = 0;
        std::uint64_t total_leaves = 0;
        float scene_scale = 1.0f;
        std::uint32_t reserved = 0;
        std::uint64_t page_table_offset = 64u;
    };
    static_assert(sizeof(RadFileHeader) == 64u);
    static_assert(std::is_trivially_copyable_v<RadFileHeader>);

    // 96-byte per-page directory record in .rad.
    struct RadPageHeader {
        std::uint64_t compressed_offset = 0;
        std::uint64_t compressed_bytes = 0;
        std::uint32_t splat_count = 0;
        std::uint32_t lod_level = 0;
        std::uint32_t parent_page = 0xFFFFFFFFu;
        std::uint32_t first_child_page = 0xFFFFFFFFu;
        std::uint32_t child_count = 0;
        std::uint32_t flags = 0;
        double origin[3] = {0.0, 0.0, 0.0};
        float extent[3] = {0.0f, 0.0f, 0.0f};
        float log_scale_min = -10.0f;
        float log_scale_max = 2.0f;
        float geometric_error_m = 0.05f;
        float pad = 0.0f;
    };
    static_assert(sizeof(RadPageHeader) == 96u);
    static_assert(std::is_trivially_copyable_v<RadPageHeader>);

    // 48-byte .rad.meta sidecar header matching core::RadMetaChunkRecord / RadMetaBoundsQ / RadMetaLinksQ.
    struct RadMetaFileHeader {
        char magic[8] = {'G', 'S', 'R', 'M', '0', '0', '0', '1'};
        std::uint32_t version = kRadFormatVersion;
        std::uint32_t page_splats = kRadDefaultPageSplats;
        std::uint64_t node_count = 0;
        std::uint64_t chunk_count = 0;
        std::uint64_t leaf_count = 0;
        std::uint64_t chunks_offset = 48u;
    };
    static_assert(sizeof(RadMetaFileHeader) == 48u);
    static_assert(std::is_trivially_copyable_v<RadMetaFileHeader>);

    struct RadFileDirectory {
        std::filesystem::path rad_path;
        std::filesystem::path meta_path;
        RadFileHeader header{};
        std::vector<RadPageHeader> pages;
    };

    // Quantizes a span of DiffuseSplatRecord into a page header + RadQuantSplat payload.
    // Optional `enclosing_min` / `enclosing_max` expands the quantization AABB to strictly enclose
    // all linked child page boxes for conservative culling and parent-child containment.
    void quantize_rad_page(
        std::span<const DiffuseSplatRecord> src,
        RadPageHeader& page_hdr,
        std::vector<RadQuantSplat>& out_quant,
        const glm::dvec3* enclosing_min = nullptr,
        const glm::dvec3* enclosing_max = nullptr);

    // Dequantizes a RadQuantSplat page back into float32 DiffuseSplatRecord array.
    void dequantize_rad_page(
        const RadPageHeader& page_hdr,
        std::span<const RadQuantSplat> src,
        std::vector<DiffuseSplatRecord>& out_records);

    // Zstd-compresses a quantized page payload.
    [[nodiscard]] std::expected<std::vector<std::uint8_t>, std::string> compress_rad_page(
        std::span<const RadQuantSplat> splats,
        int zstd_level = 3);

    // Zstd-decompresses a page payload into exactly `expected_splats` RadQuantSplat records.
    [[nodiscard]] std::expected<std::vector<RadQuantSplat>, std::string> decompress_rad_page(
        std::span<const std::uint8_t> compressed,
        std::uint32_t expected_splats);

    // Reads only the header + page table of a .rad file (O(num_pages) RAM, < 1 ms).
    [[nodiscard]] std::expected<RadFileDirectory, std::string> read_rad_directory(
        const std::filesystem::path& rad_path);

    // Reads & decompresses a single page from an on-disk .rad file.
    [[nodiscard]] std::expected<std::vector<DiffuseSplatRecord>, std::string> read_rad_page_records(
        const RadFileDirectory& dir,
        std::uint32_t page_index);

    // Reusable per-thread workspace for zero-allocation .rad page decompression & SoA decoding.
    // Owns scratch buffers and a reusable ZSTD_DCtx instance.
    struct RadPageDecodeWorkspace {
        RadPageDecodeWorkspace();
        ~RadPageDecodeWorkspace();

        RadPageDecodeWorkspace(const RadPageDecodeWorkspace&) = delete;
        RadPageDecodeWorkspace& operator=(const RadPageDecodeWorkspace&) = delete;
        RadPageDecodeWorkspace(RadPageDecodeWorkspace&& other) noexcept;
        RadPageDecodeWorkspace& operator=(RadPageDecodeWorkspace&& other) noexcept;

        std::vector<std::uint8_t> compressed_buf;
        std::vector<RadQuantSplat> quant_buf;
        void* zstd_dctx = nullptr;
    };

    // Non-owning SoA float buffers receiving a directly dequantized .rad page.
    struct RadSoaPageView {
        float* means = nullptr;  // [capacity * 3]
        float* sh0 = nullptr;    // [capacity * 3]
        float* scales = nullptr; // [capacity * 3]
        float* rots = nullptr;   // [capacity * 4]
        float* opacs = nullptr;  // [capacity]
        std::uint32_t capacity = 0;
    };

    // Reads & decompresses a single page using an already-open binary stream to avoid per-frame reopens.
    [[nodiscard]] std::expected<std::vector<DiffuseSplatRecord>, std::string> read_rad_page_records(
        const RadFileDirectory& dir,
        std::uint32_t page_index,
        std::ifstream& open_stream);

    // Reads, Zstd-decompresses, and directly dequantizes a single page into caller-owned SoA buffers
    // (such as a pinned host DMA staging slot) using a reusable workspace.
    [[nodiscard]] std::expected<std::uint32_t, std::string> decode_rad_page_to_soa(
        const RadFileDirectory& dir,
        std::uint32_t page_index,
        std::ifstream& open_stream,
        RadPageDecodeWorkspace& ws,
        const RadSoaPageView& out_soa);

    // Memory-maps a .rad.meta sidecar into SplatLodTree::NodeMetaView (zero RAM copy).
    [[nodiscard]] std::expected<core::SplatLodTree::NodeMetaView, std::string> map_rad_meta_sidecar(
        const std::filesystem::path& meta_path);

} // namespace geosun::splat::io
