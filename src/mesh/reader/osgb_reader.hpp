/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <glm/glm.hpp>

namespace geosun::splat::mesh {

    enum class OsgbTextureFormat : std::uint8_t {
        Rgba8 = 0,
        Bc1 = 1,
        Bc3 = 2,
    };

    struct OsgbMipLevel {
        std::uint32_t width = 0;
        std::uint32_t height = 0;
        std::uint32_t row_pitch = 0;
        std::size_t byte_offset = 0;
        std::size_t byte_size = 0;
    };

    struct OsgbTexturePayload {
        OsgbTextureFormat format = OsgbTextureFormat::Rgba8;
        std::uint32_t width = 0;
        std::uint32_t height = 0;
        std::vector<OsgbMipLevel> mips;
        std::vector<std::uint8_t> bytes;
        std::string source_name;
    };

    struct OsgbDrawBatch {
        glm::dmat4 world_transform{1.0};
        glm::dvec3 local_origin{0.0};
        std::vector<glm::vec3> positions;
        std::vector<glm::vec3> normals;
        std::vector<glm::vec2> uvs;
        std::vector<glm::u8vec4> colors;
        std::vector<std::uint32_t> indices;
        int texture_index = -1;
        bool has_vertex_colors = false;
        glm::dvec3 world_aabb_min{0.0};
        glm::dvec3 world_aabb_max{0.0};
    };

    enum class OsgbRangeMode : std::uint8_t {
        DistanceFromEye = 0,
        PixelSizeOnScreen = 1,
    };

    struct OsgbExternalChild {
        std::filesystem::path file_path;
        float range_min = 0.0f;
        float range_max = 0.0f;
    };

    struct OsgbPagedLodInfo {
        glm::dmat4 world_transform{1.0};
        glm::dvec3 world_center{0.0};
        double world_radius = 0.0;
        OsgbRangeMode range_mode = OsgbRangeMode::PixelSizeOnScreen;
        bool has_inline_range = false;
        float inline_range_min = 0.0f;
        float inline_range_max = 0.0f;
        std::vector<OsgbExternalChild> external_children;
    };

    struct OsgbParsedTile {
        std::uint32_t osg_version = 0;
        std::vector<OsgbTexturePayload> textures;
        std::vector<OsgbDrawBatch> batches;
        std::vector<OsgbPagedLodInfo> paged_lods;
        glm::dvec3 world_aabb_min{0.0};
        glm::dvec3 world_aabb_max{0.0};
        bool has_bounds = false;
    };

    struct OsgbMetadataXml {
        std::string srs;
        std::optional<glm::dvec3> srs_origin;
    };

    struct OsgbRootEntry {
        std::filesystem::path file_path;
        glm::dvec3 world_center{0.0};
        double world_radius = 0.0;
        bool has_sphere = false;
        OsgbRangeMode range_mode = OsgbRangeMode::PixelSizeOnScreen;
        float range_min = 0.0f;
        float range_max = std::numeric_limits<float>::max();
    };

    struct OsgbRootManifest {
        std::filesystem::path source_path;
        std::filesystem::path root_dir;
        std::optional<OsgbMetadataXml> metadata;
        std::vector<OsgbRootEntry> roots;
    };

    // Returns false for COLMAP/SceneBundle directories containing `scene.dat`, `sparse/`,
    // `colmap/`, `transforms*.json`, or `images/`; returns true for directories containing
    // `Model.osgb`, `Data/*/*.osgb`, or direct `*.osgb` files.
    [[nodiscard]] bool is_osgb_directory(const std::filesystem::path& dir);

    // Parses an OSGB `metadata.xml` (`<SRS>` and optional `<SRSOrigin>x,y,z</SRSOrigin>`).
    [[nodiscard]] std::expected<OsgbMetadataXml, std::string> parse_osgb_metadata_xml(
        const std::filesystem::path& xml_path);

    // Opens an OSGB root directory or `.osgb` file, parses optional `metadata.xml`, and
    // collects root tile entries (expanding `Model.osgb` or synthesizing roots from `Data/*/*.osgb`).
    [[nodiscard]] std::expected<OsgbRootManifest, std::string> open_osgb_root(
        const std::filesystem::path& path);

    // Parses a single OSG binary `.osgb` tile (versions 80..115, optional binary brackets,
    // zlib/gzip compression capped at 512 MiB, Rgba8 and DXT1/DXT5 BC1/BC3 textures with mipmaps).
    [[nodiscard]] std::expected<OsgbParsedTile, std::string> read_osgb_tile(
        const std::filesystem::path& osgb_path);

} // namespace geosun::splat::mesh
