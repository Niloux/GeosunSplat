/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include <glm/glm.hpp>

namespace geosun::splat::mesh {

    enum class MeshStage : std::uint8_t {
        Loading,
        Extracting,
        Cleaning,
        Tiling,
        Unwrapping,
        Baking,
        Exporting,
    };

    struct TriangleMesh {
        std::vector<glm::vec3> vertices;
        std::vector<glm::uvec3> faces;
        std::vector<glm::vec3> normals;
        std::vector<glm::u8vec3> colors;
        std::vector<glm::vec2> uvs;
        std::vector<std::int32_t> face_page;

        [[nodiscard]] bool empty() const noexcept { return faces.empty(); }

        void clear() noexcept {
            vertices.clear();
            faces.clear();
            normals.clear();
            colors.clear();
            uvs.clear();
            face_page.clear();
        }
    };

    struct MeshProgressEvent {
        MeshStage stage = MeshStage::Loading;
        float percent = 0.0f;
        std::string message;
    };

    using MeshProgressCallback = std::function<void(const MeshProgressEvent&)>;

    struct MeshBuildStats {
        std::size_t input_splats = 0;
        std::size_t filtered_splats = 0;
        std::size_t sample_points = 0;
        std::size_t extracted_vertices = 0;
        std::size_t extracted_faces = 0;
        std::size_t final_vertices = 0;
        std::size_t final_faces = 0;
        std::size_t tile_count = 0;
        std::size_t hlod_node_count = 0;
        std::size_t texture_page_count = 0;
        double elapsed_seconds = 0.0;
    };

    struct MeshBuildResult {
        std::filesystem::path ply_path;
        std::filesystem::path osgb_path;
        std::filesystem::path osgb_dir;
        MeshBuildStats stats;
    };

    // Initializes Geogram exact-predicate runtime state exactly once per process.
    void ensure_geogram_initialized();

} // namespace geosun::splat::mesh
