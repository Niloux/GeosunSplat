/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/error.hpp"
#include "core/parameters.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>

#include <glm/glm.hpp>

namespace geosun::splat::mesh {

    enum class MeshOutputFormat : std::uint8_t {
        Osgb,
        Ply,
        Both,
    };

    enum class MeshQualityPreset : std::uint8_t {
        Fast,
        Balanced,
        High,
    };

    enum class MeshTiledStreamingMode : std::uint8_t {
        Auto = 0,
        Force = 1,
        Disabled = 2,
    };

    struct SplatMeshSettings {
        MeshOutputFormat format = MeshOutputFormat::Osgb;
        MeshQualityPreset preset = MeshQualityPreset::Balanced;

        // Input filtering and 4-band semantic mask policy.
        core::param::MaskMode mask_mode = core::param::MaskMode::SegmentAndIgnore;
        bool auto_mask_mode = true;
        bool respect_roi_cropbox = true;

        // Image resolution caps (0 = full native resolution).
        int extract_max_width = 1280;
        int texture_max_width = 2048;

        // Adaptive BAND extraction and Delaunay surface reconstruction.
        float voxel_size = 0.0f;      // 0 = auto-derive from spatial splat spacing
        float max_range = 0.0f;       // 0 = unlimited distance from nearest camera
        float band_pixels = 4.0f;     // shell band thickness in pixels
        float iso_level = 0.4f;       // MarchingTets surface extraction isosurface threshold in (0, 1)
        float camera_vote_iso = 0.5f; // visibility / carve / unknown occupancy voting threshold in (0, 1)
        float deep_weight = 0.01f;    // occluded behind-surface vote weight in (0, 1]
        float clean_threshold = 0.2f; // free-space carving threshold in (0, 1]
        int bisect_iters = 1;

        // Geometry cleanup and simplification.
        bool fill_small_holes = true;
        int max_hole_edges = 64;
        bool smooth_surface = true;
        int smooth_iters = 2;
        float simplify_error = 0.0f;  // world-space deviation (m); 0 = auto from voxel_size
        std::size_t target_faces = 0; // 0 = no additional hard face-count cap

        // Quadtree HLOD tiling and two-phase out-of-core tiled streaming.
        float tile_size = 0.0f; // 0 = auto-derive leaf tile edge length (meters)
        std::size_t leaf_target_faces = 45000;
        float lod_switch_pixels = 768.0f;
        MeshTiledStreamingMode tiled_streaming = MeshTiledStreamingMode::Auto;
        float macro_tile_size = 0.0f; // 0 = auto-derive (200-250 m aligned to leaf grid)
        float tile_halo_m = 0.0f;     // 0 = auto-derive (15-25 m halo for watertight boundaries)
        bool add_lod_skirts = true;   // inward-oriented anti-crack skirts along macro-tile cuts

        // UV unwrap and occlusion-safe linear-light ratio-anchored baking.
        float texel_size = 0.0f; // 0 = auto-derive
        int texture_size = 2048; // power of 2 in [256, 8192]
        int uv_padding = 8;
        int jpeg_quality = 95;
        bool sharpen_textures = true;
        float low_freq_epsilon = 0.02f;
        float detail_ratio_min = 0.25f;
        float detail_ratio_max = 4.0f;
        std::filesystem::path page_scratch_dir;

        // OSGB export metadata (SRSOrigin is never subtracted from vertices).
        bool osgb_write_metadata = true;
        std::string osgb_srs = "ENU:0,0";
        std::optional<glm::dvec3> osgb_origin;

        // Optional existing mesh PLY to skip surface extraction.
        std::filesystem::path from_mesh_path;

        [[nodiscard]] static SplatMeshSettings from_preset(MeshQualityPreset preset);
        [[nodiscard]] std::expected<void, std::string> validate() const;
    };

    // Resolves the world-space QEM geometric error budget (meters) shared by streaming
    // pre-simplification and Stage 2 global world-error simplification.
    [[nodiscard]] inline float resolve_simplify_world_error(
        const SplatMeshSettings& settings,
        const float voxel_size) noexcept {
        if (settings.simplify_error > 0.0f) {
            return settings.simplify_error;
        }
        const float auto_err_factor =
            (settings.preset == MeshQualityPreset::Fast)
                ? 1.25f
                : ((settings.preset == MeshQualityPreset::High) ? 0.6f : 0.9f);
        return auto_err_factor * voxel_size;
    }

} // namespace geosun::splat::mesh
