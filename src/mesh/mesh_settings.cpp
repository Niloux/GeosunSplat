/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/mesh_settings.hpp"
#include "mesh/mesh_types.hpp"

#ifdef _MSC_VER
#pragma warning(push, 0)
#endif
#include "Delaunay_psm.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

#include <cmath>
#include <mutex>

namespace geosun::splat::mesh {

    namespace {
        std::once_flag g_geogram_init_flag;
    } // namespace

    void ensure_geogram_initialized() {
        std::call_once(g_geogram_init_flag, []() {
            GEO::initialize(GEO::GEOGRAM_INSTALL_NONE);
        });
    }

    SplatMeshSettings SplatMeshSettings::from_preset(const MeshQualityPreset preset) {
        SplatMeshSettings s;
        s.preset = preset;
        switch (preset) {
        case MeshQualityPreset::Fast:
            s.extract_max_width = 1024;
            s.texture_max_width = 1600;
            s.band_pixels = 4.0f;
            s.bisect_iters = 1;
            s.smooth_iters = 1;
            s.leaf_target_faces = 30000;
            s.lod_switch_pixels = 512.0f;
            s.texture_size = 1024;
            s.jpeg_quality = 90;
            break;
        case MeshQualityPreset::Balanced:
            // Matches default member initializers.
            break;
        case MeshQualityPreset::High:
            s.extract_max_width = 2048;
            s.texture_max_width = 0;
            s.band_pixels = 3.0f;
            s.bisect_iters = 3;
            s.smooth_iters = 2;
            s.leaf_target_faces = 60000;
            s.lod_switch_pixels = 1024.0f;
            s.texture_size = 4096;
            s.jpeg_quality = 95;
            break;
        }
        return s;
    }

    std::expected<void, std::string> SplatMeshSettings::validate() const {
        if (!std::isfinite(voxel_size) || voxel_size < 0.0f) {
            return std::unexpected("voxel_size must be finite and >= 0");
        }
        if (!std::isfinite(max_range) || max_range < 0.0f) {
            return std::unexpected("max_range must be finite and >= 0");
        }
        if (!std::isfinite(tile_size) || tile_size < 0.0f) {
            return std::unexpected("tile_size must be finite and >= 0");
        }
        if (!std::isfinite(macro_tile_size) || macro_tile_size < 0.0f) {
            return std::unexpected("macro_tile_size must be finite and >= 0");
        }
        if (!std::isfinite(tile_halo_m) || tile_halo_m < 0.0f) {
            return std::unexpected("tile_halo_m must be finite and >= 0");
        }
        if (!std::isfinite(texel_size) || texel_size < 0.0f) {
            return std::unexpected("texel_size must be finite and >= 0");
        }
        if (extract_max_width < 0) {
            return std::unexpected("extract_max_width must be >= 0");
        }
        if (texture_max_width < 0) {
            return std::unexpected("texture_max_width must be >= 0");
        }
        if (texture_size < 256 || texture_size > 8192 || (texture_size & (texture_size - 1)) != 0) {
            return std::unexpected("texture_size must be a power of 2 in [256, 8192]");
        }
        if (!std::isfinite(band_pixels) || band_pixels <= 0.0f) {
            return std::unexpected("band_pixels must be finite and > 0");
        }
        if (!std::isfinite(iso_level) || iso_level <= 0.0f || iso_level >= 1.0f) {
            return std::unexpected("iso_level must be finite and in (0, 1)");
        }
        if (!std::isfinite(camera_vote_iso) || camera_vote_iso <= 0.0f || camera_vote_iso >= 1.0f) {
            return std::unexpected("camera_vote_iso must be finite and in (0, 1)");
        }
        if (!std::isfinite(deep_weight) || deep_weight <= 0.0f || deep_weight > 1.0f) {
            return std::unexpected("deep_weight must be finite and in (0, 1]");
        }
        if (!std::isfinite(clean_threshold) || clean_threshold <= 0.0f || clean_threshold > 1.0f) {
            return std::unexpected("clean_threshold must be finite and in (0, 1]");
        }
        if (bisect_iters < 0) {
            return std::unexpected("bisect_iters must be >= 0");
        }
        if (max_hole_edges < 0) {
            return std::unexpected("max_hole_edges must be >= 0");
        }
        if (smooth_iters < 0) {
            return std::unexpected("smooth_iters must be >= 0");
        }
        if (!std::isfinite(simplify_error) || simplify_error < 0.0f) {
            return std::unexpected("simplify_error must be finite and >= 0");
        }
        if (leaf_target_faces == 0) {
            return std::unexpected("leaf_target_faces must be > 0");
        }
        if (!std::isfinite(lod_switch_pixels) || lod_switch_pixels <= 0.0f) {
            return std::unexpected("lod_switch_pixels must be finite and > 0");
        }
        if (uv_padding < 0 || uv_padding >= texture_size / 2) {
            return std::unexpected("uv_padding must be in [0, texture_size / 2)");
        }
        if (jpeg_quality < 1 || jpeg_quality > 100) {
            return std::unexpected("jpeg_quality must be in [1, 100]");
        }
        if (!std::isfinite(low_freq_epsilon) || low_freq_epsilon <= 0.0f) {
            return std::unexpected("low_freq_epsilon must be finite and > 0");
        }
        if (!std::isfinite(detail_ratio_min) || detail_ratio_min <= 0.0f) {
            return std::unexpected("detail_ratio_min must be finite and > 0");
        }
        if (!std::isfinite(detail_ratio_max) || detail_ratio_max < detail_ratio_min) {
            return std::unexpected("detail_ratio_max must be finite and >= detail_ratio_min");
        }
        if (osgb_origin.has_value()) {
            const auto& o = *osgb_origin;
            if (!std::isfinite(o.x) || !std::isfinite(o.y) || !std::isfinite(o.z)) {
                return std::unexpected("osgb_origin components must be finite");
            }
        }
        return {};
    }

} // namespace geosun::splat::mesh
