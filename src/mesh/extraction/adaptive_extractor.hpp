/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "mesh/mesh_input.hpp"
#include "mesh/mesh_settings.hpp"
#include "mesh/mesh_types.hpp"

#include <expected>
#include <optional>
#include <stop_token>
#include <string>

namespace geosun::splat::mesh {

    // Extracts a clean raw surface mesh from filtered diffuse Gaussians and cameras using
    // 3DGUT BAND renders, 4-band mask semantics, persistent centroid-subtracted LBVH static
    // occupancy, exact-predicate Delaunay_psm triangulation with bridge-edge capping, and
    // verified MarchingTets extraction. When `out_voxel_size` is non-null, writes the
    // resolved voxel size in scene units.
    [[nodiscard]] std::expected<TriangleMesh, std::string> extract_adaptive_surface(
        const MeshInputScene& scene,
        const SplatMeshSettings& settings,
        const MeshProgressCallback& progress = {},
        std::stop_token stop = {},
        float* out_voxel_size = nullptr);

    // Extracts a surface mesh for a single macro-tile (splats covering core + halo) using an
    // explicit global `forced_voxel_size` and tile-local camera subset. Uses world-origin
    // canonical voxel deduplication, lexicographic canonical point selection, and sorted
    // coordinates before Geogram SOS_LEXICO Delaunay so adjacent halo-padded tiles produce
    // bit-identical crossing tetrahedra and surface triangles across shared cut planes.
    // Returns `std::nullopt` for legitimate empty edge tiles (zero filtered splats, <4 samples,
    // coplanar/degenerate sample cloud, or zero crossing tetrahedra), while propagating real
    // runtime errors (CUDA OOM, I/O errors, Geogram exceptions, cancellation) as `std::unexpected`.
    [[nodiscard]] std::expected<std::optional<TriangleMesh>, std::string> extract_adaptive_surface_for_tile(
        const core::SplatData& tile_splats,
        const MeshInputScene& base_scene,
        const std::vector<std::shared_ptr<core::Camera>>& tile_cameras,
        const SplatMeshSettings& settings,
        float forced_voxel_size,
        bool allow_stream_simplify = false,
        const MeshProgressCallback& progress = {},
        std::stop_token stop = {});

    // Estimates the point-weighted median 3D spatial spacing from flat XYZ coordinates.
    [[nodiscard]] std::expected<float, std::string> estimate_spatial_spacing_xyz(
        const std::vector<float>& means_xyz,
        std::size_t num_splats);

} // namespace geosun::splat::mesh
