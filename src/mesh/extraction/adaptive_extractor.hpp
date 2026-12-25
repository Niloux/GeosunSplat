/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "mesh/mesh_input.hpp"
#include "mesh/mesh_settings.hpp"
#include "mesh/mesh_types.hpp"

#include <expected>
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

} // namespace geosun::splat::mesh
