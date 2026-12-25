/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "mesh/mesh_input.hpp"
#include "mesh/mesh_settings.hpp"
#include "mesh/mesh_types.hpp"

#include <expected>
#include <filesystem>
#include <stop_token>
#include <string>

namespace geosun::splat::mesh {

    // Runs the end-to-end Splat-to-Mesh pipeline from a loaded `MeshInputScene` to `output_path`:
    // - If `settings.from_mesh_path` is non-empty, loads the input PLY mesh and skips M1 extraction.
    // - Otherwise extracts the surface via 3DGUT BAND + exact Delaunay, runs single-pass view
    //   scoring, drops unseen connected patches (>= 16 faces) while recording opened rim edges into
    //   `protected_rim_edges`, and runs `clean_mesh_geometry` without re-closing those rims.
    // - `MeshOutputFormat::Ply`: bakes vertex colors and atomically writes binary PLY, cleanly
    //   skipping HLOD, UV unwrap, PageStore, and atlas baking.
    // - `MeshOutputFormat::Osgb` / `Both`: builds Smart3D quadtree HLOD, unwraps UVs in parallel
    //   (planar-cluster charts + Skyline-BL packing per node), creates an RAII DELETE_ON_CLOSE PageStore beside the
    //   output (`settings.page_scratch_dir` or `output_dir`), bakes occlusion-safe linear-light
    //   SH0-anchored textures, and publishes OSGB payload atomically.
    [[nodiscard]] std::expected<MeshBuildResult, std::string> run_mesh_pipeline(
        const MeshInputScene& scene,
        const std::filesystem::path& output_path,
        const SplatMeshSettings& settings,
        const MeshProgressCallback& progress = {},
        std::stop_token stop = {});

} // namespace geosun::splat::mesh
