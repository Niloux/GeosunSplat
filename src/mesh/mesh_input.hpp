/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "io/scene_bundle.hpp"
#include "mesh/mesh_settings.hpp"

#include <array>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <glm/glm.hpp>

namespace geosun::splat::mesh {

    struct MeshInputScene {
        std::unique_ptr<core::SplatData> model;
        std::vector<std::shared_ptr<core::Camera>> cameras;
        std::optional<std::array<float, 6>> roi_cropbox;
        std::optional<std::array<float, 3>> roi_cropbox_rotation; // Euler XYZ degrees about box center
        core::param::MaskMode mask_mode = core::param::MaskMode::None;
        bool has_masks = false;
        bool has_solid_mask_band = false;
        bool has_rolling_shutter = false;
        glm::dvec3 world_origin{0.0};
        std::filesystem::path model_path;
        std::filesystem::path data_path;
        std::shared_ptr<const io::SceneBundle> scene_bundle;
        // When set, `model` may be null and `run_mesh_pipeline` streams diffuse SH0 splats
        // per macro-tile directly from `tiles_manifest.json` or an out-of-core `.ply` bucketizer
        // without ever materializing the full splat cloud in VRAM.
        std::optional<std::filesystem::path> tile_manifest_path;
        bool defer_monolithic_model_load = false;
        std::size_t probed_input_splats = 0;
    };

    // Loads dataset metadata, native-resolution cameras (resize_factor = 1, max_width = 0),
    // rolling shutter parameters, roi_cropbox, and mask policy for an already-loaded model.
    // When delivery_mode is true, scene.dat is mandatory.
    [[nodiscard]] std::expected<MeshInputScene, std::string> load_mesh_dataset_for_model(
        std::unique_ptr<core::SplatData> model,
        const std::filesystem::path& model_path,
        const std::filesystem::path& data_path,
        const SplatMeshSettings& settings,
        bool delivery_mode);

    // Loads a trained .ply/.sog model and dataset metadata without instantiating Trainer.
    // When delivery_mode is true, scene.dat is mandatory. Always forces resize_factor = 1
    // and probes native camera dimensions cleanly.
    [[nodiscard]] std::expected<MeshInputScene, std::string> load_mesh_input(
        const std::filesystem::path& model_path,
        const std::filesystem::path& data_path,
        const SplatMeshSettings& settings,
        bool delivery_mode);

    // Produces a filtered diffuse-only SH0 CUDA SplatData copy excluding opacity <= 1/255,
    // non-finite parameters, soft-deleted rows, points outside the rotated roi_cropbox,
    // and points beyond max_range (meters) from the nearest active camera (e.g. skybox_shell).
    [[nodiscard]] std::expected<core::SplatData, std::string> filter_splats_for_mesh(
        const core::SplatData& splats,
        const MeshInputScene& scene,
        float max_range);

} // namespace geosun::splat::mesh
