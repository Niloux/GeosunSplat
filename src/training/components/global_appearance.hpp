/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "training/components/background_sh.hpp"
#include "training/components/bilateral_grid.hpp"
#include "training/components/camera_veiling_glare.hpp"
#include "training/components/ppisp.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace geosun::splat::training {

    struct GlobalDepthBounds {
        float log_lo = 0.0f;
        float log_hi = 0.0f;
        float max_d = 0.0f;
    };

    struct FrozenAppearanceInstance {
        std::unique_ptr<PPISP> ppisp;
        std::unique_ptr<BackgroundSH> background_sh;
        std::unique_ptr<BilateralGrid> bilateral_grid;              // compact [M, 9, L, H, W]
        std::unique_ptr<BilateralGrid> camera_light_grid;           // compact [K_cam, 9, L, H, W] + optional [M] gates
        std::unordered_map<int, int> camera_light_slot_map;         // local camera_id -> 0..K_cam-1
        std::optional<GlobalDepthBounds> global_depth_bounds;
        std::unique_ptr<CameraVeilingGlare> camera_veiling_glare;   // compact [K_cam, 3, H, W]
        std::unordered_map<int, int> frame_uid_to_compact_slot;     // local cam uid -> 0..M-1
    };

    struct GlobalAppearanceBundle {
        static constexpr uint32_t kVersion = 2u;
        static constexpr uint32_t kFlagHasPpisp = 1u << 0;
        static constexpr uint32_t kFlagHasBackgroundSh = 1u << 1;
        static constexpr uint32_t kFlagBackgroundClosedBlack = 1u << 2;
        static constexpr uint32_t kFlagHasBilateralGrid = 1u << 3;
        static constexpr uint32_t kFlagHasCameraLightGrid = 1u << 4;
        static constexpr uint32_t kFlagHasCameraVeilingGlare = 1u << 5;
        static constexpr uint32_t kFlagBilateralLinearLight = 1u << 6;

        bool has_ppisp = false;
        bool has_background_sh = false;
        bool background_closed_black = false;
        bool has_bilateral_grid = false;
        bool has_camera_light_grid = false;
        bool has_camera_veiling_glare = false;
        bool bilateral_linear_light = false;

        // Maps Stage-1 PPISP frame UID -> normalized image name (e.g. "cam0/0001.jpg").
        std::unordered_map<int, std::string> ppisp_uid_to_name;
        // Raw serialized PPISP & BackgroundSH streams (decoupled from CUDA device until instantiated).
        std::vector<uint8_t> ppisp_blob;
        std::vector<uint8_t> background_sh_blob;

        // BilateralGrid metadata & FP16 slices (populated by load()).
        int bilateral_grid_w = 0;
        int bilateral_grid_h = 0;
        int bilateral_grid_l = 0;
        int bilateral_grid_channels = 0;
        std::vector<std::string> bilateral_frame_names; // sorted normalized names
        std::vector<uint16_t> bilateral_slices_fp16;    // [num_frames * C * L * H * W]

        // CameraLightGrid metadata & FP32 slices + per-frame gates.
        int camera_light_grid_w = 0;
        int camera_light_grid_h = 0;
        int camera_light_grid_l = 0;
        int camera_light_grid_channels = 0;
        GlobalDepthBounds global_depth_bounds{};
        std::vector<int> camera_light_camera_ids; // sorted Stage-1 camera_ids
        std::vector<float> camera_light_slices_fp32;
        std::vector<std::pair<std::string, float>> camera_light_frame_gates; // sorted by normalized name

        // CameraVeilingGlare metadata & FP32 slices.
        int glare_height = 0;
        int glare_width = 0;
        std::vector<int> glare_camera_ids; // sorted Stage-1 camera_ids
        std::vector<float> glare_slices_fp32;

        struct LocalCameraMapping {
            int uid = -1;
            int camera_id = -1;
            std::string image_name;
        };

        // Streams the complete Stage-1 appearance stack directly to disk atomically (v2 format).
        // BilateralGrid slices are converted slice-by-slice to IEEE-754 FP16 (with shared_offset_
        // folded in) for O(1) extra host RAM even on 20,000+ camera datasets.
        [[nodiscard]] static std::expected<void, std::string> capture_and_save_atomic(
            const std::filesystem::path& path,
            const PPISP* ppisp,
            const std::vector<LocalCameraMapping>& stage1_cameras,
            const BackgroundSH* background_sh,
            const BilateralGrid* bilateral_grid = nullptr,
            const BilateralGrid* camera_light_grid = nullptr,
            const std::unordered_map<int, int>& camera_light_slot_map = {},
            const std::optional<GlobalDepthBounds>& global_depth_bounds = std::nullopt,
            const CameraVeilingGlare* camera_veiling_glare = nullptr);

        // Streams a v2 bundle from disk, verifies its FNV-1a 64-bit checksum end-to-end before
        // constructing any CUDA objects, and retains ONLY the compact slices matching `local_cameras`.
        [[nodiscard]] static std::expected<FrozenAppearanceInstance, std::string> load_frozen_for_cameras(
            const std::filesystem::path& path,
            const std::vector<LocalCameraMapping>& local_cameras,
            int total_iterations,
            bool require_ppisp,
            bool require_bilateral,
            bool require_skybox,
            bool allow_missing_frames = false);

        // Streams a v2 bundle in O(1) extra RAM, verifies its FNV-1a 64-bit checksum, and returns
        // the BackgroundSH (or nullptr if the bundle has no BackgroundSH section).
        [[nodiscard]] static std::expected<std::unique_ptr<BackgroundSH>, std::string> load_background_sh_only(
            const std::filesystem::path& path,
            const BackgroundSHConfig& config = {});

        // In-memory capture / save / load (convenient for tests and metadata inspection).
        [[nodiscard]] static std::expected<GlobalAppearanceBundle, std::string> capture(
            const PPISP* ppisp,
            const std::vector<std::pair<int, std::string>>& ppisp_uid_names,
            const BackgroundSH* background_sh);

        [[nodiscard]] std::expected<void, std::string> save_atomic(
            const std::filesystem::path& path) const;

        [[nodiscard]] static std::expected<GlobalAppearanceBundle, std::string> load(
            const std::filesystem::path& path);

        // Instantiates a PPISP initialized from `ppisp_blob` and remaps its frame UIDs so every
        // `(local_uid, image_name)` in `local_cameras` resolves to the exact Stage-1 frame learned
        // for `image_name`. Returns an error if a local camera's image_name is missing from the bundle
        // (unless `allow_missing_frames` is true).
        [[nodiscard]] std::expected<std::unique_ptr<PPISP>, std::string> instantiate_ppisp_for_cameras(
            int total_iterations,
            const std::vector<std::pair<int, std::string>>& local_uid_names,
            bool allow_missing_frames = false) const;

        // Instantiates a PPISP initialized from `ppisp_blob`, remapping both frame UIDs and
        // local physical `camera_id`s when a partition dataset renumbers camera IDs.
        [[nodiscard]] std::expected<std::unique_ptr<PPISP>, std::string> instantiate_ppisp_for_cameras(
            int total_iterations,
            const std::vector<LocalCameraMapping>& local_cameras,
            bool allow_missing_frames = false) const;

        // Instantiates a BackgroundSH adopted from `background_sh_blob` (preserving closed_black).
        [[nodiscard]] std::expected<std::unique_ptr<BackgroundSH>, std::string> instantiate_background_sh(
            const BackgroundSHConfig& config = {}) const;
    };

} // namespace geosun::splat::training
