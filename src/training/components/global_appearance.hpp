/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "training/components/background_sh.hpp"
#include "training/components/ppisp.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace geosun::splat::training {

    struct GlobalAppearanceBundle {
        static constexpr uint32_t kVersion = 1u;
        static constexpr uint32_t kFlagHasPpisp = 1u << 0;
        static constexpr uint32_t kFlagHasBackgroundSh = 1u << 1;
        static constexpr uint32_t kFlagBackgroundClosedBlack = 1u << 2;

        bool has_ppisp = false;
        bool has_background_sh = false;
        bool background_closed_black = false;

        // Maps Stage-1 PPISP frame UID -> normalized image name (e.g. "cam0/0001.jpg").
        std::unordered_map<int, std::string> ppisp_uid_to_name;
        // Raw serialized PPISP & BackgroundSH streams (decoupled from CUDA device until instantiated).
        std::vector<uint8_t> ppisp_blob;
        std::vector<uint8_t> background_sh_blob;

        [[nodiscard]] static std::expected<GlobalAppearanceBundle, std::string> capture(
            const PPISP* ppisp,
            const std::vector<std::pair<int, std::string>>& ppisp_uid_names,
            const BackgroundSH* background_sh);

        [[nodiscard]] std::expected<void, std::string> save_atomic(
            const std::filesystem::path& path) const;

        [[nodiscard]] static std::expected<GlobalAppearanceBundle, std::string> load(
            const std::filesystem::path& path);

        struct LocalCameraMapping {
            int uid = -1;
            int camera_id = -1;
            std::string image_name;
        };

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
