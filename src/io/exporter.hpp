/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/point_cloud.hpp"
#include "core/provenance.hpp"
#include "core/splat_data.hpp"
#include "io/error.hpp"
#include "io/export_progress.hpp"
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace geosun::splat::io {

    using geosun::splat::core::PointCloud;
    using geosun::splat::core::SplatData;

    // ============================================================================
    // PLY Export
    // ============================================================================

    struct PlySaveOptions {
        std::filesystem::path output_path;
        bool binary = true;
        bool async = false;
        ExportProgressCallback progress_callback = nullptr;
        std::optional<core::ProvenanceStamp> provenance{}; // always written to the format's metadata slot; caller chooses full vs minimal, writers fall back to minimal
    };

    /**
     * @brief Save SplatData to PLY file
     * @return Result<void> - success or Error with details
     * @note When async=true, returns immediately. Use returned future to check result.
     */
    [[nodiscard]] LFS_IO_API Result<void> save_ply(const SplatData& splat_data, const PlySaveOptions& options);
    [[nodiscard]] LFS_IO_API Result<void> save_ply(const PointCloud& point_cloud, const PlySaveOptions& options);

    LFS_IO_API std::vector<std::string> get_ply_attribute_names(const SplatData& splat_data);

    // ============================================================================
    // SOG Export (SuperSplat format)
    // ============================================================================

    struct SogSaveOptions {
        std::filesystem::path output_path;
        int kmeans_iterations = 10;
        bool use_gpu = true;
        ExportProgressCallback progress_callback = nullptr;
        std::optional<core::ProvenanceStamp> provenance{}; // always written to the format's metadata slot; caller chooses full vs minimal, writers fall back to minimal
    };

    /**
     * @brief Save SplatData to SOG (SuperSplat) format
     * @return Result<void> - success or Error with details (disk space, encoding, archive errors)
     */
    [[nodiscard]] LFS_IO_API Result<void> save_sog(const SplatData& splat_data, const SogSaveOptions& options);

} // namespace geosun::splat::io
