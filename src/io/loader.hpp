/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/tensor.hpp"
#include "io/error.hpp"
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

// Forward declarations only - hide implementation details
namespace geosun::splat::core {
    class Camera;
    class SplatData;
    struct PointCloud;
} // namespace geosun::splat::core

namespace geosun::splat::io {

    // Import types from geosun::splat::core for convenience
    using geosun::splat::core::PointCloud;
    using geosun::splat::core::SplatData;
    using geosun::splat::core::Tensor;

    // Progress callback type
    using ProgressCallback = std::function<void(float percentage, const std::string& message)>;
    using CancelCallback = std::function<bool()>;

    // Public types that clients need
    struct LoadOptions {
        int resize_factor = -1;
        int max_width = 0;
        std::string images_folder = "images";
        int min_track_length = 0;
        bool validate_only = false;
        // Sidecars are opt-in so dataset loading does not inspect or cache
        // auxiliary folders that the active training configuration will not use.
        bool load_masks = false;
        bool load_depths = false;
        bool load_normals = false;
        // Export needs every splat, including the leaves of a streamed RAD.
        // Other formats already load their complete payload.
        bool full_detail = false;
        ProgressCallback progress = nullptr;
        CancelCallback cancel_requested = nullptr;
    };

    class LoadCancelledError : public std::runtime_error {
    public:
        using std::runtime_error::runtime_error;
    };

    [[nodiscard]] inline bool is_load_cancel_requested(const LoadOptions& options) {
        return options.cancel_requested && options.cancel_requested();
    }

    inline void throw_if_load_cancel_requested(const LoadOptions& options,
                                               std::string_view message = "Load cancelled") {
        if (is_load_cancel_requested(options)) {
            throw LoadCancelledError(std::string(message));
        }
    }

    struct LoadedScene {
        std::vector<std::shared_ptr<geosun::splat::core::Camera>> cameras;
        std::shared_ptr<PointCloud> point_cloud;
    };

    struct LoadResult {
        std::variant<std::shared_ptr<SplatData>, LoadedScene> data;
        Tensor scene_center;
        bool images_have_alpha = false;
        std::string loader_used;
        std::chrono::milliseconds load_time{0};
        std::vector<std::string> warnings;
    };

    /**
     * @brief Main loader interface - the ONLY public API for the loader module
     *
     * This class provides a clean facade over all loading functionality.
     * All implementation details are hidden behind this interface.
     */
    class LFS_IO_API Loader {
    public:
        /**
         * @brief Create a loader instance
         */
        static std::unique_ptr<Loader> create();

        /**
         * @brief Load data from any supported format
         * @param path File or directory to load
         * @param options Loading options
         * @return LoadResult on success, Error on failure (path not found, invalid dataset, etc.)
         */
        [[nodiscard]] virtual Result<LoadResult> load(
            const std::filesystem::path& path,
            const LoadOptions& options = {}) = 0;

        virtual ~Loader() = default;
    };

    // PLY point cloud utilities

    /// Check if PLY contains Gaussian splat properties (opacity, scaling, rotation)
    /// Returns false for simple point clouds (xyz + colors only)
    LFS_IO_API bool is_gaussian_splat_ply(const std::filesystem::path& filepath);

    /// Load PLY as simple point cloud (xyz + optional colors and normals)
    /// Use this for PLY files that are NOT Gaussian splats
    LFS_IO_API std::expected<PointCloud, std::string> load_ply_point_cloud(const std::filesystem::path& filepath,
                                                                           const LoadOptions& options = {});

} // namespace geosun::splat::io
