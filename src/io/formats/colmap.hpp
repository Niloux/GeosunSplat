/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "core/point_cloud.hpp"
#include "core/tensor.hpp"
#include "io/error.hpp"
#include "io/loader.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <glm/glm.hpp>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace geosun::splat::io {

    // Import types from geosun::splat::core for convenience
    using geosun::splat::core::Camera;
    using geosun::splat::core::DataType;
    using geosun::splat::core::Device;
    using geosun::splat::core::PointCloud;
    using geosun::splat::core::Tensor;

    struct ColmapPointCloudLoadStats {
        PointCloud point_cloud;
        std::size_t total_points = 0;
        std::size_t points_after_filtering = 0;
        bool track_filter_applied = false;
    };

    constexpr uint64_t INVALID_POINT3D_ID = std::numeric_limits<uint64_t>::max();

    struct ImagePoint2D {
        double x = 0.0;
        double y = 0.0;
        uint64_t point3D_id = INVALID_POINT3D_ID;
    };

    struct ImageData {
        uint32_t image_id = 0;
        uint32_t camera_id = 0;
        std::string name;
        std::vector<float> qvec = {1.0f, 0.0f, 0.0f, 0.0f};
        std::vector<float> tvec = {0.0f, 0.0f, 0.0f};
        std::vector<ImagePoint2D> points2D;
    };

    struct Point3DTrackElement {
        uint32_t image_id = 0;
        uint32_t point2D_idx = 0;
    };

    struct Point3DData {
        uint64_t point3D_id = 0;
        double xyz[3] = {0.0, 0.0, 0.0};
        uint8_t color[3] = {255, 255, 255};
        double error = 0.0;
        size_t track_count = 0;
        std::vector<Point3DTrackElement> track;
    };

    // `records` are filled only by read_colmap_cameras_and_images when SfM
    // observations require the points, then consumed (and cleared) by the first
    // point-cloud read. `views` holds each image's centre and focal in pixels by
    // image id; the point-cloud reads clamp unresolved point depths with them.
    struct ColmapPointCloudRecords {
        std::vector<Point3DData> records;
        std::vector<Diagnostic> warnings;
        bool loaded = false;
        std::unordered_map<uint32_t, std::array<double, 4>> views;
    };

    Result<LoadOutcome<std::vector<ImageData>>> read_colmap_images_binary(
        const std::filesystem::path& file_path,
        const LoadOptions& options = {});

    Result<LoadOutcome<std::vector<Point3DData>>> read_colmap_point3D_binary_records(
        const std::filesystem::path& file_path,
        const LoadOptions& options = {});

    // Camera data structure used for intermediate loading before Camera creation
    struct CameraData {
        // Static data loaded from COLMAP/transforms
        uint32_t _camera_ID = 0;
        Tensor _R;
        Tensor _T;
        float _focal_x = 0.f;
        float _focal_y = 0.f;
        float _center_x = 0.f;
        float _center_y = 0.f;
        std::string _image_name;
        std::filesystem::path _image_path;
        // Explicit transforms.json mask_path, resolved against the JSON directory.
        std::filesystem::path _mask_path;
        bool _has_image = true;
        geosun::splat::core::CameraModelType _camera_model_type = geosun::splat::core::CameraModelType::PINHOLE;
        int _width = 0;
        int _height = 0;
        Tensor _radial_distortion;
        Tensor _tangential_distortion;

        // Default constructor - tensors will be assigned later
        CameraData() = default;

        // Explicitly defaulted copy/move to ensure tensor semantics are preserved
        CameraData(const CameraData&) = default;
        CameraData(CameraData&&) = default;
        CameraData& operator=(const CameraData&) = default;
        CameraData& operator=(CameraData&&) = default;
    };

    /**
     * @brief Read COLMAP cameras and images
     * @param base Base directory containing COLMAP data
     * @param images_folder Folder containing images (default: "images")
     * @return Result containing tuple of (vector of Camera, scene_center tensor [3])
     */
    Result<LoadOutcome<std::tuple<std::vector<std::shared_ptr<Camera>>, Tensor>>>
    read_colmap_cameras_and_images(
        const std::filesystem::path& base,
        const std::string& images_folder = "images",
        const LoadOptions& options = {},
        ColmapPointCloudRecords* point_records = nullptr);

    /**
     * @brief Read COLMAP point cloud (binary format)
     * @param filepath Base directory containing points3D.bin
     * @return PointCloud
     */
    Result<LoadOutcome<PointCloud>> read_colmap_point_cloud(
        const std::filesystem::path& filepath,
        const LoadOptions& options = {},
        ColmapPointCloudRecords* point_records = nullptr);

    Result<LoadOutcome<ColmapPointCloudLoadStats>> read_colmap_point_cloud_with_stats(
        const std::filesystem::path& filepath,
        const LoadOptions& options = {},
        ColmapPointCloudRecords* point_records = nullptr);

    /**
     * @brief Read COLMAP cameras and images from text files
     * @param base Base directory containing COLMAP data
     * @param images_folder Folder containing images (default: "images")
     * @return Result containing tuple of (vector of Camera, scene_center tensor [3])
     */
    Result<LoadOutcome<std::tuple<std::vector<std::shared_ptr<Camera>>, Tensor>>>
    read_colmap_cameras_and_images_text(
        const std::filesystem::path& base,
        const std::string& images_folder = "images",
        const LoadOptions& options = {},
        ColmapPointCloudRecords* point_records = nullptr);

    /**
     * @brief Validate COLMAP dataset image and mask layout against metadata
     * @param base Base directory containing COLMAP data
     * @param images_folder Folder containing images (default: "images")
     * @return Success if the dataset layout matches the COLMAP metadata contract
     *
     * For nested image folders, COLMAP metadata must preserve the relative path
     * under the images root. Duplicate basenames across subdirectories are valid
     * only when images.bin/images.txt stores entries like "cam_a/frame.png"
     * instead of just "frame.png". Masks follow the same relative-path contract.
     */
    Result<void> validate_colmap_dataset_layout(
        const std::filesystem::path& base,
        const std::string& images_folder = "images",
        const LoadOptions& options = {});

    /**
     * @brief Read COLMAP point cloud from text file
     * @param filepath Base directory containing points3D.txt
     * @return PointCloud
     */
    Result<LoadOutcome<PointCloud>> read_colmap_point_cloud_text(
        const std::filesystem::path& filepath,
        const LoadOptions& options = {},
        ColmapPointCloudRecords* point_records = nullptr);

    Result<LoadOutcome<ColmapPointCloudLoadStats>> read_colmap_point_cloud_text_with_stats(
        const std::filesystem::path& filepath,
        const LoadOptions& options = {},
        ColmapPointCloudRecords* point_records = nullptr);

    /**
     * @brief Find the COLMAP sparse model directory for a dataset or sparse path.
     * @param source_base Existing COLMAP dataset/sparse directory.
     * @return Directory containing cameras/images sparse metadata.
     *
     * Binary sparse metadata is preferred when both binary and text files exist.
     */
    Result<std::filesystem::path> find_colmap_sparse_model_path(
        const std::filesystem::path& source_base);

} // namespace geosun::splat::io
