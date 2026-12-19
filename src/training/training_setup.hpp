/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/error.hpp"
#include "core/parameters.hpp"
#include "core/point_cloud.hpp"
#include "core/scene.hpp"
#include "core/splat_data.hpp"
#include "core/uuid.hpp"
#include "io/loader.hpp"
#include <cstddef>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

namespace geosun::splat::training {
    class Trainer;

    /// Scene-graph payload produced by prepareTrainingModel(). Heavy tensor work
    /// is finished; the owner thread still has to replace the POINTCLOUD node.
    struct TrainingModelGraphInstall {
        std::unique_ptr<geosun::splat::core::SplatData> model;
        geosun::splat::core::NodeId parent_id = geosun::splat::core::NULL_NODE;
        geosun::splat::core::NodeId point_cloud_node_id = geosun::splat::core::NULL_NODE;
        glm::mat4 node_transform{1.0f};
        // Removing the point cloud node drops the scene's initial point cloud; the points eval mask still needs it.
        bool keep_initial_point_cloud = false;
        bool has_preserved_cropbox = false;
        geosun::splat::core::CropBoxData preserved_cropbox_data{};
        glm::mat4 preserved_cropbox_transform{1.0f};
    };

    /// Owner-thread snapshot of the graph inputs initializeTrainingModel needs.
    /// The point cloud is copied so the worker can prepare without walking nodes_.
    struct TrainingModelGraphCapture {
        geosun::splat::core::NodeId point_cloud_node_id = geosun::splat::core::NULL_NODE;
        geosun::splat::core::NodeId parent_id = geosun::splat::core::NULL_NODE;
        glm::mat4 node_transform{1.0f};
        std::optional<geosun::splat::core::PointCloud> point_cloud;
        geosun::splat::core::CropBoxData preserved_cropbox_data{};
        glm::mat4 preserved_cropbox_transform{1.0f};
        bool has_preserved_cropbox = false;
        geosun::splat::core::SplatData* training_model = nullptr;
        geosun::splat::core::Tensor scene_center;
        glm::vec3 training_data_origin{0.0f};
    };

    [[nodiscard]] TrainingModelGraphCapture captureTrainingModelGraph(geosun::splat::core::Scene& scene);

    /// Rows of model without its frozen --add-splat ranges and soft-deleted rows;
    /// nullopt when model has no frozen ranges.
    [[nodiscard]] geosun::splat::Result<std::optional<geosun::splat::core::SplatData>> exclude_frozen_rows(
        const geosun::splat::core::SplatData& model);

    [[nodiscard]] bool training_depth_priors_enabled(const geosun::splat::core::param::OptimizationParameters& opt);
    [[nodiscard]] bool training_normal_priors_enabled(const geosun::splat::core::param::OptimizationParameters& opt);
    [[nodiscard]] geosun::splat::Result<std::vector<std::shared_ptr<geosun::splat::core::Camera>>> prepare_training_prior_maps(
        const geosun::splat::core::param::TrainingParameters& params,
        std::span<const std::shared_ptr<geosun::splat::core::Camera>> train,
        std::span<const std::shared_ptr<geosun::splat::core::Camera>> val,
        std::span<const std::shared_ptr<geosun::splat::core::Camera>> scene);

    /// Calls `use` with the rows the final export writes: the trained model without frozen --add-splat rows,
    /// inside the training crop box when --crop was given.
    [[nodiscard]] geosun::splat::Status with_final_export_model(
        const Trainer& trainer,
        const geosun::splat::core::param::TrainingParameters& params,
        const std::function<geosun::splat::Status(const geosun::splat::core::SplatData&)>& use,
        bool apply_sb_strip = true);

    struct ExportedSplatFile {
        geosun::splat::core::param::OutputFormat format = geosun::splat::core::param::OutputFormat::PLY;
        bool with_background = false;
        std::filesystem::path path;
        std::size_t gaussian_count = 0;
        std::size_t foreground_count = 0;
        std::size_t background_count = 0;
    };

    struct ExportFinalSummary {
        bool has_background = false;
        int completed_iterations = 0;
        std::vector<ExportedSplatFile> files;
    };

    /// Write `--export` formats into `params.dataset.output_path` after training
    /// completes. No-op when `params.export_formats` is empty. Frozen --add-splat rows
    /// are left out when --exclude-export was given or restored from the checkpoint.
    /// With --crop, the files hold only the splats inside the training crop box,
    /// also after a stop, which leaves the model whole.
    [[nodiscard]] geosun::splat::Status export_final_splats(
        const Trainer& trainer,
        const geosun::splat::core::param::TrainingParameters& params,
        ExportFinalSummary* summary_out = nullptr,
        std::stop_token stop_token = {});

    /// Parse training data without changing the active scene or trainer.
    [[nodiscard]] geosun::splat::io::Result<geosun::splat::io::LoadResult> loadTrainingData(
        const geosun::splat::core::param::TrainingParameters& params);

    /**
     * @brief Load training data into Scene
     *
     * This is the unified loading path for both headless and GUI modes.
     * Loads cameras and point cloud into Scene. SplatData creation is deferred
     * until initializeTrainingModel() is called.
     *
     * The point cloud is added as a POINTCLOUD node, allowing the user to:
     * - View the point cloud before training
     * - Apply a CropBox to filter points before training
     *
     * After calling this, call initializeTrainingModel() then create a Trainer with: Trainer(scene)
     *
     * @param params Training parameters (including data path)
     * @param scene Scene to populate with training data
     * @return Error message on failure
     */
    std::expected<void, std::string> loadTrainingDataIntoScene(
        const geosun::splat::core::param::TrainingParameters& params,
        geosun::splat::core::Scene& scene);

    /// Points a model trained with these parameters started from, in the training frame at
    /// `training_origin`: the --init file when one was given, otherwise the dataset's sparse points.
    /// A resumed project does not keep them; the evaluation points mask reloads them here.
    [[nodiscard]] geosun::splat::Result<std::shared_ptr<geosun::splat::core::PointCloud>> loadInitialPointCloud(
        const geosun::splat::core::param::TrainingParameters& params, const glm::vec3& training_origin);

    /**
     * @brief Initialize training model from point cloud
     *
     * Called when training starts. If a Gaussian-splat init file is set, that
     * file is loaded as the training model. Otherwise creates SplatData from the
     * POINTCLOUD node, optionally filtering by any CropBox attached to the point cloud.
     *
     * The POINTCLOUD node is replaced with a SPLAT node containing the initialized model.
     *
     * @param params Training parameters
     * @param scene Scene containing the POINTCLOUD node
     * @return Error message on failure
     */
    std::expected<void, std::string> initializeTrainingModel(
        const geosun::splat::core::param::TrainingParameters& params,
        geosun::splat::core::Scene& scene,
        geosun::splat::core::SplatTensorAllocator tensor_allocator = {});

    /// Give the training model the enabled --cropbox crop box, turned by --cropbox-rotation about its centre.
    /// Does nothing without --cropbox.
    [[nodiscard]] geosun::splat::Status applyTrainingCropBox(
        const geosun::splat::core::param::TrainingParameters& params,
        geosun::splat::core::Scene& scene);

    /// Build the training splat without mutating the scene graph. A nullopt
    /// result means an existing training model was updated in place. A populated
    /// install payload must be applied with installTrainingModel() on the thread
    /// that owns the scene graph (the viewer thread in the GUI).
    [[nodiscard]] std::expected<std::optional<TrainingModelGraphInstall>, std::string>
    prepareTrainingModel(
        const geosun::splat::core::param::TrainingParameters& params,
        geosun::splat::core::Scene& scene,
        geosun::splat::core::SplatTensorAllocator tensor_allocator = {},
        const TrainingModelGraphCapture* graph_capture = nullptr);

    /// Replace the POINTCLOUD node with the prepared training model. Must run on
    /// the scene-owner thread; it is the only phase that erases/inserts nodes.
    [[nodiscard]] std::expected<void, std::string> installTrainingModel(
        geosun::splat::core::Scene& scene,
        TrainingModelGraphInstall&& install);

    /**
     * @brief Copy an existing training model into caller-provided tensor storage.
     *
     * GUI/Vulkan training uses this to repair loaded or restored scene-owned
     * SplatData before VkSplat renders it. It preserves the SplatData object and
     * swaps only its parameter tensors, so strategies that hold a SplatData
     * reference remain valid.
     */
    std::expected<void, std::string> migrateTrainingModelToAllocator(
        const geosun::splat::core::param::TrainingParameters& params,
        geosun::splat::core::SplatData& model,
        const geosun::splat::core::SplatTensorAllocator& tensor_allocator,
        bool force_reallocation = false);

    /**
     * @brief Validate dataset path without loading data
     *
     * Checks that the dataset path exists and has the required structure.
     * Does not load any data into memory.
     *
     * @param params Training parameters (including data path)
     * @return Error message on failure
     */
    std::expected<void, std::string> validateDatasetPath(
        const geosun::splat::core::param::TrainingParameters& params);

    /// Apply pre-loaded data to scene (for async loading)
    std::expected<void, std::string> applyLoadResultToScene(
        const geosun::splat::core::param::TrainingParameters& params,
        geosun::splat::core::Scene& scene,
        geosun::splat::io::LoadResult&& load_result);

    struct CameraSplitCounts {
        size_t train_count = 0;
        size_t val_count = 0;
    };

    [[nodiscard]] std::expected<CameraSplitCounts, std::string> assign_camera_train_val_splits(
        const geosun::splat::core::param::TrainingParameters& params,
        std::vector<std::shared_ptr<geosun::splat::core::Camera>>& cameras);

    [[nodiscard]] std::expected<void, std::string> attach_rolling_shutter_from_dataset(
        const std::filesystem::path& data_path,
        bool undistort,
        const std::vector<std::shared_ptr<geosun::splat::core::Camera>>& cameras);
} // namespace geosun::splat::training
