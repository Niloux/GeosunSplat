/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/error.hpp"
#include "core/parameters.hpp"
#include "core/point_cloud.hpp"
#include "core/scene.hpp"
#include "core/splat_data.hpp"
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

    [[nodiscard]] bool training_depth_priors_enabled(const geosun::splat::core::param::OptimizationParameters& opt);
    [[nodiscard]] bool training_normal_priors_enabled(const geosun::splat::core::param::OptimizationParameters& opt);
    [[nodiscard]] geosun::splat::Result<std::vector<std::shared_ptr<geosun::splat::core::Camera>>> prepare_training_prior_maps(
        const geosun::splat::core::param::TrainingParameters& params,
        std::span<const std::shared_ptr<geosun::splat::core::Camera>> train,
        std::span<const std::shared_ptr<geosun::splat::core::Camera>> val,
        std::span<const std::shared_ptr<geosun::splat::core::Camera>> scene);

    /// Calls `use` with the rows the final export writes: the trained model inside the training
    /// crop box when --crop was given.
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
    /// completes. No-op when `params.export_formats` is empty.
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
        geosun::splat::core::Scene& scene);

    /// Give the training model the enabled --cropbox crop box, turned by --cropbox-rotation about its centre.
    /// Does nothing without --cropbox.
    [[nodiscard]] geosun::splat::Status applyTrainingCropBox(
        const geosun::splat::core::param::TrainingParameters& params,
        geosun::splat::core::Scene& scene);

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
        const std::vector<std::shared_ptr<geosun::splat::core::Camera>>& cameras);
} // namespace geosun::splat::training
