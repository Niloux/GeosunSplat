/* SPDX-FileCopyrightText: 2026 Geosun. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/checkpoint_format.hpp"
#include "core/parameters.hpp"
#include "training/metrics/metrics.hpp"
#include "training/partition/partition_orchestrator.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace geosun::splat::app {

    struct LossHistoryRecord {
        int iter = 0;
        float total = 0.0f;
        float photo = 0.0f;
        float grad_res = 0.0f;
        float depth = 0.0f;
        float mask_reg = 0.0f;
        float normal = 0.0f;
        float tv_reg = 0.0f;
        float color_var = 0.0f;
        float other_reg = 0.0f;
        int64_t active_splats = 0;
    };

    struct EvalHistoryRecord {
        int iter = 0;
        float psnr = 0.0f;
        float ssim = 0.0f;
        std::optional<float> lpips;
        std::optional<float> flip;
        std::optional<float> psnr_aligned;
        std::optional<float> ssim_aligned;
        std::optional<float> lpips_aligned;
        std::optional<float> psnr_photo_aligned;
        std::optional<float> solid255_alpha_lt05_frac;
        std::optional<float> depth_absrel;
        std::optional<float> normal_angle_deg;
        int num_gaussians = 0;
        std::string status;
    };

    struct CheckpointPeekInfo {
        bool valid = false;
        std::filesystem::path path;
        uint32_t version = 0;
        int32_t iteration = 0;
        uint32_t num_gaussians = 0;
        int32_t sh_degree = 0;
        geosun::splat::core::CheckpointFlags flags = geosun::splat::core::CheckpointFlags::NONE;
        uint64_t file_size_bytes = 0;
        std::string error;
    };

    struct OutputDirInspection {
        bool dir_exists = false;
        bool has_log = false;
        bool has_config = false;
        bool has_eval = false;
        bool has_metrics_csv = false;
        bool has_checkpoint = false;
        bool has_models = false;
        bool has_partition_artifacts = false;
        bool has_any_artifacts = false;
        std::filesystem::path checkpoint_path;
        std::optional<CheckpointPeekInfo> checkpoint_info;
        std::vector<std::filesystem::path> checkpoint_candidates;
        std::string checkpoint_error;
        geosun::splat::training::partition::PartitionStateInspection partition_info{};
    };

    // Shared persistence layer for GUI TrainingSession and headless runs,
    // built directly on v1.2.4's LFKP .resume format, TrainingParameters JSON,
    // eval_summary.json (+ optional history array), metrics.csv, and hot-attached logs.
    class RunArtifacts {
    public:
        static constexpr const char* kConfigFileName = "training_config.json";
        static constexpr const char* kEvalSummaryFileName = "eval_summary.json";
        static constexpr const char* kMetricsCsvFileName = "metrics.csv";
        static constexpr const char* kRunLogFileName = "train.log";
        static constexpr const char* kTrainDiagnosticsFileName = "train_diagnostics.jsonl";
        static constexpr const char* kDefaultCheckpointName = "checkpoint.resume";

        [[nodiscard]] static std::string sanitize_output_stem(std::string stem);

#ifndef GSPLAT_DELIVERY_MODE
        // training_config.json serialization via v1.2.4 TrainingParameters / OptimizationParameters.
        [[nodiscard]] static std::expected<void, std::string> save_run_config(
            const std::filesystem::path& output_dir,
            const geosun::splat::core::param::TrainingParameters& params);
        [[nodiscard]] static std::expected<geosun::splat::core::param::TrainingParameters, std::string> load_run_config(
            const std::filesystem::path& output_dir,
            const geosun::splat::core::param::TrainingParameters& defaults = {});

        // Fast LFKP .resume header peek (no GPU tensor loads).
        // Supports a direct .resume file path or an output directory (checkpoint.resume & checkpoints/*.resume).
        [[nodiscard]] static CheckpointPeekInfo peek_run_checkpoint(
            const std::filesystem::path& path_or_output_dir);
        [[nodiscard]] static std::vector<std::filesystem::path> discover_checkpoints(
            const std::filesystem::path& output_dir);

        // eval_summary.json preserving all v1.2.4 top-level keys plus an optional "history" array.
        [[nodiscard]] static std::expected<void, std::string> save_eval_summary(
            const std::filesystem::path& output_dir,
            const geosun::splat::training::EvalMetrics& metrics,
            const std::vector<EvalHistoryRecord>* history = nullptr,
            std::string_view status = "completed",
            double train_seconds = 0.0,
            float last_loss = 0.0f);
        [[nodiscard]] static std::vector<EvalHistoryRecord> load_eval_history(
            const std::filesystem::path& output_dir_or_json_path,
            int max_iter_inclusive = std::numeric_limits<int>::max(),
            std::string* warning_out = nullptr);
        [[nodiscard]] static std::vector<LossHistoryRecord> load_loss_history(
            const std::filesystem::path& output_dir_or_jsonl_path,
            int max_iter_inclusive = std::numeric_limits<int>::max(),
            std::string* warning_out = nullptr);

        // metrics.csv append compatible with v1.2.4 MetricsReporter columns.
        [[nodiscard]] static std::expected<void, std::string> append_metrics_csv(
            const std::filesystem::path& output_dir,
            const geosun::splat::training::EvalMetrics& metrics,
            bool include_aligned_columns = false);

        // Hot-attach / detach <output_dir>/train.log on the global Logger.
        [[nodiscard]] static std::expected<std::filesystem::path, std::string> attach_run_log(
            const std::filesystem::path& output_dir,
            bool truncate = false);
        static void detach_run_log();

        // Output directory helpers.
        [[nodiscard]] static OutputDirInspection inspect_output_dir(
            const std::filesystem::path& dir,
            const std::optional<geosun::splat::training::partition::PartitionFingerprints>& partition_fps = std::nullopt);
        [[nodiscard]] static std::filesystem::path make_timestamped_run_dir(const std::filesystem::path& base_dir);
        [[nodiscard]] static std::expected<void, std::string> clean_run_artifacts_for_overwrite(
            const std::filesystem::path& dir,
            std::string_view stem,
            const std::filesystem::path& preserve_checkpoint = {},
            bool cleanup_partition_artifacts = false);
        [[nodiscard]] static EvalHistoryRecord make_history_record(
            const geosun::splat::training::EvalMetrics& metrics,
            std::string_view status = "");
#endif
    };

} // namespace geosun::splat::app
