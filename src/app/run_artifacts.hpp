/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "app/cli_parser.hpp"
#include "base/result.hpp"
#include "engine/eval/evaluator.hpp"
#include "io/checkpoint_io.hpp"
#include "model/gaussian_model.hpp"
#include "model/train_config.hpp"
#include "model/types.hpp"

#include <nlohmann/json_fwd.hpp>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace geosun::splat {
class Trainer;
}

namespace geosun::splat::app {

struct RunPersistenceOptions {
  bool enable_eval = true;
  int eval_interval = 5000;
  bool save_log_and_config = true;
  bool save_eval_summary = true;
  bool save_checkpoint = true;
  int checkpoint_every = 5000;
  bool auto_export_sog = true;
  bool auto_export_ply = false;
  bool export_background_variants = true;
};

struct EvalHistoryRecord {
  int iter = 0;
  float mean_psnr = 0.0f;
  float mean_ssim = 0.0f;
  float mean_l1 = 0.0f;
  float mean_flip = 0.0f;
  float mean_flip_p95 = 0.0f;
  bool has_flip = false;
  float mean_lpips = 0.0f;
  float mean_dists = 0.0f;
  bool has_perceptual = false;
  float mean_depth_mae_m = 0.0f;
  bool has_depth = false;
  float mean_hole_ratio_95 = 0.0f;
  bool has_alpha = false;
};

struct OutputDirInspection {
  bool dir_exists = false;
  bool has_log = false;
  bool has_config = false;
  bool has_eval = false;
  bool has_checkpoint = false;
  bool has_models = false;
  bool has_any_artifacts = false;
  std::filesystem::path checkpoint_path;
  std::optional<CheckpointHeaderInfo> checkpoint_info;
  std::string checkpoint_error;
};

struct ExportedArtifactInfo {
  ExportFormat format = ExportFormat::SOG;
  bool with_background = false;
  std::filesystem::path path;
  uint64_t gaussians = 0;
};

std::string sanitize_output_stem(std::string stem);
const char* export_format_name(ExportFormat fmt) noexcept;
void log_eval_summary(std::string_view prefix, const EvalSummary& ev);

Result<std::vector<ExportedArtifactInfo>> export_model_artifacts(
    const std::filesystem::path& output_dir,
    std::string_view stem,
    const std::vector<ExportFormat>& formats,
    bool export_background_variants,
    bool strip_sb_on_ply,
    const GaussianModel& model,
    const SkyboxSH* skybox);

#ifndef GSPLAT_DELIVERY_MODE
OutputDirInspection inspect_output_dir(const std::filesystem::path& dir);
std::filesystem::path make_timestamped_run_dir(const std::filesystem::path& base_dir);
Status clean_run_artifacts_for_overwrite(
    const std::filesystem::path& dir,
    std::string_view stem,
    const std::filesystem::path& preserve_checkpoint = {});

void append_eval_summary_json(nlohmann::json& j, const EvalSummary& ev);
Status write_eval_summary_json(
    const std::filesystem::path& dst_path,
    int iteration,
    double train_seconds,
    uint64_t active_gaussians,
    bool has_background,
    float last_loss,
    bool eval_all,
    const EvalSummary& ev,
    std::string_view status = "completed",
    const std::vector<EvalHistoryRecord>* history = nullptr);

std::vector<EvalHistoryRecord> read_eval_history_from_json(
    const std::filesystem::path& path,
    int max_iter_inclusive,
    std::string* warning_out = nullptr);

Status write_resumable_checkpoint_atomic(
    const std::filesystem::path& dst_path,
    int iteration,
    const TrainConfig& cfg,
    const OrientedCropBox& cropbox,
    const Trainer& trainer);
#endif

}  // namespace geosun::splat::app
