/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/parameters.hpp"
#include "io/scene_policy.hpp"
#include "io/tile_shard_format.hpp"
#include "training/partition/block_camera_assigner.hpp"
#include "training/partition/coarse_proxy_sampler.hpp"
#include "training/partition/scene_partitioner.hpp"
#include "training/training_setup.hpp"

#include <glm/glm.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <stop_token>
#include <string>
#include <utility>
#include <vector>

namespace geosun::splat::io {
    struct InitShardIndex;
}

namespace geosun::splat::training {
    class Trainer;
}

namespace geosun::splat::training::partition {

    enum class PartitionPhase : int {
        Idle = 0,
        Preparing,
        Stage1Coarse,
        Planning,
        Stage2Block,
        Stitching,
        BuildingRad,
        Completed,
        Cancelled,
        Failed,
    };

    enum class PartitionBlockStatus : int {
        Pending = 0,
        Running,
        Completed,
        Resumed,
        SkippedEmpty,
        Failed,
    };

    enum class PartitionResumeCompat : int {
        None = 0,
        ExactResume,
        PartialInvalidateStage2,
        PartialInvalidatePlan,
        InvalidateAll,
        DatasetMismatch,
        Corrupted,
    };

    struct PartitionRunConfig {
        // Stage-1 global coarse scaffold + global PPISP/Skybox settings
        int stage1_max_width = 1024;
        std::size_t stage1_max_cap = 2'000'000u;
        std::size_t stage1_iterations = 10'000u;

        // Partition geometry & camera assignment settings
        double macro_tile_align_m = 50.0;
        double halo_m = 10.0;
        bool adaptive_halo = true;
        double min_block_extent_m = 20.0;
        std::size_t target_block_splats = 4'000'000u;
        std::size_t max_block_splats = 5'000'000u;
        std::size_t force_block_count = 0u;
        int assign_render_max_width = 384;
        double camera_cumulative_vis_stop = 0.85;
        double camera_max_range_m = 0.0; // 0 = auto from block size
        double camera_tau_vis = 0.06;
        std::size_t max_blocks_per_camera = 4u;
        std::size_t min_cameras_per_block = 16u;

        // Stage-2 per-block training controls (Stage-1 full appearance stack is frozen read-only)
        bool enable_frozen_proxy = true;
        std::size_t max_proxy_splats = 500'000u;
        float seam_guard_band_m = 2.0f;
        float seam_guard_max_sigma_m = 0.25f;
        // Linear iteration budget per block: clamp(round(iters_per_cam * |C_b|), min, max)
        double stage2_iters_per_camera = 25.0;
        std::size_t stage2_min_block_iters = 8'000u;
        std::size_t stage2_max_block_iters = 60'000u;
        std::size_t stage2_explicit_block_iters = 0u; // 0 = adaptive linear

        // Optional output controls
        bool stitch_ply = true;
    };

    struct PartitionBlockRuntimeInfo {
        std::string id;
        std::int32_t gx = 0;
        std::int32_t gy = 0;
        std::int32_t gz = 0;
        glm::dvec3 core_min{0.0};
        glm::dvec3 core_max{0.0};
        glm::dvec3 halo_min{0.0};
        glm::dvec3 halo_max{0.0};
        double halo_m = 10.0;
        std::size_t estimated_splats = 0;
        std::size_t assigned_cameras = 0;
        int planned_iters = 0;
        int current_iter = 0;
        std::size_t core_splats_written = 0;
        double elapsed_seconds = 0.0;
        PartitionBlockStatus status = PartitionBlockStatus::Pending;
    };

    struct PartitionRuntimeSnapshot {
        bool active = false;
        PartitionPhase phase = PartitionPhase::Idle;
        std::uint64_t revision = 0;
        std::uint64_t stage_epoch = 0;
        std::string stage_label;
        int current_block_index = -1;
        int current_step = 0;
        int total_steps = 0;
        float current_loss = 0.0f;
        std::int64_t active_splats = 0;
        int blocks_total = 0;
        int blocks_done = 0;
        int blocks_resumed = 0;
        int blocks_skipped = 0;
        float overall_progress = 0.0f;
        double elapsed_seconds = 0.0;
        std::optional<double> eta_seconds;
        bool paused = false;
        bool stage1_resumed = false;
        bool has_z_split = false;
        glm::dvec3 world_min{0.0};
        glm::dvec3 world_max{0.0};
        std::filesystem::path manifest_path;
        std::filesystem::path rad_path;
        std::vector<PartitionBlockRuntimeInfo> blocks;
    };

    struct PartitionProgressEvent {
        std::string stage; // "stage1_coarse", "planning", "stage2_block", "stitching"
        int current_step = 0;
        int total_steps = 0;
        int block_index = -1;
        int total_blocks = 0;
        std::string block_id;
    };

    struct PartitionRunSummary {
        bool resumed_stage1 = false;
        std::size_t blocks_total = 0;
        std::size_t blocks_completed = 0;
        std::size_t blocks_resumed = 0;
        std::size_t total_core_splats = 0;
        double stage1_seconds = 0.0;
        double stage2_seconds = 0.0;
        double avg_blocks_per_camera = 0.0;
        std::size_t max_blocks_per_camera = 0;
        std::filesystem::path manifest_path;
        std::filesystem::path stitched_ply_path;
        ExportFinalSummary export_summary;
    };

    struct PartitionFingerprints {
        std::uint64_t dataset_fingerprint = 0;
        std::uint64_t stage1_config_hash = 0;
        std::uint64_t plan_config_hash = 0;
        std::uint64_t stage2_config_hash = 0;
    };

    struct PartitionStateInspection {
        bool has_partition_state = false;
        bool stage1_done = false;
        bool has_plan = false;
        bool has_manifest = false;
        bool has_saved_run_config = false;
        std::uint64_t stored_dataset_fingerprint = 0;
        int total_blocks = 0;
        int completed_blocks = 0;
        PartitionResumeCompat compat = PartitionResumeCompat::None;
        std::optional<PartitionRunConfig> saved_run_config;
        std::optional<bool> saved_holdout_eval_views;
        std::string status_detail;
    };

    // Builds PartitionRunConfig from ScenePolicyDecision plus optional non-delivery dev overrides.
    [[nodiscard]] PartitionRunConfig build_partition_run_config(
        const core::param::TrainingParameters& base_params,
        const io::PartitionPolicyDecision& decision);

    // Computes floater-clipped scene bounds using camera parallax baseline margins and per-axis
    // p0.5/p99.5 coarse point quantiles, always enclosing all camera centers +-2 m.
    [[nodiscard]] std::pair<glm::dvec3, glm::dvec3> compute_robust_scene_bounds(
        std::span<const glm::dvec3> coarse_pts,
        std::span<const glm::dvec3> camera_centers);

    // Reweights coarse density samples using init_shards tile counts and inserts deterministic
    // sub-grid samples for empty-coarse tiles preserving each tile's true point-count weight.
    void reweight_density_samples_with_init_shards(
        const io::InitShardIndex& init_shards,
        std::vector<DensitySample>& density_samples,
        std::vector<glm::dvec3>& scene_sample_pts);

    // Estimates total partition scene splats with ROI fraction scaling (clamped to [0.05, 1.0]) on c_geom.
    [[nodiscard]] std::size_t estimate_partition_scene_splats(
        std::uint64_t geom_point_count,
        std::uint64_t init_point_count,
        std::size_t train_camera_count,
        double roi_frac,
        std::size_t fallback_cap) noexcept;

    // Estimates the active (Core + interior Halo) splat multiplier for a block so Stage-2
    // compensates for the Halo skirt sharing the block's max_cap while staying within GPU limits.
    [[nodiscard]] double compute_block_halo_cap_multiplier(const PartitionBlock& block) noexcept;

    // Adjusts config for explicit ForcePartition requests (never modifies Auto mode).
    // On small-extent scenes (< 2*max(20m, 2*halo)), shrinks min_block_extent_m/halo_m down to
    // safe floors (4.0m / 2.0m) when ForcePartition is active; < 8m rooms stay single-block cleanly.
    [[nodiscard]] PartitionRunConfig resolve_force_partition_config(
        const PartitionRunConfig& base_cfg,
        std::uint64_t estimated_scene_cap,
        const glm::dvec3& scene_extent_m,
        bool force_partition,
        std::string* note_out = nullptr);

    // Computes deterministic 64-bit FNV-1a fingerprints separating dataset identity, Stage-1
    // scaffold config, partition plan geometry config, and Stage-2 per-block config for resume validation.
    [[nodiscard]] PartitionFingerprints compute_partition_fingerprints(
        const core::param::TrainingParameters& base_params,
        const PartitionRunConfig& config,
        std::span<const std::string> train_camera_names);

    // Atomically persists / loads partition_state/run_config.json (PartitionRunConfig + holdout flag).
    [[nodiscard]] std::expected<void, std::string> save_partition_run_config_atomic(
        const std::filesystem::path& path,
        const PartitionRunConfig& config,
        bool holdout_eval_views);

    struct SavedPartitionRunConfig {
        PartitionRunConfig config{};
        bool holdout_eval_views = false;
    };

    [[nodiscard]] std::expected<SavedPartitionRunConfig, std::string> load_partition_run_config(
        const std::filesystem::path& path);

    // Read-only probe of an output directory's partition_state/ & shards/ for GUI/CLI resume checks.
    [[nodiscard]] PartitionStateInspection inspect_partition_state_dir(
        const std::filesystem::path& output_dir,
        const std::optional<PartitionFingerprints>& current_fps = std::nullopt);

    class PartitionOrchestrator {
    public:
        using ProgressCallback = std::function<void(const PartitionProgressEvent&)>;

        // Runs the complete resumable Stage-1 -> Partition -> Stage-2 -> Manifest + Stitched PLY pipeline.
        // Supports atomic resume on restart with the same output directory and clean cancel via stop_token.
        [[nodiscard]] static std::expected<PartitionRunSummary, std::string> run(
            const core::param::TrainingParameters& base_params,
            const PartitionRunConfig& config,
            ProgressCallback progress_cb = {},
            std::stop_token stop = {});
    };

    // Stateful stage-by-stage partition execution engine shared by CLI/OEM (via PartitionOrchestrator::run)
    // and desktop GUI (via TrainingSession).
    // Global lock order: active_trainer_mutex_ -> Trainer::getRenderMutex() -> Trainer::getModelAccessMutex().
    class PartitionRunner {
    public:
        PartitionRunner(
            core::param::TrainingParameters base_params,
            PartitionRunConfig config,
            PartitionOrchestrator::ProgressCallback progress_cb = {});
        ~PartitionRunner();

        PartitionRunner(const PartitionRunner&) = delete;
        PartitionRunner& operator=(const PartitionRunner&) = delete;

        [[nodiscard]] std::expected<void, std::string> prepare(std::stop_token stop = {});
        [[nodiscard]] std::expected<void, std::string> run_stage1(std::stop_token stop = {});
        [[nodiscard]] std::expected<void, std::string> build_or_load_plan(std::stop_token stop = {});
        [[nodiscard]] std::size_t block_count() const noexcept;
        [[nodiscard]] std::expected<void, std::string> run_block(std::size_t block_index, std::stop_token stop = {});
        [[nodiscard]] std::expected<PartitionRunSummary, std::string> finalize_stitch(std::stop_token stop = {});

        [[nodiscard]] PartitionRuntimeSnapshot snapshot() const;

        template <typename Fn>
        bool with_active_trainer(Fn&& fn) const {
            std::shared_lock<std::shared_mutex> lk(active_trainer_mutex_);
            if (!active_trainer_) {
                return false;
            }
            std::forward<Fn>(fn)(*active_trainer_);
            return true;
        }

        bool request_pause() noexcept;
        bool request_resume() noexcept;
        [[nodiscard]] bool is_paused() const noexcept;

        void set_post_phase(
            PartitionPhase phase,
            std::string label,
            float overall_progress,
            std::filesystem::path rad_path = {});
        void mark_terminal(PartitionPhase phase, std::string label = {});

    private:
        struct Impl;
        class ActiveTrainerScope;

        std::unique_ptr<Impl> impl_;
        mutable std::shared_mutex active_trainer_mutex_;
        std::unique_ptr<Trainer> active_trainer_;
        std::atomic<bool> pause_requested_{false};
    };

} // namespace geosun::splat::training::partition
