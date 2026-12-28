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

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <span>
#include <stop_token>
#include <string>
#include <vector>

namespace geosun::splat::training::partition {

    enum class Stage2BilateralMode : int {
        ZeroDcOnly = 0, // Frozen global PPISP + zero-DC-projected bilateral grid
        Disabled = 1,   // Frozen global PPISP only (no per-image bilateral grid)
        Unconstrained = 2,
    };

    struct PartitionRunConfig {
        // Stage-1 global coarse scaffold + global PPISP/Skybox settings
        int stage1_max_width = 1024;
        std::size_t stage1_max_cap = 2'000'000u;
        std::size_t stage1_iterations = 10'000u;

        // Partition geometry & O(1) camera assignment settings
        double macro_tile_align_m = 50.0;
        double halo_m = 10.0;
        std::size_t target_block_splats = 4'000'000u;
        std::size_t max_block_splats = 5'000'000u;
        std::size_t force_block_count = 0u;
        double camera_max_range_m = 50.0;
        double camera_tau_vis = 0.05;
        std::size_t max_blocks_per_camera = 4u;
        std::size_t min_cameras_per_block = 16u;

        // Stage-2 per-block training controls
        bool enable_frozen_proxy = true;
        std::size_t max_proxy_splats = 350'000u;
        // Default to Disabled (Frozen global Stage-1 PPISP + Skybox only): empirical ablation on
        // real dual-fisheye scenes proved per-block bilateral grids still leak +ΔEV/-ΔEV shifts
        // across in-block vs exterior-proxy pixels (-1.34 dB on uncompensated PLY eval).
        Stage2BilateralMode stage2_bilateral_mode = Stage2BilateralMode::Disabled;
        float seam_guard_band_m = 2.0f;
        float seam_guard_max_sigma_m = 0.25f;
        // Linear iteration budget per block: clamp(round(iters_per_cam * |C_b|), min, max)
        double stage2_iters_per_camera = 18.0;
        std::size_t stage2_min_block_iters = 8'000u;
        std::size_t stage2_max_block_iters = 35'000u;
        std::size_t stage2_explicit_block_iters = 0u; // 0 = adaptive linear

        // Optional output controls
        bool stitch_ply = true;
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

    // Builds PartitionRunConfig from ScenePolicyDecision plus optional non-delivery dev overrides.
    [[nodiscard]] PartitionRunConfig build_partition_run_config(
        const core::param::TrainingParameters& base_params,
        const io::PartitionPolicyDecision& decision);

    // Computes deterministic 64-bit FNV-1a fingerprints separating dataset identity, Stage-1
    // scaffold config, partition plan geometry config, and Stage-2 per-block config for resume validation.
    [[nodiscard]] PartitionFingerprints compute_partition_fingerprints(
        const core::param::TrainingParameters& base_params,
        const PartitionRunConfig& config,
        std::span<const std::string> train_camera_names);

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

} // namespace geosun::splat::training::partition
