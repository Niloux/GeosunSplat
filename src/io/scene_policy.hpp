/* SPDX-FileCopyrightText: 2026 Geosun */

#pragma once

#include "core/parameters.hpp"
#include "io/scene_bundle.hpp"

#include <expected>
#include <optional>
#include <string>

namespace geosun::splat::io {

    [[nodiscard]] std::optional<double> query_training_gpu_vram_gib();

    // Conservative single-GPU Gaussian capacity cap derived from total GPU VRAM (GiB),
    // calibrated for GeosunSplat's 8-bit non-Means joint Adam + compact AoS grad layout.
    [[nodiscard]] uint64_t compute_single_gpu_max_cap(double vram_gb) noexcept;

    struct PartitionPolicyDecision {
        bool use_partitioning = false;
        double vram_gb = 12.0;
        uint64_t train_images = 0;
        uint64_t estimated_scene_cap = 0;
        uint64_t single_gpu_max_cap = 0;
        uint64_t target_block_splats = 4'000'000ULL;
        uint64_t max_block_splats = 5'000'000ULL;
        std::string reason;
    };

    // Explicit flags from CLI (here) and --config (params.overrides) both win over scene_policy;
    // options.* take precedence over params.overrides when both are present.
    struct ScenePolicyOptions {
        bool apply_adaptive_schedule = true;
        std::optional<size_t> explicit_iterations;
        std::optional<int> explicit_max_cap;
        bool explicit_steps_scaler = false;
        bool explicit_use_depth_loss = false;
        bool explicit_use_normal_loss = false;
        bool explicit_cropbox = false;
        bool lock_full_budget = false;
        std::optional<double> vram_gb_override;
    };

    [[nodiscard]] std::expected<void, std::string> apply_scene_bundle_policy(
        geosun::splat::core::param::TrainingParameters& params,
        const SceneBundle& bundle,
        const ScenePolicyOptions& options = {});

    // Auto-routes scenes whose estimated Gaussian capacity exceeds single-GPU VRAM limits
    // into M3 spatial partitioning, while keeping small/medium scenes on the single-block fast path.
    [[nodiscard]] PartitionPolicyDecision evaluate_partition_policy(
        const geosun::splat::core::param::TrainingParameters& params,
        const SceneBundle& bundle,
        const ScenePolicyOptions& options = {});

} // namespace geosun::splat::io
