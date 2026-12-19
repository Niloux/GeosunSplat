/* SPDX-FileCopyrightText: 2026 Geosun */

#pragma once

#include "core/parameters.hpp"
#include "io/scene_bundle.hpp"

#include <expected>
#include <optional>
#include <string>

namespace geosun::splat::io {

    [[nodiscard]] std::optional<double> query_training_gpu_vram_gib();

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

} // namespace geosun::splat::io
