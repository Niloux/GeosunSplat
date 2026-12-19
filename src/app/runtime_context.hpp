/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/nn/weight_file.hpp"
#include "core/parameters.hpp"

#include <cstddef>
#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>

namespace geosun::splat::training {
    class Trainer;
}

namespace geosun::splat::app {

    struct GpuPreflightResult {
        bool ok = false;
        int device_id = 0;
        std::string device_name;
        size_t total_mem_bytes = 0;
        int sm_major = 0;
        int sm_minor = 0;
        std::string error;

        [[nodiscard]] std::string display_label() const;
    };

    void apply_process_tuning();
    void initialize_process_diagnostics();
    [[nodiscard]] GpuPreflightResult preflight_gpu(
        int min_sm,
        std::optional<int> requested_device = std::nullopt);
    void install_image_loader(bool use_cpu_memory);
    void initialize_training_runtime();
    [[nodiscard]] std::optional<std::filesystem::path> lpips_weights_from_environment();
    [[nodiscard]] std::function<std::optional<geosun::splat::core::nn::WeightFile>()> make_lpips_weights_preparer();
    void configure_lpips_preparer(geosun::splat::training::Trainer& trainer,
                                  const geosun::splat::core::param::TrainingParameters& params);
    [[nodiscard]] geosun::splat::core::param::TrainingParameters default_training_parameters();
    [[nodiscard]] std::expected<void, std::string> normalize_loaded_training_parameters(
        geosun::splat::core::param::TrainingParameters& params,
        bool apply_step_scaling = true);
    [[noreturn]] void teardown_and_exit(int exit_code, bool clean_exit);

} // namespace geosun::splat::app
