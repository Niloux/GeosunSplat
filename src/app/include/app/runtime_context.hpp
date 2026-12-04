/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/parameters.hpp"

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>

namespace lfs::training {
    class Trainer;
}

namespace lfs::app {

    struct GpuPreflightResult {
        bool ok = false;
        std::string device_name;
        size_t total_mem_bytes = 0;
        int sm_major = 0;
        int sm_minor = 0;
        std::string error;

        [[nodiscard]] std::string display_label() const;
    };

    void apply_process_tuning();
    void initialize_process_diagnostics();
    [[nodiscard]] GpuPreflightResult preflight_gpu(int min_sm);
    void install_image_loader(bool use_cpu_memory);
    void initialize_training_runtime();
    [[nodiscard]] std::optional<std::filesystem::path> lpips_weights_from_environment();
    void configure_lpips_preparer(lfs::training::Trainer& trainer,
                                  const lfs::core::param::TrainingParameters& params);
    [[nodiscard]] lfs::core::param::TrainingParameters default_training_parameters();
    [[noreturn]] void teardown_and_exit(int exit_code, bool clean_exit);

} // namespace lfs::app
