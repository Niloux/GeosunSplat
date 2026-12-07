/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/headless_runner.hpp"

#include "app/headless_run_coordinator.hpp"
#include "app/runtime_context.hpp"
#include "core/error.hpp"
#include "core/logger.hpp"
#include "core/scene.hpp"
#include "core/tensor.hpp"
#include "git_version.h"
#include "product_identity.hpp"
#include "training/trainer.hpp"
#include "training/training_setup.hpp"

#include <memory>
#include <utility>

namespace lfs::app {

    int run_headless_training(
        std::unique_ptr<lfs::core::param::TrainingParameters> params,
        const int min_sm) {
        if (!params || params->dataset.data_path.empty()) {
            LOG_ERROR("Training requires --data-path");
            return 1;
        }
        params->optimization.headless = true;

        LOG_INFO("{} {} ({})", GSPLAT_PRODUCT_NAME, GIT_TAGGED_VERSION, GIT_COMMIT_HASH_SHORT);
        if (!params->optimization.config_file.empty()) {
            LOG_INFO("Using training config: {}", params->optimization.config_file);
        }
        apply_process_tuning();
        if (const auto gpu = preflight_gpu(min_sm); !gpu.ok) {
            teardown_and_exit(1, false);
        }

        install_image_loader(params->dataset.loading_params.use_cpu_memory);
        initialize_training_runtime();

        HeadlessRunCoordinator coordinator;

        // Scene and trainer stay alive until flush_and_exit so CUDA allocations
        // are torn down explicitly through teardown_and_exit().
        lfs::core::Scene scene;
        if (const auto result = lfs::training::loadTrainingDataIntoScene(*params, scene); !result) {
            LOG_ERROR("Failed to load training data: {}", result.error());
            teardown_and_exit(1, false);
        }
        if (const auto result = lfs::training::initializeTrainingModel(*params, scene); !result) {
            LOG_ERROR("Failed to initialize model: {}", result.error());
            teardown_and_exit(1, false);
        }

        auto trainer = std::make_unique<lfs::training::Trainer>(scene);
        if (const auto result = trainer->initialize(*params); !result) {
            LOG_ERROR("Failed to initialize trainer: {}", result.error());
            trainer->shutdown();
            static_cast<void>(trainer.release());
            teardown_and_exit(1, false);
        }
        configure_lpips_preparer(*trainer, *params);
        lfs::core::Tensor::trim_memory_pool();

        if (const auto result = trainer->train(coordinator.stop_token()); !result) {
            LOG_ERROR("Training error: {}", lfs::format_for_developer(result.error()));
            trainer->shutdown();
            static_cast<void>(trainer.release());
            teardown_and_exit(1, false);
        }

        const auto exported = lfs::training::export_final_splats(*trainer, *params);
        trainer->shutdown();
        static_cast<void>(trainer.release());
        if (!exported) {
            LOG_ERROR("{}", lfs::format_for_developer(exported.error()));
            teardown_and_exit(1, false);
        }

        teardown_and_exit(coordinator.interrupted() ? coordinator.interrupted_exit_code() : 0, true);
    }

} // namespace lfs::app
