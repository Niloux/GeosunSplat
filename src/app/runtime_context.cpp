/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/runtime_context.hpp"

#include "core/crash_handler.hpp"
#include "core/cuda_device.hpp"
#include "core/cuda_error.hpp"
#include "core/cuda_version.hpp"
#include "core/environment.hpp"
#include "core/image_loader.hpp"
#include "core/logger.hpp"
#include "core/nn/weight_file.hpp"
#include "core/path_utils.hpp"
#include "core/session_breadcrumb.hpp"
#include "io/cache_image_loader.hpp"
#include "training/trainer.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include <format>
#include <utility>

#ifdef __GLIBC__
#include <malloc.h>
#endif

namespace geosun::splat::app {

    std::string GpuPreflightResult::display_label() const {
        const std::string& name = device_name.empty() ? std::string("CUDA GPU") : device_name;
        const double gb = static_cast<double>(total_mem_bytes) / (1024.0 * 1024.0 * 1024.0);
        return std::format("{} ({:.1f} GB)", name, gb);
    }

    void apply_process_tuning() {
#ifdef _WIN32
        if (!geosun::splat::core::environment::value("CUDA_MODULE_LOADING")) {
            _putenv_s("CUDA_MODULE_LOADING", "LAZY");
        }
#else
        setenv("CUDA_MODULE_LOADING", "LAZY", /*overwrite=*/0);
#endif
#ifdef __GLIBC__
        if (std::getenv("MALLOC_ARENA_MAX") == nullptr) {
            (void)mallopt(M_ARENA_MAX, 4);
        }
#endif
    }

    void initialize_process_diagnostics() {
        if (!geosun::splat::core::Logger::get().is_ready()) {
            geosun::splat::core::Logger::get().init(geosun::splat::core::LogLevel::Info);
        }
        geosun::splat::core::install_crash_handlers();
#ifndef GSPLAT_DELIVERY_MODE
        geosun::splat::core::record_session_start();
#endif
        geosun::splat::core::initialize_cuda_diagnostics();
    }

    GpuPreflightResult preflight_gpu(const int min_sm, const std::optional<int> requested_device) {
        GpuPreflightResult result;
        const auto info = geosun::splat::core::check_cuda_version();
        if (info.query_failed) {
            LOG_WARN("Failed to query CUDA driver version");
        } else {
            LOG_INFO("CUDA driver version: {}.{}", info.major, info.minor);
            if (!info.supported) {
                result.error = std::format(
                    "CUDA {}.{} is too old; requires CUDA 12.8 or newer (NVIDIA driver 570 or newer)",
                    info.major, info.minor);
                LOG_ERROR("{}", result.error);
                return result;
            }
        }

        const auto dev_res = geosun::splat::core::select_cuda_device(requested_device, min_sm);
        if (!dev_res) {
            result.error = dev_res.error().user_message();
            if (result.error.empty()) {
                result.error = geosun::splat::format_for_developer(dev_res.error());
            }
            LOG_ERROR("{}", result.error);
            return result;
        }

        result.device_id = dev_res->device_id;
        result.device_name = dev_res->device_name;
        result.total_mem_bytes = dev_res->total_mem_bytes;
        result.sm_major = dev_res->sm_major;
        result.sm_minor = dev_res->sm_minor;

        LOG_INFO("GPU [{}]: {} (SM {}.{}, {} MB)",
                 dev_res->device_id,
                 dev_res->device_name,
                 dev_res->sm_major,
                 dev_res->sm_minor,
                 dev_res->total_mem_bytes / (1024 * 1024));

        result.ok = true;
        return result;
    }

    void install_image_loader(const bool use_cpu_memory) {
        geosun::splat::io::CacheLoader::getInstance(use_cpu_memory);
        geosun::splat::core::set_image_loader([](const geosun::splat::core::ImageLoadParams& p) {
            return geosun::splat::io::CacheLoader::getInstance().load_cached_image(
                p.path,
                {.resize_factor = p.resize_factor,
                 .max_width = p.max_width,
                 .cuda_stream = p.stream,
                 .output_uint8 = p.output_uint8,
                 .skip_blob_cache = p.skip_blob_cache,
                 .mask_grayscale = p.mask_grayscale,
                 .mask_nearest = p.mask_nearest});
        });
    }

    void initialize_training_runtime() {
    }

    std::optional<std::filesystem::path> lpips_weights_from_environment() {
        if (const auto path = geosun::splat::core::environment::value("GEOSUN_LPIPS_WEIGHTS")) {
            return geosun::splat::core::utf8_to_path(*path);
        }
        if (const auto path = geosun::splat::core::environment::value("GSPLAT_LPIPS_WEIGHTS")) {
            return geosun::splat::core::utf8_to_path(*path);
        }
        LOG_WARN("LPIPS unavailable: set GSPLAT_LPIPS_WEIGHTS or GEOSUN_LPIPS_WEIGHTS to the weights file");
        return std::nullopt;
    }

    std::function<std::optional<geosun::splat::core::nn::WeightFile>()> make_lpips_weights_preparer() {
        return []() -> std::optional<geosun::splat::core::nn::WeightFile> {
            const auto path = lpips_weights_from_environment();
            if (!path) {
                return std::nullopt;
            }
            auto weights = geosun::splat::core::nn::WeightFile::open(*path);
            if (weights) {
                return std::move(*weights);
            }
            LOG_WARN("LPIPS unavailable: {}", weights.error().detail());
            return std::nullopt;
        };
    }

    void configure_lpips_preparer(geosun::splat::training::Trainer& trainer,
                                  const geosun::splat::core::param::TrainingParameters& params) {
        if (!params.optimization.enable_eval) {
            return;
        }
        trainer.set_lpips_weights_preparer(make_lpips_weights_preparer());
    }

    geosun::splat::core::param::TrainingParameters default_training_parameters() {
        geosun::splat::core::param::TrainingParameters params;
        params.optimization = geosun::splat::core::param::OptimizationParameters::mrnf_defaults();
        return params;
    }

    std::expected<void, std::string> normalize_loaded_training_parameters(
        geosun::splat::core::param::TrainingParameters& params,
        const bool apply_step_scaling) {
        if (apply_step_scaling) {
            params.optimization.apply_step_scaling();
        }
        params.dataset.invert_masks = params.optimization.invert_masks;
        params.dataset.mask_threshold = params.optimization.mask_threshold;
        if (const std::string err = params.validate(); !err.empty()) {
            return std::unexpected(err);
        }
        params.cli_iterations_set = false;
        params.cli_step_values_set = false;
        return {};
    }

    [[noreturn]] void teardown_and_exit(const int exit_code, const bool clean_exit) {
        geosun::splat::core::teardown_gpu_before_exit();
        geosun::splat::core::Logger::get().flush();
#ifndef GSPLAT_DELIVERY_MODE
        if (clean_exit) {
            geosun::splat::core::mark_clean_exit();
        }
#else
        (void)clean_exit;
#endif
        geosun::splat::core::flush_and_exit(exit_code);
    }

} // namespace geosun::splat::app
