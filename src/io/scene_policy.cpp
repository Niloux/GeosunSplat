/* SPDX-FileCopyrightText: 2026 Geosun */

#include "io/scene_policy.hpp"

#include "core/cuda_device.hpp"
#ifndef GSPLAT_DELIVERY_MODE
#include "core/environment.hpp"
#endif
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <limits>
#include <mutex>
#include <unordered_map>

namespace geosun::splat::io {

    namespace {

        struct SceneBundleCacheEntry {
            std::uintmax_t file_size = 0;
            std::filesystem::file_time_type mtime{};
            std::shared_ptr<const SceneBundle> bundle;
        };

        [[nodiscard]] std::mutex& scene_bundle_cache_mutex() {
            static std::mutex mutex;
            return mutex;
        }

        [[nodiscard]] std::unordered_map<std::string, SceneBundleCacheEntry>& scene_bundle_cache_map() {
            static std::unordered_map<std::string, SceneBundleCacheEntry> map;
            return map;
        }

        [[nodiscard]] std::string canonical_bundle_key(const std::filesystem::path& path) {
            std::error_code ec;
            auto normalized = geosun::splat::core::native_fs::weakly_canonical(path, ec);
            if (ec || normalized.empty()) {
                ec.clear();
                normalized = geosun::splat::core::native_fs::absolute(path, ec).lexically_normal();
                if (ec || normalized.empty()) {
                    normalized = path.lexically_normal();
                }
            } else {
                normalized = normalized.lexically_normal();
            }
            return geosun::splat::core::path_to_utf8(normalized);
        }

    } // namespace

    std::expected<std::shared_ptr<const SceneBundle>, std::string>
    read_scene_bundle_cached(const std::filesystem::path& path) {
        const std::string key = canonical_bundle_key(path);

        std::error_code ec_size;
        const std::uintmax_t file_size = geosun::splat::core::native_fs::file_size(path, ec_size);
        std::error_code ec_time;
        const auto mtime = geosun::splat::core::native_fs::last_write_time(path, ec_time);
        const bool have_stat = !ec_size && !ec_time;

        if (have_stat) {
            std::lock_guard<std::mutex> lock(scene_bundle_cache_mutex());
            auto& cache = scene_bundle_cache_map();
            if (const auto it = cache.find(key); it != cache.end()) {
                if (it->second.file_size == file_size &&
                    it->second.mtime == mtime &&
                    it->second.bundle != nullptr) {
                    return it->second.bundle;
                }
            }
        }

        auto parsed = read_scene_bundle(path);
        if (!parsed) {
            return std::unexpected(parsed.error());
        }

        auto shared = std::make_shared<const SceneBundle>(std::move(*parsed));
        if (have_stat) {
            std::lock_guard<std::mutex> lock(scene_bundle_cache_mutex());
            scene_bundle_cache_map()[key] = SceneBundleCacheEntry{
                .file_size = file_size,
                .mtime = mtime,
                .bundle = shared,
            };
        }
        return shared;
    }

    void clear_scene_bundle_cache() {
        std::lock_guard<std::mutex> lock(scene_bundle_cache_mutex());
        scene_bundle_cache_map().clear();
    }

    std::optional<double> query_training_gpu_vram_gib() {
#ifndef GSPLAT_DELIVERY_MODE
        if (const auto env_gb = geosun::splat::core::environment::value("GSPLAT_VRAM_BUDGET_GB");
            env_gb && !env_gb->empty()) {
            char* end_ptr = nullptr;
            const double override_gb = std::strtod(env_gb->c_str(), &end_ptr);
            if (end_ptr != env_gb->c_str() && std::isfinite(override_gb) && override_gb > 0.0) {
                return override_gb;
            }
        }
#endif
        int device = geosun::splat::core::active_cuda_device();
        (void)cudaGetDevice(&device);
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) != cudaSuccess || prop.totalGlobalMem == 0) {
            (void)cudaGetLastError();
            return std::nullopt;
        }
        constexpr double kBytesPerGiB = 1024.0 * 1024.0 * 1024.0;
        return static_cast<double>(prop.totalGlobalMem) / kBytesPerGiB;
    }

    uint64_t compute_single_gpu_max_cap(const double vram_gb) noexcept {
        if (!std::isfinite(vram_gb) || vram_gb <= 0.0) {
            return 12'000'000ULL;
        }
        // With 8-bit non-Means joint Adam (22 B/splat saved) and compact AoS geometry grads,
        // safe single-GPU capacity scales at ~2.2M splats per usable GiB above the 2.5 GiB
        // WDDM/CUDA/rasterizer baseline (8 GiB -> 12.1M, 12 GiB -> 20.9M, 16 GiB -> 29.7M,
        // 24 GiB -> 47.3M, >=32 GiB -> 64M cap).
        return static_cast<uint64_t>(
            std::llround(std::clamp((vram_gb - 2.5) * 2'200'000.0, 4'000'000.0, 64'000'000.0) / 100'000.0) *
            100'000LL);
    }

    std::expected<void, std::string> apply_scene_bundle_policy(
        geosun::splat::core::param::TrainingParameters& params,
        const SceneBundle& bundle,
        const ScenePolicyOptions& options) {
        auto& opt = params.optimization;

        const bool explicit_use_depth_loss =
            options.explicit_use_depth_loss || params.overrides.has_optimization_key("use_depth_loss");
        const bool explicit_use_normal_loss =
            options.explicit_use_normal_loss || params.overrides.has_optimization_key("use_normal_loss");
        const bool explicit_cropbox =
            options.explicit_cropbox || params.overrides.cropbox.has_value();
        const bool explicit_steps_scaler =
            options.explicit_steps_scaler ||
            (params.overrides.has_optimization_key("steps_scaler") && !options.explicit_iterations.has_value());
        const std::optional<size_t> explicit_iterations =
            options.explicit_iterations
                ? options.explicit_iterations
                : ((params.overrides.has_optimization_key("iterations") && !explicit_steps_scaler)
                       ? std::optional<size_t>(opt.iterations)
                       : std::nullopt);
        const std::optional<int> explicit_max_cap =
            options.explicit_max_cap
                ? options.explicit_max_cap
                : (params.overrides.has_optimization_key("max_cap")
                       ? std::optional<int>(opt.max_cap)
                       : std::nullopt);

        if (!explicit_cropbox && !params.cropbox.has_value()) {
            if ((bundle.flags & SceneBundle::kFlagHasCropbox) != 0) {
                std::array<float, 6> box{};
                for (size_t i = 0; i < 6; ++i) {
                    const double v = bundle.cropbox[i];
                    if (!std::isfinite(v)) {
                        return std::unexpected("Invalid dataset metadata bounds");
                    }
                    box[i] = static_cast<float>(v);
                }
                if (!(box[0] < box[3] && box[1] < box[4] && box[2] < box[5])) {
                    return std::unexpected("Invalid dataset metadata bounds");
                }
                params.cropbox = box;
                if ((bundle.flags & SceneBundle::kFlagHasCropboxRotation) == 0) {
                    params.cropbox_rotation = std::nullopt;
                }
            }
            if ((bundle.flags & SceneBundle::kFlagHasCropboxRotation) != 0) {
                if (!params.cropbox.has_value()) {
                    return std::unexpected("Invalid dataset metadata rotation");
                }
                std::array<float, 3> rot{};
                for (size_t i = 0; i < 3; ++i) {
                    const double v = bundle.cropbox_rotation[i];
                    if (!std::isfinite(v)) {
                        return std::unexpected("Invalid dataset metadata rotation");
                    }
                    rot[i] = static_cast<float>(v);
                }
                params.cropbox_rotation = rot;
            }
        }

        if ((bundle.flags & SceneBundle::kFlagHasSupervision) == 0) {
            if (!explicit_use_depth_loss) {
                opt.use_depth_loss = false;
            }
            if (!explicit_use_normal_loss) {
                opt.use_normal_loss = false;
            }
        }
        // Mask training needs mask files; the bundle states whether GeosunPre delivered them.
        if ((bundle.flags & SceneBundle::kFlagHasMasks) == 0) {
            opt.mask_mode = geosun::splat::core::param::MaskMode::None;
        }

        const size_t registered =
            bundle.registered_images > 0 ? static_cast<size_t>(bundle.registered_images) : bundle.images.size();
        size_t train_images = registered;
        if (!options.lock_full_budget && !opt.full_budget_schedule &&
            opt.holds_out_eval_images() && params.dataset.test_every > 1 && registered > 1) {
            const size_t step = static_cast<size_t>(params.dataset.test_every);
            train_images = std::max<size_t>(1, registered - (registered + step - 1) / step);
        }

        size_t target_iters = opt.iterations;
        if (explicit_iterations) {
            target_iters = *explicit_iterations;
        } else if (options.apply_adaptive_schedule && !explicit_steps_scaler && train_images > 0) {
            const double raw = static_cast<double>(opt.iterations) *
                               std::pow(static_cast<double>(train_images) / 550.0, 0.6);
            const double clamped = std::clamp(raw, 20000.0, 120000.0);
            target_iters = static_cast<size_t>(std::llround(clamped / 1000.0) * 1000LL);
        }

        if (explicit_steps_scaler) {
            opt.iterations = target_iters;
        } else if (target_iters == opt.iterations) {
            opt.steps_scaler = 1.0f;
        } else {
            try {
                opt.steps_scaler = 1.0f;
                opt = opt.scaled_to_iterations(target_iters);
            } catch (const std::exception& e) {
                return std::unexpected(std::format("Invalid iteration schedule: {}", e.what()));
            }
        }

        if (options.apply_adaptive_schedule &&
            !params.overrides.has_optimization_key("exposure_correction_grid_start_iter") &&
            opt.bilateral_grid_active() &&
            opt.exposure_correction_grid_start_iter >= 0 &&
            train_images > 0) {
            // Give PPISP and base SH0 up to one full camera epoch (capped at 5% of iterations so
            // start_refine's 8% cap always preserves a >=3% BilateralGrid warmup gap) before
            // activating per-frame BilateralGrid.
            const size_t min_grid_start = std::min({
                train_images,
                (target_iters * 5u) / 100u,
                opt.stop_refine});
            if (static_cast<size_t>(opt.exposure_correction_grid_start_iter) < min_grid_start) {
                opt.exposure_correction_grid_start_iter = static_cast<int>(min_grid_start);
            }
        }

        if (options.apply_adaptive_schedule &&
            !params.overrides.has_optimization_key("start_refine") &&
            opt.bilateral_grid_active() &&
            train_images > 0) {
            const size_t grid_start = static_cast<size_t>(opt.exposure_correction_grid_start_iter);
            const size_t min_start_refine = std::min({
                grid_start + train_images,
                (target_iters * 8u) / 100u,
                opt.stop_refine});
            if (opt.start_refine < min_start_refine) {
                opt.start_refine = min_start_refine;
            }
        }

        if (options.apply_adaptive_schedule &&
            !params.overrides.has_optimization_key("sb_start_iter") &&
            opt.use_exposure_correction &&
            opt.exposure_correction_grid_start_iter >= 0 &&
            train_images > 0) {
            const size_t grid_start = static_cast<size_t>(opt.exposure_correction_grid_start_iter);
            const size_t min_sb_start = std::min<size_t>(
                grid_start + 3u * train_images,
                (target_iters * 30u) / 100u);
            if (static_cast<size_t>(opt.sb_start_iter) < min_sb_start) {
                opt.sb_start_iter = static_cast<int>(min_sb_start);
            }
        }

        if (explicit_max_cap) {
            opt.max_cap = *explicit_max_cap;
        } else if (options.apply_adaptive_schedule &&
                   (train_images > 0 || bundle.geom_point_count > 0 || bundle.init_point_count > 0)) {
            const double vram_gb =
                (options.vram_gb_override && std::isfinite(*options.vram_gb_override) &&
                 *options.vram_gb_override > 0.0)
                    ? *options.vram_gb_override
                    : query_training_gpu_vram_gib().value_or(12.0);
            const uint64_t cap_geom_coarse =
                bundle.geom_point_count > 0
                    ? static_cast<uint64_t>(std::llround(3.0 * static_cast<double>(bundle.geom_point_count)))
                    : 0ULL;
            const uint64_t cap_geom_init =
                bundle.init_point_count > 0
                    ? static_cast<uint64_t>(std::llround(2.0 * static_cast<double>(bundle.init_point_count)))
                    : 0ULL;
            const uint64_t cap_geom =
                (cap_geom_coarse > 0 || cap_geom_init > 0)
                    ? std::max(cap_geom_coarse, cap_geom_init)
                    : std::numeric_limits<uint64_t>::max();
            const uint64_t cap_views =
                train_images > 0
                    ? static_cast<uint64_t>(train_images) * 12000ULL
                    : std::numeric_limits<uint64_t>::max();
            const uint64_t cap_vram = compute_single_gpu_max_cap(vram_gb);
            const uint64_t scene_cap = std::min(cap_geom, cap_views);
            opt.max_cap = static_cast<int>(
                std::llround(std::clamp(static_cast<double>(scene_cap), 1500000.0,
                                        static_cast<double>(cap_vram)) /
                             100000.0) *
                100000LL);
        }

        opt.resolve_mrnf_capacity_defaults();
        return {};
    }

    PartitionPolicyDecision evaluate_partition_policy(
        const geosun::splat::core::param::TrainingParameters& params,
        const SceneBundle& bundle,
        const ScenePolicyOptions& options) {
        PartitionPolicyDecision d;
        d.vram_gb =
            (options.vram_gb_override && std::isfinite(*options.vram_gb_override) &&
             *options.vram_gb_override > 0.0)
                ? *options.vram_gb_override
                : query_training_gpu_vram_gib().value_or(12.0);
        d.single_gpu_max_cap = compute_single_gpu_max_cap(d.vram_gb);

        // Elastic hardware-adaptive per-block active splat budget scaled by GPU VRAM:
        //   <= 8 GiB: keep proven safe 8 GB redline (8 GiB -> 4.0M target / 5.8M max);
        //   > 8 GiB:  scale smoothly up to 48+ GiB (12 GiB -> 5.8M / 8.4M; 16 GiB -> 7.6M / 11.0M;
        //             24 GiB -> 11.2M / 16.2M; 32 GiB -> 14.8M / 21.5M; 48 GiB+ -> 16.0M / 23.2M).
        const double target_raw =
            (d.vram_gb <= 8.0)
                ? std::clamp((d.vram_gb - 2.5) * 720'000.0, 3'000'000.0, 4'000'000.0)
                : std::clamp(4'000'000.0 + (d.vram_gb - 8.0) * 450'000.0, 4'000'000.0, 16'000'000.0);
        d.target_block_splats = static_cast<uint64_t>(std::llround(target_raw / 100'000.0) * 100'000LL);
        const double max_raw = std::min(static_cast<double>(d.target_block_splats) * 1.45,
                                        static_cast<double>(d.single_gpu_max_cap) * 0.65);
        d.max_block_splats = std::max<uint64_t>(
            static_cast<uint64_t>(std::llround(max_raw / 100'000.0) * 100'000LL),
            d.target_block_splats + 1'000'000ULL);

        const size_t registered =
            bundle.registered_images > 0 ? static_cast<size_t>(bundle.registered_images) : bundle.images.size();
        size_t train_images = registered;
        if (!options.lock_full_budget && !params.optimization.full_budget_schedule &&
            params.optimization.holds_out_eval_images() && params.dataset.test_every > 1 && registered > 1) {
            const size_t step = static_cast<size_t>(params.dataset.test_every);
            train_images = std::max<size_t>(1, registered - (registered + step - 1) / step);
        }
        d.train_images = static_cast<uint64_t>(train_images);

        const uint64_t cap_geom_coarse =
            bundle.geom_point_count > 0
                ? static_cast<uint64_t>(std::llround(3.0 * static_cast<double>(bundle.geom_point_count)))
                : 0ULL;
        const uint64_t cap_geom_init =
            bundle.init_point_count > 0
                ? static_cast<uint64_t>(std::llround(2.0 * static_cast<double>(bundle.init_point_count)))
                : 0ULL;
        const uint64_t cap_geom =
            (cap_geom_coarse > 0 || cap_geom_init > 0)
                ? std::max(cap_geom_coarse, cap_geom_init)
                : 0ULL;
        const uint64_t cap_views =
            train_images > 0 ? static_cast<uint64_t>(train_images) * 12000ULL : 0ULL;

        if (cap_geom > 0 && cap_views > 0) {
            d.estimated_scene_cap = std::min(cap_geom, cap_views);
        } else {
            d.estimated_scene_cap = std::max(cap_geom, cap_views);
        }

        // Never partition when resuming a single-block checkpoint or running eval-only.
        if (params.resume_checkpoint.has_value() || !params.eval_only_model_path.empty()) {
            d.use_partitioning = false;
            d.reason = "checkpoint_or_eval_only";
            return d;
        }

#ifndef GSPLAT_DELIVERY_MODE
        if (geosun::splat::core::environment::flag("GSPLAT_DISABLE_PARTITION", false)) {
            d.use_partitioning = false;
            d.reason = "env_disabled";
            return d;
        }
        if (geosun::splat::core::environment::flag("GSPLAT_FORCE_PARTITION", false)) {
            d.use_partitioning = true;
            d.reason = "env_forced";
            return d;
        }
#endif

        // Explicit --max-cap override within single-GPU capacity stays on single-block fast path.
        const std::optional<int> explicit_cap =
            options.explicit_max_cap
                ? options.explicit_max_cap
                : (params.overrides.has_optimization_key("max_cap")
                       ? std::optional<int>(params.optimization.max_cap)
                       : std::nullopt);
        if (explicit_cap.has_value() &&
            *explicit_cap > 0 &&
            static_cast<uint64_t>(*explicit_cap) <= d.single_gpu_max_cap) {
            d.use_partitioning = false;
            d.reason = "explicit_max_cap_fits_single_gpu";
            return d;
        }

        // Auto-route to spatial partitioning only when estimated scene capacity exceeds
        // what a single GPU can safely hold natively.
        if (d.estimated_scene_cap > d.single_gpu_max_cap && registered >= 64u) {
            d.use_partitioning = true;
            d.reason = "scene_exceeds_single_gpu_vram";
        } else {
            d.use_partitioning = false;
            d.reason = "fits_single_gpu";
        }
        return d;
    }

} // namespace geosun::splat::io
