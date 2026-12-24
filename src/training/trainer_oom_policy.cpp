/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "trainer_step_internal.hpp"

namespace geosun::splat::training {

    Trainer::RetryDecision Trainer::classify_forward_retry(
        const geosun::splat::Error& forward_error,
        MutationStamp /*stamp*/,
        const unsigned attempts) noexcept {
        if (attempts >= 2) {
            return RetryDecision::DoNotRetry;
        }
        if (forward_error.code() != geosun::splat::ErrorCode::ResourceExhausted) {
            return RetryDecision::DoNotRetry;
        }
        return RetryDecision::RetryForwardOnce;
    }

    Trainer::StepOomRecovery Trainer::classify_step_oom(
        const geosun::splat::Error& step_error,
        const MutationStamp failed) noexcept {
        if (step_error.code() != geosun::splat::ErrorCode::ResourceExhausted) {
            return StepOomRecovery::Fail;
        }
        if (failed.refine_undone) {
            return StepOomRecovery::SkipRest;
        }
        // Optimizer and refinement commits can stop halfway through the model.
        if (failed.phase == StepPhase::OptimizerCommit || failed.phase == StepPhase::RefinementCommit) {
            return StepOomRecovery::Fail;
        }
        // Repeating a step that already committed would repeat its commit.
        return failed.persistent_commit ? StepOomRecovery::SkipRest : StepOomRecovery::RetryIteration;
    }

    // Splits shrink their parents before the children land, so an undone
    // refine is not repeated; the step is dropped and the next refine grows.
    void Trainer::post_backward_or_undo(const int iter, RenderOutput& render_output, bool& refine_undone) {
        if (!strategy_->is_refining(iter)) {
            strategy_->post_backward(iter, render_output);
            return;
        }
        strategy_->get_optimizer().flush_lazy_steps();
        const RefineRowSnapshot rows_before(
            strategy_->get_model(), strategy_->get_optimizer(),
            [this](const std::function<void(geosun::splat::core::Tensor&)>& visit) { strategy_->for_each_gaussian_row(visit); });
        try {
            strategy_->post_backward(iter, render_output);
        } catch (const geosun::splat::core::MemoryAllocationError&) {
            refine_undone = rows_before.restore();
            throw;
        }
    }

    geosun::splat::Status Trainer::recover_from_oom(const geosun::splat::Error& cause) {
        if (auto* arena = geosun::splat::core::GlobalArenaManager::instance().try_get_arena()) {
            const auto info = arena->get_memory_info();
            geosun::splat::core::log_arena_failure_vram_snapshot(
                "trainer.recover_from_oom", info.arena_capacity, info.peak_usage);
        } else {
            geosun::splat::core::log_arena_failure_vram_snapshot(
                "trainer.recover_from_oom", 0, 0);
        }
        const auto synchronize = [this] {
            return recovery_sync_for_testing_ ? recovery_sync_for_testing_()
                                              : cudaDeviceSynchronize();
        };
        const auto cuda_recovery_error = [&cause](const cudaError_t status,
                                                  const std::string_view operation) {
            return geosun::splat::make_error(geosun::splat::ErrorInit{
                                       .code = geosun::splat::ErrorCode::Internal,
                                       .domain = geosun::splat::ErrorDomain::CUDA,
                                       .user_message = "A CUDA error was detected while recovering from OOM.",
                                       .detail = std::format("{}: {}", operation, cudaGetErrorString(status)),
                                       .detection = LFS_SOURCE_SITE_CURRENT(),
                                       .native = geosun::splat::NativeError{
                                           geosun::splat::ErrorDomain::CUDA,
                                           static_cast<std::int64_t>(status),
                                           cudaGetErrorName(status),
                                       },
                                   })
                .with_suppressed(cause);
        };

        const cudaError_t sync_status = synchronize();
        if (sync_status != cudaSuccess) {
            return geosun::splat::Status::failure(cuda_recovery_error(
                sync_status, "cudaDeviceSynchronize during OOM recovery"));
        }
        static_cast<void>(cudaGetLastError());

        if (auto harvested = harvestLossReadbacks(true); !harvested) {
            auto typed = geosun::splat::from_legacy_expected<void>(
                std::move(harvested),
                geosun::splat::LegacyErrorContext{
                    .code = geosun::splat::ErrorCode::Internal,
                    .domain = geosun::splat::ErrorDomain::Training,
                    .operation = "harvest loss readbacks during OOM recovery",
                    .source = LFS_SOURCE_SITE_CURRENT(),
                });
            return geosun::splat::Status::failure(
                std::move(typed).error().with_suppressed(cause));
        }

        size_t free_vram_before = 0;
        size_t total_vram_before = 0;
        const bool have_vram_before =
            cudaMemGetInfo(&free_vram_before, &total_vram_before) == cudaSuccess;
        if (!have_vram_before) {
            (void)cudaGetLastError();
        }
        const size_t total_host = geosun::splat::io::get_total_physical_memory();
        const size_t avail_host_before = geosun::splat::io::get_available_physical_memory();

        release_step_scratch();
        clearEdgeWeightCache();
        clear_thin_structure_cache();
        host_camera_map_cache_.release_all();
        geosun::splat::core::GlobalArenaManager::instance().get_arena().full_reset();
        if (auto loader = getActiveImageLoader()) {
            loader->reclaim_idle_decoded_frames();
            const size_t cached_host_bytes = loader->get_stats().jpeg_cache_bytes;
            if (cached_host_bytes > 0) {
                bool host_commit_pressure =
                    total_host > 0 && avail_host_before < total_host / 4u;
#ifdef _WIN32
                // Under WDDM, CUDA allocations consume Windows system commit alongside
                // host RAM; an OOM while >=1 GiB VRAM was still free before recovery
                // points to host commit exhaustion rather than device VRAM exhaustion.
                host_commit_pressure =
                    host_commit_pressure ||
                    (have_vram_before && free_vram_before >= (size_t{1} << 30));
#endif
                const size_t drop_target =
                    host_commit_pressure
                        ? std::numeric_limits<size_t>::max()
                        : std::max<size_t>(cached_host_bytes / 2u, size_t{1});
                const size_t dropped = loader->release_host_cache(drop_target, /*allow_spill=*/false);
                if (dropped > 0 && host_commit_pressure) {
                    LOG_WARN(
                        "OOM recovery dropped {:.1f} MiB of image host cache "
                        "(pre-recovery host/commit {:.1f} GiB, pre-recovery free VRAM {:.1f} GiB)",
                        static_cast<double>(dropped) / (1024.0 * 1024.0),
                        static_cast<double>(avail_host_before) / double(1ULL << 30),
                        static_cast<double>(have_vram_before ? free_vram_before : 0u) / double(1ULL << 30));
                }
            }
        }
        geosun::splat::core::Tensor::trim_memory_pool();
        geosun::splat::core::release_lazy_direct_storage_ahead();

        const cudaError_t final_status = synchronize();
        if (final_status != cudaSuccess) {
            return geosun::splat::Status::failure(cuda_recovery_error(
                final_status, "cudaDeviceSynchronize after OOM recovery reset"));
        }
        static_cast<void>(cudaGetLastError());
        // Densification planned for less than this view needed; stop it from
        // taking the room the retry relies on.
        if (strategy_)
            strategy_->get_optimizer().raise_vram_growth_reserve(
                trainer_detail::kOomRecoveryReserveBytes);
        return {};
    }

} // namespace geosun::splat::training
