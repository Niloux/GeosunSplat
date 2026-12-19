/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "trainer.hpp"
#include "components/bilateral_grid.hpp"
#include "components/calibration_correction.hpp"
#include "components/holdout_appearance.hpp"
#include "components/ppisp.hpp"
#include "components/rolling_shutter.hpp"
#include "core/assert.hpp"
#include "core/camera_frame_normalizer.hpp"
#include "core/camera_views.hpp"
#include "core/checked_arithmetic.hpp"
#include "core/checkpoint_format.hpp"
#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/cuda/vmm_device_buffer.hpp"
#include "core/cuda_error.hpp"
#include "core/cuda_error_typed.hpp"
#include "core/environment.hpp"
#include "core/exif.hpp"
#include "core/image_io.hpp"
#include "core/lazy_direct_storage.hpp"
#include "core/logger.hpp"
#include "core/memory_pressure.hpp"
#include "core/native_fs.hpp"
#include "core/number_format.hpp"
#include "core/path_utils.hpp"
#include "core/provenance.hpp"
#include "core/scene.hpp"
#include "core/skybox_shell.hpp"
#include "core/splat_data_transform.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "core/tensor/internal/size_bucketed_pool.hpp"
#include "depth_anchor_cache.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "io/cache_image_loader.hpp"
#include "io/filesystem_utils.hpp"
#include "io/scene_bundle.hpp"
#include "kernels/densification_kernels.hpp"
#include "kernels/image_kernels.hpp"
#include "las_prior_sidecar.hpp"
#include "training/kernels/gut_regularization.cuh"
#include "training/kernels/ssim.cuh"
#include "training/joint_adam_codec.hpp"
#include "training/live_model_mutation_guard.hpp"
#include "training/morton_reorder.hpp"
#include "training/screen_share.cuh"
#include "training/sh_value_codec.hpp"
#include "training/vram_ledger.hpp"
#include "losses/losses.hpp"
#include "metrics/eval_mask.hpp"
#include "optimizer/adam_optimizer.hpp"
#include "training/depth_anchor/lens_priors.hpp"
#include "rasterization/gsplat/GeometryFeatures.h"
#include "rasterization/gsplat/Ops.h"
#include "rasterization/gsplat_rasterizer.hpp"
#include "strategies/mrnf.hpp"
#include "strategies/strategy_utils.hpp"
#include "training/kernels/background_sh.hpp"
#include "training/kernels/camera_loss_heatmap.cuh"
#include "training/kernels/depth_distortion_loss.hpp"
#include "training/kernels/depth_loss.hpp"
#include "training/kernels/grad_alpha.hpp"
#include "training/kernels/mask_preprocess.hpp"
#include "training/kernels/mrnf_kernels.hpp"
#include "training/kernels/normal_consistency_loss.hpp"
#include "training/kernels/normal_loss.hpp"
#include "training/kernels/roi_weight_map.hpp"
#include "training/training_setup.hpp"
#include "training_cropbox_mask.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <nvtx3/nvToolsExt.h>
#include <nvtx3/nvToolsExtCudaRt.h>
#include <optional>
#include <span>
#include <sstream>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace geosun::splat::training {

    [[nodiscard]] geosun::splat::core::PhotoExif read_photograph_exif(const geosun::splat::core::Camera& camera,
                                                            const std::filesystem::path& data_path);
    [[nodiscard]] std::vector<geosun::splat::core::PhotoExif> read_photograph_exif(
        std::span<const std::shared_ptr<geosun::splat::core::Camera>> cameras, const std::filesystem::path& data_path);
    [[nodiscard]] std::optional<std::chrono::local_days> capture_day(const geosun::splat::core::PhotoExif& exif);
    [[nodiscard]] std::string format_capture_day(std::chrono::local_days day);

    namespace trainer_detail {

        inline constexpr size_t kOomRecoveryReserveBytes = size_t{256} << 20;
        inline constexpr int kMaxStepOomBackoffMs = 2000;
        inline constexpr float CAMERA_LOSS_EMA_ALPHA = 0.2f;
        inline constexpr int CAMERA_LOSS_PUBLISH_INTERVAL = 16;
        inline constexpr int INVISIBLE_ITERATION_LIMIT = 1000;
        inline constexpr float kDepthLossFinalScale = 0.02f;
        inline constexpr float kDepthLossGradientTermWeight = 1.0f;
        inline constexpr int kVisRegStartIter = 3000;
        inline constexpr int kVisRegEndIter = 7000;
        inline constexpr int kSegSkyNullStartIter = 1500;
        inline constexpr int kSegSkyNullEndIter = 4500;

        template <typename Fn>
        class ScopeGuard {
        public:
            explicit ScopeGuard(Fn fn)
                : fn_(std::move(fn)) {}

            ScopeGuard(const ScopeGuard&) = delete;
            ScopeGuard& operator=(const ScopeGuard&) = delete;

            ScopeGuard(ScopeGuard&& other) noexcept
                : fn_(std::move(other.fn_)),
                  active_(other.active_) {
                other.active_ = false;
            }

            ScopeGuard& operator=(ScopeGuard&&) = delete;

            ~ScopeGuard() {
                if (active_) {
                    fn_();
                }
            }

            void release() noexcept { active_ = false; }

        private:
            Fn fn_;
            bool active_ = true;
        };

        template <typename Fn>
        inline ScopeGuard<Fn> makeScopeGuard(Fn fn) {
            return ScopeGuard<Fn>(std::move(fn));
        }

        struct NvtxIterationGuard {
            bool active = false;
            ~NvtxIterationGuard() {
                if (active)
                    nvtxRangePop();
            }
        };

        [[nodiscard]] inline kernels::DepthPriorType depth_prior_from_mode(const std::string_view mode) {
            if (mode == "ssi-disparity") {
                return kernels::DepthPriorType::Disparity;
            }
            if (mode == "ssi-depth") {
                return kernels::DepthPriorType::Depth;
            }
            return kernels::DepthPriorType::Auto;
        }

        [[nodiscard]] inline bool depth_prior_mode_supported(const std::string_view mode) {
            return mode == "ssi" || mode == "ssi-disparity" || mode == "ssi-depth";
        }

        [[nodiscard]] inline bool is_device_denominator_weight(const geosun::splat::core::Tensor& weight) {
            return weight.is_valid() && weight.ndim() == 2 && weight.dtype() == geosun::splat::core::DataType::Float32 &&
                   weight.device() == geosun::splat::core::Device::CUDA && weight.is_contiguous();
        }

        [[nodiscard]] inline float resolve_frame_photometric_weight(
            const std::optional<float> frame_weight_sidecar) {
            if (!frame_weight_sidecar.has_value())
                return 1.0f;
            const float weight = std::clamp(*frame_weight_sidecar, 0.0f, 1.0f);
            return weight < 0.9999f ? weight : 1.0f;
        }

        inline void scale_photometric_outputs(
            geosun::splat::core::Tensor& loss,
            geosun::splat::core::Tensor& grad_corrected,
            std::optional<geosun::splat::training::kernels::DecoupledRawGradient>* raw_gradient,
            const float frame_weight) {
            if (frame_weight >= 0.9999f)
                return;
            if (loss.is_valid())
                loss.mul_(frame_weight);
            if (grad_corrected.is_valid())
                grad_corrected.mul_(frame_weight);
            if (raw_gradient && raw_gradient->has_value()) {
                auto& raw = **raw_gradient;
                if (raw.precomputed.is_valid())
                    raw.precomputed.mul_(frame_weight);
                else
                    raw.scale *= frame_weight;
            }
        }

        [[nodiscard]] inline size_t tensor_reserved_bytes(const geosun::splat::core::Tensor& tensor) {
            if (!tensor.is_valid()) {
                return 0;
            }
            if (tensor.capacity() == 0 || tensor.ndim() == 0) {
                return tensor.bytes();
            }
            size_t row_elems = 1;
            if (tensor.ndim() > 1) {
                for (size_t dim = 1; dim < tensor.ndim(); ++dim) {
                    row_elems *= tensor.shape()[dim];
                }
            }
            return tensor.committed_rows() * row_elems * geosun::splat::core::dtype_size(tensor.dtype());
        }

        template <typename Entries>
        inline void add_tensor_entry(Entries& entries, std::string label, const geosun::splat::core::Tensor& tensor) {
            const size_t bytes = tensor_reserved_bytes(tensor);
            if (bytes > 0) {
                entries.emplace_back(std::move(label), bytes);
            }
        }

        struct WorkspaceDisclosure {
            size_t required = 0;
            size_t allocated = 0;
        };

        [[nodiscard]] inline WorkspaceDisclosure photometric_workspace_bytes(
            const losses::PhotometricLoss& photometric_loss) {
            const auto& arena = photometric_loss.arena();
            return {
                .required = arena.required_bytes(),
                .allocated = arena.allocated_bytes(),
            };
        }

        [[nodiscard]] inline size_t ssim_map_workspace_bytes(const kernels::SSIMMapWorkspace& workspace) {
            return tensor_reserved_bytes(workspace.ssim_map);
        }

        [[nodiscard]] inline bool live_vram_profiler_enabled() {
            return geosun::splat::diagnostics::VramProfiler::instance().enabled();
        }

        inline void record_vram_current(std::string_view scope,
                                        std::string_view label,
                                        const size_t bytes,
                                        const bool publish_zero = false,
                                        const geosun::splat::diagnostics::VramAllocationMethod method =
                                            geosun::splat::diagnostics::VramAllocationMethod::External) {
            if (bytes == 0 && !publish_zero) {
                return;
            }
            geosun::splat::diagnostics::VramProfiler::instance().recordCurrentBytes(scope, label, bytes, method);
        }

        inline void record_vram_tensor(std::string_view scope,
                                       std::string_view label,
                                       const geosun::splat::core::Tensor& tensor) {
            const auto method = tensor.external_storage_kind() == "cuda.direct"
                                    ? geosun::splat::diagnostics::VramAllocationMethod::Direct
                                : tensor.is_external_storage()
                                    ? geosun::splat::diagnostics::VramAllocationMethod::External
                                    : geosun::splat::diagnostics::VramAllocationMethod::Unknown;
            record_vram_current(scope, label, tensor_reserved_bytes(tensor), false, method);
        }

        inline void record_rasterizer_arena_disclosure(std::string_view scope) {
            auto* arena = geosun::splat::core::GlobalArenaManager::instance().try_get_arena();
            if (!arena) {
                return;
            }
            const auto info = arena->get_memory_info();
            record_vram_current(scope, "arena.capacity", info.arena_capacity);
            record_vram_current(scope, "arena.current_usage", info.current_usage);
            record_vram_current(scope, "arena.peak_usage", info.peak_usage);
            auto& profiler = geosun::splat::diagnostics::VramProfiler::instance();
            profiler.setGauge("vram.audit.rasterizer_arena.required_bytes",
                              static_cast<double>(info.required_bytes));
            profiler.setGauge("vram.audit.rasterizer_arena.allocated_bytes",
                              static_cast<double>(info.arena_capacity));
            profiler.setGauge("vram.audit.rasterizer_arena.current_usage_bytes",
                              static_cast<double>(info.current_usage));
        }

        inline void resize_rasterizer_arena_at_boundary(std::string_view boundary,
                                                        bool release_all) {
            auto* arena = geosun::splat::core::GlobalArenaManager::instance().try_get_arena();
            if (!arena) {
                return;
            }
            const bool resized = release_all
                                     ? arena->release_at_boundary()
                                     : arena->shrink_to_current_at_boundary();
            if (!resized) {
                LOG_WARN("Rasterizer arena {} boundary could not drain every CUDA device",
                         boundary);
            }
            if (release_all) {
                (void)release_gsplat_rasterizer_thread_local_caches();
                (void)gsplat_lfs::release_intersect_thread_local_cache();
                if (arena->using_external_backing()) {
                    geosun::splat::core::GlobalArenaManager::instance().clear_external_backing();
                }
            }
        }

        inline void record_vram_entries(std::string_view scope,
                                        const std::vector<std::pair<std::string, size_t>>& entries) {
            for (const auto& [name, bytes] : entries) {
                record_vram_current(scope, name, bytes);
            }
        }

        inline void record_pipeline_vram_breakdown(
            const std::shared_ptr<geosun::splat::io::PipelinedImageLoader>& loader) {
            if (!loader) {
                record_vram_current("io.pipeline", "output_queue.images", 0, true);
                record_vram_current("io.pipeline", "output_queue.masks", 0, true);
                record_vram_current("io.pipeline", "pending.images", 0, true);
                record_vram_current("io.pipeline", "pending.masks", 0, true);
                return;
            }
            const auto stats = loader->get_gpu_memory_stats();
            record_vram_current("io.pipeline", "output_queue.images", stats.output_image_bytes, true);
            record_vram_current("io.pipeline", "output_queue.masks", stats.output_mask_bytes, true);
            record_vram_current("io.pipeline", "pending.images", stats.pending_image_bytes, true);
            record_vram_current("io.pipeline", "pending.masks", stats.pending_mask_bytes, true);
        }

        inline void record_splat_vram_breakdown(const geosun::splat::core::SplatData& splat) {
            std::vector<std::pair<std::string, size_t>> entries;
            add_tensor_entry(entries, "means", splat.means());
            add_tensor_entry(entries, "sh0", splat.sh0());
            add_tensor_entry(entries, "shN", splat.shN());
            add_tensor_entry(entries, "sb_params", splat.sb_params_raw());
            add_tensor_entry(entries, "scaling", splat.scaling_raw());
            add_tensor_entry(entries, "rotation", splat.rotation_raw());
            add_tensor_entry(entries, "opacity", splat.opacity_raw());
            add_tensor_entry(entries, "deleted", splat.deleted());
            add_tensor_entry(entries, "densification_info", splat._densification_info);
            record_vram_entries("model.gaussians", entries);
        }

        inline void record_optimizer_vram_breakdown(const AdamOptimizer& optimizer) {
            geosun::splat::diagnostics::VramProfiler::instance().setGauge(
                "vram.audit.tensor.cuda_direct_live_bytes",
                static_cast<double>(geosun::splat::core::Tensor::cuda_direct_storage_live_bytes()));
            for (const auto type : AdamOptimizer::all_param_types()) {
                const auto* state = optimizer.get_state(type);
                if (!state) {
                    continue;
                }
                const std::string prefix =
                    type == ParamType::Means      ? "means"
                    : type == ParamType::Sh0      ? "sh0"
                    : type == ParamType::Scaling  ? "scaling"
                    : type == ParamType::Rotation ? "rotation"
                    : type == ParamType::Opacity  ? "opacity"
                                                  : "sb_params";
                record_vram_tensor("optimizer.adam", prefix + ".grad", state->grad);
                record_vram_tensor("optimizer.adam", prefix + ".exp_avg", state->exp_avg);
            }
        }

        inline void record_gsplat_vram_breakdown(const GsplatRasterizeContext& ctx,
                                                 const RenderOutput& output,
                                                 const geosun::splat::core::Tensor& gt_tile,
                                                 const geosun::splat::core::Tensor& bg_tile,
                                                 const geosun::splat::core::Tensor& tile_error_map) {
            constexpr std::string_view scope = "rasterizer.gsplat";
            if (auto* arena = geosun::splat::core::GlobalArenaManager::instance().try_get_arena()) {
                std::size_t frame_bytes = 0;
                for (const auto& buffer : arena->get_frame_buffers(ctx.frame_id)) {
                    frame_bytes += buffer.size;
                }
                record_vram_current(scope, "arena.frame_buffers", frame_bytes);
            }
            record_rasterizer_arena_disclosure(scope);
            if (ctx.isect_keys32_ptr != nullptr) {
                record_vram_current(scope, "forward.isect_keys32",
                                    static_cast<std::size_t>(ctx.n_isects) * sizeof(std::uint32_t));
                record_vram_current(scope, "forward.isect_ids", 0);
            } else {
                record_vram_current(scope, "forward.isect_keys32", 0);
                record_vram_current(scope, "forward.isect_ids",
                                    static_cast<std::size_t>(ctx.n_isects) * sizeof(std::int64_t));
            }
            record_vram_current(scope, "forward.flatten_ids",
                                static_cast<std::size_t>(ctx.n_isects) * sizeof(std::int32_t));
            const auto vmm_stats = gsplat_lfs::intersect_thread_local_cache_stats();
            record_vram_current(scope, "vmm.committed_bytes", vmm_stats.total_committed_bytes,
                                false, geosun::splat::diagnostics::VramAllocationMethod::Direct);
            auto& profiler = geosun::splat::diagnostics::VramProfiler::instance();
            profiler.setGauge("vram.audit.cuda.standalone_vmm_bytes",
                              static_cast<double>(geosun::splat::core::VmmDeviceBuffer::standalone_committed_bytes()));
            const auto proc_snap = profiler.snapshot().process;
            const std::size_t pool_slack =
                (proc_snap.cuda_pool_valid && proc_snap.cuda_pool_reserved > proc_snap.cuda_pool_used)
                    ? (proc_snap.cuda_pool_reserved - proc_snap.cuda_pool_used)
                    : 0;
            profiler.setGauge("vram.audit.cuda_pool.reserved_minus_used_bytes",
                              static_cast<double>(pool_slack));
            record_vram_tensor(scope, "output.image", output.image);
            record_vram_tensor(scope, "output.alpha", output.alpha);
            record_vram_tensor(scope, "camera.K_tensor", ctx.K_tensor);
            record_vram_tensor(scope, "camera.radial_cuda", ctx.radial_cuda);
            record_vram_tensor(scope, "camera.tangential_cuda", ctx.tangential_cuda);
            record_vram_tensor(scope, "camera.thin_prism_cuda", ctx.thin_prism_cuda);
            record_vram_tensor("train.inputs", "gt_tile", gt_tile);
            record_vram_tensor("train.inputs", "background_tile", bg_tile);
            record_vram_tensor("train.losses", "densification_error_map.live", tile_error_map);
        }

        inline void syncTrainingSceneTopology(geosun::splat::core::Scene* const scene,
                                              const geosun::splat::core::SplatData& model,
                                              const bool notify_viewport = true) {
            if (!scene) {
                return;
            }
            scene->syncTrainingModelTopology(static_cast<size_t>(model.size()), notify_viewport);
        }

        inline size_t reported_gaussian_count(const geosun::splat::core::SplatData& model) {
            const size_t count = model.size();
            return count - std::min(count, model.deleted_count());
        }

        [[nodiscard]] inline std::array<float, 3> lerp_color(const std::array<float, 3>& a,
                                                             const std::array<float, 3>& b,
                                                             const float t) {
            return {
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t};
        }

        [[nodiscard]] inline std::array<float, 3> camera_loss_color(const float t) {
            constexpr std::array<float, 3> BEST{0.10f, 0.84f, 0.24f};
            constexpr std::array<float, 3> WORST{0.90f, 0.16f, 0.16f};
            return lerp_color(BEST, WORST, std::clamp(t, 0.0f, 1.0f));
        }

        [[nodiscard]] inline float inv_weight_piecewise(const int step, const int max_steps) {
            const float phase = std::max(0.f, std::min(1.f, step / float(std::max(1, max_steps))));
            const float limit_hi = 1.0f / 4.0f;
            const float limit_mid = 2.0f / 4.0f;
            const float limit_lo = 3.0f / 4.0f;
            const float weight_hi = 1.0f;
            const float weight_mid = 0.5f;
            const float weight_lo = 0.0f;
            if (phase < limit_hi) {
                return weight_hi;
            } else if (phase < limit_mid) {
                const float t = (phase - limit_hi) / (limit_mid - limit_hi);
                return weight_hi + (weight_mid - weight_hi) * t;
            } else {
                const float t = (phase - limit_mid) / (limit_lo - limit_mid);
                return weight_mid + (weight_lo - weight_mid) * t;
            }
        }

        [[nodiscard]] std::vector<std::pair<int, float>> collect_ppisp_exif_evs(
            const CameraDataset& dataset,
            const PPISP& ppisp,
            const std::filesystem::path& data_path);

    } // namespace trainer_detail

    struct Trainer::TrainStepContext {
        int iter = 0;
        geosun::splat::core::Camera* cam = nullptr;
        geosun::splat::core::Tensor gt_image;
        geosun::splat::core::Tensor source_gt;
        geosun::splat::core::Tensor stable_gt;
        std::stop_token stop_token{};

        StepPhase* current_phase = nullptr;
        bool* persistent_commit = nullptr;
        bool* refine_undone = nullptr;

        const geosun::splat::core::param::OptimizationParameters* step_params_ptr = nullptr;
        AdamOptimizer* gaussian_optimizer = nullptr;

        geosun::splat::core::Tensor* bg_ptr = nullptr;
        geosun::splat::core::Tensor bg_image;
        geosun::splat::core::Tensor gt_tile;
        geosun::splat::core::Tensor bg_tile;
        std::optional<BackgroundSHMask> skybox_mask;
        bool closed_black_skybox = false;

        LossBreakdownTensors loss_breakdown{};
        bool capture_breakdown = false;
        RenderOutput r_output{};
        CalibrationCorrection* fit = nullptr;
        CalibrationCorrection* learning_fit = nullptr;
        int tiles_processed = 0;

        bool known_ppisp_camera = false;
        int ppisp_cam_idx = -1;
        bool use_pixel_error_densification = false;
        bool use_ssim_error = false;
        bool update_gaussians_this_iter = false;
        bool skybox_learns = false;
        bool refining_this_step = false;
        bool morton_due = false;

        bool normal_supervision_started = false;
        float normal_loss_weight_now = 0.0f;
        bool skybox_grad_accumulated = false;

        GsplatColorVarianceLoss color_variance{};
        geosun::splat::core::Tensor reported_image_loss;
        geosun::splat::core::Tensor region_image_loss;

        bool run_gut_gaussian_backward = false;
        bool has_segment_sky_mask = false;
        float gut_visible_opacity_weight = 0.0f;
        float gut_sky_nullspace_weight = 0.0f;
        geosun::splat::core::Tensor gut_view_compensation;
        geosun::splat::core::Tensor gut_sky_nullspace_eligible;
        bool regularize_rendered_only = false;
        bool gut_rendered_only = false;
        geosun::splat::core::Tensor blend_peak_rows;
        geosun::splat::core::Tensor behind_distrust_rows;
        geosun::splat::core::Tensor behind_step_front_rows;
        geosun::splat::core::Tensor behind_step_back_rows;
        geosun::splat::core::Tensor behind_step_confirm_rows;
        geosun::splat::core::Tensor edge_score_scratch;
        geosun::splat::core::Tensor edge_weight_map;
        geosun::splat::core::Tensor fused_scale_reg_loss_gpu;
        geosun::splat::core::Tensor fused_erank_reg_loss_gpu;
        geosun::splat::core::Tensor fused_dc_reg_loss_gpu;

        RenderOutput output{};
        std::optional<GsplatRasterizeContext> gsplat_ctx;
        bool tile_context_cleaned = false;
        bool tile_context_released = false;

        geosun::splat::core::Tensor roi_weight;
        geosun::splat::core::Tensor opacity_roi_weight;
        geosun::splat::core::Tensor roi_report_weight;
        bool fuse_gut_shN = false;
        geosun::splat::core::Tensor corrected_structure;

        [[nodiscard]] const geosun::splat::core::param::OptimizationParameters& step_params() const {
            return *step_params_ptr;
        }

        void accum_term(geosun::splat::core::Tensor& dst, const geosun::splat::core::Tensor& src) const {
            if (capture_breakdown && src.is_valid() && src.numel() > 0)
                dst = dst.is_valid() ? (dst + src) : src;
        }

        void release_loss_scratch(Trainer& trainer) const {
            trainer.loss_step_scratch_ = {};
            trainer.thin_structure_workspace_.release_step_scratch();
            trainer.photometric_loss_.arena().release_step_scratch();
        }

        void cleanup_tile_context(Trainer& trainer) {
            if (tile_context_cleaned || tile_context_released) {
                return;
            }
            tile_context_cleaned = true;
            release_loss_scratch(trainer);
            if (gsplat_ctx) {
                auto& arena = geosun::splat::core::GlobalArenaManager::instance().get_arena();
                gsplat_ctx->isect_ids_ptr = nullptr;
                gsplat_ctx->isect_keys32_ptr = nullptr;
                gsplat_ctx->flatten_ids_ptr = nullptr;
                gsplat_ctx->tile_order_ptr = nullptr;
                arena.end_frame(gsplat_ctx->frame_id, geosun::splat::core::getCurrentCUDAStream());
                gsplat_ctx.reset();
            }
        }

        void release_tile_context_guard() noexcept {
            tile_context_released = true;
        }
    };

} // namespace geosun::splat::training
