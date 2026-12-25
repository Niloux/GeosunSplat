/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/mesh_flow.hpp"

#ifdef GSPLAT_ENABLE_MESH

#include "app/training_session.hpp"
#include "core/cuda_device.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "mesh/mesh_input.hpp"
#include "mesh/mesh_pipeline.hpp"
#include "training/rasterization/gsplat_rasterizer.hpp"
#include "training/training_setup.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <exception>
#include <format>
#include <mutex>
#include <shared_mutex>
#include <utility>

namespace geosun::splat::gui {

    namespace {

        [[nodiscard]] bool has_ply_extension(const std::filesystem::path& path) {
            std::string ext = core::path_to_utf8(path.extension());
            std::transform(ext.begin(), ext.end(), ext.begin(), [](const unsigned char c) {
                return static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            });
            return ext == ".ply";
        }

        [[nodiscard]] std::filesystem::path resolve_output_dir(
            const std::filesystem::path& output_path,
            const mesh::MeshOutputFormat format) {
            if (format == mesh::MeshOutputFormat::Ply && has_ply_extension(output_path)) {
                return output_path.parent_path();
            }
            return output_path;
        }

        [[nodiscard]] std::filesystem::path normalize_dir_no_trailing_sep(
            const std::filesystem::path& path) {
            std::filesystem::path norm = path.lexically_normal();
            if (norm.empty()) {
                return norm;
            }
            const std::filesystem::path root = norm.root_path();
            while (norm != root && !norm.has_filename()) {
                const std::filesystem::path trimmed = norm.parent_path();
                if (trimmed == norm) {
                    break;
                }
                norm = trimmed;
            }
            return norm;
        }

        [[nodiscard]] std::filesystem::path resolve_page_scratch_dir(
            const std::filesystem::path& output_dir) {
            const std::filesystem::path norm = normalize_dir_no_trailing_sep(output_dir);
            if (norm.empty()) {
                return std::filesystem::path(".");
            }
            const std::filesystem::path parent = norm.parent_path();
            if (!parent.empty() && parent != norm.root_path()) {
                return parent;
            }
            return norm;
        }

        [[nodiscard]] core::Tensor clone_core_tensor_cuda_f32(const core::Tensor& src) {
            core::Tensor t = (src.device() == core::Device::CUDA) ? src : src.to(core::Device::CUDA);
            if (t.dtype() != core::DataType::Float32) {
                t = t.to(core::DataType::Float32);
            }
            return t.contiguous().clone();
        }

        [[nodiscard]] std::expected<std::unique_ptr<core::SplatData>, std::string>
        clone_diffuse_snapshot_locked(const core::SplatData& mdl) {
            const size_t n = static_cast<size_t>(mdl.size());
            if (n == 0u) {
                return std::unexpected("当前高斯模型为空，无法生成网格");
            }
            if (!mdl.means_raw().is_valid() || !mdl.sh0_raw().is_valid() ||
                !mdl.scaling_raw().is_valid() || !mdl.rotation_raw().is_valid() ||
                !mdl.opacity_raw().is_valid()) {
                return std::unexpected("当前高斯模型缺少必要张量（means/sh0/scaling/rotation/opacity）");
            }

            try {
                core::Tensor means = clone_core_tensor_cuda_f32(mdl.means_raw());
                core::Tensor sh0 = clone_core_tensor_cuda_f32(mdl.sh0_raw());
                if (sh0.ndim() == 2 && sh0.shape()[1] == 3u) {
                    sh0 = sh0.reshape({static_cast<int>(n), 1, 3});
                }
                core::Tensor shN = core::Tensor::empty({n, 0, 3}, core::Device::CUDA);
                core::Tensor scaling = clone_core_tensor_cuda_f32(mdl.scaling_raw());
                core::Tensor rotation = clone_core_tensor_cuda_f32(mdl.rotation_raw());
                core::Tensor opacity = clone_core_tensor_cuda_f32(mdl.opacity_raw());

                auto snapshot = std::make_unique<core::SplatData>(
                    0,
                    std::move(means),
                    std::move(sh0),
                    std::move(shN),
                    std::move(scaling),
                    std::move(rotation),
                    std::move(opacity),
                    mdl.get_scene_scale());

                if (mdl.has_deleted_mask() && mdl.deleted_mask_matches_size()) {
                    core::Tensor del = mdl.deleted();
                    if (del.device() != core::Device::CUDA) {
                        del = del.to(core::Device::CUDA);
                    }
                    if (del.dtype() != core::DataType::Bool) {
                        del = del.to(core::DataType::Bool);
                    }
                    snapshot->deleted() = del.contiguous().clone();
                    snapshot->deleted().set_name("splat.deleted_mask");
                    snapshot->refresh_deleted_count();
                }

                snapshot->detach_from_streams();
                if (const cudaError_t sync_err = cudaDeviceSynchronize(); sync_err != cudaSuccess) {
                    return std::unexpected(std::format(
                        "CUDA 快照同步失败: {}", cudaGetErrorString(sync_err)));
                }
                return snapshot;
            } catch (const std::exception& e) {
                return std::unexpected(std::format("克隆高斯快照失败: {}", e.what()));
            }
        }

        struct WorkerRasterCacheCleanup {
            ~WorkerRasterCacheCleanup() {
                (void)training::release_gsplat_rasterizer_thread_local_caches();
            }
        };

    } // namespace

    const char* mesh_stage_label_zh(const mesh::MeshStage stage) noexcept {
        switch (stage) {
        case mesh::MeshStage::Loading:
            return "准备数据";
        case mesh::MeshStage::Extracting:
            return "提取表面";
        case mesh::MeshStage::Cleaning:
            return "网格净化";
        case mesh::MeshStage::Tiling:
            return "四叉树分块";
        case mesh::MeshStage::Unwrapping:
            return "UV 展平";
        case mesh::MeshStage::Baking:
            return "纹理烘焙";
        case mesh::MeshStage::Exporting:
            return "导出文件";
        }
        return "准备数据";
    }

    std::expected<std::unique_ptr<core::SplatData>, std::string>
    snapshot_session_splats_for_mesh(app::TrainingSession& session) {
        if (session.isLoading()) {
            return std::unexpected("正在加载数据，请稍候");
        }
        if (session.isExporting()) {
            return std::unexpected("当前正在导出模型，请等待导出完成");
        }
        if (session.isTrainerBusyForModelOps()) {
            return std::unexpected("训练进行中或正在停止，请先暂停或停止训练");
        }
        if (session.is_evaluating()) {
            return std::unexpected("正在执行手动评估，请等待或取消评估后再生成网格");
        }

        if (auto* trainer = session.trainerPtr()) {
            // Preserve lock order: render_mutex_ before model_access_mutex_.
            std::shared_lock<std::shared_mutex> rlock(trainer->getRenderMutex());
            std::shared_lock<std::shared_mutex> mlock(trainer->getModelAccessMutex());
            if (const cudaError_t sync_err = cudaStreamSynchronize(trainer->trainingStream());
                sync_err != cudaSuccess) {
                return std::unexpected(std::format(
                    "同步训练流失败: {}", cudaGetErrorString(sync_err)));
            }
            std::expected<std::unique_ptr<core::SplatData>, std::string> out =
                std::unexpected(std::string("当前没有可生成网格的高斯模型"));
            const auto st = training::with_final_export_model(
                *trainer,
                session.params(),
                [&](const core::SplatData& mdl) -> Status {
                    out = clone_diffuse_snapshot_locked(mdl);
                    return {};
                },
                /*apply_sb_strip=*/false);
            if (!st) {
                return std::unexpected(format_for_developer(st.error()));
            }
            return out;
        }

        if (const auto* standalone = session.standaloneSplatPtr(); standalone && standalone->size() > 0) {
            return clone_diffuse_snapshot_locked(*standalone);
        }

        return std::unexpected("当前没有可生成网格的高斯模型");
    }

    MeshFlow::~MeshFlow() {
        shutdown();
    }

    bool MeshFlow::start(MeshJobRequest request, std::string& error_out) {
        if (active()) {
            error_out = "当前已有网格生成任务正在运行";
            return false;
        }
        if (worker_.joinable()) {
            worker_.join();
        }
        if (request.data_path.empty()) {
            error_out = "请选择原始数据集目录";
            return false;
        }
        std::error_code ec;
        if (!core::native_fs::is_directory(request.data_path, ec)) {
            error_out = std::format(
                "数据集目录不存在: '{}'", core::path_to_utf8(request.data_path));
            return false;
        }
        if (request.output_path.empty()) {
            error_out = "请填写或选择输出路径";
            return false;
        }
        if (!request.use_model_file && (!request.model_snapshot || request.model_snapshot->size() == 0)) {
            error_out = "当前没有可生成网格的高斯模型快照";
            return false;
        }
        if (request.use_model_file &&
            (request.model_path.empty() || !core::native_fs::is_regular_file(request.model_path, ec))) {
            error_out = std::format(
                "模型文件不存在: '{}'", core::path_to_utf8(request.model_path));
            return false;
        }
        if (const auto valid = request.settings.validate(); !valid) {
            error_out = valid.error();
            return false;
        }

        const std::filesystem::path output_dir =
            resolve_output_dir(request.output_path, request.settings.format);
        if (!output_dir.empty()) {
            core::native_fs::create_directories(output_dir, ec);
            if (ec) {
                error_out = std::format(
                    "无法创建输出目录 '{}': {}",
                    core::path_to_utf8(output_dir), ec.message());
                return false;
            }
        }
        request.settings.page_scratch_dir = resolve_page_scratch_dir(output_dir);

        stop_source_ = std::stop_source{};
        std::stop_token stop_tok = stop_source_.get_token();
        cancel_requested_.store(false, std::memory_order_release);
        start_time_ = std::chrono::steady_clock::now();

        {
            std::lock_guard<std::mutex> lk(mutex_);
            status_ = MeshFlowSnapshot{
                .active = true,
                .cancel_requested = false,
                .stage = mesh::MeshStage::Loading,
                .percent = 0.0f,
                .message = "正在准备数据集与原生分辨率相机...",
                .elapsed_seconds = 0.0,
                .output_path = request.output_path,
                .output_dir = output_dir,
            };
            pending_completion_.reset();
            worker_done_ = false;
        }
        active_.store(true, std::memory_order_release);

        try {
            worker_ = std::jthread([this, req = std::move(request), output_dir, stop_tok]() mutable {
                auto finish = [&](MeshFlowCompletion comp) {
                    const double elapsed =
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time_).count();
                    comp.elapsed_seconds = elapsed;
                    if (comp.action_dir.empty()) {
                        comp.action_dir = !comp.osgb_dir.empty()
                                              ? comp.osgb_dir
                                              : (!comp.ply_path.empty() ? comp.ply_path.parent_path() : output_dir);
                    }
                    {
                        std::lock_guard<std::mutex> lk(mutex_);
                        status_.active = false;
                        status_.elapsed_seconds = elapsed;
                        pending_completion_ = std::move(comp);
                        worker_done_ = true;
                    }
                    active_.store(false, std::memory_order_release);
                };

                try {
                    if (const cudaError_t dev_err = core::bind_active_cuda_device(); dev_err != cudaSuccess) {
                        finish(MeshFlowCompletion{
                            .succeeded = false,
                            .cancelled = false,
                            .error = std::format("CUDA 设备绑定失败: {}", cudaGetErrorString(dev_err)),
                        });
                        return;
                    }

                    // Release thread-local gsplat rasterizer caches after scene_res is destroyed.
                    WorkerRasterCacheCleanup raster_cleanup;

                    std::expected<mesh::MeshInputScene, std::string> scene_res;
                    if (req.use_model_file) {
                        scene_res = mesh::load_mesh_input(
                            req.model_path, req.data_path, req.settings, /*delivery_mode=*/false);
                    } else {
                        scene_res = mesh::load_mesh_dataset_for_model(
                            std::move(req.model_snapshot),
                            req.model_path,
                            req.data_path,
                            req.settings,
                            /*delivery_mode=*/false);
                    }

                    if (stop_tok.stop_requested()) {
                        finish(MeshFlowCompletion{.cancelled = true});
                        return;
                    }
                    if (!scene_res) {
                        LOG_ERROR("GUI mesh input loading failed: {}", scene_res.error());
                        finish(MeshFlowCompletion{
                            .succeeded = false,
                            .cancelled = false,
                            .error = scene_res.error(),
                        });
                        return;
                    }

                    auto on_progress = [this](const mesh::MeshProgressEvent& ev) {
                        std::lock_guard<std::mutex> lk(mutex_);
                        status_.stage = ev.stage;
                        status_.percent = std::clamp(ev.percent, 0.0f, 100.0f);
                        if (!ev.message.empty()) {
                            status_.message = ev.message;
                        }
                        status_.elapsed_seconds =
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time_).count();
                    };

                    auto build_res = mesh::run_mesh_pipeline(
                        *scene_res, req.output_path, req.settings, on_progress, stop_tok);
                    if (stop_tok.stop_requested()) {
                        finish(MeshFlowCompletion{.cancelled = true});
                        return;
                    }
                    if (!build_res) {
                        LOG_ERROR("GUI mesh generation failed: {}", build_res.error());
                        finish(MeshFlowCompletion{
                            .succeeded = false,
                            .cancelled = false,
                            .error = build_res.error(),
                        });
                        return;
                    }

                    LOG_INFO("GUI mesh generation completed (faces={} nodes={} pages={})",
                             build_res->stats.final_faces,
                             build_res->stats.hlod_node_count,
                             build_res->stats.texture_page_count);
                    finish(MeshFlowCompletion{
                        .succeeded = true,
                        .cancelled = false,
                        .ply_path = std::move(build_res->ply_path),
                        .osgb_path = std::move(build_res->osgb_path),
                        .osgb_dir = std::move(build_res->osgb_dir),
                        .stats = build_res->stats,
                    });
                } catch (const std::exception& e) {
                    if (stop_tok.stop_requested()) {
                        finish(MeshFlowCompletion{.cancelled = true});
                    } else {
                        LOG_ERROR("GUI mesh generation failed: {}", e.what());
                        finish(MeshFlowCompletion{
                            .succeeded = false,
                            .cancelled = false,
                            .error = e.what(),
                        });
                    }
                } catch (...) {
                    if (stop_tok.stop_requested()) {
                        finish(MeshFlowCompletion{.cancelled = true});
                    } else {
                        LOG_ERROR("GUI mesh generation failed with unknown error");
                        finish(MeshFlowCompletion{
                            .succeeded = false,
                            .cancelled = false,
                            .error = "网格生成发生未知异常",
                        });
                    }
                }
            });
        } catch (const std::exception& e) {
            {
                std::lock_guard<std::mutex> lk(mutex_);
                status_.active = false;
            }
            active_.store(false, std::memory_order_release);
            error_out = std::format("Failed to start mesh worker thread: {}", e.what());
            return false;
        }

        return true;
    }

    void MeshFlow::requestCancel() noexcept {
        if (!active()) {
            return;
        }
        cancel_requested_.store(true, std::memory_order_release);
        stop_source_.request_stop();
        std::lock_guard<std::mutex> lk(mutex_);
        status_.cancel_requested = true;
        status_.message = "正在取消任务并清理暂存资源...";
    }

    void MeshFlow::tick(const double /*now_sec*/) {
        bool should_join = false;
        {
            std::lock_guard<std::mutex> lk(mutex_);
            if (worker_done_) {
                should_join = true;
                worker_done_ = false;
            }
        }
        if (should_join && worker_.joinable()) {
            worker_.join();
        }
    }

    std::optional<MeshFlowCompletion> MeshFlow::consumeCompletion() {
        std::lock_guard<std::mutex> lk(mutex_);
        if (!pending_completion_.has_value()) {
            return std::nullopt;
        }
        auto out = std::move(pending_completion_);
        pending_completion_.reset();
        return out;
    }

    void MeshFlow::shutdown() noexcept {
        requestCancel();
        if (worker_.joinable()) {
            worker_.join();
        }
        std::lock_guard<std::mutex> lk(mutex_);
        status_.active = false;
        worker_done_ = false;
        active_.store(false, std::memory_order_release);
    }

    MeshFlowSnapshot MeshFlow::snapshot() const {
        std::lock_guard<std::mutex> lk(mutex_);
        MeshFlowSnapshot copy = status_;
        if (copy.active) {
            copy.elapsed_seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time_).count();
        }
        return copy;
    }

} // namespace geosun::splat::gui

#endif
