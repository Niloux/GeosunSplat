/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/training_session.hpp"

#include "app/runtime_context.hpp"
#include "core/checkpoint_format.hpp"
#include "core/cuda_device.hpp"
#include "core/cuda_error_typed.hpp"
#include "core/error.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/skybox_shell.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "io/cache_image_loader.hpp"
#include "io/exporter.hpp"
#include "io/formats/rad_lod_builder.hpp"
#include "io/loader.hpp"
#include "io/loaders/rad_loader.hpp"
#include "io/scene_bundle.hpp"
#include "io/scene_policy.hpp"
#include "training/checkpoint.hpp"
#include "training/components/rolling_shutter.hpp"
#include "training/joint_adam_codec.hpp"
#include "training/strategies/istrategy.hpp"
#include "training/training_setup.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <ctime>
#include <format>
#include <fstream>
#include <shared_mutex>
#include <utility>

namespace geosun::splat::app {

    namespace {
        double steady_now_sec() noexcept {
            return std::chrono::duration<double>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        }

        std::string to_lower_ascii(std::string s) {
            std::transform(s.begin(), s.end(), s.begin(), [](const unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            return s;
        }

        void try_attach_rolling_shutter(const std::filesystem::path& dir,
                                        const geosun::splat::core::param::OptimizationParameters& /*opt*/,
                                        geosun::splat::core::Scene& scene) {
            auto table = geosun::splat::training::read_rolling_shutter(dir);
            if (table && table->has_value()) {
                auto cams = scene.getAllCameras();
                if (auto res = geosun::splat::training::attach_rolling_shutter(**table, cams); !res) {
                    LOG_WARN("Rolling shutter attach skipped on preview load: {}", res.error());
                }
            }
        }

        EvalSummary eval_metrics_to_summary(const geosun::splat::training::EvalMetrics& ev) noexcept {
            return EvalSummary{
                .psnr = ev.psnr,
                .ssim = ev.ssim,
                .lpips = ev.lpips,
                .flip = ev.flip,
                .depth_absrel = ev.depth_absrel,
                .normal_angle_deg = ev.normal_angle_deg,
            };
        }

        EvalSummary eval_record_to_summary(const EvalHistoryRecord& rec) noexcept {
            return EvalSummary{
                .psnr = rec.psnr,
                .ssim = rec.ssim,
                .lpips = rec.lpips,
                .flip = rec.flip,
                .depth_absrel = rec.depth_absrel,
                .normal_angle_deg = rec.normal_angle_deg,
            };
        }

        struct ScopedRunLogFile {
            bool attached = false;
            ~ScopedRunLogFile() {
                if (attached) {
                    RunArtifacts::detach_run_log();
                }
            }
        };

        bool atomic_replace_checkpoint_file(const std::filesystem::path& tmp_path,
                                            const std::filesystem::path& dst_path,
                                            std::string& error_out) {
            std::error_code ec;
#ifdef _WIN32
            const auto tmp_native = geosun::splat::core::native_fs::native_path(tmp_path);
            const auto dst_native = geosun::splat::core::native_fs::native_path(dst_path);
            if (!MoveFileExW(tmp_native.c_str(), dst_native.c_str(),
                             MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
                const DWORD err = GetLastError();
                geosun::splat::core::native_fs::remove(tmp_path, ec);
                error_out = std::format("原子替换 Checkpoint 失败 (err={})", err);
                return false;
            }
#else
            geosun::splat::core::native_fs::rename(tmp_path, dst_path, ec);
            if (ec) {
                geosun::splat::core::native_fs::remove(tmp_path, ec);
                error_out = "原子替换 Checkpoint 失败: " + ec.message();
                return false;
            }
#endif
            return true;
        }

        void downsample_paired_avg(std::vector<float>& v) {
            const size_t n = v.size();
            if (n < 4) {
                return;
            }
            std::vector<float> out;
            out.reserve((n + 1) / 2 + 1);
            out.push_back(v.front());
            for (size_t i = 1; i + 1 < n - 1; i += 2) {
                out.push_back(0.5f * (v[i] + v[i + 1]));
            }
            if ((n - 2) % 2 == 1) {
                out.push_back(v[n - 2]);
            }
            out.push_back(v.back());
            v = std::move(out);
        }
    } // namespace

    struct TrainingSession::DxgiVramMonitor {
#ifdef _WIN32
        int bound_cuda_device = -1;
        Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter3;

        bool ensure_adapter() noexcept {
            int dev = 0;
            if (cudaGetDevice(&dev) != cudaSuccess) {
                return false;
            }
            if (adapter3 && bound_cuda_device == dev) {
                return true;
            }
            adapter3.Reset();
            bound_cuda_device = dev;

            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
                return false;
            }
            Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
            if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) || !factory) {
                return false;
            }
            for (UINT i = 0;; ++i) {
                Microsoft::WRL::ComPtr<IDXGIAdapter1> cand;
                if (factory->EnumAdapters1(i, &cand) == DXGI_ERROR_NOT_FOUND || !cand) {
                    break;
                }
                DXGI_ADAPTER_DESC1 desc{};
                if (FAILED(cand->GetDesc1(&desc))) {
                    continue;
                }
                if ((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0) {
                    continue;
                }
                static_assert(sizeof(prop.luid) == sizeof(desc.AdapterLuid));
                if (std::memcmp(&desc.AdapterLuid, prop.luid, sizeof(desc.AdapterLuid)) == 0) {
                    if (SUCCEEDED(cand.As(&adapter3)) && adapter3) {
                        return true;
                    }
                    break;
                }
            }
            return false;
        }

        bool query(uint64_t& used_bytes_out, uint64_t& budget_bytes_out) noexcept {
            if (!ensure_adapter()) {
                return false;
            }
            DXGI_QUERY_VIDEO_MEMORY_INFO info{};
            if (FAILED(adapter3->QueryVideoMemoryInfo(
                    0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
                return false;
            }
            used_bytes_out = static_cast<uint64_t>(info.CurrentUsage);
            budget_bytes_out = static_cast<uint64_t>(info.Budget);
            return true;
        }
#else
        bool query(uint64_t&, uint64_t&) noexcept { return false; }
#endif
    };

    TrainingTimingMetrics computeTrainingTiming(const TrainingStats& stats) noexcept {
        TrainingTimingMetrics out{};
        if (stats.is_partitioned) {
            if (stats.recent_iters_per_sec > 0.01 && std::isfinite(stats.recent_iters_per_sec)) {
                out.effective_ips = stats.recent_iters_per_sec;
                out.avg_ips = stats.recent_iters_per_sec;
            }
            if (stats.partition_eta_seconds.has_value() && std::isfinite(*stats.partition_eta_seconds)) {
                out.eta_seconds = *stats.partition_eta_seconds;
            } else {
                const int remaining = stats.total_iterations - stats.iteration;
                if (remaining > 0 && out.effective_ips > 0.01) {
                    out.eta_seconds = static_cast<double>(remaining) / out.effective_ips;
                }
            }
            return out;
        }
        const int session_iters = std::max(0, stats.iteration - stats.session_start_iter);
        if (stats.elapsed_seconds > 0.05 && session_iters > 0) {
            out.avg_ips = static_cast<double>(session_iters) / stats.elapsed_seconds;
        }
        if (stats.recent_iters_per_sec > 0.01 && std::isfinite(stats.recent_iters_per_sec)) {
            out.effective_ips = stats.recent_iters_per_sec;
        } else {
            out.effective_ips = out.avg_ips;
        }
        const int remaining = stats.total_iterations - stats.iteration;
        if (remaining > 0 && out.effective_ips > 0.01 && std::isfinite(out.effective_ips)) {
            out.eta_seconds = static_cast<double>(remaining) / out.effective_ips;
        }
        return out;
    }

    void TrainingClockTracker::reset(const int start_iter) noexcept {
        accum_sec_ = 0.0;
        clock_running_ = false;
        run_start_sec_ = 0.0;
        session_start_iter_ = std::max(0, start_iter);
        recent_iters_per_sec_ = 0.0;
        prev_stepping_ = false;
        speed_samples_.clear();
    }

    void TrainingClockTracker::start(const double now_sec) noexcept {
        if (!clock_running_) {
            run_start_sec_ = now_sec;
            clock_running_ = true;
        }
    }

    void TrainingClockTracker::pause(const double now_sec) noexcept {
        if (clock_running_) {
            if (now_sec > run_start_sec_) {
                accum_sec_ += (now_sec - run_start_sec_);
            }
            clock_running_ = false;
        }
        speed_samples_.clear();
        recent_iters_per_sec_ = 0.0;
        prev_stepping_ = false;
    }

    double TrainingClockTracker::elapsedSeconds(const double now_sec) const noexcept {
        double total = accum_sec_;
        if (clock_running_ && now_sec > run_start_sec_) {
            total += (now_sec - run_start_sec_);
        }
        return total;
    }

    void TrainingClockTracker::sampleProgress(const double now_sec,
                                              const int current_iter,
                                              const bool actively_stepping) {
        if (!actively_stepping) {
            if (prev_stepping_) {
                pause(now_sec);
            }
            return;
        }
        if (!prev_stepping_) {
            start(now_sec);
            prev_stepping_ = true;
            speed_samples_.clear();
        }
        const double elapsed = elapsedSeconds(now_sec);
        if (speed_samples_.empty() || current_iter > speed_samples_.back().second) {
            speed_samples_.emplace_back(elapsed, current_iter);
        }
        while (speed_samples_.size() > 2 &&
               (elapsed - speed_samples_.front().first) > 5.0) {
            speed_samples_.pop_front();
        }
        if (speed_samples_.size() >= 2) {
            const double dt_win = speed_samples_.back().first - speed_samples_.front().first;
            const int di_win = speed_samples_.back().second - speed_samples_.front().second;
            if (dt_win >= 0.4 && di_win >= 2) {
                recent_iters_per_sec_ = static_cast<double>(di_win) / dt_win;
            }
        }
    }

    TrainingSession::TrainingSession()
        : params_(default_training_parameters()),
          scene_(std::make_unique<geosun::splat::core::Scene>()) {}

    TrainingSession::~TrainingSession() {
        shutdown();
    }

    bool TrainingSession::initializeRuntime(std::string& error_out) {
        if (runtime_ready_) {
            return true;
        }
        try {
            initialize_training_runtime();
            runtime_ready_ = true;
            return true;
        } catch (const std::exception& ex) {
            error_out = ex.what();
            return false;
        }
    }

    void TrainingSession::joinWorker() {
        joinEvalWorker();
        if (train_thread_.joinable()) {
            train_thread_.request_stop();
        }
        if (trainer_) {
            trainer_->request_stop();
        }
        if (train_thread_.joinable()) {
            train_thread_.join();
        }
        waitPendingCheckpointWriter();
    }

    void TrainingSession::joinLoadWorker() {
        if (load_thread_.joinable()) {
            load_thread_.request_stop();
            load_thread_.join();
        }
    }

    void TrainingSession::joinEvalWorker() {
        eval_stop_source_.request_stop();
        if (eval_thread_.joinable()) {
            eval_thread_.request_stop();
            eval_thread_.join();
        }
        eval_in_progress_.store(false, std::memory_order_release);
    }

    void TrainingSession::resetTelemetryBuffers() {
        std::lock_guard<std::mutex> lk(telemetry_mutex_);
        last_render_dirty_iter_ = -1;
        last_recorded_iter_ = -1;
        resume_marker_iter_ = 0;
        tel_iters_.clear();
        tel_loss_total_.clear();
        tel_loss_photo_.clear();
        tel_loss_grad_.clear();
        tel_loss_depth_.clear();
        tel_loss_mask_.clear();
        tel_loss_normal_.clear();
        tel_loss_tv_.clear();
        tel_loss_color_var_.clear();
        tel_loss_other_reg_.clear();
        tel_splats_millions_.clear();
        telemetry_series_label_.clear();
        telemetry_revision_.fetch_add(1, std::memory_order_release);
    }

    void TrainingSession::appendLossSamplesLocked(
        const std::vector<geosun::splat::training::LossTelemetrySample>& samples) {
        bool appended = false;
        for (const auto& s : samples) {
            if (s.iter <= 0 || s.iter <= last_recorded_iter_ || !std::isfinite(s.total)) {
                continue;
            }
            last_recorded_iter_ = s.iter;
            if (tel_iters_.size() >= kMaxTelemetrySamples) {
                downsample_paired_avg(tel_iters_);
                downsample_paired_avg(tel_loss_total_);
                downsample_paired_avg(tel_loss_photo_);
                downsample_paired_avg(tel_loss_grad_);
                downsample_paired_avg(tel_loss_depth_);
                downsample_paired_avg(tel_loss_mask_);
                downsample_paired_avg(tel_loss_normal_);
                downsample_paired_avg(tel_loss_tv_);
                downsample_paired_avg(tel_loss_color_var_);
                downsample_paired_avg(tel_loss_other_reg_);
                downsample_paired_avg(tel_splats_millions_);
            }
            tel_iters_.push_back(static_cast<float>(s.iter));
            tel_loss_total_.push_back(s.total);
            tel_loss_photo_.push_back(s.photo);
            tel_loss_grad_.push_back(s.grad_res);
            tel_loss_depth_.push_back(s.depth);
            tel_loss_mask_.push_back(s.mask_reg);
            tel_loss_normal_.push_back(s.normal);
            tel_loss_tv_.push_back(s.tv_reg);
            tel_loss_color_var_.push_back(s.color_var);
            tel_loss_other_reg_.push_back(s.other_reg);
            tel_splats_millions_.push_back(static_cast<float>(s.active_splats) * 1.0e-6f);
            appended = true;
        }
        if (appended) {
            telemetry_revision_.fetch_add(1, std::memory_order_release);
        }
    }

    glm::dvec3 TrainingSession::estimateSceneExtentMeters(
        const std::optional<geosun::splat::training::TrainingCropBoxGeometry>& cropbox,
        const geosun::splat::core::PointCloud* pc,
        const geosun::splat::core::Scene* scene) {
        if (cropbox.has_value()) {
            const glm::dvec3 ext = glm::abs(glm::dvec3(cropbox->max) - glm::dvec3(cropbox->min));
            if (std::isfinite(ext.x) && std::isfinite(ext.y) && std::isfinite(ext.z) &&
                ext.x > 0.0 && ext.y > 0.0) {
                return ext;
            }
        }
        glm::dvec3 bmin(std::numeric_limits<double>::infinity());
        glm::dvec3 bmax(-std::numeric_limits<double>::infinity());
        bool any = false;
        if (pc && pc->size() > 0 && pc->means.is_valid()) {
            const auto cpu = pc->means.to(geosun::splat::core::DataType::Float32).cpu().contiguous();
            const float* ptr = cpu.ptr<float>();
            const int64_t n = pc->size();
            const int64_t step = std::max<int64_t>(1, n / 4096);
            for (int64_t i = 0; i < n; i += step) {
                const glm::dvec3 p(ptr[i * 3 + 0], ptr[i * 3 + 1], ptr[i * 3 + 2]);
                if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
                    continue;
                }
                bmin = glm::min(bmin, p);
                bmax = glm::max(bmax, p);
                any = true;
            }
        }
        if (!any && scene) {
            for (const auto& cam : scene->getAllCameras()) {
                if (!cam) continue;
                const auto pos = cam->cam_position().to(geosun::splat::core::DataType::Float32).cpu().contiguous();
                const float* p = pos.ptr<float>();
                const glm::dvec3 c(p[0], p[1], p[2]);
                if (!std::isfinite(c.x) || !std::isfinite(c.y) || !std::isfinite(c.z)) {
                    continue;
                }
                bmin = glm::min(bmin, c);
                bmax = glm::max(bmax, c);
                any = true;
            }
        }
        return any ? glm::max(bmax - bmin, glm::dvec3(0.0)) : glm::dvec3(0.0);
    }

    void TrainingSession::clearLoadedScene() {
        joinWorker();
        if (trainer_) {
            trainer_->shutdown();
            trainer_.reset();
        }
        {
            std::lock_guard<std::mutex> plk(partition_runner_mutex_);
            partition_runner_.reset();
            last_partition_snapshot_.reset();
            pending_rad_preview_.reset();
            active_tiles_manifest_path_.clear();
        }
        pending_rad_preview_attach_.store(false, std::memory_order_release);
        last_partition_stage_epoch_ = 0;
        standalone_splat_.reset();
        standalone_path_.clear();
        initial_pc_.reset();
        standalone_cameras_.clear();
        cropbox_geom_.reset();
        las_prior_sidecar_.reset();
        loaded_scene_bundle_.reset();
        scene_extent_m_ = glm::dvec3(0.0);
        policy_default_max_cap_ = 0;
        loaded_dataset_fingerprint_.reset();
        train_cam_count_ = 0;
        val_cam_count_ = 0;
        resetTelemetryBuffers();
        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            clock_tracker_.reset(0);
            last_eval_.reset();
            eval_records_.clear();
            pending_eval_completion_.reset();
            pending_run_completion_.reset();
            finalizing_stage_.clear();
            active_output_dir_.clear();
            last_checkpoint_path_.clear();
        }
        telemetry_revision_.fetch_add(1, std::memory_order_release);
        if (!scene_) {
            scene_ = std::make_unique<geosun::splat::core::Scene>();
        } else {
            scene_->clear();
        }
    }

    void TrainingSession::shutdown() {
        joinLoadWorker();
        joinWorker();
        waitPendingCheckpointWriter();
        if (export_thread_.joinable()) {
            export_thread_.request_stop();
            export_thread_.join();
        }
        if (trainer_) {
            trainer_->shutdown();
            trainer_.reset();
        }
        {
            std::lock_guard<std::mutex> plk(partition_runner_mutex_);
            partition_runner_.reset();
            last_partition_snapshot_.reset();
            pending_rad_preview_.reset();
            active_tiles_manifest_path_.clear();
        }
        standalone_splat_.reset();
        initial_pc_.reset();
        standalone_cameras_.clear();
        las_prior_sidecar_.reset();
        if (scene_) {
            scene_->clear();
        }
        std::lock_guard<std::mutex> dxgi_lk(dxgi_mutex_);
        dxgi_monitor_.reset();
    }

    void TrainingSession::countSceneCameras(const geosun::splat::core::Scene& scene,
                                            int& out_train_count,
                                            int& out_val_count) {
        out_train_count = 0;
        out_val_count = 0;
        for (const auto& cam : scene.getAllCameras()) {
            if (!cam) {
                continue;
            }
            if (cam->split() == geosun::splat::core::CameraSplit::Eval) {
                ++out_val_count;
            } else {
                ++out_train_count;
            }
        }
    }

    bool TrainingSession::loadConfigJson(const std::filesystem::path& path, std::string& error_out) {
        if (path.empty()) {
            error_out = "配置文件路径为空";
            return false;
        }
        const auto preserved_data = params_.dataset.data_path;
        const auto preserved_output = params_.dataset.output_path;
        const bool preserved_output_explicit = params_.dataset.output_path_explicit;

        auto loaded = geosun::splat::core::param::read_training_parameters_from_json(path, params_);
        if (!loaded) {
            error_out = geosun::splat::format_for_developer(loaded.error());
            LOG_ERROR("Failed to load config '{}': {}", geosun::splat::core::path_to_utf8(path), error_out);
            return false;
        }

        if (const auto norm = normalize_loaded_training_parameters(*loaded); !norm) {
            error_out = norm.error();
            LOG_ERROR("Invalid scaled config '{}': {}", geosun::splat::core::path_to_utf8(path), error_out);
            return false;
        }

        params_ = std::move(*loaded);
        if (params_.dataset.data_path.empty() && !preserved_data.empty()) {
            params_.dataset.data_path = preserved_data;
        }
        if (params_.dataset.output_path.empty()) {
            if (!preserved_output.empty() && preserved_output_explicit) {
                params_.dataset.output_path = preserved_output;
                params_.dataset.output_path_explicit = true;
            } else if (!params_.dataset.data_path.empty()) {
                params_.dataset.output_path = geosun::splat::core::param::default_dataset_output_path(params_.dataset.data_path);
            }
        }

        loaded_config_path_ = path;
        sync_eval_mode_from_params();
        LOG_INFO("Loaded training config: {}", geosun::splat::core::path_to_utf8(path));
        return true;
    }

    bool TrainingSession::saveConfigJson(const std::filesystem::path& path, std::string& error_out) const {
        if (path.empty()) {
            error_out = "输出配置路径为空";
            return false;
        }
        if (const auto res = geosun::splat::core::param::save_training_parameters_to_json(params_, path); !res) {
            error_out = res.error();
            return false;
        }
        LOG_INFO("Saved training config: {}", geosun::splat::core::path_to_utf8(path));
        return true;
    }

    bool TrainingSession::applyDatasetAutoConfig(
        const std::filesystem::path& dir,
        const std::filesystem::path& previous_data_path,
        const bool auto_load_config,
        bool& out_auto_loaded,
        std::string& error_out) {
        out_auto_loaded = false;
        if (!auto_load_config) {
            return true;
        }
        std::error_code ec;
        const auto bundle_path = dir / "scene.dat";
        if (!geosun::splat::core::native_fs::is_regular_file(bundle_path, ec)) {
            if (dir != previous_data_path) {
                params_.cropbox.reset();
                params_.cropbox_rotation.reset();
            }
            return true;
        }

        const auto bundle = geosun::splat::io::read_scene_bundle_cached(bundle_path);
        if (!bundle) {
            error_out = bundle.error();
            LOG_ERROR("Failed to auto-load dataset bundle '{}': {}",
                      geosun::splat::core::path_to_utf8(bundle_path), error_out);
            return false;
        }

        auto base_params = default_training_parameters();
        if (params_.dataset.output_path_explicit && !params_.dataset.output_path.empty()) {
            base_params.dataset.output_path = params_.dataset.output_path;
            base_params.dataset.output_path_explicit = true;
        }
        base_params.dataset.data_path = dir;

        if (const auto res = geosun::splat::io::apply_scene_bundle_policy(base_params, **bundle); !res) {
            error_out = res.error();
            LOG_ERROR("Failed to apply scene policy for '{}': {}",
                      geosun::splat::core::path_to_utf8(bundle_path), error_out);
            return false;
        }

        if (const auto norm = normalize_loaded_training_parameters(base_params, /*apply_step_scaling=*/false);
            !norm) {
            error_out = norm.error();
            LOG_ERROR("Invalid scene policy parameters for '{}': {}",
                      geosun::splat::core::path_to_utf8(bundle_path), error_out);
            return false;
        }

        params_ = std::move(base_params);
        params_.dataset.data_path = dir;
        if (!params_.dataset.output_path.empty()) {
            params_.dataset.output_path_explicit = true;
        } else {
            params_.dataset.output_path = geosun::splat::core::param::default_dataset_output_path(dir);
            params_.dataset.output_path_explicit = false;
        }

        loaded_config_path_.clear();
        out_auto_loaded = true;
        LOG_INFO("Auto-applied scene bundle policy: {} (iterations={}, max_cap={})",
                 geosun::splat::core::path_to_utf8(bundle_path),
                 params_.optimization.iterations,
                 params_.optimization.max_cap);
        return true;
    }

    bool TrainingSession::loadDataset(
        const std::filesystem::path& dir, std::string& error_out, const bool auto_load_config) {
        if (dir.empty()) {
            error_out = "数据集目录为空";
            return false;
        }
        std::string rt_err;
        if (!initializeRuntime(rt_err)) {
            error_out = rt_err;
            return false;
        }

        const auto previous_data_path = params_.dataset.data_path;
        joinLoadWorker();
        clearLoadedScene();

        bool config_auto_loaded = false;
        if (!applyDatasetAutoConfig(dir, previous_data_path, auto_load_config, config_auto_loaded, error_out)) {
            return false;
        }

        params_.dataset.data_path = dir;
        if (params_.dataset.output_path.empty() || !params_.dataset.output_path_explicit) {
            params_.dataset.output_path = geosun::splat::core::param::default_dataset_output_path(dir);
        }

        install_image_loader(params_.dataset.loading_params.use_cpu_memory);

        LOG_INFO("Loading dataset: {}", geosun::splat::core::path_to_utf8(dir));
        if (const auto res = geosun::splat::training::loadTrainingDataIntoScene(params_, *scene_); !res) {
            error_out = res.error();
            LOG_ERROR("Failed to load dataset '{}': {}", geosun::splat::core::path_to_utf8(dir), error_out);
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::Failed;
            last_error_ = error_out;
            return false;
        }

        try_attach_rolling_shutter(dir, params_.optimization, *scene_);
        countSceneCameras(*scene_, train_cam_count_, val_cam_count_);
        initial_pc_ = scene_->getInitialPointCloud();
        cropbox_geom_ = geosun::splat::training::resolve_training_cropbox_geom(*scene_);
        las_prior_sidecar_ = geosun::splat::training::read_las_prior_sidecar(dir);
        loaded_scene_bundle_.reset();
        if (const auto bundle_res = geosun::splat::io::read_scene_bundle_cached(dir / "scene.dat");
            bundle_res.has_value() && *bundle_res != nullptr) {
            loaded_scene_bundle_ = **bundle_res;
        }
        scene_extent_m_ = estimateSceneExtentMeters(cropbox_geom_, initial_pc_.get(), scene_.get());
        policy_default_max_cap_ = params_.optimization.max_cap;
        loaded_dataset_fingerprint_ = captureDatasetLoadFingerprint(params_);

        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::DatasetReady;
            last_error_.clear();
            eval_mode_ = params_.optimization.enable_eval
                             ? (params_.optimization.eval_steps.empty() ? EvalMode::FinalOnly : EvalMode::Periodic)
                             : EvalMode::Off;
        }
        LOG_INFO("Dataset ready: {} train + {} eval cameras, {} initial points",
                 train_cam_count_, val_cam_count_, initial_pc_ ? initial_pc_->size() : 0);
        return true;
    }

    bool TrainingSession::loadStandaloneFile(const std::filesystem::path& file, std::string& error_out) {
        if (file.empty()) {
            error_out = "文件路径为空";
            return false;
        }
        std::string rt_err;
        if (!initializeRuntime(rt_err)) {
            error_out = rt_err;
            return false;
        }

        joinLoadWorker();
        clearLoadedScene();

        const auto ext = to_lower_ascii(geosun::splat::core::path_to_utf8(file.extension()));
        if (ext == ".resume" || geosun::splat::core::load_checkpoint_header(file).has_value()) {
            auto splat_res = geosun::splat::core::load_checkpoint_splat_data(file);
            if (!splat_res) {
                error_out = splat_res.error();
                LOG_ERROR("Checkpoint load failed '{}': {}", geosun::splat::core::path_to_utf8(file), error_out);
                return false;
            }
            standalone_splat_ = std::make_shared<geosun::splat::core::SplatData>(std::move(*splat_res));
            if (auto ckpt_params = geosun::splat::core::load_checkpoint_params(file); ckpt_params) {
                params_ = std::move(*ckpt_params);
            }
            standalone_path_ = file;
            {
                std::lock_guard<std::mutex> lk(state_mutex_);
                state_ = SessionState::StandaloneReady;
                last_error_.clear();
            }
            LOG_INFO("Loaded checkpoint '{}' ({} splats)", geosun::splat::core::path_to_utf8(file), standalone_splat_->size());
            return true;
        }

        auto loader = geosun::splat::io::Loader::create();
        auto loaded = loader->load(file);
        if (!loaded) {
            error_out = loaded.error().format();
            LOG_ERROR("Load failed '{}': {}", geosun::splat::core::path_to_utf8(file), error_out);
            return false;
        }

        standalone_path_ = file;
        std::visit(
            [&](auto&& payload) {
                using T = std::decay_t<decltype(payload)>;
                if constexpr (std::is_same_v<T, std::shared_ptr<geosun::splat::core::SplatData>>) {
                    standalone_splat_ = payload;
                } else if constexpr (std::is_same_v<T, geosun::splat::io::LoadedScene>) {
                    initial_pc_ = payload.point_cloud;
                    standalone_cameras_.reserve(payload.cameras.size());
                    for (const auto& cam : payload.cameras) {
                        if (cam) {
                            standalone_cameras_.push_back(cam);
                        }
                    }
                    train_cam_count_ = static_cast<int>(standalone_cameras_.size());
                    val_cam_count_ = 0;
                }
            },
            loaded->data);

        if (!error_out.empty()) {
            return false;
        }

        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::StandaloneReady;
            last_error_.clear();
        }
        return true;
    }

    bool TrainingSession::startLoadDatasetAsync(
        const std::filesystem::path& dir, std::string& error_out, const bool auto_load_config) {
        if (dir.empty()) {
            error_out = "数据集目录为空";
            return false;
        }
        if (isExporting()) {
            error_out = "请等待当前导出任务完成";
            return false;
        }
        if (is_evaluating()) {
            error_out = "请等待或取消当前评估后再加载数据集";
            return false;
        }
        std::string rt_err;
        if (!initializeRuntime(rt_err)) {
            error_out = rt_err;
            return false;
        }

        const auto previous_data_path = params_.dataset.data_path;
        joinLoadWorker();
        clearLoadedScene();

        bool config_auto_loaded = false;
        if (!applyDatasetAutoConfig(dir, previous_data_path, auto_load_config, config_auto_loaded, error_out)) {
            return false;
        }

        params_.dataset.data_path = dir;
        if (params_.dataset.output_path.empty() || !params_.dataset.output_path_explicit) {
            params_.dataset.output_path = geosun::splat::core::param::default_dataset_output_path(dir);
        }
        install_image_loader(params_.dataset.loading_params.use_cpu_memory);

        const auto local_params = params_;
        {
            std::lock_guard<std::mutex> lk(load_mutex_);
            pending_load_.reset();
            loading_status_ = LoadingStatus{
                true,
                geosun::splat::core::path_to_utf8(dir.filename().empty() ? dir : dir.filename()),
                "正在读取 COLMAP 相机与稀疏点云...",
            };
        }
        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::Loading;
            last_error_.clear();
        }

        load_thread_ = std::jthread([this, dir, local_params, config_auto_loaded](std::stop_token) {
            (void)geosun::splat::core::bind_active_cuda_device();
            PendingLoadData out;
            out.ready = true;
            out.is_dataset = true;
            out.source_path = dir;
            out.params = local_params;
            out.config_auto_loaded = config_auto_loaded;
            out.scene = std::make_unique<geosun::splat::core::Scene>();

            LOG_INFO("Loading dataset (async): {}", geosun::splat::core::path_to_utf8(dir));
            if (const auto res = geosun::splat::training::loadTrainingDataIntoScene(out.params, *out.scene); !res) {
                out.success = false;
                out.error = res.error();
                LOG_ERROR("Failed to load dataset '{}': {}", geosun::splat::core::path_to_utf8(dir), out.error);
            } else {
                {
                    std::lock_guard<std::mutex> lk(load_mutex_);
                    loading_status_.stage = "正在构建相机视锥与空间范围...";
                }
                try_attach_rolling_shutter(dir, out.params.optimization, *out.scene);
                countSceneCameras(*out.scene, out.train_cam_count, out.val_cam_count);
                out.initial_pc = out.scene->getInitialPointCloud();
                out.cropbox_geom = geosun::splat::training::resolve_training_cropbox_geom(*out.scene);
                out.las_prior_sidecar = geosun::splat::training::read_las_prior_sidecar(dir);
                if (const auto bundle_res = geosun::splat::io::read_scene_bundle_cached(dir / "scene.dat");
                    bundle_res.has_value() && *bundle_res != nullptr) {
                    out.scene_bundle = **bundle_res;
                }
                out.scene_extent_m = estimateSceneExtentMeters(out.cropbox_geom, out.initial_pc.get(), out.scene.get());
                out.policy_default_max_cap = out.params.optimization.max_cap;
                out.success = true;
                LOG_INFO("Dataset ready: {} train + {} eval cameras, {} initial points",
                         out.train_cam_count, out.val_cam_count,
                         out.initial_pc ? out.initial_pc->size() : 0);
            }

            std::lock_guard<std::mutex> lk(load_mutex_);
            loading_status_.active = false;
            pending_load_ = std::move(out);
        });
        return true;
    }

    bool TrainingSession::startLoadStandaloneFileAsync(const std::filesystem::path& file, std::string& error_out) {
        if (file.empty()) {
            error_out = "文件路径为空";
            return false;
        }
        if (isExporting()) {
            error_out = "请等待当前导出任务完成";
            return false;
        }
        if (is_evaluating()) {
            error_out = "请等待或取消当前评估后再打开文件";
            return false;
        }
        std::string rt_err;
        if (!initializeRuntime(rt_err)) {
            error_out = rt_err;
            return false;
        }

        joinLoadWorker();
        clearLoadedScene();

        const auto local_params = params_;
        {
            std::lock_guard<std::mutex> lk(load_mutex_);
            pending_load_.reset();
            loading_status_ = LoadingStatus{
                true,
                geosun::splat::core::path_to_utf8(file.filename()),
                "正在解析 3D 高斯 / 点云文件...",
            };
        }
        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::Loading;
            last_error_.clear();
        }

        load_thread_ = std::jthread([this, file, local_params](std::stop_token) {
            (void)geosun::splat::core::bind_active_cuda_device();
            PendingLoadData out;
            out.ready = true;
            out.is_dataset = false;
            out.source_path = file;
            out.params = local_params;
            out.scene = std::make_unique<geosun::splat::core::Scene>();

            const auto ext = to_lower_ascii(geosun::splat::core::path_to_utf8(file.extension()));
            if (ext == ".resume" || geosun::splat::core::load_checkpoint_header(file).has_value()) {
                {
                    std::lock_guard<std::mutex> lk(load_mutex_);
                    loading_status_.stage = "正在加载训练 Checkpoint...";
                }
                auto splat_res = geosun::splat::core::load_checkpoint_splat_data(file);
                if (!splat_res) {
                    out.success = false;
                    out.error = splat_res.error();
                    LOG_ERROR("Checkpoint load failed '{}': {}", geosun::splat::core::path_to_utf8(file), out.error);
                } else {
                    out.standalone_splat = std::make_shared<geosun::splat::core::SplatData>(std::move(*splat_res));
                    if (auto ckpt_params = geosun::splat::core::load_checkpoint_params(file); ckpt_params) {
                        out.params = std::move(*ckpt_params);
                        out.update_params = true;
                    }
                    out.success = true;
                    LOG_INFO("Loaded checkpoint '{}' ({} splats)",
                             geosun::splat::core::path_to_utf8(file), out.standalone_splat->size());
                }
            } else {
                auto loader = geosun::splat::io::Loader::create();
                auto loaded = loader->load(file);
                if (!loaded) {
                    out.success = false;
                    out.error = loaded.error().format();
                    LOG_ERROR("Load failed '{}': {}", geosun::splat::core::path_to_utf8(file), out.error);
                } else {
                    std::visit(
                        [&](auto&& payload) {
                            using T = std::decay_t<decltype(payload)>;
                            if constexpr (std::is_same_v<T, std::shared_ptr<geosun::splat::core::SplatData>>) {
                                out.standalone_splat = payload;
                                out.success = true;
                            } else if constexpr (std::is_same_v<T, geosun::splat::io::LoadedScene>) {
                                out.initial_pc = payload.point_cloud;
                                out.standalone_cameras.reserve(payload.cameras.size());
                                for (const auto& cam : payload.cameras) {
                                    if (cam) {
                                        out.standalone_cameras.push_back(cam);
                                    }
                                }
                                out.train_cam_count = static_cast<int>(out.standalone_cameras.size());
                                out.val_cam_count = 0;
                                out.success = true;
                            } else {
                                out.success = false;
                                out.error = "精简查看器暂不支持 Mesh 文件显示";
                            }
                        },
                        loaded->data);
                }
            }

            std::lock_guard<std::mutex> lk(load_mutex_);
            loading_status_.active = false;
            pending_load_ = std::move(out);
        });
        return true;
    }

    LoadCompletion TrainingSession::consumeCompletedLoad() {
        LoadCompletion comp;
        std::optional<PendingLoadData> ready_data;
        {
            std::lock_guard<std::mutex> lk(load_mutex_);
            if (!pending_load_.has_value() || !pending_load_->ready) {
                return comp;
            }
            ready_data = std::move(pending_load_);
            pending_load_.reset();
        }

        if (load_thread_.joinable()) {
            load_thread_.join();
        }

        comp.completed = true;
        comp.is_dataset = ready_data->is_dataset;
        comp.path = ready_data->source_path;
        comp.success = ready_data->success;
        comp.error = ready_data->error;

        if (!ready_data->success) {
            if (ready_data->is_dataset) {
                params_.dataset.data_path.clear();
            }
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::Failed;
            last_error_ = ready_data->error;
            return comp;
        }

        scene_ = std::move(ready_data->scene);
        if (!scene_) {
            scene_ = std::make_unique<geosun::splat::core::Scene>();
        }

        if (ready_data->is_dataset) {
            standalone_path_.clear();
            standalone_splat_.reset();
            standalone_cameras_.clear();
            initial_pc_ = std::move(ready_data->initial_pc);
            cropbox_geom_ = std::move(ready_data->cropbox_geom);
            las_prior_sidecar_ = std::move(ready_data->las_prior_sidecar);
            loaded_scene_bundle_ = std::move(ready_data->scene_bundle);
            scene_extent_m_ = ready_data->scene_extent_m;
            policy_default_max_cap_ = ready_data->policy_default_max_cap;
            train_cam_count_ = ready_data->train_cam_count;
            val_cam_count_ = ready_data->val_cam_count;
            loaded_dataset_fingerprint_ = captureDatasetLoadFingerprint(ready_data->params);
            comp.has_splats = false;
            comp.has_point_cloud = (initial_pc_ != nullptr && initial_pc_->size() > 0);
            comp.config_auto_loaded = ready_data->config_auto_loaded;
            const EvalMode loaded_eval_mode =
                ready_data->params.optimization.enable_eval
                    ? (ready_data->params.optimization.eval_steps.empty() ? EvalMode::FinalOnly : EvalMode::Periodic)
                    : EvalMode::Off;
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::DatasetReady;
            last_error_.clear();
            eval_mode_ = loaded_eval_mode;
        } else {
            params_.dataset.data_path.clear();
            standalone_path_ = ready_data->source_path;
            standalone_splat_ = std::move(ready_data->standalone_splat);
            initial_pc_ = std::move(ready_data->initial_pc);
            standalone_cameras_ = std::move(ready_data->standalone_cameras);
            train_cam_count_ = ready_data->train_cam_count;
            val_cam_count_ = ready_data->val_cam_count;
            loaded_dataset_fingerprint_ = captureDatasetLoadFingerprint(ready_data->params);
            if (ready_data->update_params) {
                params_ = std::move(ready_data->params);
                comp.params_updated = true;
            }
            comp.has_splats = (standalone_splat_ != nullptr && standalone_splat_->size() > 0);
            comp.has_point_cloud = (initial_pc_ != nullptr && initial_pc_->size() > 0);
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::StandaloneReady;
            last_error_.clear();
        }
        return comp;
    }

    LoadingStatus TrainingSession::loadingStatus() const {
        std::lock_guard<std::mutex> lk(load_mutex_);
        return loading_status_;
    }

    bool TrainingSession::isLoading() const {
        std::lock_guard<std::mutex> lk(load_mutex_);
        return loading_status_.active;
    }

    bool TrainingSession::isExporting() const {
        std::lock_guard<std::mutex> lk(export_mutex_);
        return export_status_.active;
    }

    TrainingSession::DatasetLoadFingerprint TrainingSession::captureDatasetLoadFingerprint(
        const geosun::splat::core::param::TrainingParameters& p) {
        const auto& ds = p.dataset;
        const auto& opt = p.optimization;
        return DatasetLoadFingerprint{
            .data_path = ds.data_path,
            .images = ds.images,
            .resize_factor = ds.resize_factor,
            .max_width = ds.max_width,
            .min_track_length = ds.min_track_length,
            .test_every = ds.test_every,
            .load_masks = (opt.mask_mode != geosun::splat::core::param::MaskMode::None),
            .load_depths = (opt.use_depth_loss && opt.depth_loss_weight > 0.0f),
            .load_normals = ((opt.use_normal_loss && opt.normal_loss_weight > 0.0f) || opt.enable_eval),
            .holds_out_eval_images = opt.holds_out_eval_images(),
            .enable_eval = opt.enable_eval,
            .eval_all = opt.eval_all,
        };
    }

    bool TrainingSession::needsDatasetReload() const noexcept {
        if (params_.dataset.data_path.empty() || !scene_ || !scene_->hasTrainingData()) {
            return false;
        }
        if (!loaded_dataset_fingerprint_.has_value()) {
            return true;
        }
        const auto& fp = *loaded_dataset_fingerprint_;
        const auto& ds = params_.dataset;
        const auto& opt = params_.optimization;
        const bool load_masks = (opt.mask_mode != geosun::splat::core::param::MaskMode::None);
        const bool load_depths = (opt.use_depth_loss && opt.depth_loss_weight > 0.0f);
        const bool load_normals = ((opt.use_normal_loss && opt.normal_loss_weight > 0.0f) || opt.enable_eval);
        return fp.data_path.native() != ds.data_path.native() ||
               fp.images != ds.images ||
               fp.resize_factor != ds.resize_factor ||
               fp.max_width != ds.max_width ||
               fp.min_track_length != ds.min_track_length ||
               fp.test_every != ds.test_every ||
               fp.load_masks != load_masks ||
               fp.load_depths != load_depths ||
               fp.load_normals != load_normals ||
               fp.holds_out_eval_images != opt.holds_out_eval_images() ||
               fp.enable_eval != opt.enable_eval ||
               fp.eval_all != opt.eval_all;
    }

    std::vector<size_t> TrainingSession::build_eval_steps(
        const EvalMode mode,
        const int eval_interval,
        const int total_iterations) {
        std::vector<size_t> steps;
        if (mode != EvalMode::Periodic || eval_interval <= 0 || total_iterations <= 0) {
            return steps;
        }
        for (int s = eval_interval; s < total_iterations; s += eval_interval) {
            steps.push_back(static_cast<size_t>(s));
        }
        return steps;
    }

    void TrainingSession::set_eval_policy(const EvalMode mode, const int eval_interval) {
        const int clamped_interval = std::max(0, eval_interval);
        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            eval_mode_ = mode;
            eval_interval_ = clamped_interval;
        }
        params_.optimization.enable_eval = (mode != EvalMode::Off);
        if (mode == EvalMode::Off) {
            params_.optimization.eval_mask.clear();
        }
        params_.optimization.eval_steps = build_eval_steps(
            mode, clamped_interval, static_cast<int>(params_.optimization.iterations));
    }

    void TrainingSession::sync_eval_mode_from_params() {
        const EvalMode inferred_mode =
            params_.optimization.enable_eval
                ? (params_.optimization.eval_steps.empty() ? EvalMode::FinalOnly : EvalMode::Periodic)
                : EvalMode::Off;
        std::lock_guard<std::mutex> lk(state_mutex_);
        eval_mode_ = inferred_mode;
    }

    EvalMode TrainingSession::eval_mode() const noexcept {
        std::lock_guard<std::mutex> lk(state_mutex_);
        return eval_mode_;
    }

    int TrainingSession::eval_interval() const noexcept {
        std::lock_guard<std::mutex> lk(state_mutex_);
        return eval_interval_;
    }

    std::filesystem::path TrainingSession::active_output_dir() const {
        std::lock_guard<std::mutex> lk(state_mutex_);
        return active_output_dir_;
    }

    std::filesystem::path TrainingSession::last_checkpoint_path() const {
        std::lock_guard<std::mutex> lk(state_mutex_);
        return last_checkpoint_path_;
    }

    RunCompletionSummary TrainingSession::consume_run_completion() {
        std::lock_guard<std::mutex> lk(state_mutex_);
        if (!pending_run_completion_.has_value()) {
            return {};
        }
        RunCompletionSummary out = std::move(*pending_run_completion_);
        pending_run_completion_.reset();
        return out;
    }

    ManualEvalStatus TrainingSession::consume_manual_eval_completion() {
        std::lock_guard<std::mutex> lk(state_mutex_);
        if (!pending_eval_completion_.has_value()) {
            return {};
        }
        ManualEvalStatus out = std::move(*pending_eval_completion_);
        pending_eval_completion_.reset();
        return out;
    }

    int TrainingSession::manual_eval_view_count() const noexcept {
        if (!trainer_) {
            return 0;
        }
        return static_cast<int>(trainer_->eval_view_count());
    }

    bool TrainingSession::is_model_roi_cropped() const noexcept {
        return trainer_ && trainer_->is_roi_cropped();
    }

    bool TrainingSession::resume_run(
        const std::filesystem::path& checkpoint_path,
        const RunOptions& options,
        std::string& error_out) {
        if (checkpoint_path.empty()) {
            error_out = "Resume checkpoint 路径为空";
            return false;
        }
        const auto peek = RunArtifacts::peek_run_checkpoint(checkpoint_path);
        if (!peek.valid) {
            error_out = peek.error.empty() ? "无效的 .resume checkpoint 文件" : peek.error;
            return false;
        }
        RunOptions copy = options;
        copy.resume_checkpoint = peek.path;
        if (copy.output_dir.empty()) {
            copy.output_dir = peek.path.parent_path();
        }
        if (params_.dataset.data_path.empty()) {
            if (auto ckpt_params = geosun::splat::core::load_checkpoint_params(peek.path);
                ckpt_params && !ckpt_params->dataset.data_path.empty()) {
                params_.dataset.data_path = ckpt_params->dataset.data_path;
            }
        }
        return start_run(copy, error_out);
    }

    geosun::splat::core::param::TrainingParameters TrainingSession::preparePartitionBaseParams(
        const geosun::splat::core::param::TrainingParameters& session_params,
        const RunOptions& options) {
        auto out = session_params;
        if (options.partition_holdout_eval_views) {
            out.optimization.enable_eval = true;
            out.optimization.eval_all = false;
        } else {
            out.optimization.enable_eval = false;
            out.optimization.eval_all = false;
            out.optimization.eval_steps.clear();
        }
        return out;
    }

    geosun::splat::io::PartitionPolicyDecision TrainingSession::evaluatePartitionRouting(
        const geosun::splat::core::param::TrainingParameters& params,
        const geosun::splat::io::SceneBundle& bundle,
        const std::optional<double> vram_gb_override,
        const PartitionRunMode mode,
        const int policy_default_max_cap,
        std::string* warning_out) {
        if (warning_out) {
            warning_out->clear();
        }
        geosun::splat::io::ScenePolicyOptions opts;
        opts.vram_gb_override = vram_gb_override;
        const auto base_decision = geosun::splat::io::evaluate_partition_policy(params, bundle, opts);

        if (mode == PartitionRunMode::Auto) {
            const uint64_t user_cap = static_cast<uint64_t>(std::max(0, params.optimization.max_cap));
            const bool lowered_below_default =
                (policy_default_max_cap > 0 && params.optimization.max_cap < policy_default_max_cap);
            if (lowered_below_default && user_cap > 0 && user_cap <= base_decision.single_gpu_max_cap) {
                opts.explicit_max_cap = params.optimization.max_cap;
                return geosun::splat::io::evaluate_partition_policy(params, bundle, opts);
            }
            return base_decision;
        }

        if (mode == PartitionRunMode::ForceSingle) {
            auto d = base_decision;
            d.use_partitioning = false;
            d.reason = "user_force_single";
            const uint64_t user_cap = static_cast<uint64_t>(std::max(0, params.optimization.max_cap));
            if (warning_out &&
                (d.estimated_scene_cap > d.single_gpu_max_cap || user_cap > d.single_gpu_max_cap)) {
                *warning_out = std::format(
                    "当前场景或最大点数超出本机单卡建议上限（{:.1f}M），强制单块可能导致显存不足或降容",
                    static_cast<double>(d.single_gpu_max_cap) * 1.0e-6);
            }
            return d;
        }

        // PartitionRunMode::ForcePartition
        auto d = base_decision;
        d.use_partitioning = true;
        d.reason = "user_force_partition";
        return d;
    }

    geosun::splat::io::PartitionPolicyDecision TrainingSession::evaluateEffectivePartitionPolicy(
        const PartitionRunMode mode,
        const int policy_default_max_cap,
        std::string* warning_out) const {
        const geosun::splat::io::SceneBundle empty_bundle{};
        const auto& bundle = loaded_scene_bundle_.has_value() ? *loaded_scene_bundle_ : empty_bundle;
        const int ref_cap = (policy_default_max_cap > 0) ? policy_default_max_cap : policy_default_max_cap_;
        return evaluatePartitionRouting(params_, bundle, std::nullopt, mode, ref_cap, warning_out);
    }

    bool TrainingSession::willUsePartitioning(
        const PartitionRunMode mode,
        const int policy_default_max_cap) const {
        return evaluateEffectivePartitionPolicy(mode, policy_default_max_cap).use_partitioning;
    }

    geosun::splat::training::partition::PartitionRunConfig TrainingSession::resolvePartitionRunConfigForExtent(
        const geosun::splat::core::param::TrainingParameters& params,
        const geosun::splat::io::PartitionPolicyDecision& decision,
        const glm::dvec3& scene_extent_m,
        const RunOptions& options,
        std::string* note_out) {
        const auto base_cfg = geosun::splat::training::partition::build_partition_run_config(params, decision);
        auto cfg = options.partition_config_override.has_value()
                       ? *options.partition_config_override
                       : base_cfg;
        if (options.partition_mode == PartitionRunMode::ForcePartition) {
            const bool custom_geometry =
                options.partition_config_lock_geometry ||
                (options.partition_config_override.has_value() &&
                 (cfg.force_block_count != 0u ||
                  std::abs(cfg.min_block_extent_m - base_cfg.min_block_extent_m) > 1e-4 ||
                  std::abs(cfg.halo_m - base_cfg.halo_m) > 1e-4 ||
                  cfg.adaptive_halo != base_cfg.adaptive_halo));
            if (!custom_geometry) {
                const bool custom_splat_caps =
                    options.partition_config_override.has_value() &&
                    (cfg.target_block_splats != base_cfg.target_block_splats ||
                     cfg.max_block_splats != base_cfg.max_block_splats);
                const std::size_t saved_target = cfg.target_block_splats;
                const std::size_t saved_max = cfg.max_block_splats;
                cfg = geosun::splat::training::partition::resolve_force_partition_config(
                    cfg, decision.estimated_scene_cap, scene_extent_m, /*force_partition=*/true, note_out);
                if (custom_splat_caps) {
                    cfg.target_block_splats = saved_target;
                    cfg.max_block_splats = saved_max;
                }
            } else if (note_out) {
                note_out->clear();
            }
        } else if (note_out) {
            note_out->clear();
        }
        cfg.stitch_ply = options.auto_export_partition_ply;
        return cfg;
    }

    geosun::splat::training::partition::PartitionRunConfig TrainingSession::resolvePartitionRunConfig(
        const RunOptions& options,
        std::string* note_out) const {
        const auto decision = evaluateEffectivePartitionPolicy(options.partition_mode);
        return resolvePartitionRunConfigForExtent(params_, decision, scene_extent_m_, options, note_out);
    }

    std::optional<geosun::splat::training::partition::PartitionFingerprints>
    TrainingSession::computeCurrentPartitionFingerprints(const RunOptions& options) const {
        if (!scene_ || params_.dataset.data_path.empty()) {
            return std::nullopt;
        }
        const auto base_params = preparePartitionBaseParams(params_, options);
        const auto cfg = resolvePartitionRunConfig(options);
        const bool holdout = base_params.optimization.holds_out_eval_images();
        const auto active_cams = scene_->getActiveCameras();
        std::vector<std::string> train_names;
        train_names.reserve(active_cams.size());
        for (const auto& cam : active_cams) {
            if (!cam || !cam->has_image()) {
                continue;
            }
            if (holdout && cam->split() == geosun::splat::core::CameraSplit::Eval) {
                continue;
            }
            train_names.push_back(cam->image_name());
        }
        return geosun::splat::training::partition::compute_partition_fingerprints(base_params, cfg, train_names);
    }

    std::optional<geosun::splat::training::partition::PartitionRuntimeSnapshot>
    TrainingSession::partitionSnapshot() const {
        std::shared_ptr<geosun::splat::training::partition::PartitionRunner> runner;
        std::optional<geosun::splat::training::partition::PartitionRuntimeSnapshot> fallback;
        {
            std::lock_guard<std::mutex> lk(partition_runner_mutex_);
            runner = partition_runner_;
            fallback = last_partition_snapshot_;
        }
        if (runner) {
            return runner->snapshot();
        }
        return fallback;
    }

    bool TrainingSession::isPartitionTrainingActive() const noexcept {
        std::lock_guard<std::mutex> lk(partition_runner_mutex_);
        return partition_runner_ != nullptr;
    }

    bool TrainingSession::hasStreamingRadPreview() const noexcept {
        return standalone_splat_ != nullptr &&
               standalone_splat_->lod_tree != nullptr &&
               standalone_splat_->lod_tree->rad_source.valid();
    }

    void TrainingSession::releaseStandalonePreview() noexcept {
        standalone_splat_.reset();
        standalone_cameras_.clear();
        {
            std::lock_guard<std::mutex> lk(partition_runner_mutex_);
            pending_rad_preview_.reset();
        }
        pending_rad_preview_attach_.store(false, std::memory_order_release);
    }

    bool TrainingSession::isImageCompareAllowed(std::string* reason_out) const {
        if (isPartitionTrainingActive()) {
            if (reason_out) {
                *reason_out = "分块训练期间仅驻留当前分块，暂不支持图像对比视图";
            }
            return false;
        }
        if (hasStreamingRadPreview()) {
            if (reason_out) {
                *reason_out = ".rad 为按视角分页 LoD 流式模型，暂不支持 GT 图像对比；如需精确对比请打开完整 .ply 模型";
            }
            return false;
        }
        if (reason_out) {
            reason_out->clear();
        }
        return true;
    }

    bool TrainingSession::attachPartitionRadPreview(
        const std::filesystem::path& rad_path,
        const std::filesystem::path& manifest_path,
        const geosun::splat::training::partition::PartitionRuntimeSnapshot& final_snapshot,
        std::string& error_out) {
        geosun::splat::io::RadLoader rad_loader;
        auto loaded = rad_loader.load(rad_path);
        if (!loaded) {
            error_out = loaded.error().format();
            return false;
        }
        auto* splat_ptr = std::get_if<std::shared_ptr<geosun::splat::core::SplatData>>(&loaded->data);
        if (!splat_ptr || !(*splat_ptr) || (*splat_ptr)->size() == 0) {
            error_out = "加载 .rad 预览模型返回空数据";
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(partition_runner_mutex_);
            active_tiles_manifest_path_ = manifest_path;
            last_partition_snapshot_ = final_snapshot;
        }
        standalone_splat_ = *splat_ptr;
        pending_rad_preview_attach_.store(true, std::memory_order_release);
        return true;
    }

    bool TrainingSession::startPartitionedRun(const RunOptions& opts, std::string& error_out) {
        joinWorker();
        // Release any active standalone preview (.rad.meta memory-map + sliced VRAM refs) BEFORE
        // deleting existing artifacts so Windows never hits ERROR_SHARING_VIOLATION on overwrite.
        releaseStandalonePreview();
        if (opts.overwrite_output) {
            if (const auto clean = RunArtifacts::clean_run_artifacts_for_overwrite(
                    opts.output_dir, opts.output_stem, {}, /*cleanup_partition_artifacts=*/true);
                !clean) {
                error_out = clean.error();
                return false;
            }
        }

        if (trainer_) {
            trainer_->shutdown();
            trainer_.reset();
        }
        last_partition_stage_epoch_ = 0;
        {
            std::lock_guard<std::mutex> lk(partition_runner_mutex_);
            partition_runner_.reset();
            last_partition_snapshot_.reset();
            pending_rad_preview_.reset();
            active_tiles_manifest_path_.clear();
        }
        pending_rad_preview_attach_.store(false, std::memory_order_release);
        geosun::splat::core::Tensor::trim_memory_pool();
        resetTelemetryBuffers();

        auto base_params = preparePartitionBaseParams(params_, opts);
        base_params.dataset.output_path = opts.output_dir;
        base_params.dataset.output_path_explicit = true;
        base_params.dataset.output_name = opts.output_stem;
        base_params.export_formats.clear();
        if (opts.auto_export_partition_ply) {
            base_params.export_formats.push_back(geosun::splat::core::param::OutputFormat::PLY);
        }
        base_params.export_background_variants = opts.export_background_variants;
        base_params.resume_checkpoint.reset();
        base_params.overrides = {};

        std::string config_note;
        const auto part_cfg = resolvePartitionRunConfig(opts, &config_note);
        if (!config_note.empty()) {
            LOG_INFO("Partition run config note: {}", config_note);
        }

        auto runner = std::make_shared<geosun::splat::training::partition::PartitionRunner>(
            base_params, part_cfg);
        {
            std::lock_guard<std::mutex> lk(partition_runner_mutex_);
            partition_runner_ = runner;
        }
        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            clock_tracker_.reset(0);
            clock_tracker_.start(steady_now_sec());
            active_output_dir_ = opts.output_dir;
            last_checkpoint_path_.clear();
            pending_run_completion_.reset();
            pending_eval_completion_.reset();
            finalizing_stage_.clear();
            eval_records_.clear();
            last_eval_.reset();
            state_ = SessionState::Training;
            last_error_.clear();
        }
        telemetry_revision_.fetch_add(1, std::memory_order_release);
        training_render_dirty_.store(true);

        const auto out_dir_snap = opts.output_dir;
        const auto run_params_snap = base_params;
        stop_in_progress_.store(false, std::memory_order_release);
        train_worker_active_.store(true, std::memory_order_release);
        train_thread_ = std::jthread(
            [this, runner, opts, out_dir_snap, run_params_snap](std::stop_token stop_tok) {
                struct WorkerActiveGuard {
                    std::atomic<bool>& active;
                    std::atomic<bool>& stopping;
                    ~WorkerActiveGuard() {
                        stopping.store(false, std::memory_order_release);
                        active.store(false, std::memory_order_release);
                    }
                } worker_guard{train_worker_active_, stop_in_progress_};
                (void)geosun::splat::core::bind_active_cuda_device();
                ScopedRunLogFile log_guard;
                std::vector<std::string> warnings;

                std::expected<geosun::splat::training::partition::PartitionRunSummary, std::string> run_res =
                    std::unexpected("Partition run did not execute");
                do {
                    // Validate dataset fingerprint & resume safety before writing train.log or training_config.json.
                    if (const auto r = runner->prepare(stop_tok); !r) {
                        run_res = std::unexpected(r.error());
                        break;
                    }
                    if (opts.save_log && !out_dir_snap.empty()) {
                        if (const auto attached = RunArtifacts::attach_run_log(out_dir_snap, opts.overwrite_output); attached) {
                            log_guard.attached = true;
                        } else {
                            LOG_WARN("Failed attaching partition run log: {}", attached.error());
                            warnings.push_back("日志文件挂接失败: " + attached.error());
                        }
                    }
                    if (opts.save_config && !out_dir_snap.empty()) {
                        if (const auto cfg_res = RunArtifacts::save_run_config(out_dir_snap, run_params_snap); !cfg_res) {
                            LOG_WARN("Failed saving training_config.json: {}", cfg_res.error());
                            warnings.push_back("参数配置保存失败: " + cfg_res.error());
                        }
                    }
                    if (const auto r = runner->run_stage1(stop_tok); !r) {
                        run_res = std::unexpected(r.error());
                        break;
                    }
                    if (const auto r = runner->build_or_load_plan(stop_tok); !r) {
                        run_res = std::unexpected(r.error());
                        break;
                    }
                    const std::size_t n_blocks = runner->block_count();
                    bool blk_ok = true;
                    for (std::size_t bi = 0; bi < n_blocks; ++bi) {
                        if (const auto r = runner->run_block(bi, stop_tok); !r) {
                            run_res = std::unexpected(r.error());
                            blk_ok = false;
                            break;
                        }
                    }
                    if (!blk_ok) {
                        break;
                    }
                    run_res = runner->finalize_stitch(stop_tok);
                } while (false);

                const bool user_stopped = stop_tok.stop_requested();
                bool succeeded = false;
                bool rad_loaded = false;
                std::shared_ptr<geosun::splat::core::SplatData> loaded_rad_splat;
                std::filesystem::path manifest_path;
                std::filesystem::path rad_path;
                std::vector<std::filesystem::path> exported_files;
                std::string err_msg;

                if (run_res.has_value() && !user_stopped) {
                    succeeded = true;
                    manifest_path = run_res->manifest_path;
                    if (!manifest_path.empty()) {
                        exported_files.push_back(manifest_path);
                    }
                    for (const auto& f : run_res->export_summary.files) {
                        if (!f.path.empty()) {
                            exported_files.push_back(f.path);
                        }
                    }
                    if (opts.auto_build_rad_preview && !manifest_path.empty() && !stop_tok.stop_requested()) {
                        const std::filesystem::path target_rad = out_dir_snap / (opts.output_stem + ".rad");
                        runner->set_post_phase(
                            geosun::splat::training::partition::PartitionPhase::BuildingRad,
                            "构建 .rad 流式预览",
                            0.97f,
                            target_rad);
                        {
                            std::lock_guard<std::mutex> lk(state_mutex_);
                            finalizing_stage_ = "正在构建 .rad 流式预览...";
                        }
                        const auto built = geosun::splat::io::build_rad_from_manifest(
                            manifest_path, target_rad, {}, stop_tok);
                        if (!built) {
                            if (stop_tok.stop_requested()) {
                                succeeded = false;
                            } else {
                                LOG_WARN("Post-partition .rad build failed: {}", built.error());
                                warnings.push_back(".rad 流式预览构建失败（已保留 tiles_manifest.json 与 PLY）: " + built.error());
                            }
                        } else {
                            rad_path = built->rad_path;
                            exported_files.push_back(rad_path);
                            geosun::splat::io::RadLoader rad_loader;
                            if (auto loaded = rad_loader.load(rad_path); loaded.has_value()) {
                                if (auto* sp = std::get_if<std::shared_ptr<geosun::splat::core::SplatData>>(&loaded->data);
                                    sp && *sp && (*sp)->size() > 0) {
                                    loaded_rad_splat = *sp;
                                    rad_loaded = true;
                                } else {
                                    warnings.push_back("已生成 .rad，但预览加载返回空模型");
                                }
                            } else {
                                LOG_WARN("Post-partition .rad load failed: {}", loaded.error().format());
                                warnings.push_back("已生成 .rad，但载入预览失败: " + loaded.error().format());
                            }
                        }
                    }
                    if (succeeded) {
                        runner->mark_terminal(
                            geosun::splat::training::partition::PartitionPhase::Completed,
                            "分块训练已完成");
                    } else {
                        runner->mark_terminal(
                            geosun::splat::training::partition::PartitionPhase::Cancelled,
                            "已停止");
                    }
                } else {
                    if (!user_stopped && !run_res.has_value()) {
                        err_msg = run_res.error();
                        runner->mark_terminal(
                            geosun::splat::training::partition::PartitionPhase::Failed,
                            "分块训练失败");
                    } else {
                        runner->mark_terminal(
                            geosun::splat::training::partition::PartitionPhase::Cancelled,
                            "已停止");
                    }
                }

                const auto final_snap = runner->snapshot();
                {
                    std::lock_guard<std::mutex> plk(partition_runner_mutex_);
                    last_partition_snapshot_ = final_snap;
                    if (!manifest_path.empty()) {
                        active_tiles_manifest_path_ = manifest_path;
                    }
                    if (succeeded && loaded_rad_splat) {
                        pending_rad_preview_ = std::move(loaded_rad_splat);
                    } else {
                        rad_loaded = false;
                    }
                    partition_runner_.reset();
                }

                std::lock_guard<std::mutex> lk(state_mutex_);
                clock_tracker_.pause(steady_now_sec());
                finalizing_stage_.clear();
                if (!succeeded && !user_stopped) {
                    last_error_ = err_msg;
                    state_ = SessionState::Failed;
                    LOG_ERROR("Partitioned training failed: {}", last_error_);
                } else if (succeeded) {
                    state_ = SessionState::Completed;
                    LOG_INFO("Partitioned training completed (blocks={}, core_splats={}, rad={})",
                             run_res->blocks_completed, run_res->total_core_splats, rad_loaded ? "loaded" : "none");
                } else {
                    state_ = SessionState::Stopped;
                    LOG_INFO("Partitioned training stopped by user");
                }
                pending_run_completion_ = RunCompletionSummary{
                    .completed = true,
                    .succeeded = succeeded,
                    .stopped = user_stopped || (!succeeded && err_msg.empty()),
                    .was_partitioned = true,
                    .final_iteration = final_snap.current_step,
                    .elapsed_seconds = final_snap.elapsed_seconds,
                    .output_dir = out_dir_snap,
                    .checkpoint_path = {},
                    .manifest_path = manifest_path,
                    .rad_path = rad_path,
                    .rad_preview_loaded = rad_loaded,
                    .exported_files = std::move(exported_files),
                    .error = err_msg,
                    .warnings = std::move(warnings),
                };
                training_render_dirty_.store(true);
            });

        LOG_INFO("Started partitioned run (mode={}, out='{}', holdout={}, rad_preview={})",
                 static_cast<int>(opts.partition_mode),
                 geosun::splat::core::path_to_utf8(opts.output_dir),
                 opts.partition_holdout_eval_views ? "on" : "off",
                 opts.auto_build_rad_preview ? "on" : "off");
        return true;
    }

    bool TrainingSession::startTraining(std::string& error_out) {
        if (auto runner = [&]() {
                std::lock_guard<std::mutex> lk(partition_runner_mutex_);
                return partition_runner_;
            }();
            runner && runner->is_paused()) {
            runner->request_resume();
            std::lock_guard<std::mutex> lk(state_mutex_);
            clock_tracker_.start(steady_now_sec());
            state_ = SessionState::Training;
            return true;
        }
        if (trainer_ && trainer_->is_paused()) {
            if (is_evaluating()) {
                error_out = "正在执行手动评估，请等待或取消评估后再继续训练";
                return false;
            }
            trainer_->request_resume();
            std::lock_guard<std::mutex> lk(state_mutex_);
            clock_tracker_.start(steady_now_sec());
            state_ = SessionState::Training;
            return true;
        }
        RunOptions opts;
        opts.output_dir = params_.dataset.output_path;
        opts.output_stem = "splats";
        opts.eval_mode = params_.optimization.enable_eval
                             ? (params_.optimization.eval_steps.empty() ? EvalMode::FinalOnly : EvalMode::Periodic)
                             : EvalMode::Off;
        opts.eval_interval = eval_interval();
        opts.save_log = true;
        opts.save_config = true;
        opts.save_eval_summary = true;
        opts.save_checkpoint = false;
        opts.checkpoint_every = 0;
        opts.auto_export_sog = false;
        opts.auto_export_ply = false;
        opts.apply_eval_policy = false; // preserve custom eval_steps from config/params_
        opts.export_background_variants = params_.export_background_variants;
        return start_run(opts, error_out);
    }

    bool TrainingSession::start_run(const RunOptions& options, std::string& error_out) {
        if (isLoading()) {
            error_out = "正在加载数据，请稍候";
            return false;
        }
        if (isExporting()) {
            error_out = "正在导出模型，请等待导出完成";
            return false;
        }
        if (is_evaluating()) {
            error_out = "正在执行手动评估，请等待或取消评估后再开始训练";
            return false;
        }
        if (isTraining() || isStopping() || train_worker_active_.load(std::memory_order_acquire)) {
            error_out = "当前训练尚未完全停止，请稍候再开始新训练";
            return false;
        }
        if (params_.dataset.data_path.empty()) {
            error_out = "请先打开数据集目录";
            return false;
        }

        const bool is_resume = !options.resume_checkpoint.empty();
        int resume_iter = 0;
        if (is_resume) {
            const auto peek = RunArtifacts::peek_run_checkpoint(options.resume_checkpoint);
            if (!peek.valid) {
                error_out = peek.error.empty() ? "无法读取待恢复的 checkpoint 头部" : peek.error;
                return false;
            }
            resume_iter = peek.iteration;
        }

        std::string rt_err;
        if (!initializeRuntime(rt_err)) {
            error_out = rt_err;
            return false;
        }

        RunOptions opts = options;
        opts.output_stem = RunArtifacts::sanitize_output_stem(opts.output_stem);
        if (opts.output_dir.empty()) {
            opts.output_dir = !params_.dataset.output_path.empty()
                                  ? params_.dataset.output_path
                                  : geosun::splat::core::param::default_dataset_output_path(params_.dataset.data_path);
        }
        params_.dataset.output_path = opts.output_dir;
        params_.dataset.output_path_explicit = true;

        // Route to M3 stateful PartitionRunner whenever resolved to partitioned mode (and not single-block .resume).
        const auto routing_decision = evaluateEffectivePartitionPolicy(opts.partition_mode);
        if (!is_resume && routing_decision.use_partitioning) {
            return startPartitionedRun(opts, error_out);
        }
        if (!is_resume && opts.partition_mode == PartitionRunMode::ForceSingle) {
            const uint64_t single_cap = routing_decision.single_gpu_max_cap;
            const bool user_raised_cap =
                (policy_default_max_cap_ > 0 && params_.optimization.max_cap > policy_default_max_cap_);
            if (!user_raised_cap && single_cap > 0 &&
                static_cast<uint64_t>(std::max(0, params_.optimization.max_cap)) > single_cap) {
                params_.optimization.max_cap = static_cast<int>(single_cap);
            }
        }

        if (opts.apply_eval_policy) {
            set_eval_policy(opts.eval_mode, opts.eval_interval);
        } else {
            const EvalMode inferred_mode = params_.optimization.enable_eval
                                               ? (params_.optimization.eval_steps.empty() ? EvalMode::FinalOnly
                                                                                          : EvalMode::Periodic)
                                               : EvalMode::Off;
            std::lock_guard<std::mutex> lk(state_mutex_);
            eval_mode_ = inferred_mode;
            if (opts.eval_interval > 0) {
                eval_interval_ = opts.eval_interval;
            }
        }
        if (is_resume) {
            params_.resume_checkpoint = opts.resume_checkpoint;
        } else {
            params_.resume_checkpoint.reset();
            params_.cli_iterations_set = false;
            params_.overrides = {};
        }

        // Ensure any previously finished worker thread has fully exited before touching output files.
        joinWorker();

        if (opts.overwrite_output && !is_resume) {
            releaseStandalonePreview();
            if (const auto clean = RunArtifacts::clean_run_artifacts_for_overwrite(
                    opts.output_dir, opts.output_stem, {});
                !clean) {
                error_out = clean.error();
                return false;
            }
        }

        install_image_loader(params_.dataset.loading_params.use_cpu_memory);

        const bool reload_for_params = !trainer_ && scene_ && scene_->hasTrainingData() && needsDatasetReload();
        if (trainer_ || !scene_ || !scene_->hasTrainingData() || reload_for_params) {
            if (reload_for_params) {
                LOG_INFO("Reloading dataset because load-time parameters changed");
            }
            // Snapshot caller-edited params before reload so dataset load never discards
            // user edits (e.g., iterations, max_cap, custom eval_steps, output_path).
            const auto caller_params = params_;
            if (!loadDataset(caller_params.dataset.data_path, error_out, /*auto_load_config=*/false)) {
                return false;
            }
            params_ = caller_params;
            params_.dataset.output_path = opts.output_dir;
            params_.dataset.output_path_explicit = true;
            if (opts.apply_eval_policy) {
                set_eval_policy(opts.eval_mode, opts.eval_interval);
            } else {
                const EvalMode inferred_mode = params_.optimization.enable_eval
                                                   ? (params_.optimization.eval_steps.empty() ? EvalMode::FinalOnly
                                                                                              : EvalMode::Periodic)
                                                   : EvalMode::Off;
                std::lock_guard<std::mutex> lk(state_mutex_);
                eval_mode_ = inferred_mode;
            }
            if (is_resume) {
                params_.resume_checkpoint = opts.resume_checkpoint;
            } else {
                params_.resume_checkpoint.reset();
            }
            loaded_dataset_fingerprint_ = captureDatasetLoadFingerprint(params_);
        }

        joinWorker();
        if (trainer_) {
            trainer_->shutdown();
            trainer_.reset();
        }
        {
            std::lock_guard<std::mutex> plk(partition_runner_mutex_);
            partition_runner_.reset();
            last_partition_snapshot_.reset();
            pending_rad_preview_.reset();
            active_tiles_manifest_path_.clear();
        }
        standalone_splat_.reset();
        standalone_cameras_.clear();

        params_.optimization.headless = false;

        if (const auto res = geosun::splat::training::initializeTrainingModel(params_, *scene_); !res) {
            error_out = res.error();
            LOG_ERROR("initializeTrainingModel failed: {}", error_out);
            return false;
        }

        trainer_ = std::make_unique<geosun::splat::training::Trainer>(*scene_);
        // RunArtifacts in TrainingSession owns training_config.json and eval_summary.json so
        // opts.save_config=false / opts.save_eval_summary=false are respected without double writes.
        trainer_->set_write_training_config_on_start(false);
        trainer_->set_write_eval_summary_on_eval(false);
        trainer_->set_write_eval_report_on_finish(opts.save_eval_summary);
        if (const auto res = trainer_->initialize(params_); !res) {
            error_out = res.error();
            LOG_ERROR("Trainer::initialize failed: {}", error_out);
            trainer_->shutdown();
            trainer_.reset();
            return false;
        }
        params_ = trainer_->getParams();
        sync_eval_mode_from_params();
        configure_lpips_preparer(*trainer_, params_);

        const int start_iter = trainer_->get_current_iteration();
        countSceneCameras(*scene_, train_cam_count_, val_cam_count_);
        cropbox_geom_ = geosun::splat::training::resolve_training_cropbox_geom(*scene_);
        geosun::splat::core::Tensor::trim_memory_pool();

        resetTelemetryBuffers();

        std::vector<EvalHistoryRecord> restored_history;
        std::vector<LossHistoryRecord> restored_loss_history;
        std::vector<std::string> startup_warnings;
        const int resume_cutoff_iter = is_resume ? std::max(start_iter, resume_iter) : 0;
        if (is_resume && !opts.output_dir.empty()) {
            std::string hist_warn;
            restored_history = RunArtifacts::load_eval_history(
                opts.output_dir, resume_cutoff_iter, &hist_warn);
            if (!hist_warn.empty()) {
                LOG_WARN("{}", hist_warn);
                startup_warnings.push_back(hist_warn);
            }
            std::string loss_warn;
            restored_loss_history = RunArtifacts::load_loss_history(
                opts.output_dir, resume_cutoff_iter, &loss_warn);
            if (!loss_warn.empty()) {
                LOG_WARN("{}", loss_warn);
                startup_warnings.push_back(loss_warn);
            }
        }
        if (is_resume) {
            std::lock_guard<std::mutex> tlk(telemetry_mutex_);
            resume_marker_iter_ = resume_cutoff_iter;
            for (const auto& rec : restored_loss_history) {
                if (tel_iters_.size() >= kMaxTelemetrySamples) {
                    downsample_paired_avg(tel_iters_);
                    downsample_paired_avg(tel_loss_total_);
                    downsample_paired_avg(tel_loss_photo_);
                    downsample_paired_avg(tel_loss_grad_);
                    downsample_paired_avg(tel_loss_depth_);
                    downsample_paired_avg(tel_loss_mask_);
                    downsample_paired_avg(tel_loss_normal_);
                    downsample_paired_avg(tel_loss_tv_);
                    downsample_paired_avg(tel_loss_color_var_);
                    downsample_paired_avg(tel_loss_other_reg_);
                    downsample_paired_avg(tel_splats_millions_);
                }
                tel_iters_.push_back(static_cast<float>(rec.iter));
                tel_loss_total_.push_back(rec.total);
                tel_loss_photo_.push_back(rec.photo);
                tel_loss_grad_.push_back(rec.grad_res);
                tel_loss_depth_.push_back(rec.depth);
                tel_loss_mask_.push_back(rec.mask_reg);
                tel_loss_normal_.push_back(rec.normal);
                tel_loss_tv_.push_back(rec.tv_reg);
                tel_loss_color_var_.push_back(rec.color_var);
                tel_loss_other_reg_.push_back(rec.other_reg);
                tel_splats_millions_.push_back(static_cast<float>(rec.active_splats) * 1.0e-6f);
                last_recorded_iter_ = std::max(last_recorded_iter_, rec.iter);
            }
            telemetry_revision_.fetch_add(1, std::memory_order_release);
        }

        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            clock_tracker_.reset(start_iter);
            clock_tracker_.start(steady_now_sec());
            active_output_dir_ = opts.output_dir;
            last_checkpoint_path_ = is_resume ? opts.resume_checkpoint : std::filesystem::path{};
            pending_run_completion_.reset();
            pending_eval_completion_.reset();
            finalizing_stage_.clear();
            eval_records_ = restored_history;
            if (!eval_records_.empty()) {
                last_eval_ = eval_record_to_summary(eval_records_.back());
            } else {
                last_eval_.reset();
            }
            state_ = SessionState::Training;
            last_error_.clear();
        }
        telemetry_revision_.fetch_add(1, std::memory_order_release);
        training_render_dirty_.store(true);

        const auto out_dir_snap = opts.output_dir;
        trainer_->set_evaluation_callback(
            [this, out_dir_snap, opts](const geosun::splat::training::EvalMetrics& ev) {
                if (!ev.valid || ev.cancelled || eval_in_progress_.load(std::memory_order_acquire)) {
                    return;
                }
                const int total_iters = trainer_ ? trainer_->get_total_iterations() : 0;
                const char* status_str = (ev.iteration >= total_iters && total_iters > 0) ? "completed" : "periodic";
                const auto rec = RunArtifacts::make_history_record(ev, status_str);
                const auto summary = eval_metrics_to_summary(ev);
                std::vector<EvalHistoryRecord> records_snap;
                double elapsed = 0.0;
                {
                    std::lock_guard<std::mutex> lk(state_mutex_);
                    eval_records_.push_back(rec);
                    records_snap = eval_records_;
                    last_eval_ = summary;
                    elapsed = clock_tracker_.elapsedSeconds(steady_now_sec());
                }
                telemetry_revision_.fetch_add(1, std::memory_order_release);
                if (opts.save_eval_summary && !out_dir_snap.empty()) {
                    const float loss_now = trainer_ ? trainer_->get_current_loss() : 0.0f;
                    if (const auto st = RunArtifacts::save_eval_summary(
                            out_dir_snap, ev, &records_snap, status_str, elapsed, loss_now);
                        !st) {
                        LOG_WARN("Failed updating eval_summary.json: {}", st.error());
                    }
                }
            });

        if (opts.save_checkpoint && opts.checkpoint_every > 0 && !out_dir_snap.empty()) {
            const auto ckpt_path = out_dir_snap / RunArtifacts::kDefaultCheckpointName;
            const int every = opts.checkpoint_every;
            trainer_->set_progress_callback(
                [this, ckpt_path, every, start_iter](const int iter, const int total_iters) {
                    if (iter <= start_iter || iter >= total_iters || (iter % every) != 0) {
                        return;
                    }
                    std::string ckpt_err;
                    if (!saveCheckpointAsyncPeriodic(ckpt_path, ckpt_err)) {
                        LOG_WARN("Periodic checkpoint save failed at iter {}: {}", iter, ckpt_err);
                    }
                });
        } else {
            trainer_->set_progress_callback({});
        }

        const auto run_params_snap = params_;
        stop_in_progress_.store(false, std::memory_order_release);
        train_worker_active_.store(true, std::memory_order_release);
        train_thread_ = std::jthread(
            [this, opts, out_dir_snap, run_params_snap, is_resume, startup_warnings](std::stop_token stop_tok) {
                struct WorkerActiveGuard {
                    std::atomic<bool>& active;
                    std::atomic<bool>& stopping;
                    ~WorkerActiveGuard() {
                        stopping.store(false, std::memory_order_release);
                        active.store(false, std::memory_order_release);
                    }
                } worker_guard{train_worker_active_, stop_in_progress_};
                (void)geosun::splat::core::bind_active_cuda_device();
                ScopedRunLogFile log_guard;
                std::vector<std::string> warnings = startup_warnings;

                if (opts.save_log && !out_dir_snap.empty()) {
                    if (const auto attached = RunArtifacts::attach_run_log(out_dir_snap, !is_resume); attached) {
                        log_guard.attached = true;
                    } else {
                        LOG_WARN("Failed attaching run log: {}", attached.error());
                        warnings.push_back("日志文件挂接失败: " + attached.error());
                    }
                }
                if (opts.save_config && !out_dir_snap.empty()) {
                    if (const auto cfg_res = RunArtifacts::save_run_config(out_dir_snap, run_params_snap); !cfg_res) {
                        LOG_WARN("Failed saving training_config.json: {}", cfg_res.error());
                        warnings.push_back("参数配置保存失败: " + cfg_res.error());
                    }
                }

                auto result = trainer_->train(stop_tok);
                // Ensure any in-flight periodic checkpoint finishes before final checkpoint, exports, or log detach.
                waitPendingCheckpointWriter();
                const int final_iter = trainer_ ? trainer_->get_progress_iteration() : 0;
                const bool user_stopped = stop_tok.stop_requested() || (trainer_ && trainer_->has_stopped());
                const bool completed = result.has_value() && !user_stopped && trainer_ && trainer_->is_training_complete();
                const bool stopped = result.has_value() && user_stopped;
                std::string err_msg;
                if (!result) {
                    err_msg = geosun::splat::format_for_developer(result.error());
                }

                std::filesystem::path saved_ckpt;
                std::vector<std::filesystem::path> exported_files;

                if (result && opts.save_checkpoint && !out_dir_snap.empty()) {
                    {
                        std::lock_guard<std::mutex> lk(state_mutex_);
                        finalizing_stage_ = "正在保存 Checkpoint...";
                    }
                    const auto ckpt_path = out_dir_snap / RunArtifacts::kDefaultCheckpointName;
                    std::string ckpt_err;
                    if (saveCheckpointAtomicLocked(ckpt_path, ckpt_err)) {
                        saved_ckpt = ckpt_path;
                    } else {
                        LOG_WARN("Final checkpoint save failed: {}", ckpt_err);
                        warnings.push_back("Checkpoint 保存失败: " + ckpt_err);
                    }
                }

                if (completed && !stop_tok.stop_requested() && !(trainer_ && trainer_->has_stopped()) &&
                    (opts.auto_export_sog || opts.auto_export_ply)) {
                    {
                        std::lock_guard<std::mutex> lk(state_mutex_);
                        finalizing_stage_ = "正在自动导出模型...";
                    }
                    exported_files = runAutoExports(opts, stop_tok, warnings);
                }

                std::lock_guard<std::mutex> lk(state_mutex_);
                clock_tracker_.pause(steady_now_sec());
                finalizing_stage_.clear();
                if (!saved_ckpt.empty()) {
                    last_checkpoint_path_ = saved_ckpt;
                }
                if (!result) {
                    last_error_ = err_msg;
                    state_ = SessionState::Failed;
                    LOG_ERROR("Training error: {}", last_error_);
                } else if (completed) {
                    state_ = SessionState::Completed;
                    LOG_INFO("Training completed");
                } else {
                    state_ = SessionState::Stopped;
                    LOG_INFO("Training stopped by user");
                }
                pending_run_completion_ = RunCompletionSummary{
                    .completed = true,
                    .succeeded = completed,
                    .stopped = stopped,
                    .final_iteration = final_iter,
                    .elapsed_seconds = clock_tracker_.elapsedSeconds(steady_now_sec()),
                    .output_dir = out_dir_snap,
                    .checkpoint_path = saved_ckpt,
                    .exported_files = std::move(exported_files),
                    .error = err_msg,
                    .warnings = std::move(warnings),
                };
                training_render_dirty_.store(true);
            });

        LOG_INFO("Started run (iters={}, strategy={}, eval_mode={}, out='{}'{})",
                 params_.optimization.iterations,
                 params_.optimization.strategy,
                 opts.eval_mode == EvalMode::Off ? "off"
                 : opts.eval_mode == EvalMode::FinalOnly ? "final"
                                                         : "periodic",
                 geosun::splat::core::path_to_utf8(opts.output_dir),
                 is_resume ? ", resumed" : "");
        return true;
    }

    void TrainingSession::pauseTraining() {
        if (auto runner = [&]() {
                std::lock_guard<std::mutex> lk(partition_runner_mutex_);
                return partition_runner_;
            }();
            runner) {
            if (runner->is_paused()) {
                runner->request_resume();
                std::lock_guard<std::mutex> lk(state_mutex_);
                clock_tracker_.start(steady_now_sec());
                state_ = SessionState::Training;
            } else {
                runner->request_pause();
                std::lock_guard<std::mutex> lk(state_mutex_);
                clock_tracker_.pause(steady_now_sec());
                state_ = SessionState::Paused;
            }
            return;
        }
        if (!trainer_) {
            return;
        }
        if (trainer_->is_paused()) {
            if (is_evaluating()) {
                LOG_WARN("Cannot resume training while manual evaluation is active");
                return;
            }
            trainer_->request_resume();
            std::lock_guard<std::mutex> lk(state_mutex_);
            clock_tracker_.start(steady_now_sec());
            state_ = SessionState::Training;
        } else if (trainer_->is_running()) {
            trainer_->request_pause();
            std::lock_guard<std::mutex> lk(state_mutex_);
            clock_tracker_.pause(steady_now_sec());
            state_ = SessionState::Paused;
        }
    }

    void TrainingSession::requestStopTraining() {
        cancel_manual_eval();
        if (train_worker_active_.load(std::memory_order_acquire)) {
            stop_in_progress_.store(true, std::memory_order_release);
            std::lock_guard<std::mutex> lk(state_mutex_);
            if ((state_ == SessionState::Training || state_ == SessionState::Paused) &&
                finalizing_stage_.empty()) {
                finalizing_stage_ = "正在停止训练...";
            }
        }
        if (train_thread_.joinable()) {
            train_thread_.request_stop();
        }
        if (auto runner = [&]() {
                std::lock_guard<std::mutex> lk(partition_runner_mutex_);
                return partition_runner_;
            }();
            runner) {
            if (runner->is_paused()) {
                runner->request_resume();
            }
            runner->with_active_trainer([](geosun::splat::training::Trainer& tr) {
                tr.request_stop();
            });
        }
        if (trainer_) {
            trainer_->request_stop();
        }
    }

    bool TrainingSession::isTrainerBusyForModelOps() const noexcept {
        if (stop_in_progress_.load(std::memory_order_acquire) || isTraining()) {
            return true;
        }
        if (isPartitionTrainingActive()) {
            return true;
        }
        if (train_worker_active_.load(std::memory_order_acquire)) {
            if (!trainer_ || !trainer_->is_paused() || trainer_->has_stopped()) {
                return true;
            }
        }
        return false;
    }

    void TrainingSession::stopTraining() {
        requestStopTraining();
        joinWorker();
    }

    bool TrainingSession::resetTraining(std::string& error_out) {
        if (isLoading()) {
            error_out = "正在加载数据，请稍候";
            return false;
        }
        joinWorker();
        if (trainer_) {
            trainer_->shutdown();
            trainer_.reset();
        }
        {
            std::lock_guard<std::mutex> plk(partition_runner_mutex_);
            partition_runner_.reset();
            last_partition_snapshot_.reset();
            pending_rad_preview_.reset();
            active_tiles_manifest_path_.clear();
        }
        pending_rad_preview_attach_.store(false, std::memory_order_release);
        last_partition_stage_epoch_ = 0;
        if (!params_.dataset.data_path.empty()) {
            standalone_splat_.reset();
        }
        resetTelemetryBuffers();
        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            clock_tracker_.reset(0);
            last_eval_.reset();
            eval_records_.clear();
            pending_run_completion_.reset();
            pending_eval_completion_.reset();
            finalizing_stage_.clear();
        }
        telemetry_revision_.fetch_add(1, std::memory_order_release);

        if (!params_.dataset.data_path.empty()) {
            return loadDataset(params_.dataset.data_path, error_out);
        }
        std::lock_guard<std::mutex> lk(state_mutex_);
        state_ = standalone_splat_ ? SessionState::StandaloneReady : SessionState::Idle;
        last_error_.clear();
        return true;
    }

    bool TrainingSession::clearScene(std::string& error_out) {
        if (isLoading()) {
            error_out = "正在加载数据，请稍候";
            return false;
        }
        if (isTraining()) {
            error_out = "训练进行中，请先停止训练后再清空场景";
            return false;
        }
        if (isExporting()) {
            error_out = "正在导出模型，请等待导出完成后再清空场景";
            return false;
        }
        if (is_evaluating()) {
            error_out = "正在执行手动评估，请等待或取消评估后再清空场景";
            return false;
        }
        if (isStopping()) {
            error_out = "训练正在停止，请稍候再清空场景";
            return false;
        }

        joinLoadWorker();
        {
            std::lock_guard<std::mutex> lk(load_mutex_);
            pending_load_.reset();
            loading_status_ = {};
        }
        if (export_thread_.joinable()) {
            export_thread_.join();
        }
        clearLoadedScene();
        params_.dataset.data_path.clear();
        params_.dataset.output_path.clear();
        params_.dataset.output_path_explicit = false;
        params_.resume_checkpoint.reset();
        params_.cropbox.reset();
        params_.cropbox_rotation.reset();
        loaded_config_path_.clear();
        training_render_dirty_.store(false, std::memory_order_release);
        if (auto* pool = geosun::splat::core::try_live_cuda_memory_pool()) {
            pool->trim_cached_memory();
        }
        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::Idle;
            last_error_.clear();
        }
        return true;
    }

    bool TrainingSession::request_manual_eval(const bool save_summary_json, std::string& error_out) {
        if (isLoading()) {
            error_out = "正在加载数据，请稍候";
            return false;
        }
        if (isExporting()) {
            error_out = "正在导出模型，请等待导出完成";
            return false;
        }
        if (is_evaluating()) {
            error_out = "当前已有评估任务正在执行";
            return false;
        }
        if (!trainer_) {
            error_out = "当前没有可评估的训练模型";
            return false;
        }
        if (isTrainerBusyForModelOps()) {
            error_out = "请先等待训练进入暂停或完全停止后再执行手动评估";
            return false;
        }
        if (!trainer_->can_manual_eval()) {
            error_out = "当前运行未启用评估或没有留出验证视角";
            return false;
        }
        if (eval_thread_.joinable()) {
            eval_thread_.join();
        }

        eval_stop_source_ = std::stop_source{};
        const auto stop_tok = eval_stop_source_.get_token();
        const auto out_dir = active_output_dir();
        const SessionState cur_state = stats().state;
        const int eval_iter = trainer_->get_progress_iteration();
        const float eval_loss = trainer_->get_current_loss();
        double eval_elapsed = 0.0;
        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            pending_eval_completion_.reset();
            eval_elapsed = clock_tracker_.elapsedSeconds(steady_now_sec());
        }
        eval_in_progress_.store(true, std::memory_order_release);

        eval_thread_ = std::jthread(
            [this, stop_tok, save_summary_json, out_dir, cur_state, eval_iter, eval_loss, eval_elapsed](std::stop_token) {
                (void)geosun::splat::core::bind_active_cuda_device();
                const auto t0 = std::chrono::steady_clock::now();
                auto done_guard = [this]() noexcept {
                    eval_in_progress_.store(false, std::memory_order_release);
                };
                try {
                    const cudaStream_t tr_stream = trainer_->trainingStream();
                    std::optional<geosun::splat::core::CUDAStreamGuard> stream_guard;
                    if (tr_stream != nullptr) {
                        stream_guard.emplace(tr_stream);
                    }
                    std::shared_lock<std::shared_mutex> rlock(trainer_->getRenderMutex());
                    // Flush pending lazy Adam updates exclusively before reading model/optimizer state.
                    trainer_->flush_optimizer_lazy_steps();
                    std::shared_lock<std::shared_mutex> mlock(trainer_->getModelAccessMutex());
                    std::optional<geosun::splat::training::EvalMetrics> metrics_opt;
                    // RunArtifacts::save_eval_summary() is the single writer for manual eval so
                    // save_summary_json=false never overwrites eval_summary.json and true writes once.
                    const auto st = trainer_->evaluate_current_model(
                        stop_tok, save_summary_json, &metrics_opt, /*write_summary=*/false);
                    if (tr_stream != nullptr) {
                        (void)cudaStreamSynchronize(tr_stream);
                    }
                    const double elapsed = std::chrono::duration<double>(
                                               std::chrono::steady_clock::now() - t0)
                                               .count();
                    if (metrics_opt && metrics_opt->cancelled) {
                        std::lock_guard<std::mutex> lk(state_mutex_);
                        pending_eval_completion_ = ManualEvalStatus{
                            .completed = true,
                            .cancelled = true,
                            .success = false,
                            .iter = eval_iter,
                            .elapsed_sec = elapsed,
                        };
                        done_guard();
                        return;
                    }
                    if (!st || !metrics_opt || !metrics_opt->valid) {
                        const std::string msg = !st ? geosun::splat::format_for_developer(st.error())
                                                    : std::string("Manual evaluation produced no valid metrics");
                        std::lock_guard<std::mutex> lk(state_mutex_);
                        pending_eval_completion_ = ManualEvalStatus{
                            .completed = true,
                            .cancelled = false,
                            .success = false,
                            .iter = eval_iter,
                            .elapsed_sec = elapsed,
                            .error = msg,
                        };
                        done_guard();
                        return;
                    }
                    const char* status_str =
                        (cur_state == SessionState::Completed) ? "completed" : "manual_eval";
                    const auto rec = RunArtifacts::make_history_record(*metrics_opt, status_str);
                    const auto summary = eval_metrics_to_summary(*metrics_opt);
                    std::vector<EvalHistoryRecord> records_snap;
                    {
                        std::lock_guard<std::mutex> lk(state_mutex_);
                        eval_records_.push_back(rec);
                        records_snap = eval_records_;
                        last_eval_ = summary;
                    }
                    telemetry_revision_.fetch_add(1, std::memory_order_release);
                    if (save_summary_json && !out_dir.empty()) {
                        if (const auto ev_st = RunArtifacts::save_eval_summary(
                                out_dir, *metrics_opt, &records_snap, status_str, eval_elapsed, eval_loss);
                            !ev_st) {
                            LOG_WARN("Failed writing manual eval_summary.json: {}", ev_st.error());
                        }
                    }
                    std::lock_guard<std::mutex> lk(state_mutex_);
                    pending_eval_completion_ = ManualEvalStatus{
                        .completed = true,
                        .cancelled = false,
                        .success = true,
                        .iter = eval_iter,
                        .elapsed_sec = elapsed,
                        .summary = summary,
                    };
                } catch (const std::exception& ex) {
                    const double elapsed = std::chrono::duration<double>(
                                               std::chrono::steady_clock::now() - t0)
                                               .count();
                    LOG_ERROR("Manual eval exception: {}", ex.what());
                    std::lock_guard<std::mutex> lk(state_mutex_);
                    pending_eval_completion_ = ManualEvalStatus{
                        .completed = true,
                        .cancelled = false,
                        .success = false,
                        .iter = eval_iter,
                        .elapsed_sec = elapsed,
                        .error = ex.what(),
                    };
                }
                done_guard();
            });
        return true;
    }

    void TrainingSession::cancel_manual_eval() noexcept {
        eval_stop_source_.request_stop();
    }

    void TrainingSession::pollUpdates(const double /*dt_seconds*/) {
        auto snap = geosun::splat::core::Logger::get().log_buffer_snapshot(last_log_gen_);
        if (snap.generation != last_log_gen_) {
            last_log_gen_ = snap.generation;
            for (const auto& entry : snap.entries) {
                const std::time_t tt = std::chrono::system_clock::to_time_t(entry.timestamp);
                std::tm tm{};
#ifdef _WIN32
                localtime_s(&tm, &tt);
#else
                localtime_r(&tt, &tm);
#endif
                const std::string line = std::format(
                    "[{:02d}:{:02d}:{:02d}] [{}] {}",
                    tm.tm_hour, tm.tm_min, tm.tm_sec,
                    geosun::splat::core::Logger::to_string(entry.level),
                    entry.message);
                log_lines_.push_back(LogLine{entry.level, line});
                if (log_lines_.size() > kMaxLogLines) {
                    log_lines_.pop_front();
                }
            }
        }

        // Attach any post-partition .rad preview model on the main thread without clearing dataset context.
        {
            std::shared_ptr<geosun::splat::core::SplatData> ready_rad;
            {
                std::lock_guard<std::mutex> plk(partition_runner_mutex_);
                if (!partition_runner_ && pending_rad_preview_) {
                    ready_rad = std::move(pending_rad_preview_);
                }
            }
            if (ready_rad) {
                standalone_splat_ = std::move(ready_rad);
                pending_rad_preview_attach_.store(true, std::memory_order_release);
                training_render_dirty_.store(true);
            }
        }

        if (auto runner = [&]() {
                std::lock_guard<std::mutex> plk(partition_runner_mutex_);
                return partition_runner_;
            }();
            runner) {
            const auto part_snap = runner->snapshot();
            const double now = steady_now_sec();
            if (part_snap.stage_epoch != last_partition_stage_epoch_) {
                last_partition_stage_epoch_ = part_snap.stage_epoch;
                resetTelemetryBuffers();
                {
                    std::lock_guard<std::mutex> slk(state_mutex_);
                    clock_tracker_.reset(0);
                    clock_tracker_.start(now);
                }
                {
                    std::lock_guard<std::mutex> tlk(telemetry_mutex_);
                    telemetry_series_label_ = part_snap.stage_label;
                    telemetry_revision_.fetch_add(1, std::memory_order_release);
                }
                training_render_dirty_.store(true);
            }
            bool had_trainer = false;
            bool actively_stepping = false;
            bool tr_paused = false;
            int iter = 0;
            drain_scratch_.clear();
            runner->with_active_trainer([&](geosun::splat::training::Trainer& tr) {
                had_trainer = true;
                tr_paused = tr.is_paused();
                actively_stepping = tr.is_running() && !tr_paused;
                iter = tr.get_current_iteration();
                tr.drain_loss_telemetry(drain_scratch_);
            });
            if (had_trainer) {
                {
                    std::lock_guard<std::mutex> lk(state_mutex_);
                    clock_tracker_.sampleProgress(now, iter, actively_stepping);
                    if (runner->is_paused() || tr_paused) {
                        if (state_ == SessionState::Training) {
                            state_ = SessionState::Paused;
                        }
                    } else if (state_ == SessionState::Paused && actively_stepping) {
                        state_ = SessionState::Training;
                    }
                }
                if (actively_stepping && iter > last_render_dirty_iter_) {
                    last_render_dirty_iter_ = iter;
                    training_render_dirty_.store(true);
                }
                if (!drain_scratch_.empty()) {
                    std::lock_guard<std::mutex> tlk(telemetry_mutex_);
                    appendLossSamplesLocked(drain_scratch_);
                }
            }
            return;
        }

        if (!trainer_) {
            return;
        }

        const double now = steady_now_sec();
        const bool actively_stepping = trainer_->is_running() && !trainer_->is_paused();
        const int iter = trainer_->get_current_iteration();
        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            clock_tracker_.sampleProgress(now, iter, actively_stepping);
            if (!actively_stepping) {
                if (state_ == SessionState::Training && trainer_->is_paused()) {
                    state_ = SessionState::Paused;
                }
            } else if (state_ == SessionState::Paused) {
                state_ = SessionState::Training;
            }
        }

        if (actively_stepping && iter > last_render_dirty_iter_) {
            last_render_dirty_iter_ = iter;
            training_render_dirty_.store(true);
        }

        trainer_->drain_loss_telemetry(drain_scratch_);
        if (!drain_scratch_.empty()) {
            std::lock_guard<std::mutex> tlk(telemetry_mutex_);
            appendLossSamplesLocked(drain_scratch_);
        }
    }

    bool TrainingSession::hasRenderableContent() const noexcept {
        return hasSplats() || hasPointCloud();
    }

    bool TrainingSession::hasSplats() const noexcept {
        if (trainer_) {
            return true;
        }
        if (isPartitionTrainingActive()) {
            bool has_active = false;
            (void)withActivePartitionTrainer([&](const geosun::splat::training::Trainer&) {
                has_active = true;
            });
            if (has_active) {
                return true;
            }
        }
        return standalone_splat_ != nullptr && standalone_splat_->size() > 0;
    }

    bool TrainingSession::isTraining() const noexcept {
        std::lock_guard<std::mutex> lk(state_mutex_);
        return state_ == SessionState::Training;
    }

    TrainingStats TrainingSession::stats() const {
        TrainingStats st{};
        const double now = steady_now_sec();
        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            st.state = state_;
            st.last_error = last_error_;
            st.finalizing_stage = finalizing_stage_;
            st.session_start_iter = clock_tracker_.sessionStartIter();
            st.elapsed_seconds = clock_tracker_.elapsedSeconds(now);
            st.recent_iters_per_sec = clock_tracker_.recentItersPerSec();
            st.eval_mode = eval_mode_;
            st.eval_interval = eval_interval_;
            st.last_eval = last_eval_;
        }
        st.is_evaluating = is_evaluating();
        if (auto part_snap = partitionSnapshot(); part_snap.has_value() &&
            (isPartitionTrainingActive() ||
             part_snap->phase == geosun::splat::training::partition::PartitionPhase::Completed ||
             part_snap->phase == geosun::splat::training::partition::PartitionPhase::Cancelled ||
             part_snap->phase == geosun::splat::training::partition::PartitionPhase::Failed)) {
            if (isPartitionTrainingActive()) {
                st.is_partitioned = true;
                st.partition_phase = part_snap->phase;
                st.partition_stage_label = part_snap->stage_label;
                st.partition_block_index = part_snap->current_block_index;
                st.partition_blocks_done = part_snap->blocks_done;
                st.partition_blocks_total = part_snap->blocks_total;
                st.partition_overall_progress = part_snap->overall_progress;
                st.partition_eta_seconds = part_snap->eta_seconds;
                st.iteration = part_snap->current_step;
                st.total_iterations = part_snap->total_steps;
                st.loss = part_snap->current_loss;
                st.splat_count = part_snap->active_splats;
                st.elapsed_seconds = part_snap->elapsed_seconds;
                st.eta_seconds = part_snap->eta_seconds;
                st.has_skybox = (params_.optimization.bg_mode == geosun::splat::core::param::BackgroundMode::Skybox);
                st.has_ppisp = params_.optimization.ppisp_active();
                return st;
            }
        }
        if (trainer_) {
            st.iteration = trainer_->get_progress_iteration();
            st.total_iterations = trainer_->get_total_iterations();
            st.loss = trainer_->get_current_loss();
            st.has_skybox = (trainer_->getSkybox() != nullptr);
            st.has_ppisp = trainer_->hasPPISP();
            st.has_calib_correction =
                (trainer_->getCalibrationCorrection() != nullptr && params_.optimization.calibration_correction);
            st.is_roi_cropped = trainer_->is_roi_cropped();
            if (!st.last_eval.has_value()) {
                if (const auto ev = trainer_->latest_evaluation(); ev.has_value()) {
                    st.last_eval = eval_metrics_to_summary(*ev);
                }
            }
            std::shared_lock<std::shared_mutex> mlock(trainer_->getModelAccessMutex());
            st.splat_count = trainer_->get_strategy().get_model().size();
        } else if (standalone_splat_) {
            st.splat_count = standalone_splat_->size();
        } else if (initial_pc_) {
            st.splat_count = initial_pc_->size();
        }
        st.eta_seconds = computeTrainingTiming(st).eta_seconds;
        return st;
    }

    geosun::splat::training::PerfSnapshot TrainingSession::perf_snapshot() const {
        geosun::splat::training::PerfSnapshot snap{};
        if (isPartitionTrainingActive()) {
            (void)withActivePartitionTrainer([&](const geosun::splat::training::Trainer& tr) {
                snap = tr.perf_snapshot();
            });
        } else if (trainer_) {
            snap = trainer_->perf_snapshot();
        }
        uint64_t dxgi_used = 0;
        uint64_t dxgi_budget = 0;
        bool dxgi_ok = false;
        {
            std::lock_guard<std::mutex> dlk(dxgi_mutex_);
            if (!dxgi_monitor_) {
                dxgi_monitor_ = std::make_unique<DxgiVramMonitor>();
            }
            dxgi_ok = dxgi_monitor_->query(dxgi_used, dxgi_budget);
        }
        if (dxgi_ok) {
            snap.valid = true;
            snap.dxgi_valid = true;
            snap.dxgi_used_bytes = dxgi_used;
            snap.dxgi_budget_bytes = dxgi_budget;
            const uint64_t accounted = snap.model_bytes + snap.optimizer_bytes + snap.arena_bytes;
            snap.other_bytes = dxgi_used > accounted ? (dxgi_used - accounted) : 0;
        }
        return snap;
    }

    TelemetrySnapshot TrainingSession::telemetry_snapshot() const {
        TelemetrySnapshot out{};
        // Load revision before acquiring data locks so out.revision is never ahead of either
        // eval_history or loss arrays; any concurrent publish will force a re-snapshot next frame.
        out.revision = telemetry_revision_.load(std::memory_order_acquire);
        const TrainingStats st = stats();
        const auto timing = computeTrainingTiming(st);
        out.elapsed_seconds = st.elapsed_seconds;
        out.recent_iters_per_sec = st.recent_iters_per_sec;
        out.avg_iters_per_sec = timing.avg_ips;
        out.eta_seconds = timing.eta_seconds;
        out.session_start_iter = st.session_start_iter;
        out.iteration = st.iteration;
        out.total_iterations = st.total_iterations;
        {
            std::lock_guard<std::mutex> slk(state_mutex_);
            out.eval_history = eval_records_;
        }
        {
            std::lock_guard<std::mutex> tlk(telemetry_mutex_);
            out.iters = tel_iters_;
            out.loss_total = tel_loss_total_;
            out.loss_photo = tel_loss_photo_;
            out.loss_grad = tel_loss_grad_;
            out.loss_depth = tel_loss_depth_;
            out.loss_mask = tel_loss_mask_;
            out.loss_normal = tel_loss_normal_;
            out.loss_tv = tel_loss_tv_;
            out.loss_color_var = tel_loss_color_var_;
            out.loss_other_reg = tel_loss_other_reg_;
            out.splats_millions = tel_splats_millions_;
            out.series_label = telemetry_series_label_;
            out.resume_marker_iter = resume_marker_iter_;
        }
        return out;
    }

    ModelSummary TrainingSession::modelSummary() const {
        ModelSummary ms;
        ms.source_name = sourceTitle();
        if (isPartitionTrainingActive()) {
            bool filled = false;
            (void)withActivePartitionTrainer([&](const geosun::splat::training::Trainer& tr) {
                std::shared_lock<std::shared_mutex> mlock(tr.getModelAccessMutex());
                const auto& mdl = tr.get_strategy().get_model();
                ms.splat_count = mdl.active_trainable_count();
                ms.sh_degree = mdl.get_max_sh_degree();
                ms.active_sh_degree = mdl.get_active_sh_degree();
                ms.sb_lobes = mdl.has_spherical_beta() ? mdl.get_sb_lobes() : 0;
                ms.has_skybox = (params_.optimization.bg_mode == geosun::splat::core::param::BackgroundMode::Skybox);
                ms.has_ppisp = tr.hasPPISP();
                filled = true;
            });
            if (filled) {
                return ms;
            }
        }
        if (trainer_) {
            std::shared_lock<std::shared_mutex> mlock(trainer_->getModelAccessMutex());
            const auto& mdl = trainer_->get_strategy().get_model();
            ms.splat_count = mdl.size();
            ms.sh_degree = mdl.get_max_sh_degree();
            ms.active_sh_degree = mdl.get_active_sh_degree();
            ms.sb_lobes = mdl.has_spherical_beta() ? mdl.get_sb_lobes() : 0;
            if (params_.optimization.bg_mode == geosun::splat::core::param::BackgroundMode::Skybox) {
                const auto sky = trainer_->skybox_snapshot();
                ms.has_skybox = sky && geosun::splat::core::skybox_snapshot_is_non_black(*sky);
            }
            ms.has_ppisp = trainer_->hasPPISP();
        } else if (standalone_splat_) {
            ms.splat_count = standalone_splat_->size();
            ms.sh_degree = standalone_splat_->get_max_sh_degree();
            ms.active_sh_degree = standalone_splat_->get_active_sh_degree();
            ms.sb_lobes = standalone_splat_->has_spherical_beta() ? standalone_splat_->get_sb_lobes() : 0;
        } else if (initial_pc_) {
            ms.splat_count = initial_pc_->size();
            ms.is_point_cloud = true;
        }
        return ms;
    }

    void TrainingSession::clearError() {
        std::lock_guard<std::mutex> lk(state_mutex_);
        last_error_.clear();
    }

    std::shared_ptr<geosun::splat::core::Camera> TrainingSession::getCoreCameraByUid(const int uid) {
        if (scene_) {
            if (auto cam = scene_->getCameraByUid(uid)) {
                return cam;
            }
        }
        for (const auto& cam : standalone_cameras_) {
            if (cam && cam->uid() == uid) {
                return cam;
            }
        }
        return nullptr;
    }

    ExportStatus TrainingSession::exportStatus() const {
        std::lock_guard<std::mutex> lk(export_mutex_);
        return export_status_;
    }

    std::optional<geosun::splat::core::SplatData> TrainingSession::captureExportSnapshot(
        std::string& error_out,
        std::shared_ptr<const geosun::splat::core::SkyboxSHSnapshot>* skybox_out) const {
        std::optional<geosun::splat::core::SplatData> snapshot;
        if (skybox_out) {
            skybox_out->reset();
        }
        if (trainer_) {
            // Preserve lock order: render_mutex_ before model_access_mutex_.
            std::shared_lock<std::shared_mutex> rlock(trainer_->getRenderMutex());
            std::shared_lock<std::shared_mutex> mlock(trainer_->getModelAccessMutex());
            cudaStreamSynchronize(trainer_->trainingStream());
            const auto st = geosun::splat::training::with_final_export_model(
                *trainer_, params_, [&](const geosun::splat::core::SplatData& mdl) -> geosun::splat::Status {
                    snapshot = mdl.clone();
                    return {};
                },
                /*apply_sb_strip=*/false);
            if (!st) {
                error_out = geosun::splat::format_for_developer(st.error());
                return std::nullopt;
            }
            if (skybox_out && params_.optimization.bg_mode == geosun::splat::core::param::BackgroundMode::Skybox) {
                *skybox_out = trainer_->capture_skybox_snapshot_locked();
            }
            return snapshot;
        }
        if (standalone_splat_ && standalone_splat_->size() > 0) {
            return standalone_splat_->clone();
        }
        error_out = "当前没有可导出的高斯模型";
        return std::nullopt;
    }

    std::vector<std::filesystem::path> TrainingSession::runAutoExports(
        const RunOptions& opts,
        std::stop_token stop_tok,
        std::vector<std::string>& warnings_out) {
        std::vector<std::filesystem::path> written;
        if (opts.output_dir.empty()) {
            return written;
        }
        std::error_code ec;
        geosun::splat::core::native_fs::create_directories(opts.output_dir, ec);
        if (ec) {
            warnings_out.push_back("自动导出目录创建失败: " + ec.message());
            return written;
        }
        std::shared_ptr<const geosun::splat::core::SkyboxSHSnapshot> skybox_snap;
        std::string snap_err;
        auto snapshot = captureExportSnapshot(snap_err, &skybox_snap);
        if (!snapshot) {
            warnings_out.push_back("自动导出快照失败: " + snap_err);
            return written;
        }
        const bool has_non_black_sky =
            skybox_snap && geosun::splat::core::skybox_snapshot_is_non_black(*skybox_snap);
        const std::string stem = RunArtifacts::sanitize_output_stem(opts.output_stem);

        auto write_one = [&](const bool is_sog, const bool with_bg, const std::string& suffix) {
            if (stop_tok.stop_requested()) {
                return;
            }
            const std::filesystem::path dst =
                opts.output_dir / (stem + suffix + (is_sog ? ".sog" : ".ply"));
            geosun::splat::core::SplatExportOptions exp_opts{};
            exp_opts.include_sb = !is_sog && !params_.optimization.sb_strip_on_export;
            exp_opts.include_background = with_bg;
            const auto prepared = geosun::splat::core::prepare_splat_for_export(
                *snapshot, with_bg ? skybox_snap.get() : nullptr, exp_opts);
            geosun::splat::io::Result<void> res;
            if (is_sog) {
                geosun::splat::io::SogSaveOptions sopt;
                sopt.output_path = dst;
                sopt.kmeans_iterations = std::max(1, params_.sog_iterations);
                sopt.use_gpu = true;
                res = geosun::splat::io::save_sog(prepared.splat, sopt);
            } else {
                geosun::splat::io::PlySaveOptions popt;
                popt.output_path = dst;
                popt.binary = true;
                res = geosun::splat::io::save_ply(prepared.splat, popt);
            }
            if (res) {
                written.push_back(dst);
                LOG_INFO("Auto-exported {}: {}", is_sog ? "SOG" : "PLY",
                         geosun::splat::core::path_to_utf8(dst));
            } else {
                const std::string msg = res.error().format();
                LOG_WARN("Auto-export failed '{}': {}",
                         geosun::splat::core::path_to_utf8(dst), msg);
                warnings_out.push_back("自动导出失败: " + msg);
            }
        };

        auto emit_format = [&](const bool is_sog) {
            if (opts.export_background_variants && has_non_black_sky) {
                write_one(is_sog, true, "_with_bg");
                write_one(is_sog, false, "_fg");
            } else {
                write_one(is_sog, params_.optimization.export_background && has_non_black_sky, "");
            }
        };
        if (opts.auto_export_sog) {
            emit_format(true);
        }
        if (opts.auto_export_ply) {
            emit_format(false);
        }
        return written;
    }

    bool TrainingSession::startExport(const ExportRequest& request, std::string& error_out) {
        using geosun::splat::core::param::OutputFormat;
        if (request.format != OutputFormat::PLY && request.format != OutputFormat::SOG) {
            error_out = "仅支持导出 PLY 或 SOG 格式";
            return false;
        }
        if (isLoading()) {
            error_out = "正在加载数据，请稍候";
            return false;
        }
        if (isTrainerBusyForModelOps()) {
            error_out = "训练进行中或正在停止，无法导出，请先等待暂停或停止完成";
            return false;
        }
        if (is_evaluating()) {
            error_out = "正在执行手动评估，请等待或取消评估后再导出模型";
            return false;
        }
        if (request.path.empty()) {
            error_out = "导出路径为空";
            return false;
        }
        if (exportStatus().active) {
            error_out = "当前已有导出任务正在执行";
            return false;
        }
        if (export_thread_.joinable()) {
            export_thread_.join();
        }

        std::shared_ptr<const geosun::splat::core::SkyboxSHSnapshot> skybox_snap;
        auto snapshot = captureExportSnapshot(error_out, &skybox_snap);
        if (!snapshot) {
            return false;
        }

        const bool is_sog = (request.format == OutputFormat::SOG);
        {
            std::lock_guard<std::mutex> lk(export_mutex_);
            export_status_ = ExportStatus{true, 0.0f, is_sog ? "正在编码 SOG..." : "正在导出 PLY...", "", false};
        }

        auto shared_snap = std::make_shared<geosun::splat::core::SplatData>(std::move(*snapshot));
        const ExportRequest req_copy = request;
        export_thread_ = std::jthread([this, req_copy, is_sog, shared_snap, skybox_snap](std::stop_token stop_tok) {
            (void)geosun::splat::core::bind_active_cuda_device();

            struct ExportStreamScope {
                cudaStream_t stream = nullptr;
                ExportStreamScope() {
                    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
                        stream = nullptr;
                    }
                }
                ~ExportStreamScope() {
                    if (stream) {
                        if (auto* pool = geosun::splat::core::try_live_cuda_memory_pool()) {
                            pool->release_stream(stream);
                        } else {
                            LFS_CUDA_LOG_TEARDOWN(
                                cudaStreamSynchronize(stream), stream,
                                "export worker: synchronize stream");
                        }
                        LFS_CUDA_LOG_STREAM_DESTROY(stream, "export worker: destroy stream");
                    }
                }
            } stream_scope;

            std::optional<geosun::splat::core::CUDAStreamGuard> stream_guard;
            if (stream_scope.stream) {
                stream_guard.emplace(stream_scope.stream);
            }

            auto update_progress = [this, stop_tok](const float p, const std::string& stage) -> bool {
                std::lock_guard<std::mutex> lk(export_mutex_);
                export_status_.progress = p;
                if (!stage.empty()) {
                    export_status_.label = stage;
                }
                return !stop_tok.stop_requested();
            };

            update_progress(0.02f, "正在准备导出数据...");
            geosun::splat::core::SplatExportOptions effective_opts = req_copy.options;
            if (is_sog && effective_opts.include_sb) {
                if (shared_snap->has_spherical_beta()) {
                    LOG_INFO("SOG export ignores Spherical Beta lobes (SOG v2 format only stores SH)");
                }
                effective_opts.include_sb = false;
            }

            const auto prepared = geosun::splat::core::prepare_splat_for_export(*shared_snap, skybox_snap.get(), effective_opts);

            geosun::splat::io::Result<void> res;
            if (is_sog) {
                geosun::splat::io::SogSaveOptions opts;
                opts.output_path = req_copy.path;
                opts.kmeans_iterations = std::max(1, req_copy.sog_iterations);
                opts.use_gpu = true;
                opts.progress_callback = [update_progress](const float p, const std::string& stage) -> bool {
                    return update_progress(0.05f + 0.95f * p, stage);
                };
                res = geosun::splat::io::save_sog(prepared.splat, opts);
            } else {
                geosun::splat::io::PlySaveOptions opts;
                opts.output_path = req_copy.path;
                opts.binary = true;
                opts.progress_callback = [update_progress](const float p, const std::string& stage) -> bool {
                    return update_progress(0.05f + 0.95f * p, stage);
                };
                res = geosun::splat::io::save_ply(prepared.splat, opts);
            }

            std::lock_guard<std::mutex> lk(export_mutex_);
            export_status_.active = false;
            export_status_.progress = res ? 1.0f : 0.0f;
            if (res) {
                export_status_.last_error = false;
                std::string summary = std::format("SH {}", prepared.effective_sh_degree);
                if (!is_sog && prepared.exported_sb_lobes > 0) {
                    summary += std::format(", SB {} 瓣", prepared.exported_sb_lobes);
                }
                if (prepared.merged_background) {
                    summary += ", 含合并天空背景";
                }
                export_status_.last_message = std::format(
                    "已导出 {}: {} ({})",
                    is_sog ? "SOG" : "PLY",
                    geosun::splat::core::path_to_utf8(req_copy.path),
                    summary);
                LOG_INFO("{}", export_status_.last_message);
            } else {
                export_status_.last_error = true;
                export_status_.last_message = res.error().format();
                LOG_ERROR("Export {} failed: {}", is_sog ? "SOG" : "PLY", export_status_.last_message);
            }
        });
        return true;
    }

    bool TrainingSession::startExportPly(const std::filesystem::path& path, std::string& error_out) {
        return startExport(
            ExportRequest{
                .format = geosun::splat::core::param::OutputFormat::PLY,
                .path = path,
                .options = {
                    .include_sb = !params_.optimization.sb_strip_on_export,
                    .include_background = params_.optimization.export_background,
                },
                .sog_iterations = params_.sog_iterations,
            },
            error_out);
    }

    bool TrainingSession::startExportSog(const std::filesystem::path& path, std::string& error_out) {
        return startExport(
            ExportRequest{
                .format = geosun::splat::core::param::OutputFormat::SOG,
                .path = path,
                .options = {
                    .include_sb = false,
                    .include_background = params_.optimization.export_background,
                },
                .sog_iterations = params_.sog_iterations,
            },
            error_out);
    }

    bool TrainingSession::saveCheckpointAtomicLocked(
        const std::filesystem::path& dst_path,
        std::string& error_out) {
        if (!trainer_) {
            error_out = "需要先初始化或运行训练，才能保存训练 Checkpoint (.resume)";
            return false;
        }
        std::error_code ec;
        if (const auto parent = dst_path.parent_path(); !parent.empty()) {
            geosun::splat::core::native_fs::create_directories(parent, ec);
            if (ec) {
                error_out = "无法创建 Checkpoint 目录: " + geosun::splat::core::path_to_utf8(parent);
                return false;
            }
        }

        // Preserve lock order: render_mutex_ before model_access_mutex_.
        std::shared_lock<std::shared_mutex> rlock(trainer_->getRenderMutex());
        // Flush pending lazy Adam updates exclusively before reading model/optimizer state.
        // Callers run on the training thread at a step boundary/finalization or while paused/stopped.
        trainer_->flush_optimizer_lazy_steps();
        std::shared_lock<std::shared_mutex> mlock(trainer_->getModelAccessMutex());
        cudaStreamSynchronize(trainer_->trainingStream());

        std::filesystem::path tmp_path = dst_path;
        tmp_path += ".tmp";
        {
            std::ofstream ofs;
            if (!geosun::splat::core::open_file_for_write(
                    tmp_path, std::ios::out | std::ios::binary | std::ios::trunc, ofs)) {
                error_out = "无法打开临时文件: " + geosun::splat::core::path_to_utf8(tmp_path);
                return false;
            }
            const auto snap_params = trainer_->getParams();
            const int saved_iter = trainer_->get_progress_iteration();
            const auto res = geosun::splat::training::serialize_checkpoint(
                ofs,
                saved_iter,
                trainer_->get_strategy(),
                snap_params,
                trainer_->getBilateralGrid(),
                trainer_->getPPISP(),
                trainer_->getCalibrationCorrection(),
                trainer_->getSkybox(),
                trainer_->getCameraLightGrid(),
                trainer_->getCameraVeilingGlare());
            if (!res) {
                ofs.close();
                geosun::splat::core::native_fs::remove(tmp_path, ec);
                error_out = geosun::splat::format_for_developer(res.error());
                return false;
            }
            ofs.flush();
            ofs.close();
            if (!ofs) {
                geosun::splat::core::native_fs::remove(tmp_path, ec);
                error_out = "写入 Checkpoint 临时文件失败: " + geosun::splat::core::path_to_utf8(tmp_path);
                return false;
            }
        }
        if (!atomic_replace_checkpoint_file(tmp_path, dst_path, error_out)) {
            return false;
        }
        LOG_INFO("Saved checkpoint '{}' (iter={})",
                 geosun::splat::core::path_to_utf8(dst_path), trainer_->get_progress_iteration());
        return true;
    }

    size_t TrainingSession::async_checkpoint_required_ram_bytes(
        const size_t estimated_payload_bytes) noexcept {
        if (estimated_payload_bytes == 0) {
            return kAsyncCkptMinFreeRamBytes;
        }
        // Fixed 64 MiB chunked staging eliminates geometric 2x doubling: peak RAM
        // is strictly 1.0x payload + <=1 chunk slack + kAsyncCkptMinFreeRamBytes headroom.
        constexpr size_t kFixedOverhead = kAsyncCkptMinFreeRamBytes + kAsyncCkptChunkSlackBytes;
        if (estimated_payload_bytes > std::numeric_limits<size_t>::max() - kFixedOverhead) {
            return std::numeric_limits<size_t>::max();
        }
        return kFixedOverhead + estimated_payload_bytes;
    }

    bool TrainingSession::should_use_async_checkpoint_write(
        const size_t available_ram_bytes,
        const size_t estimated_payload_bytes) noexcept {
        if (available_ram_bytes < kAsyncCkptMinFreeRamBytes) {
            return false;
        }
        if (estimated_payload_bytes == 0) {
            return true;
        }
        const size_t required = async_checkpoint_required_ram_bytes(estimated_payload_bytes);
        if (required == std::numeric_limits<size_t>::max()) {
            return false;
        }
        return available_ram_bytes >= required;
    }

    bool TrainingSession::writeSerializedCheckpointAtomic(
        const std::filesystem::path& dst_path,
        ChunkedCheckpointPayload& payload,
        std::string& error_out,
        const bool release_chunks_as_written) {
        if (dst_path.empty()) {
            error_out = "Checkpoint 路径为空";
            return false;
        }
        std::filesystem::path tmp_path;
        bool tmp_opened = false;
        try {
            std::error_code ec;
            if (const auto parent = dst_path.parent_path(); !parent.empty()) {
                geosun::splat::core::native_fs::create_directories(parent, ec);
                if (ec) {
                    error_out = "无法创建 Checkpoint 目录: " + geosun::splat::core::path_to_utf8(parent);
                    return false;
                }
            }

            tmp_path = dst_path;
            tmp_path += ".tmp";
            {
                std::ofstream ofs;
                if (!geosun::splat::core::open_file_for_write(
                        tmp_path, std::ios::out | std::ios::binary | std::ios::trunc, ofs)) {
                    error_out = "无法打开临时文件: " + geosun::splat::core::path_to_utf8(tmp_path);
                    return false;
                }
                tmp_opened = true;
                for (auto& chunk : payload.chunks) {
                    const std::size_t chunk_sz = chunk.size();
                    if (chunk_sz > 0) {
                        ofs.write(chunk.data(), static_cast<std::streamsize>(chunk_sz));
                        if (!ofs) {
                            break;
                        }
                    }
                    if (release_chunks_as_written) {
                        payload.total_size = (payload.total_size >= chunk_sz) ? (payload.total_size - chunk_sz) : 0u;
                        std::vector<char>{}.swap(chunk);
                    }
                }
                ofs.flush();
                ofs.close();
                if (!ofs) {
                    geosun::splat::core::native_fs::remove(tmp_path, ec);
                    error_out = "写入 Checkpoint 临时文件失败: " + geosun::splat::core::path_to_utf8(tmp_path);
                    return false;
                }
            }
            return atomic_replace_checkpoint_file(tmp_path, dst_path, error_out);
        } catch (const std::exception& ex) {
            if (tmp_opened && !tmp_path.empty()) {
                try {
                    std::error_code rm_ec;
                    geosun::splat::core::native_fs::remove(tmp_path, rm_ec);
                } catch (...) {
                }
            }
            try {
                error_out = ex.what();
            } catch (...) {
            }
            return false;
        } catch (...) {
            if (tmp_opened && !tmp_path.empty()) {
                try {
                    std::error_code rm_ec;
                    geosun::splat::core::native_fs::remove(tmp_path, rm_ec);
                } catch (...) {
                }
            }
            try {
                error_out = "未知异常导致 Checkpoint 写入失败";
            } catch (...) {
            }
            return false;
        }
    }

    void TrainingSession::waitPendingCheckpointWriter() {
        std::lock_guard<std::mutex> join_lk(ckpt_writer_join_mutex_);
        if (ckpt_writer_thread_.joinable()) {
            ckpt_writer_thread_.join();
        }
    }

    bool TrainingSession::enqueueAsyncCheckpointWrite(
        const std::filesystem::path& dst_path,
        ChunkedCheckpointPayload&& payload,
        std::string& error_out) {
        if (dst_path.empty()) {
            error_out = "Checkpoint 路径为空";
            return false;
        }
        // Strict join barrier before touching the shared payload buffer or .tmp path.
        // The background writer never acquires ckpt_writer_join_mutex_.
        std::lock_guard<std::mutex> join_lk(ckpt_writer_join_mutex_);
        if (ckpt_writer_thread_.joinable()) {
            ckpt_writer_thread_.join();
        }
        ckpt_writer_payload_.clear();
        ckpt_writer_payload_ = std::move(payload);
        try {
            ckpt_writer_thread_ = std::thread([this, dst_path]() {
                try {
                    const std::size_t payload_bytes = ckpt_writer_payload_.size();
                    std::string write_err;
                    const bool ok = writeSerializedCheckpointAtomic(
                        dst_path, ckpt_writer_payload_, write_err, /*release_chunks_as_written=*/true);
                    // Release any remaining staged chunks immediately after disk commit or failure.
                    ckpt_writer_payload_.clear();
                    if (ok) {
                        {
                            std::lock_guard<std::mutex> lk(state_mutex_);
                            last_checkpoint_path_ = dst_path;
                        }
                        try {
                            LOG_INFO("Saved async checkpoint '{}' ({} bytes)",
                                     geosun::splat::core::path_to_utf8(dst_path), payload_bytes);
                        } catch (...) {
                        }
                    } else {
                        try {
                            LOG_WARN("Async periodic checkpoint save failed for '{}': {}",
                                     geosun::splat::core::path_to_utf8(dst_path), write_err);
                        } catch (...) {
                        }
                    }
                } catch (const std::exception& ex) {
                    // Always release staged RAM before attempting to log.
                    ckpt_writer_payload_.clear();
                    try {
                        LOG_WARN("Async periodic checkpoint writer failed with exception: {}", ex.what());
                    } catch (...) {
                    }
                } catch (...) {
                    ckpt_writer_payload_.clear();
                    try {
                        LOG_WARN("Async periodic checkpoint writer failed with unknown exception");
                    } catch (...) {
                    }
                }
            });
            return true;
        } catch (const std::exception& ex) {
            LOG_WARN("Failed to spawn async checkpoint writer ({}); falling back to sync write", ex.what());
            const bool ok = writeSerializedCheckpointAtomic(
                dst_path, ckpt_writer_payload_, error_out, /*release_chunks_as_written=*/true);
            ckpt_writer_payload_.clear();
            if (ok) {
                std::lock_guard<std::mutex> lk(state_mutex_);
                last_checkpoint_path_ = dst_path;
            }
            return ok;
        }
    }

    bool TrainingSession::saveCheckpointAsyncPeriodic(
        const std::filesystem::path& dst_path,
        std::string& error_out) {
        if (!trainer_) {
            error_out = "需要先初始化或运行训练，才能保存训练 Checkpoint (.resume)";
            return false;
        }
        if (dst_path.empty()) {
            error_out = "Checkpoint 路径为空";
            return false;
        }

        // Strict join barrier BEFORE checking available RAM or acquiring trainer locks.
        // Ensures any prior async snapshot frees its RAM and completes its .tmp commit first.
        waitPendingCheckpointWriter();

        size_t estimated_payload_bytes = 0;
        {
            std::shared_lock<std::shared_mutex> mlock(trainer_->getModelAccessMutex());
            const auto& model = trainer_->get_strategy().get_model();
            const int64_t splat_count = model.size();
            if (splat_count > 0) {
                // Base attributes (means/sh0/scaling/rotation/opacity/deleted/densification_info)
                // + Adam/MRNF/LFSG state (~152 B/splat), plus ~6 B/float (fp32 param + quantized Adam)
                // for SH-rest, plus FP16 SB params (12 B/lobe) + SHrank state (4 B/lobe).
                const size_t sh_rest_floats = model.max_sh_coeffs_rest() * 3u;
                const size_t sb_lobes =
                    model.has_spherical_beta() ? static_cast<size_t>(std::max(0, model.get_sb_lobes())) : 0u;
                const size_t sb_bytes =
                    sb_lobes * (static_cast<size_t>(geosun::splat::core::SplatData::SB_PARAMS_PER_LOBE) * 2u +
                                static_cast<size_t>(geosun::splat::training::sb_shrank::kBytesPerLobe));
                const size_t bytes_per_splat = 152u + sh_rest_floats * 6u + sb_bytes;
                const auto n = static_cast<size_t>(splat_count);
                estimated_payload_bytes =
                    n <= std::numeric_limits<size_t>::max() / bytes_per_splat
                        ? n * bytes_per_splat
                        : std::numeric_limits<size_t>::max();
            }
            if (const auto* bg = trainer_->getBilateralGrid();
                bg != nullptr && estimated_payload_bytes != std::numeric_limits<size_t>::max()) {
                // grids (fp32, 4 B) + Codec8 packed moments (2 B) + warp bounds (0.5 B/elem -> <= 7 B/elem).
                const size_t slice_elems =
                    static_cast<size_t>(std::max(0, bg->num_images())) *
                    static_cast<size_t>(std::max(0, bg->channels())) *
                    static_cast<size_t>(std::max(0, bg->grid_guidance())) *
                    static_cast<size_t>(std::max(0, bg->grid_height())) *
                    static_cast<size_t>(std::max(0, bg->grid_width()));
                const size_t bg_bytes =
                    slice_elems <= std::numeric_limits<size_t>::max() / size_t{7}
                        ? slice_elems * size_t{7}
                        : std::numeric_limits<size_t>::max();
                estimated_payload_bytes =
                    bg_bytes <= std::numeric_limits<size_t>::max() - estimated_payload_bytes
                        ? estimated_payload_bytes + bg_bytes
                        : std::numeric_limits<size_t>::max();
            }
        }

        const size_t available_ram = geosun::splat::io::get_available_physical_memory();
        if (!should_use_async_checkpoint_write(available_ram, estimated_payload_bytes)) {
            const size_t required_ram = async_checkpoint_required_ram_bytes(estimated_payload_bytes);
            LOG_INFO("Low available RAM/commit ({} MiB < {} MiB for ~{} MiB checkpoint); "
                     "falling back to sync checkpoint write for '{}'",
                     available_ram >> 20,
                     required_ram >> 20,
                     estimated_payload_bytes >> 20,
                     geosun::splat::core::path_to_utf8(dst_path));
            if (!saveCheckpointAtomicLocked(dst_path, error_out)) {
                return false;
            }
            std::lock_guard<std::mutex> lk(state_mutex_);
            last_checkpoint_path_ = dst_path;
            return true;
        }

        ChunkedCheckpointPayload payload;
        bool need_sync_fallback = false;
        std::string serialize_err;
        int saved_iter = 0;
        {
            // Preserve lock order: render_mutex_ before model_access_mutex_.
            std::shared_lock<std::shared_mutex> rlock(trainer_->getRenderMutex());
            // Flush pending lazy Adam updates exclusively before reading model/optimizer state.
            trainer_->flush_optimizer_lazy_steps();
            std::shared_lock<std::shared_mutex> mlock(trainer_->getModelAccessMutex());
            cudaStreamSynchronize(trainer_->trainingStream());

            try {
                ChunkedOstreamBuf buf(ChunkedOstreamBuf::kDefaultChunkBytes, estimated_payload_bytes);
                std::ostream os(&buf);
                const auto snap_params = trainer_->getParams();
                saved_iter = trainer_->get_progress_iteration();
                const auto res = geosun::splat::training::serialize_checkpoint(
                    os,
                    saved_iter,
                    trainer_->get_strategy(),
                    snap_params,
                    trainer_->getBilateralGrid(),
                    trainer_->getPPISP(),
                    trainer_->getCalibrationCorrection(),
                    trainer_->getSkybox(),
                    trainer_->getCameraLightGrid(),
                    trainer_->getCameraVeilingGlare());
                os.flush();
                if (buf.oom()) {
                    need_sync_fallback = true;
                } else if (!res) {
                    serialize_err = geosun::splat::format_for_developer(res.error());
                } else if (!os) {
                    serialize_err = "内存序列化 Checkpoint 失败";
                } else {
                    payload = buf.take_payload();
                }
            } catch (const std::bad_alloc&) {
                need_sync_fallback = true;
            }
            // Release rlock, mlock, and any partial staging buffer before fallback or disk I/O.
        }

        if (need_sync_fallback) {
            payload.clear();
            LOG_WARN("Out of memory staging async checkpoint at iter {}; falling back to sync write", saved_iter);
            if (!saveCheckpointAtomicLocked(dst_path, error_out)) {
                return false;
            }
            std::lock_guard<std::mutex> lk(state_mutex_);
            last_checkpoint_path_ = dst_path;
            return true;
        }
        if (!serialize_err.empty()) {
            error_out = std::move(serialize_err);
            return false;
        }

        LOG_INFO("Queued async periodic checkpoint '{}' (iter={}, {} bytes, {} chunks)",
                 geosun::splat::core::path_to_utf8(dst_path),
                 saved_iter,
                 payload.size(),
                 payload.chunks.size());
        return enqueueAsyncCheckpointWrite(dst_path, std::move(payload), error_out);
    }

    bool TrainingSession::saveCheckpoint(const std::filesystem::path& path, std::string& error_out) {
        if (isLoading()) {
            error_out = "正在加载数据，请稍候";
            return false;
        }
        if (isTrainerBusyForModelOps()) {
            error_out = "请先等待训练暂停或完全停止后再保存 Checkpoint";
            return false;
        }
        if (is_evaluating()) {
            error_out = "正在执行手动评估，请等待或取消评估后再保存 Checkpoint";
            return false;
        }
        if (path.empty()) {
            error_out = "Checkpoint 路径为空";
            return false;
        }
        waitPendingCheckpointWriter();
        if (!saveCheckpointAtomicLocked(path, error_out)) {
            return false;
        }
        std::lock_guard<std::mutex> lk(state_mutex_);
        last_checkpoint_path_ = path;
        return true;
    }

    std::string TrainingSession::sourceTitle() const {
        if (!params_.dataset.data_path.empty()) {
            const auto name = params_.dataset.data_path.filename();
            if (!name.empty()) {
                return geosun::splat::core::path_to_utf8(name);
            }
            return geosun::splat::core::path_to_utf8(params_.dataset.data_path);
        }
        if (!standalone_path_.empty()) {
            return geosun::splat::core::path_to_utf8(standalone_path_.filename());
        }
        return "未加载场景";
    }

} // namespace geosun::splat::app
