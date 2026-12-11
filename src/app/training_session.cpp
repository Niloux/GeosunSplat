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
#include "io/exporter.hpp"
#include "io/loader.hpp"
#include "io/scene_bundle.hpp"
#include "io/scene_policy.hpp"
#include "training/checkpoint.hpp"
#include "training/components/rolling_shutter.hpp"
#include "training/strategies/istrategy.hpp"
#include "training/training_setup.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <ctime>
#include <format>
#include <fstream>
#include <shared_mutex>
#include <utility>

namespace lfs::app {

    namespace {
        std::string to_lower_ascii(std::string s) {
            std::transform(s.begin(), s.end(), s.begin(), [](const unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            return s;
        }

        void try_attach_rolling_shutter(const std::filesystem::path& dir,
                                        const lfs::core::param::OptimizationParameters& opt,
                                        lfs::core::Scene& scene) {
            if (opt.undistort) {
                return;
            }
            auto table = lfs::training::read_rolling_shutter(dir);
            if (table && table->has_value()) {
                auto cams = scene.getAllCameras();
                if (auto res = lfs::training::attach_rolling_shutter(**table, cams); !res) {
                    LOG_WARN("Rolling shutter attach skipped on preview load: {}", res.error());
                }
            }
        }
    } // namespace

    TrainingSession::TrainingSession()
        : params_(default_training_parameters()),
          scene_(std::make_unique<lfs::core::Scene>()) {}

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
        if (trainer_) {
            trainer_->request_stop();
        }
        if (train_thread_.joinable()) {
            train_thread_.request_stop();
            train_thread_.join();
        }
    }

    void TrainingSession::joinLoadWorker() {
        if (load_thread_.joinable()) {
            load_thread_.request_stop();
            load_thread_.join();
        }
    }

    void TrainingSession::clearLoadedScene() {
        joinWorker();
        if (trainer_) {
            trainer_->shutdown();
            trainer_.reset();
        }
        standalone_splat_.reset();
        standalone_path_.clear();
        initial_pc_.reset();
        standalone_cameras_.clear();
        cropbox_geom_.reset();
        las_prior_sidecar_.reset();
        loaded_dataset_fingerprint_.reset();
        train_cam_count_ = 0;
        val_cam_count_ = 0;
        loss_iters_.clear();
        loss_values_.clear();
        loss_ema_values_.clear();
        last_recorded_iter_ = -1;
        train_elapsed_sec_ = 0.0;
        if (!scene_) {
            scene_ = std::make_unique<lfs::core::Scene>();
        } else {
            scene_->clear();
        }
    }

    void TrainingSession::shutdown() {
        joinLoadWorker();
        joinWorker();
        if (export_thread_.joinable()) {
            export_thread_.request_stop();
            export_thread_.join();
        }
        if (trainer_) {
            trainer_->shutdown();
            trainer_.reset();
        }
        standalone_splat_.reset();
        initial_pc_.reset();
        standalone_cameras_.clear();
        las_prior_sidecar_.reset();
        if (scene_) {
            scene_->clear();
        }
    }

    void TrainingSession::countSceneCameras(const lfs::core::Scene& scene, int& out_train_count, int& out_val_count) {
        out_train_count = 0;
        out_val_count = 0;
        for (const auto& cam : scene.getAllCameras()) {
            if (!cam) {
                continue;
            }
            if (cam->split() == lfs::core::CameraSplit::Eval) {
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

        auto loaded = lfs::core::param::read_training_parameters_from_json(path, params_);
        if (!loaded) {
            error_out = lfs::format_for_developer(loaded.error());
            LOG_ERROR("Failed to load config '{}': {}", lfs::core::path_to_utf8(path), error_out);
            return false;
        }

        if (const auto norm = normalize_loaded_training_parameters(*loaded); !norm) {
            error_out = norm.error();
            LOG_ERROR("Invalid scaled config '{}': {}", lfs::core::path_to_utf8(path), error_out);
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
                params_.dataset.output_path = lfs::core::param::default_dataset_output_path(params_.dataset.data_path);
            }
        }

        loaded_config_path_ = path;
        LOG_INFO("Loaded training config: {}", lfs::core::path_to_utf8(path));
        return true;
    }

    bool TrainingSession::saveConfigJson(const std::filesystem::path& path, std::string& error_out) const {
        if (path.empty()) {
            error_out = "输出配置路径为空";
            return false;
        }
        if (const auto res = lfs::core::param::save_training_parameters_to_json(params_, path); !res) {
            error_out = res.error();
            return false;
        }
        LOG_INFO("Saved training config: {}", lfs::core::path_to_utf8(path));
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
        const auto trainer_cfg = dir / "trainer.json";
        if (!lfs::core::native_fs::is_regular_file(trainer_cfg, ec)) {
            const auto bundle_path = dir / "scene.dat";
            if (!lfs::core::native_fs::is_regular_file(bundle_path, ec)) {
                if (dir != previous_data_path) {
                    params_.cropbox.reset();
                    params_.cropbox_rotation.reset();
                }
                return true;
            }

            const auto bundle = lfs::io::read_scene_bundle_cached(bundle_path);
            if (!bundle) {
                error_out = bundle.error();
                LOG_ERROR("Failed to auto-load dataset bundle '{}': {}",
                          lfs::core::path_to_utf8(bundle_path), error_out);
                return false;
            }

            auto base_params = default_training_parameters();
            if (params_.dataset.output_path_explicit && !params_.dataset.output_path.empty()) {
                base_params.dataset.output_path = params_.dataset.output_path;
                base_params.dataset.output_path_explicit = true;
            }
            base_params.dataset.data_path = dir;

            if (const auto res = lfs::io::apply_scene_bundle_policy(base_params, **bundle); !res) {
                error_out = res.error();
                LOG_ERROR("Failed to apply scene policy for '{}': {}",
                          lfs::core::path_to_utf8(bundle_path), error_out);
                return false;
            }

            if (const auto norm = normalize_loaded_training_parameters(base_params, /*apply_step_scaling=*/false);
                !norm) {
                error_out = norm.error();
                LOG_ERROR("Invalid scene policy parameters for '{}': {}",
                          lfs::core::path_to_utf8(bundle_path), error_out);
                return false;
            }

            params_ = std::move(base_params);
            params_.dataset.data_path = dir;
            if (!params_.dataset.output_path.empty()) {
                params_.dataset.output_path_explicit = true;
            } else {
                params_.dataset.output_path = lfs::core::param::default_dataset_output_path(dir);
                params_.dataset.output_path_explicit = false;
            }

            loaded_config_path_.clear();
            out_auto_loaded = true;
            LOG_INFO("Auto-applied scene bundle policy: {} (iterations={}, max_cap={})",
                     lfs::core::path_to_utf8(bundle_path),
                     params_.optimization.iterations,
                     params_.optimization.max_cap);
            return true;
        }

        auto base_params = default_training_parameters();
        if (params_.dataset.output_path_explicit && !params_.dataset.output_path.empty()) {
            base_params.dataset.output_path = params_.dataset.output_path;
            base_params.dataset.output_path_explicit = true;
        }
        base_params.dataset.data_path = dir;

        auto loaded = lfs::core::param::read_training_parameters_from_json(trainer_cfg, base_params);
        if (!loaded) {
            error_out = lfs::format_for_developer(loaded.error());
            LOG_ERROR("Failed to auto-load dataset config '{}': {}",
                      lfs::core::path_to_utf8(trainer_cfg), error_out);
            return false;
        }

        if (const auto norm = normalize_loaded_training_parameters(*loaded); !norm) {
            error_out = norm.error();
            LOG_ERROR("Invalid scaled dataset config '{}': {}",
                      lfs::core::path_to_utf8(trainer_cfg), error_out);
            return false;
        }

        params_ = std::move(*loaded);
        params_.dataset.data_path = dir;
        if (!params_.dataset.output_path.empty()) {
            params_.dataset.output_path_explicit = true;
        } else if (base_params.dataset.output_path_explicit && !base_params.dataset.output_path.empty()) {
            params_.dataset.output_path = base_params.dataset.output_path;
            params_.dataset.output_path_explicit = true;
        } else {
            params_.dataset.output_path = lfs::core::param::default_dataset_output_path(dir);
            params_.dataset.output_path_explicit = false;
        }

        loaded_config_path_ = trainer_cfg;
        out_auto_loaded = true;
        LOG_INFO("Auto-loaded dataset config: {}", lfs::core::path_to_utf8(trainer_cfg));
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
            params_.dataset.output_path = lfs::core::param::default_dataset_output_path(dir);
        }

        install_image_loader(params_.dataset.loading_params.use_cpu_memory);

        LOG_INFO("Loading dataset: {}", lfs::core::path_to_utf8(dir));
        if (const auto res = lfs::training::loadTrainingDataIntoScene(params_, *scene_); !res) {
            error_out = res.error();
            LOG_ERROR("Failed to load dataset '{}': {}", lfs::core::path_to_utf8(dir), error_out);
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::Failed;
            last_error_ = error_out;
            return false;
        }

        try_attach_rolling_shutter(dir, params_.optimization, *scene_);
        countSceneCameras(*scene_, train_cam_count_, val_cam_count_);
        initial_pc_ = scene_->getInitialPointCloud();
        cropbox_geom_ = lfs::training::resolve_training_cropbox_geom(*scene_);
        las_prior_sidecar_ = lfs::training::read_las_prior_sidecar(dir);
        loaded_dataset_fingerprint_ = captureDatasetLoadFingerprint(params_);

        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::DatasetReady;
            last_error_.clear();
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

        const auto ext = to_lower_ascii(lfs::core::path_to_utf8(file.extension()));
        if (ext == ".resume" || lfs::core::load_checkpoint_header(file).has_value()) {
            auto splat_res = lfs::core::load_checkpoint_splat_data(file);
            if (!splat_res) {
                error_out = splat_res.error();
                LOG_ERROR("Checkpoint load failed '{}': {}", lfs::core::path_to_utf8(file), error_out);
                return false;
            }
            standalone_splat_ = std::make_shared<lfs::core::SplatData>(std::move(*splat_res));
            if (auto ckpt_params = lfs::core::load_checkpoint_params(file); ckpt_params) {
                params_ = std::move(*ckpt_params);
                // The checkpoint is a training state, so starting training resumes it instead of training anew.
                params_.resume_checkpoint = file;
            }
            standalone_path_ = file;
            {
                std::lock_guard<std::mutex> lk(state_mutex_);
                state_ = SessionState::StandaloneReady;
                last_error_.clear();
            }
            LOG_INFO("Loaded checkpoint '{}' ({} splats)", lfs::core::path_to_utf8(file), standalone_splat_->size());
            return true;
        }

        auto loader = lfs::io::Loader::create();
        auto loaded = loader->load(file);
        if (!loaded) {
            error_out = loaded.error().format();
            LOG_ERROR("Load failed '{}': {}", lfs::core::path_to_utf8(file), error_out);
            return false;
        }

        standalone_path_ = file;
        std::visit(
            [&](auto&& payload) {
                using T = std::decay_t<decltype(payload)>;
                if constexpr (std::is_same_v<T, std::shared_ptr<lfs::core::SplatData>>) {
                    standalone_splat_ = payload;
                } else if constexpr (std::is_same_v<T, lfs::io::LoadedScene>) {
                    initial_pc_ = payload.point_cloud;
                    standalone_cameras_.reserve(payload.cameras.size());
                    for (const auto& cam : payload.cameras) {
                        if (cam) {
                            standalone_cameras_.push_back(cam);
                        }
                    }
                    train_cam_count_ = static_cast<int>(standalone_cameras_.size());
                    val_cam_count_ = 0;
                } else {
                    error_out = "精简查看器暂不支持 Mesh 文件显示";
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
            params_.dataset.output_path = lfs::core::param::default_dataset_output_path(dir);
        }
        install_image_loader(params_.dataset.loading_params.use_cpu_memory);

        const auto local_params = params_;
        {
            std::lock_guard<std::mutex> lk(load_mutex_);
            pending_load_.reset();
            loading_status_ = LoadingStatus{
                true,
                lfs::core::path_to_utf8(dir.filename().empty() ? dir : dir.filename()),
                "正在读取 COLMAP 相机与稀疏点云...",
            };
        }
        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::Loading;
            last_error_.clear();
        }

        load_thread_ = std::jthread([this, dir, local_params, config_auto_loaded](std::stop_token) {
            (void)lfs::core::bind_active_cuda_device();
            PendingLoadData out;
            out.ready = true;
            out.is_dataset = true;
            out.source_path = dir;
            out.params = local_params;
            out.config_auto_loaded = config_auto_loaded;
            out.scene = std::make_unique<lfs::core::Scene>();

            LOG_INFO("Loading dataset (async): {}", lfs::core::path_to_utf8(dir));
            if (const auto res = lfs::training::loadTrainingDataIntoScene(out.params, *out.scene); !res) {
                out.success = false;
                out.error = res.error();
                LOG_ERROR("Failed to load dataset '{}': {}", lfs::core::path_to_utf8(dir), out.error);
            } else {
                {
                    std::lock_guard<std::mutex> lk(load_mutex_);
                    loading_status_.stage = "正在构建相机视锥与空间范围...";
                }
                try_attach_rolling_shutter(dir, out.params.optimization, *out.scene);
                countSceneCameras(*out.scene, out.train_cam_count, out.val_cam_count);
                out.initial_pc = out.scene->getInitialPointCloud();
                out.cropbox_geom = lfs::training::resolve_training_cropbox_geom(*out.scene);
                out.las_prior_sidecar = lfs::training::read_las_prior_sidecar(dir);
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
                lfs::core::path_to_utf8(file.filename()),
                "正在解析 3D 高斯 / 点云文件...",
            };
        }
        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::Loading;
            last_error_.clear();
        }

        load_thread_ = std::jthread([this, file, local_params](std::stop_token) {
            (void)lfs::core::bind_active_cuda_device();
            PendingLoadData out;
            out.ready = true;
            out.is_dataset = false;
            out.source_path = file;
            out.params = local_params;
            out.scene = std::make_unique<lfs::core::Scene>();

            const auto ext = to_lower_ascii(lfs::core::path_to_utf8(file.extension()));
            if (ext == ".resume" || lfs::core::load_checkpoint_header(file).has_value()) {
                {
                    std::lock_guard<std::mutex> lk(load_mutex_);
                    loading_status_.stage = "正在加载训练 Checkpoint...";
                }
                auto splat_res = lfs::core::load_checkpoint_splat_data(file);
                if (!splat_res) {
                    out.success = false;
                    out.error = splat_res.error();
                    LOG_ERROR("Checkpoint load failed '{}': {}", lfs::core::path_to_utf8(file), out.error);
                } else {
                    out.standalone_splat = std::make_shared<lfs::core::SplatData>(std::move(*splat_res));
                    if (auto ckpt_params = lfs::core::load_checkpoint_params(file); ckpt_params) {
                        out.params = std::move(*ckpt_params);
                        // The checkpoint is a training state, so starting training resumes it instead of training anew.
                        out.params.resume_checkpoint = file;
                        out.update_params = true;
                    }
                    out.success = true;
                    LOG_INFO("Loaded checkpoint '{}' ({} splats)",
                             lfs::core::path_to_utf8(file), out.standalone_splat->size());
                }
            } else {
                auto loader = lfs::io::Loader::create();
                auto loaded = loader->load(file);
                if (!loaded) {
                    out.success = false;
                    out.error = loaded.error().format();
                    LOG_ERROR("Load failed '{}': {}", lfs::core::path_to_utf8(file), out.error);
                } else {
                    std::visit(
                        [&](auto&& payload) {
                            using T = std::decay_t<decltype(payload)>;
                            if constexpr (std::is_same_v<T, std::shared_ptr<lfs::core::SplatData>>) {
                                out.standalone_splat = payload;
                                out.success = true;
                            } else if constexpr (std::is_same_v<T, lfs::io::LoadedScene>) {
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
            scene_ = std::make_unique<lfs::core::Scene>();
        }

        if (ready_data->is_dataset) {
            standalone_path_.clear();
            standalone_splat_.reset();
            standalone_cameras_.clear();
            initial_pc_ = std::move(ready_data->initial_pc);
            cropbox_geom_ = std::move(ready_data->cropbox_geom);
            las_prior_sidecar_ = std::move(ready_data->las_prior_sidecar);
            train_cam_count_ = ready_data->train_cam_count;
            val_cam_count_ = ready_data->val_cam_count;
            loaded_dataset_fingerprint_ = captureDatasetLoadFingerprint(ready_data->params);
            comp.has_splats = false;
            comp.has_point_cloud = (initial_pc_ != nullptr && initial_pc_->size() > 0);
            comp.config_auto_loaded = ready_data->config_auto_loaded;
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::DatasetReady;
            last_error_.clear();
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

    TrainingSession::DatasetLoadFingerprint TrainingSession::captureDatasetLoadFingerprint(
        const lfs::core::param::TrainingParameters& p) {
        const auto& ds = p.dataset;
        const auto& opt = p.optimization;
        return DatasetLoadFingerprint{
            .data_path = ds.data_path,
            .images = ds.images,
            .resize_factor = ds.resize_factor,
            .max_width = ds.max_width,
            .min_track_length = ds.min_track_length,
            .centralize_dataset = ds.centralize_dataset,
            .test_every = ds.test_every,
            .load_masks = (opt.mask_mode != lfs::core::param::MaskMode::None),
            .load_depths = (opt.use_depth_loss && opt.depth_loss_weight > 0.0f),
            .load_normals = ((opt.use_normal_loss && opt.normal_loss_weight > 0.0f) || opt.enable_eval),
            .depth_auto_generate = opt.depth_auto_generate,
            .normal_auto_generate = opt.normal_auto_generate,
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
        const bool load_masks = (opt.mask_mode != lfs::core::param::MaskMode::None);
        const bool load_depths = (opt.use_depth_loss && opt.depth_loss_weight > 0.0f);
        const bool load_normals = ((opt.use_normal_loss && opt.normal_loss_weight > 0.0f) || opt.enable_eval);
        return fp.data_path.native() != ds.data_path.native() ||
               fp.images != ds.images ||
               fp.resize_factor != ds.resize_factor ||
               fp.max_width != ds.max_width ||
               fp.min_track_length != ds.min_track_length ||
               fp.centralize_dataset != ds.centralize_dataset ||
               fp.test_every != ds.test_every ||
               fp.load_masks != load_masks ||
               fp.load_depths != load_depths ||
               fp.load_normals != load_normals ||
               fp.depth_auto_generate != opt.depth_auto_generate ||
               fp.normal_auto_generate != opt.normal_auto_generate ||
               fp.holds_out_eval_images != opt.holds_out_eval_images() ||
               fp.enable_eval != opt.enable_eval ||
               fp.eval_all != opt.eval_all;
    }

    bool TrainingSession::startTraining(std::string& error_out) {
        if (isLoading()) {
            error_out = "正在加载数据，请稍候";
            return false;
        }
        if (trainer_ && trainer_->is_paused()) {
            trainer_->request_resume();
            speed_samples_.clear();
            recent_iters_per_sec_ = 0.0;
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::Training;
            return true;
        }

        if (params_.dataset.data_path.empty()) {
            error_out = "请先打开数据集目录";
            return false;
        }

        std::string rt_err;
        if (!initializeRuntime(rt_err)) {
            error_out = rt_err;
            return false;
        }

        install_image_loader(params_.dataset.loading_params.use_cpu_memory);

        // Fresh trainer initialization requires clean dataset point cloud / scene state,
        // or a reload when load-time dataset/split/prior options changed since last load.
        const bool reload_for_params = !trainer_ && scene_ && scene_->hasTrainingData() && needsDatasetReload();
        if (trainer_ || !scene_ || !scene_->hasTrainingData() || reload_for_params) {
            if (reload_for_params) {
                LOG_INFO("Reloading dataset because load-time parameters changed");
            }
            if (!loadDataset(params_.dataset.data_path, error_out)) {
                return false;
            }
        }

        joinWorker();
        if (trainer_) {
            trainer_->shutdown();
            trainer_.reset();
        }
        standalone_splat_.reset();
        standalone_cameras_.clear();

        params_.optimization.headless = false;
        if (params_.dataset.output_path.empty()) {
            params_.dataset.output_path = lfs::core::param::default_dataset_output_path(params_.dataset.data_path);
        }

        // A checkpoint holds the model itself, but the trainer still needs a model in the scene to build its
        // strategy before it reads the checkpoint over it; the dataset's point cloud makes that stand-in.
        if (const auto res = lfs::training::initializeTrainingModel(params_, *scene_); !res) {
            error_out = res.error();
            LOG_ERROR("initializeTrainingModel failed: {}", error_out);
            return false;
        }

        trainer_ = std::make_unique<lfs::training::Trainer>(*scene_);
        // With resume_checkpoint set, initialize restores the training state from the file.
        if (const auto res = trainer_->initialize(params_); !res) {
            error_out = res.error();
            LOG_ERROR("Trainer::initialize failed: {}", error_out);
            trainer_->shutdown();
            trainer_.reset();
            return false;
        }
        configure_lpips_preparer(*trainer_, params_);

        // Refresh camera counts and cropbox in case Trainer resolved cropbox or evaluation splits.
        countSceneCameras(*scene_, train_cam_count_, val_cam_count_);
        cropbox_geom_ = lfs::training::resolve_training_cropbox_geom(*scene_);

        lfs::core::Tensor::trim_memory_pool();

        loss_iters_.clear();
        loss_values_.clear();
        loss_ema_values_.clear();
        speed_samples_.clear();
        recent_iters_per_sec_ = 0.0;
        last_recorded_iter_ = -1;
        train_elapsed_sec_ = 0.0;
        training_render_dirty_.store(true);

        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::Training;
            last_error_.clear();
        }

        train_thread_ = std::jthread([this](std::stop_token stop_tok) {
            (void)lfs::core::bind_active_cuda_device();
            auto result = trainer_->train(stop_tok);
            std::lock_guard<std::mutex> lk(state_mutex_);
            if (!result) {
                last_error_ = lfs::format_for_developer(result.error());
                state_ = SessionState::Failed;
                LOG_ERROR("Training error: {}", last_error_);
            } else if (trainer_->is_training_complete()) {
                state_ = SessionState::Completed;
                LOG_INFO("Training completed");
            } else {
                state_ = SessionState::Stopped;
                LOG_INFO("Training stopped by user");
            }
            training_render_dirty_.store(true);
        });

        LOG_INFO("Started training ({} iters, strategy={})",
                 params_.optimization.iterations, params_.optimization.strategy);
        return true;
    }

    void TrainingSession::pauseTraining() {
        if (!trainer_) {
            return;
        }
        if (trainer_->is_paused()) {
            trainer_->request_resume();
            speed_samples_.clear();
            recent_iters_per_sec_ = 0.0;
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::Training;
        } else if (trainer_->is_running()) {
            trainer_->request_pause();
            speed_samples_.clear();
            recent_iters_per_sec_ = 0.0;
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::Paused;
        }
    }

    void TrainingSession::stopTraining() {
        if (trainer_) {
            trainer_->request_stop();
        }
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
        loss_iters_.clear();
        loss_values_.clear();
        loss_ema_values_.clear();
        speed_samples_.clear();
        recent_iters_per_sec_ = 0.0;
        last_recorded_iter_ = -1;
        train_elapsed_sec_ = 0.0;

        if (!params_.dataset.data_path.empty()) {
            return loadDataset(params_.dataset.data_path, error_out);
        }
        std::lock_guard<std::mutex> lk(state_mutex_);
        state_ = standalone_splat_ ? SessionState::StandaloneReady : SessionState::Idle;
        last_error_.clear();
        return true;
    }

    void TrainingSession::pollUpdates(const double dt_seconds) {
        auto snap = lfs::core::Logger::get().log_buffer_snapshot(last_log_gen_);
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
                    lfs::core::Logger::to_string(entry.level),
                    entry.message);
                log_lines_.push_back(LogLine{entry.level, line});
                if (log_lines_.size() > kMaxLogLines) {
                    log_lines_.pop_front();
                }
            }
        }

        if (!trainer_) {
            return;
        }

        if (trainer_->is_running() && !trainer_->is_paused()) {
            train_elapsed_sec_ += dt_seconds;
            const int iter = trainer_->get_current_iteration();
            const float loss = trainer_->get_current_loss();
            if (iter > last_recorded_iter_) {
                last_recorded_iter_ = iter;
                training_render_dirty_.store(true);
                speed_samples_.emplace_back(train_elapsed_sec_, iter);
                while (speed_samples_.size() > 2 &&
                       (train_elapsed_sec_ - speed_samples_.front().first) > 5.0) {
                    speed_samples_.pop_front();
                }
                if (speed_samples_.size() >= 2) {
                    const double dt_win = speed_samples_.back().first - speed_samples_.front().first;
                    const int di_win = speed_samples_.back().second - speed_samples_.front().second;
                    if (dt_win >= 0.4 && di_win >= 2) {
                        recent_iters_per_sec_ = static_cast<double>(di_win) / dt_win;
                    }
                }
                if (iter > 0 && std::isfinite(loss)) {
                    loss_iters_.push_back(static_cast<float>(iter));
                    loss_values_.push_back(loss);
                    const float ema = loss_ema_values_.empty()
                                          ? loss
                                          : (0.92f * loss_ema_values_.back() + 0.08f * loss);
                    loss_ema_values_.push_back(ema);
                }
            }
        } else {
            std::lock_guard<std::mutex> lk(state_mutex_);
            if (state_ == SessionState::Training && trainer_->is_paused()) {
                state_ = SessionState::Paused;
            } else if (state_ == SessionState::Paused && trainer_->is_running() && !trainer_->is_paused()) {
                state_ = SessionState::Training;
            }
        }
    }

    bool TrainingSession::hasRenderableContent() const noexcept {
        return hasSplats() || hasPointCloud();
    }

    bool TrainingSession::hasSplats() const noexcept {
        if (trainer_) {
            return true;
        }
        return standalone_splat_ != nullptr && standalone_splat_->size() > 0;
    }

    bool TrainingSession::isTraining() const noexcept {
        std::lock_guard<std::mutex> lk(state_mutex_);
        return state_ == SessionState::Training;
    }

    TrainingStats TrainingSession::stats() const {
        TrainingStats st{};
        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            st.state = state_;
            st.last_error = last_error_;
        }
        st.elapsed_seconds = train_elapsed_sec_;
        st.recent_iters_per_sec = recent_iters_per_sec_;
        if (trainer_) {
            st.iteration = trainer_->get_current_iteration();
            st.total_iterations = trainer_->get_total_iterations();
            st.loss = trainer_->get_current_loss();
            st.has_skybox = (trainer_->getSkybox() != nullptr);
            st.has_ppisp = trainer_->hasPPISP();
            st.has_calib_correction =
                (trainer_->getCalibrationCorrection() != nullptr && params_.optimization.calibration_correction);
            if (const auto& ev = trainer_->latest_evaluation(); ev.has_value()) {
                st.last_eval = EvalSummary{ev->psnr, ev->ssim, ev->lpips};
            }
            std::shared_lock<std::shared_mutex> mlock(trainer_->getModelAccessMutex());
            st.splat_count = trainer_->get_strategy().get_model().size();
        } else if (standalone_splat_) {
            st.splat_count = standalone_splat_->size();
        } else if (initial_pc_) {
            st.splat_count = initial_pc_->size();
        }
        return st;
    }

    ModelSummary TrainingSession::modelSummary() const {
        ModelSummary ms;
        ms.source_name = sourceTitle();
        if (trainer_) {
            std::shared_lock<std::shared_mutex> mlock(trainer_->getModelAccessMutex());
            const auto& mdl = trainer_->get_strategy().get_model();
            ms.splat_count = mdl.size();
            ms.sh_degree = mdl.get_max_sh_degree();
            ms.active_sh_degree = mdl.get_active_sh_degree();
            ms.sb_lobes = mdl.has_spherical_beta() ? mdl.get_sb_lobes() : 0;
            if (params_.optimization.bg_mode == lfs::core::param::BackgroundMode::Skybox) {
                const auto sky = trainer_->skybox_snapshot();
                ms.has_skybox = sky && lfs::core::skybox_snapshot_is_non_black(*sky);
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

    std::shared_ptr<lfs::core::Camera> TrainingSession::getCoreCameraByUid(const int uid) {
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

    std::optional<lfs::core::SplatData> TrainingSession::captureExportSnapshot(
        std::string& error_out,
        std::shared_ptr<const lfs::core::SkyboxSHSnapshot>* skybox_out) const {
        std::optional<lfs::core::SplatData> snapshot;
        if (skybox_out)
            skybox_out->reset();
        if (trainer_) {
            // Preserve lock order: render_mutex_ before model_access_mutex_.
            std::shared_lock<std::shared_mutex> rlock(trainer_->getRenderMutex());
            std::shared_lock<std::shared_mutex> mlock(trainer_->getModelAccessMutex());
            cudaStreamSynchronize(trainer_->trainingStream());
            const auto st = lfs::training::with_final_export_model(
                *trainer_, params_, [&](const lfs::core::SplatData& mdl) -> lfs::Status {
                    snapshot = mdl.clone();
                    return {};
                },
                /*apply_sb_strip=*/false);
            if (!st) {
                error_out = lfs::format_for_developer(st.error());
                return std::nullopt;
            }
            if (skybox_out && params_.optimization.bg_mode == lfs::core::param::BackgroundMode::Skybox) {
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

    bool TrainingSession::startExport(const ExportRequest& request, std::string& error_out) {
        using lfs::core::param::OutputFormat;
        if (request.format != OutputFormat::PLY && request.format != OutputFormat::SOG) {
            error_out = "仅支持导出 PLY 或 SOG 格式";
            return false;
        }
        if (isLoading()) {
            error_out = "正在加载数据，请稍候";
            return false;
        }
        if (isTraining()) {
            error_out = "训练进行中无法导出，请先暂停或停止训练";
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

        std::shared_ptr<const lfs::core::SkyboxSHSnapshot> skybox_snap;
        auto snapshot = captureExportSnapshot(error_out, &skybox_snap);
        if (!snapshot) {
            return false;
        }

        const bool is_sog = (request.format == OutputFormat::SOG);
        {
            std::lock_guard<std::mutex> lk(export_mutex_);
            export_status_ = ExportStatus{true, 0.0f, is_sog ? "正在编码 SOG..." : "正在导出 PLY...", "", false};
        }

        auto shared_snap = std::make_shared<lfs::core::SplatData>(std::move(*snapshot));
        const ExportRequest req_copy = request;
        export_thread_ = std::jthread([this, req_copy, is_sog, shared_snap, skybox_snap](std::stop_token stop_tok) {
            (void)lfs::core::bind_active_cuda_device();

            struct ExportStreamScope {
                cudaStream_t stream = nullptr;
                ExportStreamScope() {
                    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
                        stream = nullptr;
                    }
                }
                ~ExportStreamScope() {
                    if (stream) {
                        if (auto* pool = lfs::core::try_live_cuda_memory_pool()) {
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

            std::optional<lfs::core::CUDAStreamGuard> stream_guard;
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
            lfs::core::SplatExportOptions effective_opts = req_copy.options;
            if (is_sog && effective_opts.include_sb) {
                if (shared_snap->has_spherical_beta()) {
                    LOG_INFO("SOG export ignores Spherical Beta lobes (SOG v2 format only stores SH)");
                }
                effective_opts.include_sb = false;
            }

            const auto prepared = lfs::core::prepare_splat_for_export(*shared_snap, skybox_snap.get(), effective_opts);

            lfs::io::Result<void> res;
            if (is_sog) {
                lfs::io::SogSaveOptions opts;
                opts.output_path = req_copy.path;
                opts.kmeans_iterations = std::max(1, req_copy.sog_iterations);
                opts.use_gpu = true;
                opts.progress_callback = [update_progress](const float p, const std::string& stage) -> bool {
                    return update_progress(0.05f + 0.95f * p, stage);
                };
                res = lfs::io::save_sog(prepared.splat, opts);
            } else {
                lfs::io::PlySaveOptions opts;
                opts.output_path = req_copy.path;
                opts.binary = true;
                opts.progress_callback = [update_progress](const float p, const std::string& stage) -> bool {
                    return update_progress(0.05f + 0.95f * p, stage);
                };
                res = lfs::io::save_ply(prepared.splat, opts);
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
                    lfs::core::path_to_utf8(req_copy.path),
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
                .format = lfs::core::param::OutputFormat::PLY,
                .path = path,
                .options = {
                    .sh_degree = params_.optimization.export_sh_degree,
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
                .format = lfs::core::param::OutputFormat::SOG,
                .path = path,
                .options = {
                    .sh_degree = params_.optimization.export_sh_degree,
                    .include_sb = false,
                    .include_background = params_.optimization.export_background,
                },
                .sog_iterations = params_.sog_iterations,
            },
            error_out);
    }

    bool TrainingSession::saveCheckpoint(const std::filesystem::path& path, std::string& error_out) {
        if (isLoading()) {
            error_out = "正在加载数据，请稍候";
            return false;
        }
        if (path.empty()) {
            error_out = "Checkpoint 路径为空";
            return false;
        }
        if (!trainer_) {
            error_out = "需要先初始化或运行训练，才能保存训练 Checkpoint (.resume)";
            return false;
        }

        // Preserve lock order: render_mutex_ before model_access_mutex_.
        std::shared_lock<std::shared_mutex> rlock(trainer_->getRenderMutex());
        std::shared_lock<std::shared_mutex> mlock(trainer_->getModelAccessMutex());
        cudaStreamSynchronize(trainer_->trainingStream());

        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            error_out = "无法打开目标文件: " + lfs::core::path_to_utf8(path);
            return false;
        }

        const auto res = lfs::training::serialize_checkpoint(
            ofs,
            trainer_->get_current_iteration(),
            trainer_->get_strategy(),
            params_,
            trainer_->getBilateralGrid(),
            trainer_->getPPISP(),
            trainer_->getPPISPControllerPool(),
            nullptr,
            nullptr,
            trainer_->getCalibrationCorrection(),
            trainer_->getSkybox(),
            trainer_->getCameraLightGrid(),
            trainer_->getCameraVeilingGlare());
        if (!res) {
            error_out = lfs::format_for_developer(res.error());
            return false;
        }
        LOG_INFO("Saved checkpoint '{}' (iter={})",
                 lfs::core::path_to_utf8(path), trainer_->get_current_iteration());
        return true;
    }

    std::string TrainingSession::sourceTitle() const {
        if (!params_.dataset.data_path.empty()) {
            const auto name = params_.dataset.data_path.filename();
            if (!name.empty()) {
                return lfs::core::path_to_utf8(name);
            }
            return lfs::core::path_to_utf8(params_.dataset.data_path);
        }
        if (!standalone_path_.empty()) {
            return lfs::core::path_to_utf8(standalone_path_.filename());
        }
        return "未加载场景";
    }

} // namespace lfs::app
