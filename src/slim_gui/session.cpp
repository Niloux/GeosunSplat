/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "session.hpp"

#include "control/command_api.hpp"
#include "core/checkpoint_format.hpp"
#include "core/error.hpp"
#include "core/event_bridge/command_center_bridge.hpp"
#include "core/image_io.hpp"
#include "core/image_loader.hpp"
#include "core/path_utils.hpp"
#include "core/tensor.hpp"
#include "io/cache_image_loader.hpp"
#include "io/exporter.hpp"
#include "io/loader.hpp"
#include "training/checkpoint.hpp"
#include "training/strategies/istrategy.hpp"
#include "training/training_setup.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>

namespace lfs::slim {

    namespace {
        void installImageLoader(const bool use_cpu_memory) {
            lfs::io::CacheLoader::getInstance(use_cpu_memory);
            lfs::core::set_image_loader([](const lfs::core::ImageLoadParams& p) {
                return lfs::io::CacheLoader::getInstance().load_cached_image(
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

        std::string toLowerAscii(std::string s) {
            std::transform(s.begin(), s.end(), s.begin(), [](const unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            return s;
        }
    } // namespace

    SlimSession::SlimSession()
        : scene_(std::make_unique<lfs::core::Scene>()) {
        params_.optimization = lfs::core::param::OptimizationParameters::mrnf_defaults();
        params_.optimization.gut = true;
        params_.optimization.pose_opt = false;
    }

    SlimSession::~SlimSession() {
        shutdown();
    }

    bool SlimSession::initializeRuntime(std::string& error_out) {
        if (runtime_ready_)
            return true;
        try {
            installImageLoader(params_.dataset.loading_params.use_cpu_memory);
            lfs::event::CommandCenterBridge::instance().set(&lfs::training::CommandCenter::instance());
            runtime_ready_ = true;
            return true;
        } catch (const std::exception& ex) {
            error_out = ex.what();
            return false;
        }
    }

    void SlimSession::joinWorker() {
        if (trainer_) {
            trainer_->request_stop();
        }
        if (train_thread_.joinable()) {
            train_thread_.request_stop();
            train_thread_.join();
        }
    }

    void SlimSession::joinLoadWorker() {
        if (load_thread_.joinable()) {
            load_thread_.request_stop();
            load_thread_.join();
        }
    }

    void SlimSession::clearLoadedSceneOnUiThread() {
        joinWorker();
        if (trainer_) {
            trainer_->shutdown();
            trainer_.reset();
        }
        standalone_splat_.reset();
        standalone_path_.clear();
        initial_pc_.reset();
        cropbox_geom_.reset();
        cameras_.clear();
        train_cam_count_ = 0;
        val_cam_count_ = 0;
        loss_iters_.clear();
        loss_values_.clear();
        loss_ema_values_.clear();
        last_recorded_iter_ = -1;
        train_elapsed_sec_ = 0.0;
        if (!scene_)
            scene_ = std::make_unique<lfs::core::Scene>();
        else
            scene_->clear();
    }

    void SlimSession::shutdown() {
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
        cameras_.clear();
        if (scene_)
            scene_->clear();
    }

    void SlimSession::syncRenderSettingsFromParams(RenderSettings& settings) const {
        settings.use_gut = true;
        settings.show_skybox = (params_.optimization.bg_mode == lfs::core::param::BackgroundMode::Skybox);
        settings.enable_sb = (params_.optimization.sb_lobes > 0);
        settings.apply_ppisp = params_.optimization.ppisp_active();
        settings.mip_filter = params_.optimization.mip_filter;
    }

    bool SlimSession::loadConfigJson(const std::filesystem::path& path, std::string& error_out) {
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

        params_ = std::move(*loaded);
        params_.optimization.gut = true;
        params_.optimization.pose_opt = false;
        if (params_.dataset.data_path.empty() && !preserved_data.empty())
            params_.dataset.data_path = preserved_data;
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

    bool SlimSession::saveConfigJson(const std::filesystem::path& path, std::string& error_out) const {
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

    void SlimSession::extractCameras(
        lfs::core::Scene& scene,
        std::vector<CameraEntry>& out_cams,
        int& out_train_count,
        int& out_val_count) {
        out_cams.clear();
        out_train_count = 0;
        out_val_count = 0;

        auto all_cams = scene.getAllCameras();
        out_cams.reserve(all_cams.size());
        for (size_t i = 0; i < all_cams.size(); ++i) {
            const auto& c = all_cams[i];
            if (!c)
                continue;
            const bool is_val = (c->split() == lfs::core::CameraSplit::Eval);
            if (is_val)
                ++out_val_count;
            else
                ++out_train_count;
            out_cams.push_back(NavCamera::fromCoreCamera(*c, static_cast<int>(out_cams.size()), is_val));
        }
    }

    void SlimSession::extractCamerasFromScene() {
        if (!scene_)
            return;
        extractCameras(*scene_, cameras_, train_cam_count_, val_cam_count_);
    }

    void SlimSession::frameSplatModel(const lfs::core::SplatData& splat, NavCamera& nav) const {
        if (splat.size() <= 0 || !splat.means().is_valid())
            return;
        auto cpu_means = splat.means().to(lfs::core::Device::CPU).contiguous();
        const float* pts = cpu_means.ptr<float>();
        const int64_t n = splat.size();
        const int64_t step = std::max<int64_t>(1, n / 4096);

        std::vector<float> xs;
        std::vector<float> ys;
        std::vector<float> zs;
        const size_t est = static_cast<size_t>((n + step - 1) / step);
        xs.reserve(est);
        ys.reserve(est);
        zs.reserve(est);

        glm::vec3 raw_min(1e30f);
        glm::vec3 raw_max(-1e30f);
        for (int64_t i = 0; i < n; i += step) {
            const float x = pts[i * 3 + 0];
            const float y = pts[i * 3 + 1];
            const float z = pts[i * 3 + 2];
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                continue;
            xs.push_back(x);
            ys.push_back(y);
            zs.push_back(z);
            const glm::vec3 p(x, y, z);
            raw_min = glm::min(raw_min, p);
            raw_max = glm::max(raw_max, p);
        }
        if (xs.empty())
            return;

        glm::vec3 min_pt = raw_min;
        glm::vec3 max_pt = raw_max;
        if (xs.size() >= 20) {
            const size_t lo_idx = xs.size() / 20;
            const size_t hi_idx = xs.size() - 1 - lo_idx;
            auto pct = [&](std::vector<float>& v, const size_t k) {
                std::nth_element(v.begin(), v.begin() + k, v.end());
                return v[k];
            };
            const glm::vec3 p_min(pct(xs, lo_idx), pct(ys, lo_idx), pct(zs, lo_idx));
            const glm::vec3 p_max(pct(xs, hi_idx), pct(ys, hi_idx), pct(zs, hi_idx));
            if (glm::length(p_max - p_min) >= 1e-3f) {
                min_pt = p_min;
                max_pt = p_max;
            }
        }
        nav.frameBounds(min_pt, max_pt);
    }

    bool SlimSession::loadDataset(
        const std::filesystem::path& dir,
        NavCamera& nav,
        RenderSettings& settings,
        std::string& error_out) {
        if (dir.empty()) {
            error_out = "数据集目录为空";
            return false;
        }
        std::string rt_err;
        if (!initializeRuntime(rt_err)) {
            error_out = rt_err;
            return false;
        }

        joinLoadWorker();
        clearLoadedSceneOnUiThread();

        params_.dataset.data_path = dir;
        if (params_.dataset.output_path.empty() || !params_.dataset.output_path_explicit) {
            params_.dataset.output_path = lfs::core::param::default_dataset_output_path(dir);
        }

        installImageLoader(params_.dataset.loading_params.use_cpu_memory);

        LOG_INFO("Loading dataset: {}", lfs::core::path_to_utf8(dir));
        if (const auto res = lfs::training::loadTrainingDataIntoScene(params_, *scene_); !res) {
            error_out = res.error();
            LOG_ERROR("Failed to load dataset '{}': {}", lfs::core::path_to_utf8(dir), error_out);
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::Failed;
            last_error_ = error_out;
            return false;
        }

        extractCamerasFromScene();
        initial_pc_ = scene_->getInitialPointCloud();
        cropbox_geom_ = lfs::training::resolve_training_cropbox_geom(*scene_);
        syncRenderSettingsFromParams(settings);

        nav.setWorldUpFromCameras(cameras_);
        if (initial_pc_ && initial_pc_->size() > 0) {
            nav.framePointCloud(*initial_pc_);
            settings.display_mode = DisplayMode::PointCloud;
        } else {
            nav.frameCameras(cameras_);
        }
        nav.markDirty();

        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::DatasetReady;
            last_error_.clear();
        }
        LOG_INFO("Dataset ready: {} train + {} eval cameras, {} initial points",
                 train_cam_count_, val_cam_count_, initial_pc_ ? initial_pc_->size() : 0);
        return true;
    }

    bool SlimSession::loadStandaloneFile(
        const std::filesystem::path& file,
        NavCamera& nav,
        RenderSettings& settings,
        std::string& error_out) {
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
        clearLoadedSceneOnUiThread();

        const auto ext = toLowerAscii(lfs::core::path_to_utf8(file.extension()));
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
                syncRenderSettingsFromParams(settings);
            }
            standalone_path_ = file;
            settings.display_mode = DisplayMode::RGB;
            nav.resetWorldUp();
            frameSplatModel(*standalone_splat_, nav);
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
                    settings.display_mode = DisplayMode::RGB;
                    nav.resetWorldUp();
                    if (standalone_splat_)
                        frameSplatModel(*standalone_splat_, nav);
                } else if constexpr (std::is_same_v<T, lfs::io::LoadedScene>) {
                    initial_pc_ = payload.point_cloud;
                    cameras_.reserve(payload.cameras.size());
                    for (size_t i = 0; i < payload.cameras.size(); ++i) {
                        if (payload.cameras[i]) {
                            cameras_.push_back(NavCamera::fromCoreCamera(
                                *payload.cameras[i], static_cast<int>(cameras_.size()), false));
                        }
                    }
                    train_cam_count_ = static_cast<int>(cameras_.size());
                    val_cam_count_ = 0;
                    settings.display_mode = DisplayMode::PointCloud;
                    nav.setWorldUpFromCameras(cameras_);
                    if (initial_pc_ && initial_pc_->size() > 0)
                        nav.framePointCloud(*initial_pc_);
                    else
                        nav.frameCameras(cameras_);
                } else {
                    error_out = "精简查看器暂不支持 Mesh 文件显示";
                }
            },
            loaded->data);

        if (!error_out.empty())
            return false;

        nav.markDirty();
        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::StandaloneReady;
            last_error_.clear();
        }
        return true;
    }

    bool SlimSession::startLoadDatasetAsync(const std::filesystem::path& dir, std::string& error_out) {
        if (dir.empty()) {
            error_out = "数据集目录为空";
            return false;
        }
        std::string rt_err;
        if (!initializeRuntime(rt_err)) {
            error_out = rt_err;
            return false;
        }

        joinLoadWorker();
        clearLoadedSceneOnUiThread();

        params_.dataset.data_path = dir;
        if (params_.dataset.output_path.empty() || !params_.dataset.output_path_explicit) {
            params_.dataset.output_path = lfs::core::param::default_dataset_output_path(dir);
        }
        installImageLoader(params_.dataset.loading_params.use_cpu_memory);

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

        load_thread_ = std::jthread([this, dir, local_params](std::stop_token) {
            cudaSetDevice(0);
            PendingLoadData out;
            out.ready = true;
            out.is_dataset = true;
            out.source_path = dir;
            out.params = local_params;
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
                extractCameras(*out.scene, out.cameras, out.train_cam_count, out.val_cam_count);
                out.initial_pc = out.scene->getInitialPointCloud();
                out.cropbox_geom = lfs::training::resolve_training_cropbox_geom(*out.scene);
                out.initial_display_mode = (out.initial_pc && out.initial_pc->size() > 0)
                                               ? DisplayMode::PointCloud
                                               : DisplayMode::RGB;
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

    bool SlimSession::startLoadStandaloneFileAsync(const std::filesystem::path& file, std::string& error_out) {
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
        clearLoadedSceneOnUiThread();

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
            cudaSetDevice(0);
            PendingLoadData out;
            out.ready = true;
            out.is_dataset = false;
            out.source_path = file;
            out.params = local_params;
            out.scene = std::make_unique<lfs::core::Scene>();

            const auto ext = toLowerAscii(lfs::core::path_to_utf8(file.extension()));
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
                        out.update_params = true;
                    }
                    out.initial_display_mode = DisplayMode::RGB;
                    out.success = true;
                    LOG_INFO("Loaded checkpoint '{}' ({} splats)", lfs::core::path_to_utf8(file), out.standalone_splat->size());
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
                                out.initial_display_mode = DisplayMode::RGB;
                                out.success = true;
                            } else if constexpr (std::is_same_v<T, lfs::io::LoadedScene>) {
                                out.initial_pc = payload.point_cloud;
                                out.cameras.reserve(payload.cameras.size());
                                for (size_t i = 0; i < payload.cameras.size(); ++i) {
                                    if (payload.cameras[i]) {
                                        out.cameras.push_back(NavCamera::fromCoreCamera(
                                            *payload.cameras[i], static_cast<int>(out.cameras.size()), false));
                                    }
                                }
                                out.train_cam_count = static_cast<int>(out.cameras.size());
                                out.val_cam_count = 0;
                                out.initial_display_mode = DisplayMode::PointCloud;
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

    LoadCompletion SlimSession::consumeCompletedLoad(NavCamera& nav, RenderSettings& settings) {
        LoadCompletion comp;
        std::optional<PendingLoadData> ready_data;
        {
            std::lock_guard<std::mutex> lk(load_mutex_);
            if (!pending_load_.has_value() || !pending_load_->ready)
                return comp;
            ready_data = std::move(pending_load_);
            pending_load_.reset();
        }

        if (load_thread_.joinable())
            load_thread_.join();

        comp.completed = true;
        comp.is_dataset = ready_data->is_dataset;
        comp.path = ready_data->source_path;
        comp.success = ready_data->success;
        comp.error = ready_data->error;

        if (!ready_data->success) {
            if (ready_data->is_dataset)
                params_.dataset.data_path.clear();
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::Failed;
            last_error_ = ready_data->error;
            return comp;
        }

        scene_ = std::move(ready_data->scene);
        if (!scene_)
            scene_ = std::make_unique<lfs::core::Scene>();

        if (ready_data->is_dataset) {
            standalone_path_.clear();
            standalone_splat_.reset();
            initial_pc_ = std::move(ready_data->initial_pc);
            cropbox_geom_ = std::move(ready_data->cropbox_geom);
            cameras_ = std::move(ready_data->cameras);
            train_cam_count_ = ready_data->train_cam_count;
            val_cam_count_ = ready_data->val_cam_count;
            syncRenderSettingsFromParams(settings);
            nav.setWorldUpFromCameras(cameras_);
            if (initial_pc_ && initial_pc_->size() > 0) {
                nav.framePointCloud(*initial_pc_);
                settings.display_mode = DisplayMode::PointCloud;
            } else {
                nav.frameCameras(cameras_);
                settings.display_mode = ready_data->initial_display_mode;
            }
            nav.markDirty();
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::DatasetReady;
            last_error_.clear();
        } else {
            params_.dataset.data_path.clear();
            standalone_path_ = ready_data->source_path;
            standalone_splat_ = std::move(ready_data->standalone_splat);
            initial_pc_ = std::move(ready_data->initial_pc);
            cameras_ = std::move(ready_data->cameras);
            train_cam_count_ = ready_data->train_cam_count;
            val_cam_count_ = ready_data->val_cam_count;
            if (ready_data->update_params) {
                params_ = std::move(ready_data->params);
                syncRenderSettingsFromParams(settings);
            }
            settings.display_mode = ready_data->initial_display_mode;
            if (cameras_.empty())
                nav.resetWorldUp();
            else
                nav.setWorldUpFromCameras(cameras_);
            if (standalone_splat_ && standalone_splat_->size() > 0) {
                frameSplatModel(*standalone_splat_, nav);
            } else if (initial_pc_ && initial_pc_->size() > 0) {
                nav.framePointCloud(*initial_pc_);
            } else {
                nav.frameCameras(cameras_);
            }
            nav.markDirty();
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::StandaloneReady;
            last_error_.clear();
        }
        return comp;
    }

    LoadingStatus SlimSession::loadingStatus() const {
        std::lock_guard<std::mutex> lk(load_mutex_);
        return loading_status_;
    }

    bool SlimSession::isLoading() const {
        std::lock_guard<std::mutex> lk(load_mutex_);
        return loading_status_.active;
    }

    bool SlimSession::startTraining(RenderSettings& settings, std::string& error_out) {
        if (isLoading()) {
            error_out = "正在加载数据，请稍候";
            return false;
        }
        if (trainer_ && trainer_->is_paused()) {
            trainer_->request_resume();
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

        // Fresh trainer initialization requires clean dataset point cloud / scene state.
        if (trainer_ || !scene_ || !scene_->hasTrainingData()) {
            NavCamera dummy_nav;
            if (!loadDataset(params_.dataset.data_path, dummy_nav, settings, error_out))
                return false;
        }

        joinWorker();
        if (trainer_) {
            trainer_->shutdown();
            trainer_.reset();
        }
        standalone_splat_.reset();

        params_.optimization.headless = false;
        if (params_.dataset.output_path.empty()) {
            params_.dataset.output_path = lfs::core::param::default_dataset_output_path(params_.dataset.data_path);
        }

        if (const auto res = lfs::training::initializeTrainingModel(params_, *scene_); !res) {
            error_out = res.error();
            LOG_ERROR("initializeTrainingModel failed: {}", error_out);
            return false;
        }

        trainer_ = std::make_unique<lfs::training::Trainer>(*scene_);
        if (const auto res = trainer_->initialize(params_); !res) {
            error_out = res.error();
            LOG_ERROR("Trainer::initialize failed: {}", error_out);
            trainer_.reset();
            return false;
        }

        // Refresh cameras/cropbox in case Trainer resolved cropbox or evaluation splits.
        extractCamerasFromScene();
        cropbox_geom_ = lfs::training::resolve_training_cropbox_geom(*scene_);
        syncRenderSettingsFromParams(settings);
        if (settings.display_mode == DisplayMode::PointCloud)
            settings.display_mode = DisplayMode::RGB;

        lfs::core::Tensor::trim_memory_pool();

        loss_iters_.clear();
        loss_values_.clear();
        loss_ema_values_.clear();
        last_recorded_iter_ = -1;
        train_elapsed_sec_ = 0.0;
        training_render_dirty_.store(true);

        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::Training;
            last_error_.clear();
        }

        train_thread_ = std::jthread([this](std::stop_token stop_tok) {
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

    void SlimSession::pauseTraining() {
        if (!trainer_)
            return;
        if (trainer_->is_paused()) {
            trainer_->request_resume();
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::Training;
        } else if (trainer_->is_running()) {
            trainer_->request_pause();
            std::lock_guard<std::mutex> lk(state_mutex_);
            state_ = SessionState::Paused;
        }
    }

    void SlimSession::stopTraining() {
        if (trainer_) {
            trainer_->request_stop();
        }
        joinWorker();
    }

    bool SlimSession::resetTraining(NavCamera& nav, RenderSettings& settings, std::string& error_out) {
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
        last_recorded_iter_ = -1;
        train_elapsed_sec_ = 0.0;

        if (!params_.dataset.data_path.empty()) {
            return loadDataset(params_.dataset.data_path, nav, settings, error_out);
        }
        std::lock_guard<std::mutex> lk(state_mutex_);
        state_ = standalone_splat_ ? SessionState::StandaloneReady : SessionState::Idle;
        last_error_.clear();
        return true;
    }

    void SlimSession::pollUpdates(const double dt_seconds) {
        // Drain incremental logger buffer
        auto snap = lfs::core::Logger::get().log_buffer_snapshot(last_log_gen_);
        if (snap.generation != last_log_gen_) {
            last_log_gen_ = snap.generation;
            for (const auto& entry : snap.entries) {
                log_lines_.push_back(LogLine{entry.level, entry.message});
                if (log_lines_.size() > kMaxLogLines)
                    log_lines_.pop_front();
            }
        }

        if (!trainer_)
            return;

        if (trainer_->is_running() && !trainer_->is_paused()) {
            train_elapsed_sec_ += dt_seconds;
            const int iter = trainer_->get_current_iteration();
            const float loss = trainer_->get_current_loss();
            if (iter > last_recorded_iter_) {
                last_recorded_iter_ = iter;
                training_render_dirty_.store(true);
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
            if (state_ == SessionState::Training && trainer_->is_paused())
                state_ = SessionState::Paused;
            else if (state_ == SessionState::Paused && trainer_->is_running() && !trainer_->is_paused())
                state_ = SessionState::Training;
        }
    }

    bool SlimSession::hasRenderableContent() const noexcept {
        return hasSplats() || hasPointCloud();
    }

    bool SlimSession::hasSplats() const noexcept {
        if (trainer_) {
            return true;
        }
        return standalone_splat_ != nullptr && standalone_splat_->size() > 0;
    }

    bool SlimSession::renderViewport(
        CudaViewportRenderer& renderer,
        ID3D11Device* d3d_device,
        CudaD3D11Texture& target,
        const NavCamera& nav,
        const int width,
        const int height,
        const RenderSettings& settings,
        std::string& error_out) {
        const CameraEntry* locked_cam = nullptr;
        const int cam_idx = nav.lockedCameraIndex();
        if (cam_idx >= 0 && cam_idx < static_cast<int>(cameras_.size())) {
            locked_cam = &cameras_[cam_idx];
        }

        if (settings.display_mode == DisplayMode::PointCloud) {
            if (initial_pc_ && initial_pc_->size() > 0) {
                return renderer.renderPointCloud(
                    d3d_device, target, *initial_pc_, nav, width, height, settings, error_out);
            }
        }

        if (trainer_) {
            const bool ok = renderer.renderTrainer(
                d3d_device, target, *trainer_, nav, locked_cam, width, height, settings, error_out);
            if (!ok && initial_pc_ && initial_pc_->size() > 0) {
                return renderer.renderPointCloud(
                    d3d_device, target, *initial_pc_, nav, width, height, settings, error_out);
            }
            return ok;
        }

        if (standalone_splat_ && standalone_splat_->size() > 0) {
            return renderer.renderStandaloneSplat(
                d3d_device, target, *standalone_splat_, nav, locked_cam, width, height, settings, error_out);
        }

        if (initial_pc_ && initial_pc_->size() > 0) {
            return renderer.renderPointCloud(
                d3d_device, target, *initial_pc_, nav, width, height, settings, error_out);
        }
        return false;
    }

    TrainingStats SlimSession::stats() const {
        TrainingStats st{};
        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            st.state = state_;
            st.last_error = last_error_;
        }
        st.elapsed_seconds = train_elapsed_sec_;
        if (trainer_) {
            st.iteration = trainer_->get_current_iteration();
            st.total_iterations = trainer_->get_total_iterations();
            st.loss = trainer_->get_current_loss();
            st.has_skybox = (trainer_->getSkybox() != nullptr);
            st.has_ppisp = trainer_->hasPPISP();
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

    ModelSummary SlimSession::modelSummary() const {
        ModelSummary ms;
        ms.source_name = sourceTitle();
        if (trainer_) {
            std::shared_lock<std::shared_mutex> mlock(trainer_->getModelAccessMutex());
            const auto& mdl = trainer_->get_strategy().get_model();
            ms.splat_count = mdl.size();
            ms.sh_degree = mdl.get_max_sh_degree();
            ms.has_skybox = (trainer_->getSkybox() != nullptr);
            ms.has_ppisp = trainer_->hasPPISP();
        } else if (standalone_splat_) {
            ms.splat_count = standalone_splat_->size();
            ms.sh_degree = standalone_splat_->get_max_sh_degree();
        } else if (initial_pc_) {
            ms.splat_count = initial_pc_->size();
            ms.is_point_cloud = true;
        }
        return ms;
    }

    void SlimSession::clearError() {
        std::lock_guard<std::mutex> lk(state_mutex_);
        last_error_.clear();
    }

    std::shared_ptr<lfs::core::Camera> SlimSession::getCoreCameraByUid(const int uid) {
        return scene_ ? scene_->getCameraByUid(uid) : nullptr;
    }

    ExportStatus SlimSession::exportStatus() const {
        std::lock_guard<std::mutex> lk(export_mutex_);
        return export_status_;
    }

    bool SlimSession::startExportPly(const std::filesystem::path& path, std::string& error_out) {
        if (isLoading()) {
            error_out = "正在加载数据，请稍候";
            return false;
        }
        if (path.empty()) {
            error_out = "导出 PLY 路径为空";
            return false;
        }
        if (exportStatus().active) {
            error_out = "当前已有导出任务正在执行";
            return false;
        }
        if (export_thread_.joinable())
            export_thread_.join();

        std::optional<lfs::core::SplatData> snapshot;
        if (trainer_) {
            std::shared_lock<std::shared_mutex> rlock(trainer_->getRenderMutex());
            std::shared_lock<std::shared_mutex> mlock(trainer_->getModelAccessMutex());
            cudaStreamSynchronize(trainer_->trainingStream());
            const auto st = lfs::training::with_final_export_model(
                *trainer_, params_, [&](const lfs::core::SplatData& mdl) -> lfs::Status {
                    snapshot = mdl.clone();
                    return {};
                });
            if (!st) {
                error_out = lfs::format_for_developer(st.error());
                return false;
            }
        } else if (standalone_splat_ && standalone_splat_->size() > 0) {
            snapshot = standalone_splat_->clone();
        } else {
            error_out = "当前没有可导出的高斯模型";
            return false;
        }

        {
            std::lock_guard<std::mutex> lk(export_mutex_);
            export_status_ = ExportStatus{true, 0.0f, "正在导出 PLY...", "", false};
        }

        auto shared_snap = std::make_shared<lfs::core::SplatData>(std::move(*snapshot));
        export_thread_ = std::jthread([this, path, shared_snap](std::stop_token stop_tok) {
            lfs::io::PlySaveOptions opts;
            opts.output_path = path;
            opts.binary = true;
            opts.progress_callback = [this, stop_tok](const float p, const std::string& stage) -> bool {
                std::lock_guard<std::mutex> lk(export_mutex_);
                export_status_.progress = p;
                if (!stage.empty())
                    export_status_.label = stage;
                return !stop_tok.stop_requested();
            };

            const auto res = lfs::io::save_ply(*shared_snap, opts);
            std::lock_guard<std::mutex> lk(export_mutex_);
            export_status_.active = false;
            export_status_.progress = res ? 1.0f : 0.0f;
            if (res) {
                export_status_.last_error = false;
                export_status_.last_message = "已导出 PLY: " + lfs::core::path_to_utf8(path);
                LOG_INFO("{}", export_status_.last_message);
            } else {
                export_status_.last_error = true;
                export_status_.last_message = res.error().format();
                LOG_ERROR("Export PLY failed: {}", export_status_.last_message);
            }
        });
        return true;
    }

    bool SlimSession::startExportSog(const std::filesystem::path& path, std::string& error_out) {
        if (isLoading()) {
            error_out = "正在加载数据，请稍候";
            return false;
        }
        if (path.empty()) {
            error_out = "导出 SOG 路径为空";
            return false;
        }
        if (exportStatus().active) {
            error_out = "当前已有导出任务正在执行";
            return false;
        }
        if (export_thread_.joinable())
            export_thread_.join();

        std::optional<lfs::core::SplatData> snapshot;
        if (trainer_) {
            std::shared_lock<std::shared_mutex> rlock(trainer_->getRenderMutex());
            std::shared_lock<std::shared_mutex> mlock(trainer_->getModelAccessMutex());
            cudaStreamSynchronize(trainer_->trainingStream());
            const auto st = lfs::training::with_final_export_model(
                *trainer_, params_, [&](const lfs::core::SplatData& mdl) -> lfs::Status {
                    snapshot = mdl.clone();
                    return {};
                });
            if (!st) {
                error_out = lfs::format_for_developer(st.error());
                return false;
            }
        } else if (standalone_splat_ && standalone_splat_->size() > 0) {
            snapshot = standalone_splat_->clone();
        } else {
            error_out = "当前没有可导出的高斯模型";
            return false;
        }

        {
            std::lock_guard<std::mutex> lk(export_mutex_);
            export_status_ = ExportStatus{true, 0.0f, "正在编码 SOG...", "", false};
        }

        auto shared_snap = std::make_shared<lfs::core::SplatData>(std::move(*snapshot));
        export_thread_ = std::jthread([this, path, shared_snap](std::stop_token stop_tok) {
            lfs::io::SogSaveOptions opts;
            opts.output_path = path;
            opts.use_gpu = true;
            opts.progress_callback = [this, stop_tok](const float p, const std::string& stage) -> bool {
                std::lock_guard<std::mutex> lk(export_mutex_);
                export_status_.progress = p;
                if (!stage.empty())
                    export_status_.label = stage;
                return !stop_tok.stop_requested();
            };

            const auto res = lfs::io::save_sog(*shared_snap, opts);
            std::lock_guard<std::mutex> lk(export_mutex_);
            export_status_.active = false;
            export_status_.progress = res ? 1.0f : 0.0f;
            if (res) {
                export_status_.last_error = false;
                export_status_.last_message = "已导出 SOG: " + lfs::core::path_to_utf8(path);
                LOG_INFO("{}", export_status_.last_message);
            } else {
                export_status_.last_error = true;
                export_status_.last_message = res.error().format();
                LOG_ERROR("Export SOG failed: {}", export_status_.last_message);
            }
        });
        return true;
    }

    bool SlimSession::saveCheckpoint(const std::filesystem::path& path, std::string& error_out) {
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
            trainer_->getSkybox());
        if (!res) {
            error_out = lfs::format_for_developer(res.error());
            return false;
        }
        LOG_INFO("Saved checkpoint '{}' (iter={})", lfs::core::path_to_utf8(path), trainer_->get_current_iteration());
        return true;
    }

    bool SlimSession::saveScreenshotPng(
        const CudaD3D11Texture& tex,
        const std::filesystem::path& path,
        std::string& error_out) const {
        if (path.empty()) {
            error_out = "截图保存路径为空";
            return false;
        }
        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        if (!tex.readbackRgba8(rgba, w, h) || w <= 0 || h <= 0) {
            error_out = "当前视口没有可保存的画面";
            return false;
        }
        if (!lfs::core::save_png(path, rgba.data(), w, h, 4, 8, 6)) {
            error_out = "保存 PNG 截图失败: " + lfs::core::path_to_utf8(path);
            return false;
        }
        LOG_INFO("Saved screenshot {}x{} to {}", w, h, lfs::core::path_to_utf8(path));
        return true;
    }

    std::string SlimSession::sourceTitle() const {
        if (!params_.dataset.data_path.empty()) {
            const auto name = params_.dataset.data_path.filename();
            if (!name.empty())
                return lfs::core::path_to_utf8(name);
            return lfs::core::path_to_utf8(params_.dataset.data_path);
        }
        if (!standalone_path_.empty()) {
            return lfs::core::path_to_utf8(standalone_path_.filename());
        }
        return "未加载场景";
    }

} // namespace lfs::slim
