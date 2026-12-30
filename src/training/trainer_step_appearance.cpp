/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "trainer_step_internal.hpp"
#ifndef GSPLAT_DELIVERY_MODE
#include <fstream>
#include <nlohmann/json.hpp>
#endif

namespace geosun::splat::training {
    using namespace trainer_detail;
    namespace {
        // Resolves whether the dataset has an active camera-mounted light source (requiring
        // CameraLightGrid + CameraVeilingGlare). Reads scene.dat photometric flags first; in
        // non-delivery builds falls back to manifest.json for pre-upgrade bundles. Defaults to
        // true when no metadata exists (raw COLMAP / synthetic tests).
        [[nodiscard]] bool resolve_active_light_camera_mode(const std::filesystem::path& dataset_path) {
            if (dataset_path.empty())
                return true;
            std::error_code ec;
            const auto bundle_path = dataset_path / "scene.dat";
            if (geosun::splat::core::native_fs::is_regular_file(bundle_path, ec)) {
                if (const auto bundle = geosun::splat::io::read_scene_bundle_cached(bundle_path);
                    bundle &&
                    ((*bundle)->flags & geosun::splat::io::SceneBundle::kFlagHasPhotometricInfo) != 0u) {
                    return ((*bundle)->flags & geosun::splat::io::SceneBundle::kFlagActiveLight) != 0u;
                }
            }
#ifndef GSPLAT_DELIVERY_MODE
            const auto manifest_path = dataset_path / "manifest.json";
            ec.clear();
            if (geosun::splat::core::native_fs::is_regular_file(manifest_path, ec)) {
                std::ifstream file;
                if (geosun::splat::core::open_file_for_read(manifest_path, file)) {
                    const auto json = nlohmann::json::parse(file, nullptr, false);
                    if (!json.is_discarded() && json.is_object()) {
                        if (const auto req = json.find("request"); req != json.end() && req->is_object()) {
                            if (const auto pn = req->find("photometric_normalization");
                                pn != req->end() && pn->is_object()) {
                                if (const auto al = pn->find("active_light_passthrough");
                                    al != pn->end() && al->is_boolean()) {
                                    return al->get<bool>();
                                }
                            }
                        }
                        if (const auto sm = json.find("static_masks"); sm != json.end() && sm->is_object()) {
                            if (const auto pm = sm->find("photometric"); pm != sm->end() && pm->is_object()) {
                                bool calibrated = false;
                                if (const auto ex = pm->find("exposure"); ex != pm->end() && ex->is_object()) {
                                    calibrated = ex->value("calibrated", false);
                                }
                                if (calibrated) {
                                    if (const auto al = pm->find("active_light"); al != pm->end() && al->is_object()) {
                                        if (const auto act = al->find("active"); act != al->end() && act->is_boolean()) {
                                            return act->get<bool>();
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
#endif
            return true;
        }

        PPISPRenderOverrides toRenderOverrides(const PPISPViewportOverrides& ov) {
            PPISPRenderOverrides r;
            r.exposure_offset = ov.exposure_offset;
            r.vignette_enabled = ov.vignette_enabled;
            r.vignette_strength = ov.vignette_strength;
            r.wb_temperature = ov.wb_temperature;
            r.wb_tint = ov.wb_tint;
            r.color_red_x = ov.color_red_x;
            r.color_red_y = ov.color_red_y;
            r.color_green_x = ov.color_green_x;
            r.color_green_y = ov.color_green_y;
            r.color_blue_x = ov.color_blue_x;
            r.color_blue_y = ov.color_blue_y;
            r.gamma_multiplier = ov.gamma_multiplier;
            r.gamma_red = ov.gamma_red;
            r.gamma_green = ov.gamma_green;
            r.gamma_blue = ov.gamma_blue;
            r.crf_toe = ov.crf_toe;
            r.crf_shoulder = ov.crf_shoulder;
            return r;
        }
    } // namespace

    geosun::splat::Result<int> Trainer::camera_slot_count() const {
        // Training and checkpoint state use the original camera UID as the slot.
        // Disabled, missing-image and evaluation cameras must not shrink that space.
        int camera_slots = 0;
        auto cameras = scene_->getAllCameras();
        for (const auto& dataset : {train_dataset_, val_dataset_}) {
            if (dataset)
                cameras.insert(cameras.end(), dataset->get_cameras().begin(), dataset->get_cameras().end());
        }
        for (const auto& camera : cameras) {
            const int uid = camera->uid();
            if (uid < 0 || uid == std::numeric_limits<int>::max()) {
                return geosun::splat::make_error({.code = geosun::splat::ErrorCode::BoundsViolation,
                                        .domain = geosun::splat::ErrorDomain::Training,
                                        .user_message = std::format("Invalid camera UID {} for bilateral grid", uid),
                                        .detection = LFS_SOURCE_SITE_CURRENT()});
            }
            camera_slots = std::max(camera_slots, uid + 1);
        }
        return camera_slots;
    }

    geosun::splat::Status Trainer::initialize_calibration_correction() {
        auto slots = camera_slot_count();
        if (!slots)
            return geosun::splat::Status::failure(std::move(slots).error());
        calibration_correction_ = std::make_unique<CalibrationCorrection>(*slots);
        return {};
    }

    std::expected<void, std::string> Trainer::initialize_bilateral_grid() {
        camera_light_grid_.reset();
        camera_veiling_glare_.reset();
        camera_light_slot_map_.clear();
        global_depth_bounds_ready_ = false;
        camera_light_depth_guide_ = {};

        if (!params_.optimization.bilateral_grid_active()) {
            return {};
        }

        try {
            auto slots = camera_slot_count();
            if (!slots)
                return std::unexpected(std::string(slots.error().user_message()));
            const int camera_slots = *slots;
            active_light_camera_mode_ = resolve_active_light_camera_mode(params_.dataset.data_path);
            const bool enable_camera_light = active_light_camera_mode_;

            if (params_.optimization.use_exposure_correction && train_dataset_ && enable_camera_light) {
                std::vector<int> unique_cam_ids;
                for (const auto& cam : train_dataset_->get_cameras()) {
                    if (cam) {
                        unique_cam_ids.push_back(cam->camera_id());
                    }
                }
                std::sort(unique_cam_ids.begin(), unique_cam_ids.end());
                unique_cam_ids.erase(std::unique(unique_cam_ids.begin(), unique_cam_ids.end()),
                                     unique_cam_ids.end());
                const int num_physical_cams = static_cast<int>(unique_cam_ids.size());
                if (num_physical_cams >= 1 &&
                    static_cast<size_t>(num_physical_cams) * 4 <= train_dataset_size_) {
                    for (int i = 0; i < num_physical_cams; ++i) {
                        camera_light_slot_map_[unique_cam_ids[static_cast<size_t>(i)]] = i;
                    }
                    BilateralGrid::Config cam_cfg;
                    cam_cfg.per_image_adam = true;
                    cam_cfg.charbonnier_tv = true;
                    cam_cfg.linear_light = true;
                    cam_cfg.zero_prior_weight = 0.006f;
                    cam_cfg.beta1 = 0.7;
                    cam_cfg.beta2 = 0.85;
                    cam_cfg.eps = 1e-6;
                    cam_cfg.warmup_steps = 0;
                    cam_cfg.final_lr_factor = 0.05;
                    cam_cfg.lr = std::clamp(0.04 * static_cast<double>(num_physical_cams), 0.05, 0.20);
                    camera_light_grid_ = std::make_unique<BilateralGrid>(
                        num_physical_cams,
                        params_.optimization.bilateral_grid_X,
                        params_.optimization.bilateral_grid_Y,
                        params_.optimization.bilateral_grid_W,
                        std::max(1, get_total_iterations()),
                        cam_cfg,
                        BilateralGridParameterization::ExposureChroma);
                    camera_light_grid_->enable_frame_modulation(camera_slots);
                    LOG_INFO("Camera active-light grid initialized: {}x{}x{} for {} physical cameras, {} frame gates ({} train images, PerCameraAdam, lr={:.2e})",
                             params_.optimization.bilateral_grid_X,
                             params_.optimization.bilateral_grid_Y,
                             params_.optimization.bilateral_grid_W,
                             num_physical_cams, camera_slots, train_dataset_size_, cam_cfg.lr);

                    CameraVeilingGlare::Config glare_cfg;
                    glare_cfg.height = 32;
                    glare_cfg.width = 32;
                    glare_cfg.lr = std::clamp(0.025 * static_cast<double>(num_physical_cams), 0.04, 0.10);
                    glare_cfg.beta1 = 0.92;
                    glare_cfg.l1_weight = 0.38f;
                    glare_cfg.sparsity_tau = 0.06f;
                    glare_cfg.tv_weight = 0.04f;
                    const int glare_start = camera_veiling_glare_start_iter();
                    const int grid_start = params_.optimization.exposure_correction_grid_start_iter;
                    const int gap_per_cam = std::max(1, (grid_start - glare_start) / std::max(1, num_physical_cams));
                    glare_cfg.warmup_steps = std::clamp(gap_per_cam / 3, 4, 15);
                    const int glare_schedule_iters = std::max(1, get_total_iterations() - glare_start);
                    camera_veiling_glare_ = std::make_unique<CameraVeilingGlare>(
                        num_physical_cams, glare_schedule_iters, glare_cfg);
                    LOG_INFO("Camera veiling-glare field initialized: {}x{} for {} physical cameras (lr={:.2e}, warmup={}, start={}, l1={:.2f}, tau={:.2f}, tv={:.2f})",
                             glare_cfg.width, glare_cfg.height, num_physical_cams,
                             glare_cfg.lr, glare_cfg.warmup_steps, glare_start, glare_cfg.l1_weight,
                             glare_cfg.sparsity_tau, glare_cfg.tv_weight);
                }
            }

            BilateralGrid::Config config;
            const int schedule_iters = std::max(
                1, get_total_iterations() - params_.optimization.exposure_correction_grid_start_iter);
            const size_t n_train = std::max<size_t>(1, train_dataset_size_);
            const double v_est =
                std::max(8.0, static_cast<double>(schedule_iters) / static_cast<double>(n_train));
            config.per_image_adam = true;
            config.charbonnier_tv = true;
            config.linear_light = true;
            config.zero_dc_per_image = params_.optimization.ppisp_active();
            config.zero_prior_weight = 0.015f;
            config.beta1 = 0.7;
            config.beta2 = 0.85;
            config.eps = 1e-6;
            config.warmup_steps = 0;
            config.final_lr_factor = 0.05;
            config.lr = std::clamp(0.20 * (50.0 / v_est), 0.05, 0.25);

            bilateral_grid_ = std::make_unique<BilateralGrid>(
                camera_slots,
                params_.optimization.bilateral_grid_X,
                params_.optimization.bilateral_grid_Y,
                params_.optimization.bilateral_grid_W,
                schedule_iters,
                config,
                BilateralGridParameterization::ExposureChroma);

            LOG_INFO("Bilateral grid initialized: {}x{}x{} for {} camera slots ({} train images, {}, lr={:.2e}, zero_prior={:.3f}, camera_light={})",
                     params_.optimization.bilateral_grid_X,
                     params_.optimization.bilateral_grid_Y,
                     params_.optimization.bilateral_grid_W,
                     camera_slots,
                     train_dataset_size_,
                     config.per_image_adam ? "PerImageAdam" : "Adam",
                     config.lr,
                     config.zero_prior_weight,
                     enable_camera_light ? "on" : "off");

            return {};
        } catch (const std::exception& e) {
            return std::unexpected(std::format("Failed to init bilateral grid: {}", e.what()));
        }
    }

    int Trainer::bilateral_frame_slot_for(const int uid) const {
        if (bilateral_frame_slot_map_.empty()) {
            return uid;
        }
        const auto it = bilateral_frame_slot_map_.find(uid);
        if (it == bilateral_frame_slot_map_.end()) {
            throw std::out_of_range(std::format(
                "Trainer::bilateral_frame_slot_for: camera UID {} not found in frozen bilateral frame map",
                uid));
        }
        return it->second;
    }

    int Trainer::camera_light_slot_for(const int camera_id) const {
        if (!camera_light_grid_ && !camera_veiling_glare_) {
            return -1;
        }
        const auto it = camera_light_slot_map_.find(camera_id);
        return it != camera_light_slot_map_.end() ? it->second : -1;
    }

    int Trainer::camera_veiling_glare_start_iter() const {
        const int grid_start = params_.optimization.exposure_correction_grid_start_iter;
        return std::max(1, grid_start / 4);
    }

    std::array<float, 3> Trainer::compute_global_depth_bounds() const {
        std::vector<float> min_ds;
        std::vector<float> max_ds;
        if (depth_anchor_fit_attempted_) {
            min_ds.reserve(depth_anchors_.size());
            max_ds.reserve(depth_anchors_.size());
            for (const auto& [uid, anchor] : depth_anchors_) {
                (void)uid;
                if (!anchor.valid || !anchor.metric_exact ||
                    !std::isfinite(anchor.scale) || !std::isfinite(anchor.shift) ||
                    anchor.scale <= 0.0f) {
                    continue;
                }
                const float min_d = std::max(0.05f, anchor.scale * 0.02f + anchor.shift);
                const float max_d = std::max(min_d * 1.1f, anchor.scale * 1.0f + anchor.shift);
                if (std::isfinite(min_d) && std::isfinite(max_d)) {
                    min_ds.push_back(min_d);
                    max_ds.push_back(max_d);
                }
            }
        }
        float d_lo = 0.2f;
        float d_hi = 10.0f;
        if (!min_ds.empty() && !max_ds.empty()) {
            std::sort(min_ds.begin(), min_ds.end());
            std::sort(max_ds.begin(), max_ds.end());
            const float p05_min = min_ds[static_cast<size_t>(0.05 * static_cast<double>(min_ds.size() - 1))];
            const float p95_max = max_ds[static_cast<size_t>(0.95 * static_cast<double>(max_ds.size() - 1))];
            d_lo = std::clamp(p05_min, 0.05f, 10.0f);
            d_hi = std::max(d_lo * 2.5f, p95_max);
        } else {
            const float s = (strategy_ && strategy_->get_model().get_scene_scale() > 1.0e-3f)
                                ? strategy_->get_model().get_scene_scale()
                                : 2.0f;
            d_lo = std::max(0.05f, 0.05f * s);
            d_hi = std::max(d_lo * 4.0f, 3.0f * s);
        }
        return {std::log(d_lo), std::log(d_hi), d_hi};
    }

    void Trainer::resolve_global_depth_bounds() {
        if (global_depth_bounds_ready_ || global_depth_bounds_frozen_) {
            return;
        }
        const auto bounds = compute_global_depth_bounds();
        global_depth_log_lo_ = bounds[0];
        global_depth_log_hi_ = bounds[1];
        global_depth_max_d_ = bounds[2];
        global_depth_bounds_ready_ = true;
        LOG_INFO("Camera active-light global depth range: [{:.2f}m, {:.2f}m]",
                 std::exp(global_depth_log_lo_), std::exp(global_depth_log_hi_));
    }

    std::expected<void, std::string> attach_rolling_shutter_from_dataset(
        const std::filesystem::path& data_path,
        const std::vector<std::shared_ptr<geosun::splat::core::Camera>>& cameras) {
        clear_rolling_shutter(cameras);
        auto table = read_rolling_shutter(data_path);
        if (!table) {
            return std::unexpected(table.error());
        }
        if (!*table) {
            return {};
        }
        if (auto attached = attach_rolling_shutter(**table, cameras); !attached) {
            clear_rolling_shutter(cameras);
            return std::unexpected(attached.error());
        }
        LOG_INFO("Rolling shutter: {} cameras render with the {} readout motion from {}",
                 cameras.size(), (*table)->readout_rows ? "row" : "column", ROLLING_SHUTTER_SIDECAR);
        return {};
    }

    std::expected<void, std::string> Trainer::initialize_rolling_shutter(
        const std::vector<std::shared_ptr<geosun::splat::core::Camera>>& cameras) {
        return attach_rolling_shutter_from_dataset(params_.dataset.data_path, cameras);
    }

    void Trainer::refresh_dc_max_rgb() {
        cached_dc_max_rgb_ = 1.0f;
    }

    std::expected<void, std::string> Trainer::initialize_ppisp() {
        if (!params_.optimization.ppisp_active()) {
            return {};
        }

        try {
            active_light_camera_mode_ = resolve_active_light_camera_mode(params_.dataset.data_path);
            PPISPConfig config;
            const int n_frames = std::max(1, static_cast<int>(train_dataset_->get_cameras().size()));
            const double v_est = std::max(
                8.0, static_cast<double>(std::max(1, get_total_iterations())) / static_cast<double>(n_frames));
            config.direct_frame_lr = true;
            config.linear_light = true;
            config.beta1 = 0.7;
            config.beta2 = 0.85;
            config.eps = 1e-4;
            config.lr = std::clamp(0.15 * (50.0 / v_est), 0.02, 0.25);
            config.warmup_steps = 0;
            config.final_lr_factor = 0.05;
            config.exposure_mean = 0.0f;
            config.color_mean = 0.0f;
            config.exposure_prior_reg = active_light_camera_mode_ ? 0.0f : 0.006f;
            config.color_l2 = 0.010f;
            config.exposure_bleach_reg = 4.0f;

            ppisp_ = std::make_unique<PPISP>(get_total_iterations(), config);
            for (const auto& cam : train_dataset_->get_cameras()) {
                if (cam) {
                    ppisp_->register_frame(cam->uid(), cam->camera_id());
                }
            }
            ppisp_->finalize();

            // Load scene.dat v3 per-frame residual_ev priors (when calibrated) so PPISP starts at
            // exact step-0 exposure (s = 1.0, b = 0.0) in both Single and Partition Stage-1 and
            // locks global intercept drift via prior-anchored zero-mean projection. Frames without
            // a valid prior (NaN, legacy v2 scene.dat, or raw COLMAP) stay uninitialized for
            // Visit-1 ratio-of-sums luminance cold-start.
            std::unordered_map<std::string, float> residual_ev_by_name;
            if (!params_.dataset.data_path.empty()) {
                std::error_code ec;
                const auto bundle_path = params_.dataset.data_path / "scene.dat";
                if (geosun::splat::core::native_fs::is_regular_file(bundle_path, ec)) {
                    if (const auto bundle = geosun::splat::io::read_scene_bundle_cached(bundle_path);
                        bundle &&
                        ((*bundle)->flags & geosun::splat::io::SceneBundle::kFlagHasPhotometricInfo) != 0u) {
                        residual_ev_by_name.reserve((*bundle)->images.size());
                        for (const auto& img : (*bundle)->images) {
                            if (std::isfinite(img.residual_ev) && std::abs(img.residual_ev) <= 16.0f) {
                                std::string norm_name = img.name;
                                std::replace(norm_name.begin(), norm_name.end(), '\\', '/');
                                residual_ev_by_name.emplace(std::move(norm_name), img.residual_ev);
                            }
                        }
                    }
                }
            }
            if (!residual_ev_by_name.empty()) {
                std::unordered_map<int, float> uid_to_prior_ev;
                uid_to_prior_ev.reserve(train_dataset_->get_cameras().size());
                for (const auto& cam : train_dataset_->get_cameras()) {
                    if (!cam)
                        continue;
                    std::string norm_name = cam->image_name();
                    std::replace(norm_name.begin(), norm_name.end(), '\\', '/');
                    if (const auto it = residual_ev_by_name.find(norm_name);
                        it != residual_ev_by_name.end()) {
                        uid_to_prior_ev.emplace(cam->uid(), it->second);
                    }
                }
                if (!uid_to_prior_ev.empty()) {
                    ppisp_->set_exposure_priors(uid_to_prior_ev);
                }
            }

            LOG_INFO("PPISP initialized: {} cameras (physical), {} frames, {}, lr={:.2e}, warmup={}, exp_prior_reg={:.3f}, priors={}/{}, active_light={}",
                     ppisp_->num_cameras(), ppisp_->num_frames(),
                     config.direct_frame_lr ? "PerFrameAdam" : "Adam",
                     config.lr,
                     config.warmup_steps,
                     config.exposure_prior_reg,
                     ppisp_->valid_exposure_prior_count(),
                     ppisp_->num_frames(),
                     active_light_camera_mode_ ? "on" : "off");

            refresh_dc_max_rgb();

            return {};
        } catch (const std::exception& e) {
            return std::unexpected(std::format("Failed to init PPISP: {}", e.what()));
        }
    }

    struct Trainer::HoldoutAppearanceCache {
        std::mutex mutex;
        std::optional<HoldoutAppearanceIndex> index;
        const PPISP* model = nullptr;
        int model_frames = 0;

        void build(const Trainer& trainer) {
            model = trainer.ppisp_.get();
            model_frames = model->num_frames();
            std::vector<HoldoutAppearanceFrame> frames;
            const auto add = [&](const auto& dataset, bool training) {
                if (!dataset)
                    return;
                for (const auto& camera : dataset->get_cameras()) {
                    if (training && (!model->is_known_frame(camera->uid()) ||
                                     model->camera_for_frame(camera->uid()) != camera->camera_id()))
                        continue;
                    frames.push_back({camera.get(), training});
                }
            };
            add(trainer.train_dataset_, true);
            add(trainer.val_dataset_, false);
            index.emplace(frames);
        }

        std::optional<HoldoutAppearanceSelection> select(const Trainer& trainer, const core::Camera& camera) {
            std::lock_guard lock(mutex);
            if (!index || model != trainer.ppisp_.get() || model_frames != trainer.ppisp_->num_frames())
                build(trainer);
            auto selection = index->lookup(camera.uid());
            if (selection && (!model->is_known_frame(selection->left_uid) || !model->is_known_frame(selection->right_uid))) {
                build(trainer);
                selection = index->lookup(camera.uid());
            }
            return selection;
        }
    };

    void Trainer::reset_evaluation_appearance() {
        if (!evaluator_)
            return;
        if (!params_.optimization.ppisp_active() || !ppisp_ || !ppisp_->isFinalized()) {
            evaluator_->set_appearance({});
            return;
        }
        evaluator_->set_appearance([this, cache = std::make_shared<HoldoutAppearanceCache>()](
                                       const core::Tensor& rgb, const core::Camera& cam) {
            return applyPPISPForEval(rgb, cam, cache.get());
        });
    }

    void Trainer::log_eval_appearance() const {
        if (!evaluator_->has_appearance())
            return;
        const int n = eval_ppisp_applied_.load();
        const int nearest = eval_ppisp_nearest_.load();
        LOG_INFO("Eval: PPISP applied to {} frames ({} from the nearest training frames)",
                 n, nearest);
    }

    geosun::splat::core::Tensor Trainer::applyPPISPForEval(const geosun::splat::core::Tensor& rgb,
                                                 const geosun::splat::core::Camera& cam, HoldoutAppearanceCache* cache) const {
        eval_ppisp_applied_.fetch_add(1, std::memory_order_relaxed);

        const auto params = getParams();
        if (!ppisp_ || !params.optimization.ppisp_active() || !ppisp_->isFinalized() ||
            rgb.shape().rank() != 3) {
            return rgb;
        }

        auto rgb_chw = rgb.device() == geosun::splat::core::Device::CUDA ? rgb : rgb.cuda();
        if (rgb_chw.shape()[0] != 3 && rgb_chw.shape()[2] == 3) {
            rgb_chw = rgb_chw.permute({2, 0, 1}).contiguous();
        } else if (!rgb_chw.is_contiguous()) {
            rgb_chw = rgb_chw.contiguous();
        }
        int camera_id = cam.camera_id();
        if (!ppisp_->is_known_camera(camera_id)) {
            camera_id = ppisp_->majority_camera_id();
        }

        if (ppisp_->is_known_frame(cam.uid())) {
            return ppisp_->apply(rgb_chw, camera_id, cam.uid());
        }

        if (params.optimization.ppisp_holdout_appearance == core::param::PPISPHoldoutAppearance::Nearest &&
            train_dataset_) {
            std::optional<HoldoutAppearanceCache> temporary;
            if (!cache)
                cache = &temporary.emplace();
            const auto selection = cache->select(*this, cam);
            if (selection) {
                eval_ppisp_nearest_.fetch_add(1, std::memory_order_relaxed);
                return ppisp_->apply_interpolated_frames(rgb_chw, selection->camera_id, selection->left_uid,
                                                         selection->right_uid, selection->fraction, 0.0f);
            }
        }

        return ppisp_->apply_with_exposure(rgb_chw, camera_id, 0.0f);
    }

    geosun::splat::core::Tensor Trainer::applyPPISPForViewport(const geosun::splat::core::Tensor& rgb, const int camera_uid,
                                                     const PPISPViewportOverrides& overrides) const {
        const auto params = getParams();
        if (!ppisp_ || !params.optimization.ppisp_active() || rgb.shape().rank() != 3) {
            return rgb;
        }

        const bool is_chw = (rgb.shape()[0] == 3);
        const auto rgb_chw = is_chw ? rgb : rgb.permute({2, 0, 1}).contiguous();
        const bool is_training_camera = ppisp_->is_known_frame(camera_uid);

        geosun::splat::core::Tensor result;

        if (is_training_camera) {
            const int camera_id = ppisp_->camera_for_frame(camera_uid);
            result = overrides.isIdentity() ? ppisp_->apply(rgb_chw, camera_id, camera_uid)
                                            : ppisp_->apply_with_overrides(rgb_chw, camera_id, camera_uid,
                                                                           toRenderOverrides(overrides));
        } else if (params.optimization.use_exposure_correction) {
            // Canonical exposure is centered at 0 EV under exposure correction; avoid applying an
            // arbitrary training frame's exposure to free-orbit/novel views.
            const int neutral_camera = ppisp_->majority_camera_id();
            if (overrides.isIdentity()) {
                result = ppisp_->apply_with_exposure(rgb_chw, neutral_camera, 0.0f);
            } else {
                result = ppisp_->apply_with_exposure_and_overrides(
                    rgb_chw, neutral_camera, 0.0f, toRenderOverrides(overrides));
            }
        } else {
            // Manual viewport overrides should remain usable on novel views even without a controller.
            // Fall back to any learned PPISP frame/camera pair so the user can still inspect exposure,
            // vignette, white-balance, and CRF adjustments on free-orbit renders.
            const int fallback_camera = ppisp_->any_camera_id();
            const int fallback_frame = ppisp_->any_frame_uid();
            result = overrides.isIdentity()
                         ? ppisp_->apply(rgb_chw, fallback_camera, fallback_frame)
                         : ppisp_->apply_with_overrides(rgb_chw, fallback_camera, fallback_frame,
                                                        toRenderOverrides(overrides));
        }

        return is_chw ? result : result.permute({1, 2, 0}).contiguous();
    }

} // namespace geosun::splat::training
