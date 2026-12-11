/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "trainer_step_internal.hpp"

namespace lfs::training {
    using namespace trainer_detail;
    namespace {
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

    lfs::Result<int> Trainer::camera_slot_count() const {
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
                return lfs::make_error({.code = lfs::ErrorCode::BoundsViolation,
                                        .domain = lfs::ErrorDomain::Training,
                                        .user_message = std::format("Invalid camera UID {} for bilateral grid", uid),
                                        .detection = LFS_SOURCE_SITE_CURRENT()});
            }
            camera_slots = std::max(camera_slots, uid + 1);
        }
        return camera_slots;
    }

    lfs::Status Trainer::initialize_calibration_correction() {
        auto slots = camera_slot_count();
        if (!slots)
            return lfs::Status::failure(std::move(slots).error());
        calibration_correction_ = std::make_unique<CalibrationCorrection>(*slots);
        return {};
    }

    void Trainer::adopt_legacy_view_uids() {
        if (legacy_view_uids_.empty() || !train_dataset_)
            return;
        const auto legacy = [&](const int uid) {
            const auto it = legacy_view_uids_.find(uid);
            return it == legacy_view_uids_.end() ? uid : it->second;
        };
        // Both id schemes keep the order of the views and no view's id exceeds its earlier one, so the slot count
        // tells them apart: equal counts mean equal ids.
        if (bilateral_grid_) {
            const auto slots = camera_slot_count();
            int legacy_slots = 0;
            for (const auto& camera : scene_->getAllCameras())
                legacy_slots = std::max(legacy_slots, camera->uid() + 1);
            for (const auto& dataset : {train_dataset_, val_dataset_})
                if (dataset)
                    for (const auto& camera : dataset->get_cameras())
                        legacy_slots = std::max(legacy_slots, legacy(camera->uid()) + 1);
            if (slots && bilateral_grid_->num_images() != *slots && bilateral_grid_->num_images() == legacy_slots) {
                LOG_WARN("The checkpoint's bilateral grid indexes pinhole views by the ids of an earlier version; "
                         "restarting the bilateral grid");
                bilateral_grid_.reset();
                if (auto init = initialize_bilateral_grid(); !init)
                    LOG_WARN("Failed to restart the bilateral grid: {}", init.error());
            }
        }
        // PPISP numbers its frames in training order, which the ids do not change: renaming the frames maps them.
        if (ppisp_) {
            const auto& cameras = train_dataset_->get_cameras();
            const auto known = [&](const auto& id) {
                return std::ranges::all_of(cameras, [&](const auto& camera) { return ppisp_->is_known_frame(id(camera->uid())); });
            };
            // Earlier ids show as a frame beyond every id of this run, or as training views that are only known by
            // their earlier ids.
            const auto slots = camera_slot_count();
            const bool beyond = slots && std::ranges::any_of(legacy_view_uids_, [&](const auto& ids) {
                                    return ids.second >= *slots && ppisp_->is_known_frame(ids.second);
                                });
            if (beyond || (!known(std::identity{}) && known(legacy))) {
                // Every view of the run is renamed, the held-out ones too: left alone, their earlier ids are the
                // ids other views have now.
                std::unordered_map<int, int> renamed;
                for (const auto& [uid, earlier] : legacy_view_uids_)
                    renamed.emplace(earlier, uid);
                if (ppisp_->rename_frames(renamed)) {
                    LOG_INFO("PPISP: mapped {} pinhole views from the ids of an earlier version", renamed.size());
                } else {
                    LOG_WARN("The checkpoint's PPISP frames cannot be mapped to the pinhole views; restarting PPISP");
                    ppisp_.reset();
                    if (auto init = initialize_ppisp(); !init)
                        LOG_WARN("Failed to restart PPISP: {}", init.error());
                }
            }
        }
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
            if (params_.optimization.use_exposure_correction && train_dataset_) {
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
                    cam_cfg.use_adagrad = false;
                    cam_cfg.per_image_adam = true;
                    cam_cfg.charbonnier_tv = true;
                    cam_cfg.zero_prior_weight = 0.006f;
                    cam_cfg.beta1 = 0.7;
                    cam_cfg.beta2 = 0.85;
                    cam_cfg.eps = 1e-6;
                    cam_cfg.warmup_steps = 0;
                    cam_cfg.final_lr_factor = 0.05;
                    cam_cfg.lr = std::clamp(0.04 * static_cast<double>(num_physical_cams), 0.05, 0.20);
                    camera_light_grid_ = std::make_unique<BilateralGrid>(
                        num_physical_cams,
                        16, 16, 8,
                        std::max(1, get_total_iterations()),
                        cam_cfg,
                        BilateralGridParameterization::ExposureChroma);
                    LOG_INFO("Camera active-light grid initialized: 16x16x8 for {} physical cameras ({} train images, PerCameraAdam, lr={:.2e})",
                             num_physical_cams, train_dataset_size_, cam_cfg.lr);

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
            int schedule_iters = get_total_iterations();
            if (params_.optimization.use_exposure_correction) {
                schedule_iters = std::max(
                    1, get_total_iterations() - params_.optimization.exposure_correction_grid_start_iter);
                const size_t n_train = std::max<size_t>(1, train_dataset_size_);
                const double v_est =
                    std::max(8.0, static_cast<double>(schedule_iters) / static_cast<double>(n_train));
                config.use_adagrad = false;
                config.per_image_adam = true;
                config.charbonnier_tv = true;
                config.zero_prior_weight = 0.003f;
                config.beta1 = 0.7;
                config.beta2 = 0.85;
                config.eps = 1e-6;
                config.warmup_steps = 0;
                config.final_lr_factor = 0.05;
                config.lr = std::clamp(0.45 * (50.0 / v_est), 0.05, 0.55);
            } else {
                config.use_adagrad = false;
                config.lr = params_.optimization.bilateral_grid_lr;
            }

            const auto parameterization = params_.optimization.use_exposure_correction
                                              ? BilateralGridParameterization::ExposureChroma
                                              : BilateralGridParameterization::Affine;

            auto slots = camera_slot_count();
            if (!slots)
                return std::unexpected(std::string(slots.error().user_message()));
            const int camera_slots = *slots;
            bilateral_grid_ = std::make_unique<BilateralGrid>(
                camera_slots,
                params_.optimization.bilateral_grid_X,
                params_.optimization.bilateral_grid_Y,
                params_.optimization.bilateral_grid_W,
                schedule_iters,
                config,
                parameterization);

            LOG_INFO("Bilateral grid initialized: {}x{}x{} for {} camera slots ({} train images, {}, lr={:.2e})",
                     params_.optimization.bilateral_grid_X,
                     params_.optimization.bilateral_grid_Y,
                     params_.optimization.bilateral_grid_W,
                     camera_slots,
                     train_dataset_size_,
                     config.use_adagrad ? "AdaGrad" : (config.per_image_adam ? "PerImageAdam" : "Adam"),
                     config.lr);

            return {};
        } catch (const std::exception& e) {
            return std::unexpected(std::format("Failed to init bilateral grid: {}", e.what()));
        }
    }

    int Trainer::camera_light_slot_for(const int camera_id) const {
        if (!camera_light_grid_) {
            return -1;
        }
        const auto it = camera_light_slot_map_.find(camera_id);
        return it != camera_light_slot_map_.end() ? it->second : -1;
    }

    int Trainer::camera_veiling_glare_start_iter() const {
        const int grid_start = params_.optimization.exposure_correction_grid_start_iter;
        return std::max(1, grid_start / 4);
    }

    void Trainer::resolve_global_depth_bounds() {
        if (global_depth_bounds_ready_) {
            return;
        }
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
        const bool used_metric = !min_ds.empty() && !max_ds.empty();
        if (used_metric) {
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
        global_depth_log_lo_ = std::log(d_lo);
        global_depth_log_hi_ = std::log(d_hi);
        global_depth_max_d_ = d_hi;
        global_depth_bounds_ready_ = true;
        LOG_INFO("Camera active-light global depth range: [{:.2f}m, {:.2f}m] ({})",
                 d_lo, d_hi, used_metric ? "metric_anchors" : "scene_scale");
    }

    std::expected<void, std::string> Trainer::initialize_normal_bilateral_grid() {
        if (!params_.optimization.use_normal_bilateral_grid || !params_.optimization.use_normal_loss) {
            normal_bilateral_grid_.reset();
            return {};
        }
        try {
            auto slots = camera_slot_count();
            if (!slots)
                return std::unexpected(std::string(slots.error().user_message()));
            const int camera_slots = *slots;
            NormalBilateralGrid::Config config;
            config.lr = params_.optimization.normal_bilateral_grid_lr;
            config.tv_weight = params_.optimization.normal_bilateral_grid_tv_weight;
            normal_bilateral_grid_ = std::make_unique<NormalBilateralGrid>(
                camera_slots,
                kernels::kNormalGridX,
                kernels::kNormalGridY,
                kernels::kNormalGridZ,
                config);
            LOG_INFO("Normal bilateral grid initialized: {}x{}x{} for {} camera slots (lr={:.2e}, tv={:.2f})",
                     kernels::kNormalGridX, kernels::kNormalGridY, kernels::kNormalGridZ,
                     camera_slots, config.lr, config.tv_weight);
            return {};
        } catch (const std::exception& e) {
            return std::unexpected(std::format("Failed to init normal bilateral grid: {}", e.what()));
        }
    }

    std::expected<void, std::string> attach_rolling_shutter_from_dataset(
        const std::filesystem::path& data_path,
        const bool undistort,
        const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras) {
        clear_rolling_shutter(cameras);
        auto table = read_rolling_shutter(data_path);
        if (!table) {
            return std::unexpected(table.error());
        }
        if (!*table) {
            return {};
        }
        if (undistort) {
            LOG_WARN("{} found but Undistort is enabled; undistorted images have no readout lines, "
                     "training treats them as global shutter",
                     ROLLING_SHUTTER_SIDECAR);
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
        const std::vector<std::shared_ptr<lfs::core::Camera>>& cameras) {
        return attach_rolling_shutter_from_dataset(
            params_.dataset.data_path, params_.optimization.undistort, cameras);
    }

    namespace trainer_detail {
        std::vector<std::pair<int, float>> collect_ppisp_exif_evs(
            const CameraDataset& dataset,
            const PPISP& ppisp,
            const std::filesystem::path& data_path) {
            std::vector<int> uids;
            std::vector<std::filesystem::path> paths;
            std::vector<std::filesystem::path> rel_names;
            for (const auto& cam : dataset.get_cameras()) {
                if (cam && ppisp.is_known_frame(cam->uid())) {
                    uids.push_back(cam->uid());
                    paths.push_back(cam->image_path());
                    rel_names.push_back(lfs::core::utf8_to_path(cam->image_name()));
                }
            }
            const auto exifs = lfs::core::photo_exif_for_training_images(paths, data_path, rel_names);
            struct Entry {
                int uid;
                double ev;
                std::string group_key;
                uint8_t factor_mask;
            };
            std::vector<Entry> entries;
            entries.reserve(exifs.size());
            std::unordered_map<std::string, std::pair<double, size_t>> group_sums;
            bool any_incomplete = false;
            for (size_t i = 0; i < exifs.size(); ++i) {
                if (!exifs[i].exposure_ev) {
                    continue;
                }
                const auto mask = exifs[i].exposure_factor_mask;
                any_incomplete = any_incomplete || (mask != 0x7u);
                const std::string key =
                    lfs::core::path_to_utf8(rel_names[i].parent_path()) + "#" + std::to_string(mask);
                entries.push_back({uids[i], *exifs[i].exposure_ev, key, mask});
                auto& acc = group_sums[key];
                acc.first += *exifs[i].exposure_ev;
                acc.second += 1;
            }
            // Partial factor masks (missing N or ISO) shift the raw log2 baseline across cameras/subfolders.
            // Center each (parent_folder, factor_mask) group around zero when partial tags mix with other groups.
            const bool recenter_groups = any_incomplete && group_sums.size() > 1;
            std::vector<std::pair<int, float>> uid_ev;
            uid_ev.reserve(entries.size());
            for (const auto& entry : entries) {
                double ev = entry.ev;
                if (recenter_groups) {
                    const auto& [sum, count] = group_sums.at(entry.group_key);
                    ev -= sum / static_cast<double>(count);
                }
                uid_ev.emplace_back(entry.uid, static_cast<float>(ev));
            }
            return uid_ev;
        }
    } // namespace trainer_detail

    void Trainer::refresh_dc_max_rgb() {
        if (ppisp_ && params_.optimization.ppisp_active() &&
            params_.optimization.ppisp_exposure_from_exif && ppisp_->isFinalized()) {
            const float min_exp = ppisp_->min_exposure_ev();
            cached_dc_max_rgb_ = std::isfinite(min_exp)
                                     ? std::clamp(std::exp2(-min_exp) * 1.15f, 1.0f, 8.0f)
                                     : 1.0f;
        } else {
            cached_dc_max_rgb_ = 1.0f;
        }
    }

    std::expected<void, std::string> Trainer::initialize_ppisp() {
        if (!params_.optimization.ppisp_active()) {
            return {};
        }

        try {
            PPISPConfig config;
            config.lr = params_.optimization.ppisp_lr;
            config.warmup_steps = params_.optimization.ppisp_warmup_steps;
            const bool exposure_correction = params_.optimization.use_exposure_correction;
            if (exposure_correction) {
                const int n_frames = std::max(1, static_cast<int>(train_dataset_->get_cameras().size()));
                const double v_est = std::max(
                    8.0, static_cast<double>(std::max(1, get_total_iterations())) / static_cast<double>(n_frames));
                config.use_adagrad = false;
                config.direct_frame_lr = true;
                config.beta1 = 0.7;
                config.beta2 = 0.85;
                config.eps = 1e-4;
                config.lr = std::clamp(0.15 * (50.0 / v_est), 0.02, 0.25);
                config.warmup_steps = 0;
                config.final_lr_factor = 0.05;
                config.train_crf = false;
                config.train_vignetting = false;
                config.exposure_mean = 0.0f;
                config.color_mean = 0.0f;
                config.crf_channel = 0.0f;
                config.vig_center = 0.0f;
                config.vig_non_pos = 0.0f;
                config.vig_channel = 0.0f;
                config.vig_alpha_l2 = 0.0f;
                config.exposure_prior = params_.optimization.ppisp_exposure_from_exif ? 0.02f : 0.0f;
                config.color_l2 = 0.0f;
            } else {
                const float reg_weight = params_.optimization.ppisp_reg_weight;
                config.exposure_mean *= reg_weight;
                config.vig_center *= reg_weight;
                config.vig_channel *= reg_weight;
                config.vig_non_pos *= reg_weight;
                config.color_mean *= reg_weight;
                config.crf_channel *= reg_weight;
            }

            ppisp_ = std::make_unique<PPISP>(get_total_iterations(), config);
            for (const auto& cam : train_dataset_->get_cameras()) {
                if (cam) {
                    ppisp_->register_frame(cam->uid(), cam->camera_id());
                }
            }
            ppisp_->finalize();

            LOG_INFO("PPISP initialized: {} cameras (physical), {} frames, {}, lr={:.2e}, warmup={}, train_crf={}, train_vig={}",
                     ppisp_->num_cameras(), ppisp_->num_frames(),
                     config.use_adagrad ? "AdaGrad" : (config.direct_frame_lr ? "PerFrameAdam" : "Adam"),
                     config.lr,
                     config.warmup_steps, config.train_crf, config.train_vignetting);

            const bool resume = params_.resume_checkpoint.has_value();
            if (params_.optimization.ppisp_exposure_from_exif && !resume) {
                const auto uid_ev = collect_ppisp_exif_evs(
                    *train_dataset_, *ppisp_, params_.dataset.data_path);
                const int n = static_cast<int>(uid_ev.size());
                const int m = ppisp_->num_frames();
                if (n == 0) {
                    LOG_DEBUG("PPISP exposure EXIF seed skipped: no tags in {} frames", m);
                } else {
                    double sum = 0.0;
                    for (const auto& item : uid_ev) {
                        sum += static_cast<double>(item.second);
                    }
                    const double mean = sum / static_cast<double>(n);
                    ppisp_exif_exposure_mean_ = static_cast<float>(mean);
                    ppisp_->set_exif_exposure_mean(ppisp_exif_exposure_mean_);
                    ppisp_->seed_exposure(uid_ev);
                    LOG_INFO("PPISP exposure seeded from EXIF for {} of {} frames (mean {:.2f} EV)",
                             n, m, mean);
                }
            }

            if (auto result = apply_ppisp_sidecar_if_configured(); !result) {
                return result;
            }
            refresh_dc_max_rgb();

            return {};
        } catch (const std::exception& e) {
            return std::unexpected(std::format("Failed to init PPISP: {}", e.what()));
        }
    }

    std::expected<PPISPFileMetadata, std::string> Trainer::build_ppisp_sidecar_metadata() const {
        if (!ppisp_ || !ppisp_->isFinalized()) {
            return std::unexpected("Cannot build PPISP sidecar metadata before PPISP is initialized");
        }
        if (!train_dataset_) {
            return std::unexpected("Cannot build PPISP sidecar metadata without an active training dataset");
        }

        PPISPFileMetadata metadata;
        metadata.dataset_path_utf8 = lfs::core::path_to_utf8(params_.dataset.data_path);
        metadata.images_folder = params_.dataset.images;
        metadata.camera_ids = ppisp_->ordered_camera_ids();

        for (const auto& cam : train_dataset_->get_cameras()) {
            if (!cam) {
                continue;
            }
            metadata.frame_image_names.push_back(cam->image_name());
            metadata.frame_camera_ids.push_back(cam->camera_id());
        }

        if (static_cast<int>(metadata.frame_image_names.size()) != ppisp_->num_frames() ||
            static_cast<int>(metadata.frame_camera_ids.size()) != ppisp_->num_frames()) {
            return std::unexpected(std::format(
                "PPISP metadata frame mismatch: metadata has {} names / {} camera ids but PPISP has {} frames",
                metadata.frame_image_names.size(),
                metadata.frame_camera_ids.size(),
                ppisp_->num_frames()));
        }
        if (static_cast<int>(metadata.camera_ids.size()) != ppisp_->num_cameras()) {
            return std::unexpected(std::format(
                "PPISP metadata camera mismatch: metadata has {} camera ids but PPISP has {} cameras",
                metadata.camera_ids.size(),
                ppisp_->num_cameras()));
        }

        return metadata;
    }

    std::expected<Trainer::PPISPSidecarMappings, std::string> Trainer::build_ppisp_sidecar_mappings(
        const PPISP& loaded_ppisp,
        const PPISPFileMetadata& metadata,
        const std::filesystem::path& sidecar_path) const {

        if (!ppisp_ || !ppisp_->isFinalized()) {
            return std::unexpected("Cannot apply PPISP sidecar before PPISP initialization is complete");
        }
        if (!train_dataset_) {
            return std::unexpected("Cannot apply PPISP sidecar without an active training dataset");
        }
        if (metadata.empty()) {
            return std::unexpected(std::format(
                "Frozen PPISP sidecar '{}' has no dataset metadata. Older sidecars cannot be verified against the current dataset; resave the source model with sidecar metadata first.",
                lfs::core::path_to_utf8(sidecar_path)));
        }
        if (static_cast<int>(metadata.frame_image_names.size()) != loaded_ppisp.num_frames() ||
            static_cast<int>(metadata.frame_camera_ids.size()) != loaded_ppisp.num_frames()) {
            return std::unexpected(std::format(
                "PPISP sidecar metadata frame count mismatch: metadata has {} names / {} camera ids but sidecar has {} frames",
                metadata.frame_image_names.size(),
                metadata.frame_camera_ids.size(),
                loaded_ppisp.num_frames()));
        }
        if (static_cast<int>(metadata.camera_ids.size()) != loaded_ppisp.num_cameras()) {
            return std::unexpected(std::format(
                "PPISP sidecar metadata camera count mismatch: metadata has {} camera ids but sidecar has {} cameras",
                metadata.camera_ids.size(),
                loaded_ppisp.num_cameras()));
        }

        const auto current_dataset_path = lfs::core::path_to_utf8(params_.dataset.data_path);
        if (!metadata.dataset_path_utf8.empty() && metadata.dataset_path_utf8 != current_dataset_path) {
            LOG_INFO("Frozen PPISP sidecar dataset path differs from current dataset path: '{}' vs '{}'",
                     metadata.dataset_path_utf8, current_dataset_path);
        }
        if (!metadata.images_folder.empty() && metadata.images_folder != params_.dataset.images) {
            LOG_INFO("Frozen PPISP sidecar images folder differs from current training config: '{}' vs '{}'",
                     metadata.images_folder, params_.dataset.images);
        }

        auto make_frame_key = [](std::string_view image_name, int camera_id) {
            return std::format("{}\n{}", image_name, camera_id);
        };

        std::unordered_map<std::string, int> source_frame_index_by_key;
        source_frame_index_by_key.reserve(metadata.frame_image_names.size());
        for (size_t i = 0; i < metadata.frame_image_names.size(); ++i) {
            auto [_, inserted] = source_frame_index_by_key.emplace(
                make_frame_key(metadata.frame_image_names[i], metadata.frame_camera_ids[i]),
                static_cast<int>(i));
            if (!inserted) {
                return std::unexpected(std::format(
                    "PPISP sidecar metadata contains duplicate frame key for image '{}' and camera {}",
                    metadata.frame_image_names[i],
                    metadata.frame_camera_ids[i]));
            }
        }

        PPISPSidecarMappings mappings;
        mappings.frame_mapping.reserve(static_cast<size_t>(ppisp_->num_frames()));
        std::unordered_set<std::string> seen_target_frames;
        seen_target_frames.reserve(static_cast<size_t>(ppisp_->num_frames()));
        for (const auto& cam : train_dataset_->get_cameras()) {
            if (!cam) {
                continue;
            }
            const auto key = make_frame_key(cam->image_name(), cam->camera_id());
            if (!seen_target_frames.insert(key).second) {
                return std::unexpected(std::format(
                    "Current training dataset contains duplicate frame key for image '{}' and camera {}",
                    cam->image_name(),
                    cam->camera_id()));
            }
            const auto it = source_frame_index_by_key.find(key);
            if (it == source_frame_index_by_key.end()) {
                return std::unexpected(std::format(
                    "Frozen PPISP sidecar is missing frame '{}' for camera {}",
                    cam->image_name(),
                    cam->camera_id()));
            }
            mappings.frame_mapping.push_back(it->second);
        }
        if (seen_target_frames.size() != source_frame_index_by_key.size()) {
            return std::unexpected(std::format(
                "Frozen PPISP sidecar dataset mismatch: sidecar has {} frame keys but current training dataset has {}",
                source_frame_index_by_key.size(),
                seen_target_frames.size()));
        }

        std::unordered_map<int, int> source_camera_index_by_id;
        source_camera_index_by_id.reserve(metadata.camera_ids.size());
        for (size_t i = 0; i < metadata.camera_ids.size(); ++i) {
            auto [_, inserted] = source_camera_index_by_id.emplace(metadata.camera_ids[i], static_cast<int>(i));
            if (!inserted) {
                return std::unexpected(std::format(
                    "PPISP sidecar metadata contains duplicate camera id {}",
                    metadata.camera_ids[i]));
            }
        }

        const auto target_camera_ids = ppisp_->ordered_camera_ids();
        mappings.camera_mapping.reserve(target_camera_ids.size());
        for (const int camera_id : target_camera_ids) {
            const auto it = source_camera_index_by_id.find(camera_id);
            if (it == source_camera_index_by_id.end()) {
                return std::unexpected(std::format(
                    "Frozen PPISP sidecar is missing camera id {} required by the current dataset",
                    camera_id));
            }
            mappings.camera_mapping.push_back(it->second);
        }
        if (target_camera_ids.size() != source_camera_index_by_id.size()) {
            return std::unexpected(std::format(
                "Frozen PPISP sidecar dataset mismatch: sidecar has {} camera ids but current training dataset uses {}",
                source_camera_index_by_id.size(),
                target_camera_ids.size()));
        }

        return mappings;
    }

    std::expected<void, std::string> Trainer::apply_ppisp_sidecar_if_configured() {
        if (!should_apply_ppisp_sidecar_on_init()) {
            return {};
        }
        if (!ppisp_ || !ppisp_->isFinalized()) {
            return std::unexpected("Cannot apply PPISP sidecar before PPISP initialization is complete");
        }

        PPISP loaded_ppisp(1);
        PPISPFileMetadata metadata;
        const auto sidecar_path = params_.optimization.ppisp_sidecar_path;

        if (auto result = load_ppisp_file(sidecar_path, loaded_ppisp, nullptr, &metadata); !result) {
            return std::unexpected(std::format(
                "Failed to load frozen PPISP sidecar '{}': {}",
                lfs::core::path_to_utf8(sidecar_path),
                result.error()));
        }

        auto mappings_result = build_ppisp_sidecar_mappings(loaded_ppisp, metadata, sidecar_path);
        if (!mappings_result) {
            return std::unexpected(mappings_result.error());
        }
        auto& mappings = *mappings_result;

        if (static_cast<int>(mappings.frame_mapping.size()) != ppisp_->num_frames()) {
            return std::unexpected(std::format(
                "Frozen PPISP sidecar frame mapping size mismatch: {} mappings for {} target frames",
                mappings.frame_mapping.size(),
                ppisp_->num_frames()));
        }
        if (static_cast<int>(mappings.camera_mapping.size()) != ppisp_->num_cameras()) {
            return std::unexpected(std::format(
                "Frozen PPISP sidecar camera mapping size mismatch: {} mappings for {} target cameras",
                mappings.camera_mapping.size(),
                ppisp_->num_cameras()));
        }

        if (auto result = ppisp_->copy_inference_weights_from(
                loaded_ppisp, mappings.frame_mapping, mappings.camera_mapping);
            !result) {
            return std::unexpected(std::format(
                "Failed to import frozen PPISP weights from '{}': {}",
                lfs::core::path_to_utf8(sidecar_path),
                result.error()));
        }

        LOG_INFO("Loaded frozen PPISP sidecar '{}' ({} cameras, {} frames{})",
                 lfs::core::path_to_utf8(sidecar_path),
                 loaded_ppisp.num_cameras(),
                 loaded_ppisp.num_frames(),
                 ", metadata-mapped");
        return {};
    }

    std::expected<void, std::string> Trainer::initialize_ppisp_controller() {
        if (!params_.optimization.ppisp_use_controller || !params_.optimization.ppisp_active()) {
            return {};
        }

        if (!ppisp_) {
            return std::unexpected("PPISP must be initialized before controller");
        }

        try {
            const bool import_frozen_sidecar_controller = should_apply_ppisp_sidecar_on_init();
            const auto sidecar_path = params_.optimization.ppisp_sidecar_path;
            PPISPFileHeader sidecar_header{};
            if (import_frozen_sidecar_controller) {
                std::ifstream file;
                if (!lfs::core::open_file_for_read(sidecar_path, std::ios::binary, file)) {
                    return std::unexpected("Failed to open frozen PPISP sidecar: " +
                                           lfs::core::path_to_utf8(sidecar_path));
                }
                file.read(reinterpret_cast<char*>(&sidecar_header), sizeof(sidecar_header));
                if (!file) {
                    return std::unexpected("Failed to read frozen PPISP sidecar header: " +
                                           lfs::core::path_to_utf8(sidecar_path));
                }
                if (sidecar_header.magic != PPISP_FILE_MAGIC) {
                    return std::unexpected("Invalid frozen PPISP sidecar: wrong magic number");
                }
                if (sidecar_header.version > PPISP_FILE_VERSION) {
                    return std::unexpected("Unsupported frozen PPISP sidecar version: " +
                                           std::to_string(sidecar_header.version));
                }
                if (!has_flag(sidecar_header.flags, PPISPFileFlags::HAS_CONTROLLER)) {
                    LOG_INFO("Frozen PPISP sidecar '{}' has no controller pool; controller inference will remain disabled",
                             lfs::core::path_to_utf8(sidecar_path));
                    return {};
                }
            }

            PPISPControllerPool::Config config;
            config.lr = params_.optimization.ppisp_controller_lr;

            const int activation_step = params_.optimization.resolved_ppisp_controller_activation_step(get_total_iterations());
            if (params_.optimization.ppisp_controller_activation_step < 0) {
                params_.optimization.ppisp_controller_activation_step = activation_step;
            }
            int distillation_iters = get_total_iterations() - activation_step;
            int num_cameras = ppisp_->num_cameras();

            ppisp_controller_pool_ = std::make_unique<PPISPControllerPool>(num_cameras, distillation_iters, config);

            size_t max_h = 0, max_w = 0;
            for (const auto& cam : train_dataset_->get_cameras()) {
                if (cam) {
                    max_h = std::max(max_h, static_cast<size_t>(cam->image_height()));
                    max_w = std::max(max_w, static_cast<size_t>(cam->image_width()));
                }
            }
            ppisp_controller_pool_->allocate_buffers(max_h, max_w);

            LOG_INFO("PPISP controller pool initialized: num_cameras={}, activation_step={}, lr={:.2e}, max_image={}x{}",
                     num_cameras, activation_step,
                     params_.optimization.ppisp_controller_lr, static_cast<int>(max_h), static_cast<int>(max_w));

            if (import_frozen_sidecar_controller) {
                PPISP loaded_ppisp(1);
                auto loaded_controller = std::make_unique<PPISPControllerPool>(
                    static_cast<int>(sidecar_header.num_cameras),
                    1);
                PPISPFileMetadata metadata;
                if (auto result = load_ppisp_file(sidecar_path, loaded_ppisp, loaded_controller.get(), &metadata); !result) {
                    return std::unexpected(std::format(
                        "Failed to load frozen PPISP controller sidecar '{}': {}",
                        lfs::core::path_to_utf8(sidecar_path),
                        result.error()));
                }
                auto mappings_result = build_ppisp_sidecar_mappings(loaded_ppisp, metadata, sidecar_path);
                if (!mappings_result) {
                    return std::unexpected(mappings_result.error());
                }
                if (const auto error = ppisp_controller_pool_->copy_inference_weights_from(
                        *loaded_controller, mappings_result->camera_mapping);
                    !error.empty()) {
                    return std::unexpected(std::format(
                        "Failed to import frozen PPISP controller weights from '{}': {}",
                        lfs::core::path_to_utf8(sidecar_path),
                        error));
                }
                LOG_INFO("Loaded frozen PPISP controller from '{}' ({} cameras)",
                         lfs::core::path_to_utf8(sidecar_path),
                         loaded_controller->num_cameras());
            }

            return {};
        } catch (const std::exception& e) {
            return std::unexpected(std::format("Failed to init PPISP controller pool: {}", e.what()));
        }
    }


    struct Trainer::HoldoutAppearanceCache {
        std::mutex mutex;
        std::optional<HoldoutAppearanceIndex> index;
        struct PhotoExposure {
            int photo_uid;
            double ev;
        };
        std::unordered_map<int, PhotoExposure> training_exif;
        const PPISP* model = nullptr;
        int model_frames = 0;
        std::map<int, ExposureFit> fits;
        int64_t fitted_step = -1;

        void build(const Trainer& trainer) {
            model = trainer.ppisp_.get();
            model_frames = model->num_frames();
            training_exif.clear();
            fits.clear();
            fitted_step = -1;
            std::vector<HoldoutAppearanceFrame> frames;
            const auto add = [&](const auto& dataset, bool training) {
                if (!dataset)
                    return;
                for (const auto& camera : dataset->get_cameras()) {
                    if (training && (!model->is_known_frame(camera->uid()) ||
                                     model->camera_for_frame(camera->uid()) != camera->camera_id()))
                        continue;
                    const auto exif = trainer.photograph_exif(*camera);
                    frames.push_back({camera.get(), training, exif});
                    if (training && exif.complete_exposure)
                        training_exif.emplace(camera->uid(), PhotoExposure{camera->photograph_uid(), *exif.exposure_ev});
                }
            };
            add(trainer.train_dataset_, true);
            add(trainer.val_dataset_, false);
            index.emplace(frames);
        }

        void fit(const PPISP& ppisp, float seed_mean) {
            fits.clear();
            // A photograph expanded into several pinhole views contributes once.
            struct Photograph {
                double exif = 0, learned_sum = 0;
                int views = 0;
            };
            std::map<std::pair<int, int>, Photograph> photos;
            for (const auto& [uid, learned] : ppisp.frame_exposures_by_uid()) {
                const auto tag = training_exif.find(uid);
                if (tag == training_exif.end() || !std::isfinite(learned))
                    continue;
                auto& photo = photos[{ppisp.camera_for_frame(uid), tag->second.photo_uid}];
                photo.exif = tag->second.ev;
                photo.learned_sum += learned;
                ++photo.views;
            }
            for (const auto& [key, photo] : photos) {
                const double learned = photo.learned_sum / photo.views;
                fits[key.first].add(photo.exif, learned);
                LOG_DEBUG("PPISP training photograph camera={} uid={} exif_ev={:.12g} learned_ev={:.12g} seed_mean={:.9g}",
                          key.first, key.second, photo.exif, learned, seed_mean);
            }
            for (const auto& [camera, fit] : fits) {
                const auto format = [](std::optional<double> v) { return v ? std::format("{:.6f}", *v) : "unavailable"; };
                LOG_INFO("Held-out exposure fit camera={} training_photos={} slope={} r_squared={}",
                         camera, fit.count, format(fit.slope()), format(fit.r_squared()));
            }
            fitted_step = ppisp.get_step();
        }

        std::pair<std::optional<HoldoutAppearanceSelection>, float> select(
            const Trainer& trainer, const core::Camera& camera, bool use_exif_exposure) {
            std::lock_guard lock(mutex);
            if (!index || model != trainer.ppisp_.get() || model_frames != trainer.ppisp_->num_frames())
                build(trainer);
            auto selection = index->lookup(camera.uid());
            if (selection && (!model->is_known_frame(selection->left_uid) || !model->is_known_frame(selection->right_uid))) {
                build(trainer);
                selection = index->lookup(camera.uid());
            }
            float delta = 0.0f;
            if (use_exif_exposure && trainer.ppisp_exif_exposure_mean_ && !training_exif.empty()) {
                if (fitted_step != trainer.ppisp_->get_step())
                    fit(*trainer.ppisp_, *trainer.ppisp_exif_exposure_mean_);
                const auto found = fits.find(camera.camera_id());
                if (selection && selection->exif_difference && found != fits.end()) {
                    if (const auto slope = found->second.slope())
                        delta = static_cast<float>(*slope * *selection->exif_difference);
                }
            }
            return {selection, delta};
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
        const int exif = eval_ppisp_exif_.load();
        LOG_INFO("Eval: PPISP applied to {} frames ({} from the nearest training frames, {} with EXIF exposure)",
                 n, nearest, exif);
    }

    lfs::core::Tensor Trainer::applyPPISPForEval(const lfs::core::Tensor& rgb,
                                                 const lfs::core::Camera& cam, HoldoutAppearanceCache* cache) const {
        eval_ppisp_applied_.fetch_add(1, std::memory_order_relaxed);

        const auto params = getParams();
        if (!ppisp_ || !params.optimization.ppisp_active() || !ppisp_->isFinalized() ||
            rgb.shape().rank() != 3) {
            return rgb;
        }

        auto rgb_chw = rgb.device() == lfs::core::Device::CUDA ? rgb : rgb.cuda();
        if (rgb_chw.shape()[0] != 3 && rgb_chw.shape()[2] == 3) {
            rgb_chw = rgb_chw.permute({2, 0, 1}).contiguous();
        } else if (!rgb_chw.is_contiguous()) {
            rgb_chw = rgb_chw.contiguous();
        }

        auto* const pool = controller_pool_for_save(get_current_iteration());
        if (pool && params.optimization.ppisp_use_controller) {
            const int camera_idx = ppisp_camera_index(cam.uid(), cam.camera_id());
            const int controller_idx =
                (camera_idx >= 0 && camera_idx < pool->num_cameras()) ? camera_idx : 0;
            std::lock_guard<std::mutex> controller_lock(pool->predict_mutex());
            const auto controller_params = pool->predict(controller_idx, rgb_chw.unsqueeze(0), 1.0f);
            return ppisp_->apply_with_controller_params(rgb_chw, controller_params, controller_idx);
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
            const auto [selection, delta] = cache->select(*this, cam, params.optimization.ppisp_exposure_from_exif);
            if (selection) {
                eval_ppisp_nearest_.fetch_add(1, std::memory_order_relaxed);
                return ppisp_->apply_interpolated_frames(rgb_chw, selection->camera_id, selection->left_uid,
                                                         selection->right_uid, selection->fraction, delta);
            }
        }

        float exposure = 0.0f;
        if (ppisp_exif_exposure_mean_) {
            const auto ev = lfs::core::exif_exposure_ev_for_training_image(
                cam.image_path(), params.dataset.data_path);
            if (ev) {
                exposure = std::clamp(0.5f * (static_cast<float>(*ev) - *ppisp_exif_exposure_mean_),
                                      -16.0f, 16.0f);
                eval_ppisp_exif_.fetch_add(1, std::memory_order_relaxed);
            }
        }

        return ppisp_->apply_with_exposure(rgb_chw, camera_id, exposure);
    }

    int Trainer::ppisp_camera_index(const int camera_uid, const int camera_id) const {
        if (ppisp_->is_known_frame(camera_uid)) {
            return ppisp_->camera_index(ppisp_->camera_for_frame(camera_uid));
        }
        // A held-out view of a training camera takes that camera's ISP and controller.
        return ppisp_->is_known_camera(camera_id) ? ppisp_->camera_index(camera_id) : 0;
    }

    lfs::core::Tensor Trainer::applyPPISPForViewport(const lfs::core::Tensor& rgb, const int camera_uid,
                                                     const PPISPViewportOverrides& overrides,
                                                     const bool use_controller) const {
        const auto params = getParams();
        if (!ppisp_ || !params.optimization.ppisp_active() || rgb.shape().rank() != 3) {
            return rgb;
        }

        const bool is_chw = (rgb.shape()[0] == 3);
        const auto rgb_chw = is_chw ? rgb : rgb.permute({2, 0, 1}).contiguous();
        const bool is_training_camera = ppisp_->is_known_frame(camera_uid);
        const bool has_controller = ppisp_controller_pool_ && params.optimization.ppisp_use_controller;
        int camera_id = -1;
        if (!is_training_camera && scene_) {
            if (const auto camera = std::as_const(*scene_).getCameraByUid(camera_uid)) {
                camera_id = camera->camera_id();
            }
        }
        const int camera_idx = ppisp_camera_index(camera_uid, camera_id);

        lfs::core::Tensor result;

        if (use_controller && has_controller) {
            const int controller_idx =
                (camera_idx >= 0 && camera_idx < ppisp_controller_pool_->num_cameras()) ? camera_idx : 0;
            std::lock_guard<std::mutex> controller_lock(ppisp_controller_pool_->predict_mutex());
            const auto controller_params = ppisp_controller_pool_->predict(controller_idx, rgb_chw.unsqueeze(0), 1.0f);
            result = overrides.isIdentity()
                         ? ppisp_->apply_with_controller_params(rgb_chw, controller_params, controller_idx)
                         : ppisp_->apply_with_controller_params_and_overrides(rgb_chw, controller_params, controller_idx,
                                                                              toRenderOverrides(overrides));
        } else if (is_training_camera) {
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
                const auto zero_ctrl = lfs::core::Tensor::zeros({1, 9}, lfs::core::Device::CUDA);
                result = ppisp_->apply_with_controller_params_and_overrides(
                    rgb_chw, zero_ctrl, ppisp_->camera_index(neutral_camera), toRenderOverrides(overrides));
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

    lfs::Result<void> Trainer::execute_step_controller_phase_tile(TrainStepContext& ctx) {
        const auto& step_params = ctx.step_params();
        auto* cam = ctx.cam;
        auto& output = ctx.output;
        auto& gt_tile = ctx.gt_tile;
        auto* fit = ctx.fit;
        auto* learning_fit = ctx.learning_fit;
        const int iter = ctx.iter;
        const int ppisp_cam_idx = ctx.ppisp_cam_idx;
        const auto& roi_weight = ctx.roi_weight;
        const auto& opacity_roi_weight = ctx.opacity_roi_weight;
        const auto& roi_report_weight = ctx.roi_report_weight;
        auto& loss_tensor_gpu = loss_accumulator_;
        auto& loss_breakdown = ctx.loss_breakdown;
        auto& tiles_processed = ctx.tiles_processed;
        auto& region_image_loss = ctx.region_image_loss;
        auto& reported_image_loss = ctx.reported_image_loss;
        const auto accum_term = [&ctx](lfs::core::Tensor& dst, const lfs::core::Tensor& src) {
            ctx.accum_term(dst, src);
        };
        const auto prepare_target = [&](const core::Tensor& rendered, core::Tensor& mask, bool use_mask) {
            return prepare_step_target(ctx, rendered, mask, use_mask);
        };
                        nvtxRangePush("controller_phase");
                        LFS_VRAM_SCOPE("train.controller_phase");
                        LOG_VRAM_DIFF("train.controller_phase");
                        // The predict() below fills shared pool buffers (and pred aliases one)
                        // that backward() consumes; hold the transaction lock so a concurrent
                        // viewport/export prediction cannot corrupt the pair.
                        std::lock_guard<std::mutex> controller_lock(ppisp_controller_pool_->predict_mutex());

                        lfs::core::Tensor corrected_image = output.image;
                        if (bilateral_grid_ && step_params.bilateral_grid_active()) {
                            LFS_VRAM_SCOPE("train.bilateral_grid.forward");
                            LOG_VRAM_DIFF("train.bilateral_grid.forward");
                            corrected_image = bilateral_grid_->apply(output.image, cam->uid());
                        }
                        auto ppisp_input = corrected_image;

                        lfs::core::Tensor pred;
                        {
                            LFS_VRAM_SCOPE("train.ppisp_controller.forward");
                            LOG_VRAM_DIFF("train.ppisp_controller.forward");
                            pred = ppisp_controller_pool_->predict(ppisp_cam_idx, corrected_image.unsqueeze(0), 1.0f);
                            corrected_image = ppisp_->apply_with_controller_params(corrected_image, pred, ppisp_cam_idx);
                        }
                        const lfs::core::Tensor raw_loss_input = output.image;

                        // Photometric loss
                        nvtxRangePush("compute_photometric_loss");
                        PerfBenchCollector::phase_mark(PerfBenchCollector::PhaseBoundary::LossBegin, iter);
                        lfs::core::Tensor tile_loss;
                        lfs::core::Tensor tile_grad;
                        lfs::core::Tensor tile_mask_regularization_loss;

                        {
                            LFS_VRAM_SCOPE("train.photometric_loss");
                            LOG_VRAM_DIFF("train.photometric_loss");
                            const bool use_mask = step_params.mask_mode != lfs::core::param::MaskMode::None &&
                                                  (cam->has_mask() || (step_params.use_alpha_as_mask && cam->has_alpha()));
                            lfs::core::Tensor mask;
                            if (use_mask) {
                                if (!composite_target_alpha_ && pipelined_mask_.is_valid() &&
                                    pipelined_mask_.numel() > 0) {
                                    mask = pipelined_mask_;
                                } else {
                                    mask = cam->load_and_get_mask(
                                        params_.dataset.resize_factor,
                                        params_.dataset.max_width,
                                        step_params.invert_masks,
                                        step_params.mask_threshold,
                                        step_params.mask_mode != lfs::core::param::MaskMode::SegmentAndIgnore,
                                        true,
                                        step_params.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore);
                                }
                            }
                            const auto structure_map = prepare_target(corrected_image, mask, use_mask);
                            const auto diffuse_sidecar =
                                (cam && !cam->is_undistort_prepared())
                                    ? photometric_weights_.weight_for_camera(cam->uid())
                                    : std::optional<float>{};
                            const bool has_blur_weight =
                                diffuse_sidecar.has_value() && *diffuse_sidecar < 0.9999f;
                            if (use_mask || roi_weight.is_valid() || structure_map.is_valid()) {

                                lfs::core::Tensor mask_tile = mask;

                                auto result = compute_photometric_loss_with_mask(
                                    corrected_image, gt_tile, mask_tile, roi_weight, output.alpha,
                                    step_params, raw_loss_input, structure_map, iter, learning_fit,
                                    has_blur_weight ? diffuse_sidecar : std::nullopt, &opacity_roi_weight);
                                if (!result) {
                                    nvtxRangePop();
                                    nvtxRangePop();
                                    return lfs::Status::failure(lfs::from_legacy_expected<StepDisposition>(
                                               std::unexpected(result.error()),
                                               lfs::LegacyErrorContext{
                                                   .code = lfs::ErrorCode::Internal,
                                                   .domain = lfs::ErrorDomain::Training,
                                                   .operation = "photometric loss with mask (controller phase)",
                                                   .source = LFS_SOURCE_SITE_CURRENT(),
                                               })
                                        .error());
                                }
                                tile_loss = result->loss;
                                tile_grad = result->grad_corrected;
                                tile_mask_regularization_loss = result->mask_regularization_loss;
                                accum_term(loss_breakdown.photo, tile_loss);
                                accum_term(loss_breakdown.mask_reg, tile_mask_regularization_loss);
                            } else {
                                auto result = compute_photometric_loss_with_gradient(
                                    corrected_image, gt_tile, step_params, raw_loss_input, iter, learning_fit,
                                    has_blur_weight ? diffuse_sidecar : std::nullopt);
                                if (!result) {
                                    nvtxRangePop();
                                    nvtxRangePop();
                                    return lfs::Status::failure(lfs::from_legacy_expected<StepDisposition>(
                                               std::unexpected(result.error()),
                                               lfs::LegacyErrorContext{
                                                   .code = lfs::ErrorCode::Internal,
                                                   .domain = lfs::ErrorDomain::Training,
                                                   .operation = "photometric loss with gradient (controller phase)",
                                                   .source = LFS_SOURCE_SITE_CURRENT(),
                                               })
                                        .error());
                                }
                                tile_loss = result->loss;
                                tile_grad = result->grad_corrected;
                                accum_term(loss_breakdown.photo, tile_loss);
                            }
                            if (roi_report_weight.is_valid()) {
                                region_image_loss = report_region_image_loss(
                                    corrected_image, raw_loss_input, gt_tile, mask, roi_report_weight, structure_map,
                                    step_params, iter, tile_mask_regularization_loss);
                                reported_image_loss = tile_loss;
                            }
                        }

                        loss_tensor_gpu = loss_tensor_gpu + tile_loss;
                        tiles_processed++;
                        nvtxRangePop(); // compute_photometric_loss
                        if (live_vram_profiler_enabled()) {
                            record_vram_tensor("train.losses", "controller.tile_loss", tile_loss);
                            record_vram_tensor("train.losses", "controller.tile_grad", tile_grad);
                            record_vram_tensor("train.appearance", "ppisp_controller.prediction", pred);
                            {
                                const auto loss_ws =
                                    photometric_workspace_bytes(photometric_loss_);
                                record_vram_current("train.losses", "loss_workspace_arena",
                                                    loss_ws.allocated);
                                auto& profiler = lfs::diagnostics::VramProfiler::instance();
                                profiler.setGauge("vram.audit.loss_workspace.required_bytes",
                                                  static_cast<double>(loss_ws.required));
                                profiler.setGauge("vram.audit.loss_workspace.allocated_bytes",
                                                  static_cast<double>(loss_ws.allocated));
                                if (PerfBenchCollector::enabled()) {
                                    PerfBenchCollector::instance().set_loss_workspace_bytes(
                                        loss_ws.required, loss_ws.allocated);
                                }
                            }
                        }

                        if (fit)
                            fit->clear_outside(tile_grad);

                        // ISP backward for controller params
                        {
                            LFS_VRAM_SCOPE("train.ppisp_controller.backward");
                            LOG_VRAM_DIFF("train.ppisp_controller.backward");
                            auto ctrl_grad = ppisp_->backward_with_controller_params(ppisp_input, tile_grad, pred, ppisp_cam_idx);
                            ppisp_controller_pool_->backward(ppisp_cam_idx, ctrl_grad);
                        }

                        nvtxRangePop(); // controller_phase
        return {};
    }
} // namespace lfs::training
