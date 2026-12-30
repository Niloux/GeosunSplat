/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "trainer_step_internal.hpp"
#include "rasterization/gsplat/GutProfile.h"

namespace geosun::splat::training {
    using namespace trainer_detail;
    bool Trainer::morton_reorder_due(const int iter) const {
        if (!morton::should_reorder(
                iter,
                params_.optimization.morton_reorder_interval,
                params_.optimization.stop_refine)) {
            return false;
        }
        // Skip redundant scheduled reorder only when a reorder already ran at or after
        // the most recent refine (zero topology churn since last_morton_iter_).
        if (last_morton_iter_ > 0 && last_morton_iter_ >= last_refine_iter_ &&
            iter > last_morton_iter_) {
            return false;
        }
        return true;
    }

    void Trainer::maybe_morton_reorder(const int iter, const bool after_refine) {
        if (after_refine) {
            last_refine_iter_ = iter;
        }
        if (!strategy_ || params_.optimization.morton_reorder_interval == 0) {
            return;
        }
        auto& model = strategy_->get_model();
        const size_t n = model.active_trainable_count();
        const bool scheduled = morton_reorder_due(iter);
        const bool growth_due = after_refine && morton::should_reorder_after_refine(
            iter, params_.optimization.morton_reorder_interval, params_.optimization.stop_refine,
            n, last_morton_size_, static_cast<size_t>(std::max(0, params_.optimization.max_cap)));
        const size_t configured_interval = params_.optimization.morton_reorder_interval;
        const size_t min_cadence =
            (configured_interval > 1000u) ? configured_interval : std::min<size_t>(configured_interval, 100u);
        const bool refine_cadence_due =
            after_refine &&
            n >= morton::kGrowthMortonMinSplats &&
            static_cast<size_t>(iter) <= params_.optimization.stop_refine &&
            (last_morton_iter_ <= 0 ||
             (iter > last_morton_iter_ &&
              static_cast<size_t>(iter - last_morton_iter_) >= min_cadence));
        if (!scheduled && !growth_due && !refine_cadence_due) {
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        record_timing_morton_start();
        core::SplatData::ScopedFrozenTailDetach tail_guard(&model);
        const auto res = morton::apply_morton_reorder(
            model, &strategy_->get_optimizer(), nullptr,
            [this](const morton::RowVisitor& visit) { strategy_->for_each_gaussian_row(visit); });
        record_timing_morton_end(res.applied);
        if (res.applied) {
            last_step_did_densify_ = true;
            sparse_row_reset_.invalidate();
            last_morton_size_ = n;
            last_morton_iter_ = iter;
            if (gsplat_lfs::gut_profile_enabled()) {
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - t0)
                                      .count();
                LOG_INFO("[MORTON_REORDER iter={} n={} after_refine={} ms={:.1f}]",
                         iter, n, after_refine ? 1 : 0, ms);
            }
        }
    }

    std::optional<TrainingCropBoxGeometry> Trainer::current_cropbox() const {
        return scene_ ? resolve_training_cropbox_geom(*scene_) : std::nullopt;
    }

    void Trainer::refresh_cropbox_snapshot() {
        cropbox_ = current_cropbox();
    }

    std::optional<TrainingCropBoxGeometry> Trainer::export_cropbox() const {
        if (!getParams().optimization.crop_to_cropbox)
            return std::nullopt;
        return current_cropbox();
    }

    namespace {
        // Reuses a row buffer across steps; it only grows.
        geosun::splat::core::Tensor bool_rows(geosun::splat::core::Tensor& buffer, const size_t n) {
            if (!buffer.is_valid() || buffer.numel() < n) {
                buffer = geosun::splat::core::Tensor::empty(
                    {std::max<size_t>(n, buffer.is_valid() ? buffer.numel() * 5 / 4 : 0)},
                    geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Bool);
            }
            return buffer.slice(0, 0, n);
        }

        const bool* deleted_rows(const geosun::splat::core::SplatData& model) {
            const auto& deleted = model.deleted();
            return deleted.is_valid() && deleted.numel() == static_cast<size_t>(model.size())
                       ? deleted.ptr<bool>()
                       : nullptr;
        }
    } // namespace

    void Trainer::prefetch_corner_wedges_async(const geosun::splat::core::Camera& camera,
                                               const geosun::splat::core::Tensor& photo) {
        if (!corner_wedge_stream_ || camera.has_alpha() || !photo.is_valid() ||
            photo.device() != geosun::splat::core::Device::CUDA || photo.ndim() != 3) {
            return;
        }
        const int height = static_cast<int>(photo.shape()[1]);
        const int width = static_cast<int>(photo.shape()[2]);
        const auto it = corner_wedges_.find(camera.uid());
        if (it != corner_wedges_.end() && it->second.height == height && it->second.width == width) {
            return;
        }
        try {
            launch_corner_wedges_probe_async(photo, camera.uid(), corner_wedge_stream_, corner_wedge_probe_);
        } catch (const geosun::splat::Exception& e) {
            corner_wedge_probe_.sync_and_discard();
            const auto code = e.error().code();
            if (code == geosun::splat::ErrorCode::DeviceLost || code == geosun::splat::ErrorCode::Unavailable) {
                throw;
            }
            LOG_DEBUG("Async corner-wedge prefetch skipped for camera {}: {}", camera.uid(), e.what());
        } catch (const std::exception& e) {
            // Defer transient OOM / allocation failure to find_corner_wedges() inside train_step()'s
            // OOM recovery path instead of aborting the training loop here.
            corner_wedge_probe_.sync_and_discard();
            LOG_DEBUG("Async corner-wedge prefetch skipped for camera {}: {}", camera.uid(), e.what());
        }
    }

    const CornerWedges* Trainer::corner_wedges_of(const geosun::splat::core::Camera& camera, const geosun::splat::core::Tensor& photo) {
        if (camera.has_alpha())
            return nullptr;
        const int height = static_cast<int>(photo.shape()[1]);
        const int width = static_cast<int>(photo.shape()[2]);
        auto& cached = corner_wedges_[camera.uid()];
        if (cached.height != height || cached.width != width) {
            if (corner_wedge_probe_.in_flight &&
                corner_wedge_probe_.camera_uid == camera.uid() &&
                corner_wedge_probe_.height == height &&
                corner_wedge_probe_.width == width) {
                cached = {
                    .height = height,
                    .width = width,
                    .wedges = finalize_corner_wedges_probe(
                        corner_wedge_probe_, kResampledPhotoReach, training_stream_),
                };
            } else {
                cached = {.height = height, .width = width, .wedges = find_corner_wedges(photo, kResampledPhotoReach)};
            }
        }
        return cached.wedges ? &*cached.wedges : nullptr;
    }

    void Trainer::install_cropbox_view_damping(
        geosun::splat::core::SplatData& model,
        AdamOptimizer& optimizer,
        const geosun::splat::core::Camera& camera) {
        const float scale = params_.optimization.cropbox_lr_scale;
        optimizer.set_cropbox_lr_scale(scale);
        const size_t n = model.active_trainable_count();
        if (!cropbox_ || scale == 1.0f || n == 0) {
            if (optimizer.crop_damping_mask().is_valid())
                optimizer.set_crop_damping_mask({});
            return;
        }
        if (!cropbox_->inverse) {
            const auto& R = camera.R();
            const auto& T = camera.T();
            if (R.is_valid() && T.is_valid() && R.device() == geosun::splat::core::Device::CPU &&
                T.device() == geosun::splat::core::Device::CPU && R.numel() >= 9 && T.numel() >= 3) {
                const auto r_contig = R.is_contiguous() ? R : R.contiguous();
                const auto t_contig = T.is_contiguous() ? T : T.contiguous();
                const float* const r = r_contig.dtype() == geosun::splat::core::DataType::Float32 ? r_contig.ptr<float>() : nullptr;
                const float* const t = t_contig.dtype() == geosun::splat::core::DataType::Float32 ? t_contig.ptr<float>() : nullptr;
                std::vector<float> r_fb, t_fb;
                const float* rp = r;
                const float* tp = t;
                if (!rp) {
                    r_fb = r_contig.to_vector();
                    rp = r_fb.data();
                }
                if (!tp) {
                    t_fb = t_contig.to_vector();
                    tp = t_fb.data();
                }
                const glm::vec3 centre(-(rp[0] * tp[0] + rp[3] * tp[1] + rp[6] * tp[2]),
                                       -(rp[1] * tp[0] + rp[4] * tp[1] + rp[7] * tp[2]),
                                       -(rp[2] * tp[0] + rp[5] * tp[1] + rp[8] * tp[2]));
                const glm::vec3 cam_box = glm::vec3(cropbox_->world_to_cropbox * glm::vec4(centre, 1.0f));
                if (std::isfinite(cam_box.x) && std::isfinite(cam_box.y) && std::isfinite(cam_box.z) &&
                    cam_box.x >= cropbox_->min.x + 1e-4f && cam_box.x <= cropbox_->max.x - 1e-4f &&
                    cam_box.y >= cropbox_->min.y + 1e-4f && cam_box.y <= cropbox_->max.y - 1e-4f &&
                    cam_box.z >= cropbox_->min.z + 1e-4f && cam_box.z <= cropbox_->max.z - 1e-4f) {
                    if (optimizer.crop_damping_mask().is_valid())
                        optimizer.set_crop_damping_mask({});
                    return;
                }
            }
        }
        const auto means = model.get_means().contiguous();
        const auto scales = model.scaling_raw().contiguous();
        auto rejected = bool_rows(cropbox_view_reject_, n);
        geosun::splat::training::kernels::launch_roi_view_reject_mask(
            means.ptr<float>(), scales.ptr<float>(), n, cropbox_->model_to_cropbox, cropbox_->world_to_cropbox,
            camera.cam_position_ptr(), cropbox_->min, cropbox_->max, cropbox_->inverse,
            deleted_rows(model), rejected.ptr<bool>(), geosun::splat::core::getCurrentCUDAStream());
        optimizer.set_crop_damping_mask(rejected);
    }

    geosun::splat::Status Trainer::crop_to_training_cropbox() {
        refresh_cropbox_snapshot();
        if (!cropbox_ || !strategy_) {
            LOG_WARN("--crop: the training model has no active crop box or polygon, nothing is removed");
            return {};
        }
        // Removing rows rebuilds each per-splat buffer beside the old one; a
        // model grown to the VRAM limit needs the idle rasterizer memory back.
        resize_rasterizer_arena_at_boundary("B3 crop", true);
        geosun::splat::core::Tensor::trim_memory_pool();
        std::unique_lock render_lock(render_mutex_);
        std::unique_lock model_lock(model_access_mutex_);
        waitForModelReaders();
        auto& model = strategy_->get_model();
        core::SplatData::ScopedFrozenTailDetach tail_guard(&model);
        auto& optimizer = strategy_->get_optimizer();
        optimizer.flush_lazy_steps();
        if (model.size() == 0)
            return {};
        const auto before = model.visible_count();
        const auto outside = training_cropbox_crop_mask(model, *cropbox_);
        LFS_ASSERT_MSG(outside && outside->numel() == model.size(), "crop selection must cover every splat");
        // Removed through the strategy so the optimizer state shrinks with the model and the project stays resumable.
        if (outside->sum_scalar() > 0) {
            struct CropMutationGuard {
                CropMutationGuard() { mark_live_model_mutation_lock_held(true); }
                ~CropMutationGuard() { mark_live_model_mutation_lock_held(false); }
                CropMutationGuard(const CropMutationGuard&) = delete;
                CropMutationGuard& operator=(const CropMutationGuard&) = delete;
            } mutation_guard;
            ++mutation_epoch_;
            sparse_row_reset_.invalidate();
            strategy_->remove_gaussians(*outside);
            strategy_->get_model().refresh_deleted_count();
            recordParamsReady();
        }
        // MCMC soft-deletes removed splats, so count the live ones.
        LOG_INFO("Cropped the trained model to its crop box: {} of {} splats kept",
                 strategy_->get_model().visible_count(), before);
        return {};
    }

    bool Trainer::cropbox_contains_camera(const geosun::splat::core::Camera& camera) const {
        if (!cropbox_)
            return false;
        const auto& R = camera.R();
        const auto& T = camera.T();
        if (!R.is_valid() || !T.is_valid() || R.device() != geosun::splat::core::Device::CPU ||
            T.device() != geosun::splat::core::Device::CPU || R.numel() < 9 || T.numel() < 3)
            return false;
        const auto r_contig = R.is_contiguous() ? R : R.contiguous();
        const auto t_contig = T.is_contiguous() ? T : T.contiguous();
        std::vector<float> r_fb, t_fb;
        const float* rp = r_contig.dtype() == geosun::splat::core::DataType::Float32 ? r_contig.ptr<float>() : nullptr;
        const float* tp = t_contig.dtype() == geosun::splat::core::DataType::Float32 ? t_contig.ptr<float>() : nullptr;
        if (!rp) {
            r_fb = r_contig.to_vector();
            rp = r_fb.data();
        }
        if (!tp) {
            t_fb = t_contig.to_vector();
            tp = t_fb.data();
        }
        // World-to-camera [R | t]: the camera sits at -R^T t.
        const glm::vec3 centre(-(rp[0] * tp[0] + rp[3] * tp[1] + rp[6] * tp[2]),
                               -(rp[1] * tp[0] + rp[4] * tp[1] + rp[7] * tp[2]),
                               -(rp[2] * tp[0] + rp[5] * tp[1] + rp[8] * tp[2]));
        return training_crop_region_contains(*cropbox_, glm::vec3(cropbox_->world_to_cropbox * glm::vec4(centre, 1.0f)));
    }

    void Trainer::install_cropbox_score_damping(
        geosun::splat::core::SplatData& model,
        AdamOptimizer& optimizer) {
        const float scale = params_.optimization.cropbox_lr_scale;
        const float growth_inside = params_.optimization.cropbox_growth_inside;
        optimizer.set_cropbox_lr_scale(scale);
        const size_t n = model.active_trainable_count();
        if (!cropbox_ || n == 0 || !train_dataset_) {
            optimizer.set_crop_score_mask({});
            optimizer.set_crop_roi_rows({}, growth_inside);
            return;
        }
        const auto& cameras = train_dataset_->get_cameras();
        if (cameras.empty()) {
            optimizer.set_crop_score_mask({});
            optimizer.set_crop_roi_rows({}, growth_inside);
            return;
        }
        const glm::mat4& w2b = cropbox_->world_to_cropbox;
        if (!cropbox_centres_valid_ ||
            !cropbox_camera_centres_.is_valid() ||
            cropbox_centres_dataset_ != train_dataset_.get() ||
            cropbox_centres_cam_count_ != cameras.size() ||
            cropbox_centres_w2b_ != w2b) {
            // Up to 256 evenly spaced training cameras bound the per-splat test;
            // rebuild only when the camera set or cropbox transform changes.
            constexpr size_t kMaxCameras = 256;
            const size_t stride = std::max<size_t>(1, (cameras.size() + kMaxCameras - 1) / kMaxCameras);
            std::vector<geosun::splat::core::Tensor> centres;
            centres.reserve(std::min(cameras.size(), kMaxCameras));
            for (size_t i = 0; i < cameras.size(); i += stride)
                centres.push_back(cameras[i]->cam_position().reshape({1, 3}));
            if (centres.empty()) {
                optimizer.set_crop_score_mask({});
                optimizer.set_crop_roi_rows({}, growth_inside);
                return;
            }
            const auto rotation_t = geosun::splat::core::Tensor::from_vector(
                {w2b[0][0], w2b[0][1], w2b[0][2], w2b[1][0], w2b[1][1], w2b[1][2], w2b[2][0], w2b[2][1], w2b[2][2]},
                {3, 3}, geosun::splat::core::Device::CUDA);
            const auto translation = geosun::splat::core::Tensor::from_vector(
                {w2b[3][0], w2b[3][1], w2b[3][2]}, {1, 3}, geosun::splat::core::Device::CUDA);
            cropbox_camera_centres_ =
                (geosun::splat::core::Tensor::cat(centres, 0).matmul(rotation_t) + translation).contiguous();
            cropbox_centres_dataset_ = train_dataset_.get();
            cropbox_centres_cam_count_ = cameras.size();
            cropbox_centres_w2b_ = w2b;
            cropbox_centres_valid_ = true;
        }
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        cropbox_camera_centres_.sync_to_stream(stream);
        const auto means = model.get_means().contiguous();
        const auto scales = model.scaling_raw().contiguous();
        auto rejected = bool_rows(cropbox_score_reject_, n);
        auto in_roi = bool_rows(cropbox_roi_rows_, n);
        geosun::splat::training::kernels::launch_roi_relevance_reject_mask(
            means.ptr<float>(), scales.ptr<float>(), n, cropbox_->model_to_cropbox, cropbox_camera_centres_.ptr<float>(),
            static_cast<int>(cropbox_camera_centres_.size(0)), cropbox_->min, cropbox_->max,
            cropbox_->inverse, deleted_rows(model), rejected.ptr<bool>(), in_roi.ptr<bool>(),
            stream);
        optimizer.set_crop_score_mask(scale == 1.0f ? geosun::splat::core::Tensor{} : rejected);
        optimizer.set_crop_roi_rows(growth_inside > 0.0f ? in_roi : geosun::splat::core::Tensor{}, growth_inside);
    }

    void Trainer::execute_step_roi_and_wedges(TrainStepContext& ctx) {
        const int iter = ctx.iter;
        auto* cam = ctx.cam;
        const auto& step_params = ctx.step_params();
        auto& gaussian_optimizer = *ctx.gaussian_optimizer;
        const auto& source_gt = ctx.source_gt;
        const auto& output = ctx.output;
        const auto& gsplat_ctx = ctx.gsplat_ctx;
        const bool update_gaussians_this_iter = ctx.update_gaussians_this_iter;
        const bool refining_this_step = ctx.refining_this_step;
        const bool morton_due = ctx.morton_due;
        const bool roi_surface_weights = cropbox_ &&
                                         params_.optimization.cropbox_loss_weight < 1.0f &&
                                         cropbox_contains_camera(*cam);
        auto& color_variance = ctx.color_variance;

                    geosun::splat::core::Tensor roi_weight;
                    geosun::splat::core::Tensor opacity_roi_weight;
                    geosun::splat::core::Tensor roi_report_weight;
                    const bool dense_reg_needs_dense_grad =
                        strategy_ && !strategy_->regularize_rendered_only() &&
                        (step_params.scale_reg_at(iter) > 0.0f || step_params.opacity_reg > 0.0f);
                    const bool fuse_gut_shN = update_gaussians_this_iter && strategy_ &&
                                              iter < static_cast<int>(step_params.iterations) &&
                                              !refining_this_step && !morton_due &&
                                              !dense_reg_needs_dense_grad;
                    if (strategy_ && fuse_gut_shN)
                        install_cropbox_view_damping(strategy_->get_model(), gaussian_optimizer, *cam);
                    const bool roi_loss_weighting = cropbox_ && step_params.cropbox_loss_weight < 1.0f;
                    const bool roi_loss_report =
                        !appearance_settlement_active_ && cropbox_ && is_loss_readback_iteration(iter);
                    const auto* const wedges = corner_wedges_of(*cam, source_gt);
                    const int wedge_x0 = gsplat_ctx ? gsplat_ctx->render_tile_x_offset : 0;
                    const int wedge_y0 = gsplat_ctx ? gsplat_ctx->render_tile_y_offset : 0;
                    bool wedges_applied_in_roi = false;
                    if (roi_loss_weighting || roi_loss_report) {
                        LFS_ASSERT_MSG(
                            output.width > 0 && output.height > 0,
                            "ROI loss weighting requires positive render dimensions");
                        const geosun::splat::core::TensorShape roi_shape{
                            static_cast<size_t>(output.height),
                            static_cast<size_t>(output.width)};
                        const cudaStream_t roi_stream = output.image.stream();

                        cam->sync_pose_to_stream(roi_stream);
                        const auto [fx, fy, cx, cy] = cam->get_intrinsics();
                        // Lens-distorted, fisheye and panoramic GUT cameras weight the pixels
                        // through their real rays; plain pinholes use the closed form.
                        const float* roi_rays = nullptr;
                        if (gsplat_ctx && (gsplat_ctx->camera_model != ::CameraModelType::PINHOLE ||
                                           gsplat_ctx->radial_ptr || gsplat_ctx->tangential_ptr ||
                                           gsplat_ctx->thin_prism_ptr)) {
                            if (gsplat_ctx->camera_rays.is_valid()) {
                                roi_rays = gsplat_ctx->camera_rays.ptr<float>();
                            } else {
                                const geosun::splat::core::TensorShape rays_shape{
                                    static_cast<size_t>(output.height), static_cast<size_t>(output.width), 3};
                                if (!roi_camera_rays_.is_valid() || roi_camera_rays_.shape() != rays_shape)
                                    roi_camera_rays_ = geosun::splat::core::Tensor::empty(rays_shape, geosun::splat::core::Device::CUDA);
                                gsplat_lfs::geometry_camera_rays(
                                    roi_camera_rays_.ptr<float>(), output.width, output.height, gsplat_ctx->K_ptr,
                                    gsplat_ctx->camera_model, gsplat_ctx->radial_ptr, gsplat_ctx->tangential_ptr,
                                    gsplat_ctx->thin_prism_ptr, roi_stream);
                                roi_rays = roi_camera_rays_.ptr<float>();
                            }
                        }
                        const bool roi_surface = roi_surface_weights && output.depth.is_valid() &&
                                                 output.alpha.is_valid() &&
                                                 output.depth.numel() == roi_shape.elements() &&
                                                 output.alpha.numel() == roi_shape.elements();
                        geosun::splat::core::Tensor roi_surface_depth, roi_surface_alpha;
                        if (roi_surface) {
                            roi_surface_depth = output.depth.contiguous();
                            roi_surface_alpha = output.alpha.contiguous();
                            geosun::splat::core::pin_operands({&roi_surface_depth, &roi_surface_alpha});
                        }
                        const bool keep_unrendered_in_roi =
                            !cropbox_->inverse &&
                            step_params.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore &&
                            (cam->has_mask() || (step_params.use_alpha_as_mask && cam->has_alpha()));
                        const uint8_t* unrendered_solid_u8 = nullptr;
                        const float* unrendered_solid_f32 = nullptr;
                        bool solid_mask_is_band = false;
                        geosun::splat::core::Tensor roi_solid_mask_contig;
                        const bool want_authored_band_mask =
                            !cropbox_->inverse &&
                            step_params.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore &&
                            mask_solid_band_authored_;
                        if (want_authored_band_mask) {
                            geosun::splat::core::Tensor raw_band_mask;
                            if (ctx.skybox_mask && ctx.skybox_mask->mask.is_valid() &&
                                ctx.skybox_mask->mask.numel() > 0 &&
                                ctx.skybox_mask->mask.device() == geosun::splat::core::Device::CUDA) {
                                raw_band_mask = ctx.skybox_mask->mask;
                            } else if (!composite_target_alpha_ && pipelined_mask_.is_valid() &&
                                       pipelined_mask_.numel() > 0 &&
                                       pipelined_mask_.device() == geosun::splat::core::Device::CUDA) {
                                raw_band_mask = pipelined_mask_;
                            } else if (cam->has_mask() || (step_params.use_alpha_as_mask && cam->has_alpha())) {
                                raw_band_mask = cam->load_and_get_mask(
                                    params_.dataset.resize_factor,
                                    params_.dataset.max_width,
                                    step_params.invert_masks,
                                    step_params.mask_threshold,
                                    step_params.use_alpha_as_mask,
                                    /*preserve_band_values=*/true);
                            }
                            if (raw_band_mask.is_valid() && raw_band_mask.numel() > 0 &&
                                raw_band_mask.device() == geosun::splat::core::Device::CUDA) {
                                geosun::splat::core::Tensor m2d =
                                    (raw_band_mask.ndim() == 3 && raw_band_mask.shape()[0] == 1)
                                        ? raw_band_mask.squeeze(0)
                                        : raw_band_mask;
                                if (m2d.ndim() == 2 && m2d.shape() == roi_shape) {
                                    roi_solid_mask_contig = m2d.is_contiguous() ? m2d : m2d.contiguous();
                                    roi_solid_mask_contig.sync_to_stream(roi_stream);
                                    if (roi_solid_mask_contig.dtype() == geosun::splat::core::DataType::Float32) {
                                        unrendered_solid_f32 = roi_solid_mask_contig.ptr<float>();
                                        solid_mask_is_band = true;
                                    } else if (roi_solid_mask_contig.dtype() == geosun::splat::core::DataType::UInt8 ||
                                               roi_solid_mask_contig.dtype() == geosun::splat::core::DataType::Bool) {
                                        unrendered_solid_u8 = roi_solid_mask_contig.ptr<uint8_t>();
                                        solid_mask_is_band = true;
                                    }
                                }
                            }
                        }
                        const auto launch_roi_map = [&](const float outside_weight,
                                                        geosun::splat::core::Tensor& map,
                                                        geosun::splat::core::Tensor* map_zero_outside = nullptr,
                                                        geosun::splat::core::Tensor* map_wedges_only = nullptr) {
                            if (!map.is_valid() || map.shape() != roi_shape)
                                map = geosun::splat::core::Tensor::empty(roi_shape, geosun::splat::core::Device::CUDA,
                                                               geosun::splat::core::DataType::Float32);
                            if (map.stream() != roi_stream)
                                map.set_stream(roi_stream);
                            float* zero_ptr = nullptr;
                            if (map_zero_outside != nullptr) {
                                if (!map_zero_outside->is_valid() || map_zero_outside->shape() != roi_shape)
                                    *map_zero_outside = geosun::splat::core::Tensor::empty(
                                        roi_shape, geosun::splat::core::Device::CUDA,
                                        geosun::splat::core::DataType::Float32);
                                if (map_zero_outside->stream() != roi_stream)
                                    map_zero_outside->set_stream(roi_stream);
                                zero_ptr = map_zero_outside->ptr<float>();
                            }
                            float* wedges_only_ptr = nullptr;
                            if (map_wedges_only != nullptr && wedges != nullptr) {
                                if (!map_wedges_only->is_valid() || map_wedges_only->shape() != roi_shape)
                                    *map_wedges_only = geosun::splat::core::Tensor::empty(
                                        roi_shape, geosun::splat::core::Device::CUDA,
                                        geosun::splat::core::DataType::Float32);
                                if (map_wedges_only->stream() != roi_stream)
                                    map_wedges_only->set_stream(roi_stream);
                                wedges_only_ptr = map_wedges_only->ptr<float>();
                            }
                            geosun::splat::training::kernels::EdgeRuns<const int> wedge_runs{};
                            int wedge_full_h = 0;
                            int wedge_full_w = 0;
                            if (wedges != nullptr) {
                                for (const auto* r : {&wedges->left, &wedges->right, &wedges->top, &wedges->bottom})
                                    r->sync_to_stream(roi_stream);
                                wedge_runs = {
                                    .left = wedges->left.ptr<int>(),
                                    .right = wedges->right.ptr<int>(),
                                    .top = wedges->top.ptr<int>(),
                                    .bottom = wedges->bottom.ptr<int>(),
                                };
                                wedge_full_h = wedges->height;
                                wedge_full_w = wedges->width;
                            }
                            geosun::splat::training::kernels::launch_roi_weight_map(
                                cam->world_view_transform_ptr(),
                                cam->cam_position_ptr(),
                                fx,
                                fy,
                                cx,
                                cy,
                                output.width,
                                output.height,
                                cropbox_->world_to_cropbox,
                                cropbox_->min,
                                cropbox_->max,
                                cropbox_->inverse,
                                outside_weight,
                                roi_rays,
                                roi_surface ? roi_surface_depth.ptr<float>() : nullptr,
                                roi_surface ? roi_surface_alpha.ptr<float>() : nullptr,
                                map.ptr<float>(),
                                roi_stream,
                                keep_unrendered_in_roi,
                                unrendered_solid_u8,
                                unrendered_solid_f32,
                                solid_mask_is_band,
                                zero_ptr,
                                wedge_runs,
                                wedge_full_h,
                                wedge_full_w,
                                wedge_x0,
                                wedge_y0,
                                wedges_only_ptr);
                            const cudaStream_t cur_stream = geosun::splat::core::getCurrentCUDAStream();
                            map.sync_to_stream(cur_stream);
                            if (map_zero_outside != nullptr)
                                map_zero_outside->sync_to_stream(cur_stream);
                            if (wedges_only_ptr != nullptr)
                                map_wedges_only->sync_to_stream(cur_stream);
                        };
                        const bool roi_surface_applied = roi_loss_weighting && roi_surface;
                        if (roi_loss_weighting) {
                            const bool fuse_report = roi_loss_report && step_params.cropbox_loss_weight != 0.0f;
                            const bool need_wedges_only = (wedges != nullptr) && roi_surface_applied;
                            launch_roi_map(step_params.cropbox_loss_weight, roi_weight_map_,
                                           fuse_report ? &roi_report_weight_map_ : nullptr,
                                           need_wedges_only ? &corner_wedge_weight_map_ : nullptr);
                            roi_weight = roi_weight_map_;
                            // When camera is inside the CropBox (roi_surface), low-alpha sky pixels
                            // would otherwise drop to cropbox_loss_weight; keep full opacity penalty there
                            // (still excluding corner wedges if present).
                            if (!roi_surface_applied)
                                opacity_roi_weight = roi_weight;
                            else if (need_wedges_only)
                                opacity_roi_weight = corner_wedge_weight_map_;
                            // Color variance weights its pixels like the photometric loss.
                            if (color_variance.weight > 0.0f)
                                color_variance.pixel_weight = roi_weight;
                            if (roi_loss_report) {
                                roi_report_weight = fuse_report ? roi_report_weight_map_ : roi_weight;
                            }
                            wedges_applied_in_roi = (wedges != nullptr);
                        } else if (roi_loss_report) {
                            const bool need_wedges_only = (wedges != nullptr);
                            launch_roi_map(0.0f, roi_report_weight_map_, nullptr,
                                           need_wedges_only ? &corner_wedge_weight_map_ : nullptr);
                            roi_report_weight = roi_report_weight_map_;
                            if (need_wedges_only) {
                                roi_weight = corner_wedge_weight_map_;
                                opacity_roi_weight = corner_wedge_weight_map_;
                                if (color_variance.weight > 0.0f)
                                    color_variance.pixel_weight = roi_weight;
                                wedges_applied_in_roi = true;
                            }
                        }
                    }
                    if (wedges != nullptr && !wedges_applied_in_roi) {
                        const auto outside_wedges = corner_wedge_weight(*wedges, wedge_x0, wedge_y0, output.width, output.height);
                        roi_weight = roi_weight.is_valid() ? roi_weight * outside_wedges : outside_wedges;
                        opacity_roi_weight = opacity_roi_weight.is_valid()
                                                 ? opacity_roi_weight * outside_wedges
                                                 : outside_wedges;
                        if (roi_report_weight.is_valid())
                            roi_report_weight = roi_report_weight * outside_wedges;
                        if (color_variance.weight > 0.0f)
                            color_variance.pixel_weight = roi_weight;
                    }

        ctx.roi_weight = std::move(roi_weight);
        ctx.opacity_roi_weight = std::move(opacity_roi_weight);
        ctx.roi_report_weight = std::move(roi_report_weight);
        ctx.fuse_gut_shN = fuse_gut_shN;
    }

    geosun::splat::Result<void> Trainer::execute_step_regularize_and_commit(TrainStepContext& ctx) {
        const int iter = ctx.iter;
        auto* cam = ctx.cam;
        const auto& step_params = ctx.step_params();
        auto& gaussian_optimizer = *ctx.gaussian_optimizer;
        const auto& stop_token = ctx.stop_token;
        auto& current_phase = *ctx.current_phase;
        auto& persistent_commit = *ctx.persistent_commit;
        auto& refine_undone = *ctx.refine_undone;
        auto& loss_tensor_gpu = loss_accumulator_;
        auto& loss_breakdown = ctx.loss_breakdown;
        auto& r_output = ctx.r_output;
        const bool update_gaussians_this_iter = ctx.update_gaussians_this_iter;
        const bool refining_this_step = ctx.refining_this_step;
        const bool morton_due = ctx.morton_due;
        const bool has_segment_sky_mask = ctx.has_segment_sky_mask;
        const bool normal_supervision_started = ctx.normal_supervision_started;
        const float gut_visible_opacity_weight = ctx.gut_visible_opacity_weight;
        const float gut_sky_nullspace_weight = ctx.gut_sky_nullspace_weight;
        const bool skybox_grad_accumulated = ctx.skybox_grad_accumulated;
        const bool gut_rendered_only = ctx.gut_rendered_only;
        auto& gut_view_compensation = ctx.gut_view_compensation;
        const auto& gut_sky_nullspace_eligible = ctx.gut_sky_nullspace_eligible;
        const auto& blend_peak_rows = ctx.blend_peak_rows;
        auto& color_variance = ctx.color_variance;
        const auto& reported_image_loss = ctx.reported_image_loss;
        const auto& region_image_loss = ctx.region_image_loss;
        auto& fused_scale_reg_loss_gpu = ctx.fused_scale_reg_loss_gpu;
        auto& fused_erank_reg_loss_gpu = ctx.fused_erank_reg_loss_gpu;
        auto& fused_dc_reg_loss_gpu = ctx.fused_dc_reg_loss_gpu;
        geosun::splat::core::Tensor fused_opacity_reg_loss_gpu;
        bool gut_reg_folded_this_step = false;
        const auto accum_term = [&ctx](geosun::splat::core::Tensor& dst, const geosun::splat::core::Tensor& src) {
            ctx.accum_term(dst, src);
        };

                {
                    // Normal phase: regularization losses + optimizer steps for all components
                    const bool need_loss_readback = !appearance_settlement_active_ && is_loss_readback_iteration(iter);

                    if (need_loss_readback && color_variance.loss.is_valid()) {
                        loss_tensor_gpu = loss_tensor_gpu + color_variance.loss;
                        accum_term(loss_breakdown.color_var, color_variance.loss);
                    }

                    if (update_gaussians_this_iter && !gut_rendered_only && step_params.scale_reg_at(iter) > 0.0f) {
                        nvtxRangePush("compute_scale_reg_loss");
                        auto scale_loss_result = compute_scale_reg_loss(strategy_->get_model(), gaussian_optimizer, step_params, iter);
                        if (!scale_loss_result) {
                            return geosun::splat::Status::failure(geosun::splat::from_legacy_expected<StepDisposition>(
                                       std::unexpected(scale_loss_result.error()),
                                       geosun::splat::LegacyErrorContext{
                                           .code = geosun::splat::ErrorCode::Internal,
                                           .domain = geosun::splat::ErrorDomain::Training,
                                           .operation = "scale regularization loss",
                                           .source = LFS_SOURCE_SITE_CURRENT(),
                                       })
                                .error());
                        }
                        if (need_loss_readback) {
                            loss_tensor_gpu = loss_tensor_gpu + *scale_loss_result;
                            accum_term(loss_breakdown.scale_reg, *scale_loss_result);
                        }
                        nvtxRangePop();
                    }
                    const bool fuse_gut_shN_step = update_gaussians_this_iter && strategy_ &&
                                                   !refining_this_step && !morton_due;
                    {
                        // GUT's backward leaves plain optimizer gradients: add the per-splat terms FastGS fuses.
                        auto& model = strategy_->get_model();
                        const int n = static_cast<int>(model.active_trainable_count());
                        const size_t total_n = static_cast<size_t>(model.size());
                        if ((gut_visible_opacity_weight > 0.0f || gut_sky_nullspace_weight > 0.0f) && n > 0) {
                            // Read the combined view coverage before MRNF folds and clears it.
                            const auto* coverage = model.densification_rows(n).weight;
                            const float img_w = static_cast<float>(cam->image_width());
                            const float img_h = static_cast<float>(cam->image_height());
                            const float inv_image_area =
                                (img_w > 0.0f && img_h > 0.0f) ? (1.0f / (img_w * img_h)) : 0.0f;
                            if (coverage && inv_image_area > 0.0f) {
                                const int vis_reg_start = std::max(
                                    1, static_cast<int>(step_params.resolved_total_iterations()) / 20);
                                if (gut_visible_opacity_weight > 0.0f && iter == vis_reg_start + 1)
                                    LOG_INFO("GUT visible opacity regularization active (target weight {:.3g})",
                                             step_params.gut_vis_opacity_entropy_reg);
                                if (gut_sky_nullspace_weight > 0.0f && iter == vis_reg_start + 1)
                                    LOG_INFO("GUT sky-nullspace regularization active (target weight {:.3g})",
                                             step_params.sky_nullspace_reg);
                                const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
                                model.opacity_raw().sync_to_stream(stream);
                                model._densification_info.sync_to_stream(stream);
                                if (gut_view_compensation.is_valid())
                                    gut_view_compensation.sync_to_stream(stream);
                                kernels::GutSkyNullspaceRegularization sky_reg;
                                if (gut_sky_nullspace_weight > 0.0f && model.means().is_valid() &&
                                    model.sh0().is_valid() && cam->cam_position().is_valid()) {
                                    auto& sh0 = model.sh0();
                                    model.means().sync_to_stream(stream);
                                    sh0.sync_to_stream(stream);
                                    cam->cam_position().sync_to_stream(stream);
                                    skybox_->values().sync_to_stream(stream);
                                    const uint8_t* eligible_ptr = nullptr;
                                    if (gut_sky_nullspace_eligible.is_valid() &&
                                        gut_sky_nullspace_eligible.numel() == static_cast<size_t>(n)) {
                                        gut_sky_nullspace_eligible.sync_to_stream(stream);
                                        eligible_ptr = gut_sky_nullspace_eligible.ptr<uint8_t>();
                                    }
                                    const uint8_t* support_ptr = nullptr;
                                    const auto& sky_support = skybox_->sky_support();
                                    if (sky_support.is_valid() && sky_support.device() == geosun::splat::core::Device::CUDA &&
                                        sky_support.dtype() == geosun::splat::core::DataType::UInt8 &&
                                        sky_support.is_contiguous() &&
                                        sky_support.numel() ==
                                            static_cast<size_t>(kernels::kBackgroundShSkySupportElBins) *
                                                static_cast<size_t>(kernels::kBackgroundShSkySupportAzBins)) {
                                        sky_support.sync_to_stream(stream);
                                        support_ptr = sky_support.ptr<uint8_t>();
                                    }
                                    const auto& sky_up = skybox_->up_axis();
                                    const auto sky_e1 = skybox_->sky_frame_e1();
                                    const auto sky_e2 = skybox_->sky_frame_e2();
                                    const bool use_cube = skybox_->cubemap_res() > 0 &&
                                                          !skybox_->is_closed_black() &&
                                                          skybox_->cubemap_values().is_valid();
                                    const float* cubemap_ptr = nullptr;
                                    int cubemap_res = 0;
                                    if (use_cube) {
                                        skybox_->cubemap_values().sync_to_stream(stream);
                                        cubemap_ptr = skybox_->cubemap_values().ptr<float>();
                                        cubemap_res = skybox_->cubemap_res();
                                    }
                                    sky_reg = {
                                        .means = model.means().ptr<float>(),
                                        .sh0 = sh0.ptr<float>(),
                                        .sh0_stride = static_cast<int>(sh0.numel() / sh0.shape()[0]),
                                        .cam_position = cam->cam_position_ptr(),
                                        .sky_sh_coeffs = skybox_->values().ptr<float>(),
                                        .sky_sh_degree = skybox_->degree(),
                                        .sky_cubemap = cubemap_ptr,
                                        .sky_cubemap_res = cubemap_res,
                                        .sky_up_x = sky_up[0],
                                        .sky_up_y = sky_up[1],
                                        .sky_up_z = sky_up[2],
                                        .weight = gut_sky_nullspace_weight,
                                        .eligible_mask = eligible_ptr,
                                        .sky_support = support_ptr,
                                        .sky_e1_x = sky_e1[0],
                                        .sky_e1_y = sky_e1[1],
                                        .sky_e1_z = sky_e1[2],
                                        .sky_e2_x = sky_e2[0],
                                        .sky_e2_y = sky_e2[1],
                                        .sky_e2_z = sky_e2[2],
                                        .linear_opacity_grad = has_segment_sky_mask && eligible_ptr != nullptr,
                                    };
                                }
                                const int32_t* vis_gids_ptr = nullptr;
                                size_t vis_gids_count = 0;
                                bool skip_empty_vis = false;
                                if (r_output.has_vis_gids && r_output.vis_gids_model_size == total_n) {
                                    if (r_output.vis_gids.is_valid() && r_output.vis_gids.numel() > 0) {
                                        r_output.vis_gids.sync_to_stream(stream);
                                        vis_gids_ptr = r_output.vis_gids.ptr<int32_t>();
                                        vis_gids_count = r_output.vis_gids.numel();
                                    } else {
                                        skip_empty_vis = true;
                                    }
                                }
                                if (!skip_empty_vis) {
                                    const bool has_compact_geom =
                                        gaussian_optimizer.has_compact_geom_grads(static_cast<size_t>(n));
                                    const bool use_compact_opac =
                                        has_compact_geom &&
                                        vis_gids_ptr != nullptr &&
                                        vis_gids_ptr == gaussian_optimizer.compact_geom_grads().vis_gids &&
                                        vis_gids_count == gaussian_optimizer.compact_geom_grads().nnz;
                                    if (has_compact_geom && !use_compact_opac) {
                                        throw std::logic_error(
                                            "Trainer: visible opacity regularization vis_gids mismatch while compact AoS geometry grads are bound");
                                    }
                                    float* opacity_grad_ptr = nullptr;
                                    int opacity_grad_stride = 1;
                                    geosun::splat::core::Tensor* dense_opac_grad = nullptr;
                                    if (use_compact_opac) {
                                        const auto& cg = gaussian_optimizer.compact_geom_grads();
                                        geosun::splat::core::waitForCUDAStream(stream, cg.stream);
                                        opacity_grad_ptr = cg.aos_base + CompactGeomGradBinding::kOpacityOffset;
                                        opacity_grad_stride = CompactGeomGradBinding::kStrideFloats;
                                    } else {
                                        dense_opac_grad = &gaussian_optimizer.get_grad(ParamType::Opacity);
                                        dense_opac_grad->sync_to_stream(stream);
                                        opacity_grad_ptr = dense_opac_grad->ptr<float>();
                                    }
                                    gsplat_lfs::GutProfScope prof_vis_reg(
                                        gsplat_lfs::GutProfStage::OptVisReg, stream);
                                    kernels::launch_gut_visible_opacity_regularization(
                                        model.opacity_raw().ptr<float>(), coverage,
                                        gut_view_compensation.is_valid() ? gut_view_compensation.ptr<float>() : nullptr,
                                        opacity_grad_ptr, n, gut_visible_opacity_weight,
                                        inv_image_area, stream, sky_reg, vis_gids_ptr, vis_gids_count,
                                        opacity_grad_stride);
                                    if (use_compact_opac) {
                                        gaussian_optimizer.note_compact_geom_grad_stream(stream);
                                    } else {
                                        dense_opac_grad->set_stream(stream);
                                    }
                                }
                            }
                        }
                        const float erank_weight = update_gaussians_this_iter ? step_params.erank_reg : 0.0f;
                        const float dc_weight = update_gaussians_this_iter ? step_params.dc_reg : 0.0f;
                        const float log_scale_weight =
                            gut_rendered_only ? step_params.scale_reg_at(iter) * 0.01f / train_frame_scale_ : 0.0f;
                        const float flatten_weight = 0.0f;
                        const float gut_opacity_reg_weight =
                            gut_rendered_only && update_gaussians_this_iter ? step_params.opacity_reg : 0.0f;
                        const bool can_fold_gut_reg =
                            update_gaussians_this_iter &&
                            iter < static_cast<int>(step_params.iterations) &&
                            !refining_this_step && !morton_due;
                        const bool has_gut_reg_weights =
                            erank_weight > 0.0f || dc_weight > 0.0f || log_scale_weight > 0.0f ||
                            flatten_weight > 0.0f || gut_opacity_reg_weight > 0.0f;
                        const bool has_gut_lazy_peak =
                            can_fold_gut_reg && gut_rendered_only &&
                            blend_peak_rows.is_valid() && blend_peak_rows.numel() == static_cast<size_t>(n);
                        if (n > 0 && (has_gut_reg_weights || has_gut_lazy_peak)) {
                            const float* blend_peak = gut_rendered_only ? blend_peak_rows.ptr<float>() : nullptr;
                            const cudaStream_t reg_scalar_stream = geosun::splat::core::getCurrentCUDAStream();
                            const auto device_scalar = [reg_scalar_stream](geosun::splat::core::Tensor& t) -> geosun::splat::core::Tensor {
                                if (!t.is_valid())
                                    t = geosun::splat::core::Tensor::empty({1}, geosun::splat::core::Device::CUDA,
                                                                           geosun::splat::core::DataType::Float32);
                                t.sync_to_stream(reg_scalar_stream);
                                LFS_CUDA_CHECK(cudaMemsetAsync(t.ptr<float>(), 0, sizeof(float), reg_scalar_stream));
                                t.set_stream(reg_scalar_stream);
                                return t;
                            };
                            if (can_fold_gut_reg) {
                                gut_reg_folded_this_step = true;
                                float* scale_loss_ptr = nullptr;
                                float* erank_loss_ptr = nullptr;
                                float* dc_loss_ptr = nullptr;
                                float* opacity_loss_ptr = nullptr;
                                if (need_loss_readback) {
                                    if (log_scale_weight > 0.0f) {
                                        fused_scale_reg_loss_gpu = device_scalar(fused_scale_reg_loss_);
                                        scale_loss_ptr = fused_scale_reg_loss_gpu.ptr<float>();
                                    }
                                    if (erank_weight > 0.0f) {
                                        fused_erank_reg_loss_gpu = device_scalar(fused_erank_reg_loss_);
                                        erank_loss_ptr = fused_erank_reg_loss_gpu.ptr<float>();
                                    }
                                    if (gut_opacity_reg_weight > 0.0f) {
                                        fused_opacity_reg_loss_gpu = device_scalar(fused_opacity_reg_loss_);
                                        opacity_loss_ptr = fused_opacity_reg_loss_gpu.ptr<float>();
                                    }
                                    if (dc_weight > 0.0f && !gaussian_optimizer.fused_sh0_ran_for(iter)) {
                                        fused_dc_reg_loss_gpu = device_scalar(fused_dc_reg_loss_);
                                        dc_loss_ptr = fused_dc_reg_loss_gpu.ptr<float>();
                                    }
                                }
                                gaussian_optimizer.set_gut_regularization({
                                    .blend_peak = blend_peak,
                                    .log_scale_weight = log_scale_weight,
                                    .erank_weight = erank_weight,
                                    .flatten_weight = flatten_weight,
                                    .dc_weight = dc_weight,
                                    .dc_max_rgb = cached_dc_max_rgb_,
                                    .opacity_reg_weight = gut_opacity_reg_weight,
                                    .trust_blend_peak_for_active = gut_rendered_only && (blend_peak != nullptr),
                                    .scale_loss_out = scale_loss_ptr,
                                    .erank_loss_out = erank_loss_ptr,
                                    .dc_loss_out = dc_loss_ptr,
                                    .opacity_loss_out = opacity_loss_ptr});
                            } else {
                                if (log_scale_weight > 0.0f)
                                    fused_scale_reg_loss_gpu = device_scalar(fused_scale_reg_loss_);
                                if (erank_weight > 0.0f)
                                    fused_erank_reg_loss_gpu = device_scalar(fused_erank_reg_loss_);
                                if (dc_weight > 0.0f)
                                    fused_dc_reg_loss_gpu = device_scalar(fused_dc_reg_loss_);
                                if (gut_opacity_reg_weight > 0.0f)
                                    fused_opacity_reg_loss_gpu = device_scalar(fused_opacity_reg_loss_);
                                auto& sh0 = model.sh0();
                                auto& scaling_grad = gaussian_optimizer.get_grad(ParamType::Scaling);
                                const cudaStream_t reg_stream = geosun::splat::core::getCurrentCUDAStream();
                                scaling_grad.sync_to_stream(reg_stream);
                                float* sh0_grad_ptr = nullptr;
                                if (dc_weight > 0.0f) {
                                    auto& sh0_grad = gaussian_optimizer.get_grad(ParamType::Sh0);
                                    sh0_grad.sync_to_stream(reg_stream);
                                    sh0_grad_ptr = sh0_grad.ptr<float>();
                                }
                                float* opacity_grad_ptr = nullptr;
                                const float* opacity_raw_ptr = nullptr;
                                if (gut_opacity_reg_weight > 0.0f) {
                                    auto& opacity_grad = gaussian_optimizer.get_grad(ParamType::Opacity);
                                    model.opacity_raw().sync_to_stream(reg_stream);
                                    opacity_grad.sync_to_stream(reg_stream);
                                    opacity_raw_ptr = model.opacity_raw().ptr<float>();
                                    opacity_grad_ptr = opacity_grad.ptr<float>();
                                }
                                geosun::splat::training::kernels::launch_gut_param_regularization(
                                    model.scaling_raw().ptr<float>(),
                                    scaling_grad.ptr<float>(),
                                    sh0.ptr<float>(),
                                    sh0_grad_ptr,
                                    static_cast<int>(sh0.numel() / sh0.shape()[0]), n,
                                    erank_weight, dc_weight,
                                    erank_weight > 0.0f ? fused_erank_reg_loss_gpu.ptr<float>() : nullptr,
                                    dc_weight > 0.0f ? fused_dc_reg_loss_gpu.ptr<float>() : nullptr,
                                    reg_stream,
                                    kernels::GutShapeRegularization{
                                        .blend_peak = blend_peak,
                                        .log_scale_weight = log_scale_weight,
                                        .scale_loss_out = log_scale_weight > 0.0f ? fused_scale_reg_loss_gpu.ptr<float>() : nullptr,
                                        .dc_max_rgb = cached_dc_max_rgb_,
                                        .opacity_raw = opacity_raw_ptr,
                                        .opacity_grad = opacity_grad_ptr,
                                        .opacity_reg_weight = gut_opacity_reg_weight,
                                        .opacity_loss_out = gut_opacity_reg_weight > 0.0f ? fused_opacity_reg_loss_gpu.ptr<float>() : nullptr});
                                gsplat_lfs::flatten_scale_grad(model.scaling_raw().ptr<float>(), scaling_grad.ptr<float>(),
                                                               n, flatten_weight, reg_stream, blend_peak);
                            }
                        }
                    }

                    if (update_gaussians_this_iter && !gut_rendered_only && step_params.opacity_reg > 0.0f) {
                        nvtxRangePush("compute_opacity_reg_loss");
                        auto opacity_loss_result = compute_opacity_reg_loss(
                            strategy_->get_model(), gaussian_optimizer, step_params);
                        if (!opacity_loss_result) {
                            return geosun::splat::Status::failure(geosun::splat::from_legacy_expected<StepDisposition>(
                                       std::unexpected(opacity_loss_result.error()),
                                       geosun::splat::LegacyErrorContext{
                                           .code = geosun::splat::ErrorCode::Internal,
                                           .domain = geosun::splat::ErrorDomain::Training,
                                           .operation = "opacity regularization loss",
                                           .source = LFS_SOURCE_SITE_CURRENT(),
                                       })
                                .error());
                        }
                        if (need_loss_readback) {
                            loss_tensor_gpu = loss_tensor_gpu + *opacity_loss_result;
                            accum_term(loss_breakdown.opacity_reg, *opacity_loss_result);
                        }
                        nvtxRangePop();
                    }

                    {
                    gsplat_lfs::GutProfScope prof_appear(
                        gsplat_lfs::GutProfStage::OptAppear, geosun::splat::core::getCurrentCUDAStream());
                    const int bilat_frame_slot =
                        (bilateral_grid_ || camera_light_grid_) ? bilateral_frame_slot_for(cam->uid()) : cam->uid();
                    if (camera_light_grid_ && !camera_light_grid_frozen_ && step_params.use_exposure_correction) {
                        const int cam_light_slot = camera_light_slot_for(cam->camera_id());
                        if (cam_light_slot >= 0) {
                            current_phase = StepPhase::OptimizerCommit;
                            if (appearance_settlement_active_) {
                                // Keep shared per-physical-camera slices immutable during settlement;
                                // step only this under-visited frame's private modulation gate.
                                constexpr float kSettlementGateMinLr = 0.25f * 0.25f; // 0.25 * kGateInitLr
                                camera_light_grid_->step_frame_gate(bilat_frame_slot, kSettlementGateMinLr);
                                camera_light_grid_->zero_grad();
                            } else {
                                const float cam_tv_weight = 0.5f * step_params.tv_loss_weight;
                                if (need_loss_readback) {
                                    auto cam_tv_loss = camera_light_grid_->tv_loss_gpu(cam_light_slot) * cam_tv_weight;
                                    loss_tensor_gpu = loss_tensor_gpu + cam_tv_loss;
                                    accum_term(loss_breakdown.tv_reg, cam_tv_loss);
                                }
                                camera_light_grid_->step_image(cam_light_slot, cam_tv_weight);
                                camera_light_grid_->anchor_mid_depth_gauge(cam_light_slot);
                                camera_light_grid_->step_frame_gate(bilat_frame_slot);
                            }
                            ++mutation_epoch_;
                            persistent_commit = true;
                        }
                    }

                    if (camera_veiling_glare_ && !camera_veiling_glare_frozen_ && !appearance_settlement_active_ &&
                        step_params.use_exposure_correction &&
                        iter >= camera_veiling_glare_start_iter()) {
                        const int cam_light_slot = camera_light_slot_for(cam->camera_id());
                        if (cam_light_slot >= 0) {
                            current_phase = StepPhase::OptimizerCommit;
                            auto glare_reg_loss = camera_veiling_glare_->step_camera(cam_light_slot);
                            if (need_loss_readback) {
                                loss_tensor_gpu = loss_tensor_gpu + glare_reg_loss;
                                accum_term(loss_breakdown.tv_reg, glare_reg_loss);
                            }
                            ++mutation_epoch_;
                            persistent_commit = true;
                        }
                    }

                    if (bilateral_grid_ && !bilateral_grid_frozen_ && step_params.bilateral_grid_active()) {
                        const bool grid_active_this_iter =
                            appearance_settlement_active_ ||
                            !step_params.use_exposure_correction ||
                            iter >= step_params.exposure_correction_grid_start_iter;
                        if (grid_active_this_iter) {
                            current_phase = StepPhase::OptimizerCommit;
                            const float tv_weight = step_params.tv_loss_weight;
                            if (need_loss_readback) {
                                auto tv_loss = bilateral_grid_->tv_loss_gpu(bilat_frame_slot) * tv_weight;
                                loss_tensor_gpu = loss_tensor_gpu + tv_loss;
                                accum_term(loss_breakdown.tv_reg, tv_loss);
                            }
                            bilateral_grid_->step_image(bilat_frame_slot, tv_weight);
                            ++mutation_epoch_;
                            persistent_commit = true;
                        }
                    }

                    if (ppisp_ && step_params.ppisp_active() && !ppisp_frozen_) {
                        current_phase = StepPhase::OptimizerCommit;
                        nvtxRangePush("ppisp_reg_and_step");

                        if (need_loss_readback) {
                            auto ppisp_reg = ppisp_->reg_loss_gpu();
                            loss_tensor_gpu = loss_tensor_gpu + ppisp_reg;
                            accum_term(loss_breakdown.ppisp_reg, ppisp_reg);
                        }
                        const int active_ppisp_uid = step_params.use_exposure_correction ? cam->uid() : -1;
                        const bool skip_ppisp_zero_grad =
                            step_params.use_exposure_correction && ppisp_->can_skip_zero_grad_for_active(active_ppisp_uid);
                        ppisp_->reg_backward(active_ppisp_uid);
                        ppisp_->optimizer_step(active_ppisp_uid, /*zero_grad_after=*/skip_ppisp_zero_grad);
                        if (step_params.use_exposure_correction && !appearance_settlement_active_) {
                            nvtxRangePush("ppisp_project_mean");
                            ppisp_->project_mean();
                            nvtxRangePop();
                            if (iter % 250 == 0)
                                refresh_dc_max_rgb();
                        }
                        if (!skip_ppisp_zero_grad) {
                            ppisp_->zero_grad();
                        }
                        if (!appearance_settlement_active_) {
                            ppisp_->scheduler_step();
                        }
                        ++mutation_epoch_;
                        persistent_commit = true;

                        nvtxRangePop();
                    }
                    } // prof_appear
                }

                if (update_gaussians_this_iter) {
                    strategy_->pre_step(iter, r_output);
                }

                {
                    if (update_gaussians_this_iter) {
                        // Only block the render thread when topology actually changes this iteration.
                        // The optimizer step's in-place writes are ordered by reader events;
                        // the CPU write-lock is needed only for reallocation.
                        std::unique_lock<std::shared_mutex> lock(render_mutex_, std::defer_lock);
                        std::unique_lock<std::shared_mutex> model_write_lock(model_access_mutex_, std::defer_lock);
                        const bool refining = strategy_->is_refining(iter);
                        const bool morton_here = morton_due;
                        const bool need_exclusive = refining || morton_here;
                        if (need_exclusive) {
                            lock.lock();
                        } else {
                            // Non-refining in-place writes: hold the model-access lock
                            // exclusive across the optimizer step so viewer/metric
                            // readers (which take it shared) cannot enter mid-write and
                            // tear the model. Refining excludes them via render_mutex_.
                            model_write_lock.lock();
                        }
                        // Drain in-flight reader events immediately before the optimizer
                        // step's in-place writes — not only at the loop top — so the
                        // trainer stream is ordered after any read that began mid-step.
                        // The exclusive lock (when refining) additionally bars new readers.
                        waitForModelReaders();
                        auto& model = strategy_->get_model();
                        const size_t model_size_before = model.active_trainable_count();

                        current_phase = StepPhase::RefinementCommit;
                        ++mutation_epoch_;
                        persistent_commit = true;
                        if (refining) {
                            last_step_did_densify_ = true;
                            sparse_row_reset_.invalidate();
                            record_timing_densify_start();
                        }
                        {
                            gsplat_lfs::GutProfScope prof_pbwd(
                                gsplat_lfs::GutProfStage::OptPostBwd, geosun::splat::core::getCurrentCUDAStream());
                            post_backward_or_undo(iter, r_output, refine_undone);
                        }
                        if (refining) {
                            record_timing_densify_end();
                        }

                        const bool fuse_gut_shN_here = strategy_ && !refining && !morton_due;
                        if (!fuse_gut_shN_here) {
                            // Refine may have changed the rows since the forward pass.
                            install_cropbox_view_damping(model, strategy_->get_optimizer(), *cam);
                        }

                        current_phase = strategy_->is_refining(iter)
                                            ? StepPhase::RefinementCommit
                                            : StepPhase::OptimizerCommit;
                        ++mutation_epoch_;
                        persistent_commit = true;
                        strategy_->step(iter);
                        gaussian_optimizer.release_grad(ParamType::Means);
                        gaussian_optimizer.release_grad(ParamType::Scaling);
                        gaussian_optimizer.release_grad(ParamType::Rotation);
                        gaussian_optimizer.release_grad(ParamType::Opacity);
                        gaussian_optimizer.release_grad(ParamType::Sh0);
                        gaussian_optimizer.release_grad(ParamType::SbParams);
                        if (skybox_grad_accumulated && skybox_) {
                            gsplat_lfs::GutProfScope prof_sky(
                                gsplat_lfs::GutProfStage::OptSkybox, geosun::splat::core::getCurrentCUDAStream());
                            nvtxRangePush("skybox_step");
                            skybox_->step();
                            nvtxRangePop();
                        }

                        maybe_morton_reorder(iter, refining);

                        const bool topology_changed =
                            model.active_trainable_count() != model_size_before;
                        if (topology_changed || refining) {
                            sparse_row_reset_.invalidate();
                            // Reclaim genuine pool tails after densify/prune/refine spikes
                            // without stalling every step on a device-wide sync.
                            constexpr std::size_t TOPOLOGY_TRIM_UNUSED_THRESHOLD = 16ULL << 20;
                            geosun::splat::core::Tensor::trim_memory_pool_if_reserved_unused_exceeds(
                                TOPOLOGY_TRIM_UNUSED_THRESHOLD);
                        }

                        // End-of-step: parameters are consistent until the next
                        // step's writes; readers wait on this point.
                        current_phase = StepPhase::Publish;
                        recordParamsReady();
                        if (refining) {
                            resize_rasterizer_arena_at_boundary("B1 refine", false);
                        }
                    }

                    // Loss readback at intervals, async: enqueue the D2H into the
                    // pinned ring after strategy_->step() so folded GUT regularizer
                    // scalars (scale/erank/opacity/dc) are populated without
                    // disabling lazy Adam or fused Sh0 on readback steps.
                    if (!appearance_settlement_active_ && is_loss_readback_iteration(iter)) {
                        gsplat_lfs::GutProfScope prof_rb(gsplat_lfs::GutProfStage::OptReadback, training_stream_);
                        if (gut_reg_folded_this_step) {
                            const cudaStream_t opt_stream = gaussian_optimizer.last_step_stream();
                            if (opt_stream != training_stream_) {
                                geosun::splat::core::waitForCUDAStream(training_stream_, opt_stream);
                            }
                        }
                        if (fused_scale_reg_loss_gpu.is_valid()) {
                            loss_tensor_gpu = loss_tensor_gpu + fused_scale_reg_loss_gpu;
                            accum_term(loss_breakdown.scale_reg, fused_scale_reg_loss_gpu);
                        }
                        if (fused_opacity_reg_loss_gpu.is_valid()) {
                            loss_tensor_gpu = loss_tensor_gpu + fused_opacity_reg_loss_gpu;
                            accum_term(loss_breakdown.opacity_reg, fused_opacity_reg_loss_gpu);
                        }
                        if (fused_erank_reg_loss_gpu.is_valid()) {
                            loss_tensor_gpu = loss_tensor_gpu + fused_erank_reg_loss_gpu;
                            accum_term(loss_breakdown.erank_reg, fused_erank_reg_loss_gpu);
                        }
                        if (fused_dc_reg_loss_gpu.is_valid()) {
                            loss_tensor_gpu = loss_tensor_gpu + fused_dc_reg_loss_gpu;
                            accum_term(loss_breakdown.dc_reg, fused_dc_reg_loss_gpu);
                        }
                        geosun::splat::core::Tensor total_loss = loss_tensor_gpu;
                        // With a crop box, the image terms measure only the box, whatever weight the pixels
                        // outside it train with; the regularizers stay as they are.
                        geosun::splat::core::Tensor region_weight;
                        if (reported_image_loss.is_valid()) {
                            total_loss = total_loss - reported_image_loss + region_image_loss;
                            region_weight = roi_report_loss_.mask_sum;
                        }
                        if (auto harvested = harvestLossReadbacks(false); !harvested) {
                            return geosun::splat::Status::failure(geosun::splat::from_legacy_expected<StepDisposition>(
                                       std::unexpected(harvested.error()),
                                       geosun::splat::LegacyErrorContext{
                                           .code = geosun::splat::ErrorCode::Internal,
                                           .domain = geosun::splat::ErrorDomain::Training,
                                           .operation = "harvest loss readbacks",
                                           .source = LFS_SOURCE_SITE_CURRENT(),
                                       })
                                .error());
                        }
                        submitLossReadback(total_loss, iter, region_weight, loss_breakdown);
                    }

                    if (skybox_grad_accumulated && skybox_ && (iter == 1 || iter % 50 == 0)) {
                        publish_skybox_snapshot();
                    }

                    // Clean evaluation - let the evaluator handle everything
                    if (!appearance_settlement_active_ &&
                        evaluator_->is_enabled() && evaluator_->should_evaluate(iter, get_total_iterations())) {
                        last_step_evaluated_ = true;
                        evaluator_->print_evaluation_header(iter);
                        eval_ppisp_applied_.store(0);
                        eval_ppisp_nearest_.store(0);
                        const auto evaluation_image_loader = getActiveImageLoader();
                        evaluation_active_.store(true, std::memory_order_release);
                        auto evaluation_guard = makeScopeGuard([this] {
                            evaluation_active_.store(false, std::memory_order_release);
                        });
                        auto metrics = evaluate_model(iter,
                                                      evaluation_image_loader.get(),
                                                      [this, iter, stop_token] {
                                                          return service_evaluation_controls(iter, stop_token);
                                                      },
                                                      write_eval_summary_on_eval_);
                        service_evaluation_controls(iter, stop_token);
                        if (metrics.cancelled) {
                            LOG_INFO("Final evaluation stopped at iteration {}", iter);
                        } else if (!metrics.valid) {
                            auto error = geosun::splat::make_error(geosun::splat::ErrorInit{
                                .code = geosun::splat::ErrorCode::FailedPrecondition,
                                .domain = geosun::splat::ErrorDomain::Training,
                                .user_message = "Evaluation produced no valid metrics.",
                                .detail = std::format(
                                    "Evaluation at iteration {} skipped every view or produced no valid metric values",
                                    iter),
                                .detection = LFS_SOURCE_SITE_CURRENT(),
                            });
                            LOG_ERROR("{}", geosun::splat::format_for_developer(error));
                            if (!deferred_evaluation_error_)
                                deferred_evaluation_error_ = std::move(error);
                        }
                        log_eval_appearance();
                        LOG_INFO("{}", metrics.to_string());
                        for (const auto& line : metrics.mask_set_summaries())
                            LOG_INFO("{}", line);
                        if (ppisp_ && step_params.ppisp_active() && ppisp_->isFinalized()) {
                            ppisp_->log_eval_diagnostics();
                        }
                        if (camera_light_grid_ && step_params.use_exposure_correction) {
                            camera_light_grid_->log_eval_diagnostics("CameraLightGrid");
                        }
                        if (camera_veiling_glare_ && step_params.use_exposure_correction) {
                            camera_veiling_glare_->log_eval_diagnostics();
                        }
                        if (bilateral_grid_ && (bilateral_grid_frozen_ || step_params.bilateral_grid_active())) {
                            bilateral_grid_->log_eval_diagnostics("BilateralGrid");
                        }
                        if (!metrics.cancelled) {
                            const bool was_valid = metrics.valid;
                            {
                                std::lock_guard<std::mutex> lock(latest_evaluation_mutex_);
                                latest_evaluation_ = metrics;
                            }
                            if (was_valid && evaluation_callback_) {
                                evaluation_callback_(metrics);
                            }
                        }
                        // B2: retain only the current active shape after evaluation.
                        photometric_loss_.arena().shrink_to_required();
                    }

                    current_phase = StepPhase::TerminalCleanup;
                }
        return {};
    }
} // namespace geosun::splat::training
