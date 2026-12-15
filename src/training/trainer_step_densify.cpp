/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "trainer_step_internal.hpp"

namespace lfs::training {
    using namespace trainer_detail;
    bool Trainer::morton_reorder_due(const int iter) const {
        return morton::should_reorder(
            iter,
            params_.optimization.morton_reorder_interval,
            params_.optimization.stop_refine);
    }

    void Trainer::maybe_morton_reorder(const int iter, const bool after_refine) {
        if (!strategy_ || params_.optimization.morton_reorder_interval == 0) {
            return;
        }
        auto& model = strategy_->get_model();
        const size_t n = static_cast<size_t>(model.size());
        const bool scheduled = morton_reorder_due(iter);
        const bool growth_due = after_refine && morton::should_reorder_after_refine(
            iter, params_.optimization.morton_reorder_interval, params_.optimization.stop_refine,
            n, last_morton_size_, static_cast<size_t>(std::max(0, params_.optimization.max_cap)));
        constexpr bool refine_cadence_due = false;
        if (!scheduled && !growth_due && !refine_cadence_due) {
            return;
        }
        const auto res = morton::apply_morton_reorder(
            model, &strategy_->get_optimizer(), nullptr,
            [this](const morton::RowVisitor& visit) { strategy_->for_each_gaussian_row(visit); });
        if (res.applied) {
            last_morton_size_ = n;
            last_morton_iter_ = iter;
        }
    }

    void Trainer::setCropBoxSnapshot(std::optional<TrainingCropBoxGeometry> geometry) {
        std::lock_guard lock(cropbox_publish_mutex_);
        cropbox_published_ = std::move(geometry);
        cropbox_published_mode_.store(true, std::memory_order_release);
    }

    std::optional<TrainingCropBoxGeometry> Trainer::current_cropbox() const {
        if (cropbox_published_mode_.load(std::memory_order_acquire)) {
            std::lock_guard lock(cropbox_publish_mutex_);
            return cropbox_published_;
        }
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
        lfs::core::Tensor bool_rows(lfs::core::Tensor& buffer, const size_t n) {
            if (!buffer.is_valid() || buffer.numel() < n) {
                buffer = lfs::core::Tensor::empty(
                    {std::max<size_t>(n, buffer.is_valid() ? buffer.numel() * 5 / 4 : 0)},
                    lfs::core::Device::CUDA, lfs::core::DataType::Bool);
            }
            return buffer.slice(0, 0, n);
        }

        const bool* deleted_rows(const lfs::core::SplatData& model) {
            const auto& deleted = model.deleted();
            return deleted.is_valid() && deleted.numel() == static_cast<size_t>(model.size())
                       ? deleted.ptr<bool>()
                       : nullptr;
        }
    } // namespace

    const CornerWedges* Trainer::corner_wedges_of(const lfs::core::Camera& camera, const lfs::core::Tensor& photo) {
        if (camera.has_alpha())
            return nullptr;
        const int height = static_cast<int>(photo.shape()[1]);
        const int width = static_cast<int>(photo.shape()[2]);
        auto& cached = corner_wedges_[camera.uid()];
        if (cached.height != height || cached.width != width)
            cached = {.height = height, .width = width, .wedges = find_corner_wedges(photo, kResampledPhotoReach)};
        return cached.wedges ? &*cached.wedges : nullptr;
    }

    void Trainer::install_cropbox_view_damping(
        lfs::core::SplatData& model,
        AdamOptimizer& optimizer,
        const lfs::core::Camera& camera) {
        const float scale = params_.optimization.cropbox_lr_scale;
        optimizer.set_cropbox_lr_scale(scale);
        const size_t n = static_cast<size_t>(model.size());
        if (!cropbox_ || scale == 1.0f || n == 0) {
            if (optimizer.crop_damping_mask().is_valid())
                optimizer.set_crop_damping_mask({});
            return;
        }
        if (!params_.optimization.pose_opt && !cropbox_->inverse) {
            const auto& R = camera.R();
            const auto& T = camera.T();
            if (R.is_valid() && T.is_valid() && R.device() == lfs::core::Device::CPU &&
                T.device() == lfs::core::Device::CPU && R.numel() >= 9 && T.numel() >= 3) {
                const auto r = R.contiguous().to_vector();
                const auto t = T.contiguous().to_vector();
                const glm::vec3 centre(-(r[0] * t[0] + r[3] * t[1] + r[6] * t[2]),
                                       -(r[1] * t[0] + r[4] * t[1] + r[7] * t[2]),
                                       -(r[2] * t[0] + r[5] * t[1] + r[8] * t[2]));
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
        lfs::training::kernels::launch_roi_view_reject_mask(
            means.ptr<float>(), scales.ptr<float>(), n, cropbox_->model_to_cropbox, cropbox_->world_to_cropbox,
            camera.cam_position_ptr(), cropbox_->min, cropbox_->max, cropbox_->inverse,
            deleted_rows(model), rejected.ptr<bool>(), lfs::core::getCurrentCUDAStream());
        optimizer.set_crop_damping_mask(rejected);
    }

    lfs::Status Trainer::crop_to_training_cropbox() {
        refresh_cropbox_snapshot();
        if (!cropbox_ || !strategy_) {
            LOG_WARN("--crop: the training model has no active crop box or polygon, nothing is removed");
            return {};
        }
        // Removing rows rebuilds each per-splat buffer beside the old one; a
        // model grown to the VRAM limit needs the idle rasterizer memory back.
        resize_rasterizer_arena_at_boundary("B3 crop", true);
        lfs::core::Tensor::trim_memory_pool();
        std::unique_lock render_lock(render_mutex_);
        std::unique_lock model_lock(model_access_mutex_);
        waitForModelReaders();
        auto& model = strategy_->get_model();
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
            strategy_->remove_gaussians(*outside);
            // Compaction may replace renderer-shareable tensors with ordinary CUDA
            // allocations. Restore them while the model and renderer are locked.
            if (auto storage = lfs::from_legacy_expected(
                    ensureModelTensorAllocatorStorage(model, "crop at training completion"),
                    lfs::LegacyErrorContext{
                        .code = lfs::ErrorCode::Internal,
                        .domain = lfs::ErrorDomain::Training,
                        .operation = "restore model storage after training ROI crop",
                        .source = LFS_SOURCE_SITE_CURRENT(),
                    });
                !storage) {
                return lfs::Status::failure(std::move(storage).error());
            }
            // MCMC only marks the rows deleted; the scene's live count reads the cached deleted count.
            strategy_->get_model().refresh_deleted_count();
            syncTrainingSceneTopology(scene_, strategy_->get_model());
            recordParamsReady();
        }
        // MCMC soft-deletes removed splats, so count the live ones.
        LOG_INFO("Cropped the trained model to its crop box: {} of {} splats kept",
                 strategy_->get_model().visible_count(), before);
        return {};
    }

    bool Trainer::cropbox_contains_camera(const lfs::core::Camera& camera) const {
        if (!cropbox_)
            return false;
        const auto& R = camera.R();
        const auto& T = camera.T();
        if (!R.is_valid() || !T.is_valid() || R.device() != lfs::core::Device::CPU ||
            T.device() != lfs::core::Device::CPU || R.numel() < 9 || T.numel() < 3)
            return false;
        const auto r = R.contiguous().to_vector();
        const auto t = T.contiguous().to_vector();
        // World-to-camera [R | t]: the camera sits at -R^T t.
        const glm::vec3 centre(-(r[0] * t[0] + r[3] * t[1] + r[6] * t[2]),
                               -(r[1] * t[0] + r[4] * t[1] + r[7] * t[2]),
                               -(r[2] * t[0] + r[5] * t[1] + r[8] * t[2]));
        return training_crop_region_contains(*cropbox_, glm::vec3(cropbox_->world_to_cropbox * glm::vec4(centre, 1.0f)));
    }

    void Trainer::install_cropbox_score_damping(
        lfs::core::SplatData& model,
        AdamOptimizer& optimizer) {
        const float scale = params_.optimization.cropbox_lr_scale;
        const float growth_inside = params_.optimization.cropbox_growth_inside;
        optimizer.set_cropbox_lr_scale(scale);
        const size_t n = static_cast<size_t>(model.size());
        if (!cropbox_ || n == 0 || !train_dataset_) {
            optimizer.set_crop_score_mask({});
            optimizer.set_crop_roi_rows({}, growth_inside);
            return;
        }
        // Up to 256 evenly spaced training cameras bound the per-splat test.
        constexpr size_t kMaxCameras = 256;
        const auto& cameras = train_dataset_->get_cameras();
        const size_t stride = std::max<size_t>(1, (cameras.size() + kMaxCameras - 1) / kMaxCameras);
        std::vector<lfs::core::Tensor> centres;
        centres.reserve(std::min(cameras.size(), kMaxCameras));
        for (size_t i = 0; i < cameras.size(); i += stride)
            centres.push_back(cameras[i]->cam_position().reshape({1, 3}));
        if (centres.empty()) {
            optimizer.set_crop_score_mask({});
            optimizer.set_crop_roi_rows({}, growth_inside);
            return;
        }
        const glm::mat4& w2b = cropbox_->world_to_cropbox;
        const auto rotation_t = lfs::core::Tensor::from_vector(
            {w2b[0][0], w2b[0][1], w2b[0][2], w2b[1][0], w2b[1][1], w2b[1][2], w2b[2][0], w2b[2][1], w2b[2][2]},
            {3, 3}, lfs::core::Device::CUDA);
        const auto translation = lfs::core::Tensor::from_vector(
            {w2b[3][0], w2b[3][1], w2b[3][2]}, {1, 3}, lfs::core::Device::CUDA);
        cropbox_camera_centres_ =
            (lfs::core::Tensor::cat(centres, 0).matmul(rotation_t) + translation).contiguous();
        const auto means = model.get_means().contiguous();
        const auto scales = model.scaling_raw().contiguous();
        auto rejected = bool_rows(cropbox_score_reject_, n);
        auto in_roi = bool_rows(cropbox_roi_rows_, n);
        lfs::training::kernels::launch_roi_relevance_reject_mask(
            means.ptr<float>(), scales.ptr<float>(), n, cropbox_->model_to_cropbox, cropbox_camera_centres_.ptr<float>(),
            static_cast<int>(cropbox_camera_centres_.size(0)), cropbox_->min, cropbox_->max,
            cropbox_->inverse, deleted_rows(model), rejected.ptr<bool>(), in_roi.ptr<bool>(),
            lfs::core::getCurrentCUDAStream());
        optimizer.set_crop_score_mask(scale == 1.0f ? lfs::core::Tensor{} : rejected);
        optimizer.set_crop_roi_rows(growth_inside > 0.0f ? in_roi : lfs::core::Tensor{}, growth_inside);
    }

    void Trainer::execute_step_roi_and_wedges(TrainStepContext& ctx) {
        const int iter = ctx.iter;
        auto* cam = ctx.cam;
        const auto& step_params = ctx.step_params();
        auto& gaussian_optimizer = *ctx.gaussian_optimizer;
        const auto& source_gt = ctx.source_gt;
        const auto& output = ctx.output;
        const auto& gsplat_ctx = ctx.gsplat_ctx;
        const bool in_popspa = ctx.in_popspa;
        const bool in_controller_phase = ctx.in_controller_phase;
        const bool in_sparsification = ctx.in_sparsification;
        const bool update_gaussians_this_iter = ctx.update_gaussians_this_iter;
        const bool refining_this_step = ctx.refining_this_step;
        const bool morton_due = ctx.morton_due;
        const bool roi_surface_weights = cropbox_ &&
                                         params_.optimization.cropbox_loss_weight < 1.0f &&
                                         cropbox_contains_camera(*cam);
        auto& color_variance = ctx.color_variance;

                    lfs::core::Tensor roi_weight;
                    lfs::core::Tensor opacity_roi_weight;
                    lfs::core::Tensor roi_report_weight;
                    const bool fuse_gut_shN = !in_popspa && !in_controller_phase && !in_sparsification &&
                                              update_gaussians_this_iter && strategy_ &&
                                              !refining_this_step && !morton_due;
                    if (strategy_ && (in_popspa || fuse_gut_shN))
                        install_cropbox_view_damping(strategy_->get_model(), gaussian_optimizer, *cam);
                    const bool roi_loss_weighting = cropbox_ && step_params.cropbox_loss_weight < 1.0f;
                    const bool roi_loss_report = cropbox_ && is_loss_readback_iteration(iter);
                    if (roi_loss_weighting || roi_loss_report) {
                        LFS_ASSERT_MSG(
                            output.width > 0 && output.height > 0,
                            "ROI loss weighting requires positive render dimensions");
                        const lfs::core::TensorShape roi_shape{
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
                                const lfs::core::TensorShape rays_shape{
                                    static_cast<size_t>(output.height), static_cast<size_t>(output.width), 3};
                                if (!roi_camera_rays_.is_valid() || roi_camera_rays_.shape() != rays_shape)
                                    roi_camera_rays_ = lfs::core::Tensor::empty(rays_shape, lfs::core::Device::CUDA);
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
                        lfs::core::Tensor roi_surface_depth, roi_surface_alpha;
                        if (roi_surface) {
                            roi_surface_depth = output.depth.contiguous();
                            roi_surface_alpha = output.alpha.contiguous();
                            lfs::core::pin_operands({&roi_surface_depth, &roi_surface_alpha});
                        }
                        const bool keep_unrendered_in_roi =
                            !cropbox_->inverse &&
                            step_params.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore &&
                            (cam->has_mask() || (step_params.use_alpha_as_mask && cam->has_alpha()));
                        const uint8_t* unrendered_solid_u8 = nullptr;
                        const float* unrendered_solid_f32 = nullptr;
                        bool solid_mask_is_band = false;
                        lfs::core::Tensor roi_solid_mask_contig;
                        if (keep_unrendered_in_roi) {
                            if (mask_solid_band_authored_ && ctx.skybox_mask &&
                                ctx.skybox_mask->mask.is_valid() && ctx.skybox_mask->mask.numel() > 0 &&
                                ctx.skybox_mask->mask.device() == lfs::core::Device::CUDA) {
                                lfs::core::Tensor m2d =
                                    (ctx.skybox_mask->mask.ndim() == 3 && ctx.skybox_mask->mask.shape()[0] == 1)
                                        ? ctx.skybox_mask->mask.squeeze(0)
                                        : ctx.skybox_mask->mask;
                                if (m2d.ndim() == 2 && m2d.shape() == roi_shape) {
                                    roi_solid_mask_contig = m2d.is_contiguous() ? m2d : m2d.contiguous();
                                    roi_solid_mask_contig.sync_to_stream(roi_stream);
                                    if (roi_solid_mask_contig.dtype() == lfs::core::DataType::Float32) {
                                        unrendered_solid_f32 = roi_solid_mask_contig.ptr<float>();
                                        solid_mask_is_band = true;
                                    } else if (roi_solid_mask_contig.dtype() == lfs::core::DataType::UInt8 ||
                                               roi_solid_mask_contig.dtype() == lfs::core::DataType::Bool) {
                                        unrendered_solid_u8 = roi_solid_mask_contig.ptr<uint8_t>();
                                        solid_mask_is_band = true;
                                    }
                                }
                            } else if (!mask_solid_band_authored_ && legacy_solid_mask_.is_valid() &&
                                       legacy_solid_mask_.device() == lfs::core::Device::CUDA &&
                                       legacy_solid_mask_.dtype() == lfs::core::DataType::UInt8 &&
                                       legacy_solid_mask_.is_contiguous() &&
                                       legacy_solid_mask_.shape() == roi_shape) {
                                legacy_solid_mask_.sync_to_stream(roi_stream);
                                unrendered_solid_u8 = legacy_solid_mask_.ptr<uint8_t>();
                                solid_mask_is_band = false;
                            }
                        }
                        const auto launch_roi_map = [&](const float outside_weight, lfs::core::Tensor& map) {
                            if (!map.is_valid() || map.shape() != roi_shape)
                                map = lfs::core::Tensor::empty(roi_shape, lfs::core::Device::CUDA,
                                                               lfs::core::DataType::Float32);
                            if (map.stream() != roi_stream)
                                map.set_stream(roi_stream);
                            lfs::training::kernels::launch_roi_weight_map(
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
                                solid_mask_is_band);
                            map.sync_to_stream(lfs::core::getCurrentCUDAStream());
                        };
                        const bool roi_surface_applied = roi_loss_weighting && roi_surface;
                        if (roi_loss_weighting) {
                            launch_roi_map(step_params.cropbox_loss_weight, roi_weight_map_);
                            roi_weight = roi_weight_map_;
                            // When camera is inside the CropBox (roi_surface), low-alpha sky pixels
                            // would otherwise drop to cropbox_loss_weight; keep full opacity penalty there.
                            if (!roi_surface_applied)
                                opacity_roi_weight = roi_weight;
                            // Color variance weights its pixels like the photometric loss.
                            if (color_variance.weight > 0.0f)
                                color_variance.pixel_weight = roi_weight;
                        }
                        if (roi_loss_report) {
                            if (roi_loss_weighting && step_params.cropbox_loss_weight == 0.0f) {
                                roi_report_weight = roi_weight;
                            } else {
                                launch_roi_map(0.0f, roi_report_weight_map_);
                                roi_report_weight = roi_report_weight_map_;
                            }
                        }
                    }
                    if (const auto* wedges = corner_wedges_of(*cam, source_gt)) {
                        const int x0 = gsplat_ctx ? gsplat_ctx->render_tile_x_offset : 0;
                        const int y0 = gsplat_ctx ? gsplat_ctx->render_tile_y_offset : 0;
                        const auto outside_wedges = corner_wedge_weight(*wedges, x0, y0, output.width, output.height);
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

    lfs::Result<void> Trainer::execute_step_regularize_and_commit(TrainStepContext& ctx) {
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
        const bool in_popspa = ctx.in_popspa;
        const bool in_controller_phase = ctx.in_controller_phase;
        const bool in_sparsification = ctx.in_sparsification;
        const bool update_gaussians_this_iter = ctx.update_gaussians_this_iter;
        const bool refining_this_step = ctx.refining_this_step;
        const bool morton_due = ctx.morton_due;
        const bool ppisp_frozen = ctx.ppisp_frozen;
        const int ppisp_cam_idx = ctx.ppisp_cam_idx;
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
        auto& sparsity_loss_gpu = ctx.sparsity_loss_gpu;
        const bool normal_grid_step_pending = ctx.normal_grid_step_pending;
        const cudaStream_t normal_grid_stream = ctx.normal_grid_stream;
        const auto accum_term = [&ctx](lfs::core::Tensor& dst, const lfs::core::Tensor& src) {
            ctx.accum_term(dst, src);
        };

                if (in_controller_phase) {
                    current_phase = StepPhase::OptimizerCommit;
                    // Controller phase: only update controller weights
                    nvtxRangePush("controller_optimizer_step");
                    PerfBenchCollector::phase_mark(PerfBenchCollector::PhaseBoundary::OptBegin, iter);
                    LFS_VRAM_SCOPE("train.optimizer.ppisp_controller_step");
                    LOG_VRAM_DIFF("train.optimizer.ppisp_controller_step");
                    ppisp_controller_pool_->optimizer_step(ppisp_cam_idx);
                    ppisp_controller_pool_->zero_grad();
                    ppisp_controller_pool_->scheduler_step(ppisp_cam_idx);
                    ++mutation_epoch_;
                    persistent_commit = true;
                    nvtxRangePop();
                } else {
                    // Default path has no controller_optimizer_step NVTX; mark the
                    // same OptBegin boundary at the start of the optimizer region.
                    PerfBenchCollector::phase_mark(PerfBenchCollector::PhaseBoundary::OptBegin, iter);
                    // Normal phase: regularization losses + optimizer steps for all components

                    if (color_variance.loss.is_valid()) {
                        loss_tensor_gpu = loss_tensor_gpu + color_variance.loss;
                        accum_term(loss_breakdown.color_var, color_variance.loss);
                    }

                    if (!gut_rendered_only && step_params.scale_reg_at(iter) > 0.0f) {
                        nvtxRangePush("compute_scale_reg_loss");
                        LFS_VRAM_SCOPE("train.regularizers.scale_loss");
                        LOG_VRAM_DIFF("train.regularizers.scale_loss");
                        auto scale_loss_result = compute_scale_reg_loss(strategy_->get_model(), gaussian_optimizer, step_params);
                        if (!scale_loss_result) {
                            return lfs::Status::failure(lfs::from_legacy_expected<StepDisposition>(
                                       std::unexpected(scale_loss_result.error()),
                                       lfs::LegacyErrorContext{
                                           .code = lfs::ErrorCode::Internal,
                                           .domain = lfs::ErrorDomain::Training,
                                           .operation = "scale regularization loss",
                                           .source = LFS_SOURCE_SITE_CURRENT(),
                                       })
                                .error());
                        }
                        loss_tensor_gpu = loss_tensor_gpu + *scale_loss_result;
                        accum_term(loss_breakdown.scale_reg, *scale_loss_result);
                        nvtxRangePop();
                    }
                    const bool fuse_gut_shN_step = !in_popspa && !in_controller_phase && !in_sparsification &&
                                                   update_gaussians_this_iter && strategy_ &&
                                                   !refining_this_step && !morton_due;
                    if (!in_popspa) {
                        // GUT's backward leaves plain optimizer gradients: add the per-splat terms FastGS fuses.
                        auto& model = strategy_->get_model();
                        const int n = static_cast<int>(model.size());
                        if ((gut_visible_opacity_weight > 0.0f || gut_sky_nullspace_weight > 0.0f) && n > 0) {
                            // Read the combined view coverage before MRNF folds and clears it.
                            const auto* coverage = model.densification_rows(n).weight;
                            const float img_w = static_cast<float>(cam->image_width());
                            const float img_h = static_cast<float>(cam->image_height());
                            const float inv_image_area =
                                (img_w > 0.0f && img_h > 0.0f) ? (1.0f / (img_w * img_h)) : 0.0f;
                            if (coverage && inv_image_area > 0.0f) {
                                if (gut_visible_opacity_weight > 0.0f && iter == kVisRegStartIter + 1)
                                    LOG_INFO("GUT visible opacity regularization active (target weight {:.3g})",
                                             step_params.gut_vis_opacity_entropy_reg);
                                const int sky_null_log_iter =
                                    (has_segment_sky_mask ? kSegSkyNullStartIter : kVisRegStartIter) + 1;
                                if (gut_sky_nullspace_weight > 0.0f && iter == sky_null_log_iter)
                                    LOG_INFO("GUT sky-nullspace regularization active (target weight {:.3g})",
                                             step_params.sky_nullspace_reg);
                                const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
                                auto& opacity_grad = gaussian_optimizer.get_grad(ParamType::Opacity);
                                model.opacity_raw().sync_to_stream(stream);
                                model._densification_info.sync_to_stream(stream);
                                if (gut_view_compensation.is_valid())
                                    gut_view_compensation.sync_to_stream(stream);
                                opacity_grad.sync_to_stream(stream);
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
                                    if (sky_support.is_valid() && sky_support.device() == lfs::core::Device::CUDA &&
                                        sky_support.dtype() == lfs::core::DataType::UInt8 &&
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
                                        .sh0_stride = static_cast<int>(sh0.numel() / static_cast<size_t>(n)),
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
                                if (r_output.has_vis_gids && r_output.vis_gids_model_size == static_cast<size_t>(n)) {
                                    if (r_output.vis_gids.is_valid() && r_output.vis_gids.numel() > 0) {
                                        r_output.vis_gids.sync_to_stream(stream);
                                        vis_gids_ptr = r_output.vis_gids.ptr<int32_t>();
                                        vis_gids_count = r_output.vis_gids.numel();
                                    } else {
                                        skip_empty_vis = true;
                                    }
                                }
                                if (!skip_empty_vis) {
                                    kernels::launch_gut_visible_opacity_regularization(
                                        model.opacity_raw().ptr<float>(), coverage,
                                        gut_view_compensation.is_valid() ? gut_view_compensation.ptr<float>() : nullptr,
                                        opacity_grad.ptr<float>(), n, gut_visible_opacity_weight,
                                        inv_image_area, stream, sky_reg, vis_gids_ptr, vis_gids_count);
                                    opacity_grad.set_stream(stream);
                                }
                            }
                        }
                        const float erank_weight = update_gaussians_this_iter ? step_params.erank_reg : 0.0f;
                        const float dc_weight = update_gaussians_this_iter ? step_params.dc_reg : 0.0f;
                        const float log_scale_weight =
                            gut_rendered_only ? step_params.scale_reg_at(iter) * 0.01f / train_frame_scale_ : 0.0f;
                        const float flatten_weight =
                            gut_rendered_only && normal_supervision_started ? step_params.normal_flatten_weight : 0.0f;
                        const float gut_opacity_reg_weight =
                            gut_rendered_only && update_gaussians_this_iter ? step_params.opacity_reg : 0.0f;
                        const bool can_fold_gut_reg =
                            update_gaussians_this_iter && !in_sparsification &&
                            !refining_this_step && !morton_due && !is_loss_readback_iteration(iter);
                        const bool has_gut_reg_weights =
                            erank_weight > 0.0f || dc_weight > 0.0f || log_scale_weight > 0.0f ||
                            flatten_weight > 0.0f || gut_opacity_reg_weight > 0.0f;
                        const bool has_gut_lazy_peak =
                            can_fold_gut_reg && gut_rendered_only &&
                            blend_peak_rows.is_valid() && blend_peak_rows.numel() == static_cast<size_t>(n);
                        if (n > 0 && (has_gut_reg_weights || has_gut_lazy_peak)) {
                            const float* blend_peak = gut_rendered_only ? blend_peak_rows.ptr<float>() : nullptr;
                            if (can_fold_gut_reg) {
                                gaussian_optimizer.set_gut_regularization({
                                    .blend_peak = blend_peak,
                                    .log_scale_weight = log_scale_weight,
                                    .erank_weight = erank_weight,
                                    .flatten_weight = flatten_weight,
                                    .dc_weight = dc_weight,
                                    .dc_max_rgb = cached_dc_max_rgb_,
                                    .opacity_reg_weight = gut_opacity_reg_weight,
                                    .trust_blend_peak_for_active = gut_rendered_only && (blend_peak != nullptr)});
                            } else {
                                const auto device_scalar = [](lfs::core::Tensor& t) -> lfs::core::Tensor {
                                    if (!t.is_valid())
                                        t = lfs::core::Tensor::zeros({1}, lfs::core::Device::CUDA);
                                    t.zero_();
                                    return t;
                                };
                                if (log_scale_weight > 0.0f)
                                    fused_scale_reg_loss_gpu = device_scalar(fused_scale_reg_loss_);
                                if (erank_weight > 0.0f)
                                    fused_erank_reg_loss_gpu = device_scalar(fused_erank_reg_loss_);
                                if (dc_weight > 0.0f)
                                    fused_dc_reg_loss_gpu = device_scalar(fused_dc_reg_loss_);
                                lfs::core::Tensor fused_opacity_reg_loss_gpu;
                                if (gut_opacity_reg_weight > 0.0f)
                                    fused_opacity_reg_loss_gpu = device_scalar(fused_opacity_reg_loss_);
                                auto& sh0 = model.sh0();
                                auto& scaling_grad = gaussian_optimizer.get_grad(ParamType::Scaling);
                                const cudaStream_t reg_stream = lfs::core::getCurrentCUDAStream();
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
                                lfs::training::kernels::launch_gut_param_regularization(
                                    model.scaling_raw().ptr<float>(),
                                    scaling_grad.ptr<float>(),
                                    sh0.ptr<float>(),
                                    sh0_grad_ptr,
                                    static_cast<int>(sh0.numel() / static_cast<size_t>(n)), n,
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
                                if (log_scale_weight > 0.0f) {
                                    loss_tensor_gpu = loss_tensor_gpu + fused_scale_reg_loss_gpu;
                                    accum_term(loss_breakdown.scale_reg, fused_scale_reg_loss_gpu);
                                }
                                if (fused_opacity_reg_loss_gpu.is_valid()) {
                                    loss_tensor_gpu = loss_tensor_gpu + fused_opacity_reg_loss_gpu;
                                    accum_term(loss_breakdown.opacity_reg, fused_opacity_reg_loss_gpu);
                                }
                            }
                        }
                        if (update_gaussians_this_iter && !in_controller_phase && !in_sparsification &&
                            grazing_surfel_prior_ && grazing_surfel_prior_->is_ready() &&
                            n > 0 && iter >= grazing_surfel_start_iter_) {
                            const cudaStream_t gsp_stream = lfs::core::getCurrentCUDAStream();
                            if (grazing_surfel_last_count_iter_ < 0 ||
                                (iter - grazing_surfel_last_count_iter_) >= 100) {
                                grazing_surfel_prior_->refresh_live_counts(model, gsp_stream);
                                grazing_surfel_last_count_iter_ = iter;
                            }
                            if (!grazing_surfel_logged_active_) {
                                const auto stats = grazing_surfel_prior_->observability_stats(gsp_stream);
                                LOG_INFO("GrazingSurfelPrior active at iter {}: total={}, observed={}, "
                                         "grazing(cos<0.35)={}, strong(cos<0.15)={}, rejected={}",
                                         iter, stats.total_surfels, stats.observed_surfels,
                                         stats.grazing_surfels, stats.strong_grazing_surfels,
                                         stats.rejected_surfels);
                                grazing_surfel_logged_active_ = true;
                            }
                            const float gsp_ramp = std::clamp(
                                static_cast<float>(iter - grazing_surfel_start_iter_) / 1000.0f,
                                0.0f, 1.0f);
                            const float gsp_img_w = static_cast<float>(cam->image_width());
                            const float gsp_img_h = static_cast<float>(cam->image_height());
                            const float gsp_inv_pixels =
                                (gsp_img_w > 0.0f && gsp_img_h > 0.0f) ? (1.0f / (gsp_img_w * gsp_img_h)) : 0.0f;
                            const lfs::core::Tensor* gsp_vis_gids = nullptr;
                            bool gsp_skip_empty_vis = false;
                            if (r_output.has_vis_gids &&
                                r_output.vis_gids_model_size == static_cast<size_t>(n)) {
                                if (r_output.vis_gids.is_valid() && r_output.vis_gids.numel() > 0) {
                                    gsp_vis_gids = &r_output.vis_gids;
                                } else {
                                    gsp_skip_empty_vis = true;
                                }
                            }
                            if (!gsp_skip_empty_vis && gsp_ramp > 0.0f && gsp_inv_pixels > 0.0f) {
                                const lfs::core::Tensor* const gsp_blend_peak =
                                    (gut_rendered_only && blend_peak_rows.is_valid() &&
                                     blend_peak_rows.numel() == static_cast<size_t>(n))
                                        ? &blend_peak_rows
                                        : nullptr;
                                const lfs::core::Tensor* const gsp_frozen_mask =
                                    gaussian_optimizer.frozen_mask().is_valid()
                                        ? &gaussian_optimizer.frozen_mask()
                                        : nullptr;
                                lfs::core::Tensor* const gsp_means_grad =
                                    &gaussian_optimizer.get_grad(ParamType::Means);
                                lfs::core::Tensor* const gsp_quats_grad =
                                    &gaussian_optimizer.get_grad(ParamType::Rotation);
                                lfs::core::Tensor* const gsp_scales_grad =
                                    &gaussian_optimizer.get_grad(ParamType::Scaling);
                                lfs::core::Tensor* const gsp_opacity_grad =
                                    &gaussian_optimizer.get_grad(ParamType::Opacity);
                                grazing_surfel_prior_->apply_regularization(
                                    model, gsp_blend_peak, gsp_vis_gids, gsp_frozen_mask,
                                    gsp_means_grad, gsp_quats_grad, gsp_scales_grad, gsp_opacity_grad,
                                    gsp_inv_pixels, gsp_ramp, gsp_stream);
                            }
                        }
                    }
                    // The shN step applies SH-rest regularization on the GUT path; its loss is not reported.
                    if (!fuse_gut_shN_step) {
                        gaussian_optimizer.set_sh_rest_regularization(
                            !in_popspa && update_gaussians_this_iter &&
                                    strategy_->get_model().get_active_sh_degree() > 0
                                ? step_params.sh_rest_reg
                                : 0.0f);
                    }
                    if (fused_erank_reg_loss_gpu.is_valid()) {
                        loss_tensor_gpu = loss_tensor_gpu + fused_erank_reg_loss_gpu;
                        accum_term(loss_breakdown.erank_reg, fused_erank_reg_loss_gpu);
                    }
                    if (fused_dc_reg_loss_gpu.is_valid()) {
                        loss_tensor_gpu = loss_tensor_gpu + fused_dc_reg_loss_gpu;
                        accum_term(loss_breakdown.dc_reg, fused_dc_reg_loss_gpu);
                    }

                    if (!gut_rendered_only && step_params.opacity_reg > 0.0f) {
                        nvtxRangePush("compute_opacity_reg_loss");
                        LFS_VRAM_SCOPE("train.regularizers.opacity_loss");
                        LOG_VRAM_DIFF("train.regularizers.opacity_loss");
                        auto opacity_loss_result = compute_opacity_reg_loss(
                            strategy_->get_model(), gaussian_optimizer, step_params);
                        if (!opacity_loss_result) {
                            return lfs::Status::failure(lfs::from_legacy_expected<StepDisposition>(
                                       std::unexpected(opacity_loss_result.error()),
                                       lfs::LegacyErrorContext{
                                           .code = lfs::ErrorCode::Internal,
                                           .domain = lfs::ErrorDomain::Training,
                                           .operation = "opacity regularization loss",
                                           .source = LFS_SOURCE_SITE_CURRENT(),
                                       })
                                .error());
                        }
                        loss_tensor_gpu = loss_tensor_gpu + *opacity_loss_result;
                        accum_term(loss_breakdown.opacity_reg, *opacity_loss_result);
                        nvtxRangePop();
                    }

                    if (!in_popspa && normal_grid_step_pending && normal_bilateral_grid_) {
                        normal_bilateral_grid_->step_view(
                            cam->uid(), step_params.normal_bilateral_grid_tv_weight, normal_grid_stream);
                    }

                    if (!in_popspa && camera_light_grid_ && step_params.use_exposure_correction) {
                        const int cam_light_slot = camera_light_slot_for(cam->camera_id());
                        if (cam_light_slot >= 0) {
                            current_phase = StepPhase::OptimizerCommit;
                            LFS_VRAM_SCOPE("train.camera_light_grid.step");
                            const float cam_tv_weight = 0.5f * step_params.tv_loss_weight;
                            auto cam_tv_loss = camera_light_grid_->tv_loss_gpu(cam_light_slot) * cam_tv_weight;
                            loss_tensor_gpu = loss_tensor_gpu + cam_tv_loss;
                            accum_term(loss_breakdown.tv_reg, cam_tv_loss);
                            camera_light_grid_->step_image(cam_light_slot, cam_tv_weight);
                            camera_light_grid_->anchor_mid_depth_gauge(cam_light_slot);
                            ++mutation_epoch_;
                            persistent_commit = true;
                        }
                    }

                    if (!in_popspa && camera_veiling_glare_ && step_params.use_exposure_correction &&
                        iter >= camera_veiling_glare_start_iter()) {
                        const int cam_light_slot = camera_light_slot_for(cam->camera_id());
                        if (cam_light_slot >= 0) {
                            current_phase = StepPhase::OptimizerCommit;
                            LFS_VRAM_SCOPE("train.camera_veiling_glare.step");
                            auto glare_reg_loss = camera_veiling_glare_->step_camera(cam_light_slot);
                            loss_tensor_gpu = loss_tensor_gpu + glare_reg_loss;
                            accum_term(loss_breakdown.tv_reg, glare_reg_loss);
                            ++mutation_epoch_;
                            persistent_commit = true;
                        }
                    }

                    if (!in_popspa && bilateral_grid_ && step_params.bilateral_grid_active()) {
                        const bool grid_active_this_iter =
                            !step_params.use_exposure_correction ||
                            iter >= step_params.exposure_correction_grid_start_iter;
                        if (grid_active_this_iter) {
                            current_phase = StepPhase::OptimizerCommit;
                            LFS_VRAM_SCOPE("train.bilateral_grid.step");
                            LOG_VRAM_DIFF("train.bilateral_grid.step");
                            const float tv_weight = step_params.tv_loss_weight;
                            auto tv_loss = bilateral_grid_->tv_loss_gpu(cam->uid()) * tv_weight;
                            loss_tensor_gpu = loss_tensor_gpu + tv_loss;
                            accum_term(loss_breakdown.tv_reg, tv_loss);
                            bilateral_grid_->step_image(cam->uid(), tv_weight);
                            ++mutation_epoch_;
                            persistent_commit = true;
                        }
                    }

                    if (ppisp_ && step_params.ppisp_active() && !ppisp_frozen) {
                        current_phase = StepPhase::OptimizerCommit;
                        nvtxRangePush("ppisp_reg_and_step");
                        LFS_VRAM_SCOPE("train.ppisp.reg_and_step");
                        LOG_VRAM_DIFF("train.ppisp.reg_and_step");

                        auto ppisp_reg = ppisp_->reg_loss_gpu();
                        loss_tensor_gpu = loss_tensor_gpu + ppisp_reg;
                        accum_term(loss_breakdown.ppisp_reg, ppisp_reg);
                        const int active_ppisp_uid = step_params.use_exposure_correction ? cam->uid() : -1;
                        ppisp_->reg_backward(active_ppisp_uid);
                        ppisp_->optimizer_step(active_ppisp_uid);
                        if (step_params.use_exposure_correction) {
                            nvtxRangePush("ppisp_project_mean");
                            ppisp_->project_mean();
                            nvtxRangePop();
                            if (iter % 250 == 0)
                                refresh_dc_max_rgb();
                        }
                        ppisp_->zero_grad();
                        ppisp_->scheduler_step();
                        ++mutation_epoch_;
                        persistent_commit = true;

                        nvtxRangePop();
                    }
                }

                if (in_popspa) {
                    auto& model = strategy_->get_model();
                    auto regularization = popspa_controller_.regularization(
                        model.opacity_raw(), model.scaling_raw(),
                        gaussian_optimizer.get_grad(ParamType::Opacity),
                        gaussian_optimizer.get_grad(ParamType::Scaling));
                    if (!regularization)
                        return lfs::Status::failure(std::move(regularization).error());
                    sparsity_loss_gpu = std::move(*regularization);
                    if (ppisp_)
                        ppisp_->zero_grad();
                    if (bilateral_grid_)
                        bilateral_grid_->zero_grad();
                    if (camera_light_grid_)
                        camera_light_grid_->zero_grad();
                    if (camera_veiling_glare_)
                        camera_veiling_glare_->zero_grad();
                }

                // Loss readback at intervals, async: enqueue the D2H into the
                // pinned ring and report harvested samples from earlier iterations
                // — no pipeline stall.
                if (is_loss_readback_iteration(iter)) {
                    lfs::core::Tensor total_loss = sparsity_loss_gpu.numel() > 0
                                                       ? (loss_tensor_gpu + sparsity_loss_gpu)
                                                       : loss_tensor_gpu;
                    // With a crop box, the image terms measure only the box, whatever weight the pixels
                    // outside it train with; the regularizers stay as they are.
                    lfs::core::Tensor region_weight;
                    if (reported_image_loss.is_valid()) {
                        total_loss = total_loss - reported_image_loss + region_image_loss;
                        region_weight = roi_report_loss_.mask_sum;
                    }
                    if (auto harvested = harvestLossReadbacks(false, in_controller_phase); !harvested) {
                        return lfs::Status::failure(lfs::from_legacy_expected<StepDisposition>(
                                   std::unexpected(harvested.error()),
                                   lfs::LegacyErrorContext{
                                       .code = lfs::ErrorCode::Internal,
                                       .domain = lfs::ErrorDomain::Training,
                                       .operation = "harvest loss readbacks",
                                       .source = LFS_SOURCE_SITE_CURRENT(),
                                   })
                            .error());
                    }
                    submitLossReadback(total_loss, iter, region_weight, loss_breakdown);
                }

                if (update_gaussians_this_iter && !in_sparsification) {
                    strategy_->pre_step(iter, r_output);
                }

                {
                    {
                        // Only block the render thread when topology actually changes this iteration.
                        // The optimizer step's in-place writes are ordered by reader events;
                        // the CPU write-lock is needed only for reallocation.
                        std::unique_lock<std::shared_mutex> lock(render_mutex_, std::defer_lock);
                        std::unique_lock<std::shared_mutex> model_write_lock(model_access_mutex_, std::defer_lock);
                        const bool refining = update_gaussians_this_iter && strategy_->is_refining(iter);
                        const bool morton_here = morton_due && !in_sparsification;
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
                        LFS_VRAM_SCOPE("train.optimizer.strategy_step");
                        LOG_VRAM_DIFF("train.optimizer.strategy_step");
                        auto& model = strategy_->get_model();
                        const size_t model_size_before = static_cast<size_t>(model.size());

                        if (update_gaussians_this_iter && !in_sparsification) {
                            current_phase = StepPhase::RefinementCommit;
                            ++mutation_epoch_;
                            persistent_commit = true;
                            post_backward_or_undo(iter, r_output, refine_undone);
                        }
                        const bool fuse_gut_shN_here =
                            !in_popspa && !in_controller_phase &&
                            !in_sparsification && update_gaussians_this_iter && strategy_ &&
                            !refining && !morton_due;
                        if (!in_popspa && !fuse_gut_shN_here) {
                            // Refine may have changed the rows since the forward pass.
                            install_cropbox_view_damping(model, strategy_->get_optimizer(), *cam);
                        }

                        if (update_gaussians_this_iter) {
                            current_phase = strategy_->is_refining(iter)
                                                ? StepPhase::RefinementCommit
                                                : StepPhase::OptimizerCommit;
                            ++mutation_epoch_;
                            persistent_commit = true;
                            if (in_popspa) {
                                if (auto projected = popspa_controller_.after_backward(model.opacity_raw()); !projected)
                                    return lfs::Status::failure(std::move(projected).error());
                                gaussian_optimizer.step(iter, false);
                                gaussian_optimizer.zero_grad(iter);
                                if (auto advanced = popspa_controller_.finish_optimization_step(); !advanced)
                                    return lfs::Status::failure(std::move(advanced).error());
                                popspa_completed_iteration_.store(iter, std::memory_order_release);
                            } else {
                                strategy_->step(iter);
                                gaussian_optimizer.release_grad(ParamType::Sh0);
                                gaussian_optimizer.release_grad(ParamType::ShN);
                                gaussian_optimizer.release_grad(ParamType::SbParams);
                                if (skybox_grad_accumulated && skybox_) {
                                    nvtxRangePush("skybox_step");
                                    skybox_->step();
                                    nvtxRangePop();
                                }
                            }
                        }

                        if (update_gaussians_this_iter && !in_sparsification) {
                            maybe_morton_reorder(iter, refining);
                        }

                        const bool topology_changed =
                            static_cast<size_t>(model.size()) != model_size_before;
                        if (topology_changed) {
                            syncTrainingSceneTopology(scene_, model, /*notify_viewport=*/false);
                            if (params_.optimization.max_cap > 0 &&
                                model_size_before < static_cast<size_t>(params_.optimization.max_cap) &&
                                static_cast<size_t>(model.size()) >= static_cast<size_t>(params_.optimization.max_cap))
                                lfs::diagnostics::VramProfiler::instance().mark("splat_cap_reached");
                        }
                        if (auto result = ensureModelTensorAllocatorStorage(model, "strategy step"); !result) {
                            return lfs::Status::failure(lfs::from_legacy_expected<StepDisposition>(
                                       std::unexpected(result.error()),
                                       lfs::LegacyErrorContext{
                                           .code = lfs::ErrorCode::Internal,
                                           .domain = lfs::ErrorDomain::Training,
                                           .operation = "ensure model tensor allocator storage (strategy step)",
                                           .source = LFS_SOURCE_SITE_CURRENT(),
                                       })
                                .error());
                        }

                        if (topology_changed || refining) {
                            // Reclaim genuine pool tails after densify/prune/refine spikes
                            // without stalling every step on a device-wide sync.
                            constexpr std::size_t TOPOLOGY_TRIM_UNUSED_THRESHOLD = 16ULL << 20;
                            lfs::core::Tensor::trim_memory_pool_if_reserved_unused_exceeds(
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

                    if (skybox_grad_accumulated && skybox_ && (iter == 1 || iter % 50 == 0)) {
                        publish_skybox_snapshot();
                    }

                    // Clean evaluation - let the evaluator handle everything
                    // POPSpa may still compact at this iteration's boundary,
                    // including a zero-step recovery. Evaluate after Complete.
                    const bool defer_popspa_final_eval = popspa_enabled() && iter == get_total_iterations();
                    if (!defer_popspa_final_eval && evaluator_->is_enabled() && evaluator_->should_evaluate(iter, get_total_iterations())) {
                        lfs::diagnostics::VramProfiler::instance().mark("evaluation");
                        evaluator_->print_evaluation_header(iter);
                        eval_ppisp_applied_.store(0);
                        eval_ppisp_exif_.store(0);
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
                                                      });
                        service_evaluation_controls(iter, stop_token);
                        if (metrics.cancelled) {
                            LOG_INFO("Final evaluation stopped at iteration {}", iter);
                        } else if (!metrics.valid) {
                            auto error = lfs::make_error(lfs::ErrorInit{
                                .code = lfs::ErrorCode::FailedPrecondition,
                                .domain = lfs::ErrorDomain::Training,
                                .user_message = "Evaluation produced no valid metrics.",
                                .detail = std::format(
                                    "Evaluation at iteration {} skipped every view or produced no valid metric values",
                                    iter),
                                .detection = LFS_SOURCE_SITE_CURRENT(),
                            });
                            LOG_ERROR("{}", lfs::format_for_developer(error));
                            if (!deferred_evaluation_error_)
                                deferred_evaluation_error_ = std::move(error);
                        }
                        if (PerfBenchCollector::enabled() && metrics.valid) {
                            PerfBenchCollector::instance().set_psnr(metrics.psnr);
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
                        if (bilateral_grid_ && step_params.bilateral_grid_active()) {
                            bilateral_grid_->log_eval_diagnostics("BilateralGrid");
                        }
                        if (!metrics.cancelled)
                            latest_evaluation_ = std::move(metrics);
                        // B2: retain only the current active shape after evaluation.
                        photometric_loss_.arena().shrink_to_required();
                    }

                    current_phase = StepPhase::TerminalCleanup;

                    if (!params_.dataset.timelapse_images.empty() && iter % params_.dataset.timelapse_every == 0) {
                        for (const auto& img_name : params_.dataset.timelapse_images) {
                            auto train_cam = train_dataset_->get_camera_by_filename(img_name);
                            auto val_cam = val_dataset_ ? val_dataset_->get_camera_by_filename(img_name) : std::nullopt;
                            if (train_cam.has_value() || val_cam.has_value()) {
                                lfs::core::Camera* cam_to_use = train_cam.has_value() ? train_cam.value() : val_cam.value();

                                // Image size isn't correct until the image has been loaded once
                                // If we use the camera before it's loaded, it will render images at the non-scaled size
                                if ((cam_to_use->camera_height() == cam_to_use->image_height() && params_.dataset.resize_factor != 1) ||
                                    (params_.dataset.max_width > 0 &&
                                     (cam_to_use->image_height() > params_.dataset.max_width ||
                                      cam_to_use->image_width() > params_.dataset.max_width))) {
                                    cam_to_use->load_image_size(params_.dataset.resize_factor, params_.dataset.max_width);
                                }

                                std::optional<RowOverride> hidden_noise;
                                if (const size_t noise_rows = noise_infill_rows(strategy_->get_model()); noise_rows > 0)
                                    hidden_noise.emplace(strategy_->get_model().opacity_raw(), 0, noise_rows, kHiddenOpacity);
                                lfs::core::Tensor timelapse_bg_image;
                                if (step_params.bg_mode == lfs::core::param::BackgroundMode::Skybox && skybox_ &&
                                    !(step_params.mask_mode == lfs::core::param::MaskMode::None &&
                                      step_params.use_alpha_as_mask && cam_to_use->has_alpha()) &&
                                    !(skybox_->is_closed_black() &&
                                      step_params.bg_color[0] == 0.0f && step_params.bg_color[1] == 0.0f &&
                                      step_params.bg_color[2] == 0.0f)) {
                                    skybox_->render(*cam_to_use, timelapse_bg_image);
                                }
                                RenderOutput rendered_timelapse_output = gsplat_rasterize(
                                    *cam_to_use, strategy_->get_model(), background_,
                                    1.0f, step_params.mip_filter, GsplatRenderMode::RGB,
                                    true, true, timelapse_bg_image);

                                // Get folder name to save in by stripping file extension
                                std::string folder_name = lfs::io::strip_extension(img_name);

                                auto output_path = params_.dataset.output_path / "timelapse" / folder_name;
                                lfs::core::native_fs::create_directories(output_path);

                                auto stamp = params_.include_provenance ? lfs::core::make_provenance_stamp()
                                                                        : lfs::core::make_minimal_provenance_stamp();
                                if (params_.include_provenance) {
                                    stamp.iteration = iter;
                                    const auto strategy = lfs::core::param::canonical_strategy_name(step_params.strategy);
                                    if (!strategy.empty())
                                        stamp.strategy = std::string(strategy);
                                }
                                lfs::core::image_io::save_image_async(output_path / std::format("{:06d}.jpg", iter),
                                                                      rendered_timelapse_output.image,
                                                                      lfs::core::provenance_to_json(stamp));
                            } else {
                                LOG_WARN("Timelapse image '{}' not found in dataset.", img_name);
                            }
                        }
                    }
                }
        return {};
    }
} // namespace lfs::training
