/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "trainer_step_internal.hpp"

namespace geosun::splat::training {
    using namespace trainer_detail;
    namespace {
        constexpr float TWO_PI = static_cast<float>(M_PI * 2.0);
        constexpr float PHASE_OFFSET_G = TWO_PI / 3.0f;
        constexpr float PHASE_OFFSET_B = TWO_PI * 2.0f / 3.0f;
        constexpr float CLAMP_EPS = 1e-4f;
        constexpr int BG_PERIOD_R = 37;
        constexpr int BG_PERIOD_G = 41;
        constexpr int BG_PERIOD_B = 43;
    } // anonymous namespace

    geosun::splat::core::Tensor& Trainer::background_for_step(int /*iter*/) {
        return background_;
    }

    void Trainer::clear_thin_structure_cache() {
        host_camera_map_cache_.sync_pending_upload(thin_upload_pending_);
        for (auto& pending : thin_read_pending_) {
            host_camera_map_cache_.sync_pending_upload(pending);
        }
        thin_structure_last_key_ = {};
        thin_structure_workspace_ = {};
        thin_structure_map_buffers_[0] = {};
        thin_structure_map_buffers_[1] = {};
        thin_structure_map_backing_[0] = {};
        thin_structure_map_backing_[1] = {};
        thin_buf_idx_ = 0;
        thin_structure_weight_buffer_ = {};
        host_camera_map_cache_.clear_thin_structure_maps();
    }

    core::Tensor Trainer::get_thin_structure_map(const int camera_uid, const core::Tensor& image, const float weight,
                                                 const core::Tensor& photometric_mask) {
        if (weight == 0.0f)
            return {};
        using namespace geosun::splat::core;
        LFS_ASSERT(image.ndim() == 3 && image.shape()[0] == 3);
        const size_t height = image.shape()[1], width = image.shape()[2];
        const bool masked = photometric_mask.is_valid() && photometric_mask.numel() > 0;
        const auto mask_mode = masked && params_.optimization.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore
                                   ? kernels::MaskPhotoMode::SegmentAndIgnore
                                   : kernels::MaskPhotoMode::BinaryGt0;
        const float mask_threshold =
            (masked && params_.optimization.mask_threshold != 0.0f) ? params_.optimization.mask_threshold : 0.0f;
        const bool invert_masks = masked && params_.optimization.invert_masks;
        const cudaStream_t stream = image.stream();
        const ThinStructureMapKey key{camera_uid,
                                      height,
                                      width,
                                      edge_weight_preprocessing_generation_,
                                      masked,
                                      composite_target_alpha_,
                                      mask_mode,
                                      mask_threshold,
                                      invert_masks,
                                      image.data_ptr(),
                                      masked ? photometric_mask.data_ptr() : nullptr};
        auto& active_buf = thin_structure_map_buffers_[thin_buf_idx_];
        if (thin_structure_last_key_ == key && active_buf.is_valid() &&
            active_buf.dtype() == DataType::UInt8 &&
            active_buf.shape() == TensorShape{height, width}) {
            if (thin_upload_pending_) {
                LFS_CUDA_CHECK(host_camera_map_cache_.wait_pending_upload(thin_upload_pending_, stream));
                active_buf.set_stream(stream);
            } else {
                active_buf.sync_to_stream(stream);
            }
            return active_buf;
        }
        if (thin_upload_pending_) {
            LFS_CUDA_CHECK(host_camera_map_cache_.wait_pending_upload(thin_upload_pending_, stream));
        }

        // Ping-pong away from any previous slot whose async D2H insert may still be reading.
        const uint32_t target_slot = thin_buf_idx_ ^ 1u;
        if (thin_read_pending_[target_slot]) {
            LFS_CUDA_CHECK(host_camera_map_cache_.wait_pending_upload(thin_read_pending_[target_slot], stream));
        }
        auto& dst_buf = thin_structure_map_buffers_[target_slot];
        ensure_reusable_map_slot(
            thin_structure_map_backing_[target_slot],
            dst_buf,
            TensorShape{height, width},
            DataType::UInt8,
            stream);

        const bool use_skybox = params_.optimization.bg_mode == core::param::BackgroundMode::Skybox;
        const bool allow_host_cache =
            can_cache_thin_structure_across_steps(composite_target_alpha_, /*random_bg=*/false, use_skybox) &&
            dst_buf.bytes() > 0;
        const ThinStructureCacheKey cache_key{camera_uid,
                                              height,
                                              width,
                                              edge_weight_preprocessing_generation_,
                                              masked,
                                              composite_target_alpha_,
                                              mask_mode,
                                              mask_threshold,
                                              invert_masks};
        if (allow_host_cache &&
            host_camera_map_cache_.try_copy_thin_to_device(
                cache_key, dst_buf.data_ptr(), dst_buf.bytes(), stream)) {
            thin_buf_idx_ = target_slot;
            thin_structure_last_key_ = key;
            return dst_buf;
        }

        if (masked)
            kernels::ridge_structure_map(image, dst_buf, thin_structure_workspace_, photometric_mask, mask_mode);
        else
            kernels::ridge_structure_map(image, dst_buf, thin_structure_workspace_);

        if (allow_host_cache) {
            static_cast<void>(host_camera_map_cache_.try_insert_thin_from_device_async(
                cache_key, dst_buf, stream, &thin_read_pending_[target_slot]));
        }
        thin_buf_idx_ = target_slot;
        thin_structure_last_key_ = key;
        return dst_buf;
    }

    void Trainer::clearEdgeWeightCache() {
        host_camera_map_cache_.sync_pending_upload(edge_upload_pending_);
        host_camera_map_cache_.sync_pending_upload(thin_upload_pending_);
        for (auto& pending : edge_read_pending_) {
            host_camera_map_cache_.sync_pending_upload(pending);
        }
        for (auto& pending : thin_read_pending_) {
            host_camera_map_cache_.sync_pending_upload(pending);
        }
        edge_weight_last_key_ = {};
        ++edge_weight_preprocessing_generation_;
        edge_weight_scoring_active_ = false;
        edge_map_buffers_[0] = {};
        edge_map_buffers_[1] = {};
        edge_map_backing_[0] = {};
        edge_map_backing_[1] = {};
        edge_buf_idx_ = 0;
        edge_map_f32_scratch_ = {};
        host_camera_map_cache_.clear_edge_maps();
        // Thin-structure keys share edge_weight_preprocessing_generation_, so existing entries are now unreachable.
        thin_structure_last_key_ = {};
        host_camera_map_cache_.clear_thin_structure_maps();
    }

    geosun::splat::core::Tensor Trainer::get_edge_weight_map(
        const int camera_uid,
        const geosun::splat::core::Tensor& gt_image,
        const geosun::splat::core::Tensor& photometric_mask) {
        LFS_ASSERT_MSG(gt_image.is_valid() && gt_image.device() == geosun::splat::core::Device::CUDA &&
                           gt_image.ndim() == 3 && gt_image.shape()[0] >= 3,
                       "edge-weight input must be CUDA CHW image data");
        LFS_ASSERT_MSG(gt_image.dtype() == geosun::splat::core::DataType::Float32 ||
                           gt_image.dtype() == geosun::splat::core::DataType::UInt8,
                       "edge-weight input must be float32 or uint8");

        const size_t height = gt_image.shape()[1];
        const size_t width = gt_image.shape()[2];
        LFS_ASSERT_MSG(width == 0 || height <= std::numeric_limits<size_t>::max() / width / sizeof(uint16_t),
                       "edge-weight map byte size overflow");
        const geosun::splat::core::TensorShape map_shape{height, width};
        const cudaStream_t stream = gt_image.stream();
        const bool masked = photometric_mask.is_valid() && photometric_mask.numel() > 0;
        const auto mask_mode = masked && params_.optimization.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore
                                   ? kernels::MaskPhotoMode::SegmentAndIgnore
                                   : kernels::MaskPhotoMode::BinaryGt0;
        const float mask_threshold =
            (masked && params_.optimization.mask_threshold != 0.0f) ? params_.optimization.mask_threshold : 0.0f;
        const bool invert_masks = masked && params_.optimization.invert_masks;
        const EdgeWeightMapKey key{
            camera_uid, height, width, edge_weight_preprocessing_generation_,
            gt_image.data_ptr(), masked ? photometric_mask.data_ptr() : nullptr};
        auto& active_buf = edge_map_buffers_[edge_buf_idx_];
        if (edge_weight_last_key_ == key && active_buf.is_valid() &&
            active_buf.shape() == map_shape &&
            active_buf.dtype() == geosun::splat::core::DataType::Float16) {
            if (edge_upload_pending_) {
                LFS_CUDA_CHECK(host_camera_map_cache_.wait_pending_upload(edge_upload_pending_, stream));
                active_buf.set_stream(stream);
            } else {
                active_buf.sync_to_stream(stream);
            }
            return active_buf;
        }
        if (edge_upload_pending_) {
            LFS_CUDA_CHECK(host_camera_map_cache_.wait_pending_upload(edge_upload_pending_, stream));
        }

        const uint32_t target_slot = edge_buf_idx_ ^ 1u;
        if (edge_read_pending_[target_slot]) {
            LFS_CUDA_CHECK(host_camera_map_cache_.wait_pending_upload(edge_read_pending_[target_slot], stream));
        }
        auto& dst_buf = edge_map_buffers_[target_slot];
        ensure_reusable_map_slot(
            edge_map_backing_[target_slot],
            dst_buf,
            map_shape,
            geosun::splat::core::DataType::Float16,
            stream);

        const EdgeMapCacheKey cache_key{
            camera_uid, height, width, edge_weight_preprocessing_generation_,
            masked, mask_mode, mask_threshold, invert_masks};
        if (dst_buf.bytes() > 0 &&
            host_camera_map_cache_.try_copy_edge_to_device(
                cache_key, dst_buf.data_ptr(), dst_buf.bytes(), stream)) {
            edge_buf_idx_ = target_slot;
            edge_weight_last_key_ = key;
            return dst_buf;
        }

        kernels::compute_edge_weight_map(
            gt_image, photometric_mask, mask_mode,
            dst_buf, stream, &edge_map_f32_scratch_);

        if (dst_buf.bytes() > 0) {
            static_cast<void>(host_camera_map_cache_.try_insert_edge_from_device_async(
                cache_key, dst_buf, stream, &edge_read_pending_[target_slot]));
        }
        edge_buf_idx_ = target_slot;
        edge_weight_last_key_ = key;
        return dst_buf;
    }

    void Trainer::prefetch_camera_maps_async(const TrainStepContext& ctx) {
        if (!ctx.cam || !ctx.source_gt.is_valid() || ctx.source_gt.ndim() != 3 || ctx.source_gt.shape()[0] < 3) {
            return;
        }
        const auto& step_params = ctx.step_params();
        const int camera_uid = ctx.cam->uid();
        const size_t height = ctx.source_gt.shape()[1];
        const size_t width = ctx.source_gt.shape()[2];
        if (height == 0 || width == 0) {
            return;
        }
        const auto mask_mode_opt = params_.optimization.mask_mode;
        const bool mask_excludes_pixels =
            (mask_mode_opt == core::param::MaskMode::Ignore ||
             mask_mode_opt == core::param::MaskMode::SegmentAndIgnore) &&
            (ctx.cam->has_mask() || (params_.optimization.use_alpha_as_mask && ctx.cam->has_alpha()));
        const bool has_pipelined_mask =
            !composite_target_alpha_ && pipelined_mask_.is_valid() && pipelined_mask_.numel() > 0;
        if (mask_excludes_pixels && !has_pipelined_mask) {
            return;
        }
        const bool masked = mask_excludes_pixels && has_pipelined_mask;
        const void* const mask_ptr = masked ? pipelined_mask_.data_ptr() : nullptr;
        const auto mask_mode =
            masked && mask_mode_opt == core::param::MaskMode::SegmentAndIgnore
                ? kernels::MaskPhotoMode::SegmentAndIgnore
                : kernels::MaskPhotoMode::BinaryGt0;
        const float mask_threshold =
            (masked && params_.optimization.mask_threshold != 0.0f) ? params_.optimization.mask_threshold : 0.0f;
        const bool invert_masks = masked && params_.optimization.invert_masks;

        // Harvest any completed async D2H inserts before checking cache residency.
        host_camera_map_cache_.harvest_pending_inserts();

        // 1) Async prefetch edge weight map (if needed this step and cached on host)
        if (ctx.need_edge_weight_map) {
            const uint32_t next_slot = edge_buf_idx_ ^ 1u;
            const core::TensorShape map_shape{height, width};
            const EdgeMapCacheKey cache_key{
                camera_uid, height, width, edge_weight_preprocessing_generation_,
                masked, mask_mode, mask_threshold, invert_masks};
            const size_t needed_bytes =
                map_shape.elements() * core::dtype_size(core::DataType::Float16);
            if (needed_bytes > 0 && host_camera_map_cache_.has_edge(cache_key, needed_bytes)) {
                if (edge_read_pending_[next_slot]) {
                    (void)host_camera_map_cache_.wait_pending_upload(edge_read_pending_[next_slot], training_stream_);
                }
                auto& dst_buf = edge_map_buffers_[next_slot];
                ensure_reusable_map_slot(
                    edge_map_backing_[next_slot],
                    dst_buf,
                    map_shape,
                    core::DataType::Float16,
                    training_stream_,
                    edge_buf_free_events_[next_slot]);
                HostCameraMapCache::PendingUpload done_ev{};
                if (dst_buf.bytes() > 0 &&
                    host_camera_map_cache_.try_copy_edge_to_device_async(
                        cache_key, dst_buf.data_ptr(), dst_buf.bytes(),
                        edge_buf_free_events_[next_slot], &done_ev)) {
                    edge_buf_idx_ = next_slot;
                    edge_weight_last_key_ = EdgeWeightMapKey{
                        camera_uid, height, width, edge_weight_preprocessing_generation_,
                        ctx.source_gt.data_ptr(), mask_ptr};
                    edge_upload_pending_ = done_ev;
                }
            }
        }

        // 2) Async prefetch thin structure map (if cached on host)
        const bool use_skybox = params_.optimization.bg_mode == core::param::BackgroundMode::Skybox;
        const bool want_thin =
            (step_params.thin_structure_weight > 0.0f || step_params.densify_structure_weight > 0.0f) &&
            ctx.stable_gt.is_valid() && ctx.stable_gt.ndim() == 3 &&
            ctx.stable_gt.shape()[1] == height && ctx.stable_gt.shape()[2] == width &&
            can_cache_thin_structure_across_steps(composite_target_alpha_, /*random_bg=*/false, use_skybox);
        if (want_thin) {
            const uint32_t next_slot = thin_buf_idx_ ^ 1u;
            const core::TensorShape map_shape{height, width};
            const ThinStructureCacheKey cache_key{
                camera_uid, height, width, edge_weight_preprocessing_generation_,
                masked, composite_target_alpha_, mask_mode, mask_threshold, invert_masks};
            const size_t needed_bytes =
                map_shape.elements() * core::dtype_size(core::DataType::UInt8);
            if (needed_bytes > 0 && host_camera_map_cache_.has_thin(cache_key, needed_bytes)) {
                if (thin_read_pending_[next_slot]) {
                    (void)host_camera_map_cache_.wait_pending_upload(thin_read_pending_[next_slot], training_stream_);
                }
                auto& dst_buf = thin_structure_map_buffers_[next_slot];
                ensure_reusable_map_slot(
                    thin_structure_map_backing_[next_slot],
                    dst_buf,
                    map_shape,
                    core::DataType::UInt8,
                    training_stream_,
                    thin_buf_free_events_[next_slot]);
                HostCameraMapCache::PendingUpload done_ev{};
                if (dst_buf.bytes() > 0 &&
                    host_camera_map_cache_.try_copy_thin_to_device_async(
                        cache_key, dst_buf.data_ptr(), dst_buf.bytes(),
                        thin_buf_free_events_[next_slot], &done_ev)) {
                    thin_buf_idx_ = next_slot;
                    thin_structure_last_key_ = ThinStructureMapKey{
                        camera_uid, height, width, edge_weight_preprocessing_generation_,
                        masked, composite_target_alpha_, mask_mode, mask_threshold, invert_masks,
                        ctx.stable_gt.data_ptr(), mask_ptr};
                    thin_upload_pending_ = done_ev;
                }
            }
        }
    }

    BackgroundSH& Trainer::ensure_skybox() {
        if (!skybox_)
            skybox_ = std::make_unique<BackgroundSH>();
        return *skybox_;
    }

    namespace {
        std::shared_ptr<geosun::splat::core::SkyboxSHSnapshot> build_skybox_snapshot_from(
            const BackgroundSH& skybox, const std::uint64_t revision) {
            if (!skybox.values().is_valid())
                return nullptr;
            const int degree = std::clamp(skybox.degree(), 0, BackgroundSH::kMaxDegree);
            const size_t count = static_cast<size_t>(3 * skybox.num_coeffs());
            const auto host_coeffs = skybox.values().slice(0, 0, 1).cpu().contiguous();
            const float* src = host_coeffs.ptr<float>();
            auto snapshot = std::make_shared<geosun::splat::core::SkyboxSHSnapshot>();
            snapshot->degree = degree;
            snapshot->revision = revision;
            std::copy_n(src, std::min(count, snapshot->coeffs.size()), snapshot->coeffs.begin());
            snapshot->up_axis = skybox.up_axis();
            if (skybox.cubemap_res() > 0 && !skybox.is_closed_black() && skybox.cubemap_values().is_valid()) {
                snapshot->cubemap_res = skybox.cubemap_res();
                snapshot->cubemap_residual = skybox.cubemap_residual_values();
            }
            return snapshot;
        }
    } // namespace

    std::shared_ptr<const geosun::splat::core::SkyboxSHSnapshot> Trainer::skybox_snapshot() const {
        std::lock_guard lock(skybox_snapshot_mutex_);
        return skybox_snapshot_;
    }

    std::shared_ptr<const geosun::splat::core::SkyboxSHSnapshot> Trainer::capture_skybox_snapshot_locked() const {
        if (skybox_ && skybox_->values().is_valid()) {
            std::lock_guard lock(skybox_snapshot_mutex_);
            return build_skybox_snapshot_from(*skybox_, skybox_snapshot_revision_);
        }
        return skybox_snapshot();
    }

    void Trainer::publish_skybox_snapshot() {
        if (!skybox_ || !skybox_->values().is_valid()) {
            clear_skybox_snapshot();
            return;
        }
        auto snapshot = build_skybox_snapshot_from(*skybox_, 0);
        if (!snapshot) {
            clear_skybox_snapshot();
            return;
        }
        std::lock_guard lock(skybox_snapshot_mutex_);
        snapshot->revision = ++skybox_snapshot_revision_;
        skybox_snapshot_ = std::move(snapshot);
    }

    void Trainer::clear_skybox_snapshot() {
        std::lock_guard lock(skybox_snapshot_mutex_);
        skybox_snapshot_.reset();
    }

    std::optional<BackgroundSHMask> Trainer::skybox_segment_mask(
        geosun::splat::core::Camera& camera, const geosun::splat::core::param::OptimizationParameters& opt) {
        using geosun::splat::core::param::MaskMode;
        if (opt.mask_mode != MaskMode::SegmentAndIgnore)
            return std::nullopt;
        if (!camera.has_mask() && !(opt.use_alpha_as_mask && camera.has_alpha()))
            return std::nullopt;
        auto mask = !composite_target_alpha_ && pipelined_mask_.is_valid() && pipelined_mask_.numel() > 0
                        ? pipelined_mask_
                        : camera.load_and_get_mask(params_.dataset.resize_factor, params_.dataset.max_width,
                                                   opt.invert_masks, opt.mask_threshold,
                                                   false, true);
        if (!mask.is_valid() || mask.numel() == 0)
            return std::nullopt;
        return BackgroundSHMask{
            .mask = std::move(mask),
            .segment_and_ignore = true};
    }

    geosun::splat::core::Tensor Trainer::get_skybox_background_for_camera(
        const geosun::splat::core::Camera& camera,
        const BackgroundSHMask* mask) {
        auto& skybox = ensure_skybox();
        if (mask && mask->segment_and_ignore) {
            skybox.render(camera, skybox_bg_buffer_);
            if (!mask_solid_band_authored_ && !skybox.is_closed_black()) {
                skybox.build_lower_hemisphere_solid_mask(camera, *mask, legacy_solid_mask_, -0.05f);
            } else {
                legacy_solid_mask_ = {};
            }
            return skybox_bg_buffer_;
        }
        legacy_solid_mask_ = {};
        skybox.render(camera, skybox_bg_buffer_, mask);
        return skybox_bg_buffer_;
    }

    geosun::splat::Result<void> Trainer::execute_step_prepare_background(TrainStepContext& ctx) {
        const int iter = ctx.iter;
        auto* cam = ctx.cam;
        const auto& step_params = ctx.step_params();
        auto& gt_image = ctx.gt_image;

        host_camera_map_cache_.harvest_pending_inserts();
        if (edge_upload_pending_) {
            (void)host_camera_map_cache_.wait_pending_upload(edge_upload_pending_, training_stream_);
        }
        if (thin_upload_pending_) {
            (void)host_camera_map_cache_.wait_pending_upload(thin_upload_pending_, training_stream_);
        }
        if (edge_buf_free_events_[edge_buf_idx_] != nullptr) {
            (void)cudaEventRecord(edge_buf_free_events_[edge_buf_idx_], training_stream_);
        }
        if (thin_buf_free_events_[thin_buf_idx_] != nullptr) {
            (void)cudaEventRecord(thin_buf_free_events_[thin_buf_idx_], training_stream_);
        }
        edge_weight_last_key_ = {};
        thin_structure_last_key_ = {};
        geosun::splat::core::Tensor* bg_ptr = nullptr;
                {
                    nvtxRangePush("background_for_step");
                    bg_ptr = &background_for_step(iter);
                    nvtxRangePop();
                }
                const bool rgba_solid_composite =
                    composite_target_alpha_ && pipelined_mask_.is_valid() &&
                    step_params.mask_mode == geosun::splat::core::param::MaskMode::None &&
                    step_params.use_alpha_as_mask;
                geosun::splat::core::Tensor bg_image;
                std::optional<BackgroundSHMask> skybox_mask;
                bool closed_black_skybox = false;
                legacy_solid_mask_ = {};
                if (step_params.bg_mode == geosun::splat::core::param::BackgroundMode::Skybox) {
                    // RGBA targets composited over solid background match held-out eval and avoid sky self-feedback.
                    if (!rgba_solid_composite) {
                        auto& skybox = ensure_skybox();
                        closed_black_skybox = skybox.is_closed_black();
                        if (closed_black_skybox) {
                            // Closed-scene skybox is mathematically invariant at [0, 0, 0] with no sky
                            // pixels to separate; keep solid black instead of per-pixel random noise
                            // (which inflates dark cavity splats and outside-cropbox seals) and avoid
                            // allocating and rendering a full-resolution [3, H, W] sky buffer.
                            skybox_bg_buffer_ = {};
                            legacy_solid_mask_ = {};
                            if (!skybox_black_bg_.is_valid()) {
                                skybox_black_bg_ = geosun::splat::core::Tensor::zeros(
                                    {3}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
                            }
                            bg_ptr = &skybox_black_bg_;
                        } else {
                            skybox_mask = skybox_segment_mask(*cam, step_params);
                            bg_image = get_skybox_background_for_camera(
                                *cam, skybox_mask ? &*skybox_mask : nullptr);
                        }
                    }
                }
                geosun::splat::core::Tensor& bg = *bg_ptr;

                // Per-camera maps cached from the target must not see a per-iteration background.
                const geosun::splat::core::Tensor source_gt = gt_image;
                geosun::splat::core::Tensor stable_gt = gt_image;
                if (rgba_solid_composite) {
                    const geosun::splat::core::Tensor& composite_bg =
                        step_params.bg_mode == geosun::splat::core::param::BackgroundMode::Skybox
                            ? background_
                            : (bg_image.is_valid() ? bg_image : bg);
                    gt_image = kernels::composite_over_background(gt_image, pipelined_mask_, composite_bg);
                    stable_gt = kernels::composite_over_background(source_gt, pipelined_mask_, background_);
                }

        ctx.bg_ptr = bg_ptr;
        ctx.bg_image = std::move(bg_image);
        ctx.skybox_mask = std::move(skybox_mask);
        ctx.closed_black_skybox = closed_black_skybox;
        ctx.source_gt = source_gt;
        ctx.stable_gt = std::move(stable_gt);
        return {};
    }

    geosun::splat::Result<void> Trainer::execute_step_render_tile(TrainStepContext& ctx) {
        const int iter = ctx.iter;
        auto* cam = ctx.cam;
        const auto& step_params = ctx.step_params();
        const auto& gt_image = ctx.gt_image;
        const auto& stable_gt = ctx.stable_gt;
        const auto& bg_image = ctx.bg_image;
        geosun::splat::core::Tensor& bg = *ctx.bg_ptr;
        auto& current_phase = *ctx.current_phase;
        const auto& normal_loss_weight_now = ctx.normal_loss_weight_now;
        const bool normal_supervision_started = ctx.normal_supervision_started;

                    geosun::splat::core::Tensor gt_tile = gt_image;
                    geosun::splat::core::Tensor bg_tile;
                    if (bg_image.is_valid() && !bg_image.is_empty()) {
                        bg_tile = bg_image;
                    }

                    // Start async HtoD prefetch of edge & thin-structure maps BEFORE the 2.5ms forward pass!
                    prefetch_camera_maps_async(ctx);

                    // Render the tile
                    nvtxRangePush("rasterize_forward");

                    RenderOutput output;
                    std::optional<GsplatRasterizeContext> gsplat_ctx;

                    // A camera inside the crop box weights its pixels by the surface they show, which
                    // needs the rendered depth.
                    const bool roi_surface_weights = cropbox_ &&
                                                     params_.optimization.cropbox_loss_weight < 1.0f &&
                                                     cropbox_contains_camera(*cam);

                    {
                        current_phase = StepPhase::Forward;
                        // Ignored pixels carry no loss, so GUT skips the sub-tiles that have
                        // no kept pixel nearby. GSPLAT_GUT_MASK_CULL=0 renders the whole frame.
                        static const bool mask_cull_enabled = [] {
                            const char* value = std::getenv("GSPLAT_GUT_MASK_CULL");
                            return value == nullptr || value[0] != '0';
                        }();
                        geosun::splat::core::Tensor cull_weights;
                        if (mask_cull_enabled &&
                            (step_params.mask_mode == geosun::splat::core::param::MaskMode::Ignore ||
                             step_params.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore) &&
                            !composite_target_alpha_ && pipelined_mask_.is_valid() &&
                            pipelined_mask_.dtype() == geosun::splat::core::DataType::Float32 &&
                            pipelined_mask_.is_contiguous() &&
                            pipelined_mask_.numel() == static_cast<size_t>(cam->image_width()) * cam->image_height()) {
                            cull_weights = pipelined_mask_;
                        }
                        const uint32_t cull_margin =
                            (calibration_correction_ && step_params.calibration_correction &&
                             iter >= step_params.calibration_correction_start_iteration())
                                ? 16u
                                : 8u;
                        const MutationStamp forward_stamp{
                            static_cast<std::uint64_t>(iter), mutation_epoch_,
                            StepPhase::Forward, false};
                        unsigned forward_attempts = 0;
                        for (;;) {
                            ++forward_attempts;
                            try {
                                auto& model_for_fwd = strategy_->get_model();
                                const bool sb_active_this_iter =
                                    model_for_fwd.has_spherical_beta() && iter >= step_params.sb_start_iter;
                                if (sb_active_this_iter && !sb_activation_logged_) {
                                    sb_activation_logged_ = true;
                                    LOG_INFO("Spherical Beta activated at iter {} (lobes={}, min_beta={:.3f}, color_reg={:.4f}, chroma_reg={:.4f}, strip_on_export={})",
                                             iter, model_for_fwd.get_sb_lobes(), step_params.sb_min_beta,
                                             step_params.sb_color_reg, step_params.sb_chroma_reg,
                                             step_params.sb_strip_on_export);
                                }
                                auto rasterize_result = gsplat_rasterize_forward(
                                    *cam, model_for_fwd, bg,
                                    0, 0, 0, 0,
                                    1.0f,
                                    (ctx.update_gaussians_this_iter &&
                                     (normal_loss_weight_now > 0.f ||
                                      (normal_supervision_started &&
                                       (step_params.depth_distortion_weight > 0.f ||
                                        (las_prior_sidecar_ && las_prior_sidecar_->metric_aligned &&
                                         step_params.use_depth_loss && step_params.depth_loss_weight > 0.f)))))
                                        ? GsplatRenderMode::RGB_D_N
                                    : ((ctx.update_gaussians_this_iter &&
                                        ((step_params.use_depth_loss && step_params.depth_loss_weight > 0.f) ||
                                         roi_surface_weights)) ||
                                       (step_params.use_exposure_correction &&
                                        (camera_light_grid_ ||
                                         (bilateral_grid_ &&
                                          (bilateral_grid_frozen_ ||
                                           appearance_settlement_active_ ||
                                           iter >= step_params.exposure_correction_grid_start_iter)))))
                                          ? GsplatRenderMode::RGB_D
                                          : GsplatRenderMode::RGB,
                                    true, bg_tile, cull_weights, nullptr, cull_margin, sb_active_this_iter,
                                    0.0f, true, 0, ChunkCullMode::BuildIfMissing);
                                if (!rasterize_result) {
                                    auto typed = geosun::splat::from_legacy_expected<
                                        std::pair<RenderOutput, GsplatRasterizeContext>>(
                                        std::move(rasterize_result),
                                        geosun::splat::LegacyErrorContext{
                                            .code = geosun::splat::ErrorCode::Internal,
                                            .domain = geosun::splat::ErrorDomain::Rendering,
                                            .operation = "gsplat_rasterize_forward",
                                            .source = LFS_SOURCE_SITE_CURRENT(),
                                        });
                                    if (!typed) {
                                        nvtxRangePop(); // rasterize_forward
                                        return geosun::splat::Status::failure(std::move(typed).error());
                                    }
                                    auto gut_result = std::move(typed).value();
                                    output = std::move(gut_result.first);
                                    gsplat_ctx.emplace(std::move(gut_result.second));
                                } else {
                                    output = std::move(rasterize_result->first);
                                    gsplat_ctx.emplace(std::move(rasterize_result->second));
                                }
                                break;
                            } catch (const geosun::splat::Exception& exception) {
                                const geosun::splat::Error forward_error = exception.error();
                                const RetryDecision decision = classify_forward_retry(
                                    forward_error, forward_stamp, forward_attempts);
                                if (decision == RetryDecision::DoNotRetry) {
                                    nvtxRangePop(); // rasterize_forward
                                    return geosun::splat::Status::failure(forward_error);
                                }
                                LOG_ERROR(
                                    "GUT forward exhausted a resource (attempt {}): {}",
                                    forward_attempts, forward_error.detail());
                                if (geosun::splat::Status recovery = recover_from_oom(forward_error);
                                    !recovery) {
                                    nvtxRangePop(); // rasterize_forward
                                    return geosun::splat::Status::failure(std::move(recovery).error());
                                }
                            }
                        }
                    }

        ctx.r_output = output;
        ctx.r_output.camera = cam;
        ctx.r_output.target_image = gt_image;
        ctx.r_output.stable_target_image = stable_gt;
        ctx.gt_tile = std::move(gt_tile);
        ctx.bg_tile = std::move(bg_tile);
        ctx.output = std::move(output);
        ctx.gsplat_ctx = std::move(gsplat_ctx);
        nvtxRangePop();
        return {};
    }
} // namespace geosun::splat::training
