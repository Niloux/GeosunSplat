/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "trainer_step_internal.hpp"

namespace lfs::training {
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

    lfs::core::Tensor& Trainer::background_for_step(int iter) {
        if (!params_.optimization.bg_modulation) {
            return background_;
        }

        const float w = inv_weight_piecewise(iter, get_total_iterations());
        if (w <= 0.0f) {
            return background_;
        }

        // Sine-based RGB with prime periods for color diversity
        const float pr = TWO_PI * static_cast<float>(iter % BG_PERIOD_R) / BG_PERIOD_R;
        const float pg = TWO_PI * static_cast<float>(iter % BG_PERIOD_G) / BG_PERIOD_G;
        const float pb = TWO_PI * static_cast<float>(iter % BG_PERIOD_B) / BG_PERIOD_B;

        const float result[3] = {
            std::clamp(0.5f * (1.0f + std::sin(pr)) * w, CLAMP_EPS, 1.0f - CLAMP_EPS),
            std::clamp(0.5f * (1.0f + std::sin(pg + PHASE_OFFSET_G)) * w, CLAMP_EPS, 1.0f - CLAMP_EPS),
            std::clamp(0.5f * (1.0f + std::sin(pb + PHASE_OFFSET_B)) * w, CLAMP_EPS, 1.0f - CLAMP_EPS)};

        if (bg_mix_buffer_.is_empty()) {
            bg_mix_buffer_ = lfs::core::Tensor::empty({3}, lfs::core::Device::CUDA, lfs::core::DataType::Float32);
        }

        LFS_CUDA_TRY(
            cudaMemcpyAsync(bg_mix_buffer_.ptr<float>(), result, sizeof(result),
                            cudaMemcpyHostToDevice, bg_mix_buffer_.stream()),
            bg_mix_buffer_.stream(), "background modulation: upload mix color");
        return bg_mix_buffer_;
    }

    void Trainer::clearBackgroundImageCache() {
        bg_image_cache_.clear();
        bg_image_cache_bytes_ = 0;
        bg_image_cache_clock_ = 0;
    }

    void Trainer::clear_thin_structure_cache() {
        thin_structure_last_key_ = {};
        thin_structure_workspace_ = {};
        thin_structure_map_buffer_ = {};
        thin_structure_weight_buffer_ = {};
    }

    core::Tensor Trainer::get_thin_structure_map(const int camera_uid, const core::Tensor& image, const float weight,
                                                 const core::Tensor& photometric_mask) {
        if (weight == 0.0f)
            return {};
        using namespace lfs::core;
        LFS_ASSERT(image.ndim() == 3 && image.shape()[0] == 3);
        const size_t height = image.shape()[1], width = image.shape()[2];
        const bool masked = photometric_mask.is_valid() && photometric_mask.numel() > 0;
        const auto mask_mode = masked && params_.optimization.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore
                                   ? kernels::MaskPhotoMode::SegmentAndIgnore
                                   : kernels::MaskPhotoMode::BinaryGt0;
        const ThinStructureMapKey key{camera_uid,
                                      height,
                                      width,
                                      edge_weight_preprocessing_generation_,
                                      masked,
                                      composite_target_alpha_,
                                      mask_mode,
                                      masked ? params_.optimization.mask_threshold : 0.0f,
                                      masked && params_.optimization.invert_masks,
                                      image.data_ptr(),
                                      masked ? photometric_mask.data_ptr() : nullptr};
        if (thin_structure_last_key_ == key && thin_structure_map_buffer_.is_valid() &&
            thin_structure_map_buffer_.dtype() == DataType::UInt8 &&
            thin_structure_map_buffer_.shape() == TensorShape{height, width}) {
            thin_structure_map_buffer_.sync_to_stream(image.stream());
            return thin_structure_map_buffer_;
        }

        if (!thin_structure_map_buffer_.is_valid() ||
            thin_structure_map_buffer_.shape() != TensorShape{height, width} ||
            thin_structure_map_buffer_.dtype() != DataType::UInt8) {
            thin_structure_map_buffer_ = Tensor::empty_exact({height, width}, DataType::UInt8);
        }
        thin_structure_map_buffer_.set_stream(image.stream());

        if (masked)
            kernels::ridge_structure_map(image, thin_structure_map_buffer_, thin_structure_workspace_, photometric_mask, mask_mode);
        else
            kernels::ridge_structure_map(image, thin_structure_map_buffer_, thin_structure_workspace_);

        thin_structure_last_key_ = key;
        return thin_structure_map_buffer_;
    }

    void Trainer::clearEdgeWeightCache() {
        edge_weight_last_key_ = {};
        ++edge_weight_preprocessing_generation_;
        edge_weight_scoring_active_ = false;
        edge_map_buffer_ = {};
    }

    lfs::core::Tensor Trainer::get_edge_weight_map(
        const int camera_uid,
        const lfs::core::Tensor& gt_image,
        const lfs::core::Tensor& photometric_mask) {
        LFS_ASSERT_MSG(gt_image.is_valid() && gt_image.device() == lfs::core::Device::CUDA &&
                           gt_image.ndim() == 3 && gt_image.shape()[0] >= 3,
                       "edge-weight input must be CUDA CHW image data");
        LFS_ASSERT_MSG(gt_image.dtype() == lfs::core::DataType::Float32 ||
                           gt_image.dtype() == lfs::core::DataType::UInt8,
                       "edge-weight input must be float32 or uint8");

        const size_t height = gt_image.shape()[1];
        const size_t width = gt_image.shape()[2];
        LFS_ASSERT_MSG(width == 0 || height <= std::numeric_limits<size_t>::max() / width / sizeof(float),
                       "edge-weight map byte size overflow");
        const lfs::core::TensorShape map_shape{height, width};
        const cudaStream_t stream = gt_image.stream();
        const bool masked = photometric_mask.is_valid() && photometric_mask.numel() > 0;
        const EdgeWeightMapKey key{
            camera_uid, height, width, edge_weight_preprocessing_generation_,
            gt_image.data_ptr(), masked ? photometric_mask.data_ptr() : nullptr};
        if (edge_weight_last_key_ == key && edge_map_buffer_.is_valid() &&
            edge_map_buffer_.shape() == map_shape &&
            edge_map_buffer_.dtype() == lfs::core::DataType::Float32) {
            edge_map_buffer_.sync_to_stream(stream);
            return edge_map_buffer_;
        }

        if (!edge_map_buffer_.is_valid() || edge_map_buffer_.shape() != map_shape ||
            edge_map_buffer_.dtype() != lfs::core::DataType::Float32) {
            edge_map_buffer_ = lfs::core::Tensor::empty_exact(map_shape, lfs::core::DataType::Float32);
        }
        edge_map_buffer_.set_stream(stream);

        kernels::compute_edge_weight_map(
            gt_image, photometric_mask,
            params_.optimization.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore
                ? kernels::MaskPhotoMode::SegmentAndIgnore
                : kernels::MaskPhotoMode::BinaryGt0,
            edge_map_buffer_, stream, nullptr);

        edge_weight_last_key_ = key;
        return edge_map_buffer_;
    }

    lfs::core::Tensor Trainer::get_background_image_for_camera(int width, int height) {
        // Return empty tensor if no background image is loaded
        if (!bg_image_base_.is_valid() || bg_image_base_.is_empty()) {
            return lfs::core::Tensor();
        }

        // Check cache first - key is (height << 32) | width
        const uint64_t cache_key = (static_cast<uint64_t>(height) << 32) | static_cast<uint64_t>(width);
        auto it = bg_image_cache_.find(cache_key);
        if (it != bg_image_cache_.end()) {
            it->second.last_used = ++bg_image_cache_clock_;
            return it->second.tensor;
        }

        // Resize background image to match camera dimensions
        const int src_h = static_cast<int>(bg_image_base_.shape()[1]);
        const int src_w = static_cast<int>(bg_image_base_.shape()[2]);
        const int channels = static_cast<int>(bg_image_base_.shape()[0]);

        // If dimensions match, use the original
        if (src_w == width && src_h == height) {
            return bg_image_base_;
        }

        // Create resized tensor
        auto resized = lfs::core::Tensor::empty(
            {static_cast<size_t>(channels), static_cast<size_t>(height), static_cast<size_t>(width)},
            lfs::core::Device::CUDA,
            lfs::core::DataType::Float32);

        // Use bilinear resize kernel
        kernels::launch_bilinear_resize_chw(
            bg_image_base_.ptr<float>(),
            resized.ptr<float>(),
            channels,
            src_h, src_w,
            height, width,
            resized.stream());

        // Cache only if this physical bucket can fit under the hard byte ceiling.
        // Returned Tensor copies retain storage safely if an older entry is evicted.
        const size_t allocation_bytes = lfs::core::SizeBucketedPool::get_bucket_size(resized.bytes());
        if (allocation_bytes <= BG_IMAGE_CACHE_BUDGET_BYTES) {
            while (!bg_image_cache_.empty() &&
                   bg_image_cache_bytes_ > BG_IMAGE_CACHE_BUDGET_BYTES - allocation_bytes) {
                const auto lru = std::min_element(
                    bg_image_cache_.begin(), bg_image_cache_.end(), [](const auto& left, const auto& right) {
                        return left.second.last_used < right.second.last_used;
                    });
                bg_image_cache_bytes_ -= std::min(bg_image_cache_bytes_, lru->second.allocation_bytes);
                bg_image_cache_.erase(lru);
            }

            bg_image_cache_.emplace(
                cache_key,
                BackgroundImageCacheEntry{
                    .tensor = resized,
                    .allocation_bytes = allocation_bytes,
                    .last_used = ++bg_image_cache_clock_});
            bg_image_cache_bytes_ += allocation_bytes;
            LFS_ASSERT_MSG(
                bg_image_cache_bytes_ <= BG_IMAGE_CACHE_BUDGET_BYTES,
                "Background image cache exceeded its physical byte budget");
        }
        LOG_DEBUG("Background image resized: {}x{} -> {}x{}", src_w, src_h, width, height);

        return resized;
    }

    lfs::core::Tensor Trainer::get_random_background_for_camera(int width, int height, int iteration, float power) {
        const lfs::core::TensorShape shape{3, static_cast<size_t>(height), static_cast<size_t>(width)};

        if (!random_bg_buffer_.is_valid() || random_bg_buffer_.shape() != shape) {
            random_bg_buffer_ = lfs::core::Tensor::empty(shape, lfs::core::Device::CUDA, lfs::core::DataType::Float32);
        }

        kernels::launch_random_background(
            random_bg_buffer_.ptr<float>(),
            height, width,
            static_cast<uint64_t>(iteration),
            random_bg_buffer_.stream(),
            power);

        return random_bg_buffer_;
    }

    BackgroundSH& Trainer::ensure_skybox() {
        if (!skybox_)
            skybox_ = std::make_unique<BackgroundSH>();
        return *skybox_;
    }

    namespace {
        std::shared_ptr<lfs::core::SkyboxSHSnapshot> build_skybox_snapshot_from(
            const BackgroundSH& skybox, const std::uint64_t revision) {
            if (!skybox.values().is_valid())
                return nullptr;
            const int degree = std::clamp(skybox.degree(), 0, BackgroundSH::kMaxDegree);
            const size_t count = static_cast<size_t>(3 * skybox.num_coeffs());
            const auto host_coeffs = skybox.values().slice(0, 0, 1).cpu().contiguous();
            const float* src = host_coeffs.ptr<float>();
            auto snapshot = std::make_shared<lfs::core::SkyboxSHSnapshot>();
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

    std::shared_ptr<const lfs::core::SkyboxSHSnapshot> Trainer::skybox_snapshot() const {
        std::lock_guard lock(skybox_snapshot_mutex_);
        return skybox_snapshot_;
    }

    std::shared_ptr<const lfs::core::SkyboxSHSnapshot> Trainer::capture_skybox_snapshot_locked() const {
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

    float Trainer::random_bg_power_for_camera(const lfs::core::Camera& camera,
                                              const lfs::core::Tensor& gt_image,
                                              const lfs::core::param::OptimizationParameters& opt) {
        if (!opt.bg_match_luminance)
            return 1.0f;
        auto luma_it = camera_mean_luma_.find(camera.uid());
        if (luma_it == camera_mean_luma_.end()) {
            float luma = 0.5f;
            if (gt_image.is_valid() && gt_image.ndim() == 3 && gt_image.shape()[0] >= 3) {
                const auto gt_luma_src =
                    gt_image.dtype() == lfs::core::DataType::UInt8
                        ? gt_image.to(lfs::core::DataType::Float32) / 255.0f
                        : gt_image;
                const auto ch_means = gt_luma_src.mean({1, 2}, false).cpu().to_vector();
                if (ch_means.size() >= 3) {
                    luma = 0.2126f * ch_means[0] + 0.7152f * ch_means[1] + 0.0722f * ch_means[2];
                }
            }
            luma = std::clamp(luma, 0.04f, 0.96f);
            luma_it = camera_mean_luma_.emplace(camera.uid(), luma).first;
        }
        return std::clamp(1.0f / luma_it->second - 1.0f, 0.05f, 20.0f);
    }

    std::optional<BackgroundSHMask> Trainer::skybox_segment_mask(
        lfs::core::Camera& camera, const lfs::core::param::OptimizationParameters& opt) {
        using lfs::core::param::MaskMode;
        if (opt.mask_mode != MaskMode::Segment && opt.mask_mode != MaskMode::SegmentAndIgnore)
            return std::nullopt;
        if (!camera.has_mask() && !(opt.use_alpha_as_mask && camera.has_alpha()))
            return std::nullopt;
        const bool is_seg_ignore = opt.mask_mode == MaskMode::SegmentAndIgnore;
        auto mask = !composite_target_alpha_ && pipelined_mask_.is_valid() && pipelined_mask_.numel() > 0
                        ? pipelined_mask_
                        : camera.load_and_get_mask(params_.dataset.resize_factor, params_.dataset.max_width,
                                                   opt.invert_masks, opt.mask_threshold,
                                                   !is_seg_ignore, true, is_seg_ignore);
        if (!mask.is_valid() || mask.numel() == 0)
            return std::nullopt;
        const int min_dim = std::min(camera.image_width(), camera.image_height());
        const int sky_boundary_radius = min_dim >= 128 ? std::clamp((min_dim + 160) / 320, 2, 6) : 0;
        return BackgroundSHMask{
            .mask = std::move(mask),
            .segment_and_ignore = is_seg_ignore,
            .sky_boundary_radius = sky_boundary_radius};
    }

    lfs::core::Tensor Trainer::get_skybox_background_for_camera(
        const lfs::core::Camera& camera, const int iteration,
        const BackgroundSHMask* mask,
        const float kept_bg_power,
        const lfs::core::param::OptimizationParameters* step_params,
        const lfs::core::Tensor& target_image) {
        auto& skybox = ensure_skybox();
        if (mask && mask->segment_and_ignore && target_image.is_valid()) {
            skybox.render(camera, skybox_bg_buffer_);
            lfs::core::Tensor expected_sky_photo;
            if (step_params) {
                const bool ppisp_on = ppisp_ && step_params->ppisp_active() &&
                                      ppisp_->is_known_frame(camera.uid()) &&
                                      ppisp_->is_known_camera(camera.camera_id());
                const bool grid_on = bilateral_grid_ && step_params->bilateral_grid_active() &&
                                     camera.uid() >= 0 && camera.uid() < bilateral_grid_->num_images();
                const bool grid_active = grid_on &&
                                         (!step_params->use_exposure_correction ||
                                          iteration >= step_params->exposure_correction_grid_start_iter);
                if (step_params->use_exposure_correction) {
                    if (ppisp_on) {
                        expected_sky_photo = ppisp_->apply(
                            skybox_bg_buffer_, camera.camera_id(), camera.uid(), {}, !grid_active);
                    }
                    if (grid_active) {
                        if (expected_sky_photo.is_valid())
                            bilateral_grid_->apply_in_place(expected_sky_photo, camera.uid());
                        else
                            expected_sky_photo = bilateral_grid_->apply(skybox_bg_buffer_, camera.uid());
                    }
                } else {
                    if (grid_on)
                        expected_sky_photo = bilateral_grid_->apply(skybox_bg_buffer_, camera.uid());
                    if (ppisp_on) {
                        expected_sky_photo = ppisp_->apply(
                            expected_sky_photo.is_valid() ? expected_sky_photo : skybox_bg_buffer_,
                            camera.camera_id(), camera.uid());
                    }
                }
            }
            const auto kept = get_random_background_for_camera(
                camera.image_width(), camera.image_height(), iteration, kept_bg_power);
            BackgroundSHDepthPrior depth_prior_desc;
            if (pipelined_depth_.is_valid() && pipelined_depth_.numel() > 0 &&
                pipelined_depth_.dtype() == lfs::core::DataType::Float32) {
                depth_prior_desc.depth = pipelined_depth_;
                if (pipelined_normal_.is_valid() && pipelined_normal_.numel() > 0 &&
                    pipelined_normal_.dtype() == lfs::core::DataType::Float32 &&
                    pipelined_normal_.ndim() == 3 && pipelined_normal_.shape()[0] == 3) {
                    depth_prior_desc.normal = pipelined_normal_;
                }
                if (const auto anchor_it = depth_anchors_.find(camera.uid());
                    anchor_it != depth_anchors_.end() && anchor_it->second.valid &&
                    anchor_it->second.metric_exact) {
                    depth_prior_desc.metric_ssi = true;
                    depth_prior_desc.scale = anchor_it->second.scale;
                    depth_prior_desc.shift = anchor_it->second.shift;
                }
            }
            skybox.apply_kept_background(
                camera, skybox_bg_buffer_, *mask, kept, target_image, expected_sky_photo,
                0.18f, 0.02f, &skybox_sky_like_kept_mask_,
                depth_prior_desc.depth.is_valid() ? &depth_prior_desc : nullptr);
            skybox_sky_like_kept_valid_ = skybox_sky_like_kept_mask_.is_valid();
            return skybox_bg_buffer_;
        }
        skybox_sky_like_kept_valid_ = false;
        lfs::core::Tensor kept;
        if (mask)
            kept = get_random_background_for_camera(camera.image_width(), camera.image_height(), iteration, kept_bg_power);
        skybox.render(camera, skybox_bg_buffer_, mask, kept);
        return skybox_bg_buffer_;
    }

    lfs::Result<void> Trainer::execute_step_prepare_background(TrainStepContext& ctx) {
        const int iter = ctx.iter;
        auto* cam = ctx.cam;
        const auto& step_params = ctx.step_params();
        auto& gt_image = ctx.gt_image;

        edge_weight_last_key_ = {};
        thin_structure_last_key_ = {};
        lfs::core::Tensor* bg_ptr = nullptr;
                {
                    nvtxRangePush("background_for_step");
                    LFS_VRAM_SCOPE("train.background");
                    LOG_VRAM_DIFF("train.background");
                    bg_ptr = &background_for_step(iter);
                    nvtxRangePop();
                }
                const bool rgba_solid_composite =
                    composite_target_alpha_ && pipelined_mask_.is_valid() &&
                    step_params.mask_mode == lfs::core::param::MaskMode::None &&
                    step_params.use_alpha_as_mask;
                lfs::core::Tensor bg_image;
                std::optional<BackgroundSHMask> skybox_mask;
                bool closed_black_skybox = false;
                skybox_sky_like_kept_valid_ = false;
                if (step_params.bg_mode == lfs::core::param::BackgroundMode::Image) {
                    LFS_VRAM_SCOPE("train.background_image");
                    LOG_VRAM_DIFF("train.background_image");
                    bg_image = get_background_image_for_camera(cam->image_width(), cam->image_height());
                } else if (step_params.bg_mode == lfs::core::param::BackgroundMode::Random) {
                    LFS_VRAM_SCOPE("train.random_background");
                    LOG_VRAM_DIFF("train.random_background");
                    const float bg_power = random_bg_power_for_camera(*cam, gt_image, step_params);
                    bg_image = get_random_background_for_camera(cam->image_width(), cam->image_height(), iter, bg_power);
                } else if (step_params.bg_mode == lfs::core::param::BackgroundMode::Skybox) {
                    LFS_VRAM_SCOPE("train.skybox_background");
                    LOG_VRAM_DIFF("train.skybox_background");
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
                            skybox_sky_like_kept_mask_ = {};
                            skybox_sky_like_kept_valid_ = false;
                            if (!skybox_black_bg_.is_valid()) {
                                skybox_black_bg_ = lfs::core::Tensor::zeros(
                                    {3}, lfs::core::Device::CUDA, lfs::core::DataType::Float32);
                            }
                            bg_ptr = &skybox_black_bg_;
                        } else {
                            skybox_mask = skybox_segment_mask(*cam, step_params);
                            const float kept_bg_power =
                                skybox_mask ? random_bg_power_for_camera(*cam, gt_image, step_params) : 1.0f;
                            bg_image = get_skybox_background_for_camera(
                                *cam, iter, skybox_mask ? &*skybox_mask : nullptr, kept_bg_power,
                                &step_params, gt_image);
                        }
                    }
                }
                lfs::core::Tensor& bg = *bg_ptr;

                // Per-camera maps cached from the target must not see a per-iteration background.
                const lfs::core::Tensor source_gt = gt_image;
                lfs::core::Tensor stable_gt = gt_image;
                if (rgba_solid_composite) {
                    const lfs::core::Tensor& composite_bg =
                        step_params.bg_mode == lfs::core::param::BackgroundMode::Skybox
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

    lfs::Result<void> Trainer::execute_step_render_tile(TrainStepContext& ctx) {
        const int iter = ctx.iter;
        auto* cam = ctx.cam;
        const auto& step_params = ctx.step_params();
        const auto& gt_image = ctx.gt_image;
        const auto& stable_gt = ctx.stable_gt;
        const auto& bg_image = ctx.bg_image;
        lfs::core::Tensor& bg = *ctx.bg_ptr;
        auto& current_phase = *ctx.current_phase;
        const auto& normal_loss_weight_now = ctx.normal_loss_weight_now;
        const bool normal_supervision_started = ctx.normal_supervision_started;

                    if (auto& model = strategy_->get_model(); model.has_frozen_ranges()) {
                        const std::unique_lock model_write_lock(model_access_mutex_);
                        if (noise_infill_step(model, params_.optimization, iter))
                            strategy_->restart_mean_lr();
                    }

                    lfs::core::Tensor gt_tile = gt_image;
                    lfs::core::Tensor bg_tile;
                    if (bg_image.is_valid() && !bg_image.is_empty()) {
                        bg_tile = bg_image;
                    }

                    // Render the tile
                    nvtxRangePush("rasterize_forward");
                    PerfBenchCollector::phase_mark(PerfBenchCollector::PhaseBoundary::FwdBegin, iter);

                    RenderOutput output;
                    std::optional<GsplatRasterizeContext> gsplat_ctx;

                    // A camera inside the crop box weights its pixels by the surface they show, which
                    // needs the rendered depth.
                    const bool roi_surface_weights = cropbox_ &&
                                                     params_.optimization.cropbox_loss_weight < 1.0f &&
                                                     cropbox_contains_camera(*cam);

                    {
                        LFS_VRAM_SCOPE("train.rasterize_forward");
                        LOG_VRAM_DIFF("train.rasterize_forward");
                        current_phase = StepPhase::Forward;
                        // Ignored pixels carry no loss, so GUT skips the sub-tiles that have
                        // no kept pixel nearby. GSPLAT_GUT_MASK_CULL=0 renders the whole frame.
                        static const bool mask_cull_enabled = [] {
                            const char* value = std::getenv("GSPLAT_GUT_MASK_CULL");
                            return value == nullptr || value[0] != '0';
                        }();
                        lfs::core::Tensor cull_weights;
                        if (mask_cull_enabled &&
                            (step_params.mask_mode == lfs::core::param::MaskMode::Ignore ||
                             step_params.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore) &&
                            !composite_target_alpha_ && pipelined_mask_.is_valid() &&
                            pipelined_mask_.dtype() == lfs::core::DataType::Float32 &&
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
                                    1.0f, step_params.mip_filter,
                                    (normal_loss_weight_now > 0.f ||
                                     (normal_supervision_started &&
                                      (step_params.normal_consistency_weight > 0.f ||
                                       step_params.depth_distortion_weight > 0.f ||
                                       (las_prior_sidecar_ && las_prior_sidecar_->metric_aligned &&
                                        step_params.use_depth_loss && step_params.depth_loss_weight > 0.f))))
                                        ? GsplatRenderMode::RGB_D_N
                                    : ((step_params.use_depth_loss && step_params.depth_loss_weight > 0.f) ||
                                       roi_surface_weights)
                                        ? GsplatRenderMode::RGB_D
                                        : GsplatRenderMode::RGB,
                                    true, bg_tile, cull_weights, nullptr, cull_margin, sb_active_this_iter);
                                if (!rasterize_result) {
                                    auto typed = lfs::from_legacy_expected<
                                        std::pair<RenderOutput, GsplatRasterizeContext>>(
                                        std::move(rasterize_result),
                                        lfs::LegacyErrorContext{
                                            .code = lfs::ErrorCode::Internal,
                                            .domain = lfs::ErrorDomain::Rendering,
                                            .operation = "gsplat_rasterize_forward",
                                            .source = LFS_SOURCE_SITE_CURRENT(),
                                        });
                                    if (!typed) {
                                        nvtxRangePop(); // rasterize_forward
                                        return lfs::Status::failure(std::move(typed).error());
                                    }
                                    auto gut_result = std::move(typed).value();
                                    output = std::move(gut_result.first);
                                    gsplat_ctx.emplace(std::move(gut_result.second));
                                } else {
                                    output = std::move(rasterize_result->first);
                                    gsplat_ctx.emplace(std::move(rasterize_result->second));
                                }
                                break;
                            } catch (const lfs::Exception& exception) {
                                const lfs::Error forward_error = exception.error();
                                const RetryDecision decision = classify_forward_retry(
                                    forward_error, forward_stamp, forward_attempts);
                                if (decision == RetryDecision::DoNotRetry) {
                                    nvtxRangePop(); // rasterize_forward
                                    return lfs::Status::failure(forward_error);
                                }
                                LOG_ERROR(
                                    "GUT forward exhausted a resource (attempt {}): {}",
                                    forward_attempts, forward_error.detail());
                                if (lfs::Status recovery = recover_from_oom(forward_error);
                                    !recovery) {
                                    nvtxRangePop(); // rasterize_forward
                                    return lfs::Status::failure(std::move(recovery).error());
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
} // namespace lfs::training
