/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "trainer_step_internal.hpp"
#include "lfs/kernels/camera_veiling_glare.cuh"

namespace lfs::training {
    using namespace trainer_detail;
    void Trainer::add_gradient_residual(
        const core::Tensor& corrected, const core::Tensor& target,
        const core::Tensor& raw, const core::Tensor& pixel_weight,
        const core::param::OptimizationParameters& params, const int iteration,
        core::Tensor& loss, core::Tensor& grad_corrected, std::optional<RawGradientResidual>& raw_residual,
        const float frame_weight) {
        const float effective_weight = params.gradient_loss_weight * frame_weight;
        if (!(effective_weight > 0.0f) || iteration < kernels::GRADIENT_LOSS_START_STEP)
            return;
        if (raw.is_valid() && raw.numel() > 0) {
            raw_residual = RawGradientResidual{
                .raw = raw, .target = target, .pixel_weight = pixel_weight, .weight = effective_weight};
            return;
        }
        if (!grad_corrected.is_valid())
            grad_corrected = core::Tensor::zeros_like(corrected);
        const auto term = kernels::gradient_residual_loss_gradient(
            corrected, target, pixel_weight, grad_corrected, effective_weight,
            gradient_residual_workspace_);
        loss = loss + term;
    }

    // The training image terms over the crop box region only, for the reported loss. The pixel
    // weights follow compute_photometric_loss_with_mask with the region in place of the ROI weights:
    // user masks, thin-structure emphasis, decoupled appearance SSIM and the gradient residual.
    core::Tensor Trainer::report_region_image_loss(
        const core::Tensor& corrected, const core::Tensor& raw, const core::Tensor& target,
        const core::Tensor& mask, const core::Tensor& region, const core::Tensor& structure_map,
        const core::param::OptimizationParameters& params, const int iteration,
        const core::Tensor& mask_regularization_loss) {
        using core::param::MaskMode;
        const auto mode = params.mask_mode;
        const bool user_masks_photometric =
            mask.is_valid() && mask.numel() > 0 &&
            (mode == MaskMode::Segment || mode == MaskMode::Ignore || mode == MaskMode::SegmentAndIgnore);
        const core::Tensor base_weight = losses::fuse_photometric_mask_weight(
            roi_report_mask_, user_masks_photometric ? (mask.ndim() == 3 ? mask.squeeze(0) : mask) : core::Tensor{},
            region, mode == MaskMode::SegmentAndIgnore);
        core::Tensor weight = base_weight;
        float denominator = 0.0f;
        core::Tensor denominator_weight;
        if (structure_map.is_valid()) {
            kernels::structure_photometric_weight(structure_map, base_weight, roi_report_structure_weight_,
                                                  params.thin_structure_weight, false);
            weight = roi_report_structure_weight_;
            if (is_device_denominator_weight(base_weight))
                denominator_weight = base_weight;
            else
                denominator = kernels::structure_base_denominator(
                    base_weight, static_cast<int>(target.shape()[1]), static_cast<int>(target.shape()[2]),
                    params.lambda_dssim > 0.0f);
        }
        const bool decoupled = raw.is_valid() && raw.numel() > 0 && params.lambda_dssim > 0.0f;
        kernels::masked_fused_l1_ssim_value(corrected, decoupled ? raw : core::Tensor{}, target, weight,
                                            params.lambda_dssim, roi_report_loss_, denominator,
                                            denominator_weight);
        auto loss = roi_report_loss_.loss;
        if (params.gradient_loss_weight > 0.0f && iteration >= kernels::GRADIENT_LOSS_START_STEP) {
            const auto& image = raw.is_valid() && raw.numel() > 0 ? raw : corrected;
            loss = loss + kernels::gradient_residual_loss(image, target, base_weight, params.gradient_loss_weight,
                                                          roi_report_residual_);
        }
        // Mask penalties keep their training weights, like the other regularizers. They were
        // included in the image loss being replaced, but are not part of the forward-only RGB loss.
        return mask_regularization_loss.is_valid() ? loss + mask_regularization_loss : loss;
    }

    void Trainer::select_blur_tolerant_ssim(const core::param::OptimizationParameters& params,
                                            const core::Tensor& gt_image, const bool in_popspa) {
        blur_sigma_ = 0.0f;
        if (in_popspa || !core::param::is_mrnf_strategy(params.strategy) || !(params.lambda_dssim > 0.0f) ||
            gt_image.ndim() < 2)
            return;
        const int height = static_cast<int>(gt_image.shape()[gt_image.ndim() - 2]);
        const int width = static_cast<int>(gt_image.shape()[gt_image.ndim() - 1]);
        blur_sigma_ = kernels::blur_tolerant_ssim_sigma(height, width);
        if (std::ranges::find(blur_sigma_logged_sizes_, std::pair{width, height}) != blur_sigma_logged_sizes_.end())
            return;
        blur_sigma_logged_sizes_.emplace_back(width, height);
        if (blur_sigma_ > 0.0f)
            LOG_INFO("MRNF blur-tolerant SSIM: {}x{} photos, blur sigma {:.4f} (radius {})", width, height, blur_sigma_,
                     static_cast<int>(std::ceil(3.0 * blur_sigma_)));
        else
            LOG_INFO("MRNF blur-tolerant SSIM: {}x{} photos, blur sigma 0 (plain SSIM below a short side of {} pixels)",
                     width, height, kernels::BLUR_TOLERANT_SSIM_MIN_SHORT_SIDE);
    }

    // Compute photometric loss AND gradient manually
    std::expected<Trainer::PhotometricLossResult, std::string> Trainer::compute_photometric_loss_with_gradient(
        const lfs::core::Tensor& corrected,
        const lfs::core::Tensor& gt_image,
        const lfs::core::param::OptimizationParameters& opt_params,
        const lfs::core::Tensor& raw_rendered, const int iteration, CalibrationCorrection* fit,
        const std::optional<float> frame_weight_sidecar) {
        const float frame_weight = resolve_frame_photometric_weight(frame_weight_sidecar);
        // With SSIM the unmasked loss uses valid padding: pixels within 5 of the edge have no term of their own.
        const int photometric_valid_padding = opt_params.lambda_dssim > 0 ? 5 : 0;
        const auto photometric_value_count = [&] {
            const auto h = gt_image.shape()[1], w = gt_image.shape()[2];
            const bool padded = photometric_valid_padding > 0;
            return float(3 * (padded && h > 10 ? h - 10 : h) * (padded && w > 10 ? w - 10 : w));
        };
        const bool use_decoupled_appearance_loss =
            raw_rendered.is_valid() &&
            raw_rendered.numel() > 0 &&
            opt_params.lambda_dssim > 0.0f;

        if (blur_sigma_ > 0.0f) {
            auto result = kernels::blur_tolerant_loss(
                corrected, use_decoupled_appearance_loss ? raw_rendered : core::Tensor{}, gt_image, core::Tensor{},
                opt_params.lambda_dssim, blur_sigma_, photometric_loss_.arena());
            auto grad_corrected = corrected.ndim() == 3 ? result.grad_corrected.squeeze(0) : result.grad_corrected;
            scale_photometric_outputs(result.loss, grad_corrected, &result.raw, frame_weight);
            std::optional<RawGradientResidual> raw_residual;
            if (fit)
                fit->accumulate(corrected, grad_corrected, {}, photometric_value_count(), photometric_valid_padding,
                                result.raw ? &*result.raw : nullptr, nullptr, loss_step_scratch_);
            add_gradient_residual(corrected, gt_image, raw_rendered, {}, opt_params, iteration, result.loss,
                                  grad_corrected, raw_residual, frame_weight);
            return PhotometricLossResult{
                .loss = result.loss,
                .grad_corrected = grad_corrected,
                .raw_gradient = result.raw,
                .raw_residual = raw_residual};
        }

        if (use_decoupled_appearance_loss) {
            auto& decoupled_ws = photometric_loss_.arena().decoupled();
            auto [loss_tensor, ctx] = lfs::training::kernels::decoupled_fused_l1_ssim_forward(
                corrected, raw_rendered, gt_image, opt_params.lambda_dssim, decoupled_ws,
                /*apply_valid_padding=*/true);
            auto grads = lfs::training::kernels::decoupled_fused_l1_ssim_backward(ctx, decoupled_ws);

            if (corrected.ndim() == 3) {
                grads.grad_corrected = grads.grad_corrected.squeeze(0);
            }

            std::optional<RawGradientResidual> raw_residual;
            std::optional<lfs::training::kernels::DecoupledRawGradient> raw_gradient =
                lfs::training::kernels::decoupled_raw_gradient(ctx);
            scale_photometric_outputs(loss_tensor, grads.grad_corrected, &raw_gradient, frame_weight);
            if (fit) {
                if (!raw_gradient->precomputed.is_valid() && loss_step_scratch_ && grads.grad_corrected.is_valid()) {
                    const size_t bytes = grads.grad_corrected.numel() * sizeof(float);
                    if (char* const memory = loss_step_scratch_(bytes)) {
                        auto precomputed = lfs::core::Tensor::from_blob(
                            memory, grads.grad_corrected.shape(), lfs::core::Device::CUDA,
                            lfs::core::DataType::Float32, lfs::core::getCurrentCUDAStream());
                        lfs::training::kernels::compute_decoupled_raw_gradient(
                            *raw_gradient, precomputed);
                        raw_gradient->precomputed = std::move(precomputed);
                        raw_gradient->scale = 1.0f;
                    }
                }
                fit->accumulate(corrected, grads.grad_corrected, {}, photometric_value_count(),
                                photometric_valid_padding, &*raw_gradient, nullptr, loss_step_scratch_);
            }
            add_gradient_residual(corrected, gt_image, raw_rendered, {}, opt_params, iteration,
                                  loss_tensor, grads.grad_corrected, raw_residual, frame_weight);
            return PhotometricLossResult{
                .loss = loss_tensor,
                .grad_corrected = grads.grad_corrected,
                .raw_gradient = raw_gradient,
                .raw_residual = raw_residual};
        }

        lfs::training::losses::PhotometricLoss::Params params{.lambda_dssim = opt_params.lambda_dssim};
        auto result = photometric_loss_.forward(corrected, gt_image, params);
        if (!result) {
            return std::unexpected(result.error());
        }
        auto [loss_tensor, ctx] = *result;
        scale_photometric_outputs(loss_tensor, ctx.grad_image, nullptr, frame_weight);
        std::optional<RawGradientResidual> raw_residual;
        if (fit)
            fit->accumulate(corrected, ctx.grad_image, {}, photometric_value_count(), photometric_valid_padding);
        add_gradient_residual(corrected, gt_image, raw_rendered, {}, opt_params, iteration,
                              loss_tensor, ctx.grad_image, raw_residual, frame_weight);
        return PhotometricLossResult{
            .loss = loss_tensor,
            .grad_corrected = ctx.grad_image,
            .raw_residual = raw_residual};
    }

    lfs::Status Trainer::refresh_masks_from_dataset() {
        if (params_.optimization.mask_mode == lfs::core::param::MaskMode::None) {
            return {};
        }

        std::vector<std::shared_ptr<lfs::core::Camera>> cameras;
        if (train_dataset_) {
            const auto& train_cams = train_dataset_->get_cameras();
            cameras.insert(cameras.end(), train_cams.begin(), train_cams.end());
        }
        if (val_dataset_) {
            const auto& val_cams = val_dataset_->get_cameras();
            cameras.insert(cameras.end(), val_cams.begin(), val_cams.end());
        }
        if (cameras.empty()) {
            return {};
        }

        const auto associated = lfs::io::associate_dataset_masks(
            cameras,
            params_.dataset.data_path,
            {.fail_on_ambiguous_mask = true, .images_folder = params_.dataset.images},
            &mask_discovery_cache_);
        if (!associated) {
            return lfs::Status::failure(associated.error());
        }
        if (associated->masks_bound > 0) {
            LOG_INFO("Discovered and bound {} mask file(s) from dataset folder",
                     associated->masks_bound);
        }
        return {};
    }

    std::expected<void, std::string> Trainer::validate_masks() {
        const auto& opt = params_.optimization;
        if (opt.mask_mode == lfs::core::param::MaskMode::None) {
            return {};
        }
        if (auto refreshed = refresh_masks_from_dataset(); !refreshed) {
            return std::unexpected(std::string(refreshed.error().user_message()));
        }

        // Segment and ignore does not support mask invert
        if (opt.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore && opt.invert_masks) {
            LOG_WARN("invert_masks is ignored in SegmentAndIgnore mode (would scramble the mask bands)");
            params_.optimization.invert_masks = false;
        }

        // AlphaConsistent evaluation does not use masks. With eval_all, the
        // validation cameras are already included in the training set.
        const bool validate_eval = !opt.eval_all && opt.mask_mode != lfs::core::param::MaskMode::AlphaConsistent;
        for (const auto* dataset : {train_dataset_.get(), validate_eval ? val_dataset_.get() : nullptr}) {
            if (!dataset)
                continue;
            for (const auto& cam : dataset->get_cameras()) {
                if (!cam || cam->has_in_memory_mask() || !cam->has_mask())
                    continue;
                // Masks can be enabled after loading. Compare actual file sizes,
                // since camera metadata may describe a larger source image.
                const auto [img_w, img_h, img_c] = lfs::core::get_image_info(cam->image_path());
                const auto [mask_w, mask_h, mask_c] = lfs::core::get_image_info(cam->mask_path());
                if (img_w != mask_w || img_h != mask_h) {
                    return std::unexpected(std::format(
                        "Mask '{}' is {}x{} but image '{}' is {}x{}",
                        lfs::core::path_to_utf8(cam->mask_path().filename()), mask_w, mask_h,
                        cam->image_name(), img_w, img_h));
                }
            }
        }

        size_t alpha_count = 0;
        size_t masks_found = 0;
        for (const auto& cam : train_dataset_->get_cameras()) {
            if (cam && cam->has_alpha())
                ++alpha_count;
            if (cam && cam->has_mask())
                ++masks_found;
        }

        // Sidecar masks take precedence over the alpha channel (see dataset prefetch),
        // so report them first; alpha-as-mask only covers cameras without a sidecar.
        if (masks_found > 0) {
            LOG_INFO("Found {} masks{}", masks_found, opt.invert_masks ? " (inverted)" : "");
            return {};
        }

        if (opt.use_alpha_as_mask && alpha_count > 0) {
            LOG_INFO("Using alpha channel as mask source ({}/{} cameras){}",
                     alpha_count, train_dataset_->get_cameras().size(),
                     opt.invert_masks ? " (inverted)" : "");
            return {};
        }

        // A day of a masked capture can have no masked photo; it trains unmasked, as it did in the run over all days.
        if (params_.dataset.capture_day && scene_ &&
            std::ranges::any_of(scene_->getAllCameras(), [&](const auto& cam) {
                return cam && (cam->has_mask() || (opt.use_alpha_as_mask && cam->has_alpha()));
            })) {
            LOG_INFO("No photo of {} has a mask; they train unmasked, as in the run over all days",
                     format_capture_day(*params_.dataset.capture_day));
            return {};
        }

        const auto path_str = lfs::core::path_to_utf8(params_.dataset.data_path);
        if (opt.use_alpha_as_mask) {
            return std::unexpected(std::format(
                "Mask mode enabled with use_alpha_as_mask but no images have alpha and no mask files found in {}/masks/",
                path_str));
        }
        return std::unexpected(std::format(
            "Mask mode enabled but no masks found in {}/masks/",
            path_str));
    }

    std::expected<Trainer::MaskLossResult, std::string> Trainer::compute_photometric_loss_with_mask(
        const lfs::core::Tensor& corrected,
        const lfs::core::Tensor& gt_image,
        const lfs::core::Tensor& mask,
        const lfs::core::Tensor& roi_weight,
        const lfs::core::Tensor& alpha,
        const lfs::core::param::OptimizationParameters& opt_params,
        const lfs::core::Tensor& raw_rendered,
        const lfs::core::Tensor& structure_map, const int iteration, CalibrationCorrection* fit,
        const std::optional<float> frame_weight_sidecar,
        const lfs::core::Tensor* opacity_roi_weight) {

        using namespace lfs::core;
        constexpr float ALPHA_CONSISTENCY_WEIGHT = 10.0f;

        const auto mode = opt_params.mask_mode;
        const bool has_user_mask = mask.is_valid() && mask.numel() > 0;
        const bool has_roi_weight = roi_weight.is_valid() && roi_weight.numel() > 0;
        const float frame_weight = resolve_frame_photometric_weight(frame_weight_sidecar);
        const Tensor mask_2d =
            has_user_mask && mask.ndim() == 3 ? mask.squeeze(0) : mask;

        if (has_roi_weight) {
            LFS_ASSERT_MSG(
                roi_weight.dtype() == DataType::Float32 && roi_weight.ndim() == 2,
                "crop box ROI weight must be a 2D Float32 tensor");
        }

        const bool user_masks_photometric =
            has_user_mask &&
            (mode == param::MaskMode::Segment ||
             mode == param::MaskMode::Ignore ||
             mode == param::MaskMode::SegmentAndIgnore);

        const bool normal_terms_on =
            (opt_params.use_normal_loss && opt_params.normal_loss_weight > 0.0f) ||
            (opt_params.use_depth_loss && opt_params.depth_loss_weight > 0.0f) ||
            opt_params.normal_consistency_weight > 0.0f ||
            opt_params.depth_distortion_weight > 0.0f ||
            opt_params.color_variance_weight > 0.0f;

        // Fused mask preprocess: SegmentAndIgnore band remap + optional ROI → one kernel.
        // Steady state is allocation-free via mask_preprocess_workspace_ (grow-only).
        const Tensor base_photometric_weight = losses::fuse_photometric_mask_weight(
            mask_preprocess_workspace_,
            user_masks_photometric ? mask_2d : Tensor{},
            roi_weight,
            mode == param::MaskMode::SegmentAndIgnore,
            user_masks_photometric && normal_terms_on);

        const Tensor& effective_base_weight = base_photometric_weight;

        Tensor photometric_weight = effective_base_weight;
        float base_denominator = 0.0f;
        Tensor base_denominator_weight;
        if (structure_map.is_valid()) {
            kernels::structure_photometric_weight(
                structure_map, effective_base_weight, thin_structure_weight_buffer_,
                opt_params.thin_structure_weight,
                !effective_base_weight.is_valid() && opt_params.lambda_dssim > 0.0f);
            photometric_weight = thin_structure_weight_buffer_;
            // Float base weights normalize the structure-weighted loss on the device.
            if (is_device_denominator_weight(effective_base_weight))
                base_denominator_weight = effective_base_weight;
            else
                base_denominator = kernels::structure_base_denominator(
                    effective_base_weight, static_cast<int>(gt_image.shape()[1]),
                    static_cast<int>(gt_image.shape()[2]), opt_params.lambda_dssim > 0.0f);
        }

        Tensor loss, grad_corrected, grad_alpha, mask_regularization_loss;
        std::optional<lfs::training::kernels::DecoupledRawGradient> raw_gradient;
        std::optional<RawGradientResidual> raw_residual;
        const bool use_decoupled_appearance_loss =
            raw_rendered.is_valid() &&
            raw_rendered.numel() > 0 &&
            opt_params.lambda_dssim > 0.0f;

        if (photometric_weight.is_valid()) {
            float mask_normalization = 0.0f;
            Tensor mask_normalization_device;
            if (blur_sigma_ > 0.0f) {
                auto result = kernels::blur_tolerant_loss(
                    corrected, use_decoupled_appearance_loss ? raw_rendered : Tensor{}, gt_image, photometric_weight,
                    opt_params.lambda_dssim, blur_sigma_, photometric_loss_.arena(), base_denominator, base_denominator_weight);
                mask_normalization = result.mask_sum_value;
                mask_normalization_device = result.mask_sum;
                grad_corrected = result.grad_corrected;
                raw_gradient = result.raw;
                loss = result.loss;

                if (grad_corrected.ndim() == 4 && corrected.ndim() == 3) {
                    grad_corrected = grad_corrected.squeeze(0);
                }
            } else if (use_decoupled_appearance_loss) {
                auto& masked_decoupled_ws = photometric_loss_.arena().masked_decoupled();
                auto [loss_tensor, ctx] = lfs::training::kernels::masked_decoupled_fused_l1_ssim_forward(
                    corrected, raw_rendered, gt_image, photometric_weight, opt_params.lambda_dssim,
                    masked_decoupled_ws, base_denominator, base_denominator_weight);
                mask_normalization = ctx.mask_sum_value;
                mask_normalization_device = ctx.mask_sum;
                auto grads = lfs::training::kernels::masked_decoupled_fused_l1_ssim_backward(
                    ctx, masked_decoupled_ws);

                grad_corrected = grads.grad_corrected;
                raw_gradient = lfs::training::kernels::decoupled_raw_gradient(ctx);
                loss = loss_tensor;

                if (grad_corrected.ndim() == 4 && corrected.ndim() == 3) {
                    grad_corrected = grad_corrected.squeeze(0);
                }
            } else {
                auto& masked_ws = photometric_loss_.arena().masked_fused();
                auto [loss_tensor, ctx] = lfs::training::kernels::masked_fused_l1_ssim_forward(
                    corrected, gt_image, photometric_weight, opt_params.lambda_dssim, masked_ws, base_denominator,
                    base_denominator_weight);
                mask_normalization = ctx.mask_sum_value;
                mask_normalization_device = ctx.mask_sum;
                grad_corrected = lfs::training::kernels::masked_fused_l1_ssim_backward(ctx, masked_ws);
                loss = loss_tensor;

                if (grad_corrected.ndim() == 4 && corrected.ndim() == 3) {
                    grad_corrected = grad_corrected.squeeze(0);
                }
            }

            scale_photometric_outputs(loss, grad_corrected, &raw_gradient, frame_weight);

            if (fit) {
                if (raw_gradient && !raw_gradient->precomputed.is_valid() && loss_step_scratch_ &&
                    grad_corrected.is_valid()) {
                    const size_t bytes = grad_corrected.numel() * sizeof(float);
                    if (char* const memory = loss_step_scratch_(bytes)) {
                        auto precomputed = lfs::core::Tensor::from_blob(
                            memory, grad_corrected.shape(), lfs::core::Device::CUDA,
                            lfs::core::DataType::Float32, lfs::core::getCurrentCUDAStream());
                        lfs::training::kernels::compute_decoupled_raw_gradient(
                            *raw_gradient, precomputed);
                        raw_gradient->precomputed = std::move(precomputed);
                        raw_gradient->scale = 1.0f;
                    }
                }
                fit->accumulate(corrected, grad_corrected, photometric_weight, mask_normalization, 0,
                                raw_gradient ? &*raw_gradient : nullptr, &mask_normalization_device, loss_step_scratch_);
            }

            if (has_user_mask && mode == param::MaskMode::Ignore)
                check_empty_ignore_mask(mask_normalization, mask_normalization_device);

            if (has_user_mask &&
                (mode == param::MaskMode::Segment || mode == param::MaskMode::SegmentAndIgnore) &&
                alpha.is_valid()) {
                const Tensor alpha_2d = alpha.ndim() == 3 ? alpha.squeeze(0) : alpha;
                // Fused: band remap + (1-mask)^power + mean/grad (single kernel).
                const Tensor effective_opacity_roi =
                    opacity_roi_weight ? *opacity_roi_weight : roi_weight;
                const bool apply_solid_barrier =
                    mode == param::MaskMode::SegmentAndIgnore &&
                    opt_params.bg_mode == param::BackgroundMode::Skybox &&
                    opt_params.mask_opacity_penalty_weight > 0.0f;
                const float solid_scale =
                    apply_solid_barrier ? (0.10f * opt_params.mask_opacity_penalty_weight) : 0.0f;
                lfs::core::Tensor solid_override;
                if (apply_solid_barrier && !mask_solid_band_authored_ &&
                    legacy_solid_mask_.is_valid() && legacy_solid_mask_.shape() == mask_2d.shape()) {
                    legacy_solid_mask_.sync_to_stream(lfs::core::getCurrentCUDAStream());
                    solid_override = legacy_solid_mask_;
                }
                const auto penalty = losses::fuse_mask_opacity_penalty(
                    mask_preprocess_workspace_,
                    alpha_2d,
                    mask_2d,
                    effective_opacity_roi,
                    opt_params.mask_opacity_penalty_power,
                    opt_params.mask_opacity_penalty_weight,
                    mode == param::MaskMode::SegmentAndIgnore,
                    opt_params.bg_mode == param::BackgroundMode::Skybox,
                    solid_scale,
                    solid_override);
                grad_alpha = penalty.grad_alpha;
                loss = loss + penalty.loss;
                mask_regularization_loss = penalty.loss;
            }
        } else {
            auto fallback = compute_photometric_loss_with_gradient(
                corrected, gt_image, opt_params, raw_rendered, iteration, fit, frame_weight_sidecar);
            if (!fallback) {
                return std::unexpected(fallback.error());
            }
            if (has_user_mask && mode == param::MaskMode::AlphaConsistent) {
                loss = fallback->loss;
                grad_corrected = fallback->grad_corrected;
                raw_gradient = fallback->raw_gradient;
                raw_residual = fallback->raw_residual;
            } else {
                return MaskLossResult{
                    .loss = fallback->loss,
                    .grad_corrected = fallback->grad_corrected,
                    .raw_gradient = fallback->raw_gradient,
                    .raw_residual = fallback->raw_residual,
                    .grad_alpha = {}};
            }
        }

        if (has_user_mask && mode == param::MaskMode::AlphaConsistent && alpha.is_valid()) {
            const Tensor alpha_2d = alpha.ndim() == 3 ? alpha.squeeze(0) : alpha;
            // Fused: abs/sign + optional ROI + mean/grad (single kernel).
            const auto alpha_term = losses::fuse_alpha_consistent(
                mask_preprocess_workspace_,
                alpha_2d,
                mask_2d,
                roi_weight,
                ALPHA_CONSISTENCY_WEIGHT);
            loss = loss + alpha_term.loss;
            grad_alpha = alpha_term.grad_alpha;
            mask_regularization_loss = alpha_term.loss;
        }

        if (photometric_weight.is_valid())
            add_gradient_residual(corrected, gt_image, raw_rendered, effective_base_weight,
                                  opt_params, iteration, loss, grad_corrected, raw_residual, frame_weight);

        return MaskLossResult{
            .loss = loss,
            .grad_corrected = grad_corrected,
            .raw_gradient = raw_gradient,
            .raw_residual = raw_residual,
            .grad_alpha = grad_alpha,
            .normal_pixel_weight = user_masks_photometric && normal_terms_on ? base_photometric_weight : Tensor{},
            .mask_regularization_loss = mask_regularization_loss};
    }

    // Returns GPU tensor for loss - NO SYNC!
    std::expected<lfs::core::Tensor, std::string> Trainer::compute_scale_reg_loss(
        lfs::core::SplatData& splatData,
        AdamOptimizer& optimizer,
        const lfs::core::param::OptimizationParameters& opt_params) {
        lfs::training::losses::ScaleRegularization::Params params{.weight = opt_params.scale_reg};
        return lfs::training::losses::ScaleRegularization::forward(splatData.scaling_raw(), optimizer.get_grad(ParamType::Scaling), params);
    }

    // Returns GPU tensor for loss - NO SYNC!
    std::expected<lfs::core::Tensor, std::string> Trainer::compute_opacity_reg_loss(
        lfs::core::SplatData& splatData,
        AdamOptimizer& optimizer,
        const lfs::core::param::OptimizationParameters& opt_params) {
        lfs::training::losses::OpacityRegularization::Params params{.weight = opt_params.opacity_reg};
        return lfs::training::losses::OpacityRegularization::forward(splatData.opacity_raw(), optimizer.get_grad(ParamType::Opacity), params);
    }

    void Trainer::check_empty_ignore_mask(const float host_value, const lfs::core::Tensor& device_value) {
        if (empty_ignore_mask_warned_)
            return;
        float value = host_value;
        if (value <= 0.0f) {
            if (!mask_norm_pinned_ || !mask_norm_done_ || !device_value.is_valid())
                return;
            // A finished copy from an earlier view is checked now; one still in flight is left alone.
            if (mask_norm_in_flight_) {
                if (cudaEventQuery(mask_norm_done_) != cudaSuccess)
                    return;
                mask_norm_in_flight_ = false;
                value = *mask_norm_pinned_;
            }
            const cudaStream_t stream = lfs::core::getCurrentCUDAStream();
            if (cudaMemcpyAsync(mask_norm_pinned_, device_value.ptr<float>(), sizeof(float),
                                cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
                cudaEventRecord(mask_norm_done_, stream) == cudaSuccess)
                mask_norm_in_flight_ = true;
            if (value <= 0.0f)
                return;
        }
        // The loss divides by this normalization; epsilon alone means no contributing pixels.
        if (value <= kernels::SSIM_EPSILON) {
            empty_ignore_mask_warned_ = true;
            LOG_WARN("Effective ignore mask excludes every pixel in a training view: no photometric supervision. "
                     "If all views are masked out, zero loss does not indicate a trained model. "
                     "Check mask threshold and inversion.");
        }
    }

    void Trainer::flush_empty_ignore_mask_check() {
        if (!mask_norm_in_flight_)
            return;
        mask_norm_in_flight_ = false;
        if (cudaEventSynchronize(mask_norm_done_) == cudaSuccess)
            check_empty_ignore_mask(*mask_norm_pinned_, {});
    }

    void Trainer::submitLossReadback(const lfs::core::Tensor& total_loss, int iter,
                                     const lfs::core::Tensor& region_weight,
                                     const LossBreakdownTensors& breakdown) {
        LossReadbackSlot& slot = loss_slots_[loss_slot_head_];
        if (!slot.pinned || !slot.done) {
            return;
        }
        if (slot.in_flight) {
            // Ring full: the GPU is LOSS_RING submit intervals behind —
            // explicit backpressure instead of silently dropping the sample.
            // The caller harvests right before submitting, so this slot's
            // value was already consumed once the event completes.
            LFS_CUDA_LOG_TEARDOWN(cudaEventSynchronize(slot.done), nullptr,
                                  "loss readback: drain ring slot");
            slot.in_flight = false;
        }
        // The slot is not in flight, so the host may write it before queuing the copies.
        slot.pinned[kLossRegionWeight] = 1.0f;
        for (size_t idx = kLossPhoto; idx < kLossSlotFloats; ++idx) {
            slot.pinned[idx] = 0.0f;
        }
        if (cudaMemcpyAsync(slot.pinned + kLossTotal, total_loss.ptr<float>(), sizeof(float),
                            cudaMemcpyDeviceToHost, training_stream_) != cudaSuccess) {
            return;
        }
        if (region_weight.is_valid() &&
            cudaMemcpyAsync(slot.pinned + kLossRegionWeight, region_weight.ptr<float>(), sizeof(float),
                            cudaMemcpyDeviceToHost, training_stream_) != cudaSuccess) {
            return;
        }
        const auto copy_scalar = [&](const size_t idx, const lfs::core::Tensor& tensor) {
            if (!tensor.is_valid() || tensor.numel() == 0 ||
                tensor.device() != lfs::core::Device::CUDA ||
                tensor.dtype() != lfs::core::DataType::Float32) {
                return;
            }
            tensor.sync_to_stream(training_stream_);
            (void)cudaMemcpyAsync(slot.pinned + idx, tensor.ptr<float>(), sizeof(float),
                                  cudaMemcpyDeviceToHost, training_stream_);
        };
        copy_scalar(kLossPhoto, breakdown.photo);
        copy_scalar(kLossMaskReg, breakdown.mask_reg);
        copy_scalar(kLossGradRes, breakdown.grad_res);
        copy_scalar(kLossDepth, breakdown.depth);
        copy_scalar(kLossNormal, breakdown.normal);
        copy_scalar(kLossNormalDepth, breakdown.normal_depth);
        copy_scalar(kLossNormalCons, breakdown.normal_cons);
        copy_scalar(kLossColorVar, breakdown.color_var);
        copy_scalar(kLossScaleReg, breakdown.scale_reg);
        copy_scalar(kLossErankReg, breakdown.erank_reg);
        copy_scalar(kLossDcReg, breakdown.dc_reg);
        copy_scalar(kLossOpacityReg, breakdown.opacity_reg);
        copy_scalar(kLossTvReg, breakdown.tv_reg);
        copy_scalar(kLossPpispReg, breakdown.ppisp_reg);
        if (cudaEventRecord(slot.done, training_stream_) == cudaSuccess) {
            slot.iter = iter;
            slot.in_flight = true;
            loss_slot_head_ = (loss_slot_head_ + 1) % LOSS_RING;
        }
    }

    void Trainer::flushLossDiagWindow(const int iter, const bool force, const bool in_controller_phase) {
        if (loss_diag_window_.count == 0 && (!force || loss_diag_window_.missed_cropbox == 0))
            return;
        const auto now = std::chrono::steady_clock::now();
        if (!loss_diag_window_.initialized) {
            loss_diag_window_.train_start = now;
            loss_diag_window_.window_start = now;
            loss_diag_window_.window_start_iter = std::max(0, iter - 1);
            loss_diag_window_.last_logged_iter = std::max(0, iter - 1);
            loss_diag_window_.initialized = true;
        }
        const double inv_n = loss_diag_window_.count > 0 ? (1.0 / static_cast<double>(loss_diag_window_.count)) : 0.0;
        const auto avg = [&](const size_t idx) -> double { return loss_diag_window_.sums[idx] * inv_n; };

        const double win_secs = std::chrono::duration<double>(now - loss_diag_window_.window_start).count();
        const int delta_iters = std::max(0, iter - loss_diag_window_.window_start_iter);
        const double it_per_sec = (win_secs > 1e-4 && delta_iters > 0) ? (static_cast<double>(delta_iters) / win_secs) : 0.0;
        const double elapsed_s = std::chrono::duration<double>(now - loss_diag_window_.train_start).count();

        const size_t active_splats = strategy_ ? reported_gaussian_count(strategy_->get_model()) : 0;
        const size_t total_slots = strategy_ ? static_cast<size_t>(strategy_->get_model().size()) : 0;
        const int sh_deg = strategy_ ? strategy_->get_model().get_active_sh_degree() : 0;
        const double means_lr = strategy_ ? strategy_->get_optimizer().get_param_lr(ParamType::Means) : 0.0;
        const int total_iters = get_total_iterations();

        std::ostringstream breakdown_str;
        breakdown_str << std::fixed << std::setprecision(4);
        const auto append_term = [&](const char* name, const size_t idx) {
            const double v = avg(idx);
            if (std::abs(v) > 1e-7) {
                if (breakdown_str.tellp() > 0)
                    breakdown_str << ' ';
                breakdown_str << name << '=' << v;
            }
        };
        append_term("photo", kLossPhoto);
        append_term("grad", kLossGradRes);
        append_term("depth", kLossDepth);
        append_term("norm", kLossNormal);
        append_term("n_dep", kLossNormalDepth);
        append_term("n_cons", kLossNormalCons);
        append_term("cvar", kLossColorVar);
        append_term("mask", kLossMaskReg);
        append_term("scale", kLossScaleReg);
        append_term("erank", kLossErankReg);
        append_term("dc", kLossDcReg);
        append_term("opac", kLossOpacityReg);
        append_term("tv", kLossTvReg);
        append_term("ppisp", kLossPpispReg);

        LOG_INFO("[Train iter={}/{}] loss={:.4f} ({}) | splats={}/{} | sh={} | lr={:.2e} | {:.1f} it/s",
                 iter, total_iters, avg(kLossTotal),
                 breakdown_str.str().empty() ? "none" : breakdown_str.str(),
                 active_splats, total_slots, sh_deg, means_lr, it_per_sec);

#ifndef GSPLAT_DELIVERY_MODE
        if (!params_.dataset.output_path.empty()) {
            std::error_code ec;
            lfs::core::native_fs::create_directories(params_.dataset.output_path, ec);
            const auto jsonl_path = params_.dataset.output_path / "train_diagnostics.jsonl";
            std::ofstream out;
            if (lfs::core::open_file_for_write(jsonl_path, std::ios::app, out)) {
                nlohmann::json row = {
                    {"iter", iter},
                    {"total_iters", total_iters},
                    {"samples", loss_diag_window_.count},
                    {"missed_cropbox", loss_diag_window_.missed_cropbox},
                    {"loss", avg(kLossTotal)},
                    {"photo", avg(kLossPhoto)},
                    {"mask_reg", avg(kLossMaskReg)},
                    {"grad_res", avg(kLossGradRes)},
                    {"depth", avg(kLossDepth)},
                    {"normal", avg(kLossNormal)},
                    {"normal_depth", avg(kLossNormalDepth)},
                    {"normal_cons", avg(kLossNormalCons)},
                    {"color_var", avg(kLossColorVar)},
                    {"scale_reg", avg(kLossScaleReg)},
                    {"erank_reg", avg(kLossErankReg)},
                    {"dc_reg", avg(kLossDcReg)},
                    {"opacity_reg", avg(kLossOpacityReg)},
                    {"tv_reg", avg(kLossTvReg)},
                    {"ppisp_reg", avg(kLossPpispReg)},
                    {"active_splats", active_splats},
                    {"total_slots", total_slots},
                    {"sh_degree", sh_deg},
                    {"means_lr", means_lr},
                    {"iter_per_sec", it_per_sec},
                    {"elapsed_s", elapsed_s},
                    {"in_controller_phase", in_controller_phase},
                };
                out << row.dump() << '\n';
            }
        }
#else
        (void)iter;
        (void)total_iters;
        (void)active_splats;
        (void)total_slots;
        (void)sh_deg;
        (void)means_lr;
        (void)it_per_sec;
        (void)elapsed_s;
        (void)in_controller_phase;
#endif

        loss_diag_window_.count = 0;
        loss_diag_window_.missed_cropbox = 0;
        loss_diag_window_.sums.fill(0.0);
        loss_diag_window_.last_logged_iter = iter;
        loss_diag_window_.window_start_iter = iter;
        loss_diag_window_.window_start = now;
    }

    std::expected<void, std::string> Trainer::harvestLossReadbacks(bool drain, bool in_controller_phase) {
        for (size_t i = 0; i < LOSS_RING; ++i) {
            LossReadbackSlot& slot = loss_slots_[(loss_slot_head_ + i) % LOSS_RING];
            if (!slot.in_flight) {
                continue;
            }
            if (drain) {
                if (cudaEventSynchronize(slot.done) != cudaSuccess) {
                    slot.in_flight = false;
                    continue;
                }
            } else if (cudaEventQuery(slot.done) != cudaSuccess) {
                break;
            }
            slot.in_flight = false;

            // The view missed the crop box: its region loss says nothing, keep the last value.
            if (slot.pinned[kLossRegionWeight] < 1.0f) {
                ++loss_diag_window_.missed_cropbox;
                continue;
            }
            const float loss_value = slot.pinned[kLossTotal];
            if (std::isnan(loss_value) || std::isinf(loss_value)) {
                return std::unexpected(std::format("NaN/Inf loss at iteration {}", slot.iter));
            }

            if (!loss_diag_window_.initialized) {
                const auto now = std::chrono::steady_clock::now();
                loss_diag_window_.train_start = now;
                loss_diag_window_.window_start = now;
                loss_diag_window_.window_start_iter = std::max(0, slot.iter - 1);
                loss_diag_window_.last_logged_iter = std::max(0, slot.iter - 1);
                loss_diag_window_.initialized = true;
            }
            ++loss_diag_window_.count;
            loss_diag_window_.sums[kLossTotal] += static_cast<double>(loss_value);
            for (size_t idx = kLossPhoto; idx < kLossSlotFloats; ++idx) {
                const float term = slot.pinned[idx];
                if (std::isfinite(term)) {
                    loss_diag_window_.sums[idx] += static_cast<double>(term);
                }
            }

            current_loss_ = loss_value;
            if (progress_) {
                progress_->update(
                    slot.iter,
                    loss_value,
                    static_cast<int>(reported_gaussian_count(strategy_->get_model())),
                    get_progress_phase(slot.iter, in_controller_phase));
            }

            if (slot.iter == 1 || (slot.iter - loss_diag_window_.last_logged_iter) >= 500) {
                flushLossDiagWindow(slot.iter, false, in_controller_phase);
            }
        }
        if (drain) {
            flushLossDiagWindow(current_iteration_.load(), true, in_controller_phase);
        }
        return {};
    }

    void Trainer::execute_step_prepare_regularization(TrainStepContext& ctx) {
        const int iter = ctx.iter;
        auto* cam = ctx.cam;
        const auto& step_params = ctx.step_params();
        auto& gaussian_optimizer = *ctx.gaussian_optimizer;
        const auto& gt_image = ctx.gt_image;
        const auto& source_gt = ctx.source_gt;
        const auto& stable_gt = ctx.stable_gt;
        const bool in_popspa = ctx.in_popspa;
        const bool closed_black_skybox = ctx.closed_black_skybox;

                if (!loss_accumulator_.is_valid()) {
                    loss_accumulator_ = core::Tensor::zeros({1}, core::Device::CUDA);
                } else {
                    loss_accumulator_.zero_();
                }
                if (live_vram_profiler_enabled() && strategy_) {
                    record_splat_vram_breakdown(strategy_->get_model());
                    record_optimizer_vram_breakdown(gaussian_optimizer);
                    publish_training_state_ledger(strategy_->get_model(),
                                                  &gaussian_optimizer);
                    record_vram_tensor("train.persistent", "loss_accumulator", loss_accumulator_);
                    record_vram_tensor("train.persistent", "pipelined_mask", pipelined_mask_);
                    record_vram_tensor("train.persistent", "pipelined_depth", pipelined_depth_);
                    record_vram_tensor("train.persistent", "pipelined_normal", pipelined_normal_);
                    record_vram_tensor("train.persistent", "background", background_);
                    record_vram_tensor("train.persistent", "background_mix_buffer", bg_mix_buffer_);
                    record_vram_tensor("train.persistent", "background_image_base", bg_image_base_);
                    record_vram_tensor("train.persistent", "background_skybox", skybox_bg_buffer_);
                    record_vram_current("train.persistent", "background_image_cache", bg_image_cache_bytes_);
                    record_pipeline_vram_breakdown(getActiveImageLoader());
                }
                LossBreakdownTensors loss_breakdown;
                const bool capture_breakdown = is_loss_readback_iteration(iter);
                [[maybe_unused]] const auto accum_term = [capture_breakdown](lfs::core::Tensor& dst, const lfs::core::Tensor& src) {
                    if (capture_breakdown && src.is_valid() && src.numel() > 0)
                        dst = dst.is_valid() ? (dst + src) : src;
                };
                RenderOutput r_output;
                r_output.camera = cam;
                r_output.target_image = gt_image;
                r_output.stable_target_image = stable_gt;
                auto* fit = calibration_correction_ && step_params.calibration_correction &&
                                    iter >= step_params.calibration_correction_start_iteration()
                                ? calibration_correction_.get()
                                : nullptr;
                int tiles_processed = 0;
                bool normal_grid_step_pending = false;
                cudaStream_t normal_grid_stream = nullptr;
                const bool in_sparsification = get_active_sparsify_steps() > 0 &&
                                               iter > get_sparsity_boundary_iteration();

                // Determine controller phase before render (does not depend on render results)
                const bool known_ppisp_camera = ppisp_ && ppisp_->is_known_camera(cam->camera_id());
                const int ppisp_cam_idx = known_ppisp_camera ? ppisp_->camera_index(cam->camera_id()) : -1;
                const int ppisp_activation_step = step_params.resolved_ppisp_controller_activation_step(get_total_iterations());
                const bool ppisp_frozen = in_popspa || is_ppisp_frozen();
                const bool in_controller_phase = ppisp_controller_pool_ && known_ppisp_camera &&
                                                 step_params.ppisp_use_controller &&
                                                 !ppisp_frozen &&
                                                 step_params.ppisp_freeze_gaussians_on_distill &&
                                                 iter >= ppisp_activation_step &&
                                                 ppisp_cam_idx >= 0 &&
                                                 ppisp_cam_idx < ppisp_controller_pool_->num_cameras();
                const bool freeze_gaussians_this_iter = ppisp_controller_pool_ &&
                                                        step_params.ppisp_use_controller &&
                                                        step_params.ppisp_freeze_gaussians_on_distill &&
                                                        iter >= ppisp_activation_step;
                const bool use_pixel_error_densification = !in_popspa && ((step_params.strategy == "mcmc") ||
                                                                          (core::param::is_mrnf_strategy(step_params.strategy) &&
                                                                           step_params.use_error_map));
                const bool use_ssim_error = use_pixel_error_densification;
                select_blur_tolerant_ssim(step_params, gt_image, in_popspa);
                const bool update_gaussians_this_iter = !freeze_gaussians_this_iter;
                // The field is applied whenever it is active, but follows the photos only while the splats do: while
                // they are frozen for the controller distillation or sparsified, it would absorb their error instead.
                auto* const learning_fit = update_gaussians_this_iter && !in_sparsification ? fit : nullptr;
                // The sky follows the photos under the same rule (closed-black locks are invariant).
                const bool skybox_learns = update_gaussians_this_iter && !in_sparsification && !in_popspa &&
                                           step_params.bg_mode == lfs::core::param::BackgroundMode::Skybox &&
                                           !closed_black_skybox;
                const bool refining_this_step =
                    update_gaussians_this_iter && strategy_ && strategy_->is_refining(iter);
                const bool morton_due = update_gaussians_this_iter && morton_reorder_due(iter);

                const bool normal_supervision_started = !in_popspa && normal_supervision_active(iter);
                const float normal_loss_weight_now =
                    (normal_supervision_started && normal_prior_usable_) ? step_params.normal_loss_weight : 0.0f;
                bool skybox_grad_accumulated = false;
                if (skybox_learns && skybox_)
                    skybox_->zero_grad();

                GsplatColorVarianceLoss color_variance;
                // With a crop box, the reported loss measures the image inside the box: on readback
                // iterations the whole-image terms are swapped for the same terms over the box.
                lfs::core::Tensor reported_image_loss;
                lfs::core::Tensor region_image_loss;
                const bool run_gut_gaussian_backward = update_gaussians_this_iter;
                constexpr int kVisRegStartIter = 3000;
                constexpr int kVisRegEndIter = 7000;
                const float vis_ramp = std::clamp(
                    static_cast<float>(iter - kVisRegStartIter) / (kVisRegEndIter - kVisRegStartIter), 0.0f, 1.0f);
                const float gut_visible_opacity_weight =
                    run_gut_gaussian_backward && !in_popspa &&
                            core::param::is_mrnf_strategy(step_params.strategy) &&
                            use_pixel_error_densification && !in_sparsification && !step_params.colors_only &&
                            iter < static_cast<int>(step_params.stop_refine)
                        ? step_params.gut_vis_opacity_entropy_reg * vis_ramp
                        : 0.0f;
                const bool has_segment_sky_mask =
                    (step_params.mask_mode == lfs::core::param::MaskMode::Segment ||
                     step_params.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore) &&
                    (cam->has_mask() || (step_params.use_alpha_as_mask && cam->has_alpha()));
                const int total_iters = std::max(1, static_cast<int>(step_params.resolved_total_iterations()));
                const int seg_start = std::max(1, total_iters / 20);
                const int seg_end = std::max(seg_start + 1, (total_iters * 3) / 20);
                const float sky_null_ramp = has_segment_sky_mask
                                                ? std::clamp(
                                                      static_cast<float>(iter - seg_start) /
                                                          static_cast<float>(seg_end - seg_start),
                                                      0.0f, 1.0f)
                                                : vis_ramp;
                const float gut_sky_nullspace_weight =
                    run_gut_gaussian_backward && !in_popspa && !in_sparsification &&
                            core::param::is_mrnf_strategy(step_params.strategy) &&
                            !step_params.colors_only &&
                            iter < static_cast<int>(step_params.stop_refine) &&
                            skybox_learns && skybox_ && step_params.sky_nullspace_reg > 0.0f &&
                            skybox_->values().is_valid()
                        ? step_params.sky_nullspace_reg * sky_null_ramp
                        : 0.0f;
                lfs::core::Tensor gut_view_compensation;
                lfs::core::Tensor gut_sky_nullspace_eligible;
                if (gut_visible_opacity_weight > 0.0f && step_params.mip_filter) {
                    const size_t n_splats = static_cast<size_t>(strategy_->get_model().size());
                    if (n_splats > 0) {
                        if (!gut_view_compensation_.is_valid() || gut_view_compensation_.numel() != n_splats ||
                            gut_view_compensation_.dtype() != lfs::core::DataType::Float32) {
                            gut_view_compensation_ = lfs::core::Tensor::empty({n_splats}, lfs::core::Device::CUDA);
                        }
                        gut_view_compensation_.zero_();
                        gut_view_compensation = gut_view_compensation_;
                    }
                }
                if (gut_sky_nullspace_weight > 0.0f) {
                    const size_t n_splats = static_cast<size_t>(strategy_->get_model().size());
                    if (n_splats > 0) {
                        if (!gut_sky_nullspace_eligible_.is_valid() ||
                            gut_sky_nullspace_eligible_.numel() != n_splats ||
                            gut_sky_nullspace_eligible_.dtype() != lfs::core::DataType::UInt8) {
                            gut_sky_nullspace_eligible_ = lfs::core::Tensor::empty(
                                {n_splats}, lfs::core::Device::CUDA, lfs::core::DataType::UInt8);
                        }
                        gut_sky_nullspace_eligible_.zero_();
                        gut_sky_nullspace_eligible = gut_sky_nullspace_eligible_;
                    }
                }
                if (run_gut_gaussian_backward &&
                    step_params.color_variance_weight_at(iter) > 0.0f) {
                    if (!color_variance_loss_.is_valid())
                        color_variance_loss_ = lfs::core::Tensor::zeros({1}, lfs::core::Device::CUDA);
                    color_variance_loss_.zero_();
                    color_variance = {color_variance_loss_, step_params.color_variance_weight_at(iter)};
                }
                const bool regularize_rendered_only = !in_popspa && strategy_->regularize_rendered_only();
                const bool gut_rendered_only = run_gut_gaussian_backward && regularize_rendered_only;
                lfs::core::Tensor blend_peak_rows;
                lfs::core::Tensor behind_distrust_rows;
                lfs::core::Tensor behind_step_front_rows;
                lfs::core::Tensor behind_step_back_rows;
                lfs::core::Tensor behind_step_confirm_rows;
                if (!in_popspa && run_gut_gaussian_backward) {
                    blend_peak_rows = strategy_->blend_peak_scratch(iter);
                    if (blend_peak_rows.is_valid()) {
                        // One peak across all tiles; also clear any partial view left by a retry.
                        blend_peak_rows.zero_();
                    }
                    const float behind_fs_start = std::min(step_params.normal_start_fraction, 0.08f);
                    const float behind_progress = std::clamp(
                        static_cast<float>(iter) /
                            static_cast<float>(std::max(1, step_params.resolved_total_iterations())),
                        0.0f, 1.0f);
                    const auto behind_anchor_it = depth_anchors_.find(cam->uid());
                    const bool behind_anchor_exact =
                        behind_anchor_it != depth_anchors_.end() &&
                        behind_anchor_it->second.valid &&
                        behind_anchor_it->second.metric_exact;
                    const bool behind_metric_active =
                        normal_supervision_started &&
                        step_params.depth_distortion_weight > 0.0f &&
                        behind_progress >= behind_fs_start &&
                        behind_anchor_exact;
                    const bool behind_confirm_warmup_active =
                        !behind_metric_active &&
                        step_params.depth_distortion_weight > 0.0f &&
                        behind_progress >= std::max(0.0f, behind_fs_start - 0.04f) &&
                        behind_anchor_exact;
                    if (behind_metric_active || behind_confirm_warmup_active) {
                        auto behind_bufs = strategy_->behind_distrust_buffers(iter);
                        if (behind_metric_active &&
                            behind_bufs.distrust.is_valid() && behind_bufs.step_front.is_valid() &&
                            behind_bufs.step_back.is_valid()) {
                            behind_distrust_rows = std::move(behind_bufs.distrust);
                            behind_step_front_rows = std::move(behind_bufs.step_front);
                            behind_step_back_rows = std::move(behind_bufs.step_back);
                            behind_step_front_rows.zero_();
                            behind_step_back_rows.zero_();
                        }
                        if (behind_bufs.step_confirm.is_valid()) {
                            behind_step_confirm_rows = std::move(behind_bufs.step_confirm);
                            behind_step_confirm_rows.zero_();
                        }
                    }
                }
                lfs::core::Tensor edge_score_scratch;
                lfs::core::Tensor edge_weight_map;
                lfs::core::Tensor fused_scale_reg_loss_gpu;
                lfs::core::Tensor fused_erank_reg_loss_gpu;
                lfs::core::Tensor fused_dc_reg_loss_gpu;
                lfs::core::Tensor sparsity_loss_gpu;
                if (run_gut_gaussian_backward) {
                    auto& model = strategy_->get_model();
                    edge_score_scratch = in_popspa ? lfs::core::Tensor{} : strategy_->edge_score_scratch(iter);
                    if (edge_score_scratch.is_valid() &&
                        edge_score_scratch.dtype() == lfs::core::DataType::Float32 &&
                        edge_score_scratch.numel() == static_cast<size_t>(model.size())) {
                        const auto mask_mode = params_.optimization.mask_mode;
                        const bool mask_excludes_pixels =
                            (mask_mode == lfs::core::param::MaskMode::Segment ||
                             mask_mode == lfs::core::param::MaskMode::Ignore ||
                             mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore) &&
                            (cam->has_mask() || (params_.optimization.use_alpha_as_mask && cam->has_alpha()));
                        lfs::core::Tensor photometric_mask;
                        if (mask_excludes_pixels) {
                            photometric_mask =
                                !composite_target_alpha_ && pipelined_mask_.is_valid() && pipelined_mask_.numel() > 0
                                    ? pipelined_mask_
                                    : cam->load_and_get_mask(
                                          params_.dataset.resize_factor,
                                          params_.dataset.max_width,
                                          params_.optimization.invert_masks,
                                          params_.optimization.mask_threshold,
                                          mask_mode != lfs::core::param::MaskMode::SegmentAndIgnore,
                                          true,
                                          mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore);
                        }
                        edge_weight_map = get_edge_weight_map(cam->uid(), source_gt, photometric_mask);
                        edge_weight_scoring_active_ = true;
                    } else if (edge_weight_scoring_active_) {
                        clearEdgeWeightCache();
                    }
                } else if (edge_weight_scoring_active_) {
                    clearEdgeWeightCache();
                }

        ctx.loss_breakdown = std::move(loss_breakdown);
        ctx.capture_breakdown = capture_breakdown;
        ctx.r_output = std::move(r_output);
        ctx.fit = fit;
        ctx.learning_fit = learning_fit;
        ctx.tiles_processed = tiles_processed;
        ctx.normal_grid_step_pending = normal_grid_step_pending;
        ctx.normal_grid_stream = normal_grid_stream;
        ctx.in_sparsification = in_sparsification;
        ctx.known_ppisp_camera = known_ppisp_camera;
        ctx.ppisp_cam_idx = ppisp_cam_idx;
        ctx.ppisp_activation_step = ppisp_activation_step;
        ctx.ppisp_frozen = ppisp_frozen;
        ctx.in_controller_phase = in_controller_phase;
        ctx.freeze_gaussians_this_iter = freeze_gaussians_this_iter;
        ctx.use_pixel_error_densification = use_pixel_error_densification;
        ctx.use_ssim_error = use_ssim_error;
        ctx.update_gaussians_this_iter = update_gaussians_this_iter;
        ctx.skybox_learns = skybox_learns;
        ctx.refining_this_step = refining_this_step;
        ctx.morton_due = morton_due;
        ctx.normal_supervision_started = normal_supervision_started;
        ctx.normal_loss_weight_now = normal_loss_weight_now;
        ctx.skybox_grad_accumulated = skybox_grad_accumulated;
        ctx.color_variance = std::move(color_variance);
        ctx.reported_image_loss = std::move(reported_image_loss);
        ctx.region_image_loss = std::move(region_image_loss);
        ctx.run_gut_gaussian_backward = run_gut_gaussian_backward;
        ctx.has_segment_sky_mask = has_segment_sky_mask;
        ctx.gut_visible_opacity_weight = gut_visible_opacity_weight;
        ctx.gut_sky_nullspace_weight = gut_sky_nullspace_weight;
        ctx.gut_view_compensation = std::move(gut_view_compensation);
        ctx.gut_sky_nullspace_eligible = std::move(gut_sky_nullspace_eligible);
        ctx.regularize_rendered_only = regularize_rendered_only;
        ctx.gut_rendered_only = gut_rendered_only;
        ctx.blend_peak_rows = std::move(blend_peak_rows);
        ctx.behind_distrust_rows = std::move(behind_distrust_rows);
        ctx.behind_step_front_rows = std::move(behind_step_front_rows);
        ctx.behind_step_back_rows = std::move(behind_step_back_rows);
        ctx.behind_step_confirm_rows = std::move(behind_step_confirm_rows);
        ctx.edge_score_scratch = std::move(edge_score_scratch);
        ctx.edge_weight_map = std::move(edge_weight_map);
        ctx.fused_scale_reg_loss_gpu = std::move(fused_scale_reg_loss_gpu);
        ctx.fused_erank_reg_loss_gpu = std::move(fused_erank_reg_loss_gpu);
        ctx.fused_dc_reg_loss_gpu = std::move(fused_dc_reg_loss_gpu);
        ctx.sparsity_loss_gpu = std::move(sparsity_loss_gpu);
    }

    lfs::core::Tensor Trainer::prepare_step_target(
        TrainStepContext& ctx,
        const lfs::core::Tensor& rendered,
        lfs::core::Tensor& mask,
        const bool use_mask) {
        const auto& step_params = ctx.step_params();
        auto* fit = ctx.fit;
        auto& gsplat_ctx = ctx.gsplat_ctx;
        auto* cam = ctx.cam;
        const auto& gt_image = ctx.gt_image;
        const auto& source_gt = ctx.source_gt;
        auto& stable_gt = ctx.stable_gt;
        const auto& bg_image = ctx.bg_image;
        const auto& bg = *ctx.bg_ptr;
        auto& gt_tile = ctx.gt_tile;
        const int tiles_processed = ctx.tiles_processed;
        auto& edge_weight_map = ctx.edge_weight_map;
        auto& corrected_structure = ctx.corrected_structure;
        auto& r_output = ctx.r_output;
                        const float gain = fit ? std::max(step_params.thin_structure_weight, step_params.densify_structure_weight)
                                               : step_params.thin_structure_weight;
                        const bool borrow_ridge_scratch = gsplat_ctx.has_value() && loss_step_scratch_;
                        if (borrow_ridge_scratch) {
                            const size_t avail = gsplat_loss_phase_available_bytes(*gsplat_ctx);
                            thin_structure_workspace_.bind_step_scratch(loss_step_scratch_, avail);
                        }
                        auto structure = get_thin_structure_map(cam->uid(), stable_gt, gain,
                                                                use_mask && step_params.mask_mode != core::param::MaskMode::AlphaConsistent ? mask : core::Tensor{});
                        if (borrow_ridge_scratch) {
                            thin_structure_workspace_.release_step_scratch();
                            // Ridge horizontal bands are dead once `structure` is written; rewind
                            // the phase arena so photometric_loss_ reuses the same sort scratch.
                            loss_step_scratch_ = begin_gsplat_loss_phase(*gsplat_ctx);
                            photometric_loss_.arena().bind_step_scratch(loss_step_scratch_);
                        }
                        if (!fit)
                            return structure;
                        const auto [fx, fy, cx, cy] = cam->get_intrinsics();
                        const auto lens = CalibrationCorrection::lens(cam->camera_model_type(), fx, fy,
                                                                      static_cast<int>(source_gt.shape()[2]),
                                                                      static_cast<int>(source_gt.shape()[1]));
                        const int x = gsplat_ctx->render_tile_x_offset;
                        const int y = gsplat_ctx->render_tile_y_offset;
                        // A target composited over the training background is warped as foreground and alpha and
                        // composited afterwards, so a per-pixel background stays where the render has it.
                        const bool composited = stable_gt.data_ptr() != gt_image.data_ptr();
                        const CalibrationCorrection::Composite composite{
                            &pipelined_mask_, bg_image.is_valid() ? &bg_image : &bg, &background_, &stable_gt};
                        gt_tile = fit->warp(cam->uid(), lens.fx, lens.fy, x, y, composited ? source_gt : gt_image, rendered,
                                            mask, structure, edge_weight_map, tiles_processed == 0,
                                            composited ? &composite : nullptr, lens.wrap,
                                            step_params.mask_mode == core::param::MaskMode::SegmentAndIgnore);
                        corrected_structure = structure;
                        r_output.target_image = gt_tile;
                        r_output.stable_target_image = composited ? stable_gt : gt_tile;
                        return step_params.thin_structure_weight > 0.f ? structure : core::Tensor{};
    }

    lfs::Result<void> Trainer::execute_step_normal_tile_loss_and_backward(TrainStepContext& ctx) {
        const int iter = ctx.iter;
        auto* cam = ctx.cam;
        const auto& step_params = ctx.step_params();
        auto& gaussian_optimizer = *ctx.gaussian_optimizer;
        const auto& stable_gt = ctx.stable_gt;
        const auto& gt_tile = ctx.gt_tile;
        const auto& bg_image = ctx.bg_image;
        const auto& bg_tile = ctx.bg_tile;
        const auto& skybox_mask = ctx.skybox_mask;
        auto& output = ctx.output;
        auto& gsplat_ctx = ctx.gsplat_ctx;
        auto* fit = ctx.fit;
        auto* learning_fit = ctx.learning_fit;
        const auto& roi_weight = ctx.roi_weight;
        const auto& opacity_roi_weight = ctx.opacity_roi_weight;
        const auto& roi_report_weight = ctx.roi_report_weight;
        const bool in_popspa = ctx.in_popspa;
        const bool ppisp_frozen = ctx.ppisp_frozen;
        const bool in_sparsification = ctx.in_sparsification;
        const bool update_gaussians_this_iter = ctx.update_gaussians_this_iter;
        const bool run_gut_gaussian_backward = ctx.run_gut_gaussian_backward;
        const bool normal_supervision_started = ctx.normal_supervision_started;
        const float normal_loss_weight_now = ctx.normal_loss_weight_now;
        const bool gut_rendered_only = ctx.gut_rendered_only;
        const bool use_pixel_error_densification = ctx.use_pixel_error_densification;
        const bool use_ssim_error = ctx.use_ssim_error;
        const bool skybox_learns = ctx.skybox_learns;
        const bool fuse_gut_shN = ctx.fuse_gut_shN;
        const auto& corrected_structure = ctx.corrected_structure;
        const auto& edge_weight_map = ctx.edge_weight_map;
        const auto& edge_score_scratch = ctx.edge_score_scratch;
        const auto& blend_peak_rows = ctx.blend_peak_rows;
        const auto& behind_distrust_rows = ctx.behind_distrust_rows;
        const auto& behind_step_front_rows = ctx.behind_step_front_rows;
        const auto& behind_step_back_rows = ctx.behind_step_back_rows;
        const auto& behind_step_confirm_rows = ctx.behind_step_confirm_rows;
        auto& gut_view_compensation = ctx.gut_view_compensation;
        auto& gut_sky_nullspace_eligible = ctx.gut_sky_nullspace_eligible;
        auto& color_variance = ctx.color_variance;
        auto& current_phase = *ctx.current_phase;
        auto& loss_tensor_gpu = loss_accumulator_;
        auto& loss_breakdown = ctx.loss_breakdown;
        auto& tiles_processed = ctx.tiles_processed;
        auto& normal_grid_step_pending = ctx.normal_grid_step_pending;
        auto& normal_grid_stream = ctx.normal_grid_stream;
        auto& skybox_grad_accumulated = ctx.skybox_grad_accumulated;
        auto& reported_image_loss = ctx.reported_image_loss;
        auto& region_image_loss = ctx.region_image_loss;
        const auto accum_term = [&ctx](lfs::core::Tensor& dst, const lfs::core::Tensor& src) {
            ctx.accum_term(dst, src);
        };
        const auto prepare_target = [&](const core::Tensor& rendered, core::Tensor& mask, bool use_mask) {
            return prepare_step_target(ctx, rendered, mask, use_mask);
        };
        const auto release_loss_scratch = [&]() {
            ctx.release_loss_scratch(*this);
        };
                        const auto& opt = step_params;
                        const bool exposure_correction = opt.use_exposure_correction;
                        const bool grid_on = bilateral_grid_ && opt.bilateral_grid_active();
                        const bool ppisp_on = ppisp_ && opt.ppisp_active();
                        const bool grid_active_this_iter =
                            grid_on &&
                            (!exposure_correction ||
                             iter >= opt.exposure_correction_grid_start_iter);
                        const int cam_light_slot =
                            exposure_correction ? camera_light_slot_for(cam->camera_id()) : -1;
                        const bool cam_light_active =
                            exposure_correction && camera_light_grid_ && cam_light_slot >= 0;
                        const bool glare_active =
                            exposure_correction && camera_veiling_glare_ && cam_light_slot >= 0 &&
                            iter >= camera_veiling_glare_start_iter();
                        const bool any_spatial_grid = cam_light_active || grid_active_this_iter;
                        const bool bg_separate =
                            exposure_correction && any_spatial_grid &&
                            opt.bg_mode == lfs::core::param::BackgroundMode::Skybox &&
                            !(skybox_ && skybox_->is_closed_black()) &&
                            bg_tile.is_valid() && bg_tile.ndim() == 3 &&
                            bg_tile.shape() == output.image.shape() &&
                            output.alpha.is_valid() && output.alpha.numel() > 0;

                        lfs::core::Tensor corrected_image = output.image;
                        lfs::core::Tensor ppisp_input;
                        lfs::core::Tensor ppisp_unclamped;
                        lfs::core::Tensor cam_light_unclamped;
                        lfs::core::Tensor fg_base;
                        lfs::core::Tensor grid_input_saved;
                        lfs::core::Tensor scene_lit;
                        lfs::core::Tensor bg_tile_contig;
                        lfs::core::Tensor alpha_2d_contig;
                        lfs::core::Tensor raw_loss_input;
                        lfs::core::Tensor depth_guide;
                        lfs::core::Tensor global_depth_guide;
                        lfs::core::Tensor cached_fitted_target_depth;
                        if (exposure_correction && any_spatial_grid &&
                            output.image.is_valid() && output.image.ndim() == 3) {
                            const int guide_h = static_cast<int>(output.image.shape()[1]);
                            const int guide_w = static_cast<int>(output.image.shape()[2]);
                            const cudaStream_t guide_stream = lfs::core::getCurrentCUDAStream();

                            lfs::core::Tensor guide_rendered_depth;
                            lfs::core::Tensor guide_rendered_alpha;
                            if (output.depth.is_valid() && output.depth.numel() > 0 &&
                                output.alpha.is_valid() && output.alpha.numel() > 0) {
                                guide_rendered_depth = output.depth;
                                if (guide_rendered_depth.ndim() == 3 && guide_rendered_depth.shape()[0] == 1)
                                    guide_rendered_depth = guide_rendered_depth.squeeze(0);
                                if (!guide_rendered_depth.is_contiguous())
                                    guide_rendered_depth = guide_rendered_depth.contiguous();
                                guide_rendered_depth.sync_to_stream(guide_stream);

                                guide_rendered_alpha = output.alpha;
                                if (guide_rendered_alpha.ndim() == 3 && guide_rendered_alpha.shape()[0] == 1)
                                    guide_rendered_alpha = guide_rendered_alpha.squeeze(0);
                                if (!guide_rendered_alpha.is_contiguous())
                                    guide_rendered_alpha = guide_rendered_alpha.contiguous();
                                guide_rendered_alpha.sync_to_stream(guide_stream);
                            }

                            const lfs::training::kernels::DepthAnchor* depth_anchor = nullptr;
                            if (const auto anchor_it = depth_anchors_.find(cam->uid());
                                anchor_it != depth_anchors_.end()) {
                                depth_anchor = &anchor_it->second;
                            }

                            lfs::core::Tensor guide_target_depth;
                            bool guide_depth_own_size = false;
                            if (step_params.use_depth_loss) {
                                if (pipelined_depth_.is_valid() && pipelined_depth_.numel() > 0) {
                                    guide_target_depth = pipelined_depth_;
                                    guide_depth_own_size = pipelined_depth_own_size_;
                                } else if (cam->has_depth()) {
                                    guide_target_depth = cam->load_and_get_depth(
                                        params_.dataset.resize_factor,
                                        params_.dataset.max_width);
                                }
                                if (guide_target_depth.is_valid() && guide_target_depth.numel() > 0) {
                                    if (guide_target_depth.ndim() == 3 && guide_target_depth.shape()[0] == 1)
                                        guide_target_depth = guide_target_depth.squeeze(0);
                                    if (guide_target_depth.device() != lfs::core::Device::CUDA)
                                        guide_target_depth = guide_target_depth.cuda();
                                    if (!guide_target_depth.is_contiguous())
                                        guide_target_depth = guide_target_depth.contiguous();
                                    guide_target_depth.sync_to_stream(guide_stream);
                                    if (guide_target_depth.ndim() == 2) {
                                        if (guide_depth_own_size) {
                                            guide_target_depth = lfs::core::fit_depth_prior(
                                                guide_target_depth,
                                                pipelined_prior_target_height_,
                                                pipelined_prior_target_width_,
                                                guide_h, guide_w, guide_stream);
                                        } else if (static_cast<int>(guide_target_depth.shape()[0]) != guide_h ||
                                                   static_cast<int>(guide_target_depth.shape()[1]) != guide_w) {
                                            guide_target_depth = lfs::core::fit_depth_prior(
                                                guide_target_depth, guide_h, guide_w, guide_h, guide_w, guide_stream);
                                        }
                                        if (!guide_target_depth.is_contiguous())
                                            guide_target_depth = guide_target_depth.contiguous();
                                    }
                                    if (guide_target_depth.ndim() != 2 ||
                                        static_cast<int>(guide_target_depth.shape()[0]) != guide_h ||
                                        static_cast<int>(guide_target_depth.shape()[1]) != guide_w) {
                                        guide_target_depth = {};
                                    } else if (!fit) {
                                        cached_fitted_target_depth = guide_target_depth;
                                    }
                                }
                            }

                            const bool render_depth_matches =
                                guide_rendered_depth.is_valid() && guide_rendered_alpha.is_valid() &&
                                guide_rendered_depth.ndim() == 2 && guide_rendered_alpha.ndim() == 2 &&
                                static_cast<int>(guide_rendered_depth.shape()[0]) == guide_h &&
                                static_cast<int>(guide_rendered_depth.shape()[1]) == guide_w &&
                                static_cast<int>(guide_rendered_alpha.shape()[0]) == guide_h &&
                                static_cast<int>(guide_rendered_alpha.shape()[1]) == guide_w;
                            const bool metric_ready =
                                depth_anchor_fit_attempted_ && depth_anchor && depth_anchor->valid &&
                                depth_anchor->metric_exact && guide_target_depth.is_valid();

                            if (cam_light_active && (metric_ready || render_depth_matches)) {
                                resolve_global_depth_bounds();
                                if (!camera_light_depth_guide_.is_valid() ||
                                    camera_light_depth_guide_.ndim() != 2 ||
                                    static_cast<int>(camera_light_depth_guide_.shape()[0]) != guide_h ||
                                    static_cast<int>(camera_light_depth_guide_.shape()[1]) != guide_w) {
                                    camera_light_depth_guide_ = lfs::core::Tensor::empty(
                                        {static_cast<size_t>(guide_h), static_cast<size_t>(guide_w)},
                                        lfs::core::Device::CUDA, lfs::core::DataType::Float32);
                                }
                                camera_light_depth_guide_.set_stream(guide_stream);
                                kernels::launch_build_metric_depth_guidance(
                                    metric_ready ? guide_target_depth.ptr<float>() : nullptr,
                                    render_depth_matches ? guide_rendered_depth.ptr<float>() : nullptr,
                                    render_depth_matches ? guide_rendered_alpha.ptr<float>() : nullptr,
                                    camera_light_depth_guide_.ptr<float>(),
                                    guide_h, guide_w,
                                    metric_ready ? depth_anchor->scale : 1.0f,
                                    metric_ready ? depth_anchor->shift : 0.0f,
                                    global_depth_log_lo_,
                                    global_depth_log_hi_,
                                    global_depth_max_d_,
                                    guide_stream);
                                global_depth_guide = camera_light_depth_guide_;
                            }

                            if (grid_active_this_iter && (metric_ready || render_depth_matches)) {
                                if (!bilateral_depth_guide_.is_valid() ||
                                    bilateral_depth_guide_.ndim() != 2 ||
                                    static_cast<int>(bilateral_depth_guide_.shape()[0]) != guide_h ||
                                    static_cast<int>(bilateral_depth_guide_.shape()[1]) != guide_w) {
                                    bilateral_depth_guide_ = lfs::core::Tensor::empty(
                                        {static_cast<size_t>(guide_h), static_cast<size_t>(guide_w)},
                                        lfs::core::Device::CUDA, lfs::core::DataType::Float32);
                                }
                                bilateral_depth_guide_.set_stream(guide_stream);

                                if (metric_ready) {
                                    const float min_d = std::max(0.05f, depth_anchor->scale * 0.02f + depth_anchor->shift);
                                    const float max_d = std::max(min_d * 1.1f, depth_anchor->scale * 1.0f + depth_anchor->shift);
                                    kernels::launch_build_metric_depth_guidance(
                                        guide_target_depth.ptr<float>(),
                                        render_depth_matches ? guide_rendered_depth.ptr<float>() : nullptr,
                                        render_depth_matches ? guide_rendered_alpha.ptr<float>() : nullptr,
                                        bilateral_depth_guide_.ptr<float>(),
                                        guide_h, guide_w,
                                        depth_anchor->scale, depth_anchor->shift,
                                        std::log(min_d), std::log(max_d), max_d, guide_stream);
                                } else {
                                    constexpr size_t kReduceFloats =
                                        static_cast<size_t>(kernels::kAutoDepthGuidanceReduceBlocks) * 3u;
                                    if (!bilateral_depth_reduce_buf_.is_valid() ||
                                        bilateral_depth_reduce_buf_.numel() != kReduceFloats) {
                                        bilateral_depth_reduce_buf_ = lfs::core::Tensor::empty(
                                            {kReduceFloats}, lfs::core::Device::CUDA, lfs::core::DataType::Float32);
                                    }
                                    if (!bilateral_depth_bounds_buf_.is_valid() ||
                                        bilateral_depth_bounds_buf_.numel() != 2) {
                                        bilateral_depth_bounds_buf_ = lfs::core::Tensor::empty(
                                            {2}, lfs::core::Device::CUDA, lfs::core::DataType::Float32);
                                    }
                                    bilateral_depth_reduce_buf_.set_stream(guide_stream);
                                    bilateral_depth_bounds_buf_.set_stream(guide_stream);

                                    const bool use_target =
                                        depth_anchor_fit_attempted_ && depth_anchor && depth_anchor->valid &&
                                        depth_anchor->model == 1 && guide_target_depth.is_valid();
                                    kernels::launch_build_auto_depth_guidance(
                                        guide_rendered_depth.ptr<float>(),
                                        guide_rendered_alpha.ptr<float>(),
                                        use_target ? guide_target_depth.ptr<float>() : nullptr,
                                        use_target ? depth_anchor->scale : 1.0f,
                                        use_target ? depth_anchor->shift : 0.0f,
                                        use_target,
                                        bilateral_depth_guide_.ptr<float>(),
                                        bilateral_depth_reduce_buf_.ptr<float>(),
                                        bilateral_depth_bounds_buf_.ptr<float>(),
                                        guide_h, guide_w, guide_stream);
                                }
                                depth_guide = bilateral_depth_guide_;
                            }
                        }
                        // Until a correction writes a new image, corrected_image is the raw render,
                        // which the color variance backward still reads: clamp a copy of it then.
                        const auto clamp_corrected = [&]() {
                            if (color_variance.weight > 0.0f &&
                                corrected_image.ptr<float>() == output.image.ptr<float>())
                                corrected_image = corrected_image.clamp(0.0f, 1.0f);
                            else
                                corrected_image.clamp_(0.0f, 1.0f);
                        };
                        if (exposure_correction) {
                            if (bg_separate) {
                                const cudaStream_t rad_stream = output.image.stream();
                                const int rad_h = static_cast<int>(output.image.shape()[1]);
                                const int rad_w = static_cast<int>(output.image.shape()[2]);
                                bg_tile_contig = bg_tile.is_contiguous() ? bg_tile : bg_tile.contiguous();
                                bg_tile_contig.sync_to_stream(rad_stream);
                                alpha_2d_contig =
                                    (output.alpha.ndim() == 3 && output.alpha.shape()[0] == 1)
                                        ? output.alpha.squeeze(0)
                                        : output.alpha;
                                if (!alpha_2d_contig.is_contiguous())
                                    alpha_2d_contig = alpha_2d_contig.contiguous();
                                alpha_2d_contig.sync_to_stream(rad_stream);
                                fg_base = lfs::core::Tensor::empty(
                                    output.image.shape(), lfs::core::Device::CUDA, lfs::core::DataType::Float32);
                                fg_base.set_stream(rad_stream);
                                kernels::launch_extract_foreground_radiance_chw(
                                    output.image.ptr<float>(),
                                    bg_tile_contig.ptr<float>(),
                                    alpha_2d_contig.ptr<float>(),
                                    fg_base.ptr<float>(),
                                    rad_h, rad_w, rad_stream);
                            } else {
                                fg_base = output.image;
                            }

                            lfs::core::Tensor grid_out;
                            if (cam_light_active) {
                                nvtxRangePush("camera_light_grid_forward");
                                LFS_VRAM_SCOPE("train.camera_light_grid.forward");
                                cam_light_unclamped = fg_base.clone();
                                camera_light_grid_->apply_in_place(cam_light_unclamped, cam_light_slot, global_depth_guide);
                                grid_input_saved = cam_light_unclamped;
                                nvtxRangePop();
                            } else {
                                grid_input_saved = fg_base;
                            }

                            if (grid_active_this_iter) {
                                nvtxRangePush("bilateral_grid_forward");
                                LFS_VRAM_SCOPE("train.bilateral_grid.forward");
                                LOG_VRAM_DIFF("train.bilateral_grid.forward");
                                grid_out = grid_input_saved.clone();
                                bilateral_grid_->apply_in_place(grid_out, cam->uid(), depth_guide);
                                nvtxRangePop();
                            } else {
                                grid_out = grid_input_saved;
                            }

                            if (bg_separate) {
                                if (grid_active_this_iter) {
                                    scene_lit = std::move(grid_out);
                                } else {
                                    scene_lit = lfs::core::Tensor::empty(
                                        output.image.shape(), lfs::core::Device::CUDA, lfs::core::DataType::Float32);
                                    scene_lit.set_stream(grid_out.stream());
                                }
                                const cudaStream_t recomp_stream = scene_lit.stream();
                                bg_tile_contig.sync_to_stream(recomp_stream);
                                alpha_2d_contig.sync_to_stream(recomp_stream);
                                const float* fg_lit_ptr = grid_active_this_iter ? scene_lit.ptr<float>() : grid_out.ptr<float>();
                                kernels::launch_recomposite_background_chw(
                                    fg_lit_ptr,
                                    bg_tile_contig.ptr<float>(),
                                    alpha_2d_contig.ptr<float>(),
                                    scene_lit.ptr<float>(),
                                    static_cast<int>(output.image.shape()[1]),
                                    static_cast<int>(output.image.shape()[2]),
                                    recomp_stream);
                            } else if (glare_active && !grid_active_this_iter) {
                                scene_lit = grid_out.clone();
                            } else {
                                scene_lit = std::move(grid_out);
                            }

                            if (glare_active) {
                                nvtxRangePush("camera_veiling_glare_forward");
                                LFS_VRAM_SCOPE("train.camera_veiling_glare.forward");
                                camera_veiling_glare_->apply_in_place(scene_lit, cam_light_slot);
                                nvtxRangePop();
                            }

                            if (ppisp_on) {
                                nvtxRangePush("ppisp_forward");
                                LFS_VRAM_SCOPE("train.ppisp.forward");
                                LOG_VRAM_DIFF("train.ppisp.forward");
                                corrected_image = ppisp_->apply(
                                    scene_lit, cam->camera_id(), cam->uid(), {}, true);
                                nvtxRangePop();
                            } else {
                                corrected_image = scene_lit;
                                clamp_corrected();
                            }

                            if (any_spatial_grid || glare_active) {
                                // Spatially lit render with stop-grad on the appearance fields: drives SSIM-CS,
                                // Sobel gradient residual, and MRNF tile_error_map without phantom dark-tunnel error.
                                raw_loss_input = corrected_image;
                            }
                        } else {
                            if (grid_on) {
                                nvtxRangePush("bilateral_grid_forward");
                                LFS_VRAM_SCOPE("train.bilateral_grid.forward");
                                LOG_VRAM_DIFF("train.bilateral_grid.forward");
                                corrected_image = bilateral_grid_->apply(output.image, cam->uid());
                                nvtxRangePop();
                            }

                            if (ppisp_on) {
                                nvtxRangePush("ppisp_forward");
                                LFS_VRAM_SCOPE("train.ppisp.forward");
                                LOG_VRAM_DIFF("train.ppisp.forward");
                                ppisp_input = corrected_image;
                                corrected_image = ppisp_->apply(
                                    ppisp_input, cam->camera_id(), cam->uid());
                                nvtxRangePop();
                            }
                            // Final tonemapping: clamp to [0, 1] for loss computation.
                            // Skip when PPISP applies its clamping CRF.
                            if (!ppisp_on || !ppisp_->train_crf()) {
                                clamp_corrected();
                            }
                            if (grid_on || ppisp_on)
                                raw_loss_input = output.image;
                        }

                        nvtxRangePush("compute_photometric_loss");
                        PerfBenchCollector::phase_mark(PerfBenchCollector::PhaseBoundary::LossBegin, iter);
                        lfs::core::Tensor tile_loss;
                        lfs::core::Tensor tile_grad;
                        lfs::core::Tensor tile_mask_regularization_loss;
                        std::optional<lfs::training::kernels::DecoupledRawGradient> tile_raw_gradient;
                        std::optional<RawGradientResidual> tile_raw_residual;
                        lfs::core::Tensor tile_grad_alpha;
                        lfs::core::Tensor tile_grad_depth;
                        lfs::core::Tensor tile_grad_depth_value_only;
                        lfs::core::Tensor tile_grad_depth_sq;
                        lfs::core::Tensor tile_grad_median_depth;
                        lfs::core::Tensor tile_free_space_limit;
                        lfs::core::Tensor tile_free_space_weight;
                        lfs::core::Tensor tile_behind_surface_limit;
                        lfs::core::Tensor tile_behind_surface_weight;
                        lfs::core::Tensor tile_prior_surface_depth;
                        lfs::core::Tensor tile_grad_normal;
                        lfs::core::Tensor adapted_target_depth;
                        const lfs::training::kernels::DepthAnchor* active_depth_anchor = nullptr;
                        std::optional<lfs::training::kernels::DepthRayGrid> active_depth_ray_grid;
                        bool median_grad_active = false;
                        lfs::core::Tensor tile_error_map;
                        lfs::core::Tensor mask_tile;
                        // Retain the photometric workspace view through all normal terms.
                        lfs::core::Tensor normal_terms_weight;
                        bool depth_grad_buffers_active = false;
                        bool distortion_grad_buffers_active = false;
                        const bool value_only_geom = step_params.value_only_geometry_grad;
                        const auto roi_weight_ptr_on_stream =
                            [&](const cudaStream_t stream) -> const float* {
                            if (!roi_weight.is_valid()) {
                                return nullptr;
                            }
                            roi_weight.sync_to_stream(stream);
                            return roi_weight.ptr<float>();
                        };

                        const auto normal_weight_ptr_on_stream =
                            [&](const cudaStream_t stream) -> const float* {
                            if (!normal_terms_weight.is_valid()) {
                                return roi_weight_ptr_on_stream(stream);
                            }
                            normal_terms_weight.sync_to_stream(stream);
                            return normal_terms_weight.ptr<float>();
                        };

                        const auto ensure_depth_grad_buffers =
                            [&](const lfs::core::Tensor& rendered_depth,
                                const cudaStream_t stream,
                                const bool clear_for_accumulation) {
                                if (!depth_loss_grad_.is_valid() ||
                                    depth_loss_grad_.shape() != rendered_depth.shape()) {
                                    depth_loss_grad_ = lfs::core::Tensor::empty(
                                        rendered_depth.shape(), lfs::core::Device::CUDA);
                                }
                                depth_loss_grad_.set_stream(stream);
                                if (!depth_loss_grad_alpha_.is_valid() ||
                                    depth_loss_grad_alpha_.shape() != rendered_depth.shape()) {
                                    depth_loss_grad_alpha_ = lfs::core::Tensor::empty(
                                        rendered_depth.shape(), lfs::core::Device::CUDA);
                                }
                                depth_loss_grad_alpha_.set_stream(stream);
                                if (clear_for_accumulation) {
                                    depth_loss_grad_.zero_();
                                    depth_loss_grad_alpha_.zero_();
                                }
                                depth_grad_buffers_active = true;
                            };

                        const auto merge_depth_grad_buffers = [&]() {
                            const bool merge_alpha =
                                value_only_geom ? distortion_grad_buffers_active : depth_grad_buffers_active;
                            if (!merge_alpha) {
                                return;
                            }
                            if (tile_grad_alpha.is_valid() && tile_grad_alpha.numel() > 0) {
                                auto existing_alpha_grad = tile_grad_alpha;
                                if (existing_alpha_grad.ndim() == 3 && existing_alpha_grad.shape()[0] == 1) {
                                    existing_alpha_grad = existing_alpha_grad.squeeze(0);
                                }
                                depth_loss_grad_alpha_.add_(existing_alpha_grad);
                            }
                            tile_grad_depth = value_only_geom ? depth_distortion_s1_grad_ : depth_loss_grad_;
                            tile_grad_alpha = depth_loss_grad_alpha_;
                        };

                        // 1) Compute photometric loss (populates ssim_map in workspace)
                        const bool use_mask = step_params.mask_mode != lfs::core::param::MaskMode::None &&
                                              (cam->has_mask() || (step_params.use_alpha_as_mask && cam->has_alpha()));
                        const auto diffuse_sidecar =
                            (cam && !cam->is_undistort_prepared())
                                ? photometric_weights_.weight_for_camera(cam->uid())
                                : std::optional<float>{};
                        const bool has_blur_weight =
                            diffuse_sidecar.has_value() && *diffuse_sidecar < 0.9999f;
                        const bool used_masked_fused =
                            (step_params.thin_structure_weight > 0.0f || roi_weight.is_valid() ||
                             step_params.loss_saturation_threshold > 0.0f ||
                             (use_mask &&
                              (step_params.mask_mode == lfs::core::param::MaskMode::Segment ||
                               step_params.mask_mode == lfs::core::param::MaskMode::Ignore ||
                               step_params.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore))) &&
                            step_params.lambda_dssim > 0.0f;
                        {
                            LFS_VRAM_SCOPE("train.photometric_loss");
                            LOG_VRAM_DIFF("train.photometric_loss");
                            if (use_mask) {
                                if (!composite_target_alpha_ && pipelined_mask_.is_valid() &&
                                    pipelined_mask_.numel() > 0) {
                                    mask_tile = pipelined_mask_;
                                } else {
                                    mask_tile = cam->load_and_get_mask(
                                        params_.dataset.resize_factor,
                                        params_.dataset.max_width,
                                        step_params.invert_masks,
                                        step_params.mask_threshold,
                                        step_params.mask_mode != lfs::core::param::MaskMode::SegmentAndIgnore,
                                        true,
                                        step_params.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore);
                                }
                            }
                            const auto structure_map = prepare_target(corrected_image, mask_tile, use_mask);
                            lfs::core::Tensor photometric_roi_weight = roi_weight;
                            if (step_params.loss_saturation_threshold > 0.0f &&
                                corrected_image.is_valid() && gt_tile.is_valid() &&
                                corrected_image.dtype() == lfs::core::DataType::Float32 &&
                                (gt_tile.dtype() == lfs::core::DataType::Float32 ||
                                 gt_tile.dtype() == lfs::core::DataType::UInt8) &&
                                corrected_image.shape() == gt_tile.shape() && corrected_image.ndim() == 3) {
                                const auto gt_sat =
                                    gt_tile.dtype() == lfs::core::DataType::UInt8
                                        ? gt_tile.to(lfs::core::DataType::Float32) / 255.0f
                                        : gt_tile;
                                const int sat_h = static_cast<int>(corrected_image.shape()[1]);
                                const int sat_w = static_cast<int>(corrected_image.shape()[2]);
                                const lfs::core::TensorShape sat_shape{static_cast<size_t>(sat_h), static_cast<size_t>(sat_w)};
                                if (!sat_mask_buffer_.is_valid() || sat_mask_buffer_.shape() != sat_shape) {
                                    sat_mask_buffer_ = lfs::core::Tensor::empty(
                                        sat_shape, lfs::core::Device::CUDA, lfs::core::DataType::Float32);
                                }
                                const cudaStream_t sat_stream = corrected_image.stream();
                                sat_mask_buffer_.set_stream(sat_stream);
                                if (roi_weight.is_valid())
                                    roi_weight.sync_to_stream(sat_stream);
                                gt_sat.sync_to_stream(sat_stream);
                                kernels::launch_apply_saturation_mask(
                                    corrected_image.ptr<float>(),
                                    gt_sat.ptr<float>(),
                                    roi_weight.is_valid() ? roi_weight.ptr<float>() : nullptr,
                                    sat_mask_buffer_.ptr<float>(),
                                    sat_h, sat_w,
                                    step_params.loss_saturation_threshold,
                                    sat_stream);
                                photometric_roi_weight = sat_mask_buffer_;
                            }
                            if (use_mask || photometric_roi_weight.is_valid() || structure_map.is_valid()) {

                                auto result = compute_photometric_loss_with_mask(
                                    corrected_image, gt_tile, mask_tile, photometric_roi_weight, output.alpha,
                                    step_params, raw_loss_input, structure_map, iter, learning_fit,
                                    has_blur_weight ? diffuse_sidecar : std::nullopt, &opacity_roi_weight);
                                if (!result) {
                                    nvtxRangePop();
                                    return lfs::Status::failure(lfs::from_legacy_expected<StepDisposition>(
                                               std::unexpected(result.error()),
                                               lfs::LegacyErrorContext{
                                                   .code = lfs::ErrorCode::Internal,
                                                   .domain = lfs::ErrorDomain::Training,
                                                   .operation = "photometric loss with mask",
                                                   .source = LFS_SOURCE_SITE_CURRENT(),
                                               })
                                        .error());
                                }
                                tile_loss = result->loss;
                                tile_grad = result->grad_corrected;
                                tile_raw_gradient = result->raw_gradient;
                                tile_raw_residual = result->raw_residual;
                                tile_grad_alpha = result->grad_alpha;
                                tile_mask_regularization_loss = result->mask_regularization_loss;
                                normal_terms_weight = result->normal_pixel_weight;
                                accum_term(loss_breakdown.photo, tile_loss);
                                accum_term(loss_breakdown.mask_reg, tile_mask_regularization_loss);
                            } else {
                                auto result = compute_photometric_loss_with_gradient(
                                    corrected_image, gt_tile, step_params, raw_loss_input, iter, learning_fit,
                                    has_blur_weight ? diffuse_sidecar : std::nullopt);
                                if (!result) {
                                    nvtxRangePop();
                                    return lfs::Status::failure(lfs::from_legacy_expected<StepDisposition>(
                                               std::unexpected(result.error()),
                                               lfs::LegacyErrorContext{
                                                   .code = lfs::ErrorCode::Internal,
                                                   .domain = lfs::ErrorDomain::Training,
                                                   .operation = "photometric loss with gradient",
                                                   .source = LFS_SOURCE_SITE_CURRENT(),
                                               })
                                        .error());
                                }
                                tile_loss = result->loss;
                                tile_grad = result->grad_corrected;
                                tile_raw_gradient = result->raw_gradient;
                                tile_raw_residual = result->raw_residual;
                                accum_term(loss_breakdown.photo, tile_loss);
                            }
                            if (roi_report_weight.is_valid()) {
                                region_image_loss = report_region_image_loss(
                                    corrected_image, raw_loss_input, gt_tile, mask_tile, roi_report_weight,
                                    structure_map, step_params, iter, tile_mask_regularization_loss);
                                reported_image_loss = tile_loss;
                            }
                        }

                        if (run_gut_gaussian_backward &&
                            step_params.use_depth_loss &&
                            step_params.depth_loss_weight > 0.0f &&
                            output.depth.is_valid() &&
                            output.depth.numel() > 0 &&
                            output.alpha.is_valid() &&
                            output.alpha.numel() > 0) {
                            LFS_VRAM_SCOPE("train.depth_loss");
                            LOG_VRAM_DIFF("train.depth_loss");

                            lfs::core::Tensor target_depth;
                            bool depth_own_size = false;
                            if (!fit && cached_fitted_target_depth.is_valid() &&
                                output.depth.ndim() == 2 &&
                                cached_fitted_target_depth.shape()[0] == output.depth.shape()[0] &&
                                cached_fitted_target_depth.shape()[1] == output.depth.shape()[1]) {
                                target_depth = cached_fitted_target_depth;
                            } else if (pipelined_depth_.is_valid() && pipelined_depth_.numel() > 0) {
                                target_depth = pipelined_depth_;
                                depth_own_size = pipelined_depth_own_size_;
                            } else if (cam->has_depth()) {
                                target_depth = cam->load_and_get_depth(
                                    params_.dataset.resize_factor,
                                    params_.dataset.max_width);
                            }

                            if (target_depth.is_valid() && target_depth.numel() > 0) {
                                if (target_depth.ndim() == 3 && target_depth.shape()[0] == 1) {
                                    target_depth = target_depth.squeeze(0);
                                }
                                if (target_depth.device() != lfs::core::Device::CUDA) {
                                    target_depth = target_depth.cuda();
                                }
                                if (!target_depth.is_contiguous()) {
                                    target_depth = target_depth.contiguous();
                                }
                                // The priors are registered to the photograph, so they follow it through the field.
                                if (fit)
                                    target_depth = fit->follow(target_depth, false);

                                lfs::core::Tensor rendered_depth = output.depth;
                                if (rendered_depth.ndim() == 3 && rendered_depth.shape()[0] == 1) {
                                    rendered_depth = rendered_depth.squeeze(0);
                                }
                                if (!rendered_depth.is_contiguous()) {
                                    rendered_depth = rendered_depth.contiguous();
                                }

                                lfs::core::Tensor rendered_alpha = output.alpha;
                                if (rendered_alpha.ndim() == 3 && rendered_alpha.shape()[0] == 1) {
                                    rendered_alpha = rendered_alpha.squeeze(0);
                                }
                                if (!rendered_alpha.is_contiguous()) {
                                    rendered_alpha = rendered_alpha.contiguous();
                                }

                                const cudaStream_t depth_stream = rendered_depth.stream();
                                target_depth.sync_to_stream(depth_stream);

                                if (target_depth.ndim() == 2 && rendered_depth.ndim() == 2) {
                                    const int render_h = static_cast<int>(rendered_depth.shape()[0]);
                                    const int render_w = static_cast<int>(rendered_depth.shape()[1]);
                                    if (depth_own_size) {
                                        // Depth that travelled at its own size gets the loader's resize here.
                                        target_depth = lfs::core::fit_depth_prior(
                                            target_depth, pipelined_prior_target_height_, pipelined_prior_target_width_,
                                            render_h, render_w, depth_stream);
                                    } else if (target_depth.shape()[0] != rendered_depth.shape()[0] ||
                                               target_depth.shape()[1] != rendered_depth.shape()[1]) {
                                        target_depth = lfs::core::fit_depth_prior(
                                            target_depth, render_h, render_w, render_h, render_w, depth_stream);
                                    }
                                }

                                const bool depth_shape_matches =
                                    target_depth.is_valid() &&
                                    target_depth.ndim() == 2 &&
                                    rendered_depth.ndim() == 2 &&
                                    rendered_alpha.ndim() == 2 &&
                                    target_depth.shape()[0] == rendered_depth.shape()[0] &&
                                    target_depth.shape()[1] == rendered_depth.shape()[1] &&
                                    target_depth.shape()[0] == rendered_alpha.shape()[0] &&
                                    target_depth.shape()[1] == rendered_alpha.shape()[1];

                                if (depth_shape_matches) {
                                    const size_t num_depth_pixels = rendered_depth.numel();
                                    const size_t depth_partials =
                                        lfs::training::kernels::depth_loss_partial_count(num_depth_pixels);
                                    const int total_iterations =
                                        std::max(1, step_params.resolved_total_iterations());
                                    const float depth_progress =
                                        std::min(static_cast<float>(iter) / static_cast<float>(total_iterations), 1.0f);
                                    const float depth_weight_now =
                                        step_params.depth_loss_weight *
                                        std::pow(kDepthLossFinalScale, depth_progress);

                                    if (!depth_loss_scalar_.is_valid()) {
                                        depth_loss_scalar_ = lfs::core::Tensor::zeros({1}, lfs::core::Device::CUDA);
                                    }
                                    depth_loss_scalar_.set_stream(depth_stream);
                                    if (!depth_loss_partials_.is_valid() ||
                                        depth_loss_partials_.shape()[0] != depth_partials) {
                                        depth_loss_partials_ = lfs::core::Tensor::empty({depth_partials}, lfs::core::Device::CUDA);
                                    }
                                    depth_loss_partials_.set_stream(depth_stream);

                                    const lfs::training::kernels::DepthAnchor* depth_anchor = nullptr;
                                    if (const auto anchor_it = depth_anchors_.find(cam->uid());
                                        anchor_it != depth_anchors_.end()) {
                                        depth_anchor = &anchor_it->second;
                                    }
                                    if (depth_anchor_fit_attempted_ && depth_anchor != nullptr && depth_anchor->valid) {
                                        ensure_depth_grad_buffers(rendered_depth, depth_stream, false);
                                        const int depth_width = static_cast<int>(rendered_depth.shape()[1]);
                                        const int depth_height = static_cast<int>(rendered_depth.shape()[0]);
                                        const float depth_prior_qstep = cam->depth_prior_quantization_step();
                                        const int x0 = gsplat_ctx->render_tile_x_offset;
                                        const int y0 = gsplat_ctx->render_tile_y_offset;
                                        const auto ray_grid = depth_prior_ray_grid(
                                            *cam, x0, y0, las_prior_sidecar_ && las_prior_sidecar_->ray_distance);
                                        adapted_target_depth = target_depth;
                                        active_depth_anchor = depth_anchor;
                                        active_depth_ray_grid = ray_grid;
                                        lfs::core::pin_operands({&rendered_depth, &rendered_alpha, &target_depth});

                                        if (depth_anchor->metric_exact) {
                                            const bool use_median_sup =
                                                gsplat_ctx && normal_supervision_started &&
                                                output.median_depth.is_valid() && output.median_depth.numel() > 0;
                                            lfs::core::Tensor median_depth_tensor;
                                            float* median_depth_ptr = nullptr;
                                            float* median_grad_ptr = nullptr;
                                            if (use_median_sup) {
                                                median_depth_tensor = output.median_depth;
                                                if (median_depth_tensor.ndim() == 3 &&
                                                    median_depth_tensor.shape()[0] == 1) {
                                                    median_depth_tensor = median_depth_tensor.squeeze(0);
                                                }
                                                if (!median_depth_tensor.is_contiguous()) {
                                                    median_depth_tensor = median_depth_tensor.contiguous();
                                                }
                                                median_depth_tensor.sync_to_stream(depth_stream);
                                                if (!median_depth_grad_.is_valid() ||
                                                    median_depth_grad_.shape() != rendered_depth.shape()) {
                                                    median_depth_grad_ = lfs::core::Tensor::empty(
                                                        rendered_depth.shape(), lfs::core::Device::CUDA);
                                                }
                                                median_depth_grad_.set_stream(depth_stream);
                                                lfs::core::pin_operands({&median_depth_tensor, &median_depth_grad_});
                                                median_depth_ptr = median_depth_tensor.ptr<float>();
                                                median_grad_ptr = median_depth_grad_.ptr<float>();
                                                median_grad_active = true;
                                                tile_grad_median_depth = median_depth_grad_;
                                            }
                                            const float metric_decay = std::pow(0.05f, depth_progress);
                                            const float w_expected = 0.10f * step_params.depth_loss_weight * metric_decay;
                                            const float w_grad = 0.08f * step_params.depth_loss_weight * metric_decay;
                                            const float w_median =
                                                use_median_sup
                                                    ? (0.08f * step_params.depth_loss_weight * metric_decay)
                                                    : 0.0f;
                                            const float* const metric_pixel_weight =
                                                normal_weight_ptr_on_stream(depth_stream);
                                            lfs::training::kernels::launch_metric_depth_loss(
                                                rendered_depth.ptr<float>(),
                                                rendered_alpha.ptr<float>(),
                                                median_depth_ptr,
                                                target_depth.ptr<float>(),
                                                depth_loss_grad_.ptr<float>(),
                                                depth_loss_grad_alpha_.ptr<float>(),
                                                median_grad_ptr,
                                                depth_loss_scalar_.ptr<float>(),
                                                depth_loss_partials_.ptr<float>(),
                                                depth_width,
                                                depth_height,
                                                w_expected,
                                                w_median,
                                                w_grad,
                                                depth_prior_qstep,
                                                depth_anchor,
                                                depth_stream,
                                                metric_pixel_weight,
                                                ray_grid ? &*ray_grid : nullptr);
                                        } else {
                                            const float* const depth_pixel_weight =
                                                normal_weight_ptr_on_stream(depth_stream);
                                            lfs::training::kernels::launch_depth_loss(
                                                rendered_depth.ptr<float>(),
                                                rendered_alpha.ptr<float>(),
                                                target_depth.ptr<float>(),
                                                depth_loss_grad_.ptr<float>(),
                                                depth_loss_grad_alpha_.ptr<float>(),
                                                depth_loss_scalar_.ptr<float>(),
                                                depth_loss_partials_.ptr<float>(),
                                                depth_width,
                                                depth_height,
                                                depth_weight_now,
                                                kDepthLossGradientTermWeight,
                                                depth_prior_qstep,
                                                depth_anchor,
                                                depth_stream,
                                                depth_pixel_weight,
                                                ray_grid ? &*ray_grid : nullptr);
                                        }

                                        tile_loss = tile_loss + depth_loss_scalar_;
                                        accum_term(loss_breakdown.depth, depth_loss_scalar_);
                                        // Rendered against an external depth target, the loss changes along the
                                        // ray-depth coordinate: this step leaves the coordinate alone.
                                        if (depth_weight_now > 0.0f)
                                            strategy_->get_optimizer().skip_ray_depth_step();
                                    }
                                } else {
                                    LOG_WARN("Skipping depth loss for '{}': rendered depth shape and target depth shape differ",
                                             cam->image_name());
                                }
                            }
                        }

                        if (run_gut_gaussian_backward &&
                            normal_loss_weight_now > 0.0f &&
                            output.normal.is_valid() &&
                            output.normal.numel() > 0 &&
                            output.alpha.is_valid() &&
                            output.alpha.numel() > 0) {
                            LFS_VRAM_SCOPE("train.normal_loss");
                            LOG_VRAM_DIFF("train.normal_loss");

                            lfs::core::Tensor target_normal;
                            bool normal_own_size = false;
                            if (pipelined_normal_.is_valid() && pipelined_normal_.numel() > 0) {
                                target_normal = pipelined_normal_;
                                normal_own_size = pipelined_normal_own_size_;
                            } else if (cam->has_normal()) {
                                target_normal = cam->load_and_get_normal(
                                    params_.dataset.resize_factor,
                                    params_.dataset.max_width,
                                    lfs::core::Camera::NormalPriorDecode{
                                        normal_prior_srgb_,
                                        normal_prior_flip_yz_,
                                        normal_prior_world_space_,
                                        normal_prior_world_rotation_});
                                // Per-camera GPU caching of [3,H,W] priors accumulates
                                // unbounded VRAM on large datasets; the fallback path
                                // re-decodes instead (the pipelined loader is the fast path).
                                cam->release_normal_cache();
                            }

                            if (target_normal.is_valid() && target_normal.numel() > 0) {
                                if (fit)
                                    target_normal = fit->follow(target_normal.cuda().contiguous(), true);
                                lfs::core::Tensor rendered_normal = output.normal;
                                if (!rendered_normal.is_contiguous()) {
                                    rendered_normal = rendered_normal.contiguous();
                                }

                                lfs::core::Tensor rendered_alpha = output.alpha;
                                if (rendered_alpha.ndim() == 3 && rendered_alpha.shape()[0] == 1) {
                                    rendered_alpha = rendered_alpha.squeeze(0);
                                }
                                if (!rendered_alpha.is_contiguous()) {
                                    rendered_alpha = rendered_alpha.contiguous();
                                }

                                const cudaStream_t normal_stream = rendered_normal.stream();
                                const int render_h = static_cast<int>(rendered_normal.shape()[1]);
                                const int render_w = static_cast<int>(rendered_normal.shape()[2]);

                                if (normal_own_size && target_normal.ndim() == 3) {
                                    // Normals that travelled at their own size get the loader's resize here.
                                    target_normal = lfs::core::fit_normal_prior(
                                        target_normal, pipelined_prior_target_height_, pipelined_prior_target_width_,
                                        render_h, render_w, normal_stream);
                                } else if (target_normal.ndim() == 3 &&
                                           (target_normal.shape()[1] != rendered_normal.shape()[1] ||
                                            target_normal.shape()[2] != rendered_normal.shape()[2])) {
                                    target_normal = lfs::core::fit_normal_prior(
                                        target_normal, render_h, render_w, render_h, render_w, normal_stream);
                                }

                                const bool normal_shape_matches =
                                    target_normal.is_valid() &&
                                    target_normal.ndim() == 3 &&
                                    target_normal.shape()[0] == 3 &&
                                    target_normal.shape()[1] == rendered_normal.shape()[1] &&
                                    target_normal.shape()[2] == rendered_normal.shape()[2];

                                if (normal_shape_matches) {
                                    if (!target_normal.is_contiguous()) {
                                        target_normal = target_normal.contiguous();
                                    }
                                    const size_t num_normal_pixels =
                                        static_cast<size_t>(render_h) * static_cast<size_t>(render_w);
                                    const float* const normal_pixel_weight =
                                        normal_weight_ptr_on_stream(normal_stream);

                                    if (normal_loss_weight_now > 0.0f) {
                                        const size_t normal_partials =
                                            lfs::training::kernels::normal_loss_partial_count(num_normal_pixels);

                                        if (!normal_loss_scalar_.is_valid()) {
                                            normal_loss_scalar_ = lfs::core::Tensor::zeros({1}, lfs::core::Device::CUDA);
                                        }
                                        normal_loss_scalar_.set_stream(normal_stream);
                                        if (!normal_loss_grad_.is_valid() ||
                                            normal_loss_grad_.shape() != rendered_normal.shape()) {
                                            normal_loss_grad_ = lfs::core::Tensor::empty(rendered_normal.shape(), lfs::core::Device::CUDA);
                                        }
                                        normal_loss_grad_.set_stream(normal_stream);
                                        if (!normal_loss_partials_.is_valid() ||
                                            normal_loss_partials_.shape()[0] != normal_partials) {
                                            normal_loss_partials_ = lfs::core::Tensor::empty({normal_partials}, lfs::core::Device::CUDA);
                                        }
                                        normal_loss_partials_.set_stream(normal_stream);

                                        lfs::core::Tensor raw_normal_for_grid;
                                        const bool use_normal_grid_step =
                                            normal_bilateral_grid_ && step_params.use_normal_bilateral_grid &&
                                            cam->uid() >= 0 && cam->uid() < normal_bilateral_grid_->num_views();
                                        float* normal_target_grad_ptr = nullptr;
                                        if (use_normal_grid_step) {
                                            raw_normal_for_grid = target_normal;
                                            target_normal = normal_bilateral_grid_->apply(
                                                raw_normal_for_grid, cam->uid(), normal_stream);
                                            if (!normal_target_grad_.is_valid() ||
                                                normal_target_grad_.shape() != rendered_normal.shape()) {
                                                normal_target_grad_ = lfs::core::Tensor::empty(
                                                    rendered_normal.shape(), lfs::core::Device::CUDA);
                                            }
                                            normal_target_grad_.set_stream(normal_stream);
                                            normal_target_grad_ptr = normal_target_grad_.ptr<float>();
                                        }

                                        lfs::core::pin_operands({&rendered_normal, &rendered_alpha, &target_normal});
                                        lfs::training::kernels::launch_normal_loss(
                                            rendered_normal.ptr<float>(),
                                            rendered_alpha.ptr<float>(),
                                            target_normal.ptr<float>(),
                                            normal_loss_grad_.ptr<float>(),
                                            normal_loss_scalar_.ptr<float>(),
                                            normal_loss_partials_.ptr<float>(),
                                            render_w,
                                            render_h,
                                            normal_loss_weight_now,
                                            normal_stream,
                                            normal_pixel_weight,
                                            normal_target_grad_ptr);
                                        if (use_normal_grid_step) {
                                            normal_bilateral_grid_->zero_grad(normal_stream);
                                            normal_bilateral_grid_->backward(
                                                raw_normal_for_grid, normal_target_grad_, cam->uid(), normal_stream);
                                            normal_grid_step_pending = true;
                                            normal_grid_stream = normal_stream;
                                        }
                                        tile_grad_normal = normal_loss_grad_;
                                        tile_loss = tile_loss + normal_loss_scalar_;
                                        accum_term(loss_breakdown.normal, normal_loss_scalar_);
                                    }

                                    if (normal_loss_weight_now > 0.0f &&
                                        output.depth.is_valid() &&
                                        output.depth.numel() > 0 &&
                                        cam->camera_width() > 0 && cam->camera_height() > 0 &&
                                        (gsplat_ctx || (cam->focal_x() > 0.0f && cam->focal_y() > 0.0f))) {
                                        lfs::core::Tensor rendered_depth = output.depth;
                                        if (rendered_depth.ndim() == 3 && rendered_depth.shape()[0] == 1) {
                                            rendered_depth = rendered_depth.squeeze(0);
                                        }
                                        if (!rendered_depth.is_contiguous()) {
                                            rendered_depth = rendered_depth.contiguous();
                                        }
                                        const bool prior_depth_shapes_match =
                                            rendered_depth.ndim() == 2 &&
                                            rendered_alpha.ndim() == 2 &&
                                            rendered_depth.shape()[0] == rendered_normal.shape()[1] &&
                                            rendered_depth.shape()[1] == rendered_normal.shape()[2] &&
                                            rendered_alpha.shape()[0] == rendered_normal.shape()[1] &&
                                            rendered_alpha.shape()[1] == rendered_normal.shape()[2];
                                        if (prior_depth_shapes_match) {
                                            ensure_depth_grad_buffers(
                                                rendered_depth, normal_stream, !depth_grad_buffers_active);

                                            const size_t prior_depth_partials =
                                                lfs::training::kernels::normal_consistency_partial_count(num_normal_pixels);
                                            if (!normal_prior_depth_scalar_.is_valid()) {
                                                normal_prior_depth_scalar_ =
                                                    lfs::core::Tensor::zeros({1}, lfs::core::Device::CUDA);
                                            }
                                            normal_prior_depth_scalar_.set_stream(normal_stream);
                                            if (!normal_consistency_partials_.is_valid() ||
                                                normal_consistency_partials_.shape()[0] != prior_depth_partials) {
                                                normal_consistency_partials_ =
                                                    lfs::core::Tensor::empty({prior_depth_partials}, lfs::core::Device::CUDA);
                                            }
                                            normal_consistency_partials_.set_stream(normal_stream);

                                            const float fx = cam->focal_x() * static_cast<float>(render_w) /
                                                             static_cast<float>(cam->camera_width());
                                            const float fy = cam->focal_y() * static_cast<float>(render_h) /
                                                             static_cast<float>(cam->camera_height());
                                            const float cx = cam->center_x() * static_cast<float>(render_w) /
                                                             static_cast<float>(cam->camera_width());
                                            const float cy = cam->center_y() * static_cast<float>(render_h) /
                                                             static_cast<float>(cam->camera_height());

                                            lfs::core::pin_operands({&target_normal, &rendered_depth, &rendered_alpha});
                                            lfs::training::kernels::launch_normal_prior_depth_loss(
                                                target_normal.ptr<float>(),
                                                rendered_depth.ptr<float>(),
                                                rendered_alpha.ptr<float>(),
                                                depth_loss_grad_.ptr<float>(),
                                                depth_loss_grad_alpha_.ptr<float>(),
                                                normal_prior_depth_scalar_.ptr<float>(),
                                                normal_consistency_partials_.ptr<float>(),
                                                render_w,
                                                render_h,
                                                fx,
                                                fy,
                                                cx,
                                                cy,
                                                normal_loss_weight_now,
                                                normal_stream,
                                                normal_pixel_weight,
                                                gsplat_ctx ? gsplat_ctx->camera_rays.ptr<float>() : nullptr,
                                                gsplat_ctx && gsplat_ctx->camera_model == ::CameraModelType::EQUIRECTANGULAR);
                                            tile_loss = tile_loss + normal_prior_depth_scalar_;
                                            accum_term(loss_breakdown.normal_depth, normal_prior_depth_scalar_);
                                            strategy_->get_optimizer().skip_ray_depth_step();
                                        }
                                    }
                                } else {
                                    LOG_WARN("Skipping normal loss for '{}': rendered normal shape and target normal shape differ",
                                             cam->image_name());
                                }
                            }
                        }

                        if (run_gut_gaussian_backward &&
                            normal_supervision_started &&
                            step_params.normal_consistency_weight > 0.0f &&
                            output.normal.is_valid() &&
                            output.normal.numel() > 0 &&
                            output.depth.is_valid() &&
                            output.depth.numel() > 0 &&
                            output.alpha.is_valid() &&
                            output.alpha.numel() > 0) {
                            LFS_VRAM_SCOPE("train.normal_consistency_loss");
                            LOG_VRAM_DIFF("train.normal_consistency_loss");

                            lfs::core::Tensor rendered_normal = output.normal;
                            if (!rendered_normal.is_contiguous()) {
                                rendered_normal = rendered_normal.contiguous();
                            }
                            lfs::core::Tensor rendered_depth = output.depth;
                            if (rendered_depth.ndim() == 3 && rendered_depth.shape()[0] == 1) {
                                rendered_depth = rendered_depth.squeeze(0);
                            }
                            if (!rendered_depth.is_contiguous()) {
                                rendered_depth = rendered_depth.contiguous();
                            }
                            lfs::core::Tensor rendered_alpha = output.alpha;
                            if (rendered_alpha.ndim() == 3 && rendered_alpha.shape()[0] == 1) {
                                rendered_alpha = rendered_alpha.squeeze(0);
                            }
                            if (!rendered_alpha.is_contiguous()) {
                                rendered_alpha = rendered_alpha.contiguous();
                            }

                            const int render_h = static_cast<int>(rendered_normal.shape()[1]);
                            const int render_w = static_cast<int>(rendered_normal.shape()[2]);
                            const bool consistency_shapes_match =
                                rendered_normal.ndim() == 3 &&
                                rendered_normal.shape()[0] == 3 &&
                                rendered_depth.ndim() == 2 &&
                                rendered_alpha.ndim() == 2 &&
                                rendered_depth.shape()[0] == rendered_normal.shape()[1] &&
                                rendered_depth.shape()[1] == rendered_normal.shape()[2] &&
                                rendered_alpha.shape()[0] == rendered_normal.shape()[1] &&
                                rendered_alpha.shape()[1] == rendered_normal.shape()[2] &&
                                cam->camera_width() > 0 && cam->camera_height() > 0 &&
                                (gsplat_ctx || (cam->focal_x() > 0.0f && cam->focal_y() > 0.0f));

                            if (consistency_shapes_match) {
                                const cudaStream_t consistency_stream = rendered_normal.stream();

                                if (!tile_grad_normal.is_valid()) {
                                    if (!normal_loss_grad_.is_valid() ||
                                        normal_loss_grad_.shape() != rendered_normal.shape()) {
                                        normal_loss_grad_ = lfs::core::Tensor::empty(rendered_normal.shape(), lfs::core::Device::CUDA);
                                    }
                                    normal_loss_grad_.set_stream(consistency_stream);
                                    normal_loss_grad_.zero_();
                                    tile_grad_normal = normal_loss_grad_;
                                }
                                ensure_depth_grad_buffers(
                                    rendered_depth, consistency_stream, !depth_grad_buffers_active);

                                const size_t num_consistency_pixels =
                                    static_cast<size_t>(render_h) * static_cast<size_t>(render_w);
                                const size_t consistency_partials =
                                    lfs::training::kernels::normal_consistency_partial_count(num_consistency_pixels);
                                if (!normal_consistency_scalar_.is_valid()) {
                                    normal_consistency_scalar_ = lfs::core::Tensor::zeros({1}, lfs::core::Device::CUDA);
                                }
                                normal_consistency_scalar_.set_stream(consistency_stream);
                                if (!normal_consistency_partials_.is_valid() ||
                                    normal_consistency_partials_.shape()[0] != consistency_partials) {
                                    normal_consistency_partials_ = lfs::core::Tensor::empty({consistency_partials}, lfs::core::Device::CUDA);
                                }
                                normal_consistency_partials_.set_stream(consistency_stream);

                                const float fx = cam->focal_x() * static_cast<float>(render_w) /
                                                 static_cast<float>(cam->camera_width());
                                const float fy = cam->focal_y() * static_cast<float>(render_h) /
                                                 static_cast<float>(cam->camera_height());
                                const float cx = cam->center_x() * static_cast<float>(render_w) /
                                                 static_cast<float>(cam->camera_width());
                                const float cy = cam->center_y() * static_cast<float>(render_h) /
                                                 static_cast<float>(cam->camera_height());

                                lfs::core::pin_operands(
                                    {&rendered_normal, &rendered_depth, &rendered_alpha, &tile_grad_normal});
                                const float* const consistency_pixel_weight =
                                    normal_weight_ptr_on_stream(consistency_stream);
                                lfs::training::kernels::launch_normal_consistency_loss(
                                    rendered_normal.ptr<float>(),
                                    rendered_depth.ptr<float>(),
                                    rendered_alpha.ptr<float>(),
                                    tile_grad_normal.ptr<float>(),
                                    depth_loss_grad_.ptr<float>(),
                                    depth_loss_grad_alpha_.ptr<float>(),
                                    normal_consistency_scalar_.ptr<float>(),
                                    normal_consistency_partials_.ptr<float>(),
                                    render_w,
                                    render_h,
                                    fx,
                                    fy,
                                    cx,
                                    cy,
                                    step_params.normal_consistency_weight,
                                    consistency_stream,
                                    consistency_pixel_weight,
                                    gsplat_ctx ? gsplat_ctx->camera_rays.ptr<float>() : nullptr,
                                    gsplat_ctx && gsplat_ctx->camera_model == ::CameraModelType::EQUIRECTANGULAR);

                                tile_loss = tile_loss + normal_consistency_scalar_;
                                accum_term(loss_breakdown.normal_cons, normal_consistency_scalar_);
                            }
                        }

                        if (value_only_geom && depth_grad_buffers_active) {
                            tile_grad_depth_value_only = depth_loss_grad_;
                        }

                        const bool prior_map_active =
                            gsplat_ctx && run_gut_gaussian_backward && active_depth_anchor &&
                            active_depth_anchor->metric_exact && adapted_target_depth.is_valid() &&
                            adapted_target_depth.numel() > 0 && output.depth.is_valid() &&
                            output.depth.numel() > 0 && output.alpha.is_valid() &&
                            output.alpha.numel() > 0;
                        if (prior_map_active) {
                            lfs::core::Tensor map_rendered_depth = output.depth;
                            if (map_rendered_depth.ndim() == 3 && map_rendered_depth.shape()[0] == 1) {
                                map_rendered_depth = map_rendered_depth.squeeze(0);
                            }
                            if (!map_rendered_depth.is_contiguous()) {
                                map_rendered_depth = map_rendered_depth.contiguous();
                            }
                            const cudaStream_t map_stream = map_rendered_depth.stream();
                            const int map_w = static_cast<int>(map_rendered_depth.shape()[1]);
                            const int map_h = static_cast<int>(map_rendered_depth.shape()[0]);
                            const float* const map_pixel_weight = normal_weight_ptr_on_stream(map_stream);
                            const float map_progress = std::clamp(
                                static_cast<float>(iter) /
                                    static_cast<float>(std::max(1, step_params.resolved_total_iterations())),
                                0.0f, 1.0f);
                            const float fs_start = std::min(step_params.normal_start_fraction, 0.08f);
                            const bool free_behind_active =
                                normal_supervision_started &&
                                step_params.depth_distortion_weight > 0.0f &&
                                map_progress >= fs_start;
                            const float ramp_fs =
                                free_behind_active ? std::clamp((map_progress - fs_start) / 0.12f, 0.0f, 1.0f) : 0.0f;
                            const float free_weight =
                                free_behind_active
                                    ? (0.08f * std::min(step_params.depth_distortion_weight / 0.05f, 2.0f) *
                                       ramp_fs)
                                    : 0.0f;
                            const float behind_weight =
                                (free_behind_active && behind_distrust_rows.is_valid())
                                    ? (0.80f * std::min(step_params.depth_distortion_weight / 0.05f, 2.0f) *
                                       ramp_fs)
                                    : 0.0f;

                            adapted_target_depth.sync_to_stream(map_stream);
                            if (!prior_surface_depth_.is_valid() ||
                                prior_surface_depth_.shape() != map_rendered_depth.shape()) {
                                prior_surface_depth_ = lfs::core::Tensor::empty(
                                    map_rendered_depth.shape(), lfs::core::Device::CUDA);
                            }
                            prior_surface_depth_.set_stream(map_stream);

                            float* free_limit_ptr = nullptr;
                            float* free_weight_ptr = nullptr;
                            if (free_weight > 0.0f) {
                                if (!free_space_limit_.is_valid() ||
                                    free_space_limit_.shape() != map_rendered_depth.shape()) {
                                    free_space_limit_ = lfs::core::Tensor::empty(
                                        map_rendered_depth.shape(), lfs::core::Device::CUDA);
                                }
                                free_space_limit_.set_stream(map_stream);
                                if (!free_space_weight_.is_valid() ||
                                    free_space_weight_.shape() != map_rendered_depth.shape()) {
                                    free_space_weight_ = lfs::core::Tensor::empty(
                                        map_rendered_depth.shape(), lfs::core::Device::CUDA);
                                }
                                free_space_weight_.set_stream(map_stream);
                                lfs::core::pin_operands({&free_space_limit_, &free_space_weight_});
                                free_limit_ptr = free_space_limit_.ptr<float>();
                                free_weight_ptr = free_space_weight_.ptr<float>();
                            }

                            float* behind_limit_ptr = nullptr;
                            float* behind_weight_ptr = nullptr;
                            if (behind_weight > 0.0f) {
                                if (!behind_surface_limit_.is_valid() ||
                                    behind_surface_limit_.shape() != map_rendered_depth.shape()) {
                                    behind_surface_limit_ = lfs::core::Tensor::empty(
                                        map_rendered_depth.shape(), lfs::core::Device::CUDA);
                                }
                                behind_surface_limit_.set_stream(map_stream);
                                if (!behind_surface_weight_.is_valid() ||
                                    behind_surface_weight_.shape() != map_rendered_depth.shape()) {
                                    behind_surface_weight_ = lfs::core::Tensor::empty(
                                        map_rendered_depth.shape(), lfs::core::Device::CUDA);
                                }
                                behind_surface_weight_.set_stream(map_stream);
                                lfs::core::pin_operands({&behind_surface_limit_, &behind_surface_weight_});
                                behind_limit_ptr = behind_surface_limit_.ptr<float>();
                                behind_weight_ptr = behind_surface_weight_.ptr<float>();
                            }

                            lfs::core::Tensor median_depth_tensor;
                            const float* median_depth_ptr = nullptr;
                            if ((free_weight > 0.0f || behind_weight > 0.0f) &&
                                output.median_depth.is_valid() && output.median_depth.numel() > 0) {
                                median_depth_tensor = output.median_depth;
                                if (median_depth_tensor.ndim() == 3 && median_depth_tensor.shape()[0] == 1) {
                                    median_depth_tensor = median_depth_tensor.squeeze(0);
                                }
                                if (!median_depth_tensor.is_contiguous()) {
                                    median_depth_tensor = median_depth_tensor.contiguous();
                                }
                                median_depth_tensor.sync_to_stream(map_stream);
                                lfs::core::pin_operands({&median_depth_tensor});
                                median_depth_ptr = median_depth_tensor.ptr<float>();
                            }

                            const uint8_t* solid_mask_u8 = nullptr;
                            const float* solid_mask_f32 = nullptr;
                            const uint8_t* solid_override_u8 = nullptr;
                            bool solid_mask_is_band = false;
                            lfs::core::Tensor behind_mask_contig;
                            lfs::core::Tensor behind_override_contig;
                            if (use_mask &&
                                step_params.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore) {
                                if (mask_tile.is_valid() && mask_tile.numel() > 0 &&
                                    mask_tile.device() == lfs::core::Device::CUDA) {
                                    lfs::core::Tensor m2d =
                                        (mask_tile.ndim() == 3 && mask_tile.shape()[0] == 1)
                                            ? mask_tile.squeeze(0)
                                            : mask_tile;
                                    if (m2d.ndim() == 2 && m2d.shape() == map_rendered_depth.shape()) {
                                        behind_mask_contig = m2d.is_contiguous() ? m2d : m2d.contiguous();
                                        behind_mask_contig.sync_to_stream(map_stream);
                                        lfs::core::pin_operands({&behind_mask_contig});
                                        if (behind_mask_contig.dtype() == lfs::core::DataType::Float32) {
                                            solid_mask_f32 = behind_mask_contig.ptr<float>();
                                            solid_mask_is_band = true;
                                        } else if (behind_mask_contig.dtype() == lfs::core::DataType::UInt8) {
                                            solid_mask_u8 = behind_mask_contig.ptr<uint8_t>();
                                            solid_mask_is_band = true;
                                        } else if (behind_mask_contig.dtype() == lfs::core::DataType::Bool) {
                                            solid_mask_u8 = behind_mask_contig.ptr<uint8_t>();
                                            solid_mask_is_band = false;
                                        }
                                    }
                                }
                                if (!mask_solid_band_authored_ && legacy_solid_mask_.is_valid() &&
                                    legacy_solid_mask_.device() == lfs::core::Device::CUDA &&
                                    legacy_solid_mask_.dtype() == lfs::core::DataType::UInt8 &&
                                    legacy_solid_mask_.shape() == map_rendered_depth.shape()) {
                                    behind_override_contig = legacy_solid_mask_.is_contiguous()
                                                                 ? legacy_solid_mask_
                                                                 : legacy_solid_mask_.contiguous();
                                    behind_override_contig.sync_to_stream(map_stream);
                                    lfs::core::pin_operands({&behind_override_contig});
                                    solid_override_u8 = behind_override_contig.ptr<uint8_t>();
                                }
                            }

                            lfs::core::pin_operands({&adapted_target_depth, &prior_surface_depth_});
                            lfs::training::kernels::launch_build_free_space_map(
                                adapted_target_depth.ptr<float>(),
                                map_w,
                                map_h,
                                active_depth_anchor->scale,
                                active_depth_anchor->shift,
                                free_weight,
                                free_limit_ptr,
                                free_weight_ptr,
                                map_stream,
                                map_pixel_weight,
                                active_depth_ray_grid ? &*active_depth_ray_grid : nullptr,
                                median_depth_ptr,
                                behind_weight,
                                behind_limit_ptr,
                                behind_weight_ptr,
                                solid_mask_u8,
                                solid_mask_f32,
                                solid_mask_is_band,
                                solid_override_u8,
                                prior_surface_depth_.ptr<float>());
                            tile_prior_surface_depth = prior_surface_depth_;
                            if (free_weight > 0.0f) {
                                tile_free_space_limit = free_space_limit_;
                                tile_free_space_weight = free_space_weight_;
                            }
                            if (behind_weight > 0.0f) {
                                tile_behind_surface_limit = behind_surface_limit_;
                                tile_behind_surface_weight = behind_surface_weight_;
                            }
                            if (grazing_surfel_prior_ && grazing_surfel_prior_->is_ready() &&
                                (iter < 2 * grazing_surfel_start_iter_ || (iter % 4 == 0))) {
                                const auto [gsp_fx, gsp_fy, gsp_cx, gsp_cy] = cam->get_intrinsics();
                                if (gsplat_ctx->radial_cuda.is_valid())
                                    gsplat_ctx->radial_cuda.sync_to_stream(map_stream);
                                if (gsplat_ctx->tangential_cuda.is_valid())
                                    gsplat_ctx->tangential_cuda.sync_to_stream(map_stream);
                                if (gsplat_ctx->thin_prism_cuda.is_valid())
                                    gsplat_ctx->thin_prism_cuda.sync_to_stream(map_stream);
                                kernels::SurfelCameraObsParams obs{};
                                obs.viewmat = gsplat_ctx->viewmat_ptr;
                                obs.camera_model = static_cast<int>(gsplat_ctx->camera_model);
                                obs.fx = gsp_fx;
                                obs.fy = gsp_fy;
                                obs.cx = gsp_cx;
                                obs.cy = gsp_cy;
                                obs.full_width = cam->image_width();
                                obs.full_height = cam->image_height();
                                obs.tile_x_offset = gsplat_ctx->render_tile_x_offset;
                                obs.tile_y_offset = gsplat_ctx->render_tile_y_offset;
                                obs.width = map_w;
                                obs.height = map_h;
                                obs.radial_ptr = gsplat_ctx->radial_ptr;
                                obs.tangential_ptr = gsplat_ctx->tangential_ptr;
                                obs.thin_prism_ptr = gsplat_ctx->thin_prism_ptr;
                                obs.prior_surface_depth = prior_surface_depth_.ptr<float>();
                                lfs::core::Tensor map_rendered_alpha;
                                const bool use_median_reject =
                                    iter >= 3 * grazing_surfel_start_iter_ &&
                                    median_depth_ptr != nullptr &&
                                    median_depth_tensor.ndim() == 2 &&
                                    median_depth_tensor.shape() == map_rendered_depth.shape();
                                if (use_median_reject) {
                                    map_rendered_alpha = output.alpha;
                                    if (map_rendered_alpha.ndim() == 3 && map_rendered_alpha.shape()[0] == 1) {
                                        map_rendered_alpha = map_rendered_alpha.squeeze(0);
                                    }
                                    if (!map_rendered_alpha.is_contiguous()) {
                                        map_rendered_alpha = map_rendered_alpha.contiguous();
                                    }
                                    if (map_rendered_alpha.ndim() == 2 &&
                                        map_rendered_alpha.shape() == map_rendered_depth.shape()) {
                                        map_rendered_alpha.sync_to_stream(map_stream);
                                        lfs::core::pin_operands({&map_rendered_alpha});
                                        obs.rendered_median_depth = median_depth_ptr;
                                        obs.rendered_alpha = map_rendered_alpha.ptr<float>();
                                    }
                                }
                                obs.mask_u8 = solid_mask_u8;
                                obs.mask_f32 = solid_mask_f32;
                                obs.mask_is_band = solid_mask_is_band;
                                grazing_surfel_prior_->update_observability(obs, map_stream);
                            }
                        }

                        if (gsplat_ctx && normal_supervision_started &&
                            step_params.depth_distortion_weight > 0.0f &&
                            output.depth_sq.is_valid() && output.depth_sq.numel() > 0) {
                            LFS_VRAM_SCOPE("train.depth_distortion_loss");
                            lfs::core::Tensor rendered_depth = output.depth.squeeze(0).contiguous();
                            lfs::core::Tensor rendered_depth_sq = output.depth_sq.squeeze(0).contiguous();
                            lfs::core::Tensor rendered_alpha = output.alpha.squeeze(0).contiguous();
                            const cudaStream_t distortion_stream = rendered_depth.stream();
                            const float progress = std::clamp(
                                static_cast<float>(iter) /
                                    static_cast<float>(std::max(1, step_params.resolved_total_iterations())),
                                0.0f, 1.0f);
                            const float dist_span = std::max(0.08f, 0.20f - step_params.normal_start_fraction);
                            const float ramp_dist = std::clamp(
                                (progress - step_params.normal_start_fraction) / dist_span, 0.0f, 1.0f);
                            const float dist_weight_now = 6.0f * step_params.depth_distortion_weight * ramp_dist;
                            const float mm_weight_now = 1.5f * step_params.depth_distortion_weight * ramp_dist;
                            const float* const dist_pixel_weight = normal_weight_ptr_on_stream(distortion_stream);
                            const int dist_w = static_cast<int>(rendered_depth.shape()[1]);
                            const int dist_h = static_cast<int>(rendered_depth.shape()[0]);

                            lfs::core::Tensor median_depth_tensor;
                            const float* median_depth_ptr = nullptr;
                            if (output.median_depth.is_valid() && output.median_depth.numel() > 0) {
                                median_depth_tensor = output.median_depth;
                                if (median_depth_tensor.ndim() == 3 && median_depth_tensor.shape()[0] == 1) {
                                    median_depth_tensor = median_depth_tensor.squeeze(0);
                                }
                                if (!median_depth_tensor.is_contiguous()) {
                                    median_depth_tensor = median_depth_tensor.contiguous();
                                }
                                median_depth_tensor.sync_to_stream(distortion_stream);
                                median_depth_ptr = median_depth_tensor.ptr<float>();
                            }

                            if (ramp_dist > 0.0f) {
                                float* dist_s1_grad_ptr = nullptr;
                                if (value_only_geom) {
                                    if (!depth_loss_grad_alpha_.is_valid() ||
                                        depth_loss_grad_alpha_.shape() != rendered_depth.shape()) {
                                        depth_loss_grad_alpha_ = lfs::core::Tensor::empty(
                                            rendered_depth.shape(), lfs::core::Device::CUDA);
                                    } else if (depth_grad_buffers_active) {
                                        depth_loss_grad_alpha_.sync_to_stream(distortion_stream);
                                    }
                                    depth_loss_grad_alpha_.set_stream(distortion_stream);
                                    depth_loss_grad_alpha_.zero_();
                                    if (!depth_distortion_s1_grad_.is_valid() ||
                                        depth_distortion_s1_grad_.shape() != rendered_depth.shape()) {
                                        depth_distortion_s1_grad_ = lfs::core::Tensor::empty(
                                            rendered_depth.shape(), lfs::core::Device::CUDA);
                                    }
                                    depth_distortion_s1_grad_.set_stream(distortion_stream);
                                    depth_distortion_s1_grad_.zero_();
                                    lfs::core::pin_operands({&depth_distortion_s1_grad_, &depth_loss_grad_alpha_});
                                    dist_s1_grad_ptr = depth_distortion_s1_grad_.ptr<float>();
                                    distortion_grad_buffers_active = true;
                                } else {
                                    ensure_depth_grad_buffers(rendered_depth, distortion_stream, !depth_grad_buffers_active);
                                    dist_s1_grad_ptr = depth_loss_grad_.ptr<float>();
                                }
                                if (!depth_distortion_grad_.is_valid() ||
                                    depth_distortion_grad_.shape() != rendered_depth.shape()) {
                                    depth_distortion_grad_ = lfs::core::Tensor::empty(rendered_depth.shape(), lfs::core::Device::CUDA);
                                }
                                depth_distortion_grad_.set_stream(distortion_stream);

                                float* median_grad_ptr = nullptr;
                                if (median_depth_tensor.is_valid()) {
                                    if (!median_depth_grad_.is_valid() ||
                                        median_depth_grad_.shape() != rendered_depth.shape()) {
                                        median_depth_grad_ = lfs::core::Tensor::empty(
                                            rendered_depth.shape(), lfs::core::Device::CUDA);
                                    }
                                    if (!median_grad_active) {
                                        median_depth_grad_.set_stream(distortion_stream);
                                        median_depth_grad_.zero_();
                                        median_grad_active = true;
                                        tile_grad_median_depth = median_depth_grad_;
                                    } else {
                                        median_depth_grad_.sync_to_stream(distortion_stream);
                                    }
                                    lfs::core::pin_operands({&median_depth_tensor, &median_depth_grad_});
                                    median_grad_ptr = median_depth_grad_.ptr<float>();
                                }

                                const float* dist_target_ptr = nullptr;
                                float dist_anchor_scale = 0.0f;
                                float dist_anchor_shift = 0.0f;
                                if (active_depth_anchor && active_depth_anchor->metric_exact &&
                                    adapted_target_depth.is_valid() && adapted_target_depth.numel() > 0) {
                                    adapted_target_depth.sync_to_stream(distortion_stream);
                                    lfs::core::pin_operands({&adapted_target_depth});
                                    dist_target_ptr = adapted_target_depth.ptr<float>();
                                    dist_anchor_scale = active_depth_anchor->scale;
                                    dist_anchor_shift = active_depth_anchor->shift;
                                }

                                const float* dist_behind_limit_ptr = nullptr;
                                if (tile_behind_surface_limit.is_valid() &&
                                    tile_behind_surface_limit.shape() == rendered_depth.shape()) {
                                    tile_behind_surface_limit.sync_to_stream(distortion_stream);
                                    lfs::core::pin_operands({&tile_behind_surface_limit});
                                    dist_behind_limit_ptr = tile_behind_surface_limit.ptr<float>();
                                }

                                lfs::core::pin_operands({&rendered_depth, &rendered_depth_sq, &rendered_alpha});
                                lfs::training::kernels::launch_depth_distortion_loss(
                                    rendered_depth.ptr<float>(),
                                    rendered_depth_sq.ptr<float>(),
                                    rendered_alpha.ptr<float>(),
                                    dist_s1_grad_ptr,
                                    depth_distortion_grad_.ptr<float>(),
                                    depth_loss_grad_alpha_.ptr<float>(),
                                    dist_w,
                                    dist_h,
                                    dist_weight_now,
                                    distortion_stream,
                                    dist_pixel_weight,
                                    median_depth_ptr,
                                    median_grad_ptr,
                                    mm_weight_now,
                                    dist_target_ptr,
                                    dist_anchor_scale,
                                    dist_anchor_shift,
                                    dist_behind_limit_ptr);
                                tile_grad_depth_sq = depth_distortion_grad_;
                            }
                        }

                        merge_depth_grad_buffers();

                        // 2) Extract error map from workspace's ssim_map
                        if (use_pixel_error_densification) {
                            LFS_VRAM_SCOPE("train.densification_error_map");
                            LOG_VRAM_DIFF("train.densification_error_map");
                            // The blur-tolerant SSIM always fills the decoupled workspaces; its error map is
                            // squared, so well-fit pixels add little and strong structure errors lead, and keeps
                            // its scale across views (no per-view normalization below).
                            const bool blur_tolerant = blur_sigma_ > 0.0f;
                            if (use_ssim_error && step_params.lambda_dssim > 0.0f) {
                                lfs::core::Tensor ssim_map;
                                lfs::core::Tensor cs_map;
                                if (used_masked_fused && (raw_loss_input.is_valid() || blur_tolerant)) {
                                    ssim_map = photometric_loss_.arena().masked_decoupled().ssim_map;
                                    cs_map = photometric_loss_.arena().masked_decoupled().cs_map;
                                } else if (used_masked_fused) {
                                    ssim_map = photometric_loss_.arena().masked_fused().ssim_map;
                                    cs_map = photometric_loss_.arena().masked_fused().cs_map;
                                } else if (raw_loss_input.is_valid() || blur_tolerant) {
                                    ssim_map = photometric_loss_.arena().decoupled().ssim_map;
                                    cs_map = photometric_loss_.arena().decoupled().cs_map;
                                } else if (step_params.lambda_dssim < 1.0f) {
                                    ssim_map = photometric_loss_.fused_workspace().ssim_map;
                                    cs_map = photometric_loss_.fused_workspace().cs_map;
                                } else {
                                    ssim_map = photometric_loss_.ssim_workspace().ssim_map;
                                    cs_map = photometric_loss_.ssim_workspace().cs_map;
                                }
                                const bool use_cs =
                                    step_params.densify_error_map ==
                                        lfs::core::param::DensifyErrorMap::SsimCs &&
                                    cs_map.is_valid();
                                const lfs::core::Tensor& densify_src = use_cs ? cs_map : ssim_map;
                                if (densify_src.shape()[0] == 1 && densify_src.shape()[1] == 1 &&
                                    densify_src.is_contiguous()) {
                                    const size_t H = densify_src.shape()[2];
                                    const size_t W = densify_src.shape()[3];
                                    tile_error_map = densify_src.reshape({static_cast<int>(H), static_cast<int>(W)});
                                    lfs::training::kernels::launch_ssim_to_error_map(densify_src, tile_error_map,
                                                                                     blur_tolerant);
                                } else {
                                    const size_t H = densify_src.shape()[2];
                                    const size_t W = densify_src.shape()[3];
                                    if (!densification_error_map_.is_valid() ||
                                        densification_error_map_.shape()[0] != H ||
                                        densification_error_map_.shape()[1] != W) {
                                        densification_error_map_ = core::Tensor::empty(
                                            {static_cast<size_t>(H), static_cast<size_t>(W)},
                                            core::Device::CUDA);
                                    }
                                    lfs::training::kernels::launch_ssim_to_error_map(
                                        densify_src, densification_error_map_, blur_tolerant);
                                    tile_error_map = densification_error_map_;
                                }
                            } else if (use_ssim_error) {
                                // lambda_dssim == 0 but error-priority densification still needs SSIM error
                                lfs::core::Tensor pred_chw = corrected_image;
                                lfs::core::Tensor gt_chw = gt_tile;
                                if (pred_chw.ndim() == 3 && pred_chw.shape()[2] == 3 &&
                                    gt_chw.ndim() == 3 && gt_chw.shape()[2] == 3) {
                                    pred_chw = pred_chw.permute({2, 0, 1}).contiguous();
                                    gt_chw = gt_chw.permute({2, 0, 1}).contiguous();
                                }
                                const bool use_cs = step_params.densify_error_map ==
                                                    lfs::core::param::DensifyErrorMap::SsimCs;
                                lfs::training::kernels::ssim_error_map_forward(
                                    pred_chw, gt_chw, densification_ssim_workspace_,
                                    densification_error_map_, use_cs);
                                tile_error_map = densification_error_map_;
                            } else {
                                const auto gt_for_error = gt_tile.dtype() == lfs::core::DataType::UInt8
                                                              ? gt_tile.to(lfs::core::DataType::Float32) / 255.0f
                                                              : gt_tile;
                                const lfs::core::Tensor abs_diff = (corrected_image - gt_for_error).abs();
                                if (abs_diff.ndim() == 3 && abs_diff.shape()[0] == 3) {
                                    tile_error_map = abs_diff.mean({0}, false);
                                } else if (abs_diff.ndim() == 3 && abs_diff.shape()[2] == 3) {
                                    tile_error_map = abs_diff.mean({2}, false);
                                } else {
                                    tile_error_map = abs_diff;
                                }
                                tile_error_map = tile_error_map.contiguous();
                            }

                            if (use_mask &&
                                step_params.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore) {
                                // The pipelined loader returns normalized Float32 masks;
                                // Camera masks retain their raw UInt8 band levels.
                                const bool mask_is_byte =
                                    mask_tile.dtype() == lfs::core::DataType::UInt8 ||
                                    mask_tile.dtype() == lfs::core::DataType::Bool;
                                const float keep_min =
                                    mask_is_byte
                                        ? static_cast<float>(lfs::training::kernels::kMaskKeepByteMin)
                                        : lfs::training::kernels::kMaskKeepMin;
                                const auto mask_for_error =
                                    mask_tile.gt(keep_min).to(lfs::core::DataType::Float32);
                                tile_error_map.mul_(mask_for_error);

                                if (step_params.bg_mode == lfs::core::param::BackgroundMode::Skybox &&
                                    step_params.mask_opacity_penalty_weight > 0.0f &&
                                    output.alpha.is_valid()) {
                                    lfs::core::Tensor alpha_2d =
                                        (output.alpha.ndim() == 3 && output.alpha.shape()[0] == 1)
                                            ? output.alpha.squeeze(0)
                                            : output.alpha;
                                    lfs::core::Tensor mask_2d =
                                        (mask_tile.ndim() == 3 && mask_tile.shape()[0] == 1)
                                            ? mask_tile.squeeze(0)
                                            : mask_tile;
                                    if (!tile_error_map.is_contiguous())
                                        tile_error_map = tile_error_map.contiguous();
                                    if (alpha_2d.ndim() == 2 && mask_2d.ndim() == 2 &&
                                        alpha_2d.shape() == tile_error_map.shape() &&
                                        mask_2d.shape() == tile_error_map.shape()) {
                                        const cudaStream_t err_stream = tile_error_map.stream();
                                        alpha_2d = alpha_2d.is_contiguous() ? alpha_2d : alpha_2d.contiguous();
                                        mask_2d = mask_2d.is_contiguous() ? mask_2d : mask_2d.contiguous();
                                        alpha_2d.sync_to_stream(err_stream);
                                        mask_2d.sync_to_stream(err_stream);
                                        const uint8_t* solid_override_ptr = nullptr;
                                        if (!mask_solid_band_authored_ && legacy_solid_mask_.is_valid() &&
                                            legacy_solid_mask_.shape() == tile_error_map.shape()) {
                                            legacy_solid_mask_.sync_to_stream(err_stream);
                                            solid_override_ptr = legacy_solid_mask_.ptr<uint8_t>();
                                        }
                                        constexpr float kSolidAlphaErrorBoost = 0.5f;
                                        if (mask_2d.dtype() == lfs::core::DataType::Float32) {
                                            lfs::training::kernels::launch_add_solid_alpha_error_f32(
                                                alpha_2d.ptr<float>(), mask_2d.ptr<float>(), solid_override_ptr,
                                                tile_error_map.ptr<float>(),
                                                static_cast<int>(tile_error_map.shape()[0]),
                                                static_cast<int>(tile_error_map.shape()[1]),
                                                kSolidAlphaErrorBoost, err_stream);
                                        } else {
                                            lfs::training::kernels::launch_add_solid_alpha_error_u8(
                                                alpha_2d.ptr<float>(), mask_2d.ptr<uint8_t>(), solid_override_ptr,
                                                tile_error_map.ptr<float>(),
                                                static_cast<int>(tile_error_map.shape()[0]),
                                                static_cast<int>(tile_error_map.shape()[1]),
                                                kSolidAlphaErrorBoost, err_stream);
                                        }
                                    }
                                }
                            }

                            if (use_mask &&
                                (step_params.mask_mode == lfs::core::param::MaskMode::Segment ||
                                 step_params.mask_mode == lfs::core::param::MaskMode::Ignore)) {
                                const auto mask_for_error =
                                    (mask_tile.dtype() == lfs::core::DataType::UInt8 ||
                                     mask_tile.dtype() == lfs::core::DataType::Bool)
                                        ? mask_tile.to(lfs::core::DataType::Float32)
                                        : mask_tile;
                                tile_error_map.mul_(mask_for_error);
                            }
                        }

                        // Growth credit follows the ROI pixel weights, so splats grow where the crop
                        // box is seen, including the background behind it, not where pixels are ignored.
                        if (tile_error_map.is_valid() && roi_weight.is_valid() &&
                            tile_error_map.numel() == roi_weight.numel()) {
                            tile_error_map.mul_(roi_weight.reshape(tile_error_map.shape()));
                        }

                        if (tile_error_map.is_valid() && params_.optimization.densify_structure_weight > 0.0f) {
                            const auto structure_map = fit ? corrected_structure : get_thin_structure_map(cam->uid(), stable_gt, params_.optimization.densify_structure_weight, use_mask && params_.optimization.mask_mode != lfs::core::param::MaskMode::AlphaConsistent ? mask_tile : lfs::core::Tensor{});
                            kernels::structure_densification_weight(tile_error_map, structure_map,
                                                                    params_.optimization.densify_structure_weight);
                        }

                        if (tile_error_map.is_valid() && core::param::is_mrnf_strategy(step_params.strategy) &&
                            !(blur_sigma_ > 0.0f)) {
                            LFS_VRAM_SCOPE("train.densification_error_map");
                            LOG_VRAM_DIFF("train.densification_error_map.normalize");
                            const auto map_mean = tile_error_map.mean();
                            lfs::core::pin_operands({&tile_error_map, &map_mean});
                            lfs::training::kernels::launch_normalize_by_device_scalar(
                                tile_error_map.ptr<float>(), tile_error_map.numel(),
                                map_mean.ptr<float>(), 1e-6f);
                        }

                        if (tile_error_map.is_valid() && has_blur_weight) {
                            tile_error_map.mul_(std::clamp(*diffuse_sidecar, 0.0f, 1.0f));
                        }

                        if (live_vram_profiler_enabled()) {
                            if (gsplat_ctx) {
                                record_gsplat_vram_breakdown(*gsplat_ctx, output, gt_tile, bg_tile, tile_error_map);
                            }
                            record_vram_tensor("train.losses", "tile_loss", tile_loss);
                            record_vram_tensor("train.losses", "tile_grad_corrected", tile_grad);
                            record_vram_tensor("train.losses", "tile_grad_alpha", tile_grad_alpha);
                            record_vram_tensor("train.losses", "densification_error_map.live", tile_error_map);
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
                            record_vram_current("train.losses", "densification_ssim.workspace",
                                                ssim_map_workspace_bytes(densification_ssim_workspace_));
                            record_vram_tensor("train.losses", "densification_error_map.buffer", densification_error_map_);
                            record_vram_tensor("train.losses", "edge_map_buffer", edge_map_buffer_);
                        }

                        loss_tensor_gpu = loss_tensor_gpu + tile_loss;
                        tiles_processed++;
                        nvtxRangePop();

                        // Where the sample falls outside the photograph the target is the render itself: no
                        // gradient there, neither for the appearance models nor for the splats.
                        if (fit)
                            fit->clear_outside(tile_grad);

                        // The appearance backward only needs its inputs; dropping the corrected image and each
                        // consumed input keeps one fewer full-resolution image live per stage.
                        corrected_image = {};
                        lfs::core::Tensor raster_grad = tile_grad;
                        lfs::core::Tensor grad_scene_total;
                        const bool had_raw_terms = tile_raw_gradient.has_value() || tile_raw_residual.has_value();
                        if (exposure_correction) {
                            if (ppisp_on) {
                                nvtxRangePush("ppisp_backward");
                                LFS_VRAM_SCOPE("train.ppisp.backward");
                                LOG_VRAM_DIFF("train.ppisp.backward");
                                ppisp_->backward_in_place(
                                    scene_lit, raster_grad, cam->camera_id(), cam->uid(), true);
                                if (ppisp_frozen) {
                                    ppisp_->zero_grad();
                                }
                                nvtxRangePop();
                            } else if (any_spatial_grid || glare_active) {
                                const auto in_range_end = (scene_lit > 0.0f)
                                                              .logical_and(scene_lit < 1.0f)
                                                              .to(lfs::core::DataType::Float32);
                                raster_grad.mul_(in_range_end);
                            }
                            if (glare_active) {
                                nvtxRangePush("camera_veiling_glare_backward");
                                LFS_VRAM_SCOPE("train.camera_veiling_glare.backward");
                                camera_veiling_glare_->backward(raster_grad, cam_light_slot);
                                nvtxRangePop();
                            }
                            if (bg_separate) {
                                grad_scene_total = raster_grad.clone();
                            }
                            if (grid_active_this_iter) {
                                nvtxRangePush("bilateral_grid_backward");
                                LFS_VRAM_SCOPE("train.bilateral_grid.backward");
                                LOG_VRAM_DIFF("train.bilateral_grid.backward");
                                bilateral_grid_->backward_in_place(grid_input_saved, raster_grad, cam->uid(), depth_guide);
                                nvtxRangePop();
                            }
                            if (cam_light_active) {
                                nvtxRangePush("camera_light_grid_backward");
                                LFS_VRAM_SCOPE("train.camera_light_grid.backward");
                                camera_light_grid_->backward_in_place(
                                    fg_base, raster_grad, cam_light_slot, global_depth_guide);
                                nvtxRangePop();
                            }
                            if ((any_spatial_grid || glare_active) && had_raw_terms) {
                                auto raw_grad = lfs::core::Tensor::zeros_like(output.image);
                                if (tile_raw_gradient) {
                                    lfs::training::kernels::accumulate_decoupled_raw_gradient(*tile_raw_gradient, raw_grad);
                                    tile_raw_gradient.reset();
                                }
                                if (tile_raw_residual) {
                                    const auto residual_loss = kernels::gradient_residual_loss_gradient(
                                        tile_raw_residual->raw, tile_raw_residual->target,
                                        tile_raw_residual->pixel_weight, raw_grad,
                                        tile_raw_residual->weight,
                                        gradient_residual_workspace_);
                                    loss_tensor_gpu = loss_tensor_gpu + residual_loss;
                                    accum_term(loss_breakdown.grad_res, residual_loss);
                                    if (reported_image_loss.is_valid())
                                        reported_image_loss = reported_image_loss + residual_loss;
                                    tile_raw_residual.reset();
                                }
                                if (raw_loss_input.is_valid()) {
                                    const auto in_range = (raw_loss_input < 1.0f)
                                                              .to(lfs::core::DataType::Float32);
                                    raw_grad.mul_(in_range);
                                    raw_loss_input = {};
                                }
                                if (ppisp_on) {
                                    ppisp_->backward_rgb_only_in_place(
                                        scene_lit, raw_grad, cam->camera_id(), cam->uid(), false);
                                }
                                if (bg_separate) {
                                    grad_scene_total.add_(raw_grad);
                                }
                                if (grid_active_this_iter) {
                                    bilateral_grid_->backward_rgb_only_in_place(
                                        grid_input_saved, raw_grad, cam->uid(), depth_guide);
                                }
                                if (cam_light_active) {
                                    camera_light_grid_->backward_rgb_only_in_place(
                                        fg_base, raw_grad, cam_light_slot, global_depth_guide);
                                }
                                raster_grad.add_(raw_grad);
                            }
                            if (bg_separate) {
                                const cudaStream_t grad_stream = raster_grad.stream();
                                const int rad_h = static_cast<int>(output.image.shape()[1]);
                                const int rad_w = static_cast<int>(output.image.shape()[2]);
                                if (!tile_grad_alpha.is_valid() || tile_grad_alpha.numel() == 0) {
                                    tile_grad_alpha = lfs::core::Tensor::zeros(
                                        {static_cast<size_t>(rad_h), static_cast<size_t>(rad_w)},
                                        lfs::core::Device::CUDA, lfs::core::DataType::Float32);
                                } else {
                                    if (tile_grad_alpha.ndim() == 3 && tile_grad_alpha.shape()[0] == 1) {
                                        tile_grad_alpha = tile_grad_alpha.squeeze(0);
                                    }
                                    if (!tile_grad_alpha.is_contiguous()) {
                                        tile_grad_alpha = tile_grad_alpha.contiguous();
                                    }
                                }
                                tile_grad_alpha.sync_to_stream(grad_stream);
                                bg_tile_contig.sync_to_stream(grad_stream);
                                grad_scene_total.sync_to_stream(grad_stream);
                                kernels::launch_accumulate_bg_alpha_grad_correction(
                                    raster_grad.ptr<float>(),
                                    grad_scene_total.ptr<float>(),
                                    bg_tile_contig.ptr<float>(),
                                    tile_grad_alpha.ptr<float>(),
                                    rad_h, rad_w, grad_stream);
                            }
                            scene_lit = {};
                            fg_base = {};
                            grid_input_saved = {};
                            cam_light_unclamped = {};
                            ppisp_unclamped = {};
                            bg_tile_contig = {};
                            alpha_2d_contig = {};
                            raw_loss_input = {};
                        } else {
                            if (ppisp_on) {
                                nvtxRangePush("ppisp_backward");
                                LFS_VRAM_SCOPE("train.ppisp.backward");
                                LOG_VRAM_DIFF("train.ppisp.backward");
                                ppisp_->backward_in_place(ppisp_input, raster_grad, cam->camera_id(), cam->uid());
                                ppisp_input = {};
                                if (ppisp_frozen) {
                                    ppisp_->zero_grad();
                                }
                                nvtxRangePop();
                            }

                            if (grid_on) {
                                nvtxRangePush("bilateral_grid_backward");
                                LFS_VRAM_SCOPE("train.bilateral_grid.backward");
                                LOG_VRAM_DIFF("train.bilateral_grid.backward");
                                bilateral_grid_->backward_in_place(output.image, raster_grad, cam->uid());
                                nvtxRangePop();
                            }
                        }

                        if (tile_raw_gradient) {
                            lfs::training::kernels::accumulate_decoupled_raw_gradient(*tile_raw_gradient, raster_grad);
                        }
                        if (tile_raw_residual) {
                            const auto residual_loss = kernels::gradient_residual_loss_gradient(
                                tile_raw_residual->raw, tile_raw_residual->target,
                                tile_raw_residual->pixel_weight, raster_grad,
                                tile_raw_residual->weight,
                                gradient_residual_workspace_);
                            loss_tensor_gpu = loss_tensor_gpu + residual_loss;
                            accum_term(loss_breakdown.grad_res, residual_loss);
                            if (reported_image_loss.is_valid())
                                reported_image_loss = reported_image_loss + residual_loss;
                        }
                        if (fit && had_raw_terms) {
                            fit->clear_outside(raster_grad);
                            if (grad_scene_total.is_valid())
                                fit->clear_outside(grad_scene_total);
                        }
                        release_loss_scratch();

                        // raster_grad is dL/d(render) and the render shows the sky through 1 - alpha.
                        // Accumulate here and commit skybox_->step() only after Gaussian optimizer commit succeeds.
                        if (skybox_learns && skybox_ && bg_image.is_valid() && output.alpha.is_valid()) {
                            nvtxRangePush("skybox_backward");
                            LFS_VRAM_SCOPE("train.skybox_background.backward");
                            LOG_VRAM_DIFF("train.skybox_background.backward");
                            if ((step_params.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore ||
                                 step_params.mask_mode == lfs::core::param::MaskMode::Segment) &&
                                use_mask && mask_tile.is_valid() && gt_tile.is_valid()) {
                                lfs::core::Tensor sky_target = gt_tile;
                                if (ppisp_on && ppisp_->is_known_frame(cam->uid()) &&
                                    ppisp_->is_known_camera(cam->camera_id())) {
                                    const cudaStream_t sky_stream = lfs::core::getCurrentCUDAStream();
                                    lfs::core::Tensor gt_f32 =
                                        gt_tile.dtype() == lfs::core::DataType::UInt8
                                            ? (gt_tile.to(lfs::core::DataType::Float32) * (1.0f / 255.0f))
                                            : (gt_tile.is_contiguous() ? gt_tile : gt_tile.contiguous());
                                    gt_f32.sync_to_stream(sky_stream);
                                    sky_target = ppisp_->invert(gt_f32, cam->camera_id(), cam->uid(), sky_stream);
                                    sky_target.set_stream(sky_stream);
                                }
                                const bool is_seg_ignore =
                                    step_params.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore;
                                const int erode_radius = (std::min(cam->image_width(), cam->image_height()) >= 64) ? 2 : 0;
                                skybox_->backward_segment_and_ignore(
                                    *cam, sky_target, mask_tile, 1.0f, erode_radius, is_seg_ignore);
                            } else {
                                skybox_->backward(*cam, bg_separate ? grad_scene_total : raster_grad, output.alpha,
                                                  skybox_mask ? &*skybox_mask : nullptr);
                            }
                            skybox_grad_accumulated = true;
                            nvtxRangePop();
                        }
                        grad_scene_total = {};

                        current_phase = StepPhase::Backward;
                        nvtxRangePush("rasterize_backward");
                        PerfBenchCollector::phase_mark(PerfBenchCollector::PhaseBoundary::BwdBegin, iter);
                        {
                            LFS_VRAM_SCOPE("train.rasterize_backward");
                            LOG_VRAM_DIFF("train.rasterize_backward");
                            if (gsplat_ctx) {
                                auto grad_alpha = tile_grad_alpha.is_valid()
                                                      ? tile_grad_alpha
                                                      : lfs::core::Tensor::zeros_like(output.alpha);
                                if (gut_view_compensation.is_valid() && tile_error_map.is_valid()) {
                                    gut_view_compensation.sync_to_stream(gsplat_ctx->stream);
                                    kernels::capture_gut_mip_compensation(
                                        gsplat_ctx->radii_ptr, gsplat_ctx->compensations_ptr,
                                        gut_view_compensation.ptr<float>(),
                                        gsplat_ctx->vis_gids_ptr ? gsplat_ctx->nnz : gut_view_compensation.numel(),
                                        gsplat_ctx->stream,
                                        gsplat_ctx->vis_gids_ptr);
                                    gut_view_compensation.set_stream(gsplat_ctx->stream);
                                }
                                if (gut_sky_nullspace_eligible.is_valid()) {
                                    auto& model_for_sky = strategy_->get_model();
                                    const size_t count =
                                        gsplat_ctx->vis_gids_ptr ? gsplat_ctx->nnz : gut_sky_nullspace_eligible.numel();
                                    kernels::GutSkyEligibilityInputs sky_elig{};
                                    sky_elig.width = output.width;
                                    sky_elig.height = output.height;
                                    sky_elig.depths = gsplat_ctx->depths_ptr;
                                    lfs::core::Tensor means_contig;
                                    if (model_for_sky.means().is_valid() &&
                                        model_for_sky.means().device() == lfs::core::Device::CUDA) {
                                        means_contig = model_for_sky.means().is_contiguous()
                                                           ? model_for_sky.means()
                                                           : model_for_sky.means().contiguous();
                                        means_contig.sync_to_stream(gsplat_ctx->stream);
                                        sky_elig.means = means_contig.ptr<float>();
                                    }
                                    if (cropbox_ && !cropbox_->inverse) {
                                        sky_elig.has_cropbox = true;
                                        const glm::mat4& m = cropbox_->model_to_cropbox;
                                        for (int r = 0; r < 3; ++r) {
                                            sky_elig.model_to_cropbox_rows[r * 4 + 0] = m[0][r];
                                            sky_elig.model_to_cropbox_rows[r * 4 + 1] = m[1][r];
                                            sky_elig.model_to_cropbox_rows[r * 4 + 2] = m[2][r];
                                            sky_elig.model_to_cropbox_rows[r * 4 + 3] = m[3][r];
                                        }
                                        sky_elig.crop_min[0] = cropbox_->min.x;
                                        sky_elig.crop_min[1] = cropbox_->min.y;
                                        sky_elig.crop_min[2] = cropbox_->min.z;
                                        sky_elig.crop_max[0] = cropbox_->max.x;
                                        sky_elig.crop_max[1] = cropbox_->max.y;
                                        sky_elig.crop_max[2] = cropbox_->max.z;
                                    }
                                    lfs::core::Tensor mask_contig;
                                    const bool seg_mask_mode =
                                        step_params.mask_mode == lfs::core::param::MaskMode::Segment ||
                                        step_params.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore;
                                    if (seg_mask_mode && use_mask && mask_tile.is_valid() && mask_tile.numel() > 0 &&
                                        mask_tile.device() == lfs::core::Device::CUDA) {
                                        lfs::core::Tensor m2d =
                                            (mask_tile.ndim() == 3 && mask_tile.shape()[0] == 1)
                                                ? mask_tile.squeeze(0)
                                                : mask_tile;
                                        if (m2d.ndim() == 2 &&
                                            static_cast<int>(m2d.shape()[0]) == output.height &&
                                            static_cast<int>(m2d.shape()[1]) == output.width) {
                                            mask_contig = m2d.is_contiguous() ? m2d : m2d.contiguous();
                                            mask_contig.sync_to_stream(gsplat_ctx->stream);
                                            sky_elig.mask_segment_and_ignore =
                                                step_params.mask_mode == lfs::core::param::MaskMode::SegmentAndIgnore;
                                            sky_elig.mask_solid_band_authored = mask_solid_band_authored_;
                                            if (mask_contig.dtype() == lfs::core::DataType::Float32) {
                                                sky_elig.mask_f32 = mask_contig.ptr<float>();
                                            } else if (mask_contig.dtype() == lfs::core::DataType::UInt8 ||
                                                       mask_contig.dtype() == lfs::core::DataType::Bool) {
                                                sky_elig.mask_u8 = mask_contig.ptr<uint8_t>();
                                            }
                                        }
                                    }
                                    lfs::core::Tensor depth_contig;
                                    if (sky_elig.mask_f32 == nullptr && sky_elig.mask_u8 == nullptr &&
                                        pipelined_depth_.is_valid() && pipelined_depth_.numel() > 0 &&
                                        pipelined_depth_.device() == lfs::core::Device::CUDA &&
                                        pipelined_depth_.dtype() == lfs::core::DataType::Float32) {
                                        if (const auto anchor_it = depth_anchors_.find(cam->uid());
                                            anchor_it != depth_anchors_.end() && anchor_it->second.valid &&
                                            anchor_it->second.metric_exact) {
                                            lfs::core::Tensor d2d =
                                                (pipelined_depth_.ndim() == 3 && pipelined_depth_.shape()[0] == 1)
                                                    ? pipelined_depth_.squeeze(0)
                                                    : pipelined_depth_;
                                            if (d2d.ndim() == 2 && d2d.shape()[0] > 0 && d2d.shape()[1] > 0) {
                                                depth_contig = d2d.is_contiguous() ? d2d : d2d.contiguous();
                                                depth_contig.sync_to_stream(gsplat_ctx->stream);
                                                sky_elig.depth_prior = depth_contig.ptr<float>();
                                                sky_elig.depth_height = static_cast<int>(depth_contig.shape()[0]);
                                                sky_elig.depth_width = static_cast<int>(depth_contig.shape()[1]);
                                                sky_elig.depth_metric_exact = true;
                                                sky_elig.depth_scale = anchor_it->second.scale;
                                                sky_elig.depth_shift = anchor_it->second.shift;
                                            }
                                        }
                                    }
                                    gut_sky_nullspace_eligible.sync_to_stream(gsplat_ctx->stream);
                                    kernels::capture_gut_sky_nullspace_eligibility(
                                        gsplat_ctx->radii_ptr, gsplat_ctx->means2d_ptr, sky_elig,
                                        gut_sky_nullspace_eligible.ptr<uint8_t>(), count,
                                        gsplat_ctx->stream, gsplat_ctx->vis_gids_ptr);
                                    gut_sky_nullspace_eligible.set_stream(gsplat_ctx->stream);
                                }
                                ctx.release_tile_context_guard();
                                if (fuse_gut_shN) {
                                    gaussian_optimizer.set_sh_rest_regularization(
                                        strategy_->get_model().get_active_sh_degree() > 0
                                            ? step_params.sh_rest_reg
                                            : 0.0f);
                                    gaussian_optimizer.set_gut_sh0_fusion(
                                        step_params.dc_reg == 0.0f || !is_loss_readback_iteration(iter),
                                        step_params.dc_reg,
                                        cached_dc_max_rgb_);
                                } else {
                                    gaussian_optimizer.set_gut_sh0_fusion(false, 0.0f, 1.0f);
                                }
                                gsplat_rasterize_backward(*gsplat_ctx, raster_grad, grad_alpha,
                                                          strategy_->get_model(), gaussian_optimizer,
                                                          use_pixel_error_densification ? tile_error_map : lfs::core::Tensor{},
                                                          edge_weight_scoring_active_ ? edge_weight_map : lfs::core::Tensor{},
                                                          edge_weight_scoring_active_ ? edge_score_scratch : lfs::core::Tensor{},
                                                          tile_grad_depth, tile_grad_normal,
                                                          normal_supervision_started && !gut_rendered_only
                                                              ? step_params.normal_flatten_weight
                                                              : 0.f,
                                                          GsplatColorVarianceLoss{
                                                              color_variance.loss,
                                                              color_variance.weight,
                                                              normal_terms_weight.is_valid() ? normal_terms_weight : color_variance.pixel_weight},
                                                          blend_peak_rows,
                                                          tile_grad_depth_sq,
                                                          fuse_gut_shN ? iter : -1,
                                                          tile_grad_median_depth,
                                                          tile_free_space_limit,
                                                          tile_free_space_weight,
                                                          tile_grad_depth_value_only,
                                                          value_only_geom,
                                                          tile_behind_surface_limit,
                                                          tile_behind_surface_weight,
                                                          behind_distrust_rows,
                                                          behind_step_front_rows,
                                                          behind_step_back_rows,
                                                          tile_prior_surface_depth,
                                                          behind_step_confirm_rows);
                                if (edge_weight_scoring_active_) {
                                    strategy_->on_edge_score_accumulated(iter);
                                }
                            }
                        }
                        nvtxRangePop();
        return {};
    }
} // namespace lfs::training
