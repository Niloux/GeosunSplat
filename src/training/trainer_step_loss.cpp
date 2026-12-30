/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "trainer_step_internal.hpp"
#include "rasterization/gsplat/Ops.h"
#include "training/kernels/camera_veiling_glare.cuh"

namespace geosun::splat::training {
    using namespace trainer_detail;
    void Trainer::add_gradient_residual(
        const core::Tensor& corrected, const core::Tensor& target,
        const core::Tensor& raw, const core::Tensor& pixel_weight,
        const core::param::OptimizationParameters& params, const int iteration,
        core::Tensor& loss, core::Tensor& grad_corrected, std::optional<RawGradientResidual>& raw_residual,
        const float frame_weight, core::Tensor* grad_residual_loss) {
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
        if (grad_residual_loss)
            *grad_residual_loss = term;
    }

    // The training image terms over the crop box region only, for the reported loss. The pixel
    // weights follow compute_photometric_loss_with_mask with the region in place of the ROI weights:
    // user masks, thin-structure emphasis, decoupled appearance SSIM and the gradient residual.
    core::Tensor Trainer::report_region_image_loss(
        const core::Tensor& corrected, const core::Tensor& raw, const core::Tensor& target,
        const core::Tensor& mask, const core::Tensor& region, const core::Tensor& structure_map,
        const core::param::OptimizationParameters& params, const int iteration,
        const core::Tensor& mask_regularization_loss,
        core::Tensor* out_pure_photo, core::Tensor* out_grad_res) {
        using core::param::MaskMode;
        const auto mode = params.mask_mode;
        const bool user_masks_photometric =
            mask.is_valid() && mask.numel() > 0 &&
            (mode == MaskMode::Ignore || mode == MaskMode::SegmentAndIgnore);
        core::Tensor base_weight;
        core::Tensor weight;
        float denominator = 0.0f;
        core::Tensor denominator_weight;
        const auto mask_2d = user_masks_photometric ? (mask.ndim() == 3 ? mask.squeeze(0) : mask) : core::Tensor{};
        const bool can_fuse_mask_struct =
            user_masks_photometric && mask_2d.device() == core::Device::CUDA && mask_2d.ndim() == 2 &&
            structure_map.is_valid() && structure_map.device() == core::Device::CUDA &&
            structure_map.ndim() == 2 && structure_map.shape() == mask_2d.shape() &&
            (structure_map.dtype() == core::DataType::UInt8 || structure_map.dtype() == core::DataType::Float32) &&
            (!region.is_valid() || region.device() == core::Device::CUDA);
        if (can_fuse_mask_struct) {
            base_weight = losses::fuse_photometric_mask_and_structure_weight(
                roi_report_mask_, mask_2d, region,
                structure_map, roi_report_structure_weight_,
                mode == MaskMode::SegmentAndIgnore, params.thin_structure_weight);
            weight = roi_report_structure_weight_;
            denominator_weight = base_weight;
        } else {
            base_weight = losses::fuse_photometric_mask_weight(
                roi_report_mask_, mask_2d,
                region, mode == MaskMode::SegmentAndIgnore);
            weight = base_weight;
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
        }
        const bool decoupled = raw.is_valid() && raw.numel() > 0 && params.lambda_dssim > 0.0f;
        kernels::masked_fused_l1_ssim_value(corrected, decoupled ? raw : core::Tensor{}, target, weight,
                                            params.lambda_dssim, roi_report_loss_, denominator,
                                            denominator_weight);
        const auto pure_photo = roi_report_loss_.loss;
        auto loss = pure_photo;
        core::Tensor grad_res;
        if (params.gradient_loss_weight > 0.0f && iteration >= kernels::GRADIENT_LOSS_START_STEP) {
            const auto& image = raw.is_valid() && raw.numel() > 0 ? raw : corrected;
            grad_res = kernels::gradient_residual_loss(image, target, base_weight, params.gradient_loss_weight,
                                                       roi_report_residual_);
            loss = loss + grad_res;
        }
        if (out_pure_photo)
            *out_pure_photo = pure_photo;
        if (out_grad_res)
            *out_grad_res = grad_res;
        // Mask penalties keep their training weights, like the other regularizers. They were
        // included in the image loss being replaced, but are not part of the forward-only RGB loss.
        return mask_regularization_loss.is_valid() ? loss + mask_regularization_loss : loss;
    }

    void Trainer::select_blur_tolerant_ssim(const core::param::OptimizationParameters& params,
                                            const core::Tensor& gt_image) {
        blur_sigma_ = 0.0f;
        if (!(params.lambda_dssim > 0.0f) || gt_image.ndim() < 2)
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
        const geosun::splat::core::Tensor& corrected,
        const geosun::splat::core::Tensor& gt_image,
        const geosun::splat::core::param::OptimizationParameters& opt_params,
        const geosun::splat::core::Tensor& raw_rendered, const int iteration, CalibrationCorrection* fit,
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
            const core::Tensor pure_photo_loss = result.loss;
            core::Tensor grad_residual_loss;
            std::optional<RawGradientResidual> raw_residual;
            if (fit)
                fit->accumulate(corrected, grad_corrected, {}, photometric_value_count(), photometric_valid_padding,
                                result.raw ? &*result.raw : nullptr, nullptr, loss_step_scratch_);
            add_gradient_residual(corrected, gt_image, raw_rendered, {}, opt_params, iteration, result.loss,
                                  grad_corrected, raw_residual, frame_weight, &grad_residual_loss);
            return PhotometricLossResult{
                .loss = result.loss,
                .pure_photo_loss = pure_photo_loss,
                .grad_residual_loss = grad_residual_loss,
                .grad_corrected = grad_corrected,
                .raw_gradient = result.raw,
                .raw_residual = raw_residual};
        }

        if (use_decoupled_appearance_loss) {
            auto& decoupled_ws = photometric_loss_.arena().decoupled();
            auto [loss_tensor, ctx] = geosun::splat::training::kernels::decoupled_fused_l1_ssim_forward(
                corrected, raw_rendered, gt_image, opt_params.lambda_dssim, decoupled_ws,
                /*apply_valid_padding=*/true);
            auto grads = geosun::splat::training::kernels::decoupled_fused_l1_ssim_backward(ctx, decoupled_ws);

            if (corrected.ndim() == 3) {
                grads.grad_corrected = grads.grad_corrected.squeeze(0);
            }

            std::optional<RawGradientResidual> raw_residual;
            std::optional<geosun::splat::training::kernels::DecoupledRawGradient> raw_gradient =
                geosun::splat::training::kernels::decoupled_raw_gradient(ctx);
            scale_photometric_outputs(loss_tensor, grads.grad_corrected, &raw_gradient, frame_weight);
            const core::Tensor pure_photo_loss = loss_tensor;
            core::Tensor grad_residual_loss;
            if (fit) {
                if (!raw_gradient->precomputed.is_valid() && loss_step_scratch_ && grads.grad_corrected.is_valid()) {
                    const size_t bytes = grads.grad_corrected.numel() * sizeof(float);
                    if (char* const memory = loss_step_scratch_(bytes)) {
                        auto precomputed = geosun::splat::core::Tensor::from_blob(
                            memory, grads.grad_corrected.shape(), geosun::splat::core::Device::CUDA,
                            geosun::splat::core::DataType::Float32, geosun::splat::core::getCurrentCUDAStream());
                        geosun::splat::training::kernels::compute_decoupled_raw_gradient(
                            *raw_gradient, precomputed);
                        raw_gradient->precomputed = std::move(precomputed);
                        raw_gradient->scale = 1.0f;
                    }
                }
                fit->accumulate(corrected, grads.grad_corrected, {}, photometric_value_count(),
                                photometric_valid_padding, &*raw_gradient, nullptr, loss_step_scratch_);
            }
            add_gradient_residual(corrected, gt_image, raw_rendered, {}, opt_params, iteration,
                                  loss_tensor, grads.grad_corrected, raw_residual, frame_weight, &grad_residual_loss);
            return PhotometricLossResult{
                .loss = loss_tensor,
                .pure_photo_loss = pure_photo_loss,
                .grad_residual_loss = grad_residual_loss,
                .grad_corrected = grads.grad_corrected,
                .raw_gradient = raw_gradient,
                .raw_residual = raw_residual};
        }

        geosun::splat::training::losses::PhotometricLoss::Params params{.lambda_dssim = opt_params.lambda_dssim};
        auto result = photometric_loss_.forward(corrected, gt_image, params);
        if (!result) {
            return std::unexpected(result.error());
        }
        auto [loss_tensor, ctx] = *result;
        scale_photometric_outputs(loss_tensor, ctx.grad_image, nullptr, frame_weight);
        const core::Tensor pure_photo_loss = loss_tensor;
        core::Tensor grad_residual_loss;
        std::optional<RawGradientResidual> raw_residual;
        if (fit)
            fit->accumulate(corrected, ctx.grad_image, {}, photometric_value_count(), photometric_valid_padding);
        add_gradient_residual(corrected, gt_image, raw_rendered, {}, opt_params, iteration,
                              loss_tensor, ctx.grad_image, raw_residual, frame_weight, &grad_residual_loss);
        return PhotometricLossResult{
            .loss = loss_tensor,
            .pure_photo_loss = pure_photo_loss,
            .grad_residual_loss = grad_residual_loss,
            .grad_corrected = ctx.grad_image,
            .raw_residual = raw_residual};
    }

    geosun::splat::Status Trainer::refresh_masks_from_dataset() {
        if (params_.optimization.mask_mode == geosun::splat::core::param::MaskMode::None) {
            return {};
        }

        std::vector<std::shared_ptr<geosun::splat::core::Camera>> cameras;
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

        const auto associated = geosun::splat::io::associate_dataset_masks(
            cameras,
            params_.dataset.data_path,
            {.fail_on_ambiguous_mask = true, .images_folder = params_.dataset.images},
            &mask_discovery_cache_);
        if (!associated) {
            return geosun::splat::Status::failure(associated.error());
        }
        if (associated->masks_bound > 0) {
            LOG_INFO("Discovered and bound {} mask file(s) from dataset folder",
                     associated->masks_bound);
        }
        return {};
    }

    std::expected<void, std::string> Trainer::validate_masks() {
        const auto& opt = params_.optimization;
        if (opt.mask_mode == geosun::splat::core::param::MaskMode::None) {
            return {};
        }
        if (auto refreshed = refresh_masks_from_dataset(); !refreshed) {
            return std::unexpected(std::string(refreshed.error().user_message()));
        }

        // Segment and ignore does not support mask invert
        if (opt.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore && opt.invert_masks) {
            LOG_WARN("invert_masks is ignored in SegmentAndIgnore mode (would scramble the mask bands)");
            params_.optimization.invert_masks = false;
        }

        const bool validate_eval = !opt.eval_all;
        for (const auto* dataset : {train_dataset_.get(), validate_eval ? val_dataset_.get() : nullptr}) {
            if (!dataset)
                continue;
            for (const auto& cam : dataset->get_cameras()) {
                if (!cam || cam->has_in_memory_mask() || !cam->has_mask())
                    continue;
                // Masks can be enabled after loading. Compare actual file sizes,
                // since camera metadata may describe a larger source image.
                const auto [img_w, img_h, img_c] = geosun::splat::core::get_image_info(cam->image_path());
                const auto [mask_w, mask_h, mask_c] = geosun::splat::core::get_image_info(cam->mask_path());
                if (img_w != mask_w || img_h != mask_h) {
                    return std::unexpected(std::format(
                        "Mask '{}' is {}x{} but image '{}' is {}x{}",
                        geosun::splat::core::path_to_utf8(cam->mask_path().filename()), mask_w, mask_h,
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

        const auto path_str = geosun::splat::core::path_to_utf8(params_.dataset.data_path);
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
        const geosun::splat::core::Tensor& corrected,
        const geosun::splat::core::Tensor& gt_image,
        const geosun::splat::core::Tensor& mask,
        const geosun::splat::core::Tensor& roi_weight,
        const geosun::splat::core::Tensor& alpha,
        const geosun::splat::core::param::OptimizationParameters& opt_params,
        const geosun::splat::core::Tensor& raw_rendered,
        const geosun::splat::core::Tensor& structure_map, const int iteration, CalibrationCorrection* fit,
        const std::optional<float> frame_weight_sidecar,
        const geosun::splat::core::Tensor* opacity_roi_weight) {

        using namespace geosun::splat::core;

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
            (mode == param::MaskMode::Ignore ||
             mode == param::MaskMode::SegmentAndIgnore);

        const bool normal_terms_on =
            (opt_params.use_normal_loss && opt_params.normal_loss_weight > 0.0f) ||
            (opt_params.use_depth_loss && opt_params.depth_loss_weight > 0.0f) ||
            opt_params.depth_distortion_weight > 0.0f ||
            opt_params.color_variance_weight > 0.0f;

        // Fused mask preprocess: when both user mask and structure map are active,
        // fuse mask band remap + ROI + thin-structure boost into a single kernel pass (saves 1 full-frame read/launch).
        Tensor base_photometric_weight;
        Tensor effective_base_weight;
        Tensor photometric_weight;
        float base_denominator = 0.0f;
        Tensor base_denominator_weight;
        bool structure_weight_fused = false;
        const bool fuse_mask_and_struct =
            user_masks_photometric &&
            mask_2d.device() == Device::CUDA && mask_2d.ndim() == 2 &&
            structure_map.is_valid() && structure_map.device() == Device::CUDA &&
            structure_map.ndim() == 2 && structure_map.shape() == mask_2d.shape() &&
            (structure_map.dtype() == DataType::UInt8 || structure_map.dtype() == DataType::Float32) &&
            (!roi_weight.is_valid() || roi_weight.device() == Device::CUDA);
        if (fuse_mask_and_struct) {
            base_photometric_weight = losses::fuse_photometric_mask_and_structure_weight(
                mask_preprocess_workspace_,
                mask_2d,
                roi_weight,
                structure_map,
                thin_structure_weight_buffer_,
                mode == param::MaskMode::SegmentAndIgnore,
                opt_params.thin_structure_weight);
            effective_base_weight = base_photometric_weight;
            photometric_weight = thin_structure_weight_buffer_;
            base_denominator_weight = base_photometric_weight;
            structure_weight_fused = true;
        } else {
            base_photometric_weight = losses::fuse_photometric_mask_weight(
                mask_preprocess_workspace_,
                user_masks_photometric ? mask_2d : Tensor{},
                roi_weight,
                mode == param::MaskMode::SegmentAndIgnore,
                user_masks_photometric && normal_terms_on);
            effective_base_weight = base_photometric_weight;
            photometric_weight = effective_base_weight;
        }

        if (structure_map.is_valid() && !structure_weight_fused) {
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

        Tensor loss, pure_photo_loss, grad_residual_loss, grad_corrected, grad_alpha, mask_regularization_loss;
        std::optional<geosun::splat::training::kernels::DecoupledRawGradient> raw_gradient;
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
                auto [loss_tensor, ctx] = geosun::splat::training::kernels::masked_decoupled_fused_l1_ssim_forward(
                    corrected, raw_rendered, gt_image, photometric_weight, opt_params.lambda_dssim,
                    masked_decoupled_ws, base_denominator, base_denominator_weight);
                mask_normalization = ctx.mask_sum_value;
                mask_normalization_device = ctx.mask_sum;
                auto grads = geosun::splat::training::kernels::masked_decoupled_fused_l1_ssim_backward(
                    ctx, masked_decoupled_ws);

                grad_corrected = grads.grad_corrected;
                raw_gradient = geosun::splat::training::kernels::decoupled_raw_gradient(ctx);
                loss = loss_tensor;

                if (grad_corrected.ndim() == 4 && corrected.ndim() == 3) {
                    grad_corrected = grad_corrected.squeeze(0);
                }
            } else {
                auto& masked_ws = photometric_loss_.arena().masked_fused();
                auto [loss_tensor, ctx] = geosun::splat::training::kernels::masked_fused_l1_ssim_forward(
                    corrected, gt_image, photometric_weight, opt_params.lambda_dssim, masked_ws, base_denominator,
                    base_denominator_weight);
                mask_normalization = ctx.mask_sum_value;
                mask_normalization_device = ctx.mask_sum;
                grad_corrected = geosun::splat::training::kernels::masked_fused_l1_ssim_backward(ctx, masked_ws);
                loss = loss_tensor;

                if (grad_corrected.ndim() == 4 && corrected.ndim() == 3) {
                    grad_corrected = grad_corrected.squeeze(0);
                }
            }

            scale_photometric_outputs(loss, grad_corrected, &raw_gradient, frame_weight);
            pure_photo_loss = loss;

            if (fit) {
                if (raw_gradient && !raw_gradient->precomputed.is_valid() && loss_step_scratch_ &&
                    grad_corrected.is_valid()) {
                    const size_t bytes = grad_corrected.numel() * sizeof(float);
                    if (char* const memory = loss_step_scratch_(bytes)) {
                        auto precomputed = geosun::splat::core::Tensor::from_blob(
                            memory, grad_corrected.shape(), geosun::splat::core::Device::CUDA,
                            geosun::splat::core::DataType::Float32, geosun::splat::core::getCurrentCUDAStream());
                        geosun::splat::training::kernels::compute_decoupled_raw_gradient(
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
                mode == param::MaskMode::SegmentAndIgnore &&
                alpha.is_valid()) {
                const Tensor alpha_2d = alpha.ndim() == 3 ? alpha.squeeze(0) : alpha;
                // Fused: band remap + (1-mask)^power + mean/grad (single kernel).
                const Tensor effective_opacity_roi =
                    opacity_roi_weight ? *opacity_roi_weight : roi_weight;
                const bool apply_solid_barrier =
                    opt_params.bg_mode == param::BackgroundMode::Skybox &&
                    opt_params.mask_opacity_penalty_weight > 0.0f;
                const float solid_scale =
                    apply_solid_barrier ? (0.10f * opt_params.mask_opacity_penalty_weight) : 0.0f;
                const auto penalty = losses::fuse_mask_opacity_penalty(
                    mask_preprocess_workspace_,
                    alpha_2d,
                    mask_2d,
                    effective_opacity_roi,
                    opt_params.mask_opacity_penalty_power,
                    opt_params.mask_opacity_penalty_weight,
                    true,
                    opt_params.bg_mode == param::BackgroundMode::Skybox,
                    solid_scale);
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
            return MaskLossResult{
                .loss = fallback->loss,
                .pure_photo_loss = fallback->pure_photo_loss,
                .grad_residual_loss = fallback->grad_residual_loss,
                .grad_corrected = fallback->grad_corrected,
                .raw_gradient = fallback->raw_gradient,
                .raw_residual = fallback->raw_residual,
                .grad_alpha = {}};
        }

        if (photometric_weight.is_valid())
            add_gradient_residual(corrected, gt_image, raw_rendered, effective_base_weight,
                                  opt_params, iteration, loss, grad_corrected, raw_residual, frame_weight,
                                  &grad_residual_loss);

        return MaskLossResult{
            .loss = loss,
            .pure_photo_loss = pure_photo_loss,
            .grad_residual_loss = grad_residual_loss,
            .grad_corrected = grad_corrected,
            .raw_gradient = raw_gradient,
            .raw_residual = raw_residual,
            .grad_alpha = grad_alpha,
            .normal_pixel_weight = user_masks_photometric && normal_terms_on ? base_photometric_weight : Tensor{},
            .mask_regularization_loss = mask_regularization_loss};
    }

    // Returns GPU tensor for loss - NO SYNC!
    std::expected<geosun::splat::core::Tensor, std::string> Trainer::compute_scale_reg_loss(
        geosun::splat::core::SplatData& splatData,
        AdamOptimizer& optimizer,
        const geosun::splat::core::param::OptimizationParameters& opt_params,
        const int iteration) {
        geosun::splat::training::losses::ScaleRegularization::Params params{.weight = opt_params.scale_reg_at(iteration)};
        const auto scaling = splatData.has_frozen_tail()
                                 ? splatData.scaling_raw().slice(0, 0, splatData.active_trainable_count())
                                 : splatData.scaling_raw();
        return geosun::splat::training::losses::ScaleRegularization::forward(scaling, optimizer.get_grad(ParamType::Scaling), params);
    }

    // Returns GPU tensor for loss - NO SYNC!
    std::expected<geosun::splat::core::Tensor, std::string> Trainer::compute_opacity_reg_loss(
        geosun::splat::core::SplatData& splatData,
        AdamOptimizer& optimizer,
        const geosun::splat::core::param::OptimizationParameters& opt_params) {
        geosun::splat::training::losses::OpacityRegularization::Params params{.weight = opt_params.opacity_reg};
        const auto opacity = splatData.has_frozen_tail()
                                 ? splatData.opacity_raw().slice(0, 0, splatData.active_trainable_count())
                                 : splatData.opacity_raw();
        return geosun::splat::training::losses::OpacityRegularization::forward(opacity, optimizer.get_grad(ParamType::Opacity), params);
    }

    void Trainer::check_empty_ignore_mask(const float host_value, const geosun::splat::core::Tensor& device_value) {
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
            const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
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

    void Trainer::submitLossReadback(const geosun::splat::core::Tensor& total_loss, int iter,
                                     const geosun::splat::core::Tensor& region_weight,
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
        // Single device gather + single contiguous D2H copy instead of 15 serialized 4B copies.
        if (!loss_gather_dev_.is_valid() || loss_gather_dev_.numel() < kLossSlotFloats) {
            loss_gather_dev_ = geosun::splat::core::Tensor::empty(
                {kLossSlotFloats}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        }
        loss_gather_dev_.set_stream(training_stream_);

        kernels::LossScalarGatherArgs gather{};
        gather.count = static_cast<int>(kLossSlotFloats);
        gather.defaults[kLossRegionWeight] = 1.0f;
        total_loss.sync_to_stream(training_stream_);
        gather.ptrs[kLossTotal] = total_loss.ptr<float>();
        if (region_weight.is_valid() && region_weight.numel() > 0 &&
            region_weight.device() == geosun::splat::core::Device::CUDA &&
            region_weight.dtype() == geosun::splat::core::DataType::Float32) {
            region_weight.sync_to_stream(training_stream_);
            gather.ptrs[kLossRegionWeight] = region_weight.ptr<float>();
        }
        const auto bind_scalar = [&](const size_t idx, const geosun::splat::core::Tensor& tensor) {
            if (!tensor.is_valid() || tensor.numel() == 0 ||
                tensor.device() != geosun::splat::core::Device::CUDA ||
                tensor.dtype() != geosun::splat::core::DataType::Float32) {
                return;
            }
            tensor.sync_to_stream(training_stream_);
            gather.ptrs[idx] = tensor.ptr<float>();
        };
        bind_scalar(kLossPhoto, breakdown.photo);
        bind_scalar(kLossMaskReg, breakdown.mask_reg);
        bind_scalar(kLossGradRes, breakdown.grad_res);
        bind_scalar(kLossDepth, breakdown.depth);
        bind_scalar(kLossNormal, breakdown.normal);
        bind_scalar(kLossColorVar, breakdown.color_var);
        bind_scalar(kLossScaleReg, breakdown.scale_reg);
        bind_scalar(kLossErankReg, breakdown.erank_reg);
        bind_scalar(kLossDcReg, breakdown.dc_reg);
        bind_scalar(kLossOpacityReg, breakdown.opacity_reg);
        bind_scalar(kLossTvReg, breakdown.tv_reg);
        bind_scalar(kLossPpispReg, breakdown.ppisp_reg);

        kernels::launch_gather_loss_scalars(gather, loss_gather_dev_.ptr<float>(), training_stream_);
        if (cudaMemcpyAsync(slot.pinned, loss_gather_dev_.ptr<float>(),
                            kLossSlotFloats * sizeof(float),
                            cudaMemcpyDeviceToHost, training_stream_) != cudaSuccess) {
            return;
        }
        if (cudaEventRecord(slot.done, training_stream_) == cudaSuccess) {
            slot.iter = iter;
            slot.active_splats = strategy_ ? static_cast<int64_t>(reported_gaussian_count(strategy_->get_model())) : 0;
            slot.in_flight = true;
            loss_slot_head_ = (loss_slot_head_ + 1) % LOSS_RING;
        }
    }

    void Trainer::flushLossDiagWindow(const int iter, const bool force) {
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
        const size_t total_slots = strategy_ ? strategy_->get_model().active_trainable_count() : 0;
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
            geosun::splat::core::native_fs::create_directories(params_.dataset.output_path, ec);
            const auto jsonl_path = params_.dataset.output_path / "train_diagnostics.jsonl";
            std::ofstream out;
            if (geosun::splat::core::open_file_for_write(jsonl_path, std::ios::app, out)) {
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
#endif

        loss_diag_window_.count = 0;
        loss_diag_window_.missed_cropbox = 0;
        loss_diag_window_.sums.fill(0.0);
        loss_diag_window_.last_logged_iter = iter;
        loss_diag_window_.window_start_iter = iter;
        loss_diag_window_.window_start = now;
    }

    std::expected<void, std::string> Trainer::harvestLossReadbacks(bool drain) {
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
            {
                auto finite_or_zero = [](float v) noexcept {
                    return std::isfinite(v) ? v : 0.0f;
                };
                const float other_reg =
                    finite_or_zero(slot.pinned[kLossScaleReg]) +
                    finite_or_zero(slot.pinned[kLossErankReg]) +
                    finite_or_zero(slot.pinned[kLossDcReg]) +
                    finite_or_zero(slot.pinned[kLossOpacityReg]) +
                    finite_or_zero(slot.pinned[kLossPpispReg]);
                const int64_t splat_cnt =
                    slot.active_splats > 0
                        ? slot.active_splats
                        : (strategy_ ? static_cast<int64_t>(reported_gaussian_count(strategy_->get_model())) : 0);
                LossTelemetrySample sample{
                    .iter = slot.iter,
                    .total = finite_or_zero(loss_value),
                    .photo = finite_or_zero(slot.pinned[kLossPhoto]),
                    .grad_res = finite_or_zero(slot.pinned[kLossGradRes]),
                    .depth = finite_or_zero(slot.pinned[kLossDepth]),
                    .mask_reg = finite_or_zero(slot.pinned[kLossMaskReg]),
                    .normal = finite_or_zero(slot.pinned[kLossNormal]),
                    .tv_reg = finite_or_zero(slot.pinned[kLossTvReg]),
                    .color_var = finite_or_zero(slot.pinned[kLossColorVar]),
                    .other_reg = other_reg,
                    .active_splats = splat_cnt,
                };
                std::lock_guard<std::mutex> lock(perf_mutex_);
                if (pending_loss_samples_.size() >= kMaxPendingLossSamples) {
                    pending_loss_samples_.pop_front();
                }
                pending_loss_samples_.push_back(sample);
            }
            if (progress_) {
                progress_->update(
                    slot.iter,
                    loss_value,
                    static_cast<int>(reported_gaussian_count(strategy_->get_model())),
                    get_progress_phase(slot.iter));
            }

            if (slot.iter == 1 || (slot.iter - loss_diag_window_.last_logged_iter) >= 500) {
                flushLossDiagWindow(slot.iter, false);
            }
        }
        if (drain) {
            flushLossDiagWindow(current_iteration_.load(), true);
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
        const bool closed_black_skybox = ctx.closed_black_skybox;

                if (!loss_accumulator_.is_valid()) {
                    loss_accumulator_ = core::Tensor::zeros({1}, core::Device::CUDA);
                } else {
                    loss_accumulator_.zero_();
                }
                LossBreakdownTensors loss_breakdown;
                const bool capture_breakdown = !appearance_settlement_active_ && is_loss_readback_iteration(iter);
                [[maybe_unused]] const auto accum_term = [capture_breakdown](geosun::splat::core::Tensor& dst, const geosun::splat::core::Tensor& src) {
                    if (capture_breakdown && src.is_valid() && src.numel() > 0)
                        dst = dst.is_valid() ? (dst + src) : src;
                };
                RenderOutput r_output;
                r_output.camera = cam;
                r_output.target_image = gt_image;
                r_output.stable_target_image = stable_gt;
                auto* fit = !appearance_settlement_active_ && calibration_correction_ &&
                                    step_params.calibration_correction &&
                                    iter >= step_params.calibration_correction_start_iteration()
                                ? calibration_correction_.get()
                                : nullptr;
                int tiles_processed = 0;

                const bool known_ppisp_camera = ppisp_ && ppisp_->is_known_camera(cam->camera_id());
                const int ppisp_cam_idx = known_ppisp_camera ? ppisp_->camera_index(cam->camera_id()) : -1;
                const bool use_pixel_error_densification = !appearance_settlement_active_ && step_params.use_error_map;
                const bool use_ssim_error = use_pixel_error_densification;
                select_blur_tolerant_ssim(step_params, gt_image);
                const bool update_gaussians_this_iter = !appearance_settlement_active_;
                auto* const learning_fit = fit;
                // The sky follows the photos under the same rule (closed-black and frozen skyboxes are invariant).
                const bool skybox_learns = update_gaussians_this_iter &&
                                           !skybox_frozen_ &&
                                           step_params.bg_mode == geosun::splat::core::param::BackgroundMode::Skybox &&
                                           !closed_black_skybox;
                const bool refining_this_step =
                    update_gaussians_this_iter && strategy_ && strategy_->is_refining(iter);
                const bool morton_due = update_gaussians_this_iter && morton_reorder_due(iter);

                const bool normal_supervision_started = normal_supervision_active(iter);
                const float normal_loss_weight_now =
                    (update_gaussians_this_iter && normal_supervision_started && normal_prior_usable_)
                        ? step_params.normal_loss_weight
                        : 0.0f;
                bool skybox_grad_accumulated = false;
                if (skybox_learns && skybox_)
                    skybox_->zero_grad();

                GsplatColorVarianceLoss color_variance;
                // With a crop box, the reported loss measures the image inside the box: on readback
                // iterations the whole-image terms are swapped for the same terms over the box.
                geosun::splat::core::Tensor reported_image_loss;
                geosun::splat::core::Tensor region_image_loss;
                const bool run_gut_gaussian_backward = update_gaussians_this_iter;
                const int total_iters = std::max(1, static_cast<int>(step_params.resolved_total_iterations()));
                const int vis_reg_start = std::max(1, total_iters / 20);
                const int vis_reg_end = std::max(vis_reg_start + 1, (total_iters * 3) / 20);
                const float vis_ramp = std::clamp(
                    static_cast<float>(iter - vis_reg_start) / static_cast<float>(vis_reg_end - vis_reg_start),
                    0.0f, 1.0f);
                const float gut_visible_opacity_weight =
                    run_gut_gaussian_backward &&
                            use_pixel_error_densification &&
                            iter < static_cast<int>(step_params.stop_refine)
                        ? step_params.gut_vis_opacity_entropy_reg * vis_ramp
                        : 0.0f;
                const bool has_segment_sky_mask =
                    step_params.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore &&
                    (cam->has_mask() || (step_params.use_alpha_as_mask && cam->has_alpha()));
                const float sky_null_ramp = vis_ramp;
                const float gut_sky_nullspace_weight =
                    run_gut_gaussian_backward &&
                            iter < static_cast<int>(step_params.stop_refine) &&
                            (skybox_learns || (skybox_frozen_ && !closed_black_skybox)) &&
                            skybox_ && step_params.sky_nullspace_reg > 0.0f &&
                            skybox_->values().is_valid()
                        ? step_params.sky_nullspace_reg * sky_null_ramp
                        : 0.0f;
                geosun::splat::core::Tensor gut_view_compensation;
                geosun::splat::core::Tensor gut_sky_nullspace_eligible;
                bool sky_eligible_fresh = false;
                if (gut_sky_nullspace_weight > 0.0f) {
                    const size_t n_splats = strategy_->get_model().active_trainable_count();
                    if (n_splats > 0) {
                        if (!gut_sky_nullspace_eligible_.is_valid() ||
                            gut_sky_nullspace_eligible_.numel() != n_splats ||
                            gut_sky_nullspace_eligible_.dtype() != geosun::splat::core::DataType::UInt8) {
                            gut_sky_nullspace_eligible_ = geosun::splat::core::Tensor::empty(
                                {n_splats}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::UInt8);
                            sky_eligible_fresh = true;
                        }
                        gut_sky_nullspace_eligible = gut_sky_nullspace_eligible_;
                    }
                }
                if (run_gut_gaussian_backward &&
                    step_params.color_variance_weight_at(iter) > 0.0f) {
                    if (!color_variance_loss_.is_valid())
                        color_variance_loss_ = geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);
                    color_variance_loss_.zero_();
                    color_variance = {color_variance_loss_, step_params.color_variance_weight_at(iter)};
                }
                const bool regularize_rendered_only = strategy_->regularize_rendered_only();
                const bool gut_rendered_only = run_gut_gaussian_backward && regularize_rendered_only;
                geosun::splat::core::Tensor blend_peak_rows;
                uint32_t sparse_reset_active_mask = 0u;
                std::array<const void*, 4> sparse_reset_ptrs{};
                if (run_gut_gaussian_backward) {
                    const size_t reset_model_size = strategy_->get_model().active_trainable_count();
                    blend_peak_rows = strategy_->blend_peak_scratch(iter);
                    if (sky_eligible_fresh) {
                        sparse_row_reset_.invalidate();
                    }

                    auto is_sparse_row_eligible = [reset_model_size](const geosun::splat::core::Tensor& t,
                                                                     const geosun::splat::core::DataType expected_dtype) {
                        return t.is_valid() &&
                               t.device() == geosun::splat::core::Device::CUDA &&
                               t.dtype() == expected_dtype &&
                               t.is_contiguous() &&
                               t.numel() == reset_model_size;
                    };
                    std::array<geosun::splat::core::Tensor*, 4> reset_bufs = {
                        &blend_peak_rows,
                        &gut_sky_nullspace_eligible,
                        nullptr,
                        nullptr,
                    };
                    constexpr std::array<geosun::splat::core::DataType, 4> reset_dtypes = {
                        geosun::splat::core::DataType::Float32,
                        geosun::splat::core::DataType::UInt8,
                        geosun::splat::core::DataType::Float32,
                        geosun::splat::core::DataType::Float32,
                    };
                    bool any_ineligible = false;
                    for (size_t bi = 0; bi < 4; ++bi) {
                        if (reset_bufs[bi] == nullptr || !reset_bufs[bi]->is_valid()) {
                            continue;
                        }
                        if (is_sparse_row_eligible(*reset_bufs[bi], reset_dtypes[bi])) {
                            sparse_reset_active_mask |= (1u << bi);
                            sparse_reset_ptrs[bi] = reset_bufs[bi]->data_ptr();
                        } else {
                            any_ineligible = true;
                            reset_bufs[bi]->zero_();
                        }
                    }

                    const auto reset_plan = sparse_row_reset_.plan(
                        reset_model_size, sparse_reset_active_mask, sparse_reset_ptrs);
                    const uint32_t prev_vis_count = sparse_row_reset_.prev_vis_count();
                    // Invalidate immediately so any abort before backward finishes forces full zero_() next step.
                    sparse_row_reset_.invalidate();
                    if (any_ineligible) {
                        for (size_t bi = 0; bi < 4; ++bi) {
                            if ((sparse_reset_active_mask & (1u << bi)) != 0u) {
                                reset_bufs[bi]->zero_();
                            }
                        }
                        sparse_reset_active_mask = 0u;
                        sparse_reset_ptrs = {};
                    } else if (reset_plan.use_sparse &&
                               (prev_vis_count == 0u ||
                                (prev_vis_gids_.is_valid() &&
                                 prev_vis_gids_.device() == geosun::splat::core::Device::CUDA &&
                                 prev_vis_gids_.dtype() == geosun::splat::core::DataType::Int32 &&
                                 prev_vis_gids_.numel() >= static_cast<size_t>(prev_vis_count)))) {
                        if (prev_vis_count > 0u) {
                            const cudaStream_t z_stream = geosun::splat::core::getCurrentCUDAStream();
                            prev_vis_gids_.sync_to_stream(z_stream);
                            float* f32_ptr0 = nullptr;
                            uint8_t* u8_ptr = nullptr;
                            if ((reset_plan.sparse_mask & 1u) != 0u) {
                                reset_bufs[0]->sync_to_stream(z_stream);
                                reset_bufs[0]->set_stream(z_stream);
                                f32_ptr0 = reset_bufs[0]->ptr<float>();
                            }
                            if ((reset_plan.sparse_mask & 2u) != 0u) {
                                reset_bufs[1]->sync_to_stream(z_stream);
                                reset_bufs[1]->set_stream(z_stream);
                                u8_ptr = reset_bufs[1]->ptr<uint8_t>();
                            }
                            kernels::launch_zero_rows_at_indices(
                                prev_vis_gids_.ptr<int32_t>(), prev_vis_count,
                                f32_ptr0, nullptr, nullptr, nullptr,
                                nullptr, 0, z_stream, u8_ptr,
                                static_cast<uint32_t>(reset_model_size));
                            prev_vis_gids_.set_stream(z_stream);
                        }
                    } else {
                        for (size_t bi = 0; bi < 4; ++bi) {
                            if ((sparse_reset_active_mask & (1u << bi)) != 0u) {
                                reset_bufs[bi]->zero_();
                            }
                        }
                    }
                } else {
                    sparse_row_reset_.invalidate();
                    if (gut_sky_nullspace_eligible.is_valid()) {
                        gut_sky_nullspace_eligible.zero_();
                    }
                }
                geosun::splat::core::Tensor edge_weight_map;
                bool need_edge_weight_map = false;
                geosun::splat::core::Tensor fused_scale_reg_loss_gpu;
                geosun::splat::core::Tensor fused_erank_reg_loss_gpu;
                geosun::splat::core::Tensor fused_dc_reg_loss_gpu;
                if (run_gut_gaussian_backward) {
                    if (strategy_->prepare_edge_score_tracking(iter)) {
                        need_edge_weight_map = true;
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
        ctx.known_ppisp_camera = known_ppisp_camera;
        ctx.ppisp_cam_idx = ppisp_cam_idx;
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
        ctx.sparse_reset_active_mask = sparse_reset_active_mask;
        ctx.sparse_reset_ptrs = sparse_reset_ptrs;
        ctx.edge_weight_map = std::move(edge_weight_map);
        ctx.need_edge_weight_map = need_edge_weight_map;
        ctx.fused_scale_reg_loss_gpu = std::move(fused_scale_reg_loss_gpu);
        ctx.fused_erank_reg_loss_gpu = std::move(fused_erank_reg_loss_gpu);
        ctx.fused_dc_reg_loss_gpu = std::move(fused_dc_reg_loss_gpu);
    }

    geosun::splat::core::Tensor Trainer::prepare_step_target(
        TrainStepContext& ctx,
        const geosun::splat::core::Tensor& rendered,
        geosun::splat::core::Tensor& mask,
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
                        const bool ext_fs_needs_thin =
                            cropbox_ && !cropbox_->inverse && mask_solid_band_authored_ && use_mask &&
                            step_params.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore;
                        const float gain = fit
                                               ? std::max({step_params.thin_structure_weight,
                                                           step_params.densify_structure_weight,
                                                           ext_fs_needs_thin ? 1.0f : 0.0f})
                                               : step_params.thin_structure_weight;
                        const bool borrow_ridge_scratch = gsplat_ctx.has_value() && loss_step_scratch_;
                        if (borrow_ridge_scratch) {
                            const size_t avail = gsplat_loss_phase_available_bytes(*gsplat_ctx);
                            thin_structure_workspace_.bind_step_scratch(loss_step_scratch_, avail);
                        }
                        auto structure = get_thin_structure_map(cam->uid(), stable_gt, gain,
                                                                use_mask ? mask : core::Tensor{});
                        if (borrow_ridge_scratch) {
                            thin_structure_workspace_.release_step_scratch();
                            // Ridge horizontal bands are dead once `structure` is written; rewind
                            // the phase arena so photometric_loss_ reuses the same sort scratch.
                            loss_step_scratch_ = begin_gsplat_loss_phase(*gsplat_ctx);
                            photometric_loss_.arena().bind_step_scratch(loss_step_scratch_);
                        }
                        if (!fit)
                            return structure;
                        if (ctx.need_edge_weight_map && !edge_weight_map.is_valid()) {
                            const auto mask_mode_e = params_.optimization.mask_mode;
                            const bool mask_excludes_e =
                                (mask_mode_e == geosun::splat::core::param::MaskMode::Ignore ||
                                 mask_mode_e == geosun::splat::core::param::MaskMode::SegmentAndIgnore) &&
                                (cam->has_mask() || (params_.optimization.use_alpha_as_mask && cam->has_alpha()));
                            geosun::splat::core::Tensor photo_mask_e;
                            if (mask_excludes_e) {
                                photo_mask_e =
                                    !composite_target_alpha_ && pipelined_mask_.is_valid() && pipelined_mask_.numel() > 0
                                        ? pipelined_mask_
                                        : cam->load_and_get_mask(
                                              params_.dataset.resize_factor,
                                              params_.dataset.max_width,
                                              params_.optimization.invert_masks,
                                              params_.optimization.mask_threshold,
                                              mask_mode_e != geosun::splat::core::param::MaskMode::SegmentAndIgnore,
                                              mask_mode_e == geosun::splat::core::param::MaskMode::SegmentAndIgnore);
                            }
                            edge_weight_map = get_edge_weight_map(cam->uid(), source_gt, photo_mask_e);
                        }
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

    geosun::splat::Result<void> Trainer::execute_step_normal_tile_loss_and_backward(TrainStepContext& ctx) {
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
        auto& edge_weight_map = ctx.edge_weight_map;
        const auto& blend_peak_rows = ctx.blend_peak_rows;
        auto& gut_view_compensation = ctx.gut_view_compensation;
        auto& gut_sky_nullspace_eligible = ctx.gut_sky_nullspace_eligible;
        auto& color_variance = ctx.color_variance;
        auto& current_phase = *ctx.current_phase;
        auto& loss_tensor_gpu = loss_accumulator_;
        auto& loss_breakdown = ctx.loss_breakdown;
        auto& tiles_processed = ctx.tiles_processed;
        auto& skybox_grad_accumulated = ctx.skybox_grad_accumulated;
        auto& reported_image_loss = ctx.reported_image_loss;
        auto& region_image_loss = ctx.region_image_loss;
        const auto accum_term = [&ctx](geosun::splat::core::Tensor& dst, const geosun::splat::core::Tensor& src) {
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
                        const bool grid_on =
                            exposure_correction && bilateral_grid_ &&
                            (bilateral_grid_frozen_ || opt.bilateral_grid_active());
                        const bool ppisp_on = ppisp_ && opt.ppisp_active();
                        const bool grid_active_this_iter =
                            grid_on &&
                            (bilateral_grid_frozen_ || appearance_settlement_active_ ||
                             !exposure_correction ||
                             iter >= opt.exposure_correction_grid_start_iter);
                        const int cam_light_slot =
                            exposure_correction ? camera_light_slot_for(cam->camera_id()) : -1;
                        const bool cam_light_active =
                            exposure_correction && camera_light_grid_ && cam_light_slot >= 0;
                        const bool glare_active =
                            exposure_correction && camera_veiling_glare_ && cam_light_slot >= 0 &&
                            (camera_veiling_glare_frozen_ || iter >= camera_veiling_glare_start_iter());
                        const bool any_spatial_grid = cam_light_active || grid_active_this_iter;
                        const int bilat_frame_slot =
                            (grid_on || cam_light_active) ? bilateral_frame_slot_for(cam->uid()) : cam->uid();
                        const bool bg_separate =
                            exposure_correction && any_spatial_grid &&
                            opt.bg_mode == geosun::splat::core::param::BackgroundMode::Skybox &&
                            !(skybox_ && skybox_->is_closed_black()) &&
                            bg_tile.is_valid() && bg_tile.ndim() == 3 &&
                            bg_tile.shape() == output.image.shape() &&
                            output.alpha.is_valid() && output.alpha.numel() > 0;

                        geosun::splat::core::Tensor corrected_image = output.image;
                        geosun::splat::core::Tensor ppisp_input;
                        geosun::splat::core::Tensor ppisp_unclamped;
                        geosun::splat::core::Tensor cam_light_unclamped;
                        geosun::splat::core::Tensor fg_base;
                        geosun::splat::core::Tensor grid_input_saved;
                        bool bilateral_pair_fused = false;
                        geosun::splat::core::Tensor scene_lit;
                        geosun::splat::core::Tensor bg_tile_contig;
                        geosun::splat::core::Tensor alpha_2d_contig;
                        geosun::splat::core::Tensor raw_loss_input;
                        geosun::splat::core::Tensor depth_guide;
                        geosun::splat::core::Tensor global_depth_guide;
                        geosun::splat::core::Tensor cached_fitted_target_depth;
                        if (exposure_correction && any_spatial_grid &&
                            output.image.is_valid() && output.image.ndim() == 3) {
                            const int guide_h = static_cast<int>(output.image.shape()[1]);
                            const int guide_w = static_cast<int>(output.image.shape()[2]);
                            const cudaStream_t guide_stream = geosun::splat::core::getCurrentCUDAStream();

                            geosun::splat::core::Tensor guide_rendered_depth;
                            geosun::splat::core::Tensor guide_rendered_alpha;
                            bool guide_depth_is_median = false;
                            if (output.alpha.is_valid() && output.alpha.numel() > 0) {
                                if (output.median_depth.is_valid() && output.median_depth.numel() > 0) {
                                    geosun::splat::core::Tensor cand = output.median_depth;
                                    if (cand.ndim() == 3 && cand.shape()[0] == 1)
                                        cand = cand.squeeze(0);
                                    if (cand.ndim() == 2 &&
                                        static_cast<int>(cand.shape()[0]) == guide_h &&
                                        static_cast<int>(cand.shape()[1]) == guide_w) {
                                        guide_rendered_depth = cand.is_contiguous() ? cand : cand.contiguous();
                                        guide_rendered_depth.sync_to_stream(guide_stream);
                                        guide_depth_is_median = true;
                                    }
                                }
                                if (!guide_rendered_depth.is_valid() &&
                                    output.depth.is_valid() && output.depth.numel() > 0) {
                                    guide_rendered_depth = output.depth;
                                    if (guide_rendered_depth.ndim() == 3 && guide_rendered_depth.shape()[0] == 1)
                                        guide_rendered_depth = guide_rendered_depth.squeeze(0);
                                    if (!guide_rendered_depth.is_contiguous())
                                        guide_rendered_depth = guide_rendered_depth.contiguous();
                                    guide_rendered_depth.sync_to_stream(guide_stream);
                                }
                                if (guide_rendered_depth.is_valid()) {
                                    guide_rendered_alpha = output.alpha;
                                    if (guide_rendered_alpha.ndim() == 3 && guide_rendered_alpha.shape()[0] == 1)
                                        guide_rendered_alpha = guide_rendered_alpha.squeeze(0);
                                    if (!guide_rendered_alpha.is_contiguous())
                                        guide_rendered_alpha = guide_rendered_alpha.contiguous();
                                    guide_rendered_alpha.sync_to_stream(guide_stream);
                                }
                            }

                            const geosun::splat::training::kernels::DepthAnchor* depth_anchor = nullptr;
                            if (const auto anchor_it = depth_anchors_.find(cam->uid());
                                anchor_it != depth_anchors_.end()) {
                                depth_anchor = &anchor_it->second;
                            }

                            geosun::splat::core::Tensor guide_target_depth;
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
                                    if (guide_target_depth.device() != geosun::splat::core::Device::CUDA)
                                        guide_target_depth = guide_target_depth.cuda();
                                    if (!guide_target_depth.is_contiguous())
                                        guide_target_depth = guide_target_depth.contiguous();
                                    guide_target_depth.sync_to_stream(guide_stream);
                                    if (guide_target_depth.ndim() == 2) {
                                        if (guide_depth_own_size) {
                                            guide_target_depth = geosun::splat::core::fit_depth_prior(
                                                guide_target_depth,
                                                pipelined_prior_target_height_,
                                                pipelined_prior_target_width_,
                                                guide_h, guide_w, guide_stream);
                                        } else if (static_cast<int>(guide_target_depth.shape()[0]) != guide_h ||
                                                   static_cast<int>(guide_target_depth.shape()[1]) != guide_w) {
                                            guide_target_depth = geosun::splat::core::fit_depth_prior(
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

                            auto ensure_depth_guide_buf = [&](geosun::splat::core::Tensor& buf) {
                                if (!buf.is_valid() ||
                                    buf.ndim() != 2 ||
                                    static_cast<int>(buf.shape()[0]) != guide_h ||
                                    static_cast<int>(buf.shape()[1]) != guide_w) {
                                    buf = geosun::splat::core::Tensor::empty(
                                        {static_cast<size_t>(guide_h), static_cast<size_t>(guide_w)},
                                        geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
                                }
                                buf.set_stream(guide_stream);
                            };

                            const float* coarse_target_ptr = nullptr;
                            int coarse_h = 0;
                            int coarse_w = 0;
                            if (metric_ready && (cam_light_active || grid_active_this_iter)) {
                                coarse_h =
                                    (guide_h + kernels::kCoarseTargetDepthTileSize - 1) /
                                    kernels::kCoarseTargetDepthTileSize;
                                coarse_w =
                                    (guide_w + kernels::kCoarseTargetDepthTileSize - 1) /
                                    kernels::kCoarseTargetDepthTileSize;
                                const geosun::splat::core::TensorShape coarse_shape{
                                    static_cast<size_t>(coarse_h), static_cast<size_t>(coarse_w)};
                                if (!bilateral_coarse_target_depth_.is_valid() ||
                                    bilateral_coarse_target_depth_.shape() != coarse_shape ||
                                    bilateral_coarse_target_depth_.device() != geosun::splat::core::Device::CUDA ||
                                    bilateral_coarse_target_depth_.dtype() != geosun::splat::core::DataType::Float32 ||
                                    !bilateral_coarse_target_depth_.is_contiguous()) {
                                    bilateral_coarse_target_depth_ = geosun::splat::core::Tensor::empty(
                                        coarse_shape, geosun::splat::core::Device::CUDA,
                                        geosun::splat::core::DataType::Float32);
                                }
                                bilateral_coarse_target_depth_.set_stream(guide_stream);
                                kernels::launch_build_coarse_target_depth_grid(
                                    guide_target_depth.ptr<float>(),
                                    bilateral_coarse_target_depth_.ptr<float>(),
                                    guide_h, guide_w, guide_stream);
                                coarse_target_ptr = bilateral_coarse_target_depth_.ptr<float>();
                            }

                            if (cam_light_active && grid_active_this_iter && metric_ready) {
                                resolve_global_depth_bounds();
                                ensure_depth_guide_buf(camera_light_depth_guide_);
                                ensure_depth_guide_buf(bilateral_depth_guide_);
                                const float min_d = std::max(0.05f, depth_anchor->scale * 0.02f + depth_anchor->shift);
                                const float max_d = std::max(min_d * 1.1f, depth_anchor->scale * 1.0f + depth_anchor->shift);
                                kernels::launch_build_metric_depth_guidance_dual(
                                    guide_target_depth.ptr<float>(),
                                    render_depth_matches ? guide_rendered_depth.ptr<float>() : nullptr,
                                    render_depth_matches ? guide_rendered_alpha.ptr<float>() : nullptr,
                                    camera_light_depth_guide_.ptr<float>(),
                                    bilateral_depth_guide_.ptr<float>(),
                                    guide_h, guide_w,
                                    depth_anchor->scale,
                                    depth_anchor->shift,
                                    global_depth_log_lo_,
                                    global_depth_log_hi_,
                                    global_depth_max_d_,
                                    std::log(min_d),
                                    std::log(max_d),
                                    max_d,
                                    guide_stream,
                                    coarse_target_ptr,
                                    coarse_h,
                                    coarse_w,
                                    guide_depth_is_median);
                                global_depth_guide = camera_light_depth_guide_;
                                depth_guide = bilateral_depth_guide_;
                            } else {
                                if (cam_light_active && (metric_ready || render_depth_matches)) {
                                    resolve_global_depth_bounds();
                                    ensure_depth_guide_buf(camera_light_depth_guide_);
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
                                        guide_stream,
                                        metric_ready ? coarse_target_ptr : nullptr,
                                        metric_ready ? coarse_h : 0,
                                        metric_ready ? coarse_w : 0,
                                        guide_depth_is_median);
                                    global_depth_guide = camera_light_depth_guide_;
                                }

                                if (grid_active_this_iter && (metric_ready || render_depth_matches)) {
                                    ensure_depth_guide_buf(bilateral_depth_guide_);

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
                                            std::log(min_d), std::log(max_d), max_d, guide_stream,
                                            coarse_target_ptr, coarse_h, coarse_w, guide_depth_is_median);
                                    } else {
                                        constexpr size_t kReduceFloats =
                                            static_cast<size_t>(kernels::kAutoDepthGuidanceReduceBlocks) * 3u;
                                        if (!bilateral_depth_reduce_buf_.is_valid() ||
                                            bilateral_depth_reduce_buf_.numel() != kReduceFloats) {
                                            bilateral_depth_reduce_buf_ = geosun::splat::core::Tensor::empty(
                                                {kReduceFloats}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
                                        }
                                        if (!bilateral_depth_bounds_buf_.is_valid() ||
                                            bilateral_depth_bounds_buf_.numel() != 2) {
                                            bilateral_depth_bounds_buf_ = geosun::splat::core::Tensor::empty(
                                                {2}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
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
                                            guide_h, guide_w, guide_stream,
                                            guide_depth_is_median);
                                    }
                                    depth_guide = bilateral_depth_guide_;
                                }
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
                        const bool use_mask = step_params.mask_mode != geosun::splat::core::param::MaskMode::None &&
                                              (cam->has_mask() || (step_params.use_alpha_as_mask && cam->has_alpha()));
                        geosun::splat::core::Tensor mask_tile;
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
                                    step_params.mask_mode != geosun::splat::core::param::MaskMode::SegmentAndIgnore,
                                    step_params.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore);
                            }
                        }
                        const float* ppisp_ev_ptr =
                            (exposure_correction && ppisp_on) ? ppisp_->frame_exposure_ptr(cam->uid()) : nullptr;
                        bool obs_weight_valid = false;
                        bool splat_obs_weight_valid = false;
                        if (exposure_correction) {
                            gsplat_lfs::GutProfScope prof_afwd(
                                gsplat_lfs::GutProfStage::LossAppearFwd, geosun::splat::core::getCurrentCUDAStream());
                            auto ensure_img_buf = [](geosun::splat::core::Tensor& buf,
                                                     const geosun::splat::core::TensorShape& shape,
                                                     const cudaStream_t stream) {
                                if (!buf.is_valid() ||
                                    buf.device() != geosun::splat::core::Device::CUDA ||
                                    buf.dtype() != geosun::splat::core::DataType::Float32 ||
                                    buf.shape() != shape ||
                                    !buf.is_contiguous()) {
                                    buf = geosun::splat::core::Tensor::empty(
                                        shape, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
                                }
                                buf.sync_to_stream(stream);
                                buf.set_stream(stream);
                            };

                            // Frames with valid scene.dat v3 residual_ev are already marked initialized
                            // at step 0; frames without a valid prior (NaN, legacy v2 scene.dat, or raw
                            // COLMAP) use Visit-1 ratio-of-sums cold-start so they never hit an Adam cap.
                            const bool need_ppisp_cold_init =
                                ppisp_on && !ppisp_frozen_ && !appearance_settlement_active_ &&
                                ppisp_->is_known_frame(cam->uid()) &&
                                !ppisp_->is_frame_exposure_initialized(cam->uid());
                            const bool need_cold_init =
                                grid_active_this_iter && !bilateral_grid_frozen_ &&
                                bilateral_grid_->image_step_count(bilat_frame_slot) == 0;
                            bilateral_pair_fused =
                                cam_light_active && grid_active_this_iter &&
                                (camera_light_grid_frozen_ == bilateral_grid_frozen_) &&
                                BilateralGrid::can_fuse_pair(
                                    *camera_light_grid_, *bilateral_grid_,
                                    output.image, global_depth_guide, depth_guide);
                            const bool fuse_bg_in_pair = bilateral_pair_fused && bg_separate;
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
                                if (!fuse_bg_in_pair || need_cold_init) {
                                    ensure_img_buf(fg_base_buf_, output.image.shape(), rad_stream);
                                    kernels::launch_extract_foreground_radiance_chw(
                                        output.image.ptr<float>(),
                                        bg_tile_contig.ptr<float>(),
                                        alpha_2d_contig.ptr<float>(),
                                        fg_base_buf_.ptr<float>(),
                                        rad_h, rad_w, rad_stream);
                                    fg_base = fg_base_buf_;
                                }
                            } else {
                                fg_base = output.image;
                            }

                            if (need_ppisp_cold_init) {
                                nvtxRangePush("ppisp_cold_start_init");
                                const bool init_seg_ign =
                                    use_mask &&
                                    step_params.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore;
                                const bool init_ign_only =
                                    use_mask &&
                                    step_params.mask_mode == geosun::splat::core::param::MaskMode::Ignore;
                                ppisp_->initialize_frame_exposure_from_luminance(
                                    cam->uid(), output.image, gt_tile, output.alpha,
                                    use_mask ? mask_tile : geosun::splat::core::Tensor{},
                                    init_seg_ign, init_ign_only);
                                nvtxRangePop();
                            }

                            if (need_cold_init) {
                                nvtxRangePush("bilateral_grid_cold_start_init");
                                const bool init_seg_ign =
                                    use_mask &&
                                    step_params.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore;
                                const bool init_ign_only =
                                    use_mask &&
                                    step_params.mask_mode == geosun::splat::core::param::MaskMode::Ignore;
                                geosun::splat::core::Tensor init_in = fg_base;
                                if (cam_light_active) {
                                    camera_light_grid_->apply_to(
                                        fg_base, cam_light_out_buf_, cam_light_slot, global_depth_guide, bilat_frame_slot,
                                        nullptr, nullptr, nullptr, nullptr,
                                        bg_separate ? alpha_2d_contig : geosun::splat::core::Tensor{});
                                    init_in = cam_light_out_buf_;
                                }
                                bilateral_grid_->initialize_image_exposure_from_luminance(
                                    bilat_frame_slot, init_in, gt_tile, depth_guide, output.alpha,
                                    use_mask ? mask_tile : geosun::splat::core::Tensor{},
                                    init_seg_ign, init_ign_only, ppisp_ev_ptr,
                                    bg_separate ? bg_tile_contig : geosun::splat::core::Tensor{});
                                nvtxRangePop();
                            }

                            geosun::splat::core::Tensor grid_out;
                            bool glare_fused_in_pair = false;
                            if (fuse_bg_in_pair) {
                                nvtxRangePush("bilateral_grid_pair_bg_glare_forward");
                                const bool extract_fg_inline = !need_cold_init;
                                BilateralGrid::apply_pair_to(
                                    *camera_light_grid_, cam_light_slot, global_depth_guide,
                                    *bilateral_grid_, bilat_frame_slot, depth_guide,
                                    extract_fg_inline ? output.image : fg_base,
                                    scene_lit_buf_,
                                    glare_active ? camera_veiling_glare_->grid() : geosun::splat::core::Tensor{},
                                    glare_active ? cam_light_slot : -1,
                                    bilat_frame_slot, ppisp_ev_ptr, &obs_weight_map_,
                                    bg_tile_contig, alpha_2d_contig,
                                    extract_fg_inline ? &fg_base_buf_ : nullptr,
                                    &total_ev_map_);
                                if (extract_fg_inline) {
                                    fg_base = fg_base_buf_;
                                }
                                scene_lit = scene_lit_buf_;
                                glare_fused_in_pair = true;
                                obs_weight_valid = true;
                                nvtxRangePop();
                            } else if (bilateral_pair_fused && !bg_separate && glare_active) {
                                nvtxRangePush("bilateral_grid_pair_glare_forward");
                                BilateralGrid::apply_pair_to(
                                    *camera_light_grid_, cam_light_slot, global_depth_guide,
                                    *bilateral_grid_, bilat_frame_slot, depth_guide,
                                    fg_base, scene_lit_buf_,
                                    camera_veiling_glare_->grid(), cam_light_slot,
                                    bilat_frame_slot, ppisp_ev_ptr, &obs_weight_map_,
                                    {}, {}, nullptr, &total_ev_map_);
                                scene_lit = scene_lit_buf_;
                                glare_fused_in_pair = true;
                                obs_weight_valid = true;
                                nvtxRangePop();
                            } else if (bilateral_pair_fused) {
                                nvtxRangePush("bilateral_grid_pair_forward");
                                BilateralGrid::apply_pair_to(
                                    *camera_light_grid_, cam_light_slot, global_depth_guide,
                                    *bilateral_grid_, bilat_frame_slot, depth_guide,
                                    fg_base, bilat_out_buf_,
                                    {}, -1,
                                    bilat_frame_slot, ppisp_ev_ptr, &obs_weight_map_,
                                    {}, {}, nullptr, &total_ev_map_);
                                grid_out = bilat_out_buf_;
                                obs_weight_valid = true;
                                nvtxRangePop();
                            } else {
                                if (cam_light_active) {
                                    nvtxRangePush("camera_light_grid_forward");
                                    camera_light_grid_->apply_to(
                                        fg_base, cam_light_out_buf_, cam_light_slot, global_depth_guide,
                                        bilat_frame_slot,
                                        grid_active_this_iter ? nullptr : ppisp_ev_ptr,
                                        grid_active_this_iter ? nullptr : &obs_weight_map_,
                                        nullptr,
                                        grid_active_this_iter ? &obs_weight_map_ : nullptr,
                                        bg_separate ? alpha_2d_contig : geosun::splat::core::Tensor{},
                                        grid_active_this_iter ? nullptr : &total_ev_map_);
                                    cam_light_unclamped = cam_light_out_buf_;
                                    grid_input_saved = cam_light_unclamped;
                                    if (!grid_active_this_iter)
                                        obs_weight_valid = true;
                                    nvtxRangePop();
                                } else {
                                    grid_input_saved = fg_base;
                                }

                                if (grid_active_this_iter) {
                                    nvtxRangePush("bilateral_grid_forward");
                                    bilateral_grid_->apply_to(
                                        grid_input_saved, bilat_out_buf_, bilat_frame_slot, depth_guide,
                                        -1, ppisp_ev_ptr, &obs_weight_map_,
                                        cam_light_active ? &obs_weight_map_ : nullptr,
                                        nullptr,
                                        bg_separate ? alpha_2d_contig : geosun::splat::core::Tensor{},
                                        &total_ev_map_);
                                    grid_out = bilat_out_buf_;
                                    obs_weight_valid = true;
                                    nvtxRangePop();
                                } else {
                                    grid_out = grid_input_saved;
                                }
                            }

                            if (!obs_weight_valid && ppisp_ev_ptr != nullptr &&
                                output.image.is_valid() && output.image.ndim() == 3) {
                                const int obs_h = static_cast<int>(output.image.shape()[1]);
                                const int obs_w = static_cast<int>(output.image.shape()[2]);
                                const cudaStream_t obs_stream = geosun::splat::core::getCurrentCUDAStream()
                                                                    ? geosun::splat::core::getCurrentCUDAStream()
                                                                    : output.image.stream();
                                const geosun::splat::core::TensorShape obs_shape{
                                    static_cast<size_t>(obs_h), static_cast<size_t>(obs_w)};
                                if (!obs_weight_map_.is_valid() ||
                                    obs_weight_map_.device() != geosun::splat::core::Device::CUDA ||
                                    obs_weight_map_.dtype() != geosun::splat::core::DataType::Float32 ||
                                    obs_weight_map_.shape() != obs_shape ||
                                    !obs_weight_map_.is_contiguous()) {
                                    obs_weight_map_ = geosun::splat::core::Tensor::empty(
                                        obs_shape, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
                                }
                                if (!total_ev_map_.is_valid() ||
                                    total_ev_map_.device() != geosun::splat::core::Device::CUDA ||
                                    total_ev_map_.dtype() != geosun::splat::core::DataType::Float32 ||
                                    total_ev_map_.shape() != obs_shape ||
                                    !total_ev_map_.is_contiguous()) {
                                    total_ev_map_ = geosun::splat::core::Tensor::empty(
                                        obs_shape, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
                                }
                                obs_weight_map_.sync_to_stream(obs_stream);
                                obs_weight_map_.set_stream(obs_stream);
                                total_ev_map_.sync_to_stream(obs_stream);
                                total_ev_map_.set_stream(obs_stream);
                                kernels::launch_fill_obs_weight_from_ppisp_ev(
                                    ppisp_ev_ptr, obs_weight_map_.ptr<float>(), obs_h, obs_w, obs_stream,
                                    total_ev_map_.ptr<float>());
                                obs_weight_valid = true;
                            }

                            if (!glare_fused_in_pair) {
                                if (bg_separate) {
                                    const cudaStream_t recomp_stream = geosun::splat::core::getCurrentCUDAStream()
                                                                           ? geosun::splat::core::getCurrentCUDAStream()
                                                                           : grid_out.stream();
                                    grid_out.sync_to_stream(recomp_stream);
                                    bg_tile_contig.sync_to_stream(recomp_stream);
                                    alpha_2d_contig.sync_to_stream(recomp_stream);
                                    ensure_img_buf(scene_lit_buf_, output.image.shape(), recomp_stream);
                                    kernels::launch_recomposite_background_chw(
                                        grid_out.ptr<float>(),
                                        bg_tile_contig.ptr<float>(),
                                        alpha_2d_contig.ptr<float>(),
                                        scene_lit_buf_.ptr<float>(),
                                        static_cast<int>(output.image.shape()[1]),
                                        static_cast<int>(output.image.shape()[2]),
                                        recomp_stream);
                                    if (glare_active) {
                                        nvtxRangePush("camera_veiling_glare_forward");
                                        camera_veiling_glare_->apply_in_place(scene_lit_buf_, cam_light_slot);
                                        nvtxRangePop();
                                    }
                                    scene_lit = scene_lit_buf_;
                                } else if (glare_active) {
                                    nvtxRangePush("camera_veiling_glare_forward");
                                    camera_veiling_glare_->apply_to(grid_out, scene_lit_buf_, cam_light_slot);
                                    nvtxRangePop();
                                    scene_lit = scene_lit_buf_;
                                } else {
                                    scene_lit = std::move(grid_out);
                                }
                            }

                            if (ppisp_on) {
                                nvtxRangePush("ppisp_forward");
                                ppisp_->apply_to(
                                    scene_lit, corrected_image_buf_, cam->camera_id(), cam->uid(), {}, true);
                                corrected_image = corrected_image_buf_;
                                nvtxRangePop();
                            } else {
                                corrected_image = scene_lit;
                                clamp_corrected();
                            }

                            if (obs_weight_valid && obs_weight_map_.is_valid() &&
                                obs_weight_map_.ndim() == 2 &&
                                corrected_image.is_valid() && corrected_image.ndim() == 3 &&
                                corrected_image.shape()[0] == 3 &&
                                corrected_image.shape()[1] == obs_weight_map_.shape()[0] &&
                                corrected_image.shape()[2] == obs_weight_map_.shape()[1] &&
                                gt_tile.is_valid() && gt_tile.ndim() == 3 &&
                                gt_tile.shape() == corrected_image.shape() &&
                                gt_tile.device() == geosun::splat::core::Device::CUDA &&
                                (gt_tile.dtype() == geosun::splat::core::DataType::Float32 ||
                                 gt_tile.dtype() == geosun::splat::core::DataType::UInt8)) {
                                const cudaStream_t obs_stream = geosun::splat::core::getCurrentCUDAStream()
                                                                    ? geosun::splat::core::getCurrentCUDAStream()
                                                                    : corrected_image.stream();
                                const auto corr_cont =
                                    corrected_image.is_contiguous() ? corrected_image : corrected_image.contiguous();
                                const auto gt_cont = gt_tile.is_contiguous() ? gt_tile : gt_tile.contiguous();
                                geosun::splat::core::Tensor raw_cont;
                                const float* raw_ptr = nullptr;
                                if (output.image.is_valid() && output.image.shape() == corr_cont.shape() &&
                                    output.image.device() == geosun::splat::core::Device::CUDA &&
                                    output.image.dtype() == geosun::splat::core::DataType::Float32) {
                                    raw_cont = output.image.is_contiguous() ? output.image : output.image.contiguous();
                                    raw_cont.sync_to_stream(obs_stream);
                                    raw_ptr = raw_cont.ptr<float>();
                                }
                                if (!splat_obs_weight_map_.is_valid() ||
                                    splat_obs_weight_map_.device() != geosun::splat::core::Device::CUDA ||
                                    splat_obs_weight_map_.dtype() != geosun::splat::core::DataType::Float32 ||
                                    splat_obs_weight_map_.shape() != obs_weight_map_.shape() ||
                                    !splat_obs_weight_map_.is_contiguous()) {
                                    splat_obs_weight_map_ = geosun::splat::core::Tensor::empty(
                                        obs_weight_map_.shape(),
                                        geosun::splat::core::Device::CUDA,
                                        geosun::splat::core::DataType::Float32);
                                }
                                obs_weight_map_.sync_to_stream(obs_stream);
                                corr_cont.sync_to_stream(obs_stream);
                                gt_cont.sync_to_stream(obs_stream);
                                splat_obs_weight_map_.sync_to_stream(obs_stream);
                                splat_obs_weight_map_.set_stream(obs_stream);
                                const float* total_ev_ptr = nullptr;
                                if (total_ev_map_.is_valid() &&
                                    total_ev_map_.device() == geosun::splat::core::Device::CUDA &&
                                    total_ev_map_.dtype() == geosun::splat::core::DataType::Float32 &&
                                    total_ev_map_.shape() == obs_weight_map_.shape() &&
                                    total_ev_map_.is_contiguous()) {
                                    total_ev_map_.sync_to_stream(obs_stream);
                                    total_ev_ptr = total_ev_map_.ptr<float>();
                                }
                                kernels::launch_build_residual_snr_splat_obs_weight(
                                    obs_weight_map_.ptr<float>(),
                                    corr_cont.ptr<float>(),
                                    gt_cont.dtype() == geosun::splat::core::DataType::Float32
                                        ? gt_cont.ptr<float>()
                                        : nullptr,
                                    gt_cont.dtype() == geosun::splat::core::DataType::UInt8
                                        ? gt_cont.ptr<uint8_t>()
                                        : nullptr,
                                    splat_obs_weight_map_.ptr<float>(),
                                    static_cast<int>(obs_weight_map_.shape()[0]),
                                    static_cast<int>(obs_weight_map_.shape()[1]),
                                    obs_stream,
                                    raw_ptr,
                                    total_ev_ptr);
                                splat_obs_weight_valid = true;
                            } else if (obs_weight_valid && obs_weight_map_.is_valid()) {
                                splat_obs_weight_map_ = obs_weight_map_;
                                splat_obs_weight_valid = true;
                            }

                            if (!appearance_settlement_active_ && (any_spatial_grid || glare_active)) {
                                // Spatially lit render with stop-grad on the appearance fields: drives SSIM-CS,
                                // Sobel gradient residual, and MRNF tile_error_map without phantom dark-tunnel error.
                                raw_loss_input = corrected_image;
                            }
                        }

                        nvtxRangePush("compute_photometric_loss");
                        geosun::splat::core::Tensor tile_loss;
                        geosun::splat::core::Tensor tile_grad;
                        geosun::splat::core::Tensor tile_mask_regularization_loss;
                        std::optional<geosun::splat::training::kernels::DecoupledRawGradient> tile_raw_gradient;
                        std::optional<RawGradientResidual> tile_raw_residual;
                        geosun::splat::core::Tensor tile_grad_alpha;
                        geosun::splat::core::Tensor tile_grad_depth;
                        geosun::splat::core::Tensor tile_grad_depth_value_only;
                        geosun::splat::core::Tensor tile_grad_depth_sq;
                        geosun::splat::core::Tensor tile_grad_median_depth;
                        geosun::splat::core::Tensor tile_free_space_limit;
                        geosun::splat::core::Tensor tile_free_space_weight;
                        geosun::splat::core::Tensor tile_solid_surface_depth;
                        geosun::splat::core::Tensor tile_solid_surface_weight;
                        geosun::splat::core::Tensor tile_grad_normal;
                        geosun::splat::core::Tensor tile_normal_prior;
                        geosun::splat::core::Tensor adapted_target_depth;
                        geosun::splat::core::Tensor adapted_target_normal;
                        const geosun::splat::training::kernels::DepthAnchor* active_depth_anchor = nullptr;
                        std::optional<geosun::splat::training::kernels::DepthRayGrid> active_depth_ray_grid;
                        bool median_grad_active = false;
                        bool couple_normal_alpha = false;
                        geosun::splat::core::Tensor tile_error_map;
                        // Retain the photometric workspace view through all normal terms.
                        geosun::splat::core::Tensor normal_terms_weight;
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
                            [&](const geosun::splat::core::Tensor& rendered_depth,
                                const cudaStream_t stream,
                                const bool clear_for_accumulation,
                                const bool need_alpha_buf = true) {
                                if (!depth_loss_grad_.is_valid() ||
                                    depth_loss_grad_.shape() != rendered_depth.shape()) {
                                    depth_loss_grad_ = geosun::splat::core::Tensor::empty(
                                        rendered_depth.shape(), geosun::splat::core::Device::CUDA);
                                }
                                depth_loss_grad_.set_stream(stream);
                                if (need_alpha_buf) {
                                    if (!depth_loss_grad_alpha_.is_valid() ||
                                        depth_loss_grad_alpha_.shape() != rendered_depth.shape()) {
                                        depth_loss_grad_alpha_ = geosun::splat::core::Tensor::empty(
                                            rendered_depth.shape(), geosun::splat::core::Device::CUDA);
                                    }
                                    depth_loss_grad_alpha_.set_stream(stream);
                                }
                                if (clear_for_accumulation) {
                                    depth_loss_grad_.zero_();
                                    if (need_alpha_buf) {
                                        depth_loss_grad_alpha_.zero_();
                                    }
                                }
                                depth_grad_buffers_active = true;
                            };

                        const auto merge_depth_grad_buffers = [&]() {
                            if (value_only_geom) {
                                if (distortion_grad_buffers_active) {
                                    tile_grad_depth = depth_distortion_s1_grad_;
                                }
                                return;
                            }
                            if (!depth_grad_buffers_active) {
                                return;
                            }
                            if (tile_grad_alpha.is_valid() && tile_grad_alpha.numel() > 0) {
                                auto existing_alpha_grad = tile_grad_alpha;
                                if (existing_alpha_grad.ndim() == 3 && existing_alpha_grad.shape()[0] == 1) {
                                    existing_alpha_grad = existing_alpha_grad.squeeze(0);
                                }
                                depth_loss_grad_alpha_.add_(existing_alpha_grad);
                            }
                            tile_grad_depth = depth_loss_grad_;
                            tile_grad_alpha = depth_loss_grad_alpha_;
                        };

                        // 1) Compute photometric loss (populates ssim_map in workspace)
                        const auto diffuse_sidecar =
                            cam ? photometric_weights_.weight_for_camera(cam->uid())
                                : std::optional<float>{};
                        const bool has_blur_weight =
                            diffuse_sidecar.has_value() && *diffuse_sidecar < 0.9999f;
                        const bool used_masked_fused =
                            (step_params.thin_structure_weight > 0.0f || roi_weight.is_valid() ||
                             (use_mask &&
                              (step_params.mask_mode == geosun::splat::core::param::MaskMode::Ignore ||
                               step_params.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore))) &&
                            step_params.lambda_dssim > 0.0f;
                        {
                            gsplat_lfs::GutProfScope prof_photo(
                                gsplat_lfs::GutProfStage::LossPhoto, geosun::splat::core::getCurrentCUDAStream());
                            geosun::splat::core::Tensor tile_pure_photo_loss;
                            geosun::splat::core::Tensor tile_grad_residual_loss;
                            const auto structure_map = prepare_target(corrected_image, mask_tile, use_mask);
                            if (use_mask || roi_weight.is_valid() || structure_map.is_valid()) {

                                auto result = compute_photometric_loss_with_mask(
                                    corrected_image, gt_tile, mask_tile, roi_weight, output.alpha,
                                    step_params, raw_loss_input, structure_map, iter, learning_fit,
                                    has_blur_weight ? diffuse_sidecar : std::nullopt, &opacity_roi_weight);
                                if (!result) {
                                    nvtxRangePop();
                                    return geosun::splat::Status::failure(geosun::splat::from_legacy_expected<StepDisposition>(
                                               std::unexpected(result.error()),
                                               geosun::splat::LegacyErrorContext{
                                                   .code = geosun::splat::ErrorCode::Internal,
                                                   .domain = geosun::splat::ErrorDomain::Training,
                                                   .operation = "photometric loss with mask",
                                                   .source = LFS_SOURCE_SITE_CURRENT(),
                                               })
                                        .error());
                                }
                                tile_loss = result->loss;
                                tile_pure_photo_loss = result->pure_photo_loss;
                                tile_grad_residual_loss = result->grad_residual_loss;
                                tile_grad = result->grad_corrected;
                                tile_raw_gradient = result->raw_gradient;
                                tile_raw_residual = result->raw_residual;
                                tile_grad_alpha = result->grad_alpha;
                                tile_mask_regularization_loss = result->mask_regularization_loss;
                                normal_terms_weight = result->normal_pixel_weight;
                            } else {
                                auto result = compute_photometric_loss_with_gradient(
                                    corrected_image, gt_tile, step_params, raw_loss_input, iter, learning_fit,
                                    has_blur_weight ? diffuse_sidecar : std::nullopt);
                                if (!result) {
                                    nvtxRangePop();
                                    return geosun::splat::Status::failure(geosun::splat::from_legacy_expected<StepDisposition>(
                                               std::unexpected(result.error()),
                                               geosun::splat::LegacyErrorContext{
                                                   .code = geosun::splat::ErrorCode::Internal,
                                                   .domain = geosun::splat::ErrorDomain::Training,
                                                   .operation = "photometric loss with gradient",
                                                   .source = LFS_SOURCE_SITE_CURRENT(),
                                               })
                                        .error());
                                }
                                tile_loss = result->loss;
                                tile_pure_photo_loss = result->pure_photo_loss;
                                tile_grad_residual_loss = result->grad_residual_loss;
                                tile_grad = result->grad_corrected;
                                tile_raw_gradient = result->raw_gradient;
                                tile_raw_residual = result->raw_residual;
                            }
                            if (roi_report_weight.is_valid()) {
                                geosun::splat::core::Tensor roi_pure_photo;
                                geosun::splat::core::Tensor roi_grad_res;
                                region_image_loss = report_region_image_loss(
                                    corrected_image, raw_loss_input, gt_tile, mask_tile, roi_report_weight,
                                    structure_map, step_params, iter, tile_mask_regularization_loss,
                                    &roi_pure_photo, &roi_grad_res);
                                reported_image_loss = tile_loss;
                                accum_term(loss_breakdown.photo, roi_pure_photo);
                                accum_term(loss_breakdown.grad_res, roi_grad_res);
                            } else {
                                accum_term(loss_breakdown.photo, tile_pure_photo_loss);
                                accum_term(loss_breakdown.grad_res, tile_grad_residual_loss);
                            }
                            accum_term(loss_breakdown.mask_reg, tile_mask_regularization_loss);
                        }

                        // Metric-aligned LAS datasets may include individual depth-free / all-zero frames;
                        // skip ray_depth across the entire run so a single depth-free frame cannot wake up
                        // ray_depth or trigger deferred 211+ MB _ray_depth_state allocation.
                        if (run_gut_gaussian_backward &&
                            step_params.use_depth_loss &&
                            step_params.depth_loss_weight > 0.0f &&
                            las_prior_sidecar_ && las_prior_sidecar_->metric_aligned &&
                            depth_anchor_fit_attempted_ && !depth_anchors_.empty()) {
                            strategy_->get_optimizer().skip_ray_depth_step();
                        }

                        if (run_gut_gaussian_backward &&
                            step_params.use_depth_loss &&
                            step_params.depth_loss_weight > 0.0f &&
                            output.depth.is_valid() &&
                            output.depth.numel() > 0 &&
                            output.alpha.is_valid() &&
                            output.alpha.numel() > 0) {
                            gsplat_lfs::GutProfScope prof_depth(
                                gsplat_lfs::GutProfStage::LossDepth, geosun::splat::core::getCurrentCUDAStream());

                            geosun::splat::core::Tensor target_depth;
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
                                if (target_depth.device() != geosun::splat::core::Device::CUDA) {
                                    target_depth = target_depth.cuda();
                                }
                                if (!target_depth.is_contiguous()) {
                                    target_depth = target_depth.contiguous();
                                }
                                // The priors are registered to the photograph, so they follow it through the field.
                                if (fit)
                                    target_depth = fit->follow(target_depth, false);

                                geosun::splat::core::Tensor rendered_depth = output.depth;
                                if (rendered_depth.ndim() == 3 && rendered_depth.shape()[0] == 1) {
                                    rendered_depth = rendered_depth.squeeze(0);
                                }
                                if (!rendered_depth.is_contiguous()) {
                                    rendered_depth = rendered_depth.contiguous();
                                }

                                geosun::splat::core::Tensor rendered_alpha = output.alpha;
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
                                        target_depth = geosun::splat::core::fit_depth_prior(
                                            target_depth, pipelined_prior_target_height_, pipelined_prior_target_width_,
                                            render_h, render_w, depth_stream);
                                    } else if (target_depth.shape()[0] != rendered_depth.shape()[0] ||
                                               target_depth.shape()[1] != rendered_depth.shape()[1]) {
                                        target_depth = geosun::splat::core::fit_depth_prior(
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
                                        geosun::splat::training::kernels::depth_loss_partial_count(num_depth_pixels);
                                    const int total_iterations =
                                        std::max(1, step_params.resolved_total_iterations());
                                    const float depth_progress =
                                        std::min(static_cast<float>(iter) / static_cast<float>(total_iterations), 1.0f);
                                    const float depth_weight_now =
                                        step_params.depth_loss_weight *
                                        std::pow(kDepthLossFinalScale, depth_progress);

                                    if (!depth_loss_scalar_.is_valid()) {
                                        depth_loss_scalar_ = geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);
                                    }
                                    depth_loss_scalar_.set_stream(depth_stream);
                                    if (!depth_loss_partials_.is_valid() ||
                                        depth_loss_partials_.shape()[0] != depth_partials) {
                                        depth_loss_partials_ = geosun::splat::core::Tensor::empty({depth_partials}, geosun::splat::core::Device::CUDA);
                                    }
                                    depth_loss_partials_.set_stream(depth_stream);

                                    const geosun::splat::training::kernels::DepthAnchor* depth_anchor = nullptr;
                                    if (const auto anchor_it = depth_anchors_.find(cam->uid());
                                        anchor_it != depth_anchors_.end()) {
                                        depth_anchor = &anchor_it->second;
                                    }
                                    if (depth_anchor_fit_attempted_ && depth_anchor != nullptr && depth_anchor->valid) {
                                        ensure_depth_grad_buffers(rendered_depth, depth_stream, false, !value_only_geom);
                                        float* const depth_grad_alpha_ptr =
                                            value_only_geom ? nullptr : depth_loss_grad_alpha_.ptr<float>();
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
                                        geosun::splat::core::pin_operands({&rendered_depth, &rendered_alpha, &target_depth});

                                        if (depth_anchor->metric_exact) {
                                            // Metric-depth-supervised runs keep depth-dependent regularization active
                                            // through 100%, so ray_depth must stay skipped across the entire run
                                            // (matching MRNF::sync_ray_depth's deferred-allocation contract).
                                            if (depth_weight_now > 0.0f)
                                                strategy_->get_optimizer().skip_ray_depth_step();
                                            constexpr float kPi = 3.14159265358979323846f;
                                            constexpr float kMetricDepthFloor = 0.05f;
                                            const float metric_decay =
                                                (depth_progress < 0.70f)
                                                    ? (kMetricDepthFloor +
                                                       (1.0f - kMetricDepthFloor) * 0.5f *
                                                           (1.0f + std::cos(kPi * (depth_progress / 0.70f))))
                                                    : kMetricDepthFloor;
                                            if (metric_decay > 0.0f) {
                                                const bool use_median_sup =
                                                    gsplat_ctx && normal_supervision_started &&
                                                    output.median_depth.is_valid() && output.median_depth.numel() > 0;
                                                geosun::splat::core::Tensor median_depth_tensor;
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
                                                        median_depth_grad_ = geosun::splat::core::Tensor::empty(
                                                            rendered_depth.shape(), geosun::splat::core::Device::CUDA);
                                                    }
                                                    median_depth_grad_.set_stream(depth_stream);
                                                    geosun::splat::core::pin_operands({&median_depth_tensor, &median_depth_grad_});
                                                    median_depth_ptr = median_depth_tensor.ptr<float>();
                                                    median_grad_ptr = median_depth_grad_.ptr<float>();
                                                    median_grad_active = true;
                                                    tile_grad_median_depth = median_depth_grad_;
                                                }
                                                const float w_expected = 0.10f * step_params.depth_loss_weight * metric_decay;
                                                const float w_grad = 0.08f * step_params.depth_loss_weight * metric_decay;
                                                const float w_median =
                                                    use_median_sup
                                                        ? (0.08f * step_params.depth_loss_weight * metric_decay)
                                                        : 0.0f;
                                                const float* const metric_pixel_weight =
                                                    normal_weight_ptr_on_stream(depth_stream);
                                                geosun::splat::training::kernels::launch_metric_depth_loss(
                                                    rendered_depth.ptr<float>(),
                                                    rendered_alpha.ptr<float>(),
                                                    median_depth_ptr,
                                                    target_depth.ptr<float>(),
                                                    depth_loss_grad_.ptr<float>(),
                                                    depth_grad_alpha_ptr,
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
                                                tile_loss = tile_loss + depth_loss_scalar_;
                                                accum_term(loss_breakdown.depth, depth_loss_scalar_);
                                            } else {
                                                depth_grad_buffers_active = false;
                                            }
                                        } else {
                                            const float* const depth_pixel_weight =
                                                normal_weight_ptr_on_stream(depth_stream);
                                            geosun::splat::training::kernels::launch_depth_loss(
                                                rendered_depth.ptr<float>(),
                                                rendered_alpha.ptr<float>(),
                                                target_depth.ptr<float>(),
                                                depth_loss_grad_.ptr<float>(),
                                                depth_grad_alpha_ptr,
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
                                            tile_loss = tile_loss + depth_loss_scalar_;
                                            accum_term(loss_breakdown.depth, depth_loss_scalar_);
                                            // Rendered against an external depth target, the loss changes along the
                                            // ray-depth coordinate: this step leaves the coordinate alone.
                                            if (depth_weight_now > 0.0f)
                                                strategy_->get_optimizer().skip_ray_depth_step();
                                        }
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
                            gsplat_lfs::GutProfScope prof_norm(
                                gsplat_lfs::GutProfStage::LossNormal, geosun::splat::core::getCurrentCUDAStream());

                            geosun::splat::core::Tensor target_normal;
                            bool normal_own_size = false;
                            if (pipelined_normal_.is_valid() && pipelined_normal_.numel() > 0) {
                                target_normal = pipelined_normal_;
                                normal_own_size = pipelined_normal_own_size_;
                            } else if (cam->has_normal()) {
                                target_normal = cam->load_and_get_normal(
                                    params_.dataset.resize_factor,
                                    params_.dataset.max_width,
                                    geosun::splat::core::Camera::NormalPriorDecode{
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
                                if (fit) {
                                    if (target_normal.device() != geosun::splat::core::Device::CUDA)
                                        target_normal = target_normal.cuda();
                                    if (!target_normal.is_contiguous())
                                        target_normal = target_normal.contiguous();
                                    target_normal = fit->follow(target_normal, true);
                                }
                                geosun::splat::core::Tensor rendered_normal = output.normal;
                                if (!rendered_normal.is_contiguous()) {
                                    rendered_normal = rendered_normal.contiguous();
                                }

                                geosun::splat::core::Tensor rendered_alpha = output.alpha;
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
                                    target_normal = geosun::splat::core::fit_normal_prior(
                                        target_normal, pipelined_prior_target_height_, pipelined_prior_target_width_,
                                        render_h, render_w, normal_stream);
                                } else if (target_normal.ndim() == 3 &&
                                           (target_normal.shape()[1] != rendered_normal.shape()[1] ||
                                            target_normal.shape()[2] != rendered_normal.shape()[2])) {
                                    target_normal = geosun::splat::core::fit_normal_prior(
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
                                    if (!normal_prior_world_space_ && cam->rolling_shutter().has_value()) {
                                        const auto& rs = *cam->rolling_shutter();
                                        const float rs_rot_sq =
                                            rs.rotation[0] * rs.rotation[0] +
                                            rs.rotation[1] * rs.rotation[1] +
                                            rs.rotation[2] * rs.rotation[2];
                                        if (rs_rot_sq > 1.0e-12f) {
                                            if (!normal_derotated_buf_.is_valid() ||
                                                normal_derotated_buf_.shape() != target_normal.shape() ||
                                                normal_derotated_buf_.dtype() != geosun::splat::core::DataType::Float32 ||
                                                normal_derotated_buf_.device() != geosun::splat::core::Device::CUDA) {
                                                normal_derotated_buf_ = geosun::splat::core::Tensor::empty(
                                                    target_normal.shape(), geosun::splat::core::Device::CUDA,
                                                    geosun::splat::core::DataType::Float32);
                                            }
                                            target_normal.sync_to_stream(normal_stream);
                                            normal_derotated_buf_.set_stream(normal_stream);
                                            const int full_extent = rs.readout_rows
                                                                        ? std::max(render_h, cam->image_height())
                                                                        : std::max(render_w, cam->image_width());
                                            const int tile_offset =
                                                gsplat_ctx
                                                    ? (rs.readout_rows ? gsplat_ctx->render_tile_y_offset
                                                                       : gsplat_ctx->render_tile_x_offset)
                                                    : 0;
                                            geosun::splat::core::pin_operands({&target_normal, &normal_derotated_buf_});
                                            geosun::splat::training::kernels::launch_derotate_rolling_shutter_normals(
                                                target_normal.ptr<float>(),
                                                normal_derotated_buf_.ptr<float>(),
                                                render_w,
                                                render_h,
                                                rs.rotation[0],
                                                rs.rotation[1],
                                                rs.rotation[2],
                                                rs.readout_rows,
                                                full_extent,
                                                tile_offset,
                                                normal_stream);
                                            target_normal = normal_derotated_buf_;
                                        }
                                    }
                                    adapted_target_normal = target_normal;
                                    const size_t num_normal_pixels =
                                        static_cast<size_t>(render_h) * static_cast<size_t>(render_w);
                                    const float* const normal_pixel_weight =
                                        normal_weight_ptr_on_stream(normal_stream);

                                    if (normal_loss_weight_now > 0.0f) {
                                        const size_t normal_partials =
                                            geosun::splat::training::kernels::normal_loss_partial_count(num_normal_pixels);

                                        if (!normal_loss_scalar_.is_valid()) {
                                            normal_loss_scalar_ = geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);
                                        }
                                        normal_loss_scalar_.set_stream(normal_stream);
                                        if (!normal_loss_grad_.is_valid() ||
                                            normal_loss_grad_.shape() != rendered_normal.shape()) {
                                            normal_loss_grad_ = geosun::splat::core::Tensor::empty(rendered_normal.shape(), geosun::splat::core::Device::CUDA);
                                        }
                                        normal_loss_grad_.set_stream(normal_stream);
                                        const geosun::splat::core::TensorShape normal_alpha_shape{
                                            static_cast<size_t>(render_h), static_cast<size_t>(render_w)};
                                        bool accumulate_normal_alpha = false;
                                        geosun::splat::core::Tensor normal_alpha_target;
                                        if (!value_only_geom) {
                                            if (tile_grad_alpha.is_valid() && tile_grad_alpha.numel() > 0 &&
                                                tile_grad_alpha.device() == geosun::splat::core::Device::CUDA &&
                                                tile_grad_alpha.dtype() == geosun::splat::core::DataType::Float32) {
                                                geosun::splat::core::Tensor existing =
                                                    (tile_grad_alpha.ndim() == 3 && tile_grad_alpha.shape()[0] == 1)
                                                        ? tile_grad_alpha.squeeze(0)
                                                        : tile_grad_alpha;
                                                if (existing.shape() == normal_alpha_shape) {
                                                    if (!existing.is_contiguous()) {
                                                        existing = existing.contiguous();
                                                    }
                                                    existing.sync_to_stream(normal_stream);
                                                    existing.set_stream(normal_stream);
                                                    tile_grad_alpha = existing;
                                                    normal_alpha_target = existing;
                                                    accumulate_normal_alpha = true;
                                                }
                                            }
                                            if (!accumulate_normal_alpha) {
                                                if (!normal_loss_grad_alpha_.is_valid() ||
                                                    normal_loss_grad_alpha_.shape() != normal_alpha_shape) {
                                                    normal_loss_grad_alpha_ = geosun::splat::core::Tensor::empty(
                                                        normal_alpha_shape, geosun::splat::core::Device::CUDA);
                                                }
                                                normal_loss_grad_alpha_.set_stream(normal_stream);
                                                normal_alpha_target = normal_loss_grad_alpha_;
                                            }
                                        }
                                        if (!normal_prior_.is_valid() ||
                                            normal_prior_.shape() != rendered_normal.shape()) {
                                            normal_prior_ = geosun::splat::core::Tensor::empty(rendered_normal.shape(), geosun::splat::core::Device::CUDA);
                                        }
                                        normal_prior_.set_stream(normal_stream);
                                        if (!normal_loss_partials_.is_valid() ||
                                            normal_loss_partials_.shape()[0] != normal_partials) {
                                            normal_loss_partials_ = geosun::splat::core::Tensor::empty({normal_partials}, geosun::splat::core::Device::CUDA);
                                        }
                                        normal_loss_partials_.set_stream(normal_stream);

                                        const uint8_t* normal_mask_u8 = nullptr;
                                        const float* normal_mask_f32 = nullptr;
                                        bool normal_mask_is_band = false;
                                        geosun::splat::core::Tensor normal_mask_contig;
                                        if (use_mask &&
                                            step_params.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore &&
                                            mask_tile.is_valid() && mask_tile.numel() > 0 &&
                                            mask_tile.device() == geosun::splat::core::Device::CUDA) {
                                            geosun::splat::core::Tensor m2d =
                                                (mask_tile.ndim() == 3 && mask_tile.shape()[0] == 1)
                                                    ? mask_tile.squeeze(0)
                                                    : mask_tile;
                                            if (m2d.ndim() == 2 &&
                                                static_cast<int>(m2d.shape()[0]) == render_h &&
                                                static_cast<int>(m2d.shape()[1]) == render_w) {
                                                normal_mask_contig = m2d.is_contiguous() ? m2d : m2d.contiguous();
                                                normal_mask_contig.sync_to_stream(normal_stream);
                                                geosun::splat::core::pin_operands({&normal_mask_contig});
                                                if (normal_mask_contig.dtype() == geosun::splat::core::DataType::Float32) {
                                                    normal_mask_f32 = normal_mask_contig.ptr<float>();
                                                    normal_mask_is_band = true;
                                                } else if (normal_mask_contig.dtype() == geosun::splat::core::DataType::UInt8) {
                                                    normal_mask_u8 = normal_mask_contig.ptr<uint8_t>();
                                                    normal_mask_is_band = true;
                                                }
                                            }
                                        }

                                        if (value_only_geom) {
                                            geosun::splat::core::pin_operands({&rendered_normal, &rendered_alpha, &target_normal});
                                        } else {
                                            geosun::splat::core::pin_operands({&rendered_normal, &rendered_alpha, &target_normal, &normal_alpha_target});
                                        }
                                        geosun::splat::training::kernels::launch_normal_loss(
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
                                            nullptr,
                                            normal_mask_u8,
                                            normal_mask_f32,
                                            normal_mask_is_band,
                                            normal_prior_.ptr<float>(),
                                            value_only_geom ? nullptr : normal_alpha_target.ptr<float>(),
                                            value_only_geom ? false : accumulate_normal_alpha);
                                        tile_grad_normal = normal_loss_grad_;
                                        tile_normal_prior = normal_prior_;
                                        if (!value_only_geom && !accumulate_normal_alpha) {
                                            tile_grad_alpha = normal_loss_grad_alpha_;
                                        }
                                        // Under value_only_geometry_grad, omit BOTH the quotient-rule counter-term
                                        // -(g_n . n_bar) in tile_grad_alpha AND the matching +(n_i * T - buf_n * ra) . g_n
                                        // term in rasterizer backward so d(L_normal)/d(alpha_i) == 0 identically.
                                        couple_normal_alpha = !value_only_geom;
                                        tile_loss = tile_loss + normal_loss_scalar_;
                                        accum_term(loss_breakdown.normal, normal_loss_scalar_);
                                    }
                                } else {
                                    LOG_WARN("Skipping normal loss for '{}': rendered normal shape and target normal shape differ",
                                             cam->image_name());
                                }
                            }
                        }

                        if (value_only_geom && depth_grad_buffers_active) {
                            tile_grad_depth_value_only = depth_loss_grad_;
                        }

                        // Pure physical empty-ray free-space constraint from verified 3x3 all-valid LAS depth:
                        // active from grid_start (when exposure correction is enabled) so floaters are cleared
                        // before and throughout MRNF densification, decoupled from normal_start_fraction.
                        constexpr float kFreeSpaceStartFraction = 0.08f;
                        constexpr float kFreeSpaceWeight = 0.05f;
                        const int default_free_space_start = static_cast<int>(
                            kFreeSpaceStartFraction *
                            static_cast<float>(std::max(1, step_params.resolved_total_iterations())));
                        const int free_space_start_iter =
                            (step_params.use_exposure_correction && step_params.exposure_correction_grid_start_iter >= 0)
                                ? std::min(default_free_space_start, step_params.exposure_correction_grid_start_iter)
                                : default_free_space_start;
                        const bool metric_depth_fs_eligible =
                            step_params.use_depth_loss && step_params.depth_loss_weight > 0.0f &&
                            active_depth_anchor && active_depth_anchor->metric_exact &&
                            adapted_target_depth.is_valid() && adapted_target_depth.ndim() == 2 &&
                            adapted_target_depth.numel() > 0;
                        const bool ext_fs_eligible =
                            gsplat_ctx && gsplat_ctx->channels != 3u &&
                            cropbox_ && !cropbox_->inverse && mask_solid_band_authored_ &&
                            use_mask &&
                            step_params.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore &&
                            mask_tile.is_valid() && mask_tile.numel() > 0 &&
                            mask_tile.device() == geosun::splat::core::Device::CUDA &&
                            output.width > 0 && output.height > 0;
                        const bool free_space_active =
                            gsplat_ctx && run_gut_gaussian_backward && iter >= free_space_start_iter &&
                            (metric_depth_fs_eligible || ext_fs_eligible);
                        if (free_space_active) {
                            geosun::splat::core::Tensor fs_target_depth;
                            const float* fs_target_ptr = nullptr;
                            int map_w = output.width;
                            int map_h = output.height;
                            cudaStream_t map_stream = output.image.stream();
                            float fs_scale = 1.0f;
                            float fs_shift = 0.0f;
                            if (metric_depth_fs_eligible) {
                                fs_target_depth = adapted_target_depth.is_contiguous()
                                                      ? adapted_target_depth
                                                      : adapted_target_depth.contiguous();
                                map_stream = fs_target_depth.stream();
                                map_w = static_cast<int>(fs_target_depth.shape()[1]);
                                map_h = static_cast<int>(fs_target_depth.shape()[0]);
                                fs_target_ptr = fs_target_depth.ptr<float>();
                                fs_scale = active_depth_anchor->scale;
                                fs_shift = active_depth_anchor->shift;
                            }
                            const geosun::splat::core::TensorShape map_shape{
                                static_cast<size_t>(map_h), static_cast<size_t>(map_w)};
                            const float* const map_pixel_weight = normal_weight_ptr_on_stream(map_stream);

                            geosun::splat::training::kernels::ExteriorFreeSpaceConfig ext_fs_cfg{};
                            const geosun::splat::training::kernels::ExteriorFreeSpaceConfig* ext_fs_ptr = nullptr;
                            geosun::splat::core::Tensor ext_mask_contig;
                            geosun::splat::core::Tensor ext_struct_contig;
                            if (ext_fs_eligible) {
                                geosun::splat::core::Tensor m2d =
                                    (mask_tile.ndim() == 3 && mask_tile.shape()[0] == 1)
                                        ? mask_tile.squeeze(0)
                                        : mask_tile;
                                if (m2d.ndim() == 2 && m2d.shape() == map_shape) {
                                    ext_mask_contig = m2d.is_contiguous() ? m2d : m2d.contiguous();
                                    ext_mask_contig.sync_to_stream(map_stream);
                                    if (ext_mask_contig.dtype() == geosun::splat::core::DataType::UInt8 ||
                                        ext_mask_contig.dtype() == geosun::splat::core::DataType::Bool) {
                                        ext_fs_cfg.mask_u8 = ext_mask_contig.ptr<uint8_t>();
                                    } else if (ext_mask_contig.dtype() == geosun::splat::core::DataType::Float32) {
                                        ext_fs_cfg.mask_f32 = ext_mask_contig.ptr<float>();
                                    }
                                    if (ext_fs_cfg.mask_u8 != nullptr || ext_fs_cfg.mask_f32 != nullptr) {
                                        cam->sync_pose_to_stream(map_stream);
                                        ext_fs_cfg.world_to_camera = cam->world_view_transform_ptr();
                                        ext_fs_cfg.camera_position = cam->cam_position_ptr();
                                        const glm::mat4& w2b = cropbox_->world_to_cropbox;
                                        for (int r = 0; r < 3; ++r) {
                                            ext_fs_cfg.world_to_cropbox_rows[r * 4 + 0] = w2b[0][r];
                                            ext_fs_cfg.world_to_cropbox_rows[r * 4 + 1] = w2b[1][r];
                                            ext_fs_cfg.world_to_cropbox_rows[r * 4 + 2] = w2b[2][r];
                                            ext_fs_cfg.world_to_cropbox_rows[r * 4 + 3] = w2b[3][r];
                                        }
                                        ext_fs_cfg.crop_min[0] = cropbox_->min.x;
                                        ext_fs_cfg.crop_min[1] = cropbox_->min.y;
                                        ext_fs_cfg.crop_min[2] = cropbox_->min.z;
                                        ext_fs_cfg.crop_max[0] = cropbox_->max.x;
                                        ext_fs_cfg.crop_max[1] = cropbox_->max.y;
                                        ext_fs_cfg.crop_max[2] = cropbox_->max.z;
                                        const auto [fx, fy, cx, cy] = cam->get_intrinsics();
                                        ext_fs_cfg.fx = fx;
                                        ext_fs_cfg.fy = fy;
                                        ext_fs_cfg.cx = cx - static_cast<float>(gsplat_ctx->render_tile_x_offset);
                                        ext_fs_cfg.cy = cy - static_cast<float>(gsplat_ctx->render_tile_y_offset);
                                        const bool need_non_pinhole_rays =
                                            (gsplat_ctx->camera_model != ::CameraModelType::PINHOLE ||
                                             gsplat_ctx->radial_ptr || gsplat_ctx->tangential_ptr ||
                                             gsplat_ctx->thin_prism_ptr);
                                        bool rays_ok = true;
                                        if (need_non_pinhole_rays) {
                                            const geosun::splat::core::TensorShape rays_shape{
                                                static_cast<size_t>(map_h), static_cast<size_t>(map_w), 3};
                                            if (gsplat_ctx->camera_rays.is_valid() &&
                                                gsplat_ctx->camera_rays.shape() == rays_shape) {
                                                gsplat_ctx->camera_rays.sync_to_stream(map_stream);
                                                ext_fs_cfg.camera_rays = gsplat_ctx->camera_rays.ptr<float>();
                                            } else if (gsplat_ctx->render_tile_x_offset == 0 &&
                                                       gsplat_ctx->render_tile_y_offset == 0) {
                                                if (!roi_camera_rays_.is_valid() ||
                                                    roi_camera_rays_.shape() != rays_shape) {
                                                    roi_camera_rays_ = geosun::splat::core::Tensor::empty(
                                                        rays_shape, geosun::splat::core::Device::CUDA);
                                                }
                                                roi_camera_rays_.sync_to_stream(map_stream);
                                                gsplat_lfs::geometry_camera_rays(
                                                    roi_camera_rays_.ptr<float>(), map_w, map_h,
                                                    gsplat_ctx->K_ptr, gsplat_ctx->camera_model,
                                                    gsplat_ctx->radial_ptr, gsplat_ctx->tangential_ptr,
                                                    gsplat_ctx->thin_prism_ptr, map_stream);
                                                roi_camera_rays_.set_stream(map_stream);
                                                ext_fs_cfg.camera_rays = roi_camera_rays_.ptr<float>();
                                            } else {
                                                rays_ok = false;
                                            }
                                        }
                                        if (rays_ok) {
                                            const float struct_w =
                                                std::max(params_.optimization.densify_structure_weight, 1.0f);
                                            geosun::splat::core::Tensor s2d =
                                                fit ? corrected_structure
                                                    : get_thin_structure_map(
                                                          cam->uid(), stable_gt, struct_w, mask_tile);
                                            if (s2d.is_valid() && s2d.shape() == map_shape &&
                                                s2d.device() == geosun::splat::core::Device::CUDA) {
                                                ext_struct_contig = s2d.is_contiguous() ? s2d : s2d.contiguous();
                                                ext_struct_contig.sync_to_stream(map_stream);
                                                if (ext_struct_contig.dtype() == geosun::splat::core::DataType::UInt8) {
                                                    ext_fs_cfg.thin_struct_u8 = ext_struct_contig.ptr<uint8_t>();
                                                } else if (ext_struct_contig.dtype() ==
                                                           geosun::splat::core::DataType::Float32) {
                                                    ext_fs_cfg.thin_struct_f32 = ext_struct_contig.ptr<float>();
                                                }
                                            }
                                            ext_fs_ptr = &ext_fs_cfg;
                                        }
                                    }
                                }
                            }

                            if (fs_target_ptr != nullptr || ext_fs_ptr != nullptr) {
                                if (!free_space_limit_.is_valid() || free_space_limit_.shape() != map_shape) {
                                    free_space_limit_ = geosun::splat::core::Tensor::empty(
                                        map_shape, geosun::splat::core::Device::CUDA);
                                }
                                free_space_limit_.set_stream(map_stream);
                                if (!free_space_weight_.is_valid() || free_space_weight_.shape() != map_shape) {
                                    free_space_weight_ = geosun::splat::core::Tensor::empty(
                                        map_shape, geosun::splat::core::Device::CUDA);
                                }
                                free_space_weight_.set_stream(map_stream);
                                if (fs_target_depth.is_valid()) {
                                    geosun::splat::core::pin_operands(
                                        {&fs_target_depth, &free_space_limit_, &free_space_weight_});
                                } else {
                                    geosun::splat::core::pin_operands({&free_space_limit_, &free_space_weight_});
                                }
                                if (ext_mask_contig.is_valid()) {
                                    geosun::splat::core::pin_operands({&ext_mask_contig});
                                }
                                if (ext_struct_contig.is_valid()) {
                                    geosun::splat::core::pin_operands({&ext_struct_contig});
                                }
                                geosun::splat::training::kernels::launch_build_free_space_map(
                                    fs_target_ptr,
                                    map_w,
                                    map_h,
                                    fs_scale,
                                    fs_shift,
                                    kFreeSpaceWeight,
                                    free_space_limit_.ptr<float>(),
                                    free_space_weight_.ptr<float>(),
                                    map_stream,
                                    map_pixel_weight,
                                    (fs_target_ptr != nullptr && active_depth_ray_grid)
                                        ? &*active_depth_ray_grid
                                        : nullptr,
                                    ext_fs_ptr);
                                tile_free_space_limit = free_space_limit_;
                                tile_free_space_weight = free_space_weight_;
                            }

                            if (iter >= default_free_space_start &&
                                fs_target_ptr != nullptr && output.depth.is_valid() && output.alpha.is_valid()) {
                                constexpr float kSolidSurfaceGuardWeight = 0.35f;
                                auto ss_depth_2d = output.depth.squeeze(0).contiguous();
                                auto ss_alpha_2d = output.alpha.squeeze(0).contiguous();
                                ss_depth_2d.sync_to_stream(map_stream);
                                ss_alpha_2d.sync_to_stream(map_stream);
                                geosun::splat::core::Tensor ss_med_2d;
                                const float* ss_med_ptr = nullptr;
                                if (output.median_depth.is_valid() && output.median_depth.numel() > 0) {
                                    ss_med_2d = output.median_depth.squeeze(0).contiguous();
                                    if (ss_med_2d.shape() == map_shape) {
                                        ss_med_2d.sync_to_stream(map_stream);
                                        ss_med_ptr = ss_med_2d.ptr<float>();
                                    }
                                }
                                geosun::splat::core::Tensor ss_mask_contig;
                                const uint8_t* ss_mask_u8 = nullptr;
                                const float* ss_mask_f32 = nullptr;
                                const bool ss_seg_ign =
                                    use_mask &&
                                    step_params.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore;
                                const bool ss_ign_only =
                                    use_mask &&
                                    step_params.mask_mode == geosun::splat::core::param::MaskMode::Ignore;
                                if ((ss_seg_ign || ss_ign_only) && mask_tile.is_valid() && mask_tile.numel() > 0) {
                                    geosun::splat::core::Tensor m2d =
                                        (mask_tile.ndim() == 3 && mask_tile.shape()[0] == 1)
                                            ? mask_tile.squeeze(0)
                                            : mask_tile;
                                    if (m2d.ndim() == 2 && m2d.shape() == map_shape &&
                                        m2d.device() == geosun::splat::core::Device::CUDA) {
                                        ss_mask_contig = m2d.is_contiguous() ? m2d : m2d.contiguous();
                                        ss_mask_contig.sync_to_stream(map_stream);
                                        if (ss_mask_contig.dtype() == geosun::splat::core::DataType::UInt8 ||
                                            ss_mask_contig.dtype() == geosun::splat::core::DataType::Bool) {
                                            ss_mask_u8 = ss_mask_contig.ptr<uint8_t>();
                                        } else if (ss_mask_contig.dtype() ==
                                                   geosun::splat::core::DataType::Float32) {
                                            ss_mask_f32 = ss_mask_contig.ptr<float>();
                                        }
                                    }
                                }
                                if (ss_depth_2d.shape() == map_shape && ss_alpha_2d.shape() == map_shape) {
                                    if (!solid_surface_depth_.is_valid() || solid_surface_depth_.shape() != map_shape) {
                                        solid_surface_depth_ = geosun::splat::core::Tensor::empty(
                                            map_shape, geosun::splat::core::Device::CUDA);
                                    }
                                    solid_surface_depth_.set_stream(map_stream);
                                    if (!solid_surface_weight_.is_valid() || solid_surface_weight_.shape() != map_shape) {
                                        solid_surface_weight_ = geosun::splat::core::Tensor::empty(
                                            map_shape, geosun::splat::core::Device::CUDA);
                                    }
                                    solid_surface_weight_.set_stream(map_stream);
                                    geosun::splat::core::pin_operands(
                                        {&fs_target_depth, &ss_depth_2d, &ss_alpha_2d,
                                         &solid_surface_depth_, &solid_surface_weight_});
                                    if (ss_med_ptr != nullptr) {
                                        geosun::splat::core::pin_operands({&ss_med_2d});
                                    }
                                    if (ss_mask_contig.is_valid()) {
                                        geosun::splat::core::pin_operands({&ss_mask_contig});
                                    }
                                    geosun::splat::training::kernels::launch_build_solid_surface_guard_map(
                                        fs_target_ptr,
                                        ss_depth_2d.ptr<float>(),
                                        ss_alpha_2d.ptr<float>(),
                                        ss_med_ptr,
                                        map_w,
                                        map_h,
                                        fs_scale,
                                        fs_shift,
                                        kSolidSurfaceGuardWeight,
                                        solid_surface_depth_.ptr<float>(),
                                        solid_surface_weight_.ptr<float>(),
                                        map_stream,
                                        map_pixel_weight,
                                        active_depth_ray_grid ? &*active_depth_ray_grid : nullptr,
                                        ss_mask_u8,
                                        ss_mask_f32,
                                        ss_seg_ign,
                                        ss_ign_only);
                                    tile_solid_surface_depth = solid_surface_depth_;
                                    tile_solid_surface_weight = solid_surface_weight_;
                                }
                            }
                        }

                        if (run_gut_gaussian_backward && gsplat_ctx && normal_supervision_started &&
                            step_params.depth_distortion_weight > 0.0f &&
                            output.depth_sq.is_valid() && output.depth_sq.numel() > 0) {
                            gsplat_lfs::GutProfScope prof_dist(
                                gsplat_lfs::GutProfStage::LossDistort, geosun::splat::core::getCurrentCUDAStream());
                            geosun::splat::core::Tensor rendered_depth = output.depth.squeeze(0).contiguous();
                            geosun::splat::core::Tensor rendered_depth_sq = output.depth_sq.squeeze(0).contiguous();
                            geosun::splat::core::Tensor rendered_alpha = output.alpha.squeeze(0).contiguous();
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

                            geosun::splat::core::Tensor median_depth_tensor;
                            const float* median_depth_ptr = nullptr;
                            if (output.median_depth.is_valid() && output.median_depth.numel() > 0) {
                                median_depth_tensor = output.median_depth;
                                if (median_depth_tensor.ndim() == 3 && median_depth_tensor.shape()[0] == 1) {
                                    median_depth_tensor = median_depth_tensor.squeeze(0);
                                }
                                if (median_depth_tensor.shape() == rendered_depth.shape()) {
                                    if (!median_depth_tensor.is_contiguous()) {
                                        median_depth_tensor = median_depth_tensor.contiguous();
                                    }
                                    median_depth_tensor.sync_to_stream(distortion_stream);
                                    median_depth_ptr = median_depth_tensor.ptr<float>();
                                } else {
                                    median_depth_tensor = geosun::splat::core::Tensor{};
                                }
                            }

                            if (ramp_dist > 0.0f) {
                                float* dist_s1_grad_ptr = nullptr;
                                float* dist_alpha_grad_ptr = nullptr;
                                bool dist_overwrite_s1 = false;
                                bool dist_overwrite_alpha = false;
                                geosun::splat::core::Tensor dist_alpha_target;
                                if (value_only_geom) {
                                    if (!depth_distortion_s1_grad_.is_valid() ||
                                        depth_distortion_s1_grad_.shape() != rendered_depth.shape()) {
                                        depth_distortion_s1_grad_ = geosun::splat::core::Tensor::empty(
                                            rendered_depth.shape(), geosun::splat::core::Device::CUDA);
                                    }
                                    depth_distortion_s1_grad_.set_stream(distortion_stream);
                                    dist_s1_grad_ptr = depth_distortion_s1_grad_.ptr<float>();
                                    dist_overwrite_s1 = true;

                                    bool reuse_tile_alpha = false;
                                    if (tile_grad_alpha.is_valid() && tile_grad_alpha.numel() > 0 &&
                                        tile_grad_alpha.device() == geosun::splat::core::Device::CUDA &&
                                        tile_grad_alpha.dtype() == geosun::splat::core::DataType::Float32) {
                                        geosun::splat::core::Tensor existing =
                                            (tile_grad_alpha.ndim() == 3 && tile_grad_alpha.shape()[0] == 1)
                                                ? tile_grad_alpha.squeeze(0)
                                                : tile_grad_alpha;
                                        if (existing.shape() == rendered_depth.shape()) {
                                            if (!existing.is_contiguous()) {
                                                existing = existing.contiguous();
                                            }
                                            existing.sync_to_stream(distortion_stream);
                                            existing.set_stream(distortion_stream);
                                            tile_grad_alpha = existing;
                                            dist_alpha_target = existing;
                                            dist_alpha_grad_ptr = existing.ptr<float>();
                                            dist_overwrite_alpha = false;
                                            reuse_tile_alpha = true;
                                        }
                                    }
                                    if (!reuse_tile_alpha) {
                                        if (!depth_loss_grad_alpha_.is_valid() ||
                                            depth_loss_grad_alpha_.shape() != rendered_depth.shape()) {
                                            depth_loss_grad_alpha_ = geosun::splat::core::Tensor::empty(
                                                rendered_depth.shape(), geosun::splat::core::Device::CUDA);
                                        }
                                        depth_loss_grad_alpha_.set_stream(distortion_stream);
                                        dist_alpha_target = depth_loss_grad_alpha_;
                                        dist_alpha_grad_ptr = depth_loss_grad_alpha_.ptr<float>();
                                        dist_overwrite_alpha = true;
                                        tile_grad_alpha = depth_loss_grad_alpha_;
                                    }
                                    geosun::splat::core::pin_operands({&depth_distortion_s1_grad_, &dist_alpha_target});
                                    distortion_grad_buffers_active = true;
                                } else {
                                    const bool first_write = !depth_grad_buffers_active;
                                    ensure_depth_grad_buffers(rendered_depth, distortion_stream, false, true);
                                    dist_s1_grad_ptr = depth_loss_grad_.ptr<float>();
                                    dist_alpha_grad_ptr = depth_loss_grad_alpha_.ptr<float>();
                                    dist_overwrite_s1 = first_write;
                                    dist_overwrite_alpha = first_write;
                                }
                                if (!depth_distortion_grad_.is_valid() ||
                                    depth_distortion_grad_.shape() != rendered_depth.shape()) {
                                    depth_distortion_grad_ = geosun::splat::core::Tensor::empty(rendered_depth.shape(), geosun::splat::core::Device::CUDA);
                                }
                                depth_distortion_grad_.set_stream(distortion_stream);

                                float* median_grad_ptr = nullptr;
                                bool dist_overwrite_median = false;
                                if (median_depth_tensor.is_valid()) {
                                    if (!median_depth_grad_.is_valid() ||
                                        median_depth_grad_.shape() != rendered_depth.shape()) {
                                        median_depth_grad_ = geosun::splat::core::Tensor::empty(
                                            rendered_depth.shape(), geosun::splat::core::Device::CUDA);
                                    }
                                    if (!median_grad_active) {
                                        median_depth_grad_.set_stream(distortion_stream);
                                        dist_overwrite_median = true;
                                        median_grad_active = true;
                                        tile_grad_median_depth = median_depth_grad_;
                                    } else {
                                        median_depth_grad_.sync_to_stream(distortion_stream);
                                    }
                                    geosun::splat::core::pin_operands({&median_depth_tensor, &median_depth_grad_});
                                    median_grad_ptr = median_depth_grad_.ptr<float>();
                                }

                                const float* dist_target_ptr = nullptr;
                                float dist_anchor_scale = 0.0f;
                                float dist_anchor_shift = 0.0f;
                                if (active_depth_anchor && active_depth_anchor->metric_exact &&
                                    adapted_target_depth.is_valid() && adapted_target_depth.numel() > 0 &&
                                    adapted_target_depth.shape() == rendered_depth.shape()) {
                                    adapted_target_depth.sync_to_stream(distortion_stream);
                                    geosun::splat::core::pin_operands({&adapted_target_depth});
                                    dist_target_ptr = adapted_target_depth.ptr<float>();
                                    dist_anchor_scale = active_depth_anchor->scale;
                                    dist_anchor_shift = active_depth_anchor->shift;
                                }

                                const auto dist_ray_grid = depth_prior_ray_grid(
                                    *cam, gsplat_ctx->render_tile_x_offset, gsplat_ctx->render_tile_y_offset, true);
                                const bool dist_prior_is_ray_distance =
                                    !dist_ray_grid.has_value() || active_depth_ray_grid.has_value();
                                geosun::splat::core::Tensor dist_rendered_normal;
                                const float* dist_rendered_normal_ptr = nullptr;
                                const float* dist_target_normal_ptr = nullptr;
                                if (output.normal.is_valid() && output.normal.ndim() == 3 &&
                                    output.normal.shape()[0] == 3 &&
                                    static_cast<int>(output.normal.shape()[1]) == dist_h &&
                                    static_cast<int>(output.normal.shape()[2]) == dist_w &&
                                    adapted_target_normal.is_valid() && adapted_target_normal.ndim() == 3 &&
                                    adapted_target_normal.shape()[0] == 3 &&
                                    static_cast<int>(adapted_target_normal.shape()[1]) == dist_h &&
                                    static_cast<int>(adapted_target_normal.shape()[2]) == dist_w) {
                                    dist_rendered_normal =
                                        output.normal.is_contiguous() ? output.normal : output.normal.contiguous();
                                    dist_rendered_normal.sync_to_stream(distortion_stream);
                                    adapted_target_normal.sync_to_stream(distortion_stream);
                                    geosun::splat::core::pin_operands({&dist_rendered_normal, &adapted_target_normal});
                                    dist_rendered_normal_ptr = dist_rendered_normal.ptr<float>();
                                    dist_target_normal_ptr = adapted_target_normal.ptr<float>();
                                }

                                geosun::splat::core::pin_operands({&rendered_depth, &rendered_depth_sq, &rendered_alpha});
                                geosun::splat::training::kernels::launch_depth_distortion_loss(
                                    rendered_depth.ptr<float>(),
                                    rendered_depth_sq.ptr<float>(),
                                    rendered_alpha.ptr<float>(),
                                    dist_s1_grad_ptr,
                                    depth_distortion_grad_.ptr<float>(),
                                    dist_alpha_grad_ptr,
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
                                    dist_rendered_normal_ptr,
                                    dist_target_normal_ptr,
                                    dist_ray_grid ? &*dist_ray_grid : nullptr,
                                    dist_prior_is_ray_distance,
                                    dist_overwrite_s1,
                                    dist_overwrite_alpha,
                                    dist_overwrite_median);
                                tile_grad_depth_sq = depth_distortion_grad_;
                            }
                        }

                        merge_depth_grad_buffers();

                        // 2) Extract error map from workspace's ssim_map
                        bool densify_error_post_fused = false;
                        bool densify_error_scale_fused = false;
                        if (use_pixel_error_densification) {
                            gsplat_lfs::GutProfScope prof_err(
                                gsplat_lfs::GutProfStage::LossErrMap, geosun::splat::core::getCurrentCUDAStream());
                            // The blur-tolerant SSIM always fills the decoupled workspaces; its error map is
                            // squared, so well-fit pixels add little and strong structure errors lead, and keeps
                            // its scale across views (no per-view normalization below).
                            const bool blur_tolerant = blur_sigma_ > 0.0f;
                            if (use_ssim_error && step_params.lambda_dssim > 0.0f) {
                                geosun::splat::core::Tensor ssim_map;
                                geosun::splat::core::Tensor cs_map;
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
                                        geosun::splat::core::param::DensifyErrorMap::SsimCs &&
                                    cs_map.is_valid();
                                const geosun::splat::core::Tensor& densify_src = use_cs ? cs_map : ssim_map;
                                const size_t H = densify_src.shape()[2];
                                const size_t W = densify_src.shape()[3];
                                const int C_src = static_cast<int>(densify_src.shape()[1]);
                                const bool can_fuse_densify =
                                    densify_src.is_valid() &&
                                    densify_src.device() == geosun::splat::core::Device::CUDA &&
                                    densify_src.dtype() == geosun::splat::core::DataType::Float32 &&
                                    densify_src.ndim() == 4 && densify_src.shape()[0] == 1 &&
                                    (C_src == 1 || C_src == 3) &&
                                    densify_src.is_contiguous();
                                if (can_fuse_densify) {
                                    const cudaStream_t err_stream =
                                        geosun::splat::core::getCurrentCUDAStream()
                                            ? geosun::splat::core::getCurrentCUDAStream()
                                            : densify_src.stream();
                                    if (C_src == 1) {
                                        tile_error_map = densify_src.reshape({static_cast<int>(H), static_cast<int>(W)});
                                    } else {
                                        if (!densification_error_map_.is_valid() ||
                                            densification_error_map_.shape()[0] != H ||
                                            densification_error_map_.shape()[1] != W) {
                                            densification_error_map_ = core::Tensor::empty(
                                                {static_cast<size_t>(H), static_cast<size_t>(W)},
                                                core::Device::CUDA);
                                        }
                                        tile_error_map = densification_error_map_;
                                    }
                                    densify_src.sync_to_stream(err_stream);
                                    tile_error_map.sync_to_stream(err_stream);

                                    kernels::DensifyErrorMapParams ep{};
                                    ep.ssim_map = densify_src.ptr<float>();
                                    ep.ssim_channels = C_src;
                                    ep.square_error = blur_tolerant;
                                    ep.error_out = tile_error_map.ptr<float>();
                                    ep.H = static_cast<int>(H);
                                    ep.W = static_cast<int>(W);

                                    geosun::splat::core::Tensor mask_2d;
                                    geosun::splat::core::Tensor alpha_2d;
                                    geosun::splat::core::Tensor roi_2d;
                                    geosun::splat::core::Tensor struct_2d;
                                    const bool seg_ign =
                                        use_mask &&
                                        step_params.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore;
                                    const bool ign_only =
                                        use_mask &&
                                        step_params.mask_mode == geosun::splat::core::param::MaskMode::Ignore;
                                    if (seg_ign || ign_only) {
                                        mask_2d = (mask_tile.ndim() == 3 && mask_tile.shape()[0] == 1)
                                                      ? mask_tile.squeeze(0)
                                                      : mask_tile;
                                        if (!mask_2d.is_contiguous())
                                            mask_2d = mask_2d.contiguous();
                                        if (mask_2d.ndim() == 2 && mask_2d.shape() == tile_error_map.shape() &&
                                            mask_2d.device() == geosun::splat::core::Device::CUDA) {
                                            mask_2d.sync_to_stream(err_stream);
                                            ep.mask_segment_and_ignore = seg_ign;
                                            ep.mask_ignore = ign_only;
                                            if (mask_2d.dtype() == geosun::splat::core::DataType::Float32) {
                                                ep.mask_f32 = mask_2d.ptr<float>();
                                            } else if (mask_2d.dtype() == geosun::splat::core::DataType::UInt8 ||
                                                       mask_2d.dtype() == geosun::splat::core::DataType::Bool) {
                                                ep.mask_u8 = mask_2d.ptr<uint8_t>();
                                            }
                                            if (seg_ign &&
                                                step_params.bg_mode == geosun::splat::core::param::BackgroundMode::Skybox &&
                                                step_params.mask_opacity_penalty_weight > 0.0f &&
                                                output.alpha.is_valid()) {
                                                alpha_2d = (output.alpha.ndim() == 3 && output.alpha.shape()[0] == 1)
                                                               ? output.alpha.squeeze(0)
                                                               : output.alpha;
                                                if (!alpha_2d.is_contiguous())
                                                    alpha_2d = alpha_2d.contiguous();
                                                if (alpha_2d.ndim() == 2 && alpha_2d.shape() == tile_error_map.shape() &&
                                                    alpha_2d.dtype() == geosun::splat::core::DataType::Float32) {
                                                    alpha_2d.sync_to_stream(err_stream);
                                                    ep.alpha = alpha_2d.ptr<float>();
                                                    ep.solid_boost = 0.5f;
                                                }
                                            }
                                        }
                                    }
                                    if (obs_weight_valid && obs_weight_map_.is_valid() &&
                                        obs_weight_map_.shape() == tile_error_map.shape() &&
                                        obs_weight_map_.device() == geosun::splat::core::Device::CUDA &&
                                        obs_weight_map_.dtype() == geosun::splat::core::DataType::Float32) {
                                        obs_weight_map_.sync_to_stream(err_stream);
                                        ep.obs_weight = obs_weight_map_.ptr<float>();
                                    }
                                    if (roi_weight.is_valid() && roi_weight.numel() == tile_error_map.numel() &&
                                        roi_weight.device() == geosun::splat::core::Device::CUDA &&
                                        roi_weight.dtype() == geosun::splat::core::DataType::Float32) {
                                        roi_2d = roi_weight.is_contiguous() ? roi_weight : roi_weight.contiguous();
                                        roi_2d.sync_to_stream(err_stream);
                                        ep.roi_weight = roi_2d.ptr<float>();
                                    }
                                    if (params_.optimization.densify_structure_weight > 0.0f) {
                                        struct_2d = fit ? corrected_structure
                                                        : get_thin_structure_map(
                                                              cam->uid(), stable_gt,
                                                              params_.optimization.densify_structure_weight,
                                                              use_mask ? mask_tile : geosun::splat::core::Tensor{});
                                        if (struct_2d.is_valid() && struct_2d.shape() == tile_error_map.shape() &&
                                            struct_2d.device() == geosun::splat::core::Device::CUDA) {
                                            if (!struct_2d.is_contiguous())
                                                struct_2d = struct_2d.contiguous();
                                            struct_2d.sync_to_stream(err_stream);
                                            ep.structure_gain = params_.optimization.densify_structure_weight;
                                            if (struct_2d.dtype() == geosun::splat::core::DataType::UInt8) {
                                                ep.structure_u8 = struct_2d.ptr<uint8_t>();
                                            } else if (struct_2d.dtype() == geosun::splat::core::DataType::Float32) {
                                                ep.structure_f32 = struct_2d.ptr<float>();
                                            }
                                        }
                                    }
                                    if (blur_tolerant && has_blur_weight) {
                                        ep.final_scale = std::clamp(*diffuse_sidecar, 0.0f, 1.0f);
                                        densify_error_scale_fused = true;
                                    }
                                    kernels::launch_build_densification_error_map(ep, err_stream);
                                    tile_error_map.set_stream(err_stream);
                                    densify_error_post_fused = true;
                                } else if (densify_src.shape()[0] == 1 && densify_src.shape()[1] == 1 &&
                                           densify_src.is_contiguous()) {
                                    tile_error_map = densify_src.reshape({static_cast<int>(H), static_cast<int>(W)});
                                    geosun::splat::training::kernels::launch_ssim_to_error_map(densify_src, tile_error_map,
                                                                                     blur_tolerant);
                                } else {
                                    if (!densification_error_map_.is_valid() ||
                                        densification_error_map_.shape()[0] != H ||
                                        densification_error_map_.shape()[1] != W) {
                                        densification_error_map_ = core::Tensor::empty(
                                            {static_cast<size_t>(H), static_cast<size_t>(W)},
                                            core::Device::CUDA);
                                    }
                                    geosun::splat::training::kernels::launch_ssim_to_error_map(
                                        densify_src, densification_error_map_, blur_tolerant);
                                    tile_error_map = densification_error_map_;
                                }
                            } else if (use_ssim_error) {
                                // lambda_dssim == 0 but error-priority densification still needs SSIM error
                                geosun::splat::core::Tensor pred_chw = corrected_image;
                                geosun::splat::core::Tensor gt_chw = gt_tile;
                                if (pred_chw.ndim() == 3 && pred_chw.shape()[2] == 3 &&
                                    gt_chw.ndim() == 3 && gt_chw.shape()[2] == 3) {
                                    pred_chw = pred_chw.permute({2, 0, 1}).contiguous();
                                    gt_chw = gt_chw.permute({2, 0, 1}).contiguous();
                                }
                                const bool use_cs = step_params.densify_error_map ==
                                                    geosun::splat::core::param::DensifyErrorMap::SsimCs;
                                geosun::splat::training::kernels::ssim_error_map_forward(
                                    pred_chw, gt_chw, densification_ssim_workspace_,
                                    densification_error_map_, use_cs);
                                tile_error_map = densification_error_map_;
                            } else {
                                const auto gt_for_error = gt_tile.dtype() == geosun::splat::core::DataType::UInt8
                                                              ? gt_tile.to(geosun::splat::core::DataType::Float32) / 255.0f
                                                              : gt_tile;
                                const geosun::splat::core::Tensor abs_diff = (corrected_image - gt_for_error).abs();
                                if (abs_diff.ndim() == 3 && abs_diff.shape()[0] == 3) {
                                    tile_error_map = abs_diff.mean({0}, false);
                                } else if (abs_diff.ndim() == 3 && abs_diff.shape()[2] == 3) {
                                    tile_error_map = abs_diff.mean({2}, false);
                                } else {
                                    tile_error_map = abs_diff;
                                }
                                tile_error_map = tile_error_map.contiguous();
                            }

                            if (!densify_error_post_fused && obs_weight_valid && obs_weight_map_.is_valid() &&
                                tile_error_map.is_valid() && obs_weight_map_.shape() == tile_error_map.shape()) {
                                tile_error_map.mul_(obs_weight_map_);
                            }

                            if (!densify_error_post_fused && use_mask &&
                                step_params.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore) {
                                // The pipelined loader returns normalized Float32 masks;
                                // Camera masks retain their raw UInt8 band levels.
                                const bool mask_is_byte =
                                    mask_tile.dtype() == geosun::splat::core::DataType::UInt8 ||
                                    mask_tile.dtype() == geosun::splat::core::DataType::Bool;
                                const float keep_min =
                                    mask_is_byte
                                        ? static_cast<float>(geosun::splat::training::kernels::kMaskInBoxKeepByteMin)
                                        : geosun::splat::training::kernels::kMaskInBoxKeepMin;
                                const auto mask_for_error =
                                    mask_tile.gt(keep_min).to(geosun::splat::core::DataType::Float32);
                                tile_error_map.mul_(mask_for_error);

                                if (step_params.bg_mode == geosun::splat::core::param::BackgroundMode::Skybox &&
                                    step_params.mask_opacity_penalty_weight > 0.0f &&
                                    output.alpha.is_valid()) {
                                    geosun::splat::core::Tensor alpha_2d =
                                        (output.alpha.ndim() == 3 && output.alpha.shape()[0] == 1)
                                            ? output.alpha.squeeze(0)
                                            : output.alpha;
                                    geosun::splat::core::Tensor mask_2d =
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
                                        constexpr float kSolidAlphaErrorBoost = 0.5f;
                                        if (mask_2d.dtype() == geosun::splat::core::DataType::Float32) {
                                            geosun::splat::training::kernels::launch_add_solid_alpha_error_f32(
                                                alpha_2d.ptr<float>(), mask_2d.ptr<float>(),
                                                tile_error_map.ptr<float>(),
                                                static_cast<int>(tile_error_map.shape()[0]),
                                                static_cast<int>(tile_error_map.shape()[1]),
                                                kSolidAlphaErrorBoost, err_stream);
                                        } else {
                                            geosun::splat::training::kernels::launch_add_solid_alpha_error_u8(
                                                alpha_2d.ptr<float>(), mask_2d.ptr<uint8_t>(),
                                                tile_error_map.ptr<float>(),
                                                static_cast<int>(tile_error_map.shape()[0]),
                                                static_cast<int>(tile_error_map.shape()[1]),
                                                kSolidAlphaErrorBoost, err_stream);
                                        }
                                    }
                                }
                            }

                            if (!densify_error_post_fused && use_mask &&
                                step_params.mask_mode == geosun::splat::core::param::MaskMode::Ignore) {
                                const auto mask_for_error =
                                    (mask_tile.dtype() == geosun::splat::core::DataType::UInt8 ||
                                     mask_tile.dtype() == geosun::splat::core::DataType::Bool)
                                        ? mask_tile.to(geosun::splat::core::DataType::Float32)
                                        : mask_tile;
                                tile_error_map.mul_(mask_for_error);
                            }
                        }

                        // Growth credit follows the ROI pixel weights, so splats grow where the crop
                        // box is seen, including the background behind it, not where pixels are ignored.
                        if (!densify_error_post_fused && tile_error_map.is_valid() && roi_weight.is_valid() &&
                            tile_error_map.numel() == roi_weight.numel()) {
                            tile_error_map.mul_(roi_weight.reshape(tile_error_map.shape()));
                        }

                        if (!densify_error_post_fused && tile_error_map.is_valid() &&
                            params_.optimization.densify_structure_weight > 0.0f) {
                            const auto structure_map = fit ? corrected_structure : get_thin_structure_map(cam->uid(), stable_gt, params_.optimization.densify_structure_weight, use_mask ? mask_tile : geosun::splat::core::Tensor{});
                            kernels::structure_densification_weight(tile_error_map, structure_map,
                                                                    params_.optimization.densify_structure_weight);
                        }

                        if (tile_error_map.is_valid() && !(blur_sigma_ > 0.0f)) {
                            const auto map_mean = tile_error_map.mean();
                            geosun::splat::core::pin_operands({&tile_error_map, &map_mean});
                            geosun::splat::training::kernels::launch_normalize_by_device_scalar(
                                tile_error_map.ptr<float>(), tile_error_map.numel(),
                                map_mean.ptr<float>(), 1e-6f);
                        }

                        if (!densify_error_scale_fused && tile_error_map.is_valid() && has_blur_weight) {
                            tile_error_map.mul_(std::clamp(*diffuse_sidecar, 0.0f, 1.0f));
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
                        geosun::splat::core::Tensor raster_grad = tile_grad;
                        geosun::splat::core::Tensor grad_scene_total;
                        const bool had_raw_terms = tile_raw_gradient.has_value() || tile_raw_residual.has_value();
                        bool cleared_raw_outside = false;
                        bool obs_weight_applied = false;
                        const bool skybox_uses_grad_scene_total =
                            skybox_learns && skybox_ && bg_image.is_valid() && output.alpha.is_valid() &&
                            !(step_params.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore &&
                              use_mask && mask_tile.is_valid() && gt_tile.is_valid());
                        if (exposure_correction) {
                            gsplat_lfs::GutProfScope prof_abwd(
                                gsplat_lfs::GutProfStage::LossAppearBwd, geosun::splat::core::getCurrentCUDAStream());
                            const bool use_raw_grad = (any_spatial_grid || glare_active) && had_raw_terms;
                            geosun::splat::core::Tensor raw_grad;
                            geosun::splat::core::Tensor raw_grad_precomputed_owner;
                            if (use_raw_grad) {
                                const cudaStream_t raw_stream = geosun::splat::core::getCurrentCUDAStream()
                                                                    ? geosun::splat::core::getCurrentCUDAStream()
                                                                    : output.image.stream();
                                const bool alias_precomputed =
                                    tile_raw_gradient &&
                                    tile_raw_gradient->scale == 1.0f &&
                                    tile_raw_gradient->precomputed.is_valid() &&
                                    tile_raw_gradient->precomputed.device() == geosun::splat::core::Device::CUDA &&
                                    tile_raw_gradient->precomputed.dtype() == geosun::splat::core::DataType::Float32 &&
                                    tile_raw_gradient->precomputed.is_contiguous() &&
                                    tile_raw_gradient->precomputed.numel() == output.image.numel();
                                if (alias_precomputed) {
                                    raw_grad_precomputed_owner = std::move(tile_raw_gradient->precomputed);
                                    raw_grad_precomputed_owner.sync_to_stream(raw_stream);
                                    raw_grad = geosun::splat::core::Tensor::from_blob(
                                        raw_grad_precomputed_owner.data_ptr(),
                                        output.image.shape(),
                                        geosun::splat::core::Device::CUDA,
                                        geosun::splat::core::DataType::Float32,
                                        raw_stream);
                                    tile_raw_gradient.reset();
                                } else {
                                    if (!raw_grad_buf_.is_valid() ||
                                        raw_grad_buf_.device() != geosun::splat::core::Device::CUDA ||
                                        raw_grad_buf_.dtype() != geosun::splat::core::DataType::Float32 ||
                                        raw_grad_buf_.shape() != output.image.shape() ||
                                        !raw_grad_buf_.is_contiguous()) {
                                        raw_grad_buf_ = geosun::splat::core::Tensor::empty(
                                            output.image.shape(), geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
                                    }
                                    raw_grad_buf_.sync_to_stream(raw_stream);
                                    raw_grad_buf_.set_stream(raw_stream);
                                    raw_grad_buf_.zero_();
                                    raw_grad = raw_grad_buf_;
                                    if (tile_raw_gradient) {
                                        geosun::splat::training::kernels::accumulate_decoupled_raw_gradient(*tile_raw_gradient, raw_grad);
                                        tile_raw_gradient.reset();
                                    }
                                }
                                if (tile_raw_residual) {
                                    const auto residual_loss = kernels::gradient_residual_loss_gradient(
                                        tile_raw_residual->raw, tile_raw_residual->target,
                                        tile_raw_residual->pixel_weight, raw_grad,
                                        tile_raw_residual->weight,
                                        gradient_residual_workspace_);
                                    loss_tensor_gpu = loss_tensor_gpu + residual_loss;
                                    if (reported_image_loss.is_valid()) {
                                        reported_image_loss = reported_image_loss + residual_loss;
                                    } else {
                                        accum_term(loss_breakdown.grad_res, residual_loss);
                                    }
                                    tile_raw_residual.reset();
                                }
                                // Zero raw_grad outside the photograph once before PPISP/bilateral backward
                                // (both VJPs are pixel-wise linear, preserving 0 -> 0) instead of clearing both
                                // raster_grad and grad_scene_total after backward.
                                if (fit) {
                                    fit->clear_outside(raw_grad);
                                    raw_grad.set_stream(geosun::splat::core::getCurrentCUDAStream());
                                    cleared_raw_outside = true;
                                }
                                bool fuse_mask_raw_in_ppisp = false;
                                if (raw_loss_input.is_valid()) {
                                    if (ppisp_on && !ppisp_frozen_) {
                                        // raw_loss_input == clamped ppisp_forward(scene_lit): mask raw_grad where
                                        // rgb_after_color is outside (0, 1) directly inside ppisp_backward_dual_in_place.
                                        fuse_mask_raw_in_ppisp = true;
                                        raw_loss_input = {};
                                    } else {
                                        const auto raw_in_contig = raw_loss_input.is_contiguous() ? raw_loss_input : raw_loss_input.contiguous();
                                        const cudaStream_t mask_stream = geosun::splat::core::getCurrentCUDAStream()
                                                                             ? geosun::splat::core::getCurrentCUDAStream()
                                                                             : raw_grad.stream();
                                        raw_in_contig.sync_to_stream(mask_stream);
                                        raw_grad.sync_to_stream(mask_stream);
                                        LFS_ASSERT(raw_grad.is_contiguous() && raw_in_contig.numel() == raw_grad.numel());
                                        kernels::launch_mask_grad_open_unit_interval_inplace(
                                            raw_in_contig.ptr<float>(), raw_grad.ptr<float>(), raw_grad.numel(), mask_stream);
                                        raw_grad.set_stream(mask_stream);
                                        raw_loss_input = {};
                                    }
                                }
                                const int ppisp_full_px =
                                    (ctx.gt_image.is_valid() && ctx.gt_image.ndim() == 3)
                                        ? static_cast<int>(ctx.gt_image.shape()[1] * ctx.gt_image.shape()[2])
                                        : 0;
                                const geosun::splat::core::Tensor& ppisp_fg_alpha =
                                    bg_separate ? alpha_2d_contig : output.alpha;
                                if (ppisp_on) {
                                    nvtxRangePush("ppisp_backward");
                                    if (ppisp_frozen_) {
                                        ppisp_->backward_rgb_only_in_place(
                                            scene_lit, raster_grad, cam->camera_id(), cam->uid(), true);
                                        // In linear_light mode raw_loss_input passed through soft_knee_linear
                                        // (always < 1.0), so the open-unit-interval mask above kept highlights
                                        // active; apply the exact soft_knee derivative via clamp_without_crf=true.
                                        ppisp_->backward_rgb_only_in_place(
                                            scene_lit, raw_grad, cam->camera_id(), cam->uid(),
                                            ppisp_->get_config().linear_light);
                                    } else {
                                        ppisp_->backward_dual_in_place(
                                            scene_lit, raster_grad, raw_grad, cam->camera_id(), cam->uid(), true, false,
                                            /*accum_vignetting=*/false, /*mask_aux_lt_one=*/fuse_mask_raw_in_ppisp,
                                            ppisp_fg_alpha, ppisp_full_px);
                                    }
                                    nvtxRangePop();
                                }
                            }
                            if (ppisp_on && !use_raw_grad) {
                                const int ppisp_full_px =
                                    (ctx.gt_image.is_valid() && ctx.gt_image.ndim() == 3)
                                        ? static_cast<int>(ctx.gt_image.shape()[1] * ctx.gt_image.shape()[2])
                                        : 0;
                                const geosun::splat::core::Tensor& ppisp_fg_alpha =
                                    bg_separate ? alpha_2d_contig : output.alpha;
                                nvtxRangePush("ppisp_backward");
                                if (ppisp_frozen_) {
                                    ppisp_->backward_rgb_only_in_place(
                                        scene_lit, raster_grad, cam->camera_id(), cam->uid(), true);
                                } else {
                                    ppisp_->backward_in_place(
                                        scene_lit, raster_grad, cam->camera_id(), cam->uid(), true,
                                        /*accum_vignetting=*/false, ppisp_fg_alpha, ppisp_full_px);
                                }
                                nvtxRangePop();
                            } else if (!ppisp_on && (any_spatial_grid || glare_active)) {
                                const auto scene_in_contig = scene_lit.is_contiguous() ? scene_lit : scene_lit.contiguous();
                                const cudaStream_t mask_stream = geosun::splat::core::getCurrentCUDAStream()
                                                                     ? geosun::splat::core::getCurrentCUDAStream()
                                                                     : raster_grad.stream();
                                scene_in_contig.sync_to_stream(mask_stream);
                                raster_grad.sync_to_stream(mask_stream);
                                LFS_ASSERT(raster_grad.is_contiguous() && scene_in_contig.numel() == raster_grad.numel());
                                kernels::launch_mask_grad_open_unit_interval_inplace(
                                    scene_in_contig.ptr<float>(), raster_grad.ptr<float>(), raster_grad.numel(), mask_stream);
                                raster_grad.set_stream(mask_stream);
                            }
                            if (glare_active && !camera_veiling_glare_frozen_ && !appearance_settlement_active_) {
                                nvtxRangePush("camera_veiling_glare_backward");
                                camera_veiling_glare_->backward(raster_grad, cam_light_slot);
                                nvtxRangePop();
                            }
                            const bool fuse_bg_bwd_in_pair =
                                bg_separate && bilateral_pair_fused && !skybox_uses_grad_scene_total &&
                                !tile_raw_gradient.has_value() && !tile_raw_residual.has_value();
                            const auto prepare_grad_alpha_and_obs = [&](const cudaStream_t grad_stream,
                                                                        const int rad_h,
                                                                        const int rad_w,
                                                                        geosun::splat::core::Tensor& obs_tensor_out) -> const float* {
                                if (!tile_grad_alpha.is_valid() || tile_grad_alpha.numel() == 0) {
                                    tile_grad_alpha = geosun::splat::core::Tensor::zeros(
                                        {static_cast<size_t>(rad_h), static_cast<size_t>(rad_w)},
                                        geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
                                } else {
                                    if (tile_grad_alpha.ndim() == 3 && tile_grad_alpha.shape()[0] == 1) {
                                        tile_grad_alpha = tile_grad_alpha.squeeze(0);
                                    }
                                    if (!tile_grad_alpha.is_contiguous()) {
                                        tile_grad_alpha = tile_grad_alpha.contiguous();
                                    }
                                }
                                tile_grad_alpha.sync_to_stream(grad_stream);
                                const auto& active_splat_obs =
                                    (splat_obs_weight_valid && splat_obs_weight_map_.is_valid())
                                        ? splat_obs_weight_map_
                                        : obs_weight_map_;
                                const bool active_splat_obs_ok =
                                    (splat_obs_weight_valid || obs_weight_valid) && active_splat_obs.is_valid() &&
                                    active_splat_obs.ndim() == 2 &&
                                    active_splat_obs.shape()[0] == static_cast<size_t>(rad_h) &&
                                    active_splat_obs.shape()[1] == static_cast<size_t>(rad_w) &&
                                    active_splat_obs.device() == geosun::splat::core::Device::CUDA &&
                                    active_splat_obs.dtype() == geosun::splat::core::DataType::Float32;
                                if (active_splat_obs_ok) {
                                    active_splat_obs.sync_to_stream(grad_stream);
                                    obs_tensor_out = active_splat_obs;
                                    return active_splat_obs.ptr<float>();
                                }
                                obs_tensor_out = {};
                                return nullptr;
                            };
                            if (bg_separate && !fuse_bg_bwd_in_pair) {
                                const auto rg_contig = raster_grad.is_contiguous() ? raster_grad : raster_grad.contiguous();
                                const cudaStream_t copy_stream = geosun::splat::core::getCurrentCUDAStream()
                                                                     ? geosun::splat::core::getCurrentCUDAStream()
                                                                     : rg_contig.stream();
                                if (!grad_scene_total_buf_.is_valid() ||
                                    grad_scene_total_buf_.device() != geosun::splat::core::Device::CUDA ||
                                    grad_scene_total_buf_.dtype() != geosun::splat::core::DataType::Float32 ||
                                    grad_scene_total_buf_.shape() != rg_contig.shape() ||
                                    !grad_scene_total_buf_.is_contiguous()) {
                                    grad_scene_total_buf_ = geosun::splat::core::Tensor::empty(
                                        rg_contig.shape(), geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
                                }
                                rg_contig.sync_to_stream(copy_stream);
                                grad_scene_total_buf_.sync_to_stream(copy_stream);
                                if (use_raw_grad && raw_grad.is_contiguous() &&
                                    raw_grad.numel() == rg_contig.numel() &&
                                    raw_grad.dtype() == geosun::splat::core::DataType::Float32) {
                                    raw_grad.sync_to_stream(copy_stream);
                                    kernels::launch_add_two_buffers(
                                        rg_contig.ptr<float>(), raw_grad.ptr<float>(),
                                        grad_scene_total_buf_.ptr<float>(),
                                        static_cast<int64_t>(rg_contig.numel()), copy_stream);
                                    grad_scene_total_buf_.set_stream(copy_stream);
                                    grad_scene_total = grad_scene_total_buf_;
                                } else {
                                    LFS_CUDA_CHECK(cudaMemcpyAsync(
                                        grad_scene_total_buf_.data_ptr(), rg_contig.data_ptr(), rg_contig.bytes(),
                                        cudaMemcpyDeviceToDevice, copy_stream));
                                    grad_scene_total_buf_.set_stream(copy_stream);
                                    grad_scene_total = grad_scene_total_buf_;
                                    if (use_raw_grad) {
                                        grad_scene_total.add_(raw_grad);
                                    }
                                }
                            }
                            bool raw_grad_merged = false;
                            if (bilateral_pair_fused) {
                                nvtxRangePush("bilateral_grid_pair_backward");
                                const bool pair_frozen = camera_light_grid_frozen_ && bilateral_grid_frozen_;
                                if (fuse_bg_bwd_in_pair) {
                                    const cudaStream_t grad_stream = geosun::splat::core::getCurrentCUDAStream()
                                                                         ? geosun::splat::core::getCurrentCUDAStream()
                                                                         : raster_grad.stream();
                                    const int rad_h = static_cast<int>(output.image.shape()[1]);
                                    const int rad_w = static_cast<int>(output.image.shape()[2]);
                                    geosun::splat::core::Tensor obs_tensor;
                                    const float* const obs_w_ptr =
                                        prepare_grad_alpha_and_obs(grad_stream, rad_h, rad_w, obs_tensor);
                                    const bool scale_fg_inline = (obs_w_ptr != nullptr);
                                    if (pair_frozen) {
                                        BilateralGrid::backward_pair_rgb_only_in_place(
                                            *camera_light_grid_, cam_light_slot, global_depth_guide,
                                            *bilateral_grid_, bilat_frame_slot, depth_guide,
                                            fg_base, raster_grad,
                                            use_raw_grad ? raw_grad : geosun::splat::core::Tensor{},
                                            bilat_frame_slot,
                                            bg_tile_contig, obs_tensor, &tile_grad_alpha, scale_fg_inline,
                                            alpha_2d_contig);
                                    } else {
                                        BilateralGrid::backward_pair_in_place(
                                            *camera_light_grid_, cam_light_slot, global_depth_guide,
                                            *bilateral_grid_, bilat_frame_slot, depth_guide,
                                            fg_base, raster_grad,
                                            use_raw_grad ? raw_grad : geosun::splat::core::Tensor{},
                                            bilat_frame_slot,
                                            bg_tile_contig, obs_tensor, &tile_grad_alpha, scale_fg_inline,
                                            alpha_2d_contig);
                                    }
                                    if (use_raw_grad)
                                        raw_grad_merged = true;
                                    if (scale_fg_inline)
                                        obs_weight_applied = true;
                                } else {
                                    geosun::splat::core::Tensor obs_tensor;
                                    geosun::splat::core::Tensor* unpremul_alpha_out = nullptr;
                                    if (bg_separate) {
                                        const cudaStream_t grad_stream = geosun::splat::core::getCurrentCUDAStream()
                                                                             ? geosun::splat::core::getCurrentCUDAStream()
                                                                             : raster_grad.stream();
                                        const int rad_h = static_cast<int>(output.image.shape()[1]);
                                        const int rad_w = static_cast<int>(output.image.shape()[2]);
                                        (void)prepare_grad_alpha_and_obs(grad_stream, rad_h, rad_w, obs_tensor);
                                        unpremul_alpha_out = &tile_grad_alpha;
                                    }
                                    const geosun::splat::core::Tensor aux_arg =
                                        use_raw_grad ? raw_grad : geosun::splat::core::Tensor{};
                                    const geosun::splat::core::Tensor alpha_arg =
                                        bg_separate ? alpha_2d_contig : geosun::splat::core::Tensor{};
                                    if (pair_frozen) {
                                        BilateralGrid::backward_pair_rgb_only_in_place(
                                            *camera_light_grid_, cam_light_slot, global_depth_guide,
                                            *bilateral_grid_, bilat_frame_slot, depth_guide,
                                            fg_base, raster_grad, aux_arg, bilat_frame_slot,
                                            {}, obs_tensor, unpremul_alpha_out, false, alpha_arg);
                                    } else {
                                        BilateralGrid::backward_pair_in_place(
                                            *camera_light_grid_, cam_light_slot, global_depth_guide,
                                            *bilateral_grid_, bilat_frame_slot, depth_guide,
                                            fg_base, raster_grad, aux_arg, bilat_frame_slot,
                                            {}, obs_tensor, unpremul_alpha_out, false, alpha_arg);
                                    }
                                    if (use_raw_grad)
                                        raw_grad_merged = true;
                                }
                                nvtxRangePop();
                            } else {
                                geosun::splat::core::Tensor seq_obs_tensor;
                                geosun::splat::core::Tensor* seq_alpha_grad_ptr = nullptr;
                                if (bg_separate && (grid_active_this_iter || cam_light_active)) {
                                    const cudaStream_t grad_stream = geosun::splat::core::getCurrentCUDAStream()
                                                                         ? geosun::splat::core::getCurrentCUDAStream()
                                                                         : raster_grad.stream();
                                    const int rad_h = static_cast<int>(output.image.shape()[1]);
                                    const int rad_w = static_cast<int>(output.image.shape()[2]);
                                    (void)prepare_grad_alpha_and_obs(grad_stream, rad_h, rad_w, seq_obs_tensor);
                                    seq_alpha_grad_ptr = &tile_grad_alpha;
                                }
                                const geosun::splat::core::Tensor seq_alpha_arg =
                                    bg_separate ? alpha_2d_contig : geosun::splat::core::Tensor{};
                                if (grid_active_this_iter) {
                                    nvtxRangePush("bilateral_grid_backward");
                                    if (bilateral_grid_frozen_) {
                                        if (use_raw_grad) {
                                            raster_grad.add_(raw_grad);
                                            raw_grad_merged = true;
                                        }
                                        bilateral_grid_->backward_rgb_only_in_place(
                                            grid_input_saved, raster_grad, bilat_frame_slot, depth_guide,
                                            -1, seq_alpha_arg, seq_alpha_grad_ptr, seq_obs_tensor);
                                    } else if (use_raw_grad) {
                                        const bool merge_here = !cam_light_active;
                                        bilateral_grid_->backward_dual_in_place(
                                            grid_input_saved, raster_grad, raw_grad, bilat_frame_slot, depth_guide,
                                            merge_here, -1, seq_alpha_arg, seq_alpha_grad_ptr, seq_obs_tensor);
                                        if (merge_here)
                                            raw_grad_merged = true;
                                    } else {
                                        bilateral_grid_->backward_in_place(
                                            grid_input_saved, raster_grad, bilat_frame_slot, depth_guide,
                                            -1, seq_alpha_arg, seq_alpha_grad_ptr, seq_obs_tensor);
                                    }
                                    nvtxRangePop();
                                }
                                if (cam_light_active) {
                                    nvtxRangePush("camera_light_grid_backward");
                                    if (camera_light_grid_frozen_) {
                                        if (use_raw_grad && !raw_grad_merged) {
                                            raster_grad.add_(raw_grad);
                                            raw_grad_merged = true;
                                        }
                                        camera_light_grid_->backward_rgb_only_in_place(
                                            fg_base, raster_grad, cam_light_slot, global_depth_guide, bilat_frame_slot,
                                            seq_alpha_arg, seq_alpha_grad_ptr, seq_obs_tensor);
                                    } else if (use_raw_grad && !raw_grad_merged) {
                                        camera_light_grid_->backward_dual_in_place(
                                            fg_base, raster_grad, raw_grad, cam_light_slot, global_depth_guide, true,
                                            bilat_frame_slot, seq_alpha_arg, seq_alpha_grad_ptr, seq_obs_tensor);
                                        raw_grad_merged = true;
                                    } else {
                                        camera_light_grid_->backward_in_place(
                                            fg_base, raster_grad, cam_light_slot, global_depth_guide, bilat_frame_slot,
                                            seq_alpha_arg, seq_alpha_grad_ptr, seq_obs_tensor);
                                    }
                                    nvtxRangePop();
                                }
                            }
                            if (use_raw_grad && !raw_grad_merged) {
                                raster_grad.add_(raw_grad);
                            }
                            if (bg_separate && !fuse_bg_bwd_in_pair) {
                                if (!raster_grad.is_contiguous()) {
                                    raster_grad = raster_grad.contiguous();
                                }
                                if (fit && had_raw_terms && !cleared_raw_outside) {
                                    fit->clear_outside(raster_grad);
                                    if (grad_scene_total.is_valid())
                                        fit->clear_outside(grad_scene_total);
                                    cleared_raw_outside = true;
                                }
                                const cudaStream_t grad_stream = geosun::splat::core::getCurrentCUDAStream()
                                                                     ? geosun::splat::core::getCurrentCUDAStream()
                                                                     : raster_grad.stream();
                                const int rad_h = static_cast<int>(output.image.shape()[1]);
                                const int rad_w = static_cast<int>(output.image.shape()[2]);
                                geosun::splat::core::Tensor obs_tensor;
                                const float* const obs_w_ptr =
                                    prepare_grad_alpha_and_obs(grad_stream, rad_h, rad_w, obs_tensor);
                                const bool scale_fg_inline =
                                    (obs_w_ptr != nullptr) &&
                                    !tile_raw_gradient.has_value() && !tile_raw_residual.has_value();
                                raster_grad.sync_to_stream(grad_stream);
                                bg_tile_contig.sync_to_stream(grad_stream);
                                grad_scene_total.sync_to_stream(grad_stream);
                                kernels::launch_accumulate_bg_alpha_grad_correction(
                                    raster_grad.ptr<float>(),
                                    grad_scene_total.ptr<float>(),
                                    bg_tile_contig.ptr<float>(),
                                    tile_grad_alpha.ptr<float>(),
                                    rad_h, rad_w, grad_stream, obs_w_ptr,
                                    scale_fg_inline ? raster_grad.ptr<float>() : nullptr);
                                tile_grad_alpha.set_stream(grad_stream);
                                if (scale_fg_inline) {
                                    raster_grad.set_stream(grad_stream);
                                    obs_weight_applied = true;
                                }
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
                                const int ppisp_full_px =
                                    (ctx.gt_image.is_valid() && ctx.gt_image.ndim() == 3)
                                        ? static_cast<int>(ctx.gt_image.shape()[1] * ctx.gt_image.shape()[2])
                                        : 0;
                                nvtxRangePush("ppisp_backward");
                                if (ppisp_frozen_) {
                                    ppisp_->backward_rgb_only_in_place(ppisp_input, raster_grad, cam->camera_id(), cam->uid());
                                } else {
                                    ppisp_->backward_in_place(ppisp_input, raster_grad, cam->camera_id(), cam->uid(),
                                                              true, true, output.alpha, ppisp_full_px);
                                }
                                ppisp_input = {};
                                nvtxRangePop();
                            }

                            if (grid_on) {
                                nvtxRangePush("bilateral_grid_backward");
                                if (bilateral_grid_frozen_) {
                                    bilateral_grid_->backward_rgb_only_in_place(
                                        output.image, raster_grad, bilat_frame_slot);
                                } else {
                                    bilateral_grid_->backward_in_place(
                                        output.image, raster_grad, bilat_frame_slot);
                                }
                                nvtxRangePop();
                            }
                        }

                        if (tile_raw_gradient) {
                            geosun::splat::training::kernels::accumulate_decoupled_raw_gradient(*tile_raw_gradient, raster_grad);
                            cleared_raw_outside = false;
                        }
                        if (tile_raw_residual) {
                            const auto residual_loss = kernels::gradient_residual_loss_gradient(
                                tile_raw_residual->raw, tile_raw_residual->target,
                                tile_raw_residual->pixel_weight, raster_grad,
                                tile_raw_residual->weight,
                                gradient_residual_workspace_);
                            loss_tensor_gpu = loss_tensor_gpu + residual_loss;
                            if (reported_image_loss.is_valid()) {
                                reported_image_loss = reported_image_loss + residual_loss;
                            } else {
                                accum_term(loss_breakdown.grad_res, residual_loss);
                            }
                            cleared_raw_outside = false;
                        }
                        if (fit && had_raw_terms && !cleared_raw_outside) {
                            fit->clear_outside(raster_grad);
                            if (grad_scene_total.is_valid())
                                fit->clear_outside(grad_scene_total);
                        }
                        release_loss_scratch();

                        // raster_grad is dL/d(render) and the render shows the sky through 1 - alpha.
                        // Accumulate here and commit skybox_->step() only after Gaussian optimizer commit succeeds.
                        if (skybox_learns && skybox_ && bg_image.is_valid() && output.alpha.is_valid()) {
                            gsplat_lfs::GutProfScope prof_skybwd(
                                gsplat_lfs::GutProfStage::LossSkyboxBwd, geosun::splat::core::getCurrentCUDAStream());
                            nvtxRangePush("skybox_backward");
                            if (step_params.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore &&
                                use_mask && mask_tile.is_valid() && gt_tile.is_valid()) {
                                geosun::splat::core::Tensor sky_target = gt_tile;
                                if (ppisp_on && ppisp_->is_known_frame(cam->uid()) &&
                                    ppisp_->is_known_camera(cam->camera_id())) {
                                    const cudaStream_t sky_stream = geosun::splat::core::getCurrentCUDAStream();
                                    ppisp_->invert_to(gt_tile, sky_target_buf_, cam->camera_id(), cam->uid(),
                                                      sky_stream, mask_tile);
                                    sky_target = sky_target_buf_;
                                }
                                if (glare_active) {
                                    // Forward image formation is I_obs = PPISP(scene + glare), so after
                                    // inverting PPISP, subtract camera veiling glare before supervising
                                    // the radiance-domain skybox (never mutate gt_tile in place).
                                    if (sky_target.data_ptr() == gt_tile.data_ptr()) {
                                        if (gt_tile.dtype() == geosun::splat::core::DataType::UInt8) {
                                            sky_target_buf_ =
                                                gt_tile.to(geosun::splat::core::DataType::Float32)
                                                    .mul(1.0f / 255.0f)
                                                    .contiguous();
                                        } else {
                                            sky_target_buf_ = gt_tile.clone();
                                            if (!sky_target_buf_.is_contiguous()) {
                                                sky_target_buf_ = sky_target_buf_.contiguous();
                                            }
                                        }
                                    }
                                    camera_veiling_glare_->subtract_in_place(sky_target_buf_, cam_light_slot);
                                    sky_target = sky_target_buf_;
                                }
                                const bool is_seg_ignore =
                                    step_params.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore;
                                const int erode_radius = (std::min(cam->image_width(), cam->image_height()) >= 64) ? 2 : 0;
                                const float* const sky_ev_ptr =
                                    (ppisp_on && ppisp_->is_known_frame(cam->uid()))
                                        ? ppisp_->frame_exposure_ptr(cam->uid())
                                        : nullptr;
                                skybox_->backward_segment_and_ignore(
                                    *cam, sky_target, mask_tile, 1.0f, erode_radius, is_seg_ignore,
                                    gt_tile, sky_ev_ptr);
                            } else {
                                skybox_->backward(*cam, bg_separate ? grad_scene_total : raster_grad, output.alpha,
                                                  skybox_mask ? &*skybox_mask : nullptr);
                            }
                            skybox_grad_accumulated = true;
                            nvtxRangePop();
                        }
                        grad_scene_total = {};

                        // Heteroscedastic radiometric observability weighting on 3D splat photometric gradients:
                        // applied strictly after appearance backward, bg_separate alpha correction, and skybox backward.
                        const auto& final_splat_obs =
                            (splat_obs_weight_valid && splat_obs_weight_map_.is_valid())
                                ? splat_obs_weight_map_
                                : obs_weight_map_;
                        if (!obs_weight_applied && (splat_obs_weight_valid || obs_weight_valid) &&
                            final_splat_obs.is_valid() &&
                            raster_grad.is_valid() && raster_grad.ndim() == 3 &&
                            raster_grad.shape()[0] == 3 &&
                            raster_grad.shape()[1] == final_splat_obs.shape()[0] &&
                            raster_grad.shape()[2] == final_splat_obs.shape()[1] &&
                            raster_grad.device() == geosun::splat::core::Device::CUDA &&
                            raster_grad.dtype() == geosun::splat::core::DataType::Float32) {
                            if (!raster_grad.is_contiguous()) {
                                raster_grad = raster_grad.contiguous();
                            }
                            const cudaStream_t obs_stream = geosun::splat::core::getCurrentCUDAStream()
                                                                ? geosun::splat::core::getCurrentCUDAStream()
                                                                : raster_grad.stream();
                            raster_grad.sync_to_stream(obs_stream);
                            final_splat_obs.sync_to_stream(obs_stream);
                            kernels::launch_apply_obs_weight_chw_inplace(
                                raster_grad.ptr<float>(),
                                final_splat_obs.ptr<float>(),
                                static_cast<int>(final_splat_obs.shape()[0]),
                                static_cast<int>(final_splat_obs.shape()[1]),
                                obs_stream);
                            raster_grad.set_stream(obs_stream);
                        }

                        current_phase = StepPhase::Backward;
                        record_timing_bwd_start();
                        nvtxRangePush("rasterize_backward");
                        {
                            if (run_gut_gaussian_backward && gsplat_ctx) {
                                auto grad_alpha = tile_grad_alpha.is_valid()
                                                      ? tile_grad_alpha
                                                      : geosun::splat::core::Tensor::zeros_like(output.alpha);
                                if (ctx.gut_visible_opacity_weight > 0.0f &&
                                    gsplat_ctx->compensations_ptr != nullptr &&
                                    tile_error_map.is_valid()) {
                                    const size_t n_splats = strategy_->get_model().active_trainable_count();
                                    if (n_splats > 0) {
                                        if (!gut_view_compensation_.is_valid() ||
                                            gut_view_compensation_.numel() != n_splats ||
                                            gut_view_compensation_.dtype() != geosun::splat::core::DataType::Float32) {
                                            gut_view_compensation_ = geosun::splat::core::Tensor::empty(
                                                {n_splats}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
                                            gut_view_compensation_.set_stream(gsplat_ctx->stream);
                                            gut_view_compensation_.fill_(1.0f);
                                        } else {
                                            gut_view_compensation_.sync_to_stream(gsplat_ctx->stream);
                                            gut_view_compensation_.set_stream(gsplat_ctx->stream);
                                            if (gsplat_ctx->vis_gids_ptr == nullptr) {
                                                gut_view_compensation_.fill_(1.0f);
                                            }
                                        }
                                        gut_view_compensation = gut_view_compensation_;
                                        kernels::capture_gut_mip_compensation(
                                            gsplat_ctx->radii_ptr, gsplat_ctx->compensations_ptr,
                                            gut_view_compensation.ptr<float>(),
                                            gsplat_ctx->vis_gids_ptr ? gsplat_ctx->nnz : gut_view_compensation.numel(),
                                            gsplat_ctx->stream,
                                            gsplat_ctx->vis_gids_ptr,
                                            n_splats);
                                    }
                                }
                                if (gut_sky_nullspace_eligible.is_valid()) {
                                    auto& model_for_sky = strategy_->get_model();
                                    const size_t count =
                                        gsplat_ctx->vis_gids_ptr ? gsplat_ctx->nnz : gut_sky_nullspace_eligible.numel();
                                    kernels::GutSkyEligibilityInputs sky_elig{};
                                    sky_elig.width = output.width;
                                    sky_elig.height = output.height;
                                    sky_elig.depths = gsplat_ctx->depths_ptr;
                                    geosun::splat::core::Tensor means_contig;
                                    if (model_for_sky.means().is_valid() &&
                                        model_for_sky.means().device() == geosun::splat::core::Device::CUDA) {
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
                                    geosun::splat::core::Tensor mask_contig;
                                    const bool seg_mask_mode =
                                        step_params.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore;
                                    if (seg_mask_mode && use_mask && mask_tile.is_valid() && mask_tile.numel() > 0 &&
                                        mask_tile.device() == geosun::splat::core::Device::CUDA) {
                                        geosun::splat::core::Tensor m2d =
                                            (mask_tile.ndim() == 3 && mask_tile.shape()[0] == 1)
                                                ? mask_tile.squeeze(0)
                                                : mask_tile;
                                        if (m2d.ndim() == 2 &&
                                            static_cast<int>(m2d.shape()[0]) == output.height &&
                                            static_cast<int>(m2d.shape()[1]) == output.width) {
                                            mask_contig = m2d.is_contiguous() ? m2d : m2d.contiguous();
                                            mask_contig.sync_to_stream(gsplat_ctx->stream);
                                            sky_elig.mask_segment_and_ignore =
                                                step_params.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore;
                                            sky_elig.mask_solid_band_authored = mask_solid_band_authored_;
                                            if (mask_contig.dtype() == geosun::splat::core::DataType::Float32) {
                                                sky_elig.mask_f32 = mask_contig.ptr<float>();
                                            } else if (mask_contig.dtype() == geosun::splat::core::DataType::UInt8 ||
                                                       mask_contig.dtype() == geosun::splat::core::DataType::Bool) {
                                                sky_elig.mask_u8 = mask_contig.ptr<uint8_t>();
                                            }
                                        }
                                    }
                                    geosun::splat::core::Tensor depth_contig;
                                    if (sky_elig.mask_f32 == nullptr && sky_elig.mask_u8 == nullptr &&
                                        pipelined_depth_.is_valid() && pipelined_depth_.numel() > 0 &&
                                        pipelined_depth_.device() == geosun::splat::core::Device::CUDA &&
                                        pipelined_depth_.dtype() == geosun::splat::core::DataType::Float32) {
                                        if (const auto anchor_it = depth_anchors_.find(cam->uid());
                                            anchor_it != depth_anchors_.end() && anchor_it->second.valid &&
                                            anchor_it->second.metric_exact) {
                                            geosun::splat::core::Tensor d2d =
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
                                        gsplat_ctx->stream, gsplat_ctx->vis_gids_ptr,
                                        gut_sky_nullspace_eligible.numel());
                                    gut_sky_nullspace_eligible.set_stream(gsplat_ctx->stream);
                                }
                                ctx.release_tile_context_guard();
                                if (fuse_gut_shN) {
                                    float* sh0_dc_loss_ptr = nullptr;
                                    if (step_params.dc_reg > 0.0f && is_loss_readback_iteration(iter) &&
                                        tiles_processed == 1) {
                                        if (!fused_dc_reg_loss_.is_valid()) {
                                            fused_dc_reg_loss_ = geosun::splat::core::Tensor::zeros(
                                                {1}, geosun::splat::core::Device::CUDA);
                                        }
                                        fused_dc_reg_loss_.sync_to_stream(gsplat_ctx->stream);
                                        LFS_CUDA_CHECK(cudaMemsetAsync(
                                            fused_dc_reg_loss_.ptr<float>(), 0, sizeof(float), gsplat_ctx->stream));
                                        fused_dc_reg_loss_.set_stream(gsplat_ctx->stream);
                                        ctx.fused_dc_reg_loss_gpu = fused_dc_reg_loss_;
                                        sh0_dc_loss_ptr = ctx.fused_dc_reg_loss_gpu.ptr<float>();
                                    }
                                    gaussian_optimizer.set_gut_sh0_fusion(
                                        true,
                                        step_params.dc_reg,
                                        cached_dc_max_rgb_,
                                        sh0_dc_loss_ptr);
                                } else {
                                    gaussian_optimizer.set_gut_sh0_fusion(false, 0.0f, 1.0f, nullptr);
                                }
                                const size_t reset_model_size =
                                    strategy_ ? strategy_->get_model().active_trainable_count() : 0u;
                                const size_t total_model_size =
                                    strategy_ ? static_cast<size_t>(strategy_->get_model().size()) : 0u;
                                const bool capture_sparse_vis =
                                    gsplat_ctx->vis_gids_ptr != nullptr &&
                                    ctx.sparse_reset_active_mask != 0u &&
                                    tiles_processed == 1 &&
                                    reset_model_size > 0u &&
                                    static_cast<size_t>(gsplat_ctx->nnz) <= total_model_size;
                                if (capture_sparse_vis && gsplat_ctx->nnz > 0u) {
                                    const size_t need = static_cast<size_t>(gsplat_ctx->nnz);
                                    if (!prev_vis_gids_.is_valid() ||
                                        prev_vis_gids_.device() != geosun::splat::core::Device::CUDA ||
                                        prev_vis_gids_.dtype() != geosun::splat::core::DataType::Int32 ||
                                        !prev_vis_gids_.is_contiguous() ||
                                        prev_vis_gids_.numel() < need) {
                                        const size_t grow = prev_vis_gids_.is_valid()
                                                                ? std::max(need, (prev_vis_gids_.numel() * 5u + 3u) / 4u)
                                                                : need;
                                        prev_vis_gids_ = geosun::splat::core::Tensor::empty(
                                            {grow}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Int32);
                                    }
                                    prev_vis_gids_.sync_to_stream(gsplat_ctx->stream);
                                    LFS_CUDA_CHECK(cudaMemcpyAsync(
                                        prev_vis_gids_.ptr<int32_t>(),
                                        gsplat_ctx->vis_gids_ptr,
                                        need * sizeof(int32_t),
                                        cudaMemcpyDeviceToDevice,
                                        gsplat_ctx->stream));
                                    prev_vis_gids_.set_stream(gsplat_ctx->stream);
                                }
                                const uint32_t captured_nnz = gsplat_ctx->nnz;
                                const bool has_extra_depth_bwd =
                                    (gsplat_ctx->channels == 1u || gsplat_ctx->channels == 4u || gsplat_ctx->channels == 8u) &&
                                    ((tile_grad_depth_value_only.is_valid() && tile_grad_depth_value_only.numel() > 0) ||
                                     (gsplat_ctx->median_ids_ptr != nullptr && tile_grad_median_depth.is_valid() && tile_grad_median_depth.numel() > 0) ||
                                     (tile_free_space_limit.is_valid() && tile_free_space_limit.numel() > 0 &&
                                      tile_free_space_weight.is_valid() && tile_free_space_weight.numel() > 0) ||
                                     (tile_solid_surface_depth.is_valid() && tile_solid_surface_depth.numel() > 0 &&
                                      tile_solid_surface_weight.is_valid() && tile_solid_surface_weight.numel() > 0));
                                const bool has_pixel_error_map =
                                    use_pixel_error_densification && tile_error_map.is_valid() && tile_error_map.numel() > 0;
                                const size_t active_n_for_bwd =
                                    (gsplat_ctx->active_trainable_n > 0u && gsplat_ctx->active_trainable_n < gsplat_ctx->N)
                                        ? static_cast<size_t>(gsplat_ctx->active_trainable_n)
                                        : static_cast<size_t>(gsplat_ctx->N);
                                const bool will_stage_means =
                                    !has_pixel_error_map &&
                                    strategy_->get_model().densification_rows(active_n_for_bwd).weight != nullptr;
                                const bool backward_uses_fused_aos =
                                    gsplat_backward_will_use_fused_aos(
                                        *gsplat_ctx, has_extra_depth_bwd, value_only_geom, will_stage_means);
                                gsplat_lfs::FusedScatterPostBwd mrnf_fused{};
                                bool mrnf_fused_prepared = false;
                                if (update_gaussians_this_iter && use_pixel_error_densification &&
                                    tiles_processed == 1 && backward_uses_fused_aos) {
                                    mrnf_fused_prepared = strategy_->prepare_fused_post_backward(
                                        iter, ctx.refining_this_step,
                                        strategy_->get_model().active_trainable_count(),
                                        static_cast<size_t>(gsplat_ctx->nnz),
                                        gsplat_ctx->vis_gids_ptr,
                                        gsplat_ctx->stream, mrnf_fused);
                                }
                                if (ctx.need_edge_weight_map && !edge_weight_map.is_valid()) {
                                    const auto mask_mode_e = params_.optimization.mask_mode;
                                    const bool mask_excludes_e =
                                        (mask_mode_e == geosun::splat::core::param::MaskMode::Ignore ||
                                         mask_mode_e == geosun::splat::core::param::MaskMode::SegmentAndIgnore) &&
                                        (cam->has_mask() || (params_.optimization.use_alpha_as_mask && cam->has_alpha()));
                                    geosun::splat::core::Tensor photo_mask_e;
                                    if (mask_excludes_e) {
                                        photo_mask_e =
                                            !composite_target_alpha_ && pipelined_mask_.is_valid() && pipelined_mask_.numel() > 0
                                                ? pipelined_mask_
                                                : cam->load_and_get_mask(
                                                      params_.dataset.resize_factor,
                                                      params_.dataset.max_width,
                                                      params_.optimization.invert_masks,
                                                      params_.optimization.mask_threshold,
                                                      mask_mode_e != geosun::splat::core::param::MaskMode::SegmentAndIgnore,
                                                      mask_mode_e == geosun::splat::core::param::MaskMode::SegmentAndIgnore);
                                    }
                                    edge_weight_map = get_edge_weight_map(cam->uid(), ctx.source_gt, photo_mask_e);
                                }
                                geosun::splat::core::Tensor active_edge_score_scratch;
                                if (ctx.need_edge_weight_map &&
                                    (!mrnf_fused_prepared || mrnf_fused.edge_score_compact == nullptr)) {
                                    auto& model = strategy_->get_model();
                                    active_edge_score_scratch = strategy_->edge_score_scratch(iter);
                                    if (!active_edge_score_scratch.is_valid() ||
                                        active_edge_score_scratch.dtype() != geosun::splat::core::DataType::Float32 ||
                                        active_edge_score_scratch.numel() != model.active_trainable_count()) {
                                        active_edge_score_scratch = {};
                                        edge_weight_scoring_active_ = false;
                                    }
                                }
                                bool mrnf_fused_applied = false;
                                gsplat_rasterize_backward(*gsplat_ctx, raster_grad, grad_alpha,
                                                          strategy_->get_model(), gaussian_optimizer,
                                                          use_pixel_error_densification ? tile_error_map : geosun::splat::core::Tensor{},
                                                          edge_weight_scoring_active_ ? edge_weight_map : geosun::splat::core::Tensor{},
                                                          edge_weight_scoring_active_ ? active_edge_score_scratch : geosun::splat::core::Tensor{},
                                                          tile_grad_depth, tile_grad_normal,
                                                          0.f,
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
                                                          mrnf_fused_prepared ? &mrnf_fused : nullptr,
                                                          &mrnf_fused_applied,
                                                          tile_normal_prior,
                                                          couple_normal_alpha,
                                                          tile_solid_surface_depth,
                                                          tile_solid_surface_weight);
                                if (mrnf_fused_applied) {
                                    strategy_->mark_fused_post_backward_applied(iter, gsplat_ctx->stream);
                                }
                                if (capture_sparse_vis) {
                                    sparse_row_reset_.record_step(
                                        reset_model_size,
                                        ctx.sparse_reset_active_mask,
                                        ctx.sparse_reset_ptrs,
                                        captured_nnz);
                                } else {
                                    sparse_row_reset_.invalidate();
                                }
                                if (edge_weight_scoring_active_) {
                                    strategy_->on_edge_score_accumulated(iter);
                                }
                            }
                        }
                        record_timing_bwd_end();
                        nvtxRangePop();
        return {};
    }
} // namespace geosun::splat::training
