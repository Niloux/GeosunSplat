/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "eval_mask.hpp"

#include "core/cuda/mask_normalization.hpp"
#include "core/cuda/undistort/undistort.hpp"
#include "io/cache_image_loader.hpp"
#include "io/cuda/image_format_kernels.cuh"
#include "training/kernels/mask_preprocess.hpp"

#include <cassert>
#include <stdexcept>
#include <utility>

namespace geosun::splat::training {
    namespace {

        [[nodiscard]] bool is_segment_and_ignore(const geosun::splat::core::param::MaskMode mode) {
            return mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore;
        }

        [[nodiscard]] geosun::splat::core::Tensor finalize_binary_metrics_mask(
            geosun::splat::core::Tensor mask, const float threshold = 0.5f) {
            return geosun::splat::core::cuda::threshold_mask(mask, threshold);
        }

        [[nodiscard]] std::expected<LoadedMetricsMask, std::string> load_rgba_metrics_inputs(
            const geosun::splat::core::Camera& camera,
            const MetricsMaskLoadConfig& config) {
            try {
                const bool undistort = camera.is_undistort_prepared() && config.apply_undistortion;
                const bool sai = is_segment_and_ignore(config.mask_mode);
                const auto rgba = geosun::splat::io::load_rgba_image_cpu_decoded(
                    camera.image_path(),
                    undistort ? 1 : config.resize_factor,
                    undistort ? 0 : config.max_width, nullptr, false, true, nullptr, !undistort && sai);
                const auto H = rgba.shape()[1];
                const auto W = rgba.shape()[2];
                const auto rgb_float = rgba.slice(0, 0, 3).contiguous();
                auto mask = rgba.slice(0, 3, 4).squeeze(0).contiguous();
                auto rgb = geosun::splat::core::Tensor::empty(
                    geosun::splat::core::TensorShape({3, H, W}),
                    geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::UInt8);
                rgb_float.sync_to_stream(nullptr);
                mask.sync_to_stream(nullptr);
                geosun::splat::io::cuda::launch_float32_chw_to_uint8_chw(
                    rgb_float.ptr<float>(), rgb.ptr<uint8_t>(), H, W, 3, nullptr);

                if (config.invert_masks) {
                    geosun::splat::io::cuda::launch_mask_invert(mask.ptr<float>(), H, W, nullptr);
                }
                if (!sai && !undistort && config.mask_threshold > 0.0f) {
                    geosun::splat::io::cuda::launch_mask_threshold(
                        mask.ptr<float>(), H, W, config.mask_threshold, nullptr);
                }

                if (undistort) {
                    const auto scaled = geosun::splat::core::prepare_undistort_params(
                        camera.undistort_params(),
                        static_cast<int>(W), static_cast<int>(H),
                        config.resize_factor,
                        config.max_width);
                    auto rgb_float = rgb.to(geosun::splat::core::DataType::Float32) / 255.0f;
                    rgb_float = geosun::splat::core::undistort_image(
                        rgb_float, scaled, nullptr);
                    auto rgb_uint8 = geosun::splat::core::Tensor::empty(
                        rgb_float.shape(), geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::UInt8);
                    geosun::splat::io::cuda::launch_float32_chw_to_uint8_chw(
                        rgb_float.ptr<float>(),
                        rgb_uint8.ptr<uint8_t>(),
                        rgb_float.shape()[1],
                        rgb_float.shape()[2],
                        rgb_float.shape()[0],
                        nullptr);
                    rgb = std::move(rgb_uint8);
                    mask = geosun::splat::core::undistort_mask_area(mask, scaled, nullptr);
                }

                if (sai) {
                    mask = classify_keep_mask_for_metrics(mask);
                } else {
                    const float threshold = undistort && config.mask_threshold > 0.0f
                                                ? config.mask_threshold
                                                : 0.5f;
                    mask = finalize_binary_metrics_mask(std::move(mask), threshold);
                }
                return LoadedMetricsMask{.gt_image = std::move(rgb), .mask = std::move(mask)};
            } catch (const std::exception& e) {
                return std::unexpected(e.what());
            }
        }

        [[nodiscard]] geosun::splat::core::Tensor finish_keep_mask(
            geosun::splat::core::Tensor mask,
            const bool segment_and_ignore) {
            if (!mask.is_valid()) {
                return {};
            }
            return segment_and_ignore ? classify_keep_mask_for_metrics(mask) : std::move(mask);
        }

        [[nodiscard]] geosun::splat::core::Tensor load_sidecar_keep_mask(
            geosun::splat::core::Camera& camera,
            const MetricsMaskLoadConfig& config) {
            const bool sai = is_segment_and_ignore(config.mask_mode);
            const bool cached_before = camera.has_cached_mask();
            auto mask = camera.load_and_get_mask(
                config.resize_factor,
                config.max_width,
                config.invert_masks,
                config.mask_threshold,
                !sai,
                config.apply_undistortion,
                sai);
            // The caller holds its own reference, so a mask cached only for this load does not stay on the camera.
            if (!cached_before)
                camera.release_cached_mask();
            return finish_keep_mask(std::move(mask), sai);
        }

    } // namespace

    geosun::splat::core::Tensor classify_keep_mask_for_metrics(const geosun::splat::core::Tensor& mask) {
        if (!mask.is_valid()) {
            return {};
        }
        if (mask.dtype() == geosun::splat::core::DataType::UInt8 ||
            mask.dtype() == geosun::splat::core::DataType::Bool) {
            return mask.gt(geosun::splat::training::kernels::kMaskKeepByteMin)
                .to(geosun::splat::core::DataType::UInt8)
                .contiguous();
        }
        return mask.gt(geosun::splat::training::kernels::kMaskKeepMin)
            .to(geosun::splat::core::DataType::UInt8)
            .contiguous();
    }

    geosun::splat::core::Tensor load_eval_mask(
        geosun::splat::core::Camera* cam,
        geosun::splat::core::Tensor& gt_image,
        const bool alpha_as_mask,
        const MetricsMaskLoadConfig& config) {
        if (cam == nullptr) {
            return {};
        }
        if (cam->has_mask()) {
            return load_sidecar_keep_mask(*cam, config);
        }
        if (!alpha_as_mask) {
            return {};
        }
        auto loaded = load_rgba_metrics_inputs(*cam, config);
        if (!loaded) {
            return {};
        }
        if (config.replace_gt_image)
            gt_image = std::move(loaded->gt_image);
        return std::move(loaded->mask);
    }

    LoadedEvalMaskWithBands load_eval_mask_with_bands(
        geosun::splat::core::Camera* cam,
        geosun::splat::core::Tensor& gt_image,
        const bool alpha_as_mask,
        const MetricsMaskLoadConfig& config) {
        if (cam == nullptr) {
            return {};
        }
        if (cam->has_mask() && is_segment_and_ignore(config.mask_mode)) {
            const bool cached_before = cam->has_cached_mask();
            auto raw_mask = cam->load_and_get_mask(
                config.resize_factor,
                config.max_width,
                config.invert_masks,
                0.0f,
                false,
                config.apply_undistortion,
                true);
            if (!cached_before)
                cam->release_cached_mask();
            if (raw_mask.is_valid() && raw_mask.ndim() == 3 && raw_mask.shape()[0] == 1) {
                raw_mask = raw_mask.squeeze(0).contiguous();
            }
            geosun::splat::core::Tensor semantic_mask;
            if (raw_mask.is_valid()) {
                if (raw_mask.dtype() == geosun::splat::core::DataType::UInt8 ||
                    raw_mask.dtype() == geosun::splat::core::DataType::Bool) {
                    semantic_mask = raw_mask.to(geosun::splat::core::DataType::UInt8).contiguous();
                } else {
                    semantic_mask = (raw_mask.to(geosun::splat::core::DataType::Float32) * 255.0f + 0.5f)
                                        .clamp(0.0f, 255.0f)
                                        .to(geosun::splat::core::DataType::UInt8)
                                        .contiguous();
                }
            }
            return {
                .keep_mask = classify_keep_mask_for_metrics(raw_mask),
                .semantic_mask = std::move(semantic_mask),
            };
        }
        return {
            .keep_mask = load_eval_mask(cam, gt_image, alpha_as_mask, config),
            .semantic_mask = {},
        };
    }

    geosun::splat::core::Tensor load_eval_mask_file(
        const geosun::splat::core::Camera& camera,
        const std::filesystem::path& path,
        const MetricsMaskLoadConfig& config) {
        const bool sai = is_segment_and_ignore(config.mask_mode);
        auto mask = camera.load_mask_file(
            path,
            config.resize_factor,
            config.max_width,
            config.invert_masks,
            config.mask_threshold,
            !sai,
            config.apply_undistortion,
            true,
            sai);
        return finish_keep_mask(std::move(mask), sai);
    }

    std::expected<geosun::splat::core::Tensor, std::string> load_external_mask_for_metrics(
        const geosun::splat::core::Camera& camera,
        const MetricsMaskLoadConfig& config) {
        try {
            // Cache population is a lazy decode; Camera::load_and_get_mask is
            // non-const only because it writes the keyed mask cache.
            auto mask = load_sidecar_keep_mask(
                const_cast<geosun::splat::core::Camera&>(camera), config);
            if (!mask.is_valid()) {
                return std::unexpected("failed to decode mask");
            }
            return mask;
        } catch (const std::exception& e) {
            return std::unexpected(e.what());
        }
    }

    std::expected<LoadedMetricsMask, std::string> load_alpha_masked_metrics_inputs(
        const geosun::splat::core::Camera& camera,
        const MetricsMaskLoadConfig& config) {
        return load_rgba_metrics_inputs(camera, config);
    }

    geosun::splat::core::Tensor load_eval_alpha(
        const geosun::splat::core::Camera& camera,
        const MetricsMaskLoadConfig& config) {
        const bool undistort = camera.is_undistort_prepared() && config.apply_undistortion;
        const auto rgba = geosun::splat::io::load_rgba_image_cpu_decoded(
            camera.image_path(),
            undistort ? 1 : config.resize_factor,
            undistort ? 0 : config.max_width);
        assert(rgba.ndim() == 3 && rgba.shape()[0] == 4 && rgba.dtype() == geosun::splat::core::DataType::Float32);
        auto alpha = rgba.slice(0, 3, 4).squeeze(0).contiguous();
        if (undistort) {
            const auto scaled = geosun::splat::core::prepare_undistort_params(
                camera.undistort_params(),
                static_cast<int>(rgba.shape()[2]), static_cast<int>(rgba.shape()[1]),
                config.resize_factor,
                config.max_width);
            alpha = geosun::splat::core::undistort_mask_area(alpha, scaled, nullptr);
        }
        return alpha;
    }

} // namespace geosun::splat::training
